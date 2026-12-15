//! BF16 tiled projection microkernel for Intel AMX-BF16 (`tdpbf16ps`) and
//! AMD Zen 4 / Intel AVX-512 BF16 (`vdpbf16ps`).
//!
//! Activation rows are pre-packed once during the projection's `form` launch
//! into contiguous `16 x 32` BF16 A-tiles (`pack_a_row`). Each work item
//! decodes its weight rows (`n <= 128`) once into VNNI-packed BF16 B-tiles and
//! accumulates `BF16 x BF16 -> F32` across the full `K` dimension using either:
//! - Intel AMX-BF16 (`tdpbf16ps`): hazard-free 2x2 tile blocking (`tmm0..tmm3`
//!   C, `tmm4..tmm5` A, `tmm6..tmm7` B), or
//! - AVX-512 BF16 (`vdpbf16ps`): 16-accumulator ZMM register blocking
//!   (`8 x 32` for 2 B-panels, `16 x 16` for 1 B-panel) over the exact same
//!   A-tile and B-panel layout.

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use std::cell::RefCell;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use std::sync::OnceLock;

use crate::Weights;

/// Activation rows per pre-packed BF16 A-tile.
pub const A_TILE_ROWS: usize = 16;

/// K elements per BF16 tile step (32 BF16 values = 64 bytes per tile row).
pub const A_TILE_K: usize = 32;

/// K elements per INT8 AMX tile step (64 INT8 values = 64 bytes per tile row).
pub const A_TILE_I8_K: usize = 64;

/// Bytes per `16 x 32` BF16 (or `16 x 64` INT8) AMX A-tile.
pub const A_TILE_BYTES: usize = A_TILE_ROWS * A_TILE_K * 2;

/// Maximum output columns per single (`tile_bf16_stream`) or paired
/// (`tile_pair_bf16_stream`) work item (8 single / 16 paired B-panels).
pub const MAX_TILE_N: usize = 128;

/// Maximum B-panels held simultaneously in thread-local scratch (`16 * 16 = 256` cols).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const MAX_PANELS: usize = 16;

/// K-tiles per L2-resident K-blocking strip (`80 * 32 = 2560` K elements =
/// `80 KB` per B-panel, keeping up to 8 paired panels = `640 KB` + active A
/// strip + `64 KB` C tiles strictly inside 2 MB L2 with zero C-tile reloads
/// for `K <= 2560`).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_TILES_BLK: usize = 80;

/// Maximum M-tiles (`32 * 16 = 512` rows) accumulated across the outer K-strip
/// loop so `b_panels` stays hot across long M passes while `c_tiles` stays
/// compact (`<= 256 KB` for 8 panels) in L2.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const M_BLK_TILES: usize = 32;

/// Total bytes of pre-packed BF16 A-tiles for `m` activation rows of width `k`.
/// Panics on overflow in both debug and release builds.
#[inline(always)]
pub const fn a_tiles_bytes(m: usize, k: usize) -> usize {
    let m_tiles = m.div_ceil(A_TILE_ROWS);
    let k_tiles = k.div_ceil(A_TILE_K);
    let Some(tiles) = m_tiles.checked_mul(k_tiles) else {
        panic!("a_tiles_bytes tile count overflow");
    };
    let Some(bytes) = tiles.checked_mul(A_TILE_BYTES) else {
        panic!("a_tiles_bytes byte count overflow");
    };
    bytes
}

/// Checked `(panel_bytes, total_bytes)` for `n.div_ceil(16)` VNNI BF16 B-panels
/// of `panel_k_tiles` K-tiles each, shared by packers and prepacked consumers.
/// Panics on overflow in both debug and release builds.
#[inline(always)]
fn checked_b_panels_extents(name: &str, n: usize, panel_k_tiles: usize) -> (usize, usize) {
    let num_panels = n.div_ceil(16);
    let panel_bytes = panel_k_tiles
        .checked_mul(A_TILE_BYTES)
        .unwrap_or_else(|| panic!("{name} panel_bytes overflow"));
    let total_bytes = num_panels
        .checked_mul(panel_bytes)
        .unwrap_or_else(|| panic!("{name} total_bytes overflow"));
    (panel_bytes, total_bytes)
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bf16Engine {
    None,
    Avx512Bf16,
    AmxBf16,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
fn engine() -> Bf16Engine {
    static ENGINE: OnceLock<Bf16Engine> = OnceLock::new();
    *ENGINE.get_or_init(detect_engine)
}

/// Whether the host supports a BF16 tiled projection engine (Intel AMX-BF16
/// with OS `XFEATURE_XTILEDATA` permission, or AVX-512 BF16 `vdpbf16ps`).
#[inline(always)]
pub fn available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        engine() != Bf16Engine::None
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

/// Whether the host supports hardware Intel AMX-BF16 (`tdpbf16ps`) with OS
/// `XFEATURE_XTILEDATA` permission (excludes AVX-512 BF16 fallback).
#[inline(always)]
pub fn amx_bf16_available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        engine() == Bf16Engine::AmxBf16
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

/// Whether the host supports Intel AMX-INT8 (`tdpbssd`) with OS
/// `XFEATURE_XTILEDATA` permission and AVX-512F+BW.
#[inline(always)]
pub fn int8_available() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        engine() == Bf16Engine::AmxBf16 && support().int8
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

/// Whether `(m, k)` should use the AMX-INT8 tiled projection path:
/// requires AMX-INT8 hardware, `m >= 64`, `k >= 64` (guaranteeing `A_i8` +
/// per-group F32 scales fit inside `a_tiles_bytes(m, k)`), and
/// `m >= quant::blocks(k)` (`ceil(k / 256)`, guaranteeing every row is packed
/// whole in a single pass).
#[inline(always)]
pub fn use_int8(m: usize, k: usize) -> bool {
    int8_available() && m >= 64 && k >= 64 && m >= crate::quant::blocks(k)
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn detect_engine() -> Bf16Engine {
    if !seismic_lang::cpu::host_bf16_tiles() {
        return Bf16Engine::None;
    }
    if support().bf16 {
        Bf16Engine::AmxBf16
    } else {
        Bf16Engine::Avx512Bf16
    }
}

/// Host / discovered x86-64 Intel AMX tile-matrix capabilities.
///
/// `os_tile_perm` witnesses both `AMX-TILE` hardware support and OS
/// `XFEATURE_XTILEDATA` tile-state permission (`arch_prctl(ARCH_REQ_XCOMP_PERM, 18)`
/// on Linux). Individual matrix atoms (`int8`, `bf16`, `fp16`) are only
/// advertised in `DeviceSpec` when `os_tile_perm` is `true` on `x86_64`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuAmxSupport {
    /// Hardware `AMX-TILE` + OS `XFEATURE_XTILEDATA` tile-state permission.
    pub os_tile_perm: bool,
    /// `AMX-INT8` (`tdpbssd`, 16x16x64 `S8 × S8 -> S32`).
    pub int8: bool,
    /// `AMX-BF16` (`tdpbf16ps`, 16x16x32 `BF16 × BF16 -> F32`).
    pub bf16: bool,
    /// `AMX-FP16` (`tdpfp16ps`, 16x16x32 `F16 × F16 -> F32`).
    pub fp16: bool,
}

impl CpuAmxSupport {
    pub const NONE: Self = Self {
        os_tile_perm: false,
        int8: false,
        bf16: false,
        fp16: false,
    };

    /// Whether both OS tile permission and at least one AMX matrix atom are available.
    pub const fn any_usable(self) -> bool {
        self.os_tile_perm && (self.int8 || self.bf16 || self.fp16)
    }
}

pub fn support() -> CpuAmxSupport {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        static PROBED: std::sync::OnceLock<CpuAmxSupport> = std::sync::OnceLock::new();
        *PROBED.get_or_init(|| {
            // SAFETY: CPUID is always available on x86_64.
            let cpuid0 = unsafe { std::arch::x86_64::__cpuid(0) };
            if cpuid0.eax < 7 {
                return CpuAmxSupport::NONE;
            }
            // CPUID leaf 7 subleaf 0 EDX:
            //   bit 22 = AMX-BF16, bit 24 = AMX-TILE, bit 25 = AMX-INT8.
            let leaf7_0 = unsafe { std::arch::x86_64::__cpuid_count(7, 0) };
            let has_amx_tile = (leaf7_0.edx & (1 << 24)) != 0;
            if !has_amx_tile {
                return CpuAmxSupport::NONE;
            }
            let bf16 = (leaf7_0.edx & (1 << 22)) != 0;
            let int8 = (leaf7_0.edx & (1 << 25)) != 0;
            // CPUID leaf 7 subleaf 1 EAX bit 21 = AMX-FP16 (valid when leaf7_0.eax >= 1).
            let fp16 = if leaf7_0.eax >= 1 {
                let leaf7_1 = unsafe { std::arch::x86_64::__cpuid_count(7, 1) };
                (leaf7_1.eax & (1 << 21)) != 0
            } else {
                false
            };
            if !(int8 || bf16 || fp16) {
                return CpuAmxSupport::NONE;
            }
            // Linux x86_64 SYS_arch_prctl = 158, ARCH_REQ_XCOMP_PERM = 0x1023,
            // XFEATURE_XTILEDATA = 18.
            const SYS_ARCH_PRCTL: i64 = 158;
            const ARCH_REQ_XCOMP_PERM: usize = 0x1023;
            const XFEATURE_XTILEDATA: usize = 18;
            let ret: i64;
            // SAFETY: standard Linux syscall requesting AMX tile state permission.
            unsafe {
                std::arch::asm!(
                    "syscall",
                    inlateout("rax") SYS_ARCH_PRCTL => ret,
                    in("rdi") ARCH_REQ_XCOMP_PERM,
                    in("rsi") XFEATURE_XTILEDATA,
                    out("rcx") _,
                    out("r11") _,
                    options(nostack),
                );
            }
            if ret != 0 {
                return CpuAmxSupport::NONE;
            }
            CpuAmxSupport {
                os_tile_perm: true,
                int8,
                bf16,
                fp16,
            }
        })
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        CpuAmxSupport::NONE
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
struct TileCfg {
    palette_id: u8,
    start_row: u8,
    reserved_0: [u8; 14],
    colsb: [u16; 16],
    rows: [u8; 16],
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedF32<const N: usize>([f32; N]);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct BTileRow([u32; 16]);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct AmxScratch {
    w_f32: Vec<f32>,
    /// Contiguous BF16 weight rows for up to 16 columns of one B-panel
    /// (`16 * k_tiles * 16` u32 BF16 pairs), transposed in-register via
    /// AVX-512 16x16 u32 transpose directly into `b_panels[panel_idx]`.
    w_bf16_rows: Vec<u32>,
    /// Up to 16 VNNI-packed B-panel groups (`[16][k_tiles * 16]` 64-byte rows = 256 cols).
    b_panels: [Vec<BTileRow>; MAX_PANELS],
    /// L2-resident F32 accumulator tiles (`<= M_BLK_TILES * MAX_PANELS`) for
    /// K-outer multi-panel AMX execution (`run_amx_bf16_panels`).
    c_tiles: Vec<AlignedF32<256>>,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl AmxScratch {
    fn new() -> Self {
        Self {
            w_f32: Vec::new(),
            w_bf16_rows: Vec::new(),
            b_panels: std::array::from_fn(|_| Vec::new()),
            c_tiles: Vec::new(),
        }
    }

    fn prepare_panel(
        &mut self,
        panel_idx: usize,
        weights: &Weights<'_>,
        first: usize,
        cols: usize,
        k: usize,
        k_tiles: usize,
        k_pad: usize,
    ) {
        debug_assert!(cols <= 16);
        let pairs_len = k_tiles * 16;
        if self.w_f32.len() < k {
            self.w_f32.resize(k, 0.0);
        }
        let rows_len = 16 * pairs_len;
        if self.w_bf16_rows.len() < rows_len {
            self.w_bf16_rows.resize(rows_len, 0);
        }
        let panel = &mut self.b_panels[panel_idx];
        if panel.len() < pairs_len {
            panel.resize(pairs_len, BTileRow([0u32; 16]));
        }
        for r in 0..cols {
            weights.decode_row(first + r, &mut self.w_f32[..k]);
            let dst_u16 = self.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len].as_mut_ptr().cast::<u16>();
            // SAFETY: `available()` was verified by the entrypoint; `dst_u16` has `k_pad` u16s.
            unsafe {
                f32_to_bf16_padded(self.w_f32.as_ptr(), dst_u16, k, k_pad);
            }
        }
        if cols < 16 {
            self.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
        }
        // SAFETY: `available()` implies AVX-512F; `w_bf16_rows` holds 16 rows
        // of `pairs_len` u32s and `panel` holds `k_tiles * 16` BTileRows.
        unsafe {
            transpose_b_panel_avx512(self.w_bf16_rows.as_ptr(), panel.as_mut_ptr(), k_tiles, pairs_len);
        }
    }

    /// Packs two paired weight blocks (`n <= 8` rows each) into a single
    /// 16-column B-panel (`panel_idx = 0`) using the vectorized 16x16 transpose.
    fn prepare_paired_single_panel(
        &mut self,
        first: &Weights<'_>,
        first_from: usize,
        second: &Weights<'_>,
        second_from: usize,
        n: usize,
        k: usize,
        k_tiles: usize,
        k_pad: usize,
    ) {
        debug_assert!(n <= 8);
        let pairs_len = k_tiles * 16;
        if self.w_f32.len() < k {
            self.w_f32.resize(k, 0.0);
        }
        let rows_len = 16 * pairs_len;
        if self.w_bf16_rows.len() < rows_len {
            self.w_bf16_rows.resize(rows_len, 0);
        }
        let panel = &mut self.b_panels[0];
        if panel.len() < pairs_len {
            panel.resize(pairs_len, BTileRow([0u32; 16]));
        }
        for r in 0..n {
            first.decode_row(first_from + r, &mut self.w_f32[..k]);
            let dst_u16 = self.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len].as_mut_ptr().cast::<u16>();
            unsafe {
                f32_to_bf16_padded(self.w_f32.as_ptr(), dst_u16, k, k_pad);
            }
        }
        for r in 0..n {
            second.decode_row(second_from + r, &mut self.w_f32[..k]);
            let row_idx = n + r;
            let dst_u16 = self.w_bf16_rows[row_idx * pairs_len..(row_idx + 1) * pairs_len]
                .as_mut_ptr()
                .cast::<u16>();
            unsafe {
                f32_to_bf16_padded(self.w_f32.as_ptr(), dst_u16, k, k_pad);
            }
        }
        if 2 * n < 16 {
            self.w_bf16_rows[2 * n * pairs_len..rows_len].fill(0);
        }
        unsafe {
            transpose_b_panel_avx512(self.w_bf16_rows.as_ptr(), panel.as_mut_ptr(), k_tiles, pairs_len);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
thread_local! {
    static SCRATCH: RefCell<AmxScratch> = RefCell::new(AmxScratch::new());
}

/// IEEE-754 round-to-nearest-even F32 -> BF16 conversion matching Intel
/// `vcvtne2ps2bf16`: preserves quiet NaNs, quiets signaling NaNs (e.g.
/// `0x7f80_0001` -> `0x7fc0`, never `+inf`), and flushes F32 subnormals to
/// signed zero.
#[inline(always)]
fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        ((bits >> 16) | 0x0040) as u16
    } else if (bits & 0x7F80_0000) == 0 {
        // Match `vcvtne2ps2bf16` input denormal flush-to-zero (preserving sign).
        ((bits >> 16) & 0x8000) as u16
    } else {
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
    }
}

/// Converts `len` F32 values at `src` into BF16 at `dst`, zero-padding
/// `len..k_pad` (`k_pad` is a multiple of 32).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn f32_to_bf16_padded(src: *const f32, dst: *mut u16, len: usize, k_pad: usize) {
    let full = len & !31;
    let mut i = 0usize;
    while i < full {
        // SAFETY: `i + 32 <= len` and `avx512f + avx512bf16` are enabled.
        unsafe {
            std::arch::asm!(
                "vmovups zmm0, [{s}]",
                "vmovups zmm1, [{s} + 64]",
                "vcvtne2ps2bf16 zmm0, zmm1, zmm0",
                "vmovdqu16 [{d}], zmm0",
                s = in(reg) src.add(i),
                d = in(reg) dst.add(i),
                out("zmm0") _,
                out("zmm1") _,
                options(nostack),
            );
        }
        i += 32;
    }
    while i < len {
        // SAFETY: `i < len <= k_pad`.
        unsafe { *dst.add(i) = f32_to_bf16_rne(*src.add(i)) };
        i += 1;
    }
    while i < k_pad {
        // SAFETY: `i < k_pad`.
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
}

/// Pre-packs columns `first_k .. first_k + values.len()` of activation row
/// `row` (out of `m` rows of width `k`) into contiguous `16 x 32` BF16 AMX
/// A-tiles at `out_base` (`a_tiles_bytes(m, k)` bytes). `first_k` must be a
/// multiple of 32. If `row == m - 1` and `m % 16 != 0`, zeroes the padding
/// rows `(m % 16)..16` of the same K-tiles.
///
/// # Safety
/// `out_base` points to `a_tiles_bytes(m, k)` writable bytes; no other thread
/// writes row `row`'s bytes (or the tail padding rows when `row == m - 1`)
/// for columns `first_k .. first_k + values.len()`. `available()` must be true.
#[inline]
pub unsafe fn pack_a_row(
    values: &[f32],
    row: usize,
    m: usize,
    first_k: usize,
    k: usize,
    out_base: *mut u8,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        debug_assert!(first_k % A_TILE_K == 0);
        let k_tiles = k.div_ceil(A_TILE_K);
        let m_tile = row / A_TILE_ROWS;
        let m_sub = row % A_TILE_ROWS;
        let tile_row_base = unsafe { out_base.add(m_tile * k_tiles * A_TILE_BYTES) };
        let kp_start = first_k / A_TILE_K;
        let len = values.len();
        let kp_count = len.div_ceil(A_TILE_K);
        let is_tail_pad = row + 1 == m && m_sub + 1 < A_TILE_ROWS;

        for local_kp in 0..kp_count {
            let off = local_kp * A_TILE_K;
            let chunk_len = (len - off).min(A_TILE_K);
            let kp = kp_start + local_kp;
            let dst_tile = unsafe { tile_row_base.add(kp * A_TILE_BYTES) };
            let dst_row = unsafe { dst_tile.add(m_sub * 64).cast::<u16>() };
            unsafe {
                f32_to_bf16_padded(values.as_ptr().add(off), dst_row, chunk_len, A_TILE_K);
            }
            if is_tail_pad {
                let pad_start = (m_sub + 1) * 64;
                unsafe {
                    std::ptr::write_bytes(dst_tile.add(pad_start), 0, A_TILE_BYTES - pad_start);
                }
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (values, row, m, first_k, k, out_base);
        unreachable!("amx::pack_a_row called without AMX-BF16");
    }
}

/// In-register AVX-512 16x16 transpose of `u32` (BF16 pairs): reads 16 source
/// rows (`src.add(r * src_stride)` for `r in 0..16`, 16 `u32`s each) and writes
/// 16 contiguous 64-byte `BTileRow`s to `dst[0..16]`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_16x16_u32_avx512(src: *const u32, src_stride: usize, dst: *mut BTileRow) {
    use std::arch::x86_64::*;

    // Load 16 rows of 16 u32s.
    let r = [
        unsafe { _mm512_loadu_si512(src.cast()) },
        unsafe { _mm512_loadu_si512(src.add(src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(2 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(3 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(4 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(5 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(6 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(7 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(8 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(9 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(10 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(11 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(12 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(13 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(14 * src_stride).cast()) },
        unsafe { _mm512_loadu_si512(src.add(15 * src_stride).cast()) },
    ];

    // Stage 1: interleave adjacent rows by 32-bit dwords (in-lane).
    let mut t = [r[0]; 16];
    for g in 0..8 {
        t[2 * g] = _mm512_unpacklo_epi32(r[2 * g], r[2 * g + 1]);
        t[2 * g + 1] = _mm512_unpackhi_epi32(r[2 * g], r[2 * g + 1]);
    }

    // Stage 2: interleave by 64-bit qwords (in-lane).
    // Now each 128-bit lane holds 4 transposed elements from 4 consecutive rows.
    let mut u = [t[0]; 16];
    for g in 0..4 {
        let base = 4 * g;
        u[base] = _mm512_unpacklo_epi64(t[base], t[base + 2]);
        u[base + 1] = _mm512_unpackhi_epi64(t[base], t[base + 2]);
        u[base + 2] = _mm512_unpacklo_epi64(t[base + 1], t[base + 3]);
        u[base + 3] = _mm512_unpackhi_epi64(t[base + 1], t[base + 3]);
    }

    // Stages 3 & 4: cross-lane 128-bit shuffles to assemble full 16-element columns.
    for c in 0..4 {
        let v0 = _mm512_shuffle_i32x4::<0x88>(u[c], u[4 + c]);
        let v1 = _mm512_shuffle_i32x4::<0xDD>(u[c], u[4 + c]);
        let v2 = _mm512_shuffle_i32x4::<0x88>(u[8 + c], u[12 + c]);
        let v3 = _mm512_shuffle_i32x4::<0xDD>(u[8 + c], u[12 + c]);
        let o0 = _mm512_shuffle_i32x4::<0x88>(v0, v2);
        let o4 = _mm512_shuffle_i32x4::<0x88>(v1, v3);
        let o8 = _mm512_shuffle_i32x4::<0xDD>(v0, v2);
        let o12 = _mm512_shuffle_i32x4::<0xDD>(v1, v3);
        unsafe {
            _mm512_store_si512(dst.add(c).cast(), o0);
            _mm512_store_si512(dst.add(4 + c).cast(), o4);
            _mm512_store_si512(dst.add(8 + c).cast(), o8);
            _mm512_store_si512(dst.add(12 + c).cast(), o12);
        }
    }
}

/// Transposes all `k_tiles` of 16 BF16 weight rows (`rows_ptr`: `[16][pairs_len]`
/// u32 BF16 pairs) into VNNI-packed B-panel tiles (`panel`: `[k_tiles * 16]`
/// 64-byte `BTileRow`s) using contiguous AVX-512 16x16 transposes.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_b_panel_avx512(
    rows_ptr: *const u32,
    panel: *mut BTileRow,
    k_tiles: usize,
    pairs_len: usize,
) {
    for kp in 0..k_tiles {
        unsafe {
            transpose_16x16_u32_avx512(rows_ptr.add(kp * 16), pairs_len, panel.add(kp * 16));
        }
    }
}

/// RAII guard that executes `tilerelease` on normal exit or panic unwind so
/// AMX `XTILEDATA` state is never left dirty. Bound to the creating thread
/// (`!Send` + `!Sync`) and refcounted via `AMX_TILE_DEPTH` so nested sessions
/// never release an outer `ldtilecfg` early.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct TileGuard {
    _no_send_sync: std::marker::PhantomData<*mut ()>,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
thread_local! {
    static AMX_TILE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl Drop for TileGuard {
    #[inline(always)]
    fn drop(&mut self) {
        AMX_TILE_DEPTH.with(|depth| {
            let cur = depth.get();
            debug_assert!(cur > 0, "AMX TileGuard depth underflow");
            let next = cur - 1;
            depth.set(next);
            if next == 0 {
                // SAFETY: `TileGuard` is constructed only by `configure_tiles()`
                // on verified `Bf16Engine::AmxBf16` hosts, and `next == 0`
                // guarantees no enclosing session still expects live tiles.
                unsafe {
                    std::arch::asm!("tilerelease", options(nostack));
                }
            }
        });
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
#[must_use]
unsafe fn configure_tiles() -> TileGuard {
    AMX_TILE_DEPTH.with(|depth| {
        let cur = depth.get();
        if cur == 0 {
            let mut cfg = TileCfg {
                palette_id: 1,
                start_row: 0,
                reserved_0: [0; 14],
                colsb: [0; 16],
                rows: [0; 16],
            };
            for t in 0..8 {
                cfg.colsb[t] = 64;
                cfg.rows[t] = 16;
            }
            unsafe {
                std::arch::asm!(
                    "ldtilecfg [{cfg}]",
                    cfg = in(reg) &cfg,
                    options(nostack),
                );
            }
        }
        depth.set(cur.checked_add(1).expect("AMX TileGuard depth overflow"));
    });
    TileGuard {
        _no_send_sync: std::marker::PhantomData,
    }
}

/// The three thread-scope matrix instructions, each with a 16x16 result.
#[derive(Clone, Copy, Debug)]
pub enum TileProduct {
    Bf16,
    F16,
    I8,
}

/// Only available after checking both OS tile permission and the opcode.
pub struct TileProbe(TileProduct);

impl TileProbe {
    pub fn new(product: TileProduct) -> Result<Self, String> {
        let permission = support();
        let enabled = match product {
            TileProduct::Bf16 => permission.bf16,
            TileProduct::F16 => permission.fp16,
            TileProduct::I8 => permission.int8,
        };
        if permission.os_tile_perm && enabled {
            Ok(Self(product))
        } else {
            Err(format!("CPU lacks OS permission or hardware for {product:?} tiles"))
        }
    }

    pub fn products(&self, rounds: std::num::NonZeroUsize) -> usize {
        let k = match self.0 {
            TileProduct::I8 => A_TILE_I8_K,
            TileProduct::Bf16 | TileProduct::F16 => A_TILE_K,
        };
        4 * A_TILE_ROWS * 16 * k * rounds.get()
    }

    /// Setup and teardown belong to each worker CTA, independently of
    /// the number of K fragments consumed in that CTA.
    pub fn session(&self) -> TileProbeSession {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            // SAFETY: construction checked both OS permission and the opcode.
            TileProbeSession { product: self.0, _guard: unsafe { configure_tiles() } }
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        unreachable!("this target cannot acquire tile permission")
    }
}

pub struct TileProbeSession {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    product: TileProduct,
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    _guard: TileGuard,
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    unavailable: std::convert::Infallible,
}

impl TileProbeSession {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    pub fn run(&self, rounds: std::num::NonZeroUsize) {
        macro_rules! product {
            ($op:literal, $bits:expr) => {{
                let tile = [$bits; 512];
                // SAFETY: construction verified OS permission and the exact
                // opcode. The shared tile configuration spans each of the
                // input's sixteen 64-byte rows and protects nested sessions.
                unsafe {
                    std::arch::asm!(
                        "tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3",
                        "tileloadd tmm4, [{base} + {stride}*1]",
                        "tileloadd tmm5, [{base} + {stride}*1]",
                        "2:",
                        concat!($op, " tmm0, tmm4, tmm5"),
                        concat!($op, " tmm1, tmm4, tmm5"),
                        concat!($op, " tmm2, tmm4, tmm5"),
                        concat!($op, " tmm3, tmm4, tmm5"),
                        "dec {count}", "jnz 2b",
                        base = in(reg) tile.as_ptr(),
                        stride = in(reg) 64usize,
                        count = inout(reg) rounds.get() => _,
                        options(nostack),
                    );
                }
            }};
        }
        match self.product {
            TileProduct::Bf16 => product!("tdpbf16ps", 0x3f80u16),
            TileProduct::F16 => product!("tdpfp16ps", 0x3c00u16),
            TileProduct::I8 => product!("tdpbssd", 0x0101u16),
        }
    }

    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    pub fn run(&self, _rounds: std::num::NonZeroUsize) {
        match self.unavailable {}
    }
}

/// Executes one 2x2 AMX-BF16 pass over `1` or `2` M-tiles (`a0`, optional `a1`)
/// against `2` B-panels (`b0`, `b1`) for `k_len` k-tiles, either zeroing or
/// accumulating (`accumulate`) into `(c00, c01, c10, c11)` with zero register
/// hazards (`tmm4, tmm5` for A, `tmm6, tmm7` for B, `tmm0..tmm3` for C).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_block_2x2_acc(
    a0: *const u8,
    a1: Option<*const u8>,
    b0: *const u8,
    b1: *const u8,
    k_len: usize,
    accumulate: bool,
    c00: &mut AlignedF32<256>,
    c01: &mut AlignedF32<256>,
    c10: &mut AlignedF32<256>,
    c11: &mut AlignedF32<256>,
) {
    let stride64: usize = 64;
    if let Some(a1) = a1 {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    "tileloadd tmm1, [{c1} + {st}*1]",
                    "tileloadd tmm2, [{c2} + {st}*1]",
                    "tileloadd tmm3, [{c3} + {st}*1]",
                    c0 = in(reg) c00.0.as_ptr(),
                    c1 = in(reg) c01.0.as_ptr(),
                    c2 = in(reg) c10.0.as_ptr(),
                    c3 = in(reg) c11.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack),
                );
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pa1, mut pb0, mut pb1, mut cnt) = (a0, a1, b0, b1, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{b1} + {st}*1]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "tileloadd tmm5, [{a1} + {st}*1]",
                    "tdpbf16ps tmm2, tmm5, tmm6",
                    "tdpbf16ps tmm3, tmm5, tmm7",
                    "add {a0}, 1024",
                    "add {a1}, 1024",
                    "add {b0}, 1024",
                    "add {b1}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    a1 = inout(reg) pa1,
                    b0 = inout(reg) pb0,
                    b1 = inout(reg) pb1,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pa1, pb0, pb1, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                "tilestored [{c1} + {st}*1], tmm1",
                "tilestored [{c2} + {st}*1], tmm2",
                "tilestored [{c3} + {st}*1], tmm3",
                c0 = in(reg) c00.0.as_mut_ptr(),
                c1 = in(reg) c01.0.as_mut_ptr(),
                c2 = in(reg) c10.0.as_mut_ptr(),
                c3 = in(reg) c11.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    } else {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    "tileloadd tmm1, [{c1} + {st}*1]",
                    c0 = in(reg) c00.0.as_ptr(),
                    c1 = in(reg) c01.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    options(nostack),
                );
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pb0, mut pb1, mut cnt) = (a0, b0, b1, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm7, [{b1} + {st}*1]",
                    "tdpbf16ps tmm1, tmm4, tmm7",
                    "add {a0}, 1024",
                    "add {b0}, 1024",
                    "add {b1}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    b0 = inout(reg) pb0,
                    b1 = inout(reg) pb1,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pb0, pb1, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                "tilestored [{c1} + {st}*1], tmm1",
                c0 = in(reg) c00.0.as_mut_ptr(),
                c1 = in(reg) c01.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    }
}

/// Executes one 2x1 AMX-BF16 pass for an odd trailing B-panel `b0` over `1` or
/// `2` M-tiles (`a0`, optional `a1`) for `k_len` k-tiles, zeroing or
/// accumulating (`accumulate`) into `(c0, c1)`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline(always)]
unsafe fn gemm_block_2x1_acc(
    a0: *const u8,
    a1: Option<*const u8>,
    b0: *const u8,
    k_len: usize,
    accumulate: bool,
    c0: &mut AlignedF32<256>,
    c1: &mut AlignedF32<256>,
) {
    let stride64: usize = 64;
    if let Some(a1) = a1 {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    "tileloadd tmm1, [{c1} + {st}*1]",
                    c0 = in(reg) c0.0.as_ptr(),
                    c1 = in(reg) c1.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    options(nostack),
                );
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pa1, mut pb0, mut cnt) = (a0, a1, b0, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "tileloadd tmm5, [{a1} + {st}*1]",
                    "tdpbf16ps tmm1, tmm5, tmm6",
                    "add {a0}, 1024",
                    "add {a1}, 1024",
                    "add {b0}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    a1 = inout(reg) pa1,
                    b0 = inout(reg) pb0,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pa1, pb0, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                "tilestored [{c1} + {st}*1], tmm1",
                c0 = in(reg) c0.0.as_mut_ptr(),
                c1 = in(reg) c1.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    } else {
        if accumulate {
            unsafe {
                std::arch::asm!(
                    "tileloadd tmm0, [{c0} + {st}*1]",
                    c0 = in(reg) c0.0.as_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                std::arch::asm!("tilezero tmm0", options(nostack));
            }
        }
        if k_len > 0 {
            let (mut pa0, mut pb0, mut cnt) = (a0, b0, k_len);
            unsafe {
                std::arch::asm!(
                    "2:",
                    "tileloadd tmm4, [{a0} + {st}*1]",
                    "tileloadd tmm6, [{b0} + {st}*1]",
                    "tdpbf16ps tmm0, tmm4, tmm6",
                    "add {a0}, 1024",
                    "add {b0}, 1024",
                    "dec {cnt}",
                    "jnz 2b",
                    a0 = inout(reg) pa0,
                    b0 = inout(reg) pb0,
                    cnt = inout(reg) cnt,
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
            let _ = (pa0, pb0, cnt);
        }
        unsafe {
            std::arch::asm!(
                "tilestored [{c0} + {st}*1], tmm0",
                c0 = in(reg) c0.0.as_mut_ptr(),
                st = in(reg) stride64,
                options(nostack),
            );
        }
    }
}

/// AVX-512 BF16 (`vdpbf16ps`) 8x32 kernel: multiplies 8 consecutive rows of
/// one A-tile (`a_row8`) against 2 B-panels (`b0, b1`) across all `k_tiles`,
/// keeping all 16 ZMM accumulators (`zmm0..zmm15`) in registers for the full K.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn gemm_8x32_avx512(
    mut a_ptr: *const u8,
    mut b0_ptr: *const u8,
    mut b1_ptr: *const u8,
    mut k_tiles: usize,
    c0: *mut f32,
    c1: *mut f32,
) {
    if k_tiles == 0 {
        unsafe {
            std::ptr::write_bytes(c0, 0, 128);
            std::ptr::write_bytes(c1, 0, 128);
        }
        return;
    }
    let mut ap: *const u8;
    let mut p: usize;
    unsafe {
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0",
            "vxorps zmm1, zmm1, zmm1",
            "vxorps zmm2, zmm2, zmm2",
            "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4",
            "vxorps zmm5, zmm5, zmm5",
            "vxorps zmm6, zmm6, zmm6",
            "vxorps zmm7, zmm7, zmm7",
            "vxorps zmm8, zmm8, zmm8",
            "vxorps zmm9, zmm9, zmm9",
            "vxorps zmm10, zmm10, zmm10",
            "vxorps zmm11, zmm11, zmm11",
            "vxorps zmm12, zmm12, zmm12",
            "vxorps zmm13, zmm13, zmm13",
            "vxorps zmm14, zmm14, zmm14",
            "vxorps zmm15, zmm15, zmm15",
            "2:",
            "mov {p}, 16",
            "mov {ap}, {a}",
            "3:",
            "vmovdqa32 zmm16, [{b0}]",
            "vmovdqa32 zmm17, [{b1}]",
            "vdpbf16ps zmm0, zmm16, dword ptr [{ap} + 0]{{1to16}}",
            "vdpbf16ps zmm1, zmm16, dword ptr [{ap} + 64]{{1to16}}",
            "vdpbf16ps zmm2, zmm16, dword ptr [{ap} + 128]{{1to16}}",
            "vdpbf16ps zmm3, zmm16, dword ptr [{ap} + 192]{{1to16}}",
            "vdpbf16ps zmm4, zmm16, dword ptr [{ap} + 256]{{1to16}}",
            "vdpbf16ps zmm5, zmm16, dword ptr [{ap} + 320]{{1to16}}",
            "vdpbf16ps zmm6, zmm16, dword ptr [{ap} + 384]{{1to16}}",
            "vdpbf16ps zmm7, zmm16, dword ptr [{ap} + 448]{{1to16}}",
            "vdpbf16ps zmm8, zmm17, dword ptr [{ap} + 0]{{1to16}}",
            "vdpbf16ps zmm9, zmm17, dword ptr [{ap} + 64]{{1to16}}",
            "vdpbf16ps zmm10, zmm17, dword ptr [{ap} + 128]{{1to16}}",
            "vdpbf16ps zmm11, zmm17, dword ptr [{ap} + 192]{{1to16}}",
            "vdpbf16ps zmm12, zmm17, dword ptr [{ap} + 256]{{1to16}}",
            "vdpbf16ps zmm13, zmm17, dword ptr [{ap} + 320]{{1to16}}",
            "vdpbf16ps zmm14, zmm17, dword ptr [{ap} + 384]{{1to16}}",
            "vdpbf16ps zmm15, zmm17, dword ptr [{ap} + 448]{{1to16}}",
            "add {ap}, 4",
            "add {b0}, 64",
            "add {b1}, 64",
            "dec {p}",
            "jnz 3b",
            "add {a}, 1024",
            "dec {k}",
            "jnz 2b",
            "vmovups [{c0} + 0], zmm0",
            "vmovups [{c0} + 64], zmm1",
            "vmovups [{c0} + 128], zmm2",
            "vmovups [{c0} + 192], zmm3",
            "vmovups [{c0} + 256], zmm4",
            "vmovups [{c0} + 320], zmm5",
            "vmovups [{c0} + 384], zmm6",
            "vmovups [{c0} + 448], zmm7",
            "vmovups [{c1} + 0], zmm8",
            "vmovups [{c1} + 64], zmm9",
            "vmovups [{c1} + 128], zmm10",
            "vmovups [{c1} + 192], zmm11",
            "vmovups [{c1} + 256], zmm12",
            "vmovups [{c1} + 320], zmm13",
            "vmovups [{c1} + 384], zmm14",
            "vmovups [{c1} + 448], zmm15",
            a = inout(reg) a_ptr,
            b0 = inout(reg) b0_ptr,
            b1 = inout(reg) b1_ptr,
            k = inout(reg) k_tiles,
            ap = out(reg) ap,
            p = out(reg) p,
            c0 = in(reg) c0,
            c1 = in(reg) c1,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _,
            options(nostack),
        );
    }
    let _ = (a_ptr, b0_ptr, b1_ptr, k_tiles, ap, p);
}

/// AVX-512 BF16 (`vdpbf16ps`) 16x16 kernel: multiplies all 16 rows of one
/// A-tile against 1 B-panel (`b0`) across all `k_tiles`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn gemm_16x16_avx512(
    mut a_ptr: *const u8,
    mut b0_ptr: *const u8,
    mut k_tiles: usize,
    c0: *mut f32,
) {
    if k_tiles == 0 {
        unsafe { std::ptr::write_bytes(c0, 0, 256) };
        return;
    }
    let mut ap: *const u8;
    let mut p: usize;
    unsafe {
        std::arch::asm!(
            "vxorps zmm0, zmm0, zmm0",
            "vxorps zmm1, zmm1, zmm1",
            "vxorps zmm2, zmm2, zmm2",
            "vxorps zmm3, zmm3, zmm3",
            "vxorps zmm4, zmm4, zmm4",
            "vxorps zmm5, zmm5, zmm5",
            "vxorps zmm6, zmm6, zmm6",
            "vxorps zmm7, zmm7, zmm7",
            "vxorps zmm8, zmm8, zmm8",
            "vxorps zmm9, zmm9, zmm9",
            "vxorps zmm10, zmm10, zmm10",
            "vxorps zmm11, zmm11, zmm11",
            "vxorps zmm12, zmm12, zmm12",
            "vxorps zmm13, zmm13, zmm13",
            "vxorps zmm14, zmm14, zmm14",
            "vxorps zmm15, zmm15, zmm15",
            "2:",
            "mov {p}, 16",
            "mov {ap}, {a}",
            "3:",
            "vmovdqa32 zmm16, [{b0}]",
            "vdpbf16ps zmm0, zmm16, dword ptr [{ap} + 0]{{1to16}}",
            "vdpbf16ps zmm1, zmm16, dword ptr [{ap} + 64]{{1to16}}",
            "vdpbf16ps zmm2, zmm16, dword ptr [{ap} + 128]{{1to16}}",
            "vdpbf16ps zmm3, zmm16, dword ptr [{ap} + 192]{{1to16}}",
            "vdpbf16ps zmm4, zmm16, dword ptr [{ap} + 256]{{1to16}}",
            "vdpbf16ps zmm5, zmm16, dword ptr [{ap} + 320]{{1to16}}",
            "vdpbf16ps zmm6, zmm16, dword ptr [{ap} + 384]{{1to16}}",
            "vdpbf16ps zmm7, zmm16, dword ptr [{ap} + 448]{{1to16}}",
            "vdpbf16ps zmm8, zmm16, dword ptr [{ap} + 512]{{1to16}}",
            "vdpbf16ps zmm9, zmm16, dword ptr [{ap} + 576]{{1to16}}",
            "vdpbf16ps zmm10, zmm16, dword ptr [{ap} + 640]{{1to16}}",
            "vdpbf16ps zmm11, zmm16, dword ptr [{ap} + 704]{{1to16}}",
            "vdpbf16ps zmm12, zmm16, dword ptr [{ap} + 768]{{1to16}}",
            "vdpbf16ps zmm13, zmm16, dword ptr [{ap} + 832]{{1to16}}",
            "vdpbf16ps zmm14, zmm16, dword ptr [{ap} + 896]{{1to16}}",
            "vdpbf16ps zmm15, zmm16, dword ptr [{ap} + 960]{{1to16}}",
            "add {ap}, 4",
            "add {b0}, 64",
            "dec {p}",
            "jnz 3b",
            "add {a}, 1024",
            "dec {k}",
            "jnz 2b",
            "vmovups [{c0} + 0], zmm0",
            "vmovups [{c0} + 64], zmm1",
            "vmovups [{c0} + 128], zmm2",
            "vmovups [{c0} + 192], zmm3",
            "vmovups [{c0} + 256], zmm4",
            "vmovups [{c0} + 320], zmm5",
            "vmovups [{c0} + 384], zmm6",
            "vmovups [{c0} + 448], zmm7",
            "vmovups [{c0} + 512], zmm8",
            "vmovups [{c0} + 576], zmm9",
            "vmovups [{c0} + 640], zmm10",
            "vmovups [{c0} + 704], zmm11",
            "vmovups [{c0} + 768], zmm12",
            "vmovups [{c0} + 832], zmm13",
            "vmovups [{c0} + 896], zmm14",
            "vmovups [{c0} + 960], zmm15",
            a = inout(reg) a_ptr,
            b0 = inout(reg) b0_ptr,
            k = inout(reg) k_tiles,
            ap = out(reg) ap,
            p = out(reg) p,
            c0 = in(reg) c0,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _,
            options(nostack),
        );
    }
    let _ = (a_ptr, b0_ptr, k_tiles, ap, p);
}

/// Core AMX-BF16 GEMM for 1 B-panel (`n <= 16`) using 4 C-tiles (`tmm0..tmm3`)
/// and 2 ping-pong A-tiles (`tmm4, tmm5`) to eliminate `tmm` WAW stalls.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn run_amx_bf16_1panel(
    a_tiles: *const u8,
    b0: *const u8,
    m: usize,
    k_tiles: usize,
    mut write_tile: impl FnMut(usize, usize, &[f32; 256]),
) {
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    match engine() {
        Bf16Engine::None => unreachable!("run_amx_bf16_1panel requires AVX-512 BF16 or AMX-BF16"),
        Bf16Engine::Avx512Bf16 => {
            let mut c0 = AlignedF32([0.0f32; 256]);
            let mut m_blk = 0usize;
            let mut m_tile_idx = 0usize;
            while m_blk < m {
                let rows_in_tile = (m - m_blk).min(16);
                let a0 = unsafe { a_tiles.add(m_tile_idx * m_tile_stride) };
                unsafe { gemm_16x16_avx512(a0, b0, k_tiles, c0.0.as_mut_ptr()) };
                write_tile(m_blk, rows_in_tile, &c0.0);
                m_blk += 16;
                m_tile_idx += 1;
            }
            return;
        }
        Bf16Engine::AmxBf16 => {}
    }
    let _tile_guard = unsafe { configure_tiles() };
    let mut c = [
        AlignedF32([0.0f32; 256]),
        AlignedF32([0.0f32; 256]),
        AlignedF32([0.0f32; 256]),
        AlignedF32([0.0f32; 256]),
    ];
    let stride64: usize = 64;

    let mut m_blk = 0usize;
    let mut m_tile_idx = 0usize;
    while m_blk < m {
        let rows_rem = m - m_blk;
        let num_tiles = rows_rem.div_ceil(16).min(4);
        let a_base = unsafe { a_tiles.add(m_tile_idx * m_tile_stride) };

        if num_tiles == 4 {
            unsafe {
                std::arch::asm!(
                    "tilezero tmm0",
                    "tilezero tmm1",
                    "tilezero tmm2",
                    "tilezero tmm3",
                    options(nostack),
                );
            }
            let a0 = a_base;
            let a1 = unsafe { a_base.add(m_tile_stride) };
            let a2 = unsafe { a_base.add(2 * m_tile_stride) };
            let a3 = unsafe { a_base.add(3 * m_tile_stride) };
            for kp in 0..k_tiles {
                let k_off = kp * A_TILE_BYTES;
                unsafe {
                    std::arch::asm!(
                        "tileloadd tmm7, [{b} + {st}*1]",
                        "tileloadd tmm4, [{a0} + {st}*1]",
                        "tileloadd tmm5, [{a1} + {st}*1]",
                        "tdpbf16ps tmm0, tmm4, tmm7",
                        "tileloadd tmm4, [{a2} + {st}*1]",
                        "tdpbf16ps tmm1, tmm5, tmm7",
                        "tileloadd tmm5, [{a3} + {st}*1]",
                        "tdpbf16ps tmm2, tmm4, tmm7",
                        "tdpbf16ps tmm3, tmm5, tmm7",
                        b = in(reg) b0.add(k_off),
                        a0 = in(reg) a0.add(k_off),
                        a1 = in(reg) a1.add(k_off),
                        a2 = in(reg) a2.add(k_off),
                        a3 = in(reg) a3.add(k_off),
                        st = in(reg) stride64,
                        options(nostack),
                    );
                }
            }
            unsafe {
                std::arch::asm!(
                    "tilestored [{c0} + {st}*1], tmm0",
                    "tilestored [{c1} + {st}*1], tmm1",
                    "tilestored [{c2} + {st}*1], tmm2",
                    "tilestored [{c3} + {st}*1], tmm3",
                    c0 = in(reg) c[0].0.as_mut_ptr(),
                    c1 = in(reg) c[1].0.as_mut_ptr(),
                    c2 = in(reg) c[2].0.as_mut_ptr(),
                    c3 = in(reg) c[3].0.as_mut_ptr(),
                    st = in(reg) stride64,
                    options(nostack),
                );
            }
        } else {
            unsafe {
                match num_tiles {
                    3 => std::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        "tilezero tmm2",
                        options(nostack),
                    ),
                    2 => std::arch::asm!(
                        "tilezero tmm0",
                        "tilezero tmm1",
                        options(nostack),
                    ),
                    _ => std::arch::asm!(
                        "tilezero tmm0",
                        options(nostack),
                    ),
                }
            }
            for kp in 0..k_tiles {
                let k_off = kp * A_TILE_BYTES;
                unsafe {
                    std::arch::asm!(
                        "tileloadd tmm7, [{b} + {st}*1]",
                        b = in(reg) b0.add(k_off),
                        st = in(reg) stride64,
                        options(nostack),
                    );
                }
                for t in 0..num_tiles {
                    unsafe {
                        let a_ptr = a_base.add(t * m_tile_stride + k_off);
                        match t {
                            0 => std::arch::asm!(
                                "tileloadd tmm4, [{a} + {st}*1]",
                                "tdpbf16ps tmm0, tmm4, tmm7",
                                a = in(reg) a_ptr,
                                st = in(reg) stride64,
                                options(nostack),
                            ),
                            1 => std::arch::asm!(
                                "tileloadd tmm5, [{a} + {st}*1]",
                                "tdpbf16ps tmm1, tmm5, tmm7",
                                a = in(reg) a_ptr,
                                st = in(reg) stride64,
                                options(nostack),
                            ),
                            _ => std::arch::asm!(
                                "tileloadd tmm4, [{a} + {st}*1]",
                                "tdpbf16ps tmm2, tmm4, tmm7",
                                a = in(reg) a_ptr,
                                st = in(reg) stride64,
                                options(nostack),
                            ),
                        }
                    }
                }
            }
            for t in 0..num_tiles {
                unsafe {
                    let c_ptr = c[t].0.as_mut_ptr();
                    match t {
                        0 => std::arch::asm!(
                            "tilestored [{c} + {st}*1], tmm0",
                            c = in(reg) c_ptr,
                            st = in(reg) stride64,
                            options(nostack),
                        ),
                        1 => std::arch::asm!(
                            "tilestored [{c} + {st}*1], tmm1",
                            c = in(reg) c_ptr,
                            st = in(reg) stride64,
                            options(nostack),
                        ),
                        _ => std::arch::asm!(
                            "tilestored [{c} + {st}*1], tmm2",
                            c = in(reg) c_ptr,
                            st = in(reg) stride64,
                            options(nostack),
                        ),
                    }
                }
            }
        }

        for t in 0..num_tiles {
            let rows_in_tile = (rows_rem - t * 16).min(16);
            write_tile(m_blk + t * 16, rows_in_tile, &c[t].0);
        }
        m_blk += num_tiles * 16;
        m_tile_idx += num_tiles;
    }

    drop(_tile_guard);
}

/// Core BF16 multi-panel GEMM over `num_panels` (`2..=MAX_PANELS`) B-panels:
/// blocks M in chunks of up to `M_BLK_TILES` (`512` rows) and runs `K_TILES_BLK`
/// (`32` K-tiles = `32 KB` per B-panel) as the outer loop over M-tile pairs and
/// B-panel pairs, keeping both the active B-panel K-strip and `(a0, a1)` hot in
/// L2 across all M rows while preserving exact increasing K accumulation order
/// and issuing `configure_tiles()` / `tilerelease` once per work item.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn run_amx_bf16_panels(
    a_tiles: *const u8,
    b_ptrs: &[*const u8],
    m: usize,
    k_tiles: usize,
    c_tiles: &mut Vec<AlignedF32<256>>,
    mut write_tile: impl FnMut(usize, usize, &[AlignedF32<256>]),
) {
    let num_panels = b_ptrs.len();
    debug_assert!((2..=MAX_PANELS).contains(&num_panels));
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    match engine() {
        Bf16Engine::None => unreachable!("run_amx_bf16_panels requires AVX-512 BF16 or AMX-BF16"),
        Bf16Engine::Avx512Bf16 => {
            if c_tiles.len() < num_panels {
                c_tiles.resize(num_panels, AlignedF32([0.0f32; 256]));
            }
            let c_lo = &mut c_tiles[..num_panels];
            let mut m_blk = 0usize;
            let mut m_tile_idx = 0usize;
            while m_blk < m {
                let rows_in_tile = (m - m_blk).min(16);
                let a0 = unsafe { a_tiles.add(m_tile_idx * m_tile_stride) };
                let mut p = 0usize;
                while p + 1 < num_panels {
                    unsafe {
                        gemm_8x32_avx512(
                            a0,
                            b_ptrs[p],
                            b_ptrs[p + 1],
                            k_tiles,
                            c_lo[p].0.as_mut_ptr(),
                            c_lo[p + 1].0.as_mut_ptr(),
                        );
                        if rows_in_tile > 8 {
                            gemm_8x32_avx512(
                                a0.add(8 * 64),
                                b_ptrs[p],
                                b_ptrs[p + 1],
                                k_tiles,
                                c_lo[p].0.as_mut_ptr().add(128),
                                c_lo[p + 1].0.as_mut_ptr().add(128),
                            );
                        }
                    }
                    p += 2;
                }
                if p < num_panels {
                    unsafe {
                        gemm_16x16_avx512(a0, b_ptrs[p], k_tiles, c_lo[p].0.as_mut_ptr());
                    }
                }
                write_tile(m_blk, rows_in_tile, c_lo);
                m_blk += 16;
                m_tile_idx += 1;
            }
            return;
        }
        Bf16Engine::AmxBf16 => {}
    }

    let max_m_tiles = m.div_ceil(16).min(M_BLK_TILES);
    let needed = max_m_tiles * num_panels;
    if c_tiles.len() < needed {
        c_tiles.resize(needed, AlignedF32([0.0f32; 256]));
    }

    let _tile_guard = unsafe { configure_tiles() };

    let mut m_start = 0usize;
    let mut m_tile_base = 0usize;
    while m_start < m {
        let m_block_rows = (m - m_start).min(M_BLK_TILES * 16);
        let m_block_tiles = m_block_rows.div_ceil(16);
        let c_block = &mut c_tiles[..m_block_tiles * num_panels];

        if k_tiles == 0 {
            for tile in c_block.iter_mut() {
                tile.0.fill(0.0);
            }
        } else {
            let mut kb = 0usize;
            while kb < k_tiles {
                let k_len = (k_tiles - kb).min(K_TILES_BLK);
                let k_off = kb * A_TILE_BYTES;
                let acc = kb > 0;

                let mut mt = 0usize;
                while mt < m_block_tiles {
                    let has_second = mt + 1 < m_block_tiles;
                    let a0_k = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_off) };
                    let a1_k = has_second.then(|| unsafe { a0_k.add(m_tile_stride) });

                    if has_second {
                        let (lo_all, hi_all) = c_block[mt * num_panels..(mt + 2) * num_panels]
                            .split_at_mut(num_panels);
                        let mut p = 0usize;
                        while p + 1 < num_panels {
                            let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                            let (hi_left, hi_right) = hi_all.split_at_mut(p + 1);
                            unsafe {
                                gemm_block_2x2_acc(
                                    a0_k,
                                    a1_k,
                                    b_ptrs[p].add(k_off),
                                    b_ptrs[p + 1].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_left[p],
                                    &mut lo_right[0],
                                    &mut hi_left[p],
                                    &mut hi_right[0],
                                );
                            }
                            p += 2;
                        }
                        if p < num_panels {
                            unsafe {
                                gemm_block_2x1_acc(
                                    a0_k,
                                    a1_k,
                                    b_ptrs[p].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_all[p],
                                    &mut hi_all[p],
                                );
                            }
                        }
                        mt += 2;
                    } else {
                        let lo_all = &mut c_block[mt * num_panels..(mt + 1) * num_panels];
                        let mut dummy_hi = AlignedF32([0.0f32; 256]);
                        let mut dummy_hi2 = AlignedF32([0.0f32; 256]);
                        let mut p = 0usize;
                        while p + 1 < num_panels {
                            let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                            unsafe {
                                gemm_block_2x2_acc(
                                    a0_k,
                                    None,
                                    b_ptrs[p].add(k_off),
                                    b_ptrs[p + 1].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_left[p],
                                    &mut lo_right[0],
                                    &mut dummy_hi,
                                    &mut dummy_hi2,
                                );
                            }
                            p += 2;
                        }
                        if p < num_panels {
                            unsafe {
                                gemm_block_2x1_acc(
                                    a0_k,
                                    None,
                                    b_ptrs[p].add(k_off),
                                    k_len,
                                    acc,
                                    &mut lo_all[p],
                                    &mut dummy_hi,
                                );
                            }
                        }
                        mt += 1;
                    }
                }
                kb += k_len;
            }
        }

        for mt in 0..m_block_tiles {
            let row_base = m_start + mt * 16;
            let rows_in_tile = (m - row_base).min(16);
            write_tile(
                row_base,
                rows_in_tile,
                &c_block[mt * num_panels..(mt + 1) * num_panels],
            );
        }
        m_start += m_block_rows;
        m_tile_base += m_block_tiles;
    }

    drop(_tile_guard);
}

/// Projects `n` (`<= MAX_TILE_N`) weight rows `first..first+n` against all `m`
/// pre-packed AMX-BF16 activation rows `a_tiles` (`a_tiles_bytes(m, k)` bytes),
/// decoding weights once and streaming each activation row's `n` outputs to
/// `publish(row, projected)`.
#[inline]
pub fn tile_bf16_stream(
    weights: &Weights<'_>,
    first: usize,
    n: usize,
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::tile_bf16_stream requires AVX-512 BF16 or AMX-BF16");
        let k = weights.k();
        assert!(n <= MAX_TILE_N && a_tiles.len() == a_tiles_bytes(m, k));
        if n == 0 || m == 0 {
            return;
        }
        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles * A_TILE_K;

        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if n <= 16 {
                sc.prepare_panel(0, weights, first, n, k, k_tiles, k_pad);
                unsafe {
                    run_amx_bf16_1panel(
                        a_tiles.as_ptr(),
                        sc.b_panels[0].as_ptr().cast::<u8>(),
                        m,
                        k_tiles,
                        |m_row, rows_in_tile, c| {
                            for r in 0..rows_in_tile {
                                publish(m_row + r, &c[r * 16..r * 16 + n]);
                            }
                        },
                    );
                }
            } else {
                let num_panels = n.div_ceil(16);
                for p in 0..num_panels {
                    let cols = (n - p * 16).min(16);
                    sc.prepare_panel(p, weights, first + p * 16, cols, k, k_tiles, k_pad);
                }
                let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                for p in 0..num_panels {
                    b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                }
                let mut row_buf = [0.0f32; MAX_TILE_N];
                unsafe {
                    run_amx_bf16_panels(
                        a_tiles.as_ptr(),
                        &b_ptrs[..num_panels],
                        m,
                        k_tiles,
                        &mut sc.c_tiles,
                        |m_row, rows_in_tile, panel_cs| {
                            for r in 0..rows_in_tile {
                                for (p, c_panel) in panel_cs.iter().enumerate() {
                                    let cols = (n - p * 16).min(16);
                                    row_buf[p * 16..p * 16 + cols]
                                        .copy_from_slice(&c_panel.0[r * 16..r * 16 + cols]);
                                }
                                publish(m_row + r, &row_buf[..n]);
                            }
                        },
                    );
                }
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (weights, first, n, a_tiles, m, &mut publish);
        unreachable!("amx::tile_bf16_stream called without AMX-BF16");
    }
}

/// Projects `n` (`<= MAX_TILE_N`) weight rows `first..first+n` against `m`
/// pre-packed AMX-BF16 activation rows `a_tiles` (`a_tiles_bytes(m, k)` bytes)
/// into `out` (`m * n`).
#[inline]
pub fn tile_bf16(weights: &Weights<'_>, first: usize, a_tiles: &[u8], m: usize, out: &mut [f32]) {
    let n = out.len() / m;
    assert_eq!(n * m, out.len());
    tile_bf16_stream(weights, first, n, a_tiles, m, |row, projected| {
        out[row * n..(row + 1) * n].copy_from_slice(projected);
    });
}

/// Projects two paired weight blocks (`n <= MAX_TILE_N` rows each, e.g. gate
/// and up) against all `m` pre-packed AMX-BF16 activation rows `a_tiles`,
/// decoding weights once and reusing each A block across all panels in L2.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn tile_pair_bf16_stream(
    first: &Weights<'_>,
    first_from: usize,
    second: &Weights<'_>,
    second_from: usize,
    n: usize,
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32], &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::tile_pair_bf16_stream requires AVX-512 BF16 or AMX-BF16");
        let k = first.k();
        assert!(n <= MAX_TILE_N && k == second.k() && a_tiles.len() == a_tiles_bytes(m, k));
        if n == 0 || m == 0 {
            return;
        }
        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles * A_TILE_K;

        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if n <= 8 {
                sc.prepare_paired_single_panel(first, first_from, second, second_from, n, k, k_tiles, k_pad);
                unsafe {
                    run_amx_bf16_1panel(
                        a_tiles.as_ptr(),
                        sc.b_panels[0].as_ptr().cast::<u8>(),
                        m,
                        k_tiles,
                        |m_row, rows_in_tile, c| {
                            for r in 0..rows_in_tile {
                                publish(
                                    m_row + r,
                                    &c[r * 16..r * 16 + n],
                                    &c[r * 16 + n..r * 16 + 2 * n],
                                );
                            }
                        },
                    );
                }
            } else {
                let half = n.div_ceil(16);
                let num_panels = 2 * half;
                for p in 0..half {
                    let cols = (n - p * 16).min(16);
                    sc.prepare_panel(p, first, first_from + p * 16, cols, k, k_tiles, k_pad);
                    sc.prepare_panel(half + p, second, second_from + p * 16, cols, k, k_tiles, k_pad);
                }
                let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                for p in 0..num_panels {
                    b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                }
                let mut row_first = [0.0f32; MAX_TILE_N];
                let mut row_second = [0.0f32; MAX_TILE_N];
                unsafe {
                    run_amx_bf16_panels(
                        a_tiles.as_ptr(),
                        &b_ptrs[..num_panels],
                        m,
                        k_tiles,
                        &mut sc.c_tiles,
                        |m_row, rows_in_tile, panel_cs| {
                            for r in 0..rows_in_tile {
                                for p in 0..half {
                                    let cols = (n - p * 16).min(16);
                                    row_first[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[p].0[r * 16..r * 16 + cols]);
                                    row_second[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[half + p].0[r * 16..r * 16 + cols]);
                                }
                                publish(m_row + r, &row_first[..n], &row_second[..n]);
                            }
                        },
                    );
                }
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (first, first_from, second, second_from, n, a_tiles, m, &mut publish);
        unreachable!("amx::tile_pair_bf16_stream called without AMX-BF16");
    }
}

// ---------------------------------------------------------------------------
// Intel AMX-INT8 (`tdpbssd`) group-quantized tiled projection (K_GROUP = 512)
// ---------------------------------------------------------------------------

/// Number of `64`-element AMX-INT8 K-tiles per quantization group (`8` = `512`
/// elements per group, coalescing pairs of 256-element weight superblocks to
/// halve `tilezero`/`tilestored`/F32-scale accumulation overhead vs 256).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_GROUP_I8_TILES: usize = 8;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_GROUP_I8: usize = K_GROUP_I8_TILES * A_TILE_I8_K;

/// Weight superblock width emitted by `Weights::decode_b_panel_i8_256`.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
const K_SUBGROUP_I8: usize = 256;

/// Single-owner checked layout for AMX-INT8 packed activation tiles plus
/// trailing per-group F32 scales (`scales_off + n_groups * m * 4 <= total_bytes`).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[derive(Clone, Copy)]
struct I8ActivationLayout {
    k_tiles: usize,
    n_groups: usize,
    scales_off: usize,
    scales_len: usize,
    total_bytes: usize,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl I8ActivationLayout {
    #[inline]
    fn compute(m: usize, k: usize) -> Self {
        let m_tiles = m.div_ceil(A_TILE_ROWS);
        let k_tiles = k.div_ceil(A_TILE_I8_K);
        let tiles_bytes = m_tiles
            .checked_mul(k_tiles)
            .and_then(|t| t.checked_mul(A_TILE_BYTES))
            .expect("I8ActivationLayout tiles_bytes overflow");
        let scales_off = tiles_bytes
            .checked_add(63)
            .map(|x| x & !63)
            .expect("I8ActivationLayout scales_off overflow");
        let n_groups = k.div_ceil(K_GROUP_I8);
        let scales_len = n_groups
            .checked_mul(m)
            .expect("I8ActivationLayout scales_len overflow");
        let scales_bytes = scales_len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("I8ActivationLayout scales_bytes overflow");
        let total_bytes = scales_off
            .checked_add(scales_bytes)
            .expect("I8ActivationLayout total_bytes overflow");
        Self {
            k_tiles,
            n_groups,
            scales_off,
            scales_len,
            total_bytes,
        }
    }
}

/// Validated view over packed AMX-INT8 activation tiles and aligned F32 scales.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct I8ActivationView<'a> {
    layout: I8ActivationLayout,
    tiles_ptr: *const u8,
    scales: &'a [f32],
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl<'a> I8ActivationView<'a> {
    #[inline]
    fn parse(caller: &str, a_tiles: &'a [u8], m: usize, k: usize) -> Self {
        let layout = I8ActivationLayout::compute(m, k);
        assert!(
            a_tiles.len() >= layout.total_bytes,
            "{caller} a_tiles too short: {} < {} (m={m}, k={k})",
            a_tiles.len(),
            layout.total_bytes,
        );
        let scales_ptr = unsafe { a_tiles.as_ptr().add(layout.scales_off) };
        assert!(
            (scales_ptr as usize).is_multiple_of(std::mem::align_of::<f32>()),
            "{caller} a_tiles scales pointer must be 4-byte aligned (got {scales_ptr:p})",
        );
        // SAFETY: `scales_ptr` is verified 4-byte aligned and `a_tiles` holds
        // at least `layout.scales_off + layout.scales_len * 4 <= a_tiles.len()` bytes.
        let scales = unsafe {
            std::slice::from_raw_parts(scales_ptr.cast::<f32>(), layout.scales_len)
        };
        Self {
            layout,
            tiles_ptr: a_tiles.as_ptr(),
            scales,
        }
    }
}

/// Single-owner subnormal-safe AMX-INT8 group scale computation routed through
/// `seismic_lang::cpu::scale_on::<F32Grid>`.
///
/// Returns `(scale, fast_inv)`:
/// - Non-finite `amax` (`!amax.is_finite()`): `(f32::NAN, None)`
/// - Zero `amax` (`amax == 0.0`): `(0.0, None)`
/// - Finite `amax > 0.0`: `scale = scale_on::<F32Grid>(amax) > 0.0` (guaranteed
///   `amax / scale <= 127.0`), with `fast_inv = Some(1.0 / scale)` when
///   `scale >= f32::MIN_POSITIVE` (normal scale, so `1.0 / scale` is finite for
///   SIMD `v * inv`), or `None` when `scale` is subnormal (callers quantize via
///   `seismic_lang::cpu::code(v, scale)` in `f64`).
#[inline(always)]
pub(crate) fn i8_group_scale(amax: f32) -> (f32, Option<f32>) {
    if !amax.is_finite() {
        return (f32::NAN, None);
    }
    if amax == 0.0 {
        return (0.0, None);
    }
    let scale = seismic_lang::cpu::scale_on::<seismic_lang::cpu::F32Grid>(amax);
    let fast_inv = (scale >= f32::MIN_POSITIVE).then_some(1.0 / scale);
    (scale, fast_inv)
}

/// Packs one whole F32 activation row `row` (`values.len() == k`) into
/// `16 x 64` `i8` AMX A-tiles plus its per-group (`K_GROUP_I8 = 512`) F32
/// scales inside `out_base` (at least `I8ActivationLayout::compute(m, k).total_bytes`
/// writable bytes, 4-byte aligned).
///
/// # Safety
/// - `int8_available()` is true and `use_int8(m, k)` holds.
/// - `out_base` is 4-byte aligned and points to at least
///   `I8ActivationLayout::compute(m, k).total_bytes` writable bytes.
/// - No other thread concurrently writes row `row` in `out_base`.
#[inline]
pub unsafe fn pack_a_row_i8(
    values: &[f32],
    row: usize,
    m: usize,
    k: usize,
    out_base: *mut u8,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        debug_assert!(values.len() == k && row < m && k >= 64);
        let layout = I8ActivationLayout::compute(m, k);
        debug_assert!(layout.total_bytes <= a_tiles_bytes(m, k));
        debug_assert!((out_base as usize).is_multiple_of(std::mem::align_of::<f32>()));
        unsafe {
            pack_a_row_i8_avx512(values, row, m, k, out_base, layout.scales_off);
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (values, row, m, k, out_base);
        unreachable!("amx::pack_a_row_i8 called without AMX-INT8");
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn pack_a_row_i8_avx512(
    values: &[f32],
    row: usize,
    m: usize,
    k: usize,
    out_base: *mut u8,
    scales_off: usize,
) {
    use std::arch::x86_64::*;
    let k_tiles = k.div_ceil(A_TILE_I8_K);
    let n_groups = k.div_ceil(K_GROUP_I8);
    let m_tile = row / A_TILE_ROWS;
    let row_in_tile = row % A_TILE_ROWS;
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    let scales_base = unsafe { out_base.add(scales_off).cast::<f32>() };
    let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
    let vinf = _mm512_set1_ps(f32::INFINITY);

    for g in 0..n_groups {
        let g_start = g * K_GROUP_I8;
        let g_end = (g_start + K_GROUP_I8).min(k);
        let kt_start = g * K_GROUP_I8_TILES;
        let kt_end = (kt_start + K_GROUP_I8_TILES).min(k_tiles);

        let mut vmax = _mm512_setzero_ps();
        let mut nonfinite: u16 = 0;
        let mut c = g_start;
        while c + 16 <= g_end {
            let v = unsafe { _mm512_loadu_ps(values.as_ptr().add(c)) };
            let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
            nonfinite |= _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(av, vinf);
            vmax = _mm512_max_ps(vmax, av);
            c += 16;
        }
        let mut amax = _mm512_reduce_max_ps(vmax);
        let mut has_nonfinite = nonfinite != 0;
        while c < g_end {
            let v = values[c];
            if !v.is_finite() {
                has_nonfinite = true;
            }
            amax = amax.max(v.abs());
            c += 1;
        }

        let scale_ptr = unsafe { scales_base.add(g * m + row) };
        let (scale, fast_inv) = if has_nonfinite {
            (f32::NAN, None)
        } else {
            i8_group_scale(amax)
        };
        if has_nonfinite || amax == 0.0 {
            // Nonfinite groups write `f32::NAN` to `a_scales[g * m + row]` so
            // `tile_i8_stream` / `tile_pair_i8_stream` route that row through
            // exact IEEE-754 F32 dot from the original activations and decoded
            // weights (preserving `+Inf + (-Inf) = NaN`, `Inf * 0 = NaN`, and
            // exact `±Inf` signs with zero fast-path overhead).
            unsafe { scale_ptr.write(scale) };
            for kt in kt_start..kt_end {
                let dst = unsafe {
                    out_base.add(m_tile * m_tile_stride + kt * A_TILE_BYTES + row_in_tile * 64)
                };
                unsafe { std::ptr::write_bytes(dst, 0, 64) };
            }
            continue;
        }

        unsafe { scale_ptr.write(scale) };
        if let Some(inv) = fast_inv {
            let vinv = _mm512_set1_ps(inv);
            for kt in kt_start..kt_end {
                let k_base = kt * 64;
                let dst = unsafe {
                    out_base.add(m_tile * m_tile_stride + kt * A_TILE_BYTES + row_in_tile * 64)
                };
                if k_base + 64 <= k {
                    for off in (0..64).step_by(16) {
                        let v = unsafe { _mm512_loadu_ps(values.as_ptr().add(k_base + off)) };
                        let vi = _mm512_cvtps_epi32(_mm512_mul_ps(v, vinv));
                        let vb = _mm512_cvtsepi32_epi8(vi);
                        unsafe { _mm_storeu_si128(dst.add(off).cast::<__m128i>(), vb) };
                    }
                } else {
                    let mut tile_row = [0i8; 64];
                    let rem = k - k_base;
                    for off in 0..rem {
                        tile_row[off] = (values[k_base + off] * inv)
                            .round_ties_even()
                            .clamp(-127.0, 127.0) as i8;
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(tile_row.as_ptr().cast::<u8>(), dst, 64);
                    }
                }
            }
        } else {
            for kt in kt_start..kt_end {
                let k_base = kt * 64;
                let dst = unsafe {
                    out_base.add(m_tile * m_tile_stride + kt * A_TILE_BYTES + row_in_tile * 64)
                };
                let mut tile_row = [0i8; 64];
                let rem = (k - k_base).min(64);
                for off in 0..rem {
                    tile_row[off] = seismic_lang::cpu::code(values[k_base + off], scale);
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(tile_row.as_ptr().cast::<u8>(), dst, 64);
                }
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct AlignedI32<const N: usize>([i32; N]);

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn rescale_b_panel_rows_avx512(
    rows: &mut [[u32; 16]],
    ratios: &[f32; 16],
    expand4: std::arch::x86_64::__m512i,
) {
    use std::arch::x86_64::*;
    let vr0 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr()) }));
    let vr1 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr().add(4)) }));
    let vr2 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr().add(8)) }));
    let vr3 = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(unsafe { _mm_loadu_ps(ratios.as_ptr().add(12)) }));
    for row in rows.iter_mut() {
        let ptr = row.as_mut_ptr().cast::<u8>();
        let q0 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.cast::<__m128i>()) })),
            vr0,
        )));
        let q1 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.add(16).cast::<__m128i>()) })),
            vr1,
        )));
        let q2 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.add(32).cast::<__m128i>()) })),
            vr2,
        )));
        let q3 = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(unsafe { _mm_loadu_si128(ptr.add(48).cast::<__m128i>()) })),
            vr3,
        )));
        unsafe {
            _mm_storeu_si128(ptr.cast::<__m128i>(), q0);
            _mm_storeu_si128(ptr.add(16).cast::<__m128i>(), q1);
            _mm_storeu_si128(ptr.add(32).cast::<__m128i>(), q2);
            _mm_storeu_si128(ptr.add(48).cast::<__m128i>(), q3);
        }
    }
}

/// Coalesces pairs of 256-element B-panel groups into 512-element groups in
/// place, rescaling each column's smaller-scale half to the pair's shared
/// maximum scale (`s_new[c] = max(s0[c], s1[c])`). Trailing unpaired 256-groups
/// are carried through unchanged.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn coalesce_b_panel_i8_pairs_avx512(
    b_panel: &mut [[u32; 16]],
    scales_256: &[[f32; 16]],
    scales_512: &mut [[f32; 16]],
) {
    use std::arch::x86_64::_mm512_set_epi32;
    let n_groups_256 = scales_256.len();
    let n_groups_512 = scales_512.len();
    debug_assert_eq!(n_groups_512, n_groups_256.div_ceil(2));
    let dwords_len = b_panel.len();
    let expand4 = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    for g in 0..n_groups_512 {
        let g0 = 2 * g;
        let g1 = g0 + 1;
        if g1 >= n_groups_256 {
            scales_512[g] = scales_256[g0];
            continue;
        }
        let s0 = scales_256[g0];
        let s1 = scales_256[g1];
        let mut s_new = [0.0f32; 16];
        let mut r0 = [1.0f32; 16];
        let mut r1 = [1.0f32; 16];
        let mut rescale0 = false;
        let mut rescale1 = false;
        for c in 0..16 {
            let a = s0[c];
            let b = s1[c];
            if !a.is_finite() || !b.is_finite() {
                s_new[c] = f32::NAN;
                r0[c] = 0.0;
                r1[c] = 0.0;
                rescale0 = true;
                rescale1 = true;
            } else {
                let m = a.max(b);
                s_new[c] = m;
                if m == 0.0 {
                    r0[c] = 0.0;
                    r1[c] = 0.0;
                } else {
                    if a < m {
                        r0[c] = a / m;
                        rescale0 = true;
                    }
                    if b < m {
                        r1[c] = b / m;
                        rescale1 = true;
                    }
                }
            }
        }
        scales_512[g] = s_new;
        if rescale0 {
            let start0 = g0 * 64;
            let end0 = (start0 + 64).min(dwords_len);
            unsafe { rescale_b_panel_rows_avx512(&mut b_panel[start0..end0], &r0, expand4) };
        }
        if rescale1 {
            let start1 = g1 * 64;
            let end1 = (start1 + 64).min(dwords_len);
            unsafe { rescale_b_panel_rows_avx512(&mut b_panel[start1..end1], &r1, expand4) };
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
struct AmxInt8Scratch {
    b_panels: [Vec<BTileRow>; MAX_PANELS],
    /// Per-group weight scales: `b_scales[panel_idx][g]` holds 16 column scales.
    b_scales: [Vec<[f32; 16]>; MAX_PANELS],
    /// Temporary 256-element subgroup scales decoded before pairwise coalescing to 512.
    b_scales_256: Vec<[f32; 16]>,
    c_tiles: Vec<AlignedF32<256>>,
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
impl AmxInt8Scratch {
    fn new() -> Self {
        Self {
            b_panels: std::array::from_fn(|_| Vec::new()),
            b_scales: std::array::from_fn(|_| Vec::new()),
            b_scales_256: Vec::new(),
            c_tiles: Vec::new(),
        }
    }

    #[inline]
    fn prepare_panel_i8(
        &mut self,
        panel_idx: usize,
        weights: &Weights<'_>,
        first: usize,
        cols: usize,
        k: usize,
        k_tiles: usize,
    ) {
        debug_assert!(cols <= 16);
        let dwords_len = k_tiles * 16;
        let n_groups_256 = k.div_ceil(K_SUBGROUP_I8);
        let n_groups = k.div_ceil(K_GROUP_I8);
        let panel = &mut self.b_panels[panel_idx];
        if panel.len() < dwords_len {
            panel.resize(dwords_len, BTileRow([0u32; 16]));
        }
        if self.b_scales_256.len() < n_groups_256 {
            self.b_scales_256.resize(n_groups_256, [0.0; 16]);
        }
        let scales = &mut self.b_scales[panel_idx];
        if scales.len() < n_groups {
            scales.resize(n_groups, [0.0; 16]);
        }
        const { assert!(std::mem::size_of::<BTileRow>() == std::mem::size_of::<[u32; 16]>()) };
        let b_panel = unsafe {
            std::slice::from_raw_parts_mut(panel.as_mut_ptr().cast::<[u32; 16]>(), dwords_len)
        };
        weights.decode_b_panel_i8_256(first, cols, b_panel, &mut self.b_scales_256[..n_groups_256]);
        unsafe {
            coalesce_b_panel_i8_pairs_avx512(
                b_panel,
                &self.b_scales_256[..n_groups_256],
                &mut scales[..n_groups],
            );
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
thread_local! {
    static SCRATCH_I8: RefCell<AmxInt8Scratch> = RefCell::new(AmxInt8Scratch::new());
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
unsafe fn accum_tile_i32_to_f32(
    c_i32: &AlignedI32<256>,
    c_f32: &mut AlignedF32<256>,
    a_scales: &[f32],
    b_scale: &[f32; 16],
    first_group: bool,
) {
    use std::arch::x86_64::*;
    let vbs = unsafe { _mm512_loadu_ps(b_scale.as_ptr()) };
    let rows = a_scales.len();
    if first_group {
        for r in 0..rows {
            let vas = _mm512_set1_ps(a_scales[r]);
            let vc = unsafe { _mm512_load_si512(c_i32.0.as_ptr().add(r * 16).cast::<__m512i>()) };
            let out = _mm512_mul_ps(_mm512_cvtepi32_ps(vc), _mm512_mul_ps(vas, vbs));
            unsafe { _mm512_store_ps(c_f32.0.as_mut_ptr().add(r * 16), out) };
        }
    } else {
        for r in 0..rows {
            let vas = _mm512_set1_ps(a_scales[r]);
            let vc = unsafe { _mm512_load_si512(c_i32.0.as_ptr().add(r * 16).cast::<__m512i>()) };
            let prev = unsafe { _mm512_load_ps(c_f32.0.as_ptr().add(r * 16)) };
            let out = _mm512_fmadd_ps(_mm512_cvtepi32_ps(vc), _mm512_mul_ps(vas, vbs), prev);
            unsafe { _mm512_store_ps(c_f32.0.as_mut_ptr().add(r * 16), out) };
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn accum_tile_pair_i32_to_f32(
    c0_i32: &AlignedI32<256>,
    c1_i32: &AlignedI32<256>,
    c0_f32: &mut AlignedF32<256>,
    c1_f32: &mut AlignedF32<256>,
    a_scales: &[f32],
    vbs0: std::arch::x86_64::__m512,
    vbs1: std::arch::x86_64::__m512,
    first_group: bool,
) {
    use std::arch::x86_64::*;
    let rows = a_scales.len();
    let p0_i = c0_i32.0.as_ptr();
    let p1_i = c1_i32.0.as_ptr();
    let p0_f = c0_f32.0.as_mut_ptr();
    let p1_f = c1_f32.0.as_mut_ptr();
    if first_group {
        for r in 0..rows {
            let off = r * 16;
            let vas = _mm512_set1_ps(unsafe { *a_scales.get_unchecked(r) });
            let vc0 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p0_i.add(off).cast::<__m512i>()) });
            let vc1 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p1_i.add(off).cast::<__m512i>()) });
            let out0 = _mm512_mul_ps(vc0, _mm512_mul_ps(vas, vbs0));
            let out1 = _mm512_mul_ps(vc1, _mm512_mul_ps(vas, vbs1));
            unsafe {
                _mm512_store_ps(p0_f.add(off), out0);
                _mm512_store_ps(p1_f.add(off), out1);
            }
        }
    } else {
        for r in 0..rows {
            let off = r * 16;
            let vas = _mm512_set1_ps(unsafe { *a_scales.get_unchecked(r) });
            let vc0 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p0_i.add(off).cast::<__m512i>()) });
            let vc1 = _mm512_cvtepi32_ps(unsafe { _mm512_load_si512(p1_i.add(off).cast::<__m512i>()) });
            let prev0 = unsafe { _mm512_load_ps(p0_f.add(off)) };
            let prev1 = unsafe { _mm512_load_ps(p1_f.add(off)) };
            let out0 = _mm512_fmadd_ps(vc0, _mm512_mul_ps(vas, vbs0), prev0);
            let out1 = _mm512_fmadd_ps(vc1, _mm512_mul_ps(vas, vbs1), prev1);
            unsafe {
                _mm512_store_ps(p0_f.add(off), out0);
                _mm512_store_ps(p1_f.add(off), out1);
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_amx_i8_panels(
    a_tiles: *const u8,
    a_scales: &[f32],
    b_ptrs: &[*const u8],
    b_scales: &[Vec<[f32; 16]>],
    m: usize,
    k_tiles: usize,
    n_groups: usize,
    c_tiles: &mut Vec<AlignedF32<256>>,
    mut write_tile: impl FnMut(usize, usize, &[AlignedF32<256>]),
) {
    use std::arch::x86_64::_mm512_loadu_ps;

    let num_panels = b_ptrs.len();
    debug_assert!((1..=MAX_PANELS).contains(&num_panels));
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    let total_m_tiles = m.div_ceil(16);
    let max_m_tiles = total_m_tiles.min(M_BLK_TILES);
    let needed = max_m_tiles * num_panels;
    if c_tiles.len() < needed {
        c_tiles.resize(needed, AlignedF32([0.0f32; 256]));
    }

    let _tile_guard = unsafe { configure_tiles() };
    let stride64: usize = 64;
    let mut t00 = AlignedI32([0i32; 256]);
    let mut t01 = AlignedI32([0i32; 256]);
    let mut t10 = AlignedI32([0i32; 256]);
    let mut t11 = AlignedI32([0i32; 256]);

    // Loop order: `m_block` (up to 32 M-tiles = 512 rows) -> `g` (K-group = 512)
    // -> `p` (B-panel pair) -> `mt` (inner M-tile pairs).
    // Keeps each `(p, p+1, g)` B-panel pair (16 KB) 100% resident in 48 KB L1D
    // across all 16 M-tile pairs, `a_tiles[m_block, g]` (<= 256 KB) resident in
    // 2 MB L2 across all B-panels, and `c_tiles` (<= 512 KB) resident in L2,
    // while preserving exact K-group accumulation order (`g = 0..n_groups`).
    let mut m_start = 0usize;
    let mut m_tile_base = 0usize;
    while m_start < m {
        let m_block_rows = (m - m_start).min(M_BLK_TILES * 16);
        let m_block_tiles = m_block_rows.div_ceil(16);
        let c_block = &mut c_tiles[..m_block_tiles * num_panels];

        if k_tiles == 0 {
            for tile in c_block.iter_mut() {
                tile.0.fill(0.0);
            }
        } else {
            for g in 0..n_groups {
                let first_group = g == 0;
                let kt_start = g * K_GROUP_I8_TILES;
                let kt_len = (k_tiles - kt_start).min(K_GROUP_I8_TILES);
                let k_byte_off = kt_start * A_TILE_BYTES;
                let a_sc_g = &a_scales[g * m..(g + 1) * m];

                let mut p = 0usize;
                while p + 1 < num_panels {
                    let b0_base = unsafe { b_ptrs[p].add(k_byte_off) };
                    let b1_base = unsafe { b_ptrs[p + 1].add(k_byte_off) };
                    let vbs0 = unsafe { _mm512_loadu_ps(b_scales[p][g].as_ptr()) };
                    let vbs1 = unsafe { _mm512_loadu_ps(b_scales[p + 1][g].as_ptr()) };

                    let mut mt = 0usize;
                    while mt < m_block_tiles {
                        let row0_idx = m_start + mt * 16;
                        let rows0 = (m - row0_idx).min(16);
                        let has_second = mt + 1 < m_block_tiles;
                        let a0_base = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_byte_off) };

                        if has_second {
                            let row1_idx = row0_idx + 16;
                            let rows1 = (m - row1_idx).min(16);
                            let a1_base = unsafe { a0_base.add(m_tile_stride) };
                            let (mut pa0, mut pa1, mut pb0, mut pb1, mut cnt) =
                                (a0_base, a1_base, b0_base, b1_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "tilezero tmm1",
                                    "tilezero tmm2",
                                    "tilezero tmm3",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "tileloadd tmm7, [{b1} + {st}*1]",
                                    "tdpbssd tmm1, tmm4, tmm7",
                                    "tileloadd tmm5, [{a1} + {st}*1]",
                                    "tdpbssd tmm2, tmm5, tmm6",
                                    "tdpbssd tmm3, tmm5, tmm7",
                                    "add {a0}, 1024",
                                    "add {a1}, 1024",
                                    "add {b0}, 1024",
                                    "add {b1}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    "tilestored [{c01} + {st}*1], tmm1",
                                    "tilestored [{c10} + {st}*1], tmm2",
                                    "tilestored [{c11} + {st}*1], tmm3",
                                    a0 = inout(reg) pa0,
                                    a1 = inout(reg) pa1,
                                    b0 = inout(reg) pb0,
                                    b1 = inout(reg) pb1,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    c01 = in(reg) t01.0.as_mut_ptr(),
                                    c10 = in(reg) t10.0.as_mut_ptr(),
                                    c11 = in(reg) t11.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pa1, pb0, pb1, cnt);
                            let (c_row0, c_row1) =
                                c_block[mt * num_panels..(mt + 2) * num_panels].split_at_mut(num_panels);
                            let (lo0, hi0) = c_row0.split_at_mut(p + 1);
                            let (lo1, hi1) = c_row1.split_at_mut(p + 1);
                            unsafe {
                                accum_tile_pair_i32_to_f32(
                                    &t00,
                                    &t01,
                                    &mut lo0[p],
                                    &mut hi0[0],
                                    &a_sc_g[row0_idx..row0_idx + rows0],
                                    vbs0,
                                    vbs1,
                                    first_group,
                                );
                                accum_tile_pair_i32_to_f32(
                                    &t10,
                                    &t11,
                                    &mut lo1[p],
                                    &mut hi1[0],
                                    &a_sc_g[row1_idx..row1_idx + rows1],
                                    vbs0,
                                    vbs1,
                                    first_group,
                                );
                            }
                            mt += 2;
                        } else {
                            let (mut pa0, mut pb0, mut pb1, mut cnt) = (a0_base, b0_base, b1_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "tilezero tmm1",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "tileloadd tmm7, [{b1} + {st}*1]",
                                    "tdpbssd tmm1, tmm4, tmm7",
                                    "add {a0}, 1024",
                                    "add {b0}, 1024",
                                    "add {b1}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    "tilestored [{c01} + {st}*1], tmm1",
                                    a0 = inout(reg) pa0,
                                    b0 = inout(reg) pb0,
                                    b1 = inout(reg) pb1,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    c01 = in(reg) t01.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pb0, pb1, cnt);
                            let c_row0 = &mut c_block[mt * num_panels..(mt + 1) * num_panels];
                            let (lo0, hi0) = c_row0.split_at_mut(p + 1);
                            unsafe {
                                accum_tile_pair_i32_to_f32(
                                    &t00,
                                    &t01,
                                    &mut lo0[p],
                                    &mut hi0[0],
                                    &a_sc_g[row0_idx..row0_idx + rows0],
                                    vbs0,
                                    vbs1,
                                    first_group,
                                );
                            }
                            mt += 1;
                        }
                    }
                    p += 2;
                }

                if p < num_panels {
                    let b0_base = unsafe { b_ptrs[p].add(k_byte_off) };
                    let bs0 = &b_scales[p][g];
                    let mut mt = 0usize;
                    while mt < m_block_tiles {
                        let row0_idx = m_start + mt * 16;
                        let rows0 = (m - row0_idx).min(16);
                        let has_second = mt + 1 < m_block_tiles;
                        let a0_base = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_byte_off) };
                        if has_second {
                            let row1_idx = row0_idx + 16;
                            let rows1 = (m - row1_idx).min(16);
                            let a1_base = unsafe { a0_base.add(m_tile_stride) };
                            let (mut pa0, mut pa1, mut pb0, mut cnt) = (a0_base, a1_base, b0_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "tilezero tmm2",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "tileloadd tmm5, [{a1} + {st}*1]",
                                    "tdpbssd tmm2, tmm5, tmm6",
                                    "add {a0}, 1024",
                                    "add {a1}, 1024",
                                    "add {b0}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    "tilestored [{c10} + {st}*1], tmm2",
                                    a0 = inout(reg) pa0,
                                    a1 = inout(reg) pa1,
                                    b0 = inout(reg) pb0,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    c10 = in(reg) t10.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pa1, pb0, cnt);
                            let (c_row0, c_row1) =
                                c_block[mt * num_panels..(mt + 2) * num_panels].split_at_mut(num_panels);
                            unsafe {
                                accum_tile_i32_to_f32(&t00, &mut c_row0[p], &a_sc_g[row0_idx..row0_idx + rows0], bs0, first_group);
                                accum_tile_i32_to_f32(&t10, &mut c_row1[p], &a_sc_g[row1_idx..row1_idx + rows1], bs0, first_group);
                            }
                            mt += 2;
                        } else {
                            let (mut pa0, mut pb0, mut cnt) = (a0_base, b0_base, kt_len);
                            unsafe {
                                std::arch::asm!(
                                    "tilezero tmm0",
                                    "2:",
                                    "tileloadd tmm4, [{a0} + {st}*1]",
                                    "tileloadd tmm6, [{b0} + {st}*1]",
                                    "tdpbssd tmm0, tmm4, tmm6",
                                    "add {a0}, 1024",
                                    "add {b0}, 1024",
                                    "dec {cnt}",
                                    "jnz 2b",
                                    "tilestored [{c00} + {st}*1], tmm0",
                                    a0 = inout(reg) pa0,
                                    b0 = inout(reg) pb0,
                                    cnt = inout(reg) cnt,
                                    c00 = in(reg) t00.0.as_mut_ptr(),
                                    st = in(reg) stride64,
                                    options(nostack),
                                );
                            }
                            let _ = (pa0, pb0, cnt);
                            unsafe {
                                accum_tile_i32_to_f32(
                                    &t00,
                                    &mut c_block[mt * num_panels + p],
                                    &a_sc_g[row0_idx..row0_idx + rows0],
                                    bs0,
                                    first_group,
                                );
                            }
                            mt += 1;
                        }
                    }
                }
            }
        }

        for mt in 0..m_block_tiles {
            let m_row = m_start + mt * 16;
            let rows_in_tile = (m - m_row).min(16);
            write_tile(m_row, rows_in_tile, &c_block[mt * num_panels..(mt + 1) * num_panels]);
        }
        m_start += m_block_rows;
        m_tile_base += m_block_tiles;
    }

    drop(_tile_guard);
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[inline]
fn exact_exceptional_dot_row(
    weights: &Weights<'_>,
    from: usize,
    n: usize,
    a_row: &[f32],
    w_buf: &mut Vec<f32>,
    out: &mut [f32],
) {
    let k = a_row.len();
    if w_buf.len() < k {
        w_buf.resize(k, 0.0);
    }
    let w_slice = &mut w_buf[..k];
    for col in 0..n {
        weights.decode_row(from + col, w_slice);
        let mut acc = 0.0f32;
        for (&a, &w) in a_row.iter().zip(w_slice.iter()) {
            acc += a * w;
        }
        out[col] = acc;
    }
}

/// Streaming Intel AMX-INT8 (`tdpbssd`) group-quantized (`K_GROUP = 512`)
/// projection of `n` (`<= MAX_TILE_N`) weight rows from `from` against `m`
/// activation rows packed by [`pack_a_row_i8`] (with original F32 rows `a_f32`
/// used only for rare nonfinite rows so IEEE-754 `±Inf`/`NaN` semantics are
/// exact), calling `publish(row, &proj[..n])`.
#[inline]
pub fn tile_i8_stream(
    weights: &Weights<'_>,
    from: usize,
    n: usize,
    a_f32: &[f32],
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(int8_available(), "amx::tile_i8_stream requires AMX-INT8");
        if m == 0 || n == 0 {
            return;
        }
        assert!(n <= MAX_TILE_N, "tile_i8_stream n ({n}) exceeds MAX_TILE_N ({MAX_TILE_N})");
        let k = weights.k();
        assert_eq!(a_f32.len(), m * k, "tile_i8_stream a_f32 length mismatch");
        let a_view = I8ActivationView::parse("tile_i8_stream", a_tiles, m, k);
        let (k_tiles, n_groups) = (a_view.layout.k_tiles, a_view.layout.n_groups);
        let num_panels = n.div_ceil(16);
        let a_scales = a_view.scales;
        let any_nonfinite = a_scales.iter().any(|s| !s.is_finite());

        SCRATCH_I8.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            for p in 0..num_panels {
                let cols = (n - p * 16).min(16);
                sc.prepare_panel_i8(p, weights, from + p * 16, cols, k, k_tiles);
            }
            let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
            for p in 0..num_panels {
                b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
            }
            let mut row_buf = [0.0f32; MAX_TILE_N];
            let mut exc_w = Vec::new();
            unsafe {
                run_amx_i8_panels(
                    a_view.tiles_ptr,
                    a_scales,
                    &b_ptrs[..num_panels],
                    &sc.b_scales[..num_panels],
                    m,
                    k_tiles,
                    n_groups,
                    &mut sc.c_tiles,
                    |m_row, rows_in_tile, panel_cs| {
                        for r in 0..rows_in_tile {
                            let row = m_row + r;
                            if any_nonfinite
                                && (0..n_groups).any(|g| !a_scales[g * m + row].is_finite())
                            {
                                exact_exceptional_dot_row(
                                    weights,
                                    from,
                                    n,
                                    &a_f32[row * k..(row + 1) * k],
                                    &mut exc_w,
                                    &mut row_buf[..n],
                                );
                            } else {
                                for (p, c_panel) in panel_cs.iter().enumerate() {
                                    let cols = (n - p * 16).min(16);
                                    row_buf[p * 16..p * 16 + cols]
                                        .copy_from_slice(&c_panel.0[r * 16..r * 16 + cols]);
                                }
                            }
                            publish(row, &row_buf[..n]);
                        }
                    },
                );
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (weights, from, n, a_f32, a_tiles, m, &mut publish);
        unreachable!("amx::tile_i8_stream called without AMX-INT8");
    }
}

/// Streaming paired Intel AMX-INT8 (`tdpbssd`) group-quantized (`K_GROUP = 512`)
/// projection of two matrices (`first`, `second`, `n <= MAX_TILE_N` rows each)
/// sharing `a_tiles` (`pack_a_row_i8`, with original F32 rows `a_f32` used only
/// for rare nonfinite rows), calling `publish(row, &a[..n], &b[..n])`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn tile_pair_i8_stream(
    first: &Weights<'_>,
    first_from: usize,
    second: &Weights<'_>,
    second_from: usize,
    n: usize,
    a_f32: &[f32],
    a_tiles: &[u8],
    m: usize,
    mut publish: impl FnMut(usize, &[f32], &[f32]),
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(int8_available(), "amx::tile_pair_i8_stream requires AMX-INT8");
        if m == 0 || n == 0 {
            return;
        }
        assert!(n <= MAX_TILE_N, "tile_pair_i8_stream n ({n}) exceeds MAX_TILE_N ({MAX_TILE_N})");
        let k = first.k();
        assert_eq!(second.k(), k, "paired weights must have matching K");
        assert_eq!(a_f32.len(), m * k, "tile_pair_i8_stream a_f32 length mismatch");
        let a_view = I8ActivationView::parse("tile_pair_i8_stream", a_tiles, m, k);
        let (k_tiles, n_groups) = (a_view.layout.k_tiles, a_view.layout.n_groups);
        let half = n.div_ceil(16);
        let num_panels = 2 * half;
        let a_scales = a_view.scales;
        let any_nonfinite = a_scales.iter().any(|s| !s.is_finite());

        SCRATCH_I8.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            for p in 0..half {
                let cols = (n - p * 16).min(16);
                sc.prepare_panel_i8(p, first, first_from + p * 16, cols, k, k_tiles);
                sc.prepare_panel_i8(half + p, second, second_from + p * 16, cols, k, k_tiles);
            }
            let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
            for p in 0..num_panels {
                b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
            }
            let mut row_first = [0.0f32; MAX_TILE_N];
            let mut row_second = [0.0f32; MAX_TILE_N];
            let mut exc_w = Vec::new();
            unsafe {
                run_amx_i8_panels(
                    a_view.tiles_ptr,
                    a_scales,
                    &b_ptrs[..num_panels],
                    &sc.b_scales[..num_panels],
                    m,
                    k_tiles,
                    n_groups,
                    &mut sc.c_tiles,
                    |m_row, rows_in_tile, panel_cs| {
                        for r in 0..rows_in_tile {
                            let row = m_row + r;
                            if any_nonfinite
                                && (0..n_groups).any(|g| !a_scales[g * m + row].is_finite())
                            {
                                let a_row = &a_f32[row * k..(row + 1) * k];
                                exact_exceptional_dot_row(
                                    first,
                                    first_from,
                                    n,
                                    a_row,
                                    &mut exc_w,
                                    &mut row_first[..n],
                                );
                                exact_exceptional_dot_row(
                                    second,
                                    second_from,
                                    n,
                                    a_row,
                                    &mut exc_w,
                                    &mut row_second[..n],
                                );
                            } else {
                                for p in 0..half {
                                    let cols = (n - p * 16).min(16);
                                    row_first[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[p].0[r * 16..r * 16 + cols]);
                                    row_second[p * 16..p * 16 + cols]
                                        .copy_from_slice(&panel_cs[half + p].0[r * 16..r * 16 + cols]);
                                }
                            }
                            publish(row, &row_first[..n], &row_second[..n]);
                        }
                    },
                );
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (first, first_from, second, second_from, n, a_f32, a_tiles, m, &mut publish);
        unreachable!("amx::tile_pair_i8_stream called without AMX-INT8");
    }
}

#[inline(always)]
fn check_f32_matrix(name: &str, slice: &[f32], rows: usize, width: usize, stride: usize) {
    assert!(stride >= width, "{name} stride ({stride}) smaller than width ({width})");
    if rows == 0 || width == 0 {
        return;
    }
    let required = (rows - 1)
        .checked_mul(stride)
        .and_then(|off| off.checked_add(width))
        .unwrap_or_else(|| panic!("{name} matrix extent overflow"));
    assert!(
        slice.len() >= required,
        "{name} slice too short: len {} < required {required}",
        slice.len()
    );
}

/// Fast single-pass AVX-512 packing of row-major F32 `a[m, k]` (stride `lda`)
/// into contiguous `16 x 32` BF16 AMX A-tiles (`out`), keeping the outer `row`
/// and `kp` loops inside the `#[target_feature]` boundary.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn pack_a_f32_matrix_avx512(a: *const f32, m: usize, k: usize, lda: usize, out: *mut u8) {
    let k_tiles = k.div_ceil(A_TILE_K);
    for row in 0..m {
        let m_tile = row / A_TILE_ROWS;
        let m_sub = row % A_TILE_ROWS;
        let tile_row_base = unsafe { out.add(m_tile * k_tiles * A_TILE_BYTES) };
        let is_tail_pad = row + 1 == m && m_sub + 1 < A_TILE_ROWS;
        let src_row = unsafe { a.add(row * lda) };
        for kp in 0..k_tiles {
            let off = kp * A_TILE_K;
            let chunk_len = (k - off).min(A_TILE_K);
            let dst_tile = unsafe { tile_row_base.add(kp * A_TILE_BYTES) };
            let dst_row = unsafe { dst_tile.add(m_sub * 64).cast::<u16>() };
            if chunk_len == 32 {
                unsafe {
                    std::arch::asm!(
                        "vmovups zmm0, [{s}]",
                        "vmovups zmm1, [{s} + 64]",
                        "vcvtne2ps2bf16 zmm0, zmm1, zmm0",
                        "vmovdqu16 [{d}], zmm0",
                        s = in(reg) src_row.add(off),
                        d = in(reg) dst_row,
                        out("zmm0") _,
                        out("zmm1") _,
                        options(nostack),
                    );
                }
            } else {
                let mut i = 0usize;
                while i < chunk_len {
                    unsafe { *dst_row.add(i) = f32_to_bf16_rne(*src_row.add(off + i)) };
                    i += 1;
                }
                while i < A_TILE_K {
                    unsafe { *dst_row.add(i) = 0 };
                    i += 1;
                }
            }
            if is_tail_pad {
                let pad_start = (m_sub + 1) * 64;
                unsafe {
                    std::ptr::write_bytes(dst_tile.add(pad_start), 0, A_TILE_BYTES - pad_start);
                }
            }
        }
    }
}

/// Packs an F32 matrix `a` (`m x k`, row stride `lda >= k`) into pre-packed
/// `16 x 32` BF16 A-tiles in `out`, resizing `out` to `a_tiles_bytes(m, k)`.
#[inline]
pub fn pack_a_f32_matrix(a: &[f32], m: usize, k: usize, lda: usize, out: &mut Vec<u8>) {
    assert!(available(), "amx::pack_a_f32_matrix requires AMX-BF16");
    check_f32_matrix("pack_a_f32_matrix A", a, m, k, lda);
    if m == 0 || k == 0 {
        return;
    }
    let needed = a_tiles_bytes(m, k);
    if out.len() < needed {
        out.resize(needed, 0);
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        // SAFETY: `available()` checked above, `out` has `a_tiles_bytes(m, k)` bytes.
        unsafe {
            pack_a_f32_matrix_avx512(a.as_ptr(), m, k, lda, out.as_mut_ptr());
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (a, m, k, lda, out);
        unreachable!("amx::pack_a_f32_matrix requires AMX-BF16");
    }
}

/// Packs one 16-column strip `col_base..col_base+cols` (`cols <= 16`) of a
/// row-major F32 matrix `b` (`k x n`, stride `ldb`) directly into VNNI BF16
/// `BTileRow`s (`k_tiles * 16` rows) without a 16x16 transpose.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16,avx2")]
unsafe fn pack_b_rowmajor_panel_avx512(
    b: *const f32,
    k: usize,
    ldb: usize,
    col_base: usize,
    cols: usize,
    k_tiles: usize,
    panel: *mut BTileRow,
) {
    use std::arch::x86_64::*;
    let total_pairs = k_tiles * 16;
    if cols == 16 {
        let full_pairs = k / 2;
        for pair in 0..full_pairs {
            unsafe {
                let r0 = _mm512_loadu_ps(b.add((2 * pair) * ldb + col_base));
                let r1 = _mm512_loadu_ps(b.add((2 * pair + 1) * ldb + col_base));
                let b0: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(r0));
                let b1: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(r1));
                let u_lo = _mm256_unpacklo_epi16(b0, b1);
                let u_hi = _mm256_unpackhi_epi16(b0, b1);
                let out0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
                let out1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
                let dst = (*panel.add(pair)).0.as_mut_ptr().cast::<__m256i>();
                _mm256_storeu_si256(dst, out0);
                _mm256_storeu_si256(dst.add(1), out1);
            }
        }
        let mut pair = full_pairs;
        if k & 1 != 0 {
            unsafe {
                let r0 = _mm512_loadu_ps(b.add((2 * pair) * ldb + col_base));
                let b0: __m256i = std::mem::transmute(_mm512_cvtneps_pbh(r0));
                let b1 = _mm256_setzero_si256();
                let u_lo = _mm256_unpacklo_epi16(b0, b1);
                let u_hi = _mm256_unpackhi_epi16(b0, b1);
                let out0 = _mm256_permute2x128_si256::<0x20>(u_lo, u_hi);
                let out1 = _mm256_permute2x128_si256::<0x31>(u_lo, u_hi);
                let dst = (*panel.add(pair)).0.as_mut_ptr().cast::<__m256i>();
                _mm256_storeu_si256(dst, out0);
                _mm256_storeu_si256(dst.add(1), out1);
            }
            pair += 1;
        }
        while pair < total_pairs {
            unsafe {
                (*panel.add(pair)).0 = [0u32; 16];
            }
            pair += 1;
        }
    } else {
        for pair in 0..total_pairs {
            let mut row = [0u32; 16];
            let k0 = 2 * pair;
            let k1 = k0 + 1;
            for c in 0..cols {
                let lo = if k0 < k {
                    crate::element::f32_to_bf16(unsafe { *b.add(k0 * ldb + col_base + c) }) as u32
                } else {
                    0
                };
                let hi = if k1 < k {
                    crate::element::f32_to_bf16(unsafe { *b.add(k1 * ldb + col_base + c) }) as u32
                } else {
                    0
                };
                row[c] = lo | (hi << 16);
            }
            unsafe {
                (*panel.add(pair)).0 = row;
            }
        }
    }
}

/// Computes `C[m, n] = scale * (A_bf16[m, k] * B_bf16[n, k]^T)` using AMX-BF16
/// or AVX-512 BF16, where `a_tiles` was pre-packed by [`pack_a_f32_matrix`].
/// Supports arbitrary `n` by stripping across up to `MAX_PANELS * 16` columns.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemm_bf16_nt_f32(
    a_tiles: &[u8],
    m: usize,
    b: &[f32],
    n: usize,
    k: usize,
    ldb: usize,
    scale: f32,
    c: &mut [f32],
    ldc: usize,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::gemm_bf16_nt_f32 requires AVX-512 BF16 or AMX-BF16");
        assert!(a_tiles.len() >= a_tiles_bytes(m, k), "gemm_bf16_nt_f32 a_tiles too short");
        if m == 0 || n == 0 {
            return;
        }
        check_f32_matrix("gemm_bf16_nt_f32 C", c, m, n, ldc);
        if k == 0 {
            for i in 0..m {
                c[i * ldc..i * ldc + n].fill(0.0);
            }
            return;
        }
        check_f32_matrix("gemm_bf16_nt_f32 B", b, n, k, ldb);

        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles * A_TILE_K;
        let pairs_len = k_tiles * 16;
        let rows_len = 16 * pairs_len;
        let max_strip = MAX_PANELS * 16;

        SCRATCH.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            if sc.w_bf16_rows.len() < rows_len {
                sc.w_bf16_rows.resize(rows_len, 0);
            }
            let mut col_base = 0usize;
            while col_base < n {
                let strip_n = (n - col_base).min(max_strip);
                let num_panels = strip_n.div_ceil(16);
                for p in 0..num_panels {
                    let cols = (strip_n - p * 16).min(16);
                    let panel = &mut sc.b_panels[p];
                    if panel.len() < pairs_len {
                        panel.resize(pairs_len, BTileRow([0u32; 16]));
                    }
                    for r in 0..cols {
                        let b_row = &b[(col_base + p * 16 + r) * ldb..];
                        let dst_u16 = sc.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len]
                            .as_mut_ptr()
                            .cast::<u16>();
                        unsafe {
                            f32_to_bf16_padded(b_row.as_ptr(), dst_u16, k, k_pad);
                        }
                    }
                    if cols < 16 {
                        sc.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
                    }
                    unsafe {
                        transpose_b_panel_avx512(
                            sc.w_bf16_rows.as_ptr(),
                            panel.as_mut_ptr(),
                            k_tiles,
                            pairs_len,
                        );
                    }
                }
                if num_panels == 1 {
                    unsafe {
                        run_amx_bf16_1panel(
                            a_tiles.as_ptr(),
                            sc.b_panels[0].as_ptr().cast::<u8>(),
                            m,
                            k_tiles,
                            |m_row, rows_in_tile, c_tile| {
                                for r in 0..rows_in_tile {
                                    let dst = &mut c[(m_row + r) * ldc + col_base..][..strip_n];
                                    let src = &c_tile[r * 16..r * 16 + strip_n];
                                    for (d, &s) in dst.iter_mut().zip(src) {
                                        *d = s * scale;
                                    }
                                }
                            },
                        );
                    }
                } else {
                    let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                    for p in 0..num_panels {
                        b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                    }
                    unsafe {
                        run_amx_bf16_panels(
                            a_tiles.as_ptr(),
                            &b_ptrs[..num_panels],
                            m,
                            k_tiles,
                            &mut sc.c_tiles,
                            |m_row, rows_in_tile, panel_cs| {
                                for r in 0..rows_in_tile {
                                    let row_off = (m_row + r) * ldc + col_base;
                                    for (p, c_panel) in panel_cs.iter().enumerate() {
                                        let cols = (strip_n - p * 16).min(16);
                                        let dst = &mut c[row_off + p * 16..][..cols];
                                        let src = &c_panel.0[r * 16..r * 16 + cols];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d = s * scale;
                                        }
                                    }
                                }
                            },
                        );
                    }
                }
                col_base += strip_n;
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (a_tiles, m, b, n, k, ldb, scale, c, ldc);
        unreachable!("amx::gemm_bf16_nt_f32 called without AMX-BF16");
    }
}

/// Computes `C[m, n] += A_bf16[m, k] * B_bf16[k, n]` using AMX-BF16 or AVX-512
/// BF16 with direct row-major-to-VNNI B-panel packing (zero 16x16 transpose).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemm_bf16_nn_acc_f32(
    a: &[f32],
    m: usize,
    lda: usize,
    b: &[f32],
    n: usize,
    k: usize,
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::gemm_bf16_nn_acc_f32 requires AVX-512 BF16 or AMX-BF16");
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        check_f32_matrix("gemm_bf16_nn_acc_f32 A", a, m, k, lda);
        check_f32_matrix("gemm_bf16_nn_acc_f32 B", b, k, n, ldb);
        check_f32_matrix("gemm_bf16_nn_acc_f32 C", c, m, n, ldc);

        let k_tiles = k.div_ceil(A_TILE_K);
        let pairs_len = k_tiles * 16;
        let max_strip = MAX_PANELS * 16;

        thread_local! {
            static A_TMP: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        A_TMP.with(|a_cell| {
            let mut a_tiles = a_cell.borrow_mut();
            pack_a_f32_matrix(a, m, k, lda, &mut a_tiles);

            SCRATCH.with(|cell| {
                let mut sc_guard = cell.borrow_mut();
                let sc = &mut *sc_guard;
                let mut col_base = 0usize;
                while col_base < n {
                    let strip_n = (n - col_base).min(max_strip);
                    let num_panels = strip_n.div_ceil(16);
                    for p in 0..num_panels {
                        let cols = (strip_n - p * 16).min(16);
                        let panel = &mut sc.b_panels[p];
                        if panel.len() < pairs_len {
                            panel.resize(pairs_len, BTileRow([0u32; 16]));
                        }
                        unsafe {
                            pack_b_rowmajor_panel_avx512(
                                b.as_ptr(),
                                k,
                                ldb,
                                col_base + p * 16,
                                cols,
                                k_tiles,
                                panel.as_mut_ptr(),
                            );
                        }
                    }
                    if num_panels == 1 {
                        unsafe {
                            run_amx_bf16_1panel(
                                a_tiles.as_ptr(),
                                sc.b_panels[0].as_ptr().cast::<u8>(),
                                m,
                                k_tiles,
                                |m_row, rows_in_tile, c_tile| {
                                    for r in 0..rows_in_tile {
                                        let dst = &mut c[(m_row + r) * ldc + col_base..][..strip_n];
                                        let src = &c_tile[r * 16..r * 16 + strip_n];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d += s;
                                        }
                                    }
                                },
                            );
                        }
                    } else {
                        let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                        for p in 0..num_panels {
                            b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                        }
                        unsafe {
                            run_amx_bf16_panels(
                                a_tiles.as_ptr(),
                                &b_ptrs[..num_panels],
                                m,
                                k_tiles,
                                &mut sc.c_tiles,
                                |m_row, rows_in_tile, panel_cs| {
                                    for r in 0..rows_in_tile {
                                        let row_off = (m_row + r) * ldc + col_base;
                                        for (p, c_panel) in panel_cs.iter().enumerate() {
                                            let cols = (strip_n - p * 16).min(16);
                                            let dst = &mut c[row_off + p * 16..][..cols];
                                            let src = &c_panel.0[r * 16..r * 16 + cols];
                                            for (d, &s) in dst.iter_mut().zip(src) {
                                                *d += s;
                                            }
                                        }
                                    }
                                },
                            );
                        }
                    }
                    col_base += strip_n;
                }
            });
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (a, m, lda, b, n, k, ldb, c, ldc);
        unreachable!("amx::gemm_bf16_nn_acc_f32 called without AMX-BF16");
    }
}

/// Executes 1-pass AMX-BF16 across `1..=MAX_PANELS` B-panels assuming AMX tiles
/// are ALREADY configured by an active [`Bf16TileSession`] (zero per-call
/// `ldtilecfg` / `tilerelease`).
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
unsafe fn run_amx_bf16_panels_live(
    a_tiles: *const u8,
    b_ptrs: &[*const u8],
    m: usize,
    k_tiles: usize,
    c_tiles: &mut Vec<AlignedF32<256>>,
    mut write_tile: impl FnMut(usize, usize, &[AlignedF32<256>]),
) {
    let num_panels = b_ptrs.len();
    debug_assert!((1..=MAX_PANELS).contains(&num_panels));
    let m_tile_stride = k_tiles * A_TILE_BYTES;
    let max_m_tiles = m.div_ceil(16).min(M_BLK_TILES);
    let needed = max_m_tiles * num_panels;
    if c_tiles.len() < needed {
        c_tiles.resize(needed, AlignedF32([0.0f32; 256]));
    }

    let mut m_start = 0usize;
    let mut m_tile_base = 0usize;
    while m_start < m {
        let m_block_rows = (m - m_start).min(M_BLK_TILES * 16);
        let m_block_tiles = m_block_rows.div_ceil(16);
        let c_block = &mut c_tiles[..m_block_tiles * num_panels];

        let mut kb = 0usize;
        while kb < k_tiles {
            let k_len = (k_tiles - kb).min(K_TILES_BLK);
            let k_off = kb * A_TILE_BYTES;
            let acc = kb > 0;

            let mut mt = 0usize;
            while mt < m_block_tiles {
                let has_second = mt + 1 < m_block_tiles;
                let a0_k = unsafe { a_tiles.add((m_tile_base + mt) * m_tile_stride + k_off) };
                if has_second {
                    let a1_k = unsafe { a0_k.add(m_tile_stride) };
                    let (lo_all, hi_all) =
                        c_block[mt * num_panels..(mt + 2) * num_panels].split_at_mut(num_panels);
                    let mut p = 0usize;
                    while p + 1 < num_panels {
                        let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                        let (hi_left, hi_right) = hi_all.split_at_mut(p + 1);
                        unsafe {
                            gemm_block_2x2_acc(
                                a0_k,
                                Some(a1_k),
                                b_ptrs[p].add(k_off),
                                b_ptrs[p + 1].add(k_off),
                                k_len,
                                acc,
                                &mut lo_left[p],
                                &mut lo_right[0],
                                &mut hi_left[p],
                                &mut hi_right[0],
                            );
                        }
                        p += 2;
                    }
                    if p < num_panels {
                        unsafe {
                            gemm_block_2x1_acc(
                                a0_k,
                                Some(a1_k),
                                b_ptrs[p].add(k_off),
                                k_len,
                                acc,
                                &mut lo_all[p],
                                &mut hi_all[p],
                            );
                        }
                    }
                    mt += 2;
                } else {
                    let lo_all = &mut c_block[mt * num_panels..(mt + 1) * num_panels];
                    let mut dummy_hi = AlignedF32([0.0f32; 256]);
                    let mut dummy_hi2 = AlignedF32([0.0f32; 256]);
                    let mut p = 0usize;
                    while p + 1 < num_panels {
                        let (lo_left, lo_right) = lo_all.split_at_mut(p + 1);
                        unsafe {
                            gemm_block_2x2_acc(
                                a0_k,
                                None,
                                b_ptrs[p].add(k_off),
                                b_ptrs[p + 1].add(k_off),
                                k_len,
                                acc,
                                &mut lo_left[p],
                                &mut lo_right[0],
                                &mut dummy_hi,
                                &mut dummy_hi2,
                            );
                        }
                        p += 2;
                    }
                    if p < num_panels {
                        unsafe {
                            gemm_block_2x1_acc(
                                a0_k,
                                None,
                                b_ptrs[p].add(k_off),
                                k_len,
                                acc,
                                &mut lo_all[p],
                                &mut dummy_hi,
                            );
                        }
                    }
                    mt += 1;
                }
            }
            kb += k_len;
        }

        for mt in 0..m_block_tiles {
            let m_row = m_start + mt * 16;
            let rows_in_tile = (m - m_row).min(16);
            write_tile(m_row, rows_in_tile, &c_block[mt * num_panels..(mt + 1) * num_panels]);
        }
        m_start += m_block_rows;
        m_tile_base += m_block_tiles;
    }
}

/// Packs row-major F32 `b[n, k]` (`n <= MAX_PANELS * 16`, stride `ldb >= k`)
/// into `n.div_ceil(16)` contiguous VNNI BF16 B-panels in `out_panels` (each
/// panel `k.div_ceil(32) * 1024` bytes) for reuse across repeated `A @ B^T` calls.
#[inline]
pub fn pack_b_nt_bf16_block(b: &[f32], n: usize, k: usize, ldb: usize, out_panels: &mut [u8]) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::pack_b_nt_bf16_block requires AVX-512 BF16 or AMX-BF16");
        if n == 0 || k == 0 {
            return;
        }
        check_f32_matrix("pack_b_nt_bf16_block B", b, n, k, ldb);
        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles
            .checked_mul(A_TILE_K)
            .expect("pack_b_nt_bf16_block k_pad overflow");
        let pairs_len = k_tiles
            .checked_mul(16)
            .expect("pack_b_nt_bf16_block pairs_len overflow");
        let rows_len = pairs_len
            .checked_mul(16)
            .expect("pack_b_nt_bf16_block rows_len overflow");
        let num_panels = n.div_ceil(16);
        let (panel_bytes, total_bytes) =
            checked_b_panels_extents("pack_b_nt_bf16_block", n, k_tiles);
        assert!(
            out_panels.len() >= total_bytes,
            "pack_b_nt_bf16_block out_panels too short: {} < {total_bytes}",
            out_panels.len(),
        );
        assert!(
            (out_panels.as_ptr() as usize).is_multiple_of(align_of::<BTileRow>()),
            "pack_b_nt_bf16_block out_panels must be 64-byte aligned"
        );
        SCRATCH.with(|cell| {
            let mut sc_guard = cell.borrow_mut();
            let sc = &mut *sc_guard;
            if sc.w_bf16_rows.len() < rows_len {
                sc.w_bf16_rows.resize(rows_len, 0);
            }
            for p in 0..num_panels {
                let cols = (n - p * 16).min(16);
                for r in 0..cols {
                    let b_row = &b[(p * 16 + r) * ldb..];
                    let dst_u16 = sc.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len]
                        .as_mut_ptr()
                        .cast::<u16>();
                    unsafe {
                        f32_to_bf16_padded(b_row.as_ptr(), dst_u16, k, k_pad);
                    }
                }
                if cols < 16 {
                    sc.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
                }
                let dst_panel = unsafe { out_panels.as_mut_ptr().add(p * panel_bytes).cast::<BTileRow>() };
                unsafe {
                    transpose_b_panel_avx512(sc.w_bf16_rows.as_ptr(), dst_panel, k_tiles, pairs_len);
                }
            }
        });
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (b, n, k, ldb, out_panels);
        unreachable!("amx::pack_b_nt_bf16_block requires AVX-512 BF16 or AMX-BF16");
    }
}

/// Packs row-major F32 `b[k, n]` (stride `ldb >= n`) into `n.div_ceil(16)`
/// contiguous VNNI BF16 B-panels in `out_panels` (each panel `panel_k_tiles * 1024`
/// bytes, zero-padded to `panel_k_tiles * 32` rows) for reuse across repeated
/// `A @ B` calls.
#[inline]
pub fn pack_b_nn_bf16_block(
    b: &[f32],
    k: usize,
    n: usize,
    ldb: usize,
    panel_k_tiles: usize,
    out_panels: &mut [u8],
) {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        assert!(available(), "amx::pack_b_nn_bf16_block requires AVX-512 BF16 or AMX-BF16");
        if n == 0 || k == 0 {
            return;
        }
        check_f32_matrix("pack_b_nn_bf16_block B", b, k, n, ldb);
        assert!(
            panel_k_tiles >= k.div_ceil(A_TILE_K),
            "pack_b_nn_bf16_block panel_k_tiles ({panel_k_tiles}) < ceil(k/32)"
        );
        let num_panels = n.div_ceil(16);
        let (panel_bytes, total_bytes) =
            checked_b_panels_extents("pack_b_nn_bf16_block", n, panel_k_tiles);
        assert!(
            out_panels.len() >= total_bytes,
            "pack_b_nn_bf16_block out_panels too short: {} < {total_bytes}",
            out_panels.len(),
        );
        assert!(
            (out_panels.as_ptr() as usize).is_multiple_of(align_of::<BTileRow>()),
            "pack_b_nn_bf16_block out_panels must be 64-byte aligned"
        );
        for p in 0..num_panels {
            let cols = (n - p * 16).min(16);
            let dst_panel = unsafe { out_panels.as_mut_ptr().add(p * panel_bytes).cast::<BTileRow>() };
            unsafe {
                pack_b_rowmajor_panel_avx512(
                    b.as_ptr(),
                    k,
                    ldb,
                    p * 16,
                    cols,
                    panel_k_tiles,
                    dst_panel,
                );
            }
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        let _ = (b, k, n, ldb, panel_k_tiles, out_panels);
        unreachable!("amx::pack_b_nn_bf16_block requires AVX-512 BF16 or AMX-BF16");
    }
}

/// RAII handle holding Intel AMX-BF16 tile configuration (`ldtilecfg`) live
/// across a sequence of BF16 GEMMs (such as FlashAttention's key-block loop),
/// releasing tiles once on drop (`tilerelease`).
pub struct Bf16TileSession {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    _guard: TileGuard,
}

impl Bf16TileSession {
    /// Configures Intel AMX-BF16 `16x64B` tiles once for the duration of the
    /// session. Panics if [`amx_bf16_available`] is false.
    #[inline]
    pub fn new() -> Self {
        assert!(amx_bf16_available(), "amx::Bf16TileSession requires Intel AMX-BF16");
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            // SAFETY: `amx_bf16_available()` verified above.
            let guard = unsafe { configure_tiles() };
            Self { _guard: guard }
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            unreachable!("amx::Bf16TileSession requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] = scale * (A_bf16[m, k] * B_bf16[n, k]^T)` using
    /// pre-packed `a_tiles` and the active AMX tile configuration.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nt_prepacked(
        &mut self,
        a_tiles: &[u8],
        m: usize,
        b: &[f32],
        n: usize,
        k: usize,
        ldb: usize,
        scale: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            assert!(a_tiles.len() >= a_tiles_bytes(m, k), "Bf16TileSession::gemm_nt_prepacked a_tiles too short");
            if m == 0 || n == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nt_prepacked C", c, m, n, ldc);
            if k == 0 {
                for i in 0..m {
                    c[i * ldc..i * ldc + n].fill(0.0);
                }
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nt_prepacked B", b, n, k, ldb);

            let k_tiles = k.div_ceil(A_TILE_K);
            let k_pad = k_tiles * A_TILE_K;
            let pairs_len = k_tiles * 16;
            let rows_len = 16 * pairs_len;
            let max_strip = MAX_PANELS * 16;

            SCRATCH.with(|cell| {
                let mut sc_guard = cell.borrow_mut();
                let sc = &mut *sc_guard;
                if sc.w_bf16_rows.len() < rows_len {
                    sc.w_bf16_rows.resize(rows_len, 0);
                }
                let mut col_base = 0usize;
                while col_base < n {
                    let strip_n = (n - col_base).min(max_strip);
                    let num_panels = strip_n.div_ceil(16);
                    for p in 0..num_panels {
                        let cols = (strip_n - p * 16).min(16);
                        let panel = &mut sc.b_panels[p];
                        if panel.len() < pairs_len {
                            panel.resize(pairs_len, BTileRow([0u32; 16]));
                        }
                        for r in 0..cols {
                            let b_row = &b[(col_base + p * 16 + r) * ldb..];
                            let dst_u16 = sc.w_bf16_rows[r * pairs_len..(r + 1) * pairs_len]
                                .as_mut_ptr()
                                .cast::<u16>();
                            unsafe {
                                f32_to_bf16_padded(b_row.as_ptr(), dst_u16, k, k_pad);
                            }
                        }
                        if cols < 16 {
                            sc.w_bf16_rows[cols * pairs_len..rows_len].fill(0);
                        }
                        unsafe {
                            transpose_b_panel_avx512(
                                sc.w_bf16_rows.as_ptr(),
                                panel.as_mut_ptr(),
                                k_tiles,
                                pairs_len,
                            );
                        }
                    }
                    let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                    for p in 0..num_panels {
                        b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                    }
                    unsafe {
                        run_amx_bf16_panels_live(
                            a_tiles.as_ptr(),
                            &b_ptrs[..num_panels],
                            m,
                            k_tiles,
                            &mut sc.c_tiles,
                            |m_row, rows_in_tile, panel_cs| {
                                for r in 0..rows_in_tile {
                                    let row_off = (m_row + r) * ldc + col_base;
                                    for (p, c_panel) in panel_cs.iter().enumerate() {
                                        let cols = (strip_n - p * 16).min(16);
                                        let dst = &mut c[row_off + p * 16..][..cols];
                                        let src = &c_panel.0[r * 16..r * 16 + cols];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d = s * scale;
                                        }
                                    }
                                }
                            },
                        );
                    }
                    col_base += strip_n;
                }
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a_tiles, m, b, n, k, ldb, scale, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nt_prepacked requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] += A_bf16[m, k] * B_bf16[k, n]` using the active AMX
    /// tile configuration with direct row-major-to-VNNI B-panel packing.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nn_acc(
        &mut self,
        a: &[f32],
        m: usize,
        lda: usize,
        b: &[f32],
        n: usize,
        k: usize,
        ldb: usize,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            if m == 0 || n == 0 || k == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nn_acc A", a, m, k, lda);
            check_f32_matrix("Bf16TileSession::gemm_nn_acc B", b, k, n, ldb);
            check_f32_matrix("Bf16TileSession::gemm_nn_acc C", c, m, n, ldc);

            let k_tiles = k.div_ceil(A_TILE_K);
            let pairs_len = k_tiles * 16;
            let max_strip = MAX_PANELS * 16;

            thread_local! {
                static A_SESS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
            }
            A_SESS.with(|a_cell| {
                let mut a_tiles = a_cell.borrow_mut();
                let needed = a_tiles_bytes(m, k);
                if a_tiles.len() < needed {
                    a_tiles.resize(needed, 0);
                }
                unsafe {
                    pack_a_f32_matrix_avx512(a.as_ptr(), m, k, lda, a_tiles.as_mut_ptr());
                }
                SCRATCH.with(|cell| {
                    let mut sc_guard = cell.borrow_mut();
                    let sc = &mut *sc_guard;
                    let mut col_base = 0usize;
                    while col_base < n {
                        let strip_n = (n - col_base).min(max_strip);
                        let num_panels = strip_n.div_ceil(16);
                        for p in 0..num_panels {
                            let cols = (strip_n - p * 16).min(16);
                            let panel = &mut sc.b_panels[p];
                            if panel.len() < pairs_len {
                                panel.resize(pairs_len, BTileRow([0u32; 16]));
                            }
                            unsafe {
                                pack_b_rowmajor_panel_avx512(
                                    b.as_ptr(),
                                    k,
                                    ldb,
                                    col_base + p * 16,
                                    cols,
                                    k_tiles,
                                    panel.as_mut_ptr(),
                                );
                            }
                        }
                        let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                        for p in 0..num_panels {
                            b_ptrs[p] = sc.b_panels[p].as_ptr().cast::<u8>();
                        }
                        unsafe {
                            run_amx_bf16_panels_live(
                                a_tiles.as_ptr(),
                                &b_ptrs[..num_panels],
                                m,
                                k_tiles,
                                &mut sc.c_tiles,
                                |m_row, rows_in_tile, panel_cs| {
                                    for r in 0..rows_in_tile {
                                        let row_off = (m_row + r) * ldc + col_base;
                                        for (p, c_panel) in panel_cs.iter().enumerate() {
                                            let cols = (strip_n - p * 16).min(16);
                                            let dst = &mut c[row_off + p * 16..][..cols];
                                            let src = &c_panel.0[r * 16..r * 16 + cols];
                                            for (d, &s) in dst.iter_mut().zip(src) {
                                                *d += s;
                                            }
                                        }
                                    }
                                },
                            );
                        }
                        col_base += strip_n;
                    }
                });
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a, m, lda, b, n, k, ldb, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nn_acc requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] = scale * (A_bf16[m, k] * B_bf16[n, k]^T)` using BOTH
    /// pre-packed `a_tiles` and pre-packed `b_panels` (zero B conversion or transpose).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nt_prepacked_b(
        &mut self,
        a_tiles: &[u8],
        m: usize,
        b_panels: &[u8],
        n: usize,
        k: usize,
        scale: f32,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            assert!(a_tiles.len() >= a_tiles_bytes(m, k), "gemm_nt_prepacked_b a_tiles too short");
            if m == 0 || n == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nt_prepacked_b C", c, m, n, ldc);
            if k == 0 {
                for i in 0..m {
                    c[i * ldc..i * ldc + n].fill(0.0);
                }
                return;
            }
            let k_tiles = k.div_ceil(A_TILE_K);
            let (panel_bytes, total_bytes) =
                checked_b_panels_extents("gemm_nt_prepacked_b", n, k_tiles);
            assert!(
                b_panels.len() >= total_bytes,
                "gemm_nt_prepacked_b b_panels too short: {} < {total_bytes}",
                b_panels.len(),
            );
            let max_strip = MAX_PANELS * 16;
            SCRATCH.with(|cell| {
                let mut sc_guard = cell.borrow_mut();
                let sc = &mut *sc_guard;
                let mut col_base = 0usize;
                while col_base < n {
                    let strip_n = (n - col_base).min(max_strip);
                    let p_base = col_base / 16;
                    let num_panels = strip_n.div_ceil(16);
                    let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                    for p in 0..num_panels {
                        b_ptrs[p] = unsafe { b_panels.as_ptr().add((p_base + p) * panel_bytes) };
                    }
                    unsafe {
                        run_amx_bf16_panels_live(
                            a_tiles.as_ptr(),
                            &b_ptrs[..num_panels],
                            m,
                            k_tiles,
                            &mut sc.c_tiles,
                            |m_row, rows_in_tile, panel_cs| {
                                for r in 0..rows_in_tile {
                                    let row_off = (m_row + r) * ldc + col_base;
                                    for (p, c_panel) in panel_cs.iter().enumerate() {
                                        let cols = (strip_n - p * 16).min(16);
                                        let dst = &mut c[row_off + p * 16..][..cols];
                                        let src = &c_panel.0[r * 16..r * 16 + cols];
                                        for (d, &s) in dst.iter_mut().zip(src) {
                                            *d = s * scale;
                                        }
                                    }
                                }
                            },
                        );
                    }
                    col_base += strip_n;
                }
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a_tiles, m, b_panels, n, k, scale, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nt_prepacked_b requires Intel AMX-BF16");
        }
    }

    /// Computes `C[m, n] += A_bf16[m, k] * B_bf16[k, n]` using pre-packed
    /// `b_panels` (stride `panel_k_tiles * 1024` bytes per 16-col panel, zero B
    /// conversion or packing).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn gemm_nn_acc_prepacked_b(
        &mut self,
        a: &[f32],
        m: usize,
        lda: usize,
        b_panels: &[u8],
        panel_k_tiles: usize,
        n: usize,
        k: usize,
        c: &mut [f32],
        ldc: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        {
            if m == 0 || n == 0 || k == 0 {
                return;
            }
            check_f32_matrix("Bf16TileSession::gemm_nn_acc_prepacked_b A", a, m, k, lda);
            check_f32_matrix("Bf16TileSession::gemm_nn_acc_prepacked_b C", c, m, n, ldc);
            let k_tiles = k.div_ceil(A_TILE_K);
            assert!(panel_k_tiles >= k_tiles, "gemm_nn_acc_prepacked_b panel_k_tiles < k_tiles");
            let (panel_bytes, total_bytes) =
                checked_b_panels_extents("gemm_nn_acc_prepacked_b", n, panel_k_tiles);
            assert!(
                b_panels.len() >= total_bytes,
                "gemm_nn_acc_prepacked_b b_panels too short: {} < {total_bytes}",
                b_panels.len(),
            );
            let max_strip = MAX_PANELS * 16;

            thread_local! {
                static A_SESS_PRE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
            }
            A_SESS_PRE.with(|a_cell| {
                let mut a_tiles = a_cell.borrow_mut();
                let needed = a_tiles_bytes(m, k);
                if a_tiles.len() < needed {
                    a_tiles.resize(needed, 0);
                }
                unsafe {
                    pack_a_f32_matrix_avx512(a.as_ptr(), m, k, lda, a_tiles.as_mut_ptr());
                }
                SCRATCH.with(|cell| {
                    let mut sc_guard = cell.borrow_mut();
                    let sc = &mut *sc_guard;
                    let mut col_base = 0usize;
                    while col_base < n {
                        let strip_n = (n - col_base).min(max_strip);
                        let p_base = col_base / 16;
                        let num_panels = strip_n.div_ceil(16);
                        let mut b_ptrs = [std::ptr::null::<u8>(); MAX_PANELS];
                        for p in 0..num_panels {
                            b_ptrs[p] = unsafe { b_panels.as_ptr().add((p_base + p) * panel_bytes) };
                        }
                        unsafe {
                            run_amx_bf16_panels_live(
                                a_tiles.as_ptr(),
                                &b_ptrs[..num_panels],
                                m,
                                k_tiles,
                                &mut sc.c_tiles,
                                |m_row, rows_in_tile, panel_cs| {
                                    for r in 0..rows_in_tile {
                                        let row_off = (m_row + r) * ldc + col_base;
                                        for (p, c_panel) in panel_cs.iter().enumerate() {
                                            let cols = (strip_n - p * 16).min(16);
                                            let dst = &mut c[row_off + p * 16..][..cols];
                                            let src = &c_panel.0[r * 16..r * 16 + cols];
                                            for (d, &s) in dst.iter_mut().zip(src) {
                                                *d += s;
                                            }
                                        }
                                    }
                                },
                            );
                        }
                        col_base += strip_n;
                    }
                });
            });
        }
        #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
        {
            let _ = (a, m, lda, b_panels, panel_k_tiles, n, k, c, ldc);
            unreachable!("amx::Bf16TileSession::gemm_nn_acc_prepacked_b requires Intel AMX-BF16");
        }
    }
}

impl Default for Bf16TileSession {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod tests {
    use super::*;
    use crate::{Tier, WeightOperand};
    use seismic_lang::registry;
    use seismic_lang::types::DType;

    fn pack_all(x: &[f32], m: usize, k: usize) -> Vec<u8> {
        let mut buf = vec![0xAAu8; a_tiles_bytes(m, k)];
        for row in 0..m {
            unsafe {
                pack_a_row(&x[row * k..(row + 1) * k], row, m, 0, k, buf.as_mut_ptr());
            }
        }
        buf
    }

    #[test]
    fn amx_bf16_tile_and_pair_accuracy() {
        if !available() {
            return;
        }
        let operand = WeightOperand::of(
            Tier::detected().expect("host tier"),
            registry::dense(DType::F32),
        )
        .expect("dense f32");

        for &(m, n, k) in &[
            (16usize, 8usize, 64usize),
            (105, 8, 256),
            (256, 16, 140),
            (37, 5, 99),
            (105, 32, 256),
            (53, 27, 140),
        ] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let a_tiles = pack_all(&x, m, k);
            let w: Vec<f32> = (0..n * k)
                .map(|i| (((i * 53 + 7) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let weights = unsafe {
                Weights::from_tensor(
                    w.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };
            let mut got = vec![0.0f32; m * n];
            tile_bf16(&weights, 0, &a_tiles, m, &mut got);

            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for a in 0..m {
                for r in 0..n {
                    let mut ref_sum = 0.0f64;
                    for d in 0..k {
                        ref_sum += x[a * k + d] as f64 * w[r * k + d] as f64;
                    }
                    let diff = got[a * n + r] as f64 - ref_sum;
                    sq_err += diff * diff;
                    sq_ref += ref_sum * ref_sum;
                }
            }
            let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(
                rel_rms < 5e-3,
                "AMX-BF16 rel_rms={rel_rms:.6} too high for ({m}, {n}, {k})"
            );
        }

        // Verify paired gate+up paths across n <= 8, 9..=16, and 17..=32.
        for &(m, n, k) in &[(105usize, 8usize, 256usize), (67, 16, 128), (53, 32, 256), (39, 25, 140)] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 29 + 3) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let a_tiles = pack_all(&x, m, k);
            let w1: Vec<f32> = (0..n * k)
                .map(|i| (((i * 41 + 5) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let w2: Vec<f32> = (0..n * k)
                .map(|i| (((i * 61 + 13) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let weights1 = unsafe {
                Weights::from_tensor(
                    w1.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };
            let weights2 = unsafe {
                Weights::from_tensor(
                    w2.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };
            let mut out1 = vec![0.0f32; m * n];
            let mut out2 = vec![0.0f32; m * n];
            tile_pair_bf16_stream(&weights1, 0, &weights2, 0, n, &a_tiles, m, |row, a, b| {
                out1[row * n..(row + 1) * n].copy_from_slice(a);
                out2[row * n..(row + 1) * n].copy_from_slice(b);
            });
            let mut single1 = vec![0.0f32; m * n];
            let mut single2 = vec![0.0f32; m * n];
            tile_bf16(&weights1, 0, &a_tiles, m, &mut single1);
            tile_bf16(&weights2, 0, &a_tiles, m, &mut single2);
            assert_eq!(out1, single1, "paired first output must match single for ({m}, {n}, {k})");
            assert_eq!(out2, single2, "paired second output must match single for ({m}, {n}, {k})");
        }

        // Verify shipped streaming staging path (`pack_a_row` + `tile_bf16_stream`
        // / `tile_pair_bf16_stream`) for contiguous and gathered activation rows.
        let (m, n, k) = (37usize, 27usize, 140usize);
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 23 + 17) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let w1: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 19) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let w2: Vec<f32> = (0..n * k)
            .map(|i| (((i * 47 + 29) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let weights1 = unsafe {
            Weights::from_tensor(
                w1.as_ptr().cast::<u8>(),
                &[n as u64, k as u64],
                &[k as u64, 1],
                operand,
            )
        };
        let weights2 = unsafe {
            Weights::from_tensor(
                w2.as_ptr().cast::<u8>(),
                &[n as u64, k as u64],
                &[k as u64, 1],
                operand,
            )
        };
        let a_tiles = pack_all(&x, m, k);
        let mut ref_rows = vec![0.0f32; m * n];
        tile_bf16(&weights1, 0, &a_tiles, m, &mut ref_rows);
        let mut got_rows = vec![0.0f32; m * n];
        tile_bf16_stream(&weights1, 0, n, &a_tiles, m, |row, proj| {
            got_rows[row * n..(row + 1) * n].copy_from_slice(proj);
        });
        assert_eq!(got_rows, ref_rows, "tile_bf16_stream must match tile_bf16");

        let order: Vec<i32> = (0..21).map(|i| ((i * 7 + 3) % m) as i32).collect();
        let mut gathered_tiles = vec![0u8; a_tiles_bytes(order.len(), k)];
        for (lane, &src) in order.iter().enumerate() {
            let source = src as usize;
            unsafe {
                pack_a_row(
                    &x[source * k..(source + 1) * k],
                    lane,
                    order.len(),
                    0,
                    k,
                    gathered_tiles.as_mut_ptr(),
                );
            }
        }
        let mut ref_g1 = vec![0.0f32; m * n];
        let mut ref_g2 = vec![0.0f32; m * n];
        tile_pair_bf16_stream(&weights1, 0, &weights2, 0, n, &a_tiles, m, |row, g, u| {
            ref_g1[row * n..(row + 1) * n].copy_from_slice(g);
            ref_g2[row * n..(row + 1) * n].copy_from_slice(u);
        });
        tile_pair_bf16_stream(&weights1, 0, &weights2, 0, n, &gathered_tiles, order.len(), |lane, g, u| {
            let src = order[lane] as usize;
            assert_eq!(g, &ref_g1[src * n..(src + 1) * n], "gathered gate mismatch at lane {lane}");
            assert_eq!(u, &ref_g2[src * n..(src + 1) * n], "gathered up mismatch at lane {lane}");
        });
    }

    #[test]
    fn avx512_bf16_vdpbf16ps_accuracy() {
        if !(std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512bf16"))
        {
            return;
        }
        let operand = WeightOperand::of(
            Tier::detected().expect("host tier"),
            registry::dense(DType::F32),
        )
        .expect("dense f32");

        let (m, n, k) = (16usize, 32usize, 128usize);
        let k_tiles = k.div_ceil(A_TILE_K);
        let k_pad = k_tiles * A_TILE_K;
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| (((i * 53 + 7) % 200) as f32 - 100.0) * 0.01)
            .collect();
        let a_tiles = pack_all(&x, m, k);
        let weights = unsafe {
            Weights::from_tensor(
                w.as_ptr().cast::<u8>(),
                &[n as u64, k as u64],
                &[k as u64, 1],
                operand,
            )
        };
        let mut sc = AmxScratch::new();
        sc.prepare_panel(0, &weights, 0, 16, k, k_tiles, k_pad);
        sc.prepare_panel(1, &weights, 16, 16, k, k_tiles, k_pad);

        // Test 16x16 kernel on b0.
        let mut c16 = AlignedF32([0.0f32; 256]);
        unsafe {
            gemm_16x16_avx512(
                a_tiles.as_ptr(),
                sc.b_panels[0].as_ptr().cast::<u8>(),
                k_tiles,
                c16.0.as_mut_ptr(),
            );
        }
        // Test 8x32 kernel on both halves of the 16-row tile against b0, b1.
        let mut c0 = AlignedF32([0.0f32; 256]);
        let mut c1 = AlignedF32([0.0f32; 256]);
        unsafe {
            gemm_8x32_avx512(
                a_tiles.as_ptr(),
                sc.b_panels[0].as_ptr().cast::<u8>(),
                sc.b_panels[1].as_ptr().cast::<u8>(),
                k_tiles,
                c0.0.as_mut_ptr(),
                c1.0.as_mut_ptr(),
            );
            gemm_8x32_avx512(
                a_tiles.as_ptr().add(8 * 64),
                sc.b_panels[0].as_ptr().cast::<u8>(),
                sc.b_panels[1].as_ptr().cast::<u8>(),
                k_tiles,
                c0.0.as_mut_ptr().add(128),
                c1.0.as_mut_ptr().add(128),
            );
        }
        assert_eq!(c16.0, c0.0, "16x16 and 8x32 must produce identical bits on b0");

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for a in 0..m {
            for r in 0..n {
                let mut ref_sum = 0.0f64;
                for d in 0..k {
                    ref_sum += x[a * k + d] as f64 * w[r * k + d] as f64;
                }
                let got = if r < 16 { c0.0[a * 16 + r] } else { c1.0[a * 16 + (r - 16)] };
                let diff = got as f64 - ref_sum;
                sq_err += diff * diff;
                sq_ref += ref_sum * ref_sum;
            }
        }
        let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
        assert!(rel_rms < 5e-3, "AVX-512 vdpbf16ps rel_rms={rel_rms:.6} too high");
    }

    #[test]
    fn f32_to_bf16_rne_preserves_signaling_nan_and_matches_ieee_754() {
        // Signaling NaN `0x7f80_0001` must quiet to `0x7fc0`, never `+inf` (`0x7f80`).
        let snan_pos = f32_to_bf16_rne(f32::from_bits(0x7f80_0001));
        assert_eq!(snan_pos, 0x7fc0, "positive sNaN must quiet, not map to +inf");
        let snan_neg = f32_to_bf16_rne(f32::from_bits(0xff80_0001));
        assert_eq!(snan_neg, 0xffc0, "negative sNaN must quiet, not map to -inf");
        // Quiet NaN (including max-payload `0x7fff_ffff` / `0xffff_ffff`)
        // preserves NaN classification rather than overflowing to +/-0.0.
        let qnan = f32_to_bf16_rne(f32::from_bits(0x7fc0_1234));
        assert_eq!(qnan & 0x7fc0, 0x7fc0, "qNaN must stay qNaN");
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x7fff_ffff)), 0x7fff, "max +qNaN must not wrap to -0.0");
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0xffff_ffff)), 0xffff, "max -qNaN must not wrap to +0.0");
        // Infinities and signed zeroes stay exact.
        assert_eq!(f32_to_bf16_rne(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16_rne(f32::NEG_INFINITY), 0xff80);
        assert_eq!(f32_to_bf16_rne(0.0f32), 0x0000);
        assert_eq!(f32_to_bf16_rne(-0.0f32), 0x8000);
        // Round-to-nearest-even ties (0x3f80_8000 -> 0x3f80, 0x3f81_8000 -> 0x3f82).
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
        // Subnormal inputs flush to signed zero matching `vcvtne2ps2bf16`.
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x007f_ffff)), 0x0000);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x807f_ffff)), 0x8000);

        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512bf16")
        {
            for &subnormal_bits in &[0x007f_ffffu32, 0x807f_ffffu32] {
                let expected = ((subnormal_bits >> 16) & 0x8000) as u16;
                let mut src = [0.0f32; 33];
                src[0] = f32::from_bits(subnormal_bits);
                src[32] = f32::from_bits(subnormal_bits);
                let mut dst = [0xFFFFu16; 64];
                unsafe {
                    f32_to_bf16_padded(src.as_ptr(), dst.as_mut_ptr(), 33, 64);
                }
                assert_eq!(
                    dst[0], expected,
                    "vector lane subnormal {subnormal_bits:#010x} must flush to signed zero"
                );
                assert_eq!(
                    dst[32], expected,
                    "K=33 scalar tail subnormal {subnormal_bits:#010x} must match vector lane"
                );
            }
        }
    }

    #[test]
    fn transpose_16x16_u32_avx512_matches_scalar_bit_exact() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        // Test with non-trivial stride (`pairs_len = 48` = 3 k-tiles).
        let k_tiles = 3usize;
        let pairs_len = k_tiles * 16;
        let mut rows = vec![0u32; 16 * pairs_len];
        for r in 0..16 {
            for p in 0..pairs_len {
                rows[r * pairs_len + p] = ((r as u32) << 16) | (p as u32) ^ 0x5A3C_0000;
            }
        }
        let mut panel = vec![BTileRow([0u32; 16]); pairs_len];
        unsafe {
            transpose_b_panel_avx512(rows.as_ptr(), panel.as_mut_ptr(), k_tiles, pairs_len);
        }
        for kp in 0..k_tiles {
            for pair in 0..16 {
                for col in 0..16 {
                    let got = panel[kp * 16 + pair].0[col];
                    let expected = rows[col * pairs_len + kp * 16 + pair];
                    assert_eq!(
                        got, expected,
                        "transpose mismatch at kp={kp}, pair={pair}, col={col}"
                    );
                }
            }
        }
    }

    #[test]
    fn multi_panel_k_blocked_and_ragged_shapes_match_reference() {
        if !available() {
            return;
        }
        let operand = WeightOperand::of(
            Tier::detected().expect("host tier"),
            registry::dense(DType::F32),
        )
        .expect("dense f32");

        // Exercise:
        // - odd & even panel counts up to 8 panels (`N = 128`) single and 16 panels (`N = 128`) paired
        // - ragged M (1, 15, 17, 33, 65)
        // - K crossing `K_TILES_BLK * A_TILE_K = 2048` (`K = 2065`, `K = 2560`)
        for &(m, n, k) in &[
            (1usize, 48usize, 64usize),
            (15, 64, 140),
            (17, 65, 256),
            (33, 96, 2065),
            (35, 127, 2624),
            (65, 128, 2560),
            // Also test M > M_BLK_TILES * 16 (512) crossing two M blocks.
            (545, 64, 1088),
        ] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let a_tiles = pack_all(&x, m, k);
            let w1: Vec<f32> = (0..n * k)
                .map(|i| (((i * 53 + 7) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let w2: Vec<f32> = (0..n * k)
                .map(|i| (((i * 71 + 19) % 200) as f32 - 100.0) * 0.01)
                .collect();
            let weights1 = unsafe {
                Weights::from_tensor(
                    w1.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };
            let weights2 = unsafe {
                Weights::from_tensor(
                    w2.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };

            let mut single1 = vec![0.0f32; m * n];
            let mut single2 = vec![0.0f32; m * n];
            tile_bf16(&weights1, 0, &a_tiles, m, &mut single1);
            tile_bf16(&weights2, 0, &a_tiles, m, &mut single2);

            let mut pair1 = vec![0.0f32; m * n];
            let mut pair2 = vec![0.0f32; m * n];
            tile_pair_bf16_stream(&weights1, 0, &weights2, 0, n, &a_tiles, m, |row, a, b| {
                pair1[row * n..(row + 1) * n].copy_from_slice(a);
                pair2[row * n..(row + 1) * n].copy_from_slice(b);
            });
            assert_eq!(pair1, single1, "paired first mismatch for ({m}, {n}, {k})");
            assert_eq!(pair2, single2, "paired second mismatch for ({m}, {n}, {k})");

            // Verify K-blocked multi-panel output is bit-exact identical to
            // unblocked 1-panel (`<= 16` cols) output, proving K accumulation
            // order and AVX-512 B-panel transpose preserve exact bit identity.
            let mut ref_1panel = vec![0.0f32; m * n];
            let mut col = 0usize;
            while col < n {
                let chunk = (n - col).min(16);
                tile_bf16_stream(&weights1, col, chunk, &a_tiles, m, |row, proj| {
                    ref_1panel[row * n + col..row * n + col + chunk].copy_from_slice(proj);
                });
                col += chunk;
            }
            assert_eq!(
                single1, ref_1panel,
                "multi-panel K-blocked output must be bit-exact with 1-panel for ({m}, {n}, {k})"
            );

            // Check against F64 reference on a deterministic sample of outputs.
            let mut sq_err = 0.0f64;
            let mut sq_ref = 0.0f64;
            for a in (0..m).step_by((m / 8).max(1)) {
                for r in (0..n).step_by((n / 16).max(1)) {
                    let mut ref1 = 0.0f64;
                    let mut ref2 = 0.0f64;
                    for d in 0..k {
                        let xv = x[a * k + d] as f64;
                        ref1 += xv * w1[r * k + d] as f64;
                        ref2 += xv * w2[r * k + d] as f64;
                    }
                    let d1 = single1[a * n + r] as f64 - ref1;
                    let d2 = single2[a * n + r] as f64 - ref2;
                    sq_err += d1 * d1 + d2 * d2;
                    sq_ref += ref1 * ref1 + ref2 * ref2;
                }
            }
            let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(
                rel_rms < 5e-3,
                "multi-panel K-blocked rel_rms={rel_rms:.6} too high for ({m}, {n}, {k})"
            );
        }
    }

    #[test]
    fn amx_int8_stream_and_pair_accuracy_with_outliers_and_low_amplitude_group() {
        if !int8_available() {
            return;
        }
        let operand = WeightOperand::of(
            Tier::detected().expect("host tier"),
            registry::dense(DType::F32),
        )
        .expect("dense f32");

        // Test shapes covering ragged M/N/K, K=2560, and independent-group outlier isolation.
        let mut rng: u32 = 0x1234_5678;
        let mut next_f32 = |rng: &mut u32| -> f32 {
            let mut s = 0.0f32;
            for _ in 0..4 {
                *rng ^= *rng << 13;
                *rng ^= *rng >> 17;
                *rng ^= *rng << 5;
                s += (*rng >> 8) as f32 * (1.0 / 16_777_216.0);
            }
            s - 2.0
        };

        for &(m, n, k, case_kind) in &[
            (65usize, 27usize, 256usize, 0u8),  // Gaussian-like (single 256-elem subgroup)
            (65, 33, 768, 0),                   // Gaussian-like (512 + trailing 256 subgroup)
            (81, 64, 2560, 1),                  // Ragged 2560 with 4x outlier channels
            (81, 64, 2560, 2),                  // Low-amplitude 512-lane group + 16x outliers in other groups
            (81, 32, 2560, 3),                  // 41 lanes at 1024 in group 0, all-ones signal in group 1 [512..544]
        ] {
            assert!(use_int8(m, k), "expected use_int8({m}, {k}) == true");
            let mut x = vec![0.0f32; m * k];
            for row in 0..m {
                for col in 0..k {
                    let mut v = next_f32(&mut rng);
                    match case_kind {
                        1 => {
                            if col % 100 == 7 {
                                v *= 4.0;
                            }
                        }
                        2 => {
                            // Low-amplitude 512-lane group [512..1024] alongside 16x outliers in other groups.
                            if (512..1024).contains(&col) {
                                v *= 0.05;
                            } else if col % 512 == 13 {
                                v *= 16.0;
                            }
                        }
                        3 => {
                            // 41 lanes at 1024 in group 0 [0..41], all others at 1.0.
                            v = if col < 41 { 1024.0 } else { 1.0 };
                        }
                        _ => {}
                    }
                    x[row * k + col] = v;
                }
            }

            let mut a_buf = vec![0xAAu8; a_tiles_bytes(m, k)];
            for row in 0..m {
                unsafe {
                    pack_a_row_i8(&x[row * k..(row + 1) * k], row, m, k, a_buf.as_mut_ptr());
                }
            }

            let mut w1: Vec<f32> = (0..n * k).map(|_| next_f32(&mut rng)).collect();
            if case_kind == 3 {
                // Zero weights on group 0 [0..512], positive weights on group 1 [512..544].
                for r in 0..n {
                    for c in 0..k {
                        w1[r * k + c] = if (512..544).contains(&c) { 1.0 } else { 0.0 };
                    }
                }
            }
            let w2: Vec<f32> = (0..n * k).map(|_| next_f32(&mut rng)).collect();
            let weights1 = unsafe {
                Weights::from_tensor(
                    w1.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };
            let weights2 = unsafe {
                Weights::from_tensor(
                    w2.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };

            let mut single1 = vec![0.0f32; m * n];
            let mut single2 = vec![0.0f32; m * n];
            tile_i8_stream(&weights1, 0, n, &x, &a_buf, m, |row, proj| {
                single1[row * n..(row + 1) * n].copy_from_slice(proj);
            });
            tile_i8_stream(&weights2, 0, n, &x, &a_buf, m, |row, proj| {
                single2[row * n..(row + 1) * n].copy_from_slice(proj);
            });

            let mut pair1 = vec![0.0f32; m * n];
            let mut pair2 = vec![0.0f32; m * n];
            tile_pair_i8_stream(&weights1, 0, &weights2, 0, n, &x, &a_buf, m, |row, a, b| {
                pair1[row * n..(row + 1) * n].copy_from_slice(a);
                pair2[row * n..(row + 1) * n].copy_from_slice(b);
            });
            assert_eq!(pair1, single1, "paired i8 first mismatch for case {case_kind}");
            assert_eq!(pair2, single2, "paired i8 second mismatch for case {case_kind}");

            let mut sq_err1 = 0.0f64;
            let mut sq_ref1 = 0.0f64;
            let mut sq_err2 = 0.0f64;
            let mut sq_ref2 = 0.0f64;
            for a in (0..m).step_by((m / 8).max(1)) {
                for r in (0..n).step_by((n / 16).max(1)) {
                    let (mut ref1, mut ref2) = (0.0f64, 0.0f64);
                    for d in 0..k {
                        let xv = x[a * k + d] as f64;
                        ref1 += xv * w1[r * k + d] as f64;
                        ref2 += xv * w2[r * k + d] as f64;
                    }
                    let d1 = single1[a * n + r] as f64 - ref1;
                    let d2 = single2[a * n + r] as f64 - ref2;
                    sq_err1 += d1 * d1;
                    sq_ref1 += ref1 * ref1;
                    sq_err2 += d2 * d2;
                    sq_ref2 += ref2 * ref2;
                }
            }
            let rel_rms1 = (sq_err1 / sq_ref1.max(1e-12)).sqrt();
            let rel_rms2 = (sq_err2 / sq_ref2.max(1e-12)).sqrt();
            // Case 0 (Gaussian): BF16 activation-resolution bar (< 0.013, r <= 8).
            // Case 1 (synthetic 4x outliers every 100 lanes): < 0.025.
            // Case 2 (synthetic 16x outlier once per 512-lane group alongside a
            // low-amplitude group): theoretical i8 quantization noise is
            // sqrt(512 * (16/127)^2 / 12 / (511 + 256)) ~= 0.030 (< 0.032).
            // Case 3 w1 has zero weights on [0..512] and +1 on [512..544], which lies in
            // an independent 512-lane group and must preserve the exact signal (< 1e-5).
            let limit1 = match case_kind {
                0 => 0.013,
                1 => 0.025,
                2 => 0.032,
                3 => 1e-5,
                _ => 0.025,
            };
            let limit2 = match case_kind {
                0 => 0.013,
                2 => 0.032,
                _ => 0.025,
            };
            assert!(
                rel_rms1 < limit1,
                "AMX-INT8 case {case_kind} w1 ({m},{n},{k}) rel_rms={rel_rms1:.6} >= {limit1}"
            );
            assert!(
                rel_rms2 < limit2,
                "AMX-INT8 case {case_kind} w2 ({m},{n},{k}) rel_rms={rel_rms2:.6} >= {limit2}"
            );
        }
    }

    #[test]
    fn decode_b_panel_i8_256_matches_decode_row_across_rows8_formats() {
        use seismic_lang::registry::{self, ConversionLayout, Layout};
        let tier = crate::isa::Tier::detected().unwrap();
        let mut checked = 0usize;
        for conversion in registry::representation_conversions() {
            let ConversionLayout::Rows(layout) = conversion.destination_layout else {
                continue;
            };
            if layout.layout != Layout::Rows8 {
                continue;
            }
            let Some(operand) = crate::WeightOperand::of(tier, conversion.destination) else {
                continue;
            };
            let name = registry::representation_info(conversion.destination).name;
            let (rows, k) = (16usize, 768usize);
            if k % layout.group() as usize != 0 {
                continue;
            }
            let extents = [rows as u64, k as u64];
            let Some(length) = registry::canonical_bytes(conversion.source, &extents) else {
                continue;
            };
            let mut state = 0x2545_f491_4f6c_dd1du64 ^ conversion.id.position() as u64;
            let mut source = (0..length)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 24) as u8
                })
                .collect::<Vec<_>>();
            conversion.finite_source(&extents, &mut source);
            let converted = crate::repack::convert(conversion, &extents, &source).unwrap();
            let weights = unsafe {
                Weights::from_raw(converted.as_ptr(), rows, k, 0, operand)
            };

            let mut decoded = vec![vec![0.0f32; k]; rows];
            for r in 0..rows {
                weights.decode_row(r, &mut decoded[r]);
            }

            let n_groups = k / K_SUBGROUP_I8;
            let dwords_len = k / 4;
            for cols in [5usize, 11, 16] {
                let mut b_panel = vec![[0xDEAD_BEEFu32; 16]; dwords_len];
                let mut b_scales = vec![[f32::NEG_INFINITY; 16]; n_groups];
                weights.decode_b_panel_i8_256(0, cols, &mut b_panel, &mut b_scales);

                for g in 0..n_groups {
                    for r in cols..16 {
                        assert_eq!(b_scales[g][r], 0.0, "{name} cols={cols} pad scale g={g} r={r}");
                    }
                    for r in 0..cols {
                        let g_start = g * K_SUBGROUP_I8;
                        let ref_max = decoded[r][g_start..g_start + K_SUBGROUP_I8]
                            .iter()
                            .fold(0.0f32, |m, &v| m.max(v.abs()));
                        let ref_scale = ref_max / 127.0;
                        let got_scale = b_scales[g][r];
                        let scale_tol = ref_scale.abs() * 1e-5 + 1e-7;
                        assert!(
                            (got_scale - ref_scale).abs() <= scale_tol,
                            "{name} cols={cols} g={g} r={r}: got scale {got_scale} vs ref {ref_scale}"
                        );
                        for s in 0..64 {
                            let step = g * 64 + s;
                            let bytes = b_panel[step][r].to_le_bytes();
                            for j in 0..4 {
                                let c = g_start + s * 4 + j;
                                let q = bytes[j] as i8;
                                let recon = (q as f32) * got_scale;
                                let ref_v = decoded[r][c];
                                let err = (recon - ref_v).abs();
                                // Half an i8 LSB plus tiny FMA rounding slack.
                                let tol = 0.55 * got_scale + ref_max * 1e-5 + 1e-6;
                                assert!(
                                    err <= tol,
                                    "{name} cols={cols} r={r} c={c}: recon={recon} (q={q}*sc={got_scale}) vs ref={ref_v} err={err} > tol={tol}"
                                );
                            }
                        }
                    }
                }
                for step in 0..dwords_len {
                    for r in cols..16 {
                        assert_eq!(b_panel[step][r], 0, "{name} cols={cols} pad word step={step} r={r}");
                    }
                }
            }
            checked += 1;
        }
        assert!(checked >= 4, "expected at least q4k/q5k/q6k/q8g32s rows8 formats, checked {checked}");
    }

    #[test]
    fn amx_int8_preserves_inf_signs_and_nan() {
        if !int8_available() {
            return;
        }
        let operand = WeightOperand::of(
            Tier::detected().expect("host tier"),
            registry::dense(DType::F32),
        )
        .expect("dense f32");

        let (m, n, k) = (64usize, 16usize, 512usize);
        assert!(use_int8(m, k));
        let mut x = vec![0.5f32; m * k];
        let row_col = |row: usize, col: usize| row * k + col;
        // Row 0: single +Inf at col 17.
        x[row_col(0, 17)] = f32::INFINITY;
        // Row 1: single -Inf at col 17.
        x[row_col(1, 17)] = f32::NEG_INFINITY;
        // Row 2: NaN at col 17.
        x[row_col(2, 17)] = f32::NAN;
        // Row 3: two +Inf activations in the same subgroup (cols 17 and 18).
        x[row_col(3, 17)] = f32::INFINITY;
        x[row_col(3, 18)] = f32::INFINITY;

        let mut a_buf = vec![0xAAu8; a_tiles_bytes(m, k)];
        for row in 0..m {
            unsafe {
                pack_a_row_i8(&x[row * k..(row + 1) * k], row, m, k, a_buf.as_mut_ptr());
            }
        }

        // Col 0: all +1.0
        // Col 1: all -1.0
        // Col 2: col 17 = 0.0 (Inf * 0 -> NaN), others +1.0
        // Col 3: cols (17, 18) = (+1.0, -2.0) -> (+Inf) + (-Inf) = NaN
        // Col 4: cols (17, 18) = (+1.0, 0.0) -> (+Inf) + (Inf * 0) = NaN
        // Col 5: cols (17, 18) = (+1.0, +2.0) -> +Inf
        // Col 6: cols (17, 18) = (-1.0, -2.0) -> -Inf
        let mut w = vec![1.0f32; n * k];
        for c in 0..k {
            w[row_col(1, c)] = -1.0;
            w[row_col(2, c)] = if c == 17 { 0.0 } else { 1.0 };
        }
        w[row_col(3, 17)] = 1.0;
        w[row_col(3, 18)] = -2.0;
        w[row_col(4, 17)] = 1.0;
        w[row_col(4, 18)] = 0.0;
        w[row_col(5, 17)] = 1.0;
        w[row_col(5, 18)] = 2.0;
        w[row_col(6, 17)] = -1.0;
        w[row_col(6, 18)] = -2.0;

        let weights = unsafe {
            Weights::from_tensor(
                w.as_ptr().cast::<u8>(),
                &[n as u64, k as u64],
                &[k as u64, 1],
                operand,
            )
        };

        let mut out = vec![0.0f32; m * n];
        tile_i8_stream(&weights, 0, n, &x, &a_buf, m, |row, proj| {
            out[row * n..(row + 1) * n].copy_from_slice(proj);
        });

        let out_at = |row: usize, col: usize| out[row * n + col];
        // Single +Inf: * (+1) = +Inf, * (-1) = -Inf, * 0 = NaN.
        assert!(out_at(0, 0).is_infinite() && out_at(0, 0).is_sign_positive(), "got {}", out_at(0, 0));
        assert!(out_at(0, 1).is_infinite() && out_at(0, 1).is_sign_negative(), "got {}", out_at(0, 1));
        assert!(out_at(0, 2).is_nan(), "expected NaN for +Inf * 0, got {}", out_at(0, 2));
        // Single -Inf: * (+1) = -Inf, * (-1) = +Inf, * 0 = NaN.
        assert!(out_at(1, 0).is_infinite() && out_at(1, 0).is_sign_negative(), "got {}", out_at(1, 0));
        assert!(out_at(1, 1).is_infinite() && out_at(1, 1).is_sign_positive(), "got {}", out_at(1, 1));
        assert!(out_at(1, 2).is_nan(), "expected NaN for -Inf * 0, got {}", out_at(1, 2));
        // NaN * anything = NaN.
        assert!(out_at(2, 0).is_nan() && out_at(2, 1).is_nan());
        // Two +Inf in one subgroup: [+1, -2] -> NaN, [+1, 0] -> NaN, [+1, +2] -> +Inf, [-1, -2] -> -Inf.
        assert!(out_at(3, 3).is_nan(), "expected NaN for [+Inf,+Inf].[+1,-2], got {}", out_at(3, 3));
        assert!(out_at(3, 4).is_nan(), "expected NaN for [+Inf,+Inf].[+1,0], got {}", out_at(3, 4));
        assert!(out_at(3, 5).is_infinite() && out_at(3, 5).is_sign_positive(), "got {}", out_at(3, 5));
        assert!(out_at(3, 6).is_infinite() && out_at(3, 6).is_sign_negative(), "got {}", out_at(3, 6));
        // Finite rows remain finite and accurate.
        assert!((out_at(4, 0) - (0.5 * k as f32)).abs() < 1e-3, "got {}", out_at(4, 0));
    }

    #[test]
    fn amx_int8_group256_and_group512_pass_precision_r_le_8_gate() {
        if !int8_available() {
            return;
        }
        let operand = WeightOperand::of(
            Tier::detected().expect("host tier"),
            registry::dense(DType::F32),
        )
        .expect("dense f32");
        let cells = seismic_lang::lattice::RoundingCells::of(DType::BF16)
            .expect("BF16 rounding cells");

        let mut rng: u32 = 0x5EED_CAFE;
        let mut next_f32 = |rng: &mut u32| -> f32 {
            let mut s = 0.0f32;
            for _ in 0..4 {
                *rng ^= *rng << 13;
                *rng ^= *rng >> 17;
                *rng ^= *rng << 5;
                s += (*rng >> 8) as f32 * (1.0 / 16_777_216.0);
            }
            s - 2.0
        };

        // Qualify both group-256 (`decode_b_panel_i8_256`) and group-512
        // (`tile_i8_stream`) against the production governing-step admission
        // metric (`r = sqrt(Σ(c - d)² / Σ(w_BF16(d)² / 12)) <= 8.0` via
        // `seismic_lang::lattice::RoundingCells::of(DType::BF16)`), including
        // already-BF16 inputs and a low-amplitude half [0..256] beside a 4x
        // outlier half [256..512] inside the same 512-element group.
        let (m, n, k) = (64usize, 32usize, 1024usize);
        for &(label, half_outlier, bf16_inputs) in &[
            ("gaussian_f32", false, false),
            ("gaussian_bf16_inputs", false, true),
            ("low_half_beside_4x_outlier_half", true, true),
        ] {
            let mut x = vec![0.0f32; m * k];
            let mut w = vec![0.0f32; n * k];
            for row in 0..m {
                for col in 0..k {
                    let mut v = next_f32(&mut rng);
                    if half_outlier {
                        if (col % 512) < 256 {
                            v *= 0.5;
                        } else {
                            v *= 4.0;
                        }
                    }
                    if bf16_inputs {
                        v = f32::from_bits((f32_to_bf16_rne(v) as u32) << 16);
                    }
                    x[row * k + col] = v;
                }
            }
            for r in 0..n {
                for col in 0..k {
                    let mut v = next_f32(&mut rng);
                    if half_outlier && (col % 512) < 256 {
                        v *= 0.5;
                    }
                    w[r * k + col] = v;
                }
            }

            let weights = unsafe {
                Weights::from_tensor(
                    w.as_ptr().cast::<u8>(),
                    &[n as u64, k as u64],
                    &[k as u64, 1],
                    operand,
                )
            };

            let mut a_buf = vec![0xAAu8; a_tiles_bytes(m, k)];
            for row in 0..m {
                unsafe {
                    pack_a_row_i8(&x[row * k..(row + 1) * k], row, m, k, a_buf.as_mut_ptr());
                }
            }
            let mut out_512 = vec![0.0f32; m * n];
            tile_i8_stream(&weights, 0, n, &x, &a_buf, m, |row, proj| {
                out_512[row * n..(row + 1) * n].copy_from_slice(proj);
            });

            let n_groups_256 = k / K_SUBGROUP_I8;
            let dwords_len = k / 4;
            let mut out_256 = vec![0.0f32; m * n];
            for p in 0..(n / 16) {
                let mut b_panel = vec![[0u32; 16]; dwords_len];
                let mut b_scales = vec![[0.0f32; 16]; n_groups_256];
                weights.decode_b_panel_i8_256(p * 16, 16, &mut b_panel, &mut b_scales);
                for row in 0..m {
                    for g in 0..n_groups_256 {
                        let gs = g * K_SUBGROUP_I8;
                        let amax = x[row * k + gs..row * k + gs + K_SUBGROUP_I8]
                            .iter()
                            .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                        let a_sc = amax / 127.0;
                        let inv = if amax == 0.0 { 0.0 } else { 127.0 / amax };
                        let mut aq = [0i8; K_SUBGROUP_I8];
                        for i in 0..K_SUBGROUP_I8 {
                            aq[i] = (x[row * k + gs + i] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                        }
                        for c in 0..16 {
                            let mut acc = 0i32;
                            for s in 0..64 {
                                let bq = b_panel[g * 64 + s][c].to_le_bytes();
                                for j in 0..4 {
                                    acc += (aq[s * 4 + j] as i32) * (bq[j] as i8 as i32);
                                }
                            }
                            out_256[row * n + p * 16 + c] += (acc as f32) * (a_sc * b_scales[g][c]);
                        }
                    }
                }
            }

            let mut step_power = 0.0f64;
            let mut err_power_256 = 0.0f64;
            let mut err_power_512 = 0.0f64;
            for row in 0..m {
                for r in 0..n {
                    let mut ref_v = 0.0f64;
                    for d in 0..k {
                        ref_v += (x[row * k + d] as f64) * (w[r * k + d] as f64);
                    }
                    let width = cells
                        .width(u32::from(f32_to_bf16_rne(ref_v as f32)))
                        .expect("finite BF16 rounding cell width");
                    step_power += width * width / 12.0;
                    let d_256 = out_256[row * n + r] as f64 - ref_v;
                    let d_512 = out_512[row * n + r] as f64 - ref_v;
                    err_power_256 += d_256 * d_256;
                    err_power_512 += d_512 * d_512;
                }
            }
            assert!(step_power > 0.0, "{label}: zero BF16 step_power");
            let r_256 = (err_power_256 / step_power).sqrt();
            let r_512 = (err_power_512 / step_power).sqrt();
            assert!(
                r_256 <= 8.0,
                "{label}: group-256 governing-step r={r_256:.2} > 8.0"
            );
            assert!(
                r_512 <= 8.0,
                "{label}: group-512 governing-step r={r_512:.2} > 8.0"
            );
        }
    }

    #[test]
    #[should_panic(expected = "4-byte aligned")]
    fn i8_activation_view_rejects_misaligned_subslice() {
        let layout = I8ActivationLayout::compute(64, 512);
        let backing = vec![0u8; layout.total_bytes + 8];
        // Offset by 1 byte from a 4-byte-aligned base so scales_ptr is guaranteed misaligned.
        let base_off = (4 - (backing.as_ptr() as usize % 4)) % 4 + 1;
        let misaligned = &backing[base_off..base_off + layout.total_bytes];
        let _ = I8ActivationView::parse("test", misaligned, 64, 512);
    }

    #[test]
    #[should_panic(expected = "a_tiles too short")]
    fn i8_activation_view_rejects_short_k_buffer() {
        // For m=1, k=32, BF16 a_tiles_bytes(1, 32) == 1024 == scales_off,
        // leaving 0 bytes for the 4-byte scale; I8ActivationView must reject it.
        assert_eq!(a_tiles_bytes(1, 32), 1024);
        let short_buf = vec![0u8; a_tiles_bytes(1, 32)];
        let _ = I8ActivationView::parse("test", &short_buf, 1, 32);
    }

    #[test]
    fn amx_bf16_dense_nt_and_nn_acc_accuracy() {
        if !available() {
            return;
        }
        // Test exact attention shapes (64x32x256 QK^T and 64x256x32 PV) plus ragged.
        for &(m, n, k) in &[(64usize, 32usize, 256usize), (64, 256, 32), (19, 27, 96)] {
            let lda = k + 3;
            let ldb_nt = k + 5;
            let ldb_nn = n + 4;
            let ldc = n + 2;
            let a: Vec<f32> = (0..m * lda).map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02).collect();
            let b_nt: Vec<f32> = (0..n * ldb_nt).map(|i| (((i * 53 + 7) % 89) as f32 - 44.0) * 0.02).collect();
            let b_nn: Vec<f32> = (0..k * ldb_nn).map(|i| (((i * 29 + 13) % 83) as f32 - 41.0) * 0.02).collect();

            let mut a_tiles = Vec::new();
            pack_a_f32_matrix(&a, m, k, lda, &mut a_tiles);
            let mut c_nt = vec![0.0f32; m * ldc];
            let scale = 0.0625f32;
            gemm_bf16_nt_f32(&a_tiles, m, &b_nt, n, k, ldb_nt, scale, &mut c_nt, ldc);

            let bf16 = |x: f32| <crate::Bf16 as crate::Dense>::round(x) as f64;
            let (mut sq_err, mut sq_ref) = (0.0f64, 0.0f64);
            for i in 0..m {
                for j in 0..n {
                    let mut ref_sum = 0.0f64;
                    for p in 0..k {
                        ref_sum += bf16(a[i * lda + p]) * bf16(b_nt[j * ldb_nt + p]);
                    }
                    let expected = ref_sum * scale as f64;
                    let diff = c_nt[i * ldc + j] as f64 - expected;
                    sq_err += diff * diff;
                    sq_ref += expected * expected;
                }
            }
            let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(rel_rms < 1e-5, "gemm_bf16_nt_f32 ({m},{n},{k}) rel_rms={rel_rms:.6}");

            let mut c_nn = vec![0.25f32; m * ldc];
            gemm_bf16_nn_acc_f32(&a, m, lda, &b_nn, n, k, ldb_nn, &mut c_nn, ldc);
            let (mut sq_err, mut sq_ref) = (0.0f64, 0.0f64);
            for i in 0..m {
                for j in 0..n {
                    let mut ref_sum = 0.25f64;
                    for p in 0..k {
                        ref_sum += bf16(a[i * lda + p]) * bf16(b_nn[p * ldb_nn + j]);
                    }
                    let diff = c_nn[i * ldc + j] as f64 - ref_sum;
                    sq_err += diff * diff;
                    sq_ref += ref_sum * ref_sum;
                }
            }
            let rel_rms = (sq_err / sq_ref.max(1e-12)).sqrt();
            assert!(rel_rms < 1e-5, "gemm_bf16_nn_acc_f32 ({m},{n},{k}) rel_rms={rel_rms:.6}");
        }

        // k == 0 with empty A/B and nonzero strides must zero logical C without touching padding.
        let mut a_empty = Vec::new();
        pack_a_f32_matrix(&[], 3, 0, 7, &mut a_empty);
        let mut c_k0 = vec![f32::NAN; 3 * 5];
        for r in 0..3 {
            c_k0[r * 5 + 3] = 42.0;
            c_k0[r * 5 + 4] = -7.0;
        }
        gemm_bf16_nt_f32(&a_empty, 3, &[], 3, 0, 9, 1.0, &mut c_k0, 5);
        for r in 0..3 {
            for col in 0..3 {
                assert_eq!(c_k0[r * 5 + col], 0.0, "k=0 must zero logical C[{r},{col}]");
            }
            assert_eq!(c_k0[r * 5 + 3], 42.0);
            assert_eq!(c_k0[r * 5 + 4], -7.0);
        }
        gemm_bf16_nn_acc_f32(&[], 3, 7, &[], 3, 0, 9, &mut c_k0, 5);
        for r in 0..3 {
            assert_eq!(c_k0[r * 5 + 3], 42.0);
        }
    }

    #[test]
    fn bf16_tile_session_nesting_preserves_outer_tile_config() {
        if !amx_bf16_available() {
            return;
        }
        let (m, n, k) = (16usize, 16usize, 32usize);
        let a = vec![1.0f32; m * k];
        let b = vec![0.5f32; n * k];
        let mut a_tiles = Vec::new();
        pack_a_f32_matrix(&a, m, k, k, &mut a_tiles);

        let mut outer = Bf16TileSession::new();
        assert_eq!(AMX_TILE_DEPTH.with(|d| d.get()), 1);
        {
            let mut inner = Bf16TileSession::new();
            assert_eq!(AMX_TILE_DEPTH.with(|d| d.get()), 2);
            let mut c_inner = vec![0.0f32; m * n];
            inner.gemm_nt_prepacked(&a_tiles, m, &b, n, k, k, 1.0, &mut c_inner, n);
            assert!((c_inner[0] - 16.0).abs() < 1e-2);
        }
        // Dropping `inner` must not release `outer`'s live AMX tile config.
        assert_eq!(AMX_TILE_DEPTH.with(|d| d.get()), 1);
        let mut c_outer = vec![0.0f32; m * n];
        outer.gemm_nt_prepacked(&a_tiles, m, &b, n, k, k, 1.0, &mut c_outer, n);
        assert!((c_outer[0] - 16.0).abs() < 1e-2, "got {}", c_outer[0]);
        drop(outer);
        assert_eq!(AMX_TILE_DEPTH.with(|d| d.get()), 0);
    }

    #[test]
    fn prepacked_bf16_extents_reject_release_overflow_before_amx() {
        // 1. `panel_k_tiles * A_TILE_BYTES` wrapping to 0 in release mode must panic.
        let wrap_k_tiles = (usize::MAX / A_TILE_BYTES) + 1;
        assert!(
            std::panic::catch_unwind(|| checked_b_panels_extents("test", 16, wrap_k_tiles)).is_err(),
            "panel_bytes overflow must panic in release mode"
        );
        // 2. `total_panels * panel_bytes` wrapping to 0 in release mode must panic.
        let half_bits = usize::BITS / 2;
        let big_k_tiles = 1usize << (half_bits - 6);
        let big_n = 16usize << (half_bits - 4);
        assert!(
            std::panic::catch_unwind(|| checked_b_panels_extents("test", big_n, big_k_tiles)).is_err(),
            "total_bytes overflow must panic in release mode"
        );
        // 3. `a_tiles_bytes` overflow must panic in release mode.
        assert!(
            std::panic::catch_unwind(|| a_tiles_bytes(16, (usize::MAX / A_TILE_BYTES) * A_TILE_K + A_TILE_K)).is_err(),
            "a_tiles_bytes overflow must panic in release mode"
        );
        // 4. On AMX-BF16 hosts, prepacked consumer rejects overflowing `panel_k_tiles`
        //    with an empty `b_panels` slice BEFORE executing any AMX instruction.
        #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
        if amx_bf16_available() {
            let a = vec![0.0f32; 32];
            let mut c = vec![0.0f32; 16];
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut session = Bf16TileSession::new();
                session.gemm_nn_acc_prepacked_b(&a, 1, 32, &[], wrap_k_tiles, 16, 32, &mut c, 16);
            }));
            assert!(res.is_err(), "gemm_nn_acc_prepacked_b must reject overflowing panel_k_tiles");
        }
    }

    #[test]
    fn i8_group_scale_handles_normal_subnormal_zero_and_nonfinite() {
        let (s_zero, inv_zero) = i8_group_scale(0.0);
        assert_eq!(s_zero, 0.0);
        assert_eq!(inv_zero, None);

        for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (s, inv) = i8_group_scale(nonfinite);
            assert!(s.is_nan(), "nonfinite {nonfinite} must produce NaN scale");
            assert_eq!(inv, None);
        }

        // Normal maxima produce finite fast_inv and exact amax / 127.0 scale.
        for normal in [127.0f32 * f32::MIN_POSITIVE, 1.0, 127.0, f32::MAX] {
            let (s, inv) = i8_group_scale(normal);
            assert_eq!(s.to_bits(), (normal / 127.0).to_bits());
            let inv = inv.expect("normal scale must yield finite fast_inv");
            assert!(inv.is_finite() && inv > 0.0);
        }

        // Subnormal-scale maxima never underflow scale to 0.0 and route to `code` (`fast_inv == None`).
        for tiny in [
            127.0 * f32::MIN_POSITIVE * 0.999,
            1e-37,
            1e-40,
            64.0 * f32::from_bits(1) * 0.9,
            f32::from_bits(1),
        ] {
            let (s, inv) = i8_group_scale(tiny);
            assert!(s > 0.0 && s < f32::MIN_POSITIVE, "tiny={tiny:e} -> s={s:e}");
            assert_eq!(inv, None);
            assert!(f64::from(s) * 127.0 >= f64::from(tiny));
            let q = seismic_lang::cpu::code(tiny, s);
            assert!(q >= 1 && q <= 127, "tiny={tiny:e} coded to {q}");
            assert_eq!(seismic_lang::cpu::code(0.0, s), 0);
        }
    }
}
