//! The tile kernel: weight rows against one or more quantized activation
//! rows, each weight block decoded once for all of them.
//!
//! Per eight weight rows and activation block, the integer core multiplies
//! the rows' codes a step of four columns at a time (`[row][4 codes]`: one
//! vector on AVX2, two on NEON) against each activation row of a strip of
//! up to eight ([`Q8Tile`]; a [`Q8Block`] is a one-row one), and the
//! combine applies the rows' coefficients ([`Side`]); with `i8mm`, strips of
//! two or more rows multiply pairs of steps of pairs of rows by pairs of
//! activation rows instead (`smmla`, [`core_mmla`]). A rows8 tile's code
//! spans are such steps already (its panels, `registry::Layout::Rows8`):
//! read in place for one strip ([`Spans`]), else decoded once into a
//! [`Panel`]; any other rows' packets are transposed into one.
//!
//! The integer core forms, per row and activation row, the exact integers
//! the single-row dots form, and hands each unit's (a coefficient group, at
//! most a packet: `Coefficients::UNIT`) to the coefficient component's own
//! accumulator as it forms them (`Coefficients::Units`, [`Integers::add`]):
//! with integer unit coefficients the block's `scaled` and `minimums`
//! ([`Scaled`]), else the unit's fused `f32` terms, in unit order
//! ([`Sums`]); no unit's integers are kept. The combine then applies the
//! rest of the coefficient component's own `f32` arithmetic in its own
//! order, every row a lane (`Coefficients::tile_combine`). So every output
//! is the single-row dot's bit for bit, whatever the instructions, the
//! source and the strip.
//!
//! x86 takes the codes as every x86 dot does (`packed_x86::shift`): unsigned
//! bytes shifted by their least value, whose sum against the activations it
//! corrects by the block sums, added in 16- or 32-bit lanes before widening
//! by the units' integers (`x86`); codes whose range exceeds the byte
//! products' take the sign form, one step at a time.

use super::*;
use crate::quant::Q8Tile;

#[cfg(target_arch = "x86_64")]
mod x86;

/// Units of a block at most: sixteen-value groups.
pub(super) const UNITS: usize = Q8_BLOCK / 16;

/// Steps of four columns of a block.
const STEPS: usize = Q8_BLOCK / 4;

/// Eight rows' codes of one block: `[k/4][row][4 codes]`, as the core
/// takes them (x86: the values less [`least`]; else the values).
#[repr(C, align(64))]
pub(super) struct Panel([[i8; 32]; STEPS]);

/// Eight rows' coefficients of one block, per unit and row where they
/// vary by unit: the integer each unit's sum is widened by (a scale code,
/// or 1), the minimum codes and the factors (scale and bias factor) of
/// hierarchical coefficients, the scales and biases of direct ones; and, for
/// the x86 core, per pair of 16-value groups the codes the block sums are
/// widened by ([`group_pairs`]): `[0]` the scale codes times the codes'
/// shift, `[1]` the minimum codes.
pub struct Side {
    pub(super) widen: [[i32; 8]; UNITS],
    pub(super) minimums: [[i32; 8]; UNITS],
    pub(super) factors: [[f32; 8]; 2],
    pub(super) scales: [[f32; 8]; UNITS],
    pub(super) biases: [[f32; 8]; UNITS],
    #[cfg(target_arch = "x86_64")]
    pub(super) pairs: [[[i32; 8]; Q8_BLOCK / PACKET]; 2],
}

/// Direct coefficients' sums: per activation row `a` and weight row `r`,
/// the single-row dot's fused sum over the units added so far, in unit
/// order (`fma(d_p, scale * Σ code a + bias * Σ a, sum)`). Each unit's
/// integers are combined as the core forms them, so no unit's are kept.
pub struct Sums<const W: usize> {
    pub(super) values: [[f32; 8]; W],
}

/// Integer-unit coefficients' accumulated sums: per activation row and
/// weight row the block's `scaled` (`Σ_p d_p (Σ_{u∈p} widen_u Σ code a)`)
/// and `minimums` (`Σ_p d_p (Σ_{u∈p} minimum_u Σ a)`), formed packet by
/// packet in `f32` from each packet's exact `i32` sums.
pub struct Scaled<const W: usize> {
    pub(super) scaled: [[f32; 8]; W],
    pub(super) minimums: [[f32; 8]; W],
    packet_scaled: [[i32; 8]; W],
    packet_minimums: [[i32; 8]; W],
}

/// A coefficient component's exact integers of a block against a strip of
/// `W` activation rows (`Coefficients::Units`).
pub trait Integers<const W: usize>: Sized {
    /// No unit's integers.
    const ZERO: Self;

    /// Adds unit `u`'s exact integers of activation row `a`, `sums[r]` per
    /// weight row, each widened by its integer (`Side::widen`). An
    /// activation row's units arrive in unit order.
    fn add<K: Coefficients, const R: usize>(&mut self, u: usize, a: usize, sums: [i32; 8], side: &Side, x: &Q8Tile<R>);

    /// Adds unit `u`'s exact integers for weight rows `4 * quad .. 4 * quad + 4`
    /// of activation row `a` directly from a NEON register.
    ///
    /// # Safety
    /// `quad < 2`, `a < W`, and `u` lies in the block's units.
    #[cfg(target_arch = "aarch64")]
    unsafe fn add_neon_quad<K: Coefficients, const R: usize>(
        &mut self,
        u: usize,
        a: usize,
        quad: usize,
        sums: std::arch::aarch64::int32x4_t,
        side: &Side,
        x: &Q8Tile<R>,
    );

    /// The x86 core's, of the source's first `packets` packets.
    ///
    /// # Safety
    /// The tier has AVX2 (and AVX-512 for pair lanes); the packets lie in
    /// the source's block.
    #[cfg(target_arch = "x86_64")]
    unsafe fn x86<C: Codes, K: Coefficients, V: Vectors, S: Source, const R: usize>(source: S, side: &Side, x: &Q8Tile<R>, packets: usize) -> Self;
}

impl<const W: usize> Integers<W> for Sums<W> {
    const ZERO: Self = Self { values: [[0.0; 8]; W] };

    /// The unit's fused terms, as `Coefficients::dot_q8` adds them.
    #[inline(always)]
    fn add<K: Coefficients, const R: usize>(&mut self, u: usize, a: usize, sums: [i32; 8], side: &Side, x: &Q8Tile<R>) {
        let codes = if K::BIASED { unit_sum(x, K::UNIT, u, a) } else { 0 };
        let d = x.d[a][u * K::UNIT / PACKET];
        for (r, value) in self.values[a].iter_mut().enumerate() {
            let term = side.scales[u][r] * sums[r] as f32;
            let term = if K::BIASED { side.biases[u][r].mul_add(codes as f32, term) } else { term };
            *value = d.mul_add(term, *value);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn add_neon_quad<K: Coefficients, const R: usize>(
        &mut self,
        u: usize,
        a: usize,
        quad: usize,
        sums: std::arch::aarch64::int32x4_t,
        side: &Side,
        x: &Q8Tile<R>,
    ) {
        use std::arch::aarch64::*;
        unsafe {
            let offset = 4 * quad;
            let d = vdupq_n_f32(x.d[a][u * K::UNIT / PACKET]);
            let scales = vld1q_f32(side.scales[u][offset..].as_ptr());
            let mut term = vmulq_f32(scales, vcvtq_f32_s32(sums));
            if K::BIASED {
                let codes = vdupq_n_f32(unit_sum(x, K::UNIT, u, a) as f32);
                let biases = vld1q_f32(side.biases[u][offset..].as_ptr());
                term = vfmaq_f32(term, biases, codes);
            }
            let ptr = self.values[a][offset..].as_mut_ptr();
            vst1q_f32(ptr, vfmaq_f32(vld1q_f32(ptr), d, term));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86<C: Codes, K: Coefficients, V: Vectors, S: Source, const R: usize>(source: S, side: &Side, x: &Q8Tile<R>, packets: usize) -> Self {
        unsafe { x86::units::<C, K, V, S, Self, W, R>(source, side, x, packets) }
    }
}

/// Exact integer unit dots per activation row, unit, and weight row, used when
/// combining two code streams (e.g. residual Trellis base + residual) per packet
/// in the exact single-row FMA order.
struct RawUnitDots<const W: usize> {
    dots: [[[i32; 8]; UNITS]; W],
}

impl<const W: usize> Integers<W> for RawUnitDots<W> {
    const ZERO: Self = Self { dots: [[[0; 8]; UNITS]; W] };

    #[inline(always)]
    fn add<K: Coefficients, const R: usize>(&mut self, u: usize, a: usize, sums: [i32; 8], _side: &Side, _x: &Q8Tile<R>) {
        self.dots[a][u] = sums;
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn add_neon_quad<K: Coefficients, const R: usize>(
        &mut self,
        u: usize,
        a: usize,
        quad: usize,
        sums: std::arch::aarch64::int32x4_t,
        _side: &Side,
        _x: &Q8Tile<R>,
    ) {
        unsafe { std::arch::aarch64::vst1q_s32(self.dots[a][u][4 * quad..].as_mut_ptr(), sums) };
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86<C: Codes, K: Coefficients, V: Vectors, S: Source, const R: usize>(source: S, side: &Side, x: &Q8Tile<R>, packets: usize) -> Self {
        unsafe { x86::units::<C, K, V, S, Self, W, R>(source, side, x, packets) }
    }
}

impl<const W: usize> Integers<W> for Scaled<W> {
    const ZERO: Self = Self {
        scaled: [[0.0; 8]; W],
        minimums: [[0.0; 8]; W],
        packet_scaled: [[0; 8]; W],
        packet_minimums: [[0; 8]; W],
    };

    /// The unit added into the packet's `scaled` and `minimums`, flushed
    /// into the block's `f32` sums at the end of each packet.
    #[inline(always)]
    fn add<K: Coefficients, const R: usize>(&mut self, u: usize, a: usize, sums: [i32; 8], side: &Side, x: &Q8Tile<R>) {
        let codes = if K::BIASED { unit_sum(x, K::UNIT, u, a) } else { 0 };
        let (ps, pm) = (&mut self.packet_scaled[a], &mut self.packet_minimums[a]);
        for (r, sum) in sums.into_iter().enumerate() {
            ps[r] += sum;
            if K::BIASED {
                pm[r] += side.minimums[u][r] * codes;
            }
        }
        let units_per_packet = PACKET / K::UNIT;
        if u % units_per_packet == units_per_packet - 1 {
            let d = x.d[a][u / units_per_packet];
            let (scaled, minimums) = (&mut self.scaled[a], &mut self.minimums[a]);
            for r in 0..8 {
                scaled[r] = d.mul_add(ps[r] as f32, scaled[r]);
                ps[r] = 0;
                if K::BIASED {
                    minimums[r] = d.mul_add(pm[r] as f32, minimums[r]);
                    pm[r] = 0;
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn add_neon_quad<K: Coefficients, const R: usize>(
        &mut self,
        u: usize,
        a: usize,
        quad: usize,
        sums: std::arch::aarch64::int32x4_t,
        side: &Side,
        x: &Q8Tile<R>,
    ) {
        use std::arch::aarch64::*;
        unsafe {
            let offset = 4 * quad;
            let units_per_packet = PACKET / K::UNIT;
            if units_per_packet == 1 {
                let d = vdupq_n_f32(x.d[a][u]);
                let scaled_ptr = self.scaled[a][offset..].as_mut_ptr();
                vst1q_f32(scaled_ptr, vfmaq_f32(vld1q_f32(scaled_ptr), d, vcvtq_f32_s32(sums)));
                if K::BIASED {
                    let codes = vdupq_n_s32(unit_sum(x, K::UNIT, u, a));
                    let minimums = vld1q_s32(side.minimums[u][offset..].as_ptr());
                    let min_ptr = self.minimums[a][offset..].as_mut_ptr();
                    vst1q_f32(min_ptr, vfmaq_f32(vld1q_f32(min_ptr), d, vcvtq_f32_s32(vmulq_s32(minimums, codes))));
                }
            } else {
                let ps_ptr = self.packet_scaled[a][offset..].as_mut_ptr();
                let ps = vaddq_s32(vld1q_s32(ps_ptr), sums);
                let pm = if K::BIASED {
                    let codes = vdupq_n_s32(unit_sum(x, K::UNIT, u, a));
                    let minimums = vld1q_s32(side.minimums[u][offset..].as_ptr());
                    let pm_ptr = self.packet_minimums[a][offset..].as_mut_ptr();
                    vaddq_s32(vld1q_s32(pm_ptr), vmulq_s32(minimums, codes))
                } else {
                    vdupq_n_s32(0)
                };
                if u % units_per_packet == units_per_packet - 1 {
                    let d = vdupq_n_f32(x.d[a][u / units_per_packet]);
                    let scaled_ptr = self.scaled[a][offset..].as_mut_ptr();
                    vst1q_f32(scaled_ptr, vfmaq_f32(vld1q_f32(scaled_ptr), d, vcvtq_f32_s32(ps)));
                    vst1q_s32(ps_ptr, vdupq_n_s32(0));
                    if K::BIASED {
                        let min_ptr = self.minimums[a][offset..].as_mut_ptr();
                        vst1q_f32(min_ptr, vfmaq_f32(vld1q_f32(min_ptr), d, vcvtq_f32_s32(pm)));
                        vst1q_s32(self.packet_minimums[a][offset..].as_mut_ptr(), vdupq_n_s32(0));
                    }
                } else {
                    vst1q_s32(ps_ptr, ps);
                    if K::BIASED {
                        vst1q_s32(self.packet_minimums[a][offset..].as_mut_ptr(), pm);
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86<C: Codes, K: Coefficients, V: Vectors, S: Source, const R: usize>(source: S, side: &Side, x: &Q8Tile<R>, packets: usize) -> Self {
        unsafe { x86::scaled::<C, K, V, S, W, R>(source, side, x, packets) }
    }
}

/// The sum of activation row `a`'s codes over unit `u` of `unit` values.
#[inline(always)]
pub(super) fn unit_sum<const R: usize>(x: &Q8Tile<R>, unit: usize, u: usize, a: usize) -> i32 {
    // A loop, not an iterator chain: its `fold` would compile out of line.
    let (per, mut sum) = (unit / 16, 0);
    for j in u * per..(u + 1) * per {
        sum += i32::from(x.sums[a][j]);
    }
    sum
}

/// The eight scales from `first`, one after another, each as
/// [`Scale::read`] reads it.
///
/// # Safety
/// `first` addresses eight scales.
#[inline(always)]
pub(super) unsafe fn read8<S: Scale, V: Vectors>(first: *const u8) -> [f32; 8] {
    let mut scales = [0.0f32; 8];
    #[cfg(target_arch = "x86_64")]
    if V::QUANTIZED_DOTS >= 1 {
        unsafe { std::arch::x86_64::_mm256_storeu_ps(scales.as_mut_ptr(), S::read8(first, S::BYTES)) };
        return scales;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let [low, high] = S::read8_neon(first, S::BYTES);
        std::arch::aarch64::vst1q_f32(scales.as_mut_ptr(), low);
        std::arch::aarch64::vst1q_f32(scales.as_mut_ptr().add(4), high);
        return scales;
    }
    #[allow(unreachable_code)]
    {
        for (r, scale) in scales.iter_mut().enumerate() {
            *scale = unsafe { S::read(first.add(r * S::BYTES)) };
        }
        scales
    }
}

/// The value the core takes codes `C` less, which it adds back against the
/// block sums: nonzero only for x86's shifted codes (`x86::least`).
const fn least<C: Codes, K: Coefficients, V: Vectors>() -> i32 {
    #[cfg(target_arch = "x86_64")]
    if V::QUANTIZED_DOTS >= 1 {
        return x86::least::<C, K, V>();
    }
    0
}

/// Lane `r` of pair `i` of `out`, for pairs `0..packets`: the codes
/// (`codes[u][r]`, per unit of `unit` values) of row `r`'s 16-value groups
/// `2 i` and `2 i + 1`, times `factor`, as the low and high 16-bit halves.
///
/// # Safety
/// The caller's tier has AVX2 (`V::QUANTIZED_DOTS >= 1`).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn group_pairs(codes: &[[i32; 8]; UNITS], unit: usize, factor: i32, packets: usize, out: &mut [[i32; 8]; Q8_BLOCK / PACKET]) {
    use std::arch::x86_64::*;
    unsafe {
        let f = _mm256_set1_epi32(factor);
        let mask = _mm256_set1_epi32(0xffff);
        for (i, out) in out.iter_mut().enumerate().take(packets) {
            let lo = _mm256_loadu_si256(codes[2 * i * 16 / unit].as_ptr().cast());
            let hi = _mm256_loadu_si256(codes[(2 * i + 1) * 16 / unit].as_ptr().cast());
            let (lo, hi) = if factor == 1 {
                (lo, hi)
            } else {
                (_mm256_mullo_epi32(lo, f), _mm256_mullo_epi32(hi, f))
            };
            let packed = _mm256_or_si256(_mm256_and_si256(lo, mask), _mm256_slli_epi32::<16>(hi));
            _mm256_storeu_si256(out.as_mut_ptr().cast(), packed);
        }
    }
}

/// Where the core reads its weight steps.
pub trait Source: Copy {
    /// Step `step`'s codes of the eight rows as the AVX2 core takes them.
    ///
    /// # Safety
    /// The tier has AVX2; `step` lies in the source's block.
    #[cfg(target_arch = "x86_64")]
    unsafe fn x86(self, step: usize) -> std::arch::x86_64::__m256i;

    /// Steps `2 pair` and `2 pair + 1` as the AVX-512 core takes them: lane
    /// `2 r + h` row `r`'s four codes of step `2 pair + h`.
    ///
    /// # Safety
    /// The tier has AVX-512 (BW); both steps lie in the source's block.
    #[cfg(target_arch = "x86_64")]
    unsafe fn x86_pair(self, pair: usize) -> std::arch::x86_64::__m512i;

    /// Step `step`'s values of rows `4 quad .. 4 quad + 4`.
    ///
    /// # Safety
    /// `step` lies in the source's block.
    #[cfg(target_arch = "aarch64")]
    unsafe fn neon(self, step: usize, quad: usize) -> std::arch::aarch64::int8x16_t;

    /// Prefetch the cache lines of packet `local` in the lookahead block, if any.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn prefetch_packet(self, _local: usize) {}

    /// Step `step`'s values, without quantized dots.
    fn values(self, step: usize) -> [i8; 32];
}

/// A decoded panel.
#[derive(Clone, Copy)]
struct Decoded<'a>(&'a Panel);

impl Source for Decoded<'_> {
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(self, step: usize) -> std::arch::x86_64::__m256i {
        unsafe { std::arch::x86_64::_mm256_load_si256(self.0 .0[step].as_ptr().cast()) }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_pair(self, pair: usize) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;
        unsafe {
            let steps = _mm512_loadu_si512(self.0 .0[2 * pair].as_ptr().cast());
            _mm512_permutexvar_epi32(_mm512_loadu_si512(x86::INTERLEAVE_ONE.as_ptr().cast()), steps)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(self, step: usize, quad: usize) -> std::arch::aarch64::int8x16_t {
        unsafe { std::arch::aarch64::vld1q_s8(self.0 .0[step][16 * quad..].as_ptr()) }
    }

    #[inline(always)]
    fn values(self, step: usize) -> [i8; 32] {
        self.0 .0[step]
    }
}

/// A rows8 tile's code spans of one block (its low plane's, and its high
/// plane's), a step decoded where read: its unit's slot, the high bits
/// joined, each raw code's value (`Codes::PANEL`), as the core of
/// coefficients `K` on tier `V` takes them.
struct Spans<C, K, V> {
    low: *const u8,
    high: *const u8,
    #[cfg(target_arch = "x86_64")]
    pf_low: *const u8,
    #[cfg(target_arch = "x86_64")]
    pf_high: *const u8,
    codes: PhantomData<(C, K, V)>,
}

impl<C, K, V> Clone for Spans<C, K, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C, K, V> Copy for Spans<C, K, V> {}

impl<C: Codes, K: Coefficients, V: Vectors> Spans<C, K, V> {
    /// How the codes lie in the spans (no spans hold grid codes, whose
    /// rows are never `Row::panel_tile`).
    const PANEL: PanelCodes = match C::PANEL {
        Some(panel) => panel,
        None => PanelCodes { low: 8, high: 0, values: CodeValues::Affine { double: false, offset: 0 } },
    };

    /// The x86 operand of each raw code: its value, less [`least`].
    #[cfg(target_arch = "x86_64")]
    const OPERANDS: CodeValues = Self::PANEL.values.less(least::<C, K, V>());

    /// Eight rows' signed `i8` values of one 4-column `step`, without the VNNI
    /// unsigned shift (`Self::PANEL.values` directly).
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_signed(self, step: usize) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let panel = Self::PANEL;
        unsafe {
            let mut raw = packed_x86::panel_step(self.low, step, panel.low);
            if panel.high > 0 {
                let high = packed_x86::panel_step(self.high, step, panel.high);
                raw = _mm256_or_si256(raw, _mm256_sll_epi16(high, _mm_cvtsi32_si128(panel.low as i32)));
            }
            panel.values.x86(raw)
        }
    }
}

/// Decodes up to 16 `rows8` rows from `first` directly into an AMX-INT8 B-panel
/// (`b_panel`: `[k / 4][16]` dwords = `[step][col 0..16][4 i8 codes]`) and
/// per-256-column-block `f32` scales (`b_scales`: `[k / 256][16]`), with zero
/// intermediate `f32`/`i8` row buffers and zero transpose.
///
/// Returns `false` if any 8-row half is not a `rows8` panel tile (caller falls back).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) unsafe fn decode_b_panel_i8_256_rows8<C: Codes, K: Coefficients, const STORAGE: usize, V: Vectors>(
    first: *const u8,
    geometry: &RowGeometry,
    cols: usize,
    k: usize,
    b_panel: &mut [[u32; 16]],
    b_scales: &mut [[f32; 16]],
) -> bool {
    use std::arch::x86_64::*;
    debug_assert!(cols <= 16 && k % Q8_BLOCK == 0);
    let blocks = k / Q8_BLOCK;
    let units = Q8_BLOCK / K::UNIT;
    let steps_per_unit = K::UNIT / 4;

    // Verify every active 8-row half is a `rows8` panel tile before writing.
    let half0_live = cols.min(8);
    let mut rows0 = geometry.rows::<8>(first);
    if !Row::panel_tile(&rows0, half0_live) {
        return false;
    }
    for r in half0_live..8 {
        rows0[r] = rows0[0];
    }
    let half1_live = cols.saturating_sub(8);
    let rows1 = if half1_live > 0 {
        let mut rows = geometry.rows::<8>(first.wrapping_add(8 * geometry.stride));
        if !Row::panel_tile(&rows, half1_live) {
            return false;
        }
        for r in half1_live..8 {
            rows[r] = rows[0];
        }
        Some(rows)
    } else {
        None
    };

    let mut side = Side {
        widen: [[1; 8]; UNITS],
        minimums: [[0; 8]; UNITS],
        factors: [[0.0; 8]; 2],
        scales: [[0.0; 8]; UNITS],
        biases: [[0.0; 8]; UNITS],
        pairs: [[[0; 8]; Q8_BLOCK / PACKET]; 2],
    };

    // SAFETY: caller guarantees `V::TIER.vector_bytes() == 64` (AVX-512F + AVX2).
    let expand4 = unsafe {
        _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3)
    };

    for s in &mut b_scales[..blocks] {
        *s = [0.0; 16];
    }

    let halves: [(usize, usize, &[Row; 8]); 2] = match &rows1 {
        Some(r1) => [(0, half0_live, &rows0), (1, half1_live, r1)],
        None => [(0, half0_live, &rows0), (1, 0, &rows0)],
    };

    for &(half, live, rows) in &halves {
        if live == 0 {
            for step in &mut b_panel[..blocks * STEPS] {
                step[8..16].fill(0);
            }
            continue;
        }
        let col_off = half * 8;
        for b in 0..blocks {
            if b + 1 < blocks {
                let next = At::group(&rows[0], (b + 1) * (Q8_BLOCK / STORAGE));
                next.prefetch_codes();
                let sc_ptr = next.plane(RowPlaneRole::Scales);
                if !sc_ptr.is_null() {
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(sc_ptr.cast()) };
                }
            }
            unsafe { K::tile_side::<STORAGE, V>(rows, b, Q8_BLOCK / PACKET, true, &mut side) };
            let mut u_scales = [[0.0f32; 8]; UNITS];
            let mut u_biases = [[0.0f32; 8]; UNITS];
            for u in 0..units {
                if K::INTEGER_UNITS {
                    for r in 0..live {
                        u_scales[u][r] = side.factors[0][r] * (side.widen[u][r] as f32);
                        if K::BIASED {
                            let bias = side.factors[1][r] * (side.minimums[u][r] as f32);
                            u_biases[u][r] = if K::SUBTRACT_BIAS { -bias } else { bias };
                        }
                    }
                } else {
                    for r in 0..live {
                        u_scales[u][r] = side.scales[u][r];
                        if K::BIASED {
                            u_biases[u][r] = side.biases[u][r];
                        }
                    }
                }
            }

            let at = At::group(&rows[0], b * (Q8_BLOCK / STORAGE));
            let spans = Spans::<C, K, V> {
                low: at.plane(RowPlaneRole::Codes),
                high: at.plane(RowPlaneRole::High),
                pf_low: std::ptr::null(),
                pf_high: std::ptr::null(),
                codes: PhantomData,
            };

            let mut raw_steps = [unsafe { _mm256_setzero_si256() }; STEPS];
            let mut gmax = [0.0f32; 8];
            let mut nonfinite = [false; 8];
            for u in 0..units {
                let mut vmin = unsafe { _mm256_set1_epi8(127) };
                let mut vmax = unsafe { _mm256_set1_epi8(-128) };
                let s0 = u * steps_per_unit;
                for s in 0..steps_per_unit {
                    let v = unsafe { spans.x86_signed(s0 + s) };
                    raw_steps[s0 + s] = v;
                    vmin = unsafe { _mm256_min_epi8(vmin, v) };
                    vmax = unsafe { _mm256_max_epi8(vmax, v) };
                }
                // Reduce each 4-byte lane (one row's 4 K-columns) into byte 0 of each u32.
                let vmin = unsafe {
                    let t = _mm256_min_epi8(vmin, _mm256_srli_epi32::<16>(vmin));
                    _mm256_min_epi8(t, _mm256_srli_epi16::<8>(t))
                };
                let vmax = unsafe {
                    let t = _mm256_max_epi8(vmax, _mm256_srli_epi32::<16>(vmax));
                    _mm256_max_epi8(t, _mm256_srli_epi16::<8>(t))
                };
                let mut min_words = [0u32; 8];
                let mut max_words = [0u32; 8];
                unsafe {
                    _mm256_storeu_si256(min_words.as_mut_ptr().cast(), vmin);
                    _mm256_storeu_si256(max_words.as_mut_ptr().cast(), vmax);
                }
                for r in 0..live {
                    let sc = u_scales[u][r];
                    let bi = u_biases[u][r];
                    if !sc.is_finite() || !bi.is_finite() {
                        nonfinite[r] = true;
                        continue;
                    }
                    let lo_v = sc.mul_add((min_words[r] as i8) as f32, bi).abs();
                    let hi_v = sc.mul_add((max_words[r] as i8) as f32, bi).abs();
                    gmax[r] = gmax[r].max(lo_v).max(hi_v);
                }
            }

            let mut inv = [0.0f32; 8];
            for r in 0..live {
                if nonfinite[r] {
                    b_scales[b][col_off + r] = f32::NAN;
                    inv[r] = 0.0;
                } else if gmax[r] == 0.0 {
                    b_scales[b][col_off + r] = 0.0;
                    inv[r] = 0.0;
                } else {
                    b_scales[b][col_off + r] = gmax[r] / 127.0;
                    inv[r] = 127.0 / gmax[r];
                }
            }

            let step_base = b * STEPS;
            for u in 0..units {
                let mut qs = [0.0f32; 8];
                let mut qb = [0.0f32; 8];
                for r in 0..live {
                    if inv[r] != 0.0 {
                        qs[r] = u_scales[u][r] * inv[r];
                        qb[r] = u_biases[u][r] * inv[r];
                    }
                }
                unsafe {
                    let qs_lo = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(_mm_loadu_ps(qs.as_ptr())));
                    let qs_hi = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(_mm_loadu_ps(qs.as_ptr().add(4))));
                    let qb_lo = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(_mm_loadu_ps(qb.as_ptr())));
                    let qb_hi = _mm512_permutexvar_ps(expand4, _mm512_castps128_ps512(_mm_loadu_ps(qb.as_ptr().add(4))));
                    let s0 = u * steps_per_unit;
                    for s in 0..steps_per_unit {
                        let v = raw_steps[s0 + s];
                        let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(v)));
                        let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(v)));
                        let flo = if K::BIASED { _mm512_fmadd_ps(qs_lo, lo, qb_lo) } else { _mm512_mul_ps(qs_lo, lo) };
                        let fhi = if K::BIASED { _mm512_fmadd_ps(qs_hi, hi, qb_hi) } else { _mm512_mul_ps(qs_hi, hi) };
                        let qlo = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(flo));
                        let qhi = _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(fhi));
                        let dst = b_panel[step_base + s0 + s].as_mut_ptr().add(col_off).cast::<u8>();
                        _mm_storeu_si128(dst.cast::<__m128i>(), qlo);
                        _mm_storeu_si128(dst.add(16).cast::<__m128i>(), qhi);
                        if live < 8 {
                            b_panel[step_base + s0 + s][col_off + live..col_off + 8].fill(0);
                        }
                    }
                }
            }
        }
    }
    true
}

impl<C: Codes, K: Coefficients, V: Vectors> Source for Spans<C, K, V> {
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86(self, step: usize) -> std::arch::x86_64::__m256i {
        use std::arch::x86_64::*;
        let panel = Self::PANEL;
        unsafe {
            let mut raw = packed_x86::panel_step(self.low, step, panel.low);
            if panel.high > 0 {
                let high = packed_x86::panel_step(self.high, step, panel.high);
                raw = _mm256_or_si256(raw, _mm256_sll_epi16(high, _mm_cvtsi32_si128(panel.low as i32)));
            }
            Self::OPERANDS.x86(raw)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn x86_pair(self, pair: usize) -> std::arch::x86_64::__m512i {
        use std::arch::x86_64::*;
        let panel = Self::PANEL;
        unsafe {
            let mut raw = x86::panel_pair(self.low, pair, panel.low);
            if panel.high > 0 {
                let high = x86::panel_pair(self.high, pair, panel.high);
                raw = _mm512_or_si512(raw, _mm512_sll_epi16(high, _mm_cvtsi32_si128(panel.low as i32)));
            }
            Self::OPERANDS.x86_wide(raw)
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn neon(self, step: usize, quad: usize) -> std::arch::aarch64::int8x16_t {
        use std::arch::aarch64::*;
        let panel = Self::PANEL;
        unsafe {
            let mut raw = packed_neon::panel_step(self.low, step, quad, panel.low);
            if panel.high > 0 {
                let high = packed_neon::panel_step(self.high, step, quad, panel.high);
                raw = vorrq_u8(raw, vshlq_u8(high, vdupq_n_s8(panel.low as i8)));
            }
            panel.values.neon(vreinterpretq_s8_u8(raw))
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn prefetch_packet(self, local: usize) {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let panel = Self::PANEL;
        // Budget <= 2 prefetches per packet (<= 16 per block, matching L1D LFB
        // depth): 64-byte stride for 4-bit single-plane panels (128 B/packet),
        // 128-byte stride (relying on L2 spatial prefetch for the companion
        // line) on wider multi-plane / 8-bit panels.
        let step = if panel.high == 0 && panel.low <= 4 { 64 } else { 128 };
        if !self.pf_low.is_null() {
            let pkt_bytes = 32 * panel.low as usize;
            if pkt_bytes >= step {
                let base = self.pf_low.wrapping_add(local * pkt_bytes);
                let mut off = 0;
                while off < pkt_bytes {
                    unsafe { _mm_prefetch::<_MM_HINT_T0>(base.wrapping_add(off).cast()) };
                    off += step;
                }
            } else if local % (step / pkt_bytes) == 0 {
                unsafe { _mm_prefetch::<_MM_HINT_T0>(self.pf_low.wrapping_add(local * pkt_bytes).cast()) };
            }
        }
        if panel.high > 0 && !self.pf_high.is_null() {
            let pkt_bytes = 32 * panel.high as usize;
            let stride = (128 / pkt_bytes).max(1);
            if local % stride == 0 {
                unsafe { _mm_prefetch::<_MM_HINT_T0>(self.pf_high.wrapping_add(local * pkt_bytes).cast()) };
            }
        }
    }

    fn values(self, _: usize) -> [i8; 32] {
        unreachable!("spans are read in place only with quantized dots")
    }
}

/// `out[a n + r] = (row first + r) · activation a` for the `n` rows from
/// `first` and the `m` activation rows of `x` (`m.div_ceil(R) * blocks`
/// tiles of `R` rows, `[row group][block]`): each output the single-row
/// quantized dot's, bit for bit.
///
/// # Safety
/// `first` addresses `n` rows of the format with `geometry` and `k` values.
#[inline(always)]
pub(super) unsafe fn tile<C: Codes, K: Coefficients, const STORAGE: usize, V: Vectors, const R: usize>(
    first: *const u8,
    geometry: &RowGeometry,
    n: usize,
    x: &[Q8Tile<R>],
    m: usize,
    k: usize,
    out: &mut [f32],
) {
    let (blocks, strips) = (crate::quant::blocks(k), m.div_ceil(R));
    assert!(x.len() == strips * blocks && out.len() == m * n, "{m} x {n} products of {blocks} blocks");
    #[cfg(target_arch = "aarch64")]
    if const { C::IS_TRELLIS && !K::BIASED && K::UNIT == PACKET } && V::QUANTIZED_DOTS >= 1 {
        unsafe { C::aarch64_trellis_tile_q8::<STORAGE, V, R>(first, geometry, n, x, m, k, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if const { C::IS_TRELLIS && !K::BIASED && K::UNIT == PACKET } && V::AVX512_VNNI {
        unsafe { C::x86_trellis_tile_q8_avx512::<STORAGE, V, R>(first, geometry, n, x, m, k, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if const { C::PANEL.is_some() && V::QUANTIZED_DOTS >= 1 } && m == 1 {
        if unsafe { tile_single_panel::<C, K, STORAGE, V, R>(first, geometry, n, x, k, out) } {
            return;
        }
    }
    out.fill(0.0);
    let mut side = Side {
        widen: [[1; 8]; UNITS],
        minimums: [[0; 8]; UNITS],
        factors: [[0.0; 8]; 2],
        scales: [[0.0; 8]; UNITS],
        biases: [[0.0; 8]; UNITS],
        #[cfg(target_arch = "x86_64")]
        pairs: [[[0; 8]; Q8_BLOCK / PACKET]; 2],
    };
    // The group pairs' codes fit 16 bits.
    const { assert!(least::<C, K, V>().unsigned_abs() as i32 * K::MAGNITUDE <= i16::MAX as i32, "group pairs fit 16 bits") };
    let least = const { least::<C, K, V>() };
    for group in (0..n).step_by(8) {
        let live = (n - group).min(8);
        let mut rows = geometry.rows::<8>(first.wrapping_add(group * geometry.stride));
        let tiled = C::PANEL.is_some() && Row::panel_tile(&rows, live);
        // Rows past the operand read the group's first again; their sums
        // are never stored.
        for r in live..8 {
            rows[r] = rows[0];
        }
        // Strip `s` against `source`, as wide as its rows.
        macro_rules! strip {
            ($source:expr, $s:expr, $b:expr, $packets:expr) => {{
                let (x, width) = (&x[$s * blocks + $b], (m - R * $s).min(R));
                let out = &mut out[R * $s * n + group..];
                // A strip is at most `R` rows wide: the widths above `R`
                // are never compiled.
                macro_rules! wide {
                    ($w:literal) => {
                        if const { $w <= R } {
                            unsafe { strip::<C, K, V, _, $w, R>($source, &side, x, $packets, width, live, n, out) }
                        } else {
                            unreachable!("a strip is at most {R} rows wide")
                        }
                    };
                }
                match width {
                    1 => wide!(1),
                    2 => wide!(2),
                    3 | 4 => wide!(4),
                    _ => wide!(8),
                }
            }};
        }
        if tiled && V::QUANTIZED_DOTS >= 1 && strips == 1 {
            #[cfg(target_arch = "x86_64")]
            let next_group_row0 = (m == 1 && group + 8 < n)
                .then(|| geometry.row(first.wrapping_add((group + 8) * geometry.stride)));
            for b in 0..blocks {
                #[cfg(target_arch = "x86_64")]
                let (mut pf_low, mut pf_high) = (std::ptr::null(), std::ptr::null());
                #[cfg(target_arch = "x86_64")]
                {
                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                    if m == 1 {
                        (pf_low, pf_high) =
                            prefetch_lookahead_2::<STORAGE>(&rows[0], next_group_row0.as_ref(), b, blocks);
                    } else if b + 1 < blocks {
                        let next = At::group(&rows[0], (b + 1) * (Q8_BLOCK / STORAGE));
                        next.prefetch_codes();
                        let scales = next.plane(RowPlaneRole::Scales);
                        if !scales.is_null() {
                            unsafe { _mm_prefetch::<_MM_HINT_T0>(scales.cast()) };
                        }
                    } else if group + 8 < n {
                        let next_rows = geometry.rows::<8>(first.wrapping_add((group + 8) * geometry.stride));
                        At::group(&next_rows[0], 0).prefetch_codes();
                    }
                }
                let packets = block_packets(b, k).len();
                unsafe { K::tile_side::<STORAGE, V>(&rows, b, packets, true, &mut side) };
                #[cfg(target_arch = "x86_64")]
                if K::INTEGER_UNITS {
                    if least != 0 {
                        unsafe { group_pairs(&side.widen, K::UNIT, least, packets, &mut side.pairs[0]) };
                    }
                    if K::BIASED {
                        unsafe { group_pairs(&side.minimums, K::UNIT, 1, packets, &mut side.pairs[1]) };
                    }
                }
                let at = At::group(&rows[0], b * (Q8_BLOCK / STORAGE));
                let spans = Spans::<C, K, V> {
                    low: at.plane(RowPlaneRole::Codes),
                    high: at.plane(RowPlaneRole::High),
                    #[cfg(target_arch = "x86_64")]
                    pf_low,
                    #[cfg(target_arch = "x86_64")]
                    pf_high,
                    codes: PhantomData,
                };
                strip!(spans, 0, b, packets);
            }
            continue;
        }
        let mut panel = Panel([[0; 32]; STEPS]);
        for b in 0..blocks {
            #[cfg(target_arch = "x86_64")]
            {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                if b + 1 < blocks {
                    let next_g = (b + 1) * (Q8_BLOCK / STORAGE);
                    if tiled {
                        let next = At::group(&rows[0], next_g);
                        next.prefetch_codes();
                        let scales = next.plane(RowPlaneRole::Scales);
                        if !scales.is_null() {
                            unsafe { _mm_prefetch::<_MM_HINT_T0>(scales.cast()) };
                        }
                    } else {
                        for row in &rows[..live] {
                            let next = At::group(row, next_g);
                            next.prefetch_codes();
                            let scales = next.plane(RowPlaneRole::Scales);
                            if !scales.is_null() {
                                unsafe { _mm_prefetch::<_MM_HINT_T0>(scales.cast()) };
                            }
                        }
                    }
                } else if group + 8 < n {
                    let next_live = (n - (group + 8)).min(8);
                    let next_rows = geometry.rows::<8>(first.wrapping_add((group + 8) * geometry.stride));
                    if tiled {
                        At::group(&next_rows[0], 0).prefetch_codes();
                    } else {
                        for row in &next_rows[..next_live] {
                            At::group(row, 0).prefetch_codes();
                        }
                    }
                }
            }
            let packets = block_packets(b, k).len();
            unsafe { K::tile_side::<STORAGE, V>(&rows, b, packets, tiled, &mut side) };
            #[cfg(target_arch = "x86_64")]
            if K::INTEGER_UNITS && V::QUANTIZED_DOTS >= 1 {
                if least != 0 {
                    unsafe { group_pairs(&side.widen, K::UNIT, least, packets, &mut side.pairs[0]) };
                }
                if K::BIASED {
                    unsafe { group_pairs(&side.minimums, K::UNIT, 1, packets, &mut side.pairs[1]) };
                }
            }
            if tiled && V::QUANTIZED_DOTS >= 1 {
                let at = At::group(&rows[0], b * (Q8_BLOCK / STORAGE));
                let spans = Spans::<C, K, V> {
                    low: at.plane(RowPlaneRole::Codes),
                    high: at.plane(RowPlaneRole::High),
                    #[cfg(target_arch = "x86_64")]
                    pf_low: std::ptr::null(),
                    #[cfg(target_arch = "x86_64")]
                    pf_high: std::ptr::null(),
                    codes: PhantomData,
                };
                unsafe { fill::<V, _>(spans, packets * 8, &mut panel) };
            } else {
                unsafe { convert::<C, STORAGE, V>(&rows, b, packets, tiled, least, &mut panel) };
            }
            if const { C::TRELLIS_RESIDUAL_BITS > 0 } {
                let mut rel = [0.0f32; 8];
                for r in 0..8 {
                    let s_ptr = At::group(&rows[r], b * (Q8_BLOCK / STORAGE))
                        .field(RowPlaneRole::Supers, 1, 8)
                        .0;
                    rel[r] = unsafe { scales::Ue4m3::read(s_ptr) * C::TRELLIS_REL_SCALE_FACTOR };
                }
                let mut res_panel = Panel([[0; 32]; STEPS]);
                unsafe { convert_trellis_residual::<C, STORAGE>(&rows, b, packets, least, &mut res_panel) };
                for s in 0..strips {
                    let (x, width) = (&x[s * blocks + b], (m - R * s).min(R));
                    let out = &mut out[R * s * n + group..];
                    macro_rules! wide_res {
                        ($w:literal) => {
                            if const { $w <= R } {
                                unsafe {
                                    strip_trellis_residual::<C, K, V, $w, R>(
                                        Decoded(&panel),
                                        Decoded(&res_panel),
                                        &side,
                                        &rel,
                                        x,
                                        packets,
                                        width,
                                        live,
                                        n,
                                        out,
                                    )
                                }
                            } else {
                                unreachable!("a strip is at most {R} rows wide")
                            }
                        };
                    }
                    match width {
                        1 => wide_res!(1),
                        2 => wide_res!(2),
                        3 | 4 => wide_res!(4),
                        _ => wide_res!(8),
                    }
                }
            } else {
                for s in 0..strips {
                    strip!(Decoded(&panel), s, b, packets);
                }
            }
        }
    }
}

/// Look 2 blocks ahead (crossing smoothly into `next_group_row0` at the end
/// of a tile), prefetching `Scales` and `Supers` once per block and returning
/// `(pf_low, pf_high)` for smooth per-packet `Codes`/`High` prefetching.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_lookahead_2<const STORAGE: usize>(
    row0: &Row,
    next_group_row0: Option<&Row>,
    b: usize,
    blocks: usize,
) -> (*const u8, *const u8) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    let pf_at = if b + 2 < blocks {
        Some(At::group(row0, (b + 2) * (Q8_BLOCK / STORAGE)))
    } else {
        next_group_row0.and_then(|nr| {
            let nb = b + 2 - blocks;
            (nb < blocks).then(|| At::group(nr, nb * (Q8_BLOCK / STORAGE)))
        })
    };
    let Some(pf) = pf_at else {
        return (std::ptr::null(), std::ptr::null());
    };
    let scales = pf.plane(RowPlaneRole::Scales);
    if !scales.is_null() {
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>(scales.cast());
            _mm_prefetch::<_MM_HINT_T0>(scales.wrapping_add(64).cast());
        }
    }
    let supers = pf.plane(RowPlaneRole::Supers);
    if !supers.is_null() {
        unsafe { _mm_prefetch::<_MM_HINT_T0>(supers.cast()) };
    }
    (pf.plane(RowPlaneRole::Codes), pf.plane(RowPlaneRole::High))
}

/// Dedicated single-row (`m == 1`, any `Q8Tile<R>` strip width `R >= 1`)
/// streaming path for `rows8` panels on x86 with quantized dots. Keeps the
/// 8-row float accumulator in a YMM register across all K blocks and writes
/// `out` once per 8-row tile.
///
/// Returns `false` (leaving `out` untouched) if `geometry.matrix_rows` is not
/// a multiple of 8 or `first` is not aligned to a `rows8` panel tile boundary.
///
/// # Safety
/// As [`tile`], with `m == 1`, `C::PANEL.is_some()`, `V::QUANTIZED_DOTS >= 1`,
/// `x.len() == blocks(k)` (row 0 of each `Q8Tile<R>` populated), and `out.len() == n`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn tile_single_panel<C: Codes, K: Coefficients, const STORAGE: usize, V: Vectors, const R: usize>(
    first: *const u8,
    geometry: &RowGeometry,
    n: usize,
    x: &[Q8Tile<R>],
    k: usize,
    out: &mut [f32],
) -> bool {
    use std::arch::x86_64::*;
    if n == 0 {
        return true;
    }
    if geometry.matrix_rows % 8 != 0 {
        return false;
    }
    let first_rows = geometry.rows::<8>(first);
    if !Row::panel_tile(&first_rows, n.min(8)) {
        return false;
    }
    let blocks = crate::quant::blocks(k);
    let shift = const { least::<C, K, V>() };
    let skip_min_pairs = const {
        K::INTEGER_UNITS
            && K::UNIT == PACKET
            && least::<C, K, V>() == 0
            && x86::block_form::<C, K, V>().uses_dots32()
    };
    let mut side = Side {
        widen: [[1; 8]; UNITS],
        minimums: [[0; 8]; UNITS],
        factors: [[0.0; 8]; 2],
        scales: [[0.0; 8]; UNITS],
        biases: [[0.0; 8]; UNITS],
        pairs: [[[0; 8]; Q8_BLOCK / PACKET]; 2],
    };
    for group in (0..n).step_by(8) {
        let live = (n - group).min(8);
        let mut rows = geometry.rows::<8>(first.wrapping_add(group * geometry.stride));
        debug_assert!(Row::panel_tile(&rows, live));
        for r in live..8 {
            rows[r] = rows[0];
        }
        let next_group_row0 = (group + 8 < n)
            .then(|| geometry.row(first.wrapping_add((group + 8) * geometry.stride)));
        let mut acc = unsafe { _mm256_setzero_ps() };
        for b in 0..blocks {
            let (pf_low, pf_high) =
                prefetch_lookahead_2::<STORAGE>(&rows[0], next_group_row0.as_ref(), b, blocks);
            let packets = block_packets(b, k).len();
            unsafe { K::tile_side::<STORAGE, V>(&rows, b, packets, true, &mut side) };
            if K::INTEGER_UNITS {
                if shift != 0 {
                    unsafe { group_pairs(&side.widen, K::UNIT, shift, packets, &mut side.pairs[0]) };
                }
                if K::BIASED && !skip_min_pairs {
                    unsafe { group_pairs(&side.minimums, K::UNIT, 1, packets, &mut side.pairs[1]) };
                }
            }
            let at = At::group(&rows[0], b * (Q8_BLOCK / STORAGE));
            let spans = Spans::<C, K, V> {
                low: at.plane(RowPlaneRole::Codes),
                high: at.plane(RowPlaneRole::High),
                pf_low,
                pf_high,
                codes: PhantomData,
            };
            let units = unsafe { integers::<C, K, V, _, 1, R>(spans, &side, &x[b], packets) };
            let [values] = K::tile_combine::<V, 1, R>(&side, &units, &x[b]);
            unsafe { acc = _mm256_add_ps(acc, _mm256_loadu_ps(values.as_ptr())) };
        }
        if live == 8 {
            unsafe { _mm256_storeu_ps(out[group..].as_mut_ptr(), acc) };
        } else {
            let mut tmp = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), acc) };
            out[group..group + live].copy_from_slice(&tmp[..live]);
        }
    }
    true
}

/// One strip of `width` (at most `W`) activation rows against the source's
/// steps of the first `packets` packets, each product of the block added to
/// `out[a n + r]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn strip<C: Codes, K: Coefficients, V: Vectors, S: Source, const W: usize, const R: usize>(
    source: S,
    side: &Side,
    x: &Q8Tile<R>,
    packets: usize,
    width: usize,
    live: usize,
    n: usize,
    out: &mut [f32],
) {
    let units = unsafe { integers::<C, K, V, S, W, R>(source, side, x, packets) };
    let values = K::tile_combine::<V, W, R>(side, &units, x);
    for (a, values) in values.iter().enumerate().take(width) {
        for (sum, value) in out[a * n..a * n + live].iter_mut().zip(values) {
            *sum += value;
        }
    }
}

/// One strip of `width` (at most `W`) activation rows against both the base
/// trellis codes and residual trellis codes of a block, fusing `hi` and `lo`
/// per packet in the exact `Direct::reference` FMA order.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn strip_trellis_residual<C: Codes, K: Coefficients, V: Vectors, const W: usize, const R: usize>(
    hi_source: Decoded<'_>,
    lo_source: Decoded<'_>,
    side: &Side,
    rel: &[f32; 8],
    x: &Q8Tile<R>,
    packets: usize,
    width: usize,
    live: usize,
    n: usize,
    out: &mut [f32],
) {
    let hi = unsafe { integers_into::<C, K, V, _, RawUnitDots<W>, W, R>(hi_source, side, x, packets) };
    let lo = unsafe { integers_into::<C, K, V, _, RawUnitDots<W>, W, R>(lo_source, side, x, packets) };
    let units_per_packet = PACKET / K::UNIT;
    for a in 0..width {
        for r in 0..live {
            let mut sum = 0.0f32;
            for local in 0..packets {
                let d = x.d[a][local];
                for h in 0..units_per_packet {
                    let u = local * units_per_packet + h;
                    let scale = side.scales[u][r];
                    let term = (scale * rel[r]).mul_add(lo.dots[a][u][r] as f32, scale * hi.dots[a][u][r] as f32);
                    sum = d.mul_add(term, sum);
                }
            }
            out[a * n + r] += sum;
        }
    }
}

/// The integer core: the coefficient component's exact integers
/// (`Coefficients::Units`) of the first `packets` packets of the source
/// against the strip.
#[inline(always)]
unsafe fn integers<C: Codes, K: Coefficients, V: Vectors, S: Source, const W: usize, const R: usize>(
    source: S,
    side: &Side,
    x: &Q8Tile<R>,
    packets: usize,
) -> K::Units<W> {
    unsafe { integers_into::<C, K, V, S, K::Units<W>, W, R>(source, side, x, packets) }
}

#[inline(always)]
unsafe fn integers_into<C: Codes, K: Coefficients, V: Vectors, S: Source, U: Integers<W>, const W: usize, const R: usize>(
    source: S,
    side: &Side,
    x: &Q8Tile<R>,
    packets: usize,
) -> U {
    #[cfg(target_arch = "x86_64")]
    if V::QUANTIZED_DOTS >= 1 {
        return unsafe { U::x86::<C, K, V, S, R>(source, side, x, packets) };
    }
    let mut out = U::ZERO;
    let (count, steps) = (packets * PACKET / K::UNIT, K::UNIT / 4);
    #[cfg(target_arch = "aarch64")]
    if V::QUANTIZED_DOTS >= 1 {
        if V::I8MM && W >= 2 {
            unsafe { core_mmla::<K, S, U, W, R>(source, side, x, count, steps, &mut out) };
        } else {
            unsafe { core_neon::<K, S, U, W, R>(source, side, x, count, steps, &mut out) };
        }
        return out;
    }
    for u in 0..count {
        for a in 0..W {
            let mut sums = [0i32; 8];
            for (r, sum) in sums.iter_mut().enumerate() {
                let mut dot = 0i32;
                for step in u * steps..(u + 1) * steps {
                    let values = source.values(step);
                    for i in 0..4 {
                        dot += i32::from(values[4 * r + i]) * i32::from(x.codes[step / 2][a][4 * (step % 2) + i]);
                    }
                }
                *sum = dot * side.widen[u][r];
            }
            out.add::<K, R>(u, a, sums, side, x);
        }
    }
    out
}

/// The NEON core: per four rows and step a weight vector against each
/// activation row's four codes by element `sdot` (a lane of the strip's
/// `ld2` vectors; of one row's sixteen codes alone), each unit's sums
/// widened by each row's integer.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn core_neon<K: Coefficients, S: Source, U: Integers<W>, const W: usize, const R: usize>(
    source: S,
    side: &Side,
    x: &Q8Tile<R>,
    count: usize,
    steps: usize,
    out: &mut U,
) {
    use std::arch::aarch64::*;
    unsafe {
        for u in 0..count {
            for quad in 0..2 {
                let mut sums = [vdupq_n_s32(0); W];
                if R == 1 {
                    // One row: steps `4 q .. 4 q + 4`'s codes a vector,
                    // each of the four steps into sums of its own, so a
                    // unit's dots are four dependency chains, not one.
                    // Lanes are written out, never looped over: a loop
                    // keeps its sums in memory and branches to each
                    // `sdot`'s lane, an immediate.
                    let mut lanes = [vdupq_n_s32(0); 4];
                    for four in (u * steps / 4)..((u + 1) * steps / 4) {
                        let codes = vld1q_s8(x.codes[2 * four].as_ptr().cast());
                        macro_rules! lanes {
                            ($($lane:literal)*) => {$(
                                lanes[$lane] = packed_neon::sdot_lane::<$lane>(lanes[$lane], source.neon(4 * four + $lane, quad), codes);
                            )*};
                        }
                        lanes!(0 1 2 3);
                    }
                    sums[0] = vaddq_s32(vaddq_s32(lanes[0], lanes[1]), vaddq_s32(lanes[2], lanes[3]));
                } else {
                    for pair in (u * steps / 2)..((u + 1) * steps / 2) {
                        // Rows 0..4 and 4..8 of the strip: four codes a
                        // lane, columns 8 pair .. + 4 then + 4 .. + 8.
                        let codes = x.codes[pair].as_ptr().cast::<i32>();
                        let low = vld2q_s32(codes);
                        let high = if W > 4 { vld2q_s32(codes.add(8)) } else { low };
                        for half in 0..2 {
                            let weights = source.neon(2 * pair + half, quad);
                            let codes = if half == 0 { [low.0, high.0] } else { [low.1, high.1] };
                            macro_rules! rows {
                                ($($a:literal)*) => {$(
                                    if $a < W {
                                        sums[$a] = packed_neon::sdot_lane::<{ $a % 4 }>(sums[$a], weights, vreinterpretq_s8_s32(codes[$a / 4]));
                                    }
                                )*};
                            }
                            rows!(0 1 2 3 4 5 6 7);
                        }
                    }
                }
                if K::INTEGER_UNITS {
                    let widen = vld1q_s32(side.widen[u][4 * quad..].as_ptr());
                    for (a, sums) in sums.into_iter().enumerate() {
                        out.add_neon_quad::<K, R>(u, a, quad, vmulq_s32(sums, widen), side, x);
                    }
                } else {
                    for (a, sums) in sums.into_iter().enumerate() {
                        out.add_neon_quad::<K, R>(u, a, quad, sums, side, x);
                    }
                }
            }
        }
    }
}

/// The i8mm core: per pair of steps (eight columns) each pair of weight
/// rows as an `smmla` operand (`[row][8 codes]`, two steps' words zipped)
/// against each pair of the strip's activation rows, whose eight codes lie
/// together in the tile (`Q8Tile::codes`): every instruction 32 products,
/// twice the by-element `sdot`'s. Each unit's 2 x 2 sums are widened by
/// their rows' integers and unzipped into rows, the same integers as
/// [`core_neon`]'s.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn core_mmla<K: Coefficients, S: Source, U: Integers<W>, const W: usize, const R: usize>(
    source: S,
    side: &Side,
    x: &Q8Tile<R>,
    count: usize,
    steps: usize,
    out: &mut U,
) {
    use std::arch::aarch64::*;
    // Instantiated for every strip width, called for the even ones.
    debug_assert!(W.is_multiple_of(2) && W <= R && steps.is_multiple_of(2), "whole activation row pairs and pairs of steps");
    unsafe {
        for u in 0..count {
            // `sums[q][p]`: weight rows `2 p, 2 p + 1` against activation
            // rows `2 q, 2 q + 1`, lane `2 i + j` row `2 p + i` against
            // activation row `2 q + j`.
            let mut sums = [[vdupq_n_s32(0); 4]; W];
            for pair in (u * steps / 2)..((u + 1) * steps / 2) {
                let mut rows = [vdupq_n_s8(0); 4];
                for quad in 0..2 {
                    let (first, second) = (
                        vreinterpretq_s32_s8(source.neon(2 * pair, quad)),
                        vreinterpretq_s32_s8(source.neon(2 * pair + 1, quad)),
                    );
                    rows[2 * quad] = vreinterpretq_s8_s32(vzip1q_s32(first, second));
                    rows[2 * quad + 1] = vreinterpretq_s8_s32(vzip2q_s32(first, second));
                }
                for (q, sums) in sums.iter_mut().enumerate().take(W / 2) {
                    let codes = vld1q_s8(x.codes[pair][2 * q].as_ptr());
                    for (sums, rows) in sums.iter_mut().zip(rows) {
                        *sums = packed_neon::smmla(*sums, rows, codes);
                    }
                }
            }
            for half in 0..2 {
                if K::INTEGER_UNITS {
                    let widen = vld1q_s32(side.widen[u][4 * half..].as_ptr());
                    let (w0, w1) = (vzip1q_s32(widen, widen), vzip2q_s32(widen, widen));
                    for (q, sums) in sums.iter().enumerate().take(W / 2) {
                        let (first, second) = (vmulq_s32(sums[2 * half], w0), vmulq_s32(sums[2 * half + 1], w1));
                        out.add_neon_quad::<K, R>(u, 2 * q, half, vuzp1q_s32(first, second), side, x);
                        out.add_neon_quad::<K, R>(u, 2 * q + 1, half, vuzp2q_s32(first, second), side, x);
                    }
                } else {
                    for (q, sums) in sums.iter().enumerate().take(W / 2) {
                        let (first, second) = (sums[2 * half], sums[2 * half + 1]);
                        out.add_neon_quad::<K, R>(u, 2 * q, half, vuzp1q_s32(first, second), side, x);
                        out.add_neon_quad::<K, R>(u, 2 * q + 1, half, vuzp2q_s32(first, second), side, x);
                    }
                }
            }
        }
    }
}

/// The first `steps` steps of `source` decoded into `panel`, once for
/// every strip.
#[inline(always)]
unsafe fn fill<V: Vectors, S: Source>(source: S, steps: usize, panel: &mut Panel) {
    for step in 0..steps {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm256_store_si256(panel.0[step].as_mut_ptr().cast(), source.x86(step));
        }
        #[cfg(target_arch = "aarch64")]
        for quad in 0..2 {
            unsafe { std::arch::aarch64::vst1q_s8(panel.0[step][16 * quad..].as_mut_ptr(), source.neon(step, quad)) };
        }
    }
}

/// Packets `0..packets` of block `b` of the eight `rows` into `panel`:
/// each row's packet as the core takes it (x86: the values less `least`,
/// [`least`]; else the values), transposed so a step's codes of the eight
/// rows lie together; or, `tiled` (a rows8 tile's lanes, without quantized
/// dots), its panel spans' values.
#[inline(always)]
unsafe fn convert<C: Codes, const STORAGE: usize, V: Vectors>(rows: &[Row; 8], b: usize, packets: usize, tiled: bool, least: i32, panel: &mut Panel) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = least;
    let mut blocks = [Block::of::<STORAGE>(&rows[0], b); 8];
    for (block, row) in blocks.iter_mut().zip(rows).skip(1) {
        *block = Block::of::<STORAGE>(row, b);
    }
    #[cfg(target_arch = "x86_64")]
    if V::QUANTIZED_DOTS >= 1 {
        use std::arch::x86_64::*;
        unsafe {
            for local in packets_of(packets) {
                let mut codes = [_mm256_setzero_si256(); 8];
                for r in 0..8 {
                    let at = blocks[r].at::<STORAGE>(local);
                    codes[r] = if least != 0 { C::x86_shifted(at) } else { C::x86(at) };
                }
                // The 8 x 8 transpose of four-code words: step j of the
                // packet holds word j of each row.
                // (Loops, not closures: a closure would not take the
                // caller's features, and its intrinsics would not inline.)
                let mut t = [_mm256_setzero_si256(); 8];
                for p in 0..4 {
                    t[2 * p] = _mm256_unpacklo_epi32(codes[2 * p], codes[2 * p + 1]);
                    t[2 * p + 1] = _mm256_unpackhi_epi32(codes[2 * p], codes[2 * p + 1]);
                }
                // Words j and j + 4 of rows 0..4 in `q[j]`, of rows 4..8 in
                // `q[4 + j]`.
                let mut q = [_mm256_setzero_si256(); 8];
                for half in 0..2 {
                    let (a, b) = (4 * half, 4 * half + 2);
                    q[4 * half] = _mm256_unpacklo_epi64(t[a], t[b]);
                    q[4 * half + 1] = _mm256_unpackhi_epi64(t[a], t[b]);
                    q[4 * half + 2] = _mm256_unpacklo_epi64(t[a + 1], t[b + 1]);
                    q[4 * half + 3] = _mm256_unpackhi_epi64(t[a + 1], t[b + 1]);
                }
                for j in 0..4 {
                    let steps = &mut panel.0[8 * local..];
                    _mm256_store_si256(steps[j].as_mut_ptr().cast(), _mm256_permute2x128_si256::<0x20>(q[j], q[4 + j]));
                    _mm256_store_si256(steps[4 + j].as_mut_ptr().cast(), _mm256_permute2x128_si256::<0x31>(q[j], q[4 + j]));
                }
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if V::QUANTIZED_DOTS >= 1 {
        use std::arch::aarch64::*;
        unsafe {
            for local in packets_of(packets) {
                let mut codes = [[vdupq_n_s8(0); 2]; 8];
                for r in 0..8 {
                    codes[r] = C::neon(blocks[r].at::<STORAGE>(local));
                }
                for half in 0..2 {
                    for quad in 0..2 {
                        let four = [0, 1, 2, 3].map(|r| codes[4 * quad + r][half]);
                        for (c, chunk) in packed_neon::chunks4(four).into_iter().enumerate() {
                            vst1q_s8(panel.0[8 * local + 4 * half + c][16 * quad..].as_mut_ptr(), chunk);
                        }
                    }
                }
            }
        }
        return;
    }
    if tiled {
        // The spans' units are the panel's steps, each raw code's value.
        let codes = C::PANEL.expect("codes of rows8 panels");
        let block = blocks[0].at::<STORAGE>(0);
        let (low, high) = (block.plane(RowPlaneRole::Codes), block.plane(RowPlaneRole::High));
        let raw = |units: *const u8, bits: u32, step: usize, byte: usize| unsafe {
            let slots = 8 / bits as usize;
            (*units.add(32 * (step / slots) + byte) >> (step % slots * bits as usize)) & ((1u16 << bits) - 1) as u8
        };
        for step in 0..8 * packets {
            for byte in 0..32 {
                let mut code = raw(low, codes.low, step, byte);
                if codes.high > 0 {
                    code |= raw(high, codes.high, step, byte) << codes.low;
                }
                panel.0[step][byte] = codes.values.value(code);
            }
        }
        return;
    }
    for local in packets_of(packets) {
        for (r, block) in blocks.iter().enumerate() {
            let values = unsafe { C::values(block.at::<STORAGE>(local)) };
            for (j, word) in values.chunks_exact(4).enumerate() {
                panel.0[8 * local + j][4 * r..4 * r + 4].copy_from_slice(word);
            }
        }
    }
}

/// Decodes the zero-LUT Chunk 1 trellis residual (`q_lo`) of eight rows into
/// `panel` in the exact step layout the tiled integer core expects.
#[inline(always)]
unsafe fn convert_trellis_residual<C: Codes, const STORAGE: usize>(
    rows: &[Row; 8],
    b: usize,
    packets: usize,
    least: i32,
    panel: &mut Panel,
) {
    let mut blocks = [Block::of::<STORAGE>(&rows[0], b); 8];
    for (block, row) in blocks.iter_mut().zip(rows).skip(1) {
        *block = Block::of::<STORAGE>(row, b);
    }
    for local in packets_of(packets) {
        for (r, block) in blocks.iter().enumerate() {
            let values = unsafe { C::trellis_residual_values(block.at::<STORAGE>(local)) };
            for (j, word) in values.chunks_exact(4).enumerate() {
                let dst = &mut panel.0[8 * local + j][4 * r..4 * r + 4];
                if least != 0 {
                    for (d, &v) in dst.iter_mut().zip(word) {
                        *d = (i32::from(v) - least) as u8 as i8;
                    }
                } else {
                    dst.copy_from_slice(word);
                }
            }
        }
    }
}
