//! Layer 4: Structured Codegen (`seismic-codegen`).
//!
//! Bottom-up floor-ISA [`SimtBuilder`] trait designed directly from the exact
//! silicon floor instructions of CUDA SM86/SM120, Apple Metal 3/4, Vulkan
//! RDNA3/4 + NVIDIA, and CPU NEON/SME2/AVX-512.
//!
//! Core type-level invariants:
//! - Global addressing uses `(base: U64, offset: U32)` so 64-bit bases stay
//!   hoisted in Uniform Registers (`UR`) with 32-bit inner-loop offsets.
//! - Shared memory uses `U32` addresses (`SharedAddr = Self::U32`), never `U64`.
//! - 128-bit integer vector loads (`ld_global_v4_u32`) with streaming cache hints
//!   are first-class for peak decode bandwidth.
//! - Packed `F16x2` / `BF16x2` FMA, `lop3_u32`, `prmt_u32`, and `cvt_e2m1x2_f16x2`
//!   are first-class for SM120 NVFP4 decode and SWAR dequantization.
//! - `MmaAcc` is an opaque associated type so PTX warp fragments, Metal
//!   `simdgroup_matrix` / NAX, Vulkan `CoopMat`, and CPU `SME2`/`AMX` all fit
//!   without hardcoding `[F32; 4]`.

use std::fmt::Debug;

use seismic_operand::{MmaElem, MmaSpec};

pub mod cpu;
pub mod lower;
pub mod msl;
pub mod ptx;
pub mod spirv;
pub mod verify;

pub use ptx::{PtxModule, PtxParam, PtxSignature};
pub use seismic_operand::address::{Window16B, Window16BProof};
pub use verify::{EmissionVerifier, PdlPhase, RegClass, ScopeId, ScopeTree, Uniformity, ValueKey, VerifyError};

/// Uniform production direct-launch ABI shared across PTX, MSL, and SPIR-V
/// emitters and all `seismic-exec` / `seismic-runtime` launch paths.
///
/// - **CUDA PTX:** `.param .u64 buf_0..buf_{N-1}`, `.param .align 8 .b8 seismic_words[W.max(1) * 8]`,
///   `.param .u64 seismic_scalar_results`, optional `tma_desc_{ord}[128]`.
/// - **Apple Metal MSL:** `buf_0..buf_{N-1}` at `[[buffer(0..N)]]`, optional
///   `constant const ulong* seismic_words [[buffer(N)]]` when `word_count > 0`.
/// - **Vulkan SPIR-V:** fixed 16-byte push constant `{ uint64_t arguments_addr; uint64_t tables_addr; }`
///   pointing to a 16-byte-aligned BDA argument block `[buf[0..N], scalar_results, seismic_words[0..W]]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct DirectLaunchAbi {
    /// Number of bound 64-bit device buffer pointers (`buf_0..buf_{buffer_count-1}`).
    pub buffer_count: usize,
    /// Number of packed 64-bit scalar argument words (`seismic_words[0..word_count]`).
    pub word_count: usize,
}

impl DirectLaunchAbi {
    pub const fn new(buffer_count: usize, word_count: usize) -> Self {
        Self {
            buffer_count,
            word_count,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SimtCmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemScope {
    Subgroup,
    Workgroup,
    Device,
    System,
}

/// Execution scope of a [`SimtBuilder::barrier_explicit`] synchronization point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecScope {
    /// All threads in the current workgroup / CTA / threadgroup.
    Workgroup,
    /// All active lanes in the current subgroup / warp / simdgroup.
    Subgroup,
}

/// Memory ordering of a [`SimtBuilder::barrier_explicit`] synchronization point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemOrder {
    /// Acquire-release ordering.
    AcqRel,
}

/// Memory domain(s) synchronized by a [`SimtBuilder::barrier_explicit`] point.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemDomain {
    /// Shared / threadgroup / workgroup memory only.
    Shared,
    /// Global / device / storage-buffer memory only.
    Device,
    /// Both shared/workgroup and global/device memory.
    SharedAndDevice,
}

/// Per-storage / per-buffer memory coherence class for global memory accesses.
///
/// Replaces the kernel-wide `enable_system_coherent_memory` hammer so backends
/// with non-coherent GPU caches (Apple Silicon MSL) keep `DeviceLocal` weight
/// and activation buffers L1/L2 cached while qualifying only `HostVisible` /
/// `Awaited` control & exchange buffers as `coherent(system)` / `volatile`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize,
    serde::Deserialize,
)]
pub enum StorageCoherence {
    /// Device-local cached memory (`device` on MSL, normal global on PTX/SPIR-V).
    #[default]
    DeviceLocal,
    /// Host-visible / system-coherent memory (`HostRead` / `HostWrite` / record ports):
    /// `coherent(system) device` on MSL; bypasses read-only `.nc` / `NonTemporal` hints.
    HostVisible,
    /// Host-awaited spin-wait exchange memory (`StorageAccess::Awaited`):
    /// `volatile coherent(system) device` on MSL for direct spin-polling.
    Awaited,
}

impl StorageCoherence {
    pub const fn from_storage_access(access: seismic_loop_ir::StorageAccess) -> Self {
        match access {
            seismic_loop_ir::StorageAccess::Awaited => Self::Awaited,
            seismic_loop_ir::StorageAccess::HostRead
            | seismic_loop_ir::StorageAccess::HostWrite => Self::HostVisible,
            seismic_loop_ir::StorageAccess::DeviceRead
            | seismic_loop_ir::StorageAccess::DeviceReadWrite
            | seismic_loop_ir::StorageAccess::Slab { .. } => Self::DeviceLocal,
        }
    }

    pub const fn is_system_coherent(self) -> bool {
        matches!(self, Self::HostVisible | Self::Awaited)
    }

    /// Monotonically merge two coherence requirements (`DeviceLocal < HostVisible < Awaited`).
    pub const fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Awaited, _) | (_, Self::Awaited) => Self::Awaited,
            (Self::HostVisible, _) | (_, Self::HostVisible) => Self::HostVisible,
            (Self::DeviceLocal, Self::DeviceLocal) => Self::DeviceLocal,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AtomicRmw {
    AddU32,
    ExchU32,
    CasU32,
    MaxU32,
    MinU32,
    MaxS32,
    MinS32,
}

/// Programmatic Dependent Launch (PDL) wave-gating policy (`sm_90+` / `sm_120`).
///
/// PDL overlap (`griddepcontrol.wait` / `griddepcontrol.launch_dependents`)
/// wins only on single-wave decode launches (`producer_waves == 1`); on
/// multi-wave kernels it regresses and must not be emitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PdlPolicy {
    pub enabled: bool,
    pub producer_waves: u32,
}

impl PdlPolicy {
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            producer_waves: 0,
        }
    }

    pub const fn for_waves(producer_waves: u32) -> Self {
        Self {
            enabled: true,
            producer_waves,
        }
    }

    /// Returns `true` iff PDL is enabled and `producer_waves == 1`.
    pub const fn should_emit(self) -> bool {
        self.enabled && self.producer_waves == 1
    }
}

/// Kernel prologue/launch metadata emitted directly to backend compiler directives
/// (`.minnctapersm`, `VK_EXT_subgroup_size_control`, PDL, SMEM cap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelMeta {
    pub block_threads: u32,
    pub min_ctas_per_sm: u32,
    /// Explicit required `.minnctapersm` floor that backend register-liveness
    /// capping must never silently lower (`0` = no explicit floor beyond `1`,
    /// i.e. `min_ctas_per_sm` is purely an opportunistic occupancy hint).
    pub required_min_ctas_per_sm: u32,
    pub required_subgroup_size: Option<u32>,
    pub max_smem_bytes: u32,
    pub pdl_policy: PdlPolicy,
}

/// Matrix operand role for an opaque hardware MMA fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MmaFragRole {
    /// Left operand (`A`, logical `[M, K]`).
    A,
    /// Right operand (`B`, logical `[K, N]`).
    B,
}

/// Explicit memory-space and layout provenance for a matrix tile operand
/// consumed by [`SimtBuilder::mma_step`].
///
/// Replaces raw `&[Self::U32]` register slices and backend-private
/// `ldmatrix_sources` smuggling tables by construction (EP2/EP3).
#[derive(Clone, Debug)]
pub enum MmaOperand<B: SimtBuilder + ?Sized> {
    /// Shared-memory (CTA / threadgroup / Workgroup / CPU L1 panel) 2D tile.
    ///
    /// `offset` is the subgroup/warp-uniform byte offset of tile element `(0, 0)`
    /// in the shared-memory arena. `row_stride_bytes` is the exact (possibly
    /// bank-conflict-padded) byte stride between adjacent rows in shared memory.
    SmemTile {
        offset: B::U32,
        row_stride_bytes: u32,
        transpose: bool,
        elem_dtype: MmaElem,
    },
    /// Direct global / device memory 2D tile (zero-TG-SRAM Metal 4.0 NAX
    /// `metal::tensor<device T, dextents<int32_t, 2>>`, Metal 3.2
    /// `simdgroup_load`, or Vulkan BDA `OpCooperativeMatrixLoadKHR` with
    /// optional `NonTemporal` streaming hint).
    DeviceTensorTile {
        base: B::U64,
        byte_offset: B::U64,
        rows: B::U32,
        cols: B::U32,
        row_stride_elems: B::U32,
        transpose: bool,
        elem_dtype: MmaElem,
        access_mode: seismic_schedule::AccessMode,
    },
    /// Backend-owned opaque register-resident fragment (role/layout-typed;
    /// no public raw register slice).
    OpaqueFragment(B::MmaFrag),
}

/// Typed block-scale vector mode for hardware block-scaled MMA (`sm_120+`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaleVecMode {
    /// NVFP4 `scale_vec::4X` with `ue4m3` scales (16 elements/scale, 4 scales/K=64).
    NvFp4Vec4xUe4m3,
    /// MXFP4 / MXFP8 `scale_vec::2X` with `ue8m0` scales (32 elements/scale).
    MxVec2xUe8m0,
}

/// Typed block-scale operand pair for [`SimtBuilder::mma_step`].
#[derive(Clone, Copy, Debug)]
pub struct MmaScaleOperand<B: SimtBuilder + ?Sized> {
    pub scale_a: B::U32,
    pub scale_b: B::U32,
    pub mode: ScaleVecMode,
    /// Scale byte selector `{tid_a, byte_id_a}` in PTX.
    pub a_selector: [u8; 2],
    /// Scale byte selector `{tid_b, byte_id_b}` in PTX.
    pub b_selector: [u8; 2],
}

impl<B: SimtBuilder + ?Sized> MmaScaleOperand<B> {
    /// Standard SM120 NVFP4 `scale_vec::4X` `ue4m3` scale pair with `{0, 0}` selectors.
    pub fn nvfp4(scale_a: B::U32, scale_b: B::U32) -> Self {
        Self {
            scale_a,
            scale_b,
            mode: ScaleVecMode::NvFp4Vec4xUe4m3,
            a_selector: [0, 0],
            b_selector: [0, 0],
        }
    }
}

/// Coordinate-aware per-fragment scale and optional bias operands for
/// [`SimtBuilder::mma_fold_s32_to_f32`].
///
/// An MMA accumulator tile spans multiple distinct `(row, col)` coordinates per
/// thread (e.g., PTX `m16n8k32` holds 4 registers covering 2 distinct A rows
/// `r0 = lane / 4`, `r1 = r0 + 8` and 2 distinct B cols `c0 = (lane % 4) * 2`,
/// `c1 = c0 + 1`). Encoding the coordinate geometry explicitly prevents
/// silently broadcasting a single scalar scale across distinct rows/columns.
#[derive(Clone, Debug)]
pub enum MmaFoldScales<B: SimtBuilder + ?Sized> {
    /// Uniform scalar scale (and optional scalar bias), valid only when every
    /// element in the tile shares the exact same `scale_a * scale_b` and `bias`.
    Uniform {
        scale_a: B::F32,
        scale_b: B::F32,
        bias: Option<B::F32>,
    },
    /// Per-lane 2×2 outer-product scales for register-fragment tiles where each
    /// lane owns 2 distinct A rows `(r0, r1)` and 2 distinct B cols `(c0, c1)`
    /// (PTX `m16n8k32`: reg 0 = `(r0, c0)`, reg 1 = `(r0, c1)`,
    /// reg 2 = `(r1, c0)`, reg 3 = `(r1, c1)`).
    Fragment2x2 {
        a_scales: [B::F32; 2],
        b_scales: [B::F32; 2],
        biases: Option<[B::F32; 4]>,
    },
    /// Tile-indexed per-row `scale_a[row]` and per-col `scale_b[col]` (plus
    /// optional per-element `bias[row * row_stride_elems + col]`) in global
    /// memory, indexed by each backend's native coordinate mapping.
    PerRowColGlobal {
        scale_a_base: B::U64,
        scale_a_byte_off: B::U32,
        scale_b_base: B::U64,
        scale_b_byte_off: B::U32,
        bias: Option<(B::U64, B::U32, B::U32)>,
    },
    /// Tile-indexed per-row `scale_a[row]` and per-col `scale_b[col]` (plus
    /// optional outer-product min-bias `sum_a[row] * bias_b[col]`) in shared /
    /// threadgroup memory, indexed by each backend's native coordinate mapping.
    PerRowColShared {
        scale_a_smem_off: B::U32,
        scale_b_smem_off: B::U32,
        /// Optional `(sum_a_smem_off, bias_b_smem_off)` in shared memory,
        /// adding `sum_a[row] * bias_b[col]` to each folded F32 element.
        min_bias: Option<(B::U32, B::U32)>,
    },
}

/// Bottom-up floor-ISA SIMT builder trait implemented by 4 thin backend adapters
/// (PTX, MSL, SPIR-V, CPU SIMD/matrix).
pub trait SimtBuilder {
    type U16: Copy + Clone + Debug;
    type U32: Copy + Clone + Debug;
    type S32: Copy + Clone + Debug;
    type U64: Copy + Clone + Debug;
    type F32: Copy + Clone + Debug;
    type F16x2: Copy + Clone + Debug;
    type BF16x2: Copy + Clone + Debug;
    type Pred: Copy + Clone + Debug;
    /// Opaque matrix accumulator (PTX fragment regs, Metal `simdgroup_matrix`/NAX,
    /// Vulkan `coopmat`, or CPU `SME2`/`AMX` tile).
    type MmaAcc: Clone + Debug;
    /// Opaque role-typed matrix operand fragment (PTX warp register fragment,
    /// CPU SIMD vector fragment; uninhabited/rejected on opaque-tile backends).
    type MmaFrag: Clone + Debug;

    // ---- Kernel Metadata & ABI ----

    fn set_kernel_meta(&self, meta: KernelMeta);
    /// Require exact IEEE-754 transcendentals (e.g. `exp2f` rather than polynomial
    /// approximation) when lowering under `AdmitContract::Exact`.
    fn set_exact_math(&self, _exact: bool) {}
    /// Declare the memory coherence class for a global buffer ordinal.
    ///
    /// Backends promote monotonically (`DeviceLocal < HostVisible < Awaited`)
    /// when multiple tensor views alias the same buffer ordinal.
    fn set_buffer_coherence(&self, _buf_ordinal: usize, _coherence: StorageCoherence) {}
    /// Mark a dynamically loaded 64-bit pointer (e.g. a record-port table entry
    /// pointing at host-written streamed memory) as system-coherent.
    fn mark_ptr_system_coherent(&self, _ptr: Self::U64) {}
    /// Returns `true` if `ptr` points into system-coherent (`HostVisible` or `Awaited`)
    /// storage that must be loaded through coherent operations rather than direct
    /// non-coherent hardware tensor descriptors.
    fn is_base_system_coherent(&self, _ptr: Self::U64) -> bool {
        false
    }
    /// Active CTA thread count from [`Self::set_kernel_meta`], if configured.
    fn block_threads(&self) -> Option<u32> {
        None
    }
    fn load_buf_base(&self, ordinal: usize) -> Self::U64;
    fn load_param_u32(&self, word_idx: usize) -> Self::U32;
    fn load_param_u64(&self, word_idx: usize) -> Self::U64;
    fn load_param_f32(&self, word_idx: usize) -> Self::F32;

    fn const_u32(&self, v: u32) -> Self::U32;
    fn const_s32(&self, v: i32) -> Self::S32;
    fn const_u64(&self, v: u64) -> Self::U64;
    fn const_f32(&self, v: f32) -> Self::F32;
    fn const_pred(&self, v: bool) -> Self::Pred;

    // ---- Mutable Loop-Carried Cells ----

    fn alloc_f32(&self, init: Self::F32) -> Self::F32;
    fn assign_f32(&self, dst: Self::F32, val: Self::F32);
    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2;
    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2);
    fn alloc_u32(&self, init: Self::U32) -> Self::U32;
    fn assign_u32(&self, dst: Self::U32, val: Self::U32);
    fn alloc_u64(&self, init: Self::U64) -> Self::U64;
    fn assign_u64(&self, dst: Self::U64, val: Self::U64);

    // ---- Scalar & Bitwise ALU ----

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    /// Non-trapping unsigned 32-bit integer division (returns `0` when `b == 0`).
    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    /// Non-trapping unsigned 32-bit integer remainder (returns `0` when `b == 0`).
    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32;
    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64;
    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64;
    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64;
    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64;
    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64;
    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64;
    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32;
    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32;
    /// Signed 32-bit arithmetic right shift with shift count masked mod 32 (`shift & 31`).
    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32;
    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn not_u32(&self, a: Self::U32) -> Self::U32;
    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32;
    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32;

    /// 3-input bitwise logic (`lop3.b32` on PTX; lowers to `(a & b) | c` etc. elsewhere).
    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32;
    /// Byte permute across two 32-bit words (`prmt.b32` on PTX; shift/mask elsewhere).
    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32;

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32;
    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32;
    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32;
    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32;
    fn exp2_f32(&self, a: Self::F32) -> Self::F32;
    /// Base-e exponential `exp(a)`. Preserves exact source `exp` rounding on
    /// backends that implement it directly; defaults to `exp2(a * log2(e))`.
    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        let log2_e = self.const_f32(std::f32::consts::LOG2_E);
        self.exp2_f32(self.mul_f32(a, log2_e))
    }
    fn log_f32(&self, a: Self::F32) -> Self::F32;
    fn cos_f32(&self, a: Self::F32) -> Self::F32;
    fn sin_f32(&self, a: Self::F32) -> Self::F32;
    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32;
    fn sqrt_f32(&self, a: Self::F32) -> Self::F32;
    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32;

    // ---- Packed Half-Precision, Conversions & Narrow Unpack ----

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64;
    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32;
    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32;
    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16;
    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32;
    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16;
    /// Convert two F32 scalars `(lo, hi)` into a packed `f16x2` `u32` (`lo` in bits 0..15, `hi` in bits 16..31).
    fn pack_f32x2_to_f16x2_u32(&self, _lo: Self::F32, _hi: Self::F32) -> Result<Self::U32, String> {
        Err("pack_f32x2_to_f16x2_u32 is unsupported on this backend".to_string())
    }
    /// Convert two F32 scalars `(lo, hi)` into a packed `bf16x2` `u32` (`lo` in bits 0..15, `hi` in bits 16..31).
    fn pack_f32x2_to_bf16x2_u32(&self, _lo: Self::F32, _hi: Self::F32) -> Result<Self::U32, String> {
        Err("pack_f32x2_to_bf16x2_u32 is unsupported on this backend".to_string())
    }
    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32;
    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32;
    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32;
    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32;
    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32;
    /// Add two signed 32-bit integer vectors (`vpaddd` on AVX-512, `add v.4s` on NEON).
    fn add_s32(&self, _a: Self::S32, _b: Self::S32) -> Option<Self::S32> {
        None
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2;
    fn bitcast_f16x2_to_u32(&self, _v: Self::F16x2) -> Option<Self::U32> {
        None
    }
    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2;
    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2;
    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2;
    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32;
    /// Unpack two packed IEEE-754 F16 lanes `(lo, hi)` from a `u32` directly into `[F32; 2]`.
    fn unpack_f16x2_to_f32(&self, v: Self::U32) -> [Self::F32; 2] {
        let mask_lo = self.const_u32(0x0000_FFFF);
        let mask_hi = self.const_u32(0xFFFF_0000);
        [
            self.f16x2_sum_to_f32(self.bitcast_u32_to_f16x2(self.and_u32(v, mask_lo))),
            self.f16x2_sum_to_f32(self.bitcast_u32_to_f16x2(self.and_u32(v, mask_hi))),
        ]
    }
    /// Exact IEEE-754 F32 comparison (`Eq`/`Lt`/`Le`/`Gt`/`Ge` ordered false-on-NaN,
    /// `Ne` unordered true-on-NaN, `-0.0 == +0.0`). Returns `None` to fall back to
    /// portable bit-level IEEE-754 comparison.
    fn cmp_f32_ieee(&self, _op: SimtCmp, _a: Self::F32, _b: Self::F32) -> Option<Self::Pred> {
        None
    }
    /// Exact round-toward-zero saturating `f32 -> u32` (`NaN` and `<= 0` -> `0`,
    /// `>= 2^32` -> `u32::MAX`). Returns `None` to fall back to portable lowering.
    fn cvt_f32_to_u32_rz_sat(&self, _v: Self::F32) -> Option<Self::U32> {
        None
    }
    /// Exact round-toward-zero saturating `f32 -> i32` bit pattern in `U32`
    /// (`NaN` -> `0`, `<= -2^31` -> `i32::MIN`, `>= 2^31` -> `i32::MAX`).
    /// Returns `None` to fall back to portable lowering.
    fn cvt_f32_to_s32_rz_sat(&self, _v: Self::F32) -> Option<Self::U32> {
        None
    }
    /// Native Blackwell `cvt.rn.f16x2.e2m1x2` (or fail-closed error on non-SM120).
    fn cvt_e2m1x2_f16x2(&self, packed_u32: Self::U32, pair_idx: u8) -> Result<Self::F16x2, String>;
    /// Optional target-specialized constant-table 4-bit E2M1 nibble decode to `F32`
    /// (bit-exact `±{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`). Returns `None` to use
    /// the portable branchless bit-manipulation fallback.
    fn decode_e2m1_f32(&self, _raw_nibble: Self::U32) -> Option<Self::F32> {
        None
    }
    /// Optional target-specialized constant-table 4-bit E2M1 pair decode from byte
    /// `pair_idx` (`0..4`) of `packed_u32` into `F16x2`. Returns `None` to use the
    /// portable branchless bit-manipulation fallback.
    fn decode_e2m1x2_f16x2_lut(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Option<Self::F16x2> {
        None
    }

    // ---- Predicates & Structured Control Flow ----

    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred;
    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred;
    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred;
    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32;
    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32;

    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>;

    fn for_loop_u32<F>(
        &self,
        init: Self::U32,
        limit: Self::U32,
        step: Self::U32,
        unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, Self::U32) -> Result<(), String>;

    fn while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>;

    // ---- Hoisted-Base Global & 32-Bit Shared Memory ----

    /// Rebase a hoisted 64-bit global window outside an inner K loop so tensors
    /// larger than 4 GiB still use 32-bit inner-loop offsets without overflow.
    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64;

    /// 128-bit coalesced integer load (`ld.global.v4.u32` + `.nc.L1::no_allocate.L2::256B`
    /// when `streaming == true`, `uint4` on MSL, `uvec4` on SPIR-V).
    ///
    /// Requires a typed [`Window16B`] proving 16-byte alignment and 16 live readable bytes.
    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        streaming: bool,
    ) -> [Self::U32; 4];

    /// 128-bit coalesced integer load parameterized by complete 3-level
    /// [`seismic_schedule::AccessMode`] (`Streaming`, `Default`, `RetainHint`).
    fn ld_global_v4_u32_with_mode(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 4] {
        self.ld_global_v4_u32(window, mode.is_streaming())
    }

    /// 64-bit coalesced integer load (`ld.global.v2.u32` on PTX; defaults to two
    /// 32-bit loads on backends without a specialized 64-bit vector path).
    fn ld_global_v2_u32(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        streaming: bool,
    ) -> [Self::U32; 2] {
        self.ld_global_v2_u32_with_mode(
            base,
            byte_offset,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    /// 64-bit coalesced integer load parameterized by complete 3-level
    /// [`seismic_schedule::AccessMode`] (`Streaming`, `Default`, `RetainHint`).
    fn ld_global_v2_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 2] {
        let off1 = self.add_u32(byte_offset, self.const_u32(4));
        [
            self.ld_global_u32_with_mode(base, byte_offset, mode),
            self.ld_global_u32_with_mode(base, off1, mode),
        ]
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32;
    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32);
    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16;
    /// Load a 2-byte-aligned little-endian `u16` from global memory zero-extended to `u32`.
    fn ld_global_u16_zext(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        let lo = self.ld_global_u8(base, byte_offset);
        let hi = self.ld_global_u8(base, self.add_u32(byte_offset, self.const_u32(1)));
        self.or_u32(lo, self.shl_u32(hi, self.const_u32(8)))
    }
    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16);
    fn ld_global_u32(&self, base: Self::U64, byte_offset: Self::U32, streaming: bool) -> Self::U32;

    /// 32-bit global integer load parameterized by complete 3-level
    /// [`seismic_schedule::AccessMode`] (`Streaming`, `Default`, `RetainHint`).
    fn ld_global_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> Self::U32 {
        self.ld_global_u32(base, byte_offset, mode.is_streaming())
    }
    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32);
    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32;
    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32);

    /// Shared memory allocation returns a 32-bit base offset (never 64-bit).
    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32;
    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String>;
    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String>;
    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32;
    fn ld_shared_u32x4(&self, smem_offset: Self::U32) -> [Self::U32; 4] {
        let c4 = self.const_u32(4);
        let c8 = self.const_u32(8);
        let c12 = self.const_u32(12);
        [
            self.ld_shared_u32(smem_offset),
            self.ld_shared_u32(self.add_u32(smem_offset, c4)),
            self.ld_shared_u32(self.add_u32(smem_offset, c8)),
            self.ld_shared_u32(self.add_u32(smem_offset, c12)),
        ]
    }
    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32);
    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32;
    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32);

    /// Async global -> shared copy (`cp.async.cg.shared.global` on SM80+; `M > 8` GEMM only).
    ///
    /// Requires a typed [`Window16B`] proving 16-byte alignment and 16 live bytes.
    fn cp_async_g2s_16b(
        &self,
        smem_offset: Self::U32,
        window: Window16B<Self::U64, Self::U32>,
        pred: Self::Pred,
    ) -> Result<(), String>;
    fn cp_async_commit(&self) -> Result<(), String>;
    fn cp_async_wait_group(&self, max_pending: u32) -> Result<(), String>;

    // ---- SM120 1-CTA TMA, mbarrier & Warpgroup Register Reallocation ----

    /// Returns `true` when this backend supports 1-CTA TMA (`cp.async.bulk.tensor.2d`),
    /// `mbarrier`, `elect.sync`, and `setmaxnreg` warp specialization (SM120+ PTX).
    fn supports_tma_warp_spec(&self) -> bool {
        false
    }

    /// Obtain a 64-bit pointer to by-value TMA descriptor parameter `tma_desc_<ordinal>`.
    fn load_tma_desc(&self, _ordinal: usize) -> Result<Self::U64, String> {
        Err("load_tma_desc is unsupported on this backend".to_string())
    }

    /// Elect a single active thread in the current warp (`elect.sync _|%p, 0xffffffff`).
    fn elect_one_sync(&self) -> Result<Self::Pred, String> {
        Err("elect_one_sync is unsupported on this backend".to_string())
    }

    /// Release warpgroup registers back to the CTA pool (`setmaxnreg.dec.sync.aligned.u32`).
    fn set_max_nreg_dec(&self, _regs: u32) -> Result<(), String> {
        Err("set_max_nreg_dec is unsupported on this backend".to_string())
    }

    /// Acquire warpgroup registers from the CTA pool (`setmaxnreg.inc.sync.aligned.u32`).
    fn set_max_nreg_inc(&self, _regs: u32) -> Result<(), String> {
        Err("set_max_nreg_inc is unsupported on this backend".to_string())
    }

    /// Fence generic proxy writes (e.g. `mbarrier.init`) before async proxy TMA operations.
    fn fence_proxy_async_shared_cta(&self) -> Result<(), String> {
        Err("fence_proxy_async_shared_cta is unsupported on this backend".to_string())
    }

    /// Initialize an 8-byte aligned shared `mbarrier` with `arrive_count`.
    fn mbarrier_init(&self, _smem_mbar: Self::U32, _arrive_count: u32) -> Result<(), String> {
        Err("mbarrier_init is unsupported on this backend".to_string())
    }

    /// Predicated `mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64` with `tx_bytes`.
    fn mbarrier_arrive_expect_tx(
        &self,
        _smem_mbar: Self::U32,
        _tx_bytes: u32,
        _pred: Self::Pred,
    ) -> Result<(), String> {
        Err("mbarrier_arrive_expect_tx is unsupported on this backend".to_string())
    }

    /// Predicated `mbarrier.arrive.release.cta.shared::cta.b64`.
    fn mbarrier_arrive(&self, _smem_mbar: Self::U32, _pred: Self::Pred) -> Result<(), String> {
        Err("mbarrier_arrive is unsupported on this backend".to_string())
    }

    /// Spin-wait on `mbarrier.try_wait.parity.acquire.cta.shared::cta.b64` until `phase` completes.
    fn mbarrier_wait_parity(&self, _smem_mbar: Self::U32, _phase: Self::U32) -> Result<(), String> {
        Err("mbarrier_wait_parity is unsupported on this backend".to_string())
    }

    /// Predicated single-CTA 2D TMA load (`cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes`).
    fn cp_async_bulk_tensor_2d(
        &self,
        _smem_dst: Self::U32,
        _tma_desc: Self::U64,
        _coord0: Self::U32,
        _coord1: Self::U32,
        _smem_mbar: Self::U32,
        _pred: Self::Pred,
    ) -> Result<(), String> {
        Err("cp_async_bulk_tensor_2d is unsupported on this backend".to_string())
    }

    // ---- Atomics, Protocol & Subgroup ----

    fn load_acquire_u32(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U32, String>;

    /// Load element `idx` from a deduplicated module-scope read-only `u32`
    /// constant lookup table (used by vector-codebook grid formats such as
    /// `iq2xs`, `iq2xxs`, `iq2s`, `iq3xxs`, `iq3s`, `iq1s`, `iq1m`).
    fn ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: Self::U32,
    ) -> Result<Self::U32, String>;
    fn load_acquire_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U64, String>;
    fn store_release_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U64,
    ) -> Result<(), String>;
    fn atomic_rmw_u32(
        &self,
        op: AtomicRmw,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U32,
        cmp: Option<Self::U32>,
    ) -> Result<Self::U32, String>;

    /// Explicit execution + memory barrier with exact scopes, ordering, and
    /// memory domain.
    ///
    /// Single-owner barrier primitive: [`Self::barrier`], [`Self::barrier_shared`],
    /// and [`Self::subgroup_barrier`] delegate directly here so zero competing
    /// barrier implementations exist.
    fn barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        order: MemOrder,
        domain: MemDomain,
    );

    fn barrier(&self) {
        self.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );
    }

    /// Threadgroup/shared-memory-only execution + memory barrier (no device memory fence).
    fn barrier_shared(&self) {
        self.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
    }

    /// Subgroup/warp-local execution + memory barrier (does NOT synchronize across subgroups).
    fn subgroup_barrier(&self) {
        self.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Subgroup,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );
    }

    /// Subgroup/warp-local shared-memory-only execution + memory barrier (no device memory fence).
    fn subgroup_barrier_shared(&self) {
        self.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Subgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
    }
    fn subgroup_size(&self) -> u32;
    fn tid_x(&self) -> Self::U32;
    fn ctaid_x(&self) -> Self::U32;
    fn ctaid_y(&self) -> Self::U32;
    fn ctaid_z(&self) -> Self::U32;
    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32;
    /// Butterfly shuffle restricted to active lanes in `member_mask`.
    ///
    /// No default fallback: every backend must either consume `member_mask`
    /// explicitly (PTX `shfl.sync.bfly.b32`) or enforce subgroup-uniform
    /// participation matching the full active subgroup mask (SPIR-V, MSL, CPU).
    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32;
    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32;
    /// Warp-level matrix load from shared memory (`ldmatrix.sync.aligned` on PTX SM80+).
    /// Fails closed on non-PTX backends; pass [`MmaOperand::SmemTile`] or
    /// [`MmaOperand::DeviceTensorTile`] directly to [`Self::mma_step`] instead.
    fn ldmatrix_x4(
        &self,
        smem_offset: Self::U32,
        trans: bool,
    ) -> Result<[Self::U32; 4], String>;

    /// Native SIMD lane width for CPU emitters (`1` on GPU SIMT; `4`/`8`/`16` on NEON/AVX-512/SME2).
    fn native_simd_lanes(&self) -> u32 {
        1
    }

    // ---- Hardware Dot & Opaque MMA ----

    fn dp4a_s32(&self, a: Self::U32, b: Self::U32, acc: Self::S32) -> Result<Self::S32, String>;

    /// Whether this backend's native 4×8-bit integer dot product prefers an
    /// unsigned-8-bit `a` operand (`vpdpbusd` on x86 AVX-512 VNNI), making
    /// `w_u8 = w_s8 ^ 0x80` + hoisted `-128 * x_sum` faster than per-quad
    /// signed-signed emulation.
    fn prefers_u8s8_dp4a(&self) -> bool {
        false
    }

    /// 4×8-bit integer dot product where `a` holds four unsigned 8-bit lanes
    /// (`0..=255`) and `b` holds four signed 8-bit lanes (`-128..=127`):
    /// `acc + sum_{i=0..3} (u8(a[i]) as i32) * (i8(b[i]) as i32)`.
    fn dp4a_u8s8_s32(&self, _a: Self::U32, _b: Self::U32, _acc: Self::S32) -> Result<Self::S32, String> {
        Err("dp4a_u8s8_s32 is unsupported on this backend".to_string())
    }

    /// Quantize a contiguous uniform activation sub-block of `group_elems` elements
    /// (`group_elems % 4 == 0`, `x_dtype` in `{F32, F16, BF16}`) at `(x_base, x_byte_off)`
    /// into symmetric `i8` packed 4-byte words (`q4_words`), `x_scale = amax / 127`, and
    /// optional quantized sum `x_sum = x_scale * sum(q_i8)`.
    ///
    /// Returns `None` on backends that lower activation quantization via scalar SIMT ops;
    /// CPU SIMD backends override this with native AVX-512 / NEON SIMD vector quantization.
    fn quantize_subblock_i8(
        &self,
        _x_base: Self::U64,
        _x_byte_off: Self::U32,
        _x_dtype: seismic_lang::types::DType,
        _group_elems: u32,
        _needs_x_sum: bool,
    ) -> Option<(Vec<Self::U32>, Self::F32, Option<Self::F32>)> {
        None
    }

    /// Software prefetch hint for global memory at `base + byte_off`.
    /// Default no-op on GPU backends; CPU emitter lowers to `_mm_prefetch`
    /// on x86-64.
    fn prefetch_global(&self, _base: Self::U64, _byte_off: Self::U32) {}
    /// Pack backend-specific register words into a role-typed opaque [`Self::MmaFrag`].
    /// Supported on register-fragment backends (PTX, CPU SIMD); fails closed on
    /// opaque-tile backends (Metal, Vulkan SPIR-V).
    fn mma_pack_fragment(
        &self,
        _role: MmaFragRole,
        _elem_dtype: MmaElem,
        _words: &[Self::U32],
    ) -> Result<Self::MmaFrag, String> {
        Err("mma_pack_fragment is unsupported on this backend; pass MmaOperand::SmemTile or MmaOperand::DeviceTensorTile".to_string())
    }
    fn mma_zero(&self, spec: MmaSpec) -> Result<Self::MmaAcc, String>;
    fn mma_step(
        &self,
        spec: MmaSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String>;
    /// Multiply an F32 MMA accumulator's two row halves (`row0 = lane >> 2` and
    /// `row1 = (lane >> 2) + 8` for `m16n8`) by per-row scales `(scale_row0, scale_row1)`
    /// before storing (e.g. NVFP4 per-row global scale `g`).
    fn mma_scale_rows(
        &self,
        _spec: MmaSpec,
        _acc: Self::MmaAcc,
        _scale_row0: Self::F32,
        _scale_row1: Self::F32,
    ) -> Result<Self::MmaAcc, String> {
        Err("mma_scale_rows is unsupported on this backend".to_string())
    }

    /// Apply a register-resident elementwise transform to every element
    /// `(row, col, val)` of an F32 MMA accumulator without staging through
    /// shared memory (e.g., bias add, ReLU/SiLU, residual add, global scale).
    fn mma_map_elements_f32<F>(
        &self,
        _spec: MmaSpec,
        _acc: Self::MmaAcc,
        _f: F,
    ) -> Result<Self::MmaAcc, String>
    where
        F: FnMut(&Self, Self::U32, Self::U32, Self::F32) -> Result<Self::F32, String>,
    {
        Err("mma_map_elements_f32 is unsupported on this backend".to_string())
    }

    /// Fold a per-group `S32` MMA tile accumulator into an outer `F32` MMA tile
    /// accumulator entirely in registers (zero shared-memory round-trips and
    /// zero barriers):
    ///
    /// `acc_f32[r, c] += (float)acc_s32[r, c] * (scale_a[r] * scale_b[c]) + bias[r, c]`
    ///
    /// and reset `acc_s32` to zero in place for the next K-group.
    ///
    /// Takes `&mut Self::MmaAcc` for both accumulators so in-place loop-carry
    /// mutation is enforced by construction and callers can never silently
    /// discard an updated accumulator (`mv9avh`).
    fn mma_fold_s32_to_f32(
        &self,
        _s32_spec: MmaSpec,
        _f32_spec: MmaSpec,
        _acc_s32: &mut Self::MmaAcc,
        _acc_f32: &mut Self::MmaAcc,
        _scales: MmaFoldScales<Self>,
    ) -> Result<(), String> {
        Err("mma_fold_s32_to_f32 is unsupported on this backend".to_string())
    }

    /// Store MMA accumulator to shared memory (e.g. `Q·K^T -> OnlineSoftmax -> P·V`
    /// fragment transition without touching global DRAM).
    fn mma_store_shared(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String>;

    /// Predicated MMA epilogue store to global memory with explicit valid tail
    /// bounds `(valid_m, valid_n)` so odd M/N tails never over-store.
    fn mma_store_global_masked(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        dst_base: Self::U64,
        dst_byte_offset: Self::U32,
        row_stride_bytes: Self::U64,
        valid_m: Self::U32,
        valid_n: Self::U32,
    ) -> Result<(), String>;
}
