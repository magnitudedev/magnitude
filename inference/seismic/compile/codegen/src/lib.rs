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

use seismic_operand::{MatrixAtomSpec, MatrixElem};

#[cfg(test)]
#[path = "../tests/contraction/mod.rs"]
mod contraction;

#[cfg_attr(test, allow(deprecated))]
pub mod cpu;
mod half;
#[deny(deprecated)]
pub mod lower;
#[cfg_attr(test, allow(deprecated))]
pub mod msl;
#[cfg_attr(test, allow(deprecated))]
pub mod ptx;
#[cfg_attr(test, allow(deprecated))]
pub mod spirv;
#[cfg_attr(test, allow(deprecated))]
pub mod verify;

pub use planned_smem::{
    AsyncCopySourceMask, AsyncGroupToken, BoundedSlotIndex, DomainInduction, FragmentHandle,
    FragmentRole, PhaseToken, PlannedSmemArena, PlannedSmemEmitter, SlotHandle,
    SlotLifecycleState, SlotOffset,
};
pub use ptx::{PtxModule, PtxParam, PtxSignature};
pub use seismic_operand::address::{Window16B, Window16BProof};
pub use seismic_schedule::planner::BarrierSites;
pub use verify::MatrixSites;
pub use verify::{EmissionVerifier, PdlPhase, RegClass, ScopeId, ScopeTree, Uniformity, ValueKey, VerifyError};

/// A dialect renderer can be used during discovery before a device exists.
/// Device-bound emission borrows the enabled contract for the entire compile.
/// An empty enumeration authorizes no matrix instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MatrixSupport<'d> {
    Dialect,
    Device(&'d seismic_operand::DeviceCapabilities),
}

impl MatrixSupport<'_> {
    fn require(self, atom: &MatrixAtomSpec, width: u32) -> Result<(), String> {
        if let Some(required) = atom.required_subgroup_size {
            if required != width {
                return Err(format!(
                    "matrix atom {}x{}x{} requires subgroup_size {required}, got {width}",
                    atom.m, atom.n, atom.k
                ));
            }
        }
        if atom.mode_edge_index.is_some() {
            return Err(format!("GPU emission has no execution mode transition for {atom:?}"));
        }
        if let Self::Device(caps) = self {
            if !caps.has_matrix_atom(atom) {
                return Err(format!("matrix atom is not enabled on this device: {atom:?}"));
            }
            if atom.required_subgroup_size.is_none() && !caps.subgroup.supports_fixed_width(width) {
                return Err(format!(
                    "matrix atom requires a fixed or pinnable subgroup width {width}, got {:?}",
                    caps.subgroup
                ));
            }
        }
        Ok(())
    }
}

/// A step, conversion, or store must use the fragment contract established
/// when its accumulator was allocated.
fn require_accumulator_atom(expected: &MatrixAtomSpec, actual: &MatrixAtomSpec) -> Result<(), String> {
    if actual == expected {
        Ok(())
    } else {
        Err(format!(
            "MatrixAtomSpec mismatch: accumulator holds {actual:?}, operation supplied {expected:?}"
        ))
    }
}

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
        elem_dtype: MatrixElem,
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
        elem_dtype: MatrixElem,
        access_mode: seismic_schedule::AccessMode,
    },
    /// Backend-owned opaque register-resident fragment (role/layout-typed;
    /// no public raw register slice).
    OpaqueFragment(B::MmaFrag),
}

/// Typed block-scale vector mode for hardware block-scaled MMA (`sm_120a` / `sm_121a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaleVecMode {
    /// NVFP4 `scale_vec::4X` with `ue4m3` scales (16 elements/scale, 4 scales/K=64).
    NvFp4Vec4xUe4m3,
    /// MXFP4 `scale_vec::2X` with `ue8m0` scales (32 elements/scale, 2 scales/K=64).
    MxVec2xUe8m0,
    /// MXFP8/MXFP6/MXFP4 `scale_vec::1X` with `ue8m0` scales (32 elements/scale, 1 scale/K=32).
    MxVec1xUe8m0,
}

/// Typed block-scale operand pair for [`SimtBuilder::mma_step`].
#[derive(Clone, Copy, Debug)]
pub struct MmaScaleOperand<B: SimtBuilder + ?Sized> {
    pub scale_a: B::U32,
    pub scale_b: B::U32,
    pub mode: ScaleVecMode,
    /// Scale selector `{byte_id_a, thread_id_a}` in PTX ISA 8.7+ operand order.
    pub a_selector: [u8; 2],
    /// Scale selector `{byte_id_b, thread_id_b}` in PTX ISA 8.7+ operand order.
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

    /// Standard SM120 MXFP4 `scale_vec::2X` `ue8m0` scale pair with `{0, 0}` selectors.
    pub fn mxfp4(scale_a: B::U32, scale_b: B::U32) -> Self {
        Self {
            scale_a,
            scale_b,
            mode: ScaleVecMode::MxVec2xUe8m0,
            a_selector: [0, 0],
            b_selector: [0, 0],
        }
    }

    /// Standard SM120 MXFP8/MXFP6/MXFP4 `scale_vec::1X` `ue8m0` scale pair with `{0, 0}` selectors.
    pub fn mxfp8(scale_a: B::U32, scale_b: B::U32) -> Self {
        Self {
            scale_a,
            scale_b,
            mode: ScaleVecMode::MxVec1xUe8m0,
            a_selector: [0, 0],
            b_selector: [0, 0],
        }
    }

    /// Derive the exact [`ScaleVecMode`] from a hardware [`MatrixAtomSpec`]'s
    /// `scale_support` (single owner; fails closed on non-block-scaled or unsupported specs).
    pub fn for_spec(
        spec: &MatrixAtomSpec,
        scale_a: B::U32,
        scale_b: B::U32,
    ) -> Result<Self, String> {
        use seismic_operand::recipe::{MatrixScaleFormat, MatrixScaleSupport};
        let mode = match spec.scale_support {
            MatrixScaleSupport::BlockScaled {
                group_elems: 16,
                scale_vec_factor: 4,
                scale_format: MatrixScaleFormat::Ue4m3,
            } => ScaleVecMode::NvFp4Vec4xUe4m3,
            MatrixScaleSupport::BlockScaled {
                group_elems: 32,
                scale_vec_factor: 2,
                scale_format: MatrixScaleFormat::Ue8m0,
            } => ScaleVecMode::MxVec2xUe8m0,
            MatrixScaleSupport::BlockScaled {
                group_elems: 32,
                scale_vec_factor: 1,
                scale_format: MatrixScaleFormat::Ue8m0,
            } => ScaleVecMode::MxVec1xUe8m0,
            other => {
                return Err(format!(
                    "MmaScaleOperand::for_spec unsupported scale_support {other:?} for spec {spec:?}"
                ));
            }
        };
        Ok(Self {
            scale_a,
            scale_b,
            mode,
            a_selector: [0, 0],
            b_selector: [0, 0],
        })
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

/// Direct register conversion with a byte-addressed destination, row
/// stride and valid rows/columns for the final tile.
pub type MatrixRegisterCast<B> = fn(
    &B,
    &MatrixAtomSpec,
    &<B as SimtBuilder>::MmaAcc,
    MatrixElem,
    <B as SimtBuilder>::U64,
    <B as SimtBuilder>::U32,
    <B as SimtBuilder>::U64,
    <B as SimtBuilder>::U32,
    <B as SimtBuilder>::U32,
) -> Result<(), String>;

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
    /// Whether this backend target supports Hopper/Blackwell Programmatic
    /// Dependent Launch (`griddepcontrol`, CUDA `sm_90+` / PTX 8.3+).
    fn supports_pdl(&self) -> bool {
        false
    }
    /// Enter `PdlPhase::PreWait` before kernel prologue setup so independent
    /// parameter/address/SMEM work overlaps the predecessor kernel's tail
    /// while dependent global loads and all global stores fail closed.
    fn begin_pdl_prologue(&self) -> Result<(), String> {
        Ok(())
    }
    /// Emit `griddepcontrol.wait;` before the first dependent global read.
    fn pdl_wait(&self) -> Result<(), String> {
        Ok(())
    }
    /// Emit `griddepcontrol.launch_dependents;` after the final global write
    /// (before epilogue exit).
    fn pdl_launch_dependents(&self) -> Result<(), String> {
        Ok(())
    }
    /// Require exact IEEE-754 transcendentals (e.g. `exp2f` rather than polynomial
    /// approximation) when lowering under `AdmitContract::Exact`.
    fn set_exact_math(&self, _exact: bool) {}
    /// A native substitute for a witnessed part of the scalar reference
    /// graph must round once to nearest-even and preserve subnormals,
    /// signed zero and infinity. Lowering canonicalizes the result's NaN.
    fn supports_rounded_f32(&self, _op: seismic_lang::reference_math::RoundedF32) -> bool {
        false
    }
    /// Emit a pure floating-point recipe over word payloads. A backend may
    /// share its body between calls, keeping all operands explicit.
    fn emit_word_recipe(
        &self,
        recipe: &std::sync::Arc<seismic_lang::reference_math::ReferenceRecipe>,
        inputs: &[Self::U32],
    ) -> Result<Self::U32, String>
    where
        Self: Sized,
    {
        lower::reference::emit_inline(self, recipe, inputs)
    }
    /// Whether conversion to this storage type and back preserves nearest-even
    /// rounding, subnormals, signed zeros and infinities in this execution mode.
    /// Exact lowering canonicalizes NaNs at the conversion boundary.
    fn supports_exact_storage_rounding(&self, _ty: seismic_lang::types::DType) -> bool {
        false
    }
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

    /// Pure capability check: whether this backend supports native packed `F16x2`
    /// arithmetic (`fma_f16x2` + `bitcast_f16x2_to_u32`) with IEEE-754 RNE rounding,
    /// signed-zero/Inf/NaN preservation, and FP16 subnormal preservation (no FTZ)
    /// without emitting speculative IR.
    fn supports_native_f16x2(&self) -> bool {
        false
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

    /// Permanently retire the failing lanes of an independent invocation.
    /// A launch with this operation cannot require collective participation.
    fn exit_unless(&self, _valid: Self::Pred) -> Result<(), String> {
        Err("target cannot retire a failing checked invocation".into())
    }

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

    /// Sealed low-level shared-memory allocation primitive returning a 32-bit base offset.
    ///
    /// **Sealed to [`PlannedSmemArena::allocate_storage`]**: all lowerers must
    /// allocate shared memory exclusively through [`PlannedSmemArena`] /
    /// [`PlannedSmemEmitter`] (enforced by `#[deny(deprecated)]` on `mod lower`).
    #[doc(hidden)]
    #[deprecated(note = "sealed: only PlannedSmemArena::allocate_storage may allocate shared memory")]
    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32;
    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String>;
    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String>;
    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32;
    /// Whether this backend natively exposes a single 128-bit shared-memory load
    /// (`ld.shared.v4.u32` on PTX). Backends without native 128-bit shared loads
    /// return `false` so callers select explicit scalar expansion
    /// ([`Self::ld_shared_u32x4_emulated`]) before costing — zero hidden
    /// scalar emulation in printers.
    fn supports_native_ld_shared_u32x4(&self) -> bool {
        false
    }
    /// Explicit native 128-bit shared-memory load (`ld.shared.v4.u32`).
    ///
    /// Fails closed with `Err` by default and NEVER delegates to legacy
    /// `ld_shared_u32x4` (whose default is 4×32-bit scalar emulation). Backends
    /// with a real native 128-bit shared load instruction must explicitly
    /// override both [`Self::supports_native_ld_shared_u32x4`] and
    /// [`Self::ld_shared_u32x4_native`]. Callers that want the 4×32-bit scalar
    /// expansion must invoke [`Self::ld_shared_u32x4_emulated`] explicitly
    /// after costing that sequence.
    fn ld_shared_u32x4_native(&self, _smem_offset: Self::U32) -> Result<[Self::U32; 4], String> {
        Err(
            "native 128-bit ld_shared_u32x4 is unsupported on this backend; \
             select explicit scalar ld_shared_u32x4_emulated before costing"
                .to_string(),
        )
    }
    /// Explicit 4×32-bit scalar expansion of a 128-bit shared-memory load.
    ///
    /// Always emits four `ld_shared_u32` operations at `+0, +4, +8, +12` so
    /// cost modeling and code emission agree identically.
    fn ld_shared_u32x4_emulated(&self, smem_offset: Self::U32) -> [Self::U32; 4] {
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
    /// Retiring legacy 128-bit shared load hook.
    ///
    /// New code must call [`Self::ld_shared_u32x4_native`] (when
    /// [`Self::supports_native_ld_shared_u32x4`] is `true`) or
    /// [`Self::ld_shared_u32x4_emulated`] explicitly.
    #[doc(hidden)]
    fn ld_shared_u32x4(&self, smem_offset: Self::U32) -> [Self::U32; 4] {
        self.ld_shared_u32x4_emulated(smem_offset)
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
    /// Physical subgroup index within the workgroup/CTA (`BuiltIn SubgroupId` on
    /// SPIR-V, `[[simdgroup_index_in_threadgroup]]` on MSL, `tid.x >> 5` on PTX
    /// 1D CTAs, or `tid_x / subgroup_size` on CPU SIMD).
    ///
    /// Uniform across all lanes in the same physical subgroup (`Uniformity::Subgroup`).
    fn subgroup_id(&self) -> Self::U32 {
        let sg = self.subgroup_size().max(1);
        if sg == 1 {
            self.tid_x()
        } else {
            self.div_u32(self.tid_x(), self.const_u32(sg))
        }
    }
    /// Physical lane index within the current subgroup (`BuiltIn
    /// SubgroupLocalInvocationId` on SPIR-V, `[[thread_index_in_simdgroup]]` on
    /// MSL, `%laneid` on PTX, or `tid_x % subgroup_size` on CPU SIMD).
    ///
    /// Matches the physical lane numbering used by `shfl_bfly_f32` / `shfl_idx_f32`.
    fn subgroup_lane_id(&self) -> Self::U32 {
        let sg = self.subgroup_size().max(1);
        if sg == 1 {
            self.const_u32(0)
        } else {
            self.rem_u32(self.tid_x(), self.const_u32(sg))
        }
    }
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

    /// Whether this backend supports hardware-accelerated signed 4×8-bit integer
    /// dot products (`dp4a.s32.s32`) with GPU subgroup shuffles.
    fn supports_signed_dp4a(&self) -> bool {
        false
    }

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

    /// CPU integer dot capability independent of GPU subgroup shuffles.
    fn supports_cpu_q8_dot(&self) -> bool {
        false
    }

    /// Uniform F32 activation packet on the CPU Q8 grid. Only the first
    /// valid elements are readable. Remaining signed byte codes are zero.
    fn quantize_cpu_q8(
        &self,
        _base: Self::U64,
        _valid: u32,
    ) -> Result<([Self::U32; 8], Self::F32), String> {
        Err("CPU Q8 packet selected on a backend without CPU Q8 support".into())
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
        _elem_dtype: MatrixElem,
        _words: &[Self::U32],
    ) -> Result<Self::MmaFrag, String> {
        Err("mma_pack_fragment is unsupported on this backend; pass MmaOperand::SmemTile or MmaOperand::DeviceTensorTile".to_string())
    }
    /// Optionally load a 2D MMA tile operand (`SmemTile` or `DeviceTensorTile`)
    /// into a backend-owned register-resident [`Self::MmaFrag`] so callers can
    /// hoist tile loads out of the inner `mp × np` MMA loop (e.g. Metal
    /// `simdgroup_load` once per `(ks, mp)` / `(ks, np)` instead of `m_passes × n_passes`
    /// times). Returns `Ok(None)` when the backend consumes tile descriptors
    /// directly inside `mma_step`.
    fn mma_load_tile(
        &self,
        _spec: &MatrixAtomSpec,
        _role: MmaFragRole,
        _operand: &MmaOperand<Self>,
    ) -> Result<Option<Self::MmaFrag>, String> {
        Ok(None)
    }
    fn mma_zero(&self, spec: &MatrixAtomSpec) -> Result<Self::MmaAcc, String>;
    fn mma_step(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String>;

    // ---- Hopper (`sm_90a`) Warpgroup MMA (`wgmma.mma_async`) ----

    /// Returns `true` iff this backend supports 4-warp warpgroup asynchronous MMA
    /// (`wgmma.mma_async` on Hopper `sm_90a` ONLY; strictly `false` on `sm_100a`/`sm_120a`/`sm_121a`).
    fn supports_warpgroup_mma(&self) -> bool {
        false
    }

    /// Emit `wgmma.fence.sync.aligned;` before issuing warpgroup MMA instructions.
    fn warpgroup_mma_fence(&self) -> Result<(), String> {
        Err("warpgroup_mma_fence is unsupported on this backend".to_string())
    }

    /// Emit `wgmma.commit_group.sync.aligned;` to commit pending warpgroup MMA ops.
    fn warpgroup_mma_commit_group(&self) -> Result<(), String> {
        Err("warpgroup_mma_commit_group is unsupported on this backend".to_string())
    }

    /// Emit `wgmma.wait_group.sync.aligned <pending>;` (`pending in 0..=63`).
    fn warpgroup_mma_wait_group(&self, _pending: u8) -> Result<(), String> {
        Err("warpgroup_mma_wait_group is unsupported on this backend".to_string())
    }

    /// Emit one 4-warp warpgroup MMA step (`wgmma.mma_async.sync.aligned.m64n<N>k<K>`)
    /// with explicit SMEM swizzle widths (`0`, `32`, `64`, or `128` bytes).
    fn mma_step_warpgroup(
        &self,
        _spec: &MatrixAtomSpec,
        _a: &MmaOperand<Self>,
        _b: &MmaOperand<Self>,
        _acc: Self::MmaAcc,
        _swizzle_a_bytes: u32,
        _swizzle_b_bytes: u32,
    ) -> Result<Self::MmaAcc, String> {
        Err("mma_step_warpgroup is unsupported on this backend".to_string())
    }
    /// Multiply an F32 MMA accumulator's two row halves (`row0 = lane >> 2` and
    /// `row1 = (lane >> 2) + 8` for `m16n8`) by per-row scales `(scale_row0, scale_row1)`
    /// before storing (e.g. NVFP4 per-row global scale `g`).
    fn mma_scale_rows(
        &self,
        _spec: &MatrixAtomSpec,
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
        _spec: &MatrixAtomSpec,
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
        _s32_spec: &MatrixAtomSpec,
        _f32_spec: &MatrixAtomSpec,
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
        spec: &MatrixAtomSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String>;

    /// Bind a planned CTA shared-memory staging slot (checked out from
    /// [`PlannedSmemArena`]) for per-subgroup MMA staging paths (Metal 3.x
    /// `simdgroup_matrix` masked-store boundary tails and Vulkan SPIR-V
    /// `SPV_KHR_cooperative_matrix` `SubgroupSmemStaged` fold / masked-store
    /// boundary tails).
    ///
    /// Backends that do not stage MMA epilogues or folds through Workgroup
    /// shared memory (PTX, Metal 4.0 NAX, CPU SIMD) ignore this binding.
    fn bind_mma_subgroup_stage(
        &self,
        _smem_base: Self::U32,
        _total_bytes: u32,
    ) -> Result<(), String> {
        Ok(())
    }

    /// Cooperative accumulator types that expose logical coordinates
    /// can convert directly at the predicated output address. Other
    /// targets use the solved shared-memory conversion slot.
    fn mma_register_cast(&self, _spec: &MatrixAtomSpec) -> Option<crate::MatrixRegisterCast<Self>> {
        None
    }

    /// Predicated MMA epilogue store to global memory with explicit valid tail
    /// bounds `(valid_m, valid_n)` so odd M/N tails never over-store.
    fn mma_store_global_masked(
        &self,
        spec: &MatrixAtomSpec,
        acc: &Self::MmaAcc,
        dst_base: Self::U64,
        dst_byte_offset: Self::U32,
        row_stride_bytes: Self::U64,
        valid_m: Self::U32,
        valid_n: Self::U32,
    ) -> Result<(), String>;
}

mod planned_smem {
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::fmt::Debug;
    use std::sync::atomic::{AtomicU64, Ordering};

    use seismic_operand::address::Window16B;
    use seismic_operand::MatrixAtomSpec;
    use seismic_schedule::scratch::{
        DerivedFence, DerivedFenceScope, LaunchLocalSmemLayout, LocalTempAllocation,
    };

    use crate::{SimtBuilder, SimtCmp};

    static NEXT_ARENA_ID: AtomicU64 = AtomicU64::new(1);

    /// Lifecycle state of a single resolved slot inside [`PlannedSmemArena`].
    ///
    /// Valid transitions:
    /// `Free -> InFlight -> WriteComplete -> Ready -> Consumed -> Reusable -> InFlight`
    /// (with single-slot convenience `InFlight -> Ready` when no sibling slots
    /// share the same `producer_phase`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum SlotLifecycleState {
        /// Never written yet.
        Free,
        /// Producer is actively writing / issuing async copies at `producer_phase`.
        /// Reads are forbidden.
        InFlight { producer_phase: u32 },
        /// Producer has finished writing this slot in `producer_phase`, awaiting
        /// the structured phase handoff barrier into a consumer phase. Both
        /// further writes and reads are forbidden until the phase handoff fires.
        WriteComplete { producer_phase: u32 },
        /// Producer finished and the planned [`DerivedFence`] into `ready_phase`
        /// has been discharged with hardware scope `scope` after all slots in
        /// `producer_phase` completed writing. Reads require a live matching
        /// [`PhaseToken`]; writes are forbidden.
        Ready {
            producer_phase: u32,
            ready_phase: u32,
            scope: DerivedFenceScope,
        },
        /// Consumers finished and consumed the linear [`PhaseToken`]. Both reads
        /// and writes (including aliased overlapping slots) are forbidden until
        /// the reuse phase handoff fence is discharged.
        Consumed { consumer_phase: u32 },
        /// Reuse starts at `ready_for_phase`. Subsequent aliases may
        /// require wider synchronization than the first reuse did.
        Reusable {
            consumer_phase: u32,
            ready_for_phase: u32,
            synchronized: DerivedFenceScope,
        },
    }

    /// Unforgeable induction variable or validated axis index minted strictly
    /// by [`PlannedSmemEmitter`] from a real bounded iteration domain
    /// ([`PlannedSmemEmitter::for_bounded_domain`]), a validated CTA thread
    /// axis ([`PlannedSmemEmitter::cta_tid_x_domain`]), or a checked constant
    /// (`value < domain_extent`, [`PlannedSmemEmitter::const_domain_index`]).
    ///
    /// Module-private fields and constructors guarantee by construction that
    /// external code cannot pair an arbitrary `U32` SSA expression with a
    /// fabricated `domain_extent`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct DomainInduction<U32> {
        arena_id: u64,
        index: U32,
        domain_extent: u32,
    }

    impl<U32: Copy> DomainInduction<U32> {
        /// Underlying SSA index value (guaranteed `0 <= index < domain_extent`).
        pub const fn index(&self) -> U32 {
            self.index
        }

        /// Exclusive upper bound proven by the emitting domain.
        pub const fn domain_extent(&self) -> u32 {
            self.domain_extent
        }
    }

    /// Module-private proof of why a runtime element index `index` is safe with
    /// respect to a slot's element extent `count`.
    ///
    /// Out-of-bounds indices are NEVER clamped onto `count - 1` (which would
    /// silently alias and corrupt the last valid element on stores).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum IndexBoundsProof<Pred> {
        /// Proven by a private-constructor [`DomainInduction`] minted by the
        /// same arena (`0 <= index < domain_extent <= count`).
        IterationDomainProven { arena_id: u64, domain_extent: u32 },
        /// Runtime-predicated tail for any generic/unproven SSA expression:
        /// memory effects are guarded by `in_bounds_pred && (index < count)`.
        RuntimeRangeProof { in_bounds_pred: Pred },
    }

    /// Runtime element index paired with its unforgeable bounds proof.
    ///
    /// External callers can ONLY construct this via:
    /// - [`BoundedSlotIndex::from_domain`] (consuming a domain-minted
    ///   [`DomainInduction`]), or
    /// - [`BoundedSlotIndex::from_runtime_pred`] (for any generic `U32` SSA
    ///   expression, which always emits a runtime `index < count` predicate).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BoundedSlotIndex<U32, Pred> {
        index: U32,
        proof: IndexBoundsProof<Pred>,
    }

    impl<U32, Pred> BoundedSlotIndex<U32, Pred> {
        /// Construct a bounded index from an unforgeable [`DomainInduction`]
        /// minted by [`PlannedSmemEmitter`].
        pub fn from_domain(induction: DomainInduction<U32>) -> Self {
            let DomainInduction {
                arena_id,
                index,
                domain_extent,
            } = induction;
            Self {
                index,
                proof: IndexBoundsProof::IterationDomainProven {
                    arena_id,
                    domain_extent,
                },
            }
        }

        /// Construct a bounded index for any generic `U32` SSA expression,
        /// guarded at runtime by `in_bounds_pred && (index < count)`.
        pub const fn from_runtime_pred(index: U32, in_bounds_pred: Pred) -> Self {
            Self {
                index,
                proof: IndexBoundsProof::RuntimeRangeProof { in_bounds_pred },
            }
        }
    }

    impl<U32: Copy, Pred> BoundedSlotIndex<U32, Pred> {
        /// Underlying SSA index value.
        pub const fn index(&self) -> U32 {
            self.index
        }
    }

    /// Source-predicate semantics for [`PlannedSmemEmitter::cp_async_slot_16b`].
    ///
    /// On CUDA PTX (`cp.async.cg.shared.global`), passing a false source
    /// predicate (`src-size = 0`) still writes zeros to the shared-memory
    /// destination address. Therefore, source-masked zero-fill is ONLY valid
    /// when the destination address is owned and in-domain; an out-of-domain
    /// destination must NEVER be passed to `cp.async` and is instead skipped
    /// via structured control flow when [`SlotOffset::BoundedDynamic`] carries
    /// [`IndexBoundsProof::RuntimeRangeProof`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum AsyncCopySourceMask<Pred> {
        /// Unconditional 16-byte copy from `window` into the owned destination.
        Unconditional,
        /// Copy 16 bytes from `window` when `src_in_bounds` is true; otherwise
        /// zero-fill the owned, in-domain destination address.
        ZeroFillOwnedDestWhenFalse { src_in_bounds: Pred },
    }

    /// Opaque token identifying a committed `cp.async` copy group
    /// (`cp.async.commit_group`) at monotonic generation `group_id`.
    ///
    /// Module-private constructor: can ONLY be minted by
    /// [`PlannedSmemEmitter::commit_async_group`].
    #[derive(Debug, PartialEq, Eq)]
    pub struct AsyncGroupToken {
        arena_id: u64,
        group_id: u64,
    }

    impl AsyncGroupToken {
        pub const fn group_id(&self) -> u64 {
            self.group_id
        }
    }

    /// Bounded, alignment-checked byte offset within a [`SlotHandle`].
    ///
    /// Forbids unrestricted raw `U32` byte offsets and forbids silent
    /// `min(index, count - 1)` clamping: every slot access must use either a
    /// statically-checked constant byte offset ([`SlotOffset::static_bytes`])
    /// or a dynamically indexed offset carrying an explicit
    /// [`BoundedSlotIndex`] proof ([`SlotOffset::bounded_strided`]).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SlotOffset<U32, Pred> {
        /// Compile-time constant byte offset from the start of the slot.
        Static { byte_offset: u32 },
        /// Runtime element index `bounded_index.index` scaled by `stride_bytes`
        /// plus `base_byte_offset`, governed by `bounded_index.proof` and
        /// exclusive element-count bound `count`:
        /// `addr = slot_base + base_byte_offset + index * stride_bytes`.
        BoundedDynamic {
            base_byte_offset: u32,
            bounded_index: BoundedSlotIndex<U32, Pred>,
            stride_bytes: u32,
            count: u32,
        },
    }

    impl<U32, Pred> SlotOffset<U32, Pred> {
        /// Construct a statically bounded byte offset within a slot.
        pub const fn static_bytes(byte_offset: u32) -> Self {
            Self::Static { byte_offset }
        }

        /// Construct a dynamically indexed, statically bounded strided offset
        /// with an explicit [`BoundedSlotIndex`] proof.
        pub const fn bounded_strided(
            base_byte_offset: u32,
            bounded_index: BoundedSlotIndex<U32, Pred>,
            stride_bytes: u32,
            count: u32,
        ) -> Self {
            Self::BoundedDynamic {
                base_byte_offset,
                bounded_index,
                stride_bytes,
                count,
            }
        }

        /// Convenience constructor for a dynamic strided offset proven in-bounds
        /// by an unforgeable [`DomainInduction`] (`domain_extent <= count`).
        pub fn domain_strided(
            base_byte_offset: u32,
            induction: DomainInduction<U32>,
            stride_bytes: u32,
            count: u32,
        ) -> Self {
            Self::BoundedDynamic {
                base_byte_offset,
                bounded_index: BoundedSlotIndex::from_domain(induction),
                stride_bytes,
                count,
            }
        }

        /// Convenience constructor for a dynamic strided offset guarded by a
        /// runtime tail predicate (`in_bounds_pred && index < count`).
        pub const fn predicated_strided(
            base_byte_offset: u32,
            index: U32,
            in_bounds_pred: Pred,
            stride_bytes: u32,
            count: u32,
        ) -> Self {
            Self::BoundedDynamic {
                base_byte_offset,
                bounded_index: BoundedSlotIndex::from_runtime_pred(index, in_bounds_pred),
                stride_bytes,
                count,
            }
        }
    }

    /// Opaque, non-`Copy`, non-`Clone` handle into a resolved slot of a
    /// [`LaunchLocalSmemLayout`].
    ///
    /// Module-private constructor: can ONLY be constructed from a validated
    /// `&LaunchLocalSmemLayout` inside [`PlannedSmemArena`]. Cannot be forged,
    /// copied, or transferred across arenas.
    #[derive(Debug, PartialEq, Eq)]
    pub struct SlotHandle {
        arena_id: u64,
        slot_index: u32,
        byte_offset: u32,
        byte_len: u32,
        align_bytes: u32,
    }

    impl SlotHandle {
        fn from_allocation(
            arena_id: u64,
            slot_index: u32,
            alloc: &LocalTempAllocation,
        ) -> Self {
            Self {
                arena_id,
                slot_index,
                byte_offset: alloc.byte_offset,
                byte_len: alloc.byte_len,
                align_bytes: alloc.align_bytes,
            }
        }

        pub const fn slot_index(&self) -> u32 {
            self.slot_index
        }

        pub const fn byte_offset(&self) -> u32 {
            self.byte_offset
        }

        pub const fn byte_len(&self) -> u32 {
            self.byte_len
        }

        pub const fn align_bytes(&self) -> u32 {
            self.align_bytes
        }
    }

    /// Role of a register-resident MMA fragment held by [`FragmentHandle`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum FragmentRole {
        /// Left MMA operand tile (`A`).
        A,
        /// Right MMA operand tile (`B`).
        B,
        /// MMA accumulator tile (`C` / `D`).
        Acc,
    }

    /// Opaque, non-`Copy`, non-`Clone` reusable register fragment handle for
    /// A/B/C MMA tiles (preparing for zero-reload register-cached A/B operands).
    #[derive(Debug)]
    pub struct FragmentHandle<T> {
        id: u32,
        role: FragmentRole,
        spec: MatrixAtomSpec,
        payload: T,
        reuse_count: u32,
    }

    impl<T> FragmentHandle<T> {
        pub fn new_operand_a(id: u32, spec: MatrixAtomSpec, payload: T) -> Self {
            Self {
                id,
                role: FragmentRole::A,
                spec,
                payload,
                reuse_count: 0,
            }
        }

        pub fn new_operand_b(id: u32, spec: MatrixAtomSpec, payload: T) -> Self {
            Self {
                id,
                role: FragmentRole::B,
                spec,
                payload,
                reuse_count: 0,
            }
        }

        pub fn new_accumulator(id: u32, spec: MatrixAtomSpec, payload: T) -> Self {
            Self {
                id,
                role: FragmentRole::Acc,
                spec,
                payload,
                reuse_count: 0,
            }
        }

        pub const fn id(&self) -> u32 {
            self.id
        }

        pub const fn role(&self) -> FragmentRole {
            self.role
        }

        pub const fn spec(&self) -> &MatrixAtomSpec {
            &self.spec
        }

        pub const fn reuse_count(&self) -> u32 {
            self.reuse_count
        }

        /// Borrow the cached register fragment for an MMA step without reloading,
        /// incrementing `reuse_count`.
        pub fn borrow_cached(&mut self) -> &T {
            self.reuse_count = self.reuse_count.saturating_add(1);
            &self.payload
        }

        pub fn payload(&self) -> &T {
            &self.payload
        }

        pub fn payload_mut(&mut self) -> &mut T {
            &mut self.payload
        }

        pub fn into_inner(self) -> T {
            self.payload
        }
    }

    /// Linear, non-`Copy`, non-`Clone` completion token proving that a
    /// [`SlotHandle`] has transitioned through `Free -> InFlight -> Ready`
    /// (with any required [`DerivedFence`] discharged at `scope`) before reads,
    /// or `Consumed -> Reusable` before overwrite.
    #[derive(Debug, PartialEq, Eq)]
    pub struct PhaseToken {
        arena_id: u64,
        slot_index: u32,
        generation: u32,
        phase_id: u32,
        scope: DerivedFenceScope,
    }

    impl PhaseToken {
        pub const fn phase_id(&self) -> u32 {
            self.phase_id
        }

        pub const fn scope(&self) -> DerivedFenceScope {
            self.scope
        }

        pub const fn slot_index(&self) -> u32 {
            self.slot_index
        }
    }

    /// Clean codegen boundary for new provider lowerers.
    ///
    /// Intentionally does NOT inherit [`SimtBuilder`] and exposes neither raw
    /// `shared_alloc(name, align, bytes)` nor ad-hoc barriers. All shared-memory access is mediated by resolved [`SlotHandle`]s
    /// and linear [`PhaseToken`]s derived from `&LaunchLocalSmemLayout` and
    /// `&[DerivedFence]`.
    pub trait PlannedSmemEmitter {
        type U16: Copy + Clone + Debug;
        type U32: Copy + Clone + Debug;
        type F32: Copy + Clone + Debug;
        type U64: Copy + Clone + Debug;
        type Pred: Copy + Clone + Debug;

        fn total_smem_bytes(&self) -> u32;
        fn slot_count(&self) -> usize;
        fn take_slot(&mut self, slot_index: u32) -> Result<SlotHandle, String>;
        fn take_slot_by_id(&mut self, id: &str) -> Result<SlotHandle, String>;
        fn slot_state(&self, slot: &SlotHandle) -> Result<SlotLifecycleState, String>;

        /// Transition `Free | Reusable -> InFlight`.
        fn begin_write(&mut self, slot: &SlotHandle, producer_phase: u32) -> Result<(), String>;

        /// Transition `InFlight -> WriteComplete` without emitting a barrier.
        ///
        /// Use together with [`Self::handoff_phase`] whenever multiple slots
        /// are written in the same `producer_phase` so the planned barrier
        /// fires only after ALL slots in that phase are finalized.
        fn finish_write(&mut self, slot: &SlotHandle) -> Result<(), String>;

        /// Structured phase-level producer -> consumer handoff.
        ///
        /// Requires:
        /// - an explicit planned [`DerivedFence`] edge `(producer_phase -> consumer_phase)`
        ///   that has not yet been discharged,
        /// - every slot in `slots` (unique) is in `WriteComplete { producer_phase }`,
        /// - zero slots in the arena remain `InFlight { producer_phase }`.
        ///
        /// Emits the planned hardware fence ONCE, seals `producer_phase` so no
        /// later writes can race past the barrier, transitions all `slots` to
        /// `Ready`, and returns their linear [`PhaseToken`]s in matching order.
        fn handoff_phase(
            &mut self,
            slots: &[&SlotHandle],
            producer_phase: u32,
            consumer_phase: u32,
        ) -> Result<Vec<PhaseToken>, String>;

        /// Single-slot convenience for `InFlight -> WriteComplete -> Ready`.
        ///
        /// Fails closed if any other slot is `InFlight` or `WriteComplete` in
        /// the same `producer_phase` (requiring [`Self::finish_write`] +
        /// [`Self::handoff_phase`]) or if no planned [`DerivedFence`] edge
        /// `(producer_phase -> consumer_phase)` exists.
        fn complete_write(
            &mut self,
            slot: &SlotHandle,
            consumer_phase: u32,
        ) -> Result<PhaseToken, String>;

        /// Transition `Ready -> Consumed`, consuming the linear [`PhaseToken`]
        /// by value so no further reads can use it.
        fn mark_consumed(&mut self, slot: &SlotHandle, token: PhaseToken) -> Result<(), String>;

        /// Structured phase-level consumer -> next-producer reuse handoff.
        ///
        /// Requires:
        /// - an explicit planned [`DerivedFence`] edge `(consumer_phase -> next_producer_phase)`
        ///   that has not yet been discharged,
        /// - every slot in `slots` (unique) is in `Consumed { consumer_phase }`,
        /// - zero slots in the arena remain `Ready { ready_phase: consumer_phase, .. }`.
        ///
        /// Emits the planned hardware fence ONCE, seals `consumer_phase`, bumps
        /// slot generations, transitions all `slots` to `Reusable`, and returns
        /// their reuse [`PhaseToken`]s in matching order.
        fn handoff_reuse(
            &mut self,
            slots: &[&SlotHandle],
            consumer_phase: u32,
            next_producer_phase: u32,
        ) -> Result<Vec<PhaseToken>, String>;

        /// Single-slot convenience for `Consumed -> Reusable`, delegating to
        /// [`Self::handoff_reuse`]. Fails closed if any slot in `consumer_phase`
        /// is still `Ready` or if no planned reuse edge exists.
        fn mark_reusable(
            &mut self,
            slot: &SlotHandle,
            next_producer_phase: u32,
        ) -> Result<PhaseToken, String>;

        /// Emit synchronization strictly from a planned [`DerivedFence`] edge
        /// `(after_phase -> before_phase)`. Fails closed if no such edge exists,
        /// if the edge was already discharged, or if any slot in `after_phase`
        /// is still `InFlight`.
        fn emit_planned_fence(
            &mut self,
            after_phase: u32,
            before_phase: u32,
        ) -> Result<DerivedFenceScope, String>;

        /// Commit all previously issued [`Self::cp_async_slot_16b`] copies into
        /// a tracked async copy group (`cp.async.commit_group`), returning its
        /// monotonic [`AsyncGroupToken`].
        fn commit_async_group(&mut self) -> Result<AsyncGroupToken, String>;

        /// Wait until at most `remaining_groups` committed async copy groups
        /// remain in flight (`cp.async.wait_group`), returning the group IDs
        /// newly drained in FIFO order.
        fn wait_async_group(&mut self, remaining_groups: u32) -> Result<Vec<u64>, String>;

        /// Whether the committed async group identified by `token` has been
        /// drained by [`Self::wait_async_group`].
        fn is_async_group_complete(&self, token: &AsyncGroupToken) -> Result<bool, String>;

        /// Number of committed async copy groups still pending completion.
        fn pending_async_group_count(&self) -> usize;

        /// Emit a bounded loop `for iv in 0..domain_extent` and pass an
        /// unforgeable [`DomainInduction`] (provably `0 <= iv < domain_extent`)
        /// to `body`. Fails closed if `domain_extent == 0`.
        fn for_bounded_domain<F>(
            &mut self,
            domain_extent: u32,
            unroll: Option<u32>,
            body: F,
        ) -> Result<(), String>
        where
            F: FnOnce(&mut Self, DomainInduction<Self::U32>) -> Result<(), String>;

        /// Mint an unforgeable [`DomainInduction`] for the CTA's `tid_x` axis
        /// bounded by the launch `cta_threads_x` bound configured on the arena.
        /// Fails closed if no CTA thread bound was configured.
        fn cta_tid_x_domain(&self) -> Result<DomainInduction<Self::U32>, String>;

        /// Mint an unforgeable [`DomainInduction`] for a compile-time constant
        /// `value`, failing closed unless `domain_extent > 0 && value < domain_extent`.
        fn const_domain_index(
            &self,
            value: u32,
            domain_extent: u32,
        ) -> Result<DomainInduction<Self::U32>, String>;

        /// Whether the underlying backend natively supports 128-bit shared loads.
        fn supports_native_ld_shared_u32x4(&self) -> bool;

        fn slot_addr_for_write(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            access_bytes: u32,
            access_align: u32,
        ) -> Result<Self::U32, String>;
        fn st_slot_u16(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            val: Self::U16,
        ) -> Result<(), String>;
        fn st_slot_u32(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            val: Self::U32,
        ) -> Result<(), String>;
        fn st_slot_f32(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            val: Self::F32,
        ) -> Result<(), String>;
        fn cp_async_slot_16b(
            &mut self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            window: Window16B<Self::U64, Self::U32>,
            source_mask: AsyncCopySourceMask<Self::Pred>,
        ) -> Result<(), String>;

        fn slot_addr_for_read(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            access_bytes: u32,
            access_align: u32,
        ) -> Result<Self::U32, String>;
        fn ld_slot_u16(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<Self::U16, String>;
        fn ld_slot_u32(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<Self::U32, String>;
        fn ld_slot_u32_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: Self::U32,
        ) -> Result<Self::U32, String>;
        fn ld_slot_u32x4(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<[Self::U32; 4], String>;
        fn ld_slot_u32x4_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: [Self::U32; 4],
        ) -> Result<[Self::U32; 4], String>;
        fn ld_slot_u32x4_emulated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<[Self::U32; 4], String>;
        fn ld_slot_u32x4_emulated_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: [Self::U32; 4],
        ) -> Result<[Self::U32; 4], String>;
        fn ld_slot_f32(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<Self::F32, String>;
        fn ld_slot_f32_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: Self::F32,
        ) -> Result<Self::F32, String>;
    }

    struct ResolvedSlotAddr<U32, Pred> {
        addr: U32,
        /// `None` when statically proven in-bounds (`Static` or
        /// `IterationDomainProven`). `Some(pred)` when `RuntimeRangeProof`:
        /// `pred == in_bounds_pred && (index < count)`.
        runtime_guard: Option<Pred>,
    }

    struct TrackedSlot {
        alloc: LocalTempAllocation,
        checked_out: bool,
        state: SlotLifecycleState,
        generation: u32,
        uncommitted_async_writes: bool,
        pending_async_groups: Vec<u64>,
    }

    const fn fence_scope_rank(scope: DerivedFenceScope) -> u8 {
        match scope {
            DerivedFenceScope::Subgroup => 0,
            DerivedFenceScope::Threadgroup => 1,
            DerivedFenceScope::Device => 2,
        }
    }

    const fn widen_fence_scope(a: DerivedFenceScope, b: DerivedFenceScope) -> DerivedFenceScope {
        if fence_scope_rank(a) >= fence_scope_rank(b) {
            a
        } else {
            b
        }
    }

    fn emit_hardware_fence<B: SimtBuilder + ?Sized>(builder: &B, scope: DerivedFenceScope) {
        match scope {
            DerivedFenceScope::Subgroup => builder.subgroup_barrier_shared(),
            DerivedFenceScope::Threadgroup => builder.barrier_shared(),
            DerivedFenceScope::Device => builder.barrier(),
        }
    }

    /// Validated launch storage, shared by prologue and dedicated lowering.
    pub(crate) struct KernelSmemStorage<T> {
        arena_base: Option<T>,
        total_smem_bytes: u32,
        slots: Vec<TrackedSlot>,
        id_to_slot: HashMap<String, u32>,
        planned_fences: HashMap<(u32, u32), DerivedFenceScope>,
    }

    fn overlaps(a: &LocalTempAllocation, b: &LocalTempAllocation) -> bool {
        a.byte_offset < b.byte_offset + b.byte_len && b.byte_offset < a.byte_offset + a.byte_len
    }

    impl<T: Copy> KernelSmemStorage<T> {
        /// Return the arena base if this planned storage contains a resolved
        /// slot at `byte_offset`.
        pub(crate) fn arena_base_if_slot_at(&self, byte_offset: u32) -> Option<T> {
            let base = self.arena_base?;
            self.slots
                .iter()
                .any(|s| s.alloc.byte_offset == byte_offset)
                .then_some(base)
        }

        /// Called at the collective exit of an operand pipeline. The last
        /// K-step barrier completes the reads, unless later async writes
        /// also needed draining, in which case all lanes must rendezvous.
        pub(crate) fn finish_staging<B: SimtBuilder<U32 = T>>(
            &mut self,
            builder: &B,
            inputs: &[&str],
            output: &str,
            edge: (u32, u32),
            drained_after_barrier: bool,
        ) -> Result<(), String> {
            let Some(&idx) = self.id_to_slot.get(output) else { return Ok(()) };
            let dst = &self.slots[idx as usize].alloc;
            let mut retire = Vec::new();
            for (i, slot) in self.slots.iter().enumerate() {
                if i == idx as usize || !overlaps(dst, &slot.alloc) {
                    continue;
                }
                if !inputs.contains(&slot.alloc.id.as_str())
                    || !matches!(slot.state, SlotLifecycleState::InFlight { .. })
                {
                    return Err(format!("unexpected alias '{}' at '{output}' handoff", slot.alloc.id));
                }
                retire.push(i);
            }
            if retire.is_empty() {
                return Ok(());
            }
            if self.planned_fences.get(&edge) != Some(&DerivedFenceScope::Threadgroup) {
                return Err(format!("missing CTA reuse fence {edge:?} for '{output}'"));
            }
            if drained_after_barrier {
                builder.barrier_shared();
            }
            for i in retire {
                self.slots[i].state = SlotLifecycleState::Reusable {
                    consumer_phase: edge.0,
                    ready_for_phase: edge.1,
                    synchronized: DerivedFenceScope::Threadgroup,
                };
            }
            Ok(())
        }

        pub(crate) fn slot_address<B: SimtBuilder<U32 = T>>(
            &mut self, builder: &B, id: &str,
        ) -> Result<T, String> {
            let idx = *self.id_to_slot.get(id)
                .ok_or_else(|| format!("missing physical slot '{id}'"))? as usize;
            let a = &self.slots[idx].alloc;
            let offset = a.byte_offset;
            let mut aliased = false;
            for other in &self.slots {
                if other.alloc.id == id || !overlaps(a, &other.alloc) {
                    continue;
                }
                aliased = true;
                match other.state {
                    SlotLifecycleState::Free if !other.checked_out => {}
                    SlotLifecycleState::Reusable { .. } => {}
                    _ => return Err(format!(
                        "slot '{id}' aliases '{}', requires a planned phase handoff",
                        other.alloc.id
                    )),
                }
            }
            if aliased {
                if self.slots[idx].checked_out {
                    return Err(format!("aliased slot '{id}' already claimed"));
                }
                self.slots[idx].state = SlotLifecycleState::InFlight { producer_phase: 0 };
            }
            let base = self.arena_base.ok_or("missing planned arena")?;
            self.slots[idx].checked_out = true;
            Ok(if offset == 0 { base } else { builder.add_u32(base, builder.const_u32(offset)) })
        }
    }

    /// Single solved shared-memory arena for one planned address space,
    /// constructed exclusively from `&LaunchLocalSmemLayout` and `&[DerivedFence]`.
    ///
    /// Emits at most ONE single backend shared-memory arena allocation (zero
    /// allocation-by-name shim), hands out opaque [`SlotHandle`]s, enforces the
    /// `Free -> InFlight -> Ready -> Consumed -> Reusable` lifecycle, and emits
    /// barriers strictly from planned [`DerivedFence`] phase edges.
    pub struct PlannedSmemArena<'a, B: SimtBuilder + ?Sized> {
        arena_id: u64,
        builder: &'a B,
        arena_base: Option<B::U32>,
        total_smem_bytes: u32,
        cta_threads_x: Option<u32>,
        slots: Vec<TrackedSlot>,
        id_to_slot: HashMap<String, u32>,
        planned_fences: HashMap<(u32, u32), DerivedFenceScope>,
        discharged_fences: HashSet<(u32, u32)>,
        sealed_producer_phases: HashSet<u32>,
        sealed_consumer_phases: HashSet<u32>,
        emitted_fence_count: usize,
        next_fragment_id: u32,
        next_async_group_id: u64,
        open_async_slots: HashSet<u32>,
        pending_async_groups: VecDeque<u64>,
        completed_async_groups: HashSet<u64>,
    }

    impl<'a, B: SimtBuilder + ?Sized> PlannedSmemArena<'a, B> {
        /// Resolve ONE single shared-memory arena from a solved
        /// [`LaunchLocalSmemLayout`] and its [`DerivedFence`] edges.
        pub fn from_layout(
            builder: &'a B,
            layout: &LaunchLocalSmemLayout,
            derived_fences: &[DerivedFence],
        ) -> Result<Self, String> {
            Ok(Self::bind_storage(builder, Self::allocate_storage(builder, layout, derived_fences)?))
        }

        pub(crate) fn allocate_storage(
            builder: &B,
            layout: &LaunchLocalSmemLayout,
            derived_fences: &[DerivedFence],
        ) -> Result<KernelSmemStorage<B::U32>, String> {
            let mut slots = Vec::with_capacity(layout.allocations.len());
            let mut id_to_slot = HashMap::with_capacity(layout.allocations.len());
            let mut max_align = 16u32;

            for alloc in &layout.allocations {
                // `ParticipantKind::LaneSsa` entries stay strictly in registers
                // (`byte_len == 0`, `align_bytes == 0`) and occupy no CTA-local SMEM.
                if alloc.participant == seismic_schedule::scratch::ParticipantKind::LaneSsa
                    && alloc.byte_len == 0
                {
                    continue;
                }
                if alloc.align_bytes == 0 || !alloc.align_bytes.is_power_of_two() {
                    return Err(format!(
                        "LaunchLocalSmemLayout slot '{}' has invalid alignment {} (must be non-zero power of two)",
                        alloc.id, alloc.align_bytes
                    ));
                }
                if alloc.byte_offset % alloc.align_bytes != 0 {
                    return Err(format!(
                        "LaunchLocalSmemLayout slot '{}' offset {} is not aligned to {} bytes",
                        alloc.id, alloc.byte_offset, alloc.align_bytes
                    ));
                }
                let end = alloc.byte_offset.checked_add(alloc.byte_len).ok_or_else(|| {
                    format!(
                        "LaunchLocalSmemLayout slot '{}' end overflow ({} + {})",
                        alloc.id, alloc.byte_offset, alloc.byte_len
                    )
                })?;
                if end > layout.total_smem_bytes {
                    return Err(format!(
                        "LaunchLocalSmemLayout slot '{}' [{}..{}) exceeds total_smem_bytes ({})",
                        alloc.id, alloc.byte_offset, end, layout.total_smem_bytes
                    ));
                }
                let slot_index = u32::try_from(slots.len()).map_err(|_| {
                    format!(
                        "LaunchLocalSmemLayout exceeds u32 slot count ({})",
                        slots.len()
                    )
                })?;
                if id_to_slot.insert(alloc.id.clone(), slot_index).is_some() {
                    return Err(format!(
                        "LaunchLocalSmemLayout contains duplicate slot id '{}'",
                        alloc.id
                    ));
                }
                max_align = max_align.max(alloc.align_bytes);
                slots.push(TrackedSlot {
                    alloc: alloc.clone(),
                    checked_out: false,
                    state: SlotLifecycleState::Free,
                    generation: 0,
                    uncommitted_async_writes: false,
                    pending_async_groups: Vec::new(),
                });
            }

            let mut planned_fences: HashMap<(u32, u32), DerivedFenceScope> =
                HashMap::with_capacity(derived_fences.len());
            for fence in derived_fences {
                planned_fences
                    .entry((fence.after_phase, fence.before_phase))
                    .and_modify(|s| *s = widen_fence_scope(*s, fence.scope))
                    .or_insert(fence.scope);
            }

            // Emit AT MOST ONE single arena allocation for the entire planned layout.
            // This is the SOLE authorized non-test caller of `SimtBuilder::shared_alloc`.
            let arena_base = if layout.total_smem_bytes > 0 {
                #[allow(deprecated)]
                Some(builder.shared_alloc(
                    "planned_smem_arena",
                    max_align,
                    layout.total_smem_bytes,
                ))
            } else {
                None
            };

            Ok(KernelSmemStorage {
                arena_base,
                total_smem_bytes: layout.total_smem_bytes,
                slots,
                id_to_slot,
                planned_fences,
            })
        }

        pub(crate) fn bind_storage(builder: &'a B, storage: KernelSmemStorage<B::U32>) -> Self {
            let KernelSmemStorage {
                arena_base, total_smem_bytes, slots, id_to_slot, planned_fences,
            } = storage;
            Self {
                arena_id: NEXT_ARENA_ID.fetch_add(1, Ordering::Relaxed),
                builder,
                arena_base,
                total_smem_bytes,
                cta_threads_x: None,
                slots,
                id_to_slot,
                planned_fences,
                discharged_fences: HashSet::new(),
                sealed_producer_phases: HashSet::new(),
                sealed_consumer_phases: HashSet::new(),
                emitted_fence_count: 0,
                next_fragment_id: 0,
                next_async_group_id: 1,
                open_async_slots: HashSet::new(),
                pending_async_groups: VecDeque::new(),
                completed_async_groups: HashSet::new(),
            }
        }

        /// Return storage only after its live slots have crossed the reuse
        /// edge. Unclaimed slots and prologue claims keep their ownership.
        pub(crate) fn retire(mut self) -> Result<KernelSmemStorage<B::U32>, String> {
            for slot in &mut self.slots {
                match slot.state {
                    SlotLifecycleState::Free => {}
                    SlotLifecycleState::Reusable { .. } => {
                        slot.state = SlotLifecycleState::Free;
                        slot.checked_out = false;
                    }
                    _ => return Err(format!("cannot retire active slot '{}'", slot.alloc.id)),
                }
            }
            Ok(KernelSmemStorage {
                arena_base: self.arena_base,
                total_smem_bytes: self.total_smem_bytes,
                slots: self.slots,
                id_to_slot: self.id_to_slot,
                planned_fences: self.planned_fences,
            })
        }

        /// Bind the launch CTA `threads_x` extent on this arena so
        /// [`PlannedSmemEmitter::cta_tid_x_domain`] can mint unforgeable
        /// `tid_x < cta_threads_x` domain inductions. Fails closed if `0`.
        pub fn with_cta_threads_x(mut self, cta_threads_x: u32) -> Result<Self, String> {
            if cta_threads_x == 0 {
                return Err("with_cta_threads_x requires cta_threads_x > 0".to_string());
            }
            self.cta_threads_x = Some(cta_threads_x);
            Ok(self)
        }

        /// Number of hardware fences emitted so far from planned [`DerivedFence`] edges.
        pub const fn emitted_fence_count(&self) -> usize {
            self.emitted_fence_count
        }

        /// Planned [`DerivedFence`] edges that have not yet been discharged.
        pub fn undischarged_fences(&self) -> Vec<(u32, u32, DerivedFenceScope)> {
            let mut out: Vec<(u32, u32, DerivedFenceScope)> = self
                .planned_fences
                .iter()
                .filter(|(edge, _)| !self.discharged_fences.contains(*edge))
                .map(|(&(after, before), &scope)| (after, before, scope))
                .collect();
            out.sort_by_key(|&(after, before, _)| (after, before));
            out
        }

        /// Wrap an opaque MMA operand-A fragment into a linear reusable [`FragmentHandle`].
        pub fn cache_fragment_a(
            &mut self,
            spec: MatrixAtomSpec,
            frag: B::MmaFrag,
        ) -> FragmentHandle<B::MmaFrag> {
            let id = self.next_fragment_id;
            self.next_fragment_id = self.next_fragment_id.saturating_add(1);
            FragmentHandle::new_operand_a(id, spec, frag)
        }

        /// Wrap an opaque MMA operand-B fragment into a linear reusable [`FragmentHandle`].
        pub fn cache_fragment_b(
            &mut self,
            spec: MatrixAtomSpec,
            frag: B::MmaFrag,
        ) -> FragmentHandle<B::MmaFrag> {
            let id = self.next_fragment_id;
            self.next_fragment_id = self.next_fragment_id.saturating_add(1);
            FragmentHandle::new_operand_b(id, spec, frag)
        }

        /// Wrap an opaque MMA accumulator into a linear [`FragmentHandle`].
        pub fn cache_fragment_acc(
            &mut self,
            spec: MatrixAtomSpec,
            acc: B::MmaAcc,
        ) -> FragmentHandle<B::MmaAcc> {
            let id = self.next_fragment_id;
            self.next_fragment_id = self.next_fragment_id.saturating_add(1);
            FragmentHandle::new_accumulator(id, spec, acc)
        }

        fn validate_slot(&self, slot: &SlotHandle) -> Result<&TrackedSlot, String> {
            if slot.arena_id != self.arena_id {
                return Err(format!(
                    "SlotHandle(index={}) belongs to arena {}, not arena {}",
                    slot.slot_index, slot.arena_id, self.arena_id
                ));
            }
            let tracked = self.slots.get(slot.slot_index as usize).ok_or_else(|| {
                format!(
                    "SlotHandle(index={}) out of bounds for arena with {} slots",
                    slot.slot_index,
                    self.slots.len()
                )
            })?;
            if tracked.alloc.byte_offset != slot.byte_offset
                || tracked.alloc.byte_len != slot.byte_len
                || tracked.alloc.align_bytes != slot.align_bytes
            {
                return Err(format!(
                    "SlotHandle(index={}) metadata mismatch against resolved LaunchLocalSmemLayout",
                    slot.slot_index
                ));
            }
            Ok(tracked)
        }

        fn validate_slot_mut(&mut self, slot: &SlotHandle) -> Result<&mut TrackedSlot, String> {
            if slot.arena_id != self.arena_id {
                return Err(format!(
                    "SlotHandle(index={}) belongs to arena {}, not arena {}",
                    slot.slot_index, slot.arena_id, self.arena_id
                ));
            }
            let count = self.slots.len();
            let tracked = self.slots.get_mut(slot.slot_index as usize).ok_or_else(|| {
                format!(
                    "SlotHandle(index={}) out of bounds for arena with {} slots",
                    slot.slot_index, count
                )
            })?;
            if tracked.alloc.byte_offset != slot.byte_offset
                || tracked.alloc.byte_len != slot.byte_len
                || tracked.alloc.align_bytes != slot.align_bytes
            {
                return Err(format!(
                    "SlotHandle(index={}) metadata mismatch against resolved LaunchLocalSmemLayout",
                    slot.slot_index
                ));
            }
            Ok(tracked)
        }

        fn validate_read_token(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
        ) -> Result<&TrackedSlot, String> {
            let tracked = self.validate_slot(slot)?;
            if token.arena_id != self.arena_id {
                return Err(format!(
                    "PhaseToken belongs to arena {}, not arena {}",
                    token.arena_id, self.arena_id
                ));
            }
            if token.slot_index != slot.slot_index {
                return Err(format!(
                    "PhaseToken(slot={}) does not match SlotHandle(slot={})",
                    token.slot_index, slot.slot_index
                ));
            }
            if token.generation != tracked.generation {
                return Err(format!(
                    "stale PhaseToken(gen={}) for slot '{}' (current gen={})",
                    token.generation, tracked.alloc.id, tracked.generation
                ));
            }
            match tracked.state {
                SlotLifecycleState::Ready {
                    ready_phase, scope, ..
                } if token.phase_id == ready_phase && token.scope == scope => Ok(tracked),
                other => Err(format!(
                    "cannot read slot '{}' in state {:?}; requires Ready with matching PhaseToken",
                    tracked.alloc.id, other
                )),
            }
        }

        fn compute_slot_addr(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<B::U32, B::Pred>,
            access_bytes: u32,
            access_align: u32,
        ) -> Result<ResolvedSlotAddr<B::U32, B::Pred>, String> {
            let base = self.arena_base.ok_or_else(|| {
                format!(
                    "cannot address SlotHandle(index={}) in zero-byte PlannedSmemArena",
                    slot.slot_index
                )
            })?;
            if access_bytes == 0 {
                return Err(format!(
                    "invalid zero-byte access on SlotHandle(index={})",
                    slot.slot_index
                ));
            }
            if access_align == 0 || !access_align.is_power_of_two() {
                return Err(format!(
                    "invalid access alignment {} on SlotHandle(index={}) (must be power of two)",
                    access_align, slot.slot_index
                ));
            }
            if slot.align_bytes < access_align {
                return Err(format!(
                    "SlotHandle(index={}) alignment {} is smaller than required access alignment {}",
                    slot.slot_index, slot.align_bytes, access_align
                ));
            }

            let slot_base = if slot.byte_offset == 0 {
                base
            } else {
                self.builder
                    .add_u32(base, self.builder.const_u32(slot.byte_offset))
            };

            match offset {
                SlotOffset::Static { byte_offset } => {
                    if byte_offset % access_align != 0 {
                        return Err(format!(
                            "misaligned static offset {} on SlotHandle(index={}); requires {}-byte alignment",
                            byte_offset, slot.slot_index, access_align
                        ));
                    }
                    let end = byte_offset.checked_add(access_bytes).ok_or_else(|| {
                        format!(
                            "static offset overflow ({} + {}) on SlotHandle(index={})",
                            byte_offset, access_bytes, slot.slot_index
                        )
                    })?;
                    if end > slot.byte_len {
                        return Err(format!(
                            "out-of-bounds static access [{}..{}) on SlotHandle(index={}) of byte_len {}",
                            byte_offset, end, slot.slot_index, slot.byte_len
                        ));
                    }
                    let addr = if byte_offset == 0 {
                        slot_base
                    } else {
                        self.builder
                            .add_u32(slot_base, self.builder.const_u32(byte_offset))
                    };
                    Ok(ResolvedSlotAddr {
                        addr,
                        runtime_guard: None,
                    })
                }
                SlotOffset::BoundedDynamic {
                    base_byte_offset,
                    bounded_index,
                    stride_bytes,
                    count,
                } => {
                    if count == 0 {
                        return Err(format!(
                            "dynamic SlotOffset on SlotHandle(index={}) requires count > 0",
                            slot.slot_index
                        ));
                    }
                    if base_byte_offset % access_align != 0 {
                        return Err(format!(
                            "misaligned dynamic base_byte_offset {} on SlotHandle(index={}); requires {}-byte alignment",
                            base_byte_offset, slot.slot_index, access_align
                        ));
                    }
                    if stride_bytes % access_align != 0 {
                        return Err(format!(
                            "misaligned dynamic stride_bytes {} on SlotHandle(index={}); requires {}-byte alignment",
                            stride_bytes, slot.slot_index, access_align
                        ));
                    }
                    let max_idx = count - 1;
                    let max_scaled = max_idx.checked_mul(stride_bytes).ok_or_else(|| {
                        format!(
                            "dynamic offset span overflow ({} * {}) on SlotHandle(index={})",
                            max_idx, stride_bytes, slot.slot_index
                        )
                    })?;
                    let max_start = base_byte_offset.checked_add(max_scaled).ok_or_else(|| {
                        format!(
                            "dynamic offset base overflow ({} + {}) on SlotHandle(index={})",
                            base_byte_offset, max_scaled, slot.slot_index
                        )
                    })?;
                    let max_end = max_start.checked_add(access_bytes).ok_or_else(|| {
                        format!(
                            "dynamic offset end overflow ({} + {}) on SlotHandle(index={})",
                            max_start, access_bytes, slot.slot_index
                        )
                    })?;
                    if max_end > slot.byte_len {
                        return Err(format!(
                            "out-of-bounds dynamic access max end {} on SlotHandle(index={}) of byte_len {}",
                            max_end, slot.slot_index, slot.byte_len
                        ));
                    }
                    let index = bounded_index.index;
                    let runtime_guard = match bounded_index.proof {
                        IndexBoundsProof::IterationDomainProven {
                            arena_id,
                            domain_extent,
                        } => {
                            if arena_id != self.arena_id {
                                return Err(format!(
                                    "DomainInduction belongs to arena {arena_id}, not arena {}",
                                    self.arena_id
                                ));
                            }
                            if domain_extent == 0 || domain_extent > count {
                                return Err(format!(
                                    "IterationDomainProven domain_extent ({domain_extent}) on SlotHandle(index={}) must satisfy 1 <= domain_extent <= count ({count})",
                                    slot.slot_index
                                ));
                            }
                            None
                        }
                        IndexBoundsProof::RuntimeRangeProof { in_bounds_pred } => {
                            let in_range = self.builder.cmp_u32(
                                SimtCmp::Lt,
                                index,
                                self.builder.const_u32(count),
                            );
                            Some(self.builder.and_pred(in_bounds_pred, in_range))
                        }
                    };
                    // NEVER clamp `index` to `count - 1`: clamping silently
                    // aliases out-of-bounds lanes onto the last valid word.
                    let scaled = if stride_bytes == 0 {
                        self.builder.const_u32(0)
                    } else if stride_bytes == 1 {
                        index
                    } else {
                        self.builder
                            .mul_u32(index, self.builder.const_u32(stride_bytes))
                    };
                    let with_base = if base_byte_offset == 0 {
                        slot_base
                    } else {
                        self.builder
                            .add_u32(slot_base, self.builder.const_u32(base_byte_offset))
                    };
                    Ok(ResolvedSlotAddr {
                        addr: self.builder.add_u32(with_base, scaled),
                        runtime_guard,
                    })
                }
            }
        }

        fn ensure_slot_async_writes_complete(&self, tracked: &TrackedSlot) -> Result<(), String> {
            if tracked.uncommitted_async_writes {
                return Err(format!(
                    "slot '{}' has uncommitted cp_async_slot_16b writes; call commit_async_group and wait_async_group before handoff",
                    tracked.alloc.id
                ));
            }
            let incomplete: Vec<u64> = tracked
                .pending_async_groups
                .iter()
                .copied()
                .filter(|gid| !self.completed_async_groups.contains(gid))
                .collect();
            if !incomplete.is_empty() {
                return Err(format!(
                    "slot '{}' still has incomplete async copy group(s) {:?}; drain them via wait_async_group before publishing Ready",
                    tracked.alloc.id, incomplete
                ));
            }
            Ok(())
        }

        fn require_undischarged_planned_edge(
            &self,
            after_phase: u32,
            before_phase: u32,
        ) -> Result<DerivedFenceScope, String> {
            let scope = self
                .planned_fences
                .get(&(after_phase, before_phase))
                .copied()
                .ok_or_else(|| {
                    format!(
                        "missing planned DerivedFence edge ({after_phase} -> {before_phase}); \
                         refusing to silently mint a synchronization token without a planned barrier"
                    )
                })?;
            if self.discharged_fences.contains(&(after_phase, before_phase)) {
                return Err(format!(
                    "planned DerivedFence edge ({after_phase} -> {before_phase}) was already discharged; \
                     use structured phase-level handoff_phase / handoff_reuse for multi-slot phases"
                ));
            }
            Ok(scope)
        }

        /// Several groups may finish reading at different phases and share
        /// one physical backedge barrier. Each group still needs its own
        /// planned edge to the same successor, with the same fence scope.
        pub(crate) fn handoff_reuse_groups(
            &mut self,
            groups: &[(u32, &[&SlotHandle])],
            next_producer_phase: u32,
        ) -> Result<Vec<PhaseToken>, String> {
            let Some(&(first, _)) = groups.first() else {
                return Err("reuse requires a consumer phase".to_string());
            };
            let mut seen = HashSet::new();
            let scope = self.require_undischarged_planned_edge(first, next_producer_phase)?;
            for &(consumer_phase, slots) in groups {
                if slots.is_empty() {
                    return Err(format!(
                        "handoff_reuse({consumer_phase} -> {next_producer_phase}) requires at least one slot"
                    ));
                }
                if next_producer_phase < consumer_phase {
                    return Err(format!(
                        "next_producer_phase ({next_producer_phase}) precedes consumer_phase ({consumer_phase})"
                    ));
                }
                // Reject if ANY slot in the arena is still Ready (actively being read) in `consumer_phase`.
                for other in &self.slots {
                    if matches!(
                        other.state,
                        SlotLifecycleState::Ready { ready_phase, .. } if ready_phase == consumer_phase
                    ) {
                        return Err(format!(
                            "cannot emit reuse handoff ({consumer_phase} -> {next_producer_phase}) while slot '{}' is still Ready in phase {consumer_phase}; call mark_consumed on all slots in the phase first",
                            other.alloc.id
                        ));
                    }
                }
                for &slot in slots {
                    if !seen.insert(slot.slot_index) {
                        return Err(format!(
                            "duplicate SlotHandle(index={}) in handoff_reuse({consumer_phase} -> {next_producer_phase})",
                            slot.slot_index
                        ));
                    }
                    let tracked = self.validate_slot(slot)?;
                    match tracked.state {
                        SlotLifecycleState::Consumed { consumer_phase: c } if c == consumer_phase => {}
                        other => {
                            return Err(format!(
                                "slot '{}' is in state {:?}; handoff_reuse({consumer_phase} -> {next_producer_phase}) requires Consumed {{ consumer_phase: {consumer_phase} }}",
                                tracked.alloc.id, other
                            ));
                        }
                    }
                }

                if self.require_undischarged_planned_edge(consumer_phase, next_producer_phase)? != scope {
                    return Err("cannot join reuse edges with different fence scopes".to_string());
                }
            }
            self.emit_and_record_fence(first, next_producer_phase, scope);
            for &(consumer_phase, _) in groups {
                self.discharged_fences.insert((consumer_phase, next_producer_phase));
                self.sealed_consumer_phases.insert(consumer_phase);
            }

            let arena_id = self.arena_id;
            let mut tokens = Vec::with_capacity(seen.len());
            for (consumer_phase, slot) in groups.iter()
                .flat_map(|&(phase, slots)| slots.iter().map(move |&slot| (phase, slot)))
            {
                let tracked = self.validate_slot_mut(slot)?;
                tracked.generation = tracked.generation.saturating_add(1);
                tracked.state = SlotLifecycleState::Reusable {
                    consumer_phase,
                    ready_for_phase: next_producer_phase,
                    synchronized: scope,
                };
                tokens.push(PhaseToken {
                    arena_id,
                    slot_index: slot.slot_index,
                    generation: tracked.generation,
                    phase_id: next_producer_phase,
                    scope,
                });
            }
            Ok(tokens)
        }

        fn emit_and_record_fence(
            &mut self,
            after_phase: u32,
            before_phase: u32,
            scope: DerivedFenceScope,
        ) {
            let inserted = self.discharged_fences.insert((after_phase, before_phase));
            debug_assert!(inserted, "edge must be validated undischarged before emission");
            emit_hardware_fence(self.builder, scope);
            // Only a barrier emitted *after* a slot retires can widen
            // its release. A previously discharged edge cannot do so.
            if scope != DerivedFenceScope::Subgroup {
                for slot in &mut self.slots {
                    if let SlotLifecycleState::Reusable { synchronized, .. } = &mut slot.state {
                        *synchronized = widen_fence_scope(*synchronized, scope);
                    }
                }
            }
            self.emitted_fence_count += 1;
        }
    }

    impl<'a, B: SimtBuilder + ?Sized> PlannedSmemEmitter for PlannedSmemArena<'a, B> {
        type U16 = B::U16;
        type U32 = B::U32;
        type F32 = B::F32;
        type U64 = B::U64;
        type Pred = B::Pred;

        fn total_smem_bytes(&self) -> u32 {
            self.total_smem_bytes
        }

        fn slot_count(&self) -> usize {
            self.slots.len()
        }

        fn take_slot(&mut self, slot_index: u32) -> Result<SlotHandle, String> {
            let count = self.slots.len();
            let tracked = self.slots.get_mut(slot_index as usize).ok_or_else(|| {
                format!("slot index {slot_index} out of bounds (arena has {count} slots)")
            })?;
            if tracked.checked_out {
                return Err(format!(
                    "slot '{}' (index {slot_index}) has already been checked out",
                    tracked.alloc.id
                ));
            }
            tracked.checked_out = true;
            Ok(SlotHandle::from_allocation(
                self.arena_id,
                slot_index,
                &tracked.alloc,
            ))
        }

        fn take_slot_by_id(&mut self, id: &str) -> Result<SlotHandle, String> {
            let &slot_index = self
                .id_to_slot
                .get(id)
                .ok_or_else(|| format!("unknown planned SMEM slot id '{id}'"))?;
            self.take_slot(slot_index)
        }

        fn slot_state(&self, slot: &SlotHandle) -> Result<SlotLifecycleState, String> {
            Ok(self.validate_slot(slot)?.state)
        }

        fn begin_write(&mut self, slot: &SlotHandle, producer_phase: u32) -> Result<(), String> {
            if self.sealed_producer_phases.contains(&producer_phase) {
                return Err(format!(
                    "cannot begin write in producer_phase {producer_phase}: phase was already sealed by a discharged handoff barrier"
                ));
            }
            // Validate handle and ensure every overlapping byte-range slot is
            // strictly Free or Reusable at `ready_for_phase <= producer_phase`
            // (forbidding overwrites over InFlight, WriteComplete, Ready,
            // Consumed, or not-yet-reusable aliased storage).
            let (slot_idx, slot_start, slot_end, slot_id) = {
                let tracked = self.validate_slot(slot)?;
                (
                    slot.slot_index as usize,
                    tracked.alloc.byte_offset,
                    tracked.alloc.byte_offset + tracked.alloc.byte_len,
                    tracked.alloc.id.clone(),
                )
            };
            for (other_idx, other) in self.slots.iter().enumerate() {
                if other_idx == slot_idx {
                    continue;
                }
                let other_start = other.alloc.byte_offset;
                let other_end = other_start + other.alloc.byte_len;
                let overlaps = slot_start < other_end && other_start < slot_end;
                if !overlaps {
                    continue;
                }
                let alias_safe = match other.state {
                    SlotLifecycleState::Free => true,
                    SlotLifecycleState::Reusable { consumer_phase, ready_for_phase, synchronized } => {
                        // A later write may be delayed beyond the planned
                        // phase, but must still cross every stronger release
                        // that became due since this slot was consumed.
                        producer_phase >= ready_for_phase
                            && self.planned_fences.iter().all(|(&(after, before), &required)| {
                                after != consumer_phase || before <= consumer_phase
                                    || before > producer_phase
                                    || fence_scope_rank(synchronized) >= fence_scope_rank(required)
                            })
                    }
                    SlotLifecycleState::InFlight { .. }
                    | SlotLifecycleState::WriteComplete { .. }
                    | SlotLifecycleState::Ready { .. }
                    | SlotLifecycleState::Consumed { .. } => false,
                };
                if !alias_safe {
                    return Err(format!(
                        "cannot begin write to slot '{}' [{}..{}) at phase {} while overlapping slot '{}' [{}..{}) is {:?}",
                        slot_id,
                        slot_start,
                        slot_end,
                        producer_phase,
                        other.alloc.id,
                        other_start,
                        other_end,
                        other.state
                    ));
                }
            }

            let tracked = self.validate_slot_mut(slot)?;
            match tracked.state {
                SlotLifecycleState::Free => {
                    tracked.state = SlotLifecycleState::InFlight { producer_phase };
                    tracked.uncommitted_async_writes = false;
                    tracked.pending_async_groups.clear();
                    Ok(())
                }
                SlotLifecycleState::Reusable { ready_for_phase, .. } => {
                    if producer_phase < ready_for_phase {
                        return Err(format!(
                            "cannot reuse slot '{}' at phase {} before reusable phase {}",
                            tracked.alloc.id, producer_phase, ready_for_phase
                        ));
                    }
                    tracked.state = SlotLifecycleState::InFlight { producer_phase };
                    tracked.uncommitted_async_writes = false;
                    tracked.pending_async_groups.clear();
                    Ok(())
                }
                other => Err(format!(
                    "cannot begin write on slot '{}' in state {:?}; requires Free or Reusable",
                    tracked.alloc.id, other
                )),
            }
        }

        fn finish_write(&mut self, slot: &SlotHandle) -> Result<(), String> {
            let tracked = self.validate_slot_mut(slot)?;
            if tracked.uncommitted_async_writes {
                return Err(format!(
                    "cannot finish write on slot '{}' while cp_async_slot_16b writes remain uncommitted; call commit_async_group first",
                    tracked.alloc.id
                ));
            }
            match tracked.state {
                SlotLifecycleState::InFlight { producer_phase } => {
                    tracked.state = SlotLifecycleState::WriteComplete { producer_phase };
                    Ok(())
                }
                other => Err(format!(
                    "cannot finish write on slot '{}' in state {:?}; requires InFlight",
                    tracked.alloc.id, other
                )),
            }
        }

        fn handoff_phase(
            &mut self,
            slots: &[&SlotHandle],
            producer_phase: u32,
            consumer_phase: u32,
        ) -> Result<Vec<PhaseToken>, String> {
            if slots.is_empty() {
                return Err(format!(
                    "handoff_phase({producer_phase} -> {consumer_phase}) requires at least one slot"
                ));
            }
            if consumer_phase < producer_phase {
                return Err(format!(
                    "consumer_phase ({consumer_phase}) precedes producer_phase ({producer_phase})"
                ));
            }
            if self.sealed_consumer_phases.contains(&consumer_phase) {
                return Err(format!(
                    "cannot hand off into consumer_phase {consumer_phase}: phase was already retired by a reuse handoff"
                ));
            }

            // Reject if ANY slot in the arena is still actively being written in `producer_phase`.
            for other in &self.slots {
                if matches!(
                    other.state,
                    SlotLifecycleState::InFlight { producer_phase: p } if p == producer_phase
                ) {
                    return Err(format!(
                        "cannot hand off producer_phase {producer_phase} -> {consumer_phase} while slot '{}' is still InFlight in phase {producer_phase}; call finish_write on all slots in the phase first",
                        other.alloc.id
                    ));
                }
            }

            // Validate every requested slot handle is unique and in WriteComplete { producer_phase }.
            let mut seen = HashSet::with_capacity(slots.len());
            for &slot in slots {
                if !seen.insert(slot.slot_index) {
                    return Err(format!(
                        "duplicate SlotHandle(index={}) in handoff_phase({producer_phase} -> {consumer_phase})",
                        slot.slot_index
                    ));
                }
                let tracked = self.validate_slot(slot)?;
                match tracked.state {
                    SlotLifecycleState::WriteComplete { producer_phase: p }
                        if p == producer_phase => {}
                    other => {
                        return Err(format!(
                            "slot '{}' is in state {:?}; handoff_phase({producer_phase} -> {consumer_phase}) requires WriteComplete {{ producer_phase: {producer_phase} }}",
                            tracked.alloc.id, other
                        ));
                    }
                }
                self.ensure_slot_async_writes_complete(tracked)?;
            }

            let scope = self.require_undischarged_planned_edge(producer_phase, consumer_phase)?;
            self.emit_and_record_fence(producer_phase, consumer_phase, scope);
            self.sealed_producer_phases.insert(producer_phase);

            let arena_id = self.arena_id;
            let mut tokens = Vec::with_capacity(slots.len());
            for &slot in slots {
                let tracked = self.validate_slot_mut(slot)?;
                tracked.pending_async_groups.clear();
                tracked.state = SlotLifecycleState::Ready {
                    producer_phase,
                    ready_phase: consumer_phase,
                    scope,
                };
                tokens.push(PhaseToken {
                    arena_id,
                    slot_index: slot.slot_index,
                    generation: tracked.generation,
                    phase_id: consumer_phase,
                    scope,
                });
            }
            Ok(tokens)
        }

        fn complete_write(
            &mut self,
            slot: &SlotHandle,
            consumer_phase: u32,
        ) -> Result<PhaseToken, String> {
            let producer_phase = {
                let tracked = self.validate_slot(slot)?;
                self.ensure_slot_async_writes_complete(tracked)?;
                match tracked.state {
                    SlotLifecycleState::InFlight { producer_phase } => producer_phase,
                    other => {
                        return Err(format!(
                            "cannot complete write on slot index {} in state {:?}; requires InFlight",
                            slot.slot_index, other
                        ));
                    }
                }
            };
            if consumer_phase < producer_phase {
                return Err(format!(
                    "consumer_phase ({consumer_phase}) precedes producer_phase ({producer_phase}) on slot index {}",
                    slot.slot_index
                ));
            }
            if self.sealed_consumer_phases.contains(&consumer_phase) {
                return Err(format!(
                    "cannot hand off into consumer_phase {consumer_phase}: phase was already retired by a reuse handoff"
                ));
            }
            // Refuse single-slot complete_write when any sibling slot shares `producer_phase`
            // so callers must use structured `finish_write` + `handoff_phase`.
            for (idx, other) in self.slots.iter().enumerate() {
                if idx == slot.slot_index as usize {
                    continue;
                }
                if matches!(
                    other.state,
                    SlotLifecycleState::InFlight { producer_phase: p }
                        | SlotLifecycleState::WriteComplete { producer_phase: p }
                        if p == producer_phase
                ) {
                    return Err(format!(
                        "cannot complete single-slot write for slot index {} in phase {producer_phase} while sibling slot '{}' is {:?}; use finish_write + handoff_phase",
                        slot.slot_index, other.alloc.id, other.state
                    ));
                }
            }
            let scope = self.require_undischarged_planned_edge(producer_phase, consumer_phase)?;
            self.emit_and_record_fence(producer_phase, consumer_phase, scope);
            self.sealed_producer_phases.insert(producer_phase);

            let arena_id = self.arena_id;
            let tracked = self.validate_slot_mut(slot)?;
            tracked.pending_async_groups.clear();
            tracked.state = SlotLifecycleState::Ready {
                producer_phase,
                ready_phase: consumer_phase,
                scope,
            };
            Ok(PhaseToken {
                arena_id,
                slot_index: slot.slot_index,
                generation: tracked.generation,
                phase_id: consumer_phase,
                scope,
            })
        }

        fn mark_consumed(&mut self, slot: &SlotHandle, token: PhaseToken) -> Result<(), String> {
            let consumer_phase = {
                let _ = self.validate_read_token(slot, &token)?;
                token.phase_id
            };
            let tracked = self.validate_slot_mut(slot)?;
            tracked.state = SlotLifecycleState::Consumed { consumer_phase };
            Ok(())
        }

        fn handoff_reuse(
            &mut self,
            slots: &[&SlotHandle],
            consumer_phase: u32,
            next_producer_phase: u32,
        ) -> Result<Vec<PhaseToken>, String> {
            self.handoff_reuse_groups(&[(consumer_phase, slots)], next_producer_phase)
        }

        fn mark_reusable(
            &mut self,
            slot: &SlotHandle,
            next_producer_phase: u32,
        ) -> Result<PhaseToken, String> {
            let consumer_phase = match self.validate_slot(slot)?.state {
                SlotLifecycleState::Consumed { consumer_phase } => consumer_phase,
                other => {
                    return Err(format!(
                        "cannot mark slot index {} reusable in state {:?}; requires Consumed",
                        slot.slot_index, other
                    ));
                }
            };
            let mut tokens = self.handoff_reuse(&[slot], consumer_phase, next_producer_phase)?;
            Ok(tokens
                .pop()
                .expect("handoff_reuse with 1 slot returns 1 token"))
        }

        fn emit_planned_fence(
            &mut self,
            after_phase: u32,
            before_phase: u32,
        ) -> Result<DerivedFenceScope, String> {
            for other in &self.slots {
                if matches!(
                    other.state,
                    SlotLifecycleState::InFlight { producer_phase } if producer_phase == after_phase
                ) {
                    return Err(format!(
                        "cannot emit planned fence ({after_phase} -> {before_phase}) while slot '{}' is still InFlight in phase {after_phase}",
                        other.alloc.id
                    ));
                }
                if matches!(
                    other.state,
                    SlotLifecycleState::WriteComplete { producer_phase } if producer_phase == after_phase
                ) {
                    self.ensure_slot_async_writes_complete(other)?;
                }
            }
            let scope = self.require_undischarged_planned_edge(after_phase, before_phase)?;
            self.emit_and_record_fence(after_phase, before_phase, scope);
            self.sealed_producer_phases.insert(after_phase);
            Ok(scope)
        }

        fn commit_async_group(&mut self) -> Result<AsyncGroupToken, String> {
            if self.open_async_slots.is_empty() {
                return Err(
                    "cannot commit_async_group with no issued cp_async_slot_16b writes".to_string(),
                );
            }
            self.builder.cp_async_commit()?;
            let group_id = self.next_async_group_id;
            self.next_async_group_id = self.next_async_group_id.saturating_add(1);
            self.pending_async_groups.push_back(group_id);
            for slot_idx in self.open_async_slots.drain() {
                let tracked = &mut self.slots[slot_idx as usize];
                tracked.uncommitted_async_writes = false;
                tracked.pending_async_groups.push(group_id);
            }
            Ok(AsyncGroupToken {
                arena_id: self.arena_id,
                group_id,
            })
        }

        fn wait_async_group(&mut self, remaining_groups: u32) -> Result<Vec<u64>, String> {
            self.builder.cp_async_wait_group(remaining_groups)?;
            let keep = remaining_groups as usize;
            let mut completed = Vec::new();
            while self.pending_async_groups.len() > keep {
                if let Some(gid) = self.pending_async_groups.pop_front() {
                    self.completed_async_groups.insert(gid);
                    completed.push(gid);
                }
            }
            Ok(completed)
        }

        fn is_async_group_complete(&self, token: &AsyncGroupToken) -> Result<bool, String> {
            if token.arena_id != self.arena_id {
                return Err(format!(
                    "AsyncGroupToken(group={}) belongs to arena {}, not arena {}",
                    token.group_id, token.arena_id, self.arena_id
                ));
            }
            Ok(self.completed_async_groups.contains(&token.group_id))
        }

        fn pending_async_group_count(&self) -> usize {
            self.pending_async_groups.len()
        }

        fn for_bounded_domain<F>(
            &mut self,
            domain_extent: u32,
            unroll: Option<u32>,
            body: F,
        ) -> Result<(), String>
        where
            F: FnOnce(&mut Self, DomainInduction<Self::U32>) -> Result<(), String>,
        {
            if domain_extent == 0 {
                return Err("for_bounded_domain requires domain_extent > 0".to_string());
            }
            let builder = self.builder;
            let arena_id = self.arena_id;
            let init = builder.const_u32(0);
            let limit = builder.const_u32(domain_extent);
            let step = builder.const_u32(1);
            builder.for_loop_u32(init, limit, step, unroll, move |_b, iv| {
                body(
                    self,
                    DomainInduction {
                        arena_id,
                        index: iv,
                        domain_extent,
                    },
                )
            })
        }

        fn cta_tid_x_domain(&self) -> Result<DomainInduction<Self::U32>, String> {
            let cta_threads_x = self.cta_threads_x.ok_or_else(|| {
                "cta_tid_x_domain requires PlannedSmemArena::with_cta_threads_x to bind the launch CTA thread extent".to_string()
            })?;
            Ok(DomainInduction {
                arena_id: self.arena_id,
                index: self.builder.tid_x(),
                domain_extent: cta_threads_x,
            })
        }

        fn const_domain_index(
            &self,
            value: u32,
            domain_extent: u32,
        ) -> Result<DomainInduction<Self::U32>, String> {
            if domain_extent == 0 || value >= domain_extent {
                return Err(format!(
                    "const_domain_index({value}, {domain_extent}) rejected: requires value < domain_extent and domain_extent > 0"
                ));
            }
            Ok(DomainInduction {
                arena_id: self.arena_id,
                index: self.builder.const_u32(value),
                domain_extent,
            })
        }

        fn supports_native_ld_shared_u32x4(&self) -> bool {
            self.builder.supports_native_ld_shared_u32x4()
        }

        fn slot_addr_for_write(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            access_bytes: u32,
            access_align: u32,
        ) -> Result<Self::U32, String> {
            let tracked = self.validate_slot(slot)?;
            if !matches!(tracked.state, SlotLifecycleState::InFlight { .. }) {
                return Err(format!(
                    "cannot write slot '{}' in state {:?}; requires InFlight",
                    tracked.alloc.id, tracked.state
                ));
            }
            let resolved = self.compute_slot_addr(slot, offset, access_bytes, access_align)?;
            if resolved.runtime_guard.is_some() {
                return Err(format!(
                    "cannot materialize raw unguarded write address for RuntimeRangeProof offset on SlotHandle(index={}); use predicated st_slot_* / cp_async_slot_16b or IterationDomainProven",
                    slot.slot_index
                ));
            }
            Ok(resolved.addr)
        }

        fn st_slot_u16(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            val: Self::U16,
        ) -> Result<(), String> {
            let tracked = self.validate_slot(slot)?;
            if !matches!(tracked.state, SlotLifecycleState::InFlight { .. }) {
                return Err(format!(
                    "cannot write slot '{}' in state {:?}; requires InFlight",
                    tracked.alloc.id, tracked.state
                ));
            }
            let resolved = self.compute_slot_addr(slot, offset, 2, 2)?;
            match resolved.runtime_guard {
                None => self.builder.st_shared_u16(resolved.addr, val),
                Some(guard) => {
                    let addr = resolved.addr;
                    self.builder
                        .if_else(guard, |b| b.st_shared_u16(addr, val), |_| Ok(()))
                }
            }
        }

        fn st_slot_u32(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            val: Self::U32,
        ) -> Result<(), String> {
            let tracked = self.validate_slot(slot)?;
            if !matches!(tracked.state, SlotLifecycleState::InFlight { .. }) {
                return Err(format!(
                    "cannot write slot '{}' in state {:?}; requires InFlight",
                    tracked.alloc.id, tracked.state
                ));
            }
            let resolved = self.compute_slot_addr(slot, offset, 4, 4)?;
            match resolved.runtime_guard {
                None => {
                    self.builder.st_shared_u32(resolved.addr, val);
                    Ok(())
                }
                Some(guard) => {
                    let addr = resolved.addr;
                    self.builder.if_else(
                        guard,
                        |b| {
                            b.st_shared_u32(addr, val);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                }
            }
        }

        fn st_slot_f32(
            &self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            val: Self::F32,
        ) -> Result<(), String> {
            let tracked = self.validate_slot(slot)?;
            if !matches!(tracked.state, SlotLifecycleState::InFlight { .. }) {
                return Err(format!(
                    "cannot write slot '{}' in state {:?}; requires InFlight",
                    tracked.alloc.id, tracked.state
                ));
            }
            let resolved = self.compute_slot_addr(slot, offset, 4, 4)?;
            match resolved.runtime_guard {
                None => {
                    self.builder.st_shared_f32(resolved.addr, val);
                    Ok(())
                }
                Some(guard) => {
                    let addr = resolved.addr;
                    self.builder.if_else(
                        guard,
                        |b| {
                            b.st_shared_f32(addr, val);
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                }
            }
        }

        fn cp_async_slot_16b(
            &mut self,
            slot: &SlotHandle,
            offset: SlotOffset<Self::U32, Self::Pred>,
            window: Window16B<Self::U64, Self::U32>,
            source_mask: AsyncCopySourceMask<Self::Pred>,
        ) -> Result<(), String> {
            {
                let tracked = self.validate_slot(slot)?;
                if !matches!(tracked.state, SlotLifecycleState::InFlight { .. }) {
                    return Err(format!(
                        "cannot issue cp_async_slot_16b on slot '{}' in state {:?}; requires InFlight",
                        tracked.alloc.id, tracked.state
                    ));
                }
            }
            let resolved = self.compute_slot_addr(slot, offset, 16, 16)?;
            let src_pred = match source_mask {
                AsyncCopySourceMask::Unconditional => self.builder.const_pred(true),
                AsyncCopySourceMask::ZeroFillOwnedDestWhenFalse { src_in_bounds } => src_in_bounds,
            };
            // On PTX, `cp.async` with `pred = false` zero-fills the destination!
            // When `runtime_guard` is `Some(dest_in_bounds)` (out-of-domain
            // destination possible), skip `cp.async` completely via `if_else`
            // so unowned/out-of-domain addresses are NEVER zero-filled.
            match resolved.runtime_guard {
                None => self.builder.cp_async_g2s_16b(resolved.addr, window, src_pred)?,
                Some(dest_in_bounds) => {
                    let addr = resolved.addr;
                    self.builder.if_else(
                        dest_in_bounds,
                        |b| b.cp_async_g2s_16b(addr, window, src_pred),
                        |_| Ok(()),
                    )?;
                }
            }
            let tracked = self.validate_slot_mut(slot)?;
            tracked.uncommitted_async_writes = true;
            self.open_async_slots.insert(slot.slot_index);
            Ok(())
        }

        fn slot_addr_for_read(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            access_bytes: u32,
            access_align: u32,
        ) -> Result<Self::U32, String> {
            let _ = self.validate_read_token(slot, token)?;
            let resolved = self.compute_slot_addr(slot, offset, access_bytes, access_align)?;
            if resolved.runtime_guard.is_some() {
                return Err(format!(
                    "cannot materialize raw unguarded read address for RuntimeRangeProof offset on SlotHandle(index={}); use ld_slot_*_predicated or IterationDomainProven",
                    slot.slot_index
                ));
            }
            Ok(resolved.addr)
        }

        fn ld_slot_u16(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<Self::U16, String> {
            let addr = self.slot_addr_for_read(slot, token, offset, 2, 2)?;
            self.builder.ld_shared_u16(addr)
        }

        fn ld_slot_u32(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<Self::U32, String> {
            let addr = self.slot_addr_for_read(slot, token, offset, 4, 4)?;
            Ok(self.builder.ld_shared_u32(addr))
        }

        fn ld_slot_u32_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: Self::U32,
        ) -> Result<Self::U32, String> {
            let _ = self.validate_read_token(slot, token)?;
            let resolved = self.compute_slot_addr(slot, offset, 4, 4)?;
            match resolved.runtime_guard {
                None => Ok(self.builder.ld_shared_u32(resolved.addr)),
                Some(guard) => {
                    let addr = resolved.addr;
                    let out = self.builder.alloc_u32(identity);
                    self.builder.if_else(
                        guard,
                        |b| {
                            let val = b.ld_shared_u32(addr);
                            b.assign_u32(out, val);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    Ok(out)
                }
            }
        }

        fn ld_slot_u32x4(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<[Self::U32; 4], String> {
            let addr = self.slot_addr_for_read(slot, token, offset, 16, 16)?;
            self.builder.ld_shared_u32x4_native(addr)
        }

        fn ld_slot_u32x4_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: [Self::U32; 4],
        ) -> Result<[Self::U32; 4], String> {
            let _ = self.validate_read_token(slot, token)?;
            let resolved = self.compute_slot_addr(slot, offset, 16, 16)?;
            match resolved.runtime_guard {
                None => self.builder.ld_shared_u32x4_native(resolved.addr),
                Some(guard) => {
                    if !self.builder.supports_native_ld_shared_u32x4() {
                        return Err(
                            "native 128-bit ld_shared_u32x4 is unsupported on this backend; \
                             select explicit scalar ld_slot_u32x4_emulated_predicated before costing"
                                .to_string(),
                        );
                    }
                    let addr = resolved.addr;
                    let out = [
                        self.builder.alloc_u32(identity[0]),
                        self.builder.alloc_u32(identity[1]),
                        self.builder.alloc_u32(identity[2]),
                        self.builder.alloc_u32(identity[3]),
                    ];
                    self.builder.if_else(
                        guard,
                        |b| {
                            let vals = b.ld_shared_u32x4_native(addr)?;
                            for i in 0..4 {
                                b.assign_u32(out[i], vals[i]);
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    Ok(out)
                }
            }
        }

        fn ld_slot_u32x4_emulated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<[Self::U32; 4], String> {
            let addr = self.slot_addr_for_read(slot, token, offset, 16, 4)?;
            Ok(self.builder.ld_shared_u32x4_emulated(addr))
        }

        fn ld_slot_u32x4_emulated_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: [Self::U32; 4],
        ) -> Result<[Self::U32; 4], String> {
            let _ = self.validate_read_token(slot, token)?;
            let resolved = self.compute_slot_addr(slot, offset, 16, 4)?;
            match resolved.runtime_guard {
                None => Ok(self.builder.ld_shared_u32x4_emulated(resolved.addr)),
                Some(guard) => {
                    let addr = resolved.addr;
                    let out = [
                        self.builder.alloc_u32(identity[0]),
                        self.builder.alloc_u32(identity[1]),
                        self.builder.alloc_u32(identity[2]),
                        self.builder.alloc_u32(identity[3]),
                    ];
                    self.builder.if_else(
                        guard,
                        |b| {
                            let vals = b.ld_shared_u32x4_emulated(addr);
                            for i in 0..4 {
                                b.assign_u32(out[i], vals[i]);
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    Ok(out)
                }
            }
        }

        fn ld_slot_f32(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
        ) -> Result<Self::F32, String> {
            let addr = self.slot_addr_for_read(slot, token, offset, 4, 4)?;
            Ok(self.builder.ld_shared_f32(addr))
        }

        fn ld_slot_f32_predicated(
            &self,
            slot: &SlotHandle,
            token: &PhaseToken,
            offset: SlotOffset<Self::U32, Self::Pred>,
            identity: Self::F32,
        ) -> Result<Self::F32, String> {
            let _ = self.validate_read_token(slot, token)?;
            let resolved = self.compute_slot_addr(slot, offset, 4, 4)?;
            match resolved.runtime_guard {
                None => Ok(self.builder.ld_shared_f32(resolved.addr)),
                Some(guard) => {
                    let addr = resolved.addr;
                    let out = self.builder.alloc_f32(identity);
                    self.builder.if_else(
                        guard,
                        |b| {
                            let val = b.ld_shared_f32(addr);
                            b.assign_f32(out, val);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    Ok(out)
                }
            }
        }
    }
}
