//! Layer 3: Schedule Search (`seismic-schedule`).
//!
//! Depends on `seismic-loop-ir`, `seismic-operand`, `seismic-topology`, and
//! `seismic-measure` — ZERO dependency on any codegen or backend emitter crate.
//!
//! Core architectural invariants (by construction):
//! 1. **Source-bound realization contract**: `PlanBuilder::new(program, target)`
//!    takes the linked `LoopProgram` directly. Every source `WorkDomainId` must
//!    be accounted for; `Standard` hot contractions/reductions cannot hide inside
//!    `ControlOrScalar`, and `Exact` permits parallel independent outputs
//!    (`ExactOrderedParallelOut`) while keeping reduction axes ordered.
//! 2. **Executable `ScheduledGraph` + `ExecutableOperandRecipe`**: scheduling
//!    emits explicit value movement (`ResultEdge`, `PartialMergeSpec` with
//!    empty-partition identity & combine block) and verified operand recipes
//!    (bundling format, view, fold, target-supported MMA, and `BindRequirement`s).
//! 3. **Whole-step acyclic `StepGraph`**: producer release, consumer acquire,
//!    host-frontier wait, `SplitAtPublication`, and `PdlOverlap` are explicit
//!    edges in one DAG — placing a host wait before its own publisher creates a
//!    cycle rejected at build time.
//! 4. **Three separated lifetimes**:
//!    - `CompiledArtifact` (immutable, cacheable, zero concrete extents or floor floats)
//!    - `BoundVariant` (live extents, verified `BindRequirement`s, leases, dispatch IDs)
//!    - `RetirementReceipt` (observed work/stalls/releases + independently derived floor)

pub mod algebra;
pub mod identity;
mod operand_stage;
mod options;
#[cfg(any(test, feature = "test-fixtures"))]
mod fixtures;
#[cfg(test)]
mod test_devices;
pub mod participant;
pub mod physics;
pub mod planner;
mod quote;
pub mod scratch;
pub mod simulator;
pub mod planning;
pub mod verify;

pub use algebra::{
    derive_partial_merge_spec, extract_scratch_carriers, prove_reduction_algebra, CarryCarrier,
    MonoidOp, PivotOp, ReductionAdmissionPolicy, ReductionAlgebraProof, ReductionProofResult,
    RescaleHomomorphism,
};
pub use options::{ScheduleError, ScheduleProgramOptions, ServedRowRange};
pub use operand_stage::{
    compute_operand_stage_smem_layout, dense_dtype_matches_matrix_elem,
    dense_operand_needs_fp_cast, PhysicalOperandSmemKind, PhysicalOperandSmemLayout,
    PhysicalOperandSmemQuery,
};
#[cfg(any(test, feature = "test-fixtures"))]
pub use fixtures::{
    build_kernel_sync_protocol, contraction_hierarchy, contraction_physics,
    derive_tile_pipeline_spec, derive_tile_pipeline_spec_with_physics, without_l2,
};
pub use scratch::{
    bounded_tensor_decl_extents, derive_physical_scope, GroupLiveBoundary, ScratchValueKey,
    find_dynamic_extent_upper_bound,
    plan_program_scratch_workspace,
    plan_program_scratch_workspace_with_smem_cap, scratch_slice_bytes, sym_is_dispatch_resolvable,
    verify_program_scratch_coverage, DagScratchPlan, GlobalSlot,
    IntraStageSharedAllocation, LaunchLocalSmemLayout, LaunchWorkspaceLayoutSpec,
    LocalTempAllocation, ParallelAxisOrdinal, ProgramScratchWorkspaceError,
    ProgramScratchWorkspacePlan, ScratchPrivatizationMode, ScratchTier,
    SharedSlot, TensorScratchAllocation, ValFootprint, ValScratchAllocation, ValueReplicationScope,
    GLOBAL_WORKSPACE_ALIGN, SHARED_SCRATCH_ALIGN,
};
pub use participant::{
    stmts_support_outer_2d_warp_tiled, ActiveAxisPredicate, CoopReductionDomain, GridSpecializationBounds,
    LogicalParticipantMap, ParticipantAxis, ParticipantBinding,
};
pub use physics::{
    bank_conflict_padded_stride, derive_pipeline_overlap_plan, device_floor_report,
    DeviceFloorInput, DeviceFloorReport, EmpiricalDiagnosticRatio, FloorDenominator,
    FloorObservation, MemoryHierarchy, MemoryLevelRate, PipelineOverlapPlan, PipelineOverlapQuery,
    PipelineStageMode, RegisterResidency, TierLatency,
};
#[cfg(any(test, feature = "test-fixtures"))]
pub use planner::{plan_protocol_step, PlannedProtocolStep, ProtocolPlacement, ProtocolPublisher};
pub use planner::{
    compute_tensor_traffic,
    estimate_block_register_breakdown, estimate_contraction_smem_bytes,
    estimate_graph_register_breakdown, estimate_kernel_resources,
    estimate_node_register_breakdown, RegisterBreakdown,
    format_matches_mma, format_weight_bytes_per_elem,
    target_has_matrix_unit, tensor_physical_bytes, wy_smem_bytes,
    ContractionRoofline,
};
pub use simulator::{
    eval_block, eval_partial_merge, eval_pure_expr, simulate_step_graph, EvalEnv, NodeSimBinding,
    ProtocolEvent, SimMemory, SimValue, StepSimTrace,
};
pub use verify::{
    analyze_kernel_uniformity, block_value_uniformities, check_step_graph_acyclic, expr_uniformity,
    verify_artifact, verify_barrier_intervals, verify_barrier_intervals_with_uniformity,
    verify_mbarrier_pipeline, verify_scheduled_graph, verify_step_graph, verify_step_graph_pdl,
    verify_warp_specialization, AccessKind, AccessOwner, BarrierIntervalPlan, BarrierKind,
    BufferRef, ByteInterval, IntervalOp, KernelSyncProtocol, KernelUniformityContext, MbarrierOp,
    MbarrierPipelineSpec, MemoryAccess, MemoryEffect, MemorySpace, PdlKernelContract, PdlRole,
    PipelineRole, Uniformity, VerificationSummary, VerifyError, WarpGroupAction, WarpGroupRegSpec,
    WarpRole, WarpSpecializationSpec, SETMAXNREG_ALIGNMENT, SETMAXNREG_MAX, SETMAXNREG_MIN,
};

use seismic_loop_ir::{
    AxisId, Block, LoopProgram, PrecisionContract, PureExpr, StmtId, SymExpr, TensorId, ValId,
    WorkDomainId, WorkDomainKind, WorkDomainStatus,
};
use seismic_operand::{
    BindRequirement, DeviceSpec, ExecutableOperandRecipe, LinearLayoutF2, MatrixAtomSpec,
    MatrixElem,
};

// ============================================================================
// Unified Single-Owner Tile Pipeline Specification (Track 1 / Phase 3)
// ============================================================================

/// Complete, target-portable global memory access mode derived from dataflow
/// reuse properties (never hardcoding vendor cache-level names in `schedule`).
///
/// `RetainHint` is **strictly advisory**: it is never assumed for correctness
/// or in the certified performance lower bound $L$, and `schedule` only admits
/// it when the scoped cross-CTA reuse footprint fits within the shared cache
/// pool budget (`DeviceSpec::hierarchy`).
///
/// Backend lowering:
/// - `Streaming`  -> `L1::no_allocate.L2::evict_first` (PTX) / `NonTemporal` (SPIR-V) / NTA prefetch (CPU)
/// - `Default`    -> normal cached load on all backends
/// - `RetainHint` -> `L2::evict_last` (PTX) / normal cached (MSL, SPIR-V, CPU)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub enum AccessMode {
    /// Normal temporal cached global load.
    #[default]
    Default,
    /// Single-use streaming load that avoids polluting shared caches (e.g. weights > L2).
    Streaming,
    /// Advisory retention hint for small tensors reused across CTAs or loop iterations
    /// (norms, routers, shared experts, looped model weights that fit in the shared cache).
    RetainHint,
}

impl AccessMode {
    /// Convert legacy binary `streaming` flag into [`AccessMode`].
    pub const fn from_streaming(streaming: bool) -> Self {
        if streaming {
            Self::Streaming
        } else {
            Self::Default
        }
    }

    pub const fn is_streaming(self) -> bool {
        matches!(self, Self::Streaming)
    }

    pub const fn is_retain_hint(self) -> bool {
        matches!(self, Self::RetainHint)
    }

    /// Admit an [`AccessMode`] from the retained tensor's footprint, the launch's
    /// total concurrent working-set bytes, cross-CTA/iteration reuse, and the
    /// target's shared cache budget (`l2_bytes`).
    ///
    /// `RetainHint` is admitted **only** when `reused_across_ctas_or_iters` is true,
    /// `target_supports_retain_hint` is true, `retained_bytes > 0`, and the full
    /// concurrent working set (`total_working_set_bytes`) fits within
    /// `shared_cache_bytes` (preventing L2 eviction-priority thrashing without
    /// a fixed `L2 / 2` cliff).
    pub const fn admit_for_working_set(
        retained_bytes: u64,
        total_working_set_bytes: u64,
        reused_across_ctas_or_iters: bool,
        shared_cache_bytes: u64,
        target_supports_retain_hint: bool,
    ) -> Self {
        if reused_across_ctas_or_iters
            && target_supports_retain_hint
            && retained_bytes > 0
            && shared_cache_bytes > 0
            && total_working_set_bytes <= shared_cache_bytes
        {
            Self::RetainHint
        } else if !reused_across_ctas_or_iters
            && shared_cache_bytes > 0
            && retained_bytes > shared_cache_bytes
        {
            Self::Streaming
        } else {
            Self::Default
        }
    }

    /// Admit an [`AccessMode`] when only the retained tensor's own footprint is
    /// known (conservatively budgets 2x `footprint_bytes` for retained + peer
    /// working set). Prefer [`Self::admit_for_working_set`] when the launch's
    /// full concurrent working set is known.
    pub const fn admit_for_footprint(
        footprint_bytes: u64,
        reused_across_ctas_or_iters: bool,
        shared_cache_bytes: u64,
        target_supports_retain_hint: bool,
    ) -> Self {
        Self::admit_for_working_set(
            footprint_bytes,
            footprint_bytes.saturating_mul(2),
            reused_across_ctas_or_iters,
            shared_cache_bytes,
            target_supports_retain_hint,
        )
    }
}

/// How quantized contraction lowering schedules code-word loads relative to the
/// inner FMA loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub enum CodeWordSchedule {
    /// Preload all code words for all `rows_per_warp` rows before the inner loop
    /// (maximizes load coalescing / MLP when register file headroom allows).
    #[default]
    FullSubblockPreload,
    /// Stream one 32-bit code word per row per group (cuts peak live registers
    /// with zero SMEM when register pressure reduces occupancy below latency-hiding limits).
    StreamingWord,
}

/// Async or direct tile transport feeding the MMA K-loop.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum TileAsyncLoadKind {
    /// SM120+ 1-CTA 2D TMA bulk tensor transfer tracked by `mbarrier` ring.
    TmaBulk2D {
        code_tma_desc_ordinal: usize,
        scale_tma_desc_ordinal: Option<usize>,
        /// Byte payload per CTA stage for this operand (matches `mbarrier.expect_tx`).
        stage_tx_bytes: u32,
        /// Element width of TMA boxDim[0] (`4` = UINT32 for <=1024B, `8` = UINT64 for <=2048B).
        box_elem_bytes: u8,
        /// Scale superblock packets per TMA tile (for `ResidentMma16` 512B CuTe SF atom).
        scale_packets_per_sb: Option<u32>,
    },
    /// SM80+ 16-byte `cp.async.cg.shared.global` software-pipelined ring.
    CpAsync16 {
        stage_bytes: u32,
        scale_stage_bytes: u32,
        /// `true` iff 16B alignment on base, stride, and tile bytes is guaranteed.
        scale_async: bool,
    },
    /// Zero-SMEM direct device tensor load (Metal 4.0 NAX `metal::tensor<device>`,
    /// Vulkan BDA `OpCooperativeMatrixLoadKHR`, or CPU direct L1-strided tile).
    DirectDeviceTensor { access_mode: AccessMode },
    /// Synchronous vectorized 16-byte (or L1-panel) copy into CTA SMEM / TG-SRAM / LDS.
    Vector16Copy {
        stage_bytes: u32,
        /// Padded SMEM row stride in bytes (adds bank-conflict padding when unswizzled).
        padded_row_stride_bytes: u32,
        access_mode: AccessMode,
    },
}

/// Inline dequantization / scale-handling stage inside the K-loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum InlineDequantStage {
    /// Dense F16/BF16/F32/S8 operand — no dequantization required.
    None,
    /// Native hardware block-scaled MMA (`NVFP4` UE4M3 / `MXFP8` UE8M0 on SM120+).
    BlockScaledNative {
        packets_per_sb: u32,
        scale_tile_bytes: u32,
    },
    /// Cooperative warp/CTA SWAR unpack from quantized global/SMEM blocks into
    /// dense SMEM tile.
    SwarToSmem {
        target_mma_elem: MatrixElem,
        group_elems: u32,
        has_min_bias: bool,
        padded_row_stride_bytes: u32,
    },
    /// In-register SWAR unpack directly into fragment/FMA registers.
    SwarToReg {
        target_mma_elem: MatrixElem,
        group_elems: u32,
        has_min_bias: bool,
    },
    /// Exact integer group-fold INT8 MMA pipeline (`S8 × S8 -> S32` with per-group
    /// `(scale_a * scale_b / code_multiplier)` and optional asymmetric `bias_b * sum_a`
    /// fold into `F32` accumulators).
    ///
    /// Covers all exact-i8 quantized weight formats (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`,
    /// `Q4_0`, `NVFP4`, `MXFP4`) across CUDA (`16×8×32`), Metal 4 NAX (`32×32×32`),
    /// and Vulkan (`16×16×16` / `16×16×32`).
    QuantizedInt8GroupFold {
        group_elems: u32,
        code_multiplier: u8,
        has_min_bias: bool,
        /// When `true` (CUDA PTX `16×8×32`), fold `S32x4 -> F32x4` in registers via
        /// `SimtBuilder::mma_fold_s32_to_f32` (`MmaFoldScales::Fragment2x2`) with
        /// zero `s32_stage` SMEM and zero per-group barriers.
        s32_fold_in_registers: bool,
        padded_row_stride_bytes: u32,
    },
}

impl InlineDequantStage {
    /// Single-owner S32 / i23 non-saturation bound for `QuantizedInt8GroupFold`.
    pub const fn quantized_int8_group_fold_within_s32_bound(
        group_elems: u32,
        s32_fold_in_registers: bool,
    ) -> bool {
        let max_s32_mag = (group_elems as u64).saturating_mul(128 * 128);
        max_s32_mag < i32::MAX as u64 && (s32_fold_in_registers || max_s32_mag < (1u64 << 22))
    }

    /// Single-owner checked constructor for `QuantizedInt8GroupFold`.
    /// Returns `None` if `group_elems` violates the exact S32 / i23 non-saturation bound.
    pub const fn try_quantized_int8_group_fold(
        group_elems: u32,
        code_multiplier: u8,
        has_min_bias: bool,
        s32_fold_in_registers: bool,
        padded_row_stride_bytes: u32,
    ) -> Option<Self> {
        if Self::quantized_int8_group_fold_within_s32_bound(group_elems, s32_fold_in_registers) {
            Some(Self::QuantizedInt8GroupFold {
                group_elems,
                code_multiplier,
                has_min_bias,
                s32_fold_in_registers,
                padded_row_stride_bytes,
            })
        } else {
            None
        }
    }
}

/// Single-owner predicate for whether a `(MatrixAtomSpec, DialectVersionFloor)`
/// is lowerable by the GPU SIMT tiled MMA pipeline (`lower_contract_tiled_pipeline`).
///
/// Independent subgroups, whole Metal threadgroups and Hopper `sm_90a` warpgroups are lowered
/// by `lower_contract_tiled_pipeline`; CPU thread-local AMX/SME (`Thread`),
/// Datacenter Blackwell `CtaGroup`, non-4-warp `Warpgroup`, and `Warpgroup` on
/// non-`sm_90` targets are excluded before pricing.
pub const fn matrix_atom_supported_by_tiled_mma(
    spec: &MatrixAtomSpec,
    dialect_floor: seismic_operand::DialectVersionFloor,
) -> bool {
    match spec.scope {
        seismic_operand::MatrixAtomScope::Subgroup => !matches!(
            dialect_floor,
            seismic_operand::DialectVersionFloor::CpuIsa { .. }
        ),
        seismic_operand::MatrixAtomScope::Threadgroup { simdgroups } => {
            matches!(dialect_floor, seismic_operand::DialectVersionFloor::MetalMsl {
                gpu_family: 10.., msl_major: 4.., ..
            }) && matches!(spec.layout, seismic_operand::MatrixLayoutTransparency::OpaqueCooperative)
               && matches!(spec.required_subgroup_size, Some(32))
               && simdgroups.get() <= 32
        }
        seismic_operand::MatrixAtomScope::Warpgroup { warps: 4 } => matches!(
            dialect_floor,
            seismic_operand::DialectVersionFloor::CudaPtx { sm_arch: 90, .. }
        ),
        _ => false,
    }
}

/// Single-owner predicate for whether a Metal `(dialect_floor, mma)` resolves
/// to Metal 4.0 Apple10 NAX (`mpp::tensor_ops::matmul2d`) rather than
/// `simdgroup_matrix` (`ExplicitLaneMap` 8×8).
///
/// Mirrors `msl::resolve_metal_mma_instruction`: Metal 4.0 (`msl_major >= 4 &&
/// gpu_family >= 10`) selects NAX strictly for `OpaqueCooperative` atoms; any
/// `ExplicitLaneMap` atom (even on Apple10 Metal 4.0) resolves to
/// `simdgroup_matrix`.
pub fn metal_mma_uses_nax(
    dialect_floor: seismic_operand::DialectVersionFloor,
    mma: &MatrixAtomSpec,
) -> bool {
    matches!(
        dialect_floor,
        seismic_operand::DialectVersionFloor::MetalMsl {
            gpu_family,
            msl_major,
            ..
        } if msl_major >= 4 && gpu_family >= 10
    ) && mma.layout == seismic_operand::MatrixLayoutTransparency::OpaqueCooperative
}

/// Single-owner planner for the per-subgroup MMA staging SMEM slot
/// (`SMEM_SLOT_PIPELINE_SG_STAGE`) of a contraction.
///
/// Driven strictly by the resolved hardware MMA instruction, the selected
/// [`InlineDequantStage`] / `S32FoldStrategy`, and the epilogue output path:
/// - **Vulkan SPIR-V**: needed for `SubgroupSmemStaged` S32->F32 fold inside
///   the K-loop, or for `mma_store_global_masked` boundary tails when output
///   is not shared and not an absorbed `SwarToSmem` epilogue.
/// - **Metal `simdgroup_matrix`** (Metal 3.x OR Metal 4.0 Apple10 with
///   `ExplicitLaneMap`; NEVER Metal 4.0 Apple10 NAX `OpaqueCooperative`):
///   needed for `mma_store_global_masked` boundary tails when output is not
///   shared/absorbed and (for `QuantizedInt8GroupFold`) not CTA-SMEM-staged.
/// - **All other targets (CUDA PTX, CPU, Metal 4.0 NAX)**: 0 bytes.
pub fn mma_subgroup_stage_smem_bytes(
    target: &DeviceSpec,
    mma: &MatrixAtomSpec,
    num_subgroups: u32,
    b_dequant: &InlineDequantStage,
    has_shared_output: bool,
    has_absorbed_epilogue: bool,
) -> u32 {
    let (b_exact_i8, s32_fold_in_registers) = match *b_dequant {
        InlineDequantStage::QuantizedInt8GroupFold {
            s32_fold_in_registers,
            ..
        } => (true, s32_fold_in_registers),
        _ => (false, false),
    };
    let b_swar_smem = matches!(b_dequant, InlineDequantStage::SwarToSmem { .. });
    match target.dialect_floor() {
        seismic_operand::DialectVersionFloor::VulkanSpirv { .. } => {
            let needs_vk_stage = if b_exact_i8 {
                s32_fold_in_registers
                    && crate::planner::s32_fold_strategy(mma, target)
                        == crate::planner::S32FoldStrategy::SubgroupSmemStaged
            } else {
                !has_shared_output && !(b_swar_smem && has_absorbed_epilogue)
            };
            if needs_vk_stage {
                crate::planner::subgroup_s32_fold_smem_bytes(mma, num_subgroups)
            } else {
                0
            }
        }
        seismic_operand::DialectVersionFloor::MetalMsl { .. }
            if !metal_mma_uses_nax(target.dialect_floor(), mma) =>
        {
            let needs_msl_stage = if b_exact_i8 {
                s32_fold_in_registers && !has_shared_output && !has_absorbed_epilogue
            } else {
                !has_shared_output && !(b_swar_smem && has_absorbed_epilogue)
            };
            if needs_msl_stage {
                crate::planner::metal_simdgroup_epilogue_stage_smem_bytes(mma, num_subgroups)
            } else {
                0
            }
        }
        _ => 0,
    }
}

/// Composable tile transport axis of [`TilePipelineSpec`] (`Transport × Conversion × FragmentOwnership`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandTransport {
    /// Direct device-memory tensor read (zero SMEM staging for this operand).
    DirectDevice,
    /// Hardware asynchronous global-to-SMEM transfer (`cp.async` or 2D TMA bulk).
    AsyncSmem,
    /// Synchronous cooperative CTA load into shared memory.
    SyncSmem,
}

/// Composable tile representation conversion axis of [`TilePipelineSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperandConversion {
    /// Dense F16/BF16/F32/S8 or native hardware block-scaled operand — no format conversion.
    Identity,
    /// Cooperative decode/SWAR unpack into `[tile, tile_k]` shared memory (`F16`/`BF16`).
    DequantToSmem { target_elem: MatrixElem },
    /// In-register SWAR unpack directly into MMA fragments.
    DequantInReg { target_elem: MatrixElem },
    /// Exact signed-`i8` SMEM decode with per-group `(scale_a * scale_b / code_multiplier)`
    /// (+ optional asymmetric `bias_b * sum_a`) fold into `F32` accumulators.
    QuantizedInt8GroupFold,
}

/// Composable MMA fragment ownership axis of [`TilePipelineSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FragmentOwnership {
    /// Directly bound device tensor tile (`metal::tensor<device>` / Vulkan BDA).
    DeviceTensorTile,
    /// Threadgroup/workgroup shared-memory tile (`metal::tensor<threadgroup>` / Vulkan `Workgroup`).
    SmemTile,
    /// Register-resident opaque MMA fragment (`ldmatrix` / in-register SWAR).
    OpaqueFragment,
}

/// Orthogonal `(Transport, Conversion, FragmentOwnership)` view for one contraction operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OperandPipelineStage {
    pub transport: OperandTransport,
    pub conversion: OperandConversion,
    pub ownership: FragmentOwnership,
}

/// CTA warp-role assignment and register rebalancing plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum WarpRoleSplit {
    /// All warps execute identical load + compute + epilogue phases.
    Uniform { warps_m: u32, warps_n: u32 },
    /// Warp-specialized producer/consumer CTA (SM120+ TMA + `setmaxnreg`).
    /// Must match `KernelSyncProtocol::warp_spec` 1-to-1.
    ProducerConsumer {
        producer_warps: u32,
        consumer_warps: u32,
        warps_m: u32,
        warps_n: u32,
        producer_regs: u32,
        consumer_regs: u32,
    },
}

/// L2-residency CTA tile swizzling & persistent SM scheduling policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CtaSwizzlePolicy {
    None,
    SerpentineM {
        group_m: u32,
        persistent_sm_count: Option<u32>,
    },
}

/// How MMA accumulators exit the K-loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum EpilogueFusionPolicy {
    /// Direct predicated `mma_store_global_masked` to output tensor.
    DirectStoreMasked,
    /// Multiply accumulator rows by per-row/tensor global scale before storing.
    RowScaledStoreMasked,
    /// Fuse downstream elementwise/residual/activation directly in registers.
    RegisterFusedConsumer,
    /// Stage accumulator tile to `smem_layout` (`"epilogue_stage"`) via
    /// `mma_store_shared` for a downstream cooperative consumer.
    SharedStageFusedConsumer,
}

/// Verified batched rank-3 contraction axis layout derived from the actual SSA
/// FMA operand loads (`A[row, group, k] x B[group, col, k] -> C[row, group, col]`
/// or `A[group, row, k] x B[s_idx(group), col, k] -> C[group, row, col]`).
/// Carried explicitly through [`ContractionMap`] so downstream schedule/codegen
/// passes never re-infer batching from tensor ranks or equal extents.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct BatchedRank3ContractLayout {
    /// Logical group coordinate bound by this contraction (independent of storage order).
    pub batch_axis: seismic_loop_ir::AxisId,
    /// Batch/group axis index in operand `A` (`1` for `A[M, G, K]`, `0` for `A[B, T, K]`).
    pub a_group_axis: usize,
    /// Batch/group axis index in operand `B` (`0` for `B[G, N, K]` / `B[S, N, K]`).
    pub b_group_axis: usize,
    /// Batch/group axis index in output `C` (`1` for `C[M, G, N]`, `0` for `C[B, T, N]`).
    pub c_group_axis: usize,
    /// Optional CTA-uniform indirect group index expression for operand `B`
    /// (e.g. `s_idx` derived from `placement[blocks[b]]`), depending only on
    /// the outer batch/group axis and invocation-invariant values.
    /// `None` means `B` is indexed directly by the outer group axis (`ctaid_z`).
    pub b_group_expr: Option<seismic_loop_ir::PureExpr>,
    /// Outer-to-inner CTA-uniform boolean guard chain `(cond, expected_branch)`
    /// enclosing this contraction inside its outer parallel batch loop (e.g.
    /// `u32(b) < used[0]` followed by `placement[blocks[b]] == Tier`).
    pub cta_guards: Vec<(seismic_loop_ir::PureExpr, bool)>,
}

impl BatchedRank3ContractLayout {
    /// Row (`M`) axis index in operand `A` (`0` for `A[M, G, K]`, `1` for `A[B, T, K]`).
    pub const fn a_m_axis(&self) -> usize {
        1 - self.a_group_axis
    }

    /// Row (`M`) axis index in output `C` (`0` for `C[M, G, N]`, `1` for `C[B, T, N]`).
    pub const fn c_m_axis(&self) -> usize {
        1 - self.c_group_axis
    }

    /// True iff operand `A` rows are pitched by the group axis (`A[M, G, K]`).
    pub const fn a_is_group_pitched(&self) -> bool {
        self.a_group_axis == 1
    }
}

/// Translation from normalized row/K coordinates to a matrix view.
/// Whole matrices and grouped selectors require no translation.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct ContractionOrigins {
    pub a_row: Option<seismic_loop_ir::PureExpr>,
    pub a_k: Option<seismic_loop_ir::PureExpr>,
    pub b_row: Option<seismic_loop_ir::PureExpr>,
    pub b_k: Option<seismic_loop_ir::PureExpr>,
}

/// Logical iteration space and physical operand views for one contraction.
/// The node owns its map even when several contractions use the same tile
/// pipeline. In particular a logical output width may differ from the physical
/// width used for packed weight plane offsets.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ContractionMap {
    pub origins: Option<Box<ContractionOrigins>>,
    /// Filled once by semantic lowering when binding the selected contraction.
    /// Partial launches never execute the source's output body.
    pub output_body: Option<seismic_loop_ir::compute::to_loop_ir::ContractOutputBody>,
    /// Logical output row extent (`M`), owned by output `C` (or `A` if `C` has
    /// no trailing 2D shape).
    pub logical_m: SymExpr,
    /// Logical output column extent (`N`), owned by output `C` (or `B` if `C`
    /// has no trailing 2D shape).
    pub logical_n: SymExpr,
    /// Logical reduction extent (`K`).
    pub logical_k: SymExpr,
    /// Logical reduction loop start (must simplify to `0` for MMA contraction).
    pub k_start: SymExpr,
    /// Logical reduction loop step (must simplify to `1` for MMA contraction).
    pub k_step: SymExpr,
    /// Activation operand `A` identity and physical view extents.
    pub a_tensor: TensorId,
    pub a_physical_m: Option<SymExpr>,
    pub a_physical_k: Option<SymExpr>,
    pub a_is_reshaped_rank3: bool,
    /// Weight operand `B` identity and physical view extents (`b_physical_n`
    /// is never substituted with logical `C.N`).
    pub b_tensor: TensorId,
    pub b_physical_n: Option<SymExpr>,
    pub b_physical_n_axis: Option<usize>,
    pub b_physical_k: Option<SymExpr>,
    /// Verified batched rank-3 layout when this contraction was proven from
    /// actual SSA FMA operand loads to be `A[M, G, K] x B[G, N, K] -> C[M, G, N]`.
    pub batched_rank3: Option<BatchedRank3ContractLayout>,
}

/// Single-owner tiled contraction pipeline specification derived by
/// `the contract provider` and lowered mechanically by `seismic-codegen::lower`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TilePipelineSpec {
    pub mma: MatrixAtomSpec,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub k_substeps: u32,
    pub stage_count: u8,
    /// When `true` on non-`cp.async` GPUs, split `ld_global -> regs` before MMA
    /// and `st_shared` after MMA to hide global load latency behind compute.
    pub register_buffered_copy: bool,
    pub a_load: TileAsyncLoadKind,
    pub b_load: TileAsyncLoadKind,
    pub a_dequant: InlineDequantStage,
    pub b_dequant: InlineDequantStage,
    pub warp_split: WarpRoleSplit,
    pub cta_swizzle: CtaSwizzlePolicy,
    pub smem_layout: LaunchLocalSmemLayout,
    pub a_swizzle: Option<LinearLayoutF2>,
    pub b_swizzle: Option<LinearLayoutF2>,
    pub epilogue: EpilogueFusionPolicy,
    /// CPU-only L1 microkernel register blocking `(mr, nr_vecs)` (`None` on GPUs).
    pub cpu_reg_tile: Option<(u32, u32)>,
}

/// Explicit per-subgroup MMA fragment ownership derived from [`TilePipelineSpec`].
///
/// Single authority for mapping CTA subgroups `(warp_m, warp_n)` onto
/// `(m_slices, n_slices)` MMA output fragments, including explicit accounting
/// for idle participant subgroups whenever `warps_m > m_slices` or
/// `warps_n > n_slices` (e.g. a 32×32 NAX tile with 2 subgroups and 1 fragment).
/// Lowering guards every fragment-owning load/MMA/store by `ms < m_slices` and
/// `ns < n_slices` while keeping all CTA barriers strictly collective outside
/// any subgroup guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmaFragmentOwnership {
    pub m_slices: u32,
    pub n_slices: u32,
    pub warps_m: u32,
    pub warps_n: u32,
    pub active_warps_m: u32,
    pub active_warps_n: u32,
    pub m_passes: u32,
    pub n_passes: u32,
}

impl MmaFragmentOwnership {
    /// Derive fragment ownership from tile/MMA dimensions and warp grid.
    pub fn from_dims(
        tile_m: u32,
        tile_n: u32,
        mma_m: u32,
        mma_n: u32,
        warps_m: u32,
        warps_n: u32,
    ) -> Self {
        let m_slices = tile_m.div_ceil(mma_m.max(1)).max(1);
        let n_slices = tile_n.div_ceil(mma_n.max(1)).max(1);
        let warps_m = warps_m.max(1);
        let warps_n = warps_n.max(1);
        Self {
            m_slices,
            n_slices,
            warps_m,
            warps_n,
            active_warps_m: warps_m.min(m_slices),
            active_warps_n: warps_n.min(n_slices),
            m_passes: m_slices.div_ceil(warps_m).max(1),
            n_passes: n_slices.div_ceil(warps_n).max(1),
        }
    }

    /// Total number of MMA output fragments in the CTA tile.
    pub const fn tile_fragments(self) -> u32 {
        self.m_slices * self.n_slices
    }

    /// Number of subgroups that own at least one MMA output fragment.
    pub const fn active_subgroups(self) -> u32 {
        self.active_warps_m * self.active_warps_n
    }

    /// Whether the CTA contains idle participant subgroups that own no fragment
    /// (still required to participate in collective CTA barriers).
    pub const fn has_idle_subgroups(self) -> bool {
        self.warps_m > self.m_slices || self.warps_n > self.n_slices
    }

    /// Whether pass `mp` can exceed `m_slices` for some subgroup in `0..warps_m`.
    pub const fn pass_needs_m_guard(self, mp: u32) -> bool {
        (mp + 1).saturating_mul(self.warps_m) > self.m_slices
    }

    /// Whether pass `np` can exceed `n_slices` for some subgroup in `0..warps_n`.
    pub const fn pass_needs_n_guard(self, np: u32) -> bool {
        (np + 1).saturating_mul(self.warps_n) > self.n_slices
    }
}

impl TilePipelineSpec {
    /// Derive explicit per-subgroup MMA fragment ownership for this pipeline.
    pub fn fragment_ownership(&self) -> MmaFragmentOwnership {
        let (warps_m, warps_n) = match self.warp_split {
            WarpRoleSplit::Uniform { warps_m, warps_n }
            | WarpRoleSplit::ProducerConsumer {
                warps_m, warps_n, ..
            } => (warps_m, warps_n),
        };
        MmaFragmentOwnership::from_dims(
            self.tile_m,
            self.tile_n,
            self.mma.m,
            self.mma.n,
            warps_m,
            warps_n,
        )
    }

    /// Returns `true` if either operand uses SM120+ 2D TMA bulk transfers.
    pub fn uses_tma(&self) -> bool {
        matches!(self.a_load, TileAsyncLoadKind::TmaBulk2D { .. })
            || matches!(self.b_load, TileAsyncLoadKind::TmaBulk2D { .. })
    }

    /// Returns `true` if both operands stream directly from device memory
    /// with zero shared-memory/TG-SRAM staging.
    pub fn is_direct_device_tensor(&self) -> bool {
        matches!(self.a_load, TileAsyncLoadKind::DirectDeviceTensor { .. })
            && matches!(self.b_load, TileAsyncLoadKind::DirectDeviceTensor { .. })
    }

    /// Returns `true` if either operand uses cooperative `SwarToSmem` / `DequantToSmem` staging.
    pub fn uses_dequant_to_smem(&self) -> bool {
        matches!(self.a_dequant, InlineDequantStage::SwarToSmem { .. })
            || matches!(self.b_dequant, InlineDequantStage::SwarToSmem { .. })
    }

    /// Returns `true` if operand `B` uses exact integer group-fold INT8 MMA staging
    /// (`InlineDequantStage::QuantizedInt8GroupFold`).
    pub fn uses_quantized_int8_group_fold(&self) -> bool {
        matches!(self.b_dequant, InlineDequantStage::QuantizedInt8GroupFold { .. })
    }

    /// Derive the orthogonal `(Transport, Conversion, FragmentOwnership)` stage for operand `A`.
    pub fn a_operand_stage(&self) -> OperandPipelineStage {
        Self::classify_operand_stage(&self.a_load, self.a_dequant)
    }

    /// Derive the orthogonal `(Transport, Conversion, FragmentOwnership)` stage for operand `B`.
    pub fn b_operand_stage(&self) -> OperandPipelineStage {
        Self::classify_operand_stage(&self.b_load, self.b_dequant)
    }

    fn classify_operand_stage(
        load: &TileAsyncLoadKind,
        dequant: InlineDequantStage,
    ) -> OperandPipelineStage {
        let transport = match load {
            TileAsyncLoadKind::DirectDeviceTensor { .. } => OperandTransport::DirectDevice,
            TileAsyncLoadKind::CpAsync16 { .. } | TileAsyncLoadKind::TmaBulk2D { .. } => {
                OperandTransport::AsyncSmem
            }
            TileAsyncLoadKind::Vector16Copy { .. } => OperandTransport::SyncSmem,
        };
        let conversion = match dequant {
            InlineDequantStage::None | InlineDequantStage::BlockScaledNative { .. } => {
                OperandConversion::Identity
            }
            InlineDequantStage::SwarToSmem {
                target_mma_elem, ..
            } => OperandConversion::DequantToSmem {
                target_elem: target_mma_elem,
            },
            InlineDequantStage::SwarToReg {
                target_mma_elem, ..
            } => OperandConversion::DequantInReg {
                target_elem: target_mma_elem,
            },
            InlineDequantStage::QuantizedInt8GroupFold { .. } => {
                OperandConversion::QuantizedInt8GroupFold
            }
        };
        let ownership = match (transport, conversion) {
            (OperandTransport::DirectDevice, OperandConversion::Identity) => {
                FragmentOwnership::DeviceTensorTile
            }
            (_, OperandConversion::DequantInReg { .. }) => FragmentOwnership::OpaqueFragment,
            _ => FragmentOwnership::SmemTile,
        };
        OperandPipelineStage {
            transport,
            conversion,
            ownership,
        }
    }

    /// Total TMA transaction bytes expected per pipeline stage across both operands.
    pub fn total_tma_tx_bytes(&self) -> u32 {
        let a_tx = match self.a_load {
            TileAsyncLoadKind::TmaBulk2D { stage_tx_bytes, .. } => stage_tx_bytes,
            _ => 0,
        };
        let b_tx = match self.b_load {
            TileAsyncLoadKind::TmaBulk2D { stage_tx_bytes, .. } => stage_tx_bytes,
            _ => 0,
        };
        a_tx.saturating_add(b_tx)
    }

    /// Validate structural invariants against hardware limits before codegen.
    pub fn validate(&self, block_threads: u32, spec: &DeviceSpec) -> Result<(), String> {
        self.validate_with_subgroup_size(
            block_threads,
            spec.capabilities().subgroup.fixed_width_or_scalar(),
            spec,
        )
    }

    /// Validate structural invariants against hardware limits using the kernel's
    /// effective subgroup size.
    pub fn validate_with_subgroup_size(
        &self,
        block_threads: u32,
        effective_subgroup_size: u32,
        spec: &DeviceSpec,
    ) -> Result<(), String> {
        if self.tile_m == 0 || self.tile_n == 0 || self.tile_k == 0 || self.mma.k == 0 {
            return Err("TilePipelineSpec requires positive tile_m/tile_n/tile_k and mma.k".to_string());
        }
        let mma_m = self.mma.m.max(1);
        let mma_n = self.mma.n.max(1);
        let mma_k = self.mma.k.max(1);
        if self.tile_m < mma_m || self.tile_n < mma_n || self.tile_k < mma_k {
            return Err(format!(
                "TilePipelineSpec tile ({}x{}x{}) must be >= MMA shape ({}x{}x{})",
                self.tile_m, self.tile_n, self.tile_k, mma_m, mma_n, mma_k
            ));
        }
        if !self.tile_k.is_multiple_of(mma_k) {
            return Err(format!(
                "TilePipelineSpec tile_k ({}) must be a multiple of mma.k ({})",
                self.tile_k, mma_k
            ));
        }
        let expected_substeps = (self.tile_k / mma_k).max(1);
        if self.k_substeps != expected_substeps {
            return Err(format!(
                "TilePipelineSpec k_substeps ({}) does not match tile_k/mma.k ({expected_substeps})",
                self.k_substeps
            ));
        }
        if self.stage_count == 0 {
            return Err("TilePipelineSpec stage_count must be >= 1".to_string());
        }
        let avail_smem = physics::device_avail_smem_per_cta(spec);
        if self.smem_layout.total_smem_bytes > avail_smem {
            return Err(format!(
                "TilePipelineSpec smem_layout.total_smem_bytes ({}) exceeds target avail_smem_per_cta ({avail_smem})",
                self.smem_layout.total_smem_bytes
            ));
        }
        if matches!(self.cta_swizzle, CtaSwizzlePolicy::SerpentineM { .. })
            && self.epilogue == EpilogueFusionPolicy::SharedStageFusedConsumer
        {
            return Err(
                "TilePipelineSpec forbids CtaSwizzlePolicy::SerpentineM with EpilogueFusionPolicy::SharedStageFusedConsumer (fused epilogues consume unswizzled CoordinateMap)"
                    .to_string(),
            );
        }
        if let WarpRoleSplit::ProducerConsumer {
            producer_warps,
            consumer_warps,
            ..
        } = self.warp_split
        {
            let sg = effective_subgroup_size.max(1);
            let total_warps = block_threads / sg;
            if producer_warps == 0 || consumer_warps == 0 {
                return Err("ProducerConsumer warp split requires non-zero producer and consumer warps".to_string());
            }
            if producer_warps.saturating_add(consumer_warps) > total_warps {
                return Err(format!(
                    "ProducerConsumer warps ({producer_warps} + {consumer_warps}) exceed CTA warps ({total_warps})"
                ));
            }
        }
        Ok(())
    }
}

/// Exact constructive factorization of a sequential loop into an affine
/// diagonal or diagonal+rank-1 recurrence (`S_t = alpha_t (I - u_t w_t^T) S_{t-1} + u_t v_t^T`).
#[derive(Clone, Debug, PartialEq)]
pub enum LinearRecurrenceFactorization {
    Diagonal {
        alpha: PureExpr,
        b: PureExpr,
    },
    DiagonalPlusRank1 {
        alpha: PureExpr,
        u: PureExpr,
        w: PureExpr,
        v: PureExpr,
    },
}

/// Where a scheduled node's result edge resides for downstream consumers.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ValueResidency {
    Register,
    Shared { smem_offset: u32, layout: LinearLayoutF2 },
    Global(TensorId),
}

/// Execution mapping for GPU SIMT or CPU worker/SIMD axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ExecutionMapping {
    GpuSimt {
        cta_axes: [u8; 3],
        warp_axis: u8,
        lane_axis: u8,
    },
    CpuSimd {
        worker_axis: u8,
        simd_axis: u8,
        simd_lanes: u32,
    },
}

/// Explicit partial-state merge specification for partitioned reductions
/// (e.g. attention `(max, mass, weighted V)` with empty-partition identity law,
/// or Split-K partial sum merge).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct PartialMergeSpec {
    pub partitions: SymExpr,
    pub partial_state_vals: Vec<ValId>,
    pub empty_identity: Vec<PureExpr>,
    pub combine_block: Block,
    pub partial_residency: ValueResidency,
}

/// Explicit per-result edge connecting a producer node to downstream consumers.
#[derive(Clone, Debug, PartialEq)]
pub struct ResultEdge {
    pub val: ValId,
    pub residency: ValueResidency,
    pub consumers: Vec<usize>,
}

/// Scheduler-owned CPU activation pre-quantization specification (`X[M, K] -> Q_X[M, K/group_elems]`).
///
/// Keyed on `(src_tensor, src_storage, group_elems, logical_m, logical_k, src_row_stride_elems)`
/// and invalidated by any intervening write to `src_storage`. Each `(m, sub)` packet occupies
/// `packet_bytes = group_elems + 8` bytes: `[q4_words: group_elems B][x_scale: f32][x_sum: f32]`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CpuActPreQuantSpec {
    /// Source dense activation tensor (`F32` / `F16` / `BF16`, 2D row-major `[M, K]`).
    pub src_tensor: TensorId,
    /// Source storage id for aliasing & intervening-write invalidation.
    pub src_storage: seismic_loop_ir::StorageId,
    /// Quantization sub-block width (`16` for `Q6_K`, `32` for `Q4_K`/`Q8_0`/etc., multiple of 4).
    pub group_elems: u32,
    /// Logical row extent `M`.
    pub logical_m: SymExpr,
    /// Logical reduction extent `K`.
    pub logical_k: SymExpr,
    /// Row stride in elements of `src_tensor` (typically `logical_k`).
    pub src_row_stride_elems: SymExpr,
    /// Compiler-synthesized scratch tensor holding pre-quantized `Q_X` packets in global workspace.
    pub dst_scratch_tensor: TensorId,
    /// Packet size in bytes (`group_elems + 8`: `group_elems` i8 quants + f32 scale + f32 sum).
    pub packet_bytes: u32,
}

impl CpuActPreQuantSpec {
    /// Fixed per-packet metadata header bytes (`x_scale: f32` + `x_sum: f32`).
    pub const PACKET_HEADER_BYTES: u32 = 8;

    /// Exact byte size of one pre-quantized `(m, sub)` activation packet
    /// (`group_elems` signed `i8` codes + `f32 scale` + `f32/i32 sum`).
    pub const fn packet_bytes_for_group(group_elems: u32) -> u32 {
        group_elems.saturating_add(Self::PACKET_HEADER_BYTES)
    }

    /// Canonical packet row stride in quantization sub-blocks (`floor(logical_k / group_elems)`),
    /// consumed identically by both producer (`PreQuantizeActI8`) and consumer (`Contract`).
    pub fn packet_row_stride_groups(&self) -> SymExpr {
        SymExpr::FloorDiv(
            Box::new(self.logical_k.clone()),
            Box::new(SymExpr::Const(i64::from(self.group_elems))),
        )
        .simplify()
    }

    /// Number of full quantization sub-blocks per row (`floor(logical_k / group_elems)`).
    pub fn num_subs_expr(&self) -> SymExpr {
        self.packet_row_stride_groups()
    }

    /// Total scratch buffer size in bytes (`M * packet_row_stride_groups * packet_bytes`).
    pub fn total_bytes_expr(&self) -> SymExpr {
        SymExpr::Mul(
            Box::new(SymExpr::Mul(
                Box::new(self.logical_m.clone()),
                Box::new(self.packet_row_stride_groups()),
            )),
            Box::new(SymExpr::Const(i64::from(self.packet_bytes))),
        )
    }
}

/// Single-owner specification for a lowered Matrix-State Chunked WY scan node
/// (`ScheduledNodeKind::MatrixChunkedWy`) on a lifted fissioned `Rank1Affine`
/// prefix stage.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixChunkedWyNodeSpec {
    /// Original sliced launch statement IDs covered by this node (for source-bound
    /// domain verification and inspection).
    pub stmts: Vec<StmtId>,
    /// The launch owns the solved local layout and its synchronization edges.
    pub phases: planning::providers::scan_wy::MatrixWyPhasePlan,
    pub scan: seismic_loop_ir::compute::to_loop_ir::FissionedMatrixScan,
    pub pool_step_extent: SymExpr,
    pub out_step_extent: SymExpr,
}

/// Executable node inside a transformed [`ScheduledGraph`].
#[derive(Clone, Debug, PartialEq)]
pub enum ScheduledNodeKind {
    /// Control flow, straight-line, or explicitly ordered scalar work.
    /// Forbidden for `Standard` hot `Contraction`/`AssociativeReduce` domains.
    ControlOrScalar { block: Block },
    /// Parallel independent-output execution with strictly ordered reduction axis
    /// (legal in `Exact` mode so `Exact` never artificially serializes independent outputs).
    ExactOrderedParallelOut {
        stmts: Vec<StmtId>,
        parallel_output_axes: Vec<u32>,
    },
    /// Hardware-realized contraction bound directly to verified [`ExecutableOperandRecipe`]s.
    Contract {
        stmts: Vec<StmtId>,
        /// The logical iteration space and physical operand views belong to this
        /// contraction. Siblings sharing a tile pipeline can use different maps.
        /// Direct emission fixtures can omit the map when no planner is involved.
        contract_map: Option<Box<ContractionMap>>,
        /// A (activation) then B (weight), independent of ABI ordinal or format.
        recipes: Vec<(TensorId, ExecutableOperandRecipe)>,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        stages: u8,
        use_cp_async: bool,
        streaming_loads: bool,
        smem_swizzle: Option<LinearLayoutF2>,
    },
    /// Partitioned associative reduction with explicit partial-state merge graph.
    PartitionedReduce {
        stmts: Vec<StmtId>,
        merge: PartialMergeSpec,
    },
    /// Constructive chunked WY block transfer (`Standard` mode only; source domain
    /// must have `has_observable_side_effect == false`).
    ChunkedWy {
        /// Identity of the sequential recurrence, independent of enclosing loops.
        recurrence: StmtId,
        chunk_size: u32,
        factorization: LinearRecurrenceFactorization,
    },
    /// Register-resident Matrix-State Chunked WY block transfer for scalar-decay
    /// untaped prefix `Rank1Affine` scans (`Standard` prefill mode only).
    MatrixChunkedWy {
        spec: Box<MatrixChunkedWyNodeSpec>,
    },
    /// 1-pass CPU symmetric-`i8` activation pre-quantization stage (`X[M, K] -> Q_X[M, K/group_elems]`),
    /// shared across all downstream `QuantizedActI8` contractions with the same key.
    PreQuantizeActI8 {
        spec: CpuActPreQuantSpec,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledNode {
    pub work_domains: Vec<WorkDomainId>,
    pub kind: ScheduledNodeKind,
    pub mapping: ExecutionMapping,
    pub outputs: Vec<ResultEdge>,
}

impl ScheduledNode {
    /// Explicit handles into the lowered source. Inline blocks own their
    /// statements and synthetic actions have no source handles.
    pub fn statement_ids(&self) -> &[StmtId] {
        match &self.kind {
            ScheduledNodeKind::ExactOrderedParallelOut { stmts, .. }
            | ScheduledNodeKind::Contract { stmts, .. }
            | ScheduledNodeKind::PartitionedReduce { stmts, .. } => stmts,
            ScheduledNodeKind::ChunkedWy { recurrence, .. } => std::slice::from_ref(recurrence),
            ScheduledNodeKind::MatrixChunkedWy { spec } => &spec.stmts,
            ScheduledNodeKind::ControlOrScalar { .. }
            | ScheduledNodeKind::PreQuantizeActI8 { .. } => &[],
        }
    }

    pub fn contraction_map(&self) -> Option<&ContractionMap> {
        match &self.kind {
            ScheduledNodeKind::Contract { contract_map, .. } => contract_map.as_deref(),
            _ => None,
        }
    }

    /// The operand positions are semantic roles even for direct emission
    /// fixtures. Neither numeric tensor IDs nor recipe order of preference
    /// identify the other operand.
    pub fn contract_operands(&self) -> Result<&[(TensorId, ExecutableOperandRecipe); 2], String> {
        let ScheduledNodeKind::Contract { recipes, contract_map, .. } = &self.kind else {
            return Err("expected a scheduled contraction".into());
        };
        let pair: &[_; 2] = recipes.as_slice().try_into().map_err(|_| {
            format!("Contract requires exactly two operand recipes (A, B), got {}", recipes.len())
        })?;
        if let Some(map) = contract_map {
            if (pair[0].0, pair[1].0) != (map.a_tensor, map.b_tensor) {
                return Err("contraction operand order disagrees with selected map".into());
            }
        }
        Ok(pair)
    }
}

/// Transformed executable graph owned by one fused kernel launch.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledGraph {
    pub nodes: Vec<ScheduledNode>,
}

/// Hardware resource budget checked against [`DeviceSpec`] BEFORE codegen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResourceBudget {
    pub regs_per_thread: u32,
    pub smem_bytes: u32,
    pub min_ctas_per_sm: u32,
    pub required_subgroup_size: Option<u32>,
}

/// Per-resource ceilings for an explicit budget. Register counts supplied
/// before native formation are projections, not loaded-function evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResourceResidency {
    pub block_threads: u32,
    pub warp_size: u32,
    pub warps_per_cta: u32,
    pub max_warps_per_sm: u32,
    pub ctas_by_warps: u32,
    pub smem_bytes: u32,
    pub avail_smem_per_cta: u32,
    pub max_smem_per_sm: u32,
    pub ctas_by_smem: u32,
    pub regs_per_thread: u32,
    pub aligned_regs_per_thread: u32,
    pub max_regs_per_thread: u32,
    pub max_regs_per_sm: u32,
    pub ctas_by_regs: u32,
    pub max_ctas_per_sm: u32,
    pub max_feasible_ctas_per_sm: u32,
}

impl ResourceBudget {
    /// Apply the register allocation quantum only where the target exposes it.
    #[inline]
    pub fn aligned_regs_per_thread(&self, spec: &DeviceSpec) -> u32 {
        let Some(pool) = spec.limits().residency.reported() else { return self.regs_per_thread };
        let gran = pool.reg_alloc_granularity;
        if gran > 1 {
            self.regs_per_thread.div_ceil(gran) * gran
        } else {
            self.regs_per_thread
        }
    }

    /// Maximum resident CTAs/SM allowed by hardware SMEM, register file, resident
    /// warp capacity, and CTA count caps for this budget and `block_threads`
    /// (single owner shared across reconciliation, launch planning, and PDL
    /// wave-safety checks). Returns `0` if even 1 CTA exceeds a hardware cap.
    #[inline]
    pub fn max_feasible_ctas_per_sm(
        &self,
        block_threads: u32,
        spec: &DeviceSpec,
    ) -> u32 {
        // Interdependent launches may rely only on an established ceiling.
        self.fixed_residency(block_threads, spec).or_else(|| {
            self.pool_residency(block_threads, spec).map(|r| r.max_feasible_ctas_per_sm)
        }).unwrap_or(0)
    }

    /// Explain the same capacity used by planning. Keep the individual pool
    /// counters for inspection even on targets without a shared resident pool.
    pub fn residency(&self, block_threads: u32, spec: &DeviceSpec) -> Option<ResourceResidency> {
        let mut residency = self.pool_residency(block_threads, spec)?;
        if let Some(cap) = self.fixed_residency(block_threads, spec) {
            residency.max_feasible_ctas_per_sm = cap;
        }
        Some(residency)
    }

    #[inline]
    fn fixed_residency(&self, block_threads: u32, spec: &DeviceSpec) -> Option<u32> {
        let limits = spec.limits();
        if block_threads == 0 || block_threads > limits.max_threads_per_cta {
            return Some(0);
        }
        if spec.cpu_simd_lanes().is_some() {
            // A CPU launch owns independent workers, each with its own register
            // file. There is no resident warp pool shared by the workers.
            let launch = Self { min_ctas_per_sm: 1, ..*self };
            return Some(u32::from(check_resource_budget(launch, block_threads, spec).is_ok()));
        }
        None
    }

    #[inline]
    fn pool_residency(&self, block_threads: u32, spec: &DeviceSpec) -> Option<ResourceResidency> {
        let limits = spec.limits().residency.reported()?;
        let avail_smem_per_cta = physics::device_avail_smem_per_cta(spec);
        let max_smem_per_sm = physics::device_max_smem_per_sm_for_spec(spec);
        let max_regs_per_sm = physics::device_max_regs_per_sm_for_spec(spec).explicit()?;
        let warp_size = self.required_subgroup_size
            .or_else(|| spec.capabilities().subgroup.min_width())
            .unwrap_or(1);
        let warps_per_cta = block_threads.div_ceil(warp_size).max(1);
        let by_warps = limits.max_warps_per_sm / warps_per_cta;
        let by_smem = if self.smem_bytes > avail_smem_per_cta {
            0
        } else if self.smem_bytes > 0 {
            max_smem_per_sm / self.smem_bytes
        } else {
            limits.max_ctas_per_sm
        };
        let aligned_regs = self.aligned_regs_per_thread(spec);
        let by_regs = if self.regs_per_thread > limits.max_regs_per_thread {
            0
        } else if aligned_regs > 0 {
            max_regs_per_sm / aligned_regs.saturating_mul(block_threads).max(1)
        } else {
            limits.max_ctas_per_sm
        };
        Some(ResourceResidency {
            block_threads,
            warp_size,
            warps_per_cta,
            max_warps_per_sm: limits.max_warps_per_sm,
            ctas_by_warps: by_warps,
            smem_bytes: self.smem_bytes,
            avail_smem_per_cta,
            max_smem_per_sm,
            ctas_by_smem: by_smem,
            regs_per_thread: self.regs_per_thread,
            aligned_regs_per_thread: aligned_regs,
            max_regs_per_thread: limits.max_regs_per_thread,
            max_regs_per_sm,
            ctas_by_regs: by_regs,
            max_ctas_per_sm: limits.max_ctas_per_sm,
            max_feasible_ctas_per_sm: limits.max_ctas_per_sm.min(by_warps).min(by_smem).min(by_regs),
        })
    }

    /// Reconcile `min_ctas_per_sm` against the hardware-feasible ceiling for the
    /// finalized SMEM/register/warp budget, distinguishing the explicit required
    /// floor (`required_min_ctas_per_sm`) from any opportunistic occupancy boost
    /// above it.
    ///
    /// - If the hardware-feasible ceiling `cap < required_min_ctas_per_sm.max(1)`,
    ///   returns `Err(...)` and NEVER silently lowers the explicit required floor.
    /// - Otherwise, clamps any opportunistic boost (`self.min_ctas_per_sm > required`)
    ///   down to `cap` (never below `required`).
    #[inline]
    pub fn reconcile_min_ctas_per_sm(
        &mut self,
        block_threads: u32,
        required_min_ctas_per_sm: u32,
        spec: &DeviceSpec,
    ) -> Result<(), String> {
        let required = required_min_ctas_per_sm.max(1);
        let Some(pool) = spec.limits().residency.reported() else {
            return Err("cannot require per-unit occupancy with compiler-managed resources".into());
        };
        let cap = self.max_feasible_ctas_per_sm(block_threads, spec);
        if cap < required {
            return Err(format!(
                "required min_ctas_per_sm {required} is infeasible for block_threads={block_threads}, \
                 smem={} B, aligned_regs={}, max_warps_per_sm={} (hardware cap {cap} CTAs/SM on {:?})",
                self.smem_bytes,
                self.aligned_regs_per_thread(spec),
                pool.max_warps_per_sm,
                spec.device_id(),
            ));
        }
        self.min_ctas_per_sm = self.min_ctas_per_sm.min(cap).max(required);
        Ok(())
    }
}

pub fn check_resource_budget(
    budget: ResourceBudget,
    block_threads: u32,
    spec: &DeviceSpec,
) -> Result<(), String> {
    check_launch_budget(budget, block_threads, spec, planner::RegisterSource::Declared)
}

fn check_launch_budget(
    budget: ResourceBudget,
    block_threads: u32,
    spec: &DeviceSpec,
    evidence: planner::RegisterSource,
) -> Result<(), String> {
    let limits = spec.limits();
    let avail_smem_per_cta = physics::device_avail_smem_per_cta(spec);
    let max_smem_per_sm = physics::device_max_smem_per_sm_for_spec(spec);

    if block_threads == 0 || block_threads > limits.max_threads_per_cta {
        return Err(format!(
            "block_threads {block_threads} outside 1..={}",
            limits.max_threads_per_cta
        ));
    }
    if budget.min_ctas_per_sm == 0 {
        return Err("min_ctas_per_sm must be positive".into());
    }
    if let Some(req_sg) = budget.required_subgroup_size {
        if !spec.capabilities().subgroup.supports_fixed_width(req_sg) {
            return Err(format!(
                "requested subgroup size {req_sg} unsupported by {:?} ({:?})",
                spec.device_id(),
                spec.capabilities().subgroup
            ));
        }
    }
    if budget.smem_bytes > avail_smem_per_cta {
        return Err(format!(
            "smem {} B exceeds per-CTA cap {avail_smem_per_cta} B",
            budget.smem_bytes
        ));
    }
    let Some(limits) = limits.residency.reported() else {
        // One group only needs launch legality. A larger minimum would
        // require a co-residency guarantee the backend does not expose.
        return if budget.min_ctas_per_sm == 1 { Ok(()) } else {
            Err("cannot require co-residency with compiler-managed resources".into())
        };
    };
    if budget.min_ctas_per_sm > limits.max_ctas_per_sm {
        return Err(format!(
            "min_ctas_per_sm {} outside 1..={}",
            budget.min_ctas_per_sm, limits.max_ctas_per_sm
        ));
    }
    if budget.smem_bytes.saturating_mul(budget.min_ctas_per_sm) > max_smem_per_sm {
        return Err(format!(
            "smem {} B * {} CTAs/SM exceeds SM cap {max_smem_per_sm} B",
            budget.smem_bytes, budget.min_ctas_per_sm
        ));
    }
    if evidence.awaits_driver(spec) {
        return Ok(());
    }
    if budget.regs_per_thread > limits.max_regs_per_thread {
        return Err(format!(
            "regs/thread {} exceeds per-thread cap {}",
            budget.regs_per_thread, limits.max_regs_per_thread
        ));
    }
    if spec.cpu_simd_lanes().is_some() {
        return Ok(());
    }
    let max_regs_per_sm = physics::device_max_regs_per_sm_for_spec(spec)
        .explicit()
        .expect("reported residency has a register model");
    let aligned_regs = budget.aligned_regs_per_thread(spec);
    let sm_regs = aligned_regs
        .saturating_mul(block_threads)
        .saturating_mul(budget.min_ctas_per_sm);
    if sm_regs > max_regs_per_sm {
        return Err(format!(
            "occupancy regs {sm_regs} exceeds SM register file {max_regs_per_sm}"
        ));
    }
    Ok(())
}

/// Typed direct or device-produced indirect launch grid.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DispatchGrid {
    Direct([SymExpr; 3]),
    Indirect {
        command_tensor: TensorId,
        producer_step: StepNodeId,
        /// Proven symbolic upper bound `[max_x, max_y, max_z]` on the
        /// device-written workgroup count (derived from routed/indexed domain
        /// extents, e.g. `[M * K_top, 1, 1]`). A non-positive constant axis
        /// indicates no valid upper-bound envelope and fails closed if
        /// CTA-private global scratch is required.
        max_grid: [SymExpr; 3],
    },
}

impl DispatchGrid {
    /// Keep unknown axes symbolic through binding. A nominal pricing point
    /// cannot prove either feasibility or infeasibility of an axis.
    fn known_dimensions(
        &self,
        facts: Option<&crate::planning::ValEquiv>,
    ) -> Result<[Option<u32>; 3], String> {
        let axes = match self {
            Self::Direct(grid) => grid,
            Self::Indirect { max_grid, .. } => max_grid,
        };
        let mut dimensions = [None; 3];
        for (axis, expr) in axes.iter().enumerate() {
            let extent = match expr.simplify() {
                SymExpr::Const(value) => Some(u64::try_from(value).map_err(|_| {
                    format!("negative launch grid[{axis}]={value}")
                })?),
                other => facts.and_then(|ve| ve.eval_sym_u64(&other)),
            };
            if let Some(value) = extent {
                dimensions[axis] = Some(u32::try_from(value).map_err(|_| {
                    format!("launch grid[{axis}]={value} exceeds u32")
                })?);
            }
        }
        Ok(dimensions)
    }

    /// Only proven axes can violate a device limit before binding. One is
    /// admissible on every valid target and is never written into the grid.
    fn check_launch(
        &self,
        target: &DeviceSpec,
        block: [u32; 3],
        budget: ResourceBudget,
        facts: Option<&crate::planning::ValEquiv>,
    ) -> Result<[Option<u32>; 3], String> {
        use seismic_operand::device_spec::{LaunchResourceRequest, RegisterDemand};

        let known = self.known_dimensions(facts)?;
        let limits = target.limits();
        let dynamic = limits.max_smem_bytes_per_cta > limits.max_static_smem_bytes_per_cta;
        let request = LaunchResourceRequest {
            local_size: block,
            grid_dim: known.map(|n| n.unwrap_or(1)),
            static_smem_bytes_per_cta: if dynamic { 0 } else { budget.smem_bytes },
            dynamic_smem_bytes_per_cta: if dynamic { budget.smem_bytes } else { 0 },
            regs_per_thread: RegisterDemand::PreEmissionEstimate(budget.regs_per_thread),
            pinned_subgroup_size: target.capabilities().subgroup
                .launch_pin(budget.required_subgroup_size).map_err(|e| e.to_string())?,
            ..Default::default()
        };
        target.check_launch_limits(&request)
            .map_err(|e| format!("DeviceSpec::check_launch_limits: {e}"))?;
        Ok(known)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct StepNodeId(pub usize);

/// Unified executable host-device protocol node (request/success/failure,
/// cancellation, and in-flight slot reuse) — identical semantics across
/// `InDispatch` (CUDA/Metal) and `PreIssueHostPark` (Vulkan).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProtocolNode {
    pub slot_tensor: TensorId,
    pub stamp_expr: PureExpr,
    pub generation: u64,
    pub slot_layout: SlotRingLayout,
    pub failure_tensor: Option<TensorId>,
    pub cancel_supported: bool,
    pub slot_reusable_while_issued: bool,
    pub on_success: Block,
    pub on_failure: Block,
}

impl ProtocolNode {
    /// Generation pairs publication and wait in the graph. Only the stamp
    /// expression supplies the executable ring key, with bit 63 reserved for failure.
    pub fn validate(&self) -> Result<(), String> {
        use seismic_lang::reference_math::ReferenceScalar;
        self.slot_layout.validate()?;
        if let PureExpr::Const(stamp) = &self.stamp_expr {
            let valid = match stamp {
                ReferenceScalar::U64(q) => *q < (1u64 << 63),
                ReferenceScalar::U32(_) => true,
                ReferenceScalar::I32(q) => *q >= 0,
                _ => false,
            };
            if !valid {
                return Err(format!("invalid protocol stamp {stamp:?}, expected a nonnegative integer below 2^63"));
            }
        }
        Ok(())
    }
}

/// Unified split-phase page prefetch protocol node carrying
/// `(slot_tensor, generation, lookahead_depth)` for both `n-2` lookahead
/// sparse KV prefetch and streamed MoE expert prefetch.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PageProtocolNode {
    pub protocol: ProtocolNode,
    pub lookahead_depth: u32,
}

impl PageProtocolNode {
    pub fn new(protocol: ProtocolNode, lookahead_depth: u32) -> Self {
        Self {
            protocol,
            lookahead_depth,
        }
    }

    pub fn slot_tensor(&self) -> TensorId {
        self.protocol.slot_tensor
    }

    pub fn generation(&self) -> u64 {
        self.protocol.generation
    }
}

/// Multi-slot ring layout for host-device protocol slots (`slot = q % flight_slots`).
///
/// Matches `routed.seismic`'s `flight_slot` / `SLOT_REQUEST` / `SLOT_ANSWER`
/// dual-word layout:
/// - `slot = q % u64::from(flight_slots)`
/// - `req_byte_offset = slot * slot_stride_bytes + req_offset_bytes`
/// - `ans_byte_offset = slot * slot_stride_bytes + ans_offset_bytes`
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SlotRingLayout {
    pub flight_slots: u32,
    pub slot_stride_bytes: u32,
    pub req_offset_bytes: u32,
    pub ans_offset_bytes: u32,
}

impl Default for SlotRingLayout {
    fn default() -> Self {
        Self {
            flight_slots: 1,
            slot_stride_bytes: 16,
            req_offset_bytes: 0,
            ans_offset_bytes: 8,
        }
    }
}

impl SlotRingLayout {
    pub fn validate(&self) -> Result<(), String> {
        if self.flight_slots == 0 {
            return Err("SlotRingLayout::flight_slots must be > 0".into());
        }
        if self.slot_stride_bytes < 16 || self.slot_stride_bytes % 8 != 0 {
            return Err(format!(
                "SlotRingLayout::slot_stride_bytes must be >= 16 and 8-byte aligned, got {}",
                self.slot_stride_bytes
            ));
        }
        if self.req_offset_bytes % 8 != 0 || self.ans_offset_bytes % 8 != 0 {
            return Err(format!(
                "SlotRingLayout req/ans offsets must be 8-byte aligned, got ({}, {})",
                self.req_offset_bytes, self.ans_offset_bytes
            ));
        }
        if self.req_offset_bytes == self.ans_offset_bytes {
            return Err("SlotRingLayout request and answer words must be distinct".into());
        }
        if self.req_offset_bytes > self.slot_stride_bytes - 8
            || self.ans_offset_bytes > self.slot_stride_bytes - 8
        {
            return Err(format!(
                "SlotRingLayout req/ans offsets ({}, {}) exceed slot_stride_bytes {}",
                self.req_offset_bytes, self.ans_offset_bytes, self.slot_stride_bytes
            ));
        }
        Ok(())
    }

    pub fn slot_index(&self, q: u64) -> u64 {
        assert!(
            self.flight_slots > 0,
            "SlotRingLayout::flight_slots must be > 0"
        );
        q % u64::from(self.flight_slots)
    }

    pub fn req_byte_offset(&self, q: u64) -> u64 {
        self.slot_index(q) * u64::from(self.slot_stride_bytes) + u64::from(self.req_offset_bytes)
    }

    pub fn ans_byte_offset(&self, q: u64) -> u64 {
        self.slot_index(q) * u64::from(self.slot_stride_bytes) + u64::from(self.ans_offset_bytes)
    }
}

/// How each warp's `rows_per_warp` output rows are assigned within the CTA's
/// `tile_n` output slice in a [`MultiRowWarpMapping`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub enum WarpRowLayout {
    /// Contiguous per-warp rows: `cta_col_base + warp_id * rows_per_warp + r`.
    #[default]
    Contiguous,
    /// Paired half-tile rows (`tile_n == 2 * half_tile`, `rows_per_warp` even):
    /// warp `w` owns `pairs = rows_per_warp / 2` low rows
    /// `cta_col_base + w * pairs + p` paired with their matching high-half rows
    /// `+ half_tile` (`p in 0..pairs`). Matches physical layouts that co-pack
    /// `(row, row + half_tile)` in the same code words and adjacent scale records
    /// (e.g. `Layout::Mma16` with `half_tile = 8`).
    PairedHalfTile { half_tile: u32 },
    /// Lane-per-row SIMD mapping (CPU `Rows8`): each lane `lane_id` in
    /// `0..subgroup_size` owns `rows_per_lane = rows_per_warp / subgroup_size`
    /// output rows (`warp_col_base + r * subgroup_size + lane_id`). Each lane
    /// sweeps the full `K` dimension independently with zero horizontal
    /// reduction, unit-stride contiguous weight loads, uniform scalar activation
    /// broadcast, and full-SIMD fused epilogues.
    LanePerRow,
    /// Independent CPU rows with the selected 32-element Q8 activation law.
    /// The ordinary LanePerRow mapping consumes unquantized activations.
    LanePerRowQ8,
}

impl WarpRowLayout {
    pub const fn is_lane_per_row(self) -> bool {
        matches!(self, Self::LanePerRow | Self::LanePerRowQ8)
    }
}

/// One sibling contraction slice inside a horizontally segmented
/// [`MultiRowWarpMapping`] launch (`cta_x in [cta_base, cta_base + cta_count)`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SegmentedContractSlice {
    /// Exact unpadded logical `N` extent of this sibling contraction (from its
    /// output / parallel axis, never widened to weight row padding).
    pub logical_n: SymExpr,
    /// Number of X-dimension CTAs owned by this sibling (`ceil_div(logical_n, tile_n)`).
    pub cta_count: SymExpr,
    /// Starting X-dimension CTA index (`sum_{j < i} cta_count_j`).
    pub cta_base: SymExpr,
}

/// Explicit multi-row-per-warp cooperative tiling contract attached to a
/// [`ScheduledKernel`] by `seismic-schedule`.
///
/// Replaces implicit `CeilDiv` grid syntax smuggling: both contraction lowering
/// and fused 2D epilogue lowering consume this contract directly.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MultiRowWarpMapping {
    pub logical_n: SymExpr,
    pub tile_n: u32,
    pub rows_per_warp: u32,
    pub subgroup_size: u32,
    /// Register-pressure-aware code-word loading strategy.
    pub code_word_schedule: CodeWordSchedule,
    /// Complete target-portable global weight access mode (`Streaming` / `Default` / `RetainHint`).
    pub access_mode: AccessMode,
    /// Per-warp row assignment within `[0, tile_n)`.
    pub row_layout: WarpRowLayout,
    /// Batch (`M`) rows tiled per CTA so each weight sub-block is loaded and
    /// dequantized once and reused across `tile_m` activation rows in registers
    /// (`1` for decode, `2..=8` for prefill).
    pub tile_m: u32,
    /// Logical batch (`M`) extent used to guard OOB batch rows when `tile_m > 1`.
    pub logical_m: SymExpr,
    /// Structured per-sibling slices when this launch horizontally segments
    /// multiple unequal-`N` contractions onto disjoint `cta_x` ranges. Empty
    /// for non-segmented launches.
    pub segments: Vec<SegmentedContractSlice>,
}

impl MultiRowWarpMapping {
    pub fn validate(&self, block: [u32; 3]) -> Result<(), String> {
        if self.subgroup_size == 0 || !self.subgroup_size.is_power_of_two() {
            return Err(format!(
                "MultiRowWarpMapping::subgroup_size must be a power of two >= 1, got {}",
                self.subgroup_size
            ));
        }
        if self.rows_per_warp == 0 {
            return Err("MultiRowWarpMapping::rows_per_warp must be >= 1".to_string());
        }
        if self.tile_m == 0 {
            return Err("MultiRowWarpMapping::tile_m must be >= 1".to_string());
        }
        if block[0] < self.subgroup_size || !block[0].is_multiple_of(self.subgroup_size) {
            return Err(format!(
                "MultiRowWarpMapping requires block[0] ({}) to be a positive multiple of subgroup_size ({})",
                block[0], self.subgroup_size
            ));
        }
        let warps_per_cta = block[0] / self.subgroup_size;
        let expected_tile_n = warps_per_cta.saturating_mul(self.rows_per_warp);
        if self.tile_n != expected_tile_n || self.tile_n <= 1 {
            return Err(format!(
                "MultiRowWarpMapping::tile_n ({}) must equal warps_per_cta ({warps_per_cta}) * rows_per_warp ({}) and be > 1",
                self.tile_n, self.rows_per_warp
            ));
        }
        match self.row_layout {
            WarpRowLayout::Contiguous => {}
            WarpRowLayout::PairedHalfTile { half_tile } => {
                if half_tile == 0
                    || self.tile_n != half_tile.saturating_mul(2)
                    || self.rows_per_warp < 2
                    || !self.rows_per_warp.is_multiple_of(2)
                {
                    return Err(format!(
                        "MultiRowWarpMapping::PairedHalfTile {{ half_tile: {half_tile} }} requires tile_n == 2 * half_tile (got {}) and even rows_per_warp >= 2 (got {})",
                        self.tile_n, self.rows_per_warp
                    ));
                }
            }
            WarpRowLayout::LanePerRow | WarpRowLayout::LanePerRowQ8 => {
                if self.rows_per_warp < self.subgroup_size
                    || !self.rows_per_warp.is_multiple_of(self.subgroup_size)
                {
                    return Err(format!(
                        "MultiRowWarpMapping::LanePerRow requires rows_per_warp ({}) to be a positive multiple of subgroup_size ({})",
                        self.rows_per_warp, self.subgroup_size
                    ));
                }
            }
        }
        if self.segments.len() == 1 {
            return Err(
                "MultiRowWarpMapping::segments must be empty (non-segmented) or have >= 2 sibling slices"
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// Hardware coordinate dimension onto which a `LoopIR` axis is bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuAxisDim {
    X = 0,
    Y = 1,
    Z = 2,
}

/// Exact mapping of one `LoopIR` [`AxisId`] to hardware execution coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AxisBinding {
    /// Bound directly to CTA grid coordinate `ctaid.{x,y,z}` (1 CTA per logical index).
    CtaDirect { dim: GpuAxisDim, extent: SymExpr },
    /// Unpacked from a linearized CTA grid coordinate `ctaid.{dim}`:
    /// `ordinal = (ctaid.{dim} / stride) % extent` (skipping `/ 1` when
    /// `stride == Const(1)` and skipping `% extent` when `is_outermost` is true),
    /// then `coord = start + ordinal * step` (skipping `* 1` and `+ 0`).
    CtaLinearized {
        dim: GpuAxisDim,
        stride: SymExpr,
        extent: SymExpr,
        start: SymExpr,
        step: SymExpr,
        is_outermost: bool,
    },
    /// Tiled across CTA grid coordinate: `ordinal = ctaid.{dim} * tile_size + tid_x`,
    /// then `coord = start + ordinal * step` (skipping `* 1` and `+ 0`).
    CtaTiled {
        dim: GpuAxisDim,
        extent: SymExpr,
        tile_size: u32,
        start: SymExpr,
        step: SymExpr,
    },
    /// Bound to subgroup/warp index within CTA (`tid_x / subgroup_size`).
    WarpTiled {
        subgroup_size: u32,
        items_per_warp: u32,
        extent: SymExpr,
    },
    /// Bound to lane index within subgroup (`tid_x % subgroup_size`).
    LaneStrided {
        subgroup_size: u32,
        vec_width: u32,
        extent: SymExpr,
    },
    /// Bound to full CTA thread index `tid_x` (block-strided loop).
    ThreadStrided { block_x: u32, extent: SymExpr },
    /// Partitioned across `num_splits` CTAs along `dim` (Split-K / Split-KV).
    SplitPartition {
        dim: GpuAxisDim,
        num_splits: SymExpr,
        min_elems_per_split: u32,
        extent: SymExpr,
    },
    /// Grid-strided CTA loop along `dim` capped at `grid_limit` CTAs:
    /// each CTA iterates `ordinal = ctaid.{dim}; ordinal < extent; ordinal += grid_limit`,
    /// then `coord = start + ordinal * step`. Used when a logical CTA axis exceeds
    /// the target hardware's `max_grid_dim[dim]`.
    CtaGridStrided {
        dim: GpuAxisDim,
        extent: SymExpr,
        grid_limit: u32,
        start: SymExpr,
        step: SymExpr,
    },
    /// Executed sequentially inside each thread/CTA in tiles of `tile_size`.
    SequentialTiled { tile_size: u32, extent: SymExpr },
    /// Executed sequentially inside each thread/CTA (exact order, stride 1).
    SequentialExact { extent: SymExpr },
}

impl AxisBinding {
    /// True iff this binding maps 1:1 onto `ctaid.{target_dim}` (either directly
    /// with `start = 0, step = 1`, or via a single-axis `CtaLinearized` with
    /// `stride = 1, is_outermost = true` carrying nonzero `start` or nonunit `step`).
    pub fn is_cta_single_dim(&self, target_dim: GpuAxisDim) -> bool {
        match self {
            AxisBinding::CtaDirect { dim, .. } | AxisBinding::CtaGridStrided { dim, .. } => {
                *dim == target_dim
            }
            AxisBinding::CtaLinearized {
                dim,
                stride,
                is_outermost: true,
                ..
            } => *dim == target_dim && matches!(stride, SymExpr::Const(1)),
            _ => false,
        }
    }
}

/// Admitted floating-point reduction associativity contract for CTA-cooperative
/// inner loops inside a [`ScheduledKernel`].
///
/// Single-owner authority derived by `seismic-schedule` from `program.precision`:
/// - `ExactSerial`: strictly preserves source floating-point reduction order
///   (active whenever `PrecisionContract` is exact or contains an exact observable).
///   Independent parallel output axes may still run across threads, and exact
///   bitwise-associative integer carries (`I32Add`, `U32Add`, `I32Or`) may still
///   tree-reduce, but floating-point carries (`F32Add`/`F32Fma`, `F32Max`) MUST
///   execute serially in exact source order.
/// - `AssociativeTree`: permits CTA-cooperative XOR/tree re-association of
///   floating-point reductions when the full `PrecisionContract` admits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReductionOrder {
    /// Strictly preserve source floating-point reduction order (no float re-association).
    ExactSerial,
    /// Permit CTA-cooperative associative tree reduction for floating-point carries.
    AssociativeTree,
}

impl ReductionOrder {
    pub fn from_precision(precision: &PrecisionContract) -> Self {
        if precision.is_exact() || precision.has_any_exact_observable() {
            Self::ExactSerial
        } else {
            Self::AssociativeTree
        }
    }

    pub const fn allows_float_reassociation(self) -> bool {
        matches!(self, Self::AssociativeTree)
    }
}

/// Top-level execution root mode of a [`ScheduledKernel`].
/// Eliminates `parallel_output_axes: vec![u32::MAX]` by construction (EP3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootExecutionMode {
    /// Single sequential root (grid `[1, 1, 1]`, e.g. sequential outer loop with
    /// hot inner domains or scalar control). Inner axes may still be CTA-cooperative.
    SequentialSingleRoot,
    /// Single sequential root under `AdmitContract::Exact` (forbids float reduction re-association).
    SequentialSingleRootExact,
    /// Multi-CTA parallel grid where outer axes are bound in `bindings`
    /// (`AdmitContract::Standard`: associative float tree reductions permitted).
    ParallelGrid,
    /// Multi-CTA parallel grid under `AdmitContract::Exact`: independent parallel
    /// output axes may run across threads, but float reductions must preserve exact serial order.
    ParallelGridExact,
    /// Multi-CTA cooperative tiled kernel (`Contract`, `PartitionedReduce`, `ChunkedWy`).
    CooperativeTiled,
    /// Tiled ownership with ordered floating-point carries. Tiling can
    /// distribute independent outputs without reassociating their sums.
    CooperativeTiledExact,
}

impl RootExecutionMode {
    pub const fn is_sequential_single_root(self) -> bool {
        matches!(
            self,
            Self::SequentialSingleRoot | Self::SequentialSingleRootExact
        )
    }

    pub const fn is_parallel_grid(self) -> bool {
        matches!(self, Self::ParallelGrid | Self::ParallelGridExact)
    }

    pub const fn reduction_order(self) -> ReductionOrder {
        match self {
            Self::SequentialSingleRootExact | Self::ParallelGridExact | Self::CooperativeTiledExact => {
                ReductionOrder::ExactSerial
            }
            Self::SequentialSingleRoot | Self::ParallelGrid | Self::CooperativeTiled => {
                ReductionOrder::AssociativeTree
            }
        }
    }

    pub const fn with_reduction_order(self, order: ReductionOrder) -> Self {
        match (self, order) {
            (
                Self::SequentialSingleRoot | Self::SequentialSingleRootExact,
                ReductionOrder::ExactSerial,
            ) => Self::SequentialSingleRootExact,
            (
                Self::SequentialSingleRoot | Self::SequentialSingleRootExact,
                ReductionOrder::AssociativeTree,
            ) => Self::SequentialSingleRoot,
            (Self::ParallelGrid | Self::ParallelGridExact, ReductionOrder::ExactSerial) => {
                Self::ParallelGridExact
            }
            (Self::ParallelGrid | Self::ParallelGridExact, ReductionOrder::AssociativeTree) => {
                Self::ParallelGrid
            }
            (Self::CooperativeTiled | Self::CooperativeTiledExact, ReductionOrder::ExactSerial) => {
                Self::CooperativeTiledExact
            }
            (Self::CooperativeTiled | Self::CooperativeTiledExact, ReductionOrder::AssociativeTree) => {
                Self::CooperativeTiled
            }
        }
    }
}

/// Explicit grid-stride domain for a physical CTA dimension (`X`, `Y`, or `Z`).
///
/// Encodes `(dim, logical_extent, physical_cap)` directly in the schedule so
/// lowering never recovers grid-stride intent by pattern-matching `DispatchGrid`
/// expressions (`Min(total, cap)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CtaGridStrideDomain {
    pub dim: GpuAxisDim,
    pub logical_extent: SymExpr,
    pub physical_cap: u32,
}

/// One independent physical grid-stride loop. Sibling axes in the same
/// dimension advance together, including non-unit source starts and steps.
pub struct GridStrideGroup {
    pub domain: CtaGridStrideDomain,
    pub members: Vec<(AxisId, SymExpr, SymExpr)>,
}

/// Single-owner coordinate map attached to every [`ScheduledKernel`].
/// Shared by the scheduler, `verify.rs` (uniformity & race verifier),
/// and `seismic-codegen::lower` (emitter) so they can never disagree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScheduledCoordinateMap {
    pub root_mode: RootExecutionMode,
    pub subgroup_size: u32,
    /// Ordered bindings for every `AxisId` owned by this kernel.
    /// Invariant: no `AxisId(u32::MAX)` sentinel; every `AxisId` appears at most once.
    pub bindings: Vec<(AxisId, AxisBinding)>,
    /// Explicit physical CTA dimensions whose logical extent exceeds the hardware
    /// `max_grid_dim[dim]` cap and therefore lower to a 64-bit proven-terminating
    /// grid-stride loop over `0..logical_extent` strided by `physical_cap`.
    pub grid_stride_domains: Vec<CtaGridStrideDomain>,
}

impl ScheduledCoordinateMap {
    /// A standard entry can still contain a stricter per-launch demand.
    /// An exact entry must also constrain maps inferred from geometry alone.
    fn for_entry(mut self, precision: &PrecisionContract) -> Self {
        if precision.is_exact() || precision.has_any_exact_observable() {
            self.root_mode = self.root_mode.with_reduction_order(ReductionOrder::ExactSerial);
        }
        self
    }

    /// Both emission and pricing traverse the same Cartesian product. Explicit
    /// domains cover folded axes that have no directly bound source iterator.
    pub fn grid_stride_groups(&self) -> Result<Vec<GridStrideGroup>, String> {
        let mut groups: Vec<GridStrideGroup> = Vec::new();
        let mut add = |domain: CtaGridStrideDomain, member| -> Result<(), String> {
            if domain.physical_cap == 0 {
                return Err(format!("zero CTA grid cap on {:?}", domain.dim));
            }
            let group = if let Some(group) = groups.iter_mut().find(|g| g.domain.dim == domain.dim) {
                if group.domain != domain {
                    return Err(format!("incompatible CTA stride domains {:?} and {domain:?}", group.domain));
                }
                group
            } else {
                groups.push(GridStrideGroup { domain, members: Vec::new() });
                groups.last_mut().unwrap()
            };
            if let Some(member) = member {
                group.members.push(member);
            }
            Ok(())
        };
        for (axis, binding) in &self.bindings {
            if let AxisBinding::CtaGridStrided { dim, extent, grid_limit, start, step } = binding {
                add(CtaGridStrideDomain {
                    dim: *dim, logical_extent: extent.simplify(), physical_cap: *grid_limit,
                }, Some((*axis, start.clone(), step.clone())))?;
            }
        }
        for domain in &self.grid_stride_domains {
            add(CtaGridStrideDomain {
                dim: domain.dim,
                logical_extent: domain.logical_extent.simplify(),
                physical_cap: domain.physical_cap,
            }, None)?;
        }
        Ok(groups)
    }

    /// The longest-running CTA starts at ordinal zero on each dimension.
    /// Its q body visits execute q copies of the body and q-1 shared reuses.
    /// An unknown extent or not-yet-placed scratch leaves the count open
    /// unless every possible visit has zero cost or there is no reuse.
    pub fn grid_stride_barriers(
        &self,
        body: crate::planner::EventDemand,
        shared: Option<bool>,
        facts: &crate::planning::ValEquiv,
    ) -> Result<crate::planner::EventDemand, String> {
        let groups = self.grid_stride_groups()?;
        if groups.is_empty() || (body == crate::planner::EventDemand::Exact(0) && shared == Some(false)) {
            return Ok(body);
        }
        let trips = groups.iter().try_fold(1u64, |trips, group| {
            let domain = &group.domain;
            let extent = facts.eval_sym_u64(&domain.logical_extent)?;
            trips.checked_mul(extent.div_ceil(u64::from(domain.physical_cap)))
        });
        use crate::planner::EventDemand;
        Ok(match (trips, shared) {
            (Some(0), _) => EventDemand::Exact(0),
            (Some(1), _) => body,
            (Some(q), Some(reused)) => {
                let fences = if reused { q - 1 } else { 0 };
                body.repeated(q).combine(EventDemand::Exact(fences))
            }
            _ => EventDemand::Unresolved,
        })
    }


    /// Each thread owns a distinct output on X. A reduction inside such an
    /// output cannot use the other threads as partial-sum producers.
    pub fn tiles_output_across_threads(&self) -> bool {
        self.root_mode.is_parallel_grid()
            && self.bindings.iter().any(|(_, binding)| {
                matches!(binding, AxisBinding::CtaTiled { dim: GpuAxisDim::X, .. })
            })
    }

    /// A warp owns each output column of a 2-D parallel root. A delegated
    /// inner WarpTiled axis does not by itself make the root warp tiled.
    pub fn tiles_output_across_warps(&self, graph: &ScheduledGraph, block_x: u32) -> bool {
        let bindings = &self.bindings;
        graph.nodes.iter().any(|node| {
            let ScheduledNodeKind::ExactOrderedParallelOut { parallel_output_axes, .. } = &node.kind
            else {
                return false;
            };
            let [row, col] = parallel_output_axes.as_slice() else {
                return false;
            };
            bindings.iter().any(|(axis, binding)| {
                axis.0 == *row && binding.is_cta_single_dim(GpuAxisDim::Y)
            }) && bindings.iter().any(|(axis, binding)| {
                axis.0 == *col && matches!(
                    binding,
                    AxisBinding::WarpTiled { subgroup_size, items_per_warp, .. }
                        if *subgroup_size >= 8 && *items_per_warp >= 1
                            && block_x >= *subgroup_size
                            && block_x.is_multiple_of(*subgroup_size)
                )
            })
        })
    }

    fn may_use_cta_partials(&self, graph: &ScheduledGraph, block_x: u32, online_split: bool) -> bool {
        let single_x = matches!(self.bindings.as_slice(),
            [(_, AxisBinding::CtaDirect { dim: GpuAxisDim::X, .. }
               | AxisBinding::CtaGridStrided { dim: GpuAxisDim::X, .. })]);
        // Independent threads and warps never exchange reduction partials.
        let parallel_may_reduce = online_split || single_x
            || !(self.tiles_output_across_threads() || self.tiles_output_across_warps(graph, block_x)
                || graph.nodes.iter().any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. })));
        graph.nodes.iter().any(|node| match &node.kind {
            ScheduledNodeKind::PartitionedReduce { .. } => true,
            ScheduledNodeKind::ExactOrderedParallelOut { .. } => parallel_may_reduce,
            ScheduledNodeKind::ControlOrScalar { .. } => single_x,
            _ => false,
        })
    }

    pub fn validate(&self, grid: &DispatchGrid, block: [u32; 3]) -> Result<(), String> {
        let mut seen = std::collections::HashSet::new();
        for (axis, binding) in &self.bindings {
            if axis.0 == u32::MAX {
                return Err(
                    "ScheduledCoordinateMap forbids AxisId(u32::MAX) sentinel".to_string(),
                );
            }
            if !seen.insert(*axis) {
                return Err(format!(
                    "duplicate {axis:?} in ScheduledCoordinateMap"
                ));
            }
            if let AxisBinding::WarpTiled { subgroup_size, .. }
            | AxisBinding::LaneStrided { subgroup_size, .. } = binding
            {
                if *subgroup_size == 0 || !block[0].is_multiple_of(*subgroup_size) {
                    return Err(format!(
                        "block[0]={} must be a multiple of subgroup_size={subgroup_size}",
                        block[0]
                    ));
                }
            }
        }
        let mut seen_stride_dims = std::collections::HashSet::new();
        for domain in &self.grid_stride_domains {
            if domain.physical_cap == 0 {
                return Err(format!(
                    "CtaGridStrideDomain for {:?} requires physical_cap >= 1",
                    domain.dim
                ));
            }
            if !seen_stride_dims.insert(domain.dim) {
                return Err(format!(
                    "duplicate CtaGridStrideDomain for {:?} in ScheduledCoordinateMap",
                    domain.dim
                ));
            }
        }
        if self.root_mode.is_sequential_single_root() {
            if let DispatchGrid::Direct([gx, gy, gz]) = grid {
                if *gx != SymExpr::Const(1) || *gy != SymExpr::Const(1) || *gz != SymExpr::Const(1)
                {
                    return Err(
                        "SequentialSingleRoot requires Direct([1, 1, 1]) grid".to_string(),
                    );
                }
            }
        }
        Ok(())
    }
}

/// Role of a kernel in a generic Split-KV / split online-softmax reduction pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineSoftmaxSplitRole {
    /// Partial-reduction producer running over `ctaid_z in 0..split_count`.
    Partial,
    /// Merge + epilogue consumer running over `grid = [outer1, outer0, 1]`.
    Merge,
}

/// Exponential base used by an online-softmax reduction loop (`exp` vs `exp2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnlineSoftmaxExpBase {
    /// Natural exponential `exp(x) = exp2(x * log2(e))`.
    Exp,
    /// Base-2 exponential `exp2(x)`.
    Exp2,
}

/// Fast-path head-dimension capacity (`W <= 512` covers 32, 64, 96, 128, 192, 256, 512).
/// Inputs with `W > DECODE_W_FAST_CAP` take the exact general global fallback (never clamped).
pub const DECODE_W_FAST_CAP: u32 = 512;

/// Default fast-path head-dimension capacity when `W` is symbolic/unproven at compile time.
/// Preserves the bounded `W <= 256` specialization footprint for generic symbolic kernels
/// while allowing proven `W = 512` layers (e.g. Gemma-4 global attention) up to `DECODE_W_FAST_CAP`.
pub const DECODE_W_SYMBOLIC_DEFAULT_CAP: u32 = 256;

/// Register-pressure ceiling for live 32-bit scalar values inside the decode Split-KV
/// `for t` loop (`live_est = 2 * g_tile * (k_elems + 1) + 2 * k_elems <= 68`), fitting
/// `W = 128 (g_tile = 4, 48 regs)`, `W = 256 (g_tile = 2, 52 regs)`, and `W = 512 (g_tile = 1, 66 regs)`
/// on sg=32 without spills while rejecting infeasible `(W, sg_width)` pairs cleanly.
pub const DECODE_MAX_LIVE_SCALARS: u32 = 68;

/// Default query-head tile horizon (`g_tile`) when both `G` and per-thread
/// register limits are unbounded/symbolic; concrete `(G, max_regs_per_thread)`
/// derivation is bounded strictly by physical register & SMEM capacity.
pub const DECODE_MAX_G_TILE: u32 = 4;

/// Conservative default CTA-local SMEM occupancy budget (16 KiB) used only when
/// [`OnlineSoftmaxDecodePlan::derive`] is called without an explicit device SMEM budget.
pub const DECODE_DEFAULT_SMEM_BUDGET_BYTES: u32 = 16 * 1024;

/// Single-owner, register- and SMEM-budgeted Split-KV decode execution plan.
///
/// Computed once by `seismic-schedule` from proven model dimensions (`W = 2*P + S`, `G`)
/// and target hardware subgroup/register/SMEM limits, keyed into schedule identity, and
/// consumed verbatim by `seismic-codegen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct OnlineSoftmaxDecodePlan {
    /// Head-dimension capacity (`W <= w_cap`) for the fast register path.
    pub w_cap: u32,
    /// Query heads processed per register-resident chunk (`g_tile`).
    pub g_tile: u32,
    /// Hardware subgroup width (`32` on Apple8/CUDA, `64` on RDNA3 Wave64).
    pub sg_width: u32,
    /// Number of physical subgroups per CTA (`block_x / sg_width`).
    pub num_sg: u32,
    /// Split-KV partition count along CTA Z.
    pub split_count: u32,
    /// True iff `W <= w_cap` is statically proven at compile/specialization time
    /// (allowing codegen to omit the dead `W > w_cap` fallback arm).
    pub w_proven_within_cap: bool,
    /// True iff dense `f16`/`bf16`/`f32` K/V loads directly into lane registers
    /// inside `for t` with ZERO SMEM staging and ZERO `simdgroup_barrier`.
    pub direct_kv_regs: bool,
    /// Number of `k_elems` slices staged per SMEM barrier pass during the
    /// post-loop cross-warp `acc` merge (`1..=k_elems` when `direct_kv_regs && num_sg > 1`,
    /// `k_elems` when `!direct_kv_regs && num_sg > 1`, `0` when `num_sg == 1`).
    pub merge_k_chunk: u32,
    /// Number of cross-warp `acc` merge barrier passes per head (`ceil(k_elems / merge_k_chunk)`
    /// when `direct_kv_regs && num_sg > 1`, `1` when `!direct_kv_regs && num_sg > 1`,
    /// `0` when `num_sg == 1`).
    pub merge_passes: u32,
    /// Exact CTA-local SMEM bytes required for the cross-warp `acc` merge scratch
    /// (`(merge_k_chunk * num_sg * sg_width * 4).next_multiple_of(16)` when
    /// `direct_kv_regs && num_sg > 1`, `num_sg * (w_cap * 4).next_multiple_of(16)` when
    /// `!direct_kv_regs && num_sg > 1`, `0` when `num_sg == 1`).
    pub merge_smem_bytes: u32,
}

impl OnlineSoftmaxDecodePlan {
    /// Derive the live-scalar register budget inside `for t` from a device's
    /// `max_regs_per_thread` limit: preserves the conservative `DECODE_MAX_LIVE_SCALARS`
    /// (68) floor on Apple8 (`max_regs_per_thread <= 128`) while allowing wider GPUs
    /// (CUDA `255` -> `127`, RDNA3 `256` -> `128`) to tile `g_tile = 2..4` on `W = 512`
    /// without serial KV cache re-reads.
    #[inline]
    pub const fn decode_max_live_scalars_for_reg_limit(max_regs_per_thread: u32) -> u32 {
        if max_regs_per_thread <= 128 {
            DECODE_MAX_LIVE_SCALARS
        } else {
            let half = max_regs_per_thread / 2;
            if half < DECODE_MAX_LIVE_SCALARS {
                DECODE_MAX_LIVE_SCALARS
            } else if half > 128 {
                128
            } else {
                half
            }
        }
    }

    /// Number of head-dimension elements owned per subgroup lane (`ceil(w_cap / sg_width)`).
    #[inline]
    pub const fn k_elems(&self) -> u32 {
        let sg = if self.sg_width == 0 { 1 } else { self.sg_width };
        let k = self.w_cap.div_ceil(sg);
        if k == 0 { 1 } else { k }
    }

    /// Estimated peak live 32-bit scalar register count inside `for t`:
    /// `2 * g_tile * (k_elems + 1) + kv_live_elems`, where `kv_live_elems` is
    /// `k_elems` when `direct_kv_regs` (deferred `v_vals` load after K dot product)
    /// and `2 * k_elems` otherwise.
    #[inline]
    pub const fn live_scalar_regs_est(&self) -> u32 {
        let k = self.k_elems();
        let kv_live = if self.direct_kv_regs { k } else { 2 * k };
        2 * self.g_tile * (k + 1) + kv_live
    }

    /// CTA-local SMEM bytes for the `ad_k` slot (aliasing Phase 3a `qh` staging
    /// `[w_cap] f32` with Phase 3d cross-warp `acc` merge scratch when `direct_kv_regs`,
    /// or per-subgroup `[num_sg, w_cap] f32` K staging when `!direct_kv_regs`).
    #[inline]
    pub const fn k_smem_bytes(&self) -> u32 {
        let w_tile_bytes = (self.w_cap * 4).next_multiple_of(16);
        if self.direct_kv_regs {
            if self.merge_smem_bytes > w_tile_bytes {
                self.merge_smem_bytes
            } else {
                w_tile_bytes
            }
        } else {
            self.num_sg * w_tile_bytes
        }
    }

    /// Exact CTA-wide barrier count emitted during the Phase 3d cross-warp merge
    /// (`0` when `num_sg == 1`, otherwise `1 + g_tile * merge_passes * 2`).
    #[inline]
    pub const fn epilogue_merge_barriers(&self) -> u32 {
        if self.num_sg <= 1 {
            0
        } else {
            1 + self.g_tile * self.merge_passes * 2
        }
    }

    /// Derive a register- and SMEM-budgeted decode plan from proven/symbolic `(W, G)`,
    /// CTA geometry, `split_count`, dense direct-register eligibility, and the device's
    /// real SMEM occupancy budget and live-scalar register budget.
    ///
    /// Returns `None` if `W` is proven `> DECODE_W_FAST_CAP`, CTA geometry is incompatible,
    /// register pressure cannot fit even `g_tile = 1`, or the cross-warp merge scratch
    /// does not fit in `smem_budget_bytes` (never silently clamps `0` to `1`).
    #[allow(clippy::too_many_arguments)]
    pub fn derive_for_device_budget(
        proven_w: Option<u32>,
        proven_g: Option<u32>,
        block_x: u32,
        sg_width: u32,
        split_count: u32,
        direct_kv_regs: bool,
        smem_budget_bytes: u32,
        max_live_scalars: impl Into<Option<u32>>,
    ) -> Option<Self> {
        let sg = sg_width.max(1);
        if block_x < sg || !block_x.is_multiple_of(sg) || !block_x.is_power_of_two() {
            return None;
        }
        let num_sg = block_x / sg;
        if num_sg == 0 {
            return None;
        }
        if proven_w.is_some_and(|w| w > DECODE_W_FAST_CAP) {
            return None;
        }
        let w_cap = proven_w.unwrap_or(DECODE_W_SYMBOLIC_DEFAULT_CAP);
        let k_elems = w_cap.div_ceil(sg).max(1);
        let kv_live_elems = if direct_kv_regs { k_elems } else { 2 * k_elems };
        let g_tile_cap = match max_live_scalars.into() {
            Some(limit) => limit.checked_sub(kv_live_elems)? / (2 * (k_elems + 1)),
            None => proven_g.map_or(DECODE_MAX_G_TILE, |g| g.max(1)),
        };
        if g_tile_cap == 0 {
            return None;
        }
        let g_tile = proven_g.map_or(g_tile_cap, |g| g.max(1).min(g_tile_cap));

        let w_tile_bytes = w_cap.checked_mul(4)?.next_multiple_of(16);
        let warp_sg_slice_bytes = sg.checked_mul(4)?;
        let warp_ml_bytes = if num_sg > 1 {
            num_sg.checked_mul(8)?.next_multiple_of(16)
        } else {
            0
        };
        let avail_for_k = smem_budget_bytes.checked_sub(warp_ml_bytes)?;
        // Phase 3a always stages `qh[0..w_cap]` in `ad_k` (`w_tile_bytes`).
        if avail_for_k < w_tile_bytes {
            return None;
        }
        let (merge_k_chunk, merge_passes, merge_smem_bytes) = if num_sg == 1 {
            (0, 0, 0)
        } else if direct_kv_regs {
            let one_k_all_warps = num_sg.checked_mul(warp_sg_slice_bytes)?;
            if one_k_all_warps == 0 {
                return None;
            }
            // At least 1 k-slice across all subgroups must fit in the real SMEM budget;
            // never clamp 0 to 1!
            let raw_chunk = avail_for_k / one_k_all_warps;
            if raw_chunk == 0 {
                return None;
            }
            // Keep `merge_k_chunk` either exact `k_elems` (single pass) or a power-of-two
            // divisor (balanced passes with minimal SMEM footprint).
            let chunk = if raw_chunk >= k_elems {
                k_elems
            } else {
                1u32 << (31 - raw_chunk.leading_zeros())
            };
            let passes = k_elems.div_ceil(chunk);
            let merge_bytes = chunk.checked_mul(one_k_all_warps)?.next_multiple_of(16);
            if merge_bytes > avail_for_k {
                return None;
            }
            (chunk, passes, merge_bytes)
        } else {
            let warp_w_total = num_sg.checked_mul(w_tile_bytes)?;
            if warp_w_total > avail_for_k {
                return None;
            }
            (k_elems, 1, warp_w_total)
        };

        let plan = Self {
            w_cap,
            g_tile,
            sg_width: sg,
            num_sg,
            split_count: split_count.max(1),
            w_proven_within_cap: proven_w.is_some(),
            direct_kv_regs,
            merge_k_chunk,
            merge_passes,
            merge_smem_bytes,
        };
        // Reject plans whose actual `ad_k` (`Q` staging aliased with cross-warp merge
        // scratch: `k_smem_bytes()`) + `ad_wml` exceeds `smem_budget_bytes`, including
        // single-subgroup (`num_sg == 1`) plans where `merge_smem_bytes == 0` but `ad_k`
        // still requires `w_tile_bytes` (`2048 B` for `W=512`).
        let required_smem = plan.k_smem_bytes().checked_add(warp_ml_bytes)?;
        if required_smem > smem_budget_bytes {
            return None;
        }
        Some(plan)
    }

    /// Derive a register-budgeted decode plan using the conservative default SMEM
    /// occupancy budget ([`DECODE_DEFAULT_SMEM_BUDGET_BYTES`]) and live-scalar ceiling
    /// ([`DECODE_MAX_LIVE_SCALARS`]). Prefer [`Self::derive_for_device_budget`] whenever
    /// a `DeviceSpec` is available.
    pub fn derive(
        proven_w: Option<u32>,
        proven_g: Option<u32>,
        block_x: u32,
        sg_width: u32,
        split_count: u32,
        direct_kv_regs: bool,
    ) -> Option<Self> {
        Self::derive_for_device_budget(
            proven_w,
            proven_g,
            block_x,
            sg_width,
            split_count,
            direct_kv_regs,
            DECODE_DEFAULT_SMEM_BUDGET_BYTES,
            DECODE_MAX_LIVE_SCALARS,
        )
    }
}

/// A cooperative split runs the ordinary reduction and a serial-head merge.
/// The register kernel requires both its priced physical plan and loop evidence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnlineSoftmaxSplitImpl {
    Cooperative,
    Register {
        plan: OnlineSoftmaxDecodePlan,
        loops: seismic_loop_ir::compute::to_loop_ir::RegisterDecodeLoops,
    },
}

/// Generic split-reduction metadata for an online-softmax reduction loop
/// distributed across CTA Z (`grid = [outer1, outer0, split_count]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OnlineSoftmaxSplitSpec {
    pub role: OnlineSoftmaxSplitRole,
    pub exp_base: OnlineSoftmaxExpBase,
    pub split_count: SymExpr,
    pub outer0_extent: SymExpr,
    pub outer1_extent: SymExpr,
    pub split_token_axis: AxisId,
    pub m_tensor: TensorId,
    pub l_tensor: TensorId,
    pub acc_tensor: TensorId,
    pub g_extent: SymExpr,
    pub w_extent: SymExpr,
    /// Trailing all-`-inf` NaN finalizer statements (`for head in 0..G: if m[head] == -inf { l[head] = NaN; acc[head, :] = NaN; }`)
    /// inside the split statement outside `split_token_axis`. In `Partial` with `split_count > 1`,
    /// split 0 records a negative sentinel (`l[head] = -1.0`) when `m[head] == -inf` and splits
    /// `1..S-1` skip the finalizer so empty or `-inf`-only splits never poison `Merge`; `Merge`
    /// restores `(NaN, NaN)` iff the merged `m_max == -inf` and the sentinel was recorded.
    pub neg_inf_nan_finalizer_stmts: Vec<StmtId>,
    /// Non-split fallback statements (e.g. a mutually exclusive `scale < 0` branch) inside the
    /// split statement that mutate `{m, l, acc}` outside `split_token_axis`. In `Partial`, only
    /// `ctaid_z == 0` executes these so `Merge` does not multiply their contribution by `split_count`.
    pub split0_only_stmts: Vec<StmtId>,
    pub implementation: OnlineSoftmaxSplitImpl,
}

impl OnlineSoftmaxSplitSpec {
    pub fn decode_plan(&self) -> Option<OnlineSoftmaxDecodePlan> {
        match self.implementation {
            OnlineSoftmaxSplitImpl::Cooperative => None,
            OnlineSoftmaxSplitImpl::Register { plan, .. } => Some(plan),
        }
    }
}

/// Role of a kernel in a generic 2-stage multi-CTA split of a wide
/// `PartitionedReduce` launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum SplitReduceRole {
    /// Stage 1 (`grid = [P, O, 1]`): each CTA reduces its chunk of `0..V` and
    /// writes its partial state to `partial_tensor[row * P + part]`.
    Partial,
    /// Stage 2 (`grid = [O, 1, 1]`): each CTA merges the `P` partials from
    /// `partial_tensor`, combines with initial carry values, and runs any
    /// fused trailing epilogue nodes.
    Merge,
}

/// Generic 2-stage multi-CTA split specification for wide `PartitionedReduce`
/// launches whose outer CTA count under-fills the GPU (`outer_ctas < 4 * num_sms`)
/// and whose reduction extent is wide (`V >= 4096`).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct SplitReduceSpec {
    pub role: SplitReduceRole,
    pub partitions: SymExpr,
    pub outer_extent: SymExpr,
    pub outer_axis: Option<AxisId>,
    pub partial_tensor: TensorId,
    pub state_len: u32,
}

impl SplitReduceSpec {
    /// True iff this spec represents a nontrivial split (`partitions > 1`,
    /// including a runtime-parameterized split count `SymExpr::Param(_)`).
    pub fn is_split(&self) -> bool {
        !matches!(self.partitions, SymExpr::Const(c) if c <= 1)
    }

    /// Total byte size of `partial_tensor` (`outer_extent * partitions * state_len * 4`).
    pub fn total_bytes_expr(&self) -> SymExpr {
        let per_part = i64::from(self.state_len.max(1)).saturating_mul(4);
        let parts = match &self.partitions {
            SymExpr::Const(c) if *c < 1 => SymExpr::Const(1),
            other => other.clone(),
        };
        SymExpr::Mul(
            Box::new(SymExpr::Mul(
                Box::new(self.outer_extent.clone()),
                Box::new(parts),
            )),
            Box::new(SymExpr::Const(per_part)),
        )
        .simplify()
    }
}

/// One fused kernel launch inside a whole-step [`StepGraph`].
/// Single-owner validated tile geometry and SMEM byte layout for
/// two-contract (`Q @ K^T` + `P @ V`) FlashAttention-2 MMA lowering.
/// Computed once by `seismic-schedule` and consumed verbatim by `seismic-codegen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct FlashAttentionMmaTileLayout {
    pub w_tile: u32,
    pub kv_tile: u32,
    pub q_tile: u32,
    pub packed_g: u32,
    pub is_dynamic_g: bool,
    pub q_rows_active: u32,
    pub q_tile_eff: u32,
    /// Maximum head_dim `W` for which BOTH `Q` (`[q_tile_eff, W]`) and the FP32
    /// output accumulator `O` (`[q_tile_eff, W]`) stay 100% SMEM-resident across
    /// all `kv_blk` iterations (ZERO global `acc_tid` RMW and ZERO `Q` reloads
    /// inside `kv_blk`). `0` only if even a single `w_tile` accumulator exceeds
    /// the CTA SMEM budget; otherwise a positive multiple of `w_tile`.
    pub resident_w: u32,
    /// Width in elements of `q_smem` (`resident_w.max(w_tile)`), stored as
    /// contiguous `[q_tile_eff, w_tile]` panels.
    pub q_smem_w: u32,
    /// Workgroup X extent (`block.x`), guaranteed to be a multiple of the target's
    /// widest hardware subgroup (e.g. 64 on Vulkan Wave32/Wave64, 32 on CUDA/Metal).
    pub block_threads: u32,
    /// Number of independent subgroups per workgroup (`block_threads / subgroup_size`),
    /// each owning disjoint `(m_sub, n_sub)` MMA tiles (never padded idle subgroups).
    pub num_subgroups: u32,
    /// Shared K/V staging tile size `2 * kv_tile * w_tile` rounded up to 16B
    /// alignment (K and V have non-overlapping lifetimes inside `kv_blk`).
    pub fa_v_bytes: u32,
    /// `max(q_tile_eff * w_tile * 4, q_tile_eff * kv_tile * 4)` rounded up to 16B
    /// alignment: aliases `S` (`[q_tile_eff, kv_tile]` FP32 in Phase 4a/4b) and
    /// `PV` (`[q_tile_eff, w_tile]` FP32 in Phase 4c) because their lifetimes are
    /// strictly disjoint and barrier-separated.
    pub fa_pv_bytes: u32,
    /// `max(q_tile_eff * kv_tile * 2, num_subgroups * mma.m * mma.n * 4)` rounded up
    /// to 16B alignment: aliases per-batch `qk_tmp` (`w_blk > 0` in Phase 4a) and
    /// `P` (`[q_tile_eff, kv_tile]` F16/BF16 in Phase 4b/4c).
    pub fa_p_bytes: u32,
    /// SMEM-resident FP32 output accumulator size (`q_tile_eff * resident_w * 4`
    /// rounded up to 16B alignment, or `0` when `resident_w == 0`).
    pub fa_acc_bytes: u32,
    /// Cooperative reduction scratch `(block_threads * 4)` rounded up to 16B alignment
    /// for parallel multi-span divergent fallback dot products.
    pub fa_red_bytes: u32,
    pub total_smem_bytes: u32,
}

impl FlashAttentionMmaTileLayout {
    /// Number of score cells available per lane on the register softmax path.
    pub const REGISTER_SCORE_CELLS: u32 = 16;

    /// Single-owner 2D subgroup tile partition for both `Q @ K^T` and `P @ V` MMA
    /// phases, shared by `seismic-schedule` register accounting and `seismic-codegen`
    /// (`flash_attention_mma`).
    ///
    /// Partitions a `(num_m, num_n)` MMA tile grid across `num_subgroups` (a power of
    /// two dividing `num_m * num_n`) into `(warps_m, warps_n)` maximizing `warps_m`
    /// so each subgroup spans as many N-tiles as possible (maximizing A-fragment reuse).
    pub fn subgroup_2d_grid(num_m: u32, num_n: u32, num_subgroups: u32) -> (u32, u32) {
        let mut warps_m = num_subgroups.min(num_m.next_power_of_two());
        while warps_m > 1 && (num_m % warps_m != 0 || num_n % (num_subgroups / warps_m) != 0) {
            warps_m /= 2;
        }
        let warps_n = (num_subgroups / warps_m).max(1);
        debug_assert!(num_m % warps_m == 0 && num_n % warps_n == 0);
        (warps_m.max(1), warps_n)
    }

    /// Validate and compute the exact CTA-local tile geometry and SMEM byte
    /// layout for ONE concrete `(q_tile, kv_tile, packed_g, is_dynamic_g,
    /// w_tile, resident_w)` candidate.
    ///
    /// Single owner of FA2 tile divisibility, subgroup work assignment, SMEM
    /// slot byte sizing, and CTA SMEM capacity enforcement — shared by both
    /// `providers::reduce_attention` candidate formation (BEFORE costing) and
    /// `FlashAttentionMmaPlan` construction.
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        mma_spec: &MatrixAtomSpec,
        subgroup_size: u32,
        block_threads: u32,
        q_tile: u32,
        kv_tile: u32,
        packed_g: u32,
        is_dynamic_g: bool,
        w_tile: u32,
        resident_w: u32,
        max_smem_bytes_per_cta: u32,
    ) -> Result<Self, String> {
        Self::try_new_with_o_in_smem(
            mma_spec,
            subgroup_size,
            block_threads,
            q_tile,
            kv_tile,
            packed_g,
            is_dynamic_g,
            w_tile,
            resident_w,
            resident_w > 0,
            max_smem_bytes_per_cta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_new_with_o_in_smem(
        mma_spec: &MatrixAtomSpec,
        subgroup_size: u32,
        block_threads: u32,
        q_tile: u32,
        kv_tile: u32,
        packed_g: u32,
        is_dynamic_g: bool,
        w_tile: u32,
        resident_w: u32,
        o_in_smem: bool,
        max_smem_bytes_per_cta: u32,
    ) -> Result<Self, String> {
        Self::for_product_with_o_in_smem(
            Some(mma_spec),
            subgroup_size,
            block_threads,
            q_tile,
            kv_tile,
            packed_g,
            is_dynamic_g,
            w_tile,
            resident_w,
            o_in_smem,
            max_smem_bytes_per_cta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_product(
        matrix: Option<&MatrixAtomSpec>,
        subgroup_size: u32,
        block_threads: u32,
        q_tile: u32,
        kv_tile: u32,
        packed_g: u32,
        is_dynamic_g: bool,
        w_tile: u32,
        resident_w: u32,
        max_smem_bytes_per_cta: u32,
    ) -> Result<Self, String> {
        Self::for_product_with_o_in_smem(
            matrix,
            subgroup_size,
            block_threads,
            q_tile,
            kv_tile,
            packed_g,
            is_dynamic_g,
            w_tile,
            resident_w,
            resident_w > 0,
            max_smem_bytes_per_cta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn for_product_with_o_in_smem(
        matrix: Option<&MatrixAtomSpec>,
        subgroup_size: u32,
        block_threads: u32,
        q_tile: u32,
        kv_tile: u32,
        packed_g: u32,
        is_dynamic_g: bool,
        w_tile: u32,
        resident_w: u32,
        o_in_smem: bool,
        max_smem_bytes_per_cta: u32,
    ) -> Result<Self, String> {
        if o_in_smem && resident_w == 0 {
            return Err("FlashAttentionMma o_in_smem=true requires resident_w > 0".into());
        }
        if subgroup_size == 0 {
            return Err("FlashAttention requires a positive subgroup width".into());
        }
        let sg = subgroup_size;
        if block_threads < sg || !block_threads.is_power_of_two() || block_threads % sg != 0 {
            return Err(format!(
                "FlashAttentionMma block_threads={block_threads} must be a power of two >= and divisible by subgroup_size={sg}"
            ));
        }
        let num_subgroups = block_threads / sg;
        if q_tile == 0 || packed_g == 0 {
            return Err(format!(
                "FlashAttentionMma invalid q_tile={q_tile}, packed_g={packed_g}"
            ));
        }
        let q_rows_active = q_tile.checked_mul(packed_g).ok_or("FA2 packed row overflow")?;
        let (q_tile_eff, qk_tmp_min_bytes) = match matrix {
            None => {
                // Four lane rows each own four query rows. Consecutive lane
                // columns own disjoint key and output slices, including
                // the scalar tail of an odd number of columns per lane.
                if !matches!(sg, 32 | 64) || q_rows_active != 16 || resident_w != 0
                    || kv_tile == 0 || kv_tile % (block_threads / 4) != 0
                    || w_tile == 0 || w_tile % (block_threads / 4) != 0
                {
                    return Err(format!(
                        "invalid FA2 SIMT layout: {q_rows_active} rows, KV={kv_tile}, W={w_tile}, resident={resident_w}, {block_threads} threads, subgroup={sg}"
                    ));
                }
                (16, 0)
            }
            Some(mma_spec) => {
                if kv_tile == 0 || kv_tile % mma_spec.n != 0 || kv_tile % mma_spec.k != 0 {
                    return Err(format!(
                        "FlashAttentionMma tile geometry mismatch: kv_tile={kv_tile}, mma={mma_spec:?}"
                    ));
                }
                let gcd = |mut a: u32, mut b: u32| -> u32 {
                    while b != 0 {
                        let t = a % b;
                        a = b;
                        b = t;
                    }
                    a.max(1)
                };
                let w_step = (mma_spec.k / gcd(mma_spec.k, mma_spec.n)).saturating_mul(mma_spec.n);
                if w_tile == 0 || w_tile % w_step != 0 {
                    return Err(format!(
                        "FlashAttentionMma w_tile={w_tile} must be a positive multiple of lcm(k={}, n={})={w_step}",
                        mma_spec.k, mma_spec.n
                    ));
                }
                if resident_w > 0 && (resident_w < w_tile || resident_w % w_tile != 0) {
                    return Err(format!(
                        "FlashAttentionMma resident_w={resident_w} must be 0 or a positive multiple of w_tile={w_tile}"
                    ));
                }

                let q_tile_eff = q_rows_active.next_multiple_of(mma_spec.m);
                let qk_tmp_min_bytes = match mma_spec.scope {
                    seismic_operand::MatrixAtomScope::Threadgroup { simdgroups } => {
                        let coop_sgs = u32::from(simdgroups.get());
                        if !coop_sgs.is_power_of_two()
                            || block_threads != coop_sgs.saturating_mul(sg)
                        {
                            return Err(format!(
                                "FlashAttentionMma cooperative Threadgroup tile requires \
                                 block_threads={} ({coop_sgs}x{sg}), got {block_threads}",
                                coop_sgs.saturating_mul(sg)
                            ));
                        }
                        // All `coop_sgs` cooperate on ONE `(m, n)` tile at a time, so `qk_tmp`
                        // needs exactly one `(m, n)` F32 tile rather than `num_subgroups` tiles.
                        u64::from(mma_spec.m) * u64::from(mma_spec.n) * 4
                    }
                    seismic_operand::MatrixAtomScope::Subgroup => {
                        let num_m = q_tile_eff / mma_spec.m;
                        let num_n_qk = kv_tile / mma_spec.n;
                        let total_qk_tiles = num_m.saturating_mul(num_n_qk);
                        let num_n_pv = w_tile / mma_spec.n;
                        let total_pv_tiles = num_m.saturating_mul(num_n_pv);
                        if total_qk_tiles < num_subgroups
                            || total_qk_tiles % num_subgroups != 0
                            || total_pv_tiles < num_subgroups
                            || total_pv_tiles % num_subgroups != 0
                        {
                            return Err(format!(
                                "FlashAttentionMma cannot assign independent tiles to {num_subgroups} subgroups \
                                 (qk_tiles={total_qk_tiles}, pv_tiles={total_pv_tiles}, q_tile_eff={q_tile_eff}, kv_tile={kv_tile}, w_tile={w_tile})"
                            ));
                        }
                        u64::from(num_subgroups) * u64::from(mma_spec.m) * u64::from(mma_spec.n) * 4
                    }
                    other @ (seismic_operand::MatrixAtomScope::Thread
                    | seismic_operand::MatrixAtomScope::Warpgroup { .. }
                    | seismic_operand::MatrixAtomScope::CtaGroup { .. }) => {
                        return Err(format!(
                            "FlashAttentionMma does not support matrix atom scope {other:?}"
                        ));
                    }
                };

                (q_tile_eff, qk_tmp_min_bytes)
            }
        };
        let align16 = |bytes: u64| -> u64 { (bytes + 15) & !15 };
        let fa_red_bytes = u32::try_from(u64::from(block_threads) * 4)
            .map_err(|_| "FlashAttentionMma fa_red_bytes overflow".to_string())?
            .next_multiple_of(16);
        let kv_meta_bytes = align16(u64::from(kv_tile) * 4);
        let q_vis_bytes = align16(u64::from(q_tile) * 4);

        let fa_v_bytes_raw = 2u64 * u64::from(kv_tile) * u64::from(w_tile);
        let fa_v_bytes = u32::try_from(fa_v_bytes_raw)
            .map_err(|_| "FlashAttentionMma fa_v_bytes overflow".to_string())?
            .next_multiple_of(16);

        // `fa_spv` aliases `S` (`[q_tile_eff, kv_tile] * 4`) in Phase 4a/4b and
        // `PV` (`[q_tile_eff, w_tile] * 4`) in Phase 4c (strictly disjoint lifetimes).
        let fa_pv_bytes_raw = (u64::from(q_tile_eff) * u64::from(w_tile) * 4)
            .max(u64::from(q_tile_eff) * u64::from(kv_tile) * 4);
        let fa_pv_bytes = u32::try_from(fa_pv_bytes_raw)
            .map_err(|_| "FlashAttentionMma fa_pv_bytes overflow".to_string())?
            .next_multiple_of(16);

        // `fa_p` aliases per-batch `qk_tmp` (`w_blk > 0` in Phase 4a) and
        // `P` (`[q_tile_eff, kv_tile] * 2` in Phase 4b/4c).
        let fa_p_bytes_raw =
            (u64::from(q_tile_eff) * u64::from(kv_tile) * 2).max(qk_tmp_min_bytes);
        let fa_p_bytes = u32::try_from(fa_p_bytes_raw)
            .map_err(|_| "FlashAttentionMma fa_p_bytes overflow".to_string())?
            .next_multiple_of(16);

        let stat_vec_bytes = align16(u64::from(q_tile_eff) * 4);
        let base_smem: u64 = u64::from(fa_v_bytes)
            + u64::from(fa_pv_bytes)
            + u64::from(fa_p_bytes)
            + 3 * stat_vec_bytes // m_smem + l_smem + so_smem
            + 2 * kv_meta_bytes  // elem_smem + tag_smem
            + 3 * q_vis_bytes    // vis_start_smem + vis_end_smem + row_ord_base_smem
            + u64::from(fa_red_bytes); // red_smem

        let q_smem_w = resident_w.max(w_tile);
        let q_bytes = align16(u64::from(q_tile_eff) * u64::from(q_smem_w) * 2);
        let fa_acc_bytes = if o_in_smem {
            u32::try_from(align16(
                u64::from(q_tile_eff) * u64::from(resident_w) * 4,
            ))
            .map_err(|_| "FlashAttentionMma fa_acc_bytes overflow".to_string())?
        } else {
            0
        };
        let req_smem: u64 = base_smem + q_bytes + u64::from(fa_acc_bytes);
        let smem_cap = u64::from(max_smem_bytes_per_cta);
        if req_smem > smem_cap {
            return Err(format!(
                "FlashAttentionMma requires {req_smem}B SMEM > CTA limit {max_smem_bytes_per_cta}B"
            ));
        }

        Ok(Self {
            w_tile,
            kv_tile,
            q_tile,
            packed_g,
            is_dynamic_g,
            q_rows_active,
            q_tile_eff,
            resident_w,
            q_smem_w,
            block_threads,
            num_subgroups,
            fa_v_bytes,
            fa_pv_bytes,
            fa_p_bytes,
            fa_acc_bytes,
            fa_red_bytes,
            total_smem_bytes: req_smem as u32,
        })
    }
}

/// Both products execute the same tiled online softmax. Only a real
/// matrix atom authorizes cooperative matrix operations.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum FlashAttentionProduct {
    Matrix(MatrixAtomSpec),
    Simt,
}

impl From<MatrixAtomSpec> for FlashAttentionProduct {
    fn from(atom: MatrixAtomSpec) -> Self {
        Self::Matrix(atom)
    }
}

/// Two-contract (`Q @ K^T` + `P @ V`) FlashAttention-2 MMA lowering plan attached
/// directly to a `ScheduledKernel` from `PlanGraph` + `LoweredFlashAttentionTiledMeta`.
#[derive(Clone, Debug, PartialEq)]
pub struct FlashAttentionMmaPlan {
    pub product: FlashAttentionProduct,
    pub subgroup_size: u32,
    pub layout: FlashAttentionMmaTileLayout,
    pub meta: seismic_loop_ir::compute::to_loop_ir::LoweredFlashAttentionTiledMeta,
}

impl FlashAttentionMmaPlan {
    /// Construct a [`FlashAttentionMmaPlan`] directly from a schedule-committed
    /// [`FlashAttentionMmaTileLayout`] (resolved once in `providers::reduce_attention`
    /// BEFORE costing) and lowered [`LoweredFlashAttentionTiledMeta`], without
    /// running any second independent `packed_g`/`w_tile`/residency search.
    ///
    /// Fails closed on any inconsistency between `committed_layout` and `meta`
    /// or `max_smem_bytes_per_cta`.
    pub fn from_committed_layout(
        product: impl Into<FlashAttentionProduct>,
        subgroup_size: u32,
        committed_layout: FlashAttentionMmaTileLayout,
        meta: seismic_loop_ir::compute::to_loop_ir::LoweredFlashAttentionTiledMeta,
        max_smem_bytes_per_cta: u32,
    ) -> Result<Self, String> {
        Self::from_committed_layout_with_known_w(
            product,
            subgroup_size,
            committed_layout,
            meta,
            max_smem_bytes_per_cta,
            None,
        )
    }

    pub fn from_committed_layout_with_known_w(
        product: impl Into<FlashAttentionProduct>,
        subgroup_size: u32,
        committed_layout: FlashAttentionMmaTileLayout,
        meta: seismic_loop_ir::compute::to_loop_ir::LoweredFlashAttentionTiledMeta,
        max_smem_bytes_per_cta: u32,
        known_head_dim_w: Option<u32>,
    ) -> Result<Self, String> {
        if committed_layout.q_tile != meta.q_tile {
            return Err(format!(
                "FlashAttentionMma committed q_tile={} mismatches lowered meta.q_tile={}",
                committed_layout.q_tile, meta.q_tile
            ));
        }
        if committed_layout.kv_tile != meta.kv_tile {
            return Err(format!(
                "FlashAttentionMma committed kv_tile={} mismatches lowered meta.kv_tile={}",
                committed_layout.kv_tile, meta.kv_tile
            ));
        }
        match meta.w_extent.simplify() {
            SymExpr::Const(w) if w > 0 => {
                let wu = u32::try_from(w)
                    .map_err(|_| format!("FlashAttentionMma W={w} exceeds u32"))?;
                if committed_layout.w_tile == 0 || wu % committed_layout.w_tile != 0 {
                    return Err(format!(
                        "FlashAttentionMma committed w_tile={} does not evenly divide static W={wu}",
                        committed_layout.w_tile
                    ));
                }
            }
            SymExpr::Const(w) => {
                return Err(format!("FlashAttentionMma invalid non-positive W={w}"));
            }
            _ => {
                if let Some(wu) = known_head_dim_w.filter(|&w| w > 0) {
                    if committed_layout.w_tile == 0 || wu % committed_layout.w_tile != 0 {
                        return Err(format!(
                            "FlashAttentionMma committed w_tile={} does not evenly divide known W={wu}",
                            committed_layout.w_tile
                        ));
                    }
                } else if committed_layout.w_tile == 0 || 32 % committed_layout.w_tile != 0 {
                    return Err(format!(
                        "FlashAttentionMma committed w_tile={} must divide 32 for symbolic W",
                        committed_layout.w_tile
                    ));
                }
            }
        }
        let is_dynamic_g = if meta.g_axis.is_none() {
            if committed_layout.packed_g != 1 {
                return Err(format!(
                    "FlashAttentionMma committed packed_g={} requires a GQA axis, but meta.g_axis is None",
                    committed_layout.packed_g
                ));
            }
            false
        } else {
            match meta.g_extent.simplify() {
                SymExpr::Const(g) if g > 0 => {
                    let gu = u32::try_from(g)
                        .map_err(|_| format!("FlashAttentionMma G={g} exceeds u32"))?;
                    if committed_layout.packed_g > gu {
                        return Err(format!(
                            "FlashAttentionMma committed packed_g={} exceeds static G={gu}",
                            committed_layout.packed_g
                        ));
                    }
                    committed_layout.packed_g < gu
                }
                SymExpr::Const(g) => {
                    return Err(format!("FlashAttentionMma invalid non-positive G={g}"));
                }
                _ => true,
            }
        };

        let product = product.into();
        let verified = FlashAttentionMmaTileLayout::for_product_with_o_in_smem(
            match &product {
                FlashAttentionProduct::Simt => None,
                FlashAttentionProduct::Matrix(atom) => Some(atom),
            },
            subgroup_size,
            committed_layout.block_threads,
            committed_layout.q_tile,
            committed_layout.kv_tile,
            committed_layout.packed_g,
            is_dynamic_g,
            committed_layout.w_tile,
            committed_layout.resident_w,
            committed_layout.fa_acc_bytes > 0,
            max_smem_bytes_per_cta,
        )?;
        // Every geometry and SMEM byte field must match the committed layout identically.
        let mut expected = committed_layout;
        expected.is_dynamic_g = is_dynamic_g;
        if verified != expected {
            return Err(format!(
                "FlashAttentionMma committed layout mismatch: verified={verified:?}, committed={committed_layout:?}"
            ));
        }

        Ok(Self {
            product,
            subgroup_size: subgroup_size.max(1),
            layout: verified,
            meta,
        })
    }

    /// Validate tile divisibility (`w_tile` evenly divides `W`, `kv_tile` evenly divisible by
    /// `mma.n`/`mma.k`), select Pareto-optimal `(packed_g, is_dynamic_g, w_tile, resident_w)`
    /// maximizing SMEM residency (`resident_w`) first, then GQA head packing (`packed_g`),
    /// then `w_tile`, and verify total CTA SMEM against `max_smem_bytes_per_cta`. Fails closed
    /// on any mismatch.
    pub fn new_validated(
        mma_spec: MatrixAtomSpec,
        subgroup_size: u32,
        min_block_x: u32,
        meta: seismic_loop_ir::compute::to_loop_ir::LoweredFlashAttentionTiledMeta,
        max_smem_bytes_per_cta: u32,
    ) -> Result<Self, String> {
        Self::new_validated_with_sm_smem(
            mma_spec,
            subgroup_size,
            min_block_x,
            meta,
            max_smem_bytes_per_cta,
            max_smem_bytes_per_cta,
        )
    }

    /// Same as [`Self::new_validated`], additionally taking per-SM/core shared-memory
    /// capacity (`max_smem_bytes_per_sm`) so GQA head packing (`packed_g > 1`) is ranked
    /// against actual per-SM CTA residency (`max_smem_bytes_per_sm / total_smem_bytes`).
    pub fn new_validated_with_sm_smem(
        mma_spec: MatrixAtomSpec,
        subgroup_size: u32,
        min_block_x: u32,
        meta: seismic_loop_ir::compute::to_loop_ir::LoweredFlashAttentionTiledMeta,
        max_smem_bytes_per_cta: u32,
        max_smem_bytes_per_sm: u32,
    ) -> Result<Self, String> {
        let sg = subgroup_size.max(1);
        let block_threads = match mma_spec.scope {
            seismic_operand::MatrixAtomScope::Threadgroup { simdgroups } => {
                u32::from(simdgroups.get()).saturating_mul(sg)
            }
            seismic_operand::MatrixAtomScope::Subgroup => min_block_x.max(sg),
            other @ (seismic_operand::MatrixAtomScope::Thread
            | seismic_operand::MatrixAtomScope::Warpgroup { .. }
            | seismic_operand::MatrixAtomScope::CtaGroup { .. }) => {
                return Err(format!(
                    "FlashAttentionMma does not support matrix atom scope {other:?}"
                ));
            }
        };
        if !block_threads.is_power_of_two() || block_threads % sg != 0 {
            return Err(format!(
                "FlashAttentionMma block_threads={block_threads} must be a power of two divisible by subgroup_size={sg}"
            ));
        }
        let gcd = |mut a: u32, mut b: u32| -> u32 {
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a.max(1)
        };
        let w_step = (mma_spec.k / gcd(mma_spec.k, mma_spec.n)).saturating_mul(mma_spec.n);
        let (static_w_u32, w_tile_cands): (Option<u32>, Vec<u32>) = match meta.w_extent.simplify() {
            SymExpr::Const(w) if w > 0 => {
                let wu = u32::try_from(w)
                    .map_err(|_| format!("FlashAttentionMma W={w} exceeds u32"))?;
                let cands: Vec<u32> = [64u32, 32, 16, 8]
                    .into_iter()
                    .filter(|&cand| cand % w_step == 0 && wu % cand == 0)
                    .collect();
                if cands.is_empty() {
                    return Err(format!(
                        "FlashAttentionMma static W={wu} has no legal divisor multiple of lcm(k={}, n={})={w_step}",
                        mma_spec.k, mma_spec.n
                    ));
                }
                (Some(wu), cands)
            }
            SymExpr::Const(w) => {
                return Err(format!("FlashAttentionMma invalid non-positive W={w}"));
            }
            _ => {
                // Symbolic head_dim W (guaranteed `% 32 == 0` by `attention_kv`'s `where` clause).
                if 32 % w_step != 0 {
                    return Err(format!(
                        "FlashAttentionMma symbolic W requires lcm(k={}, n={})={w_step} dividing 32",
                        mma_spec.k, mma_spec.n
                    ));
                }
                (None, vec![32u32])
            }
        };

        let kv_tile = meta.kv_tile;
        if kv_tile == 0 || kv_tile % mma_spec.n != 0 || kv_tile % mma_spec.k != 0 {
            return Err(format!(
                "FlashAttentionMma tile geometry mismatch: kv_tile={kv_tile}, mma={mma_spec:?}"
            ));
        }

        let q_tile = meta.q_tile;
        let g_cands: Vec<(u32, bool)> = if meta.g_axis.is_none() {
            vec![(1, false)]
        } else {
            match meta.g_extent.simplify() {
                SymExpr::Const(g) if g > 0 => {
                    let gu = u32::try_from(g)
                        .map_err(|_| format!("FlashAttentionMma G={g} exceeds u32"))?;
                    let mut v = Vec::new();
                    if q_tile.saturating_mul(gu) <= 64 {
                        v.push((gu, false));
                    }
                    for cand in [4u32, 2, 1] {
                        if cand < gu && q_tile.saturating_mul(cand) <= 64 {
                            v.push((cand, true));
                        }
                    }
                    if v.is_empty() {
                        v.push((1, true));
                    }
                    v
                }
                SymExpr::Const(g) => {
                    return Err(format!("FlashAttentionMma invalid non-positive G={g}"));
                }
                _ => {
                    let mut v: Vec<(u32, bool)> = [4u32, 2, 1]
                        .into_iter()
                        .filter(|&cand| q_tile.saturating_mul(cand) <= 64)
                        .map(|cand| (cand, true))
                        .collect();
                    if v.is_empty() {
                        v.push((1, true));
                    }
                    v
                }
            }
        };

        let smem_cap = u64::from(max_smem_bytes_per_cta);
        let sm_smem = u64::from(max_smem_bytes_per_sm.max(max_smem_bytes_per_cta));
        let occupancy_smem_cap = if max_smem_bytes_per_cta <= 32 * 1024 {
            (sm_smem / 2).min(smem_cap)
        } else {
            smem_cap
        };

        let mut best_layout: Option<FlashAttentionMmaTileLayout> = None;
        let mut last_err: Option<String> = None;

        for &(packed_g, is_dynamic_g) in &g_cands {
            for &w_tile in &w_tile_cands {
                let try_layout = |res_w: u32, cap: u32| {
                    FlashAttentionMmaTileLayout::try_new(
                        &mma_spec,
                        sg,
                        block_threads,
                        q_tile,
                        kv_tile,
                        packed_g,
                        is_dynamic_g,
                        w_tile,
                        res_w,
                        cap,
                    )
                };
                let cand = if let Some(wu) = static_w_u32 {
                    match try_layout(wu, max_smem_bytes_per_cta) {
                        Ok(l) => l,
                        Err(_) => match try_layout(0, max_smem_bytes_per_cta) {
                            Ok(l) => l,
                            Err(err) => {
                                last_err = Some(err);
                                continue;
                            }
                        },
                    }
                } else {
                    // Symbolic `W`: prefer the largest `resident_w` (`<= 128`) that preserves
                    // `>= 2` CTAs/SM occupancy (`<= sm_smem / 2`), falling back to `smem_cap`
                    // and then `resident_w = 0` only if needed.
                    let occ_cap_u32 = occupancy_smem_cap.min(u64::from(u32::MAX)) as u32;
                    let picked = [128u32, 64, 32]
                        .into_iter()
                        .find_map(|rw| try_layout(rw, occ_cap_u32).ok())
                        .or_else(|| {
                            [128u32, 64, 32]
                                .into_iter()
                                .find_map(|rw| try_layout(rw, max_smem_bytes_per_cta).ok())
                        });
                    match picked {
                        Some(l) => l,
                        None => match try_layout(0, max_smem_bytes_per_cta) {
                            Ok(l) => l,
                            Err(err) => {
                                last_err = Some(err);
                                continue;
                            }
                        },
                    }
                };
                // Pareto priority:
                // 1. Occupancy headroom: only admit `packed_g > 1` when it keeps per-SM
                //    residency `>= 2` CTAs/SM AND stays within `max_smem_bytes_per_cta / 2`
                //    (prevents collapsing occupancy + multiplying `w_blk > 0` work on 32 KiB
                //    Metal Apple8 and 64 KiB Vulkan RDNA3 while admitting `packed_g >= 2` on
                //    >= 96 KiB CUDA targets).
                // 2. Largest `resident_w` (eliminating global `Q`/`O` spills inside `kv_blk`!)
                // 3. Largest `packed_g` (eliminating redundant `G×` K/V reloads when headroom holds!)
                // 4. Largest `w_tile` (minimizing `num_w_tiles` iterations & barrier overhead!)
                let key = |l: &FlashAttentionMmaTileLayout| {
                    let b = u64::from(l.total_smem_bytes.max(1));
                    let ctas_per_sm = sm_smem / b;
                    let packing_headroom_ok =
                        l.packed_g == 1 || (ctas_per_sm >= 2 && b <= smem_cap / 2);
                    (packing_headroom_ok, l.resident_w, l.packed_g, l.w_tile)
                };
                let is_better = match best_layout {
                    None => true,
                    Some(ref cur) => key(&cand) > key(cur),
                };
                if is_better {
                    best_layout = Some(cand);
                }
            }
        }

        let layout = best_layout.ok_or_else(|| {
            last_err.unwrap_or_else(|| "FlashAttentionMma found no legal tile layout".to_string())
        })?;
        Ok(Self {
            product: mma_spec.into(),
            subgroup_size,
            layout,
            meta,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledKernel {
    graph: ScheduledGraph,
    grid: DispatchGrid,
    block: [u32; 3],
    budget: ResourceBudget,
    required_min_ctas_per_sm: u32,
    bind_requirements: Vec<TensorBindRequirement>,
    in_dispatch_wait: Option<ProtocolNode>,
    sync_protocol: KernelSyncProtocol,
    multi_row_warp_mapping: Option<MultiRowWarpMapping>,
    coordinate_map: ScheduledCoordinateMap,
    tile_pipeline: Option<TilePipelineSpec>,
    online_softmax_split: Option<OnlineSoftmaxSplitSpec>,
    split_reduce: Option<SplitReduceSpec>,
    prequant_acts: Vec<CpuActPreQuantSpec>,
    flash_attention_mma: Option<FlashAttentionMmaPlan>,
    /// Optional proven head-dimension `(w_extent_sym, w_val)` (`W = 2*P + S`) for CTA-local
    /// SMEM scratch promotion without emitting a dead global fallback. Only scratches whose
    /// exact innermost extent matches `w_extent_sym` may rely on `w_val`.
    known_head_dim_w: Option<(SymExpr, u32)>,
    /// Any strict producer in this launch constrains backend-wide math flags.
    exact_math: bool,
    has_checks: bool,
    /// Chosen typed alternative when constructed via [`ScheduledKernel::from_resolved_alternative`].
    resolved_alternative: Option<crate::planning::providers::ExecutableAlternative>,
    /// Ordered execution phases belonging to this launch from the winning [`LaunchPayloadSpec`].
    resolved_phases: Vec<crate::planning::providers::ExecutionPhaseSpec>,
    /// Solved CTA-local SMEM layout from `solve_launch_local_layout`.
    local_layout: Option<crate::scratch::LaunchLocalSmemLayout>,
    /// Derived synchronization fences from `solve_launch_local_layout`.
    derived_fences: Vec<crate::scratch::DerivedFence>,
    /// Provenance `StmtId`s of trivial store nodes absorbed into a `Contract`
    /// node (`node_index -> Vec<StmtId>`), kept separate from executable
    /// `Contract.stmts`.
    absorbed_node_stmts: std::collections::BTreeMap<usize, Vec<StmtId>>,
}

/// Realized per-CTA barrier demands for a launch, separating workgroup barriers
/// (`bar.sync` / `threadgroup_barrier`) from subgroup barriers (`bar.warp.sync` /
/// `simdgroup_barrier`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RealizedCtaBarriers {
    pub workgroup: crate::planner::EventDemand,
    pub subgroup: crate::planner::EventDemand,
}

/// Single owned winning launch payload handed to [`PlanBuilder::push_resolved_launch`]
/// and [`ScheduledKernel::from_resolved_alternative`].
///
/// Consolidates the chosen [`ExecutableAlternative`], its per-launch
/// [`LaunchPayloadSpec`] (including ordered `phases`), solved
/// [`LaunchLocalSmemLayout`], [`DerivedFence`]s, and derived launch geometry/budget
/// so every [`ScheduledKernel`] field is populated from one resolved authority.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedLaunchPayload {
    exact_math: bool,
    has_checks: bool,
    pub alternative: crate::planning::providers::ExecutableAlternative,
    pub launch_payload: crate::planning::providers::LaunchPayloadSpec,
    pub local_layout: crate::scratch::LaunchLocalSmemLayout,
    pub derived_fences: Vec<crate::scratch::DerivedFence>,
    pub grid: DispatchGrid,
    pub block: [u32; 3],
    pub budget: ResourceBudget,
    /// Optional single-owner MMA tile pipeline derived directly from `TypedOpExecutionPayload`.
    pub tile_pipeline: Option<TilePipelineSpec>,
    /// Optional multi-row-per-warp cooperative mapping derived directly from `TypedOpExecutionPayload`.
    pub multi_row_warp_mapping: Option<MultiRowWarpMapping>,
    /// Optional explicit coordinate map override for resolved launches.
    pub coordinate_map_override: Option<ScheduledCoordinateMap>,
    /// Optional Split-KV online-softmax launch specification derived directly from
    /// `ReduceAttentionPayload::DecodeSplitKv`.
    pub online_softmax_split: Option<OnlineSoftmaxSplitSpec>,
    /// Optional multi-CTA split-reduce specification derived directly from
    /// `ReduceAttentionPayload::PartitionedReduce`.
    pub split_reduce: Option<SplitReduceSpec>,
    /// Optional FlashAttention-2 two-MMA launch plan derived directly from
    /// `ReduceAttentionPayload::Fa2Prefill`.
    pub flash_attention_mma: Option<FlashAttentionMmaPlan>,
    /// Optional proven head-dim specialization `(w_extent, w_val)` for attention
    /// launches.
    pub known_head_dim_w: Option<(SymExpr, u32)>,
}

impl ResolvedLaunchPayload {
    /// Projection of source arithmetic demands onto all producers actually
    /// emitted in this launch, including rematerialized setup statements.
    pub fn require_exact_math(&mut self) {
        self.exact_math = true;
    }

    /// A checked launch requires a host decision before any successor issues.
    pub fn require_check_completion(&mut self) {
        self.has_checks = true;
    }

    /// Project one body quote onto the actual participant grid. Pending
    /// workspace placement cannot establish that inter-visit reuse is free.
    pub fn grid_stride_barriers(
        &self,
        graph: &ScheduledGraph,
        scratch_pending: bool,
        facts: &crate::planning::ValEquiv,
    ) -> Result<crate::planner::EventDemand, String> {
        self.project_body_barriers(
            self.launch_payload.physical_spec.dynamic_barriers_per_cta,
            graph,
            scratch_pending,
            facts,
        )
    }

    fn project_body_barriers(
        &self,
        body: crate::planner::EventDemand,
        graph: &ScheduledGraph,
        scratch_pending: bool,
        facts: &crate::planning::ValEquiv,
    ) -> Result<crate::planner::EventDemand, String> {
        let map = self.coordinate_map_override.as_ref()
            .expect("grid-stride pricing follows geometry resolution");
        let spec = &self.launch_payload.physical_spec;
        let shared = if spec.block_threads <= 1 {
            Some(false)
        } else if self.budget.smem_bytes > 0 || self.tile_pipeline.is_some() {
            Some(true)
        } else if scratch_pending || self.split_reduce.is_some()
            || map.may_use_cta_partials(graph, self.block[0], self.online_softmax_split.is_some())
            || graph.nodes.iter().flat_map(|n| &n.outputs)
                .any(|edge| matches!(edge.residency, ValueResidency::Shared { .. }))
        {
            None
        } else {
            Some(false)
        };
        map.grid_stride_barriers(body, shared, facts)
    }

    fn project_subgroup_barriers(
        &self,
        body: crate::planner::EventDemand,
        facts: &crate::planning::ValEquiv,
    ) -> Result<crate::planner::EventDemand, String> {
        use crate::planner::EventDemand;
        if matches!(body, EventDemand::Inapplicable | EventDemand::Exact(0)) {
            return Ok(body);
        }
        let map = self
            .coordinate_map_override
            .as_ref()
            .expect("grid-stride pricing follows geometry resolution");
        map.grid_stride_barriers(body, Some(false), facts)
    }

    /// Single-owner CTA workgroup and subgroup barrier accounting for a realized
    /// launch.
    ///
    /// Reconciles:
    /// - Provider-quoted barriers for specialized pipelines (`Contract`,
    ///   `PartitionedReduce`, `FlashAttentionMma`, `OnlineSoftmaxSplit`,
    ///   `SplitReduce`, `ChunkedWy`, `MatrixChunkedWy`, `PreQuantizeActI8`),
    /// - Inter-node `NodeBoundaryBarrier`s (`Shared` | `Global`, always workgroup
    ///   barriers) using the exact same predicate consumed by SIMT lowering,
    /// - Intra-node CTA-coop `par for` / reduction / guarded-branch barriers
    ///   (`EventDemand::Exact(n)` for unconditional barriers;
    ///   `EventDemand::Conditional(n)` for barriers executed only on a guarded
    ///   branch unless `present_indices` proves all rows take that arm). When
    ///   `block_threads <= subgroup_width`, SIMT lowering emits `coop_barrier` as
    ///   `subgroup_barrier` (`bar.warp.sync`) rather than `workgroup_barrier`, so
    ///   intra-node barriers are routed to `subgroup` while `workgroup` carries
    ///   only inter-node / grid-stride barriers,
    /// - Grid-stride inter-visit shared reuse fences.
    pub fn compute_realized_cta_barriers(
        &self,
        graph: &ScheduledGraph,
        program: &seismic_loop_ir::LoopProgram,
        present_indices: &std::collections::BTreeMap<TensorId, u64>,
        scratch_pending: bool,
        is_cpu: bool,
        facts: &crate::planning::ValEquiv,
    ) -> Result<RealizedCtaBarriers, String> {
        use crate::planner::EventDemand;
        if is_cpu {
            return Ok(RealizedCtaBarriers {
                workgroup: EventDemand::Exact(0),
                subgroup: EventDemand::Inapplicable,
            });
        }
        let existing_sg = self
            .launch_payload
            .physical_spec
            .instruction_demand
            .subgroup_barriers;
        let is_generic_parallel_or_control = self.tile_pipeline.is_none()
            && self.multi_row_warp_mapping.is_none()
            && self.flash_attention_mma.is_none()
            && self.online_softmax_split.is_none()
            && self.split_reduce.is_none()
            && graph.nodes.iter().all(|n| {
                matches!(
                    n.kind,
                    ScheduledNodeKind::ExactOrderedParallelOut { .. }
                        | ScheduledNodeKind::ControlOrScalar { .. }
                )
            });

        if !is_generic_parallel_or_control {
            let mut subgroup = existing_sg;
            if let Some(OnlineSoftmaxSplitSpec {
                role: OnlineSoftmaxSplitRole::Partial,
                g_extent,
                implementation: OnlineSoftmaxSplitImpl::Register { plan, loops },
                ..
            }) = &self.online_softmax_split
            {
                let block_threads = self.block[0].max(1);
                let subgroup_size = self
                    .budget
                    .required_subgroup_size
                    .unwrap_or(self.launch_payload.physical_spec.subgroup_width)
                    .max(1);
                if plan.num_sg == 1 && block_threads <= subgroup_size {
                    let per_g = estimate_register_split_prologue_barriers(
                        program,
                        loops.prologue_g_for_stmt,
                        block_threads,
                        subgroup_size,
                        present_indices,
                        facts,
                    );
                    let pro_sg = match per_g {
                        None => EventDemand::Unresolved,
                        Some(EventDemand::Inapplicable | EventDemand::Exact(0)) => {
                            EventDemand::Inapplicable
                        }
                        Some(per_head) => match facts.eval_sym_u64(g_extent) {
                            Some(g) => per_head.repeated(g),
                            None => match per_head.count() {
                                Some(c) if c > 0 => EventDemand::Conditional(c),
                                Some(_) => EventDemand::Inapplicable,
                                None => EventDemand::Unresolved,
                            },
                        },
                    };
                    let pro_sg = if plan.w_proven_within_cap {
                        pro_sg
                    } else {
                        branch_barriers(
                            RealizedCtaBarriers {
                                workgroup: EventDemand::Exact(0),
                                subgroup: pro_sg,
                            },
                            RealizedCtaBarriers {
                                workgroup: EventDemand::Exact(0),
                                subgroup: EventDemand::Exact(0),
                            },
                        )
                        .subgroup
                    };
                    if plan.direct_kv_regs {
                        // Direct-register K/V emits zero KV-loop subgroup barriers and
                        // single-subgroup has no cross-warp merge: `pro_g_body` is the
                        // complete, authoritative subgroup barrier demand (replace rather
                        // than add to `existing_sg` so provider-quoted prologue barriers
                        // are never double-counted and `present_indices`/`facts` refine
                        // them idempotently).
                        subgroup = match pro_sg {
                            EventDemand::Inapplicable => EventDemand::Exact(0),
                            other => other,
                        };
                    } else if matches!(
                        existing_sg,
                        EventDemand::Inapplicable | EventDemand::Exact(0)
                    ) {
                        subgroup = merge_sg_demand(existing_sg, pro_sg);
                    }
                }
            }
            return Ok(RealizedCtaBarriers {
                workgroup: self.grid_stride_barriers(graph, scratch_pending, facts)?,
                subgroup,
            });
        }

        let block_threads = self.block[0].max(1);
        if block_threads <= 1 {
            return Ok(RealizedCtaBarriers {
                workgroup: self.project_body_barriers(
                    EventDemand::Exact(0),
                    graph,
                    scratch_pending,
                    facts,
                )?,
                subgroup: EventDemand::Inapplicable,
            });
        }

        let map = self
            .coordinate_map_override
            .as_ref()
            .expect("realized_cta_barriers follows geometry resolution");
        let index = CtaBarrierProgramIndex::build(program);
        let lookup_stmt = |sid: StmtId| index.stmts.get(&sid).copied();
        let lookup_storage = |tid: TensorId| index.storages.get(&tid).copied();

        let has_shared_output = graph
            .nodes
            .iter()
            .flat_map(|n| &n.outputs)
            .any(|e| matches!(e.residency, ValueResidency::Shared { .. }));
        let has_shared_mem = self.budget.smem_bytes > 0 || has_shared_output;

        let mut boundary_barriers = EventDemand::Exact(0);
        if graph.nodes.len() > 1 {
            for idx in 0..graph.nodes.len() - 1 {
                let kind = node_boundary_barrier_with_lookup(
                    &graph.nodes,
                    idx,
                    false,
                    false,
                    if has_shared_mem { 1 } else { 0 },
                    block_threads,
                    false,
                    &lookup_stmt,
                    &lookup_storage,
                );
                if kind != NodeBoundaryBarrier::None {
                    let guarded = index.node_is_guarded(&graph.nodes[idx]);
                    let step = if guarded {
                        EventDemand::Conditional(1)
                    } else {
                        EventDemand::Exact(1)
                    };
                    boundary_barriers = boundary_barriers.combine(step);
                }
            }
        }

        let subgroup_size = self
            .budget
            .required_subgroup_size
            .unwrap_or(self.launch_payload.physical_spec.subgroup_width)
            .max(1);
        let single_x = matches!(
            map.bindings.as_slice(),
            [(
                _,
                AxisBinding::CtaDirect {
                    dim: GpuAxisDim::X,
                    ..
                } | AxisBinding::CtaGridStrided {
                    dim: GpuAxisDim::X,
                    ..
                }
            )]
        );
        let has_contract = graph
            .nodes
            .iter()
            .any(|n| matches!(n.kind, ScheduledNodeKind::Contract { .. }));
        let tiles_threads = map.tiles_output_across_threads();
        let tiles_warps = map.tiles_output_across_warps(graph, block_threads);
        let has_cta_y = map.bindings.iter().any(|(_, b)| match b {
            AxisBinding::CtaDirect {
                dim: GpuAxisDim::Y,
                extent,
            }
            | AxisBinding::CtaGridStrided {
                dim: GpuAxisDim::Y,
                extent,
                ..
            }
            | AxisBinding::CtaLinearized {
                dim: GpuAxisDim::Y,
                stride: SymExpr::Const(1),
                extent,
                is_outermost: true,
                ..
            } => !matches!(extent, SymExpr::Const(1)),
            _ => false,
        });
        let has_cta_z = map
            .bindings
            .iter()
            .any(|(_, b)| b.is_cta_single_dim(GpuAxisDim::Z));
        let delegated_warp_tiled_axes: HashMap<AxisId, u32> = if !tiles_threads
            && !tiles_warps
            && map.root_mode.is_parallel_grid()
            && has_cta_z
            && has_cta_y
        {
            map.bindings
                .iter()
                .filter_map(|(ax, b)| match b {
                    AxisBinding::WarpTiled {
                        subgroup_size: sg,
                        items_per_warp: 1,
                        ..
                    } if *sg >= 8 && block_threads >= *sg => Some((*ax, *sg)),
                    _ => None,
                })
                .collect()
        } else {
            HashMap::new()
        };
        let has_delegated_warp_tiled = !delegated_warp_tiled_axes.is_empty();
        let warp_tiled_active = !has_contract && tiles_warps && !tiles_threads;
        let warp_tiled_items: u64 = if warp_tiled_active {
            map.bindings
                .iter()
                .find_map(|(_, b)| match b {
                    AxisBinding::WarpTiled { items_per_warp, .. } => Some(u64::from(*items_per_warp).max(1)),
                    _ => None,
                })
                .unwrap_or(1)
        } else {
            1
        };
        let has_non_cta_binding = map.bindings.iter().any(|(_, b)| {
            matches!(
                b,
                AxisBinding::ThreadStrided { .. }
                    | AxisBinding::CtaTiled { .. }
                    | AxisBinding::WarpTiled { .. }
            )
        });
        let single_x_cta_coop = single_x && !tiles_threads && !tiles_warps;
        let can_cta_coop_any = single_x_cta_coop
            || warp_tiled_active
            || has_delegated_warp_tiled
            || (block_threads > 1 && !tiles_threads && !tiles_warps && !has_non_cta_binding);

        let mut intra_wg = EventDemand::Exact(0);
        let mut intra_sg = EventDemand::Inapplicable;
        let mut any_cta_coop = false;
        let initial_warp_coop = block_threads <= subgroup_size;
        if can_cta_coop_any {
            let defer_final = graph.nodes.len() == 1;
            let bound_parallel_axes: HashSet<AxisId> =
                map.bindings.iter().map(|(ax, _)| *ax).collect();
            let outer_extent = map.bindings.first().and_then(|(_, b)| match b {
                AxisBinding::CtaDirect { extent, .. }
                | AxisBinding::CtaGridStrided { extent, .. }
                | AxisBinding::CtaLinearized { extent, .. } => facts.eval_sym_u64(extent),
                _ => None,
            });
            // When a guarded CTA-coop fold has a served ragged upper bound
            // (`cta_folds = grid_ctas * max_seg` from `RecurrentScanVisits`),
            // derive the exact per-CTA trip ceiling so ragged sequential loops
            // bound their workgroup barriers as `EventDemand::Conditional(n)`.
            let spec = &self.launch_payload.physical_spec;
            let grid_ctas = spec.grid_ctas();
            let ragged_trip_bound = (spec
                .instruction_demand
                .unresolved
                .contains(crate::planner::MissingServiceRates::GUARDED_WORK)
                && spec.instruction_demand.cta_folds > 0
                && grid_ctas > 0
                && spec.instruction_demand.cta_folds % grid_ctas == 0)
                .then_some(spec.instruction_demand.cta_folds / grid_ctas);
            for node in &graph.nodes {
                let node_barriers = match &node.kind {
                    ScheduledNodeKind::ControlOrScalar { block } if single_x_cta_coop => {
                        any_cta_coop = true;
                        let pairs: Vec<&seismic_loop_ir::Stmt> =
                            block.stmts.iter().map(|(_, s)| s).collect();
                        estimate_cta_coop_stmt_list_barriers(
                            &pairs,
                            &index,
                            &bound_parallel_axes,
                            block_threads,
                            subgroup_size,
                            initial_warp_coop,
                            defer_final,
                            true,
                            outer_extent,
                            present_indices,
                            ragged_trip_bound,
                            facts,
                        )
                        .0
                    }
                    ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts,
                        parallel_output_axes,
                    } => {
                        let all_cta_owned = block_threads > 1
                            && !tiles_threads
                            && !tiles_warps
                            && !has_non_cta_binding
                            && !parallel_output_axes.is_empty()
                            && parallel_output_axes.iter().all(|ax| {
                                map.bindings.iter().any(|(b_ax, b)| {
                                    b_ax.0 == *ax
                                        && matches!(
                                            b,
                                            AxisBinding::CtaDirect { .. }
                                                | AxisBinding::CtaGridStrided { .. }
                                                | AxisBinding::CtaLinearized { .. }
                                        )
                                })
                            });
                        if warp_tiled_active && parallel_output_axes.len() == 2 {
                            any_cta_coop = true;
                            let roots: Vec<&seismic_loop_ir::Stmt> = stmts
                                .iter()
                                .filter_map(|sid| index.stmts.get(sid).copied())
                                .collect();
                            let root_stmts = filter_top_level_stmts(&roots);
                            let per_item = estimate_cta_coop_stmt_list_barriers(
                                &root_stmts,
                                &index,
                                &bound_parallel_axes,
                                block_threads,
                                subgroup_size,
                                true,
                                false,
                                true,
                                outer_extent,
                                present_indices,
                                ragged_trip_bound,
                                facts,
                            )
                            .0;
                            RealizedCtaBarriers {
                                workgroup: per_item.workgroup.repeated(warp_tiled_items),
                                subgroup: per_item.subgroup.repeated(warp_tiled_items),
                            }
                        } else if has_delegated_warp_tiled && parallel_output_axes.len() == 2 {
                            any_cta_coop = true;
                            let roots: Vec<&seismic_loop_ir::Stmt> = stmts
                                .iter()
                                .filter_map(|sid| index.stmts.get(sid).copied())
                                .collect();
                            let root_stmts = filter_top_level_stmts(&roots);
                            let sg = estimate_delegated_warp_tiled_barriers(
                                &root_stmts,
                                &index,
                                &bound_parallel_axes,
                                &delegated_warp_tiled_axes,
                                block_threads,
                                outer_extent,
                                present_indices,
                                ragged_trip_bound,
                                facts,
                            );
                            RealizedCtaBarriers {
                                workgroup: EventDemand::Exact(0),
                                subgroup: sg,
                            }
                        } else if single_x_cta_coop || all_cta_owned {
                            let roots: Vec<&seismic_loop_ir::Stmt> = stmts
                                .iter()
                                .filter_map(|sid| index.stmts.get(sid).copied())
                                .collect();
                            // If statements were collected inside an enclosing loop/if,
                            // keep only root statements not nested in another listed stmt.
                            let root_stmts = filter_top_level_stmts(&roots);
                            if root_stmts.iter().any(|s| stmt_has_cta_coop_forbidden(s)) {
                                // `cta_coop::scan_cta_coop_capability` rejects `Atomic`/`Repack`
                                // and falls back to `needs_lane0_guard` (zero intra-node barriers).
                                RealizedCtaBarriers {
                                    workgroup: EventDemand::Exact(0),
                                    subgroup: EventDemand::Inapplicable,
                                }
                            } else {
                                any_cta_coop = true;
                                estimate_cta_coop_stmt_list_barriers(
                                    &root_stmts,
                                    &index,
                                    &bound_parallel_axes,
                                    block_threads,
                                    subgroup_size,
                                    initial_warp_coop,
                                    defer_final,
                                    true,
                                    outer_extent,
                                    present_indices,
                                    ragged_trip_bound,
                                    facts,
                                )
                                .0
                            }
                        } else {
                            RealizedCtaBarriers {
                                workgroup: EventDemand::Exact(0),
                                subgroup: EventDemand::Inapplicable,
                            }
                        }
                    }
                    _ => RealizedCtaBarriers {
                        workgroup: EventDemand::Exact(0),
                        subgroup: EventDemand::Inapplicable,
                    },
                };
                intra_wg = intra_wg.combine(node_barriers.workgroup);
                if !matches!(
                    node_barriers.subgroup,
                    EventDemand::Inapplicable | EventDemand::Exact(0)
                ) {
                    intra_sg = if matches!(intra_sg, EventDemand::Inapplicable | EventDemand::Exact(0))
                    {
                        node_barriers.subgroup
                    } else {
                        intra_sg.combine(node_barriers.subgroup)
                    };
                }
            }
        }

        // Exact mirror of `lower::coop_primitives::coop_barrier` and
        // `DerivedFence` emission:
        // - intra-node barriers already route single-warp (`block_threads <= subgroup_size`)
        //   and nested `is_warp_coop_parallel_for` barriers into `intra_sg`, while
        //   CTA-wide barriers stay in `intra_wg`;
        // - `self.derived_fences` (`DerivedFenceScope::Threadgroup | Device | System`
        //   -> workgroup barrier, `Subgroup` -> subgroup barrier) are ALWAYS
        //   emitted by lowering regardless of `any_cta_coop`.
        let mut fence_wg = 0u64;
        let mut fence_sg = 0u64;
        for fence in &self.derived_fences {
            match fence.scope {
                crate::scratch::DerivedFenceScope::Subgroup => fence_sg += 1,
                crate::scratch::DerivedFenceScope::Threadgroup
                | crate::scratch::DerivedFenceScope::Device => fence_wg += 1,
            }
        }
        let wg_fences = EventDemand::Exact(fence_wg);
        let sg_fences = if fence_sg > 0 {
            EventDemand::Exact(fence_sg)
        } else {
            EventDemand::Inapplicable
        };
        let (wg_body, sg_body) = if any_cta_coop {
            let sg = merge_sg_demand(merge_sg_demand(existing_sg, intra_sg), sg_fences);
            (wg_fences.combine(boundary_barriers).combine(intra_wg), sg)
        } else {
            let sg = merge_sg_demand(existing_sg, sg_fences);
            (wg_fences.combine(boundary_barriers), sg)
        };
        Ok(RealizedCtaBarriers {
            workgroup: self.project_body_barriers(wg_body, graph, scratch_pending, facts)?,
            subgroup: self.project_subgroup_barriers(sg_body, facts)?,
        })
    }

    /// Compute and apply both workgroup and subgroup CTA barrier demands to
    /// `launch_payload.physical_spec` and `alternative.physical_spec`, returning
    /// the realized workgroup barrier demand.
    pub fn realized_cta_barriers(
        &mut self,
        graph: &ScheduledGraph,
        program: &seismic_loop_ir::LoopProgram,
        present_indices: &std::collections::BTreeMap<TensorId, u64>,
        scratch_pending: bool,
        is_cpu: bool,
        facts: &crate::planning::ValEquiv,
    ) -> Result<crate::planner::EventDemand, String> {
        let barriers = self.compute_realized_cta_barriers(
            graph,
            program,
            present_indices,
            scratch_pending,
            is_cpu,
            facts,
        )?;
        self.launch_payload.physical_spec.dynamic_barriers_per_cta = barriers.workgroup;
        self.alternative.physical_spec.dynamic_barriers_per_cta = barriers.workgroup;
        self.launch_payload
            .physical_spec
            .instruction_demand
            .subgroup_barriers = barriers.subgroup;
        self.alternative
            .physical_spec
            .instruction_demand
            .subgroup_barriers = barriers.subgroup;
        Ok(barriers.workgroup)
    }

    /// Resolve once before candidate selection. The participant map owns
    /// legalization. Pricing, code generation and binding consume its grid.
    /// A caller-supplied map already owns its coordinates and cannot be reshaped.
    pub fn resolve_geometry(
        &mut self,
        graph: &ScheduledGraph,
        target: &DeviceSpec,
        facts: Option<&crate::planning::ValEquiv>,
    ) -> Result<(), String> {
        let limits = target.limits();
        if self.coordinate_map_override.is_none() {
            let mut participants = LogicalParticipantMap::from_scheduled_graph(
                graph,
                self.grid.clone(),
                self.block,
                self.budget.required_subgroup_size.unwrap_or(1),
                self.multi_row_warp_mapping.clone(),
            );
            let bounds = GridSpecializationBounds::default();
            if self.tile_pipeline.is_some() || self.multi_row_warp_mapping.is_some() {
                participants.legalize_tiled_grid(limits.max_grid_dim, &bounds);
            } else if self.flash_attention_mma.is_none() && self.online_softmax_split.is_none() {
                participants.legalize_grid(limits.max_grid_dim, &bounds);
            }
            self.coordinate_map_override = Some(participants.to_coordinate_map());
            self.grid = participants.grid;
        }
        let known = self.grid.check_launch(target, self.block, self.budget, facts)?;
        let estimate = &mut self.launch_payload.physical_spec.estimated_grid;
        for axis in 0..3 {
            estimate[axis] = known[axis].map(u64::from)
                .unwrap_or_else(|| estimate[axis].min(u64::from(limits.max_grid_dim[axis])));
        }
        self.alternative.physical_spec.estimated_grid = *estimate;
        Ok(())
    }

    /// Construct a [`ResolvedLaunchPayload`] from an owned winning
    /// [`ExecutableAlternative`], one of its [`LaunchPayloadSpec`]s, its solved
    /// [`LaunchLocalSmemLayout`], and its [`DerivedFence`]s, deriving `block`
    /// and [`ResourceBudget`] directly from `launch_payload.physical_spec` and
    /// `local_layout`.
    pub fn from_owned(
        alternative: crate::planning::providers::ExecutableAlternative,
        launch_payload: crate::planning::providers::LaunchPayloadSpec,
        local_layout: crate::scratch::LaunchLocalSmemLayout,
        derived_fences: Vec<crate::scratch::DerivedFence>,
        grid: DispatchGrid,
    ) -> Self {
        let spec = &launch_payload.physical_spec;
        let block = [spec.block_threads.max(1), 1, 1];
        let smem_bytes = spec.smem_bytes.max(local_layout.total_smem_bytes);
        let required_subgroup_size = spec.required_subgroup_size();
        let budget = ResourceBudget {
            regs_per_thread: spec.regs_per_thread,
            smem_bytes,
            min_ctas_per_sm: 1,
            required_subgroup_size,
        };
        Self {
            alternative,
            launch_payload,
            local_layout,
            derived_fences,
            grid,
            block,
            budget,
            tile_pipeline: None,
            multi_row_warp_mapping: None,
            coordinate_map_override: None,
            exact_math: false,
            has_checks: false,
            online_softmax_split: None,
            split_reduce: None,
            flash_attention_mma: None,
            known_head_dim_w: None,
        }
    }

    pub fn with_tile_pipeline(mut self, pipeline: TilePipelineSpec) -> Self {
        self.budget.smem_bytes = self.budget.smem_bytes.max(pipeline.smem_layout.total_smem_bytes);
        self.tile_pipeline = Some(pipeline);
        self
    }

    pub fn with_multi_row_warp_mapping(mut self, mapping: MultiRowWarpMapping) -> Self {
        self.multi_row_warp_mapping = Some(mapping);
        self
    }

    /// Bind the mapping of a generic parallel launch, discharging only
    /// the provisional reduction storage excluded by that mapping.
    pub fn with_output_mapping(
        mut self,
        cmap: ScheduledCoordinateMap,
        graph: &ScheduledGraph,
    ) -> Self {
        // A single thread or warp owns each output. Resolve the provisional
        // CTA reduction as one unit, including addresses and reuse edges.
        let partials = crate::scratch::CTA_REDUCE_PARTIALS;
        let loop_edge = self.local_layout.cta_reduce_loop(
            &self.alternative.local_temps, &self.derived_fences,
        );
        if (cmap.tiles_output_across_threads()
            || cmap.tiles_output_across_warps(graph, self.block[0]))
            && (loop_edge.is_some() || self.local_layout.total_smem_bytes == 0)
        {
            self.alternative.local_temps.retain(|r| r.id != partials);
            self.local_layout.allocations.retain(|a| a.id != partials);
            if let Some((start, end)) = loop_edge {
                self.derived_fences.retain(|f| {
                    f.scope != crate::scratch::DerivedFenceScope::Threadgroup
                        || f.before_phase != start
                        || (f.after_phase != start && f.after_phase != end)
                });
            }
            self.local_layout.total_smem_bytes = 0;
            self.budget.smem_bytes = 0;
            for spec in [
                &mut self.launch_payload.physical_spec,
                &mut self.alternative.physical_spec,
            ] {
                spec.bind_local_folds(cmap.tiles_output_across_threads());
                spec.smem_bytes = 0;
                spec.workgroup_traffic = None;
                // Fused node boundaries may still order aliased global accesses.
                spec.dynamic_barriers_per_cta = if graph.nodes.len() == 1 && self.derived_fences.is_empty() {
                    crate::planner::EventDemand::Exact(0)
                } else {
                    crate::planner::EventDemand::Unresolved
                };
            }
        }
        self.with_coordinate_map(cmap)
    }

    pub fn with_coordinate_map(mut self, coordinate_map: ScheduledCoordinateMap) -> Self {
        self.coordinate_map_override = Some(coordinate_map);
        self
    }

    pub fn with_online_softmax_split(mut self, spec: OnlineSoftmaxSplitSpec) -> Self {
        self.online_softmax_split = Some(spec);
        self
    }

    pub fn with_split_reduce(mut self, spec: SplitReduceSpec) -> Self {
        self.split_reduce = Some(spec);
        self
    }

    pub fn with_flash_attention_mma(mut self, plan: FlashAttentionMmaPlan) -> Result<Self, String> {
        let sg = plan.subgroup_size.max(1);
        if self.block[0] != plan.layout.block_threads.max(1) {
            return Err(format!(
                "FlashAttentionMmaPlan block_threads={} mismatches winning launch block={}",
                plan.layout.block_threads, self.block[0]
            ));
        }
        if plan.layout.total_smem_bytes > self.budget.smem_bytes {
            return Err(format!(
                "FlashAttentionMmaPlan total_smem_bytes={} exceeds winning launch budget.smem_bytes={} (refusing silent budget inflation)",
                plan.layout.total_smem_bytes, self.budget.smem_bytes
            ));
        }
        if plan.layout.total_smem_bytes > self.local_layout.total_smem_bytes {
            return Err(format!(
                "FlashAttentionMmaPlan total_smem_bytes={} exceeds winning local_layout.total_smem_bytes={}",
                plan.layout.total_smem_bytes, self.local_layout.total_smem_bytes
            ));
        }
        self.budget.required_subgroup_size = Some(sg);
        self.flash_attention_mma = Some(plan);
        Ok(self)
    }

    pub fn with_known_head_dim_w(mut self, known_w: (SymExpr, u32)) -> Self {
        self.known_head_dim_w = Some(known_w);
        self
    }

    /// Construct a [`ResolvedLaunchPayload`] for launch `launch_idx` of a
    /// winning region execution produced by global cut search.
    ///
    /// When `winning.launch_units` is populated, each launch receives its OWN
    /// typed payload, its OWN launch-local SMEM layout namespace, and its OWN
    /// derived fences (never flattening multi-launch regions to launch 0).
    pub fn from_winning_region(
        winning: &crate::planning::partition::WinningRegionExecution,
        launch_idx: usize,
        grid: DispatchGrid,
    ) -> Result<Self, String> {
        if let Some(unit) = winning.launch_units.get(launch_idx) {
            let alt = if winning.launch_units.len() == 1
                && !matches!(
                    winning.alternative.payload,
                    crate::planning::providers::TypedOpExecutionPayload::RegionComposite(_)
                )
            {
                winning.alternative.clone()
            } else {
                crate::planning::providers::ExecutableAlternative {
                    payload: unit.payload.clone(),
                    diagnostic_label: unit.diagnostic_label,
                    phases: unit.launch_payload.phases.clone(),
                    selected_planes: unit.selected_planes.clone(),
                    local_temps: unit.local_temps.clone(),
                    eligibility: winning.alternative.eligibility.clone(),
                    proof_obligations: unit.proof_obligations.clone(),
                    bind_requirements: unit.bind_requirements.clone(),
                    physical_spec: unit.launch_payload.physical_spec.clone(),
                }
            };
            return Ok(Self::from_owned(
                alt,
                unit.launch_payload.clone(),
                unit.local_layout.clone(),
                unit.derived_fences.clone(),
                grid,
            ));
        }
        let launch_payload = winning
            .launch_payloads
            .get(launch_idx)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "winning region {} has {} launch payload(s), requested launch_idx={launch_idx}",
                    winning.region_idx,
                    winning.launch_payloads.len()
                )
            })?;
        Ok(Self::from_owned(
            winning.alternative.clone(),
            launch_payload,
            winning.local_layout.clone(),
            winning.derived_fences.clone(),
            grid,
        ))
    }
}

/// Single-owner derivation of a kernel's compile-time Programmatic Dependent
/// Launch (`griddepcontrol`, `sm_90+`) sync contract.
///
/// Admits `Some(PdlKernelContract)` iff:
/// 1. `target.has_pdl()` (`sm_90+`, Hopper / Blackwell),
/// 2. `grid` is a direct static CTA grid (`DispatchGrid::Direct` with positive
///    constant dimensions — indirect or symbolic grids are rejected), and
/// 3. the total CTA count fits within a single guaranteed-residency wave
///    (`ctas <= device_num_sms(target) * ctas_per_sm`), where `ctas_per_sm`
///    uses the guaranteed residency floor
///    `required_min_ctas_per_sm.max(1).min(budget.min_ctas_per_sm)` clamped by
///    `budget.max_feasible_ctas_per_sm(block_threads, target)`.
pub fn resolve_pdl_kernel_contract(
    grid: &DispatchGrid,
    block: [u32; 3],
    budget: ResourceBudget,
    required_min_ctas_per_sm: u32,
    target: &DeviceSpec,
) -> Option<PdlKernelContract> {
    if !target.has_pdl() {
        return None;
    }
    let DispatchGrid::Direct(dims) = grid else {
        return None;
    };
    let mut ctas: u64 = 1;
    for d in dims {
        let SymExpr::Const(v) = d else {
            return None;
        };
        if *v <= 0 {
            return None;
        }
        ctas = ctas.checked_mul(*v as u64)?;
    }
    let block_threads = block[0]
        .checked_mul(block[1])?
        .checked_mul(block[2])?;
    if block_threads == 0 {
        return None;
    }
    let guaranteed_floor = required_min_ctas_per_sm.max(1).min(budget.min_ctas_per_sm);
    let ctas_per_sm = guaranteed_floor.min(budget.max_feasible_ctas_per_sm(block_threads, target));
    if ctas_per_sm == 0 {
        return None;
    }
    let wave_capacity =
        u64::from(physics::device_num_sms(target)).saturating_mul(u64::from(ctas_per_sm));
    if ctas == 0 || ctas > wave_capacity {
        return None;
    }
    Some(PdlKernelContract {
        role: PdlRole::PrimaryAndSecondary,
        producer_waves: Some(1),
        launch_post_dominated_by_exit: true,
        wait_dominates_primary_reads: true,
        effects: vec![
            MemoryEffect::PdlWait {
                has_device_barrier: true,
            },
            MemoryEffect::PdlLaunchDependents {
                has_device_barrier: true,
            },
        ],
    })
}

/// Single-owner decision for whether a `predecessor -> successor` kernel edge
/// may use CUDA Graph Programmatic Dependent Launch
/// (`CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC` / `EdgeMode::ProgrammaticOverlap`).
///
/// Admits programmatic overlap ONLY when:
/// 1. The target supports PDL (`pdl_active`, `sm_90+`),
/// 2. The successor has a single kernel predecessor (`single_kernel_predecessor`),
/// 3. The successor is ungated (`!has_indirect_grid`), AND
/// 4. The resolved sync contract authorizes programmatic overlap:
///    - When compiled [`KernelSyncProtocol`]s are attached to both endpoints:
///      the predecessor emits `griddepcontrol.launch_dependents;`
///      (`pred.signals_dependents()`) AND the successor emits
///      `griddepcontrol.wait;` (`succ.waits_for_predecessor()`).
///    - Mixed bound/unbound pairs fail closed (`false`).
///    - Synthetic/unattached step-graph nodes with neither sync protocol
///      attached use `fallback_pdl_eligible`.
pub fn admit_pdl_programmatic_overlap(
    pdl_active: bool,
    single_kernel_predecessor: bool,
    has_indirect_grid: bool,
    predecessor_sync: Option<&KernelSyncProtocol>,
    successor_sync: Option<&KernelSyncProtocol>,
    fallback_pdl_eligible: bool,
) -> bool {
    if !pdl_active || !single_kernel_predecessor || has_indirect_grid {
        return false;
    }
    match (predecessor_sync, successor_sync) {
        (Some(pred), Some(succ)) => {
            pred.pdl
                .as_ref()
                .is_some_and(PdlKernelContract::signals_dependents)
                && succ
                    .pdl
                    .as_ref()
                    .is_some_and(PdlKernelContract::waits_for_predecessor)
        }
        (Some(_), None) | (None, Some(_)) => false,
        (None, None) => fallback_pdl_eligible,
    }
}

fn derive_sync_protocol_from_fences(
    derived_fences: &[crate::scratch::DerivedFence],
    pdl: Option<PdlKernelContract>,
) -> KernelSyncProtocol {
    let barrier_plan = if derived_fences.is_empty() {
        None
    } else {
        let mut plan = BarrierIntervalPlan::default();
        append_fence_intervals(&mut plan, derived_fences);
        Some(plan)
    };
    KernelSyncProtocol {
        pdl,
        warp_spec: None,
        mbarrier_pipelines: Vec::new(),
        barrier_plan,
    }
}

fn append_fence_intervals(plan: &mut BarrierIntervalPlan, fences: &[crate::scratch::DerivedFence]) {
    let start = plan.ops.iter().filter_map(|op| match op {
        IntervalOp::Barrier { id, .. } => Some(*id + 1),
        _ => None,
    }).max().unwrap_or(0);
    plan.ops.extend(fences.iter().enumerate().map(|(idx, fence)| {
        let kind = match fence.scope {
            crate::scratch::DerivedFenceScope::Subgroup => BarrierKind::SubgroupCollective,
            crate::scratch::DerivedFenceScope::Threadgroup
            | crate::scratch::DerivedFenceScope::Device => BarrierKind::CtaSync,
        };
        IntervalOp::Barrier { id: start + idx as u32, kind }
    }));
}

impl ScheduledKernel {
    /// Sole module-private constructor building an immutable [`ScheduledKernel`]
    /// directly from a single owned [`ResolvedLaunchPayload`] and its validated
    /// graph, bind requirements, sync protocol, and coordinate map.
    pub(crate) fn from_resolved_alternative(
        resolved: ResolvedLaunchPayload,
        graph: ScheduledGraph,
        bind_requirements: Vec<TensorBindRequirement>,
        sync_protocol: KernelSyncProtocol,
        coordinate_map: ScheduledCoordinateMap,
    ) -> Self {
        let required_min_ctas_per_sm = resolved.budget.min_ctas_per_sm.max(1);
        // The region alternative can span several launches. Retain the
        // resolved demand for this emission slot, including its final grid.
        let mut alternative = resolved.alternative;
        alternative.physical_spec = resolved.launch_payload.physical_spec;
        Self {
            graph,
            grid: resolved.grid,
            block: resolved.block,
            budget: resolved.budget,
            required_min_ctas_per_sm,
            bind_requirements,
            in_dispatch_wait: None,
            sync_protocol,
            multi_row_warp_mapping: resolved.multi_row_warp_mapping,
            coordinate_map,
            tile_pipeline: resolved.tile_pipeline,
            online_softmax_split: resolved.online_softmax_split,
            split_reduce: resolved.split_reduce,
            prequant_acts: Vec::new(),
            flash_attention_mma: resolved.flash_attention_mma,
            known_head_dim_w: resolved.known_head_dim_w,
            exact_math: resolved.exact_math,
            has_checks: resolved.has_checks,
            resolved_alternative: Some(alternative),
            resolved_phases: resolved.launch_payload.phases,
            local_layout: Some(resolved.local_layout),
            derived_fences: resolved.derived_fences,
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        }
    }

    /// A strict producer constrains the shared backend math environment,
    /// without changing the independently proven algorithm of any sibling.
    pub fn requires_exact_math(&self) -> bool {
        self.exact_math || self.reduction_order() == ReductionOrder::ExactSerial
    }

    /// A failed lane can terminate before the end of this kernel. Its successors
    /// must wait for the status decision, including on targets supporting PDL.
    pub fn has_checks(&self) -> bool {
        self.has_checks
    }

    pub fn is_resolved_from_alternative(&self) -> bool {
        self.resolved_alternative.is_some()
    }

    pub fn resolved_alternative(&self) -> Option<&crate::planning::providers::ExecutableAlternative> {
        self.resolved_alternative.as_ref()
    }

    pub fn resolved_phases(&self) -> &[crate::planning::providers::ExecutionPhaseSpec] {
        &self.resolved_phases
    }

    pub fn local_layout(&self) -> Option<&crate::scratch::LaunchLocalSmemLayout> {
        self.local_layout.as_ref()
    }

    pub(crate) fn budget_mut(&mut self) -> &mut ResourceBudget {
        &mut self.budget
    }

    pub fn derived_fences(&self) -> &[crate::scratch::DerivedFence] {
        &self.derived_fences
    }

    pub fn absorbed_node_stmts(&self) -> &std::collections::BTreeMap<usize, Vec<StmtId>> {
        &self.absorbed_node_stmts
    }

    pub fn selected_planes(&self) -> &[seismic_operand::recipe::SelectedPlanePlan] {
        self.resolved_alternative
            .as_ref()
            .map_or(&[], |alt| alt.selected_planes.as_slice())
    }

    pub fn proof_obligations(&self) -> &[crate::planning::region_compose::ProofObligation] {
        self.resolved_alternative
            .as_ref()
            .map_or(&[], |alt| alt.proof_obligations.as_slice())
    }
    pub fn graph(&self) -> &ScheduledGraph {
        &self.graph
    }
    pub fn grid(&self) -> &DispatchGrid {
        &self.grid
    }
    pub fn block(&self) -> [u32; 3] {
        self.block
    }
    pub fn budget(&self) -> ResourceBudget {
        self.budget
    }
    /// Explicit required `min_ctas_per_sm` floor (as distinct from any
    /// opportunistic occupancy boost carried in `budget().min_ctas_per_sm`).
    pub fn required_min_ctas_per_sm(&self) -> u32 {
        self.required_min_ctas_per_sm
    }
    pub fn bind_requirements(&self) -> &[TensorBindRequirement] {
        &self.bind_requirements
    }
    pub fn in_dispatch_wait(&self) -> Option<&ProtocolNode> {
        self.in_dispatch_wait.as_ref()
    }
    /// Returns `true` if any executable node in this kernel's [`ScheduledGraph`]
    /// contains an inline `AtomicOp::AwaitSlot` host-device wait.
    /// Collect all `TensorId`s targeted by an inline `AtomicOp::AwaitSlot` inside
    /// this kernel's scheduled IR.
    pub fn inline_await_slot_tensors(&self) -> std::collections::HashSet<TensorId> {
        struct AwaitSlotCollector(std::collections::HashSet<TensorId>);
        impl seismic_loop_ir::IrVisitor for AwaitSlotCollector {
            fn visit_stmt(&mut self, id: StmtId, stmt: &seismic_loop_ir::Stmt) {
                if let seismic_loop_ir::Stmt::Atomic {
                    op: seismic_lang::intrinsics::AtomicOp::AwaitSlot,
                    tensor,
                    ..
                } = stmt
                {
                    self.0.insert(*tensor);
                }
                seismic_loop_ir::analysis::walk_stmt(self, id, stmt);
            }
        }
        let mut collector = AwaitSlotCollector(std::collections::HashSet::new());
        for node in &self.graph.nodes {
            if let ScheduledNodeKind::ControlOrScalar { block } = &node.kind {
                seismic_loop_ir::analysis::walk_block(&mut collector, block);
            }
        }
        collector.0
    }

    pub fn has_inline_await_slot(&self) -> bool {
        !self.inline_await_slot_tensors().is_empty()
    }
    pub fn sync_protocol(&self) -> &KernelSyncProtocol {
        &self.sync_protocol
    }
    pub fn multi_row_warp_mapping(&self) -> Option<&MultiRowWarpMapping> {
        self.multi_row_warp_mapping.as_ref()
    }
    pub fn coordinate_map(&self) -> &ScheduledCoordinateMap {
        &self.coordinate_map
    }
    pub fn reduction_order(&self) -> ReductionOrder {
        self.coordinate_map.root_mode.reduction_order()
    }
    pub fn tile_pipeline(&self) -> Option<&TilePipelineSpec> {
        self.tile_pipeline.as_ref()
    }
    pub fn online_softmax_split(&self) -> Option<&OnlineSoftmaxSplitSpec> {
        self.online_softmax_split.as_ref()
    }
    pub fn split_reduce(&self) -> Option<&SplitReduceSpec> {
        self.split_reduce.as_ref()
    }
    pub fn prequant_acts(&self) -> &[CpuActPreQuantSpec] {
        &self.prequant_acts
    }
    pub fn flash_attention_mma(&self) -> Option<&FlashAttentionMmaPlan> {
        self.flash_attention_mma.as_ref()
    }
    pub fn known_head_dim_w(&self) -> Option<&(SymExpr, u32)> {
        self.known_head_dim_w.as_ref()
    }
    /// Clone this kernel with a replaced [`KernelSyncProtocol`] (used by
    /// verification tests to assert fail-closed rejection on mutated or
    /// stripped protocols).
    pub fn with_sync_protocol(&self, sync_protocol: KernelSyncProtocol) -> Self {
        let mut cloned = self.clone();
        cloned.sync_protocol = sync_protocol;
        cloned
    }
}

/// Whole-step execution node: a GPU/CPU kernel launch, a host-side protocol
/// wait/publish point, or a split-phase `RequestPages` / `AwaitPages` prefetch pair.
#[derive(Clone, Debug, PartialEq)]
pub enum StepNode {
    Kernel(ScheduledKernel),
    HostWait(ProtocolNode),
    HostPublish(ProtocolNode),
    /// Split-phase asynchronous page prefetch request (`n-2` sparse KV or streamed MoE experts).
    RequestPages(PageProtocolNode),
    /// Split-phase await for previously requested pages of matching `(slot_tensor, generation)`.
    AwaitPages(PageProtocolNode),
}

/// Explicit whole-step ordering & progress edge between [`StepNode`]s.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum StepEdgeKind {
    Data,
    /// Producer publishes a host request that consumer waits on.
    PublishToWait,
    /// Split-phase page prefetch request to matching await on `(slot_tensor, generation)`.
    RequestToAwait,
    /// Mandatory split-at-publication boundary (prevents wait-before-publish deadlock).
    SplitAtPublication,
    /// Programmatic Dependent Launch overlap between adjacent GPU kernels.
    PdlOverlap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct StepEdge {
    pub from: StepNodeId,
    pub to: StepNodeId,
    pub kind: StepEdgeKind,
}

/// Whole-step acyclic execution graph (supports Graph replay, PDL, persistent,
/// and split-at-publication host parks as realizations of ONE DAG).
#[derive(Clone, Debug, PartialEq)]
pub struct StepGraph {
    nodes: Vec<StepNode>,
    edges: Vec<StepEdge>,
}

impl StepGraph {
    /// Construct a `StepGraph` directly from nodes and edges (used by
    /// verification tests to exercise `verify_step_graph` on mutated graphs).
    pub fn from_parts(nodes: Vec<StepNode>, edges: Vec<StepEdge>) -> Self {
        Self { nodes, edges }
    }

    pub fn nodes(&self) -> &[StepNode] {
        &self.nodes
    }
    pub fn edges(&self) -> &[StepEdge] {
        &self.edges
    }

    /// Rejects any cycle (such as placing a `HostWait` before the `Kernel` that
    /// publishes the host request it waits on).
    pub fn verify_acyclic(&self) -> Result<(), String> {
        verify::check_step_graph_acyclic(self).map_err(|e| e.to_string())
    }
}

/// Per-tensor bind requirement attached to a specific `(tensor, requirement)`
/// so verifying tensor `A` can NEVER authorize dirty tensor `B` or a stale generation.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct TensorBindRequirement {
    pub tensor: TensorId,
    pub requirement: BindRequirement,
}

/// Runtime-owned bound physical view held through retirement, carrying its
/// concrete live extents, physical generation, and proofs verified on THIS tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundTensorView {
    pub tensor: TensorId,
    pub live_extents: Vec<u64>,
    pub generation: u64,
    pub verified_proofs: Vec<BindRequirement>,
}

/// Unique invocation identity issued by a [`BoundVariant`] and required to
/// construct a [`RetirementReceipt`] (preventing cross-attributed receipts).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InvocationId(pub u64);

pub use seismic_measure::floor::execution::ExecutionGap;
use seismic_measure::floor::execution::{ExecFloorSummary, TrafficTotals};

/// Bounded-treewidth DP optimality status (honest across cut boundaries).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PlanOptimality {
    /// The caller explicitly selected a native declaration. Search and
    /// optimality certification do not apply to an opaque external program.
    Authored,
    ExactWithinDomain { treewidth: u32, states: usize },
    /// Scheduled via analytical roofline/fusion heuristics without running the
    /// bounded-treewidth DP solver.
    AnalyticalHeuristic { stages: usize },
    CrossCutUnresolved { cuts: usize },
}

// ---- Three Separated Lifetimes ----

/// **Lifetime 1 (Immutable, Cacheable):** Compiled artifact keyed by
/// `(source_hash, precision, target)`. Contains ZERO concrete live extents,
/// ZERO live buffer leases, and ZERO shape-blind floor floats.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledArtifact {
    source_hash: u64,
    precision: PrecisionContract,
    target: DeviceSpec,
    source_body: Block,
    step_graph: StepGraph,
    work_domains: Vec<(WorkDomainId, WorkDomainStatus)>,
    bind_requirements: Vec<TensorBindRequirement>,
    optimality: PlanOptimality,
    dag_scratch_plans: Vec<DagScratchPlan>,


}

impl CompiledArtifact {
    pub fn is_authored(&self) -> bool {
        self.optimality == PlanOptimality::Authored
    }

    pub fn source_hash(&self) -> u64 {
        self.source_hash
    }
    pub fn precision(&self) -> &PrecisionContract {
        &self.precision
    }
    pub fn target(&self) -> &DeviceSpec {
        &self.target
    }
    pub fn source_body(&self) -> &Block {
        &self.source_body
    }
    pub fn step_graph(&self) -> &StepGraph {
        &self.step_graph
    }
    pub fn work_domains(&self) -> &[(WorkDomainId, WorkDomainStatus)] {
        &self.work_domains
    }
    pub fn bind_requirements(&self) -> &[TensorBindRequirement] {
        &self.bind_requirements
    }
    pub fn optimality(&self) -> PlanOptimality {
        self.optimality
    }
    /// Verified value-level DAG scratch plans attached by the scheduler (one per
    /// fused stage DAG; standard compute programs produce exactly one).
    pub fn dag_scratch_plans(&self) -> &[DagScratchPlan] {
        &self.dag_scratch_plans
    }
    /// Primary verified [`DagScratchPlan`] for this compiled artifact, if any.
    pub fn dag_scratch_plan(&self) -> Option<&DagScratchPlan> {
        self.dag_scratch_plans.first()
    }
    /// Cheaply bind this immutable artifact to concrete runtime-owned
    /// [`BoundTensorView`]s, verifying every per-tensor [`BindRequirement`] on
    /// the exact matching `TensorId` and generation.
    pub fn bind<'a>(
        &'a self,
        invocation: InvocationId,
        views: Vec<BoundTensorView>,
    ) -> Result<BoundVariant<'a>, String> {
        for req in &self.bind_requirements {
            let view = views
                .iter()
                .find(|v| v.tensor == req.tensor)
                .ok_or_else(|| {
                    format!(
                        "cannot bind artifact: missing BoundTensorView for {:?}",
                        req.tensor
                    )
                })?;
            if !view.verified_proofs.contains(&req.requirement) {
                return Err(format!(
                    "cannot bind artifact: tensor {:?} (gen {}) missing required proof {:?}",
                    req.tensor, view.generation, req.requirement
                ));
            }
        }
        Ok(BoundVariant {
            invocation,
            artifact: self,
            views,
        })
    }
}

/// **Lifetime 2 (Per-Step Rebindable):** Private-field handle binding a
/// [`CompiledArtifact`] to runtime-owned [`BoundTensorView`]s through retirement.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundVariant<'a> {
    invocation: InvocationId,
    artifact: &'a CompiledArtifact,
    views: Vec<BoundTensorView>,
}

impl<'a> BoundVariant<'a> {
    pub fn invocation(&self) -> InvocationId {
        self.invocation
    }
    pub fn artifact(&self) -> &'a CompiledArtifact {
        self.artifact
    }
    pub fn views(&self) -> &[BoundTensorView] {
        &self.views
    }

    /// Construct a [`RetirementReceipt`] bound to this exact invocation identity
    /// (preventing cross-attributed receipts).
    pub fn retire(
        &self,
        observed_wall_ns: Option<f64>,
        unpadded_max_ns: f64,
        strengthened_lower_bound_ns: f64,
        traffic: Vec<TensorTraffic>,
        cancelled_waits: u32,
        released_leases: u32,
    ) -> RetirementReceipt {
        self.retire_with_work(
            observed_wall_ns,
            unpadded_max_ns,
            strengthened_lower_bound_ns,
            traffic,
            0,
            cancelled_waits,
            released_leases,
        )
    }

    /// Construct a [`RetirementReceipt`] recording both physical byte traffic
    /// and compute work (`flops`) so compute-only unmeasured positive work
    /// (`total_bytes == 0 && flops > 0`) reports [`ExecutionGap::Unknown`]
    /// rather than [`ExecutionGap::ZeroWorkOverheadNs`].
    #[allow(clippy::too_many_arguments)]
    pub fn retire_with_work(
        &self,
        observed_wall_ns: Option<f64>,
        unpadded_max_ns: f64,
        strengthened_lower_bound_ns: f64,
        traffic: Vec<TensorTraffic>,
        flops: u64,
        cancelled_waits: u32,
        released_leases: u32,
    ) -> RetirementReceipt {
        let traffic = TrafficTotals::from_per_tensor(traffic);
        let gap = ExecutionGap::from_observation(
            observed_wall_ns,
            strengthened_lower_bound_ns.max(unpadded_max_ns),
            traffic.total_bytes() > 0 || flops > 0,
        );
        RetirementReceipt {
            invocation: self.invocation,
            source_hash: self.artifact.source_hash,
            observed_wall_ns,
            unpadded_max_ns,
            strengthened_lower_bound_ns,
            traffic,
            flops,
            gap,
            cancelled_waits,
            released_leases,
        }
    }

    /// Preserve the measured comparison, including any unpriced I/O-only work.
    pub fn retire_measured(
        &self,
        summary: &ExecFloorSummary<TensorId>,
        cancelled_waits: u32,
        released_leases: u32,
    ) -> RetirementReceipt {
        RetirementReceipt {
            invocation: self.invocation,
            source_hash: self.artifact.source_hash,
            observed_wall_ns: Some(summary.observed_gpu_ns),
            unpadded_max_ns: summary.unpadded_max_ns,
            strengthened_lower_bound_ns: summary.strengthened_lower_bound_ns,
            traffic: summary.traffic.clone(),
            flops: summary.flops,
            gap: summary.gap,
            cancelled_waits,
            released_leases,
        }
    }
}

pub type TensorTraffic = seismic_measure::floor::execution::TensorTraffic<TensorId>;

/// Post-execution evidence for a single invocation. The historical bound
/// fields can contain empirical references. They are never certificates.
#[derive(Clone, Debug, PartialEq)]
pub struct RetirementReceipt {
    invocation: InvocationId,
    source_hash: u64,
    observed_wall_ns: Option<f64>,
    unpadded_max_ns: f64,
    strengthened_lower_bound_ns: f64,
    traffic: TrafficTotals<TensorId>,
    flops: u64,
    gap: ExecutionGap,
    cancelled_waits: u32,
    released_leases: u32,
}

impl RetirementReceipt {
    pub fn invocation(&self) -> InvocationId {
        self.invocation
    }
    pub fn source_hash(&self) -> u64 {
        self.source_hash
    }
    pub fn observed_wall_ns(&self) -> Option<f64> {
        self.observed_wall_ns
    }
    pub fn unpadded_max_ns(&self) -> f64 {
        self.unpadded_max_ns
    }
    pub fn strengthened_lower_bound_ns(&self) -> f64 {
        self.strengthened_lower_bound_ns
    }
    pub fn traffic(&self) -> &[TensorTraffic] {
        self.traffic.per_tensor()
    }
    pub fn flops(&self) -> u64 {
        self.flops
    }
    pub fn cancelled_waits(&self) -> u32 {
        self.cancelled_waits
    }
    pub fn released_leases(&self) -> u32 {
        self.released_leases
    }

    /// Observed time compared with the available execution reference.
    pub fn execution_gap(&self) -> ExecutionGap {
        self.gap
    }
}

/// Single checked builder binding a linked [`LoopProgram`] + [`DeviceSpec`]
/// into an immutable, cycle-free [`CompiledArtifact`].
pub struct PlanBuilder<'p> {
    program: &'p LoopProgram,
    target: DeviceSpec,
    nodes: Vec<StepNode>,
    edges: Vec<StepEdge>,
    domain_status: Vec<(WorkDomainId, WorkDomainStatus)>,
    bind_requirements: Vec<TensorBindRequirement>,
    dag_scratch_plans: Vec<DagScratchPlan>,

}

impl<'p> PlanBuilder<'p> {
    pub fn new(program: &'p LoopProgram, target: DeviceSpec) -> Self {
        let domain_status = program
            .work_domains
            .iter()
            .map(|d| (d.id, WorkDomainStatus::Unassigned))
            .collect();
        Self {
            program,
            target,
            nodes: Vec::new(),
            edges: Vec::new(),
            domain_status,
            bind_requirements: Vec::new(),
            dag_scratch_plans: Vec::new(),

        }
    }

    /// Attach a verified [`DagScratchPlan`] produced for a finalized launch partition.
    pub fn push_dag_scratch_plan(&mut self, plan: DagScratchPlan) {
        self.dag_scratch_plans.push(plan);
    }

}

#[cfg(any(test, feature = "test-fixtures"))]
impl<'p> PlanBuilder<'p> {
    /// Transactionally validates ALL nodes and work-domain mappings BEFORE
    /// mutating builder state — a rejected candidate never leaks coverage.
    pub fn push_kernel(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
    ) -> Result<StepNodeId, String> {
        let sg = budget
            .required_subgroup_size
            .unwrap_or_else(|| self.target.capabilities().subgroup.fixed_width_or_scalar());
        let coordinate_map =
            LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block, sg, None)
                .to_coordinate_map();
        self.push_fixed_launch(
            graph,
            grid,
            block,
            budget,
            budget.min_ctas_per_sm,
            None,
            KernelSyncProtocol::default(),
            None,
            coordinate_map,
            None,
        )
    }

    /// Push a kernel with an explicit [`MultiRowWarpMapping`] cooperative tiling
    /// contract validated against `block`.
    pub fn push_kernel_with_multi_row_warp_mapping(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        multi_row_warp_mapping: Option<MultiRowWarpMapping>,
    ) -> Result<StepNodeId, String> {
        let sg = budget
            .required_subgroup_size
            .unwrap_or_else(|| self.target.capabilities().subgroup.fixed_width_or_scalar());
        let coordinate_map = LogicalParticipantMap::from_scheduled_graph(
            &graph,
            grid.clone(),
            block,
            sg,
            multi_row_warp_mapping.clone(),
        )
        .to_coordinate_map();
        self.push_fixed_launch(
            graph,
            grid,
            block,
            budget,
            budget.min_ctas_per_sm,
            None,
            KernelSyncProtocol::default(),
            multi_row_warp_mapping,
            coordinate_map,
            None,
        )
    }

    /// Push a kernel with an explicit [`ScheduledCoordinateMap`] (and optional
    /// [`MultiRowWarpMapping`], in-dispatch wait, and sync protocol).
    #[allow(clippy::too_many_arguments)]
    pub fn push_kernel_with_coordinate_map(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        in_dispatch_wait: Option<ProtocolNode>,
        sync_protocol: KernelSyncProtocol,
        multi_row_warp_mapping: Option<MultiRowWarpMapping>,
        coordinate_map: ScheduledCoordinateMap,
    ) -> Result<StepNodeId, String> {
        if let Some(ref wait) = in_dispatch_wait {
            wait.validate()?;
        }
        self.push_fixed_launch(
            graph,
            grid,
            block,
            budget,
            budget.min_ctas_per_sm,
            in_dispatch_wait,
            sync_protocol,
            multi_row_warp_mapping,
            coordinate_map,
            None,
        )
    }

    /// Push a kernel with an explicit [`ScheduledCoordinateMap`],
    /// [`KernelSyncProtocol`], and optional [`TilePipelineSpec`].
    #[allow(clippy::too_many_arguments)]
    pub fn push_kernel_with_pipeline(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        in_dispatch_wait: Option<ProtocolNode>,
        sync_protocol: KernelSyncProtocol,
        multi_row_warp_mapping: Option<MultiRowWarpMapping>,
        coordinate_map: ScheduledCoordinateMap,
        tile_pipeline: Option<TilePipelineSpec>,
    ) -> Result<StepNodeId, String> {
        self.push_kernel_with_pipeline_and_floor(
            graph,
            grid,
            block,
            budget,
            budget.min_ctas_per_sm,
            in_dispatch_wait,
            sync_protocol,
            multi_row_warp_mapping,
            coordinate_map,
            tile_pipeline,
        )
    }

    /// Push a kernel with an explicit [`ScheduledCoordinateMap`],
    /// [`KernelSyncProtocol`], optional [`TilePipelineSpec`], and explicit
    /// `required_min_ctas_per_sm` floor (distinct from any opportunistic
    /// occupancy boost in `budget.min_ctas_per_sm`).
    #[allow(clippy::too_many_arguments)]
    pub fn push_kernel_with_pipeline_and_floor(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        required_min_ctas_per_sm: u32,
        in_dispatch_wait: Option<ProtocolNode>,
        sync_protocol: KernelSyncProtocol,
        multi_row_warp_mapping: Option<MultiRowWarpMapping>,
        coordinate_map: ScheduledCoordinateMap,
        tile_pipeline: Option<TilePipelineSpec>,
    ) -> Result<StepNodeId, String> {
        if let Some(ref wait) = in_dispatch_wait {
            wait.validate()?;
        }
        self.push_fixed_launch(
            graph,
            grid,
            block,
            budget,
            required_min_ctas_per_sm,
            in_dispatch_wait,
            sync_protocol,
            multi_row_warp_mapping,
            coordinate_map,
            tile_pipeline,
        )
    }

    /// Push a kernel that polls an awaited host-device protocol slot in-dispatch
    /// (without emitting a separate blocking `StepNode::HostWait` before it).
    pub fn push_kernel_with_in_dispatch_wait(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        in_dispatch_wait: ProtocolNode,
    ) -> Result<StepNodeId, String> {
        in_dispatch_wait.validate()?;
        let sg = budget
            .required_subgroup_size
            .unwrap_or_else(|| self.target.capabilities().subgroup.fixed_width_or_scalar());
        let coordinate_map =
            LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block, sg, None)
                .to_coordinate_map();
        self.push_fixed_launch(
            graph,
            grid,
            block,
            budget,
            budget.min_ctas_per_sm,
            Some(in_dispatch_wait),
            KernelSyncProtocol::default(),
            None,
            coordinate_map,
            None,
        )
    }

    /// Push a kernel carrying explicit compile-time synchronization protocol
    /// metadata (PDL, warp-specialization `setmaxnreg`, `mbarrier` rings, and
    /// barrier-interval MAP plans) verified unconditionally by [`verify_artifact`].
    pub fn push_kernel_with_sync_protocol(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        in_dispatch_wait: Option<ProtocolNode>,
        sync_protocol: KernelSyncProtocol,
    ) -> Result<StepNodeId, String> {
        if let Some(ref wait) = in_dispatch_wait {
            wait.validate()?;
        }
        let sg = budget
            .required_subgroup_size
            .unwrap_or_else(|| self.target.capabilities().subgroup.fixed_width_or_scalar());
        let coordinate_map =
            LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block, sg, None)
                .to_coordinate_map();
        self.push_fixed_launch(
            graph,
            grid,
            block,
            budget,
            budget.min_ctas_per_sm,
            in_dispatch_wait,
            sync_protocol,
            None,
            coordinate_map,
            None,
        )
    }

}

impl<'p> PlanBuilder<'p> {
    /// A user-supplied implementation owns the entire entry. Its kernels run
    /// in declaration order and consume the entry's external ABI. No generated
    /// operations may be interleaved or silently substituted. A shader uses
    /// its own coordinates, so the compiler may never reshape this grid.
    pub fn authored_entry<'a>(
        program: &'p LoopProgram,
        target: DeviceSpec,
        launches: impl IntoIterator<Item = (&'a seismic_lang::program::native::NativeLaunch, [SymExpr; 3])>,
    ) -> Result<CompiledArtifact, String> {
        let mut plan = Self::new(program, target);
        let mut previous = None;
        for (decl, groups) in launches {
            let block = decl.group_extent;
            let grid = DispatchGrid::Direct(groups);
            let budget = ResourceBudget {
                // Opaque driver-compiled code has no compiler register estimate.
                regs_per_thread: 0,
                smem_bytes: decl.shared_bytes,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            };
            let graph = ScheduledGraph { nodes: Vec::new() };
            let coordinates = LogicalParticipantMap::from_scheduled_graph(
                &graph, grid.clone(), block, plan.target.capabilities().subgroup.fixed_width_or_scalar(), None,
            ).to_coordinate_map();
            let step = plan.push_fixed_launch(
                graph, grid, block, budget, 1, None, KernelSyncProtocol::default(), None,
                coordinates, None,
            ).map_err(|e| format!("invalid launch of {}: {e}", decl.kernel))?;
            if let Some(prior) = previous {
                plan.push_edge(prior, step, StepEdgeKind::Data);
            }
            previous = Some(step);
        }
        let completion = previous.ok_or("native declaration has no launches")?;
        for (_, status) in &mut plan.domain_status {
            *status = WorkDomainStatus::Realized {
                node_idx: completion.0,
                unit: "user-supplied native entry".into(),
            };
        }
        plan.finish(PlanOptimality::Authored)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_fixed_launch(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        required_min_ctas_per_sm: u32,
        in_dispatch_wait: Option<ProtocolNode>,
        sync_protocol: KernelSyncProtocol,
        multi_row_warp_mapping: Option<MultiRowWarpMapping>,
        coordinate_map: ScheduledCoordinateMap,
        tile_pipeline: Option<TilePipelineSpec>,
    ) -> Result<StepNodeId, String> {
        let coordinate_map = coordinate_map.for_entry(&self.program.precision);
        grid.check_launch(&self.target, block, budget, None)?;
        let block_threads = block[0].saturating_mul(block[1]).saturating_mul(block[2]);
        check_resource_budget(budget, block_threads, &self.target)?;
        let required_min_ctas_per_sm = required_min_ctas_per_sm.max(1);
        if budget.min_ctas_per_sm < required_min_ctas_per_sm {
            return Err(format!(
                "budget.min_ctas_per_sm ({}) is below required_min_ctas_per_sm ({required_min_ctas_per_sm})",
                budget.min_ctas_per_sm
            ));
        }
        coordinate_map.validate(&grid, block)?;
        if let Some(ref mapping) = multi_row_warp_mapping {
            mapping.validate(block)?;
        }
        if let Some(ref pipeline) = tile_pipeline {
            let eff_sg = budget
                .required_subgroup_size
                .unwrap_or_else(|| self.target.capabilities().subgroup.fixed_width_or_scalar())
                .max(1);
            pipeline.validate_with_subgroup_size(block_threads, eff_sg, &self.target)?;
        }

        let mut kernel_reqs = Vec::new();
        let node_id = StepNodeId(self.nodes.len());

        // Phase 1: Validate every node & domain purely (zero mutation on Err).
        for node in &graph.nodes {
            self.validate_node_with_resolved(
                &graph,
                node,
                block,
                budget,
                coordinate_map.root_mode,
                None,
                &mut kernel_reqs,
            )?;
            for &wd in &node.work_domains {
                let _ = self.source_domain(wd)?;
            }
        }

        let wy = scratch::plan_scalar_wy(&graph, block_threads, budget.smem_bytes)?;
        let (local_layout, derived_fences) = match wy {
            Some(solved) => (Some(solved.layout), solved.derived_fences),
            None => (None, Vec::new()),
        };
        // Phase 2: All checks passed — commit atomically.
        for node in &graph.nodes {
            for &wd in &node.work_domains {
                self.mark_domain_realized(wd, node_id.0, &node.kind)?;
            }
        }
        for req in &kernel_reqs {
            if !self.bind_requirements.contains(req) {
                self.bind_requirements.push(req.clone());
            }
        }
        // Automatically derive indirect dispatch dependency edge!
        if let DispatchGrid::Indirect { producer_step, .. } = grid {
            self.edges.push(StepEdge {
                from: producer_step,
                to: node_id,
                kind: StepEdgeKind::Data,
            });
        }
        self.nodes.push(StepNode::Kernel(ScheduledKernel {
            graph,
            grid,
            block,
            budget,
            required_min_ctas_per_sm,
            bind_requirements: kernel_reqs,
            in_dispatch_wait,
            sync_protocol,
            multi_row_warp_mapping,
            coordinate_map,
            tile_pipeline,
            online_softmax_split: None,
            split_reduce: None,
            prequant_acts: Vec::new(),
            flash_attention_mma: None,
            known_head_dim_w: None,
            exact_math: self.program.precision.is_exact()
                || self.program.precision.has_any_exact_observable(),
            has_checks: false,
            resolved_alternative: None,
            resolved_phases: Vec::new(),
            local_layout,
            derived_fences,
            absorbed_node_stmts: std::collections::BTreeMap::new(),
        }));
        Ok(node_id)
    }

}

impl<'p> PlanBuilder<'p> {
    /// Push a kernel built directly through the sole module-private constructor
    /// [`ScheduledKernel::from_resolved_alternative`] from a single owned
    /// [`ResolvedLaunchPayload`].
    ///
    /// Populates ALL fields (`bind_requirements`, `sync_protocol`,
    /// `coordinate_map`, `local_layout`, `derived_fences`, `resolved_phases`)
    /// directly from `resolved` + `graph` (never empty defaults), validates
    /// resource/SMEM/coordinate invariants, and forbids any subsequent mutation
    /// via fixture setters.
    pub fn push_resolved_launch(
        &mut self,
        mut resolved: ResolvedLaunchPayload,
        graph: ScheduledGraph,
    ) -> Result<StepNodeId, String> {
        if self.program.precision.is_exact() || self.program.precision.has_any_exact_observable() {
            resolved.require_exact_math();
        }
        let block = resolved.block;
        let budget = resolved.budget;
        let block_threads = block[0]
            .checked_mul(block[1])
            .and_then(|v| v.checked_mul(block[2]))
            .ok_or_else(|| format!("block dimensions {block:?} overflow u32"))?;
        check_launch_budget(budget, block_threads, &self.target, planner::RegisterSource::Projected)?;
        if resolved.local_layout.total_smem_bytes > budget.smem_bytes {
            return Err(format!(
                "resolved kernel '{}' local_layout.total_smem_bytes ({} B) exceeds budget.smem_bytes ({} B)",
                resolved.alternative.diagnostic_label,
                resolved.local_layout.total_smem_bytes,
                budget.smem_bytes
            ));
        }
        let spec_threads = resolved.launch_payload.physical_spec.block_threads;
        if spec_threads > 0 && spec_threads != block_threads {
            return Err(format!(
                "resolved kernel '{}' block_threads ({block_threads}) disagrees with launch_payload.physical_spec.block_threads ({spec_threads})",
                resolved.alternative.diagnostic_label
            ));
        }

        let sg = budget.required_subgroup_size.unwrap_or(1);
        if let Some(ref mapping) = resolved.multi_row_warp_mapping {
            mapping.validate(block)?;
        }
        if let Some(ref pipeline) = resolved.tile_pipeline {
            pipeline.validate_with_subgroup_size(block_threads, sg, &self.target)?;
        }
        resolved.resolve_geometry(&graph, &self.target, None)?;
        let coordinate_map = resolved.coordinate_map_override.take()
            .expect("resolved launch owns its coordinate map")
            .for_entry(&self.program.precision);
        coordinate_map.validate(&resolved.grid, block)?;

        // Phase 1: Pure validation of every graph node and work domain (zero mutation on Err).
        let mut kernel_reqs = Vec::new();
        for node in &graph.nodes {
            self.validate_node_with_resolved(
                &graph,
                node,
                block,
                budget,
                coordinate_map.root_mode,
                Some(&resolved),
                &mut kernel_reqs,
            )?;
            for &wd in &node.work_domains {
                let _ = self.source_domain(wd)?;
            }
        }

        // The provider selected the access on this physical tensor. Fused
        // launches can carry equal demands from several distinct operands.
        for req in &resolved.alternative.bind_requirements {
            if !self.program.tensors.iter().any(|decl| decl.id == req.tensor) {
                return Err(format!("selected binding refers to undeclared tensor {:?}", req.tensor));
            }
            if !kernel_reqs.contains(req) {
                kernel_reqs.push(req.clone());
            }
        }

        let required_min_ctas_per_sm = budget.min_ctas_per_sm.max(1);
        let pdl = if resolved.has_checks {
            None
        } else {
            resolve_pdl_kernel_contract(
                &resolved.grid,
                block,
                budget,
                required_min_ctas_per_sm,
                &self.target,
            )
        };
        let mut sync_protocol = derive_sync_protocol_from_fences(&resolved.derived_fences, pdl);
        if resolved.tile_pipeline.is_some() && sync_protocol.barrier_plan.is_none() {
            sync_protocol.barrier_plan = Some(BarrierIntervalPlan {
                ops: vec![IntervalOp::Barrier {
                    id: 0,
                    kind: BarrierKind::CtaSync,
                }],
            });
        }
        let node_id = StepNodeId(self.nodes.len());

        // Phase 2: All checks passed — commit atomically.
        for node in &graph.nodes {
            for &wd in &node.work_domains {
                self.mark_domain_realized(wd, node_id.0, &node.kind)?;
            }
        }
        for req in &kernel_reqs {
            if !self.bind_requirements.contains(req) {
                self.bind_requirements.push(req.clone());
            }
        }
        if let DispatchGrid::Indirect { producer_step, .. } = resolved.grid {
            self.edges.push(StepEdge {
                from: producer_step,
                to: node_id,
                kind: StepEdgeKind::Data,
            });
        }

        let kernel = ScheduledKernel::from_resolved_alternative(
            resolved,
            graph,
            kernel_reqs,
            sync_protocol,
            coordinate_map,
        );
        self.nodes.push(StepNode::Kernel(kernel));
        Ok(node_id)
    }

}

#[cfg(any(test, feature = "test-fixtures"))]
impl<'p> PlanBuilder<'p> {
    /// Push a kernel built directly through the sole module-private constructor
    /// [`ScheduledKernel::from_resolved_alternative`], assembling a single owned
    /// [`ResolvedLaunchPayload`] and delegating to [`Self::push_resolved_launch`].
    #[allow(clippy::too_many_arguments)]
    pub fn push_resolved_kernel(
        &mut self,
        alternative: crate::planning::providers::ExecutableAlternative,
        local_layout: crate::scratch::LaunchLocalSmemLayout,
        derived_fences: Vec<crate::scratch::DerivedFence>,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
    ) -> Result<StepNodeId, String> {
        let launch_payload = alternative
            .launch_payloads()
            .into_iter()
            .next()
            .ok_or_else(|| {
                format!(
                    "resolved kernel '{}' has zero launch payloads",
                    alternative.diagnostic_label
                )
            })?;
        let resolved = ResolvedLaunchPayload {
            alternative,
            launch_payload,
            local_layout,
            derived_fences,
            grid,
            block,
            budget,
            tile_pipeline: None,
            multi_row_warp_mapping: None,
            coordinate_map_override: None,
            exact_math: false,
            has_checks: false,
            online_softmax_split: None,
            split_reduce: None,
            flash_attention_mma: None,
            known_head_dim_w: None,
        };
        self.push_resolved_launch(resolved, graph)
    }

    pub fn set_kernel_known_head_dim_w(&mut self, node_id: StepNodeId, w: Option<(SymExpr, u32)>) {
        if let Some(StepNode::Kernel(k)) = self.nodes.get_mut(node_id.0) {
            assert!(
                !k.is_resolved_from_alternative(),
                "cannot mutate resolved ScheduledKernel '{}' via fixture setter set_kernel_known_head_dim_w",
                k.resolved_alternative()
                    .map_or("unknown", |a| a.diagnostic_label)
            );
            k.known_head_dim_w = w;
        }
    }

    pub fn set_kernel_split_reduce(&mut self, node_id: StepNodeId, spec: SplitReduceSpec) {
        if let Some(StepNode::Kernel(k)) = self.nodes.get_mut(node_id.0) {
            assert!(
                !k.is_resolved_from_alternative(),
                "cannot mutate resolved ScheduledKernel '{}' via fixture setter set_kernel_split_reduce",
                k.resolved_alternative()
                    .map_or("unknown", |a| a.diagnostic_label)
            );
            k.split_reduce = Some(spec);
        }
    }

    pub fn set_kernel_prequant_acts(
        &mut self,
        node_id: StepNodeId,
        specs: Vec<CpuActPreQuantSpec>,
    ) {
        if let Some(StepNode::Kernel(k)) = self.nodes.get_mut(node_id.0) {
            assert!(
                !k.is_resolved_from_alternative(),
                "cannot mutate resolved ScheduledKernel '{}' via fixture setter set_kernel_prequant_acts",
                k.resolved_alternative()
                    .map_or("unknown", |a| a.diagnostic_label)
            );
            k.prequant_acts = specs;
        }
    }


}

impl<'p> PlanBuilder<'p> {
    pub fn push_host_wait(&mut self, proto: ProtocolNode) -> StepNodeId {
        let id = StepNodeId(self.nodes.len());
        self.nodes.push(StepNode::HostWait(proto));
        id
    }

    pub fn push_host_publish(&mut self, proto: ProtocolNode) -> StepNodeId {
        let id = StepNodeId(self.nodes.len());
        self.nodes.push(StepNode::HostPublish(proto));
        id
    }

    pub fn push_request_pages(&mut self, page: PageProtocolNode) -> StepNodeId {
        let id = StepNodeId(self.nodes.len());
        self.nodes.push(StepNode::RequestPages(page));
        id
    }

    pub fn push_await_pages(&mut self, page: PageProtocolNode) -> StepNodeId {
        let id = StepNodeId(self.nodes.len());
        self.nodes.push(StepNode::AwaitPages(page));
        id
    }

    pub fn push_edge(&mut self, from: StepNodeId, to: StepNodeId, kind: StepEdgeKind) {
        self.edges.push(StepEdge { from, to, kind });
    }

    /// Refuses to eliminate any domain with observable side effects.
    pub fn mark_domain_eliminated(&mut self, wd: WorkDomainId, reason: String) -> Result<(), String> {
        let rec = self.source_domain(wd)?;
        if rec.has_observable_side_effect {
            return Err(format!(
                "cannot eliminate WorkDomainId {wd:?}: domain has observable side effects"
            ));
        }
        let entry = self
            .domain_status
            .iter_mut()
            .find(|(id, _)| *id == wd)
            .ok_or_else(|| format!("unknown WorkDomainId {wd:?}"))?;
        entry.1 = WorkDomainStatus::ProvenEliminated { reason };
        Ok(())
    }

    /// Finalizes the [`CompiledArtifact`], deriving mandatory publication-to-wait
    /// edges from node tensors and refusing to finish if any source domain is
    /// unaccounted for or if `StepGraph` contains a deadlock cycle.
    pub fn finish(self, optimality: PlanOptimality) -> Result<CompiledArtifact, String> {
        self.finish_with_row_reductions(optimality, |_, _, _| true)
    }

    /// Complete row-parallel launches with the same fold admission decision
    /// as the emitter. A serial loop inside a row needs no shared partials.
    pub fn finish_with_row_reductions(
        mut self,
        optimality: PlanOptimality,
        row_reduces: impl Fn(AxisId, &[seismic_loop_ir::StmtId], ReductionOrder) -> bool,
    ) -> Result<CompiledArtifact, String> {
        for (wd, status) in &self.domain_status {
            if matches!(status, WorkDomainStatus::Unassigned) {
                return Err(format!(
                    "cannot finish CompiledArtifact: source WorkDomainId {wd:?} unaccounted for"
                ));
            }
        }
        for node in &self.nodes {
            match node {
                StepNode::HostPublish(p) | StepNode::HostWait(p) => p.validate()?,
                StepNode::RequestPages(p) | StepNode::AwaitPages(p) => p.protocol.validate()?,
                StepNode::Kernel(_) => {}
            }
        }
        // Automatically derive PublishToWait edges from HostPublish -> HostWait
        // matching BOTH `slot_tensor` AND `generation` so sequential slot reuse
        // `P(q) -> W(q) -> P(q+1) -> W(q+1)` does not synthesize a false cycle
        // while same-generation wait-before-publish deadlocks are still rejected.
        for (pub_idx, pub_node) in self.nodes.iter().enumerate() {
            if let StepNode::HostPublish(p) = pub_node {
                for (wait_idx, wait_node) in self.nodes.iter().enumerate() {
                    let wait_proto = match wait_node {
                        StepNode::HostWait(w) => Some(w),
                        StepNode::Kernel(k) => k.in_dispatch_wait(),
                        _ => None,
                    };
                    if let Some(w) = wait_proto {
                        if w.slot_tensor == p.slot_tensor && w.generation == p.generation {
                            let edge = StepEdge {
                                from: StepNodeId(pub_idx),
                                to: StepNodeId(wait_idx),
                                kind: StepEdgeKind::PublishToWait,
                            };
                            if !self.edges.contains(&edge) {
                                self.edges.push(edge);
                            }
                        }
                    }
                }
            }
        }
        // Automatically derive generation-scoped RequestToAwait edges from
        // RequestPages -> AwaitPages matching BOTH `slot_tensor` AND `generation`.
        // Reject any AwaitPages with no matching RequestPages (fail-closed) and
        // reject same-generation await-before-request cycles via verify_acyclic().
        for (await_idx, await_node) in self.nodes.iter().enumerate() {
            if let StepNode::AwaitPages(aw) = await_node {
                let mut matched = false;
                for (req_idx, req_node) in self.nodes.iter().enumerate() {
                    if let StepNode::RequestPages(req) = req_node {
                        if req.slot_tensor() == aw.slot_tensor()
                            && req.generation() == aw.generation()
                        {
                            matched = true;
                            let edge = StepEdge {
                                from: StepNodeId(req_idx),
                                to: StepNodeId(await_idx),
                                kind: StepEdgeKind::RequestToAwait,
                            };
                            if !self.edges.contains(&edge) {
                                self.edges.push(edge);
                            }
                        }
                    }
                }
                if !matched {
                    return Err(format!(
                        "AwaitPages {:?} (slot {:?}, gen {}) has no matching RequestPages node",
                        StepNodeId(await_idx),
                        aw.slot_tensor(),
                        aw.generation()
                    ));
                }
            }
        }
        crate::scratch::finalize_launch_local_smem_layouts(
            self.program,
            &self.target,
            &self.dag_scratch_plans,
            &mut self.nodes,
            &row_reduces,
        )?;
        let step_graph = StepGraph {
            nodes: self.nodes,
            edges: self.edges,
        };
        verify::verify_step_graph(&step_graph, &self.target).map_err(|e| e.to_string())?;
        Ok(CompiledArtifact {
            source_hash: self.program.source_hash,
            precision: self.program.precision.clone(),
            target: self.target,
            source_body: self.program.body.clone(),
            step_graph,
            work_domains: self.domain_status,
            bind_requirements: self.bind_requirements,
            optimality,
            dag_scratch_plans: self.dag_scratch_plans,


        })
    }

    fn source_domain(&self, wd: WorkDomainId) -> Result<&seismic_loop_ir::WorkDomainRecord, String> {
        self.program
            .work_domains
            .iter()
            .find(|d| d.id == wd)
            .ok_or_else(|| format!("WorkDomainId {wd:?} not present in source LoopProgram"))
    }

    fn validate_reduction_block(
        &self,
        block: [u32; 3],
        budget: ResourceBudget,
        kind_name: &str,
    ) -> Result<(), String> {
        let bx = block[0];
        let subgroup_size = budget
            .required_subgroup_size
            .unwrap_or_else(|| self.target.capabilities().subgroup.fixed_width_or_scalar());
        if subgroup_size > 0 {
            if bx > subgroup_size && bx % subgroup_size != 0 {
                return Err(format!(
                    "{kind_name} block[0]={bx} must be a multiple of subgroup_size={subgroup_size}"
                ));
            }
            if bx < subgroup_size && !bx.is_power_of_two() {
                return Err(format!(
                    "{kind_name} block[0]={bx} below subgroup_size={subgroup_size} must be a power of two"
                ));
            }
        }
        Ok(())
    }

    fn collect_store_tensors_for_stmts(
        block: &seismic_loop_ir::Block,
        target_stmts: &[seismic_loop_ir::StmtId],
        out: &mut Vec<TensorId>,
    ) {
        for (sid, stmt) in &block.stmts {
            match stmt {
                seismic_loop_ir::Stmt::Store { tensor, .. } => {
                    if target_stmts.contains(sid) && !out.contains(tensor) {
                        out.push(*tensor);
                    }
                }
                seismic_loop_ir::Stmt::For { body, .. } => {
                    Self::collect_store_tensors_for_stmts(body, target_stmts, out);
                }
                seismic_loop_ir::Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    Self::collect_store_tensors_for_stmts(then_block, target_stmts, out);
                    Self::collect_store_tensors_for_stmts(else_block, target_stmts, out);
                }
                seismic_loop_ir::Stmt::While {
                    cond_block, body, ..
                } => {
                    Self::collect_store_tensors_for_stmts(cond_block, target_stmts, out);
                    Self::collect_store_tensors_for_stmts(body, target_stmts, out);
                }
                _ => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_node_with_resolved(
        &self,
        graph: &ScheduledGraph,
        node: &ScheduledNode,
        block: [u32; 3],
        budget: ResourceBudget,
        root_mode: RootExecutionMode,
        launch: Option<&ResolvedLaunchPayload>,
        reqs_out: &mut Vec<TensorBindRequirement>,
    ) -> Result<(), String> {
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { .. } => {
                // Close the silent scalar escape hatch in Standard mode!
                // A nested `AssociativeReduce` inside a non-hoistable sequential
                // `ControlLoop` / `SequentialCarry` is permitted when the enclosing
                // sequential domain is co-owned by the same node; standalone
                // `AssociativeReduce` and all `Contraction` domains remain forbidden.
                if !self.program.precision.has_any_exact_observable() {
                    let has_enclosing_control = node.work_domains.iter().any(|&wd| {
                        self.source_domain(wd).is_ok_and(|rec| {
                            matches!(
                                rec.kind,
                                WorkDomainKind::ControlLoop | WorkDomainKind::SequentialCarry
                            )
                        })
                    });
                    let resolved_by_provider = launch.is_some_and(|resolved| {
                        !matches!(
                            resolved.alternative.payload,
                            crate::planning::providers::TypedOpExecutionPayload::RegionComposite(_)
                        )
                    });
                    for &wd in &node.work_domains {
                        let rec = self.source_domain(wd)?;
                        let forbidden = if resolved_by_provider {
                            false
                        } else {
                            match rec.kind {
                                WorkDomainKind::Contraction => true,
                                WorkDomainKind::AssociativeReduce => !has_enclosing_control,
                                _ => false,
                            }
                        };
                        if forbidden {
                            return Err(format!(
                                "Standard mode forbids hiding hot {:?} domain {:?} in ControlOrScalar",
                                rec.kind, wd
                            ));
                        }
                    }
                }
                Ok(())
            }
            ScheduledNodeKind::ExactOrderedParallelOut {
                stmts,
                parallel_output_axes,
            } => {
                if stmts.is_empty() {
                    return Err(
                        "ExactOrderedParallelOut requires at least one source StmtId in stmts"
                            .to_string(),
                    );
                }
                if parallel_output_axes.contains(&u32::MAX) {
                    return Err(
                        "ExactOrderedParallelOut forbids u32::MAX sentinel axis (use RootExecutionMode::SequentialSingleRoot)"
                            .to_string(),
                    );
                }
                if parallel_output_axes.is_empty() && !root_mode.is_sequential_single_root() {
                    return Err(
                        "ExactOrderedParallelOut requires non-empty parallel_output_axes unless RootExecutionMode::SequentialSingleRoot"
                            .to_string(),
                    );
                }
                Ok(())
            }
            ScheduledNodeKind::Contract { recipes, .. } => {
                let node_uses_mma = recipes.iter().any(|(_, r)| r.mma().is_some());
                if self.program.precision.has_any_exact_observable() {
                    use crate::planning::providers::{ContractMapPayload, TypedOpExecutionPayload};
                    let ordered = launch.is_some_and(|resolved| matches!(
                        &resolved.alternative.payload,
                        TypedOpExecutionPayload::ContractMap(
                            ContractMapPayload::ContractMultiRowWarp { realization, .. }
                        ) if realization.preserves_exact_order()
                            && node.mapping == realization.mapping
                            && self.target.cpu_simd_lanes().is_some()
                            && resolved.multi_row_warp_mapping.as_ref() == Some(realization.mrw_mapping.as_ref())
                            && resolved.split_reduce.is_none()
                            && resolved.tile_pipeline.is_none()
                    ));
                    if node_uses_mma || !ordered {
                        return Err(
                            "Exact plan forbids reordered Contract (use ExactOrderedParallelOut)"
                                .to_string(),
                        );
                    }
                }
                self.validate_reduction_block(block, budget, "Contract")?;
                for (tensor_id, recipe) in recipes {
                    if let Some(spec) = recipe.mma() {
                        if !self.target.capabilities().matrix_atoms.contains(spec) {
                            return Err(format!(
                                "device {:?} does not support MatrixAtomSpec {:?}",
                                self.target.device_id(),
                                spec
                            ));
                        }
                    }
                    for r in recipe.bind_requirements() {
                        let treq = TensorBindRequirement {
                            tensor: *tensor_id,
                            requirement: r.clone(),
                        };
                        if !reqs_out.contains(&treq) {
                            reqs_out.push(treq);
                        }
                    }
                    // Flattening a rank-3 dense activation `[M, Q, W]` into a 2D
                    // `[M, Q*W]` contraction walk, staging a rank-2 MMA operand
                    // `[M, K]` / `[N, K]` (dense A or quantized B), or reading a
                    // direct-memory rank-2 quantized weight via `BoundViewOrigin::Contiguous`
                    // assumes canonical row-major contiguous storage. Compiler-owned
                    // `TensorRole::Scratch` is contiguous by construction; external
                    // tensors require a bind-time `ContiguousLayout` proof so
                    // strided/sliced/pitched views fail closed instead of silently
                    // reading padding as the next row.
                    if let Some(decl) = self.program.tensors.iter().find(|t| t.id == *tensor_id) {
                        let is_quantized = !matches!(
                            recipe.format().kind(),
                            seismic_lang::registry::RepresentationKind::Dense(_)
                        );
                        let is_direct_memory = matches!(
                            decl.view.access,
                            seismic_loop_ir::StorageAccess::DeviceRead
                                | seismic_loop_ir::StorageAccess::DeviceReadWrite
                        );
                        let needs_contiguous = decl.role != seismic_loop_ir::TensorRole::Scratch
                            && (decl.view.extents.len() == 3
                                || (node_uses_mma && decl.view.extents.len() == 2)
                                || (is_quantized
                                    && is_direct_memory
                                    && decl.view.extents.len() == 2));
                        if needs_contiguous {
                            let treq = TensorBindRequirement {
                                tensor: *tensor_id,
                                requirement: BindRequirement::ContiguousLayout,
                            };
                            if !reqs_out.contains(&treq) {
                                reqs_out.push(treq);
                            }
                        }
                    }
                }
                // External MMA result tensors (either written directly via
                // `ValueResidency::Global(out_tid)` or absorbed from a trivial
                // identity-store epilogue `ExactOrderedParallelOut`) are stored
                // with row stride `N * elem_bytes` by `mma_store_global_masked`,
                // so they also require a bind-time `ContiguousLayout` proof.
                if node_uses_mma {
                    let mut mma_out_tensors: Vec<TensorId> = Vec::new();
                    for edge in &node.outputs {
                        match edge.residency {
                            ValueResidency::Global(out_tid) => {
                                if !mma_out_tensors.contains(&out_tid) {
                                    mma_out_tensors.push(out_tid);
                                }
                            }
                            ValueResidency::Register if edge.consumers.len() == 1 => {
                                if let Some(c_node) = graph.nodes.get(edge.consumers[0]) {
                                    if let ScheduledNodeKind::ExactOrderedParallelOut {
                                        stmts,
                                        parallel_output_axes,
                                    } = &c_node.kind
                                    {
                                        if stmts.len() == 1 && parallel_output_axes.len() == 2 {
                                            Self::collect_store_tensors_for_stmts(
                                                &self.program.body,
                                                stmts,
                                                &mut mma_out_tensors,
                                            );
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    for out_tid in mma_out_tensors {
                        if let Some(decl) = self.program.tensors.iter().find(|t| t.id == out_tid) {
                            if decl.role != seismic_loop_ir::TensorRole::Scratch
                                && decl.view.extents.len() >= 2
                            {
                                let treq = TensorBindRequirement {
                                    tensor: out_tid,
                                    requirement: BindRequirement::ContiguousLayout,
                                };
                                if !reqs_out.contains(&treq) {
                                    reqs_out.push(treq);
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
            ScheduledNodeKind::PartitionedReduce { .. } => {
                if self.program.precision.has_any_exact_observable() {
                    return Err("Exact plan forbids PartitionedReduce reassociation".to_string());
                }
                self.validate_reduction_block(block, budget, "PartitionedReduce")?;
                Ok(())
            }
            ScheduledNodeKind::ChunkedWy { .. } => {
                if self.program.precision.has_any_exact_observable() {
                    return Err("Exact plan forbids ChunkedWy reassociation".to_string());
                }
                for &wd in &node.work_domains {
                    let rec = self.source_domain(wd)?;
                    if rec.has_observable_side_effect {
                        return Err(format!(
                            "ChunkedWy forbidden on domain {:?} with observable side effect / checkpoint",
                            wd
                        ));
                    }
                }
                Ok(())
            }
            ScheduledNodeKind::MatrixChunkedWy { spec } => {
                if self.program.precision.has_any_exact_observable() {
                    return Err("Exact plan forbids MatrixChunkedWy reassociation".to_string());
                }
                let tile = &spec.phases.tile;
                if tile.chunk_c == 0 || tile.bv == 0 || tile.w_cap == 0
                    || !tile.subgroup_width.is_power_of_two()
                    || tile.block_threads == 0 || tile.block_threads % tile.subgroup_width != 0
                    || block != [tile.block_threads, 1, 1]
                    || budget.required_subgroup_size != Some(tile.subgroup_width)
                {
                    return Err(format!("MatrixChunkedWy invalid launch geometry: {tile:?}"));
                }
                if spec.phases.smem_bytes == 0 || budget.smem_bytes < spec.phases.smem_bytes {
                    return Err("MatrixChunkedWy requires the solved local layout".to_string());
                }
                for &wd in &node.work_domains {
                    let rec = self.source_domain(wd)?;
                    if rec.has_observable_side_effect {
                        return Err(format!(
                            "MatrixChunkedWy forbidden on domain {:?} with observable side effect / checkpoint",
                            wd
                        ));
                    }
                }
                Ok(())
            }
            ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                if !self.program.precision.allows_i8_activation_quant() {
                    return Err("PrecisionContract forbids PreQuantizeActI8 activation quantization".to_string());
                }
                if spec.group_elems == 0 || spec.group_elems % 4 != 0 || spec.group_elems > 64 {
                    return Err(format!(
                        "PreQuantizeActI8 requires group_elems in 4..=64 (multiple of 4), got {}",
                        spec.group_elems
                    ));
                }
                let expected_packet_bytes =
                    CpuActPreQuantSpec::packet_bytes_for_group(spec.group_elems);
                if spec.packet_bytes != expected_packet_bytes {
                    return Err(format!(
                        "PreQuantizeActI8 requires packet_bytes == group_elems + {} (expected {expected_packet_bytes}, got {})",
                        CpuActPreQuantSpec::PACKET_HEADER_BYTES,
                        spec.packet_bytes
                    ));
                }
                Ok(())
            }
        }
    }

    fn mark_domain_realized(
        &mut self,
        wd: WorkDomainId,
        node_idx: usize,
        kind: &ScheduledNodeKind,
    ) -> Result<(), String> {
        let entry = self
            .domain_status
            .iter_mut()
            .find(|(id, _)| *id == wd)
            .ok_or_else(|| format!("unknown WorkDomainId {wd:?}"))?;
        entry.1 = match kind {
            ScheduledNodeKind::ControlOrScalar { .. } => WorkDomainStatus::OrderedOrControl {
                reason: "control_or_scalar".to_string(),
            },
            ScheduledNodeKind::ExactOrderedParallelOut { .. } => WorkDomainStatus::Realized {
                node_idx,
                unit: "exact_ordered_parallel_out".to_string(),
            },
            ScheduledNodeKind::Contract { .. } => WorkDomainStatus::Realized {
                node_idx,
                unit: "contract".to_string(),
            },
            ScheduledNodeKind::PartitionedReduce { .. } => WorkDomainStatus::Realized {
                node_idx,
                unit: "partitioned_reduce".to_string(),
            },
            ScheduledNodeKind::ChunkedWy { .. } => WorkDomainStatus::Realized {
                node_idx,
                unit: "chunked_wy".to_string(),
            },
            ScheduledNodeKind::MatrixChunkedWy { .. } => WorkDomainStatus::Realized {
                node_idx,
                unit: "matrix_chunked_wy".to_string(),
            },
            ScheduledNodeKind::PreQuantizeActI8 { .. } => WorkDomainStatus::Realized {
                node_idx,
                unit: "prequantize_act_i8".to_string(),
            },
        };
        Ok(())
    }
}

use std::collections::{HashMap, HashSet};

/// Inter-node CTA barrier classification shared between realization pricing
/// (`seismic_schedule`) and SIMT lowering (`seismic_codegen`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeBoundaryBarrier {
    None,
    Shared,
    Global,
}

/// Returns `true` if the inter-node barrier after `nodes[idx]` may order any
/// global-memory RAW, WAW, or WAR hazard between `nodes[..=idx]` and
/// `nodes[idx + 1..]`. Fails closed (`true`) on atomics, repacks, or tensors
/// without a known `StorageId`.
pub fn node_boundary_needs_global_barrier_with_lookup<'a>(
    nodes: &[ScheduledNode],
    idx: usize,
    lookup_stmt: &dyn Fn(StmtId) -> Option<&'a seismic_loop_ir::Stmt>,
    lookup_storage: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
) -> bool {
    use seismic_loop_ir::Stmt;
    fn collect_stmt<'a>(
        stmt: &Stmt,
        lookup_storage: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
        reads: &mut HashSet<seismic_loop_ir::StorageId>,
        writes: &mut HashSet<seismic_loop_ir::StorageId>,
    ) -> bool {
        match stmt {
            Stmt::Atomic { .. } | Stmt::Repack { .. } => false,
            Stmt::Load { tensor, .. } => {
                let Some(sid) = lookup_storage(*tensor) else {
                    return false;
                };
                reads.insert(sid);
                true
            }
            Stmt::Store { tensor, .. } => {
                let Some(sid) = lookup_storage(*tensor) else {
                    return false;
                };
                writes.insert(sid);
                true
            }
            Stmt::For { body, .. } => body
                .stmts
                .iter()
                .all(|(_, s)| collect_stmt(s, lookup_storage, reads, writes)),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                then_block
                    .stmts
                    .iter()
                    .all(|(_, s)| collect_stmt(s, lookup_storage, reads, writes))
                    && else_block
                        .stmts
                        .iter()
                        .all(|(_, s)| collect_stmt(s, lookup_storage, reads, writes))
            }
            Stmt::While { cond_block, body, .. } => {
                cond_block
                    .stmts
                    .iter()
                    .all(|(_, s)| collect_stmt(s, lookup_storage, reads, writes))
                    && body
                        .stmts
                        .iter()
                        .all(|(_, s)| collect_stmt(s, lookup_storage, reads, writes))
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {
                true
            }
        }
    }

    fn collect_node<'a>(
        node: &ScheduledNode,
        lookup_stmt: &dyn Fn(StmtId) -> Option<&'a Stmt>,
        lookup_storage: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
        reads: &mut HashSet<seismic_loop_ir::StorageId>,
        writes: &mut HashSet<seismic_loop_ir::StorageId>,
    ) -> bool {
        for edge in &node.outputs {
            if let ValueResidency::Global(tid) = edge.residency {
                let Some(sid) = lookup_storage(tid) else {
                    return false;
                };
                writes.insert(sid);
            }
        }
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block } => block
                .stmts
                .iter()
                .all(|(_, s)| collect_stmt(s, lookup_storage, reads, writes)),
            ScheduledNodeKind::ExactOrderedParallelOut { .. }
            | ScheduledNodeKind::Contract { .. }
            | ScheduledNodeKind::PartitionedReduce { .. }
            | ScheduledNodeKind::ChunkedWy { .. } => node.statement_ids().iter().all(|sid| {
                lookup_stmt(*sid)
                    .is_some_and(|stmt| collect_stmt(stmt, lookup_storage, reads, writes))
            }),
            ScheduledNodeKind::MatrixChunkedWy { .. }
            | ScheduledNodeKind::PreQuantizeActI8 { .. } => false,
        }
    }

    let mut pre_reads = HashSet::new();
    let mut pre_writes = HashSet::new();
    for node in &nodes[..=idx] {
        if !collect_node(node, lookup_stmt, lookup_storage, &mut pre_reads, &mut pre_writes) {
            return true;
        }
    }
    let mut post_reads = HashSet::new();
    let mut post_writes = HashSet::new();
    for node in &nodes[idx + 1..] {
        if !collect_node(node, lookup_stmt, lookup_storage, &mut post_reads, &mut post_writes) {
            return true;
        }
    }
    !pre_writes.is_disjoint(&post_reads)
        || !pre_writes.is_disjoint(&post_writes)
        || !pre_reads.is_disjoint(&post_writes)
}

/// Single-owner inter-node CTA barrier decision used by both realization
/// barrier accounting and SIMT kernel emission.
#[allow(clippy::too_many_arguments)]
pub fn node_boundary_barrier_with_lookup<'a>(
    nodes: &[ScheduledNode],
    idx: usize,
    has_contract: bool,
    has_shared_scratch: bool,
    smem_bytes: u32,
    block_threads: u32,
    next_absorbed: bool,
    lookup_stmt: &dyn Fn(StmtId) -> Option<&'a seismic_loop_ir::Stmt>,
    lookup_storage: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
) -> NodeBoundaryBarrier {
    if !((!has_contract || has_shared_scratch)
        && idx + 1 < nodes.len()
        && !next_absorbed
        && block_threads > 1)
    {
        return NodeBoundaryBarrier::None;
    }
    if node_boundary_needs_global_barrier_with_lookup(nodes, idx, lookup_stmt, lookup_storage) {
        NodeBoundaryBarrier::Global
    } else if has_shared_scratch
        || smem_bytes > 0
        || nodes
            .iter()
            .flat_map(|n| &n.outputs)
            .any(|e| matches!(e.residency, ValueResidency::Shared { .. }))
    {
        NodeBoundaryBarrier::Shared
    } else {
        NodeBoundaryBarrier::None
    }
}

/// Lane-private CTA-cooperative access schedule for one `StorageId` within a
/// `Stmt::For` loop: every access to that storage uses the same `TensorId`,
/// identical loop-invariant `prefix` indices, and the loop axis as the final
/// index under `(start, end, step)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LanePrivateSchedule {
    pub tensor: TensorId,
    pub prefix: Vec<seismic_loop_ir::PureExpr>,
    pub start: SymExpr,
    pub end: SymExpr,
    pub step: SymExpr,
}

/// Summarize storage reads, storage writes, and optional per-storage
/// [`LanePrivateSchedule`] for a CTA-coop `Stmt::For` body. Returns `None` if
/// any access is unanalyzable (`Atomic`, `Repack`, or missing `StorageId`).
pub fn cta_coop_loop_storage_profile(
    axis: AxisId,
    start: &SymExpr,
    end: &SymExpr,
    step: &SymExpr,
    body: &seismic_loop_ir::Block,
    lookup_storage: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
) -> Option<(
    HashSet<seismic_loop_ir::StorageId>,
    HashSet<seismic_loop_ir::StorageId>,
    HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>>,
)> {
    use seismic_loop_ir::{PureExpr, Stmt};

    fn pure_mentions_axis(expr: &PureExpr, axis: AxisId) -> bool {
        match expr {
            PureExpr::Axis(a) => *a == axis,
            PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Extent { .. } => false,
            PureExpr::Unary { arg, .. }
            | PureExpr::RoundTo { arg, .. }
            | PureExpr::Cast { arg, .. }
            | PureExpr::Bitcast { arg, .. } => pure_mentions_axis(arg, axis),
            PureExpr::Math { args, .. } => args.iter().any(|a| pure_mentions_axis(a, axis)),
            PureExpr::Binary { lhs, rhs, .. } => {
                pure_mentions_axis(lhs, axis) || pure_mentions_axis(rhs, axis)
            }
            PureExpr::Fma { a, b, c, .. } => {
                pure_mentions_axis(a, axis)
                    || pure_mentions_axis(b, axis)
                    || pure_mentions_axis(c, axis)
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                pure_mentions_axis(cond, axis)
                    || pure_mentions_axis(then_val, axis)
                    || pure_mentions_axis(else_val, axis)
            }
        }
    }

    fn record_access(
        tensor: TensorId,
        indices: &[PureExpr],
        axis: AxisId,
        start_s: &SymExpr,
        end_s: &SymExpr,
        step_s: &SymExpr,
        lookup_storage: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
        target_set: &mut HashSet<seismic_loop_ir::StorageId>,
        schedules: &mut HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>>,
    ) -> bool {
        let Some(sid) = lookup_storage(tensor) else {
            return false;
        };
        target_set.insert(sid);
        let candidate = if let Some((last, prefix)) = indices.split_last() {
            if *last == PureExpr::Axis(axis)
                && prefix.iter().all(|ix| !pure_mentions_axis(ix, axis))
            {
                Some(LanePrivateSchedule {
                    tensor,
                    prefix: prefix.to_vec(),
                    start: start_s.clone(),
                    end: end_s.clone(),
                    step: step_s.clone(),
                })
            } else {
                None
            }
        } else {
            None
        };
        match schedules.get_mut(&sid) {
            None => {
                schedules.insert(sid, candidate);
            }
            Some(existing) => {
                if existing.as_ref() != candidate.as_ref() {
                    *existing = None;
                }
            }
        }
        true
    }

    fn walk(
        block: &seismic_loop_ir::Block,
        axis: AxisId,
        start_s: &SymExpr,
        end_s: &SymExpr,
        step_s: &SymExpr,
        lookup_storage: &dyn Fn(TensorId) -> Option<seismic_loop_ir::StorageId>,
        reads: &mut HashSet<seismic_loop_ir::StorageId>,
        writes: &mut HashSet<seismic_loop_ir::StorageId>,
        schedules: &mut HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Atomic { .. } | Stmt::Repack { .. } => return false,
                Stmt::Load { tensor, indices, .. } => {
                    if !record_access(
                        *tensor,
                        indices,
                        axis,
                        start_s,
                        end_s,
                        step_s,
                        lookup_storage,
                        reads,
                        schedules,
                    ) {
                        return false;
                    }
                }
                Stmt::Store { tensor, indices, .. } => {
                    if !record_access(
                        *tensor,
                        indices,
                        axis,
                        start_s,
                        end_s,
                        step_s,
                        lookup_storage,
                        writes,
                        schedules,
                    ) {
                        return false;
                    }
                }
                Stmt::For { body, .. } => {
                    if !walk(body, axis, start_s, end_s, step_s, lookup_storage, reads, writes, schedules) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !walk(then_block, axis, start_s, end_s, step_s, lookup_storage, reads, writes, schedules)
                        || !walk(else_block, axis, start_s, end_s, step_s, lookup_storage, reads, writes, schedules)
                    {
                        return false;
                    }
                }
                Stmt::While { cond_block, body, .. } => {
                    if !walk(cond_block, axis, start_s, end_s, step_s, lookup_storage, reads, writes, schedules)
                        || !walk(body, axis, start_s, end_s, step_s, lookup_storage, reads, writes, schedules)
                    {
                        return false;
                    }
                }
                Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
            }
        }
        true
    }

    let start_s = start.simplify();
    let end_s = end.simplify();
    let step_s = step.simplify();
    let mut reads = HashSet::new();
    let mut writes = HashSet::new();
    let mut schedules = HashMap::new();
    if walk(body, axis, &start_s, &end_s, &step_s, lookup_storage, &mut reads, &mut writes, &mut schedules) {
        Some((reads, writes, schedules))
    } else {
        None
    }
}

/// Returns `true` iff every storage hazard (`RAW`, `WAW`, `WAR`) between a
/// deferred set of CTA-coop loop accesses and a subsequent CTA-coop loop is
/// strictly lane-private (identical [`LanePrivateSchedule`] on both sides), so
/// single-thread program order guarantees visibility without a CTA barrier.
pub fn cta_coop_accesses_barrier_free(
    prev_reads: &HashSet<seismic_loop_ir::StorageId>,
    prev_writes: &HashSet<seismic_loop_ir::StorageId>,
    prev_schedules: &HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>>,
    next_reads: &HashSet<seismic_loop_ir::StorageId>,
    next_writes: &HashSet<seismic_loop_ir::StorageId>,
    next_schedules: &HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>>,
) -> bool {
    let same_lane_private = |sid: &seismic_loop_ir::StorageId| -> bool {
        matches!(
            (prev_schedules.get(sid), next_schedules.get(sid)),
            (Some(Some(a)), Some(Some(b))) if a == b
        )
    };
    prev_writes
        .intersection(next_reads)
        .chain(prev_writes.intersection(next_writes))
        .chain(prev_reads.intersection(next_writes))
        .all(same_lane_private)
}

struct CtaBarrierProgramIndex<'a> {
    stmts: HashMap<StmtId, &'a seismic_loop_ir::Stmt>,
    storages: HashMap<TensorId, seismic_loop_ir::StorageId>,
    read_storages: HashSet<seismic_loop_ir::StorageId>,
    guarded_stmts: HashSet<StmtId>,
    val_defs: HashMap<ValId, (StmtId, &'a seismic_loop_ir::Stmt)>,
    tensor_extents: HashMap<TensorId, &'a [SymExpr]>,
}

impl<'a> CtaBarrierProgramIndex<'a> {
    fn build(program: &'a seismic_loop_ir::LoopProgram) -> Self {
        let mut stmts = HashMap::new();
        let mut guarded_stmts = HashSet::new();
        let mut val_defs = HashMap::new();
        let mut read_storages = HashSet::new();
        let storages: HashMap<TensorId, seismic_loop_ir::StorageId> = program
            .tensors
            .iter()
            .map(|t| (t.id, t.view.storage))
            .collect();
        let tensor_extents: HashMap<TensorId, &'a [SymExpr]> = program
            .tensors
            .iter()
            .map(|t| (t.id, t.view.extents.as_slice()))
            .collect();
        fn walk<'a>(
            block: &'a seismic_loop_ir::Block,
            guarded: bool,
            storages: &HashMap<TensorId, seismic_loop_ir::StorageId>,
            stmts: &mut HashMap<StmtId, &'a seismic_loop_ir::Stmt>,
            guarded_stmts: &mut HashSet<StmtId>,
            val_defs: &mut HashMap<ValId, (StmtId, &'a seismic_loop_ir::Stmt)>,
            read_storages: &mut HashSet<seismic_loop_ir::StorageId>,
        ) {
            use seismic_loop_ir::{RegionParam, Stmt};
            for (sid, stmt) in &block.stmts {
                stmts.insert(*sid, stmt);
                if guarded {
                    guarded_stmts.insert(*sid);
                }
                match stmt {
                    Stmt::Let { dst, .. } | Stmt::DivRem { dst, .. } => {
                        val_defs.insert(*dst, (*sid, stmt));
                    }
                    Stmt::Load { dst, tensor, .. } => {
                        val_defs.insert(*dst, (*sid, stmt));
                        if let Some(&s) = storages.get(tensor) {
                            read_storages.insert(s);
                        }
                    }
                    Stmt::Repack { src, .. } => {
                        if let Some(&s) = storages.get(src) {
                            read_storages.insert(s);
                        }
                    }
                    Stmt::Atomic { tensor, .. } => {
                        if let Some(&s) = storages.get(tensor) {
                            read_storages.insert(s);
                        }
                    }
                    Stmt::For { body, .. } => {
                        walk(body, guarded, storages, stmts, guarded_stmts, val_defs, read_storages)
                    }
                    Stmt::If {
                        then_block,
                        else_block,
                        joins,
                        ..
                    } => {
                        for (param, _, _) in joins {
                            if let RegionParam::Scalar(dst, _) = param {
                                val_defs.insert(*dst, (*sid, stmt));
                            }
                        }
                        walk(then_block, true, storages, stmts, guarded_stmts, val_defs, read_storages);
                        walk(else_block, true, storages, stmts, guarded_stmts, val_defs, read_storages);
                    }
                    Stmt::While { cond_block, body, .. } => {
                        walk(cond_block, guarded, storages, stmts, guarded_stmts, val_defs, read_storages);
                        walk(body, guarded, storages, stmts, guarded_stmts, val_defs, read_storages);
                    }
                    Stmt::Store { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
                }
            }
        }
        walk(
            &program.body,
            false,
            &storages,
            &mut stmts,
            &mut guarded_stmts,
            &mut val_defs,
            &mut read_storages,
        );
        Self {
            stmts,
            storages,
            read_storages,
            guarded_stmts,
            val_defs,
            tensor_extents,
        }
    }

    fn node_is_guarded(&self, node: &ScheduledNode) -> bool {
        let first_sid = match &node.kind {
            ScheduledNodeKind::ControlOrScalar { block } => block.stmts.first().map(|(s, _)| *s),
            _ => node.statement_ids().first().copied(),
        };
        first_sid.is_some_and(|sid| self.guarded_stmts.contains(&sid))
    }

    fn expr_to_bound_axis(
        &self,
        expr: &PureExpr,
        bound_parallel_axes: &HashSet<AxisId>,
        visited: &mut HashSet<ValId>,
    ) -> Option<AxisId> {
        use seismic_loop_ir::Stmt;
        match expr {
            PureExpr::Axis(ax) if bound_parallel_axes.contains(ax) => Some(*ax),
            PureExpr::Cast { arg, .. } | PureExpr::Bitcast { arg, .. } => {
                self.expr_to_bound_axis(arg, bound_parallel_axes, visited)
            }
            PureExpr::Val(v) => {
                if !visited.insert(*v) {
                    return None;
                }
                let res = match self.val_defs.get(v).map(|(_, s)| *s) {
                    Some(Stmt::Let { expr: inner, .. }) => {
                        self.expr_to_bound_axis(inner, bound_parallel_axes, visited)
                    }
                    _ => None,
                };
                visited.remove(v);
                res
            }
            _ => None,
        }
    }

    /// Prove whether an optional-index sentinel guard (`val != -1` / `val != u32::MAX`)
    /// statically resolves to always-then (`Some(true)`) or always-else (`Some(false)`)
    /// from observed `present_indices`. Delegates sentinel recognition to the
    /// single-owner `seismic_loop_ir::compute::access::match_sentinel_guard_loop_ir`.
    fn resolve_optional_index_cond(
        &self,
        cond: &PureExpr,
        bound_parallel_axes: &HashSet<AxisId>,
        outer_extent: Option<u64>,
        present_indices: &std::collections::BTreeMap<TensorId, u64>,
        facts: &crate::planning::ValEquiv,
    ) -> Option<bool> {
        if present_indices.is_empty() {
            return None;
        }
        let guard =
            seismic_loop_ir::compute::access::match_sentinel_guard_loop_ir(cond, &self.val_defs)?;
        let [idx] = guard.indices.as_slice() else {
            return None;
        };
        self.expr_to_bound_axis(idx, bound_parallel_axes, &mut HashSet::new())?;
        let present = present_indices.get(&guard.tensor).copied()?;
        let is_present = if present == 0 {
            false
        } else {
            let tensor_rows = self.tensor_extents.get(&guard.tensor).and_then(|exts| {
                (exts.len() == 1)
                    .then(|| facts.eval_sym_u64(&exts[0]))
                    .flatten()
            });
            let rows = match (tensor_rows, outer_extent) {
                (Some(t_rows), _) => t_rows,
                (None, Some(o_rows)) => o_rows,
                (None, None) => return None,
            };
            if present == rows {
                true
            } else {
                return None;
            }
        };
        Some(if is_present {
            guard.then_is_present
        } else {
            !guard.then_is_present
        })
    }
}

fn filter_top_level_stmts<'a>(stmts: &[&'a seismic_loop_ir::Stmt]) -> Vec<&'a seismic_loop_ir::Stmt> {
    use seismic_loop_ir::Stmt;
    fn collect_descendants(stmt: &Stmt, out: &mut HashSet<*const Stmt>) {
        match stmt {
            Stmt::For { body, .. } => {
                for (_, s) in &body.stmts {
                    out.insert(s as *const Stmt);
                    collect_descendants(s, out);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                for (_, s) in then_block.stmts.iter().chain(&else_block.stmts) {
                    out.insert(s as *const Stmt);
                    collect_descendants(s, out);
                }
            }
            Stmt::While { cond_block, body, .. } => {
                for (_, s) in cond_block.stmts.iter().chain(&body.stmts) {
                    out.insert(s as *const Stmt);
                    collect_descendants(s, out);
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Repack { .. }
            | Stmt::Atomic { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    let mut descendants = HashSet::new();
    for &s in stmts {
        collect_descendants(s, &mut descendants);
    }
    stmts
        .iter()
        .copied()
        .filter(|&s| !descendants.contains(&(s as *const Stmt)))
        .collect()
}

pub fn stmt_is_pure_memory_free_static(stmt: &seismic_loop_ir::Stmt) -> bool {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureExpr, Stmt};
    match stmt {
        Stmt::Let { .. } | Stmt::DivRem { .. } => true,
        Stmt::If {
            cond: PureExpr::Const(ReferenceScalar::Bool(c)),
            then_block,
            else_block,
            ..
        } => {
            let taken = if *c { then_block } else { else_block };
            taken.stmts.iter().all(|(_, s)| stmt_is_pure_memory_free_static(s))
        }
        Stmt::If { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::For { .. }
        | Stmt::While { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    }
}

fn block_has_atomic_or_repack_static(block: &seismic_loop_ir::Block) -> bool {
    use seismic_loop_ir::Stmt;
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
        Stmt::For { body, .. } => block_has_atomic_or_repack_static(body),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            block_has_atomic_or_repack_static(then_block)
                || block_has_atomic_or_repack_static(else_block)
        }
        Stmt::While { cond_block, body, .. } => {
            block_has_atomic_or_repack_static(cond_block)
                || block_has_atomic_or_repack_static(body)
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    })
}

fn block_has_store_static(block: &seismic_loop_ir::Block) -> bool {
    use seismic_loop_ir::Stmt;
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::Store { .. } => true,
        Stmt::For { body, .. } | Stmt::While { body, .. } => block_has_store_static(body),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_store_static(then_block) || block_has_store_static(else_block),
        _ => false,
    })
}

/// Exact mirror of `codegen::lower::cta_coop::block_stores_disjoint_along_axis_with_end`
/// (fast path: every Store to T indexes T at the same position with `Axis(axis)` and
/// every Load from T at that position also uses `Axis(axis)`).
fn block_stores_disjoint_along_axis_static(
    block: &seismic_loop_ir::Block,
    axis: AxisId,
) -> bool {
    use seismic_loop_ir::{PureExpr, Stmt};
    let mut written_axis_pos: HashMap<TensorId, usize> = HashMap::new();
    fn check_stores(
        block: &seismic_loop_ir::Block,
        axis: AxisId,
        written: &mut HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Store {
                    tensor, indices, ..
                } => {
                    let Some(pos) = indices
                        .iter()
                        .position(|ix| matches!(ix, PureExpr::Axis(a) if *a == axis))
                    else {
                        return false;
                    };
                    if let Some(&prev_pos) = written.get(tensor) {
                        if prev_pos != pos {
                            return false;
                        }
                    } else {
                        written.insert(*tensor, pos);
                    }
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if !check_stores(body, axis, written) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_stores(then_block, axis, written)
                        || !check_stores(else_block, axis, written)
                    {
                        return false;
                    }
                }
                Stmt::Repack { .. } | Stmt::Atomic { .. } => return false,
                _ => {}
            }
        }
        true
    }
    fn check_no_cross_reads(
        block: &seismic_loop_ir::Block,
        axis: AxisId,
        written: &HashMap<TensorId, usize>,
    ) -> bool {
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Load {
                    tensor, indices, ..
                } => {
                    if let Some(&pos) = written.get(tensor) {
                        if !matches!(indices.get(pos), Some(PureExpr::Axis(a)) if *a == axis) {
                            return false;
                        }
                    }
                }
                Stmt::For { body, .. } | Stmt::While { body, .. } => {
                    if !check_no_cross_reads(body, axis, written) {
                        return false;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    if !check_no_cross_reads(then_block, axis, written)
                        || !check_no_cross_reads(else_block, axis, written)
                    {
                        return false;
                    }
                }
                Stmt::Repack { .. } | Stmt::Atomic { .. } => return false,
                _ => {}
            }
        }
        true
    }
    check_stores(block, axis, &mut written_axis_pos)
        && !written_axis_pos.is_empty()
        && check_no_cross_reads(block, axis, &written_axis_pos)
}

/// Exact mirror of `codegen::lower::cta_coop::is_cta_coop_parallel_for`
/// (before filtering out nested-coop loops).
fn stmt_is_cta_coop_candidate_static(stmt: &seismic_loop_ir::Stmt) -> bool {
    use seismic_loop_ir::Stmt;
    let Stmt::For {
        axis,
        end,
        parallel,
        carries,
        body,
        ..
    } = stmt
    else {
        return false;
    };
    carries.is_empty()
        && !matches!(end, SymExpr::Const(1))
        && !block_has_atomic_or_repack_static(body)
        && if block_has_store_static(body) {
            *parallel || block_stores_disjoint_along_axis_static(body, *axis)
        } else {
            *parallel
        }
}

fn stmt_is_cta_coop_par_for_static(stmt: &seismic_loop_ir::Stmt) -> bool {
    use seismic_loop_ir::Stmt;
    let Stmt::For { body, .. } = stmt else {
        return false;
    };
    stmt_is_cta_coop_candidate_static(stmt) && !block_has_nested_coop_for_static(body)
}

fn block_has_nested_coop_for_static(block: &seismic_loop_ir::Block) -> bool {
    use seismic_loop_ir::Stmt;
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::For {
            end,
            parallel,
            carries,
            body,
            ..
        } => {
            (*parallel && carries.is_empty() && !matches!(end, SymExpr::Const(1)))
                || block_has_nested_coop_for_static(body)
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            block_has_nested_coop_for_static(then_block)
                || block_has_nested_coop_for_static(else_block)
        }
        Stmt::While { cond_block, body, .. } => {
            block_has_nested_coop_for_static(cond_block) || block_has_nested_coop_for_static(body)
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    })
}

fn block_may_emit_cta_coop_barrier(block: &seismic_loop_ir::Block, block_threads: u32, subgroup_size: u32) -> bool {
    use seismic_loop_ir::Stmt;
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::For {
            end,
            parallel,
            carries,
            body,
            ..
        } => {
            if !carries.is_empty() && !matches!(end, SymExpr::Const(1)) && block_threads > subgroup_size {
                return true;
            }
            (*parallel && carries.is_empty() && !matches!(end, SymExpr::Const(1)))
                || block_may_emit_cta_coop_barrier(body, block_threads, subgroup_size)
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            block_may_emit_cta_coop_barrier(then_block, block_threads, subgroup_size)
                || block_may_emit_cta_coop_barrier(else_block, block_threads, subgroup_size)
        }
        Stmt::While { cond_block, body, .. } => {
            block_may_emit_cta_coop_barrier(cond_block, block_threads, subgroup_size)
                || block_may_emit_cta_coop_barrier(body, block_threads, subgroup_size)
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Repack { .. }
        | Stmt::Atomic { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    })
}

pub fn merge_deferred_schedules(
    target: &mut HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>>,
    incoming: HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>>,
) {
    for (sid, sched) in incoming {
        match target.get_mut(&sid) {
            None => {
                target.insert(sid, sched);
            }
            Some(existing) => {
                if existing.as_ref() != sched.as_ref() {
                    *existing = None;
                }
            }
        }
    }
}

fn block_has_nested_cta_coop_or_carry_static(block: &seismic_loop_ir::Block) -> bool {
    use seismic_loop_ir::Stmt;
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::For {
            end,
            carries,
            body,
            ..
        } => {
            stmt_is_cta_coop_par_for_static(s)
                || (!carries.is_empty() && !matches!(end, SymExpr::Const(1)))
                || block_has_nested_cta_coop_or_carry_static(body)
        }
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            block_has_nested_cta_coop_or_carry_static(then_block)
                || block_has_nested_cta_coop_or_carry_static(else_block)
        }
        _ => false,
    })
}

fn block_has_while_static(block: &seismic_loop_ir::Block) -> bool {
    use seismic_loop_ir::Stmt;
    block.stmts.iter().any(|(_, s)| match s {
        Stmt::While { .. } => true,
        Stmt::For { body, .. } => block_has_while_static(body),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => block_has_while_static(then_block) || block_has_while_static(else_block),
        _ => false,
    })
}

fn merge_sg_demand(
    a: crate::planner::EventDemand,
    b: crate::planner::EventDemand,
) -> crate::planner::EventDemand {
    use crate::planner::EventDemand;
    match (a, b) {
        (EventDemand::Inapplicable | EventDemand::Exact(0), x) => x,
        (x, EventDemand::Inapplicable | EventDemand::Exact(0)) => x,
        (x, y) => x.combine(y),
    }
}

fn combine_barriers(a: RealizedCtaBarriers, b: RealizedCtaBarriers) -> RealizedCtaBarriers {
    RealizedCtaBarriers {
        workgroup: a.workgroup.combine(b.workgroup),
        subgroup: merge_sg_demand(a.subgroup, b.subgroup),
    }
}

fn repeat_barriers(b: RealizedCtaBarriers, trips: u64) -> RealizedCtaBarriers {
    use crate::planner::EventDemand;
    RealizedCtaBarriers {
        workgroup: b.workgroup.repeated(trips),
        subgroup: match b.subgroup {
            EventDemand::Inapplicable => EventDemand::Inapplicable,
            d => d.repeated(trips),
        },
    }
}

fn branch_barriers(a: RealizedCtaBarriers, b: RealizedCtaBarriers) -> RealizedCtaBarriers {
    use crate::planner::EventDemand;
    let merge_arm = |x: EventDemand, y: EventDemand| -> EventDemand {
        if x == y {
            x
        } else {
            let cx = if x == EventDemand::Inapplicable {
                Some(0)
            } else {
                x.count()
            };
            let cy = if y == EventDemand::Inapplicable {
                Some(0)
            } else {
                y.count()
            };
            match (cx, cy) {
                (Some(0), Some(0)) => EventDemand::Exact(0),
                (Some(u), Some(v)) => EventDemand::Conditional(u.max(v)),
                _ => EventDemand::Unresolved,
            }
        }
    };
    RealizedCtaBarriers {
        workgroup: merge_arm(a.workgroup, b.workgroup),
        subgroup: if a.subgroup == EventDemand::Inapplicable
            && b.subgroup == EventDemand::Inapplicable
        {
            EventDemand::Inapplicable
        } else {
            merge_arm(a.subgroup, b.subgroup)
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn estimate_cta_coop_stmt_list_barriers(
    stmts: &[&seismic_loop_ir::Stmt],
    index: &CtaBarrierProgramIndex<'_>,
    bound_parallel_axes: &HashSet<AxisId>,
    block_threads: u32,
    subgroup_size: u32,
    warp_coop: bool,
    defer_final: bool,
    initial_last_was_barrier: bool,
    outer_extent: Option<u64>,
    present_indices: &std::collections::BTreeMap<TensorId, u64>,
    ragged_trip_bound: Option<u64>,
    facts: &crate::planning::ValEquiv,
) -> (RealizedCtaBarriers, bool) {
    use crate::planner::EventDemand;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureExpr, Stmt};

    let lookup_storage = |tid: TensorId| index.storages.get(&tid).copied();
    let mut demand = RealizedCtaBarriers {
        workgroup: EventDemand::Exact(0),
        subgroup: EventDemand::Inapplicable,
    };
    let charge = |dst: &mut RealizedCtaBarriers, ev: EventDemand, is_sg: bool| {
        if is_sg {
            dst.subgroup = merge_sg_demand(dst.subgroup, ev);
        } else {
            dst.workgroup = dst.workgroup.combine(ev);
        }
    };
    let mut last_was_barrier = initial_last_was_barrier;
    let mut deferred_reads: HashSet<seismic_loop_ir::StorageId> = HashSet::new();
    let mut deferred_writes: HashSet<seismic_loop_ir::StorageId> = HashSet::new();
    let mut deferred_schedules: HashMap<seismic_loop_ir::StorageId, Option<LanePrivateSchedule>> =
        HashMap::new();
    let mut has_deferred = false;

    for (idx, &stmt) in stmts.iter().enumerate() {
        if stmt_is_pure_memory_free_static(stmt) {
            continue;
        }

        let is_last_mem = stmts[idx + 1..]
            .iter()
            .all(|s| stmt_is_pure_memory_free_static(s));

        // Exact mirror of `lower/expr.rs:2521-2571` (`is_warp_coop_parallel_for`):
        // check warp-coop outer parallel loops BEFORE flat `stmt_is_cta_coop_par_for_static`
        // (which excludes nested parallel loops!).
        if !warp_coop
            && subgroup_size > 0
            && block_threads > subgroup_size
            && block_threads % subgroup_size == 0
            && stmt_is_cta_coop_candidate_static(stmt)
            && !matches!(stmt, Stmt::For { axis, .. } if bound_parallel_axes.contains(axis))
        {
            if let Stmt::For {
                start,
                end,
                step,
                body,
                ..
            } = stmt
            {
                if !block_has_while_static(body)
                    && block_has_nested_cta_coop_or_carry_static(body)
                {
                    if has_deferred {
                        charge(&mut demand, EventDemand::Exact(1), false);
                        deferred_reads.clear();
                        deferred_writes.clear();
                        deferred_schedules.clear();
                        has_deferred = false;
                        last_was_barrier = true;
                    }
                    if !last_was_barrier {
                        charge(&mut demand, EventDemand::Exact(1), false);
                    }
                    let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                    let (inner, _) = estimate_cta_coop_stmt_list_barriers(
                        &sub,
                        index,
                        bound_parallel_axes,
                        block_threads,
                        subgroup_size,
                        true,
                        false,
                        false,
                        outer_extent,
                        present_indices,
                        None,
                        facts,
                    );
                    let num_warps = u64::from(block_threads / subgroup_size);
                    let static_trips = match (
                        facts.eval_sym_u64(start),
                        facts.eval_sym_u64(end),
                        facts.eval_sym_u64(step),
                    ) {
                        (Some(s), Some(e), Some(st)) if st > 0 => {
                            Some(if e <= s { 0 } else { (e - s).div_ceil(st) })
                        }
                        _ => None,
                    };
                    match static_trips {
                        Some(trips) => {
                            let per_warp = trips.div_ceil(num_warps);
                            if per_warp > 0 {
                                demand = combine_barriers(demand, repeat_barriers(inner, per_warp));
                            }
                        }
                        None => {
                            let cond_sg = match inner.subgroup.count() {
                                Some(0) | None if inner.subgroup == EventDemand::Inapplicable => {
                                    EventDemand::Inapplicable
                                }
                                Some(c) if c > 0 => EventDemand::Conditional(c),
                                _ => EventDemand::Unresolved,
                            };
                            demand.subgroup = merge_sg_demand(demand.subgroup, cond_sg);
                        }
                    }
                    if !(defer_final && is_last_mem) {
                        charge(&mut demand, EventDemand::Exact(1), false);
                        last_was_barrier = true;
                    } else {
                        last_was_barrier = false;
                    }
                    continue;
                }
            }
        }

        if stmt_is_cta_coop_par_for_static(stmt)
            && !matches!(stmt, Stmt::For { axis, .. } if bound_parallel_axes.contains(axis))
        {
            let Stmt::For {
                axis,
                start,
                end,
                step,
                body,
                ..
            } = stmt
            else {
                unreachable!()
            };
            let profile = cta_coop_loop_storage_profile(*axis, start, end, step, body, &lookup_storage);
            if has_deferred {
                let barrier_free = profile.as_ref().is_some_and(|(r, w, s)| {
                    cta_coop_accesses_barrier_free(
                        &deferred_reads,
                        &deferred_writes,
                        &deferred_schedules,
                        r,
                        w,
                        s,
                    )
                });
                if barrier_free {
                    last_was_barrier = true;
                } else {
                    charge(&mut demand, EventDemand::Exact(1), warp_coop);
                    last_was_barrier = true;
                    deferred_reads.clear();
                    deferred_writes.clear();
                    deferred_schedules.clear();
                    has_deferred = false;
                }
            }
            if !last_was_barrier {
                charge(&mut demand, EventDemand::Exact(1), warp_coop);
            }
            // Look ahead past any pure memory-free statements to decide whether
            // the trailing barrier can be deferred.
            let next_mem = stmts[idx + 1..]
                .iter()
                .copied()
                .find(|s| !stmt_is_pure_memory_free_static(s));
            let can_defer = match (&profile, next_mem) {
                (Some((cur_r, cur_w, cur_s)), Some(next_s))
                    if stmt_is_cta_coop_par_for_static(next_s)
                        && !matches!(next_s, Stmt::For { axis, .. } if bound_parallel_axes.contains(axis)) =>
                {
                    let Stmt::For {
                        axis: na,
                        start: ns,
                        end: ne,
                        step: nst,
                        body: nb,
                        ..
                    } = next_s
                    else {
                        unreachable!()
                    };
                    cta_coop_loop_storage_profile(*na, ns, ne, nst, nb, &lookup_storage).is_some_and(
                        |(nr, nw, ns_map)| {
                            cta_coop_accesses_barrier_free(cur_r, cur_w, cur_s, &nr, &nw, &ns_map)
                                && (!has_deferred
                                    || cta_coop_accesses_barrier_free(
                                        &deferred_reads,
                                        &deferred_writes,
                                        &deferred_schedules,
                                        &nr,
                                        &nw,
                                        &ns_map,
                                    ))
                        },
                    )
                }
                (_, None) => defer_final,
                _ => false,
            };
            if can_defer {
                if let Some((cur_r, cur_w, cur_s)) = profile {
                    deferred_reads.extend(cur_r);
                    deferred_writes.extend(cur_w);
                    merge_deferred_schedules(&mut deferred_schedules, cur_s);
                }
                has_deferred = true;
                last_was_barrier = false;
            } else {
                charge(&mut demand, EventDemand::Exact(1), warp_coop);
                deferred_reads.clear();
                deferred_writes.clear();
                deferred_schedules.clear();
                has_deferred = false;
                last_was_barrier = true;
            }
            continue;
        }

        if has_deferred {
            charge(&mut demand, EventDemand::Exact(1), warp_coop);
            deferred_reads.clear();
            deferred_writes.clear();
            deferred_schedules.clear();
            has_deferred = false;
            last_was_barrier = true;
        }

        match stmt {
            Stmt::If {
                cond: PureExpr::Const(ReferenceScalar::Bool(c)),
                then_block,
                else_block,
                ..
            } => {
                let taken = if *c { then_block } else { else_block };
                let sub: Vec<&Stmt> = taken.stmts.iter().map(|(_, s)| s).collect();
                let (d, ended_bar) = estimate_cta_coop_stmt_list_barriers(
                    &sub,
                    index,
                    bound_parallel_axes,
                    block_threads,
                    subgroup_size,
                    warp_coop,
                    defer_final && is_last_mem,
                    last_was_barrier,
                    outer_extent,
                    present_indices,
                    ragged_trip_bound,
                    facts,
                );
                demand = combine_barriers(demand, d);
                last_was_barrier = ended_bar;
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
                ..
            } => {
                let arm_defer = defer_final && is_last_mem && joins.is_empty();
                if let Some(taken_then) = index.resolve_optional_index_cond(
                    cond,
                    bound_parallel_axes,
                    outer_extent,
                    present_indices,
                    facts,
                ) {
                    let taken = if taken_then { then_block } else { else_block };
                    let sub: Vec<&Stmt> = taken.stmts.iter().map(|(_, s)| s).collect();
                    let (d_taken, taken_ended_bar) = estimate_cta_coop_stmt_list_barriers(
                        &sub,
                        index,
                        bound_parallel_axes,
                        block_threads,
                        subgroup_size,
                        warp_coop,
                        arm_defer,
                        last_was_barrier,
                        outer_extent,
                        present_indices,
                        ragged_trip_bound,
                        facts,
                    );
                    demand = combine_barriers(demand, d_taken);
                    last_was_barrier = taken_ended_bar;
                } else {
                    let then_list: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                    let else_list: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                    let (d_then, then_ended_bar) = estimate_cta_coop_stmt_list_barriers(
                        &then_list,
                        index,
                        bound_parallel_axes,
                        block_threads,
                        subgroup_size,
                        warp_coop,
                        arm_defer,
                        last_was_barrier,
                        outer_extent,
                        present_indices,
                        ragged_trip_bound,
                        facts,
                    );
                    let (d_else, else_ended_bar) = estimate_cta_coop_stmt_list_barriers(
                        &else_list,
                        index,
                        bound_parallel_axes,
                        block_threads,
                        subgroup_size,
                        warp_coop,
                        arm_defer,
                        last_was_barrier,
                        outer_extent,
                        present_indices,
                        ragged_trip_bound,
                        facts,
                    );
                    demand = combine_barriers(demand, branch_barriers(d_then, d_else));
                    last_was_barrier = then_ended_bar && else_ended_bar;
                }
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                if carries.is_empty() && bound_parallel_axes.contains(axis) {
                    let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                    let (d, ended_bar) = estimate_cta_coop_stmt_list_barriers(
                        &sub,
                        index,
                        bound_parallel_axes,
                        block_threads,
                        subgroup_size,
                        warp_coop,
                        defer_final && is_last_mem,
                        last_was_barrier,
                        outer_extent,
                        present_indices,
                        ragged_trip_bound,
                        facts,
                    );
                    demand = combine_barriers(demand, d);
                    last_was_barrier = ended_bar;
                } else if !carries.is_empty() && !matches!(end, SymExpr::Const(1)) {
                    // CTA-coop carry reduction (`try_lower_cta_coop_carry_for`):
                    // multi-warp CTA tree reduction synchronizes partial sums
                    // through SMEM with workgroup barriers; single-warp / warp-coop
                    // uses subgroup shuffles only (0 workgroup barriers).
                    if !warp_coop && block_threads > subgroup_size {
                        charge(&mut demand, EventDemand::Exact(2), false);
                        last_was_barrier = true;
                    }
                } else if carries.is_empty() {
                    let static_trips = match (
                        facts.eval_sym_u64(start),
                        facts.eval_sym_u64(end),
                        facts.eval_sym_u64(step),
                    ) {
                        (Some(s), Some(e), Some(st)) if st > 0 => {
                            Some(if e <= s { 0 } else { (e - s).div_ceil(st) })
                        }
                        _ => None,
                    };
                    if let Some(trips) = static_trips {
                        if trips > 0 {
                            let preserve_loop_barrier = block_threads > 1
                                && body.stmts.last().is_some_and(|(_, last_s)| {
                                    stmt_is_cta_coop_par_for_static(last_s)
                                        && !matches!(last_s, Stmt::For { axis, .. } if bound_parallel_axes.contains(axis))
                                });
                            if preserve_loop_barrier && !last_was_barrier {
                                charge(&mut demand, EventDemand::Exact(1), warp_coop);
                            }
                            let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                            let (body_d, ended_bar) = estimate_cta_coop_stmt_list_barriers(
                                &sub,
                                index,
                                bound_parallel_axes,
                                block_threads,
                                subgroup_size,
                                warp_coop,
                                false,
                                preserve_loop_barrier,
                                outer_extent,
                                present_indices,
                                ragged_trip_bound,
                                facts,
                            );
                            demand = combine_barriers(demand, repeat_barriers(body_d, trips));
                            last_was_barrier = ended_bar;
                        }
                    } else if let Some(max_trips) = ragged_trip_bound.filter(|&n| n > 0) {
                        let preserve_loop_barrier = block_threads > 1
                            && body.stmts.last().is_some_and(|(_, last_s)| {
                                stmt_is_cta_coop_par_for_static(last_s)
                                    && !matches!(last_s, Stmt::For { axis, .. } if bound_parallel_axes.contains(axis))
                            });
                        let setup = u64::from(preserve_loop_barrier && !last_was_barrier);
                        let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                        let (body_d, _) = estimate_cta_coop_stmt_list_barriers(
                            &sub,
                            index,
                            bound_parallel_axes,
                            block_threads,
                            subgroup_size,
                            warp_coop,
                            false,
                            preserve_loop_barrier,
                            outer_extent,
                            present_indices,
                            None,
                            facts,
                        );
                        match body_d.workgroup.count() {
                            Some(per_trip) => {
                                let total = per_trip.saturating_mul(max_trips).saturating_add(setup);
                                if total > 0 {
                                    charge(&mut demand, EventDemand::Conditional(total), false);
                                }
                            }
                            None => {
                                return (
                                    RealizedCtaBarriers {
                                        workgroup: EventDemand::Unresolved,
                                        subgroup: EventDemand::Unresolved,
                                    },
                                    false,
                                );
                            }
                        }
                        if body_d.subgroup != EventDemand::Inapplicable {
                            match body_d.subgroup.count() {
                                Some(per_trip) => {
                                    let total = per_trip.saturating_mul(max_trips);
                                    if total > 0 {
                                        charge(&mut demand, EventDemand::Conditional(total), true);
                                    }
                                }
                                None => {
                                    return (
                                        RealizedCtaBarriers {
                                            workgroup: EventDemand::Unresolved,
                                            subgroup: EventDemand::Unresolved,
                                        },
                                        false,
                                    );
                                }
                            }
                        }
                        last_was_barrier = false;
                    } else if block_may_emit_cta_coop_barrier(body, block_threads, subgroup_size) {
                        return (
                            RealizedCtaBarriers {
                                workgroup: EventDemand::Unresolved,
                                subgroup: EventDemand::Unresolved,
                            },
                            false,
                        );
                    }
                } else if block_may_emit_cta_coop_barrier(body, block_threads, subgroup_size) {
                    return (
                        RealizedCtaBarriers {
                            workgroup: EventDemand::Unresolved,
                            subgroup: EventDemand::Unresolved,
                        },
                        false,
                    );
                }
            }
            Stmt::While { cond_block, body, .. } => {
                if block_may_emit_cta_coop_barrier(cond_block, block_threads, subgroup_size) {
                    return (
                        RealizedCtaBarriers {
                            workgroup: EventDemand::Unresolved,
                            subgroup: EventDemand::Unresolved,
                        },
                        false,
                    );
                }
                if block_may_emit_cta_coop_barrier(body, block_threads, subgroup_size) {
                    if let Some(max_trips) = ragged_trip_bound.filter(|&n| n > 0) {
                        let preserve_loop_barrier = block_threads > 1
                            && body.stmts.last().is_some_and(|(_, last_s)| {
                                stmt_is_cta_coop_par_for_static(last_s)
                                    && !matches!(last_s, Stmt::For { axis, .. } if bound_parallel_axes.contains(axis))
                            });
                        let setup = u64::from(preserve_loop_barrier && !last_was_barrier);
                        let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                        let (body_d, _) = estimate_cta_coop_stmt_list_barriers(
                            &sub,
                            index,
                            bound_parallel_axes,
                            block_threads,
                            subgroup_size,
                            warp_coop,
                            false,
                            preserve_loop_barrier,
                            outer_extent,
                            present_indices,
                            None,
                            facts,
                        );
                        match body_d.workgroup.count() {
                            Some(per_trip) => {
                                let total = per_trip.saturating_mul(max_trips).saturating_add(setup);
                                if total > 0 {
                                    charge(&mut demand, EventDemand::Conditional(total), false);
                                }
                            }
                            None => {
                                return (
                                    RealizedCtaBarriers {
                                        workgroup: EventDemand::Unresolved,
                                        subgroup: EventDemand::Unresolved,
                                    },
                                    false,
                                );
                            }
                        }
                        if body_d.subgroup != EventDemand::Inapplicable {
                            match body_d.subgroup.count() {
                                Some(per_trip) => {
                                    let total = per_trip.saturating_mul(max_trips);
                                    if total > 0 {
                                        charge(&mut demand, EventDemand::Conditional(total), true);
                                    }
                                }
                                None => {
                                    return (
                                        RealizedCtaBarriers {
                                            workgroup: EventDemand::Unresolved,
                                            subgroup: EventDemand::Unresolved,
                                        },
                                        false,
                                    );
                                }
                            }
                        }
                        last_was_barrier = false;
                    } else {
                        return (
                            RealizedCtaBarriers {
                                workgroup: EventDemand::Unresolved,
                                subgroup: EventDemand::Unresolved,
                            },
                            false,
                        );
                    }
                }
            }
            Stmt::Store { tensor, .. } => {
                // Exact mirror of `lower/expr.rs:1973-1996` (`cta_coop_guard` on
                // a scalar `Stmt::Store` whose backing storage is also read in
                // the same launch): emits leading (if `!last_was_barrier`) +
                // trailing `coop_barrier` around the leader-guarded store.
                if block_threads > 1
                    && index
                        .storages
                        .get(tensor)
                        .is_some_and(|s| index.read_storages.contains(s))
                {
                    if !last_was_barrier {
                        charge(&mut demand, EventDemand::Exact(1), warp_coop);
                    }
                    charge(&mut demand, EventDemand::Exact(1), warp_coop);
                    last_was_barrier = true;
                }
            }
            Stmt::Load { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. }
            | Stmt::Let { .. }
            | Stmt::DivRem { .. } => {}
        }
    }

    if has_deferred && !defer_final {
        charge(&mut demand, EventDemand::Exact(1), warp_coop);
        last_was_barrier = true;
    }
    (demand, last_was_barrier)
}

/// Estimate the per-head (`g`) subgroup barrier demand emitted by lowering
/// `prologue_g_for_stmt`'s body (`pro_g_body`) under a single-subgroup CTA
/// (`block_threads <= subgroup_size`), matching `attention_decode.rs:1597-1598`
/// (`warp_coop = true`, `defer_final = false`, `initial_last_was_barrier = true`).
///
/// Returns `None` if `prologue_g_for_stmt` is not found as a `Stmt::For` in `program`.
pub(crate) fn estimate_register_split_prologue_barriers(
    program: &seismic_loop_ir::LoopProgram,
    prologue_g_for_stmt: StmtId,
    block_threads: u32,
    subgroup_size: u32,
    present_indices: &std::collections::BTreeMap<TensorId, u64>,
    facts: &crate::planning::ValEquiv,
) -> Option<crate::planner::EventDemand> {
    let index = CtaBarrierProgramIndex::build(program);
    let seismic_loop_ir::Stmt::For { body, .. } = index.stmts.get(&prologue_g_for_stmt).copied()?
    else {
        return None;
    };
    let stmts: Vec<&seismic_loop_ir::Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
    let bound_parallel_axes = HashSet::new();
    let (barriers, _) = estimate_cta_coop_stmt_list_barriers(
        &stmts,
        &index,
        &bound_parallel_axes,
        block_threads,
        subgroup_size,
        true,
        false,
        true,
        None,
        present_indices,
        None,
        facts,
    );
    Some(barriers.subgroup)
}

/// Mirror of `cta_coop::scan_cta_coop_capability`: `Atomic` and `Repack` forbid
/// CTA-coop lowering, falling back to `needs_lane0_guard` with zero intra-node barriers.
fn stmt_has_cta_coop_forbidden(stmt: &seismic_loop_ir::Stmt) -> bool {
    use seismic_loop_ir::Stmt;
    match stmt {
        Stmt::Atomic { .. } | Stmt::Repack { .. } => true,
        Stmt::For { body, .. } => body
            .stmts
            .iter()
            .any(|(_, s)| stmt_has_cta_coop_forbidden(s)),
        Stmt::If {
            then_block,
            else_block,
            ..
        } => {
            then_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_has_cta_coop_forbidden(s))
                || else_block
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_has_cta_coop_forbidden(s))
        }
        Stmt::While {
            cond_block, body, ..
        } => {
            cond_block
                .stmts
                .iter()
                .any(|(_, s)| stmt_has_cta_coop_forbidden(s))
                || body
                    .stmts
                    .iter()
                    .any(|(_, s)| stmt_has_cta_coop_forbidden(s))
        }
        Stmt::Let { .. }
        | Stmt::DivRem { .. }
        | Stmt::Load { .. }
        | Stmt::Store { .. }
        | Stmt::Check { .. }
        | Stmt::Return { .. } => false,
    }
}

/// Estimate subgroup barriers emitted inside delegated inner `AxisBinding::WarpTiled`
/// loops (`items_per_warp == 1`, `subgroup_size >= 8`) under `promoted_2d_delegated`
/// (`codegen/src/lower/mod.rs:1605-1623, 6538-6541` and `expr.rs:2366-2417`).
#[allow(clippy::too_many_arguments)]
fn estimate_delegated_warp_tiled_barriers(
    stmts: &[&seismic_loop_ir::Stmt],
    index: &CtaBarrierProgramIndex<'_>,
    bound_parallel_axes: &HashSet<AxisId>,
    delegated_warp_tiled_axes: &HashMap<AxisId, u32>,
    block_threads: u32,
    outer_extent: Option<u64>,
    present_indices: &std::collections::BTreeMap<TensorId, u64>,
    ragged_trip_bound: Option<u64>,
    facts: &crate::planning::ValEquiv,
) -> crate::planner::EventDemand {
    use crate::planner::EventDemand;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureExpr, Stmt};

    let mut sg_demand = EventDemand::Inapplicable;
    for &stmt in stmts {
        match stmt {
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                if carries.is_empty() {
                    if let Some(&sg) = delegated_warp_tiled_axes.get(axis) {
                        let empty_domain =
                            match (facts.eval_sym_u64(start), facts.eval_sym_u64(end)) {
                                (Some(s), Some(e)) => e <= s,
                                _ => false,
                            };
                        if empty_domain {
                            continue;
                        }
                        let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                        let body_sg = estimate_cta_coop_stmt_list_barriers(
                            &sub,
                            index,
                            bound_parallel_axes,
                            block_threads,
                            sg,
                            true,
                            false,
                            true,
                            outer_extent,
                            present_indices,
                            ragged_trip_bound,
                            facts,
                        )
                        .0
                        .subgroup;
                        if matches!(body_sg, EventDemand::Inapplicable | EventDemand::Exact(0)) {
                            continue;
                        }
                        let warps_per_cta = u64::from((block_threads / sg).max(1));
                        let always_in_bounds = facts.eval_sym_u64(start) == Some(0)
                            && facts
                                .eval_sym_u64(end)
                                .is_some_and(|e| e > 0 && e % warps_per_cta == 0);
                        let loop_sg = if always_in_bounds {
                            body_sg
                        } else {
                            branch_barriers(
                                RealizedCtaBarriers {
                                    workgroup: EventDemand::Exact(0),
                                    subgroup: body_sg,
                                },
                                RealizedCtaBarriers {
                                    workgroup: EventDemand::Exact(0),
                                    subgroup: EventDemand::Exact(0),
                                },
                            )
                            .subgroup
                        };
                        sg_demand = merge_sg_demand(sg_demand, loop_sg);
                        continue;
                    }
                    if bound_parallel_axes.contains(axis) {
                        let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                        let inner_sg = estimate_delegated_warp_tiled_barriers(
                            &sub,
                            index,
                            bound_parallel_axes,
                            delegated_warp_tiled_axes,
                            block_threads,
                            outer_extent,
                            present_indices,
                            ragged_trip_bound,
                            facts,
                        );
                        sg_demand = merge_sg_demand(sg_demand, inner_sg);
                        continue;
                    }
                }
                let sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                let inner_sg = estimate_delegated_warp_tiled_barriers(
                    &sub,
                    index,
                    bound_parallel_axes,
                    delegated_warp_tiled_axes,
                    block_threads,
                    outer_extent,
                    present_indices,
                    ragged_trip_bound,
                    facts,
                );
                if !matches!(inner_sg, EventDemand::Inapplicable | EventDemand::Exact(0)) {
                    let static_trips = match (
                        facts.eval_sym_u64(start),
                        facts.eval_sym_u64(end),
                        facts.eval_sym_u64(step),
                    ) {
                        (Some(s), Some(e), Some(st)) if st > 0 => {
                            Some(if e <= s { 0 } else { (e - s).div_ceil(st) })
                        }
                        _ => None,
                    };
                    let scaled = match static_trips {
                        Some(trips) => inner_sg.repeated(trips),
                        None => match (ragged_trip_bound.filter(|&n| n > 0), inner_sg.count()) {
                            (Some(max_trips), Some(per_trip)) => {
                                EventDemand::Conditional(per_trip.saturating_mul(max_trips))
                            }
                            (None, Some(per_trip)) => EventDemand::Conditional(per_trip),
                            (_, None) => EventDemand::Unresolved,
                        },
                    };
                    sg_demand = merge_sg_demand(sg_demand, scaled);
                }
            }
            Stmt::If {
                cond: PureExpr::Const(ReferenceScalar::Bool(c)),
                then_block,
                else_block,
                ..
            } => {
                let taken = if *c { then_block } else { else_block };
                let sub: Vec<&Stmt> = taken.stmts.iter().map(|(_, s)| s).collect();
                let inner_sg = estimate_delegated_warp_tiled_barriers(
                    &sub,
                    index,
                    bound_parallel_axes,
                    delegated_warp_tiled_axes,
                    block_threads,
                    outer_extent,
                    present_indices,
                    ragged_trip_bound,
                    facts,
                );
                sg_demand = merge_sg_demand(sg_demand, inner_sg);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                ..
            } => {
                if let Some(taken_then) = index.resolve_optional_index_cond(
                    cond,
                    bound_parallel_axes,
                    outer_extent,
                    present_indices,
                    facts,
                ) {
                    let taken = if taken_then { then_block } else { else_block };
                    let sub: Vec<&Stmt> = taken.stmts.iter().map(|(_, s)| s).collect();
                    let inner_sg = estimate_delegated_warp_tiled_barriers(
                        &sub,
                        index,
                        bound_parallel_axes,
                        delegated_warp_tiled_axes,
                        block_threads,
                        outer_extent,
                        present_indices,
                        ragged_trip_bound,
                        facts,
                    );
                    sg_demand = merge_sg_demand(sg_demand, inner_sg);
                } else {
                    let then_sub: Vec<&Stmt> = then_block.stmts.iter().map(|(_, s)| s).collect();
                    let else_sub: Vec<&Stmt> = else_block.stmts.iter().map(|(_, s)| s).collect();
                    let then_sg = estimate_delegated_warp_tiled_barriers(
                        &then_sub,
                        index,
                        bound_parallel_axes,
                        delegated_warp_tiled_axes,
                        block_threads,
                        outer_extent,
                        present_indices,
                        ragged_trip_bound,
                        facts,
                    );
                    let else_sg = estimate_delegated_warp_tiled_barriers(
                        &else_sub,
                        index,
                        bound_parallel_axes,
                        delegated_warp_tiled_axes,
                        block_threads,
                        outer_extent,
                        present_indices,
                        ragged_trip_bound,
                        facts,
                    );
                    let merged = branch_barriers(
                        RealizedCtaBarriers {
                            workgroup: EventDemand::Exact(0),
                            subgroup: then_sg,
                        },
                        RealizedCtaBarriers {
                            workgroup: EventDemand::Exact(0),
                            subgroup: else_sg,
                        },
                    )
                    .subgroup;
                    sg_demand = merge_sg_demand(sg_demand, merged);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                let cond_sub: Vec<&Stmt> = cond_block.stmts.iter().map(|(_, s)| s).collect();
                let body_sub: Vec<&Stmt> = body.stmts.iter().map(|(_, s)| s).collect();
                let cond_sg = estimate_delegated_warp_tiled_barriers(
                    &cond_sub,
                    index,
                    bound_parallel_axes,
                    delegated_warp_tiled_axes,
                    block_threads,
                    outer_extent,
                    present_indices,
                    ragged_trip_bound,
                    facts,
                );
                let body_sg = estimate_delegated_warp_tiled_barriers(
                    &body_sub,
                    index,
                    bound_parallel_axes,
                    delegated_warp_tiled_axes,
                    block_threads,
                    outer_extent,
                    present_indices,
                    ragged_trip_bound,
                    facts,
                );
                let combined = merge_sg_demand(cond_sg, body_sg);
                if !matches!(combined, EventDemand::Inapplicable | EventDemand::Exact(0)) {
                    let scaled = match (ragged_trip_bound.filter(|&n| n > 0), combined.count()) {
                        (Some(max_trips), Some(per_trip)) => {
                            EventDemand::Conditional(per_trip.saturating_mul(max_trips))
                        }
                        _ => EventDemand::Unresolved,
                    };
                    sg_demand = merge_sg_demand(sg_demand, scaled);
                }
            }
            Stmt::Let { .. }
            | Stmt::DivRem { .. }
            | Stmt::Load { .. }
            | Stmt::Store { .. }
            | Stmt::Atomic { .. }
            | Stmt::Repack { .. }
            | Stmt::Check { .. }
            | Stmt::Return { .. } => {}
        }
    }
    sg_demand
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_loop_ir::{ControlScopeId, RegionValue, ValId, WorkDomainRecord};
    use seismic_operand::{
        recipe::{
            MatrixAtomScope, MatrixLayoutTransparency, MatrixScaleFormat, MatrixScaleSupport,
            StorageCapabilities, SubgroupContract, SubgroupOps,
        },
        DecodePlacement, DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode,
        MatrixAtomSpec, MatrixElem, OnChipHierarchySpec, OperandFormat, OperandView,
        PhysicalIdentity,
    };

    #[test]
    fn reduction_order_preserves_ownership_and_exact_entry_floors() {
        use RootExecutionMode::*;
        for (tree, serial) in [
            (SequentialSingleRoot, SequentialSingleRootExact),
            (ParallelGrid, ParallelGridExact),
            (CooperativeTiled, CooperativeTiledExact),
        ] {
            for mode in [tree, serial] {
                for (order, expected) in [
                    (ReductionOrder::ExactSerial, serial),
                    (ReductionOrder::AssociativeTree, tree),
                ] {
                    let selected = mode.with_reduction_order(order);
                    assert_eq!(selected, expected);
                    assert_eq!(selected.reduction_order(), order);
                    assert_eq!(selected.is_parallel_grid(), mode.is_parallel_grid());
                    assert_eq!(selected.is_sequential_single_root(), mode.is_sequential_single_root());
                }
                let map = ScheduledCoordinateMap {
                    root_mode: mode,
                    subgroup_size: 32,
                    bindings: vec![],
                    grid_stride_domains: vec![],
                };
                let standard = PrecisionContract::default_fidelity_margin();
                assert_eq!(map.clone().for_entry(&standard).root_mode, mode);
                assert_eq!(map.for_entry(&PrecisionContract::Exact).root_mode, serial);
            }
        }
    }

    fn sample_target(mmas: Vec<MatrixAtomSpec>) -> DeviceSpec {
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x77; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: mmas,
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    workgroup_16bit: true,
                    native_shared_load_width_bytes: 16,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 99 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [i32::MAX as u32, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec {
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..64).collect(),
                ..OnChipHierarchySpec::default()
            },
        )
        .unwrap()
    }

    fn sample_program(precision: PrecisionContract, kind: WorkDomainKind, side_effect: bool) -> LoopProgram {
        let blk = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        };
        LoopProgram {
            source_hash: 0x1234,
            params: vec![],
            tensors: vec![],
            body: blk,
            result: RegionValue::Tensor(TensorId(0)),
            use_edges: vec![],
            precision,
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind,
                has_observable_side_effect: side_effect,
                status: WorkDomainStatus::Unassigned,
            }],
        }
    }

    #[test]
    fn closes_control_or_scalar_escape_hatch_and_enforces_nvfp4_bind_proof() {
        let prog = sample_program(
            PrecisionContract::default_fidelity_margin(),
            WorkDomainKind::Contraction,
            false,
        );
        let nvfp4_mma = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MatrixElem::NvFp4,
            b: MatrixElem::NvFp4,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::BlockScaled {
                group_elems: 16,
                scale_vec_factor: 4,
                scale_format: MatrixScaleFormat::Ue4m3,
            },
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let sm120 = sample_target(vec![nvfp4_mma.clone()]);
        let mut builder = PlanBuilder::new(&prog, sm120.clone());
        let budget = ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 32 * 1024,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(32),
        };
        let mapping = ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 1,
        };

        // 1. Standard hot Contraction CANNOT hide inside ControlOrScalar.
        let scalar_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::ControlOrScalar {
                    block: prog.body.clone(),
                },
                mapping,
                outputs: vec![],
            }],
        };
        assert!(builder
            .push_kernel(
                scalar_graph,
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                budget,
            )
            .is_err());

        // 2. NVFP4 MMA recipe rejects non-NVFP4 reprs and automatically requires
        //    NvFp4ScaleBit7Clear at bind time for gguf_nvfp4!
        let f32_fmt = OperandFormat::from_registry_name("f32").expect("registered f32");
        assert!(ExecutableOperandRecipe::try_new(
            f32_fmt,
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(nvfp4_mma.clone()),
            None,
            vec![],
            false,
        )
        .is_err());

        let fmt = OperandFormat::from_registry_name("gguf_nvfp4").expect("registered gguf_nvfp4");
        assert_eq!(fmt.elems_per_block(), 64);
        assert_eq!(fmt.bytes_per_block(), 36);
        let recipe = ExecutableOperandRecipe::try_new(
            fmt,
            OperandView::DirectNative(MatrixElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(nvfp4_mma),
            None,
            vec![],
            false,
        )
        .expect("valid nvfp4 recipe");
        assert!(recipe
            .bind_requirements()
            .contains(&BindRequirement::NvFp4ScaleBit7Clear));

        let mma_graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), recipe.clone()), (TensorId(1), recipe)],
                    tile_m: 16,
                    tile_n: 8,
                    tile_k: 64,
                    stages: 2,
                    use_cp_async: true,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping,
                outputs: vec![],
            }],
        };
        let tp = derive_tile_pipeline_spec(&mma_graph, [128, 1, 1], &sm120, 16)
            .expect("derive nvfp4 TilePipelineSpec");
        let mut eff_budget = budget;
        eff_budget.smem_bytes = eff_budget.smem_bytes.max(tp.smem_layout.total_smem_bytes);
        let sync_protocol = build_kernel_sync_protocol(
            &mma_graph,
            [128, 1, 1],
            eff_budget,
            &sm120,
            Some(&tp),
            None,
        );
        builder
            .push_kernel_with_pipeline(
                mma_graph,
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [128, 1, 1],
                eff_budget,
                None,
                sync_protocol,
                None,
                ScheduledCoordinateMap {
                    root_mode: RootExecutionMode::CooperativeTiled,
                    subgroup_size: 32,
                    bindings: vec![],
                    grid_stride_domains: vec![],
                },
                Some(tp),
            )
            .expect("valid nvfp4 contract");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("artifact finishes cleanly");

        // Per-tensor bind check: TensorId(0) verified + TensorId(1) dirty MUST fail!
        let view_a_ok = BoundTensorView {
            tensor: TensorId(0),
            live_extents: vec![16, 64],
            generation: 1,
            verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
        };
        let view_b_dirty = BoundTensorView {
            tensor: TensorId(1),
            live_extents: vec![8, 64],
            generation: 1,
            verified_proofs: vec![],
        };
        assert!(artifact
            .bind(InvocationId(1), vec![view_a_ok.clone(), view_b_dirty])
            .is_err());

        let view_b_ok = BoundTensorView {
            tensor: TensorId(1),
            live_extents: vec![8, 64],
            generation: 1,
            verified_proofs: vec![BindRequirement::NvFp4ScaleBit7Clear],
        };
        let bound = artifact
            .bind(InvocationId(2), vec![view_a_ok, view_b_ok])
            .expect("both NVFP4 tensors verified");
        // Zero-work step with positive observed time reports ZeroWorkOverheadNs (never 1.0!).
        let receipt = bound.retire(Some(12.5), 0.0, 0.0, vec![], 0, 0);
        assert_eq!(receipt.execution_gap(), ExecutionGap::ZeroWorkOverheadNs(12.5));
    }

    #[test]
    fn step_graph_rejects_wait_before_publish_deadlock_cycle() {
        let prog = sample_program(PrecisionContract::Exact, WorkDomainKind::Parallel, false);
        let mut builder = PlanBuilder::new(&prog, sample_target(vec![]));
        let budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let k_id = builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: vec![StmtId(0)],
                            parallel_output_axes: vec![0],
                        },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    }],
                },
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [64, 1, 1],
                budget,
            )
            .expect("ExactOrderedParallelOut is legal in Exact mode");

        let wait_id = builder.push_host_wait(ProtocolNode {
            slot_tensor: TensorId(0),
            stamp_expr: PureExpr::Val(ValId(0)),
            generation: 1,
            slot_layout: SlotRingLayout::default(),
            failure_tensor: Some(TensorId(1)),
            cancel_supported: true,
            slot_reusable_while_issued: true,
            on_success: prog.body.clone(),
            on_failure: prog.body.clone(),
        });
        // Placing wait before kernel AND kernel publishing to wait creates a deadlock cycle!
        builder.push_edge(wait_id, k_id, StepEdgeKind::Data);
        builder.push_edge(k_id, wait_id, StepEdgeKind::PublishToWait);
        assert!(builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .is_err());
    }

    #[test]
    fn step_graph_accepts_sequential_slot_reuse_across_generations() {
        let prog = sample_program(
            PrecisionContract::default_fidelity_margin(),
            WorkDomainKind::StraightLine,
            false,
        );
        let mut builder = PlanBuilder::new(&prog, sample_target(vec![]));
        let budget = ResourceBudget {
            regs_per_thread: 32,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let make_proto = |generation: u64| ProtocolNode {
            slot_tensor: TensorId(0),
            stamp_expr: PureExpr::Val(ValId(0)),
            generation,
            slot_layout: SlotRingLayout::default(),
            failure_tensor: Some(TensorId(1)),
            cancel_supported: true,
            slot_reusable_while_issued: false,
            on_success: prog.body.clone(),
            on_failure: prog.body.clone(),
        };

        let p1 = builder.push_host_publish(make_proto(1));
        let w1 = builder.push_host_wait(make_proto(1));
        let p2 = builder.push_host_publish(make_proto(2));
        let w2 = builder.push_host_wait(make_proto(2));
        let k = builder
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::ControlOrScalar {
                            block: prog.body.clone(),
                        },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    }],
                },
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [64, 1, 1],
                budget,
            )
            .unwrap();

        // Legal sequential slot reuse: P(1) -> W(1) -> P(2) -> W(2) -> K.
        builder.push_edge(p1, w1, StepEdgeKind::SplitAtPublication);
        builder.push_edge(w1, p2, StepEdgeKind::Data);
        builder.push_edge(p2, w2, StepEdgeKind::SplitAtPublication);
        builder.push_edge(w2, k, StepEdgeKind::Data);

        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 2,
            })
            .expect("P(q)->W(q)->P(q+1)->W(q+1) must be acyclic");
        artifact.step_graph().verify_acyclic().unwrap();

        // Confirm generation-scoped PublishToWait edges: ONLY P(1)->W(1) and P(2)->W(2).
        let edges = artifact.step_graph().edges();
        assert!(edges.contains(&StepEdge {
            from: p1,
            to: w1,
            kind: StepEdgeKind::PublishToWait,
        }));
        assert!(edges.contains(&StepEdge {
            from: p2,
            to: w2,
            kind: StepEdgeKind::PublishToWait,
        }));
        assert!(!edges.contains(&StepEdge {
            from: p2,
            to: w1,
            kind: StepEdgeKind::PublishToWait,
        }));
        assert!(!edges.contains(&StepEdge {
            from: p1,
            to: w2,
            kind: StepEdgeKind::PublishToWait,
        }));

        // Real same-generation wait-before-publish cycle is still rejected!
        let mut cycle_b = PlanBuilder::new(&prog, sample_target(vec![]));
        let cp = cycle_b.push_host_publish(make_proto(7));
        let cw = cycle_b.push_host_wait(make_proto(7));
        cycle_b
            .push_kernel(
                ScheduledGraph {
                    nodes: vec![ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::ControlOrScalar {
                            block: prog.body.clone(),
                        },
                        mapping: ExecutionMapping::GpuSimt {
                            cta_axes: [0, 1, 2],
                            warp_axis: 0,
                            lane_axis: 1,
                        },
                        outputs: vec![],
                    }],
                },
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [64, 1, 1],
                budget,
            )
            .unwrap();
        cycle_b.push_edge(cw, cp, StepEdgeKind::Data);
        assert!(cycle_b
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .is_err());
    }

    /// AS-72 witness: external MMA result tensors must require
    /// `BindRequirement::ContiguousLayout` so non-contiguous strided output views
    /// (e.g. `y[M, 16]` with strides `[17, 1]`) fail closed at bind time instead
    /// of overwriting padding elements.
    #[test]
    fn as72_external_mma_result_tensor_requires_contiguous_layout() {
        use seismic_operand::{BackendTarget, TargetCapabilities, derive_recipes};
        let f16_repr = seismic_lang::registry::representation("f16").unwrap();
        let f32_repr = seismic_lang::registry::representation("f32").unwrap();
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let mma_spec = MatrixAtomSpec::new_dense(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let target = sample_target(vec![mma_spec.clone()]);
        let f16_recipe = derive_recipes(
            &f16_fmt,
            TargetCapabilities::from_backend(
                BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                16,
            ),
        )
        .into_iter()
        .find(|r| r.mma() == Some(&mma_spec))
        .expect("f16 m16n8k16 recipe");

        let make_tensor = |id: u32, repr, dt, role, access| seismic_loop_ir::TensorDecl {
            id: TensorId(id),
            role,
            view: seismic_loop_ir::PhysicalView {
                storage: seismic_loop_ir::StorageId(id),
                repr,
                decoded_dtype: dt,
                extents: vec![SymExpr::Const(16), SymExpr::Const(16)],
                strides: vec![SymExpr::Const(16), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab: None,
            },
        };
        let mut prog = sample_program(
            PrecisionContract::default_fidelity_margin(),
            WorkDomainKind::Contraction,
            false,
        );
        prog.tensors = vec![
            make_tensor(
                0,
                f16_repr,
                seismic_lang::types::DType::F16,
                seismic_loop_ir::TensorRole::Input,
                seismic_loop_ir::StorageAccess::DeviceRead,
            ),
            make_tensor(
                1,
                f16_repr,
                seismic_lang::types::DType::F16,
                seismic_loop_ir::TensorRole::Input,
                seismic_loop_ir::StorageAccess::DeviceRead,
            ),
            make_tensor(
                2,
                f32_repr,
                seismic_lang::types::DType::F32,
                seismic_loop_ir::TensorRole::Output,
                seismic_loop_ir::StorageAccess::DeviceReadWrite,
            ),
        ];
        prog.params = vec![
            seismic_loop_ir::RegionParam::Tensor(TensorId(0)),
            seismic_loop_ir::RegionParam::Tensor(TensorId(1)),
        ];
        prog.result = RegionValue::Tensor(TensorId(2));

        let mut builder = PlanBuilder::new(&prog, target.clone());
        let budget = ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: 0,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![],
                    recipes: vec![
                        (TensorId(0), f16_recipe.clone()),
                        (TensorId(1), f16_recipe),
                    ],
                    tile_m: 16,
                    tile_n: 16,
                    tile_k: 16,
                    stages: 2,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };
        let tp = derive_tile_pipeline_spec(&graph, [32, 1, 1], &target, 16)
            .expect("derive f16 TilePipelineSpec");
        let mut eff_budget = budget;
        eff_budget.smem_bytes = eff_budget.smem_bytes.max(tp.smem_layout.total_smem_bytes);
        let sync_protocol = build_kernel_sync_protocol(
            &graph,
            [32, 1, 1],
            eff_budget,
            &target,
            Some(&tp),
            None,
        );
        builder
            .push_kernel_with_pipeline(
                graph,
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [32, 1, 1],
                eff_budget,
                None,
                sync_protocol,
                None,
                ScheduledCoordinateMap {
                    root_mode: RootExecutionMode::CooperativeTiled,
                    subgroup_size: 32,
                    bindings: vec![],
                    grid_stride_domains: vec![],
                },
                Some(tp),
            )
            .expect("valid mma contract");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("artifact finishes");

        assert!(
            artifact.bind_requirements().contains(&TensorBindRequirement {
                tensor: TensorId(2),
                requirement: BindRequirement::ContiguousLayout,
            }),
            "AS-72: external MMA output tensor must require ContiguousLayout, got {:?}",
            artifact.bind_requirements()
        );
        let view = |id: u32, contig: bool| BoundTensorView {
            tensor: TensorId(id),
            live_extents: vec![16, 16],
            generation: 1,
            verified_proofs: if contig {
                vec![BindRequirement::ContiguousLayout]
            } else {
                vec![]
            },
        };
        assert!(
            artifact
                .bind(InvocationId(1), vec![view(0, true), view(1, true), view(2, false)])
                .is_err(),
            "AS-72: binding external MMA output without ContiguousLayout must fail closed"
        );
        assert!(
            artifact
                .bind(InvocationId(2), vec![view(0, true), view(1, true), view(2, true)])
                .is_ok(),
            "AS-72: binding external MMA output with ContiguousLayout must succeed"
        );
    }

    /// An external quantized B weight (`gguf_q8_0`) consumed by an
    /// MMA contraction (or `BoundViewOrigin::Contiguous` quantized reader) must
    /// attach `BindRequirement::ContiguousLayout` so pitched quantized B views
    /// fail closed at bind time.
    #[test]
    fn quantized_mma_b_requires_contiguous_layout() {
        use seismic_operand::{BackendTarget, TargetCapabilities, derive_recipes};
        let f16_repr = seismic_lang::registry::representation("f16").unwrap();
        let f32_repr = seismic_lang::registry::representation("f32").unwrap();
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let q8_fmt = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
        let mma_spec = MatrixAtomSpec::new_dense(
            16,
            8,
            32,
            MatrixElem::S8,
            MatrixElem::S8,
            MatrixElem::S32,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let target = sample_target(vec![mma_spec.clone()]);
        let caps = TargetCapabilities::from_backend(
            BackendTarget::Cuda {
                sm_arch: 80,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            16,
        );
        let a_recipe = derive_recipes(&f16_fmt, caps.clone())
            .into_iter()
            .next()
            .expect("f16 recipe");
        let b_recipe = derive_recipes(&q8_fmt, caps.clone())
            .into_iter()
            .find(|r| r.mma() == Some(&mma_spec))
            .expect("q8_0 s8 mma recipe");

        let make_tensor = |id: u32, repr, dt, role, access| seismic_loop_ir::TensorDecl {
            id: TensorId(id),
            role,
            view: seismic_loop_ir::PhysicalView {
                storage: seismic_loop_ir::StorageId(id),
                repr,
                decoded_dtype: dt,
                extents: vec![SymExpr::Const(16), SymExpr::Const(32)],
                strides: vec![SymExpr::Const(32), SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab: None,
            },
        };
        let mut prog = sample_program(
            PrecisionContract::default_fidelity_margin(),
            WorkDomainKind::Contraction,
            false,
        );
        prog.tensors = vec![
            make_tensor(
                0,
                f16_repr,
                seismic_lang::types::DType::F16,
                seismic_loop_ir::TensorRole::Input,
                seismic_loop_ir::StorageAccess::DeviceRead,
            ),
            make_tensor(
                1,
                q8_fmt.repr(),
                seismic_lang::types::DType::F32,
                seismic_loop_ir::TensorRole::Input,
                seismic_loop_ir::StorageAccess::DeviceRead,
            ),
            make_tensor(
                2,
                f32_repr,
                seismic_lang::types::DType::F32,
                seismic_loop_ir::TensorRole::Output,
                seismic_loop_ir::StorageAccess::DeviceReadWrite,
            ),
        ];
        prog.params = vec![
            seismic_loop_ir::RegionParam::Tensor(TensorId(0)),
            seismic_loop_ir::RegionParam::Tensor(TensorId(1)),
        ];
        prog.result = RegionValue::Tensor(TensorId(2));

        let mut builder = PlanBuilder::new(&prog, target.clone());
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![],
                    recipes: vec![(TensorId(0), a_recipe), (TensorId(1), b_recipe)],
                    tile_m: 16,
                    tile_n: 16,
                    tile_k: 32,
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: false,
                    smem_swizzle: None,
                },
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };
        let tp = derive_tile_pipeline_spec(&graph, [64, 1, 1], &target, 16)
            .expect("derive quantized s8 TilePipelineSpec");
        let eff_budget = ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: tp.smem_layout.total_smem_bytes,
            min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
        };
        let sync_protocol = build_kernel_sync_protocol(
            &graph,
            [64, 1, 1],
            eff_budget,
            &target,
            Some(&tp),
            None,
        );
        builder
            .push_kernel_with_pipeline(
                graph,
                DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                [64, 1, 1],
                eff_budget,
                None,
                sync_protocol,
                None,
                ScheduledCoordinateMap {
                    root_mode: RootExecutionMode::CooperativeTiled,
                    subgroup_size: 32,
                    bindings: vec![],
                    grid_stride_domains: vec![],
                },
                Some(tp),
            )
            .expect("valid quantized mma contract");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("artifact finishes");

        assert!(
            artifact.bind_requirements().contains(&TensorBindRequirement {
                tensor: TensorId(1),
                requirement: BindRequirement::ContiguousLayout,
            }),
            "external quantized MMA B tensor must require ContiguousLayout, got {:?}",
            artifact.bind_requirements()
        );
        let view = |id: u32, contig: bool| BoundTensorView {
            tensor: TensorId(id),
            live_extents: vec![16, 32],
            generation: 1,
            verified_proofs: if contig {
                vec![BindRequirement::ContiguousLayout]
            } else {
                vec![]
            },
        };
        assert!(
            artifact
                .bind(InvocationId(1), vec![view(0, true), view(1, false), view(2, true)])
                .is_err(),
            "binding pitched quantized B without ContiguousLayout must fail closed"
        );
        assert!(
            artifact
                .bind(InvocationId(2), vec![view(0, true), view(1, true), view(2, true)])
                .is_ok(),
            "binding contiguous quantized B with ContiguousLayout must succeed"
        );
    }

    #[test]
    fn grid_stride_barriers_match_nested_visits_and_leave_unknown_demand_open() {
        let mut facts = crate::planning::ValEquiv::default();
        let extent = SymExpr::Param(ValId(42));
        let binding = AxisBinding::CtaGridStrided {
            dim: GpuAxisDim::X,
            extent: extent.clone(),
            grid_limit: 8,
            start: SymExpr::Const(1),
            step: SymExpr::Const(2),
        };
        let mut map = ScheduledCoordinateMap {
            root_mode: RootExecutionMode::ParallelGrid,
            subgroup_size: 32,
            bindings: vec![(AxisId(0), binding.clone()), (AxisId(1), binding)],
            grid_stride_domains: vec![CtaGridStrideDomain {
                dim: GpuAxisDim::Y,
                logical_extent: SymExpr::Const(13),
                physical_cap: 5,
            }],
        };
        use crate::planner::EventDemand::{Conditional, Exact, Unresolved};
        assert_eq!(map.grid_stride_barriers(Exact(0), Some(false), &facts), Ok(Exact(0)));
        assert_eq!(map.grid_stride_barriers(Exact(0), Some(true), &facts), Ok(Unresolved));
        facts.known_consts.insert(ValId(42), 17);
        let longest = (0..8).flat_map(|x| (0..5).map(move |y| (x, y)))
            .map(|(x, y)| (x..17).step_by(8).flat_map(|_| (y..13).step_by(5)).count() as u64)
            .max().unwrap();
        assert_eq!(longest, 9);
        assert_eq!(map.grid_stride_barriers(Exact(2), Some(true), &facts),
                   Ok(Exact(2 * longest + longest - 1)));
        assert_eq!(map.grid_stride_barriers(Exact(2), Some(false), &facts), Ok(Exact(18)));
        assert_eq!(map.grid_stride_barriers(Exact(2), None, &facts), Ok(Unresolved));
        assert_eq!(map.grid_stride_barriers(Exact(u64::MAX), Some(true), &facts), Ok(Unresolved));
        map.grid_stride_domains.clear();
        facts.known_consts.insert(ValId(42), 8);
        assert_eq!(map.grid_stride_barriers(Exact(2), None, &facts), Ok(Exact(2)));
        assert_eq!(map.grid_stride_barriers(Conditional(2), None, &facts), Ok(Conditional(2)));
    }

    #[test]
    fn resolved_launch_derives_pdl_sync_contract_on_sm120_single_wave_and_never_sm86() {
        use seismic_operand::{DeviceSpec, DialectVersionFloor};

        let sm120 = sample_target(vec![]);
        assert!(sm120.has_pdl(), "sm_120 must support PDL");
        let sm86 = DeviceSpec::try_new(
            sm120.device_id().clone(),
            sm120.capabilities().clone(),
            sm120.limits().clone(),
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 5,
            },
            sm120.hierarchy().clone(),
        )
        .expect("valid sm_86 spec");
        assert!(!sm86.has_pdl(), "sm_86 must not support PDL");

        let empty_prog = LoopProgram {
            source_hash: 0x5044_4C99,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: seismic_loop_ir::ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            result: seismic_loop_ir::RegionValue::Tuple(vec![]),
            use_edges: vec![],
            work_domains: vec![],
        };

        let make_resolved = |target: &DeviceSpec, grid_ctas: i64| -> ScheduledKernel {
            let mut builder = PlanBuilder::new(&empty_prog, target.clone());
            let alt = crate::planning::providers::ExecutableAlternative {
                payload: crate::planning::providers::TypedOpExecutionPayload::RegionComposite(
                    crate::planning::providers::RegionCompositePayload {
                        node_indices: vec![0],
                        is_horizontal_sibling: false,
                        equal_col_extent: false,
                    },
                ),
                diagnostic_label: "ewise_pdl_test",
                phases: vec![crate::planning::providers::ExecutionPhaseSpec::single_launch(
                    0,
                    "ewise_pdl_test",
                )],
                selected_planes: Vec::new(),
                local_temps: Vec::new(),
                eligibility: crate::planner::CandidateEligibility::generic(),
                proof_obligations: Vec::new(),
                bind_requirements: Vec::new(),
                physical_spec: crate::planner::PhysicalCandidateSpec {
                    id: "ewise_pdl_test".to_string(),
                    block_threads: 128,
                    subgroup_width: 32,
                    estimated_grid: [grid_ctas as u64, 1, 1],
                    smem_bytes: 0,
                    regs_per_thread: 32,
                    union_tax_extra_regs: 0,
                    compute: crate::planner::ComputeDemand::vector_fp32(1.0),
                    link_us: 0.0,
                    global_bytes: 512,
                    l2_bytes: 0,
                    repeated_read_bytes: 0,
                    instruction_demand: Default::default(),
                    workgroup_traffic: None,
                    dynamic_barriers_per_cta: crate::planner::EventDemand::Exact(0),
                    launch_count: 1,
                },
            };
            builder
                .push_resolved_kernel(
                    alt,
                    crate::scratch::LaunchLocalSmemLayout::default(),
                    Vec::new(),
                    ScheduledGraph { nodes: vec![] },
                    DispatchGrid::Direct([
                        SymExpr::Const(grid_ctas),
                        SymExpr::Const(1),
                        SymExpr::Const(1),
                    ]),
                    [128, 1, 1],
                    ResourceBudget {
                        regs_per_thread: 32,
                        smem_bytes: 0,
                        min_ctas_per_sm: 1,
                        required_subgroup_size: Some(32),
                    },
                )
                .expect("push_resolved_kernel");
            let artifact = builder
                .finish(PlanOptimality::AnalyticalHeuristic { stages: 1 })
                .expect("finish");
            match &artifact.step_graph().nodes()[0] {
                StepNode::Kernel(k) => k.clone(),
                other => panic!("expected kernel, got {other:?}"),
            }
        };

        // 1. SM120 single-wave resolved kernel carries PdlKernelContract (both primary & secondary).
        let k_sm120_1w = make_resolved(&sm120, 4);
        let pdl = k_sm120_1w
            .sync_protocol()
            .pdl
            .as_ref()
            .expect("sm_120 single-wave resolved kernel must attach PdlKernelContract");
        assert!(pdl.signals_dependents());
        assert!(pdl.waits_for_predecessor());
        assert_eq!(pdl.producer_waves, Some(1));

        // 2. SM120 multi-wave resolved kernel (exceeding device_num_sms * 1) drops PDL.
        let multi_wave_ctas = i64::from(physics::device_num_sms(&sm120)) + 1;
        let k_sm120_mw = make_resolved(&sm120, multi_wave_ctas);
        assert!(
            k_sm120_mw.sync_protocol().pdl.is_none(),
            "sm_120 multi-wave resolved kernel must not attach PdlKernelContract"
        );

        // 3. SM86 single-wave resolved kernel never attaches PdlKernelContract.
        let k_sm86 = make_resolved(&sm86, 4);
        assert!(
            k_sm86.sync_protocol().pdl.is_none(),
            "sm_86 resolved kernel must never attach PdlKernelContract"
        );

        // 4. Single-owner overlap admission agrees on all combinations.
        assert!(admit_pdl_programmatic_overlap(
            true,
            true,
            false,
            Some(k_sm120_1w.sync_protocol()),
            Some(k_sm120_1w.sync_protocol()),
            false,
        ));
        assert!(!admit_pdl_programmatic_overlap(
            true,
            true,
            false,
            Some(k_sm120_mw.sync_protocol()),
            Some(k_sm120_1w.sync_protocol()),
            true,
        ));
        assert!(!admit_pdl_programmatic_overlap(
            false,
            true,
            false,
            Some(k_sm86.sync_protocol()),
            Some(k_sm86.sync_protocol()),
            true,
        ));
        assert!(!admit_pdl_programmatic_overlap(
            true,
            true,
            true,
            Some(k_sm120_1w.sync_protocol()),
            Some(k_sm120_1w.sync_protocol()),
            true,
        ));
    }
}
