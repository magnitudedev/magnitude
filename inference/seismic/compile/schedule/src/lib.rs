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
pub mod driver;
pub mod factorize;
pub mod fusion;
pub mod merge;
pub mod participant;
pub mod physics;
pub mod planner;
pub mod scratch;
pub mod simulator;
pub mod v2;
pub mod verify;

pub use algebra::{
    derive_partial_merge_spec, extract_scratch_carriers, prove_reduction_algebra, CarryCarrier,
    MonoidOp, PivotOp, ReductionAdmissionPolicy, ReductionAlgebraProof, ReductionProofResult,
    RescaleHomomorphism,
};
pub use driver::{
    artifacts_schedule_equivalent, build_kernel_sync_protocol, compute_operand_stage_smem_layout,
    derive_regime_cuts, derive_regime_ranges, derive_tile_pipeline_spec,
    prove_scratch_and_pipeline_smem_disjoint, reconcile_cta_smem_placement, schedule_program,
    schedule_program_v2_full, schedule_program_v2_with_options, schedule_program_with_options,
    CtaSmemPlacement, DerivedRegime, PhysicalOperandSmemKind,
    PhysicalOperandSmemLayout, PhysicalOperandSmemQuery, ScheduleError, ScheduleProgramOptions,
    ServedRowRange, SmemPlacementBuilder,
};

pub use factorize::{
    eval_serial_recurrence, eval_wy_chunk, factorize_linear_recurrence, WyStep,
};
pub use fusion::{
    check_fusion_admission, compute_launch_live_boundaries, evaluate_boundary_strategy,
    partition_and_fuse_dag, partition_and_fuse_dag_with_compat, partition_and_fuse_stages,
    score_fusion, stage_consumed_keys, stage_consumed_vals, stage_produced_keys,
    stage_produced_vals, AffineIntraTilePerm, BoundaryStrategy, DagEdge, DagStage,
    DependencyEdgeKind, FusedLaunch, FusedLaunchPlan, FusionCostModel, FusionCut,
    FusionRejectReason, FusionRule, FusionScore, FusionScoreInput, FusionStage, GroupLiveBoundary,
    KernelGeometryClass, LoweringCompatibility, OutputResidency, ScatterDisjointness,
    ScratchValueKey, StageAccess, StageDag, StageOutputResidency, StagePattern,
    StructuralLoweringCompat, TileSlice,
};
pub use scratch::{
    bounded_tensor_decl_extents, derive_physical_scope, derive_program_val_footprints,
    derive_program_val_footprints_with_participants, find_dynamic_extent_upper_bound,
    plan_dag_scratch, plan_program_scratch_workspace,
    plan_program_scratch_workspace_with_smem_cap, scratch_slice_bytes, sym_is_dispatch_resolvable,
    verify_partition_and_scratch_plan, verify_program_scratch_coverage, DagScratchPlan, GlobalSlot,
    IntraStageSharedAllocation, LaunchWorkspaceLayoutSpec, ParallelAxisOrdinal,
    ProgramScratchWorkspaceError, ProgramScratchWorkspacePlan, ScratchPlanVerifyError,
    ScratchPrivatizationMode, ScratchTier, SharedSlot, TensorScratchAllocation, ValFootprint,
    ValScratchAllocation, ValueReplicationScope, GLOBAL_WORKSPACE_ALIGN, SHARED_SCRATCH_ALIGN,
};
pub use merge::{
    compute_attention_partition_state, online_softmax_merge, serial_softmax_attention,
    split_k_sum_merge,
};
pub use participant::{
    max_grid_dim_for_backend, ActiveAxisPredicate, CoopReductionDomain, GridSpecializationBounds,
    LogicalParticipantMap, ParticipantAxis, ParticipantBinding,
};
pub use physics::{
    attention_pipe_balance_policy, bank_conflict_padded_stride, derive_pipeline_overlap_plan,
    detect_fixed_point_micro_loop, schedule_fixed_point_micro_loop, select_recurrence_strategy, AttentionPipeBalancePolicy,
    FusedContractionTileSchedule, FixedPointMicroLoopSchedule, FixedPointMicroLoopSpec,
    MicroLoopResidency, NormAxis, PipelineOverlapPlan, PipelineOverlapQuery, PipelineStageMode,
    RecurrenceAlgebra, RecurrenceProblem, RecurrenceSelection, RecurrenceStrategy,
    SoftmaxExp2Strategy, TargetPhysics, MAX_MICRO_LOOP_ELEMS,
};
pub use planner::{
    check_contraction_budget, compute_tensor_traffic, estimate_block_register_breakdown,
    estimate_graph_register_breakdown, estimate_kernel_resources,
    estimate_node_register_breakdown, RegisterBreakdown,
    format_matches_mma, format_weight_bytes_per_elem, plan_contraction, plan_protocol_step,
    preferred_subgroup_size, solve_bounded_treewidth_dp, solve_contraction_tile_geometry,
    target_has_matrix_unit, tensor_physical_bytes, wy_smem_bytes, ContractionFormatGeometry,
    ContractionPlan, ContractionRoofline, ContractionStrategy, ContractionTileGeometry,
    CpuContractionFormatProfile, CpuRegBudgetOutcome, CpuVectorRegBudget, DpEdge, DpOp,
    DpPlanResult,
    PlannedProtocolStep, ProtocolPlacement, ProtocolPublisher, SM120_NVFP4_MMA,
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
    AdmitContract, AxisId, Block, LoopProgram, PureExpr, StmtId, SymExpr, TensorId, ValId,
    WorkDomainId, WorkDomainKind, WorkDomainStatus,
};
use seismic_operand::{BindRequirement, ExecutableOperandRecipe, LinearLayoutF2, MmaElem, MmaSpec};

// ============================================================================
// Unified Single-Owner Tile Pipeline Specification (Track 1 / Phase 3)
// ============================================================================

/// Complete, target-portable global memory access mode derived from dataflow
/// reuse properties (never hardcoding vendor cache-level names in `schedule`).
///
/// `RetainHint` is **strictly advisory**: it is never assumed for correctness
/// or in the certified performance lower bound $L$, and `schedule` only admits
/// it when the scoped cross-CTA reuse footprint fits within the shared cache
/// pool budget (`TargetPhysics::l2_bytes`).
///
/// Backend lowering:
/// - `Streaming`  -> `L1::no_allocate.L2::evict_first` (PTX) / `NonTemporal` (SPIR-V) / NTA prefetch (CPU)
/// - `Default`    -> normal cached load on all backends
/// - `RetainHint` -> `L2::evict_last` (PTX) / normal cached (MSL, SPIR-V, CPU)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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
/// inner FMA loop (selected by [`solve_contraction_tile_geometry`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
        target_mma_elem: MmaElem,
        group_elems: u32,
        has_min_bias: bool,
        padded_row_stride_bytes: u32,
    },
    /// In-register SWAR unpack directly into fragment/FMA registers.
    SwarToReg {
        target_mma_elem: MmaElem,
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
    DequantToSmem { target_elem: MmaElem },
    /// In-register SWAR unpack directly into MMA fragments.
    DequantInReg { target_elem: MmaElem },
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtaSwizzlePolicy {
    None,
    SerpentineM {
        group_m: u32,
        persistent_sm_count: Option<u32>,
    },
}

/// Exact SMEM byte layout computed once by `seismic-schedule` and verified
/// against `TargetContext::max_smem_bytes_per_cta` before codegen.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct SmemPipelineLayout {
    pub total_bytes: u32,
    pub a_code_offset: u32,
    pub a_code_stage_bytes: u32,
    pub a_scale_offset: Option<u32>,
    pub a_scale_stage_bytes: u32,
    pub b_code_offset: u32,
    pub b_code_stage_bytes: u32,
    pub b_scale_offset: Option<u32>,
    pub b_scale_stage_bytes: u32,
    pub mbar_full_offset: Option<u32>,
    pub mbar_empty_offset: Option<u32>,
    /// Per-warp S32 MMA output staging tile (e.g. `ExactSignedI8Scale2` `S8xS8->S32` fold).
    pub s32_stage_offset: Option<u32>,
    pub s32_stage_bytes: u32,
    pub epilogue_stage_offset: Option<u32>,
    pub epilogue_stage_bytes: u32,
    pub a_swizzle: Option<LinearLayoutF2>,
    pub b_swizzle: Option<LinearLayoutF2>,
}

/// How MMA accumulators exit the K-loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpilogueFusionPolicy {
    /// Direct predicated `mma_store_global_masked` to output tensor.
    DirectStoreMasked,
    /// Multiply accumulator rows by per-row/tensor global scale before storing.
    RowScaledStoreMasked,
    /// Fuse downstream elementwise/residual/activation directly in registers.
    RegisterFusedConsumer,
    /// Stage accumulator tile to `smem_layout.epilogue_stage_offset` via
    /// `mma_store_shared` for a downstream cooperative consumer.
    SharedStageFusedConsumer,
}

/// Single-owner logical `(M, N, K)` iteration map and per-operand physical
/// view metadata committed by `seismic-schedule` onto [`TilePipelineSpec`] and
/// consumed directly by `seismic-codegen::lower::contract_pipeline` (S3.2,
/// Astra `mn79u8`).
///
/// Eliminates duplicate extent re-derivation in codegen while preserving
/// distinct logical output `C.N` vs physical weight `B.N` for matrix-planar
/// quantized formats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmaContractMap {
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
}

/// Single-owner tiled contraction pipeline specification derived by
/// `seismic-schedule::driver` and lowered mechanically by `seismic-codegen::lower`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TilePipelineSpec {
    pub mma: MmaSpec,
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
    pub smem_layout: SmemPipelineLayout,
    pub epilogue: EpilogueFusionPolicy,
    /// CPU-only L1 microkernel register blocking `(mr, nr_vecs)` (`None` on GPUs).
    pub cpu_reg_tile: Option<(u32, u32)>,
    /// Single-owner logical `(M, N, K)` iteration map and per-operand physical
    /// view metadata committed by `seismic-schedule` (S3.2).
    pub contract_map: Option<MmaContractMap>,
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
    pub fn validate(&self, block_threads: u32, target: &TargetContext) -> Result<(), String> {
        self.validate_with_subgroup_size(
            block_threads,
            target.supported_subgroup_sizes[0].max(1),
            target,
        )
    }

    /// Validate structural invariants against hardware limits using the kernel's
    /// effective subgroup size (`budget.required_subgroup_size.unwrap_or(target.supported_subgroup_sizes[0]).max(1)`).
    pub fn validate_with_subgroup_size(
        &self,
        block_threads: u32,
        effective_subgroup_size: u32,
        target: &TargetContext,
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
        if self.smem_layout.total_bytes > target.max_smem_bytes_per_cta {
            return Err(format!(
                "TilePipelineSpec smem_layout.total_bytes ({}) exceeds target max_smem_bytes_per_cta ({})",
                self.smem_layout.total_bytes, target.max_smem_bytes_per_cta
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

/// Hardware resource limits & supported matrix tuples queried from `seismic-topology`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TargetContext {
    pub name: String,
    pub max_threads_per_cta: u32,
    pub max_ctas_per_sm: u32,
    pub max_smem_bytes_per_cta: u32,
    pub max_smem_bytes_per_sm: u32,
    pub max_regs_per_thread: u32,
    pub max_regs_per_sm: u32,
    pub reg_alloc_granularity: u32,
    pub supported_subgroup_sizes: [u32; 2],
    pub supported_mmas: Vec<MmaSpec>,
    pub supports_in_dispatch_host_poll: bool,
    pub supports_shared_u16: bool,
    /// Optional per-device maximum legal workgroup count `[max_x, max_y, max_z]`.
    /// When `None`, [`TargetContext::max_grid_dim`] falls back to the conservative
    /// per-backend default [`max_grid_dim_for_backend`].
    pub max_grid_dim: Option<[u32; 3]>,
}

impl TargetContext {
    pub fn supports_mma(&self, spec: MmaSpec) -> bool {
        self.supported_mmas.contains(&spec)
    }

    /// True iff this target supports native/legalized 16-bit shared memory
    /// loads and stores (`ld_shared_u16` / `st_shared_u16`) and has CTA SMEM.
    pub fn supports_shared_u16(&self) -> bool {
        self.supports_shared_u16 && self.max_smem_bytes_per_cta > 0
    }

    /// Maximum legal workgroup count `[max_x, max_y, max_z]` for `backend`
    /// under both hardware limits and the 32-bit dispatch ABI.
    pub const fn max_grid_dim(&self, backend: seismic_operand::BackendTarget) -> [u32; 3] {
        match self.max_grid_dim {
            Some(limits) => limits,
            None => max_grid_dim_for_backend(backend),
        }
    }
}

/// Where a scheduled node's result edge resides for downstream consumers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ValueResidency {
    Register,
    Shared { smem_offset: u32, layout: LinearLayoutF2 },
    Global(TensorId),
}

/// Execution mapping for GPU SIMT or CPU worker/SIMD axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq)]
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
        stmts: Vec<StmtId>,
        chunk_size: u32,
        factorization: LinearRecurrenceFactorization,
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

/// Transformed executable graph owned by one fused kernel launch.
#[derive(Clone, Debug, PartialEq)]
pub struct ScheduledGraph {
    pub nodes: Vec<ScheduledNode>,
}

/// Hardware resource budget checked against [`TargetContext`] BEFORE codegen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ResourceBudget {
    pub regs_per_thread: u32,
    pub smem_bytes: u32,
    pub min_ctas_per_sm: u32,
    pub required_subgroup_size: Option<u32>,
}

impl ResourceBudget {
    /// Aligned registers per thread under `target.reg_alloc_granularity`.
    #[inline]
    pub fn aligned_regs_per_thread(&self, target: &TargetContext) -> u32 {
        if target.reg_alloc_granularity > 1 {
            self.regs_per_thread.div_ceil(target.reg_alloc_granularity)
                * target.reg_alloc_granularity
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
        target: &TargetContext,
        physics: &TargetPhysics,
    ) -> u32 {
        if block_threads == 0 || block_threads > target.max_threads_per_cta {
            return 0;
        }
        let warp_size = self
            .required_subgroup_size
            .unwrap_or(target.supported_subgroup_sizes[0])
            .max(1);
        let warps_per_cta = block_threads.div_ceil(warp_size).max(1);
        let by_warps = physics.max_warps_per_sm / warps_per_cta;
        let by_smem = if self.smem_bytes > target.max_smem_bytes_per_cta {
            0
        } else if self.smem_bytes > 0 {
            target.max_smem_bytes_per_sm / self.smem_bytes
        } else {
            target.max_ctas_per_sm
        };
        let aligned_regs = self.aligned_regs_per_thread(target);
        let by_regs = if aligned_regs > target.max_regs_per_thread {
            0
        } else if aligned_regs > 0 {
            target.max_regs_per_sm / aligned_regs.saturating_mul(block_threads).max(1)
        } else {
            target.max_ctas_per_sm
        };
        target
            .max_ctas_per_sm
            .min(by_warps)
            .min(by_smem)
            .min(by_regs)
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
        target: &TargetContext,
        physics: &TargetPhysics,
    ) -> Result<(), String> {
        let required = required_min_ctas_per_sm.max(1);
        let cap = self.max_feasible_ctas_per_sm(block_threads, target, physics);
        if cap < required {
            return Err(format!(
                "required min_ctas_per_sm {required} is infeasible for block_threads={block_threads}, \
                 smem={} B, aligned_regs={}, max_warps_per_sm={} (hardware cap {cap} CTAs/SM on {})",
                self.smem_bytes,
                self.aligned_regs_per_thread(target),
                physics.max_warps_per_sm,
                target.name,
            ));
        }
        self.min_ctas_per_sm = self.min_ctas_per_sm.min(cap).max(required);
        Ok(())
    }
}

pub fn check_resource_budget(
    budget: ResourceBudget,
    block_threads: u32,
    target: &TargetContext,
) -> Result<(), String> {
    if block_threads == 0 || block_threads > target.max_threads_per_cta {
        return Err(format!(
            "block_threads {block_threads} outside 1..={}",
            target.max_threads_per_cta
        ));
    }
    if budget.min_ctas_per_sm == 0 || budget.min_ctas_per_sm > target.max_ctas_per_sm {
        return Err(format!(
            "min_ctas_per_sm {} outside 1..={}",
            budget.min_ctas_per_sm, target.max_ctas_per_sm
        ));
    }
    if let Some(req_sg) = budget.required_subgroup_size {
        if !target.supported_subgroup_sizes.contains(&req_sg) {
            return Err(format!(
                "requested subgroup size {req_sg} unsupported by {} ({:?})",
                target.name, target.supported_subgroup_sizes
            ));
        }
    }
    if budget.smem_bytes > target.max_smem_bytes_per_cta {
        return Err(format!(
            "smem {} B exceeds per-CTA cap {} B",
            budget.smem_bytes, target.max_smem_bytes_per_cta
        ));
    }
    if budget.smem_bytes.saturating_mul(budget.min_ctas_per_sm) > target.max_smem_bytes_per_sm {
        return Err(format!(
            "smem {} B * {} CTAs/SM exceeds SM cap {} B",
            budget.smem_bytes, budget.min_ctas_per_sm, target.max_smem_bytes_per_sm
        ));
    }
    let aligned_regs = budget.aligned_regs_per_thread(target);
    if aligned_regs > target.max_regs_per_thread {
        return Err(format!(
            "aligned regs/thread {aligned_regs} exceeds per-thread cap {}",
            target.max_regs_per_thread
        ));
    }
    let sm_regs = aligned_regs
        .saturating_mul(block_threads)
        .saturating_mul(budget.min_ctas_per_sm);
    if sm_regs > target.max_regs_per_sm {
        return Err(format!(
            "occupancy regs {sm_regs} exceeds SM register file {}",
            target.max_regs_per_sm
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
        if self.req_offset_bytes + 8 > self.slot_stride_bytes
            || self.ans_offset_bytes + 8 > self.slot_stride_bytes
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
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
}

/// One sibling contraction slice inside a horizontally segmented
/// [`MultiRowWarpMapping`] launch (`cta_x in [cta_base, cta_base + cta_count)`).
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
    /// for non-segmented launches (`ms9cv2 #2`).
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
            WarpRowLayout::LanePerRow => {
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

/// Maximum workgroup count guaranteed on `grid.y` and `grid.z` across both
/// CUDA (`maxGridSize[1..3] == 65535`) and Vulkan (`maxComputeWorkGroupCount[1..3] == 65535`).
pub const MAX_SAFE_GRID_YZ: i64 = 65_535;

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
/// Single-owner authority derived by `seismic-schedule` from `program.admit`:
/// - `ExactSerial`: strictly preserves source floating-point reduction order
///   (`AdmitContract::Exact`). Independent parallel output axes may still run
///   across threads, and exact bitwise-associative integer carries (`I32Add`,
///   `U32Add`, `I32Or`) may still tree-reduce, but floating-point carries
///   (`F32Add`/`F32Fma`, `F32Max`) MUST execute serially in exact source order.
/// - `AssociativeTree`: permits CTA-cooperative XOR/tree re-association of
///   floating-point reductions (`AdmitContract::Standard`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReductionOrder {
    /// Strictly preserve source floating-point reduction order (no float re-association).
    ExactSerial,
    /// Permit CTA-cooperative associative tree reduction for floating-point carries.
    AssociativeTree,
}

impl ReductionOrder {
    pub const fn from_admit(admit: AdmitContract) -> Self {
        match admit {
            AdmitContract::Exact => Self::ExactSerial,
            AdmitContract::Standard => Self::AssociativeTree,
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
            Self::SequentialSingleRootExact | Self::ParallelGridExact => {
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
            (Self::CooperativeTiled, _) => Self::CooperativeTiled,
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

/// Single-owner coordinate map attached to every [`ScheduledKernel`].
/// Shared by `driver.rs` (producer), `verify.rs` (uniformity & race verifier),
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
}

/// Role of a kernel in a generic 2-stage multi-CTA split of a wide
/// `PartitionedReduce` launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq)]
pub struct SplitReduceSpec {
    pub role: SplitReduceRole,
    pub partitions: u32,
    pub outer_extent: SymExpr,
    pub outer_axis: Option<AxisId>,
    pub partial_tensor: TensorId,
    pub state_len: u32,
}

impl SplitReduceSpec {
    /// Total byte size of `partial_tensor` (`outer_extent * partitions * state_len * 4`).
    pub fn total_bytes_expr(&self) -> SymExpr {
        let per_row = i64::from(self.partitions.max(1))
            .saturating_mul(i64::from(self.state_len.max(1)))
            .saturating_mul(4);
        SymExpr::Mul(
            Box::new(self.outer_extent.clone()),
            Box::new(SymExpr::Const(per_row)),
        )
        .simplify()
    }
}

/// One fused kernel launch inside a whole-step [`StepGraph`].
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
}

impl ScheduledKernel {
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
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

/// Honest execution gap against the strongest independent lower bound — never
/// hides positive overhead on zero-work steps as `1.0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExecutionGap {
    Ratio(f64),
    ZeroWorkOverheadNs(f64),
    Unknown,
}

/// Bounded-treewidth DP optimality status (honest across cut boundaries).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PlanOptimality {
    ExactWithinDomain { treewidth: u32, states: usize },
    /// Scheduled via analytical roofline/fusion heuristics without running the
    /// bounded-treewidth DP solver.
    AnalyticalHeuristic { stages: usize },
    CrossCutUnresolved { cuts: usize },
}

// ---- Three Separated Lifetimes ----

/// **Lifetime 1 (Immutable, Cacheable):** Compiled artifact keyed by
/// `(source_hash, admit, target)`. Contains ZERO concrete live extents,
/// ZERO live buffer leases, and ZERO shape-blind floor floats.
#[derive(Clone, Debug, PartialEq)]
pub struct CompiledArtifact {
    source_hash: u64,
    admit: AdmitContract,
    target: TargetContext,
    source_body: Block,
    step_graph: StepGraph,
    work_domains: Vec<(WorkDomainId, WorkDomainStatus)>,
    bind_requirements: Vec<TensorBindRequirement>,
    optimality: PlanOptimality,
    dag_scratch_plans: Vec<DagScratchPlan>,
}

impl CompiledArtifact {
    pub fn source_hash(&self) -> u64 {
        self.source_hash
    }
    pub fn admit(&self) -> AdmitContract {
        self.admit
    }
    pub fn target(&self) -> &TargetContext {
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
        RetirementReceipt {
            invocation: self.invocation,
            source_hash: self.artifact.source_hash,
            observed_wall_ns,
            unpadded_max_ns,
            strengthened_lower_bound_ns,
            traffic,
            flops,
            cancelled_waits,
            released_leases,
        }
    }
}

/// Explicit per-tensor physical byte traffic for a specific [`BoundVariant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorTraffic {
    pub tensor: TensorId,
    pub read_bytes: u64,
    pub write_bytes: u64,
}

/// **Lifetime 3 (Post-Execution Evidence):** Independent floor + observed
/// retirement evidence constructed ONLY via [`BoundVariant::retire`] or
/// [`BoundVariant::retire_with_work`].
#[derive(Clone, Debug, PartialEq)]
pub struct RetirementReceipt {
    invocation: InvocationId,
    source_hash: u64,
    observed_wall_ns: Option<f64>,
    unpadded_max_ns: f64,
    strengthened_lower_bound_ns: f64,
    traffic: Vec<TensorTraffic>,
    flops: u64,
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
        &self.traffic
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

    /// Honest execution gap judged strictly against the strongest independently
    /// established lower bound (never hiding zero-work overhead as `1.0`, and
    /// returning `Unknown` for unmeasured positive work).
    pub fn execution_gap(&self) -> ExecutionGap {
        let Some(obs) = self.observed_wall_ns else {
            return ExecutionGap::Unknown;
        };
        let denom = self.strengthened_lower_bound_ns.max(self.unpadded_max_ns);
        if denom > 0.0 {
            ExecutionGap::Ratio(obs / denom)
        } else {
            let total_bytes: u64 = self
                .traffic
                .iter()
                .map(|t| t.read_bytes.saturating_add(t.write_bytes))
                .fold(0u64, u64::saturating_add);
            let has_positive_work = total_bytes > 0 || self.flops > 0;
            if has_positive_work {
                ExecutionGap::Unknown
            } else {
                ExecutionGap::ZeroWorkOverheadNs(obs)
            }
        }
    }
}

/// Single checked builder binding a linked [`LoopProgram`] + [`TargetContext`]
/// into an immutable, cycle-free [`CompiledArtifact`].
pub struct PlanBuilder<'p> {
    program: &'p LoopProgram,
    target: TargetContext,
    nodes: Vec<StepNode>,
    edges: Vec<StepEdge>,
    domain_status: Vec<(WorkDomainId, WorkDomainStatus)>,
    bind_requirements: Vec<TensorBindRequirement>,
    dag_scratch_plans: Vec<DagScratchPlan>,
}

impl<'p> PlanBuilder<'p> {
    pub(crate) fn program(&self) -> &'p LoopProgram {
        self.program
    }

    pub fn new(program: &'p LoopProgram, target: TargetContext) -> Self {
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
            .unwrap_or(self.target.supported_subgroup_sizes[0]);
        let coordinate_map =
            LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block, sg, None)
                .to_coordinate_map();
        self.push_kernel_inner(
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
            .unwrap_or(self.target.supported_subgroup_sizes[0]);
        let coordinate_map = LogicalParticipantMap::from_scheduled_graph(
            &graph,
            grid.clone(),
            block,
            sg,
            multi_row_warp_mapping.clone(),
        )
        .to_coordinate_map();
        self.push_kernel_inner(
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
            wait.slot_layout.validate()?;
        }
        self.push_kernel_inner(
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
            wait.slot_layout.validate()?;
        }
        self.push_kernel_inner(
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
        in_dispatch_wait.slot_layout.validate()?;
        let sg = budget
            .required_subgroup_size
            .unwrap_or(self.target.supported_subgroup_sizes[0]);
        let coordinate_map =
            LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block, sg, None)
                .to_coordinate_map();
        self.push_kernel_inner(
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
            wait.slot_layout.validate()?;
        }
        let sg = budget
            .required_subgroup_size
            .unwrap_or(self.target.supported_subgroup_sizes[0]);
        let coordinate_map =
            LogicalParticipantMap::from_scheduled_graph(&graph, grid.clone(), block, sg, None)
                .to_coordinate_map();
        self.push_kernel_inner(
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

    #[allow(clippy::too_many_arguments)]
    fn push_kernel_inner(
        &mut self,
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        required_min_ctas_per_sm: u32,
        in_dispatch_wait: Option<ProtocolNode>,
        sync_protocol: KernelSyncProtocol,
        multi_row_warp_mapping: Option<MultiRowWarpMapping>,
        mut coordinate_map: ScheduledCoordinateMap,
        tile_pipeline: Option<TilePipelineSpec>,
    ) -> Result<StepNodeId, String> {
        let reduction_order = ReductionOrder::from_admit(self.program.admit);
        coordinate_map.root_mode = coordinate_map
            .root_mode
            .with_reduction_order(reduction_order);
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
                .unwrap_or(self.target.supported_subgroup_sizes[0])
                .max(1);
            pipeline.validate_with_subgroup_size(block_threads, eff_sg, &self.target)?;
        }

        let mut kernel_reqs = Vec::new();
        let node_id = StepNodeId(self.nodes.len());

        // Phase 1: Validate every node & domain purely (zero mutation on Err).
        for node in &graph.nodes {
            self.validate_node(
                &graph,
                node,
                block,
                budget,
                coordinate_map.root_mode,
                &mut kernel_reqs,
            )?;
            for &wd in &node.work_domains {
                let _ = self.source_domain(wd)?;
            }
        }

        // Phase 2: All checks passed — commit atomically.
        for node in &graph.nodes {
            for &wd in &node.work_domains {
                self.mark_domain_realized(wd, node_id.0, &node.kind)?;
            }
        }
        for req in &kernel_reqs {
            if !self.bind_requirements.contains(req) {
                self.bind_requirements.push(*req);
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
        }));
        Ok(node_id)
    }

    pub fn set_kernel_online_softmax_split(
        &mut self,
        node_id: StepNodeId,
        spec: OnlineSoftmaxSplitSpec,
    ) {
        if let Some(StepNode::Kernel(k)) = self.nodes.get_mut(node_id.0) {
            k.online_softmax_split = Some(spec);
        }
    }

    pub fn set_kernel_split_reduce(&mut self, node_id: StepNodeId, spec: SplitReduceSpec) {
        if let Some(StepNode::Kernel(k)) = self.nodes.get_mut(node_id.0) {
            k.split_reduce = Some(spec);
        }
    }

    pub fn set_kernel_prequant_acts(
        &mut self,
        node_id: StepNodeId,
        specs: Vec<CpuActPreQuantSpec>,
    ) {
        if let Some(StepNode::Kernel(k)) = self.nodes.get_mut(node_id.0) {
            k.prequant_acts = specs;
        }
    }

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

    /// Push a hydrated [`ScheduledKernel`] whose [`ScheduledGraph`] was elided
    /// by Tier-2 compile-cache serialization, restoring its persisted per-kernel
    /// [`TensorBindRequirement`]s and merging them into the artifact's bind
    /// proof contract.
    pub fn push_hydrated_kernel(
        &mut self,
        grid: DispatchGrid,
        block: [u32; 3],
        budget: ResourceBudget,
        bind_requirements: Vec<TensorBindRequirement>,
        in_dispatch_wait: Option<ProtocolNode>,
        sync_protocol: KernelSyncProtocol,
    ) -> Result<StepNodeId, String> {
        let step_id = self.push_kernel_with_sync_protocol(
            ScheduledGraph { nodes: Vec::new() },
            grid,
            block,
            budget,
            in_dispatch_wait,
            sync_protocol,
        )?;
        self.push_bind_requirements(&bind_requirements);
        if let Some(StepNode::Kernel(kernel)) = self.nodes.get_mut(step_id.0) {
            kernel.bind_requirements = bind_requirements;
        }
        Ok(step_id)
    }

    /// Attach persisted artifact-level [`TensorBindRequirement`]s during Tier-2
    /// compile-cache hydration so [`CompiledArtifact::bind`] enforces the exact
    /// same proof contract on hydrated artifacts as on cold-compiled ones.
    pub fn push_bind_requirements(&mut self, reqs: &[TensorBindRequirement]) {
        for req in reqs {
            if !self.bind_requirements.contains(req) {
                self.bind_requirements.push(*req);
            }
        }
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
    pub fn finish(mut self, optimality: PlanOptimality) -> Result<CompiledArtifact, String> {
        for (wd, status) in &self.domain_status {
            if matches!(status, WorkDomainStatus::Unassigned) {
                return Err(format!(
                    "cannot finish CompiledArtifact: source WorkDomainId {wd:?} unaccounted for"
                ));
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
        let step_graph = StepGraph {
            nodes: self.nodes,
            edges: self.edges,
        };
        verify::verify_step_graph(&step_graph, &self.target).map_err(|e| e.to_string())?;
        Ok(CompiledArtifact {
            source_hash: self.program.source_hash,
            admit: self.program.admit,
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
            .unwrap_or(self.target.supported_subgroup_sizes[0]);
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

    fn validate_node(
        &self,
        graph: &ScheduledGraph,
        node: &ScheduledNode,
        block: [u32; 3],
        budget: ResourceBudget,
        root_mode: RootExecutionMode,
        reqs_out: &mut Vec<TensorBindRequirement>,
    ) -> Result<(), String> {
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { .. } => {
                // Close the silent scalar escape hatch in Standard mode!
                // A nested `AssociativeReduce` inside a non-hoistable sequential
                // `ControlLoop` / `SequentialCarry` is permitted when the enclosing
                // sequential domain is co-owned by the same node; standalone
                // `AssociativeReduce` and all `Contraction` domains remain forbidden.
                if self.program.admit == AdmitContract::Standard {
                    let has_enclosing_control = node.work_domains.iter().any(|&wd| {
                        self.source_domain(wd).is_ok_and(|rec| {
                            matches!(
                                rec.kind,
                                WorkDomainKind::ControlLoop | WorkDomainKind::SequentialCarry
                            )
                        })
                    });
                    for &wd in &node.work_domains {
                        let rec = self.source_domain(wd)?;
                        let forbidden = match rec.kind {
                            WorkDomainKind::Contraction => true,
                            WorkDomainKind::AssociativeReduce => !has_enclosing_control,
                            _ => false,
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
                if self.program.admit == AdmitContract::Exact {
                    return Err(
                        "Exact plan forbids reordered Contract (use ExactOrderedParallelOut)"
                            .to_string(),
                    );
                }
                self.validate_reduction_block(block, budget, "Contract")?;
                let node_uses_mma = recipes.iter().any(|(_, r)| r.mma().is_some());
                for (tensor_id, recipe) in recipes {
                    if let Some(spec) = recipe.mma() {
                        if !self.target.supports_mma(spec) {
                            return Err(format!(
                                "target {} does not support MmaSpec {:?}",
                                self.target.name, spec
                            ));
                        }
                    }
                    for &r in recipe.bind_requirements() {
                        let treq = TensorBindRequirement {
                            tensor: *tensor_id,
                            requirement: r,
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
                    // reading padding as the next row (`ms9cv2 #1`).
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
                if self.program.admit == AdmitContract::Exact {
                    return Err("Exact plan forbids PartitionedReduce reassociation".to_string());
                }
                self.validate_reduction_block(block, budget, "PartitionedReduce")?;
                Ok(())
            }
            ScheduledNodeKind::ChunkedWy { .. } => {
                if self.program.admit == AdmitContract::Exact {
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
            ScheduledNodeKind::PreQuantizeActI8 { spec } => {
                if self.program.admit == AdmitContract::Exact {
                    return Err("Exact plan forbids PreQuantizeActI8 activation quantization".to_string());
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
            ScheduledNodeKind::PreQuantizeActI8 { .. } => WorkDomainStatus::Realized {
                node_idx,
                unit: "prequantize_act_i8".to_string(),
            },
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_loop_ir::{ControlScopeId, RegionValue, ValId, WorkDomainRecord};
    use seismic_operand::{
        DecodePlacement, MmaElem, OperandFormat, OperandView,
    };

    fn sample_target(mmas: Vec<MmaSpec>) -> TargetContext {
        TargetContext {
            name: "sm120-test".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: mmas,
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        }
    }

    fn sample_program(admit: AdmitContract, kind: WorkDomainKind, side_effect: bool) -> LoopProgram {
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
            admit,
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
        let prog = sample_program(AdmitContract::Standard, WorkDomainKind::Contraction, false);
        let nvfp4_mma = MmaSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MmaElem::NvFp4,
            b: MmaElem::NvFp4,
            acc: MmaElem::F32,
            block_scaled: true,
        };
        let sm120 = sample_target(vec![nvfp4_mma]);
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
            OperandView::DirectNative(MmaElem::NvFp4),
            None,
            DecodePlacement::InRegister,
            Some(nvfp4_mma),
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
            OperandView::DirectNative(MmaElem::NvFp4),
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
        let tp = derive_tile_pipeline_spec(
            &mma_graph,
            [128, 1, 1],
            &sm120,
            seismic_operand::TargetCapabilities {
                backend: seismic_operand::BackendTarget::Cuda {
                    sm_arch: 120,
                    has_bf16: true,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                },
                batch_m: 16,
            },
            &TargetPhysics::reference_for_tests(),
        )
        .expect("derive nvfp4 TilePipelineSpec");
        let mut eff_budget = budget;
        eff_budget.smem_bytes = eff_budget.smem_bytes.max(tp.smem_layout.total_bytes);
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
        let prog = sample_program(AdmitContract::Exact, WorkDomainKind::Parallel, false);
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
        let prog = sample_program(AdmitContract::Standard, WorkDomainKind::StraightLine, false);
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
        let mma_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let target = sample_target(vec![mma_spec]);
        let f16_recipe = derive_recipes(
            &f16_fmt,
            TargetCapabilities {
                backend: BackendTarget::Cuda {
                    sm_arch: 120,
                    has_nvfp4_mma: true,
                    has_dp4a: true,
                    has_bf16: true,
                },
                batch_m: 16,
            },
        )
        .into_iter()
        .find(|r| r.mma() == Some(mma_spec))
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
        let mut prog = sample_program(AdmitContract::Standard, WorkDomainKind::Contraction, false);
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
        let tp = derive_tile_pipeline_spec(
            &graph,
            [32, 1, 1],
            &target,
            seismic_operand::TargetCapabilities {
                backend: seismic_operand::BackendTarget::Metal {
                    gpu_family: 9,
                    has_simdgroup_matrix: true,
                    has_nax_int8: false,
                    has_bf16: true,
                },
                batch_m: 16,
            },
            &TargetPhysics::reference_for_tests(),
        )
        .expect("derive f16 TilePipelineSpec");
        let mut eff_budget = budget;
        eff_budget.smem_bytes = eff_budget.smem_bytes.max(tp.smem_layout.total_bytes);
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

    /// `ms9cv2 #1`: an external quantized B weight (`gguf_q8_0`) consumed by an
    /// MMA contraction (or `BoundViewOrigin::Contiguous` quantized reader) must
    /// attach `BindRequirement::ContiguousLayout` so pitched quantized B views
    /// fail closed at bind time.
    #[test]
    fn ms9cv2_1_quantized_mma_b_requires_contiguous_layout() {
        use seismic_operand::{BackendTarget, TargetCapabilities, derive_recipes};
        let f16_repr = seismic_lang::registry::representation("f16").unwrap();
        let f32_repr = seismic_lang::registry::representation("f32").unwrap();
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let q8_fmt = OperandFormat::from_registry_name("gguf_q8_0").unwrap();
        let mma_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let target = sample_target(vec![mma_spec]);
        let caps = TargetCapabilities {
            backend: BackendTarget::Cuda {
                sm_arch: 80,
                has_nvfp4_mma: false,
                has_dp4a: true,
                has_bf16: true,
            },
            batch_m: 16,
        };
        let a_recipe = derive_recipes(&f16_fmt, caps)
            .into_iter()
            .next()
            .expect("f16 recipe");
        let b_recipe = derive_recipes(&q8_fmt, caps)
            .into_iter()
            .find(|r| r.mma() == Some(mma_spec))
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
        let mut prog = sample_program(AdmitContract::Standard, WorkDomainKind::Contraction, false);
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
        let tp = derive_tile_pipeline_spec(
            &graph,
            [64, 1, 1],
            &target,
            caps,
            &TargetPhysics::reference_for_tests(),
        )
        .expect("derive quantized s8 TilePipelineSpec");
        let eff_budget = ResourceBudget {
            regs_per_thread: 64,
            smem_bytes: tp.smem_layout.total_bytes,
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
            "ms9cv2 #1: external quantized MMA B tensor must require ContiguousLayout, got {:?}",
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
            "ms9cv2 #1: binding pitched quantized B without ContiguousLayout must fail closed"
        );
        assert!(
            artifact
                .bind(InvocationId(2), vec![view(0, true), view(1, true), view(2, true)])
                .is_ok(),
            "ms9cv2 #1: binding contiguous quantized B with ContiguousLayout must succeed"
        );
    }
}
