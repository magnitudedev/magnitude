//! General structural fusion admission, full-DAG priority fusion, and launch
//! partitioning for [`ScheduledGraph`].
//!
//! Zero op-name matching: every admission and ranking decision is derived
//! strictly from tile geometry, reduction domains, affine intra-tile
//! permutations, disjoint slice intervals, scatter index injectivity,
//! dependency-DAG acyclicity, `split_k` reduction cuts, and hardware
//! resource/bandwidth physics.
//!
//! Structural fusion rules:
//! 1. [`FusionRule::TileContainedReduction`]: consumer reduces over a domain
//!    strictly contained within its producer's output tile (e.g. per-head RMS/QK norm).
//! 2. [`FusionRule::IntraTilePermutation`]: consumer reads a bijective affine or
//!    XOR-shuffle permutation strictly within its producer's tile (e.g. RoPE pair
//!    rotation via `shfl_xor`).
//! 3. [`FusionRule::DisjointSliceMerge`]: stages operate on pairwise-disjoint
//!    slices of the same tile buffer.
//! 4. [`FusionRule::DisjointScatterWrite`]: tail scatter write whose destination
//!    indices are proven pairwise disjoint across threads and tiles.
//! 5. [`FusionRule::FixedPointMicroLoop`]: bounded small-matrix iterative
//!    fixed-point micro-loop kept on-chip across iterations.
//! 6. [`FusionRule::PrologueInline`]: elementwise, injective-permutation, or
//!    tile-local reduction prologue pulled into a downstream contraction or
//!    reduction launch.
//! 7. [`FusionRule::HorizontalSiblingMerge`]: multi-output fusion of sibling
//!    stages sharing a common input tensor (e.g. `gate` + `up` -> `glu` or
//!    `Q`/`K`/`V` projections).
//!
//! Invariants (by construction):
//! - Never fuse any post-contraction consumer across a `split_k > 1` reduction
//!   boundary before the partial merge completes.
//! - Never merge two groups if doing so creates a cycle in the full
//!   RAW/WAR/WAW/Alias/ObservableEffect [`StageDag`] (checked in O(1) via
//!   incremental reachability bitsets).
//! - Never drop global publication for a producer output that has BOTH a fused
//!   consumer AND an unfused external sibling (fan-out residency preserves
//!   `Global(tid)` publication alongside `Register` forwarding).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use seismic_loop_ir::{StorageId, SymExpr, TensorId, ValId};
use seismic_operand::LinearLayoutF2;

use crate::{
    check_resource_budget, estimate_node_register_breakdown, ExecutionMapping,
    FixedPointMicroLoopSpec, RegisterBreakdown, ResourceBudget, ResultEdge, ScheduledGraph,
    ScheduledNode, ScheduledNodeKind, TargetContext, TargetPhysics, ValueResidency,
    MAX_MICRO_LOOP_ELEMS,
};

/// Contiguous slice `[offset, offset + len)` inside a tile buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TileSlice {
    pub offset: u32,
    pub len: u32,
}

impl TileSlice {
    pub const fn new(offset: u32, len: u32) -> Self {
        Self { offset, len }
    }

    pub const fn end(&self) -> u32 {
        self.offset.saturating_add(self.len)
    }

    pub const fn is_disjoint_from(&self, other: &Self) -> bool {
        self.end() <= other.offset || other.end() <= self.offset
    }

    pub const fn contained_in(&self, tile_extent: u32) -> bool {
        self.len > 0 && self.end() <= tile_extent
    }
}

/// Bijective intra-tile permutation read by a consumer without round-tripping
/// through global memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AffineIntraTilePerm {
    /// Subgroup XOR shuffle (`lane ^ mask`) within a power-of-two `lane_group`
    /// (e.g. pair rotation `mask = 1` or half-head rotation `mask = head_dim / 2`).
    XorShuffle { mask: u32, lane_group: u32 },
    /// Modular affine map `(stride * idx + offset) mod modulus` (bijective iff
    /// `modulus > 0` and `gcd(|stride|, modulus) == 1`).
    AffineMod {
        stride: i32,
        offset: i32,
        modulus: u32,
    },
}

impl AffineIntraTilePerm {
    /// Verify that this permutation is a valid bijection strictly contained
    /// inside `tile_extent`.
    pub fn validate_within(&self, tile_extent: u32) -> Result<(), String> {
        match *self {
            Self::XorShuffle { mask, lane_group } => {
                if lane_group == 0 || !lane_group.is_power_of_two() {
                    return Err(format!(
                        "XorShuffle lane_group {lane_group} must be a non-zero power of two"
                    ));
                }
                if mask >= lane_group {
                    return Err(format!(
                        "XorShuffle mask {mask} escapes lane_group {lane_group}"
                    ));
                }
                if lane_group > tile_extent {
                    return Err(format!(
                        "XorShuffle lane_group {lane_group} exceeds producer tile extent {tile_extent}"
                    ));
                }
                Ok(())
            }
            Self::AffineMod {
                stride, modulus, ..
            } => {
                if modulus == 0 {
                    return Err("AffineMod modulus must be > 0".to_string());
                }
                if modulus > tile_extent {
                    return Err(format!(
                        "AffineMod modulus {modulus} exceeds producer tile extent {tile_extent}"
                    ));
                }
                let g = gcd_u32(stride.unsigned_abs(), modulus);
                if g != 1 {
                    return Err(format!(
                        "AffineMod stride {stride} is not coprime to modulus {modulus} (gcd = {g})"
                    ));
                }
                Ok(())
            }
        }
    }
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Structural proof of whether scatter write destinations are pairwise disjoint
/// across threads and tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScatterDisjointness {
    /// Destination index expression is injective over the listed thread/tile axes.
    ProvenDisjoint { injective_axes: Vec<u8> },
    /// Scatter destinations may alias across threads or tiles (cannot fuse safely).
    MayAlias,
}

/// Structural pattern lattice derived purely from loop/dataflow properties
/// (zero op names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StagePattern {
    /// 1-to-1 or broadcast over enclosing parallel axes; no intra-tile cross-lane dependency.
    Pointwise = 0,
    /// Bijective affine/XOR permutation strictly inside tile (e.g. RoPE pair/half-head rotation).
    InjectivePerm = 1,
    /// Reduction whose reduction axis is fully contained within one CTA/warp tile.
    TileLocalReduce = 2,
    /// Contraction (GEMV / GEMM / MMA) with explicit `split_k`.
    Contraction = 3,
    /// Bounded iterative fixed-point or sequential scan whose carried state fits on-chip.
    TileLocalSequential = 4,
    /// Cross-CTA reduction (`split_k > 1`, `split_kv > 1`) or host-visible synchronization.
    GridBoundary = 5,
}

impl StagePattern {
    pub const fn is_prologue_eligible(self) -> bool {
        matches!(
            self,
            Self::Pointwise | Self::InjectivePerm | Self::TileLocalReduce
        )
    }

    pub const fn is_hero(self) -> bool {
        matches!(
            self,
            Self::Contraction | Self::TileLocalReduce | Self::TileLocalSequential
        )
    }
}

/// Structural access pattern describing how a stage relates to upstream stages
/// purely in terms of tile geometry and dataflow (zero op names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageAccess {
    /// Launch root (no intra-launch upstream producer).
    Root,
    /// Reduction whose domain is contained within `producer`'s output tile.
    TileContainedReduction {
        producer: usize,
        reduction_extent: u32,
        slice: Option<TileSlice>,
    },
    /// Consumer reading an affine/XOR intra-tile permutation of `producer`'s tile.
    IntraTilePermutation {
        producer: usize,
        permutation: AffineIntraTilePerm,
        slice: Option<TileSlice>,
    },
    /// Stage operating on a specific slice of shared tile buffer `buffer_id`,
    /// optionally consuming an upstream `producer`.
    DisjointSlice {
        buffer_id: u32,
        slice: TileSlice,
        producer: Option<usize>,
    },
    /// Tail scatter write consuming one or more upstream `producers`.
    DisjointScatter {
        producers: Vec<usize>,
        disjointness: ScatterDisjointness,
    },
    /// Partial-reduction merge completing a `split_k > 1` contraction.
    PartialMerge { producer: usize },
    /// Bounded small-matrix iterative fixed-point micro-loop (e.g. 20-iter
    /// `4x4` Sinkhorn-Knopp in `mHC`) executing in-register via warp shuffles
    /// with 0 SMEM and 0 DRAM round-trips across iterations.
    FixedPointMicroLoop {
        producer: usize,
        spec: FixedPointMicroLoopSpec,
    },
    /// Contraction/reduction hero pulling a pointwise/norm/injective `producer`
    /// prologue into its CTA.
    PrologueInline {
        producer: usize,
        slice: Option<TileSlice>,
    },
    /// Horizontal sibling sharing an input with `sibling` (e.g. `gate` + `up`
    /// projections sharing `normalized`).
    HorizontalSibling {
        sibling: usize,
        shared_producer: Option<usize>,
    },
}

/// One schedulable stage submitted to the structural fusion partitioner.
#[derive(Clone, Debug, PartialEq)]
pub struct FusionStage {
    pub node: ScheduledNode,
    /// Logical width/extent of this stage's output tile (e.g. `tile_n` or `head_dim * n_heads`).
    pub output_tile_extent: u32,
    /// Contraction K-partition count (`1` = complete output; `> 1` = partial output
    /// requiring a launch cut before any post-contraction consumer).
    pub split_k: u32,
    /// Structural access relationship to upstream stages.
    pub access: StageAccess,
}

impl FusionStage {
    /// Effective `split_k` partition count, cross-checking `PartitionedReduce`
    /// constant partition specs when `self.split_k <= 1`.
    pub fn effective_split_k(&self) -> u32 {
        if self.split_k > 1 {
            return self.split_k;
        }
        if let ScheduledNodeKind::PartitionedReduce { merge, .. } = &self.node.kind {
            if let SymExpr::Const(k) = merge.partitions {
                if k > 1 && !matches!(self.access, StageAccess::PartialMerge { .. }) {
                    return k as u32;
                }
            }
        }
        1
    }
}

/// Which structural fusion rule admitted a merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FusionRule {
    TileContainedReduction,
    IntraTilePermutation,
    DisjointSliceMerge,
    DisjointScatterWrite,
    FixedPointMicroLoop,
    /// Elementwise, injective-permutation, or tile-local reduction prologue
    /// inlined into a downstream contraction or reduction launch.
    PrologueInline,
    /// Multi-output horizontal fusion of sibling stages sharing a common input.
    HorizontalSiblingMerge,
    /// Pure-scalar read-only `ControlOrScalar` preamble replicated into a
    /// downstream launch across a cross-launch `ValId` boundary.
    ScalarPreambleReplicate,
}

/// Structural execution geometry class of a stage — derived purely from its
/// `ScheduledNodeKind`, grid, and `ExecutionMapping` (zero op names).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KernelGeometryClass {
    /// Parallel output grid with optional inner sequential/reduction loops.
    HierarchicalParallel {
        cta_rank: u8,
        has_inner_loop: bool,
    },
    /// Hardware contraction (decode multi-row GEMV or prefill tiled MMA).
    Contraction {
        is_multi_row_warp: bool,
        split_k: u32,
    },
    /// Pure scalar or host-visible protocol control (1 CTA).
    ScalarControl {
        has_observable_effect: bool,
    },
}

/// Inter-launch boundary candidate encoded on every [`FusionCut`]
/// (`~/knowledge/inference/fusion.md` & Astra `mt2nvd`).
///
/// A [`FusionCut`] always represents a boundary between two distinct launches
/// (never a single-launch wait-free fuse). Pre-grid optimization candidates
/// (`PdlCandidate`, `LastArriverReduceCandidate`) carry no post-grid legality
/// claim — their legality MUST be finalized via [`finalize_cut_boundary`]
/// once actual producer/consumer grids, scratch, and occupancy are solved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundaryStrategy {
    /// Hardware-scheduled buffer-hazard DAG split (`StepEdgeKind::Data`) —
    /// always the legal baseline (CUDA Graph edges, Metal concurrent encoders,
    /// Vulkan compute barriers) with zero register-union penalty.
    HardwareDagSplit,
    /// Pre-grid candidate for wave-safe Programmatic Dependent Launch
    /// (`StepEdgeKind::PdlOverlap`). Legality is NOT proven at fusion time;
    /// must be finalized via [`finalize_cut_boundary`] using actual solved
    /// producer grid CTAs and occupancy.
    PdlCandidate,
    /// Pre-grid candidate for a split-K last-arriver reduction handoff across
    /// a `split_k > 1` partial-merge boundary. Legality is NOT proven at
    /// fusion time; must be finalized via [`finalize_cut_boundary`] once
    /// actual register/SMEM budgets and grid geometry are solved.
    LastArriverReduceCandidate,
}

/// Post-grid finalized inter-launch boundary produced by [`finalize_cut_boundary`]
/// once actual producer/consumer grids, scratch, and occupancy are solved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FinalizedCutBoundary {
    /// Hardware-scheduled buffer-hazard DAG split (`StepEdgeKind::Data`).
    HardwareDagSplit,
    /// Verified wave-safe Programmatic Dependent Launch (`StepEdgeKind::PdlOverlap`),
    /// strictly proven from finalized `producer_grid_ctas <= producer_max_concurrent_ctas`.
    WaveSafePdl,
    /// Verified split-K last-arriver reduction handoff with finalized
    /// register/SMEM budgets within the target knee.
    LastArriverReduce,
}

/// Minimal structural contract passed into [`partition_and_fuse_dag_with_compat`]
/// so `fusion.rs` is the sole, single-pass fusion authority producing a
/// guaranteed-legal, guaranteed-acyclic [`FusedLaunchPlan`] with zero post-hoc
/// legalization.
pub trait LoweringCompatibility {
    /// Structural geometry class of `stage_idx`.
    fn geometry_class(&self, dag: &StageDag, stage_idx: usize) -> KernelGeometryClass {
        let ds = &dag.stages[stage_idx];
        match &ds.stage.node.kind {
            ScheduledNodeKind::Contract { .. } => KernelGeometryClass::Contraction {
                is_multi_row_warp: ds.batch_m <= 1,
                split_k: ds.stage.effective_split_k(),
            },
            ScheduledNodeKind::ControlOrScalar { .. } => KernelGeometryClass::ScalarControl {
                has_observable_effect: ds.has_observable_effect,
            },
            ScheduledNodeKind::PartitionedReduce { .. } => {
                KernelGeometryClass::HierarchicalParallel {
                    cta_rank: 1,
                    has_inner_loop: true,
                }
            }
            ScheduledNodeKind::ExactOrderedParallelOut {
                parallel_output_axes,
                ..
            } => KernelGeometryClass::HierarchicalParallel {
                cta_rank: parallel_output_axes.len().min(3) as u8,
                has_inner_loop: false,
            },
            ScheduledNodeKind::ChunkedWy { .. } => KernelGeometryClass::HierarchicalParallel {
                cta_rank: 1,
                has_inner_loop: true,
            },
            ScheduledNodeKind::PreQuantizeActI8 { .. } => KernelGeometryClass::HierarchicalParallel {
                cta_rank: 2,
                has_inner_loop: true,
            },
        }
    }

    /// True iff `stage_a` and `stage_b` can legally execute inside the same
    /// fused kernel launch under `rule` without violating hardware/ABI physics.
    fn can_co_lower(
        &self,
        _dag: &StageDag,
        _stage_a: usize,
        _stage_b: usize,
        _rule: FusionRule,
        _target: &TargetContext,
    ) -> Result<(), FusionRejectReason> {
        Ok(())
    }

    /// True iff the candidate merged launch containing all `merged_stages` with
    /// admitted `merged_block_threads` satisfies aggregate launch-level lowering
    /// invariants (e.g. segmented horizontal contraction aggregate
    /// `grid.x = sum_i ceil(N_i / tile_n) <= max_grid_dim[0]`).
    fn can_co_lower_group(
        &self,
        _dag: &StageDag,
        _merged_stages: &[usize],
        _merged_block_threads: u32,
        _rule: FusionRule,
        _target: &TargetContext,
    ) -> Result<(), FusionRejectReason> {
        Ok(())
    }

    /// True iff `stage_idx` is a load-free pure-scalar preamble (zero tensor
    /// reads, zero tensor writes, zero observable side effects) eligible for
    /// [`FusionRule::ScalarPreambleReplicate`] across launch cuts.
    fn is_pure_scalar_preamble(&self, dag: &StageDag, stage_idx: usize) -> bool {
        let ds = &dag.stages[stage_idx];
        matches!(ds.stage.node.kind, ScheduledNodeKind::ControlOrScalar { .. })
            && ds.reads_tensors.is_empty()
            && ds.writes_tensors.is_empty()
            && !ds.has_observable_effect
    }

    /// Local single-stage check: true iff `stage_idx` itself is a load-free
    /// pure-scalar preamble whose parallel domain is a prefix of `consumer_stages`
    /// (does not walk upstream SSA producers; callers traversing the DAG call
    /// this once per visited stage for `O(V + E)` closure).
    fn can_replicate_scalar_preamble_stage(
        &self,
        dag: &StageDag,
        stage_idx: usize,
        consumer_stages: &[usize],
    ) -> bool {
        let _ = consumer_stages;
        self.is_pure_scalar_preamble(dag, stage_idx)
    }

    /// Batch check over an entire candidate preamble closure against
    /// `dest_stages` and `required_consumers`, allowing implementations to
    /// precompute the consumer-domain LCP once (`O(V + E)` total instead of
    /// scanning consumers for every ancestor).
    fn can_replicate_scalar_preamble_stages(
        &self,
        dag: &StageDag,
        stage_indices: &[usize],
        dest_stages: &[usize],
        required_consumers: &[usize],
    ) -> bool {
        stage_indices.iter().all(|&stage_idx| {
            self.can_replicate_scalar_preamble_stage(dag, stage_idx, dest_stages)
                && self.can_replicate_scalar_preamble_stage(dag, stage_idx, required_consumers)
        })
    }

    /// True iff `stage_idx` is a contraction stage that is actually feasible for
    /// [`crate::MultiRowWarpMapping`] (not merely recipe-eligible — e.g. dense `N == 1`
    /// rules out MRW and must NOT falsely veto `PrologueInline` fusion).
    fn stage_mrw_feasible(&self, dag: &StageDag, stage_idx: usize) -> bool {
        matches!(
            &dag.stages[stage_idx].stage.node.kind,
            ScheduledNodeKind::Contract { recipes, .. }
                if crate::driver::contract_recipes_support_mrw(recipes)
        )
    }
}

/// Default structural [`LoweringCompatibility`] used by [`partition_and_fuse_dag`]
/// when no backend-specific geometry constraints are supplied.
#[derive(Clone, Copy, Debug, Default)]
pub struct StructuralLoweringCompat;

impl LoweringCompatibility for StructuralLoweringCompat {}

/// Dependency kind tracked in [`StageDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DependencyEdgeKind {
    /// Read-After-Write true dataflow dependency.
    Raw,
    /// Write-After-Read anti-dependency.
    War,
    /// Write-After-Write output dependency.
    Waw,
    /// Aliasing hazard between distinct tensors sharing a backing [`StorageId`].
    Alias,
    /// Ordering edge between observable side effects (atomics, host-visible writes, checks).
    ObservableEffect,
}

/// Explicit dependency edge in [`StageDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DagEdge {
    pub from: usize,
    pub to: usize,
    pub kind: DependencyEdgeKind,
    pub tensor: Option<TensorId>,
    pub val: Option<ValId>,
}

/// Structural reason why two stages were NOT fused into the same launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FusionRejectReason {
    /// Post-contraction consumer cannot fuse across a `split_k > 1` reduction
    /// boundary before the partial merge completes.
    SplitKReductionBoundary { producer: usize, split_k: u32 },
    /// Consumer reduction extent exceeds (or is zero relative to) producer tile extent.
    ReductionExceedsTile {
        reduction_extent: u32,
        tile_extent: u32,
    },
    /// Slice escapes producer's output tile extent.
    SliceOutOfTileBounds { slice: TileSlice, tile_extent: u32 },
    /// Intra-tile permutation is not a valid bijection inside the producer's tile.
    InvalidIntraTilePermutation { detail: String },
    /// Two stages touch overlapping slices of the same tile buffer.
    OverlappingTileSlices {
        buffer_id: u32,
        existing: TileSlice,
        candidate: TileSlice,
    },
    /// Tail scatter write indices are not proven pairwise disjoint.
    AliasingScatterWrite,
    /// Execution mappings (`GpuSimt` vs `CpuSimd`) are incompatible.
    IncompatibleMapping,
    /// Small-matrix fixed-point micro-loop exceeds on-chip residency bounds or
    /// producer output tile extent.
    MicroLoopExceedsResidency {
        matrix_elems: u32,
        max_elems: u32,
    },
    /// Merging these stages would introduce a cycle in the dependency DAG.
    CycleCreated { producer: usize, consumer: usize },
    /// Merging these stages exceeds target register/SMEM/occupancy resource limits.
    ResourceBudgetExceeded { detail: String },
    /// Analytical cost model (`score_fusion`) scored the merge as non-profitable.
    UnprofitableFusion { score_ns: i64 },
    /// A non-dataflow hazard (WAR/WAW/Alias/ObservableEffect) prevents safe horizontal merge.
    HazardDependency {
        producer: usize,
        consumer: usize,
        kind: DependencyEdgeKind,
    },
    /// Stage patterns are structurally incompatible for the requested rule.
    IncompatiblePattern {
        producer: StagePattern,
        consumer: StagePattern,
    },
    /// Rejected by the [`LoweringCompatibility`] structural geometry contract.
    LoweringIncompatible { detail: String },
}

/// A launch boundary inserted where structural fusion was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusionCut {
    pub producer: usize,
    pub consumer: usize,
    pub reason: FusionRejectReason,
    /// Hardware-scheduled boundary strategy chosen by [`evaluate_boundary_strategy`].
    pub strategy: BoundaryStrategy,
}

/// Finalized residency of a producer stage's output edge after fusion partitioning.
///
/// Explicitly distinguishes register-only internal forwarding from fan-out
/// outputs that must BOTH forward in registers to fused consumers AND publish
/// to global memory for unfused external siblings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputResidency {
    /// All consumers are fused inside the same launch; value stays in registers.
    RegisterOnly,
    /// Value resides in CTA shared memory inside the same launch.
    SharedOnly {
        smem_offset: u32,
        layout: LinearLayoutF2,
    },
    /// Producer has only external/unfused consumers; published to global memory.
    GlobalOnly(TensorId),
    /// Fan-out: producer has BOTH at least one fused consumer inside the same
    /// launch AND at least one unfused external consumer in another launch.
    /// Forwarded in registers to fused consumers while preserving `also_publish`
    /// for unfused siblings!
    FanOut {
        register_forwarded: bool,
        also_publish: ValueResidency,
    },
}

/// Per-output residency summary attached to a [`FusedLaunch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageOutputResidency {
    pub stage_idx: usize,
    pub val: ValId,
    pub residency: OutputResidency,
    pub fused_consumers: Vec<usize>,
    pub external_consumers: Vec<usize>,
}

/// One fused kernel launch produced by [`partition_and_fuse_stages`] or
/// [`partition_and_fuse_dag`].
#[derive(Clone, Debug, PartialEq)]
pub struct FusedLaunch {
    pub graph: ScheduledGraph,
    pub stage_indices: Vec<usize>,
    pub applied_rules: Vec<(usize, usize, FusionRule)>,
    /// Finalized per-output residencies distinguishing `RegisterOnly`,
    /// `GlobalOnly`, and `FanOut { register_forwarded, also_publish }`.
    pub output_residencies: Vec<StageOutputResidency>,
}

impl FusedLaunch {
    /// Look up the finalized [`OutputResidency`] for a given `(stage_idx, val)`.
    pub fn output_residency(&self, stage_idx: usize, val: ValId) -> Option<&StageOutputResidency> {
        self.output_residencies
            .iter()
            .find(|r| r.stage_idx == stage_idx && r.val == val)
    }
}

/// Fitted CTA thread ceiling and combined [`ResourceBudget`] admitted by
/// [`partition_and_fuse_dag_with_geometry`] for a single [`FusedLaunch`].
///
/// Single owner of fusion-time resource fitting: downstream launch geometry
/// selection MUST honor `block_threads` as an upper bound and `budget` as a
/// resource floor so a register-fitted merge (e.g. `512 -> 256` under
/// `dynamic_caching_union_tax`) can never be silently widened back past the
/// hardware register file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmittedLaunchGeometry {
    pub block_threads: u32,
    pub budget: ResourceBudget,
}

/// Distinct identity for an intermediate value tracked across [`StageDag`],
/// [`GroupLiveBoundary`], and [`DagScratchPlan`].
///
/// Strictly separates SSA values (`ValId`) from tensor-backed dependencies
/// (`TensorId`), eliminating sentinel `ValId(0)` invention and `ValId`-keyed
/// footprint overwrites by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum ScratchValueKey {
    Ssa(ValId),
    Tensor(TensorId),
}

impl ScratchValueKey {
    pub const fn ssa(self) -> Option<ValId> {
        match self {
            Self::Ssa(v) => Some(v),
            Self::Tensor(_) => None,
        }
    }

    pub const fn tensor(self) -> Option<TensorId> {
        match self {
            Self::Ssa(_) => None,
            Self::Tensor(t) => Some(t),
        }
    }

    const fn sort_key(self) -> (u8, u32) {
        match self {
            Self::Ssa(v) => (0, v.0),
            Self::Tensor(t) => (1, t.0),
        }
    }
}

impl Ord for ScratchValueKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_key().cmp(&other.sort_key())
    }
}

impl PartialOrd for ScratchValueKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl From<ValId> for ScratchValueKey {
    fn from(v: ValId) -> Self {
        Self::Ssa(v)
    }
}

impl From<TensorId> for ScratchValueKey {
    fn from(t: TensorId) -> Self {
        Self::Tensor(t)
    }
}

/// Exact, sorted, deduplicated value-liveness boundary of one fused launch
/// group, derived structurally from [`StageDag`] def-use sets and RAW edges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupLiveBoundary {
    /// Index of the [`FusedLaunch`] in the partition.
    pub launch_idx: usize,
    /// Stage indices belonging to this fused group (in topological order).
    pub stage_indices: Vec<usize>,
    /// Values read by stages in this group that are NOT produced by an earlier
    /// stage in the same group (sorted, deduplicated).
    pub live_ins: Vec<ScratchValueKey>,
    /// Values produced by stages in this group that escape to another group or
    /// are graph-external outputs (sorted, deduplicated). Internal-only values
    /// whose producer and all consumers reside in this group are excluded.
    pub live_outs: Vec<ScratchValueKey>,
    /// Values produced and consumed strictly inside this group (zero external
    /// consumers), eligible for on-chip (`Registers` / `Shared`) promotion
    /// (sorted, deduplicated).
    pub internal_vals: Vec<ScratchValueKey>,
}

/// Complete launch partition resulting from structural fusion analysis.
#[derive(Clone, Debug, PartialEq)]
pub struct FusedLaunchPlan {
    pub launches: Vec<FusedLaunch>,
    pub cuts: Vec<FusionCut>,
    /// Exact per-group `(live_ins, live_outs, internal_vals)` boundaries,
    /// aligned 1:1 with `launches`.
    pub group_boundaries: Vec<GroupLiveBoundary>,
}

impl FusedLaunchPlan {
    /// Return the explicit live-in/live-out boundary for `launch_idx`.
    pub fn boundary(&self, launch_idx: usize) -> Option<&GroupLiveBoundary> {
        self.group_boundaries.get(launch_idx)
    }
}

/// Return the explicit SSA [`ValId`] bound to `tid` on `stage_idx` (via
/// `ResultEdge { residency: ValueResidency::Global(tid) }` or an outgoing RAW
/// edge pairing `(Some(val), Some(tid))`), if any.
fn stage_ssa_bound_val_for_tensor(dag: &StageDag, stage_idx: usize, tid: TensorId) -> Option<ValId> {
    let ds = &dag.stages[stage_idx];
    if let Some(val) = ds.stage.node.outputs.iter().find_map(|o| match o.residency {
        ValueResidency::Global(t) if t == tid => Some(o.val),
        _ => None,
    }) {
        return Some(val);
    }
    dag.edges.iter().find_map(|e| {
        (e.kind == DependencyEdgeKind::Raw && e.from == stage_idx && e.tensor == Some(tid))
            .then_some(e.val)
            .flatten()
    })
}

/// All typed [`ScratchValueKey`]s (SSA values and unbound tensor outputs)
/// produced by `stage_idx` in `dag` (sorted, deduplicated).
pub fn stage_produced_keys(dag: &StageDag, stage_idx: usize) -> Vec<ScratchValueKey> {
    let ds = &dag.stages[stage_idx];
    let mut keys: Vec<ScratchValueKey> = ds
        .writes_vals
        .iter()
        .copied()
        .chain(ds.stage.node.outputs.iter().map(|o| o.val))
        .chain(
            dag.edges
                .iter()
                .filter(|e| e.kind == DependencyEdgeKind::Raw && e.from == stage_idx)
                .filter_map(|e| e.val),
        )
        .map(ScratchValueKey::Ssa)
        .collect();

    for tid in ds.writes_tensors.iter().copied().chain(
        dag.edges
            .iter()
            .filter(|e| e.kind == DependencyEdgeKind::Raw && e.from == stage_idx)
            .filter_map(|e| e.tensor),
    ) {
        if stage_ssa_bound_val_for_tensor(dag, stage_idx, tid).is_none() {
            keys.push(ScratchValueKey::Tensor(tid));
        }
    }

    keys.sort_unstable();
    keys.dedup();
    keys
}

/// All typed [`ScratchValueKey`]s (SSA values and unbound intermediate tensor
/// dependencies) consumed by `stage_idx` in `dag` (sorted, deduplicated).
pub fn stage_consumed_keys(dag: &StageDag, stage_idx: usize) -> Vec<ScratchValueKey> {
    let ds = &dag.stages[stage_idx];
    let mut keys: Vec<ScratchValueKey> = ds
        .reads_vals
        .iter()
        .copied()
        .chain(
            dag.edges
                .iter()
                .filter(|e| e.kind == DependencyEdgeKind::Raw && e.to == stage_idx)
                .filter_map(|e| e.val),
        )
        .map(ScratchValueKey::Ssa)
        .collect();

    for e in dag
        .edges
        .iter()
        .filter(|e| e.kind == DependencyEdgeKind::Raw && e.to == stage_idx)
    {
        if let Some(tid) = e.tensor {
            if let Some(bound_val) = e
                .val
                .or_else(|| stage_ssa_bound_val_for_tensor(dag, e.from, tid))
            {
                keys.push(ScratchValueKey::Ssa(bound_val));
            } else {
                keys.push(ScratchValueKey::Tensor(tid));
            }
        }
    }

    keys.sort_unstable();
    keys.dedup();
    keys
}

/// All SSA [`ValId`]s produced by `stage_idx` in `dag` (sorted, deduplicated).
pub fn stage_produced_vals(dag: &StageDag, stage_idx: usize) -> Vec<ValId> {
    stage_produced_keys(dag, stage_idx)
        .into_iter()
        .filter_map(ScratchValueKey::ssa)
        .collect()
}

/// All SSA [`ValId`]s read by `stage_idx` in `dag` (sorted, deduplicated).
pub fn stage_consumed_vals(dag: &StageDag, stage_idx: usize) -> Vec<ValId> {
    stage_consumed_keys(dag, stage_idx)
        .into_iter()
        .filter_map(ScratchValueKey::ssa)
        .collect()
}

/// Compute exact, sorted, deduplicated `(live_ins, live_outs, internal_vals)`
/// per [`FusedLaunch`] directly from [`StageDag`] def-use sets and RAW edges.
///
/// - For SSA values (`ScratchValueKey::Ssa`), a value read by a stage in launch
///   `L` that was NOT produced by an earlier stage in `L` belongs to `live_ins`.
/// - For mutable tensor scratch (`ScratchValueKey::Tensor`), an earlier write in
///   `L` may only be a partial overwrite and does NOT kill an incoming
///   cross-launch definition: if any producer stage in another launch can reach
///   the reading stage in `dag`, the tensor is included in `L`'s `live_ins`.
/// - A value produced by a stage in launch `L` that has at least one consumer
///   in `dag`, whose consumers ALL reside strictly later in `L` (and is not
///   marked [`OutputResidency::FanOut`]), belongs to `internal_vals` and is
///   excluded from `live_outs`.
/// - Every other value produced in `L` (consumed by another launch or a
///   graph-external sink with zero DAG consumers) belongs to `live_outs`.
pub fn compute_launch_live_boundaries(
    dag: &StageDag,
    launches: &[FusedLaunch],
) -> Vec<GroupLiveBoundary> {
    let n = dag.stages.len();
    let mut stage_to_launch = vec![usize::MAX; n];
    let mut stage_to_local = vec![usize::MAX; n];
    for (launch_idx, launch) in launches.iter().enumerate() {
        for (local_idx, &st_idx) in launch.stage_indices.iter().enumerate() {
            if st_idx < n {
                stage_to_launch[st_idx] = launch_idx;
                stage_to_local[st_idx] = local_idx;
            }
        }
    }

    let produced_per_stage: Vec<Vec<ScratchValueKey>> =
        (0..n).map(|s| stage_produced_keys(dag, s)).collect();
    let consumed_per_stage: Vec<Vec<ScratchValueKey>> =
        (0..n).map(|s| stage_consumed_keys(dag, s)).collect();

    // Map ScratchValueKey -> all producer stages in the DAG.
    let mut producers_by_key: HashMap<ScratchValueKey, Vec<usize>> = HashMap::new();
    for (st_idx, writes) in produced_per_stage.iter().enumerate() {
        for &key in writes {
            producers_by_key.entry(key).or_default().push(st_idx);
        }
    }

    // Map ScratchValueKey -> all consumer stages in the DAG.
    let mut consumers_by_key: HashMap<ScratchValueKey, Vec<usize>> = HashMap::new();
    for (st_idx, reads) in consumed_per_stage.iter().enumerate() {
        for &key in reads {
            consumers_by_key.entry(key).or_default().push(st_idx);
        }
    }

    let mut boundaries = Vec::with_capacity(launches.len());

    for (launch_idx, launch) in launches.iter().enumerate() {
        let fanout_keys: HashSet<ScratchValueKey> = launch
            .output_residencies
            .iter()
            .filter(|r| matches!(r.residency, OutputResidency::FanOut { .. }))
            .map(|r| ScratchValueKey::Ssa(r.val))
            .collect();

        let mut produced_so_far: HashSet<ScratchValueKey> = HashSet::new();
        for &(src, _, rule) in &launch.applied_rules {
            if rule == FusionRule::ScalarPreambleReplicate && src < n {
                for &key in &produced_per_stage[src] {
                    if matches!(key, ScratchValueKey::Ssa(_)) {
                        produced_so_far.insert(key);
                    }
                }
            }
        }
        let mut live_ins: Vec<ScratchValueKey> = Vec::new();
        let mut live_outs: Vec<ScratchValueKey> = Vec::new();
        let mut internal_vals: Vec<ScratchValueKey> = Vec::new();

        for (local_idx, &st_idx) in launch.stage_indices.iter().enumerate() {
            if st_idx >= n {
                continue;
            }
            for &key in &consumed_per_stage[st_idx] {
                let has_cross_launch_tensor_def = matches!(key, ScratchValueKey::Tensor(_))
                    && producers_by_key.get(&key).is_some_and(|producers| {
                        producers
                            .iter()
                            .any(|&p| stage_to_launch[p] != launch_idx && dag.can_reach(p, st_idx))
                    });
                if !produced_so_far.contains(&key) || has_cross_launch_tensor_def {
                    live_ins.push(key);
                }
            }
            for &key in &produced_per_stage[st_idx] {
                produced_so_far.insert(key);
                let consumers = consumers_by_key.get(&key).map(Vec::as_slice).unwrap_or(&[]);
                let all_internal = !consumers.is_empty()
                    && !fanout_keys.contains(&key)
                    && consumers.iter().all(|&c| {
                        (stage_to_launch[c] == launch_idx && stage_to_local[c] > local_idx)
                            || (matches!(key, ScratchValueKey::Ssa(_))
                                && stage_to_launch[c] < launches.len()
                                && launches[stage_to_launch[c]].applied_rules.iter().any(
                                    |&(src, _, rule)| {
                                        src == st_idx
                                            && rule == FusionRule::ScalarPreambleReplicate
                                    },
                                ))
                    });
                if all_internal {
                    internal_vals.push(key);
                } else {
                    live_outs.push(key);
                }
            }
        }

        live_ins.sort_unstable();
        live_ins.dedup();
        live_outs.sort_unstable();
        live_outs.dedup();
        internal_vals.sort_unstable();
        internal_vals.dedup();

        boundaries.push(GroupLiveBoundary {
            launch_idx,
            stage_indices: launch.stage_indices.clone(),
            live_ins,
            live_outs,
            internal_vals,
        });
    }

    boundaries
}

fn compute_stage_plan_boundaries(launches: &[FusedLaunch]) -> Vec<GroupLiveBoundary> {
    launches
        .iter()
        .enumerate()
        .map(|(launch_idx, launch)| {
            let mut live_outs: Vec<ScratchValueKey> = Vec::new();
            let mut internal_vals: Vec<ScratchValueKey> = Vec::new();
            for res in &launch.output_residencies {
                let key = ScratchValueKey::Ssa(res.val);
                if res.external_consumers.is_empty() && !res.fused_consumers.is_empty() {
                    internal_vals.push(key);
                } else {
                    live_outs.push(key);
                }
            }
            live_outs.sort_unstable();
            live_outs.dedup();
            internal_vals.sort_unstable();
            internal_vals.dedup();
            GroupLiveBoundary {
                launch_idx,
                stage_indices: launch.stage_indices.clone(),
                live_ins: Vec::new(),
                live_outs,
                internal_vals,
            }
        })
        .collect()
}

// ---- O(1) Reachability Bitset & Full Dependency StageDag ----

#[derive(Clone, Debug, PartialEq, Eq)]
struct ReachBitset {
    words: Vec<u64>,
}

impl ReachBitset {
    fn new(num_bits: usize) -> Self {
        Self {
            words: vec![0u64; num_bits.div_ceil(64).max(1)],
        }
    }

    #[inline]
    fn set(&mut self, bit: usize) {
        self.words[bit / 64] |= 1u64 << (bit % 64);
    }

    #[inline]
    fn clear(&mut self, bit: usize) {
        self.words[bit / 64] &= !(1u64 << (bit % 64));
    }

    #[inline]
    fn contains(&self, bit: usize) -> bool {
        (self.words[bit / 64] & (1u64 << (bit % 64))) != 0
    }

    #[inline]
    fn union_with(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    /// True iff `self & other` has any bit set outside `{excl_a, excl_b}`.
    /// Runs in O(words) — O(1) for graphs up to 64 stages per word.
    #[inline]
    fn intersects_excluding(&self, other: &Self, excl_a: usize, excl_b: usize) -> bool {
        for (word_idx, (&a, &b)) in self.words.iter().zip(other.words.iter()).enumerate() {
            let mut bits = a & b;
            if bits == 0 {
                continue;
            }
            if excl_a / 64 == word_idx {
                bits &= !(1u64 << (excl_a % 64));
            }
            if excl_b / 64 == word_idx {
                bits &= !(1u64 << (excl_b % 64));
            }
            if bits != 0 {
                return true;
            }
        }
        false
    }
}

/// Rich stage descriptor for full-DAG dependency analysis and priority fusion.
#[derive(Clone, Debug, PartialEq)]
pub struct DagStage {
    pub stage: FusionStage,
    pub pattern: StagePattern,
    pub reads_tensors: Vec<TensorId>,
    pub writes_tensors: Vec<TensorId>,
    pub reads_vals: Vec<ValId>,
    pub writes_vals: Vec<ValId>,
    /// Optional `(TensorId, StorageId)` bindings to detect storage aliasing
    /// hazards between distinct tensors sharing backing memory.
    pub storage_aliases: Vec<(TensorId, StorageId)>,
    /// True when this stage performs an observable side effect (atomic,
    /// host-visible write, or trap/check) that must preserve total order.
    pub has_observable_effect: bool,
    /// Estimated physical byte footprint per tensor touched by this stage
    /// (used by [`score_fusion`]).
    pub tensor_bytes: HashMap<TensorId, u64>,
    /// Estimated resource demand of this stage (checked by [`check_resource_budget`]).
    pub budget: ResourceBudget,
    /// Threads per CTA for this stage.
    pub block_threads: u32,
    /// Batch/row extent `M` (used to price prologue recomputation).
    pub batch_m: u32,
    /// Number of consumer CTAs that would redundantly execute an inlined prologue.
    pub consumer_cta_fanout: u32,
}

impl DagStage {
    /// Construct a [`DagStage`] from a [`FusionStage`] with conservative defaults.
    pub fn from_fusion_stage(stage: FusionStage, pattern: StagePattern) -> Self {
        Self {
            stage,
            pattern,
            reads_tensors: Vec::new(),
            writes_tensors: Vec::new(),
            reads_vals: Vec::new(),
            writes_vals: Vec::new(),
            storage_aliases: Vec::new(),
            has_observable_effect: false,
            tensor_bytes: HashMap::new(),
            budget: ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: None,
            },
            block_threads: 128,
            batch_m: 1,
            consumer_cta_fanout: 1,
        }
    }
}

/// Full stage dependency DAG retaining ALL RAW, WAR, WAW, Alias, and
/// ObservableEffect edges with O(1) transitive reachability bitsets.
#[derive(Clone, Debug, PartialEq)]
pub struct StageDag {
    pub stages: Vec<DagStage>,
    pub edges: Vec<DagEdge>,
    /// Caller-owned external tensors (`TensorRole != Scratch`) that must never
    /// have their `Global(tid)` publication demoted to `RegisterOnly` when all
    /// DAG consumers are fused into the producer launch.
    pub external_tensors: HashSet<TensorId>,
    reach_from: Vec<ReachBitset>,
    reach_to: Vec<ReachBitset>,
}

impl StageDag {
    /// Build a [`StageDag`] from topologically ordered [`DagStage`]s,
    /// automatically deriving ALL RAW, WAR, WAW, Alias, and ObservableEffect
    /// edges and precomputing O(1) reachability bitsets.
    pub fn from_stages(stages: Vec<DagStage>) -> Result<Self, String> {
        let n = stages.len();
        for (idx, ds) in stages.iter().enumerate() {
            for dep in stage_dependencies(&ds.stage.access) {
                if dep >= idx {
                    return Err(format!(
                        "stage {idx} references non-preceding producer stage {dep}"
                    ));
                }
            }
        }

        let mut edges: Vec<DagEdge> = Vec::new();
        let mut seen: HashSet<DagEdge> = HashSet::new();
        let mut push_edge = |edge: DagEdge| {
            if edge.from < edge.to && seen.insert(edge) {
                edges.push(edge);
            }
        };

        // Map TensorId -> StorageId across all stages for Alias edge detection.
        let mut tensor_storage: HashMap<TensorId, StorageId> = HashMap::new();
        for ds in &stages {
            for &(tid, sid) in &ds.storage_aliases {
                tensor_storage.insert(tid, sid);
            }
        }

        // 1. Explicit StageAccess dependencies -> RAW edges.
        for (idx, ds) in stages.iter().enumerate() {
            for dep in stage_dependencies(&ds.stage.access) {
                push_edge(DagEdge {
                    from: dep,
                    to: idx,
                    kind: DependencyEdgeKind::Raw,
                    tensor: None,
                    val: None,
                });
            }
        }

        // 2. Full pairwise RAW / WAR / WAW / Alias / ObservableEffect edges.
        // Retains ALL active producers (not just a single latest producer!).
        for u in 0..n {
            for v in (u + 1)..n {
                let su = &stages[u];
                let sv = &stages[v];

                // RAW over tensors
                for &tid in &su.writes_tensors {
                    if sv.reads_tensors.contains(&tid) {
                        push_edge(DagEdge {
                            from: u,
                            to: v,
                            kind: DependencyEdgeKind::Raw,
                            tensor: Some(tid),
                            val: None,
                        });
                    }
                }
                // RAW over SSA values (from explicit `writes_vals` and `node.outputs`)
                for vid in su
                    .writes_vals
                    .iter()
                    .copied()
                    .chain(su.stage.node.outputs.iter().map(|o| o.val))
                {
                    if sv.reads_vals.contains(&vid) {
                        push_edge(DagEdge {
                            from: u,
                            to: v,
                            kind: DependencyEdgeKind::Raw,
                            tensor: None,
                            val: Some(vid),
                        });
                    }
                }
                // WAR over tensors
                for &tid in &su.reads_tensors {
                    if sv.writes_tensors.contains(&tid) {
                        push_edge(DagEdge {
                            from: u,
                            to: v,
                            kind: DependencyEdgeKind::War,
                            tensor: Some(tid),
                            val: None,
                        });
                    }
                }
                // WAW over tensors
                for &tid in &su.writes_tensors {
                    if sv.writes_tensors.contains(&tid) {
                        push_edge(DagEdge {
                            from: u,
                            to: v,
                            kind: DependencyEdgeKind::Waw,
                            tensor: Some(tid),
                            val: None,
                        });
                    }
                }
                // Alias hazards: distinct tensors sharing a StorageId where at least one is written.
                for &tu in su.writes_tensors.iter().chain(su.reads_tensors.iter()) {
                    let Some(&sid_u) = tensor_storage.get(&tu) else {
                        continue;
                    };
                    let u_writes = su.writes_tensors.contains(&tu);
                    for &tv in sv.writes_tensors.iter().chain(sv.reads_tensors.iter()) {
                        if tu == tv {
                            continue;
                        }
                        let Some(&sid_v) = tensor_storage.get(&tv) else {
                            continue;
                        };
                        let v_writes = sv.writes_tensors.contains(&tv);
                        if sid_u == sid_v && (u_writes || v_writes) {
                            push_edge(DagEdge {
                                from: u,
                                to: v,
                                kind: DependencyEdgeKind::Alias,
                                tensor: Some(tu),
                                val: None,
                            });
                        }
                    }
                }
                // ObservableEffect ordering.
                if su.has_observable_effect && sv.has_observable_effect {
                    push_edge(DagEdge {
                        from: u,
                        to: v,
                        kind: DependencyEdgeKind::ObservableEffect,
                        tensor: None,
                        val: None,
                    });
                }
            }
        }

        let mut dag = Self {
            stages,
            edges,
            external_tensors: HashSet::new(),
            reach_from: vec![ReachBitset::new(n); n],
            reach_to: vec![ReachBitset::new(n); n],
        };
        dag.recompute_reachability();
        Ok(dag)
    }

    /// Record caller-owned external tensors (`TensorRole != Scratch`) on this DAG
    /// so `finalize_launch_residencies` preserves their `Global(tid)` publication
    /// alongside local register forwarding.
    pub fn with_external_tensors(mut self, external_tensors: HashSet<TensorId>) -> Self {
        self.external_tensors = external_tensors;
        self
    }

    /// Recompute O(1) transitive reachability bitsets from `self.edges`.
    pub fn recompute_reachability(&mut self) {
        let n = self.stages.len();
        self.reach_from = vec![ReachBitset::new(n); n];
        self.reach_to = vec![ReachBitset::new(n); n];

        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for e in &self.edges {
            if e.from < n && e.to < n && !adj[e.from].contains(&e.to) {
                adj[e.from].push(e.to);
            }
        }

        // Reverse topological pass (all edges satisfy from < to).
        for u in (0..n).rev() {
            for &v in &adj[u] {
                self.reach_from[u].set(v);
                let v_reach = self.reach_from[v].clone();
                self.reach_from[u].union_with(&v_reach);
            }
        }

        // Forward topological pass for `reach_to`.
        for u in 0..n {
            for &v in &adj[u] {
                self.reach_to[v].set(u);
                let u_reach = self.reach_to[u].clone();
                self.reach_to[v].union_with(&u_reach);
            }
        }
    }

    /// O(1) reachability query: is there a directed path `from ->+ to`?
    #[inline]
    pub fn can_reach(&self, from: usize, to: usize) -> bool {
        from < self.stages.len() && to < self.stages.len() && self.reach_from[from].contains(to)
    }

    /// O(1) cycle-freedom check: would merging stages `a` and `b` create a
    /// cycle through some intermediate unfused stage `w`?
    ///
    /// For example, in `A -> B -> C` with `B` unfused, `reach_from[A]` contains
    /// `B` and `reach_to[C]` contains `B`, so merging `A` and `C` returns `true`.
    #[inline]
    pub fn would_fusion_create_cycle(&self, a: usize, b: usize) -> bool {
        if a == b || a >= self.stages.len() || b >= self.stages.len() {
            return false;
        }
        self.reach_from[a].intersects_excluding(&self.reach_to[b], a, b)
            || self.reach_from[b].intersects_excluding(&self.reach_to[a], a, b)
    }

    /// Return all edges of a given [`DependencyEdgeKind`].
    pub fn edges_of_kind(&self, kind: DependencyEdgeKind) -> Vec<DagEdge> {
        self.edges.iter().copied().filter(|e| e.kind == kind).collect()
    }

    /// Return all direct RAW producers of `stage_idx`.
    pub fn raw_producers(&self, stage_idx: usize) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .edges
            .iter()
            .filter(|e| e.kind == DependencyEdgeKind::Raw && e.to == stage_idx)
            .map(|e| e.from)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Return all direct RAW consumers of `stage_idx`.
    pub fn raw_consumers(&self, stage_idx: usize) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .edges
            .iter()
            .filter(|e| e.kind == DependencyEdgeKind::Raw && e.from == stage_idx)
            .map(|e| e.to)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

// ---- Analytical Fusion Cost Model (`score_fusion`) ----

/// Hardware-calibrated cost model for ranking fusion candidates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionCostModel {
    /// Per-launch kernel dispatch overhead `tau` in microseconds.
    pub launch_overhead_us: f64,
    /// Sustained device DRAM bandwidth `B_0` in GB/s.
    pub dram_bw_gb_s: f64,
    /// Whether register allocation bills the static union across disjoint live
    /// ranges (e.g. Metal Dynamic Caching).
    pub dynamic_caching_union_tax: bool,
}

impl FusionCostModel {
    pub fn from_physics(physics: &TargetPhysics) -> Self {
        Self {
            launch_overhead_us: physics.launch_overhead_us,
            dram_bw_gb_s: physics.stream_bw_gb_s.max(1.0),
            dynamic_caching_union_tax: physics.dynamic_caching_union_tax,
        }
    }
}

/// Inputs to [`score_fusion`] for a candidate merge between two groups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionScoreInput {
    pub rule: FusionRule,
    /// Physical bytes of scratch intermediate eliminated (saves 2x: write + read).
    pub eliminated_scratch_bytes: u64,
    /// Physical bytes of shared input tensor reused by horizontal siblings (saves 1x read).
    pub shared_input_bytes: u64,
    /// Batch size `M` of the consumer (for prologue recomputation pricing).
    pub batch_m: u32,
    /// Number of consumer CTAs that would redundantly compute an inlined prologue.
    pub consumer_cta_fanout: u32,
    /// Physical occupancy time penalty `delta_t_occ` in microseconds derived
    /// from Little's Law memory-level parallelism (`eta_mlp(before) -> eta_mlp(after)`).
    pub occupancy_penalty_us: f64,
}

/// Breakdown returned by [`score_fusion`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FusionScore {
    pub saved_launch_us: f64,
    pub saved_scratch_dram_us: f64,
    pub shared_input_reuse_us: f64,
    pub recompute_penalty_us: f64,
    pub occupancy_penalty_us: f64,
    pub net_score_us: f64,
}

impl FusionScore {
    pub fn is_profitable(&self) -> bool {
        self.net_score_us > 0.0
    }
}

/// Analytical fusion profitability score (microseconds saved):
///
/// `score = tau + 2 * bytes(eliminated_scratch) / B_0 + bytes(shared_input) / B_0
///          - delta_t_recompute - delta_t_occ`
pub fn score_fusion(input: &FusionScoreInput, model: &FusionCostModel) -> FusionScore {
    // GB/s = 1e9 B/s = 1e3 B/us.
    let bytes_per_us = (model.dram_bw_gb_s.max(1.0)) * 1_000.0;
    let saved_launch_us = model.launch_overhead_us.max(0.0);
    let saved_scratch_dram_us = (2.0 * input.eliminated_scratch_bytes as f64) / bytes_per_us;
    let shared_input_reuse_us = (input.shared_input_bytes as f64) / bytes_per_us;

    // Prologue recomputation penalty when multiple consumer CTAs redundantly
    // compute an inlined prologue: `(consumer_cta_fanout - 1) * T_prologue_us`
    // (`eliminated_scratch_bytes` already scales proportionally with `batch_m`).
    let recompute_penalty_us = if input.rule == FusionRule::PrologueInline {
        let extra_fanout = input.consumer_cta_fanout.saturating_sub(1) as f64;
        let prologue_io_us = (input.eliminated_scratch_bytes as f64) / bytes_per_us;
        prologue_io_us * extra_fanout
    } else {
        0.0
    };

    // First-principles occupancy time delta (`delta_t_occ` in us) computed by
    // pricing stage A and stage B separately (`T(A, occ_A) + T(B, occ_B)` vs
    // `T(A+B, occ_merged)`).
    let occupancy_penalty_us = input.occupancy_penalty_us;

    let net_score_us = saved_launch_us + saved_scratch_dram_us + shared_input_reuse_us
        - recompute_penalty_us
        - occupancy_penalty_us;

    FusionScore {
        saved_launch_us,
        saved_scratch_dram_us,
        shared_input_reuse_us,
        recompute_penalty_us,
        occupancy_penalty_us,
        net_score_us,
    }
}

fn mappings_compatible(a: ExecutionMapping, b: ExecutionMapping) -> bool {
    matches!(
        (a, b),
        (ExecutionMapping::GpuSimt { .. }, ExecutionMapping::GpuSimt { .. })
            | (ExecutionMapping::CpuSimd { .. }, ExecutionMapping::CpuSimd { .. })
    )
}

/// Returns true when a scheduled stage requires a 1D row-per-CTA grid (`ctaid.x = row`)
/// and therefore cannot legally fuse after a 2D element-per-CTA `Contract` (`[N, M, 1]`).
fn stage_requires_row_grid(stage: &FusionStage, strict_scatter_axes: bool) -> bool {
    match &stage.node.kind {
        crate::ScheduledNodeKind::PartitionedReduce { .. } => true,
        crate::ScheduledNodeKind::ExactOrderedParallelOut {
            parallel_output_axes,
            ..
        } => {
            if strict_scatter_axes {
                parallel_output_axes.len() != 2
            } else {
                parallel_output_axes.len() == 1
                    && !matches!(stage.access, StageAccess::DisjointScatter { .. })
            }
        }
        _ => false,
    }
}

/// Check whether `consumer` may legally fuse with `producer` under the
/// structural rules and the `split_k > 1` anti-fusion cut.
pub fn check_fusion_admission(
    producer_idx: usize,
    producer: &FusionStage,
    consumer: &FusionStage,
    existing_buffer_slices: &[(u32, TileSlice)],
) -> Result<FusionRule, FusionRejectReason> {
    if !mappings_compatible(producer.node.mapping, consumer.node.mapping) {
        return Err(FusionRejectReason::IncompatibleMapping);
    }

    // Anti-fusion cut: `Contract` executes on a 2D `(ctaid.x = col, ctaid.y = row)`
    // grid where each CTA produces a single `(row, col)` element. A 2-axis pointwise
    // epilogue (`ExactOrderedParallelOut` with 2 parallel axes, e.g. `linear_bias`)
    // maps cleanly onto `contract_consumer_grid`, whereas a row-wide `PartitionedReduce`
    // or 1-axis `ExactOrderedParallelOut` requires all columns of a row in one CTA
    // and cannot legally fuse into a `Contract` launch.
    let producer_is_contract =
        matches!(producer.node.kind, crate::ScheduledNodeKind::Contract { .. });
    if producer_is_contract && stage_requires_row_grid(consumer, false) {
        return Err(FusionRejectReason::IncompatibleMapping);
    }

    // Anti-fusion cut: NEVER fuse any post-contraction consumer across a
    // `split_k > 1` reduction boundary before the partial merge completes.
    let split_k = producer.effective_split_k();
    if split_k > 1 {
        return Err(FusionRejectReason::SplitKReductionBoundary {
            producer: producer_idx,
            split_k,
        });
    }

    let tile_extent = producer.output_tile_extent;

    match &consumer.access {
        StageAccess::Root | StageAccess::PartialMerge { .. } => {
            Err(FusionRejectReason::SplitKReductionBoundary {
                producer: producer_idx,
                split_k: split_k.max(2),
            })
        }
        StageAccess::TileContainedReduction {
            reduction_extent,
            slice,
            ..
        } => {
            let effective_extent = if let Some(s) = slice {
                if !s.contained_in(tile_extent) {
                    return Err(FusionRejectReason::SliceOutOfTileBounds {
                        slice: *s,
                        tile_extent,
                    });
                }
                s.len
            } else {
                tile_extent
            };
            if *reduction_extent == 0 || *reduction_extent > effective_extent {
                return Err(FusionRejectReason::ReductionExceedsTile {
                    reduction_extent: *reduction_extent,
                    tile_extent: effective_extent,
                });
            }
            Ok(FusionRule::TileContainedReduction)
        }
        StageAccess::IntraTilePermutation {
            permutation, slice, ..
        } => {
            let effective_extent = if let Some(s) = slice {
                if !s.contained_in(tile_extent) {
                    return Err(FusionRejectReason::SliceOutOfTileBounds {
                        slice: *s,
                        tile_extent,
                    });
                }
                s.len
            } else {
                tile_extent
            };
            permutation
                .validate_within(effective_extent)
                .map_err(|detail| FusionRejectReason::InvalidIntraTilePermutation { detail })?;
            Ok(FusionRule::IntraTilePermutation)
        }
        StageAccess::DisjointSlice {
            buffer_id, slice, ..
        } => {
            if !slice.contained_in(tile_extent) {
                return Err(FusionRejectReason::SliceOutOfTileBounds {
                    slice: *slice,
                    tile_extent,
                });
            }
            for &(buf, existing) in existing_buffer_slices {
                if buf == *buffer_id && !existing.is_disjoint_from(slice) {
                    return Err(FusionRejectReason::OverlappingTileSlices {
                        buffer_id: *buffer_id,
                        existing,
                        candidate: *slice,
                    });
                }
            }
            Ok(FusionRule::DisjointSliceMerge)
        }
        StageAccess::DisjointScatter { disjointness, .. } => match disjointness {
            ScatterDisjointness::ProvenDisjoint { injective_axes }
                if !injective_axes.is_empty() =>
            {
                Ok(FusionRule::DisjointScatterWrite)
            }
            ScatterDisjointness::ProvenDisjoint { .. } | ScatterDisjointness::MayAlias => {
                Err(FusionRejectReason::AliasingScatterWrite)
            }
        },
        StageAccess::FixedPointMicroLoop { spec, .. } => {
            let elems = spec.matrix_elems();
            let max_allowed = tile_extent.min(MAX_MICRO_LOOP_ELEMS);
            if spec.iterations == 0 || elems == 0 || elems > max_allowed {
                return Err(FusionRejectReason::MicroLoopExceedsResidency {
                    matrix_elems: elems,
                    max_elems: max_allowed,
                });
            }
            Ok(FusionRule::FixedPointMicroLoop)
        }
        StageAccess::PrologueInline { slice, .. } => {
            if let Some(s) = slice {
                if !s.contained_in(tile_extent) {
                    return Err(FusionRejectReason::SliceOutOfTileBounds {
                        slice: *s,
                        tile_extent,
                    });
                }
            }
            if consumer.effective_split_k() > 1 {
                return Err(FusionRejectReason::SplitKReductionBoundary {
                    producer: producer_idx,
                    split_k: consumer.effective_split_k(),
                });
            }
            Ok(FusionRule::PrologueInline)
        }
        StageAccess::HorizontalSibling { .. } => {
            if consumer.effective_split_k() > 1 {
                return Err(FusionRejectReason::SplitKReductionBoundary {
                    producer: producer_idx,
                    split_k: consumer.effective_split_k(),
                });
            }
            Ok(FusionRule::HorizontalSiblingMerge)
        }
    }
}

fn edge_matches_dag_raw(val: ValId, residency: &ValueResidency, dag_edge: &DagEdge) -> bool {
    if dag_edge.val == Some(val) {
        return true;
    }
    if let ValueResidency::Global(tid) = residency {
        if dag_edge.tensor == Some(*tid) {
            return true;
        }
    }
    false
}

/// Determine whether consumer stage `c_stage` consumes the specific output
/// `(val, residency)` of `prod_stage_idx`.
///
/// When `dag` has typed RAW edges (`val: Some(_)` or `tensor: Some(_)`) from
/// `prod_stage_idx` to `c_stage` that match at least one of the producer's
/// outputs, residency is resolved strictly per-output (`ValId` / `TensorId`) so
/// distinct outputs of a multi-result producer are never conflated. Only when
/// no typed RAW edge identifies a specific output (e.g. untyped `StageAccess`
/// edges or `dag == None`) does it fall back conservatively to stage-level.
fn stage_consumes_output_edge(
    dag: Option<&StageDag>,
    prod_stage_idx: usize,
    c_stage: usize,
    val: ValId,
    residency: &ValueResidency,
    all_outputs: &[(ValId, ValueResidency)],
) -> bool {
    let Some(dag) = dag else {
        return true;
    };

    let mut has_typed_edge = false;
    let mut matches_this_edge = false;
    let mut matches_any_output = false;

    for e in &dag.edges {
        if e.kind == DependencyEdgeKind::Raw
            && e.from == prod_stage_idx
            && e.to == c_stage
            && (e.val.is_some() || e.tensor.is_some())
        {
            has_typed_edge = true;
            if edge_matches_dag_raw(val, residency, e) {
                matches_this_edge = true;
            }
            if all_outputs
                .iter()
                .any(|(out_val, out_res)| edge_matches_dag_raw(*out_val, out_res, e))
            {
                matches_any_output = true;
            }
        }
    }

    if has_typed_edge && matches_any_output {
        matches_this_edge
    } else {
        true
    }
}

/// Single-owner finalization of output residencies across all launches.
///
/// Resolves consumers **independently per output (`ValId`)**:
/// - A result with ONLY fused consumers in this launch is promoted to `Register`.
/// - A result with ONLY external unfused consumers preserves its publication
///   residency (e.g. `Global(tid)`) without spurious register forwarding.
/// - A result with BOTH fused AND external consumers (Astra Boundary #2)
///   preserves `Global(tid)` publication alongside `Register` forwarding and
///   records [`OutputResidency::FanOut`].
fn finalize_launch_residencies(
    launches: &mut [FusedLaunch],
    stage_to_launch: &[usize],
    consumers_by_stage: &[Vec<usize>],
    dag: Option<&StageDag>,
) {
    for (launch_idx, launch) in launches.iter_mut().enumerate() {
        let stage_to_local: HashMap<usize, usize> = launch
            .stage_indices
            .iter()
            .enumerate()
            .map(|(local, &st_idx)| (st_idx, local))
            .collect();

        let mut output_residencies: Vec<StageOutputResidency> = Vec::new();

        for (local_prod, &prod_stage_idx) in launch.stage_indices.iter().enumerate() {
            let all_consumers = &consumers_by_stage[prod_stage_idx];
            let original_edges = std::mem::take(&mut launch.graph.nodes[local_prod].outputs);
            let output_sigs: Vec<(ValId, ValueResidency)> = original_edges
                .iter()
                .map(|e| (e.val, e.residency.clone()))
                .collect();
            let mut finalized_edges: Vec<ResultEdge> = Vec::with_capacity(original_edges.len() * 2);

            for edge in original_edges {
                let mut fused_local_consumers: Vec<usize> = Vec::new();
                let mut fused_stage_consumers: Vec<usize> = Vec::new();
                let mut external_stage_consumers: Vec<usize> = Vec::new();

                for &c_stage in all_consumers {
                    if !stage_consumes_output_edge(
                        dag,
                        prod_stage_idx,
                        c_stage,
                        edge.val,
                        &edge.residency,
                        &output_sigs,
                    ) {
                        continue;
                    }
                    if stage_to_launch[c_stage] == launch_idx {
                        if let Some(&local_c) = stage_to_local.get(&c_stage) {
                            if !fused_local_consumers.contains(&local_c) {
                                fused_local_consumers.push(local_c);
                            }
                        }
                        if !fused_stage_consumers.contains(&c_stage) {
                            fused_stage_consumers.push(c_stage);
                        }
                    } else if !external_stage_consumers.contains(&c_stage) {
                        external_stage_consumers.push(c_stage);
                    }
                }

                let must_publish_external_tensor = matches!(
                    &edge.residency,
                    ValueResidency::Global(tid)
                        if dag.is_some_and(|d| d.external_tensors.contains(tid))
                );

                if fused_local_consumers.is_empty() {
                    // No fused consumers in this launch: preserve original residency untouched.
                    let summary_res = match &edge.residency {
                        ValueResidency::Register => OutputResidency::RegisterOnly,
                        ValueResidency::Shared {
                            smem_offset,
                            layout,
                        } => OutputResidency::SharedOnly {
                            smem_offset: *smem_offset,
                            layout: layout.clone(),
                        },
                        ValueResidency::Global(tid) => OutputResidency::GlobalOnly(*tid),
                    };
                    output_residencies.push(StageOutputResidency {
                        stage_idx: prod_stage_idx,
                        val: edge.val,
                        residency: summary_res,
                        fused_consumers: Vec::new(),
                        external_consumers: external_stage_consumers.clone(),
                    });
                    finalized_edges.push(edge);
                } else if external_stage_consumers.is_empty() && !must_publish_external_tensor {
                    // ALL consumers are fused inside this launch: promote to Register!
                    let mut consumers = edge.consumers;
                    for &lc in &fused_local_consumers {
                        if !consumers.contains(&lc) {
                            consumers.push(lc);
                        }
                    }
                    output_residencies.push(StageOutputResidency {
                        stage_idx: prod_stage_idx,
                        val: edge.val,
                        residency: OutputResidency::RegisterOnly,
                        fused_consumers: fused_stage_consumers.clone(),
                        external_consumers: Vec::new(),
                    });
                    finalized_edges.push(ResultEdge {
                        val: edge.val,
                        residency: ValueResidency::Register,
                        consumers,
                    });
                } else {
                    // FAN-OUT (Astra Boundary #2): producer has BOTH fused consumer(s) AND
                    // unfused external sibling(s)! Forward in registers to fused consumers
                    // AND preserve publication (e.g. Global(tid)) for external consumers.
                    let also_publish = edge.residency.clone();
                    let mut reg_consumers = edge.consumers.clone();
                    for &lc in &fused_local_consumers {
                        if !reg_consumers.contains(&lc) {
                            reg_consumers.push(lc);
                        }
                    }
                    output_residencies.push(StageOutputResidency {
                        stage_idx: prod_stage_idx,
                        val: edge.val,
                        residency: OutputResidency::FanOut {
                            register_forwarded: true,
                            also_publish: also_publish.clone(),
                        },
                        fused_consumers: fused_stage_consumers.clone(),
                        external_consumers: external_stage_consumers.clone(),
                    });
                    // 1. Register-forwarded edge for fused consumers in this launch.
                    finalized_edges.push(ResultEdge {
                        val: edge.val,
                        residency: ValueResidency::Register,
                        consumers: reg_consumers,
                    });
                    // 2. Preserved publication edge for unfused external consumers.
                    if !matches!(also_publish, ValueResidency::Register) {
                        finalized_edges.push(ResultEdge {
                            val: edge.val,
                            residency: also_publish,
                            consumers: Vec::new(),
                        });
                    }
                }
            }

            launch.graph.nodes[local_prod].outputs = finalized_edges;
        }

        launch.output_residencies = output_residencies;
    }
}

/// Partition a topologically ordered list of [`FusionStage`]s into the minimal
/// number of fused [`ScheduledGraph`] launches permitted by the structural
/// fusion rules and the `split_k > 1` anti-fusion cut.
///
/// For every producer->consumer pair fused into the same launch, internal
/// `ResultEdge`s whose consumers are ALL fused are promoted to
/// `ValueResidency::Register`. Producer outputs with fan-out to BOTH a fused
/// consumer AND an unfused external consumer preserve their `Global(tid)`
/// publication alongside `Register` forwarding ([`OutputResidency::FanOut`]).
pub fn partition_and_fuse_stages(stages: &[FusionStage]) -> Result<FusedLaunchPlan, String> {
    if stages.is_empty() {
        return Ok(FusedLaunchPlan {
            launches: Vec::new(),
            cuts: Vec::new(),
            group_boundaries: Vec::new(),
        });
    }

    // Validate topological ordering: every referenced producer index must be < stage_idx.
    let mut consumers_by_stage: Vec<Vec<usize>> = vec![Vec::new(); stages.len()];
    for (idx, st) in stages.iter().enumerate() {
        for dep in stage_dependencies(&st.access) {
            if dep >= idx {
                return Err(format!(
                    "stage {idx} references non-preceding producer stage {dep}"
                ));
            }
            if !consumers_by_stage[dep].contains(&idx) {
                consumers_by_stage[dep].push(idx);
            }
        }
    }

    let mut launches: Vec<FusedLaunch> = Vec::new();
    let mut cuts: Vec<FusionCut> = Vec::new();
    let mut stage_to_launch: Vec<usize> = Vec::with_capacity(stages.len());
    // Per-launch recorded `(buffer_id, TileSlice)` claims for DisjointSliceMerge checks.
    let mut launch_slices: Vec<Vec<(u32, TileSlice)>> = Vec::new();

    for (idx, stage) in stages.iter().enumerate() {
        let deps = stage_dependencies(&stage.access);

        // Determine if this stage can fuse into the latest launch.
        let mut can_fuse_into: Option<(usize, Vec<(usize, usize, FusionRule)>)> = None;
        let mut reject_record: Option<FusionCut> = None;

        if !launches.is_empty() {
            let cur_launch_idx = launches.len() - 1;
            let cur_launch = &launches[cur_launch_idx];
            let cur_slices = &launch_slices[cur_launch_idx];

            // Dependencies from earlier launches are already materialized in Global memory.
            let in_cur_deps: Vec<usize> = deps
                .iter()
                .copied()
                .filter(|&d| stage_to_launch[d] == cur_launch_idx)
                .collect();

            let cur_has_contract = cur_launch
                .graph
                .nodes
                .iter()
                .any(|n| matches!(n.kind, crate::ScheduledNodeKind::Contract { .. }));
            let stage_is_contract =
                matches!(stage.node.kind, crate::ScheduledNodeKind::Contract { .. });
            let cur_has_non_contract = cur_launch
                .graph
                .nodes
                .iter()
                .any(|n| !matches!(n.kind, crate::ScheduledNodeKind::Contract { .. }));
            if stage_is_contract && cur_has_non_contract {
                // A 2D `[N, M, 1]` `Contract` launch reads across K/S from Global
                // memory and cannot share a launch with an upstream non-Contract
                // producer (different grid, no cross-CTA barrier). Start a clean
                // launch boundary for the contraction.
            } else if cur_has_contract && stage_requires_row_grid(stage, true) {
                if let Some(&p_idx) = cur_launch.stage_indices.last() {
                    reject_record = Some(FusionCut {
                        producer: p_idx,
                        consumer: idx,
                        reason: FusionRejectReason::IncompatibleMapping,
                        strategy: BoundaryStrategy::HardwareDagSplit,
                    });
                }
            } else {
                match &stage.access {
                StageAccess::Root => {
                    // Explicit Root starts a new launch.
                }
                StageAccess::PartialMerge { producer } => {
                    if stage_to_launch[*producer] == cur_launch_idx {
                        let sk = stages[*producer].effective_split_k();
                        if sk > 1 {
                            reject_record = Some(FusionCut {
                                producer: *producer,
                                consumer: idx,
                                reason: FusionRejectReason::SplitKReductionBoundary {
                                    producer: *producer,
                                    split_k: sk,
                                },
                                strategy: BoundaryStrategy::HardwareDagSplit,
                            });
                        } else if mappings_compatible(
                            stages[*producer].node.mapping,
                            stage.node.mapping,
                        ) {
                            can_fuse_into = Some((
                                cur_launch_idx,
                                vec![(*producer, idx, FusionRule::TileContainedReduction)],
                            ));
                        } else {
                            reject_record = Some(FusionCut {
                                producer: *producer,
                                consumer: idx,
                                reason: FusionRejectReason::IncompatibleMapping,
                                strategy: BoundaryStrategy::HardwareDagSplit,
                            });
                        }
                    }
                }
                StageAccess::DisjointSlice { producer, .. } => {
                    let anchor = producer
                        .filter(|&p| stage_to_launch[p] == cur_launch_idx)
                        .or_else(|| cur_launch.stage_indices.first().copied());
                    if let Some(p_idx) = anchor {
                        match check_fusion_admission(p_idx, &stages[p_idx], stage, cur_slices) {
                            Ok(rule) => {
                                can_fuse_into = Some((cur_launch_idx, vec![(p_idx, idx, rule)]));
                            }
                            Err(reason) => {
                                if producer.is_some()
                                    || matches!(
                                        reason,
                                        FusionRejectReason::OverlappingTileSlices { .. }
                                            | FusionRejectReason::SplitKReductionBoundary { .. }
                                    )
                                {
                                    reject_record = Some(FusionCut {
                                        producer: p_idx,
                                        consumer: idx,
                                        reason,
                                        strategy: BoundaryStrategy::HardwareDagSplit,
                                    });
                                }
                            }
                        }
                    }
                }
                StageAccess::HorizontalSibling { sibling, .. } => {
                    if stage_to_launch[*sibling] == cur_launch_idx {
                        match check_fusion_admission(*sibling, &stages[*sibling], stage, cur_slices)
                        {
                            Ok(rule) => {
                                can_fuse_into = Some((cur_launch_idx, vec![(*sibling, idx, rule)]));
                            }
                            Err(reason) => {
                                reject_record = Some(FusionCut {
                                    producer: *sibling,
                                    consumer: idx,
                                    reason,
                                    strategy: BoundaryStrategy::HardwareDagSplit,
                                });
                            }
                        }
                    }
                }
                StageAccess::TileContainedReduction { .. }
                | StageAccess::IntraTilePermutation { .. }
                | StageAccess::DisjointScatter { .. }
                | StageAccess::FixedPointMicroLoop { .. }
                | StageAccess::PrologueInline { .. } => {
                    if !in_cur_deps.is_empty() {
                        let mut rules = Vec::with_capacity(in_cur_deps.len());
                        let mut failed: Option<(usize, FusionRejectReason)> = None;
                        for &p_idx in &in_cur_deps {
                            match check_fusion_admission(p_idx, &stages[p_idx], stage, cur_slices) {
                                Ok(rule) => rules.push((p_idx, idx, rule)),
                                Err(reason) => {
                                    failed = Some((p_idx, reason));
                                    break;
                                }
                            }
                        }
                        if let Some((p_idx, reason)) = failed {
                            reject_record = Some(FusionCut {
                                producer: p_idx,
                                consumer: idx,
                                reason,
                                strategy: BoundaryStrategy::HardwareDagSplit,
                            });
                        } else {
                            can_fuse_into = Some((cur_launch_idx, rules));
                        }
                    }
                }
                }
            }
        }

        if let Some((launch_idx, rules)) = can_fuse_into {
            let launch = &mut launches[launch_idx];
            launch.graph.nodes.push(stage.node.clone());
            launch.stage_indices.push(idx);
            launch.applied_rules.extend(rules);
            if let StageAccess::DisjointSlice {
                buffer_id, slice, ..
            } = stage.access
            {
                launch_slices[launch_idx].push((buffer_id, slice));
            }
            stage_to_launch.push(launch_idx);
        } else {
            if let Some(cut) = reject_record {
                cuts.push(cut);
            }
            let new_launch_idx = launches.len();
            launches.push(FusedLaunch {
                graph: ScheduledGraph {
                    nodes: vec![stage.node.clone()],
                },
                stage_indices: vec![idx],
                applied_rules: Vec::new(),
                output_residencies: Vec::new(),
            });
            let mut slices = Vec::new();
            if let StageAccess::DisjointSlice {
                buffer_id, slice, ..
            } = stage.access
            {
                slices.push((buffer_id, slice));
            }
            launch_slices.push(slices);
            stage_to_launch.push(new_launch_idx);
        }
    }

    finalize_launch_residencies(&mut launches, &stage_to_launch, &consumers_by_stage, None);
    let group_boundaries = compute_stage_plan_boundaries(&launches);

    Ok(FusedLaunchPlan {
        launches,
        cuts,
        group_boundaries,
    })
}

// ---- Priority Multi-Output DAG Fusion (`partition_and_fuse_dag`) ----

#[derive(Clone, Debug)]
struct FusionGroup {
    alive: bool,
    members: Vec<usize>,
    /// Independent horizontal contraction CTA segments within this group.
    /// Each segment's stages execute in the same CTA (deduplicating shared
    /// tensor reads within the segment), while distinct segments execute in
    /// independent CTAs and each independently reads its input activations.
    segments: Vec<Vec<usize>>,
    applied_rules: Vec<(usize, usize, FusionRule)>,
    budget: ResourceBudget,
    reg_breakdown: RegisterBreakdown,
    block_threads: u32,
    mapping: ExecutionMapping,
    max_split_k: u32,
    slices: Vec<(u32, TileSlice)>,
    reads_tensors: Vec<TensorId>,
    writes_tensors: Vec<TensorId>,
    has_contraction: bool,
    has_grid_boundary: bool,
    dominant_pattern: StagePattern,
}

#[derive(Clone, Debug)]
struct MergeCandidate {
    /// True when the merge internalizes at least one non-preamble SSA `ValId`
    /// RAW edge (which cannot legally cross a launch boundary without per-lane
    /// privatization). Ranked ahead of optional tensor-only merges so greedy
    /// tensor fusion can never hijack a consumer and block a mandatory SSA edge
    /// with `CycleCreated`.
    has_mandatory_val_raw: bool,
    score_ns: i64,
    g1: usize,
    g2: usize,
    rep_from: usize,
    rep_to: usize,
    rule: FusionRule,
    merged_budget: ResourceBudget,
    merged_reg_breakdown: RegisterBreakdown,
    merged_threads: u32,
}

impl PartialEq for MergeCandidate {
    fn eq(&self, other: &Self) -> bool {
        self.has_mandatory_val_raw == other.has_mandatory_val_raw
            && self.score_ns == other.score_ns
            && self.g1 == other.g1
            && self.g2 == other.g2
    }
}
impl Eq for MergeCandidate {}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.has_mandatory_val_raw
            .cmp(&other.has_mandatory_val_raw)
            .then_with(|| self.score_ns.cmp(&other.score_ns))
            .then_with(|| other.g1.cmp(&self.g1))
            .then_with(|| other.g2.cmp(&self.g2))
    }
}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Evaluate the pre-grid inter-launch [`BoundaryStrategy`] candidate for a
/// cross-launch cut `(producer -> consumer)` (`~/knowledge/inference/fusion.md`
/// & Astra `mt2nvd`).
///
/// A [`FusionCut`] always separates two distinct launches, so this function
/// NEVER emits a single-launch wait-free fuse and NEVER pretends to verify
/// post-grid wave occupancy from pre-grid estimates:
/// - [`BoundaryStrategy::HardwareDagSplit`] is always the legal baseline.
/// - [`BoundaryStrategy::LastArriverReduceCandidate`] marks a `split_k > 1`
///   partial-merge cut whose pre-grid register estimate fits under the hardware
///   knee (must be finalized via [`finalize_cut_boundary`]).
/// - [`BoundaryStrategy::PdlCandidate`] marks a cut on a PDL-capable target
///   (`has_pdl && num_sms > 0`) for post-grid wave-safety verification via
///   [`finalize_cut_boundary`] once actual producer grid CTAs and occupancy
///   are solved.
pub fn evaluate_boundary_strategy(
    dag: &StageDag,
    producer: usize,
    consumer: usize,
    target: &TargetContext,
    cost_model: &FusionCostModel,
    physics: &TargetPhysics,
) -> BoundaryStrategy {
    let prod = &dag.stages[producer];
    let cons = &dag.stages[consumer];

    // Trailing split-K reduction merge: mark as pre-grid last-arriver candidate
    // when pre-grid register union stays within the hardware knee.
    let is_split_k_merge = prod.stage.effective_split_k() > 1
        && matches!(
            cons.stage.access,
            StageAccess::PartialMerge { .. } | StageAccess::TileContainedReduction { .. }
        );
    if is_split_k_merge {
        let prod_rb = stage_register_breakdown(prod, target);
        let cons_rb = stage_register_breakdown(cons, target);
        let union_regs = prod_rb
            .combine(cons_rb, cost_model.dynamic_caching_union_tax, false)
            .total();
        if union_regs <= target.max_regs_per_thread {
            let union_budget = ResourceBudget {
                regs_per_thread: union_regs,
                smem_bytes: prod.budget.smem_bytes.max(cons.budget.smem_bytes),
                min_ctas_per_sm: 1,
                required_subgroup_size: prod
                    .budget
                    .required_subgroup_size
                    .or(cons.budget.required_subgroup_size),
            };
            let union_threads = prod.block_threads.max(cons.block_threads).max(1);
            if check_resource_budget(union_budget, union_threads, target).is_ok() {
                return BoundaryStrategy::LastArriverReduceCandidate;
            }
        }
    }

    // PDL overlap candidate: post-grid wave safety (`producer_grid_ctas <=
    // producer_max_concurrent_ctas`) is verified by `finalize_cut_boundary`
    // once actual producer grid, scratch, and occupancy are solved.
    if physics.has_pdl && physics.num_sms > 0 {
        return BoundaryStrategy::PdlCandidate;
    }

    BoundaryStrategy::HardwareDagSplit
}

/// Finalize a pre-grid [`BoundaryStrategy`] candidate into a legally verified
/// [`FinalizedCutBoundary`] using ACTUAL solved producer grid CTAs and actual
/// finalized producer concurrent CTA capacity (`num_sms * active_ctas_per_sm`).
///
/// - [`FinalizedCutBoundary::WaveSafePdl`] is admitted strictly iff
///   `has_pdl && producer_grid_ctas > 0 && producer_max_concurrent_ctas > 0 &&
///   producer_grid_ctas <= producer_max_concurrent_ctas` (single-wave producer,
///   so waiting consumer CTAs can never starve producer waves).
/// - [`FinalizedCutBoundary::LastArriverReduce`] is admitted strictly iff
///   `last_arriver_budget_legal` holds after final register/SMEM/grid solve;
///   otherwise falls back to `WaveSafePdl` (when legal) or `HardwareDagSplit`.
pub fn finalize_cut_boundary(
    candidate: BoundaryStrategy,
    producer_grid_ctas: u32,
    producer_max_concurrent_ctas: u32,
    has_pdl: bool,
    last_arriver_budget_legal: bool,
) -> FinalizedCutBoundary {
    let pdl_legal = has_pdl
        && producer_grid_ctas > 0
        && producer_max_concurrent_ctas > 0
        && producer_grid_ctas <= producer_max_concurrent_ctas;
    match candidate {
        BoundaryStrategy::HardwareDagSplit => FinalizedCutBoundary::HardwareDagSplit,
        BoundaryStrategy::PdlCandidate => {
            if pdl_legal {
                FinalizedCutBoundary::WaveSafePdl
            } else {
                FinalizedCutBoundary::HardwareDagSplit
            }
        }
        BoundaryStrategy::LastArriverReduceCandidate => {
            if last_arriver_budget_legal {
                FinalizedCutBoundary::LastArriverReduce
            } else if pdl_legal {
                FinalizedCutBoundary::WaveSafePdl
            } else {
                FinalizedCutBoundary::HardwareDagSplit
            }
        }
    }
}

fn stage_register_breakdown(ds: &DagStage, target: &TargetContext) -> RegisterBreakdown {
    let subgroup_size = ds
        .budget
        .required_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0]);
    let raw = estimate_node_register_breakdown(
        &ds.stage.node,
        ds.block_threads.max(1),
        subgroup_size,
    );
    let align = target.reg_alloc_granularity.max(1);
    let aligned_raw = raw.total().div_ceil(align) * align;
    // When a caller/test explicitly overrode `budget.regs_per_thread` well above
    // the node's minimal IR skeleton (e.g. synthetic `DagStage` tests), decompose
    // the explicit budget into `(shared_addr, persistent_acc, temp_scratch)` from
    // stage structure rather than dumping all extra registers into one bucket.
    if ds.budget.regs_per_thread > aligned_raw.saturating_add(align) {
        let total = ds.budget.regs_per_thread;
        let shared_addr_regs = raw.shared_addr_regs.max(total.min(16));
        let rem = total.saturating_sub(shared_addr_regs);
        return match ds.pattern {
            StagePattern::Contraction => {
                let temp_scratch_regs = rem.min(8);
                RegisterBreakdown {
                    shared_addr_regs,
                    persistent_acc_regs: rem.saturating_sub(temp_scratch_regs),
                    temp_scratch_regs,
                }
            }
            StagePattern::TileLocalReduce | StagePattern::TileLocalSequential => {
                RegisterBreakdown {
                    shared_addr_regs,
                    persistent_acc_regs: rem,
                    temp_scratch_regs: 0,
                }
            }
            _ => RegisterBreakdown {
                shared_addr_regs,
                persistent_acc_regs: 0,
                temp_scratch_regs: rem,
            },
        };
    }
    let prefer_acc = matches!(
        ds.pattern,
        StagePattern::Contraction
            | StagePattern::TileLocalReduce
            | StagePattern::TileLocalSequential
    );
    raw.reconciled_with_total(ds.budget.regs_per_thread, prefer_acc)
}

/// Active warps per SM achievable for `budget` at `block_threads` on `target` / `physics`.
fn active_warps_per_sm(
    budget: ResourceBudget,
    block_threads: u32,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> u32 {
    let warp_size = budget
        .required_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let align = target.reg_alloc_granularity.max(1);
    let aligned_regs = budget.regs_per_thread.div_ceil(align) * align;
    let threads = block_threads.max(1);
    let regs_per_cta = aligned_regs.saturating_mul(threads);
    let ctas_by_regs = if regs_per_cta > 0 {
        target.max_regs_per_sm / regs_per_cta
    } else {
        target.max_ctas_per_sm
    };
    let ctas_by_smem = if budget.smem_bytes > 0 {
        target.max_smem_bytes_per_sm / budget.smem_bytes
    } else {
        target.max_ctas_per_sm
    };
    let ctas_per_sm = ctas_by_regs
        .min(ctas_by_smem)
        .min(target.max_ctas_per_sm)
        .max(1);
    let warps_per_cta = threads.div_ceil(warp_size);
    let max_warps = physics.max_warps_per_sm.max(1);
    ctas_per_sm.saturating_mul(warps_per_cta).min(max_warps)
}

/// Highest achievable active warps per SM over all legal CTA thread counts
/// `t <= max_threads` (power-of-two multiples of `min_threads`) that satisfy
/// `check_resource_budget`.
///
/// Evaluating occupancy at the best legal CTA size `<= max_threads` removes
/// artificial CTA-size quantization cliffs (e.g. `256` threads/CTA fitting
/// 1 CTA = 8 warps when `128` threads/CTA fits 3 CTAs = 12 warps in the same
/// `max_regs_per_sm` RF), matching what `select_launch_participant_map` /
/// `solve_contraction_tile_geometry` will select within the admitted thread
/// ceiling.
fn best_cta_warps_per_sm(
    budget: ResourceBudget,
    max_threads: u32,
    target: &TargetContext,
    physics: &TargetPhysics,
) -> u32 {
    let min_threads = budget
        .required_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let mut cand = max_threads.max(1);
    let mut best_warps = 0u32;
    loop {
        let aligned = if cand >= min_threads {
            (cand / min_threads) * min_threads
        } else {
            cand
        };
        if aligned > 0 && check_resource_budget(budget, aligned, target).is_ok() {
            let warps = active_warps_per_sm(budget, aligned, target, physics);
            if warps > best_warps {
                best_warps = warps;
            }
        }
        if cand <= min_threads || cand <= 1 {
            break;
        }
        cand /= 2;
    }
    if best_warps > 0 {
        best_warps
    } else {
        active_warps_per_sm(budget, max_threads, target, physics)
    }
}

fn combine_budgets(
    a: ResourceBudget,
    a_regs: RegisterBreakdown,
    b: ResourceBudget,
    b_regs: RegisterBreakdown,
    rule: FusionRule,
    both_have_contraction: bool,
    union_tax: bool,
) -> Result<(ResourceBudget, RegisterBreakdown), String> {
    let required_subgroup_size = match (a.required_subgroup_size, b.required_subgroup_size) {
        (Some(x), Some(y)) if x != y => {
            return Err(format!(
                "incompatible required_subgroup_size ({x} vs {y})"
            ));
        }
        (Some(x), _) | (_, Some(x)) => Some(x),
        (None, None) => None,
    };

    let is_horizontal = rule == FusionRule::HorizontalSiblingMerge || both_have_contraction;
    let merged_regs = a_regs.combine(b_regs, union_tax, is_horizontal);
    let regs_per_thread = merged_regs.total();

    let smem_bytes = if is_horizontal || rule == FusionRule::PrologueInline {
        a.smem_bytes.saturating_add(b.smem_bytes)
    } else {
        a.smem_bytes.max(b.smem_bytes)
    };

    let min_ctas_per_sm = a.min_ctas_per_sm.max(b.min_ctas_per_sm).max(1);

    Ok((
        ResourceBudget {
            regs_per_thread,
            smem_bytes,
            min_ctas_per_sm,
            required_subgroup_size,
        },
        merged_regs,
    ))
}

#[allow(clippy::too_many_arguments)]
fn evaluate_group_merge(
    dag: &StageDag,
    groups: &[FusionGroup],
    reach_from: &[ReachBitset],
    reach_to: &[ReachBitset],
    g1: usize,
    g2: usize,
    target: &TargetContext,
    cost_model: &FusionCostModel,
    physics: &TargetPhysics,
    compat: &dyn LoweringCompatibility,
) -> Result<MergeCandidate, FusionRejectReason> {
    let ga = &groups[g1];
    let gb = &groups[g2];

    if !mappings_compatible(ga.mapping, gb.mapping) {
        return Err(FusionRejectReason::IncompatibleMapping);
    }

    // Hard anti-fusion invariant: NEVER fuse across split_k > 1 or GridBoundary.
    if ga.max_split_k > 1 {
        return Err(FusionRejectReason::SplitKReductionBoundary {
            producer: ga.members[0],
            split_k: ga.max_split_k,
        });
    }
    if gb.max_split_k > 1 {
        return Err(FusionRejectReason::SplitKReductionBoundary {
            producer: gb.members[0],
            split_k: gb.max_split_k,
        });
    }
    if ga.has_grid_boundary || gb.has_grid_boundary {
        return Err(FusionRejectReason::IncompatiblePattern {
            producer: ga.dominant_pattern,
            consumer: gb.dominant_pattern,
        });
    }

    // O(1) reachability bitset cycle-freedom check!
    if reach_from[g1].intersects_excluding(&reach_to[g2], g1, g2)
        || reach_from[g2].intersects_excluding(&reach_to[g1], g1, g2)
    {
        return Err(FusionRejectReason::CycleCreated {
            producer: ga.members[0],
            consumer: gb.members[0],
        });
    }

    // Check direct edges between ga and gb to classify vertical vs horizontal merge.
    let mut raw_a_to_b: Vec<(usize, usize, Option<TensorId>, Option<ValId>)> = Vec::new();
    let mut raw_b_to_a: Vec<(usize, usize, Option<TensorId>, Option<ValId>)> = Vec::new();
    let mut deferred_waws: Vec<DagEdge> = Vec::new();
    let mut hazard: Option<DagEdge> = None;

    for e in &dag.edges {
        let from_in_a = ga.members.contains(&e.from);
        let to_in_b = gb.members.contains(&e.to);
        let from_in_b = gb.members.contains(&e.from);
        let to_in_a = ga.members.contains(&e.to);
        if (from_in_a && to_in_b) || (from_in_b && to_in_a) {
            match e.kind {
                DependencyEdgeKind::Raw => {
                    if from_in_a && to_in_b {
                        raw_a_to_b.push((e.from, e.to, e.tensor, e.val));
                    } else {
                        raw_b_to_a.push((e.from, e.to, e.tensor, e.val));
                    }
                }
                DependencyEdgeKind::Waw => {
                    // An in-place elementwise update `T[coord] = f(T[coord])` of a tensor
                    // just produced by `from` carries BOTH `Raw(T)` and `Waw(T)` in the
                    // same direction (whose CTA-local coordinate match is enforced by
                    // `compat`). Any other WAW (different tensor or no matching RAW) is
                    // a cross-CTA data race.
                    deferred_waws.push(*e);
                }
                DependencyEdgeKind::Alias
                | DependencyEdgeKind::ObservableEffect
                | DependencyEdgeKind::War => {
                    // WAR across fused stages without a grid barrier is a cross-CTA
                    // data race whenever one CTA's write can overwrite elements still
                    // being read by another CTA (even alongside a RAW on another tensor).
                    hazard = Some(*e);
                }
            }
        }
    }

    if hazard.is_none() {
        for e in deferred_waws {
            let matching_raw = match e.tensor {
                Some(tid) => {
                    let from_in_a = ga.members.contains(&e.from);
                    let raw_list = if from_in_a { &raw_a_to_b } else { &raw_b_to_a };
                    raw_list.iter().any(|&(f, t, rt, _)| f == e.from && t == e.to && rt == Some(tid))
                }
                None => false,
            };
            if !matching_raw {
                hazard = Some(e);
                break;
            }
        }
    }

    if let Some(h) = hazard {
        return Err(FusionRejectReason::HazardDependency {
            producer: h.from,
            consumer: h.to,
            kind: h.kind,
        });
    }

    // Determine direction & FusionRule.
    let mut has_scalar_val_raw = false;
    let mut has_mandatory_val_raw = false;
    let (prod_g, cons_g, rep_from, rep_to, rule, eliminated_bytes, shared_bytes) =
        if !raw_a_to_b.is_empty() || !raw_b_to_a.is_empty() {
            let (pg, cg, edges) = if !raw_a_to_b.is_empty() {
                (g1, g2, raw_a_to_b)
            } else {
                (g2, g1, raw_b_to_a)
            };
            let prod_group = &groups[pg];
            let cons_group = &groups[cg];
            let (rep_p, rep_c, _, _) = edges[0];
            has_scalar_val_raw = edges.iter().any(|(_, _, _, v)| v.is_some());
            has_mandatory_val_raw = edges.iter().any(|&(p_idx, c_idx, _, v)| {
                v.is_some()
                    && collect_replicable_scalar_preamble_closure(
                        compat,
                        dag,
                        p_idx,
                        &cons_group.members,
                        &[c_idx],
                    )
                    .is_none()
            });

            // Compute eliminated scratch bytes: a tensor is eliminated from DRAM
            // only when ALL of its RAW consumers in the DAG lie inside `prod_group U cons_group`.
            let mut elim_tensors: HashSet<TensorId> = HashSet::new();
            let mut elim_bytes = 0u64;
            for &(p_idx, _, maybe_tid, _) in &edges {
                if let Some(tid) = maybe_tid {
                    if elim_tensors.insert(tid) {
                        let all_consumers_contained = dag.edges.iter().all(|e| {
                            !(e.kind == DependencyEdgeKind::Raw
                                && e.from == p_idx
                                && e.tensor == Some(tid))
                                || prod_group.members.contains(&e.to)
                                || cons_group.members.contains(&e.to)
                        });
                        if all_consumers_contained {
                            elim_bytes = elim_bytes.saturating_add(
                                dag.stages[p_idx]
                                    .tensor_bytes
                                    .get(&tid)
                                    .copied()
                                    .unwrap_or(0),
                            );
                        }
                    }
                }
            }

            // Pick rule: PrologueInline vs epilogue structural rule.
            let p_stage = &dag.stages[rep_p];
            let c_stage = &dag.stages[rep_c];
            if prod_group.has_contraction
                && cons_group
                    .members
                    .iter()
                    .any(|&m| stage_requires_row_grid(&dag.stages[m].stage, false))
            {
                return Err(FusionRejectReason::IncompatibleMapping);
            }
            let rule = if p_stage.pattern.is_prologue_eligible()
                && cons_group.has_contraction
                && !prod_group.has_contraction
            {
                let cons_mrw_eligible = cons_group
                    .members
                    .iter()
                    .any(|&m| compat.stage_mrw_feasible(dag, m));
                if cons_mrw_eligible && !p_stage.writes_tensors.is_empty() {
                    return Err(FusionRejectReason::IncompatibleMapping);
                }
                FusionRule::PrologueInline
            } else if !matches!(
                c_stage.stage.access,
                StageAccess::Root | StageAccess::HorizontalSibling { .. }
            ) {
                check_fusion_admission(rep_p, &p_stage.stage, &c_stage.stage, &prod_group.slices)?
            } else if c_stage.pattern == StagePattern::Pointwise {
                FusionRule::DisjointScatterWrite
            } else if c_stage.pattern == StagePattern::TileLocalReduce {
                FusionRule::TileContainedReduction
            } else if c_stage.pattern == StagePattern::InjectivePerm {
                FusionRule::IntraTilePermutation
            } else if p_stage.pattern.is_prologue_eligible() && c_stage.pattern.is_hero() {
                FusionRule::PrologueInline
            } else if has_scalar_val_raw {
                // Register-carried scalar `ValId` RAW edge between compatible stages
                // coalesces directly inside the single-pass partitioner.
                FusionRule::PrologueInline
            } else {
                return Err(FusionRejectReason::IncompatiblePattern {
                    producer: p_stage.pattern,
                    consumer: c_stage.pattern,
                });
            };

            // Also credit external/upstream shared input tensors read by both
            // groups (e.g. `normalized` shared by `{up, scale_up}` and
            // `{gate, scale_gate, glu}` when merging via a downstream epilogue).
            let mut shared_bytes = 0u64;
            for &tid in &prod_group.reads_tensors {
                if cons_group.reads_tensors.contains(&tid)
                    && !prod_group.writes_tensors.contains(&tid)
                    && !cons_group.writes_tensors.contains(&tid)
                {
                    let bytes = prod_group
                        .members
                        .iter()
                        .filter_map(|&m| dag.stages[m].tensor_bytes.get(&tid).copied())
                        .next()
                        .unwrap_or(0);
                    shared_bytes = shared_bytes.saturating_add(bytes);
                }
            }

            (pg, cg, rep_p, rep_c, rule, elim_bytes, shared_bytes)
        } else {
            // No direct RAW edge: check HorizontalSiblingMerge (shared input tensor!).
            let mut shared_tensors: Vec<TensorId> = Vec::new();
            for &tid in &ga.reads_tensors {
                if gb.reads_tensors.contains(&tid) && !shared_tensors.contains(&tid) {
                    shared_tensors.push(tid);
                }
            }
            if shared_tensors.is_empty() {
                return Err(FusionRejectReason::IncompatiblePattern {
                    producer: ga.dominant_pattern,
                    consumer: gb.dominant_pattern,
                });
            }
            // Compatible horizontal profiles: both contractions, or both pointwise/reduce.
            let horizontal_compatible = (ga.has_contraction && gb.has_contraction)
                || (!ga.has_contraction
                    && !gb.has_contraction
                    && ga.dominant_pattern == gb.dominant_pattern);
            if !horizontal_compatible {
                return Err(FusionRejectReason::IncompatiblePattern {
                    producer: ga.dominant_pattern,
                    consumer: gb.dominant_pattern,
                });
            }
            // Segmented horizontal contraction merges partition the CTA grid into
            // mutually exclusive ranges (`cta_x in [seg_start, seg_end)`): disjoint
            // CTAs still issue both reads of the shared input, so they save launch
            // overhead `tau` (not full `shared_input_bytes` DRAM reuse).
            let shared_bytes: u64 = if ga.has_contraction && gb.has_contraction {
                0
            } else {
                shared_tensors
                    .iter()
                    .map(|tid| {
                        ga.members
                            .iter()
                            .filter_map(|&m| dag.stages[m].tensor_bytes.get(tid).copied())
                            .next()
                            .unwrap_or(0)
                    })
                    .fold(0u64, u64::saturating_add)
            };
            (
                g1,
                g2,
                ga.members[0],
                gb.members[0],
                FusionRule::HorizontalSiblingMerge,
                0u64,
                shared_bytes,
            )
        };

    // Enforce single-pass `LoweringCompatibility` across every cross-group stage pair
    // so `partition_and_fuse_dag_with_compat` never forms an illegal launch.
    for &a in &groups[prod_g].members {
        for &b in &groups[cons_g].members {
            let (first, second) = if a < b { (a, b) } else { (b, a) };
            compat.can_co_lower(dag, first, second, rule, target)?;
        }
    }

    // Check hardware resource budget before admitting merge!
    let both_have_contraction =
        groups[prod_g].has_contraction && groups[cons_g].has_contraction;
    let (merged_budget, merged_reg_breakdown) = combine_budgets(
        groups[prod_g].budget,
        groups[prod_g].reg_breakdown,
        groups[cons_g].budget,
        groups[cons_g].reg_breakdown,
        rule,
        both_have_contraction,
        cost_model.dynamic_caching_union_tax,
    )
    .map_err(|detail| FusionRejectReason::ResourceBudgetExceeded { detail })?;
    let mut merged_threads = groups[prod_g]
        .block_threads
        .max(groups[cons_g].block_threads)
        .max(1);
    if let Err(mut last_err) = check_resource_budget(merged_budget, merged_threads, target) {
        let min_threads = merged_budget.required_subgroup_size.unwrap_or(1).max(1);
        let mut candidate = merged_threads / 2;
        let mut fitted = false;
        while candidate >= min_threads {
            let aligned = (candidate / min_threads) * min_threads;
            if aligned == 0 {
                break;
            }
            match check_resource_budget(merged_budget, aligned, target) {
                Ok(()) => {
                    merged_threads = aligned;
                    fitted = true;
                    break;
                }
                Err(err) => {
                    last_err = err;
                }
            }
            if candidate == min_threads {
                break;
            }
            candidate /= 2;
        }
        if !fitted {
            return Err(FusionRejectReason::ResourceBudgetExceeded { detail: last_err });
        }
    }
    let mut merged_stages =
        Vec::with_capacity(groups[prod_g].members.len() + groups[cons_g].members.len());
    merged_stages.extend_from_slice(&groups[prod_g].members);
    merged_stages.extend_from_slice(&groups[cons_g].members);
    compat.can_co_lower_group(dag, &merged_stages, merged_threads, rule, target)?;
    let merged_warps = best_cta_warps_per_sm(merged_budget, merged_threads, target, physics);

    // Price profitability with `score_fusion`. Price stage A (`prod_g`) and
    // stage B (`cons_g`) SEPARATELY using each group's actual bytes, subgroup
    // width, and occupancy-optimal active warps (`T(A, occ_A) + T(B, occ_B) + tau`
    // vs `T(A+B, occ_merged)`), never collapsing both baselines to `min(occ_A, occ_B)`.
    let segments_io_bytes = |segments: &[Vec<usize>]| -> u64 {
        let mut total = 0u64;
        for seg in segments {
            let mut seen: HashSet<TensorId> = HashSet::new();
            for &m in seg {
                for (&tid, &bytes) in &dag.stages[m].tensor_bytes {
                    if seen.insert(tid) {
                        total = total.saturating_add(bytes);
                    }
                }
            }
        }
        total
    };
    let eta_mlp_for_warps = |budget: ResourceBudget, warps: u32| -> f64 {
        let sg = budget
            .required_subgroup_size
            .unwrap_or(target.supported_subgroup_sizes[0])
            .max(1);
        let b_req_per_sm = ((physics.stream_bw_gb_s * physics.mem_latency_ns)
            / f64::from(physics.num_sms.max(1)))
        .max(1.0);
        let bytes_per_lane = physics.max_load_vector_bytes.clamp(4, 16);
        let b_flight = f64::from(warps) * f64::from(sg) * f64::from(bytes_per_lane);
        (b_flight / b_req_per_sm).min(1.0)
    };
    let warps_a = best_cta_warps_per_sm(
        groups[prod_g].budget,
        groups[prod_g].block_threads,
        target,
        physics,
    );
    let warps_b = best_cta_warps_per_sm(
        groups[cons_g].budget,
        groups[cons_g].block_threads,
        target,
        physics,
    );
    let eta_a = eta_mlp_for_warps(groups[prod_g].budget, warps_a);
    let eta_b = eta_mlp_for_warps(groups[cons_g].budget, warps_b);
    let eta_merged = eta_mlp_for_warps(merged_budget, merged_warps);
    let bytes_a = segments_io_bytes(&groups[prod_g].segments);
    let bytes_b = segments_io_bytes(&groups[cons_g].segments);
    let merged_io_bytes =
        if rule == FusionRule::HorizontalSiblingMerge && both_have_contraction {
            bytes_a.saturating_add(bytes_b)
        } else {
            let mut merged_segments = groups[prod_g].segments.clone();
            for seg in &groups[cons_g].segments {
                merged_segments[0].extend(seg.iter().copied());
            }
            segments_io_bytes(&merged_segments).saturating_sub(eliminated_bytes)
        };
    let bytes_per_us = cost_model.dram_bw_gb_s.max(1.0) * 1_000.0;
    let occ_overhead_a = (bytes_a as f64 / bytes_per_us) * (1.0 / eta_a.max(1e-3) - 1.0);
    let occ_overhead_b = (bytes_b as f64 / bytes_per_us) * (1.0 / eta_b.max(1e-3) - 1.0);
    let occ_overhead_merged =
        (merged_io_bytes as f64 / bytes_per_us) * (1.0 / eta_merged.max(1e-3) - 1.0);
    let occupancy_penalty_us = occ_overhead_merged - (occ_overhead_a + occ_overhead_b);
    let cons_stage = &dag.stages[rep_to];
    let score = score_fusion(
        &FusionScoreInput {
            rule,
            eliminated_scratch_bytes: eliminated_bytes,
            shared_input_bytes: shared_bytes,
            batch_m: cons_stage.batch_m,
            consumer_cta_fanout: cons_stage.consumer_cta_fanout,
            occupancy_penalty_us,
        },
        cost_model,
    );

    let mut score_ns = (score.net_score_us * 1_000.0).round() as i64;
    // Register-carried scalar `ValId` RAW edges between compatible stages cannot
    // cross a launch boundary without spilling or replicating; always admit when
    // legal and acyclic (minimum +1 ns tie-break if launch_overhead_us == 0).
    if has_scalar_val_raw && score_ns <= 0 {
        score_ns = 1;
    } else if !score.is_profitable() {
        return Err(FusionRejectReason::UnprofitableFusion { score_ns });
    }

    Ok(MergeCandidate {
        has_mandatory_val_raw,
        score_ns,
        g1: prod_g,
        g2: cons_g,
        rep_from,
        rep_to,
        rule,
        merged_budget,
        merged_reg_breakdown,
        merged_threads,
    })
}

/// Priority multi-output DAG fusion over a full [`StageDag`] using the default
/// [`StructuralLoweringCompat`] contract.
pub fn partition_and_fuse_dag(
    dag: &StageDag,
    target: &TargetContext,
    cost_model: &FusionCostModel,
) -> Result<FusedLaunchPlan, String> {
    let reference_physics = TargetPhysics::reference_for_tests();
    partition_and_fuse_dag_with_compat(
        dag,
        target,
        cost_model,
        &reference_physics,
        &StructuralLoweringCompat,
    )
}

/// Sole, single-pass priority multi-output DAG fusion over a full [`StageDag`].
///
/// Ranks all legal vertical (prologue/epilogue) and horizontal (shared-input
/// sibling) merges via [`score_fusion`], enforces O(1) reachability-bitset
/// acyclicity, `split_k == 1` anti-fusion boundaries, [`LoweringCompatibility`]
/// structural geometry contracts, and [`check_resource_budget`] hardware limits.
/// Replicates pure-scalar read-only preambles across remaining `ValId` cuts and
/// annotates every cut with its [`BoundaryStrategy`] in ONE pass (zero post-hoc
/// legalization, zero stale cuts).
pub fn partition_and_fuse_dag_with_compat(
    dag: &StageDag,
    target: &TargetContext,
    cost_model: &FusionCostModel,
    physics: &TargetPhysics,
    compat: &dyn LoweringCompatibility,
) -> Result<FusedLaunchPlan, String> {
    partition_and_fuse_dag_with_geometry(dag, target, cost_model, physics, compat)
        .map(|(plan, _)| plan)
}

/// Single-owner priority multi-output DAG fusion returning both the finalized
/// [`FusedLaunchPlan`] and the exact per-launch [`AdmittedLaunchGeometry`]
/// (fitted `block_threads` ceiling and combined [`ResourceBudget`]) that
/// admitted each launch.
pub fn partition_and_fuse_dag_with_geometry(
    dag: &StageDag,
    target: &TargetContext,
    cost_model: &FusionCostModel,
    physics: &TargetPhysics,
    compat: &dyn LoweringCompatibility,
) -> Result<(FusedLaunchPlan, Vec<AdmittedLaunchGeometry>), String> {
    let n = dag.stages.len();
    if n == 0 {
        return Ok((
            FusedLaunchPlan {
                launches: Vec::new(),
                cuts: Vec::new(),
                group_boundaries: Vec::new(),
            },
            Vec::new(),
        ));
    }

    let mut groups: Vec<FusionGroup> = dag
        .stages
        .iter()
        .enumerate()
        .map(|(i, ds)| {
            let mut slices = Vec::new();
            if let StageAccess::DisjointSlice {
                buffer_id, slice, ..
            } = ds.stage.access
            {
                slices.push((buffer_id, slice));
            }
            let sk = ds.stage.effective_split_k();
            FusionGroup {
                alive: true,
                members: vec![i],
                segments: vec![vec![i]],
                applied_rules: Vec::new(),
                budget: ds.budget,
                reg_breakdown: stage_register_breakdown(ds, target),
                block_threads: ds.block_threads.max(1),
                mapping: ds.stage.node.mapping,
                max_split_k: sk,
                slices,
                reads_tensors: ds.reads_tensors.clone(),
                writes_tensors: ds.writes_tensors.clone(),
                has_contraction: ds.pattern == StagePattern::Contraction,
                has_grid_boundary: ds.pattern == StagePattern::GridBoundary || sk > 1,
                dominant_pattern: ds.pattern,
            }
        })
        .collect();

    let mut reach_from = dag.reach_from.clone();
    let mut reach_to = dag.reach_to.clone();
    let mut heap: BinaryHeap<MergeCandidate> = BinaryHeap::new();

    // Seed priority queue with all pairwise legal candidates.
    for i in 0..n {
        for j in (i + 1)..n {
            if let Ok(cand) = evaluate_group_merge(
                dag,
                &groups,
                &reach_from,
                &reach_to,
                i,
                j,
                target,
                cost_model,
                physics,
                compat,
            ) {
                heap.push(cand);
            }
        }
    }

    while let Some(cand) = heap.pop() {
        if !groups[cand.g1].alive || !groups[cand.g2].alive || cand.g1 == cand.g2 {
            continue;
        }
        // Re-verify legality against updated reachability, compatibility, & resource budgets.
        let Ok(verified) = evaluate_group_merge(
            dag,
            &groups,
            &reach_from,
            &reach_to,
            cand.g1,
            cand.g2,
            target,
            cost_model,
            physics,
            compat,
        ) else {
            continue;
        };

        let keep = verified.g1.min(verified.g2);
        let drop = verified.g1.max(verified.g2);

        // Merge `drop` into `keep`, keeping member stage indices in topological order.
        let dropped = groups[drop].clone();
        groups[drop].alive = false;

        let kept = &mut groups[keep];
        let segmented_horizontal = verified.rule == FusionRule::HorizontalSiblingMerge
            && kept.has_contraction
            && dropped.has_contraction;
        kept.members.extend(dropped.members);
        kept.members.sort_unstable();
        if segmented_horizontal {
            kept.segments.extend(dropped.segments);
        } else {
            for seg in dropped.segments {
                kept.segments[0].extend(seg);
            }
            kept.segments[0].sort_unstable();
        }
        kept.applied_rules.extend(dropped.applied_rules);
        kept.applied_rules
            .push((verified.rep_from, verified.rep_to, verified.rule));
        kept.budget = verified.merged_budget;
        kept.reg_breakdown = verified.merged_reg_breakdown;
        kept.block_threads = verified.merged_threads;
        kept.max_split_k = kept.max_split_k.max(dropped.max_split_k);
        kept.slices.extend(dropped.slices);
        for tid in dropped.reads_tensors {
            if !kept.reads_tensors.contains(&tid) {
                kept.reads_tensors.push(tid);
            }
        }
        for tid in dropped.writes_tensors {
            if !kept.writes_tensors.contains(&tid) {
                kept.writes_tensors.push(tid);
            }
        }
        kept.has_contraction |= dropped.has_contraction;
        kept.has_grid_boundary |= dropped.has_grid_boundary;
        kept.dominant_pattern = kept.dominant_pattern.max(dropped.dominant_pattern);

        // Incrementally contract reachability bitsets in O(n * words).
        let drop_from = reach_from[drop].clone();
        let drop_to = reach_to[drop].clone();
        reach_from[keep].union_with(&drop_from);
        reach_from[keep].clear(keep);
        reach_from[keep].clear(drop);
        reach_to[keep].union_with(&drop_to);
        reach_to[keep].clear(keep);
        reach_to[keep].clear(drop);

        let keep_from = reach_from[keep].clone();
        let keep_to = reach_to[keep].clone();

        for x in 0..n {
            if !groups[x].alive || x == keep {
                continue;
            }
            let reaches_merged = reach_from[x].contains(keep) || reach_from[x].contains(drop);
            if reaches_merged {
                reach_from[x].set(keep);
                reach_from[x].clear(drop);
                reach_from[x].union_with(&keep_from);
                reach_from[x].clear(x);
            } else {
                reach_from[x].clear(drop);
            }

            let reached_by_merged = reach_to[x].contains(keep) || reach_to[x].contains(drop);
            if reached_by_merged {
                reach_to[x].set(keep);
                reach_to[x].clear(drop);
                reach_to[x].union_with(&keep_to);
                reach_to[x].clear(x);
            } else {
                reach_to[x].clear(drop);
            }
        }

        // Enqueue newly enabled merges involving `keep`.
        for other in 0..n {
            if !groups[other].alive || other == keep {
                continue;
            }
            if let Ok(next_cand) = evaluate_group_merge(
                dag,
                &groups,
                &reach_from,
                &reach_to,
                keep,
                other,
                target,
                cost_model,
                physics,
                compat,
            ) {
                heap.push(next_cand);
            }
        }
    }

    // Topologically sort surviving groups using the contracted DAG reachability.
    let alive_groups: Vec<usize> = (0..n).filter(|&g| groups[g].alive).collect();
    let mut in_degree: HashMap<usize, usize> = alive_groups.iter().map(|&g| (g, 0usize)).collect();
    for &u in &alive_groups {
        for &v in &alive_groups {
            if u != v && reach_from[u].contains(v) {
                *in_degree.get_mut(&v).unwrap() += 1;
            }
        }
    }

    let mut ordered_groups: Vec<usize> = Vec::with_capacity(alive_groups.len());
    let mut ready: Vec<usize> = alive_groups
        .iter()
        .copied()
        .filter(|g| in_degree[g] == 0)
        .collect();
    ready.sort_unstable_by_key(|&g| groups[g].members[0]);

    while !ready.is_empty() {
        let g = ready.remove(0);
        ordered_groups.push(g);
        for &v in &alive_groups {
            if v != g && reach_from[g].contains(v) {
                let deg = in_degree.get_mut(&v).unwrap();
                *deg = deg.saturating_sub(1);
                if *deg == 0 {
                    ready.push(v);
                }
            }
        }
        ready.sort_unstable_by_key(|&x| groups[x].members[0]);
    }

    assert_eq!(
        ordered_groups.len(),
        alive_groups.len(),
        "invariant violation: cycle detected among surviving fused DAG groups (emitted {}/{}; remaining: {:?})",
        ordered_groups.len(),
        alive_groups.len(),
        alive_groups
            .iter()
            .filter(|g| !ordered_groups.contains(g))
            .copied()
            .collect::<Vec<_>>()
    );

    let mut stage_to_launch = vec![0usize; n];
    let mut launches: Vec<FusedLaunch> = Vec::with_capacity(ordered_groups.len());
    let mut admitted_geometries: Vec<AdmittedLaunchGeometry> =
        Vec::with_capacity(ordered_groups.len());

    for (launch_idx, g) in ordered_groups.iter().copied().enumerate() {
        let grp = &groups[g];
        let mut nodes: Vec<ScheduledNode> = Vec::with_capacity(grp.members.len());
        for &st_idx in &grp.members {
            stage_to_launch[st_idx] = launch_idx;
            nodes.push(dag.stages[st_idx].stage.node.clone());
        }
        launches.push(FusedLaunch {
            graph: ScheduledGraph { nodes },
            stage_indices: grp.members.clone(),
            applied_rules: grp.applied_rules.clone(),
            output_residencies: Vec::new(),
        });
        admitted_geometries.push(AdmittedLaunchGeometry {
            block_threads: grp.block_threads,
            budget: grp.budget,
        });
    }

    // Collect cuts for every cross-launch RAW dependency edge and annotate
    // each cut with its hardware-scheduled `BoundaryStrategy`.
    let mut cuts: Vec<FusionCut> = Vec::new();
    let mut seen_cuts: HashSet<(usize, usize)> = HashSet::new();
    for e in &dag.edges {
        if e.kind != DependencyEdgeKind::Raw {
            continue;
        }
        let l_from = stage_to_launch[e.from];
        let l_to = stage_to_launch[e.to];
        if l_from != l_to && seen_cuts.insert((e.from, e.to)) {
            let g_from = ordered_groups[l_from];
            let g_to = ordered_groups[l_to];
            let reason = match evaluate_group_merge(
                dag,
                &groups,
                &reach_from,
                &reach_to,
                g_from,
                g_to,
                target,
                cost_model,
                physics,
                compat,
            ) {
                Err(r) => r,
                Ok(_) => FusionRejectReason::UnprofitableFusion { score_ns: 0 },
            };
            let strategy =
                evaluate_boundary_strategy(dag, e.from, e.to, target, cost_model, physics);
            cuts.push(FusionCut {
                producer: e.from,
                consumer: e.to,
                reason,
                strategy,
            });
        }
    }

    // Build full RAW consumer list per stage for per-result residency finalization.
    let consumers_by_stage: Vec<Vec<usize>> = (0..n).map(|s| dag.raw_consumers(s)).collect();
    finalize_launch_residencies(
        &mut launches,
        &stage_to_launch,
        &consumers_by_stage,
        Some(dag),
    );

    // Replicate pure-scalar read-only `ControlOrScalar` preambles (zero tensor
    // writes, zero observable side effects) into any downstream launch that
    // consumes one of their scalar `ValId`s across a launch boundary, requiring
    // every free SSA input of the replicated preamble to be available at the
    // destination launch (either already in the launch or co-replicated in
    // topological order).
    let mut preambles_by_launch: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for e in &dag.edges {
        if e.kind != DependencyEdgeKind::Raw || e.val.is_none() {
            continue;
        }
        let la = stage_to_launch[e.from];
        let lb = stage_to_launch[e.to];
        if la == lb {
            continue;
        }
        if let Some(closure) = collect_replicable_scalar_preamble_closure(
            compat,
            dag,
            e.from,
            &launches[lb].stage_indices,
            &[e.to],
        ) {
            let entry = preambles_by_launch.entry(lb).or_default();
            for src in closure {
                if !entry.iter().any(|&(existing, _)| existing == src) {
                    entry.push((src, e.to));
                }
            }
        }
    }
    for (launch_idx, mut preamble_pairs) in preambles_by_launch {
        preamble_pairs.sort_unstable_by_key(|&(src, _)| src);
        let shift = preamble_pairs.len();
        let launch = &mut launches[launch_idx];
        for node in &mut launch.graph.nodes {
            for edge in &mut node.outputs {
                for c in &mut edge.consumers {
                    *c += shift;
                }
            }
        }
        let mut prefix: Vec<ScheduledNode> = Vec::with_capacity(shift);
        for (src, dst) in preamble_pairs {
            let mut cloned = dag.stages[src].stage.node.clone();
            cloned.work_domains.clear();
            cloned.outputs.clear();
            prefix.push(cloned);
            launch
                .applied_rules
                .push((src, dst, FusionRule::ScalarPreambleReplicate));
        }
        prefix.append(&mut launch.graph.nodes);
        launch.graph.nodes = prefix;
    }

    let group_boundaries = compute_launch_live_boundaries(dag, &launches);

    Ok((
        FusedLaunchPlan {
            launches,
            cuts,
            group_boundaries,
        },
        admitted_geometries,
    ))
}

/// Collect `preamble_idx` and all transitive upstream SSA producer stages not
/// already present in `dest_stages` that must be co-replicated so every free
/// SSA input of the replicated pure-scalar preamble is defined at `dest_stages`.
///
/// Returns `None` if `preamble_idx` or any required upstream SSA producer is
/// not soundly replicable into `dest_stages` / `required_consumers`.
pub(crate) fn collect_replicable_scalar_preamble_closure(
    compat: &dyn LoweringCompatibility,
    dag: &StageDag,
    preamble_idx: usize,
    dest_stages: &[usize],
    required_consumers: &[usize],
) -> Option<Vec<usize>> {
    let n = dag.stages.len();
    let mut incoming_ssa: Vec<Vec<usize>> = vec![Vec::new(); n];
    for e in &dag.edges {
        if e.kind == DependencyEdgeKind::Raw && e.val.is_some() {
            incoming_ssa[e.to].push(e.from);
        }
    }
    let dest_set: HashSet<usize> = dest_stages.iter().copied().collect();
    let mut visited = vec![false; n];
    let mut closure = Vec::new();
    let mut stack = vec![preamble_idx];
    while let Some(stage_idx) = stack.pop() {
        if visited[stage_idx] {
            continue;
        }
        visited[stage_idx] = true;
        if !compat.is_pure_scalar_preamble(dag, stage_idx) {
            return None;
        }
        closure.push(stage_idx);
        for &from in &incoming_ssa[stage_idx] {
            if !dest_set.contains(&from) && !visited[from] {
                stack.push(from);
            }
        }
    }
    if !compat.can_replicate_scalar_preamble_stages(
        dag,
        &closure,
        dest_stages,
        required_consumers,
    ) {
        return None;
    }
    closure.sort_unstable();
    closure.dedup();
    Some(closure)
}

fn stage_dependencies(access: &StageAccess) -> Vec<usize> {
    match access {
        StageAccess::Root => Vec::new(),
        StageAccess::TileContainedReduction { producer, .. }
        | StageAccess::IntraTilePermutation { producer, .. }
        | StageAccess::PartialMerge { producer }
        | StageAccess::FixedPointMicroLoop { producer, .. }
        | StageAccess::PrologueInline { producer, .. } => vec![*producer],
        StageAccess::DisjointSlice { producer, .. } => producer.into_iter().copied().collect(),
        StageAccess::DisjointScatter { producers, .. } => producers.clone(),
        StageAccess::HorizontalSibling {
            sibling,
            shared_producer,
        } => {
            let mut deps = vec![*sibling];
            if let Some(p) = shared_producer {
                if !deps.contains(p) {
                    deps.push(*p);
                }
            }
            deps
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_loop_ir::{StmtId, WorkDomainId};

    fn test_target() -> TargetContext {
        TargetContext {
            name: "test-gpu".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: Vec::new(),
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        }
    }

    fn test_physics(has_pdl: bool, num_sms: u32) -> TargetPhysics {
        TargetPhysics {
            num_sms,
            l2_bytes: 32 * 1024 * 1024,
            stream_bw_gb_s: 1000.0,
            vec_fp32_tflops: 50.0,
            tc_tflops: 200.0,
            tc_fma_ops_per_clk: 256.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.0,
            launch_overhead_us: 2.0,
            has_pdl,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 300.0,
            l2_bw_gb_s: 4000.0,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        }
    }

    fn mk_stage(
        id: u32,
        pattern: StagePattern,
        access: StageAccess,
        split_k: u32,
        reads: Vec<TensorId>,
        writes: Vec<TensorId>,
        fanout: u32,
    ) -> DagStage {
        DagStage {
            stage: FusionStage {
                node: ScheduledNode {
                    work_domains: vec![WorkDomainId(id)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(id)],
                        parallel_output_axes: vec![0],
                    },
                    mapping: ExecutionMapping::GpuSimt {
                        cta_axes: [0, 1, 2],
                        warp_axis: 0,
                        lane_axis: 0,
                    },
                    outputs: Vec::new(),
                },
                output_tile_extent: 128,
                split_k,
                access,
            },
            pattern,
            reads_tensors: reads,
            writes_tensors: writes,
            reads_vals: Vec::new(),
            writes_vals: Vec::new(),
            storage_aliases: Vec::new(),
            has_observable_effect: false,
            tensor_bytes: HashMap::new(),
            budget: ResourceBudget {
                regs_per_thread: 48,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
            block_threads: 128,
            batch_m: 1,
            consumer_cta_fanout: fanout,
        }
    }

    #[test]
    fn boundary_strategy_emits_pre_grid_candidates_and_finalizes_wave_safe_pdl_from_actual_grid() {
        let target = test_target();
        let cost = FusionCostModel {
            launch_overhead_us: 2.0,
            dram_bw_gb_s: 1000.0,
            dynamic_caching_union_tax: false,
        };

        // Pre-grid: PDL-capable target marks the cut as PdlCandidate regardless of
        // pre-grid consumer_cta_fanout (never guesses producer grid before solving!).
        let dag_pdl = StageDag::from_stages(vec![
            mk_stage(0, StagePattern::Pointwise, StageAccess::Root, 1, vec![], vec![TensorId(1)], 512),
            mk_stage(1, StagePattern::Pointwise, StageAccess::Root, 1, vec![TensorId(1)], vec![TensorId(2)], 512),
        ])
        .unwrap();
        let phys_pdl = test_physics(true, 10);
        let cand = evaluate_boundary_strategy(&dag_pdl, 0, 1, &target, &cost, &phys_pdl);
        assert_eq!(cand, BoundaryStrategy::PdlCandidate);

        // Post-grid finalization with ACTUAL solved producer grid & occupancy:
        // 1-wave producer (16 CTAs <= 80 concurrent CTAs) with has_pdl=true -> WaveSafePdl.
        assert_eq!(
            finalize_cut_boundary(cand, 16, 80, true, false),
            FinalizedCutBoundary::WaveSafePdl
        );
        // Exact boundary (80 CTAs == 80 concurrent CTAs) -> WaveSafePdl.
        assert_eq!(
            finalize_cut_boundary(cand, 80, 80, true, false),
            FinalizedCutBoundary::WaveSafePdl
        );
        // Multi-wave producer (512 CTAs > 80 concurrent CTAs) -> HardwareDagSplit!
        assert_eq!(
            finalize_cut_boundary(cand, 512, 80, true, false),
            FinalizedCutBoundary::HardwareDagSplit
        );
        // Degenerate zero grid or zero capacity -> HardwareDagSplit!
        assert_eq!(
            finalize_cut_boundary(cand, 0, 80, true, false),
            FinalizedCutBoundary::HardwareDagSplit
        );
        assert_eq!(
            finalize_cut_boundary(cand, 16, 0, true, false),
            FinalizedCutBoundary::HardwareDagSplit
        );
        // Target without PDL -> HardwareDagSplit at both pre-grid and post-grid.
        let phys_no_pdl = test_physics(false, 10);
        assert_eq!(
            evaluate_boundary_strategy(&dag_pdl, 0, 1, &target, &cost, &phys_no_pdl),
            BoundaryStrategy::HardwareDagSplit
        );
        assert_eq!(
            finalize_cut_boundary(cand, 16, 80, false, false),
            FinalizedCutBoundary::HardwareDagSplit
        );

        // Split-K partial merge cut -> LastArriverReduceCandidate (never WaitFreeFuse!),
        // finalized to LastArriverReduce only when post-grid budgets are legal.
        let dag_split_k = StageDag::from_stages(vec![
            mk_stage(0, StagePattern::Contraction, StageAccess::Root, 4, vec![], vec![TensorId(1)], 16),
            mk_stage(
                1,
                StagePattern::TileLocalReduce,
                StageAccess::PartialMerge { producer: 0 },
                1,
                vec![TensorId(1)],
                vec![TensorId(2)],
                16,
            ),
        ])
        .unwrap();
        let split_k_cand =
            evaluate_boundary_strategy(&dag_split_k, 0, 1, &target, &cost, &phys_pdl);
        assert_eq!(split_k_cand, BoundaryStrategy::LastArriverReduceCandidate);
        assert_eq!(
            finalize_cut_boundary(split_k_cand, 16, 80, true, true),
            FinalizedCutBoundary::LastArriverReduce
        );
        // When last-arriver budget is rejected post-grid, falls back to WaveSafePdl if
        // 1-wave + PDL, or HardwareDagSplit if multi-wave.
        assert_eq!(
            finalize_cut_boundary(split_k_cand, 16, 80, true, false),
            FinalizedCutBoundary::WaveSafePdl
        );
        assert_eq!(
            finalize_cut_boundary(split_k_cand, 512, 80, true, false),
            FinalizedCutBoundary::HardwareDagSplit
        );
    }

    #[test]
    fn access_mode_retains_only_when_reused_and_within_shared_cache_budget() {
        let l2 = 32 * 1024 * 1024u64;
        // Small reused weights (e.g. norms, routers, looped Inkling weights) -> RetainHint.
        assert_eq!(
            crate::AccessMode::admit_for_footprint(4 * 1024 * 1024, true, l2, true),
            crate::AccessMode::RetainHint
        );
        // Oversized reused weights (> L2/2) -> never thrash with RetainHint!
        assert_eq!(
            crate::AccessMode::admit_for_footprint(24 * 1024 * 1024, true, l2, true),
            crate::AccessMode::Default
        );
        // Target without retain-hint support -> Default.
        assert_eq!(
            crate::AccessMode::admit_for_footprint(4 * 1024 * 1024, true, l2, false),
            crate::AccessMode::Default
        );
        // Large single-use weights (> L2) -> Streaming.
        assert_eq!(
            crate::AccessMode::admit_for_footprint(64 * 1024 * 1024, false, l2, true),
            crate::AccessMode::Streaming
        );
    }

    #[test]
    fn dynamic_caching_union_tax_shares_baseline_regs_and_scales_block_threads() {
        // Apple-Silicon-like target: 32,768 regs/SM, 128 regs/thread, 512 initial threads.
        let mut target = test_target();
        target.max_regs_per_sm = 32_768;
        target.max_regs_per_thread = 128;
        target.reg_alloc_granularity = 4;

        let cost = FusionCostModel {
            launch_overhead_us: 3.0,
            dram_bw_gb_s: 1000.0,
            dynamic_caching_union_tax: true,
        };

        // 8-stage scalar-connected chain (like RMSNorm: 20..24 regs/stage, 512 threads).
        // Shared 16-reg baseline must NOT be multiplied 8x (which previously blew past
        // 32,768 regs/SM and split the kernel across a Lane-scoped SSA ValId).
        let mut stages = Vec::new();
        for i in 0..8usize {
            let mut st = mk_stage(
                i as u32,
                StagePattern::Pointwise,
                if i == 0 {
                    StageAccess::Root
                } else {
                    StageAccess::DisjointScatter {
                        producers: vec![i - 1],
                        disjointness: ScatterDisjointness::ProvenDisjoint {
                            injective_axes: vec![0],
                        },
                    }
                },
                1,
                vec![],
                vec![],
                1,
            );
            st.budget.regs_per_thread = if i == 3 { 24 } else { 20 };
            st.block_threads = 512;
            if i > 0 {
                st.reads_vals = vec![ValId(i as u32 - 1)];
            }
            if i < 7 {
                st.writes_vals = vec![ValId(i as u32)];
            }
            stages.push(st);
        }
        let dag = StageDag::from_stages(stages).expect("8-stage chain dag");
        let plan = partition_and_fuse_dag(&dag, &target, &cost).expect("fuse 8-stage chain");
        assert_eq!(
            plan.launches.len(),
            1,
            "8-stage dynamic-caching chain must fuse into 1 launch, not split across SSA ValIds: {:?}",
            plan.cuts
        );

        // Two heavier stages (48 regs each at 512 threads): union regs = 16 + 32 + 32 = 80.
        // At 512 threads: 80 * 512 = 40,960 > 32,768, but at 256 threads: 80 * 256 = 20,480 <= 32,768.
        let mut s0 = mk_stage(0, StagePattern::Pointwise, StageAccess::Root, 1, vec![], vec![], 1);
        s0.budget.regs_per_thread = 48;
        s0.block_threads = 512;
        s0.writes_vals = vec![ValId(10)];
        let mut s1 = mk_stage(
            1,
            StagePattern::Pointwise,
            StageAccess::DisjointScatter {
                producers: vec![0],
                disjointness: ScatterDisjointness::ProvenDisjoint {
                    injective_axes: vec![0],
                },
            },
            1,
            vec![],
            vec![],
            1,
        );
        s1.budget.regs_per_thread = 48;
        s1.block_threads = 512;
        s1.reads_vals = vec![ValId(10)];
        let dag_scale = StageDag::from_stages(vec![s0, s1]).expect("2-stage scale dag");
        let (plan_scale, admitted_scale) = partition_and_fuse_dag_with_geometry(
            &dag_scale,
            &target,
            &cost,
            &TargetPhysics::reference_for_tests(),
            &StructuralLoweringCompat,
        )
        .expect("fuse with thread downscale");
        assert_eq!(
            plan_scale.launches.len(),
            1,
            "fusing stages that fit at 256 threads must scale merged_threads down instead of splitting: {:?}",
            plan_scale.cuts
        );
        assert_eq!(admitted_scale.len(), 1);
        assert_eq!(
            admitted_scale[0].block_threads, 256,
            "admitted geometry must carry the register-fitted 512 -> 256 thread ceiling"
        );
        assert_eq!(
            admitted_scale[0].budget.regs_per_thread, 80,
            "admitted geometry must carry the combined dynamic-caching union register budget"
        );
    }

    /// AS-68 witness: `stage 0: saved = A[0]` -> `stage 1: A[0] = 7` -> `stage 2: out = saved`
    /// MUST NOT replicate `stage 0` into `stage 2` because `stage 0` reads tensor memory `A`.
    #[test]
    fn as68_scalar_preamble_replicate_rejects_tensor_reading_stage() {
        let target = test_target();
        let cost = FusionCostModel {
            launch_overhead_us: 3.0,
            dram_bw_gb_s: 1000.0,
            dynamic_caching_union_tax: true,
        };
        let t_a = TensorId(0);
        let t_out = TensorId(1);
        let v_saved = ValId(0);

        // stage 0: saved = A[0] (ControlOrScalar, reads tensor A, writes scalar ValId(0))
        let mut s0 = mk_stage(
            0,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![t_a],
            vec![],
            4,
        );
        s0.stage.node.kind = ScheduledNodeKind::ControlOrScalar {
            block: seismic_loop_ir::Block {
                scope: seismic_loop_ir::ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        };
        s0.writes_vals = vec![v_saved];

        // stage 1: A[0] = 7 (GridBoundary — forces a launch cut, overwrites A)
        let s1 = mk_stage(
            1,
            StagePattern::GridBoundary,
            StageAccess::Root,
            1,
            vec![],
            vec![t_a],
            4,
        );

        // stage 2: out = saved (consumes scalar ValId(0) across the cut)
        let mut s2 = mk_stage(
            2,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![t_out],
            4,
        );
        s2.reads_vals = vec![v_saved];

        let dag = StageDag::from_stages(vec![s0, s1, s2]).expect("dag");
        let (plan, _) = partition_and_fuse_dag_with_geometry(
            &dag,
            &target,
            &cost,
            &TargetPhysics::reference_for_tests(),
            &StructuralLoweringCompat,
        )
        .expect("partition_and_fuse_dag_with_geometry");

        for launch in &plan.launches {
            assert!(
                !launch
                    .applied_rules
                    .iter()
                    .any(|&(src, _, rule)| src == 0 && rule == FusionRule::ScalarPreambleReplicate),
                "AS-68: tensor-reading stage 0 (saved = A[0]) must NEVER be replicated via ScalarPreambleReplicate"
            );
        }
    }

    /// AS-68r witness: a pure-scalar preamble (`derived = saved + 1`) whose free SSA
    /// input (`saved`) is produced by a non-replicable stage (`saved = A[0]`) must NOT
    /// be replicated into a downstream launch; when its upstream SSA producer IS a
    /// pure-scalar preamble (`base = N * 2`), BOTH are co-replicated in topological order.
    #[test]
    fn as68r_scalar_preamble_requires_free_ssa_inputs_available_at_dest() {
        let target = test_target();
        let cost = FusionCostModel {
            launch_overhead_us: 3.0,
            dram_bw_gb_s: 1000.0,
            dynamic_caching_union_tax: true,
        };
        let t_a = TensorId(0);
        let t_out = TensorId(1);
        let v_saved = ValId(0);
        let v_derived = ValId(1);

        let empty_scalar_node = || ScheduledNodeKind::ControlOrScalar {
            block: seismic_loop_ir::Block {
                scope: seismic_loop_ir::ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
        };

        // Case 1: stage 0 reads tensor A (non-replicable), stage 1 is pure-scalar reading v_saved.
        let mut s0 = mk_stage(
            0,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![t_a],
            vec![],
            4,
        );
        s0.stage.node.kind = empty_scalar_node();
        s0.writes_vals = vec![v_saved];

        let mut s1 = mk_stage(
            1,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![],
            4,
        );
        s1.stage.node.kind = empty_scalar_node();
        s1.reads_vals = vec![v_saved];
        s1.writes_vals = vec![v_derived];

        let s2 = mk_stage(
            2,
            StagePattern::GridBoundary,
            StageAccess::Root,
            1,
            vec![],
            vec![t_a],
            4,
        );

        let mut s3 = mk_stage(
            3,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![t_out],
            4,
        );
        s3.reads_vals = vec![v_derived];

        let dag = StageDag::from_stages(vec![s0, s1, s2, s3]).expect("dag");
        let (plan, _) = partition_and_fuse_dag_with_geometry(
            &dag,
            &target,
            &cost,
            &TargetPhysics::reference_for_tests(),
            &StructuralLoweringCompat,
        )
        .expect("partition_and_fuse_dag_with_geometry");

        for launch in &plan.launches {
            assert!(
                !launch
                    .applied_rules
                    .iter()
                    .any(|&(src, _, rule)| src == 1 && rule == FusionRule::ScalarPreambleReplicate),
                "AS-68r: pure-scalar stage 1 depending on non-replicable stage 0 must NOT be replicated"
            );
        }

        // Case 2: stage 0 is pure-scalar (reads no tensors), stage 1 reads v_saved,
        // stage 2 anchors [0, 1] in Launch 0 (writes t_a), stage 3 is a GridBoundary
        // reading/writing t_a, and stage 4 consumes v_derived in Launch 2 -> BOTH [0, 1]
        // co-replicate in topological order.
        let mut p0 = mk_stage(
            0,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![],
            4,
        );
        p0.stage.node.kind = empty_scalar_node();
        p0.writes_vals = vec![v_saved];

        let mut p1 = mk_stage(
            1,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![],
            4,
        );
        p1.stage.node.kind = empty_scalar_node();
        p1.reads_vals = vec![v_saved];
        p1.writes_vals = vec![v_derived];

        let mut p2_anchor = mk_stage(
            2,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![t_a],
            4,
        );
        p2_anchor.reads_vals = vec![v_derived];

        let p3_boundary = mk_stage(
            3,
            StagePattern::GridBoundary,
            StageAccess::Root,
            1,
            vec![t_a],
            vec![t_a],
            4,
        );
        let mut p4_consumer = mk_stage(
            4,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![t_a],
            vec![t_out],
            4,
        );
        p4_consumer.reads_vals = vec![v_derived];

        let dag2 = StageDag::from_stages(vec![p0, p1, p2_anchor, p3_boundary, p4_consumer])
            .expect("dag2");
        let (plan2, _) = partition_and_fuse_dag_with_geometry(
            &dag2,
            &target,
            &cost,
            &TargetPhysics::reference_for_tests(),
            &StructuralLoweringCompat,
        )
        .expect("partition_and_fuse_dag_with_geometry");

        let dest_launch = plan2
            .launches
            .iter()
            .find(|l| l.stage_indices.contains(&4))
            .expect("launch containing stage 4");
        let replicated_srcs: Vec<usize> = dest_launch
            .applied_rules
            .iter()
            .filter_map(|&(src, _, rule)| {
                (rule == FusionRule::ScalarPreambleReplicate).then_some(src)
            })
            .collect();
        assert_eq!(
            replicated_srcs,
            vec![0, 1],
            "AS-68r: pure-scalar preamble chain [0 -> 1] must co-replicate in topological order"
        );
    }

    /// mv25rt #2 witness: `collect_replicable_scalar_preamble_closure` on a deep
    /// diamond scalar DAG (`v_i = v_{i-1} + v_{i-2}`, `V = 256`) must evaluate
    /// per-stage eligibility at most `2 * V` times (strictly `O(V + E)`).
    #[test]
    fn mv25rt_2_scalar_preamble_closure_linear_on_deep_diamond_dag() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingCompat {
            stage_checks: AtomicUsize,
        }
        impl LoweringCompatibility for CountingCompat {
            fn can_replicate_scalar_preamble_stage(
                &self,
                dag: &StageDag,
                stage_idx: usize,
                _consumer_stages: &[usize],
            ) -> bool {
                self.stage_checks.fetch_add(1, Ordering::Relaxed);
                self.is_pure_scalar_preamble(dag, stage_idx)
            }
        }

        const DEPTH: usize = 256;
        let mut stages = Vec::with_capacity(DEPTH + 1);
        for i in 0..DEPTH {
            let mut st = mk_stage(
                i as u32,
                StagePattern::Pointwise,
                StageAccess::Root,
                1,
                vec![],
                vec![],
                0,
            );
            st.stage.node.kind = ScheduledNodeKind::ControlOrScalar {
                block: seismic_loop_ir::Block {
                    scope: seismic_loop_ir::ControlScopeId(0),
                    domain: seismic_loop_ir::WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
            };
            st.writes_vals = vec![ValId(i as u32)];
            if i >= 1 {
                st.reads_vals.push(ValId((i - 1) as u32));
            }
            if i >= 2 {
                st.reads_vals.push(ValId((i - 2) as u32));
            }
            stages.push(st);
        }
        let mut consumer = mk_stage(
            DEPTH as u32,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![TensorId(0)],
            4,
        );
        consumer.reads_vals = vec![ValId((DEPTH - 1) as u32)];
        stages.push(consumer);

        let dag = StageDag::from_stages(stages).expect("diamond dag");
        let compat = CountingCompat {
            stage_checks: AtomicUsize::new(0),
        };
        let closure = collect_replicable_scalar_preamble_closure(
            &compat,
            &dag,
            DEPTH - 1,
            &[DEPTH],
            &[DEPTH],
        )
        .expect("diamond closure");
        assert_eq!(closure.len(), DEPTH);
        let checks = compat.stage_checks.load(Ordering::Relaxed);
        assert!(
            checks <= 2 * DEPTH,
            "mv25rt #2: expected O(V + E) <= {} stage checks on depth-{DEPTH} diamond, got {checks}",
            2 * DEPTH
        );
    }

    /// mnnmhv #2 witness (part A): when a producer's `Global(t_ext)` output is a
    /// caller-owned external tensor (`dag.external_tensors.contains(&t_ext)`) and
    /// all DAG consumers are fused into the producer launch, `finalize_launch_residencies`
    /// must preserve `Global(t_ext)` publication alongside `Register` forwarding
    /// (`OutputResidency::FanOut`) rather than demoting to `RegisterOnly`.
    #[test]
    fn mnnmhv_2_external_global_output_not_demoted_to_register_only() {
        let t_ext = TensorId(7);
        let v0 = ValId(0);
        let mut s0 = mk_stage(
            0,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![],
            vec![t_ext],
            64,
        );
        s0.stage.node.outputs.push(ResultEdge {
            val: v0,
            residency: ValueResidency::Global(t_ext),
            consumers: vec![],
        });
        s0.writes_vals = vec![v0];

        let mut s1 = mk_stage(
            1,
            StagePattern::Pointwise,
            StageAccess::Root,
            1,
            vec![t_ext],
            vec![TensorId(8)],
            64,
        );
        s1.reads_vals = vec![v0];

        let dag = StageDag::from_stages(vec![s0, s1])
            .expect("dag")
            .with_external_tensors(HashSet::from([t_ext]));
        let cost = FusionCostModel {
            launch_overhead_us: 3.0,
            dram_bw_gb_s: 1000.0,
            dynamic_caching_union_tax: true,
        };
        let (plan, _) = partition_and_fuse_dag_with_geometry(
            &dag,
            &test_target(),
            &cost,
            &TargetPhysics::reference_for_tests(),
            &StructuralLoweringCompat,
        )
        .expect("partition");
        assert_eq!(plan.launches.len(), 1, "stages 0 and 1 should fuse");
        let l0 = &plan.launches[0];
        let has_global_pub = l0.graph.nodes[0]
            .outputs
            .iter()
            .any(|e| e.val == v0 && e.residency == ValueResidency::Global(t_ext));
        let has_reg_fwd = l0.graph.nodes[0]
            .outputs
            .iter()
            .any(|e| e.val == v0 && e.residency == ValueResidency::Register);
        assert!(
            has_global_pub && has_reg_fwd,
            "mnnmhv #2: external Global({t_ext:?}) edge must keep Global publication alongside Register forwarding, got {:?}",
            l0.graph.nodes[0].outputs
        );
        assert!(
            l0.output_residencies.iter().any(|r| matches!(
                r.residency,
                OutputResidency::FanOut {
                    register_forwarded: true,
                    also_publish: ValueResidency::Global(t)
                } if t == t_ext
            )),
            "mnnmhv #2: expected FanOut summary preserving Global({t_ext:?}), got {:?}",
            l0.output_residencies
        );
    }

    /// Lane 132 witness: Apple M5 Pro Metal physics (`dynamic_caching_union_tax = true`,
    /// `launch_overhead_us = 1.2`, `stream_bw_gb_s = 273.0`,
    /// `max_regs_per_thread = 128`, `max_regs_per_sm = 32768`) must cleanly fuse both
    /// 2-projection (`gate + up + silu_mul`) and 3-projection (`B + C + x + epilogue`)
    /// DAGs at both decode (`M = 1`) and prefill (`M = 550`).
    #[test]
    fn metal_m5_pro_fuses_two_and_three_way_projections_with_epilogue_at_decode_and_prefill() {
        let mut target = test_target();
        target.name = "apple-m5-pro".to_string();
        target.max_regs_per_thread = 128;
        target.max_regs_per_sm = 32_768;
        target.reg_alloc_granularity = 4;
        target.max_smem_bytes_per_cta = 32 * 1024;
        target.max_smem_bytes_per_sm = 32 * 1024;

        let physics = TargetPhysics {
            num_sms: 20,
            l2_bytes: 24 * 1024 * 1024,
            stream_bw_gb_s: 273.0,
            vec_fp32_tflops: 12.0,
            tc_tflops: 24.0,
            tc_fma_ops_per_clk: 128.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 1.4,
            launch_overhead_us: 1.2,
            has_pdl: false,
            dynamic_caching_union_tax: true,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 200.0,
            l2_bw_gb_s: 1200.0,
            max_warps_per_sm: 32,
            max_load_vector_bytes: 16,
        };
        let cost = FusionCostModel::from_physics(&physics);

        let mk_proj = |id: u32,
                       t_x: TensorId,
                       t_w: TensorId,
                       t_out: TensorId,
                       batch_m: u32,
                       regs: u32| {
            let mut st = mk_stage(
                id,
                StagePattern::Contraction,
                StageAccess::Root,
                1,
                vec![t_x, t_w],
                vec![t_out],
                1,
            );
            st.stage.node.kind = ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(id)],
                parallel_output_axes: vec![0, 1],
            };
            st.budget.regs_per_thread = regs;
            st.block_threads = 128;
            st.batch_m = batch_m;
            st.tensor_bytes.insert(t_x, u64::from(batch_m) * 2048 * 2);
            st.tensor_bytes.insert(t_out, u64::from(batch_m) * 2048 * 2);
            st
        };

        let mk_epilogue = |id: u32,
                           producers: Vec<usize>,
                           reads: Vec<TensorId>,
                           t_out: TensorId,
                           batch_m: u32,
                           regs: u32| {
            let mut st = mk_stage(
                id,
                StagePattern::Pointwise,
                StageAccess::DisjointScatter {
                    producers,
                    disjointness: ScatterDisjointness::ProvenDisjoint {
                        injective_axes: vec![0, 1],
                    },
                },
                1,
                reads.clone(),
                vec![t_out],
                1,
            );
            st.stage.node.kind = ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(id)],
                parallel_output_axes: vec![0, 1],
            };
            st.budget.regs_per_thread = regs;
            st.block_threads = 128;
            st.batch_m = batch_m;
            for r in reads {
                st.tensor_bytes.insert(r, u64::from(batch_m) * 2048 * 2);
            }
            st.tensor_bytes.insert(t_out, u64::from(batch_m) * 2048 * 2);
            st
        };

        for &(batch_m, proj_regs, epi_regs) in &[(1u32, 48u32, 28u32), (550u32, 48u32, 32u32)] {
            // 1. 2-projection dense_expand (`gate + up + silu_mul`).
            let t_x = TensorId(0);
            let t_gate = TensorId(10);
            let t_up = TensorId(11);
            let t_out = TensorId(12);
            let gate = mk_proj(0, t_x, TensorId(1), t_gate, batch_m, proj_regs);
            let up = mk_proj(1, t_x, TensorId(2), t_up, batch_m, proj_regs);
            let silu_mul = mk_epilogue(2, vec![0, 1], vec![t_gate, t_up], t_out, batch_m, epi_regs);
            let dag2 = StageDag::from_stages(vec![gate, up, silu_mul]).expect("2-proj dag");
            let (plan2, _) = partition_and_fuse_dag_with_geometry(
                &dag2,
                &target,
                &cost,
                &physics,
                &StructuralLoweringCompat,
            )
            .expect("2-proj fusion");
            assert_eq!(
                plan2.launches.len(),
                1,
                "M={batch_m}: gate + up + silu_mul must fuse into 1 launch on Metal M5 Pro, got {} launches (cuts: {:?})",
                plan2.launches.len(),
                plan2.cuts
            );

            // 2. 3-projection short_conv_project / attention_project (`B + C + x + epilogue`).
            let t_b = TensorId(20);
            let t_c = TensorId(21);
            let t_xv = TensorId(22);
            let t_conv = TensorId(23);
            let proj_b = mk_proj(0, t_x, TensorId(3), t_b, batch_m, proj_regs);
            let proj_c = mk_proj(1, t_x, TensorId(4), t_c, batch_m, proj_regs);
            let proj_x = mk_proj(2, t_x, TensorId(5), t_xv, batch_m, proj_regs);
            let epi = mk_epilogue(
                3,
                vec![0, 1, 2],
                vec![t_b, t_c, t_xv],
                t_conv,
                batch_m,
                epi_regs,
            );
            let dag3 = StageDag::from_stages(vec![proj_b, proj_c, proj_x, epi]).expect("3-proj dag");
            let (plan3, _) = partition_and_fuse_dag_with_geometry(
                &dag3,
                &target,
                &cost,
                &physics,
                &StructuralLoweringCompat,
            )
            .expect("3-proj fusion");
            assert_eq!(
                plan3.launches.len(),
                1,
                "M={batch_m}: B + C + x + epilogue must fuse into 1 launch on Metal M5 Pro, got {} launches (cuts: {:?})",
                plan3.launches.len(),
                plan3.cuts
            );
        }
    }

    /// Wave 2B regression: realistic `dense_expand` (`gate + scale_gate + up + scale_up + glu`
    /// with 16 MB weight tensors and 256-thread initial CTA size) on both Metal M5 Pro
    /// (`max_regs_per_sm = 32768`, `dynamic_caching_union_tax = true`) and AMD V710 Vulkan
    /// (`max_regs_per_sm = 32768`, `dynamic_caching_union_tax = false`) must fuse into 1
    /// launch without artificial CTA-size quantization or union-tax temp-scratch inflation.
    #[test]
    fn dense_expand_with_weights_stays_fused_on_metal_m5_and_vulkan_v710() {
        let configs = [
            (
                "metal-m5-pro",
                TargetContext {
                    name: "metal-m5-pro".to_string(),
                    max_threads_per_cta: 1024,
                    max_ctas_per_sm: 16,
                    max_smem_bytes_per_cta: 32 * 1024,
                    max_smem_bytes_per_sm: 32 * 1024,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 4,
                    supported_subgroup_sizes: [32, 32],
                    supported_mmas: vec![],
                    supports_in_dispatch_host_poll: true,
                    supports_shared_u16: true,
                    max_grid_dim: None,
                },
                TargetPhysics {
                    num_sms: 20,
                    l2_bytes: 20 * 1024 * 1024,
                    stream_bw_gb_s: 280.0,
                    vec_fp32_tflops: 12.0,
                    tc_tflops: 32.0,
                    tc_fma_ops_per_clk: 128.0,
                    sfu_ops_per_clk: 16.0,
                    clock_ghz: 1.4,
                    launch_overhead_us: 1.2,
                    has_pdl: false,
                    dynamic_caching_union_tax: true,
                    has_opaque_cooperative_tensor: false,
                    active_operand_bytes: 2,
                    mem_latency_ns: 300.0,
                    l2_bw_gb_s: 1200.0,
                    max_warps_per_sm: 32,
                    max_load_vector_bytes: 16,
                },
            ),
            (
                "vulkan-v710",
                TargetContext {
                    name: "vulkan-v710".to_string(),
                    max_threads_per_cta: 1024,
                    max_ctas_per_sm: 16,
                    max_smem_bytes_per_cta: 32 * 1024,
                    max_smem_bytes_per_sm: 64 * 1024,
                    max_regs_per_thread: 128,
                    max_regs_per_sm: 32_768,
                    reg_alloc_granularity: 8,
                    supported_subgroup_sizes: [32, 64],
                    supported_mmas: vec![],
                    supports_in_dispatch_host_poll: false,
                    supports_shared_u16: true,
                    max_grid_dim: None,
                },
                TargetPhysics {
                    num_sms: 27,
                    l2_bytes: 64 * 1024 * 1024,
                    stream_bw_gb_s: 400.0,
                    vec_fp32_tflops: 28.0,
                    tc_tflops: 48.0,
                    tc_fma_ops_per_clk: 128.0,
                    sfu_ops_per_clk: 16.0,
                    clock_ghz: 2.0,
                    launch_overhead_us: 1.5,
                    has_pdl: false,
                    dynamic_caching_union_tax: false,
                    has_opaque_cooperative_tensor: false,
                    active_operand_bytes: 2,
                    mem_latency_ns: 350.0,
                    l2_bw_gb_s: 1800.0,
                    max_warps_per_sm: 32,
                    max_load_vector_bytes: 16,
                },
            ),
        ];

        for (label, target, physics) in configs {
            let cost = FusionCostModel::from_physics(&physics);
            let t_x = TensorId(0);
            let t_wg = TensorId(1);
            let t_wu = TensorId(2);
            let t_gsum = TensorId(3);
            let t_usum = TensorId(4);
            let t_g = TensorId(5);
            let t_u = TensorId(6);
            let t_out = TensorId(7);

            let mk_proj = |id: u32, t_w: TensorId, t_sum: TensorId| {
                let mut st = mk_stage(
                    id,
                    StagePattern::Contraction,
                    StageAccess::Root,
                    1,
                    vec![t_x, t_w],
                    vec![t_sum],
                    1,
                );
                st.stage.node.kind = ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(id)],
                    parallel_output_axes: vec![0, 1],
                };
                st.budget.regs_per_thread = 48;
                st.block_threads = 256;
                st.batch_m = 1;
                st.tensor_bytes.insert(t_x, 2048 * 2);
                st.tensor_bytes.insert(t_w, 8192 * 2048);
                st.tensor_bytes.insert(t_sum, 8192 * 4);
                st
            };
            let mk_pw = |id: u32, prods: Vec<usize>, reads: Vec<TensorId>, out: TensorId| {
                let mut st = mk_stage(
                    id,
                    StagePattern::Pointwise,
                    StageAccess::DisjointScatter {
                        producers: prods,
                        disjointness: ScatterDisjointness::ProvenDisjoint {
                            injective_axes: vec![0, 1],
                        },
                    },
                    1,
                    reads.clone(),
                    vec![out],
                    1,
                );
                st.stage.node.kind = ScheduledNodeKind::ExactOrderedParallelOut {
                    stmts: vec![StmtId(id)],
                    parallel_output_axes: vec![0, 1],
                };
                st.budget.regs_per_thread = 28;
                st.block_threads = 256;
                st.batch_m = 1;
                for r in reads {
                    st.tensor_bytes.insert(r, 8192 * 4);
                }
                st.tensor_bytes.insert(out, 8192 * 2);
                st
            };

            let dag = StageDag::from_stages(vec![
                mk_proj(0, t_wg, t_gsum),
                mk_proj(1, t_wu, t_usum),
                mk_pw(2, vec![0], vec![t_gsum], t_g),
                mk_pw(3, vec![1], vec![t_usum], t_u),
                mk_pw(4, vec![2, 3], vec![t_g, t_u], t_out),
            ])
            .expect("dense_expand dag");
            let (plan, _) = partition_and_fuse_dag_with_geometry(
                &dag,
                &target,
                &cost,
                &physics,
                &StructuralLoweringCompat,
            )
            .expect("dense_expand fusion");
            assert_eq!(
                plan.launches.len(),
                1,
                "{label}: dense_expand (gate + scale + up + scale + glu) must fuse into 1 launch, got {} (cuts: {:?})",
                plan.launches.len(),
                plan.cuts
            );
        }
    }

    #[test]
    fn recursive_three_way_segmented_merge_bills_three_activation_reads() {
        // mwvp53 #5: recursive segmented horizontal merges (`Q + K`, then `+ V`)
        // must retain per-segment activation access multiplicity (3x |X|), not
        // deduplicate `Q` and `K`'s shared activation `X` to 2x |X|.
        let target = TargetContext {
            name: "cuda-sm90".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 98304,
            max_smem_bytes_per_sm: 228 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let physics = TargetPhysics {
            num_sms: 16,
            l2_bytes: 40 * 1024 * 1024,
            stream_bw_gb_s: 1000.0,
            vec_fp32_tflops: 60.0,
            tc_tflops: 300.0,
            tc_fma_ops_per_clk: 512.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 1.8,
            launch_overhead_us: 3.0,
            has_pdl: true,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 400.0,
            l2_bw_gb_s: 2000.0,
            max_warps_per_sm: 32,
            max_load_vector_bytes: 16,
        };
        let cost = FusionCostModel::from_physics(&physics);

        let t_x = TensorId(0);
        let t_wq = TensorId(1);
        let t_wk = TensorId(2);
        let t_wv = TensorId(3);
        let t_q = TensorId(4);
        let t_k = TensorId(5);
        let t_v = TensorId(6);

        let x_bytes = 256 * 1024u64;
        let w_bytes = 16 * 1024u64;
        let out_bytes = 4 * 1024u64;

        let mk_proj = |id: u32, t_w: TensorId, t_out: TensorId, regs: u32| {
            let mut st = mk_stage(
                id,
                StagePattern::Contraction,
                StageAccess::Root,
                1,
                vec![t_x, t_w],
                vec![t_out],
                1,
            );
            st.stage.node.kind = ScheduledNodeKind::ExactOrderedParallelOut {
                stmts: vec![StmtId(id)],
                parallel_output_axes: vec![0, 1],
            };
            st.budget.regs_per_thread = regs;
            st.block_threads = 256;
            st.batch_m = 1;
            st.tensor_bytes.insert(t_x, x_bytes);
            st.tensor_bytes.insert(t_w, w_bytes);
            st.tensor_bytes.insert(t_out, out_bytes);
            st
        };

        // Q and K each fit high occupancy (regs=48 -> eta_a = 1.0).
        // V has higher register demand (regs=192 -> 1 CTA = 8 warps -> eta_merged < 1.0),
        // so merging `(Q + K) + V` incurs occupancy overhead strictly proportional to `bytes_a`
        // (2x |X| vs deduplicated 1x |X|).
        let dag = StageDag::from_stages(vec![
            mk_proj(0, t_wq, t_q, 48),
            mk_proj(1, t_wk, t_k, 48),
            mk_proj(2, t_wv, t_v, 192),
        ])
        .expect("qkv dag");

        let mk_group = |members: Vec<usize>, segments: Vec<Vec<usize>>, regs: u32| {
            let ds = &dag.stages[members[0]];
            let mut budget = ds.budget;
            budget.regs_per_thread = regs;
            FusionGroup {
                alive: true,
                members,
                segments,
                applied_rules: Vec::new(),
                budget,
                reg_breakdown: RegisterBreakdown {
                    shared_addr_regs: regs,
                    persistent_acc_regs: 0,
                    temp_scratch_regs: 0,
                },
                block_threads: 256,
                mapping: ds.stage.node.mapping,
                max_split_k: 1,
                slices: Vec::new(),
                reads_tensors: vec![t_x, t_wq, t_wk],
                writes_tensors: vec![t_q, t_k],
                has_contraction: true,
                has_grid_boundary: false,
                dominant_pattern: StagePattern::Contraction,
            }
        };

        // Group 0 = (Q + K) with 2 independent horizontal segments `[[0], [1]]`; Group 1 = V `[[2]]`.
        let groups_two_seg = vec![
            mk_group(vec![0, 1], vec![vec![0], vec![1]], 48),
            mk_group(vec![2], vec![vec![2]], 192),
        ];
        // Hypothetical buggy deduplicated Group 0 = (Q + K) collapsed into 1 segment `[[0, 1]]`.
        let groups_one_seg = vec![
            mk_group(vec![0, 1], vec![vec![0, 1]], 48),
            mk_group(vec![2], vec![vec![2]], 192),
        ];
        let reach_from = dag.reach_from[..2].to_vec();
        let reach_to = dag.reach_to[..2].to_vec();

        let cand_two_seg = evaluate_group_merge(
            &dag,
            &groups_two_seg,
            &reach_from,
            &reach_to,
            0,
            1,
            &target,
            &cost,
            &physics,
            &StructuralLoweringCompat,
        )
        .expect("3-way segmented merge candidate");
        let cand_one_seg = evaluate_group_merge(
            &dag,
            &groups_one_seg,
            &reach_from,
            &reach_to,
            0,
            1,
            &target,
            &cost,
            &physics,
            &StructuralLoweringCompat,
        )
        .expect("1-seg baseline candidate");

        // With 2 segments in (Q + K), `(Q + K) + V` bills 3x `x_bytes` instead of 2x `x_bytes`,
        // so its occupancy penalty is strictly higher (score_ns strictly lower by the exact
        // extra `x_bytes` occupancy overhead).
        assert!(
            cand_two_seg.score_ns < cand_one_seg.score_ns,
            "3-way segmented merge (Q+K)+V must bill 3x activation reads (higher occupancy penalty than deduplicated 2x): 3x score={} ns vs 2x score={} ns",
            cand_two_seg.score_ns,
            cand_one_seg.score_ns
        );
    }

    #[test]
    fn vertical_raw_plus_war_or_waw_hazard_blocks_fusion() {
        let target = test_target();
        let cost = FusionCostModel {
            launch_overhead_us: 3.0,
            dram_bw_gb_s: 1000.0,
            dynamic_caching_union_tax: false,
        };
        let t_x = TensorId(1);
        let t_w = TensorId(2);
        let t_y = TensorId(3);
        let t_out = TensorId(4);

        // Case 1: Producer `Y = X @ W` followed by in-place consumer `X = Y + X`.
        // Carries BOTH `Raw(Y)` and `War(X)` across the stage pair.
        let mut prod_war = mk_stage(
            0,
            StagePattern::Contraction,
            StageAccess::Root,
            1,
            vec![t_x, t_w],
            vec![t_y],
            1,
        );
        prod_war.tensor_bytes.insert(t_x, 64 * 1024);
        prod_war.tensor_bytes.insert(t_w, 64 * 1024);
        prod_war.tensor_bytes.insert(t_y, 64 * 1024);

        let cons_access = StageAccess::DisjointScatter {
            producers: vec![0],
            disjointness: ScatterDisjointness::ProvenDisjoint {
                injective_axes: vec![0],
            },
        };
        let mut cons_war = mk_stage(
            1,
            StagePattern::Pointwise,
            cons_access.clone(),
            1,
            vec![t_y, t_x],
            vec![t_x],
            1,
        );
        cons_war.tensor_bytes.insert(t_y, 64 * 1024);
        cons_war.tensor_bytes.insert(t_x, 64 * 1024);

        let dag_war = StageDag::from_stages(vec![prod_war.clone(), cons_war]).expect("war dag");
        assert!(
            dag_war
                .edges
                .iter()
                .any(|e| e.kind == DependencyEdgeKind::Raw && e.tensor == Some(t_y)),
            "expected Raw edge on Y"
        );
        assert!(
            dag_war
                .edges
                .iter()
                .any(|e| e.kind == DependencyEdgeKind::War && e.tensor == Some(t_x)),
            "expected War edge on X"
        );
        let part_war = partition_and_fuse_dag(&dag_war, &target, &cost).expect("war plan");
        assert_eq!(
            part_war.launches.len(),
            2,
            "producer-consumer pair with both Raw(Y) and in-place War(X) MUST NOT fuse"
        );

        // Case 2: Producer writes `(Y, X)` and consumer reads `Y` and overwrites `X` -> `Raw(Y)` + `Waw(X)`.
        let mut prod_waw = prod_war.clone();
        prod_waw.writes_tensors.push(t_x);
        let mut cons_waw = mk_stage(
            1,
            StagePattern::Pointwise,
            cons_access.clone(),
            1,
            vec![t_y],
            vec![t_x],
            1,
        );
        cons_waw.tensor_bytes.insert(t_y, 64 * 1024);
        cons_waw.tensor_bytes.insert(t_x, 64 * 1024);

        let dag_waw = StageDag::from_stages(vec![prod_waw, cons_waw]).expect("waw dag");
        assert!(
            dag_waw
                .edges
                .iter()
                .any(|e| e.kind == DependencyEdgeKind::Waw && e.tensor == Some(t_x)),
            "expected Waw edge on X"
        );
        let part_waw = partition_and_fuse_dag(&dag_waw, &target, &cost).expect("waw plan");
        assert_eq!(
            part_waw.launches.len(),
            2,
            "producer-consumer pair with both Raw(Y) and Waw(X) MUST NOT fuse"
        );

        // Control: distinct output tensor `Out = Y + X` (no WAR/WAW) DOES fuse.
        let mut cons_clean = mk_stage(
            1,
            StagePattern::Pointwise,
            cons_access,
            1,
            vec![t_y, t_x],
            vec![t_out],
            1,
        );
        cons_clean.tensor_bytes.insert(t_y, 64 * 1024);
        cons_clean.tensor_bytes.insert(t_x, 64 * 1024);
        cons_clean.tensor_bytes.insert(t_out, 64 * 1024);

        let dag_clean = StageDag::from_stages(vec![prod_war, cons_clean]).expect("clean dag");
        let part_clean = partition_and_fuse_dag(&dag_clean, &target, &cost).expect("clean plan");
        assert_eq!(
            part_clean.launches.len(),
            1,
            "clean producer-consumer pair without WAR/WAW should still fuse"
        );
    }
}
