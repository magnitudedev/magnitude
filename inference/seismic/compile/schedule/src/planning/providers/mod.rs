//! Vertical op-family providers for the unified Seismic consuming pipeline.
//!
//! Each provider consumes typed [`PlanGraph`] operations, [`ValEquiv`] facts,
//! [`seismic_operand::DeviceSpec`], and [`seismic_operand::PlaneAccessRecipe`]s, and
//! emits typed [`ExecutableAlternative`]s carrying their typed execution
//! payload, phase/launch structure, [`SelectedPlanePlan`]s, [`LocalTempRequest`]s,
//! [`CandidateEligibility`], [`ProofObligation`]s, [`crate::TensorBindRequirement`]s, and
//! [`PhysicalCandidateSpec`] — never owning private SMEM allocators, duplicate
//! legality checks, or string-dispatched `variant_id`s.

pub mod contract_map;
pub mod ordered_protocol;
pub mod reduce_attention;
pub mod scan_wy;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;

use seismic_measure::links::{
    CollectiveAlgorithm, LinkTransportKind as CollectiveTransport,
};
use seismic_lang::ids::RepresentationId;
use seismic_loop_ir::SymExpr;
use seismic_operand::layout::LinearLayoutF2;
use seismic_operand::recipe::SelectedPlanePlan;
use seismic_operand::views::NarrowingTarget;
use seismic_operand::{DeviceSpec, ExecutableOperandRecipe};

use crate::planner::{
    validate_physical_candidate_legality, CandidateEligibility, DagMaterializationEdge,
    PhysicalCandidateSpec,
};
use crate::scratch::{DerivedFence, DerivedFenceScope, LaunchLocalSmemLayout, LocalTempRequest};
use crate::planning::plan_graph::IndexedAccessCollisionLaw;
use crate::planning::protocol::ProtocolNodeId;
use crate::planning::region_compose::{ProofObligation, ValEquiv};
use crate::{
    ExecutionMapping, MultiRowWarpMapping, PartialMergeSpec, SplitReduceSpec, TilePipelineSpec,
};

use self::contract_map::ContractForm;
use self::ordered_protocol::{OrderedRegionReason, ProtocolExecutionMode};
use self::reduce_attention::{DecodeAttentionConfig, Fa2TileConfig};
use self::scan_wy::MatrixWyPhasePlan;

fn linear_thread_capacity(device: &DeviceSpec) -> u32 {
    let limits = device.limits();
    limits.max_threads_per_cta.min(limits.max_local_size[0])
}

fn whole_subgroups_per_cta(device: &DeviceSpec, sg: u32) -> u32 {
    let limits = device.limits();
    let threads = linear_thread_capacity(device);
    let count = (threads / sg).min(limits.max_subgroups_per_cta.unwrap_or(u32::MAX));
    limits.residency.reported().map_or(count, |r| count.min(r.max_warps_per_sm))
}

/// Shared read-only planning context passed to every vertical op-family provider.
pub struct ProviderPlanContext<'a> {
    pub device: &'a DeviceSpec,
    pub val_equiv: &'a ValEquiv,
    pub is_prefill: bool,
    pub exact_precision: bool,
}

impl<'a> ProviderPlanContext<'a> {
    /// Active live [`ProductionProviderMask`] governing frontier construction on
    /// this thread.
    pub fn active_provider_mask(&self) -> ProductionProviderMask {
        active_production_provider_mask()
    }

    /// Execute `f` with `self` under an explicit [`ProductionProviderMask`].
    pub fn with_provider_mask<R>(
        &self,
        mask: ProductionProviderMask,
        f: impl FnOnce(&Self) -> R,
    ) -> R {
        with_production_provider_mask(mask, || f(self))
    }

    /// Pair a produced [`FeasibleFrontier`] with its machine-checked
    /// [`FrontierOptimalityScope`] against `self.device` and the frontier's
    /// stamped [`FeasibleFrontier::provider_mask`].
    pub fn certify_frontier(&self, frontier: FeasibleFrontier) -> CertifiedFrontier {
        frontier.certify(self.device)
    }
}

/// Complete executable realization for a Tensor Core MMA contraction, committed
/// BEFORE search and consumed exhaustively by the emitter with ZERO post-search
/// recipe re-derivation, tile enlargement, or swizzle/stage mutation.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct ContractMmaRealization {
    pub contract_map: crate::ContractionMap,
    pub a_recipe: ExecutableOperandRecipe,
    pub b_recipe: ExecutableOperandRecipe,
    pub tile_pipeline: TilePipelineSpec,
    pub mapping: ExecutionMapping,
    pub use_cp_async: bool,
    pub streaming_loads: bool,
    pub smem_swizzle: Option<LinearLayoutF2>,
    pub symbolic_grid: [SymExpr; 3],
}

/// Cooperating CTAs split a dense F32 accumulation into contiguous K slices.
/// The first launch writes P[M,G,N,S] at logical Z = g*S + s. The second
/// consumes all S contributions at Z = g and applies the source epilogue.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct ContractSplit {
    pub partitions: u32,
    pub partial_grid: [SymExpr; 3],
}

/// Single-owner launch compatibility key for coupled contractions sharing one
/// physical GPU/CPU launch (`fuse_coupled_group_frontiers`,
/// `probe_single_launch_admission`, and `compile::build_tiled_contraction_launch`).
/// Two coupled contractions on the same launch are legal iff their keys match.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoupledContractLaunchKey {
    TensorCoreMma {
        tile_pipeline: Box<TilePipelineSpec>,
        symbolic_grid: [SymExpr; 3],
        mapping: ExecutionMapping,
    },
    MultiRowWarp {
        mrw_mapping: std::sync::Arc<MultiRowWarpMapping>,
        symbolic_grid: [SymExpr; 3],
        split: Option<ContractSplit>,
        mapping: ExecutionMapping,
    },
    ExactSerial,
}

impl CoupledContractLaunchKey {
    pub fn from_contract_payload(payload: &ContractMapPayload) -> Option<Self> {
        match payload {
            ContractMapPayload::ContractTensorCoreMma { realization, .. } => {
                Some(Self::TensorCoreMma {
                    tile_pipeline: Box::new(realization.tile_pipeline.clone()),
                    symbolic_grid: realization.symbolic_grid.clone(),
                    mapping: realization.mapping,
                })
            }
            ContractMapPayload::ContractMultiRowWarp { realization, .. } => {
                Some(Self::MultiRowWarp {
                    mrw_mapping: std::sync::Arc::clone(&realization.mrw_mapping),
                    symbolic_grid: realization.symbolic_grid.clone(),
                    split: realization.split.clone(),
                    mapping: realization.mapping,
                })
            }
            ContractMapPayload::ContractExactSerial { .. } => Some(Self::ExactSerial),
            _ => None,
        }
    }

    pub fn from_payload(payload: &TypedOpExecutionPayload) -> Option<Self> {
        match payload {
            TypedOpExecutionPayload::ContractMap(p) => Self::from_contract_payload(p),
            _ => None,
        }
    }
}

impl ContractSplit {
    /// Normalize out the runtime-parameterized partition count and partial grid
    /// so all `partitions >= 2` of the same tile hash to the same code/resource
    /// family digest (`Code Identity` / `Resource Identity`).
    pub fn without_partitions(&self) -> Self {
        Self {
            partitions: 0,
            partial_grid: [
                seismic_loop_ir::SymExpr::Const(0),
                seismic_loop_ir::SymExpr::Const(0),
                seismic_loop_ir::SymExpr::Const(0),
            ],
        }
    }

    /// The index is local to this contraction, independent of preceding work.
    pub fn role(&self, local_launch_index: u32) -> crate::SplitReduceRole {
        match local_launch_index {
            0 => crate::SplitReduceRole::Partial,
            1 => crate::SplitReduceRole::Merge,
            _ => panic!("a split contraction has exactly two launches"),
        }
    }
}

/// Complete executable realization for a Multi-Row-Warp vector contraction,
/// committed BEFORE search and consumed exhaustively by the emitter.
#[derive(Clone, Debug, PartialEq)]
pub struct ContractMrwRealization {
    pub contract_map: crate::ContractionMap,
    pub a_recipe: ExecutableOperandRecipe,
    pub b_recipe: ExecutableOperandRecipe,
    pub tile_k: u32,
    pub mapping: ExecutionMapping,
    /// The launch and its source records share one immutable tile mapping,
    /// including the segment table when several products share the grid.
    pub mrw_mapping: std::sync::Arc<MultiRowWarpMapping>,
    pub split: Option<ContractSplit>,
    /// Output grid for direct execution or the merge of split partials.
    pub symbolic_grid: [SymExpr; 3],
}

impl ContractMrwRealization {
    /// Each lane walks all K in order and directly consumes the original
    /// activations. Neither a cross-lane sum nor a split merge is involved.
    pub fn preserves_exact_order(&self) -> bool {
        use seismic_lang::{registry::RepresentationKind, types::DType};
        matches!(self.mapping, ExecutionMapping::CpuSimd { .. })
            && self.mrw_mapping.row_layout == crate::WarpRowLayout::LanePerRow
            && self.split.is_none()
            && self.contract_map.batched_rank3.is_none()
            && matches!(self.a_recipe.format().kind(), RepresentationKind::Dense(DType::F32))
            && matches!(self.b_recipe.format().kind(), RepresentationKind::PackedRows(_))
    }
}

/// Complete executable realization for a partitioned multi-partial reduction,
/// committed BEFORE search and consumed exhaustively by the emitter.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct PartitionedReduceRealization {
    pub merge: PartialMergeSpec,
    pub split_reduce: Option<SplitReduceSpec>,
    pub mapping: ExecutionMapping,
    pub symbolic_grid: [SymExpr; 3],
    pub block_threads: u32,
    pub subgroup_width: u32,
}

/// Typed execution payload for `contract_map` alternatives.
#[derive(Clone, Debug, PartialEq)]
pub enum ContractMapPayload {
    ContractTensorCoreMma {
        form: ContractForm,
        mma_target: NarrowingTarget,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        block_threads: u32,
        realization: Box<ContractMmaRealization>,
    },
    ContractMultiRowWarp {
        form: ContractForm,
        rows_per_warp: u32,
        warps_per_cta: u32,
        block_threads: u32,
        realization: Box<ContractMrwRealization>,
    },
    ContractExactSerial {
        form: ContractForm,
        block_threads: u32,
    },
    Map {
        vectorized: bool,
        elems_per_thread: u32,
        block_threads: u32,
        grid_strided: bool,
    },
    IndexedAccess {
        collision_law: IndexedAccessCollisionLaw,
        vectorized: bool,
        elems_per_thread: u32,
        block_threads: u32,
        grid_strided: bool,
    },
}

/// Typed execution payload for `reduce_attention` alternatives.
#[derive(Clone, Debug, PartialEq)]
pub enum ReduceAttentionPayload {
    Fa2Prefill(Fa2TileConfig),
    DecodeSplitKv(DecodeAttentionConfig),
    PreparedKNorm {
        head_dim_max_cap: u64,
        block_threads: u32,
        subgroup_width: u32,
        normed_smem_offset: u32,
        normed_smem_bytes: u32,
    },
    ProgressiveReadout {
        p_planes: u8,
        preserves_exact_order: bool,
        block_threads: u32,
        subgroup_width: u32,
    },
    PartitionedReduce(Box<PartitionedReduceRealization>),
}

/// Typed execution payload for `scan_wy` alternatives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScanWyPayload {
    MatrixChunkedWy(Box<MatrixWyPhasePlan>),
    TokenByToken {
        block_threads: u32,
        subgroup_width: u32,
        /// Static row backing in elements. Zero means global state.
        row_capacity: u32,
    },
}

/// Typed execution payload for `ordered_protocol` alternatives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OrderedProtocolPayload {
    Protocol {
        mode: ProtocolExecutionMode,
        topo_order: Vec<ProtocolNodeId>,
    },
    Collective {
        algorithm: CollectiveAlgorithm,
        transport: CollectiveTransport,
        deterministic_order: bool,
        block_threads: u32,
    },
    OrderedRegion {
        primary_reason: OrderedRegionReason,
        all_reasons: Vec<OrderedRegionReason>,
        block_threads: u32,
    },
}

/// Typed execution payload for step-DAG region proposals during global cut search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionCompositePayload {
    pub node_indices: Vec<usize>,
    pub is_horizontal_sibling: bool,
    pub equal_col_extent: bool,
}

/// Exhaustive typed execution payload carried by [`ExecutableAlternative`].
///
/// Backend lowerers and schedulers dispatch strictly on this typed enum —
/// never on string `provider_name` or `variant_id` labels.
#[derive(Clone, Debug, PartialEq)]
pub enum TypedOpExecutionPayload {
    ContractMap(ContractMapPayload),
    ReduceAttention(ReduceAttentionPayload),
    ScanWy(ScanWyPayload),
    OrderedProtocol(OrderedProtocolPayload),
    RegionComposite(RegionCompositePayload),
}

// ============================================================================
// Authoritative Production Provider Registry & Live Provider Mask
// ============================================================================

/// Exhaustive, authoritative identity of every real vertical production provider
/// in `seismic-schedule`.
///
/// Single owner shared between production frontier construction
/// ([`FeasibleFrontier::from_candidates`]) and closed capability grammar
/// certification ([`crate::planning::capability_grammar`]). Every
/// [`TypedOpExecutionPayload`] maps exhaustively to exactly one
/// [`ProductionProviderId`] via [`TypedOpExecutionPayload::production_provider_id`].
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ProductionProviderId {
    // --- Contraction (`providers/contract_map.rs`) ---
    /// GPU Tensor Core / Metal simdgroup / Metal NAX / Vulkan cooperative-matrix tiled MMA.
    ContractTensorCoreMma,
    /// CPU stateful thread-matrix contraction (e.g., x86_64 Intel AMX).
    ContractCpuMatrix,
    /// Subgroup-cooperative multi-row-warp / CPU-SIMD vector contraction.
    ContractMultiRowWarp,
    /// Multi-launch Split-K contraction (partial K-slices + merge).
    ContractSplitK,
    /// Exact ordered serial contraction fallback (always legal on every target).
    ContractExactSerial,

    // --- Movement & Elementwise (`providers/contract_map.rs`) ---
    /// Dense / vectorized elementwise map (`Statement::Map`).
    MovementMap,
    /// Indexed gather / scatter movement (`Statement::IndexedAccess`).
    MovementIndexedAccess,

    // --- Reduction & Attention (`providers/reduce_attention.rs`) ---
    /// FlashAttention-2 tiled prefill attention.
    AttentionFa2Prefill,
    /// Decode Split-KV attention (partial + merge).
    AttentionDecodeSplitKv,
    /// Prepared K-norm fused attention prologue.
    AttentionPreparedKNorm,
    /// Progressive readout projection.
    AttentionProgressiveReadout,
    /// Partitioned multi-partial reduction.
    ReducePartitioned,

    // --- Recurrence / Scan (`providers/scan_wy.rs`) ---
    /// Matrix-State Chunked WY recurrence scan (`Rank1Affine` / Gated Delta).
    ScanMatrixChunkedWy,
    /// Token-by-token serial recurrence scan.
    ScanTokenByToken,

    // --- Ordered / Protocol / Collective (`providers/ordered_protocol.rs`) ---
    /// Ring / publish / wait protocol execution.
    OrderedProtocol,
    /// Multi-rank collective exchange.
    OrderedCollective,
    /// Ordered effect / opaque region execution.
    OrderedRegion,

    // --- Step-DAG Region Composition (`planning/partition.rs`) ---
    /// Convex order-ideal region composition & sibling input-transform sharing.
    PartitionRegionComposite,
}

impl ProductionProviderId {
    /// Complete closed enumeration of every real production provider.
    pub const ALL: &'static [Self] = &[
        Self::ContractTensorCoreMma,
        Self::ContractCpuMatrix,
        Self::ContractMultiRowWarp,
        Self::ContractSplitK,
        Self::ContractExactSerial,
        Self::MovementMap,
        Self::MovementIndexedAccess,
        Self::AttentionFa2Prefill,
        Self::AttentionDecodeSplitKv,
        Self::AttentionPreparedKNorm,
        Self::AttentionProgressiveReadout,
        Self::ReducePartitioned,
        Self::ScanMatrixChunkedWy,
        Self::ScanTokenByToken,
        Self::OrderedProtocol,
        Self::OrderedCollective,
        Self::OrderedRegion,
        Self::PartitionRegionComposite,
    ];

    const fn bit(self) -> u32 {
        1u32 << (self as u32)
    }

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::ContractTensorCoreMma => "contract.tensor_core_mma",
            Self::ContractCpuMatrix => "contract.cpu_matrix",
            Self::ContractMultiRowWarp => "contract.multi_row_warp",
            Self::ContractSplitK => "contract.split_k",
            Self::ContractExactSerial => "contract.exact_serial",
            Self::MovementMap => "movement.map",
            Self::MovementIndexedAccess => "movement.indexed_access",
            Self::AttentionFa2Prefill => "attention.fa2_prefill",
            Self::AttentionDecodeSplitKv => "attention.decode_split_kv",
            Self::AttentionPreparedKNorm => "attention.prepared_k_norm",
            Self::AttentionProgressiveReadout => "attention.progressive_readout",
            Self::ReducePartitioned => "reduce.partitioned",
            Self::ScanMatrixChunkedWy => "scan.matrix_chunked_wy",
            Self::ScanTokenByToken => "scan.token_by_token",
            Self::OrderedProtocol => "ordered.protocol",
            Self::OrderedCollective => "ordered.collective",
            Self::OrderedRegion => "ordered.region",
            Self::PartitionRegionComposite => "partition.region_composite",
        }
    }
}

impl fmt::Display for ProductionProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.canonical_name())
    }
}

/// Compact bitmask selecting which real [`ProductionProviderId`]s are enabled
/// in production frontier proposal and capability-grammar certification.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct ProductionProviderMask(u32);

impl ProductionProviderMask {
    const ALL_BITS: u32 = (1u32 << (ProductionProviderId::ALL.len() as u32)) - 1;

    /// Every real production provider enabled (default production configuration).
    pub const ALL: Self = Self(Self::ALL_BITS);
    /// No production providers enabled.
    pub const EMPTY: Self = Self(0);

    pub fn from_enabled(providers: impl IntoIterator<Item = ProductionProviderId>) -> Self {
        let mut bits = 0u32;
        for p in providers {
            bits |= p.bit();
        }
        Self(bits & Self::ALL_BITS)
    }

    pub const fn with_enabled(self, provider: ProductionProviderId) -> Self {
        Self((self.0 | provider.bit()) & Self::ALL_BITS)
    }

    pub const fn with_disabled(self, provider: ProductionProviderId) -> Self {
        Self(self.0 & !provider.bit())
    }

    /// Keep only providers enabled in both `self` and `other`.
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub fn without(mut self, providers: impl IntoIterator<Item = ProductionProviderId>) -> Self {
        for p in providers {
            self = self.with_disabled(p);
        }
        self
    }

    /// Execute `f` on the current thread with `self` installed as the active
    /// production provider mask, restoring the prior mask on return or unwind.
    pub fn enter<R>(self, f: impl FnOnce() -> R) -> R {
        with_production_provider_mask(self, f)
    }

    /// Wrap `f` so that whichever worker thread executes it inherits `self`
    /// as its active production provider mask for the duration of `f`.
    pub fn wrap_fn<F, R>(self, f: F) -> impl FnOnce() -> R
    where
        F: FnOnce() -> R,
    {
        move || with_production_provider_mask(self, f)
    }

    pub const fn is_enabled(self, provider: ProductionProviderId) -> bool {
        (self.0 & provider.bit()) != 0
    }

    pub const fn is_all(self) -> bool {
        self.0 == Self::ALL_BITS
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub const fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    pub fn enabled_providers(self) -> impl Iterator<Item = ProductionProviderId> {
        ProductionProviderId::ALL
            .iter()
            .copied()
            .filter(move |&p| self.is_enabled(p))
    }

    pub fn disabled_providers(self) -> impl Iterator<Item = ProductionProviderId> {
        ProductionProviderId::ALL
            .iter()
            .copied()
            .filter(move |&p| !self.is_enabled(p))
    }
}

impl Default for ProductionProviderMask {
    fn default() -> Self {
        Self::ALL
    }
}

thread_local! {
    static ACTIVE_PRODUCTION_PROVIDER_MASK: Cell<ProductionProviderMask> =
        const { Cell::new(ProductionProviderMask::ALL) };
}

struct ActiveProviderMaskGuard {
    previous: ProductionProviderMask,
}

impl Drop for ActiveProviderMaskGuard {
    fn drop(&mut self) {
        ACTIVE_PRODUCTION_PROVIDER_MASK.with(|slot| slot.set(self.previous));
    }
}

/// Active production provider mask governing live frontier proposal and
/// capability-grammar certification on the current thread.
pub fn active_production_provider_mask() -> ProductionProviderMask {
    ACTIVE_PRODUCTION_PROVIDER_MASK.with(Cell::get)
}

/// Execute `f` with the live production provider registry restricted to `mask`.
///
/// Any candidate emitted by a disabled [`ProductionProviderId`] is stripped
/// from [`FeasibleFrontier::from_candidates`] with an explicit
/// [`FrontierCut::Provider`], and [`certify_active_production_menu`] certifies
/// strictly against this exact mask. Restores the prior mask even on unwind.
pub fn with_production_provider_mask<R>(
    mask: ProductionProviderMask,
    f: impl FnOnce() -> R,
) -> R {
    let previous = ACTIVE_PRODUCTION_PROVIDER_MASK.with(|slot| slot.replace(mask));
    let _guard = ActiveProviderMaskGuard { previous };
    f()
}

/// Execute `f` with a single real production provider removed from the live
/// production registry (composable with enclosing masks).
pub fn with_disabled_provider<R>(
    provider: ProductionProviderId,
    f: impl FnOnce() -> R,
) -> R {
    let next = active_production_provider_mask().with_disabled(provider);
    with_production_provider_mask(next, f)
}

/// Execute `f` with multiple real production providers removed from the live
/// production registry (composable with enclosing masks).
pub fn with_disabled_providers<R>(
    providers: impl IntoIterator<Item = ProductionProviderId>,
    f: impl FnOnce() -> R,
) -> R {
    let next = active_production_provider_mask().without(providers);
    with_production_provider_mask(next, f)
}

/// Spawn a worker thread that explicitly inherits the caller thread's current
/// [`active_production_provider_mask`].
///
/// Prevents worker threads in staffed parallel search from silently reverting
/// to [`ProductionProviderMask::ALL`] when a provider has been disabled on the
/// coordinating thread.
pub fn spawn_with_active_provider_mask<F, T>(f: F) -> std::thread::JoinHandle<T>
where
    F: FnOnce() -> T + Send + 'static,
    T: Send + 'static,
{
    let mask = active_production_provider_mask();
    std::thread::spawn(mask.wrap_fn(f))
}

/// Spawn a scoped worker thread inside `scope` that explicitly inherits the
/// caller thread's current [`active_production_provider_mask`].
pub fn scope_spawn_with_active_provider_mask<'scope, 'env, F, T>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    f: F,
) -> std::thread::ScopedJoinHandle<'scope, T>
where
    F: FnOnce() -> T + Send + 'scope,
    T: Send + 'scope,
{
    let mask = active_production_provider_mask();
    scope.spawn(mask.wrap_fn(f))
}

/// Explicit optimality scope certified for a [`FeasibleFrontier`] on a target
/// [`DeviceSpec`].
///
/// Structurally separates a **full physical-floor** menu (every legal grammar
/// family covered by an enabled real provider with emitted pipeline witnesses
/// where required, an acyclic cost-preserving translation, or a verified LP
/// weak-duality bound, AND zero open [`FrontierCut`]s) from a **restricted-menu**
/// optimum where one or more families or cuts remain open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrontierOptimalityScope {
    /// Complete closed-grammar physical-floor coverage with zero open cuts.
    FullPhysicalFloor(crate::planning::capability_grammar::CompleteMenuCertificate),
    /// Optimum restricted to the searched subset of the hardware grammar;
    /// callers MUST NOT present this as physical-floor optimality.
    RestrictedMenu {
        completeness: crate::planning::capability_grammar::MenuCompletenessCertificate,
        frontier_cuts: Vec<FrontierCut>,
    },
}

impl FrontierOptimalityScope {
    pub const fn is_full_physical_floor(&self) -> bool {
        matches!(self, Self::FullPhysicalFloor(_))
    }

    pub const fn is_restricted_menu(&self) -> bool {
        matches!(self, Self::RestrictedMenu { .. })
    }

    pub const fn complete_certificate(
        &self,
    ) -> Option<&crate::planning::capability_grammar::CompleteMenuCertificate> {
        match self {
            Self::FullPhysicalFloor(cert) => Some(cert),
            Self::RestrictedMenu { .. } => None,
        }
    }

    pub const fn incomplete_report(
        &self,
    ) -> Option<&crate::planning::capability_grammar::IncompleteMenuReport> {
        match self {
            Self::FullPhysicalFloor(_) => None,
            Self::RestrictedMenu { completeness, .. } => completeness.incomplete_report(),
        }
    }

    /// Legal capability grammar families left uncovered as explicit
    /// [`FrontierCut`] residuals (empty if all families were certified).
    pub fn open_residuals(
        &self,
    ) -> &[(
        crate::planning::capability_grammar::CapabilityGrammarFamily,
        FrontierCut,
    )] {
        match self {
            Self::FullPhysicalFloor(_) => &[],
            Self::RestrictedMenu { completeness, .. } => completeness
                .incomplete_report()
                .map_or(&[], |report| report.residuals.as_slice()),
        }
    }
}

/// Production [`FeasibleFrontier`] paired with its stamped
/// [`ProductionProviderMask`], its observed real [`ProviderCatalog`], its
/// [`MenuCompletenessCertificate`], and its explicit [`FrontierOptimalityScope`]
/// distinguishing full physical-floor coverage from a restricted-menu optimum.
#[derive(Clone, Debug)]
pub struct CertifiedFrontier {
    pub frontier: FeasibleFrontier,
    pub provider_mask: ProductionProviderMask,
    pub catalog: crate::planning::capability_grammar::ProviderCatalog,
    pub certificate: crate::planning::capability_grammar::MenuCompletenessCertificate,
    pub scope: FrontierOptimalityScope,
}

impl CertifiedFrontier {
    pub const fn is_full_physical_floor(&self) -> bool {
        self.scope.is_full_physical_floor()
    }

    pub const fn is_restricted_menu(&self) -> bool {
        self.scope.is_restricted_menu()
    }
}

/// Pair a [`FeasibleFrontier`] with its machine-checked completeness
/// certificate under `frontier.provider_mask.intersect(mask)` (never widening a
/// frontier produced under a narrower mask).
pub fn certify_frontier_with_mask(
    device: &DeviceSpec,
    frontier: FeasibleFrontier,
    mask: ProductionProviderMask,
) -> CertifiedFrontier {
    frontier.certify_with_mask(device, mask)
}

/// Build the real production [`crate::planning::capability_grammar::ProviderCatalog`]
/// for `device` from `mask`.
pub fn production_provider_catalog_for_mask(
    device: &DeviceSpec,
    mask: ProductionProviderMask,
) -> crate::planning::capability_grammar::ProviderCatalog {
    crate::planning::capability_grammar::ProviderCatalog::from_production_mask(device, mask)
}

/// Build the real production [`crate::planning::capability_grammar::ProviderCatalog`]
/// for `device` from the currently active live [`ProductionProviderMask`].
pub fn active_production_provider_catalog(
    device: &DeviceSpec,
) -> crate::planning::capability_grammar::ProviderCatalog {
    production_provider_catalog_for_mask(device, active_production_provider_mask())
}

/// Certify capability-grammar completeness on `device` directly against the
/// real production providers enabled in `mask`.
pub fn certify_production_menu_with_mask(
    device: &DeviceSpec,
    mask: ProductionProviderMask,
) -> crate::planning::capability_grammar::MenuCompletenessCertificate {
    let catalog = production_provider_catalog_for_mask(device, mask);
    crate::planning::capability_grammar::certify_production_catalog_completeness(device, &catalog)
}

/// Certify capability-grammar completeness on `device` directly against the
/// currently active live production provider registry.
pub fn certify_active_production_menu(
    device: &DeviceSpec,
) -> crate::planning::capability_grammar::MenuCompletenessCertificate {
    certify_production_menu_with_mask(device, active_production_provider_mask())
}

impl TypedOpExecutionPayload {
    /// Exhaustively classify this production execution payload into its owning
    /// [`ProductionProviderId`].
    pub fn production_provider_id(&self) -> ProductionProviderId {
        match self {
            Self::ContractMap(ContractMapPayload::ContractTensorCoreMma { realization, .. }) => {
                match realization.mapping {
                    ExecutionMapping::CpuSimd { .. } => ProductionProviderId::ContractCpuMatrix,
                    ExecutionMapping::GpuSimt { .. } => ProductionProviderId::ContractTensorCoreMma,
                }
            }
            Self::ContractMap(ContractMapPayload::ContractMultiRowWarp { realization, .. }) => {
                if realization.split.is_some() {
                    ProductionProviderId::ContractSplitK
                } else {
                    ProductionProviderId::ContractMultiRowWarp
                }
            }
            Self::ContractMap(ContractMapPayload::ContractExactSerial { .. }) => {
                ProductionProviderId::ContractExactSerial
            }
            Self::ContractMap(ContractMapPayload::Map { .. }) => {
                ProductionProviderId::MovementMap
            }
            Self::ContractMap(ContractMapPayload::IndexedAccess { .. }) => {
                ProductionProviderId::MovementIndexedAccess
            }
            Self::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(_)) => {
                ProductionProviderId::AttentionFa2Prefill
            }
            Self::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(_)) => {
                ProductionProviderId::AttentionDecodeSplitKv
            }
            Self::ReduceAttention(ReduceAttentionPayload::PreparedKNorm { .. }) => {
                ProductionProviderId::AttentionPreparedKNorm
            }
            Self::ReduceAttention(ReduceAttentionPayload::ProgressiveReadout { .. }) => {
                ProductionProviderId::AttentionProgressiveReadout
            }
            Self::ReduceAttention(ReduceAttentionPayload::PartitionedReduce(_)) => {
                ProductionProviderId::ReducePartitioned
            }
            Self::ScanWy(ScanWyPayload::MatrixChunkedWy(_)) => {
                ProductionProviderId::ScanMatrixChunkedWy
            }
            Self::ScanWy(ScanWyPayload::TokenByToken { .. }) => {
                ProductionProviderId::ScanTokenByToken
            }
            Self::OrderedProtocol(OrderedProtocolPayload::Protocol { .. }) => {
                ProductionProviderId::OrderedProtocol
            }
            Self::OrderedProtocol(OrderedProtocolPayload::Collective { .. }) => {
                ProductionProviderId::OrderedCollective
            }
            Self::OrderedProtocol(OrderedProtocolPayload::OrderedRegion { .. }) => {
                ProductionProviderId::OrderedRegion
            }
            Self::RegionComposite(_) => ProductionProviderId::PartitionRegionComposite,
        }
    }
}

/// One phase within a kernel launch, or one launch boundary within a
/// multi-launch alternative (e.g., Split-KV Partial + Merge or Split-K + Reduce).
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionPhaseSpec {
    /// Launch index within the owning alternative (`0` for single-launch kernels;
    /// `0, 1, ...` for multi-launch alternatives).
    pub launch_index: u32,
    /// Ordered phase index within `launch_index`.
    pub phase_index: u32,
    /// Diagnostic label for human inspection only (never used for redispatch).
    pub diagnostic_label: &'static str,
    /// Physical launch spec when this phase defines a distinct launch; `None`
    /// when sharing the enclosing alternative's primary `physical_spec`.
    pub launch_spec: Option<PhysicalCandidateSpec>,
}

impl ExecutionPhaseSpec {
    /// Construct a single-launch phase sharing the owning alternative's `physical_spec`.
    pub const fn single_launch(phase_index: u32, diagnostic_label: &'static str) -> Self {
        Self {
            launch_index: 0,
            phase_index,
            diagnostic_label,
            launch_spec: None,
        }
    }

    /// Construct a phase that defines a distinct kernel launch within a multi-launch alternative.
    pub fn launch(
        launch_index: u32,
        diagnostic_label: &'static str,
        launch_spec: PhysicalCandidateSpec,
    ) -> Self {
        Self {
            launch_index,
            phase_index: 0,
            diagnostic_label,
            launch_spec: Some(launch_spec),
        }
    }
}

/// Single canonical typed physical realization alternative produced by an
/// op-family provider or region proposer, retained intact through global cut
/// search and handed directly to `ScheduledKernel::from_resolved_alternative`.
///
/// Identity and executable configuration live strictly in [`Self::payload`];
/// [`Self::diagnostic_label`] is diagnostic only. Cost and rejection telemetry
/// live outside this struct so cost never mutates legality or identity.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutableAlternative {
    pub payload: TypedOpExecutionPayload,
    pub diagnostic_label: &'static str,
    pub phases: Vec<ExecutionPhaseSpec>,
    pub selected_planes: Vec<SelectedPlanePlan>,
    pub local_temps: Vec<LocalTempRequest>,
    pub eligibility: CandidateEligibility,
    pub proof_obligations: Vec<ProofObligation>,
    pub bind_requirements: Vec<crate::TensorBindRequirement>,
    pub physical_spec: PhysicalCandidateSpec,
}

/// Explicit per-launch physical payload with explicit phase membership.
///
/// Every kernel launch realized by an [`ExecutableAlternative`] carries both
/// its [`PhysicalCandidateSpec`] and the ordered [`ExecutionPhaseSpec`]s that
/// execute within that launch, eliminating ambiguity between multi-phase
/// single-launch kernels and multi-launch alternatives.
#[derive(Clone, Debug, PartialEq)]
pub struct LaunchPayloadSpec {
    /// Zero-based launch index within the owning alternative.
    pub launch_index: u32,
    /// Physical launch spec for this kernel launch.
    pub physical_spec: PhysicalCandidateSpec,
    /// Ordered phases executing within this launch (`phase.launch_index == launch_index`).
    pub phases: Vec<ExecutionPhaseSpec>,
}

impl ExecutableAlternative {
    /// Owning real production provider for this alternative.
    pub fn production_provider_id(&self) -> ProductionProviderId {
        self.payload.production_provider_id()
    }

    /// All kernel launches realized by this alternative, in ascending
    /// `launch_index` order, each carrying its explicit physical launch spec
    /// and the ordered phases executing inside that launch.
    ///
    /// # Panics
    /// Panics if a phase declares `launch_index > 0` without providing a
    /// `launch_spec` on any phase belonging to that launch (preventing silent
    /// launch erasure in multi-launch alternatives).
    pub fn launch_payloads(&self) -> Vec<LaunchPayloadSpec> {
        if self.phases.is_empty() {
            return vec![LaunchPayloadSpec {
                launch_index: 0,
                physical_spec: self.physical_spec.clone(),
                phases: Vec::new(),
            }];
        }

        let mut by_launch: BTreeMap<u32, Vec<ExecutionPhaseSpec>> = BTreeMap::new();
        for phase in &self.phases {
            by_launch
                .entry(phase.launch_index)
                .or_default()
                .push(phase.clone());
        }

        let mut launches = Vec::with_capacity(by_launch.len());
        for (launch_index, mut phases) in by_launch {
            phases.sort_by_key(|p| p.phase_index);
            let explicit_spec = phases.iter().find_map(|p| p.launch_spec.clone());
            let physical_spec = match explicit_spec {
                Some(spec) => spec,
                None if launch_index == 0 => self.physical_spec.clone(),
                None => panic!(
                    "ExecutableAlternative '{}' declares phase(s) for launch_index={} without an explicit launch_spec",
                    self.diagnostic_label, launch_index
                ),
            };
            launches.push(LaunchPayloadSpec {
                launch_index,
                physical_spec,
                phases,
            });
        }
        launches
    }

    /// All physical launch specs realized by this alternative, in topological
    /// launch order.
    pub fn launch_specs(&self) -> Vec<PhysicalCandidateSpec> {
        self.launch_payloads()
            .into_iter()
            .map(|l| l.physical_spec)
            .collect()
    }

    /// Total kernel launches issued by this alternative (strictly separate from region count).
    pub fn launch_count(&self) -> usize {
        self.launch_specs()
            .iter()
            .map(|l| l.launch_count.max(1) as usize)
            .sum()
    }

    /// Peak CTA-local SMEM bytes across all launches in this alternative.
    pub fn peak_smem_bytes(&self) -> u64 {
        self.launch_specs()
            .iter()
            .map(|l| u64::from(l.smem_bytes))
            .max()
            .unwrap_or(0)
    }

    /// Peak registers per thread across all launches in this alternative.
    pub fn peak_regs_per_thread(&self) -> u32 {
        self.launch_specs()
            .iter()
            .map(|l| l.regs_per_thread)
            .max()
            .unwrap_or(0)
    }

    /// Total dynamic CTA barriers across all launches in this alternative.
    pub fn total_barrier_count(&self) -> crate::planner::EventDemand {
        self.launch_specs().iter().fold(crate::planner::EventDemand::Exact(0), |n, l| {
            n.combine(l.dynamic_barriers_per_cta)
        })
    }
}

// ============================================================================
// Symbolic Dimension Bounds (Legality & Resource Proofs vs Cost Estimates)
// ============================================================================

/// An extent proven by a constant or a singleton interval, including zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExactExtent(u64);

/// Conservative interval for an unresolved nonnegative dimension. Expressions
/// and correlations remain on the source operation, not in this projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SymbolicDomain {
    divisor: u64,
    lo: u64,
    hi: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Extent {
    Exact(ExactExtent),
    Symbolic(SymbolicDomain),
}

/// A probe never strengthens a domain. A structural coordinate can construct
/// a candidate but carries no price, eligibility proof or launch permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExtentProbe {
    extent: Extent,
    coordinate: Coordinate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Coordinate {
    Served(u64),
    Structural(u64),
}

impl ExtentProbe {
    pub const fn extent(self) -> Extent {
        self.extent
    }

    pub const fn point(self) -> u64 {
        match self.coordinate {
            Coordinate::Served(n) | Coordinate::Structural(n) => n,
        }
    }

    pub fn point_u32(self) -> Result<u32, String> {
        u32::try_from(self.point()).map_err(|_| format!("extent {self:?} exceeds u32"))
    }

    pub const fn priced(self) -> Option<u64> {
        match self.coordinate {
            Coordinate::Served(n) => Some(n),
            Coordinate::Structural(_) => None,
        }
    }
}

impl Extent {
    pub const fn exact_value(n: u64) -> Self {
        Self::Exact(ExactExtent(n))
    }

    pub const fn unbounded() -> Self {
        Self::Symbolic(SymbolicDomain { lo: 0, hi: None, divisor: 1 })
    }

    pub const fn interval(lo: u64, hi: Option<u64>) -> Self {
        if let Some(h) = hi {
            assert!(lo <= h, "empty extent interval");
            if lo == h {
                return Self::exact_value(lo);
            }
        }
        Self::Symbolic(SymbolicDomain { lo, hi, divisor: 1 })
    }

    pub const fn exact(self) -> Option<u64> {
        match self {
            Self::Exact(ExactExtent(n)) => Some(n),
            Self::Symbolic(_) => None,
        }
    }

    pub const fn lower(self) -> u64 {
        match self {
            Self::Exact(ExactExtent(n)) => n,
            Self::Symbolic(domain) => domain.lo,
        }
    }

    pub const fn upper(self) -> Option<u64> {
        match self {
            Self::Exact(ExactExtent(n)) => Some(n),
            Self::Symbolic(domain) => domain.hi,
        }
    }

    pub fn contains(self, n: u64) -> bool {
        match self {
            Self::Exact(ExactExtent(value)) => value == n,
            Self::Symbolic(domain) => n >= domain.lo
                && domain.hi.is_none_or(|hi| n <= hi)
                && n % domain.divisor == 0,
        }
    }

    pub fn overlaps_eligibility(self, elig: &CandidateEligibility) -> bool {
        if let Self::Symbolic(domain) = self {
            if domain.divisor > 1 {
                let Some(divisibility) = super::region_compose::checked_lcm(
                    domain.divisor, elig.divisibility,
                ) else {
                    return false;
                };
                return CandidateEligibility {
                    divisibility,
                    min_extent: elig.min_extent,
                    max_extent: elig.max_extent,
                }.intersects(domain.lo, domain.hi);
            }
        }
        elig.intersects(self.lower(), self.upper())
    }

    /// Only an explicit workload coordinate or proof can supply a price.
    /// Callers must derive supplied coordinates from one joint assignment.
    pub fn probe(self, served: Option<u64>) -> ExtentProbe {
        if let Some(n) = self.exact().or_else(|| served.filter(|&n| self.contains(n))) {
            return ExtentProbe { extent: self, coordinate: Coordinate::Served(n) };
        }
        self.structural_probe(self.lower().max(1))
    }

    pub fn structural_probe(self, point: u64) -> ExtentProbe {
        let coordinate = match self {
            Self::Exact(ExactExtent(n)) => Coordinate::Served(n),
            Self::Symbolic(_) if self.contains(point) => Coordinate::Structural(point),
            Self::Symbolic(domain) => Coordinate::Structural(domain.lo.max(domain.divisor)),
        };
        ExtentProbe { extent: self, coordinate }
    }

    /// Arithmetic is over nonnegative extents. Unsupported signed intermediates,
    /// overflow or a possibly zero divisor cannot establish a singleton.
    pub fn from_sym_expr(expr: &SymExpr, facts: &ValEquiv) -> Self {
        Self::derive(expr, facts).unwrap_or_else(Self::unbounded)
    }

    pub(super) fn pure_to_sym_with_facts(
        expr: &seismic_loop_ir::PureExpr,
        facts: &ValEquiv,
    ) -> Option<SymExpr> {
        seismic_loop_ir::analysis::pure_to_sym_checked(
            expr,
            &|v| Some(SymExpr::Param(v)),
            &|sym| {
                let ext = Self::from_sym_expr(sym, facts);
                let hi = ext.upper()?;
                Some((i128::from(ext.lower()), i128::from(hi)))
            },
        )
    }

    fn derive(expr: &SymExpr, facts: &ValEquiv) -> Option<Self> {
        use SymExpr::*;
        let (a, b) = match expr {
            Const(n) => return u64::try_from(*n).ok().map(Self::exact_value),
            Param(id) => {
                let (lo, hi) = facts.bounds_of(*id).unwrap_or_default();
                let divisor = facts.divisibility_of(*id).unwrap_or(1);
                let lo = lo.unwrap_or(0).div_ceil(divisor).checked_mul(divisor)?;
                let hi = hi.map(|n| n - n % divisor);
                // ValEquiv::check_consistency diagnoses contradictory facts.
                if hi.is_some_and(|n| n < lo) {
                    return None;
                }
                if hi == Some(lo) {
                    return Some(Self::exact_value(lo));
                }
                return Some(Self::Symbolic(SymbolicDomain { lo, hi, divisor }));
            }
            Axis(_) | Extent { .. } => return None,
            Add(a, b) | Sub(a, b) | Mul(a, b) | FloorDiv(a, b)
            | CeilDiv(a, b) | Min(a, b) | Max(a, b) => {
                (Self::derive(a, facts)?, Self::derive(b, facts)?)
            }
        };
        let (lo, hi) = (a.lower(), a.upper());
        let (lower, upper) = (b.lower(), b.upper());
        let both = hi.zip(upper);
        Some(match expr {
            Add(..) => Self::interval(lo.checked_add(lower)?, both.and_then(|(x,y)| x.checked_add(y))),
            Sub(..) => Self::interval(lo.checked_sub(upper?)?, hi.and_then(|x| x.checked_sub(lower))),
            Mul(..) => a.times(b)?,
            Min(..) => Self::interval(lo.min(lower), match both {
                Some((x,y)) => Some(x.min(y)),
                None => hi.or(upper),
            }),
            Max(..) => Self::interval(lo.max(lower), both.map(|(x,y)| x.max(y))),
            FloorDiv(..) | CeilDiv(..) if lower > 0 => {
                let div = |x: u64, y| if matches!(expr, CeilDiv(..)) { x.div_ceil(y) } else { x / y };
                Self::interval(upper.map_or(0, |y| div(lo, y)), hi.map(|x| div(x, lower)))
            }
            _ => return None,
        })
    }

    fn times(self, other: Self) -> Option<Self> {
        if self.exact() == Some(1) {
            return Some(other);
        }
        if other.exact() == Some(1) {
            return Some(self);
        }
        if self.upper() == Some(0) || other.upper() == Some(0) {
            return Some(Self::exact_value(0));
        }
        Some(Self::interval(
            self.lower().checked_mul(other.lower())?,
            self.upper().zip(other.upper()).and_then(|(x,y)| x.checked_mul(y)),
        ))
    }

    /// An empty product has one element. A zero factor has zero elements
    /// even when some other factor has no known upper bound.
    pub fn product(bounds: impl IntoIterator<Item = Self>) -> Self {
        bounds.into_iter().fold(Self::exact_value(1), |a, b| {
            a.times(b).unwrap_or_else(Self::unbounded)
        })
    }
}

// ============================================================================
// Unified Feasible Frontier & Sound Multi-Dimensional Dominance Pruning
// ============================================================================

/// Opaque typed slot index for [`SlotArena`].
///
/// Distinct newtype IDs (such as [`ProviderAlternativeId`] and
/// [`crate::planning::partition::AlternativeId`]) implement this trait so provider
/// and partition arenas share one generic [`SlotArena`] implementation while
/// preserving compile-time non-aliasing between their handle types.
pub trait ArenaId: Copy {
    fn from_index(index: usize) -> Self;
    fn to_index(self) -> usize;
}

/// Arena-scoped handle into [`ProviderAlternativeArena`].
///
/// Distinct from [`crate::planning::partition::AlternativeId`] so provider-local
/// frontier handles can NEVER be aliased or reinterpreted across provider and
/// partition arenas. To transfer an alternative into the partition arena, move
/// the owned record via [`ProviderAlternativeArena::take_record`],
/// [`ProviderAlternativeArena::take_alternative`],
/// [`ProviderAlternativeArena::into_records`], or
/// [`FeasibleFrontier::into_surviving_records`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProviderAlternativeId(u32);

impl ProviderAlternativeId {
    /// Raw numeric slot index for diagnostics only (never cast to `partition::AlternativeId`).
    pub const fn raw_index(self) -> u32 {
        self.0
    }
}

impl ArenaId for ProviderAlternativeId {
    fn from_index(index: usize) -> Self {
        Self(
            u32::try_from(index)
                .expect("ProviderAlternativeArena capacity exceeds u32::MAX"),
        )
    }

    fn to_index(self) -> usize {
        self.0 as usize
    }
}

/// Observable memory placement of a boundary tensor (input or escaping output).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OutputPlacement {
    /// Materialized in global DRAM.
    GlobalDram,
    /// Resident in shared L2 / SLC.
    L2Resident,
    /// Resident in CTA-local shared / threadgroup memory (for intra-region fusion).
    CtaLocalSmem,
    /// Held in lane-local registers (for intra-thread / intra-warp fusion).
    LaneRegister,
}

/// Observable stride / tiling layout of a boundary tensor (input or escaping output).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum OutputLayoutOrder {
    /// Standard contiguous row-major layout.
    RowMajorContiguous,
    /// Column-major / transposed layout.
    ColMajorContiguous,
    /// Tiled / blocked layout (e.g. MMA fragment or SWAR-packed tile).
    Tiled { tile_outer: u32, tile_inner: u32 },
    /// Padded / strided layout with explicit row alignment in bytes.
    PaddedStrided { align_bytes: u32 },
}

/// Full boundary contract for one input requirement or one escaping output of an alternative.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BoundaryTensorLayout {
    /// Canonical port / tensor role name (e.g. `"lhs"`, `"rhs"`, `"out"`, `"lse"`).
    pub port_name: String,
    /// Memory placement required (for inputs) or produced (for escaping outputs).
    pub placement: OutputPlacement,
    /// Stride / tiling layout order.
    pub layout: OutputLayoutOrder,
    /// Physical representation/quantization identifier (`None` if polymorphic/effect-only).
    pub repr: Option<RepresentationId>,
    /// Alignment in bytes (required for inputs; guaranteed for escaping outputs).
    pub align_bytes: u32,
}

impl BoundaryTensorLayout {
    pub fn global_row_major(
        port_name: impl Into<String>,
        repr: Option<RepresentationId>,
        align_bytes: u32,
    ) -> Self {
        Self {
            port_name: port_name.into(),
            placement: OutputPlacement::GlobalDram,
            layout: OutputLayoutOrder::RowMajorContiguous,
            repr,
            align_bytes,
        }
    }
}

/// Aliasing, in-place clobber, and live-range escape contract for an alternative.
///
/// Two alternatives with different alias/lifetime behavior are NEVER
/// interchangeable for all continuations.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AliasLifetimeContract {
    /// Input port names overwritten/clobbered in-place by this alternative.
    pub clobbered_inputs: Vec<String>,
    /// `(output_port, input_port)` pairs where an output aliases an input buffer.
    pub in_place_aliases: Vec<(String, String)>,
    /// Tensor/port names whose live range escapes beyond this alternative's launch.
    pub escaping_live_ranges: Vec<String>,
}

/// Multi-dimensional hardware resource traffic and footprint vector.
///
/// Sound Pareto dominance requires componentwise `<=` across EVERY axis of this
/// vector so a DRAM-saturated alternative can never prune an ALU-bound
/// alternative that could overlap with a bandwidth-bound sibling branch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceVector {
    pub dram_bytes: u64,
    pub l2_bytes: u64,
    pub smem_bytes: u64,
    pub alu_ops: u64,
    pub mma_ops: u64,
    pub peak_regs_per_thread: u32,
    pub launch_count: u32,
}

impl ResourceVector {
    /// Derive the full hardware resource traffic & footprint vector from an
    /// [`ExecutableAlternative`]'s explicit kernel launches.
    pub fn from_alternative(alternative: &ExecutableAlternative) -> Self {
        let mut dram_bytes: u64 = 0;
        let mut l2_bytes: u64 = 0;
        let mut smem_bytes: u64 = 0;
        let mut alu_ops: u64 = 0;
        let mut mma_ops: u64 = 0;
        let mut peak_regs_per_thread: u32 = 0;
        let mut launch_count: u32 = 0;

        for spec in alternative.launch_specs() {
            dram_bytes = dram_bytes.saturating_add(spec.uncached_global_bytes());
            l2_bytes = l2_bytes.saturating_add(spec.l2_bytes);
            smem_bytes = smem_bytes.max(u64::from(spec.smem_bytes));
            let mma = spec.compute.matrix_ops();
            if mma.is_finite() && mma > 0.0 {
                mma_ops = mma_ops.saturating_add(mma.round() as u64);
            }
            let alu = spec.compute.vector_fp32_ops() + spec.compute.unpriced_residual_ops();
            if alu.is_finite() && alu > 0.0 {
                alu_ops = alu_ops.saturating_add(alu.round() as u64);
            }
            peak_regs_per_thread = peak_regs_per_thread.max(spec.regs_per_thread);
            launch_count = launch_count.saturating_add(spec.launch_count.max(1));
        }

        Self {
            dram_bytes,
            l2_bytes,
            smem_bytes,
            alu_ops,
            mma_ops,
            peak_regs_per_thread,
            launch_count,
        }
    }

    /// Returns `true` iff `self` is componentwise `<=` `other` on every axis.
    pub const fn componentwise_le(&self, other: &Self) -> bool {
        self.dram_bytes <= other.dram_bytes
            && self.l2_bytes <= other.l2_bytes
            && self.smem_bytes <= other.smem_bytes
            && self.alu_ops <= other.alu_ops
            && self.mma_ops <= other.mma_ops
            && self.peak_regs_per_thread <= other.peak_regs_per_thread
            && self.launch_count <= other.launch_count
    }

    /// Returns `true` iff `self` is strictly `<` `other` on at least one axis
    /// (assuming `self.componentwise_le(other)` already holds).
    pub const fn has_strict_improvement_over(&self, other: &Self) -> bool {
        self.dram_bytes < other.dram_bytes
            || self.l2_bytes < other.l2_bytes
            || self.smem_bytes < other.smem_bytes
            || self.alu_ops < other.alu_ops
            || self.mma_ops < other.mma_ops
            || self.peak_regs_per_thread < other.peak_regs_per_thread
            || self.launch_count < other.launch_count
    }
}

/// Alias for [`ContinuationSignature`] emphasizing full input/output boundary semantics.
pub type BoundaryContract = ContinuationSignature;

/// Full external boundary & continuation signature of an alternative.
/// Precision is an admission condition on all candidates for the same obligation.
/// Differences in execution order belong to [`EffectBarrierContract`].
///
/// Tracks ALL input layout/placement requirements, ALL escaping output
/// layouts/placements, alias/lifetime contract, and
/// eligibility domain. Two alternatives are comparable for Pareto dominance
/// ONLY when their boundary contracts are structurally equivalent and the
/// dominator's eligibility domain covers the target's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ContinuationSignature {
    /// ALL input layout/placement/repr/alignment requirements consumed by this alternative.
    pub inputs: Vec<BoundaryTensorLayout>,
    /// ALL escaping output layouts/placements/reprs/alignments produced by this alternative.
    pub escaping_outputs: Vec<BoundaryTensorLayout>,
    /// In-place aliasing, clobbered inputs, and escaping live ranges.
    pub alias_lifetime: AliasLifetimeContract,
    /// Eligibility domain bounds (a narrower domain can never dominate a wider one).
    pub eligibility: CandidateEligibility,
}

impl ContinuationSignature {
    /// Construct a default single-output global-DRAM row-major continuation signature
    /// tied to `eligibility`.
    pub fn global_row_major(
        output_repr: Option<RepresentationId>,
        align_bytes: u32,
        eligibility: &CandidateEligibility,
    ) -> Self {
        Self {
            inputs: Vec::new(),
            escaping_outputs: vec![BoundaryTensorLayout::global_row_major(
                "out",
                output_repr,
                align_bytes,
            )],
            alias_lifetime: AliasLifetimeContract::default(),
            eligibility: eligibility.clone(),
        }
    }

    pub fn with_inputs(mut self, inputs: Vec<BoundaryTensorLayout>) -> Self {
        self.inputs = inputs;
        self
    }

    pub fn with_escaping_outputs(mut self, escaping_outputs: Vec<BoundaryTensorLayout>) -> Self {
        self.escaping_outputs = escaping_outputs;
        self
    }

    pub fn with_alias_lifetime(mut self, alias_lifetime: AliasLifetimeContract) -> Self {
        self.alias_lifetime = alias_lifetime;
        self
    }

    /// Primary escaping output (first entry of [`Self::escaping_outputs`]), if any.
    pub fn primary_output(&self) -> Option<&BoundaryTensorLayout> {
        self.escaping_outputs.first()
    }

    /// Returns `true` iff `self` has structurally equivalent input requirements,
    /// escaping output layouts/placements/reprs (with `>=` alignment guarantee),
    /// identical alias/lifetime contracts, AND is legally eligible
    /// on every runtime extent where `other` is eligible.
    pub fn externally_covers(&self, other: &Self) -> bool {
        // 1. Identical input layout/placement/repr/alignment requirements.
        if self.inputs != other.inputs {
            return false;
        }
        // 2. Every escaping output must match in count, port name, placement,
        //    layout, and representation, with dominator alignment >= target alignment.
        if self.escaping_outputs.len() != other.escaping_outputs.len() {
            return false;
        }
        for (s_out, o_out) in self
            .escaping_outputs
            .iter()
            .zip(other.escaping_outputs.iter())
        {
            if s_out.port_name != o_out.port_name
                || s_out.placement != o_out.placement
                || s_out.layout != o_out.layout
                || s_out.repr != o_out.repr
                || s_out.align_bytes < o_out.align_bytes
            {
                return false;
            }
        }
        // 3. Identical alias/lifetime contracts.
        if self.alias_lifetime != other.alias_lifetime {
            return false;
        }
        // 4. Eligibility domain coverage.
        if self.eligibility.min_extent > other.eligibility.min_extent {
            return false;
        }
        match (self.eligibility.max_extent, other.eligibility.max_extent) {
            (None, _) => {}
            (Some(s_max), Some(o_max)) if s_max >= o_max => {}
            (Some(_), _) => return false,
        }
        let s_div = self.eligibility.divisibility.max(1);
        let o_div = other.eligibility.divisibility.max(1);
        o_div % s_div == 0
    }
}

/// Observable side-effect and memory-visibility barrier contract of an alternative.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EffectBarrierContract {
    /// Strongest fence scope required on completion (`None` = pure / CTA-local only).
    pub max_fence_scope: Option<DerivedFenceScope>,
    /// Whether this alternative preserves exact sequential/deterministic floating-point order.
    pub preserves_exact_order: bool,
    /// Whether this alternative emits cross-rank / cross-step synchronization effects.
    pub has_external_sync: bool,
}

impl EffectBarrierContract {
    /// Derive the strongest fence scope from a slice of [`DerivedFence`]s.
    pub fn from_fences(
        fences: &[DerivedFence],
        preserves_exact_order: bool,
        has_external_sync: bool,
    ) -> Self {
        let mut max_scope: Option<DerivedFenceScope> = None;
        for f in fences {
            max_scope = match (max_scope, f.scope) {
                (_, DerivedFenceScope::Device) | (Some(DerivedFenceScope::Device), _) => {
                    Some(DerivedFenceScope::Device)
                }
                (_, DerivedFenceScope::Threadgroup)
                | (Some(DerivedFenceScope::Threadgroup), _) => Some(DerivedFenceScope::Threadgroup),
                (_, DerivedFenceScope::Subgroup) => Some(DerivedFenceScope::Subgroup),
            };
        }
        Self {
            max_fence_scope: max_scope,
            preserves_exact_order,
            has_external_sync,
        }
    }
}

/// One physical launch owns its own phase and allocation namespace.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LaunchScratch {
    pub layout: LaunchLocalSmemLayout,
    pub derived_fences: Vec<DerivedFence>,
    pub local_temps: Vec<LocalTempRequest>,
}

/// One feasible physical realization stored in [`ProviderAlternativeArena`].
///
/// Retains the full typed [`ExecutableAlternative`], solved CTA-local layout,
/// derived fences, full [`ContinuationSignature`] (inputs, escaping outputs,
/// alias/lifetime, eligibility), [`EffectBarrierContract`],
/// multi-dimensional [`ResourceVector`], and nominal local critical-path cost estimate.
/// The local estimate can order exploration, never discard a distinct program.
#[derive(Clone, Debug, PartialEq)]
pub struct FrontierAlternative {
    /// Per-launch admission witnesses when the summary spans separate arenas.
    pub launch_scratch: Vec<LaunchScratch>,
    pub alternative: ExecutableAlternative,
    pub local_layout: LaunchLocalSmemLayout,
    pub derived_fences: Vec<DerivedFence>,
    pub continuation: ContinuationSignature,
    pub effects: EffectBarrierContract,
    /// Dependencies in launch-payload order. A provider that already counts
    /// workspace reads and writes in launch traffic declares ordering edges only.
    pub internal_edges: Vec<DagMaterializationEdge>,
    /// Logical workspace footprint. This counts allocated bytes once regardless
    /// of the number of launches that access them.
    pub internal_global_bytes: u64,
    /// Multi-dimensional hardware resource traffic & overlap vector.
    pub resources: ResourceVector,
    /// Nominal local critical-path time in nanoseconds, infinite for unresolved residency.
    pub local_cost_ns: f64,
}

impl FrontierAlternative {
    /// Construct a [`FrontierAlternative`] deriving [`ResourceVector`] directly
    /// from `alternative`'s explicit launch specs.
    pub fn new(
        alternative: ExecutableAlternative,
        local_layout: LaunchLocalSmemLayout,
        derived_fences: Vec<DerivedFence>,
        continuation: ContinuationSignature,
        effects: EffectBarrierContract,
        local_cost_ns: f64,
    ) -> Self {
        let resources = ResourceVector::from_alternative(&alternative);
        Self {
            launch_scratch: Vec::new(),
            alternative,
            local_layout,
            derived_fences,
            continuation,
            effects,
            internal_edges: Vec::new(),
            internal_global_bytes: 0,
            resources,
            local_cost_ns,
        }
    }


}

/// Generic move-out slot arena indexed by a distinct opaque [`ArenaId`].
///
/// Stores `Vec<Option<T>>` slots supporting O(1) insertion, immutable lookup,
/// zero-copy ownership transfer via [`Self::take`], and slot-order iteration
/// or draining, with zero ID-aliasing across distinct `Id` types.
#[derive(Clone, Debug)]
pub struct SlotArena<Id, T> {
    entries: Vec<Option<T>>,
    _marker: std::marker::PhantomData<fn(Id) -> Id>,
}

impl<Id, T> Default for SlotArena<Id, T> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<Id: ArenaId, T> SlotArena<Id, T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, entry: T) -> Id {
        let id = Id::from_index(self.entries.len());
        self.entries.push(Some(entry));
        id
    }

    pub fn get(&self, id: Id) -> &T {
        self.entries[id.to_index()]
            .as_ref()
            .expect("SlotArena entry already moved out")
    }

    pub(super) fn get_mut(&mut self, id: Id) -> &mut T {
        self.entries[id.to_index()].as_mut().expect("SlotArena entry already moved out")
    }

    pub fn try_get(&self, id: Id) -> Option<&T> {
        self.entries.get(id.to_index()).and_then(|e| e.as_ref())
    }

    /// Move the owned `T` out of the arena without cloning.
    pub fn take(&mut self, id: Id) -> T {
        self.entries[id.to_index()]
            .take()
            .expect("SlotArena entry already moved out")
    }

    /// Consume the arena and return every remaining owned `(Id, T)` in slot order.
    pub fn into_entries(self) -> Vec<(Id, T)> {
        self.entries
            .into_iter()
            .enumerate()
            .filter_map(|(i, e)| e.map(|rec| (Id::from_index(i), rec)))
            .collect()
    }

    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| e.is_some()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|e| e.is_none())
    }

    pub fn iter(&self) -> impl Iterator<Item = (Id, &T)> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.as_ref().map(|rec| (Id::from_index(i), rec)))
    }
}

/// Arena storing every feasible [`FrontierAlternative`] emitted by op-family
/// providers, indexed by arena-scoped [`ProviderAlternativeId`] handles.
///
/// Supports zero-copy transfer into downstream partition arenas via
/// [`Self::take_record`], [`Self::take_alternative`], and [`Self::into_records`],
/// keeping the winner's solved layout and edge/fence membership intact.
pub type ProviderAlternativeArena = SlotArena<ProviderAlternativeId, FrontierAlternative>;

impl ProviderAlternativeArena {
    /// Move the full owned [`FrontierAlternative`] (preserving its solved
    /// `local_layout`, `derived_fences`, `continuation`, `effects`, `resources`,
    /// and `alternative`) out of this provider arena for transfer into a
    /// downstream partition arena.
    pub fn take_record(&mut self, id: ProviderAlternativeId) -> FrontierAlternative {
        self.take(id)
    }

    /// Move the owned [`ExecutableAlternative`] out of this provider arena.
    pub fn take_alternative(&mut self, id: ProviderAlternativeId) -> ExecutableAlternative {
        self.take_record(id).alternative
    }

    /// Consume the arena and return every remaining owned
    /// `(ProviderAlternativeId, FrontierAlternative)` record in slot order.
    pub fn into_records(self) -> Vec<(ProviderAlternativeId, FrontierAlternative)> {
        self.into_entries()
    }
}

/// A budget cut inside one proposed region. These are alternatives whose
/// legality or value under a continuation has not been settled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrontierCut {
    /// The provider knowingly searched only part of a legal family.
    Provider { detail: String },
    /// Alternatives still priced from estimates before binary formation.
    Formation { unformed: usize },
}

/// Unified Pareto-feasible frontier returned by every op-family provider.
///
/// Carries ZERO local winner authority: every externally distinguishable or
/// non-dominated feasible alternative is retained in [`Self::arena`] and
/// referenced by [`Self::alternatives`] for global cut + layout search.
#[derive(Clone, Debug)]
pub struct FeasibleFrontier {
    /// Arena owning every feasible [`FrontierAlternative`] in this frontier.
    pub arena: ProviderAlternativeArena,
    /// Surviving non-dominated [`ProviderAlternativeId`]s, ordered deterministically
    /// by ascending `(local_cost_ns, canonical_structural_key)` — NEVER by
    /// insertion-order handle. Order is diagnostic/deterministic only and NEVER
    /// represents a sealed global winner.
    pub alternatives: Vec<ProviderAlternativeId>,
    /// Explicit rejection telemetry for infeasible or hardware-rejected candidates.
    pub rejected_reasons: Vec<String>,
    /// Count of duplicate records removed. A distinct implementation can tie
    /// at the terminal objective even when it uses more of one resource.
    pub pruned_dominated_count: usize,
    /// Unresolved alternatives from this provider and any constituent frontiers.
    pub cuts: Vec<FrontierCut>,
    /// Exact [`ProductionProviderMask`] active when this frontier was built.
    ///
    /// Carried on the frontier itself so returning a restricted frontier across
    /// threads can never silently upgrade its optimality scope.
    pub provider_mask: ProductionProviderMask,
}

impl FeasibleFrontier {
    /// The coordinates used to construct these launches do not describe
    /// a priced workload. Preserve every distinct record for later binding.
    pub fn unpriced(
        candidates: Vec<FrontierAlternative>,
        rejected_reasons: Vec<String>,
        detail: String,
    ) -> Result<Self, String> {
        Self::unpriced_with_mask(
            candidates,
            rejected_reasons,
            detail,
            active_production_provider_mask(),
        )
    }

    /// Mask-explicit variant of [`Self::unpriced`] for cross-thread or direct
    /// caller-controlled provider filtering.
    pub fn unpriced_with_mask(
        mut candidates: Vec<FrontierAlternative>,
        rejected_reasons: Vec<String>,
        detail: String,
        mask: ProductionProviderMask,
    ) -> Result<Self, String> {
        for candidate in &mut candidates {
            mark_frontier_symbolic(candidate);
        }
        let mut frontier = Self::from_candidates_with_mask(candidates, rejected_reasons, mask)?;
        frontier.cuts.push(FrontierCut::Provider { detail });
        Ok(frontier)
    }

    /// Build a pruned [`FeasibleFrontier`] from a set of feasible candidates,
    /// enforcing the live [`active_production_provider_mask`].
    ///
    /// Any candidate owned by a disabled [`ProductionProviderId`] is removed
    /// before dominance pruning and recorded both in [`Self::rejected_reasons`]
    /// and as an explicit [`FrontierCut::Provider`] in [`Self::cuts`].
    ///
    /// Returns `Err` if no enabled candidates remain.
    pub fn from_candidates(
        candidates: Vec<FrontierAlternative>,
        rejected_reasons: Vec<String>,
    ) -> Result<Self, String> {
        Self::from_candidates_with_mask(
            candidates,
            rejected_reasons,
            active_production_provider_mask(),
        )
    }

    /// Build a pruned [`FeasibleFrontier`] enforcing an explicit
    /// [`ProductionProviderMask`] (independent of thread-local state).
    pub fn from_candidates_with_mask(
        mut candidates: Vec<FrontierAlternative>,
        mut rejected_reasons: Vec<String>,
        mask: ProductionProviderMask,
    ) -> Result<Self, String> {
        let mut provider_cuts = Vec::new();
        if !mask.is_all() {
            let mut suppressed_by_provider: BTreeMap<ProductionProviderId, usize> =
                BTreeMap::new();
            let mut retained = Vec::with_capacity(candidates.len());
            for cand in candidates {
                let provider = cand.alternative.production_provider_id();
                if mask.is_enabled(provider) {
                    retained.push(cand);
                } else {
                    *suppressed_by_provider.entry(provider).or_insert(0) += 1;
                    rejected_reasons.push(format!(
                        "provider disabled in live ProductionProviderMask: {} ({})",
                        provider.canonical_name(),
                        cand.alternative.physical_spec.id,
                    ));
                }
            }
            for (provider, suppressed_count) in suppressed_by_provider {
                provider_cuts.push(FrontierCut::Provider {
                    detail: format!(
                        "production provider {} disabled in live ProductionProviderMask (suppressed {} candidate(s))",
                        provider.canonical_name(),
                        suppressed_count,
                    ),
                });
            }
            candidates = retained;
        }
        if candidates.is_empty() {
            return Err(format!(
                "no feasible alternatives in frontier: [{}]",
                rejected_reasons.join("; ")
            ));
        }
        let mut arena = ProviderAlternativeArena::new();
        let mut all_ids = Vec::with_capacity(candidates.len());
        for cand in candidates {
            all_ids.push(arena.insert(cand));
        }
        let surviving = prune_strictly_dominated_frontier(&arena, &all_ids);
        let pruned_dominated_count = all_ids.len().saturating_sub(surviving.len());
        Ok(Self {
            arena,
            alternatives: surviving,
            rejected_reasons,
            pruned_dominated_count,
            cuts: provider_cuts,
            provider_mask: mask,
        })
    }

    /// Narrow an existing frontier by intersecting its stamped
    /// [`Self::provider_mask`] with `mask`, dropping newly disabled candidates
    /// and appending explicit [`FrontierCut::Provider`] records.
    pub fn into_filtered_with_mask(self, mask: ProductionProviderMask) -> Result<Self, String> {
        let effective_mask = self.provider_mask.intersect(mask);
        let existing_cuts = self.cuts.clone();
        let existing_rejected = self.rejected_reasons.clone();
        let records = self.into_surviving_records();
        let mut filtered =
            Self::from_candidates_with_mask(records, existing_rejected, effective_mask)?;
        let mut all_cuts = existing_cuts;
        all_cuts.extend(filtered.cuts);
        filtered.cuts = all_cuts;
        Ok(filtered)
    }

    /// Inspect this frontier's [`FrontierOptimalityScope`] on `device` against
    /// its stamped [`Self::provider_mask`] and actual emitted candidates.
    pub fn optimality_scope(&self, device: &DeviceSpec) -> FrontierOptimalityScope {
        let catalog =
            production_provider_catalog_for_mask(device, self.provider_mask).with_observed_frontier(device, self);
        let certificate =
            crate::planning::capability_grammar::certify_production_catalog_completeness(
                device, &catalog,
            );
        match certificate {
            crate::planning::capability_grammar::MenuCompletenessCertificate::CertifiedComplete(
                complete,
            ) if self.cuts.is_empty() => FrontierOptimalityScope::FullPhysicalFloor(complete),
            completeness => FrontierOptimalityScope::RestrictedMenu {
                completeness,
                frontier_cuts: self.cuts.clone(),
            },
        }
    }

    /// Pair this frontier with its machine-checked completeness certificate on
    /// `device`, using this frontier's own stamped [`Self::provider_mask`] and
    /// observing all emitted candidate witnesses in `self`.
    pub fn certify(self, device: &DeviceSpec) -> CertifiedFrontier {
        let mask = self.provider_mask;
        self.certify_with_mask(device, mask)
    }

    /// Pair this frontier with its machine-checked completeness certificate on
    /// `device`, intersecting `self.provider_mask` with `mask` (never widening
    /// a restricted frontier) and observing all emitted candidate witnesses.
    pub fn certify_with_mask(
        self,
        device: &DeviceSpec,
        mask: ProductionProviderMask,
    ) -> CertifiedFrontier {
        let effective_mask = self.provider_mask.intersect(mask);
        let catalog = production_provider_catalog_for_mask(device, effective_mask)
            .with_observed_frontier(device, &self);
        let certificate =
            crate::planning::capability_grammar::certify_production_catalog_completeness(
                device, &catalog,
            );
        let scope = match &certificate {
            crate::planning::capability_grammar::MenuCompletenessCertificate::CertifiedComplete(
                complete,
            ) if self.cuts.is_empty() => {
                FrontierOptimalityScope::FullPhysicalFloor(complete.clone())
            }
            _ => FrontierOptimalityScope::RestrictedMenu {
                completeness: certificate.clone(),
                frontier_cuts: self.cuts.clone(),
            },
        };
        CertifiedFrontier {
            frontier: self,
            provider_mask: effective_mask,
            catalog,
            certificate,
            scope,
        }
    }

    /// Pair this frontier with its machine-checked completeness certificate on
    /// `device`, overlaying caller-supplied `extra_witnesses` (such as verified
    /// `DualLowerBoundExcluded` or `PreservingTranslation` witnesses) onto the
    /// witnesses derived from the active catalog and emitted candidates.
    pub fn certify_with_witnesses(
        self,
        device: &DeviceSpec,
        extra_witnesses: &BTreeMap<
            crate::planning::capability_grammar::CapabilityGrammarFamily,
            crate::planning::capability_grammar::FamilyWitness,
        >,
    ) -> CertifiedFrontier {
        let effective_mask = self.provider_mask;
        let catalog = production_provider_catalog_for_mask(device, effective_mask)
            .with_observed_frontier(device, &self);
        let mut witnesses =
            crate::planning::capability_grammar::build_witness_table_from_catalog(device, &catalog);
        for (&family, witness) in extra_witnesses {
            witnesses.insert(family, witness.clone());
        }
        let certificate = crate::planning::capability_grammar::certify_completeness(
            device, &catalog, &witnesses,
        );
        let scope = match &certificate {
            crate::planning::capability_grammar::MenuCompletenessCertificate::CertifiedComplete(
                complete,
            ) if self.cuts.is_empty() => {
                FrontierOptimalityScope::FullPhysicalFloor(complete.clone())
            }
            _ => FrontierOptimalityScope::RestrictedMenu {
                completeness: certificate.clone(),
                frontier_cuts: self.cuts.clone(),
            },
        };
        CertifiedFrontier {
            frontier: self,
            provider_mask: effective_mask,
            catalog,
            certificate,
            scope,
        }
    }

    pub fn len(&self) -> usize {
        self.alternatives.len()
    }

    pub fn is_empty(&self) -> bool {
        self.alternatives.is_empty()
    }

    pub fn get(&self, id: ProviderAlternativeId) -> &FrontierAlternative {
        self.arena.get(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = (ProviderAlternativeId, &FrontierAlternative)> + '_ {
        self.alternatives
            .iter()
            .copied()
            .map(|id| (id, self.arena.get(id)))
    }

    pub fn entries(&self) -> impl Iterator<Item = &FrontierAlternative> + '_ {
        self.alternatives.iter().map(|&id| self.arena.get(id))
    }

    /// Move a single surviving [`FrontierAlternative`] out of this frontier and
    /// its arena, keeping its solved layout, fences, and boundary contract intact.
    pub fn take_record(&mut self, id: ProviderAlternativeId) -> FrontierAlternative {
        let pos = self
            .alternatives
            .iter()
            .position(|&existing| existing == id)
            .expect("ProviderAlternativeId not present in FeasibleFrontier::alternatives");
        self.alternatives.remove(pos);
        self.arena.take_record(id)
    }

    /// Consume this frontier and move out all surviving [`FrontierAlternative`]
    /// records in deterministic canonical order, preserving solved layouts and
    /// edge/fence membership for transfer into the partition arena.
    pub fn into_surviving_records(mut self) -> Vec<FrontierAlternative> {
        let ids = std::mem::take(&mut self.alternatives);
        ids.into_iter()
            .map(|id| self.arena.take_record(id))
            .collect()
    }

    /// Test-only continuation-aware selection helper. Production global
    /// selection lives exclusively in `planning::partition`.
    #[cfg(test)]
    pub fn select_with_continuation_cost<F>(
        &self,
        mut continuation_cost_ns: F,
    ) -> Option<(ProviderAlternativeId, f64)>
    where
        F: FnMut(&FrontierAlternative) -> f64,
    {
        let mut best: Option<(ProviderAlternativeId, f64, _)> = None;
        for &id in &self.alternatives {
            let entry = self.arena.get(id);
            let total = entry.local_cost_ns + continuation_cost_ns(entry);
            let key = canonical_structural_key(entry);
            match &best {
                None => best = Some((id, total, key)),
                Some((_, best_total, best_key)) => {
                    if total < *best_total
                        || (total == *best_total && key < *best_key)
                    {
                        best = Some((id, total, key));
                    }
                }
            }
        }
        best.map(|(id, total, _)| (id, total))
    }
}

/// Within one provider, break equal local estimates by the peak register
/// footprint of all its launches before consulting diagnostic names. This
/// orders witnesses for replay, without proving a speedup or excluding any.
pub fn canonical_structural_key(entry: &FrontierAlternative) -> (&str, u32, &str) {
    structural_key_at(entry, entry.alternative.physical_spec.id.as_str())
}

pub(super) fn structural_key_at<'a>(entry: &'a FrontierAlternative, id: &'a str) -> (&'a str, u32, &'a str) {
    (entry.alternative.diagnostic_label, entry.resources.peak_regs_per_thread, id)
}

/// No provider-local subtotal proves strict improvement at the terminal
/// objective. For example an independent slower operation can hide the
/// entire local difference. Preserve every distinct launch and its witnesses.
/// Names identify candidate buckets only. Require equality of the complete
/// typed records, including phase scratch and obligations, before coalescing.
pub fn prune_strictly_dominated_frontier(
    arena: &ProviderAlternativeArena,
    candidate_ids: &[ProviderAlternativeId],
) -> Vec<ProviderAlternativeId> {
    let mut ids = candidate_ids.to_vec();
    ids.sort_by(|&a, &b| {
        let a = arena.get(a);
        let b = arena.get(b);
        a.local_cost_ns.total_cmp(&b.local_cost_ns)
            .then_with(|| canonical_structural_key(a).cmp(&canonical_structural_key(b)))
    });
    let mut bucket = 0;
    let mut kept = 0;
    for i in 0..ids.len() {
        let id = ids[i];
        let candidate = arena.get(id);
        if bucket < kept {
            let first = arena.get(ids[bucket]);
            if first.local_cost_ns.total_cmp(&candidate.local_cost_ns).is_ne()
                || canonical_structural_key(first) != canonical_structural_key(candidate)
            {
                bucket = kept;
            }
        }
        if !ids[bucket..kept].iter().any(|&other| arena.get(other) == candidate) {
            ids[kept] = id;
            kept += 1;
        }
    }
    ids.truncate(kept);
    ids
}

/// Validate static hardware feasibility for every explicit launch of an
/// [`ExecutableAlternative`] against [`DeviceSpec`].
///
/// Never performs local winner selection or fabricates empirical prices on an
/// uncalibrated [`DeviceSpec`]: returns `Ok(f64::INFINITY)` so all legal
/// candidates flow intact to calibrated global DAG pricing against `DevicePhysics`.
pub fn score_alternative_locally(
    alternative: &ExecutableAlternative,
    device: &DeviceSpec,
) -> Result<f64, String> {
    let launches = alternative.launch_payloads();
    for launch in &launches {
        validate_physical_candidate_legality(&launch.physical_spec, device, 1)?;
    }
    Ok(f64::INFINITY)
}

// ============================================================================
// Compact Parametric Family Helpers (`RealizationFamily` / `FamilyFrontier`)
// ============================================================================

/// Mark a [`FrontierAlternative`] and all of its explicit launch specs as
/// belonging to an unpriced symbolic domain.
pub fn mark_frontier_symbolic(candidate: &mut FrontierAlternative) {
    candidate.local_cost_ns = f64::INFINITY;
    candidate.alternative.physical_spec.mark_symbolic();
    for phase in &mut candidate.alternative.phases {
        if let Some(spec) = &mut phase.launch_spec {
            spec.mark_symbolic();
        }
    }
}

/// Construct a compact [`crate::planning::family::ParametricSplitFamily`] from
/// a base [`crate::planning::partition::CoupledGroupAlternative`], its exact
/// [`crate::planning::family::LegalParamDomain`], and its closed-form
/// [`crate::planning::family::ParametricSplitKind`], computing
/// [`crate::identity::BoundaryContract`] and [`crate::identity::CodeFamilyKey`]
/// via the single semantic source of truth in [`crate::identity`].
pub fn build_parametric_split_family(
    base: crate::planning::partition::CoupledGroupAlternative,
    domain: crate::planning::family::LegalParamDomain,
    kind: crate::planning::family::ParametricSplitKind,
) -> crate::planning::family::ParametricSplitFamily {
    let boundary = crate::identity::BoundaryContract::from_frontier(&base.merged, None);
    let code_family = crate::identity::CodeFamilyKey::from_coupled_group(&base);
    crate::planning::family::ParametricSplitFamily {
        base: std::sync::Arc::new(base),
        boundary,
        code_family,
        domain,
        kind,
    }
}

/// Construct a [`crate::planning::family::RealizationFamily`] from a
/// [`crate::planning::partition::CoupledGroupAlternative`] and an optional
/// parametric split specification `(domain, kind)`, computing
/// [`crate::identity::BoundaryContract`] and [`crate::identity::CodeFamilyKey`]
/// via [`crate::identity`].
pub fn build_realization_family(
    base: crate::planning::partition::CoupledGroupAlternative,
    split: Option<(
        crate::planning::family::LegalParamDomain,
        crate::planning::family::ParametricSplitKind,
    )>,
) -> crate::planning::family::RealizationFamily {
    match split {
        Some((domain, kind)) => crate::planning::family::RealizationFamily::Parametric(
            std::sync::Arc::new(build_parametric_split_family(base, domain, kind)),
        ),
        None => crate::planning::family::RealizationFamily::Singleton(std::sync::Arc::new(base)),
    }
}

/// Construct a [`crate::planning::family::RealizationFamily`] from a
/// [`crate::planning::partition::CoupledGroupAlternative`] paired with an
/// optional pre-built [`crate::planning::family::ParametricSplitFamily`],
/// ensuring [`crate::identity::BoundaryContract`] and
/// [`crate::identity::CodeFamilyKey`] are derived from [`crate::identity`].
pub fn realization_family_from_parts(
    base: crate::planning::partition::CoupledGroupAlternative,
    parametric: Option<crate::planning::family::ParametricSplitFamily>,
) -> crate::planning::family::RealizationFamily {
    match parametric {
        Some(mut fam) => {
            fam.boundary = crate::identity::BoundaryContract::from_frontier(&fam.base.merged, None);
            fam.code_family = crate::identity::CodeFamilyKey::from_coupled_group(&fam.base);
            crate::planning::family::RealizationFamily::Parametric(std::sync::Arc::new(fam))
        }
        None => crate::planning::family::RealizationFamily::Singleton(std::sync::Arc::new(base)),
    }
}

/// Wrap a single non-split [`FrontierAlternative`] for `origin` as a
/// [`crate::planning::family::RealizationFamily::Singleton`].
pub fn singleton_family_from_frontier(
    origin: seismic_loop_ir::compute::SourceOrigin,
    record: FrontierAlternative,
) -> crate::planning::family::RealizationFamily {
    let launch_count = record.alternative.launch_payloads().len().max(1);
    let group = crate::planning::partition::CoupledGroupAlternative::direct(
        origin,
        launch_count,
        record,
    );
    crate::planning::family::RealizationFamily::Singleton(std::sync::Arc::new(group))
}

/// Unified compact family-based frontier returned by zero-expansion providers.
///
/// Retains every feasible realization as either a
/// [`crate::planning::family::RealizationFamily::Singleton`] or an O(1)
/// [`crate::planning::family::RealizationFamily::Parametric`] family with ZERO
/// per-`S` expansion, alongside explicit [`FrontierCut`]s, rejection reasons,
/// and the stamped [`ProductionProviderMask`].
#[derive(Clone, Debug)]
pub struct FamilyFrontier {
    pub families: Vec<crate::planning::family::RealizationFamily>,
    pub rejected_reasons: Vec<String>,
    pub cuts: Vec<FrontierCut>,
    pub provider_mask: ProductionProviderMask,
}

impl FamilyFrontier {
    /// Build a [`FamilyFrontier`] enforcing the live
    /// [`active_production_provider_mask`].
    pub fn from_families(
        families: Vec<crate::planning::family::RealizationFamily>,
        rejected_reasons: Vec<String>,
        cuts: Vec<FrontierCut>,
    ) -> Result<Self, String> {
        Self::from_families_with_mask(
            families,
            rejected_reasons,
            cuts,
            active_production_provider_mask(),
        )
    }

    /// Build a [`FamilyFrontier`] enforcing an explicit
    /// [`ProductionProviderMask`] and deduplicating exact-equal records.
    pub fn from_families_with_mask(
        mut families: Vec<crate::planning::family::RealizationFamily>,
        mut rejected_reasons: Vec<String>,
        mut cuts: Vec<FrontierCut>,
        mask: ProductionProviderMask,
    ) -> Result<Self, String> {
        use crate::planning::family::RealizationFamily;

        if !mask.is_all() {
            let mut suppressed_by_provider: BTreeMap<ProductionProviderId, usize> =
                BTreeMap::new();
            let mut retained = Vec::with_capacity(families.len());
            for fam in families {
                let (provider, diag_id) = match &fam {
                    RealizationFamily::Singleton(group) => (
                        group.merged.alternative.production_provider_id(),
                        group.merged.alternative.physical_spec.id.as_str(),
                    ),
                    RealizationFamily::Parametric(param) => (
                        param.base.merged.alternative.production_provider_id(),
                        param.base.merged.alternative.physical_spec.id.as_str(),
                    ),
                };
                if mask.is_enabled(provider) {
                    retained.push(fam);
                } else {
                    *suppressed_by_provider.entry(provider).or_insert(0) += 1;
                    rejected_reasons.push(format!(
                        "provider disabled in live ProductionProviderMask: {} ({})",
                        provider.canonical_name(),
                        diag_id,
                    ));
                }
            }
            for (provider, suppressed_count) in suppressed_by_provider {
                cuts.push(FrontierCut::Provider {
                    detail: format!(
                        "production provider {} disabled in live ProductionProviderMask (suppressed {} candidate(s))",
                        provider.canonical_name(),
                        suppressed_count,
                    ),
                });
            }
            families = retained;
        }
        if families.is_empty() {
            return Err(format!(
                "no feasible alternatives in frontier: [{}]",
                rejected_reasons.join("; ")
            ));
        }

        // Deduplicate exact-equal singletons and exact-equal parametric families
        // while preserving deterministic provider emission order.
        let mut deduped: Vec<RealizationFamily> = Vec::with_capacity(families.len());
        for fam in families {
            let is_dup = match &fam {
                RealizationFamily::Singleton(g) => deduped.iter().any(|existing| {
                    matches!(existing, RealizationFamily::Singleton(eg) if eg.merged == g.merged)
                }),
                RealizationFamily::Parametric(p) => deduped.iter().any(|existing| {
                    matches!(
                        existing,
                        RealizationFamily::Parametric(ep)
                            if ep.code_family == p.code_family
                                && ep.boundary == p.boundary
                                && ep.domain == p.domain
                                && ep.kind == p.kind
                    )
                }),
            };
            if !is_dup {
                deduped.push(fam);
            }
        }

        Ok(Self {
            families: deduped,
            rejected_reasons,
            cuts,
            provider_mask: mask,
        })
    }

    /// Convert a non-parametric [`FeasibleFrontier`] into a [`FamilyFrontier`]
    /// of [`crate::planning::family::RealizationFamily::Singleton`] entries.
    pub fn from_feasible_frontier(
        origin: seismic_loop_ir::compute::SourceOrigin,
        frontier: FeasibleFrontier,
    ) -> Self {
        let rejected_reasons = frontier.rejected_reasons.clone();
        let cuts = frontier.cuts.clone();
        let provider_mask = frontier.provider_mask;
        let families = frontier
            .into_surviving_records()
            .into_iter()
            .map(|record| singleton_family_from_frontier(origin, record))
            .collect();
        Self {
            families,
            rejected_reasons,
            cuts,
            provider_mask,
        }
    }

    pub fn len(&self) -> usize {
        self.families.len()
    }

    pub fn is_empty(&self) -> bool {
        self.families.is_empty()
    }

    pub fn singleton_count(&self) -> usize {
        self.families
            .iter()
            .filter(|f| matches!(f, crate::planning::family::RealizationFamily::Singleton(_)))
            .count()
    }

    pub fn parametric_count(&self) -> usize {
        self.families
            .iter()
            .filter(|f| matches!(f, crate::planning::family::RealizationFamily::Parametric(_)))
            .count()
    }
}
