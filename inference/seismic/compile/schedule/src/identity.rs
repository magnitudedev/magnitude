//! Single semantic source of truth for Seismic execution identity projections.
//!
//! Replaces competing digest and equality functions across schedule and runtime
//! with five explicit, non-contradicting projections:
//! 1. [`BoundaryContract`] — pure external interface compatibility filter
//!    (inputs, escaping outputs, alias/lifetime, [`DomainGuard`], effects,
//!    optional collective exchange).
//! 2. [`CodeFamilyKey`] — emitted code/artifact identity built via exhaustive
//!    structural destructuring of every [`TypedOpExecutionPayload`] variant and
//!    [`PhysicalCandidateSpec`], normalizing ONLY runtime-bound split parameters
//!    (`ContractSplit::partitions`/`partial_grid`, `DecodeAttentionConfig::split_count`).
//! 3. [`EvidenceScope`] — loaded driver/compiler resource applicability scope
//!    binding `(code_family, target_hash, options_hash, device_legality_hash,
//!    driver_epoch, proved_domain)`.
//! 4. [`BoundExecutionKey`] (with per-group [`GroupExecutionKey`] composition) —
//!    concrete bound execution identity strictly combining [`CodeFamilyKey`] with
//!    runtime dispatch bindings, [`ParamBinding`], [`BoundaryContract`],
//!    `origin_sub_dags`, `launch_edges`, and `vertical_fusion_decisions`.
//! 5. [`CanonicalKey`] — deterministic total structural order over
//!    `(topology, groups, param_bindings)` where numeric [`ParamBinding::Split`]
//!    orders ascending by `S` strictly after earlier structural components,
//!    NEVER ordered by hash digest, pointer, or insertion index.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use crate::planner::{
    CandidateEligibility, DagMaterializationEdge, PhysicalCandidateSpec,
};
use crate::planning::collective::CollectiveRealization;
use crate::planning::family::{LegalParamDomain, ParamBinding};
use crate::planning::partition::{
    ComposedLaunchUnit, CoupledGroupAlternative, OriginLaunchSubDag, OriginPhaseProvenance,
    RegionAlternative,
};
use crate::planning::plan_graph::IndexedAccessCollisionLaw;
use crate::planning::providers::contract_map::ContractForm;
use crate::planning::providers::ordered_protocol::{OrderedRegionReason, ProtocolExecutionMode};
use crate::planning::providers::reduce_attention::{DecodeAttentionConfig, Fa2TileConfig};
use crate::planning::providers::scan_wy::{MatrixWyPhasePlan, MatrixWyTileConfig};
use crate::planning::providers::{
    AliasLifetimeContract, BoundaryTensorLayout, ContinuationSignature, ContractMapPayload,
    ContractMmaRealization, ContractMrwRealization, ContractSplit, EffectBarrierContract,
    ExecutableAlternative, ExecutionPhaseSpec, FrontierAlternative, LaunchPayloadSpec,
    OrderedProtocolPayload, OutputLayoutOrder, OutputPlacement, PartitionedReduceRealization,
    ProductionProviderId, ReduceAttentionPayload, RegionCompositePayload, ScanWyPayload,
    TypedOpExecutionPayload,
};
use crate::planning::region_compose::{ProofObligation, VerticalFusionDecisionKey};
use crate::scratch::{
    DerivedFence, DerivedFenceScope, LaunchLocalSmemLayout, LocalTempAllocation, LocalTempRequest,
    ParticipantKind, ValueReplicationScope,
};
use crate::TensorBindRequirement;

use seismic_operand::address::LiveByteBound;
use seismic_operand::recipe::{SelectedPlanePlan, VectorWidthCandidate};

// ============================================================================
// Single-Owner Structural Sink (shared between SHA-256 digests & CanonicalKey)
// ============================================================================

/// Deterministic byte sink shared between cryptographic hash projections
/// ([`CodeFamilyKey`], [`BoundExecutionKey`]) and unhashed structural ordering
/// keys ([`GroupStructuralKey`]). Sharing one sink guarantees the exhaustive
/// structural traversal can never drift between equality digests and total order.
trait StructuralSink {
    fn write_bytes(&mut self, bytes: &[u8]);

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.write_bytes(&[v]);
    }

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_usize(s.len());
        self.write_bytes(s.as_bytes());
    }

    fn write_serialize<T: serde::Serialize + ?Sized>(&mut self, val: &T) {
        let bytes = postcard::to_stdvec(val)
            .expect("deterministic postcard serialization of identity component");
        self.write_usize(bytes.len());
        self.write_bytes(&bytes);
    }
}

impl StructuralSink for Sha256 {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        self.update(bytes);
    }
}

impl StructuralSink for Vec<u8> {
    #[inline]
    fn write_bytes(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

// ============================================================================
// 1. DomainGuard & BoundaryContract
// ============================================================================

/// Pure runtime extent guard extracted from [`CandidateEligibility`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DomainGuard {
    pub min_extent: u64,
    pub max_extent: Option<u64>,
    pub divisibility: u64,
}

impl Default for DomainGuard {
    fn default() -> Self {
        Self::generic()
    }
}

impl DomainGuard {
    pub const fn generic() -> Self {
        Self {
            min_extent: 1,
            max_extent: None,
            divisibility: 1,
        }
    }

    /// Whether any positive extent in `[lo, hi]` is admitted by this guard.
    pub fn intersects(&self, lo: u64, hi: Option<u64>) -> bool {
        let first = self.min_extent.max(lo).max(1);
        let last = self
            .max_extent
            .unwrap_or(u64::MAX)
            .min(hi.unwrap_or(u64::MAX));
        self.divisibility != 0 && first.div_ceil(self.divisibility) <= last / self.divisibility
    }

    pub fn admits(&self, extent: u64) -> bool {
        self.intersects(extent, Some(extent))
    }

    /// True iff `self` is legally eligible on every runtime extent where `other` is eligible.
    pub fn covers(&self, other: &Self) -> bool {
        if self.min_extent > other.min_extent {
            return false;
        }
        match (self.max_extent, other.max_extent) {
            (None, _) => {}
            (Some(s_max), Some(o_max)) if s_max >= o_max => {}
            (Some(_), _) => return false,
        }
        let s_div = self.divisibility.max(1);
        let o_div = other.divisibility.max(1);
        o_div % s_div == 0
    }
}

impl From<&CandidateEligibility> for DomainGuard {
    fn from(elig: &CandidateEligibility) -> Self {
        let CandidateEligibility {
            min_extent,
            max_extent,
            divisibility,
        } = elig;
        Self {
            min_extent: *min_extent,
            max_extent: *max_extent,
            divisibility: *divisibility,
        }
    }
}

impl From<CandidateEligibility> for DomainGuard {
    fn from(elig: CandidateEligibility) -> Self {
        Self::from(&elig)
    }
}

fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        return 1;
    }
    let (mut x, mut y) = (a, b);
    while y != 0 {
        let r = x % y;
        x = y;
        y = r;
    }
    (a / x.max(1)).saturating_mul(b).max(1)
}

fn boundary_tensor_layout_cmp(
    a: &BoundaryTensorLayout,
    b: &BoundaryTensorLayout,
) -> std::cmp::Ordering {
    let BoundaryTensorLayout {
        port_name: a_port,
        placement: a_place,
        layout: a_layout,
        repr: a_repr,
        align_bytes: a_align,
    } = a;
    let BoundaryTensorLayout {
        port_name: b_port,
        placement: b_place,
        layout: b_layout,
        repr: b_repr,
        align_bytes: b_align,
    } = b;
    a_port
        .cmp(b_port)
        .then_with(|| a_place.cmp(b_place))
        .then_with(|| a_layout.cmp(b_layout))
        .then_with(|| a_repr.cmp(b_repr))
        .then_with(|| a_align.cmp(b_align))
}

fn canonicalize_boundary_layouts(layouts: &mut Vec<BoundaryTensorLayout>) {
    layouts.sort_by(boundary_tensor_layout_cmp);
    layouts.dedup();
}

fn canonicalize_alias_lifetime(alias: &mut AliasLifetimeContract) {
    alias.clobbered_inputs.sort();
    alias.clobbered_inputs.dedup();
    alias.in_place_aliases.sort();
    alias.in_place_aliases.dedup();
    alias.escaping_live_ranges.sort();
    alias.escaping_live_ranges.dedup();
}

/// Pure external interface compatibility filter for an alternative or region.
///
/// Tracks inputs, escaping outputs, alias/lifetime contract, [`DomainGuard`],
/// effects, and optional collective exchange — NEVER diagnostic labels or IDs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BoundaryContract {
    pub inputs: Vec<BoundaryTensorLayout>,
    pub escaping_outputs: Vec<BoundaryTensorLayout>,
    pub alias_lifetime: AliasLifetimeContract,
    pub domain: DomainGuard,
    pub effects: EffectBarrierContract,
    pub exchange: Option<CollectiveRealization>,
}

impl BoundaryContract {
    pub fn from_parts(
        continuation: &ContinuationSignature,
        effects: &EffectBarrierContract,
        exchange: Option<CollectiveRealization>,
    ) -> Self {
        let ContinuationSignature {
            inputs,
            escaping_outputs,
            alias_lifetime,
            eligibility,
        } = continuation;
        let mut inputs = inputs.clone();
        canonicalize_boundary_layouts(&mut inputs);
        let mut escaping_outputs = escaping_outputs.clone();
        canonicalize_boundary_layouts(&mut escaping_outputs);
        let mut alias_lifetime = alias_lifetime.clone();
        canonicalize_alias_lifetime(&mut alias_lifetime);
        Self {
            inputs,
            escaping_outputs,
            alias_lifetime,
            domain: DomainGuard::from(eligibility),
            effects: effects.clone(),
            exchange,
        }
    }

    pub fn from_frontier(
        alt: &FrontierAlternative,
        exchange: Option<CollectiveRealization>,
    ) -> Self {
        Self::from_parts(&alt.continuation, &alt.effects, exchange)
    }

    pub fn from_region(proposal: &RegionAlternative) -> Self {
        Self::from_parts(
            &proposal.continuation,
            &proposal.effects,
            proposal.exchange.clone(),
        )
    }

    /// Canonically merge two external [`BoundaryContract`]s so merging the same
    /// groups in any topological order produces byte-identical (`Eq`/`Hash`)
    /// contracts.
    pub fn merge(&self, other: &Self) -> Self {
        let mut inputs = Vec::with_capacity(self.inputs.len() + other.inputs.len());
        inputs.extend_from_slice(&self.inputs);
        inputs.extend_from_slice(&other.inputs);
        canonicalize_boundary_layouts(&mut inputs);

        let mut escaping_outputs =
            Vec::with_capacity(self.escaping_outputs.len() + other.escaping_outputs.len());
        escaping_outputs.extend_from_slice(&self.escaping_outputs);
        escaping_outputs.extend_from_slice(&other.escaping_outputs);
        canonicalize_boundary_layouts(&mut escaping_outputs);

        let mut alias_lifetime = AliasLifetimeContract {
            clobbered_inputs: Vec::with_capacity(
                self.alias_lifetime.clobbered_inputs.len()
                    + other.alias_lifetime.clobbered_inputs.len(),
            ),
            in_place_aliases: Vec::with_capacity(
                self.alias_lifetime.in_place_aliases.len()
                    + other.alias_lifetime.in_place_aliases.len(),
            ),
            escaping_live_ranges: Vec::with_capacity(
                self.alias_lifetime.escaping_live_ranges.len()
                    + other.alias_lifetime.escaping_live_ranges.len(),
            ),
        };
        alias_lifetime
            .clobbered_inputs
            .extend_from_slice(&self.alias_lifetime.clobbered_inputs);
        alias_lifetime
            .clobbered_inputs
            .extend_from_slice(&other.alias_lifetime.clobbered_inputs);
        alias_lifetime
            .in_place_aliases
            .extend_from_slice(&self.alias_lifetime.in_place_aliases);
        alias_lifetime
            .in_place_aliases
            .extend_from_slice(&other.alias_lifetime.in_place_aliases);
        alias_lifetime
            .escaping_live_ranges
            .extend_from_slice(&self.alias_lifetime.escaping_live_ranges);
        alias_lifetime
            .escaping_live_ranges
            .extend_from_slice(&other.alias_lifetime.escaping_live_ranges);
        canonicalize_alias_lifetime(&mut alias_lifetime);

        let domain = DomainGuard {
            min_extent: self.domain.min_extent.max(other.domain.min_extent),
            max_extent: match (self.domain.max_extent, other.domain.max_extent) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (Some(x), None) | (None, Some(x)) => Some(x),
                (None, None) => None,
            },
            divisibility: lcm_u64(
                self.domain.divisibility.max(1),
                other.domain.divisibility.max(1),
            ),
        };
        let max_fence_scope = match (self.effects.max_fence_scope, other.effects.max_fence_scope) {
            (Some(DerivedFenceScope::Device), _) | (_, Some(DerivedFenceScope::Device)) => {
                Some(DerivedFenceScope::Device)
            }
            (Some(DerivedFenceScope::Threadgroup), _)
            | (_, Some(DerivedFenceScope::Threadgroup)) => Some(DerivedFenceScope::Threadgroup),
            (Some(DerivedFenceScope::Subgroup), _) | (_, Some(DerivedFenceScope::Subgroup)) => {
                Some(DerivedFenceScope::Subgroup)
            }
            (None, None) => None,
        };
        let effects = EffectBarrierContract {
            max_fence_scope,
            preserves_exact_order: self.effects.preserves_exact_order
                && other.effects.preserves_exact_order,
            has_external_sync: self.effects.has_external_sync || other.effects.has_external_sync,
        };
        let exchange = match (&self.exchange, &other.exchange) {
            (None, None) => None,
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (Some(a), Some(b)) => {
                if a == b {
                    Some(a.clone())
                } else {
                    let mut ka = Vec::new();
                    let mut kb = Vec::new();
                    encode_exchange(&mut ka, a);
                    encode_exchange(&mut kb, b);
                    if ka <= kb {
                        Some(a.clone())
                    } else {
                        Some(b.clone())
                    }
                }
            }
        };
        Self {
            inputs,
            escaping_outputs,
            alias_lifetime,
            domain,
            effects,
            exchange,
        }
    }
}

// ============================================================================
// Exhaustive Semantic Encoders (EP3: adding any field is a compile error!)
// ============================================================================

fn encode_contract_form<S: StructuralSink>(s: &mut S, form: &ContractForm) {
    match form {
        ContractForm::Dense2D => s.write_u8(0),
        ContractForm::MultiAxisK {
            k_axis_count,
            contiguous_k_proven,
        } => {
            s.write_u8(1);
            s.write_usize(*k_axis_count);
            s.write_bool(*contiguous_k_proven);
        }
        ContractForm::BatchedDirect { batch_rank } => {
            s.write_u8(2);
            s.write_usize(*batch_rank);
        }
        ContractForm::BatchedIndirectMoe {
            batch_rank,
            indirect_operand_is_rhs,
        } => {
            s.write_u8(3);
            s.write_usize(*batch_rank);
            s.write_bool(*indirect_operand_is_rhs);
        }
    }
}

fn encode_contract_split<S: StructuralSink>(
    s: &mut S,
    split: &ContractSplit,
    normalize_runtime_splits: bool,
) {
    let ContractSplit {
        partitions,
        partial_grid,
    } = split;
    if normalize_runtime_splits && *partitions > 1 {
        let norm = split.without_partitions();
        let ContractSplit {
            partitions: norm_partitions,
            partial_grid: norm_grid,
        } = &norm;
        s.write_u32(*norm_partitions);
        s.write_serialize(norm_grid);
    } else {
        s.write_u32(*partitions);
        s.write_serialize(partial_grid);
    }
}

fn encode_typed_payload<S: StructuralSink>(
    s: &mut S,
    payload: &TypedOpExecutionPayload,
    normalize_runtime_splits: bool,
) {
    match payload {
        TypedOpExecutionPayload::ContractMap(cm) => {
            s.write_u8(0);
            match cm {
                ContractMapPayload::ContractTensorCoreMma {
                    form,
                    mma_target,
                    tile_m,
                    tile_n,
                    tile_k,
                    block_threads,
                    realization,
                } => {
                    s.write_u8(0);
                    encode_contract_form(s, form);
                    s.write_serialize(mma_target);
                    s.write_u32(*tile_m);
                    s.write_u32(*tile_n);
                    s.write_u32(*tile_k);
                    s.write_u32(*block_threads);
                    let ContractMmaRealization {
                        contract_map,
                        a_recipe,
                        b_recipe,
                        tile_pipeline,
                        mapping,
                        use_cp_async,
                        streaming_loads,
                        smem_swizzle,
                        symbolic_grid,
                    } = realization.as_ref();
                    s.write_serialize(contract_map);
                    s.write_serialize(a_recipe);
                    s.write_serialize(b_recipe);
                    s.write_serialize(tile_pipeline);
                    s.write_serialize(mapping);
                    s.write_bool(*use_cp_async);
                    s.write_bool(*streaming_loads);
                    s.write_serialize(smem_swizzle);
                    s.write_serialize(symbolic_grid);
                }
                ContractMapPayload::ContractMultiRowWarp {
                    form,
                    rows_per_warp,
                    warps_per_cta,
                    block_threads,
                    realization,
                } => {
                    s.write_u8(1);
                    encode_contract_form(s, form);
                    s.write_u32(*rows_per_warp);
                    s.write_u32(*warps_per_cta);
                    s.write_u32(*block_threads);
                    let ContractMrwRealization {
                        contract_map,
                        a_recipe,
                        b_recipe,
                        tile_k,
                        mapping,
                        mrw_mapping,
                        split,
                        symbolic_grid,
                    } = realization.as_ref();
                    s.write_serialize(contract_map);
                    s.write_serialize(a_recipe);
                    s.write_serialize(b_recipe);
                    s.write_u32(*tile_k);
                    s.write_serialize(mapping);
                    s.write_serialize(mrw_mapping.as_ref());
                    match split {
                        Some(sp) => {
                            s.write_u8(1);
                            encode_contract_split(s, sp, normalize_runtime_splits);
                        }
                        None => s.write_u8(0),
                    }
                    s.write_serialize(symbolic_grid);
                }
                ContractMapPayload::ContractExactSerial {
                    form,
                    block_threads,
                } => {
                    s.write_u8(2);
                    encode_contract_form(s, form);
                    s.write_u32(*block_threads);
                }
                ContractMapPayload::Map {
                    vectorized,
                    elems_per_thread,
                    block_threads,
                    grid_strided,
                } => {
                    s.write_u8(3);
                    s.write_bool(*vectorized);
                    s.write_bool(*grid_strided);
                    s.write_u32(*elems_per_thread);
                    s.write_u32(*block_threads);
                }
                ContractMapPayload::IndexedAccess {
                    collision_law,
                    vectorized,
                    elems_per_thread,
                    block_threads,
                    grid_strided,
                } => {
                    s.write_u8(4);
                    match collision_law {
                        IndexedAccessCollisionLaw::ReadOnlyGather => s.write_u8(0),
                        IndexedAccessCollisionLaw::UncheckedScatterOverwrite => s.write_u8(1),
                        IndexedAccessCollisionLaw::ScatterReduce {
                            op,
                            index_certified_unique,
                        } => {
                            s.write_u8(2);
                            s.write_serialize(op);
                            s.write_bool(*index_certified_unique);
                        }
                    }
                    s.write_bool(*vectorized);
                    s.write_bool(*grid_strided);
                    s.write_u32(*elems_per_thread);
                    s.write_u32(*block_threads);
                }
            }
        }
        TypedOpExecutionPayload::ReduceAttention(ra) => {
            s.write_u8(1);
            match ra {
                ReduceAttentionPayload::Fa2Prefill(cfg) => {
                    s.write_u8(0);
                    let Fa2TileConfig { product, layout } = cfg;
                    s.write_serialize(product);
                    s.write_serialize(layout);
                }
                ReduceAttentionPayload::DecodeSplitKv(cfg) => {
                    s.write_u8(1);
                    let DecodeAttentionConfig {
                        w_cap,
                        g_tile,
                        sg_width,
                        num_sg,
                        split_count,
                        execution,
                    } = if normalize_runtime_splits && cfg.uses_split_merge_launch() {
                        cfg.without_split_count()
                    } else {
                        *cfg
                    };
                    match w_cap {
                        Some(v) => {
                            s.write_u8(1);
                            s.write_u32(v);
                        }
                        None => s.write_u8(0),
                    }
                    s.write_u32(g_tile);
                    s.write_u32(sg_width);
                    s.write_u32(num_sg);
                    s.write_u32(split_count);
                    s.write_serialize(&execution);
                }
                ReduceAttentionPayload::PreparedKNorm {
                    head_dim_max_cap,
                    block_threads,
                    subgroup_width,
                    normed_smem_offset,
                    normed_smem_bytes,
                } => {
                    s.write_u8(2);
                    s.write_u64(*head_dim_max_cap);
                    s.write_u32(*block_threads);
                    s.write_u32(*subgroup_width);
                    s.write_u32(*normed_smem_offset);
                    s.write_u32(*normed_smem_bytes);
                }
                ReduceAttentionPayload::ProgressiveReadout {
                    p_planes,
                    preserves_exact_order,
                    block_threads,
                    subgroup_width,
                } => {
                    s.write_u8(3);
                    s.write_u8(*p_planes);
                    s.write_bool(*preserves_exact_order);
                    s.write_u32(*block_threads);
                    s.write_u32(*subgroup_width);
                }
                ReduceAttentionPayload::PartitionedReduce(realization) => {
                    s.write_u8(4);
                    let PartitionedReduceRealization {
                        merge,
                        split_reduce,
                        mapping,
                        symbolic_grid,
                        block_threads,
                        subgroup_width,
                    } = realization.as_ref();
                    s.write_serialize(merge);
                    s.write_serialize(split_reduce);
                    s.write_serialize(mapping);
                    s.write_serialize(symbolic_grid);
                    s.write_u32(*block_threads);
                    s.write_u32(*subgroup_width);
                }
            }
        }
        TypedOpExecutionPayload::ScanWy(sw) => {
            s.write_u8(2);
            match sw {
                ScanWyPayload::MatrixChunkedWy(plan) => {
                    // Exhaustive destructuring of EVERY field of MatrixWyPhasePlan
                    // and MatrixWyTileConfig (EP3: adding any field is a compile error!).
                    let MatrixWyPhasePlan {
                        tile:
                            MatrixWyTileConfig {
                                chunk_c,
                                bv,
                                w_cap,
                                block_threads,
                                subgroup_width,
                            },
                        mma_atom,
                        mma_atom_index,
                        stage_dtype,
                        smem_bytes,
                        p_stage_d,
                        p_phase1a_read_d,
                        p_stage_long,
                        p_long_read,
                        p_phase1bc_write,
                        p_phase2_read,
                        p_phase3ab_write,
                        p_end,
                        d_c_has_alias,
                        reduce_phases,
                    } = plan.as_ref();
                    s.write_u8(0);
                    s.write_u32(*chunk_c);
                    s.write_u32(*bv);
                    s.write_u32(*w_cap);
                    s.write_u32(*block_threads);
                    s.write_u32(*subgroup_width);
                    match mma_atom {
                        Some(atom) => {
                            s.write_u8(1);
                            s.write_serialize(atom);
                        }
                        None => s.write_u8(0),
                    }
                    match mma_atom_index {
                        Some(idx) => {
                            s.write_u8(1);
                            s.write_usize(*idx);
                        }
                        None => s.write_u8(0),
                    }
                    match stage_dtype {
                        Some(dt) => {
                            s.write_u8(1);
                            s.write_serialize(dt);
                        }
                        None => s.write_u8(0),
                    }
                    s.write_u32(*smem_bytes);
                    s.write_u32(*p_stage_d);
                    s.write_u32(*p_phase1a_read_d);
                    s.write_u32(*p_stage_long);
                    s.write_u32(*p_long_read);
                    s.write_u32(*p_phase1bc_write);
                    s.write_u32(*p_phase2_read);
                    s.write_u32(*p_phase3ab_write);
                    s.write_u32(*p_end);
                    s.write_bool(*d_c_has_alias);
                    s.write_usize(reduce_phases.len());
                    for &(a, b) in reduce_phases {
                        s.write_u32(a);
                        s.write_u32(b);
                    }
                }
                ScanWyPayload::TokenByToken {
                    block_threads,
                    subgroup_width,
                    row_capacity,
                } => {
                    s.write_u8(1);
                    s.write_u32(*row_capacity);
                    s.write_u32(*block_threads);
                    s.write_u32(*subgroup_width);
                }
            }
        }
        TypedOpExecutionPayload::OrderedProtocol(op) => {
            s.write_u8(3);
            match op {
                OrderedProtocolPayload::Protocol { mode, topo_order } => {
                    s.write_u8(0);
                    let mode_tag: u8 = match mode {
                        ProtocolExecutionMode::InDispatchHostPoll => 0,
                        ProtocolExecutionMode::SubmissionBoundarySplit => 1,
                        ProtocolExecutionMode::DevicePublish => 2,
                    };
                    s.write_u8(mode_tag);
                    s.write_usize(topo_order.len());
                    for id in topo_order {
                        s.write_usize(id.0);
                    }
                }
                OrderedProtocolPayload::Collective {
                    algorithm,
                    transport,
                    deterministic_order,
                    block_threads,
                } => {
                    s.write_u8(1);
                    s.write_serialize(algorithm);
                    s.write_serialize(transport);
                    s.write_bool(*deterministic_order);
                    s.write_u32(*block_threads);
                }
                OrderedProtocolPayload::OrderedRegion {
                    primary_reason,
                    all_reasons,
                    block_threads,
                } => {
                    s.write_u8(2);
                    let reason_tag = |r: OrderedRegionReason| -> u8 {
                        match r {
                            OrderedRegionReason::ExactPrecisionRequired => 0,
                            OrderedRegionReason::DataDependentWhile => 1,
                            OrderedRegionReason::SideEffectingOrder => 2,
                        }
                    };
                    s.write_u8(reason_tag(*primary_reason));
                    s.write_usize(all_reasons.len());
                    for &r in all_reasons {
                        s.write_u8(reason_tag(r));
                    }
                    s.write_u32(*block_threads);
                }
            }
        }
        TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
            node_indices,
            is_horizontal_sibling,
            equal_col_extent,
        }) => {
            s.write_u8(4);
            // Position-independent arity so identical repeated layers share keys.
            s.write_usize(node_indices.len());
            s.write_bool(*is_horizontal_sibling);
            s.write_bool(*equal_col_extent);
        }
    }
}

fn encode_physical_spec_code_identity<S: StructuralSink>(
    s: &mut S,
    spec: &PhysicalCandidateSpec,
    normalize_runtime_splits: bool,
) {
    // Exhaustive destructuring separates emitted-code execution identity from
    // diagnostic names and ranking-only cost/traffic fields (EP3).
    let PhysicalCandidateSpec {
        id: _, // diagnostic candidate name only
        block_threads,
        subgroup_width,
        estimated_grid: _, // ranking only; symbolic grid lives on the realization
        smem_bytes,
        regs_per_thread,
        union_tax_extra_regs,
        compute,
        link_us: _,               // cost-model pricing input only
        global_bytes: _,          // cost-model pricing input only
        l2_bytes: _,              // cost-model pricing input only
        repeated_read_bytes: _,   // cost-model pricing input only
        instruction_demand: _,    // cost-model pricing input only
        workgroup_traffic: _,     // cost-model pricing input only
        dynamic_barriers_per_cta,
        launch_count,
    } = spec;
    s.write_u32(*block_threads);
    s.write_u32(*subgroup_width);
    s.write_u32(*smem_bytes);
    s.write_u32(*regs_per_thread);
    s.write_u32(*union_tax_extra_regs);
    let matrix_atoms = compute.matrix_atoms();
    s.write_usize(matrix_atoms.len());
    for &(atom, _) in matrix_atoms {
        s.write_usize(atom.index());
        s.write_serialize(&atom.exact_math());
    }
    s.write_bool(compute.vector_fp32_ops() > 0.0);
    s.write_bool(compute.unpriced_residual_ops() > 0.0);
    if !normalize_runtime_splits {
        s.write_serialize(dynamic_barriers_per_cta);
    }
    s.write_u32(*launch_count);
}

fn encode_execution_phase<S: StructuralSink>(
    s: &mut S,
    phase: &ExecutionPhaseSpec,
    normalize_runtime_splits: bool,
) {
    let ExecutionPhaseSpec {
        launch_index,
        phase_index,
        diagnostic_label: _, // diagnostic only
        launch_spec,
    } = phase;
    s.write_u32(*launch_index);
    s.write_u32(*phase_index);
    match launch_spec {
        Some(spec) => {
            s.write_u8(1);
            encode_physical_spec_code_identity(s, spec, normalize_runtime_splits);
        }
        None => s.write_u8(0),
    }
}

fn encode_fence_scope<S: StructuralSink>(s: &mut S, scope: DerivedFenceScope) {
    let tag: u8 = match scope {
        DerivedFenceScope::Subgroup => 0,
        DerivedFenceScope::Threadgroup => 1,
        DerivedFenceScope::Device => 2,
    };
    s.write_u8(tag);
}

fn encode_launch_operands<S: StructuralSink>(
    s: &mut S,
    selected_planes: &[SelectedPlanePlan],
    local_temps: &[LocalTempRequest],
    local_layout: &LaunchLocalSmemLayout,
    derived_fences: &[DerivedFence],
) {
    s.write_usize(selected_planes.len());
    for sp in selected_planes {
        let SelectedPlanePlan {
            plane_index,
            codec,
            dest_layout,
            rounding,
            per_access_live_bound,
            align_proofs,
            selected_candidate,
            advisory_cost_ns: _, // advisory cost hint only
        } = sp;
        s.write_u8(*plane_index);
        s.write_serialize(codec);
        s.write_serialize(dest_layout);
        s.write_usize(rounding.len());
        for r in rounding {
            s.write_serialize(r);
        }
        match per_access_live_bound {
            LiveByteBound::Known(n) => {
                s.write_u8(1);
                s.write_u64(*n);
            }
            LiveByteBound::Dynamic => s.write_u8(0),
        }
        s.write_serialize(align_proofs);
        let VectorWidthCandidate {
            width_elems,
            width_bytes,
            legal_tail,
            staging,
            estimated_cost_ns: _, // advisory cost hint only
        } = selected_candidate;
        s.write_u8(*width_elems);
        s.write_u8(*width_bytes);
        s.write_bool(*legal_tail);
        s.write_serialize(staging);
    }

    s.write_usize(local_temps.len());
    for lt in local_temps {
        let LocalTempRequest {
            id,
            owner_origin,
            scope,
            elem_bytes,
            extents,
            align_bytes,
            live_interval,
            participant,
            phase_deps,
        } = lt;
        s.write_str(id);
        s.write_str(owner_origin);
        let scope_tag: u8 = match scope {
            ValueReplicationScope::Lane => 0,
            ValueReplicationScope::Cta => 1,
            ValueReplicationScope::Invocation => 2,
        };
        s.write_u8(scope_tag);
        s.write_u32(*elem_bytes);
        s.write_usize(extents.len());
        for ext in extents {
            s.write_serialize(ext);
        }
        s.write_u32(*align_bytes);
        s.write_u32(live_interval.0);
        s.write_u32(live_interval.1);
        let part_tag: u8 = match participant {
            ParticipantKind::LaneSsa => 0,
            ParticipantKind::CrossLaneCollective => 1,
            ParticipantKind::CrossCtaGlobal => 2,
        };
        s.write_u8(part_tag);
        s.write_usize(phase_deps.len());
        for dep in phase_deps {
            s.write_u32(*dep);
        }
    }

    let LaunchLocalSmemLayout {
        total_smem_bytes,
        allocations,
    } = local_layout;
    s.write_u32(*total_smem_bytes);
    s.write_usize(allocations.len());
    for alloc in allocations {
        let LocalTempAllocation {
            id,
            byte_offset,
            byte_len,
            align_bytes,
            participant,
        } = alloc;
        s.write_str(id);
        s.write_u32(*byte_offset);
        s.write_u32(*byte_len);
        s.write_u32(*align_bytes);
        let part_tag: u8 = match participant {
            ParticipantKind::LaneSsa => 0,
            ParticipantKind::CrossLaneCollective => 1,
            ParticipantKind::CrossCtaGlobal => 2,
        };
        s.write_u8(part_tag);
    }

    s.write_usize(derived_fences.len());
    for fence in derived_fences {
        let DerivedFence {
            after_phase,
            before_phase,
            scope,
            reason: _, // diagnostic only
        } = fence;
        s.write_u32(*after_phase);
        s.write_u32(*before_phase);
        encode_fence_scope(s, *scope);
    }
}

fn encode_proof_obligations<S: StructuralSink>(s: &mut S, obligations: &[ProofObligation]) {
    s.write_usize(obligations.len());
    for ob in obligations {
        s.write_serialize(ob);
    }
}

fn encode_bind_requirements<S: StructuralSink>(s: &mut S, reqs: &[TensorBindRequirement]) {
    s.write_usize(reqs.len());
    for req in reqs {
        let TensorBindRequirement {
            tensor,
            requirement,
        } = req;
        s.write_u32(tensor.0);
        s.write_serialize(requirement);
    }
}

fn encode_domain_guard<S: StructuralSink>(s: &mut S, guard: &DomainGuard) {
    let DomainGuard {
        min_extent,
        max_extent,
        divisibility,
    } = guard;
    s.write_u64(*min_extent);
    match max_extent {
        Some(v) => {
            s.write_u8(1);
            s.write_u64(*v);
        }
        None => s.write_u8(0),
    }
    s.write_u64(*divisibility);
}

fn encode_boundary_tensor_layout<S: StructuralSink>(s: &mut S, layout: &BoundaryTensorLayout) {
    let BoundaryTensorLayout {
        port_name,
        placement,
        layout: order,
        repr,
        align_bytes,
    } = layout;
    s.write_str(port_name);
    let place_tag: u8 = match placement {
        OutputPlacement::GlobalDram => 0,
        OutputPlacement::L2Resident => 1,
        OutputPlacement::CtaLocalSmem => 2,
        OutputPlacement::LaneRegister => 3,
    };
    s.write_u8(place_tag);
    match order {
        OutputLayoutOrder::RowMajorContiguous => s.write_u8(0),
        OutputLayoutOrder::ColMajorContiguous => s.write_u8(1),
        OutputLayoutOrder::Tiled {
            tile_outer,
            tile_inner,
        } => {
            s.write_u8(2);
            s.write_u32(*tile_outer);
            s.write_u32(*tile_inner);
        }
        OutputLayoutOrder::PaddedStrided { align_bytes } => {
            s.write_u8(3);
            s.write_u32(*align_bytes);
        }
    }
    match repr {
        Some(r) => {
            s.write_u8(1);
            s.write_serialize(r);
        }
        None => s.write_u8(0),
    }
    s.write_u32(*align_bytes);
}

fn encode_boundary_contract<S: StructuralSink>(s: &mut S, boundary: &BoundaryContract) {
    let BoundaryContract {
        inputs,
        escaping_outputs,
        alias_lifetime,
        domain,
        effects,
        exchange,
    } = boundary;
    s.write_usize(inputs.len());
    for inp in inputs {
        encode_boundary_tensor_layout(s, inp);
    }
    s.write_usize(escaping_outputs.len());
    for out in escaping_outputs {
        encode_boundary_tensor_layout(s, out);
    }
    let AliasLifetimeContract {
        clobbered_inputs,
        in_place_aliases,
        escaping_live_ranges,
    } = alias_lifetime;
    s.write_usize(clobbered_inputs.len());
    for item in clobbered_inputs {
        s.write_str(item);
    }
    s.write_usize(in_place_aliases.len());
    for (o, i) in in_place_aliases {
        s.write_str(o);
        s.write_str(i);
    }
    s.write_usize(escaping_live_ranges.len());
    for item in escaping_live_ranges {
        s.write_str(item);
    }
    encode_domain_guard(s, domain);
    let EffectBarrierContract {
        max_fence_scope,
        preserves_exact_order,
        has_external_sync,
    } = effects;
    match max_fence_scope {
        Some(scope) => {
            s.write_u8(1);
            encode_fence_scope(s, *scope);
        }
        None => s.write_u8(0),
    }
    s.write_bool(*preserves_exact_order);
    s.write_bool(*has_external_sync);
    match exchange {
        Some(ex) => {
            s.write_u8(1);
            encode_exchange(s, ex);
        }
        None => s.write_u8(0),
    }
}

fn encode_exchange<S: StructuralSink>(s: &mut S, ex: &CollectiveRealization) {
    // Physical key excludes process-local Arc pointers.
    s.write_serialize(&ex.physical_key());
    s.write_serialize(&ex.op());
    s.write_usize(ex.ranks().len());
    for r in ex.ranks() {
        s.write_u32(r.0);
    }
    s.write_u64(ex.payload_bytes());
    s.write_bool(ex.exact());
}

fn encode_launch_units<S: StructuralSink>(
    s: &mut S,
    units: &[ComposedLaunchUnit],
    normalize_runtime_splits: bool,
) {
    s.write_usize(units.len());
    for unit in units {
        let ComposedLaunchUnit {
            loaded: _, // Observed after emission, affects pricing only.
            launch_index,
            owned_origins: _, // Position-independent; provenance lives in origin_sub_dags.
            payload,
            diagnostic_label: _, // diagnostic only
            launch_payload,
            local_layout,
            derived_fences,
            selected_planes,
            local_temps,
            proof_obligations,
            bind_requirements,
            collective_hop_plans,
        } = unit;
        s.write_u32(*launch_index);
        encode_typed_payload(s, payload, normalize_runtime_splits);
        s.write_usize(collective_hop_plans.len());
        for hop in collective_hop_plans {
            s.write_serialize(hop);
        }
        let LaunchPayloadSpec {
            launch_index: lp_index,
            physical_spec,
            phases,
        } = launch_payload;
        s.write_u32(*lp_index);
        encode_physical_spec_code_identity(s, physical_spec, normalize_runtime_splits);
        s.write_usize(phases.len());
        for ph in phases {
            encode_execution_phase(s, ph, normalize_runtime_splits);
        }
        encode_launch_operands(s, selected_planes, local_temps, local_layout, derived_fences);
        encode_proof_obligations(s, proof_obligations);
        encode_bind_requirements(s, bind_requirements);
    }
}

fn encode_origin_sub_dags<S: StructuralSink>(
    s: &mut S,
    origin_sub_dags: &[OriginLaunchSubDag],
    normalize_runtime_splits: bool,
) {
    s.write_usize(origin_sub_dags.len());
    // Normalize entry_instance by first use to preserve cross-layer sharing.
    let mut entry_ordinals = HashMap::new();
    for member in origin_sub_dags {
        let OriginLaunchSubDag {
            origin,
            alternative,
            launch_indices,
            phase_provenance,
            local_layout,
            derived_fences,
        } = member;
        let next = entry_ordinals.len() as u64;
        let entry = *entry_ordinals.entry(origin.entry_instance).or_insert(next);
        s.write_u64(entry);
        s.write_u32(origin.stmt_id.0);
        encode_typed_payload(s, &alternative.payload, normalize_runtime_splits);
        s.write_usize(launch_indices.len());
        for &li in launch_indices {
            s.write_u32(li);
        }
        s.write_usize(phase_provenance.len());
        for phase in phase_provenance {
            let OriginPhaseProvenance {
                local_launch_index,
                local_phase_index,
                physical_launch_index,
                physical_phase_index,
            } = phase;
            s.write_u32(*local_launch_index);
            s.write_u32(*local_phase_index);
            s.write_u32(*physical_launch_index);
            s.write_u32(*physical_phase_index);
        }
        encode_launch_operands(
            s,
            &alternative.selected_planes,
            &alternative.local_temps,
            local_layout,
            derived_fences,
        );
    }
}

fn encode_executable_alternative<S: StructuralSink>(
    s: &mut S,
    alt: &ExecutableAlternative,
    local_layout: &LaunchLocalSmemLayout,
    derived_fences: &[DerivedFence],
    normalize_runtime_splits: bool,
) {
    let ExecutableAlternative {
        payload,
        diagnostic_label: _, // diagnostic only
        phases,
        selected_planes,
        local_temps,
        eligibility,
        proof_obligations,
        bind_requirements,
        physical_spec,
    } = alt;
    encode_typed_payload(s, payload, normalize_runtime_splits);
    s.write_usize(phases.len());
    for ph in phases {
        encode_execution_phase(s, ph, normalize_runtime_splits);
    }
    encode_launch_operands(s, selected_planes, local_temps, local_layout, derived_fences);
    encode_domain_guard(s, &DomainGuard::from(eligibility));
    encode_proof_obligations(s, proof_obligations);
    encode_bind_requirements(s, bind_requirements);
    encode_physical_spec_code_identity(s, physical_spec, normalize_runtime_splits);
}

fn encode_vertical_fusion_decisions<S: StructuralSink>(
    s: &mut S,
    decisions: &[VerticalFusionDecisionKey],
) {
    s.write_usize(decisions.len());
    for d in decisions {
        let VerticalFusionDecisionKey {
            producer_origin,
            consumer_origin,
            site_index,
            fused,
        } = d;
        s.write_u32(*site_index);
        s.write_bool(*fused);
        match producer_origin {
            Some(orig) => {
                s.write_u8(1);
                s.write_u64(orig.entry_instance.0);
                s.write_u32(orig.stmt_id.0);
            }
            None => s.write_u8(0),
        }
        match consumer_origin {
            Some(orig) => {
                s.write_u8(1);
                s.write_u64(orig.entry_instance.0);
                s.write_u32(orig.stmt_id.0);
            }
            None => s.write_u8(0),
        }
    }
}

fn encode_param_binding<S: StructuralSink>(s: &mut S, param: ParamBinding) {
    match param {
        ParamBinding::Unit => s.write_u8(0),
        ParamBinding::Split(k) => {
            s.write_u8(1);
            s.write_u32(k);
        }
    }
}

fn encode_legal_param_domain<S: StructuralSink>(s: &mut S, domain: &LegalParamDomain) {
    match domain {
        LegalParamDomain::Unit => s.write_u8(0),
        LegalParamDomain::Interval { lo, hi } => {
            s.write_u8(1);
            s.write_u32(*lo);
            s.write_u32(*hi);
        }
        LegalParamDomain::Explicit(vals) => {
            s.write_u8(2);
            s.write_usize(vals.len());
            for &v in vals.iter() {
                s.write_u32(v);
            }
        }
    }
}

// ============================================================================
// Public Hash Helpers
// ============================================================================

/// Exhaustively hash the emitted-code identity of a [`PhysicalCandidateSpec`],
/// ignoring diagnostic `id` and ranking-only `estimated_grid` / traffic fields.
pub fn hash_physical_spec_code_identity(
    h: &mut Sha256,
    spec: &PhysicalCandidateSpec,
    normalize_runtime_splits: bool,
) {
    encode_physical_spec_code_identity(h, spec, normalize_runtime_splits);
}

/// Exhaustively hash the emitted-code identity of [`ComposedLaunchUnit`]s.
pub fn hash_launch_units_code_identity(
    h: &mut Sha256,
    units: &[ComposedLaunchUnit],
    normalize_runtime_splits: bool,
) {
    encode_launch_units(h, units, normalize_runtime_splits);
}

/// Exhaustively hash a [`TypedOpExecutionPayload`], normalizing ONLY runtime-bound
/// split parameters when `normalize_runtime_splits` is `true`.
pub fn hash_typed_payload_code_identity(
    h: &mut Sha256,
    payload: &TypedOpExecutionPayload,
    normalize_runtime_splits: bool,
) {
    encode_typed_payload(h, payload, normalize_runtime_splits);
}

// ============================================================================
// 2. CodeFamilyKey
// ============================================================================

/// Cryptographic identity of an emitted code artifact family.
///
/// Two variants sharing the same `CodeFamilyKey` emit bit-for-bit identical
/// native code (differing at most in runtime-bound split parameters such as
/// `ContractSplit::partitions` or `DecodeAttentionConfig::split_count`).
/// Built via exhaustive structural destructuring of every payload variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CodeFamilyKey(pub [u8; 32]);

impl CodeFamilyKey {
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Derive the [`CodeFamilyKey`] directly from a single [`TypedOpExecutionPayload`].
    pub fn from_payload(payload: &TypedOpExecutionPayload) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.code-family.payload.v1\0");
        encode_typed_payload(&mut h, payload, true);
        Self(h.finalize().into())
    }

    /// Derive the [`CodeFamilyKey`] for a single [`ExecutableAlternative`] and its
    /// solved launch-local SMEM layout and derived fences.
    pub fn from_alternative(
        alt: &ExecutableAlternative,
        local_layout: &LaunchLocalSmemLayout,
        derived_fences: &[DerivedFence],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.code-family.alt.v1\0");
        encode_executable_alternative(&mut h, alt, local_layout, derived_fences, true);
        Self(h.finalize().into())
    }

    /// Derive the [`CodeFamilyKey`] for a [`FrontierAlternative`].
    pub fn from_frontier(alt: &FrontierAlternative) -> Self {
        Self::from_alternative(&alt.alternative, &alt.local_layout, &alt.derived_fences)
    }

    /// Derive the [`CodeFamilyKey`] for a [`CoupledGroupAlternative`].
    pub fn from_coupled_group(group: &CoupledGroupAlternative) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.code-family.coupled.v1\0");
        encode_executable_alternative(
            &mut h,
            &group.merged.alternative,
            &group.merged.local_layout,
            &group.merged.derived_fences,
            true,
        );
        h.write_usize(group.member_records.len());
        let mut entry_ordinals = HashMap::new();
        for member in &group.member_records {
            let next = entry_ordinals.len() as u64;
            let entry = *entry_ordinals
                .entry(member.origin.entry_instance)
                .or_insert(next);
            h.write_u64(entry);
            h.write_u32(member.origin.stmt_id.0);
            encode_typed_payload(&mut h, &member.record.alternative.payload, true);
            h.write_usize(member.local_launch_indices.len());
            for &li in &member.local_launch_indices {
                h.write_u32(li);
            }
            h.write_bool(member.in_primary_body);
        }
        Self(h.finalize().into())
    }

    /// Derive the [`CodeFamilyKey`] for a sequence of [`ComposedLaunchUnit`]s.
    pub fn from_launch_units(units: &[ComposedLaunchUnit]) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.code-family.units.v1\0");
        encode_launch_units(&mut h, units, true);
        Self(h.finalize().into())
    }

    /// Derive the [`CodeFamilyKey`] for a full [`RegionAlternative`] and its
    /// realization-specific `vertical_fusion_decisions`.
    pub fn from_region_alternative(
        proposal: &RegionAlternative,
        vertical_fusion_decisions: &[VerticalFusionDecisionKey],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.code-family.region.v1\0");
        encode_executable_alternative(
            &mut h,
            &proposal.alternative,
            &proposal.local_layout,
            &proposal.derived_fences,
            true,
        );
        encode_origin_sub_dags(&mut h, &proposal.origin_sub_dags, true);
        encode_launch_units(&mut h, &proposal.launch_units, true);
        encode_vertical_fusion_decisions(&mut h, vertical_fusion_decisions);
        Self(h.finalize().into())
    }
}

// ============================================================================
// 3. EvidenceScope
// ============================================================================

/// Applicability scope for a loaded driver/compiler resource observation.
///
/// Ensures loaded `FormedKernelResources` NEVER silently crosses targets,
/// compiler options, device legality capabilities, driver epochs, or unproved
/// parameter subdomains.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EvidenceScope {
    pub code_family: CodeFamilyKey,
    pub target_hash: [u8; 32],
    pub options_hash: [u8; 32],
    pub device_legality_hash: [u8; 32],
    pub driver_epoch: u64,
    pub proved_domain: LegalParamDomain,
}

impl EvidenceScope {
    /// Deterministic SHA-256 digest of this scope for compact cache keying.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.evidence-scope.v1\0");
        h.update(self.code_family.0);
        h.update(self.target_hash);
        h.update(self.options_hash);
        h.update(self.device_legality_hash);
        h.write_u64(self.driver_epoch);
        encode_legal_param_domain(&mut h, &self.proved_domain);
        h.finalize().into()
    }

    /// True iff this scope covers `param`.
    pub fn covers_param(&self, param: ParamBinding) -> bool {
        self.proved_domain.contains_binding(param)
    }

    /// True iff `self` and `other` share the exact same `(code_family, target,
    /// options, device_legality, driver_epoch)` environment AND their
    /// `proved_domain`s have non-empty intersection.
    pub fn intersects(&self, other: &Self) -> bool {
        self.code_family == other.code_family
            && self.target_hash == other.target_hash
            && self.options_hash == other.options_hash
            && self.device_legality_hash == other.device_legality_hash
            && self.driver_epoch == other.driver_epoch
            && legal_param_domains_intersect(&self.proved_domain, &other.proved_domain)
    }
}

/// Exact, allocation-free intersection test over two [`LegalParamDomain`]s
/// (`Unit`, `Interval`, `Explicit`).
pub fn legal_param_domains_intersect(a: &LegalParamDomain, b: &LegalParamDomain) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    match (a, b) {
        (LegalParamDomain::Unit, LegalParamDomain::Unit) => true,
        (LegalParamDomain::Unit, _) | (_, LegalParamDomain::Unit) => false,
        (
            LegalParamDomain::Interval { lo: a0, hi: a1 },
            LegalParamDomain::Interval { lo: b0, hi: b1 },
        ) => *a0 <= *b1 && *b0 <= *a1,
        (LegalParamDomain::Interval { lo, hi }, LegalParamDomain::Explicit(vals))
        | (LegalParamDomain::Explicit(vals), LegalParamDomain::Interval { lo, hi }) => {
            let pos = vals.partition_point(|&v| v < *lo);
            pos < vals.len() && vals[pos] <= *hi
        }
        (LegalParamDomain::Explicit(va), LegalParamDomain::Explicit(vb)) => {
            let (mut i, mut j) = (0usize, 0usize);
            while i < va.len() && j < vb.len() {
                match va[i].cmp(&vb[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => return true,
                }
            }
            false
        }
    }
}

// ============================================================================
// 4. GroupExecutionKey & BoundExecutionKey
// ============================================================================

/// Concrete bound execution identity for a single group realization, combining
/// its [`CodeFamilyKey`], concrete [`ParamBinding`], [`BoundaryContract`], and
/// concrete runtime dispatch bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GroupExecutionKey(pub [u8; 32]);

impl GroupExecutionKey {
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        code_family: CodeFamilyKey,
        param: ParamBinding,
        boundary: &BoundaryContract,
        alt: &ExecutableAlternative,
        local_layout: &LaunchLocalSmemLayout,
        derived_fences: &[DerivedFence],
        origin_sub_dags: &[OriginLaunchSubDag],
        launch_units: &[ComposedLaunchUnit],
        launch_edges: &[DagMaterializationEdge],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.group-exec.v1\0");
        h.update(code_family.0);
        encode_param_binding(&mut h, param);
        encode_boundary_contract(&mut h, boundary);
        encode_executable_alternative(&mut h, alt, local_layout, derived_fences, false);
        encode_origin_sub_dags(&mut h, origin_sub_dags, false);
        encode_launch_units(&mut h, launch_units, false);
        h.write_usize(launch_edges.len());
        for edge in launch_edges {
            h.write_usize(edge.from);
            h.write_usize(edge.to);
        }
        Self(h.finalize().into())
    }

    pub fn from_frontier(
        code_family: CodeFamilyKey,
        param: ParamBinding,
        boundary: &BoundaryContract,
        alt: &FrontierAlternative,
    ) -> Self {
        Self::from_parts(
            code_family,
            param,
            boundary,
            &alt.alternative,
            &alt.local_layout,
            &alt.derived_fences,
            &[],
            &[],
            &alt.internal_edges,
        )
    }

    /// Derive a concrete parametric [`GroupExecutionKey`] from a precomputed
    /// family-base key (`ParamBinding::Unit`) and a concrete [`ParamBinding`]
    /// in O(1) with zero heap allocations.
    #[inline]
    pub fn bind_param(base: Self, param: ParamBinding) -> Self {
        match param {
            ParamBinding::Unit => base,
            ParamBinding::Split(_) => {
                let mut h = Sha256::new();
                h.update(b"seismic.identity.group-exec.param.v1\0");
                h.update(base.0);
                encode_param_binding(&mut h, param);
                Self(h.finalize().into())
            }
        }
    }
}

/// Concrete bound execution identity for a complete region realization,
/// strictly combining [`CodeFamilyKey`] + runtime dispatch bindings
/// (symbolic grid/block, [`ParamBinding`], [`BoundaryContract`],
/// `origin_sub_dags`, `launch_edges`, `vertical_fusion_decisions`).
///
/// Diagnostic `id` and `diagnostic_label` are NEVER included.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoundExecutionKey(pub [u8; 32]);

impl BoundExecutionKey {
    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Compose a [`BoundExecutionKey`] from per-group [`GroupExecutionKey`]s,
    /// inter-group launch edges, and `vertical_fusion_decisions`.
    pub fn compose_groups(
        groups: &[GroupExecutionKey],
        launch_edges: &[(usize, usize)],
        vertical_fusion_decisions: &[VerticalFusionDecisionKey],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.bound-exec.composed.v1\0");
        h.write_usize(groups.len());
        for g in groups {
            h.update(g.0);
        }
        h.write_usize(launch_edges.len());
        for &(from, to) in launch_edges {
            h.write_usize(from);
            h.write_usize(to);
        }
        encode_vertical_fusion_decisions(&mut h, vertical_fusion_decisions);
        Self(h.finalize().into())
    }

    /// Derive the [`BoundExecutionKey`] for a concrete [`RegionAlternative`].
    pub fn from_region_alternative(
        proposal: &RegionAlternative,
        param: ParamBinding,
        vertical_fusion_decisions: &[VerticalFusionDecisionKey],
    ) -> Self {
        let code_family =
            CodeFamilyKey::from_region_alternative(proposal, vertical_fusion_decisions);
        let boundary = BoundaryContract::from_region(proposal);
        let group = GroupExecutionKey::from_parts(
            code_family,
            param,
            &boundary,
            &proposal.alternative,
            &proposal.local_layout,
            &proposal.derived_fences,
            &proposal.origin_sub_dags,
            &proposal.launch_units,
            &proposal.internal_edges,
        );
        let edges: Vec<(usize, usize)> = proposal
            .internal_edges
            .iter()
            .map(|e| (e.from, e.to))
            .collect();
        Self::compose_groups(&[group], &edges, vertical_fusion_decisions)
    }

    /// Derive the [`BoundExecutionKey`] for a single [`FrontierAlternative`].
    pub fn from_frontier(
        alt: &FrontierAlternative,
        param: ParamBinding,
        exchange: Option<CollectiveRealization>,
        vertical_fusion_decisions: &[VerticalFusionDecisionKey],
    ) -> Self {
        let code_family = CodeFamilyKey::from_frontier(alt);
        let boundary = BoundaryContract::from_frontier(alt, exchange);
        let group = GroupExecutionKey::from_frontier(code_family, param, &boundary, alt);
        let edges: Vec<(usize, usize)> = alt
            .internal_edges
            .iter()
            .map(|e| (e.from, e.to))
            .collect();
        Self::compose_groups(&[group], &edges, vertical_fusion_decisions)
    }

    /// Bind a structural [`BoundExecutionKey`] to an occurrence-specific digest
    /// (history, scan visits, alias/weight provenance).
    pub fn with_occurrence_digest(self, occurrence_digest: [u8; 32]) -> Self {
        let mut h = Sha256::new();
        h.update(b"seismic.identity.bound-exec.occurrence.v1\0");
        h.update(self.0);
        h.update(occurrence_digest);
        Self(h.finalize().into())
    }
}

// ============================================================================
// 5. CanonicalKey (Deterministic Total Structural Order — Never by Hash/Ptr)
// ============================================================================

/// Structural topology key ordered deterministically without any hash, pointer,
/// or insertion-order dependence.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TopologyCanonicalKey {
    pub vertical_fusion_decisions: Vec<VerticalFusionDecisionKey>,
    pub launch_edges: Vec<(usize, usize)>,
}

/// Non-parametric structural key for one group realization.
///
/// Encodes the normalized structural representation (runtime split parameters
/// normalized out, diagnostic labels/IDs excluded) into
/// canonical unhashed bytes so lexicographic ordering is strictly deterministic,
/// invariant under interning/rebinding, and never orders by hash digest or pointer.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GroupStructuralKey {
    pub provider_id: ProductionProviderId,
    pub structural_bytes: Vec<u8>,
}

impl GroupStructuralKey {
    pub fn from_frontier(
        alt: &FrontierAlternative,
        exchange: Option<CollectiveRealization>,
    ) -> Self {
        let boundary = BoundaryContract::from_frontier(alt, exchange);
        let mut buf = Vec::new();
        encode_executable_alternative(
            &mut buf,
            &alt.alternative,
            &alt.local_layout,
            &alt.derived_fences,
            true,
        );
        encode_boundary_contract(&mut buf, &boundary);
        Self {
            provider_id: alt.alternative.production_provider_id(),
            structural_bytes: buf,
        }
    }

    pub fn from_region_alternative(proposal: &RegionAlternative) -> Self {
        let boundary = BoundaryContract::from_region(proposal);
        let mut buf = Vec::new();
        encode_executable_alternative(
            &mut buf,
            &proposal.alternative,
            &proposal.local_layout,
            &proposal.derived_fences,
            true,
        );
        encode_origin_sub_dags(&mut buf, &proposal.origin_sub_dags, true);
        encode_launch_units(&mut buf, &proposal.launch_units, true);
        encode_boundary_contract(&mut buf, &boundary);
        Self {
            provider_id: proposal.alternative.production_provider_id(),
            structural_bytes: buf,
        }
    }
}

/// Deterministic total structural order over concrete region executions:
/// `(topology, groups, param_bindings)`.
///
/// Numeric [`ParamBinding::Split(s)`] orders ascending by `s` strictly AFTER
/// all earlier fixed structural components (`topology`, `groups`) — NEVER
/// ordered by hash value, pointer address, or local insertion index.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CanonicalKey {
    pub topology: TopologyCanonicalKey,
    pub groups: Vec<GroupStructuralKey>,
    pub param_bindings: Vec<ParamBinding>,
}

impl CanonicalKey {
    pub fn new(
        topology: TopologyCanonicalKey,
        groups: Vec<GroupStructuralKey>,
        param_bindings: Vec<ParamBinding>,
    ) -> Self {
        Self {
            topology,
            groups,
            param_bindings,
        }
    }

    pub fn from_frontier(
        alt: &FrontierAlternative,
        param: ParamBinding,
        exchange: Option<CollectiveRealization>,
        vertical_fusion_decisions: Vec<VerticalFusionDecisionKey>,
    ) -> Self {
        let launch_edges = alt
            .internal_edges
            .iter()
            .map(|e| (e.from, e.to))
            .collect();
        Self {
            topology: TopologyCanonicalKey {
                vertical_fusion_decisions,
                launch_edges,
            },
            groups: vec![GroupStructuralKey::from_frontier(alt, exchange)],
            param_bindings: vec![param],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::{ComputeDemand, EventDemand, InstructionDemand};
    use crate::planning::providers::contract_map::ContractForm;
    use crate::planning::providers::reduce_attention::DecodeExecution;
    use crate::{
        AccessMode, CodeWordSchedule, ContractionMap, ExecutionMapping, MultiRowWarpMapping,
        OnlineSoftmaxDecodePlan, WarpRowLayout,
    };
    use seismic_lang::registry::representation;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{SymExpr, TensorId};
    use seismic_operand::{
        DecodePlacement, ExecutableOperandRecipe, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
        MatrixLayoutTransparency, MatrixScaleSupport, OperandFormat, OperandView,
    };
    use std::sync::Arc;

    fn dummy_spec(id: &str) -> PhysicalCandidateSpec {
        PhysicalCandidateSpec {
            id: id.to_string(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [8, 1, 1],
            smem_bytes: 4096,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(1024.0),
            link_us: 0.0,
            global_bytes: 65536,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(1),
            launch_count: 1,
        }
    }

    fn wrap_frontier(
        payload: TypedOpExecutionPayload,
        spec: PhysicalCandidateSpec,
        diagnostic_label: &'static str,
    ) -> FrontierAlternative {
        let eligibility = CandidateEligibility {
            min_extent: 1,
            max_extent: Some(128),
            divisibility: 1,
        };
        let continuation = ContinuationSignature::global_row_major(None, 16, &eligibility);
        let alt = ExecutableAlternative {
            payload,
            diagnostic_label,
            phases: vec![ExecutionPhaseSpec::single_launch(0, diagnostic_label)],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility,
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: spec,
        };
        FrontierAlternative::new(
            alt,
            LaunchLocalSmemLayout {
                total_smem_bytes: 4096,
                allocations: Vec::new(),
            },
            Vec::new(),
            continuation,
            EffectBarrierContract {
                max_fence_scope: Some(DerivedFenceScope::Threadgroup),
                preserves_exact_order: false,
                has_external_sync: false,
            },
            1.0,
        )
    }

    fn make_wy_plan(
        mma_atom: Option<MatrixAtomSpec>,
        stage_dtype: Option<DType>,
    ) -> MatrixWyPhasePlan {
        MatrixWyPhasePlan {
            tile: MatrixWyTileConfig {
                chunk_c: 64,
                bv: 32,
                w_cap: 128,
                block_threads: 128,
                subgroup_width: 32,
            },
            mma_atom,
            mma_atom_index: Some(0),
            stage_dtype,
            smem_bytes: 16384,
            p_stage_d: 0,
            p_phase1a_read_d: 1,
            p_stage_long: 2,
            p_long_read: 3,
            p_phase1bc_write: 4,
            p_phase2_read: 5,
            p_phase3ab_write: 6,
            p_end: 7,
            d_c_has_alias: false,
            reduce_phases: vec![(1, 2)],
        }
    }

    fn sample_mma_atom(a: MatrixElem, m: u32, n: u32, k: u32) -> MatrixAtomSpec {
        MatrixAtomSpec {
            m,
            n,
            k,
            a,
            b: a,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        }
    }

    #[test]
    fn matrix_chunked_wy_distinguishes_mma_atom_and_stage_dtype() {
        let atom_f16 = sample_mma_atom(MatrixElem::F16, 16, 8, 16);
        let atom_bf16 = sample_mma_atom(MatrixElem::BF16, 16, 8, 16);

        let simt = wrap_frontier(
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(Box::new(
                make_wy_plan(None, None),
            ))),
            dummy_spec("wy_simt"),
            "scan_wy",
        );
        let mma_f16 = wrap_frontier(
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(Box::new(
                make_wy_plan(Some(atom_f16.clone()), Some(DType::F16)),
            ))),
            dummy_spec("wy_f16"),
            "scan_wy",
        );
        let mma_bf16 = wrap_frontier(
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(Box::new(
                make_wy_plan(Some(atom_bf16), Some(DType::BF16)),
            ))),
            dummy_spec("wy_bf16"),
            "scan_wy",
        );
        let mma_f16_different_stage = wrap_frontier(
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(Box::new(
                make_wy_plan(Some(atom_f16), Some(DType::BF16)),
            ))),
            dummy_spec("wy_f16_bf16_stage"),
            "scan_wy",
        );

        let keys: Vec<_> = [&simt, &mma_f16, &mma_bf16, &mma_f16_different_stage]
            .iter()
            .map(|f| {
                (
                    CodeFamilyKey::from_frontier(f),
                    BoundExecutionKey::from_frontier(f, ParamBinding::Unit, None, &[]),
                    CanonicalKey::from_frontier(f, ParamBinding::Unit, None, Vec::new()),
                )
            })
            .collect();

        for i in 0..keys.len() {
            for j in (i + 1)..keys.len() {
                assert_ne!(keys[i].0, keys[j].0, "CodeFamilyKey collision between {i} and {j}");
                assert_ne!(keys[i].1, keys[j].1, "BoundExecutionKey collision between {i} and {j}");
                assert_ne!(keys[i].2, keys[j].2, "CanonicalKey collision between {i} and {j}");
            }
        }
    }

    fn make_contract_split_frontier(partitions: u32, id: &str) -> FrontierAlternative {
        let fmt = OperandFormat::dense(representation("f16").unwrap(), DType::F16);
        let recipe = ExecutableOperandRecipe::try_new(
            fmt,
            OperandView::DirectNative(MatrixElem::F16),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            Vec::new(),
            false,
        )
        .unwrap();
        let mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(32),
            tile_n: 4,
            rows_per_warp: 1,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        };
        let realization = ContractMrwRealization {
            contract_map: ContractionMap {
                origins: None,
                output_body: None,
                logical_m: SymExpr::Const(1),
                logical_n: SymExpr::Const(32),
                logical_k: SymExpr::Const(2560),
                k_start: SymExpr::Const(0),
                k_step: SymExpr::Const(1),
                a_tensor: TensorId(0),
                a_physical_m: None,
                a_physical_k: None,
                a_is_reshaped_rank3: false,
                b_tensor: TensorId(1),
                b_physical_n: None,
                b_physical_n_axis: None,
                b_physical_k: None,
                batched_rank3: None,
            },
            a_recipe: recipe.clone(),
            b_recipe: recipe,
            tile_k: 64,
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 1,
                lane_axis: 2,
            },
            mrw_mapping: Arc::new(mrw),
            split: Some(ContractSplit {
                partitions,
                partial_grid: [
                    SymExpr::Const(8),
                    SymExpr::Const(1),
                    SymExpr::Const(i64::from(partitions)),
                ],
            }),
            symbolic_grid: [SymExpr::Const(8), SymExpr::Const(1), SymExpr::Const(1)],
        };
        let mut spec = dummy_spec(id);
        spec.estimated_grid = [8, 1, u64::from(partitions)];
        wrap_frontier(
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractMultiRowWarp {
                form: ContractForm::Dense2D,
                rows_per_warp: 1,
                warps_per_cta: 4,
                block_threads: 128,
                realization: Box::new(realization),
            }),
            spec,
            "contract_split_k",
        )
    }

    fn make_decode_split_frontier(split_count: u32, id: &str) -> FrontierAlternative {
        let cfg = DecodeAttentionConfig {
            w_cap: Some(128),
            g_tile: 4,
            sg_width: 32,
            num_sg: 4,
            split_count,
            execution: DecodeExecution::RegisterSplit(OnlineSoftmaxDecodePlan {
                split_count,
                w_cap: 128,
                g_tile: 4,
                sg_width: 32,
                num_sg: 4,
                w_proven_within_cap: true,
                direct_kv_regs: true,
                merge_k_chunk: 2,
                merge_passes: 2,
                merge_smem_bytes: 1024,
            }),
        };
        let mut spec = dummy_spec(id);
        spec.estimated_grid = [8, 1, u64::from(split_count)];
        // DecodeSplitKv subgroup_barriers / dynamic_barriers vary with split_count.
        spec.dynamic_barriers_per_cta = EventDemand::Exact(u64::from(split_count));
        wrap_frontier(
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)),
            spec,
            "reduce_attention_decode_split_kv",
        )
    }

    #[test]
    fn split_siblings_share_code_family_distinct_bound_ordered_by_s() {
        let c2 = make_contract_split_frontier(2, "c_s2");
        let c8 = make_contract_split_frontier(8, "c_s8");
        let c16 = make_contract_split_frontier(16, "c_s16");

        assert_eq!(CodeFamilyKey::from_frontier(&c2), CodeFamilyKey::from_frontier(&c8));
        assert_eq!(CodeFamilyKey::from_frontier(&c8), CodeFamilyKey::from_frontier(&c16));

        let bk2 = BoundExecutionKey::from_frontier(&c2, ParamBinding::Split(2), None, &[]);
        let bk8 = BoundExecutionKey::from_frontier(&c8, ParamBinding::Split(8), None, &[]);
        let bk16 = BoundExecutionKey::from_frontier(&c16, ParamBinding::Split(16), None, &[]);
        assert_ne!(bk2, bk8);
        assert_ne!(bk8, bk16);

        let ck2 = CanonicalKey::from_frontier(&c2, ParamBinding::Split(2), None, Vec::new());
        let ck8 = CanonicalKey::from_frontier(&c8, ParamBinding::Split(8), None, Vec::new());
        let ck16 = CanonicalKey::from_frontier(&c16, ParamBinding::Split(16), None, Vec::new());
        assert!(ck2 < ck8);
        assert!(ck8 < ck16);

        // Same invariant for DecodeSplitKv.
        let d2 = make_decode_split_frontier(2, "d_s2");
        let d4 = make_decode_split_frontier(4, "d_s4");
        let d8 = make_decode_split_frontier(8, "d_s8");

        assert_eq!(CodeFamilyKey::from_frontier(&d2), CodeFamilyKey::from_frontier(&d4));
        assert_eq!(CodeFamilyKey::from_frontier(&d4), CodeFamilyKey::from_frontier(&d8));

        let db2 = BoundExecutionKey::from_frontier(&d2, ParamBinding::Split(2), None, &[]);
        let db4 = BoundExecutionKey::from_frontier(&d4, ParamBinding::Split(4), None, &[]);
        let db8 = BoundExecutionKey::from_frontier(&d8, ParamBinding::Split(8), None, &[]);
        assert_ne!(db2, db4);
        assert_ne!(db4, db8);

        let dc2 = CanonicalKey::from_frontier(&d2, ParamBinding::Split(2), None, Vec::new());
        let dc4 = CanonicalKey::from_frontier(&d4, ParamBinding::Split(4), None, Vec::new());
        let dc8 = CanonicalKey::from_frontier(&d8, ParamBinding::Split(8), None, Vec::new());
        assert!(dc2 < dc4);
        assert!(dc4 < dc8);
    }

    #[test]
    fn diagnostic_strings_never_affect_any_identity_projection() {
        let a = wrap_frontier(
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(Box::new(
                make_wy_plan(Some(sample_mma_atom(MatrixElem::F16, 16, 8, 16)), Some(DType::F16)),
            ))),
            dummy_spec("candidate_alpha"),
            "label_alpha",
        );
        let b = wrap_frontier(
            TypedOpExecutionPayload::ScanWy(ScanWyPayload::MatrixChunkedWy(Box::new(
                make_wy_plan(Some(sample_mma_atom(MatrixElem::F16, 16, 8, 16)), Some(DType::F16)),
            ))),
            dummy_spec("totally_different_candidate_id"),
            "completely_different_label",
        );

        assert_eq!(
            BoundaryContract::from_frontier(&a, None),
            BoundaryContract::from_frontier(&b, None)
        );
        assert_eq!(CodeFamilyKey::from_frontier(&a), CodeFamilyKey::from_frontier(&b));
        assert_eq!(
            BoundExecutionKey::from_frontier(&a, ParamBinding::Unit, None, &[]),
            BoundExecutionKey::from_frontier(&b, ParamBinding::Unit, None, &[])
        );
        assert_eq!(
            CanonicalKey::from_frontier(&a, ParamBinding::Unit, None, Vec::new()),
            CanonicalKey::from_frontier(&b, ParamBinding::Unit, None, Vec::new())
        );
    }

    #[test]
    fn boundary_contract_merge_is_canonical_and_order_independent() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let make_bc = |in_ports: &[&str], out_ports: &[&str], clob: &[&str], div: u64| {
            BoundaryContract {
                inputs: in_ports
                    .iter()
                    .map(|&p| BoundaryTensorLayout::global_row_major(p, None, 16))
                    .collect(),
                escaping_outputs: out_ports
                    .iter()
                    .map(|&p| BoundaryTensorLayout::global_row_major(p, None, 16))
                    .collect(),
                alias_lifetime: AliasLifetimeContract {
                    clobbered_inputs: clob.iter().map(|s| (*s).to_string()).collect(),
                    in_place_aliases: vec![("out".to_string(), in_ports[0].to_string())],
                    escaping_live_ranges: out_ports.iter().map(|s| (*s).to_string()).collect(),
                },
                domain: DomainGuard {
                    min_extent: 4,
                    max_extent: Some(1024),
                    divisibility: div,
                },
                effects: EffectBarrierContract {
                    max_fence_scope: Some(DerivedFenceScope::Threadgroup),
                    preserves_exact_order: true,
                    has_external_sync: false,
                },
                exchange: None,
            }
        };

        let a = make_bc(&["rhs", "lhs"], &["out_b", "out_a"], &["rhs"], 4);
        let b = make_bc(&["aux", "lhs"], &["out_c", "out_a"], &["aux"], 6);
        let c = make_bc(&["bias"], &["out_d"], &["bias"], 8);

        let ab_c = a.merge(&b).merge(&c);
        let ca_b = c.merge(&a).merge(&b);
        let bc_a = b.merge(&c).merge(&a);

        assert_eq!(ab_c, ca_b);
        assert_eq!(ab_c, bc_a);
        assert_eq!(ab_c.domain.divisibility, 24);

        let hash_of = |bc: &BoundaryContract| {
            let mut h = DefaultHasher::new();
            bc.hash(&mut h);
            h.finish()
        };
        assert_eq!(hash_of(&ab_c), hash_of(&ca_b));
        assert_eq!(hash_of(&ab_c), hash_of(&bc_a));
    }
}
