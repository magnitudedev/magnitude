//! Vertical provider for `ScheduledOpKind::Reduce`:
//! - Online Attention FlashAttention-2 Prefill (`propose_fa2_prefill_frontier`)
//! - Decode Split-KV Partial + Merge (`propose_decode_attention_frontier`)
//! - `#0` `prepared_k` CTA-local `[W] f32` `normed` (`propose_prepared_k_norm_frontier`)
//! - Progressive Readout (`propose_progressive_readout_frontier`)
//!
//! Consumes ONLY the frozen Stage 1 interfaces:
//! - [`solve_launch_local_layout`] (`crate::scratch`) for all CTA-local SMEM/register/fence solving
//!   (zero private SMEM allocators, zero hardcoded `16 KiB` vetoes).
//! - [`synthesize_plane_access_recipes`] & [`derive_bind_requirements_for_selected_plans`]
//!   (`seismic_operand::recipe`) for unified dense + `AffineK8`/`AffineV4` KV and progressive
//!   readout plane proofs, staging modes, and bind requirements.

use seismic_lang::precision::{DeclaredProvenance, ObservableTarget, PrecisionContract};
use seismic_lang::program::ExactFloorSet;
use seismic_lang::registry::RepresentationKind;
use seismic_lang::types::DType;
use crate::TensorBindRequirement;
use seismic_loop_ir::{SymExpr, TensorId};
use seismic_operand::recipe::{
    derive_bind_requirements_for_selected_plans, synthesize_plane_access_recipes,
    MatrixAtomScope, MatrixLayoutTransparency, OperandFamilySpec, PlaneSynthesisContext,
    ReadoutPlaneKind, ReadoutPlaneSpec, SelectedPlanePlan,
};
use seismic_operand::views::{NarrowingRangeProof, NarrowingTarget};
use seismic_operand::{
    BindRequirement, DeviceSpec, LaunchResourceRequest, OperandFormat,
    StagingMode, TargetCapabilities,
};

use crate::planner::{
    CandidateEligibility, DagMaterializationEdge, EventDemand, PhysicalCandidateSpec,
};
use crate::scratch::{
    solve_launch_local_layout, DerivedFence, DerivedFenceScope, LaunchLocalSmemLayout,
    LocalTempRequest, ParticipantKind, RegisterSplitScratch, ValueReplicationScope,
};
use crate::planning::providers::{
    build_parametric_split_family, mark_frontier_symbolic, score_alternative_locally,
    singleton_family_from_frontier, ContinuationSignature, EffectBarrierContract,
    ExecutableAlternative, ExecutionPhaseSpec, FamilyFrontier, FeasibleFrontier,
    FrontierAlternative, FrontierCut, LaunchScratch, ProviderPlanContext, ReduceAttentionPayload,
    TypedOpExecutionPayload,
};
use crate::planning::reduce::{ReduceScheduleKind, ScheduledReduce};
use crate::planning::region_compose::ProofObligation;

/// Diagnostic label attached to alternatives emitted by this module.
pub const REDUCE_ATTENTION_PROVIDER_NAME: &str = "reduce_attention";

/// High-level classification of a [`ScheduledReduce`] routed to this provider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceProviderRoute {
    Fa2Prefill,
    DecodeSplitKv,
    SerialExact,
    SubgroupCtaTree,
    ScatterReduce,
}

/// Classify a [`ScheduledReduce`] node into its vertical realization route.
pub fn classify_scheduled_reduce(op: &ScheduledReduce) -> ReduceProviderRoute {
    match &op.kind {
        ReduceScheduleKind::FlashAttentionTiled { .. } => ReduceProviderRoute::Fa2Prefill,
        ReduceScheduleKind::SplitKvReduce { .. } => ReduceProviderRoute::DecodeSplitKv,
        ReduceScheduleKind::SerialReduce { .. } => ReduceProviderRoute::SerialExact,
        ReduceScheduleKind::SubgroupAndCtaTree { .. } => ReduceProviderRoute::SubgroupCtaTree,
        ReduceScheduleKind::ScatterReduceLowered { .. } => ReduceProviderRoute::ScatterReduce,
    }
}

fn push_unique_obligation(out: &mut Vec<ProofObligation>, ob: ProofObligation) {
    if !out.contains(&ob) {
        out.push(ob);
    }
}

fn push_unique_bind_req(
    out: &mut Vec<TensorBindRequirement>,
    tensor: TensorId,
    requirement: BindRequirement,
) {
    let req = TensorBindRequirement { tensor, requirement };
    if !out.contains(&req) {
        out.push(req);
    }
}

fn make_temp(
    id: impl Into<String>,
    owner_origin: &str,
    scope: ValueReplicationScope,
    elem_bytes: u32,
    extents: Vec<SymExpr>,
    align_bytes: u32,
    live_interval: (u32, u32),
    participant: ParticipantKind,
    phase_deps: Vec<u32>,
) -> LocalTempRequest {
    LocalTempRequest {
        id: id.into(),
        owner_origin: owner_origin.to_string(),
        scope,
        elem_bytes,
        extents,
        align_bytes,
        live_interval,
        participant,
        phase_deps,
    }
}

// ============================================================================
// 1. Online Attention FA2 Prefill
// ============================================================================

use super::ExtentProbe;
#[cfg(test)]
use super::Extent;

/// Visible keys per query, independent of backing capacity. A causal suffix
/// ends at `last_row` keys and loses one key per earlier row, saturating at
/// zero. Dynamic ranges and span lists need their own per-row information.
/// A scalar forecast for them does not establish a triangular domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillHistory {
    Uniform(u32),
    Causal { last_row: ExtentProbe },
    /// One common cached lookup followed by a separately tiled fresh
    /// prefix. Both phases run even when one contains no elements.
    Segmented { cached: u32, fresh_last: u32 },
    Variable { tokens: ExtentProbe, span_lookup: bool },
}

fn tile_gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

#[derive(Clone, Copy)]
enum TileOutput {
    Panel,
    MatrixRegisters { o_in_smem: bool },
    Simt,
}

impl PrefillHistory {
    fn max_tokens(self) -> u32 {
        match self {
            Self::Uniform(tokens) => tokens,
            Self::Segmented { cached, fresh_last } =>
                cached.checked_add(fresh_last).expect("validated segmented length"),
            Self::Causal { last_row } | Self::Variable { tokens: last_row, .. } =>
                last_row.point_u32().expect("validated prefill history extent"),
        }
    }

    /// Sum the number of KV tiles visited by each query tile. With both
    /// widths one this counts logical (query, key) pairs. For nested prefixes
    /// the last row determines the union. Variable domains can only be priced
    /// conditionally at their supplied estimate.
    fn tile_visits(self, rows: u32, q_tile: u32, kv_tile: u32) -> u64 {
        if let Self::Segmented { cached, fresh_last } = self {
            let common = u64::from(rows.div_ceil(q_tile)) * u64::from(cached.div_ceil(kv_tile));
            return common + Self::causal_visits(fresh_last, rows, q_tile, kv_tile);
        }
        if matches!(self, Self::Causal { .. }) {
            return Self::causal_visits(self.max_tokens(), rows, q_tile, kv_tile);
        }
        u64::from(self.max_tokens().div_ceil(kv_tile)) * u64::from(rows.div_ceil(q_tile))
    }

    fn causal_visits(last: u32, rows: u32, q_tile: u32, kv_tile: u32) -> u64 {
        if rows == 0 { return 0; }
        let keys = u64::from(last);
        let blocks = u64::from(rows.div_ceil(q_tile));
        let q = u64::from(q_tile);
        let kv = u64::from(kv_tile);
        // The last tile can be short. Earlier tiles end at keys - tail,
        // keys - tail - q, ... until that count reaches zero. Each residue
        // modulo kv forms an arithmetic series after rounding to KV tiles.
        // At most 16 residues for the supported tile pairs, independent of
        // sequence length. All products are bounded by rows * keys in u64.
        let tail = u64::from((rows - 1) % q_tile + 1);
        let previous = keys.saturating_sub(tail);
        let count = (blocks - 1).min(previous.div_ceil(q));
        let gcd = u64::from(tile_gcd(q_tile, kv_tile));
        let period = kv / gcd;
        let step = q / gcd;
        let mut visits = keys.div_ceil(kv);
        for i in 0..count.min(period) {
            let first = (previous - i * q).div_ceil(kv);
            let n = (count - i).div_ceil(period);
            visits += n * first - step * (n * (n - 1) / 2);
        }
        visits
    }

    /// Distinguish initial traffic from repeated requests. The planner owns
    /// the residency model, so a small working set is never itself an L2 hit.
    fn kv_traffic(self, rows: u32, tile: u32, passes: u64, bytes_per_key: u64)
        -> Result<(u64, u64, u64), String>
    {
        DecodeVisits {
            rows: rows.div_ceil(tile),
            longest: u64::from(self.max_tokens()),
            issued: self.tile_visits(rows, tile, 1),
            nested: !matches!(self, Self::Variable { .. }),
            all_rows_nonempty: false,
            cached_lookup_entries: 0,
        }.traffic(passes, bytes_per_key).ok_or_else(|| "prefill KV byte count overflow".into())
    }

    /// Page/index lookup table traffic (`4 B` per cached lookup entry when
    /// segmented/paged, `0` when contiguous `Uniform`/`Causal`).
    fn lookup_table_traffic(self, q_blocks: u64, g_blocks: u64, kv_heads: u64) -> (u64, u64) {
        match self {
            Self::Segmented { cached, .. } if cached > 0 => {
                let table_bytes = u64::from(cached).saturating_mul(4);
                let readers = q_blocks.saturating_mul(g_blocks).saturating_mul(kv_heads);
                let repeated = table_bytes.saturating_mul(readers.saturating_sub(1));
                (table_bytes, repeated)
            }
            Self::Variable { tokens, span_lookup: true } if tokens.priced().is_some() => {
                let table_bytes = u64::from(self.max_tokens()).saturating_mul(4);
                let readers = q_blocks.saturating_mul(g_blocks).saturating_mul(kv_heads);
                // Conservative non-nested bound: never assume cross-row page-table cache reuse.
                (table_bytes.saturating_mul(readers), 0)
            }
            _ => (0, 0),
        }
    }

    /// Longest CTA path. A wave need not contain a longest-path CTA,
    /// so heterogeneous grids carry a conditional count.
    fn tiled_barriers(self, rows: u32, q: u32, kv: u32, groups: u64, w_tiles: u32,
        output: TileOutput, priced: bool) -> EventDemand {
        let steps = self.tile_visits(1, 1, kv);
        let (lookups, setup, merge, variable_bound) = match self {
            Self::Segmented { cached, fresh_last } => (
                u64::from(cached.div_ceil(kv)),
                2, // Advance cached cursor, then publish fresh bounds.
                cached != 0 && fresh_last != 0,
                false,
            ),
            Self::Variable { tokens, span_lookup } => {
                if tokens.priced().is_none() {
                    return EventDemand::Unresolved;
                }
                // Bounded variable / multi-sequence prefill: each row visits at most
                // `steps` KV tiles. With `span_lookup`, account for one lookup fence
                // per tile step, the two phase setup fences, and a possible two-phase
                // merge when `steps > 0`. Heterogeneous rows vary across CTAs, so
                // barriers are strictly `Conditional`, never `Exact`.
                (
                    steps,
                    if span_lookup { 2 } else { 0 },
                    span_lookup && steps > 0,
                    true,
                )
            }
            _ => (steps, 0, false, false),
        };
        // Each K/V step stages QK, publishes S, hands S to PV, then
        // stages V and retires the PV panel. A hoisted O flushes once
        // on its first nonempty phase. A second phase saves prior m and
        // synchronizes twice for each panel during the online merge.
        let w = u64::from(w_tiles);
        let per_step = 1 + w * if matches!(output, TileOutput::Panel) { 5 } else { 4 };
        let flush = match output {
            _ if steps == 0 => 0,
            TileOutput::Panel => 0,
            TileOutput::MatrixRegisters { o_in_smem } => {
                // With SMEM-resident `fa_acc`, all `w` panels store into disjoint
                // SMEM slots followed by 1 barrier; with register-resident `O`
                // (`!o_in_smem`, `fa_acc_bytes == 0`), each panel stages through
                // `pv_smem` directly to global `acc_tid` (`2 * w` barriers).
                let first_flush = if o_in_smem { 1 } else { 2 * w };
                first_flush + u64::from(merge) * (1 + 2 * w)
            }
            // SIMT reloads the previous accumulator directly into the
            // same lane registers, without a shared-memory merge.
            TileOutput::Simt => 0,
        };
        let homogeneous = !variable_bound
            && self.tile_visits(rows, q, kv) == steps * u64::from(rows.div_ceil(q));
        let events = if priced && homogeneous {
            EventDemand::Exact
        } else {
            EventDemand::Conditional
        };
        // Group initialization and retirement, plus the outer prologue
        // and epilogue fences which execute once per CTA.
        events(per_step).repeated(steps)
            .combine(events(lookups + setup + flush + 2))
            .repeated(groups).combine(events(2))
    }
}

/// Problem specification for FlashAttention-2 prefill scheduling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fa2PrefillProblem {
    pub origin: String,
    pub k_tensor: TensorId,
    pub v_tensor: TensorId,
    pub batch_m: ExtentProbe,
    pub history: PrefillHistory,
    pub num_kv_heads: ExtentProbe,
    pub group_heads: ExtentProbe,
    pub head_dim_k: ExtentProbe,
    pub head_dim_v: ExtentProbe,
    pub operand_bytes: u32,
}

// All dimension probes are checked at provider entry. Only singleton
// domains constrain physical launch dimensions before runtime binding.
fn proven_axis(probe: ExtentProbe) -> Option<u32> {
    probe.extent().exact().map(|_| probe.point_u32().expect("validated attention dimension"))
}

impl Fa2PrefillProblem {
    fn bind_requirements(
        &self,
        uses_coopmat: bool,
        subgroup_size: u32,
        slab_align_bytes: u32,
    ) -> Vec<TensorBindRequirement> {
        let mut reqs = Vec::new();
        for tensor in [self.k_tensor, self.v_tensor] {
            if uses_coopmat {
                push_unique_bind_req(
                    &mut reqs, tensor, BindRequirement::VulkanCoopMatScope { subgroup_size },
                );
            }
            if slab_align_bytes >= 4096 {
                push_unique_bind_req(
                    &mut reqs, tensor, BindRequirement::AlignedPageBytes(slab_align_bytes),
                );
            }
        }
        reqs
    }


    /// Each CTA owns one query tile and one KV head. Group and value tiles
    /// execute inside that CTA. Unknown axes are checked at binding (`None`).
    fn proven_grid(&self, q_tile: u32) -> [Option<u32>; 3] {
        [
            proven_axis(self.batch_m).map(|m| m.div_ceil(q_tile)),
            proven_axis(self.num_kv_heads),
            Some(1),
        ]
    }
}

/// Concrete physical tile configuration for one FA2 prefill candidate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Fa2TileConfig {
    pub product: crate::FlashAttentionProduct,
    pub layout: crate::FlashAttentionMmaTileLayout,
}

impl Fa2TileConfig {
    pub fn subgroup_width(&self) -> u32 {
        self.layout.block_threads / self.layout.num_subgroups
    }
    pub fn uses_coopmat(&self) -> bool {
        matches!(&self.product, crate::FlashAttentionProduct::Matrix(atom)
            if atom.layout == MatrixLayoutTransparency::OpaqueCooperative
                && atom.required_subgroup_size == Some(self.subgroup_width()))
    }
}

/// Canonical FA2 MMA CTA-local SMEM slot identifiers shared between schedule
/// solving (`reduce_attention`) and codegen arena consumption (`flash_attention_mma`).
pub const FA_SMEM_Q: &str = "fa_q";
pub const FA_SMEM_KV: &str = "fa_kv";
pub const FA_SMEM_ACC: &str = "fa_acc";
pub const FA_SMEM_SPV_S: &str = "fa_spv_s";
pub const FA_SMEM_SPV_PV: &str = "fa_spv_pv";
pub const FA_SMEM_P: &str = "fa_p";
pub const FA_SMEM_M: &str = "fa_m";
pub const FA_SMEM_L: &str = "fa_l";
pub const FA_SMEM_SO: &str = "fa_so";
pub const FA_SMEM_ELEM: &str = "fa_elem";
pub const FA_SMEM_TAG: &str = "fa_tag";
pub const FA_SMEM_VIS_S: &str = "fa_vis_s";
pub const FA_SMEM_VIS_E: &str = "fa_vis_e";
pub const FA_SMEM_ROW_ORD: &str = "fa_row_ord";
pub const FA_SMEM_RED: &str = "fa_red";

/// Verify that a solved [`LaunchLocalSmemLayout`] carries the complete set of
/// required FA2 MMA slots (`fa_acc` required iff `has_resident_acc`).
pub fn has_required_fa2_mma_slots(
    layout: &LaunchLocalSmemLayout,
    has_resident_acc: bool,
) -> bool {
    let has = |id: &str| layout.allocations.iter().any(|a| a.id == id);
    let required = [
        FA_SMEM_Q,
        FA_SMEM_KV,
        FA_SMEM_SPV_S,
        FA_SMEM_SPV_PV,
        FA_SMEM_P,
        FA_SMEM_M,
        FA_SMEM_L,
        FA_SMEM_SO,
        FA_SMEM_ELEM,
        FA_SMEM_TAG,
        FA_SMEM_VIS_S,
        FA_SMEM_VIS_E,
        FA_SMEM_ROW_ORD,
        FA_SMEM_RED,
    ];
    required.into_iter().all(has) && (!has_resident_acc || has(FA_SMEM_ACC))
}

const FA_MMA_SMEM_ALIGNMENT: u32 = 16;

#[allow(clippy::too_many_arguments)]
fn build_fa2_mma_temp_requests_inner(
    origin: &str,
    q_tile: u32,
    q_tile_eff: u32,
    kv_tile: u32,
    q_elem_bytes: u32,
    q_smem_w: u32,
    fa_v_bytes: u32,
    fa_acc_bytes: Option<u32>,
    fa_p_bytes: u32,
    fa_red_bytes: u32,
    spv_pv_w: u32,
) -> Vec<LocalTempRequest> {
    let cta_temp = |id: &str,
                    elem_bytes: u32,
                    extents: Vec<SymExpr>,
                    live_interval: (u32, u32),
                    phase_deps: Vec<u32>| {
        make_temp(
            id,
            origin,
            ValueReplicationScope::Cta,
            elem_bytes,
            extents,
            FA_MMA_SMEM_ALIGNMENT,
            live_interval,
            ParticipantKind::CrossLaneCollective,
            phase_deps,
        )
    };

    let mut reqs = Vec::with_capacity(15);
    reqs.push(cta_temp(
        FA_SMEM_Q,
        q_elem_bytes,
        vec![
            SymExpr::Const(i64::from(q_tile_eff)),
            SymExpr::Const(i64::from(q_smem_w)),
        ],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_KV,
        1,
        vec![SymExpr::Const(i64::from(fa_v_bytes))],
        (0, 2),
        vec![],
    ));
    if let Some(acc_bytes) = fa_acc_bytes {
        reqs.push(cta_temp(
            FA_SMEM_ACC,
            1,
            vec![SymExpr::Const(i64::from(acc_bytes))],
            (0, 2),
            vec![],
        ));
    }
    reqs.push(cta_temp(
        FA_SMEM_P,
        1,
        vec![SymExpr::Const(i64::from(fa_p_bytes))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_M,
        4,
        vec![SymExpr::Const(i64::from(q_tile_eff))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_L,
        4,
        vec![SymExpr::Const(i64::from(q_tile_eff))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_SO,
        4,
        vec![SymExpr::Const(i64::from(q_tile_eff))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_ELEM,
        4,
        vec![SymExpr::Const(i64::from(kv_tile))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_TAG,
        4,
        vec![SymExpr::Const(i64::from(kv_tile))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_VIS_S,
        4,
        vec![SymExpr::Const(i64::from(q_tile))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_VIS_E,
        4,
        vec![SymExpr::Const(i64::from(q_tile))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_ROW_ORD,
        4,
        vec![SymExpr::Const(i64::from(q_tile))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_RED,
        1,
        vec![SymExpr::Const(i64::from(fa_red_bytes))],
        (0, 2),
        vec![],
    ));
    reqs.push(cta_temp(
        FA_SMEM_SPV_S,
        4,
        vec![
            SymExpr::Const(i64::from(q_tile_eff)),
            SymExpr::Const(i64::from(kv_tile)),
        ],
        (1, 1),
        vec![1],
    ));
    reqs.push(cta_temp(
        FA_SMEM_SPV_PV,
        4,
        vec![
            SymExpr::Const(i64::from(q_tile_eff)),
            SymExpr::Const(i64::from(spv_pv_w)),
        ],
        (2, 2),
        vec![],
    ));
    reqs
}

/// Single-owner builder for the complete FA2 MMA CTA-local [`LocalTempRequest`]
/// list for a validated [`crate::FlashAttentionMmaTileLayout`].
///
/// Models the 13 concurrently live tiles across phases `0..=2` (12 when
/// `resident_w == 0`) plus the two strictly sequential aliased score/PV tiles
/// (`fa_spv_s` in phase `1` and `fa_spv_pv` in phase `2`) so
/// [`solve_launch_local_layout`] computes exact 16-byte-aligned offsets,
/// automatically aliases `fa_spv_pv` onto `fa_spv_s` (charging
/// `max(fa_spv_s, fa_spv_pv)` == `lay.fa_pv_bytes`), and derives the
/// `Threadgroup` handoff and slot-reuse fences `(1 -> 2)`.
pub fn fa2_mma_local_temp_requests(
    lay: &crate::FlashAttentionMmaTileLayout,
) -> Vec<LocalTempRequest> {
    fa2_mma_local_temp_requests_with_origin("flash_attention_mma", lay)
}

/// Same as [`fa2_mma_local_temp_requests`], tagging each [`LocalTempRequest`]
/// with `origin` so provider-solved layouts carry the op's source origin.
pub fn fa2_mma_local_temp_requests_with_origin(
    origin: &str,
    lay: &crate::FlashAttentionMmaTileLayout,
) -> Vec<LocalTempRequest> {
    build_fa2_mma_temp_requests_inner(
        origin,
        lay.q_tile,
        lay.q_tile_eff,
        lay.kv_tile,
        2,
        lay.q_smem_w,
        lay.fa_v_bytes,
        (lay.fa_acc_bytes > 0).then_some(lay.fa_acc_bytes),
        lay.fa_p_bytes,
        lay.fa_red_bytes,
        lay.w_tile,
    )
}

/// Single-owner eligibility predicate for keeping the FA2 output accumulator `O`
/// live in MMA accumulator registers across `for kv_blk`:
/// - PTX `m16n8` (`Subgroup`, `ExplicitLaneMap`: `row0 = lane >> 2`, `row1 = row0 + 8`),
/// - Metal 4.0 Apple10 NAX (`Threadgroup { simdgroups }`, `OpaqueCooperative`:
///   in-place elementwise rescale via `mma_map_elements_f32`).
///
/// Returns `Some(num_w_tiles)` (`W / w_tile`) when `proven_w` fits SMEM residency
/// (`<= resident_w`), divides cleanly by `w_tile`, and the total live `O` register
/// footprint across all `w_blk` tiles is `<= 64` F32 regs/lane (`<= 16` PTX `m16n8`
/// tiles or `<= 8` Apple10 NAX `32x32` Threadgroup(4) tiles, covering `W <= 256`).
pub fn fa2_o_hoist_eligible(
    proven_w: Option<u32>,
    resident_w: u32,
    w_tile: u32,
    q_tile_eff: u32,
    block_threads: u32,
    sg_width: u32,
    mma_spec: &seismic_operand::MatrixAtomSpec,
    pv_sg_m: u32,
    pv_sg_n: u32,
) -> Option<u32> {
    let w = proven_w?;
    if resident_w == 0 || w == 0 || w > resident_w || w_tile == 0 || w % w_tile != 0 {
        return None;
    }
    if mma_spec.acc != seismic_operand::MatrixElem::F32 || sg_width != 32 {
        return None;
    }
    let threads_per_atom = match (mma_spec.scope, mma_spec.layout) {
        (
            seismic_operand::MatrixAtomScope::Subgroup,
            seismic_operand::MatrixLayoutTransparency::ExplicitLaneMap,
        ) if mma_spec.m == 16 && mma_spec.n == 8 => sg_width,
        (
            seismic_operand::MatrixAtomScope::Threadgroup { simdgroups },
            seismic_operand::MatrixLayoutTransparency::OpaqueCooperative,
        ) => {
            let needed = u32::from(simdgroups.get()).saturating_mul(sg_width);
            if block_threads != needed || needed == 0 {
                return None;
            }
            needed
        }
        _ => return None,
    };
    if block_threads < q_tile_eff {
        return None;
    }
    let num_w_tiles = w / w_tile;
    let atom_c_regs_per_lane = mma_spec
        .m
        .saturating_mul(mma_spec.n)
        .div_ceil(threads_per_atom);
    if num_w_tiles
        .saturating_mul(pv_sg_m)
        .saturating_mul(pv_sg_n)
        .saturating_mul(atom_c_regs_per_lane)
        > 64
    {
        return None;
    }
    Some(num_w_tiles)
}

fn check_reduce_launch_limits(
    device_spec: &DeviceSpec,
    local_size: [u32; 3],
    total_smem_bytes_per_cta: u32,
    proven_grid_dim: [Option<u32>; 3],
) -> Result<(), String> {
    let limits = device_spec.limits();
    let uses_dynamic_smem =
        limits.max_smem_bytes_per_cta > limits.max_static_smem_bytes_per_cta;
    let (static_smem_bytes_per_cta, dynamic_smem_bytes_per_cta) = if uses_dynamic_smem {
        (0, total_smem_bytes_per_cta)
    } else {
        (total_smem_bytes_per_cta, 0)
    };
    // Statically unproven grid axes pass neutral `1` so symbolic dimensions are
    // checked at runtime binding rather than against guessed ranking probes.
    let grid_dim = [
        proven_grid_dim[0].unwrap_or(1),
        proven_grid_dim[1].unwrap_or(1),
        proven_grid_dim[2].unwrap_or(1),
    ];
    let req = LaunchResourceRequest {
        local_size,
        static_smem_bytes_per_cta,
        dynamic_smem_bytes_per_cta,
        grid_dim,
        // Argument layout and physical register use are checked after
        // lowering and loading. Neither is available at provider selection.
        ..Default::default()
    };
    device_spec
        .check_launch_limits(&req)
        .map_err(|v| format!("DeviceSpec::check_launch_limits violation: {v}"))
}

// The MMA emitter loads F16/BF16 tiles from CTA scratch. Q and K panels
// advance by k columns, P by k, and V by n. Every row and panel start
// inherits the common alignment of its base, pitch and column step.
fn fa2_staged_loader_fits(
    loader: &seismic_operand::recipe::MatrixOperandLoaderConstraint,
    row_elems: u32,
    column_step: u32,
) -> bool {
    let pitch = 2 * row_elems;
    let alignment = tile_gcd(FA_MMA_SMEM_ALIGNMENT, tile_gcd(pitch, 2 * column_step));
    alignment.is_multiple_of(loader.min_align_bytes.max(1))
        && pitch.is_multiple_of(loader.pitch_multiple_bytes.max(1))
}

/// Shared 16/32-bit workgroup arena storage required by both SIMT and Matrix FA2
/// on Vulkan SPIR-V. SIMT unpacks/encodes FP16 halves through `u16`/`u32` and
/// `GLSL.std.450 UnpackHalf2x16`, so it requires `Int16` and explicit 16-bit
/// workgroup layout, never `Float16` arithmetic (`shaderFloat16`).
pub(crate) fn supports_fa2_simt_storage(spec: &DeviceSpec) -> bool {
    let storage = spec.capabilities().storage;
    !matches!(spec.dialect_floor(), seismic_operand::DialectVersionFloor::VulkanSpirv { .. })
        || (storage.workgroup_explicit_layout_16bit && storage.supports_int16_arithmetic())
}

/// Matrix FA2 storage on Vulkan SPIR-V additionally requires `Float16` arithmetic
/// for FP16 cooperative-matrix operands (`SPV_KHR_cooperative_matrix`).
/// Single-owner check for whether one matrix atom handle is legal for FA2
/// prefill MMA on `spec` (optionally filtered to a specific `sg_width`).
fn is_fa2_mma_atom_legal_for_device(
    handle: &seismic_operand::MatrixAtomHandle<'_>,
    spec: &DeviceSpec,
    sg_width: u32,
) -> bool {
    let max_threads_per_cta = spec.limits().max_threads_per_cta.max(1);
    let scope_legal = match handle.scope() {
        MatrixAtomScope::Subgroup => {
            handle.is_subgroup_legal()
                && handle.required_subgroup_size().is_none_or(|req| req == sg_width)
        }
        MatrixAtomScope::Threadgroup { simdgroups } => {
            let sgs = u32::from(simdgroups.get());
            handle.is_subgroup_legal()
                && seismic_operand::recipe::matrix_atom_scope_legal_for_dialect(
                    handle.spec(),
                    spec.dialect_floor(),
                )
                && handle.required_subgroup_size().is_none_or(|req| req == sg_width)
                && sgs.is_power_of_two()
                && sgs.saturating_mul(sg_width) <= max_threads_per_cta
        }
        MatrixAtomScope::Thread
        | MatrixAtomScope::Warpgroup { .. }
        | MatrixAtomScope::CtaGroup { .. } => false,
    };
    if !scope_legal {
        return false;
    }
    let atom = handle.spec();
    matches!(atom.acc, seismic_operand::MatrixElem::F32)
        && matches!(
            atom.a,
            seismic_operand::MatrixElem::F16 | seismic_operand::MatrixElem::BF16
        )
        && atom.a == atom.b
        && matches!(atom.scale_support, seismic_operand::MatrixScaleSupport::None)
}

/// Single-owner FA2 prefill MMA eligibility predicate shared by partition
/// dispatch and the FA2 prefill provider (supports both `Subgroup` and
/// `Threadgroup` cooperative matrix atoms).
pub(crate) fn supports_fa2_mma_atoms(spec: &DeviceSpec) -> bool {
    supports_fa2_storage(spec)
        && spec.capabilities().subgroup.full_widths().any(|sg_width| {
            spec.matrix_atom_handles()
                .iter()
                .any(|handle| is_fa2_mma_atom_legal_for_device(&handle, spec, sg_width))
        })
}

pub(crate) fn supports_fa2_storage(spec: &DeviceSpec) -> bool {
    supports_fa2_simt_storage(spec)
        && (!matches!(spec.dialect_floor(), seismic_operand::DialectVersionFloor::VulkanSpirv { .. })
            || spec.capabilities().storage.supports_float16_arithmetic())
}

/// The SIMT product uses paired u16/u32 aliases in a single explicitly
/// laid out workgroup arena, with F16 data and F32 accumulation.
pub(crate) fn simt_layouts(
    spec: &DeviceSpec, sg: u32, w: u32, packed_g: u32, dynamic_g: bool,
) -> impl Iterator<Item = crate::FlashAttentionMmaTileLayout> {
    let smem = crate::physics::device_avail_smem_per_cta(spec);
    let supported = matches!(spec.dialect_floor(), seismic_operand::DialectVersionFloor::VulkanSpirv { .. })
        && supports_fa2_simt_storage(spec) && matches!(sg, 32 | 64)
        && spec.capabilities().subgroup.supports_fixed_width(sg)
        && spec.capabilities().subgroup_ops.supports_reduction()
        && w > 0 && packed_g.is_power_of_two() && packed_g <= 16;
    let max_threads = spec.limits().max_threads_per_cta.min(spec.limits().max_local_size[0]);
    // Four lane rows share each key and output column. Expanding the
    // workgroup reduces live O even when W spans many shared panels.
    std::iter::successors(supported.then_some(sg), |t| t.checked_mul(2))
        .take_while(move |&threads| threads <= max_threads && threads / 4 <= w)
        .flat_map(move |threads| {
            let step = threads / 4;
            // Power-of-two key panels support the softmax shuffle tree.
            let lanes_per_row = (threads / 16).min(sg);
            let resident_keys = lanes_per_row * crate::FlashAttentionMmaTileLayout::REGISTER_SCORE_CELLS;
            std::iter::successors(Some(step), |kv| kv.checked_mul(2))
                .take_while(move |&kv| kv <= resident_keys)
                .flat_map(move |kv| {
                    let max_w = w.min(smem / kv / 2);
                    (1..=max_w / step).filter_map(move |panels| {
                        let panel = panels * step;
                        if !w.is_multiple_of(panel) { return None; }
                        crate::FlashAttentionMmaTileLayout::for_product(
                            None, sg, threads, 16 / packed_g, kv,
                            packed_g, dynamic_g, panel, 0, smem,
                        ).ok()
                    })
                })
        })
}

/// Register-hoisted scalar QK/PV. The complete padded packets execute even
/// for masked lanes. Only the global Q, K and V reads follow the active rows.
fn simt_spec(
    problem: &Fa2PrefillProblem,
    cfg: &Fa2TileConfig,
    id: String,
    priced: bool,
) -> Result<PhysicalCandidateSpec, String> {
    use crate::planner::{ComputeDemand, InstructionDemand, MissingServiceRates, WorkgroupTraffic};
    let lay = &cfg.layout;
    let m = problem.batch_m.point_u32()?;
    let h = problem.num_kv_heads.point_u32()?;
    let g = problem.group_heads.point_u32()?;
    let w = problem.head_dim_v.point_u32()?;
    let q = lay.q_tile;
    let kv = lay.kv_tile;
    let groups = u64::from(g.div_ceil(lay.packed_g));
    let q_blocks = m.div_ceil(q);
    let panels = w / lay.w_tile;
    let visits = problem.history.tile_visits(m, q, kv);
    let steps = problem.history.tile_visits(1, 1, kv);
    let tail = (m - 1) % q + 1;
    let active_visits = (visits - steps) * u64::from(q) + steps * u64::from(tail);

    // Each nonempty phase flushes the accumulator. A second phase also
    // reloads it once. A causal prefix can have empty leading query tiles.
    let (common, last) = match problem.history {
        PrefillHistory::Segmented { cached, fresh_last } => (cached != 0, fresh_last),
        PrefillHistory::Causal { .. } => (false, problem.history.max_tokens()),
        history => (history.max_tokens() != 0, 0),
    };
    let empty_blocks = m.saturating_sub(last) / q;
    let suffix = if last == 0 { 0 } else { q_blocks - empty_blocks };
    let active_blocks = if common { q_blocks } else { suffix };
    let active_rows = if active_blocks == 0 { 0 } else { m - (q_blocks - active_blocks) * q };
    let merges = if common { suffix } else { 0 };
    let width = u128::from(w);
    let rows = u128::from(lay.q_tile_eff);
    let keys = u128::from(kv);
    let ctas = u128::from(groups) * u128::from(h);
    let bytes = |n: u128| u64::try_from(n).map_err(|_| "FA2 SIMT demand exceeds u64 bytes".to_owned());
    let packets = u128::from(bytes(u128::from(visits) * ctas)?);
    let rescales = u128::from(visits - u64::from(active_blocks)) * ctas;
    let total_flops = (packets * rows * keys * 4 * width + rescales * rows * width) as f64;
    let head_elements = u128::from(bytes(width * u128::from(h) * u128::from(g))?);
    let operand = u128::from(problem.operand_bytes);
    let (kv_initial, kv_repeat, possible_reuse_bytes) = problem.history.kv_traffic(
        m, q, groups, bytes(2 * width * u128::from(h) * operand)?,
    )?;
    let (lookup_initial, lookup_repeat) =
        problem.history.lookup_table_traffic(u64::from(q_blocks), groups, u64::from(h));
    // Q is a promoted F32 row staged anew for each packet. Preserve the
    // difference between an initial request and a possible cache replay.
    let q_first = u128::from(active_rows) * head_elements * 4;
    let q_repeat = u128::from(active_visits) * head_elements * 4 - q_first;
    // The accumulator is private to a full query tile. Its transfer
    // predicates the head group, but includes padding on the final tile.
    let acc = (u128::from(active_blocks) + 2 * u128::from(merges))
        * u128::from(q) * head_elements * 4;
    let output = u128::from(m) * head_elements * operand;
    let global_bytes = bytes(u128::from(kv_initial) + u128::from(lookup_initial) + q_first + acc + output)?;
    let repeated_read_bytes = bytes(u128::from(kv_repeat) + u128::from(lookup_repeat) + q_repeat)?;

    let threads = lay.block_threads;
    let cols_k = kv / (threads / 4);
    let cols_v = lay.w_tile / (threads / 4);
    let score_regs = 4 * cols_k;
    let live_o = 4 * cols_v * panels;
    // Both products unpack four input pairs at once. QK advances
    // one K pair at a time, PV holds two V rows of one or two columns.
    let regs_per_thread = live_o + 8 + (score_regs + 2).max(2 * cols_v.min(2));
    // Four Q/P rows per lane and the owned K/V columns. P is read
    // again for each W panel. Each output value stays in registers.
    let qk = width * (4 + u128::from(cols_k));
    let pv = keys * u128::from(panels) * (4 + u128::from(cols_v));
    let panel_reads = packets * u128::from(threads) * (qk + pv) * 2;
    let score_reads = u128::from(problem.history.tile_visits(m, 1, 1))
        * u128::from(h) * u128::from(g) * 4;
    let scale_reads = rescales * u128::from(threads) * 4 * 4;
    let writes = packets * ((rows + 2 * keys) * width * 2 + rows * keys * 6);
    let workgroup_traffic = Some(WorkgroupTraffic::Launch {
        read_bytes: bytes(panel_reads + score_reads + scale_reads)?,
        write_bytes: bytes(writes)?,
    });
    let dynamic_barriers_per_cta = problem.history.tiled_barriers(
        m, q, kv, groups, panels, TileOutput::Simt, priced,
    );
    // `workgroup_traffic` and `global_bytes` (including segmented/variable lookup
    // table reads) are fully computed from proven views. Bounded `Variable`
    // histories carry an explicit `GUARDED_WORK` envelope; only genuinely
    // unbounded span-lookup histories (`tokens.priced().is_none()`) fail closed
    // with `MOVEMENT_BODY | MOVEMENT_ACCESS | SYMBOLIC_DOMAIN`.
    let mut unresolved = MissingServiceRates::default();
    if let PrefillHistory::Variable { tokens, span_lookup } = problem.history {
        if tokens.priced().is_some() {
            unresolved |= MissingServiceRates::GUARDED_WORK;
        } else if span_lookup {
            unresolved |= MissingServiceRates::MOVEMENT_BODY;
            unresolved |= MissingServiceRates::MOVEMENT_ACCESS;
        }
    }
    if !priced { unresolved |= MissingServiceRates::SYMBOLIC_DOMAIN; }
    Ok(PhysicalCandidateSpec {
        id,
        block_threads: threads,
        subgroup_width: cfg.subgroup_width(),
        estimated_grid: [u64::from(q_blocks), u64::from(h), 1],
        smem_bytes: lay.total_smem_bytes,
        regs_per_thread,
        union_tax_extra_regs: 0,
        compute: ComputeDemand::vector_fp32(total_flops),
        link_us: 0.0,
        global_bytes,
        l2_bytes: 0,
        repeated_read_bytes,
        instruction_demand: InstructionDemand { possible_reuse_bytes, unresolved, ..Default::default() },
        workgroup_traffic,
        dynamic_barriers_per_cta,
        launch_count: 1,
    })
}

fn attention_width_guard(
    origin: &str, extent: ExtentProbe, expr: &SymExpr, ctx: &ProviderPlanContext<'_>,
) -> Result<Option<ProofObligation>, String> {
    // When the specialization comes from a caller rather than a
    // constant expression, bind the very width used to prove KV access.
    // W <= cap alone permits different pitches and subgroup residues.
    Ok(if let Some(width) = extent.extent().exact() {
        match ctx.val_equiv.eval_sym_u64(expr) {
            Some(actual) if actual != width => {
                return Err(format!("attention head width {width} conflicts with {actual}"));
            }
            Some(_) => None,
            None => Some(ProofObligation::DimEqual {
                origin: origin.to_string(),
                lhs: expr.clone(),
                rhs: SymExpr::Const(i64::try_from(width)
                    .map_err(|_| format!("attention head width {width} exceeds the shape domain"))?),
            }),
        }
    } else {
        None
    })
}

/// Propose legal FA2 prefill `(q_tile, kv_tile, packed_g, resident_w)` candidates
/// directly from a validated [`DeviceSpec`], consuming context-bound
/// [`seismic_operand::MatrixAtomHandle`]s (including explicit `loader_a` / `loader_b`
/// constraints), [`ResourceGraph::from_device_spec`], and explicit
/// [`crate::planning::reduce::prove_fa2_narrowing`] (`NarrowingRangeProof` +
/// full [`PrecisionContract`]).
pub fn propose_fa2_prefill_frontier_for_device_spec(
    problem: &Fa2PrefillProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    propose_fa2_prefill_admitted(problem, spec, ctx, true, None)
}

pub(crate) fn propose_fa2_prefill_admitted(
    problem: &Fa2PrefillProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
    allow_simt_f16: bool,
    width_expr: Option<&SymExpr>,
) -> Result<FeasibleFrontier, String> {
    propose_fa2_prefill_admitted_with_dtype(problem, spec, ctx, allow_simt_f16, width_expr, None)
}

pub(crate) fn propose_fa2_prefill_admitted_with_dtype(
    problem: &Fa2PrefillProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
    allow_simt_f16: bool,
    width_expr: Option<&SymExpr>,
    qkv_src_dtype: Option<DType>,
) -> Result<FeasibleFrontier, String> {
    let precision = if ctx.exact_precision {
        PrecisionContract::Exact
    } else {
        PrecisionContract::default_fidelity_margin()
    };
    let qkv_src_dtype = qkv_src_dtype.or_else(|| (problem.operand_bytes == 4).then_some(DType::F32));
    propose_fa2_prefill_with_narrowing_proof(
        problem,
        spec,
        ctx,
        &precision,
        &ExactFloorSet::default(),
        ctx.exact_precision,
        None,
        &DeclaredProvenance::default(),
        qkv_src_dtype,
        NarrowingRangeProof::default(),
        allow_simt_f16,
        width_expr,
    )
}

/// Propose legal FA2 prefill candidates gated explicitly by the full
/// [`PrecisionContract`], [`ExactFloorSet`], [`DeclaredProvenance`], and
/// [`NarrowingRangeProof`] for both MMA (`Q @ K^T`, `P`, `P @ V`) and SIMT F16
/// paths. Unproved `F32 -> F16/BF16` or `BF16 -> F16` narrowing fails closed.
#[allow(clippy::too_many_arguments)]
pub fn propose_fa2_prefill_with_narrowing_proof(
    problem: &Fa2PrefillProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
    precision: &PrecisionContract,
    exact_floors: &ExactFloorSet,
    site_exact_floor: bool,
    precision_target: Option<&ObservableTarget>,
    provenance: &DeclaredProvenance,
    qkv_src_dtype: Option<DType>,
    qkv_range_proof: NarrowingRangeProof,
    allow_simt_f16: bool,
    width_expr: Option<&SymExpr>,
) -> Result<FeasibleFrontier, String> {
    if !supports_fa2_simt_storage(spec) {
        return Err("FA2 requires mixed 16/32-bit workgroup layout and Int16".into());
    }
    let effective_site_exact = site_exact_floor || ctx.exact_precision;
    let effective_qkv_src = qkv_src_dtype.or_else(|| (problem.operand_bytes == 4).then_some(DType::F32));
    let simt_f16 = allow_simt_f16
        && crate::planning::reduce::prove_fa2_narrowing(
            NarrowingTarget::F16,
            effective_qkv_src,
            qkv_range_proof,
            precision,
            exact_floors,
            effective_site_exact,
            precision_target,
            provenance,
            true,
        )
        .is_ok();
    let width_guard = width_expr.map(|expr| {
        attention_width_guard(&problem.origin, problem.head_dim_v, expr, ctx)
    }).transpose()?.flatten();
    let limits = spec.limits();
    let sg_widths: Vec<_> = spec.capabilities().subgroup.full_widths().collect();
    let has_workgroup_mem = spec
        .hierarchy()
        .memory_levels
        .iter()
        .any(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup)
        || limits.max_smem_bytes_per_cta > 0;
    let avail_smem = if has_workgroup_mem {
        crate::physics::device_avail_smem_per_cta(spec)
    } else {
        0
    };
    let max_threads_per_cta = limits.max_threads_per_cta.max(1);
    let slab_align_bytes = limits.min_buffer_alignment_bytes;

    propose_fa2_prefill_frontier_inner(
        problem,
        ctx,
        spec,
        &sg_widths,
        simt_f16,
        width_guard,
        slab_align_bytes,
        avail_smem,
        max_threads_per_cta,
        |sg_width| {
            if !supports_fa2_storage(spec) {
                return Vec::new();
            }
            let preferred_elem = match effective_qkv_src {
                Some(DType::BF16) => seismic_operand::MatrixElem::BF16,
                _ => seismic_operand::MatrixElem::F16,
            };
            let mut mma_specs: Vec<(usize, seismic_operand::MatrixAtomSpec)> = Vec::new();
            for handle in spec.matrix_atom_handles() {
                if !is_fa2_mma_atom_legal_for_device(&handle, spec, sg_width) {
                    continue;
                }
                let atom = handle.spec();
                let target_narrow = match atom.a {
                    seismic_operand::MatrixElem::F16 => NarrowingTarget::F16,
                    seismic_operand::MatrixElem::BF16 => NarrowingTarget::Bf16,
                    _ => continue,
                };
                if crate::planning::reduce::prove_fa2_narrowing(
                    target_narrow,
                    effective_qkv_src,
                    qkv_range_proof,
                    precision,
                    exact_floors,
                    effective_site_exact,
                    precision_target,
                    provenance,
                    true,
                )
                .is_err()
                {
                    continue;
                }
                {
                    let key = (atom.m, atom.n, atom.k, atom.scope);
                    let is_preferred = atom.a == preferred_elem;
                    if let Some(existing) = mma_specs
                        .iter_mut()
                        .find(|(_, prev)| (prev.m, prev.n, prev.k, prev.scope) == key)
                    {
                        if is_preferred && existing.1.a != preferred_elem {
                            *existing = (handle.atom_index(), atom.clone());
                        }
                    } else {
                        mma_specs.push((handle.atom_index(), atom.clone()));
                    }
                }
            }
            mma_specs.sort_by_key(|(_, a)| {
                (
                    std::cmp::Reverse(a.m.saturating_mul(a.n).saturating_mul(a.k)),
                    std::cmp::Reverse(usize::from(a.a == preferred_elem)),
                    a.m,
                    a.n,
                    a.k,
                )
            });
            mma_specs
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn propose_fa2_prefill_frontier_inner(
    problem: &Fa2PrefillProblem,
    ctx: &ProviderPlanContext<'_>,
    device_spec: &DeviceSpec,
    sg_widths: &[u32],
    simt_f16: bool,
    width_guard: Option<ProofObligation>,
    slab_align_bytes: u32,
    max_smem_bytes_per_cta: u32,
    max_threads_per_cta: u32,
    matrix_support_for_sg: impl Fn(u32) -> Vec<(usize, seismic_operand::MatrixAtomSpec)>,
) -> Result<FeasibleFrontier, String> {
    let group_heads = problem.group_heads.point_u32()?;
    let head_dim_k = problem.head_dim_k.point_u32()?;
    let head_dim_v = problem.head_dim_v.point_u32()?;
    let w_is_symbolic = problem.head_dim_v.extent().exact().is_none();
    let history_priced = match problem.history {
        PrefillHistory::Uniform(_) => true,
        PrefillHistory::Segmented { cached, fresh_last } => {
            cached.checked_add(fresh_last).ok_or("segmented history length overflow")?;
            if fresh_last != 0 && problem.batch_m.point_u32()?.saturating_sub(1) > fresh_last {
                return Err("fresh prefix does not cover the query rows".into());
            }
            true
        }
        PrefillHistory::Causal { last_row } => {
            last_row.point_u32()?;
            last_row.priced().is_some()
        }
        PrefillHistory::Variable { tokens, .. } => {
            tokens.point_u32()?;
            tokens.priced().is_some()
        }
    };
    let priced = history_priced && [problem.batch_m, problem.group_heads, problem.num_kv_heads,
        problem.head_dim_k, problem.head_dim_v].iter().all(|dim| dim.priced().is_some());
    let rank_batch_m = problem.batch_m.point_u32()?;
    let rank_kv_heads = problem.num_kv_heads.point_u32()?;
    if rank_batch_m == 0
        || rank_kv_heads == 0
        || group_heads == 0
        || head_dim_k == 0
        || head_dim_v == 0
        || problem.operand_bytes == 0
    {
        return Err("Fa2PrefillProblem query, head dimensions and operand_bytes must be > 0".to_string());
    }

    let width = u64::from(head_dim_k) + u64::from(head_dim_v);
    let bytes_per_key = u64::from(rank_kv_heads)
        .saturating_mul(width)
        .saturating_mul(u64::from(problem.operand_bytes));
    let max_q_tile = proven_axis(problem.batch_m)
        .and_then(u32::checked_next_power_of_two)
        .unwrap_or(u32::MAX)
        .max(8);
    let mut packed_g_candidates = Vec::new();
    for &g in &[4u32, 2, 1] {
        if g == 1 || (problem.group_heads.extent().exact().is_some() && group_heads % g == 0) {
            packed_g_candidates.push(g);
        }
    }

    struct BuiltFa2Candidate {
        alternative: ExecutableAlternative,
        layout: LaunchLocalSmemLayout,
        fences: Vec<DerivedFence>,
    }

    let mut built: Vec<BuiltFa2Candidate> = Vec::new();
    let mut pre_rejected: Vec<String> = Vec::new();

    // Both product families consume the same slot schedule and must
    // solve the same physical layout that will be handed to lowering.
    let mut commit = |cfg: Fa2TileConfig, spec: PhysicalCandidateSpec, rejected: &mut Vec<String>|
        -> Result<(), String>
    {
        let layout = cfg.layout;
        let reqs = fa2_mma_local_temp_requests_with_origin(&problem.origin, &layout);
        let solved = match solve_launch_local_layout(&reqs, max_smem_bytes_per_cta, &|_| None) {
            Ok(res) => res,
            Err(err) => {
                rejected.push(format!("{}: {err}", spec.id));
                return Ok(());
            }
        };
        if solved.layout.total_smem_bytes != layout.total_smem_bytes || spec.smem_bytes != layout.total_smem_bytes {
            return Err(format!("{}: layout disagrees with solved or priced local memory", spec.id));
        }
        if let Err(err) = check_reduce_launch_limits(
            device_spec, [layout.block_threads, 1, 1], layout.total_smem_bytes, problem.proven_grid(layout.q_tile),
        ) {
            rejected.push(format!("{}: {err}", spec.id));
            return Ok(());
        }
        let bind_requirements = problem.bind_requirements(cfg.uses_coopmat(), cfg.subgroup_width(), slab_align_bytes);
        built.push(BuiltFa2Candidate {
            alternative: ExecutableAlternative {
                payload: TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)),
                diagnostic_label: "reduce_attention_fa2_prefill",
                phases: vec![
                    ExecutionPhaseSpec::single_launch(0, "fa2_load_q_init"),
                    ExecutionPhaseSpec::single_launch(1, "fa2_stage_k_qk_softmax"),
                    ExecutionPhaseSpec::single_launch(2, "fa2_stage_v_pv_accum"),
                ],
                selected_planes: Vec::new(),
                local_temps: reqs,
                eligibility: CandidateEligibility::generic(),
                proof_obligations: solved.proof_obligations,
                bind_requirements,
                physical_spec: spec,
            },
            layout: solved.layout,
            fences: solved.derived_fences,
        });
        Ok(())
    };

    for &sg_width in sg_widths {
        let has_workgroup_parallelism = max_threads_per_cta > 1 && sg_width > 1;
        let mma_specs = matrix_support_for_sg(sg_width);
        if !mma_specs.is_empty() {
            let multi_mma_shapes = mma_specs.len() > 1;
            for (index, mma_spec) in &mma_specs {
            let a = mma_spec.effective_loader_a();
            let b = mma_spec.effective_loader_b();
            let w_step = (mma_spec.k / tile_gcd(mma_spec.k, mma_spec.n)).saturating_mul(mma_spec.n);
            let w_tile_cands: Vec<u32> = if w_is_symbolic {
                if w_step > 0 && 32 % w_step == 0 {
                    vec![32u32]
                } else {
                    Vec::new()
                }
            } else {
                [64u32, 32, 16, 8]
                    .into_iter()
                    .filter(|&cand| w_step > 0 && cand % w_step == 0 && head_dim_v % cand == 0)
                    .collect()
            };
            if w_tile_cands.is_empty() {
                pre_rejected.push(format!(
                    "fa2_sg{sg_width}: no legal w_tile for head_dim_v={} (symbolic={}) and mma={mma_spec:?}",
                    head_dim_v, w_is_symbolic
                ));
                continue;
            }

            for &packed_g in &packed_g_candidates {
                let is_dynamic_g = problem.group_heads.extent().exact().is_none() || packed_g < group_heads;
                for &q_tile in &[2u32, 4, 8, 16, 32, 64] {
                    if q_tile > max_q_tile {
                        continue;
                    }
                    let q_rows_active = q_tile.saturating_mul(packed_g);
                    if q_rows_active > 64 {
                        continue;
                    }
                    let q_tile_eff = q_rows_active.next_multiple_of(mma_spec.m);
                    if q_tile_eff > 64 {
                        continue;
                    }

                    for &kv_tile in &[16u32, 32, 64] {
                        if kv_tile % mma_spec.n != 0 || kv_tile % mma_spec.k != 0 {
                            continue;
                        }

                        for &w_tile in &w_tile_cands {
                            if !fa2_staged_loader_fits(&a, w_tile, mma_spec.k)
                                || !fa2_staged_loader_fits(&a, kv_tile, mma_spec.k)
                                || !fa2_staged_loader_fits(&b, w_tile, mma_spec.k)
                                || !fa2_staged_loader_fits(&b, w_tile, mma_spec.n)
                            {
                                continue;
                            }
                            let num_m = q_tile_eff / mma_spec.m;
                            let total_qk_tiles = num_m.saturating_mul(kv_tile / mma_spec.n);
                            let total_pv_tiles = num_m.saturating_mul(w_tile / mma_spec.n);
                            let coop_subgroups = match mma_spec.scope {
                                MatrixAtomScope::Threadgroup { simdgroups } => {
                                    Some(u32::from(simdgroups.get()))
                                }
                                MatrixAtomScope::Subgroup => None,
                                MatrixAtomScope::Thread
                                | MatrixAtomScope::Warpgroup { .. }
                                | MatrixAtomScope::CtaGroup { .. } => {
                                    continue;
                                }
                            };

                            let warp_cap: u32 = if !has_workgroup_parallelism {
                                1
                            } else {
                                4
                            };
                            let legal_warps: Vec<u32> = if let Some(coop_sgs) = coop_subgroups {
                                if has_workgroup_parallelism
                                    && coop_sgs.is_power_of_two()
                                    && coop_sgs.saturating_mul(sg_width) <= max_threads_per_cta
                                    && total_qk_tiles >= 1
                                    && total_pv_tiles >= 1
                                {
                                    vec![coop_sgs]
                                } else {
                                    Vec::new()
                                }
                            } else {
                                [4u32, 2, 1]
                                    .into_iter()
                                    .filter(|&w| {
                                        w <= warp_cap
                                            && w.saturating_mul(sg_width) <= max_threads_per_cta
                                            && total_qk_tiles >= w
                                            && total_qk_tiles % w == 0
                                            && total_pv_tiles >= w
                                            && total_pv_tiles % w == 0
                                    })
                                    .collect()
                            };
                            if legal_warps.is_empty() {
                                pre_rejected.push(format!(
                                    "fa2_q{q_tile}_kv{kv_tile}_g{packed_g}_wt{w_tile}_sg{sg_width}: no legal subgroup geometry for qk_tiles={total_qk_tiles} & pv_tiles={total_pv_tiles}"
                                ));
                                continue;
                            }

                            let resident_w_cands: Vec<u32> = if w_is_symbolic {
                                [128u32, 64, 32, 0]
                                    .into_iter()
                                    .filter(|&r| r == 0 || (r >= w_tile && r % w_tile == 0))
                                    .collect()
                            } else {
                                let mut v = Vec::with_capacity(2);
                                if head_dim_v >= w_tile
                                    && head_dim_v % w_tile == 0
                                {
                                    v.push(head_dim_v);
                                }
                                v.push(0);
                                v
                            };

                            for &warps in &legal_warps {
                                let block_threads = if !has_workgroup_parallelism {
                                    1
                                } else {
                                    warps.saturating_mul(sg_width)
                                };
                                let num_n_qk = kv_tile / mma_spec.n;
                                let num_n_pv = w_tile / mma_spec.n;
                                let (pv_sg_m, pv_sg_n) = if coop_subgroups.is_some() {
                                    (num_m.max(1), num_n_pv.max(1))
                                } else {
                                    let (pv_warps_m, pv_warps_n) =
                                        crate::FlashAttentionMmaTileLayout::subgroup_2d_grid(
                                            num_m,
                                            num_n_pv,
                                            warps,
                                        );
                                    ((num_m / pv_warps_m).max(1), (num_n_pv / pv_warps_n).max(1))
                                };
                                let proven_w = (!w_is_symbolic).then_some(head_dim_v);
                                for &resident_w_elems in &resident_w_cands {
                                    let hoisted_o_w_tiles = fa2_o_hoist_eligible(
                                        proven_w,
                                        resident_w_elems,
                                        w_tile,
                                        q_tile_eff,
                                        block_threads,
                                        sg_width,
                                        mma_spec,
                                        pv_sg_m,
                                        pv_sg_n,
                                    );
                                    let o_hoisted_in_regs = hoisted_o_w_tiles.is_some();
                                    // Decouple SMEM-resident `Q` (`resident_w`) from SMEM-allocated
                                    // `fa_acc` (`o_in_smem`): whenever `O` stays live in MMA
                                    // accumulator registers across `for kv_blk`, `fa_acc_bytes = 0`
                                    // is legal and unlocks wide head dims (e.g. Apple10 NAX
                                    // 32x32x32 `W=256` in ~28 KiB <= 32 KiB TGEM!).
                                    let o_in_smem_cands: &[bool] = if resident_w_elems == 0 {
                                        &[false]
                                    } else if o_hoisted_in_regs {
                                        &[false, true]
                                    } else {
                                        &[true]
                                    };
                                    for &o_in_smem in o_in_smem_cands {
                                    let o_tag = if resident_w_elems > 0 && !o_in_smem {
                                        "_oreg"
                                    } else {
                                        ""
                                    };
                                    let variant_id = if multi_mma_shapes {
                                        let scope_tag = if coop_subgroups.is_some() { "_coop" } else { "" };
                                        format!(
                                            "fa2_q{q_tile}_kv{kv_tile}_g{packed_g}_wt{w_tile}_rw{resident_w_elems}{o_tag}_w{warps}_sg{sg_width}_mma{}x{}x{}{scope_tag}",
                                            mma_spec.m, mma_spec.n, mma_spec.k
                                        )
                                    } else {
                                        format!(
                                            "fa2_q{q_tile}_kv{kv_tile}_g{packed_g}_wt{w_tile}_rw{resident_w_elems}{o_tag}_w{warps}_sg{sg_width}"
                                        )
                                    };
                                let mma_layout = match crate::FlashAttentionMmaTileLayout::try_new_with_o_in_smem(
                                    mma_spec,
                                    sg_width,
                                    block_threads,
                                    q_tile,
                                    kv_tile,
                                    packed_g,
                                    is_dynamic_g,
                                    w_tile,
                                    resident_w_elems,
                                    o_in_smem,
                                    max_smem_bytes_per_cta,
                                ) {
                                    Ok(l) => l,
                                    Err(err) => {
                                        pre_rejected.push(format!("{variant_id}: {err}"));
                                        continue;
                                    }
                                };

                                let cfg = Fa2TileConfig {
                                    product: crate::FlashAttentionProduct::Matrix(mma_spec.clone()),
                                    layout: mma_layout,
                                };

                                let q_blocks = u64::from(rank_batch_m.div_ceil(q_tile));
                                let g_blocks = u64::from(group_heads.div_ceil(packed_g));
                                let op_b = u64::from(problem.operand_bytes);
                                let q_elems = u64::from(rank_batch_m)
                                    .saturating_mul(u64::from(rank_kv_heads))
                                    .saturating_mul(u64::from(group_heads))
                                    .saturating_mul(u64::from(head_dim_k));
                                let o_elems = u64::from(rank_batch_m)
                                    .saturating_mul(u64::from(rank_kv_heads))
                                    .saturating_mul(u64::from(group_heads))
                                    .saturating_mul(u64::from(head_dim_v));
                                let q_bytes = q_elems.saturating_mul(op_b);
                                let o_bytes = o_elems.saturating_mul(op_b);
                                // When `!resident_w` (`rw0`), `promoted_q_tid` (F32, 4 B/elem) is
                                // re-read from global DRAM on every `kv_blk` and `meta.acc_tid`
                                // (F32, 4 B/elem) incurs a full read+write (`2 * 4 B/elem`) on
                                // every `kv_blk`, plus the final output write (`o_bytes`).
                                // The critical CTA sees the longest prefix. Aggregate traffic
                                // instead sums each CTA's own steps, including partial rows.
                                let kv_steps = problem.history.tile_visits(1, 1, kv_tile);
                                let visits = problem.history.tile_visits(rank_batch_m, q_tile, kv_tile);
                                // MMA executes the complete padded QK and PV packets,
                                // including masked keys, rows and the last group.
                                let total_flops = visits as f64 * g_blocks as f64
                                    * f64::from(rank_kv_heads) * f64::from(q_tile_eff)
                                    * f64::from(kv_tile) * 2.0 * width as f64;
                                let tail_rows = (rank_batch_m - 1) % q_tile + 1;
                                let row_visits = (visits - kv_steps) * u64::from(q_tile)
                                    + u64::from(tail_rows) * kv_steps;
                                let head_visits = row_visits.saturating_mul(u64::from(rank_kv_heads))
                                    .saturating_mul(u64::from(group_heads));
                                let full_spill_q = head_visits
                                    .saturating_mul(u64::from(head_dim_k) * 4);
                                let full_spill_o = head_visits
                                    .saturating_mul(u64::from(head_dim_v) * 8)
                                    .saturating_add(o_bytes);
                                let q_resident = mma_layout.resident_w >= head_dim_v;
                                let phase_merge_global = if q_resident
                                    && !o_in_smem
                                    && matches!(
                                        problem.history,
                                        PrefillHistory::Segmented { cached, fresh_last }
                                            if cached > 0 && fresh_last > 0
                                    )
                                {
                                    o_elems.saturating_mul(8)
                                } else {
                                    0
                                };
                                let (q_traffic, o_traffic) = if q_resident {
                                    (q_bytes, o_bytes.saturating_add(phase_merge_global))
                                } else {
                                    (full_spill_q, full_spill_o)
                                };
                                let (global_kv_bytes, kv_repeated_read_bytes, possible_reuse_bytes) = problem.history.kv_traffic(
                                    rank_batch_m, q_tile, g_blocks,
                                    bytes_per_key,
                                )?;
                                let (lookup_initial_bytes, lookup_repeat_bytes) = problem.history.lookup_table_traffic(
                                    q_blocks, g_blocks, u64::from(rank_kv_heads),
                                );
                                let global_bytes = q_traffic
                                    .saturating_add(o_traffic)
                                    .saturating_add(global_kv_bytes)
                                    .saturating_add(lookup_initial_bytes);
                                let repeated_read_bytes = kv_repeated_read_bytes
                                    .saturating_add(lookup_repeat_bytes);

                                let threads_per_atom = coop_subgroups
                                    .map_or(sg_width, |sgs| sgs.saturating_mul(sg_width))
                                    .max(1);
                                let atom_c_regs_per_lane = mma_spec
                                    .m
                                    .saturating_mul(mma_spec.n)
                                    .div_ceil(threads_per_atom);
                                let atom_a_regs_per_lane = mma_spec
                                    .m
                                    .saturating_mul(mma_spec.k)
                                    .saturating_mul(problem.operand_bytes)
                                    .div_ceil(threads_per_atom.saturating_mul(4));
                                let atom_b_regs_per_lane = mma_spec
                                    .k
                                    .saturating_mul(mma_spec.n)
                                    .saturating_mul(problem.operand_bytes)
                                    .div_ceil(threads_per_atom.saturating_mul(4));

                                // Phase 4a (`Q @ K^T`): hoisted `s_accs` (`qk_sg_m * qk_sg_n`
                                // accumulators) stay live across all `w_blk` iterations, plus
                                // hoisted `a_frags`/`b_frags` inside `for k_sub`.
                                let (qk_sg_m, qk_sg_n) = if coop_subgroups.is_some() {
                                    (num_m.max(1), num_n_qk.max(1))
                                } else {
                                    let (qk_warps_m, qk_warps_n) =
                                        crate::FlashAttentionMmaTileLayout::subgroup_2d_grid(
                                            num_m,
                                            num_n_qk,
                                            warps,
                                        );
                                    ((num_m / qk_warps_m).max(1), (num_n_qk / qk_warps_n).max(1))
                                };
                                let qk_s_acc_regs = qk_sg_m
                                    .saturating_mul(qk_sg_n)
                                    .saturating_mul(atom_c_regs_per_lane);
                                let qk_a_frag_regs = (if qk_sg_n > 1 { qk_sg_m } else { 1 })
                                    .saturating_mul(atom_a_regs_per_lane);
                                let qk_b_frag_regs = (if qk_sg_m > 1 { qk_sg_n } else { 1 })
                                    .saturating_mul(atom_b_regs_per_lane);
                                let qk_phase_regs = qk_s_acc_regs
                                    .saturating_add(qk_a_frag_regs)
                                    .saturating_add(qk_b_frag_regs);

                                // Phase 4c (`P @ V`): hoisted `pv_accs` + `p_ops`/`v_ops`.
                                let pv_acc_regs = pv_sg_m
                                    .saturating_mul(pv_sg_n)
                                    .saturating_mul(atom_c_regs_per_lane);
                                let pv_a_frag_regs = (if pv_sg_n > 1 { pv_sg_m } else { 1 })
                                    .saturating_mul(atom_a_regs_per_lane);
                                let pv_b_frag_regs = (if pv_sg_m > 1 { pv_sg_n } else { 1 })
                                    .saturating_mul(atom_b_regs_per_lane);
                                let pv_phase_regs = pv_acc_regs
                                    .saturating_add(pv_a_frag_regs)
                                    .saturating_add(pv_b_frag_regs);

                                // Phase 4b (online softmax): register-resident `score_regs`
                                // (`<= 16` FP32 regs/lane when `kv_tile` divides `lanes_per_row`).
                                // Phases 4a, 4b, and 4c have disjoint register lifetimes.
                                let max_lanes_by_threads = if block_threads >= q_tile_eff {
                                    block_threads / q_tile_eff
                                } else {
                                    1
                                };
                                let raw_lpr = max_lanes_by_threads
                                    .min(sg_width.max(1))
                                    .min(kv_tile)
                                    .max(1);
                                let lanes_per_row = 1u32 << (31 - raw_lpr.leading_zeros());
                                let softmax_elems_per_lane = kv_tile / lanes_per_row;
                                let softmax_phase_regs =
                                    if kv_tile % lanes_per_row == 0 && softmax_elems_per_lane <= crate::FlashAttentionMmaTileLayout::REGISTER_SCORE_CELLS {
                                        softmax_elems_per_lane
                                    } else {
                                        0
                                    };

                                let num_w_tiles = head_dim_v.div_ceil(w_tile).max(1);

                                // When `O` is hoisted in MMA accumulator registers across
                                // `for kv_blk`, `live_o_acc_regs` stays live across ALL 3 phases
                                // (QK, softmax, PV): price `max(QK + liveO, softmax + liveO, PV)`
                                // where PV already owns `live_o_acc_regs`.
                                let base_regs = if let Some(hoist_w_tiles) = hoisted_o_w_tiles {
                                    let live_o_acc_regs =
                                        hoist_w_tiles.saturating_mul(pv_acc_regs);
                                    let qk_with_o = qk_phase_regs.saturating_add(live_o_acc_regs);
                                    let softmax_with_o =
                                        softmax_phase_regs.saturating_add(live_o_acc_regs);
                                    let pv_with_o = live_o_acc_regs
                                        .saturating_add(pv_a_frag_regs)
                                        .saturating_add(pv_b_frag_regs);
                                    qk_with_o.max(softmax_with_o).max(pv_with_o)
                                } else {
                                    qk_phase_regs.max(softmax_phase_regs).max(pv_phase_regs)
                                };
                                let union_tax_extra_regs = 0;

                                let dynamic_barriers_per_cta = problem.history.tiled_barriers(
                                    rank_batch_m, q_tile, kv_tile, g_blocks, num_w_tiles,
                                    if o_hoisted_in_regs {
                                        TileOutput::MatrixRegisters { o_in_smem }
                                    } else {
                                        TileOutput::Panel
                                    },
                                    priced,
                                );

                                // Modeled SMEM traffic: only `K`/`V` + `S`/`P`/`PV` tiles
                                // actually staged per `kv_blk` (plus `Q` re-staging per `kv_blk`
                                // when `!resident_w`, one-time `Q` staging when `resident_w`,
                                // and once-per-phase `O` flush through `fa_acc` or `pv_smem`
                                // when `O` is hoisted in registers), NEVER multiplying static
                                // resident `fa_q`/`fa_acc` by `barriers / 2`.
                                let k_stage_per_step = u64::from(kv_tile)
                                    .saturating_mul(u64::from(head_dim_k))
                                    .saturating_mul(op_b);
                                let v_stage_per_step = u64::from(kv_tile)
                                    .saturating_mul(u64::from(head_dim_v))
                                    .saturating_mul(op_b);
                                let s_tile_bytes = u64::from(q_tile_eff)
                                    .saturating_mul(u64::from(kv_tile))
                                    .saturating_mul(4);
                                let p_tile_bytes = u64::from(q_tile_eff)
                                    .saturating_mul(u64::from(kv_tile))
                                    .saturating_mul(op_b);
                                let pv_stage_per_step = if o_hoisted_in_regs {
                                    0
                                } else {
                                    u64::from(q_tile_eff)
                                        .saturating_mul(u64::from(head_dim_v))
                                        .saturating_mul(4)
                                };
                                let q_stage_bytes = u64::from(q_tile_eff)
                                    .saturating_mul(u64::from(head_dim_k))
                                    .saturating_mul(op_b);
                                let per_step_smem_staged = k_stage_per_step
                                    .saturating_add(v_stage_per_step)
                                    .saturating_add(s_tile_bytes)
                                    .saturating_add(p_tile_bytes)
                                    .saturating_add(pv_stage_per_step)
                                    .saturating_add(if q_resident { 0 } else { q_stage_bytes });
                                let resident_q = if q_resident {
                                    q_stage_bytes.saturating_mul(q_blocks)
                                } else {
                                    0
                                };
                                let o_flush_smem = if o_hoisted_in_regs {
                                    let (phases, merges): (u64, u64) = match problem.history {
                                        PrefillHistory::Segmented { cached, fresh_last } => (
                                            u64::from(cached > 0) + u64::from(fresh_last > 0),
                                            u64::from(cached > 0 && fresh_last > 0),
                                        ),
                                        _ => (u64::from(kv_steps > 0), 0),
                                    };
                                    let o_tile_bytes = u64::from(q_tile_eff)
                                        .saturating_mul(u64::from(head_dim_v))
                                        .saturating_mul(4);
                                    let extra_merge_acc = if o_in_smem { merges } else { 0 };
                                    o_tile_bytes
                                        .saturating_mul(q_blocks)
                                        .saturating_mul(phases.saturating_add(extra_merge_acc))
                                } else {
                                    0
                                };
                                let staged = resident_q
                                    .saturating_add(o_flush_smem)
                                    .saturating_add(per_step_smem_staged.saturating_mul(visits))
                                    .saturating_mul(g_blocks)
                                    .saturating_mul(u64::from(rank_kv_heads));

                                let mut mma_unresolved = crate::planner::MissingServiceRates::default();
                                if let PrefillHistory::Variable { tokens, span_lookup } = problem.history {
                                    if tokens.priced().is_some() {
                                        mma_unresolved |= crate::planner::MissingServiceRates::GUARDED_WORK;
                                    } else if span_lookup {
                                        mma_unresolved |= crate::planner::MissingServiceRates::MOVEMENT_BODY;
                                        mma_unresolved |= crate::planner::MissingServiceRates::MOVEMENT_ACCESS;
                                    }
                                }
                                if !priced {
                                    mma_unresolved |= crate::planner::MissingServiceRates::SYMBOLIC_DOMAIN;
                                }
                                // Single-warp FA2 CTAs (`block_threads <= sg_width`)
                                // lower prologue/epilogue `coop_barrier` sites via
                                // `subgroup_barrier` (`bar.warp.sync`). Multi-warp
                                // FA2 CTAs use workgroup barriers only.
                                let fa2_subgroup_barriers =
                                    if block_threads > 1 && sg_width > 0 && block_threads <= sg_width
                                    {
                                        if priced {
                                            crate::planner::EventDemand::Exact(6)
                                        } else {
                                            crate::planner::EventDemand::Conditional(6)
                                        }
                                    } else {
                                        crate::planner::EventDemand::Inapplicable
                                    };
                                let spec = PhysicalCandidateSpec {
                                    id: variant_id,
                                    block_threads,
                                    subgroup_width: sg_width,
                                    estimated_grid: [q_blocks, u64::from(rank_kv_heads), 1],
                                    smem_bytes: mma_layout.total_smem_bytes,
                                    regs_per_thread: base_regs,
                                    union_tax_extra_regs,
                                    compute: crate::planner::ComputeDemand::proposed_matrix(
                                        *index,
                                        total_flops,
                                    ),
                                    link_us: 0.0,
                                    global_bytes,
                                    l2_bytes: 0,
                                    repeated_read_bytes,
                                    instruction_demand: crate::planner::InstructionDemand {
                                        possible_reuse_bytes,
                                        subgroup_barriers: fa2_subgroup_barriers,
                                        unresolved: mma_unresolved,
                                        ..Default::default()
                                    },
                                    workgroup_traffic: Some(crate::planner::WorkgroupTraffic::Launch {
                                        read_bytes: staged,
                                        write_bytes: staged,
                                    }),
                                    dynamic_barriers_per_cta,
                                    launch_count: 1,
                                };

                                commit(cfg, spec, &mut pre_rejected)?;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            }
        }

        // A concrete lane-owned accumulator spans the entire static W.
        // An estimate cannot establish either register count or divisibility.
        if !simt_f16 || ctx.exact_precision || problem.operand_bytes != 2 || w_is_symbolic
            || proven_axis(problem.head_dim_k) != Some(head_dim_v)
        {
            continue;
        }
        for packed_g in [1, 2, 4, 8, 16] {
            let proven_g = proven_axis(problem.group_heads);
            if packed_g > 1 && !proven_g.is_some_and(|g| g.is_multiple_of(packed_g)) {
                continue;
            }
            for layout in simt_layouts(device_spec, sg_width, head_dim_v, packed_g, proven_g != Some(packed_g)) {
                let crate::FlashAttentionMmaTileLayout {
                    q_tile, kv_tile, w_tile, block_threads, ..
                } = layout;
                let id = format!("fa2_simt_q{q_tile}_kv{kv_tile}_g{packed_g}_wt{w_tile}_sg{sg_width}_b{block_threads}");
                let cfg = Fa2TileConfig { product: crate::FlashAttentionProduct::Simt, layout };
                let spec = simt_spec(problem, &cfg, id, priced)?;
                commit(cfg, spec, &mut pre_rejected)?;
            }
        }
    }

    if built.is_empty() {
        return Err(format!(
            "no legal FA2 prefill candidate on {}: [{}]",
            crate::planning::device_display_name(device_spec),
            pre_rejected.join("; ")
        ));
    }

    let mut rejected_reasons = pre_rejected;
    let mut frontier_candidates: Vec<FrontierAlternative> = Vec::with_capacity(built.len());
    for mut cand in built {
        cand.alternative.proof_obligations.extend(width_guard.iter().cloned());
        let cost = if priced {
            score_alternative_locally(&cand.alternative, device_spec)
        } else {
            Ok(f64::INFINITY)
        };
        match cost {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    None,
                    16,
                    &cand.alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &cand.fences,
                    ctx.exact_precision,
                    false,
                );
                frontier_candidates.push(FrontierAlternative::new(
                    cand.alternative,
                    cand.layout,
                    cand.fences,
                    continuation,
                    effects,
                    local_cost_ns,
                ));
            }
            Err(err) => {
                rejected_reasons.push(format!("{}: {err}", cand.alternative.physical_spec.id));
            }
        }
    }

    if priced {
        FeasibleFrontier::from_candidates(frontier_candidates, rejected_reasons)
    } else {
        FeasibleFrontier::unpriced(frontier_candidates, rejected_reasons,
            format!("prefill requires joint rows, head geometry and per-query history: {problem:?}"))
    }
}

// ============================================================================
// 2. Decode Split-KV Partial + Merge (Dense & AffineK8/AffineV4)
// ============================================================================

/// Problem specification for Decode Split-KV attention scheduling.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeAttentionProblem {
    pub origin: String,
    /// Exact symbolic expression for head dimension `W` (e.g. `2*P + S`, NEVER `q.last`).
    pub head_dim_expr: SymExpr,
    /// One preparation domain. Symbolic estimates establish neither head
    /// width bounds nor divisibility for direct register access.
    pub head_dim: ExtentProbe,
    pub group_heads: ExtentProbe,
    pub num_kv_heads: ExtentProbe,
    pub kv_seq_len: ExtentProbe,
    pub batch_m: ExtentProbe,
    pub k_format: OperandFormat,
    pub v_format: OperandFormat,
    /// True when each lane's K channel addresses along `W` are proven lane-independent.
    pub k_channel_independent: bool,
    /// True when each lane's V channel addresses along `W` are proven lane-independent.
    pub v_channel_independent: bool,
    pub k_tensor: TensorId,
    pub v_tensor: TensorId,
    pub origin_align_bytes: u32,
    pub origin_byte_offset: u64,
}

/// Decode execution is selected before realization. Both register launches
/// share the head bound and subgroup width. The merge uses one subgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum DecodeExecution {
    Direct,
    CooperativeSplit,
    RegisterSplit(crate::OnlineSoftmaxDecodePlan),
}

/// Winning physical configuration for Decode Split-KV attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeAttentionConfig {
    /// Bounded head-dim specialization cap (`Some(w_cap)` for `W <= w_cap`, `None` for generic fallback).
    pub w_cap: Option<u32>,
    pub g_tile: u32,
    pub sg_width: u32,
    pub num_sg: u32,
    pub split_count: u32,
    pub execution: DecodeExecution,
}

impl DecodeAttentionConfig {
    /// Only register partials stage K/V planes. Generic reductions load
    /// the original operand expressions directly in their loop.
    pub const fn register_plan(&self) -> Option<crate::OnlineSoftmaxDecodePlan> {
        match self.execution {
            DecodeExecution::RegisterSplit(plan) => Some(plan),
            DecodeExecution::Direct | DecodeExecution::CooperativeSplit => None,
        }
    }

    pub const fn uses_split_merge_launch(&self) -> bool {
        !matches!(self.execution, DecodeExecution::Direct)
    }

    /// Normalize away `split_count` to identify the parametric base tile family
    /// shared by all `split_count >= 2` split-merge realizations.
    pub const fn without_split_count(self) -> Self {
        let execution = match self.execution {
            DecodeExecution::RegisterSplit(plan) => {
                DecodeExecution::RegisterSplit(crate::OnlineSoftmaxDecodePlan {
                    split_count: 0,
                    ..plan
                })
            }
            other => other,
        };
        Self {
            split_count: 0,
            execution,
            ..self
        }
    }

    pub const fn merge_parallel_g(&self) -> bool {
        matches!(self.execution, DecodeExecution::RegisterSplit(_))
    }

    /// Canonical CTA thread count for the Decode Partial launch (`num_sg * sg_width`).
    pub const fn partial_block_threads(&self) -> u32 {
        let nsg = if self.num_sg > 0 { self.num_sg } else { 1 };
        let sg = if self.sg_width > 0 { self.sg_width } else { 1 };
        nsg.saturating_mul(sg)
    }

    /// Canonical CTA thread count for the Decode Merge launch (`sg_width`).
    pub const fn merge_block_threads(&self) -> u32 {
        if self.sg_width > 0 {
            self.sg_width
        } else {
            1
        }
    }

    /// Canonical concrete 3D grid `[KV, M, split_count]` for the Decode Partial launch.
    pub const fn partial_grid_dims(&self, num_kv_heads: u32, batch_m: u32) -> [u32; 3] {
        let kv = if num_kv_heads > 0 { num_kv_heads } else { 1 };
        let m = if batch_m > 0 { batch_m } else { 1 };
        let sp = if self.split_count > 0 {
            self.split_count
        } else {
            1
        };
        [kv, m, sp]
    }

    /// Canonical concrete 3D grid for single-launch direct decode, matching
    /// `plan_parallel_or_control_launch_groups`: `[M, KV, G]` for 3D
    /// `par for (row, kv, g)` when `G > 1`, and `[KV, M, 1]` for 2D CTA-coop when `G == 1`.
    pub const fn direct_grid_dims(
        &self,
        num_kv_heads: u32,
        batch_m: u32,
        group_heads: u32,
    ) -> [u32; 3] {
        let kv = if num_kv_heads > 0 { num_kv_heads } else { 1 };
        let m = if batch_m > 0 { batch_m } else { 1 };
        let g = if group_heads > 0 { group_heads } else { 1 };
        if g > 1 {
            [m, kv, g]
        } else {
            [kv, m, 1]
        }
    }

    /// Canonical concrete 3D grid `[KV, M, G or 1]` for the Decode Merge launch,
    /// matching [`Self::merge_grid_expr`] on `merge_parallel_g`.
    pub const fn merge_grid_dims(
        &self,
        num_kv_heads: u32,
        batch_m: u32,
        group_heads: u32,
    ) -> [u32; 3] {
        let kv = if num_kv_heads > 0 { num_kv_heads } else { 1 };
        let m = if batch_m > 0 { batch_m } else { 1 };
        let g = if self.merge_parallel_g() && group_heads > 1 {
            group_heads
        } else {
            1
        };
        [kv, m, g]
    }

    /// Canonical symbolic 3D grid `[outer1_kv, outer0_m, split_count]` for Partial.
    pub fn partial_grid_expr(&self, outer1_kv: &SymExpr, outer0_m: &SymExpr) -> [SymExpr; 3] {
        [
            outer1_kv.clone(),
            outer0_m.clone(),
            SymExpr::Const(i64::from(self.split_count.max(1))),
        ]
    }

    /// Canonical symbolic 3D grid `[outer1_kv, outer0_m, G or 1]` for Merge.
    pub fn merge_grid_expr(
        &self,
        outer1_kv: &SymExpr,
        outer0_m: &SymExpr,
        g_extent: &SymExpr,
    ) -> [SymExpr; 3] {
        [
            outer1_kv.clone(),
            outer0_m.clone(),
            if self.merge_parallel_g() {
                g_extent.clone()
            } else {
                SymExpr::Const(1)
            },
        ]
    }
}

fn format_row_bytes(format: &OperandFormat, head_dim: u64) -> Result<u64, String> {
    if let Some(proj) = seismic_lang::registry::multi_plane_projection(format.repr()) {
        let code_words = head_dim.div_ceil(u64::from(proj.elems_per_word.max(1)));
        let groups = head_dim.div_ceil(u64::from(proj.group.max(1)));
        let coeff_bytes = u64::from(proj.coeffs_per_group)
            .saturating_mul(u64::from(proj.coeff_dtype.bytes() as u32));
        Ok(code_words
            .saturating_mul(4)
            .saturating_add(groups.saturating_mul(coeff_bytes)))
    } else {
        match format.kind() {
            RepresentationKind::Dense(dt) => {
                Ok(head_dim.saturating_mul(u64::from(dt.bytes() as u32)))
            }
            _ => Err(format!(
                "cannot derive KV row byte width for non-dense, non-multi-plane format '{}'",
                format.name()
            )),
        }
    }
}

/// Derive the Q/O activation element byte width directly from the operand `DType`
/// (or multi-plane coefficient `DType` for quantized KV caches), failing closed
/// on unsupported representations rather than assuming 2-byte elements.
fn dense_activation_elem_bytes(format: &OperandFormat, role: &str) -> Result<u64, String> {
    match format.kind() {
        RepresentationKind::Dense(dt) => Ok(u64::from(dt.bytes())),
        _ => Err(format!(
            "decode attention {role} activation format '{}' must be a dense scalar dtype",
            format.name()
        )),
    }
}

/// Legacy fallback for standalone callers that supply only `DecodeAttentionProblem`
/// without physical Q/O tensor descriptors (`DecodeActivationFormats`).
fn fallback_activation_elem_bytes(format: &OperandFormat) -> Result<u64, String> {
    match format.kind() {
        RepresentationKind::Dense(dt) => Ok(u64::from(dt.bytes())),
        _ => seismic_lang::registry::multi_plane_projection(format.repr())
            .map(|proj| u64::from(proj.coeff_dtype.bytes()))
            .ok_or_else(|| {
                format!(
                    "cannot derive fallback Q/O activation element width for KV format '{}'",
                    format.name()
                )
            }),
    }
}

/// Actual physical activation formats (`Q` query input and `O` attention output)
/// derived from the program's physical tensor descriptors, independent of `K`/`V`
/// cache storage formats (e.g., `f16` Q/O with `AffineK8`/`AffineV4` KV).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeActivationFormats {
    pub q_format: OperandFormat,
    pub o_format: OperandFormat,
}

/// Sealed statement witness binding a [`DecodeLoweringEvidence`] instance to the
/// exact lowered `SplitKvReduce` statement (`SourceOrigin` + physical KV tensors)
/// inspected by [`DecodeLoweringEvidence::inspect_statement`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeLoweringWitness {
    source_origin: seismic_loop_ir::compute::SourceOrigin,
    k_tensor: TensorId,
    v_tensor: TensorId,
}

impl DecodeLoweringWitness {
    pub const fn source_origin(&self) -> seismic_loop_ir::compute::SourceOrigin {
        self.source_origin
    }

    pub const fn stmt_id(&self) -> seismic_loop_ir::StmtId {
        self.source_origin.stmt_id
    }

    pub const fn k_tensor(&self) -> TensorId {
        self.k_tensor
    }

    pub const fn v_tensor(&self) -> TensorId {
        self.v_tensor
    }
}

/// Sealed lowering-derived evidence for a `SplitKvReduce` decode attention statement.
///
/// Can ONLY be constructed by [`DecodeLoweringEvidence::inspect_statement`] inspecting
/// a real lowered `Computation`, binding all derived facts to [`DecodeLoweringWitness`]:
/// - `register_scratch`: scratch tile counts from `RegisterDecodeLoops` (if register-split legal).
/// - `canonical_epilogue`: sealed [`CanonicalMergeEpilogueAccess`] proven directly from the
///   lowered LoopIR `epi_g_body` via [`verify_canonical_decode_merge_epilogue`].
/// - `activations`: actual physical `Q` and `O` formats derived strictly by dataflow from
///   the lowered LoopIR statement (independent of walk order or `K`/`V` storage codecs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeLoweringEvidence {
    witness: DecodeLoweringWitness,
    register_scratch: Option<RegisterSplitScratch>,
    canonical_epilogue: Option<CanonicalMergeEpilogueAccess>,
    /// Verified `(read_bytes, write_bytes)` per `(row, kv, g)` head across
    /// `prologue_scratches` inside `prologue_g_for_stmt` (`Some((0, 0))` when
    /// no auxiliary prologue scratches exist; `None` if unverified / symbolic).
    aux_prologue_smem: Option<(u64, u64)>,
    /// Per-head (`g`) subgroup barrier demand emitted by lowering `prologue_g_for_stmt`
    /// under a single-subgroup CTA (`num_sg == 1`), or `None` if `register_loops` /
    /// `prologue_g_for_stmt` is absent.
    prologue_barriers_per_head: Option<EventDemand>,
    activations: Option<DecodeActivationFormats>,
}

impl DecodeLoweringEvidence {
    pub const fn witness(&self) -> DecodeLoweringWitness {
        self.witness
    }

    pub const fn source_origin(&self) -> seismic_loop_ir::compute::SourceOrigin {
        self.witness.source_origin
    }

    pub const fn stmt_id(&self) -> seismic_loop_ir::StmtId {
        self.witness.source_origin.stmt_id
    }

    pub const fn register_scratch(&self) -> Option<&RegisterSplitScratch> {
        self.register_scratch.as_ref()
    }

    pub const fn canonical_epilogue(&self) -> Option<CanonicalMergeEpilogueAccess> {
        self.canonical_epilogue
    }

    pub const fn aux_prologue_smem(&self) -> Option<(u64, u64)> {
        self.aux_prologue_smem
    }

    pub const fn prologue_barriers_per_head(&self) -> Option<EventDemand> {
        self.prologue_barriers_per_head
    }

    pub const fn activations(&self) -> Option<&DecodeActivationFormats> {
        self.activations.as_ref()
    }
}

fn find_loop_ir_stmt<'a>(
    stmts: &'a [(seismic_loop_ir::StmtId, seismic_loop_ir::Stmt)],
    target: seismic_loop_ir::StmtId,
) -> Option<&'a seismic_loop_ir::Stmt> {
    use seismic_loop_ir::Stmt;
    for (sid, stmt) in stmts {
        if *sid == target {
            return Some(stmt);
        }
        match stmt {
            Stmt::For { body, .. } => {
                if let Some(found) = find_loop_ir_stmt(&body.stmts, target) {
                    return Some(found);
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = find_loop_ir_stmt(&then_block.stmts, target)
                    .or_else(|| find_loop_ir_stmt(&else_block.stmts, target))
                {
                    return Some(found);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(found) = find_loop_ir_stmt(&cond_block.stmts, target)
                    .or_else(|| find_loop_ir_stmt(&body.stmts, target))
                {
                    return Some(found);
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
    None
}

fn find_loop_ir_for_body<'a>(
    stmts: &'a [(seismic_loop_ir::StmtId, seismic_loop_ir::Stmt)],
    target: seismic_loop_ir::StmtId,
) -> Option<&'a seismic_loop_ir::Block> {
    match find_loop_ir_stmt(stmts, target)? {
        seismic_loop_ir::Stmt::For { body, .. } => Some(body),
        _ => None,
    }
}

fn pure_expr_mentions_axis_or_val(
    expr: &seismic_loop_ir::PureExpr,
    axes: &[seismic_loop_ir::AxisId],
    vals: &std::collections::HashSet<seismic_loop_ir::ValId>,
) -> bool {
    use seismic_loop_ir::PureExpr;
    match expr {
        PureExpr::Axis(ax) => axes.contains(ax),
        PureExpr::Val(v) => vals.contains(v),
        PureExpr::Const(_) | PureExpr::Extent { .. } => false,
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_mentions_axis_or_val(arg, axes, vals),
        PureExpr::Math { args, .. } => args
            .iter()
            .any(|a| pure_expr_mentions_axis_or_val(a, axes, vals)),
        PureExpr::Binary { lhs, rhs, .. } => {
            pure_expr_mentions_axis_or_val(lhs, axes, vals)
                || pure_expr_mentions_axis_or_val(rhs, axes, vals)
        }
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_mentions_axis_or_val(a, axes, vals)
                || pure_expr_mentions_axis_or_val(b, axes, vals)
                || pure_expr_mentions_axis_or_val(c, axes, vals)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_mentions_axis_or_val(cond, axes, vals)
                || pure_expr_mentions_axis_or_val(then_val, axes, vals)
                || pure_expr_mentions_axis_or_val(else_val, axes, vals)
        }
    }
}

fn dense_float_format_for_tensor(
    tensors: &[seismic_loop_ir::TensorDecl],
    tid: TensorId,
) -> Option<(OperandFormat, seismic_loop_ir::TensorRole)> {
    let decl = tensors.iter().find(|t| t.id == tid)?;
    let fmt = OperandFormat::from_registry_name(
        seismic_lang::registry::representation_info(decl.view.repr).name,
    )
    .ok()?;
    match fmt.kind() {
        RepresentationKind::Dense(dt) if dt.is_float() => Some((fmt, decl.role)),
        _ => None,
    }
}

fn collect_pure_expr_vals(
    expr: &seismic_loop_ir::PureExpr,
    out: &mut Vec<seismic_loop_ir::ValId>,
) {
    use seismic_loop_ir::PureExpr;
    match expr {
        PureExpr::Val(v) => out.push(*v),
        PureExpr::Axis(_) | PureExpr::Const(_) | PureExpr::Extent { .. } => {}
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_expr_vals(arg, out),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_expr_vals(a, out);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_expr_vals(lhs, out);
            collect_pure_expr_vals(rhs, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_expr_vals(a, out);
            collect_pure_expr_vals(b, out);
            collect_pure_expr_vals(c, out);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_expr_vals(cond, out);
            collect_pure_expr_vals(then_val, out);
            collect_pure_expr_vals(else_val, out);
        }
    }
}

fn collect_region_value_vals(
    rv: &seismic_loop_ir::RegionValue,
    out: &mut Vec<seismic_loop_ir::ValId>,
) {
    use seismic_loop_ir::RegionValue;
    match rv {
        RegionValue::Scalar(expr, _) => collect_pure_expr_vals(expr, out),
        RegionValue::Tensor(_) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_vals(item, out);
            }
        }
    }
}

fn collect_region_value_tensors(rv: &seismic_loop_ir::RegionValue, out: &mut Vec<TensorId>) {
    use seismic_loop_ir::RegionValue;
    match rv {
        RegionValue::Tensor(tid) => out.push(*tid),
        RegionValue::Scalar(_, _) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_tensors(item, out);
            }
        }
    }
}

fn collect_mul_pairs_in_expr(
    expr: &seismic_loop_ir::PureExpr,
    out: &mut Vec<(Vec<seismic_loop_ir::ValId>, Vec<seismic_loop_ir::ValId>)>,
) {
    use seismic_loop_ir::{PureBinaryOp, PureExpr};
    match expr {
        PureExpr::Binary {
            op: PureBinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let mut l_vals = Vec::new();
            let mut r_vals = Vec::new();
            collect_pure_expr_vals(lhs, &mut l_vals);
            collect_pure_expr_vals(rhs, &mut r_vals);
            out.push((l_vals, r_vals));
            collect_mul_pairs_in_expr(lhs, out);
            collect_mul_pairs_in_expr(rhs, out);
        }
        PureExpr::Fma { a, b, c, .. } => {
            let mut a_vals = Vec::new();
            let mut b_vals = Vec::new();
            collect_pure_expr_vals(a, &mut a_vals);
            collect_pure_expr_vals(b, &mut b_vals);
            out.push((a_vals, b_vals));
            collect_mul_pairs_in_expr(a, out);
            collect_mul_pairs_in_expr(b, out);
            collect_mul_pairs_in_expr(c, out);
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_mul_pairs_in_expr(lhs, out);
            collect_mul_pairs_in_expr(rhs, out);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_mul_pairs_in_expr(arg, out),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_mul_pairs_in_expr(a, out);
            }
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_mul_pairs_in_expr(cond, out);
            collect_mul_pairs_in_expr(then_val, out);
            collect_mul_pairs_in_expr(else_val, out);
        }
        PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Const(_) | PureExpr::Extent { .. } => {}
    }
}

fn collect_mul_pairs_in_region_value(
    rv: &seismic_loop_ir::RegionValue,
    out: &mut Vec<(Vec<seismic_loop_ir::ValId>, Vec<seismic_loop_ir::ValId>)>,
) {
    use seismic_loop_ir::RegionValue;
    match rv {
        RegionValue::Scalar(expr, _) => collect_mul_pairs_in_expr(expr, out),
        RegionValue::Tensor(_) => {}
        RegionValue::Tuple(items) => {
            for item in items {
                collect_mul_pairs_in_region_value(item, out);
            }
        }
    }
}

/// Exact order-independent SSA + scratch-tensor dataflow graph over a subset of
/// lowered LoopIR statements for deriving `Q` and `O` activation formats.
struct LoopIrDataflow {
    scratch_tensors: std::collections::HashSet<TensorId>,
    val_value_deps: std::collections::HashMap<seismic_loop_ir::ValId, Vec<seismic_loop_ir::ValId>>,
    val_load_src: std::collections::HashMap<seismic_loop_ir::ValId, (TensorId, bool)>,
    scratch_store_val_deps: std::collections::HashMap<TensorId, Vec<seismic_loop_ir::ValId>>,
    scratch_tensor_deps: std::collections::HashMap<TensorId, Vec<TensorId>>,
    external_stores: Vec<(TensorId, Vec<seismic_loop_ir::ValId>)>,
    external_repacks: Vec<(TensorId, TensorId)>,
    tok_mul_pairs: Vec<(Vec<seismic_loop_ir::ValId>, Vec<seismic_loop_ir::ValId>)>,
}

impl LoopIrDataflow {
    fn build(
        stmts: &[&seismic_loop_ir::Stmt],
        tensors: &[seismic_loop_ir::TensorDecl],
        head_axes: &[seismic_loop_ir::AxisId],
        tok_axis: Option<seismic_loop_ir::AxisId>,
    ) -> Self {
        use seismic_loop_ir::{RegionParam, Stmt, TensorRole, ValId};
        use std::collections::{HashMap, HashSet};

        let scratch_tensors: HashSet<TensorId> = tensors
            .iter()
            .filter(|t| t.role == TensorRole::Scratch)
            .map(|t| t.id)
            .collect();

        // Pass 1: collect value-to-value and head-axis dependencies so load indices
        // referencing derived head-index SSA values are recognized accurately.
        let mut head_axis_vals: HashSet<ValId> = HashSet::new();
        let mut head_prop_edges: Vec<(ValId, Vec<ValId>)> = Vec::new();
        let empty_vals: HashSet<ValId> = HashSet::new();

        fn scan_head_deps(
            stmt: &Stmt,
            head_axes: &[seismic_loop_ir::AxisId],
            empty_vals: &HashSet<ValId>,
            head_axis_vals: &mut HashSet<ValId>,
            head_prop_edges: &mut Vec<(ValId, Vec<ValId>)>,
        ) {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if pure_expr_mentions_axis_or_val(expr, head_axes, empty_vals) {
                        head_axis_vals.insert(*dst);
                    }
                    let mut deps = Vec::new();
                    collect_pure_expr_vals(expr, &mut deps);
                    if !deps.is_empty() {
                        head_prop_edges.push((*dst, deps));
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    if pure_expr_mentions_axis_or_val(lhs, head_axes, empty_vals)
                        || pure_expr_mentions_axis_or_val(rhs, head_axes, empty_vals)
                    {
                        head_axis_vals.insert(*dst);
                    }
                    let mut deps = Vec::new();
                    collect_pure_expr_vals(lhs, &mut deps);
                    collect_pure_expr_vals(rhs, &mut deps);
                    if !deps.is_empty() {
                        head_prop_edges.push((*dst, deps));
                    }
                }
                Stmt::Load { dst, indices, .. } => {
                    if indices
                        .iter()
                        .any(|idx| pure_expr_mentions_axis_or_val(idx, head_axes, empty_vals))
                    {
                        head_axis_vals.insert(*dst);
                    }
                    let mut deps = Vec::new();
                    for idx in indices {
                        collect_pure_expr_vals(idx, &mut deps);
                    }
                    if !deps.is_empty() {
                        head_prop_edges.push((*dst, deps));
                    }
                }
                Stmt::For { carries, body, .. } => {
                    for (carry_val, _, init_expr, next_expr) in carries {
                        if pure_expr_mentions_axis_or_val(init_expr, head_axes, empty_vals)
                            || pure_expr_mentions_axis_or_val(next_expr, head_axes, empty_vals)
                        {
                            head_axis_vals.insert(*carry_val);
                        }
                        let mut deps = Vec::new();
                        collect_pure_expr_vals(init_expr, &mut deps);
                        collect_pure_expr_vals(next_expr, &mut deps);
                        if !deps.is_empty() {
                            head_prop_edges.push((*carry_val, deps));
                        }
                    }
                    for (_, s) in &body.stmts {
                        scan_head_deps(s, head_axes, empty_vals, head_axis_vals, head_prop_edges);
                    }
                }
                Stmt::While {
                    cond_block,
                    carries,
                    body,
                    ..
                } => {
                    for (carry_val, _, init_expr, next_expr) in carries {
                        if pure_expr_mentions_axis_or_val(init_expr, head_axes, empty_vals)
                            || pure_expr_mentions_axis_or_val(next_expr, head_axes, empty_vals)
                        {
                            head_axis_vals.insert(*carry_val);
                        }
                        let mut deps = Vec::new();
                        collect_pure_expr_vals(init_expr, &mut deps);
                        collect_pure_expr_vals(next_expr, &mut deps);
                        if !deps.is_empty() {
                            head_prop_edges.push((*carry_val, deps));
                        }
                    }
                    for (_, s) in &cond_block.stmts {
                        scan_head_deps(s, head_axes, empty_vals, head_axis_vals, head_prop_edges);
                    }
                    for (_, s) in &body.stmts {
                        scan_head_deps(s, head_axes, empty_vals, head_axis_vals, head_prop_edges);
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    for (param, tv, ev) in joins {
                        if let RegionParam::Scalar(dst, _) = param {
                            let mut deps = Vec::new();
                            collect_region_value_vals(tv, &mut deps);
                            collect_region_value_vals(ev, &mut deps);
                            if !deps.is_empty() {
                                head_prop_edges.push((*dst, deps));
                            }
                        }
                    }
                    for (_, s) in &then_block.stmts {
                        scan_head_deps(s, head_axes, empty_vals, head_axis_vals, head_prop_edges);
                    }
                    for (_, s) in &else_block.stmts {
                        scan_head_deps(s, head_axes, empty_vals, head_axis_vals, head_prop_edges);
                    }
                }
                Stmt::Store { .. }
                | Stmt::Repack { .. }
                | Stmt::Atomic { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => {}
            }
        }

        for stmt in stmts {
            scan_head_deps(
                stmt,
                head_axes,
                &empty_vals,
                &mut head_axis_vals,
                &mut head_prop_edges,
            );
        }
        loop {
            let mut changed = false;
            for (dst, deps) in &head_prop_edges {
                if !head_axis_vals.contains(dst)
                    && deps.iter().any(|v| head_axis_vals.contains(v))
                {
                    head_axis_vals.insert(*dst);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Pass 2: build SSA + scratch dataflow graph and collect Mul/Fma pairs inside `tok_axis`.
        let mut df = Self {
            scratch_tensors,
            val_value_deps: HashMap::new(),
            val_load_src: HashMap::new(),
            scratch_store_val_deps: HashMap::new(),
            scratch_tensor_deps: HashMap::new(),
            external_stores: Vec::new(),
            external_repacks: Vec::new(),
            tok_mul_pairs: Vec::new(),
        };

        #[allow(clippy::too_many_arguments)]
        fn record_stmt(
            df: &mut LoopIrDataflow,
            stmt: &Stmt,
            head_axes: &[seismic_loop_ir::AxisId],
            head_axis_vals: &HashSet<ValId>,
            tok_axis: Option<seismic_loop_ir::AxisId>,
            in_tok_loop: bool,
        ) {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    let mut deps = Vec::new();
                    collect_pure_expr_vals(expr, &mut deps);
                    df.val_value_deps.entry(*dst).or_default().extend(deps);
                    if in_tok_loop {
                        collect_mul_pairs_in_expr(expr, &mut df.tok_mul_pairs);
                    }
                }
                Stmt::DivRem { dst, lhs, rhs, .. } => {
                    let mut deps = Vec::new();
                    collect_pure_expr_vals(lhs, &mut deps);
                    collect_pure_expr_vals(rhs, &mut deps);
                    df.val_value_deps.entry(*dst).or_default().extend(deps);
                    if in_tok_loop {
                        collect_mul_pairs_in_expr(lhs, &mut df.tok_mul_pairs);
                        collect_mul_pairs_in_expr(rhs, &mut df.tok_mul_pairs);
                    }
                }
                Stmt::Load {
                    dst,
                    tensor,
                    indices,
                    ..
                } => {
                    let head_indexed = indices
                        .iter()
                        .any(|idx| pure_expr_mentions_axis_or_val(idx, head_axes, head_axis_vals));
                    df.val_load_src.insert(*dst, (*tensor, head_indexed));
                }
                Stmt::Store { tensor, value, .. } => {
                    let mut vals = Vec::new();
                    collect_pure_expr_vals(value, &mut vals);
                    if in_tok_loop {
                        collect_mul_pairs_in_expr(value, &mut df.tok_mul_pairs);
                    }
                    if df.scratch_tensors.contains(tensor) {
                        df.scratch_store_val_deps
                            .entry(*tensor)
                            .or_default()
                            .extend(vals);
                    } else {
                        df.external_stores.push((*tensor, vals));
                    }
                }
                Stmt::Repack { src, dst, .. } => {
                    if df.scratch_tensors.contains(dst) {
                        df.scratch_tensor_deps.entry(*dst).or_default().push(*src);
                    } else {
                        df.external_repacks.push((*dst, *src));
                    }
                }
                Stmt::For {
                    axis,
                    carries,
                    body,
                    ..
                } => {
                    let child_in_tok = in_tok_loop || tok_axis == Some(*axis);
                    for (carry_val, _, init_expr, next_expr) in carries {
                        let mut deps = Vec::new();
                        collect_pure_expr_vals(init_expr, &mut deps);
                        collect_pure_expr_vals(next_expr, &mut deps);
                        df.val_value_deps
                            .entry(*carry_val)
                            .or_default()
                            .extend(deps);
                        if child_in_tok {
                            collect_mul_pairs_in_expr(init_expr, &mut df.tok_mul_pairs);
                            collect_mul_pairs_in_expr(next_expr, &mut df.tok_mul_pairs);
                        }
                    }
                    for (_, s) in &body.stmts {
                        record_stmt(df, s, head_axes, head_axis_vals, tok_axis, child_in_tok);
                    }
                }
                Stmt::While {
                    cond_block,
                    carries,
                    body,
                    ..
                } => {
                    for (carry_val, _, init_expr, next_expr) in carries {
                        let mut deps = Vec::new();
                        collect_pure_expr_vals(init_expr, &mut deps);
                        collect_pure_expr_vals(next_expr, &mut deps);
                        df.val_value_deps
                            .entry(*carry_val)
                            .or_default()
                            .extend(deps);
                        if in_tok_loop {
                            collect_mul_pairs_in_expr(init_expr, &mut df.tok_mul_pairs);
                            collect_mul_pairs_in_expr(next_expr, &mut df.tok_mul_pairs);
                        }
                    }
                    for (_, s) in &cond_block.stmts {
                        record_stmt(df, s, head_axes, head_axis_vals, tok_axis, in_tok_loop);
                    }
                    for (_, s) in &body.stmts {
                        record_stmt(df, s, head_axes, head_axis_vals, tok_axis, in_tok_loop);
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    joins,
                    ..
                } => {
                    for (param, tv, ev) in joins {
                        match param {
                            RegionParam::Scalar(dst, _) => {
                                let mut deps = Vec::new();
                                collect_region_value_vals(tv, &mut deps);
                                collect_region_value_vals(ev, &mut deps);
                                df.val_value_deps.entry(*dst).or_default().extend(deps);
                                if in_tok_loop {
                                    collect_mul_pairs_in_region_value(tv, &mut df.tok_mul_pairs);
                                    collect_mul_pairs_in_region_value(ev, &mut df.tok_mul_pairs);
                                }
                            }
                            RegionParam::Tensor(dst_tid) => {
                                if df.scratch_tensors.contains(dst_tid) {
                                    let mut t_deps = Vec::new();
                                    collect_region_value_tensors(tv, &mut t_deps);
                                    collect_region_value_tensors(ev, &mut t_deps);
                                    df.scratch_tensor_deps
                                        .entry(*dst_tid)
                                        .or_default()
                                        .extend(t_deps);
                                }
                            }
                        }
                    }
                    for (_, s) in &then_block.stmts {
                        record_stmt(df, s, head_axes, head_axis_vals, tok_axis, in_tok_loop);
                    }
                    for (_, s) in &else_block.stmts {
                        record_stmt(df, s, head_axes, head_axis_vals, tok_axis, in_tok_loop);
                    }
                }
                Stmt::Atomic { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
            }
        }

        for stmt in stmts {
            record_stmt(&mut df, stmt, head_axes, &head_axis_vals, tok_axis, false);
        }
        df
    }

    /// Trace backwards through SSA values and `TensorRole::Scratch` buffers to
    /// collect all non-scratch source tensors and whether each was loaded with
    /// an index depending on an enclosing query-head axis.
    fn backward_external_sources(
        &self,
        seed_vals: &[seismic_loop_ir::ValId],
        seed_tensors: &[TensorId],
    ) -> std::collections::HashMap<TensorId, bool> {
        use std::collections::{HashMap, HashSet};

        let mut visited_vals: HashSet<seismic_loop_ir::ValId> = HashSet::new();
        let mut visited_tensors: HashSet<TensorId> = HashSet::new();
        let mut val_queue: Vec<seismic_loop_ir::ValId> = seed_vals.to_vec();
        let mut tensor_queue: Vec<TensorId> = seed_tensors.to_vec();
        let mut external: HashMap<TensorId, bool> = HashMap::new();

        while !val_queue.is_empty() || !tensor_queue.is_empty() {
            while let Some(v) = val_queue.pop() {
                if !visited_vals.insert(v) {
                    continue;
                }
                if let Some(&(tid, head_indexed)) = self.val_load_src.get(&v) {
                    if self.scratch_tensors.contains(&tid) {
                        tensor_queue.push(tid);
                    } else {
                        external
                            .entry(tid)
                            .and_modify(|hi| *hi |= head_indexed)
                            .or_insert(head_indexed);
                    }
                }
                if let Some(deps) = self.val_value_deps.get(&v) {
                    val_queue.extend(deps.iter().copied());
                }
            }
            while let Some(tid) = tensor_queue.pop() {
                if !visited_tensors.insert(tid) {
                    continue;
                }
                if !self.scratch_tensors.contains(&tid) {
                    external.entry(tid).or_insert(true);
                    continue;
                }
                if let Some(deps) = self.scratch_store_val_deps.get(&tid) {
                    val_queue.extend(deps.iter().copied());
                }
                if let Some(t_deps) = self.scratch_tensor_deps.get(&tid) {
                    tensor_queue.extend(t_deps.iter().copied());
                }
            }
        }
        external
    }

    /// True iff `target_tensor` (typically `meta.acc_tensor`) is reachable
    /// backwards along value/scratch dataflow from `seed_vals` / `seed_tensors`.
    fn reaches_tensor(
        &self,
        seed_vals: &[seismic_loop_ir::ValId],
        seed_tensors: &[TensorId],
        target_tensor: TensorId,
    ) -> bool {
        use std::collections::HashSet;

        let mut visited_vals: HashSet<seismic_loop_ir::ValId> = HashSet::new();
        let mut visited_tensors: HashSet<TensorId> = HashSet::new();
        let mut val_queue: Vec<seismic_loop_ir::ValId> = seed_vals.to_vec();
        let mut tensor_queue: Vec<TensorId> = seed_tensors.to_vec();

        while !val_queue.is_empty() || !tensor_queue.is_empty() {
            while let Some(v) = val_queue.pop() {
                if !visited_vals.insert(v) {
                    continue;
                }
                if let Some(&(tid, _)) = self.val_load_src.get(&v) {
                    if tid == target_tensor {
                        return true;
                    }
                    if self.scratch_tensors.contains(&tid) {
                        tensor_queue.push(tid);
                    }
                }
                if let Some(deps) = self.val_value_deps.get(&v) {
                    val_queue.extend(deps.iter().copied());
                }
            }
            while let Some(tid) = tensor_queue.pop() {
                if tid == target_tensor {
                    return true;
                }
                if !visited_tensors.insert(tid) || !self.scratch_tensors.contains(&tid) {
                    continue;
                }
                if let Some(deps) = self.scratch_store_val_deps.get(&tid) {
                    val_queue.extend(deps.iter().copied());
                }
                if let Some(t_deps) = self.scratch_tensor_deps.get(&tid) {
                    tensor_queue.extend(t_deps.iter().copied());
                }
            }
        }
        false
    }
}

/// Resolve a non-empty set of candidate external tensor IDs to a single distinct
/// non-scratch dense float tensor and its [`OperandFormat`].
///
/// Returns `None` if the set is empty, contains more than one distinct [`TensorId`]
/// (even when every tensor shares the same format, because the decode traffic model
/// bills a single `Q` read and a single `O` write), or if the tensor is a scratch
/// buffer or lacks a dense float format.
fn single_dense_float_tensor_format(
    tensors: &[seismic_loop_ir::TensorDecl],
    candidates: impl IntoIterator<Item = TensorId>,
) -> Option<(TensorId, OperandFormat)> {
    let mut resolved: Option<(TensorId, OperandFormat)> = None;
    for tid in candidates {
        let (fmt, role) = dense_float_format_for_tensor(tensors, tid)?;
        if role == seismic_loop_ir::TensorRole::Scratch {
            return None;
        }
        match &resolved {
            None => resolved = Some((tid, fmt)),
            Some((prev_tid, _)) if *prev_tid == tid => {}
            Some(_) => return None,
        }
    }
    resolved
}

/// Derive physical `Q` and `O` activation formats purely by order-independent
/// LoopIR dataflow from a lowered `SplitKvReduce` statement:
/// - `Q`: external float-decoded tensor(s) feeding `fast_dot.qh_tensor` (when
///   `register_loops` is present) or multiplied with a purely-`K`-derived value
///   inside `split_token_axis` (when `register_loops` is absent). Head-indexed
///   loads separate per-head `Q` from broadcast 1D norm/rotary parameter tables.
/// - `O`: external non-scratch tensor(s) written in `epilogue_stmts` whose
///   stored value dataflow-depends on `meta.acc_tensor`.
///
/// Fails closed (`None`) whenever either `Q` or `O` cannot be uniquely identified
/// or has conflicting candidate formats (zero priority ladders or walk-order picks).
fn derive_decode_activation_formats(
    lowered_stmts: &[(seismic_loop_ir::StmtId, seismic_loop_ir::Stmt)],
    tensors: &[seismic_loop_ir::TensorDecl],
    meta: &seismic_loop_ir::compute::to_loop_ir::LoweredOnlineSoftmaxMeta,
    k_tensor: TensorId,
    v_tensor: TensorId,
) -> Option<DecodeActivationFormats> {
    use std::collections::{HashMap, HashSet};

    let excluded = [k_tensor, v_tensor, meta.m_tensor, meta.l_tensor, meta.acc_tensor];
    let mut head_axes = vec![meta.outer0_axis, meta.outer1_axis];
    if let Some(reg_loops) = meta.register_loops.as_ref() {
        head_axes.push(reg_loops.g_axis);
    }

    // --- 1. Derive O from epilogue stores/repacks whose value depends on `meta.acc_tensor` ---
    let epi_stmts: Vec<&seismic_loop_ir::Stmt> = meta
        .epilogue_stmts
        .iter()
        .filter_map(|&sid| find_loop_ir_stmt(lowered_stmts, sid))
        .collect();
    let epi_df = LoopIrDataflow::build(&epi_stmts, tensors, &head_axes, None);
    let mut o_targets: HashSet<TensorId> = HashSet::new();
    for (dst_tid, val_deps) in &epi_df.external_stores {
        if !excluded.contains(dst_tid) && epi_df.reaches_tensor(val_deps, &[], meta.acc_tensor) {
            o_targets.insert(*dst_tid);
        }
    }
    for &(dst_tid, src_tid) in &epi_df.external_repacks {
        if !excluded.contains(&dst_tid) && epi_df.reaches_tensor(&[], &[src_tid], meta.acc_tensor) {
            o_targets.insert(dst_tid);
        }
    }
    let (_, o_format) = single_dense_float_tensor_format(tensors, o_targets)?;

    // --- 2. Derive Q by backward dataflow from `fast_dot.qh_tensor` or `Q * K` dot products ---
    let partial_stmts: Vec<&seismic_loop_ir::Stmt> = meta
        .partial_stmts
        .iter()
        .filter_map(|&sid| find_loop_ir_stmt(lowered_stmts, sid))
        .collect();
    let partial_df = LoopIrDataflow::build(
        &partial_stmts,
        tensors,
        &head_axes,
        Some(meta.split_token_axis),
    );
    let mut raw_q_sources: HashMap<TensorId, bool> = HashMap::new();
    if let Some(reg_loops) = meta.register_loops.as_ref() {
        raw_q_sources = partial_df.backward_external_sources(&[], &[reg_loops.fast_dot.qh_tensor]);
    } else {
        for (lhs_vals, rhs_vals) in &partial_df.tok_mul_pairs {
            let lhs_src = partial_df.backward_external_sources(lhs_vals, &[]);
            let rhs_src = partial_df.backward_external_sources(rhs_vals, &[]);
            let lhs_pure_k = lhs_src.len() == 1 && lhs_src.contains_key(&k_tensor);
            let rhs_pure_k = rhs_src.len() == 1 && rhs_src.contains_key(&k_tensor);
            if lhs_pure_k
                && !rhs_src.is_empty()
                && !rhs_src.contains_key(&k_tensor)
                && !rhs_src.contains_key(&v_tensor)
            {
                for (tid, hi) in rhs_src {
                    raw_q_sources
                        .entry(tid)
                        .and_modify(|prev| *prev |= hi)
                        .or_insert(hi);
                }
            } else if rhs_pure_k
                && !lhs_src.is_empty()
                && !lhs_src.contains_key(&k_tensor)
                && !lhs_src.contains_key(&v_tensor)
            {
                for (tid, hi) in lhs_src {
                    raw_q_sources
                        .entry(tid)
                        .and_modify(|prev| *prev |= hi)
                        .or_insert(hi);
                }
            }
        }
    }
    if raw_q_sources.contains_key(&k_tensor) || raw_q_sources.contains_key(&v_tensor) {
        return None;
    }
    let is_float_tensor = |tid: TensorId| -> bool {
        tensors
            .iter()
            .find(|t| t.id == tid)
            .is_some_and(|t| t.view.decoded_dtype.is_float())
    };
    let float_q_sources: Vec<(TensorId, bool)> = raw_q_sources
        .into_iter()
        .filter(|(tid, _)| !excluded.contains(tid) && is_float_tensor(*tid))
        .collect();
    let head_indexed_q: Vec<TensorId> = float_q_sources
        .iter()
        .filter_map(|&(tid, hi)| hi.then_some(tid))
        .collect();
    let chosen_q: Vec<TensorId> = if !head_indexed_q.is_empty() {
        head_indexed_q
    } else {
        float_q_sources.into_iter().map(|(tid, _)| tid).collect()
    };
    let (_, q_format) = single_dense_float_tensor_format(tensors, chosen_q)?;

    Some(DecodeActivationFormats { q_format, o_format })
}

impl DecodeLoweringEvidence {
    /// Lower the `SplitKvReduce` statement once to LoopIR (`split_count: 2` shares
    /// the exact partial/merge body structure across all `split_count > 1`) and derive:
    /// 1. `RegisterSplitScratch` counts from `meta.register_loops`.
    /// 2. Sealed [`CanonicalMergeEpilogueAccess`] from [`verify_canonical_decode_merge_epilogue`]
    ///    on the actual lowered `epilogue_g_for_stmt` body.
    /// 3. Actual physical `Q` and `O` [`OperandFormat`]s by exact order-independent LoopIR
    ///    dataflow from `lowered.program` (independent of `K`/`V` cache codecs).
    pub fn inspect_statement(
        program: &seismic_loop_ir::compute::Computation,
        stmt_id: seismic_loop_ir::StmtId,
        homomorphism: seismic_loop_ir::compute::SoftmaxHomomorphism,
        has_sink: bool,
        k_tensor: TensorId,
        v_tensor: TensorId,
    ) -> Result<Self, String> {
        use seismic_loop_ir::compute::to_loop_ir::{
            lower_computation_to_loop_ir_with_plan, LoweringPlan, ReduceLoweringDecision,
            StatementLoweringDecision,
        };
        use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};

        let origin = SourceOrigin {
            entry_instance: EntryInstanceId(program.source_hash),
            stmt_id,
        };
        let witness = DecodeLoweringWitness {
            source_origin: origin,
            k_tensor,
            v_tensor,
        };
        let mut plan = LoweringPlan::default();
        plan.decisions.insert(
            origin,
            StatementLoweringDecision::Reduce(ReduceLoweringDecision::SplitKvReduce {
                split_count: 2,
                homomorphism,
                has_sink,
            }),
        );
        let lowered = lower_computation_to_loop_ir_with_plan(program, origin.entry_instance, &plan)
            .map_err(|error| format!("split decode inspection for {origin:?}: {error:?}"))?;

        let Some(meta) = lowered
            .planned_online_softmax
            .iter()
            .find(|meta| meta.source_origin == origin)
        else {
            return Ok(Self {
                witness,
                register_scratch: None,
                canonical_epilogue: None,
                aux_prologue_smem: None,
                prologue_barriers_per_head: None,
                activations: None,
            });
        };

        let register_scratch = meta.register_loops.as_ref().map(RegisterSplitScratch::from);
        let aux_prologue_smem = meta.register_loops.as_ref().and_then(|reg_loops| {
            if reg_loops.prologue_scratches.is_empty() {
                return Some((0, 0));
            }
            let pro_g_body = find_loop_ir_for_body(
                &lowered.program.body.stmts,
                reg_loops.prologue_g_for_stmt,
            )?;
            let pro_tids: Vec<TensorId> = reg_loops
                .prologue_scratches
                .iter()
                .map(|&(tid, _)| tid)
                .collect();
            verify_aux_smem_block_traffic(
                pro_g_body,
                &pro_tids,
                &lowered.program.tensors,
            )
        });
        let empty_present = std::collections::BTreeMap::new();
        let default_facts = crate::planning::ValEquiv::default();
        let prologue_barriers_per_head = meta.register_loops.as_ref().and_then(|reg_loops| {
            crate::estimate_register_split_prologue_barriers(
                &lowered.program,
                reg_loops.prologue_g_for_stmt,
                32,
                32,
                &empty_present,
                &default_facts,
            )
        });
        let canonical_epilogue = meta.register_loops.as_ref().and_then(|reg_loops| {
            let epi_g_body = find_loop_ir_for_body(
                &lowered.program.body.stmts,
                reg_loops.epilogue_g_for_stmt,
            )?;
            verify_canonical_decode_merge_epilogue_with_tensors(
                epi_g_body,
                meta.m_tensor,
                meta.l_tensor,
                meta.acc_tensor,
                &meta.w_extent,
                &lowered.program.tensors,
                &reg_loops.epilogue_local_scratches,
            )
        });
        let activations = derive_decode_activation_formats(
            &lowered.program.body.stmts,
            &lowered.program.tensors,
            meta,
            k_tensor,
            v_tensor,
        );

        Ok(Self {
            witness,
            register_scratch,
            canonical_epilogue,
            aux_prologue_smem,
            prologue_barriers_per_head,
            activations,
        })
    }
}

/// Verify exact `(read_bytes, write_bytes)` issued to `aux_tensors` inside a
/// lowered LoopIR block (e.g. `prologue_g_for_stmt` for `prepare_head` / RoPE
/// scratches). Fails closed (`None`) on symbolic loop bounds, `While`,
/// `Atomic`, `Repack`, or asymmetric `If` branches touching `aux_tensors`.
fn verify_aux_smem_block_traffic(
    block: &seismic_loop_ir::Block,
    aux_tensors: &[TensorId],
    tensors: &[seismic_loop_ir::TensorDecl],
) -> Option<(u64, u64)> {
    use seismic_loop_ir::Stmt;
    let aux_bytes = |tid: TensorId| -> Option<u64> {
        if !aux_tensors.contains(&tid) {
            return None;
        }
        let decl = tensors.iter().find(|d| d.id == tid)?;
        Some(u64::from(super::contract_map::dtype_bytes(
            decl.view.decoded_dtype,
        )))
    };
    let eval_const = |sym: &SymExpr| -> Option<u64> {
        match sym.simplify() {
            SymExpr::Const(n) => u64::try_from(n).ok(),
            _ => None,
        }
    };
    fn walk(
        block: &seismic_loop_ir::Block,
        aux_bytes: &dyn Fn(TensorId) -> Option<u64>,
        eval_const: &dyn Fn(&SymExpr) -> Option<u64>,
    ) -> Option<(u64, u64)> {
        let mut reads = 0u64;
        let mut writes = 0u64;
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { .. } | Stmt::DivRem { .. } => {}
                Stmt::Load { tensor, .. } => {
                    if let Some(b) = aux_bytes(*tensor) {
                        reads = reads.checked_add(b)?;
                    }
                }
                Stmt::Store { tensor, .. } => {
                    if let Some(b) = aux_bytes(*tensor) {
                        writes = writes.checked_add(b)?;
                    }
                }
                Stmt::For {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    let (br, bw) = walk(body, aux_bytes, eval_const)?;
                    if br > 0 || bw > 0 {
                        let s = eval_const(start)?;
                        let e = eval_const(end)?;
                        let st = eval_const(step)?;
                        if st == 0 {
                            return None;
                        }
                        let trips = if e <= s { 0 } else { (e - s).div_ceil(st) };
                        reads = reads.checked_add(br.checked_mul(trips)?)?;
                        writes = writes.checked_add(bw.checked_mul(trips)?)?;
                    }
                }
                Stmt::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    let (tr, tw) = walk(then_block, aux_bytes, eval_const)?;
                    let (er, ew) = walk(else_block, aux_bytes, eval_const)?;
                    if tr != er || tw != ew {
                        return None;
                    }
                    reads = reads.checked_add(tr)?;
                    writes = writes.checked_add(tw)?;
                }
                Stmt::While { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => return None,
            }
        }
        Some((reads, writes))
    }
    walk(block, &aux_bytes, &eval_const)
}

/// Verified SMEM read counts for a canonical register-split Merge epilogue
/// (`epi_g_body` in `lower_split_kv_decode_merge`), certifying zero extra
/// barriers, zero extra tensor/scratch loads, and exact `adm_m`/`adm_l`/`adm_acc`
/// SMEM read multiplicity.
///
/// Sealed: fields are private so this witness can ONLY be constructed by
/// [`verify_canonical_decode_merge_epilogue`] inspecting a real lowered LoopIR
/// epilogue block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CanonicalMergeEpilogueAccess {
    /// Scalar SMEM reads from `adm_m`/`adm_l` per lane outside the `0..W` loop.
    scalar_ml_reads_per_lane: u32,
    /// SMEM reads from `adm_m`/`adm_l` per `W` element inside the `0..W` loop.
    element_ml_reads: u32,
    /// SMEM reads from `adm_acc` per `W` element inside the `0..W` loop.
    element_acc_reads: u32,
    /// True when exactness relies on the online-softmax non-empty guard `ok = (l > 0.0)`
    /// taking its `then` branch (which is identically true for every non-empty `Exp`/`Exp2`
    /// reduction where `kv_seq_len >= 1`).
    requires_nonempty_ok: bool,
    /// Global input bytes read per `(row, kv, g)` head outside the `0..W` loop
    /// (e.g. `sinks[kv, g]`), zero extra SMEM / barriers.
    scalar_global_read_bytes: u64,
    /// Global input bytes read per `W` element inside the `0..W` loop
    /// (e.g. interleaved output gate `q[row, kv, g, W + c]` or separate `gate`),
    /// zero extra SMEM / barriers.
    element_global_read_bytes: u64,
    /// Auxiliary epilogue SMEM read bytes per `W` element across `epilogue_local_scratches`.
    element_aux_smem_read_bytes: u64,
    /// Auxiliary epilogue SMEM write bytes per `W` element across `epilogue_local_scratches`.
    element_aux_smem_write_bytes: u64,
    /// Extra workgroup barriers emitted inside `epi_g_body` between sequential
    /// `0..W` parallel loops sharing `epilogue_local_scratches` (`0` when no
    /// auxiliary epilogue scratch is written and subsequently read).
    extra_barriers: u64,
}

impl CanonicalMergeEpilogueAccess {
    /// Scalar SMEM reads from `adm_m`/`adm_l` per lane outside the `0..W` loop.
    pub const fn scalar_ml_reads_per_lane(&self) -> u32 {
        self.scalar_ml_reads_per_lane
    }

    /// SMEM reads from `adm_m`/`adm_l` per `W` element inside the `0..W` loop.
    pub const fn element_ml_reads(&self) -> u32 {
        self.element_ml_reads
    }

    /// SMEM reads from `adm_acc` per `W` element inside the `0..W` loop.
    pub const fn element_acc_reads(&self) -> u32 {
        self.element_acc_reads
    }

    /// True iff exactness requires the non-empty reduction guard `ok = (l > 0.0)` to hold.
    pub const fn requires_nonempty_ok(&self) -> bool {
        self.requires_nonempty_ok
    }
}

/// Verify that a lowered LoopIR Merge epilogue body (`epi_g_body`) is a pure
/// canonical normalization + store over `0..w_extent` reading ONLY `(m, l, acc)`
/// from SMEM with zero extra barriers, zero extra tensor loads (e.g. `sinks`,
/// `gate`, `selected_rows`), and zero auxiliary scratch stores.
///
/// Exact branch-count discipline: for a general `Stmt::If`, both branches must
/// issue identical SMEM read and store counts (asymmetric branches fail closed).
/// The sole proven exception is the online-softmax non-empty guard `ok = (l > 0.0)`
/// with a pure-expression `else` branch (0 memory accesses), which is identically
/// `true` on every non-empty Split-KV reduction (`l >= 1.0 > 0.0`).
///
/// Returns `None` (fail closed to `WORKGROUP_TRAFFIC` / `BARRIER_COUNT`) on any
/// non-canonical statement, loop, asymmetric branch, or external memory access.
pub fn verify_canonical_decode_merge_epilogue(
    epi_g_body: &seismic_loop_ir::Block,
    m_tensor: TensorId,
    l_tensor: TensorId,
    acc_tensor: TensorId,
    w_extent: &SymExpr,
) -> Option<CanonicalMergeEpilogueAccess> {
    verify_canonical_decode_merge_epilogue_with_tensors(
        epi_g_body,
        m_tensor,
        l_tensor,
        acc_tensor,
        w_extent,
        &[],
        &[],
    )
}

/// Like [`verify_canonical_decode_merge_epilogue`], additionally accepting
/// read-only global [`seismic_loop_ir::TensorRole::Input`] loads (e.g.
/// interleaved attention output gate `q[row, kv, g, W + c]` or `gate`/`sinks`)
/// declared in `tensors` and auxiliary epilogue SMEM scratches declared in
/// `aux_epi_tensors` (`RegisterDecodeLoops::epilogue_local_scratches`).
/// Accounts for exact SMEM read/write bytes, inter-loop workgroup barriers,
/// and global read bytes. Any unrecognized scratch or non-canonical loop still
/// fails closed with `None`.
pub fn verify_canonical_decode_merge_epilogue_with_tensors(
    epi_g_body: &seismic_loop_ir::Block,
    m_tensor: TensorId,
    l_tensor: TensorId,
    acc_tensor: TensorId,
    w_extent: &SymExpr,
    tensors: &[seismic_loop_ir::TensorDecl],
    aux_epi_tensors: &[TensorId],
) -> Option<CanonicalMergeEpilogueAccess> {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureBinaryOp, PureExpr, Stmt, TensorRole, ValId};
    use std::collections::HashSet;

    let aux_set: HashSet<TensorId> = aux_epi_tensors.iter().copied().collect();
    let tensor_elem_bytes = |tid: TensorId| -> Option<u64> {
        let decl = tensors.iter().find(|d| d.id == tid)?;
        Some(u64::from(super::contract_map::dtype_bytes(
            decl.view.decoded_dtype,
        )))
    };
    let global_input_bytes = |tid: TensorId| -> Option<u64> {
        let decl = tensors.iter().find(|d| d.id == tid)?;
        if decl.role != TensorRole::Input {
            return None;
        }
        Some(u64::from(super::contract_map::dtype_bytes(
            decl.view.decoded_dtype,
        )))
    };
    let aux_smem_bytes = |tid: TensorId| -> Option<u64> {
        if !aux_set.contains(&tid) {
            return None;
        }
        tensor_elem_bytes(tid)
    };

    fn is_l_gt_zero(expr: &PureExpr, l_vals: &HashSet<ValId>) -> bool {
        matches!(
            expr,
            PureExpr::Binary {
                op: PureBinaryOp::Gt,
                lhs,
                rhs,
                ..
            } if matches!(lhs.as_ref(), PureExpr::Val(v) if l_vals.contains(v))
                && matches!(rhs.as_ref(), PureExpr::Const(ReferenceScalar::F32(bits)) if f32::from_bits(*bits) == 0.0)
        )
    }

    fn is_nonempty_ok_cond(
        cond: &PureExpr,
        l_vals: &HashSet<ValId>,
        ok_vals: &HashSet<ValId>,
    ) -> bool {
        matches!(cond, PureExpr::Val(v) if ok_vals.contains(v)) || is_l_gt_zero(cond, l_vals)
    }

    #[derive(Default, Clone, Copy, PartialEq, Eq)]
    struct InnerLoopStats {
        ml_reads: u32,
        acc_reads: u32,
        ext_stores: u32,
        glob_reads: u64,
        aux_reads: u64,
        aux_writes: u64,
    }

    impl InnerLoopStats {
        fn checked_add(self, other: Self) -> Option<Self> {
            Some(Self {
                ml_reads: self.ml_reads.checked_add(other.ml_reads)?,
                acc_reads: self.acc_reads.checked_add(other.acc_reads)?,
                ext_stores: self.ext_stores.checked_add(other.ext_stores)?,
                glob_reads: self.glob_reads.checked_add(other.glob_reads)?,
                aux_reads: self.aux_reads.checked_add(other.aux_reads)?,
                aux_writes: self.aux_writes.checked_add(other.aux_writes)?,
            })
        }
        fn is_zero(self) -> bool {
            self == Self::default()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_inner_w_block(
        block: &seismic_loop_ir::Block,
        m_tensor: TensorId,
        l_tensor: TensorId,
        acc_tensor: TensorId,
        global_input_bytes: &dyn Fn(TensorId) -> Option<u64>,
        aux_smem_bytes: &dyn Fn(TensorId) -> Option<u64>,
        l_vals: &HashSet<ValId>,
        ok_vals: &HashSet<ValId>,
        requires_nonempty_ok: &mut bool,
    ) -> Option<InnerLoopStats> {
        let mut s = InnerLoopStats::default();
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { .. } | Stmt::DivRem { .. } => {}
                Stmt::Load { tensor, .. } => {
                    if *tensor == m_tensor || *tensor == l_tensor {
                        s.ml_reads = s.ml_reads.checked_add(1)?;
                    } else if *tensor == acc_tensor {
                        s.acc_reads = s.acc_reads.checked_add(1)?;
                    } else if let Some(b) = aux_smem_bytes(*tensor) {
                        s.aux_reads = s.aux_reads.checked_add(b)?;
                    } else if let Some(b) = global_input_bytes(*tensor) {
                        s.glob_reads = s.glob_reads.checked_add(b)?;
                    } else {
                        return None;
                    }
                }
                Stmt::Store { tensor, .. } => {
                    if *tensor == m_tensor || *tensor == l_tensor || *tensor == acc_tensor {
                        return None;
                    }
                    if let Some(b) = aux_smem_bytes(*tensor) {
                        s.aux_writes = s.aux_writes.checked_add(b)?;
                    } else {
                        s.ext_stores = s.ext_stores.checked_add(1)?;
                    }
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    ..
                } => {
                    let t = scan_inner_w_block(
                        then_block,
                        m_tensor,
                        l_tensor,
                        acc_tensor,
                        global_input_bytes,
                        aux_smem_bytes,
                        l_vals,
                        ok_vals,
                        requires_nonempty_ok,
                    )?;
                    let e = scan_inner_w_block(
                        else_block,
                        m_tensor,
                        l_tensor,
                        acc_tensor,
                        global_input_bytes,
                        aux_smem_bytes,
                        l_vals,
                        ok_vals,
                        requires_nonempty_ok,
                    )?;
                    if t == e {
                        s = s.checked_add(t)?;
                    } else if is_nonempty_ok_cond(cond, l_vals, ok_vals) && e.is_zero() {
                        *requires_nonempty_ok = true;
                        s = s.checked_add(t)?;
                    } else {
                        return None;
                    }
                }
                Stmt::For { .. }
                | Stmt::While { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => return None,
            }
        }
        Some(s)
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_outer_block(
        block: &seismic_loop_ir::Block,
        m_tensor: TensorId,
        l_tensor: TensorId,
        acc_tensor: TensorId,
        global_input_bytes: &dyn Fn(TensorId) -> Option<u64>,
        aux_smem_bytes: &dyn Fn(TensorId) -> Option<u64>,
        w_norm: &SymExpr,
        l_vals: &mut HashSet<ValId>,
        ok_vals: &mut HashSet<ValId>,
        seen_w_loops: &mut u32,
        w_stats: &mut InnerLoopStats,
        aux_writer_loops: &mut u64,
        requires_nonempty_ok: &mut bool,
    ) -> Option<(u32, u64)> {
        let mut scalar_ml = 0u32;
        let mut scalar_glob = 0u64;
        for (_, stmt) in &block.stmts {
            match stmt {
                Stmt::Let { dst, expr, .. } => {
                    if is_l_gt_zero(expr, l_vals) {
                        ok_vals.insert(*dst);
                    }
                }
                Stmt::DivRem { .. } => {}
                Stmt::Load { dst, tensor, .. } => {
                    if *tensor == m_tensor || *tensor == l_tensor {
                        if *tensor == l_tensor {
                            l_vals.insert(*dst);
                        }
                        scalar_ml = scalar_ml.checked_add(1)?;
                    } else {
                        // Outer scalar global loads (e.g. `sinks[kv, g]`) alter the
                        // softmax merge math and must fail closed instead of being
                        // priced as a plain canonical epilogue.
                        return None;
                    }
                }
                Stmt::If {
                    cond,
                    then_block,
                    else_block,
                    ..
                } => {
                    // Reject control-flow-guarded inner loops; require exact branch
                    // parity (or proven non-empty `ok = l > 0.0` with pure `else`).
                    let mut t_loops = 0u32;
                    let mut e_loops = 0u32;
                    let mut t_stats = InnerLoopStats::default();
                    let mut e_stats = InnerLoopStats::default();
                    let mut t_aux_w = 0u64;
                    let mut e_aux_w = 0u64;
                    let mut t_l_vals = l_vals.clone();
                    let mut t_ok_vals = ok_vals.clone();
                    let mut e_l_vals = l_vals.clone();
                    let mut e_ok_vals = ok_vals.clone();
                    let (t_s, t_sg) = scan_outer_block(
                        then_block,
                        m_tensor,
                        l_tensor,
                        acc_tensor,
                        global_input_bytes,
                        aux_smem_bytes,
                        w_norm,
                        &mut t_l_vals,
                        &mut t_ok_vals,
                        &mut t_loops,
                        &mut t_stats,
                        &mut t_aux_w,
                        requires_nonempty_ok,
                    )?;
                    let (e_s, e_sg) = scan_outer_block(
                        else_block,
                        m_tensor,
                        l_tensor,
                        acc_tensor,
                        global_input_bytes,
                        aux_smem_bytes,
                        w_norm,
                        &mut e_l_vals,
                        &mut e_ok_vals,
                        &mut e_loops,
                        &mut e_stats,
                        &mut e_aux_w,
                        requires_nonempty_ok,
                    )?;
                    if t_loops > 0 || e_loops > 0 {
                        return None;
                    }
                    if t_s == e_s && t_sg == e_sg {
                        scalar_ml = scalar_ml.checked_add(t_s)?;
                        scalar_glob = scalar_glob.checked_add(t_sg)?;
                    } else if is_nonempty_ok_cond(cond, l_vals, ok_vals) && e_s == 0 && e_sg == 0 {
                        *requires_nonempty_ok = true;
                        scalar_ml = scalar_ml.checked_add(t_s)?;
                        scalar_glob = scalar_glob.checked_add(t_sg)?;
                    } else {
                        return None;
                    }
                }
                Stmt::For {
                    parallel: true,
                    start,
                    end,
                    step,
                    carries,
                    body,
                    ..
                } if carries.is_empty()
                    && start.simplify() == SymExpr::Const(0)
                    && step.simplify() == SymExpr::Const(1)
                    && end.simplify() == *w_norm =>
                {
                    let loop_stats = scan_inner_w_block(
                        body,
                        m_tensor,
                        l_tensor,
                        acc_tensor,
                        global_input_bytes,
                        aux_smem_bytes,
                        l_vals,
                        ok_vals,
                        requires_nonempty_ok,
                    )?;
                    if loop_stats.aux_writes > 0 {
                        *aux_writer_loops = aux_writer_loops.checked_add(1)?;
                    }
                    *w_stats = w_stats.checked_add(loop_stats)?;
                    *seen_w_loops = seen_w_loops.checked_add(1)?;
                }
                Stmt::For { .. }
                | Stmt::Store { .. }
                | Stmt::While { .. }
                | Stmt::Atomic { .. }
                | Stmt::Repack { .. }
                | Stmt::Check { .. }
                | Stmt::Return { .. } => return None,
            }
        }
        Some((scalar_ml, scalar_glob))
    }

    let w_norm = w_extent.simplify();
    let mut l_vals = HashSet::new();
    let mut ok_vals = HashSet::new();
    let mut seen_w_loops = 0u32;
    let mut w_stats = InnerLoopStats::default();
    let mut aux_writer_loops = 0u64;
    let mut requires_nonempty_ok = false;
    let (scalar_ml_reads_per_lane, scalar_global_read_bytes) = scan_outer_block(
        epi_g_body,
        m_tensor,
        l_tensor,
        acc_tensor,
        &global_input_bytes,
        &aux_smem_bytes,
        &w_norm,
        &mut l_vals,
        &mut ok_vals,
        &mut seen_w_loops,
        &mut w_stats,
        &mut aux_writer_loops,
        &mut requires_nonempty_ok,
    )?;
    if seen_w_loops == 0 || w_stats.acc_reads == 0 || w_stats.ext_stores == 0 {
        return None;
    }
    Some(CanonicalMergeEpilogueAccess {
        scalar_ml_reads_per_lane,
        element_ml_reads: w_stats.ml_reads,
        element_acc_reads: w_stats.acc_reads,
        requires_nonempty_ok,
        scalar_global_read_bytes,
        element_global_read_bytes: w_stats.glob_reads,
        element_aux_smem_read_bytes: w_stats.aux_reads,
        element_aux_smem_write_bytes: w_stats.aux_writes,
        extra_barriers: aux_writer_loops,
    })
}

fn select_kv_plane_plans(
    format: &OperandFormat,
    head_dim: Option<u64>,
    proven_seq_len: Option<u64>,
    sg_width: u32,
    channel_independent: bool,
    plane_ctx: &PlaneSynthesisContext,
) -> Result<(Vec<SelectedPlanePlan>, StagingMode), String> {
    // An empty reduction still emits the output epilogue. Its K/V
    // loop never runs, so no load width or alignment is required.
    // A symbolic zero forecast cannot discharge those requirements.
    let mut primary_staging = StagingMode::SmemTile { align_bytes: 16 };
    if proven_seq_len == Some(0) {
        return Ok((Vec::new(), primary_staging));
    }
    let recipes = synthesize_plane_access_recipes(
        &OperandFamilySpec::KvCache {
            format: format.clone(),
            head_dim,
            seq_len: proven_seq_len,
            subgroup_size: sg_width,
            channel_independent,
        },
        plane_ctx,
    );
    if recipes.is_empty() {
        return Err(format!(
            "synthesize_plane_access_recipes returned zero planes for KV format '{}'",
            format.name()
        ));
    }

    let mut selected = Vec::with_capacity(recipes.len());

    for (idx, recipe) in recipes.iter().enumerate() {
        // Prefer DirectLaneRegister whenever the operand recipe proves lane-independent decode!
        let plan = recipe
            .select_plan(Some(StagingMode::DirectLaneRegister))
            .or_else(|| {
                if idx > 0 {
                    recipe.select_plan(Some(StagingMode::SubgroupBroadcast))
                } else {
                    recipe
                        .vector_candidates
                        .iter()
                        .find(|c| matches!(c.staging, StagingMode::SmemTile { .. }))
                        .and_then(|c| recipe.select_plan(Some(c.staging)))
                }
            })
            .or_else(|| recipe.select_plan(None))
            .ok_or_else(|| {
                format!(
                    "no legal vector candidate for KV format '{}' plane {idx}",
                    format.name()
                )
            })?;

        if idx == 0 {
            primary_staging = plan.selected_candidate.staging;
        }
        selected.push(plan);
    }

    Ok((selected, primary_staging))
}

struct BuiltDecodeCandidate {
    config: DecodeAttentionConfig,
    spec: PhysicalCandidateSpec,
    partial_bytes: u64,
    partial_global_bytes: u64,
    merge_global_bytes: u64,
    eligibility: CandidateEligibility,
    partial: LaunchScratch,
    merge: LaunchScratch,
    selected_planes: Vec<SelectedPlanePlan>,
    obligations: Vec<ProofObligation>,
    bind_reqs: Vec<TensorBindRequirement>,
}

/// Distinct rows are not necessarily disjoint KV runs. Bound possible
/// overlap by the longest row unless nested visibility proves the union.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeVisits {
    rows: u32,
    pub(crate) longest: u64,
    issued: u64,
    nested: bool,
    all_rows_nonempty: bool,
    cached_lookup_entries: u64,
}

impl DecodeVisits {
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    pub const fn longest(&self) -> u64 {
        self.longest
    }

    pub const fn issued(&self) -> u64 {
        self.issued
    }

    pub const fn all_rows_nonempty(&self) -> bool {
        self.all_rows_nonempty
    }

    pub fn observed(
        rows: u32,
        history: &seismic_measure::pricing::HistoryTraversal,
    ) -> Option<Self> {
        use seismic_measure::pricing::HistoryTraversal::*;
        let count = u64::from(rows);
        match history {
            Uniform(n) => Some(Self::uniform(rows, u64::from(*n))),
            Causal { last_row } => {
                let longest = u64::from(*last_row);
                let preceding = count.checked_sub(1)?;
                let first = longest.checked_sub(preceding)?;
                let issued = first * count + preceding * count / 2;
                Some(Self {
                    rows,
                    longest,
                    issued,
                    nested: true,
                    all_rows_nonempty: first >= 1,
                    cached_lookup_entries: 0,
                })
            }
            PerRow(_) | Segmented { .. } => {
                let mut longest = 0;
                let mut issued = 0;
                let mut all_rows_nonempty = rows > 0;
                for i in 0..rows {
                    let tokens = u64::from(history.at(i as usize, rows as usize)?);
                    longest = longest.max(tokens);
                    issued += tokens;
                    all_rows_nonempty &= tokens >= 1;
                }
                let cached_lookup_entries = match history {
                    Segmented { cached, .. } => cached.iter().map(|s| s.len() as u64).sum(),
                    _ => 0,
                };
                Some(Self {
                    rows,
                    longest,
                    issued,
                    nested: matches!(history, Segmented { nested: true, .. }),
                    all_rows_nonempty,
                    cached_lookup_entries,
                })
            }
        }
    }

    fn uniform(rows: u32, longest: u64) -> Self {
        Self {
            rows,
            longest,
            issued: u64::from(rows) * longest,
            nested: false,
            all_rows_nonempty: rows > 0 && longest >= 1,
            cached_lookup_entries: 0,
        }
    }

    /// Unproven ranking-only uniform traffic estimate when no traversal was
    /// observed and the KV domain is not statically proven uniform. Never
    /// certifies `all_rows_nonempty`.
    fn unproven_ranking_estimate(rows: u32, longest: u64) -> Self {
        Self {
            rows,
            longest,
            issued: u64::from(rows) * longest,
            nested: false,
            all_rows_nonempty: false,
            cached_lookup_entries: 0,
        }
    }

    /// Initial stream, guaranteed replays, possible cross-query overlap.
    fn traffic(self, passes: u64, bytes: u64) -> Option<(u64, u64, u64)> {
        let initial = if self.nested { self.longest } else { self.issued };
        let repeated = self.issued.checked_mul(passes)?.checked_sub(initial)?;
        Some((initial.checked_mul(bytes)?, repeated.checked_mul(bytes)?,
            initial.checked_sub(self.longest)?.checked_mul(bytes)?))
    }
}

/// Typed provenance of per-row KV traversal counts for decode attention.
///
/// Separates three distinct epistemic states so malformed/mismatched observations
/// can never silently degrade into fabricated uniform visits and unproven upper
/// bounds can never certify `requires_nonempty_ok`:
/// - `Observed(DecodeVisits)`: actual per-row traversal validated from a
///   `HistoryTraversal` against `batch_m` and any statically proven `kv_seq_len`.
/// - `ProvenUniform(DecodeVisits)`: statically proven uniform KV length across
///   all rows (from a row-independent exact iteration domain).
/// - `Unobserved`: no traversal was observed and the iteration domain is not
///   statically proven uniform. Never proves `all_rows_nonempty`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeVisitProvenance {
    Observed(DecodeVisits),
    ProvenUniform(DecodeVisits),
    Unobserved,
}

impl DecodeVisitProvenance {
    /// Validate an observed `HistoryTraversal` against `rows` (`batch_m`) and
    /// any statically proven exact uniform `proven_kv_seq_len`. Fails closed
    /// with `Err` on malformed traversals or any mismatch (never drops to
    /// `Unobserved` or synthesizes uniform visits).
    pub fn from_observed(
        rows: u32,
        history: &seismic_measure::pricing::HistoryTraversal,
        proven_kv_seq_len: Option<u64>,
    ) -> Result<Self, String> {
        if rows == 0 {
            return Err("observed decode history requires positive batch_m".to_string());
        }
        let visits = DecodeVisits::observed(rows, history).ok_or_else(|| {
            format!("malformed or row-mismatched decode history traversal for batch_m={rows}: {history:?}")
        })?;
        if let Some(exact_len) = proven_kv_seq_len {
            let expected_issued = u64::from(rows)
                .checked_mul(exact_len)
                .ok_or_else(|| "proven uniform KV token count overflow".to_string())?;
            if visits.longest != exact_len || visits.issued != expected_issued {
                return Err(format!(
                    "observed decode history {history:?} (longest={}, issued={}) disagrees with statically proven uniform kv_seq_len={exact_len} across batch_m={rows} (expected issued={expected_issued})",
                    visits.longest, visits.issued
                ));
            }
        }
        Ok(Self::Observed(visits))
    }

    /// Construct proven-uniform visits for a statically proven uniform KV length.
    pub fn proven_uniform(rows: u32, exact_len: u64) -> Result<Self, String> {
        if rows == 0 {
            return Err("proven uniform decode visits require positive batch_m".to_string());
        }
        Ok(Self::ProvenUniform(DecodeVisits::uniform(rows, exact_len)))
    }

    /// Derive `ProvenUniform` iff `problem.kv_seq_len` is statically `Exact(n)`
    /// and `problem.batch_m` has a positive `u32` priced value; otherwise `Unobserved`.
    pub fn from_problem_proven_uniform(problem: &DecodeAttentionProblem) -> Self {
        match (
            problem.kv_seq_len.extent().exact(),
            problem
                .batch_m
                .priced()
                .and_then(|r| u32::try_from(r).ok())
                .filter(|&r| r > 0),
        ) {
            (Some(exact_len), Some(rows)) => {
                Self::ProvenUniform(DecodeVisits::uniform(rows, exact_len))
            }
            _ => Self::Unobserved,
        }
    }

    /// Longest observed per-row KV length, when `Observed`.
    pub const fn observed_longest(&self) -> Option<u64> {
        match self {
            Self::Observed(v) => Some(v.longest),
            Self::ProvenUniform(_) | Self::Unobserved => None,
        }
    }

    /// True iff every row in the batch is proven to attend at least 1 KV token.
    /// Strictly `false` for `Unobserved` (never inferred from a priced upper bound).
    pub const fn proves_all_rows_nonempty(&self) -> bool {
        match self {
            Self::Observed(v) | Self::ProvenUniform(v) => v.all_rows_nonempty,
            Self::Unobserved => false,
        }
    }

    fn validate_against_problem(
        self,
        problem: &DecodeAttentionProblem,
        rank_batch_m: u32,
    ) -> Result<(), String> {
        match self {
            Self::Observed(v) => {
                if v.rows != rank_batch_m {
                    return Err(format!(
                        "observed DecodeVisits rows ({}) disagrees with problem batch_m ({rank_batch_m})",
                        v.rows
                    ));
                }
                if let Some(exact_len) = problem.kv_seq_len.extent().exact() {
                    let expected_issued = u64::from(rank_batch_m)
                        .checked_mul(exact_len)
                        .ok_or_else(|| "proven uniform KV token count overflow".to_string())?;
                    if v.longest != exact_len || v.issued != expected_issued {
                        return Err(format!(
                            "observed DecodeVisits (longest={}, issued={}) disagrees with exact problem kv_seq_len={exact_len} for batch_m={rank_batch_m}",
                            v.longest, v.issued
                        ));
                    }
                }
                if let Some(priced_len) = problem.kv_seq_len.priced() {
                    if v.longest != priced_len {
                        return Err(format!(
                            "observed DecodeVisits longest ({}) disagrees with priced problem kv_seq_len ({priced_len})",
                            v.longest
                        ));
                    }
                }
                Ok(())
            }
            Self::ProvenUniform(v) => {
                if v.rows != rank_batch_m {
                    return Err(format!(
                        "ProvenUniform DecodeVisits rows ({}) disagrees with problem batch_m ({rank_batch_m})",
                        v.rows
                    ));
                }
                let Some(exact_len) = problem.kv_seq_len.extent().exact() else {
                    return Err(format!(
                        "ProvenUniform DecodeVisits requires exact problem kv_seq_len, got {:?}",
                        problem.kv_seq_len
                    ));
                };
                let expected_issued = u64::from(rank_batch_m)
                    .checked_mul(exact_len)
                    .ok_or_else(|| "proven uniform KV token count overflow".to_string())?;
                if v.longest != exact_len
                    || v.issued != expected_issued
                    || v.nested
                    || v.all_rows_nonempty != (rank_batch_m > 0 && exact_len >= 1)
                {
                    return Err(format!(
                        "ProvenUniform DecodeVisits ({v:?}) inconsistent with exact problem kv_seq_len={exact_len} and batch_m={rank_batch_m}"
                    ));
                }
                Ok(())
            }
            Self::Unobserved => Ok(()),
        }
    }
}

/// Provenance of `Q`/`O` activation byte widths for decode frontier construction.
///
/// Keeps proven lowering-derived activation formats strictly separated from
/// failed production proofs (which must fail closed without KV-inferred bytes)
/// and standalone uninspected DeviceSpec static-legality callers.
#[derive(Clone, Copy, Debug)]
enum DecodeActivationSource<'a> {
    /// Exact single-tensor `Q` and `O` formats derived from lowered LoopIR dataflow.
    Proven(&'a DecodeActivationFormats),
    /// Production lowering ran, but single-tensor `Q`/`O` proof failed (missing
    /// metadata, multiple/ambiguous `Q` or `O` tensors, or non-dense format).
    /// NEVER infers Q/O bytes from `K`/`V`: marks every launch unresolved (`TRANSFER`)
    /// and returns an unpriced frontier so failed proofs never produce ranked bytes.
    Unproved,
    /// Standalone `propose_decode_attention_frontier_for_device_spec` with no
    /// lowered `Computation` available (static legality / device-spec callers only).
    UninspectedStaticLegality,
}

struct DecodeHardwareContext<'a> {
    visits: DecodeVisitProvenance,
    register_scratch: Option<&'a RegisterSplitScratch>,
    canonical_epilogue: Option<CanonicalMergeEpilogueAccess>,
    aux_prologue_smem: Option<(u64, u64)>,
    prologue_barriers_per_head: Option<EventDemand>,
    activations: DecodeActivationSource<'a>,
    slab_align_bytes: Option<u32>,
    sg_widths: Vec<u32>,
    max_smem_bytes_per_cta: u32,
    max_threads_per_cta: u32,
    device_spec: &'a DeviceSpec,
}

/// Subgroup barrier demand emitted inside `prologue_g_for_stmt` for a
/// single-subgroup (`num_sg == 1`) RegisterSplit Partial launch. Multi-subgroup
/// CTAs (`num_sg > 1`) route prologue `coop_barrier`s to workgroup barriers, so
/// their prologue subgroup demand is `EventDemand::Inapplicable`.
fn decode_partial_prologue_subgroup_barriers(
    num_sg: u32,
    rank_group_heads: u32,
    group_heads_priced: bool,
    prologue_barriers_per_head: Option<EventDemand>,
) -> EventDemand {
    if num_sg != 1 {
        return EventDemand::Inapplicable;
    }
    let Some(per_head) = prologue_barriers_per_head else {
        return EventDemand::Unresolved;
    };
    let repeated = per_head.repeated(u64::from(rank_group_heads));
    if group_heads_priced {
        repeated
    } else {
        match repeated {
            EventDemand::Exact(n) | EventDemand::IfDeviceLocal(n) if n > 0 => {
                EventDemand::Conditional(n)
            }
            other => other,
        }
    }
}

/// Partial splits use consecutive chunks of ceil(T / s) rows. For fixed
/// chunk size c, only ceil(T / c) CTAs have work. This is exactly the
/// first s in the quotient interval. Later s append empty identities,
/// increasing workspace and merge iterations without changing active
/// row ownership. Jump to the next distinct quotient in one division.
///
/// The estimates are not a proof about every execution of symbolic T.
/// Sample its forecast and report the remaining domain as a cut.
/// A device-sized budget on quotient intervals bounds formation even
/// for a very long history. No such budget is a launch constraint.
fn decode_split_counts(
    history: ExtentProbe,
    grid_limit: u32,
    wave_slots: u64,
    cuts: &mut Vec<FrontierCut>,
) -> Vec<u32> {
    let rows = history.point();
    let known = history.priced();
    let last = known.unwrap_or(rows.max(2)).min(u64::from(grid_limit));
    let mut counts = Vec::new();
    let mut first = 2u64;
    let slots = wave_slots.max(1);
    while first <= last && (counts.len() as u64) < slots {
        counts.push(first as u32);
        let chunk = rows.div_ceil(first);
        let end = if chunk <= 1 { last } else { ((rows - 1) / (chunk - 1)).min(last) };
        first = end + 1;
    }
    if first <= last {
        // Keep large parallel grids in the search even when the first
        // wave exhausts the quotient budget. Snap each scale to its
        // first non-empty representative when the history is known.
        let mut s = first;
        loop {
            let count = if let Some(len) = known {
                len.div_ceil(len.div_ceil(s))
            } else {
                s
            };
            if counts.last().is_none_or(|&prev| u64::from(prev) < count) {
                counts.push(count as u32);
            }
            if s == last { break; }
            s = (2 * s).min(last);
        }
    }
    if known.is_none() && (counts.len() as u64) < u64::from(grid_limit.saturating_sub(1))
        || first <= last
    {
        cuts.push(FrontierCut::Provider {
            detail: format!("decode split counts: {} representatives through {last}, z limit {grid_limit}, history {history:?}, first wave {slots}", counts.len()),
        });
    }
    counts
}

fn build_decode_candidates(
    problem: &DecodeAttentionProblem,
    hw: &DecodeHardwareContext<'_>,
    ctx: &ProviderPlanContext<'_>,
    cuts: &mut Vec<FrontierCut>,
) -> Result<(Vec<BuiltDecodeCandidate>, Vec<String>), String> {
    let sg_widths = &hw.sg_widths;
    let w_extent = problem.head_dim.point();

    let width_guard = attention_width_guard(
        &problem.origin, problem.head_dim, &problem.head_dim_expr, ctx,
    )?;

    let rank_batch_m = problem.batch_m.point_u32()?;
    let rank_num_kv_heads = problem.num_kv_heads.point_u32()?;
    let rank_group_heads = problem.group_heads.point_u32()?;
    let rank_kv_seq_len = u64::from(problem.kv_seq_len.point_u32()?);
    let visits = match hw.visits {
        DecodeVisitProvenance::Observed(v) | DecodeVisitProvenance::ProvenUniform(v) => v,
        DecodeVisitProvenance::Unobserved => {
            DecodeVisits::unproven_ranking_estimate(rank_batch_m, rank_kv_seq_len)
        }
    };
    let limits = hw.device_spec.limits();

    // The register emitter allocates dynamic `Vec`s of size `g_tile` and predicates
    // the final partial G tile — never hard-cap `g_tile` at 4 when larger tiles fit
    // physical registers and SMEM. For exact `G`, enumerate `1..=G` (physical register
    // and SMEM feasibility inside `OnlineSoftmaxDecodePlan::derive_for_device_budget`
    // bounds the surviving tiles). For symbolic `G`, search through the ranking probe
    // (at least `DECODE_MAX_G_TILE`) and emit an explicit `FrontierCut::Provider` if
    // larger register-feasible tiles remain open.
    let g_tile_upper = match proven_axis(problem.group_heads) {
        Some(proven_g) => proven_g.max(1),
        None => {
            let explored = rank_group_heads.max(crate::DECODE_MAX_G_TILE);
            let max_possible_g_tile = limits.residency.reported().map_or(u32::MAX, |r| {
                let min_sg = sg_widths.iter().copied().max().unwrap_or(1).max(1);
                let min_k = (64u32).div_ceil(min_sg).max(1);
                r.max_regs_per_thread
                    .saturating_sub(min_k)
                    / (2 * (min_k + 1))
            });
            if max_possible_g_tile > explored {
                cuts.push(FrontierCut::Provider {
                    detail: format!(
                        "decode symbolic G tile search: explored 1..={explored}, register ceiling admits up to {max_possible_g_tile}"
                    ),
                });
            }
            explored
        }
    };
    let g_tiles = 1..=g_tile_upper;
    let base_ctas = u64::from(rank_batch_m) * u64::from(rank_num_kv_heads);
    let priced_quotient_bound = problem
        .kv_seq_len
        .priced()
        .map_or(0, |known| (2 * known.isqrt() + 2).min(2048));
    let wave_slots = crate::physics::split_search_groups(hw.device_spec)
        .div_ceil(base_ctas)
        .max(priced_quotient_bound);
    let split_candidates = if hw.max_threads_per_cta <= 1 || ctx.exact_precision {
        Vec::new()
    } else {
        decode_split_counts(problem.kv_seq_len, limits.max_grid_dim[2], wave_slots, cuts)
    };

    // Bounded w_cap specializations (`W <= w_cap`) + guaranteed generic fallback (`None`).
    // When `head_dim` is symbolic/ranking-only, ONLY generic `w_cap: None` is legal —
    // no guessed `ExtentAtMost` obligation or `w_cap` specialization is ever constructed.
    let mut w_cap_candidates: Vec<Option<u32>> = Vec::with_capacity(5);
    if let Some(width) = problem.head_dim.extent().exact() {
        for &cap in &[64u32, 128, 256, 512] {
            if width <= u64::from(cap) {
                w_cap_candidates.push(Some(cap));
            }
        }
    }
    w_cap_candidates.push(None);

    let mut built: Vec<BuiltDecodeCandidate> = Vec::new();
    let mut pre_rejected = Vec::new();

    // Only register partials tile heads and specialize W.
    let mut implementations = vec![(None, false, &[1u32][..])];
    if !split_candidates.is_empty() {
        implementations.extend(w_cap_candidates.into_iter()
            .map(|cap| (cap, false, split_candidates.as_slice())));
        if problem.head_dim.extent().exact().is_none_or(|width| width > u64::from(crate::DECODE_W_SYMBOLIC_DEFAULT_CAP)) {
            cuts.push(FrontierCut::Provider {
                detail: "decode generic register wide branch: global fallback scratch traffic depends on lowered loops".into(),
            });
        }
        implementations.push((None, true, &split_candidates));
    }
    for &sg_width in sg_widths {
        for &(w_cap_opt, cooperative, counts) in &implementations {
            let split = counts[0] > 1;
            let register_scratch = if split && !cooperative {
                let Some(scratch) = hw.register_scratch else { continue };
                Some(scratch)
            } else {
                None
            };
            let mut plane_ctx = crate::planning::plane_synthesis_ctx_from_device_spec(hw.device_spec);
            if let Some(slab_align) = hw.slab_align_bytes.filter(|&a| a > 0) {
                plane_ctx.slab_align_bytes = slab_align;
            }
            plane_ctx.origin_align_bytes = problem.origin_align_bytes;
            plane_ctx.origin_byte_offset = problem.origin_byte_offset;
            // The specialization cap is a single typed launch proof over
            // head_dim_expr. K and V planes contribute only layout demands.
            let (selected_planes, v_offset, direct_kv) = if let Some(scratch) = register_scratch {
                let direct_allowed = w_cap_opt.is_some() && scratch.aux_kv == 0
                    && problem.k_channel_independent && problem.v_channel_independent;
                // The partial emitter has a single K/V register switch. A
                // mixed proof cannot select a half-register implementation.
                let planes = |format, direct| select_kv_plane_plans(
                    format,
                    problem.head_dim.extent().exact(),
                    problem.kv_seq_len.extent().exact(),
                    sg_width,
                    direct,
                    &plane_ctx,
                );
                let (mut k_plans, mut k_staging) = planes(&problem.k_format, direct_allowed)?;
                let (v_plans, v_staging) = planes(&problem.v_format,
                    matches!(k_staging, StagingMode::DirectLaneRegister))?;
                if matches!(k_staging, StagingMode::DirectLaneRegister)
                    && !matches!(v_staging, StagingMode::DirectLaneRegister)
                {
                    (k_plans, k_staging) = planes(&problem.k_format, false)?;
                }

                let v_offset = k_plans.len();
                k_plans.extend(v_plans);
                let direct = matches!(k_staging, StagingMode::DirectLaneRegister)
                    && matches!(v_staging, StagingMode::DirectLaneRegister);
                (k_plans, v_offset, direct)
            } else {
                (Vec::new(), 0, false)
            };
            let staging_tag = match register_scratch {
                None if cooperative => "cooperative",
                None => "direct",
                Some(_) if direct_kv => "direct_lane",
                Some(_) => "smem_tile",
            };

            // Register lowering requires a power-of-two CTA, including
            // a single subgroup. The device sets the upper bound.
            let max_sg = hw.max_threads_per_cta / sg_width;
            for g_tile in g_tiles.clone() {
                for num_sg in std::iter::successors(Some(1u32), |n| n.checked_mul(2))
                    .take_while(|&n| n <= max_sg)
                {
                    if (register_scratch.is_none() && g_tile != 1) || (cooperative && num_sg != 1) {
                        continue;
                    }
                    let block_threads = sg_width.saturating_mul(num_sg);
                    if block_threads == 0 || block_threads > hw.max_threads_per_cta {
                        continue;
                    }
                    // Bound candidate G-tiling strictly by the device's physical per-thread
                    // register ceiling rather than a heuristic cap; calibrated `DevicePhysics`
                    // and `ResourceGraph` (including shared RF+SMEM pool union tax) price the
                    // resulting occupancy vs KV-reuse trade-off directly.
                    let max_live_scalars = limits.residency.reported().map(|r| r.max_regs_per_thread);
                    let (register_shape, reqs, merge_reqs) = if let Some(scratch) = register_scratch {
                        // The prologue tiles live alongside the cross-warp merge
                        // scratch, so chunk selection sees only the remaining bytes.
                        let w = w_cap_opt.unwrap_or(crate::DECODE_W_SYMBOLIC_DEFAULT_CAP);
                        let Some(budget) = scratch.partial_budget_bytes(
                            w, block_threads, sg_width, hw.max_smem_bytes_per_cta,
                        )
                        else { continue };
                        let Some(plan) = crate::OnlineSoftmaxDecodePlan::derive_for_device_budget(
                            w_cap_opt,
                            Some(g_tile),
                            block_threads,
                            sg_width,
                            counts[0],
                            direct_kv,
                            budget,
                            max_live_scalars,
                        ) else {
                            pre_rejected.push(format!(
                                "decode_w{:?}_g{g_tile}_sg{sg_width}_nsg{num_sg}: infeasible OnlineSoftmaxDecodePlan (max_live_scalars={max_live_scalars:?}, smem_budget={} B)",
                                w_cap_opt, hw.max_smem_bytes_per_cta
                            ));
                            continue;
                        };
                        if plan.g_tile != g_tile {
                            continue;
                        }
                        // Both phases use the same physical descriptor as lowering.
                        (
                            Some(plan),
                            scratch.requests(&plan, crate::OnlineSoftmaxSplitRole::Partial),
                            scratch.requests(&plan, crate::OnlineSoftmaxSplitRole::Merge),
                        )
                    } else {
                        // The common CTA reduction owns the cross-subgroup
                        // partials. Single-subgroup loops have none.
                        let reqs = crate::scratch::cta_reduce_request(
                            &problem.origin, block_threads, sg_width,
                        ).into_iter().collect();
                        (None, reqs, Vec::new())
                    };
                    let mut merge = match solve_launch_local_layout(&merge_reqs, hw.max_smem_bytes_per_cta, &|_| None) {
                        Ok(solved) => LaunchScratch {
                            layout: solved.layout,
                            derived_fences: solved.derived_fences,
                            local_temps: merge_reqs,
                        },
                        Err(err) => {
                            pre_rejected.push(format!("merge W={w_cap_opt:?}: {err}"));
                            continue;
                        }
                    };
                    let mut solved = match solve_launch_local_layout(&reqs, hw.max_smem_bytes_per_cta, &|_| None) {
                        Ok(res) => res,
                        Err(err) => {
                            pre_rejected.push(format!(
                                "decode_w{:?}_g{g_tile}_sg{sg_width}_nsg{num_sg}: {err}",
                                w_cap_opt
                            ));
                            continue;
                        }
                    };

                    if let Some(plan) = &register_shape {
                        solved.derived_fences.extend(RegisterSplitScratch::fences(
                            plan, crate::OnlineSoftmaxSplitRole::Partial,
                        ));
                        merge.derived_fences.extend(RegisterSplitScratch::fences(
                            plan, crate::OnlineSoftmaxSplitRole::Merge,
                        ));
                    }
                    for &split_count in counts {
                        let w_tag = match w_cap_opt {
                            Some(cap) => format!("wcap{cap}"),
                            None => "generic".to_string(),
                        };
                        let variant_id = format!(
                            "decode_{w_tag}_g{g_tile}_sg{sg_width}_nsg{num_sg}_sp{split_count}_{staging_tag}"
                        );

                        // Split count only affects the grid and workspace. Bind the
                        // actual candidate count to the already budgeted tile.
                        let decode_plan = register_shape.map(|plan| crate::OnlineSoftmaxDecodePlan {
                            split_count,
                            ..plan
                        });
                        let execution = match decode_plan {
                            Some(plan) => DecodeExecution::RegisterSplit(plan),
                            None if cooperative => DecodeExecution::CooperativeSplit,
                            None => DecodeExecution::Direct,
                        };
                        let cfg = DecodeAttentionConfig {
                            w_cap: w_cap_opt,
                            g_tile,
                            sg_width,
                            num_sg,
                            split_count,
                            execution,
                        };
                        // Cost-model grid CTAs use ranking estimates; hard launch-limit
                        // checks consult ONLY statically proven axes (`Option<u32>`).
                        let g_blocks = u64::from(rank_group_heads.div_ceil(g_tile));
                        let (rank_launch_grid, proven_launch_grid) =
                            if cfg.uses_split_merge_launch() {
                                (
                                    cfg.partial_grid_dims(rank_num_kv_heads, rank_batch_m),
                                    [
                                        proven_axis(problem.num_kv_heads),
                                        proven_axis(problem.batch_m),
                                        Some(cfg.split_count.max(1)),
                                    ],
                                )
                            } else {
                                // Direct decode maps `[M, KV, G]` for `G > 1` vs `[KV, M, 1]`
                                // for `G == 1`. When `G` is symbolic, axis assignment is not
                                // statically known so do not fabricate `G = 1` and swap X/Y.
                                let proven_direct = match proven_axis(problem.group_heads) {
                                    Some(g) if g > 1 => [
                                        proven_axis(problem.batch_m),
                                        proven_axis(problem.num_kv_heads),
                                        Some(g),
                                    ],
                                    Some(1) => [
                                        proven_axis(problem.num_kv_heads),
                                        proven_axis(problem.batch_m),
                                        Some(1),
                                    ],
                                    _ => [None, None, None],
                                };
                                (
                                    cfg.direct_grid_dims(
                                        rank_num_kv_heads,
                                        rank_batch_m,
                                        rank_group_heads,
                                    ),
                                    proven_direct,
                                )
                            };

                        // Count the scheduled scalar state. The register path owns
                        // a striped tile. Ordinary loops update one (m, l, acc)
                        // element at a time, with the vector in workspace. Physical
                        // register usage is only known after the backend loads it.
                        let regs_per_thread = decode_plan.map_or(3, |plan| plan.live_scalar_regs_est());

                        // Grid-legality and register-limit checks consult ONLY statically proven
                        // grid axes (symbolic axes remain `None` so guessed ranking estimates
                        // never trigger or suppress hard launch-limit rejections).
                        if let Err(err) = check_reduce_launch_limits(
                            hw.device_spec,
                            [cfg.partial_block_threads(), 1, 1],
                            solved.layout.total_smem_bytes,
                            proven_launch_grid,
                        ) {
                            pre_rejected.push(format!("{variant_id}: {err}"));
                            continue;
                        }
                        if cfg.uses_split_merge_launch() {
                            let proven_merge_grid = [
                                proven_axis(problem.num_kv_heads),
                                proven_axis(problem.batch_m),
                                if cfg.merge_parallel_g() {
                                    proven_axis(problem.group_heads)
                                } else {
                                    Some(1)
                                },
                            ];
                            if let Err(err) = check_reduce_launch_limits(
                                hw.device_spec,
                                [cfg.merge_block_threads(), 1, 1],
                                merge.layout.total_smem_bytes,
                                proven_merge_grid,
                            ) {
                                pre_rejected.push(format!("{variant_id}_merge: {err}"));
                                continue;
                            }
                        }

                        let k_row_b = format_row_bytes(&problem.k_format, w_extent)?;
                        let v_row_b = format_row_bytes(&problem.v_format, w_extent)?;
                        // Decode has a separate CTA per query row. In particular
                        // an indexed K/V stream may select different rows for
                        // every query, unlike the proven shared source of FA2.
                        let row_bytes = k_row_b.checked_add(v_row_b)
                            .and_then(|n| n.checked_mul(u64::from(rank_num_kv_heads)))
                            .ok_or("KV row byte count overflow")?;
                        let (kv_total_bytes, kv_replay, possible_reuse_bytes) =
                            visits.traffic(g_blocks, row_bytes).ok_or("KV request byte count overflow")?;
                        let lookup_initial = visits.cached_lookup_entries.saturating_mul(4);
                        let lookup_readers = base_ctas.saturating_mul(g_blocks);
                        let lookup_repeat = lookup_initial.saturating_mul(lookup_readers.saturating_sub(1));
                        let kv_total_bytes = kv_total_bytes.saturating_add(lookup_initial);
                        let kv_replay = kv_replay.saturating_add(lookup_repeat);
                        // Generic register lowering guards W against its
                        // tile bound. The wide branch runs the ordinary
                        // reduction, not repeated full K/V traversals.
                        let (q_elem_bytes, o_elem_bytes, qo_unproved) = match hw.activations {
                            DecodeActivationSource::Proven(acts) => (
                                dense_activation_elem_bytes(&acts.q_format, "Q")?,
                                dense_activation_elem_bytes(&acts.o_format, "O")?,
                                false,
                            ),
                            DecodeActivationSource::Unproved => (0u64, 0u64, true),
                            DecodeActivationSource::UninspectedStaticLegality => (
                                fallback_activation_elem_bytes(&problem.k_format)?,
                                fallback_activation_elem_bytes(&problem.v_format)?,
                                false,
                            ),
                        };
                        let qo_elems = u64::from(rank_batch_m)
                            .saturating_mul(u64::from(rank_num_kv_heads))
                            .saturating_mul(u64::from(rank_group_heads))
                            .saturating_mul(w_extent);
                        let q_bytes = qo_elems.saturating_mul(q_elem_bytes);
                        let o_bytes = qo_elems.saturating_mul(o_elem_bytes);
                        // Single transfer of `[M, H_q, split_count, W + 2]` f32 split partials:
                        // Partial writes P once; Merge reads P once (total 2P, never 3P).
                        let p_bytes = if split_count > 1 {
                            u64::from(rank_batch_m)
                                .saturating_mul(u64::from(rank_num_kv_heads))
                                .saturating_mul(u64::from(rank_group_heads))
                                .saturating_mul(u64::from(split_count))
                                .saturating_mul(w_extent.saturating_add(2))
                                .saturating_mul(4)
                        } else {
                            0
                        };
                        let (partial_global_bytes, merge_global_bytes) = if split_count > 1 {
                            (
                                kv_total_bytes
                                    .saturating_add(q_bytes)
                                    .saturating_add(p_bytes),
                                p_bytes.saturating_add(o_bytes),
                            )
                        } else {
                            (
                                kv_total_bytes
                                    .saturating_add(q_bytes)
                                    .saturating_add(o_bytes),
                                0,
                            )
                        };
                        // A cooperative loop updates the workspace state for each
                        // token. Its serial-head merge also rereads the partials.
                        let (partial_global_bytes, merge_global_bytes) = if cooperative {
                            let state_traffic = p_bytes
                                .saturating_div(u64::from(split_count) * u64::from(rank_batch_m))
                                .saturating_mul(visits.issued)
                                .saturating_mul(2);
                            (
                                partial_global_bytes.saturating_add(state_traffic),
                                merge_global_bytes.saturating_add(p_bytes),
                            )
                        } else {
                            (partial_global_bytes, merge_global_bytes)
                        };
                        let global_bytes = partial_global_bytes.saturating_add(merge_global_bytes);

                        // Register K/V staging synchronizes within a subgroup.
                        // Only the query prologue and cross-warp merge charge
                        // CTA barriers. The last G tile can be partial.
                        let fast_plan = decode_plan.filter(|p| w_extent <= u64::from(p.w_cap));

                        // Separate issued dot/update compute work from logical memory traffic:
                        // `lower_split_kv_decode_partial` (`attention_decode.rs`) executes
                        // unmasked dot + value-update FMAs over ALL `g_tile` slots per tile
                        // (`g_blocks * g_tile` heads) and ALL `k_elems * sg_width` positions
                        // per head (only query load, partial flush, and output store are masked).
                        let (issued_heads, issued_width) = match fast_plan {
                            Some(plan) => (
                                g_blocks.saturating_mul(u64::from(plan.g_tile)),
                                u64::from(plan.k_elems()).saturating_mul(u64::from(plan.sg_width)),
                            ),
                            None => (u64::from(rank_group_heads), w_extent),
                        };
                        let total_flops = 4.0
                            * visits.issued as f64
                            * f64::from(rank_num_kv_heads)
                            * (issued_heads as f64)
                            * (issued_width as f64);
                        let (dynamic_barriers_per_cta, subgroup_barriers, direct_cta_folds) =
                            match fast_plan {
                                Some(plan) => {
                                    let pairs = if problem.group_heads.priced().is_some() {
                                        EventDemand::Exact(2)
                                    } else {
                                        EventDemand::Conditional(2)
                                    };
                                    let query = pairs.repeated(u64::from(rank_group_heads));
                                    let cta = if num_sg == 1 {
                                        query
                                    } else {
                                        query
                                            .combine(query.repeated(u64::from(plan.merge_passes)))
                                            .combine(EventDemand::Exact(g_blocks))
                                    };
                                    // Warp zero on split zero visits the longest
                                    // token interval. Each staged token publishes
                                    // and releases its subgroup-private K/V slice.
                                    // For `num_sg == 1`, `pro_g_body` also routes
                                    // its `coop_barrier`s to `subgroup_barrier`.
                                    let kv_sg = if plan.direct_kv_regs {
                                        EventDemand::Exact(0)
                                    } else {
                                        let tokens = rank_kv_seq_len
                                            .div_ceil(u64::from(split_count))
                                            .div_ceil(u64::from(num_sg));
                                        let edges = if problem.kv_seq_len.priced().is_some() {
                                            pairs
                                        } else {
                                            EventDemand::Conditional(2)
                                        };
                                        edges.repeated(tokens).repeated(g_blocks)
                                    };
                                    let prologue_sg = decode_partial_prologue_subgroup_barriers(
                                        num_sg,
                                        rank_group_heads,
                                        problem.group_heads.priced().is_some(),
                                        hw.prologue_barriers_per_head,
                                    );
                                    let subgroup = kv_sg.combine(prologue_sg);
                                    (cta, subgroup, 0u64)
                                }
                                None if execution == DecodeExecution::Direct => {
                                    // Single-launch direct decode assigns one CTA per
                                    // `(kv, row, g)` head. Single-subgroup CTAs reduce
                                    // purely via warp shuffles (0 barriers, 0 SMEM);
                                    // multi-subgroup CTAs execute `reduce_cta_broadcast`
                                    // (2 CTA barriers + ScalarTree SMEM per token).
                                    if num_sg == 1 {
                                        (EventDemand::Exact(0), EventDemand::Exact(0), 0u64)
                                    } else {
                                        let pair = if problem.kv_seq_len.priced().is_some() {
                                            EventDemand::Exact(2)
                                        } else {
                                            EventDemand::Conditional(2)
                                        };
                                        let total_folds = visits
                                            .issued
                                            .saturating_mul(u64::from(rank_num_kv_heads))
                                            .saturating_mul(u64::from(rank_group_heads));
                                        (
                                            pair.repeated(rank_kv_seq_len),
                                            EventDemand::Exact(0),
                                            total_folds,
                                        )
                                    }
                                }
                                None if execution == DecodeExecution::CooperativeSplit => {
                                    // Generic CooperativeSplit lowers prologue, per-token
                                    // KV decode/staging, and epilogue through `warp_coop`
                                    // (`subgroup_barrier`) plus a workgroup writeback fence.
                                    let tokens = rank_kv_seq_len
                                        .div_ceil(u64::from(split_count))
                                        .max(1);
                                    let per_tok = if problem.kv_seq_len.priced().is_some() {
                                        EventDemand::Exact(2)
                                    } else {
                                        EventDemand::Conditional(2)
                                    };
                                    let sg = per_tok
                                        .repeated(tokens)
                                        .combine(EventDemand::Exact(2));
                                    (EventDemand::Exact(1), sg, 0u64)
                                }
                                None => (EventDemand::Unresolved, EventDemand::Unresolved, 0u64),
                            };
                        // Auxiliary tensor accesses depend on the lowered statements,
                        // so their allocation alone cannot establish a transfer count.
                        let workgroup_traffic = if let Some((plan, (aux_pro_r, aux_pro_w))) =
                            fast_plan.and_then(|plan| {
                                let s = hw.register_scratch?;
                                if s.aux_kv != 0 {
                                    return None;
                                }
                                let aux_pro = if s.aux_pro == 0 {
                                    (0, 0)
                                } else {
                                    hw.aux_prologue_smem?
                                };
                                Some((plan, aux_pro))
                            })
                        {
                            // Each active token is assigned once, even when
                            // the final split and final subgroup have tails.
                            let warps = u64::from(num_sg);
                            let heads = base_ctas.saturating_mul(u64::from(rank_group_heads))
                                .saturating_mul(u64::from(split_count));
                            let q = heads.saturating_mul(w_extent).saturating_mul(4);
                            let staged = if plan.direct_kv_regs { 0 } else {
                                u64::from(rank_num_kv_heads).saturating_mul(visits.issued)
                                    .saturating_mul(g_blocks).saturating_mul(w_extent)
                                    .saturating_mul(if problem.k_tensor == problem.v_tensor { 4 } else { 8 })
                            };
                            let merge = if num_sg == 1 { 0 } else { heads.saturating_mul(warps) };
                            let ml = merge.saturating_mul(8);
                            let acc_read = merge.saturating_mul(w_extent).saturating_mul(4);
                            let acc_write = if plan.direct_kv_regs {
                                merge.saturating_mul(u64::from(plan.w_cap.div_ceil(sg_width)))
                                    .saturating_mul(u64::from(sg_width)).saturating_mul(4)
                            } else { acc_read };
                            let ml_readers = if plan.direct_kv_regs { block_threads } else { sg_width };
                            Some(crate::planner::WorkgroupTraffic::Launch {
                                read_bytes: staged.saturating_add(q.saturating_mul(warps))
                                    .saturating_add(ml.saturating_mul(u64::from(ml_readers)))
                                    .saturating_add(acc_read)
                                    .saturating_add(heads.saturating_mul(aux_pro_r)),
                                write_bytes: staged.saturating_add(q).saturating_add(ml)
                                    .saturating_add(acc_write)
                                    .saturating_add(heads.saturating_mul(aux_pro_w)),
                            })
                        } else if matches!(
                            execution,
                            DecodeExecution::Direct | DecodeExecution::CooperativeSplit
                        ) {
                            // Multi-subgroup Direct SMEM traffic is added by `ScalarTree`
                            // from `cta_folds`; single-subgroup Direct and CooperativeSplit
                            // allocate 0 SMEM and issue 0 non-tree SMEM bytes.
                            Some(crate::planner::WorkgroupTraffic::Launch {
                                read_bytes: 0,
                                write_bytes: 0,
                            })
                        } else {
                            None
                        };

                        // The first split already charges Q to partial_global_bytes.
                        // The remaining splits re-read Q with unknown residency.
                        let repeated_read_bytes =
                            q_bytes.saturating_mul(u64::from(split_count.saturating_sub(1)))
                                .checked_add(kv_replay).ok_or("KV replay byte count overflow")?;
                        let spec = PhysicalCandidateSpec {
                            id: variant_id,
                            block_threads,
                            subgroup_width: sg_width,
                            estimated_grid: rank_launch_grid.map(u64::from),
                            smem_bytes: solved.layout.total_smem_bytes,
                            regs_per_thread,
                            union_tax_extra_regs: 0,
                            compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
                            link_us: 0.0,
                            global_bytes,
                            l2_bytes: 0,
                            repeated_read_bytes,
                            instruction_demand: crate::planner::InstructionDemand {
                                cta_folds: direct_cta_folds,
                                subgroup_barriers,
                                possible_reuse_bytes,
                                unresolved: if qo_unproved {
                                    crate::planner::MissingServiceRates::TRANSFER
                                } else {
                                    crate::planner::MissingServiceRates::default()
                                },
                                ..Default::default()
                            },
                            workgroup_traffic,
                            dynamic_barriers_per_cta,
                            launch_count: if split_count > 1 { 2 } else { 1 },
                        };

                        let eligibility = match w_cap_opt {
                            Some(cap) => CandidateEligibility {
                                min_extent: 1,
                                max_extent: Some(u64::from(cap)),
                                divisibility: 1,
                            },
                            None => CandidateEligibility {
                                min_extent: 1,
                                max_extent: None,
                                divisibility: 1,
                            },
                        };

                        let (obligations, bind_reqs) = build_decode_obligations_and_bind_reqs(
                            problem,
                            &solved.proof_obligations,
                            width_guard.as_ref(),
                            w_cap_opt,
                            &selected_planes,
                            v_offset,
                        );

                        built.push(BuiltDecodeCandidate {
                            config: cfg,
                            spec,
                            partial_bytes: p_bytes,
                            partial_global_bytes,
                            merge_global_bytes,
                            eligibility,
                            partial: LaunchScratch {
                                local_temps: reqs.clone(),
                                layout: solved.layout.clone(),
                                derived_fences: solved.derived_fences.clone(),
                            },
                            merge: merge.clone(),
                            selected_planes: selected_planes.clone(),
                            obligations,
                            bind_reqs,
                        });
                    }
                }
            }
        }
    }

    Ok((built, pre_rejected))
}

struct DecodeMergeLaunchFields {
    merge_grid: [u32; 3],
    merge_bdx: u32,
    merge_sg: u32,
    total_q_heads: u64,
    workgroup_traffic: Option<crate::planner::WorkgroupTraffic>,
    barriers: EventDemand,
    subgroup_barriers: EventDemand,
    extra_global_bytes: u64,
    regs_per_thread: u32,
}

#[allow(clippy::too_many_arguments)]
fn compute_decode_merge_launch_fields(
    problem: &DecodeAttentionProblem,
    hw: &DecodeHardwareContext<'_>,
    cfg: DecodeAttentionConfig,
    merge_smem_bytes: u32,
    rank_w: u64,
    rank_num_kv_heads: u32,
    rank_batch_m: u32,
    rank_group_heads: u32,
) -> DecodeMergeLaunchFields {
    let merge_grid = cfg.merge_grid_dims(rank_num_kv_heads, rank_batch_m, rank_group_heads);
    let total_q_heads = u64::from(rank_batch_m)
        .saturating_mul(u64::from(rank_num_kv_heads))
        .saturating_mul(u64::from(rank_group_heads))
        .max(1);
    let merge_fast = cfg
        .register_plan()
        .is_some_and(|plan| rank_w <= u64::from(plan.w_cap));
    let merge_no_aux_epi = hw.register_scratch.is_some_and(|s| s.epi == 0);
    let merge_bdx = cfg.merge_block_threads();
    let merge_sg = cfg.sg_width;
    let merge_use_warp =
        merge_sg > 0 && merge_bdx >= merge_sg && merge_bdx.is_multiple_of(merge_sg);
    let merge_num_warps = if merge_use_warp {
        merge_bdx / merge_sg
    } else {
        1
    };
    let merge_multi_warp_head = merge_use_warp
        && proven_axis(problem.group_heads)
            .filter(|&g| g < merge_num_warps && merge_num_warps % g == 0)
            .map(|g| merge_num_warps / g)
            .filter(|&wph| (wph * merge_sg).is_power_of_two())
            .is_some_and(|wph| wph > 1);
    let (workgroup_traffic, barriers, subgroup_barriers, extra_global_bytes) =
        if merge_smem_bytes == 0 {
            let wg = u64::from(merge_bdx > 1)
                .saturating_add(u64::from(merge_use_warp && merge_multi_warp_head));
            let sg_barriers = if merge_use_warp && !merge_multi_warp_head {
                let g_trips = u64::from(rank_group_heads.div_ceil(merge_num_warps));
                if problem.group_heads.priced().is_some() {
                    EventDemand::Exact(g_trips)
                } else {
                    EventDemand::Conditional(g_trips)
                }
            } else {
                EventDemand::Inapplicable
            };
            (
                Some(crate::planner::WorkgroupTraffic::Launch {
                    read_bytes: 0,
                    write_bytes: 0,
                }),
                EventDemand::Exact(wg),
                sg_barriers,
                0u64,
            )
        } else if let (true, Some(epi_access)) = (
            merge_fast,
            hw.canonical_epilogue.filter(|e| {
                (!e.requires_nonempty_ok || hw.visits.proves_all_rows_nonempty())
                    && (merge_no_aux_epi
                        || e.element_aux_smem_read_bytes > 0
                        || e.element_aux_smem_write_bytes > 0)
            }),
        ) {
            let write_per_cta = rank_w
                .saturating_add(2)
                .saturating_mul(4)
                .saturating_add(rank_w.saturating_mul(epi_access.element_aux_smem_write_bytes));
            let read_per_cta = u64::from(cfg.sg_width)
                .saturating_mul(u64::from(epi_access.scalar_ml_reads_per_lane))
                .saturating_mul(4)
                .saturating_add(
                    rank_w
                        .saturating_mul(
                            u64::from(epi_access.element_acc_reads)
                                .saturating_add(u64::from(epi_access.element_ml_reads)),
                        )
                        .saturating_mul(4),
                )
                .saturating_add(rank_w.saturating_mul(epi_access.element_aux_smem_read_bytes));
            let extra_global = total_q_heads.saturating_mul(
                epi_access.scalar_global_read_bytes.saturating_add(
                    rank_w.saturating_mul(epi_access.element_global_read_bytes),
                ),
            );
            let single_warp_epi = merge_sg > 0 && merge_bdx <= merge_sg;
            let (wg_barriers, sg_barriers) = if single_warp_epi {
                let sg = if epi_access.extra_barriers > 0 {
                    EventDemand::Exact(epi_access.extra_barriers)
                } else {
                    EventDemand::Inapplicable
                };
                (EventDemand::Exact(1), sg)
            } else {
                (
                    EventDemand::Exact(1u64.saturating_add(epi_access.extra_barriers)),
                    EventDemand::Inapplicable,
                )
            };
            (
                Some(crate::planner::WorkgroupTraffic::Launch {
                    read_bytes: total_q_heads.saturating_mul(read_per_cta),
                    write_bytes: total_q_heads.saturating_mul(write_per_cta),
                }),
                wg_barriers,
                sg_barriers,
                extra_global,
            )
        } else {
            let fallback_sg = if merge_fast && merge_sg > 0 && merge_bdx <= merge_sg {
                hw.canonical_epilogue
                    .filter(|e| e.extra_barriers > 0)
                    .map_or(EventDemand::Inapplicable, |e| {
                        EventDemand::Conditional(e.extra_barriers)
                    })
            } else {
                EventDemand::Inapplicable
            };
            (None, EventDemand::Unresolved, fallback_sg, 0u64)
        };
    let regs_per_thread = cfg.register_plan().map_or(3, |plan| 2 + plan.k_elems());
    DecodeMergeLaunchFields {
        merge_grid,
        merge_bdx,
        merge_sg,
        total_q_heads,
        workgroup_traffic,
        barriers,
        subgroup_barriers,
        extra_global_bytes,
        regs_per_thread,
    }
}

fn build_decode_obligations_and_bind_reqs(
    problem: &DecodeAttentionProblem,
    solved_obligations: &[ProofObligation],
    width_guard: Option<&ProofObligation>,
    w_cap_opt: Option<u32>,
    selected_planes: &[SelectedPlanePlan],
    v_offset: usize,
) -> (Vec<ProofObligation>, Vec<TensorBindRequirement>) {
    let mut obligations = solved_obligations.to_vec();
    if let Some(guard) = width_guard {
        push_unique_obligation(&mut obligations, guard.clone());
    }
    if let Some(cap) = w_cap_opt {
        // Always emit ProofObligation::ExtentAtMost against `W = 2P + S`
        // (never `q.last`), even when DirectLaneRegister uses 0 KV SMEM!
        push_unique_obligation(
            &mut obligations,
            ProofObligation::ExtentAtMost {
                origin: problem.origin.clone(),
                expr: problem.head_dim_expr.clone(),
                max_cap: u64::from(cap),
            },
        );
    }

    let (k, v) = selected_planes.split_at(v_offset);
    let mut bind_reqs = Vec::new();
    for (tensor, plans) in [(problem.k_tensor, k), (problem.v_tensor, v)] {
        for requirement in derive_bind_requirements_for_selected_plans(plans) {
            if let BindRequirement::AlignedStride {
                plane_index: 0,
                align_bytes,
            } = &requirement
            {
                push_unique_obligation(
                    &mut obligations,
                    ProofObligation::AlignedOrigin {
                        origin: problem.origin.clone(),
                        tensor,
                        align_bytes: *align_bytes,
                    },
                );
            }
            push_unique_bind_req(&mut bind_reqs, tensor, requirement);
        }
    }
    (obligations, bind_reqs)
}

fn decode_hardware_context<'a>(
    spec: &'a DeviceSpec,
    visits: DecodeVisitProvenance,
    register_scratch: Option<&'a RegisterSplitScratch>,
    canonical_epilogue: Option<CanonicalMergeEpilogueAccess>,
    aux_prologue_smem: Option<(u64, u64)>,
    prologue_barriers_per_head: Option<EventDemand>,
    activations: DecodeActivationSource<'a>,
) -> DecodeHardwareContext<'a> {
    let limits = spec.limits();
    let has_workgroup_mem = spec
        .hierarchy()
        .memory_levels
        .iter()
        .any(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup)
        || limits.max_smem_bytes_per_cta > 0;
    let avail_smem = if has_workgroup_mem {
        crate::physics::device_avail_smem_per_cta(spec)
    } else {
        0
    };
    DecodeHardwareContext {
        visits,
        register_scratch,
        canonical_epilogue,
        aux_prologue_smem,
        prologue_barriers_per_head,
        activations,
        slab_align_bytes: Some(limits.min_buffer_alignment_bytes),
        sg_widths: spec.capabilities().subgroup.full_widths().collect(),
        max_smem_bytes_per_cta: avail_smem,
        max_threads_per_cta: limits.max_threads_per_cta.max(1),
        device_spec: spec,
    }
}

/// DeviceSpec-native Pareto-feasible frontier for Decode Split-KV Partial + Merge
/// attention without lowered LoopIR epilogue or Q/O tensor descriptors.
///
/// Because no lowered epilogue block has been verified by
/// [`verify_canonical_decode_merge_epilogue`], register-split Merge SMEM traffic
/// and barriers fail closed (`None` / `EventDemand::Unresolved`). Production callers
/// with a `Computation` should use [`DecodeLoweringEvidence::inspect_statement`]
/// and [`propose_decode_attention_frontier_with_lowering`].
pub fn propose_decode_attention_frontier_for_device_spec(
    problem: &DecodeAttentionProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    let scratch = RegisterSplitScratch {
        distinct_v: problem.k_tensor != problem.v_tensor,
        ..RegisterSplitScratch::default()
    };
    let visits = DecodeVisitProvenance::from_problem_proven_uniform(problem);
    let hw = decode_hardware_context(
        spec,
        visits,
        Some(&scratch),
        None,
        None,
        None,
        DecodeActivationSource::UninspectedStaticLegality,
    );
    propose_decode_attention_frontier_inner(problem, &hw, ctx)
}

/// Unified production entry point for Decode Split-KV Partial + Merge attention,
/// consuming a sealed [`DecodeLoweringEvidence`] bound to `expected_origin` and
/// `(problem.k_tensor, problem.v_tensor)` alongside typed [`DecodeVisitProvenance`].
pub fn propose_decode_attention_frontier_with_lowering(
    problem: &DecodeAttentionProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
    expected_origin: seismic_loop_ir::compute::SourceOrigin,
    evidence: &DecodeLoweringEvidence,
    visits: DecodeVisitProvenance,
) -> Result<FeasibleFrontier, String> {
    let witness = evidence.witness();
    if witness.source_origin() != expected_origin {
        return Err(format!(
            "DecodeLoweringEvidence witness origin {:?} disagrees with expected statement origin {expected_origin:?}",
            witness.source_origin()
        ));
    }
    if witness.k_tensor() != problem.k_tensor || witness.v_tensor() != problem.v_tensor {
        return Err(format!(
            "DecodeLoweringEvidence KV tensors ({:?}, {:?}) disagree with DecodeAttentionProblem KV tensors ({:?}, {:?})",
            witness.k_tensor(),
            witness.v_tensor(),
            problem.k_tensor,
            problem.v_tensor
        ));
    }
    let activations = match evidence.activations() {
        Some(acts) => DecodeActivationSource::Proven(acts),
        None => DecodeActivationSource::Unproved,
    };
    let hw = decode_hardware_context(
        spec,
        visits,
        evidence.register_scratch(),
        evidence.canonical_epilogue(),
        evidence.aux_prologue_smem(),
        evidence.prologue_barriers_per_head(),
        activations,
    );
    propose_decode_attention_frontier_inner(problem, &hw, ctx)
}

fn propose_decode_attention_frontier_inner(
    problem: &DecodeAttentionProblem,
    hw: &DecodeHardwareContext<'_>,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    let qo_proven = !matches!(hw.activations, DecodeActivationSource::Unproved);
    let priced = qo_proven
        && [problem.head_dim, problem.group_heads, problem.num_kv_heads,
            problem.batch_m, problem.kv_seq_len].iter().all(|dim| dim.priced().is_some());
    let rank_w = problem.head_dim.point();
    if rank_w == 0 {
        return Err("DecodeAttentionProblem head_dim must be positive".to_string());
    }
    let rank_group_heads = problem.group_heads.point_u32()?;
    let rank_num_kv_heads = problem.num_kv_heads.point_u32()?;
    let rank_batch_m = problem.batch_m.point_u32()?;
    if rank_group_heads == 0
        || rank_num_kv_heads == 0
        || rank_batch_m == 0
    {
        return Err(
            "DecodeAttentionProblem group_heads, num_kv_heads, batch_m must be > 0"
                .to_string(),
        );
    }
    hw.visits.validate_against_problem(problem, rank_batch_m)?;

    let device = hw.device_spec;
    // Preserve every feasible implementation and its launch payloads for
    // the global choice. A local winner cannot decide another extent.
    let mut cuts = Vec::new();
    let (built, pre_rejected) = build_decode_candidates(problem, hw, ctx, &mut cuts)?;
    if built.is_empty() {
        return Err(format!(
            "no feasible decode attention candidate on {}: [{}]",
            crate::planning::device_display_name(device),
            pre_rejected.join("; ")
        ));
    }

    let mut rejected_reasons = pre_rejected;
    let mut frontier_candidates: Vec<FrontierAlternative> = Vec::with_capacity(built.len());
    for cand in built {
        let phases = if cand.config.uses_split_merge_launch() {
            let mut partial_spec = cand.spec.clone();
            partial_spec.id = format!("{}_partial", cand.spec.id);
            partial_spec.launch_count = 1;
            partial_spec.global_bytes = cand.partial_global_bytes;

            let merge_fields = compute_decode_merge_launch_fields(
                problem,
                hw,
                cand.config,
                cand.merge.layout.total_smem_bytes,
                rank_w,
                rank_num_kv_heads,
                rank_batch_m,
                rank_group_heads,
            );
            let merge_spec = PhysicalCandidateSpec {
                id: format!("{}_merge", cand.spec.id),
                block_threads: merge_fields.merge_bdx,
                subgroup_width: merge_fields.merge_sg,
                estimated_grid: merge_fields.merge_grid.map(u64::from),
                smem_bytes: cand.merge.layout.total_smem_bytes,
                // One maximum and normalizer per lane plus its output stripe.
                regs_per_thread: merge_fields.regs_per_thread,
                union_tax_extra_regs: 0,
                compute: crate::planner::ComputeDemand::vector_fp32(
                    (merge_fields.total_q_heads as f64)
                        * (cand.config.split_count as f64)
                        * (rank_w as f64)
                        * 4.0,
                ),
                link_us: 0.0,
                global_bytes: cand
                    .merge_global_bytes
                    .saturating_add(merge_fields.extra_global_bytes),
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: crate::planner::InstructionDemand {
                    subgroup_barriers: merge_fields.subgroup_barriers,
                    unresolved: if !qo_proven {
                        crate::planner::MissingServiceRates::TRANSFER
                    } else {
                        crate::planner::MissingServiceRates::default()
                    },
                    ..Default::default()
                },
                workgroup_traffic: merge_fields.workgroup_traffic,
                dynamic_barriers_per_cta: merge_fields.barriers,
                launch_count: 1,
            };
            vec![
                ExecutionPhaseSpec::launch(0, "decode_split_kv_partial", partial_spec),
                ExecutionPhaseSpec::launch(1, "decode_split_kv_merge", merge_spec),
            ]
        } else {
            vec![ExecutionPhaseSpec::single_launch(0, "decode_direct_kv")]
        };

        let peak = if cand.merge.layout.total_smem_bytes > cand.partial.layout.total_smem_bytes {
            &cand.merge
        } else {
            &cand.partial
        };
        let fences: Vec<_> = cand.partial.derived_fences.iter()
            .chain(&cand.merge.derived_fences).cloned().collect();
        let mut summary = cand.spec;
        summary.smem_bytes = peak.layout.total_smem_bytes;
        let alternative = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::DecodeSplitKv(cand.config),
            ),
            diagnostic_label: "reduce_attention_decode_split_kv",
            phases,
            selected_planes: cand.selected_planes,
            local_temps: cand.partial.local_temps.iter()
                .chain(&cand.merge.local_temps).cloned().collect(),
            eligibility: cand.eligibility,
            proof_obligations: cand.obligations,
            bind_requirements: cand.bind_reqs,
            physical_spec: summary,
        };

        match if priced { score_alternative_locally(&alternative, device) } else { Ok(f64::INFINITY) } {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    None,
                    16,
                    &alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &fences,
                    ctx.exact_precision,
                    false,
                );
                let mut record = FrontierAlternative::new(
                    alternative,
                    peak.layout.clone(),
                    fences,
                    continuation,
                    effects,
                    local_cost_ns,
                );
                if cand.config.uses_split_merge_launch() {
                    record.launch_scratch = vec![cand.partial, cand.merge];
                    // Partial and Merge own their respective writes and reads.
                    record.internal_edges.push(DagMaterializationEdge::ordering(0, 1));
                    record.internal_global_bytes = cand.partial_bytes;
                }
                frontier_candidates.push(record);
            }
            Err(err) => {
                rejected_reasons.push(format!("{}: {err}", alternative.physical_spec.id));
            }
        }
    }

    let mut frontier = if priced {
        FeasibleFrontier::from_candidates(frontier_candidates, rejected_reasons)?
    } else {
        let detail = if !qo_proven {
            format!(
                "decode Q/O activation proof failed (missing metadata or ambiguous/multi-tensor Q/O): {}",
                problem.origin
            )
        } else {
            format!("decode requires joint rows, head geometry and history: {problem:?}")
        };
        FeasibleFrontier::unpriced(frontier_candidates, rejected_reasons, detail)?
    };
    frontier.cuts.extend(cuts);
    Ok(frontier)
}

/// Zero-expansion production entry point for Decode Split-KV attention emitting
/// compact O(1) [`crate::planning::family::RealizationFamily`] entries:
/// - `RealizationFamily::Singleton` for direct single-launch decode (`split_count == 1`)
/// - ONE `RealizationFamily::Parametric` carrying [`crate::planning::family::DecodeSplitFamilySpec`]
///   and `LegalParamDomain::Explicit(Arc<[u32]>)` per `(sg_width, w_cap, cooperative, g_tile, num_sg)`
///   base family — ZERO per-`S` `DecodeSplitPoint` cloning and ZERO per-`S` `String` formatting.
pub fn propose_reduce_attention_families(
    problem: &DecodeAttentionProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
    expected_origin: seismic_loop_ir::compute::SourceOrigin,
    evidence: &DecodeLoweringEvidence,
    visits: DecodeVisitProvenance,
) -> Result<FamilyFrontier, String> {
    let witness = evidence.witness();
    if witness.source_origin() != expected_origin {
        return Err(format!(
            "DecodeLoweringEvidence witness origin {:?} disagrees with expected statement origin {expected_origin:?}",
            witness.source_origin()
        ));
    }
    if witness.k_tensor() != problem.k_tensor || witness.v_tensor() != problem.v_tensor {
        return Err(format!(
            "DecodeLoweringEvidence KV tensors ({:?}, {:?}) disagree with DecodeAttentionProblem KV tensors ({:?}, {:?})",
            witness.k_tensor(),
            witness.v_tensor(),
            problem.k_tensor,
            problem.v_tensor
        ));
    }
    let activations = match evidence.activations() {
        Some(acts) => DecodeActivationSource::Proven(acts),
        None => DecodeActivationSource::Unproved,
    };
    let hw = decode_hardware_context(
        spec,
        visits,
        evidence.register_scratch(),
        evidence.canonical_epilogue(),
        evidence.aux_prologue_smem(),
        evidence.prologue_barriers_per_head(),
        activations,
    );
    propose_decode_attention_families_inner(problem, &hw, ctx, expected_origin)
}

/// Standalone `DeviceSpec`-native zero-expansion family entry point for Decode
/// Split-KV attention without a full `Computation` / `DecodeLoweringEvidence`.
pub fn propose_reduce_attention_families_for_device_spec(
    problem: &DecodeAttentionProblem,
    spec: &DeviceSpec,
    ctx: &ProviderPlanContext<'_>,
    origin: seismic_loop_ir::compute::SourceOrigin,
) -> Result<FamilyFrontier, String> {
    let scratch = RegisterSplitScratch {
        distinct_v: problem.k_tensor != problem.v_tensor,
        ..RegisterSplitScratch::default()
    };
    let visits = DecodeVisitProvenance::from_problem_proven_uniform(problem);
    let hw = decode_hardware_context(
        spec,
        visits,
        Some(&scratch),
        None,
        None,
        None,
        DecodeActivationSource::UninspectedStaticLegality,
    );
    propose_decode_attention_families_inner(problem, &hw, ctx, origin)
}

fn propose_decode_attention_families_inner(
    problem: &DecodeAttentionProblem,
    hw: &DecodeHardwareContext<'_>,
    ctx: &ProviderPlanContext<'_>,
    origin: seismic_loop_ir::compute::SourceOrigin,
) -> Result<FamilyFrontier, String> {
    let qo_proven = !matches!(hw.activations, DecodeActivationSource::Unproved);
    let priced = qo_proven
        && [
            problem.head_dim,
            problem.group_heads,
            problem.num_kv_heads,
            problem.batch_m,
            problem.kv_seq_len,
        ]
        .iter()
        .all(|dim| dim.priced().is_some());
    let w_extent = problem.head_dim.point();
    if w_extent == 0 {
        return Err("DecodeAttentionProblem head_dim must be positive".to_string());
    }
    let rank_group_heads = problem.group_heads.point_u32()?;
    let rank_num_kv_heads = problem.num_kv_heads.point_u32()?;
    let rank_batch_m = problem.batch_m.point_u32()?;
    if rank_group_heads == 0 || rank_num_kv_heads == 0 || rank_batch_m == 0 {
        return Err(
            "DecodeAttentionProblem group_heads, num_kv_heads, batch_m must be > 0".to_string(),
        );
    }
    hw.visits.validate_against_problem(problem, rank_batch_m)?;

    let rank_kv_seq_len = u64::from(problem.kv_seq_len.point_u32()?);
    let width_guard =
        attention_width_guard(&problem.origin, problem.head_dim, &problem.head_dim_expr, ctx)?;
    let visits = match hw.visits {
        DecodeVisitProvenance::Observed(v) | DecodeVisitProvenance::ProvenUniform(v) => v,
        DecodeVisitProvenance::Unobserved => {
            DecodeVisits::unproven_ranking_estimate(rank_batch_m, rank_kv_seq_len)
        }
    };
    let device = hw.device_spec;
    let limits = device.limits();
    let sg_widths = &hw.sg_widths;

    let mut cuts = Vec::new();
    let g_tile_upper = match proven_axis(problem.group_heads) {
        Some(proven_g) => proven_g.max(1),
        None => {
            let explored = rank_group_heads.max(crate::DECODE_MAX_G_TILE);
            let max_possible_g_tile = limits.residency.reported().map_or(u32::MAX, |r| {
                let min_sg = sg_widths.iter().copied().max().unwrap_or(1).max(1);
                let min_k = (64u32).div_ceil(min_sg).max(1);
                r.max_regs_per_thread.saturating_sub(min_k) / (2 * (min_k + 1))
            });
            if max_possible_g_tile > explored {
                cuts.push(FrontierCut::Provider {
                    detail: format!(
                        "decode symbolic G tile search: explored 1..={explored}, register ceiling admits up to {max_possible_g_tile}"
                    ),
                });
            }
            explored
        }
    };
    let g_tiles = 1..=g_tile_upper;
    let base_ctas = u64::from(rank_batch_m) * u64::from(rank_num_kv_heads);
    let priced_quotient_bound = problem
        .kv_seq_len
        .priced()
        .map_or(0, |known| (2 * known.isqrt() + 2).min(2048));
    let wave_slots = crate::physics::split_search_groups(device)
        .div_ceil(base_ctas)
        .max(priced_quotient_bound);
    let split_candidates = if hw.max_threads_per_cta <= 1 || ctx.exact_precision {
        Vec::new()
    } else {
        decode_split_counts(problem.kv_seq_len, limits.max_grid_dim[2], wave_slots, &mut cuts)
    };
    let split_counts_arc: std::sync::Arc<[u32]> = std::sync::Arc::from(split_candidates.as_slice());

    let mut w_cap_candidates: Vec<Option<u32>> = Vec::with_capacity(5);
    if let Some(width) = problem.head_dim.extent().exact() {
        for &cap in &[64u32, 128, 256, 512] {
            if width <= u64::from(cap) {
                w_cap_candidates.push(Some(cap));
            }
        }
    }
    w_cap_candidates.push(None);

    let k_row_b = format_row_bytes(&problem.k_format, w_extent)?;
    let v_row_b = format_row_bytes(&problem.v_format, w_extent)?;
    let row_bytes = k_row_b
        .checked_add(v_row_b)
        .and_then(|n| n.checked_mul(u64::from(rank_num_kv_heads)))
        .ok_or("KV row byte count overflow")?;
    let (q_elem_bytes, o_elem_bytes, qo_unproved) = match hw.activations {
        DecodeActivationSource::Proven(acts) => (
            dense_activation_elem_bytes(&acts.q_format, "Q")?,
            dense_activation_elem_bytes(&acts.o_format, "O")?,
            false,
        ),
        DecodeActivationSource::Unproved => (0u64, 0u64, true),
        DecodeActivationSource::UninspectedStaticLegality => (
            fallback_activation_elem_bytes(&problem.k_format)?,
            fallback_activation_elem_bytes(&problem.v_format)?,
            false,
        ),
    };
    let qo_elems = u64::from(rank_batch_m)
        .saturating_mul(u64::from(rank_num_kv_heads))
        .saturating_mul(u64::from(rank_group_heads))
        .saturating_mul(w_extent);
    let q_bytes = qo_elems.saturating_mul(q_elem_bytes);
    let o_bytes = qo_elems.saturating_mul(o_elem_bytes);

    let kv_seq_len_priced = problem.kv_seq_len.priced().is_some();
    let group_heads_priced = problem.group_heads.priced().is_some();

    let mut implementations: Vec<(Option<u32>, bool, bool)> = vec![(None, false, false)];
    if !split_counts_arc.is_empty() {
        implementations.extend(w_cap_candidates.into_iter().map(|cap| (cap, false, true)));
        if problem
            .head_dim
            .extent()
            .exact()
            .is_none_or(|width| width > u64::from(crate::DECODE_W_SYMBOLIC_DEFAULT_CAP))
        {
            cuts.push(FrontierCut::Provider {
                detail: "decode generic register wide branch: global fallback scratch traffic depends on lowered loops".into(),
            });
        }
        implementations.push((None, true, true));
    }

    let mut families: Vec<crate::planning::family::RealizationFamily> = Vec::new();
    let mut rejected_reasons: Vec<String> = Vec::new();

    for &sg_width in sg_widths {
        for &(w_cap_opt, cooperative, is_split) in &implementations {
            let register_scratch = if is_split && !cooperative {
                let Some(scratch) = hw.register_scratch else {
                    continue;
                };
                Some(scratch)
            } else {
                None
            };
            let mut plane_ctx = crate::planning::plane_synthesis_ctx_from_device_spec(device);
            if let Some(slab_align) = hw.slab_align_bytes.filter(|&a| a > 0) {
                plane_ctx.slab_align_bytes = slab_align;
            }
            plane_ctx.origin_align_bytes = problem.origin_align_bytes;
            plane_ctx.origin_byte_offset = problem.origin_byte_offset;

            let (selected_planes, v_offset, direct_kv) = if let Some(scratch) = register_scratch {
                let direct_allowed = w_cap_opt.is_some()
                    && scratch.aux_kv == 0
                    && problem.k_channel_independent
                    && problem.v_channel_independent;
                let planes = |format, direct| {
                    select_kv_plane_plans(
                        format,
                        problem.head_dim.extent().exact(),
                        problem.kv_seq_len.extent().exact(),
                        sg_width,
                        direct,
                        &plane_ctx,
                    )
                };
                let (mut k_plans, mut k_staging) = planes(&problem.k_format, direct_allowed)?;
                let (v_plans, v_staging) = planes(
                    &problem.v_format,
                    matches!(k_staging, StagingMode::DirectLaneRegister),
                )?;
                if matches!(k_staging, StagingMode::DirectLaneRegister)
                    && !matches!(v_staging, StagingMode::DirectLaneRegister)
                {
                    (k_plans, k_staging) = planes(&problem.k_format, false)?;
                }
                let v_offset = k_plans.len();
                k_plans.extend(v_plans);
                let direct = matches!(k_staging, StagingMode::DirectLaneRegister)
                    && matches!(v_staging, StagingMode::DirectLaneRegister);
                (k_plans, v_offset, direct)
            } else {
                (Vec::new(), 0, false)
            };

            let staging_tag = match register_scratch {
                None if cooperative => "cooperative",
                None => "direct",
                Some(_) if direct_kv => "direct_lane",
                Some(_) => "smem_tile",
            };
            let w_tag = match w_cap_opt {
                Some(cap) => format!("wcap{cap}"),
                None => "generic".to_string(),
            };

            let max_sg = hw.max_threads_per_cta / sg_width;
            for g_tile in g_tiles.clone() {
                for num_sg in std::iter::successors(Some(1u32), |n| n.checked_mul(2))
                    .take_while(|&n| n <= max_sg)
                {
                    if (register_scratch.is_none() && g_tile != 1) || (cooperative && num_sg != 1) {
                        continue;
                    }
                    let block_threads = sg_width.saturating_mul(num_sg);
                    if block_threads == 0 || block_threads > hw.max_threads_per_cta {
                        continue;
                    }
                    let max_live_scalars = limits.residency.reported().map(|r| r.max_regs_per_thread);
                    let first_split = if is_split { split_counts_arc[0] } else { 1 };
                    let (register_shape, reqs, merge_reqs) = if let Some(scratch) = register_scratch
                    {
                        let w = w_cap_opt.unwrap_or(crate::DECODE_W_SYMBOLIC_DEFAULT_CAP);
                        let Some(budget) = scratch.partial_budget_bytes(
                            w,
                            block_threads,
                            sg_width,
                            hw.max_smem_bytes_per_cta,
                        ) else {
                            continue;
                        };
                        let Some(plan) = crate::OnlineSoftmaxDecodePlan::derive_for_device_budget(
                            w_cap_opt,
                            Some(g_tile),
                            block_threads,
                            sg_width,
                            first_split,
                            direct_kv,
                            budget,
                            max_live_scalars,
                        ) else {
                            rejected_reasons.push(format!(
                                "decode_w{:?}_g{g_tile}_sg{sg_width}_nsg{num_sg}: infeasible OnlineSoftmaxDecodePlan (max_live_scalars={max_live_scalars:?}, smem_budget={} B)",
                                w_cap_opt, hw.max_smem_bytes_per_cta
                            ));
                            continue;
                        };
                        if plan.g_tile != g_tile {
                            continue;
                        }
                        (
                            Some(plan),
                            scratch.requests(&plan, crate::OnlineSoftmaxSplitRole::Partial),
                            scratch.requests(&plan, crate::OnlineSoftmaxSplitRole::Merge),
                        )
                    } else {
                        let reqs = crate::scratch::cta_reduce_request(
                            &problem.origin,
                            block_threads,
                            sg_width,
                        )
                        .into_iter()
                        .collect();
                        (None, reqs, Vec::new())
                    };
                    let mut merge_scratch = match solve_launch_local_layout(
                        &merge_reqs,
                        hw.max_smem_bytes_per_cta,
                        &|_| None,
                    ) {
                        Ok(solved) => LaunchScratch {
                            layout: solved.layout,
                            derived_fences: solved.derived_fences,
                            local_temps: merge_reqs,
                        },
                        Err(err) => {
                            rejected_reasons.push(format!("merge W={w_cap_opt:?}: {err}"));
                            continue;
                        }
                    };
                    let mut solved = match solve_launch_local_layout(
                        &reqs,
                        hw.max_smem_bytes_per_cta,
                        &|_| None,
                    ) {
                        Ok(res) => res,
                        Err(err) => {
                            rejected_reasons.push(format!(
                                "decode_w{:?}_g{g_tile}_sg{sg_width}_nsg{num_sg}: {err}",
                                w_cap_opt
                            ));
                            continue;
                        }
                    };
                    if let Some(plan) = &register_shape {
                        solved.derived_fences.extend(RegisterSplitScratch::fences(
                            plan,
                            crate::OnlineSoftmaxSplitRole::Partial,
                        ));
                        merge_scratch
                            .derived_fences
                            .extend(RegisterSplitScratch::fences(
                                plan,
                                crate::OnlineSoftmaxSplitRole::Merge,
                            ));
                    }

                    let g_blocks = u64::from(rank_group_heads.div_ceil(g_tile));
                    let (kv_total_bytes_raw, kv_replay_raw, possible_reuse_bytes) = visits
                        .traffic(g_blocks, row_bytes)
                        .ok_or("KV request byte count overflow")?;
                    let lookup_initial = visits.cached_lookup_entries.saturating_mul(4);
                    let lookup_readers = base_ctas.saturating_mul(g_blocks);
                    let lookup_repeat =
                        lookup_initial.saturating_mul(lookup_readers.saturating_sub(1));
                    let kv_total_bytes = kv_total_bytes_raw.saturating_add(lookup_initial);
                    let kv_replay = kv_replay_raw.saturating_add(lookup_repeat);

                    let (obligations, bind_reqs) = build_decode_obligations_and_bind_reqs(
                        problem,
                        &solved.proof_obligations,
                        width_guard.as_ref(),
                        w_cap_opt,
                        &selected_planes,
                        v_offset,
                    );
                    let partial_scratch = LaunchScratch {
                        local_temps: reqs,
                        layout: solved.layout,
                        derived_fences: solved.derived_fences,
                    };
                    let peak_smem_bytes = merge_scratch
                        .layout
                        .total_smem_bytes
                        .max(partial_scratch.layout.total_smem_bytes);
                    let peak_layout =
                        if merge_scratch.layout.total_smem_bytes > partial_scratch.layout.total_smem_bytes {
                            merge_scratch.layout.clone()
                        } else {
                            partial_scratch.layout.clone()
                        };
                    let fences: Vec<_> = partial_scratch
                        .derived_fences
                        .iter()
                        .chain(&merge_scratch.derived_fences)
                        .cloned()
                        .collect();

                    if !is_split {
                        // Direct single-launch decode (`split_count == 1`) -> Singleton.
                        let cfg = DecodeAttentionConfig {
                            w_cap: w_cap_opt,
                            g_tile,
                            sg_width,
                            num_sg,
                            split_count: 1,
                            execution: DecodeExecution::Direct,
                        };
                        let variant_id = format!(
                            "decode_{w_tag}_g{g_tile}_sg{sg_width}_nsg{num_sg}_sp1_{staging_tag}"
                        );
                        let proven_direct = match proven_axis(problem.group_heads) {
                            Some(g) if g > 1 => [
                                proven_axis(problem.batch_m),
                                proven_axis(problem.num_kv_heads),
                                Some(g),
                            ],
                            Some(1) => [
                                proven_axis(problem.num_kv_heads),
                                proven_axis(problem.batch_m),
                                Some(1),
                            ],
                            _ => [None, None, None],
                        };
                        if let Err(err) = check_reduce_launch_limits(
                            device,
                            [cfg.partial_block_threads(), 1, 1],
                            partial_scratch.layout.total_smem_bytes,
                            proven_direct,
                        ) {
                            rejected_reasons.push(format!("{variant_id}: {err}"));
                            continue;
                        }
                        let rank_launch_grid =
                            cfg.direct_grid_dims(rank_num_kv_heads, rank_batch_m, rank_group_heads);
                        let global_bytes = kv_total_bytes
                            .saturating_add(q_bytes)
                            .saturating_add(o_bytes);
                        let total_flops = 4.0
                            * visits.issued as f64
                            * f64::from(rank_num_kv_heads)
                            * f64::from(rank_group_heads)
                            * (w_extent as f64);
                        let (dynamic_barriers_per_cta, direct_cta_folds) = if num_sg == 1 {
                            (EventDemand::Exact(0), 0u64)
                        } else {
                            let pair = if kv_seq_len_priced {
                                EventDemand::Exact(2)
                            } else {
                                EventDemand::Conditional(2)
                            };
                            let total_folds = visits
                                .issued
                                .saturating_mul(u64::from(rank_num_kv_heads))
                                .saturating_mul(u64::from(rank_group_heads));
                            (pair.repeated(rank_kv_seq_len), total_folds)
                        };
                        let spec_cand = PhysicalCandidateSpec {
                            id: variant_id,
                            block_threads,
                            subgroup_width: sg_width,
                            estimated_grid: rank_launch_grid.map(u64::from),
                            smem_bytes: peak_smem_bytes,
                            regs_per_thread: 3,
                            union_tax_extra_regs: 0,
                            compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
                            link_us: 0.0,
                            global_bytes,
                            l2_bytes: 0,
                            repeated_read_bytes: kv_replay,
                            instruction_demand: crate::planner::InstructionDemand {
                                cta_folds: direct_cta_folds,
                                subgroup_barriers: EventDemand::Exact(0),
                                possible_reuse_bytes,
                                unresolved: if qo_unproved {
                                    crate::planner::MissingServiceRates::TRANSFER
                                } else {
                                    crate::planner::MissingServiceRates::default()
                                },
                                ..Default::default()
                            },
                            workgroup_traffic: Some(crate::planner::WorkgroupTraffic::Launch {
                                read_bytes: 0,
                                write_bytes: 0,
                            }),
                            dynamic_barriers_per_cta,
                            launch_count: 1,
                        };
                        let eligibility = CandidateEligibility {
                            min_extent: 1,
                            max_extent: None,
                            divisibility: 1,
                        };
                        let alternative = ExecutableAlternative {
                            payload: TypedOpExecutionPayload::ReduceAttention(
                                ReduceAttentionPayload::DecodeSplitKv(cfg),
                            ),
                            diagnostic_label: "reduce_attention_decode_split_kv",
                            phases: vec![ExecutionPhaseSpec::single_launch(0, "decode_direct_kv")],
                            selected_planes: selected_planes.clone(),
                            local_temps: partial_scratch.local_temps,
                            eligibility,
                            proof_obligations: obligations,
                            bind_requirements: bind_reqs,
                            physical_spec: spec_cand,
                        };
                        match if priced {
                            score_alternative_locally(&alternative, device)
                        } else {
                            Ok(f64::INFINITY)
                        } {
                            Ok(local_cost_ns) => {
                                let continuation = ContinuationSignature::global_row_major(
                                    None,
                                    16,
                                    &alternative.eligibility,
                                );
                                let effects = EffectBarrierContract::from_fences(
                                    &fences,
                                    ctx.exact_precision,
                                    false,
                                );
                                let mut record = FrontierAlternative::new(
                                    alternative,
                                    peak_layout,
                                    fences,
                                    continuation,
                                    effects,
                                    local_cost_ns,
                                );
                                if !priced {
                                    mark_frontier_symbolic(&mut record);
                                }
                                families.push(singleton_family_from_frontier(origin, record));
                            }
                            Err(err) => {
                                rejected_reasons.push(format!(
                                    "{}: {err}",
                                    alternative.physical_spec.id
                                ));
                            }
                        }
                        continue;
                    }

                    // Parametric Split-KV family (`split_count in split_counts_arc`, all >= 2).
                    // ZERO per-S expansion loop, ZERO per-S DecodeSplitPoint, ZERO per-S Strings!
                    debug_assert!(
                        split_counts_arc[0] >= 2
                            && split_counts_arc.windows(2).all(|w| w[0] < w[1])
                    );
                    let s0 = split_counts_arc[0];
                    let s_last = *split_counts_arc.last().expect("non-empty split counts");
                    // Monotone replay overflow check once at the largest count.
                    q_bytes
                        .saturating_mul(u64::from(s_last.saturating_sub(1)))
                        .checked_add(kv_replay)
                        .ok_or("KV replay byte count overflow")?;

                    let execution0 = match register_shape {
                        Some(plan) => DecodeExecution::RegisterSplit(
                            crate::OnlineSoftmaxDecodePlan {
                                split_count: s0,
                                ..plan
                            },
                        ),
                        None if cooperative => DecodeExecution::CooperativeSplit,
                        None => unreachable!("split candidate must be RegisterSplit or CooperativeSplit"),
                    };
                    let cfg0 = DecodeAttentionConfig {
                        w_cap: w_cap_opt,
                        g_tile,
                        sg_width,
                        num_sg,
                        split_count: s0,
                        execution: execution0,
                    };
                    let base_id_stem = format!(
                        "decode_{w_tag}_g{g_tile}_sg{sg_width}_nsg{num_sg}_{staging_tag}"
                    );
                    let proven_partial_grid = [
                        proven_axis(problem.num_kv_heads),
                        proven_axis(problem.batch_m),
                        Some(s_last.max(1)),
                    ];
                    if let Err(err) = check_reduce_launch_limits(
                        device,
                        [cfg0.partial_block_threads(), 1, 1],
                        partial_scratch.layout.total_smem_bytes,
                        proven_partial_grid,
                    ) {
                        rejected_reasons.push(format!("{base_id_stem}: {err}"));
                        continue;
                    }
                    let proven_merge_grid = [
                        proven_axis(problem.num_kv_heads),
                        proven_axis(problem.batch_m),
                        if cfg0.merge_parallel_g() {
                            proven_axis(problem.group_heads)
                        } else {
                            Some(1)
                        },
                    ];
                    if let Err(err) = check_reduce_launch_limits(
                        device,
                        [cfg0.merge_block_threads(), 1, 1],
                        merge_scratch.layout.total_smem_bytes,
                        proven_merge_grid,
                    ) {
                        rejected_reasons.push(format!("{base_id_stem}_merge: {err}"));
                        continue;
                    }

                    let fast_plan = register_shape.filter(|p| w_extent <= u64::from(p.w_cap));
                    let (issued_heads, issued_width) = match fast_plan {
                        Some(plan) => (
                            g_blocks.saturating_mul(u64::from(plan.g_tile)),
                            u64::from(plan.k_elems()).saturating_mul(u64::from(plan.sg_width)),
                        ),
                        None => (u64::from(rank_group_heads), w_extent),
                    };
                    let partial_total_flops = 4.0
                        * visits.issued as f64
                        * f64::from(rank_num_kv_heads)
                        * (issued_heads as f64)
                        * (issued_width as f64);
                    let base_partial_barriers = match fast_plan {
                        Some(plan) => {
                            let pairs = if group_heads_priced {
                                EventDemand::Exact(2)
                            } else {
                                EventDemand::Conditional(2)
                            };
                            let query = pairs.repeated(u64::from(rank_group_heads));
                            if num_sg == 1 {
                                query
                            } else {
                                query
                                    .combine(query.repeated(u64::from(plan.merge_passes)))
                                    .combine(EventDemand::Exact(g_blocks))
                            }
                        }
                        None if cooperative => EventDemand::Exact(1),
                        None => EventDemand::Unresolved,
                    };
                    let direct_kv_regs = fast_plan.is_some_and(|p| p.direct_kv_regs);
                    let staged_workgroup_bytes = if fast_plan.is_some_and(|p| !p.direct_kv_regs) {
                        u64::from(rank_num_kv_heads)
                            .saturating_mul(visits.issued)
                            .saturating_mul(g_blocks)
                            .saturating_mul(w_extent)
                            .saturating_mul(if problem.k_tensor == problem.v_tensor { 4 } else { 8 })
                    } else {
                        0
                    };
                    let aux_prologue_smem = if fast_plan.is_some() {
                        hw.register_scratch.and_then(|s| {
                            if s.aux_kv != 0 {
                                None
                            } else if s.aux_pro == 0 {
                                Some((0, 0))
                            } else {
                                hw.aux_prologue_smem
                            }
                        })
                    } else {
                        None
                    };
                    let base_partial_regs_per_thread =
                        register_shape.map_or(3, |plan| plan.live_scalar_regs_est());
                    let merge_fields = compute_decode_merge_launch_fields(
                        problem,
                        hw,
                        cfg0,
                        merge_scratch.layout.total_smem_bytes,
                        w_extent,
                        rank_num_kv_heads,
                        rank_batch_m,
                        rank_group_heads,
                    );
                    let mut base_partial_unresolved = if qo_unproved {
                        crate::planner::MissingServiceRates::TRANSFER
                    } else {
                        crate::planner::MissingServiceRates::default()
                    };
                    let mut base_merge_unresolved = if !qo_proven {
                        crate::planner::MissingServiceRates::TRANSFER
                    } else {
                        crate::planner::MissingServiceRates::default()
                    };
                    if !priced {
                        base_partial_unresolved |=
                            crate::planner::MissingServiceRates::SYMBOLIC_DOMAIN;
                        base_merge_unresolved |=
                            crate::planner::MissingServiceRates::SYMBOLIC_DOMAIN;
                    }

                    let base_partial_prologue_subgroup_barriers = if fast_plan.is_some() {
                        decode_partial_prologue_subgroup_barriers(
                            num_sg,
                            rank_group_heads,
                            group_heads_priced,
                            hw.prologue_barriers_per_head,
                        )
                    } else {
                        EventDemand::Inapplicable
                    };
                    let family_spec = crate::planning::family::DecodeSplitFamilySpec {
                        rank_batch_m,
                        rank_num_kv_heads,
                        rank_group_heads,
                        w_extent,
                        rank_kv_seq_len,
                        kv_seq_len_priced,
                        group_heads_priced,
                        visits_issued: visits.issued,
                        kv_total_bytes,
                        kv_replay,
                        q_bytes,
                        o_bytes,
                        merge_extra_global_bytes: merge_fields.extra_global_bytes,
                        cooperative,
                        g_blocks,
                        base_ctas,
                        num_sg,
                        sg_width,
                        block_threads,
                        fast_plan_w_cap: fast_plan.map(|p| p.w_cap),
                        direct_kv_regs,
                        staged_workgroup_bytes,
                        aux_prologue_smem,
                        partial_total_flops,
                        base_partial_regs_per_thread,
                        base_partial_barriers,
                        base_partial_prologue_subgroup_barriers,
                        base_partial_unresolved,
                        base_partial_cta_folds: 0,
                        base_partial_possible_reuse_bytes: possible_reuse_bytes,
                        base_merge_regs_per_thread: merge_fields.regs_per_thread,
                        base_merge_barriers: merge_fields.barriers,
                        base_merge_subgroup_barriers: merge_fields.subgroup_barriers,
                        base_merge_workgroup_traffic: merge_fields.workgroup_traffic,
                        base_merge_unresolved,
                        base_id_stem: base_id_stem.clone(),
                        coupled_delta: crate::planning::family::CoupledMemberDelta::default(),
                    };

                    let mut base_partial = PhysicalCandidateSpec {
                        id: base_id_stem.clone(),
                        block_threads,
                        subgroup_width: sg_width,
                        estimated_grid: [
                            u64::from(rank_num_kv_heads.max(1)),
                            u64::from(rank_batch_m.max(1)),
                            u64::from(s0),
                        ],
                        smem_bytes: partial_scratch.layout.total_smem_bytes,
                        regs_per_thread: base_partial_regs_per_thread,
                        union_tax_extra_regs: 0,
                        compute: crate::planner::ComputeDemand::zero(),
                        link_us: 0.0,
                        global_bytes: 0,
                        l2_bytes: 0,
                        repeated_read_bytes: 0,
                        instruction_demand: Default::default(),
                        workgroup_traffic: None,
                        dynamic_barriers_per_cta: EventDemand::Exact(0),
                        launch_count: 1,
                    };
                    let mut base_merge = PhysicalCandidateSpec {
                        id: base_id_stem.clone(),
                        block_threads: merge_fields.merge_bdx,
                        subgroup_width: merge_fields.merge_sg,
                        estimated_grid: merge_fields.merge_grid.map(u64::from),
                        smem_bytes: merge_scratch.layout.total_smem_bytes,
                        regs_per_thread: merge_fields.regs_per_thread,
                        union_tax_extra_regs: 0,
                        compute: crate::planner::ComputeDemand::zero(),
                        link_us: 0.0,
                        global_bytes: 0,
                        l2_bytes: 0,
                        repeated_read_bytes: 0,
                        instruction_demand: Default::default(),
                        workgroup_traffic: merge_fields.workgroup_traffic,
                        dynamic_barriers_per_cta: merge_fields.barriers,
                        launch_count: 1,
                    };
                    let Some(bytes_at_s0) =
                        family_spec.eval_specs_into(s0, &mut base_partial, &mut base_merge)
                    else {
                        rejected_reasons.push(format!("{base_id_stem}: eval_specs_into failed at S={s0}"));
                        continue;
                    };

                    let base_summary = PhysicalCandidateSpec {
                        id: base_id_stem.clone(),
                        block_threads,
                        subgroup_width: sg_width,
                        estimated_grid: base_partial.estimated_grid,
                        smem_bytes: peak_smem_bytes,
                        regs_per_thread: base_partial.regs_per_thread,
                        union_tax_extra_regs: 0,
                        compute: base_partial.compute.clone(),
                        link_us: 0.0,
                        global_bytes: base_partial
                            .global_bytes
                            .saturating_add(base_merge.global_bytes),
                        l2_bytes: 0,
                        repeated_read_bytes: base_partial.repeated_read_bytes,
                        instruction_demand: base_partial.instruction_demand,
                        workgroup_traffic: base_partial.workgroup_traffic,
                        dynamic_barriers_per_cta: base_partial.dynamic_barriers_per_cta,
                        launch_count: 2,
                    };

                    let eligibility = match w_cap_opt {
                        Some(cap) => CandidateEligibility {
                            min_extent: 1,
                            max_extent: Some(u64::from(cap)),
                            divisibility: 1,
                        },
                        None => CandidateEligibility {
                            min_extent: 1,
                            max_extent: None,
                            divisibility: 1,
                        },
                    };
                    let local_temps: Vec<_> = partial_scratch
                        .local_temps
                        .iter()
                        .chain(&merge_scratch.local_temps)
                        .cloned()
                        .collect();
                    let alternative = ExecutableAlternative {
                        payload: TypedOpExecutionPayload::ReduceAttention(
                            ReduceAttentionPayload::DecodeSplitKv(cfg0),
                        ),
                        diagnostic_label: "reduce_attention_decode_split_kv",
                        phases: vec![
                            ExecutionPhaseSpec::launch(0, "decode_split_kv_partial", base_partial),
                            ExecutionPhaseSpec::launch(1, "decode_split_kv_merge", base_merge),
                        ],
                        selected_planes: selected_planes.clone(),
                        local_temps,
                        eligibility,
                        proof_obligations: obligations,
                        bind_requirements: bind_reqs,
                        physical_spec: base_summary,
                    };

                    match if priced {
                        score_alternative_locally(&alternative, device)
                    } else {
                        Ok(f64::INFINITY)
                    } {
                        Ok(local_cost_ns) => {
                            let continuation = ContinuationSignature::global_row_major(
                                None,
                                16,
                                &alternative.eligibility,
                            );
                            let effects = EffectBarrierContract::from_fences(
                                &fences,
                                ctx.exact_precision,
                                false,
                            );
                            let mut record = FrontierAlternative::new(
                                alternative,
                                peak_layout,
                                fences,
                                continuation,
                                effects,
                                local_cost_ns,
                            );
                            record.launch_scratch = vec![partial_scratch, merge_scratch];
                            record
                                .internal_edges
                                .push(DagMaterializationEdge::ordering(0, 1));
                            record.internal_global_bytes = bytes_at_s0;
                            if !priced {
                                mark_frontier_symbolic(&mut record);
                            }
                            let coupled = crate::planning::partition::CoupledGroupAlternative::direct(
                                origin, 2, record,
                            );
                            let param_family = build_parametric_split_family(
                                coupled,
                                crate::planning::family::LegalParamDomain::Explicit(
                                    std::sync::Arc::clone(&split_counts_arc),
                                ),
                                crate::planning::family::ParametricSplitKind::DecodeSplitKv(
                                    family_spec,
                                ),
                            );
                            families.push(crate::planning::family::RealizationFamily::Parametric(
                                std::sync::Arc::new(param_family),
                            ));
                        }
                        Err(err) => {
                            rejected_reasons.push(format!(
                                "{}: {err}",
                                alternative.physical_spec.id
                            ));
                        }
                    }
                }
            }
        }
    }

    if families.is_empty() {
        return Err(format!(
            "no feasible decode attention candidate on {}: [{}]",
            crate::planning::device_display_name(device),
            rejected_reasons.join("; ")
        ));
    }

    if !priced {
        let detail = if !qo_proven {
            format!(
                "decode Q/O activation proof failed (missing metadata or ambiguous/multi-tensor Q/O): {}",
                problem.origin
            )
        } else {
            format!("decode requires joint rows, head geometry and history: {problem:?}")
        };
        cuts.push(FrontierCut::Provider { detail });
    }
    FamilyFrontier::from_families(families, rejected_reasons, cuts)
}

/// Compute the constant S-independent [`crate::planning::family::CoupledMemberDelta`]
/// for coupled non-`in_primary_body` prologue/epilogue members in O(1) per member,
/// replacing `adjust_decode_split_point_for_coupled`.
pub fn compute_coupled_member_delta(
    base_merged: &FrontierAlternative,
    extra_members: &[&crate::planning::partition::CoupledMemberRecord],
) -> crate::planning::family::CoupledMemberDelta {
    let mut delta = crate::planning::family::CoupledMemberDelta::default();
    accumulate_coupled_member_delta(&mut delta, base_merged, extra_members);
    delta
}

fn accumulate_coupled_member_delta(
    delta: &mut crate::planning::family::CoupledMemberDelta,
    base_merged: &FrontierAlternative,
    extra_members: &[&crate::planning::partition::CoupledMemberRecord],
) {
    for member in extra_members {
        if member.in_primary_body {
            continue;
        }
        let mut sec_specs = member.record.alternative.launch_specs();
        if let ([spec], &[target]) = (
            sec_specs.as_mut_slice(),
            member.local_launch_indices.as_slice(),
        ) {
            let target_scratch = base_merged.launch_scratch.get(target as usize);
            if target_scratch.is_some_and(|s| {
                s.layout
                    .allocation(crate::scratch::CTA_REDUCE_PARTIALS)
                    .is_none()
            }) && member.record.derived_fences.len() == 2
                && member
                    .record
                    .local_layout
                    .cta_reduce_loop(
                        &member.record.alternative.local_temps,
                        &member.record.derived_fences,
                    )
                    .is_some()
            {
                spec.smem_bytes = 0;
                spec.workgroup_traffic = None;
                spec.dynamic_barriers_per_cta = EventDemand::Exact(0);
            }
        }
        delta.extra_local_cost_ns += member.record.local_cost_ns;
        delta.extra_internal_global_bytes = delta
            .extra_internal_global_bytes
            .saturating_add(member.record.internal_global_bytes);
        for (&target, extra) in member.local_launch_indices.iter().zip(&sec_specs) {
            delta.summary.accumulate(extra);
            match target {
                0 => delta.partial.accumulate(extra),
                1 => delta.merge.accumulate(extra),
                _ => {}
            }
        }
    }
}

/// Attach constant S-independent [`crate::planning::family::CoupledMemberDelta`]
/// from coupled prologue/epilogue `extra_members` onto a
/// [`crate::planning::family::ParametricSplitFamily`] in O(1), replacing
/// per-`S` `adjust_decode_split_point_for_coupled` cloning.
pub fn attach_coupled_member_delta(
    family: &crate::planning::family::ParametricSplitFamily,
    extra_members: &[&crate::planning::partition::CoupledMemberRecord],
) -> crate::planning::family::ParametricSplitFamily {
    let mut out = family.clone();
    if extra_members.is_empty() {
        return out;
    }
    if let crate::planning::family::ParametricSplitKind::DecodeSplitKv(spec) = &mut out.kind {
        accumulate_coupled_member_delta(&mut spec.coupled_delta, &out.base.merged, extra_members);
    }
    out
}

/// Rebind a [`crate::planning::family::ParametricSplitFamily`] onto a coupled
/// [`crate::planning::partition::CoupledGroupAlternative`] (recomputing
/// [`crate::identity::BoundaryContract`] and [`crate::identity::CodeFamilyKey`]
/// via [`crate::identity`]) and attach the constant S-independent
/// [`crate::planning::family::CoupledMemberDelta`] in O(1).
pub fn attach_coupled_member_delta_with_base(
    family: &crate::planning::family::ParametricSplitFamily,
    coupled_base: std::sync::Arc<crate::planning::partition::CoupledGroupAlternative>,
    extra_members: &[&crate::planning::partition::CoupledMemberRecord],
) -> crate::planning::family::ParametricSplitFamily {
    let mut out = family.clone();
    out.boundary = crate::identity::BoundaryContract::from_frontier(&coupled_base.merged, None);
    out.code_family = crate::identity::CodeFamilyKey::from_coupled_group(&coupled_base);
    out.base = coupled_base;
    if !extra_members.is_empty() {
        if let crate::planning::family::ParametricSplitKind::DecodeSplitKv(spec) = &mut out.kind {
            accumulate_coupled_member_delta(
                &mut spec.coupled_delta,
                &out.base.merged,
                extra_members,
            );
        }
    }
    out
}

// ============================================================================
// 3. `#0` (`prepared_k`) CTA-local `[W] f32` `normed`
// ============================================================================

/// Problem specification for `#0` (`prepared_k`) K-norm + RoPE/pack CTA-local scratch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedKNormProblem {
    pub origin: String,
    /// Exact symbolic head-dim expression `W` (e.g. `2*P + S`).
    pub head_dim_expr: SymExpr,
    /// Proven upper bound on `W` (emitted as `ProofObligation::ExtentAtMost`).
    pub head_dim_max_cap: u64,
    pub num_kv_heads: u32,
    pub batch_m: u32,
    pub operand_bytes: u32,
}

/// Propose the Pareto-feasible frontier for `#0` (`prepared_k`) with CTA-local
/// `[W] f32` `normed` solved strictly through [`solve_launch_local_layout`]
/// (zero `Device` barriers, exact `SymExpr` bound).
pub fn propose_prepared_k_norm_frontier(
    problem: &PreparedKNormProblem,
    ctx: &ProviderPlanContext<'_>,
) -> Result<FeasibleFrontier, String> {
    if problem.head_dim_max_cap == 0
        || problem.num_kv_heads == 0
        || problem.batch_m == 0
        || problem.operand_bytes == 0
    {
        return Err("PreparedKNormProblem dimensions and operand_bytes must be > 0".to_string());
    }

    let device = ctx.device;
    let max_threads_per_cta = device.limits().max_threads_per_cta.max(1);
    let avail_smem = crate::physics::device_avail_smem_per_cta(device);
    let sg_width = device.capabilities().subgroup.full_width_or_scalar();
    let warps_candidates: &[u32] = if sg_width == 1 || max_threads_per_cta <= sg_width {
        &[1]
    } else {
        &[1, 2, 4]
    };

    struct BuiltPrepCandidate {
        block_threads: u32,
        normed_offset: u32,
        normed_bytes: u32,
        spec: PhysicalCandidateSpec,
        temps: Vec<LocalTempRequest>,
        layout: LaunchLocalSmemLayout,
        fences: Vec<DerivedFence>,
        obligations: Vec<ProofObligation>,
    }

    let mut built = Vec::new();
    let mut pre_rejected = Vec::new();

    for &warps in warps_candidates {
        let block_threads = sg_width.saturating_mul(warps);
        if block_threads == 0 || block_threads > max_threads_per_cta {
            continue;
        }
        let variant_id = format!("prepared_k_normed_w{}_t{block_threads}", problem.head_dim_max_cap);

        // Phase 0: CTA-wide RMS sum-of-squares reduction across warps.
        // Phase 1..2: `[W] f32` `prepared_k_normed` written after RMS reduction (`phase_deps: [0]`),
        //             read by RoPE/pack consumer with a single derived `Threadgroup` fence (0 Device fences).
        let mut reqs = vec![
            make_temp(
                "prepared_k_rms_reduce",
                &problem.origin,
                ValueReplicationScope::Cta,
                4,
                vec![SymExpr::Const(i64::from(warps.max(1)))],
                16,
                (0, 0),
                ParticipantKind::CrossLaneCollective,
                vec![],
            ),
            make_temp(
                "prepared_k_normed",
                &problem.origin,
                ValueReplicationScope::Cta,
                4,
                vec![problem.head_dim_expr.clone()],
                16,
                (1, 2),
                ParticipantKind::CrossLaneCollective,
                vec![0],
            ),
        ];

        let head_dim_expr_ref = &problem.head_dim_expr;
        let solved = match solve_launch_local_layout(
            &reqs,
            avail_smem,
            &|expr| {
                if expr == head_dim_expr_ref {
                    Some((1, problem.head_dim_max_cap))
                } else {
                    None
                }
            },
        ) {
            Ok(res) => res,
            Err(err) => {
                pre_rejected.push(format!("{variant_id}: {err}"));
                continue;
            }
        };

        // Invariant: `#0` `prepared_k` must NEVER emit a Device-scope (`mem_device`) barrier.
        if solved
            .derived_fences
            .iter()
            .any(|f| f.scope == DerivedFenceScope::Device)
        {
            return Err("internal invariant violated: prepared_k emitted a Device fence".to_string());
        }

        let normed_alloc = solved
            .layout
            .allocations
            .iter()
            .find(|a| a.id == "prepared_k_normed")
            .ok_or_else(|| "missing prepared_k_normed allocation".to_string())?;

        let grid_ctas = u64::from(problem.batch_m).saturating_mul(u64::from(problem.num_kv_heads));
        let global_bytes = grid_ctas
            .saturating_mul(problem.head_dim_max_cap)
            .saturating_mul(u64::from(problem.operand_bytes))
            .saturating_mul(2);
        let total_flops = 8.0 * (grid_ctas as f64) * (problem.head_dim_max_cap as f64);

        let spec = PhysicalCandidateSpec {
            id: variant_id,
            block_threads,
            subgroup_width: sg_width,
            estimated_grid: [u64::from(problem.batch_m), u64::from(problem.num_kv_heads), 1],
            smem_bytes: solved.layout.total_smem_bytes,
            regs_per_thread: 24,
            union_tax_extra_regs: 0,
            compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
            link_us: 0.0,
            global_bytes,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: crate::planner::EventDemand::Exact(solved.derived_fences.len() as u64),
            launch_count: 1,
        };

        // The guard retains the symbolic width. Later coupled solves need the
        // physical upper bound and the original lifetimes, without this resolver.
        let normed = reqs.iter_mut().find(|r| r.id == normed_alloc.id).unwrap();
        normed.extents = vec![SymExpr::Const(i64::from(normed_alloc.byte_len / normed.elem_bytes))];
        built.push(BuiltPrepCandidate {
            block_threads,
            normed_offset: normed_alloc.byte_offset,
            normed_bytes: normed_alloc.byte_len,
            spec,
            temps: reqs,
            layout: solved.layout,
            fences: solved.derived_fences,
            obligations: solved.proof_obligations,
        });
    }

    if built.is_empty() {
        return Err(format!(
            "no feasible prepared_k candidate on {}: [{}]",
            crate::planning::device_display_name(device),
            pre_rejected.join("; ")
        ));
    }

    let mut rejected_reasons = pre_rejected;
    let mut frontier_candidates: Vec<FrontierAlternative> = Vec::with_capacity(built.len());
    for cand in built {
        let alternative = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::PreparedKNorm {
                    head_dim_max_cap: problem.head_dim_max_cap,
                    block_threads: cand.block_threads,
                    subgroup_width: sg_width,
                    normed_smem_offset: cand.normed_offset,
                    normed_smem_bytes: cand.normed_bytes,
                },
            ),
            diagnostic_label: "reduce_attention_prepared_k_norm",
            phases: vec![
                ExecutionPhaseSpec::single_launch(0, "prepared_k_rms_reduce"),
                ExecutionPhaseSpec::single_launch(1, "prepared_k_normed_write"),
                ExecutionPhaseSpec::single_launch(2, "prepared_k_rope_pack"),
            ],
            selected_planes: Vec::new(),
            local_temps: cand.temps,
            eligibility: CandidateEligibility::generic(),
            proof_obligations: cand.obligations,
            bind_requirements: Vec::new(),
            physical_spec: cand.spec,
        };
        match score_alternative_locally(&alternative, device) {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    None,
                    16,
                    &alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &cand.fences,
                    ctx.exact_precision,
                    false,
                );
                frontier_candidates.push(FrontierAlternative::new(
                    alternative,
                    cand.layout,
                    cand.fences,
                    continuation,
                    effects,
                    local_cost_ns,
                ));
            }
            Err(err) => {
                rejected_reasons.push(format!("{}: {err}", alternative.physical_spec.id));
            }
        }
    }

    FeasibleFrontier::from_candidates(frontier_candidates, rejected_reasons)
}

// ============================================================================
// 4. Progressive Readout (`top`, `bit3`, `scales`, `features`)
// ============================================================================

/// Per-plane physical binding metadata for one progressive readout tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadoutPlaneBinding {
    pub tensor: TensorId,
    pub origin_align_bytes: u32,
    pub origin_byte_offset: u64,
    pub element_strides: Option<Vec<u64>>,
}

impl ReadoutPlaneBinding {
    pub fn aligned_contiguous(tensor: TensorId) -> Self {
        Self {
            tensor,
            origin_align_bytes: 16,
            origin_byte_offset: 0,
            element_strides: None,
        }
    }
}

/// Problem specification for Progressive Readout (`top`, `bit3`, `scales`, `features`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressiveReadoutProblem {
    pub origin: String,
    pub vocab_rows: u64,
    pub batch_rows: u64,
    pub feature_dim: u64,
    /// Number of top refinement bit-planes (`P=3` -> 16B `uint4`, `P=1` -> 8B `uint2`).
    pub p_planes: u8,
    pub top: ReadoutPlaneBinding,
    pub bit3: Option<ReadoutPlaneBinding>,
    pub scales: ReadoutPlaneBinding,
    pub features: ReadoutPlaneBinding,
}

/// Frontier output for Progressive Readout with per-plane [`SelectedPlanePlan`]s
/// and derived alignment proofs (`BindRequirement::AlignedStride` +
/// `ProofObligation::AlignedOrigin`).
#[derive(Clone, Debug)]
pub struct ProgressiveReadoutFrontierResult {
    pub frontier: FeasibleFrontier,
    pub top_plan: SelectedPlanePlan,
    pub bit3_plan: Option<SelectedPlanePlan>,
    pub scales_plan: SelectedPlanePlan,
    pub features_plan: SelectedPlanePlan,
    pub preserves_exact_order: bool,
}

fn synthesize_readout_single_plane(
    kind: ReadoutPlaneKind,
    rows: u64,
    inner_groups_or_dim: u64,
    binding: &ReadoutPlaneBinding,
    caps: &TargetCapabilities,
) -> Result<SelectedPlanePlan, String> {
    let mut plane_ctx = PlaneSynthesisContext::aligned_16b(caps.backend);
    plane_ctx.origin_align_bytes = binding.origin_align_bytes;
    plane_ctx.origin_byte_offset = binding.origin_byte_offset;

    let recipes = synthesize_plane_access_recipes(
        &OperandFamilySpec::ProgressiveReadout(ReadoutPlaneSpec {
            kind,
            rows: Some(rows),
            inner_groups_or_dim,
            element_strides: binding.element_strides.clone(),
        }),
        &plane_ctx,
    );
    let recipe = recipes
        .first()
        .ok_or_else(|| format!("no readout plane recipe synthesized for {kind:?}"))?;
    let plan = recipe
        .select_plan(Some(StagingMode::DirectLaneRegister))
        .or_else(|| recipe.select_plan(None))
        .ok_or_else(|| format!("no legal vector candidate for readout plane {kind:?}"))?;
    Ok(plan)
}

/// Propose the Pareto-feasible frontier for Progressive Readout (`top`, `bit3`,
/// `scales`, `features`) using [`synthesize_plane_access_recipes`], deriving
/// `BindRequirement::AlignedStride` and `ProofObligation::AlignedOrigin`
/// directly from each [`SelectedPlanePlan`] while preserving `Exact` mode
/// untouched (`ctx.exact_precision == true`).
pub fn propose_progressive_readout_frontier(
    problem: &ProgressiveReadoutProblem,
    caps: &TargetCapabilities,
    ctx: &ProviderPlanContext<'_>,
) -> Result<ProgressiveReadoutFrontierResult, String> {
    if problem.vocab_rows == 0
        || problem.batch_rows == 0
        || problem.feature_dim == 0
        || problem.feature_dim % 32 != 0
    {
        return Err(
            "ProgressiveReadoutProblem requires vocab_rows > 0, batch_rows > 0, and feature_dim a positive multiple of 32"
                .to_string(),
        );
    }

    let device = ctx.device;
    let max_threads_per_cta = device.limits().max_threads_per_cta.max(1);
    let avail_smem = crate::physics::device_avail_smem_per_cta(device);
    let groups = problem.feature_dim / 32;

    let top_plan = synthesize_readout_single_plane(
        ReadoutPlaneKind::Top {
            p_planes: problem.p_planes,
        },
        problem.vocab_rows,
        groups,
        &problem.top,
        caps,
    )?;

    let bit3_res = match &problem.bit3 {
        Some(binding) => Some(synthesize_readout_single_plane(
            ReadoutPlaneKind::Bit3,
            problem.vocab_rows,
            groups,
            binding,
            caps,
        )?),
        None => None,
    };

    let scales_plan = synthesize_readout_single_plane(
        ReadoutPlaneKind::Scales,
        problem.vocab_rows,
        groups,
        &problem.scales,
        caps,
    )?;

    let features_plan = synthesize_readout_single_plane(
        ReadoutPlaneKind::Features,
        problem.batch_rows,
        problem.feature_dim,
        &problem.features,
        caps,
    )?;

    let mut selected_planes = vec![top_plan.clone()];
    if let Some(ref b3) = bit3_res {
        selected_planes.push(b3.clone());
    }
    selected_planes.push(scales_plan.clone());
    selected_planes.push(features_plan.clone());

    let mut bind_reqs = Vec::new();
    let mut proof_obligations = Vec::new();
    let mut emit_plane_proofs = |plan: &SelectedPlanePlan, tensor: TensorId| {
        for req in derive_bind_requirements_for_selected_plans(std::slice::from_ref(plan)) {
            push_unique_bind_req(&mut bind_reqs, tensor, req.clone());
            let BindRequirement::AlignedStride { align_bytes: req_align, .. } = req else {
                continue;
            };
            push_unique_obligation(
                &mut proof_obligations,
                ProofObligation::AlignedOrigin {
                    origin: problem.origin.clone(),
                    tensor,
                    align_bytes: req_align,
                },
            );
            push_unique_obligation(
                &mut proof_obligations,
                ProofObligation::AlignedStride {
                    origin: problem.origin.clone(),
                    tensor,
                    axis: 0,
                    align_bytes: req_align,
                },
            );
        }
    };
    emit_plane_proofs(&top_plan, problem.top.tensor);
    if let (Some(b3_plan), Some(ref b3_bind)) = (&bit3_res, &problem.bit3) {
        emit_plane_proofs(b3_plan, b3_bind.tensor);
    }
    emit_plane_proofs(&scales_plan, problem.scales.tensor);
    emit_plane_proofs(&features_plan, problem.features.tensor);

    // Exact mode preserves source-ordered accumulation (1 warp / serial order, no lossy shortcut).
    let sg_width = device.capabilities().subgroup.full_width_or_scalar();
    let preserves_exact_order = ctx.exact_precision || sg_width == 1;
    let warps_candidates: &[u32] = if max_threads_per_cta <= sg_width || preserves_exact_order {
        &[1]
    } else {
        &[1, 2, 4, 8]
    };

    struct BuiltReadoutCandidate {
        block_threads: u32,
        spec: PhysicalCandidateSpec,
        temps: Vec<LocalTempRequest>,
        layout: LaunchLocalSmemLayout,
        fences: Vec<DerivedFence>,
    }

    let mut built = Vec::new();
    let mut pre_rejected = Vec::new();

    for &warps in warps_candidates {
        let block_threads = sg_width.saturating_mul(warps);
        if block_threads == 0 || block_threads > max_threads_per_cta {
            continue;
        }
        let variant_id = format!(
            "readout_p{}_w{}_t{}{}",
            problem.p_planes,
            top_plan.selected_candidate.width_bytes,
            block_threads,
            if preserves_exact_order { "_exact" } else { "" }
        );

        let reqs = if warps > 1 {
            vec![make_temp(
                "readout_warp_reduce",
                &problem.origin,
                ValueReplicationScope::Cta,
                4,
                vec![SymExpr::Const(i64::from(warps))],
                16,
                (0, 1),
                ParticipantKind::CrossLaneCollective,
                vec![],
            )]
        } else {
            vec![make_temp(
                "readout_lane_acc",
                &problem.origin,
                ValueReplicationScope::Lane,
                4,
                vec![SymExpr::Const(1)],
                4,
                (0, 1),
                ParticipantKind::LaneSsa,
                vec![],
            )]
        };

        let solved = match solve_launch_local_layout(&reqs, avail_smem, &|_| None) {
            Ok(res) => res,
            Err(err) => {
                pre_rejected.push(format!("{variant_id}: {err}"));
                continue;
            }
        };

        let top_bytes = problem
            .vocab_rows
            .saturating_mul(groups)
            .saturating_mul(u64::from(problem.p_planes) + 1)
            .saturating_mul(4);
        let bit3_bytes = if problem.bit3.is_some() {
            problem.vocab_rows.saturating_mul(groups).saturating_mul(4)
        } else {
            0
        };
        let scales_bytes = problem.vocab_rows.saturating_mul(groups).saturating_mul(2);
        let feat_bytes = problem
            .batch_rows
            .saturating_mul(problem.feature_dim)
            .saturating_mul(2);
        let global_bytes = top_bytes
            .saturating_add(bit3_bytes)
            .saturating_add(scales_bytes)
            .saturating_add(feat_bytes);
        let total_flops =
            2.0 * (problem.vocab_rows as f64) * (problem.batch_rows as f64) * (problem.feature_dim as f64);

        let spec = PhysicalCandidateSpec {
            id: variant_id,
            block_threads,
            subgroup_width: sg_width,
            estimated_grid: [problem.batch_rows, problem.vocab_rows, 1],
            smem_bytes: solved.layout.total_smem_bytes,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: crate::planner::ComputeDemand::vector_fp32(total_flops),
            link_us: 0.0,
            global_bytes,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: crate::planner::EventDemand::Exact(u64::from(warps > 1)),
            launch_count: 1,
        };

        built.push(BuiltReadoutCandidate {
            block_threads,
            spec,
            temps: reqs,
            layout: solved.layout,
            fences: solved.derived_fences,
        });
    }

    if built.is_empty() {
        return Err(format!(
            "no feasible progressive readout candidate on {}: [{}]",
            crate::planning::device_display_name(device),
            pre_rejected.join("; ")
        ));
    }

    let mut rejected_reasons = pre_rejected;
    let mut frontier_candidates: Vec<FrontierAlternative> = Vec::with_capacity(built.len());
    for cand in built {
        let alternative = ExecutableAlternative {
            payload: TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::ProgressiveReadout {
                    p_planes: problem.p_planes,
                    preserves_exact_order,
                    block_threads: cand.block_threads,
                    subgroup_width: sg_width,
                },
            ),
            diagnostic_label: "reduce_attention_progressive_readout",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "progressive_readout")],
            selected_planes: selected_planes.clone(),
            local_temps: cand.temps,
            eligibility: CandidateEligibility::generic(),
            proof_obligations: proof_obligations.clone(),
            bind_requirements: bind_reqs.clone(),
            physical_spec: cand.spec,
        };
        match score_alternative_locally(&alternative, device) {
            Ok(local_cost_ns) => {
                let continuation = ContinuationSignature::global_row_major(
                    None,
                    16,
                    &alternative.eligibility,
                );
                let effects = EffectBarrierContract::from_fences(
                    &cand.fences,
                    preserves_exact_order,
                    false,
                );
                frontier_candidates.push(FrontierAlternative::new(
                    alternative,
                    cand.layout,
                    cand.fences,
                    continuation,
                    effects,
                    local_cost_ns,
                ));
            }
            Err(err) => {
                rejected_reasons.push(format!("{}: {err}", alternative.physical_spec.id));
            }
        }
    }

    let frontier = FeasibleFrontier::from_candidates(frontier_candidates, rejected_reasons)?;

    Ok(ProgressiveReadoutFrontierResult {
        frontier,
        top_plan,
        bit3_plan: bit3_res,
        scales_plan,
        features_plan,
        preserves_exact_order,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::region_compose::ValEquiv;
    use seismic_operand::recipe::{
        MatrixAddressMapping, MatrixAtomSpec, MatrixElem, MatrixOperandLoaderConstraint,
        MatrixScaleSupport, StorageCapabilities, SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, OnChipHierarchySpec,
        PhysicalIdentity,
    };

    #[test]
    fn prefill_segmented_tiles_preserve_phase_boundaries_and_worker_variation() {
        // Three query tiles with common 3 and fresh 4, 8 and 10. At
        // width 8 their two phases issue 2, 2, 3 packets, not 1, 2, 2.
        let history = PrefillHistory::Segmented { cached: 3, fresh_last: 10 };
        assert_eq!(history.tile_visits(10, 4, 8), 7);
        assert_eq!(history.tile_visits(10, 1, 1), 85);
        assert_eq!(history.kv_traffic(10, 4, 2, 8).unwrap(), (13 * 8, (31 * 2 - 13) * 8, 0));
        // Three 5-fence packets, one lookup, cursor + setup, one flush,
        // three merge fences, two group fences and two launch fences.
        assert_eq!(
            history.tiled_barriers(10, 4, 8, 1, 1, TileOutput::MatrixRegisters { o_in_smem: true }, true),
            EventDemand::Conditional(26),
        );
        assert_eq!(
            history.tiled_barriers(10, 4, 8, 1, 1, TileOutput::MatrixRegisters { o_in_smem: false }, true),
            EventDemand::Conditional(27),
        );
        assert_eq!(history.tiled_barriers(10, 4, 8, 1, 1, TileOutput::Simt, true), EventDemand::Conditional(22));
        // Two phases visit each of three query tiles. Q reads the
        // ten active rows twice. The private O scratch covers twelve
        // padded rows and sees two writes plus one reload per row.
        let fixed = |n| Extent::exact_value(n).probe(None);
        let problem = Fa2PrefillProblem {
            origin: "segmented".into(), k_tensor: TensorId(0), v_tensor: TensorId(1),
            batch_m: fixed(10), history, num_kv_heads: fixed(4), group_heads: fixed(4),
            head_dim_k: fixed(128), head_dim_v: fixed(128), operand_bytes: 2,
        };
        let layout = crate::FlashAttentionMmaTileLayout::for_product(
            None, 32, 64, 4, 64, 4, false, 16, 0, 65536,
        ).unwrap();
        let cfg = Fa2TileConfig { product: crate::FlashAttentionProduct::Simt, layout };
        let spec = simt_spec(&problem, &cfg, "segmented".into(), true).unwrap();
        let row = 4 * 4 * 128;
        let key = 2 * 4 * 128 * 2;
        let lookup_initial = 3 * 4;
        let lookup_repeat = lookup_initial * (3 * 4 - 1);
        assert_eq!(spec.global_bytes, 13 * key + lookup_initial + (10 * 4 + 12 * 3 * 4 + 10 * 2) * row);
        assert_eq!(spec.repeated_read_bytes, (31 - 13) * key + lookup_repeat + 10 * 4 * row);
        assert_eq!(spec.regs_per_thread, 58);
        assert_eq!(spec.dynamic_barriers_per_cta, EventDemand::Exact(73));
        assert!(spec.instruction_demand.unresolved.is_empty());
        let empty = PrefillHistory::Segmented { cached: 0, fresh_last: 0 };
        assert_eq!(empty.tiled_barriers(1, 4, 8, 1, 1, TileOutput::MatrixRegisters { o_in_smem: true }, true), EventDemand::Exact(6));
        let no_cache = PrefillHistory::Segmented { cached: 0, fresh_last: 4 };
        assert_eq!(no_cache.tiled_barriers(4, 4, 8, 2, 1, TileOutput::Panel, true), EventDemand::Exact(22));
        let unknown = PrefillHistory::Variable {
            tokens: Extent::unbounded().probe(None), span_lookup: true,
        };
        assert_eq!(unknown.tiled_barriers(10, 4, 8, 1, 1, TileOutput::MatrixRegisters { o_in_smem: true }, true), EventDemand::Unresolved);
        let bounded = PrefillHistory::Variable {
            tokens: Extent::unbounded().probe(Some(5)), span_lookup: true,
        };
        // Bounded variable prefill (max 5 tokens, 1 tile step, span_lookup=true):
        // 1*5 per-step + (1 lookup + 2 setup + 4 merge-flush + 2 group) + 2 launch = Conditional(16).
        assert_eq!(bounded.tiled_barriers(10, 4, 8, 1, 1, TileOutput::MatrixRegisters { o_in_smem: true }, true), EventDemand::Conditional(16));
        assert_eq!(bounded.kv_traffic(10, 4, 1, 8).unwrap(), (120, 0, 80));
        let bounded_spec = simt_spec(
            &Fa2PrefillProblem { history: bounded, ..problem.clone() },
            &cfg,
            "bounded_var".into(),
            true,
        ).unwrap();
        assert_eq!(bounded_spec.instruction_demand.unresolved, crate::planner::MissingServiceRates::GUARDED_WORK);
        assert!(matches!(bounded_spec.dynamic_barriers_per_cta, EventDemand::Conditional(k) if k > 0));
    }

    #[test]
    fn prefill_history_counts_cached_queries_partial_tiles_and_empty_rows() {
        let causal = |tokens| PrefillHistory::Causal { last_row: Extent::exact_value(tokens as u64).probe(None) };
        assert_eq!(causal(4096).tile_visits(128, 1, 1), 516_160);
        assert_eq!(causal(128).tile_visits(128, 1, 1), 8_256);
        assert_eq!(causal(4096).tile_visits(1, 1, 1), 4_096);
        assert_eq!(causal(0).tile_visits(128, 1, 1), 0);
        assert_eq!(PrefillHistory::Uniform(4096).tile_visits(128, 1, 1), 524_288);
        let forecast = PrefillHistory::Variable { tokens: Extent::unbounded().probe(Some(4096)), span_lookup: true };
        assert_eq!(forecast.tile_visits(128, 1, 1), 524_288);
        // Last query of each four-row tile sees 9, 13 and 15 keys. The
        // initial 15 keys are distinct, each subsequent read is conditional.
        assert_eq!(causal(15).kv_traffic(10, 4, 2, 8).unwrap(), (15 * 8, (37 * 2 - 15) * 8, 0));
        let max = u64::from(u32::MAX);
        assert_eq!(causal(u32::MAX).tile_visits(u32::MAX, 1, 1), max * (max + 1) / 2);

        // Independent reference: enumerate tile ends and round each one.
        for rows in [1u32, 4, 9, 16, 17, 129] {
            for keys in [0u32, 1, 5, 15, 65, 128, 4096] {
                for q in [1u32, 4, 8, 16, 64] {
                    for kv in [1u32, 16, 32, 64] {
                        let expected: u64 = (0..rows).step_by(q as usize).map(|start| {
                            let end = (start + q).min(rows);
                            u64::from(keys.saturating_sub(rows - end).div_ceil(kv))
                        }).sum();
                        assert_eq!(causal(keys).tile_visits(rows, q, kv), expected);
                    }
                }
            }
        }
    }

    #[test]
    fn fa2_and_decode_for_device_spec_consume_handles_and_resource_graph() {
        let coop_atom = MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(64),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: Some(MatrixOperandLoaderConstraint {
                min_align_bytes: 16,
                pitch_multiple_bytes: 16,
                allowed_mappings: vec![MatrixAddressMapping::RowMajor {
                    transpose_supported: false,
                }],
            }),
            loader_b: None,
        };
        let mut loader = coop_atom.effective_loader_a();
        loader.pitch_multiple_bytes = 64;
        assert!(fa2_staged_loader_fits(&loader, 32, 16));
        assert!(!fa2_staged_loader_fits(&loader, 16, 16));
        assert!(!fa2_staged_loader_fits(&loader, 32, 4));
        let device_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x33; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::RequestableSet {
                    sizes: vec![32, 64],
                    require_full_subgroups: true,
                },
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![coop_atom],
                packed_dots: vec![],
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    workgroup_explicit_layout_16bit: true,
                    shader_int16: true,
                    shader_float16: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: vec![],
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 32,
                    max_regs_per_thread: 256,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 64 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
            },
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            OnChipHierarchySpec::default(),
        )
        .unwrap();

        let val_equiv = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &device_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };

        let fa2_problem = Fa2PrefillProblem {
            origin: "fa2_ds_test".to_string(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(128).probe(None),
            history: PrefillHistory::Causal { last_row: Extent::exact_value(512).probe(None) },
            num_kv_heads: Extent::exact_value(8).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(64).probe(None),
            head_dim_v: Extent::exact_value(64).probe(None),
            operand_bytes: 2,
        };
        for remove in 0..3 {
            let (id, mut caps, limits, dialect, hierarchy) = device_spec.clone().into_parts();
            match remove {
                0 => caps.storage.workgroup_explicit_layout_16bit = false,
                1 => caps.storage.shader_int16 = false,
                _ => caps.storage.shader_float16 = false,
            }
            let missing = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
            let missing_ctx = ProviderPlanContext { device: &missing, ..ctx };
            // Matrix FA2 requires all three storage capabilities (including shader_float16).
            assert!(propose_fa2_prefill_admitted(
                &fa2_problem, &missing, &missing_ctx, false, None,
            ).is_err(), "matrix support cannot substitute for missing storage capability {remove}");
            if remove < 2 {
                assert!(propose_fa2_prefill_frontier_for_device_spec(
                    &fa2_problem, &missing, &missing_ctx,
                ).is_err(), "SIMT FA2 cannot substitute for missing storage capability {remove}");
            } else {
                // Without shader_float16, SIMT FA2 remains legal (emulated u16/UnpackHalf2x16),
                // while Matrix FA2 (coopmat) is excluded.
                let simt_only = propose_fa2_prefill_frontier_for_device_spec(
                    &fa2_problem, &missing, &missing_ctx,
                ).expect("SIMT FA2 must stay legal without shader_float16");
                assert!(!simt_only.is_empty());
                assert!(simt_only.entries().all(|entry| matches!(
                    &entry.alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg))
                        if matches!(cfg.product, crate::FlashAttentionProduct::Simt) && !cfg.uses_coopmat()
                )), "without shader_float16, only FlashAttentionProduct::Simt candidates may be emitted");
            }
        }
        let fa2_frontier =
            propose_fa2_prefill_frontier_for_device_spec(&fa2_problem, &device_spec, &ctx)
                .expect("FA2 prefill DeviceSpec frontier must succeed");
        for entry in fa2_frontier.entries() {
            let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) =
                &entry.alternative.payload else { panic!("non-prefill candidate") };
            let spec = &entry.alternative.physical_spec;
            assert_eq!(spec.estimated_grid, [u64::from(128u32.div_ceil(cfg.layout.q_tile)), 8, 1]);
            let visible: u64 = (385..=512).sum();
            let layout = cfg.layout;
            let tiles: u64 = (0..128u32).step_by(cfg.layout.q_tile as usize)
                .map(|r| u64::from((384 + (r + cfg.layout.q_tile).min(128)).div_ceil(cfg.layout.kv_tile)))
                .sum();
            let groups = u64::from(4u32.div_ceil(cfg.layout.packed_g));
            let pairs = tiles * u64::from(layout.q_tile_eff) * u64::from(cfg.layout.kv_tile) * groups;
            assert!(pairs >= visible * 4);
            let rescale = if matches!(cfg.product, crate::FlashAttentionProduct::Simt) {
                (tiles - u64::from(128u32.div_ceil(cfg.layout.q_tile))) * groups * 8 * 16 * 64
            } else { 0 };
            assert_eq!(spec.total_flops(), (pairs * 8 * 2 * (64 + 64) + rescale) as f64);
            assert_eq!(spec.l2_bytes, 0);
            assert!(spec.repeated_read_bytes > 0);
        }
        let coop_alt = fa2_frontier
            .alternatives
            .iter()
            .map(|&id| fa2_frontier.arena.get(id))
            .find(|a| {
                matches!(
                    &a.alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(
                        cfg
                    )) if cfg.uses_coopmat() && cfg.subgroup_width() == 64
                )
            })
            .expect("coopmat subgroup_width=64 candidate must be emitted from handle");
        for tensor in [fa2_problem.k_tensor, fa2_problem.v_tensor] {
            assert!(coop_alt.alternative.bind_requirements.contains(&TensorBindRequirement {
                tensor,
                requirement: BindRequirement::VulkanCoopMatScope { subgroup_size: 64 },
            }));
        }
        assert!(!coop_alt.alternative.bind_requirements.iter().any(|req| {
            matches!(req.requirement, BindRequirement::AlignedStride { .. })
        }), "MMA loaders read staged tiles, not the external tensor pitches");

        let decode_problem = DecodeAttentionProblem {
            origin: "decode_ds_test".to_string(),
            head_dim_expr: SymExpr::Const(128),
            head_dim: Extent::exact_value(128).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(8).probe(None),
            kv_seq_len: Extent::exact_value(1024).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: OperandFormat::from_registry_name("f16").unwrap(),
            v_format: OperandFormat::from_registry_name("f16").unwrap(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(0),
            v_tensor: TensorId(1),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let decode_res =
            propose_decode_attention_frontier_for_device_spec(&decode_problem, &device_spec, &ctx)
                .expect("Decode DeviceSpec frontier must succeed");

        // Empty history still executes the output epilogue. A symbolic
        // reduction of known current length zero has no QK or PV work.
        let empty_prefill = propose_fa2_prefill_frontier_for_device_spec(
            &Fa2PrefillProblem { history: PrefillHistory::Uniform(0), ..fa2_problem.clone() },
            &device_spec,
            &ctx,
        ).expect("prefill with empty history");
        let empty_decode = propose_decode_attention_frontier_for_device_spec(
            &DecodeAttentionProblem {
                kv_seq_len: Extent::unbounded().probe(Some(0)),
                ..decode_problem.clone()
            },
            &device_spec,
            &ctx,
        ).expect("decode with empty history");
        for frontier in [&empty_prefill, &empty_decode] {
            assert!(!frontier.alternatives.is_empty());
            for entry in frontier.entries() {
                let spec = &entry.alternative.physical_spec;
                assert_eq!(spec.total_flops(), 0.0);
                assert!(spec.global_bytes > 0);
            }
        }
        let mut saw_split = false;
        let mut saw_direct = false;
        let mut saw_cooperative = false;
        for record in decode_res.entries() {
            let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) =
                &record.alternative.payload
            else {
                panic!("unexpected decode payload");
            };
            if cfg.uses_split_merge_launch() {
                saw_split = true;
                // Reconstruct the physical arena for each launch, including
                // the empty arena for an ordinary one-subgroup reduction.
                assert_eq!(record.launch_scratch.len(), 2);
                for (arena, spec) in record.launch_scratch.iter().zip(record.alternative.launch_specs()) {
                    let solved = solve_launch_local_layout(&arena.local_temps, spec.smem_bytes, &|_| None)
                        .expect("each launch must fit its own allocation budget");
                    assert_eq!(solved.layout, arena.layout);
                    assert_eq!(arena.layout.total_smem_bytes, spec.smem_bytes);
                }
                if cfg.execution == DecodeExecution::CooperativeSplit {
                    assert!(record.alternative.selected_planes.is_empty());
                    for launch in &record.launch_scratch {
                        assert!(launch.local_temps.is_empty());
                        assert!(launch.derived_fences.is_empty());
                        assert_eq!(launch.layout.total_smem_bytes, 0);
                    }
                    saw_cooperative = true;
                }
                assert_eq!(record.internal_edges, [DagMaterializationEdge::ordering(0, 1)]);
                let partials = 4 * 8 * u64::from(cfg.split_count) * (128 + 2) * 4;
                assert_eq!(record.internal_global_bytes, partials);
                assert_eq!(record.resources.dram_bytes, record.alternative.physical_spec.uncached_global_bytes());
            } else {
                saw_direct = true;
                assert_eq!(cfg.split_count, 1);
                assert_eq!(record.alternative.launch_specs().len(), 1);
                assert!(record.internal_edges.is_empty());
                assert_eq!(record.internal_global_bytes, 0);
            }
        }
        assert!(saw_split);
        assert!(saw_cooperative, "exercise generic split lowering");
        assert!(saw_direct, "long KV must still admit a single-launch continuation");

        // A 128-wide prologue tile, a per-subgroup auxiliary tile, and an
        // epilogue tile belong to distinct launches. Check simultaneous spans
        // against independent counts and verify a missing loop witness.
        let scratch = RegisterSplitScratch { aux_pro: 1, aux_kv: 1, epi: 1, distinct_v: true };
        let visits = DecodeVisitProvenance::from_problem_proven_uniform(&decode_problem);
        let staged_hw = decode_hardware_context(
            &device_spec,
            visits,
            Some(&scratch),
            None,
            None,
            None,
            DecodeActivationSource::UninspectedStaticLegality,
        );
        let staged = propose_decode_attention_frontier_inner(
            &decode_problem, &staged_hw, &ctx,
        ).unwrap();
        let pair = staged.entries().find(|record| matches!(
            record.alternative.payload,
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(c))
                if c.w_cap == Some(128) && c.num_sg == 2
        )).expect("auxiliary token staging on two subgroups");
        let partial = &pair.launch_scratch[0].layout;
        let merge = &pair.launch_scratch[1].layout;
        assert_eq!(partial.len_of("ad_paux0"), 512);
        assert_eq!(partial.len_of("ad_kaux0"), 1024);
        // Two subgroup partials persist alongside all register staging.
        // The merge always runs within one subgroup.
        assert_eq!(partial.len_of(crate::scratch::CTA_REDUCE_PARTIALS), 8);
        assert_eq!(partial.total_smem_bytes, 3 * 1024 + 512 + 16 + 8);
        assert!(merge.allocation(crate::scratch::CTA_REDUCE_PARTIALS).is_none());
        assert_eq!(scratch.partial_budget_bytes(128, 64, 32, 520), Some(0));
        assert_eq!(scratch.partial_budget_bytes(128, 32, 32, 520), Some(8));
        assert_eq!(merge.len_of("adm_epi0"), 512);
        assert_eq!(merge.total_smem_bytes, 2 * 512 + 32);
        let ordinary_hw = decode_hardware_context(
            &device_spec,
            visits,
            None,
            None,
            None,
            None,
            DecodeActivationSource::UninspectedStaticLegality,
        );
        let ordinary = propose_decode_attention_frontier_inner(
            &decode_problem, &ordinary_hw, &ctx,
        ).unwrap();
        assert!(ordinary.entries().all(|record| matches!(
            record.alternative.payload,
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(c))
                if !matches!(c.execution, DecodeExecution::RegisterSplit(_))
        )));

        // Hard limit enforcement via `DeviceSpec::check_launch_limits` BEFORE search:
        // cap `max_grid_dim[2] = 4` so `split_count > 4` candidates are rejected cleanly
        // while `group_heads = 4` merge grid and `split_count <= 4` partial grids stay legal.
        let mut grid_limited = device_spec.limits().clone();
        grid_limited.max_grid_dim = [65535, 65535, 4];
        let grid_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x34; 16]),
            device_spec.capabilities().clone(),
            grid_limited,
            device_spec.dialect_floor(),
            OnChipHierarchySpec::default(),
        )
        .unwrap();
        let grid_ctx = ProviderPlanContext {
            device: &grid_spec,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let limited_res =
            propose_decode_attention_frontier_for_device_spec(&decode_problem, &grid_spec, &grid_ctx)
                .expect("split_count <= 4 candidates remain legal");
        assert!(
            limited_res
                .alternatives
                .iter()
                .map(|&id| limited_res.arena.get(id))
                .all(|a| match a.alternative.payload {
                    TypedOpExecutionPayload::ReduceAttention(
                        ReduceAttentionPayload::DecodeSplitKv(cfg),
                    ) => cfg.split_count <= 4,
                    _ => true,
                }),
            "Decode candidates with split_count > max_grid_dim[2] must be rejected by DeviceSpec::check_launch_limits"
        );
        for splits in 2..=4 {
            assert!(limited_res.entries().any(|entry| matches!(entry.alternative.payload,
                TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg))
                    if cfg.split_count == splits)));
        }

        // Symbolic ranking estimates MUST NEVER trigger hard grid-limit rejections,
        // emit `w_cap: Some(_)` / `ExtentAtMost` obligations, or prove `DirectLaneRegister`.
        let mut kv_grid_limited = device_spec.limits().clone();
        kv_grid_limited.max_grid_dim = [2, 65535, 65535];
        let kv_grid_spec = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x35; 16]),
            device_spec.capabilities().clone(),
            kv_grid_limited,
            device_spec.dialect_floor(),
            OnChipHierarchySpec::default(),
        )
        .unwrap();
        let kv_grid_ctx = ProviderPlanContext {
            device: &kv_grid_spec,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let sym_problem = DecodeAttentionProblem {
            origin: "decode_symbolic_ranking_only".to_string(),
            head_dim_expr: SymExpr::Param(seismic_loop_ir::ValId(0)),
            head_dim: Extent::unbounded().probe(Some(128)),
            group_heads: Extent::unbounded().probe(Some(4)),
            num_kv_heads: Extent::unbounded().probe(Some(8)),
            kv_seq_len: Extent::unbounded().probe(Some(256)),
            batch_m: Extent::unbounded().probe(Some(1)),
            k_format: OperandFormat::from_registry_name("f16").unwrap(),
            v_format: OperandFormat::from_registry_name("f16").unwrap(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(0),
            v_tensor: TensorId(1),
            origin_align_bytes: 1,
            origin_byte_offset: 0,
        };
        let unknown = DecodeAttentionProblem {
            kv_seq_len: Extent::unbounded().probe(None),
            ..sym_problem.clone()
        };
        let unpriced = propose_decode_attention_frontier_for_device_spec(
            &unknown, &kv_grid_spec, &kv_grid_ctx,
        ).expect("missing history cannot exclude feasible execution");
        assert!(!unpriced.cuts.is_empty());
        let mut families = [false; 2];
        for rec in unpriced.entries() {
            assert!(rec.local_cost_ns.is_infinite());
            assert!(rec.alternative.physical_spec.is_symbolic());
            assert!(rec.alternative.launch_specs().iter().all(|spec| spec.is_symbolic()));
            let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) =
                rec.alternative.payload else { panic!("expected decode payload") };
            families[usize::from(cfg.uses_split_merge_launch())] = true;
        }
        assert_eq!(families, [true, true]);
        // Even with `max_grid_dim[0] = 2` (below guessed `num_kv_heads = 8`), symbolic
        // `num_kv_heads` must NOT be rejected by static grid-limit checks.
        let sym_res = propose_decode_attention_frontier_for_device_spec(
            &sym_problem,
            &kv_grid_spec,
            &kv_grid_ctx,
        )
        .expect("symbolic decode attention must not be rejected on guessed ranking dims");
        assert!(
            !sym_res.alternatives.is_empty(),
            "symbolic decode attention must retain feasible generic candidates"
        );
        for &id in &sym_res.alternatives {
            let rec = sym_res.arena.get(id);
            let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) =
                rec.alternative.payload
            else {
                panic!("expected DecodeSplitKv payload");
            };
            assert_eq!(
                cfg.w_cap, None,
                "symbolic head_dim must only admit generic w_cap: None candidates"
            );
            assert!(
                !cfg.register_plan().is_some_and(|plan| plan.direct_kv_regs),
                "symbolic head_dim must not prove DirectLaneRegister from a guessed ranking probe"
            );
            assert!(
                !rec.alternative
                    .proof_obligations
                    .iter()
                    .any(|ob| matches!(ob, ProofObligation::ExtentAtMost { .. })),
                "symbolic head_dim must emit zero ExtentAtMost obligations: {:?}",
                rec.alternative.proof_obligations
            );
        }
    }

    #[test]
    fn fa2_prefill_w9_1_reg_accounting_and_warp_util_and_decode_symbolic_t_winners() {
        use seismic_operand::recipe::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport, StorageCapabilities, SubgroupContract, SubgroupOps,
        };
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
            MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
            SharedPoolSpec,
        };

        let make_atom = |m: u32, n: u32, k: u32, layout: MatrixLayoutTransparency| MatrixAtomSpec {
            m,
            n,
            k,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let make_spec = |id_byte: u8,
                         num_sms: u32,
                         _vec_tflops: f64,
                         _tc_tflops: f64,
                         _dram_bw: f64,
                         _l2_bw: f64,
                         l2_bytes: u64,
                         smem: u32,
                         union_tax: f64,
                         max_regs: u32,
                         reg_gran: u32,
                         max_ctas: u32,
                         max_warps: u32,
                         atoms: Vec<MatrixAtomSpec>,
                         dialect: DialectVersionFloor| {
            let shared_pool_id = if union_tax > 0.0 { Some(0u16) } else { None };
            let wg_backing = if union_tax > 0.0 {
                MemoryBackingKind::SharedCapacity
            } else {
                MemoryBackingKind::Dedicated
            };
            let shared_pools = if union_tax > 0.0 {
                vec![SharedPoolSpec {
                    id: 0,
                    total_bytes: 144 * 1024,
                    register_union_tax: union_tax,
                }]
            } else {
                Vec::new()
            };
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([id_byte; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::GuaranteedFixed(32),
                    subgroup_ops: SubgroupOps::FULL,
                    matrix_atoms: atoms,
                    packed_dots: Vec::new(),
                    storage: StorageCapabilities {
                        workgroup_explicit_layout_16bit: true,
                        shader_int16: true,
                        shader_float16: true,
                        ..StorageCapabilities::default()
                    },
                    float_controls: Default::default(),
                    execution_mode_edges: Vec::new(),
                },
                HardExecutionLimits {
                    max_threads_per_cta: 1024,
                    max_local_size: [1024, 1024, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: max_ctas,
                        max_warps_per_sm: max_warps,
                        max_regs_per_thread: max_regs,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: reg_gran,
                    }),
                    max_smem_bytes_per_cta: smem,
                    max_static_smem_bytes_per_cta: if matches!(
                        dialect,
                        DialectVersionFloor::CudaPtx { .. }
                    ) {
                        smem.min(48 * 1024)
                    } else {
                        smem
                    },
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 256,
                    supports_in_dispatch_host_poll: true,
                    max_subgroups_per_cta: None,
                },
                dialect,
                OnChipHierarchySpec {
                    memory_levels: vec![
                        MemoryLevelSpec {
                            role: seismic_operand::MemoryLevelRole::Workgroup,
                            level_name: "workgroup".into(),
                            backing: wg_backing,
                            capacity_bytes: Some(u64::from(smem)),
                            shared_pool_id,
                        },
                        MemoryLevelSpec {
                            role: seismic_operand::MemoryLevelRole::L2,
                            level_name: "l2".into(),
                            backing: MemoryBackingKind::CacheBacked,
                            capacity_bytes: Some(l2_bytes),
                            shared_pool_id: None,
                        },
                        MemoryLevelSpec {
                            role: seismic_operand::MemoryLevelRole::Dram,
                            level_name: "dram".into(),
                            backing: MemoryBackingKind::Dedicated,
                            capacity_bytes: None,
                            shared_pool_id: None,
                        },
                    ],
                    shared_pools,
                    host_numa_node: HostNode::Node(0),
                    execution_domain_ids: (0..num_sms).collect(),
                },
            )
            .unwrap()
        };

        let sg8 = make_atom(8, 8, 8, MatrixLayoutTransparency::ExplicitLaneMap);
        let nax32 = make_atom(32, 32, 32, MatrixLayoutTransparency::OpaqueCooperative);
        let mma16x8x16 = make_atom(16, 8, 16, MatrixLayoutTransparency::ExplicitLaneMap);
        let coop16x16x16 = make_atom(16, 16, 16, MatrixLayoutTransparency::OpaqueCooperative);
        let vk_rdna3 = make_spec(
            0x71,
            54,
            40.0,
            80.0,
            576.0,
            1600.0,
            64 * 1024 * 1024,
            64 * 1024,
            0.0,
            256,
            8,
            16,
            32,
            vec![coop16x16x16],
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
        );

        let apple9 = make_spec(
            0xA9,
            20,
            10.0,
            20.0,
            240.0,
            1000.0,
            24 * 1024 * 1024,
            32 * 1024,
            1.0,
            128,
            4,
            8,
            32,
            vec![sg8.clone()],
            DialectVersionFloor::MetalMsl {
                gpu_family: 9,
                msl_major: 3,
                msl_minor: 2,
            },
        );
        let apple10_nax = make_spec(
            0xAA,
            20,
            12.0,
            40.0,
            273.0,
            1200.0,
            24 * 1024 * 1024,
            32 * 1024,
            1.0,
            128,
            4,
            8,
            32,
            vec![nax32, sg8],
            DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
        );
        let sm86 = make_spec(
            0x86,
            82,
            35.6,
            142.0,
            936.0,
            2800.0,
            6 * 1024 * 1024,
            100 * 1024,
            0.0,
            255,
            8,
            16,
            48,
            vec![mma16x8x16.clone()],
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
        );
        let sm120 = make_spec(
            0xC0,
            170,
            104.8,
            419.0,
            1792.0,
            5600.0,
            96 * 1024 * 1024,
            100 * 1024,
            0.0,
            255,
            8,
            16,
            48,
            vec![mma16x8x16],
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
        );

        let val_equiv = ValEquiv::default();
        let fa2_d64 = Fa2PrefillProblem {
            origin: "fa2_d64".into(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(512).probe(None),
            history: PrefillHistory::Causal { last_row: Extent::exact_value(512).probe(None) },
            num_kv_heads: Extent::exact_value(4).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(64).probe(None),
            head_dim_v: Extent::exact_value(64).probe(None),
            operand_bytes: 2,
        };
        let fa2_gemma_d256 = Fa2PrefillProblem {
            origin: "fa2_gemma_d256".into(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(512).probe(None),
            history: PrefillHistory::Causal { last_row: Extent::exact_value(512).probe(None) },
            num_kv_heads: Extent::exact_value(8).probe(None),
            group_heads: Extent::exact_value(2).probe(None),
            head_dim_k: Extent::exact_value(256).probe(None),
            head_dim_v: Extent::exact_value(256).probe(None),
            operand_bytes: 2,
        };

        let (vk_id, mut vk_caps, vk_limits, vk_dialect, vk_hier) = vk_rdna3.clone().into_parts();
        vk_caps.subgroup = SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        };
        for a in &mut vk_caps.matrix_atoms {
            a.required_subgroup_size = None;
        }
        let vk_v710 = DeviceSpec::try_new(vk_id, vk_caps, vk_limits, vk_dialect, vk_hier).unwrap();
        let fa2_lfm3_v710_sym = Fa2PrefillProblem {
            origin: "fa2_lfm3_v710_sym".into(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(512).probe(None),
            history: PrefillHistory::Causal { last_row: Extent::exact_value(512).probe(None) },
            num_kv_heads: Extent::exact_value(8).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(64).probe(None),
            head_dim_v: Extent::unbounded().probe(Some(64)),
            operand_bytes: 2,
        };

        for (label, dev, prob) in [
            ("Apple9_W64", &apple9, &fa2_d64),
            ("Apple10_NAX_W64", &apple10_nax, &fa2_d64),
            ("CUDA_sm86_W64", &sm86, &fa2_d64),
            ("CUDA_sm120_W256_Gemma", &sm120, &fa2_gemma_d256),
            ("Vulkan_RDNA3_W64", &vk_rdna3, &fa2_d64),
            ("Vulkan_V710_Req32_64_W64", &vk_v710, &fa2_d64),
            ("Vulkan_V710_Req32_64_Sym", &vk_v710, &fa2_lfm3_v710_sym),
        ] {
            let ctx = ProviderPlanContext {
                device: dev,
                val_equiv: &val_equiv,
                is_prefill: true,
                exact_precision: false,
            };
            let frontier = propose_fa2_prefill_frontier_for_device_spec(prob, dev, &ctx)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let (win_id, _) = frontier.select_with_continuation_cost(|_| 0.0).unwrap();
            let win = frontier.get(win_id);
            let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) =
                &win.alternative.payload
            else {
                panic!("{label}: expected Fa2Prefill payload");
            };
            let warps = cfg.layout.block_threads / cfg.subgroup_width().max(1);
            eprintln!(
                "[FA2_WINNER] {label}: id={} q={} kv={} g={} w_chunk={} res_w={} warps={} block={} smem={}B regs={}+{} mma={:?}",
                win.alternative.physical_spec.id,
                cfg.layout.q_tile,
                cfg.layout.kv_tile,
                cfg.layout.packed_g,
                cfg.layout.q_smem_w,
                cfg.layout.resident_w,
                warps,
                cfg.layout.block_threads,
                win.alternative.physical_spec.smem_bytes,
                win.alternative.physical_spec.regs_per_thread,
                win.alternative.physical_spec.union_tax_extra_regs,
                match &cfg.product { crate::FlashAttentionProduct::Matrix(m) => Some((m.m, m.n, m.k)), crate::FlashAttentionProduct::Simt => None },
            );
            // A synthetic device lacks the measured evidence to privilege
            // a particular occupancy. Require the four-warp resident option
            // and check that replay never selects a more costly launch.
            let resident = frontier.entries().filter(|entry| {
                let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(c))
                    = &entry.alternative.payload else { return false; };
                c.layout.num_subgroups == 4 && c.layout.resident_w > 0
                    && c.layout.resident_w >= prob.head_dim_v.point_u32().unwrap()
            }).min_by(|a, b| a.local_cost_ns.total_cmp(&b.local_cost_ns))
                .unwrap_or_else(|| panic!("{label}: no resident four-warp FA2 plan"));
            assert!(win.local_cost_ns <= resident.local_cost_ns, "{label}");
            assert_eq!(cfg.layout.num_subgroups, warps);
            assert_eq!(win.local_layout.total_smem_bytes, win.alternative.physical_spec.smem_bytes);
        }

        // LFM3 DecodeSplitKv (`W=64, G=4, KV=4`, AffineK8/AffineV4, symbolic T) on Apple9 & sm_86.
        let lfm3_decode = DecodeAttentionProblem {
            origin: "lfm3_decode_w64_sym_t".into(),
            head_dim_expr: SymExpr::Const(64),
            head_dim: Extent::exact_value(64).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::unbounded().probe(Some(256)),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: OperandFormat::from_registry_name("AffineK8").unwrap(),
            v_format: OperandFormat::from_registry_name("AffineV4").unwrap(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(0),
            v_tensor: TensorId(1),
            origin_align_bytes: 4,
            origin_byte_offset: 0,
        };
        for (label, dev) in [("Apple9_LFM3_Decode", &apple9), ("CUDA_sm86_LFM3_Decode", &sm86)] {
            let ctx = ProviderPlanContext {
                device: dev,
                val_equiv: &val_equiv,
                is_prefill: false,
                exact_precision: false,
            };
            let res = propose_decode_attention_frontier_for_device_spec(&lfm3_decode, dev, &ctx)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(!res.cuts.is_empty(), "{label}: symbolic T keeps its open domain");
            for num_sg in [1, 2, 4] {
                assert!(res.entries().any(|record| matches!(
                    record.alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg))
                        if cfg.register_plan().is_some_and(|plan| plan.direct_kv_regs)
                            && cfg.num_sg == num_sg && cfg.split_count == 3
                )), "{label}: missing register split with {num_sg} subgroups");
            }
        }
    }

    #[test]
    fn decode_split_kv_w512_gemma4_cuda_sm120_direct_kv_regs_zero_barriers() {
        use seismic_operand::{
            DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits, HostNode,
            MemoryBackingKind, MemoryLevelSpec, OnChipHierarchySpec, PhysicalIdentity,
        };

        let sm120 = DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x59; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: Vec::new(),
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_subgroups_per_cta: None,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm: 32,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: 96 * 1024,
                max_static_smem_bytes_per_cta: 48 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec {
                memory_levels: vec![
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Workgroup,
                        level_name: "workgroup".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: Some(96 * 1024),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::L2,
                        level_name: "l2".into(),
                        backing: MemoryBackingKind::CacheBacked,
                        capacity_bytes: Some(96 * 1024 * 1024),
                        shared_pool_id: None,
                    },
                    MemoryLevelSpec {
                        role: seismic_operand::MemoryLevelRole::Dram,
                        level_name: "dram".into(),
                        backing: MemoryBackingKind::Dedicated,
                        capacity_bytes: None,
                        shared_pool_id: None,
                    },
                ],
                shared_pools: Vec::new(),
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..170).collect(),
            },
        )
        .unwrap();

        let val_equiv = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &sm120,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let w_expr = SymExpr::Const(512);
        let problem = DecodeAttentionProblem {
            origin: "gemma4_global_w512_decode".to_string(),
            head_dim_expr: w_expr.clone(),
            head_dim: Extent::exact_value(512).probe(None),
            group_heads: Extent::exact_value(2).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::exact_value(2048).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: OperandFormat::from_registry_name("f16").unwrap(),
            v_format: OperandFormat::from_registry_name("f16").unwrap(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(0),
            v_tensor: TensorId(1),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };

        let res = propose_decode_attention_frontier_for_device_spec(&problem, &sm120, &ctx)
            .expect("Gemma-4 W=512 decode frontier on CUDA sm_120 must succeed");
        // One G head fits the provisional register file at 32 warps.
        // The two-head live payload exceeds the resident allowance, but only
        // loading this program can establish occupancy and local traffic.
        let wide = |g_tile| res.entries().filter(move |record| matches!(
            record.alternative.payload,
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg))
                if cfg.w_cap == Some(512) && cfg.num_sg == 32 && cfg.g_tile == g_tile
                    && matches!(cfg.execution, DecodeExecution::RegisterSplit(plan) if plan.direct_kv_regs)
        ));
        let splits = |g| wide(g).map(|record| record.alternative.physical_spec.estimated_grid[2])
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(splits(2), splits(1));
        let pair = wide(2).find(|record| record.alternative.physical_spec.estimated_grid[2] == 2)
            .expect("keep the first split even when estimated occupancy is zero");
        use crate::planner::{
            DagLaunchNode, DagPlanCandidate, MissingServiceRates, evaluate_dag_plan_critical_path,
            evaluate_physical_candidates,
        };
        let mut dag = DagPlanCandidate {
            id: pair.alternative.physical_spec.id.clone(),
            nodes: pair.alternative.launch_specs().into_iter().map(|launch| DagLaunchNode {
                id: launch.id.clone(), launch, residency: None,
            }).collect(),
            edges: pair.internal_edges.clone(),
            exchanges: Vec::new(),
        };
        let partial = &dag.nodes[0].launch;
        // Two heads each retain 16 Q and 16 output elements, m and l.
        // K and V reuse the same 16-element stripe.
        assert_eq!((partial.block_threads, partial.regs_per_thread), (1024, 2 * (16 + 16 + 2) + 16));
        assert_eq!(partial.smem_bytes, 65_792);
        let sm120_physics = seismic_operand::DevicePhysics::test_fixture(&sm120, |_| Ok(1.0))
            .expect("valid sm120 physics fixture");
        // The same vector as an asserted allocation still fails.
        assert!(evaluate_physical_candidates(std::slice::from_ref(partial), &sm120_physics).is_err());
        let estimate = evaluate_dag_plan_critical_path(&dag, &sm120_physics).expect("partial and merge");
        assert_eq!(estimate.node_costs().len(), 2);
        assert!(estimate.node_costs()[0].service_load.missing
            .contains(MissingServiceRates::REGISTER_RESIDENCY));
        assert!(estimate.predicted_us().is_err());
        // Static hardware limits remain mandatory before driver feedback.
        dag.nodes[0].launch.block_threads += 32;
        assert!(evaluate_dag_plan_critical_path(&dag, &sm120_physics).is_err());

        let best = res.entries().find(|record| matches!(
            record.alternative.payload,
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg))
                if cfg.w_cap == Some(512) && cfg.split_count == 3
        )).expect("must preserve bounded W=512, split=3");
        let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(cfg)) =
            best.alternative.payload
        else {
            panic!("expected DecodeSplitKv payload");
        };

        assert_eq!(
            cfg.w_cap,
            Some(512),
            "W=512 Gemma-4 global decode must select bounded w_cap=Some(512), not generic fallback"
        );
        assert!(cfg.register_plan().unwrap().direct_kv_regs);
        assert!(
            best.derived_fences
                .iter()
                .all(|f| f.scope != DerivedFenceScope::Device),
            "W=512 decode must emit 0 Device (membar.gl) fences"
        );
        assert!(
            best.launch_scratch[0].layout.allocation("ad_v").is_none(),
            "direct_kv_regs must allocate 0 KV SMEM staging buffers"
        );
        assert!(
            best.alternative.proof_obligations.iter().any(|ob| matches!(
                ob,
                ProofObligation::ExtentAtMost { expr, max_cap: 512, .. } if *expr == w_expr
            )),
            "w_cap=Some(512) must emit ProofObligation::ExtentAtMost(512)"
        );

        // OnlineSoftmaxDecodePlan::derive must admit W=512 on sg=32 (g_tile=1, 66 <= 68)
        // and sg=64 (g_tile=2, 52 <= 68), preserve symbolic-W default 256, and reject
        // infeasible (W=512, sg=16) with None instead of disguising 0 feasible G as 1.
        let plan_sg32 = crate::OnlineSoftmaxDecodePlan::derive(Some(512), Some(2), 128, 32, 8, true)
            .expect("W=512 sg=32 must derive cleanly");
        assert_eq!(plan_sg32.w_cap, 512);
        assert_eq!(plan_sg32.k_elems(), 16);
        assert_eq!(plan_sg32.g_tile, 1);
        assert!(plan_sg32.w_proven_within_cap);
        assert!(plan_sg32.direct_kv_regs);

        let plan_sg64 = crate::OnlineSoftmaxDecodePlan::derive(Some(512), Some(2), 256, 64, 8, true)
            .expect("W=512 sg=64 must derive cleanly");
        assert_eq!(plan_sg64.w_cap, 512);
        assert_eq!(plan_sg64.k_elems(), 8);
        assert_eq!(plan_sg64.g_tile, 2);

        let plan_sym = crate::OnlineSoftmaxDecodePlan::derive(None, Some(2), 128, 32, 8, false)
            .expect("symbolic W must preserve 256 default");
        assert_eq!(plan_sym.w_cap, crate::DECODE_W_SYMBOLIC_DEFAULT_CAP);
        assert!(!plan_sym.w_proven_within_cap);

        assert!(
            crate::OnlineSoftmaxDecodePlan::derive(Some(512), Some(2), 128, 16, 8, true).is_none(),
            "infeasible (W=512, sg=16) must return None rather than clamping 0 feasible G to 1"
        );

        // Verify cross-warp merge scratch ownership in OnlineSoftmaxDecodePlan + provider:
        // 1. Direct-register multi-warp winner must explicitly place `ad_k`
        //    in the partial launch before candidate selection.
        if cfg.num_sg > 1 {
            assert!(
                best.launch_scratch[0].layout.allocation("ad_k").is_some(),
                "direct_kv_regs multi-warp decode must place ad_k in the partial launch"
            );
        }

        // 2. Single-owner merge chunking & infeasible SMEM budget rejection (zero 0 -> 1 clamp):
        //    W=512, num_sg=8, sg=32 -> k_elems=16, one_k_all_warps=1024 B, warp_ml=64 B.
        //    - 16 KiB budget -> avail_for_k=16320 -> merge_k_chunk=8, merge_passes=2, merge_smem=8192 B.
        //    - 32 KiB budget -> avail_for_k=32704 -> merge_k_chunk=16, merge_passes=1, merge_smem=16384 B.
        //    - 1024 B budget for W=128, num_sg=8, sg=32 -> qh (512 B) fits, but 1 merge slice
        //      (1024 B) exceeds avail_for_k (960 B) -> MUST return None, never clamp 0 to 1!
        let plan_16k = crate::OnlineSoftmaxDecodePlan::derive_for_device_budget(
            Some(512),
            Some(2),
            256,
            32,
            8,
            true,
            16 * 1024,
            crate::OnlineSoftmaxDecodePlan::decode_max_live_scalars_for_reg_limit(255),
        )
        .expect("W=512 8-warp on 16 KiB budget must derive 2-pass merge");
        assert_eq!(plan_16k.g_tile, 2, "CUDA max_regs=255 must allow g_tile=2 on W=512");
        assert_eq!(plan_16k.merge_k_chunk, 8);
        assert_eq!(plan_16k.merge_passes, 2);
        assert_eq!(plan_16k.merge_smem_bytes, 8192);

        let plan_32k = crate::OnlineSoftmaxDecodePlan::derive_for_device_budget(
            Some(512),
            Some(2),
            256,
            32,
            8,
            true,
            32 * 1024,
            crate::OnlineSoftmaxDecodePlan::decode_max_live_scalars_for_reg_limit(255),
        )
        .expect("W=512 8-warp on 32 KiB budget must derive 1-pass merge");
        assert_eq!(plan_32k.merge_k_chunk, 16);
        assert_eq!(plan_32k.merge_passes, 1);
        assert_eq!(plan_32k.merge_smem_bytes, 16384);
        assert!(
            plan_32k.epilogue_merge_barriers() < plan_16k.epilogue_merge_barriers(),
            "1-pass merge must price fewer barriers than 2-pass merge"
        );

        assert!(
            crate::OnlineSoftmaxDecodePlan::derive_for_device_budget(
                Some(128),
                Some(2),
                256,
                32,
                8,
                true,
                1024,
                crate::DECODE_MAX_LIVE_SCALARS,
            )
            .is_none(),
            "infeasible merge scratch budget (avail_for_k=960 < one_k_all_warps=1024) must return None instead of clamping 0 to 1"
        );

        // 3. SM-scaled split_candidates on wide 170-SM RTX 5090 (KV=2, G=8, T=2048):
        //    must expose split_count > 16 (up to 64 for T=2048) to saturate 170 SMs.
        let wide_problem = DecodeAttentionProblem {
            group_heads: Extent::exact_value(8).probe(None),
            num_kv_heads: Extent::exact_value(2).probe(None),
            kv_seq_len: Extent::exact_value(2048).probe(None),
            ..problem.clone()
        };
        let wide_res = propose_decode_attention_frontier_for_device_spec(&wide_problem, &sm120, &ctx)
            .expect("170-SM wide decode frontier must succeed");
        let max_split_proposed = wide_res
            .alternatives
            .iter()
            .filter_map(|&id| match wide_res.get(id).alternative.payload {
                TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(
                    c,
                )) => Some(c.split_count),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        assert!(
            max_split_proposed >= 32,
            "170-SM RTX 5090 with KV=2, T=2048 must propose split_count >= 32, got {max_split_proposed}"
        );

        // A single-subgroup W=512 partial fits exactly at 2048 B.
        // The pair must independently admit the merge's 2080 B footprint.
        assert!(
            crate::OnlineSoftmaxDecodePlan::derive_for_device_budget(
                Some(512),
                Some(2),
                32,
                32,
                8,
                true,
                1536,
                crate::DECODE_MAX_LIVE_SCALARS,
            )
            .is_none(),
            "W=512 num_sg=1 with remaining SMEM 1536 B (< 2048 B qh staging) must return None"
        );
        let plan_1sg_exact = crate::OnlineSoftmaxDecodePlan::derive_for_device_budget(
            Some(512),
            Some(2),
            32,
            32,
            8,
            true,
            2048,
            crate::DECODE_MAX_LIVE_SCALARS,
        )
        .expect("W=512 num_sg=1 with exact 2048 B SMEM must derive cleanly");
        assert_eq!(plan_1sg_exact.num_sg, 1);
        assert_eq!(plan_1sg_exact.merge_smem_bytes, 0);
        assert_eq!(plan_1sg_exact.k_smem_bytes(), 2048);

        let make_1sg_device = |max_smem: u32, reserved_smem: u32| {
            let mut limits = sm120.limits().clone();
            limits.max_threads_per_cta = 32;
            limits.max_local_size = [32, 32, 32];
            limits.max_smem_bytes_per_cta = max_smem;
            limits.max_static_smem_bytes_per_cta = max_smem;
            limits.reserved_smem_bytes_per_cta = reserved_smem;
            DeviceSpec::try_new(
                sm120.device_id().clone(),
                sm120.capabilities().clone(),
                limits,
                sm120.dialect_floor().clone(),
                sm120.hierarchy().clone(),
            )
            .expect("valid 1-subgroup DeviceSpec")
        };

        // Remaining CTA SMEM = 2048 - 512 = 1536 B (< 2048 B required for W=512 `ad_k`).
        let tight_1sg = make_1sg_device(2048, 512);
        let tight_ctx = ProviderPlanContext {
            device: &tight_1sg,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        if let Ok(tight_res) =
            propose_decode_attention_frontier_for_device_spec(&problem, &tight_1sg, &tight_ctx)
        {
            let has_w512 = tight_res.alternatives.iter().any(|&id| {
                matches!(
                    tight_res.get(id).alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(
                        ReduceAttentionPayload::DecodeSplitKv(c)
                    ) if c.w_cap == Some(512)
                )
            });
            assert!(
                !has_w512,
                "W=512 num_sg=1 must be rejected when remaining CTA SMEM (1536 B) < 2048 B"
            );
        }

        // 2048 B admits the partial alone. Merge needs two additional aligned scalars.
        let partial_only = make_1sg_device(2048, 0);
        let partial_ctx = ProviderPlanContext { device: &partial_only, ..tight_ctx };
        let partial_res = propose_decode_attention_frontier_for_device_spec(
            &problem, &partial_only, &partial_ctx,
        ).expect("non-register alternatives remain");
        assert!(!partial_res.entries().any(|record| matches!(
            record.alternative.payload,
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(c))
                if c.w_cap == Some(512)
        )));
        let exact_1sg = make_1sg_device(2080, 0);
        let exact_ctx = ProviderPlanContext {
            device: &exact_1sg,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let exact_res =
            propose_decode_attention_frontier_for_device_spec(&problem, &exact_1sg, &exact_ctx)
                .expect("W=512 num_sg=1 with 2080 B SMEM must succeed");
        let w512_1sg = exact_res
            .alternatives
            .iter()
            .map(|&id| exact_res.get(id))
            .find(|entry| {
                matches!(
                    entry.alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(
                        ReduceAttentionPayload::DecodeSplitKv(c)
                    ) if c.w_cap == Some(512) && c.num_sg == 1
                )
            })
            .expect("W=512 num_sg=1 candidate must exist at exact 2080 B budget");
        let ad_k_alloc = w512_1sg.launch_scratch[0]
            .layout
            .allocations
            .iter()
            .find(|a| a.id == "ad_k")
            .expect("W=512 num_sg=1 must place ad_k in the partial launch");
        assert_eq!(ad_k_alloc.byte_len, 2048);
        assert_eq!(w512_1sg.launch_scratch[0].layout.total_smem_bytes, 2048);
        assert_eq!(w512_1sg.launch_scratch[1].layout.total_smem_bytes, 2080);
        assert_eq!(w512_1sg.local_layout.total_smem_bytes, 2080);
    }

    #[test]
    fn decode_visits_separate_shared_prefixes_from_equal_or_ragged_counts() {
        use seismic_measure::pricing::HistoryTraversal::*;
        let traffic = |history| DecodeVisits::observed(3, &history)?.traffic(2, 4);
        let rows = [3, 4, 5];
        assert_eq!(traffic(Causal { last_row: 5 }), Some((20, 76, 0)));
        assert_eq!(traffic(PerRow(rows.into())), Some((48, 48, 28)));
        assert_eq!(traffic(Uniform(4)), Some((48, 48, 32)));
        assert_eq!(traffic(Uniform(0)), Some((0, 0, 0)));
        assert_eq!(traffic(PerRow([3, 4].into())), None);
        let segmented = |nested| Segmented {
            cached: vec![std::sync::Arc::<[u32]>::from([1, 2, 0]); 3].into(),
            fresh: [0, 1, 2].into(),
            nested,
        };
        assert_eq!(traffic(segmented(true)), traffic(Causal { last_row: 5 }));
        assert_eq!(traffic(segmented(false)), traffic(PerRow(rows.into())));
    }

    #[test]
    fn decode_split_kv_chunk_domain_covers_each_nonempty_partition() {
        // Enumerate every legal grid in small independent domains. A
        // candidate is redundant exactly when its last CTA is empty.
        for len in 0..=256u64 {
            for grid_limit in [1, 3, 5, 7, 16, 128, 300] {
                let mut cuts = vec![];
                let counts = decode_split_counts(
                    Extent::exact_value(len as u64).probe(None), grid_limit, 300, &mut cuts,
                );
                let expected: Vec<_> = (2..=grid_limit).filter(|&s| {
                    let chunk = len.div_ceil(u64::from(s));
                    u64::from(s - 1) * chunk < len
                }).collect();
                assert_eq!(counts, expected, "len={len}, z={grid_limit}");
                assert!(cuts.is_empty());
            }
        }
        // A guessed T cannot certify dominance. Even a zero forecast
        // keeps a legal split family and names the unresolved remainder.
        for history in [
            Extent::unbounded().probe(Some(0)),
            Extent::exact_value(u64::MAX).probe(None),
        ] {
            let mut cuts = vec![];
            let counts = decode_split_counts(history, u32::MAX, 4, &mut cuts);
            assert_eq!(counts[0], 2);
            assert!(counts.windows(2).all(|p| p[0] < p[1]));
            assert!(counts.len() <= 4 + u32::BITS as usize);
            assert_eq!(cuts.len(), 1);
        }
    }

    #[test]
    fn phase2b_apple10_nax_threadgroup_cooperative_fa2_admitted_and_priced() {
        use crate::test_devices::{build_device_spec, TestDeviceParams};
        use seismic_operand::{
            DialectVersionFloor, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport,
        };
        let sg8 = MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let nax32_coop = MatrixAtomSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Threadgroup {
                simdgroups: std::num::NonZeroU8::new(4).unwrap(),
            },
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let apple10 = build_device_spec(TestDeviceParams {
            dialect_floor: DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            matrix_atoms: vec![nax32_coop.clone(), sg8],
            max_smem_bytes_per_cta: 32 * 1024,
            subgroup_sizes: [32, 32],
            ..Default::default()
        });

        let val_equiv = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &apple10,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let prob = Fa2PrefillProblem {
            origin: "apple10_nax_coop".into(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(128).probe(None),
            history: PrefillHistory::Causal {
                last_row: Extent::exact_value(128).probe(None),
            },
            num_kv_heads: Extent::exact_value(4).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(64).probe(None),
            head_dim_v: Extent::exact_value(64).probe(None),
            operand_bytes: 2,
        };
        let frontier = propose_fa2_prefill_frontier_for_device_spec(&prob, &apple10, &ctx)
            .expect("Apple10 NAX cooperative FA2 frontier must succeed");
        let nax_entries: Vec<_> = frontier
            .entries()
            .filter(|e| {
                matches!(
                    &e.alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg))
                        if matches!(
                            &cfg.product,
                            crate::FlashAttentionProduct::Matrix(a)
                                if a.scope == nax32_coop.scope && (a.m, a.n, a.k) == (32, 32, 32)
                        )
                )
            })
            .collect();
        assert!(
            !nax_entries.is_empty(),
            "Apple10 NAX Threadgroup(4) 32x32x32 cooperative tile MUST be admitted into FA2 frontier"
        );
        for entry in nax_entries {
            let spec = &entry.alternative.physical_spec;
            assert_eq!(spec.block_threads, 128);
            assert!(spec.smem_bytes <= 32 * 1024);
            assert!(
                spec.instruction_demand.unresolved.is_empty(),
                "proven Apple10 NAX FA2 must have zero unresolved gaps, got {:?}",
                spec.instruction_demand.unresolved
            );
            // Single-owner `FlashAttentionMmaTileLayout::try_new` (via `for_product`)
            // and `FlashAttentionMmaPlan::from_committed_layout` must verify the
            // cooperative Threadgroup layout identically without any duplicate helper.
            if let TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(
                cfg,
            )) = &entry.alternative.payload
            {
                let lay = &cfg.layout;
                let reverified = crate::FlashAttentionMmaTileLayout::try_new_with_o_in_smem(
                    &nax32_coop,
                    32,
                    lay.block_threads,
                    lay.q_tile,
                    lay.kv_tile,
                    lay.packed_g,
                    lay.is_dynamic_g,
                    lay.w_tile,
                    lay.resident_w,
                    lay.fa_acc_bytes > 0,
                    32 * 1024,
                )
                .expect("single-owner FlashAttentionMmaTileLayout::try_new_with_o_in_smem must accept NAX Threadgroup");
                assert_eq!(&reverified, lay);
            }
        }
    }

    #[test]
    fn apple10_nax_32x32x32_w256_register_resident_o_fits_32kib_smem() {
        use crate::test_devices::{build_device_spec, TestDeviceParams};
        use seismic_operand::{
            DialectVersionFloor, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport,
        };
        let nax32_coop = MatrixAtomSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Threadgroup {
                simdgroups: std::num::NonZeroU8::new(4).unwrap(),
            },
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        // With `o_in_smem = true`, W=256 requires ~60,928 B > 32 KiB and must be rejected.
        assert!(
            crate::FlashAttentionMmaTileLayout::try_new_with_o_in_smem(
                &nax32_coop, 32, 128, 32, 32, 1, false, 32, 256, true, 32 * 1024,
            )
            .is_err(),
            "W=256 with o_in_smem=true must exceed 32 KiB TGEM"
        );
        // Decoupling `resident_w=256` from `o_in_smem=false` drops TGEM to 28,160 B <= 32 KiB!
        let lay_oreg = crate::FlashAttentionMmaTileLayout::try_new_with_o_in_smem(
            &nax32_coop, 32, 128, 32, 32, 1, false, 32, 256, false, 32 * 1024,
        )
        .expect("W=256 with register-resident O must fit 32 KiB TGEM");
        assert_eq!(lay_oreg.resident_w, 256);
        assert_eq!(lay_oreg.fa_acc_bytes, 0);
        assert_eq!(lay_oreg.total_smem_bytes, 28_160);

        let apple10 = build_device_spec(TestDeviceParams {
            dialect_floor: DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            matrix_atoms: vec![nax32_coop.clone()],
            max_smem_bytes_per_cta: 32 * 1024,
            subgroup_sizes: [32, 32],
            ..Default::default()
        });
        let val_equiv = ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &apple10,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let prob = Fa2PrefillProblem {
            origin: "apple10_nax_w256".into(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(128).probe(None),
            history: PrefillHistory::Causal {
                last_row: Extent::exact_value(128).probe(None),
            },
            num_kv_heads: Extent::exact_value(4).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(256).probe(None),
            head_dim_v: Extent::exact_value(256).probe(None),
            operand_bytes: 2,
        };
        let frontier = propose_fa2_prefill_frontier_for_device_spec(&prob, &apple10, &ctx)
            .expect("Apple10 NAX W=256 FA2 frontier must succeed");
        let oreg_entries: Vec<_> = frontier
            .entries()
            .filter(|e| {
                matches!(
                    &e.alternative.payload,
                    TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg))
                        if matches!(
                            &cfg.product,
                            crate::FlashAttentionProduct::Matrix(a)
                                if a.scope == nax32_coop.scope && (a.m, a.n, a.k) == (32, 32, 32)
                        ) && cfg.layout.resident_w == 256 && cfg.layout.fa_acc_bytes == 0
                )
            })
            .collect();
        assert!(
            !oreg_entries.is_empty(),
            "Apple10 NAX 32x32x32 W=256 register-resident O candidate must be admitted"
        );
        for entry in oreg_entries {
            let spec = &entry.alternative.physical_spec;
            assert_eq!(spec.block_threads, 128);
            assert!(spec.smem_bytes <= 32 * 1024);
            assert!(spec.regs_per_thread <= 128);
            assert_eq!(spec.smem_bytes, entry.local_layout.total_smem_bytes);
            assert!(
                !entry.local_layout.allocations.iter().any(|a| a.id == FA_SMEM_ACC),
                "register-resident O must omit fa_acc from solved local SMEM layout"
            );
            assert!(spec.instruction_demand.unresolved.is_empty());
        }
    }

    #[test]
    fn fa2_prefill_provider_rejects_unproved_narrowing_and_exact_precision_mma() {
        use crate::test_devices::{build_device_spec, TestDeviceParams};
        use seismic_operand::{DialectVersionFloor, MatrixAtomSpec, MatrixElem, MatrixScaleSupport};
        let f16_mma = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let cuda = build_device_spec(TestDeviceParams {
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            matrix_atoms: vec![f16_mma.clone()],
            max_smem_bytes_per_cta: 64 * 1024,
            subgroup_sizes: [32, 32],
            ..Default::default()
        });
        let val_equiv = ValEquiv::default();
        let make_prob = |operand_bytes: u32| Fa2PrefillProblem {
            origin: "fa2_narrowing_test".into(),
            k_tensor: TensorId(10),
            v_tensor: TensorId(11),
            batch_m: Extent::exact_value(64).probe(None),
            history: PrefillHistory::Causal {
                last_row: Extent::exact_value(64).probe(None),
            },
            num_kv_heads: Extent::exact_value(4).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            head_dim_k: Extent::exact_value(64).probe(None),
            head_dim_v: Extent::exact_value(64).probe(None),
            operand_bytes,
        };

        // 1. Exact precision rejects F16 MMA FA2 prefill even with 2-byte K/V (because P narrows F32 -> F16).
        let exact_ctx = ProviderPlanContext {
            device: &cuda,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: true,
        };
        assert!(
            propose_fa2_prefill_frontier_for_device_spec(&make_prob(2), &cuda, &exact_ctx).is_err(),
            "exact_precision must reject lossy F16 MMA FA2 prefill"
        );

        // 2. F32 Q/K/V (operand_bytes = 4) WITHOUT NarrowingRangeProof rejects F16 MMA under FidelityMargin.
        let approx_ctx = ProviderPlanContext {
            device: &cuda,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        assert!(
            propose_fa2_prefill_frontier_for_device_spec(&make_prob(4), &cuda, &approx_ctx).is_err(),
            "unproved F32 -> F16 Q/K/V narrowing must fail closed"
        );

        // 3. Tight RelativeRms(1e-5) rejects F16 MMA even when Q/K/V range is proven.
        let full_range = NarrowingRangeProof {
            weight_fits_f16: true,
            activation_range_proven: true,
        };
        let tight = PrecisionContract::relative_rms(1.0e-5).unwrap();
        assert!(propose_fa2_prefill_with_narrowing_proof(
            &make_prob(4),
            &cuda,
            &approx_ctx,
            &tight,
            &ExactFloorSet::default(),
            false,
            None,
            &DeclaredProvenance::default(),
            Some(DType::F32),
            full_range,
            true,
            None,
        )
        .is_err());

        // 4. FidelityMargin + explicit NarrowingRangeProof admits F16 MMA for F32 Q/K/V.
        let fm = PrecisionContract::default_fidelity_margin();
        assert!(propose_fa2_prefill_with_narrowing_proof(
            &make_prob(4),
            &cuda,
            &approx_ctx,
            &fm,
            &ExactFloorSet::default(),
            false,
            None,
            &DeclaredProvenance::default(),
            Some(DType::F32),
            full_range,
            true,
            None,
        )
        .is_ok());

        // 5. BF16 activations MUST NEVER silently narrow to F16 MMA:
        //    - On an F16-only device without a range proof, BF16 fails closed.
        //    - On a dual F16+BF16 device, BF16 selects BF16 MMA (even if a range proof is provided).
        assert!(
            propose_fa2_prefill_admitted_with_dtype(
                &make_prob(2),
                &cuda,
                &approx_ctx,
                true,
                None,
                Some(DType::BF16),
            )
            .is_err(),
            "BF16 Q/K/V on F16-only device without range proof must fail closed"
        );
        let bf16_mma = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::BF16,
            b: MatrixElem::BF16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let cuda_dual = build_device_spec(TestDeviceParams {
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            matrix_atoms: vec![f16_mma, bf16_mma],
            max_smem_bytes_per_cta: 64 * 1024,
            subgroup_sizes: [32, 32],
            ..Default::default()
        });
        let dual_ctx = ProviderPlanContext {
            device: &cuda_dual,
            val_equiv: &val_equiv,
            is_prefill: true,
            exact_precision: false,
        };
        let bf16_frontier = propose_fa2_prefill_admitted_with_dtype(
            &make_prob(2),
            &cuda_dual,
            &dual_ctx,
            true,
            None,
            Some(DType::BF16),
        )
        .expect("BF16 Q/K/V on dual F16+BF16 device must admit BF16 MMA");
        assert!(!bf16_frontier.entries().collect::<Vec<_>>().is_empty());
        for entry in bf16_frontier.entries() {
            match &entry.alternative.payload {
                TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) => {
                    match &cfg.product {
                        crate::FlashAttentionProduct::Matrix(atom) => {
                            assert_eq!(atom.a, MatrixElem::BF16, "BF16 prefill must select BF16 MMA, not F16");
                        }
                        crate::FlashAttentionProduct::Simt => {
                            panic!("BF16 prefill without range proof must not admit SIMT F16");
                        }
                    }
                }
                other => panic!("unexpected payload: {other:?}"),
            }
        }
    }

    #[test]
    fn decode_split_families_match_legacy_decode_split_point_bit_for_bit_with_coupled_delta() {
        use crate::identity::{BoundaryContract, CodeFamilyKey};
        use crate::planner::{ComputeDemand, InstructionDemand, WorkgroupTraffic};
        use crate::planning::family::{
            LegalParamDomain, ParamBinding, ParametricSplitKind, RealizationFamily,
        };
        use crate::planning::partition::{CoupledGroupAlternative, CoupledMemberRecord};
        use crate::planning::providers::ContractMapPayload;
        use crate::test_devices::{build_device_spec, TestDeviceParams};
        use seismic_loop_ir::compute::{EntryInstanceId, SourceOrigin};
        use seismic_loop_ir::StmtId;
        use seismic_operand::DialectVersionFloor;
        use std::sync::Arc;

        let cuda = build_device_spec(TestDeviceParams {
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            max_smem_bytes_per_cta: 96 * 1024,
            subgroup_sizes: [32, 32],
            ..Default::default()
        });
        let val_equiv = crate::planning::region_compose::ValEquiv::default();
        let ctx = ProviderPlanContext {
            device: &cuda,
            val_equiv: &val_equiv,
            is_prefill: false,
            exact_precision: false,
        };
        let problem = DecodeAttentionProblem {
            origin: "decode_family_parity".to_string(),
            head_dim_expr: SymExpr::Const(128),
            head_dim: Extent::exact_value(128).probe(None),
            group_heads: Extent::exact_value(4).probe(None),
            num_kv_heads: Extent::exact_value(4).probe(None),
            kv_seq_len: Extent::exact_value(4096).probe(None),
            batch_m: Extent::exact_value(1).probe(None),
            k_format: OperandFormat::from_registry_name("f16").unwrap(),
            v_format: OperandFormat::from_registry_name("f16").unwrap(),
            k_channel_independent: true,
            v_channel_independent: true,
            k_tensor: TensorId(0),
            v_tensor: TensorId(1),
            origin_align_bytes: 16,
            origin_byte_offset: 0,
        };
        let origin = SourceOrigin {
            entry_instance: EntryInstanceId(0),
            stmt_id: StmtId(11),
        };

        // Build both legacy pooled frontier and zero-expansion family frontier on the exact same hw context.
        let scratch = RegisterSplitScratch {
            distinct_v: true,
            ..RegisterSplitScratch::default()
        };
        let visits = DecodeVisitProvenance::from_problem_proven_uniform(&problem);
        let hw = decode_hardware_context(
            &cuda,
            visits,
            Some(&scratch),
            None,
            None,
            None,
            DecodeActivationSource::UninspectedStaticLegality,
        );

        let legacy_frontier = propose_decode_attention_frontier_inner(&problem, &hw, &ctx)
            .expect("flat decode frontier must succeed");

        let fam_frontier = propose_decode_attention_families_inner(&problem, &hw, &ctx, origin)
            .expect("zero-expansion decode family frontier must succeed");

        assert!(fam_frontier.singleton_count() > 0, "must emit direct decode singletons");

        let mut flat_by_key: std::collections::HashMap<
            DecodeAttentionConfig,
            Vec<(u32, &FrontierAlternative)>,
        > = std::collections::HashMap::new();
        for entry in legacy_frontier.entries() {
            if let TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::DecodeSplitKv(cfg),
            ) = entry.alternative.payload
            {
                if cfg.uses_split_merge_launch() {
                    flat_by_key
                        .entry(cfg.without_split_count())
                        .or_default()
                        .push((cfg.split_count, entry));
                }
            }
        }
        for entries in flat_by_key.values_mut() {
            entries.sort_by_key(|&(s, _)| s);
        }
        assert_eq!(
            fam_frontier.parametric_count(),
            flat_by_key.len(),
            "1:1 correspondence between flat decode_kv families and ParametricSplitFamily entries"
        );

        // Build coupled prologue (launch 0), epilogue (launch 1), and ignored in_primary_body members.
        let make_coupled_member = |stmt: u32,
                                   target_launch: u32,
                                   in_primary_body: bool,
                                   global_bytes: u64,
                                   l2_bytes: u64,
                                   repeated_read_bytes: u64,
                                   flops: f64,
                                   regs: u32,
                                   barriers: u64,
                                   smem_r: u64,
                                   smem_w: u64,
                                   internal_bytes: u64|
         -> CoupledMemberRecord {
            let spec = PhysicalCandidateSpec {
                id: format!("coupled_{stmt}"),
                block_threads: 128,
                subgroup_width: 32,
                estimated_grid: [4, 1, 1],
                smem_bytes: 0,
                regs_per_thread: regs,
                union_tax_extra_regs: 0,
                compute: ComputeDemand::vector_fp32(flops),
                link_us: 0.25,
                global_bytes,
                l2_bytes,
                repeated_read_bytes,
                instruction_demand: InstructionDemand {
                    subgroup_barriers: EventDemand::Exact(1),
                    ..Default::default()
                },
                workgroup_traffic: Some(WorkgroupTraffic::Launch {
                    read_bytes: smem_r,
                    write_bytes: smem_w,
                }),
                dynamic_barriers_per_cta: EventDemand::Exact(barriers),
                launch_count: 1,
            };
            let elig = CandidateEligibility::generic();
            let alt = ExecutableAlternative {
                payload: TypedOpExecutionPayload::ContractMap(ContractMapPayload::Map {
                    vectorized: true,
                    elems_per_thread: 4,
                    block_threads: 128,
                    grid_strided: false,
                }),
                diagnostic_label: "coupled_extra_map",
                phases: vec![ExecutionPhaseSpec::single_launch(0, "map")],
                selected_planes: Vec::new(),
                local_temps: Vec::new(),
                eligibility: elig.clone(),
                proof_obligations: Vec::new(),
                bind_requirements: Vec::new(),
                physical_spec: spec,
            };
            let mut record = FrontierAlternative::new(
                alt,
                LaunchLocalSmemLayout::default(),
                Vec::new(),
                ContinuationSignature::global_row_major(None, 16, &elig),
                EffectBarrierContract {
                    max_fence_scope: None,
                    preserves_exact_order: false,
                    has_external_sync: false,
                },
                1.5,
            );
            record.internal_global_bytes = internal_bytes;
            CoupledMemberRecord {
                origin: SourceOrigin {
                    entry_instance: EntryInstanceId(0),
                    stmt_id: StmtId(stmt),
                },
                record: Arc::new(record),
                local_launch_indices: vec![target_launch],
                in_primary_body,
            }
        };

        let prologue = make_coupled_member(100, 0, false, 4096, 512, 1024, 12_000.0, 48, 2, 256, 128, 2048);
        let epilogue = make_coupled_member(101, 1, false, 8192, 256, 512, 6_000.0, 36, 1, 64, 32, 4096);
        let in_body = make_coupled_member(102, 0, true, 999_999, 999, 999, 999_999.0, 99, 9, 999, 999, 999_999);

        let apply_legacy_coupled = |spec: &mut PhysicalCandidateSpec, extra: &PhysicalCandidateSpec| {
            spec.repeated_read_bytes = spec.repeated_read_bytes.saturating_add(extra.repeated_read_bytes);
            spec.instruction_demand = spec.instruction_demand.combine(extra.instruction_demand);
            spec.workgroup_traffic = spec
                .non_tree_bytes(spec.smem_bytes)
                .zip(extra.non_tree_bytes(extra.smem_bytes))
                .map(|((ar, aw), (br, bw))| WorkgroupTraffic::Launch {
                    read_bytes: ar.saturating_add(br),
                    write_bytes: aw.saturating_add(bw),
                });
            spec.global_bytes = spec.global_bytes.saturating_add(extra.global_bytes);
            spec.l2_bytes = spec.l2_bytes.saturating_add(extra.l2_bytes);
            spec.link_us += extra.link_us;
            spec.compute.merge_from(&extra.compute);
            spec.regs_per_thread = spec.regs_per_thread.max(extra.regs_per_thread);
            spec.dynamic_barriers_per_cta = spec
                .dynamic_barriers_per_cta
                .combine(extra.dynamic_barriers_per_cta);
        };

        let mut saw_register_split = false;
        let mut saw_cooperative_split = false;

        for fam_entry in &fam_frontier.families {
            let RealizationFamily::Parametric(fam) = fam_entry else {
                continue;
            };
            assert_eq!(fam.code_family, CodeFamilyKey::from_coupled_group(&fam.base));
            assert_eq!(
                fam.boundary,
                BoundaryContract::from_frontier(&fam.base.merged, None)
            );
            let TypedOpExecutionPayload::ReduceAttention(
                ReduceAttentionPayload::DecodeSplitKv(base_cfg),
            ) = fam.base.merged.alternative.payload
            else {
                panic!("expected DecodeSplitKv payload");
            };
            let ParametricSplitKind::DecodeSplitKv(ref spec_fam) = fam.kind else {
                panic!("expected DecodeSplitKv parametric family");
            };
            if spec_fam.cooperative {
                saw_cooperative_split = true;
            } else {
                saw_register_split = true;
            }

            let pool_key = base_cfg.without_split_count();
            let flat_entries = flat_by_key
                .get(&pool_key)
                .expect("matching flat decode_kv entries");

            let LegalParamDomain::Explicit(ref counts) = fam.domain else {
                panic!("DecodeSplitKv domain must be LegalParamDomain::Explicit");
            };
            let expected_counts: Vec<u32> = flat_entries.iter().map(|&(s, _)| s).collect();
            assert_eq!(counts.as_ref(), expected_counts.as_slice());

            // 1. Uncoupled bit-for-bit parity across ALL split counts reusing ONE scratch pair.
            let (mut scratch_partial, mut scratch_merge) = fam.scratch_specs();
            scratch_partial.id = "UNTOUCHED_PARTIAL".to_string();
            scratch_merge.id = "UNTOUCHED_MERGE".to_string();

            for (idx, &s) in counts.iter().enumerate() {
                let (flat_s, flat_entry) = flat_entries[idx];
                assert_eq!(flat_s, s);
                let ref_partial = flat_entry.alternative.phases[0]
                    .launch_spec
                    .as_ref()
                    .expect("flat partial");
                let ref_merge = flat_entry.alternative.phases[1]
                    .launch_spec
                    .as_ref()
                    .expect("flat merge");

                let fam_bytes = fam
                    .eval_specs_into(s, &mut scratch_partial, &mut scratch_merge)
                    .expect("eval_specs_into must succeed");
                assert_eq!(fam_bytes, flat_entry.internal_global_bytes, "S={s} internal bytes");
                assert_eq!(scratch_partial.id, "UNTOUCHED_PARTIAL");
                assert_eq!(scratch_merge.id, "UNTOUCHED_MERGE");

                assert_eq!(scratch_partial.estimated_grid, ref_partial.estimated_grid, "S={s}");
                assert_eq!(scratch_partial.block_threads, ref_partial.block_threads, "S={s}");
                assert_eq!(scratch_partial.subgroup_width, ref_partial.subgroup_width, "S={s}");
                assert_eq!(scratch_partial.smem_bytes, ref_partial.smem_bytes, "S={s}");
                assert_eq!(scratch_partial.regs_per_thread, ref_partial.regs_per_thread, "S={s}");
                assert_eq!(scratch_partial.global_bytes, ref_partial.global_bytes, "S={s}");
                assert_eq!(scratch_partial.l2_bytes, ref_partial.l2_bytes, "S={s}");
                assert_eq!(scratch_partial.link_us, ref_partial.link_us, "S={s}");
                assert_eq!(
                    scratch_partial.repeated_read_bytes, ref_partial.repeated_read_bytes,
                    "S={s}"
                );
                assert_eq!(scratch_partial.compute, ref_partial.compute, "S={s}");
                assert_eq!(
                    scratch_partial.instruction_demand, ref_partial.instruction_demand,
                    "S={s}"
                );
                assert_eq!(
                    scratch_partial.workgroup_traffic, ref_partial.workgroup_traffic,
                    "S={s}"
                );
                assert_eq!(
                    scratch_partial.dynamic_barriers_per_cta, ref_partial.dynamic_barriers_per_cta,
                    "S={s}"
                );
                assert_eq!(scratch_partial.launch_count, ref_partial.launch_count, "S={s}");

                assert_eq!(scratch_merge.estimated_grid, ref_merge.estimated_grid, "S={s}");
                assert_eq!(scratch_merge.block_threads, ref_merge.block_threads, "S={s}");
                assert_eq!(scratch_merge.subgroup_width, ref_merge.subgroup_width, "S={s}");
                assert_eq!(scratch_merge.smem_bytes, ref_merge.smem_bytes, "S={s}");
                assert_eq!(scratch_merge.regs_per_thread, ref_merge.regs_per_thread, "S={s}");
                assert_eq!(scratch_merge.global_bytes, ref_merge.global_bytes, "S={s}");
                assert_eq!(scratch_merge.l2_bytes, ref_merge.l2_bytes, "S={s}");
                assert_eq!(scratch_merge.link_us, ref_merge.link_us, "S={s}");
                assert_eq!(
                    scratch_merge.repeated_read_bytes, ref_merge.repeated_read_bytes,
                    "S={s}"
                );
                assert_eq!(scratch_merge.compute, ref_merge.compute, "S={s}");
                assert_eq!(
                    scratch_merge.instruction_demand, ref_merge.instruction_demand,
                    "S={s}"
                );
                assert_eq!(
                    scratch_merge.workgroup_traffic, ref_merge.workgroup_traffic,
                    "S={s}"
                );
                assert_eq!(
                    scratch_merge.dynamic_barriers_per_cta, ref_merge.dynamic_barriers_per_cta,
                    "S={s}"
                );
                assert_eq!(scratch_merge.launch_count, ref_merge.launch_count, "S={s}");
            }

            // 2. Coupled prologue + epilogue CoupledMemberDelta bit-for-bit parity across ALL counts.
            let coupled_fam = attach_coupled_member_delta(fam, &[&prologue, &epilogue, &in_body]);
            let (mut c_partial, mut c_merge) = coupled_fam.scratch_specs();
            let pro_spec = &prologue.record.alternative.physical_spec;
            let epi_spec = &epilogue.record.alternative.physical_spec;

            for (idx, &s) in counts.iter().enumerate() {
                let (_, flat_entry) = flat_entries[idx];
                let mut ref_partial = flat_entry.alternative.phases[0]
                    .launch_spec
                    .as_ref()
                    .expect("flat partial")
                    .clone();
                let mut ref_merge = flat_entry.alternative.phases[1]
                    .launch_spec
                    .as_ref()
                    .expect("flat merge")
                    .clone();
                apply_legacy_coupled(&mut ref_partial, pro_spec);
                apply_legacy_coupled(&mut ref_merge, epi_spec);

                let fam_bytes = coupled_fam
                    .eval_specs_into(s, &mut c_partial, &mut c_merge)
                    .expect("coupled eval_specs_into must succeed");
                let expected_bytes = flat_entry
                    .internal_global_bytes
                    .saturating_add(prologue.record.internal_global_bytes)
                    .saturating_add(epilogue.record.internal_global_bytes);
                assert_eq!(fam_bytes, expected_bytes, "coupled S={s} internal bytes");

                assert_eq!(c_partial.estimated_grid, ref_partial.estimated_grid, "coupled S={s}");
                assert_eq!(c_partial.global_bytes, ref_partial.global_bytes, "coupled S={s}");
                assert_eq!(c_partial.l2_bytes, ref_partial.l2_bytes, "coupled S={s}");
                assert_eq!(c_partial.link_us, ref_partial.link_us, "coupled S={s}");
                assert_eq!(
                    c_partial.repeated_read_bytes, ref_partial.repeated_read_bytes,
                    "coupled S={s}"
                );
                assert_eq!(c_partial.regs_per_thread, ref_partial.regs_per_thread, "coupled S={s}");
                assert_eq!(c_partial.compute, ref_partial.compute, "coupled S={s}");
                assert_eq!(
                    c_partial.instruction_demand, ref_partial.instruction_demand,
                    "coupled S={s}"
                );
                assert_eq!(
                    c_partial.workgroup_traffic, ref_partial.workgroup_traffic,
                    "coupled S={s}"
                );
                assert_eq!(
                    c_partial.dynamic_barriers_per_cta, ref_partial.dynamic_barriers_per_cta,
                    "coupled S={s}"
                );

                assert_eq!(c_merge.estimated_grid, ref_merge.estimated_grid, "coupled S={s}");
                assert_eq!(c_merge.global_bytes, ref_merge.global_bytes, "coupled S={s}");
                assert_eq!(c_merge.l2_bytes, ref_merge.l2_bytes, "coupled S={s}");
                assert_eq!(c_merge.link_us, ref_merge.link_us, "coupled S={s}");
                assert_eq!(
                    c_merge.repeated_read_bytes, ref_merge.repeated_read_bytes,
                    "coupled S={s}"
                );
                assert_eq!(c_merge.regs_per_thread, ref_merge.regs_per_thread, "coupled S={s}");
                assert_eq!(c_merge.compute, ref_merge.compute, "coupled S={s}");
                assert_eq!(
                    c_merge.instruction_demand, ref_merge.instruction_demand,
                    "coupled S={s}"
                );
                assert_eq!(
                    c_merge.workgroup_traffic, ref_merge.workgroup_traffic,
                    "coupled S={s}"
                );
                assert_eq!(
                    c_merge.dynamic_barriers_per_cta, ref_merge.dynamic_barriers_per_cta,
                    "coupled S={s}"
                );
            }

            // 3. On-demand materialize preserves CodeFamilyKey and BoundaryContract.
            let mid_s = counts[counts.len() / 2];
            let mat = fam.materialize(ParamBinding::Split(mid_s));
            let mat_group = CoupledGroupAlternative::direct(origin, 2, mat);
            assert_eq!(CodeFamilyKey::from_coupled_group(&mat_group), fam.code_family);
            assert_eq!(
                BoundaryContract::from_frontier(&mat_group.merged, None),
                fam.boundary
            );
        }

        assert!(saw_register_split, "must test RegisterSplit families");
        assert!(saw_cooperative_split, "must test CooperativeSplit family");
    }
}
