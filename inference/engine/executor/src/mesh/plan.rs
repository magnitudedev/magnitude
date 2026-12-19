//! Per-rank sharding plan ([`MeshShardPlan`] / [`RankShardPlan`]) derived
//! from [`ModelDefinition`] and [`magnitude_cost_model::PlacementPlan`].
//!
//! Enforces:
//! - Disjoint `q_head_ranges` across active prefill ranks so every logical
//!   Q/output contribution has exactly one owner.
//! - Explicit `replicated_kv_on_rank_0` tracking separate from `q_head_ranges`,
//!   so when rank-0 single-GPU decode is funded after sharded prefill, every
//!   decode-visible KV head has a completed writer on rank 0.
//! - Zero-slack (`overlap_columns == 0`) coverage verification proving every
//!   required weight slice and prompt KV interval is resident on its executing
//!   rank for both prefill and decode.
//! - Drafter (`MTP`/`DFlash`) pinned strictly to rank 0.

use crate::mesh::slice::{lcm, AxisSlice, BASE_N_ALIGN, UNIVERSAL_K_ALIGN};
use magnitude_cost_model::{
    expected_attention_kv_range, partition_experts, validate_recurrent_head_partition_rect,
    ExpertPlacement, FfnPlacement, IndexRange, PlacementPlan, RecurrentPlacement, RowClassDispatch,
    VOCAB_BITMASK_ALIGN,
};
use magnitude_family_contracts::{
    GateNormOrder, GateProjection, ModelDefinition, Operator, OutputProjection, RecurrentDecay,
    RecurrentHeadMapping, WeightKind, WeightRole, WeightScope,
};
use std::collections::BTreeMap;

/// Validate a [`ModelDefinition`].
///
/// When `owned_experts` is `None` (ordinary `P = 1`, `Replicated`, or
/// `FeatureSplit`), delegates strictly to canonical `definition.validate()`.
/// When `owned_experts` is `Some(expected_local_e)` (authorized exclusively
/// from a validated `ExpertOwned` rank range), requires every routed layer's
/// `expert_down` and `expert_up` (`gate`/`up`) stacks to have leading
/// dimension `== expected_local_e` (`0 < expected_local_e <= routed.experts`),
/// normalizes those dimensions to global `routed.experts`, and runs canonical
/// `definition.validate()`.
pub(crate) fn validate_sharded_definition(
    definition: &ModelDefinition,
    owned_experts: Option<u64>,
) -> Result<(), String> {
    let Some(expected_local_e) = owned_experts else {
        return definition.validate().map_err(|e| e.to_string());
    };
    let mut normalized = definition.clone();
    let normalize_routed = |op: &mut Operator| -> Result<(), String> {
        let Operator::RoutedFfn(routed) = op else {
            return Ok(());
        };
        if expected_local_e == 0 || expected_local_e > routed.experts {
            return Err(format!(
                "invalid ExpertOwned local_experts {expected_local_e} for global experts {}",
                routed.experts
            ));
        }
        if routed.expert_down.shape.first().copied() != Some(expected_local_e) {
            return Err(format!(
                "ExpertOwned expert_down leading dim {:?} does not match authorized owned_experts {expected_local_e}",
                routed.expert_down.shape.first()
            ));
        }
        match &mut routed.expert_up {
            magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } => {
                if gate.shape.first().copied() != Some(expected_local_e)
                    || up.shape.first().copied() != Some(expected_local_e)
                {
                    return Err(format!(
                        "ExpertOwned expert_up gate/up leading dims {:?}/{:?} must match authorized owned_experts {expected_local_e}",
                        gate.shape.first(),
                        up.shape.first()
                    ));
                }
                gate.shape[0] = routed.experts;
                up.shape[0] = routed.experts;
            }
            magnitude_family_contracts::FeedForwardUp::Plain { up, .. } => {
                if up.shape.first().copied() != Some(expected_local_e) {
                    return Err(format!(
                        "ExpertOwned expert_up leading dim {:?} must match authorized owned_experts {expected_local_e}",
                        up.shape.first()
                    ));
                }
                up.shape[0] = routed.experts;
            }
        }
        routed.expert_down.shape[0] = routed.experts;
        if let Some(norm) = &mut routed.expert_output_norm {
            if norm.weight.shape.first().copied() != Some(expected_local_e) {
                return Err(format!(
                    "ExpertOwned expert_output_norm leading dim {:?} does not match authorized owned_experts {expected_local_e}",
                    norm.weight.shape.first()
                ));
            }
            norm.weight.shape[0] = routed.experts;
        }
        Ok(())
    };
    for block in &mut normalized.decoder.blocks {
        for sublayer in &mut block.sublayers {
            match &mut sublayer.op {
                Operator::Parallel(branches) => {
                    for branch in branches {
                        normalize_routed(&mut branch.op)?;
                    }
                }
                op => normalize_routed(op)?,
            }
        }
    }
    normalized.validate().map_err(|e| e.to_string())
}

/// Per-rank MoE expert and shared-expert intermediate ranges.
///
/// When `sharded == true`, every rank holds a non-empty, `k_align`-aligned
/// contiguous slice of `intermediate` (and `shared_intermediate`, if present),
/// computes its partial `shared + routed` sum onto zeros, and reduces via
/// `AllReduce + residual add`.
///
/// When `sharded == false` (e.g., `P == 1`, `full_model_resident`, or
/// `intermediate` / `shared_intermediate` cannot be partitioned into `P`
/// non-empty `k_align`-aligned slices), every rank holds the full `[0, total)`
/// range (`AxisSlice::Full`) and executes the routed sublayer directly onto
/// its replicated residual with zero AllReduce.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertShard {
    /// Contiguous expert intermediate slice `[start, end)` owned by this rank
    /// (full `[0, F)` under `ExpertOwned` or `Replicated`).
    pub intermediate: IndexRange,
    /// Full per-expert intermediate width `F`.
    pub total_intermediate: u64,
    /// Contiguous shared-expert intermediate slice `[start, end)` when present
    /// and owned by this rank.
    pub shared_intermediate: Option<IndexRange>,
    /// Full shared-expert intermediate width `S` when present.
    pub total_shared_intermediate: Option<u64>,
    /// Disjoint expert-index slice `[e_start, e_end)` owned by this rank under
    /// Expert Ownership (`ExpertPlacement::ExpertOwned`); `None` for
    /// `FeatureSplit` or `Replicated`.
    pub owned_experts: Option<IndexRange>,
    /// Total number of routed experts `E` in the model.
    pub total_experts: u64,
    /// `true` iff this rank owns (and executes) the shared expert when present.
    /// Always `true` for `Replicated` and `FeatureSplit`; `true` only on
    /// `shared_owner` for `ExpertOwned` (non-owner ranks drop `routed.shared`
    /// completely — zero shared weight bytes and zero shared projection launch).
    pub owns_shared: bool,
    /// `true` iff this rank's routed FFN is sharded across ranks (either
    /// `ExpertOwned` or `FeatureSplit`) and requires an `H`-wide AllReduce.
    pub sharded: bool,
    /// `true` iff this rank streams experts through its banked `ExpertBank`
    /// (`Holding::Banked`, full `[E, ...]` global expert records with static
    /// disjoint `POLICY_OWN_*` global-ID ownership masking rather than
    /// physically sliced `[e_len, ...]` resident stacks).
    pub streamed_bank: bool,
    /// When `Some(w)`, this routed FFN uses post-sum normed `LatentExperts`
    /// (`routed.latent` with `norm.is_some()`): EP AllReduces in `[M, w] f32`
    /// (latent width) and runs replicated `LatentNorm + LatentUp + shared`
    /// post-AllReduce with zero second `hidden`-wide collective.
    pub latent_width: Option<u64>,
}

impl ExpertShard {
    /// `true` iff the routed FFN is sharded across ranks (either E-split or F-split).
    pub fn is_sharded(&self) -> bool {
        self.sharded
    }

    /// `true` iff this rank uses Expert Ownership (E-split along axis 0).
    pub fn is_expert_owned(&self) -> bool {
        self.owned_experts.is_some()
    }

    /// Disjoint expert slice `[e_start, e_end)` when expert weight stacks are
    /// physically sliced per rank (resident `ExpertOwned`), or `None` when
    /// global expert stacks / streamed banks are used.
    pub fn physical_owned_experts(&self) -> Option<IndexRange> {
        (!self.streamed_bank).then_some(self.owned_experts).flatten()
    }

    /// Row / leading slice for `WeightKind::ExpertGate` / `WeightKind::ExpertUp` (`[E, F, H]`).
    pub fn expert_up_slice(&self) -> AxisSlice {
        if let Some(range) = self.physical_owned_experts() {
            return AxisSlice::Leading {
                start: range.start,
                len: range.len(),
            };
        }
        if !self.sharded
            || (self.intermediate.start == 0 && self.intermediate.end == self.total_intermediate)
        {
            return AxisSlice::Full;
        }
        AxisSlice::Rows {
            start: self.intermediate.start,
            len: self.intermediate.len(),
        }
    }

    /// Leading row slice for `WeightKind::ExpertOutputNorm` (`[E, H]`):
    /// physically sliced to `[owned.len(), H]` under resident `ExpertOwned`,
    /// replicated (`AxisSlice::Full`) under streamed EP or unsharded/F-split.
    pub fn expert_output_norm_slice(&self) -> AxisSlice {
        if let Some(range) = self.physical_owned_experts() {
            AxisSlice::Rows {
                start: range.start,
                len: range.len(),
            }
        } else {
            AxisSlice::Full
        }
    }

    /// Column / leading slice for `WeightKind::ExpertDown` (`[E, H, F]`).
    pub fn expert_down_slice(&self) -> AxisSlice {
        if let Some(range) = self.physical_owned_experts() {
            return AxisSlice::Leading {
                start: range.start,
                len: range.len(),
            };
        }
        if !self.sharded
            || (self.intermediate.start == 0 && self.intermediate.end == self.total_intermediate)
        {
            return AxisSlice::Full;
        }
        AxisSlice::Cols {
            start: self.intermediate.start,
            len: self.intermediate.len(),
        }
    }

    /// Row slice for `WeightKind::SharedGate` / `WeightKind::SharedUp` (`[S, H]`).
    pub fn shared_up_slice(&self) -> AxisSlice {
        if !self.sharded || self.owned_experts.is_some() {
            return AxisSlice::Full;
        }
        match (self.shared_intermediate, self.total_shared_intermediate) {
            (Some(range), Some(total)) if range.start != 0 || range.end != total => {
                AxisSlice::Rows {
                    start: range.start,
                    len: range.len(),
                }
            }
            _ => AxisSlice::Full,
        }
    }

    /// Column slice for `WeightKind::SharedDown` (`[H, S]`).
    pub fn shared_down_slice(&self) -> AxisSlice {
        if !self.sharded || self.owned_experts.is_some() {
            return AxisSlice::Full;
        }
        match (self.shared_intermediate, self.total_shared_intermediate) {
            (Some(range), Some(total)) if range.start != 0 || range.end != total => {
                AxisSlice::Cols {
                    start: range.start,
                    len: range.len(),
                }
            }
            _ => AxisSlice::Full,
        }
    }
}

/// Partition `[0, total)` into `weights.len()` contiguous, non-empty ranges
/// aligned to `lcm(BASE_N_ALIGN, k_align)` proportionally to `weights`.
///
/// Returns `None` if `weights.len() <= 1`, `total == 0`, `total` is not a
/// multiple of `align`, or `total / align < weights.len()`.
fn partition_aligned(total: u64, weights: &[u64], k_align: u64) -> Option<Vec<IndexRange>> {
    let p = weights.len();
    let align = lcm(BASE_N_ALIGN, k_align.max(1));
    if p <= 1 || total == 0 || !total.is_multiple_of(align) {
        return None;
    }
    let total_blocks = total / align;
    if total_blocks < p as u64 {
        return None;
    }
    let sum_w: u64 = weights.iter().copied().sum();
    let mut blocks = vec![1u64; p];
    let mut remainders = vec![0.0f64; p];
    let mut assigned = 0u64;
    for r in 0..p {
        let frac = if sum_w > 0 {
            weights[r] as f64 / sum_w as f64
        } else {
            1.0 / p as f64
        };
        let ideal = (total_blocks as f64) * frac;
        let b = (ideal.floor() as u64).max(1);
        blocks[r] = b;
        remainders[r] = ideal - b as f64;
        assigned += b;
    }
    // Adjust if clamping to `>= 1` overshot `total_blocks`.
    while assigned > total_blocks {
        let (idx, _) = blocks
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b > 1)
            .min_by(|&(i, _), &(j, _)| {
                remainders[i]
                    .partial_cmp(&remainders[j])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })?;
        blocks[idx] -= 1;
        remainders[idx] += 1.0;
        assigned -= 1;
    }
    // Distribute any remaining blocks to the ranks with largest fractional remainders.
    let mut leftover = total_blocks - assigned;
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a, &b| {
        remainders[b]
            .partial_cmp(&remainders[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    for idx in order {
        if leftover == 0 {
            break;
        }
        blocks[idx] += 1;
        leftover -= 1;
    }
    let mut ranges = Vec::with_capacity(p);
    let mut cursor = 0u64;
    for b in blocks {
        let end = cursor + b * align;
        ranges.push(IndexRange::new(cursor, end));
        cursor = end;
    }
    debug_assert_eq!(cursor, total);
    Some(ranges)
}

/// Per-rank FFN column residency and dynamic per-row-class dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FfnShard {
    /// Columns owned exclusively by this rank.
    pub exclusive: IndexRange,
    /// Full resident column range held on this rank (`exclusive ⊆ resident`).
    pub resident: IndexRange,
    /// Extra VRAM bytes spent on overlap on this rank (`0` when 0% overlap).
    pub overlap_bytes: u64,
}

/// Per-rank attention / recurrent head ownership.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionShard {
    /// Strictly disjoint query head range owned by this rank during sharded
    /// execution (`sum_r len(q_head_ranges[r]) == q_heads`).
    pub q_heads: IndexRange,
    /// KV head range stored and updated on this rank.
    pub kv_heads: IndexRange,
    /// `true` when `kv_heads < P` and the full KV latent is replicated on every
    /// rank.
    pub kv_replicated: bool,
    /// `true` on rank 0 when full KV replication on rank 0 is funded so rank 0
    /// can execute single-GPU decode after sharded prefill.
    pub replicated_kv_on_rank_0: bool,
    /// Head dimension (`head_dim`).
    pub head_dim: u64,
}

impl AttentionShard {
    /// Contiguous row slice for `AttentionQuery` (`[q_heads * head_dim, hidden]`).
    pub fn q_proj_slice(&self, total_q_heads: u64) -> AxisSlice {
        if self.q_heads.start == 0 && self.q_heads.end == total_q_heads {
            return AxisSlice::Full;
        }
        AxisSlice::Rows {
            start: self.q_heads.start * self.head_dim,
            len: self.q_heads.len() * self.head_dim,
        }
    }

    /// Contiguous row slice for `AttentionKey` / `AttentionValue`
    /// (`[kv_heads * head_dim, hidden]`).
    pub fn kv_proj_slice(&self, total_kv_heads: u64) -> AxisSlice {
        if self.replicated_kv_on_rank_0
            || (self.kv_heads.start == 0 && self.kv_heads.end == total_kv_heads)
        {
            return AxisSlice::Full;
        }
        AxisSlice::Rows {
            start: self.kv_heads.start * self.head_dim,
            len: self.kv_heads.len() * self.head_dim,
        }
    }

    /// Contiguous row slice for interleaved `WeightKind::QueryGate`
    /// (`[2 * q_heads * head_dim, hidden]`, where each head holds `2 * head_dim`
    /// contiguous rows `[q_h, gate_h]`).
    pub fn q_gate_proj_slice(&self, total_q_heads: u64) -> AxisSlice {
        if self.q_heads.start == 0 && self.q_heads.end == total_q_heads {
            return AxisSlice::Full;
        }
        AxisSlice::Rows {
            start: self.q_heads.start * self.head_dim * 2,
            len: self.q_heads.len() * self.head_dim * 2,
        }
    }

    /// Contiguous K-column slice for row-parallel `AttentionOutput`
    /// (`[hidden, q_heads * head_dim]`).
    pub fn o_proj_slice(&self, total_q_heads: u64) -> AxisSlice {
        if self.q_heads.start == 0 && self.q_heads.end == total_q_heads {
            return AxisSlice::Full;
        }
        AxisSlice::Cols {
            start: self.q_heads.start * self.head_dim,
            len: self.q_heads.len() * self.head_dim,
        }
    }
}

/// Per-rank vocabulary / LM-head shard aligned to `lcm(32, k_align)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabShard {
    /// Contiguous vocabulary range `[start, end)` owned by this rank.
    pub range: IndexRange,
    /// Alignment enforced on `range.start` (always a multiple of 32 for
    /// contiguous grammar bitmask slicing).
    pub alignment: u64,
    /// Full model vocabulary size `V`.
    pub total_vocab: u64,
}

impl VocabShard {
    /// Row slice for `WeightKind::Output` and `WeightKind::OutputPlane(_)`.
    pub fn output_slice(&self) -> AxisSlice {
        if self.range.start == 0 && self.range.end == self.total_vocab {
            return AxisSlice::Full;
        }
        AxisSlice::Rows {
            start: self.range.start,
            len: self.range.len(),
        }
    }
}

/// Per-rank GatedDelta recurrent mixer head assignment.
///
/// Supports both [`RecurrentHeadMapping::Grouped`] (`key_head = value_head / G`)
/// and [`RecurrentHeadMapping::Tiled`] (`key_head = value_head % NK`).
///
/// When `sharded == true`, every rank holds a disjoint, `recurrent_k_align`-aligned
/// slice of `value_heads` (and the exact `key_heads` required by its mapping),
/// computes its partial `[M, H]` onto zeros, and reduces via `AllReduce + residual add`.
/// When `sharded == false`, every rank holds the full `[0, total)` head ranges
/// (`AxisSlice::Full`) and adds directly into its replicated residual with zero AllReduce.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecurrentShard {
    /// Contiguous key-head range `[k_start, k_end)` needed by this rank.
    pub key_heads: IndexRange,
    /// Full model key-head count `NK`.
    pub total_key_heads: u64,
    /// Disjoint contiguous value-head range `[v_start, v_end)` owned by this rank.
    pub value_heads: IndexRange,
    /// Full model value-head count `NV`.
    pub total_value_heads: u64,
    /// Per-head key width `DK` (`GatedDelta::width`).
    pub width: u64,
    /// Per-head value width `DV` (`GatedDelta::value_width()`).
    pub value_width: u64,
    /// Householder reflection steps per token `P` (`GatedDelta::householder_steps`).
    pub householder_steps: u64,
    /// `true` when `GateNormOrder::GateBeforeNorm` (`RecurrentNorm` is `[NV * DV]`).
    pub gate_before_norm: bool,
    /// Key-to-value head mapping (`Grouped` or `Tiled`).
    pub head_mapping: RecurrentHeadMapping,
    /// `true` for `RecurrentDecay::PerChannel` (low-rank `alpha` replicated, `alpha_up` + `time_bias` per channel).
    pub per_channel_decay: bool,
    /// `true` for `GateProjection::LowRank` (`gate` down-proj replicated, `gate_up` per value channel).
    pub low_rank_gate: bool,
    /// `true` iff GatedDelta is head-sharded across ranks.
    pub sharded: bool,
}

impl RecurrentShard {
    /// `true` iff GatedDelta is head-sharded across ranks.
    pub fn is_sharded(&self) -> bool {
        self.sharded
    }

    /// Multi-section row slice for `RecurrentQueryKeyValue`, `RecurrentConvolution`,
    /// and `RecurrentConvolutionBias`: `q [NK*DK] | k_0..k_{P-1} [P*NK*DK] | v_0..v_{P-1} [P*NV*DV]`.
    pub fn qkv_slice(&self) -> AxisSlice {
        if !self.sharded {
            return AxisSlice::Full;
        }
        let dk = self.width;
        let dv = self.value_width;
        let nk = self.total_key_heads;
        let nv = self.total_value_heads;
        let p = self.householder_steps;
        let k_start = self.key_heads.start * dk;
        let k_len = self.key_heads.len() * dk;
        let v_start = self.value_heads.start * dv;
        let v_len = self.value_heads.len() * dv;
        let mut ranges: Vec<(u64, u64)> = Vec::with_capacity((1 + 2 * p) as usize);
        let push_coalesced = |ranges: &mut Vec<(u64, u64)>, start: u64, len: u64| {
            if len == 0 {
                return;
            }
            if let Some(last) = ranges.last_mut() {
                if last.0 + last.1 == start {
                    last.1 += len;
                    return;
                }
            }
            ranges.push((start, len));
        };
        // q and k_0..k_{P-1}
        for s in 0..=p {
            push_coalesced(&mut ranges, s * nk * dk + k_start, k_len);
        }
        // v_0..v_{P-1}
        let v_base = (1 + p) * nk * dk;
        for s in 0..p {
            push_coalesced(&mut ranges, v_base + s * nv * dv + v_start, v_len);
        }
        if ranges.len() == 1 {
            let (start, len) = ranges[0];
            let total = (1 + p) * nk * dk + p * nv * dv;
            if start == 0 && len == total {
                AxisSlice::Full
            } else {
                AxisSlice::Rows { start, len }
            }
        } else {
            AxisSlice::MultiRows(ranges)
        }
    }

    /// Per-value-head row slice (`[NV, ...]`, e.g. `RecurrentDecay`, per-head
    /// `RecurrentAlpha` / `RecurrentTimeBias`).
    pub fn value_head_rows(&self) -> AxisSlice {
        if !self.sharded
            || (self.value_heads.start == 0 && self.value_heads.end == self.total_value_heads)
        {
            return AxisSlice::Full;
        }
        AxisSlice::Rows {
            start: self.value_heads.start,
            len: self.value_heads.len(),
        }
    }

    /// Row slice for `RecurrentBeta` (`[P * NV, H]`): `P` contiguous `[NV]`
    /// sections, each head-sharded to `value_heads`.
    pub fn beta_slice(&self) -> AxisSlice {
        if !self.sharded
            || (self.value_heads.start == 0 && self.value_heads.end == self.total_value_heads)
        {
            return AxisSlice::Full;
        }
        if self.householder_steps <= 1 {
            return self.value_head_rows();
        }
        let nv = self.total_value_heads;
        let v_start = self.value_heads.start;
        let v_len = self.value_heads.len();
        AxisSlice::MultiRows(
            (0..self.householder_steps)
                .map(|s| (s * nv + v_start, v_len))
                .collect(),
        )
    }

    /// Per-value-channel row slice (`[NV * DV, ...]`, e.g. full `RecurrentGate`,
    /// `RecurrentGateUp`, `RecurrentAlphaUp`, per-channel `RecurrentTimeBias`,
    /// and `GateBeforeNorm` `RecurrentNorm`).
    pub fn value_channel_rows(&self) -> AxisSlice {
        if !self.sharded
            || (self.value_heads.start == 0 && self.value_heads.end == self.total_value_heads)
        {
            return AxisSlice::Full;
        }
        AxisSlice::Rows {
            start: self.value_heads.start * self.value_width,
            len: self.value_heads.len() * self.value_width,
        }
    }

    /// Row-parallel K-column slice for `RecurrentOutput` (`[H, NV * DV]`).
    pub fn output_slice(&self) -> AxisSlice {
        if !self.sharded
            || (self.value_heads.start == 0 && self.value_heads.end == self.total_value_heads)
        {
            return AxisSlice::Full;
        }
        AxisSlice::Cols {
            start: self.value_heads.start * self.value_width,
            len: self.value_heads.len() * self.value_width,
        }
    }
}

/// Per-layer attention head ownership on one rank (handles heterogeneous
/// per-layer `kv_heads` / `width`, e.g. Gemma 4 SWA vs global layers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerAttentionShard {
    pub total_q_heads: u64,
    pub total_kv_heads: u64,
    pub q_heads: IndexRange,
    pub kv_heads: IndexRange,
}

/// Per-layer dense FFN intermediate ownership on one rank (handles
/// heterogeneous per-layer `intermediate` widths, e.g. Gemma 4 double-wide
/// shared-KV MLP layers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerDenseFfnShard {
    pub total_intermediate: u64,
    pub intermediate: IndexRange,
}

impl LayerDenseFfnShard {
    pub const fn is_sharded(&self) -> bool {
        self.intermediate.start > 0 || self.intermediate.end < self.total_intermediate
    }
}

/// Scope key identifying a target attention operator (`(block, sublayer, branch)`).
pub type AttentionScopeKey = (u32, u32, Option<u32>);

fn attention_scope_key(scope: WeightScope) -> Option<AttentionScopeKey> {
    match scope {
        WeightScope::TargetSublayer(idx) => Some((idx.block, idx.sublayer, None)),
        WeightScope::TargetBranch { sublayer, branch } => {
            Some((sublayer.block, sublayer.sublayer, Some(branch)))
        }
        _ => None,
    }
}

/// Complete sharding assignment for one rank `r in 0..P`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankShardPlan {
    pub rank: usize,
    pub device_index: usize,
    pub ffn: FfnShard,
    /// MoE expert & shared-expert sharding assignment (`Some` iff the model
    /// contains at least one `Operator::RoutedFfn` sublayer).
    pub expert: Option<ExpertShard>,
    /// GatedDelta recurrent mixer head assignment (`Some` iff the model
    /// contains at least one `Operator::GatedDelta` sublayer).
    pub recurrent: Option<RecurrentShard>,
    pub attention: AttentionShard,
    /// Exact per-sublayer `(q_heads, kv_heads)` ranges derived from
    /// [`ModelDefinition`] (empty when constructed via [`MeshShardPlan::from_placement`]).
    pub layer_attention: BTreeMap<AttentionScopeKey, LayerAttentionShard>,
    /// Exact per-sublayer dense FFN intermediate ranges derived from
    /// [`ModelDefinition`] (empty when constructed via [`MeshShardPlan::from_placement`]).
    pub layer_dense_ffn: BTreeMap<AttentionScopeKey, LayerDenseFfnShard>,
    pub vocab: VocabShard,
    /// Whether this rank owns the drafter (`MTP` / `DFlash`): strictly `rank == 0`.
    pub owns_drafter: bool,
    /// Whether this rank holds full-model replicated weights (e.g. rank 0 when
    /// `full_model_overlap_funded` or single-GPU decode is active).
    pub full_model_resident: bool,
}

impl RankShardPlan {
    /// Resolve the exact `(q_heads, kv_heads)` ranges for an attention operator
    /// at `key`, falling back to `self.attention` when per-layer entries are absent.
    pub fn attention_for_layer(
        &self,
        key: AttentionScopeKey,
        total_q_heads: u64,
        total_kv_heads: u64,
    ) -> Result<(IndexRange, IndexRange), String> {
        if let Some(layer) = self.layer_attention.get(&key) {
            return Ok((layer.q_heads, layer.kv_heads));
        }
        if self.full_model_resident {
            return Ok((
                IndexRange::new(0, total_q_heads),
                IndexRange::new(0, total_kv_heads),
            ));
        }
        let q_range = self.attention.q_heads;
        if q_range.start == 0 && q_range.end == total_q_heads {
            return Ok((q_range, IndexRange::new(0, total_kv_heads)));
        }
        let kv_range = expected_attention_kv_range(total_q_heads, total_kv_heads, q_range)?;
        Ok((q_range, kv_range))
    }

    /// Resolve the exact intermediate range for a `DenseFfn` operator at `key`,
    /// falling back to `self.ffn.resident` when per-layer entries are absent.
    pub fn dense_ffn_for_layer(&self, key: AttentionScopeKey, total_intermediate: u64) -> IndexRange {
        if let Some(layer) = self.layer_dense_ffn.get(&key) {
            return layer.intermediate;
        }
        if self.full_model_resident {
            return IndexRange::new(0, total_intermediate);
        }
        self.ffn.resident
    }

    /// Number of physically sliced local experts owned by this rank under
    /// resident `ExpertOwned` (`None` when full-model-resident, unsharded,
    /// `FeatureSplit`, or `streamed_bank`).
    pub fn physical_owned_experts_len(&self) -> Option<u64> {
        (!self.full_model_resident)
            .then(|| {
                self.expert
                    .as_ref()
                    .and_then(|e| e.physical_owned_experts().map(|r| r.len()))
            })
            .flatten()
    }
}

/// Unified `P >= 1` sharding plan across all active ranks.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshShardPlan {
    /// With layer stages the decoder scopes in each rank's load plan are
    /// local to that rank. The layout maps those scopes to artifact layers.
    pub stage_layout: Option<super::sharded::stage_pipeline::StageLayout>,
    pub ranks: Vec<RankShardPlan>,
    pub decode_active_ranks: Vec<usize>,
    pub prefill_active_ranks: Vec<usize>,
    pub ffn_placement: FfnPlacement,
    pub total_q_heads: u64,
    pub total_kv_heads: u64,
    pub total_ffn_intermediate: u64,
    pub total_vocab: u64,
    pub full_model_overlap_funded: bool,
    pub replicated_kv_on_rank_0: bool,
}

impl MeshShardPlan {
    /// Derive a validated [`MeshShardPlan`] from `placement` and model geometry
    /// dimensions.
    ///
    /// Guarantees:
    /// - `q_head_ranges` are strictly disjoint and partition `[0, q_heads)`.
    /// - Every row-class dispatch `ranges[r]` is contained in `ranks[r].ffn.resident`.
    /// - Every vocab shard starts on a multiple of `32` (`VOCAB_BITMASK_ALIGN`).
    /// - Drafter is pinned strictly to rank 0 (`ranks[0].owns_drafter == true`).
    pub fn from_placement(
        placement: &PlacementPlan,
        q_heads: u64,
        kv_heads: u64,
        head_dim: u64,
        ffn_intermediate: u64,
        vocab: u64,
    ) -> Result<Self, String> {
        let p = placement.active_devices.len();
        if p == 0 {
            return Err("PlacementPlan has no active devices".into());
        }
        if placement.sublayers.ffn.residency.len() != p
            || placement.sublayers.attention.q_head_ranges.len() != p
            || placement.sublayers.attention.kv_head_ranges.len() != p
            || placement.sublayers.vocab.ranges.len() != p
        {
            return Err("PlacementPlan sublayer rank counts disagree with active_devices".into());
        }

        // Verify Q-head partition: either every rank replicates all Q heads
        // (permitted only when KV heads are also replicated), or `q_head_ranges`
        // form a strictly disjoint full-coverage partition of `[0, q_heads)`.
        let all_q_replicated = placement.sublayers.attention.kv_replicated
            && placement
                .sublayers
                .attention
                .q_head_ranges
                .iter()
                .all(|qr| qr.start == 0 && qr.end == q_heads);
        if !all_q_replicated {
            let mut q_cursor = 0u64;
            for (rank, (&qr, &kvr)) in placement
                .sublayers
                .attention
                .q_head_ranges
                .iter()
                .zip(&placement.sublayers.attention.kv_head_ranges)
                .enumerate()
            {
                if qr.start != q_cursor || qr.end < qr.start || (qr.end == qr.start && (q_heads as usize) >= p) {
                    return Err(format!(
                        "rank {rank} q_head_range [{}, {}) breaks disjoint partition (expected start {q_cursor})",
                        qr.start, qr.end
                    ));
                }
                q_cursor = qr.end;
                if qr.end > qr.start {
                    let expected_kv = expected_attention_kv_range(q_heads, kv_heads, qr)
                        .map_err(|e| format!("rank {rank} invalid attention shard: {e}"))?;
                    if kvr != expected_kv {
                        return Err(format!(
                            "rank {rank} kv_head_range {:?} != expected {:?} for q_head_range {:?}",
                            kvr, expected_kv, qr
                        ));
                    }
                }
            }
            if q_cursor != q_heads {
                return Err(format!(
                    "q_head_ranges cover {q_cursor} heads, expected {q_heads}"
                ));
            }
        }

        // Verify vocab alignment for zero-traffic grammar bitmask slicing.
        let vocab_align = lcm(BASE_N_ALIGN, placement.sublayers.vocab.alignment.max(1));
        for (rank, vr) in placement.sublayers.vocab.ranges.iter().enumerate() {
            if !vr.start.is_multiple_of(VOCAB_BITMASK_ALIGN) {
                return Err(format!(
                    "rank {rank} vocab start {} is not aligned to {VOCAB_BITMASK_ALIGN}",
                    vr.start
                ));
            }
        }

        // Map active device indices back to rank indices for decode/prefill dispatch.
        let rank_of_device = |dev: usize| -> Result<usize, String> {
            placement
                .active_devices
                .iter()
                .position(|&d| d == dev)
                .ok_or_else(|| format!("dispatch device {dev} not in active_devices"))
        };
        let decode_active_ranks: Vec<usize> = placement
            .decode_active_devices
            .iter()
            .map(|&d| rank_of_device(d))
            .collect::<Result<_, _>>()?;
        let prefill_active_ranks: Vec<usize> = placement
            .prefill_active_devices
            .iter()
            .map(|&d| rank_of_device(d))
            .collect::<Result<_, _>>()?;

        let rank0_has_full_kv = placement.sublayers.attention.kv_head_ranges[0]
            == IndexRange::new(0, kv_heads);
        let replicated_kv_on_rank_0 = p > 1
            && decode_active_ranks.len() == 1
            && decode_active_ranks[0] == 0
            && (placement.full_model_overlap_funded || rank0_has_full_kv);

        let mut ranks = Vec::with_capacity(p);
        for rank in 0..p {
            let ffn_res = placement.sublayers.ffn.residency[rank];
            if !ffn_res.resident.contains_range(ffn_res.exclusive) {
                return Err(format!(
                    "rank {rank} FFN resident range {:?} does not contain exclusive range {:?}",
                    ffn_res.resident, ffn_res.exclusive
                ));
            }
            let full_model_resident = p == 1 || placement.full_model_overlap_funded;
            ranks.push(RankShardPlan {
                rank,
                device_index: placement.active_devices[rank],
                ffn: FfnShard {
                    exclusive: ffn_res.exclusive,
                    resident: ffn_res.resident,
                    overlap_bytes: ffn_res.overlap_bytes,
                },
                expert: None,
                recurrent: None,
                attention: AttentionShard {
                    q_heads: placement.sublayers.attention.q_head_ranges[rank],
                    kv_heads: placement.sublayers.attention.kv_head_ranges[rank],
                    kv_replicated: placement.sublayers.attention.kv_replicated,
                    replicated_kv_on_rank_0: rank == 0 && replicated_kv_on_rank_0,
                    head_dim,
                },
                layer_attention: BTreeMap::new(),
                layer_dense_ffn: BTreeMap::new(),
                vocab: VocabShard {
                    range: placement.sublayers.vocab.ranges[rank],
                    alignment: vocab_align,
                    total_vocab: vocab,
                },
                owns_drafter: rank == 0,
                full_model_resident,
            });
        }

        // Verify every row-class dispatch cut lies inside each rank's resident range.
        for dispatch in &placement.sublayers.ffn.dispatch_by_row_class {
            if dispatch.ranges.len() != p {
                return Err(format!(
                    "row class M={} has {} ranges, expected {p}",
                    dispatch.rows,
                    dispatch.ranges.len()
                ));
            }
            for (rank, &range) in dispatch.ranges.iter().enumerate() {
                if !ranks[rank].ffn.resident.contains_range(range) {
                    return Err(format!(
                        "row class M={} rank {rank} dispatch {:?} exceeds resident {:?}",
                        dispatch.rows, range, ranks[rank].ffn.resident
                    ));
                }
            }
        }

        Ok(Self {
            stage_layout: None,
            ranks,
            decode_active_ranks,
            prefill_active_ranks,
            ffn_placement: placement.sublayers.ffn.clone(),
            total_q_heads: q_heads,
            total_kv_heads: kv_heads,
            total_ffn_intermediate: ffn_intermediate,
            total_vocab: vocab,
            full_model_overlap_funded: placement.full_model_overlap_funded,
            replicated_kv_on_rank_0,
        })
    }

    /// Derive from a [`ModelDefinition`] and [`PlacementPlan`], using
    /// [`UNIVERSAL_K_ALIGN`] (`256`) for MoE expert and shared-expert K-axis
    /// alignment.
    pub fn from_definition(
        definition: &ModelDefinition,
        placement: &PlacementPlan,
    ) -> Result<Self, String> {
        Self::from_definition_for_streamed(definition, placement, false)
    }

    /// Derive from a [`ModelDefinition`] and [`PlacementPlan`], configuring
    /// streamed static-EP ownership when `streamed_bank` is `true`.
    pub fn from_definition_for_streamed(
        definition: &ModelDefinition,
        placement: &PlacementPlan,
        streamed_bank: bool,
    ) -> Result<Self, String> {
        Self::from_definition_with_k_align_for_streamed(
            definition,
            placement,
            UNIVERSAL_K_ALIGN,
            UNIVERSAL_K_ALIGN,
            UNIVERSAL_K_ALIGN,
            streamed_bank,
        )
    }

    /// Derive from a [`ModelDefinition`] and [`PlacementPlan`] with explicit
    /// `k_align` values for `ExpertDown` (`expert_k_align`) and `SharedDown`
    /// (`shared_k_align`), as resolved via [`crate::mesh::k_align_for`].
    ///
    /// Handles both dense and pure-MoE models:
    /// - If `Operator::RoutedFfn` is present, populates `ranks[r].expert` with
    ///   aligned proportional ranges along `intermediate` (and
    ///   `shared.intermediate`, if present).
    /// - When `F` (or `S`) cannot be partitioned into `P` non-empty
    ///   `k_align`-aligned slices, falls back to `sharded = false` (`Full` on
    ///   every rank, executed directly onto the replicated residual with zero
    ///   AllReduce) without panicking or producing misaligned quant blocks.
    pub fn from_definition_with_expert_k_align(
        definition: &ModelDefinition,
        placement: &PlacementPlan,
        expert_k_align: u64,
        shared_k_align: u64,
    ) -> Result<Self, String> {
        Self::from_definition_with_k_align_for_streamed(
            definition,
            placement,
            expert_k_align,
            shared_k_align,
            UNIVERSAL_K_ALIGN,
            false,
        )
    }

    /// Derive from a [`ModelDefinition`] and [`PlacementPlan`] with explicit
    /// `k_align` values for `ExpertDown` (`expert_k_align`), `SharedDown`
    /// (`shared_k_align`), and `RecurrentOutput` (`recurrent_k_align`), as
    /// resolved via [`crate::mesh::k_align_for`].
    pub fn from_definition_with_k_align(
        definition: &ModelDefinition,
        placement: &PlacementPlan,
        expert_k_align: u64,
        shared_k_align: u64,
        recurrent_k_align: u64,
    ) -> Result<Self, String> {
        Self::from_definition_with_k_align_for_streamed(
            definition,
            placement,
            expert_k_align,
            shared_k_align,
            recurrent_k_align,
            false,
        )
    }

    /// Derive from a [`ModelDefinition`] and [`PlacementPlan`] with explicit
    /// `k_align` values, reconciling streamed bank static-EP ownership onto
    /// `ExpertShard` when `streamed_bank` is `true`.
    pub fn from_definition_with_k_align_for_streamed(
        definition: &ModelDefinition,
        placement: &PlacementPlan,
        expert_k_align: u64,
        shared_k_align: u64,
        recurrent_k_align: u64,
        streamed_bank: bool,
    ) -> Result<Self, String> {
        let decoder = &definition.decoder;
        let mut first_attn: Option<(u64, u64, u64)> = None;
        let mut dense_intermediate: Option<u64> = None;
        let mut routed_dims: Option<(u64, u64, Option<u64>, Option<u64>)> = None;
        let mut routed_forbids_feature_split = false;
        let mut attention_ops: Vec<(AttentionScopeKey, &magnitude_family_contracts::Attention)> =
            Vec::new();
        let mut dense_ffn_ops: Vec<(AttentionScopeKey, u64)> = Vec::new();
        for (block_idx, block) in decoder.blocks.iter().enumerate() {
            for (sub_idx, sublayer) in block.sublayers.iter().enumerate() {
                let mut ops_iter: Vec<(Option<u32>, &Operator)> = Vec::new();
                match &sublayer.op {
                    Operator::Parallel(branches) => {
                        for (branch_idx, branch) in branches.iter().enumerate() {
                            ops_iter.push((Some(branch_idx as u32), &branch.op));
                        }
                    }
                    op => ops_iter.push((None, op)),
                }
                for (branch, op) in ops_iter {
                    let key = (block_idx as u32, sub_idx as u32, branch);
                    match op {
                        Operator::Attention(attn) => {
                            if first_attn.is_none() {
                                first_attn = Some((attn.heads, attn.kv_heads, attn.width));
                            }
                            attention_ops.push((key, attn));
                        }
                        Operator::DenseFfn(dense) => {
                            if dense_intermediate.is_none() {
                                dense_intermediate = Some(dense.intermediate);
                            }
                            dense_ffn_ops.push((key, dense.intermediate));
                        }
                        Operator::RoutedFfn(routed) => {
                            let has_latent_norm =
                                routed.latent.as_ref().is_some_and(|l| l.norm.is_some());
                            if routed.expert_output_norm.is_some()
                                || routed.shared.as_ref().is_some_and(|s| s.output_norm.is_some())
                                || routed.input_basis.is_some()
                                || has_latent_norm
                            {
                                routed_forbids_feature_split = true;
                            }
                            let dims = (
                                routed.experts,
                                routed.intermediate,
                                routed.shared.as_ref().map(|s| s.intermediate),
                                has_latent_norm
                                    .then(|| routed.latent.as_ref().map(|l| l.width))
                                    .flatten(),
                            );
                            if let Some(first) = routed_dims {
                                if first != dims {
                                    return Err(format!(
                                        "routed FFN layer {key:?} has (experts={}, intermediate={}, shared={:?}, latent={:?}) != primary {:?}",
                                        dims.0, dims.1, dims.2, dims.3, first
                                    ));
                                }
                            } else {
                                routed_dims = Some(dims);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let (q_heads, kv_heads, head_dim) = first_attn.unwrap_or((1, 1, decoder.hidden));
        let placement_ffn_end = placement
            .sublayers
            .ffn
            .residency
            .last()
            .map(|r| r.exclusive.end)
            .filter(|&e| e > 0);
        let ffn_intermediate = dense_intermediate
            .or(placement_ffn_end)
            .or_else(|| routed_dims.map(|_| 0))
            .unwrap_or(decoder.hidden.saturating_mul(4));
        let vocab = decoder.vocabulary;
        let mut plan = Self::from_placement(
            placement,
            q_heads,
            kv_heads,
            head_dim,
            ffn_intermediate,
            vocab,
        )?;

        // Populate exact per-sublayer attention shards (handles heterogeneous
        // per-layer `kv_heads` / `width` such as Gemma 4 SWA vs global layers,
        // and enforces `GroupedLowRank` output-group divisibility on every rank).
        let p = plan.ranks.len();
        let all_q_replicated = p == 1
            || plan.full_model_overlap_funded
            || plan
                .ranks
                .iter()
                .all(|r| r.attention.q_heads == IndexRange::new(0, q_heads));
        for (key, attn) in attention_ops {
            if all_q_replicated {
                for r in &mut plan.ranks {
                    r.layer_attention.insert(
                        key,
                        LayerAttentionShard {
                            total_q_heads: attn.heads,
                            total_kv_heads: attn.kv_heads,
                            q_heads: IndexRange::new(0, attn.heads),
                            kv_heads: IndexRange::new(0, attn.kv_heads),
                        },
                    );
                }
                continue;
            }
            if attn.heads != q_heads {
                return Err(format!(
                    "attention layer {key:?} has {} Q heads (primary has {q_heads}); heterogeneous Q-head models require replicated attention",
                    attn.heads
                ));
            }
            for r in &mut plan.ranks {
                let qr = r.attention.q_heads;
                let kvr = expected_attention_kv_range(attn.heads, attn.kv_heads, qr).map_err(
                    |e| format!("rank {} layer {key:?}: {e}", r.rank),
                )?;
                if let OutputProjection::GroupedLowRank { groups, .. } = &attn.output {
                    if !(*groups * qr.start).is_multiple_of(attn.heads)
                        || !(*groups * qr.len()).is_multiple_of(attn.heads)
                    {
                        return Err(format!(
                            "rank {} layer {key:?}: q_range {:?} does not align to GroupedLowRank groups={groups} over {} heads",
                            r.rank, qr, attn.heads
                        ));
                    }
                }
                r.layer_attention.insert(
                    key,
                    LayerAttentionShard {
                        total_q_heads: attn.heads,
                        total_kv_heads: attn.kv_heads,
                        q_heads: qr,
                        kv_heads: kvr,
                    },
                );
            }
        }

        // Populate exact per-sublayer dense FFN shards (handles heterogeneous
        // per-layer `intermediate` such as Gemma 4 double-wide MLP layers).
        let all_ffn_replicated = p == 1
            || plan.full_model_overlap_funded
            || plan
                .ranks
                .iter()
                .all(|r| r.ffn.resident == IndexRange::new(0, ffn_intermediate));
        let dense_rank_weights: Vec<u64> = plan
            .ranks
            .iter()
            .map(|r| {
                let w = r.ffn.exclusive.len();
                if w > 0 { w } else { r.vocab.range.len().max(1) }
            })
            .collect();
        for (key, inter) in dense_ffn_ops {
            if all_ffn_replicated {
                for r in &mut plan.ranks {
                    r.layer_dense_ffn.insert(
                        key,
                        LayerDenseFfnShard {
                            total_intermediate: inter,
                            intermediate: IndexRange::new(0, inter),
                        },
                    );
                }
            } else if inter == ffn_intermediate {
                for r in &mut plan.ranks {
                    let range = if r.full_model_resident {
                        IndexRange::new(0, inter)
                    } else {
                        r.ffn.resident
                    };
                    r.layer_dense_ffn.insert(
                        key,
                        LayerDenseFfnShard {
                            total_intermediate: inter,
                            intermediate: range,
                        },
                    );
                }
            } else if let Some(ranges) =
                partition_aligned(inter, &dense_rank_weights, UNIVERSAL_K_ALIGN)
            {
                for (r_idx, r) in plan.ranks.iter_mut().enumerate() {
                    let range = if r.full_model_resident {
                        IndexRange::new(0, inter)
                    } else {
                        ranges[r_idx]
                    };
                    r.layer_dense_ffn.insert(
                        key,
                        LayerDenseFfnShard {
                            total_intermediate: inter,
                            intermediate: range,
                        },
                    );
                }
            } else {
                return Err(format!(
                    "dense FFN layer {key:?} intermediate={inter} cannot be aligned to UNIVERSAL_K_ALIGN={UNIVERSAL_K_ALIGN} across {p} ranks"
                ));
            }
        }

        match (routed_dims, &placement.expert_placement) {
            (None, ExpertPlacement::Replicated) => {}
            (
                None,
                ExpertPlacement::ExpertOwned { .. } | ExpertPlacement::FeatureSplit { .. },
            ) => {
                return Err(
                    "placement specifies sharded expert_placement for a model without RoutedFfn"
                        .into(),
                );
            }
            (
                Some((total_experts, total_inter, total_shared, latent_width)),
                ExpertPlacement::ExpertOwned {
                    expert_ranges,
                    shared_owner,
                },
            ) => {
                let p = plan.ranks.len();
                // Resident `ExpertOwned` keeps full `0..total_inter`, full
                // `input_basis`, full per-expert `expert_output_norm` on each
                // expert's owner, and full `shared.output_norm` on `shared_owner`,
                // so `routed_forbids_feature_split` does NOT restrict `ExpertOwned`.
                let allow_sharding = !plan.is_single() && !plan.full_model_overlap_funded;
                if allow_sharding {
                    placement.expert_placement.validate(total_experts, p)?;
                    if total_shared.is_some() && shared_owner.is_none() && latent_width.is_none() {
                        return Err(
                            "ExpertOwned placement requires shared_owner when model has a shared expert"
                                .into(),
                        );
                    }
                    for r in 0..p {
                        // Latent-normed EP reduces in `latent_width` (4x smaller than
                        // `hidden`) and replicates `shared` on all ranks so ZERO second
                        // `hidden`-wide AllReduce is needed.
                        let owns_shared = total_shared.is_some()
                            && (latent_width.is_some() || *shared_owner == Some(r));
                        plan.ranks[r].expert = Some(ExpertShard {
                            intermediate: IndexRange::new(0, total_inter),
                            total_intermediate: total_inter,
                            shared_intermediate: owns_shared
                                .then(|| IndexRange::new(0, total_shared.unwrap())),
                            total_shared_intermediate: total_shared,
                            owned_experts: Some(expert_ranges[r]),
                            total_experts,
                            owns_shared,
                            sharded: true,
                            streamed_bank: false,
                            latent_width,
                        });
                    }
                } else {
                    for r in 0..p {
                        plan.ranks[r].expert = Some(ExpertShard {
                            intermediate: IndexRange::new(0, total_inter),
                            total_intermediate: total_inter,
                            shared_intermediate: total_shared.map(|s| IndexRange::new(0, s)),
                            total_shared_intermediate: total_shared,
                            owned_experts: None,
                            total_experts,
                            owns_shared: total_shared.is_some(),
                            sharded: false,
                            streamed_bank: false,
                            latent_width,
                        });
                    }
                }
            }
            (
                Some((total_experts, total_inter, total_shared, latent_width)),
                ExpertPlacement::Replicated,
            ) => {
                for r in 0..plan.ranks.len() {
                    plan.ranks[r].expert = Some(ExpertShard {
                        intermediate: IndexRange::new(0, total_inter),
                        total_intermediate: total_inter,
                        shared_intermediate: total_shared.map(|s| IndexRange::new(0, s)),
                        total_shared_intermediate: total_shared,
                        owned_experts: None,
                        total_experts,
                        owns_shared: true,
                        sharded: false,
                        streamed_bank: false,
                        latent_width,
                    });
                }
            }
            (
                Some((total_experts, total_inter, total_shared, latent_width)),
                ExpertPlacement::FeatureSplit { .. },
            ) => {
                let p = plan.ranks.len();
                let has_ffn = plan.ranks.iter().any(|r| !r.ffn.exclusive.is_empty());
                let rank_weights: Vec<u64> = plan
                    .ranks
                    .iter()
                    .map(|r| {
                        if has_ffn {
                            r.ffn.exclusive.len().max(1)
                        } else {
                            r.vocab.range.len().max(1)
                        }
                    })
                    .collect();
                let allow_sharding =
                    !plan.is_single() && !plan.full_model_overlap_funded && !routed_forbids_feature_split;
                let expert_ranges = if allow_sharding {
                    partition_aligned(total_inter, &rank_weights, expert_k_align)
                } else {
                    None
                };
                let shared_ranges = match (allow_sharding, total_shared) {
                    (true, Some(s)) => partition_aligned(s, &rank_weights, shared_k_align),
                    _ => None,
                };
                let sharded = expert_ranges.is_some()
                    && (total_shared.is_none() || shared_ranges.is_some());
                for r in 0..p {
                    let intermediate = if sharded {
                        expert_ranges.as_ref().unwrap()[r]
                    } else {
                        IndexRange::new(0, total_inter)
                    };
                    let shared_intermediate = total_shared.map(|s| {
                        if sharded {
                            shared_ranges.as_ref().unwrap()[r]
                        } else {
                            IndexRange::new(0, s)
                        }
                    });
                    plan.ranks[r].expert = Some(ExpertShard {
                        intermediate,
                        total_intermediate: total_inter,
                        shared_intermediate,
                        total_shared_intermediate: total_shared,
                        owned_experts: None,
                        total_experts,
                        owns_shared: total_shared.is_some(),
                        sharded,
                        streamed_bank: false,
                        latent_width,
                    });
                }
            }
        }

        // GatedDelta recurrent mixer head sharding (generic across Grouped & Tiled,
        // PerHead & PerChannel decay, Full & LowRank output gate, and rectangular
        // multi-step Gated DeltaProduct).
        let mut recurrent_spec: Option<(
            u64,
            u64,
            u64,
            u64,
            u64,
            RecurrentHeadMapping,
            bool,
            bool,
            bool,
        )> = None;
        let mut recurrent_uniform = true;
        for block in &decoder.blocks {
            for sublayer in &block.sublayers {
                if let magnitude_family_contracts::Operator::GatedDelta(delta) = &sublayer.op {
                    let spec = (
                        delta.key_heads,
                        delta.value_heads,
                        delta.width,
                        delta.value_width(),
                        delta.householder_steps,
                        delta.head_mapping,
                        matches!(delta.decay, RecurrentDecay::PerChannel { .. }),
                        matches!(delta.output_gate.projection, GateProjection::LowRank(_)),
                        delta.gate_norm_order == GateNormOrder::GateBeforeNorm,
                    );
                    if let Some(prev) = recurrent_spec {
                        if prev != spec {
                            recurrent_uniform = false;
                        }
                    } else {
                        recurrent_spec = Some(spec);
                    }
                }
            }
        }
        match (recurrent_spec, &placement.recurrent_mixers) {
            (None, RecurrentPlacement::Replicated) => {}
            (None, RecurrentPlacement::Sharded { .. }) => {
                return Err(
                    "sharded recurrent placement supplied for model with no GatedDelta sublayers"
                        .into(),
                );
            }
            (
                Some((
                    nk,
                    nv,
                    width,
                    value_width,
                    householder_steps,
                    head_mapping,
                    per_channel_decay,
                    low_rank_gate,
                    gate_before_norm,
                )),
                recurrent_placement,
            ) => {
                let p = plan.ranks.len();
                let partitions: Option<Vec<(IndexRange, IndexRange)>> = match recurrent_placement {
                    RecurrentPlacement::Replicated => None,
                    RecurrentPlacement::Sharded { ranges } => {
                        if plan.is_single() || plan.full_model_overlap_funded {
                            return Err(
                                "sharded recurrent placement is invalid for single-device or full-model-overlap plans"
                                    .into(),
                            );
                        }
                        if !recurrent_uniform {
                            return Err(
                                "sharded recurrent placement rejected: model contains non-uniform GatedDelta layers"
                                    .into(),
                            );
                        }
                        validate_recurrent_head_partition_rect(
                            nk,
                            nv,
                            width,
                            value_width,
                            matches!(head_mapping, RecurrentHeadMapping::Tiled),
                            ranges,
                            p,
                            recurrent_k_align,
                        )?;
                        Some(ranges.clone())
                    }
                };
                let sharded = partitions.is_some();
                for r in 0..p {
                    let (key_heads, value_heads) = if let Some(ref parts) = partitions {
                        parts[r]
                    } else {
                        (IndexRange::new(0, nk), IndexRange::new(0, nv))
                    };
                    plan.ranks[r].recurrent = Some(RecurrentShard {
                        key_heads,
                        total_key_heads: nk,
                        value_heads,
                        total_value_heads: nv,
                        width,
                        value_width,
                        householder_steps,
                        gate_before_norm,
                        head_mapping,
                        per_channel_decay,
                        low_rank_gate,
                        sharded,
                    });
                }
            }
        }
        if streamed_bank {
            plan.apply_streamed_bank(placement)?;
        }
        Ok(plan)
    }

    /// Reconcile a pre-built `MeshShardPlan` once each rank's admitted load
    /// plan has decided whether it uses a streamed `ExpertBank`
    /// (`rank_has_bank[r]`). Rejects mixed streamed/resident meshes and
    /// `ExpertOwned` placements (resident-only), and on uniform streamed meshes
    /// delegates to [`Self::apply_streamed_bank`].
    pub fn reconcile_streamed_bank(
        &mut self,
        placement: &PlacementPlan,
        rank_has_bank: &[bool],
    ) -> Result<(), String> {
        let p = self.ranks.len();
        if rank_has_bank.len() != p {
            return Err(format!(
                "rank_has_bank length {} != rank_count {p}",
                rank_has_bank.len()
            ));
        }
        // A bank can serve every expert of its own layers. Applying the
        // streamed EP mask here would silently drop routes on both stages.
        if let Some(layout) = self.stage_layout {
            return layout.validate_plan(self);
        }
        let banked_count = rank_has_bank.iter().filter(|&&b| b).count();
        if banked_count == 0 {
            return Ok(());
        }
        if banked_count < p {
            return Err(format!(
                "mixed streamed/resident expert banks across mesh ranks ({banked_count}/{p} streamed) are unsupported"
            ));
        }
        self.apply_streamed_bank(placement)
    }

    /// Single-owner streamed EP sharding transform on [`ExpertShard`]:
    /// rejects resident-only `ExpertOwned` placement, assigns static disjoint
    /// `owned_experts` ranges for `P >= 2` (`Holding::Banked` / full
    /// `[0, total_intermediate)` records, `sharded = true`,
    /// `streamed_bank = true`), and pins shared-expert ownership to rank 0.
    fn apply_streamed_bank(&mut self, placement: &PlacementPlan) -> Result<(), String> {
        if placement.expert_placement.is_expert_owned() {
            return Err(
                "rank 0: ExpertOwned placement is resident-only and incompatible with streamed expert banks"
                    .into(),
            );
        }
        let p = self.ranks.len();
        if p >= 2 {
            let has_ffn = self.ranks.iter().any(|r| !r.ffn.exclusive.is_empty());
            let rank_weights: Vec<u64> = self
                .ranks
                .iter()
                .map(|r| {
                    if has_ffn {
                        r.ffn.exclusive.len().max(1)
                    } else {
                        r.vocab.range.len().max(1)
                    }
                })
                .collect();
            let total_experts = self
                .ranks
                .iter()
                .find_map(|r| r.expert.as_ref().map(|e| e.total_experts));
            if let Some(total_e) = total_experts {
                let expert_ranges = if total_e >= p as u64 {
                    partition_experts(total_e, &rank_weights).ok_or_else(|| {
                        format!(
                            "failed to partition {total_e} streamed experts across {p} ranks"
                        )
                    })?
                } else {
                    (0..p)
                        .map(|r| {
                            let start = (r as u64).min(total_e);
                            let end = ((r as u64) + 1).min(total_e);
                            IndexRange::new(start, end)
                        })
                        .collect()
                };
                let shared_owner = placement
                    .streamed_shared_owner
                    .filter(|&owner| owner < p)
                    .unwrap_or(0);
                for (idx, r) in self.ranks.iter_mut().enumerate() {
                    if let Some(exp) = &mut r.expert {
                        let owns_shared = exp.total_shared_intermediate.is_some()
                            && (exp.latent_width.is_some() || r.rank == shared_owner);
                        exp.intermediate = IndexRange::new(0, exp.total_intermediate);
                        exp.owned_experts = Some(expert_ranges[idx]);
                        exp.sharded = true;
                        exp.streamed_bank = true;
                        exp.owns_shared = owns_shared;
                        exp.shared_intermediate = owns_shared.then(|| {
                            IndexRange::new(0, exp.total_shared_intermediate.unwrap())
                        });
                    }
                }
                return Ok(());
            }
        }
        for r in &mut self.ranks {
            if let Some(exp) = &mut r.expert {
                exp.intermediate = IndexRange::new(0, exp.total_intermediate);
                exp.streamed_bank = true;
                if !exp.is_sharded() && r.rank > 0 {
                    exp.owns_shared = false;
                    exp.shared_intermediate = None;
                }
            }
        }
        Ok(())
    }

    /// Number of active ranks (`P >= 1`).
    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    /// True iff `P == 1`.
    pub fn is_single(&self) -> bool {
        self.ranks.len() == 1
    }

    /// Optimal FFN column dispatch for a launch of `rows` tokens.
    pub fn ffn_dispatch_for_rows(&self, rows: u64) -> &RowClassDispatch {
        self.ffn_placement.dispatch_for_rows(rows)
    }

    /// Resolve `is_single`, drafter ownership, shared-expert ownership, and
    /// `full_model_resident` uniformly for [`Self::weight_slice_for`] and
    /// [`Self::weight_slice_for_shape`].
    fn rank_early_weight_slice(
        &self,
        role: WeightRole,
        r: &RankShardPlan,
    ) -> Option<Option<AxisSlice>> {
        if self.is_single() {
            return Some(Some(AxisSlice::Full));
        }
        if self.stage_layout.is_some() {
            match role.scope {
                // Roles have already been reindexed from a rank-local
                // definition. Preserve all heads and all expert channels.
                WeightScope::TargetSublayer(_) | WeightScope::TargetBranch { .. } => {
                    return Some(Some(AxisSlice::Full));
                }
                // Entry, output (including MTP sharing) and component
                // ownership follow the existing readout preparation rules.
                _ => {}
            }
        }
        // Drafter weights (MTP, DFlash, LiLiCorr) live strictly on rank 0.
        if matches!(
            role.scope,
            WeightScope::HeadBlock(_)
                | WeightScope::HeadSublayer(_)
                | WeightScope::HeadBranch { .. }
                | WeightScope::Draft
                | WeightScope::DraftSublayer(_)
                | WeightScope::CorrectorLayer(_)
        ) {
            return Some(r.owns_drafter.then_some(AxisSlice::Full));
        }
        // Shared-expert weights live only on ranks that own the shared expert
        // (including streamed non-owner ranks even when `full_model_resident`).
        if matches!(
            role.kind,
            WeightKind::SharedGate
                | WeightKind::SharedUp
                | WeightKind::SharedDown
                | WeightKind::SharedRouter
                | WeightKind::SharedOutputNorm
        ) && r.expert.as_ref().is_some_and(|e| !e.owns_shared)
        {
            return Some(None);
        }
        if r.full_model_resident {
            return Some(Some(AxisSlice::Full));
        }
        None
    }

    /// Shape-aware variant of [`Self::weight_slice_for`] that uses `shape` to
    /// derive exact per-layer strides for variable-`head_dim` attention (e.g.
    /// Inkling 2 SWA vs Full), per-head norms/sinks/rel-bias/short-conv, and
    /// DeepSeek 4.1 `OutputProjection::GroupedLowRank`.
    pub fn weight_slice_for_shape(
        &self,
        role: WeightRole,
        rank: usize,
        shape: &[u64],
    ) -> Option<AxisSlice> {
        let r = self.ranks.get(rank)?;
        if let Some(early) = self.rank_early_weight_slice(role, r) {
            return early;
        }

        let layer_attn = attention_scope_key(role.scope)
            .and_then(|key| r.layer_attention.get(&key).copied());
        let (q_full, q_range, kv_full, kv_range) = match layer_attn {
            Some(la) => (la.total_q_heads, la.q_heads, la.total_kv_heads, la.kv_heads),
            None => (
                self.total_q_heads,
                r.attention.q_heads,
                self.total_kv_heads,
                r.attention.kv_heads,
            ),
        };
        let q_is_full = q_range.start == 0 && q_range.end == q_full;
        let q_rows_slice = |total_rows: u64| -> AxisSlice {
            if q_is_full || q_full == 0 || !total_rows.is_multiple_of(q_full) {
                return AxisSlice::Full;
            }
            let stride = total_rows / q_full;
            AxisSlice::Rows {
                start: q_range.start * stride,
                len: q_range.len() * stride,
            }
        };
        let q_cols_slice = |total_cols: u64| -> AxisSlice {
            if q_is_full || q_full == 0 || !total_cols.is_multiple_of(q_full) {
                return AxisSlice::Full;
            }
            let stride = total_cols / q_full;
            AxisSlice::Cols {
                start: q_range.start * stride,
                len: q_range.len() * stride,
            }
        };

        let kv_is_full = r.attention.replicated_kv_on_rank_0
            || (kv_range.start == 0 && kv_range.end == kv_full);
        let kv_rows_slice = |total_rows: u64| -> AxisSlice {
            if kv_is_full || kv_full == 0 || !total_rows.is_multiple_of(kv_full) {
                return AxisSlice::Full;
            }
            let stride = total_rows / kv_full;
            AxisSlice::Rows {
                start: kv_range.start * stride,
                len: kv_range.len() * stride,
            }
        };

        let slice = match role.kind {
            WeightKind::Query
            | WeightKind::QueryGate
            | WeightKind::QueryKeys
            | WeightKind::AttentionGate
            | WeightKind::RelativeQuery
            | WeightKind::RelativeQueryNorm
            | WeightKind::AttentionSinks => shape.first().copied().map_or(AxisSlice::Full, q_rows_slice),
            WeightKind::QueryNorm => {
                // 2D `[n_head, head_dim]` L2-clip scale slices per Q-head;
                // 1D `[head_dim]` shared RMS head norm replicates.
                if shape.len() == 2 && shape[0] == q_full {
                    q_rows_slice(shape[0])
                } else {
                    AxisSlice::Full
                }
            }
            WeightKind::KeyNorm => {
                // 2D `[kv_heads, head_dim]` L2-clip scale slices per KV-head;
                // 1D `[head_dim]` shared RMS head norm replicates.
                if shape.len() == 2 && shape[0] == kv_full {
                    kv_rows_slice(shape[0])
                } else {
                    AxisSlice::Full
                }
            }
            WeightKind::Key
            | WeightKind::Value
            | WeightKind::KeyShortConv
            | WeightKind::ValueShortConv
            | WeightKind::KeyShortConvDynamic
            | WeightKind::ValueShortConvDynamic => {
                shape.first().copied().map_or(AxisSlice::Full, kv_rows_slice)
            }
            WeightKind::AttentionOutputGrouped => {
                // `[groups * rank, heads_per_group * width]`: proportional to Q-head share.
                if q_is_full || q_full == 0 {
                    AxisSlice::Full
                } else if let Some(&n) = shape.first() {
                    if (n * q_range.start).is_multiple_of(q_full)
                        && (n * q_range.len()).is_multiple_of(q_full)
                    {
                        AxisSlice::Rows {
                            start: (n * q_range.start) / q_full,
                            len: (n * q_range.len()) / q_full,
                        }
                    } else {
                        AxisSlice::Full
                    }
                } else {
                    AxisSlice::Full
                }
            }
            WeightKind::AttentionOutput => {
                if shape.len() >= 2 {
                    let cols = shape[shape.len() - 1];
                    if (cols * q_range.start).is_multiple_of(q_full.max(1))
                        && (cols * q_range.len()).is_multiple_of(q_full.max(1))
                        && !q_is_full
                    {
                        AxisSlice::Cols {
                            start: (cols * q_range.start) / q_full,
                            len: (cols * q_range.len()) / q_full,
                        }
                    } else {
                        q_cols_slice(cols)
                    }
                } else {
                    r.attention.o_proj_slice(self.total_q_heads)
                }
            }
            _ => return self.weight_slice_for(role, rank),
        };
        Some(slice)
    }

    /// Resolve the physical [`AxisSlice`] for `(role, rank)`.
    ///
    /// - `P == 1`: always [`AxisSlice::Full`].
    /// - Drafter (`Head` / `Draft`) weights: [`AxisSlice::Full`] on rank 0,
    ///   absent/not imported on ranks `1..P`.
    /// - Column-parallel (`DenseGate`, `DenseUp`, `AttentionQuery`, `Output`,
    ///   `OutputPlane`): [`AxisSlice::Rows`].
    /// - Row-parallel (`DenseDown`, `AttentionOutput`): [`AxisSlice::Cols`].
    /// - Attention KV (`AttentionKey`, `AttentionValue`): [`AxisSlice::Rows`]
    ///   (or [`AxisSlice::Full`] when KV is replicated).
    /// - Norms, embeddings, biases, routers: [`AxisSlice::Full`] (replicated).
    pub fn weight_slice_for(&self, role: WeightRole, rank: usize) -> Option<AxisSlice> {
        let r = self.ranks.get(rank)?;
        if let Some(early) = self.rank_early_weight_slice(role, r) {
            return early;
        }
        let layer_dense = attention_scope_key(role.scope)
            .and_then(|key| r.layer_dense_ffn.get(&key).copied());
        let (ffn_total, ffn_range) = match layer_dense {
            Some(ld) => (ld.total_intermediate, ld.intermediate),
            None => (self.total_ffn_intermediate, r.ffn.resident),
        };
        let slice = match role.kind {
            WeightKind::DenseGate | WeightKind::DenseUp => {
                if ffn_range.start == 0 && ffn_range.end == ffn_total {
                    AxisSlice::Full
                } else {
                    AxisSlice::Rows {
                        start: ffn_range.start,
                        len: ffn_range.len(),
                    }
                }
            }
            WeightKind::DenseDown => {
                if ffn_range.start == 0 && ffn_range.end == ffn_total {
                    AxisSlice::Full
                } else {
                    AxisSlice::Cols {
                        start: ffn_range.start,
                        len: ffn_range.len(),
                    }
                }
            }
            WeightKind::ExpertGate | WeightKind::ExpertUp => r
                .expert
                .as_ref()
                .map_or(AxisSlice::Full, ExpertShard::expert_up_slice),
            WeightKind::ExpertDown => r
                .expert
                .as_ref()
                .map_or(AxisSlice::Full, ExpertShard::expert_down_slice),
            WeightKind::ExpertOutputNorm => r
                .expert
                .as_ref()
                .map_or(AxisSlice::Full, ExpertShard::expert_output_norm_slice),
            WeightKind::SharedGate | WeightKind::SharedUp => r
                .expert
                .as_ref()
                .map_or(AxisSlice::Full, ExpertShard::shared_up_slice),
            WeightKind::SharedDown => r
                .expert
                .as_ref()
                .map_or(AxisSlice::Full, ExpertShard::shared_down_slice),
            WeightKind::Query | WeightKind::AttentionGate => {
                r.attention.q_proj_slice(self.total_q_heads)
            }
            WeightKind::QueryGate => r.attention.q_gate_proj_slice(self.total_q_heads),
            WeightKind::Key | WeightKind::Value => {
                r.attention.kv_proj_slice(self.total_kv_heads)
            }
            WeightKind::AttentionOutput => r.attention.o_proj_slice(self.total_q_heads),
            WeightKind::RecurrentQueryKeyValue
            | WeightKind::RecurrentConvolution
            | WeightKind::RecurrentConvolutionBias => r
                .recurrent
                .as_ref()
                .map_or(AxisSlice::Full, RecurrentShard::qkv_slice),
            WeightKind::RecurrentBeta => r
                .recurrent
                .as_ref()
                .map_or(AxisSlice::Full, RecurrentShard::beta_slice),
            WeightKind::RecurrentDecay => r
                .recurrent
                .as_ref()
                .map_or(AxisSlice::Full, RecurrentShard::value_head_rows),
            WeightKind::RecurrentAlpha => r.recurrent.as_ref().map_or(AxisSlice::Full, |rec| {
                if rec.per_channel_decay {
                    AxisSlice::Full
                } else {
                    rec.value_head_rows()
                }
            }),
            WeightKind::RecurrentAlphaUp | WeightKind::RecurrentGateUp => r
                .recurrent
                .as_ref()
                .map_or(AxisSlice::Full, RecurrentShard::value_channel_rows),
            WeightKind::RecurrentTimeBias => r.recurrent.as_ref().map_or(AxisSlice::Full, |rec| {
                if rec.per_channel_decay {
                    rec.value_channel_rows()
                } else {
                    rec.value_head_rows()
                }
            }),
            WeightKind::RecurrentGate => r.recurrent.as_ref().map_or(AxisSlice::Full, |rec| {
                if rec.low_rank_gate {
                    AxisSlice::Full
                } else {
                    rec.value_channel_rows()
                }
            }),
            WeightKind::RecurrentNorm => r.recurrent.as_ref().map_or(AxisSlice::Full, |rec| {
                if rec.gate_before_norm {
                    rec.value_channel_rows()
                } else {
                    AxisSlice::Full
                }
            }),
            WeightKind::RecurrentOutput => r
                .recurrent
                .as_ref()
                .map_or(AxisSlice::Full, RecurrentShard::output_slice),
            WeightKind::Output | WeightKind::OutputPlane(_) => r.vocab.output_slice(),
            _ => AxisSlice::Full,
        };
        Some(slice)
    }

    /// Construct a [`AxisSlice::MultiRows`] slice for a fused projection tensor
    /// made of contiguous head-sharded sections (e.g. `StateSpace` `z|x|B|C|dt`
    /// or `GatedDelta` `q|k|v`).
    ///
    /// `sections` lists `(section_row_offset, rows_per_head, total_heads)` for
    /// each concatenated section in the fused tensor; each section is sliced
    /// proportionally to `rank`'s Q-head range.
    pub fn fused_head_multi_rows(
        &self,
        rank: usize,
        sections: &[(u64, u64, u64)],
    ) -> Result<AxisSlice, String> {
        let r = self
            .ranks
            .get(rank)
            .ok_or_else(|| format!("rank {rank} out of bounds"))?;
        if self.is_single() || r.full_model_resident {
            return Ok(AxisSlice::Full);
        }
        let p = self.ranks.len() as u64;
        let mut ranges = Vec::with_capacity(sections.len());
        for &(offset, rows_per_head, total_heads) in sections {
            if total_heads == 0 || rows_per_head == 0 {
                return Err("fused section must have non-zero heads and rows_per_head".into());
            }
            // Proportional head slice matching this rank's Q-head fraction.
            let h_start = (r.attention.q_heads.start * total_heads) / self.total_q_heads.max(1);
            let h_end = if rank + 1 == p as usize {
                total_heads
            } else {
                (r.attention.q_heads.end * total_heads) / self.total_q_heads.max(1)
            };
            if h_end <= h_start {
                return Err(format!(
                    "rank {rank} received empty fused head slice for total_heads={total_heads}"
                ));
            }
            ranges.push((
                offset + h_start * rows_per_head,
                (h_end - h_start) * rows_per_head,
            ));
        }
        Ok(AxisSlice::MultiRows(ranges))
    }

    /// Verify that a sharded prefill of `prefill_rows` followed by a decode of
    /// `decode_rows` has complete weight and KV coverage on every executing
    /// rank — even when `overlap_columns == 0` (zero replication slack).
    ///
    /// Specifically checks:
    /// 1. Prefill FFN dispatch partitions `[0, total_ffn_intermediate)` and every
    ///    rank's dispatched columns lie inside its resident weights.
    /// 2. Decode FFN dispatch partitions `[0, total_ffn_intermediate)` and every
    ///    executing decode rank holds all columns it is dispatched to run.
    /// 3. If decode runs on rank 0 alone (`decode_active_ranks == [0]`) while
    ///    prefill is sharded (`P > 1`), then rank 0 MUST have full weights and
    ///    `replicated_kv_on_rank_0 == true` (funded mirror). Otherwise decode
    ///    runs sharded across all `P` ranks, each reading the KV heads it wrote
    ///    during prefill.
    /// 4. Vocab shards partition `[0, total_vocab)` cleanly on 32-token
    ///    boundaries.
    pub fn verify_prefill_decode_coverage(
        &self,
        prefill_rows: u64,
        decode_rows: u64,
    ) -> Result<(), String> {
        if let Some(layout) = self.stage_layout {
            return layout.validate_plan(self);
        }
        let p = self.ranks.len();

        // 1. Prefill FFN coverage.
        let prefill_disp = self.ffn_dispatch_for_rows(prefill_rows);
        let mut cursor = 0u64;
        for (rank, &range) in prefill_disp.ranges.iter().enumerate() {
            if range.start != cursor || !self.ranks[rank].ffn.resident.contains_range(range) {
                return Err(format!(
                    "prefill M={prefill_rows} rank {rank} dispatch {range:?} violates resident {:?} or continuity (expected start {cursor})",
                    self.ranks[rank].ffn.resident
                ));
            }
            cursor = range.end;
        }
        if cursor != self.total_ffn_intermediate {
            return Err(format!(
                "prefill FFN dispatch covers {cursor}, expected {}",
                self.total_ffn_intermediate
            ));
        }

        // 2. Decode FFN & KV coverage.
        if self.decode_active_ranks.len() == 1 && p > 1 {
            let dec_rank = self.decode_active_ranks[0];
            if !self.ranks[dec_rank].full_model_resident {
                return Err(format!(
                    "single-rank decode on rank {dec_rank} requires full_model_resident"
                ));
            }
            let dec_has_full_kv = self.ranks[dec_rank].attention.kv_heads
                == IndexRange::new(0, self.total_kv_heads);
            if !self.ranks[dec_rank].attention.replicated_kv_on_rank_0 && !dec_has_full_kv {
                return Err(format!(
                    "single-rank decode on rank {dec_rank} lacks prompt KV coverage (replicated_kv_on_rank_0 is false)"
                ));
            }
        } else {
            let decode_disp = self.ffn_dispatch_for_rows(decode_rows);
            let mut d_cursor = 0u64;
            for (rank, &range) in decode_disp.ranges.iter().enumerate() {
                if range.start != d_cursor || !self.ranks[rank].ffn.resident.contains_range(range) {
                    return Err(format!(
                        "decode M={decode_rows} rank {rank} dispatch {range:?} violates resident {:?} or continuity",
                        self.ranks[rank].ffn.resident
                    ));
                }
                d_cursor = range.end;
            }
            if d_cursor != self.total_ffn_intermediate {
                return Err(format!(
                    "decode FFN dispatch covers {d_cursor}, expected {}",
                    self.total_ffn_intermediate
                ));
            }
        }

        // 3. Vocab partition coverage.
        let mut v_cursor = 0u64;
        for (rank, r) in self.ranks.iter().enumerate() {
            if r.vocab.range.start != v_cursor {
                return Err(format!(
                    "rank {rank} vocab range {:?} breaks contiguous partition at {v_cursor}",
                    r.vocab.range
                ));
            }
            v_cursor = r.vocab.range.end;
        }
        if v_cursor != self.total_vocab {
            return Err(format!(
                "vocab shards cover {v_cursor}, expected {}",
                self.total_vocab
            ));
        }
        Ok(())
    }

    /// Clamp vocabulary shard ranges to the actual `output.weight` row count
    /// `actual_vocab` when a model's metadata `decoder.vocabulary` is padded
    /// above the stored output tensor rows (e.g. `201024` vs `200058`).
    /// Preserves 32-token start alignment and contiguous `[0, actual_vocab)`
    /// coverage across all ranks.
    pub fn clamp_vocab(&mut self, actual_vocab: u64) {
        if actual_vocab == 0 || actual_vocab >= self.total_vocab {
            return;
        }
        for r in &mut self.ranks {
            let start = r.vocab.range.start.min(actual_vocab);
            let end = r.vocab.range.end.min(actual_vocab);
            r.vocab.range = IndexRange::new(start, end);
            r.vocab.total_vocab = actual_vocab;
        }
        self.total_vocab = actual_vocab;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_cost_model::{
        solve_placement, DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry,
        PlacementInput, WorkloadPrior,
    };

    fn routed_placement_fixture() -> (ModelDefinition, PlacementPlan) {
        use magnitude_family_contracts::*;
        let w = |name: &str, shape: Vec<u64>| WeightDescriptor {
            name: name.to_owned(),
            shape,
            transforms: Vec::new(),
        };
        let hidden = 2048u64;
        let q_heads = 16u64;
        let kv_heads = 2u64;
        let head_dim = 128u64;
        let experts = 8u64;
        let expert_inter = 512u64;
        let shared_inter = 512u64;
        let vocab = 32768u64;
        let routed = RoutedFfn {
            experts,
            selected: 2,
            intermediate: expert_inter,
            routed_input: None,
            router: Router {
                weight: w("blk.0.ffn_gate_inp.weight", vec![experts, hidden]),
                input: RouterInput::Operator,
                selection: ExpertSelection::TopK {
                    bias: None,
                    bias_space: RouterBiasSpace::Score,
                },
                media_bias: None,
                score: ScoreFunction::Softmax,
                normalization: RouteNormalization::Sum,
                scale: 1.0,
            },
            expert_up: FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                gate: w("blk.0.ffn_gate_exps.weight", vec![experts, expert_inter, hidden]),
                up: w("blk.0.ffn_up_exps.weight", vec![experts, expert_inter, hidden]),
            },
            expert_down: w("blk.0.ffn_down_exps.weight", vec![experts, hidden, expert_inter]),
            expert_scale: None,
            expert_output_norm: None,
            input_basis: None,
            latent: None,
            shared: Some(SharedExpert {
                intermediate: shared_inter,
                up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: w("blk.0.ffn_gate_shexp.weight", vec![shared_inter, hidden]),
                    up: w("blk.0.ffn_up_shexp.weight", vec![shared_inter, hidden]),
                },
                down: w("blk.0.ffn_down_shexp.weight", vec![hidden, shared_inter]),
                gate: SharedExpertGate::Sigmoid(w("blk.0.ffn_gate_inp_shexp.weight", vec![hidden])),
                output_norm: None,
            }),
        };
        let attn = Attention {
            heads: q_heads,
            kv_heads,
            width: head_dim,
            query: QueryProjection::Full(w("blk.0.attn_q.weight", vec![q_heads * head_dim, hidden])),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![HistorySource::visible(HistoryRows::Own(
                RowProducer::Projected(ProjectedRows {
                    key: w("blk.0.attn_k.weight", vec![kv_heads * head_dim, hidden]),
                    value: ValueSource::Projected(w(
                        "blk.0.attn_v.weight",
                        vec![kv_heads * head_dim, hidden],
                    )),
                    key_norm: HeadNorm::None,
                    value_norm: ValueNorm::None,
                    key_conv: None,
                    value_conv: None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                }),
            ))],
            rotary: Rotary::None,
            relative_bias: None,
            scale: 1.0 / (head_dim as f64).sqrt(),
            log_scale: None,
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::Full(w(
                "blk.0.attn_output.weight",
                vec![hidden, q_heads * head_dim],
            )),
        };
        let def = ModelDefinition {
            family: FamilyId("test-moe".to_owned()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                hidden,
                vocabulary: vocab,
                context_limit: 4096,
                activation_dtype: ActivationDType::BF16,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: w("token_embd.weight", vec![vocab, hidden]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks: vec![Block {
                    transition: None,
                    sublayers: vec![
                        Sublayer {
                            input: InputNorm::Rms(RmsNorm {
                                weight: w("blk.0.attn_norm.weight", vec![hidden]),
                                epsilon: 1e-6,
                            }),
                            op: Operator::Attention(Box::new(attn)),
                            post_conv: None,
                            output: OutputForm::Residual,
                        },
                        Sublayer {
                            input: InputNorm::Rms(RmsNorm {
                                weight: w("blk.0.ffn_norm.weight", vec![hidden]),
                                epsilon: 1e-6,
                            }),
                            op: Operator::RoutedFfn(Box::new(routed)),
                            post_conv: None,
                            output: OutputForm::Residual,
                        },
                    ],
                }],
                exit: ExitForm {
                    norm: ExitNorm::Rms(RmsNorm {
                        weight: w("output_norm.weight", vec![hidden]),
                        epsilon: 1e-6,
                    }),
                    output: w("output.weight", vec![vocab, hidden]),
                    softcap: None,
                    unpadded_vocabulary: Some(vocab),
                },
            },
            head: None,
            draft: None,
            vision: None,
        };

        let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
        let rtx5090 = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let geom = ModelGeometry::dense(hidden, 8192, kv_heads, q_heads, 40, vocab, 0.5, 256);
        let mut placement = solve_placement(&PlacementInput::two_device(
            [rtx5090.clone(), rtx5090],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("2x 5090 placement");
        assert_eq!(placement.active_devices.len(), 2);
        placement.full_model_overlap_funded = false;
        placement.expert_placement = ExpertPlacement::Replicated;
        (def, placement)
    }

    #[test]
    fn mesh_r5_stage_ownership_precedes_expert_and_state_plans() {
        use crate::mesh::sharded::stage_pipeline::StageLayout;
        use magnitude_family_contracts::{HistoryRows, SublayerIndex};
        let (mut def, placement) = routed_placement_fixture();
        let template = def.decoder.blocks[0].clone();
        def.decoder.blocks = (0..48).map(|i| {
            let mut block = template.clone();
            let Operator::RoutedFfn(experts) = &mut block.sublayers[1].op else { unreachable!() };
            experts.expert_down.name = format!("blk.{i}.ffn_down_exps.weight");
            block
        }).collect();
        let layout = StageLayout::from_definition(&def, 2).unwrap();
        let mut plan = MeshShardPlan::from_definition_for_streamed(&def, &placement, true).unwrap();
        layout.configure_plan(&mut plan).unwrap();
        plan.reconcile_streamed_bank(&placement, &[true, true]).unwrap();
        plan.verify_prefill_decode_coverage(1024, 5).unwrap();
        for rank in 0..2 {
            let local = crate::mesh::sharded::shard_model_definition(&def, &plan, rank).unwrap();
            let start = rank * 24;
            assert_eq!(local.decoder.blocks, def.decoder.blocks[start..start + 24]);
            let r = &plan.ranks[rank];
            assert_eq!(r.layer_attention.len(), 24);
            assert!(r.layer_attention.contains_key(&(0, 0, None)));
            assert!(r.layer_attention.contains_key(&(23, 0, None)));
            assert_eq!(r.attention.q_heads, IndexRange::new(0, 16));
            assert_eq!(r.attention.kv_heads, IndexRange::new(0, 2));
            let exp = r.expert.as_ref().unwrap();
            assert!(!exp.sharded && !exp.streamed_bank && exp.owns_shared);
            assert_eq!(exp.owned_experts, None);
            let role = WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 }),
                kind: WeightKind::ExpertDown,
            };
            assert_eq!(plan.weight_slice_for(role, rank), Some(AxisSlice::Full));
        }
        assert!(layout.rank_definition(&def, 2).is_err());
        assert!(StageLayout::from_definition(&def, 1).is_err());
        plan.ranks[1].expert.as_mut().unwrap().sharded = true;
        assert!(plan.verify_prefill_decode_coverage(1024, 5).is_err());
        let Operator::Attention(attn) = &mut def.decoder.blocks[24].sublayers[0].op else { unreachable!() };
        attn.history[0].rows = HistoryRows::Shared {
            source: SublayerIndex { block: 0, sublayer: 0 },
            part: 0,
        };
        assert!(StageLayout::from_definition(&def, 2).is_err());
        def.decoder.blocks.pop();
        assert!(StageLayout::from_definition(&def, 2).is_err());
    }

    #[test]
    fn replicated_expert_placement_stays_unsharded_without_full_model_overlap() {
        let (def, placement) = routed_placement_fixture();
        let Operator::RoutedFfn(routed) = &def.decoder.blocks[0].sublayers[1].op else { unreachable!() };
        let experts = routed.experts;
        let expert_inter = routed.intermediate;
        let shared_inter = routed.shared.as_ref().unwrap().intermediate;

        let plan = MeshShardPlan::from_definition(&def, &placement)
            .expect("replicated expert placement plan");
        assert_eq!(plan.ranks.len(), 2);
        for r in 0..2 {
            let exp = plan.ranks[r].expert.as_ref().expect("expert shard present");
            assert!(
                !exp.is_sharded(),
                "ExpertPlacement::Replicated must keep is_sharded() == false on rank {r}"
            );
            assert_eq!(exp.intermediate, IndexRange::new(0, expert_inter));
            assert_eq!(exp.shared_intermediate, Some(IndexRange::new(0, shared_inter)));
            assert_eq!(exp.owned_experts, None);
            assert!(exp.owns_shared);
            assert_eq!(exp.expert_up_slice(), AxisSlice::Full);
            assert_eq!(exp.expert_down_slice(), AxisSlice::Full);
        }

        // Streamed EP sharding owned directly by `MeshShardPlan`.
        let streamed_plan = MeshShardPlan::from_definition_for_streamed(&def, &placement, true)
            .expect("streamed expert placement plan");
        assert_eq!(streamed_plan.ranks.len(), 2);
        let mut covered = 0u64;
        for r in 0..2 {
            let exp = streamed_plan.ranks[r].expert.as_ref().expect("streamed expert shard");
            assert!(exp.is_sharded());
            assert!(exp.streamed_bank);
            let owned = exp.owned_experts.expect("disjoint owned_experts");
            assert_eq!(owned.start, covered);
            covered = owned.end;
            assert!(exp.physical_owned_experts().is_none());
            assert_eq!(exp.owns_shared, r == 0);
            assert_eq!(
                exp.shared_intermediate,
                (r == 0).then(|| IndexRange::new(0, shared_inter))
            );
            assert_eq!(exp.expert_up_slice(), AxisSlice::Full);
            assert_eq!(exp.expert_down_slice(), AxisSlice::Full);
        }

        // Streamed EP with `streamed_shared_owner = Some(1)` moves shared-expert
        // ownership off rank 0 onto rank 1 while keeping disjoint routed experts.
        let mut peer_shared_placement = placement.clone();
        peer_shared_placement.streamed_shared_owner = Some(1);
        let peer_streamed_plan =
            MeshShardPlan::from_definition_for_streamed(&def, &peer_shared_placement, true)
                .expect("streamed expert plan with streamed_shared_owner=Some(1)");
        for r in 0..2 {
            let exp = peer_streamed_plan.ranks[r]
                .expert
                .as_ref()
                .expect("streamed expert shard");
            assert!(exp.is_sharded() && exp.streamed_bank);
            assert_eq!(exp.owns_shared, r == 1);
            assert_eq!(
                exp.shared_intermediate,
                (r == 1).then(|| IndexRange::new(0, shared_inter))
            );
        }
        assert_eq!(covered, experts);

        let mut reconciled = plan.clone();
        assert!(reconciled
            .reconcile_streamed_bank(&placement, &[true, false])
            .is_err());
        reconciled
            .reconcile_streamed_bank(&placement, &[true, true])
            .expect("uniform streamed bank reconcile");
        assert_eq!(reconciled, streamed_plan);

        let mut eo_placement = placement.clone();
        eo_placement.expert_placement = ExpertPlacement::ExpertOwned {
            expert_ranges: vec![IndexRange::new(0, 4), IndexRange::new(4, 8)],
            shared_owner: Some(0),
        };
        assert!(MeshShardPlan::from_definition_for_streamed(&def, &eo_placement, true).is_err());
    }

    /// End-to-end `solve_placement -> MeshShardPlan::from_definition -> shard_model_definition ->
    /// weight_slice_for_shape -> validate_slice(Q6K)` regression suite for odd `P=3` and
    /// non-divisor `P` across all model families: Qwen4-35B-A3B, Qwen3.5/3.8, DeepSeek 4.1
    /// (MLA Absorbed + GroupedLowRank), Gemma 4 (heterogeneous per-layer KV + Parallel + Shared),
    /// Inkling 2 (L2Clip + Separate gate + RelativeBias + ShortConv), and Ergo.
    #[test]
    fn shard_model_definition_and_q6k_slices_valid_for_odd_p_across_all_families() {
        use crate::mesh::{shard_model_definition, validate_slice};
        use magnitude_artifacts::gguf::Encoding;
        use magnitude_cost_model::{
            AttentionLayerGeometry, MoeGeometry, RecurrentGeometry,
        };
        use magnitude_family_contracts::*;
        use std::collections::BTreeMap;

        let w = |name: &str, shape: Vec<u64>| WeightDescriptor {
            name: name.to_owned(),
            shape,
            transforms: Vec::new(),
        };
        let rms = |name: &str, dim: u64| RmsNorm {
            weight: w(name, vec![dim]),
            epsilon: 1e-6,
        };
        let make_def = |family: &str, hidden: u64, vocab: u64, blocks: Vec<Block>| {
            let def = ModelDefinition {
                family: FamilyId(family.to_owned()),
                artifact_identity: PackageIdentity {
                    target: ArtifactIdentity([0; 32]),
                    projector: None,
                },
                inputs: InputSemantics { coordinate_axes: 1 },
                decoder: Decoder {
                    hidden,
                    vocabulary: vocab,
                    context_limit: 4096,
                    activation_dtype: ActivationDType::BF16,
                    residual: ResidualForm::Single,
                    entry: EntryForm {
                        embedding: w("token_embd.weight", vec![vocab, hidden]),
                        scale: EmbeddingScale::Unit,
                        norm: None,
                        per_layer: None,
                    },
                    blocks,
                    exit: ExitForm {
                        norm: ExitNorm::Rms(rms("output_norm.weight", hidden)),
                        output: w("output.weight", vec![vocab, hidden]),
                        softcap: None,
                        unpadded_vocabulary: Some(vocab),
                    },
                },
                head: None,
                draft: None,
                vision: None,
            };
            def.validate()
                .unwrap_or_else(|e| panic!("fixture {family} invalid before sharding: {e}"));
            def
        };

        let routed_op = |p: &str, hidden: u64, experts: u64, inter: u64, shared_inter: Option<u64>| {
            Operator::RoutedFfn(Box::new(RoutedFfn {
                experts,
                selected: 2,
                intermediate: inter,
                routed_input: None,
                router: Router {
                    weight: w(&format!("{p}ffn_gate_inp.weight"), vec![experts, hidden]),
                    input: RouterInput::Operator,
                    selection: ExpertSelection::TopK {
                        bias: None,
                        bias_space: RouterBiasSpace::Score,
                    },
                    media_bias: None,
                    score: ScoreFunction::Softmax,
                    normalization: RouteNormalization::Sum,
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: w(&format!("{p}ffn_gate_exps.weight"), vec![experts, inter, hidden]),
                    up: w(&format!("{p}ffn_up_exps.weight"), vec![experts, inter, hidden]),
                },
                expert_down: w(&format!("{p}ffn_down_exps.weight"), vec![experts, hidden, inter]),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: shared_inter.map(|s| SharedExpert {
                    intermediate: s,
                    up: FeedForwardUp::Gated {
                        activation: ActivationFunction::Silu,
                        limit: None,
                        gate: w(&format!("{p}ffn_gate_shexp.weight"), vec![s, hidden]),
                        up: w(&format!("{p}ffn_up_shexp.weight"), vec![s, hidden]),
                    },
                    down: w(&format!("{p}ffn_down_shexp.weight"), vec![hidden, s]),
                    gate: SharedExpertGate::None,
                    output_norm: None,
                }),
            }))
        };

        let dense_op = |p: &str, hidden: u64, inter: u64| {
            Operator::DenseFfn(Box::new(DenseFfn {
                intermediate: inter,
                up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: w(&format!("{p}ffn_gate.weight"), vec![inter, hidden]),
                    up: w(&format!("{p}ffn_up.weight"), vec![inter, hidden]),
                },
                down: w(&format!("{p}ffn_down.weight"), vec![hidden, inter]),
            }))
        };

        let gated_delta_op = |p: &str, hidden: u64, nk: u64, nv: u64, width: u64| {
            let ch = (2 * nk + nv) * width;
            Operator::GatedDelta(Box::new(GatedDelta {
                key_heads: nk,
                value_heads: nv,
                width,
                value_width: None,
                householder_steps: 1,
                gate_norm_order: GateNormOrder::NormBeforeGate,
                head_mapping: RecurrentHeadMapping::Grouped,
                convolution_width: 4,
                query_key_value: w(&format!("{p}ssm_in.weight"), vec![ch, hidden]),
                convolution: w(&format!("{p}ssm_conv1d.weight"), vec![ch, 4]),
                beta: w(&format!("{p}ssm_beta.weight"), vec![nv, hidden]),
                decay: RecurrentDecay::PerHead {
                    alpha: w(&format!("{p}ssm_alpha.weight"), vec![nv, hidden]),
                    time_bias: w(&format!("{p}ssm_dt.bias"), vec![nv]),
                    decay: w(&format!("{p}ssm_a"), vec![nv]),
                    decay_min: None,
                },
                output_gate: RecurrentGate {
                    projection: GateProjection::Full(w(
                        &format!("{p}ssm_gate.weight"),
                        vec![nv * width, hidden],
                    )),
                    function: GateFunction::Sigmoid,
                },
                norm: rms(&format!("{p}ssm_norm.weight"), width),
                key_norm_epsilon: 1e-6,
                output: w(&format!("{p}ssm_out.weight"), vec![hidden, nv * width]),
            }))
        };

        let simple_attn = |p: &str, hidden: u64, heads: u64, kv_heads: u64, width: u64, interleaved: bool| {
            let q_rows = heads * width * if interleaved { 2 } else { 1 };
            let kv_rows = kv_heads * width;
            Attention {
                heads,
                kv_heads,
                width,
                query: QueryProjection::Full(w(&format!("{p}attn_q.weight"), vec![q_rows, hidden])),
                query_keys: QueryKeys::Direct,
                gate: if interleaved {
                    AttentionGate::Interleaved {
                        function: GateFunction::Sigmoid,
                    }
                } else {
                    AttentionGate::None
                },
                query_norm: HeadNorm::Rms(rms(&format!("{p}attn_q_norm.weight"), width)),
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: w(&format!("{p}attn_k.weight"), vec![kv_rows, hidden]),
                        value: ValueSource::Projected(w(
                            &format!("{p}attn_v.weight"),
                            vec![kv_rows, hidden],
                        )),
                        key_norm: HeadNorm::Rms(rms(&format!("{p}attn_k_norm.weight"), width)),
                        value_norm: ValueNorm::None,
                        key_conv: None,
                        value_conv: None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::None,
                relative_bias: None,
                scale: 1.0 / (width as f64).sqrt(),
                log_scale: None,
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::None,
                output: OutputProjection::Full(w(
                    &format!("{p}attn_output.weight"),
                    vec![hidden, heads * width],
                )),
            }
        };

        let sub = |norm_name: &str, hidden: u64, op: Operator| Sublayer {
            input: InputNorm::Rms(rms(norm_name, hidden)),
            op,
            post_conv: None,
            output: OutputForm::Residual,
        };

        // 1. Qwen4-35B-A3B fixture (16 Q, 2 KV, hd=256, interleaved gate + GatedDelta + MoE 256x512)
        let qwen4_def = make_def(
            "qwen4exp",
            2048,
            248_320,
            vec![
                Block {
                    transition: None,
                    sublayers: vec![
                        sub("blk.0.attn_norm.weight", 2048, gated_delta_op("blk.0.", 2048, 16, 32, 128)),
                        sub("blk.0.ffn_norm.weight", 2048, routed_op("blk.0.", 2048, 256, 512, Some(512))),
                    ],
                },
                Block {
                    transition: None,
                    sublayers: vec![
                        sub(
                            "blk.1.attn_norm.weight",
                            2048,
                            Operator::Attention(Box::new(simple_attn("blk.1.", 2048, 16, 2, 256, true))),
                        ),
                        sub("blk.1.ffn_norm.weight", 2048, routed_op("blk.1.", 2048, 256, 512, Some(512))),
                    ],
                },
            ],
        );
        let mut qwen4_geom = ModelGeometry::dense(2048, 0, 2, 16, 40, 248_320, 0.75, 256);
        qwen4_geom.head_dim = Some(256);
        qwen4_geom.moe = Some(MoeGeometry::resident(256, 8, 2048, 512, 0.75));
        qwen4_geom.moe_shared_intermediate = 512;
        qwen4_geom.attention_layers = vec![AttentionLayerGeometry {
            q_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            query_row_stride: 512,
            query_keys_absorbed: false,
            grouped_output: None,
        }];
        qwen4_geom.recurrent = Some(RecurrentGeometry {
            layers: 30,
            key_heads: 16,
            value_heads: 32,
            width: 128,
            value_width: None,
            householder_steps: None,
            tiled: false,
            uniform: true,
            total_sharded_weight_bytes: 2 << 30,
            step_sharded_weight_bytes: None,
            total_sharded_state_bytes: 256 << 20,
            total_state_flops_per_row: 30 * 2 * 32 * 128 * 128,
        });

        // 2. Qwen3.5/3.8 fixture (16 Q, 2 KV, hd=128, k_align=256 -> q_unit=2)
        let qwen35_def = make_def(
            "qwen35",
            2048,
            151_936,
            vec![
                Block {
                    transition: None,
                    sublayers: vec![
                        sub("blk.0.attn_norm.weight", 2048, gated_delta_op("blk.0.", 2048, 16, 32, 128)),
                        sub("blk.0.ffn_norm.weight", 2048, routed_op("blk.0.", 2048, 64, 512, Some(512))),
                    ],
                },
                Block {
                    transition: None,
                    sublayers: vec![
                        sub(
                            "blk.1.attn_norm.weight",
                            2048,
                            Operator::Attention(Box::new(simple_attn("blk.1.", 2048, 16, 2, 128, false))),
                        ),
                        sub("blk.1.ffn_norm.weight", 2048, routed_op("blk.1.", 2048, 64, 512, Some(512))),
                    ],
                },
            ],
        );
        let mut qwen35_geom = ModelGeometry::dense(2048, 0, 2, 16, 40, 151_936, 0.75, 256);
        qwen35_geom.head_dim = Some(128);
        qwen35_geom.moe = Some(MoeGeometry::resident(64, 8, 2048, 512, 0.75));
        qwen35_geom.moe_shared_intermediate = 512;

        // 3. DeepSeek 4.1 MLA fixture (64 Q, 1 KV, hd=512, QueryKeys::Absorbed, GroupedLowRank 4x256)
        let ds_attn = Attention {
            heads: 64,
            kv_heads: 1,
            width: 512,
            query: QueryProjection::LowRank {
                down: w("blk.0.attn_q_a.weight", vec![1536, 4096]),
                norm: rms("blk.0.attn_q_a_norm.weight", 1536),
                up: w("blk.0.attn_q_b.weight", vec![64 * 192, 1536]),
            },
            query_keys: QueryKeys::Absorbed {
                weight: w("blk.0.attn_k_b.weight", vec![64 * 512, 192]),
                width: 192,
            },
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![HistorySource::visible(HistoryRows::Own(
                RowProducer::Projected(ProjectedRows {
                    key: w("blk.0.attn_kv_a.weight", vec![512, 4096]),
                    value: ValueSource::StoredKey,
                    key_norm: HeadNorm::Rms(rms("blk.0.attn_kv_a_norm.weight", 512)),
                    value_norm: ValueNorm::None,
                    key_conv: None,
                    value_conv: None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                }),
            ))],
            rotary: Rotary::None,
            relative_bias: None,
            scale: 1.0 / (512.0f64).sqrt(),
            log_scale: None,
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::GroupedLowRank {
                groups: 4,
                rank: 256,
                a: w("blk.0.attn_o_a.weight", vec![4 * 256, 16 * 512]),
                b: w("blk.0.attn_o_b.weight", vec![4096, 4 * 256]),
            },
        };
        let deepseek_def = make_def(
            "deepseek41",
            4096,
            129_280,
            vec![Block {
                transition: None,
                sublayers: vec![
                    sub("blk.0.attn_norm.weight", 4096, Operator::Attention(Box::new(ds_attn))),
                    sub("blk.0.ffn_norm.weight", 4096, routed_op("blk.0.", 4096, 64, 1024, Some(1024))),
                ],
            }],
        );
        let mut deepseek_geom = ModelGeometry::dense(4096, 0, 1, 64, 32, 129_280, 0.75, 256);
        deepseek_geom.head_dim = Some(512);
        deepseek_geom.moe = Some(MoeGeometry::resident(64, 6, 4096, 1024, 0.75));
        deepseek_geom.moe_shared_intermediate = 1024;
        deepseek_geom.attention_layers = vec![AttentionLayerGeometry {
            q_heads: 64,
            kv_heads: 1,
            head_dim: 512,
            query_row_stride: 192,
            query_keys_absorbed: true,
            grouped_output: Some((4, 256)),
        }];

        // 4. Gemma 4 fixture (heterogeneous kv_heads=[8, 2], widths=[256, 512], Shared history, Parallel FFN)
        let mut gemma4_shared = simple_attn("blk.2.", 2048, 16, 8, 256, false);
        gemma4_shared.history = vec![HistorySource::visible(HistoryRows::Shared {
            source: SublayerIndex {
                block: 0,
                sublayer: 0,
            },
            part: 0,
        })];
        let parallel_ffn = |p: &str| {
            Operator::Parallel(vec![
                Branch {
                    input: InputNorm::Rms(rms(&format!("{p}dense_norm.weight"), 2048)),
                    op: dense_op(p, 2048, 8192),
                    output: BranchOutput::Plain,
                },
                Branch {
                    input: InputNorm::Rms(rms(&format!("{p}routed_norm.weight"), 2048)),
                    op: routed_op(p, 2048, 32, 512, None),
                    output: BranchOutput::Plain,
                },
            ])
        };
        let gemma4_def = make_def(
            "gemma4",
            2048,
            262_144,
            vec![
                Block {
                    transition: None,
                    sublayers: vec![
                        sub(
                            "blk.0.attn_norm.weight",
                            2048,
                            Operator::Attention(Box::new(simple_attn("blk.0.", 2048, 16, 8, 256, false))),
                        ),
                        Sublayer {
                            input: InputNorm::None,
                            op: parallel_ffn("blk.0."),
                            post_conv: None,
                            output: OutputForm::Residual,
                        },
                    ],
                },
                Block {
                    transition: None,
                    sublayers: vec![
                        sub(
                            "blk.1.attn_norm.weight",
                            2048,
                            Operator::Attention(Box::new(simple_attn("blk.1.", 2048, 16, 2, 512, false))),
                        ),
                        Sublayer {
                            input: InputNorm::None,
                            op: parallel_ffn("blk.1."),
                            post_conv: None,
                            output: OutputForm::Residual,
                        },
                    ],
                },
                Block {
                    transition: None,
                    sublayers: vec![
                        sub("blk.2.attn_norm.weight", 2048, Operator::Attention(Box::new(gemma4_shared))),
                        Sublayer {
                            input: InputNorm::None,
                            op: parallel_ffn("blk.2."),
                            post_conv: None,
                            output: OutputForm::Residual,
                        },
                    ],
                },
            ],
        );
        let mut gemma4_geom = ModelGeometry::dense(2048, 8192, 8, 16, 48, 262_144, 0.75, 256);
        gemma4_geom.head_dim = Some(256);
        gemma4_geom.moe = Some(MoeGeometry::resident(32, 4, 2048, 512, 0.75));
        gemma4_geom.attention_layers = vec![
            AttentionLayerGeometry {
                q_heads: 16,
                kv_heads: 8,
                head_dim: 256,
                query_row_stride: 256,
                query_keys_absorbed: false,
                grouped_output: None,
            },
            AttentionLayerGeometry {
                q_heads: 16,
                kv_heads: 2,
                head_dim: 512,
                query_row_stride: 512,
                query_keys_absorbed: false,
                grouped_output: None,
            },
        ];

        // 5. Inkling 2 fixture (Separate gate, 2D L2Clip QueryNorm + KeyNorm, RelativeBias, Dynamic sinks, ShortConv)
        let inkling_attn = Attention {
            heads: 16,
            kv_heads: 2,
            width: 256,
            query: QueryProjection::Full(w("blk.0.attn_q.weight", vec![16 * 256, 2048])),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::Separate {
                weight: w("blk.0.attn_gate.weight", vec![16 * 256, 2048]),
                function: GateFunction::Sigmoid,
                granularity: GateGranularity::Element,
            },
            query_norm: HeadNorm::L2Clip {
                threshold: 1.0,
                epsilon: 1e-6,
                scale: Some(w("blk.0.attn_q_clip.weight", vec![16, 256])),
            },
            history: vec![HistorySource::visible(HistoryRows::Own(
                RowProducer::Projected(ProjectedRows {
                    key: w("blk.0.attn_k.weight", vec![2 * 256, 2048]),
                    value: ValueSource::Projected(w("blk.0.attn_v.weight", vec![2 * 256, 2048])),
                    key_norm: HeadNorm::L2Clip {
                        threshold: 1.0,
                        epsilon: 1e-6,
                        scale: Some(w("blk.0.attn_k_clip.weight", vec![2, 256])),
                    },
                    value_norm: ValueNorm::RmsUnweighted(UnweightedRms { epsilon: 1e-6 }),
                    key_conv: Some(CausalShortConv {
                        kernel_size: 4,
                        weight: w("blk.0.attn_k_conv.weight", vec![2 * 256, 4]),
                        dynamic: Some(DynamicConvTap {
                            proj: w("blk.0.attn_k_conv_dyn.weight", vec![2 * 4, 2048]),
                            heads: 2,
                        }),
                        residual_scale: 1.0,
                    }),
                    value_conv: Some(CausalShortConv {
                        kernel_size: 4,
                        weight: w("blk.0.attn_v_conv.weight", vec![2 * 256, 4]),
                        dynamic: Some(DynamicConvTap {
                            proj: w("blk.0.attn_v_conv_dyn.weight", vec![2 * 4, 2048]),
                            heads: 2,
                        }),
                        residual_scale: 1.0,
                    }),
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                }),
            ))],
            rotary: Rotary::None,
            relative_bias: Some(RelativeBias {
                d_rel: 32,
                extent: 64,
                query_proj: w("blk.0.rel_q.weight", vec![16 * 32, 2048]),
                rel_clip: HeadNorm::L2Clip {
                    threshold: 1.0,
                    epsilon: 1e-6,
                    scale: Some(w("blk.0.rel_clip.weight", vec![16, 32])),
                },
                bias_proj: w("blk.0.rel_bias.weight", vec![64, 32]),
            }),
            scale: 1.0 / (256.0f64).sqrt(),
            log_scale: None,
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::Dynamic(w("blk.0.attn_sinks.weight", vec![16, 2048])),
            output: OutputProjection::Full(w("blk.0.attn_output.weight", vec![2048, 16 * 256])),
        };
        let inkling2_def = make_def(
            "inkling2",
            2048,
            131_072,
            vec![Block {
                transition: None,
                sublayers: vec![
                    sub("blk.0.attn_norm.weight", 2048, Operator::Attention(Box::new(inkling_attn))),
                    sub("blk.0.ffn_norm.weight", 2048, routed_op("blk.0.", 2048, 64, 512, None)),
                ],
            }],
        );
        let mut inkling2_geom = ModelGeometry::dense(2048, 0, 2, 16, 48, 131_072, 0.75, 256);
        inkling2_geom.head_dim = Some(256);
        inkling2_geom.moe = Some(MoeGeometry::resident(64, 8, 2048, 512, 0.75));

        // 6. Ergo fixture (32 Q, 4 KV, hd=128, DenseFfn + RoutedFfn with shared)
        let ergo_def = make_def(
            "ergo",
            4096,
            131_072,
            vec![Block {
                transition: None,
                sublayers: vec![
                    sub(
                        "blk.0.attn_norm.weight",
                        4096,
                        Operator::Attention(Box::new(simple_attn("blk.0.", 4096, 32, 4, 128, false))),
                    ),
                    sub("blk.0.ffn_norm.weight", 4096, dense_op("blk.0.", 4096, 16384)),
                ],
            }],
        );
        let ergo_geom = ModelGeometry::dense(4096, 16384, 4, 32, 48, 131_072, 0.75, 256);

        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 15e-6, 14e9, 15e-6);
        let gpu = DeviceCapability::measured(936e9, 142e12, 24u64 << 30, 10e-6);

        let cases: Vec<(&str, &ModelDefinition, &ModelGeometry, Vec<usize>)> = vec![
            ("Qwen4-35B-A3B", &qwen4_def, &qwen4_geom, vec![2, 3, 4, 5, 6, 7, 8]),
            ("Qwen3.5/3.8", &qwen35_def, &qwen35_geom, vec![2, 3, 4, 5]),
            ("DeepSeek4.1", &deepseek_def, &deepseek_geom, vec![2, 3, 4, 5]),
            ("Gemma4", &gemma4_def, &gemma4_geom, vec![2, 3, 4, 5]),
            ("Inkling2", &inkling2_def, &inkling2_geom, vec![2, 3, 4, 5]),
            ("Ergo", &ergo_def, &ergo_geom, vec![2, 3, 4, 5]),
        ];

        for (name, def, geom, p_list) in cases {
            for p in p_list {
                // Build a P-rank placement directly through `solve_placement` on P GPUs
                // (force P active GPUs by choosing VRAM tight enough that P-1 cannot hold it,
                // or directly taking the P-device group_links).
                let total_est = geom.resident_weight_bytes() + (2u64 << 30);
                let vram_per_gpu = (total_est / (p as u64 - 1).max(1))
                    .saturating_sub(1 << 20)
                    .max((total_est.div_ceil(p as u64)) + (4u64 << 30));
                let dev = DeviceCapability::measured(936e9, 142e12, vram_per_gpu.max(gpu.vram_available_bytes), 10e-6);
                let mut group_links = BTreeMap::new();
                // Only provide the exact P-device link so solve_placement evaluates P ranks.
                group_links.insert((0..p).collect::<Vec<_>>(), link);
                let mut placement = solve_placement(&PlacementInput {
                    devices: vec![dev; p],
                    group_links,
                    model: geom.clone(),
                    target_kv_budget_bytes: 2u64 << 30,
                    workload: WorkloadPrior::default(),
                })
                .unwrap_or_else(|e| panic!("{name} P={p}: solve_placement failed: {e}"));
                // Force non-full-model-resident sharding so every rank exercises real weight slicing.
                placement.full_model_overlap_funded = false;
                if placement.active_devices.len() != p {
                    // Single-GPU fit won cost; re-run with VRAM bounded so P ranks are active.
                    let tight_vram = total_est.div_ceil(p as u64) + (4u64 << 30);
                    let tight_dev = DeviceCapability::measured(936e9, 142e12, tight_vram, 10e-6);
                    let mut gl = BTreeMap::new();
                    gl.insert((0..p).collect::<Vec<_>>(), link);
                    placement = solve_placement(&PlacementInput {
                        devices: vec![tight_dev; p],
                        group_links: gl,
                        model: geom.clone(),
                        target_kv_budget_bytes: 2u64 << 30,
                        workload: WorkloadPrior::default(),
                    })
                    .unwrap_or_else(|e| panic!("{name} P={p}: tight solve_placement failed: {e}"));
                    placement.full_model_overlap_funded = false;
                }
                let active_p = placement.active_devices.len();
                let shard_plan = MeshShardPlan::from_definition(def, &placement)
                    .unwrap_or_else(|e| panic!("{name} P={active_p}: MeshShardPlan failed: {e}"));

                for rank in 0..active_p {
                    let sharded_def = shard_model_definition(def, &shard_plan, rank)
                        .unwrap_or_else(|e| {
                            panic!("{name} P={active_p} rank={rank}: shard_model_definition failed: {e}")
                        });

                    // Verify every attention weight's Q6K slice passes `validate_slice`
                    // and matches the sharded ModelDefinition tensor shape!
                    for (b_idx, (orig_b, sh_b)) in def
                        .decoder
                        .blocks
                        .iter()
                        .zip(&sharded_def.decoder.blocks)
                        .enumerate()
                    {
                        for (s_idx, (orig_s, sh_s)) in orig_b
                            .sublayers
                            .iter()
                            .zip(&sh_b.sublayers)
                            .enumerate()
                        {
                            let (Operator::Attention(orig_a), Operator::Attention(sh_a)) =
                                (&orig_s.op, &sh_s.op)
                            else {
                                continue;
                            };
                            let scope = WeightScope::TargetSublayer(
                                magnitude_family_contracts::SublayerIndex {
                                    block: b_idx as u32,
                                    sublayer: s_idx as u32,
                                },
                            );
                            let check_weight = |kind: WeightKind, orig_w: &WeightDescriptor, sh_w: &WeightDescriptor, enc: Encoding| {
                                let role = WeightRole { scope, kind };
                                let slice = shard_plan
                                    .weight_slice_for_shape(role, rank, &orig_w.shape)
                                    .unwrap_or_else(|| panic!("{name} P={active_p} rank={rank}: missing slice for {kind:?}"));
                                let sliced_shape = validate_slice(kind, enc, None, &orig_w.shape, &slice)
                                    .unwrap_or_else(|e| {
                                        panic!("{name} P={active_p} rank={rank} {kind:?} shape={:?} slice={slice:?}: validate_slice failed: {e}", orig_w.shape)
                                    });
                                assert_eq!(
                                    sliced_shape, sh_w.shape,
                                    "{name} P={active_p} rank={rank} {kind:?}: sliced shape {sliced_shape:?} != sharded def {:?}",
                                    sh_w.shape
                                );
                            };
                            match (&orig_a.query, &sh_a.query) {
                                (QueryProjection::Full(ow), QueryProjection::Full(sw)) => {
                                    let kind = if matches!(orig_a.gate, AttentionGate::Interleaved { .. }) {
                                        WeightKind::QueryGate
                                    } else {
                                        WeightKind::Query
                                    };
                                    check_weight(kind, ow, sw, Encoding::Q6K);
                                }
                                (
                                    QueryProjection::LowRank { up: ow, .. },
                                    QueryProjection::LowRank { up: sw, .. },
                                ) => {
                                    check_weight(WeightKind::Query, ow, sw, Encoding::Q6K);
                                }
                                _ => panic!("query projection variant mismatch"),
                            }
                            if let (
                                QueryKeys::Absorbed { weight: ow, .. },
                                QueryKeys::Absorbed { weight: sw, .. },
                            ) = (&orig_a.query_keys, &sh_a.query_keys)
                            {
                                check_weight(WeightKind::QueryKeys, ow, sw, Encoding::BF16);
                            }
                            if let (
                                AttentionGate::Separate { weight: ow, .. },
                                AttentionGate::Separate { weight: sw, .. },
                            ) = (&orig_a.gate, &sh_a.gate)
                            {
                                check_weight(WeightKind::AttentionGate, ow, sw, Encoding::Q6K);
                            }
                            if let (
                                HistoryRows::Own(RowProducer::Projected(op)),
                                HistoryRows::Own(RowProducer::Projected(sp)),
                            ) = (&orig_a.history[0].rows, &sh_a.history[0].rows)
                            {
                                check_weight(WeightKind::Key, &op.key, &sp.key, Encoding::Q6K);
                                if let (ValueSource::Projected(ov), ValueSource::Projected(sv)) =
                                    (&op.value, &sp.value)
                                {
                                    check_weight(WeightKind::Value, ov, sv, Encoding::Q6K);
                                }
                                if let (
                                    HeadNorm::L2Clip { scale: Some(os), .. },
                                    HeadNorm::L2Clip { scale: Some(ss), .. },
                                ) = (&op.key_norm, &sp.key_norm)
                                {
                                    check_weight(WeightKind::KeyNorm, os, ss, Encoding::F32);
                                }
                            }
                            match (&orig_a.output, &sh_a.output) {
                                (OutputProjection::Full(ow), OutputProjection::Full(sw)) => {
                                    check_weight(WeightKind::AttentionOutput, ow, sw, Encoding::Q6K);
                                }
                                (
                                    OutputProjection::GroupedLowRank { a: oa, b: ob, .. },
                                    OutputProjection::GroupedLowRank { a: sa, b: sb, .. },
                                ) => {
                                    check_weight(WeightKind::AttentionOutputGrouped, oa, sa, Encoding::BF16);
                                    check_weight(WeightKind::AttentionOutput, ob, sb, Encoding::Q6K);
                                }
                                _ => panic!("output projection variant mismatch"),
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ergo_expert_owned_allowed_while_feature_split_blocked_and_corrector_pinned_rank0() {
        use magnitude_family_contracts::*;
        let hidden = 512u64;
        let vocab = 2048u64;
        let q_heads = 8u64;
        let kv_heads = 2u64;
        let width = 64u64;
        let experts = 8u64;
        let expert_inter = 512u64;
        let shared_inter = 512u64;
        let w = |name: &str, shape: Vec<u64>| WeightDescriptor {
            name: name.to_owned(),
            shape,
            transforms: Vec::new(),
        };
        let rms = |name: &str, dim: u64| RmsNorm {
            weight: w(name, vec![dim]),
            epsilon: 1e-6,
        };
        let attn = Attention {
            heads: q_heads,
            kv_heads,
            width,
            query: QueryProjection::Full(w("blk.0.attn_q.weight", vec![q_heads * width, hidden])),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![HistorySource::visible(HistoryRows::Own(
                RowProducer::Projected(ProjectedRows {
                    key: w("blk.0.attn_k.weight", vec![kv_heads * width, hidden]),
                    value: ValueSource::Projected(w(
                        "blk.0.attn_v.weight",
                        vec![kv_heads * width, hidden],
                    )),
                    key_conv: None,
                    value_conv: None,
                    key_norm: HeadNorm::None,
                    value_norm: ValueNorm::None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                }),
            ))],
            rotary: Rotary::None,
            relative_bias: None,
            log_scale: None,
            scale: 1.0,
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::Full(w(
                "blk.0.attn_output.weight",
                vec![hidden, q_heads * width],
            )),
        };
        let routed = RoutedFfn {
            experts,
            selected: 2,
            intermediate: expert_inter,
            routed_input: None,
            router: Router {
                input: RouterInput::Operator,
                weight: w("blk.0.ffn_gate_inp.weight", vec![experts, hidden]),
                selection: ExpertSelection::TopK {
                    bias: None,
                    bias_space: RouterBiasSpace::Score,
                },
                media_bias: None,
                score: ScoreFunction::Softmax,
                normalization: RouteNormalization::Sum,
                scale: 1.0,
            },
            input_basis: Some(RoutedInputBasis::Rht256 { seed: 1, layer: 0 }),
            latent: None,
            expert_up: FeedForwardUp::Plain {
                activation: ActivationFunction::ReluSquared,
                limit: None,
                up: w(
                    "blk.0.ffn_up_exps.weight",
                    vec![experts, expert_inter, hidden],
                ),
            },
            expert_down: w(
                "blk.0.ffn_down_exps.weight",
                vec![experts, hidden, expert_inter],
            ),
            expert_output_norm: Some(RmsNorm {
                weight: w("blk.0.ffn_out_norm_exps.weight", vec![experts, hidden]),
                epsilon: 1e-6,
            }),
            expert_scale: None,
            shared: Some(SharedExpert {
                intermediate: shared_inter,
                up: FeedForwardUp::Plain {
                    activation: ActivationFunction::ReluSquared,
                    limit: None,
                    up: w("blk.0.ffn_up_shexp.weight", vec![shared_inter, hidden]),
                },
                down: w("blk.0.ffn_down_shexp.weight", vec![hidden, shared_inter]),
                gate: SharedExpertGate::None,
                output_norm: Some(rms("blk.0.ffn_out_norm_shexp.weight", hidden)),
            }),
        };
        let def = ModelDefinition {
            family: FamilyId("ergo".to_owned()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                hidden,
                vocabulary: vocab,
                context_limit: 4096,
                activation_dtype: ActivationDType::BF16,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: w("token_embd.weight", vec![vocab, hidden]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks: vec![Block {
                    transition: None,
                    sublayers: vec![
                        Sublayer {
                            input: InputNorm::Rms(rms("blk.0.attn_norm.weight", hidden)),
                            op: Operator::Attention(Box::new(attn)),
                            post_conv: None,
                            output: OutputForm::Residual,
                        },
                        Sublayer {
                            input: InputNorm::Rms(rms("blk.0.ffn_norm.weight", hidden)),
                            op: Operator::RoutedFfn(Box::new(routed)),
                            post_conv: None,
                            output: OutputForm::Residual,
                        },
                    ],
                }],
                exit: ExitForm {
                    norm: ExitNorm::Rms(rms("output_norm.weight", hidden)),
                    output: w("output.weight", vec![vocab, hidden]),
                    softcap: None,
                    unpadded_vocabulary: Some(vocab),
                },
            },
            head: None,
            draft: None,
            vision: None,
        };
        def.validate().expect("ergo fixture valid");

        let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
        let gpu = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let geom = ModelGeometry::dense(hidden, 2048, kv_heads, q_heads, 40, vocab, 0.5, 256);
        let mut placement = solve_placement(&PlacementInput::two_device(
            [gpu.clone(), gpu],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("2-gpu placement");
        placement.full_model_overlap_funded = false;

        // 1. Resident ExpertOwned MUST shard Ergo (full intermediate, full Rht256,
        //    per-expert output norm sliced along axis 0, shared expert on shared_owner).
        placement.expert_placement = ExpertPlacement::ExpertOwned {
            expert_ranges: vec![IndexRange::new(0, 4), IndexRange::new(4, 8)],
            shared_owner: Some(1),
        };
        let eo_plan =
            MeshShardPlan::from_definition(&def, &placement).expect("ergo ExpertOwned plan");
        for r in 0..2 {
            let exp = eo_plan.ranks[r].expert.as_ref().expect("expert shard");
            assert!(exp.is_sharded(), "Ergo ExpertOwned must shard rank {r}");
            assert_eq!(
                exp.expert_output_norm_slice(),
                AxisSlice::Rows {
                    start: (r as u64) * 4,
                    len: 4
                }
            );
            assert_eq!(exp.owns_shared, r == 1);
        }
        // WeightScope::CorrectorLayer(_) must live strictly on rank 0.
        let corr_role = WeightRole {
            scope: WeightScope::CorrectorLayer(0),
            kind: WeightKind::Corrector(CorrectorWeight::OutputNorm),
        };
        assert_eq!(eo_plan.weight_slice_for(corr_role, 0), Some(AxisSlice::Full));
        assert_eq!(eo_plan.weight_slice_for(corr_role, 1), None);

        // 2. FeatureSplit must remain blocked for Ergo (non-linear output norm / Rht256).
        placement.expert_placement = ExpertPlacement::FeatureSplit {
            ranges: vec![IndexRange::new(0, 256), IndexRange::new(256, 512)],
            shared_ranges: vec![IndexRange::new(0, 256), IndexRange::new(256, 512)],
        };
        let fs_plan =
            MeshShardPlan::from_definition(&def, &placement).expect("ergo FeatureSplit fallback");
        for r in 0..2 {
            assert!(!fs_plan.ranks[r].expert.as_ref().unwrap().is_sharded());
        }
    }

    #[test]
    fn heterogeneous_dense_ffn_layers_shard_per_layer_without_truncation() {
        use crate::mesh::shard_model_definition;
        use magnitude_family_contracts::*;
        let hidden = 512u64;
        let vocab = 2048u64;
        let q_heads = 8u64;
        let kv_heads = 2u64;
        let width = 64u64;
        let w = |name: &str, shape: Vec<u64>| WeightDescriptor {
            name: name.to_owned(),
            shape,
            transforms: Vec::new(),
        };
        let rms = |name: &str, dim: u64| RmsNorm {
            weight: w(name, vec![dim]),
            epsilon: 1e-6,
        };
        let make_block = |idx: usize, inter: u64| {
            let p = format!("blk.{idx}.");
            Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(rms(&format!("{p}attn_norm.weight"), hidden)),
                        op: Operator::Attention(Box::new(Attention {
                            heads: q_heads,
                            kv_heads,
                            width,
                            query: QueryProjection::Full(w(
                                &format!("{p}attn_q.weight"),
                                vec![q_heads * width, hidden],
                            )),
                            query_keys: QueryKeys::Direct,
                            gate: AttentionGate::None,
                            query_norm: HeadNorm::None,
                            history: vec![HistorySource::visible(HistoryRows::Own(
                                RowProducer::Projected(ProjectedRows {
                                    key: w(
                                        &format!("{p}attn_k.weight"),
                                        vec![kv_heads * width, hidden],
                                    ),
                                    value: ValueSource::Projected(w(
                                        &format!("{p}attn_v.weight"),
                                        vec![kv_heads * width, hidden],
                                    )),
                                    key_conv: None,
                                    value_conv: None,
                                    key_norm: HeadNorm::None,
                                    value_norm: ValueNorm::None,
                                    domain: TokenDomain::Token,
                                    rounding: RowRounding::None,
                                }),
                            ))],
                            rotary: Rotary::None,
                            relative_bias: None,
                            log_scale: None,
                            scale: 1.0,
                            media_rows: MediaRowAttention::Causal,
                            sinks: AttentionSinks::None,
                            output: OutputProjection::Full(w(
                                &format!("{p}attn_output.weight"),
                                vec![hidden, q_heads * width],
                            )),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(rms(&format!("{p}ffn_norm.weight"), hidden)),
                        op: Operator::DenseFfn(Box::new(DenseFfn {
                            intermediate: inter,
                            up: FeedForwardUp::Gated {
                                activation: ActivationFunction::Silu,
                                limit: None,
                                gate: w(&format!("{p}ffn_gate.weight"), vec![inter, hidden]),
                                up: w(&format!("{p}ffn_up.weight"), vec![inter, hidden]),
                            },
                            down: w(&format!("{p}ffn_down.weight"), vec![hidden, inter]),
                        })),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            }
        };
        let def = ModelDefinition {
            family: FamilyId("gemma4-hetero-ffn".to_owned()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                hidden,
                vocabulary: vocab,
                context_limit: 4096,
                activation_dtype: ActivationDType::BF16,
                residual: ResidualForm::Single,
                entry: EntryForm {
                    embedding: w("token_embd.weight", vec![vocab, hidden]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks: vec![make_block(0, 1024), make_block(1, 2048)],
                exit: ExitForm {
                    norm: ExitNorm::Rms(rms("output_norm.weight", hidden)),
                    output: w("output.weight", vec![vocab, hidden]),
                    softcap: None,
                    unpadded_vocabulary: Some(vocab),
                },
            },
            head: None,
            draft: None,
            vision: None,
        };
        def.validate().expect("hetero dense ffn valid");

        let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
        let gpu = DeviceCapability::measured(1.79e12, 209e12, 30 << 30, 12e-6);
        let geom = ModelGeometry::dense(hidden, 1024, kv_heads, q_heads, 40, vocab, 0.5, 256);
        let mut placement = solve_placement(&PlacementInput::two_device(
            [gpu.clone(), gpu],
            link,
            geom,
            2 << 30,
            WorkloadPrior::default(),
        ))
        .expect("2-gpu placement");
        placement.full_model_overlap_funded = false;

        let plan = MeshShardPlan::from_definition(&def, &placement).expect("hetero ffn plan");
        let b0_scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 });
        let b1_scope = WeightScope::TargetSublayer(SublayerIndex { block: 1, sublayer: 1 });
        assert_eq!(
            plan.weight_slice_for(WeightRole { scope: b0_scope, kind: WeightKind::DenseGate }, 0),
            Some(AxisSlice::Rows { start: 0, len: 512 })
        );
        assert_eq!(
            plan.weight_slice_for(WeightRole { scope: b0_scope, kind: WeightKind::DenseGate }, 1),
            Some(AxisSlice::Rows { start: 512, len: 512 })
        );
        // Layer 1 is double-wide (2048): each rank must slice 1024 rows, covering [0..2048)!
        assert_eq!(
            plan.weight_slice_for(WeightRole { scope: b1_scope, kind: WeightKind::DenseGate }, 0),
            Some(AxisSlice::Rows { start: 0, len: 1024 })
        );
        assert_eq!(
            plan.weight_slice_for(WeightRole { scope: b1_scope, kind: WeightKind::DenseGate }, 1),
            Some(AxisSlice::Rows { start: 1024, len: 1024 })
        );
        assert_eq!(
            plan.weight_slice_for(WeightRole { scope: b1_scope, kind: WeightKind::DenseDown }, 1),
            Some(AxisSlice::Cols { start: 1024, len: 1024 })
        );
        for rank in 0..2 {
            let sharded = shard_model_definition(&def, &plan, rank).expect("shard def");
            let Operator::DenseFfn(b0) = &sharded.decoder.blocks[0].sublayers[1].op else {
                panic!("expected dense ffn block 0");
            };
            let Operator::DenseFfn(b1) = &sharded.decoder.blocks[1].sublayers[1].op else {
                panic!("expected dense ffn block 1");
            };
            assert_eq!(b0.intermediate, 512);
            assert_eq!(b1.intermediate, 1024);
            assert_eq!(b1.down.shape, vec![hidden, 1024]);
        }
    }
}
