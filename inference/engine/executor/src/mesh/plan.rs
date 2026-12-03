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
    FfnPlacement, IndexRange, PlacementPlan, RowClassDispatch, VOCAB_BITMASK_ALIGN,
};
use magnitude_family_contracts::{ModelDefinition, WeightKind, WeightRole, WeightScope};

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
    /// Contiguous expert intermediate slice `[start, end)` owned by this rank.
    pub intermediate: IndexRange,
    /// Full per-expert intermediate width `F`.
    pub total_intermediate: u64,
    /// Contiguous shared-expert intermediate slice `[start, end)` when present.
    pub shared_intermediate: Option<IndexRange>,
    /// Full shared-expert intermediate width `S` when present.
    pub total_shared_intermediate: Option<u64>,
    /// `true` iff this rank's routed FFN is TP-sharded along intermediate axes.
    pub sharded: bool,
}

impl ExpertShard {
    /// `true` iff the routed FFN is TP-sharded across ranks.
    pub fn is_sharded(&self) -> bool {
        self.sharded
    }

    /// Row slice for `WeightKind::ExpertGate` / `WeightKind::ExpertUp` (`[E, F, H]`).
    pub fn expert_up_slice(&self) -> AxisSlice {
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

    /// Column slice for `WeightKind::ExpertDown` (`[E, H, F]`).
    pub fn expert_down_slice(&self) -> AxisSlice {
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
        if !self.sharded {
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
        if !self.sharded {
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
        if self.kv_replicated
            || self.replicated_kv_on_rank_0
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

    /// Word range `[start_word, end_word)` into the host grammar bitmask
    /// `&[u32]` of length `ceil(V / 32)`.
    pub fn grammar_word_range(&self) -> (usize, usize) {
        debug_assert!(
            self.range.start.is_multiple_of(VOCAB_BITMASK_ALIGN),
            "vocab shard start {} must be a multiple of 32",
            self.range.start
        );
        let start_word = (self.range.start / VOCAB_BITMASK_ALIGN) as usize;
        let end_word = self.range.end.div_ceil(VOCAB_BITMASK_ALIGN) as usize;
        (start_word, end_word)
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
    pub attention: AttentionShard,
    pub vocab: VocabShard,
    /// Whether this rank owns the drafter (`MTP` / `DFlash`): strictly `rank == 0`.
    pub owns_drafter: bool,
    /// Whether this rank holds full-model replicated weights (e.g. rank 0 when
    /// `full_model_overlap_funded` or single-GPU decode is active).
    pub full_model_resident: bool,
}

/// Unified `P >= 1` sharding plan across all active ranks.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshShardPlan {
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

        // Verify strictly disjoint Q-head partition across active ranks.
        let mut q_cursor = 0u64;
        for (rank, qr) in placement
            .sublayers
            .attention
            .q_head_ranges
            .iter()
            .enumerate()
        {
            if qr.start != q_cursor || qr.end < qr.start {
                return Err(format!(
                    "rank {rank} q_head_range [{}, {}) breaks disjoint partition (expected start {q_cursor})",
                    qr.start, qr.end
                ));
            }
            q_cursor = qr.end;
        }
        if q_cursor != q_heads {
            return Err(format!(
                "q_head_ranges cover {q_cursor} heads, expected {q_heads}"
            ));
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

        let replicated_kv_on_rank_0 = p > 1
            && decode_active_ranks.len() == 1
            && decode_active_ranks[0] == 0
            && (placement.full_model_overlap_funded || placement.sublayers.attention.kv_replicated);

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
                attention: AttentionShard {
                    q_heads: placement.sublayers.attention.q_head_ranges[rank],
                    kv_heads: placement.sublayers.attention.kv_head_ranges[rank],
                    kv_replicated: placement.sublayers.attention.kv_replicated,
                    replicated_kv_on_rank_0: rank == 0 && replicated_kv_on_rank_0,
                    head_dim,
                },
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
        Self::from_definition_with_expert_k_align(
            definition,
            placement,
            UNIVERSAL_K_ALIGN,
            UNIVERSAL_K_ALIGN,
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
        let decoder = &definition.decoder;
        let (q_heads, kv_heads, head_dim) = decoder
            .blocks
            .iter()
            .flat_map(|block| block.sublayers.iter())
            .find_map(|sublayer| match &sublayer.op {
                magnitude_family_contracts::Operator::Attention(attn) => {
                    Some((attn.heads, attn.kv_heads, attn.width))
                }
                _ => None,
            })
            .unwrap_or((1, 1, decoder.hidden));
        let dense_intermediate = decoder
            .blocks
            .iter()
            .flat_map(|block| block.sublayers.iter())
            .find_map(|sublayer| match &sublayer.op {
                magnitude_family_contracts::Operator::DenseFfn(dense) => Some(dense.intermediate),
                _ => None,
            });
        let routed_dims = decoder
            .blocks
            .iter()
            .flat_map(|block| block.sublayers.iter())
            .find_map(|sublayer| match &sublayer.op {
                magnitude_family_contracts::Operator::RoutedFfn(routed) => Some((
                    routed.intermediate,
                    routed.shared.as_ref().map(|s| s.intermediate),
                )),
                _ => None,
            });
        let placement_ffn_end = placement
            .sublayers
            .ffn
            .residency
            .last()
            .map(|r| r.exclusive.end)
            .filter(|&e| e > 0);
        let ffn_intermediate = dense_intermediate
            .or(placement_ffn_end)
            .or_else(|| routed_dims.map(|(f, _)| f))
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

        if let Some((total_inter, total_shared)) = routed_dims {
            let p = plan.ranks.len();
            let rank_weights: Vec<u64> = plan
                .ranks
                .iter()
                .map(|r| r.ffn.exclusive.len().max(1))
                .collect();
            let allow_sharding = !plan.is_single() && !plan.full_model_overlap_funded;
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
                    sharded,
                });
            }
        }
        Ok(plan)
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
        if self.is_single() || r.full_model_resident {
            return Some(AxisSlice::Full);
        }
        if matches!(
            role.scope,
            WeightScope::HeadBlock(_)
                | WeightScope::HeadSublayer(_)
                | WeightScope::HeadBranch { .. }
                | WeightScope::Draft
                | WeightScope::DraftSublayer(_)
        ) {
            return if r.owns_drafter {
                Some(AxisSlice::Full)
            } else {
                None
            };
        }

        let q_full = self.total_q_heads;
        let q_range = r.attention.q_heads;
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

        let kv_full = self.total_kv_heads;
        let kv_range = r.attention.kv_heads;
        let kv_is_full = r.attention.kv_replicated
            || r.attention.replicated_kv_on_rank_0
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
        if self.is_single() || r.full_model_resident {
            return Some(AxisSlice::Full);
        }
        // Drafter weights live strictly on rank 0.
        if matches!(
            role.scope,
            WeightScope::HeadBlock(_)
                | WeightScope::HeadSublayer(_)
                | WeightScope::HeadBranch { .. }
                | WeightScope::Draft
                | WeightScope::DraftSublayer(_)
        ) {
            return if r.owns_drafter {
                Some(AxisSlice::Full)
            } else {
                None
            };
        }
        let slice = match role.kind {
            WeightKind::DenseGate | WeightKind::DenseUp => {
                if r.ffn.resident.start == 0
                    && r.ffn.resident.end == self.total_ffn_intermediate
                {
                    AxisSlice::Full
                } else {
                    AxisSlice::Rows {
                        start: r.ffn.resident.start,
                        len: r.ffn.resident.len(),
                    }
                }
            }
            WeightKind::DenseDown => {
                if r.ffn.resident.start == 0
                    && r.ffn.resident.end == self.total_ffn_intermediate
                {
                    AxisSlice::Full
                } else {
                    AxisSlice::Cols {
                        start: r.ffn.resident.start,
                        len: r.ffn.resident.len(),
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
            if !self.ranks[dec_rank].attention.replicated_kv_on_rank_0
                && !self.ranks[dec_rank].attention.kv_replicated
            {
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
