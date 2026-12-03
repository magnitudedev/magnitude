//! Unified multi-device placement, slack-funded overlap, break-even analysis,
//! and spare-VRAM marginal-value ranking (`PlacementPlan`, `SpareVramOrder`).
//!
//! Pure data in, pure data out: every decision derives from measured device
//! capabilities (`DeviceCapability`), measured interconnect curves
//! (`LinkCurve`), model geometry (`ModelGeometry`), target KV budget, and
//! workload prior (`WorkloadPrior`). `P = 1` is the zero-overhead degenerate
//! case with zero AllReduces, zero exposed multi-GPU submit overhead, and 0%
//! overlap.

use crate::terms::InterconnectKind;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Canonical row classes for per-step optimal FFN dispatch cuts `f*(M)`.
pub const DISPATCH_ROW_CLASSES: [u64; 9] = [1, 2, 4, 8, 32, 64, 256, 512, 2048];

/// Grammar bitmask alignment required for contiguous vocab/LM-head slicing.
pub const VOCAB_BITMASK_ALIGN: u64 = 32;

/// Default payload crossover (`128 KiB`) separating the low-latency decode
/// collective regime (`<= 128 KiB`, e.g. mapped staging for `M <= 8`) from the
/// high-bandwidth prefill regime (`> 128 KiB`, e.g. async DMA for `M > 8`).
pub const LINK_REGIME_CROSSOVER_BYTES: u64 = 128 * 1024;

/// Provenance of a [`DeviceCapability`]'s bandwidth, compute, and launch rates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RateSource {
    /// Derived from stored hardware measurement records (`ExecutorCosts`).
    #[default]
    Measured,
    /// Proportional hardware estimate used before measurement records exist.
    Estimated,
}

/// Hardware capabilities of one candidate device, explicitly distinguishing
/// measured rates ([`RateSource::Measured`]) from hardware-proportional
/// estimates ([`RateSource::Estimated`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceCapability {
    /// Sustained HBM / memory bandwidth in bytes/sec (`B_g`).
    pub bandwidth_bytes_per_sec: f64,
    /// Sustained dense matmul compute throughput in FLOP/s (`F_g`).
    pub compute_flops_per_sec: f64,
    /// Available VRAM budget in bytes for model weights, KV cache, and overlap.
    pub vram_available_bytes: u64,
    /// Per-step / per-launch fixed overhead in seconds.
    pub launch_overhead_seconds: f64,
    /// Whether these rates came from stored measurements or hardware estimates.
    #[serde(default)]
    pub rate_source: RateSource,
}

impl DeviceCapability {
    /// Construct a device capability backed by measured [`ExecutorCosts`].
    pub const fn measured(
        bandwidth_bytes_per_sec: f64,
        compute_flops_per_sec: f64,
        vram_available_bytes: u64,
        launch_overhead_seconds: f64,
    ) -> Self {
        Self {
            bandwidth_bytes_per_sec,
            compute_flops_per_sec,
            vram_available_bytes,
            launch_overhead_seconds,
            rate_source: RateSource::Measured,
        }
    }

    /// Construct a device capability backed by proportional hardware estimates.
    pub const fn estimated(
        bandwidth_bytes_per_sec: f64,
        compute_flops_per_sec: f64,
        vram_available_bytes: u64,
        launch_overhead_seconds: f64,
    ) -> Self {
        Self {
            bandwidth_bytes_per_sec,
            compute_flops_per_sec,
            vram_available_bytes,
            launch_overhead_seconds,
            rate_source: RateSource::Estimated,
        }
    }

    /// Whether this capability's rates are backed by stored measurements.
    pub const fn is_measured(&self) -> bool {
        matches!(self.rate_source, RateSource::Measured)
    }
}

/// One linear collective cost line `(t_0, B_link)` for a single executed
/// transport regime (either low-latency decode or high-bandwidth prefill).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkRegime {
    /// Fixed per-collective latency `t_0` in seconds.
    pub latency_seconds: f64,
    /// Sustained collective algorithmic bandwidth `B_link` in bytes/sec.
    pub bandwidth_bytes_per_sec: f64,
}

impl LinkRegime {
    /// Construct a regime line from fixed latency `t_0` and bandwidth `B_link`.
    pub const fn new(latency_seconds: f64, bandwidth_bytes_per_sec: f64) -> Self {
        Self {
            latency_seconds,
            bandwidth_bytes_per_sec,
        }
    }

    /// Collective duration in seconds for `payload_bytes` on this regime line.
    pub fn seconds(&self, payload_bytes: u64) -> f64 {
        if payload_bytes == 0 {
            return 0.0;
        }
        let transfer = if self.bandwidth_bytes_per_sec > 0.0 {
            payload_bytes as f64 / self.bandwidth_bytes_per_sec
        } else {
            f64::INFINITY
        };
        self.latency_seconds + transfer
    }
}

/// Measured collective link curve with separate executed-regime lines on each
/// side of the transport crossover (`<= crossover_bytes` low-latency decode vs.
/// `> crossover_bytes` high-bandwidth prefill), plus exposed multi-GPU host
/// submission overhead.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkCurve {
    /// Physical interconnect kind governing contention domains.
    pub interconnect: InterconnectKind,
    /// Payload threshold in bytes separating `decode_regime` (`<= crossover_bytes`)
    /// from `prefill_regime` (`> crossover_bytes`). Defaults to
    /// [`LINK_REGIME_CROSSOVER_BYTES`] (`128 KiB`).
    pub crossover_bytes: u64,
    /// Executed-regime line for low-latency decode payloads (`<= crossover_bytes`).
    pub decode_regime: LinkRegime,
    /// Executed-regime line for high-bandwidth prefill payloads (`> crossover_bytes`).
    pub prefill_regime: LinkRegime,
    /// Exposed multi-GPU host submission / synchronization overhead per step in seconds.
    pub exposed_submit_overhead_seconds: f64,
}

impl LinkCurve {
    /// Construct a single-regime link curve where both sides of the crossover
    /// share the same `(t_0, B_link)` line.
    pub const fn single_regime(
        interconnect: InterconnectKind,
        latency_seconds: f64,
        bandwidth_bytes_per_sec: f64,
        exposed_submit_overhead_seconds: f64,
    ) -> Self {
        let regime = LinkRegime::new(latency_seconds, bandwidth_bytes_per_sec);
        Self {
            interconnect,
            crossover_bytes: LINK_REGIME_CROSSOVER_BYTES,
            decode_regime: regime,
            prefill_regime: regime,
            exposed_submit_overhead_seconds,
        }
    }

    /// Construct a two-regime link curve with distinct decode (`<= crossover_bytes`)
    /// and prefill (`> crossover_bytes`) lines.
    pub const fn two_regime(
        interconnect: InterconnectKind,
        crossover_bytes: u64,
        decode_regime: LinkRegime,
        prefill_regime: LinkRegime,
        exposed_submit_overhead_seconds: f64,
    ) -> Self {
        Self {
            interconnect,
            crossover_bytes,
            decode_regime,
            prefill_regime,
            exposed_submit_overhead_seconds,
        }
    }

    /// Collective duration in seconds for a single AllReduce of `payload_bytes`,
    /// priced on the executed regime line for its side of `crossover_bytes`.
    pub fn seconds(&self, payload_bytes: u64) -> f64 {
        if payload_bytes == 0 {
            return 0.0;
        }
        if payload_bytes <= self.crossover_bytes {
            self.decode_regime.seconds(payload_bytes)
        } else {
            self.prefill_regime.seconds(payload_bytes)
        }
    }

    /// AllReduce duration in seconds for `rows` tokens of width `hidden` with
    /// `activation_bytes_per_elem` bytes per activation element, charging the
    /// collective strictly once on its executed regime line.
    pub fn allreduce_rows_seconds(
        &self,
        rows: u64,
        hidden: u64,
        activation_bytes_per_elem: u64,
    ) -> f64 {
        let payload = rows
            .saturating_mul(hidden)
            .saturating_mul(activation_bytes_per_elem);
        self.seconds(payload)
    }
}

/// Optional MoE expert geometry for unified spare-VRAM marginal-value ranking.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoeGeometry {
    /// Total routed experts per MoE layer.
    pub routed_experts: u64,
    /// Experts selected per token per layer (`top_k`).
    pub selected_experts: u64,
    /// Stored bytes per single routed expert (one layer).
    pub expert_bytes: u64,
    /// Number of unique Tier-0 expert slots eligible for additional VRAM funding.
    pub candidate_unique_slots: u64,
    /// Marginal decode seconds saved per additional unique Tier-0 expert slot.
    pub unique_slot_seconds_saved: f64,
    /// Number of hot experts per layer eligible for cross-GPU shadow overlap.
    pub hot_overlap_experts: u64,
    /// Marginal step seconds saved per hot expert shadow-overlapped across GPUs.
    pub hot_overlap_seconds_saved: f64,
}

/// Model sublayer geometry for multi-device placement and roofline pricing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelGeometry {
    pub hidden: u64,
    pub ffn_intermediate: u64,
    pub kv_heads: u64,
    pub q_heads: u64,
    pub layers: u64,
    pub vocab: u64,
    /// Effective stored weight bytes per parameter (e.g. `0.5625` for Q4_K,
    /// `1.0` for FP8, `2.0` for BF16).
    pub weight_bytes_per_elem: f64,
    /// Universal K-axis slicing alignment in elements (e.g. `256`).
    pub k_align: u64,
    /// Activation bytes per element in AllReduce (typically `2` for BF16/FP16).
    pub activation_bytes_per_elem: u64,
    /// Number of AllReduces per transformer layer (typically `2`: post-attn + post-FFN).
    pub allreduces_per_layer: u64,
    /// Explicit head dimension; when `None`, derived as `hidden / q_heads`.
    pub head_dim: Option<u64>,
    /// Whether `lm_head` shares weights with the token embedding table.
    pub tied_embeddings: bool,
    /// Optional MoE geometry for unified spare-VRAM ranking.
    pub moe: Option<MoeGeometry>,
}

impl ModelGeometry {
    /// Convenience constructor for a standard dense SwiGLU transformer with
    /// BF16 activations (`2` bytes/elem) and `2` AllReduces per layer.
    #[allow(clippy::too_many_arguments)]
    pub fn dense(
        hidden: u64,
        ffn_intermediate: u64,
        kv_heads: u64,
        q_heads: u64,
        layers: u64,
        vocab: u64,
        weight_bytes_per_elem: f64,
        k_align: u64,
    ) -> Self {
        Self {
            hidden,
            ffn_intermediate,
            kv_heads,
            q_heads,
            layers,
            vocab,
            weight_bytes_per_elem,
            k_align,
            activation_bytes_per_elem: 2,
            allreduces_per_layer: 2,
            head_dim: None,
            tied_embeddings: false,
            moe: None,
        }
    }

    /// Effective per-head dimension (`head_dim` if set, else `hidden / q_heads`).
    pub fn effective_head_dim(&self) -> u64 {
        self.head_dim
            .unwrap_or_else(|| self.hidden.checked_div(self.q_heads.max(1)).unwrap_or(0))
    }

    /// Stored bytes per single FFN intermediate column across one layer
    /// (SwiGLU: gate + up + down = `3 * hidden` weights).
    pub fn ffn_column_bytes_per_layer(&self) -> f64 {
        3.0 * self.hidden as f64 * self.weight_bytes_per_elem
    }

    /// FLOPs per token row per single FFN intermediate column across one layer
    /// (`2 * 3 * hidden = 6 * hidden`).
    pub fn ffn_column_flops_per_layer(&self) -> f64 {
        6.0 * self.hidden as f64
    }

    /// Total stored FFN weight bytes across all layers.
    pub fn total_ffn_bytes(&self) -> u64 {
        (self.layers as f64 * self.ffn_intermediate as f64 * self.ffn_column_bytes_per_layer())
            .ceil() as u64
    }

    /// Total stored attention weight bytes across all layers (Q, K, V, O).
    pub fn total_attention_bytes(&self) -> u64 {
        let hd = self.effective_head_dim() as f64;
        let h = self.hidden as f64;
        let per_layer_elems =
            2.0 * h * (self.q_heads as f64 * hd) + 2.0 * h * (self.kv_heads as f64 * hd);
        (self.layers as f64 * per_layer_elems * self.weight_bytes_per_elem).ceil() as u64
    }

    /// Stored LM head weight bytes (`vocab * hidden`).
    pub fn lm_head_bytes(&self) -> u64 {
        (self.vocab as f64 * self.hidden as f64 * self.weight_bytes_per_elem).ceil() as u64
    }

    /// Stored token embedding table bytes (`0` when `tied_embeddings`).
    pub fn embed_bytes(&self) -> u64 {
        if self.tied_embeddings {
            0
        } else {
            self.lm_head_bytes()
        }
    }

    /// Total resident model weight bytes across all layers, LM head, and embeddings.
    pub fn total_weight_bytes(&self) -> u64 {
        self.total_attention_bytes()
            .saturating_add(self.total_ffn_bytes())
            .saturating_add(self.lm_head_bytes())
            .saturating_add(self.embed_bytes())
    }

    /// Total matmul FLOPs per token row across all layers and LM head
    /// (`2 * active_weight_elements`).
    pub fn total_row_flops(&self) -> f64 {
        let hd = self.effective_head_dim() as f64;
        let h = self.hidden as f64;
        let attn_elems =
            2.0 * h * (self.q_heads as f64 * hd) + 2.0 * h * (self.kv_heads as f64 * hd);
        let ffn_elems = 3.0 * h * self.ffn_intermediate as f64;
        let lm_elems = self.vocab as f64 * h;
        2.0 * (self.layers as f64 * (attn_elems + ffn_elems) + lm_elems)
    }

    /// Total AllReduce collectives per forward step (`layers * allreduces_per_layer`).
    pub fn total_allreduces(&self) -> u64 {
        self.layers.saturating_mul(self.allreduces_per_layer)
    }
}

/// Workload prior weighting decode vs. prefill in placement and overlap decisions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadPrior {
    /// Relative importance of decode (`M = 1`) step time.
    pub decode_weight: f64,
    /// Relative importance of prefill (`M = prefill_rows`) step time.
    pub prefill_weight: f64,
    /// Representative prefill chunk size in rows (e.g. `512` or `2048`).
    pub prefill_rows: u64,
}

impl Default for WorkloadPrior {
    fn default() -> Self {
        Self {
            decode_weight: 0.5,
            prefill_weight: 0.5,
            prefill_rows: 2048,
        }
    }
}

/// Complete pure-data input to the unified placement & overlap solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementInput {
    pub devices: Vec<DeviceCapability>,
    /// Measured collective link curves keyed by the exact ordered candidate
    /// device group (e.g. `vec![1, 0]` for rank 0 = device 1, rank 1 = device 0).
    ///
    /// Singletons require no link curve. Multi-device candidates are ONLY
    /// evaluated when their exact ordered group is present in `group_links`.
    pub group_links: BTreeMap<Vec<usize>, LinkCurve>,
    pub model: ModelGeometry,
    pub target_kv_budget_bytes: u64,
    pub workload: WorkloadPrior,
}

impl PlacementInput {
    /// Construct a single-device placement input (no multi-device link curves).
    pub fn single_device(
        device: DeviceCapability,
        model: ModelGeometry,
        target_kv_budget_bytes: u64,
        workload: WorkloadPrior,
    ) -> Self {
        Self {
            devices: vec![device],
            group_links: BTreeMap::new(),
            model,
            target_kv_budget_bytes,
            workload,
        }
    }

    /// Construct a two-device placement input, keying `link` by the speed-ordered
    /// 2-device group `[fast_idx, slow_idx]`.
    pub fn two_device(
        devices: [DeviceCapability; 2],
        link: LinkCurve,
        model: ModelGeometry,
        target_kv_budget_bytes: u64,
        workload: WorkloadPrior,
    ) -> Self {
        let devices = devices.to_vec();
        let ordered = sort_device_indices(&devices);
        let mut group_links = BTreeMap::new();
        group_links.insert(ordered, link);
        Self {
            devices,
            group_links,
            model,
            target_kv_budget_bytes,
            workload,
        }
    }
}

/// Errors returned by [`solve_placement`] when no candidate device group can
/// satisfy the model's mandatory per-rank weight + KV VRAM requirements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlacementError {
    /// No singleton or measured multi-device group fits the model's aligned
    /// per-rank weights and target KV budget within per-device VRAM.
    Infeasible {
        /// Total resident model weight bytes.
        model_weight_bytes: u64,
        /// Requested target KV cache budget in bytes.
        target_kv_budget_bytes: u64,
        /// Number of candidate groups evaluated (all singletons + measured groups).
        candidates_evaluated: usize,
    },
}

impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Infeasible {
                model_weight_bytes,
                target_kv_budget_bytes,
                candidates_evaluated,
            } => write!(
                f,
                "no feasible placement found across {candidates_evaluated} candidate(s) \
                 for {model_weight_bytes} weight bytes + {target_kv_budget_bytes} KV bytes"
            ),
        }
    }
}

impl std::error::Error for PlacementError {}

/// Half-open index range `[start, end)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndexRange {
    pub start: u64,
    pub end: u64,
}

impl IndexRange {
    pub const fn new(start: u64, end: u64) -> Self {
        Self { start, end }
    }

    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Whether `inner` is completely contained inside `self`.
    pub const fn contains_range(self, inner: Self) -> bool {
        inner.start >= self.start && inner.end <= self.end
    }
}

/// One active device's FFN column residency: its exclusive columns plus any
/// slack-funded overlap band shared with adjacent ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceFfnResidency {
    /// Original index into `PlacementInput::devices`.
    pub device_index: usize,
    /// Columns owned exclusively by this device (never replicated elsewhere).
    pub exclusive: IndexRange,
    /// Full resident column range held on this device (`exclusive ⊆ resident`).
    pub resident: IndexRange,
    /// Extra VRAM bytes held on this device for FFN overlap columns across all layers.
    pub overlap_bytes: u64,
}

/// Optimal per-step FFN dispatch partition for one row class `M`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowClassDispatch {
    /// Row class `M` (e.g. `1, 2, 4, 8, 32, 64, 256, 512, 2048`).
    pub rows: u64,
    /// Internal split cuts (`len == P - 1`), aligned to `k_align`.
    pub cuts: Vec<u64>,
    /// Dispatched column range per active rank (`len == P`), partitioning
    /// `[0, ffn_intermediate]` with every `ranges[r] ⊆ residency[r].resident`.
    pub ranges: Vec<IndexRange>,
}

/// Dense FFN placement: per-device exclusive + overlap residency and per-`M`
/// optimal dispatch cuts `f*(M)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FfnPlacement {
    pub residency: Vec<DeviceFfnResidency>,
    /// Total overlapped FFN columns across internal boundaries (`0` when 0% overlap).
    pub overlap_columns: u64,
    /// Fraction of `ffn_intermediate` overlapped (`0.0` when 0% overlap).
    pub overlap_fraction: f64,
    /// Total extra VRAM bytes spent on FFN overlap across all layers and devices.
    pub overlap_vram_bytes: u64,
    /// Optimal dispatch cuts for each row class in [`DISPATCH_ROW_CLASSES`].
    pub dispatch_by_row_class: Vec<RowClassDispatch>,
}

impl FfnPlacement {
    /// Select the dispatch cut for a launch of `rows` tokens: exact match if in
    /// [`DISPATCH_ROW_CLASSES`], else the nearest row class `>= rows`, else the
    /// widest class.
    pub fn dispatch_for_rows(&self, rows: u64) -> &RowClassDispatch {
        self.dispatch_by_row_class
            .iter()
            .find(|d| d.rows >= rows)
            .or_else(|| self.dispatch_by_row_class.last())
            .expect("invariant violated: FfnPlacement has at least one row class")
    }
}

/// Attention / recurrent sublayer placement: whole KV-head splits (with
/// VRAM-headroom shifting) or KV replication when `kv_heads < P`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionPlacement {
    /// `true` when `kv_heads < P` and the tiny KV latent is replicated on every rank.
    pub kv_replicated: bool,
    /// Active KV head shard owned by each rank during sharded prefill/attention.
    ///
    /// When `!kv_replicated`, these ranges are strictly disjoint and partition
    /// `[0, model.kv_heads)` across active ranks.
    pub kv_head_ranges: Vec<IndexRange>,
    /// Active query/output head shard owned by each rank during sharded
    /// prefill/attention.
    ///
    /// When `model.q_heads >= P`, these ranges are strictly disjoint and
    /// partition `[0, model.q_heads)` across active ranks so every logical
    /// Q/output contribution has exactly one owner.
    pub q_head_ranges: Vec<IndexRange>,
    /// KV cache bytes allocated on each active rank (including any rank-0
    /// decode KV replica budget funded under `FullModelOverlap`).
    pub kv_bytes_per_device: Vec<u64>,
    /// Whether KV heads were shifted away from the pure bandwidth split to
    /// satisfy a VRAM-bound device's headroom constraint.
    pub shifted_for_vram: bool,
    /// Full KV head range materialized as a decode replica on rank 0 when
    /// sharded prefill runs across `P > 1` ranks but decode drops to rank 0.
    ///
    /// When `Some(range)`:
    /// - `kv_head_ranges` and `q_head_ranges` remain strictly disjoint across
    ///   all active prefill ranks (never double-owning Q/output contributions).
    /// - Rank 0 holds funded VRAM (`kv_bytes_per_device[0] == target_kv_budget_bytes`)
    ///   for the full `[0, model.kv_heads)` KV range.
    /// - Every peer rank's KV heads MUST have a completed writer/copy to rank 0
    ///   before rank-0-only decode runs.
    pub decode_kv_replica_range: Option<IndexRange>,
}

/// Vocab / LM-head placement along the `V`-axis, aligned to both `32` (for
/// contiguous grammar bitmask slicing) and `k_align`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VocabPlacement {
    /// Effective alignment (`lcm(32, k_align.max(1))`).
    pub alignment: u64,
    /// Contiguous `[start, end)` vocab range per active rank.
    pub ranges: Vec<IndexRange>,
}

/// Per-sublayer placement across the active devices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SublayerPlacement {
    pub ffn: FfnPlacement,
    pub attention: AttentionPlacement,
    pub vocab: VocabPlacement,
}

/// Category of optional consumer competing for spare VRAM above mandatory
/// unique weights and minimum KV budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpareVramKind {
    /// Unique Tier-0 expert slot in VRAM (avoids PCIe/SSD miss on decode).
    UniqueExpertSlot,
    /// FFN decode↔prefill overlap band on asymmetric GPUs.
    FfnOverlapBand,
    /// Hot-expert shadow overlap across GPUs (cuts verify/decode MoE imbalance).
    HotExpertOverlap,
    /// 100% small-model replication across GPUs (0-AllReduce DP prefill/serving).
    FullModelOverlap,
}

/// One candidate spare-VRAM allocation scored by marginal value `ΔT / ΔVRAM`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpareVramEntry {
    pub kind: SpareVramKind,
    /// Concrete per-rank VRAM debits `(rank, bytes)` claimed by this entry.
    ///
    /// For funded entries, every `(rank, bytes)` has `bytes > 0`, ranks are
    /// unique, and `vram_bytes == per_rank_bytes.iter().map(|&(_, b)| b).sum()`.
    /// For unfunded entries, `per_rank_bytes` is empty and `vram_bytes` is the
    /// nominal candidate size used for marginal-value ranking.
    pub per_rank_bytes: Vec<(usize, u64)>,
    /// Total VRAM bytes consumed by this entry (or candidate size if unfunded).
    pub vram_bytes: u64,
    /// Expected weighted step seconds saved (`ΔT`).
    pub seconds_saved: f64,
    /// Marginal value `ΔT / ΔVRAM` in seconds per byte.
    pub value_per_byte: f64,
    /// Whether this entry is currently funded within available spare VRAM.
    pub funded: bool,
}

impl SpareVramEntry {
    /// Construct a funded spare-VRAM entry backed by concrete per-rank debits.
    ///
    /// Panics if `per_rank_bytes` is empty, contains zero-byte or duplicate-rank
    /// debits, or overflows `u64`.
    pub fn funded(
        kind: SpareVramKind,
        per_rank_bytes: Vec<(usize, u64)>,
        seconds_saved: f64,
    ) -> Self {
        assert!(
            !per_rank_bytes.is_empty(),
            "invariant violated: funded SpareVramEntry requires concrete per-rank debits"
        );
        let mut total = 0u64;
        for (i, &(rank, bytes)) in per_rank_bytes.iter().enumerate() {
            assert!(
                bytes > 0,
                "invariant violated: funded SpareVramEntry debit on rank {rank} must be > 0"
            );
            assert!(
                !per_rank_bytes[..i].iter().any(|&(r, _)| r == rank),
                "invariant violated: duplicate rank {rank} in SpareVramEntry::per_rank_bytes"
            );
            total = total
                .checked_add(bytes)
                .expect("invariant violated: SpareVramEntry per_rank_bytes overflowed u64");
        }
        Self {
            kind,
            per_rank_bytes,
            vram_bytes: total,
            seconds_saved,
            value_per_byte: seconds_saved / total as f64,
            funded: true,
        }
    }

    /// Construct an unfunded candidate entry (no per-rank VRAM debited).
    pub fn unfunded(kind: SpareVramKind, vram_bytes: u64, seconds_saved: f64) -> Self {
        assert!(
            vram_bytes > 0,
            "invariant violated: SpareVramEntry candidate vram_bytes must be > 0"
        );
        Self {
            kind,
            per_rank_bytes: Vec::new(),
            vram_bytes,
            seconds_saved,
            value_per_byte: seconds_saved / vram_bytes as f64,
            funded: false,
        }
    }

    /// Exact sum of concrete per-rank debits recorded on this entry.
    pub fn total_bytes(&self) -> u64 {
        self.per_rank_bytes
            .iter()
            .fold(0u64, |acc, &(_, b)| acc.checked_add(b).expect("u64 overflow"))
    }

    /// Concrete bytes debited from `rank` by this entry (`0` if untouched).
    pub fn bytes_on_rank(&self, rank: usize) -> u64 {
        self.per_rank_bytes
            .iter()
            .filter_map(|&(r, b)| (r == rank).then_some(b))
            .sum()
    }
}

/// Unified spare-VRAM marginal-value ranking (`ΔT / ΔVRAM`).
///
/// Entries are ordered **descending by `value_per_byte`**: highest marginal
/// value first, so elastic reclamation evicts from the tail (lowest-value
/// overlap first, smoothly down to `0%`, before touching unique weights or KV).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpareVramOrder {
    entries: Vec<SpareVramEntry>,
}

impl SpareVramOrder {
    /// Construct a `SpareVramOrder`, sorting entries descending by `value_per_byte`.
    ///
    /// Asserts that every funded entry has concrete non-zero `per_rank_bytes`
    /// summing to `vram_bytes`.
    pub fn new(mut entries: Vec<SpareVramEntry>) -> Self {
        for entry in &entries {
            if entry.funded {
                let sum = entry.total_bytes();
                assert_eq!(
                    sum, entry.vram_bytes,
                    "invariant violated: funded {:?} total_bytes ({sum}) != vram_bytes ({})",
                    entry.kind, entry.vram_bytes
                );
                assert!(
                    !entry.per_rank_bytes.is_empty(),
                    "invariant violated: funded {:?} has empty per_rank_bytes",
                    entry.kind
                );
            }
        }
        entries.sort_by(|a, b| {
            b.value_per_byte
                .total_cmp(&a.value_per_byte)
                .then_with(|| a.vram_bytes.cmp(&b.vram_bytes))
        });
        Self { entries }
    }

    /// All ranked candidates, highest marginal value first.
    pub fn entries(&self) -> &[SpareVramEntry] {
        &self.entries
    }

    /// Currently funded candidates, highest marginal value first.
    pub fn funded_entries(&self) -> impl Iterator<Item = &SpareVramEntry> {
        self.entries.iter().filter(|e| e.funded)
    }

    /// Funded candidates in eviction order (lowest `ΔT / ΔVRAM` first).
    pub fn eviction_order(&self) -> impl Iterator<Item = &SpareVramEntry> {
        self.entries.iter().rev().filter(|e| e.funded)
    }

    /// Total VRAM bytes currently held by funded optional entries across all ranks.
    pub fn funded_bytes(&self) -> u64 {
        self.funded_entries().map(|e| e.total_bytes()).sum()
    }

    /// Total VRAM bytes currently held by funded optional entries on `rank`.
    pub fn funded_bytes_on_rank(&self, rank: usize) -> u64 {
        self.funded_entries().map(|e| e.bytes_on_rank(rank)).sum()
    }

    /// Exact funded optional VRAM bytes per rank across `0..num_ranks`.
    pub fn funded_bytes_per_rank(&self, num_ranks: usize) -> Vec<u64> {
        let mut totals = vec![0u64; num_ranks];
        for entry in self.funded_entries() {
            for &(rank, bytes) in &entry.per_rank_bytes {
                totals[rank] = totals[rank]
                    .checked_add(bytes)
                    .expect("invariant violated: per-rank funded bytes overflowed u64");
            }
        }
        totals
    }

    /// Elastically evict lowest-value funded entries until at least
    /// `bytes_needed` total bytes have been reclaimed (or no funded entries remain).
    /// Each returned entry retains its exact `per_rank_bytes` debits that were freed.
    /// Never touches mandatory unique resident weights or KV.
    pub fn evict_to_reclaim(&mut self, bytes_needed: u64) -> Vec<SpareVramEntry> {
        let mut reclaimed = 0u64;
        let mut evicted = Vec::new();
        for entry in self.entries.iter_mut().rev() {
            if reclaimed >= bytes_needed {
                break;
            }
            if entry.funded {
                entry.funded = false;
                let snapshot = entry.clone();
                entry.per_rank_bytes.clear();
                reclaimed = reclaimed.saturating_add(snapshot.total_bytes());
                evicted.push(snapshot);
            }
        }
        evicted
    }

    /// Elastically evict lowest-value funded entries until at least `bytes_needed`
    /// total bytes have been reclaimed, restoring every evicted entry's exact
    /// `per_rank_bytes` debits back into `remaining_spare`.
    pub fn evict_to_reclaim_with_balances(
        &mut self,
        bytes_needed: u64,
        remaining_spare: &mut [u64],
    ) -> Vec<SpareVramEntry> {
        let evicted = self.evict_to_reclaim(bytes_needed);
        for entry in &evicted {
            for &(rank, bytes) in &entry.per_rank_bytes {
                remaining_spare[rank] = remaining_spare[rank]
                    .checked_add(bytes)
                    .expect("invariant violated: remaining_spare overflow on eviction restore");
            }
        }
        evicted
    }

    /// Elastically evict lowest-value funded entries holding bytes on `rank`
    /// until at least `bytes_needed` bytes have been reclaimed on `rank`,
    /// restoring every evicted entry's exact `per_rank_bytes` debits across all
    /// affected ranks back into `remaining_spare`.
    pub fn evict_to_reclaim_on_rank(
        &mut self,
        rank: usize,
        bytes_needed: u64,
        remaining_spare: &mut [u64],
    ) -> Vec<SpareVramEntry> {
        let mut reclaimed_on_rank = 0u64;
        let mut evicted = Vec::new();
        for entry in self.entries.iter_mut().rev() {
            if reclaimed_on_rank >= bytes_needed {
                break;
            }
            if !entry.funded {
                continue;
            }
            let on_rank = entry.bytes_on_rank(rank);
            if on_rank == 0 {
                continue;
            }
            entry.funded = false;
            let snapshot = entry.clone();
            entry.per_rank_bytes.clear();
            for &(r, bytes) in &snapshot.per_rank_bytes {
                remaining_spare[r] = remaining_spare[r]
                    .checked_add(bytes)
                    .expect("invariant violated: remaining_spare overflow on eviction restore");
            }
            reclaimed_on_rank = reclaimed_on_rank.saturating_add(on_rank);
            evicted.push(snapshot);
        }
        evicted
    }
}

/// Link-inclusive single-GPU vs. multi-GPU break-even analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BreakEvenAnalysis {
    /// Device index of the fastest single GPU.
    pub single_gpu_device: usize,
    /// Whether the model + target KV budget fits on `single_gpu_device` alone.
    pub single_gpu_fits: bool,
    /// Single-GPU decode (`M = 1`) step seconds (0 AllReduces, 0 exposed multi-GPU submit).
    pub single_gpu_decode_seconds: f64,
    /// Multi-GPU decode (`M = 1`) step seconds including `N_ar * t_ar(1, D)` + exposed submit.
    pub multi_gpu_decode_seconds: f64,
    /// Single-GPU prefill (`M = prefill_rows`) step seconds.
    pub single_gpu_prefill_seconds: f64,
    /// Multi-GPU tensor-parallel prefill (`M = prefill_rows`) step seconds including AllReduce.
    pub multi_gpu_prefill_seconds: f64,
    /// Multi-GPU 100%-overlap (replicated, 0-AllReduce) prefill step seconds when it fits.
    pub replicated_prefill_seconds: Option<f64>,
    /// Total AllReduce seconds per decode (`M = 1`) step on multi-GPU.
    pub decode_comm_seconds: f64,
    /// Total AllReduce seconds per prefill (`M = prefill_rows`) step on multi-GPU.
    pub prefill_comm_seconds: f64,
    /// Exposed multi-GPU submission overhead per step in seconds.
    pub exposed_submit_seconds: f64,
    /// Whether multi-GPU decode beats single-GPU decode (or single-GPU doesn't fit).
    pub prefer_multi_gpu_decode: bool,
    /// Whether multi-GPU prefill (TP or 100%-overlap replicated) beats single-GPU prefill.
    pub prefer_multi_gpu_prefill: bool,
    /// Whether 100% model replication fits in every active GPU's VRAM alongside KV.
    pub full_model_overlap_fits: bool,
}

/// Output of the unified multi-device placement & overlap solver.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacementPlan {
    /// Active device indices (into `PlacementInput::devices`), ordered by
    /// descending decode speed. `len() == 1` when single-GPU wins.
    pub active_devices: Vec<usize>,
    /// Active devices dispatched for `M = 1` decode (may be `[rank0]` for small
    /// models where comm + submit > bandwidth gain).
    pub decode_active_devices: Vec<usize>,
    /// Active devices dispatched for prefill (`M = prefill_rows`).
    pub prefill_active_devices: Vec<usize>,
    /// Per-sublayer residency and dynamic dispatch plan across `active_devices`.
    pub sublayers: SublayerPlacement,
    /// Unified marginal-value ranking (`ΔT / ΔVRAM`) of spare-VRAM consumers.
    pub spare_vram: SpareVramOrder,
    /// Explicit link-inclusive break-even comparison against the fastest single GPU.
    pub break_even: BreakEvenAnalysis,
    /// Exposed multi-GPU submit overhead folded into multi-GPU steps (`0.0` for `P == 1`).
    pub exposed_submit_overhead_seconds: f64,
    /// Whether 100% small-model overlap (replication across active GPUs) is funded.
    pub full_model_overlap_funded: bool,
    /// Unique resident model weight bytes per active rank.
    pub device_weight_bytes: Vec<u64>,
    /// KV cache bytes per active rank.
    pub device_kv_bytes: Vec<u64>,
    /// Extra overlap VRAM bytes (FFN overlap + any full-model replication) per active rank.
    pub device_overlap_bytes: Vec<u64>,
}

impl PlacementPlan {
    /// Device index of rank 0 (the single fastest active GPU).
    pub fn rank0_device(&self) -> usize {
        self.active_devices[0]
    }

    /// Whether the plan uses only a single device (`P == 1`).
    pub fn is_single_device(&self) -> bool {
        self.active_devices.len() == 1
    }

    /// Exposed multi-GPU submit overhead paid by plain decode (`0.0` when decode
    /// runs on 1 GPU).
    pub fn decode_exposed_submit_overhead_seconds(&self) -> f64 {
        if self.decode_active_devices.len() <= 1 {
            0.0
        } else {
            self.exposed_submit_overhead_seconds
        }
    }

    /// Exposed multi-GPU submit overhead paid by multi-device verify passes
    /// (`0.0` when `P == 1`).
    pub fn verify_exposed_submit_overhead_seconds(&self) -> f64 {
        if self.active_devices.len() <= 1 {
            0.0
        } else {
            self.exposed_submit_overhead_seconds
        }
    }
}

fn sort_device_indices(devices: &[DeviceCapability]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..devices.len()).collect();
    indices.sort_by(|&a, &b| {
        let da = &devices[a];
        let db = &devices[b];
        db.bandwidth_bytes_per_sec
            .total_cmp(&da.bandwidth_bytes_per_sec)
            .then_with(|| db.compute_flops_per_sec.total_cmp(&da.compute_flops_per_sec))
            .then_with(|| db.vram_available_bytes.cmp(&da.vram_available_bytes))
            .then_with(|| a.cmp(&b))
    });
    indices
}

fn break_even_single(
    devices: &[DeviceCapability],
    rank0_idx: usize,
    model: &ModelGeometry,
    target_kv_budget_bytes: u64,
    workload: WorkloadPrior,
) -> BreakEvenAnalysis {
    let rank0 = &devices[rank0_idx];
    let total_weights = model.total_weight_bytes();
    let total_flops = model.total_row_flops();
    let prefill_rows = workload.prefill_rows.max(1);

    let single_gpu_fits = total_weights
        .checked_add(target_kv_budget_bytes)
        .is_some_and(|need| need <= rank0.vram_available_bytes);
    let single_gpu_decode_seconds =
        roofline_seconds(total_weights as f64, total_flops, 1, rank0)
            + rank0.launch_overhead_seconds;
    let single_gpu_prefill_seconds =
        roofline_seconds(total_weights as f64, total_flops, prefill_rows, rank0)
            + rank0.launch_overhead_seconds;

    BreakEvenAnalysis {
        single_gpu_device: rank0_idx,
        single_gpu_fits,
        single_gpu_decode_seconds,
        multi_gpu_decode_seconds: single_gpu_decode_seconds,
        single_gpu_prefill_seconds,
        multi_gpu_prefill_seconds: single_gpu_prefill_seconds,
        replicated_prefill_seconds: None,
        decode_comm_seconds: 0.0,
        prefill_comm_seconds: 0.0,
        exposed_submit_seconds: 0.0,
        prefer_multi_gpu_decode: false,
        prefer_multi_gpu_prefill: false,
        full_model_overlap_fits: false,
    }
}

/// Compute link-inclusive single-GPU vs. multi-GPU break-even for a given
/// candidate active device subset (ordered by descending speed).
pub fn break_even(
    devices: &[DeviceCapability],
    ordered_indices: &[usize],
    link: &LinkCurve,
    model: &ModelGeometry,
    target_kv_budget_bytes: u64,
    workload: WorkloadPrior,
) -> BreakEvenAnalysis {
    assert!(
        !ordered_indices.is_empty(),
        "invariant violated: break_even requires at least one device"
    );
    let rank0_idx = ordered_indices[0];
    let single = break_even_single(
        devices,
        rank0_idx,
        model,
        target_kv_budget_bytes,
        workload,
    );
    if ordered_indices.len() == 1 {
        return single;
    }

    let total_weights = model.total_weight_bytes();
    let total_flops = model.total_row_flops();
    let prefill_rows = workload.prefill_rows.max(1);
    let single_gpu_fits = single.single_gpu_fits;
    let single_gpu_decode_seconds = single.single_gpu_decode_seconds;
    let single_gpu_prefill_seconds = single.single_gpu_prefill_seconds;

    let active_caps: Vec<&DeviceCapability> = ordered_indices.iter().map(|&i| &devices[i]).collect();
    let sum_bw: f64 = active_caps.iter().map(|d| d.bandwidth_bytes_per_sec).sum();
    let sum_flops: f64 = active_caps.iter().map(|d| d.compute_flops_per_sec).sum();
    let max_launch = active_caps
        .iter()
        .map(|d| d.launch_overhead_seconds)
        .fold(0.0, f64::max);

    let n_ar = model.total_allreduces() as f64;
    let decode_comm_seconds =
        n_ar * link.allreduce_rows_seconds(1, model.hidden, model.activation_bytes_per_elem);
    let prefill_comm_seconds = n_ar
        * link.allreduce_rows_seconds(prefill_rows, model.hidden, model.activation_bytes_per_elem);
    let exposed_submit_seconds = link.exposed_submit_overhead_seconds;

    // Optimal bandwidth-weighted decode compute time across P devices.
    let multi_decode_compute = (total_weights as f64 / sum_bw)
        .max(total_flops / sum_flops)
        + max_launch;
    let multi_gpu_decode_seconds =
        multi_decode_compute + decode_comm_seconds + exposed_submit_seconds;

    // Optimal roofline-weighted prefill compute time across P devices.
    let multi_prefill_compute = multi_device_roofline_seconds(
        total_weights as f64,
        total_flops,
        prefill_rows,
        &active_caps,
    ) + max_launch;
    let multi_gpu_prefill_seconds =
        multi_prefill_compute + prefill_comm_seconds + exposed_submit_seconds;

    // 100% small-model overlap: every GPU holds a full copy of model weights + its KV share.
    let kv_per_gpu = target_kv_budget_bytes.div_ceil(ordered_indices.len() as u64);
    let full_model_overlap_fits = active_caps.iter().all(|d| {
        total_weights
            .checked_add(kv_per_gpu)
            .is_some_and(|need| need <= d.vram_available_bytes)
    });

    // Replicated DP prefill splits independent prompts/chunks across GPUs with 0 AllReduces.
    let replicated_prefill_seconds =
        full_model_overlap_fits.then_some(multi_prefill_compute + exposed_submit_seconds);

    let best_multi_prefill = replicated_prefill_seconds
        .map_or(multi_gpu_prefill_seconds, |rep| {
            rep.min(multi_gpu_prefill_seconds)
        });

    let prefer_multi_gpu_decode = !single_gpu_fits
        || multi_gpu_decode_seconds < single_gpu_decode_seconds;
    let prefer_multi_gpu_prefill = !single_gpu_fits
        || best_multi_prefill < single_gpu_prefill_seconds;

    BreakEvenAnalysis {
        single_gpu_device: rank0_idx,
        single_gpu_fits,
        single_gpu_decode_seconds,
        multi_gpu_decode_seconds,
        single_gpu_prefill_seconds,
        multi_gpu_prefill_seconds,
        replicated_prefill_seconds,
        decode_comm_seconds,
        prefill_comm_seconds,
        exposed_submit_seconds,
        prefer_multi_gpu_decode,
        prefer_multi_gpu_prefill,
        full_model_overlap_fits,
    }
}

/// Solve unified multi-device placement, FFN overlap band, per-`M` dispatch
/// cuts, KV-head headroom shifting, vocab alignment, and spare-VRAM ranking.
///
/// Evaluates every singleton `[i]` and every multi-device group with a measured
/// [`LinkCurve`] in `input.group_links`, rejecting any candidate where any rank's
/// aligned mandatory weights + KV exceed its `vram_available_bytes`.
pub fn solve_placement(input: &PlacementInput) -> Result<PlacementPlan, PlacementError> {
    assert!(
        !input.devices.is_empty(),
        "invariant violated: solve_placement requires at least one device"
    );
    assert!(
        input.model.hidden > 0
            && input.model.ffn_intermediate > 0
            && input.model.kv_heads > 0
            && input.model.q_heads > 0
            && input.model.layers > 0
            && input.model.vocab > 0,
        "invariant violated: ModelGeometry dimensions must be positive"
    );
    for group in input.group_links.keys() {
        assert!(
            group.len() >= 2,
            "invariant violated: group_links keys must contain at least 2 devices, got {group:?}"
        );
        let mut seen = vec![false; input.devices.len()];
        for &idx in group {
            assert!(
                idx < input.devices.len(),
                "invariant violated: group_links device index {idx} out of bounds for {} devices",
                input.devices.len()
            );
            assert!(
                !seen[idx],
                "invariant violated: duplicate device index {idx} in group_links key {group:?}"
            );
            seen[idx] = true;
        }
    }

    // 1. Common normalization reference: decode/prefill time of the fastest device
    //    (regardless of whether it alone fits in VRAM), so all feasible candidates
    //    (including slower singletons and multi-device groups) share one scale.
    let sorted_indices = sort_device_indices(&input.devices);
    let ref_be = break_even_single(
        &input.devices,
        sorted_indices[0],
        &input.model,
        input.target_kv_budget_bytes,
        input.workload,
    );
    let ref_decode = ref_be.single_gpu_decode_seconds.max(1e-15);
    let ref_prefill = ref_be.single_gpu_prefill_seconds.max(1e-15);

    let w_dec = input.workload.decode_weight.max(0.0);
    let w_pre = input.workload.prefill_weight.max(0.0);
    let w_sum = (w_dec + w_pre).max(1e-12);
    let norm_dec = w_dec / w_sum;
    let norm_pre = w_pre / w_sum;

    // 2. Evaluate all singletons (ordered fastest-first) plus all multi-device
    //    groups that have an exact measured LinkCurve in `input.group_links`.
    let mut best: Option<(f64, PlacementPlan)> = None;
    let mut candidates_evaluated = 0usize;

    let mut consider = |candidate: &[usize], link: Option<&LinkCurve>| {
        candidates_evaluated += 1;
        let Some((score, plan)) = evaluate_candidate(
            input,
            candidate,
            link,
            norm_dec,
            norm_pre,
            ref_decode,
            ref_prefill,
        ) else {
            return;
        };
        let beats = match &best {
            None => true,
            Some((best_score, best_plan)) => {
                if score < *best_score - 1e-12 {
                    true
                } else if (score - *best_score).abs() <= 1e-12 {
                    plan.active_devices.len() < best_plan.active_devices.len()
                        || (plan.active_devices.len() == best_plan.active_devices.len()
                            && plan.active_devices < best_plan.active_devices)
                } else {
                    false
                }
            }
        };
        if beats {
            best = Some((score, plan));
        }
    };

    for &idx in &sorted_indices {
        consider(&[idx], None);
    }
    for (group, link) in &input.group_links {
        consider(group, Some(link));
    }

    best.map(|(_, plan)| plan)
        .ok_or_else(|| PlacementError::Infeasible {
            model_weight_bytes: input.model.total_weight_bytes(),
            target_kv_budget_bytes: input.target_kv_budget_bytes,
            candidates_evaluated,
        })
}

/// Build the actual aligned per-rank allocation for one candidate group.
/// Returns `None` if ANY rank's mandatory weights + KV exceed its
/// `vram_available_bytes` (never hides a deficit via `saturating_sub`).
fn evaluate_candidate(
    input: &PlacementInput,
    active_devices: &[usize],
    link: Option<&LinkCurve>,
    norm_dec: f64,
    norm_pre: f64,
    ref_decode: f64,
    ref_prefill: f64,
) -> Option<(f64, PlacementPlan)> {
    let active_caps: Vec<&DeviceCapability> = active_devices
        .iter()
        .map(|&i| &input.devices[i])
        .collect();
    let p = active_devices.len();

    // 1. Vocab / LM-head placement aligned to lcm(32, k_align).
    let vocab_placement = solve_vocab(&active_caps, &input.model);

    // 2. Static FFN baseline & Attention KV-head placement with VRAM headroom shift.
    let k_align = input.model.k_align.max(1);
    let ideal_ffn_cuts_by_m = compute_ideal_ffn_cuts(&active_caps, &input.model, k_align);
    let static_ffn_cuts = compute_static_ffn_cuts(
        &active_caps,
        &input.model,
        &ideal_ffn_cuts_by_m,
        input.workload,
        k_align,
    );

    // Compute per-device non-attention static weights (FFN static + LM head + embed)
    // so Attention KV-head shifting knows exact remaining VRAM headroom per device.
    //
    // When `tied_embeddings` is true, `sliced_for_rank` forces the tied
    // embedding/output table `Full` on every rank, so every rank must be
    // charged the FULL `lm_head_bytes()` (never undercharged by `1/P`).
    let ffn_col_bytes_all_layers =
        input.model.layers as f64 * input.model.ffn_column_bytes_per_layer();
    let embed_per_device = if input.model.tied_embeddings {
        input.model.lm_head_bytes()
    } else {
        input.model.embed_bytes()
    };
    let mut non_attn_weight_bytes = vec![0u64; p];
    let static_ffn_ranges = cuts_to_ranges(&static_ffn_cuts, input.model.ffn_intermediate);
    for r in 0..p {
        let ffn_b = (static_ffn_ranges[r].len() as f64 * ffn_col_bytes_all_layers).ceil() as u64;
        let lm_b = if input.model.tied_embeddings {
            0
        } else {
            (vocab_placement.ranges[r].len() as f64
                * input.model.hidden as f64
                * input.model.weight_bytes_per_elem)
                .ceil() as u64
        };
        non_attn_weight_bytes[r] = ffn_b.checked_add(lm_b)?.checked_add(embed_per_device)?;
    }

    let (mut attention_placement, attn_weight_bytes) = solve_attention(
        &active_caps,
        &input.model,
        input.target_kv_budget_bytes,
        &non_attn_weight_bytes,
    );

    // 3. Per-rank mandatory VRAM feasibility gate (checked_sub: reject on any overflow).
    let mut device_weight_bytes = Vec::with_capacity(p);
    let mut spare_vram_per_rank = Vec::with_capacity(p);
    for r in 0..p {
        let weight_bytes = non_attn_weight_bytes[r].checked_add(attn_weight_bytes[r])?;
        let mandatory = weight_bytes.checked_add(attention_placement.kv_bytes_per_device[r])?;
        let spare = active_caps[r].vram_available_bytes.checked_sub(mandatory)?;
        device_weight_bytes.push(weight_bytes);
        spare_vram_per_rank.push(spare);
    }

    let be = match link {
        None => {
            assert_eq!(
                p, 1,
                "invariant violated: multi-device candidate requires a measured LinkCurve"
            );
            break_even_single(
                &input.devices,
                active_devices[0],
                &input.model,
                input.target_kv_budget_bytes,
                input.workload,
            )
        }
        Some(link_curve) => break_even(
            &input.devices,
            active_devices,
            link_curve,
            &input.model,
            input.target_kv_budget_bytes,
            input.workload,
        ),
    };

    // Single per-rank spare-VRAM balance shared across ALL optional consumers
    // (FFN overlap band, MoE unique slots, MoE hot-expert shadow overlap, and
    // FullModelOverlap) so no byte can ever be double-spent across consumers.
    let initial_kv_bytes = attention_placement.kv_bytes_per_device.clone();
    let mut remaining_spare = spare_vram_per_rank.clone();

    // 4. Slack-funded FFN overlap band + per-row-class dispatch cuts f*(M).
    let (ffn_placement, ffn_overlap_entries) = solve_ffn_with_overlap(
        active_devices,
        &active_caps,
        &input.model,
        input.workload,
        k_align,
        &ideal_ffn_cuts_by_m,
        &static_ffn_cuts,
        &mut remaining_spare,
    );

    let mut device_overlap_bytes: Vec<u64> = ffn_placement
        .residency
        .iter()
        .map(|res| res.overlap_bytes)
        .collect();

    // 5. Build unified SpareVramOrder (ΔT / ΔVRAM) across all optional VRAM consumers.
    let mut spare_entries = ffn_overlap_entries;

    // 5a. MoE unique Tier-0 expert slots & hot-expert shadow overlap (when MoE).
    //     Each expert slot is indivisible and may ONLY be funded on a concrete
    //     rank `r` with `remaining_spare[r] >= slot_bytes`.
    if let Some(moe) = &input.model.moe {
        if moe.candidate_unique_slots > 0
            && moe.expert_bytes > 0
            && moe.unique_slot_seconds_saved > 0.0
        {
            let slot_bytes = moe.expert_bytes;
            let slots_per_rank = allocate_indivisible_slots(
                &mut remaining_spare,
                slot_bytes,
                moe.candidate_unique_slots,
            );
            let funded_any = slots_per_rank.iter().any(|&c| c > 0);
            if funded_any {
                for (r, &count) in slots_per_rank.iter().enumerate() {
                    if count > 0 {
                        let bytes = count * slot_bytes;
                        spare_entries.push(SpareVramEntry::funded(
                            SpareVramKind::UniqueExpertSlot,
                            vec![(r, bytes)],
                            count as f64 * moe.unique_slot_seconds_saved,
                        ));
                    }
                }
            } else {
                spare_entries.push(SpareVramEntry::unfunded(
                    SpareVramKind::UniqueExpertSlot,
                    slot_bytes,
                    moe.unique_slot_seconds_saved,
                ));
            }
        }

        if p > 1
            && moe.hot_overlap_experts > 0
            && moe.expert_bytes > 0
            && moe.hot_overlap_seconds_saved > 0.0
        {
            let slot_bytes = moe.expert_bytes;
            let slots_per_rank = allocate_indivisible_slots(
                &mut remaining_spare,
                slot_bytes,
                moe.hot_overlap_experts,
            );
            let per_rank_bytes: Vec<(usize, u64)> = slots_per_rank
                .iter()
                .enumerate()
                .filter_map(|(r, &c)| (c > 0).then_some((r, c * slot_bytes)))
                .collect();
            let funded_count: u64 = slots_per_rank.iter().copied().sum();
            if funded_count > 0 {
                spare_entries.push(SpareVramEntry::funded(
                    SpareVramKind::HotExpertOverlap,
                    per_rank_bytes,
                    funded_count as f64 * moe.hot_overlap_seconds_saved,
                ));
            } else {
                let hot_bytes = moe.hot_overlap_experts.saturating_mul(slot_bytes);
                let total_saved =
                    moe.hot_overlap_experts as f64 * moe.hot_overlap_seconds_saved;
                spare_entries.push(SpareVramEntry::unfunded(
                    SpareVramKind::HotExpertOverlap,
                    hot_bytes,
                    total_saved,
                ));
            }
        }
    }

    // 5b. 100% small-model overlap (replication across active GPUs for 0-AllReduce
    //     DP prefill and, when full KV also fits on rank 0, single-GPU decode).
    //     Checks `remaining_spare` (NEVER original pre-debit spare) so it cannot
    //     double-spend bytes already claimed by FFN overlap or funded MoE entries.
    let mut full_model_overlap_funded = false;
    let mut full_kv_replicated_on_decode_rank = p == 1 || attention_placement.kv_replicated;
    if p > 1 && be.full_model_overlap_fits {
        let total_weights = input.model.total_weight_bytes();
        let need_extra_weights: Vec<u64> = (0..p)
            .map(|r| {
                total_weights
                    .saturating_sub(device_weight_bytes[r])
                    .saturating_sub(device_overlap_bytes[r])
            })
            .collect();
        let extra_weight_bytes: u64 = need_extra_weights.iter().copied().sum();
        let extra_kv_rank0 = input
            .target_kv_budget_bytes
            .saturating_sub(attention_placement.kv_bytes_per_device[0]);
        let rank0_can_hold_full_kv = remaining_spare[0]
            .checked_sub(need_extra_weights[0])
            .is_some_and(|rem| rem >= extra_kv_rank0);

        let wants_single_rank0_phase =
            !be.prefer_multi_gpu_decode || !be.prefer_multi_gpu_prefill;
        let fund_rank0_kv = wants_single_rank0_phase
            && rank0_can_hold_full_kv
            && !attention_placement.kv_replicated;

        let total_extra_bytes = extra_weight_bytes.saturating_add(if fund_rank0_kv {
            extra_kv_rank0
        } else {
            0
        });

        if total_extra_bytes > 0 {
            let prefill_saved = be
                .replicated_prefill_seconds
                .map_or(0.0, |rep| (be.multi_gpu_prefill_seconds - rep).max(0.0));
            let decode_saved = if !be.prefer_multi_gpu_decode && rank0_can_hold_full_kv {
                (be.multi_gpu_decode_seconds - be.single_gpu_decode_seconds).max(0.0)
            } else {
                0.0
            };
            let weighted_saved = norm_dec * decode_saved + norm_pre * prefill_saved;
            if weighted_saved > 0.0 {
                let weights_fit_all = (0..p).all(|r| remaining_spare[r] >= need_extra_weights[r]);
                full_model_overlap_funded = weights_fit_all;
                if weights_fit_all {
                    let mut per_rank_bytes = Vec::new();
                    for r in 0..p {
                        let mut debit = need_extra_weights[r];
                        if r == 0 && fund_rank0_kv {
                            debit = debit.saturating_add(extra_kv_rank0);
                        }
                        remaining_spare[r] = remaining_spare[r]
                            .checked_sub(debit)
                            .expect(
                                "invariant violated: FullModelOverlap debit exceeded remaining_spare",
                            );
                        if debit > 0 {
                            per_rank_bytes.push((r, debit));
                        }
                        device_overlap_bytes[r] =
                            total_weights.saturating_sub(device_weight_bytes[r]);
                    }
                    if fund_rank0_kv {
                        // Keep `kv_head_ranges` and `q_head_ranges` strictly disjoint
                        // across active prefill ranks; represent rank-0 decode KV
                        // replica coverage separately.
                        attention_placement.kv_bytes_per_device[0] = input.target_kv_budget_bytes;
                        attention_placement.decode_kv_replica_range =
                            Some(IndexRange::new(0, input.model.kv_heads));
                        full_kv_replicated_on_decode_rank = true;
                    }
                    spare_entries.push(SpareVramEntry::funded(
                        SpareVramKind::FullModelOverlap,
                        per_rank_bytes,
                        weighted_saved,
                    ));
                } else {
                    spare_entries.push(SpareVramEntry::unfunded(
                        SpareVramKind::FullModelOverlap,
                        total_extra_bytes,
                        weighted_saved,
                    ));
                }
            }
        }
    }

    // 6. Materialized coverage invariant: decode_active_devices (and prefill_active_devices)
    //    may ONLY drop peers when 100% of required weights AND 100% of KV are funded and
    //    materialized on rank 0.
    let rank0_has_full_coverage =
        p == 1 || (full_model_overlap_funded && full_kv_replicated_on_decode_rank);

    let decode_active_devices =
        if p == 1 || (rank0_has_full_coverage && !be.prefer_multi_gpu_decode) {
            vec![active_devices[0]]
        } else {
            active_devices.to_vec()
        };
    let prefill_active_devices =
        if p == 1 || (rank0_has_full_coverage && !be.prefer_multi_gpu_prefill) {
            vec![active_devices[0]]
        } else {
            active_devices.to_vec()
        };

    // 7. Score this feasible candidate using its actual materialized decode/prefill modes.
    let eff_decode = if decode_active_devices.len() == 1 {
        be.single_gpu_decode_seconds
    } else {
        be.multi_gpu_decode_seconds
    };
    let eff_prefill = if prefill_active_devices.len() == 1 {
        be.single_gpu_prefill_seconds
    } else if full_model_overlap_funded {
        be.replicated_prefill_seconds
            .map_or(be.multi_gpu_prefill_seconds, |r| {
                r.min(be.multi_gpu_prefill_seconds)
            })
    } else {
        be.multi_gpu_prefill_seconds
    };
    let score = norm_dec * (eff_decode / ref_decode) + norm_pre * (eff_prefill / ref_prefill);

    let spare_vram = SpareVramOrder::new(spare_entries);
    let exposed_submit_overhead_seconds = match link {
        None => 0.0,
        Some(link_curve) => link_curve.exposed_submit_overhead_seconds,
    };

    let device_kv_bytes = attention_placement.kv_bytes_per_device.clone();

    // Exact per-rank spare-VRAM accounting invariant (no double-spending) and
    // per-rank physical VRAM feasibility invariant.
    for r in 0..p {
        let debited = spare_vram.funded_bytes_on_rank(r);
        assert_eq!(
            debited.checked_add(remaining_spare[r]),
            Some(spare_vram_per_rank[r]),
            "invariant violated: rank {r} funded spare debits ({debited}) + remaining ({}) != initial spare ({})",
            remaining_spare[r],
            spare_vram_per_rank[r]
        );
        let total_with_spare = device_weight_bytes[r]
            .checked_add(initial_kv_bytes[r])
            .and_then(|v| v.checked_add(debited))
            .expect("invariant violated: per-rank VRAM sum overflowed u64");
        assert!(
            total_with_spare <= active_caps[r].vram_available_bytes,
            "invariant violated: rank {r} allocation ({total_with_spare}) exceeds VRAM ({})",
            active_caps[r].vram_available_bytes
        );
        let total_rank_bytes = device_weight_bytes[r]
            .checked_add(device_kv_bytes[r])
            .and_then(|v| v.checked_add(device_overlap_bytes[r]))
            .expect("invariant violated: per-rank VRAM sum overflowed u64");
        assert!(
            total_rank_bytes <= active_caps[r].vram_available_bytes,
            "invariant violated: rank {r} weight+kv+overlap ({total_rank_bytes}) exceeds VRAM ({})",
            active_caps[r].vram_available_bytes
        );
    }

    // Disjoint active Q/KV head ownership invariant across active prefill ranks.
    if p > 1 && (input.model.q_heads as usize) >= p {
        let mut cursor = 0u64;
        for (r, range) in attention_placement.q_head_ranges.iter().enumerate() {
            assert_eq!(
                range.start, cursor,
                "invariant violated: rank {r} q_head_ranges start ({}) != expected ({cursor})",
                range.start
            );
            assert!(
                range.end > range.start,
                "invariant violated: rank {r} q_head_ranges is empty"
            );
            cursor = range.end;
        }
        assert_eq!(
            cursor, input.model.q_heads,
            "invariant violated: q_head_ranges total ({cursor}) != model.q_heads ({})",
            input.model.q_heads
        );
    }
    if p > 1 && !attention_placement.kv_replicated {
        let mut cursor = 0u64;
        for (r, range) in attention_placement.kv_head_ranges.iter().enumerate() {
            assert_eq!(
                range.start, cursor,
                "invariant violated: rank {r} kv_head_ranges start ({}) != expected ({cursor})",
                range.start
            );
            assert!(
                range.end > range.start,
                "invariant violated: rank {r} kv_head_ranges is empty"
            );
            cursor = range.end;
        }
        assert_eq!(
            cursor, input.model.kv_heads,
            "invariant violated: kv_head_ranges total ({cursor}) != model.kv_heads ({})",
            input.model.kv_heads
        );
    }

    Some((
        score,
        PlacementPlan {
            active_devices: active_devices.to_vec(),
            decode_active_devices,
            prefill_active_devices,
            sublayers: SublayerPlacement {
                ffn: ffn_placement,
                attention: attention_placement,
                vocab: vocab_placement,
            },
            spare_vram,
            break_even: be,
            exposed_submit_overhead_seconds,
            full_model_overlap_funded,
            device_weight_bytes,
            device_kv_bytes,
            device_overlap_bytes,
        },
    ))
}

fn roofline_seconds(weight_bytes: f64, row_flops: f64, rows: u64, dev: &DeviceCapability) -> f64 {
    let mem = weight_bytes / dev.bandwidth_bytes_per_sec;
    let comp = (rows as f64 * row_flops) / dev.compute_flops_per_sec;
    mem.max(comp)
}

fn multi_device_roofline_seconds(
    weight_bytes: f64,
    row_flops: f64,
    rows: u64,
    devs: &[&DeviceCapability],
) -> f64 {
    // Under optimal per-row-class work partitioning, each device's throughput rate
    // is 1 / max(b/B_g, M*f/F_g), so combined time is 1 / sum(rate_g).
    let combined_rate: f64 = devs
        .iter()
        .map(|d| 1.0 / roofline_seconds(weight_bytes, row_flops, rows, d))
        .sum();
    if combined_rate > 0.0 {
        1.0 / combined_rate
    } else {
        f64::INFINITY
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

fn lcm(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd(a, b)).saturating_mul(b)
    }
}

fn align_nearest(value: u64, align: u64, max_val: u64) -> u64 {
    if align <= 1 {
        return value.min(max_val);
    }
    let rounded = ((value + align / 2) / align) * align;
    rounded.min(max_val)
}

fn align_down(value: u64, align: u64) -> u64 {
    if align <= 1 {
        value
    } else {
        (value / align) * align
    }
}

fn cuts_to_ranges(cuts: &[u64], total: u64) -> Vec<IndexRange> {
    let p = cuts.len() + 1;
    let mut ranges = Vec::with_capacity(p);
    let mut start = 0u64;
    for &cut in cuts {
        let end = cut.clamp(start, total);
        ranges.push(IndexRange::new(start, end));
        start = end;
    }
    ranges.push(IndexRange::new(start, total));
    ranges
}

/// Ideal FFN internal cuts (`len == P - 1`) for each row class in `DISPATCH_ROW_CLASSES`.
fn compute_ideal_ffn_cuts(
    devs: &[&DeviceCapability],
    model: &ModelGeometry,
    k_align: u64,
) -> Vec<(u64, Vec<u64>)> {
    let p = devs.len();
    let total = model.ffn_intermediate;
    let b_col = model.ffn_column_bytes_per_layer();
    let f_col = model.ffn_column_flops_per_layer();

    DISPATCH_ROW_CLASSES
        .iter()
        .map(|&rows| {
            if p <= 1 {
                return (rows, Vec::new());
            }
            let rates: Vec<f64> = devs
                .iter()
                .map(|d| {
                    let per_col = (b_col / d.bandwidth_bytes_per_sec)
                        .max((rows as f64 * f_col) / d.compute_flops_per_sec);
                    1.0 / per_col
                })
                .collect();
            let sum_rate: f64 = rates.iter().sum();
            let mut cuts = Vec::with_capacity(p - 1);
            let mut cum = 0.0;
            let mut prev = 0u64;
            for &rate in rates.iter().take(p - 1) {
                cum += rate / sum_rate;
                let raw = (cum * total as f64).round() as u64;
                let aligned = align_nearest(raw, k_align, total).max(prev);
                cuts.push(aligned);
                prev = aligned;
            }
            (rows, cuts)
        })
        .collect()
}

/// FFN step time (all layers) for a given set of internal cuts at row count `rows`.
fn ffn_time_for_cuts(
    devs: &[&DeviceCapability],
    model: &ModelGeometry,
    cuts: &[u64],
    rows: u64,
) -> f64 {
    let ranges = cuts_to_ranges(cuts, model.ffn_intermediate);
    let b_col = model.layers as f64 * model.ffn_column_bytes_per_layer();
    let f_col = model.layers as f64 * model.ffn_column_flops_per_layer();
    ranges
        .iter()
        .enumerate()
        .map(|(r, range)| {
            let cols = range.len() as f64;
            roofline_seconds(cols * b_col, cols * f_col, rows, devs[r])
        })
        .fold(0.0, f64::max)
}

/// Static no-overlap FFN cuts minimizing workload-weighted relative slowdown
/// between decode (`M = 1`) and prefill (`M = workload.prefill_rows`).
fn compute_static_ffn_cuts(
    devs: &[&DeviceCapability],
    model: &ModelGeometry,
    ideal_by_m: &[(u64, Vec<u64>)],
    workload: WorkloadPrior,
    k_align: u64,
) -> Vec<u64> {
    let p = devs.len();
    if p <= 1 {
        return Vec::new();
    }
    let decode_cuts = &ideal_by_m[0].1;
    let prefill_cuts = &ideal_by_m
        .iter()
        .find(|&&(m, _)| m >= workload.prefill_rows)
        .or_else(|| ideal_by_m.last())
        .expect("non-empty")
        .1;

    let w_dec = workload.decode_weight.max(0.0);
    let w_pre = workload.prefill_weight.max(0.0);
    let w_sum = (w_dec + w_pre).max(1e-12);
    let alpha_dec = w_dec / w_sum;
    let alpha_pre = w_pre / w_sum;

    let t_dec_ideal = ffn_time_for_cuts(devs, model, decode_cuts, 1).max(1e-15);
    let t_pre_ideal =
        ffn_time_for_cuts(devs, model, prefill_cuts, workload.prefill_rows.max(1)).max(1e-15);

    // Coordinate-wise line search over each boundary between its min and max ideal cut.
    let mut best_cuts = Vec::with_capacity(p - 1);
    let mut prev = 0u64;
    for b in 0..(p - 1) {
        let blended = (alpha_dec * decode_cuts[b] as f64 + alpha_pre * prefill_cuts[b] as f64)
            .round() as u64;
        let aligned = align_nearest(blended, k_align, model.ffn_intermediate).max(prev);
        best_cuts.push(aligned);
        prev = aligned;
    }

    // Refine each boundary by evaluating candidate aligned cuts in [min_b, max_b].
    let mut best_obj = alpha_dec * (ffn_time_for_cuts(devs, model, &best_cuts, 1) / t_dec_ideal)
        + alpha_pre
            * (ffn_time_for_cuts(devs, model, &best_cuts, workload.prefill_rows.max(1))
                / t_pre_ideal);

    for b in 0..(p - 1) {
        let lo = decode_cuts[b].min(prefill_cuts[b]);
        let hi = decode_cuts[b].max(prefill_cuts[b]);
        if lo >= hi {
            continue;
        }
        let left_limit = if b == 0 { 0 } else { best_cuts[b - 1] };
        let right_limit = if b + 1 == p - 1 {
            model.ffn_intermediate
        } else {
            best_cuts[b + 1]
        };
        let step = k_align.max(1);
        let mut cand = lo.max(left_limit);
        let mut best_b = best_cuts[b];
        while cand <= hi.min(right_limit) {
            let mut trial = best_cuts.clone();
            trial[b] = cand;
            let obj = alpha_dec * (ffn_time_for_cuts(devs, model, &trial, 1) / t_dec_ideal)
                + alpha_pre
                    * (ffn_time_for_cuts(devs, model, &trial, workload.prefill_rows.max(1))
                        / t_pre_ideal);
            if obj < best_obj - 1e-12 {
                best_obj = obj;
                best_b = cand;
            }
            cand = cand.saturating_add(step);
        }
        best_cuts[b] = best_b;
    }

    best_cuts
}

/// Allocate up to `max_slots` indivisible slots of `slot_bytes` each across
/// concrete ranks, debiting `remaining_spare[r]` in place.
///
/// An indivisible slot can ONLY be placed on a rank `r` with
/// `remaining_spare[r] >= slot_bytes`; spare bytes from different ranks are
/// NEVER summed to fund a single slot.
fn allocate_indivisible_slots(
    remaining_spare: &mut [u64],
    slot_bytes: u64,
    max_slots: u64,
) -> Vec<u64> {
    let p = remaining_spare.len();
    let mut slots = vec![0u64; p];
    if slot_bytes == 0 || max_slots == 0 || p == 0 {
        return slots;
    }

    let total_cap: u64 = remaining_spare
        .iter()
        .map(|&s| s / slot_bytes)
        .fold(0u64, |acc, c| acc.saturating_add(c));
    if total_cap == 0 {
        return slots;
    }

    if total_cap <= max_slots {
        for r in 0..p {
            let take = remaining_spare[r] / slot_bytes;
            slots[r] = take;
            remaining_spare[r] -= take * slot_bytes;
        }
        return slots;
    }

    // Water-filling binary search on target remaining bytes `target_rem`:
    // find the largest `target_rem` such that sum_r floor((rem[r] - target_rem) / slot_bytes) <= max_slots.
    let mut lo = 0u64;
    let mut hi = remaining_spare.iter().copied().max().unwrap_or(0);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let taken: u64 = remaining_spare
            .iter()
            .map(|&s| s.saturating_sub(mid) / slot_bytes)
            .fold(0u64, |acc, c| acc.saturating_add(c));
        if taken > max_slots {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }

    let mut assigned = 0u64;
    for r in 0..p {
        let take = remaining_spare[r].saturating_sub(lo) / slot_bytes;
        slots[r] = take;
        remaining_spare[r] -= take * slot_bytes;
        assigned += take;
    }

    // Distribute the remaining (< p) slots one by one to the rank with the most
    // remaining spare VRAM (breaking ties by lower rank / faster GPU).
    let mut left = max_slots.saturating_sub(assigned);
    while left > 0 {
        let best_rank = (0..p)
            .filter(|&r| remaining_spare[r] >= slot_bytes)
            .max_by(|&a, &b| {
                remaining_spare[a]
                    .cmp(&remaining_spare[b])
                    .then_with(|| b.cmp(&a))
            });
        let Some(r) = best_rank else {
            break;
        };
        slots[r] += 1;
        remaining_spare[r] -= slot_bytes;
        left -= 1;
    }

    slots
}

#[allow(clippy::too_many_arguments)]
fn solve_ffn_with_overlap(
    active_devices: &[usize],
    devs: &[&DeviceCapability],
    model: &ModelGeometry,
    workload: WorkloadPrior,
    k_align: u64,
    ideal_by_m: &[(u64, Vec<u64>)],
    static_cuts: &[u64],
    remaining_spare: &mut [u64],
) -> (FfnPlacement, Vec<SpareVramEntry>) {
    let p = devs.len();
    let total = model.ffn_intermediate;

    if p <= 1 {
        let full = IndexRange::new(0, total);
        let dispatch = DISPATCH_ROW_CLASSES
            .iter()
            .map(|&rows| RowClassDispatch {
                rows,
                cuts: Vec::new(),
                ranges: vec![full],
            })
            .collect();
        return (
            FfnPlacement {
                residency: vec![DeviceFfnResidency {
                    device_index: active_devices[0],
                    exclusive: full,
                    resident: full,
                    overlap_bytes: 0,
                }],
                overlap_columns: 0,
                overlap_fraction: 0.0,
                overlap_vram_bytes: 0,
                dispatch_by_row_class: dispatch,
            },
            Vec::new(),
        );
    }

    let col_bytes_all_layers = model.layers as f64 * model.ffn_column_bytes_per_layer();

    // For each internal boundary b between rank b and rank b+1:
    //   min_b = min_M cut_b*(M), max_b = max_M cut_b*(M).
    // Rank b extends right from static_cuts[b] toward max_b using its spare VRAM.
    // Rank b+1 extends left from static_cuts[b] toward min_b using its spare VRAM.
    let mut left_bounds = static_cuts.to_vec();
    let mut right_bounds = static_cuts.to_vec();
    let mut per_rank_overlap_bytes = vec![0u64; p];

    for b in 0..(p - 1) {
        let min_b = ideal_by_m.iter().map(|(_, c)| c[b]).min().unwrap_or(static_cuts[b]);
        let max_b = ideal_by_m.iter().map(|(_, c)| c[b]).max().unwrap_or(static_cuts[b]);
        let s_b = static_cuts[b];

        // Right extension on rank b (from s_b up to max_b).
        if max_b > s_b && col_bytes_all_layers > 0.0 {
            let want_cols = max_b - s_b;
            let afford_cols = align_down(
                (remaining_spare[b] as f64 / col_bytes_all_layers).floor() as u64,
                k_align,
            );
            let add_cols = want_cols.min(afford_cols);
            if add_cols > 0 {
                let bytes = (add_cols as f64 * col_bytes_all_layers).ceil() as u64;
                if bytes <= remaining_spare[b] {
                    right_bounds[b] = s_b + add_cols;
                    remaining_spare[b] -= bytes;
                    per_rank_overlap_bytes[b] = per_rank_overlap_bytes[b].saturating_add(bytes);
                }
            }
        }

        // Left extension on rank b+1 (from s_b down to min_b).
        if s_b > min_b && col_bytes_all_layers > 0.0 {
            let want_cols = s_b - min_b;
            let afford_cols = align_down(
                (remaining_spare[b + 1] as f64 / col_bytes_all_layers).floor() as u64,
                k_align,
            );
            let add_cols = want_cols.min(afford_cols);
            if add_cols > 0 {
                let bytes = (add_cols as f64 * col_bytes_all_layers).ceil() as u64;
                if bytes <= remaining_spare[b + 1] {
                    left_bounds[b] = s_b - add_cols;
                    remaining_spare[b + 1] -= bytes;
                    per_rank_overlap_bytes[b + 1] =
                        per_rank_overlap_bytes[b + 1].saturating_add(bytes);
                }
            }
        }
    }

    // Build per-rank exclusive and resident ranges.
    let mut residency = Vec::with_capacity(p);
    for r in 0..p {
        let res_start = if r == 0 { 0 } else { left_bounds[r - 1] };
        let res_end = if r == p - 1 { total } else { right_bounds[r] };
        let exc_start = if r == 0 { 0 } else { right_bounds[r - 1] };
        let exc_end = if r == p - 1 { total } else { left_bounds[r] };
        let (exc_start, exc_end) = if exc_start <= exc_end {
            (exc_start, exc_end)
        } else {
            (exc_start, exc_start)
        };
        residency.push(DeviceFfnResidency {
            device_index: active_devices[r],
            exclusive: IndexRange::new(exc_start, exc_end),
            resident: IndexRange::new(res_start, res_end),
            overlap_bytes: per_rank_overlap_bytes[r],
        });
    }

    // Clamp each row class's ideal cuts into the funded [left_bounds, right_bounds] interval.
    let dispatch_by_row_class: Vec<RowClassDispatch> = ideal_by_m
        .iter()
        .map(|(rows, ideal_cuts)| {
            let mut cuts = Vec::with_capacity(p - 1);
            let mut prev = 0u64;
            for b in 0..(p - 1) {
                let clamped = ideal_cuts[b]
                    .clamp(left_bounds[b], right_bounds[b])
                    .max(prev);
                cuts.push(clamped);
                prev = clamped;
            }
            let ranges = cuts_to_ranges(&cuts, total);
            RowClassDispatch {
                rows: *rows,
                cuts,
                ranges,
            }
        })
        .collect();

    let overlap_columns: u64 = (0..(p - 1))
        .map(|b| right_bounds[b].saturating_sub(left_bounds[b]))
        .sum();
    let overlap_vram_bytes: u64 = per_rank_overlap_bytes.iter().sum();
    let overlap_fraction = overlap_columns as f64 / total as f64;

    // Score the FFN overlap band for SpareVramOrder (ΔT / ΔVRAM).
    let mut spare_entries = Vec::new();
    let w_dec = workload.decode_weight.max(0.0);
    let w_pre = workload.prefill_weight.max(0.0);
    let w_sum = (w_dec + w_pre).max(1e-12);
    let norm_dec = w_dec / w_sum;
    let norm_pre = w_pre / w_sum;

    let prefill_rows = workload.prefill_rows.max(1);
    let static_dec_t = ffn_time_for_cuts(devs, model, static_cuts, 1);
    let static_pre_t = ffn_time_for_cuts(devs, model, static_cuts, prefill_rows);

    let funded_dec_cuts = &dispatch_by_row_class[0].cuts;
    let funded_pre_cuts = &dispatch_by_row_class
        .iter()
        .find(|d| d.rows >= prefill_rows)
        .or_else(|| dispatch_by_row_class.last())
        .expect("non-empty")
        .cuts;

    let ideal_overlap_cols: u64 = (0..(p - 1))
        .map(|b| {
            let min_b = ideal_by_m.iter().map(|(_, c)| c[b]).min().unwrap_or(static_cuts[b]);
            let max_b = ideal_by_m.iter().map(|(_, c)| c[b]).max().unwrap_or(static_cuts[b]);
            max_b.saturating_sub(min_b)
        })
        .sum();

    if overlap_vram_bytes > 0 {
        let overlap_dec_t = ffn_time_for_cuts(devs, model, funded_dec_cuts, 1);
        let overlap_pre_t = ffn_time_for_cuts(devs, model, funded_pre_cuts, prefill_rows);
        let saved = norm_dec * (static_dec_t - overlap_dec_t).max(0.0)
            + norm_pre * (static_pre_t - overlap_pre_t).max(0.0);
        let per_rank_bytes: Vec<(usize, u64)> = per_rank_overlap_bytes
            .iter()
            .enumerate()
            .filter_map(|(r, &b)| (b > 0).then_some((r, b)))
            .collect();
        spare_entries.push(SpareVramEntry::funded(
            SpareVramKind::FfnOverlapBand,
            per_rank_bytes,
            saved,
        ));
    } else if ideal_overlap_cols > 0 && col_bytes_all_layers > 0.0 {
        // Record the unfunded FFN overlap candidate so callers can inspect its marginal value.
        let ideal_dec_cuts = &ideal_by_m[0].1;
        let ideal_pre_cuts = &ideal_by_m
            .iter()
            .find(|&&(m, _)| m >= prefill_rows)
            .or_else(|| ideal_by_m.last())
            .expect("non-empty")
            .1;
        let ideal_dec_t = ffn_time_for_cuts(devs, model, ideal_dec_cuts, 1);
        let ideal_pre_t = ffn_time_for_cuts(devs, model, ideal_pre_cuts, prefill_rows);
        let saved = norm_dec * (static_dec_t - ideal_dec_t).max(0.0)
            + norm_pre * (static_pre_t - ideal_pre_t).max(0.0);
        let ideal_bytes = (ideal_overlap_cols as f64 * col_bytes_all_layers).ceil() as u64;
        if saved > 0.0 && ideal_bytes > 0 {
            spare_entries.push(SpareVramEntry::unfunded(
                SpareVramKind::FfnOverlapBand,
                ideal_bytes,
                saved,
            ));
        }
    }

    (
        FfnPlacement {
            residency,
            overlap_columns,
            overlap_fraction,
            overlap_vram_bytes,
            dispatch_by_row_class,
        },
        spare_entries,
    )
}

fn solve_attention(
    devs: &[&DeviceCapability],
    model: &ModelGeometry,
    target_kv_budget_bytes: u64,
    non_attn_weight_bytes: &[u64],
) -> (AttentionPlacement, Vec<u64>) {
    let p = devs.len();
    let hd = model.effective_head_dim() as f64;
    let h = model.hidden as f64;
    let q_head_weight_bytes =
        model.layers as f64 * 2.0 * h * hd * model.weight_bytes_per_elem;
    let kv_head_weight_bytes =
        model.layers as f64 * 2.0 * h * hd * model.weight_bytes_per_elem;

    if p == 1 {
        let attn_bytes = model.total_attention_bytes();
        return (
            AttentionPlacement {
                kv_replicated: false,
                kv_head_ranges: vec![IndexRange::new(0, model.kv_heads)],
                q_head_ranges: vec![IndexRange::new(0, model.q_heads)],
                kv_bytes_per_device: vec![target_kv_budget_bytes],
                shifted_for_vram: false,
                decode_kv_replica_range: None,
            },
            vec![attn_bytes],
        );
    }

    let sum_bw: f64 = devs.iter().map(|d| d.bandwidth_bytes_per_sec).sum();

    // Case 1: kv_heads < P -> replicate tiny KV latent on every active GPU,
    // split Q heads by bandwidth (or replicate if q_heads < P).
    if (model.kv_heads as usize) < p {
        let kv_head_ranges = vec![IndexRange::new(0, model.kv_heads); p];
        let kv_bytes_per_device = vec![target_kv_budget_bytes; p];
        let q_counts = if (model.q_heads as usize) >= p {
            allocate_whole_counts(model.q_heads, devs, sum_bw)
        } else {
            vec![model.q_heads; p]
        };
        let q_head_ranges = if (model.q_heads as usize) >= p {
            counts_to_ranges(&q_counts)
        } else {
            vec![IndexRange::new(0, model.q_heads); p]
        };
        let attn_bytes: Vec<u64> = (0..p)
            .map(|r| {
                (q_head_ranges[r].len() as f64 * q_head_weight_bytes
                    + model.kv_heads as f64 * kv_head_weight_bytes)
                    .ceil() as u64
            })
            .collect();
        return (
            AttentionPlacement {
                kv_replicated: true,
                kv_head_ranges,
                q_head_ranges,
                kv_bytes_per_device,
                shifted_for_vram: false,
                decode_kv_replica_range: None,
            },
            attn_bytes,
        );
    }

    // Case 2: kv_heads >= P -> whole KV-head splits weighted by bandwidth, then
    // shift whole KV heads away from any VRAM-bound device toward the device
    // with the most remaining KV headroom.
    let gqa_ratio = (model.q_heads / model.kv_heads).max(1);
    let mut kv_counts = allocate_whole_counts(model.kv_heads, devs, sum_bw);
    let kv_bytes_per_head = target_kv_budget_bytes as f64 / model.kv_heads as f64;
    let weight_bytes_per_kv_group =
        gqa_ratio as f64 * q_head_weight_bytes + kv_head_weight_bytes;

    let headroom = |r: usize, heads: u64| -> i128 {
        let attn_w = (heads as f64 * weight_bytes_per_kv_group).ceil() as u64;
        let kv_b = (heads as f64 * kv_bytes_per_head).ceil() as u64;
        let used = non_attn_weight_bytes[r]
            .saturating_add(attn_w)
            .saturating_add(kv_b);
        devs[r].vram_available_bytes as i128 - used as i128
    };

    let mut shifted_for_vram = false;
    // Iteratively shift 1 KV head at a time from the most over-budget device to
    // the device with the highest positive headroom.
    for _ in 0..model.kv_heads {
        let over = (0..p)
            .filter(|&r| kv_counts[r] > 1 && headroom(r, kv_counts[r]) < 0)
            .min_by_key(|&r| headroom(r, kv_counts[r]));
        let Some(src) = over else {
            break;
        };
        let dst = (0..p)
            .filter(|&r| r != src)
            .max_by_key(|&r| headroom(r, kv_counts[r] + 1));
        let Some(dst) = dst else {
            break;
        };
        if headroom(dst, kv_counts[dst] + 1) <= headroom(src, kv_counts[src]) {
            break;
        }
        kv_counts[src] -= 1;
        kv_counts[dst] += 1;
        shifted_for_vram = true;
    }

    let kv_head_ranges = counts_to_ranges(&kv_counts);
    let q_counts: Vec<u64> = kv_counts.iter().map(|&k| k * gqa_ratio).collect();
    let q_head_ranges = counts_to_ranges(&q_counts);
    let kv_bytes_per_device: Vec<u64> = kv_counts
        .iter()
        .map(|&k| (k as f64 * kv_bytes_per_head).round() as u64)
        .collect();
    let attn_bytes: Vec<u64> = kv_counts
        .iter()
        .map(|&k| (k as f64 * weight_bytes_per_kv_group).ceil() as u64)
        .collect();

    (
        AttentionPlacement {
            kv_replicated: false,
            kv_head_ranges,
            q_head_ranges,
            kv_bytes_per_device,
            shifted_for_vram,
            decode_kv_replica_range: None,
        },
        attn_bytes,
    )
}

fn allocate_whole_counts(total: u64, devs: &[&DeviceCapability], sum_bw: f64) -> Vec<u64> {
    let p = devs.len();
    let mut counts = vec![1u64; p];
    let remaining = total.saturating_sub(p as u64);
    if remaining == 0 {
        return counts;
    }
    let ideals: Vec<f64> = devs
        .iter()
        .map(|d| (d.bandwidth_bytes_per_sec / sum_bw) * total as f64)
        .collect();
    let mut assigned = p as u64;
    for r in 0..p {
        let extra = (ideals[r].floor() as u64).saturating_sub(1);
        let add = extra.min(total.saturating_sub(assigned));
        counts[r] += add;
        assigned += add;
    }
    while assigned < total {
        let best = (0..p)
            .max_by(|&a, &b| {
                let rem_a = ideals[a] - counts[a] as f64;
                let rem_b = ideals[b] - counts[b] as f64;
                rem_a.total_cmp(&rem_b)
            })
            .expect("non-empty");
        counts[best] += 1;
        assigned += 1;
    }
    counts
}

fn counts_to_ranges(counts: &[u64]) -> Vec<IndexRange> {
    let mut start = 0u64;
    let mut out = Vec::with_capacity(counts.len());
    for &c in counts {
        let end = start + c;
        out.push(IndexRange::new(start, end));
        start = end;
    }
    out
}

fn solve_vocab(devs: &[&DeviceCapability], model: &ModelGeometry) -> VocabPlacement {
    let p = devs.len();
    let alignment = lcm(VOCAB_BITMASK_ALIGN, model.k_align.max(1));
    if p <= 1 {
        return VocabPlacement {
            alignment,
            ranges: vec![IndexRange::new(0, model.vocab)],
        };
    }
    let sum_bw: f64 = devs.iter().map(|d| d.bandwidth_bytes_per_sec).sum();
    let mut cuts = Vec::with_capacity(p - 1);
    let mut cum = 0.0;
    let mut prev = 0u64;
    for d in devs.iter().take(p - 1) {
        cum += d.bandwidth_bytes_per_sec / sum_bw;
        let raw = (cum * model.vocab as f64).round() as u64;
        let aligned = align_nearest(raw, alignment, model.vocab).max(prev);
        cuts.push(aligned);
        prev = aligned;
    }
    VocabPlacement {
        alignment,
        ranges: cuts_to_ranges(&cuts, model.vocab),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn rtx_3090(vram_gib: u64) -> DeviceCapability {
        DeviceCapability::measured(936e9, 142e12, vram_gib * GIB, 10e-6)
    }

    fn rtx_5090(vram_gib: u64) -> DeviceCapability {
        DeviceCapability::measured(1792e9, 419e12, vram_gib * GIB, 10e-6)
    }

    fn host_staged_link() -> LinkCurve {
        // Two-regime curve matching 2x RTX 5090 measurements:
        // <= 128 KiB mapped staging (10 us, 12 GB/s) vs > 128 KiB async DMA (25 us, 24.7 GB/s).
        LinkCurve::two_regime(
            InterconnectKind::HostStaged,
            LINK_REGIME_CROSSOVER_BYTES,
            LinkRegime::new(10e-6, 12e9),
            LinkRegime::new(25e-6, 24.69e9),
            15e-6,
        )
    }

    /// `P = 1` degenerate case: zero overlap, zero exposed submit overhead,
    /// zero AllReduces, full ranges on device 0.
    #[test]
    fn single_device_exact_parity() {
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        let plan = solve_placement(&PlacementInput::single_device(
            rtx_5090(32),
            model.clone(),
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("single-GPU placement should be feasible");

        assert!(plan.is_single_device());
        assert_eq!(plan.active_devices, vec![0]);
        assert_eq!(plan.decode_active_devices, vec![0]);
        assert_eq!(plan.prefill_active_devices, vec![0]);
        assert_eq!(plan.exposed_submit_overhead_seconds, 0.0);
        assert_eq!(plan.decode_exposed_submit_overhead_seconds(), 0.0);
        assert_eq!(plan.verify_exposed_submit_overhead_seconds(), 0.0);
        assert_eq!(plan.sublayers.ffn.overlap_columns, 0);
        assert_eq!(plan.sublayers.ffn.overlap_fraction, 0.0);
        assert_eq!(plan.sublayers.ffn.overlap_vram_bytes, 0);
        assert_eq!(
            plan.sublayers.ffn.residency[0].resident,
            IndexRange::new(0, model.ffn_intermediate)
        );
        assert_eq!(
            plan.sublayers.attention.kv_head_ranges,
            vec![IndexRange::new(0, model.kv_heads)]
        );
        assert_eq!(
            plan.sublayers.vocab.ranges,
            vec![IndexRange::new(0, model.vocab)]
        );
        assert_eq!(plan.break_even.decode_comm_seconds, 0.0);
        assert_eq!(plan.break_even.prefill_comm_seconds, 0.0);
    }

    /// Symmetric 2x RTX 5090 on a 32B-class model: 50/50 split, 0% FFN overlap,
    /// constant cuts across all row classes, vocab aligned to lcm(32, 256) = 256.
    #[test]
    fn symmetric_two_gpu_fifty_fifty_zero_overlap() {
        let model = ModelGeometry::dense(5120, 27648, 8, 40, 64, 151936, 0.5625, 256);
        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("2x 5090 placement should be feasible");

        assert_eq!(plan.active_devices.len(), 2);
        assert_eq!(plan.decode_active_devices.len(), 2);
        assert_eq!(plan.sublayers.ffn.overlap_columns, 0);
        assert_eq!(plan.sublayers.ffn.overlap_fraction, 0.0);
        assert_eq!(plan.sublayers.ffn.overlap_vram_bytes, 0);

        let mid = model.ffn_intermediate / 2;
        for d in &plan.sublayers.ffn.dispatch_by_row_class {
            assert_eq!(d.cuts, vec![mid]);
            assert_eq!(d.ranges[0], IndexRange::new(0, mid));
            assert_eq!(d.ranges[1], IndexRange::new(mid, model.ffn_intermediate));
        }

        // KV heads 50/50 (4 + 4).
        assert!(!plan.sublayers.attention.kv_replicated);
        assert_eq!(plan.sublayers.attention.kv_head_ranges[0].len(), 4);
        assert_eq!(plan.sublayers.attention.kv_head_ranges[1].len(), 4);

        // Vocab split aligned to both 32 and k_align (256).
        assert_eq!(plan.sublayers.vocab.alignment, 256);
        let vocab_cut = plan.sublayers.vocab.ranges[0].end;
        assert_eq!(vocab_cut % 32, 0);
        assert_eq!(vocab_cut % 256, 0);
        assert_eq!(plan.sublayers.vocab.ranges[1].start, vocab_cut);
        assert_eq!(plan.sublayers.vocab.ranges[1].end, model.vocab);
    }

    /// Asymmetric RTX 3090 + RTX 5090:
    /// - Rank 0 = 5090, Rank 1 = 3090
    /// - Decode (M=1) dispatches ~66/34, Prefill (M=2048) dispatches ~75/25 via ~9% FFN overlap
    /// - Every dispatched range is contained in its device's resident range
    /// - Tight VRAM shrinks FFN overlap smoothly down to 0%
    /// - Binding VRAM on the faster GPU shifts whole KV heads to the GPU with headroom.
    #[test]
    fn asymmetric_3090_plus_5090_overlap_kv_shift_and_tight_vram_zero_overlap() {
        // ~20 GB Q4_K 32B-class model so both GPUs have generous spare VRAM for overlap.
        let model = ModelGeometry::dense(5120, 24576, 8, 40, 56, 151936, 0.5625, 256);
        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_3090(24), rtx_5090(32)],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("3090+5090 placement should be feasible");

        // Ordered by descending speed: 5090 (index 1) first, 3090 (index 0) second.
        assert_eq!(plan.active_devices, vec![1, 0]);
        assert_eq!(plan.rank0_device(), 1);

        let ffn = &plan.sublayers.ffn;
        let dec = ffn.dispatch_for_rows(1);
        let pre = ffn.dispatch_for_rows(2048);

        let dec_share_5090 = dec.ranges[0].len() as f64 / model.ffn_intermediate as f64;
        let pre_share_5090 = pre.ranges[0].len() as f64 / model.ffn_intermediate as f64;

        // 5090 decode share ~65.7% (34/66), prefill share ~74.7% (25/75), overlap ~9%.
        assert!(
            (dec_share_5090 - 0.657).abs() < 0.02,
            "expected ~66% 5090 decode share, got {:.3}",
            dec_share_5090
        );
        assert!(
            (pre_share_5090 - 0.747).abs() < 0.02,
            "expected ~75% 5090 prefill share, got {:.3}",
            pre_share_5090
        );
        assert!(
            (ffn.overlap_fraction - 0.09).abs() < 0.02,
            "expected ~9% FFN overlap, got {:.3}",
            ffn.overlap_fraction
        );

        // Invariant: every row class dispatches strictly within resident ranges and partitions [0, N].
        for d in &ffn.dispatch_by_row_class {
            assert_eq!(d.ranges[0].start, 0);
            assert_eq!(d.ranges[0].end, d.ranges[1].start);
            assert_eq!(d.ranges[1].end, model.ffn_intermediate);
            assert!(ffn.residency[0].resident.contains_range(d.ranges[0]));
            assert!(ffn.residency[1].resident.contains_range(d.ranges[1]));
            assert_eq!(d.cuts[0] % model.k_align, 0);
        }

        // Tight VRAM: shrink available VRAM to exact mandatory unique weights + KV.
        let tight_5090 = DeviceCapability {
            vram_available_bytes: plan.device_weight_bytes[0] + plan.device_kv_bytes[0],
            ..rtx_5090(32)
        };
        let tight_3090 = DeviceCapability {
            vram_available_bytes: plan.device_weight_bytes[1] + plan.device_kv_bytes[1],
            ..rtx_3090(24)
        };
        let tight_plan = solve_placement(&PlacementInput::two_device(
            [tight_3090, tight_5090],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("exact-fit tight VRAM placement should be feasible");
        assert_eq!(
            tight_plan.sublayers.ffn.overlap_columns, 0,
            "tight VRAM must shrink FFN overlap smoothly to 0%"
        );
        assert_eq!(tight_plan.sublayers.ffn.overlap_fraction, 0.0);

        // KV headroom shift: faster GPU (5090) has tighter VRAM while slower GPU (3090)
        // has abundant VRAM -> shifts whole KV heads from 5090 to 3090.
        let kv_shift_plan = solve_placement(&PlacementInput::two_device(
            [rtx_3090(32), rtx_5090(18)],
            host_staged_link(),
            model.clone(),
            16 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("KV-shifted placement should be feasible");
        assert!(kv_shift_plan.sublayers.attention.shifted_for_vram);
        assert!(
            kv_shift_plan.sublayers.attention.kv_head_ranges[1].len()
                > plan.sublayers.attention.kv_head_ranges[1].len(),
            "slower GPU with more VRAM headroom should receive shifted KV heads"
        );
    }

    /// Tiny KV latent (`kv_heads < P`) replicates KV across all active GPUs.
    #[test]
    fn replicates_tiny_kv_latent_when_kv_heads_less_than_devices() {
        let model = ModelGeometry::dense(4096, 14336, 1, 32, 48, 128256, 0.5625, 256);
        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            host_staged_link(),
            model,
            2 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("replicated tiny KV placement should be feasible");
        assert_eq!(plan.active_devices.len(), 2);
        assert!(plan.sublayers.attention.kv_replicated);
        assert_eq!(
            plan.sublayers.attention.kv_head_ranges,
            vec![IndexRange::new(0, 1), IndexRange::new(0, 1)]
        );
        assert_eq!(plan.sublayers.attention.q_head_ranges[0].len(), 16);
        assert_eq!(plan.sublayers.attention.q_head_ranges[1].len(), 16);
    }

    /// Small 8B Q4 model on 2x RTX 5090 with realistic HostStaged latency:
    /// - Decode (M=1): `2L * t_ar + submit_overhead` exceeds bandwidth gain -> 1-GPU decode (0 ARs)
    /// - Prefill (M=2048): 100%-overlap fits -> 2-GPU prefill wins cleanly!
    /// - Also verifies two-regime `LinkCurve::seconds` on each side of `128 KiB`.
    #[test]
    fn small_8b_break_even_chooses_single_gpu_decode_and_multi_gpu_prefill() {
        // 8B-class Q4_K (~4.5 GB weights), 32 layers = 64 AllReduces.
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        // Decode regime (<= 128 KiB): 22 us/AR -> 64 * 22 us = 1.41 ms > 1.25 ms BW gain on 2x 5090.
        // Prefill regime (> 128 KiB): 25 us + payload / 24.69 GB/s.
        let link = LinkCurve::two_regime(
            InterconnectKind::HostStaged,
            LINK_REGIME_CROSSOVER_BYTES,
            LinkRegime::new(22e-6, 12e9),
            LinkRegime::new(25e-6, 24.69e9),
            20e-6,
        );

        // Verify two-regime crossover pricing: M=1 (8 KiB <= 128 KiB) uses decode_regime;
        // M=2048 (16 MiB > 128 KiB) uses prefill_regime.
        let ar_m1 = link.allreduce_rows_seconds(1, model.hidden, model.activation_bytes_per_elem);
        let ar_m2048 =
            link.allreduce_rows_seconds(2048, model.hidden, model.activation_bytes_per_elem);
        assert!((ar_m1 - (22e-6 + 8192.0 / 12e9)).abs() < 1e-12);
        assert!((ar_m2048 - (25e-6 + (2048.0 * 8192.0) / 24.69e9)).abs() < 1e-12);

        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            link,
            model.clone(),
            2 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("8B on 2x 5090 should be feasible");

        assert!(plan.break_even.single_gpu_fits);
        assert!(plan.break_even.full_model_overlap_fits);
        assert!(
            !plan.break_even.prefer_multi_gpu_decode,
            "8B decode comm ({:.3} ms) + submit should beat 2-GPU BW gain",
            plan.break_even.decode_comm_seconds * 1e3
        );
        assert!(plan.break_even.prefer_multi_gpu_prefill);
        assert_eq!(plan.decode_active_devices.len(), 1);
        assert_eq!(plan.prefill_active_devices.len(), 2);
        assert!(plan.full_model_overlap_funded);
        // Rank 0 must actually materialize 100% of weights + 100% of KV to drop peer on decode.
        assert_eq!(
            plan.device_weight_bytes[0] + plan.device_overlap_bytes[0],
            model.total_weight_bytes()
        );
        assert_eq!(plan.device_kv_bytes[0], 2 * GIB);
        assert_eq!(plan.decode_exposed_submit_overhead_seconds(), 0.0);
    }

    /// Infeasible model returns `Err(PlacementError::Infeasible)` rather than
    /// silently returning a zero-spare plan.
    #[test]
    fn infeasible_model_returns_err_instead_of_silent_zero_spare_plan() {
        // ~40 GB Q4_K 70B-class model + 4 GiB KV cannot fit on 2x 12 GiB GPUs.
        let model = ModelGeometry::dense(8192, 28672, 8, 64, 80, 128256, 0.5625, 256);
        let err = solve_placement(&PlacementInput::two_device(
            [rtx_5090(12), rtx_5090(12)],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect_err("model exceeding all devices must return Err(Infeasible)");

        assert_eq!(
            err,
            PlacementError::Infeasible {
                model_weight_bytes: model.total_weight_bytes(),
                target_kv_budget_bytes: 4 * GIB,
                candidates_evaluated: 3, // 2 singletons + 1 measured pair
            }
        );
    }

    /// Rank-local VRAM deficit on one GPU rejects that split/candidate instead
    /// of saturating spare VRAM to 0, even when aggregate VRAM exceeds total need.
    #[test]
    fn rank_local_vram_deficit_rejects_candidate_instead_of_saturating() {
        // ~15 GB Q4_K model + 4 GiB KV (~19 GB total).
        // Aggregate VRAM = 9 + 12 = 21 GiB > 19 GB, so an aggregate check alone
        // would think it fits. Neither singleton fits (9 < 19, 12 < 19), and even
        // after KV-head shifting the speed-weighted 2-GPU split assigns rank 0 (5090)
        // ~10.4 GB > 9 GiB -> must reject the 2-GPU candidate instead of saturating!
        let model = ModelGeometry::dense(5120, 24576, 8, 40, 56, 151936, 0.5625, 256);
        assert!(
            model.total_weight_bytes() + 4 * GIB < 21 * GIB,
            "aggregate VRAM must exceed total need to test rank-local rejection"
        );
        let err = solve_placement(&PlacementInput::two_device(
            [rtx_3090(12), rtx_5090(9)],
            host_staged_link(),
            model,
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect_err("rank-local VRAM overflow on rank 0 must reject the 2-GPU candidate");

        assert!(matches!(err, PlacementError::Infeasible { .. }));
    }

    /// A slower singleton with larger VRAM is selected when the fastest singleton
    /// (and any multi-device split involving it) cannot fit.
    #[test]
    fn slower_singleton_with_larger_vram_selected_when_fastest_cannot_fit() {
        // ~20 GB model + 4 GiB KV (~24 GB):
        // - Device 0: fast 5090 with only 8 GiB VRAM (cannot fit alone OR as rank 0 of pair)
        // - Device 1: slower 3090 with 32 GiB VRAM (fits alone!)
        let model = ModelGeometry::dense(5120, 24576, 8, 40, 56, 151936, 0.5625, 256);
        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(8), rtx_3090(32)],
            host_staged_link(),
            model,
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("slower 32 GiB singleton should be feasible and selected");

        assert!(plan.is_single_device());
        assert_eq!(plan.active_devices, vec![1]);
        assert_eq!(plan.decode_active_devices, vec![1]);
        assert_eq!(plan.prefill_active_devices, vec![1]);
        assert_eq!(plan.exposed_submit_overhead_seconds, 0.0);
    }

    /// An unmeasured 3-rank group is NEVER evaluated or priced using a 2-rank curve.
    #[test]
    fn unmeasured_three_rank_group_is_not_priced_with_two_rank_curve() {
        // ~35 GB model + 4 GiB KV (~39 GB) on 3x 16 GiB 5090s:
        // - No singleton fits (16 GiB < 39 GB)
        // - No 2-GPU group fits (32 GiB < 39 GB)
        // - Only [0, 1, 2] fits (48 GiB >= 39 GB), but only [0, 1] has a measured LinkCurve!
        let model = ModelGeometry::dense(6144, 32768, 8, 48, 80, 151936, 0.5625, 256);
        let mut group_links = BTreeMap::new();
        group_links.insert(vec![0, 1], host_staged_link());

        let err = solve_placement(&PlacementInput {
            devices: vec![rtx_5090(16), rtx_5090(16), rtx_5090(16)],
            group_links: group_links.clone(),
            model: model.clone(),
            target_kv_budget_bytes: 4 * GIB,
            workload: WorkloadPrior::default(),
        })
        .expect_err("unmeasured 3-rank group must NOT be priced with a 2-rank curve");

        assert_eq!(
            err,
            PlacementError::Infeasible {
                model_weight_bytes: model.total_weight_bytes(),
                target_kv_budget_bytes: 4 * GIB,
                candidates_evaluated: 4, // 3 singletons + 1 measured 2-rank group
            }
        );

        // Once [0, 1, 2] has its own measured curve, the 3-rank placement succeeds.
        group_links.insert(vec![0, 1, 2], host_staged_link());
        let plan = solve_placement(&PlacementInput {
            devices: vec![rtx_5090(16), rtx_5090(16), rtx_5090(16)],
            group_links,
            model,
            target_kv_budget_bytes: 4 * GIB,
            workload: WorkloadPrior::default(),
        })
        .expect("measured 3-rank group should succeed");
        assert_eq!(plan.active_devices, vec![0, 1, 2]);
    }

    /// Sharded prefill with zero replication slack MUST keep
    /// `decode_active_devices == active_devices` (cannot drop peers whose weights
    /// or KV are needed for decode), even when `!prefer_multi_gpu_decode`.
    #[test]
    fn sharded_prefill_with_zero_replication_slack_keeps_all_decode_peers() {
        // 8B-class Q4_K (~4.5 GB weights) + 2 GiB KV:
        // - Decode regime has high per-AR latency (22 us) -> `!prefer_multi_gpu_decode`
        // - Prefill regime has high link bandwidth (200 GB/s) -> sharded TP prefill
        //   strictly beats 1-GPU prefill, so prefill-heavy workload selects 2 GPUs.
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        let link = LinkCurve::two_regime(
            InterconnectKind::NvLink,
            LINK_REGIME_CROSSOVER_BYTES,
            LinkRegime::new(22e-6, 12e9),
            LinkRegime::new(25e-6, 200e9),
            20e-6,
        );
        let prefill_heavy = WorkloadPrior {
            decode_weight: 0.1,
            prefill_weight: 0.9,
            prefill_rows: 2048,
        };

        // First compute exact per-rank mandatory bytes on 2x 5090 (with room on both).
        let roomy = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            link,
            model.clone(),
            2 * GIB,
            prefill_heavy,
        ))
        .expect("roomy 2x 5090 should be feasible");

        // Case A: GPU 0 has enough VRAM for the whole model + KV (so `single_gpu_fits == true`),
        // while GPU 1 has ONLY exact mandatory shard + KV bytes (zero replication slack,
        // so `full_model_overlap_funded == false`).
        let gpu0_fits_alone = DeviceCapability {
            vram_available_bytes: model.total_weight_bytes() + 2 * GIB + 512 * 1024 * 1024,
            ..rtx_5090(32)
        };
        let gpu1_zero_slack = DeviceCapability {
            vram_available_bytes: roomy.device_weight_bytes[1] + roomy.device_kv_bytes[1],
            ..rtx_5090(32)
        };
        let sharded_plan = solve_placement(&PlacementInput::two_device(
            [gpu0_fits_alone, gpu1_zero_slack],
            link,
            model.clone(),
            2 * GIB,
            prefill_heavy,
        ))
        .expect("sharded 2-GPU plan should be feasible");

        assert_eq!(sharded_plan.active_devices.len(), 2);
        assert!(sharded_plan.break_even.single_gpu_fits);
        assert!(!sharded_plan.break_even.prefer_multi_gpu_decode);
        assert!(!sharded_plan.full_model_overlap_funded);
        assert_eq!(
            sharded_plan.decode_active_devices,
            sharded_plan.active_devices,
            "cannot drop peer rank when weights/KV are sharded with zero replication slack"
        );
        assert_eq!(
            sharded_plan.decode_exposed_submit_overhead_seconds(),
            link.exposed_submit_overhead_seconds
        );

        // Case B: Full weights fit on both GPUs (`full_model_overlap_funded == true`),
        // but rank 0 only has VRAM for full weights + HALF KV (not 100% KV) ->
        // still CANNOT drop peer rank on decode!
        let gpu_weights_plus_half_kv = DeviceCapability {
            vram_available_bytes: model.total_weight_bytes() + GIB + 64 * 1024 * 1024,
            ..rtx_5090(32)
        };
        let partial_kv_plan = solve_placement(&PlacementInput::two_device(
            [gpu_weights_plus_half_kv.clone(), gpu_weights_plus_half_kv],
            link,
            model,
            2 * GIB,
            prefill_heavy,
        ))
        .expect("replicated-weights / sharded-KV plan should be feasible");

        assert_eq!(partial_kv_plan.active_devices.len(), 2);
        assert!(partial_kv_plan.full_model_overlap_funded);
        assert_eq!(
            partial_kv_plan.decode_active_devices,
            partial_kv_plan.active_devices,
            "cannot drop peer rank when prompt KV is still sharded across peers"
        );
    }

    /// Unified `SpareVramOrder` ranks Tier-0 unique slots, hot-expert overlap,
    /// FFN overlap, and 100% small-model overlap by `ΔT / ΔVRAM` and evicts
    /// lowest-value overlap first without touching unique weights or KV.
    #[test]
    fn spare_vram_order_ranks_by_marginal_value_and_evicts_lowest_overlap_first() {
        let mut order = SpareVramOrder::new(vec![
            SpareVramEntry::funded(
                SpareVramKind::UniqueExpertSlot,
                vec![(0, 8 * 1024 * 1024)],
                500e-6,
            ),
            SpareVramEntry::funded(
                SpareVramKind::FfnOverlapBand,
                vec![(0, 256 * 1024 * 1024), (1, 256 * 1024 * 1024)],
                400e-6,
            ),
            SpareVramEntry::funded(
                SpareVramKind::HotExpertOverlap,
                vec![(0, 32 * 1024 * 1024), (1, 32 * 1024 * 1024)],
                200e-6,
            ),
            SpareVramEntry::funded(
                SpareVramKind::FullModelOverlap,
                vec![(0, 2 * GIB), (1, 2 * GIB)],
                100e-6,
            ),
        ]);

        // Highest ΔT/ΔVRAM first: UniqueExpertSlot > HotExpertOverlap > FfnOverlapBand > FullModelOverlap.
        let kinds: Vec<SpareVramKind> = order.entries().iter().map(|e| e.kind).collect();
        assert_eq!(
            kinds,
            vec![
                SpareVramKind::UniqueExpertSlot,
                SpareVramKind::HotExpertOverlap,
                SpareVramKind::FfnOverlapBand,
                SpareVramKind::FullModelOverlap,
            ]
        );

        // Eviction pops lowest-value overlap first.
        let evict_kinds: Vec<SpareVramKind> = order.eviction_order().map(|e| e.kind).collect();
        assert_eq!(
            evict_kinds,
            vec![
                SpareVramKind::FullModelOverlap,
                SpareVramKind::FfnOverlapBand,
                SpareVramKind::HotExpertOverlap,
                SpareVramKind::UniqueExpertSlot,
            ]
        );

        // Reclaiming 4.5 GiB evicts FullModelOverlap + FfnOverlapBand while keeping
        // HotExpertOverlap and UniqueExpertSlot funded.
        let evicted = order.evict_to_reclaim(4 * GIB + 256 * 1024 * 1024);
        assert_eq!(evicted.len(), 2);
        assert_eq!(evicted[0].kind, SpareVramKind::FullModelOverlap);
        assert_eq!(evicted[0].per_rank_bytes, vec![(0, 2 * GIB), (1, 2 * GIB)]);
        assert_eq!(evicted[1].kind, SpareVramKind::FfnOverlapBand);
        assert_eq!(
            evicted[1].per_rank_bytes,
            vec![(0, 256 * 1024 * 1024), (1, 256 * 1024 * 1024)]
        );

        let still_funded: Vec<SpareVramKind> = order.funded_entries().map(|e| e.kind).collect();
        assert_eq!(
            still_funded,
            vec![
                SpareVramKind::UniqueExpertSlot,
                SpareVramKind::HotExpertOverlap,
            ]
        );
    }

    /// An indivisible 10 MiB expert slot MUST NOT be funded when 2 ranks only
    /// have 6 MiB spare each (6 + 6 = 12 MiB summed, but neither rank can fit 10 MiB).
    #[test]
    fn indivisible_expert_slot_refused_when_only_summed_spare_fits() {
        const MIB: u64 = 1024 * 1024;
        // 70B-class model that requires 2 GPUs (cannot fit on 1 GPU).
        let mut model = ModelGeometry::dense(8192, 28672, 8, 64, 80, 128256, 0.5625, 256);
        model.moe = Some(MoeGeometry {
            routed_experts: 64,
            selected_experts: 2,
            expert_bytes: 10 * MIB,
            candidate_unique_slots: 1,
            unique_slot_seconds_saved: 500e-6,
            hot_overlap_experts: 1,
            hot_overlap_seconds_saved: 200e-6,
        });

        // First compute exact mandatory bytes per rank on roomy 2x 32 GiB GPUs.
        let baseline = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("baseline 2x 32 GiB should be feasible");
        assert_eq!(baseline.active_devices.len(), 2);

        // Give each rank EXACTLY 6 MiB of spare VRAM above its mandatory weights + KV.
        let gpu0 = DeviceCapability {
            vram_available_bytes: baseline.device_weight_bytes[0]
                + baseline.device_kv_bytes[0]
                + 6 * MIB,
            ..rtx_5090(32)
        };
        let gpu1 = DeviceCapability {
            vram_available_bytes: baseline.device_weight_bytes[1]
                + baseline.device_kv_bytes[1]
                + 6 * MIB,
            ..rtx_5090(32)
        };

        let plan = solve_placement(&PlacementInput::two_device(
            [gpu0, gpu1],
            host_staged_link(),
            model,
            4 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("tight 2-GPU plan should be feasible");

        assert_eq!(plan.active_devices.len(), 2);
        let unique_entries: Vec<&SpareVramEntry> = plan
            .spare_vram
            .entries()
            .iter()
            .filter(|e| e.kind == SpareVramKind::UniqueExpertSlot)
            .collect();
        assert_eq!(unique_entries.len(), 1);
        assert!(
            !unique_entries[0].funded,
            "10 MiB indivisible expert slot MUST NOT be funded from 6 MiB + 6 MiB across ranks"
        );
        assert!(unique_entries[0].per_rank_bytes.is_empty());

        let hot_entries: Vec<&SpareVramEntry> = plan
            .spare_vram
            .entries()
            .iter()
            .filter(|e| e.kind == SpareVramKind::HotExpertOverlap)
            .collect();
        assert_eq!(hot_entries.len(), 1);
        assert!(
            !hot_entries[0].funded,
            "10 MiB indivisible hot-expert shadow slot MUST NOT be funded from 6 MiB + 6 MiB"
        );
        assert!(hot_entries[0].per_rank_bytes.is_empty());
        assert_eq!(plan.spare_vram.funded_bytes(), 0);
    }

    /// `FullModelOverlap` checks `remaining_spare` (NEVER pre-debit spare), so it
    /// CANNOT double-spend bytes already debited by funded MoE entries.
    #[test]
    fn full_model_overlap_cannot_double_spend_funded_moe_bytes() {
        const MIB: u64 = 1024 * 1024;
        // 8B-class model (~4.5 GB) with MoE unique slots that consume 1 GiB per rank.
        let mut model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        let slot_bytes = 512 * MIB;
        model.moe = Some(MoeGeometry {
            routed_experts: 64,
            selected_experts: 2,
            expert_bytes: slot_bytes,
            candidate_unique_slots: 4, // 2 slots (1 GiB) per rank
            unique_slot_seconds_saved: 500e-6,
            hot_overlap_experts: 0,
            hot_overlap_seconds_saved: 0.0,
        });

        let link = LinkCurve::two_regime(
            InterconnectKind::NvLink,
            LINK_REGIME_CROSSOVER_BYTES,
            LinkRegime::new(22e-6, 12e9),
            LinkRegime::new(25e-6, 200e9),
            20e-6,
        );
        let prefill_heavy = WorkloadPrior {
            decode_weight: 0.1,
            prefill_weight: 0.9,
            prefill_rows: 2048,
        };

        // Give each GPU enough VRAM for full weights + 2 GiB KV + 256 MiB slack:
        // - Pre-debit spare per rank is ~3.5 GiB (enough for full-model replication if MoE didn't exist)
        // - MoE claims 2 * 512 MiB = 1 GiB per rank FIRST, leaving only ~2.5 GiB
        // - Remaining spare is NOT enough for both full weight replication (~2.3 GiB) AND rank-0 extra KV (1 GiB),
        //   nor for full weight replication if we tighten VRAM to `total_weights + 1 GiB (sharded KV) + 512 MiB`!
        let total_weights = model.total_weight_bytes();
        // Each GPU has `total_weights + 1 GiB (its half of 2 GiB KV) + 256 MiB`:
        // - Mandatory per rank: ~half_weights + 1 GiB KV
        // - Pre-debit spare per rank: ~half_weights + 256 MiB (would fit full weights if MoE weren't debited!)
        // - After MoE debits 2 * 512 MiB = 1 GiB per rank, remaining spare is ~half_weights - 768 MiB < half_weights!
        // - Therefore FullModelOverlap MUST NOT be funded (no double-spending)!
        let tight_vram = total_weights + GIB + 256 * MIB;
        let gpu = DeviceCapability {
            vram_available_bytes: tight_vram,
            ..rtx_5090(32)
        };

        let plan = solve_placement(&PlacementInput::two_device(
            [gpu.clone(), gpu],
            link,
            model,
            2 * GIB,
            prefill_heavy,
        ))
        .expect("2-GPU sharded plan with MoE slots should be feasible");

        assert_eq!(plan.active_devices.len(), 2);
        // MoE unique slots were funded on concrete ranks.
        let moe_funded_bytes: u64 = plan
            .spare_vram
            .funded_entries()
            .filter(|e| e.kind == SpareVramKind::UniqueExpertSlot)
            .map(|e| e.total_bytes())
            .sum();
        assert_eq!(moe_funded_bytes, 4 * slot_bytes);

        // FullModelOverlap MUST NOT be funded because MoE already debited the spare VRAM.
        assert!(
            !plan.full_model_overlap_funded,
            "FullModelOverlap must NOT double-spend spare VRAM already debited by funded MoE entries"
        );
        let full_overlap_entry = plan
            .spare_vram
            .entries()
            .iter()
            .find(|e| e.kind == SpareVramKind::FullModelOverlap)
            .expect("FullModelOverlap candidate should be recorded as unfunded");
        assert!(!full_overlap_entry.funded);
        assert!(full_overlap_entry.per_rank_bytes.is_empty());

        // Per-rank total (mandatory weights + mandatory KV + funded spare debits) <= physical VRAM.
        for r in 0..2 {
            let total_used = plan.device_weight_bytes[r]
                + plan.device_kv_bytes[r]
                + plan.spare_vram.funded_bytes_on_rank(r);
            assert!(
                total_used <= tight_vram,
                "rank {r} used {total_used} > physical VRAM {tight_vram}"
            );
        }
    }

    /// Eviction (both mesh-wide and per-rank) restores exact `per_rank_bytes`
    /// debits back to per-rank spare balances.
    #[test]
    fn eviction_restores_exact_per_rank_balances() {
        const MIB: u64 = 1024 * 1024;
        let initial_spare = [1000 * MIB, 800 * MIB];
        let mut remaining = initial_spare;

        // Debit concrete per-rank bytes for 4 entries.
        let e_unique_r0 = SpareVramEntry::funded(
            SpareVramKind::UniqueExpertSlot,
            vec![(0, 100 * MIB)],
            1000e-6,
        );
        let e_unique_r1 = SpareVramEntry::funded(
            SpareVramKind::UniqueExpertSlot,
            vec![(1, 100 * MIB)],
            900e-6,
        );
        let e_ffn = SpareVramEntry::funded(
            SpareVramKind::FfnOverlapBand,
            vec![(0, 200 * MIB), (1, 150 * MIB)],
            500e-6,
        );
        let e_full = SpareVramEntry::funded(
            SpareVramKind::FullModelOverlap,
            vec![(0, 400 * MIB), (1, 300 * MIB)],
            100e-6,
        );

        for e in [&e_unique_r0, &e_unique_r1, &e_ffn, &e_full] {
            for &(r, b) in &e.per_rank_bytes {
                remaining[r] -= b;
            }
        }
        assert_eq!(remaining, [300 * MIB, 250 * MIB]);

        let mut order = SpareVramOrder::new(vec![e_unique_r0, e_unique_r1, e_ffn, e_full]);
        assert_eq!(order.funded_bytes_per_rank(2), vec![700 * MIB, 550 * MIB]);

        // Per-rank eviction on rank 1 needing 350 MiB evicts FullModelOverlap (300 MiB on r1,
        // 400 MiB on r0) + FfnOverlapBand (150 MiB on r1, 200 MiB on r0), restoring BOTH ranks'
        // exact debits while keeping UniqueExpertSlot on both ranks untouched!
        let evicted = order.evict_to_reclaim_on_rank(1, 350 * MIB, &mut remaining);
        assert_eq!(evicted.len(), 2);
        assert_eq!(evicted[0].kind, SpareVramKind::FullModelOverlap);
        assert_eq!(evicted[1].kind, SpareVramKind::FfnOverlapBand);
        assert_eq!(remaining, [900 * MIB, 700 * MIB]);
        assert_eq!(order.funded_bytes_per_rank(2), vec![100 * MIB, 100 * MIB]);

        // Now per-rank eviction on rank 0 needing 50 MiB evicts ONLY rank 0's UniqueExpertSlot,
        // leaving rank 1's UniqueExpertSlot funded.
        let evicted_r0 = order.evict_to_reclaim_on_rank(0, 50 * MIB, &mut remaining);
        assert_eq!(evicted_r0.len(), 1);
        assert_eq!(evicted_r0[0].per_rank_bytes, vec![(0, 100 * MIB)]);
        assert_eq!(remaining, [1000 * MIB, 700 * MIB]);
        assert_eq!(order.funded_bytes_per_rank(2), vec![0, 100 * MIB]);

        // Mesh-wide eviction of remaining entry restores initial spare exactly.
        let evicted_rest = order.evict_to_reclaim_with_balances(100 * MIB, &mut remaining);
        assert_eq!(evicted_rest.len(), 1);
        assert_eq!(evicted_rest[0].per_rank_bytes, vec![(1, 100 * MIB)]);
        assert_eq!(remaining, initial_spare);
        assert_eq!(order.funded_bytes(), 0);
    }

    /// Funded sharded-prefill + rank-0-decode MUST keep `q_head_ranges` and
    /// `kv_head_ranges` strictly disjoint across active prefill ranks (zero
    /// overlap, sum == `model.q_heads` / `model.kv_heads`), while representing
    /// rank-0 decode KV replica coverage separately via `decode_kv_replica_range`.
    #[test]
    fn sharded_prefill_with_rank0_decode_keeps_head_ranges_disjoint_and_sets_kv_replica() {
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        let link = LinkCurve::two_regime(
            InterconnectKind::NvLink,
            LINK_REGIME_CROSSOVER_BYTES,
            LinkRegime::new(22e-6, 12e9),
            LinkRegime::new(25e-6, 24.69e9),
            20e-6,
        );

        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            link,
            model.clone(),
            2 * GIB,
            WorkloadPrior::default(),
        ))
        .expect("8B on 2x 5090 should be feasible");

        // Sharded/multi-GPU prefill + rank-0-only decode.
        assert_eq!(plan.prefill_active_devices.len(), 2);
        assert_eq!(plan.decode_active_devices, vec![plan.active_devices[0]]);
        assert!(plan.full_model_overlap_funded);

        let attn = &plan.sublayers.attention;
        assert!(!attn.kv_replicated);
        // Explicit rank-0 KV replica coverage for rank-0-only decode.
        assert_eq!(
            attn.decode_kv_replica_range,
            Some(IndexRange::new(0, model.kv_heads))
        );
        assert_eq!(attn.kv_bytes_per_device[0], 2 * GIB);

        // `q_head_ranges` MUST be strictly disjoint and sum to `model.q_heads` (zero overlap!).
        assert_eq!(attn.q_head_ranges.len(), 2);
        assert_eq!(attn.q_head_ranges[0].start, 0);
        assert_eq!(attn.q_head_ranges[0].end, attn.q_head_ranges[1].start);
        assert_eq!(attn.q_head_ranges[1].end, model.q_heads);
        let total_q: u64 = attn.q_head_ranges.iter().copied().map(IndexRange::len).sum();
        assert_eq!(total_q, model.q_heads);

        // `kv_head_ranges` MUST also remain strictly disjoint and sum to `model.kv_heads`.
        assert_eq!(attn.kv_head_ranges.len(), 2);
        assert_eq!(attn.kv_head_ranges[0].start, 0);
        assert_eq!(attn.kv_head_ranges[0].end, attn.kv_head_ranges[1].start);
        assert_eq!(attn.kv_head_ranges[1].end, model.kv_heads);
        let total_kv: u64 = attn.kv_head_ranges.iter().copied().map(IndexRange::len).sum();
        assert_eq!(total_kv, model.kv_heads);
    }

    /// Audit #7 (`mpmh6p`): When `tied_embeddings` is true, `sliced_for_rank`
    /// forces the tied embedding/output table `Full` on every rank. Placement
    /// must charge the FULL `lm_head_bytes()` on every rank (never `1/P`) so
    /// aggregate-only admission near capacity never undercharges VRAM.
    #[test]
    fn tied_embeddings_charges_full_table_on_every_rank_near_capacity() {
        let mut model = ModelGeometry::dense(4096, 8192, 8, 32, 8, 131072, 2.0, 128);
        model.tied_embeddings = true;
        // Full tied embedding/output table = 131072 * 4096 * 2 = 1 GiB.
        let tied_table_bytes = model.lm_head_bytes();
        assert_eq!(tied_table_bytes, GIB);
        // Half of attention + FFN weights per rank:
        let half_body = (model.total_attention_bytes() + model.total_ffn_bytes()) / 2;
        let kv_total = 256 * 1024 * 1024;
        let kv_per_rank = kv_total / 2;

        // VRAM that would falsely fit if tied output were charged at `1/2`
        // (`tied_table_bytes / 2`) but CANNOT fit the true full table on each rank.
        let undercharged_vram = half_body + (tied_table_bytes / 2) + kv_per_rank + (64 * 1024 * 1024);
        assert!(undercharged_vram < half_body + tied_table_bytes + kv_per_rank);

        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
        let mk_dev = |vram: u64| DeviceCapability::measured(1.79e12, 209e12, vram, 12e-6);

        let rejected = solve_placement(&PlacementInput::two_device(
            [mk_dev(undercharged_vram), mk_dev(undercharged_vram)],
            link,
            model.clone(),
            kv_total,
            WorkloadPrior::default(),
        ));
        assert!(
            rejected.is_err(),
            "2-GPU placement must be rejected when per-rank VRAM cannot fit the FULL tied table"
        );

        // Once per-rank VRAM covers the FULL tied table + half body + KV, it must be admitted.
        let sufficient_vram = half_body + tied_table_bytes + kv_per_rank + (128 * 1024 * 1024);
        let admitted = solve_placement(&PlacementInput::two_device(
            [mk_dev(sufficient_vram), mk_dev(sufficient_vram)],
            link,
            model,
            kv_total,
            WorkloadPrior::default(),
        ))
        .expect("2-GPU placement must be admitted once per-rank VRAM covers the full tied table");
        assert_eq!(admitted.active_devices.len(), 2);
        for &wb in &admitted.device_weight_bytes {
            assert!(
                wb >= half_body + tied_table_bytes,
                "per-rank weight_bytes ({wb}) must include full tied table ({tied_table_bytes})"
            );
        }
    }
}
