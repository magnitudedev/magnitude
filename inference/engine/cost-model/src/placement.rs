//! Unified multi-device placement, slack-funded overlap, break-even analysis,
//! and spare-VRAM marginal-value ranking (`PlacementPlan`, `SpareVramOrder`).
//!
//! Pure data in, pure data out: every decision derives from measured device
//! capabilities (`DeviceCapability`), measured interconnect curves
//! (`LinkCurve`), model geometry (`ModelGeometry`), target KV budget, and
//! workload prior (`WorkloadPrior`). `P = 1` is the zero-overhead degenerate
//! case with zero AllReduces, zero exposed multi-GPU submit overhead, and 0%
//! overlap.

pub mod graph_cuts;
mod ownership;

pub use graph_cuts::{solve_uniform_cuts, CutSearchReport, CutSubclass, RankCutSlot};

use crate::bank::ROUTED_TILE_ROWS;
#[cfg(test)]
use crate::terms::InterconnectKind;
use crate::{InvalidRate, NonNegativeF64, PositiveF64};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;

/// Canonical row classes for per-step optimal FFN dispatch cuts `f*(M)`.
pub const DISPATCH_ROW_CLASSES: [u64; 9] = [1, 2, 4, 8, 32, 64, 256, 512, 2048];

/// Grammar bitmask alignment required for contiguous vocab/LM-head slicing.
pub const VOCAB_BITMASK_ALIGN: u64 = 32;

/// Default payload crossover (`128 KiB`) separating the low-latency decode
/// collective regime (`<= 128 KiB`, e.g. mapped staging for `M <= 8`) from the
/// high-bandwidth prefill regime (`> 128 KiB`, e.g. async DMA for `M > 8`).
pub use seismic_measure::links::{LinkCurve, LinkRegime, LINK_REGIME_CROSSOVER_BYTES};

/// Measured sustained rates for one calibrated device.
///
/// Invalid (`0.0`, negative, NaN, infinite) bandwidth or compute rates and
/// negative/non-finite launch overheads are unrepresentable by construction.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceRates {
    /// Sustained HBM / memory bandwidth in bytes/sec (`B_g > 0`).
    pub bandwidth_bytes_per_sec: PositiveF64,
    /// Sustained dense matmul compute throughput in FLOP/s (`F_g > 0`).
    pub compute_flops_per_sec: PositiveF64,
    /// Per-step / per-launch fixed overhead in seconds (`>= 0`).
    pub launch_overhead_seconds: NonNegativeF64,
}

impl DeviceRates {
    /// Validate and construct measured device rates.
    pub fn try_new(
        bandwidth_bytes_per_sec: f64,
        compute_flops_per_sec: f64,
        launch_overhead_seconds: f64,
    ) -> Result<Self, InvalidRate> {
        Ok(Self {
            bandwidth_bytes_per_sec: PositiveF64::try_new(bandwidth_bytes_per_sec)?,
            compute_flops_per_sec: PositiveF64::try_new(compute_flops_per_sec)?,
            launch_overhead_seconds: NonNegativeF64::try_new(launch_overhead_seconds)?,
        })
    }
}

/// Calibrated hardware capabilities backed by stored measurement records
/// (`ExecutorCosts` or `HardwareProfile`). All pricing functions accept only
/// `CalibratedDevice` so uncalibrated devices can never enter rate arithmetic.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibratedDevice {
    pub rates: DeviceRates,
    /// Available VRAM budget in bytes for model weights, KV cache, and overlap.
    pub vram_available_bytes: u64,
    /// Elastic-bank-only VRAM reserve (`device.available - for_elastic_bank().device.available`,
    /// e.g. Windows WDDM `WddmLocal` or Linux Vulkan `TtmSpill` safety margin).
    #[serde(default)]
    pub elastic_bank_reserve_bytes: u64,
}

impl CalibratedDevice {
    /// Validate and construct a calibrated device capability.
    pub fn try_new(
        bandwidth_bytes_per_sec: f64,
        compute_flops_per_sec: f64,
        vram_available_bytes: u64,
        launch_overhead_seconds: f64,
    ) -> Result<Self, InvalidRate> {
        Ok(Self {
            rates: DeviceRates::try_new(
                bandwidth_bytes_per_sec,
                compute_flops_per_sec,
                launch_overhead_seconds,
            )?,
            vram_available_bytes,
            elastic_bank_reserve_bytes: 0,
        })
    }

    /// Construct a calibrated device capability, panicking if any rate is invalid.
    pub fn new(
        bandwidth_bytes_per_sec: f64,
        compute_flops_per_sec: f64,
        vram_available_bytes: u64,
        launch_overhead_seconds: f64,
    ) -> Self {
        Self::try_new(
            bandwidth_bytes_per_sec,
            compute_flops_per_sec,
            vram_available_bytes,
            launch_overhead_seconds,
        )
        .expect("invariant violated: CalibratedDevice rates must be finite and positive")
    }

    /// Attach an elastic-bank-only VRAM reserve (WDDM / TTM / UMA elastic margin).
    pub const fn with_elastic_bank_reserve(mut self, bytes: u64) -> Self {
        self.elastic_bank_reserve_bytes = bytes;
        self
    }

    pub const fn bandwidth_bytes_per_sec(&self) -> f64 {
        self.rates.bandwidth_bytes_per_sec.get()
    }

    pub const fn compute_flops_per_sec(&self) -> f64 {
        self.rates.compute_flops_per_sec.get()
    }

    pub const fn launch_overhead_seconds(&self) -> f64 {
        self.rates.launch_overhead_seconds.get()
    }
}

/// Discovered device whose VRAM budget is known but whose sustained memory and
/// compute rates have not been measured yet. May participate only in
/// single-device capacity checks (emitting `PlacementObligation::DeviceRates`
/// when pricing is required), never in rate-based pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryDevice {
    pub vram_available_bytes: u64,
    #[serde(default)]
    pub elastic_bank_reserve_bytes: u64,
}

impl DiscoveryDevice {
    pub const fn new(vram_available_bytes: u64) -> Self {
        Self {
            vram_available_bytes,
            elastic_bank_reserve_bytes: 0,
        }
    }

    pub const fn with_elastic_bank_reserve(mut self, bytes: u64) -> Self {
        self.elastic_bank_reserve_bytes = bytes;
        self
    }
}

/// Hardware capabilities of one candidate device, separating uncalibrated
/// discovery metadata from validated, calibrated device rates by type.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DeviceCapability {
    Discovery(DiscoveryDevice),
    Calibrated(CalibratedDevice),
}

impl DeviceCapability {
    /// Validate and construct a calibrated device capability.
    pub fn try_measured(
        bandwidth_bytes_per_sec: f64,
        compute_flops_per_sec: f64,
        vram_available_bytes: u64,
        launch_overhead_seconds: f64,
    ) -> Result<Self, InvalidRate> {
        Ok(Self::Calibrated(CalibratedDevice::try_new(
            bandwidth_bytes_per_sec,
            compute_flops_per_sec,
            vram_available_bytes,
            launch_overhead_seconds,
        )?))
    }

    /// Construct a calibrated device capability, panicking if any rate is invalid.
    pub fn measured(
        bandwidth_bytes_per_sec: f64,
        compute_flops_per_sec: f64,
        vram_available_bytes: u64,
        launch_overhead_seconds: f64,
    ) -> Self {
        Self::Calibrated(CalibratedDevice::new(
            bandwidth_bytes_per_sec,
            compute_flops_per_sec,
            vram_available_bytes,
            launch_overhead_seconds,
        ))
    }

    /// Construct a discovered (uncalibrated) device with known VRAM budget.
    pub const fn discovery(vram_available_bytes: u64) -> Self {
        Self::Discovery(DiscoveryDevice::new(vram_available_bytes))
    }

    /// Attach an elastic-bank-only VRAM reserve (WDDM / TTM / UMA elastic margin).
    pub const fn with_elastic_bank_reserve(self, bytes: u64) -> Self {
        match self {
            Self::Discovery(d) => Self::Discovery(d.with_elastic_bank_reserve(bytes)),
            Self::Calibrated(c) => Self::Calibrated(c.with_elastic_bank_reserve(bytes)),
        }
    }

    pub const fn vram_available_bytes(&self) -> u64 {
        match self {
            Self::Discovery(d) => d.vram_available_bytes,
            Self::Calibrated(c) => c.vram_available_bytes,
        }
    }

    pub const fn elastic_bank_reserve_bytes(&self) -> u64 {
        match self {
            Self::Discovery(d) => d.elastic_bank_reserve_bytes,
            Self::Calibrated(c) => c.elastic_bank_reserve_bytes,
        }
    }

    pub const fn calibrated(&self) -> Option<&CalibratedDevice> {
        match self {
            Self::Discovery(_) => None,
            Self::Calibrated(c) => Some(c),
        }
    }

    pub const fn is_calibrated(&self) -> bool {
        matches!(self, Self::Calibrated(_))
    }
}

/// Matrix structure of an FFN or MoE expert block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FfnGating {
    /// Two matrices (`up`, `down`), e.g. squared-ReLU / plain MLP.
    Plain,
    /// Three matrices (`gate`, `up`, `down`), e.g. SwiGLU / GeGLU.
    #[default]
    Gated,
}

impl FfnGating {
    pub const fn matrices(self) -> u64 {
        match self {
            Self::Plain => 2,
            Self::Gated => 3,
        }
    }
}

/// Authoritative residency mode for routed MoE experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MoeResidencyMode {
    /// Routed experts stay resident in VRAM (`ExpertOwned`, `FeatureSplit`, or `Replicated`).
    #[default]
    ResidentOnly,
    /// Routed experts stream through an `ExpertBank` backed by host memory.
    StreamedOnly,
    /// Placement evaluates both resident and bank-streamed candidates and selects
    /// the faster feasible plan.
    ResidentOrStreamed,
}

/// Measured host-to-device transfer rate for bank-streamed Tier-0 VRAM misses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum StreamedTransferRate {
    /// No measured transfer bandwidth is available; bank-streamed pricing emits
    /// `PlacementObligation::StreamedTransfer`.
    #[default]
    Unmeasured,
    /// Measured transfer bandwidth in bytes/sec (`> 0`).
    Measured(PositiveF64),
}

impl StreamedTransferRate {
    pub fn try_measured(bytes_per_sec: f64) -> Result<Self, InvalidRate> {
        Ok(Self::Measured(PositiveF64::try_new(bytes_per_sec)?))
    }

    pub fn measured(bytes_per_sec: f64) -> Self {
        Self::try_measured(bytes_per_sec)
            .expect("invariant violated: StreamedTransferRate must be finite and positive")
    }

    pub const fn bytes_per_sec(self) -> Option<PositiveF64> {
        match self {
            Self::Unmeasured => None,
            Self::Measured(rate) => Some(rate),
        }
    }
}

/// Minimum per-rank VRAM reserve for a bank-streamed `ExpertBank` floor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MinStreamedBank {
    /// Derive the minimum floor from `min(selected_experts, routed_experts) * expert_bytes`.
    #[default]
    FloorFromSelected,
    /// Require at least the specified explicit minimum bank floor in bytes (capped below by
    /// the selected-expert floor).
    ExplicitBytes(NonZeroU64),
}

impl MinStreamedBank {
    pub fn floor_bytes(self, selected_experts: u64, routed_experts: u64, expert_bytes: u64) -> u64 {
        let base = selected_experts
            .min(routed_experts)
            .saturating_mul(expert_bytes);
        match self {
            Self::FloorFromSelected => base,
            Self::ExplicitBytes(bytes) => base.max(bytes.get()),
        }
    }
}

/// Per-expert intermediate width specification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExpertIntermediate {
    /// Derive `F_expert` from `expert_bytes / (matrices * hidden * weight_bytes_per_elem)`.
    #[default]
    DerivedFromBytes,
    /// Explicit intermediate width `F_expert > 0`.
    Explicit(NonZeroU64),
}

/// MoE expert geometry for expert placement (`ExpertOwned` / `FeatureSplit` /
/// streamed EP) and unified spare-VRAM marginal-value ranking.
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
    /// Authoritative residency mode (`ResidentOnly`, `StreamedOnly`, or `ResidentOrStreamed`).
    #[serde(default)]
    pub residency: MoeResidencyMode,
    /// Measured host-to-device transfer bandwidth for pricing streamed Tier-0
    /// VRAM misses. `Unmeasured` leaves bank-streamed pricing open.
    #[serde(default)]
    pub streamed_transfer: StreamedTransferRate,
    /// Explicit fidelity exclusion for `FeatureSplit` (e.g. `true` for
    /// BF16-published `routed.seismic` kernels where splitting `F` double-rounds
    /// per-expert outputs).
    #[serde(default)]
    pub feature_split_fidelity_excluded: bool,
    /// Per-rank minimum VRAM reserve for a streamed `ExpertBank` floor.
    #[serde(default)]
    pub min_streamed_bank: MinStreamedBank,
    /// Additional per-rank device runtime/workspace/graph overhead (bytes)
    /// incurred only when routed experts stream through an `ExpertBank`
    /// (`banked_overhead.saturating_sub(resident_overhead)`).
    #[serde(default)]
    pub streamed_overhead_delta_bytes: u64,
    /// Weight matrix gating per routed expert (`Plain` = 2, `Gated` = 3).
    #[serde(default)]
    pub expert_gating: FfnGating,
    /// Per-expert intermediate width (`DerivedFromBytes` or explicit `F_expert`).
    #[serde(default)]
    pub expert_intermediate: ExpertIntermediate,
}

impl MoeGeometry {
    fn missing_transfer(&self) -> bool {
        self.is_bank_streamed() && matches!(self.streamed_transfer, StreamedTransferRate::Unmeasured)
    }

    /// Production kernel invariant: `ActivationDType` is exhaustively `F16 | BF16`
    /// (`families/contracts/src/lib.rs`), and `routed_output`/`routed_experts`/`routed_down`
    /// publish per-expert partials in `A` before score weighting and summation.
    /// Splitting an expert's `F` across ranks therefore double-rounds partials for
    /// both activation dtypes (measured KL impact is model-specific). Single owner
    /// of this fidelity-exclusion policy.
    pub const ROUTED_PARTIALS_NARROWED: bool = true;

    /// Construct resident MoE geometry (no streamed-slot spare-VRAM candidates),
    /// deriving per-expert stored bytes from `(hidden, expert_intermediate, weight_bytes_per_elem)`.
    pub fn resident(
        routed_experts: u64,
        selected_experts: u64,
        hidden: u64,
        expert_intermediate: u64,
        weight_bytes_per_elem: PositiveF64,
    ) -> Self {
        let expert_bytes =
            ((3.0 * hidden as f64 * expert_intermediate as f64 * weight_bytes_per_elem.get()).ceil()
                as u64)
                .max(1);
        Self {
            routed_experts,
            selected_experts,
            expert_bytes,
            candidate_unique_slots: 0,
            unique_slot_seconds_saved: 0.0,
            hot_overlap_experts: 0,
            hot_overlap_seconds_saved: 0.0,
            residency: MoeResidencyMode::ResidentOnly,
            streamed_transfer: StreamedTransferRate::Unmeasured,
            feature_split_fidelity_excluded: Self::ROUTED_PARTIALS_NARROWED,
            min_streamed_bank: MinStreamedBank::FloorFromSelected,
            streamed_overhead_delta_bytes: 0,
            expert_gating: FfnGating::Gated,
            expert_intermediate: NonZeroU64::new(expert_intermediate)
                .map_or(ExpertIntermediate::DerivedFromBytes, ExpertIntermediate::Explicit),
        }
    }

    /// Number of weight matrices per routed expert (`2` for plain, `3` for gated).
    pub const fn effective_matrices(&self) -> u64 {
        self.expert_gating.matrices()
    }

    /// Whether this MoE geometry represents streamed Tier-0 `ExpertBank`
    /// execution backed by host memory rather than explicit spare-VRAM slot
    /// candidates (`StreamedOnly && candidate_unique_slots == 0`).
    pub const fn is_bank_streamed(&self) -> bool {
        matches!(self.residency, MoeResidencyMode::StreamedOnly)
            && self.routed_experts > 0
            && self.selected_experts > 0
            && self.expert_bytes > 0
            && self.candidate_unique_slots == 0
    }

    /// Whether this MoE geometry represents resident in-VRAM experts rather than
    /// streamed Tier-0 cache slots (`!StreamedOnly && candidate_unique_slots == 0`).
    pub const fn is_resident_moe(&self) -> bool {
        !matches!(self.residency, MoeResidencyMode::StreamedOnly)
            && self.routed_experts > 0
            && self.selected_experts > 0
            && self.expert_bytes > 0
            && self.candidate_unique_slots == 0
    }

    /// Minimum per-rank streamed bank floor in bytes.
    pub fn streamed_bank_floor_bytes(&self) -> u64 {
        self.min_streamed_bank
            .floor_bytes(self.selected_experts, self.routed_experts, self.expert_bytes)
    }

    /// Intermediate width per routed expert (`F_expert`), using the explicit
    /// width when present or deriving from `expert_bytes`.
    pub fn expert_intermediate(&self, hidden: u64, weight_bytes_per_elem: PositiveF64) -> u64 {
        match self.expert_intermediate {
            ExpertIntermediate::Explicit(width) => width.get(),
            ExpertIntermediate::DerivedFromBytes => {
                let denom =
                    self.effective_matrices() as f64 * hidden as f64 * weight_bytes_per_elem.get();
                if denom <= 0.0 {
                    0
                } else {
                    (self.expert_bytes as f64 / denom).round() as u64
                }
            }
        }
    }

    /// Per-layer, per-token-row matmul FLOPs for one routed expert (`2 * params`).
    pub fn expert_flops_per_row(&self, hidden: u64, weight_bytes_per_elem: PositiveF64) -> f64 {
        if let ExpertIntermediate::Explicit(width) = self.expert_intermediate {
            if hidden > 0 {
                return 2.0
                    * self.effective_matrices() as f64
                    * hidden as f64
                    * width.get() as f64;
            }
        }
        2.0 * (self.expert_bytes as f64 / weight_bytes_per_elem.get())
    }

    /// Stored bytes per layer for a shared expert of width `shared_intermediate`
    /// with the specified `gating` (`Plain` = 2, `Gated` = 3).
    pub fn shared_expert_bytes_per_layer_with_gating(
        hidden: u64,
        shared_intermediate: u64,
        weight_bytes_per_elem: PositiveF64,
        gating: FfnGating,
    ) -> u64 {
        if shared_intermediate == 0 {
            0
        } else {
            (gating.matrices() as f64
                * hidden as f64
                * shared_intermediate as f64
                * weight_bytes_per_elem.get())
            .ceil() as u64
        }
    }

    /// Stored bytes per layer for a SwiGLU shared expert of width `shared_intermediate`.
    pub fn shared_expert_bytes_per_layer(
        hidden: u64,
        shared_intermediate: u64,
        weight_bytes_per_elem: PositiveF64,
    ) -> u64 {
        Self::shared_expert_bytes_per_layer_with_gating(
            hidden,
            shared_intermediate,
            weight_bytes_per_elem,
            FfnGating::Gated,
        )
    }

    /// Per-layer, per-token-row matmul FLOPs for a shared expert (`2 * matrices * H * F_shared`).
    pub fn shared_expert_flops_per_row_with_gating(
        hidden: u64,
        shared_intermediate: u64,
        gating: FfnGating,
    ) -> f64 {
        2.0 * gating.matrices() as f64 * hidden as f64 * shared_intermediate as f64
    }

    /// Per-layer, per-token-row matmul FLOPs for a SwiGLU shared expert (`6 * H * F_shared`).
    pub fn shared_expert_flops_per_row(hidden: u64, shared_intermediate: u64) -> f64 {
        Self::shared_expert_flops_per_row_with_gating(hidden, shared_intermediate, FfnGating::Gated)
    }
}

/// Single-owner validation of a per-rank disjoint expert partition covering
/// `[0, experts)` across `p` ranks.
///
/// Checks `p > 0`, `experts > 0`, `ranges.len() == p`, non-empty contiguous
/// ranges with no overlaps and no gaps, and full cover of `0..experts`.
pub fn validate_expert_partition(
    experts: u64,
    ranges: &[IndexRange],
    p: usize,
) -> Result<(), String> {
    if p == 0 {
        return Err("expert partition requires at least 1 rank".into());
    }
    if experts == 0 {
        return Err("expert partition requires experts > 0".into());
    }
    if ranges.len() != p {
        return Err(format!(
            "expert partition has {} ranges, expected {p}",
            ranges.len()
        ));
    }
    let mut cursor = 0u64;
    for (r, &range) in ranges.iter().enumerate() {
        if range.end <= range.start {
            return Err(format!("rank {r} expert range {:?} is empty", range));
        }
        if range.start < cursor {
            return Err(format!(
                "rank {r} expert range {:?} overlaps previous end {cursor}",
                range
            ));
        }
        if range.start > cursor {
            return Err(format!(
                "rank {r} expert range {:?} leaves gap from {cursor}",
                range
            ));
        }
        if range.end > experts {
            return Err(format!(
                "rank {r} expert range {:?} exceeds experts={experts}",
                range
            ));
        }
        cursor = range.end;
    }
    if cursor != experts {
        return Err(format!(
            "expert partition covers {cursor}, expected {experts}"
        ));
    }
    Ok(())
}

/// Single-owner largest-remainder apportionment of `total_blocks` across
/// `weights.len()` ranks proportionally to positive finite `weights`.
///
/// When `total_blocks >= weights.len() as u64`, every rank receives at least
/// `1` block; when `total_blocks < weights.len() as u64`, blocks apportion
/// without a positive floor so the returned counts still sum to `total_blocks`.
/// Non-finite or non-positive weights fall back to uniform sharing when no
/// positive finite weight exists.
pub fn apportion_weighted(total_blocks: u64, weights: &[f64]) -> Vec<u64> {
    let p = weights.len();
    if p == 0 {
        return Vec::new();
    }
    if total_blocks == 0 {
        return vec![0; p];
    }
    if p == 1 {
        return vec![total_blocks];
    }
    let max_w = weights
        .iter()
        .copied()
        .filter(|w| w.is_finite() && *w > 0.0)
        .fold(0.0f64, f64::max);
    let norm_w: Vec<f64> = if max_w > 0.0 {
        weights
            .iter()
            .map(|&w| if w.is_finite() && w > 0.0 { w / max_w } else { 0.0 })
            .collect()
    } else {
        vec![1.0; p]
    };
    let sum_w: f64 = norm_w.iter().sum();
    let min_per_rank = u64::from(total_blocks >= p as u64);

    let mut counts = vec![min_per_rank; p];
    let mut remainders = vec![0.0f64; p];
    let mut assigned = 0u64;
    for r in 0..p {
        let frac = norm_w[r] / sum_w;
        let ideal = (total_blocks as f64) * frac;
        let c = (ideal.floor() as u64).max(min_per_rank).min(total_blocks);
        counts[r] = c;
        remainders[r] = ideal - c as f64;
        assigned += c;
    }
    while assigned > total_blocks {
        let Some((idx, _)) = counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > min_per_rank)
            .min_by(|&(i, _), &(j, _)| remainders[i].total_cmp(&remainders[j]))
        else {
            break;
        };
        counts[idx] -= 1;
        remainders[idx] += 1.0;
        assigned -= 1;
    }
    let mut leftover = total_blocks - assigned;
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a, &b| remainders[b].total_cmp(&remainders[a]).then_with(|| a.cmp(&b)));
    for idx in order {
        if leftover == 0 {
            break;
        }
        counts[idx] += 1;
        leftover -= 1;
    }
    counts
}

/// Single-owner partition of `0..experts` into `weights.len()` contiguous
/// non-empty ranges proportional to `weights` (using largest-remainder
/// apportionment).
///
/// Returns `None` if `experts == 0 || weights.is_empty() || experts < weights.len() as u64`.
pub fn partition_experts(experts: u64, weights: &[u64]) -> Option<Vec<IndexRange>> {
    weighted_expert_ranges(experts, &weights.iter().map(|&w| w as f64).collect::<Vec<_>>())
}

fn weighted_expert_ranges(experts: u64, weights: &[f64]) -> Option<Vec<IndexRange>> {
    let p = weights.len();
    if experts == 0 || p == 0 || experts < p as u64 {
        return None;
    }
    if p == 1 {
        return Some(vec![IndexRange::new(0, experts)]);
    }
    let counts = apportion_weighted(experts, weights);
    let out = counts_to_ranges(&counts);
    debug_assert!(validate_expert_partition(experts, &out, p).is_ok());
    Some(out)
}

/// Model sublayer geometry for multi-device placement and roofline pricing.
/// Recurrent mixer (`GatedDelta`) geometry for pricing replicated vs
/// head-sharded execution inside candidate evaluation in [`solve_placement`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecurrentGeometry {
    /// Number of recurrent mixer layers (e.g. `30` on Qwen3.6-35B-A3B).
    pub layers: u64,
    /// Total key heads `NK`.
    pub key_heads: u64,
    /// Total value heads `NV`.
    pub value_heads: u64,
    /// Per-head state width `W`.
    pub width: u64,
    /// `true` for `RecurrentHeadMapping::Tiled` (Q/K stay replicated at
    /// whole-tile splits); `false` for `Grouped` (Q/K also shard).
    pub tiled: bool,
    /// `true` iff every recurrent layer in the model shares identical head,
    /// mapping, gate, and decay structure (required for sharding at load).
    pub uniform: bool,
    /// Sum across all unique physical recurrent layers of stored weight bytes
    /// that scale linearly with value-head sharding (derived from each unique
    /// physical layer's actual gate/decay/projection shapes). Used for VRAM
    /// residency budgets.
    pub total_sharded_weight_bytes: u64,
    /// Sum across all logical recurrent visits of weight bytes read per forward
    /// step (equals `total_sharded_weight_bytes` when no physical recurrent
    /// weights are reused across visits; larger on looped-core models).
    pub step_sharded_weight_bytes: u64,
    /// Sum across all recurrent layers of per-sequence recurrent state bytes
    /// (`DeltaState` + V-conv) that scale linearly with value-head sharding.
    pub total_sharded_state_bytes: u64,
    /// Sum across all recurrent layers of per-token state-update FLOPs
    /// (`2 * NV * W * W` per layer) derived from each layer's actual dimensions.
    pub total_state_flops_per_row: u64,
}

const RECURRENT_BASE_N_ALIGN: u64 = 32;

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

const fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_u64(a, b)).saturating_mul(b)
    }
}

/// Derive the exact required `key_heads` range for a given value-head slice
/// `v_r` under `Grouped` (`tiled == false`) or `Tiled` (`tiled == true`),
/// returning `Err` if `v_r` violates group divisibility or straddles a tile
/// boundary.
fn expected_recurrent_key_range(
    nk: u64,
    nv: u64,
    tiled: bool,
    v_r: IndexRange,
) -> Result<IndexRange, String> {
    if !tiled {
        let group = nv / nk;
        if !v_r.start.is_multiple_of(group) || !v_r.len().is_multiple_of(group) {
            return Err(format!(
                "grouped recurrent value_heads {:?} not divisible by group={group}",
                v_r
            ));
        }
        Ok(IndexRange::new(v_r.start / group, v_r.end / group))
    } else if v_r.start.is_multiple_of(nk) && v_r.len().is_multiple_of(nk) {
        Ok(IndexRange::new(0, nk))
    } else if v_r.start / nk == (v_r.end - 1) / nk {
        let ks = v_r.start % nk;
        Ok(IndexRange::new(ks, ks + v_r.len()))
    } else {
        Err(format!(
            "tiled recurrent value_heads {:?} straddles tile boundary NK={nk}",
            v_r
        ))
    }
}

/// Single-owner validation of a per-rank `(key_heads, value_heads)` partition
/// against `(nk, nv, width, tiled, k_align)` and `RECURRENT_BASE_N_ALIGN`.
pub fn validate_recurrent_head_partition(
    nk: u64,
    nv: u64,
    width: u64,
    tiled: bool,
    ranges: &[(IndexRange, IndexRange)],
    expected_ranks: usize,
    k_align: u64,
) -> Result<(), String> {
    if ranges.len() != expected_ranks {
        return Err(format!(
            "sharded recurrent placement has {} ranges, expected {expected_ranks}",
            ranges.len()
        ));
    }
    if nk == 0 || nv == 0 || width == 0 || !nv.is_multiple_of(nk) {
        return Err(format!(
            "sharded recurrent placement invalid geometry: nk={nk} nv={nv} width={width}"
        ));
    }
    let k_align = k_align.max(1);
    let mut v_cursor = 0u64;
    for (r, &(k_r, v_r)) in ranges.iter().enumerate() {
        if v_r.start != v_cursor || v_r.end <= v_r.start || v_r.end > nv {
            return Err(format!(
                "rank {r} recurrent value_heads {:?} breaks disjoint partition of [0, {nv}) at {v_cursor}",
                v_r
            ));
        }
        v_cursor = v_r.end;
        let v_len = v_r.len();
        if !(v_r.start * width).is_multiple_of(k_align)
            || !(v_len * width).is_multiple_of(k_align)
            || !(v_r.start * width).is_multiple_of(RECURRENT_BASE_N_ALIGN)
            || !(v_len * width).is_multiple_of(RECURRENT_BASE_N_ALIGN)
        {
            return Err(format!(
                "rank {r} recurrent value_heads {:?} violates k_align={k_align} or BASE_N_ALIGN={RECURRENT_BASE_N_ALIGN} (width={width})",
                v_r
            ));
        }
        let expected_k = expected_recurrent_key_range(nk, nv, tiled, v_r)
            .map_err(|e| format!("rank {r} {e}"))?;
        if k_r != expected_k {
            return Err(format!(
                "rank {r} recurrent key_heads {:?} != expected {:?} for value_heads {:?}",
                k_r, expected_k, v_r
            ));
        }
        if !(k_r.start * width).is_multiple_of(RECURRENT_BASE_N_ALIGN)
            || !(k_r.len() * width).is_multiple_of(RECURRENT_BASE_N_ALIGN)
        {
            return Err(format!(
                "rank {r} recurrent key_heads {:?} violates BASE_N_ALIGN={RECURRENT_BASE_N_ALIGN} (width={width})",
                k_r
            ));
        }
    }
    if v_cursor != nv {
        return Err(format!(
            "sharded recurrent value_heads cover {v_cursor}, expected {nv}"
        ));
    }
    Ok(())
}

/// Single-owner partition of `GatedDelta` `(key_heads, value_heads)` across
/// `weights.len()` ranks, used identically by placement admission, per-rank
/// VRAM accounting, and runtime weight/state slicing.
///
/// Enforces `k_align` on `RecurrentOutput` K-columns, `RECURRENT_BASE_N_ALIGN`
/// (`32`) on both K and V channel row slices, and exact preservation of
/// `Grouped` (`tiled == false`) or `Tiled` (`tiled == true`) head mappings.
/// Returns `None` if no valid aligned head partition exists.
pub fn partition_recurrent_heads(
    nk: u64,
    nv: u64,
    width: u64,
    tiled: bool,
    weights: &[u64],
    k_align: u64,
) -> Option<Vec<(IndexRange, IndexRange)>> {
    let weights: Vec<_> = weights.iter().map(|&w| w as f64).collect();
    weighted_recurrent_ranges(nk, nv, width, tiled, &weights, k_align)
}

fn weighted_recurrent_ranges(
    nk: u64,
    nv: u64,
    width: u64,
    tiled: bool,
    weights: &[f64],
    k_align: u64,
) -> Option<Vec<(IndexRange, IndexRange)>> {
    let p = weights.len();
    if p <= 1 || nk == 0 || nv == 0 || width == 0 || !nv.is_multiple_of(nk) {
        return None;
    }
    let k_align = k_align.max(1);
    let v_k_head_align = k_align / gcd_u64(k_align, width);
    let n_head_align = RECURRENT_BASE_N_ALIGN / gcd_u64(RECURRENT_BASE_N_ALIGN, width);
    let base_v_align = lcm_u64(v_k_head_align, n_head_align);

    let v_align = if tiled {
        base_v_align
    } else {
        let group = nv / nk;
        lcm_u64(base_v_align, lcm_u64(group, group * n_head_align))
    };

    if !nv.is_multiple_of(v_align) {
        return None;
    }
    let total_blocks = nv / v_align;
    if total_blocks < p as u64 {
        return None;
    }
    let blocks = apportion_weighted(total_blocks, weights);

    let mut out = Vec::with_capacity(p);
    let mut cursor = 0u64;
    for b in blocks {
        let v_start = cursor;
        let v_len = b * v_align;
        let v_end = v_start + v_len;
        cursor = v_end;
        let v_range = IndexRange::new(v_start, v_end);
        let k_range = expected_recurrent_key_range(nk, nv, tiled, v_range).ok()?;
        if !(k_range.start * width).is_multiple_of(RECURRENT_BASE_N_ALIGN)
            || !(k_range.len() * width).is_multiple_of(RECURRENT_BASE_N_ALIGN)
        {
            return None;
        }
        out.push((k_range, v_range));
    }
    debug_assert_eq!(cursor, nv);
    debug_assert!(
        validate_recurrent_head_partition(nk, nv, width, tiled, &out, p, k_align).is_ok()
    );
    Some(out)
}

impl RecurrentGeometry {
    /// Compute the exact per-rank `(key_heads, value_heads)` partition using
    /// the single shared [`partition_recurrent_heads`] authority.
    pub fn partition_for_weights(
        &self,
        weights: &[u64],
        k_align: u64,
    ) -> Option<Vec<(IndexRange, IndexRange)>> {
        if !self.uniform || self.layers == 0 {
            return None;
        }
        partition_recurrent_heads(
            self.key_heads,
            self.value_heads,
            self.width,
            self.tiled,
            weights,
            k_align,
        )
    }
}

/// Unique physical weight-bearing layer counts stored in VRAM when physical
/// weight tensors are shared across unrolled logical visits (e.g. looped-core
/// architectures such as Inkling 2 Mini) or present only on a subset of blocks.
///
/// Forward-pass compute FLOPs, HBM per-step weight traffic, AllReduce
/// collectives, and per-visit KV caches continue to scale with logical
/// [`ModelGeometry::layers`], while resident VRAM weight storage scales with
/// these deduplicated physical layer counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalWeightLayers {
    /// Unique physical attention/mixer weight layers stored in VRAM.
    pub attention: u64,
    /// Unique physical dense FFN weight layers stored in VRAM.
    pub ffn: u64,
    /// Unique physical routed MoE weight layers stored in VRAM.
    pub moe_routed: u64,
    /// Unique physical shared MoE expert weight layers stored in VRAM.
    pub moe_shared: u64,
}

impl PhysicalWeightLayers {
    /// Uniform physical weight layer count across all sublayer families (e.g. a
    /// looped-core model whose `layers` physical blocks are each visited
    /// multiple times per forward step).
    pub const fn uniform(layers: u64) -> Self {
        Self {
            attention: layers,
            ffn: layers,
            moe_routed: layers,
            moe_shared: layers,
        }
    }
}

/// Output projection layout for one attention layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttentionOutputProjection {
    /// Standard full `[heads * head_dim, hidden]` output projection.
    #[default]
    Full,
    /// Grouped low-rank output projection (`groups > 0`, `rank > 0`).
    GroupedLowRank {
        groups: NonZeroU64,
        rank: NonZeroU64,
    },
}

/// Distinct attention layer geometry for multi-device head-sharding admission
/// and exact GQA/alignment validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AttentionLayerGeometry {
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Query projection rows per Q head (`head_dim`, `2 * head_dim` for
    /// interleaved query+gate, or `query_width` for `QueryKeys::Absorbed`).
    pub query_row_stride: u64,
    /// `true` when the layer uses `QueryKeys::Absorbed` (`[heads * head_dim, query_width]`).
    #[serde(default)]
    pub query_keys_absorbed: bool,
    /// Attention output projection layout (`Full` or `GroupedLowRank`).
    #[serde(default)]
    pub output_projection: AttentionOutputProjection,
}

/// Rejection error when constructing [`AttentionLayers`] from an empty list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmptyAttentionLayers;

impl fmt::Display for EmptyAttentionLayers {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AttentionLayers requires at least one layer geometry")
    }
}

impl std::error::Error for EmptyAttentionLayers {}

/// Non-empty list of distinct attention layer geometries across a model's
/// decoder blocks. Eliminates the empty-vec fallback by construction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Vec<AttentionLayerGeometry>", into = "Vec<AttentionLayerGeometry>")]
pub struct AttentionLayers(Vec<AttentionLayerGeometry>);

impl AttentionLayers {
    /// Construct a validated non-empty set of attention layer geometries.
    pub fn try_new(layers: Vec<AttentionLayerGeometry>) -> Result<Self, EmptyAttentionLayers> {
        if layers.is_empty() {
            Err(EmptyAttentionLayers)
        } else {
            Ok(Self(layers))
        }
    }

    /// Construct a single uniform standard attention geometry.
    pub fn uniform(q_heads: u64, kv_heads: u64, head_dim: NonZeroU64) -> Self {
        let hd = head_dim.get();
        Self(vec![AttentionLayerGeometry {
            q_heads,
            kv_heads,
            head_dim: hd,
            query_row_stride: hd,
            query_keys_absorbed: false,
            output_projection: AttentionOutputProjection::Full,
        }])
    }

    pub fn as_slice(&self) -> &[AttentionLayerGeometry] {
        &self.0
    }

    pub fn primary(&self) -> &AttentionLayerGeometry {
        &self.0[0]
    }
}

impl TryFrom<Vec<AttentionLayerGeometry>> for AttentionLayers {
    type Error = EmptyAttentionLayers;

    fn try_from(layers: Vec<AttentionLayerGeometry>) -> Result<Self, Self::Error> {
        Self::try_new(layers)
    }
}

impl From<AttentionLayers> for Vec<AttentionLayerGeometry> {
    fn from(layers: AttentionLayers) -> Self {
        layers.0
    }
}

/// Base N-axis row alignment for 2D attention projections (`BASE_N_ALIGN`).
const ATTENTION_BASE_N_ALIGN: u64 = 32;

/// Derive the exact contiguous KV-head range `[kv_start, kv_end)` required by
/// a rank owning query-head range `q_range` in a GQA layer with `(q_heads, kv_heads)`.
///
/// Guarantees that the rank's uniform GQA attention kernel
/// (`local_kv = local_q / (q_range.len() / kv_range.len())`) maps every local
/// query head `j in 0..q_range.len()` to the exact same global KV head
/// `(q_range.start + j) / (q_heads / kv_heads)` as unsharded attention:
/// - `kv_len == 1`: all Q heads in `q_range` belong to one KV group.
/// - `kv_len == 2`: `q_range` straddles one KV-group boundary symmetrically
///   (`left == right`).
/// - `kv_len >= 3`: `q_range` aligns to whole KV-group boundaries.
///
/// By construction, `q_range.len().is_multiple_of(kv_range.len())` always holds.
pub fn expected_attention_kv_range(
    q_heads: u64,
    kv_heads: u64,
    q_range: IndexRange,
) -> Result<IndexRange, String> {
    if q_heads == 0 || kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(format!(
            "invalid attention geometry: q_heads={q_heads}, kv_heads={kv_heads}"
        ));
    }
    if q_range.end <= q_range.start || q_range.end > q_heads {
        return Err(format!(
            "invalid attention q_range {:?} for q_heads={q_heads}",
            q_range
        ));
    }
    let g = q_heads / kv_heads;
    let kv_start = q_range.start / g;
    let kv_end = (q_range.end - 1) / g + 1;
    let kv_len = kv_end - kv_start;
    match kv_len {
        1 => Ok(IndexRange::new(kv_start, kv_end)),
        2 => {
            let boundary = (kv_start + 1) * g;
            let left = boundary - q_range.start;
            let right = q_range.end - boundary;
            if left == right {
                Ok(IndexRange::new(kv_start, kv_end))
            } else {
                Err(format!(
                    "attention q_range {:?} straddles KV boundary {boundary} asymmetrically ({left} vs {right}) for GQA group={g}",
                    q_range
                ))
            }
        }
        _ => {
            if q_range.start.is_multiple_of(g) && q_range.end.is_multiple_of(g) {
                Ok(IndexRange::new(kv_start, kv_end))
            } else {
                Err(format!(
                    "attention q_range {:?} spans {kv_len} KV heads without aligning to GQA group={g}",
                    q_range
                ))
            }
        }
    }
}

/// Minimum Q-head slice step required for K-axis (`k_align`) and N-axis
/// (`ATTENTION_BASE_N_ALIGN`) weight slicing on `layer`.
pub fn attention_q_head_align(layer: &AttentionLayerGeometry, k_align: u64) -> Option<u64> {
    if layer.q_heads == 0
        || layer.kv_heads == 0
        || layer.head_dim == 0
        || layer.query_row_stride == 0
        || !layer.q_heads.is_multiple_of(layer.kv_heads)
    {
        return None;
    }
    let k_align = k_align.max(1);
    let q_o_align = match layer.output_projection {
        AttentionOutputProjection::Full => k_align / gcd_u64(k_align, layer.head_dim),
        AttentionOutputProjection::GroupedLowRank { groups, rank } => {
            let groups = groups.get();
            let rank = rank.get();
            if !layer.q_heads.is_multiple_of(groups) {
                return None;
            }
            let heads_per_group = layer.q_heads / groups;
            let group_k_align = k_align / gcd_u64(k_align, rank);
            heads_per_group.checked_mul(group_k_align)?
        }
    };
    let q_n_align = ATTENTION_BASE_N_ALIGN / gcd_u64(ATTENTION_BASE_N_ALIGN, layer.query_row_stride);
    let mut unit = lcm_u64(q_o_align, q_n_align);
    if layer.query_keys_absorbed {
        let qk_n_align = ATTENTION_BASE_N_ALIGN / gcd_u64(ATTENTION_BASE_N_ALIGN, layer.head_dim);
        unit = lcm_u64(unit, qk_n_align);
    }
    (unit > 0).then_some(unit)
}

/// Validate a single rank's `q_range` against `layer` (exact GQA mapping,
/// `GroupedLowRank` group boundaries, `k_align`, and `ATTENTION_BASE_N_ALIGN`)
/// and return its exact required `kv_range`.
pub fn validate_attention_q_range_for_layer(
    layer: &AttentionLayerGeometry,
    q_range: IndexRange,
    k_align: u64,
) -> Result<IndexRange, String> {
    let kv_range = expected_attention_kv_range(layer.q_heads, layer.kv_heads, q_range)?;
    if q_range.start == 0 && q_range.end == layer.q_heads {
        return Ok(kv_range);
    }
    let k_align = k_align.max(1);
    let q_len = q_range.len();
    match layer.output_projection {
        AttentionOutputProjection::Full => {
            if !(q_range.start * layer.head_dim).is_multiple_of(k_align)
                || !(q_len * layer.head_dim).is_multiple_of(k_align)
            {
                return Err(format!(
                    "attention q_range {:?} violates k_align={k_align} (head_dim={})",
                    q_range, layer.head_dim
                ));
            }
        }
        AttentionOutputProjection::GroupedLowRank { groups, rank } => {
            let groups = groups.get();
            let rank = rank.get();
            if !layer.q_heads.is_multiple_of(groups) {
                return Err(format!(
                    "invalid grouped output geometry: groups={groups}, rank={rank}, q_heads={}",
                    layer.q_heads
                ));
            }
            let heads_per_group = layer.q_heads / groups;
            if !q_range.start.is_multiple_of(heads_per_group)
                || !q_len.is_multiple_of(heads_per_group)
            {
                return Err(format!(
                    "attention q_range {:?} does not align to grouped output heads_per_group={heads_per_group}",
                    q_range
                ));
            }
            let g_start = q_range.start / heads_per_group;
            let g_len = q_len / heads_per_group;
            if !(g_start * rank).is_multiple_of(k_align) || !(g_len * rank).is_multiple_of(k_align) {
                return Err(format!(
                    "grouped attention output [{g_start}..{}) violates k_align={k_align} (rank={rank})",
                    g_start + g_len
                ));
            }
        }
    }
    let q_row_start = q_range.start * layer.query_row_stride;
    let q_row_len = q_len * layer.query_row_stride;
    if !q_row_start.is_multiple_of(ATTENTION_BASE_N_ALIGN)
        || (!q_row_len.is_multiple_of(ATTENTION_BASE_N_ALIGN) && q_range.end != layer.q_heads)
    {
        return Err(format!(
            "attention query slice [{q_row_start}..{}) violates BASE_N_ALIGN={ATTENTION_BASE_N_ALIGN}",
            q_row_start + q_row_len
        ));
    }
    if layer.query_keys_absorbed {
        let qk_start = q_range.start * layer.head_dim;
        let qk_len = q_len * layer.head_dim;
        if !qk_start.is_multiple_of(ATTENTION_BASE_N_ALIGN)
            || (!qk_len.is_multiple_of(ATTENTION_BASE_N_ALIGN) && q_range.end != layer.q_heads)
        {
            return Err(format!(
                "absorbed query keys slice [{qk_start}..{}) violates BASE_N_ALIGN={ATTENTION_BASE_N_ALIGN}",
                qk_start + qk_len
            ));
        }
    }
    if kv_range.start != 0 || kv_range.end != layer.kv_heads {
        let kv_row_start = kv_range.start * layer.head_dim;
        let kv_row_len = kv_range.len() * layer.head_dim;
        if !kv_row_start.is_multiple_of(ATTENTION_BASE_N_ALIGN)
            || (!kv_row_len.is_multiple_of(ATTENTION_BASE_N_ALIGN) && kv_range.end != layer.kv_heads)
        {
            return Err(format!(
                "attention KV slice [{kv_row_start}..{}) violates BASE_N_ALIGN={ATTENTION_BASE_N_ALIGN}",
                kv_row_start + kv_row_len
            ));
        }
    }
    Ok(kv_range)
}

/// Single-owner validation of an attention `(q_ranges, kv_ranges)` partition
/// across `expected_ranks` for all distinct `layers` in a model.
pub fn validate_attention_head_partition(
    layers: &[AttentionLayerGeometry],
    q_ranges: &[IndexRange],
    kv_ranges: &[IndexRange],
    kv_replicated: bool,
    expected_ranks: usize,
    k_align: u64,
) -> Result<(), String> {
    if q_ranges.len() != expected_ranks || kv_ranges.len() != expected_ranks {
        return Err(format!(
            "attention partition rank mismatch: q={} kv={} expected={expected_ranks}",
            q_ranges.len(),
            kv_ranges.len()
        ));
    }
    let Some(primary) = layers.first() else {
        return Err("attention partition requires at least one layer geometry".into());
    };
    let all_q_replicated = kv_replicated
        && q_ranges
            .iter()
            .all(|qr| qr.start == 0 && qr.end == primary.q_heads)
        && kv_ranges
            .iter()
            .all(|kvr| kvr.start == 0 && kvr.end == primary.kv_heads);
    if all_q_replicated {
        return Ok(());
    }
    let mut q_cursor = 0u64;
    let mut kv_cursor = 0u64;
    for r in 0..expected_ranks {
        let qr = q_ranges[r];
        let kvr = kv_ranges[r];
        if qr.start != q_cursor || qr.end <= qr.start || qr.end > primary.q_heads {
            return Err(format!(
                "rank {r} attention q_range {:?} breaks disjoint partition of [0, {}) at {q_cursor}",
                qr, primary.q_heads
            ));
        }
        q_cursor = qr.end;
        let expected_primary_kv = validate_attention_q_range_for_layer(primary, qr, k_align)
            .map_err(|e| format!("rank {r} primary layer: {e}"))?;
        if kvr != expected_primary_kv {
            return Err(format!(
                "rank {r} attention kv_range {:?} != expected {:?} for q_range {:?}",
                kvr, expected_primary_kv, qr
            ));
        }
        if !kv_replicated {
            if kvr.start != kv_cursor || kvr.end <= kvr.start {
                return Err(format!(
                    "rank {r} non-replicated kv_range {:?} breaks disjoint partition at {kv_cursor}",
                    kvr
                ));
            }
            kv_cursor = kvr.end;
        }
        for (layer_idx, layer) in layers.iter().enumerate().skip(1) {
            if layer.q_heads != primary.q_heads {
                return Err(format!(
                    "layer {layer_idx} q_heads {} disagrees with primary {} under sharded attention",
                    layer.q_heads, primary.q_heads
                ));
            }
            validate_attention_q_range_for_layer(layer, qr, k_align)
                .map_err(|e| format!("rank {r} layer {layer_idx}: {e}"))?;
        }
    }
    if q_cursor != primary.q_heads {
        return Err(format!(
            "attention q_ranges cover {q_cursor}, expected {}",
            primary.q_heads
        ));
    }
    if !kv_replicated && kv_cursor != primary.kv_heads {
        return Err(format!(
            "attention kv_ranges cover {kv_cursor}, expected {}",
            primary.kv_heads
        ));
    }
    Ok(())
}
/// Model FFN/MoE architecture classification.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum MoeArch {
    /// Dense-FFN-only transformer without routed experts.
    #[default]
    DenseOnly,
    /// Model containing routed MoE expert layers.
    Routed(MoeGeometry),
}

impl MoeArch {
    pub const fn as_ref(&self) -> Option<&MoeGeometry> {
        match self {
            Self::DenseOnly => None,
            Self::Routed(m) => Some(m),
        }
    }

    pub fn as_mut(&mut self) -> Option<&mut MoeGeometry> {
        match self {
            Self::DenseOnly => None,
            Self::Routed(m) => Some(m),
        }
    }

    pub const fn is_routed(&self) -> bool {
        matches!(self, Self::Routed(_))
    }
}

/// Sequence mixer architecture classification.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum MixerArch {
    /// Pure attention sequence mixers.
    #[default]
    AttentionOnly,
    /// Hybrid attention + `GatedDelta` recurrent mixers.
    HybridRecurrent(RecurrentGeometry),
}

impl MixerArch {
    pub const fn as_ref(&self) -> Option<&RecurrentGeometry> {
        match self {
            Self::AttentionOnly => None,
            Self::HybridRecurrent(r) => Some(r),
        }
    }

    pub const fn is_recurrent(&self) -> bool {
        matches!(self, Self::HybridRecurrent(_))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelGeometry {
    pub hidden: u64,
    pub ffn_intermediate: u64,
    pub kv_heads: u64,
    pub q_heads: u64,
    pub layers: u64,
    pub vocab: u64,
    /// Effective stored weight bytes per parameter (`> 0`, e.g. `0.5625` for Q4_K,
    /// `1.0` for FP8, `2.0` for BF16).
    pub weight_bytes_per_elem: PositiveF64,
    /// Universal K-axis slicing alignment in elements (e.g. `256`).
    pub k_align: u64,
    /// Activation bytes per element in AllReduce (typically `2` for BF16/FP16).
    pub activation_bytes_per_elem: u64,
    /// Number of AllReduces per transformer layer (typically `2`: post-attn + post-FFN).
    pub allreduces_per_layer: u64,
    /// Explicit per-head dimension (`> 0`, always known from model config).
    pub head_dim: NonZeroU64,
    /// Whether `lm_head` shares weights with the token embedding table.
    pub tied_embeddings: bool,
    /// MoE architecture (`DenseOnly` or `Routed(MoeGeometry)`).
    #[serde(default)]
    pub moe: MoeArch,
    /// Shared-expert intermediate width (`0` when the model has no shared
    /// expert alongside its routed MoE experts).
    #[serde(default)]
    pub moe_shared_intermediate: u64,
    /// Sequence mixer architecture (`AttentionOnly` or `HybridRecurrent(RecurrentGeometry)`).
    #[serde(default)]
    pub mixer: MixerArch,
    /// Exact count of dense FFN layers (`layers` for pure dense models; e.g.
    /// `3` on hybrid models with 3 leading dense layers + routed MoE layers).
    pub dense_ffn_layers: u64,
    /// Deduplicated physical weight-bearing layer counts stored in VRAM
    /// (equals `PhysicalWeightLayers::uniform(layers)` when every logical layer
    /// owns distinct physical weights).
    pub physical_weight_layers: PhysicalWeightLayers,
    /// Non-empty distinct attention layer geometries across the model's decoder blocks.
    pub attention_layers: AttentionLayers,
    /// Weight matrix gating per dense FFN layer (`Plain` = 2, `Gated` = 3).
    #[serde(default)]
    pub ffn_gating: FfnGating,
    /// Weight matrix gating per shared MoE expert layer (`Plain` = 2, `Gated` = 3).
    #[serde(default)]
    pub moe_shared_gating: FfnGating,
    /// Extra replicated non-sharded decoder weights held on every rank (e.g.
    /// MoE routers `[E, H]`, per-expert output norms `[E, H]` in streamed EP,
    /// and sublayer/head RMSNorm weights).
    #[serde(default)]
    pub extra_replicated_weight_bytes: u64,
    /// Rank-0-only auxiliary resident weights (e.g. speculative drafter or
    /// vision projector weights owned exclusively by rank 0).
    #[serde(default)]
    pub rank0_auxiliary_weight_bytes: u64,
    /// Whether rank 0 must hold the full unsharded `Target::Output` (`lm_head`)
    /// table even when `!tied_embeddings` (e.g. a rank-0 speculative drafter
    /// without its own output projection sharing `Target::Output`).
    #[serde(default)]
    pub rank0_full_lm_head: bool,
    /// Rank-0-only unsharded KV/state bytes (e.g. speculative drafter
    /// `head_state`), excluded from KV-head sharding across ranks `1..P` and
    /// added directly onto rank 0's KV budget.
    #[serde(default)]
    pub rank0_unsharded_kv_bytes: u64,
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
        let weight_bytes_per_elem = PositiveF64::try_new(weight_bytes_per_elem)
            .expect("invariant violated: weight_bytes_per_elem must be finite and positive");
        let head_dim = NonZeroU64::new(
            hidden
                .checked_div(q_heads)
                .expect("invariant violated: ModelGeometry::dense requires q_heads > 0"),
        )
        .expect("invariant violated: ModelGeometry::dense derived head_dim == 0");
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
            head_dim,
            tied_embeddings: false,
            moe: MoeArch::DenseOnly,
            moe_shared_intermediate: 0,
            mixer: MixerArch::AttentionOnly,
            dense_ffn_layers: layers,
            physical_weight_layers: PhysicalWeightLayers::uniform(layers),
            attention_layers: AttentionLayers::uniform(q_heads, kv_heads, head_dim),
            ffn_gating: FfnGating::Gated,
            moe_shared_gating: FfnGating::Gated,
            extra_replicated_weight_bytes: 0,
            rank0_auxiliary_weight_bytes: 0,
            rank0_full_lm_head: false,
            rank0_unsharded_kv_bytes: 0,
        }
    }

    /// Update a uniform model's head dimension together with its `attention_layers`.
    pub fn set_uniform_head_dim(&mut self, head_dim: NonZeroU64) {
        self.head_dim = head_dim;
        self.attention_layers = AttentionLayers::uniform(self.q_heads, self.kv_heads, head_dim);
    }

    /// Update dense FFN layer count together with `physical_weight_layers.ffn`.
    pub fn set_dense_ffn_layers(&mut self, dense_ffn_layers: u64) {
        self.dense_ffn_layers = dense_ffn_layers;
        self.physical_weight_layers.ffn = dense_ffn_layers;
    }

    /// Number of weight matrices per dense FFN layer (`2` for plain, `3` for gated).
    pub const fn effective_ffn_matrices(&self) -> u64 {
        self.ffn_gating.matrices()
    }

    /// Number of weight matrices per shared MoE expert layer (`2` for plain, `3` for gated).
    pub const fn effective_moe_shared_matrices(&self) -> u64 {
        self.moe_shared_gating.matrices()
    }

    /// Logical count of dense FFN layers.
    pub const fn effective_ffn_layers(&self) -> u64 {
        self.dense_ffn_layers
    }

    /// Unique physical attention/mixer weight layers stored in VRAM.
    pub const fn attention_weight_layers(&self) -> u64 {
        self.physical_weight_layers.attention
    }

    /// Unique physical dense FFN weight layers stored in VRAM.
    pub const fn ffn_weight_layers(&self) -> u64 {
        self.physical_weight_layers.ffn
    }

    /// Unique physical routed MoE weight layers stored in VRAM.
    pub const fn moe_routed_weight_layers(&self) -> u64 {
        self.physical_weight_layers.moe_routed
    }

    /// Unique physical shared MoE expert weight layers stored in VRAM.
    pub const fn moe_shared_weight_layers(&self) -> u64 {
        self.physical_weight_layers.moe_shared
    }

    /// Distinct attention layer geometries for this model.
    pub fn effective_attention_layers(&self) -> &[AttentionLayerGeometry] {
        self.attention_layers.as_slice()
    }

    /// Per-head dimension (`> 0`).
    pub const fn effective_head_dim(&self) -> u64 {
        self.head_dim.get()
    }

    /// Stored bytes per single FFN intermediate column across one layer
    /// (`matrices * hidden * weight_bytes_per_elem`).
    pub fn ffn_column_bytes_per_layer(&self) -> f64 {
        self.effective_ffn_matrices() as f64
            * self.hidden as f64
            * self.weight_bytes_per_elem.get()
    }

    /// FLOPs per token row per single FFN intermediate column across one layer
    /// (`2 * matrices * hidden`).
    pub fn ffn_column_flops_per_layer(&self) -> f64 {
        2.0 * self.effective_ffn_matrices() as f64 * self.hidden as f64
    }

    /// Total stored FFN weight bytes across all unique physical dense FFN layers.
    pub fn total_ffn_bytes(&self) -> u64 {
        (self.ffn_weight_layers() as f64
            * self.ffn_intermediate as f64
            * self.ffn_column_bytes_per_layer())
        .ceil() as u64
    }

    fn attention_bytes_for_layers(&self, layer_count: u64) -> u64 {
        let hd = self.effective_head_dim() as f64;
        let h = self.hidden as f64;
        let per_layer_elems =
            2.0 * h * (self.q_heads as f64 * hd) + 2.0 * h * (self.kv_heads as f64 * hd);
        (layer_count as f64 * per_layer_elems * self.weight_bytes_per_elem.get()).ceil() as u64
    }

    /// Total stored attention weight bytes across all unique physical attention
    /// layers (Q, K, V, O).
    pub fn total_attention_bytes(&self) -> u64 {
        self.attention_bytes_for_layers(self.attention_weight_layers())
    }

    /// Attention weight bytes read from HBM across all logical forward visits.
    fn step_attention_bytes(&self) -> u64 {
        self.attention_bytes_for_layers(self.layers)
    }

    /// Dense weight bytes read from HBM across all logical forward visits
    /// (identical to [`Self::resident_weight_bytes`] when no weights are shared
    /// across visits).
    fn step_dense_weight_bytes(&self) -> u64 {
        let ffn = (self.layers as f64
            * self.ffn_intermediate as f64
            * self.ffn_column_bytes_per_layer())
        .ceil() as u64;
        let shared = if self.moe.is_routed() && self.moe_shared_intermediate > 0 {
            self.layers.saturating_mul(
                MoeGeometry::shared_expert_bytes_per_layer_with_gating(
                    self.hidden,
                    self.moe_shared_intermediate,
                    self.weight_bytes_per_elem,
                    self.moe_shared_gating,
                ),
            )
        } else {
            0
        };
        self.step_attention_bytes()
            .saturating_add(ffn)
            .saturating_add(self.lm_head_bytes())
            .saturating_add(self.embed_bytes())
            .saturating_add(shared)
    }

    /// Stored LM head weight bytes (`vocab * hidden`).
    pub fn lm_head_bytes(&self) -> u64 {
        (self.vocab as f64 * self.hidden as f64 * self.weight_bytes_per_elem.get()).ceil() as u64
    }

    /// Stored token embedding table bytes (`0` when `tied_embeddings`).
    pub fn embed_bytes(&self) -> u64 {
        if self.tied_embeddings {
            0
        } else {
            self.lm_head_bytes()
        }
    }

    /// Total resident model weight bytes across all unique physical layers,
    /// LM head, and embeddings (dense FFN view).
    pub fn total_weight_bytes(&self) -> u64 {
        self.total_attention_bytes()
            .saturating_add(self.total_ffn_bytes())
            .saturating_add(self.lm_head_bytes())
            .saturating_add(self.embed_bytes())
    }

    /// Stored bytes across all unique physical MoE layers for resident routed +
    /// shared experts when `self.moe` is resident (`is_resident_moe()`), or
    /// `None` for dense / streamed MoE models.
    fn moe_resident_bytes(&self) -> Option<u64> {
        let moe = self.moe.as_ref().filter(|m| m.is_resident_moe())?;
        Some(
            self.moe_routed_weight_layers()
                .saturating_mul(moe.routed_experts)
                .saturating_mul(moe.expert_bytes)
                .saturating_add(self.moe_shared_bytes()),
        )
    }

    /// Stored bytes across all unique physical shared-expert layers for any
    /// configured shared MoE expert.
    fn moe_shared_bytes(&self) -> u64 {
        if !self.moe.is_routed() || self.moe_shared_intermediate == 0 {
            return 0;
        }
        self.moe_shared_weight_layers().saturating_mul(
            MoeGeometry::shared_expert_bytes_per_layer_with_gating(
                self.hidden,
                self.moe_shared_intermediate,
                self.weight_bytes_per_elem,
                self.moe_shared_gating,
            ),
        )
    }

    /// Whether step compute/memory pricing replaces dense FFN with MoE active
    /// experts (true for resident MoE models, bank-streamed MoE models, and
    /// pure-MoE models with `ffn_intermediate == 0`).
    fn uses_moe_compute(&self) -> bool {
        self.moe.as_ref().is_some_and(|m| {
            m.is_resident_moe() || m.is_bank_streamed() || self.ffn_intermediate == 0
        })
    }

    /// Single-owner resident model weight bytes across all unique physical
    /// layers, LM head, and embeddings: incorporates resident MoE replacement
    /// (replacing dense FFN), includes any resident shared MoE expert on
    /// streamed models, and excludes per-sequence sharded recurrent state
    /// (`RecurrentGeometry::total_sharded_state_bytes`).
    pub fn resident_weight_bytes(&self) -> u64 {
        let non_ffn = self
            .total_attention_bytes()
            .saturating_add(self.lm_head_bytes())
            .saturating_add(self.embed_bytes())
            .saturating_add(self.extra_replicated_weight_bytes)
            .saturating_add(self.rank0_auxiliary_weight_bytes);
        if let Some(moe_bytes) = self.moe_resident_bytes() {
            non_ffn.saturating_add(moe_bytes)
        } else {
            non_ffn
                .saturating_add(self.total_ffn_bytes())
                .saturating_add(self.moe_shared_bytes())
        }
    }

    /// Active `(dec_bytes, dec_flops, pre_bytes, pre_flops)` for the MoE sublayers
    /// across all logical layers (`0.0` when `self.moe` is `DenseOnly`), using the
    /// same grouped tile height as [`price_expert_owned`].
    fn moe_active_work(&self, prefill_rows: u64) -> (f64, f64, f64, f64) {
        let MoeArch::Routed(moe) = &self.moe else {
            return (0.0, 0.0, 0.0, 0.0);
        };
        let layers = self.layers as f64;
        let e_total = moe.routed_experts.max(1) as f64;
        let k = moe.selected_experts.min(moe.routed_experts.max(1)) as f64;
        let shared_b_layer = MoeGeometry::shared_expert_bytes_per_layer_with_gating(
            self.hidden,
            self.moe_shared_intermediate,
            self.weight_bytes_per_elem,
            self.moe_shared_gating,
        ) as f64;
        let shared_f_layer = MoeGeometry::shared_expert_flops_per_row_with_gating(
            self.hidden,
            self.moe_shared_intermediate,
            self.moe_shared_gating,
        );
        let expert_f_layer = moe.expert_flops_per_row(self.hidden, self.weight_bytes_per_elem);
        let dec_b = layers * (k * moe.expert_bytes as f64 + shared_b_layer);
        let dec_f = layers * (k * expert_f_layer + shared_f_layer);

        let rows = prefill_rows.max(1);
        let p_hit = (k / e_total).clamp(0.0, 1.0);
        let pre_active = e_total * binomial_prob_positive(rows, p_hit);
        let padded_tokens = e_total
            * expected_binomial_tiles(rows, p_hit, ROUTED_TILE_ROWS)
            * ROUTED_TILE_ROWS as f64;
        let pre_b = layers * (pre_active * moe.expert_bytes as f64 + shared_b_layer);
        let pre_f = layers * ((padded_tokens / rows as f64) * expert_f_layer + shared_f_layer);
        (dec_b, dec_f, pre_b, pre_f)
    }

    /// Full-step `(dec_bytes, dec_flops, pre_bytes, pre_flops)` across all
    /// logical attention, FFN/MoE, LM head, and embedding visits.
    fn step_work(&self, prefill_rows: u64) -> (f64, f64, f64, f64) {
        if self.uses_moe_compute() {
            let non_ffn_b = (self
                .step_attention_bytes()
                .saturating_add(self.lm_head_bytes())
                .saturating_add(self.embed_bytes())) as f64;
            let ffn_flops = self.effective_ffn_layers() as f64
                * self.ffn_intermediate as f64
                * self.ffn_column_flops_per_layer();
            let non_ffn_f = (self.total_row_flops() - ffn_flops).max(0.0);
            let (moe_dec_b, moe_dec_f, moe_pre_b, moe_pre_f) = self.moe_active_work(prefill_rows);
            (
                non_ffn_b + moe_dec_b,
                non_ffn_f + moe_dec_f,
                non_ffn_b + moe_pre_b,
                non_ffn_f + moe_pre_f,
            )
        } else {
            let w = self.step_dense_weight_bytes() as f64;
            let shared_f = if self.moe.is_routed() {
                self.layers as f64
                    * MoeGeometry::shared_expert_flops_per_row_with_gating(
                        self.hidden,
                        self.moe_shared_intermediate,
                        self.moe_shared_gating,
                    )
            } else {
                0.0
            };
            let f = self.total_row_flops() + shared_f;
            (w, f, w, f)
        }
    }

    /// Total matmul FLOPs per token row across all layers and LM head
    /// (`2 * active_weight_elements`).
    pub fn total_row_flops(&self) -> f64 {
        let hd = self.effective_head_dim() as f64;
        let h = self.hidden as f64;
        let attn_elems =
            2.0 * h * (self.q_heads as f64 * hd) + 2.0 * h * (self.kv_heads as f64 * hd);
        let ffn_elems = self.effective_ffn_matrices() as f64 * h * self.ffn_intermediate as f64;
        let lm_elems = self.vocab as f64 * h;
        2.0 * (self.layers as f64 * attn_elems
            + self.effective_ffn_layers() as f64 * ffn_elems
            + lm_elems)
    }

    /// Total AllReduce collectives per forward step (`layers * allreduces_per_layer`).
    pub fn total_allreduces(&self) -> u64 {
        self.layers.saturating_mul(self.allreduces_per_layer)
    }
}

/// A synthetic scenario must be requested explicitly. Uniform top-k means
/// each row selects a uniform subset, independently of other rows. Prices
/// are for this model's resource envelopes, never a measured route trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoutingScenario {
    IndependentUniformTopK,
}

/// Exogenous E3 routing assumption for MoE placement comparison.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoutingAssumption {
    /// No routing scenario declared; MoE placement pricing emits
    /// `PlacementObligation::RoutedWorkload`.
    #[default]
    Unspecified,
    /// Explicit synthetic routing scenario requested by the caller.
    Scenario(RoutingScenario),
}

impl RoutingAssumption {
    pub const fn is_specified(self) -> bool {
        matches!(self, Self::Scenario(_))
    }
}

/// Exogenous E1 phase-weight specification for comparing decode vs prefill.
///
/// Eliminates the `(0.0, 0.0)` unspecified sentinel and invalid/negative/zero-sum
/// weights by construction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum WorkloadMix {
    /// No phase counts observed. Require the same placement to dominate on
    /// both decode (`M = 1`) and prefill (`M = prefill_rows`) endpoints.
    #[default]
    DominanceOverBothPhases,
    /// Normalized non-negative phase weights summing to `1.0`.
    Weighted {
        decode: NonNegativeF64,
        prefill: NonNegativeF64,
    },
}

impl WorkloadMix {
    /// Validate and normalize `(decode_weight, prefill_weight)` into a positive-sum mix.
    pub fn try_weighted(decode_weight: f64, prefill_weight: f64) -> Result<Self, InvalidRate> {
        let d = NonNegativeF64::try_new(decode_weight)?.get();
        let p = NonNegativeF64::try_new(prefill_weight)?.get();
        let sum = PositiveF64::try_new(d + p)?.get();
        Ok(Self::Weighted {
            decode: NonNegativeF64::try_new(d / sum)?,
            prefill: NonNegativeF64::try_new(p / sum)?,
        })
    }

    /// Construct a validated normalized phase mix, panicking if invalid or zero-sum.
    pub fn weighted(decode_weight: f64, prefill_weight: f64) -> Self {
        Self::try_weighted(decode_weight, prefill_weight)
            .expect("invariant violated: WorkloadMix weights must be finite, non-negative, and sum > 0")
    }

    pub fn decode_only() -> Self {
        Self::weighted(1.0, 0.0)
    }

    pub fn prefill_only() -> Self {
        Self::weighted(0.0, 1.0)
    }

    pub const fn normalized_weights(self) -> Option<(f64, f64)> {
        match self {
            Self::DominanceOverBothPhases => None,
            Self::Weighted { decode, prefill } => Some((decode.get(), prefill.get())),
        }
    }
}

/// Relative phase counts and the supplied routing scenario.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkloadPrior {
    #[serde(default)]
    pub routing: RoutingAssumption,
    #[serde(default)]
    pub mix: WorkloadMix,
    /// Representative prefill chunk size in rows (e.g. `512` or `2048`).
    pub prefill_rows: u64,
}

impl WorkloadPrior {
    /// One prompt of this size followed by the stated number of decode steps.
    /// When both `prefill_rows == 0` and `decode_steps == 0`, yields
    /// [`WorkloadMix::DominanceOverBothPhases`].
    pub fn request(prefill_rows: u64, decode_steps: u64) -> Self {
        let prefill_w = if prefill_rows == 0 { 0.0 } else { 1.0 };
        let decode_w = decode_steps as f64;
        let mix = if prefill_w == 0.0 && decode_w == 0.0 {
            WorkloadMix::DominanceOverBothPhases
        } else {
            WorkloadMix::weighted(decode_w, prefill_w)
        };
        Self {
            routing: RoutingAssumption::Unspecified,
            mix,
            prefill_rows,
        }
    }

    /// Explicit weighted mix with representative `prefill_rows`.
    pub fn weighted(decode_weight: f64, prefill_weight: f64, prefill_rows: u64) -> Self {
        Self {
            routing: RoutingAssumption::Unspecified,
            mix: WorkloadMix::weighted(decode_weight, prefill_weight),
            prefill_rows,
        }
    }

    /// No phase counts have been observed. Require the same placement at
    /// both extremes instead of evaluating a guessed mixture.
    pub const fn unspecified(prefill_rows: u64) -> Self {
        Self {
            routing: RoutingAssumption::Unspecified,
            mix: WorkloadMix::DominanceOverBothPhases,
            prefill_rows,
        }
    }

    /// Declare the independent uniform routing scenario for this comparison.
    pub const fn uniform_scenario(mut self) -> Self {
        self.routing = RoutingAssumption::Scenario(RoutingScenario::IndependentUniformTopK);
        self
    }

    /// Normalized `(decode_weight, prefill_weight)` summing to `1.0`, or `None`
    /// under [`WorkloadMix::DominanceOverBothPhases`].
    pub const fn normalized_weights(&self) -> Option<(f64, f64)> {
        self.mix.normalized_weights()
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

/// Rank owning the full shared MoE expert when the model has one and executes
/// in `ExpertOwned` or multi-rank streamed EP mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SharedExpertOwner {
    /// Model has no shared expert (or single-rank execution requires no peer ownership).
    #[default]
    NoneInModel,
    /// Active rank index owning the full shared expert.
    Rank(usize),
}

impl SharedExpertOwner {
    pub const fn rank(self) -> Option<usize> {
        match self {
            Self::NoneInModel => None,
            Self::Rank(r) => Some(r),
        }
    }
}

/// Distinct resident cuts and streamed bank labels remain visible when
/// the same ordered devices can execute several equally priced layouts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpertOwnership {
    Resident(ExpertPlacement),
    Streamed {
        ranges: Vec<IndexRange>,
        shared_owner: SharedExpertOwner,
    },
}

impl Default for ExpertOwnership {
    fn default() -> Self {
        Self::Resident(ExpertPlacement::Replicated)
    }
}

/// Evidence still needed to order the feasible placements.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlacementObligation {
    DeviceRates { device: usize },
    Projection { devices: Vec<usize>, reason: String },
    /// Static minimizers failed projection. Other partitions could fit.
    FfnProjection { devices: Vec<usize> },
    CollectiveRates { devices: Vec<usize> },
    StreamedTransfer { devices: Vec<usize> },
    RoutedWorkload { devices: Vec<usize> },
    PhaseTime { devices: Vec<usize> },
    WorkloadMix { prefill: Vec<usize>, decode: Vec<usize> },
    /// Equal service can hide distinct ownership even on the same devices.
    EqualCost { placements: Vec<(Vec<usize>, ExpertOwnership)> },
}

impl fmt::Display for PlacementObligation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlacementError {
    /// Feasibility and relative performance are different claims.
    Unresolved { obligations: Vec<PlacementObligation> },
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
            Self::Unresolved { obligations } => write!(f, "placement order unresolved {obligations:?}"),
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

/// Whether 0-AllReduce replicated prefill is priced for a full-model-overlap fit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum ReplicatedPrefill {
    #[default]
    Unavailable,
    Available(PositiveF64),
}

/// Whether 100% small-model replication fits on every active GPU alongside KV.
/// Makes "does not fit yet has replicated prefill seconds" unrepresentable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum FullModelOverlap {
    #[default]
    DoesNotFit,
    Fits {
        replicated_prefill: ReplicatedPrefill,
    },
}

impl FullModelOverlap {
    pub const fn fits(self) -> bool {
        matches!(self, Self::Fits { .. })
    }

    pub const fn replicated_prefill_seconds(self) -> Option<f64> {
        match self {
            Self::Fits {
                replicated_prefill: ReplicatedPrefill::Available(s),
            } => Some(s.get()),
            Self::DoesNotFit
            | Self::Fits {
                replicated_prefill: ReplicatedPrefill::Unavailable,
            } => None,
        }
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
    /// Whether 100% model replication fits in every active GPU's VRAM alongside KV
    /// (and whether 0-AllReduce replicated prefill is priced).
    pub full_model_overlap: FullModelOverlap,
}

impl BreakEvenAnalysis {
    pub fn decode_speedup(&self) -> Option<f64> {
        (self.single_gpu_decode_seconds > 0.0 && self.multi_gpu_decode_seconds > 0.0)
            .then(|| self.single_gpu_decode_seconds / self.multi_gpu_decode_seconds)
    }

    pub const fn full_model_overlap_fits(&self) -> bool {
        self.full_model_overlap.fits()
    }
}

/// Explicit status of a [`PlacementPlan`]'s comparative break-even analysis.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum SingleGpuComparison {
    /// Required device rates, routing scenario, transfer service, or projection
    /// obligations remain unresolved; no comparative speedup claim is asserted.
    #[default]
    PendingObligations,
    /// Fully priced link-inclusive comparison against the fastest single GPU.
    Compared(BreakEvenAnalysis),
}

impl SingleGpuComparison {
    pub const fn compared(&self) -> Option<&BreakEvenAnalysis> {
        match self {
            Self::PendingObligations => None,
            Self::Compared(be) => Some(be),
        }
    }

    pub fn compared_mut(&mut self) -> Option<&mut BreakEvenAnalysis> {
        match self {
            Self::PendingObligations => None,
            Self::Compared(be) => Some(be),
        }
    }

    pub const fn is_compared(&self) -> bool {
        matches!(self, Self::Compared(_))
    }
}

/// Placement-owned execution mode for `GatedDelta` recurrent mixers.
///
/// Unrepresentable invalid states (e.g. "sharded without ranges" or
/// "replicated with ranges") are eliminated by construction.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecurrentPlacement {
    /// Every active rank holds the full recurrent mixer weights and state
    /// (zero recurrent AllReduces).
    #[default]
    Replicated,
    /// Active ranks hold disjoint, aligned `(key_heads, value_heads)` ranges
    /// chosen and priced during placement.
    Sharded {
        ranges: Vec<(IndexRange, IndexRange)>,
    },
}

impl RecurrentPlacement {
    /// `true` iff placement selected head-sharded recurrent mixers.
    pub fn is_sharded(&self) -> bool {
        matches!(self, Self::Sharded { .. })
    }

    /// The per-rank `(key_heads, value_heads)` ranges when sharded.
    pub fn ranges(&self) -> Option<&[(IndexRange, IndexRange)]> {
        match self {
            Self::Replicated => None,
            Self::Sharded { ranges } => Some(ranges),
        }
    }
}

/// Placement-owned execution mode for MoE routed and shared experts.
///
/// Unrepresentable invalid states (e.g. "expert-owned without disjoint ranges"
/// or "feature-split without intermediate ranges") are eliminated by
/// construction.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExpertPlacement {
    /// Every active rank holds the full routed and shared expert weights
    /// (zero MoE AllReduces).
    #[default]
    Replicated,
    /// Active ranks split each expert's intermediate axis `F` (and optional
    /// shared expert intermediate axis) into contiguous aligned ranges,
    /// reducing partial sums via AllReduce.
    FeatureSplit {
        ranges: Vec<IndexRange>,
        shared_ranges: Vec<IndexRange>,
    },
    /// Active ranks own disjoint contiguous subsets of routed experts
    /// (`0..experts`) at full intermediate width `F`, with the optional shared
    /// expert owned in full by `shared_owner`, reducing partial sums via
    /// `1x [M, H]` AllReduce.
    ExpertOwned {
        expert_ranges: Vec<IndexRange>,
        shared_owner: SharedExpertOwner,
    },
}

impl ExpertPlacement {
    /// `true` iff placement selected disjoint expert ownership (`E`-split).
    pub fn is_expert_owned(&self) -> bool {
        matches!(self, Self::ExpertOwned { .. })
    }

    /// `true` iff placement selected intermediate-axis feature splitting (`F`-split).
    pub fn is_feature_split(&self) -> bool {
        matches!(self, Self::FeatureSplit { .. })
    }

    /// `true` iff placement selected replicated experts.
    pub fn is_replicated(&self) -> bool {
        matches!(self, Self::Replicated)
    }

    /// Per-rank owned routed expert ranges when [`Self::ExpertOwned`].
    pub fn expert_ranges(&self) -> Option<&[IndexRange]> {
        match self {
            Self::ExpertOwned { expert_ranges, .. } => Some(expert_ranges),
            Self::Replicated | Self::FeatureSplit { .. } => None,
        }
    }

    /// Rank owning the full shared expert when [`Self::ExpertOwned`].
    pub const fn shared_owner(&self) -> SharedExpertOwner {
        match self {
            Self::ExpertOwned { shared_owner, .. } => *shared_owner,
            Self::Replicated | Self::FeatureSplit { .. } => SharedExpertOwner::NoneInModel,
        }
    }

    /// Validate structural invariants for `p` active ranks and `experts` routed experts,
    /// including disjoint full cover of `0..experts` and `shared_owner < p`.
    pub fn validate(&self, experts: u64, p: usize) -> Result<(), String> {
        match self {
            Self::Replicated => Ok(()),
            Self::FeatureSplit {
                ranges,
                shared_ranges,
            } => {
                if ranges.len() != p {
                    return Err(format!(
                        "FeatureSplit has {} ranges, expected {p}",
                        ranges.len()
                    ));
                }
                if !shared_ranges.is_empty() && shared_ranges.len() != p {
                    return Err(format!(
                        "FeatureSplit has {} shared_ranges, expected 0 or {p}",
                        shared_ranges.len()
                    ));
                }
                Ok(())
            }
            Self::ExpertOwned {
                expert_ranges,
                shared_owner,
            } => {
                validate_expert_partition(experts, expert_ranges, p)?;
                if let SharedExpertOwner::Rank(owner) = *shared_owner {
                    if owner >= p {
                        return Err(format!(
                            "ExpertOwned shared_owner {owner} out of bounds for {p} ranks"
                        ));
                    }
                }
                Ok(())
            }
        }
    }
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
    /// `PendingObligations` when a required device rate, routing scenario,
    /// transfer service, or projection obligation remains unresolved.
    pub break_even: SingleGpuComparison,
    /// Exposed multi-GPU submit overhead folded into multi-GPU steps (`0.0` for `P == 1`).
    pub exposed_submit_overhead_seconds: f64,
    /// Whether 100% small-model overlap (replication across active GPUs) is funded.
    pub full_model_overlap_funded: bool,
    /// Placement-owned recurrent mixer (`GatedDelta`) layout: either
    /// `Replicated` or `Sharded { ranges }` with certified per-rank
    /// `(key_heads, value_heads)` partitions consumed directly at load time.
    #[serde(default)]
    pub recurrent_mixers: RecurrentPlacement,
    /// Single-owner MoE expert residency and ownership: either
    /// `Resident(ExpertPlacement)` or `Streamed { ranges, shared_owner }`.
    /// Eliminates contradictory streamed vs resident expert states by construction.
    #[serde(default)]
    pub expert_ownership: ExpertOwnership,
    /// Unique resident model weight bytes per active rank.
    pub device_weight_bytes: Vec<u64>,
    /// KV cache bytes per active rank.
    pub device_kv_bytes: Vec<u64>,
    /// Extra overlap VRAM bytes (FFN overlap + any full-model replication) per active rank.
    pub device_overlap_bytes: Vec<u64>,
}

/// Fail-closed validation error when extracting static streamed MoE expert
/// ownership ranges from a [`PlacementPlan`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamedRangeError {
    /// Plan does not carry `ExpertOwnership::Streamed`.
    NotStreamed,
    /// Number of stored expert ranges does not match `active_devices.len()`.
    RankCountMismatch { expected: usize, actual: usize },
    /// A rank range has `start > end`.
    InvertedRange { rank: usize, start: u64, end: u64 },
    /// Ranges are not a contiguous disjoint cover starting at 0 (gap or overlap).
    NonContiguous {
        rank: usize,
        expected_start: u64,
        actual_start: u64,
    },
    /// Total covered experts does not match the model's `total` routed experts.
    CoverageMismatch { expected_total: u64, actual_total: u64 },
}

impl std::fmt::Display for StreamedRangeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotStreamed => {
                write!(f, "placement plan is not ExpertOwnership::Streamed")
            }
            Self::RankCountMismatch { expected, actual } => write!(
                f,
                "streamed expert range count {actual} does not match active rank count {expected}"
            ),
            Self::InvertedRange { rank, start, end } => write!(
                f,
                "streamed expert range for rank {rank} is inverted ({start}..{end})"
            ),
            Self::NonContiguous {
                rank,
                expected_start,
                actual_start,
            } => write!(
                f,
                "streamed expert range for rank {rank} starts at {actual_start}, expected contiguous {expected_start}"
            ),
            Self::CoverageMismatch {
                expected_total,
                actual_total,
            } => write!(
                f,
                "streamed expert cover ends at {actual_total}, expected total experts {expected_total}"
            ),
        }
    }
}

impl std::error::Error for StreamedRangeError {}

/// Validate that `ranges` is an exact contiguous disjoint cover of `[0, total)`
/// with one range per active rank.
pub fn validate_streamed_expert_cover(
    ranges: &[IndexRange],
    active_ranks: usize,
    total: u64,
) -> Result<(), StreamedRangeError> {
    if ranges.len() != active_ranks {
        return Err(StreamedRangeError::RankCountMismatch {
            expected: active_ranks,
            actual: ranges.len(),
        });
    }
    let mut cursor = 0u64;
    for (rank, r) in ranges.iter().enumerate() {
        if r.start > r.end {
            return Err(StreamedRangeError::InvertedRange {
                rank,
                start: r.start,
                end: r.end,
            });
        }
        if r.start != cursor {
            return Err(StreamedRangeError::NonContiguous {
                rank,
                expected_start: cursor,
                actual_start: r.start,
            });
        }
        cursor = r.end;
    }
    if cursor != total {
        return Err(StreamedRangeError::CoverageMismatch {
            expected_total: total,
            actual_total: cursor,
        });
    }
    Ok(())
}

impl PlacementPlan {
    /// Static streamed ownership used by compute, transfer, and load.
    ///
    /// Fails closed unless this plan carries `ExpertOwnership::Streamed` whose
    /// ranges form an exact contiguous disjoint cover of `[0, total)` with one
    /// slice per active rank — never falls back to a heuristic partition.
    pub fn streamed_expert_ranges(&self, total: u64) -> Result<Vec<IndexRange>, StreamedRangeError> {
        match &self.expert_ownership {
            ExpertOwnership::Streamed { ranges, .. } => {
                validate_streamed_expert_cover(ranges, self.active_devices.len(), total)?;
                Ok(ranges.clone())
            }
            ExpertOwnership::Resident(_) => Err(StreamedRangeError::NotStreamed),
        }
    }

    /// Whether this placement streams routed MoE experts through an `ExpertBank`.
    pub const fn is_streamed_experts(&self) -> bool {
        matches!(self.expert_ownership, ExpertOwnership::Streamed { .. })
    }

    /// Resident [`ExpertPlacement`] when experts are resident in VRAM.
    pub const fn resident_expert_placement(&self) -> Option<&ExpertPlacement> {
        match &self.expert_ownership {
            ExpertOwnership::Resident(placement) => Some(placement),
            ExpertOwnership::Streamed { .. } => None,
        }
    }

    /// Shared-expert owner rank when routed MoE experts are streamed.
    pub const fn streamed_shared_owner(&self) -> SharedExpertOwner {
        match &self.expert_ownership {
            ExpertOwnership::Streamed { shared_owner, .. } => *shared_owner,
            ExpertOwnership::Resident(_) => SharedExpertOwner::NoneInModel,
        }
    }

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
        let bw_a = da.calibrated().map_or(0.0, CalibratedDevice::bandwidth_bytes_per_sec);
        let bw_b = db.calibrated().map_or(0.0, CalibratedDevice::bandwidth_bytes_per_sec);
        let fl_a = da.calibrated().map_or(0.0, CalibratedDevice::compute_flops_per_sec);
        let fl_b = db.calibrated().map_or(0.0, CalibratedDevice::compute_flops_per_sec);
        db.is_calibrated()
            .cmp(&da.is_calibrated())
            .then_with(|| bw_b.total_cmp(&bw_a))
            .then_with(|| fl_b.total_cmp(&fl_a))
            .then_with(|| db.vram_available_bytes().cmp(&da.vram_available_bytes()))
            .then_with(|| a.cmp(&b))
    });
    indices
}

/// Unsharded `(bytes, row_flops)` replicated across every rank under baseline
/// tensor parallelism before optional recurrent head-sharding (`tied_embeddings`
/// full output table plus replicated `GatedDelta` recurrent mixers).
fn replicated_baseline_work(model: &ModelGeometry) -> (f64, f64) {
    let mut unsharded_bytes = 0.0f64;
    let mut unsharded_flops = 0.0f64;
    if model.tied_embeddings {
        let lm_b = model.lm_head_bytes() as f64;
        unsharded_bytes += lm_b;
        unsharded_flops += 2.0 * (model.vocab as f64 * model.hidden as f64);
    }
    if let MixerArch::HybridRecurrent(rec) = &model.mixer {
        let rec_b = rec.step_sharded_weight_bytes as f64;
        let rec_params = rec_b / model.weight_bytes_per_elem.get();
        unsharded_bytes += rec_b;
        unsharded_flops += 2.0 * rec_params + rec.total_state_flops_per_row as f64;
    }
    (unsharded_bytes, unsharded_flops)
}

fn break_even_single(
    rank0_idx: usize,
    rank0: &CalibratedDevice,
    model: &ModelGeometry,
    target_kv_budget_bytes: u64,
    workload: WorkloadPrior,
) -> BreakEvenAnalysis {
    let prefill_rows = workload.prefill_rows.max(1);
    let vram_weights = model.resident_weight_bytes();
    let (dec_bytes, dec_flops, pre_bytes, pre_flops) = model.step_work(prefill_rows);

    let streamed_floor = model
        .moe
        .as_ref()
        .filter(|m| m.is_bank_streamed())
        .map_or(0, |moe| {
            moe.streamed_bank_floor_bytes()
                .saturating_add(moe.streamed_overhead_delta_bytes)
        });
    let single_gpu_fits = vram_weights
        .checked_add(target_kv_budget_bytes)
        .and_then(|v| v.checked_add(model.rank0_unsharded_kv_bytes))
        .and_then(|v| v.checked_add(streamed_floor))
        .is_some_and(|need| need <= rank0.vram_available_bytes);
    let single_gpu_decode_seconds =
        roofline_seconds(dec_bytes, dec_flops, 1, rank0) + rank0.launch_overhead_seconds();
    let single_gpu_prefill_seconds =
        roofline_seconds(pre_bytes, pre_flops, prefill_rows, rank0)
            + rank0.launch_overhead_seconds();

    BreakEvenAnalysis {
        single_gpu_device: rank0_idx,
        single_gpu_fits,
        single_gpu_decode_seconds,
        multi_gpu_decode_seconds: single_gpu_decode_seconds,
        single_gpu_prefill_seconds,
        multi_gpu_prefill_seconds: single_gpu_prefill_seconds,
        decode_comm_seconds: 0.0,
        prefill_comm_seconds: 0.0,
        exposed_submit_seconds: 0.0,
        prefer_multi_gpu_decode: false,
        prefer_multi_gpu_prefill: false,
        full_model_overlap: FullModelOverlap::DoesNotFit,
    }
}

/// Compute link-inclusive single-GPU vs. multi-GPU break-even for a given
/// candidate active device subset (ordered by descending speed).
fn break_even(
    ordered_indices: &[usize],
    active_caps: &[&CalibratedDevice],
    link: &LinkCurve,
    model: &ModelGeometry,
    target_kv_budget_bytes: u64,
    workload: WorkloadPrior,
) -> BreakEvenAnalysis {
    assert!(
        !ordered_indices.is_empty() && ordered_indices.len() == active_caps.len(),
        "invariant violated: break_even requires non-empty matching indices and calibrated devices"
    );
    let rank0_idx = ordered_indices[0];
    let single = break_even_single(
        rank0_idx,
        active_caps[0],
        model,
        target_kv_budget_bytes,
        workload,
    );
    if ordered_indices.len() == 1 {
        return single;
    }

    let prefill_rows = workload.prefill_rows.max(1);
    let (dec_bytes, dec_flops, pre_bytes, pre_flops) = model.step_work(prefill_rows);
    let single_gpu_fits = single.single_gpu_fits;
    let single_gpu_decode_seconds = single.single_gpu_decode_seconds;
    let single_gpu_prefill_seconds = single.single_gpu_prefill_seconds;

    let sum_bw: f64 = active_caps
        .iter()
        .map(|d| d.bandwidth_bytes_per_sec())
        .sum();
    let sum_flops: f64 = active_caps
        .iter()
        .map(|d| d.compute_flops_per_sec())
        .sum();
    let min_bw: f64 = active_caps
        .iter()
        .map(|d| d.bandwidth_bytes_per_sec())
        .fold(f64::INFINITY, f64::min);
    let min_flops: f64 = active_caps
        .iter()
        .map(|d| d.compute_flops_per_sec())
        .fold(f64::INFINITY, f64::min);
    let max_launch = active_caps
        .iter()
        .map(|d| d.launch_overhead_seconds())
        .fold(0.0, f64::max);

    let n_ar = model.total_allreduces() as f64;
    let decode_comm_seconds =
        n_ar * link.allreduce_rows_seconds(1, model.hidden, model.activation_bytes_per_elem);
    let prefill_comm_seconds = n_ar
        * link.allreduce_rows_seconds(prefill_rows, model.hidden, model.activation_bytes_per_elem);
    let exposed_submit_seconds = link.additional_submit_seconds();

    // Amdahl's Law: replicated weights (tied output table, replicated recurrent
    // mixers) execute in full on the critical rank instead of scaling by 1/P.
    let (base_unsharded_b, base_unsharded_f) = replicated_baseline_work(model);
    let unsharded_dec_b = base_unsharded_b.min(dec_bytes);
    let sharded_dec_b = (dec_bytes - unsharded_dec_b).max(0.0);
    let unsharded_dec_f = base_unsharded_f.min(dec_flops);
    let sharded_dec_f = (dec_flops - unsharded_dec_f).max(0.0);

    // Optimal bandwidth-weighted decode compute time across P devices.
    let multi_decode_compute = (unsharded_dec_b / min_bw + sharded_dec_b / sum_bw)
        .max(unsharded_dec_f / min_flops + sharded_dec_f / sum_flops)
        + max_launch;
    let multi_gpu_decode_seconds =
        multi_decode_compute + decode_comm_seconds + exposed_submit_seconds;

    // Optimal roofline-weighted prefill compute time across P devices.
    let unsharded_pre_b = base_unsharded_b.min(pre_bytes);
    let sharded_pre_b = (pre_bytes - unsharded_pre_b).max(0.0);
    let unsharded_pre_f = base_unsharded_f.min(pre_flops);
    let sharded_pre_f = (pre_flops - unsharded_pre_f).max(0.0);
    let unsharded_pre_s = if unsharded_pre_b > 0.0 || unsharded_pre_f > 0.0 {
        active_caps
            .iter()
            .map(|d| roofline_seconds(unsharded_pre_b, unsharded_pre_f, prefill_rows, d))
            .fold(0.0f64, f64::max)
    } else {
        0.0
    };
    let multi_prefill_compute = multi_device_roofline_seconds(
        sharded_pre_b,
        sharded_pre_f,
        prefill_rows,
        active_caps,
    ) + unsharded_pre_s
        + max_launch;
    let multi_gpu_prefill_seconds =
        multi_prefill_compute + prefill_comm_seconds + exposed_submit_seconds;

    // 100% small-model overlap: every GPU holds a full copy of model weights + its KV share.
    // Structurally impossible when routed MoE experts are bank-streamed (not VRAM-resident).
    let full_copy_weights = model.resident_weight_bytes();
    let kv_per_gpu = target_kv_budget_bytes.div_ceil(ordered_indices.len() as u64);
    let streamed_unreplicated = model.moe.as_ref().is_some_and(MoeGeometry::is_bank_streamed);
    let full_model_overlap = if !streamed_unreplicated
        && active_caps.iter().all(|d| {
            full_copy_weights
                .checked_add(kv_per_gpu)
                .is_some_and(|need| need <= d.vram_available_bytes)
        }) {
        // Single-prompt prefill always executes tensor-parallel collectives across
        // ranks; do not credit unimplemented 0-AllReduce replicated DP prefill.
        FullModelOverlap::Fits {
            replicated_prefill: ReplicatedPrefill::Unavailable,
        }
    } else {
        FullModelOverlap::DoesNotFit
    };

    let prefer_multi_gpu_decode = !single_gpu_fits
        || multi_gpu_decode_seconds < single_gpu_decode_seconds;
    let prefer_multi_gpu_prefill = !single_gpu_fits
        || multi_gpu_prefill_seconds < single_gpu_prefill_seconds;

    BreakEvenAnalysis {
        single_gpu_device: rank0_idx,
        single_gpu_fits,
        single_gpu_decode_seconds,
        multi_gpu_decode_seconds,
        single_gpu_prefill_seconds,
        multi_gpu_prefill_seconds,
        decode_comm_seconds,
        prefill_comm_seconds,
        exposed_submit_seconds,
        prefer_multi_gpu_decode,
        prefer_multi_gpu_prefill,
        full_model_overlap,
    }
}

/// Solve unified multi-device placement, FFN overlap band, per-`M` dispatch
/// cuts, KV-head headroom shifting, vocab alignment, and spare-VRAM ranking.
///
/// Evaluates every singleton `[i]` and every multi-device group with a measured
/// [`LinkCurve`] in `input.group_links`, rejecting any candidate where any rank's
/// aligned mandatory weights + KV exceed its `vram_available_bytes`.
pub fn solve_placement(input: &PlacementInput) -> Result<PlacementPlan, PlacementError> {
    choose_placement(
        input,
        Dispatch::PerRow,
        |_| Ok(Some(((), None))),
    )
    .map(|choice| choice.plan)
}

/// A decoder projection can replace the geometry estimate with the actual
/// ordered exchanges of its rank programs. Both times include every site,
/// excluding the once-per-step submit cost.
#[derive(Clone, Copy, Debug)]
pub struct ExchangeTimes {
    pub decode_seconds: f64,
    pub prefill_seconds: f64,
}

/// The projection belongs to this placement. The comparison is among
/// generated offers, including every static FFN minimizer at the supplied
/// phase weights (both endpoints if unknown). An FFN minimum is local to
/// that objective and does not certify optimal end-to-end runtime.
pub struct PlacementChoice<T> {
    pub plan: PlacementPlan,
    pub projection: T,
    pub obligations: Vec<PlacementObligation>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dispatch {
    PerRow,
    FixedImports,
}

/// Visit each feasible fixed-import combination before comparing it. Only Ok(None)
/// excludes an unrealizable projection. Err keeps its evidence outstanding. The callback sees the exact ordered
/// group and can retain its rank layouts and transport witness together.
pub fn select_placement<T>(
    input: &PlacementInput,
    project: impl FnMut(&PlacementPlan) -> Result<Option<(T, Option<ExchangeTimes>)>, PlacementObligation>,
) -> Result<PlacementChoice<T>, PlacementError> {
    let mut choice = choose_placement(input, Dispatch::FixedImports, project)?;
    // Consumers use this for comparative speedup and single-device
    // fallback claims. An incumbent can be issued without either claim.
    if !choice.obligations.is_empty() {
        choice.plan.break_even = SingleGpuComparison::PendingObligations;
    }
    Ok(choice)
}

enum CandidateGroup<'a> {
    Single(usize),
    Multi {
        ranks: &'a [usize],
        link: &'a LinkCurve,
    },
}

enum CalibratedGroup<'a> {
    Single {
        device_index: usize,
        device: &'a CalibratedDevice,
    },
    Multi {
        devices: &'a [usize],
        caps: &'a [&'a CalibratedDevice],
        link: &'a LinkCurve,
    },
}

fn choose_placement<T>(
    input: &PlacementInput,
    dispatch: Dispatch,
    mut project: impl FnMut(&PlacementPlan) -> Result<Option<(T, Option<ExchangeTimes>)>, PlacementObligation>,
) -> Result<PlacementChoice<T>, PlacementError> {
    assert!(
        !input.devices.is_empty(),
        "invariant violated: solve_placement requires at least one device"
    );
    assert!(
        input.model.hidden > 0
            && (input.model.ffn_intermediate > 0 || input.model.moe.is_routed())
            && input.model.kv_heads > 0
            && input.model.q_heads > 0
            && input.model.layers > 0
            && input.model.vocab > 0,
        "invariant violated: ModelGeometry dimensions must be positive"
    );
    let phys = input.model.physical_weight_layers;
    assert!(
        phys.attention <= input.model.layers
            && phys.ffn <= input.model.layers
            && phys.moe_routed <= input.model.layers
            && phys.moe_shared <= input.model.layers,
        "invariant violated: physical_weight_layers ({phys:?}) cannot exceed logical layers ({})",
        input.model.layers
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

    let has_routing = input.workload.routing.is_specified();

    let unspecified = matches!(input.workload.mix, WorkloadMix::DominanceOverBothPhases);
    let objective = input.workload.normalized_weights();
    // Generate each endpoint layout once, then compare the union on both
    // phases. A layout efficient for one phase can lose on the other.
    let mut endpoints = Vec::new();
    if unspecified {
        for mix in [WorkloadMix::decode_only(), WorkloadMix::prefill_only()] {
            let mut phase = input.clone();
            phase.workload.mix = mix;
            endpoints.push(phase);
        }
    }

    let streamed = input
        .model
        .moe
        .as_ref()
        .is_some_and(|moe| matches!(moe.residency, MoeResidencyMode::ResidentOrStreamed))
        .then(|| {
            let mut model = input.model.clone();
            model.moe.as_mut().expect("streamable MoE").residency = MoeResidencyMode::StreamedOnly;
            model
        });
    // Equal scores survive or leave the frontier together. Retain one
    // concrete projection and just the other labeled witnesses.
    type Ties = Vec<(Vec<usize>, ExpertOwnership)>;
    let label = |plan: PlacementPlan| (plan.active_devices, plan.expert_ownership);
    let mut frontier: Vec<([f64; 2], PlacementPlan, T, Ties)> = Vec::new();
    let dominates = |a: [f64; 2], b: [f64; 2]| {
        a[0] <= b[0] && a[1] <= b[1] && (a[0] < b[0] || a[1] < b[1])
    };
    let mut obligations = Vec::new();
    let mut sole_unpriced = None;
    let mut unpriced = 0;
    let mut unpriced_reasons = 0;
    let mut candidates_evaluated = 0;
    let mut group = |candidate: CandidateGroup<'_>| {
        candidates_evaluated += 1;
        let active: &[usize] = match candidate {
            CandidateGroup::Single(ref idx) => std::slice::from_ref(idx),
            CandidateGroup::Multi { ranks, .. } => ranks,
        };
        if active
            .iter()
            .any(|&i| input.devices[i].vram_available_bytes() == 0)
        {
            return;
        }
        if let CandidateGroup::Multi { link, .. } = candidate {
            if active.len() > link.max_world_size as usize {
                return;
            }
            if !link.is_valid() {
                obligations.push(PlacementObligation::CollectiveRates {
                    devices: active.to_vec(),
                });
                return;
            }
        }
        // Single-device uncalibrated discovery path: capacity admission only, never rate pricing.
        if let CandidateGroup::Single(idx) = candidate {
            if let DeviceCapability::Discovery(dev) = &input.devices[idx] {
                for model in std::iter::once(&input.model).chain(streamed.as_ref()) {
                    let Some(plan) = place_single_discovery(input, model, idx, dev) else {
                        continue;
                    };
                    let (projection, _) = match project(&plan) {
                        Ok(Some(projection)) => projection,
                        Ok(None) => continue,
                        Err(reason) => {
                            obligations.push(reason);
                            continue;
                        }
                    };
                    let initial = obligations.len();
                    obligations.push(PlacementObligation::DeviceRates { device: idx });
                    if !has_routing && model.uses_moe_compute() {
                        obligations.push(PlacementObligation::RoutedWorkload {
                            devices: vec![idx],
                        });
                    }
                    if model.moe.as_ref().is_some_and(MoeGeometry::missing_transfer) {
                        obligations.push(PlacementObligation::StreamedTransfer {
                            devices: vec![idx],
                        });
                    }
                    unpriced_reasons += obligations.len() - initial;
                    unpriced += 1;
                    sole_unpriced = Some((plan, projection));
                }
                return;
            }
        }

        // All remaining candidates must have calibrated devices on every rank.
        let mut caps: Vec<&CalibratedDevice> = Vec::with_capacity(active.len());
        let mut missing_rates = false;
        for &device in active {
            match input.devices[device].calibrated() {
                Some(cap) => caps.push(cap),
                None => {
                    obligations.push(PlacementObligation::DeviceRates { device });
                    missing_rates = true;
                }
            }
        }
        if missing_rates {
            return;
        }
        let calibrated_group = match candidate {
            CandidateGroup::Single(idx) => CalibratedGroup::Single {
                device_index: idx,
                device: caps[0],
            },
            CandidateGroup::Multi { ranks, link } => CalibratedGroup::Multi {
                devices: ranks,
                caps: &caps,
                link,
            },
        };

        for model in std::iter::once(&input.model).chain(streamed.as_ref()) {
            let p = active.len();
            let recurrent = p > 1
                && model
                    .mixer
                    .as_ref()
                    .is_some_and(|r| r.uniform && r.layers > 0);
            let owned = p > 1
                && model
                    .moe
                    .as_ref()
                    .is_some_and(|m| m.is_resident_moe() && m.routed_experts >= p as u64);
            let streamed_ep = p > 1
                && model
                    .moe
                    .as_ref()
                    .is_some_and(|m| m.is_bank_streamed() && m.routed_experts >= p as u64);
            let phases = if unspecified {
                endpoints.as_slice()
            } else {
                std::slice::from_ref(input)
            };
            let layouts: Vec<_> = phases
                .iter()
                .map(|phase| {
                    let cuts = static_ffn_minimizers(&caps, model, phase.workload);
                    (phase, cuts)
                })
                .collect();
            let mut projected = false;
            let before = obligations.len();
            for shard in [false, true].into_iter().take(1 + usize::from(recurrent)) {
                let mut offer = |mode| {
                    let mut offers = Vec::with_capacity(layouts.len());
                    for (phase, alternatives) in &layouts {
                        let (norm_dec, norm_pre) =
                            phase.workload.normalized_weights().expect("phase objective");
                        for cuts in alternatives {
                            if let Some(plan) = place_calibrated_with_modes(
                                phase,
                                model,
                                &calibrated_group,
                                norm_dec,
                                norm_pre,
                                shard,
                                &mode,
                                dispatch,
                                cuts,
                                has_routing,
                            ) {
                                if !offers.contains(&plan) {
                                    offers.push(plan);
                                }
                            }
                        }
                    }
                    let mut any_projected = false;
                    for mut plan in offers {
                        let needs_routes = !has_routing && model.uses_moe_compute();
                        let (projection, exchanges) = match project(&plan) {
                            Ok(Some(projection)) => projection,
                            Ok(None) => continue,
                            Err(reason) => {
                                obligations.push(reason);
                                continue;
                            }
                        };
                        projected = true;
                        any_projected = true;
                        if let Some(times) = exchanges {
                            // The sharded executor runs the same ordered cohort
                            // for both row classes. Replace, never add to, its
                            // provisional communication estimate.
                            assert!(
                                times.decode_seconds.is_finite()
                                    && times.decode_seconds >= 0.0
                                    && times.prefill_seconds.is_finite()
                                    && times.prefill_seconds >= 0.0
                            );
                            if let Some(be) = plan.break_even.compared_mut() {
                                be.multi_gpu_decode_seconds = (be.multi_gpu_decode_seconds
                                    - be.decode_comm_seconds)
                                    .max(0.0)
                                    + times.decode_seconds;
                                be.multi_gpu_prefill_seconds = (be.multi_gpu_prefill_seconds
                                    - be.prefill_comm_seconds)
                                    .max(0.0)
                                    + times.prefill_seconds;
                                be.decode_comm_seconds = times.decode_seconds;
                                be.prefill_comm_seconds = times.prefill_seconds;
                                be.prefer_multi_gpu_decode = !be.single_gpu_fits
                                    || be.multi_gpu_decode_seconds < be.single_gpu_decode_seconds;
                                be.prefer_multi_gpu_prefill = !be.single_gpu_fits
                                    || be.multi_gpu_prefill_seconds < be.single_gpu_prefill_seconds;
                            }
                        }
                        let score = plan.break_even.compared().and_then(|be| {
                            let dec = if plan.decode_active_devices.len() == 1 {
                                be.single_gpu_decode_seconds
                            } else {
                                be.multi_gpu_decode_seconds
                            };
                            let pre = if plan.prefill_active_devices.len() == 1 {
                                be.single_gpu_prefill_seconds
                            } else {
                                be.multi_gpu_prefill_seconds
                            };
                            // These are counts of work in one objective. A device
                            // that cannot fit must never change their exchange rate.
                            if !(dec.is_finite() && dec > 0. && pre.is_finite() && pre > 0.) {
                                return None;
                            }
                            match objective {
                                Some((d, p)) => {
                                    let seconds = d * dec + p * pre;
                                    (seconds.is_finite() && seconds > 0.).then_some([seconds; 2])
                                }
                                None => Some([dec, pre]),
                            }
                        });
                        let Some(score) = score else {
                            let initial = obligations.len();
                            if needs_routes {
                                obligations.push(PlacementObligation::RoutedWorkload {
                                    devices: active.to_vec(),
                                });
                            }
                            if model.moe.as_ref().is_some_and(MoeGeometry::missing_transfer) {
                                obligations.push(PlacementObligation::StreamedTransfer {
                                    devices: active.to_vec(),
                                });
                            }
                            if initial == obligations.len() {
                                obligations.push(PlacementObligation::PhaseTime {
                                    devices: active.to_vec(),
                                });
                            }
                            unpriced_reasons += obligations.len() - initial;
                            unpriced += 1;
                            plan.break_even = SingleGpuComparison::PendingObligations;
                            sole_unpriced = Some((plan, projection));
                            continue;
                        };
                        if frontier.iter().any(|(other, ..)| dominates(*other, score)) {
                            continue;
                        }
                        if let Some((_, _, _, ties)) =
                            frontier.iter_mut().find(|(v, ..)| *v == score)
                        {
                            ties.push(label(plan));
                        } else {
                            frontier.retain(|(other, ..)| !dominates(score, *other));
                            frontier.push((score, plan, projection, Vec::new()));
                        }
                    }
                    any_projected
                };
                if streamed_ep {
                    let moe = model.moe.as_ref().unwrap();
                    let CalibratedGroup::Multi { link, .. } = calibrated_group else {
                        unreachable!("streamed_ep requires p > 1");
                    };
                    let has_shared = model.moe_shared_intermediate > 0;
                    let can_price_streamed = has_routing && !moe.missing_transfer();
                    let balanced_probe: Vec<IndexRange> = {
                        let base = moe.routed_experts / p as u64;
                        let rem = moe.routed_experts % p as u64;
                        let counts: Vec<u64> = (0..p as u64)
                            .map(|r| base + u64::from(r < rem))
                            .collect();
                        counts_to_ranges(&counts)
                    };
                    let streamed_baseline = (can_price_streamed
                        && !shard
                        && objective.is_some()
                        && layouts.len() == 1
                        && layouts[0].1.len() == 1
                        && moe.selected_experts <= moe.routed_experts / 2)
                        .then(|| {
                            break_even(
                                active,
                                &caps,
                                link,
                                model,
                                input.target_kv_budget_bytes,
                                input.workload,
                            )
                        });
                    for owner in 0..if has_shared { p } else { 1 } {
                        let shared_owner = if has_shared {
                            SharedExpertOwner::Rank(owner)
                        } else {
                            SharedExpertOwner::NoneInModel
                        };
                        if !can_price_streamed {
                            // Unpriced streamed feasibility probe: emit required
                            // RoutedWorkload / StreamedTransfer obligations without
                            // asserting an unpriced cut order.
                            let probe_price = price_expert_owned(
                                model,
                                moe,
                                &balanced_probe,
                                shared_owner,
                                &caps,
                                link,
                                &input.workload,
                            );
                            offer(ExpertCandidateMode::StreamedEp {
                                shared_owner,
                                ranges: balanced_probe.clone(),
                                price: probe_price,
                            });
                            continue;
                        }
                        // Derive exact per-rank elastic spare VRAM for this
                        // (owner, shard, layout) once: for StreamedOnly, mandatory
                        // weights, KV, and FFN overlap are invariant across cuts.
                        let transfer_bw = moe
                            .streamed_transfer
                            .bytes_per_sec()
                            .expect("can_price_streamed verified measured transfer");
                        let exact_elastic_spare: Option<Vec<u64>> = streamed_baseline
                            .as_ref()
                            .and_then(|_| {
                                let (phase, cuts_list) = &layouts[0];
                                let (norm_dec, norm_pre) =
                                    phase.workload.normalized_weights()?;
                                let probe_price = price_expert_owned(
                                    model,
                                    moe,
                                    &balanced_probe,
                                    shared_owner,
                                    &caps,
                                    link,
                                    &phase.workload,
                                );
                                let probe_plan = place_calibrated_with_modes(
                                    phase,
                                    model,
                                    &calibrated_group,
                                    norm_dec,
                                    norm_pre,
                                    shard,
                                    &ExpertCandidateMode::StreamedEp {
                                        shared_owner,
                                        ranges: balanced_probe.clone(),
                                        price: probe_price,
                                    },
                                    dispatch,
                                    &cuts_list[0],
                                    has_routing,
                                )?;
                                let min_bank = moe.streamed_bank_floor_bytes();
                                let oh_delta = moe.streamed_overhead_delta_bytes;
                                let mut out = Vec::with_capacity(p);
                                for r in 0..p {
                                    let eff = caps[r].vram_available_bytes.checked_sub(oh_delta)?;
                                    let debited = probe_plan.spare_vram.funded_bytes_on_rank(r);
                                    let mandatory = probe_plan.device_weight_bytes[r]
                                        .checked_add(probe_plan.device_kv_bytes[r])?;
                                    let rem = eff.checked_sub(mandatory)?.checked_sub(debited)?;
                                    out.push(
                                        rem.saturating_sub(caps[r].elastic_bank_reserve_bytes)
                                            .max(min_bank.min(rem)),
                                    );
                                }
                                Some(out)
                            });
                        if streamed_baseline.is_some() && exact_elastic_spare.is_none() {
                            // Even mandatory weights + KV + bank floor do not fit for this owner.
                            continue;
                        }
                        #[derive(Clone, Copy)]
                        struct StreamedCutQuote {
                            eo: ExpertOwnedPrice,
                            dec_miss_s: f64,
                            pre_miss_s: f64,
                        }
                        let prefill_cache = ownership::PrefillCutCache::new(
                            moe.routed_experts.max(1),
                            moe.selected_experts.min(moe.routed_experts.max(1)),
                            input.workload.prefill_rows.max(1),
                            ROUTED_TILE_ROWS,
                        );
                        let _report = ownership::streamed_cuts(
                            moe.routed_experts,
                            &caps,
                            shared_owner,
                            |ranges| {
                                let eo = price_expert_owned_with_cache(
                                    model,
                                    moe,
                                    ranges,
                                    shared_owner,
                                    &caps,
                                    link,
                                    &input.workload,
                                    Some(&prefill_cache),
                                );
                                let (dec_miss_s, pre_miss_s) = match exact_elastic_spare.as_deref() {
                                    Some(spare) => price_streamed_moe_misses_with_cache(
                                        model,
                                        moe,
                                        transfer_bw,
                                        spare,
                                        ranges,
                                        &input.workload,
                                        Some(&prefill_cache),
                                    ),
                                    None => (0.0, 0.0),
                                };
                                StreamedCutQuote {
                                    eo,
                                    dec_miss_s,
                                    pre_miss_s,
                                }
                            },
                            |quote| {
                                let mut be = streamed_baseline.clone()?;
                                apply_moe_price(
                                    &mut be,
                                    input,
                                    model,
                                    &caps,
                                    link,
                                    quote.eo.times(),
                                );
                                be.multi_gpu_decode_seconds += quote.dec_miss_s;
                                be.multi_gpu_prefill_seconds += quote.pre_miss_s;
                                let (d, pr) = objective?;
                                let cost = d * be.multi_gpu_decode_seconds
                                    + pr * be.multi_gpu_prefill_seconds;
                                (cost.is_finite() && cost > 0.).then_some(cost)
                            },
                            |ranges, quote| {
                                offer(ExpertCandidateMode::StreamedEp {
                                    shared_owner,
                                    ranges,
                                    price: quote.eo,
                                })
                            },
                        );
                    }
                } else {
                    if owned {
                        let moe = model.moe.as_ref().unwrap();
                        let CalibratedGroup::Multi { link, .. } = calibrated_group else {
                            unreachable!("owned requires p > 1");
                        };
                        let per_expert = NonZeroU64::new(
                            model
                                .moe_routed_weight_layers()
                                .saturating_mul(moe.expert_bytes),
                        )
                        .expect("invariant violated: resident MoE per-expert bytes must be > 0");
                        // PerRow has no external projection. Without recurrent
                        // redistribution its only cut-dependent time is the
                        // routed term. Opaque fixed-import projections may
                        // reject any labeling or attach different exchanges.
                        let baseline = (dispatch == Dispatch::PerRow
                            && !shard
                            && has_routing
                            && objective.is_some()
                            && moe.selected_experts <= moe.routed_experts / 2)
                            .then(|| {
                                break_even(
                                    active,
                                    &caps,
                                    link,
                                    model,
                                    input.target_kv_budget_bytes,
                                    input.workload,
                                )
                            });
                        let has_shared = model.moe_shared_intermediate > 0;
                        for owner in 0..if has_shared { p } else { 1 } {
                            let shared_owner = if has_shared {
                                SharedExpertOwner::Rank(owner)
                            } else {
                                SharedExpertOwner::NoneInModel
                            };
                            let prefill_cache = ownership::PrefillCutCache::new(
                                moe.routed_experts.max(1),
                                moe.selected_experts.min(moe.routed_experts.max(1)),
                                input.workload.prefill_rows.max(1),
                                ROUTED_TILE_ROWS,
                            );
                            let _report = ownership::cuts(
                                moe.routed_experts,
                                per_expert,
                                &caps,
                                shared_owner,
                                |ranges| {
                                    price_expert_owned_with_cache(
                                        model,
                                        moe,
                                        ranges,
                                        shared_owner,
                                        &caps,
                                        link,
                                        &input.workload,
                                        Some(&prefill_cache),
                                    )
                                },
                                |price| {
                                    let mut be = baseline.clone()?;
                                    apply_moe_price(
                                        &mut be,
                                        input,
                                        model,
                                        &caps,
                                        link,
                                        price.times(),
                                    );
                                    let (d, p) = objective?;
                                    let cost = d * be.multi_gpu_decode_seconds
                                        + p * be.multi_gpu_prefill_seconds;
                                    (cost.is_finite() && cost > 0.).then_some(cost)
                                },
                                |ranges, price| {
                                    offer(ExpertCandidateMode::ExpertOwned {
                                        shared_owner,
                                        ranges,
                                        price,
                                    })
                                },
                            );
                        }
                    }
                    offer(ExpertCandidateMode::DefaultOrFeatureSplit);
                }
            }
            // Aggregate shortfall excludes the group. Failure of the best
            // isolated FFN cuts alone says nothing about other partitions.
            if !projected
                && before == obligations.len()
                && p > 1
                && model.ffn_intermediate >= model.k_align.max(1)
                && caps
                    .iter()
                    .map(|c| c.vram_available_bytes as u128)
                    .sum::<u128>()
                    >= model.resident_weight_bytes() as u128 + input.target_kv_budget_bytes as u128
            {
                obligations.push(PlacementObligation::FfnProjection {
                    devices: active.to_vec(),
                });
            }
        }
    };
    for idx in 0..input.devices.len() {
        group(CandidateGroup::Single(idx));
    }
    for (active, link) in &input.group_links {
        group(CandidateGroup::Multi {
            ranks: active,
            link,
        });
    }
    if frontier.len() > 1 {
        let (price, first, ..) = &frontier[0];
        let (other, second, ..) = &frontier[1];
        let (decode, prefill) = if price[0] < other[0] { (first, second) } else { (second, first) };
        obligations.push(PlacementObligation::WorkloadMix {
            prefill: prefill.active_devices.clone(), decode: decode.active_devices.clone(),
        });
    } else if let Some((_, plan, projection, mut ties)) = frontier.pop() {
        if !ties.is_empty() {
            ties.insert(0, label(plan));
            obligations.push(PlacementObligation::EqualCost { placements: ties });
        } else if obligations.is_empty() {
            return Ok(PlacementChoice { plan, projection, obligations });
        }
    } else if unpriced == 1 && obligations.len() == unpriced_reasons {
        // A single layout can be checked for capacity without assigning a
        // speed. No order is asserted when this is the only feasible offer.
        let (plan, projection) = sole_unpriced.expect("one unpriced placement");
        return Ok(PlacementChoice { plan, projection, obligations });
    }
    if !obligations.is_empty() {
        return Err(PlacementError::Unresolved { obligations });
    }
    Err(PlacementError::Infeasible {
        model_weight_bytes: input.model.resident_weight_bytes(),
        target_kv_budget_bytes: input.target_kv_budget_bytes,
        candidates_evaluated,
    })
}

/// Wire precision in bytes per element for `ExactF32` routed AllReduce collectives
/// (`4` bytes for FP32 accumulation on the wire even when activations are BF16).
pub const EXPERT_OWNED_WIRE_BYTES_PER_ELEM: u64 = 4;

/// Priced decode (`M = 1`) and prefill (`M = workload.prefill_rows`) MoE layer
/// step times (across all layers, including `1x [M, H]` `ExactF32` AllReduce per layer)
/// for an [`ExpertPlacement::ExpertOwned`] layout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertOwnedPrice {
    /// Expected critical-rank decode (`M = 1`) active MoE compute+bandwidth
    /// seconds across all layers, including hypergeometric without-replacement
    /// routing skew and full shared-expert load on `shared_owner`.
    pub decode_compute_seconds: f64,
    /// Total `1x [1, H]` `ExactF32` AllReduce seconds per decode step across all layers.
    pub decode_allreduce_seconds: f64,
    /// Critical-rank prefill (`M = workload.prefill_rows`) active MoE compute+bandwidth
    /// seconds across all layers under independent-row uniform distinct-top-K routing
    /// (`X ~ Binomial(M, K / E)` per expert, `E_r * Pr(X > 0)` touched experts,
    /// `E_r * E[ceil(X / T)] * T` padded rows + full shared expert on `shared_owner`).
    pub prefill_compute_seconds: f64,
    /// Total `1x [M, H]` `ExactF32` AllReduce seconds per prefill step across all layers.
    pub prefill_allreduce_seconds: f64,
}


impl ExpertOwnedPrice {
    fn times(self) -> (f64, f64, f64, f64) {
        (self.decode_compute_seconds, self.decode_allreduce_seconds,
            self.prefill_compute_seconds, self.prefill_allreduce_seconds)
    }
}

fn apply_moe_price(
    be: &mut BreakEvenAnalysis,
    input: &PlacementInput,
    model: &ModelGeometry,
    active_caps: &[&CalibratedDevice],
    link_curve: &LinkCurve,
    (actual_dec_s, actual_dec_ar, actual_pre_s, actual_pre_ar): (f64, f64, f64, f64),
) {
    let prefill_rows = input.workload.prefill_rows.max(1);
    let (moe_dec_b, moe_dec_f, moe_pre_b, moe_pre_f) =
        model.moe_active_work(prefill_rows);
    let sum_bw: f64 = active_caps
        .iter()
        .map(|d| d.bandwidth_bytes_per_sec())
        .sum();
    let sum_flops: f64 = active_caps
        .iter()
        .map(|d| d.compute_flops_per_sec())
        .sum();
    let base_moe_dec_s = (moe_dec_b / sum_bw).max(moe_dec_f / sum_flops);
    let base_moe_pre_s = multi_device_roofline_seconds(
        moe_pre_b,
        moe_pre_f,
        prefill_rows,
        active_caps,
    );
    let base_moe_dec_ar = if model.allreduces_per_layer >= 2 {
        model.layers as f64
            * link_curve.allreduce_rows_seconds(
                1,
                model.hidden,
                model.activation_bytes_per_elem,
            )
    } else {
        0.0
    };
    let base_moe_pre_ar = if model.allreduces_per_layer >= 2 {
        model.layers as f64
            * link_curve.allreduce_rows_seconds(
                prefill_rows,
                model.hidden,
                model.activation_bytes_per_elem,
            )
    } else {
        0.0
    };

    let extra_dec_ar = actual_dec_ar - base_moe_dec_ar;
    let extra_pre_ar = actual_pre_ar - base_moe_pre_ar;
    let dec_delta = (actual_dec_s - base_moe_dec_s) + extra_dec_ar;
    let pre_delta = (actual_pre_s - base_moe_pre_s) + extra_pre_ar;
    be.multi_gpu_decode_seconds += dec_delta;
    be.multi_gpu_prefill_seconds += pre_delta;
    be.decode_comm_seconds = (be.decode_comm_seconds + extra_dec_ar).max(0.0);
    be.prefill_comm_seconds = (be.prefill_comm_seconds + extra_pre_ar).max(0.0);
    be.prefer_multi_gpu_decode =
        !be.single_gpu_fits || be.multi_gpu_decode_seconds < be.single_gpu_decode_seconds;
    be.prefer_multi_gpu_prefill =
        !be.single_gpu_fits || be.multi_gpu_prefill_seconds < be.single_gpu_prefill_seconds;
}

#[cfg(test)]
fn ln_choose(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    let m = k.min(n - k);
    (1..=m)
        .map(|i| (((n - m + i) as f64) / (i as f64)).ln())
        .sum()
}

/// Exact `Hypergeometric(total, owned, draws)` PMF for sampling `draws` distinct
/// top-K expert IDs without replacement from `0..total` when a rank owns `owned` experts.
#[cfg(test)]
fn hypergeometric_pmf(total: u64, owned: u64, draws: u64, hits: u64) -> f64 {
    if draws > total || owned > total {
        return 0.0;
    }
    let min_hits = draws.saturating_sub(total - owned);
    let max_hits = draws.min(owned);
    if hits < min_hits || hits > max_hits {
        return 0.0;
    }
    (ln_choose(owned, hits) + ln_choose(total - owned, draws - hits) - ln_choose(total, draws))
        .exp()
}

/// Exact `Pr(X > 0) = 1 - (1 - p)^m` for `X ~ Binomial(m, p)`.
fn binomial_prob_positive(m: u64, p: f64) -> f64 {
    if m == 0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    1.0 - (m as f64 * (1.0 - p).ln()).exp()
}

/// Exact `E[ceil(X / tile_rows)] = sum_{j=0}^{floor((m-1)/tile_rows)} Pr(X > j * tile_rows)`
/// for `X ~ Binomial(m, p)` (computed stably around the binomial mode).
fn expected_binomial_tiles(m: u64, p: f64, tile_rows: u64) -> f64 {
    let tile_rows = tile_rows.max(1);
    if m == 0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return m.div_ceil(tile_rows) as f64;
    }
    let mode = ((m as f64 + 1.0) * p).floor().clamp(0.0, m as f64) as u64;
    let ratio = p / (1.0 - p);
    let inv_ratio = (1.0 - p) / p;

    let mut sum_w = 1.0f64;
    let mut sum_w_tiles = mode.div_ceil(tile_rows) as f64;

    let mut w = 1.0f64;
    for x in (mode + 1)..=m {
        w *= ((m - x + 1) as f64 / x as f64) * ratio;
        if w == 0.0 {
            break;
        }
        sum_w += w;
        sum_w_tiles += w * (x.div_ceil(tile_rows) as f64);
    }

    let mut w = 1.0f64;
    for x in (0..mode).rev() {
        w *= ((x + 1) as f64 / (m - x) as f64) * inv_ratio;
        if w == 0.0 {
            break;
        }
        sum_w += w;
        if x > 0 {
            sum_w_tiles += w * (x.div_ceil(tile_rows) as f64);
        }
    }

    sum_w_tiles / sum_w
}

/// Price an [`ExpertPlacement::ExpertOwned`] layout across `active_caps` on `link`:
///
/// - **Decode (`M = 1`)**: global top-K expert IDs are distinct within a row
///   (sampling without replacement from `0..E`). Computes the joint
///   distribution of the maximum by truncated subset convolution,
///   with full shared-expert cost inside the per-outcome max on `shared_owner`
///   (`0` on peers), plus `1x [1, H]` `ExactF32` (`4` B/elem) AllReduce per layer.
/// - **Prefill (`M = workload.prefill_rows`)**: under independent rows with
///   uniform distinct-top-K routing, computes `E[max_r T_r]` via
///   [`ownership::prefill_peak`] over per-rank `(touched_r, padded_tiles_r)`
///   distributions (using [`ROUTED_TILE_ROWS`]), with full shared expert on
///   `shared_owner`, plus `1x [M, H]` `ExactF32` (`4` B/elem) AllReduce per layer.
fn price_expert_owned(
    model: &ModelGeometry,
    moe: &MoeGeometry,
    expert_ranges: &[IndexRange],
    shared_owner: SharedExpertOwner,
    active_caps: &[&CalibratedDevice],
    link: &LinkCurve,
    workload: &WorkloadPrior,
) -> ExpertOwnedPrice {
    price_expert_owned_with_cache(
        model,
        moe,
        expert_ranges,
        shared_owner,
        active_caps,
        link,
        workload,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn price_expert_owned_with_cache(
    model: &ModelGeometry,
    moe: &MoeGeometry,
    expert_ranges: &[IndexRange],
    shared_owner: SharedExpertOwner,
    active_caps: &[&CalibratedDevice],
    link: &LinkCurve,
    workload: &WorkloadPrior,
    prefill_cache: Option<&ownership::PrefillCutCache>,
) -> ExpertOwnedPrice {
    let p = expert_ranges.len();
    debug_assert_eq!(p, active_caps.len());
    let e_total_u64 = moe.routed_experts.max(1);
    let k = moe.selected_experts.min(e_total_u64);
    let expert_bytes = moe.expert_bytes as f64;
    let expert_flops = moe.expert_flops_per_row(model.hidden, model.weight_bytes_per_elem);
    let shared_bytes = MoeGeometry::shared_expert_bytes_per_layer_with_gating(
        model.hidden,
        model.moe_shared_intermediate,
        model.weight_bytes_per_elem,
        model.moe_shared_gating,
    ) as f64;
    let shared_flops = MoeGeometry::shared_expert_flops_per_row_with_gating(
        model.hidden,
        model.moe_shared_intermediate,
        model.moe_shared_gating,
    );
    let layers = model.layers as f64;
    let wire_bytes = model
        .activation_bytes_per_elem
        .max(EXPERT_OWNED_WIRE_BYTES_PER_ELEM);

    let unit_decode_s: Vec<f64> = active_caps
        .iter()
        .map(|cap| roofline_seconds(expert_bytes, expert_flops, 1, cap))
        .collect();
    let rank_decode_layer_s = |r: usize, x: u64| -> f64 {
        let has_shared = shared_owner == SharedExpertOwner::Rank(r) && shared_bytes > 0.0;
        if !has_shared {
            x as f64 * unit_decode_s[r]
        } else {
            let bytes = x as f64 * expert_bytes + shared_bytes;
            let flops = x as f64 * expert_flops + shared_flops;
            roofline_seconds(bytes, flops, 1, active_caps[r])
        }
    };

    let counts: Vec<_> = expert_ranges.iter().map(|r| r.len()).collect();
    let expected_layer_dec_s = ownership::peak(&counts, k, rank_decode_layer_s);

    let decode_compute_seconds = layers * expected_layer_dec_s;
    let decode_allreduce_seconds =
        layers * link.allreduce_rows_seconds(1, model.hidden, wire_bytes);

    // 2. Prefill (M = prefill_rows): E[max_r T_r] over per-rank
    //    (touched_r, padded_tiles_r) distributions via `ownership::prefill_peak`,
    //    plus full shared expert on `shared_owner`.
    let prefill_rows = workload.prefill_rows.max(1);
    let rank_prefill_cost = |r: usize, touched_r: u64, padded_tiles_r: u64| {
        let has_shared = shared_owner == SharedExpertOwner::Rank(r) && shared_bytes > 0.0;
        let bytes_r = touched_r as f64 * expert_bytes
            + if has_shared { shared_bytes } else { 0.0 };
        let flops_r = (padded_tiles_r * ROUTED_TILE_ROWS) as f64 * expert_flops
            + if has_shared {
                prefill_rows as f64 * shared_flops
            } else {
                0.0
            };
        let mem = bytes_r / active_caps[r].bandwidth_bytes_per_sec();
        let comp = flops_r / active_caps[r].compute_flops_per_sec();
        mem.max(comp)
    };
    let layer_pre_s = match prefill_cache {
        Some(cache) => cache.eval_peak(&counts, rank_prefill_cost),
        None => ownership::prefill_peak(&counts, k, prefill_rows, ROUTED_TILE_ROWS, rank_prefill_cost),
    };

    let prefill_compute_seconds = layers * layer_pre_s;
    let prefill_allreduce_seconds =
        layers * link.allreduce_rows_seconds(prefill_rows, model.hidden, wire_bytes);

    ExpertOwnedPrice {
        decode_compute_seconds,
        decode_allreduce_seconds,
        prefill_compute_seconds,
        prefill_allreduce_seconds,
    }
}

/// Partition an aligned feature axis `[0, total)` into `weights.len()` non-empty
/// `align`-aligned contiguous ranges proportional to `weights`.
fn partition_aligned_axis(total: u64, weights: &[f64], align: u64) -> Option<Vec<IndexRange>> {
    let align = align.max(1);
    if !total.is_multiple_of(align) {
        return None;
    }
    let blocks = total / align;
    let block_ranges = weighted_expert_ranges(blocks, weights)?;
    Some(
        block_ranges
            .into_iter()
            .map(|r| IndexRange::new(r.start * align, r.end * align))
            .collect(),
    )
}

#[derive(Clone, Debug)]
enum ExpertCandidateMode {
    DefaultOrFeatureSplit,
    ExpertOwned {
        shared_owner: SharedExpertOwner,
        ranges: Vec<IndexRange>,
        price: ExpertOwnedPrice,
    },
    StreamedEp {
        shared_owner: SharedExpertOwner,
        ranges: Vec<IndexRange>,
        price: ExpertOwnedPrice,
    },
}

/// Price extra `(decode_miss_seconds, prefill_miss_seconds)` incurred when a
/// bank-streamed MoE candidate (`is_bank_streamed()`) cannot hold all owned
/// routed experts in Tier-0 VRAM and must stream misses over the host link.
///
/// Uses the same `Hypergeometric(E, E_r, K)` decode and `Binomial(M, K / E)`
/// prefill routing model as [`price_expert_owned`], with single-owner EP
/// partitioning across ranks for `P >= 2`.
fn price_streamed_moe_misses(
    model: &ModelGeometry,
    moe: &MoeGeometry,
    transfer_bw: PositiveF64,
    spare_vram_per_rank: &[u64],
    ranges: &[IndexRange],
    workload: &WorkloadPrior,
) -> (f64, f64) {
    price_streamed_moe_misses_with_cache(
        model,
        moe,
        transfer_bw,
        spare_vram_per_rank,
        ranges,
        workload,
        None,
    )
}

fn price_streamed_moe_misses_with_cache(
    model: &ModelGeometry,
    moe: &MoeGeometry,
    transfer_bw: PositiveF64,
    spare_vram_per_rank: &[u64],
    ranges: &[IndexRange],
    workload: &WorkloadPrior,
    prefill_cache: Option<&ownership::PrefillCutCache>,
) -> (f64, f64) {
    let p = spare_vram_per_rank.len();
    if p == 0 || moe.routed_experts == 0 || moe.selected_experts == 0 || moe.expert_bytes == 0 {
        return (0.0, 0.0);
    }
    let transfer_bw = transfer_bw.get();
    let e_total_u64 = moe.routed_experts.max(1);
    let k = moe.selected_experts.min(e_total_u64);
    let layers = model.layers as f64;
    let expert_bytes = moe.expert_bytes as f64;
    let prefill_rows = workload.prefill_rows.max(1);

    assert_eq!(ranges.len(), p);
    let expert_counts: Vec<_> = ranges.iter().map(|r| r.len()).collect();

    let routed_weight_layers = model.moe_routed_weight_layers() as f64;
    let miss_frac: Vec<f64> = (0..p)
        .map(|r| {
            let owned_bytes = routed_weight_layers * expert_counts[r] as f64 * expert_bytes;
            if owned_bytes <= 0.0 {
                0.0
            } else {
                let hit = (spare_vram_per_rank[r] as f64 / owned_bytes).clamp(0.0, 1.0);
                1.0 - hit
            }
        })
        .collect();

    let expected_layer_dec_miss = ownership::peak(&expert_counts, k, |r, x| {
        miss_frac[r] * x as f64 * expert_bytes / transfer_bw
    });

    let rank_miss_cost = |r: usize, touched_r: u64| {
        miss_frac[r] * touched_r as f64 * expert_bytes / transfer_bw
    };
    let layer_pre_miss = match prefill_cache {
        Some(cache) => cache.eval_touched_peak(&expert_counts, rank_miss_cost),
        None => ownership::prefill_touched_peak(&expert_counts, k, prefill_rows, rank_miss_cost),
    };

    (layers * expected_layer_dec_miss, layers * layer_pre_miss)
}

fn workload_rank_weights(
    active_caps: &[&CalibratedDevice],
    norm_dec: f64,
    norm_pre: f64,
) -> Vec<f64> {
    let sum_bw: f64 = active_caps
        .iter()
        .map(|d| d.bandwidth_bytes_per_sec())
        .sum::<f64>();
    let sum_flops: f64 = active_caps
        .iter()
        .map(|d| d.compute_flops_per_sec())
        .sum::<f64>();
    active_caps
        .iter()
        .map(|d| {
            norm_dec * (d.bandwidth_bytes_per_sec() / sum_bw)
                + norm_pre * (d.compute_flops_per_sec() / sum_flops)
        })
        .collect()
}

/// Price a uniform-across-experts MoE layout (`FeatureSplit` with per-rank
/// intermediate fractions and `1x` AllReduce per layer, or `Replicated` with
/// `1.0` fractions and `0` MoE AllReduces) on the same basis as
/// [`price_expert_owned`].
#[allow(clippy::too_many_arguments)]
fn price_uniform_routed_moe(
    model: &ModelGeometry,
    moe: &MoeGeometry,
    routed_fracs: &[f64],
    shared_fracs: &[f64],
    active_caps: &[&CalibratedDevice],
    link: &LinkCurve,
    workload: &WorkloadPrior,
    has_allreduce: bool,
) -> (f64, f64, f64, f64) {
    let p = active_caps.len();
    let e_total_u64 = moe.routed_experts.max(1);
    let k_u64 = moe.selected_experts.min(e_total_u64);
    let k = k_u64 as f64;
    let expert_bytes = moe.expert_bytes as f64;
    let expert_flops = moe.expert_flops_per_row(model.hidden, model.weight_bytes_per_elem);
    let shared_bytes = MoeGeometry::shared_expert_bytes_per_layer_with_gating(
        model.hidden,
        model.moe_shared_intermediate,
        model.weight_bytes_per_elem,
        model.moe_shared_gating,
    ) as f64;
    let shared_flops = MoeGeometry::shared_expert_flops_per_row_with_gating(
        model.hidden,
        model.moe_shared_intermediate,
        model.moe_shared_gating,
    );
    let layers = model.layers as f64;
    let prefill_rows = workload.prefill_rows.max(1);

    let layer_dec_s = (0..p)
        .map(|r| {
            let bytes = k * expert_bytes * routed_fracs[r] + shared_bytes * shared_fracs[r];
            let flops = k * expert_flops * routed_fracs[r] + shared_flops * shared_fracs[r];
            roofline_seconds(bytes, flops, 1, active_caps[r])
        })
        .fold(0.0f64, f64::max);

    let layer_pre_s = ownership::prefill_peak(
        &[e_total_u64],
        k_u64,
        prefill_rows,
        ROUTED_TILE_ROWS,
        |_, active_routed, padded_tiles| {
            let active_routed = active_routed as f64;
            let padded_tokens = (padded_tiles * ROUTED_TILE_ROWS) as f64;
            (0..p)
                .map(|r| {
                    let bytes = active_routed * expert_bytes * routed_fracs[r]
                        + shared_bytes * shared_fracs[r];
                    let flops = padded_tokens * expert_flops * routed_fracs[r]
                        + prefill_rows as f64 * shared_flops * shared_fracs[r];
                    let mem = bytes / active_caps[r].bandwidth_bytes_per_sec();
                    let comp = flops / active_caps[r].compute_flops_per_sec();
                    mem.max(comp)
                })
                .fold(0.0f64, f64::max)
        },
    );

    let (dec_ar_s, pre_ar_s) = if has_allreduce {
        let wire_bytes = model
            .activation_bytes_per_elem
            .max(EXPERT_OWNED_WIRE_BYTES_PER_ELEM);
        (
            layers * link.allreduce_rows_seconds(1, model.hidden, wire_bytes),
            layers * link.allreduce_rows_seconds(prefill_rows, model.hidden, wire_bytes),
        )
    } else {
        (0.0, 0.0)
    };
    (layers * layer_dec_s, dec_ar_s, layers * layer_pre_s, pre_ar_s)
}

/// Capacity-only admission for a single uncalibrated (`DiscoveryDevice`) GPU.
/// Never reads or invents device rates; emits `SingleGpuComparison::PendingObligations`.
fn place_single_discovery(
    input: &PlacementInput,
    model: &ModelGeometry,
    device_index: usize,
    dev: &DiscoveryDevice,
) -> Option<PlacementPlan> {
    let layers = model.effective_attention_layers();
    for layer in layers {
        if layer.q_heads == 0
            || layer.kv_heads == 0
            || layer.head_dim == 0
            || !layer.q_heads.is_multiple_of(layer.kv_heads)
        {
            return None;
        }
    }
    let min_streamed_bank_bytes = model
        .moe
        .as_ref()
        .filter(|m| m.is_bank_streamed())
        .map_or(0, MoeGeometry::streamed_bank_floor_bytes);
    let streamed_overhead_delta = model
        .moe
        .as_ref()
        .filter(|m| m.is_bank_streamed())
        .map_or(0, |moe| moe.streamed_overhead_delta_bytes);
    let weight_bytes = model.resident_weight_bytes();
    let kv_bytes = input
        .target_kv_budget_bytes
        .checked_add(model.rank0_unsharded_kv_bytes)?;
    let effective_vram = dev.vram_available_bytes.checked_sub(streamed_overhead_delta)?;
    let mandatory = weight_bytes.checked_add(kv_bytes)?;
    let spare = effective_vram.checked_sub(mandatory)?;
    if spare < min_streamed_bank_bytes {
        return None;
    }

    let mut remaining_spare = vec![spare];
    let mut spare_entries = Vec::new();
    if let MoeArch::Routed(moe) = &model.moe {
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
            if slots_per_rank[0] > 0 {
                spare_entries.push(SpareVramEntry::funded(
                    SpareVramKind::UniqueExpertSlot,
                    vec![(0, slots_per_rank[0] * slot_bytes)],
                    slots_per_rank[0] as f64 * moe.unique_slot_seconds_saved,
                ));
            } else {
                spare_entries.push(SpareVramEntry::unfunded(
                    SpareVramKind::UniqueExpertSlot,
                    slot_bytes,
                    moe.unique_slot_seconds_saved,
                ));
            }
        }
    }

    let full_ffn = IndexRange::new(0, model.ffn_intermediate);
    let ffn_placement = FfnPlacement {
        residency: vec![DeviceFfnResidency {
            device_index,
            exclusive: full_ffn,
            resident: full_ffn,
            overlap_bytes: 0,
        }],
        overlap_columns: 0,
        overlap_fraction: 0.0,
        overlap_vram_bytes: 0,
        dispatch_by_row_class: DISPATCH_ROW_CLASSES
            .iter()
            .map(|&rows| RowClassDispatch {
                rows,
                cuts: Vec::new(),
                ranges: vec![full_ffn],
            })
            .collect(),
    };
    let attention_placement = AttentionPlacement {
        kv_replicated: false,
        kv_head_ranges: vec![IndexRange::new(0, model.kv_heads)],
        q_head_ranges: vec![IndexRange::new(0, model.q_heads)],
        kv_bytes_per_device: vec![kv_bytes],
        shifted_for_vram: false,
    };
    let vocab_placement = VocabPlacement {
        alignment: lcm_u64(VOCAB_BITMASK_ALIGN, model.k_align.max(1)),
        ranges: vec![IndexRange::new(0, model.vocab)],
    };
    let expert_ownership = match &model.moe {
        MoeArch::Routed(moe) if matches!(moe.residency, MoeResidencyMode::StreamedOnly) => {
            ExpertOwnership::Streamed {
                ranges: vec![IndexRange::new(0, moe.routed_experts)],
                shared_owner: SharedExpertOwner::NoneInModel,
            }
        }
        _ => ExpertOwnership::Resident(ExpertPlacement::Replicated),
    };

    Some(PlacementPlan {
        active_devices: vec![device_index],
        decode_active_devices: vec![device_index],
        prefill_active_devices: vec![device_index],
        sublayers: SublayerPlacement {
            ffn: ffn_placement,
            attention: attention_placement,
            vocab: vocab_placement,
        },
        spare_vram: SpareVramOrder::new(spare_entries),
        break_even: SingleGpuComparison::PendingObligations,
        exposed_submit_overhead_seconds: 0.0,
        full_model_overlap_funded: false,
        recurrent_mixers: RecurrentPlacement::Replicated,
        expert_ownership,
        device_weight_bytes: vec![weight_bytes],
        device_kv_bytes: vec![kv_bytes],
        device_overlap_bytes: vec![0],
    })
}

#[allow(clippy::too_many_arguments)]
fn place_calibrated_with_modes(
    input: &PlacementInput,
    model: &ModelGeometry,
    group: &CalibratedGroup<'_>,
    norm_dec: f64,
    norm_pre: f64,
    shard_recurrent_mixers: bool,
    expert_mode: &ExpertCandidateMode,
    dispatch: Dispatch,
    static_ffn_cuts: &[u64],
    has_routing: bool,
) -> Option<PlacementPlan> {
    let (active_devices, active_caps): (&[usize], &[&CalibratedDevice]) = match group {
        CalibratedGroup::Single {
            device_index,
            device,
        } => (std::slice::from_ref(device_index), std::slice::from_ref(device)),
        CalibratedGroup::Multi { devices, caps, .. } => (devices, caps),
    };
    let p = active_devices.len();

    // 1. Vocab / LM-head placement aligned to lcm(32, k_align).
    let vocab_placement = solve_vocab(active_caps, model);

    // 2. Static FFN baseline & partitions for recurrent mixers and MoE experts.
    let k_align = model.k_align.max(1);
    let ideal_ffn_cuts_by_m = match dispatch {
        Dispatch::FixedImports => DISPATCH_ROW_CLASSES
            .iter()
            .map(|&rows| (rows, static_ffn_cuts.to_vec()))
            .collect(),
        Dispatch::PerRow => compute_ideal_ffn_cuts(active_caps, model, k_align),
    };
    let static_ffn_ranges = cuts_to_ranges(static_ffn_cuts, model.ffn_intermediate);
    let workload_weights = if p == 1 {
        vec![1.]
    } else {
        workload_rank_weights(active_caps, norm_dec, norm_pre)
    };
    let rank_weights: Vec<f64> = if model.ffn_intermediate > 0 {
        static_ffn_ranges.iter().map(|r| r.len() as f64).collect()
    } else {
        workload_weights.clone()
    };

    let recurrent_partitions = if shard_recurrent_mixers {
        let rec = model.mixer.as_ref()?;
        Some(weighted_recurrent_ranges(
            rec.key_heads,
            rec.value_heads,
            rec.width,
            rec.tiled,
            &rank_weights,
            k_align,
        )?)
    } else {
        None
    };
    let expert_owned_partition = match expert_mode {
        ExpertCandidateMode::ExpertOwned {
            shared_owner,
            ranges,
            ..
        } => Some((ranges.clone(), *shared_owner)),
        _ => None,
    };
    let streamed_shared_owner = match expert_mode {
        ExpertCandidateMode::StreamedEp { shared_owner, .. } => {
            if let SharedExpertOwner::Rank(owner) = *shared_owner {
                if owner >= p {
                    return None;
                }
            }
            *shared_owner
        }
        ExpertCandidateMode::DefaultOrFeatureSplit
            if p > 1
                && model.moe_shared_intermediate > 0
                && model.moe.as_ref().is_some_and(MoeGeometry::is_bank_streamed) =>
        {
            SharedExpertOwner::Rank(0)
        }
        _ => SharedExpertOwner::NoneInModel,
    };
    let feature_split_partition = if expert_owned_partition.is_none()
        && p > 1
        && !model.moe.as_ref().is_some_and(MoeGeometry::is_bank_streamed)
    {
        model.moe.as_ref().and_then(|moe| {
            let exp_inter = moe.expert_intermediate(model.hidden, model.weight_bytes_per_elem);
            let ranges = partition_aligned_axis(exp_inter, &rank_weights, k_align)?;
            let shared_ranges = if model.moe_shared_intermediate > 0 {
                partition_aligned_axis(model.moe_shared_intermediate, &rank_weights, k_align)?
            } else {
                Vec::new()
            };
            Some((exp_inter, ranges, shared_ranges))
        })
    } else {
        None
    };
    let shared_bytes_all_layers = model.moe_shared_weight_layers().checked_mul(
        MoeGeometry::shared_expert_bytes_per_layer_with_gating(
            model.hidden,
            model.moe_shared_intermediate,
            model.weight_bytes_per_elem,
            model.moe_shared_gating,
        ),
    )?;

    // Compute exact per-rank non-attention bytes (replacing dense FFN with MoE
    // weights and including recurrent shares) BEFORE `solve_attention` so KV-head
    // headroom shifting sees tight-VRAM `shared_owner` / MoE / recurrent ranks.
    //
    // When `tied_embeddings` is true, `sliced_for_rank` forces the tied
    // embedding/output table `Full` on every rank, so every rank must be
    // charged the FULL `lm_head_bytes()` (never undercharged by `1/P`).
    let ffn_col_bytes_all_layers =
        model.ffn_weight_layers() as f64 * model.ffn_column_bytes_per_layer();
    let embed_per_device = if model.tied_embeddings {
        model.lm_head_bytes()
    } else {
        model.embed_bytes()
    };
    let mut extra_recurrent_per_rank = Vec::with_capacity(p);
    let mut non_attn_base_bytes = Vec::with_capacity(p);
    let mut non_attn_weight_bytes = Vec::with_capacity(p);
    for r in 0..p {
        let extra_recurrent_bytes = if p > 1 {
            match (&model.mixer, &recurrent_partitions) {
                (MixerArch::HybridRecurrent(rec), None) => {
                    let total = rec
                        .total_sharded_weight_bytes
                        .saturating_add(rec.total_sharded_state_bytes);
                    total.saturating_sub(total / p as u64)
                }
                (MixerArch::HybridRecurrent(rec), Some(parts)) => {
                    let total = rec
                        .total_sharded_weight_bytes
                        .saturating_add(rec.total_sharded_state_bytes);
                    let rank_share = ((total as u128 * parts[r].1.len() as u128)
                        / rec.value_heads.max(1) as u128) as u64;
                    rank_share.saturating_sub(total / p as u64)
                }
                _ => 0,
            }
        } else {
            0
        };
        let ffn_or_moe_bytes = if let Some((ref ranges, shared_owner)) = expert_owned_partition {
            let moe = model.moe.as_ref()?;
            let owned_routed = ranges[r]
                .len()
                .checked_mul(model.moe_routed_weight_layers())?
                .checked_mul(moe.expert_bytes)?;
            let owned_shared = if shared_owner == SharedExpertOwner::Rank(r) {
                shared_bytes_all_layers
            } else {
                0
            };
            owned_routed.checked_add(owned_shared)?
        } else if let Some(moe) = model.moe.as_ref().filter(|m| m.is_resident_moe()) {
            let total_routed = moe
                .routed_experts
                .checked_mul(model.moe_routed_weight_layers())?
                .checked_mul(moe.expert_bytes)?;
            let (owned_routed, owned_shared) = if p > 1 {
                if let Some((exp_inter, ref ranges, ref shared_ranges)) =
                    feature_split_partition
                        .as_ref()
                        .filter(|_| !moe.feature_split_fidelity_excluded)
                {
                    let rank_weight_frac = ranges[r].len() as f64 / (*exp_inter).max(1) as f64;
                    let routed = (total_routed as f64 * rank_weight_frac).ceil() as u64;
                    let shared =
                        if !shared_ranges.is_empty() && model.moe_shared_intermediate > 0 {
                            let shared_frac = shared_ranges[r].len() as f64
                                / model.moe_shared_intermediate as f64;
                            (shared_bytes_all_layers as f64 * shared_frac).ceil() as u64
                        } else {
                            shared_bytes_all_layers
                        };
                    (routed, shared)
                } else {
                    (total_routed, shared_bytes_all_layers)
                }
            } else {
                (total_routed, shared_bytes_all_layers)
            };
            owned_routed.checked_add(owned_shared)?
        } else {
            let ffn_b =
                (static_ffn_ranges[r].len() as f64 * ffn_col_bytes_all_layers).ceil() as u64;
            let owned_shared = if model.moe.is_routed() && shared_bytes_all_layers > 0 {
                if p > 1 && model.moe.as_ref().is_some_and(MoeGeometry::is_bank_streamed) {
                    // Streamed EP (`MeshShardPlan::apply_streamed_bank`) assigns
                    // shared experts to `streamed_shared_owner`; non-owner ranks
                    // drop them.
                    if streamed_shared_owner == SharedExpertOwner::Rank(r) {
                        shared_bytes_all_layers
                    } else {
                        0
                    }
                } else if p > 1 {
                    if let Some((_, _, ref shared_ranges)) =
                        feature_split_partition.as_ref().filter(|_| {
                            !model
                                .moe
                                .as_ref()
                                .is_some_and(|m| m.feature_split_fidelity_excluded)
                        })
                    {
                        if !shared_ranges.is_empty() && model.moe_shared_intermediate > 0 {
                            let shared_frac = shared_ranges[r].len() as f64
                                / model.moe_shared_intermediate as f64;
                            (shared_bytes_all_layers as f64 * shared_frac).ceil() as u64
                        } else {
                            shared_bytes_all_layers
                        }
                    } else {
                        shared_bytes_all_layers
                    }
                } else {
                    shared_bytes_all_layers
                }
            } else {
                0
            };
            ffn_b.checked_add(owned_shared)?
        };
        let lm_b = if model.tied_embeddings {
            0
        } else if r == 0 && model.rank0_full_lm_head {
            model.lm_head_bytes()
        } else {
            (vocab_placement.ranges[r].len() as f64
                * model.hidden as f64
                * model.weight_bytes_per_elem.get())
            .ceil() as u64
        };
        let rank0_aux = if r == 0 {
            model.rank0_auxiliary_weight_bytes
        } else {
            0
        };
        let base_non_attn = ffn_or_moe_bytes
            .checked_add(lm_b)?
            .checked_add(embed_per_device)?
            .checked_add(model.extra_replicated_weight_bytes)?
            .checked_add(rank0_aux)?;
        extra_recurrent_per_rank.push(extra_recurrent_bytes);
        non_attn_base_bytes.push(base_non_attn);
        non_attn_weight_bytes.push(base_non_attn.checked_add(extra_recurrent_bytes)?);
    }

    // Bank-streamed MoE requires per-rank VRAM room for at least one active
    // top-K expert window (or explicit bank floor). Account for this floor
    // when partitioning attention + KV heads so VRAM-headroom shifting moves
    // heads away from a heavy rank 0 (carrying shared experts / drafter) rather
    // than leaving rank 0 below the streamed bank floor.
    let min_streamed_bank_bytes = model
        .moe
        .as_ref()
        .filter(|m| m.is_bank_streamed())
        .map_or(0, MoeGeometry::streamed_bank_floor_bytes);
    let streamed_overhead_delta = model
        .moe
        .as_ref()
        .filter(|m| m.is_bank_streamed())
        .map_or(0, |moe| moe.streamed_overhead_delta_bytes);
    let mut non_attn_plus_bank_floor: Vec<u64> = non_attn_weight_bytes
        .iter()
        .map(|&w| {
            w.checked_add(min_streamed_bank_bytes)
                .and_then(|v| v.checked_add(streamed_overhead_delta))
        })
        .collect::<Option<Vec<_>>>()?;
    non_attn_plus_bank_floor[0] =
        non_attn_plus_bank_floor[0].checked_add(model.rank0_unsharded_kv_bytes)?;

    let (mut attention_placement, attn_weight_bytes) = solve_attention(
        active_caps,
        model,
        input.target_kv_budget_bytes,
        &non_attn_plus_bank_floor,
    )?;
    attention_placement.kv_bytes_per_device[0] = attention_placement.kv_bytes_per_device[0]
        .checked_add(model.rank0_unsharded_kv_bytes)?;

    // 3. Per-rank mandatory VRAM feasibility gate (checked_sub: reject on any overflow).
    let mut base_rank_weight_bytes = Vec::with_capacity(p);
    let mut device_weight_bytes = Vec::with_capacity(p);
    let mut spare_vram_per_rank = Vec::with_capacity(p);
    for r in 0..p {
        let base_w = non_attn_base_bytes[r].checked_add(attn_weight_bytes[r])?;
        let weight_bytes = non_attn_weight_bytes[r].checked_add(attn_weight_bytes[r])?;
        let effective_vram = active_caps[r]
            .vram_available_bytes
            .checked_sub(streamed_overhead_delta)?;
        let mandatory = weight_bytes.checked_add(attention_placement.kv_bytes_per_device[r])?;
        let spare = effective_vram.checked_sub(mandatory)?;
        if spare < min_streamed_bank_bytes {
            return None;
        }
        base_rank_weight_bytes.push(base_w);
        device_weight_bytes.push(weight_bytes);
        spare_vram_per_rank.push(spare);
    }

    let mut be = if !model.uses_moe_compute() || has_routing {
        SingleGpuComparison::Compared(match group {
            CalibratedGroup::Single {
                device_index,
                device,
            } => break_even_single(
                *device_index,
                device,
                model,
                input.target_kv_budget_bytes,
                input.workload,
            ),
            CalibratedGroup::Multi {
                devices,
                caps,
                link,
            } => break_even(
                devices,
                caps,
                link,
                model,
                input.target_kv_budget_bytes,
                input.workload,
            ),
        })
    } else {
        SingleGpuComparison::PendingObligations
    };

    // Single per-rank spare-VRAM balance shared across ALL optional consumers
    // (FFN overlap band, MoE unique slots, MoE hot-expert shadow overlap, and
    // FullModelOverlap) so no byte can ever be double-spent across consumers.
    let initial_kv_bytes = attention_placement.kv_bytes_per_device.clone();
    let mut remaining_spare = spare_vram_per_rank.clone();

    // 4. Slack-funded FFN overlap band + per-row-class dispatch cuts f*(M).
    let (ffn_placement, ffn_overlap_entries) = solve_ffn_with_overlap(
        active_devices,
        active_caps,
        model,
        input.workload,
        k_align,
        &ideal_ffn_cuts_by_m,
        static_ffn_cuts,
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
    if let MoeArch::Routed(moe) = &model.moe {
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
    let rank0_has_full_kv =
        attention_placement.kv_head_ranges[0] == IndexRange::new(0, model.kv_heads);
    let mut full_model_overlap_funded = false;
    let mut full_kv_replicated_on_decode_rank = p == 1 || rank0_has_full_kv;
    if p > 1
        && dispatch == Dispatch::PerRow
        && be
            .compared()
            .is_some_and(BreakEvenAnalysis::full_model_overlap_fits)
        && expert_owned_partition.is_none()
        && !model.moe.as_ref().is_some_and(MoeGeometry::is_bank_streamed)
    {
        let be_ref = be.compared()?;
        let resident_weights = model.resident_weight_bytes();
        let need_extra_weights: Vec<u64> = (0..p)
            .map(|r| {
                resident_weights
                    .saturating_sub(base_rank_weight_bytes[r])
                    .saturating_sub(device_overlap_bytes[r])
            })
            .collect();
        let extra_weight_bytes: u64 = need_extra_weights.iter().copied().sum();
        let total_kv_rank0 = input
            .target_kv_budget_bytes
            .saturating_add(model.rank0_unsharded_kv_bytes);
        let extra_kv_rank0 =
            total_kv_rank0.saturating_sub(attention_placement.kv_bytes_per_device[0]);
        let rank0_can_hold_full_kv = remaining_spare[0]
            .checked_sub(need_extra_weights[0])
            .is_some_and(|rem| rem >= extra_kv_rank0);

        let wants_single_rank0_phase =
            !be_ref.prefer_multi_gpu_decode || !be_ref.prefer_multi_gpu_prefill;
        let fund_rank0_kv =
            wants_single_rank0_phase && rank0_can_hold_full_kv && !rank0_has_full_kv;

        let total_extra_bytes = extra_weight_bytes.saturating_add(if fund_rank0_kv {
            extra_kv_rank0
        } else {
            0
        });

        if total_extra_bytes > 0 {
            let prefill_saved = be_ref
                .full_model_overlap
                .replicated_prefill_seconds()
                .map_or(0.0, |rep| (be_ref.multi_gpu_prefill_seconds - rep).max(0.0));
            let decode_saved = if !be_ref.prefer_multi_gpu_decode && rank0_can_hold_full_kv {
                (be_ref.multi_gpu_decode_seconds - be_ref.single_gpu_decode_seconds).max(0.0)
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
                            device_overlap_bytes[r].saturating_add(need_extra_weights[r]);
                    }
                    if fund_rank0_kv {
                        attention_placement.kv_bytes_per_device[0] = total_kv_rank0;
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

    // 6. Determine ExpertPlacement and score this feasible candidate using its
    //    actual materialized decode/prefill modes (including recurrent sharding
    //    and ExpertOwned / FeatureSplit / Replicated MoE pricing).
    if shard_recurrent_mixers && full_model_overlap_funded {
        return None;
    }
    let expert_placement = if let Some((expert_ranges, shared_owner)) = expert_owned_partition {
        ExpertPlacement::ExpertOwned {
            expert_ranges,
            shared_owner,
        }
    } else if p > 1 && !full_model_overlap_funded {
        if let MoeArch::Routed(moe) = &model.moe {
            if moe.is_resident_moe() && moe.feature_split_fidelity_excluded {
                return None;
            }
            if let Some((_, ranges, shared_ranges)) = feature_split_partition {
                ExpertPlacement::FeatureSplit {
                    ranges,
                    shared_ranges,
                }
            } else {
                ExpertPlacement::Replicated
            }
        } else {
            ExpertPlacement::Replicated
        }
    } else {
        ExpertPlacement::Replicated
    };
    if let MoeArch::Routed(moe) = &model.moe {
        expert_placement
            .validate(moe.routed_experts, p)
            .expect("invariant violated: invalid ExpertPlacement constructed by solver");
    }

    if shard_recurrent_mixers {
        if let (
            Some(be_mut),
            MixerArch::HybridRecurrent(rec),
            Some(parts),
            CalibratedGroup::Multi { link, .. },
        ) = (be.compared_mut(), &model.mixer, &recurrent_partitions, group)
        {
            let (dec_delta, pre_delta, dec_ar_s, pre_ar_s) = recurrent_sharding_deltas(
                model,
                rec,
                parts,
                active_caps,
                link,
                &input.workload,
            );
            be_mut.multi_gpu_decode_seconds += dec_delta;
            be_mut.multi_gpu_prefill_seconds += pre_delta;
            be_mut.decode_comm_seconds += dec_ar_s;
            be_mut.prefill_comm_seconds += pre_ar_s;
            be_mut.prefer_multi_gpu_decode = !be_mut.single_gpu_fits
                || be_mut.multi_gpu_decode_seconds < be_mut.single_gpu_decode_seconds;
            be_mut.prefer_multi_gpu_prefill = !be_mut.single_gpu_fits
                || be_mut.multi_gpu_prefill_seconds < be_mut.single_gpu_prefill_seconds;
        }
    }
    let streamed_ranges = model
        .moe
        .as_ref()
        .filter(|m| matches!(m.residency, MoeResidencyMode::StreamedOnly))
        .map(|moe| match expert_mode {
            ExpertCandidateMode::StreamedEp { ranges, .. } => ranges.clone(),
            _ if p == 1 => vec![IndexRange::new(0, moe.routed_experts)],
            _ => {
                // Degenerate case where `routed_experts < p`: every expert gets
                // its own rank and remaining ranks hold empty ranges.
                debug_assert!(moe.routed_experts < p as u64);
                let total = moe.routed_experts;
                (0..p as u64)
                    .map(|i| IndexRange::new(i.min(total), (i + 1).min(total)))
                    .collect()
            }
        });
    if p > 1 && model.uses_moe_compute() {
        if let (
            Some(be_mut),
            MoeArch::Routed(moe),
            CalibratedGroup::Multi { link, .. },
        ) = (be.compared_mut(), &model.moe, group)
        {
            let actual = if moe.is_bank_streamed() {
                // Streamed multi-GPU MoE executes as single-owner streamed EP
                // (via `MeshShardPlan::apply_streamed_bank`) using the exact
                // graph-cut `StreamedEp` partition and `1x [M, H]` ExactF32
                // AllReduce per layer.
                match expert_mode {
                    ExpertCandidateMode::StreamedEp { price, .. } => price.times(),
                    _ => {
                        let ranges = streamed_ranges.as_deref().expect("streamed ownership");
                        let eo = price_expert_owned(
                            model,
                            moe,
                            ranges,
                            streamed_shared_owner,
                            active_caps,
                            link,
                            &input.workload,
                        );
                        eo.times()
                    }
                }
            } else {
                match &expert_placement {
                    ExpertPlacement::ExpertOwned { .. } => {
                        let ExpertCandidateMode::ExpertOwned { price, .. } = expert_mode else {
                            unreachable!()
                        };
                        price.times()
                    }
                    ExpertPlacement::FeatureSplit {
                        ranges,
                        shared_ranges,
                    } => {
                        let exp_inter = moe
                            .expert_intermediate(model.hidden, model.weight_bytes_per_elem)
                            .max(1) as f64;
                        let routed_fracs: Vec<f64> =
                            ranges.iter().map(|r| r.len() as f64 / exp_inter).collect();
                        let shared_fracs: Vec<f64> = if !shared_ranges.is_empty()
                            && model.moe_shared_intermediate > 0
                        {
                            shared_ranges
                                .iter()
                                .map(|r| r.len() as f64 / model.moe_shared_intermediate as f64)
                                .collect()
                        } else if model.moe_shared_intermediate > 0 {
                            vec![1.0; p]
                        } else {
                            vec![0.0; p]
                        };
                        price_uniform_routed_moe(
                            model,
                            moe,
                            &routed_fracs,
                            &shared_fracs,
                            active_caps,
                            link,
                            &input.workload,
                            true,
                        )
                    }
                    ExpertPlacement::Replicated => {
                        let ones = vec![1.0; p];
                        let shared_ones = if model.moe_shared_intermediate > 0 {
                            vec![1.0; p]
                        } else {
                            vec![0.0; p]
                        };
                        price_uniform_routed_moe(
                            model,
                            moe,
                            &ones,
                            &shared_ones,
                            active_caps,
                            link,
                            &input.workload,
                            false,
                        )
                    }
                }
            };

            apply_moe_price(be_mut, input, model, active_caps, link, actual);
        }
    }

    // Price Tier-0 VRAM miss streaming penalty for bank-streamed MoE candidates
    // on both P == 1 and P >= 2 so resident, single-GPU streamed, and multi-GPU
    // streamed EP candidates compete on the same physical step-seconds scale.
    // Deduct per-rank `elastic_bank_reserve_bytes` from elastic bank spare VRAM
    // above the mandatory bank floor so WDDM / TTM / UMA safety reserves are
    // never counted as usable elastic expert-bank capacity.
    if model.moe.as_ref().is_some_and(MoeGeometry::missing_transfer) {
        be = SingleGpuComparison::PendingObligations;
    }
    if let (Some(be_mut), Some(moe)) = (
        be.compared_mut(),
        model.moe.as_ref().filter(|m| m.is_bank_streamed()),
    ) {
        let transfer_bw = moe
            .streamed_transfer
            .bytes_per_sec()
            .expect("invariant violated: missing_transfer already cleared break_even");
        let elastic_spare: Vec<u64> = remaining_spare
            .iter()
            .enumerate()
            .map(|(r, &spare)| {
                spare
                    .saturating_sub(active_caps[r].elastic_bank_reserve_bytes)
                    .max(min_streamed_bank_bytes.min(spare))
            })
            .collect();
        let ranges = streamed_ranges.as_deref().expect("streamed ownership");
        let (dec_miss_s, pre_miss_s) = price_streamed_moe_misses(
            model,
            moe,
            transfer_bw,
            &elastic_spare,
            ranges,
            &input.workload,
        );
        if p == 1 {
            be_mut.single_gpu_decode_seconds += dec_miss_s;
            be_mut.single_gpu_prefill_seconds += pre_miss_s;
            be_mut.multi_gpu_decode_seconds = be_mut.single_gpu_decode_seconds;
            be_mut.multi_gpu_prefill_seconds = be_mut.single_gpu_prefill_seconds;
        } else {
            be_mut.multi_gpu_decode_seconds += dec_miss_s;
            be_mut.multi_gpu_prefill_seconds += pre_miss_s;
            // Price rank-0 single-GPU streaming miss on the same basis so
            // break_even reflects actual single-GPU streamed cost.
            let rank0_raw_spare = active_caps[0]
                .vram_available_bytes
                .saturating_sub(streamed_overhead_delta)
                .saturating_sub(
                    model
                        .resident_weight_bytes()
                        .saturating_add(input.target_kv_budget_bytes)
                        .saturating_add(model.rank0_unsharded_kv_bytes),
                );
            let rank0_spare = rank0_raw_spare
                .saturating_sub(active_caps[0].elastic_bank_reserve_bytes)
                .max(min_streamed_bank_bytes.min(rank0_raw_spare));
            let single_range = [IndexRange::new(0, moe.routed_experts)];
            let (s_dec_miss, s_pre_miss) = price_streamed_moe_misses(
                model,
                moe,
                transfer_bw,
                &[rank0_spare],
                &single_range,
                &input.workload,
            );
            be_mut.single_gpu_decode_seconds += s_dec_miss;
            be_mut.single_gpu_prefill_seconds += s_pre_miss;
            be_mut.prefer_multi_gpu_decode = !be_mut.single_gpu_fits
                || be_mut.multi_gpu_decode_seconds < be_mut.single_gpu_decode_seconds;
            be_mut.prefer_multi_gpu_prefill = !be_mut.single_gpu_fits
                || be_mut.multi_gpu_prefill_seconds < be_mut.single_gpu_prefill_seconds;
        }
    }

    // Materialized coverage invariant: decode_active_devices (and prefill_active_devices)
    // may ONLY drop peers when 100% of required weights AND 100% of KV are funded and
    // materialized on rank 0.
    let rank0_has_full_coverage =
        p == 1 || (full_model_overlap_funded && full_kv_replicated_on_decode_rank);

    let decode_active_devices = if p == 1
        || (rank0_has_full_coverage && !be.compared()?.prefer_multi_gpu_decode)
    {
        vec![active_devices[0]]
    } else {
        active_devices.to_vec()
    };
    let prefill_active_devices = if p == 1
        || (rank0_has_full_coverage && !be.compared()?.prefer_multi_gpu_prefill)
    {
        vec![active_devices[0]]
    } else {
        active_devices.to_vec()
    };

    let spare_vram = SpareVramOrder::new(spare_entries);
    let exposed_submit_overhead_seconds = match group {
        CalibratedGroup::Single { .. } => 0.0,
        CalibratedGroup::Multi { link, .. } => link.additional_submit_seconds(),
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

    // Active Q/KV head ownership invariant across active prefill ranks: either
    // full attention replication on every rank, or a validated disjoint Q-head
    // partition with exact GQA KV head ranges on every rank.
    if p > 1 {
        let layers = input.model.effective_attention_layers();
        validate_attention_head_partition(
            layers,
            &attention_placement.q_head_ranges,
            &attention_placement.kv_head_ranges,
            attention_placement.kv_replicated,
            p,
            input.model.k_align,
        )
        .expect("invariant violated: invalid attention head partition");
    }

    let expert_ownership = if let Some(ranges) = streamed_ranges {
        ExpertOwnership::Streamed {
            ranges,
            shared_owner: streamed_shared_owner,
        }
    } else {
        ExpertOwnership::Resident(expert_placement)
    };

    Some(PlacementPlan {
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
        recurrent_mixers: match recurrent_partitions {
            Some(ranges) => RecurrentPlacement::Sharded { ranges },
            None => RecurrentPlacement::Replicated,
        },
        expert_ownership,
        device_weight_bytes,
        device_kv_bytes,
        device_overlap_bytes,
    })
}

/// Marginal `(decode_delta_s, prefill_delta_s, decode_ar_s, prefill_ar_s)` for
/// head-sharding `rec` using the exact per-rank `parts` across `active_caps` on
/// `link`, pricing the critical (slowest) rank rather than assuming uniform `1/P`.
fn recurrent_sharding_deltas(
    model: &ModelGeometry,
    rec: &RecurrentGeometry,
    parts: &[(IndexRange, IndexRange)],
    active_caps: &[&CalibratedDevice],
    link: &LinkCurve,
    workload: &WorkloadPrior,
) -> (f64, f64, f64, f64) {
    let nv_f = rec.value_heads.max(1) as f64;
    let min_bw = active_caps
        .iter()
        .map(|d| d.bandwidth_bytes_per_sec())
        .fold(f64::INFINITY, f64::min);

    // 1. Decode (M = 1): critical-rank replicated time vs critical-rank sharded
    //    time using exact per-rank `parts[r]` shares and `active_caps[r]` BW.
    let step_weight_bytes = rec.step_sharded_weight_bytes;
    let total_active_bytes = (step_weight_bytes + rec.total_sharded_state_bytes) as f64;
    let repl_dec_s = total_active_bytes / min_bw;
    let shard_dec_s = parts
        .iter()
        .zip(active_caps.iter())
        .map(|((_, v_range), cap)| {
            let frac = v_range.len() as f64 / nv_f;
            (total_active_bytes * frac) / cap.bandwidth_bytes_per_sec()
        })
        .fold(0.0f64, f64::max);
    let decode_ar_s = rec.layers as f64 * link.seconds(model.hidden * 4);
    let decode_delta_s = (shard_dec_s + decode_ar_s) - repl_dec_s;

    // 2. Prefill (M = prefill_rows): critical-rank replicated vs sharded
    //    roofline using exact per-rank `parts[r]` shares and `active_caps[r]`.
    let prefill_rows = workload.prefill_rows.max(1);
    let total_w_bytes = step_weight_bytes as f64;
    let sharded_params = total_w_bytes / model.weight_bytes_per_elem.get();
    let state_flops_per_row = rec.total_state_flops_per_row as f64;
    let row_flops = 2.0 * sharded_params + state_flops_per_row;
    let repl_pre_s = active_caps
        .iter()
        .map(|cap| roofline_seconds(total_w_bytes, row_flops, prefill_rows, cap))
        .fold(0.0f64, f64::max);
    let shard_pre_s = parts
        .iter()
        .zip(active_caps.iter())
        .map(|((_, v_range), cap)| {
            let frac = v_range.len() as f64 / nv_f;
            roofline_seconds(total_w_bytes * frac, row_flops * frac, prefill_rows, cap)
        })
        .fold(0.0f64, f64::max);
    let prefill_ar_s = rec.layers as f64
        * link.allreduce_rows_seconds(prefill_rows, model.hidden, model.activation_bytes_per_elem);
    let prefill_delta_s = (shard_pre_s + prefill_ar_s) - repl_pre_s;

    (decode_delta_s, prefill_delta_s, decode_ar_s, prefill_ar_s)
}

fn roofline_seconds(weight_bytes: f64, row_flops: f64, rows: u64, dev: &CalibratedDevice) -> f64 {
    let mem = weight_bytes / dev.bandwidth_bytes_per_sec();
    let comp = (rows as f64 * row_flops) / dev.compute_flops_per_sec();
    mem.max(comp)
}

fn multi_device_roofline_seconds(
    weight_bytes: f64,
    row_flops: f64,
    rows: u64,
    devs: &[&CalibratedDevice],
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

fn align_nearest(value: u64, align: u64, max_val: u64) -> u64 {
    if align <= 1 {
        return value.min(max_val);
    }
    let cap = align_down(max_val, align);
    let rounded = (value.saturating_add(align / 2) / align).saturating_mul(align);
    rounded.min(cap)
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
    devs: &[&CalibratedDevice],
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
                    let per_col = (b_col / d.bandwidth_bytes_per_sec())
                        .max((rows as f64 * f_col) / d.compute_flops_per_sec());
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

/// The same rank cost governs static minimization and overlap accounting.
fn ffn_rank_time(dev: &CalibratedDevice, model: &ModelGeometry, cols: u64, rows: u64) -> f64 {
    let layers = model.effective_ffn_layers() as f64;
    let bytes = layers * model.ffn_column_bytes_per_layer();
    let flops = layers * model.ffn_column_flops_per_layer();
    roofline_seconds(cols as f64 * bytes, cols as f64 * flops, rows, dev)
}

fn ffn_time_for_cuts(
    devs: &[&CalibratedDevice],
    model: &ModelGeometry,
    cuts: &[u64],
    rows: u64,
) -> f64 {
    cuts_to_ranges(cuts, model.ffn_intermediate).iter().zip(devs)
        .map(|(range, dev)| ffn_rank_time(dev, model, range.len(), rows))
        .fold(0.0, f64::max)
}

/// Exact minimizers of the static FFN roofline for the supplied ranks.
/// The final rank owns the unaligned suffix. With a decode and a prefill
/// time bound each rank admits a prefix of aligned block counts. A cut
/// exists iff those capacities sum to at least the required block count.
/// Sweep decode bounds up, shrinking the feasible prefill bound down.
/// Each rank prefix grows and shrinks at most N times. Keep all optimal
/// boxes, including their ties, for projection. This objective excludes
/// KV placement, memory limits, and non-FFN work. A failed projection of
/// these offers cannot prove all other partitions globally infeasible.
fn static_ffn_minimizers(
    devs: &[&CalibratedDevice],
    model: &ModelGeometry,
    workload: WorkloadPrior,
) -> Vec<Vec<u64>> {
    let p = devs.len();
    let align = model.k_align.max(1);
    let n = model.ffn_intermediate / align;
    if p == 1 || n == 0 {
        return vec![vec![0; p - 1]];
    }
    let tail = model.ffn_intermediate % align;
    let (d, f) = workload.normalized_weights().expect("validated phase weights");
    let time = |r: usize, blocks: u64, rows| {
        let cols = blocks * align + if r + 1 == p { tail } else { 0 };
        ffn_rank_time(devs[r], model, cols, rows)
    };
    let pre = |r, b| if f == 0. { 0. } else { time(r, b, workload.prefill_rows.max(1)) };
    let dec = |r, b| if d == 0. { 0. } else { time(r, b, 1) };
    let mut decode = dec(p - 1, 0);
    let mut limit = f64::INFINITY;
    let mut entered = vec![0; p];
    let mut caps = vec![0; p];
    let mut best = f64::INFINITY;
    let mut boxes = Vec::new();
    loop {
        let mut next = f64::INFINITY;
        for r in 0..p {
            while entered[r] < n {
                let b = entered[r] + 1;
                let t = dec(r, b);
                if t > decode {
                    next = next.min(t);
                    break;
                }
                entered[r] = b;
                if pre(r, b) <= limit {
                    caps[r] = b;
                }
            }
        }
        let mut total = caps.iter().sum::<u64>();
        if total >= n {
            loop {
                limit = (0..p).map(|r| pre(r, caps[r])).fold(0., f64::max);
                if limit == pre(p - 1, 0) {
                    break;
                }
                let mut remove = 0;
                for r in 0..p {
                    if pre(r, caps[r]) == limit {
                        if caps[r] == 0 {
                            remove = total;
                            break;
                        }
                        remove += 1;
                    }
                }
                if total - remove < n {
                    break;
                }
                for r in 0..p {
                    if pre(r, caps[r]) == limit {
                        caps[r] -= 1;
                    }
                }
                total -= remove;
            }
            let score = d * decode + f * limit;
            if score < best {
                boxes.clear();
                best = score;
            }
            if score == best {
                boxes.push(caps.clone());
            }
            if f == 0. { break; }
        }
        if !next.is_finite() { break; }
        decode = next;
    }

    fn enumerate(caps: &[u64], remaining: u64, align: u64, cuts: &mut Vec<u64>, out: &mut Vec<Vec<u64>>) {
        if caps.len() == 1 {
            debug_assert!(remaining <= caps[0]);
            out.push(cuts.clone());
            return;
        }
        let lower = remaining.saturating_sub(caps[1..].iter().sum());
        let start = cuts.last().copied().unwrap_or(0);
        for blocks in lower..=remaining.min(caps[0]) {
            cuts.push(start + blocks * align);
            enumerate(&caps[1..], remaining - blocks, align, cuts, out);
            cuts.pop();
        }
    }
    let mut out = Vec::new();
    for caps in boxes {
        enumerate(&caps, n, align, &mut Vec::with_capacity(p - 1), &mut out);
    }
    out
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
    devs: &[&CalibratedDevice],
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

    let col_bytes_all_layers =
        model.ffn_weight_layers() as f64 * model.ffn_column_bytes_per_layer();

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
        let left_floor = if b == 0 { 0 } else { right_bounds[b - 1] };
        let right_cap = if b + 1 < p - 1 {
            static_cuts[b + 1]
        } else {
            total
        };

        // Right extension on rank b (from s_b up to min(max_b, right_cap)).
        let target_right = max_b.min(right_cap);
        if target_right > s_b && col_bytes_all_layers > 0.0 {
            let want_cols = target_right - s_b;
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

        // Left extension on rank b+1 (from s_b down to max(min_b, left_floor)).
        let target_left = min_b.max(left_floor);
        if s_b > target_left && col_bytes_all_layers > 0.0 {
            let want_cols = s_b - target_left;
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

    // Defensive monotone clamp across adjacent boundaries before building
    // residency and dispatch ranges so `exclusive ⊆ resident` and
    // `dispatch ⊆ resident` hold for all `P >= 3` meshes.
    for b in 0..(p - 1) {
        if b > 0 {
            left_bounds[b] = left_bounds[b].max(right_bounds[b - 1]);
        }
        right_bounds[b] = right_bounds[b].max(left_bounds[b]);
        if b + 1 < p - 1 {
            right_bounds[b] = right_bounds[b].min(left_bounds[b + 1]);
        }
        left_bounds[b] = left_bounds[b].min(right_bounds[b]);
    }

    // Build per-rank exclusive and resident ranges.
    let mut residency = Vec::with_capacity(p);
    for r in 0..p {
        let res_start = if r == 0 { 0 } else { left_bounds[r - 1] };
        let res_end = if r == p - 1 { total } else { right_bounds[r] };
        let exc_start = if r == 0 { 0 } else { right_bounds[r - 1] };
        let exc_end = if r == p - 1 { total } else { left_bounds[r] };
        debug_assert!(exc_start <= exc_end);
        let exclusive = IndexRange::new(exc_start, exc_end);
        let resident = IndexRange::new(res_start, res_end);
        debug_assert!(resident.contains_range(exclusive));
        residency.push(DeviceFfnResidency {
            device_index: active_devices[r],
            exclusive,
            resident,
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
                    .max(prev)
                    .min(right_bounds[b]);
                cuts.push(clamped);
                prev = clamped;
            }
            let ranges = cuts_to_ranges(&cuts, total);
            debug_assert!(ranges
                .iter()
                .zip(residency.iter())
                .all(|(&range, res)| res.resident.contains_range(range)));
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
    let overlap_fraction = if total == 0 {
        0.0
    } else {
        overlap_columns as f64 / total as f64
    };

    // Score the FFN overlap band for SpareVramOrder (ΔT / ΔVRAM).
    let mut spare_entries = Vec::new();
    let (norm_dec, norm_pre) = workload.normalized_weights().expect("validated phase weights");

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

fn kv_ranges_strictly_disjoint(kv_ranges: &[IndexRange], total_kv: u64) -> bool {
    let mut cursor = 0u64;
    for &r in kv_ranges {
        if r.start != cursor || r.end <= r.start {
            return false;
        }
        cursor = r.end;
    }
    cursor == total_kv
}

fn attention_kv_bytes_for_rank(
    layers: &[AttentionLayerGeometry],
    q_range: IndexRange,
    target_kv_budget_bytes: u64,
    primary_kv_range: IndexRange,
    primary_kv_heads: u64,
) -> u64 {
    let mut max_frac = primary_kv_range.len() as f64 / primary_kv_heads.max(1) as f64;
    for layer in layers.iter().skip(1) {
        if let Ok(kvr) = expected_attention_kv_range(layer.q_heads, layer.kv_heads, q_range) {
            let frac = kvr.len() as f64 / layer.kv_heads.max(1) as f64;
            if frac > max_frac {
                max_frac = frac;
            }
        }
    }
    if max_frac >= 1.0 {
        target_kv_budget_bytes
    } else {
        (max_frac * target_kv_budget_bytes as f64).round() as u64
    }
}

/// Optimal dynamic-programming partition of `[0, primary.q_heads)` across `p`
/// ranks on `q_unit`-aligned grid points, requiring every rank's `q_range` to
/// satisfy `validate_attention_q_range_for_layer` across ALL distinct `layers`.
///
/// Minimizes `(vram_overflows, max_relative_bw_load, total_kv_heads, sum_sq_dev)`.
#[allow(clippy::too_many_arguments)]
fn partition_attention_heads_dp(
    layers: &[AttentionLayerGeometry],
    q_unit: u64,
    devs: &[&CalibratedDevice],
    k_align: u64,
    q_head_weight_bytes: f64,
    kv_head_weight_bytes: f64,
    target_kv_budget_bytes: u64,
    non_attn_weight_bytes: &[u64],
) -> Option<(Vec<IndexRange>, Vec<IndexRange>)> {
    let primary = layers.first()?;
    let p = devs.len();
    if p < 2 || q_unit == 0 || !primary.q_heads.is_multiple_of(q_unit) {
        return None;
    }
    let n_units = (primary.q_heads / q_unit) as usize;
    if n_units < p {
        return None;
    }
    let sum_bw: f64 = devs
        .iter()
        .map(|d| d.bandwidth_bytes_per_sec())
        .sum();
    let ideal_q: Vec<f64> = devs
        .iter()
        .map(|d| {
            let frac = d.bandwidth_bytes_per_sec() / sum_bw;
            primary.q_heads as f64 * frac
        })
        .collect();

    // Precompute valid grid segments `(start_unit, end_unit) -> primary_kv_range`.
    let mut seg_kv: Vec<Vec<Option<IndexRange>>> = vec![vec![None; n_units + 1]; n_units];
    for (start, row) in seg_kv.iter_mut().enumerate() {
        for (end, cell) in row.iter_mut().enumerate().skip(start + 1) {
            let qr = IndexRange::new((start as u64) * q_unit, (end as u64) * q_unit);
            let Ok(primary_kv) = validate_attention_q_range_for_layer(primary, qr, k_align) else {
                continue;
            };
            let all_ok = layers
                .iter()
                .skip(1)
                .all(|layer| validate_attention_q_range_for_layer(layer, qr, k_align).is_ok());
            if all_ok {
                *cell = Some(primary_kv);
            }
        }
    }

    #[derive(Clone, Copy)]
    struct DpCost {
        overflows: usize,
        max_rel_load: f64,
        total_kv: u64,
        sq_dev: f64,
    }
    impl DpCost {
        fn better_than(self, other: Self) -> bool {
            if self.overflows != other.overflows {
                return self.overflows < other.overflows;
            }
            if self.max_rel_load != other.max_rel_load {
                return self.max_rel_load < other.max_rel_load;
            }
            if self.total_kv != other.total_kv {
                return self.total_kv < other.total_kv;
            }
            self.sq_dev < other.sq_dev
        }
    }

    let mut dp: Vec<Vec<Option<DpCost>>> = vec![vec![None; n_units + 1]; p + 1];
    let mut parent: Vec<Vec<usize>> = vec![vec![0; n_units + 1]; p + 1];
    dp[0][0] = Some(DpCost {
        overflows: 0,
        max_rel_load: 0.0,
        total_kv: 0,
        sq_dev: 0.0,
    });

    for r in 0..p {
        let min_end = r + 1;
        let max_end = n_units - (p - 1 - r);
        for end in min_end..=max_end {
            let min_start = r;
            for start in min_start..end {
                let Some(prev) = dp[r][start] else {
                    continue;
                };
                let Some(primary_kv) = seg_kv[start][end] else {
                    continue;
                };
                let qr = IndexRange::new((start as u64) * q_unit, (end as u64) * q_unit);
                let q_len = qr.len() as f64;
                let rel_load = q_len / ideal_q[r];
                let dev = (q_len - ideal_q[r]) / ideal_q[r];
                let attn_w = (q_len * q_head_weight_bytes
                    + primary_kv.len() as f64 * kv_head_weight_bytes)
                    .ceil() as u64;
                let kv_b = attention_kv_bytes_for_rank(
                    layers,
                    qr,
                    target_kv_budget_bytes,
                    primary_kv,
                    primary.kv_heads,
                );
                let used = non_attn_weight_bytes[r]
                    .saturating_add(attn_w)
                    .saturating_add(kv_b);
                let overflow = usize::from(used > devs[r].vram_available_bytes);
                let cand = DpCost {
                    overflows: prev.overflows + overflow,
                    max_rel_load: prev.max_rel_load.max(rel_load),
                    total_kv: prev.total_kv + primary_kv.len(),
                    sq_dev: prev.sq_dev + dev * dev,
                };
                if dp[r + 1][end].is_none_or(|cur| cand.better_than(cur)) {
                    dp[r + 1][end] = Some(cand);
                    parent[r + 1][end] = start;
                }
            }
        }
    }

    dp[p][n_units]?;
    let mut q_ranges = vec![IndexRange::new(0, 0); p];
    let mut kv_ranges = vec![IndexRange::new(0, 0); p];
    let mut end = n_units;
    for r in (0..p).rev() {
        let start = parent[r + 1][end];
        let qr = IndexRange::new((start as u64) * q_unit, (end as u64) * q_unit);
        q_ranges[r] = qr;
        kv_ranges[r] = seg_kv[start][end]?;
        end = start;
    }
    Some((q_ranges, kv_ranges))
}

fn solve_attention(
    devs: &[&CalibratedDevice],
    model: &ModelGeometry,
    target_kv_budget_bytes: u64,
    non_attn_weight_bytes: &[u64],
) -> Option<(AttentionPlacement, Vec<u64>)> {
    let p = devs.len();
    let layers = model.effective_attention_layers();
    let primary = *model.attention_layers.primary();
    for layer in layers {
        if layer.q_heads == 0
            || layer.kv_heads == 0
            || layer.head_dim == 0
            || !layer.q_heads.is_multiple_of(layer.kv_heads)
        {
            return None;
        }
    }
    let hd = model.effective_head_dim() as f64;
    let h = model.hidden as f64;
    let attn_weight_layers = model.attention_weight_layers() as f64;
    let q_head_weight_bytes = attn_weight_layers * 2.0 * h * hd * model.weight_bytes_per_elem.get();
    let kv_head_weight_bytes = attn_weight_layers * 2.0 * h * hd * model.weight_bytes_per_elem.get();

    if p == 1 {
        let attn_bytes = model.total_attention_bytes();
        return Some((
            AttentionPlacement {
                kv_replicated: false,
                kv_head_ranges: vec![IndexRange::new(0, model.kv_heads)],
                q_head_ranges: vec![IndexRange::new(0, model.q_heads)],
                kv_bytes_per_device: vec![target_kv_budget_bytes],
                shifted_for_vram: false,
            },
            vec![attn_bytes],
        ));
    }

    let replicated_attention = || -> (AttentionPlacement, Vec<u64>) {
        let attn_bytes = model.total_attention_bytes();
        (
            AttentionPlacement {
                kv_replicated: true,
                kv_head_ranges: vec![IndexRange::new(0, model.kv_heads); p],
                q_head_ranges: vec![IndexRange::new(0, model.q_heads); p],
                kv_bytes_per_device: vec![target_kv_budget_bytes; p],
                shifted_for_vram: false,
            },
            vec![attn_bytes; p],
        )
    };

    // Heterogeneous `q_heads` across layers cannot share one uniform Q-head
    // partition; fall back cleanly to replicated attention.
    if layers.iter().any(|l| l.q_heads != primary.q_heads) {
        return Some(replicated_attention());
    }

    let k_align = model.k_align.max(1);
    let mut q_unit = 1u64;
    for layer in layers {
        let Some(u) = attention_q_head_align(layer, k_align) else {
            return Some(replicated_attention());
        };
        q_unit = lcm_u64(q_unit, u);
        if q_unit == 0 || !primary.q_heads.is_multiple_of(q_unit) {
            return Some(replicated_attention());
        }
    }

    // Tier 1: Whole-KV-head disjoint partition on the primary layer (zero KV
    // duplication), weighted by bandwidth and shifted in aligned `kv_step`
    // increments away from VRAM-bound devices.
    let gqa_ratio = primary.q_heads / primary.kv_heads;
    let kv_q_step = q_unit / gcd_u64(q_unit, gqa_ratio);
    let kv_n_step = ATTENTION_BASE_N_ALIGN / gcd_u64(ATTENTION_BASE_N_ALIGN, primary.head_dim);
    let kv_step = lcm_u64(kv_q_step, kv_n_step).max(1);
    if primary.kv_heads.is_multiple_of(kv_step) && (primary.kv_heads / kv_step) as usize >= p {
        let total_kv_blocks = primary.kv_heads / kv_step;
        let mut kv_blocks = allocate_whole_counts(total_kv_blocks, devs);
        let kv_bytes_per_head = target_kv_budget_bytes as f64 / primary.kv_heads as f64;
        let weight_bytes_per_kv_group =
            gqa_ratio as f64 * q_head_weight_bytes + kv_head_weight_bytes;

        let headroom = |r: usize, blocks: u64| -> i128 {
            let heads = blocks * kv_step;
            let attn_w = (heads as f64 * weight_bytes_per_kv_group).ceil() as u64;
            let kv_b = (heads as f64 * kv_bytes_per_head).ceil() as u64;
            let used = non_attn_weight_bytes[r]
                .saturating_add(attn_w)
                .saturating_add(kv_b);
            devs[r].vram_available_bytes as i128 - used as i128
        };

        let mut shifted_for_vram = false;
        for _ in 0..total_kv_blocks {
            let over = (0..p)
                .filter(|&r| kv_blocks[r] > 1 && headroom(r, kv_blocks[r]) < 0)
                .min_by_key(|&r| headroom(r, kv_blocks[r]));
            let Some(src) = over else {
                break;
            };
            let dst = (0..p)
                .filter(|&r| r != src)
                .max_by_key(|&r| headroom(r, kv_blocks[r] + 1));
            let Some(dst) = dst else {
                break;
            };
            if headroom(dst, kv_blocks[dst] + 1) <= headroom(src, kv_blocks[src]) {
                break;
            }
            kv_blocks[src] -= 1;
            kv_blocks[dst] += 1;
            shifted_for_vram = true;
        }

        let kv_counts: Vec<u64> = kv_blocks.iter().map(|&b| b * kv_step).collect();
        let kv_head_ranges = counts_to_ranges(&kv_counts);
        let q_counts: Vec<u64> = kv_counts.iter().map(|&k| k * gqa_ratio).collect();
        let q_head_ranges = counts_to_ranges(&q_counts);
        if validate_attention_head_partition(
            layers,
            &q_head_ranges,
            &kv_head_ranges,
            false,
            p,
            k_align,
        )
        .is_ok()
        {
            let kv_bytes_per_device: Vec<u64> = (0..p)
                .map(|r| {
                    attention_kv_bytes_for_rank(
                        layers,
                        q_head_ranges[r],
                        target_kv_budget_bytes,
                        kv_head_ranges[r],
                        primary.kv_heads,
                    )
                })
                .collect();
            let attn_bytes: Vec<u64> = kv_counts
                .iter()
                .map(|&k| (k as f64 * weight_bytes_per_kv_group).ceil() as u64)
                .collect();
            return Some((
                AttentionPlacement {
                    kv_replicated: false,
                    kv_head_ranges,
                    q_head_ranges,
                    kv_bytes_per_device,
                    shifted_for_vram,
                },
                attn_bytes,
            ));
        }
    }

    // Tier 2: Optimal exact-GQA partition with minimal KV sharing across all
    // layers (handles `kv_heads < P`, odd `P`, heterogeneous per-layer KV
    // counts, and `GroupedLowRank` output constraints).
    if let Some((q_head_ranges, kv_head_ranges)) = partition_attention_heads_dp(
        layers,
        q_unit,
        devs,
        k_align,
        q_head_weight_bytes,
        kv_head_weight_bytes,
        target_kv_budget_bytes,
        non_attn_weight_bytes,
    ) {
        let kv_replicated = !kv_ranges_strictly_disjoint(&kv_head_ranges, primary.kv_heads);
        debug_assert!(
            validate_attention_head_partition(
                layers,
                &q_head_ranges,
                &kv_head_ranges,
                kv_replicated,
                p,
                k_align,
            )
            .is_ok()
        );
        let kv_bytes_per_device: Vec<u64> = (0..p)
            .map(|r| {
                attention_kv_bytes_for_rank(
                    layers,
                    q_head_ranges[r],
                    target_kv_budget_bytes,
                    kv_head_ranges[r],
                    primary.kv_heads,
                )
            })
            .collect();
        let attn_bytes: Vec<u64> = (0..p)
            .map(|r| {
                (q_head_ranges[r].len() as f64 * q_head_weight_bytes
                    + kv_head_ranges[r].len() as f64 * kv_head_weight_bytes)
                    .ceil() as u64
            })
            .collect();
        return Some((
            AttentionPlacement {
                kv_replicated,
                kv_head_ranges,
                q_head_ranges,
                kv_bytes_per_device,
                shifted_for_vram: false,
            },
            attn_bytes,
        ));
    }

    // Tier 3: No valid aligned Q-head split across P ranks exists (e.g.
    // `q_heads < P`, `groups < P`, or parity/alignment impossibility) ->
    // replicate full attention on every rank with zero attention AllReduce.
    Some(replicated_attention())
}

fn allocate_whole_counts(total: u64, devs: &[&CalibratedDevice]) -> Vec<u64> {
    let weights: Vec<f64> = devs.iter().map(|d| d.bandwidth_bytes_per_sec()).collect();
    apportion_weighted(total, &weights)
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

fn solve_vocab(devs: &[&CalibratedDevice], model: &ModelGeometry) -> VocabPlacement {
    let p = devs.len();
    let alignment = lcm_u64(VOCAB_BITMASK_ALIGN, model.k_align.max(1));
    if p <= 1 {
        return VocabPlacement {
            alignment,
            ranges: vec![IndexRange::new(0, model.vocab)],
        };
    }
    let sum_bw: f64 = devs.iter().map(|d| d.bandwidth_bytes_per_sec()).sum();
    let mut cuts = Vec::with_capacity(p - 1);
    let mut cum = 0.0;
    let mut prev = 0u64;
    for d in devs.iter().take(p - 1) {
        cum += d.bandwidth_bytes_per_sec() / sum_bw;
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

    // Each placement or group owns its curve and its transport list.
    const FAST_PREFILL_LINK: LinkCurve = LinkCurve::two_regime(
        InterconnectKind::NvLink,
        LINK_REGIME_CROSSOVER_BYTES,
        LinkRegime::new(22e-6, 12e9),
        LinkRegime::new(25e-6, 200e9),
        20e-6,
    );
    const SINGLE_REGIME_HOST_LINK: LinkCurve =
        LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
    const PCIE_P2P: LinkCurve =
        LinkCurve::single_regime(InterconnectKind::PcieP2p, 12e-6, 14e9, 20e-6);

    #[test]
    fn inclusive_exchange_and_separate_step_submission_are_each_charged_once() {
        let d0 = CalibratedDevice::new(1792e9, 419e12, 32 * GIB, 10e-6);
        let d1 = CalibratedDevice::new(1792e9, 419e12, 32 * GIB, 10e-6);
        let model = ModelGeometry::dense(4096, 8192, 4, 16, 2, 128, 1., 16);
        let workload = WorkloadPrior::request(64, 1);
        let score = |link| break_even(&[0, 1], &[&d0, &d1], link, &model, 0, workload);
        let measured = LinkCurve::fit(InterconnectKind::HostStaged, &[
            (8192, 11e-6), (16384, 12e-6), (262144, 42e-6), (524288, 74e-6),
        ]).unwrap();
        let extra = 17e-6;
        let separate = LinkCurve::two_regime(
            measured.interconnect, measured.crossover_bytes,
            measured.decode_regime, measured.prefill_regime, extra,
        );
        let inclusive = score(&measured);
        let charged = score(&separate);
        assert!(model.total_allreduces() > 1);
        assert!(measured.latency_seconds() > 0.0);
        assert_eq!(inclusive.exposed_submit_seconds, 0.0);
        assert_eq!(charged.exposed_submit_seconds, extra);
        assert_eq!(inclusive.decode_comm_seconds, charged.decode_comm_seconds);
        assert_eq!(inclusive.prefill_comm_seconds, charged.prefill_comm_seconds);
        assert_eq!(inclusive.multi_gpu_decode_seconds + extra, charged.multi_gpu_decode_seconds);
        assert_eq!(inclusive.multi_gpu_prefill_seconds + extra, charged.multi_gpu_prefill_seconds);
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

    #[test]
    fn static_ffn_minimizers_match_all_aligned_partitions() {
        let a = CalibratedDevice::new(4., 16., GIB, 0.);
        let b = CalibratedDevice::new(2., 64., GIB, 0.);
        let c = CalibratedDevice::new(8., 8., GIB, 0.);
        for ranks in [[&a, &b, &c], [&c, &b, &a], [&a, &a, &a]] {
            for width in 0..=23 {
                let model = ModelGeometry::dense(16, width, 1, 1, 2, 128, 1., 3);
                for workload in [
                    WorkloadPrior::request(0, 1),
                    WorkloadPrior::request(7, 0),
                    WorkloadPrior::request(7, 2),
                    WorkloadPrior::request(13, 1),
                ] {
                    let (d, f) = workload.normalized_weights().unwrap();
                    let score = |cuts: &[u64]| {
                        d * ffn_time_for_cuts(&ranks, &model, cuts, 1)
                            + f * ffn_time_for_cuts(&ranks, &model, cuts, workload.prefill_rows.max(1))
                    };
                    let mut expected = Vec::new();
                    let mut best = f64::INFINITY;
                    for x in (0..=width).step_by(3) {
                        for y in (x..=width).step_by(3) {
                            let value = score(&[x, y]);
                            if value < best {
                                expected.clear();
                                best = value;
                            }
                            if value == best {
                                expected.push(vec![x, y]);
                            }
                        }
                    }
                    let mut actual = static_ffn_minimizers(&ranks, &model, workload);
                    actual.sort();
                    assert_eq!(actual, expected, "{width} {ranks:?} {workload:?}");
                }
            }
        }
    }

    #[test]
    fn projected_placement_visits_both_equal_ffn_cuts() {
        let input = PlacementInput::two_device(
            [rtx_5090(24), rtx_5090(24)], host_staged_link(),
            ModelGeometry::dense(4096, 1280, 8, 32, 32, 128256, 0.5625, 256),
            GIB, WorkloadPrior::request(137, 3),
        );
        let mut seen = Vec::new();
        let choice = select_placement(&input, |plan| {
            if plan.is_single_device() { return Ok(None); }
            let cut = plan.sublayers.ffn.residency[0].resident.end;
            seen.push(cut);
            Ok((cut == 768).then_some((cut, None)))
        }).unwrap();
        seen.sort();
        assert_eq!(seen, [512, 768]);
        assert_eq!(choice.projection, 768);
    }

    #[test]
    fn placement_evidence_does_not_deserialize_or_pick_missing_rates() {
        let invalid_json = serde_json::json!({
            "Calibrated": {
                "rates": {
                    "bandwidth_bytes_per_sec": 0.0,
                    "compute_flops_per_sec": 1e12,
                    "launch_overhead_seconds": 0.0
                },
                "vram_available_bytes": 24 * GIB
            }
        });
        assert!(serde_json::from_value::<DeviceCapability>(invalid_json).is_err());
        let unknown = DeviceCapability::discovery(24 * GIB);
        assert!(!unknown.is_calibrated());
        let mut input = PlacementInput::single_device(
            rtx_3090(24),
            ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256),
            GIB,
            WorkloadPrior::request(512, 4).uniform_scenario(),
        );
        input.devices.push(unknown);
        assert!(matches!(solve_placement(&input),
            Err(PlacementError::Unresolved { obligations })
                if obligations == [PlacementObligation::DeviceRates { device: 1 }]));
        input.devices[0] = DeviceCapability::discovery(24 * GIB);
        assert!(matches!(solve_placement(&input),
            Err(PlacementError::Unresolved { obligations }) if obligations.len() == 2));
    }

    #[test]
    fn placement_evidence_requires_a_workload_only_for_crossed_costs() {
        let mut input = PlacementInput::single_device(
            DeviceCapability::measured(2e12, 10e12, 24 * GIB, 0.),
            ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256),
            GIB,
            WorkloadPrior::unspecified(512),
        );
        input.devices.push(DeviceCapability::measured(1e12, 100e12, 24 * GIB, 0.));
        assert!(matches!(solve_placement(&input),
            Err(PlacementError::Unresolved { obligations })
                if matches!(obligations.as_slice(), [PlacementObligation::WorkloadMix { .. }])));
        input.workload = WorkloadPrior::request(512, 1);
        assert_eq!(solve_placement(&input).unwrap().active_devices, [1]);
        input.workload = WorkloadPrior::request(512, 1000);
        assert_eq!(solve_placement(&input).unwrap().active_devices, [0]);
        input.workload = WorkloadPrior::unspecified(512);
        input.devices[0] = DeviceCapability::measured(2e12, 200e12, 24 * GIB, 0.);
        assert_eq!(solve_placement(&input).unwrap().active_devices, [0]);
    }

    #[test]
    fn projected_placement_compares_every_group_before_selecting() {
        // Neither device can hold the whole model. The same two devices
        // have independently measured ordered groups.
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        let mut input = PlacementInput::two_device(
            [rtx_5090(6), rtx_5090(6)], host_staged_link(), model, 4 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        );
        input.group_links.insert(vec![1, 0], host_staged_link());
        assert!(matches!(solve_placement(&input), Err(PlacementError::Unresolved { .. })));
        let mut seen = Vec::new();
        let choice = select_placement(&input, |plan| {
            let rank = plan.rank0_device();
            seen.push(rank);
            // Less than 1e-12 normalized apart. The faster reversed group
            // beats the lexicographically first group on the actual charge.
            let cost = if rank == 0 { 1e-6 + 1e-16 } else { 1e-6 };
            Ok(Some((rank, Some(ExchangeTimes {
                decode_seconds: cost,
                prefill_seconds: cost,
            }))))
        }).unwrap();
        assert_eq!(seen, [0, 1]);
        assert_eq!(choice.plan.active_devices, [1, 0]);
        assert_eq!(choice.projection, 1);
        assert_eq!(choice.obligations.len(), 0);
        let partial = select_placement(&input, |plan| {
            Ok((plan.rank0_device() == 1).then_some(((), None)))
        });
        assert!(matches!(partial, Err(PlacementError::Unresolved { obligations })
            if obligations == [PlacementObligation::FfnProjection { devices: vec![0, 1] }]));
        assert!(select_placement::<()>(&input, |_| Ok(None)).is_err());
        let unresolved = select_placement(&input, |plan| {
            if plan.rank0_device() == 1 {
                return Err(PlacementObligation::Projection {
                    devices: plan.active_devices.clone(), reason: "pending exchange quote".into(),
                });
            }
            Ok(Some(((), None)))
        });
        assert!(matches!(unresolved, Err(PlacementError::Unresolved { .. })));
        input.group_links.get_mut(&vec![1, 0]).unwrap().max_world_size = 1;
        assert!(select_placement(&input, |plan| {
            Ok((plan.rank0_device() == 1).then_some(((), None)))
        }).is_err());
    }

    #[test]
    fn projected_placement_prices_one_imported_cut_and_one_cohort() {
        // Compare two sharded layouts. Exclude singletons by capacity.
        let input = PlacementInput::two_device(
            [rtx_3090(12), rtx_5090(17)],
            host_staged_link(),
            ModelGeometry::dense(5120, 24576, 8, 40, 56, 151936, 0.5625, 256),
            4 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        );
        assert!(solve_placement(&input).unwrap().sublayers.ffn.overlap_columns > 0);
        let choice = select_placement(&input, |plan| {
            Ok((plan.active_devices.len() == 2).then_some(((), None)))
        }).unwrap();
        let plan = choice.plan;
        assert_eq!(plan.decode_active_devices, plan.active_devices);
        assert_eq!(plan.prefill_active_devices, plan.active_devices);
        let ffn = plan.sublayers.ffn;
        assert_eq!(ffn.overlap_columns, 0);
        for dispatch in &ffn.dispatch_by_row_class {
            assert!(dispatch.ranges.iter().zip(&ffn.residency)
                .all(|(range, rank)| *range == rank.resident));
        }
    }

    #[test]
    fn placement_evidence_requires_declared_routing_for_a_contested_moe() {
        let mut model = ModelGeometry::dense(2048, 0, 2, 16, 41, 248_320, 0.904, 256);
        model.moe = MoeArch::Routed(MoeGeometry::resident(
            8,
            2,
            2048,
            512,
            model.weight_bytes_per_elem,
        ));
        let mut input = PlacementInput::single_device(
            rtx_3090(24), model, GIB, WorkloadPrior::request(512, 4),
        );
        let sole = select_placement(&input, |_| Ok(Some(((), None)))).unwrap();
        assert!(!sole.plan.break_even.is_compared());
        assert!(matches!(sole.obligations.as_slice(), [PlacementObligation::RoutedWorkload { .. }]));
        input.devices.push(rtx_5090(32));
        assert!(matches!(solve_placement(&input), Err(PlacementError::Unresolved { .. })));
        input.workload = input.workload.uniform_scenario();
        assert_eq!(solve_placement(&input).unwrap().active_devices, [1]);
    }

    #[test]
    fn projected_placement_missing_transfer_does_not_invent_a_price() {
        let mut model = ModelGeometry::dense(2048, 0, 2, 16, 41, 248_320, 0.904, 256);
        let mut moe = MoeGeometry::resident(256, 8, 2048, 512, model.weight_bytes_per_elem);
        moe.residency = MoeResidencyMode::StreamedOnly;
        model.moe = MoeArch::Routed(moe);
        let input = PlacementInput::single_device(rtx_3090(21), model, GIB, WorkloadPrior::request(2048, 1).uniform_scenario());
        let choice = select_placement(&input, |_| Ok(Some(((), None)))).unwrap();
        assert_eq!(choice.obligations.len(), 1);
        assert!(!choice.plan.break_even.is_compared());
        let mut input = input;
        input.workload.routing = RoutingAssumption::Unspecified;
        let choice = select_placement(&input, |_| Ok(Some(((), None)))).unwrap();
        assert!(matches!(choice.obligations.as_slice(), [
            PlacementObligation::RoutedWorkload { .. },
            PlacementObligation::StreamedTransfer { .. },
        ]));
    }

    #[test]
    fn unpriced_singleton_preserves_layout_without_inventing_break_even() {
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        let mut input = PlacementInput::single_device(
            rtx_5090(32),
            model,
            4 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        );
        let mut measured = solve_placement(&input).unwrap();
        assert!(measured.break_even.is_compared());
        measured.break_even = SingleGpuComparison::PendingObligations;
        input.devices[0] = DeviceCapability::discovery(32 * GIB);
        assert_eq!(solve_placement(&input).unwrap(), measured);

        input.devices[0] = DeviceCapability::discovery(1);
        assert!(matches!(
            solve_placement(&input),
            Err(PlacementError::Infeasible { candidates_evaluated: 1, .. })
        ));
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
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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
        assert_eq!(plan.break_even.compared().unwrap().decode_comm_seconds, 0.0);
        assert_eq!(plan.break_even.compared().unwrap().prefill_comm_seconds, 0.0);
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
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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
            [rtx_3090(12), rtx_5090(17)],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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
        let tight_5090 = DeviceCapability::measured(
            1792e9,
            419e12,
            plan.device_weight_bytes[0] + plan.device_kv_bytes[0],
            10e-6,
        );
        let tight_3090 = DeviceCapability::measured(
            936e9,
            142e12,
            plan.device_weight_bytes[1] + plan.device_kv_bytes[1],
            10e-6,
        );
        let tight_plan = solve_placement(&PlacementInput::two_device(
            [tight_3090, tight_5090],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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
            [rtx_3090(24), rtx_5090(18)],
            host_staged_link(),
            model.clone(),
            16 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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

    /// Small 8B Q4 model on 2x RTX 5090:
    /// - Over HostStaged (`24.69 GB/s` prefill): BOTH decode AND real TP prefill
    ///   (with AllReduces) are slower than 1x 5090 (419 TFLOP/s), so `P = 1` wins!
    /// - Over a high-bandwidth prefill link (`200 GB/s`) with high decode latency
    ///   (`22 us`): real TP prefill beats 1 GPU while decode still prefers 1 GPU ->
    ///   `FullModelOverlap` funds rank-0 decode (0 ARs) + 2-GPU sharded prefill.
    /// - Also verifies two-regime `LinkCurve::seconds` on each side of `128 KiB`.
    #[test]
    fn small_8b_break_even_chooses_single_gpu_decode_and_multi_gpu_prefill() {
        // 8B-class Q4_K (~4.5 GB weights), 32 layers = 64 AllReduces.
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);
        // Decode regime (<= 128 KiB): 22 us/AR -> 64 * 22 us = 1.41 ms > 1.25 ms BW gain on 2x 5090.
        // Prefill regime (> 128 KiB): 25 us + payload / 24.69 GB/s.
        let host_link = LinkCurve::two_regime(
            InterconnectKind::HostStaged,
            LINK_REGIME_CROSSOVER_BYTES,
            LinkRegime::new(22e-6, 12e9),
            LinkRegime::new(25e-6, 24.69e9),
            20e-6,
        );

        // Verify two-regime crossover pricing: M=1 (8 KiB <= 128 KiB) uses decode_regime;
        // M=2048 (16 MiB > 128 KiB) uses prefill_regime.
        let ar_m1 = host_link.allreduce_rows_seconds(1, model.hidden, model.activation_bytes_per_elem);
        let ar_m2048 =
            host_link.allreduce_rows_seconds(2048, model.hidden, model.activation_bytes_per_elem);
        assert!((ar_m1 - (22e-6 + 8192.0 / 12e9)).abs() < 1e-12);
        assert!((ar_m2048 - (25e-6 + (2048.0 * 8192.0) / 24.69e9)).abs() < 1e-12);

        // Over HostStaged 24.69 GB/s, neither decode nor real TP prefill beats 1x 5090 -> P=1.
        let host_plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            host_link,
            model.clone(),
            2 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("8B on 2x 5090 HostStaged should be feasible");
        assert!(
            host_plan.is_single_device(),
            "8B on 2x 5090 HostStaged must stay P=1 without phantom 0-AR DP prefill, got {:?}",
            host_plan.active_devices
        );

        // With high prefill link bandwidth (200 GB/s), real TP prefill strictly beats 1 GPU
        // while high decode latency (22 us) still prefers 1-GPU decode -> FullModelOverlap funds
        // rank-0 decode + 2-GPU sharded prefill.
        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            FAST_PREFILL_LINK,
            model.clone(),
            2 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("8B on 2x 5090 fast-prefill should be feasible");

        assert!(plan.break_even.compared().unwrap().single_gpu_fits);
        assert!(plan.break_even.compared().unwrap().full_model_overlap_fits());
        assert!(
            !plan.break_even.compared().unwrap().prefer_multi_gpu_decode,
            "8B decode comm ({:.3} ms) + submit should beat 2-GPU BW gain",
            plan.break_even.compared().unwrap().decode_comm_seconds * 1e3
        );
        assert!(plan.break_even.compared().unwrap().prefer_multi_gpu_prefill);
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
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect_err("rank-local VRAM overflow on rank 0 must reject the 2-GPU candidate");

        assert!(matches!(err, PlacementError::Unresolved { obligations }
            if matches!(obligations.as_slice(), [PlacementObligation::FfnProjection { .. }])));
    }

    /// A fitting singleton does not settle an incompletely projected group.
    #[test]
    fn placement_evidence_retains_a_failed_group_beside_a_fitting_singleton() {
        let model = ModelGeometry::dense(5120, 24576, 8, 40, 56, 151936, 0.5625, 256);
        let mut input = PlacementInput::two_device(
            [rtx_5090(8), rtx_3090(32)], host_staged_link(), model, 4 * GIB,
            WorkloadPrior::request(2048, 1),
        );
        let mut seen = Vec::new();
        let outcome = select_placement(&input, |plan| {
            seen.push(plan.active_devices.clone());
            Ok(Some(((), None)))
        });
        assert_eq!(seen, [vec![1]]);
        assert!(matches!(outcome, Err(PlacementError::Unresolved { obligations })
            if obligations == [PlacementObligation::FfnProjection { devices: vec![0, 1] }]));
        input.group_links.clear();
        let plan = solve_placement(&input).unwrap();
        assert!(plan.is_single_device());
        assert_eq!(plan.active_devices, [1]);
        assert_eq!(plan.decode_active_devices, [1]);
        assert_eq!(plan.prefill_active_devices, [1]);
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
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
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
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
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
        let prefill_heavy = WorkloadPrior::weighted(0.1, 0.9, 2048).uniform_scenario();

        // First compute exact per-rank mandatory bytes on 2x 5090 (with room on both).
        let roomy = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            FAST_PREFILL_LINK,
            model.clone(),
            2 * GIB,
            prefill_heavy,
        ))
        .expect("roomy 2x 5090 should be feasible");

        // Case A: GPU 0 has enough VRAM for the whole model + KV (so `single_gpu_fits == true`),
        // while GPU 1 has ONLY exact mandatory shard + KV bytes (zero replication slack,
        // so `full_model_overlap_funded == false`).
        let gpu0_fits_alone = DeviceCapability::measured(
            1792e9,
            419e12,
            model.total_weight_bytes() + 2 * GIB + 512 * 1024 * 1024,
            10e-6,
        );
        let gpu1_zero_slack = DeviceCapability::measured(
            1792e9,
            419e12,
            roomy.device_weight_bytes[1] + roomy.device_kv_bytes[1],
            10e-6,
        );
        let sharded_plan = solve_placement(&PlacementInput::two_device(
            [gpu0_fits_alone, gpu1_zero_slack],
            FAST_PREFILL_LINK,
            model.clone(),
            2 * GIB,
            prefill_heavy,
        ))
        .expect("sharded 2-GPU plan should be feasible");

        assert_eq!(sharded_plan.active_devices.len(), 2);
        assert!(sharded_plan.break_even.compared().unwrap().single_gpu_fits);
        assert!(!sharded_plan.break_even.compared().unwrap().prefer_multi_gpu_decode);
        assert!(!sharded_plan.full_model_overlap_funded);
        assert_eq!(
            sharded_plan.decode_active_devices,
            sharded_plan.active_devices,
            "cannot drop peer rank when weights/KV are sharded with zero replication slack"
        );
        assert_eq!(
            sharded_plan.decode_exposed_submit_overhead_seconds(),
            FAST_PREFILL_LINK.additional_submit_seconds()
        );

        // Case B: Full weights fit on both GPUs, but rank 0 only has VRAM for
        // full weights + HALF KV (not 100% KV) -> cannot drop peer rank on decode
        // and must NOT waste VRAM funding FullModelOverlap with zero realized savings!
        let gpu_weights_plus_half_kv = DeviceCapability::measured(
            1792e9,
            419e12,
            model.total_weight_bytes() + GIB + 64 * 1024 * 1024,
            10e-6,
        );
        let partial_kv_plan = solve_placement(&PlacementInput::two_device(
            [gpu_weights_plus_half_kv.clone(), gpu_weights_plus_half_kv],
            FAST_PREFILL_LINK,
            model,
            2 * GIB,
            prefill_heavy,
        ))
        .expect("replicated-weights / sharded-KV plan should be feasible");

        assert_eq!(partial_kv_plan.active_devices.len(), 2);
        assert!(!partial_kv_plan.full_model_overlap_funded);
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
        model.moe = MoeArch::Routed(MoeGeometry {
            routed_experts: 64,
            selected_experts: 2,
            expert_bytes: 10 * MIB,
            candidate_unique_slots: 1,
            unique_slot_seconds_saved: 500e-6,
            hot_overlap_experts: 1,
            hot_overlap_seconds_saved: 200e-6,
            residency: MoeResidencyMode::StreamedOnly,
            streamed_transfer: StreamedTransferRate::Unmeasured,
            feature_split_fidelity_excluded: false,
            min_streamed_bank: MinStreamedBank::FloorFromSelected,
            streamed_overhead_delta_bytes: 0,
            expert_gating: FfnGating::Gated,
            expert_intermediate: ExpertIntermediate::DerivedFromBytes,
        });

        // First compute exact mandatory bytes per rank on roomy 2x 32 GiB GPUs.
        let baseline = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            host_staged_link(),
            model.clone(),
            4 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("baseline 2x 32 GiB should be feasible");
        assert_eq!(baseline.active_devices.len(), 2);

        // Give each rank EXACTLY 6 MiB of spare VRAM above its mandatory weights + KV.
        let gpu0 = DeviceCapability::measured(
            1792e9,
            419e12,
            baseline.device_weight_bytes[0] + baseline.device_kv_bytes[0] + 6 * MIB,
            10e-6,
        );
        let gpu1 = DeviceCapability::measured(
            1792e9,
            419e12,
            baseline.device_weight_bytes[1] + baseline.device_kv_bytes[1] + 6 * MIB,
            10e-6,
        );

        let plan = solve_placement(&PlacementInput::two_device(
            [gpu0, gpu1],
            host_staged_link(),
            model,
            4 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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
        model.moe = MoeArch::Routed(MoeGeometry {
            routed_experts: 64,
            selected_experts: 2,
            expert_bytes: slot_bytes,
            candidate_unique_slots: 4, // 2 slots (1 GiB) per rank
            unique_slot_seconds_saved: 500e-6,
            hot_overlap_experts: 0,
            hot_overlap_seconds_saved: 0.0,
            residency: MoeResidencyMode::StreamedOnly,
            streamed_transfer: StreamedTransferRate::Unmeasured,
            feature_split_fidelity_excluded: false,
            min_streamed_bank: MinStreamedBank::FloorFromSelected,
            streamed_overhead_delta_bytes: 0,
            expert_gating: FfnGating::Gated,
            expert_intermediate: ExpertIntermediate::DerivedFromBytes,
        });

        let prefill_heavy = WorkloadPrior::weighted(0.1, 0.9, 2048).uniform_scenario();

        // Each GPU has `total_weights + 1 GiB (its half of 2 GiB KV) + 256 MiB`:
        // - Mandatory per rank: ~half_weights + 1 GiB KV
        // - Pre-debit spare per rank: ~half_weights + 256 MiB (would fit full weights if MoE weren't debited!)
        // - After MoE debits 2 * 512 MiB = 1 GiB per rank, remaining spare is ~half_weights - 768 MiB < half_weights!
        // - Therefore FullModelOverlap MUST NOT be funded (no double-spending)!
        let total_weights = model.total_weight_bytes();
        let tight_vram = total_weights + GIB + 256 * MIB;
        let gpu = DeviceCapability::measured(1792e9, 419e12, tight_vram, 10e-6);

        let plan = solve_placement(&PlacementInput::two_device(
            [gpu.clone(), gpu],
            FAST_PREFILL_LINK,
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
        for entry in plan
            .spare_vram
            .entries()
            .iter()
            .filter(|e| e.kind == SpareVramKind::FullModelOverlap)
        {
            assert!(!entry.funded);
            assert!(entry.per_rank_bytes.is_empty());
        }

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
    /// overlap, sum == `model.q_heads` / `model.kv_heads`), while funding full
    /// rank-0 decode KV capacity (`kv_bytes_per_device[0] == target_kv_budget_bytes`).
    #[test]
    fn sharded_prefill_with_rank0_decode_keeps_head_ranges_disjoint_and_sets_kv_replica() {
        let model = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128256, 0.5625, 256);

        let plan = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            FAST_PREFILL_LINK,
            model.clone(),
            2 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("8B on 2x 5090 should be feasible");

        // Sharded/multi-GPU prefill + rank-0-only decode.
        assert_eq!(plan.prefill_active_devices.len(), 2);
        assert_eq!(plan.decode_active_devices, vec![plan.active_devices[0]]);
        assert!(plan.full_model_overlap_funded);

        let attn = &plan.sublayers.attention;
        assert!(!attn.kv_replicated);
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

        let mk_dev = |vram: u64| DeviceCapability::measured(1.79e12, 209e12, vram, 12e-6);

        let rejected = solve_placement(&PlacementInput::two_device(
            [mk_dev(undercharged_vram), mk_dev(undercharged_vram)],
            SINGLE_REGIME_HOST_LINK,
            model.clone(),
            kv_total,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ));
        assert!(
            rejected.is_err(),
            "2-GPU placement must be rejected when per-rank VRAM cannot fit the FULL tied table"
        );

        // Once per-rank VRAM covers the FULL tied table + half body + KV, it must be admitted.
        let sufficient_vram = half_body + tied_table_bytes + kv_per_rank + (128 * 1024 * 1024);
        let admitted = solve_placement(&PlacementInput::two_device(
            [mk_dev(sufficient_vram), mk_dev(sufficient_vram)],
            SINGLE_REGIME_HOST_LINK,
            model,
            kv_total,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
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

    #[test]
    fn recurrent_sharding_priced_by_link_economics() {
        // Qwen3.6-like hybrid recurrent model (30 GatedDelta layers, H=2048, NK=16, NV=32, W=128)
        // large enough to use 2x 5090 without full-model replication.
        let mut model = ModelGeometry::dense(2048, 24576, 2, 16, 40, 248320, 1.0, 256);
        model.mixer = MixerArch::HybridRecurrent(RecurrentGeometry {
            layers: 30,
            key_heads: 16,
            value_heads: 32,
            width: 128,
            tiled: true,
            uniform: true,
            total_sharded_weight_bytes: 30 * 25 * 1024 * 1024,
            step_sharded_weight_bytes: 30 * 25 * 1024 * 1024,
            total_sharded_state_bytes: 30 * 2 * 1024 * 1024,
            total_state_flops_per_row: 30 * 2 * 32 * 128 * 128,
        });
        let dev = DeviceCapability::measured(1.79e12, 209e12, 6 << 30, 12e-6);

        // Slow No-P2P HostStaged PCIe (t0=16us, B_link=6 GB/s): 30 extra exposed ARs outweigh savings -> replicated.
        const SLOW_PCIE: LinkCurve =
            LinkCurve::single_regime(InterconnectKind::HostStaged, 16e-6, 6.0e9, 15e-6);
        let plan_pcie = solve_placement(&PlacementInput::two_device(
            [dev.clone(), dev.clone()],
            SLOW_PCIE,
            model.clone(),
            2 << 30,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("HostStaged 2-GPU placement");
        assert_eq!(plan_pcie.active_devices.len(), 2);
        assert!(
            !plan_pcie.recurrent_mixers.is_sharded(),
            "HostStaged 6 GB/s link must keep recurrent mixers replicated"
        );

        // Fast NVLink (t0=2us, B_link=200 GB/s): sharding savings easily beat 30 cheap ARs -> sharded.
        let fast_nvlink = LinkCurve::single_regime(InterconnectKind::NvLink, 2e-6, 200e9, 5e-6);
        let plan_nvlink = solve_placement(&PlacementInput::two_device(
            [dev.clone(), dev],
            fast_nvlink,
            model.clone(),
            2 << 30,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("NVLink 2-GPU placement");
        assert_eq!(plan_nvlink.active_devices.len(), 2);
        assert!(
            plan_nvlink.recurrent_mixers.is_sharded(),
            "NVLink 200 GB/s link must shard recurrent mixers"
        );

        // Tight VRAM on slow HostStaged PCIe: replicated recurrent weights+state overflow
        // per-rank VRAM, so candidate evaluation selects sharded recurrent mixers to fit.
        let tight_vram = plan_pcie.device_weight_bytes[0] + plan_pcie.device_kv_bytes[0] - (64 << 20);
        let tight_dev = DeviceCapability::measured(1.79e12, 209e12, tight_vram, 12e-6);
        let plan_tight = solve_placement(&PlacementInput::two_device(
            [tight_dev.clone(), tight_dev.clone()],
            SLOW_PCIE,
            model.clone(),
            2 << 30,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("tight-VRAM HostStaged 2-GPU placement must succeed via sharded recurrent mixers");
        assert_eq!(plan_tight.active_devices.len(), 2);
        assert!(
            plan_tight.recurrent_mixers.is_sharded(),
            "tight-VRAM rank must choose sharded recurrent mixers to fit"
        );
        assert!(
            plan_tight.device_weight_bytes[0] < plan_pcie.device_weight_bytes[0],
            "sharded recurrent placement must charge fewer per-rank weight bytes than replicated"
        );

        // Mixed (non-uniform) or tile-straddling recurrent geometry must NEVER be
        // admitted as sharded or falsely rescue a tight-VRAM rank.
        let mut mixed_model = model.clone();
        let MixerArch::HybridRecurrent(rec) = &mut mixed_model.mixer else { unreachable!() };
        rec.uniform = false;
        let mixed_rejected = solve_placement(&PlacementInput::two_device(
            [tight_dev.clone(), tight_dev.clone()],
            SLOW_PCIE,
            mixed_model,
            2 << 30,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ));
        assert!(
            mixed_rejected.is_err(),
            "non-uniform recurrent layers must not falsely rescue tight VRAM via sharding"
        );

        // Tile-straddling (NK=16, NV=48 -> v_per_rank=24 which is neither multiple of 16 nor < 16)
        let mut straddle_model = model;
        let MixerArch::HybridRecurrent(rec) = &mut straddle_model.mixer else { unreachable!() };
        rec.value_heads = 48;
        let straddle_rejected = solve_placement(&PlacementInput::two_device(
            [tight_dev.clone(), tight_dev],
            SLOW_PCIE,
            straddle_model,
            2 << 30,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ));
        assert!(
            straddle_rejected.is_err(),
            "tile-straddling recurrent layout must not falsely rescue tight VRAM via sharding"
        );

        // Grouped K-head row alignment edge case (NK=2, NV=4, W=16, P=2, k_align=32):
        // 2 V-heads * 16 = 32 is K-aligned, but 1 K-head * 16 = 16 violates BASE_N_ALIGN=32.
        // Single-owner `partition_recurrent_heads` rejects it identically in placement and load.
        assert_eq!(
            partition_recurrent_heads(2, 4, 16, false, &[1, 1], 32),
            None,
            "Grouped NK=2 NV=4 W=16 P=2 k_align=32 must be rejected for K-head BASE_N_ALIGN=32"
        );

        // Tight-room asymmetric fixture: fast 5090 + slower 3090 on Grouped NK=NV=12 W=64
        // (unequal 8/4 partition carried directly in `PlacementPlan::recurrent_head_ranges`
        // and priced by critical rank).
        let mut asym_model = ModelGeometry::dense(2048, 24576, 2, 16, 40, 248320, 1.0, 256);
        asym_model.mixer = MixerArch::HybridRecurrent(RecurrentGeometry {
            layers: 30,
            key_heads: 12,
            value_heads: 12,
            width: 64,
            tiled: false,
            uniform: true,
            total_sharded_weight_bytes: 30 * 16 * 1024 * 1024,
            step_sharded_weight_bytes: 30 * 16 * 1024 * 1024,
            total_sharded_state_bytes: 30 * 1024 * 1024,
            total_state_flops_per_row: 30 * 2 * 12 * 64 * 64,
        });
        let fast = DeviceCapability::measured(1.79e12, 209e12, 8 << 30, 12e-6);
        let slow = DeviceCapability::measured(0.93e12, 100e12, 6 << 30, 12e-6);
        let nvlink = LinkCurve::single_regime(InterconnectKind::NvLink, 2e-6, 200e9, 5e-6);
        let plan_asym = solve_placement(&PlacementInput::two_device(
            [fast, slow],
            nvlink,
            asym_model,
            2 << 30,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("asymmetric tight-room Grouped recurrent placement");
        assert!(plan_asym.recurrent_mixers.is_sharded());
        let ranges = plan_asym
            .recurrent_mixers
            .ranges()
            .expect("PlacementPlan must carry certified recurrent_mixers ranges");
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].1.len() + ranges[1].1.len(), 12);
        assert!(
            ranges[0].1.len() > ranges[1].1.len(),
            "faster rank 0 must receive strictly more recurrent heads than slower rank 1: {ranges:?}"
        );
    }

    #[test]
    fn partition_and_validate_experts_invariants() {
        // Invalid inputs return None.
        assert_eq!(partition_experts(0, &[1, 1]), None);
        assert_eq!(partition_experts(8, &[]), None);
        assert_eq!(partition_experts(2, &[1, 1, 1]), None);

        // P = 1 degenerate full cover.
        let p1 = partition_experts(64, &[1]).expect("P=1 partition");
        assert_eq!(p1, vec![IndexRange::new(0, 64)]);
        assert!(validate_expert_partition(64, &p1, 1).is_ok());

        // Symmetric P = 2 and P = 3.
        let p2 = partition_experts(256, &[1, 1]).expect("symmetric P=2");
        assert_eq!(p2, vec![IndexRange::new(0, 128), IndexRange::new(128, 256)]);
        assert!(validate_expert_partition(256, &p2, 2).is_ok());

        let p3 = partition_experts(10, &[1, 1, 1]).expect("symmetric P=3");
        assert_eq!(
            p3,
            vec![
                IndexRange::new(0, 4),
                IndexRange::new(4, 7),
                IndexRange::new(7, 10),
            ]
        );
        assert!(validate_expert_partition(10, &p3, 3).is_ok());

        // Asymmetric weights (5090 vs 3090 bandwidth) and extreme skew still guarantee >= 1 expert/rank.
        let asym = partition_experts(256, &[1792, 936]).expect("asymmetric P=2");
        assert!(validate_expert_partition(256, &asym, 2).is_ok());
        assert_eq!(asym[0].len(), 168);
        assert_eq!(asym[1].len(), 88);

        let extreme = partition_experts(4, &[1000, 1]).expect("extreme skew P=2");
        assert_eq!(extreme, vec![IndexRange::new(0, 3), IndexRange::new(3, 4)]);
        assert!(validate_expert_partition(4, &extreme, 2).is_ok());

        // Validation failure cases: wrong len, gap, overlap, incomplete cover, empty range, shared_owner OOB.
        assert!(validate_expert_partition(256, &p2, 3).is_err());
        assert!(validate_expert_partition(
            256,
            &[IndexRange::new(0, 120), IndexRange::new(128, 256)],
            2
        )
        .is_err());
        assert!(validate_expert_partition(
            256,
            &[IndexRange::new(0, 130), IndexRange::new(128, 256)],
            2
        )
        .is_err());
        assert!(validate_expert_partition(
            256,
            &[IndexRange::new(0, 128), IndexRange::new(128, 250)],
            2
        )
        .is_err());
        assert!(validate_expert_partition(
            256,
            &[IndexRange::new(0, 0), IndexRange::new(0, 256)],
            2
        )
        .is_err());

        let valid_eo = ExpertPlacement::ExpertOwned {
            expert_ranges: p2.clone(),
            shared_owner: SharedExpertOwner::Rank(1),
        };
        assert!(valid_eo.validate(256, 2).is_ok());
        let bad_owner = ExpertPlacement::ExpertOwned {
            expert_ranges: p2,
            shared_owner: SharedExpertOwner::Rank(2),
        };
        assert!(bad_owner.validate(256, 2).is_err());
    }

    #[test]
    fn expert_owned_pricing_skew_shared_owner_and_asymmetric_placement() {
        // Qwen3.6-35B-A3B-like MoE: H=2048, 40 layers, E=256, K=8, F_exp=512, F_shared=512.
        let mut model = ModelGeometry::dense(2048, 512, 2, 16, 40, 248320, 0.5625, 256);
        let moe = MoeGeometry::resident(256, 8, 2048, 512, model.weight_bytes_per_elem);
        model.moe = MoeArch::Routed(moe.clone());
        let link = host_staged_link();
        let workload = WorkloadPrior::weighted(0.5, 0.5, 512).uniform_scenario();

        // 1. Exact M=1 hypergeometric without-replacement witness:
        //    E=2, K=2, E_0=E_1=1 -> P(X_0=1) = 1.0, expected active experts = 1.0 (NOT 1.5!).
        let dev5090 = CalibratedDevice::new(1792e9, 419e12, 32 * GIB, 10e-6);
        let tiny_moe = MoeGeometry::resident(2, 2, 2048, 512, model.weight_bytes_per_elem);
        let tiny_ranges = partition_experts(2, &[1, 1]).unwrap();
        assert_eq!(hypergeometric_pmf(2, 1, 2, 1), 1.0);
        assert_eq!(hypergeometric_pmf(2, 1, 2, 0), 0.0);
        assert_eq!(hypergeometric_pmf(2, 1, 2, 2), 0.0);
        let tiny_price = price_expert_owned(
            &model,
            &tiny_moe,
            &tiny_ranges,
            SharedExpertOwner::NoneInModel,
            &[&dev5090, &dev5090],
            &link,
            &workload,
        );
        let expected_tiny_dec =
            40.0 * (1.0 * tiny_moe.expert_bytes as f64) / dev5090.bandwidth_bytes_per_sec();
        assert!(
            (tiny_price.decode_compute_seconds - expected_tiny_dec).abs() < 1e-12,
            "E=2, K=2, E_0=E_1=1 must yield exactly 1.0 active expert/rank ({:.9}s), got {:.9}s",
            expected_tiny_dec,
            tiny_price.decode_compute_seconds
        );

        // 1b. Exact M=1 hypergeometric skew for P=2, E=256, K=8, E_0=E_1=128, no shared expert:
        //     strictly > naive K/2 = 4.0 and strictly < with-replacement Binomial(8, 0.5) = 5.09375.
        let sym_ranges = partition_experts(256, &[1, 1]).unwrap();
        let sym_no_shared = price_expert_owned(
            &model,
            &moe,
            &sym_ranges,
            SharedExpertOwner::NoneInModel,
            &[&dev5090, &dev5090],
            &link,
            &workload,
        );
        let expected_hg_experts: f64 = (0..=8u64)
            .map(|x0| hypergeometric_pmf(256, 128, 8, x0) * x0.max(8 - x0) as f64)
            .sum();
        assert!(expected_hg_experts > 5.0 && expected_hg_experts < 1304.0 / 256.0);
        let expected_dec_compute =
            40.0 * (expected_hg_experts * moe.expert_bytes as f64) / dev5090.bandwidth_bytes_per_sec();
        assert!(
            (sym_no_shared.decode_compute_seconds - expected_dec_compute).abs() < 1e-12,
            "expected exact hypergeometric decode compute {:.9}s, got {:.9}s",
            expected_dec_compute,
            sym_no_shared.decode_compute_seconds
        );
        let naive_balanced = 40.0 * (4.0 * moe.expert_bytes as f64) / dev5090.bandwidth_bytes_per_sec();
        assert!(sym_no_shared.decode_compute_seconds > naive_balanced * 1.25);

        // Verify 1x [M, H] ExactF32 (4 B/elem) wire precision AllReduce pricing for decode & prefill
        // even though model.activation_bytes_per_elem == 2 (BF16).
        assert_eq!(model.activation_bytes_per_elem, 2);
        assert!(
            (sym_no_shared.decode_allreduce_seconds
                - 40.0 * link.allreduce_rows_seconds(1, 2048, EXPERT_OWNED_WIRE_BYTES_PER_ELEM))
            .abs()
                < 1e-12
        );
        assert!(
            (sym_no_shared.prefill_allreduce_seconds
                - 40.0 * link.allreduce_rows_seconds(512, 2048, EXPERT_OWNED_WIRE_BYTES_PER_ELEM))
            .abs()
                < 1e-12
        );

        // A single token gives each expert at most one tile.
        assert!((expected_binomial_tiles(1, 8.0 / 256.0, ROUTED_TILE_ROWS) - (8.0 / 256.0)).abs() < 1e-12);
        assert!((binomial_prob_positive(1, 8.0 / 256.0) - (8.0 / 256.0)).abs() < 1e-12);
        let slow_compute = CalibratedDevice::new(10e12, 100e12, 32 * GIB, 10e-6);
        let pre_for_m = |m: u64| {
            price_expert_owned(
                &model,
                &moe,
                &sym_ranges,
                SharedExpertOwner::NoneInModel,
                &[&slow_compute, &slow_compute],
                &link,
                &WorkloadPrior::weighted(0.0, 1.0, m).uniform_scenario(),
            )
            .prefill_compute_seconds
        };
        // Check both sides of the first tile boundary for 8 of 256 experts.
        let boundary = ROUTED_TILE_ROWS * 256 / 8;
        let half = pre_for_m(boundary / 2);
        let full = pre_for_m(boundary);
        let above = pre_for_m(boundary + 256 / 8);
        assert!(pre_for_m(64) < half && half < full && full < above);
        assert!(
            above / full < 1.15,
            "a single extra token per expert should change price smoothly, ratio {:.3}",
            above / full
        );

        // At half a tile per expert nearly every expert requires a full tile.
        let unpadded = 40.0
            * ((boundary / 2) as f64 * 8.0 * 0.5 * moe.expert_flops_per_row(model.hidden, model.weight_bytes_per_elem))
            / slow_compute.compute_flops_per_sec();
        assert!(
            half > unpadded * 1.9,
            "expected almost twofold padding at half a tile, got {:.3}x",
            half / unpadded
        );

        // P = 3 exact mean maximum for K = 8 must exceed mean (8/3) and stay <= K.
        let p3_ranges = partition_experts(256, &[1, 1, 1]).unwrap();
        let p3_price = price_expert_owned(
            &model,
            &moe,
            &p3_ranges,
            SharedExpertOwner::NoneInModel,
            &[&dev5090, &dev5090, &dev5090],
            &link,
            &workload,
        );
        let p3_mean_s =
            40.0 * ((8.0 / 3.0) * moe.expert_bytes as f64) / dev5090.bandwidth_bytes_per_sec();
        let p3_max_s = 40.0 * (8.0 * moe.expert_bytes as f64) / dev5090.bandwidth_bytes_per_sec();
        assert!(p3_price.decode_compute_seconds > p3_mean_s);
        assert!(p3_price.decode_compute_seconds <= p3_max_s + 1e-12);

        // 2. Adding a shared expert (F_shared = 512) increases active time on shared_owner.
        model.moe_shared_intermediate = 512;
        let sym_with_shared = price_expert_owned(
            &model,
            &moe,
            &sym_ranges,
            SharedExpertOwner::Rank(0),
            &[&dev5090, &dev5090],
            &link,
            &workload,
        );
        assert!(sym_with_shared.decode_compute_seconds > sym_no_shared.decode_compute_seconds);
        assert!(sym_with_shared.prefill_compute_seconds > sym_no_shared.prefill_compute_seconds);

        // 3. Asymmetric 5090 + 3090: putting shared_owner on rank 0 (faster 5090)
        //    is strictly cheaper than putting shared_owner on rank 1 (slower 3090).
        let dev3090 = CalibratedDevice::new(936e9, 142e12, 24 * GIB, 10e-6);
        let asym_ranges = partition_experts(256, &[1792, 936]).unwrap();
        let owner0 = price_expert_owned(
            &model,
            &moe,
            &asym_ranges,
            SharedExpertOwner::Rank(0),
            &[&dev5090, &dev3090],
            &link,
            &workload,
        );
        let owner1 = price_expert_owned(
            &model,
            &moe,
            &asym_ranges,
            SharedExpertOwner::Rank(1),
            &[&dev5090, &dev3090],
            &link,
            &workload,
        );
        assert!(
            owner0.decode_compute_seconds < owner1.decode_compute_seconds,
            "faster rank 0 as shared_owner ({:.6}s) must beat slower rank 1 ({:.6}s)",
            owner0.decode_compute_seconds,
            owner1.decode_compute_seconds
        );
        assert!(owner0.prefill_compute_seconds < owner1.prefill_compute_seconds);

        // 4. End-to-end solve_placement on 2x 16 GiB 5090s (18 GiB MoE won't fit on 1 GPU):
        //    selects ExpertOwned with valid disjoint cover of 0..256 and charges
        //    full shared expert bytes strictly to shared_owner.
        let symmetric = PlacementInput::two_device(
            [rtx_5090(16), rtx_5090(16)], host_staged_link(), model.clone(), 2 * GIB, workload,
        );
        let Err(PlacementError::Unresolved { obligations }) = solve_placement(&symmetric) else {
            panic!("swapping two identical ranks must preserve both labeled optima");
        };
        let [PlacementObligation::EqualCost { placements }] = obligations.as_slice() else {
            panic!("{obligations:?}");
        };
        assert_eq!(placements.len(), 2);
        let [(a, ExpertOwnership::Resident(x)), (b, ExpertOwnership::Resident(y))] =
            placements.as_slice() else { panic!("missing resident ownership: {placements:?}"); };
        assert_eq!(a, b);
        assert_eq!(x.shared_owner(), SharedExpertOwner::Rank(0));
        assert_eq!(y.shared_owner(), SharedExpertOwner::Rank(1));
        let left = x.expert_ranges().unwrap();
        let right = y.expert_ranges().unwrap();
        assert_eq!(left[0].len(), right[1].len());
        assert_eq!(left[1].len(), right[0].len());

        // Pin the equal partition to test its physical charges independently
        // of the speed tie. Both ranks still have to fit the actual model.
        let plan_sym = select_placement(&symmetric, |plan| {
            let ep = plan.resident_expert_placement();
            Ok((ep.is_some_and(|e| e.shared_owner() == SharedExpertOwner::Rank(0)
                && e.expert_ranges().is_some_and(|rs| rs[0].len() == 128)))
                .then_some(((), None)))
        }).unwrap().plan;
        assert_eq!(plan_sym.active_devices.len(), 2);
        let ep_sym = plan_sym.resident_expert_placement().unwrap();
        assert!(ep_sym.is_expert_owned());
        let ranges_sym = ep_sym.expert_ranges().unwrap();
        assert!(validate_expert_partition(256, ranges_sym, 2).is_ok());
        assert_eq!(ranges_sym[0].len(), 128);
        assert_eq!(ranges_sym[1].len(), 128);
        assert_eq!(ep_sym.shared_owner(), SharedExpertOwner::Rank(0));
        let shared_all_layers = 40
            * MoeGeometry::shared_expert_bytes_per_layer(
                model.hidden,
                model.moe_shared_intermediate,
                model.weight_bytes_per_elem,
            );
        assert_eq!(
            plan_sym.device_weight_bytes[0] - plan_sym.device_weight_bytes[1],
            shared_all_layers,
            "shared_owner rank 0 must hold full shared expert VRAM while rank 1 holds 0"
        );

        // 5. Asymmetric 5090 (16 GiB) + 3090 (12 GiB): selects ExpertOwned with
        //    faster rank 0 owning strictly more experts and shared_owner = Rank(0).
        let plan_asym = solve_placement(&PlacementInput::two_device(
            [rtx_3090(12), rtx_5090(16)],
            host_staged_link(),
            model.clone(),
            2 * GIB,
            workload,
        ))
        .expect("asymmetric 5090+3090 MoE placement should succeed via ExpertOwned");
        assert_eq!(plan_asym.active_devices, vec![1, 0]);
        let ep_asym = plan_asym.resident_expert_placement().unwrap();
        assert!(ep_asym.is_expert_owned());
        let ranges_asym = ep_asym.expert_ranges().unwrap();
        assert!(validate_expert_partition(256, ranges_asym, 2).is_ok());
        assert!(
            ranges_asym[0].len() > ranges_asym[1].len(),
            "faster 5090 rank 0 must own strictly more experts than 3090 rank 1: {ranges_asym:?}"
        );
        assert_eq!(ep_asym.shared_owner(), SharedExpertOwner::Rank(0));

        // 6. Tight VRAM forces the shared expert onto rank 1 at fixed
        //    ownership. Reopen the cut to compare the extra feasible layouts.
        let tight_5090 = DeviceCapability::measured(
            1792e9,
            419e12,
            plan_asym.device_weight_bytes[0]
                - shared_all_layers
                + plan_asym.device_kv_bytes[0]
                + 16 * 1024 * 1024,
            10e-6,
        );
        assert!(
            tight_5090.vram_available_bytes()
                < plan_asym.device_weight_bytes[0] + plan_asym.device_kv_bytes[0],
            "faster rank 0 (5090) must not fit shared_all_layers"
        );
        let tight = PlacementInput::two_device(
            [rtx_3090(12), tight_5090], host_staged_link(), model, 2 * GIB, workload,
        );
        let pinned = select_placement(&tight, |plan| {
            Ok((plan.resident_expert_placement().and_then(ExpertPlacement::expert_ranges) == Some(ranges_asym))
                .then_some(((), None)))
        }).expect("the original routed ranges fit with the shared expert on rank 1").plan;
        assert_eq!(
            pinned.resident_expert_placement().unwrap().shared_owner(),
            SharedExpertOwner::Rank(1)
        );

        let revised = solve_placement(&tight).expect("one smaller routed interval can also fit");
        assert_eq!(revised.active_devices, vec![1, 0]);
        let ep_rev = revised.resident_expert_placement().unwrap();
        assert_eq!(ep_rev.shared_owner(), SharedExpertOwner::Rank(0));
        assert!(ep_rev.expert_ranges().unwrap()[0].len() < ranges_asym[0].len());
        assert!(revised.device_weight_bytes[0] + revised.device_kv_bytes[0]
            + revised.device_overlap_bytes[0] <= tight.devices[1].vram_available_bytes());
        let (dw, pw) = workload.normalized_weights().unwrap();
        let score = |p: &PlacementPlan| {
            let be = p.break_even.compared().unwrap();
            dw * be.multi_gpu_decode_seconds + pw * be.multi_gpu_prefill_seconds
        };
        assert!(score(&revised) < score(&pinned));

        // 7. Streamed-bank exclusion (`mzbaw8`): even when `candidate_unique_slots == 0`
        //    and ExpertOwned fits VRAM, `StreamedOnly` must exclude
        //    ExpertOwned and select a supported non-ExpertOwned route.
        let mut streamed_model = ModelGeometry::dense(2048, 2048, 2, 16, 40, 151_936, 0.5, 256);
        let mut streamed_moe = MoeGeometry::resident(256, 8, 2048, 512, streamed_model.weight_bytes_per_elem);
        streamed_moe.residency = MoeResidencyMode::StreamedOnly;
        streamed_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        streamed_model.moe = MoeArch::Routed(streamed_moe);
        streamed_model.moe_shared_intermediate = 512;
        let streamed_input = PlacementInput::two_device(
            [rtx_5090(16), rtx_5090(16)], host_staged_link(), streamed_model, 2 * GIB, workload,
        );
        let Err(PlacementError::Unresolved { obligations }) = solve_placement(&streamed_input) else {
            panic!("identical devices must retain both shared bank owners");
        };
        let [PlacementObligation::EqualCost { placements }] = obligations.as_slice() else {
            panic!("{obligations:?}");
        };
        assert_eq!(placements.len(), 2);
        for (owner, (_, label)) in placements.iter().enumerate() {
            let ExpertOwnership::Streamed { ranges, shared_owner } = label else {
                panic!("a bank cannot select resident-only ownership: {label:?}");
            };
            assert_eq!(*shared_owner, SharedExpertOwner::Rank(owner));
            validate_expert_partition(256, ranges, 2).unwrap();
        }
        let pinned = select_placement(&streamed_input, |plan| {
            assert!(plan.is_streamed_experts());
            Ok((plan.streamed_shared_owner() == SharedExpertOwner::Rank(0)).then_some(((), None)))
        }).unwrap().plan;
        assert!(pinned.is_streamed_experts());

        // 8. Without explicit fidelity exclusion (`feature_split_fidelity_excluded = false`),
        //    eligible FeatureSplit competes with ExpertOwned on price and wins when
        //    it is strictly cheaper (e.g. decode-heavy K=2, E=2 across 2 GPUs where
        //    the model exceeds 1 GPU and ExpertOwned puts the large shared expert
        //    entirely on one rank while FeatureSplit splits it 50/50).
        let mut fsplit_wins_model = ModelGeometry::dense(4096, 14336, 8, 32, 48, 128_256, 1.0, 256);
        let mut fsplit_wins_moe = MoeGeometry::resident(2, 2, 4096, 8192, fsplit_wins_model.weight_bytes_per_elem);
        fsplit_wins_moe.feature_split_fidelity_excluded = false;
        fsplit_wins_model.moe = MoeArch::Routed(fsplit_wins_moe);
        fsplit_wins_model.moe_shared_intermediate = 8192;
        let decode_heavy = WorkloadPrior::weighted(0.99, 0.01, 512).uniform_scenario();
        let plan_fsplit_wins = solve_placement(&PlacementInput::two_device(
            [rtx_5090(12), rtx_5090(12)],
            host_staged_link(),
            fsplit_wins_model,
            2 * GIB,
            decode_heavy,
        ))
        .expect("price-compared MoE placement should succeed");
        assert_eq!(plan_fsplit_wins.active_devices.len(), 2);
        assert!(
            matches!(
                plan_fsplit_wins.resident_expert_placement(),
                Some(ExpertPlacement::FeatureSplit { .. })
            ),
            "when feature_split_fidelity_excluded=false and FeatureSplit is strictly cheaper, solver must pick FeatureSplit, got {:?}",
            plan_fsplit_wins.expert_ownership
        );

        // 9. When `feature_split_fidelity_excluded = true` and ExpertOwned is
        //    infeasible (e.g. routed_experts=1 < P=2 on 2 GPUs where 1 GPU cannot
        //    fit the model), solver must NOT fall back to excluded FeatureSplit —
        //    it must return Infeasible.
        let mut excl_infeasible = ModelGeometry::dense(4096, 16384, 8, 32, 48, 128_256, 1.0, 256);
        excl_infeasible.moe = MoeArch::Routed(MoeGeometry::resident(
            1,
            1,
            4096,
            20480,
            excl_infeasible.weight_bytes_per_elem,
        ));
        let err_excl = solve_placement(&PlacementInput::two_device(
            [rtx_5090(12), rtx_5090(12)],
            host_staged_link(),
            excl_infeasible,
            2 * GIB,
            workload,
        ));
        assert!(
            err_excl.is_err(),
            "fidelity-excluded FeatureSplit must not be admitted when ExpertOwned is infeasible and Replicated does not fit: got {err_excl:?}"
        );
    }

    #[test]
    fn default_or_feature_split_p2_moe_charges_extra_moe_bytes_in_feasibility() {
        let workload = WorkloadPrior::request(2048, 1).uniform_scenario();

        // Resident MoE with 1 routed expert (so ExpertOwned is ineligible for P=2)
        // and 12 GiB of routed expert weights across 32 layers (~6 GiB/rank under
        // symmetric FeatureSplit), while dense ffn_intermediate=512 is tiny (~0.2 GiB).
        // With 4 GiB/rank VRAM, DefaultOrFeatureSplit MUST be rejected as infeasible
        // (would have falsely passed when extra_moe_bytes was 0).
        let mut geom = ModelGeometry::dense(4096, 512, 2, 16, 32, 32768, 1.0, 256);
        let mut moe = MoeGeometry::resident(1, 1, 4096, 32768, geom.weight_bytes_per_elem);
        moe.feature_split_fidelity_excluded = false;
        geom.moe = MoeArch::Routed(moe);

        let too_small = solve_placement(&PlacementInput::two_device(
            [rtx_5090(4), rtx_5090(4)],
            SINGLE_REGIME_HOST_LINK,
            geom.clone(),
            GIB,
            workload,
        ));
        assert!(
            too_small.is_err(),
            "P=2 DefaultOrFeatureSplit MoE must reject 4 GiB/rank when routed experts need ~6 GiB/rank: got {too_small:?}"
        );

        // With 16 GiB/rank VRAM, FeatureSplit P=2 fits and charges extra_moe_bytes
        // in device_weight_bytes (>6 GiB/rank).
        let fits = solve_placement(&PlacementInput::two_device(
            [rtx_5090(16), rtx_5090(16)],
            SINGLE_REGIME_HOST_LINK,
            geom,
            GIB,
            workload,
        ))
        .expect("P=2 DefaultOrFeatureSplit MoE fits in 2x 16 GiB");
        assert!(
            fits.device_weight_bytes[0] > 6 * GIB,
            "device_weight_bytes must include routed expert VRAM, got {}",
            fits.device_weight_bytes[0]
        );
    }

    #[test]
    fn p3_asymmetric_ffn_overlap_preserves_monotone_bounds_and_residency_containment() {
        // Construct an asymmetric 3-GPU mesh where rank 0 dominates compute
        // (high prefill cut[0]*) while decode is bandwidth-equal (low decode cut[1]*),
        // so uncapped max_b[0] > static_cuts[1] > min_b[1].
        let dev0 = DeviceCapability::measured(1000e9, 400e12, 32 * GIB, 10e-6);
        let dev1 = DeviceCapability::measured(1000e9, 10e12, 12 * GIB, 10e-6);
        let dev2 = DeviceCapability::measured(1000e9, 10e12, 32 * GIB, 10e-6);
        let model = ModelGeometry::dense(4096, 20480, 8, 32, 32, 128_256, 0.5625, 256);
        // Tight VRAM on middle rank 1 so rank 1 has 0 spare VRAM for FFN overlap.
        let mut group_links = BTreeMap::new();
        group_links.insert(vec![0, 1, 2], host_staged_link());

        let baseline = solve_placement(&PlacementInput {
            devices: vec![dev0.clone(), dev1.clone(), dev2.clone()],
            group_links: group_links.clone(),
            model: model.clone(),
            target_kv_budget_bytes: 2 * GIB,
            workload: WorkloadPrior::weighted(0.8, 0.2, 2048).uniform_scenario(),
        })
        .expect("baseline P=3 asymmetric placement");

        // Now force middle rank 1 to zero spare VRAM while rank 0 and rank 2 have generous spare VRAM.
        let zero_spare_dev1 = DeviceCapability::measured(
            1000e9,
            10e12,
            baseline.device_weight_bytes[1] + baseline.device_kv_bytes[1],
            10e-6,
        );
        let plan = solve_placement(&PlacementInput {
            devices: vec![dev0, zero_spare_dev1, dev2],
            group_links,
            model: model.clone(),
            target_kv_budget_bytes: 2 * GIB,
            workload: WorkloadPrior::weighted(0.8, 0.2, 2048).uniform_scenario(),
        })
        .expect("P=3 asymmetric placement with zero-spare middle rank");
        assert_eq!(plan.active_devices.len(), 3);
        let ffn = &plan.sublayers.ffn;
        for (r, res) in ffn.residency.iter().enumerate() {
            assert!(
                res.resident.contains_range(res.exclusive),
                "rank {r} exclusive {:?} must be contained in resident {:?}",
                res.exclusive,
                res.resident
            );
        }
        // Adjacent exclusive boundaries must never cross or invert.
        for b in 0..2 {
            assert!(
                ffn.residency[b].exclusive.end <= ffn.residency[b + 1].exclusive.start,
                "boundary {b} exclusive {:?} crosses next {:?}",
                ffn.residency[b].exclusive,
                ffn.residency[b + 1].exclusive
            );
            assert!(
                ffn.residency[b].resident.end <= ffn.residency[b + 1].resident.start
                    || ffn.residency[b].exclusive.end <= ffn.residency[b + 1].exclusive.start
            );
        }
        for d in &ffn.dispatch_by_row_class {
            let mut cursor = 0u64;
            for (r, &range) in d.ranges.iter().enumerate() {
                assert_eq!(range.start, cursor);
                assert!(
                    ffn.residency[r].resident.contains_range(range),
                    "M={} rank {r} dispatch {:?} exceeds resident {:?}",
                    d.rows,
                    range,
                    ffn.residency[r].resident
                );
                cursor = range.end;
            }
            assert_eq!(cursor, model.ffn_intermediate);
        }
    }

    #[test]
    fn full_model_overlap_cannot_be_funded_on_moe_without_full_moe_replication_vram() {
        // MoE model with tiny placeholder dense ffn_intermediate=512 (total_weight_bytes ~2 GiB)
        // vs large resident MoE experts (~16 GiB). On 2x 12 GiB GPUs with FeatureSplit
        // (~9 GiB/rank + 1 GiB KV = 10 GiB/rank, leaving ~2 GiB spare per rank):
        // Old code compared against total_weight_bytes() (~2 GiB), saw 0 extra weights needed,
        // and falsely funded FullModelOverlap! Fixed solver MUST NOT fund FullModelOverlap.
        let mut model = ModelGeometry::dense(4096, 512, 8, 32, 32, 32_768, 1.0, 256);
        let mut moe = MoeGeometry::resident(16, 2, 4096, 2048, model.weight_bytes_per_elem);
        moe.feature_split_fidelity_excluded = false;
        model.moe = MoeArch::Routed(moe);
        let resident_total = model.resident_weight_bytes();
        assert!(resident_total > 12 * GIB);
        assert!(model.total_weight_bytes() < 3 * GIB);

        let prefill_heavy = WorkloadPrior::weighted(0.1, 0.9, 2048).uniform_scenario();
        let plan_no_room = solve_placement(&PlacementInput::two_device(
            [rtx_5090(12), rtx_5090(12)],
            FAST_PREFILL_LINK,
            model.clone(),
            2 * GIB,
            prefill_heavy,
        ))
        .expect("FeatureSplit MoE fits across 2x 12 GiB");
        assert!(!plan_no_room.break_even.compared().unwrap().full_model_overlap_fits());
        assert!(
            !plan_no_room.full_model_overlap_funded,
            "FullModelOverlap must NOT be funded without VRAM for full MoE replication"
        );
        assert_eq!(plan_no_room.decode_active_devices.len(), 2);

        // Once each GPU has >= resident_total + 2 GiB KV, `full_model_overlap_fits`
        // holds against the true resident MoE footprint (never against tiny placeholder
        // dense `total_weight_bytes()`), and ExpertOwned / sharded prefill still wins
        // cleanly without phantom 0-AR replicated prefill!
        let roomy = solve_placement(&PlacementInput::two_device(
            [rtx_5090(24), rtx_5090(24)],
            FAST_PREFILL_LINK,
            model,
            2 * GIB,
            prefill_heavy,
        ))
        .expect("2x 24 GiB fits full MoE replication");
        assert!(roomy.break_even.compared().unwrap().full_model_overlap_fits());
        assert_eq!(roomy.active_devices.len(), 2);
        assert!(
            roomy.device_weight_bytes[0] + roomy.device_overlap_bytes[0] <= resident_total,
            "per-rank weights + overlap must stay within resident MoE total"
        );
    }

    #[test]
    fn moe_pure_zero_ffn_replacement_shared_owner_kv_shift_and_pricing() {
        let workload = WorkloadPrior::request(2048, 1).uniform_scenario();

        // 1. Streamed pure-MoE with ffn_intermediate == 0 succeeds with zero phantom
        //    dense FFN weights and zero FfnOverlapBand (exceeds 1 GPU VRAM so P=2 runs).
        let mut pure_streamed = ModelGeometry::dense(4096, 0, 8, 32, 80, 151_936, 1.0, 256);
        let mut s_moe = MoeGeometry::resident(128, 8, 4096, 512, pure_streamed.weight_bytes_per_elem);
        s_moe.residency = MoeResidencyMode::StreamedOnly;
        s_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        pure_streamed.moe = MoeArch::Routed(s_moe);
        pure_streamed.moe_shared_intermediate = 2048;
        let streamed_plan = solve_placement(&PlacementInput::two_device(
            [rtx_3090(6), rtx_5090(8)],
            host_staged_link(),
            pure_streamed.clone(),
            2 * GIB,
            workload,
        ))
        .expect("pure streamed MoE with ffn_intermediate=0 should succeed");
        assert_eq!(streamed_plan.device_weight_bytes.len(), 2);
        assert_eq!(streamed_plan.sublayers.ffn.overlap_columns, 0);
        assert_eq!(streamed_plan.sublayers.ffn.overlap_vram_bytes, 0);
        // Embed table is replicated on each rank, while bank-streamed MoE pins
        // shared experts strictly to rank 0 (matching `apply_streamed_bank`),
        // and zero phantom dense FFN bytes are charged.
        assert_eq!(
            streamed_plan.device_weight_bytes[0] + streamed_plan.device_weight_bytes[1],
            pure_streamed.resident_weight_bytes() + pure_streamed.embed_bytes()
        );

        // 2. Replacing (not saturating_sub) dense FFN bytes with MoE bytes so
        //    owned_total < ffn_b never overcharges ffn_b.
        let mut over_ffn = ModelGeometry::dense(4096, 32768, 4, 32, 32, 32768, 1.0, 256);
        over_ffn.moe = MoeArch::Routed(MoeGeometry::resident(
            8,
            2,
            4096,
            1024,
            over_ffn.weight_bytes_per_elem,
        ));
        // Dense ffn_b would be ~6 GiB/rank, whereas ExpertOwned MoE is only ~1.5 GiB/rank!
        // Give each GPU 4 GiB VRAM (enough for attn+vocab+kv+1.5 GiB MoE, < 6 GiB dense ffn_b).
        let replaced = solve_placement(&PlacementInput::two_device(
            [rtx_5090(4), rtx_5090(4)],
            host_staged_link(),
            over_ffn,
            GIB,
            workload,
        ))
        .expect("ExpertOwned with owned_total < ffn_b must not overcharge ffn_b");
        assert!(replaced.resident_expert_placement().unwrap().is_expert_owned());
        assert!(replaced.device_weight_bytes[0] < 3 * GIB);

        // 3. KV head shifting off tight-VRAM shared_owner rank (exceeds 1 GPU VRAM).
        let mut shared_heavy = ModelGeometry::dense(4096, 0, 8, 32, 48, 32_768, 1.0, 256);
        shared_heavy.moe = MoeArch::Routed(MoeGeometry::resident(
            16,
            2,
            4096,
            1536,
            shared_heavy.weight_bytes_per_elem,
        ));
        shared_heavy.moe_shared_intermediate = 4096;
        let baseline_shared = solve_placement(&PlacementInput::two_device(
            [rtx_5090(18), rtx_3090(18)],
            host_staged_link(),
            shared_heavy.clone(),
            4 * GIB,
            workload,
        ))
        .expect("baseline shared_heavy");
        assert_eq!(
            baseline_shared.resident_expert_placement().unwrap().shared_owner(),
            SharedExpertOwner::Rank(0)
        );
        // Make rank 0 (faster 5090, shared_owner) tight so its bandwidth-split KV
        // overflows, while rank 1 (slower 3090) has plenty of VRAM to absorb shifted KV heads.
        let tight_r0 = DeviceCapability::measured(
            1792e9,
            419e12,
            baseline_shared.device_weight_bytes[0] + GIB,
            10e-6,
        );
        let shifted = solve_placement(&PlacementInput::two_device(
            [tight_r0, rtx_3090(18)],
            host_staged_link(),
            shared_heavy,
            4 * GIB,
            workload,
        ))
        .expect("KV heads should shift off tight shared_owner rank 0");
        assert_eq!(
            shifted.resident_expert_placement().unwrap().shared_owner(),
            SharedExpertOwner::Rank(0)
        );
        assert!(shifted.sublayers.attention.shifted_for_vram);
        assert!(shifted.sublayers.attention.kv_head_ranges[0].len() < 4);

        // 4. DefaultOrFeatureSplit pricing: FeatureSplit & Replicated price MoE
        //    active experts + AllReduces properly even when ffn_intermediate == 0.
        //    80 layers * 1 expert (16.1 GB) exceeds 16 GiB single-GPU and ExpertOwned,
        //    leaving FeatureSplit as the unique feasible solution.
        let mut be_moe = ModelGeometry::dense(4096, 0, 8, 32, 80, 32_768, 1.0, 256);
        let mut moe = MoeGeometry::resident(1, 1, 4096, 16384, be_moe.weight_bytes_per_elem);
        moe.feature_split_fidelity_excluded = false;
        be_moe.moe = MoeArch::Routed(moe);
        let plan_fs = solve_placement(&PlacementInput::two_device(
            [rtx_5090(16), rtx_5090(16)],
            host_staged_link(),
            be_moe.clone(),
            GIB,
            workload,
        ))
        .expect("pure-MoE FeatureSplit");
        assert!(matches!(
            plan_fs.resident_expert_placement(),
            Some(ExpertPlacement::FeatureSplit { .. })
        ));
        assert!(plan_fs.break_even.compared().unwrap().multi_gpu_decode_seconds > 1e-4);
        assert!(plan_fs.break_even.compared().unwrap().decode_comm_seconds > 0.0);
    }

    #[test]
    fn apportion_vocab_gqa_validation_and_hypergeometric_o_k() {
        // 1. apportion_weighted handles edge cases cleanly without panic or NaN.
        assert_eq!(apportion_weighted(10, &[]), Vec::<u64>::new());
        assert_eq!(apportion_weighted(0, &[1.0, 2.0]), vec![0, 0]);
        assert_eq!(apportion_weighted(1, &[1.0, 3.0, 2.0]), vec![0, 1, 0]);
        assert_eq!(
            apportion_weighted(10, &[f64::NAN, -1.0, f64::INFINITY]),
            vec![4, 3, 3]
        );
        assert_eq!(apportion_weighted(256, &[1792.0, 936.0]), vec![168, 88]);

        // 2. Unpadded vocab 200058 with skewed P=3 must NEVER emit an unaligned cut.
        let d0 = CalibratedDevice::new(100.0, 100.0, 32 * GIB, 10e-6);
        let d1 = CalibratedDevice::new(100.0, 100.0, 32 * GIB, 10e-6);
        let d2 = CalibratedDevice::new(100_000.0, 100_000.0, 32 * GIB, 10e-6);
        let vocab_model = ModelGeometry::dense(4096, 8192, 8, 32, 8, 200_058, 0.5, 256);
        let vocab = solve_vocab(&[&d2, &d0, &d1], &vocab_model);
        for (r, range) in vocab.ranges.iter().enumerate() {
            assert_eq!(
                range.start % vocab.alignment,
                0,
                "rank {r} vocab start {} must align to {} (not 200058)",
                range.start,
                vocab.alignment
            );
        }
        assert_eq!(vocab.ranges.last().unwrap().end, 200_058);

        // 3. q_heads % kv_heads != 0 rejected cleanly on P=2 without panicking
        // (and model exceeds 1 GPU VRAM so only multi-device GQA validity gates it).
        let bad_gqa = ModelGeometry::dense(4096, 32768, 4, 10, 80, 128_256, 1.0, 256);
        let res_gqa = solve_placement(&PlacementInput::two_device(
            [rtx_5090(32), rtx_5090(32)],
            host_staged_link(),
            bad_gqa,
            GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ));
        assert!(matches!(res_gqa, Err(PlacementError::Infeasible { .. })));

        // 4. Non-positive / non-finite device & workload rates are unrepresentable by construction.
        assert!(DeviceCapability::try_measured(0.0, f64::NAN, 32 * GIB, 10e-6).is_err());
        assert!(WorkloadMix::try_weighted(f64::NAN, 0.5).is_err());
        assert!(WorkloadMix::try_weighted(0.0, 0.0).is_err());

        // 5. O(K) hypergeometric_pmf handles huge N cleanly and sums to 1.0.
        let sum_prob: f64 = (0..=8u64)
            .map(|hits| hypergeometric_pmf(1_000_000_000, 500_000_000, 8, hits))
            .sum();
        assert!((sum_prob - 1.0).abs() < 1e-12);
    }

    /// BUG-034 multi-GPU monotonicity (`P = 1 -> 2 -> 3 -> 4`) on 24 GB RTX 3090s
    /// (~21 GiB usable VRAM each) for large pure-MoE models that fit streamed on `P = 1`:
    /// - `qwen4-35b-a3b:gguf:q6` (~31.6 GB weights + 12.2 GB KV, `kv_heads = 2`)
    /// - `qwen3.8-flash-next:gguf:q2` (~46.5 GB weights + 4.2 GB KV, `kv_heads = 2`)
    /// - `deepseek-v4.1-flash:gguf:iq2-xxs` (~140 GB weights + 4.0 GB KV, `kv_heads = 8`)
    ///
    /// Every `P in 1..=4` must remain feasible (never HTTP 409 `Infeasible`),
    /// `P = 2` must use both GPUs when 2 GPUs slash Tier-0 VRAM misses, models that
    /// fit resident at higher `P` must promote cleanly to resident `ExpertOwned`,
    /// and strict resident-only (`allow_streamed_experts = false`) must still reject
    /// infeasible resident configs.
    #[test]
    fn moe_multigpu_monotonicity_p1_to_p4_qwen4_35b_qwen38_flash_and_deepseek() {
        const LINK: LinkCurve =
            LinkCurve::single_regime(InterconnectKind::HostStaged, 12e-6, 14e9, 18e-6);
        let workload = WorkloadPrior::request(2048, 1).uniform_scenario();
        // ~21 GiB usable stable VRAM per 24 GiB RTX 3090 (~22.55 GB).
        let gpu_3090 = || rtx_3090(21);

        let solve_for_p = |p: usize, model: &ModelGeometry, kv_bytes: u64| {
            let devices = vec![gpu_3090(); p];
            let mut group_links = BTreeMap::new();
            if p >= 2 {
                group_links.insert((0..p).collect(), LINK);
            }
            solve_placement(&PlacementInput {
                devices,
                group_links,
                model: model.clone(),
                target_kv_budget_bytes: kv_bytes,
                workload,
            })
        };

        // 1. qwen4-35b-a3b:gguf:q6 (~31.58 GB resident weights, 12.19 GB KV, kv_heads=2).
        let mut qwen4 = ModelGeometry::dense(2048, 0, 2, 16, 41, 248_320, 0.904, 256);
        qwen4.set_uniform_head_dim(NonZeroU64::new(256).unwrap());
        let mut qwen4_moe = MoeGeometry::resident(256, 8, 2048, 512, qwen4.weight_bytes_per_elem);
        qwen4_moe.residency = MoeResidencyMode::ResidentOrStreamed;
        qwen4_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        qwen4.moe = MoeArch::Routed(qwen4_moe);
        qwen4.moe_shared_intermediate = 512;
        qwen4.mixer = MixerArch::HybridRecurrent(RecurrentGeometry {
            layers: 31,
            key_heads: 16,
            value_heads: 32,
            width: 128,
            tiled: false,
            uniform: true,
            total_sharded_weight_bytes: 1_400_000_000,
            step_sharded_weight_bytes: 1_400_000_000,
            total_sharded_state_bytes: 67_000_000,
            total_state_flops_per_row: 31 * 2 * 32 * 128 * 128,
        });
        let qwen4_kv = 12_187_440_032u64;
        // Sanity check weight scale matches reported ~31.58 GB.
        assert!(
            qwen4.resident_weight_bytes() > 30_000_000_000
                && qwen4.resident_weight_bytes() < 33_000_000_000,
            "qwen4 resident_weight_bytes={}",
            qwen4.resident_weight_bytes()
        );
        for p in 1..=4 {
            let plan = solve_for_p(p, &qwen4, qwen4_kv)
                .unwrap_or_else(|e| panic!("qwen4-35b-a3b:gguf:q6 must be feasible at P={p}: {e}"));
            if plan.is_streamed_experts() {
                assert!(
                    !plan.full_model_overlap_funded,
                    "streamed P={p} must never fund FullModelOverlap"
                );
            }
            if p == 2 {
                assert_eq!(
                    plan.active_devices,
                    vec![0, 1],
                    "qwen4 P=2 should use both GPUs (streamed EP or resident EP)"
                );
            }
            if p == 4 {
                assert_eq!(plan.active_devices, vec![0, 1, 2, 3]);
                assert!(
                    !plan.is_streamed_experts()
                        && plan
                            .resident_expert_placement()
                            .is_some_and(ExpertPlacement::is_expert_owned),
                    "qwen4 P=4 fits resident ExpertOwned on 4x 21 GiB GPUs: ownership={:?}",
                    plan.expert_ownership
                );
            }
        }

        // 2. qwen3.8-flash-next:gguf:q2 (~46.52 GB resident weights, 4.19 GB KV, kv_heads=2).
        let mut qwen38 = ModelGeometry::dense(2560, 0, 2, 24, 48, 248_320, 0.376, 256);
        qwen38.set_uniform_head_dim(NonZeroU64::new(256).unwrap());
        let mut qwen38_moe = MoeGeometry::resident(512, 10, 2560, 640, qwen38.weight_bytes_per_elem);
        qwen38_moe.residency = MoeResidencyMode::ResidentOrStreamed;
        qwen38_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        qwen38.moe = MoeArch::Routed(qwen38_moe);
        qwen38.moe_shared_intermediate = 640;
        qwen38.mixer = MixerArch::HybridRecurrent(RecurrentGeometry {
            layers: 36,
            key_heads: 16,
            value_heads: 48,
            width: 128,
            tiled: false,
            uniform: true,
            total_sharded_weight_bytes: 1_200_000_000,
            step_sharded_weight_bytes: 1_200_000_000,
            total_sharded_state_bytes: 115_000_000,
            total_state_flops_per_row: 36 * 2 * 48 * 128 * 128,
        });
        let qwen38_kv = 4_194_841_552u64;
        assert!(
            qwen38.resident_weight_bytes() > 45_000_000_000
                && qwen38.resident_weight_bytes() < 48_000_000_000,
            "qwen38 resident_weight_bytes={}",
            qwen38.resident_weight_bytes()
        );
        // Resident-only (PlanForm::Whole) must still fail on P=2 because 46.5 + 4.2 > 42 GiB.
        let mut qwen38_whole_only = qwen38.clone();
        qwen38_whole_only.moe.as_mut().unwrap().residency = MoeResidencyMode::ResidentOnly;
        assert!(
            matches!(
                solve_for_p(2, &qwen38_whole_only, qwen38_kv),
                Err(PlacementError::Infeasible { .. })
            ),
            "resident-only qwen3.8-flash-next:gguf:q2 must remain infeasible on 2x 21 GiB GPUs"
        );
        let qwen38_p1 = solve_for_p(1, &qwen38, qwen38_kv).expect("qwen38 P=1 must fit streamed");
        assert!(qwen38_p1.is_streamed_experts());
        assert_eq!(qwen38_p1.active_devices, vec![0]);

        let qwen38_p2 = solve_for_p(2, &qwen38, qwen38_kv).expect("qwen38 P=2 must fit streamed");
        assert!(qwen38_p2.is_streamed_experts());
        assert_eq!(qwen38_p2.active_devices, vec![0, 1]);
        assert!(
            qwen38_p2.break_even.compared().unwrap().multi_gpu_decode_seconds
                < qwen38_p1.break_even.compared().unwrap().single_gpu_decode_seconds,
            "P=2 streamed EP must beat P=1 streamed decode via 2x Tier-0 VRAM cache"
        );

        let qwen38_p3 = solve_for_p(3, &qwen38, qwen38_kv).expect("qwen38 P=3 must fit resident");
        assert!(!qwen38_p3.is_streamed_experts());
        assert!(qwen38_p3.resident_expert_placement().unwrap().is_expert_owned());
        assert_eq!(qwen38_p3.active_devices, vec![0, 1, 2]);

        let qwen38_p4 = solve_for_p(4, &qwen38, qwen38_kv).expect("qwen38 P=4 must fit resident");
        assert!(!qwen38_p4.is_streamed_experts());
        assert!(qwen38_p4.resident_expert_placement().unwrap().is_expert_owned());
        assert_eq!(qwen38_p4.active_devices, vec![0, 1, 2, 3]);

        // 3. deepseek-v4.1-flash:gguf:iq2-xxs (~140 GB weights + 4 GB KV): exceeds even 4x 24 GB
        //    resident, so P=1..=4 all succeed streamed with monotonically improving decode time.
        let mut ds = ModelGeometry::dense(7168, 0, 8, 64, 61, 129_280, 0.28, 256);
        ds.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
        let mut ds_moe = MoeGeometry::resident(256, 8, 7168, 2048, ds.weight_bytes_per_elem);
        ds_moe.residency = MoeResidencyMode::ResidentOrStreamed;
        ds_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        ds.moe = MoeArch::Routed(ds_moe);
        ds.moe_shared_intermediate = 2048;
        let ds_kv = 4 * GIB;
        assert!(ds.resident_weight_bytes() > 130_000_000_000);
        let mut prev_decode_s = f64::INFINITY;
        for p in 1..=4 {
            let plan = solve_for_p(p, &ds, ds_kv)
                .unwrap_or_else(|e| panic!("deepseek-v4.1-flash must be feasible at P={p}: {e}"));
            assert!(plan.is_streamed_experts(), "deepseek at P={p} must stream");
            assert_eq!(plan.active_devices.len(), p, "deepseek must utilize all P={p} GPUs");
            let dec_s = if p == 1 {
                plan.break_even.compared().unwrap().single_gpu_decode_seconds
            } else {
                plan.break_even.compared().unwrap().multi_gpu_decode_seconds
            };
            assert!(
                dec_s < prev_decode_s,
                "deepseek streamed decode must strictly improve with P: P={p} dec_s={dec_s} >= prev={prev_decode_s}"
            );
            prev_decode_s = dec_s;
        }

        // 4. Hybrid dense+MoE (`dense_ffn_layers = 3` out of 78 layers) must NOT charge
        //    78 dense FFN layers when streamed.
        let mut hybrid = ModelGeometry::dense(5120, 12288, 8, 40, 78, 151_936, 0.5, 256);
        hybrid.set_dense_ffn_layers(3);
        let mut hybrid_moe = MoeGeometry::resident(128, 8, 5120, 1536, hybrid.weight_bytes_per_elem);
        hybrid_moe.residency = MoeResidencyMode::ResidentOrStreamed;
        hybrid_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        hybrid.moe = MoeArch::Routed(hybrid_moe);
        let hybrid_p2 = solve_for_p(2, &hybrid, 2 * GIB)
            .expect("hybrid dense+MoE with 3 leading dense layers must fit streamed on 2x 21 GiB");
        assert!(hybrid_p2.is_streamed_experts());
        assert!(
            hybrid_p2.device_weight_bytes[0] < 4 * GIB,
            "hybrid streamed non-routed mandatory bytes must charge 3 dense layers, not 78: got {}",
            hybrid_p2.device_weight_bytes[0]
        );
    }

    fn four_gpu_links(kind: InterconnectKind) -> BTreeMap<Vec<usize>, LinkCurve> {
        let curve_for = |p: usize| -> LinkCurve {
            let pf = p as f64;
            let ring_eff = pf / (2.0 * (pf - 1.0));
            match kind {
                InterconnectKind::NvLink => LinkCurve::single_regime(
                    InterconnectKind::NvLink,
                    4e-6 * (1.0 + 0.5 * (pf - 2.0)),
                    200e9 * ring_eff,
                    8e-6 * (1.0 + 0.25 * (pf - 2.0)),
                ),
                InterconnectKind::PcieP2p => LinkCurve::two_regime(
                    InterconnectKind::PcieP2p,
                    LINK_REGIME_CROSSOVER_BYTES,
                    LinkRegime::new(14e-6 * (pf - 1.0), 20e9 * ring_eff),
                    LinkRegime::new(18e-6 * (pf - 1.0), 24e9 * ring_eff),
                    15e-6 * (pf / 2.0),
                ),
                InterconnectKind::HostStaged => LinkCurve::two_regime(
                    InterconnectKind::HostStaged,
                    LINK_REGIME_CROSSOVER_BYTES,
                    LinkRegime::new(20e-6 * (pf - 1.0), 12e9 * (2.0 / pf)),
                    LinkRegime::new(24e-6 * (pf - 1.0), 14e9 * (2.0 / pf)),
                    18e-6 * (pf / 2.0),
                ),
            }
        };
        let mut links = BTreeMap::new();
        for group in [
            vec![0, 1],
            vec![0, 2],
            vec![0, 3],
            vec![1, 2],
            vec![1, 3],
            vec![2, 3],
            vec![0, 1, 2],
            vec![0, 1, 3],
            vec![0, 2, 3],
            vec![1, 2, 3],
            vec![0, 1, 2, 3],
        ] {
            let p = group.len();
            links.insert(group, curve_for(p));
        }
        links
    }

    /// BUG-049 (Half A): Small dense models (e.g. Qwen3.5-4B ~3.7 GB) on 4x24 GiB
    /// PCIe GPUs MUST select P=1 (single GPU), never over-sharding across all 4
    /// PCIe GPUs via phantom 0-AllReduce replicated prefill.
    #[test]
    fn automesh_4x_24gb_pcie_small_dense_4b_selects_single_gpu() {
        let devs = vec![rtx_3090(24), rtx_3090(24), rtx_3090(24), rtx_3090(24)];

        // Qwen3.5-4B hybrid geometry (~3.67 GB total, 32 layers: 24 GatedDelta + 8 Attn, tied embeddings).
        let mut qwen4b = ModelGeometry::dense(2560, 9216, 4, 16, 32, 248_320, 0.90, 256);
        qwen4b.set_uniform_head_dim(NonZeroU64::new(256).unwrap());
        qwen4b.tied_embeddings = true;
        qwen4b.mixer = MixerArch::HybridRecurrent(RecurrentGeometry {
            layers: 24,
            key_heads: 16,
            value_heads: 32,
            width: 128,
            tiled: true,
            uniform: true,
            total_sharded_weight_bytes: 24 * 32 * 1024 * 1024,
            step_sharded_weight_bytes: 24 * 32 * 1024 * 1024,
            total_sharded_state_bytes: 24 * 2 * 1024 * 1024,
            total_state_flops_per_row: 24 * 2 * 32 * 128 * 128,
        });

        let plan_host = solve_placement(&PlacementInput {
            devices: devs.clone(),
            group_links: four_gpu_links(InterconnectKind::HostStaged),
            model: qwen4b.clone(),
            target_kv_budget_bytes: 512 * 1024 * 1024,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("qwen3.5-4b on 4x3090 HostStaged should succeed");
        assert!(
            plan_host.is_single_device(),
            "qwen3.5-4b (~3.7 GB) on 4x24GB PCIe HostStaged MUST select P=1, got active={:?}",
            plan_host.active_devices
        );
        assert_eq!(plan_host.active_devices, vec![0]);

        // Even on pure dense 4B (~2.1 GB Q4_K, tied embeddings), HostStaged P=4 must never win;
        // and P=1 wins cleanly when decode & prefill collectives outweigh sharding gain.
        let mut pure_4b = ModelGeometry::dense(2560, 9216, 4, 16, 32, 248_320, 0.5625, 256);
        pure_4b.set_uniform_head_dim(NonZeroU64::new(256).unwrap());
        pure_4b.tied_embeddings = true;
        let plan_pure = solve_placement(&PlacementInput {
            devices: devs.clone(),
            group_links: four_gpu_links(InterconnectKind::HostStaged),
            model: pure_4b,
            target_kv_budget_bytes: 512 * 1024 * 1024,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("pure 4B on 4x3090 HostStaged should succeed");
        assert!(
            plan_pure.is_single_device(),
            "pure 4B on 4x24GB HostStaged must select P=1, got active={:?}",
            plan_pure.active_devices
        );

        // Contrast: on 4x NVLink (200 GB/s, 4 us), multi-GPU genuinely beats P=1.
        let plan_nvlink = solve_placement(&PlacementInput {
            devices: devs,
            group_links: four_gpu_links(InterconnectKind::NvLink),
            model: qwen4b,
            target_kv_budget_bytes: 512 * 1024 * 1024,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("qwen3.5-4b on 4x NVLink should succeed");
        assert!(
            plan_nvlink.active_devices.len() >= 2,
            "qwen3.5-4b on 4x NVLink should utilize multi-GPU, got {:?}",
            plan_nvlink.active_devices
        );
    }

    /// BUG-049: Medium dense model (Qwen3.8-27B ~18.5 GB) on 4x24 GiB PCIe
    /// evaluates P=1..4 subsets and picks the economically optimal subset (not
    /// blindly forcing P=4 when 4-GPU PCIe latency degrades decode).
    #[test]
    fn automesh_4x_24gb_pcie_medium_dense_27b_selects_economical_subset() {
        let devs = vec![rtx_3090(24), rtx_3090(24), rtx_3090(24), rtx_3090(24)];
        let mut qwen27b = ModelGeometry::dense(5120, 17408, 4, 24, 64, 248_320, 0.5625, 256);
        qwen27b.set_uniform_head_dim(NonZeroU64::new(256).unwrap());
        qwen27b.mixer = MixerArch::HybridRecurrent(RecurrentGeometry {
            layers: 48,
            key_heads: 16,
            value_heads: 64,
            width: 128,
            tiled: true,
            uniform: true,
            total_sharded_weight_bytes: 48 * 60 * 1024 * 1024,
            step_sharded_weight_bytes: 48 * 60 * 1024 * 1024,
            total_sharded_state_bytes: 48 * 3 * 1024 * 1024,
            total_state_flops_per_row: 48 * 2 * 64 * 128 * 128,
        });

        let plan_pcie = solve_placement(&PlacementInput {
            devices: devs.clone(),
            group_links: four_gpu_links(InterconnectKind::HostStaged),
            model: qwen27b.clone(),
            target_kv_budget_bytes: 4 * GIB,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("qwen3.8-27b on 4x3090 HostStaged should succeed");
        assert!(
            (2..=3).contains(&plan_pcie.active_devices.len()),
            "qwen3.8-27b on 4x24GB PCIe HostStaged should pick P=2 or P=3 (not over-sharded P=4), got {:?}",
            plan_pcie.active_devices
        );

        let plan_nvlink = solve_placement(&PlacementInput {
            devices: devs,
            group_links: four_gpu_links(InterconnectKind::NvLink),
            model: qwen27b,
            target_kv_budget_bytes: 4 * GIB,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("qwen3.8-27b on 4x NVLink should succeed");
        assert_eq!(
            plan_nvlink.active_devices.len(),
            4,
            "qwen3.8-27b on 4x NVLink should scale to P=4"
        );
    }

    /// BUG-049 (Half B): Large MoEs on 4x24 GiB (96 GiB pooled VRAM) MUST pool
    /// all 4 GPUs:
    /// - 67.3 GB & 84.5 GB MoE (qwen3.8-flash-next q2/iq3) -> P=4 ExpertOwned Resident
    /// - 103 GB & 250 GB MoE (glm-5.3-flash / deepseek-v4.1-flash, streamed) -> P=4 Streamed
    /// - Tiny streamed MoE fitting completely in 1 GPU's spare VRAM -> P=1 (no artificial bias)
    #[test]
    fn automesh_4x_24gb_pcie_large_moe_pools_resident_and_streamed_vram() {
        let devs = vec![rtx_3090(24), rtx_3090(24), rtx_3090(24), rtx_3090(24)];
        let links = four_gpu_links(InterconnectKind::HostStaged);

        // 1. qwen3.8-flash-next:q2 (~67.3 GB, 48 layers, H=2560, 512 experts, top_k=10)
        //    With realistic 22 GiB net VRAM per 24 GiB GPU after runtime overhead,
        //    67.3 GB + 2 GiB KV exceeds 3x22 GiB -> pools all 4 GPUs as ExpertOwned Resident!
        let devs_net = vec![rtx_3090(22), rtx_3090(22), rtx_3090(22), rtx_3090(22)];
        let mut qwen_q2 = ModelGeometry::dense(2560, 0, 2, 24, 48, 248_320, 0.34, 256);
        qwen_q2.set_uniform_head_dim(NonZeroU64::new(256).unwrap());
        qwen_q2.moe = MoeArch::Routed(MoeGeometry::resident(
            512,
            10,
            2560,
            1024,
            qwen_q2.weight_bytes_per_elem,
        ));
        qwen_q2.moe_shared_intermediate = 1024;
        assert!(
            qwen_q2.resident_weight_bytes() > 55 * GIB && qwen_q2.resident_weight_bytes() < 75 * GIB,
            "unexpected qwen_q2 size: {}",
            qwen_q2.resident_weight_bytes()
        );
        let plan_q2 = solve_placement(&PlacementInput {
            devices: devs_net.clone(),
            group_links: links.clone(),
            model: qwen_q2,
            target_kv_budget_bytes: 2 * GIB,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("67 GB MoE must fit resident across 4x24GB GPUs");
        assert!(
            plan_q2.active_devices.len() >= 3,
            "67 GB MoE must pool multi-GPU VRAM (P=3 or P=4), got {:?}",
            plan_q2.active_devices
        );
        assert!(
            plan_q2
                .resident_expert_placement()
                .is_some_and(ExpertPlacement::is_expert_owned),
            "67 GB MoE must use ExpertOwned across pooled GPUs, got {:?}",
            plan_q2.expert_ownership
        );

        // 2. qwen3.8-flash-next:iq3 (~84.5 GB) -> P=4 ExpertOwned Resident
        let mut qwen_iq3 = ModelGeometry::dense(2560, 0, 2, 24, 48, 248_320, 0.43, 256);
        qwen_iq3.set_uniform_head_dim(NonZeroU64::new(256).unwrap());
        qwen_iq3.moe = MoeArch::Routed(MoeGeometry::resident(
            512,
            10,
            2560,
            1024,
            qwen_iq3.weight_bytes_per_elem,
        ));
        qwen_iq3.moe_shared_intermediate = 1024;
        let plan_iq3 = solve_placement(&PlacementInput {
            devices: devs.clone(),
            group_links: links.clone(),
            model: qwen_iq3,
            target_kv_budget_bytes: 2 * GIB,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("84.5 GB MoE must fit resident across 4x24GB GPUs");
        assert_eq!(plan_iq3.active_devices.len(), 4);
        assert!(plan_iq3.resident_expert_placement().unwrap().is_expert_owned());

        // 3. glm-5.3-flash:iq2 (~103 GB > 96 GiB) -> StreamedOnly pools all 4 GPUs!
        let mut glm_iq2 = ModelGeometry::dense(4096, 0, 1, 64, 45, 154_880, 0.35, 256);
        glm_iq2.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
        let mut glm_moe = MoeGeometry::resident(288, 8, 4096, 1536, glm_iq2.weight_bytes_per_elem);
        glm_moe.residency = MoeResidencyMode::StreamedOnly;
        glm_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        glm_iq2.moe = MoeArch::Routed(glm_moe);
        glm_iq2.moe_shared_intermediate = 1536;
        let plan_glm = solve_placement(&PlacementInput {
            devices: devs.clone(),
            group_links: links.clone(),
            model: glm_iq2,
            target_kv_budget_bytes: 2 * GIB,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("103 GB streamed MoE must succeed across 4x24GB GPUs");
        assert_eq!(
            plan_glm.active_devices.len(),
            4,
            "103 GB streamed MoE must pool all 4 GPUs' VRAM instead of 1-GPU streamed, got {:?}",
            plan_glm.active_devices
        );
        assert!(plan_glm.break_even.compared().unwrap().prefer_multi_gpu_decode);

        // 4. deepseek-v4.1-flash:iq2-xxs (~250 GB > 96 GiB) -> StreamedOnly pools all 4 GPUs!
        let mut ds_iq2 = ModelGeometry::dense(5120, 0, 1, 64, 40, 129_280, 0.28, 256);
        ds_iq2.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
        let mut ds_moe = MoeGeometry::resident(384, 8, 5120, 3584, ds_iq2.weight_bytes_per_elem);
        ds_moe.residency = MoeResidencyMode::StreamedOnly;
        ds_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        ds_iq2.moe = MoeArch::Routed(ds_moe);
        ds_iq2.moe_shared_intermediate = 2048;
        let plan_ds = solve_placement(&PlacementInput {
            devices: devs.clone(),
            group_links: links.clone(),
            model: ds_iq2,
            target_kv_budget_bytes: 2 * GIB,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("250 GB streamed MoE must succeed across 4x24GB GPUs");
        assert_eq!(
            plan_ds.active_devices.len(),
            4,
            "250 GB streamed MoE must pool all 4 GPUs' VRAM instead of 1-GPU streamed, got {:?}",
            plan_ds.active_devices
        );
        assert!(plan_ds.break_even.compared().unwrap().prefer_multi_gpu_decode);

        // 5. Small streamed MoE whose routed experts (~4 GiB) already fit 100% in 1 GPU's
        //    spare VRAM must NOT be artificially forced onto 4 PCIe GPUs.
        let mut tiny_streamed = ModelGeometry::dense(2048, 0, 2, 16, 24, 65_536, 0.5625, 256);
        tiny_streamed.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
        tiny_streamed.tied_embeddings = true;
        let mut tiny_moe = MoeGeometry::resident(32, 4, 2048, 512, tiny_streamed.weight_bytes_per_elem);
        tiny_moe.residency = MoeResidencyMode::StreamedOnly;
        tiny_moe.streamed_transfer = StreamedTransferRate::measured(16e9);
        tiny_streamed.moe = MoeArch::Routed(tiny_moe);
        let plan_tiny = solve_placement(&PlacementInput {
            devices: devs,
            group_links: links,
            model: tiny_streamed,
            target_kv_budget_bytes: 512 * 1024 * 1024,
            workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
        })
        .expect("small streamed MoE should succeed");
        assert!(
            plan_tiny.is_single_device(),
            "small streamed MoE fitting in 1 GPU's spare VRAM should pick P=1, got {:?}",
            plan_tiny.active_devices
        );
    }

    #[test]
    fn looped_core_inkling2_mini_vram_deduplicates_physical_layers_while_preserving_logical_compute()
    {
        // Exact Inkling-2-Mini-NVFP4 geometry:
        // 48 logical block visits (6 prelude + 12 looped core x 3 + 6 coda)
        // executing 24 unique physical layers, 128 routed experts (top-8),
        // H=2304, F_exp=1152, Q=24, KV=8, D=128, V=201024, bpe=0.721059.
        let bpe = 0.721059;
        let mut unrolled = ModelGeometry::dense(2304, 0, 8, 24, 48, 201_024, bpe, 256);
        unrolled.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
        unrolled.moe = MoeArch::Routed(MoeGeometry::resident(
            128,
            8,
            2304,
            1152,
            unrolled.weight_bytes_per_elem,
        ));

        let mut looped = unrolled.clone();
        looped.physical_weight_layers = PhysicalWeightLayers {
            attention: 24,
            ffn: 0,
            moe_routed: 24,
            moe_shared: 0,
        };

        // Unrolled (buggy) geometry inflates weights to ~36.6 GB; looped physical
        // geometry truthfully reports ~18.6 GB (~half).
        let unrolled_bytes = unrolled.resident_weight_bytes();
        let looped_bytes = looped.resident_weight_bytes();
        assert!(
            unrolled_bytes > 35_000_000_000 && unrolled_bytes < 38_000_000_000,
            "expected unrolled 48-layer weights ~36.6 GB, got {unrolled_bytes}"
        );
        assert!(
            looped_bytes > 18_000_000_000 && looped_bytes < 20_000_000_000,
            "expected looped 24-physical-layer weights ~18.6 GB, got {looped_bytes}"
        );

        // Compute FLOPs, HBM per-step reads, and AllReduces must still reflect
        // all 48 logical block visits identically to the unrolled 48-layer graph.
        assert_eq!(looped.total_allreduces(), 96);
        assert_eq!(looped.total_allreduces(), unrolled.total_allreduces());
        assert!(
            (looped.total_row_flops() - unrolled.total_row_flops()).abs() < 1e-3,
            "logical FLOPs must not shrink when physical weights are deduplicated"
        );
        assert_eq!(looped.step_work(512), unrolled.step_work(512));

        // 2x RTX 5090 (each ~29 GiB usable VRAM after MemoryBudget reserve) with
        // Inkling-2-Mini's 27.26 GB KV budget across all 48 logical visits:
        // - Unrolled 36.6 GB (~18.47 GB/rank) + 27.26 GB KV (~13.63 GB/rank) = 32.10 GB > 29 GiB (infeasible).
        // - Looped 18.6 GB (~9.48 GB/rank) + 27.26 GB KV (~13.63 GB/rank) = 23.11 GB <= 29 GiB (feasible!).
        let gpu = DeviceCapability::measured(1.79e12, 209e12, 29 * GIB, 12e-6);
        let kv_budget = 27_263_510_528u64;

        let err = solve_placement(&PlacementInput::two_device(
            [gpu.clone(), gpu.clone()],
            host_staged_link(),
            unrolled,
            kv_budget,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect_err("unrolled 36.6 GB weights + 27.26 GB KV must overflow 2x RTX 5090");
        assert!(matches!(err, PlacementError::Infeasible { .. }));

        let plan = solve_placement(&PlacementInput::two_device(
            [gpu.clone(), gpu],
            host_staged_link(),
            looped.clone(),
            kv_budget,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("looped 18.6 GB physical weights + 27.26 GB KV must fit on 2x RTX 5090");
        assert_eq!(plan.active_devices, vec![0, 1]);
        assert!(plan.resident_expert_placement().unwrap().is_expert_owned());
        let sum_rank_weights: u64 = plan.device_weight_bytes.iter().copied().sum();
        let expected_sum = looped.resident_weight_bytes() + looped.embed_bytes();
        assert!(
            sum_rank_weights.abs_diff(expected_sum) <= 4,
            "per-rank weights ({sum_rank_weights}) must match deduplicated physical weights + replicated embed ({expected_sum})"
        );
        assert_eq!(
            plan.device_kv_bytes.iter().copied().sum::<u64>(),
            kv_budget,
            "full 48-visit KV budget must be preserved across active ranks"
        );
    }

    #[test]
    fn looped_dense_and_non_looped_uniform_parity() {
        // 1. Non-looped uniform parity: ModelGeometry::dense initializes
        //    PhysicalWeightLayers::uniform(layers) identically.
        let base = ModelGeometry::dense(4096, 14336, 8, 32, 32, 128_256, 0.5625, 256);
        let mut explicit = base.clone();
        explicit.physical_weight_layers = PhysicalWeightLayers::uniform(32);
        assert_eq!(base.resident_weight_bytes(), explicit.resident_weight_bytes());
        assert_eq!(base.step_work(512), explicit.step_work(512));
        let p_base = solve_placement(&PlacementInput::two_device(
            [rtx_5090(24), rtx_3090(24)],
            host_staged_link(),
            base,
            2 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .unwrap();
        let p_explicit = solve_placement(&PlacementInput::two_device(
            [rtx_5090(24), rtx_3090(24)],
            host_staged_link(),
            explicit,
            2 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .unwrap();
        assert_eq!(p_base, p_explicit);

        // 2. Looped dense model (48 logical visits, 24 physical layers):
        //    VRAM drops by ~2x while step_work, FLOPs, and AllReduces stay at 48 visits.
        let dense_unrolled = ModelGeometry::dense(4096, 14336, 8, 32, 48, 128_256, 1.0, 256);
        let mut dense_looped = dense_unrolled.clone();
        dense_looped.physical_weight_layers = PhysicalWeightLayers::uniform(24);
        assert_eq!(dense_looped.total_ffn_bytes() * 2, dense_unrolled.total_ffn_bytes());
        assert_eq!(
            dense_looped.total_attention_bytes() * 2,
            dense_unrolled.total_attention_bytes()
        );
        assert_eq!(dense_looped.step_work(512), dense_unrolled.step_work(512));
        assert_eq!(dense_looped.total_allreduces(), dense_unrolled.total_allreduces());
        assert_eq!(dense_looped.total_row_flops(), dense_unrolled.total_row_flops());

        // Single 16 GiB GPU fits 24-physical-layer dense weights (~10.5 GiB) + 2 GiB KV,
        // whereas 48 unrolled layers (~21 GiB) + 2 GiB KV cannot fit.
        let plan_single = solve_placement(&PlacementInput::single_device(
            rtx_5090(16),
            dense_looped.clone(),
            2 * GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("looped dense model must fit in 16 GiB via 24 physical weight layers");
        assert_eq!(plan_single.device_weight_bytes[0], dense_looped.resident_weight_bytes());
    }

    /// Exhaustive odd and non-divisor `P = 2..=8` audit across all attention
    /// geometry families (Qwen4, Qwen3.5/3.8, Qwen2.5/3, DeepSeek4.1/GLM5Next,
    /// Gemma4 heterogeneous KV, Inkling2, Ergo): proves every rank has valid
    /// `q_heads % kv_heads == 0`, exact Q-to-KV head mapping equivalence with
    /// unsharded GQA, and full `k_align` / `BASE_N_ALIGN` compliance.
    #[test]
    fn odd_and_non_divisor_p_attention_geometry_matrix() {
        use std::collections::BTreeMap;

        let make_input = |p: usize, model: ModelGeometry| {
            let devices = vec![rtx_3090(24); p];
            let mut group_links = BTreeMap::new();
            for mask in 1usize..(1usize << p) {
                let subset: Vec<usize> = (0..p).filter(|&i| (mask & (1 << i)) != 0).collect();
                if subset.len() >= 2 {
                    group_links.insert(subset, host_staged_link());
                }
            }
            PlacementInput {
                devices,
                group_links,
                model,
                target_kv_budget_bytes: 2 * GIB,
                workload: WorkloadPrior::request(2048, 1).uniform_scenario(),
            }
        };

        let verify_exact_gqa = |name: &str,
                                p: usize,
                                model: &ModelGeometry,
                                attn: &AttentionPlacement| {
            let layers = model.effective_attention_layers();
            validate_attention_head_partition(
                layers,
                &attn.q_head_ranges,
                &attn.kv_head_ranges,
                attn.kv_replicated,
                p,
                model.k_align,
            )
            .unwrap_or_else(|e| panic!("{name} P={p}: invalid attention partition: {e}"));

            let all_replicated = attn.kv_replicated
                && attn
                    .q_head_ranges
                    .iter()
                    .all(|r| r.start == 0 && r.end == model.q_heads);
            if all_replicated {
                return;
            }
            for (l_idx, layer) in layers.iter().enumerate() {
                let global_g = layer.q_heads / layer.kv_heads;
                let mut seen_q = vec![false; layer.q_heads as usize];
                for r in 0..p {
                    let qr = attn.q_head_ranges[r];
                    let kvr = expected_attention_kv_range(layer.q_heads, layer.kv_heads, qr)
                        .unwrap_or_else(|e| panic!("{name} P={p} rank={r} layer={l_idx}: {e}"));
                    assert_eq!(
                        qr.len() % kvr.len(),
                        0,
                        "{name} P={p} rank={r} layer={l_idx}: local q {} not multiple of kv {}",
                        qr.len(),
                        kvr.len()
                    );
                    let local_g = qr.len() / kvr.len();
                    for j in 0..qr.len() {
                        let global_q = qr.start + j;
                        assert!(
                            !seen_q[global_q as usize],
                            "{name} P={p} layer={l_idx}: duplicate Q head {global_q}"
                        );
                        seen_q[global_q as usize] = true;
                        let expected_global_kv = global_q / global_g;
                        let actual_global_kv = kvr.start + j / local_g;
                        assert_eq!(
                            actual_global_kv, expected_global_kv,
                            "{name} P={p} rank={r} layer={l_idx} Q={global_q}: local KV {actual_global_kv} != global KV {expected_global_kv}"
                        );
                    }
                }
                assert!(
                    seen_q.iter().all(|&s| s),
                    "{name} P={p} layer={l_idx}: uncovered Q heads"
                );
            }
        };

        // 1. Qwen4-35B-A3B (16 Q, 2 KV, head_dim=256, interleaved gate, 256 experts, GatedDelta 16/32)
        let mut qwen4 = ModelGeometry::dense(2048, 0, 2, 16, 40, 248_320, 0.75, 256);
        qwen4.head_dim = NonZeroU64::new(256).unwrap();
        qwen4.moe = MoeArch::Routed(MoeGeometry::resident(
            256,
            8,
            2048,
            512,
            qwen4.weight_bytes_per_elem,
        ));
        qwen4.moe_shared_intermediate = 512;
        qwen4.attention_layers = AttentionLayers::try_new(vec![AttentionLayerGeometry {
            q_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            query_row_stride: 512,
            query_keys_absorbed: false,
            output_projection: AttentionOutputProjection::Full,
        }])
        .unwrap();
        qwen4.mixer = MixerArch::HybridRecurrent(RecurrentGeometry {
            layers: 30,
            key_heads: 16,
            value_heads: 32,
            width: 128,
            tiled: false,
            uniform: true,
            total_sharded_weight_bytes: 2 << 30,
            step_sharded_weight_bytes: 2 << 30,
            total_sharded_state_bytes: 256 << 20,
            total_state_flops_per_row: 30 * 2 * 32 * 128 * 128,
        });

        // 2. Qwen3.5 / Qwen3.8 (16 Q, 2 KV, head_dim=128, k_align=256 -> q_unit=2)
        let mut qwen35 = ModelGeometry::dense(2048, 0, 2, 16, 40, 248_320, 0.75, 256);
        qwen35.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
        qwen35.moe = MoeArch::Routed(MoeGeometry::resident(
            128,
            8,
            2048,
            512,
            qwen35.weight_bytes_per_elem,
        ));
        qwen35.moe_shared_intermediate = 512;

        // 3. Qwen2.5-32B / Qwen3-32B (40 Q, 8 KV, head_dim=128, G=5 odd, k_align=256 -> q_unit=2)
        let qwen32b = ModelGeometry::dense(5120, 24576, 8, 40, 56, 151_936, 0.65, 256);

        // 4. DeepSeek 4.1 / GLM5Next MLA (64 Q, 1 KV, hd=512, absorbed query_width=192, GroupedLowRank 4x256)
        let mut deepseek = ModelGeometry::dense(4096, 0, 1, 64, 32, 129_280, 0.65, 256);
        deepseek.head_dim = NonZeroU64::new(512).unwrap();
        deepseek.moe = MoeArch::Routed(MoeGeometry::resident(
            64,
            6,
            4096,
            1024,
            deepseek.weight_bytes_per_elem,
        ));
        deepseek.moe_shared_intermediate = 1024;
        deepseek.attention_layers = AttentionLayers::try_new(vec![AttentionLayerGeometry {
            q_heads: 64,
            kv_heads: 1,
            head_dim: 512,
            query_row_stride: 192,
            query_keys_absorbed: true,
            output_projection: AttentionOutputProjection::GroupedLowRank {
                groups: NonZeroU64::new(4).unwrap(),
                rank: NonZeroU64::new(256).unwrap(),
            },
        }])
        .unwrap();

        // 5. Gemma 4 heterogeneous KV (SWA 16/8 hd=256 + Global 16/2 hd=512)
        let mut gemma4_kv2 = ModelGeometry::dense(3072, 12288, 8, 16, 48, 262_144, 0.75, 256);
        gemma4_kv2.head_dim = NonZeroU64::new(256).unwrap();
        let gemma4_layers = vec![
            AttentionLayerGeometry {
                q_heads: 16,
                kv_heads: 8,
                head_dim: 256,
                query_row_stride: 256,
                query_keys_absorbed: false,
                output_projection: AttentionOutputProjection::Full,
            },
            AttentionLayerGeometry {
                q_heads: 16,
                kv_heads: 2,
                head_dim: 512,
                query_row_stride: 512,
                query_keys_absorbed: false,
                output_projection: AttentionOutputProjection::Full,
            },
        ];
        gemma4_kv2.attention_layers = AttentionLayers::try_new(gemma4_layers.clone()).unwrap();

        // 6. Gemma 4 heterogeneous KV (SWA 16/8 hd=256 + Global 16/1 hd=512)
        let mut gemma4_kv1 = gemma4_kv2.clone();
        let mut gemma4_kv1_layers = gemma4_layers;
        gemma4_kv1_layers[1].kv_heads = 1;
        gemma4_kv1.attention_layers = AttentionLayers::try_new(gemma4_kv1_layers).unwrap();

        // 7. Inkling 2 (SWA 32/8 hd=128 + Global 32/8 hd=256)
        let mut inkling2 = ModelGeometry::dense(4096, 0, 8, 32, 48, 131_072, 0.65, 256);
        inkling2.head_dim = NonZeroU64::new(128).unwrap();
        inkling2.moe = MoeArch::Routed(MoeGeometry::resident(
            64,
            8,
            4096,
            1024,
            inkling2.weight_bytes_per_elem,
        ));
        inkling2.attention_layers = AttentionLayers::try_new(vec![
            AttentionLayerGeometry {
                q_heads: 32,
                kv_heads: 8,
                head_dim: 128,
                query_row_stride: 128,
                query_keys_absorbed: false,
                output_projection: AttentionOutputProjection::Full,
            },
            AttentionLayerGeometry {
                q_heads: 32,
                kv_heads: 8,
                head_dim: 256,
                query_row_stride: 256,
                query_keys_absorbed: false,
                output_projection: AttentionOutputProjection::Full,
            },
        ])
        .unwrap();

        // 8. Ergo (32 Q, 4 KV, head_dim=128)
        let ergo = ModelGeometry::dense(4096, 16384, 4, 32, 48, 131_072, 0.75, 256);

        let models = [
            ("Qwen4-35B-A3B", qwen4),
            ("Qwen3.5/3.8", qwen35),
            ("Qwen2.5/3-32B", qwen32b),
            ("DeepSeek4.1-MLA", deepseek),
            ("Gemma4-kv8+2", gemma4_kv2),
            ("Gemma4-kv8+1", gemma4_kv1),
            ("Inkling2", inkling2),
            ("Ergo", ergo),
        ];

        for (name, model) in &models {
            for p in 2..=8usize {
                let devs = vec![CalibratedDevice::new(936e9, 142e12, 24 * GIB, 10e-6); p];
                let dev_refs: Vec<&CalibratedDevice> = devs.iter().collect();
                let non_attn = vec![0u64; p];
                let (attn, _) = solve_attention(&dev_refs, model, 2 * GIB, &non_attn)
                    .unwrap_or_else(|| panic!("{name} P={p}: solve_attention returned None"));
                verify_exact_gqa(name, p, model, &attn);

                // Specifically assert Qwen4-35B-A3B P=3 and P=4 produce exact sharded splits
                // (not silently corrupted [4/2] on P=4 or crashing [5/2] on P=3).
                if *name == "Qwen4-35B-A3B" && p == 3 {
                    assert_eq!(
                        attn.q_head_ranges,
                        vec![
                            IndexRange::new(0, 5),
                            IndexRange::new(5, 11),
                            IndexRange::new(11, 16),
                        ]
                    );
                    assert_eq!(
                        attn.kv_head_ranges,
                        vec![
                            IndexRange::new(0, 1),
                            IndexRange::new(0, 2),
                            IndexRange::new(1, 2),
                        ]
                    );
                }
                if *name == "Qwen4-35B-A3B" && p == 4 {
                    assert_eq!(
                        attn.q_head_ranges,
                        vec![
                            IndexRange::new(0, 4),
                            IndexRange::new(4, 8),
                            IndexRange::new(8, 12),
                            IndexRange::new(12, 16),
                        ]
                    );
                    assert_eq!(
                        attn.kv_head_ranges,
                        vec![
                            IndexRange::new(0, 1),
                            IndexRange::new(0, 1),
                            IndexRange::new(1, 2),
                            IndexRange::new(1, 2),
                        ]
                    );
                }
                if *name == "DeepSeek4.1-MLA" && p >= 5 {
                    // Only 4 GroupedLowRank output groups exist -> P >= 5 cleanly replicates attention.
                    assert!(attn.kv_replicated);
                    assert!(attn
                        .q_head_ranges
                        .iter()
                        .all(|r| *r == IndexRange::new(0, 64)));
                }
            }
        }

        // Also run full `solve_placement` on Qwen4-35B-A3B across P=2,3,4 (exact 3090 repro!).
        let qwen4_model = &models[0].1;
        for p in [2usize, 3, 4] {
            let plan = solve_placement(&make_input(p, qwen4_model.clone()))
                .unwrap_or_else(|e| panic!("Qwen4-35B-A3B P={p} solve_placement failed: {e}"));
            let active_p = plan.active_devices.len();
            if active_p >= 2 {
                verify_exact_gqa(
                    "Qwen4-35B-A3B-full-placement",
                    active_p,
                    qwen4_model,
                    &plan.sublayers.attention,
                );
            }
        }
    }

    #[test]
    fn ergo_iq2_xxs_4x_rtx_a4500_streamed_moe_monotonic_placement() {
        const MIB: u64 = 1024 * 1024;
        // Issue #412 regression: 4x NVIDIA RTX A4500 (20 GB VRAM each = 80 GB total,
        // PCIe Gen4 P2P) + 256 GB host RAM running Ergo 1.1T IQ2_XXS (D=8192, L=64:
        // 1 dense + 63 MoE, E=1024, K=16, plain 2-matrix F_exp=2048 & S=2048) with
        // mixed-precision non-routed weights (~1.5 B/elem), replicated routers +
        // expert_output_norm (~2.5 GiB), and optional 6.48 GiB BF16 drafter on rank 0.
        let rtx_a4500 = DeviceCapability::measured(384e9, 47e12, 19_500 * MIB, 25e-6);

        let build_ergo_geom = |drafter_bytes: u64| -> ModelGeometry {
            let mut g = ModelGeometry::dense(8192, 32768, 8, 64, 64, 131_072, 1.5, 256);
            g.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
            g.set_dense_ffn_layers(1);
            g.ffn_gating = FfnGating::Plain;
            g.moe_shared_intermediate = 2048;
            g.moe_shared_gating = FfnGating::Plain;
            g.extra_replicated_weight_bytes = 2560 * MIB;
            g.rank0_auxiliary_weight_bytes = drafter_bytes;
            let mut moe = MoeGeometry::resident(
                1024,
                16,
                8192,
                2048,
                PositiveF64::try_new(0.28).unwrap(),
            );
            moe.expert_gating = FfnGating::Plain;
            moe.expert_intermediate = ExpertIntermediate::Explicit(NonZeroU64::new(2048).unwrap());
            moe.expert_bytes = 4_600_000;
            moe.residency = MoeResidencyMode::ResidentOrStreamed;
            moe.streamed_transfer = StreamedTransferRate::measured(12e9);
            moe.min_streamed_bank =
                MinStreamedBank::ExplicitBytes(NonZeroU64::new(2 * GIB).unwrap());
            g.moe = MoeArch::Routed(moe);
            g
        };

        let make_n_gpu_input = |n: usize, model: ModelGeometry| -> PlacementInput {
            let devices = vec![rtx_a4500.clone(); n];
            let mut group_links = BTreeMap::new();
            for k in 2..=n {
                group_links.insert((0..k).collect(), PCIE_P2P);
            }
            PlacementInput {
                devices,
                group_links,
                model,
                target_kv_budget_bytes: GIB,
                workload: WorkloadPrior::request(512, 4).uniform_scenario(),
            }
        };

        // 1. Without drafter: 1 GPU cannot fit (~27+ GiB > 19.5 GiB), while 4 GPUs fit
        //    cleanly in streamed multi-GPU mode with per-rank weights well under 19.5 GiB.
        let geom_no_draft = build_ergo_geom(0);
        assert!(
            solve_placement(&make_n_gpu_input(1, geom_no_draft.clone())).is_err(),
            "Ergo IQ2_XXS must not fit on a single 20 GB RTX A4500"
        );
        let plan_4_no_draft = solve_placement(&make_n_gpu_input(4, geom_no_draft))
            .expect("Ergo IQ2_XXS without drafter must fit across 4x RTX A4500 via streamed MoE");
        assert!(plan_4_no_draft.is_streamed_experts());
        assert!(
            plan_4_no_draft.active_devices.len() >= 2,
            "expected multi-GPU placement, got {:?}",
            plan_4_no_draft.active_devices
        );
        for (r, &w) in plan_4_no_draft.device_weight_bytes.iter().enumerate() {
            let kv = plan_4_no_draft.device_kv_bytes[r];
            assert!(
                w + kv <= rtx_a4500.vram_available_bytes(),
                "rank {r} weight({w}) + kv({kv}) exceeds RTX A4500 VRAM ({})",
                rtx_a4500.vram_available_bytes()
            );
        }

        // 2. With 6.48 GiB DSpark BF16 drafter on rank 0: 1 GPU cannot fit, while
        //    multi-GPU streamed EP searches `streamed_shared_owner` across ranks so
        //    the shared expert moves off heavy rank 0 onto a peer rank and fits cleanly.
        let drafter_bytes = 6_635 * MIB; // ~6.48 GiB
        let geom_with_draft = build_ergo_geom(drafter_bytes);
        assert!(
            solve_placement(&make_n_gpu_input(1, geom_with_draft.clone())).is_err(),
            "Ergo IQ2_XXS + DSpark must not fit on 1x RTX A4500"
        );
        let plan_4_draft = solve_placement(&make_n_gpu_input(4, geom_with_draft))
            .expect("Ergo IQ2_XXS + DSpark must fit across 4x RTX A4500 via streamed MoE");
        assert!(plan_4_draft.is_streamed_experts());
        assert_ne!(
            plan_4_draft.streamed_shared_owner(),
            SharedExpertOwner::Rank(0),
            "with a 6.48 GiB drafter on rank 0, streamed_shared_owner must move off rank 0"
        );
        assert!(
            plan_4_draft.active_devices.len() >= 2,
            "expected multi-GPU placement with drafter, got {:?}",
            plan_4_draft.active_devices
        );
        for (r, &w) in plan_4_draft.device_weight_bytes.iter().enumerate() {
            let kv = plan_4_draft.device_kv_bytes[r];
            assert!(
                w + kv <= rtx_a4500.vram_available_bytes(),
                "rank {r} with drafter weight({w}) + kv({kv}) exceeds RTX A4500 VRAM ({})",
                rtx_a4500.vram_available_bytes()
            );
        }
    }

    #[test]
    fn ergo_1_1t_iq2_xxs_real_dims_2x_and_4x_20gb_streamed_shared_owner_and_full_lm_head() {
        const MIB: u64 = 1024 * 1024;
        // Exact real dimensions of `magnitudedev/Ergo-GGUF` (`Ergo-IQ2_XXS` +
        // `Ergo-DSpark-BF16.gguf`) on 2x and 4x 20 GB GPUs (RTX A4500 / RTX 4000 Ada,
        // ~20.82 GB available minus ~2.3 GB banked device overhead = ~18.52 GB net):
        // D=8192, L=64 (1 dense F=32768 + 63 MoE), E=256, K=8, F_exp=4096,
        // S=8192 (plain 2-matrix, ~8.72 GB), vocab=262144 (~2.22 GB embed + 2.22 GB
        // untied lm_head), Q=64, KV=8, head_dim=128 (~9.97 GB attn), non-routed
        // ~1.03 B/elem (FP8 + E8M0), router/norms ~0.80 GB, bank floor ~2.4 GB.
        let net_vram = 18_520 * MIB;
        let gpu_20gb = DeviceCapability::measured(360e9, 47e12, net_vram, 25e-6);

        let build_real_ergo = |with_dspark: bool| -> ModelGeometry {
            let mut g = ModelGeometry::dense(8192, 32768, 8, 64, 64, 262_144, 1.03125, 256);
            g.set_uniform_head_dim(NonZeroU64::new(128).unwrap());
            g.set_dense_ffn_layers(1);
            g.ffn_gating = FfnGating::Plain;
            g.moe_shared_intermediate = 8192;
            g.moe_shared_gating = FfnGating::Plain;
            g.extra_replicated_weight_bytes = 803 * MIB;
            if with_dspark {
                // Q8_0 narrowed DSpark weights + unsharded rank-0 head_state + full Target::Output.
                g.rank0_auxiliary_weight_bytes = 3_200 * MIB;
                g.rank0_full_lm_head = true;
                g.rank0_unsharded_kv_bytes = 128 * MIB;
            }
            let mut moe = MoeGeometry::resident(
                256,
                8,
                8192,
                4096,
                PositiveF64::try_new(0.27).unwrap(),
            );
            moe.expert_gating = FfnGating::Plain;
            moe.expert_intermediate = ExpertIntermediate::Explicit(NonZeroU64::new(4096).unwrap());
            moe.expert_bytes = 17_300_000;
            moe.residency = MoeResidencyMode::ResidentOrStreamed;
            moe.streamed_transfer = StreamedTransferRate::measured(12e9);
            moe.min_streamed_bank =
                MinStreamedBank::ExplicitBytes(NonZeroU64::new(2_400 * MIB).unwrap());
            g.moe = MoeArch::Routed(moe);
            g
        };

        let make_input = |n: usize, model: ModelGeometry| -> PlacementInput {
            let devices = vec![gpu_20gb.clone(); n];
            let mut group_links = BTreeMap::new();
            for k in 2..=n {
                group_links.insert((0..k).collect(), PCIE_P2P);
            }
            PlacementInput {
                devices,
                group_links,
                model,
                target_kv_budget_bytes: 1_024 * MIB,
                workload: WorkloadPrior::request(512, 4).uniform_scenario(),
            }
        };

        // 1. 2x 20 GB without DSpark: accurate `min_streamed_bank` forces
        //    `solve_attention` to shift KV/Q heads off shared-owning rank 0 so both
        //    ranks fit with room for the streamed bank floor (preventing #412's
        //    21,309,475,780 > 20,824,129,536 failure).
        let plan_2_plain = solve_placement(&make_input(2, build_real_ergo(false)))
            .expect("real Ergo IQ2_XXS without drafter must fit on 2x 20 GB GPUs");
        assert!(plan_2_plain.is_streamed_experts());
        assert_eq!(plan_2_plain.active_devices.len(), 2);
        let shared_r = plan_2_plain
            .streamed_shared_owner()
            .rank()
            .expect("streamed shared owner");
        let peer_r = 1 - shared_r;
        assert!(
            plan_2_plain.sublayers.attention.shifted_for_vram,
            "2x 20 GB Ergo must shift attention/KV heads off the shared-owning rank"
        );
        assert!(
            plan_2_plain.sublayers.attention.kv_head_ranges[shared_r].len()
                < plan_2_plain.sublayers.attention.kv_head_ranges[peer_r].len(),
            "shared-owning rank {shared_r} must hold fewer KV heads than peer {peer_r}: {:?}",
            plan_2_plain.sublayers.attention.kv_head_ranges
        );

        // 2. 4x 20 GB WITH DSpark: rank 0 carries DSpark + full lm_head + head_state,
        //    so `streamed_shared_owner` must move off rank 0 onto a peer rank!
        let geom_dspark = build_real_ergo(true);
        let plan_4_dspark = solve_placement(&make_input(4, geom_dspark.clone()))
            .expect("real Ergo IQ2_XXS + DSpark must fit on 4x 20 GB GPUs");
        assert!(plan_4_dspark.is_streamed_experts());
        assert_ne!(
            plan_4_dspark.streamed_shared_owner(),
            SharedExpertOwner::Rank(0),
            "4x 20 GB Ergo + DSpark must place shared expert off rank 0, got {:?}",
            plan_4_dspark.streamed_shared_owner()
        );
        // Verify rank 0 holds full `rank0_unsharded_kv_bytes` on top of its target KV share.
        let sum_kv: u64 = plan_4_dspark.device_kv_bytes.iter().copied().sum();
        assert!(
            sum_kv >= 1_024 * MIB + 128 * MIB,
            "total KV across ranks ({sum_kv}) must preserve full target KV + rank0_unsharded_kv_bytes"
        );
        assert!(
            plan_4_dspark.device_kv_bytes[0] >= 128 * MIB,
            "rank 0 KV ({}) must include full rank0_unsharded_kv_bytes",
            plan_4_dspark.device_kv_bytes[0]
        );
        // Verify rank 0 was charged full `lm_head_bytes()` (not 1/P).
        let mut geom_no_full_lm = geom_dspark.clone();
        geom_no_full_lm.rank0_full_lm_head = false;
        let plan_4_sharded_lm = solve_placement(&make_input(4, geom_no_full_lm))
            .expect("4x 20 GB Ergo with sharded lm_head");
        if plan_4_dspark.active_devices.len() == plan_4_sharded_lm.active_devices.len()
            && plan_4_dspark.sublayers.attention.kv_head_ranges[0]
                == plan_4_sharded_lm.sublayers.attention.kv_head_ranges[0]
        {
            assert!(
                plan_4_dspark.device_weight_bytes[0] > plan_4_sharded_lm.device_weight_bytes[0],
                "rank0_full_lm_head must charge full Target::Output on rank 0"
            );
        }

        // 3. 2x 20 GB WITH DSpark: total mandatory demand (~35.8 GiB) genuinely
        //    exceeds 2x net 20 GB VRAM, so placement rejects cleanly instead of
        //    overcommitting rank 0; on 2x 24 GB GPUs (~21.5 GiB net each), moving
        //    shared expert to rank 1 balances rank 0 (DSpark + full lm_head) against
        //    rank 1 (shared expert) so 2 GPUs fit cleanly!
        assert!(
            solve_placement(&make_input(2, geom_dspark.clone())).is_err(),
            "2x 20 GB Ergo + DSpark genuinely exceeds aggregate 2-GPU VRAM and must reject cleanly"
        );
        let gpu_24gb = DeviceCapability::measured(900e9, 100e12, 22_000 * MIB, 15e-6);
        let mut links_2 = BTreeMap::new();
        links_2.insert(vec![0, 1], PCIE_P2P);
        let plan_2x24_dspark = solve_placement(&PlacementInput {
            devices: vec![gpu_24gb.clone(), gpu_24gb],
            group_links: links_2,
            model: geom_dspark,
            target_kv_budget_bytes: 1_024 * MIB,
            workload: WorkloadPrior::request(512, 4).uniform_scenario(),
        })
        .expect("real Ergo IQ2_XXS + DSpark must fit on 2x 24 GB GPUs with shared_owner = 1");
        assert!(plan_2x24_dspark.is_streamed_experts());
        assert_eq!(plan_2x24_dspark.active_devices.len(), 2);
        assert_eq!(
            plan_2x24_dspark.streamed_shared_owner(),
            SharedExpertOwner::Rank(1)
        );
    }

    #[test]
    fn elastic_bank_reserve_reduces_streamed_moe_hit_rate_without_blocking_resident_placement() {
        const MIB: u64 = 1 << 20;
        let mut model = ModelGeometry::dense(2048, 0, 4, 16, 16, 32_768, 0.5625, 128);
        model.moe = MoeArch::Routed(MoeGeometry {
            routed_experts: 64,
            selected_experts: 4,
            expert_bytes: 32 * MIB,
            candidate_unique_slots: 0,
            unique_slot_seconds_saved: 0.0,
            hot_overlap_experts: 0,
            hot_overlap_seconds_saved: 0.0,
            residency: MoeResidencyMode::StreamedOnly,
            streamed_transfer: StreamedTransferRate::measured(16e9),
            feature_split_fidelity_excluded: false,
            min_streamed_bank: MinStreamedBank::ExplicitBytes(NonZeroU64::new(256 * MIB).unwrap()),
            streamed_overhead_delta_bytes: 0,
            expert_gating: FfnGating::Gated,
            expert_intermediate: ExpertIntermediate::DerivedFromBytes,
        });
        let gpu_no_reserve = DeviceCapability::measured(900e9, 150e12, 16 * GIB, 10e-6);
        let gpu_with_reserve = gpu_no_reserve.clone().with_elastic_bank_reserve(2 * GIB);

        let no_res = solve_placement(&PlacementInput::two_device(
            [gpu_no_reserve.clone(), gpu_no_reserve],
            host_staged_link(),
            model.clone(),
            GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("streamed placement without reserve must succeed");
        let with_res = solve_placement(&PlacementInput::two_device(
            [gpu_with_reserve.clone(), gpu_with_reserve],
            host_staged_link(),
            model,
            GIB,
            WorkloadPrior::request(2048, 1).uniform_scenario(),
        ))
        .expect("streamed placement with elastic reserve must succeed");

        assert!(no_res.is_streamed_experts() && with_res.is_streamed_experts());
        assert!(
            with_res.break_even.compared().unwrap().multi_gpu_decode_seconds
                > no_res.break_even.compared().unwrap().multi_gpu_decode_seconds,
            "deducting elastic_bank_reserve_bytes must price strictly higher streamed miss time ({} vs {})",
            with_res.break_even.compared().unwrap().multi_gpu_decode_seconds,
            no_res.break_even.compared().unwrap().multi_gpu_decode_seconds,
        );
    }
}
