//! Unified [`WallModel`] and [`TierServicePrices`] — single owner of signed
//! wall-time (`ΔT_wall < 0`) decisions across:
//!
//! 1. **3-tier decode service pricing (`SM_STAGE` vs `CE_DMA`)** via
//!    [`TierServicePrices`], written to each layer's `policy[POLICY_CE_MIN_EXPERTS]`
//!    so the on-device classifier routes small in-RAM bursts (`1..N_ce_min`) to
//!    4-CTA coalesced SM staging (`routed_stage_host`, zero CPU wakeup) and
//!    larger bursts (`>= N_ce_min` or `> DECODE_STAGE_SLOTS`) to Copy-Engine
//!    H2D DMA (`DecodeReactor`).
//! 2. **Background promotion headroom** via [`WallModel::admits_background_promote`],
//!    gating background promotions on live link / `HostDdr` contention.

use crate::expert_lines::ExpertLines;
use crate::launch::LaunchPrices;
use crate::lines::ReadLine;
use crate::regime::PathAdmission;
use crate::{LiveObservation, NonNegativeF64, PositiveF64};
use std::fmt;
use std::num::NonZeroU64;

/// Shared-memory ABI upper bound (in expert slots) for coalesced on-device
/// SM staging (`routed_stage_host`), matching `SEISMIC_CONST_DECODE_STAGE_SLOTS`
/// in `streaming_words.seismic` (256 bytes of SMEM). Runtime per-group VRAM
/// scratch capacity is derived dynamically via [`decode_stage_slots_for`].
pub const DECODE_STAGE_SLOTS_MAX: u32 = 64;

/// Static per-group VRAM budget for decode-stage scratch slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageVramBudget {
    /// No explicit byte cap beyond model geometry and CE crossover.
    Unbounded,
    /// Hard VRAM byte budget cap (floored to whole expert records).
    Capped(u64),
}

/// Static CE DMA crossover bound for sizing decode-stage scratch slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeCrossover {
    /// Geometry-only bound (no CE crossover cap applied).
    Unconstrained,
    /// Calibrated crossover `N_ce_min` from [`TierServicePrices::ce_min_experts`].
    MinExperts(u32),
}

impl CeCrossover {
    /// Derive the crossover bound directly from calibrated [`TierServicePrices`].
    pub fn from_prices(prices: &TierServicePrices) -> Self {
        Self::MinExperts(prices.ce_min_experts())
    }
}

/// Derive the per-group VRAM decode-stage scratch slot count from model
/// geometry, calibrated CE crossover ([`CeCrossover`]), and VRAM byte budget
/// ([`StageVramBudget`]):
///
/// - `max_burst = min(max_verify_rows * top_k, widest_experts)` is the maximum
///   unique experts one decode/verify pass can touch in a layer.
/// - When `ce_crossover == CeCrossover::MinExperts(0 | 1)`, CE DMA already beats
///   SM staging at 1 expert (or SM staging is disabled): returns `0` slots.
/// - When `ce_crossover == CeCrossover::MinExperts(n)` (`n > 1`), SM staging
///   only stages bursts of `< n` unique experts, bounding slots to `n - 1`.
/// - When `vram_budget == StageVramBudget::Capped(budget)`, bounded by
///   `budget / record_bytes`.
/// - Always bounded by [`DECODE_STAGE_SLOTS_MAX`] (the kernel SMEM ABI ceiling).
pub fn decode_stage_slots_for(
    max_verify_rows: u64,
    top_k: u64,
    widest_experts: u64,
    record_bytes: NonZeroU64,
    vram_budget: StageVramBudget,
    ce_crossover: CeCrossover,
) -> u32 {
    if widest_experts == 0 || max_verify_rows == 0 || top_k == 0 {
        return 0;
    }
    let mut slots = max_verify_rows
        .saturating_mul(top_k)
        .min(widest_experts)
        .min(u64::from(DECODE_STAGE_SLOTS_MAX));
    match ce_crossover {
        CeCrossover::Unconstrained => {}
        CeCrossover::MinExperts(ce_min) => {
            if ce_min <= 1 {
                return 0;
            }
            slots = slots.min(u64::from(ce_min - 1));
        }
    }
    match vram_budget {
        StageVramBudget::Unbounded => {}
        StageVramBudget::Capped(budget) => {
            slots = slots.min(budget / record_bytes.get());
        }
    }
    slots as u32
}

/// Why calibrated [`TierServicePrices`] cannot be constructed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TierServicePriceError {
    /// Copy-Engine per-byte rate must be finite and strictly positive.
    NonPositiveCeRate(f64),
    /// SM-staging per-byte rate must be finite and strictly positive.
    NonPositiveSmRate(f64),
    /// Fixed CE round-trip latency must be finite and strictly positive.
    NonPositiveCeLatency(f64),
    /// Observed promotion saved reads must be finite and non-negative.
    InvalidPromotionSavedReads(f64),
}

impl fmt::Display for TierServicePriceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveCeRate(v) => write!(f, "CE DMA rate must be finite and > 0 s/byte, got {v}"),
            Self::NonPositiveSmRate(v) => write!(f, "SM stage rate must be finite and > 0 s/byte, got {v}"),
            Self::NonPositiveCeLatency(v) => write!(f, "CE round-trip latency must be finite and > 0 s, got {v}"),
            Self::InvalidPromotionSavedReads(v) => write!(f, "promotion saved reads must be finite and >= 0, got {v}"),
        }
    }
}

impl std::error::Error for TierServicePriceError {}

/// Provenance of the calibrated fixed host + Copy-Engine round-trip latency
/// (strictly positive finite seconds): `ready_ring` wake + `DecodeReactor` +
/// `cuMemcpyHtoDAsync` + `land_gate`. Uncalibrated / unavailable states are
/// unrepresentable by construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CeLatency {
    /// Directly measured live `DecodeReactor` round-trip latency (seconds, `> 0.0`).
    Measured(PositiveF64),
    /// Derived from measured transfer fixed latency + step launch round-trip (seconds, `> 0.0`).
    DerivedFromLinkAndLaunch(PositiveF64),
}

impl CeLatency {
    /// Construct a [`CeLatency::Measured`] from strictly positive finite seconds.
    pub fn measured(seconds: f64) -> Result<Self, TierServicePriceError> {
        PositiveF64::new(seconds)
            .map(Self::Measured)
            .ok_or(TierServicePriceError::NonPositiveCeLatency(seconds))
    }

    /// Construct a [`CeLatency::DerivedFromLinkAndLaunch`] from strictly positive finite seconds.
    pub fn derived_from_link_and_launch(seconds: f64) -> Result<Self, TierServicePriceError> {
        PositiveF64::new(seconds)
            .map(Self::DerivedFromLinkAndLaunch)
            .ok_or(TierServicePriceError::NonPositiveCeLatency(seconds))
    }

    /// Strictly positive finite round-trip latency in seconds.
    pub const fn seconds(self) -> PositiveF64 {
        match self {
            Self::Measured(s) | Self::DerivedFromLinkAndLaunch(s) => s,
        }
    }
}

/// Provenance of the calibrated coalesced SM-staging per-byte cost (s/byte, `> 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SmStageRate {
    /// Directly measured coalesced SM-staging per-byte cost.
    Measured(PositiveF64),
    /// Derived from calibrated GPU link weight-read line (`link.weights / record_bytes`).
    LinkDerived(PositiveF64),
}

impl SmStageRate {
    pub const fn seconds_per_byte(self) -> PositiveF64 {
        match self {
            Self::Measured(r) | Self::LinkDerived(r) => r,
        }
    }
}

/// Explicit source selector for SM-staging rate in [`TierServicePrices::from_lines`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SmStageSource {
    /// Use a separately measured SM-staging per-byte rate.
    Measured(PositiveF64),
    /// Derive from calibrated `lines.gpu.link.weights / record_bytes`.
    FromLinkLine,
}

/// Explicit source selector for CE round-trip latency in [`TierServicePrices::from_lines`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CeLatencySource {
    /// Use a directly measured live `DecodeReactor` round-trip latency.
    Measured(PositiveF64),
    /// Derive from calibrated `transfer.latency_seconds() + launch.step_round_trip_seconds()`.
    DeriveFromLinkAndLaunch,
}

/// Calibrated per-layer 3-tier decode service prices comparing coalesced SM
/// staging (`routed_stage_host` into bounded per-flight VRAM scratch, zero host
/// wakeup) against Copy-Engine H2D DMA (`DecodeReactor` + `cuMemcpyHtoDAsync`).
///
/// Every hardware rate and record size is strictly positive and finite by
/// construction: uncalibrated instances are unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierServicePrices {
    /// Calibrated per-byte cost of Copy-Engine H2D DMA (s/byte, `> 0`).
    pub inv_b_ce_dma_s_per_byte: PositiveF64,
    /// Calibrated per-byte cost of coalesced SM staging with provenance (s/byte, `> 0`).
    pub inv_b_sm_stage_s_per_byte: SmStageRate,
    /// Calibrated fixed host + Copy-Engine round-trip latency with provenance (`> 0`).
    pub ce_round_trip: CeLatency,
    /// Non-zero per-layer expert record size (bytes).
    pub record_bytes: NonZeroU64,
    /// Available per-flight VRAM scratch slots (`0` if SM staging disabled).
    pub stage_slots: u32,
    /// Exogenous E3 reuse observation: expected future SM-staged reads avoided
    /// per Copy-Engine promoted expert (`DemandLanding -> Held`), with explicit
    /// cold-start prior `0.0` (immediate burst cost only).
    pub promotion_saved_reads: LiveObservation<NonNegativeF64>,
}

impl TierServicePrices {
    /// Construct calibrated 3-tier prices from strictly positive measured rates,
    /// calibrated [`CeLatency`], non-zero `record_bytes`, and `stage_slots`.
    pub fn from_measured(
        inv_b_ce_dma_s_per_byte: f64,
        inv_b_sm_stage_s_per_byte: f64,
        ce_round_trip: CeLatency,
        record_bytes: NonZeroU64,
        stage_slots: u32,
    ) -> Result<Self, TierServicePriceError> {
        let ce = PositiveF64::new(inv_b_ce_dma_s_per_byte)
            .ok_or(TierServicePriceError::NonPositiveCeRate(inv_b_ce_dma_s_per_byte))?;
        let sm = PositiveF64::new(inv_b_sm_stage_s_per_byte)
            .ok_or(TierServicePriceError::NonPositiveSmRate(inv_b_sm_stage_s_per_byte))?;
        Ok(Self {
            inv_b_ce_dma_s_per_byte: ce,
            inv_b_sm_stage_s_per_byte: SmStageRate::Measured(sm),
            ce_round_trip,
            record_bytes,
            stage_slots,
            promotion_saved_reads: LiveObservation::unobserved(NonNegativeF64::ZERO),
        })
    }

    /// Credit observed expected future SM-staged reads avoided per CE-promoted
    /// expert (`DemandLanding -> Held`, Exogenous E3). Rejects NaN, infinite,
    /// or negative values cleanly instead of silently clamping.
    pub fn with_promotion_saved_reads(mut self, saved_reads: f64) -> Result<Self, TierServicePriceError> {
        let valid = NonNegativeF64::new(saved_reads)
            .ok_or(TierServicePriceError::InvalidPromotionSavedReads(saved_reads))?;
        self.promotion_saved_reads = LiveObservation::observed(valid);
        Ok(self)
    }

    /// Derive calibrated 3-tier prices from a calibrated Copy-Engine [`ReadLine`],
    /// explicit [`SmStageSource`], explicit [`CeLatencySource`], calibrated
    /// per-layer [`ExpertLines`], non-optional calibrated [`LaunchPrices`], and
    /// available VRAM `stage_slots`.
    pub fn from_lines(
        transfer: &ReadLine,
        sm_stage: SmStageSource,
        ce_rt: CeLatencySource,
        lines: &ExpertLines,
        launch: &LaunchPrices,
        stage_slots: u32,
    ) -> Result<Self, TierServicePriceError> {
        let record_bytes = lines.host.record_bytes;
        let ce = PositiveF64::new(transfer.seconds_per_byte())
            .ok_or(TierServicePriceError::NonPositiveCeRate(transfer.seconds_per_byte()))?;
        let sm = match sm_stage {
            SmStageSource::Measured(rate) => SmStageRate::Measured(rate),
            SmStageSource::FromLinkLine => {
                let raw = (lines.gpu.link.weights.get() * 1e-9) / (record_bytes.get() as f64);
                let rate = PositiveF64::new(raw)
                    .ok_or(TierServicePriceError::NonPositiveSmRate(raw))?;
                SmStageRate::LinkDerived(rate)
            }
        };
        let ce_round_trip = match ce_rt {
            CeLatencySource::Measured(lat) => CeLatency::Measured(lat),
            CeLatencySource::DeriveFromLinkAndLaunch => {
                let derived = transfer.latency_seconds() + launch.step_round_trip_seconds();
                CeLatency::derived_from_link_and_launch(derived)?
            }
        };
        Ok(Self {
            inv_b_ce_dma_s_per_byte: ce,
            inv_b_sm_stage_s_per_byte: sm,
            ce_round_trip,
            record_bytes,
            stage_slots,
            promotion_saved_reads: LiveObservation::unobserved(NonNegativeF64::ZERO),
        })
    }

    /// Minimum number of unique in-RAM host-tier miss experts `N_ce_min` at
    /// which Copy-Engine H2D DMA beats 4-CTA coalesced SM staging.
    ///
    /// Written to `policy[POLICY_CE_MIN_EXPERTS]`:
    /// - `0`: SM staging disabled (`stage_slots == 0`); every host-RAM miss
    ///   routes to `HOST_WORK` / CE DMA.
    /// - `1..=stage_slots`: bursts with `unique_host_ram < N_ce_min` stay purely
    ///   on-device via `routed_stage_host`; bursts `>= N_ce_min` route to CE DMA.
    /// - `stage_slots + 1`: SM staging is at least as fast per byte as CE DMA
    ///   (or crossover exceeds `stage_slots`), so every burst fitting in
    ///   `stage_slots` (`1..=stage_slots`) stays on-device.
    pub fn ce_min_experts(&self) -> u32 {
        if self.stage_slots == 0 {
            return 0;
        }
        let keep_all_staged = self.stage_slots.saturating_add(1);
        let rt_s = self.ce_round_trip.seconds().get();
        let bytes = self.record_bytes.get() as f64;
        let t_ce_xfer = bytes * self.inv_b_ce_dma_s_per_byte.get();
        let t_sm_xfer = bytes * self.inv_b_sm_stage_s_per_byte.seconds_per_byte().get();
        let saved_reads = self.promotion_saved_reads.copied().get();
        let delta_per_expert = (1.0 + saved_reads) * t_sm_xfer - t_ce_xfer;
        if delta_per_expert <= 0.0 || !delta_per_expert.is_finite() {
            return keep_all_staged;
        }
        let crossover = (rt_s / delta_per_expert).ceil();
        if !crossover.is_finite() || crossover > f64::from(self.stage_slots) {
            keep_all_staged
        } else {
            (crossover as u32).clamp(1, self.stage_slots)
        }
    }
}

/// Unified signed wall-time decision owner (`WallModel`).
pub struct WallModel;

impl WallModel {
    /// Whether background VRAM promotions (`PriorityClass::Background`) have
    /// uncontended headroom on the link / shared `HostDdr` domain.
    ///
    /// `WriteBack` is NEVER gated by this predicate so releases and prompt
    /// leases cannot deadlock.
    pub fn admits_background_promote(
        admission: PathAdmission,
        coupled_blocking_active: bool,
        drive_in_flight: usize,
    ) -> bool {
        let defer = admission.binds()
            && (coupled_blocking_active || (admission.host_memory_binds() && drive_in_flight > 0));
        !defer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::census::{Census, Launches, StepLaunches};
    use crate::launch::TargetCensus;
    use seismic_measure::pricing::{Figures, Format, Rates};
    use std::collections::BTreeMap;

    fn test_launch_prices(step_round_trip: f64) -> LaunchPrices {
        let launches = Launches::for_classes(1, [1], |_| {
            Ok(StepLaunches { total: 1, routed: BTreeMap::new() })
        });
        let census = Census::new(Vec::new(), 0, launches);
        let figures = Figures {
            rates: Rates {
                activation: Format("bf16"),
                weights: Vec::new(),
                flops: Vec::new(),
                history: Vec::new(),
                launch: 0.0,
                decode: None,
            },
            composition: Ok(1.0),
            step_pipelined: 0.0,
            step_round_trip,
        };
        LaunchPrices::new(TargetCensus::Resident(census), figures, false)
    }

    #[test]
    fn tier_service_prices_5090_and_3060_crossover() {
        const MIB: u64 = 1024 * 1024;
        let rec = |n: u64| NonZeroU64::new(n).unwrap();
        let p5090 = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 49.0e9,
            CeLatency::measured(25.0e-6).unwrap(),
            rec(3 * MIB),
            DECODE_STAGE_SLOTS_MAX,
        )
        .unwrap();
        assert_eq!(p5090.ce_min_experts(), 6);
        assert_eq!(p5090.with_promotion_saved_reads(1.0).unwrap().ce_min_experts(), 1);

        let p_tiny = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 49.0e9,
            CeLatency::measured(25.0e-6).unwrap(),
            rec(512 * 1024),
            DECODE_STAGE_SLOTS_MAX,
        )
        .unwrap()
        .with_promotion_saved_reads(1.0)
        .unwrap();
        assert_eq!(p_tiny.ce_min_experts(), 3);

        let rt_eq = 16.0 * 10.0e-6;
        let p_eq_slots = TierServicePrices::from_measured(
            1.0 / 100.0e9,
            1.0 / 100.0e9 + 10.0e-6 / (MIB as f64),
            CeLatency::measured(rt_eq).unwrap(),
            rec(MIB),
            16,
        )
        .unwrap();
        assert_eq!(p_eq_slots.ce_min_experts(), 16);

        let p_gt_slots = TierServicePrices::from_measured(
            1.0 / 100.0e9,
            1.0 / 100.0e9 + 10.0e-6 / (MIB as f64),
            CeLatency::measured(rt_eq + 1.0e-6).unwrap(),
            rec(MIB),
            16,
        )
        .unwrap();
        assert_eq!(p_gt_slots.ce_min_experts(), 17);

        let p_large = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 40.0e9,
            CeLatency::measured(15.0e-6).unwrap(),
            rec(8 * MIB),
            DECODE_STAGE_SLOTS_MAX,
        )
        .unwrap();
        assert_eq!(p_large.ce_min_experts(), 1);

        let p5090_noise = TierServicePrices::from_measured(
            1.0 / 60.0e9,
            1.0 / 60.4e9,
            CeLatency::measured(25.0e-6).unwrap(),
            rec(3 * MIB),
            32,
        )
        .unwrap();
        assert_eq!(p5090_noise.ce_min_experts(), 33);
        assert_eq!(p5090_noise.with_promotion_saved_reads(0.0).unwrap().ce_min_experts(), 33);
        assert!(p5090_noise.with_promotion_saved_reads(-1.0).is_err());
        assert!(p5090_noise.with_promotion_saved_reads(f64::NAN).is_err());
        assert_eq!(p5090_noise.with_promotion_saved_reads(0.3).unwrap().ce_min_experts(), 2);
        assert_eq!(p5090_noise.with_promotion_saved_reads(0.6).unwrap().ce_min_experts(), 1);

        let p3060 = TierServicePrices::from_measured(
            1.0 / 12.78e9,
            1.0 / 12.80e9,
            CeLatency::measured(20.0e-6).unwrap(),
            rec(3 * MIB),
            32,
        )
        .unwrap();
        assert_eq!(p3060.ce_min_experts(), 33);
        assert_eq!(p3060.with_promotion_saved_reads(0.5).unwrap().ce_min_experts(), 1);

        let pv710 = TierServicePrices::from_measured(
            1.0 / 3.39e9,
            1.0 / 26.70e9,
            CeLatency::measured(125.0e-6).unwrap(),
            rec(MIB),
            32,
        )
        .unwrap()
        .with_promotion_saved_reads(1.0)
        .unwrap();
        assert_eq!(pv710.ce_min_experts(), 33);

        let disabled = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 49.0e9,
            CeLatency::measured(25.0e-6).unwrap(),
            rec(3 * MIB),
            0,
        )
        .unwrap();
        assert_eq!(disabled.ce_min_experts(), 0);

        // Dynamic `decode_stage_slots_for`:
        assert_eq!(
            decode_stage_slots_for(4, 10, 256, rec(2 * MIB), StageVramBudget::Unbounded, CeCrossover::Unconstrained),
            40
        );
        assert_eq!(
            decode_stage_slots_for(4, 10, 12, rec(2 * MIB), StageVramBudget::Unbounded, CeCrossover::Unconstrained),
            12
        );
        assert_eq!(
            decode_stage_slots_for(4, 8, 256, rec(9 * MIB), StageVramBudget::Unbounded, CeCrossover::MinExperts(1)),
            0
        );
        assert_eq!(
            decode_stage_slots_for(4, 8, 256, rec(3 * MIB), StageVramBudget::Unbounded, CeCrossover::MinExperts(6)),
            5
        );
        assert_eq!(
            decode_stage_slots_for(4, 8, 256, rec(9 * MIB), StageVramBudget::Capped(60 * MIB), CeCrossover::Unconstrained),
            6
        );
        assert_eq!(
            decode_stage_slots_for(4, 8, 0, rec(2 * MIB), StageVramBudget::Unbounded, CeCrossover::Unconstrained),
            0
        );
    }

    #[test]
    fn from_lines_uses_measured_sm_rate_and_observed_rt_and_rejects_uncalibrated_inputs() {
        use crate::expert_lines::{CpuOffload, DiscreteHost, ExpertLines, GpuLines, HostLines, Nanoseconds, PassLine, ZERO_FILE_LINE};

        const MIB: u64 = 1024 * 1024;
        let transfer = ReadLine::new(4.0e-6, 1.0 / 50.0e9).unwrap();
        let link = PassLine::of(100.0e-6, 1.0e-6).unwrap();
        let resident = PassLine::of(10.0e-6, 0.5e-6).unwrap();
        let lines = ExpertLines {
            gpu: GpuLines::new(link, resident),
            host: HostLines::discrete(
                DiscreteHost::uncontended(CpuOffload::Disabled, Nanoseconds::try_from(0).unwrap(), link.weights, ZERO_FILE_LINE),
                NonZeroU64::new(2 * MIB).unwrap(),
            ),
        };
        let launch_zero_rt = test_launch_prices(0.0);
        let launch_with_rt = test_launch_prices(12.0e-6);

        // 1. Link-derived SM rate + derived CE RT (`4 us + 12 us = 16 us`).
        let p_link = TierServicePrices::from_lines(
            &transfer,
            SmStageSource::FromLinkLine,
            CeLatencySource::DeriveFromLinkAndLaunch,
            &lines,
            &launch_with_rt,
            32,
        )
        .unwrap();
        assert!(
            (p_link.inv_b_sm_stage_s_per_byte.seconds_per_byte().get() - 100.0e-6 / (2 * MIB) as f64).abs() < 1e-18
        );
        assert_eq!(
            p_link.ce_round_trip,
            CeLatency::DerivedFromLinkAndLaunch(PositiveF64::new(16.0e-6).unwrap())
        );

        // 2. Explicit measured SM rate and observed live CE round-trip (8 us).
        let p_obs = TierServicePrices::from_lines(
            &transfer,
            SmStageSource::Measured(PositiveF64::new(1.0 / 48.0e9).unwrap()),
            CeLatencySource::Measured(PositiveF64::new(8.0e-6).unwrap()),
            &lines,
            &launch_with_rt,
            32,
        )
        .unwrap();
        assert!((p_obs.inv_b_sm_stage_s_per_byte.seconds_per_byte().get() - 1.0 / 48.0e9).abs() < 1e-18);
        assert_eq!(p_obs.ce_round_trip, CeLatency::Measured(PositiveF64::new(8.0e-6).unwrap()));

        // 3. Adversarial negative control: zero transfer latency + zero launch RT is rejected cleanly
        //    instead of silently collapsing to `0.0` or `Unavailable`.
        let zero_lat_transfer = ReadLine::new(0.0, 1.0 / 50.0e9).unwrap();
        assert_eq!(
            TierServicePrices::from_lines(
                &zero_lat_transfer,
                SmStageSource::FromLinkLine,
                CeLatencySource::DeriveFromLinkAndLaunch,
                &lines,
                &launch_zero_rt,
                32,
            ),
            Err(TierServicePriceError::NonPositiveCeLatency(0.0))
        );
    }

    #[test]
    fn non_positive_or_non_finite_ce_latency_and_rates_are_unrepresentable() {
        const MIB: u64 = 1024 * 1024;
        for bad in [0.0, -5.0e-6, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(CeLatency::measured(bad).is_err());
            assert!(CeLatency::derived_from_link_and_launch(bad).is_err());
            assert!(TierServicePrices::from_measured(
                bad,
                1.0 / 40.0e9,
                CeLatency::measured(25.0e-6).unwrap(),
                NonZeroU64::new(3 * MIB).unwrap(),
                32,
            )
            .is_err());
            assert!(TierServicePrices::from_measured(
                1.0 / 53.0e9,
                bad,
                CeLatency::measured(25.0e-6).unwrap(),
                NonZeroU64::new(3 * MIB).unwrap(),
                32,
            )
            .is_err());
        }
    }
}
