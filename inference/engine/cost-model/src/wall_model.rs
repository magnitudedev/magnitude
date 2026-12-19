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

/// Shared-memory ABI upper bound (in expert slots) for coalesced on-device
/// SM staging (`routed_stage_host`), matching `SEISMIC_CONST_DECODE_STAGE_SLOTS`
/// in `streaming_words.seismic` (256 bytes of SMEM). Runtime per-group VRAM
/// scratch capacity is derived dynamically via [`decode_stage_slots_for`].
pub const DECODE_STAGE_SLOTS_MAX: u32 = 64;

/// Derive the per-group VRAM decode-stage scratch slot count from model
/// geometry, optional calibrated CE crossover (`ce_min_experts`), and optional
/// VRAM byte budget (`vram_budget_bytes`):
///
/// - `max_burst = min(max_verify_rows * top_k, widest_experts)` is the maximum
///   unique experts one decode/verify pass can touch in a layer.
/// - When `ce_min_experts == Some(0 | 1)`, CE DMA already beats SM staging at
///   1 expert (or SM staging is disabled): returns `0` slots (zero wasted VRAM).
/// - When `ce_min_experts == Some(n)` (`n > 1`), SM staging only stages bursts
///   of `< n` unique experts, bounding slots to `n - 1`.
/// - When `vram_budget_bytes == Some(budget)` and `record_bytes > 0`, bounded
///   by `budget / record_bytes`.
/// - Always bounded by [`DECODE_STAGE_SLOTS_MAX`] (the kernel SMEM ABI ceiling).
pub fn decode_stage_slots_for(
    max_verify_rows: u64,
    top_k: u64,
    widest_experts: u64,
    record_bytes: u64,
    vram_budget_bytes: Option<u64>,
    ce_min_experts: Option<u32>,
) -> u32 {
    if widest_experts == 0 || max_verify_rows == 0 || top_k == 0 {
        return 0;
    }
    let mut slots = max_verify_rows
        .saturating_mul(top_k)
        .min(widest_experts)
        .min(u64::from(DECODE_STAGE_SLOTS_MAX));
    if let Some(ce_min) = ce_min_experts {
        if ce_min <= 1 {
            return 0;
        }
        slots = slots.min(u64::from(ce_min - 1));
    }
    if let Some(budget) = vram_budget_bytes {
        if record_bytes > 0 {
            slots = slots.min(budget / record_bytes);
        }
    }
    slots as u32
}

/// Provenance of the fixed host + Copy-Engine round-trip latency (seconds):
/// `ready_ring` wake + `DecodeReactor` + `cuMemcpyHtoDAsync` + `land_gate`.
///
/// Keeping provenance explicit prevents an unmeasured or unavailable latency
/// from collapsing to a `0.0` sentinel and trivially forcing `ce_min_experts() == 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CeLatency {
    /// Directly measured live `DecodeReactor` round-trip latency (seconds, `> 0.0`).
    Measured(f64),
    /// Derived from measured transfer fixed latency + step launch round-trip (seconds, `> 0.0`).
    Estimated(f64),
    /// No positive finite latency measurement or estimate is available.
    #[default]
    Unavailable,
}

impl CeLatency {
    /// Construct a [`CeLatency::Measured`] if `seconds` is finite and strictly
    /// positive, otherwise [`CeLatency::Unavailable`].
    pub fn measured(seconds: f64) -> Self {
        if seconds.is_finite() && seconds > 0.0 {
            Self::Measured(seconds)
        } else {
            Self::Unavailable
        }
    }

    /// Construct a [`CeLatency::Estimated`] if `seconds` is finite and strictly
    /// positive, otherwise [`CeLatency::Unavailable`].
    pub fn estimated(seconds: f64) -> Self {
        if seconds.is_finite() && seconds > 0.0 {
            Self::Estimated(seconds)
        } else {
            Self::Unavailable
        }
    }

    /// Positive finite round-trip latency in seconds, or `None` when unavailable.
    pub fn seconds(self) -> Option<f64> {
        match self {
            Self::Measured(s) | Self::Estimated(s) if s.is_finite() && s > 0.0 => Some(s),
            _ => None,
        }
    }
}

/// Calibrated per-layer 3-tier decode service prices comparing coalesced SM
/// staging (`routed_stage_host` into bounded per-flight VRAM scratch, zero host
/// wakeup) against Copy-Engine H2D DMA (`DecodeReactor` + `cuMemcpyHtoDAsync`).
///
/// For `n` unique in-RAM host-tier miss experts of `record_bytes` bytes each:
/// - SM staging wall time: `n * record_bytes * inv_b_sm_stage_s_per_byte`
/// - CE DMA wall time:     `rt_s + n * record_bytes * inv_b_ce_dma_s_per_byte`
///
/// CE DMA strictly beats SM staging once `n >= ce_min_experts()`:
/// `ce_min = ceil(rt_s / (record_bytes * (inv_b_sm_stage - inv_b_ce_dma)))`.
/// Because `routed_stage_host` checks `unique_host_ram < ce_min`, any crossover
/// strictly greater than `stage_slots` (or `inv_b_sm_stage <= inv_b_ce_dma`, or
/// [`CeLatency::Unavailable`]) returns `stage_slots + 1` so every burst fitting
/// in `stage_slots` (`1..=stage_slots`) stays purely on-device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TierServicePrices {
    /// Measured per-byte cost of Copy-Engine H2D DMA (s/byte).
    pub inv_b_ce_dma_s_per_byte: f64,
    /// Measured per-byte cost of coalesced SM staging (s/byte).
    pub inv_b_sm_stage_s_per_byte: f64,
    /// Fixed host + Copy-Engine round-trip latency with explicit provenance.
    pub ce_round_trip: CeLatency,
    /// Per-layer expert record size (bytes), `0` if unknown.
    pub record_bytes: u64,
    /// Available per-flight VRAM scratch slots (`0` if disabled).
    pub stage_slots: u32,
    /// Whether this layer's bank holds resident VRAM slots (`stage_base > 0`)
    /// so Copy-Engine DMA promotes host-RAM misses into VRAM residency at zero
    /// Expected future SM-staged reads avoided per Copy-Engine promoted expert
    /// (`DemandLanding -> Held`) based on observed reuse/survival evidence.
    /// Zero (`0.0`) when VRAM promotion is inactive or no reuse evidence has
    /// been observed, causing [`Self::ce_min_experts`] to fall back strictly
    /// to measured immediate burst cost.
    pub promotion_saved_reads: f64,
    /// Whether this price model has been calibrated from hardware measurements.
    pub calibrated: bool,
}

impl Default for TierServicePrices {
    /// Pre-calibration model: allow SM staging for every burst fitting in
    /// `DECODE_STAGE_SLOTS_MAX` (`ce_min_experts() == DECODE_STAGE_SLOTS_MAX + 1`).
    fn default() -> Self {
        Self {
            inv_b_ce_dma_s_per_byte: 0.0,
            inv_b_sm_stage_s_per_byte: 0.0,
            ce_round_trip: CeLatency::Unavailable,
            record_bytes: 0,
            stage_slots: DECODE_STAGE_SLOTS_MAX,
            promotion_saved_reads: 0.0,
            calibrated: false,
        }
    }
}

impl TierServicePrices {
    /// Construct calibrated 3-tier prices from measured per-byte CE DMA rate,
    /// coalesced SM staging rate, fixed CE round-trip latency with explicit
    /// provenance ([`CeLatency`]), per-layer expert record size (bytes), and
    /// available VRAM scratch slots.
    pub fn from_measured(
        inv_b_ce_dma_s_per_byte: f64,
        inv_b_sm_stage_s_per_byte: f64,
        ce_round_trip: CeLatency,
        record_bytes: u64,
        stage_slots: u32,
    ) -> Self {
        Self {
            inv_b_ce_dma_s_per_byte,
            inv_b_sm_stage_s_per_byte,
            ce_round_trip,
            record_bytes,
            stage_slots,
            promotion_saved_reads: 0.0,
            calibrated: true,
        }
    }

    /// Credit observed expected future SM-staged reads avoided per CE-promoted
    /// expert (`DemandLanding -> Held`). Non-finite or non-positive values
    /// clamp to `0.0` (falling back strictly to immediate burst cost).
    #[must_use]
    pub fn with_promotion_saved_reads(mut self, saved_reads: f64) -> Self {
        self.promotion_saved_reads = if saved_reads.is_finite() && saved_reads > 0.0 {
            saved_reads
        } else {
            0.0
        };
        self
    }

    /// Derive calibrated 3-tier prices from a measured Copy-Engine [`ReadLine`],
    /// optional measured SM-staging rate (s/byte, falling back to the measured
    /// GPU link rate in `lines.gpu.link.weights`), optional measured live
    /// `DecodeReactor` round-trip latency (`observed_ce_rt_s`, falling back to
    /// [`CeLatency::Estimated`] from `transfer.latency_seconds() + launch.step_round_trip_seconds()`,
    /// or [`CeLatency::Unavailable`] if neither is positive and finite),
    /// per-layer [`ExpertLines`], optional [`LaunchPrices`], and available VRAM
    /// `stage_slots`.
    pub fn from_lines(
        transfer: &ReadLine,
        sm_stage_s_per_byte: Option<f64>,
        observed_ce_rt_s: Option<f64>,
        lines: &ExpertLines,
        launch: Option<&LaunchPrices>,
        stage_slots: u32,
    ) -> Self {
        let record_bytes = lines.host.record_bytes;
        if record_bytes == 0 {
            return Self { stage_slots, ..Self::default() };
        }
        let inv_b_ce = transfer.seconds_per_byte();
        let inv_b_sm = match sm_stage_s_per_byte {
            Some(measured) if measured.is_finite() && measured > 0.0 => measured,
            _ => (lines.gpu.link.weights.get() * 1e-9) / (record_bytes as f64),
        };
        let ce_round_trip = match observed_ce_rt_s.map(CeLatency::measured) {
            Some(latency @ CeLatency::Measured(_)) => latency,
            _ => CeLatency::estimated(
                transfer.latency_seconds()
                    + launch.map_or(0.0, LaunchPrices::step_round_trip_seconds),
            ),
        };
        Self::from_measured(inv_b_ce, inv_b_sm, ce_round_trip, record_bytes, stage_slots)
    }

    /// Minimum number of unique in-RAM host-tier miss experts `N_ce_min` at
    /// which Copy-Engine H2D DMA beats 4-CTA coalesced SM staging.
    ///
    /// Written to `policy[POLICY_CE_MIN_EXPERTS]`:
    /// - `0`: SM staging disabled (e.g. `stage_slots == 0`); every host-RAM miss
    ///   routes to `HOST_WORK` / CE DMA.
    /// - `1..=stage_slots`: bursts with `unique_host_ram < N_ce_min` stay purely
    ///   on-device via `routed_stage_host`; bursts `>= N_ce_min` route to CE DMA.
    /// - `stage_slots + 1`: SM staging is at least as fast per byte as CE DMA, or
    ///   CE round-trip latency is [`CeLatency::Unavailable`], so every burst
    ///   fitting in `stage_slots` (`1..=stage_slots`) stays on-device.
    pub fn ce_min_experts(&self) -> u32 {
        if self.stage_slots == 0 {
            return 0;
        }
        let keep_all_staged = self.stage_slots.saturating_add(1);
        if !self.calibrated || self.record_bytes == 0 {
            return keep_all_staged;
        }
        if !self.inv_b_ce_dma_s_per_byte.is_finite()
            || !self.inv_b_sm_stage_s_per_byte.is_finite()
            || self.inv_b_ce_dma_s_per_byte <= 0.0
            || self.inv_b_sm_stage_s_per_byte <= 0.0
        {
            return keep_all_staged;
        }
        let Some(rt_s) = self.ce_round_trip.seconds() else {
            return keep_all_staged;
        };
        // Net per-expert service advantage of Copy-Engine DMA over on-device
        // SM staging: immediate link savings `(t_sm_xfer - t_ce_xfer)` plus
        // observed avoided future SM-staged service `saved_reads * t_sm_xfer`
        // when CE promotes misses into resident VRAM (`DemandLanding -> Held`).
        // With zero reuse evidence (`saved_reads == 0.0`), this reduces
        // strictly to measured immediate burst cost `(t_sm_xfer - t_ce_xfer)`.
        let t_ce_xfer = (self.record_bytes as f64) * self.inv_b_ce_dma_s_per_byte;
        let t_sm_xfer = (self.record_bytes as f64) * self.inv_b_sm_stage_s_per_byte;
        let saved_reads = if self.promotion_saved_reads.is_finite() && self.promotion_saved_reads > 0.0 {
            self.promotion_saved_reads
        } else {
            0.0
        };
        let delta_per_expert = (1.0 + saved_reads) * t_sm_xfer - t_ce_xfer;
        if delta_per_expert <= 0.0 || !delta_per_expert.is_finite() {
            return keep_all_staged;
        }
        let crossover = (rt_s / delta_per_expert).ceil();
        if !crossover.is_finite() || crossover > f64::from(self.stage_slots) {
            // CE DMA does not beat SM staging for any burst `<= stage_slots`.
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

    #[test]
    fn tier_service_prices_5090_and_3060_crossover() {
        const MIB: u64 = 1024 * 1024;
        // RTX 5090 Gen5: CE DMA = 53.0 GB/s, SM staging = 49.0 GB/s (92.5%),
        // CE round-trip = 25 us, 3 MiB expert -> delta = 4.85 us/expert -> ceil(25/4.85) = 6 <= STAGE_SLOTS_MAX.
        let p5090 = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 49.0e9,
            CeLatency::measured(25.0e-6),
            3 * MIB,
            DECODE_STAGE_SLOTS_MAX,
        );
        assert_eq!(p5090.ce_min_experts(), 6);
        // With observed reuse of 1.0 saved SM read per promoted expert,
        // delta = 2 * 64.2 us - 59.3 us = 69.1 us > 25 us RT -> N >= 1 routes to CE DMA.
        assert_eq!(p5090.with_promotion_saved_reads(1.0).ce_min_experts(), 1);
        // Tiny experts (512 KiB: t_sm = 10.7 us, t_ce = 9.9 us) even with 1.0 saved read
        // have delta = 11.5 us < 25 us RT -> ceil(25 / 11.5) = 3 > 1.
        let p_tiny = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 49.0e9,
            CeLatency::measured(25.0e-6),
            512 * 1024,
            DECODE_STAGE_SLOTS_MAX,
        )
        .with_promotion_saved_reads(1.0);
        assert_eq!(p_tiny.ce_min_experts(), 3);

        // Exact boundary: delta = 10 us/expert, stage_slots = 16.
        // crossover == stage_slots -> CE DMA wins at n = stage_slots -> returns stage_slots.
        let rt_eq = 16.0 * 10.0e-6;
        let p_eq_slots = TierServicePrices::from_measured(
            1.0 / 100.0e9,
            1.0 / 100.0e9 + 10.0e-6 / (MIB as f64),
            CeLatency::measured(rt_eq),
            MIB,
            16,
        );
        assert_eq!(p_eq_slots.ce_min_experts(), 16);

        // crossover == stage_slots + 1 -> SM staging still wins at n = stage_slots -> returns stage_slots + 1.
        let p_gt_slots = TierServicePrices::from_measured(
            1.0 / 100.0e9,
            1.0 / 100.0e9 + 10.0e-6 / (MIB as f64),
            CeLatency::measured(rt_eq + 1.0e-6),
            MIB,
            16,
        );
        assert_eq!(p_gt_slots.ce_min_experts(), 17);

        // Large 8 MiB expert with fast 15 us CE round-trip and slower 40 GB/s SM ->
        // delta = 8 MiB * (1/40e9 - 1/53e9) = 51.4 us/expert -> CE wins at 1 expert.
        let p_large = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 40.0e9,
            CeLatency::measured(15.0e-6),
            8 * MIB,
            DECODE_STAGE_SLOTS_MAX,
        );
        assert_eq!(p_large.ce_min_experts(), 1);

        // Identical near-parity link rates (e.g. RTX 5090 Gen5: CE = 60.0 GB/s vs
        // SM = 60.4 GB/s, 3 MiB, 25 us RT -> t_ce = 52.4 us, t_sm = 52.1 us):
        // - Zero reuse evidence (0.0): falls back strictly to immediate burst cost
        //   (t_ce >= t_sm -> keep_all_staged = 33).
        // - Sub-break-even reuse (0.3 < ~0.49): delta = 15.3 us -> N >= 2 on CE,
        //   single-miss cold one-shots stay SM-staged.
        // - Profitable reuse (0.6 > ~0.49): delta = 31.0 us > 25 us RT -> N >= 1 on CE.
        let p5090_noise = TierServicePrices::from_measured(
            1.0 / 60.0e9,
            1.0 / 60.4e9,
            CeLatency::measured(25.0e-6),
            3 * MIB,
            32,
        );
        assert_eq!(p5090_noise.ce_min_experts(), 33);
        assert_eq!(p5090_noise.with_promotion_saved_reads(0.0).ce_min_experts(), 33);
        assert_eq!(p5090_noise.with_promotion_saved_reads(-1.0).ce_min_experts(), 33);
        assert_eq!(p5090_noise.with_promotion_saved_reads(f64::NAN).ce_min_experts(), 33);
        assert_eq!(p5090_noise.with_promotion_saved_reads(0.3).ce_min_experts(), 2);
        assert_eq!(p5090_noise.with_promotion_saved_reads(0.6).ce_min_experts(), 1);

        // RTX 3060 Gen4 (CE = 12.78 GB/s vs SM = 12.80 GB/s, 3 MiB, 20 us RT):
        // without reuse evidence, SM staging keeps all bursts on-device (33);
        // with profitable reuse evidence (0.5 saved read: delta = 122.5 us > 20 us),
        // CE DMA wins at N >= 1.
        let p3060 = TierServicePrices::from_measured(
            1.0 / 12.78e9,
            1.0 / 12.80e9,
            CeLatency::measured(20.0e-6),
            3 * MIB,
            32,
        );
        assert_eq!(p3060.ce_min_experts(), 33);
        assert_eq!(p3060.with_promotion_saved_reads(0.5).ce_min_experts(), 1);

        // Virtualized / asymmetric link (e.g. Radeon Pro V710 MxGPU: 3.39 GB/s
        // SDMA vs 26.70 GB/s compute SM pull -> t_ce = 309 us vs t_sm = 39 us):
        // never route to slower SDMA even with 1.0 saved read per landing.
        let pv710 = TierServicePrices::from_measured(
            1.0 / 3.39e9,
            1.0 / 26.70e9,
            CeLatency::measured(125.0e-6),
            MIB,
            32,
        )
        .with_promotion_saved_reads(1.0);
        assert_eq!(pv710.ce_min_experts(), 33);

        // Pre-calibration default keeps 1..=DECODE_STAGE_SLOTS_MAX on SM staging.
        assert_eq!(
            TierServicePrices::default().ce_min_experts(),
            DECODE_STAGE_SLOTS_MAX + 1
        );

        // Zero scratch slots disables SM staging completely.
        let disabled = TierServicePrices::from_measured(
            1.0 / 53.0e9,
            1.0 / 49.0e9,
            CeLatency::measured(25.0e-6),
            3 * MIB,
            0,
        );
        assert_eq!(disabled.ce_min_experts(), 0);

        // Dynamic `decode_stage_slots_for`:
        // 1. Wide verify burst (M=4, top_k=10, E=256) -> 40 slots (no artificial 16-slot truncation!).
        assert_eq!(decode_stage_slots_for(4, 10, 256, 2 * MIB, None, None), 40);
        // 2. Narrow layer (E=12 < M*top_k=40) -> 12 slots.
        assert_eq!(decode_stage_slots_for(4, 10, 12, 2 * MIB, None, None), 12);
        // 3. `ce_min_experts == Some(1)` (CE DMA beats SM at 1 expert) -> 0 slots (zero wasted VRAM).
        assert_eq!(decode_stage_slots_for(4, 8, 256, 9 * MIB, None, Some(1)), 0);
        // 4. `ce_min_experts == Some(6)` -> bounded to `ce_min - 1 = 5` slots.
        assert_eq!(decode_stage_slots_for(4, 8, 256, 3 * MIB, None, Some(6)), 5);
        // 5. VRAM budget cap (e.g. 60 MiB / 9 MiB = 6 slots).
        assert_eq!(
            decode_stage_slots_for(4, 8, 256, 9 * MIB, Some(60 * MIB), None),
            6
        );
        // 6. Zero experts -> 0 slots.
        assert_eq!(decode_stage_slots_for(4, 8, 0, 2 * MIB, None, None), 0);
    }

    #[test]
    fn from_lines_uses_measured_sm_rate_and_observed_rt_without_magic_clamps() {
        use crate::expert_lines::{ExpertLines, GpuLines, HostLines, Moves, PassLine};

        const MIB: u64 = 1024 * 1024;
        let transfer = ReadLine::new(4.0e-6, 1.0 / 50.0e9).unwrap();
        let link = PassLine::of(100.0e-6, 1.0e-6).unwrap(); // 100 us / 2 MiB
        let resident = PassLine::of(10.0e-6, 0.5e-6).unwrap();
        let lines = ExpertLines {
            gpu: GpuLines {
                link,
                resident,
                moves: Moves::NONE,
                baseline_dma: None,
                baseline_resident: None,
                baseline_contended_dma: None,
                contended_link: None,
            },
            host: HostLines {
                cpu: None,
                memory: None,
                joint_memory: None,
                landing: None,
                record_bytes: 2 * MIB,
            },
        };

        // 1. With no separate SM-stage probe and no observed RT:
        //    inv_b_sm comes from measured `lines.gpu.link.weights` (NOT `inv_b_ce / 0.91`),
        //    and ce_round_trip is `Estimated(4 us)` from `transfer.latency_seconds()` (NOT clamped to 15 us!).
        let p_link = TierServicePrices::from_lines(&transfer, None, None, &lines, None, 32);
        assert!((p_link.inv_b_sm_stage_s_per_byte - 100.0e-6 / (2 * MIB) as f64).abs() < 1e-18);
        assert_eq!(p_link.ce_round_trip, CeLatency::Estimated(4.0e-6));

        // 2. With explicit measured SM-stage rate and observed live CE round-trip (8 us):
        let p_obs = TierServicePrices::from_lines(
            &transfer,
            Some(1.0 / 48.0e9),
            Some(8.0e-6),
            &lines,
            None,
            32,
        );
        assert!((p_obs.inv_b_sm_stage_s_per_byte - 1.0 / 48.0e9).abs() < 1e-18);
        assert_eq!(p_obs.ce_round_trip, CeLatency::Measured(8.0e-6));

        // 3. Zero/unavailable latency in `from_lines` becomes `CeLatency::Unavailable`
        //    and does NOT collapse to `0.0` or force `ce_min_experts() == 1`.
        let zero_lat_transfer = ReadLine::new(0.0, 1.0 / 50.0e9).unwrap();
        let p_unavail = TierServicePrices::from_lines(&zero_lat_transfer, None, None, &lines, None, 32);
        assert_eq!(p_unavail.ce_round_trip, CeLatency::Unavailable);
        assert_eq!(p_unavail.ce_min_experts(), 33);
        assert_eq!(p_unavail.with_promotion_saved_reads(1.0).ce_min_experts(), 33);
    }

    #[test]
    fn unavailable_ce_latency_never_forces_ce_min_one_and_preserves_zero_slot_mandatory_ce() {
        const MIB: u64 = 1024 * 1024;
        // Even with CE faster than SM and observed promotion reuse, `Unavailable`
        // (or non-positive/NaN passed to `CeLatency::measured`) must NOT coerce to
        // `0.0` and force `ce_min_experts() == 1`.
        for lat in [
            CeLatency::Unavailable,
            CeLatency::measured(0.0),
            CeLatency::measured(-5.0e-6),
            CeLatency::measured(f64::NAN),
            CeLatency::estimated(0.0),
        ] {
            assert_eq!(lat, CeLatency::Unavailable);
            let p = TierServicePrices::from_measured(1.0 / 53.0e9, 1.0 / 40.0e9, lat, 3 * MIB, 32);
            assert_eq!(p.ce_min_experts(), 33);
            assert_eq!(p.with_promotion_saved_reads(1.0).ce_min_experts(), 33);

            // Mandatory CE route when `stage_slots == 0` is preserved even when latency is unavailable.
            let mandatory_ce =
                TierServicePrices::from_measured(1.0 / 53.0e9, 1.0 / 40.0e9, lat, 3 * MIB, 0);
            assert_eq!(mandatory_ce.ce_min_experts(), 0);
            assert_eq!(mandatory_ce.with_promotion_saved_reads(1.0).ce_min_experts(), 0);
        }
    }
}
