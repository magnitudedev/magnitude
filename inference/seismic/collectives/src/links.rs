//! Pairwise and group link curve measurement (`LinkCurve`, `PairwiseLinks`,
//! `measure_links`) built on `seismic-measure`.
//!
//! Persistence keys preserve exact direction, rank order, effective route /
//! transport, and driver identity:
//! - Directed pairwise link points are keyed by [`DirectedLinkKey`]
//!   `(from, to, route, driver, payload_bytes)`.
//! - Group collective points are keyed by [`GroupScheduleKey`]
//!   `(ordered_ranks, transport, driver, payload_bytes)`.

use crate::dtype::CollectiveDType;
use crate::group::{
    CollectiveError, CollectiveGraph, CollectiveGroup, CollectiveTransport, CudaCollectiveConfig,
    CudaCollectiveGroup, DEFAULT_LOW_LATENCY_THRESHOLD_BYTES,
};
use seismic_cuda::peer::{PeerContext, PeerDeviceBuffer, PeerEvent, PeerStream, PortableMapped};
use seismic_lang::v2::CollectiveOp;
use seismic_measure::{
    measure, Gauge, InvalidLine, Measure, Pending, Record, RecordStore, Stop, StoreError, Sums,
    Terms, Timing, Work,
};
use seismic_topology::{Identity, InterconnectKind};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;
use thiserror::Error;

/// Default payload sizes (bytes) spanning the low-latency regime (`8 KB..80 KB`)
/// and the high-bandwidth bulk regime (`1 MB..16 MB`).
pub const DEFAULT_PROBE_PAYLOADS: &[usize] = &[
    8 * 1024,
    16 * 1024,
    40 * 1024,
    80 * 1024,
    1024 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
];

/// Directed pairwise link measurement persistence key.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DirectedLinkKey {
    pub from: Identity,
    pub to: Identity,
    pub route: InterconnectKind,
    pub driver: String,
    pub payload_bytes: usize,
}

/// Ordered group collective schedule persistence key.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GroupScheduleKey {
    pub ordered_ranks: Vec<Identity>,
    pub transport: CollectiveTransport,
    pub driver: String,
    pub payload_bytes: usize,
}

/// Unified `seismic-measure` persistence key for directed links and group
/// collective schedules.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LinkRecordKey {
    Directed(DirectedLinkKey),
    GroupSchedule(GroupScheduleKey),
}

/// Errors returned while measuring or fitting link curves.
#[derive(Debug, Error)]
pub enum LinkMeasureError {
    #[error("collective execution error: {0}")]
    Collective(#[from] CollectiveError),
    #[error("measurement store error: {0}")]
    Store(#[from] StoreError),
    #[error("failed to fit link curve: insufficient distinct payload sizes")]
    Underdetermined,
    #[error("invalid fitted link line: {0}")]
    InvalidLine(#[from] InvalidLine),
}

/// Compute the payload crossover (in bytes) where the bulk regime becomes
/// faster than the low-latency regime: `(t0_bulk - t0_low) / (s_low - s_bulk)`.
/// Falls back to [`DEFAULT_LOW_LATENCY_THRESHOLD_BYTES`] when the two lines do
/// not intersect in `(0, ∞)`.
fn compute_crossover_bytes(low_latency: Terms<2>, bulk: Terms<2>) -> usize {
    let dt0 = bulk.fixed() - low_latency.fixed();
    let ds = low_latency.slope() - bulk.slope();
    if dt0 > 0.0 && ds > 0.0 {
        let cross = dt0 / ds;
        if cross.is_finite() && cross >= 1.0 && cross <= (usize::MAX as f64) {
            return cross.round() as usize;
        }
    }
    DEFAULT_LOW_LATENCY_THRESHOLD_BYTES
}

/// Default payload crossover (`128 KiB`) separating the low-latency decode
/// collective regime (`<= 128 KiB`) from the high-bandwidth bulk regime (`> 128 KiB`).
pub const LINK_REGIME_CROSSOVER_BYTES: u64 = DEFAULT_LOW_LATENCY_THRESHOLD_BYTES as u64;

const fn default_max_world_size() -> u32 {
    8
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

    /// Construct a regime line from `seismic_measure::Terms<2>`.
    pub fn from_terms(terms: Terms<2>) -> Self {
        let slope = terms.slope();
        let bw = if slope > 0.0 {
            1.0 / slope
        } else {
            f64::INFINITY
        };
        Self {
            latency_seconds: terms.fixed(),
            bandwidth_bytes_per_sec: bw,
        }
    }

    /// Convert this regime line into `seismic_measure::Terms<2>`.
    pub fn to_terms(self) -> Terms<2> {
        let slope = if self.bandwidth_bytes_per_sec.is_finite()
            && self.bandwidth_bytes_per_sec > 0.0
        {
            1.0 / self.bandwidth_bytes_per_sec
        } else {
            0.0
        };
        Terms::new([self.latency_seconds.max(0.0), slope])
            .unwrap_or_else(|_| Terms::new([0.0, 0.0]).expect("zero terms valid"))
    }

    /// Whether latency is finite non-negative and bandwidth is positive finite.
    pub fn is_valid(&self) -> bool {
        self.latency_seconds.is_finite()
            && self.latency_seconds >= 0.0
            && self.bandwidth_bytes_per_sec.is_finite()
            && self.bandwidth_bytes_per_sec > 0.0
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

/// Physical transport mechanism backing one segment of a [`LinkCurve`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LinkTransportKind {
    /// Low-latency direct peer-to-peer loads/stores (NVLink / XGMI / PCIe P2P).
    DirectP2p,
    /// Asynchronous bulk ring DMA across peer links.
    RingDma,
    /// Asynchronous tree / butterfly DMA across peer links.
    TreeDma,
    /// Host-memory staged fallback when peer BAR/P2P is unavailable.
    HostStaged,
}

/// Collective communication algorithm selected from [`LinkCurve`] physics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollectiveAlgorithm {
    /// Single-rank degenerate case (`world_size <= 1`): zero link traffic.
    LocalNoOp,
    /// Single-step direct peer exchange / reduction (low-latency regime).
    DirectAllToAll,
    /// Bandwidth-optimal ring (`2*(P-1)` latency steps for AllReduce, `P-1` for AllGather/ReduceScatter).
    Ring,
    /// Logarithmic-latency recursive halving-doubling / tree (`ceil(log2 P)` steps).
    RecursiveHalvingDoubling,
    /// Point-to-point `SendRecv` between two ranks.
    PointToPoint,
}

/// Measured linear latency-bandwidth model for one physical transport mechanism:
/// `time_us(bytes) = latency_us + bytes / (bandwidth_gb_s * 1e3)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransportCurve {
    pub mechanism: LinkTransportKind,
    /// Fixed per-step startup / barrier latency in microseconds (`>= 0`).
    pub latency_us: f64,
    /// Sustained per-link unidirectional bandwidth in GB/s (`10^9 B/s`, strictly `> 0`).
    pub bandwidth_gb_s: f64,
    /// Whether this transport preserves deterministic cross-rank reduction ordering
    /// (e.g. non-atomic fixed-order reduction vs unordered atomic P2P accumulation).
    pub deterministic_order: bool,
}

impl TransportCurve {
    pub fn validate(&self) -> Result<(), LinkCurveSelectError> {
        if !self.latency_us.is_finite() || self.latency_us < 0.0 {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "TransportCurve::latency_us must be finite and >= 0".into(),
            ));
        }
        if !self.bandwidth_gb_s.is_finite() || self.bandwidth_gb_s <= 0.0 {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "TransportCurve::bandwidth_gb_s must be finite and > 0".into(),
            ));
        }
        Ok(())
    }

    /// Analytical point-to-point transfer time in microseconds for `bytes`.
    #[inline]
    pub fn point_to_point_us(&self, bytes: u64) -> f64 {
        self.latency_us + (bytes as f64) / (self.bandwidth_gb_s * 1e3)
    }
}

/// Errors returned by [`LinkCurve::select_best`] and [`LinkCurve::validate`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkCurveSelectError {
    InvalidLinkCurve(String),
    WorldSizeExceedsLink {
        world_size: u32,
        max_world_size: u32,
    },
    NoAdmissibleTransport {
        require_deterministic: bool,
    },
}

/// Single canonical measured collective link curve shared across
/// `seismic-collectives`, `magnitude-cost-model`, `seismic-schedule::v2`, and
/// `seismic-runtime::v2`.
///
/// Covers both two-regime executed-line pricing (`decode_regime` for
/// `<= crossover_bytes`, `prefill_regime` for `> crossover_bytes`, plus
/// `exposed_submit_overhead_seconds`) and multi-transport collective algorithm
/// selection (`transports`, `max_world_size`, [`Self::select_best`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinkCurve {
    /// Physical interconnect kind governing contention domains.
    pub interconnect: InterconnectKind,
    /// Payload threshold in bytes separating `decode_regime` (`<= crossover_bytes`)
    /// from `prefill_regime` (`> crossover_bytes`).
    pub crossover_bytes: u64,
    /// Executed-regime line for low-latency payloads (`<= crossover_bytes`).
    pub decode_regime: LinkRegime,
    /// Executed-regime line for high-bandwidth bulk payloads (`> crossover_bytes`).
    pub prefill_regime: LinkRegime,
    /// Exposed multi-GPU host submission / synchronization overhead per step in seconds.
    #[serde(default)]
    pub exposed_submit_overhead_seconds: f64,
    /// Optional explicit per-transport curves for multi-transport collective selection.
    #[serde(default)]
    pub transports: Vec<TransportCurve>,
    /// Maximum world size supported by this link curve (`>= 1`).
    #[serde(default = "default_max_world_size")]
    pub max_world_size: u32,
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
            transports: Vec::new(),
            max_world_size: default_max_world_size(),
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
            transports: Vec::new(),
            max_world_size: default_max_world_size(),
        }
    }

    /// Construct a multi-transport link curve from explicit [`TransportCurve`]s
    /// and `max_world_size`.
    pub fn from_transports(transports: Vec<TransportCurve>, max_world_size: u32) -> Self {
        let interconnect = if transports
            .iter()
            .any(|t| matches!(t.mechanism, LinkTransportKind::DirectP2p))
        {
            InterconnectKind::PcieP2p
        } else if transports
            .iter()
            .any(|t| matches!(t.mechanism, LinkTransportKind::RingDma | LinkTransportKind::TreeDma))
        {
            InterconnectKind::NvLink
        } else {
            InterconnectKind::HostStaged
        };
        let low = transports
            .iter()
            .min_by(|a, b| a.latency_us.total_cmp(&b.latency_us))
            .copied();
        let bulk = transports
            .iter()
            .max_by(|a, b| a.bandwidth_gb_s.total_cmp(&b.bandwidth_gb_s))
            .copied();
        let decode_regime = low.map_or(LinkRegime::new(0.0, 0.0), |t| {
            LinkRegime::new(t.latency_us * 1e-6, t.bandwidth_gb_s * 1e9)
        });
        let prefill_regime = bulk.map_or(decode_regime, |t| {
            LinkRegime::new(t.latency_us * 1e-6, t.bandwidth_gb_s * 1e9)
        });
        let crossover_bytes = match (low, bulk) {
            (Some(a), Some(b)) => {
                Self::transport_crossover_bytes(&a, &b).unwrap_or(LINK_REGIME_CROSSOVER_BYTES)
            }
            _ => LINK_REGIME_CROSSOVER_BYTES,
        };
        Self {
            interconnect,
            crossover_bytes,
            decode_regime,
            prefill_regime,
            exposed_submit_overhead_seconds: decode_regime.latency_seconds,
            transports,
            max_world_size,
        }
    }

    /// Construct a single-regime curve directly from validated `Terms<2>`
    /// (`fixed = t_0`, `slope = 1 / B_link`).
    pub fn from_terms(interconnect: InterconnectKind, terms: Terms<2>) -> Self {
        let regime = LinkRegime::from_terms(terms);
        Self::single_regime(
            interconnect,
            regime.latency_seconds,
            regime.bandwidth_bytes_per_sec,
            regime.latency_seconds,
        )
    }

    /// Construct a two-regime curve from explicit low-latency and bulk `Terms<2>`,
    /// computing their measured crossover payload in bytes.
    pub fn from_regime_terms(
        interconnect: InterconnectKind,
        low_latency: Terms<2>,
        bulk: Terms<2>,
    ) -> Self {
        let crossover_bytes = compute_crossover_bytes(low_latency, bulk) as u64;
        let decode_regime = LinkRegime::from_terms(low_latency);
        let prefill_regime = LinkRegime::from_terms(bulk);
        Self::two_regime(
            interconnect,
            crossover_bytes,
            decode_regime,
            prefill_regime,
            decode_regime.latency_seconds,
        )
    }

    fn fit_single_regime(samples: &[(usize, f64)]) -> Option<Terms<2>> {
        if samples.len() >= 2 {
            let mut sums = Sums::<2>::default();
            for &(bytes, seconds) in samples {
                let weight = 1.0 / (seconds * seconds);
                sums.add([1.0, bytes as f64], seconds, weight);
            }
            if let Some(Ok(terms)) = sums.fit() {
                return Some(terms);
            }
        }
        None
    }

    /// Fit separate low-latency (`<= DEFAULT_LOW_LATENCY_THRESHOLD_BYTES`) and
    /// bulk (`> DEFAULT_LOW_LATENCY_THRESHOLD_BYTES`) lines from
    /// `(payload_bytes, seconds)` samples using `seismic_measure::Sums<2>`, and
    /// derive the measured regime crossover from their intersection.
    pub fn fit(
        interconnect: InterconnectKind,
        samples: &[(usize, f64)],
    ) -> Result<Self, LinkMeasureError> {
        let valid: Vec<(usize, f64)> = samples
            .iter()
            .copied()
            .filter(|&(_, s)| s.is_finite() && s > 0.0)
            .collect();
        let small: Vec<(usize, f64)> = valid
            .iter()
            .copied()
            .filter(|&(b, _)| b <= DEFAULT_LOW_LATENCY_THRESHOLD_BYTES)
            .collect();
        let large: Vec<(usize, f64)> = valid
            .iter()
            .copied()
            .filter(|&(b, _)| b > DEFAULT_LOW_LATENCY_THRESHOLD_BYTES)
            .collect();

        let low_latency_fit = Self::fit_single_regime(&small);
        let bulk_fit = Self::fit_single_regime(&large);

        match (low_latency_fit, bulk_fit) {
            (Some(low_latency), Some(bulk)) => Ok(Self::from_regime_terms(
                interconnect,
                low_latency,
                bulk,
            )),
            (Some(low_latency), None) => Ok(Self::from_terms(interconnect, low_latency)),
            (None, Some(bulk)) => {
                let low_latency = if !small.is_empty() {
                    let slope = bulk.slope();
                    let t0 = small
                        .iter()
                        .map(|&(b, s)| (s - (b as f64) * slope).max(0.0))
                        .sum::<f64>()
                        / (small.len() as f64);
                    Terms::new([t0, slope]).unwrap_or(bulk)
                } else {
                    bulk
                };
                Ok(Self::from_regime_terms(interconnect, low_latency, bulk))
            }
            (None, None) => {
                let mut sums = Sums::<2>::default();
                for &(bytes, seconds) in &valid {
                    let weight = 1.0 / (seconds * seconds);
                    sums.add([1.0, bytes as f64], seconds, weight);
                }
                let terms = sums.fit().ok_or(LinkMeasureError::Underdetermined)??;
                Ok(Self::from_terms(interconnect, terms))
            }
        }
    }

    /// Whether both regime lines and exposed submit overhead are finite and valid.
    pub fn is_valid(&self) -> bool {
        self.decode_regime.is_valid()
            && self.prefill_regime.is_valid()
            && self.exposed_submit_overhead_seconds.is_finite()
            && self.exposed_submit_overhead_seconds >= 0.0
    }

    /// Validate multi-transport collective parameters.
    pub fn validate(&self) -> Result<(), LinkCurveSelectError> {
        if self.max_world_size == 0 {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "LinkCurve::max_world_size must be >= 1".into(),
            ));
        }
        if !self.transports.is_empty() {
            for t in &self.transports {
                t.validate()?;
            }
            return Ok(());
        }
        if !self.is_valid() {
            return Err(LinkCurveSelectError::InvalidLinkCurve(
                "LinkCurve must contain valid transport curves or valid decode/prefill regimes"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Analytically derive the crossover payload size (in bytes) where transport `a`
    /// and transport `b` have equal single-step transfer time:
    /// `lat_a + B / (bw_a * 1e3) == lat_b + B / (bw_b * 1e3)`.
    ///
    /// Returns `None` if one transport strictly dominates the other for all payload sizes.
    pub fn transport_crossover_bytes(a: &TransportCurve, b: &TransportCurve) -> Option<u64> {
        let inv_bw_diff = (1.0 / a.bandwidth_gb_s) - (1.0 / b.bandwidth_gb_s);
        if !inv_bw_diff.is_finite() || inv_bw_diff.abs() < 1e-15 {
            return None;
        }
        let bytes = ((b.latency_us - a.latency_us) / inv_bw_diff) * 1e3;
        if bytes.is_finite() && bytes > 0.0 && bytes <= (u64::MAX as f64) {
            Some(bytes.round() as u64)
        } else {
            None
        }
    }

    fn effective_transports(&self) -> Vec<TransportCurve> {
        if !self.transports.is_empty() {
            return self.transports.clone();
        }
        let low_mech = match self.interconnect {
            InterconnectKind::NvLink | InterconnectKind::PcieP2p => LinkTransportKind::DirectP2p,
            InterconnectKind::HostStaged => LinkTransportKind::HostStaged,
        };
        let bulk_mech = match self.interconnect {
            InterconnectKind::NvLink | InterconnectKind::PcieP2p => LinkTransportKind::RingDma,
            InterconnectKind::HostStaged => LinkTransportKind::HostStaged,
        };
        let mut out = vec![TransportCurve {
            mechanism: low_mech,
            latency_us: self.decode_regime.latency_seconds * 1e6,
            bandwidth_gb_s: self.decode_regime.bandwidth_bytes_per_sec * 1e-9,
            deterministic_order: true,
        }];
        if self.prefill_regime != self.decode_regime || bulk_mech != low_mech {
            out.push(TransportCurve {
                mechanism: bulk_mech,
                latency_us: self.prefill_regime.latency_seconds * 1e6,
                bandwidth_gb_s: self.prefill_regime.bandwidth_bytes_per_sec * 1e-9,
                deterministic_order: true,
            });
        }
        out
    }

    /// Predict the minimum-time `(CollectiveAlgorithm, LinkTransportKind, predicted_us)`
    /// for `(op, payload_bytes, world_size)` subject to determinism constraints.
    pub fn select_best(
        &self,
        op: CollectiveOp,
        payload_bytes: u64,
        world_size: u32,
        require_deterministic: bool,
    ) -> Result<(CollectiveAlgorithm, LinkTransportKind, f64), LinkCurveSelectError> {
        self.validate()?;
        if world_size > self.max_world_size {
            return Err(LinkCurveSelectError::WorldSizeExceedsLink {
                world_size,
                max_world_size: self.max_world_size,
            });
        }
        let transports = self.effective_transports();
        if world_size <= 1 {
            return Ok((
                CollectiveAlgorithm::LocalNoOp,
                transports[0].mechanism,
                0.0,
            ));
        }

        let p = world_size as f64;
        let frac = (p - 1.0) / p;
        let log2_steps = (world_size as f64).log2().ceil().max(1.0);
        let bytes = payload_bytes as f64;

        let mut best: Option<(CollectiveAlgorithm, LinkTransportKind, f64)> = None;

        for t in &transports {
            if require_deterministic && !t.deterministic_order {
                continue;
            }
            let bw_b_per_us = t.bandwidth_gb_s * 1e3;
            match op {
                CollectiveOp::SendRecv => {
                    let us = t.latency_us + bytes / bw_b_per_us;
                    if best.is_none_or(|(_, _, b_us)| us < b_us) {
                        best = Some((CollectiveAlgorithm::PointToPoint, t.mechanism, us));
                    }
                }
                CollectiveOp::AllReduce(_) => {
                    let ring_us =
                        2.0 * (p - 1.0) * t.latency_us + 2.0 * frac * bytes / bw_b_per_us;
                    let tree_us =
                        2.0 * log2_steps * t.latency_us + 2.0 * frac * bytes / bw_b_per_us;
                    if t.mechanism == LinkTransportKind::DirectP2p
                        && (!require_deterministic || world_size == 2)
                    {
                        let direct_us = t.latency_us + (p - 1.0) * bytes / bw_b_per_us;
                        for (alg, us) in [
                            (CollectiveAlgorithm::DirectAllToAll, direct_us),
                            (CollectiveAlgorithm::RecursiveHalvingDoubling, tree_us),
                            (CollectiveAlgorithm::Ring, ring_us),
                        ] {
                            if best.is_none_or(|(_, _, b_us)| us < b_us) {
                                best = Some((alg, t.mechanism, us));
                            }
                        }
                    } else {
                        for (alg, us) in [
                            (CollectiveAlgorithm::RecursiveHalvingDoubling, tree_us),
                            (CollectiveAlgorithm::Ring, ring_us),
                        ] {
                            if best.is_none_or(|(_, _, b_us)| us < b_us) {
                                best = Some((alg, t.mechanism, us));
                            }
                        }
                    }
                }
                CollectiveOp::AllGather | CollectiveOp::ReduceScatter(_) => {
                    let ring_us = (p - 1.0) * t.latency_us + frac * bytes / bw_b_per_us;
                    let tree_us = log2_steps * t.latency_us + frac * bytes / bw_b_per_us;
                    if t.mechanism == LinkTransportKind::DirectP2p {
                        let direct_us = t.latency_us + frac * bytes / bw_b_per_us;
                        for (alg, us) in [
                            (CollectiveAlgorithm::DirectAllToAll, direct_us),
                            (CollectiveAlgorithm::RecursiveHalvingDoubling, tree_us),
                            (CollectiveAlgorithm::Ring, ring_us),
                        ] {
                            if best.is_none_or(|(_, _, b_us)| us < b_us) {
                                best = Some((alg, t.mechanism, us));
                            }
                        }
                    } else {
                        for (alg, us) in [
                            (CollectiveAlgorithm::RecursiveHalvingDoubling, tree_us),
                            (CollectiveAlgorithm::Ring, ring_us),
                        ] {
                            if best.is_none_or(|(_, _, b_us)| us < b_us) {
                                best = Some((alg, t.mechanism, us));
                            }
                        }
                    }
                }
            }
        }

        best.ok_or(LinkCurveSelectError::NoAdmissibleTransport {
            require_deterministic,
        })
    }

    /// Measured payload crossover (bytes) separating the low-latency regime
    /// from the high-bandwidth bulk regime.
    pub const fn crossover_bytes(&self) -> usize {
        self.crossover_bytes as usize
    }

    /// Predicted transfer / collective time in seconds for `payload_bytes`,
    /// evaluated strictly within the executed transport regime.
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

    /// Low-latency intercept `t_0` in seconds.
    pub fn latency_seconds(&self) -> f64 {
        self.decode_regime.latency_seconds
    }

    /// High-bandwidth bulk asymptotic link bandwidth `B_link` in bytes/sec.
    pub fn bandwidth_bytes_per_sec(&self) -> f64 {
        self.prefill_regime.bandwidth_bytes_per_sec
    }

    /// Physical interconnect fabric class of this link.
    pub fn interconnect(&self) -> InterconnectKind {
        self.interconnect
    }

    /// Underlying low-latency-regime `seismic-measure` `Terms<2>`.
    pub fn low_latency_terms(&self) -> Terms<2> {
        self.decode_regime.to_terms()
    }

    /// Underlying bulk-regime `seismic-measure` `Terms<2>`.
    pub fn bulk_terms(&self) -> Terms<2> {
        self.prefill_regime.to_terms()
    }

    /// Underlying bulk `Terms<2>` (alias retained for single-regime callers).
    pub fn terms(&self) -> Terms<2> {
        self.bulk_terms()
    }
}

/// Derive the actual executed interconnect route from the live collective
/// transport so a `HostStaged` fallback can never be cached or priced under a
/// peer (`PcieP2p`/`NvLink`) key.
pub fn executed_route(
    reported: InterconnectKind,
    transport: CollectiveTransport,
) -> InterconnectKind {
    match transport {
        CollectiveTransport::HostStaged { .. } => InterconnectKind::HostStaged,
        CollectiveTransport::DirectP2p { .. } => match reported {
            InterconnectKind::NvLink => InterconnectKind::NvLink,
            InterconnectKind::PcieP2p | InterconnectKind::HostStaged => InterconnectKind::PcieP2p,
        },
    }
}

/// Measured directed pairwise links and ordered group collective curves.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairwiseLinks {
    directed: BTreeMap<(Identity, Identity), LinkCurve>,
    groups: BTreeMap<Vec<Identity>, LinkCurve>,
}

impl PairwiseLinks {
    /// Empty link table (used for `P == 1`).
    pub fn empty() -> Self {
        Self::default()
    }

    /// Insert a directed `(from -> to)` curve.
    pub fn insert_directed(&mut self, from: Identity, to: Identity, curve: LinkCurve) {
        self.directed.insert((from, to), curve);
    }

    /// Insert an ordered group collective curve.
    pub fn insert_group(&mut self, ordered_ranks: Vec<Identity>, curve: LinkCurve) {
        self.groups.insert(ordered_ranks, curve);
    }

    /// Look up the directed link curve from `from` to `to`.
    pub fn directed(&self, from: &Identity, to: &Identity) -> Option<&LinkCurve> {
        self.directed.get(&(from.clone(), to.clone()))
    }

    /// Look up the group collective curve for `ordered_ranks`.
    pub fn group(&self, ordered_ranks: &[Identity]) -> Option<&LinkCurve> {
        self.groups.get(ordered_ranks)
    }

    /// Iterate over all directed link curves.
    pub fn directed_entries(&self) -> impl Iterator<Item = (&(Identity, Identity), &LinkCurve)> {
        self.directed.iter()
    }

    /// Iterate over all group collective curves.
    pub fn group_entries(&self) -> impl Iterator<Item = (&Vec<Identity>, &LinkCurve)> {
        self.groups.iter()
    }
}

/// One CUDA device participant passed to [`measure_links`].
#[derive(Clone, Debug)]
pub struct LinkParticipant {
    /// CUDA ordinal.
    pub ordinal: u32,
    /// Persistent executor identity from `seismic-topology`.
    pub identity: Identity,
}

/// Tuning knobs for [`measure_links`].
#[derive(Clone, Debug)]
pub struct MeasureLinksOptions {
    /// Payload sizes in bytes to probe.
    pub payloads: Vec<usize>,
    /// Number of `AllReduce` steps captured per low-latency graph launch.
    pub low_latency_graph_steps: u32,
    /// `seismic-measure` sampling policy per payload point.
    pub measure: Measure,
    /// Whether to also measure directed pairwise copy curves in addition to
    /// the group `AllReduce` curve.
    pub measure_directed_pairs: bool,
}

impl Default for MeasureLinksOptions {
    fn default() -> Self {
        Self {
            payloads: DEFAULT_PROBE_PAYLOADS.to_vec(),
            low_latency_graph_steps: 32,
            measure: Measure {
                stop: Stop::Within {
                    error_rate: 0.05,
                    seconds: 0.25,
                },
                min_sample_seconds: 0.002,
            },
            measure_directed_pairs: true,
        }
    }
}

/// Measure pairwise directed links and the ordered group `AllReduce(SUM)`
/// curve for `participants`, loading cached points from `store` and persisting
/// newly measured points under [`LinkRecordKey`].
pub fn measure_links(
    participants: &[LinkParticipant],
    interconnect: InterconnectKind,
    store: &dyn RecordStore<LinkRecordKey>,
    options: &MeasureLinksOptions,
) -> Result<PairwiseLinks, LinkMeasureError> {
    if participants.len() <= 1 {
        return Ok(PairwiseLinks::empty());
    }

    let ordinals: Vec<u32> = participants.iter().map(|p| p.ordinal).collect();
    let ordered_ranks: Vec<Identity> = participants.iter().map(|p| p.identity.clone()).collect();
    let driver = participants[0].identity.driver.clone();

    let mut group = CollectiveGroup::cuda(CudaCollectiveConfig::new(ordinals))?;
    let transport = group
        .transport()
        .expect("P >= 2 CUDA collective group has a transport");
    let cuda = group
        .as_cuda_mut()
        .expect("P >= 2 collective group is CUDA");

    let max_bytes = options
        .payloads
        .iter()
        .copied()
        .max()
        .unwrap_or(DEFAULT_LOW_LATENCY_THRESHOLD_BYTES);

    let mut dev_bufs: Vec<PeerDeviceBuffer> = Vec::with_capacity(participants.len());
    for rank in 0..participants.len() {
        dev_bufs.push(
            cuda.context(rank)
                .alloc_device(max_bytes)
                .map_err(CollectiveError::from)?,
        );
    }
    let dev_ptrs: Vec<u64> = dev_bufs.iter().map(PeerDeviceBuffer::device_ptr).collect();

    // 1. Group AllReduce(SUM) curve.
    let mut group_samples = Vec::with_capacity(options.payloads.len());
    for &bytes in &options.payloads {
        let key = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: ordered_ranks.clone(),
            transport,
            driver: driver.clone(),
            payload_bytes: bytes,
        });
        let seconds = if let Some(Record::Measured(timing)) = store.load(&key)? {
            timing.median
        } else {
            let timing = measure_group_point(
                cuda,
                &dev_ptrs,
                bytes,
                options.low_latency_graph_steps,
                &options.measure,
            )?;
            store.store(&key, &Record::Measured(timing))?;
            timing.median
        };
        group_samples.push((bytes, seconds));
    }

    let actual_route = executed_route(interconnect, transport);
    let mut links = PairwiseLinks::empty();
    let group_curve = LinkCurve::fit(actual_route, &group_samples)?;
    links.insert_group(ordered_ranks.clone(), group_curve);

    // 2. Directed pairwise (from -> to) curves.
    if options.measure_directed_pairs {
        let is_p2p = matches!(transport, CollectiveTransport::DirectP2p { .. });
        let host_stage = cuda
            .context(0)
            .alloc_portable_mapped(max_bytes)
            .map_err(CollectiveError::from)?;

        for from_idx in 0..participants.len() {
            for to_idx in 0..participants.len() {
                if from_idx == to_idx {
                    continue;
                }
                let mut pair_samples = Vec::with_capacity(options.payloads.len());
                for &bytes in &options.payloads {
                    let key = LinkRecordKey::Directed(DirectedLinkKey {
                        from: participants[from_idx].identity.clone(),
                        to: participants[to_idx].identity.clone(),
                        route: actual_route,
                        driver: driver.clone(),
                        payload_bytes: bytes,
                    });
                    let seconds = if let Some(Record::Measured(timing)) = store.load(&key)? {
                        timing.median
                    } else {
                        let timing = measure_directed_pair_point(
                            cuda.context(from_idx),
                            cuda.stream(from_idx),
                            dev_ptrs[from_idx],
                            cuda.context(to_idx),
                            cuda.stream(to_idx),
                            dev_ptrs[to_idx],
                            &host_stage,
                            is_p2p,
                            bytes,
                            &options.measure,
                        )?;
                        store.store(&key, &Record::Measured(timing))?;
                        timing.median
                    };
                    pair_samples.push((bytes, seconds));
                }
                let curve = LinkCurve::fit(actual_route, &pair_samples)?;
                links.insert_directed(
                    participants[from_idx].identity.clone(),
                    participants[to_idx].identity.clone(),
                    curve,
                );
            }
        }
    }

    Ok(links)
}

struct CompletedTiming {
    seconds: f64,
}

impl Pending<CollectiveError> for CompletedTiming {
    fn seconds(&self) -> Result<f64, CollectiveError> {
        Ok(self.seconds)
    }

    fn wait(&self) -> Result<(), CollectiveError> {
        Ok(())
    }
}

struct GroupLowLatencyWork<'a> {
    cuda: RefCell<&'a mut CudaCollectiveGroup>,
    graph: CollectiveGraph,
}

impl Work for GroupLowLatencyWork<'_> {
    type Error = CollectiveError;
    type Pending = CompletedTiming;
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        let mut cuda = self.cuda.borrow_mut();
        let CollectiveGraph::Cuda(ref cg) = self.graph else {
            return Ok(CompletedTiming { seconds: 0.0 });
        };
        let start = Instant::now();
        for _ in 0..passes {
            let _ = cuda.launch_low_latency_graph(cg)?;
        }
        cuda.drain_all()?;
        Ok(CompletedTiming {
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    fn calls_per_pass(&self) -> usize {
        self.graph.steps_per_graph().max(1) as usize
    }

    fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        self.calls_per_pass()
    }

    fn clock(&self) -> Option<Self::Clock> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
        unreachable!("clock() is None so gauge() is never called")
    }
}

struct GroupBulkWork<'a> {
    cuda: RefCell<&'a mut CudaCollectiveGroup>,
    dev_ptrs: &'a [u64],
    count: usize,
}

impl Work for GroupBulkWork<'_> {
    type Error = CollectiveError;
    type Pending = CompletedTiming;
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        let mut cuda = self.cuda.borrow_mut();
        let start = Instant::now();
        for _ in 0..passes {
            let flight = cuda.all_reduce_sum(CollectiveDType::Bf16, self.count, self.dev_ptrs)?;
            cuda.drain(flight)?;
        }
        Ok(CompletedTiming {
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    fn calls_per_pass(&self) -> usize {
        1
    }

    fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        1
    }

    fn clock(&self) -> Option<Self::Clock> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
        unreachable!("clock() is None so gauge() is never called")
    }
}

fn measure_group_point(
    cuda: &mut CudaCollectiveGroup,
    dev_ptrs: &[u64],
    bytes: usize,
    low_latency_graph_steps: u32,
    how: &Measure,
) -> Result<Timing, CollectiveError> {
    let count = bytes / CollectiveDType::Bf16.element_bytes();
    if bytes <= DEFAULT_LOW_LATENCY_THRESHOLD_BYTES {
        let graph = CollectiveGraph::Cuda(Box::new(cuda.build_low_latency_graph(
            CollectiveDType::Bf16,
            count,
            dev_ptrs,
            low_latency_graph_steps,
        )?));
        let work = GroupLowLatencyWork {
            cuda: RefCell::new(cuda),
            graph,
        };
        let measurement = measure(work, how, None)?;
        Ok(measurement.timing())
    } else {
        // Warmup once so lazy bulk staging allocation is outside timing.
        let warmup = cuda.all_reduce_sum(CollectiveDType::Bf16, count, dev_ptrs)?;
        cuda.drain(warmup)?;
        let work = GroupBulkWork {
            cuda: RefCell::new(cuda),
            dev_ptrs,
            count,
        };
        let measurement = measure(work, how, None)?;
        Ok(measurement.timing())
    }
}

struct DirectedPairWork<'a> {
    from_ctx: &'a PeerContext,
    from_stream: &'a PeerStream,
    from_ptr: u64,
    to_ctx: &'a PeerContext,
    to_stream: &'a PeerStream,
    to_ptr: u64,
    host_stage: &'a PortableMapped,
    handoff_event: PeerEvent,
    is_p2p: bool,
    bytes: usize,
}

impl Work for DirectedPairWork<'_> {
    type Error = CollectiveError;
    type Pending = CompletedTiming;
    type Clock = ();

    fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        let start = Instant::now();
        for _ in 0..passes {
            if self.is_p2p {
                self.from_ctx.memcpy_peer_async(
                    self.to_ptr,
                    self.to_ctx,
                    self.from_ptr,
                    self.from_ctx,
                    self.bytes,
                    self.from_stream,
                )?;
                self.from_ctx.stream_synchronize(self.from_stream)?;
            } else {
                unsafe {
                    self.from_ctx.memcpy_dtoh_async(
                        self.host_stage.host_ptr(),
                        self.from_ptr,
                        self.bytes,
                        self.from_stream,
                    )?;
                }
                self.from_ctx
                    .event_record(&self.handoff_event, self.from_stream)?;
                self.to_ctx
                    .stream_wait_event(self.to_stream, &self.handoff_event)?;
                unsafe {
                    self.to_ctx.memcpy_htod_async(
                        self.to_ptr,
                        self.host_stage.host_ptr(),
                        self.bytes,
                        self.to_stream,
                    )?;
                }
                self.to_ctx.stream_synchronize(self.to_stream)?;
            }
        }
        Ok(CompletedTiming {
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    fn calls_per_pass(&self) -> usize {
        1
    }

    fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
        self.submit(passes)
    }

    fn cold_calls_per_pass(&self) -> usize {
        1
    }

    fn clock(&self) -> Option<Self::Clock> {
        None
    }

    fn gauge(&self) -> Result<Box<dyn Gauge<Self::Error>>, Self::Error> {
        unreachable!("clock() is None so gauge() is never called")
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_directed_pair_point(
    from_ctx: &PeerContext,
    from_stream: &PeerStream,
    from_ptr: u64,
    to_ctx: &PeerContext,
    to_stream: &PeerStream,
    to_ptr: u64,
    host_stage: &PortableMapped,
    is_p2p: bool,
    bytes: usize,
    how: &Measure,
) -> Result<Timing, CollectiveError> {
    let handoff_event = from_ctx.create_event(false)?;
    let work = DirectedPairWork {
        from_ctx,
        from_stream,
        from_ptr,
        to_ctx,
        to_stream,
        to_ptr,
        host_stage,
        handoff_event,
        is_p2p,
        bytes,
    };
    let measurement = measure(work, how, None)?;
    Ok(measurement.timing())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::group::HostSyncMode;
    use seismic_measure::HeldStore;
    use seismic_topology::{BackendName, PhysicalIdentity};

    #[test]
    fn link_curve_fits_latency_and_bandwidth_across_decades() {
        // Synthetic samples matching Wave 0 probe: t0 = 10 us, B = 14.5 GB/s.
        let true_t0 = 10.0e-6;
        let true_bw = 14.5e9;
        let samples: Vec<(usize, f64)> = DEFAULT_PROBE_PAYLOADS
            .iter()
            .map(|&b| (b, true_t0 + (b as f64) / true_bw))
            .collect();

        let curve = LinkCurve::fit(InterconnectKind::HostStaged, &samples).unwrap();
        assert_eq!(curve.interconnect(), InterconnectKind::HostStaged);
        assert!(
            (curve.latency_seconds() - true_t0).abs() / true_t0 < 1e-6,
            "t0={} vs {}",
            curve.latency_seconds(),
            true_t0
        );
        assert!(
            (curve.bandwidth_bytes_per_sec() - true_bw).abs() / true_bw < 1e-6,
            "bw={} vs {}",
            curve.bandwidth_bytes_per_sec(),
            true_bw
        );
        let pred_10k = curve.seconds(10_240);
        let truth_10k = true_t0 + 10_240.0 / true_bw;
        assert!((pred_10k - truth_10k).abs() / truth_10k < 1e-6);
    }

    #[test]
    fn persistence_keys_distinguish_direction_rank_order_route_and_driver() {
        let id0 = Identity {
            physical: PhysicalIdentity::Uuid([0x01; 16]),
            backend: BackendName::Cuda,
            driver: "cuda driver 12080".into(),
        };
        let id1 = Identity {
            physical: PhysicalIdentity::Uuid([0x02; 16]),
            backend: BackendName::Cuda,
            driver: "cuda driver 12080".into(),
        };

        let store = HeldStore::default();
        let k_01 = LinkRecordKey::Directed(DirectedLinkKey {
            from: id0.clone(),
            to: id1.clone(),
            route: InterconnectKind::HostStaged,
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        let k_10 = LinkRecordKey::Directed(DirectedLinkKey {
            from: id1.clone(),
            to: id0.clone(),
            route: InterconnectKind::HostStaged,
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        assert_ne!(k_01, k_10, "directed link keys must preserve direction");

        let g_01 = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: vec![id0.clone(), id1.clone()],
            transport: CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            },
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        let g_10 = LinkRecordKey::GroupSchedule(GroupScheduleKey {
            ordered_ranks: vec![id1.clone(), id0.clone()],
            transport: CollectiveTransport::HostStaged {
                sync: HostSyncMode::BatchMemOp,
            },
            driver: id0.driver.clone(),
            payload_bytes: 10_240,
        });
        assert_ne!(g_01, g_10, "group schedule keys must preserve rank order");

        let t01 = Timing {
            median: 10.25e-6,
            interval: None,
            samples: 10,
        };
        let t10 = Timing {
            median: 11.50e-6,
            interval: None,
            samples: 10,
        };
        store.store(&k_01, &Record::Measured(t01)).unwrap();
        store.store(&k_10, &Record::Measured(t10)).unwrap();
        assert_eq!(store.load(&k_01).unwrap(), Some(Record::Measured(t01)));
        assert_eq!(store.load(&k_10).unwrap(), Some(Record::Measured(t10)));
    }

    #[test]
    fn two_regime_fit_preserves_crossover_accuracy() {
        // Decode regime (<= 128 KB): t0 = 9.0 us, mapped BW = 10 GB/s
        // Prefill regime (> 128 KB): t0 = 50.0 us, async DMA BW = 25 GB/s
        let dec_t0 = 9.0e-6;
        let dec_bw = 10.0e9;
        let pre_t0 = 50.0e-6;
        let pre_bw = 25.0e9;
        let samples = vec![
            (8 * 1024, dec_t0 + (8 * 1024) as f64 / dec_bw),
            (40 * 1024, dec_t0 + (40 * 1024) as f64 / dec_bw),
            (80 * 1024, dec_t0 + (80 * 1024) as f64 / dec_bw),
            (1024 * 1024, pre_t0 + (1024 * 1024) as f64 / pre_bw),
            (4 * 1024 * 1024, pre_t0 + (4 * 1024 * 1024) as f64 / pre_bw),
            (16 * 1024 * 1024, pre_t0 + (16 * 1024 * 1024) as f64 / pre_bw),
        ];
        let curve = LinkCurve::fit(InterconnectKind::HostStaged, &samples).unwrap();
        // Check decode side (10 KB & 80 KB)
        let pred_10k = curve.seconds(10_240);
        let truth_10k = dec_t0 + 10_240.0 / dec_bw;
        assert!((pred_10k - truth_10k).abs() / truth_10k < 1e-4);
        let pred_80k = curve.seconds(80 * 1024);
        let truth_80k = dec_t0 + (80 * 1024) as f64 / dec_bw;
        assert!((pred_80k - truth_80k).abs() / truth_80k < 1e-4);
        // Check bulk side (2 MB & 16 MB)
        let pred_2m = curve.seconds(2 * 1024 * 1024);
        let truth_2m = pre_t0 + (2 * 1024 * 1024) as f64 / pre_bw;
        assert!((pred_2m - truth_2m).abs() / truth_2m < 1e-4);
        assert!((curve.bandwidth_bytes_per_sec() - pre_bw).abs() / pre_bw < 1e-4);
        // Crossover is derived from the measured intersection (~683 KB), not hardcoded 128 KB.
        let expected_cross = ((pre_t0 - dec_t0) / (1.0 / dec_bw - 1.0 / pre_bw)).round() as usize;
        assert!((curve.crossover_bytes() as isize - expected_cross as isize).abs() <= 1024);
    }

    #[test]
    fn executed_route_overrides_reported_interconnect_on_host_staged_fallback() {
        let host = CollectiveTransport::HostStaged {
            sync: HostSyncMode::BatchMemOp,
        };
        assert_eq!(
            executed_route(InterconnectKind::NvLink, host),
            InterconnectKind::HostStaged
        );
        assert_eq!(
            executed_route(InterconnectKind::PcieP2p, host),
            InterconnectKind::HostStaged
        );
        let p2p = CollectiveTransport::DirectP2p { verified: false };
        assert_eq!(
            executed_route(InterconnectKind::NvLink, p2p),
            InterconnectKind::NvLink
        );
        assert_eq!(
            executed_route(InterconnectKind::PcieP2p, p2p),
            InterconnectKind::PcieP2p
        );
    }
}
