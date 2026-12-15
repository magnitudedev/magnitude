//! Machine-independent orthogonal probe contracts (Category C).
//!
//! Every probe executes its device work through [`crate::measure`],
//! [`crate::HeldClocks`], [`crate::Work`], and fits linear cost models through
//! [`crate::Line`]. No timing loops, clock governors, SKU tables, or hardcoded
//! hardware multipliers live here.
//!
//! Five orthogonal probes cover the physical machine:
//! 1. [`MemoryHierarchyProbe`]: 4 KiB..256 MiB streaming + pointer-chase knee
//!    detector, SLM-vs-L2 classification, and stride-aliasing detection.
//! 2. [`PipeThroughputProbe`]: orthogonal pipe isolation, ALU‖MMA concurrency
//!    `alpha`, CPU thread-scaling plateau `t*`, and frequency-penalty ratio.
//! 3. [`SubmissionQuantumProbe`]: dependent-chain `tau` via [`Line<2>`] and
//!    wall-vs-device SR-IOV timeslice quantum detection.
//! 4. [`InterconnectContentionProbe`]: pairwise `(size, QD)` [`TransferCurve`]
//!    and port-incidence [`PortServiceModel`] construction from physical
//!    [`RoutePortIncidence`] legs and raw multi-participant
//!    [`JointProgressObservation`] records (zero threshold clustering).
//! 5. [`StorageDirectIoProbe`]: random direct I/O `(B, QD)` curve and wide-span
//!    HMB/SLC detector — keeping `probe_extent_bytes` strictly private so a
//!    temporary probe file size is never published as volume capacity.

use crate::clock::HeldClocks;
use crate::line::{Line, LineState, Terms};
use crate::measure::{measure, Measure};
use crate::calibration::{
    CacheKnee, ContentionDomainKey, ContentionPhysics, GigaBytesPerSec, GigaOpsPerSec, Measured,
    MemoryTierPhysics, Microseconds, Nanoseconds, PipeKind, PipeRateMap, CalibrationError, Ratio,
    Seconds, SubmissionPhysics, TransferCurve, TransferRouteKey, TransferSample,
};
use crate::session::Measurement;
use crate::work::Work;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroU32;

/// Errors returned during probe statistical reduction.
#[derive(Clone, Debug, PartialEq)]
pub enum ProbeError {
    /// Required probe samples were missing or empty.
    InsufficientSamples(&'static str),
    /// A probe timing or derived rate was non-positive or non-finite.
    InvalidTiming { context: &'static str, value: f64 },
    /// Port-incidence contention model violation (missing port/route, invalid timestamps, or zero multiplier).
    InvalidPortModel(String),
    /// Underlying profile or line-fitting error.
    Calibration(CalibrationError),
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InsufficientSamples(ctx) => write!(f, "insufficient probe samples for {ctx}"),
            Self::InvalidTiming { context, value } => {
                write!(f, "invalid probe timing in {context}: {value}")
            }
            Self::InvalidPortModel(detail) => write!(f, "invalid port service model: {detail}"),
            Self::Calibration(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for ProbeError {}

impl From<CalibrationError> for ProbeError {
    fn from(err: CalibrationError) -> Self {
        Self::Calibration(err)
    }
}

/// Compute a deterministic SHA-256 provenance fingerprint for a probe reading.
pub fn probe_fingerprint(probe_name: &str, descriptor: &str, samples: u32) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(probe_name.as_bytes());
    hasher.update(b"\0");
    hasher.update(descriptor.as_bytes());
    hasher.update(b"\0");
    hasher.update(samples.to_le_bytes());
    hasher.finalize().into()
}

/// Compute the relative interquartile range `(Q3 - Q1) / median` of `samples`.
/// Returns `None` when fewer than 4 finite samples were collected or the median is non-positive.
pub fn relative_iqr(samples: &[f64]) -> Option<f32> {
    if samples.len() < 4 {
        return None;
    }
    let mut sorted: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if sorted.len() < 4 {
        return None;
    }
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median = if n % 2 == 0 {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    } else {
        sorted[n / 2]
    };
    if !median.is_finite() || median <= 0.0 {
        return None;
    }
    let q1 = sorted[n / 4];
    let q3 = sorted[(3 * n) / 4];
    let rel = ((q3 - q1).max(0.0) / median) as f32;
    if rel.is_finite() && rel >= 0.0 {
        Some(rel)
    } else {
        None
    }
}

/// Combine two optional relative IQRs conservatively (`Some(max)` when either is measured).
fn combine_rel_iqr(a: Option<f32>, b: Option<f32>) -> Option<f32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

/// Equal sample quartiles give a measured zero spread. Only `None` denotes
/// absence of measurements. Fitted models use their own uncertainty rules.
fn validate_optional_rel_iqr(
    field: &'static str,
    rel_iqr: Option<f32>,
) -> Result<Option<f32>, CalibrationError> {
    if let Some(iqr) = rel_iqr {
        if !iqr.is_finite() || iqr < 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field,
                value: f64::from(iqr),
            });
        }
    }
    Ok(rel_iqr)
}

/// Convert a [`Measurement`] into a [`Measured<Seconds>`] per call.
pub fn measurement_to_seconds(
    probe_name: &str,
    descriptor: &str,
    measurement: &Measurement,
) -> Result<Measured<Seconds>, ProbeError> {
    let timing = measurement.timing();
    let sec = timing.median;
    if !sec.is_finite() || sec < 0.0 {
        return Err(ProbeError::InvalidTiming {
            context: "measurement_to_seconds",
            value: sec,
        });
    }
    let rel_iqr = relative_iqr(&measurement.samples);
    let fp = probe_fingerprint(probe_name, descriptor, timing.samples);
    Ok(Measured::from_probe(Seconds(sec), rel_iqr, fp))
}

/// Run a [`Work`] through [`crate::measure`] and wrap its median seconds per call
/// as a [`Measured<Seconds>`].
pub fn measure_work_seconds<W: Work>(
    probe_name: &str,
    descriptor: &str,
    work: W,
    how: &Measure,
    clocks: Option<&mut HeldClocks<W::Clock, W::Error>>,
) -> Result<Measured<Seconds>, W::Error> {
    let m = measure(work, how, clocks)?;
    let timing = m.timing();
    let rel_iqr = relative_iqr(&m.samples);
    let fp = probe_fingerprint(probe_name, descriptor, timing.samples);
    Ok(Measured::from_probe(Seconds(timing.median), rel_iqr, fp))
}

// ---------------------------------------------------------------------------
// 1. MemoryHierarchyProbe
// ---------------------------------------------------------------------------

/// Default power-of-two working-set ladder from 4 KiB to 256 MiB (17 points).
pub const DEFAULT_WORKING_SET_BYTES: [u64; 17] = [
    4 << 10,
    8 << 10,
    16 << 10,
    32 << 10,
    64 << 10,
    128 << 10,
    256 << 10,
    512 << 10,
    1 << 20,
    2 << 20,
    4 << 20,
    8 << 20,
    16 << 20,
    32 << 20,
    64 << 20,
    128 << 20,
    256 << 20,
];

/// Single streaming bandwidth observation at one working-set size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamingPoint {
    pub working_set_bytes: u64,
    pub bw_gbs: Measured<GigaBytesPerSec>,
}

/// Single pointer-chase latency observation at one working-set size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointerChasePoint {
    pub working_set_bytes: u64,
    pub latency_ns: Measured<Nanoseconds>,
}

/// Classification of shared/local memory (SLM) relative to L1/L2 global cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlmClassification {
    /// Dedicated low-latency or higher-bandwidth scratchpad distinct from L2.
    DedicatedScratchpad,
    /// SLM latency and bandwidth track global L2 (unified cache architecture).
    UnifiedWithL2,
}

/// Stride-aliasing detection report across power-of-two byte strides.
#[derive(Clone, Debug, PartialEq)]
pub struct StrideAliasingReport {
    /// Strides (bytes) exhibiting significant slowdown relative to unit/prime stride.
    pub aliased_strides_bytes: Vec<u64>,
    /// Maximum observed slowdown ratio (`stride_time / baseline_time`).
    pub max_slowdown_ratio: f64,
}

/// Machine-independent memory hierarchy probe specification and reducer.
#[derive(Clone, Debug)]
pub struct MemoryHierarchyProbe {
    /// Working-set sizes (bytes) to sweep across streaming and pointer-chase passes.
    pub working_set_bytes: Vec<u64>,
    /// Minimum relative bandwidth drop (`(prev - next) / prev`) flagging a cache knee.
    pub bw_drop_threshold: f64,
    /// Minimum relative pointer-chase latency jump (`(next - prev) / prev`) flagging a cache knee.
    pub latency_jump_threshold: f64,
    /// Minimum slowdown ratio flagging a power-of-two stride as bank/set-aliased.
    pub stride_alias_threshold: f64,
}

impl Default for MemoryHierarchyProbe {
    fn default() -> Self {
        Self {
            working_set_bytes: DEFAULT_WORKING_SET_BYTES.to_vec(),
            bw_drop_threshold: 0.15,
            latency_jump_threshold: 0.25,
            stride_alias_threshold: 1.25,
        }
    }
}

impl MemoryHierarchyProbe {
    /// Time a streaming [`Work`] transferring `bytes_per_call` at `working_set_bytes`.
    pub fn measure_streaming_point<W: Work>(
        &self,
        working_set_bytes: u64,
        bytes_per_call: u64,
        work: W,
        how: &Measure,
        clocks: Option<&mut HeldClocks<W::Clock, W::Error>>,
    ) -> Result<StreamingPoint, W::Error> {
        let desc = format!("stream:ws={working_set_bytes}:bytes={bytes_per_call}");
        let sec = measure_work_seconds("memory_hierarchy", &desc, work, how, clocks)?;
        let bw_gbs = sec.map(|s| {
            let s = s.get();
            GigaBytesPerSec(if s > 0.0 {
                (bytes_per_call as f64) / (s * 1e9)
            } else {
                0.0
            })
        });
        Ok(StreamingPoint {
            working_set_bytes,
            bw_gbs,
        })
    }

    /// Time a pointer-chase [`Work`] executing `hops_per_call` dependent loads at `working_set_bytes`.
    pub fn measure_pointer_chase_point<W: Work>(
        &self,
        working_set_bytes: u64,
        hops_per_call: u64,
        work: W,
        how: &Measure,
        clocks: Option<&mut HeldClocks<W::Clock, W::Error>>,
    ) -> Result<PointerChasePoint, W::Error> {
        let desc = format!("chase:ws={working_set_bytes}:hops={hops_per_call}");
        let sec = measure_work_seconds("memory_hierarchy", &desc, work, how, clocks)?;
        let latency_ns = sec.map(|s| {
            Nanoseconds(if hops_per_call > 0 {
                (s.get() / hops_per_call as f64) * 1e9
            } else {
                0.0
            })
        });
        Ok(PointerChasePoint {
            working_set_bytes,
            latency_ns,
        })
    }

    /// Detect cache-level knees where streaming bandwidth drops or pointer-chase latency jumps.
    pub fn detect_cache_knees(
        &self,
        streaming: &[StreamingPoint],
        chase: &[PointerChasePoint],
    ) -> Vec<CacheKnee> {
        let mut s_sorted = streaming.to_vec();
        s_sorted.sort_by_key(|p| p.working_set_bytes);
        let mut c_sorted = chase.to_vec();
        c_sorted.sort_by_key(|p| p.working_set_bytes);

        let chase_at = |ws: u64| -> Option<Measured<Nanoseconds>> {
            c_sorted
                .iter()
                .min_by_key(|p| p.working_set_bytes.abs_diff(ws))
                .map(|p| p.latency_ns)
        };

        let mut knees = Vec::new();
        for pair in s_sorted.windows(2) {
            let prev = pair[0];
            let next = pair[1];
            let bw_prev = prev.bw_gbs.get().get();
            let bw_next = next.bw_gbs.get().get();
            if !(bw_prev.is_finite() && bw_prev > 0.0 && bw_next.is_finite() && bw_next >= 0.0) {
                continue;
            }
            let drop_ratio = (bw_prev - bw_next) / bw_prev;
            let lat_prev = chase_at(prev.working_set_bytes);
            let lat_next = chase_at(next.working_set_bytes);
            let lat_jump = match (lat_prev, lat_next) {
                (Some(lp), Some(ln)) if lp.get().get() > 0.0 => {
                    (ln.get().get() - lp.get().get()) / lp.get().get()
                }
                _ => 0.0,
            };
            if drop_ratio >= self.bw_drop_threshold || lat_jump >= self.latency_jump_threshold {
                knees.push(CacheKnee {
                    working_set_bytes: prev.working_set_bytes,
                    bw_gbs: prev.bw_gbs,
                    latency_ns: lat_next,
                    bw_drop_ratio: drop_ratio.max(0.0),
                });
            }
        }
        knees
    }

    /// Classify whether shared/local memory is a dedicated scratchpad or unified with L2.
    pub fn detect_slm_vs_l2(
        &self,
        slm_latency_ns: Measured<Nanoseconds>,
        l2_latency_ns: Measured<Nanoseconds>,
        slm_bw_gbs: Measured<GigaBytesPerSec>,
        l2_bw_gbs: Measured<GigaBytesPerSec>,
    ) -> SlmClassification {
        let faster_latency = l2_latency_ns.get().get() > 0.0
            && slm_latency_ns.get().get() < l2_latency_ns.get().get() * 0.75;
        let higher_bw = l2_bw_gbs.get().get() > 0.0
            && slm_bw_gbs.get().get() > l2_bw_gbs.get().get() * 1.25;
        if faster_latency || higher_bw {
            SlmClassification::DedicatedScratchpad
        } else {
            SlmClassification::UnifiedWithL2
        }
    }

    /// Detect power-of-two stride aliasing relative to a baseline unit/prime-stride timing.
    pub fn detect_stride_aliasing(
        &self,
        baseline_ns: Measured<Nanoseconds>,
        stride_timings: &[(u64, Measured<Nanoseconds>)],
    ) -> StrideAliasingReport {
        let base = baseline_ns.get().get();
        if !base.is_finite() || base <= 0.0 {
            return StrideAliasingReport {
                aliased_strides_bytes: Vec::new(),
                max_slowdown_ratio: 1.0,
            };
        }
        let mut aliased = Vec::new();
        let mut max_ratio = 1.0f64;
        for &(stride_bytes, lat) in stride_timings {
            let ratio = lat.get().get() / base;
            if ratio.is_finite() {
                if ratio > max_ratio {
                    max_ratio = ratio;
                }
                if ratio >= self.stride_alias_threshold {
                    aliased.push(stride_bytes);
                }
            }
        }
        aliased.sort_unstable();
        aliased.dedup();
        StrideAliasingReport {
            aliased_strides_bytes: aliased,
            max_slowdown_ratio: max_ratio,
        }
    }

    /// Reduce streaming and optional pointer-chase sweeps into [`MemoryTierPhysics`].
    ///
    /// When `chase` is empty, `unloaded_latency_ns` (and each [`CacheKnee::latency_ns`])
    /// is left as `None` — never fabricated as `Measured(0.0)`.
    pub fn reduce(
        &self,
        streaming: &[StreamingPoint],
        chase: &[PointerChasePoint],
        shared_pool_domain: Option<ContentionDomainKey>,
    ) -> Result<MemoryTierPhysics, ProbeError> {
        if streaming.is_empty() {
            return Err(ProbeError::InsufficientSamples("memory streaming sweep"));
        }
        let sustained = streaming
            .iter()
            .max_by_key(|p| p.working_set_bytes)
            .expect("non-empty streaming")
            .bw_gbs;
        let peak = streaming
            .iter()
            .max_by(|a, b| a.bw_gbs.get().get().total_cmp(&b.bw_gbs.get().get()))
            .expect("non-empty streaming")
            .bw_gbs;
        let unloaded_lat = chase
            .iter()
            .max_by_key(|p| p.working_set_bytes)
            .map(|p| p.latency_ns);
        let knees = self.detect_cache_knees(streaming, chase);
        let tier = MemoryTierPhysics {
            sustained_bw_gbs: sustained,
            peak_bw_gbs: Some(peak),
            unloaded_latency_ns: unloaded_lat,
            cache_knees: knees,
            shared_pool_domain,
        };
        tier.validate()?;
        Ok(tier)
    }

    /// Construct validated [`MemoryTierPhysics`] from a calibrated sustained streaming
    /// bandwidth (GB/s) measured by an on-device probe record (e.g., stored `ExecutorCosts`),
    /// stamping optional measured uncertainty `rel_iqr` (`None` when unmeasured) and a probe fingerprint.
    ///
    /// Leaves `peak_bw_gbs` as `None` (never silently aliasing sustained bandwidth to peak
    /// bandwidth). Use [`Self::from_measured_peak_and_sustained`] when an explicit peak
    /// streaming measurement was also recorded.
    pub fn from_measured_bandwidth(
        sustained_bw_gbs: f64,
        rel_iqr: impl Into<Option<f32>>,
        shared_pool_domain: Option<ContentionDomainKey>,
        descriptor: &str,
    ) -> Result<MemoryTierPhysics, CalibrationError> {
        let rel_iqr = validate_optional_rel_iqr("MemoryTierPhysics.rel_iqr", rel_iqr.into())?;
        let fp = probe_fingerprint("memory_hierarchy_calibrated_bw", descriptor, 1);
        let tier = MemoryTierPhysics {
            sustained_bw_gbs: Measured::from_probe(GigaBytesPerSec(sustained_bw_gbs), rel_iqr, fp),
            peak_bw_gbs: None,
            unloaded_latency_ns: None,
            cache_knees: Vec::new(),
            shared_pool_domain,
        };
        tier.validate()?;
        Ok(tier)
    }

    /// Construct validated [`MemoryTierPhysics`] from separately measured peak and
    /// sustained streaming bandwidths (GB/s), stamping optional measured uncertainty
    /// `rel_iqr` (`None` when unmeasured) and distinct probe fingerprints.
    pub fn from_measured_peak_and_sustained(
        peak_bw_gbs: f64,
        sustained_bw_gbs: f64,
        rel_iqr: impl Into<Option<f32>>,
        shared_pool_domain: Option<ContentionDomainKey>,
        descriptor: &str,
    ) -> Result<MemoryTierPhysics, CalibrationError> {
        let rel_iqr = validate_optional_rel_iqr("MemoryTierPhysics.rel_iqr", rel_iqr.into())?;
        let fp_sustained = probe_fingerprint("memory_hierarchy_sustained_bw", descriptor, 1);
        let fp_peak = probe_fingerprint("memory_hierarchy_peak_bw", descriptor, 1);
        let tier = MemoryTierPhysics {
            sustained_bw_gbs: Measured::from_probe(
                GigaBytesPerSec(sustained_bw_gbs),
                rel_iqr,
                fp_sustained,
            ),
            peak_bw_gbs: Some(Measured::from_probe(
                GigaBytesPerSec(peak_bw_gbs),
                rel_iqr,
                fp_peak,
            )),
            unloaded_latency_ns: None,
            cache_knees: Vec::new(),
            shared_pool_domain,
        };
        tier.validate()?;
        Ok(tier)
    }
}

// ---------------------------------------------------------------------------
// 2. PipeThroughputProbe
// ---------------------------------------------------------------------------

/// Machine-independent compute pipe isolation and concurrency probe.
#[derive(Clone, Debug)]
pub struct PipeThroughputProbe {
    /// Minimum relative throughput gain when scaling threads below which
    /// [`Self::detect_shared_unit_plateau`] declares a shared-unit plateau `t*`.
    pub plateau_marginal_gain: f64,
}

impl Default for PipeThroughputProbe {
    fn default() -> Self {
        Self {
            plateau_marginal_gain: 0.10,
        }
    }
}

impl PipeThroughputProbe {
    /// Measure one orthogonal [`PipeKind`] executing `ops_per_call` independent operations.
    pub fn measure_pipe<W: Work>(
        &self,
        pipe: &PipeKind,
        ops_per_call: f64,
        work: W,
        how: &Measure,
        clocks: Option<&mut HeldClocks<W::Clock, W::Error>>,
    ) -> Result<Measured<GigaOpsPerSec>, W::Error> {
        let desc = format!("pipe:{pipe:?}:ops={ops_per_call}");
        let sec = measure_work_seconds("pipe_throughput", &desc, work, how, clocks)?;
        Ok(sec.map(|s| {
            let s = s.get();
            GigaOpsPerSec(if s > 0.0 { ops_per_call / (s * 1e9) } else { 0.0 })
        }))
    }

    /// Reduce solo ALU time, solo MMA time, and concurrent ALU+MMA time into
    /// overlap factor `alpha` in `[0, 1]`.
    ///
    /// - `T_both == max(T_alu, T_mma)` -> `alpha = 1.0` (perfect dual-issue overlap)
    /// - `T_both == T_alu + T_mma` -> `alpha = 0.0` (strictly serialized)
    pub fn reduce_alu_matrix_concurrency(
        &self,
        alu_solo_s: Measured<Seconds>,
        mma_solo_s: Measured<Seconds>,
        concurrent_s: Measured<Seconds>,
    ) -> Result<Measured<Ratio>, ProbeError> {
        let t_a = alu_solo_s.get().get();
        let t_m = mma_solo_s.get().get();
        let t_b = concurrent_s.get().get();
        for (ctx, val) in [
            ("alu_solo_s", t_a),
            ("mma_solo_s", t_m),
            ("concurrent_s", t_b),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(ProbeError::InvalidTiming {
                    context: ctx,
                    value: val,
                });
            }
        }
        let denom = t_a.min(t_m);
        let alpha = (((t_a + t_m) - t_b) / denom).clamp(0.0, 1.0);
        let rel_iqr = combine_rel_iqr(
            combine_rel_iqr(alu_solo_s.rel_iqr(), mma_solo_s.rel_iqr()),
            concurrent_s.rel_iqr(),
        );
        let fp = probe_fingerprint(
            "pipe_alu_mma_concurrency",
            &format!("{t_a:.6e}:{t_m:.6e}:{t_b:.6e}"),
            3,
        );
        Ok(Measured::from_probe(Ratio(alpha), rel_iqr, fp))
    }

    /// Detect the CPU thread-scaling plateau `t*`: the smallest thread count where
    /// adding more threads yields less than `self.plateau_marginal_gain` relative throughput gain.
    pub fn detect_shared_unit_plateau(
        &self,
        scaling: &[(u32, Measured<GigaOpsPerSec>)],
    ) -> Option<Measured<u32>> {
        if scaling.len() < 2 {
            return None;
        }
        let mut sorted = scaling.to_vec();
        sorted.sort_by_key(|&(threads, _)| threads);
        for pair in sorted.windows(2) {
            let (t_prev, r_prev) = pair[0];
            let (t_next, r_next) = pair[1];
            let p_val = r_prev.get().get();
            if t_next <= t_prev || p_val <= 0.0 {
                continue;
            }
            let rel_gain = (r_next.get().get() - p_val) / p_val;
            if rel_gain < self.plateau_marginal_gain {
                return Some(r_prev.map(|_| t_prev));
            }
        }
        None
    }

    /// Reduce heavy-pipe sustained rate against scalar baseline into a frequency penalty ratio.
    pub fn reduce_freq_penalty(
        &self,
        heavy_rate: Measured<GigaOpsPerSec>,
        baseline_rate: Measured<GigaOpsPerSec>,
    ) -> Result<Measured<Ratio>, ProbeError> {
        let h = heavy_rate.get().get();
        let b = baseline_rate.get().get();
        if !h.is_finite() || h <= 0.0 || !b.is_finite() || b <= 0.0 {
            return Err(ProbeError::InvalidTiming {
                context: "freq_penalty",
                value: h,
            });
        }
        let ratio = (h / b).clamp(0.0, 1.0);
        let rel_iqr = combine_rel_iqr(heavy_rate.rel_iqr(), baseline_rate.rel_iqr());
        let fp = probe_fingerprint("pipe_freq_penalty", &format!("{h:.6e}:{b:.6e}"), 2);
        Ok(Measured::from_probe(Ratio(ratio), rel_iqr, fp))
    }

    /// Assemble a validated [`PipeRateMap`] from measured per-pipe throughputs and
    /// optional concurrency / scaling / frequency-penalty measurements.
    pub fn reduce(
        &self,
        rates_gops: BTreeMap<PipeKind, Measured<GigaOpsPerSec>>,
        alu_matrix_concurrency: Option<Measured<Ratio>>,
        thread_scaling: &[(u32, Measured<GigaOpsPerSec>)],
        freq_penalty_ratio: Option<Measured<Ratio>>,
    ) -> Result<PipeRateMap, ProbeError> {
        if rates_gops.is_empty() {
            return Err(ProbeError::InsufficientSamples("pipe throughput rates"));
        }
        for rate in rates_gops.values() {
            let v = rate.get().get();
            if !v.is_finite() || v <= 0.0 {
                return Err(ProbeError::InvalidTiming {
                    context: "pipe_rate_gops",
                    value: v,
                });
            }
        }
        let shared_unit_plateau = self.detect_shared_unit_plateau(thread_scaling);
        Ok(PipeRateMap {
            rates_gops,
            alu_matrix_concurrency,
            shared_unit_plateau,
            freq_penalty_ratio,
            shared_units: Vec::new(),
        })
    }

    /// Construct a validated [`PipeRateMap`] from empirically measured `(PipeKind, rate_gops)`
    /// probe records, stamping optional measured uncertainty `rel_iqr` (`None` when unmeasured)
    /// and a probe fingerprint.
    pub fn from_measured_rates(
        rates: &[(PipeKind, f64)],
        rel_iqr: impl Into<Option<f32>>,
        descriptor: &str,
    ) -> Result<PipeRateMap, CalibrationError> {
        let rel_iqr = validate_optional_rel_iqr("PipeRateMap.rel_iqr", rel_iqr.into())?;
        let mut rates_gops = BTreeMap::new();
        for (pipe, rate) in rates {
            if !rate.is_finite() || *rate <= 0.0 {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "PipeRateMap.rate_gops",
                    value: *rate,
                });
            }
            let fp = probe_fingerprint(
                "pipe_throughput_calibrated",
                &format!("{descriptor}:{pipe:?}"),
                1,
            );
            rates_gops.insert(
                pipe.clone(),
                Measured::from_probe(GigaOpsPerSec(*rate), rel_iqr, fp),
            );
        }
        Ok(PipeRateMap {
            rates_gops,
            alu_matrix_concurrency: None,
            shared_unit_plateau: None,
            freq_penalty_ratio: None,
            shared_units: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------------------
// 3. SubmissionQuantumProbe
// ---------------------------------------------------------------------------

/// Single dependent-chain timing point (`chain_length` dispatches in one submission).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChainPoint {
    pub chain_length: u32,
    pub total_us: Measured<Microseconds>,
}

/// Paired device-time and host-wall-time observation for SR-IOV / timeslice detection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallVsDevicePoint {
    pub device_us: Measured<Microseconds>,
    pub wall_us: Measured<Microseconds>,
}

/// Machine-independent submission latency and preemption quantum probe.
#[derive(Clone, Debug)]
pub struct SubmissionQuantumProbe {
    /// Minimum relative wall-over-device excess (`(wall - device) / device`) that
    /// flags a preemptive timeslice interruption.
    pub preemption_excess_threshold: f64,
}

impl Default for SubmissionQuantumProbe {
    fn default() -> Self {
        Self {
            preemption_excess_threshold: 0.10,
        }
    }
}

impl SubmissionQuantumProbe {
    /// Measure a dependent chain of `chain_length` minimal dispatches.
    ///
    /// `work` must report `calls_per_pass() == 1` and `cold_calls_per_pass() == 1` so the
    /// session returns total chain duration `t(N) = commit + N * dispatch` rather than
    /// normalizing by `N`.
    pub fn measure_chain_point<W: Work>(
        &self,
        chain_length: u32,
        work: W,
        how: &Measure,
        clocks: Option<&mut HeldClocks<W::Clock, W::Error>>,
    ) -> Result<ChainPoint, W::Error> {
        assert!(
            work.calls_per_pass() == 1 && work.cold_calls_per_pass() == 1,
            "SubmissionQuantumProbe::measure_chain_point requires Work to report 1 call per pass \
             (total chain duration t(N) = commit + N * dispatch), got calls_per_pass={} cold_calls_per_pass={}",
            work.calls_per_pass(),
            work.cold_calls_per_pass(),
        );
        let desc = format!("chain:len={chain_length}");
        let sec = measure_work_seconds("submission_chain", &desc, work, how, clocks)?;
        Ok(ChainPoint {
            chain_length,
            total_us: sec.map(|s| Microseconds(s.get() * 1e6)),
        })
    }

    /// Fit `(cmdbuf_commit_us, dispatch_boundary_us)` from dependent-chain points via [`Line<2>`].
    pub fn reduce_dependent_chain(
        &self,
        points: &[ChainPoint],
    ) -> Result<(Measured<Microseconds>, Measured<Microseconds>), ProbeError> {
        if points.len() < 2 {
            return Err(ProbeError::InsufficientSamples("dependent chain"));
        }
        let mut line = Line::<2>::new();
        let mut max_iqr: Option<f32> = None;
        for pt in points {
            let us = pt.total_us.get().get();
            if !us.is_finite() || us < 0.0 {
                return Err(ProbeError::InvalidTiming {
                    context: "dependent_chain",
                    value: us,
                });
            }
            line.seed([1.0, f64::from(pt.chain_length)], us);
            max_iqr = combine_rel_iqr(max_iqr, pt.total_us.rel_iqr());
        }
        let terms = match line.state().map_err(CalibrationError::from)? {
            LineState::Seeded(t) | LineState::Observed(t) => t,
            LineState::Pending => {
                return Err(ProbeError::InsufficientSamples(
                    "dependent chain (need >= 2 distinct chain lengths)",
                ));
            }
        };
        let fp = probe_fingerprint(
            "submission_chain_fit",
            &format!("n={}", points.len()),
            points.len() as u32,
        );
        let commit_us = Measured::from_probe(Microseconds(terms.fixed()), max_iqr, fp);
        let dispatch_us = Measured::from_probe(Microseconds(terms.slope()), max_iqr, fp);
        Ok((commit_us, dispatch_us))
    }

    /// Detect SR-IOV / preemptive timeslice quantum and duty cycle from paired
    /// `(device_us, wall_us)` observations sorted by ascending `device_us`.
    pub fn detect_timeslice_quantum(
        &self,
        points: &[WallVsDevicePoint],
    ) -> (Option<Measured<Microseconds>>, Option<Measured<Ratio>>) {
        if points.is_empty() {
            return (None, None);
        }
        let mut sorted = points.to_vec();
        sorted.sort_by(|a, b| a.device_us.get().get().total_cmp(&b.device_us.get().get()));

        let mut preempted_quantum: Option<Measured<Microseconds>> = None;
        let mut duties = Vec::new();
        let mut max_iqr: Option<f32> = None;
        for pt in &sorted {
            let dev = pt.device_us.get().get();
            let wall = pt.wall_us.get().get();
            if !(dev.is_finite() && dev > 0.0 && wall.is_finite() && wall >= dev) {
                continue;
            }
            let excess = (wall - dev) / dev;
            if excess >= self.preemption_excess_threshold {
                if preempted_quantum.is_none() {
                    preempted_quantum = Some(pt.device_us);
                }
                duties.push((dev / wall).clamp(0.0, 1.0));
                max_iqr = combine_rel_iqr(
                    max_iqr,
                    combine_rel_iqr(pt.device_us.rel_iqr(), pt.wall_us.rel_iqr()),
                );
            }
        }
        let duty = if duties.is_empty() {
            None
        } else {
            duties.sort_by(f64::total_cmp);
            let med = duties[duties.len() / 2];
            let fp = probe_fingerprint(
                "timeslice_duty_cycle",
                &format!("n={}", duties.len()),
                duties.len() as u32,
            );
            Some(Measured::from_probe(Ratio(med), max_iqr, fp))
        };
        (preempted_quantum, duty)
    }

    /// Reduce dependent-chain, optional graph/barrier timings, and wall-vs-device
    /// observations into [`SubmissionPhysics`].
    pub fn reduce(
        &self,
        chain_points: &[ChainPoint],
        graph_replay_us: Option<Measured<Microseconds>>,
        workgroup_barrier_us: Option<Measured<Microseconds>>,
        wall_vs_device: &[WallVsDevicePoint],
    ) -> Result<SubmissionPhysics, ProbeError> {
        let (cmdbuf_commit_us, dispatch_boundary_us) =
            self.reduce_dependent_chain(chain_points)?;
        let (timeslice_quantum_us, timeslice_duty_cycle) =
            self.detect_timeslice_quantum(wall_vs_device);
        Ok(SubmissionPhysics {
            dispatch_boundary_us,
            cmdbuf_commit_us: Some(cmdbuf_commit_us),
            graph_replay_us,
            workgroup_barrier_us,
            timeslice_quantum_us,
            timeslice_duty_cycle,
        })
    }

    /// Construct validated [`SubmissionPhysics`] from empirically measured dispatch-boundary
    /// and any separately measured command-buffer commit timing (microseconds), with uncertainty
    /// `rel_iqr` (`None` when unmeasured).
    pub fn from_measured_timings(
        dispatch_boundary_us: f64,
        cmdbuf_commit_us: impl Into<Option<f64>>,
        rel_iqr: impl Into<Option<f32>>,
        descriptor: &str,
    ) -> Result<SubmissionPhysics, CalibrationError> {
        let rel_iqr = validate_optional_rel_iqr("SubmissionPhysics.rel_iqr", rel_iqr.into())?;
        if !dispatch_boundary_us.is_finite() || dispatch_boundary_us < 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "SubmissionPhysics.dispatch_boundary_us",
                value: dispatch_boundary_us,
            });
        }
        let cmdbuf_commit_us = cmdbuf_commit_us.into();
        if let Some(invalid) = cmdbuf_commit_us.filter(|v| !v.is_finite() || *v < 0.0) {
            return Err(CalibrationError::InvalidMeasurement {
                field: "SubmissionPhysics.cmdbuf_commit_us",
                value: invalid,
            });
        }
        let fp_disp = probe_fingerprint("submission_dispatch_boundary", descriptor, 1);
        let fp_commit = probe_fingerprint("submission_cmdbuf_commit", descriptor, 1);
        Ok(SubmissionPhysics {
            dispatch_boundary_us: Measured::from_probe(
                Microseconds(dispatch_boundary_us),
                rel_iqr,
                fp_disp,
            ),
            cmdbuf_commit_us: cmdbuf_commit_us.map(|time| Measured::from_probe(
                Microseconds(time), rel_iqr, fp_commit,
            )),
            graph_replay_us: None,
            workgroup_barrier_us: None,
            timeslice_quantum_us: None,
            timeslice_duty_cycle: None,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. InterconnectContentionProbe & Port-Incidence Contention Model
// ---------------------------------------------------------------------------

/// Physical hardware port, memory controller, or interconnect link segment
/// identified by topology discovery (e.g. `"mem-ctrl:m4-unified"`,
/// `"pcie-root:0000:00:01.0"`, `"nvlink:gpu0-gpu1"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub struct PhysicalPortId(pub String);

impl PhysicalPortId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PhysicalPortId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<String> for PhysicalPortId {
    fn from(s: String) -> Self {
        Self(s)
    }
}

impl From<&str> for PhysicalPortId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

/// Direction of physical traffic across a [`PhysicalPortId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
pub enum AccessDirection {
    Read,
    Write,
    Bidirectional,
}

/// One physical demand leg of a directed transfer or kernel memory access.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PortLeg {
    pub port: PhysicalPortId,
    pub direction: AccessDirection,
    /// Aligned sector or transfer granule in bytes.
    pub unit_bytes: NonZeroU32,
    /// Traffic amplification multiplier (e.g. `2` for HostRam read+write staging).
    pub multiplier: u32,
}

impl PortLeg {
    /// Compute aligned physical demand bytes on `self.port` for a transfer of `payload_bytes`.
    pub fn demand_bytes(&self, payload_bytes: u64) -> Result<u64, ProbeError> {
        if self.multiplier == 0 {
            return Err(ProbeError::InvalidPortModel(format!(
                "port leg on '{}' has zero multiplier",
                self.port
            )));
        }
        if payload_bytes == 0 {
            return Ok(0);
        }
        let granule = u64::from(self.unit_bytes.get());
        let aligned = payload_bytes
            .div_ceil(granule)
            .checked_mul(granule)
            .ok_or_else(|| {
                ProbeError::InvalidPortModel(format!(
                    "port leg byte alignment overflow on '{}'",
                    self.port
                ))
            })?;
        aligned.checked_mul(u64::from(self.multiplier)).ok_or_else(|| {
            ProbeError::InvalidPortModel(format!(
                "port leg multiplier overflow on '{}'",
                self.port
            ))
        })
    }
}

/// Route-to-port incidence derived directly from topology authorized paths.
///
/// Incidence is stored per route and NEVER transitively closed into connected
/// components: if `A -> {X}`, `B -> {X, Y}`, and `C -> {Y}`, concurrent `{A, C}`
/// share zero physical ports and incur zero cross-contention.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RoutePortIncidence {
    pub route: TransferRouteKey,
    pub legs: Vec<PortLeg>,
}

impl RoutePortIncidence {
    /// Distinct physical ports traversed by this route.
    pub fn ports(&self) -> BTreeSet<PhysicalPortId> {
        self.legs.iter().map(|leg| leg.port.clone()).collect()
    }
}

/// Raw observed progress of one participant in a concurrent transfer/access set.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ParticipantProgress {
    pub route: TransferRouteKey,
    pub bytes: u64,
    pub start_us: Measured<Microseconds>,
    /// Earliest time a dependent downstream suffix can legally start.
    pub visibility_release_us: Measured<Microseconds>,
    /// Physical port retirement/drain completion time.
    pub drain_complete_us: Measured<Microseconds>,
}

impl ParticipantProgress {
    pub fn validate(&self) -> Result<(), ProbeError> {
        let start = self.start_us.get().get();
        let release = self.visibility_release_us.get().get();
        let drain = self.drain_complete_us.get().get();
        if !start.is_finite() || start < 0.0 {
            return Err(ProbeError::InvalidTiming {
                context: "ParticipantProgress.start_us",
                value: start,
            });
        }
        if !release.is_finite() || release < start {
            return Err(ProbeError::InvalidPortModel(format!(
                "participant {:?} visibility_release_us ({release}) < start_us ({start})",
                self.route
            )));
        }
        if !drain.is_finite() || drain < release {
            return Err(ProbeError::InvalidPortModel(format!(
                "participant {:?} drain_complete_us ({drain}) < visibility_release_us ({release})",
                self.route
            )));
        }
        Ok(())
    }

    pub fn elapsed_visibility_us(&self) -> f64 {
        (self.visibility_release_us.get().get() - self.start_us.get().get()).max(0.0)
    }

    pub fn elapsed_drain_us(&self) -> f64 {
        (self.drain_complete_us.get().get() - self.start_us.get().get()).max(0.0)
    }
}

/// Raw observed joint progress of a concurrent participant set `S` (`|S| >= 2`,
/// including 2-way, 3-way, and k-way saturation), retaining per-participant
/// visibility release order and physical drain retirement.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct JointProgressObservation {
    pub participants: Vec<ParticipantProgress>,
    pub active_ports: BTreeSet<PhysicalPortId>,
    pub initial_residency: crate::floor::ResidencyScope,
}

impl JointProgressObservation {
    pub fn validate(&self) -> Result<(), ProbeError> {
        if self.participants.len() < 2 {
            return Err(ProbeError::InvalidPortModel(format!(
                "JointProgressObservation requires >= 2 concurrent participants, got {}",
                self.participants.len()
            )));
        }
        if self.active_ports.is_empty() {
            return Err(ProbeError::InvalidPortModel(
                "JointProgressObservation must declare at least one active PhysicalPortId".into(),
            ));
        }
        for p in &self.participants {
            p.validate()?;
        }
        Ok(())
    }
}

/// Per-participant release and drain service intervals for a concurrent set `S`.
///
/// When arbitration order for `S` was directly observed in
/// [`PortServiceModel::joint_observations`], `[release_min_us, release_max_us]`
/// reflects the observed per-participant release envelope; when higher-order
/// arbitration is unobserved, `[release_min_us, release_max_us]` retains the
/// full work-conserving arbitration uncertainty `[r_i_preferred, r_i_starved]`.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticipantServiceInterval {
    pub route: TransferRouteKey,
    pub bytes: u64,
    pub release_min_us: f64,
    pub release_max_us: f64,
    pub drain_min_us: f64,
    pub drain_max_us: f64,
    pub arbitration_observed: bool,
}

/// Port-incidence evaluation of a concurrent participant set `S`.
#[derive(Clone, Debug, PartialEq)]
pub struct ConcurrentPortEvaluation {
    pub active_ports: BTreeSet<PhysicalPortId>,
    pub port_demand_bytes: BTreeMap<PhysicalPortId, u64>,
    pub port_service_floor_us: BTreeMap<PhysicalPortId, f64>,
    /// Exact aggregate service floor across active ports:
    /// `max_{p in active_ports} (sum_{i in S} leg_bytes(i, p)) / C_p`.
    pub aggregate_service_floor_us: f64,
    pub participant_intervals: Vec<ParticipantServiceInterval>,
    pub matched_observation_count: usize,
}

/// Directional physical port capacity envelope distinguishing full-duplex
/// Read and Write channels from an optional shared aggregate cap (M3).
///
/// - Separate `read_gbs` and `write_gbs` permit full-duplex overlap:
///   `T >= max(read_bytes / read_gbs, write_bytes / write_gbs)`.
/// - Add `aggregate_gbs` only where physically warranted (simplex link or
///   shared controller where `read + write <= aggregate_gbs < read_gbs + write_gbs`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PortChannelCapacities {
    pub read_gbs: Option<Measured<GigaBytesPerSec>>,
    pub write_gbs: Option<Measured<GigaBytesPerSec>>,
    pub aggregate_gbs: Option<Measured<GigaBytesPerSec>>,
}

impl PortChannelCapacities {
    /// Simplex / shared-aggregate physical port (`read + write + bidir <= aggregate_gbs`).
    pub const fn simplex(aggregate_gbs: Measured<GigaBytesPerSec>) -> Self {
        Self {
            read_gbs: None,
            write_gbs: None,
            aggregate_gbs: Some(aggregate_gbs),
        }
    }

    /// Full-duplex physical port with independent Read and Write channels and no
    /// shared aggregate cap (permits full-duplex overlap).
    pub const fn full_duplex(
        read_gbs: Measured<GigaBytesPerSec>,
        write_gbs: Measured<GigaBytesPerSec>,
    ) -> Self {
        Self {
            read_gbs: Some(read_gbs),
            write_gbs: Some(write_gbs),
            aggregate_gbs: None,
        }
    }

    /// Full-duplex physical port with independent Read/Write channels AND a
    /// physically warranted shared aggregate cap.
    pub const fn full_duplex_with_aggregate(
        read_gbs: Measured<GigaBytesPerSec>,
        write_gbs: Measured<GigaBytesPerSec>,
        aggregate_gbs: Measured<GigaBytesPerSec>,
    ) -> Self {
        Self {
            read_gbs: Some(read_gbs),
            write_gbs: Some(write_gbs),
            aggregate_gbs: Some(aggregate_gbs),
        }
    }

    pub fn validate(&self, port: &PhysicalPortId) -> Result<(), ProbeError> {
        if self.read_gbs.is_none() && self.write_gbs.is_none() && self.aggregate_gbs.is_none() {
            return Err(ProbeError::InvalidPortModel(format!(
                "port '{port}' must specify at least one positive channel capacity"
            )));
        }
        for (ctx, cap) in [
            ("PortChannelCapacities.read_gbs", self.read_gbs),
            ("PortChannelCapacities.write_gbs", self.write_gbs),
            ("PortChannelCapacities.aggregate_gbs", self.aggregate_gbs),
        ] {
            if let Some(m) = cap {
                let bw = m.get().get();
                if !bw.is_finite() || bw <= 0.0 {
                    return Err(ProbeError::InvalidTiming {
                        context: ctx,
                        value: bw,
                    });
                }
            }
        }
        Ok(())
    }

    /// True iff `a` and `b` share a binding physical channel on this port.
    /// On a pure full-duplex port (`aggregate_gbs.is_none()`), `Read` and `Write`
    /// use disjoint channels and do not contend.
    pub fn directions_contend(&self, a: AccessDirection, b: AccessDirection) -> bool {
        if self.aggregate_gbs.is_some() {
            return true;
        }
        a == b || a == AccessDirection::Bidirectional || b == AccessDirection::Bidirectional
    }

    /// Exact physical-service lower bound (microseconds) for directional demands
    /// `(read_bytes, write_bytes, bidir_bytes)` on this port (1 GB/s = 1e3 B/us).
    pub fn service_floor_us(
        &self,
        port: &PhysicalPortId,
        read_bytes: u64,
        write_bytes: u64,
        bidir_bytes: u64,
    ) -> Result<f64, ProbeError> {
        self.validate(port)?;
        let total_bytes = read_bytes
            .checked_add(write_bytes)
            .and_then(|v| v.checked_add(bidir_bytes))
            .ok_or_else(|| {
                ProbeError::InvalidPortModel(format!(
                    "aggregate byte demand overflow on port '{port}'"
                ))
            })?;
        if total_bytes == 0 {
            return Ok(0.0);
        }
        let mut floor_us = 0.0_f64;
        if read_bytes > 0 {
            if let Some(r) = self.read_gbs {
                floor_us = floor_us.max((read_bytes as f64) / (r.get().get() * 1e3));
            } else if self.aggregate_gbs.is_none() {
                return Err(ProbeError::InvalidPortModel(format!(
                    "port '{port}' received Read demand without read_gbs or aggregate_gbs"
                )));
            }
        }
        if write_bytes > 0 {
            if let Some(w) = self.write_gbs {
                floor_us = floor_us.max((write_bytes as f64) / (w.get().get() * 1e3));
            } else if self.aggregate_gbs.is_none() {
                return Err(ProbeError::InvalidPortModel(format!(
                    "port '{port}' received Write demand without write_gbs or aggregate_gbs"
                )));
            }
        }
        if let Some(agg) = self.aggregate_gbs {
            floor_us = floor_us.max((total_bytes as f64) / (agg.get().get() * 1e3));
        } else if let (Some(r), Some(w)) = (self.read_gbs, self.write_gbs) {
            // Pure full-duplex without aggregate cap: total rate <= read_gbs + write_gbs.
            let duplex_sum = r.get().get() + w.get().get();
            floor_us = floor_us.max((total_bytes as f64) / (duplex_sum * 1e3));
        } else if bidir_bytes > 0 {
            return Err(ProbeError::InvalidPortModel(format!(
                "port '{port}' received Bidirectional demand without aggregate_gbs or full-duplex read+write caps"
            )));
        }
        Ok(floor_us)
    }
}

/// Port-incidence service model replacing threshold-clustered scalar contention.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PortServiceModel {
    /// Independent physical port simplex/aggregate capacity bounds (`sum_{i: p in legs(i)} r_i <= C_p`).
    pub port_capacities: BTreeMap<PhysicalPortId, Measured<GigaBytesPerSec>>,
    /// Directional full-duplex (Read/Write + optional shared aggregate) port capacities.
    /// Takes precedence over `port_capacities` for any port registered here.
    #[serde(default)]
    pub directional_capacities: BTreeMap<PhysicalPortId, PortChannelCapacities>,
    /// Route-to-port incidence map (non-transitive).
    pub incidences: BTreeMap<TransferRouteKey, RoutePortIncidence>,
    /// Raw multi-participant observations (2-way, 3-way, k-way) retaining release/arbitration evidence.
    pub joint_observations: Vec<JointProgressObservation>,
}

impl PortServiceModel {
    /// Resolve directional/aggregate channel capacities for `port`.
    pub fn port_channels(&self, port: &PhysicalPortId) -> Option<PortChannelCapacities> {
        self.directional_capacities
            .get(port)
            .copied()
            .or_else(|| self.port_capacities.get(port).copied().map(PortChannelCapacities::simplex))
    }

    /// Validate every port capacity, route leg, and joint progress observation.
    pub fn validate(&self) -> Result<(), ProbeError> {
        for (port, cap) in &self.port_capacities {
            if port.0.trim().is_empty() {
                return Err(ProbeError::InvalidPortModel(
                    "PhysicalPortId must be non-empty".into(),
                ));
            }
            let bw = cap.get().get();
            if !bw.is_finite() || bw <= 0.0 {
                return Err(ProbeError::InvalidTiming {
                    context: "PortServiceModel.port_capacities",
                    value: bw,
                });
            }
        }
        for (port, channels) in &self.directional_capacities {
            if port.0.trim().is_empty() {
                return Err(ProbeError::InvalidPortModel(
                    "PhysicalPortId must be non-empty".into(),
                ));
            }
            channels.validate(port)?;
        }
        for (route_key, inc) in &self.incidences {
            if &inc.route != route_key {
                return Err(ProbeError::InvalidPortModel(format!(
                    "incidence key {route_key:?} disagrees with RoutePortIncidence.route {:?}",
                    inc.route
                )));
            }
            if inc.legs.is_empty() {
                return Err(ProbeError::InvalidPortModel(format!(
                    "route {route_key:?} must declare at least one PortLeg"
                )));
            }
            for leg in &inc.legs {
                if leg.multiplier == 0 {
                    return Err(ProbeError::InvalidPortModel(format!(
                        "route {route_key:?} leg on '{}' has zero multiplier",
                        leg.port
                    )));
                }
                if self.port_channels(&leg.port).is_none() {
                    return Err(ProbeError::InvalidPortModel(format!(
                        "route {route_key:?} references unregistered port '{}'",
                        leg.port
                    )));
                }
            }
        }
        for obs in &self.joint_observations {
            obs.validate()?;
            for port in &obs.active_ports {
                if self.port_channels(port).is_none() {
                    return Err(ProbeError::InvalidPortModel(format!(
                        "joint observation references unregistered port '{port}'"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Register or update a physical port's calibrated aggregate capacity (simplex).
    pub fn register_port(
        &mut self,
        port: PhysicalPortId,
        capacity: Measured<GigaBytesPerSec>,
    ) -> Result<(), ProbeError> {
        if port.0.trim().is_empty() {
            return Err(ProbeError::InvalidPortModel(
                "PhysicalPortId must be non-empty".into(),
            ));
        }
        let bw = capacity.get().get();
        if !bw.is_finite() || bw <= 0.0 {
            return Err(ProbeError::InvalidTiming {
                context: "PortServiceModel.register_port",
                value: bw,
            });
        }
        self.directional_capacities.remove(&port);
        self.port_capacities.insert(port, capacity);
        Ok(())
    }

    /// Register or update a physical port with directional Read/Write channels
    /// and an optional physically warranted shared aggregate cap.
    pub fn register_duplex_port(
        &mut self,
        port: PhysicalPortId,
        channels: PortChannelCapacities,
    ) -> Result<(), ProbeError> {
        if port.0.trim().is_empty() {
            return Err(ProbeError::InvalidPortModel(
                "PhysicalPortId must be non-empty".into(),
            ));
        }
        channels.validate(&port)?;
        self.port_capacities.remove(&port);
        self.directional_capacities.insert(port, channels);
        Ok(())
    }

    /// Register one route's physical port-incidence legs.
    pub fn register_incidence(&mut self, incidence: RoutePortIncidence) -> Result<(), ProbeError> {
        if incidence.legs.is_empty() {
            return Err(ProbeError::InvalidPortModel(format!(
                "route {:?} must declare at least one PortLeg",
                incidence.route
            )));
        }
        for leg in &incidence.legs {
            if leg.multiplier == 0 {
                return Err(ProbeError::InvalidPortModel(format!(
                    "route {:?} leg on '{}' has zero multiplier",
                    incidence.route, leg.port
                )));
            }
            if self.port_channels(&leg.port).is_none() {
                return Err(ProbeError::InvalidPortModel(format!(
                    "route {:?} references unregistered port '{}'",
                    incidence.route, leg.port
                )));
            }
        }
        self.incidences.insert(incidence.route.clone(), incidence);
        Ok(())
    }

    /// Append a validated multi-participant joint progress observation.
    pub fn record_joint_observation(
        &mut self,
        observation: JointProgressObservation,
    ) -> Result<(), ProbeError> {
        observation.validate()?;
        for port in &observation.active_ports {
            if self.port_channels(port).is_none() {
                return Err(ProbeError::InvalidPortModel(format!(
                    "joint observation references unregistered port '{port}'"
                )));
            }
        }
        self.joint_observations.push(observation);
        Ok(())
    }

    /// Compute the exact active physical port set `Union_{i in routes} ports(i)`.
    pub fn active_ports_for_routes<'a>(
        &self,
        routes: impl IntoIterator<Item = &'a TransferRouteKey>,
    ) -> Result<BTreeSet<PhysicalPortId>, ProbeError> {
        let mut active = BTreeSet::new();
        for route in routes {
            let inc = self.incidences.get(route).ok_or_else(|| {
                ProbeError::InvalidPortModel(format!("no RoutePortIncidence registered for {route:?}"))
            })?;
            for leg in &inc.legs {
                active.insert(leg.port.clone());
            }
        }
        Ok(active)
    }

    /// True iff `a` and `b` share at least one physical port directly (never
    /// transitively closed through intermediate routes).
    pub fn routes_share_physical_port(
        &self,
        a: &TransferRouteKey,
        b: &TransferRouteKey,
    ) -> Result<bool, ProbeError> {
        let inc_a = self.incidences.get(a).ok_or_else(|| {
            ProbeError::InvalidPortModel(format!("no RoutePortIncidence registered for {a:?}"))
        })?;
        let inc_b = self.incidences.get(b).ok_or_else(|| {
            ProbeError::InvalidPortModel(format!("no RoutePortIncidence registered for {b:?}"))
        })?;
        let ports_a = inc_a.ports();
        Ok(inc_b.legs.iter().any(|leg| ports_a.contains(&leg.port)))
    }

    /// True iff `a` and `b` contend on a shared directional or aggregate channel.
    /// On a pure full-duplex port (`aggregate_gbs.is_none()`), a `Read`-only leg
    /// and a `Write`-only leg overlap freely and return `false`.
    pub fn routes_contend_on_channel(
        &self,
        a: &TransferRouteKey,
        b: &TransferRouteKey,
    ) -> Result<bool, ProbeError> {
        let inc_a = self.incidences.get(a).ok_or_else(|| {
            ProbeError::InvalidPortModel(format!("no RoutePortIncidence registered for {a:?}"))
        })?;
        let inc_b = self.incidences.get(b).ok_or_else(|| {
            ProbeError::InvalidPortModel(format!("no RoutePortIncidence registered for {b:?}"))
        })?;
        for leg_a in &inc_a.legs {
            let channels = self.port_channels(&leg_a.port).ok_or_else(|| {
                ProbeError::InvalidPortModel(format!(
                    "port '{}' referenced by {a:?} has no registered capacity",
                    leg_a.port
                ))
            })?;
            for leg_b in &inc_b.legs {
                if leg_a.port == leg_b.port
                    && channels.directions_contend(leg_a.direction, leg_b.direction)
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Evaluate port-incidence contention and per-participant release/drain
    /// intervals for a concurrent participant set `S = [(route_i, bytes_i)]`.
    ///
    /// - Active port constraints are derived strictly from `Union_{i in S} legs(i)`:
    ///   disjoint concurrent routes pay zero cross-contention even when a bridge
    ///   route exists elsewhere in `self.incidences`.
    /// - Full-duplex ports (`directional_capacities` without `aggregate_gbs`)
    ///   keep `Read` and `Write` channels independent; adding `aggregate_gbs`
    ///   enforces the shared aggregate cap only where physically warranted.
    /// - Monotone in `S` and in byte counts: adding a participant or increasing
    ///   bytes can never lower `aggregate_service_floor_us` or any port's floor.
    /// - When matching `joint_observations` exist for `S`, per-participant
    ///   visibility release order and drain completion are preserved directly.
    /// - When higher-order arbitration is unobserved for contending channels, the
    ///   full work-conserving uncertainty interval `[solo_min_us, starved_us]` is
    ///   retained explicitly (`arbitration_observed = false`).
    pub fn evaluate_concurrent_set(
        &self,
        participants: &[(TransferRouteKey, u64)],
    ) -> Result<ConcurrentPortEvaluation, ProbeError> {
        if participants.is_empty() {
            return Ok(ConcurrentPortEvaluation {
                active_ports: BTreeSet::new(),
                port_demand_bytes: BTreeMap::new(),
                port_service_floor_us: BTreeMap::new(),
                aggregate_service_floor_us: 0.0,
                participant_intervals: Vec::new(),
                matched_observation_count: 0,
            });
        }

        // Track `(read_bytes, write_bytes, bidir_bytes)` per physical port.
        let mut active_ports = BTreeSet::new();
        let mut port_dir_bytes: BTreeMap<PhysicalPortId, (u64, u64, u64)> = BTreeMap::new();
        let mut solo_min_us = Vec::with_capacity(participants.len());
        let mut participant_legs: Vec<Vec<(PhysicalPortId, AccessDirection)>> =
            Vec::with_capacity(participants.len());

        for (route, bytes) in participants {
            let inc = self.incidences.get(route).ok_or_else(|| {
                ProbeError::InvalidPortModel(format!("no RoutePortIncidence registered for {route:?}"))
            })?;
            let mut per_port_solo: BTreeMap<PhysicalPortId, (u64, u64, u64)> = BTreeMap::new();
            let mut p_legs = Vec::with_capacity(inc.legs.len());
            for leg in &inc.legs {
                let channels = self.port_channels(&leg.port).ok_or_else(|| {
                    ProbeError::InvalidPortModel(format!(
                        "port '{}' referenced by {route:?} has no registered capacity",
                        leg.port
                    ))
                })?;
                channels.validate(&leg.port)?;
                let leg_bytes = leg.demand_bytes(*bytes)?;
                let add_dir = |slot: &mut (u64, u64, u64), dir: AccessDirection, n: u64, ctx: &str|
                    -> Result<(), ProbeError> {
                    let target = match dir {
                        AccessDirection::Read => &mut slot.0,
                        AccessDirection::Write => &mut slot.1,
                        AccessDirection::Bidirectional => &mut slot.2,
                    };
                    *target = target.checked_add(n).ok_or_else(|| {
                        ProbeError::InvalidPortModel(format!("{ctx} overflow on port '{}'", leg.port))
                    })?;
                    Ok(())
                };
                add_dir(
                    port_dir_bytes.entry(leg.port.clone()).or_default(),
                    leg.direction,
                    leg_bytes,
                    "aggregate byte demand",
                )?;
                add_dir(
                    per_port_solo.entry(leg.port.clone()).or_default(),
                    leg.direction,
                    leg_bytes,
                    "solo byte demand",
                )?;
                p_legs.push((leg.port.clone(), leg.direction));
                active_ports.insert(leg.port.clone());
            }
            let mut p_solo_us = 0.0_f64;
            for (port, (r, w, b)) in per_port_solo {
                let channels = self.port_channels(&port).expect("validated port");
                let us = channels.service_floor_us(&port, r, w, b)?;
                if us > p_solo_us {
                    p_solo_us = us;
                }
            }
            solo_min_us.push(p_solo_us);
            participant_legs.push(p_legs);
        }

        let mut port_demand_bytes: BTreeMap<PhysicalPortId, u64> = BTreeMap::new();
        let mut port_service_floor_us = BTreeMap::new();
        let mut aggregate_service_floor_us = 0.0_f64;
        for (port, &(r, w, b)) in &port_dir_bytes {
            let channels = self.port_channels(port).expect("validated port");
            let total = r
                .checked_add(w)
                .and_then(|v| v.checked_add(b))
                .ok_or_else(|| {
                    ProbeError::InvalidPortModel(format!(
                        "aggregate byte demand overflow on port '{port}'"
                    ))
                })?;
            let floor_us = channels.service_floor_us(port, r, w, b)?;
            if floor_us > aggregate_service_floor_us {
                aggregate_service_floor_us = floor_us;
            }
            port_demand_bytes.insert(port.clone(), total);
            port_service_floor_us.insert(port.clone(), floor_us);
        }

        // Canonical multiset signature of the concurrent participant set `S`.
        let mut target_sig: Vec<(TransferRouteKey, u64)> = participants.to_vec();
        target_sig.sort();

        // Collect all matching joint progress observations for exact concurrent set `S`.
        let mut obs_release_bounds: Vec<Option<(f64, f64)>> = vec![None; participants.len()];
        let mut obs_drain_bounds: Vec<Option<(f64, f64)>> = vec![None; participants.len()];
        let mut matched_observation_count = 0usize;

        for obs in &self.joint_observations {
            if obs.participants.len() != participants.len() {
                continue;
            }
            let mut obs_sig: Vec<(TransferRouteKey, u64)> = obs
                .participants
                .iter()
                .map(|p| (p.route.clone(), p.bytes))
                .collect();
            obs_sig.sort();
            if obs_sig != target_sig {
                continue;
            }
            matched_observation_count += 1;
            let mut by_key: BTreeMap<(&TransferRouteKey, u64), Vec<(f64, f64)>> = BTreeMap::new();
            for p in &obs.participants {
                by_key
                    .entry((&p.route, p.bytes))
                    .or_default()
                    .push((p.elapsed_visibility_us(), p.elapsed_drain_us()));
            }
            for (idx, (route, bytes)) in participants.iter().enumerate() {
                if let Some(samples) = by_key.get(&(route, *bytes)) {
                    for &(rel_us, drain_us) in samples {
                        obs_release_bounds[idx] = Some(match obs_release_bounds[idx] {
                            Some((lo, hi)) => (lo.min(rel_us), hi.max(rel_us)),
                            None => (rel_us, rel_us),
                        });
                        obs_drain_bounds[idx] = Some(match obs_drain_bounds[idx] {
                            Some((lo, hi)) => (lo.min(drain_us), hi.max(drain_us)),
                            None => (drain_us, drain_us),
                        });
                    }
                }
            }
        }

        let mut participant_intervals = Vec::with_capacity(participants.len());
        for (idx, (route, bytes)) in participants.iter().enumerate() {
            let solo = solo_min_us[idx];
            // A participant contends iff some OTHER participant shares a binding
            // channel on one of its legs (respecting pure full-duplex Read||Write).
            let mut contends_with_other = false;
            let mut starved = solo;
            for (port, dir) in &participant_legs[idx] {
                let channels = self.port_channels(port).expect("validated port");
                let other_contends = participant_legs
                    .iter()
                    .enumerate()
                    .any(|(j, other_legs)| {
                        j != idx
                            && other_legs.iter().any(|(op, odir)| {
                                op == port && channels.directions_contend(*dir, *odir)
                            })
                    });
                if other_contends {
                    contends_with_other = true;
                    let (r, w, b) = port_dir_bytes[port];
                    let channel_starved = if channels.aggregate_gbs.is_some()
                        || *dir == AccessDirection::Bidirectional
                    {
                        port_service_floor_us[port]
                    } else {
                        match dir {
                            AccessDirection::Read => {
                                channels.service_floor_us(port, r, 0, b)?
                            }
                            AccessDirection::Write => {
                                channels.service_floor_us(port, 0, w, b)?
                            }
                            AccessDirection::Bidirectional => port_service_floor_us[port],
                        }
                    };
                    if channel_starved > starved {
                        starved = channel_starved;
                    }
                }
            }

            let (release_min_us, release_max_us, drain_min_us, drain_max_us, arbitration_observed) =
                if !contends_with_other {
                    // Completely isolated on all binding channels: zero cross-contention.
                    (solo, solo, solo, solo, true)
                } else if let (Some((r_lo, r_hi)), Some((d_lo, d_hi))) =
                    (obs_release_bounds[idx], obs_drain_bounds[idx])
                {
                    let r_min = r_lo.max(solo);
                    let r_max = r_hi.max(r_min);
                    let d_min = d_lo.max(r_min);
                    let d_max = d_hi.max(d_min);
                    (r_min, r_max, d_min, d_max, true)
                } else {
                    // Unobserved shared-channel arbitration: retain full work-conserving
                    // uncertainty interval `[r_i_preferred, r_i_starved]`.
                    (solo, starved, solo, starved, false)
                };

            participant_intervals.push(ParticipantServiceInterval {
                route: route.clone(),
                bytes: *bytes,
                release_min_us,
                release_max_us,
                drain_min_us,
                drain_max_us,
                arbitration_observed,
            });
        }

        Ok(ConcurrentPortEvaluation {
            active_ports,
            port_demand_bytes,
            port_service_floor_us,
            aggregate_service_floor_us,
            participant_intervals,
            matched_observation_count,
        })
    }
}

/// Machine-independent interconnect curve and port-incidence contention probe.
#[derive(Clone, Copy, Debug, Default)]
pub struct InterconnectContentionProbe;

impl InterconnectContentionProbe {
    /// Measure one `(transfer_bytes, queue_depth)` sample along a directed route.
    pub fn measure_transfer_sample<W: Work>(
        &self,
        route: &TransferRouteKey,
        transfer_bytes: u64,
        queue_depth: u32,
        work: W,
        how: &Measure,
        clocks: Option<&mut HeldClocks<W::Clock, W::Error>>,
    ) -> Result<TransferSample, W::Error> {
        let desc = format!(
            "xfer:{}->{}:bytes={transfer_bytes}:qd={queue_depth}",
            route.src, route.dst
        );
        let sec = measure_work_seconds("interconnect_transfer", &desc, work, how, clocks)?;
        let latency_us = sec.map(|s| Microseconds(s.get() * 1e6));
        let achieved_bw_gbs = sec.map(|s| {
            let s = s.get();
            GigaBytesPerSec(if s > 0.0 {
                (transfer_bytes as f64) / (s * 1e9)
            } else {
                0.0
            })
        });
        Ok(TransferSample {
            transfer_bytes,
            queue_depth,
            latency_us,
            achieved_bw_gbs,
        })
    }

    /// Assemble and validate a [`PortServiceModel`] directly from calibrated
    /// port aggregate capacities, topology-derived [`RoutePortIncidence`] legs,
    /// and raw multi-participant [`JointProgressObservation`] records.
    pub fn build_port_service_model(
        port_capacities: BTreeMap<PhysicalPortId, Measured<GigaBytesPerSec>>,
        incidences: Vec<RoutePortIncidence>,
        joint_observations: Vec<JointProgressObservation>,
    ) -> Result<PortServiceModel, ProbeError> {
        let mut model = PortServiceModel::default();
        for (port, cap) in port_capacities {
            model.register_port(port, cap)?;
        }
        for inc in incidences {
            model.register_incidence(inc)?;
        }
        for obs in joint_observations {
            model.record_joint_observation(obs)?;
        }
        model.validate()?;
        Ok(model)
    }

    fn build_transfer_curve_from_two_regime_terms(
        decode: Terms<2>,
        prefill: Terms<2>,
        regime_threshold_bytes: usize,
        bus_domain: Option<ContentionDomainKey>,
        sample_bytes: &[usize],
        descriptor: &str,
        rel_iqr: Option<f32>,
    ) -> TransferCurve {
        let mut sorted_sizes: Vec<usize> = sample_bytes.iter().copied().filter(|&b| b > 0).collect();
        if !sorted_sizes.is_empty() && regime_threshold_bytes > 0 {
            sorted_sizes.push(regime_threshold_bytes);
            if let Some(next) = regime_threshold_bytes.checked_add(1) {
                sorted_sizes.push(next);
            }
        }
        sorted_sizes.sort_unstable();
        sorted_sizes.dedup();

        let sample_count = sorted_sizes.len().min(u32::MAX as usize) as u32;
        let fp = probe_fingerprint("interconnect_two_regime_terms", descriptor, sample_count);
        let mut samples = Vec::with_capacity(sorted_sizes.len());
        for bytes in sorted_sizes {
            let terms = if bytes <= regime_threshold_bytes {
                decode
            } else {
                prefill
            };
            let seconds = terms.at([1.0, bytes as f64]);
            if !seconds.is_finite() || seconds <= 0.0 {
                continue;
            }
            let latency_us = seconds * 1e6;
            let achieved_bw_gbs = (bytes as f64) / (seconds * 1e9);
            if !achieved_bw_gbs.is_finite() || achieved_bw_gbs <= 0.0 {
                continue;
            }
            samples.push(TransferSample {
                transfer_bytes: bytes as u64,
                queue_depth: 1,
                latency_us: Measured::from_probe(
                    crate::calibration::Microseconds(latency_us),
                    rel_iqr,
                    fp,
                ),
                achieved_bw_gbs: Measured::from_probe(
                    crate::calibration::GigaBytesPerSec(achieved_bw_gbs),
                    rel_iqr,
                    fp,
                ),
            });
        }
        TransferCurve {
            samples,
            bus_domain,
        }
    }

    /// Construct a [`TransferCurve`] from calibrated two-regime linear cost models
    /// (`decode` for `bytes <= regime_threshold_bytes`, `prefill` above) with an
    /// explicit positive relative uncertainty `rel_iqr`, anchoring both sides of
    /// the regime boundary (`regime_threshold_bytes` and `regime_threshold_bytes + 1`)
    /// so log-linear interpolation never blurs across the regime switch.
    pub fn transfer_curve_from_two_regime_terms_with_uncertainty(
        decode: Terms<2>,
        prefill: Terms<2>,
        regime_threshold_bytes: usize,
        bus_domain: Option<ContentionDomainKey>,
        sample_bytes: &[usize],
        descriptor: &str,
        rel_iqr: f32,
    ) -> Result<TransferCurve, CalibrationError> {
        if !rel_iqr.is_finite() || rel_iqr <= 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "TransferCurve.rel_iqr",
                value: f64::from(rel_iqr),
            });
        }
        Ok(Self::build_transfer_curve_from_two_regime_terms(
            decode,
            prefill,
            regime_threshold_bytes,
            bus_domain,
            sample_bytes,
            descriptor,
            Some(rel_iqr),
        ))
    }

    /// Construct a [`TransferCurve`] from calibrated two-regime linear cost models
    /// (`decode` for `bytes <= regime_threshold_bytes`, `prefill` above) without
    /// fabricating a synthetic `rel_iqr` (`rel_iqr = None`).
    pub fn transfer_curve_from_two_regime_terms(
        decode: Terms<2>,
        prefill: Terms<2>,
        regime_threshold_bytes: usize,
        bus_domain: Option<ContentionDomainKey>,
        sample_bytes: &[usize],
        descriptor: &str,
    ) -> TransferCurve {
        Self::build_transfer_curve_from_two_regime_terms(
            decode,
            prefill,
            regime_threshold_bytes,
            bus_domain,
            sample_bytes,
            descriptor,
            None,
        )
    }

    fn build_contention_physics_from_bandwidth(
        peak_bw_gbs: f64,
        joint_contention_eta: f64,
        member_routes: Vec<TransferRouteKey>,
        descriptor: &str,
        rel_iqr: Option<f32>,
    ) -> Result<ContentionPhysics, CalibrationError> {
        let fp = probe_fingerprint(
            "interconnect_contention_domain",
            descriptor,
            member_routes.len().max(1).min(u32::MAX as usize) as u32,
        );
        let physics = ContentionPhysics {
            peak_bw_gbs: Measured::from_probe(
                crate::calibration::GigaBytesPerSec(peak_bw_gbs),
                rel_iqr,
                fp,
            ),
            joint_contention_eta: Measured::from_probe(
                crate::calibration::Ratio(joint_contention_eta),
                rel_iqr,
                fp,
            ),
            effective_aggregate_bw_gbs: None,
            member_routes,
            port_service_model: None,
        };
        physics.validate()?;
        Ok(physics)
    }

    /// Construct validated [`ContentionPhysics`] from calibrated aggregate peak bandwidth
    /// (GB/s), joint contention retention factor `eta` in `(0, 1]`, and explicit positive
    /// relative uncertainty `rel_iqr`.
    pub fn contention_physics_from_bandwidth_with_uncertainty(
        peak_bw_gbs: f64,
        joint_contention_eta: f64,
        member_routes: Vec<TransferRouteKey>,
        descriptor: &str,
        rel_iqr: f32,
    ) -> Result<ContentionPhysics, CalibrationError> {
        if !rel_iqr.is_finite() || rel_iqr <= 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "ContentionPhysics.rel_iqr",
                value: f64::from(rel_iqr),
            });
        }
        Self::build_contention_physics_from_bandwidth(
            peak_bw_gbs,
            joint_contention_eta,
            member_routes,
            descriptor,
            Some(rel_iqr),
        )
    }

    /// Construct validated [`ContentionPhysics`] from calibrated aggregate peak bandwidth
    /// (GB/s) and joint contention retention factor `eta` in `(0, 1]` without fabricating
    /// a synthetic `rel_iqr` (`rel_iqr = None`).
    pub fn contention_physics_from_bandwidth(
        peak_bw_gbs: f64,
        joint_contention_eta: f64,
        member_routes: Vec<TransferRouteKey>,
        descriptor: &str,
    ) -> Result<ContentionPhysics, CalibrationError> {
        Self::build_contention_physics_from_bandwidth(
            peak_bw_gbs,
            joint_contention_eta,
            member_routes,
            descriptor,
            None,
        )
    }
}

// ---------------------------------------------------------------------------
// 5. StorageDirectIoProbe
// ---------------------------------------------------------------------------

/// Single random direct-I/O observation at a given working span size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpanLatencyPoint {
    pub span_bytes: u64,
    pub latency_us: Measured<Microseconds>,
}

/// Wide-span HMB / drive-DRAM / SLC cache detection report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HmbSpanReport {
    /// Span size (bytes) where random-read latency jumped above the cached tier,
    /// or `None` if latency stayed flat across the probed span.
    pub detected_cache_span_bytes: Option<u64>,
    pub cached_latency_us: Measured<Microseconds>,
    pub uncached_latency_us: Measured<Microseconds>,
}

/// Machine-independent direct-I/O storage probe specification and reducer.
///
/// # Invariant (volume capacity isolation)
///
/// `probe_extent_bytes` is strictly private to the probe's temporary file
/// allocation and is NEVER published or exported as volume capacity. Volume
/// capacity is owned exclusively by OS topology discovery.
#[derive(Clone, Debug)]
pub struct StorageDirectIoProbe {
    /// Private extent size (bytes) of the temporary direct-I/O probe file.
    probe_extent_bytes: u64,
    /// Block sizes (bytes) to sweep.
    pub block_sizes: Vec<u64>,
    /// Queue depths to sweep.
    pub queue_depths: Vec<u32>,
    /// Minimum relative latency jump flagging an HMB / SLC cache span boundary.
    pub hmb_latency_jump_threshold: f64,
}

impl StorageDirectIoProbe {
    /// Construct a direct-I/O probe whose temporary file extent is `probe_extent_bytes`.
    pub fn new(probe_extent_bytes: u64) -> Self {
        assert!(
            probe_extent_bytes > 0,
            "invariant violated: probe_extent_bytes must be > 0"
        );
        Self {
            probe_extent_bytes,
            block_sizes: vec![4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20],
            queue_depths: vec![1, 4, 16, 64],
            hmb_latency_jump_threshold: 0.30,
        }
    }

    /// Extent (bytes) used strictly for sizing the probe's own temporary file.
    pub fn probe_file_extent_bytes(&self) -> u64 {
        self.probe_extent_bytes
    }

    /// Measure one random direct-I/O `(block_bytes, queue_depth)` point.
    pub fn measure_random_io_point<W: Work>(
        &self,
        block_bytes: u64,
        queue_depth: u32,
        work: W,
        how: &Measure,
        clocks: Option<&mut HeldClocks<W::Clock, W::Error>>,
    ) -> Result<TransferSample, W::Error> {
        let desc = format!("direct_io:b={block_bytes}:qd={queue_depth}");
        let sec = measure_work_seconds("storage_direct_io", &desc, work, how, clocks)?;
        let latency_us = sec.map(|s| Microseconds(s.get() * 1e6));
        let achieved_bw_gbs = sec.map(|s| {
            let s = s.get();
            GigaBytesPerSec(if s > 0.0 {
                (block_bytes as f64) / (s * 1e9)
            } else {
                0.0
            })
        });
        Ok(TransferSample {
            transfer_bytes: block_bytes,
            queue_depth,
            latency_us,
            achieved_bw_gbs,
        })
    }

    /// Detect the HMB / drive-DRAM / SLC cache boundary from a wide-span sweep.
    pub fn detect_hmb_span(
        &self,
        span_points: &[SpanLatencyPoint],
    ) -> Result<HmbSpanReport, ProbeError> {
        if span_points.is_empty() {
            return Err(ProbeError::InsufficientSamples("HMB span sweep"));
        }
        let mut sorted = span_points.to_vec();
        sorted.sort_by_key(|p| p.span_bytes);

        let mut detected = None;
        for pair in sorted.windows(2) {
            let prev = pair[0];
            let next = pair[1];
            let p_lat = prev.latency_us.get().get();
            let n_lat = next.latency_us.get().get();
            if p_lat > 0.0 && (n_lat - p_lat) / p_lat >= self.hmb_latency_jump_threshold {
                detected = Some(prev.span_bytes);
                break;
            }
        }
        Ok(HmbSpanReport {
            detected_cache_span_bytes: detected,
            cached_latency_us: sorted[0].latency_us,
            uncached_latency_us: sorted[sorted.len() - 1].latency_us,
        })
    }

    /// Reduce measured direct-I/O samples into a [`TransferCurve`].
    pub fn reduce_curve(
        &self,
        samples: Vec<TransferSample>,
        bus_domain: Option<ContentionDomainKey>,
    ) -> Result<TransferCurve, ProbeError> {
        if samples.is_empty() {
            return Err(ProbeError::InsufficientSamples("storage direct I/O samples"));
        }
        Ok(TransferCurve {
            samples,
            bus_domain,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::StoreKey;

    #[test]
    fn memory_hierarchy_probe_detects_knees_slm_and_stride_aliasing() {
        let probe = MemoryHierarchyProbe::default();
        let streaming = vec![
            StreamingPoint { working_set_bytes: 32 << 10, bw_gbs: Measured::for_test(GigaBytesPerSec(4000.0)) },
            StreamingPoint { working_set_bytes: 256 << 10, bw_gbs: Measured::for_test(GigaBytesPerSec(3800.0)) },
            StreamingPoint { working_set_bytes: 4 << 20, bw_gbs: Measured::for_test(GigaBytesPerSec(1800.0)) },
            StreamingPoint { working_set_bytes: 64 << 20, bw_gbs: Measured::for_test(GigaBytesPerSec(400.0)) },
            StreamingPoint { working_set_bytes: 256 << 20, bw_gbs: Measured::for_test(GigaBytesPerSec(390.0)) },
        ];
        let chase = vec![
            PointerChasePoint { working_set_bytes: 32 << 10, latency_ns: Measured::for_test(Nanoseconds(2.0)) },
            PointerChasePoint { working_set_bytes: 256 << 10, latency_ns: Measured::for_test(Nanoseconds(4.0)) },
            PointerChasePoint { working_set_bytes: 4 << 20, latency_ns: Measured::for_test(Nanoseconds(18.0)) },
            PointerChasePoint { working_set_bytes: 64 << 20, latency_ns: Measured::for_test(Nanoseconds(95.0)) },
            PointerChasePoint { working_set_bytes: 256 << 20, latency_ns: Measured::for_test(Nanoseconds(100.0)) },
        ];
        let tier = probe.reduce(&streaming, &chase, None).unwrap();
        assert_eq!(tier.sustained_bw_gbs.get().get(), 390.0);
        assert_eq!(tier.unloaded_latency_ns.unwrap().get().get(), 100.0);
        assert!(tier.cache_knees.len() >= 2);
        assert_eq!(tier.cache_knees[0].working_set_bytes, 32 << 10);
        assert!(tier.cache_knees[0].latency_ns.is_some());

        // Missing pointer-chase latency MUST remain None (never fabricated as Measured(0.0)).
        let unchased = probe.reduce(&streaming, &[], None).unwrap();
        assert!(unchased.unloaded_latency_ns.is_none());
        assert!(unchased.little_law_bdp_bytes().is_none());
        assert!(!unchased.cache_knees.is_empty());
        assert!(unchased.cache_knees.iter().all(|k| k.latency_ns.is_none()));

        // SLM vs L2 classification.
        assert_eq!(
            probe.detect_slm_vs_l2(
                Measured::for_test(Nanoseconds(3.0)),
                Measured::for_test(Nanoseconds(18.0)),
                Measured::for_test(GigaBytesPerSec(3500.0)),
                Measured::for_test(GigaBytesPerSec(1800.0)),
            ),
            SlmClassification::DedicatedScratchpad
        );
        assert_eq!(
            probe.detect_slm_vs_l2(
                Measured::for_test(Nanoseconds(17.0)),
                Measured::for_test(Nanoseconds(18.0)),
                Measured::for_test(GigaBytesPerSec(1850.0)),
                Measured::for_test(GigaBytesPerSec(1800.0)),
            ),
            SlmClassification::UnifiedWithL2
        );

        // Stride aliasing detection.
        let alias = probe.detect_stride_aliasing(
            Measured::for_test(Nanoseconds(10.0)),
            &[
                (64, Measured::for_test(Nanoseconds(10.2))),
                (4096, Measured::for_test(Nanoseconds(22.0))),
                (8192, Measured::for_test(Nanoseconds(10.5))),
            ],
        );
        assert_eq!(alias.aliased_strides_bytes, vec![4096]);
        assert!((alias.max_slowdown_ratio - 2.2).abs() < 1e-9);
    }

    #[test]
    fn pipe_throughput_probe_reduces_concurrency_and_thread_plateau() {
        let probe = PipeThroughputProbe::default();

        // Perfect overlap: T_alu=10, T_mma=10, T_both=10 -> alpha = 1.0.
        let full = probe
            .reduce_alu_matrix_concurrency(
                Measured::for_test(Seconds(10.0)),
                Measured::for_test(Seconds(10.0)),
                Measured::for_test(Seconds(10.0)),
            )
            .unwrap();
        assert!((full.get().get() - 1.0).abs() < 1e-9);

        // Serialized: T_alu=10, T_mma=10, T_both=20 -> alpha = 0.0.
        let none = probe
            .reduce_alu_matrix_concurrency(
                Measured::for_test(Seconds(10.0)),
                Measured::for_test(Seconds(10.0)),
                Measured::for_test(Seconds(20.0)),
            )
            .unwrap();
        assert!(none.get().get().abs() < 1e-9);

        // Thread scaling plateau: saturates at 4 threads (shared SME/AMX unit).
        let plateau = probe
            .detect_shared_unit_plateau(&[
                (1, Measured::for_test(GigaOpsPerSec(100.0))),
                (2, Measured::for_test(GigaOpsPerSec(195.0))),
                (4, Measured::for_test(GigaOpsPerSec(380.0))),
                (8, Measured::for_test(GigaOpsPerSec(390.0))),
            ])
            .unwrap();
        assert_eq!(plateau.get(), 4);
    }

    #[test]
    fn submission_quantum_probe_fits_tau_and_detects_sriov_preemption() {
        let probe = SubmissionQuantumProbe::default();
        // commit = 15 us, dispatch tau = 2.5 us.
        let chain = vec![
            ChainPoint { chain_length: 1, total_us: Measured::for_test(Microseconds(17.5)) },
            ChainPoint { chain_length: 10, total_us: Measured::for_test(Microseconds(40.0)) },
            ChainPoint { chain_length: 100, total_us: Measured::for_test(Microseconds(265.0)) },
        ];
        let wall_vs_dev = vec![
            WallVsDevicePoint { device_us: Measured::for_test(Microseconds(500.0)), wall_us: Measured::for_test(Microseconds(510.0)) },
            WallVsDevicePoint { device_us: Measured::for_test(Microseconds(2000.0)), wall_us: Measured::for_test(Microseconds(4000.0)) },
            WallVsDevicePoint { device_us: Measured::for_test(Microseconds(4000.0)), wall_us: Measured::for_test(Microseconds(8000.0)) },
        ];
        let phys = probe.reduce(&chain, None, None, &wall_vs_dev).unwrap();
        assert!((phys.cmdbuf_commit_us.unwrap().get().get() - 15.0).abs() < 1e-6);
        assert!((phys.dispatch_boundary_us.get().get() - 2.5).abs() < 1e-6);
        assert_eq!(phys.timeslice_quantum_us.unwrap().get().get(), 2000.0);
        assert!((phys.timeslice_duty_cycle.unwrap().get().get() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn port_service_model_preserves_non_transitivity_monotonicity_and_release_order() {
        let port_x = PhysicalPortId::from("pcie-root:0000:00:01.0");
        let port_y = PhysicalPortId::from("nvlink:gpu0-gpu1");
        let route_a = TransferRouteKey::new(StoreKey::from("host-ram"), StoreKey::from("vram:0"));
        let route_b = TransferRouteKey::new(StoreKey::from("host-ram"), StoreKey::from("vram:1"));
        let route_c = TransferRouteKey::new(StoreKey::from("vram:0"), StoreKey::from("vram:1"));

        let unit_64 = NonZeroU32::new(64).unwrap();
        let mut caps = BTreeMap::new();
        caps.insert(port_x.clone(), Measured::for_test(GigaBytesPerSec(100.0)));
        caps.insert(port_y.clone(), Measured::for_test(GigaBytesPerSec(200.0)));

        // Non-transitive topology: A -> {X}, B -> {X, Y}, C -> {Y}.
        let incidences = vec![
            RoutePortIncidence {
                route: route_a.clone(),
                legs: vec![PortLeg {
                    port: port_x.clone(),
                    direction: AccessDirection::Write,
                    unit_bytes: unit_64,
                    multiplier: 1,
                }],
            },
            RoutePortIncidence {
                route: route_b.clone(),
                legs: vec![
                    PortLeg {
                        port: port_x.clone(),
                        direction: AccessDirection::Read,
                        unit_bytes: unit_64,
                        multiplier: 1,
                    },
                    PortLeg {
                        port: port_y.clone(),
                        direction: AccessDirection::Write,
                        unit_bytes: unit_64,
                        multiplier: 1,
                    },
                ],
            },
            RoutePortIncidence {
                route: route_c.clone(),
                legs: vec![PortLeg {
                    port: port_y.clone(),
                    direction: AccessDirection::Bidirectional,
                    unit_bytes: unit_64,
                    multiplier: 1,
                }],
            },
        ];

        // Observe asymmetric arbitration order for {A, B} (1 MiB each on 100 GB/s port X):
        // A is released early at 12 us while B drains at 22 us.
        let obs_ab = JointProgressObservation {
            participants: vec![
                ParticipantProgress {
                    route: route_a.clone(),
                    bytes: 1_000_000,
                    start_us: Measured::for_test(Microseconds(0.0)),
                    visibility_release_us: Measured::for_test(Microseconds(12.0)),
                    drain_complete_us: Measured::for_test(Microseconds(12.0)),
                },
                ParticipantProgress {
                    route: route_b.clone(),
                    bytes: 1_000_000,
                    start_us: Measured::for_test(Microseconds(0.0)),
                    visibility_release_us: Measured::for_test(Microseconds(22.0)),
                    drain_complete_us: Measured::for_test(Microseconds(22.0)),
                },
            ],
            active_ports: BTreeSet::from([port_x.clone(), port_y.clone()]),
            initial_residency: crate::floor::ResidencyScope::ColdDram,
        };

        let model = InterconnectContentionProbe::build_port_service_model(
            caps,
            incidences,
            vec![obs_ab],
        )
        .expect("valid port service model");

        // 1. Non-transitivity: A overlaps B and B overlaps C, yet A and C are disjoint!
        assert!(model.routes_share_physical_port(&route_a, &route_b).unwrap());
        assert!(model.routes_share_physical_port(&route_b, &route_c).unwrap());
        assert!(!model.routes_share_physical_port(&route_a, &route_c).unwrap());

        // 2. Concurrent {A, C} (1 MB each): A takes 10 us on X, C takes 5 us on Y; ZERO cross-contention.
        let eval_ac = model
            .evaluate_concurrent_set(&[(route_a.clone(), 1_000_000), (route_c.clone(), 1_000_000)])
            .unwrap();
        assert!((eval_ac.aggregate_service_floor_us - 10.0).abs() < 1e-6);
        assert!((eval_ac.participant_intervals[0].release_min_us - 10.0).abs() < 1e-6);
        assert!((eval_ac.participant_intervals[0].release_max_us - 10.0).abs() < 1e-6);
        assert!((eval_ac.participant_intervals[1].release_min_us - 5.0).abs() < 1e-6);
        assert!((eval_ac.participant_intervals[1].release_max_us - 5.0).abs() < 1e-6);
        assert!(eval_ac.participant_intervals.iter().all(|p| p.arbitration_observed));

        // 3. Observed {A, B}: preserves asymmetric release order (A @ 12 us, B @ 22 us).
        let eval_ab = model
            .evaluate_concurrent_set(&[(route_a.clone(), 1_000_000), (route_b.clone(), 1_000_000)])
            .unwrap();
        assert_eq!(eval_ab.matched_observation_count, 1);
        assert!((eval_ab.aggregate_service_floor_us - 20.0).abs() < 1e-6);
        assert!((eval_ab.participant_intervals[0].release_min_us - 12.0).abs() < 1e-6);
        assert!((eval_ab.participant_intervals[1].release_min_us - 22.0).abs() < 1e-6);
        assert!(eval_ab.participant_intervals.iter().all(|p| p.arbitration_observed));

        // 4. Unobserved 3-way {A, B, C}: monotone aggregate floor >= {A, B} and >= {A, C},
        //    retaining full work-conserving arbitration uncertainty intervals.
        let eval_abc = model
            .evaluate_concurrent_set(&[
                (route_a.clone(), 1_000_000),
                (route_b.clone(), 1_000_000),
                (route_c.clone(), 1_000_000),
            ])
            .unwrap();
        assert_eq!(eval_abc.matched_observation_count, 0);
        assert!(eval_abc.aggregate_service_floor_us >= eval_ab.aggregate_service_floor_us);
        assert!(eval_abc.aggregate_service_floor_us >= eval_ac.aggregate_service_floor_us);
        // C shares port Y with B (2 MB total @ 200 GB/s = 10 us starved vs 5 us solo).
        let c_interval = &eval_abc.participant_intervals[2];
        assert!(!c_interval.arbitration_observed);
        assert!((c_interval.release_min_us - 5.0).abs() < 1e-6);
        assert!((c_interval.release_max_us - 10.0).abs() < 1e-6);
    }

    #[test]
    fn measured_zero_iqr_is_distinct_from_missing_or_invalid_samples() {
        let tier = |iqr: Option<f32>| MemoryHierarchyProbe::from_measured_bandwidth(
            300.0, iqr, None, "observed-stream",
        );
        let zero = relative_iqr(&[300.0; 5]);
        assert_eq!(zero, Some(0.0));
        assert_eq!(tier(zero).unwrap().sustained_bw_gbs.rel_iqr(), zero);
        assert_eq!(tier(None).unwrap().sustained_bw_gbs.rel_iqr(), None);
        for invalid in [-0.25, f32::NAN, f32::INFINITY] {
            assert!(tier(Some(invalid)).is_err());
        }
    }

    #[test]
    fn fitted_transfer_curves_and_contention_physics_never_stamp_zero_rel_iqr() {
        let decode = Terms::new([1e-5, 1e-10]).unwrap();
        let prefill = Terms::new([2e-5, 5e-11]).unwrap();
        let curve = InterconnectContentionProbe::transfer_curve_from_two_regime_terms(
            decode,
            prefill,
            131_072,
            None,
            &[4096, 1_048_576],
            "test-fitted",
        );
        assert!(!curve.samples.is_empty());
        for s in &curve.samples {
            assert!(s.latency_us.rel_iqr().is_none());
            assert!(s.achieved_bw_gbs.rel_iqr().is_none());
        }

        let err = InterconnectContentionProbe::transfer_curve_from_two_regime_terms_with_uncertainty(
            decode,
            prefill,
            131_072,
            None,
            &[4096],
            "test-zero-iqr",
            0.0,
        )
        .unwrap_err();
        assert!(matches!(err, CalibrationError::InvalidMeasurement { .. }));

        let custom_curve =
            InterconnectContentionProbe::transfer_curve_from_two_regime_terms_with_uncertainty(
                decode,
                prefill,
                131_072,
                None,
                &[4096],
                "test-custom-iqr",
                0.08,
            )
            .unwrap();
        assert!((custom_curve.samples[0].latency_us.rel_iqr().unwrap() - 0.08).abs() < 1e-6);

        let phys = InterconnectContentionProbe::contention_physics_from_bandwidth(
            200.0,
            0.85,
            Vec::new(),
            "test-bw",
        )
        .unwrap();
        assert!(phys.peak_bw_gbs.rel_iqr().is_none());
        assert!(phys.joint_contention_eta.rel_iqr().is_none());

        let err_bw =
            InterconnectContentionProbe::contention_physics_from_bandwidth_with_uncertainty(
                200.0,
                0.85,
                Vec::new(),
                "test-bw-zero",
                0.0,
            )
            .unwrap_err();
        assert!(matches!(err_bw, CalibrationError::InvalidMeasurement { .. }));
    }

    #[test]
    fn storage_direct_io_probe_detects_hmb_span_without_exposing_capacity() {
        let probe = StorageDirectIoProbe::new(512 << 20);
        assert_eq!(probe.probe_file_extent_bytes(), 512 << 20);
        let spans = vec![
            SpanLatencyPoint { span_bytes: 16 << 20, latency_us: Measured::for_test(Microseconds(18.0)) },
            SpanLatencyPoint { span_bytes: 64 << 20, latency_us: Measured::for_test(Microseconds(19.0)) },
            SpanLatencyPoint { span_bytes: 256 << 20, latency_us: Measured::for_test(Microseconds(75.0)) },
            SpanLatencyPoint { span_bytes: 1 << 30, latency_us: Measured::for_test(Microseconds(80.0)) },
        ];
        let report = probe.detect_hmb_span(&spans).unwrap();
        assert_eq!(report.detected_cache_span_bytes, Some(64 << 20));
        assert_eq!(report.cached_latency_us.get().get(), 18.0);
        assert_eq!(report.uncached_latency_us.get().get(), 80.0);
    }

    #[test]
    fn submission_quantum_probe_chain_1_vs_8_recovers_exact_commit_and_dispatch_us() {
        struct ChainWork {
            total_seconds: f64,
            calls_per_pass: usize,
        }
        struct ChainPending(f64);
        impl crate::Pending<String> for ChainPending {
            fn seconds(&self) -> Result<f64, String> {
                Ok(self.0)
            }
            fn wait(&self) -> Result<(), String> {
                Ok(())
            }
        }
        struct NoopGauge;
        impl crate::Gauge<String> for NoopGauge {
            fn submit(&self, _passes: usize) -> Result<Box<dyn crate::Pending<String>>, String> {
                Ok(Box::new(ChainPending(1e-9)))
            }
        }
        impl crate::Work for ChainWork {
            type Error = String;
            type Pending = ChainPending;
            type Clock = ();

            fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
                Ok(ChainPending(self.total_seconds * passes.max(1) as f64))
            }
            fn calls_per_pass(&self) -> usize {
                self.calls_per_pass
            }
            fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
                self.submit(passes)
            }
            fn cold_calls_per_pass(&self) -> usize {
                self.calls_per_pass
            }
            fn clock(&self) -> Option<Self::Clock> {
                None
            }
            fn gauge(&self) -> Result<Box<dyn crate::Gauge<Self::Error>>, Self::Error> {
                Ok(Box::new(NoopGauge))
            }
        }

        // t(N) = 2.0 us + 3.0 us * N => t(1) = 5.0 us, t(8) = 26.0 us.
        let probe = SubmissionQuantumProbe::default();
        let how = crate::Measure {
            stop: crate::Stop::Count(std::num::NonZeroUsize::new(3).expect("non-zero")),
            min_sample_seconds: 0.0,
        };
        let c1 = probe
            .measure_chain_point(
                1,
                ChainWork {
                    total_seconds: 5.0e-6,
                    calls_per_pass: 1,
                },
                &how,
                None,
            )
            .expect("chain(1)");
        let c8 = probe
            .measure_chain_point(
                8,
                ChainWork {
                    total_seconds: 26.0e-6,
                    calls_per_pass: 1,
                },
                &how,
                None,
            )
            .expect("chain(8)");
        assert!((c1.total_us.get().get() - 5.0).abs() < 1e-9);
        assert!((c8.total_us.get().get() - 26.0).abs() < 1e-9);

        let (commit_us, dispatch_us) = probe
            .reduce_dependent_chain(&[c1, c8])
            .expect("reduce chain(1, 8)");
        assert!(
            (commit_us.get().get() - 2.0).abs() < 1e-9,
            "expected commit_us == 2.0, got {}",
            commit_us.get().get()
        );
        assert!(
            (dispatch_us.get().get() - 3.0).abs() < 1e-9,
            "expected dispatch_us == 3.0, got {}",
            dispatch_us.get().get()
        );
    }

    #[test]
    #[should_panic(expected = "requires Work to report 1 call per pass")]
    fn submission_quantum_probe_rejects_work_normalizing_by_chain_length() {
        struct BadChainWork;
        struct BadPending(f64);
        impl crate::Pending<String> for BadPending {
            fn seconds(&self) -> Result<f64, String> {
                Ok(self.0)
            }
            fn wait(&self) -> Result<(), String> {
                Ok(())
            }
        }
        struct NoopGauge;
        impl crate::Gauge<String> for NoopGauge {
            fn submit(&self, _passes: usize) -> Result<Box<dyn crate::Pending<String>>, String> {
                Ok(Box::new(BadPending(1e-9)))
            }
        }
        impl crate::Work for BadChainWork {
            type Error = String;
            type Pending = BadPending;
            type Clock = ();

            fn submit(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
                Ok(BadPending(26.0e-6 * passes.max(1) as f64))
            }
            fn calls_per_pass(&self) -> usize {
                8
            }
            fn submit_cold(&self, passes: usize) -> Result<Self::Pending, Self::Error> {
                self.submit(passes)
            }
            fn cold_calls_per_pass(&self) -> usize {
                8
            }
            fn clock(&self) -> Option<Self::Clock> {
                None
            }
            fn gauge(&self) -> Result<Box<dyn crate::Gauge<Self::Error>>, Self::Error> {
                Ok(Box::new(NoopGauge))
            }
        }

        let probe = SubmissionQuantumProbe::default();
        let how = crate::Measure {
            stop: crate::Stop::Count(std::num::NonZeroUsize::new(3).expect("non-zero")),
            min_sample_seconds: 0.0,
        };
        let _ = probe.measure_chain_point(8, BadChainWork, &how, None);
    }

    #[test]
    fn duplex_vs_simplex_port_channels_permit_read_write_overlap_and_enforce_aggregate_cap_only_when_warranted() {
        let port = PhysicalPortId::from("pcie-link:0");
        let r_read = TransferRouteKey::new(StoreKey::from("host-ram"), StoreKey::from("vram:0"));
        let r_write = TransferRouteKey::new(StoreKey::from("vram:0"), StoreKey::from("host-ram"));
        let unit = NonZeroU32::new(64).unwrap();

        let make_model = |channels: PortChannelCapacities| {
            let mut m = PortServiceModel::default();
            m.register_duplex_port(port.clone(), channels).unwrap();
            m.register_incidence(RoutePortIncidence {
                route: r_read.clone(),
                legs: vec![PortLeg {
                    port: port.clone(),
                    direction: AccessDirection::Read,
                    unit_bytes: unit,
                    multiplier: 1,
                }],
            })
            .unwrap();
            m.register_incidence(RoutePortIncidence {
                route: r_write.clone(),
                legs: vec![PortLeg {
                    port: port.clone(),
                    direction: AccessDirection::Write,
                    unit_bytes: unit,
                    multiplier: 1,
                }],
            })
            .unwrap();
            m
        };

        let bytes = 1_000_000u64; // 1 MB
        let cap_100 = Measured::for_test(GigaBytesPerSec(100.0));
        let cap_160 = Measured::for_test(GigaBytesPerSec(160.0));

        // 1. Pure full-duplex (100 GB/s Read, 100 GB/s Write, no aggregate cap):
        //    Read (10 us) and Write (10 us) overlap freely => aggregate floor = 10 us, zero contention!
        let duplex = make_model(PortChannelCapacities::full_duplex(cap_100, cap_100));
        assert!(!duplex.routes_contend_on_channel(&r_read, &r_write).unwrap());
        let eval_duplex = duplex
            .evaluate_concurrent_set(&[(r_read.clone(), bytes), (r_write.clone(), bytes)])
            .unwrap();
        assert!((eval_duplex.aggregate_service_floor_us - 10.0).abs() < 1e-9);
        assert!(eval_duplex.participant_intervals.iter().all(|p| p.arbitration_observed));
        assert!((eval_duplex.participant_intervals[0].release_max_us - 10.0).abs() < 1e-9);

        // 2. Full-duplex with physically warranted shared aggregate cap = 160 GB/s:
        //    2 MB / 160 GB/s = 12.5 us binds above 10 us per-direction floor!
        let capped = make_model(PortChannelCapacities::full_duplex_with_aggregate(
            cap_100, cap_100, cap_160,
        ));
        assert!(capped.routes_contend_on_channel(&r_read, &r_write).unwrap());
        let eval_capped = capped
            .evaluate_concurrent_set(&[(r_read.clone(), bytes), (r_write.clone(), bytes)])
            .unwrap();
        assert!((eval_capped.aggregate_service_floor_us - 12.5).abs() < 1e-9);
        assert!(eval_capped.participant_intervals.iter().all(|p| !p.arbitration_observed));
        assert!((eval_capped.participant_intervals[0].release_max_us - 12.5).abs() < 1e-9);

        // 3. Simplex port (100 GB/s shared aggregate only):
        //    Read + Write serialize on shared bus => 2 MB / 100 GB/s = 20.0 us!
        let simplex = make_model(PortChannelCapacities::simplex(cap_100));
        assert!(simplex.routes_contend_on_channel(&r_read, &r_write).unwrap());
        let eval_simplex = simplex
            .evaluate_concurrent_set(&[(r_read.clone(), bytes), (r_write.clone(), bytes)])
            .unwrap();
        assert!((eval_simplex.aggregate_service_floor_us - 20.0).abs() < 1e-9);
    }
}
