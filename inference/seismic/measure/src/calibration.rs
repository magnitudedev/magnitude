//! Typed measurement provenance ([`Measured`], [`Acquired`]), orthogonal probe
//! output contracts, and the single-owner [`MeasuredCeilings`] interface for
//! feeding `DeviceSpec` calibration and [`crate::floor::FloorLedger`].
//!
//! # Single-owner calibration (no competing profile)
//!
//! `seismic-measure` owns measurement provenance and probe reduction, **never**
//! a competing device profile that duplicates `DeviceSpec`. Probes emit
//! structured physics readings ([`MemoryTierPhysics`], [`PipeRateMap`],
//! [`SubmissionPhysics`], [`TransferCurve`], [`ContentionPhysics`]) that
//! populate `DeviceSpec`'s single-owner calibration and `seismic-io` link/bus
//! curves. [`crate::floor::FloorLedger`] queries measured hardware ceilings
//! through the [`MeasuredCeilings`] trait, which returns strictly
//! [`Measured<T>`] values so unmeasured, analytical, or API-reported peaks
//! cannot enter floor computation at compile time.

use crate::line::{InvalidLine, Line, LineState, Terms};
use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Errors returned when validating or querying calibrated hardware physics.
#[derive(Clone, Debug, PartialEq)]
pub enum CalibrationError {
    /// A referenced store has no measured memory-tier physics.
    MissingStore(StoreKey),
    /// A referenced store has sustained bandwidth recorded but no separately
    /// measured peak bandwidth ceiling (`MemoryTierPhysics::peak_bw_gbs`).
    MissingStorePeakBandwidth(StoreKey),
    /// A referenced executor has no measured pipe/submission physics.
    MissingExecutor(ExecutorKey),
    /// A referenced pipe kind has no measured throughput on an executor.
    MissingPipeRate {
        executor: ExecutorKey,
        pipe: PipeKind,
    },
    /// A referenced directed transfer route `(src, dst)` has no measured curve.
    MissingRoute { src: StoreKey, dst: StoreKey },
    /// A referenced contention domain has no measured contention physics.
    MissingContentionDomain(ContentionDomainKey),
    /// A nonempty transfer produced a non-positive or non-finite duration.
    ZeroTimeNonemptyTransfer {
        src: StoreKey,
        dst: StoreKey,
        transfer_bytes: u64,
    },
    /// A measured physical quantity violated its domain invariant (e.g., `<= 0` or non-finite).
    InvalidMeasurement { field: &'static str, value: f64 },
    /// A transfer curve did not have enough independent points to fit a line.
    UnderdeterminedCurve { src: StoreKey, dst: StoreKey },
    /// Fitting a transfer curve line failed due to invalid point timings.
    InvalidCurveLine(InvalidLine),
}

impl fmt::Display for CalibrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingStore(store) => {
                write!(f, "no measured memory-tier physics for store '{store}'")
            }
            Self::MissingStorePeakBandwidth(store) => {
                write!(f, "no measured peak bandwidth ceiling for store '{store}'")
            }
            Self::MissingExecutor(exec) => write!(f, "no measured executor physics for '{exec}'"),
            Self::MissingPipeRate { executor, pipe } => {
                write!(
                    f,
                    "no measured throughput for pipe {pipe:?} on executor '{executor}'"
                )
            }
            Self::MissingRoute { src, dst } => {
                write!(f, "no measured transfer curve for route '{src}' -> '{dst}'")
            }
            Self::MissingContentionDomain(domain) => {
                write!(f, "no measured contention physics for domain '{domain}'")
            }
            Self::ZeroTimeNonemptyTransfer {
                src,
                dst,
                transfer_bytes,
            } => write!(
                f,
                "transfer '{src}' -> '{dst}' of {transfer_bytes} bytes produced non-positive or non-finite time"
            ),
            Self::InvalidMeasurement { field, value } => {
                write!(f, "invalid measured value for {field}: {value}")
            }
            Self::UnderdeterminedCurve { src, dst } => {
                write!(
                    f,
                    "transfer curve '{src}' -> '{dst}' has too few independent points to fit a line"
                )
            }
            Self::InvalidCurveLine(err) => write!(f, "invalid transfer curve line: {err}"),
        }
    }
}

impl std::error::Error for CalibrationError {}

impl From<InvalidLine> for CalibrationError {
    fn from(err: InvalidLine) -> Self {
        Self::InvalidCurveLine(err)
    }
}

/// A value obtained strictly from on-device probe measurement (or deserialized
/// from a persisted calibration record).
///
/// Fields are private so raw literals or API-reported numbers cannot be
/// fabricated as [`Measured<T>`] outside probe reduction, store
/// deserialization, or `#[cfg(test)]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Measured<T> {
    value: T,
    rel_iqr: Option<f32>,
    fingerprint: [u8; 32],
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Measured<T> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawMeasured<U> {
            value: U,
            #[serde(default)]
            rel_iqr: Option<f32>,
            fingerprint: [u8; 32],
        }
        let raw = RawMeasured::<T>::deserialize(deserializer)?;
        if let Some(iqr) = raw.rel_iqr {
            if !iqr.is_finite() || iqr < 0.0 {
                return Err(serde::de::Error::custom(format!(
                    "Measured.rel_iqr must be finite and >= 0, got {}",
                    iqr
                )));
            }
        }
        Ok(Self {
            value: raw.value,
            rel_iqr: raw.rel_iqr,
            fingerprint: raw.fingerprint,
        })
    }
}

impl<T> Measured<T> {
    /// Construct a [`Measured<T>`] from probe reduction.
    ///
    /// Pass `rel_iqr: None` when sample dispersion was not measured (never
    /// fabricate a positive dispersion constant).
    pub fn from_probe(value: T, rel_iqr: Option<f32>, fingerprint: [u8; 32]) -> Self {
        if let Some(iqr) = rel_iqr {
            assert!(
                iqr.is_finite() && iqr >= 0.0,
                "invariant violated: Measured.rel_iqr must be finite and >= 0, got {iqr}"
            );
        }
        Self {
            value,
            rel_iqr,
            fingerprint,
        }
    }

    /// Transform the measured value while preserving its uncertainty and probe fingerprint.
    pub(crate) fn map<U>(self, f: impl FnOnce(T) -> U) -> Measured<U> {
        Measured {
            value: f(self.value),
            rel_iqr: self.rel_iqr,
            fingerprint: self.fingerprint,
        }
    }

    /// Borrow the measured value.
    pub fn value(&self) -> &T {
        &self.value
    }

    /// Copy the measured value.
    pub fn get(&self) -> T
    where
        T: Copy,
    {
        self.value
    }

    /// Relative interquartile range (`(Q3 - Q1) / median`) of the probe samples,
    /// or `None` when sample dispersion was not measured.
    pub fn rel_iqr(&self) -> Option<f32> {
        self.rel_iqr
    }

    /// SHA-256 fingerprint of the probe configuration and identity that produced this value.
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }

    /// Symmetric empirical interval `(lo, nominal, hi)` derived from `(value, rel_iqr)`
    /// for feeding `DeviceSpec`'s `EmpiricalRateInterval::try_known`.
    ///
    /// Returns `None` if `rel_iqr` was not measured or `nominal` is non-finite or negative.
    pub fn empirical_interval_bounds(&self, to_f64: impl FnOnce(&T) -> f64) -> Option<(f64, f64, f64)> {
        let rel_iqr = self.rel_iqr?;
        let nominal = to_f64(&self.value);
        if !nominal.is_finite() || nominal < 0.0 {
            return None;
        }
        let half_spread = 0.5 * f64::from(rel_iqr) * nominal;
        let lo = (nominal - half_spread).max(0.0);
        let hi = nominal + half_spread;
        if lo.is_finite() && hi.is_finite() && lo <= nominal && nominal <= hi {
            Some((lo, nominal, hi))
        } else {
            None
        }
    }

    /// Test-only constructor for unit tests inside `seismic-measure`.
    #[cfg(test)]
    pub(crate) fn for_test(value: T) -> Self {
        Self {
            value,
            rel_iqr: Some(0.01),
            fingerprint: [0xA5; 32],
        }
    }
}

/// Acquisition state of a hardware quantity: measured on-device, bounded
/// analytically, or unknown.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Acquired<T> {
    Measured(Measured<T>),
    AnalyticalBound { upper_bound: T },
    Unknown,
}

impl<T> Acquired<T> {
    /// Returns the measured value if and only if it was empirically measured.
    pub fn as_measured(&self) -> Option<&Measured<T>> {
        match self {
            Self::Measured(m) => Some(m),
            Self::AnalyticalBound { .. } | Self::Unknown => None,
        }
    }

    /// Returns `true` when backed by an empirical [`Measured<T>`].
    pub fn is_measured(&self) -> bool {
        matches!(self, Self::Measured(_))
    }
}

macro_rules! string_key {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(String);

        impl $name {
            pub fn new(key: impl Into<String>) -> Self {
                Self(key.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.to_owned())
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

string_key!(
    /// Stable cross-process identifier for a physical memory/storage store
    /// (aligned with `seismic-topology`'s `StoreIdentity::Display`, e.g.
    /// `"host-ram"`, `"device-memory:pci:0000:01:00.0"`, `"volume:..."`).
    StoreKey
);

string_key!(
    /// Stable cross-process identifier for an executor (e.g. `"cuda:0"`,
    /// `"metal:0"`, `"vulkan:0"`, `"cpu:0"`).
    ExecutorKey
);

string_key!(
    /// Stable cross-process identifier for a physical contention domain
    /// (e.g. `"uma-dram:0"`, `"nvlink:0"`, `"pcie-root:0"`).
    ContentionDomainKey
);

/// Directed transfer route from `src` store to `dst` store.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TransferRouteKey {
    pub src: StoreKey,
    pub dst: StoreKey,
}

impl TransferRouteKey {
    pub fn new(src: impl Into<StoreKey>, dst: impl Into<StoreKey>) -> Self {
        Self {
            src: src.into(),
            dst: dst.into(),
        }
    }
}

macro_rules! physical_unit {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub f64);

        impl $name {
            pub const fn new(value: f64) -> Self {
                Self(value)
            }

            pub const fn get(self) -> f64 {
                self.0
            }
        }
    };
}

physical_unit!(
    /// Duration in seconds.
    Seconds
);
physical_unit!(
    /// Compute throughput in billions of operations per second (GOps/s).
    GigaOpsPerSec
);
physical_unit!(
    /// Memory or interconnect bandwidth in gigabytes per second (GB/s, `1e9` B/s).
    GigaBytesPerSec
);
physical_unit!(
    /// Access latency in nanoseconds.
    Nanoseconds
);
physical_unit!(
    /// Duration or latency in microseconds.
    Microseconds
);
physical_unit!(
    /// Dimensionless ratio (e.g., concurrency overlap `alpha`, contention `eta`, duty cycle).
    Ratio
);

/// Measured cache hierarchy knee detected during working-set sweeps.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CacheKnee {
    /// Working-set size (bytes) at which throughput dropped or latency jumped.
    pub working_set_bytes: u64,
    /// Measured streaming bandwidth (GB/s) just below the knee.
    pub bw_gbs: Measured<GigaBytesPerSec>,
    /// Measured pointer-chase latency (ns) at/above the knee, or `None` when
    /// pointer-chase latency was not probed.
    pub latency_ns: Option<Measured<Nanoseconds>>,
    /// Observed relative bandwidth drop ratio `(bw_before - bw_after) / bw_before`.
    pub bw_drop_ratio: f64,
}

/// Measured physics of a single memory or storage tier, produced by
/// [`crate::probes::MemoryHierarchyProbe`] to feed `DeviceSpec::OnChipHierarchySpec`.
///
/// Capacity is intentionally absent here — storage capacity is owned strictly
/// by OS/driver topology discovery, never by probe extent sizing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryTierPhysics {
    /// Sustained streaming bandwidth (GB/s) beyond the last-level cache.
    pub sustained_bw_gbs: Measured<GigaBytesPerSec>,
    /// Separately measured peak streaming bandwidth (GB/s) for this store
    /// (e.g., max across a working-set sweep or an explicit peak probe).
    /// Distinct from [`Self::sustained_bw_gbs`] so [`MeasuredCeilings::store_peak_bw_gbs`]
    /// never silently aliases sustained bandwidth to peak bandwidth.
    #[serde(default)]
    pub peak_bw_gbs: Option<Measured<GigaBytesPerSec>>,
    /// Unloaded pointer-chase / access latency (ns), or `None` when unprobed.
    pub unloaded_latency_ns: Option<Measured<Nanoseconds>>,
    /// Detected cache-level knees across the working-set sweep.
    pub cache_knees: Vec<CacheKnee>,
    /// Optional shared physical memory pool domain (e.g. UMA DRAM shared by
    /// host RAM and integrated GPU memory).
    pub shared_pool_domain: Option<ContentionDomainKey>,
}

impl MemoryTierPhysics {
    /// Little's Law bandwidth-delay product in bytes:
    /// `sustained_bw (bytes/s) * unloaded_latency (s) = sustained_bw_gbs * unloaded_latency_ns`.
    /// Returns `None` when pointer-chase latency was not probed.
    pub fn little_law_bdp_bytes(&self) -> Option<f64> {
        self.unloaded_latency_ns
            .map(|lat| self.sustained_bw_gbs.get().get() * lat.get().get())
    }

    /// Validate that sustained bandwidth is strictly positive, any recorded
    /// `peak_bw_gbs` is finite and `>= sustained_bw_gbs`, and latency (when
    /// present) is non-negative.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        let bw = self.sustained_bw_gbs.get().get();
        if !bw.is_finite() || bw <= 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "MemoryTierPhysics.sustained_bw_gbs",
                value: bw,
            });
        }
        if let Some(peak_m) = self.peak_bw_gbs {
            let peak = peak_m.get().get();
            if !peak.is_finite() || peak <= 0.0 || peak < bw {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "MemoryTierPhysics.peak_bw_gbs",
                    value: peak,
                });
            }
        }
        if let Some(lat_m) = self.unloaded_latency_ns {
            let lat = lat_m.get().get();
            if !lat.is_finite() || lat < 0.0 {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "MemoryTierPhysics.unloaded_latency_ns",
                    value: lat,
                });
            }
        }
        Ok(())
    }
}

/// Machine-independent matrix-unit shape and operand/accumulator dtype key.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MatrixKey {
    pub m: u16,
    pub n: u16,
    pub k: u16,
    pub a_dtype: String,
    pub b_dtype: String,
    pub acc_dtype: String,
}

impl MatrixKey {
    pub fn new(
        m: u16,
        n: u16,
        k: u16,
        a_dtype: impl Into<String>,
        b_dtype: impl Into<String>,
        acc_dtype: impl Into<String>,
    ) -> Self {
        Self {
            m,
            n,
            k,
            a_dtype: a_dtype.into(),
            b_dtype: b_dtype.into(),
            acc_dtype: acc_dtype.into(),
        }
    }
}

/// Orthogonal compute pipe class measured by [`crate::probes::PipeThroughputProbe`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PipeKind {
    ScalarF32Fma,
    PackedF16Fma,
    PackedBf16Fma,
    IntBitwiseAlu,
    IntMul,
    VarShift,
    IntToFloatConvert,
    Transcendental,
    VectorDotI8,
    Matrix(MatrixKey),
}

/// Joint throughput inequality for a set of [`PipeKind`]s sharing one physical
/// execution unit under simultaneous issue (M3):
/// `sum_{k} (ops_k / pipe_rate_gops_k) <= joint_capacity * T`.
///
/// - `joint_capacity == 1.0`: strictly shared single-issue unit (pipes share one
///   physical slot and cannot overlap).
/// - `1.0 < joint_capacity <= pipe_rates_gops.len()`: partial simultaneous issue
///   verified under concurrent probing.
/// - Never take `max` over two [`PipeKind`]s sharing one physical unit, and never
///   add independent peaks as if serialized when overlap is legal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedExecutionUnit {
    pub unit_id: String,
    #[serde(with = "map_as_entries")]
    pub pipe_rates_gops: BTreeMap<PipeKind, Measured<GigaOpsPerSec>>,
    pub joint_capacity: Measured<Ratio>,
}

impl SharedExecutionUnit {
    pub fn validate(&self) -> Result<(), CalibrationError> {
        if self.unit_id.trim().is_empty() || self.pipe_rates_gops.is_empty() {
            return Err(CalibrationError::InvalidMeasurement {
                field: "SharedExecutionUnit.pipe_rates_gops",
                value: self.pipe_rates_gops.len() as f64,
            });
        }
        for rate in self.pipe_rates_gops.values() {
            let v = rate.get().get();
            if !v.is_finite() || v <= 0.0 {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "SharedExecutionUnit.pipe_rates_gops",
                    value: v,
                });
            }
        }
        let cap = self.joint_capacity.get().get();
        let max_cap = self.pipe_rates_gops.len() as f64;
        if !cap.is_finite() || cap <= 0.0 || cap > max_cap {
            return Err(CalibrationError::InvalidMeasurement {
                field: "SharedExecutionUnit.joint_capacity",
                value: cap,
            });
        }
        Ok(())
    }
}

/// Measured per-pipe compute throughput map and concurrency characteristics
/// produced by [`crate::probes::PipeThroughputProbe`] to feed `DeviceSpec`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PipeRateMap {
    /// Measured peak throughput (GOps/s) per orthogonal pipe kind.
    #[serde(with = "map_as_entries")]
    pub rates_gops: BTreeMap<PipeKind, Measured<GigaOpsPerSec>>,
    /// Measured ALU‖MMA dual-issue overlap factor `alpha` in `[0, 1]`.
    pub alu_matrix_concurrency: Option<Measured<Ratio>>,
    /// Measured thread-scaling plateau `t*` (shared execution unit saturation count).
    pub shared_unit_plateau: Option<Measured<u32>>,
    /// Sustained frequency/rate ratio of heavy pipes relative to scalar baseline.
    pub freq_penalty_ratio: Option<Measured<Ratio>>,
    /// Joint throughput inequalities for pipes sharing one physical execution unit.
    #[serde(default)]
    pub shared_units: Vec<SharedExecutionUnit>,
}

impl PipeRateMap {
    /// Checked lookup of a pipe's measured throughput in GOps/s.
    pub fn try_rate_gops(
        &self,
        executor: &ExecutorKey,
        pipe: &PipeKind,
    ) -> Result<&Measured<GigaOpsPerSec>, CalibrationError> {
        let rate = self
            .rates_gops
            .get(pipe)
            .ok_or_else(|| CalibrationError::MissingPipeRate {
                executor: executor.clone(),
                pipe: pipe.clone(),
            })?;
        let val = rate.get().get();
        if !val.is_finite() || val <= 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "PipeRateMap.rate_gops",
                value: val,
            });
        }
        Ok(rate)
    }
}

/// Measured command submission, barrier, and timeslice preemption physics
/// produced by [`crate::probes::SubmissionQuantumProbe`] to feed `DeviceSpec`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubmissionPhysics {
    /// Incremental dispatch boundary cost `tau` (microseconds).
    pub dispatch_boundary_us: Measured<Microseconds>,
    /// Command-buffer / queue commit round-trip overhead (microseconds).
    /// A dispatch slope alone never measures queue commit.
    pub cmdbuf_commit_us: Option<Measured<Microseconds>>,
    /// Captured command-graph replay overhead (microseconds), if supported.
    pub graph_replay_us: Option<Measured<Microseconds>>,
    /// Workgroup / threadgroup barrier synchronization cost (microseconds).
    pub workgroup_barrier_us: Option<Measured<Microseconds>>,
    /// Detected SR-IOV / preemptive timeslice quantum (microseconds), if observed.
    pub timeslice_quantum_us: Option<Measured<Microseconds>>,
    /// Detected sustained device duty cycle under preemption in `(0, 1]`, if observed.
    pub timeslice_duty_cycle: Option<Measured<Ratio>>,
}

/// Single measured `(size, QD)` point on a directed [`TransferCurve`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransferSample {
    pub transfer_bytes: u64,
    pub queue_depth: u32,
    pub latency_us: Measured<Microseconds>,
    pub achieved_bw_gbs: Measured<GigaBytesPerSec>,
}

/// One physical hop of a multi-hop transfer route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransferHop {
    pub src: StoreKey,
    pub dst: StoreKey,
    /// Shared physical bus / interconnect contention domain traversed by this hop.
    pub bus_domain: ContentionDomainKey,
}

/// Explicit physical transport path for a directed [`TransferCurve`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TransferTransportPath {
    /// Direct single-hop copy `(src -> dst)` on `bus_domain` (bills `1*B`).
    Direct { bus_domain: ContentionDomainKey },
    /// Multi-hop staged copy whose end-to-end duration is directly measured on this curve,
    /// traversing explicit physical `hops` (each hop bills `1*B` on its `bus_domain`).
    Staged { hops: Vec<TransferHop> },
}

/// Measured `(size, QD)` latency and bandwidth curve for a directed transfer route.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransferCurve {
    pub samples: Vec<TransferSample>,
    /// Physical contention domain traversed by this route, if clustered or known.
    pub bus_domain: Option<ContentionDomainKey>,
}

impl TransferCurve {
    /// Construct a [`TransferCurve`] from discrete samples and an optional contention domain.
    pub fn from_samples(
        samples: Vec<TransferSample>,
        bus_domain: Option<ContentionDomainKey>,
    ) -> Self {
        Self {
            samples,
            bus_domain,
        }
    }

    /// Fit a two-term non-negative cost line (`t_us = fixed_us + bytes * slope_us_per_byte`)
    /// through the measured samples at the queue depth nearest `queue_depth` using [`Line<2>`].
    pub fn fit_line_for_qd(
        &self,
        src: &StoreKey,
        dst: &StoreKey,
        queue_depth: u32,
    ) -> Result<Terms<2>, CalibrationError> {
        let Some(nearest_qd) = self.nearest_valid_qd(queue_depth) else {
            return Err(CalibrationError::UnderdeterminedCurve {
                src: src.clone(),
                dst: dst.clone(),
            });
        };
        let mut line = Line::<2>::new();
        for s in &self.samples {
            if s.queue_depth == nearest_qd && s.transfer_bytes > 0 {
                let lat = s.latency_us.get().get();
                if lat.is_finite() && lat >= 0.0 {
                    line.seed([1.0, s.transfer_bytes as f64], lat);
                }
            }
        }
        match line.state()? {
            LineState::Seeded(terms) | LineState::Observed(terms) => Ok(terms),
            LineState::Pending => Err(CalibrationError::UnderdeterminedCurve {
                src: src.clone(),
                dst: dst.clone(),
            }),
        }
    }

    fn nearest_valid_qd(&self, queue_depth: u32) -> Option<u32> {
        self.samples
            .iter()
            .filter(|s| {
                s.transfer_bytes > 0
                    && s.achieved_bw_gbs.get().get().is_finite()
                    && s.achieved_bw_gbs.get().get() > 0.0
                    && s.latency_us.get().get().is_finite()
                    && s.latency_us.get().get() >= 0.0
            })
            .map(|s| s.queue_depth)
            .min_by_key(|&qd| qd.abs_diff(queue_depth))
    }

    /// Interpolated achieved bandwidth (GB/s) for `transfer_bytes` at `queue_depth`.
    pub fn effective_bw_gbs(&self, transfer_bytes: u64, queue_depth: u32) -> Option<f64> {
        if transfer_bytes == 0 {
            return None;
        }
        let nearest_qd = self.nearest_valid_qd(queue_depth)?;
        let mut pts: Vec<(u64, f64)> = self
            .samples
            .iter()
            .filter(|s| {
                s.queue_depth == nearest_qd
                    && s.transfer_bytes > 0
                    && s.achieved_bw_gbs.get().get().is_finite()
                    && s.achieved_bw_gbs.get().get() > 0.0
            })
            .map(|s| (s.transfer_bytes, s.achieved_bw_gbs.get().get()))
            .collect();
        pts.sort_by_key(|p| p.0);
        if pts.is_empty() {
            return None;
        }
        Some(interpolate_log_linear(&pts, transfer_bytes))
    }

    /// Interpolated transfer latency (microseconds) for `transfer_bytes` at `queue_depth`.
    pub fn effective_latency_us(&self, transfer_bytes: u64, queue_depth: u32) -> Option<f64> {
        if transfer_bytes == 0 {
            return None;
        }
        let nearest_qd = self.nearest_valid_qd(queue_depth)?;
        let mut pts: Vec<(u64, f64)> = self
            .samples
            .iter()
            .filter(|s| {
                s.queue_depth == nearest_qd
                    && s.transfer_bytes > 0
                    && s.latency_us.get().get().is_finite()
                    && s.latency_us.get().get() >= 0.0
            })
            .map(|s| (s.transfer_bytes, s.latency_us.get().get()))
            .collect();
        pts.sort_by_key(|p| p.0);
        pts.dedup_by_key(|p| p.0);
        if pts.is_empty() {
            return None;
        }
        Some(interpolate_piecewise_linear_latency(&pts, transfer_bytes))
    }

    /// Strictly checked transfer duration (microseconds) for `transfer_bytes` at `queue_depth`.
    ///
    /// Rejects zero-time or non-finite results for any nonempty transfer.
    pub fn try_transfer_us(
        &self,
        src: &StoreKey,
        dst: &StoreKey,
        transfer_bytes: u64,
        queue_depth: u32,
    ) -> Result<f64, CalibrationError> {
        if transfer_bytes == 0 {
            return Ok(0.0);
        }
        let multi_point_latency = self.nearest_valid_qd(queue_depth).is_some_and(|qd| {
            let mut prev = None;
            let mut distinct = 0usize;
            for s in &self.samples {
                if s.queue_depth == qd
                    && s.transfer_bytes > 0
                    && s.latency_us.get().get().is_finite()
                    && s.latency_us.get().get() > 0.0
                    && prev != Some(s.transfer_bytes)
                {
                    prev = Some(s.transfer_bytes);
                    distinct += 1;
                    if distinct >= 2 {
                        return true;
                    }
                }
            }
            false
        });
        let lat_us = self
            .effective_latency_us(transfer_bytes, queue_depth)
            .filter(|lat| lat.is_finite() && *lat > 0.0)
            .unwrap_or(0.0);
        let us = if multi_point_latency && lat_us > 0.0 {
            lat_us
        } else {
            let bw_us = self
                .effective_bw_gbs(transfer_bytes, queue_depth)
                .filter(|bw| bw.is_finite() && *bw > 0.0)
                .map(|bw| (transfer_bytes as f64) / (bw * 1e3))
                .unwrap_or(0.0);
            bw_us.max(lat_us)
        };
        if !us.is_finite() || us <= 0.0 {
            return Err(CalibrationError::ZeroTimeNonemptyTransfer {
                src: src.clone(),
                dst: dst.clone(),
                transfer_bytes,
            });
        }
        Ok(us)
    }
}

/// Piecewise-linear interpolation in `bytes` with non-negative affine extrapolation below
/// `pts[0].0` and above `pts[last].0`.
fn interpolate_piecewise_linear_latency(pts: &[(u64, f64)], transfer_bytes: u64) -> f64 {
    if pts.len() == 1 {
        return pts[0].1;
    }
    if transfer_bytes < pts[0].0 {
        let (x0, y0) = pts[0];
        let (x1, y1) = pts[1];
        if x1 > x0 && y1 >= y0 {
            let slope = (y1 - y0) / ((x1 - x0) as f64);
            let intercept = y0 - slope * (x0 as f64);
            if intercept >= 0.0 {
                return intercept + slope * (transfer_bytes as f64);
            }
            return y0 * ((transfer_bytes as f64) / (x0 as f64));
        }
        return y0;
    }
    let last = pts.len() - 1;
    if transfer_bytes > pts[last].0 {
        let (x0, y0) = pts[last - 1];
        let (x1, y1) = pts[last];
        if x1 > x0 && y1 >= y0 {
            let slope = (y1 - y0) / ((x1 - x0) as f64);
            return y1 + slope * ((transfer_bytes - x1) as f64);
        }
        return y1;
    }
    for w in pts.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if transfer_bytes >= x0 && transfer_bytes <= x1 {
            if x1 == x0 {
                return y0;
            }
            let t = ((transfer_bytes - x0) as f64) / ((x1 - x0) as f64);
            return y0 + t * (y1 - y0);
        }
    }
    pts[last].1
}

fn interpolate_log_linear(pts: &[(u64, f64)], transfer_bytes: u64) -> f64 {
    if transfer_bytes <= pts[0].0 {
        return pts[0].1;
    }
    if transfer_bytes >= pts[pts.len() - 1].0 {
        return pts[pts.len() - 1].1;
    }
    for w in pts.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if transfer_bytes >= x0 && transfer_bytes <= x1 {
            let lx0 = (x0 as f64).ln();
            let lx1 = (x1 as f64).ln();
            let lx = (transfer_bytes as f64).ln();
            let t = if (lx1 - lx0).abs() < 1e-12 {
                0.0
            } else {
                (lx - lx0) / (lx1 - lx0)
            };
            return y0 + t * (y1 - y0);
        }
    }
    pts[pts.len() - 1].1
}

/// Measured contention physics for a shared bus / interconnect / UMA DRAM domain,
/// discovered from concurrent pairwise interference `I(u, v) > 0.10`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ContentionPhysics {
    /// Aggregate observed peak bandwidth of the physical domain (GB/s).
    pub peak_bw_gbs: Measured<GigaBytesPerSec>,
    /// Joint contention retention factor `eta` in `(0, 1]` when `>= 2` streams contend.
    pub joint_contention_eta: Measured<Ratio>,
    /// Directly observed concurrent aggregate bandwidth (GB/s) under contention,
    /// when measured by concurrent probing. Prevents double-charging `eta` when
    /// `peak_bw_gbs` is already the observed concurrent aggregate.
    #[serde(default)]
    pub effective_aggregate_bw_gbs: Option<Measured<GigaBytesPerSec>>,
    /// Directed routes clustered into this contention domain.
    pub member_routes: Vec<TransferRouteKey>,
    /// Optional topology-derived physical port-incidence model with directional
    /// channels and raw multi-participant joint-progress observations.
    #[serde(default)]
    pub port_service_model: Option<crate::probes::PortServiceModel>,
}

impl ContentionPhysics {
    /// Validate that `peak_bw_gbs > 0`, `joint_contention_eta` lies in `(0, 1]`,
    /// any recorded `effective_aggregate_bw_gbs` is finite and `> 0`, and any
    /// attached [`crate::probes::PortServiceModel`] is valid.
    pub fn validate(&self) -> Result<(), CalibrationError> {
        let bw = self.peak_bw_gbs.get().get();
        if !bw.is_finite() || bw <= 0.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "ContentionPhysics.peak_bw_gbs",
                value: bw,
            });
        }
        let eta = self.joint_contention_eta.get().get();
        if !eta.is_finite() || eta <= 0.0 || eta > 1.0 {
            return Err(CalibrationError::InvalidMeasurement {
                field: "ContentionPhysics.joint_contention_eta",
                value: eta,
            });
        }
        if let Some(eff) = self.effective_aggregate_bw_gbs {
            let eff_bw = eff.get().get();
            if !eff_bw.is_finite() || eff_bw <= 0.0 {
                return Err(CalibrationError::InvalidMeasurement {
                    field: "ContentionPhysics.effective_aggregate_bw_gbs",
                    value: eff_bw,
                });
            }
        }
        if let Some(port_model) = &self.port_service_model {
            port_model.validate().map_err(|_| CalibrationError::InvalidMeasurement {
                field: "ContentionPhysics.port_service_model",
                value: f64::NAN,
            })?;
        }
        Ok(())
    }

    /// Effective concurrent aggregate bandwidth (GB/s) when `>= 2` streams contend.
    ///
    /// Uses directly observed [`Self::effective_aggregate_bw_gbs`] when present so
    /// `eta` is never double-charged against an already-contended `peak_bw_gbs`;
    /// otherwise falls back to `peak_bw_gbs * joint_contention_eta`.
    pub fn effective_concurrent_bw_gbs(&self) -> f64 {
        match self.effective_aggregate_bw_gbs {
            Some(obs) => obs.get().get(),
            None => self.peak_bw_gbs.get().get() * self.joint_contention_eta.get().get(),
        }
    }
}

/// Single-owner hardware ceiling interface implemented by `DeviceSpec`'s
/// calibration owner (plus topology / `seismic-io` interconnect curves) to feed
/// [`crate::floor::FloorLedger`].
///
/// Every rate returned by this trait is strictly [`Measured<T>`] (or derived
/// directly from a measured [`TransferCurve`] / [`ContentionPhysics`]), so
/// [`Acquired::Unknown`], [`Acquired::AnalyticalBound`], and raw API-reported
/// peaks cannot enter floor computation at compile time — without introducing a
/// competing `MeasuredProfile` that duplicates `DeviceSpec`.
pub trait MeasuredCeilings {
    /// Verify that `executor` has calibrated physics in this device context.
    fn check_executor(&self, executor: &ExecutorKey) -> Result<(), CalibrationError>;

    /// Measured sustained peak streaming bandwidth (GB/s) for `store`.
    fn store_peak_bw_gbs(&self, store: &StoreKey) -> Result<Measured<GigaBytesPerSec>, CalibrationError>;

    /// Optional shared physical memory pool domain (e.g., UMA DRAM) for `store`.
    fn store_shared_pool_domain(&self, store: &StoreKey) -> Option<&ContentionDomainKey>;

    /// Measured aggregate sustained bandwidth (GB/s) of `pool_domain`, if known.
    fn shared_pool_bw_gbs(
        &self,
        pool_domain: &ContentionDomainKey,
    ) -> Result<Option<Measured<GigaBytesPerSec>>, CalibrationError>;

    /// Measured ALU‖MMA concurrency overlap factor `alpha in [0, 1]` on `executor`,
    /// or `None` when not probed (floor assumes optimistic full overlap `alpha = 1.0`).
    fn alu_matrix_concurrency(
        &self,
        executor: &ExecutorKey,
    ) -> Result<Option<Measured<Ratio>>, CalibrationError>;

    /// Measured sustained throughput (GOps/s) of `pipe` on `executor`.
    fn pipe_rate_gops(
        &self,
        executor: &ExecutorKey,
        pipe: &PipeKind,
    ) -> Result<Measured<GigaOpsPerSec>, CalibrationError>;

    /// Strictly checked measured transfer duration (microseconds) for directed
    /// route `(src -> dst)` at `transfer_bytes` and `queue_depth`.
    fn transfer_us(
        &self,
        src: &StoreKey,
        dst: &StoreKey,
        transfer_bytes: u64,
        queue_depth: u32,
    ) -> Result<f64, CalibrationError>;

    /// Measured contention physics for physical domain `domain`.
    fn contention_domain(
        &self,
        domain: &ContentionDomainKey,
    ) -> Result<&ContentionPhysics, CalibrationError>;

    /// Shared physical execution units enforcing joint throughput inequalities
    /// under simultaneous issue on `executor` (M3).
    fn shared_execution_units(
        &self,
        executor: &ExecutorKey,
    ) -> Result<&[SharedExecutionUnit], CalibrationError> {
        let _ = executor;
        Ok(&[])
    }

    /// Optional topology-derived physical port-incidence model with directional
    /// channels and raw multi-participant joint-progress observations (M3).
    fn port_service_model(&self) -> Option<&crate::probes::PortServiceModel> {
        None
    }
}

/// Serde helper encoding a `BTreeMap<K, V>` as a JSON array of `[K, V]` pairs so
/// structured keys (`PipeKind`, `TransferRouteKey`) round-trip cleanly in JSON.
mod map_as_entries {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;

    pub fn serialize<K, V, S>(map: &BTreeMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        K: Serialize,
        V: Serialize,
        S: Serializer,
    {
        let entries: Vec<(&K, &V)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, K, V, D>(deserializer: D) -> Result<BTreeMap<K, V>, D::Error>
    where
        K: Ord + Deserialize<'de>,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        let entries: Vec<(K, V)> = Vec::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_deserialization_rejects_negative_or_nan_rel_iqr() {
        let valid = Measured::for_test(GigaBytesPerSec(400.0));
        let json = serde_json::to_string(&valid).unwrap();
        let roundtrip: Measured<GigaBytesPerSec> = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, valid);

        let bad_neg = r#"{"value":400.0,"rel_iqr":-0.1,"fingerprint":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}"#;
        assert!(serde_json::from_str::<Measured<GigaBytesPerSec>>(bad_neg).is_err());
    }

    #[test]
    fn measured_empirical_interval_bounds_feeds_device_spec_intervals() {
        let bw = Measured::from_probe(GigaBytesPerSec(200.0), Some(0.10), [1u8; 32]);
        let (lo, nom, hi) = bw.empirical_interval_bounds(|v| v.get()).unwrap();
        assert!((lo - 190.0).abs() < 1e-5);
        assert!((nom - 200.0).abs() < 1e-9);
        assert!((hi - 210.0).abs() < 1e-5);

        let unmeasured_iqr = Measured::from_probe(GigaBytesPerSec(200.0), None, [2u8; 32]);
        assert_eq!(unmeasured_iqr.rel_iqr(), None);
        assert_eq!(unmeasured_iqr.empirical_interval_bounds(|v| v.get()), None);
        let json = serde_json::to_string(&unmeasured_iqr).unwrap();
        let roundtrip: Measured<GigaBytesPerSec> = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtrip, unmeasured_iqr);
    }

    #[test]
    fn acquired_distinguishes_measured_from_analytical_and_unknown() {
        let m = Acquired::Measured(Measured::for_test(GigaOpsPerSec(1000.0)));
        assert!(m.is_measured());
        assert!(m.as_measured().is_some());

        let b = Acquired::AnalyticalBound {
            upper_bound: GigaOpsPerSec(2000.0),
        };
        assert!(!b.is_measured());
        assert!(b.as_measured().is_none());

        let u: Acquired<GigaOpsPerSec> = Acquired::Unknown;
        assert!(!u.is_measured());
        assert!(u.as_measured().is_none());
    }

    #[test]
    fn transfer_curve_interpolates_and_rejects_zero_time_nonempty() {
        let src = StoreKey::from("host-ram");
        let dst = StoreKey::from("device-memory:gpu0");
        let curve = TransferCurve::from_samples(
            vec![
                TransferSample {
                    transfer_bytes: 1_000_000,
                    queue_depth: 1,
                    latency_us: Measured::for_test(Microseconds(30.0)),
                    achieved_bw_gbs: Measured::for_test(GigaBytesPerSec(33.33)),
                },
                TransferSample {
                    transfer_bytes: 11_000_000,
                    queue_depth: 1,
                    latency_us: Measured::for_test(Microseconds(230.0)),
                    achieved_bw_gbs: Measured::for_test(GigaBytesPerSec(47.82)),
                },
            ],
            None,
        );
        // Affine model: 10 us + 20 us/MB -> at 6 MB = 130 us.
        let mid = curve.try_transfer_us(&src, &dst, 6_000_000, 1).unwrap();
        assert!((mid - 130.0).abs() < 1e-6);

        let empty_curve = TransferCurve::from_samples(Vec::new(), None);
        assert!(matches!(
            empty_curve.try_transfer_us(&src, &dst, 1024, 1),
            Err(CalibrationError::ZeroTimeNonemptyTransfer { .. })
        ));
    }
}
