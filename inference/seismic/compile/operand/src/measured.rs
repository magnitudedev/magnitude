//! Complete, context-local measurements used for calibrated selection.
//!
//! Single authority for all empirical hardware rates ([`DevicePhysics`]).
//! [`DeviceSpec`] carries pure static legality and topology only; a missing
//! observation cannot inhabit the calibrated type.

use crate::device_spec::ExecutionModeRequirements;
use crate::recipe::{
    MatrixAtomScope, MatrixAtomSpec, PackedDotSignMode, PackedDotSpec, SubgroupContract,
};
use crate::{DeviceSpec, MemoryLevelRole};
use seismic_measure::{
    CalibrationError, ContentionDomainKey, ContentionPhysics, ExecutorKey, GigaBytesPerSec,
    GigaOpsPerSec, Measured, MeasuredCeilings, MemoryTierPhysics, PipeKind, PipeRateMap,
    PortServiceModel, Ratio, SharedExecutionUnit, StoreKey, SubmissionPhysics, TransferCurve,
    TransferRouteKey,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};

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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalibrationFailure {
    Discovery(String),
    Probe(String),
    InvalidCalibration,
    InvalidTraversals,
    Measurements(Vec<(PhysicalService, String)>),
}

impl fmt::Display for CalibrationFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTraversals => f.write_str("invalid primed grid read census"),
            Self::Discovery(reason) => write!(f, "invalid discovered device: {reason}"),
            Self::Probe(reason) => write!(f, "device probe failed: {reason}"),
            Self::InvalidCalibration => f.write_str("invalid or incomplete measurement record"),
            Self::Measurements(gaps) => {
                f.write_str("device calibration failed")?;
                for (service, why) in gaps {
                    write!(f, "; {service:?}: {why}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for CalibrationFailure {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedService(pub PhysicalService);

impl fmt::Display for UnsupportedService {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} is outside this device's execution contract",
            self.0
        )
    }
}

impl std::error::Error for UnsupportedService {}

/// Observed variation under a particular measurement protocol. These are
/// sample extrema, never physical limits or confidence bounds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "(f64, f64, f64, u32, bool)",
    into = "(f64, f64, f64, u32, bool)"
)]
pub struct SampledRate {
    lo: f64,
    nominal: f64,
    hi: f64,
    sample_count: u32,
    includes_dispatch: bool,
}

impl SampledRate {
    pub fn new(lo: f64, nominal: f64, hi: f64, sample_count: u32) -> Result<Self, String> {
        if !(lo > 0. && lo <= nominal && nominal <= hi && hi.is_finite())
            || sample_count == 0
            || (sample_count == 1 && lo != hi)
        {
            return Err(format!(
                "invalid rate samples {lo}..{nominal}..{hi} ({sample_count})"
            ));
        }
        Ok(Self {
            lo,
            nominal,
            hi,
            sample_count,
            includes_dispatch: false,
        })
    }
    pub fn inclusive(mut self) -> Self {
        self.includes_dispatch = true;
        self
    }
    pub fn includes_dispatch(self) -> bool {
        self.includes_dispatch
    }
    pub fn single(value: f64) -> Result<Self, String> {
        Self::new(value, value, value, 1)
    }
    pub fn lo(self) -> f64 {
        self.lo
    }
    pub fn nominal(self) -> f64 {
        self.nominal
    }
    pub fn hi(self) -> f64 {
        self.hi
    }
    pub fn sample_count(self) -> u32 {
        self.sample_count
    }
}

impl TryFrom<(f64, f64, f64, u32, bool)> for SampledRate {
    type Error = String;
    fn try_from(
        (lo, nominal, hi, count, inclusive): (f64, f64, f64, u32, bool),
    ) -> Result<Self, String> {
        Self::new(lo, nominal, hi, count).map(|r| if inclusive { r.inclusive() } else { r })
    }
}

impl From<SampledRate> for (f64, f64, f64, u32, bool) {
    fn from(value: SampledRate) -> Self {
        (
            value.lo,
            value.nominal,
            value.hi,
            value.sample_count,
            value.includes_dispatch,
        )
    }
}

/// How the [`PhysicalService::Launch`] dispatch cost was estimated.
///
/// Strictly orthogonal to [`SampledRate::includes_dispatch`], which applies
/// only to non-`Launch` services whose measured rate includes a dispatch
/// boundary. `Launch` is never tagged `.inclusive()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DispatchEstimatorOrigin {
    /// Separated via differential slope across batch sizes.
    DifferentialSlope,
    /// Flat response across batch sizes; estimated from amortized batch wall time.
    AmortizedBatch,
}

/// Verified [`PhysicalService::Launch`] observation carrying both the sampled
/// dispatch latency (strictly non-inclusive) and its [`DispatchEstimatorOrigin`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    try_from = "(SampledRate, DispatchEstimatorOrigin)",
    into = "(SampledRate, DispatchEstimatorOrigin)"
)]
pub struct LaunchRate {
    rate: SampledRate,
    origin: DispatchEstimatorOrigin,
}

impl LaunchRate {
    /// Construct a validated [`LaunchRate`], rejecting `.inclusive()` rates.
    pub fn new(rate: SampledRate, origin: DispatchEstimatorOrigin) -> Result<Self, String> {
        if rate.includes_dispatch() {
            return Err("Launch rate cannot be tagged includes_dispatch".into());
        }
        Ok(Self { rate, origin })
    }

    pub fn differential(rate: SampledRate) -> Result<Self, String> {
        Self::new(rate, DispatchEstimatorOrigin::DifferentialSlope)
    }

    pub fn amortized_batch(rate: SampledRate) -> Result<Self, String> {
        Self::new(rate, DispatchEstimatorOrigin::AmortizedBatch)
    }

    pub const fn rate(self) -> SampledRate {
        self.rate
    }

    pub const fn origin(self) -> DispatchEstimatorOrigin {
        self.origin
    }

    pub fn nominal(self) -> f64 {
        self.rate.nominal()
    }

    pub const fn is_amortized_batch(self) -> bool {
        matches!(self.origin, DispatchEstimatorOrigin::AmortizedBatch)
    }

    /// Construct the conditional affine shared-world uncertainty model
    /// `Y_n = h + n * a` (`h >= 0`, `a >= 0`) when `self.origin == AmortizedBatch`
    /// and the amortized batch size `batch_size` (`n >= 1`) is supplied (M1b).
    ///
    /// Returns `None` for `DifferentialSlope` (where marginal `a` is already
    /// directly identified by slope).
    pub fn amortized_world(self, batch_size: NonZeroU32) -> Option<AmortizedBatchWorld> {
        if !self.is_amortized_batch() {
            return None;
        }
        let n = f64::from(batch_size.get());
        AmortizedBatchWorld::from_batch_bounds(
            batch_size,
            self.rate.lo() * n,
            self.rate.hi() * n,
        )
        .ok()
    }
}

/// Conditional affine shared-world uncertainty for `AmortizedBatch` dispatch
/// estimation (M1b):
/// `Y_n = h + n * a`, with `h >= 0`, `a >= 0`, and `Y_n in [y_n_lower_ns, y_n_upper_ns]`.
///
/// Identical samples of `Y_n` do NOT identify `a` vs `h`:
/// - `a in [0, y_n_upper_ns / n]`
/// - `Y_1 = h + a in [y_n_lower_ns / n, y_n_upper_ns]`
///
/// Rivals MUST be compared in the SAME world `(h, a)` rather than treating
/// unidentifiable parameter intervals as independent additive variation per launch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmortizedBatchWorld {
    batch_size: NonZeroU32,
    y_n_lower_ns: f64,
    y_n_upper_ns: f64,
}

/// Rival launch/submission objective evaluated inside a shared [`AmortizedBatchWorld`]:
/// `f(h, a) = max(inclusive_us, incremental_us + submission_headers * h_us + launch_count * a_us) + barrier_us`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmortizedWorldObjective {
    pub inclusive_us: f64,
    pub incremental_us: f64,
    pub barrier_us: f64,
    pub submission_headers: u32,
    pub launch_count: u32,
}

impl AmortizedWorldObjective {
    /// Evaluate this objective in one concrete world `(h_us, a_us)`.
    pub fn eval_us(self, h_us: f64, a_us: f64) -> f64 {
        let dispatch_us =
            f64::from(self.submission_headers) * h_us + f64::from(self.launch_count) * a_us;
        self.inclusive_us
            .max(self.incremental_us + dispatch_us)
            + self.barrier_us
    }
}

/// Exact same-world comparison outcome over every `(h, a)` in [`AmortizedBatchWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SameWorldOrder {
    /// Left and right coincide in every feasible world.
    Equivalent,
    /// `left(h, a) <= right(h, a)` in every feasible world, with worst-case advantage `min_advantage_us >= 0`.
    LeftNoSlower { min_advantage_us: f64 },
    /// `right(h, a) <= left(h, a)` in every feasible world, with worst-case advantage `min_advantage_us >= 0`.
    RightNoSlower { min_advantage_us: f64 },
    /// Left wins in some feasible world (`diff_min_us < 0`) and right wins in another (`diff_max_us > 0`).
    Incomparable { diff_min_us: f64, diff_max_us: f64 },
}

impl AmortizedBatchWorld {
    pub fn from_batch_bounds(
        batch_size: NonZeroU32,
        y_n_lower_ns: f64,
        y_n_upper_ns: f64,
    ) -> Result<Self, String> {
        if !y_n_lower_ns.is_finite()
            || !y_n_upper_ns.is_finite()
            || y_n_lower_ns <= 0.0
            || y_n_lower_ns > y_n_upper_ns
        {
            return Err(format!(
                "invalid AmortizedBatchWorld bounds [{y_n_lower_ns}, {y_n_upper_ns}] for n={batch_size}"
            ));
        }
        Ok(Self {
            batch_size,
            y_n_lower_ns,
            y_n_upper_ns,
        })
    }

    pub const fn batch_size(self) -> NonZeroU32 {
        self.batch_size
    }

    pub const fn y_n_bounds_ns(self) -> (f64, f64) {
        (self.y_n_lower_ns, self.y_n_upper_ns)
    }

    /// Exact feasible range of marginal per-launch dispatch time `a in [0, Y_n^upper / n]` (ns).
    pub fn marginal_a_bounds_ns(self) -> (f64, f64) {
        (0.0, self.y_n_upper_ns / f64::from(self.batch_size.get()))
    }

    /// Exact feasible range of single-launch dispatch time `Y_1 = h + a in [Y_n^lower / n, Y_n^upper]` (ns).
    pub fn single_launch_y1_bounds_ns(self) -> (f64, f64) {
        (
            self.y_n_lower_ns / f64::from(self.batch_size.get()),
            self.y_n_upper_ns,
        )
    }

    /// Vertices of the feasible 2D world polytope
    /// `W = {(h_us, a_us) : h >= 0, a >= 0, y_lo <= h + n*a <= y_hi}` in microseconds.
    fn world_vertices_us(self) -> [(f64, f64); 4] {
        let n = f64::from(self.batch_size.get());
        let y_lo = self.y_n_lower_ns / 1000.0;
        let y_hi = self.y_n_upper_ns / 1000.0;
        [
            (y_lo, 0.0),
            (y_hi, 0.0),
            (0.0, y_lo / n),
            (0.0, y_hi / n),
        ]
    }

    fn contains_world_us(self, h_us: f64, a_us: f64) -> bool {
        if !h_us.is_finite() || !a_us.is_finite() {
            return false;
        }
        let n = f64::from(self.batch_size.get());
        let y_lo = self.y_n_lower_ns / 1000.0;
        let y_hi = self.y_n_upper_ns / 1000.0;
        let tol = 1e-12 * y_hi.max(1.0);
        let y = h_us + n * a_us;
        h_us >= -tol && a_us >= -tol && y >= y_lo - tol && y <= y_hi + tol
    }

    /// Compare two rivals `left` and `right` across EVERY shared world `(h, a) in W`.
    ///
    /// Because both `left` and `right` are piecewise-linear with at most one crease
    /// line (`incremental + s*h + k*a = inclusive`) over the convex polygon `W`,
    /// the exact extrema of `left(h, a) - right(h, a)` over `W` occur at:
    /// 1. the 4 vertices of `W`,
    /// 2. intersections of either crease line with the 4 boundary lines of `W`,
    /// 3. the intersection of the two crease lines with each other.
    pub fn compare_rivals(
        self,
        left: AmortizedWorldObjective,
        right: AmortizedWorldObjective,
    ) -> SameWorldOrder {
        let n = f64::from(self.batch_size.get());
        let y_lo = self.y_n_lower_ns / 1000.0;
        let y_hi = self.y_n_upper_ns / 1000.0;

        // Linear boundary equations `alpha * h + beta * a = rhs`.
        let boundaries = [
            (1.0, 0.0, 0.0),  // h = 0
            (0.0, 1.0, 0.0),  // a = 0
            (1.0, n, y_lo),   // h + n*a = y_lo
            (1.0, n, y_hi),   // h + n*a = y_hi
        ];
        let crease = |obj: AmortizedWorldObjective| -> Option<(f64, f64, f64)> {
            let s = f64::from(obj.submission_headers);
            let k = f64::from(obj.launch_count);
            if s == 0.0 && k == 0.0 {
                None
            } else {
                Some((s, k, obj.inclusive_us - obj.incremental_us))
            }
        };
        let intersect = |(a1, b1, c1): (f64, f64, f64), (a2, b2, c2): (f64, f64, f64)| -> Option<(f64, f64)> {
            let det = a1 * b2 - a2 * b1;
            if det.abs() <= 1e-18 {
                return None;
            }
            let h = (c1 * b2 - c2 * b1) / det;
            let a = (a1 * c2 - a2 * c1) / det;
            Some((h, a))
        };

        let mut candidates = Vec::with_capacity(14);
        candidates.extend_from_slice(&self.world_vertices_us());
        let c_left = crease(left);
        let c_right = crease(right);
        for c_opt in [c_left, c_right] {
            if let Some(c_line) = c_opt {
                for &b_line in &boundaries {
                    if let Some((h, a)) = intersect(c_line, b_line) {
                        if self.contains_world_us(h, a) {
                            candidates.push((h.max(0.0), a.max(0.0)));
                        }
                    }
                }
            }
        }
        if let (Some(cl), Some(cr)) = (c_left, c_right) {
            if let Some((h, a)) = intersect(cl, cr) {
                if self.contains_world_us(h, a) {
                    candidates.push((h.max(0.0), a.max(0.0)));
                }
            }
        }

        let mut diff_min = f64::INFINITY;
        let mut diff_max = f64::NEG_INFINITY;
        for (h, a) in candidates {
            let d = left.eval_us(h, a) - right.eval_us(h, a);
            if d < diff_min {
                diff_min = d;
            }
            if d > diff_max {
                diff_max = d;
            }
        }
        if diff_min == 0.0 && diff_max == 0.0 {
            SameWorldOrder::Equivalent
        } else if diff_max <= 0.0 {
            SameWorldOrder::LeftNoSlower {
                min_advantage_us: -diff_max,
            }
        } else if diff_min >= 0.0 {
            SameWorldOrder::RightNoSlower {
                min_advantage_us: diff_min,
            }
        } else {
            SameWorldOrder::Incomparable {
                diff_min_us: diff_min,
                diff_max_us: diff_max,
            }
        }
    }
}

impl TryFrom<(SampledRate, DispatchEstimatorOrigin)> for LaunchRate {
    type Error = String;
    fn try_from((rate, origin): (SampledRate, DispatchEstimatorOrigin)) -> Result<Self, String> {
        Self::new(rate, origin)
    }
}

impl From<LaunchRate> for (SampledRate, DispatchEstimatorOrigin) {
    fn from(value: LaunchRate) -> Self {
        (value.rate, value.origin)
    }
}

/// Single-source generator for dense, total scalar-op enums (`COUNT`, `ALL`, `ordinal()`).
macro_rules! scalar_op_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $($variant:ident),+ $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[repr(u8)]
        pub enum $name {
            $($variant,)+
        }

        impl $name {
            pub const ALL: [Self; Self::COUNT] = [$(Self::$variant,)+];
            pub const COUNT: usize = [$(Self::$variant,)+].len();

            pub const fn ordinal(self) -> usize {
                self as usize
            }
        }
    };
}

scalar_op_enum! {
    /// Complete set of calibrated CPU packet scalar operations (total across all
    /// `1..=simd_lanes` active lane prefixes).
    pub enum CpuScalarOp {
        StrictDivF32,
        StrictSqrtF32,
        F16ToF32,
        Bf16ToF32,
        F32ToF16,
        F32ToBf16,
        F16Roundtrip,
        Bf16Roundtrip,
        I32ToF32,
        DivI32,
        RemI32,
        StrictNegF32,
        StrictExpF32,
        StrictMaxF32,
        StrictTanhF32,
        RhtSign,
        StrictUpperF32,
        StrictLowerF32,
        RsqrtF32,
        DivF32,
        Exp2F32,
        BitOrU32,
        CmpSelectF32,
        CmpSelectI32,
    }
}

scalar_op_enum! {
    /// Universal GPU element-stream scalar operations calibrated on every GPU
    /// target (total array; infallible lookup on [`GpuScalarRates`]).
    pub enum GpuUniversalScalarOp {
        StrictDivF32,
        StrictSqrtF32,
        StrictNegF32,
        StrictExpF32,
        StrictMaxF32,
        StrictTanhF32,
        StrictUpperF32,
        StrictLowerF32,
        F16Roundtrip,
        Bf16Roundtrip,
        I32ToF32,
        RhtSign,
        RsqrtF32,
        DivF32,
        Exp2F32,
        BitOrU32,
        CmpSelectF32,
        CmpSelectI32,
    }
}

/// Capability-gated GPU narrow storage conversion operations.
///
/// Lowering legality and measurement lookup are unified through the private-field
/// witnesses [`GpuF16StorageWitness`], [`GpuBf16WidenWitness`], and
/// [`GpuBf16NarrowWitness`] minted by [`DeviceSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GpuNarrowCvtOp {
    F16ToF32,
    F32ToF16,
    Bf16ToF32,
    F32ToBf16,
}

/// Complete GPU scalar operation key (universal + capability-gated narrow conversions).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuScalarOp {
    Universal(GpuUniversalScalarOp),
    NarrowCvt(GpuNarrowCvtOp),
}

impl From<GpuUniversalScalarOp> for GpuScalarOp {
    fn from(op: GpuUniversalScalarOp) -> Self {
        Self::Universal(op)
    }
}

impl From<GpuNarrowCvtOp> for GpuScalarOp {
    fn from(op: GpuNarrowCvtOp) -> Self {
        Self::NarrowCvt(op)
    }
}

/// Opened-physics rate bundle for native GPU F16 storage conversions
/// (`F16ToF32` and `F32ToF16`).
///
/// Obtained exclusively from [`GpuScalarRates::f16_storage`], carrying both
/// lowering legality and calibrated non-optional rates together with zero
/// `.expect()` and zero cross-device witness crossing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuF16StorageRates {
    f16_to_f32: SampledRate,
    f32_to_f16: SampledRate,
}

impl GpuF16StorageRates {
    pub const fn f16_to_f32(self) -> SampledRate {
        self.f16_to_f32
    }

    pub const fn f32_to_f16(self) -> SampledRate {
        self.f32_to_f16
    }

    pub const fn widen_op(self) -> GpuNarrowCvtOp {
        GpuNarrowCvtOp::F16ToF32
    }

    pub const fn narrow_op(self) -> GpuNarrowCvtOp {
        GpuNarrowCvtOp::F32ToF16
    }
}

/// Opened-physics rate handle for native GPU BF16 widening (`Bf16ToF32`).
///
/// Obtained exclusively from [`GpuScalarRates::bf16_widen`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuBf16WidenRate {
    rate: SampledRate,
}

impl GpuBf16WidenRate {
    pub const fn rate(self) -> SampledRate {
        self.rate
    }

    pub const fn op(self) -> GpuNarrowCvtOp {
        GpuNarrowCvtOp::Bf16ToF32
    }
}

/// Opened-physics rate handle for native GPU BF16 narrowing (`F32ToBf16`).
///
/// Obtained exclusively from [`GpuScalarRates::bf16_narrow`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuBf16NarrowRate {
    rate: SampledRate,
}

impl GpuBf16NarrowRate {
    pub const fn rate(self) -> SampledRate {
        self.rate
    }

    pub const fn op(self) -> GpuNarrowCvtOp {
        GpuNarrowCvtOp::F32ToBf16
    }
}

/// Borrowed row of calibrated CPU scalar rates for one validated active lane
/// width (`1..=simd_lanes`), tied directly to its owning [`CpuPhysics`].
///
/// Eliminates portable width tokens: a width validated against an AVX-512
/// target cannot be passed into a 4-lane NEON [`CpuPhysics`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpuPacketRates<'a> {
    active_lanes: u32,
    rates: &'a [SampledRate; CpuScalarOp::COUNT],
}

impl<'a> CpuPacketRates<'a> {
    pub const fn active_lanes(self) -> u32 {
        self.active_lanes
    }

    pub const fn rate(self, op: CpuScalarOp) -> SampledRate {
        self.rates[op.ordinal()]
    }

    pub const fn all(self) -> &'a [SampledRate; CpuScalarOp::COUNT] {
        self.rates
    }
}

/// Calibrated GPU scalar rates: total universal array plus opened-physics
/// narrow conversion rate handles (carrying legality + rate together, zero `.expect()`).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuScalarRates {
    pub universal: [SampledRate; GpuUniversalScalarOp::COUNT],
    f16_storage: Option<GpuF16StorageRates>,
    bf16_widen: Option<GpuBf16WidenRate>,
    bf16_narrow: Option<GpuBf16NarrowRate>,
}

impl GpuScalarRates {
    /// Infallible lookup for any universal GPU scalar op.
    pub fn universal(&self, op: GpuUniversalScalarOp) -> SampledRate {
        self.universal[op.ordinal()]
    }

    /// Opened-physics F16 storage conversions (`Some` iff the owning [`DeviceSpec`]
    /// supports GPU F16 storage). Yields both lowering legality and non-optional rates.
    pub const fn f16_storage(&self) -> Option<GpuF16StorageRates> {
        self.f16_storage
    }

    /// Opened-physics BF16 widening rate (`Some` iff the owning [`DeviceSpec`]
    /// supports GPU BF16 widening).
    pub const fn bf16_widen(&self) -> Option<GpuBf16WidenRate> {
        self.bf16_widen
    }

    /// Opened-physics BF16 narrowing rate (`Some` iff the owning [`DeviceSpec`]
    /// supports GPU BF16 narrowing).
    pub const fn bf16_narrow(&self) -> Option<GpuBf16NarrowRate> {
        self.bf16_narrow
    }

    fn narrow_cvt(&self, op: GpuNarrowCvtOp) -> Option<SampledRate> {
        match op {
            GpuNarrowCvtOp::F16ToF32 => self.f16_storage.map(GpuF16StorageRates::f16_to_f32),
            GpuNarrowCvtOp::F32ToF16 => self.f16_storage.map(GpuF16StorageRates::f32_to_f16),
            GpuNarrowCvtOp::Bf16ToF32 => self.bf16_widen.map(GpuBf16WidenRate::rate),
            GpuNarrowCvtOp::F32ToBf16 => self.bf16_narrow.map(GpuBf16NarrowRate::rate),
        }
    }
}

/// Domain-separated SHA-256 context digest over `(device_id, legality_digest_bytes)`.
///
/// Lookup/wire binding digest for [`LegalMatrixAtomId`]. Demand binding
/// ([`DevicePhysics::matrix`] / [`DevicePhysics::matrix_for_spec`]) additionally
/// enforces full typed context equality (`device_id` and `legality_key()`).
fn spec_context_digest(spec: &DeviceSpec) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"seismic.operand.matrix_context.v1\0");
    let legality = spec.legality_digest_bytes();
    hasher.update((legality.len() as u64).to_le_bytes());
    hasher.update(&legality);
    let device_id = spec.device_id().to_string();
    hasher.update((device_id.len() as u64).to_le_bytes());
    hasher.update(device_id.as_bytes());
    hasher.finalize().into()
}

/// Context-bound handle to one canonical legal matrix atom in
/// [`DeviceSpec::legal_matrix_atoms`] and [`DevicePhysics::matrices`].
///
/// All fields are private. Carries a domain-separated SHA-256 `context_digest`
/// while demand binding ([`DevicePhysics::matrix`] / [`DevicePhysics::matrix_for_spec`])
/// additionally enforces full typed context equality (`device_id` + `legality_key()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LegalMatrixAtomId {
    slot: usize,
    context_digest: [u8; 32],
    capability_index: usize,
    chosen_width: u32,
}

impl LegalMatrixAtomId {
    /// Dense canonical position within [`DeviceSpec::legal_matrix_atoms`] and
    /// [`DevicePhysics::matrices`]. Distinct from [`Self::capability_index`].
    pub const fn dense_index(self) -> usize {
        self.slot
    }

    /// Canonical physical index in `DeviceCapabilities::matrix_atoms`.
    pub const fn capability_index(self) -> usize {
        self.capability_index
    }

    pub const fn chosen_width(self) -> u32 {
        self.chosen_width
    }
}

/// Borrowed view of a calibrated matrix atom from an opened [`DevicePhysics`],
/// carrying both identity and measured rate together.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatrixServiceRef<'a> {
    service: &'a MatrixService,
}

impl<'a> MatrixServiceRef<'a> {
    pub const fn id(&self) -> LegalMatrixAtomId {
        self.service.id
    }

    pub const fn capability_index(&self) -> usize {
        self.service.capability_index
    }

    pub const fn chosen_width(&self) -> u32 {
        self.service.chosen_width
    }

    pub const fn atom(&self) -> &'a MatrixAtomSpec {
        &self.service.atom
    }

    pub const fn ops_per_ns(&self) -> SampledRate {
        self.service.ops_per_ns
    }

    pub const fn service(&self) -> &'a MatrixService {
        self.service
    }
}

/// Ordered identity record for one legal matrix atom, verified on calibration restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MatrixAtomIdentity {
    pub capability_index: usize,
    pub chosen_width: u32,
    pub scope: MatrixAtomScope,
    pub mode_edge_index: Option<u16>,
}

/// One legal, deduplicated matrix atom derived from [`DeviceSpec::legal_matrix_atoms`].
///
/// Carries a borrow of its owning [`DeviceSpec`] so demand binding
/// ([`DevicePhysics::matrix`]) verifies full typed context equality (`device_id`
/// + `legality_key()`), never relying solely on a 64-bit hash.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegalMatrixAtom<'a> {
    id: LegalMatrixAtomId,
    device_spec: &'a DeviceSpec,
    capability_index: usize,
    atom: &'a MatrixAtomSpec,
    chosen_width: u32,
    mode_requirements: Option<ExecutionModeRequirements>,
    subgroup_contract: &'a SubgroupContract,
}

impl<'a> LegalMatrixAtom<'a> {
    pub const fn id(&self) -> LegalMatrixAtomId {
        self.id
    }

    /// Original index into `DeviceCapabilities::matrix_atoms` (distinct from `id().dense_index()`).
    pub const fn capability_index(&self) -> usize {
        self.capability_index
    }

    pub const fn spec(&self) -> &'a MatrixAtomSpec {
        self.atom
    }

    pub const fn chosen_width(&self) -> u32 {
        self.chosen_width
    }

    pub const fn scope(&self) -> MatrixAtomScope {
        self.atom.scope
    }

    pub const fn mode_edge_index(&self) -> Option<u16> {
        self.atom.mode_edge_index
    }

    pub const fn mode_requirements(&self) -> Option<ExecutionModeRequirements> {
        self.mode_requirements
    }

    pub const fn subgroup_contract(&self) -> &'a SubgroupContract {
        self.subgroup_contract
    }

    pub const fn identity(&self) -> MatrixAtomIdentity {
        MatrixAtomIdentity {
            capability_index: self.capability_index,
            chosen_width: self.chosen_width,
            scope: self.atom.scope,
            mode_edge_index: self.atom.mode_edge_index,
        }
    }
}

/// Single-authority eligible packed integer dot witness derived via
/// [`PackedDotSpec::supports_direct`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegalPackedDot<'a> {
    capability_index: usize,
    sign: PackedDotSignMode,
    spec: &'a PackedDotSpec,
}

impl<'a> LegalPackedDot<'a> {
    pub const fn capability_index(&self) -> usize {
        self.capability_index
    }

    pub const fn sign(&self) -> PackedDotSignMode {
        self.sign
    }

    pub const fn spec(&self) -> &'a PackedDotSpec {
        self.spec
    }
}

/// Domain-split execution physics: CPU worker-pool vs GPU workgroup/subgroup.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionPhysics {
    Cpu(CpuPhysics),
    Gpu(GpuPhysics),
}

/// Calibrated CPU worker-pool execution rates.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuPhysics {
    pub scalar: Box<[[SampledRate; CpuScalarOp::COUNT]]>,
    pub q8: Box<[SampledRate]>,
    pub tile_session: Option<SampledRate>,
}

impl CpuPhysics {
    /// Borrow the calibrated scalar rate row for `active_lanes` (`1..=simd_lanes`),
    /// tying width legality and rates directly to this [`CpuPhysics`] instance.
    pub fn packet(&self, active_lanes: u32) -> Option<CpuPacketRates<'_>> {
        let index = active_lanes.checked_sub(1)? as usize;
        let rates = self.scalar.get(index)?;
        Some(CpuPacketRates {
            active_lanes,
            rates,
        })
    }
}

/// Calibrated GPU execution rates, split by subgroup capability so
/// `subgroup_barrier_ns` is structurally absent on workgroup-only devices and
/// non-optional on subgroup-capable devices.
#[derive(Clone, Debug, PartialEq)]
pub enum GpuPhysics {
    Workgroups {
        workgroup: WorkgroupServices,
        scalar: GpuScalarRates,
    },
    Subgroups {
        workgroup: WorkgroupServices,
        subgroup_barrier_ns: SampledRate,
        scalar: GpuScalarRates,
    },
}

impl GpuPhysics {
    pub const fn workgroup(&self) -> &WorkgroupServices {
        match self {
            Self::Workgroups { workgroup, .. } | Self::Subgroups { workgroup, .. } => workgroup,
        }
    }

    pub const fn scalar(&self) -> &GpuScalarRates {
        match self {
            Self::Workgroups { scalar, .. } | Self::Subgroups { scalar, .. } => scalar,
        }
    }

    pub const fn subgroup_barrier_ns(&self) -> Option<SampledRate> {
        match self {
            Self::Workgroups { .. } => None,
            Self::Subgroups {
                subgroup_barrier_ns,
                ..
            } => Some(*subgroup_barrier_ns),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkgroupServices {
    pub groups_per_ns: SampledRate,
    pub fma_steps_per_ns: SampledRate,
    pub fma_waves_per_ns: SampledRate,
    pub bytes_per_ns: SampledRate,
    pub barrier_ns: SampledRate,
}

/// Context-local legal matrix atom paired with its calibrated operation rate.
#[derive(Clone, Debug, PartialEq)]
pub struct MatrixService {
    pub id: LegalMatrixAtomId,
    pub capability_index: usize,
    pub chosen_width: u32,
    pub atom: MatrixAtomSpec,
    pub ops_per_ns: SampledRate,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PackedService {
    pub index: usize,
    pub instruction: PackedDotSpec,
    pub sign: PackedDotSignMode,
    pub ops_per_ns: SampledRate,
}

/// Probe-measured ceiling tables owned exclusively by [`DevicePhysics`]
/// (retired from [`DeviceSpec`] to preserve single authority).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct FloorCeilings {
    memory_tiers: BTreeMap<StoreKey, MemoryTierPhysics>,
    pipe_rates: BTreeMap<ExecutorKey, PipeRateMap>,
    submissions: BTreeMap<ExecutorKey, SubmissionPhysics>,
    #[serde(with = "map_as_entries")]
    transfer_curves: BTreeMap<TransferRouteKey, TransferCurve>,
    contention_domains: BTreeMap<ContentionDomainKey, ContentionPhysics>,
    #[serde(default)]
    port_service_model: Option<PortServiceModel>,
}

/// Persistence payload. Even an identically sized list of rates cannot
/// be transferred to another device or another ordered instruction set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationRecord {
    physical: crate::PhysicalIdentity,
    context: Box<[u8]>,
    launch_origin: DispatchEstimatorOrigin,
    matrix_identities: Vec<MatrixAtomIdentity>,
    values: Vec<(PhysicalService, SampledRate)>,
    reads: Vec<ReadObservation>,
    ceilings: FloorCeilings,
}

/// Bytes/ns for memory and issued loads+stores, ns/event for synchronization
/// and dispatch, ops/ns for arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhysicalService {
    DramRead,
    L2Read,
    LoadStore,
    Launch,
    VectorF32,
    WorkgroupMemory,
    WorkgroupBarrier,
    SubgroupBarrier,
    Matrix(LegalMatrixAtomId),
    PackedIntDot(usize, PackedDotSignMode),
    CpuScalar(CpuScalarOp, u32),
    /// Uniform activation packets/ns by valid prefix length.
    CpuQ8(u32),
    /// Live GPU elements/ns, distinct from CPU packets per worker.
    GpuScalar(GpuScalarOp),
    /// Whole worker cohort, completed AMX configure/release pairs per ns.
    CpuTileSession,
    /// One active thread publishing its group id, groups/ns.
    GpuGroup,
    /// Dependent FMA steps/ns on one group of `gpu_fma_width` threads.
    GpuFmaStep,
    /// Group-wide FMA steps/ns across the confirmed parallel grid.
    GpuFmaWave,
}

impl PhysicalService {
    fn admits(self, rate: SampledRate) -> bool {
        !rate.includes_dispatch()
            || !matches!(
                self,
                Self::Launch | Self::CpuScalar(..) | Self::CpuQ8(..) | Self::CpuTileSession
            )
    }
}

/// Single-authority empirical device physics bound to one [`DeviceSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct DevicePhysics {
    load_store: SampledRate,
    launch: LaunchRate,
    vector_f32: SampledRate,
    spec: std::sync::Arc<DeviceSpec>,
    spec_context_digest: [u8; 32],
    memory: MemoryPhysics,
    execution: ExecutionPhysics,
    matrices: Box<[MatrixService]>,
    /// Precomputed `capability_index -> canonical slot in matrices`, resolving both
    /// primary and duplicate `(atom, chosen_width)` aliases in O(1).
    matrix_capability_to_slot: Box<[Option<usize>]>,
    dots: Box<[PackedService]>,
    ceilings: FloorCeilings,
}

impl DevicePhysics {
    pub fn load_store(&self) -> f64 {
        self.load_store.nominal()
    }
    pub fn launch(&self) -> f64 {
        self.launch.nominal()
    }
    pub fn vector_f32(&self) -> f64 {
        self.vector_f32.nominal()
    }

    pub fn spec(&self) -> &std::sync::Arc<DeviceSpec> {
        &self.spec
    }

    pub fn required_services(&self) -> Vec<PhysicalService> {
        self.spec
            .service_keys(self.memory.dram_read().is_some(), self.memory.l2_read().is_some())
    }

    pub fn vector_f32_samples(&self) -> SampledRate {
        self.vector_f32
    }
    pub fn launch_samples(&self) -> SampledRate {
        self.launch.rate()
    }
    pub fn launch_rate(&self) -> LaunchRate {
        self.launch
    }
    pub fn launch_origin(&self) -> DispatchEstimatorOrigin {
        self.launch.origin()
    }
    pub fn load_store_samples(&self) -> SampledRate {
        self.load_store
    }

    pub fn memory(&self) -> &MemoryPhysics {
        &self.memory
    }
    pub fn execution(&self) -> &ExecutionPhysics {
        &self.execution
    }
    pub fn matrices(&self) -> &[MatrixService] {
        &self.matrices
    }
    /// Iterate opened-physics borrowed [`MatrixServiceRef`] handles carrying both
    /// identity and calibrated rate together.
    pub fn matrix_services(&self) -> impl ExactSizeIterator<Item = MatrixServiceRef<'_>> {
        self.matrices
            .iter()
            .map(|service| MatrixServiceRef { service })
    }
    /// Demand-binding lookup for a [`LegalMatrixAtom`] enforcing **full typed
    /// context equality** (`device_id` and `legality_key()`), using `context_hint`
    /// strictly as a fast reject hint — never sole identity equality.
    pub fn matrix(&self, atom: LegalMatrixAtom<'_>) -> Result<MatrixServiceRef<'_>, UnsupportedService> {
        self.matrix_for_spec(atom.device_spec, atom.id())
            .filter(|service| service.atom() == atom.spec())
            .ok_or(UnsupportedService(PhysicalService::Matrix(atom.id())))
    }

    /// Demand-binding lookup for `(spec, id)` enforcing **full typed context
    /// equality** (`spec.device_id() == self.spec.device_id()` and
    /// `spec.legality_key() == self.spec.legality_key()`), in addition to the
    /// domain-separated SHA-256 `context_digest`.
    pub fn matrix_for_spec(
        &self,
        spec: &DeviceSpec,
        id: LegalMatrixAtomId,
    ) -> Option<MatrixServiceRef<'_>> {
        if id.context_digest != self.spec_context_digest {
            return None;
        }
        if spec.device_id() != self.spec.device_id()
            || spec.legality_key() != self.spec.legality_key()
        {
            return None;
        }
        self.matrices
            .get(id.slot)
            .filter(|service| service.id == id)
            .map(|service| MatrixServiceRef { service })
    }
    /// O(1) lookup by physical `capability_index` into `DeviceCapabilities::matrix_atoms`.
    ///
    /// Both primary and duplicate `(atom, chosen_width)` alias capability indices
    /// resolve deterministically to their canonical [`MatrixServiceRef`].
    pub fn resolve_matrix(&self, capability_index: usize) -> Option<MatrixServiceRef<'_>> {
        let slot = (*self.matrix_capability_to_slot.get(capability_index)?)?;
        self.matrices
            .get(slot)
            .map(|service| MatrixServiceRef { service })
    }
    pub fn packed_dots(&self) -> &[PackedService] {
        &self.dots
    }

    /// Record probe-measured [`MemoryTierPhysics`] for `store` on this [`DevicePhysics`].
    pub fn record_memory_tier_physics(
        &mut self,
        store: impl Into<StoreKey>,
        physics: MemoryTierPhysics,
    ) -> Result<(), CalibrationError> {
        physics.validate()?;
        self.ceilings.memory_tiers.insert(store.into(), physics);
        Ok(())
    }

    pub fn with_memory_tier_physics(
        mut self,
        store: impl Into<StoreKey>,
        physics: MemoryTierPhysics,
    ) -> Result<Self, CalibrationError> {
        self.record_memory_tier_physics(store, physics)?;
        Ok(self)
    }

    pub fn memory_tier_physics(&self, store: &StoreKey) -> Option<&MemoryTierPhysics> {
        self.ceilings.memory_tiers.get(store)
    }

    /// Record probe-measured [`PipeRateMap`] for `executor` on this [`DevicePhysics`].
    pub fn record_pipe_rates(&mut self, executor: impl Into<ExecutorKey>, rates: PipeRateMap) {
        self.ceilings.pipe_rates.insert(executor.into(), rates);
    }

    pub fn with_pipe_rates(
        mut self,
        executor: impl Into<ExecutorKey>,
        rates: PipeRateMap,
    ) -> Self {
        self.record_pipe_rates(executor, rates);
        self
    }

    pub fn pipe_rates(&self, executor: &ExecutorKey) -> Option<&PipeRateMap> {
        self.ceilings.pipe_rates.get(executor)
    }

    /// Record probe-measured [`SubmissionPhysics`] for `executor` on this [`DevicePhysics`].
    pub fn record_submission_physics(
        &mut self,
        executor: impl Into<ExecutorKey>,
        submission: SubmissionPhysics,
    ) {
        self.ceilings.submissions.insert(executor.into(), submission);
    }

    pub fn with_submission_physics(
        mut self,
        executor: impl Into<ExecutorKey>,
        submission: SubmissionPhysics,
    ) -> Self {
        self.record_submission_physics(executor, submission);
        self
    }

    pub fn submission_physics(&self, executor: &ExecutorKey) -> Option<&SubmissionPhysics> {
        self.ceilings.submissions.get(executor)
    }

    /// Record a probe-measured directed [`TransferCurve`] for `route` on this [`DevicePhysics`].
    pub fn record_transfer_curve(&mut self, route: TransferRouteKey, curve: TransferCurve) {
        self.ceilings.transfer_curves.insert(route, curve);
    }

    pub fn with_transfer_curve(mut self, route: TransferRouteKey, curve: TransferCurve) -> Self {
        self.record_transfer_curve(route, curve);
        self
    }

    pub fn transfer_curve(&self, route: &TransferRouteKey) -> Option<&TransferCurve> {
        self.ceilings.transfer_curves.get(route)
    }

    /// Record probe-measured [`ContentionPhysics`] for `domain` on this [`DevicePhysics`].
    pub fn record_contention_physics(
        &mut self,
        domain: impl Into<ContentionDomainKey>,
        physics: ContentionPhysics,
    ) -> Result<(), CalibrationError> {
        physics.validate()?;
        self.ceilings
            .contention_domains
            .insert(domain.into(), physics);
        Ok(())
    }

    pub fn with_contention_physics(
        mut self,
        domain: impl Into<ContentionDomainKey>,
        physics: ContentionPhysics,
    ) -> Result<Self, CalibrationError> {
        self.record_contention_physics(domain, physics)?;
        Ok(self)
    }

    pub fn contention_physics(&self, domain: &ContentionDomainKey) -> Option<&ContentionPhysics> {
        self.ceilings.contention_domains.get(domain)
    }

    /// Record a validated topology-derived [`PortServiceModel`] on this [`DevicePhysics`].
    pub fn record_port_service_model(
        &mut self,
        model: PortServiceModel,
    ) -> Result<(), CalibrationError> {
        model.validate().map_err(|_| CalibrationError::InvalidMeasurement {
            field: "DevicePhysics.port_service_model",
            value: f64::NAN,
        })?;
        self.ceilings.port_service_model = Some(model);
        Ok(())
    }

    pub fn with_port_service_model(
        mut self,
        model: PortServiceModel,
    ) -> Result<Self, CalibrationError> {
        self.record_port_service_model(model)?;
        Ok(self)
    }

    pub fn port_service_model(&self) -> Option<&PortServiceModel> {
        self.ceilings.port_service_model.as_ref()
    }

    /// Convenience fixture builder for tests and controlled evaluations.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn test_fixture(
        spec: &DeviceSpec,
        probe: impl FnMut(PhysicalService) -> Result<f64, String>,
    ) -> Result<Self, CalibrationFailure> {
        spec.calibrate_fixture(probe)
    }

    /// Check a dynamic demand against the target's instruction set.
    /// Universal and domain-guaranteed rates have infallible accessors on
    /// [`DevicePhysics`], [`CpuPhysics`], and [`GpuPhysics`].
    pub fn get(&self, service: PhysicalService) -> Result<f64, UnsupportedService> {
        self.get_samples(service).map(SampledRate::nominal)
    }

    pub fn get_samples(&self, service: PhysicalService) -> Result<SampledRate, UnsupportedService> {
        use ExecutionPhysics::*;
        use PhysicalService::*;
        match service {
            LoadStore => Ok(self.load_store),
            Launch => Ok(self.launch.rate()),
            VectorF32 => Ok(self.vector_f32),
            DramRead => self
                .memory
                .dram_read()
                .ok_or(UnsupportedService(service)),
            L2Read => self.memory.l2_read().ok_or(UnsupportedService(service)),
            CpuScalar(op, active) => match &self.execution {
                Cpu(cpu) => cpu
                    .packet(active)
                    .map(|row| row.rate(op))
                    .ok_or(UnsupportedService(service)),
                Gpu(_) => Err(UnsupportedService(service)),
            },
            GpuScalar(op) => match &self.execution {
                Gpu(gpu) => match op {
                    GpuScalarOp::Universal(u) => Ok(gpu.scalar().universal(u)),
                    GpuScalarOp::NarrowCvt(n) => gpu
                        .scalar()
                        .narrow_cvt(n)
                        .ok_or(UnsupportedService(service)),
                },
                Cpu(_) => Err(UnsupportedService(service)),
            },
            CpuQ8(valid) => match &self.execution {
                Cpu(cpu) => valid
                    .checked_sub(1)
                    .and_then(|i| cpu.q8.get(i as usize))
                    .copied()
                    .ok_or(UnsupportedService(service)),
                Gpu(_) => Err(UnsupportedService(service)),
            },
            GpuGroup | GpuFmaStep | GpuFmaWave => match &self.execution {
                Cpu(_) => Err(UnsupportedService(service)),
                Gpu(gpu) => {
                    let wg = gpu.workgroup();
                    Ok(match service {
                        GpuGroup => wg.groups_per_ns,
                        GpuFmaStep => wg.fma_steps_per_ns,
                        GpuFmaWave => wg.fma_waves_per_ns,
                        _ => unreachable!(),
                    })
                }
            },
            WorkgroupMemory | WorkgroupBarrier => match &self.execution {
                Cpu(_) => Err(UnsupportedService(service)),
                Gpu(gpu) => {
                    let wg = gpu.workgroup();
                    Ok(if service == WorkgroupMemory {
                        wg.bytes_per_ns
                    } else {
                        wg.barrier_ns
                    })
                }
            },
            SubgroupBarrier => match &self.execution {
                Gpu(GpuPhysics::Subgroups {
                    subgroup_barrier_ns,
                    ..
                }) => Ok(*subgroup_barrier_ns),
                Cpu(_) | Gpu(GpuPhysics::Workgroups { .. }) => Err(UnsupportedService(service)),
            },
            CpuTileSession => match &self.execution {
                Cpu(CpuPhysics {
                    tile_session: Some(rate),
                    ..
                }) => Ok(*rate),
                _ => Err(UnsupportedService(service)),
            },
            Matrix(id) => {
                if id.context_digest != self.spec_context_digest {
                    return Err(UnsupportedService(service));
                }
                self.matrices
                    .get(id.slot)
                    .filter(|m| m.id == id)
                    .map(|m| m.ops_per_ns)
                    .ok_or(UnsupportedService(service))
            }
            PackedIntDot(index, sign) => self
                .dots
                .iter()
                .find(|d| d.index == index && d.sign == sign)
                .map(|d| d.ops_per_ns)
                .ok_or(UnsupportedService(service)),
        }
    }

    pub fn observations(&self) -> CalibrationRecord {
        let entries = self
            .required_services()
            .into_iter()
            .map(|key| {
                (
                    key,
                    self.get_samples(key)
                        .expect("required service in verified calibration"),
                )
            })
            .collect();
        let reads = self.memory.curve().observations().to_vec();
        let matrix_identities = self
            .spec
            .legal_matrix_atoms()
            .into_iter()
            .map(|a| a.identity())
            .collect();
        CalibrationRecord {
            physical: self.spec.device_id().clone(),
            context: self.spec.legality_digest_bytes().into_boxed_slice(),
            launch_origin: self.launch.origin(),
            matrix_identities,
            values: entries,
            reads,
            ceilings: self.ceilings.clone(),
        }
    }

    fn checked(
        device: &DeviceSpec,
        observations: CalibrationRecord,
    ) -> Result<Self, CalibrationFailure> {
        use CalibrationFailure::InvalidCalibration;
        use PhysicalService::*;
        let CalibrationRecord {
            physical,
            context,
            launch_origin,
            matrix_identities,
            values,
            reads,
            ceilings,
        } = observations;
        if &physical != device.device_id() || *context != *device.legality_digest_bytes() {
            return Err(InvalidCalibration);
        }
        let (legal_atoms, capability_to_slot) = device.legal_matrix_atoms_with_alias_map();
        let expected_identities: Vec<MatrixAtomIdentity> =
            legal_atoms.iter().map(LegalMatrixAtom::identity).collect();
        if matrix_identities != expected_identities {
            return Err(InvalidCalibration);
        }
        let curve = OperationalReads::checked(device, reads).ok_or(InvalidCalibration)?;

        let mut entries = values.into_iter().peekable();
        let has_dram = matches!(entries.peek(), Some((DramRead, _)));
        let dram_read = if has_dram {
            match entries.next() {
                Some((DramRead, v)) if DramRead.admits(v) => Some(v),
                _ => return Err(InvalidCalibration),
            }
        } else {
            None
        };
        let has_l2 = matches!(entries.peek(), Some((L2Read, _)));
        let l2_read = if has_l2 {
            match entries.next() {
                Some((L2Read, v)) if L2Read.admits(v) => Some(v),
                _ => return Err(InvalidCalibration),
            }
        } else {
            None
        };
        let l2_capacity_bytes = device.reported_l2_capacity_bytes();
        let memory = match (dram_read, l2_read, l2_capacity_bytes) {
            (Some(dram_read), Some(l2_read), Some(l2_capacity_bytes)) => MemoryPhysics::Attributed {
                dram_read,
                l2_read,
                l2_capacity_bytes,
                curve,
            },
            // Attributed L2 pricing requires an explicit non-zero hardware-reported L2 capacity.
            (Some(_), Some(_), None) => return Err(InvalidCalibration),
            (dram_read, l2_read, _) => MemoryPhysics::Operational {
                dram_read,
                l2_read,
                curve,
            },
        };

        let mut take = |key: PhysicalService| match entries.next() {
            Some((k, v)) if k == key && key.admits(v) => Ok(v),
            _ => Err(InvalidCalibration),
        };

        let load_store = take(LoadStore)?;
        let launch_sampled = take(Launch)?;
        let launch = LaunchRate::new(launch_sampled, launch_origin)
            .map_err(|_| InvalidCalibration)?;
        let vector_f32 = take(VectorF32)?;

        let execution = if let Some(lanes) = device.cpu_simd_lanes() {
            let scalar = (1..=lanes)
                .map(|active| {
                    let rates = CpuScalarOp::ALL
                        .into_iter()
                        .map(|op| take(CpuScalar(op, active)))
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok::<_, CalibrationFailure>(
                        rates
                            .try_into()
                            .expect("one rate per CPU scalar operation"),
                    )
                })
                .collect::<Result<Box<[_]>, _>>()?;
            let q8 = device
                .cpu_q8_keys()
                .map(&mut take)
                .collect::<Result<Box<[_]>, _>>()?;
            let tile_session = device
                .amx_tile_input()
                .map(|_| take(CpuTileSession))
                .transpose()?;
            ExecutionPhysics::Cpu(CpuPhysics {
                scalar,
                q8,
                tile_session,
            })
        } else {
            let workgroup = WorkgroupServices {
                bytes_per_ns: take(WorkgroupMemory)?,
                barrier_ns: take(WorkgroupBarrier)?,
                groups_per_ns: take(GpuGroup)?,
                fma_steps_per_ns: take(GpuFmaStep)?,
                fma_waves_per_ns: take(GpuFmaWave)?,
            };
            let subgroup_barrier_ns = if device.has_full_subgroups() {
                Some(take(SubgroupBarrier)?)
            } else {
                None
            };
            let universal_vec = GpuUniversalScalarOp::ALL
                .into_iter()
                .map(|op| take(GpuScalar(GpuScalarOp::Universal(op))))
                .collect::<Result<Vec<_>, _>>()?;
            let universal: [SampledRate; GpuUniversalScalarOp::COUNT] = universal_vec
                .try_into()
                .expect("one rate per universal GPU scalar op");
            let f16_storage = if device.supports_gpu_f16_storage() {
                let f16_to_f32 = take(GpuScalar(GpuScalarOp::NarrowCvt(
                    GpuNarrowCvtOp::F16ToF32,
                )))?;
                let f32_to_f16 = take(GpuScalar(GpuScalarOp::NarrowCvt(
                    GpuNarrowCvtOp::F32ToF16,
                )))?;
                Some(GpuF16StorageRates {
                    f16_to_f32,
                    f32_to_f16,
                })
            } else {
                None
            };
            let bf16_widen = if device.supports_gpu_bf16_widen() {
                Some(GpuBf16WidenRate {
                    rate: take(GpuScalar(GpuScalarOp::NarrowCvt(
                        GpuNarrowCvtOp::Bf16ToF32,
                    )))?,
                })
            } else {
                None
            };
            let bf16_narrow = if device.supports_gpu_bf16_narrow() {
                Some(GpuBf16NarrowRate {
                    rate: take(GpuScalar(GpuScalarOp::NarrowCvt(
                        GpuNarrowCvtOp::F32ToBf16,
                    )))?,
                })
            } else {
                None
            };
            let scalar = GpuScalarRates {
                universal,
                f16_storage,
                bf16_widen,
                bf16_narrow,
            };
            ExecutionPhysics::Gpu(match subgroup_barrier_ns {
                Some(subgroup_barrier_ns) => GpuPhysics::Subgroups {
                    workgroup,
                    subgroup_barrier_ns,
                    scalar,
                },
                None => GpuPhysics::Workgroups { workgroup, scalar },
            })
        };

        let mut matrices = Vec::with_capacity(legal_atoms.len());
        for legal in &legal_atoms {
            matrices.push(MatrixService {
                id: legal.id(),
                capability_index: legal.capability_index(),
                chosen_width: legal.chosen_width(),
                atom: legal.spec().clone(),
                ops_per_ns: take(Matrix(legal.id()))?,
            });
        }

        let mut dots = Vec::new();
        for legal in device.legal_packed_dots() {
            dots.push(PackedService {
                index: legal.capability_index(),
                sign: legal.sign(),
                instruction: legal.spec().clone(),
                ops_per_ns: take(PackedIntDot(legal.capability_index(), legal.sign()))?,
            });
        }

        if entries.next().is_some() {
            return Err(InvalidCalibration);
        }

        for tier in ceilings.memory_tiers.values() {
            tier.validate().map_err(|_| InvalidCalibration)?;
        }
        for domain in ceilings.contention_domains.values() {
            domain.validate().map_err(|_| InvalidCalibration)?;
        }
        if let Some(port_model) = &ceilings.port_service_model {
            port_model.validate().map_err(|_| InvalidCalibration)?;
        }

        Ok(Self {
            load_store,
            launch,
            vector_f32,
            spec_context_digest: spec_context_digest(device),
            spec: std::sync::Arc::new(device.clone()),
            memory,
            execution,
            matrices: matrices.into(),
            matrix_capability_to_slot: capability_to_slot.into_boxed_slice(),
            dots: dots.into(),
            ceilings,
        })
    }
}

impl MeasuredCeilings for DevicePhysics {
    fn check_executor(&self, executor: &ExecutorKey) -> Result<(), CalibrationError> {
        if self.ceilings.pipe_rates.contains_key(executor)
            || self.ceilings.submissions.contains_key(executor)
        {
            Ok(())
        } else {
            Err(CalibrationError::MissingExecutor(executor.clone()))
        }
    }

    fn store_peak_bw_gbs(
        &self,
        store: &StoreKey,
    ) -> Result<Measured<GigaBytesPerSec>, CalibrationError> {
        let tier = self
            .ceilings
            .memory_tiers
            .get(store)
            .ok_or_else(|| CalibrationError::MissingStore(store.clone()))?;
        tier.validate()?;
        tier.peak_bw_gbs
            .ok_or_else(|| CalibrationError::MissingStorePeakBandwidth(store.clone()))
    }

    fn store_shared_pool_domain(&self, store: &StoreKey) -> Option<&ContentionDomainKey> {
        self.ceilings
            .memory_tiers
            .get(store)
            .and_then(|tier| tier.shared_pool_domain.as_ref())
    }

    fn shared_pool_bw_gbs(
        &self,
        pool_domain: &ContentionDomainKey,
    ) -> Result<Option<Measured<GigaBytesPerSec>>, CalibrationError> {
        match self.ceilings.contention_domains.get(pool_domain) {
            Some(spec) => {
                spec.validate()?;
                Ok(Some(spec.peak_bw_gbs))
            }
            None => Ok(None),
        }
    }

    fn alu_matrix_concurrency(
        &self,
        executor: &ExecutorKey,
    ) -> Result<Option<Measured<Ratio>>, CalibrationError> {
        let rates = self
            .ceilings
            .pipe_rates
            .get(executor)
            .ok_or_else(|| CalibrationError::MissingExecutor(executor.clone()))?;
        Ok(rates.alu_matrix_concurrency)
    }

    fn pipe_rate_gops(
        &self,
        executor: &ExecutorKey,
        pipe: &PipeKind,
    ) -> Result<Measured<GigaOpsPerSec>, CalibrationError> {
        let rates = self
            .ceilings
            .pipe_rates
            .get(executor)
            .ok_or_else(|| CalibrationError::MissingExecutor(executor.clone()))?;
        rates.try_rate_gops(executor, pipe).copied()
    }

    fn transfer_us(
        &self,
        src: &StoreKey,
        dst: &StoreKey,
        transfer_bytes: u64,
        queue_depth: u32,
    ) -> Result<f64, CalibrationError> {
        let key = TransferRouteKey::new(src.clone(), dst.clone());
        let curve = self
            .ceilings
            .transfer_curves
            .get(&key)
            .ok_or_else(|| CalibrationError::MissingRoute {
                src: src.clone(),
                dst: dst.clone(),
            })?;
        curve.try_transfer_us(src, dst, transfer_bytes, queue_depth)
    }

    fn contention_domain(
        &self,
        domain: &ContentionDomainKey,
    ) -> Result<&ContentionPhysics, CalibrationError> {
        let spec = self
            .ceilings
            .contention_domains
            .get(domain)
            .ok_or_else(|| CalibrationError::MissingContentionDomain(domain.clone()))?;
        spec.validate()?;
        Ok(spec)
    }

    fn shared_execution_units(
        &self,
        executor: &ExecutorKey,
    ) -> Result<&[SharedExecutionUnit], CalibrationError> {
        let rates = self
            .ceilings
            .pipe_rates
            .get(executor)
            .ok_or_else(|| CalibrationError::MissingExecutor(executor.clone()))?;
        Ok(rates.shared_units.as_slice())
    }

    fn port_service_model(&self) -> Option<&PortServiceModel> {
        self.ceilings.port_service_model.as_ref()
    }
}

impl Serialize for DevicePhysics {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.observations().serialize(serializer)
    }
}

impl DeviceSpec {
    /// Actual probe block width. A variable subgroup domain need not
    /// execute this block as one hardware subgroup.
    pub fn gpu_fma_width(&self) -> u32 {
        let subgroup = &self.capabilities().subgroup;
        subgroup
            .preferred_fixed_width()
            .or_else(|| subgroup.max_width())
            .unwrap_or(self.limits().max_threads_per_cta)
    }

    /// Single-authority static legality predicate for native GPU F16 storage
    /// conversions (`F16ToF32` / `F32ToF16`). On an opened [`DevicePhysics`],
    /// [`GpuScalarRates::f16_storage`] returns `Some(GpuF16StorageRates)` iff this is true.
    pub fn supports_gpu_f16_storage(&self) -> bool {
        self.cpu_simd_lanes().is_none() && self.capabilities().storage.storage_buffer_16bit
    }

    /// Single-authority static legality predicate for native GPU BF16 widening
    /// (`Bf16ToF32`). On an opened [`DevicePhysics`], [`GpuScalarRates::bf16_widen`]
    /// returns `Some(GpuBf16WidenRate)` iff this is true.
    pub fn supports_gpu_bf16_widen(&self) -> bool {
        use crate::DialectVersionFloor::*;
        let storage = self.capabilities().storage;
        match self.dialect_floor() {
            CpuIsa { .. } => false,
            CudaPtx { .. } => true,
            MetalMsl {
                msl_major,
                msl_minor,
                ..
            } => (msl_major, msl_minor) >= (3, 1),
            VulkanSpirv { .. } => storage.storage_buffer_16bit && storage.supports_int16_arithmetic(),
        }
    }

    /// Single-authority static legality predicate for native GPU BF16 narrowing
    /// (`F32ToBf16`). On an opened [`DevicePhysics`], [`GpuScalarRates::bf16_narrow`]
    /// returns `Some(GpuBf16NarrowRate)` iff this is true.
    pub fn supports_gpu_bf16_narrow(&self) -> bool {
        use crate::DialectVersionFloor::*;
        let storage = self.capabilities().storage;
        match self.dialect_floor() {
            CpuIsa { .. } => false,
            CudaPtx {
                sm_arch, ptx_major, ..
            } => sm_arch >= 80 && ptx_major >= 7,
            MetalMsl {
                msl_major,
                msl_minor,
                ..
            } => (msl_major, msl_minor) >= (3, 1),
            VulkanSpirv { .. } => storage.storage_buffer_16bit && storage.supports_int16_arithmetic(),
        }
    }

    /// Complete ordered list of legal GPU scalar operations on this target
    /// (empty on CPU targets).
    pub fn gpu_scalar_ops(&self) -> Vec<GpuScalarOp> {
        if self.cpu_simd_lanes().is_some() {
            return Vec::new();
        }
        let mut ops: Vec<GpuScalarOp> = GpuUniversalScalarOp::ALL
            .into_iter()
            .map(GpuScalarOp::Universal)
            .collect();
        if self.supports_gpu_f16_storage() {
            ops.push(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F16ToF32));
            ops.push(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F32ToF16));
        }
        if self.supports_gpu_bf16_widen() {
            ops.push(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::Bf16ToF32));
        }
        if self.supports_gpu_bf16_narrow() {
            ops.push(GpuScalarOp::NarrowCvt(GpuNarrowCvtOp::F32ToBf16));
        }
        ops
    }

    /// Compute canonical deduplicated legal matrix atoms AND the full
    /// `capability_index -> canonical slot` map (preserving duplicate aliases).
    fn legal_matrix_atoms_with_alias_map(&self) -> (Vec<LegalMatrixAtom<'_>>, Vec<Option<usize>>) {
        let is_cpu = self.cpu_simd_lanes().is_some();
        let context_digest = spec_context_digest(self);
        let cap_len = self.capabilities().matrix_atoms.len();
        let mut alias_to_canonical = vec![None; cap_len];
        let mut result: Vec<LegalMatrixAtom<'_>> = Vec::new();
        for handle in self.matrix_atom_handles() {
            if !handle.is_subgroup_legal() {
                continue;
            }
            let chosen_width = if is_cpu {
                handle.required_subgroup_size().unwrap_or(1)
            } else {
                if !matches!(
                    handle.scope(),
                    MatrixAtomScope::Subgroup | MatrixAtomScope::Threadgroup { .. }
                ) {
                    continue;
                }
                let width = handle
                    .required_subgroup_size()
                    .unwrap_or_else(|| self.capabilities().subgroup.fixed_width_or_scalar());
                if width <= 1 {
                    continue;
                }
                width
            };
            if let Some(canonical_slot) = result
                .iter()
                .position(|prev| prev.atom == handle.spec() && prev.chosen_width == chosen_width)
            {
                alias_to_canonical[handle.atom_index()] = Some(canonical_slot);
                continue;
            }
            let slot = result.len();
            alias_to_canonical[handle.atom_index()] = Some(slot);
            result.push(LegalMatrixAtom {
                id: LegalMatrixAtomId {
                    slot,
                    context_digest,
                    capability_index: handle.atom_index(),
                    chosen_width,
                },
                device_spec: self,
                capability_index: handle.atom_index(),
                atom: handle.spec(),
                chosen_width,
                mode_requirements: handle.mode_requirements(),
                subgroup_contract: handle.subgroup_contract(),
            });
        }
        (result, alias_to_canonical)
    }

    /// Single shared filter for legal, calibrated matrix atoms.
    ///
    /// Per-backend semantics:
    /// - **CPU:** preserves `MatrixAtomScope::Thread` atoms (e.g. Intel AMX, `chosen_width = 1`).
    /// - **GPU:** admits `Subgroup` / `Threadgroup` atoms with `chosen_width > 1`
    ///   (excludes `Thread` and scalar width `<= 1`).
    ///
    /// Deduplicates identical `(atom, chosen_width)` aliases while preserving the
    /// original `capability_index` alongside the context-bound [`LegalMatrixAtomId`].
    pub fn legal_matrix_atoms(&self) -> Vec<LegalMatrixAtom<'_>> {
        self.legal_matrix_atoms_with_alias_map().0
    }

    /// Look up one legal matrix atom by its context-bound [`LegalMatrixAtomId`].
    /// Returns `None` if `id` belongs to a different [`DeviceSpec`].
    pub fn legal_matrix_atom(&self, id: LegalMatrixAtomId) -> Option<LegalMatrixAtom<'_>> {
        if id.context_digest != spec_context_digest(self) {
            return None;
        }
        self.legal_matrix_atoms()
            .into_iter()
            .nth(id.slot)
            .filter(|atom| atom.id() == id)
    }

    /// Resolve a physical `capability_index` (from `DeviceCapabilities::matrix_atoms`)
    /// to its canonical [`LegalMatrixAtom`], including duplicate `(atom, chosen_width)` aliases.
    pub fn legal_matrix_atom_for_capability(
        &self,
        capability_index: usize,
    ) -> Option<LegalMatrixAtom<'_>> {
        let (atoms, alias_map) = self.legal_matrix_atoms_with_alias_map();
        let slot = (*alias_map.get(capability_index)?)?;
        atoms.into_iter().nth(slot)
    }

    /// Single shared eligibility filter for hardware packed integer dot-product
    /// instructions, backed directly by [`PackedDotSpec::supports_direct`].
    pub fn legal_packed_dots(&self) -> Vec<LegalPackedDot<'_>> {
        let mut result: Vec<LegalPackedDot<'_>> = Vec::new();
        for (capability_index, dot) in self.capabilities().packed_dots.iter().enumerate() {
            for &sign in &dot.sign_modes {
                if dot.supports_direct(sign)
                    && !result
                        .iter()
                        .any(|prev| prev.capability_index == capability_index && prev.sign == sign)
                {
                    result.push(LegalPackedDot {
                        capability_index,
                        sign,
                        spec: dot,
                    });
                }
            }
        }
        result
    }

    /// Matches the CPU emitter: x86 VNNI prefers mixed weights and
    /// signed activations. Otherwise require a non-saturating signed dot.
    pub fn cpu_q8_dot(&self) -> Option<(usize, PackedDotSignMode)> {
        use PackedDotSignMode::{MixedSignedness, SignedSigned};
        let crate::DialectVersionFloor::CpuIsa { arch, .. } = self.dialect_floor() else {
            return None;
        };
        let dots = self.legal_packed_dots();
        let find = |sign| {
            dots.iter()
                .find(|d| d.sign() == sign)
                .map(|d| (d.capability_index(), d.sign()))
        };
        if arch == crate::CpuArchKind::X86_64 {
            if let Some(dot) = find(MixedSignedness) {
                return Some(dot);
            }
        }
        find(SignedSigned)
    }

    /// Matches the GPU `QuantizeActivationI8` subwarp dot emitter (`dp4a.s32.s32`):
    /// requires a non-saturating direct signed-signed packed 4x8-bit dot on a GPU target.
    pub fn gpu_q8_dot(&self) -> Option<(usize, PackedDotSignMode)> {
        if self.cpu_simd_lanes().is_some() {
            return None;
        }
        self.legal_packed_dots()
            .into_iter()
            .find(|d| d.sign() == PackedDotSignMode::SignedSigned)
            .map(|d| (d.capability_index(), d.sign()))
    }

    /// The tile session is shared by all products using the same 16x64B
    /// palette. A target with no such instruction never probes tile state.
    pub fn amx_tile_input(&self) -> Option<crate::MatrixElem> {
        if !matches!(
            self.dialect_floor(),
            crate::DialectVersionFloor::CpuIsa {
                arch: crate::CpuArchKind::X86_64,
                ..
            }
        ) {
            return None;
        }
        let caps = self.capabilities();
        caps.matrix_atoms
            .iter()
            .find_map(|atom| atom.amx_input(&caps.execution_mode_edges))
    }

    fn cpu_q8_keys(&self) -> impl Iterator<Item = PhysicalService> {
        let max = if self.cpu_q8_dot().is_some() {
            seismic_lang::cpu::CPU_Q8_GROUP as u32
        } else {
            0
        };
        (1..=max).map(PhysicalService::CpuQ8)
    }

    /// Hardware-reported non-zero L2 / unified-L2 cache capacity in bytes, if present.
    pub fn reported_l2_capacity_bytes(&self) -> Option<NonZeroU64> {
        let levels = &self.hierarchy().memory_levels;
        levels
            .iter()
            .find(|l| l.role == MemoryLevelRole::L2)
            .or_else(|| levels.iter().find(|l| l.role == MemoryLevelRole::UnifiedL2Dram))
            .and_then(|l| l.capacity_bytes)
            .and_then(NonZeroU64::new)
    }

    fn has_full_subgroups(&self) -> bool {
        let caps = self.capabilities();
        caps.subgroup_ops.basic && caps.subgroup.full_widths().next().is_some()
    }

    fn service_keys(&self, include_dram: bool, include_l2: bool) -> Vec<PhysicalService> {
        use PhysicalService::*;
        let mut keys = Vec::new();
        if include_dram {
            keys.push(DramRead);
        }
        if include_l2 {
            keys.push(L2Read);
        }
        keys.extend([LoadStore, Launch, VectorF32]);
        if let Some(lanes) = self.cpu_simd_lanes() {
            for active in 1..=lanes {
                keys.extend(CpuScalarOp::ALL.map(|op| CpuScalar(op, active)));
            }
            keys.extend(self.cpu_q8_keys());
            if self.amx_tile_input().is_some() {
                keys.push(CpuTileSession);
            }
        } else {
            keys.extend([
                WorkgroupMemory,
                WorkgroupBarrier,
                GpuGroup,
                GpuFmaStep,
                GpuFmaWave,
            ]);
            if self.has_full_subgroups() {
                keys.push(SubgroupBarrier);
            }
            keys.extend(self.gpu_scalar_ops().into_iter().map(GpuScalar));
        }
        keys.extend(self.legal_matrix_atoms().into_iter().map(|a| Matrix(a.id())));
        keys.extend(
            self.legal_packed_dots()
                .into_iter()
                .map(|d| PackedIntDot(d.capability_index(), d.sign())),
        );
        keys
    }

    /// Reject stale, reordered, incomplete, extra and invalid service records.
    pub fn restore_calibration(
        &self,
        observations: CalibrationRecord,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        DevicePhysics::checked(self, observations)
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub fn calibrate_fixture(
        &self,
        mut probe: impl FnMut(PhysicalService) -> Result<f64, String>,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        self.calibrate_sampled_fixture(|key| SampledRate::single(probe(key)?))
    }

    /// Synthetic test-only operational calibration convenience constructor.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn calibrate_operational(
        &self,
        reads: Vec<ReadObservation>,
        mut probe: impl FnMut(PhysicalService) -> Result<f64, String>,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        if reads.is_empty() {
            return Err(CalibrationFailure::InvalidTraversals);
        }
        let launch = probe(PhysicalService::Launch)
            .and_then(SampledRate::single)
            .and_then(LaunchRate::differential);
        self.calibrate_sampled(reads, launch, |key| SampledRate::single(probe(key)?))
    }

    /// Explicit test model with constant traversal speed and no dispatch.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn calibrate_sampled_fixture(
        &self,
        mut probe: impl FnMut(PhysicalService) -> Result<SampledRate, String>,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        use PhysicalService::{DramRead, Launch};
        let dram =
            probe(DramRead).map_err(|e| CalibrationFailure::Measurements(vec![(DramRead, e)]))?;
        let rates = [
            dram.lo(),
            dram.nominal(),
            dram.nominal(),
            dram.nominal(),
            dram.hi(),
        ];
        let reads = [16u64, 32].map(|bytes| {
            if self.cpu_simd_lanes().is_some() {
                let workers = self.hierarchy().execution_domain_ids.len() as u32;
                ReadObservation::cpu(bytes * u64::from(workers), workers, rates)
            } else {
                let width = self.capabilities().subgroup.fixed_width_or_scalar();
                ReadObservation::new(
                    PrimedGridRead {
                        bytes,
                        grid_ctas: 1,
                        block_threads: width,
                        subgroup_width: width,
                    },
                    rates,
                )
            }
            .expect("valid synthetic traversal")
        });
        let launch = probe(Launch).and_then(LaunchRate::differential);
        let include_l2 = self.reported_l2_capacity_bytes().is_some();
        self.calibrate_with_launch(true, include_l2, reads.into(), launch, |key| {
            if key == DramRead {
                Ok(dram)
            } else {
                probe(key)
            }
        })
    }

    /// Calibrate operational memory reads with an explicit [`LaunchRate`]
    /// (zero silent [`DispatchEstimatorOrigin`] defaulting).
    pub fn calibrate_sampled(
        &self,
        reads: Vec<ReadObservation>,
        launch: Result<LaunchRate, String>,
        probe: impl FnMut(PhysicalService) -> Result<SampledRate, String>,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        self.calibrate_reads(false, false, launch, reads, probe)
    }

    /// Calibrate attributed (DRAM + L2) memory reads with an explicit [`LaunchRate`]
    /// (zero silent [`DispatchEstimatorOrigin`] defaulting).
    pub fn calibrate_attributed(
        &self,
        reads: Vec<ReadObservation>,
        launch: Result<LaunchRate, String>,
        probe: impl FnMut(PhysicalService) -> Result<SampledRate, String>,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        self.calibrate_reads(true, true, launch, reads, probe)
    }

    /// Calibrate with an explicit [`LaunchRate`] (distinguishing
    /// [`DispatchEstimatorOrigin::DifferentialSlope`] vs
    /// [`DispatchEstimatorOrigin::AmortizedBatch`]) and optional per-tier
    /// diagnostic memory evidence (`include_dram`, `include_l2`).
    ///
    /// Combined [`MemoryPhysics::Attributed`] pricing is entered only when BOTH
    /// `include_dram` and `include_l2` are true; supplying only one preserves
    /// that observation in [`MemoryPhysics::Operational`] for diagnostics.
    pub fn calibrate_with_launch(
        &self,
        include_dram: bool,
        include_l2: bool,
        reads: Vec<ReadObservation>,
        launch: Result<LaunchRate, String>,
        probe: impl FnMut(PhysicalService) -> Result<SampledRate, String>,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        self.calibrate_reads(include_dram, include_l2, launch, reads, probe)
    }

    fn calibrate_reads(
        &self,
        include_dram: bool,
        include_l2: bool,
        launch: Result<LaunchRate, String>,
        mut reads: Vec<ReadObservation>,
        mut probe: impl FnMut(PhysicalService) -> Result<SampledRate, String>,
    ) -> Result<DevicePhysics, CalibrationFailure> {
        reads.sort_by_key(|r| std::cmp::Reverse(r.key.bytes()));
        if !OperationalReads::valid(self, &reads) {
            return Err(CalibrationFailure::InvalidTraversals);
        }
        let mut values = Vec::new();
        let mut gaps = Vec::new();
        let mut launch_origin = None;
        let mut explicit_launch = Some(launch);
        for service in self.service_keys(include_dram, include_l2) {
            if service == PhysicalService::Launch {
                let provided = explicit_launch
                    .take()
                    .expect("Launch appears once in service_keys");
                match provided {
                    Ok(lr) => {
                        launch_origin = Some(lr.origin());
                        values.push((service, lr.rate()));
                    }
                    Err(reason) => gaps.push((service, reason)),
                }
                continue;
            }
            match probe(service) {
                Ok(value) if service.admits(value) => values.push((service, value)),
                Ok(_) => gaps.push((
                    service,
                    "serial service cannot include a second dispatch".into(),
                )),
                Err(reason) => gaps.push((service, reason)),
            }
        }
        if !gaps.is_empty() {
            return Err(CalibrationFailure::Measurements(gaps));
        }
        let launch_origin = launch_origin.expect("Launch always calibrated");
        let matrix_identities = self
            .legal_matrix_atoms()
            .into_iter()
            .map(|a| a.identity())
            .collect();
        self.restore_calibration(CalibrationRecord {
            physical: self.device_id().clone(),
            context: self.legality_digest_bytes().into_boxed_slice(),
            launch_origin,
            matrix_identities,
            values,
            reads,
            ceilings: FloorCeilings::default(),
        })
    }
}

/// One primed, contiguous grid-stride read, one aligned 16-byte vector
/// per active lane per iteration and one checksum word per thread.
/// Width 1 denotes no requested subgroup size.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrimedGridRead {
    pub bytes: u64,
    pub grid_ctas: u64,
    pub block_threads: u32,
    pub subgroup_width: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReadTraversal {
    Grid(PrimedGridRead),
    WorkerPool { bytes: u64, workers: u32 },
}

impl From<PrimedGridRead> for ReadTraversal {
    fn from(key: PrimedGridRead) -> Self {
        Self::Grid(key)
    }
}

impl ReadTraversal {
    pub fn bytes(self) -> u64 {
        match self {
            Self::Grid(grid) => grid.bytes,
            Self::WorkerPool { bytes, .. } => bytes,
        }
    }

    pub fn with_bytes(self, bytes: u64) -> Self {
        match self {
            Self::Grid(grid) => Self::Grid(PrimedGridRead { bytes, ..grid }),
            Self::WorkerPool { workers, .. } => Self::WorkerPool { bytes, workers },
        }
    }
}

/// Repeat-pass marginal service cost in ns/byte (`[fast, nominal, slow]`),
/// or [`Self::Unresolved`] when any paired contrast is non-positive (`<= 0.0`).
///
/// Never clamps non-positive contrasts to `0.0` (free traffic) and never
/// substitutes inclusive first-pass achieved rate as repeat marginal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RepeatMarginal {
    Resolved([f64; 3]),
    Unresolved,
}

/// Result of pricing a memory traversal against [`OperationalReads`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ReadCost {
    /// All requested traffic (first-pass and any repeat passes) was priced.
    Resolved(SampledRate),
    /// First-pass traffic was priced, but repeat passes hit a knot with
    /// non-positive paired contrasts (`RepeatMarginal::Unresolved`).
    UnresolvedRepeat {
        first_pass_ns: SampledRate,
        repeat_bytes: u64,
    },
}

impl ReadCost {
    pub const fn is_resolved(self) -> bool {
        matches!(self, Self::Resolved(_))
    }

    pub const fn resolved(self) -> Option<SampledRate> {
        match self {
            Self::Resolved(rate) => Some(rate),
            Self::UnresolvedRepeat { .. } => None,
        }
    }

    pub const fn first_pass_ns(self) -> SampledRate {
        match self {
            Self::Resolved(rate) => rate,
            Self::UnresolvedRepeat { first_pass_ns, .. } => first_pass_ns,
        }
    }

    pub const fn unresolved_repeat_bytes(self) -> u64 {
        match self {
            Self::Resolved(_) => 0,
            Self::UnresolvedRepeat { repeat_bytes, .. } => repeat_bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReadObservation {
    timing: ReadTiming,
    key: ReadTraversal,
    samples: [f64; 5],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
enum ReadTiming {
    Body,
    Paired {
        passes: u64,
        contrasts_seconds: [f64; 3],
    },
}

impl ReadObservation {
    /// The single-pass samples include a dispatch. Each balanced contrast
    /// excludes it by comparing one and many passes in the same kernel.
    pub fn paired_grid(
        key: PrimedGridRead,
        samples: [f64; 5],
        passes: u64,
        contrasts_seconds: [f64; 3],
    ) -> Result<Self, String> {
        let mut observation = Self::new(key, samples)?;
        if passes <= 1 || contrasts_seconds.iter().any(|n| !n.is_finite()) {
            return Err("invalid traversal contrast".into());
        }
        observation.timing = ReadTiming::Paired {
            passes,
            contrasts_seconds,
        };
        Ok(observation)
    }

    pub fn valid(&self) -> bool {
        let rebuilt = match (self.key, self.timing) {
            (key, ReadTiming::Body) => Self::new(key, self.samples),
            (
                ReadTraversal::Grid(grid),
                ReadTiming::Paired {
                    passes,
                    contrasts_seconds,
                },
            ) => Self::paired_grid(grid, self.samples, passes, contrasts_seconds),
            _ => return false,
        };
        rebuilt.as_ref() == Ok(self)
    }

    pub fn includes_dispatch(&self) -> bool {
        matches!(self.timing, ReadTiming::Paired { .. })
    }

    /// Raw signed paired contrasts in seconds, if this is a paired grid observation.
    pub fn paired_contrasts_seconds(&self) -> Option<(u64, [f64; 3])> {
        match self.timing {
            ReadTiming::Body => None,
            ReadTiming::Paired {
                passes,
                contrasts_seconds,
            } => Some((passes, contrasts_seconds)),
        }
    }

    /// Repeat-pass marginal service cost in ns/byte (`[fast, nominal, slow]`),
    /// returning [`RepeatMarginal::Unresolved`] whenever any paired contrast is `<= 0.0`.
    pub fn repeat_marginal(&self) -> RepeatMarginal {
        match self.timing {
            ReadTiming::Body => RepeatMarginal::Resolved([
                1. / self.samples[4],
                1. / self.samples[2],
                1. / self.samples[0],
            ]),
            ReadTiming::Paired {
                passes,
                mut contrasts_seconds,
            } => {
                contrasts_seconds.sort_by(f64::total_cmp);
                if contrasts_seconds[0] <= 0. {
                    return RepeatMarginal::Unresolved;
                }
                RepeatMarginal::Resolved(
                    contrasts_seconds
                        .map(|v| v * 1e9 / (passes - 1) as f64 / self.key.bytes() as f64),
                )
            }
        }
    }

    pub fn cpu(bytes: u64, workers: u32, samples: [f64; 5]) -> Result<Self, String> {
        Self::new(ReadTraversal::WorkerPool { bytes, workers }, samples)
    }

    pub fn new(key: impl Into<ReadTraversal>, mut samples: [f64; 5]) -> Result<Self, String> {
        let key = key.into();
        samples.sort_by(f64::total_cmp);
        let valid = match key {
            ReadTraversal::Grid(grid) => {
                grid.bytes <= (1u64 << 32)
                    && grid.grid_ctas > 0
                    && grid.block_threads > 0
                    && grid.subgroup_width > 0
                    && grid
                        .grid_ctas
                        .checked_mul(u64::from(grid.block_threads))
                        .is_some_and(|lanes| lanes <= (1u64 << 30))
            }
            ReadTraversal::WorkerPool { bytes, workers } => {
                workers > 0 && bytes.is_multiple_of(16 * u64::from(workers))
            }
        };
        if !valid
            || key.bytes() == 0
            || !key.bytes().is_multiple_of(16)
            || !samples.iter().all(|v| v.is_finite() && *v > 0.)
        {
            return Err("invalid primed read".into());
        }
        Ok(Self {
            key,
            samples,
            timing: ReadTiming::Body,
        })
    }

    pub fn key(&self) -> ReadTraversal {
        self.key
    }

    pub fn samples_bytes_per_ns(&self) -> [f64; 5] {
        self.samples
    }
}

/// Memory pricing model: attributed (DRAM + L2 rates paired with a guaranteed
/// non-zero hardware-reported L2 capacity) vs operational working-set curve
/// (which never pretends an unattributed cache cliff is a physical capacity).
#[derive(Clone, Debug, PartialEq)]
pub enum MemoryPhysics {
    Attributed {
        dram_read: SampledRate,
        l2_read: SampledRate,
        l2_capacity_bytes: NonZeroU64,
        curve: OperationalReads,
    },
    Operational {
        dram_read: Option<SampledRate>,
        l2_read: Option<SampledRate>,
        curve: OperationalReads,
    },
}

impl MemoryPhysics {
    pub fn curve(&self) -> &OperationalReads {
        match self {
            Self::Attributed { curve, .. } | Self::Operational { curve, .. } => curve,
        }
    }

    pub fn dram_read(&self) -> Option<SampledRate> {
        match self {
            Self::Attributed { dram_read, .. } => Some(*dram_read),
            Self::Operational { dram_read, .. } => *dram_read,
        }
    }

    pub fn l2_read(&self) -> Option<SampledRate> {
        match self {
            Self::Attributed { l2_read, .. } => Some(*l2_read),
            Self::Operational { l2_read, .. } => *l2_read,
        }
    }

    /// Attributed non-zero hardware-reported L2 capacity in bytes, or `None`
    /// when operating on an unattributed operational working-set curve.
    pub fn l2_capacity_bytes(&self) -> Option<NonZeroU64> {
        match self {
            Self::Attributed {
                l2_capacity_bytes, ..
            } => Some(*l2_capacity_bytes),
            Self::Operational { .. } => None,
        }
    }

    /// Returns `Some((dram_read, l2_read))` only when both tiers are attributed
    /// alongside a guaranteed non-zero L2 capacity.
    pub fn attributed(&self) -> Option<(SampledRate, SampledRate)> {
        match self {
            Self::Attributed {
                dram_read, l2_read, ..
            } => Some((*dram_read, *l2_read)),
            Self::Operational { .. } => None,
        }
    }

    pub fn is_attributed(&self) -> bool {
        matches!(self, Self::Attributed { .. })
    }
}

/// Descending distinct working sets at the same measured execution geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct OperationalReads(Box<[ReadObservation]>);

impl OperationalReads {
    fn valid(device: &DeviceSpec, reads: &[ReadObservation]) -> bool {
        if reads.len() < 2 {
            return false;
        }
        let first = reads[0].key;
        let compatible = match first {
            ReadTraversal::Grid(key) => {
                device.cpu_simd_lanes().is_none()
                    && key.grid_ctas <= u64::from(device.limits().max_grid_dim[0])
                    && key.block_threads <= device.limits().max_threads_per_cta
                    && key.subgroup_width == device.capabilities().subgroup.fixed_width_or_scalar()
            }
            ReadTraversal::WorkerPool { workers, .. } => {
                device.cpu_simd_lanes().is_some()
                    && workers as usize == device.hierarchy().execution_domain_ids.len()
            }
        };
        compatible
            && reads
                .windows(2)
                .all(|p| p[0].key.bytes() > p[1].key.bytes())
            && reads.iter().all(|r| {
                first.with_bytes(r.key.bytes()) == r.key
                    && r.includes_dispatch() == reads[0].includes_dispatch()
                    && r.valid()
            })
    }

    fn checked(device: &DeviceSpec, reads: Vec<ReadObservation>) -> Option<Self> {
        Self::valid(device, &reads).then(|| Self(reads.into_boxed_slice()))
    }

    pub fn observations(&self) -> &[ReadObservation] {
        &self.0
    }

    /// Exact evidence. A model prediction is never returned by this accessor.
    pub fn at(&self, key: impl Into<ReadTraversal>) -> Result<&ReadObservation, String> {
        let key = key.into();
        self.0
            .iter()
            .find(|v| v.key == key)
            .ok_or_else(|| format!("unmeasured primed traversal {key:?}"))
    }

    /// Empirical bytes/ns for a distinct live footprint. Charge actual
    /// requested traffic separately. Interpolate traversal time between
    /// adjacent sample sizes. Outside the measured domain reuse the nearest
    /// measured per-byte cost, i.e. repeated windows or a fraction of one.
    /// The support count describes the samples used, never a hardware bound.
    pub fn interpolated_samples(&self, bytes: u64) -> SampledRate {
        self.interpolate_at(bytes, self.0.partition_point(|r| r.key.bytes() > bytes))
    }

    fn interpolate_at(&self, bytes: u64, i: usize) -> SampledRate {
        let small = &self.0[i.min(self.0.len() - 1)];
        let estimate = if i == 0 || i == self.0.len() || bytes == small.key.bytes() {
            small.samples
        } else {
            let large = &self.0[i - 1];
            let lo = small.key.bytes();
            let hi = large.key.bytes();
            let weight = ((bytes - lo) as f64 / (hi - lo) as f64) * (hi as f64 / bytes as f64);
            std::array::from_fn(|j| {
                let a = small.samples[j];
                let b = large.samples[j];
                let scale = a.min(b);
                scale / ((1. - weight) * (scale / a) + weight * (scale / b))
            })
        };
        let support = if i == 0 || i == self.0.len() || bytes == small.key.bytes() {
            5
        } else {
            10
        };
        let rate = SampledRate::new(estimate[0], estimate[2], estimate[4], support)
            .expect("positive traversal times yield positive rate estimates");
        if small.includes_dispatch() {
            rate.inclusive()
        } else {
            rate
        }
    }

    /// Requests outside the observed domain reuse the endpoint response.
    /// No additional observation supports that extrapolation.
    pub fn extrapolates(&self, bytes: u64) -> bool {
        bytes > self.0[0].key.bytes() || bytes < self.0[self.0.len() - 1].key.bytes()
    }

    /// Empirical sensitivity for an unmeasured size. Keep the interpolated
    /// nominal, allow either endpoint's per-byte service, and when the two
    /// observed ranges are disjoint also allow either whole traversal time.
    /// This models uncertainty about where a transition occurs. It is not
    /// a statistical interval or a guarantee of monotonic response.
    pub fn rate(&self, bytes: u64) -> SampledRate {
        let i = self.0.partition_point(|r| r.key.bytes() > bytes);
        let central = self.interpolate_at(bytes, i);
        if i == 0 || i == self.0.len() || self.0[i].key.bytes() == bytes {
            return central;
        }
        let small = &self.0[i];
        let large = &self.0[i - 1];
        let a = small.samples;
        let b = large.samples;
        let mut lo = central.lo().min(a[0]).min(b[0]);
        let mut hi = central.hi().max(a[4]).max(b[4]);
        if a[4] < b[0] || b[4] < a[0] {
            lo = lo.min(b[0] * (bytes as f64 / large.key.bytes() as f64));
            hi = hi.max(a[4] * (bytes as f64 / small.key.bytes() as f64));
        }
        let model = SampledRate::new(lo, central.nominal(), hi, central.sample_count())
            .expect("positive observed responses");
        if central.includes_dispatch() {
            model.inclusive()
        } else {
            model
        }
    }

    /// Interpolated repeat-pass marginal ns/byte at `bytes`, or
    /// [`RepeatMarginal::Unresolved`] if any contributing knot has a non-positive contrast.
    pub fn marginal(&self, bytes: u64) -> RepeatMarginal {
        let i = self.0.partition_point(|r| r.key.bytes() > bytes);
        let small = &self.0[i.min(self.0.len() - 1)];
        let RepeatMarginal::Resolved(a) = small.repeat_marginal() else {
            return RepeatMarginal::Unresolved;
        };
        if i == 0 || i == self.0.len() || bytes == small.key.bytes() {
            return RepeatMarginal::Resolved(a);
        }
        let large = &self.0[i - 1];
        let RepeatMarginal::Resolved(b) = large.repeat_marginal() else {
            return RepeatMarginal::Unresolved;
        };
        let lo = small.key.bytes();
        let hi = large.key.bytes();
        let w = ((bytes - lo) as f64 / (hi - lo) as f64) * (hi as f64 / bytes as f64);
        let nominal = a[1] * (1. - w) + b[1] * w;
        let mut fast = a[0].min(b[0]).min(nominal);
        let mut slow = a[2].max(b[2]).max(nominal);
        if a[2] < b[0] || b[2] < a[0] {
            fast = fast.min(a[0] * (lo as f64 / bytes as f64));
            slow = slow.max(b[2] * (hi as f64 / bytes as f64));
        }
        RepeatMarginal::Resolved([fast, nominal, slow])
    }

    /// Empirical response when histories may share addresses. Nominally
    /// assume only proven reuse. The sensitivity cases allow every distinct
    /// window in `[minimum, maximum]` at the same issued volume.
    ///
    /// If any footprint in `[minimum, maximum]` with repeat traffic hits an
    /// unresolved repeat marginal, returns [`ReadCost::UnresolvedRepeat`]
    /// preserving the first-pass envelope and unresolved repeat byte demand.
    pub fn cost_over_footprints(&self, minimum: u64, maximum: u64, traffic: u64) -> ReadCost {
        assert!(0 < minimum && minimum <= maximum && maximum <= traffic);
        let nominal_cost = self.cost(maximum, traffic);
        let cap = self.0[0].key.bytes();
        let mut right = maximum.min(cap);
        if minimum >= right {
            return nominal_cost;
        }
        let nominal_rate = nominal_cost.first_pass_ns();
        let mut low = nominal_rate.lo();
        let mut high = nominal_rate.hi();
        let mut max_unresolved = nominal_cost.unresolved_repeat_bytes();
        for left in self
            .0
            .iter()
            .map(|r| r.key.bytes())
            .filter(|&n| n > minimum && n < maximum.min(cap))
            .chain(std::iter::once(minimum))
        {
            let endpoint = self.cost(left, traffic);
            let ep_rate = endpoint.first_pass_ns();
            low = low.min(ep_rate.lo());
            high = high.max(ep_rate.hi());
            max_unresolved = max_unresolved.max(endpoint.unresolved_repeat_bytes());
            if right - left > 1 {
                let (x, y) = (left + 1, right - 1);
                if nominal_rate.includes_dispatch() {
                    let a = self.rate(x);
                    let b = self.rate(y);
                    let first_low = x as f64 / a.hi();
                    let first_high = y as f64 / b.lo();
                    let extra_y = traffic - y;
                    let extra_x = traffic - x;
                    if extra_y > 0 {
                        match self.marginal(y) {
                            RepeatMarginal::Resolved(m) => {
                                low = low.min(first_low + extra_y as f64 * m[0]);
                            }
                            RepeatMarginal::Unresolved => {
                                low = low.min(first_low);
                                max_unresolved = max_unresolved.max(extra_y);
                            }
                        }
                    } else {
                        low = low.min(first_low);
                    }
                    if extra_x > 0 {
                        match self.marginal(x) {
                            RepeatMarginal::Resolved(m) => {
                                high = high.max(first_high + extra_x as f64 * m[2]);
                            }
                            RepeatMarginal::Unresolved => {
                                high = high.max(first_high);
                                max_unresolved = max_unresolved.max(extra_x);
                            }
                        }
                    } else {
                        high = high.max(first_high);
                    }
                } else {
                    for probe in [x, y] {
                        let at = self.cost(probe, traffic);
                        let at_rate = at.first_pass_ns();
                        low = low.min(at_rate.lo());
                        high = high.max(at_rate.hi());
                        max_unresolved = max_unresolved.max(at.unresolved_repeat_bytes());
                    }
                }
            }
            right = left;
        }
        let first = self
            .0
            .partition_point(|r| r.key.bytes() >= maximum.min(cap))
            .saturating_sub(1);
        let last = self
            .0
            .partition_point(|r| r.key.bytes() > minimum)
            .min(self.0.len() - 1);
        let points = u32::try_from(last - first + 1).expect("distinct measured windows");
        let support = if nominal_rate.includes_dispatch() { 8 } else { 5 };
        let result = SampledRate::new(low, nominal_rate.nominal(), high, points * support)
            .expect("positive traversal envelope");
        let result = if nominal_rate.includes_dispatch() {
            result.inclusive()
        } else {
            result
        };
        if max_unresolved > 0 {
            ReadCost::UnresolvedRepeat {
                first_pass_ns: result,
                repeat_bytes: max_unresolved,
            }
        } else {
            ReadCost::Resolved(result)
        }
    }

    /// Elapsed nanoseconds for positive traffic. Bill a primed first pass
    /// once, then only the measured same-dispatch marginal service. An
    /// above-range request continues the largest window without restarting
    /// the dispatch. CPU worker-body measurements exclude dispatch throughout.
    ///
    /// When `traffic > footprint` and repeat marginal is [`RepeatMarginal::Unresolved`],
    /// returns [`ReadCost::UnresolvedRepeat`] instead of silently clamping to `0.0`
    /// or overcharging with inclusive first-pass latency.
    pub fn cost(&self, footprint: u64, traffic: u64) -> ReadCost {
        assert!(
            traffic > 0 && footprint > 0,
            "empty transfers have no service demand"
        );
        let bytes = footprint.min(self.0[0].key.bytes());
        let rate = self.rate(bytes);
        if !rate.includes_dispatch() {
            let volume = traffic as f64;
            return ReadCost::Resolved(
                SampledRate::new(
                    volume / rate.hi(),
                    volume / rate.nominal(),
                    volume / rate.lo(),
                    rate.sample_count(),
                )
                .expect("positive worker traversal timing"),
            );
        }
        let first_bytes = traffic.min(bytes);
        let extra_bytes = traffic - first_bytes;
        let first = first_bytes as f64;
        let mut times = [first / rate.hi(), first / rate.nominal(), first / rate.lo()];
        if extra_bytes > 0 {
            match self.marginal(bytes) {
                RepeatMarginal::Resolved(marginal) => {
                    let extra = extra_bytes as f64;
                    for (time, slope) in times.iter_mut().zip(marginal) {
                        *time += extra * slope;
                    }
                    let count = rate.sample_count() / 5 * 8;
                    ReadCost::Resolved(
                        SampledRate::new(times[0], times[1], times[2], count)
                            .expect("positive traversal timing")
                            .inclusive(),
                    )
                }
                RepeatMarginal::Unresolved => {
                    let first_pass_ns =
                        SampledRate::new(times[0], times[1], times[2], rate.sample_count())
                            .expect("positive first-pass timing")
                            .inclusive();
                    ReadCost::UnresolvedRepeat {
                        first_pass_ns,
                        repeat_bytes: extra_bytes,
                    }
                }
            }
        } else {
            ReadCost::Resolved(
                SampledRate::new(times[0], times[1], times[2], rate.sample_count())
                    .expect("positive traversal timing")
                    .inclusive(),
            )
        }
    }
}

/// One measured timing knot `(bytes, [time_lo_ns, time_hi_ns])` for small-size
/// conditional concave bounds (M1b). Exact knots have `time_lo_ns == time_hi_ns`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConcaveKnot {
    pub bytes: u64,
    pub time_lo_ns: f64,
    pub time_hi_ns: f64,
}

impl ConcaveKnot {
    pub const fn exact(bytes: u64, time_ns: f64) -> Self {
        Self {
            bytes,
            time_lo_ns: time_ns,
            time_hi_ns: time_ns,
        }
    }

    pub const fn interval(bytes: u64, time_lo_ns: f64, time_hi_ns: f64) -> Self {
        Self {
            bytes,
            time_lo_ns,
            time_hi_ns,
        }
    }
}

/// Errors returned when evaluating conditional small-size concave bounds (M1b).
#[derive(Clone, Debug, PartialEq)]
pub enum ConcaveBoundError {
    /// Query size must satisfy `0 < query_bytes < knot0.bytes`.
    InvalidQuery { query_bytes: u64, min_knot_bytes: u64 },
    /// Knots or intercept bounds are malformed (non-positive sizes, non-finite/negative times, `B_0 >= B_1`).
    InvalidKnots(&'static str),
    /// No curve `T(B) = a + d(B)` with `a >= 0`, nondecreasing concave `d` (`d(0) = 0`),
    /// sharing one intercept `a` exists inside the knot/intercept boxes (rejects empty curve family).
    EmptyCurveFamily,
}

impl fmt::Display for ConcaveBoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidQuery {
                query_bytes,
                min_knot_bytes,
            } => write!(
                f,
                "small-size concave query requires 0 < {query_bytes} < {min_knot_bytes}"
            ),
            Self::InvalidKnots(msg) => write!(f, "invalid concave knots: {msg}"),
            Self::EmptyCurveFamily => write!(
                f,
                "empty concave curve family: no nondecreasing concave T(B) = a + d(B) with a >= 0 fits the knots"
            ),
        }
    }
}

impl std::error::Error for ConcaveBoundError {}

/// Conditional small-size concave timing bounds for `0 < b < B_0 < B_1` (M1b).
///
/// Valid ONLY under the explicit conditional premise `T(B) = a + d(B)` with
/// constant `a >= 0` and nondecreasing concave `d` (`d(0) = 0`):
/// - `0 <= a <= T_0 - B_0 * m` where `m = (T_1 - T_0) / (B_1 - B_0)`
/// - `a + (b / B_0) * (T_0 - a) <= T(b) <= T_0 - (B_0 - b) * m`
/// - With unknown intercept `a`, the lower side is `(b / B_0) * T_0` and `d(b) >= b * m`.
/// - Under uncertain knots, extrema are taken over jointly feasible curves sharing
///   ONE intercept `a`, rejecting an empty curve family with [`ConcaveBoundError::EmptyCurveFamily`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SmallSizeConcaveBound {
    pub query_bytes: u64,
    pub time_lo_ns: f64,
    pub time_hi_ns: f64,
    pub intercept_lo_ns: f64,
    pub intercept_hi_ns: f64,
    pub dynamic_lo_ns: f64,
    pub slope_min_ns_per_byte: f64,
}

impl SmallSizeConcaveBound {
    /// Compute exact extrema over all jointly feasible curves `T(B) = a + d(B)`
    /// (`a >= 0`, nondecreasing concave `d` with `d(0) = 0`) passing through
    /// `knot0` (`B_0`) and `knot1` (`B_1 > B_0`), optionally intersected with
    /// intercept bounds `a in [a_lo, a_hi]`.
    pub fn from_knots(
        knot0: ConcaveKnot,
        knot1: ConcaveKnot,
        query_bytes: u64,
        intercept_bounds_ns: Option<(f64, f64)>,
    ) -> Result<Self, ConcaveBoundError> {
        if knot0.bytes == 0 || knot1.bytes <= knot0.bytes {
            return Err(ConcaveBoundError::InvalidKnots(
                "require 0 < knot0.bytes < knot1.bytes",
            ));
        }
        if query_bytes == 0 || query_bytes >= knot0.bytes {
            return Err(ConcaveBoundError::InvalidQuery {
                query_bytes,
                min_knot_bytes: knot0.bytes,
            });
        }
        for (lo, hi) in [
            (knot0.time_lo_ns, knot0.time_hi_ns),
            (knot1.time_lo_ns, knot1.time_hi_ns),
        ] {
            if !lo.is_finite() || !hi.is_finite() || lo < 0.0 || lo > hi {
                return Err(ConcaveBoundError::InvalidKnots(
                    "knot time bounds must be finite, non-negative, and ordered",
                ));
            }
        }
        let (a_min, a_max) = match intercept_bounds_ns {
            Some((lo, hi)) => {
                if !lo.is_finite() || lo < 0.0 || hi.is_nan() || lo > hi {
                    return Err(ConcaveBoundError::InvalidKnots(
                        "intercept bounds must satisfy 0 <= a_lo <= a_hi",
                    ));
                }
                (lo, hi)
            }
            None => (0.0, f64::INFINITY),
        };

        let b = query_bytes as f64;
        let b0 = knot0.bytes as f64;
        let b1 = knot1.bytes as f64;
        let db = b1 - b0;

        // Joint feasibility of `(a, T_0, T_1)` requires:
        //   T_0 in [t0_lo, t0_hi], T_1 in [t1_lo, t1_hi],
        //   T_1 >= T_0, a in [a_min, a_max], a >= 0,
        //   B_1 * T_0 - B_0 * T_1 >= (B_1 - B_0) * a.
        // Eliminating `T_1` and `a` gives exact feasible `T_0` interval:
        //   T_0 >= max(t0_lo, a_min, (B_0 * t1_lo + (B_1 - B_0) * a_min) / B_1)
        //   T_0 <= min(t0_hi, t1_hi).
        let t0_feas_lo = knot0
            .time_lo_ns
            .max(a_min)
            .max((b0 * knot1.time_lo_ns + db * a_min) / b1);
        let t0_feas_hi = knot0.time_hi_ns.min(knot1.time_hi_ns);
        if !(t0_feas_lo <= t0_feas_hi) {
            return Err(ConcaveBoundError::EmptyCurveFamily);
        }

        // Exact feasible intercept upper bound occurs at `(T_0*, T_1*) = (t0_feas_hi, max(t1_lo, t0_feas_hi))`.
        let t0_star = t0_feas_hi;
        let t1_star = knot1.time_lo_ns.max(t0_star);
        let slope_min = (t1_star - t0_star) / db;
        let max_implied_a = (b1 * t0_star - b0 * t1_star) / db;
        let intercept_lo_ns = a_min;
        let intercept_hi_ns = a_max.min(max_implied_a);
        if !(intercept_lo_ns <= intercept_hi_ns) {
            return Err(ConcaveBoundError::EmptyCurveFamily);
        }

        // Lower bound on T(b): `min ( (1 - b/B_0)*a + (b/B_0)*T_0 )` achieved at `(a_min, t0_feas_lo)`.
        let time_lo_ns = intercept_lo_ns + (b / b0) * (t0_feas_lo - intercept_lo_ns);
        // Upper bound on T(b): `max ( T_0 - (B_0 - b)*m )` achieved at `(t0_star, t1_star)`.
        let time_hi_ns = t0_star - (b0 - b) * slope_min;
        let dynamic_lo_ns = b * slope_min;

        if !(time_lo_ns.is_finite()
            && time_hi_ns.is_finite()
            && time_lo_ns >= 0.0
            && time_lo_ns <= time_hi_ns + 1e-12 * time_hi_ns.max(1.0))
        {
            return Err(ConcaveBoundError::EmptyCurveFamily);
        }
        Ok(Self {
            query_bytes,
            time_lo_ns,
            time_hi_ns: time_hi_ns.max(time_lo_ns),
            intercept_lo_ns,
            intercept_hi_ns,
            dynamic_lo_ns,
            slope_min_ns_per_byte: slope_min,
        })
    }
}

impl OperationalReads {
    /// Evaluate conditional small-size concave bounds for `0 < query_bytes < B_0`
    /// using the two smallest observed knots `(B_0 < B_1)` in this curve (M1b).
    ///
    /// Strictly opt-in under an explicit concavity premise — never inferred by
    /// fiat during default [`Self::rate`] / [`Self::cost`] queries. Rejects
    /// non-concave or mutually inconsistent knot boxes with
    /// [`ConcaveBoundError::EmptyCurveFamily`].
    pub fn small_size_concave_bound(
        &self,
        query_bytes: u64,
        intercept_bounds_ns: Option<(f64, f64)>,
    ) -> Result<SmallSizeConcaveBound, ConcaveBoundError> {
        let len = self.0.len();
        if len < 2 {
            return Err(ConcaveBoundError::InvalidKnots(
                "need at least two operational knots",
            ));
        }
        // `self.0` is sorted descending by working-set bytes.
        let small = &self.0[len - 1];
        let next = &self.0[len - 2];
        let knot0 = ConcaveKnot::interval(
            small.key.bytes(),
            small.key.bytes() as f64 / small.samples[4],
            small.key.bytes() as f64 / small.samples[0],
        );
        let knot1 = ConcaveKnot::interval(
            next.key.bytes(),
            next.key.bytes() as f64 / next.samples[4],
            next.key.bytes() as f64 / next.samples[0],
        );
        SmallSizeConcaveBound::from_knots(knot0, knot1, query_bytes, intercept_bounds_ns)
    }
}

#[cfg(test)]
mod footprint_tests {
    use super::*;

    #[test]
    fn interpolation_distinguishes_transfer_sensitivity_from_sample_spread() {
        let reads = [(192, 380.), (48, 1332.)]
            .map(|(bytes, rate)| ReadObservation::cpu(bytes, 1, [rate; 5]).unwrap());
        let curve = OperationalReads(Box::new(reads));
        let sample = curve.interpolated_samples(96);
        let response = curve.rate(96);
        assert_eq!(response.nominal(), sample.nominal());
        assert_eq!(sample.lo(), sample.hi());
        assert_eq!((response.lo(), response.hi()), (190., 2664.));
        assert_eq!(curve.rate(48), curve.interpolated_samples(48));
        assert!(curve.extrapolates(32) && curve.extrapolates(256));
        assert!(!curve.extrapolates(96));
        let range = curve.cost_over_footprints(48, 192, 384).resolved().unwrap();
        for bytes in 48..=192 {
            let at = curve.cost(bytes, 384).resolved().unwrap();
            assert!(range.lo() <= at.lo() && range.hi() >= at.hi());
        }
    }

    #[test]
    fn history_envelope_contains_interior_marginal_peak() {
        let grid = |bytes| PrimedGridRead {
            bytes,
            grid_ctas: 1,
            block_threads: 32,
            subgroup_width: 32,
        };
        let reads = [(64, 8., 1e-9), (32, 4., 160e-9), (16, 1., 1e-9)].map(
            |(bytes, rate, slope)| {
                ReadObservation::paired_grid(grid(bytes), [rate; 5], 2, [slope; 3]).unwrap()
            },
        );
        let curve = OperationalReads(Box::new(reads));
        let range = curve.cost_over_footprints(16, 64, 80).resolved().unwrap();
        assert!(range.includes_dispatch());
        assert_eq!(range.nominal(), curve.cost(64, 80).resolved().unwrap().nominal());
        assert!(
            curve.cost(32, 80).resolved().unwrap().lo()
                > curve.cost(16, 80).resolved().unwrap().hi()
        );
        assert!(
            curve.cost(32, 80).resolved().unwrap().lo()
                > curve.cost(64, 80).resolved().unwrap().hi()
        );
        for bytes in 16..=64 {
            let observed = curve.cost(bytes, 80).resolved().unwrap();
            assert!(range.lo() <= observed.lo() && range.hi() >= observed.hi());
            assert_eq!(
                curve.cost_over_footprints(bytes, bytes, 80).resolved().unwrap(),
                observed
            );
        }
    }

    #[test]
    fn non_positive_paired_contrast_preserves_unresolved_repeat_demand() {
        let grid = |bytes| PrimedGridRead {
            bytes,
            grid_ctas: 1,
            block_threads: 32,
            subgroup_width: 32,
        };
        // First pass: 10ns (64 bytes at 6.4 B/ns). Zero and negative contrasts must NOT
        // silently yield 0.0 ns/byte free repeat traffic AND must NOT substitute 10ns/pass.
        for bad_contrast in [[0.0, 1e-9, 2e-9], [-5e-9, 1e-9, 2e-9], [0.0; 3]] {
            let obs_hi =
                ReadObservation::paired_grid(grid(64), [6.4; 5], 10, bad_contrast).unwrap();
            let obs_lo =
                ReadObservation::paired_grid(grid(32), [3.2; 5], 10, [10e-9; 3]).unwrap();
            assert_eq!(obs_hi.repeat_marginal(), RepeatMarginal::Unresolved);
            assert!(matches!(obs_lo.repeat_marginal(), RepeatMarginal::Resolved(_)));

            let curve = OperationalReads(Box::new([obs_hi, obs_lo]));
            // Single-pass (no repeat traffic) still resolves cleanly.
            let single = curve.cost(64, 64).resolved().expect("single pass resolves");
            assert!((single.nominal() - 10.0).abs() < 1e-9);

            // Repeat traffic (10 passes = 640 bytes) preserves UnresolvedRepeat.
            let repeat = curve.cost(64, 640);
            match repeat {
                ReadCost::UnresolvedRepeat {
                    first_pass_ns,
                    repeat_bytes,
                } => {
                    assert!((first_pass_ns.nominal() - 10.0).abs() < 1e-9);
                    assert_eq!(repeat_bytes, 576);
                }
                ReadCost::Resolved(r) => {
                    panic!("expected UnresolvedRepeat, got Resolved({r:?})");
                }
            }

            // Envelope over [32, 64] with repeat traffic also preserves UnresolvedRepeat.
            let env = curve.cost_over_footprints(32, 64, 640);
            assert!(!env.is_resolved());
            assert!(env.unresolved_repeat_bytes() >= 576);
        }
    }

    fn test_gpu_spec(device_id: crate::PhysicalIdentity) -> DeviceSpec {
        use crate::device_spec::{
            DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, HostNode,
            OnChipHierarchySpec, ReportedResidency, ResidencyLimits,
        };
        use crate::recipe::{
            FloatControlCapabilities, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport, StorageCapabilities, SubgroupContract,
            SubgroupOps,
        };
        DeviceSpec::try_new(
            device_id,
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: vec![MatrixAtomSpec {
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
                }],
                packed_dots: Vec::new(),
                storage: StorageCapabilities::default(),
                float_controls: FloatControlCapabilities::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: ResidencyLimits::Reported(ReportedResidency {
                    max_ctas_per_sm: 16,
                    max_warps_per_sm: 48,
                    max_regs_per_thread: 255,
                    max_regs_per_sm: 65_536,
                    reg_alloc_granularity: 256,
                }),
                max_smem_bytes_per_cta: 32 * 1024,
                max_static_smem_bytes_per_cta: 32 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65_535, 65_535, 65_535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 89,
                ptx_major: 8,
                ptx_minor: 4,
            },
            OnChipHierarchySpec {
                memory_levels: vec![crate::MemoryLevelSpec {
                    role: MemoryLevelRole::L2,
                    level_name: "l2".into(),
                    backing: crate::MemoryBackingKind::CacheBacked,
                    capacity_bytes: Some(16 << 20),
                    shared_pool_id: None,
                }],
                shared_pools: Vec::new(),
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: vec![0],
            },
        )
        .unwrap()
    }

    #[test]
    fn explicit_launch_origin_preserved_across_public_constructors_and_rejects_missing_launch() {
        let spec = test_gpu_spec(crate::PhysicalIdentity::Registry(1));
        let reads = || {
            [4096u64, 2048]
                .into_iter()
                .map(|bytes| {
                    ReadObservation::new(
                        PrimedGridRead {
                            bytes,
                            grid_ctas: 4,
                            block_threads: 128,
                            subgroup_width: 32,
                        },
                        [100.; 5],
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>()
        };

        let raw = SampledRate::single(250.0).unwrap();
        let amortized = LaunchRate::amortized_batch(raw).unwrap();
        let differential = LaunchRate::differential(raw).unwrap();

        let sampled = spec
            .calibrate_sampled(reads(), Ok(amortized), |_| SampledRate::single(2.0))
            .unwrap();
        assert_eq!(sampled.launch_origin(), DispatchEstimatorOrigin::AmortizedBatch);

        let attributed = spec
            .calibrate_attributed(reads(), Ok(differential), |_| SampledRate::single(2.0))
            .unwrap();
        assert_eq!(
            attributed.launch_origin(),
            DispatchEstimatorOrigin::DifferentialSlope
        );

        let failed = spec
            .calibrate_sampled(reads(), Err("no dispatch slope".into()), |_| {
                SampledRate::single(2.0)
            })
            .unwrap_err();
        assert_eq!(
            failed,
            CalibrationFailure::Measurements(vec![(
                PhysicalService::Launch,
                "no dispatch slope".into()
            )])
        );
    }

    #[test]
    fn forced_context_digest_collision_is_rejected_by_full_typed_context_equality() {
        let spec_a = test_gpu_spec(crate::PhysicalIdentity::Registry(1));
        let spec_b = test_gpu_spec(crate::PhysicalIdentity::Registry(2));
        let physics_b = spec_b.calibrate_fixture(|_| Ok(9.0)).unwrap();

        let mut collided_atom = spec_a.legal_matrix_atoms()[0];
        // Deliberately force a SHA-256 context_digest collision with `physics_b`!
        collided_atom.id.context_digest = physics_b.spec_context_digest;
        let collided_id = collided_atom.id();

        // Even with an identical SHA-256 context_digest, full typed context equality
        // (`device_id` + `legality_key()`) MUST reject cross-device demand binding!
        assert_eq!(
            physics_b.matrix(collided_atom),
            Err(UnsupportedService(PhysicalService::Matrix(collided_id)))
        );
        assert_eq!(physics_b.matrix_for_spec(&spec_a, collided_id), None);

        // Legitimate binding against `spec_b` succeeds.
        let legit = spec_b.legal_matrix_atoms()[0];
        assert_eq!(physics_b.matrix(legit).unwrap().ops_per_ns().nominal(), 9.0);
        assert_eq!(
            physics_b
                .matrix_for_spec(&spec_b, legit.id())
                .unwrap()
                .ops_per_ns()
                .nominal(),
            9.0
        );
    }

    #[test]
    fn missing_ceilings_on_calibration_record_deserialize_fails_closed() {
        let spec = test_gpu_spec(crate::PhysicalIdentity::Registry(7));
        let physics = spec.calibrate_fixture(|_| Ok(4.0)).unwrap();
        let mut wire = serde_json::to_value(physics.observations()).unwrap();
        wire.as_object_mut().unwrap().remove("ceilings");
        assert!(serde_json::from_value::<CalibrationRecord>(wire).is_err());
    }

    #[test]
    fn attributed_memory_physics_requires_nonzero_l2_capacity_and_preserves_unresolved_repeat() {
        let spec = test_gpu_spec(crate::PhysicalIdentity::Registry(11));
        let reads = || {
            [4096u64, 2048]
                .into_iter()
                .map(|bytes| {
                    ReadObservation::paired_grid(
                        PrimedGridRead {
                            bytes,
                            grid_ctas: 4,
                            block_threads: 128,
                            subgroup_width: 32,
                        },
                        [100.; 5],
                        4,
                        [-1e-9, 1e-6, 2e-6],
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>()
        };
        let launch = LaunchRate::differential(SampledRate::single(250.0).unwrap()).unwrap();

        // Attributed physics carries NonZeroU64 L2 capacity directly and preserves RepeatMarginal::Unresolved.
        let attributed = spec
            .calibrate_attributed(reads(), Ok(launch), |_| SampledRate::single(2.0))
            .unwrap();
        match attributed.memory() {
            MemoryPhysics::Attributed {
                l2_capacity_bytes,
                curve,
                ..
            } => {
                assert_eq!(l2_capacity_bytes.get(), 16 << 20);
                assert_eq!(curve.marginal(4096), RepeatMarginal::Unresolved);
                assert!(!curve.cost(4096, 8192).is_resolved());
            }
            MemoryPhysics::Operational { .. } => panic!("expected Attributed memory physics"),
        }
        assert_eq!(
            attributed.memory().l2_capacity_bytes().map(NonZeroU64::get),
            Some(16 << 20)
        );

        // Unreported or zero L2 capacity must fail closed on calibrate_attributed.
        for bad_cap in [None, Some(0)] {
            let mut h = spec.hierarchy().clone();
            h.memory_levels[0].capacity_bytes = bad_cap;
            let unattributed_spec = spec.clone().with_hierarchy(h).unwrap();
            assert_eq!(
                unattributed_spec.calibrate_attributed(reads(), Ok(launch), |_| {
                    SampledRate::single(2.0)
                }),
                Err(CalibrationFailure::InvalidCalibration)
            );
        }
    }

    #[test]
    fn small_size_concave_bounds_enforce_exact_extrema_and_reject_empty_family() {
        // 1. Exact knots: B_0 = 100, T_0 = 15; B_1 = 200, T_1 = 25 => m = 0.1, T_0 - B_0*m = 5.
        let k0 = ConcaveKnot::exact(100, 15.0);
        let k1 = ConcaveKnot::exact(200, 25.0);

        // Unknown intercept a: a in [0, 5], T(50) in [7.5, 10.0], d(50) >= 5.0.
        let unknown_a = SmallSizeConcaveBound::from_knots(k0, k1, 50, None).unwrap();
        assert!((unknown_a.intercept_lo_ns - 0.0).abs() < 1e-12);
        assert!((unknown_a.intercept_hi_ns - 5.0).abs() < 1e-12);
        assert!((unknown_a.time_lo_ns - 7.5).abs() < 1e-12);
        assert!((unknown_a.time_hi_ns - 10.0).abs() < 1e-12);
        assert!((unknown_a.dynamic_lo_ns - 5.0).abs() < 1e-12);

        // Known intercept a = 3: T(50) in [3 + 0.5*(15 - 3) = 9.0, 10.0].
        let known_a = SmallSizeConcaveBound::from_knots(k0, k1, 50, Some((3.0, 3.0))).unwrap();
        assert!((known_a.time_lo_ns - 9.0).abs() < 1e-12);
        assert!((known_a.time_hi_ns - 10.0).abs() < 1e-12);

        // Incompatible intercept a = 6 > T_0 - B_0*m = 5 => EmptyCurveFamily!
        assert_eq!(
            SmallSizeConcaveBound::from_knots(k0, k1, 50, Some((6.0, 6.0))),
            Err(ConcaveBoundError::EmptyCurveFamily)
        );

        // Non-concave (convex) exact knots: T_0/B_0 = 0.10 < T_1/B_1 = 0.125 => EmptyCurveFamily!
        assert_eq!(
            SmallSizeConcaveBound::from_knots(
                ConcaveKnot::exact(100, 10.0),
                ConcaveKnot::exact(200, 25.0),
                50,
                None,
            ),
            Err(ConcaveBoundError::EmptyCurveFamily)
        );

        // 2. Uncertain knots with joint feasibility:
        //    B_0 = 100, T_0 in [10, 13]; B_1 = 200, T_1 in [24, 26].
        //    No concave curve with a >= 0 can have T_0 < (100/200)*24 = 12,
        //    so feasible T_0 starts at 12 (NOT 10!) => T_lo(50) = 0.5*12 = 6.0!
        let joint = SmallSizeConcaveBound::from_knots(
            ConcaveKnot::interval(100, 10.0, 13.0),
            ConcaveKnot::interval(200, 24.0, 26.0),
            50,
            None,
        )
        .unwrap();
        assert!((joint.time_lo_ns - 6.0).abs() < 1e-12);
        // Upper bound achieved at T_0 = 13, T_1 = 24 => m = 0.11 => T_hi(50) = 13 - 5.5 = 7.5.
        assert!((joint.time_hi_ns - 7.5).abs() < 1e-12);

        // Disjoint non-concave uncertain boxes: T_0 in [10, 11], T_1 in [24, 26] => EmptyCurveFamily!
        assert_eq!(
            SmallSizeConcaveBound::from_knots(
                ConcaveKnot::interval(100, 10.0, 11.0),
                ConcaveKnot::interval(200, 24.0, 26.0),
                50,
                None,
            ),
            Err(ConcaveBoundError::EmptyCurveFamily)
        );
    }

    #[test]
    fn amortized_batch_same_world_comparison_strictly_beats_independent_per_launch_intervals() {
        // Identical samples of Y_16 = 16_000 ns (16 us) => amortized rate = 1_000 ns (1 us).
        // Under Y_16 = h + 16*a (h >= 0, a >= 0):
        //   a in [0, 1000 ns] = [0, 1 us], Y_1 = h + a in [1000 ns, 16000 ns].
        let n = NonZeroU32::new(16).unwrap();
        let launch_rate =
            LaunchRate::amortized_batch(SampledRate::single(1000.0).unwrap()).unwrap();
        let world = launch_rate.amortized_world(n).expect("amortized world");
        assert_eq!(world.marginal_a_bounds_ns(), (0.0, 1000.0));
        assert_eq!(world.single_launch_y1_bounds_ns(), (1000.0, 16_000.0));

        // Rival A: 1 submission header + 2 launches + 10.0 us work => T_A(h, a) = 10 + h + 2a.
        // Rival B: 1 submission header + 1 launch   + 11.5 us work => T_B(h, a) = 11.5 + h + 1a.
        //
        // Independent interval check (WRONG):
        //   T_A ranges over [12.0, 26.0] us, T_B ranges over [12.5, 27.5] us -> OVERLAP!
        //
        // Same-world check (EXACT):
        //   T_A(h, a) - T_B(h, a) = (10 - 11.5) + (2 - 1)*a = -1.5 + a <= -0.5 < 0
        //   for EVERY shared world (h, a) in W (since a <= 1.0 us and h cancels identically)!
        let rival_a = AmortizedWorldObjective {
            inclusive_us: 0.0,
            incremental_us: 10.0,
            barrier_us: 0.0,
            submission_headers: 1,
            launch_count: 2,
        };
        let rival_b = AmortizedWorldObjective {
            inclusive_us: 0.0,
            incremental_us: 11.5,
            barrier_us: 0.0,
            submission_headers: 1,
            launch_count: 1,
        };
        match world.compare_rivals(rival_a, rival_b) {
            SameWorldOrder::LeftNoSlower { min_advantage_us } => {
                assert!(
                    (min_advantage_us - 0.5).abs() < 1e-12,
                    "expected 0.5 us worst-case advantage, got {min_advantage_us}"
                );
            }
            other => panic!("expected LeftNoSlower in same world, got {other:?}"),
        }

        // Now change Rival B's work to 10.5 us:
        //   T_A - T_B = -0.5 + a, which is -0.5 at a=0 (A wins) and +0.5 at a=1 (B wins) -> Incomparable!
        let rival_c = AmortizedWorldObjective {
            incremental_us: 10.5,
            ..rival_b
        };
        match world.compare_rivals(rival_a, rival_c) {
            SameWorldOrder::Incomparable {
                diff_min_us,
                diff_max_us,
            } => {
                assert!((diff_min_us - (-0.5)).abs() < 1e-12);
                assert!((diff_max_us - 0.5).abs() < 1e-12);
            }
            other => panic!("expected Incomparable across worlds, got {other:?}"),
        }

        // Verify crease-line handling for max(inclusive, incremental + s*h + k*a):
        // Left: max(15, 0 + h + 0*a) -> at h=16,a=0 => 16; at h=0,a=1 => 15.
        // Right: max(0, 14.5 + 0*h + 2*a) -> at h=16,a=0 => 14.5 (< 16); at h=0,a=1 => 16.5 (> 15).
        let crease_l = AmortizedWorldObjective {
            inclusive_us: 15.0,
            incremental_us: 0.0,
            barrier_us: 0.0,
            submission_headers: 1,
            launch_count: 0,
        };
        let crease_r = AmortizedWorldObjective {
            inclusive_us: 0.0,
            incremental_us: 14.5,
            barrier_us: 0.0,
            submission_headers: 0,
            launch_count: 2,
        };
        assert!(matches!(
            world.compare_rivals(crease_l, crease_r),
            SameWorldOrder::Incomparable { .. }
        ));
    }
}
