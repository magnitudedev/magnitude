//! Caller-owned numerical policy types. Compiler assessment, transfer,
//! numerical analysis and comparison belong outside the language crate.

use std::{
    collections::BTreeMap,
    hash::{Hash, Hasher},
};

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Limit(f64);
impl Limit {
    pub const ZERO: Self = Self(0.0);
    pub fn new(value: f64) -> Result<Self, String> {
        if !value.is_finite() || value < 0.0 {
            return Err(format!(
                "precision limit must be finite and nonnegative, got {value}"
            ));
        }
        Ok(Self(if value == 0.0 { 0.0 } else { value }))
    }
    pub fn get(self) -> f64 {
        self.0
    }
    /// A limit from a positive finite constant, for tables: `new` for
    /// values known when the program is written.
    pub const fn from_finite(value: f64) -> Self {
        assert!(value > 0.0 && value < f64::INFINITY);
        Self(value)
    }
}
impl TryFrom<f64> for Limit {
    type Error = String;
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}
impl From<Limit> for f64 {
    fn from(value: Limit) -> Self {
        value.get()
    }
}
impl PartialEq for Limit {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for Limit {}
impl PartialOrd for Limit {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Limit {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}
impl Hash for Limit {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Finite(f64);
impl Finite {
    pub fn new(value: f64) -> Result<Self, String> {
        value
            .is_finite()
            .then_some(Self(if value == 0.0 { 0.0 } else { value }))
            .ok_or_else(|| format!("range endpoint must be finite, got {value}"))
    }
    pub fn get(self) -> f64 {
        self.0
    }
    /// A finite value from a compile-time constant.
    pub const fn from_finite(value: f64) -> Self {
        assert!(value.is_finite());
        Self(if value == 0.0 { 0.0 } else { value })
    }
}
impl TryFrom<f64> for Finite {
    type Error = String;
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}
impl From<Finite> for f64 {
    fn from(value: Finite) -> Self {
        value.get()
    }
}
impl PartialEq for Finite {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for Finite {}
impl Hash for Finite {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct Tolerance {
    pub absolute: Limit,
    pub relative: Limit,
    pub relative_floor: Limit,
    pub ulps: Option<u64>,
}
impl Tolerance {
    pub const EXACT: Self = Self {
        absolute: Limit::ZERO,
        relative: Limit::ZERO,
        relative_floor: Limit::ZERO,
        ulps: Some(0),
    };
    pub fn envelope(self, reference: f64) -> f64 {
        self.absolute.get() + self.relative.get() * reference.abs().max(self.relative_floor.get())
    }
}
impl Default for Tolerance {
    fn default() -> Self {
        Self::EXACT
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SpecialPolicy {
    pub nan: bool,
    pub infinity: bool,
    pub signed_zero: bool,
    pub subnormal: bool,
}
impl SpecialPolicy {
    pub const PRESERVE: Self = Self {
        nan: true,
        infinity: true,
        signed_zero: true,
        subnormal: true,
    };
}
impl Default for SpecialPolicy {
    fn default() -> Self {
        Self::PRESERVE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RangeEndpoints")]
pub struct InputRange {
    pub minimum: Finite,
    pub maximum: Finite,
}
#[derive(serde::Deserialize)]
struct RangeEndpoints {
    minimum: Finite,
    maximum: Finite,
}
impl TryFrom<RangeEndpoints> for InputRange {
    type Error = String;
    fn try_from(value: RangeEndpoints) -> Result<Self, Self::Error> {
        Self::new(value.minimum.get(), value.maximum.get())
    }
}
impl InputRange {
    pub fn new(minimum: f64, maximum: f64) -> Result<Self, String> {
        let (minimum, maximum) = (Finite::new(minimum)?, Finite::new(maximum)?);
        if minimum.get() > maximum.get() {
            return Err(format!(
                "input range minimum {} exceeds maximum {}",
                minimum.get(),
                maximum.get()
            ));
        }
        Ok(Self { minimum, maximum })
    }
    pub fn magnitude(maximum: f64) -> Result<Self, String> {
        let maximum = Limit::new(maximum)?.get();
        Self::new(-maximum, maximum)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PrecisionPolicy {
    Exact,
    Bounded {
        default: Tolerance,
        outputs: BTreeMap<String, Tolerance>,
        specials: SpecialPolicy,
        inputs: BTreeMap<String, InputRange>,
    },
    Unconstrained,
}
impl Default for PrecisionPolicy {
    fn default() -> Self {
        Self::Exact
    }
}
/// Error returned when a [`PrecisionPolicy`] cannot be losslessly converted into
/// a finite, ordinal-addressed [`PrecisionContract`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrecisionPolicyConversionError {
    /// `PrecisionPolicy::Unconstrained` imposes no numerical bound and cannot be
    /// silently narrowed into a finite `PrecisionContract` (such as `FidelityMargin`).
    UnconstrainedHasNoFiniteContract,
    /// A `Tolerance` specifies an absolute-only bound (`absolute > 0`, `relative == 0`),
    /// which cannot be represented as `PrecisionBound::RelativeRms`.
    AbsoluteToleranceUnsupported { absolute: Limit },
    /// A `Tolerance` specifies a ULP-only bound (`ulps > 0`, `relative == 0`, `absolute == 0`),
    /// which cannot be represented as `PrecisionBound::RelativeRms`.
    UlpToleranceUnsupported { ulps: u64 },
    /// `PrecisionPolicy::Bounded::outputs` contains a named output that was not
    /// explicitly mapped to an [`ObservableTarget`].
    UnmappedOutputName { name: String },
}

impl std::fmt::Display for PrecisionPolicyConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnconstrainedHasNoFiniteContract => {
                write!(
                    f,
                    "PrecisionPolicy::Unconstrained has no finite PrecisionContract representation"
                )
            }
            Self::AbsoluteToleranceUnsupported { absolute } => {
                write!(
                    f,
                    "absolute-only tolerance ({}) cannot be represented as PrecisionBound::RelativeRms",
                    absolute.get()
                )
            }
            Self::UlpToleranceUnsupported { ulps } => {
                write!(
                    f,
                    "ULP-only tolerance ({ulps} ULPs) cannot be represented as PrecisionBound::RelativeRms"
                )
            }
            Self::UnmappedOutputName { name } => {
                write!(
                    f,
                    "output tolerance {name:?} has no explicit ObservableTarget mapping"
                )
            }
        }
    }
}

impl std::error::Error for PrecisionPolicyConversionError {}

impl PrecisionPolicy {
    pub fn bounded(default: Tolerance) -> Self {
        Self::Bounded {
            default,
            outputs: BTreeMap::new(),
            specials: SpecialPolicy::PRESERVE,
            inputs: BTreeMap::new(),
        }
    }
    pub fn tolerance(&self, output: &str) -> Option<Tolerance> {
        match self {
            Self::Exact => Some(Tolerance::EXACT),
            Self::Bounded {
                default, outputs, ..
            } => Some(outputs.get(output).copied().unwrap_or(*default)),
            Self::Unconstrained => None,
        }
    }

    fn tolerance_to_bound(t: &Tolerance) -> Result<PrecisionBound, PrecisionPolicyConversionError> {
        if t.relative.get() > 0.0 {
            Ok(PrecisionBound::RelativeRms(t.relative))
        } else if t.absolute.get() > 0.0 {
            Err(PrecisionPolicyConversionError::AbsoluteToleranceUnsupported {
                absolute: t.absolute,
            })
        } else if let Some(ulps) = t.ulps.filter(|&u| u > 0) {
            Err(PrecisionPolicyConversionError::UlpToleranceUnsupported { ulps })
        } else {
            Ok(PrecisionBound::Exact)
        }
    }

    /// Convert this policy into the single-owner [`PrecisionContract`] surface.
    ///
    /// Fails closed rather than silently corrupting semantics:
    /// - `Self::Unconstrained` returns [`PrecisionPolicyConversionError::UnconstrainedHasNoFiniteContract`]
    ///   instead of fabricating a finite `FidelityMargin`.
    /// - Absolute-only or ULP-only tolerances return an error instead of being
    ///   silently reinterpreted as `PrecisionBound::RelativeRms`.
    /// - Named per-output overrides require an explicit name-to-target mapping
    ///   via [`Self::to_precision_contract_with_outputs`] rather than zipping
    ///   alphabetical keys into result ordinals.
    pub fn to_precision_contract(
        &self,
    ) -> Result<PrecisionContract, PrecisionPolicyConversionError> {
        self.to_precision_contract_with_outputs(&BTreeMap::new())
    }

    /// Convert this policy into a [`PrecisionContract`] using an explicit
    /// `output_targets` map from output name to [`ObservableTarget`].
    pub fn to_precision_contract_with_outputs(
        &self,
        output_targets: &BTreeMap<String, ObservableTarget>,
    ) -> Result<PrecisionContract, PrecisionPolicyConversionError> {
        match self {
            Self::Exact => Ok(PrecisionContract::Exact),
            Self::Unconstrained => {
                Err(PrecisionPolicyConversionError::UnconstrainedHasNoFiniteContract)
            }
            Self::Bounded {
                default, outputs, ..
            } => {
                let default_bound = Self::tolerance_to_bound(default)?;
                if outputs.is_empty() {
                    Ok(match default_bound {
                        PrecisionBound::Exact => PrecisionContract::Exact,
                        PrecisionBound::RelativeRms(limit) => PrecisionContract::RelativeRms(limit),
                        PrecisionBound::FidelityMargin {
                            margin_bits,
                            floor_rms,
                        } => PrecisionContract::FidelityMargin {
                            margin_bits,
                            floor_rms,
                        },
                    })
                } else {
                    let mut per_observable: BTreeMap<ObservableTarget, NonEmptyBounds> =
                        BTreeMap::new();
                    for (name, tol) in outputs {
                        let target = output_targets.get(name).cloned().ok_or_else(|| {
                            PrecisionPolicyConversionError::UnmappedOutputName {
                                name: name.clone(),
                            }
                        })?;
                        let bound = Self::tolerance_to_bound(tol)?;
                        match per_observable.get_mut(&target) {
                            Some(existing) => existing.0.push(bound),
                            None => {
                                per_observable.insert(target, NonEmptyBounds::single(bound));
                            }
                        }
                    }
                    Ok(PrecisionContract::PerObservable {
                        default: default_bound,
                        per_observable,
                    })
                }
            }
        }
    }

    /// Whether this policy admits dynamic per-group signed `i8` activation
    /// quantization (`ε ≈ 0.52%–0.60%` relative RMS for block-32 symmetric INT8).
    ///
    /// Delegates to [`PrecisionContract::allows_i8_activation_quant`] for
    /// representable bounded/exact policies, admits `Unconstrained` directly
    /// without fabricating a `FidelityMargin`, and fails closed (`false`) on
    /// exact, absolute-only, or ULP-only tolerances.
    pub fn allows_i8_activation_quant(&self) -> bool {
        match self {
            Self::Exact => false,
            Self::Unconstrained => true,
            Self::Bounded {
                default, outputs, ..
            } => {
                if outputs.is_empty() {
                    return self
                        .to_precision_contract()
                        .is_ok_and(|contract| contract.allows_i8_activation_quant());
                }
                let default_ok =
                    Self::tolerance_to_bound(default).is_ok_and(|bound| !bound.is_exact());
                default_ok
                    && outputs
                        .values()
                        .all(|tol| Self::tolerance_to_bound(tol).is_ok_and(|bound| !bound.is_exact()))
            }
        }
    }
}

// ============================================================================
// Single-Owner Precision Contract & Opaque Candidate Menu Surface
// ============================================================================

/// Canonical fidelity-margin policy parameter (bits) relative to half the
/// model's storage-resolution fidelity (`0.5 * N(b_model)`):
/// `ε <= 2^(-MARGIN_BITS) * sqrt(max(b_sto, BF16_ROUNDING_RMS))`.
pub const MARGIN_BITS: f32 = 1.85;

/// Canonical `f64` form of [`MARGIN_BITS`] for high-precision admission math.
pub const MARGIN_BITS_F64: f64 = 1.85;

/// Fixed `DType::BF16` Gaussian relative RMS rounding noise (`0.21252 * 2^-7`).
/// Floors `b_model` so finer storage (F16 activations/weights, F32 norms)
/// preserves the 1.130% floor while preventing F16 activations from collapsing
/// the allowance for coarse weights or attention/norm operations.
pub const BF16_ROUNDING_RMS: f32 = 1.660e-3;

/// Canonical `f64` form of [`BF16_ROUNDING_RMS`] for high-precision admission math.
pub const BF16_ROUNDING_RMS_F64: f64 = 1.660e-3;

/// Canonical fidelity-margin parameters (`margin_bits`, `floor_rms`).
///
/// Typed with [`Finite`] and [`Limit`] so `NaN`, `±Inf`, and negative `floor_rms`
/// are unrepresentable by construction (including across serde deserialization).
///
/// [`Default::default()`] uses the single-owner constants [`MARGIN_BITS_F64`] (`1.85`)
/// and [`BF16_ROUNDING_RMS_F64`] (`1.660e-3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct FidelityMargin {
    pub margin_bits: Finite,
    pub floor_rms: Limit,
}

impl Default for FidelityMargin {
    fn default() -> Self {
        Self::CANONICAL
    }
}

impl FidelityMargin {
    pub const CANONICAL: Self = Self {
        margin_bits: Finite::from_finite(MARGIN_BITS_F64),
        floor_rms: Limit::from_finite(BF16_ROUNDING_RMS_F64),
    };

    /// Checked constructor rejecting non-finite `margin_bits` or non-finite/negative `floor_rms`.
    pub fn new(margin_bits: f64, floor_rms: f64) -> Result<Self, String> {
        Ok(Self {
            margin_bits: Finite::new(margin_bits)?,
            floor_rms: Limit::new(floor_rms)?,
        })
    }

    /// Compute the fidelity-margin relative RMS allowance for storage noise `b_sto`:
    /// `2^(-margin_bits) * sqrt(max(b_sto, floor_rms))`.
    pub fn allowance_for_storage_rms(self, b_sto: f64) -> f64 {
        if !b_sto.is_finite() || b_sto < 0.0 {
            return 0.0;
        }
        let b_model = b_sto.max(self.floor_rms.get());
        2.0_f64.powf(-self.margin_bits.get()) * b_model.sqrt()
    }
}

/// Identifies an observable output leaf (supporting nested tuple/struct paths),
/// mutable parameter, or checkpoint publication trace by schema ordinal.
#[derive(
    Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ObservableTarget {
    ResultLeaf(Vec<u32>),
    MutableParam(u32),
    Checkpoint(u32),
}

impl ObservableTarget {
    /// Convenience constructor for a top-level result at `ordinal`.
    pub fn result(ordinal: u32) -> Self {
        Self::ResultLeaf(vec![ordinal])
    }
}

/// A single numerical bound applied to an [`ObservableTarget`].
///
/// Typed with [`Finite`] and [`Limit`] so `NaN`, `±Inf`, and negative limits
/// are unrepresentable by construction.
///
/// Hard invariants ALWAYS hold unconditionally for every variant:
/// - Exact representation, shape, and kind match
/// - Bit-exact integers, booleans, packed storage, and unwritten rows
/// - Bit-exact non-finite values (NaN payload / ±Inf)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PrecisionBound {
    /// Bit-exact semantics (source evaluation order, rounding points, exceptional
    /// values). Describes semantics — NOT a specific hardware lowering.
    Exact,
    /// Storage-relative fidelity margin:
    /// `ε <= 2^(-margin_bits) * sqrt(max(b_sto, floor_rms))`.
    FidelityMargin {
        margin_bits: Finite,
        floor_rms: Limit,
    },
    /// Explicit relative RMS ceiling `ε <= max_rel_rms`.
    RelativeRms(Limit),
}

impl PrecisionBound {
    pub const fn fidelity_margin_default() -> Self {
        Self::FidelityMargin {
            margin_bits: FidelityMargin::CANONICAL.margin_bits,
            floor_rms: FidelityMargin::CANONICAL.floor_rms,
        }
    }

    pub fn fidelity_margin(margin_bits: f64, floor_rms: f64) -> Result<Self, String> {
        let fm = FidelityMargin::new(margin_bits, floor_rms)?;
        Ok(Self::FidelityMargin {
            margin_bits: fm.margin_bits,
            floor_rms: fm.floor_rms,
        })
    }

    pub fn relative_rms(max_rel_rms: f64) -> Result<Self, String> {
        Ok(Self::RelativeRms(Limit::new(max_rel_rms)?))
    }

    pub fn is_exact(self) -> bool {
        match self {
            Self::Exact => true,
            Self::RelativeRms(r) => r.get() == 0.0,
            Self::FidelityMargin { .. } => false,
        }
    }

    pub fn satisfied_by(
        self,
        weight_noise: Option<f64>,
        error: &MeasuredErrorSummary,
    ) -> bool {
        match self {
            Self::Exact => matches!(error, MeasuredErrorSummary::Exact),
            Self::FidelityMargin {
                margin_bits,
                floor_rms,
            } => {
                let fm = FidelityMargin {
                    margin_bits,
                    floor_rms,
                };
                let b_w = weight_noise.unwrap_or(0.0);
                let allowance = fm.allowance_for_storage_rms(b_w);
                match *error {
                    MeasuredErrorSummary::Exact => true,
                    MeasuredErrorSummary::Measured {
                        relative_rms,
                        exact_invariants_hold,
                        ..
                    } => {
                        exact_invariants_hold
                            && relative_rms.is_finite()
                            && relative_rms >= 0.0
                            && relative_rms <= allowance
                    }
                    MeasuredErrorSummary::Bounded { max_relative_rms } => {
                        max_relative_rms.is_finite()
                            && max_relative_rms >= 0.0
                            && max_relative_rms <= allowance
                    }
                    MeasuredErrorSummary::Unmeasured => false,
                }
            }
            Self::RelativeRms(max_rel_rms) => {
                let cap = max_rel_rms.get();
                match *error {
                    MeasuredErrorSummary::Exact => true,
                    MeasuredErrorSummary::Measured {
                        relative_rms,
                        exact_invariants_hold,
                        ..
                    } => {
                        exact_invariants_hold
                            && relative_rms.is_finite()
                            && relative_rms >= 0.0
                            && relative_rms <= cap
                    }
                    MeasuredErrorSummary::Bounded { max_relative_rms } => {
                        max_relative_rms.is_finite()
                            && max_relative_rms >= 0.0
                            && max_relative_rms <= cap
                    }
                    MeasuredErrorSummary::Unmeasured => false,
                }
            }
        }
    }
}

/// Non-empty list of conjunctive [`PrecisionBound`]s for one [`ObservableTarget`].
///
/// Makes empty bound lists unrepresentable by construction (including across
/// serde deserialization) so `PerObservable` contracts can never vacuously pass.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "Vec<PrecisionBound>", into = "Vec<PrecisionBound>")]
pub struct NonEmptyBounds(Vec<PrecisionBound>);

impl NonEmptyBounds {
    pub fn new(bounds: Vec<PrecisionBound>) -> Result<Self, String> {
        if bounds.is_empty() {
            return Err("per-observable precision bounds must be non-empty".to_string());
        }
        Ok(Self(bounds))
    }

    pub fn single(bound: PrecisionBound) -> Self {
        Self(vec![bound])
    }

    pub fn as_slice(&self) -> &[PrecisionBound] {
        &self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub fn iter(&self) -> std::slice::Iter<'_, PrecisionBound> {
        self.0.iter()
    }
}

impl std::ops::Deref for NonEmptyBounds {
    type Target = [PrecisionBound];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a> IntoIterator for &'a NonEmptyBounds {
    type Item = &'a PrecisionBound;
    type IntoIter = std::slice::Iter<'a, PrecisionBound>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl TryFrom<Vec<PrecisionBound>> for NonEmptyBounds {
    type Error = String;
    fn try_from(bounds: Vec<PrecisionBound>) -> Result<Self, Self::Error> {
        Self::new(bounds)
    }
}

impl From<NonEmptyBounds> for Vec<PrecisionBound> {
    fn from(bounds: NonEmptyBounds) -> Self {
        bounds.0
    }
}

/// Single-owner precision contract governing operand recipe derivation,
/// scheduling, codegen lowering, and candidate admission across all Seismic crates.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PrecisionContract {
    /// Bit-exact semantics: preserves source evaluation order, rounding points,
    /// and exceptional values. Rejects lossy narrowing (`f16 -> bf16`, `f32 -> tf32`,
    /// `i8` activation quantization), associative float reassociation, and fast
    /// approximate transcendentals.
    Exact,
    /// Storage-relative fidelity margin:
    /// `ε <= 2^(-margin_bits) * sqrt(max(b_sto, floor_rms))`.
    FidelityMargin {
        margin_bits: Finite,
        floor_rms: Limit,
    },
    /// Explicit relative RMS ceiling `ε <= max_rel_rms`.
    RelativeRms(Limit),
    /// Conjunctive per-observable contract: `default` applies to all observables
    /// without overrides, and every listed `(ObservableTarget, NonEmptyBounds)`
    /// requires ALL listed bounds to hold conjunctively. Aliased storage bytes
    /// intersect so the strictest bound wins.
    PerObservable {
        default: PrecisionBound,
        per_observable: BTreeMap<ObservableTarget, NonEmptyBounds>,
    },
}

impl Default for PrecisionContract {
    fn default() -> Self {
        Self::default_fidelity_margin()
    }
}

impl PrecisionContract {
    /// Canonical `FidelityMargin` contract using [`MARGIN_BITS_F64`] (`1.85`) and
    /// [`BF16_ROUNDING_RMS_F64`] (`1.660e-3`).
    pub const fn default_fidelity_margin() -> Self {
        Self::FidelityMargin {
            margin_bits: FidelityMargin::CANONICAL.margin_bits,
            floor_rms: FidelityMargin::CANONICAL.floor_rms,
        }
    }

    /// Construct a [`PrecisionContract::FidelityMargin`] from a [`FidelityMargin`].
    pub const fn from_fidelity_margin(fm: FidelityMargin) -> Self {
        Self::FidelityMargin {
            margin_bits: fm.margin_bits,
            floor_rms: fm.floor_rms,
        }
    }

    /// Checked constructor for [`PrecisionContract::FidelityMargin`].
    pub fn fidelity_margin(margin_bits: f64, floor_rms: f64) -> Result<Self, String> {
        Ok(Self::from_fidelity_margin(FidelityMargin::new(
            margin_bits,
            floor_rms,
        )?))
    }

    /// Checked constructor for [`PrecisionContract::RelativeRms`].
    pub fn relative_rms(max_rel_rms: f64) -> Result<Self, String> {
        Ok(Self::RelativeRms(Limit::new(max_rel_rms)?))
    }

    /// Construct a [`PrecisionContract::PerObservable`] from validated non-empty bounds.
    pub fn per_observable(
        default: PrecisionBound,
        per_observable: BTreeMap<ObservableTarget, NonEmptyBounds>,
    ) -> Self {
        Self::PerObservable {
            default,
            per_observable,
        }
    }

    /// Checked constructor for [`PrecisionContract::PerObservable`] from raw
    /// `(ObservableTarget, Vec<PrecisionBound>)` entries, rejecting empty bound lists.
    pub fn try_per_observable(
        default: PrecisionBound,
        entries: impl IntoIterator<Item = (ObservableTarget, Vec<PrecisionBound>)>,
    ) -> Result<Self, String> {
        let mut map: BTreeMap<ObservableTarget, NonEmptyBounds> = BTreeMap::new();
        for (target, bounds) in entries {
            let non_empty = NonEmptyBounds::new(bounds)?;
            match map.get_mut(&target) {
                Some(existing) => existing.0.extend(non_empty.0),
                None => {
                    map.insert(target, non_empty);
                }
            }
        }
        Ok(Self::PerObservable {
            default,
            per_observable: map,
        })
    }

    /// Returns `true` when this contract forbids all lossy transforms globally.
    pub fn is_exact(&self) -> bool {
        match self {
            Self::Exact => true,
            Self::FidelityMargin { .. } => false,
            Self::RelativeRms(r) => r.get() == 0.0,
            Self::PerObservable {
                default,
                per_observable,
            } => {
                default.is_exact()
                    && per_observable
                        .values()
                        .all(|bounds| bounds.iter().any(|b| b.is_exact()))
            }
        }
    }

    /// Returns `true` if any observable under this contract requires `Exact` semantics.
    pub fn has_any_exact_observable(&self) -> bool {
        match self {
            Self::Exact => true,
            Self::FidelityMargin { .. } | Self::RelativeRms(_) => self.is_exact(),
            Self::PerObservable {
                default,
                per_observable,
            } => {
                default.is_exact()
                    || per_observable
                        .values()
                        .any(|bounds| bounds.iter().any(|b| b.is_exact()))
            }
        }
    }

    /// Whether this contract admits lossy operand narrowing (e.g. `f16 -> bf16`,
    /// `f32 -> tf32`, quantized packed views) when within margin.
    pub fn allows_lossy_narrowing(&self) -> bool {
        !self.is_exact()
    }

    /// Whether this contract admits lossy per-subblock `i8` activation quantization.
    ///
    /// Single authority (delegated to by [`PrecisionPolicy::allows_i8_activation_quant`]):
    /// returns `false` whenever the default OR any declared observable requires `Exact`
    /// semantics (so a loose default + an `Exact` output/state observable cannot silently
    /// bypass the exactness requirement).
    pub fn allows_i8_activation_quant(&self) -> bool {
        !self.has_any_exact_observable()
    }

    /// Observable- and alias-aware `i8` activation quantization gate.
    ///
    /// Derives permission from the exact effective bounds of every affected
    /// observable in `targets` and all of their backing-storage aliases in
    /// `provenance` (via [`Self::effective_bounds_for`]). Falls back to
    /// [`Self::allows_i8_activation_quant`] when `targets` is empty.
    pub fn allows_i8_activation_quant_for(
        &self,
        targets: &[ObservableTarget],
        provenance: &DeclaredProvenance,
    ) -> bool {
        if targets.is_empty() {
            return self.allows_i8_activation_quant();
        }
        targets.iter().all(|target| {
            let bounds = self.effective_bounds_for(target, provenance);
            assert!(
                !bounds.is_empty(),
                "effective_bounds_for must always be non-empty"
            );
            bounds.iter().all(|b| !b.is_exact())
        })
    }

    /// Whether this contract admits associative floating-point reduction reassociation.
    pub fn allows_associative_reassociation(&self) -> bool {
        !self.is_exact()
    }

    /// Compute the conjunctive non-empty list of [`PrecisionBound`]s that must ALL
    /// hold for `target`, intersecting every observable that aliases `target`'s
    /// backing storage bytes in `provenance` (so `Exact` on mutable state wins over
    /// an approximate bound on an aliased return view).
    pub fn effective_bounds_for(
        &self,
        target: &ObservableTarget,
        provenance: &DeclaredProvenance,
    ) -> Vec<PrecisionBound> {
        let aliased = provenance.aliased_targets(target);
        let mut out = Vec::new();
        for t in &aliased {
            match self {
                Self::Exact => out.push(PrecisionBound::Exact),
                Self::FidelityMargin {
                    margin_bits,
                    floor_rms,
                } => out.push(PrecisionBound::FidelityMargin {
                    margin_bits: *margin_bits,
                    floor_rms: *floor_rms,
                }),
                Self::RelativeRms(max_rel_rms) => {
                    out.push(PrecisionBound::RelativeRms(*max_rel_rms));
                }
                Self::PerObservable {
                    default,
                    per_observable,
                } => match per_observable.get(t) {
                    Some(bounds) => out.extend_from_slice(bounds.as_slice()),
                    None => out.push(*default),
                },
            }
        }
        // Deduplicate while preserving order.
        let mut deduped = Vec::with_capacity(out.len());
        for b in out {
            if !deduped.contains(&b) {
                deduped.push(b);
            }
        }
        assert!(
            !deduped.is_empty(),
            "effective_bounds_for invariant violated: empty bounds for {target:?}"
        );
        deduped
    }

    /// Evaluate whether `error` on `target` satisfies ALL conjunctive bounds
    /// (including aliased-byte intersection) under `provenance`.
    pub fn satisfies_error(
        &self,
        target: &ObservableTarget,
        provenance: &DeclaredProvenance,
        error: &MeasuredErrorSummary,
    ) -> bool {
        let bounds = self.effective_bounds_for(target, provenance);
        assert!(
            !bounds.is_empty(),
            "satisfies_error invariant violated: empty bounds for {target:?}"
        );
        let weight_noise = provenance.weight_noise_for(target);
        bounds
            .iter()
            .all(|bound| bound.satisfied_by(weight_noise, error))
    }
}

/// Explicit per-observable weight provenance and aliased-byte storage sets.
///
/// Soundness invariants:
/// - **Aliased/overlapping byte intersection**: if an entry returns a view of
///   updated mutable state, aliased targets intersect so the strictest bound
///   wins on shared bytes.
/// - **Per-output weight provenance**: each observable derives its weight noise
///   `b_w` strictly from the matrix-weight inputs that flow into *that*
///   observable — fusing a disconnected coarse-weight branch never loosens
///   another port's allowance.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct DeclaredProvenance {
    /// Groups of observables whose backing storage bytes may alias or overlap.
    pub aliased_groups: Vec<Vec<ObservableTarget>>,
    /// Per-observable sharpest bound matrix-weight rounding RMS (`b_w`).
    pub weight_noise_by_target: BTreeMap<ObservableTarget, Finite>,
}

impl DeclaredProvenance {
    /// Declare that all observables in `group` may share overlapping backing bytes.
    pub fn add_alias_group(&mut self, mut group: Vec<ObservableTarget>) {
        group.sort();
        group.dedup();
        if group.len() > 1 {
            self.aliased_groups.push(group);
        }
    }

    /// Return all observables whose backing bytes alias `target` (always including
    /// `target` itself, sorted and deduplicated).
    pub fn aliased_targets(&self, target: &ObservableTarget) -> Vec<ObservableTarget> {
        let mut out = vec![target.clone()];
        for group in &self.aliased_groups {
            if group.iter().any(|t| t == target) {
                for t in group {
                    if !out.contains(t) {
                        out.push(t.clone());
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// Record the sharpest bound matrix-weight rounding RMS (`b_w`) flowing into `target`.
    pub fn set_weight_noise(&mut self, target: ObservableTarget, b_w: Finite) {
        self.weight_noise_by_target.insert(target, b_w);
    }

    /// Query the per-output weight rounding RMS (`b_w`) for `target`, if any.
    pub fn weight_noise_for(&self, target: &ObservableTarget) -> Option<f64> {
        self.weight_noise_by_target.get(target).map(|f| f.get())
    }
}

/// Empirically observed numerical error statistics for one [`ObservableTarget`].
///
/// Only compiler proofs may mint [`MeasuredErrorSummary::Exact`]; external
/// callers supply empirical measurements through this struct, which can only
/// construct [`MeasuredErrorSummary::Measured`].
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EmpiricalErrorObservation {
    pub relative_rms: f32,
    pub max_abs: f32,
    pub sample_count: u64,
    /// Qualifier's actual invariant verdict (e.g. unwritten-row preservation,
    /// sentinel/NaN/Inf/sign-bit checks, and non-finite payload checks).
    pub exact_invariants_hold: bool,
}

impl EmpiricalErrorObservation {
    /// Convert this empirical observation into a [`MeasuredErrorSummary::Measured`].
    ///
    /// Never mints [`MeasuredErrorSummary::Exact`], honors the qualifier's
    /// `exact_invariants_hold` verdict, and fails closed
    /// (`exact_invariants_hold = false`) if `sample_count == 0` or either
    /// error statistic is non-finite or negative.
    pub fn into_measured_summary(self) -> MeasuredErrorSummary {
        let exact_invariants_hold = self.exact_invariants_hold
            && self.sample_count > 0
            && self.relative_rms.is_finite()
            && self.relative_rms >= 0.0
            && self.max_abs.is_finite()
            && self.max_abs >= 0.0;
        MeasuredErrorSummary::Measured {
            relative_rms: f64::from(self.relative_rms),
            max_abs: f64::from(self.max_abs),
            exact_invariants_hold,
        }
    }
}

/// Per-observable error evidence for a compiled candidate.
///
/// Explicitly separates **established** error (`Exact` or empirically `Measured`)
/// from formal analytical bounds (`Bounded`) and completely unmeasured
/// candidates (`Unmeasured`) so dominance pruning never deletes an unmeasured
/// candidate and unmeasured lossy forms never satisfy finite precision bounds.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MeasuredErrorSummary {
    /// Semantically proven bit-exact (preserves source evaluation order,
    /// rounding points, and exceptional values).
    Exact,
    /// Empirically measured against the independent source oracle on qualification fixtures.
    Measured {
        relative_rms: f64,
        max_abs: f64,
        exact_invariants_hold: bool,
    },
    /// Formal analytical upper bound (never treated as empirically established
    /// for dominance pruning).
    Bounded { max_relative_rms: f64 },
    /// No error proof or empirical measurement has been established yet.
    /// Never satisfies any [`PrecisionBound`] and is never pruned by dominance.
    Unmeasured,
}

impl MeasuredErrorSummary {
    /// Whether this error summary is established (proven `Exact` or empirically `Measured`).
    pub const fn is_established(&self) -> bool {
        matches!(self, Self::Exact | Self::Measured { .. })
    }

    /// Established relative RMS error when `self` is `Exact` (`0.0`) or `Measured`
    /// with all hard invariants intact. Returns `None` for unmeasured `Bounded`
    /// estimates or failed hard invariants.
    pub fn established_relative_rms(&self) -> Option<f64> {
        match *self {
            Self::Exact => Some(0.0),
            Self::Measured {
                relative_rms,
                exact_invariants_hold: true,
                ..
            } if relative_rms.is_finite() && relative_rms >= 0.0 => Some(relative_rms),
            _ => None,
        }
    }
}

/// Execution cost for a candidate in a [`CandidateMenu`].
///
/// Analytical proxies (`RooflineProxyNs`) order exploration ONLY — dominance
/// pruning requires empirically established `MeasuredNs` on both candidates.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CandidateCost {
    /// Empirically measured execution latency in nanoseconds.
    MeasuredNs(f64),
    /// Analytical roofline ordering proxy in nanoseconds (never used for pruning).
    RooflineProxyNs(f64),
    /// Work extent is symbolically unknown; no roofline estimate is fabricated.
    Unknown,
}

impl CandidateCost {
    pub const fn is_measured(&self) -> bool {
        matches!(self, Self::MeasuredNs(_))
    }

    pub fn ordering_ns(&self) -> f64 {
        match *self {
            Self::MeasuredNs(ns) | Self::RooflineProxyNs(ns) => ns,
            Self::Unknown => f64::INFINITY,
        }
    }

    pub fn measured_ns(&self) -> Option<f64> {
        match *self {
            Self::MeasuredNs(ns) if ns.is_finite() && ns >= 0.0 => Some(ns),
            _ => None,
        }
    }
}

/// Opaque token identifying one artifact-bound candidate in a [`CandidateMenu`].
///
/// Consumers never inspect compiler internals (recipes, profiles, or schedule
/// knobs); they pass this token back to `prepare_selected(token)` to bind the
/// exact chosen executable artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct CandidateToken {
    id: u64,
    artifact_digest: [u8; 32],
}

impl CandidateToken {
    /// Construct an opaque token binding a menu-local `id` to an immutable
    /// content-addressed `artifact_digest`.
    pub const fn new(id: u64, artifact_digest: [u8; 32]) -> Self {
        Self {
            id,
            artifact_digest,
        }
    }

    pub const fn id(&self) -> u64 {
        self.id
    }

    pub const fn artifact_digest(&self) -> [u8; 32] {
        self.artifact_digest
    }
}

/// Opaque consumer-facing summary of one compiled candidate in a [`CandidateMenu`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CandidateSummary {
    pub token: CandidateToken,
    /// Human-readable diagnostic label (never parsed for control flow).
    pub label: String,
    /// Per-observable error evidence (sorted by [`ObservableTarget`]).
    pub errors: BTreeMap<ObservableTarget, MeasuredErrorSummary>,
    /// Execution cost (`MeasuredNs` or `RooflineProxyNs`).
    pub cost: CandidateCost,
    /// Statically known global scratch workspace arena bytes for this candidate,
    /// or `None` when workspace size depends on an unbound symbolic dimension,
    /// parameter, element, or device property.
    pub workspace_bytes: Option<u64>,
    /// Maximum per-launch dynamic shared / threadgroup memory bytes for this
    /// candidate (tracked separately from global `workspace_bytes`).
    #[serde(default)]
    pub dynamic_smem_bytes: u64,
    /// Whether this candidate satisfies the requested [`PrecisionContract`].
    pub satisfies_contract: bool,
}

impl CandidateSummary {
    /// Authoritatively compute whether this candidate's recorded per-observable
    /// errors satisfy `contract` under `provenance` (fail-closed on empty errors).
    pub fn evaluate_contract(
        &self,
        contract: &PrecisionContract,
        provenance: &DeclaredProvenance,
    ) -> bool {
        !self.errors.is_empty()
            && self
                .errors
                .iter()
                .all(|(target, err)| contract.satisfies_error(target, provenance, err))
    }

    /// Returns `true` iff `self` **established-dominates** `other`:
    /// - Both candidates have empirically established `MeasuredNs` cost and
    ///   `self.cost <= other.cost`
    /// - Both candidates have statically known `workspace_bytes` (`Some(a)` and
    ///   `Some(b)`) and `a <= b` (`None`/unknown is incomparable with `Some(n)`
    ///   and with another `None` so an unknown-workspace candidate never prunes
    ///   or gets pruned before memory grants are checked)
    /// - `self.dynamic_smem_bytes <= other.dynamic_smem_bytes`
    /// - Both candidates cover the same observable ports, every port on both
    ///   candidates has an established error (`Exact` or `Measured` with hard
    ///   invariants intact), and `self` is `<=` `other` on EVERY observable port
    /// - At least one axis (cost, workspace, dynamic smem, or some observable
    ///   port's error) is strictly better, or all axes are equal and
    ///   `self.token.id() < other.token.id()`.
    ///
    /// Never prunes an unmeasured candidate (`Bounded` error or `RooflineProxyNs`
    /// cost), preserves incomparable crossed per-port error vectors, and
    /// preserves lower-workspace / lower-smem candidates so a faster high-scratch
    /// candidate never deletes a legal low-scratch candidate before memory
    /// grants are checked.
    pub fn established_dominates(&self, other: &Self) -> bool {
        let (Some(a_cost), Some(b_cost)) = (self.cost.measured_ns(), other.cost.measured_ns())
        else {
            return false;
        };
        if a_cost > b_cost {
            return false;
        }
        let mut strictly_better = a_cost < b_cost;

        match (self.workspace_bytes, other.workspace_bytes) {
            (Some(a_ws), Some(b_ws)) => {
                if a_ws > b_ws {
                    return false;
                }
                if a_ws < b_ws {
                    strictly_better = true;
                }
            }
            (None, _) | (_, None) => return false,
        }

        if self.dynamic_smem_bytes > other.dynamic_smem_bytes {
            return false;
        }
        if self.dynamic_smem_bytes < other.dynamic_smem_bytes {
            strictly_better = true;
        }

        if self.errors.len() != other.errors.len() {
            return false;
        }
        for (port, b_err) in &other.errors {
            let Some(a_err) = self.errors.get(port) else {
                return false;
            };
            let (Some(a_rms), Some(b_rms)) = (
                a_err.established_relative_rms(),
                b_err.established_relative_rms(),
            ) else {
                return false;
            };
            // Semantic Exact strictly beats empirical Measured even at 0.0 RMS.
            match (a_err, b_err) {
                (MeasuredErrorSummary::Exact, MeasuredErrorSummary::Measured { .. }) => {
                    strictly_better = true;
                }
                (MeasuredErrorSummary::Measured { .. }, MeasuredErrorSummary::Exact) => {
                    return false;
                }
                _ => {
                    if a_rms > b_rms {
                        return false;
                    }
                    if a_rms < b_rms {
                        strictly_better = true;
                    }
                }
            }
        }
        strictly_better || self.token.id() < other.token.id()
    }
}

/// Resource constraints applied **before** ranking candidates in a
/// [`CandidateMenu`].
///
/// Filtering by hardware / memory-grant limits before ranking ensures an
/// over-budget faster candidate never blocks selection of a legal slower
/// candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SelectionConstraints {
    /// Maximum allowed global scratch workspace arena bytes (`None` = unconstrained).
    /// When set, candidates with `workspace_bytes == None` (unknown/symbolic) or
    /// `Some(n)` with `n > max` are rejected (fail-closed).
    pub max_workspace_bytes: Option<u64>,
    /// Maximum allowed per-launch dynamic shared / threadgroup memory bytes
    /// (`None` = unconstrained).
    pub max_dynamic_smem_bytes: Option<u64>,
}

impl SelectionConstraints {
    /// Unconstrained selection (no workspace or dynamic SMEM ceiling).
    pub const UNCONSTRAINED: Self = Self {
        max_workspace_bytes: None,
        max_dynamic_smem_bytes: None,
    };

    /// Returns `true` iff `candidate` satisfies all configured resource bounds.
    pub fn permits(&self, candidate: &CandidateSummary) -> bool {
        if let Some(max_ws) = self.max_workspace_bytes {
            match candidate.workspace_bytes {
                Some(ws) if ws <= max_ws => {}
                _ => return false,
            }
        }
        if let Some(max_smem) = self.max_dynamic_smem_bytes {
            if candidate.dynamic_smem_bytes > max_smem {
                return false;
            }
        }
        true
    }
}

/// Opaque menu of artifact-bound candidates returned by `candidates(...)`,
/// ordered by `cost.ordering_ns()` and pruned strictly by established dominance.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CandidateMenu {
    pub contract: PrecisionContract,
    pub provenance: DeclaredProvenance,
    pub candidates: Vec<CandidateSummary>,
}

impl CandidateMenu {
    /// Apply established-only dominance pruning and deterministic cost ordering.
    ///
    /// Candidate B is pruned ONLY if another candidate A is established-better-or-equal
    /// on measured cost, statically known global workspace bytes, dynamic shared
    /// memory bytes, AND every observable port's established error (with at least
    /// one strict improvement or deterministic tie-break). Unmeasured candidates
    /// (`Bounded` / `RooflineProxyNs`), unknown-workspace candidates (`None`), and
    /// incomparable crossed per-port error or resource vectors are NEVER pruned.
    pub fn prune_established_dominated(mut candidates: Vec<CandidateSummary>) -> Vec<CandidateSummary> {
        let mut kept = Vec::with_capacity(candidates.len());
        for (i, cand) in candidates.iter().enumerate() {
            let dominated = candidates
                .iter()
                .enumerate()
                .any(|(j, other)| i != j && other.established_dominates(cand));
            if !dominated {
                kept.push(cand.clone());
            }
        }
        candidates = kept;
        candidates.sort_by(|a, b| {
            a.cost
                .ordering_ns()
                .total_cmp(&b.cost.ordering_ns())
                .then_with(|| a.token.id().cmp(&b.token.id()))
        });
        candidates
    }

    /// Build a [`CandidateMenu`] with authoritative `satisfies_contract`
    /// evaluation from `(contract, provenance, errors)` and established-only
    /// dominance pruning applied.
    pub fn new(
        contract: PrecisionContract,
        provenance: DeclaredProvenance,
        mut candidates: Vec<CandidateSummary>,
    ) -> Self {
        for cand in &mut candidates {
            cand.satisfies_contract = cand.evaluate_contract(&contract, &provenance);
        }
        Self {
            contract,
            provenance,
            candidates: Self::prune_established_dominated(candidates),
        }
    }

    /// Fastest candidate in the menu that satisfies `self.contract` and
    /// `constraints`, filtering by `constraints` **before** ranking by cost.
    pub fn select_fastest(&self, constraints: &SelectionConstraints) -> Option<&CandidateSummary> {
        self.candidates
            .iter()
            .filter(|c| {
                c.satisfies_contract
                    && c.evaluate_contract(&self.contract, &self.provenance)
                    && constraints.permits(c)
            })
            .min_by(|a, b| {
                a.cost
                    .ordering_ns()
                    .total_cmp(&b.cost.ordering_ns())
                    .then_with(|| a.token.id().cmp(&b.token.id()))
            })
    }

    /// Fastest candidate in the menu that satisfies `self.contract` (unconstrained).
    pub fn fastest_admitted(&self) -> Option<&CandidateSummary> {
        self.select_fastest(&SelectionConstraints::UNCONSTRAINED)
    }

    pub fn len(&self) -> usize {
        self.candidates.len()
    }

    pub fn is_empty(&self) -> bool {
        self.candidates.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, CandidateSummary> {
        self.candidates.iter()
    }
}

#[cfg(test)]
mod serialization_tests {
    use super::*;
    #[test]
    fn policy_round_trip_preserves_all_limits_and_subjects() {
        let mut policy = PrecisionPolicy::bounded(Tolerance {
            absolute: Limit::new(1e-5).unwrap(),
            relative: Limit::new(1e-4).unwrap(),
            relative_floor: Limit::new(0.25).unwrap(),
            ulps: Some(7),
        });
        if let PrecisionPolicy::Bounded {
            outputs, inputs, ..
        } = &mut policy
        {
            outputs.insert("i4".into(), Tolerance::EXACT);
            inputs.insert("i0".into(), InputRange::new(-2., 4.).unwrap());
        }
        let bytes = postcard::to_allocvec(&policy).unwrap();
        assert_eq!(
            postcard::from_bytes::<PrecisionPolicy>(&bytes).unwrap(),
            policy
        );
    }
    #[test]
    fn decoding_rejects_invalid_limits_and_ranges() {
        for value in [-1., f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let bytes = postcard::to_allocvec(&value).unwrap();
            assert!(postcard::from_bytes::<Limit>(&bytes).is_err());
        }
        let invalid = InputRange {
            minimum: Finite::new(2.).unwrap(),
            maximum: Finite::new(1.).unwrap(),
        };
        assert!(
            postcard::from_bytes::<InputRange>(&postcard::to_allocvec(&invalid).unwrap()).is_err()
        );
        assert_eq!(Limit::new(-0.).unwrap(), Limit::ZERO);
    }

    #[test]
    fn fidelity_margin_default_uses_canonical_constants() {
        let fm = FidelityMargin::default();
        assert_eq!(fm.margin_bits.get(), MARGIN_BITS_F64);
        assert_eq!(fm.floor_rms.get(), BF16_ROUNDING_RMS_F64);
        assert_eq!(fm.margin_bits.get(), 1.85);
        assert_eq!(fm.floor_rms.get(), 1.660e-3);
        let contract = PrecisionContract::default_fidelity_margin();
        assert_eq!(contract, PrecisionContract::from_fidelity_margin(fm));
        assert!(!contract.is_exact());
        assert!(contract.allows_lossy_narrowing());
        assert!(contract.allows_i8_activation_quant());
        assert!(PrecisionContract::Exact.is_exact());
        assert!(!PrecisionContract::Exact.allows_lossy_narrowing());
        assert!(!PrecisionContract::Exact.allows_i8_activation_quant());
    }

    #[test]
    fn precision_policy_allows_i8_activation_quant_gates_exact_and_strict() {
        assert!(!PrecisionPolicy::Exact.allows_i8_activation_quant());
        assert!(PrecisionPolicy::Unconstrained.allows_i8_activation_quant());

        let bounded_exact = PrecisionPolicy::bounded(Tolerance::EXACT);
        assert!(!bounded_exact.allows_i8_activation_quant());

        let ulp_only_strict = PrecisionPolicy::bounded(Tolerance {
            absolute: Limit::ZERO,
            relative: Limit::ZERO,
            relative_floor: Limit::ZERO,
            ulps: Some(2),
        });
        assert!(!ulp_only_strict.allows_i8_activation_quant());

        let quantized_inference = PrecisionPolicy::bounded(Tolerance {
            absolute: Limit::new(1e-3).unwrap(),
            relative: Limit::new(2e-2).unwrap(),
            relative_floor: Limit::new(1e-3).unwrap(),
            ulps: None,
        });
        assert!(quantized_inference.allows_i8_activation_quant());

        let mut mixed_exact_output = quantized_inference.clone();
        if let PrecisionPolicy::Bounded { outputs, .. } = &mut mixed_exact_output {
            outputs.insert("state".into(), Tolerance::EXACT);
        }
        assert!(
            !mixed_exact_output.allows_i8_activation_quant(),
            "exact per-output tolerance must veto lossy i8 activation quantization"
        );

        // Astra mcsgv5 (2): PrecisionContract::allows_i8_activation_quant and
        // allows_i8_activation_quant_for must enforce the same invariant: a loose
        // default + an Exact output/state observable (or aliased state) must veto
        // lossy i8 activation quantization.
        let loose_default = PrecisionBound::fidelity_margin_default();
        let result0 = ObservableTarget::result(0);
        let state0 = ObservableTarget::MutableParam(0);
        let mixed_contract = PrecisionContract::try_per_observable(
            loose_default,
            vec![(state0.clone(), vec![PrecisionBound::Exact])],
        )
        .unwrap();
        assert!(
            !mixed_contract.allows_i8_activation_quant(),
            "loose default + Exact state observable must veto i8 activation quant"
        );
        let mut prov = DeclaredProvenance::default();
        prov.add_alias_group(vec![result0.clone(), state0.clone()]);
        assert!(
            !mixed_contract.allows_i8_activation_quant_for(&[result0.clone()], &prov),
            "aliased Exact mutable state must veto i8 activation quant on return view"
        );
        let unaliased_prov = DeclaredProvenance::default();
        assert!(
            mixed_contract.allows_i8_activation_quant_for(&[result0.clone()], &unaliased_prov),
            "unaffected unaliased loose return view may admit i8 activation quant"
        );
        assert!(
            !mixed_contract.allows_i8_activation_quant_for(&[result0, state0], &unaliased_prov),
            "affected Exact state target must veto i8 activation quant"
        );
    }

    #[test]
    fn aliased_byte_intersection_exact_wins_over_approximate_return_view() {
        let result0 = ObservableTarget::result(0);
        let state0 = ObservableTarget::MutableParam(0);
        let mut prov = DeclaredProvenance::default();
        prov.add_alias_group(vec![result0.clone(), state0.clone()]);

        // Result view is approximate, mutable state is Exact: intersection MUST
        // require Exact on shared bytes.
        let contract = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            vec![(state0.clone(), vec![PrecisionBound::Exact])],
        )
        .unwrap();
        let approx_err = MeasuredErrorSummary::Measured {
            relative_rms: 1e-4,
            max_abs: 1e-4,
            exact_invariants_hold: true,
        };
        assert!(
            !contract.satisfies_error(&result0, &prov, &approx_err),
            "approximate error on aliased result view must be rejected when aliased mutable state is Exact"
        );
        assert!(contract.satisfies_error(&result0, &prov, &MeasuredErrorSummary::Exact));
    }

    #[test]
    fn per_output_weight_provenance_isolates_disconnected_coarse_branch() {
        let coarse_port = ObservableTarget::result(0);
        let fine_port = ObservableTarget::result(1);
        let mut prov = DeclaredProvenance::default();
        // Port 0 uses coarse 4-bit weights (b_w = 0.05 -> allowance ≈ 6.2%);
        // Port 1 has no coarse weight (uses BF16 floor -> allowance ≈ 1.13%).
        prov.set_weight_noise(coarse_port.clone(), Finite::new(0.05).unwrap());

        let contract = PrecisionContract::default_fidelity_margin();
        let err_3pct = MeasuredErrorSummary::Measured {
            relative_rms: 0.03,
            max_abs: 0.03,
            exact_invariants_hold: true,
        };
        assert!(contract.satisfies_error(&coarse_port, &prov, &err_3pct));
        assert!(
            !contract.satisfies_error(&fine_port, &prov, &err_3pct),
            "coarse weight provenance on port 0 must never loosen port 1's allowance"
        );
    }

    #[test]
    fn conjunctive_bounds_require_all_bounds_to_hold() {
        let port = ObservableTarget::result(0);
        let prov = DeclaredProvenance::default();
        let contract = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            vec![(
                port.clone(),
                vec![
                    PrecisionBound::fidelity_margin_default(),
                    PrecisionBound::relative_rms(1e-3).unwrap(),
                ],
            )],
        )
        .unwrap();
        // 5e-3 passes FidelityMargin (1.13% floor) but fails RelativeRms(1e-3).
        let err_5e3 = MeasuredErrorSummary::Measured {
            relative_rms: 5e-3,
            max_abs: 5e-3,
            exact_invariants_hold: true,
        };
        assert!(!contract.satisfies_error(&port, &prov, &err_5e3));
        let err_5e4 = MeasuredErrorSummary::Measured {
            relative_rms: 5e-4,
            max_abs: 5e-4,
            exact_invariants_hold: true,
        };
        assert!(contract.satisfies_error(&port, &prov, &err_5e4));
    }

    #[test]
    fn established_only_dominance_pruning_preserves_unmeasured_and_crossed_vectors() {
        let p0 = ObservableTarget::result(0);
        let p1 = ObservableTarget::result(1);
        let tok = |id: u64| CandidateToken::new(id, [id as u8; 32]);

        // A: measured 10ns, port0=0.001, port1=0.001
        let a = CandidateSummary {
            token: tok(1),
            label: "a-measured-fast".into(),
            errors: BTreeMap::from([
                (
                    p0.clone(),
                    MeasuredErrorSummary::Measured {
                        relative_rms: 1e-3,
                        max_abs: 1e-3,
                        exact_invariants_hold: true,
                    },
                ),
                (
                    p1.clone(),
                    MeasuredErrorSummary::Measured {
                        relative_rms: 1e-3,
                        max_abs: 1e-3,
                        exact_invariants_hold: true,
                    },
                ),
            ]),
            cost: CandidateCost::MeasuredNs(10.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        // B: measured 15ns, port0=0.002, port1=0.002 -> strictly dominated by A!
        let b_dominated = CandidateSummary {
            token: tok(2),
            label: "b-dominated".into(),
            errors: BTreeMap::from([
                (
                    p0.clone(),
                    MeasuredErrorSummary::Measured {
                        relative_rms: 2e-3,
                        max_abs: 2e-3,
                        exact_invariants_hold: true,
                    },
                ),
                (
                    p1.clone(),
                    MeasuredErrorSummary::Measured {
                        relative_rms: 2e-3,
                        max_abs: 2e-3,
                        exact_invariants_hold: true,
                    },
                ),
            ]),
            cost: CandidateCost::MeasuredNs(15.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        // C: measured 12ns, crossed error vector (port0=0.0005 < A, port1=0.002 > A) -> MUST BE KEPT!
        let c_crossed = CandidateSummary {
            token: tok(3),
            label: "c-crossed".into(),
            errors: BTreeMap::from([
                (
                    p0.clone(),
                    MeasuredErrorSummary::Measured {
                        relative_rms: 5e-4,
                        max_abs: 5e-4,
                        exact_invariants_hold: true,
                    },
                ),
                (
                    p1.clone(),
                    MeasuredErrorSummary::Measured {
                        relative_rms: 2e-3,
                        max_abs: 2e-3,
                        exact_invariants_hold: true,
                    },
                ),
            ]),
            cost: CandidateCost::MeasuredNs(12.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        // D: unmeasured proxy cost + Unmeasured error -> MUST NEVER BE PRUNED!
        let d_unmeasured = CandidateSummary {
            token: tok(4),
            label: "d-unmeasured".into(),
            errors: BTreeMap::from([
                (p0.clone(), MeasuredErrorSummary::Unmeasured),
                (p1.clone(), MeasuredErrorSummary::Unmeasured),
            ]),
            cost: CandidateCost::RooflineProxyNs(11.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: false,
        };

        let menu = CandidateMenu::new(
            PrecisionContract::default_fidelity_margin(),
            DeclaredProvenance::default(),
            vec![a, b_dominated, c_crossed, d_unmeasured],
        );
        let ids: Vec<u64> = menu.candidates.iter().map(|c| c.token.id()).collect();
        assert_eq!(
            ids,
            vec![1, 4, 3],
            "B must be pruned; A, C (crossed), and D (unmeasured) must survive in cost order"
        );
    }

    #[test]
    fn unmeasured_never_satisfies_any_bound_and_is_never_pruned() {
        let port = ObservableTarget::result(0);
        let mut prov = DeclaredProvenance::default();
        prov.set_weight_noise(port.clone(), Finite::new(0.25).unwrap());

        assert!(!MeasuredErrorSummary::Unmeasured.is_established());
        assert_eq!(
            MeasuredErrorSummary::Unmeasured.established_relative_rms(),
            None
        );

        for bound in [
            PrecisionBound::Exact,
            PrecisionBound::fidelity_margin_default(),
            PrecisionBound::relative_rms(0.5).unwrap(),
            PrecisionBound::relative_rms(1e6).unwrap(),
        ] {
            assert!(
                !bound.satisfied_by(Some(0.25), &MeasuredErrorSummary::Unmeasured),
                "Unmeasured must never satisfy {bound:?}"
            );
            assert!(
                !bound.satisfied_by(None, &MeasuredErrorSummary::Unmeasured),
                "Unmeasured must never satisfy {bound:?}"
            );
        }

        for contract in [
            PrecisionContract::Exact,
            PrecisionContract::default_fidelity_margin(),
            PrecisionContract::relative_rms(1.0).unwrap(),
        ] {
            assert!(
                !contract.satisfies_error(&port, &prov, &MeasuredErrorSummary::Unmeasured),
                "Unmeasured must never satisfy contract {contract:?}"
            );
        }

        // Even with a faster Exact candidate at MeasuredNs, an Unmeasured candidate
        // must never be pruned by dominance.
        let exact = CandidateSummary {
            token: CandidateToken::new(1, [1; 32]),
            label: "exact".into(),
            errors: BTreeMap::from([(port.clone(), MeasuredErrorSummary::Exact)]),
            cost: CandidateCost::MeasuredNs(5.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        let unmeasured = CandidateSummary {
            token: CandidateToken::new(2, [2; 32]),
            label: "unmeasured-lossy".into(),
            errors: BTreeMap::from([(port, MeasuredErrorSummary::Unmeasured)]),
            cost: CandidateCost::MeasuredNs(100.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: false,
        };
        assert!(!exact.established_dominates(&unmeasured));
        assert!(!unmeasured.established_dominates(&exact));
        let menu = CandidateMenu::new(
            PrecisionContract::default_fidelity_margin(),
            prov,
            vec![exact, unmeasured],
        );
        assert_eq!(menu.len(), 2);
        assert_eq!(menu.fastest_admitted().map(|c| c.token.id()), Some(1));
    }

    #[test]
    fn empirical_observation_never_mints_exact_and_fails_closed_on_zero_samples() {
        let port = ObservableTarget::result(0);
        let prov = DeclaredProvenance::default();

        let zero_err = EmpiricalErrorObservation {
            relative_rms: 0.0,
            max_abs: 0.0,
            sample_count: 1024,
            exact_invariants_hold: true,
        }
        .into_measured_summary();
        assert!(matches!(
            zero_err,
            MeasuredErrorSummary::Measured {
                exact_invariants_hold: true,
                ..
            }
        ));
        assert!(
            !PrecisionContract::Exact.satisfies_error(&port, &prov, &zero_err),
            "empirical 0.0 RMS observation must never satisfy PrecisionContract::Exact"
        );
        assert!(PrecisionContract::default_fidelity_margin().satisfies_error(
            &port,
            &prov,
            &zero_err
        ));

        // Witness: finite 0.0 measured error MUST STILL fail closed when the qualifier
        // reports `exact_invariants_hold: false` (e.g. altered unwritten row or NaN payload).
        let violated_invariants = EmpiricalErrorObservation {
            relative_rms: 0.0,
            max_abs: 0.0,
            sample_count: 1024,
            exact_invariants_hold: false,
        }
        .into_measured_summary();
        assert!(matches!(
            violated_invariants,
            MeasuredErrorSummary::Measured {
                exact_invariants_hold: false,
                ..
            }
        ));
        assert_eq!(violated_invariants.established_relative_rms(), None);
        assert!(
            !PrecisionContract::default_fidelity_margin().satisfies_error(
                &port,
                &prov,
                &violated_invariants
            ),
            "finite 0.0 error with exact_invariants_hold=false must fail closed"
        );

        for invalid in [
            EmpiricalErrorObservation {
                relative_rms: 0.0,
                max_abs: 0.0,
                sample_count: 0,
                exact_invariants_hold: true,
            },
            EmpiricalErrorObservation {
                relative_rms: f32::NAN,
                max_abs: 0.0,
                sample_count: 16,
                exact_invariants_hold: true,
            },
            EmpiricalErrorObservation {
                relative_rms: -1e-4,
                max_abs: 0.0,
                sample_count: 16,
                exact_invariants_hold: true,
            },
            EmpiricalErrorObservation {
                relative_rms: 0.0,
                max_abs: 0.0,
                sample_count: 16,
                exact_invariants_hold: false,
            },
        ] {
            let summary = invalid.into_measured_summary();
            assert!(
                !PrecisionContract::default_fidelity_margin().satisfies_error(
                    &port, &prov, &summary
                ),
                "invalid empirical observation {invalid:?} must fail closed"
            );
        }
    }

    #[test]
    fn established_dominates_preserves_low_scratch_and_filters_constraints_first() {
        let port = ObservableTarget::result(0);
        let prov = DeclaredProvenance::default();
        let tok = |id: u64| CandidateToken::new(id, [id as u8; 32]);
        let exact_err = BTreeMap::from([(port.clone(), MeasuredErrorSummary::Exact)]);

        // Fast high-scratch candidate: 9 us, 96 MiB workspace.
        let fast_big_ws = CandidateSummary {
            token: tok(1),
            label: "fast-96mib".into(),
            errors: exact_err.clone(),
            cost: CandidateCost::MeasuredNs(9_000.0),
            workspace_bytes: Some(96 * 1024 * 1024),
            dynamic_smem_bytes: 16 * 1024,
            satisfies_contract: true,
        };
        // Legal low-scratch candidate: 10 us, 8 MiB workspace.
        let slow_small_ws = CandidateSummary {
            token: tok(2),
            label: "slow-8mib".into(),
            errors: exact_err.clone(),
            cost: CandidateCost::MeasuredNs(10_000.0),
            workspace_bytes: Some(8 * 1024 * 1024),
            dynamic_smem_bytes: 16 * 1024,
            satisfies_contract: true,
        };
        // Unknown-workspace candidate: 11 us, None workspace -> incomparable!
        let unknown_ws = CandidateSummary {
            token: tok(3),
            label: "unknown-ws".into(),
            errors: exact_err.clone(),
            cost: CandidateCost::MeasuredNs(11_000.0),
            workspace_bytes: None,
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        // Lower dynamic SMEM candidate: 10.5 us, 96 MiB workspace, 4 KiB smem -> not dominated by fast_big_ws!
        let low_smem = CandidateSummary {
            token: tok(4),
            label: "low-smem".into(),
            errors: exact_err.clone(),
            cost: CandidateCost::MeasuredNs(10_500.0),
            workspace_bytes: Some(96 * 1024 * 1024),
            dynamic_smem_bytes: 4 * 1024,
            satisfies_contract: true,
        };
        // Strictly dominated: 12 us, 128 MiB workspace, 32 KiB smem -> dominated by both 1 and 2!
        let dominated = CandidateSummary {
            token: tok(5),
            label: "strictly-dominated".into(),
            errors: exact_err,
            cost: CandidateCost::MeasuredNs(12_000.0),
            workspace_bytes: Some(128 * 1024 * 1024),
            dynamic_smem_bytes: 32 * 1024,
            satisfies_contract: true,
        };

        assert!(!fast_big_ws.established_dominates(&slow_small_ws));
        assert!(!slow_small_ws.established_dominates(&fast_big_ws));
        assert!(!fast_big_ws.established_dominates(&unknown_ws));
        assert!(!unknown_ws.established_dominates(&fast_big_ws));
        assert!(!fast_big_ws.established_dominates(&low_smem));
        assert!(fast_big_ws.established_dominates(&dominated));

        let menu = CandidateMenu::new(
            PrecisionContract::Exact,
            prov,
            vec![fast_big_ws, slow_small_ws, unknown_ws, low_smem, dominated],
        );
        let ids: Vec<u64> = menu.candidates.iter().map(|c| c.token.id()).collect();
        assert_eq!(ids, vec![1, 2, 4, 3]);

        // Unconstrained selects fastest (token 1, 9 us / 96 MiB).
        assert_eq!(menu.fastest_admitted().map(|c| c.token.id()), Some(1));

        // 16 MiB workspace grant filters BEFORE ranking -> selects token 2 (10 us / 8 MiB)
        // and rejects token 3 (unknown/None workspace).
        let ws_grant = SelectionConstraints {
            max_workspace_bytes: Some(16 * 1024 * 1024),
            max_dynamic_smem_bytes: None,
        };
        assert_eq!(
            menu.select_fastest(&ws_grant).map(|c| c.token.id()),
            Some(2)
        );

        // 8 KiB dynamic SMEM limit filters BEFORE ranking -> selects token 4 (4 KiB smem)
        // over token 1/2 (16 KiB smem).
        let smem_limit = SelectionConstraints {
            max_workspace_bytes: None,
            max_dynamic_smem_bytes: Some(8 * 1024),
        };
        assert_eq!(
            menu.select_fastest(&smem_limit).map(|c| c.token.id()),
            Some(4)
        );

        // 1 MiB workspace grant rejects all (including unknown_ws).
        let tiny_ws = SelectionConstraints {
            max_workspace_bytes: Some(1024 * 1024),
            max_dynamic_smem_bytes: None,
        };
        assert_eq!(menu.select_fastest(&tiny_ws), None);
    }

    #[test]
    fn per_observable_empty_bounds_and_non_finite_bounds_are_unrepresentable() {
        let port = ObservableTarget::result(0);
        // P0-1: empty per-observable bound list must be rejected (no vacuous pass).
        assert!(NonEmptyBounds::new(vec![]).is_err());
        assert!(PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            vec![(port.clone(), vec![])],
        )
        .is_err());
        // Serde deserialization must also reject an empty bound list.
        let empty_vec_bytes = postcard::to_allocvec(&Vec::<PrecisionBound>::new()).unwrap();
        assert!(postcard::from_bytes::<NonEmptyBounds>(&empty_vec_bytes).is_err());

        // P0-1: non-finite / negative bounds must be rejected by constructors & serde.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-3] {
            assert!(PrecisionBound::relative_rms(bad).is_err());
            assert!(PrecisionContract::relative_rms(bad).is_err());
            assert!(FidelityMargin::new(1.85, bad).is_err());
            assert!(PrecisionContract::fidelity_margin(1.85, bad).is_err());
        }
        for bad_margin in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(FidelityMargin::new(bad_margin, 1e-3).is_err());
            assert!(PrecisionContract::fidelity_margin(bad_margin, 1e-3).is_err());
        }
    }

    #[test]
    fn candidate_menu_recomputes_satisfies_contract_authoritatively() {
        let p0 = ObservableTarget::result(0);
        let state0 = ObservableTarget::MutableParam(0);
        let mut prov = DeclaredProvenance::default();
        prov.add_alias_group(vec![p0.clone(), state0.clone()]);

        let contract = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            vec![(state0, vec![PrecisionBound::Exact])],
        )
        .unwrap();

        let tok = |id: u64| CandidateToken::new(id, [id as u8; 32]);
        // Caller forges satisfies_contract = true on Unmeasured, empty errors, and
        // approximate-error-on-aliased-Exact; CandidateMenu::new must recompute all to false.
        let forged_unmeasured = CandidateSummary {
            token: tok(1),
            label: "forged-unmeasured".into(),
            errors: BTreeMap::from([(p0.clone(), MeasuredErrorSummary::Unmeasured)]),
            cost: CandidateCost::MeasuredNs(1.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        let forged_empty = CandidateSummary {
            token: tok(2),
            label: "forged-empty".into(),
            errors: BTreeMap::new(),
            cost: CandidateCost::MeasuredNs(2.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        let forged_aliased_approx = CandidateSummary {
            token: tok(3),
            label: "forged-aliased-approx".into(),
            errors: BTreeMap::from([(
                p0.clone(),
                MeasuredErrorSummary::Measured {
                    relative_rms: 1e-5,
                    max_abs: 1e-5,
                    exact_invariants_hold: true,
                },
            )]),
            cost: CandidateCost::MeasuredNs(3.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        // Caller passes satisfies_contract = false on a truly Exact candidate;
        // CandidateMenu::new must recompute it to true.
        let understated_exact = CandidateSummary {
            token: tok(4),
            label: "understated-exact".into(),
            errors: BTreeMap::from([(p0, MeasuredErrorSummary::Exact)]),
            cost: CandidateCost::MeasuredNs(10.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: false,
        };

        let menu = CandidateMenu::new(
            contract,
            prov,
            vec![
                forged_unmeasured,
                forged_empty,
                forged_aliased_approx,
                understated_exact,
            ],
        );
        for c in &menu.candidates {
            if c.token.id() == 4 {
                assert!(c.satisfies_contract, "Exact candidate must be admitted");
            } else {
                assert!(
                    !c.satisfies_contract,
                    "forged candidate {} must fail closed",
                    c.token.id()
                );
            }
        }
        assert_eq!(menu.fastest_admitted().map(|c| c.token.id()), Some(4));
    }

    #[test]
    fn to_precision_contract_never_corrupts_absolute_unconstrained_or_named_outputs() {
        // 1. Unconstrained must NOT silently become FidelityMargin(1.85).
        assert_eq!(
            PrecisionPolicy::Unconstrained.to_precision_contract(),
            Err(PrecisionPolicyConversionError::UnconstrainedHasNoFiniteContract)
        );
        assert!(PrecisionPolicy::Unconstrained.allows_i8_activation_quant());

        // 2. Absolute-only tolerance must NOT silently become RelativeRms(t.absolute).
        let abs_limit = Limit::new(1e-3).unwrap();
        let abs_only = PrecisionPolicy::bounded(Tolerance {
            absolute: abs_limit,
            relative: Limit::ZERO,
            relative_floor: Limit::ZERO,
            ulps: None,
        });
        assert_eq!(
            abs_only.to_precision_contract(),
            Err(PrecisionPolicyConversionError::AbsoluteToleranceUnsupported {
                absolute: abs_limit,
            })
        );
        assert!(!abs_only.allows_i8_activation_quant());

        // 3. Named outputs must NOT be zipped alphabetically into ResultLeaf([0]), ResultLeaf([1]).
        let mut policy = PrecisionPolicy::bounded(Tolerance {
            absolute: Limit::ZERO,
            relative: Limit::new(1e-2).unwrap(),
            relative_floor: Limit::ZERO,
            ulps: None,
        });
        if let PrecisionPolicy::Bounded { outputs, .. } = &mut policy {
            outputs.insert("zeta".into(), Tolerance::EXACT);
            outputs.insert(
                "alpha".into(),
                Tolerance {
                    absolute: Limit::ZERO,
                    relative: Limit::new(1e-4).unwrap(),
                    relative_floor: Limit::ZERO,
                    ulps: None,
                },
            );
        }
        assert_eq!(
            policy.to_precision_contract(),
            Err(PrecisionPolicyConversionError::UnmappedOutputName {
                name: "alpha".into(),
            })
        );

        let mut mapping = BTreeMap::new();
        mapping.insert("zeta".into(), ObservableTarget::result(0));
        mapping.insert("alpha".into(), ObservableTarget::MutableParam(3));
        let contract = policy.to_precision_contract_with_outputs(&mapping).unwrap();
        let expected = PrecisionContract::try_per_observable(
            PrecisionBound::relative_rms(1e-2).unwrap(),
            vec![
                (ObservableTarget::result(0), vec![PrecisionBound::Exact]),
                (
                    ObservableTarget::MutableParam(3),
                    vec![PrecisionBound::relative_rms(1e-4).unwrap()],
                ),
            ],
        )
        .unwrap();
        assert_eq!(contract, expected);
    }
}
