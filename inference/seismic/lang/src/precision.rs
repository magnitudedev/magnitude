//! Caller-owned numerical policy types. Compiler assessment, transfer,
//! numerical analysis and comparison belong outside the language crate.

use num_bigint::{BigInt, BigUint, Sign};
use num_traits::Zero;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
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
    /// Preserve the complete NaN encoding, including sign and payload.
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
    /// An elementwise relative envelope cannot be enforced by pooled RMS.
    ElementwiseRelativeUnsupported { relative: Limit },
    /// Contract admission cannot express a relaxation of special-value rules.
    SpecialPolicyUnsupported,
    /// A contract alone cannot establish the domain of a conditional policy.
    InputRangesUnsupported,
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
            Self::ElementwiseRelativeUnsupported { relative } => write!(
                f,
                "elementwise relative tolerance ({}) cannot be represented as relative RMS",
                relative.get()
            ),
            Self::SpecialPolicyUnsupported => {
                write!(f, "a relaxed special-value policy requires elementwise comparison")
            }
            Self::InputRangesUnsupported => {
                write!(f, "input ranges require an independently checked domain")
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

    // A pointwise policy can be discharged by the current contract vocabulary
    // only when every subject requires exact bits. Even a pure relative limit
    // is pointwise: another element can dilute its error in a pooled norm.
    fn require_exact(&self) -> Result<(), PrecisionPolicyConversionError> {
        use PrecisionPolicyConversionError as Error;
        let (default, outputs, specials, inputs) = match self {
            Self::Exact => return Ok(()),
            Self::Unconstrained => return Err(Error::UnconstrainedHasNoFiniteContract),
            Self::Bounded { default, outputs, specials, inputs } => {
                (default, outputs, specials, inputs)
            }
        };
        if !inputs.is_empty() {
            return Err(Error::InputRangesUnsupported);
        }
        if *specials != SpecialPolicy::PRESERVE {
            return Err(Error::SpecialPolicyUnsupported);
        }
        for tolerance in std::iter::once(default).chain(outputs.values()) {
            if tolerance.relative != Limit::ZERO {
                return Err(Error::ElementwiseRelativeUnsupported { relative: tolerance.relative });
            }
            if tolerance.absolute != Limit::ZERO {
                return Err(Error::AbsoluteToleranceUnsupported { absolute: tolerance.absolute });
            }
            if let Some(ulps) = tolerance.ulps.filter(|&u| u > 0) {
                return Err(Error::UlpToleranceUnsupported { ulps });
            }
        }
        Ok(())
    }

    /// Whether the policy declares exact comparisons for every subject, without
    /// any input preconditions. The caller still has to validate subject names.
    pub fn is_exact(&self) -> bool {
        self.require_exact().is_ok()
    }

    /// Lossless conversion of a policy without named overrides. Use
    /// [`Self::to_precision_contract_with_outputs`] when names have been resolved.
    pub fn to_precision_contract(
        &self,
    ) -> Result<PrecisionContract, PrecisionPolicyConversionError> {
        self.to_precision_contract_with_outputs(&BTreeMap::new())
    }

    /// Check all named subjects before collapsing a uniformly exact policy.
    /// Other elementwise policies need their own comparison evidence.
    pub fn to_precision_contract_with_outputs(
        &self,
        output_targets: &BTreeMap<String, ObservableTarget>,
    ) -> Result<PrecisionContract, PrecisionPolicyConversionError> {
        if let Self::Bounded { outputs, .. } = self {
            for name in outputs.keys() {
                if !output_targets.contains_key(name) {
                    return Err(PrecisionPolicyConversionError::UnmappedOutputName {
                        name: name.clone(),
                    });
                }
            }
        }
        self.require_exact()?;
        Ok(PrecisionContract::Exact)
    }

    /// RMS noise estimates alone cannot authorize an elementwise tolerance.
    pub fn allows_i8_activation_quant(&self) -> bool {
        matches!(self, Self::Unconstrained)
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
    /// A producer reaching several distinct outputs must satisfy them all.
    /// No alias relation is implied between the outputs themselves.
    Shared(Box<ObservableTarget>, Vec<ObservableTarget>),
    /// Local schema identity inside one instance of a composed region.
    /// An unnamed operation inherits that instance's default contract.
    Scoped {
        entry: u64,
        target: Option<Box<ObservableTarget>>,
    },
}

impl ObservableTarget {
    pub fn scoped(entry: u64, target: Option<&Self>) -> Self {
        if let Some(Self::Shared(first, rest)) = target {
            return Self::Shared(Box::new(Self::scoped(entry, Some(first))),
                rest.iter().map(|t| Self::scoped(entry, Some(t))).collect());
        }
        Self::Scoped { entry, target: target.cloned().map(Box::new) }
    }

    /// Defaults inherited by this leaf, nearest entry first. A nested
    /// composition preserves the complete path to each enclosing scope.
    pub fn enclosing_defaults(&self) -> impl Iterator<Item = Self> {
        fn parent(t: &ObservableTarget) -> Option<ObservableTarget> {
            let ObservableTarget::Scoped { entry, target: Some(inner) } = t else {
                return None;
            };
            Some(ObservableTarget::Scoped {
                entry: *entry,
                target: parent(inner).map(Box::new),
            })
        }
        std::iter::successors(parent(self), parent)
    }

    /// Scope defaults and producer fan-out describe policy. Neither can
    /// stand in for evidence about a concrete output.
    fn is_concrete(&self) -> bool {
        match self {
            Self::Shared(..) => false,
            Self::Scoped { target, .. } => target.as_deref().is_some_and(Self::is_concrete),
            Self::ResultLeaf(_) | Self::MutableParam(_) | Self::Checkpoint(_) => true,
        }
    }

    /// Distribute a producer's uses through every enclosing entry. Keep
    /// unnamed scope defaults here because they are valid policy keys.
    fn visit_uses(&self, emit: &mut dyn FnMut(Self)) {
        match self {
            Self::Shared(first, rest) => {
                first.visit_uses(emit);
                for target in rest {
                    target.visit_uses(emit);
                }
            }
            Self::Scoped { entry, target: Some(inner) } => {
                inner.visit_uses(&mut |local| emit(Self::Scoped {
                    entry: *entry,
                    target: Some(Box::new(local)),
                }));
            }
            target => emit(target.clone()),
        }
    }

    fn collect_concrete(&self, out: &mut BTreeSet<Self>) {
        self.visit_uses(&mut |target| {
            if target.is_concrete() {
                out.insert(target);
            }
        });
    }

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

/// Static lower threshold for considering an i8 activation transform.
/// Passing this screen does not establish an error bound for a kernel.
pub const I8_ACTIVATION_MIN_REL_RMS: f64 = 2.0e-3;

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

    /// Lattice partial order on numerical obligations: returns `true` iff every
    /// paired observable trace permitted by `self` is also permitted by `other`
    /// (`self` is at least as strong as `other`).
    ///
    /// - `Exact` is strictly strongest (bottom of the permitted-trace lattice).
    /// - `FidelityMargin` is never stronger than any finite `RelativeRms` because
    ///   storage-relative allowance grows without bound as `b_sto -> +inf`.
    /// - `RelativeRms(r)` is stronger than `FidelityMargin { m, f }` iff
    ///   `r <= 2^(-m) * sqrt(f)` (checked via exact rational / sound outward bounds).
    /// - `FidelityMargin(m1, f1)` is stronger than `FidelityMargin(m2, f2)` iff
    ///   `m1 >= m2` and `2^(-m1) * sqrt(f1) <= 2^(-m2) * sqrt(f2)`.
    pub fn is_at_least_as_strong_as(self, other: Self) -> bool {
        match (self, other) {
            (Self::Exact, _) => true,
            (_, Self::Exact) => false,
            (Self::RelativeRms(a), Self::RelativeRms(b)) => a <= b,
            (Self::FidelityMargin { .. }, Self::RelativeRms(_)) => false,
            (
                Self::RelativeRms(r),
                Self::FidelityMargin {
                    margin_bits,
                    floor_rms,
                },
            ) => {
                if r.get() == 0.0 {
                    return true;
                }
                let Ok(r_dy) = ExactDyadic::from_f64(r.get()) else {
                    return false;
                };
                let Ok(f_dy) = ExactDyadic::from_f64(floor_rms.get()) else {
                    return false;
                };
                let Ok((q_num, q_den)) = r_dy.mul(&r_dy).to_nonneg_rational() else {
                    return false;
                };
                let Ok((m_num, m_den)) = f_dy.mul(&f_dy).to_nonneg_rational() else {
                    return false;
                };
                check_fidelity_margin_rational(
                    FidelityMargin {
                        margin_bits,
                        floor_rms,
                    },
                    &q_num,
                    &q_den,
                    &m_num,
                    &m_den,
                )
            }
            (
                Self::FidelityMargin {
                    margin_bits: m1,
                    floor_rms: f1,
                },
                Self::FidelityMargin {
                    margin_bits: m2,
                    floor_rms: f2,
                },
            ) => {
                if m1.get() < m2.get() {
                    return false;
                }
                if f1 <= f2 {
                    return true;
                }
                if f2.get() == 0.0 {
                    return false;
                }
                // Check f1 <= 2^(2 * (m1 - m2)) * f2  <=>  f1 <= 2^(-2 * (m2 - m1)) * sqrt(f2^2).
                // Equivalently, using delta = m1 - m2 >= 0: 2^(-2*delta) * f1 <= f2,
                // wait: allowance_1(0) = 2^(-m1)*sqrt(f1) <= 2^(-m2)*sqrt(f2)
                //   <=> f1 <= 2^(2*(m1 - m2)) * f2
                //   <=> f1 / 2^(2*delta) <= f2
                //   <=> f1 <= 2^(-2*(-delta)) * sqrt(f2^2).
                let delta = m1.get() - m2.get();
                let Ok(dm) = Finite::new(-delta) else {
                    return false;
                };
                let Ok(f1_dy) = ExactDyadic::from_f64(f1.get()) else {
                    return false;
                };
                let Ok(f2_dy) = ExactDyadic::from_f64(f2.get()) else {
                    return false;
                };
                let Ok((q_num, q_den)) = f1_dy.to_nonneg_rational() else {
                    return false;
                };
                let Ok((m_num, m_den)) = f2_dy.mul(&f2_dy).to_nonneg_rational() else {
                    return false;
                };
                check_fidelity_margin_rational(
                    FidelityMargin {
                        margin_bits: dm,
                        floor_rms: Limit::ZERO,
                    },
                    &q_num,
                    &q_den,
                    &m_num,
                    &m_den,
                )
            }
        }
    }

    /// Split a single local bound across sequential transform stages with
    /// explicit positive shares summing to `<= 1.0` (exact dyadic sum).
    /// Prevents double-spending the same local RMS allowance across sequential
    /// stages: each stage's allocated bound is rounded strictly inward so their
    /// worst-case correlated composition stays inside `self`.
    pub fn split_sequential(self, stage_shares: &[f64]) -> Result<Vec<Self>, String> {
        if stage_shares.is_empty() {
            return Err("sequential budget split requires at least one stage".into());
        }
        let mut total_share = ExactDyadic::zero();
        let mut exact_shares = Vec::with_capacity(stage_shares.len());
        for &share in stage_shares {
            if !share.is_finite() || share <= 0.0 {
                return Err(format!(
                    "sequential stage share must be finite and positive, got {share}"
                ));
            }
            let dy = ExactDyadic::from_f64(share)?;
            total_share = total_share.add(&dy);
            exact_shares.push(dy);
        }
        let one = ExactDyadic::from_f64(1.0)?;
        if total_share.cmp_exact(&one) == std::cmp::Ordering::Greater {
            return Err("sequential stage shares exceed 1.0 (cannot double-spend RMS budget)".into());
        }
        match self {
            Self::Exact => Ok(vec![Self::Exact; stage_shares.len()]),
            Self::RelativeRms(limit) => {
                let lim_dy = ExactDyadic::from_f64(limit.get())?;
                let mut out = Vec::with_capacity(stage_shares.len());
                for sh in &exact_shares {
                    let (num, den) = lim_dy.mul(sh).to_nonneg_rational()?;
                    let stage_lim = rational_to_f64_lower(&num, &den);
                    out.push(Self::RelativeRms(Limit::new(stage_lim)?));
                }
                Ok(out)
            }
            Self::FidelityMargin {
                margin_bits,
                floor_rms,
            } => {
                let mut out = Vec::with_capacity(stage_shares.len());
                for (&share, sh_dy) in stage_shares.iter().zip(&exact_shares) {
                    // Require 2^(-stage_m) <= share * 2^(-margin_bits)
                    // <=> stage_m >= margin_bits - log2(share).
                    let add_bits = -share.log2();
                    let mut stage_m = margin_bits.get() + add_bits;
                    // For exact negative powers of two, log2 is exact; otherwise nudge upward
                    // so 2^(-(stage_m - margin_bits)) <= share holds soundly.
                    let is_exact_pow2 = sh_dy.mantissa == BigInt::from(1u8);
                    if !is_exact_pow2 {
                        let mut nudged = stage_m;
                        for _ in 0..8 {
                            if (-(nudged - margin_bits.get())).exp2() <= share
                                && (-(nudged - margin_bits.get())).exp2().next_up() <= share
                            {
                                break;
                            }
                            nudged = nudged.next_up();
                        }
                        stage_m = nudged;
                    }
                    out.push(Self::FidelityMargin {
                        margin_bits: Finite::new(stage_m)?,
                        floor_rms,
                    });
                }
                Ok(out)
            }
        }
    }

    /// Relational composition check: returns `true` iff the sequential
    /// composition of `stages` is proved inside `original` without double-spending
    /// the local RMS budget.
    pub fn compose_sequential_within(stages: &[Self], original: Self) -> bool {
        if stages.is_empty() {
            return false;
        }
        match original {
            Self::Exact => stages.iter().all(|b| *b == Self::Exact),
            Self::RelativeRms(total) => {
                let Ok(total_dy) = ExactDyadic::from_f64(total.get()) else {
                    return false;
                };
                let mut acc = ExactDyadic::zero();
                for &stage in stages {
                    match stage {
                        Self::Exact => {}
                        Self::RelativeRms(r) => {
                            let Ok(r_dy) = ExactDyadic::from_f64(r.get()) else {
                                return false;
                            };
                            acc = acc.add(&r_dy);
                        }
                        Self::FidelityMargin { .. } => return false,
                    }
                }
                acc.cmp_exact(&total_dy) != std::cmp::Ordering::Greater
            }
            Self::FidelityMargin {
                margin_bits: m0,
                floor_rms: f0,
            } => {
                // Sound upper bound on Σ_i sup_{b >= 0} (stage_i(b) / original(b)) <= 1.0.
                let mut exact_pow2_share = ExactDyadic::zero();
                let mut upper_extra = 0.0_f64;
                for &stage in stages {
                    match stage {
                        Self::Exact => {}
                        Self::FidelityMargin {
                            margin_bits: mi,
                            floor_rms: fi,
                        } => {
                            let dm = m0.get() - mi.get();
                            if !dm.is_finite() {
                                return false;
                            }
                            if fi <= f0 && dm.fract() == 0.0 && dm <= 0.0 && dm >= -1022.0 {
                                let term = ExactDyadic {
                                    mantissa: BigInt::from(1u8),
                                    exp2: dm as i32,
                                };
                                exact_pow2_share = exact_pow2_share.add(&term);
                            } else {
                                let floor_ratio = if fi <= f0 {
                                    1.0
                                } else if f0.get() == 0.0 {
                                    return false;
                                } else {
                                    (fi.get() / f0.get()).next_up().sqrt().next_up()
                                };
                                let pow_hi = dm.exp2().next_up();
                                let term_hi = (pow_hi * floor_ratio).next_up();
                                if !term_hi.is_finite() {
                                    return false;
                                }
                                upper_extra = (upper_extra + term_hi).next_up();
                            }
                        }
                        Self::RelativeRms(ri) => {
                            if ri.get() == 0.0 {
                                continue;
                            }
                            if f0.get() == 0.0 {
                                return false;
                            }
                            let orig_lo =
                                (2.0_f64.powf(-m0.get()).next_down() * f0.get().sqrt().next_down())
                                    .next_down();
                            if orig_lo <= 0.0 || !orig_lo.is_finite() {
                                return false;
                            }
                            let ratio_hi = (ri.get() / orig_lo).next_up();
                            if !ratio_hi.is_finite() {
                                return false;
                            }
                            upper_extra = (upper_extra + ratio_hi).next_up();
                        }
                    }
                }
                let Ok(extra_dy) = ExactDyadic::from_f64(upper_extra) else {
                    return false;
                };
                let total = exact_pow2_share.add(&extra_dy);
                let Ok(one) = ExactDyadic::from_f64(1.0) else {
                    return false;
                };
                total.cmp_exact(&one) != std::cmp::Ordering::Greater
            }
        }
    }

    /// Convert a bound to the allowance on its own subject. An exact bound
    /// also requires identity of rounding, order and exceptional values.
    fn relative_rms_limit(self, storage_noise: Option<f64>) -> f64 {
        match self {
            Self::Exact => 0.0,
            Self::RelativeRms(limit) => limit.get(),
            Self::FidelityMargin {
                margin_bits,
                floor_rms,
            } => {
                let b_sto = match storage_noise {
                    Some(noise) => noise,
                    None => 0.0,
                };
                FidelityMargin {
                    margin_bits,
                    floor_rms,
                }
                .allowance_for_storage_rms(b_sto)
            }
        }
    }

    pub fn satisfied_by(
        self,
        weight_noise: Option<f64>,
        error: &MeasuredErrorSummary,
    ) -> bool {
        let Some(domain) = error.domain else {
            return false;
        };
        if matches!(error.report, ErrorReport::Exact) {
            return true;
        }
        if self.is_exact() {
            return false;
        }
        let level = match error.report {
            ErrorReport::Bounded {
                max_relative_rms,
                exact_invariants_hold: true,
            } if max_relative_rms.is_finite() && max_relative_rms >= 0.0 => max_relative_rms,
            _ => match error.established_relative_rms() {
                Some(relative_rms) => relative_rms,
                None => return false,
            },
        };
        let weight = match weight_noise {
            Some(w) => w,
            None => 0.0,
        };
        if !weight.is_finite() || weight < 0.0 {
            return false;
        }
        let storage = weight.hypot(domain.cell_rms().get());
        storage.is_finite() && level <= self.relative_rms_limit(Some(storage))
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
    fn require(&mut self, other: &Self) {
        for &bound in other {
            if !self.0.contains(&bound) {
                self.0.push(bound);
            }
        }
    }

    fn intersect(mut self, other: Self) -> Self {
        self.require(&other);
        self
    }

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

    /// Returns `true` iff every bound in `other` is implied by at least one
    /// conjunctive bound in `self`.
    pub fn is_at_least_as_strong_as(&self, other: &Self) -> bool {
        other
            .iter()
            .all(|req| self.iter().any(|b| b.is_at_least_as_strong_as(*req)))
    }
}

/// Partial fidelity order on scalar storage formats.
///
/// `BF16` (8-bit exponent, 7-bit mantissa) and `F16` (5-bit exponent, 10-bit
/// mantissa) are strictly **incomparable** (`None`): dynamic range alone never
/// proves fidelity, and mantissa precision alone never proves dynamic range.
pub fn dtype_fidelity_order(
    a: crate::types::DType,
    b: crate::types::DType,
) -> Option<std::cmp::Ordering> {
    use crate::types::DType;
    use std::cmp::Ordering;
    if a == b {
        return Some(Ordering::Equal);
    }
    match (a, b) {
        (DType::F32, DType::F16 | DType::BF16) => Some(Ordering::Greater),
        (DType::F16 | DType::BF16, DType::F32) => Some(Ordering::Less),
        (DType::BF16, DType::F16) | (DType::F16, DType::BF16) => None,
        (DType::U64, DType::U32 | DType::Bool) => Some(Ordering::Greater),
        (DType::U32 | DType::I32, DType::Bool) => Some(Ordering::Greater),
        (DType::Bool, DType::U64 | DType::U32 | DType::I32) => Some(Ordering::Less),
        (DType::U32, DType::U64) => Some(Ordering::Less),
        _ => None,
    }
}

/// Guarded alternative branch contract for a conditional / partitioned union.
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct GuardedContractAlternative {
    pub guard: String,
    pub contract: PrecisionContract,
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

/// A policy is indexed by independent uses and their enclosing defaults.
/// Storing a `Shared` key would lose its bounds when querying any one leaf.
/// Keep the map read-only so construction and decoding use the same expansion.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(transparent)]
pub struct ObservableBounds(BTreeMap<ObservableTarget, NonEmptyBounds>);

impl ObservableBounds {
    fn require(&mut self, target: &ObservableTarget, bounds: &NonEmptyBounds) {
        target.visit_uses(&mut |key| {
            self.0.entry(key)
                .and_modify(|existing| existing.require(bounds))
                .or_insert_with(|| bounds.clone());
        });
    }
}

impl std::ops::Deref for ObservableBounds {
    type Target = BTreeMap<ObservableTarget, NonEmptyBounds>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'de> serde::Deserialize<'de> for ObservableBounds {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Overrides;
        impl<'input> serde::de::Visitor<'input> for Overrides {
            type Value = ObservableBounds;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a map of precision requirements by observable")
            }

            fn visit_map<M: serde::de::MapAccess<'input>>(
                self,
                mut map: M,
            ) -> Result<Self::Value, M::Error> {
                let mut overrides = ObservableBounds::default();
                while let Some((target, bounds)) = map.next_entry()? {
                    overrides.require(&target, &bounds);
                }
                Ok(overrides)
            }
        }
        deserializer.deserialize_map(Overrides)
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
        default: NonEmptyBounds,
        per_observable: ObservableBounds,
    },
}

impl Default for PrecisionContract {
    fn default() -> Self {
        Self::default_fidelity_margin()
    }
}

impl PrecisionContract {
    /// Stable identity for measurements that include the entire numerical policy.
    pub fn stable_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        hash_precision_contract(&mut h, self);
        h.finalize().into()
    }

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
        let mut overrides = ObservableBounds::default();
        for (target, bounds) in per_observable {
            overrides.require(&target, &bounds);
        }
        Self::PerObservable {
            default: NonEmptyBounds::single(default),
            per_observable: overrides,
        }
    }

    /// Checked constructor for [`PrecisionContract::PerObservable`] from raw
    /// `(ObservableTarget, Vec<PrecisionBound>)` entries, rejecting empty bound lists.
    pub fn try_per_observable(
        default: PrecisionBound,
        entries: impl IntoIterator<Item = (ObservableTarget, Vec<PrecisionBound>)>,
    ) -> Result<Self, String> {
        let mut map = ObservableBounds::default();
        for (target, bounds) in entries {
            map.require(&target, &NonEmptyBounds::new(bounds)?);
        }
        Ok(Self::PerObservable {
            default: NonEmptyBounds::single(default),
            per_observable: map,
        })
    }

    fn default_bounds(&self) -> NonEmptyBounds {
        match self {
            Self::Exact => NonEmptyBounds::single(PrecisionBound::Exact),
            Self::RelativeRms(limit) => NonEmptyBounds::single(PrecisionBound::RelativeRms(*limit)),
            Self::FidelityMargin { margin_bits, floor_rms } => NonEmptyBounds::single(
                PrecisionBound::FidelityMargin { margin_bits: *margin_bits, floor_rms: *floor_rms },
            ),
            Self::PerObservable { default, .. } => default.clone(),
        }
    }

    fn bounds_for(&self, target: &ObservableTarget) -> NonEmptyBounds {
        if let Self::PerObservable { per_observable, .. } = self {
            if let Some(bounds) = per_observable.get(target) {
                return bounds.clone();
            }
            if let Some(bounds) = target.enclosing_defaults().find_map(|scope| per_observable.get(&scope)) {
                return bounds.clone();
            }
        }
        self.default_bounds()
    }

    /// Constrain a local schema by both its own and the enclosing caller's
    /// policy. A storage-relative margin and an absolute RMS limit are
    /// incomparable until the actual subject is known, so keep both.
    pub fn intersect(&self, other: &Self) -> Self {
        if self == other { return self.clone(); }
        // Even a globally exact intersection still owes evidence for every
        // named leaf and must retain the scopes used by nested compositions.
        if !matches!(self, Self::PerObservable { .. })
            && !matches!(other, Self::PerObservable { .. })
            && (self.is_exact() || other.is_exact())
        {
            return Self::Exact;
        }
        let mut per_observable = BTreeMap::new();
        for policy in [self, other] {
            if let Self::PerObservable { per_observable: overrides, .. } = policy {
                for target in overrides.keys() {
                    per_observable.entry(target.clone()).or_insert_with(|| {
                        self.bounds_for(target).intersect(other.bounds_for(target))
                    });
                }
            }
        }
        Self::PerObservable {
            default: self.default_bounds().intersect(other.default_bounds()),
            per_observable: ObservableBounds(per_observable),
        }
    }

    /// Preserve each local schema's default and all of its named exceptions.
    /// Only unscoped work shared across the region inherits every default.
    pub fn compose<'a>(entries: impl IntoIterator<Item = &'a Self>) -> Self {
        let mut per_observable = BTreeMap::new();
        let mut common = None;
        for (idx, policy) in entries.into_iter().enumerate() {
            let scope = |target| ObservableTarget::scoped(idx as u64, target);
            let default = policy.default_bounds();
            per_observable.insert(scope(None), default.clone());
            common = Some(match common {
                None => default,
                Some(bounds) => default.intersect(bounds),
            });
            if let Self::PerObservable { per_observable: overrides, .. } = policy {
                for (target, bounds) in overrides.iter() {
                    per_observable.insert(scope(Some(target)), bounds.clone());
                }
            }
        }
        Self::PerObservable {
            default: common.expect("a composed region has at least one entry"),
            per_observable: ObservableBounds(per_observable),
        }
    }

    /// Intersect each observable's budget with its source `ExactFloorSet`,
    /// accumulating exact subjects by union without weakening any existing bound.
    pub fn with_exact_floors(&self, exact_floors: &crate::program::ExactFloorSet) -> Self {
        if exact_floors.whole_entry {
            return self.intersect(&Self::Exact);
        }
        if exact_floors.exact_targets.is_empty() {
            return self.clone();
        }
        let mut overrides = match self {
            Self::PerObservable { per_observable, .. } => per_observable.clone(),
            _ => ObservableBounds::default(),
        };
        let exact_bound = NonEmptyBounds::single(PrecisionBound::Exact);
        for target in &exact_floors.exact_targets {
            let combined = self.bounds_for(target).intersect(exact_bound.clone());
            overrides.require(target, &combined);
        }
        Self::PerObservable {
            default: self.default_bounds(),
            per_observable: overrides,
        }
    }

    /// Pullback obligation for a shared producer feeding `consumers`: intersects
    /// every consumer's effective obligation (including storage aliases). When
    /// `consumers` is empty, intersects `default` with every per-observable
    /// override so unknown consumers never weaken an exact obligation.
    pub fn pullback_shared_producer(
        &self,
        consumers: &[ObservableTarget],
        provenance: &DeclaredProvenance,
    ) -> NonEmptyBounds {
        if consumers.is_empty() {
            let mut acc = self.default_bounds();
            if let Self::PerObservable { per_observable, .. } = self {
                for bounds in per_observable.values() {
                    acc.require(bounds);
                }
            }
            return acc;
        }
        let mut iter = consumers.iter().flat_map(|consumer| {
            provenance
                .aliased_targets(consumer)
                .into_iter()
                .map(|alias| self.bounds_for(&alias))
        });
        let first = iter
            .next()
            .expect("non-empty consumer list yields at least one target");
        iter.fold(first, NonEmptyBounds::intersect)
    }

    /// Lattice partial order on contracts: returns `true` iff every paired
    /// observable trace permitted by `self` is permitted by `other`.
    pub fn is_at_least_as_strong_as(&self, other: &Self) -> bool {
        if !self
            .default_bounds()
            .is_at_least_as_strong_as(&other.default_bounds())
        {
            return false;
        }
        let mut targets = BTreeSet::new();
        for contract in [self, other] {
            if let Self::PerObservable { per_observable, .. } = contract {
                targets.extend(per_observable.keys().cloned());
            }
        }
        targets.iter().all(|target| {
            self.bounds_for(target)
                .is_at_least_as_strong_as(&other.bounds_for(target))
        })
    }

    /// Guarded union of alternatives: admissible iff `alternatives` is non-empty
    /// and every guarded branch contract is at least as strong as `self`.
    pub fn admits_guarded_alternatives(&self, alternatives: &[GuardedContractAlternative]) -> bool {
        !alternatives.is_empty()
            && alternatives
                .iter()
                .all(|alt| alt.contract.is_at_least_as_strong_as(self))
    }

    /// Split this contract across sequential transform stages with positive
    /// shares summing to `<= 1.0`, preventing repeated spending of the same
    /// local RMS allowance.
    pub fn split_sequential(&self, stage_shares: &[f64]) -> Result<Vec<Self>, String> {
        let split_non_empty = |bounds: &NonEmptyBounds| -> Result<Vec<NonEmptyBounds>, String> {
            let per_bound: Vec<Vec<PrecisionBound>> = bounds
                .iter()
                .map(|b| b.split_sequential(stage_shares))
                .collect::<Result<_, _>>()?;
            let mut out = Vec::with_capacity(stage_shares.len());
            for stage_idx in 0..stage_shares.len() {
                let stage_vec: Vec<PrecisionBound> =
                    per_bound.iter().map(|v| v[stage_idx]).collect();
                out.push(NonEmptyBounds::new(stage_vec)?);
            }
            Ok(out)
        };
        match self {
            Self::Exact => {
                let _ = PrecisionBound::Exact.split_sequential(stage_shares)?;
                Ok(vec![Self::Exact; stage_shares.len()])
            }
            Self::RelativeRms(limit) => {
                let split = PrecisionBound::RelativeRms(*limit).split_sequential(stage_shares)?;
                Ok(split
                    .into_iter()
                    .map(|b| match b {
                        PrecisionBound::RelativeRms(l) => Self::RelativeRms(l),
                        _ => unreachable!(),
                    })
                    .collect())
            }
            Self::FidelityMargin {
                margin_bits,
                floor_rms,
            } => {
                let split = PrecisionBound::FidelityMargin {
                    margin_bits: *margin_bits,
                    floor_rms: *floor_rms,
                }
                .split_sequential(stage_shares)?;
                Ok(split
                    .into_iter()
                    .map(|b| match b {
                        PrecisionBound::FidelityMargin {
                            margin_bits,
                            floor_rms,
                        } => Self::FidelityMargin {
                            margin_bits,
                            floor_rms,
                        },
                        _ => unreachable!(),
                    })
                    .collect())
            }
            Self::PerObservable {
                default,
                per_observable,
            } => {
                let split_defaults = split_non_empty(default)?;
                let mut stage_maps: Vec<BTreeMap<ObservableTarget, NonEmptyBounds>> =
                    vec![BTreeMap::new(); stage_shares.len()];
                for (target, bounds) in per_observable.iter() {
                    let split_b = split_non_empty(bounds)?;
                    for (stage_idx, sb) in split_b.into_iter().enumerate() {
                        stage_maps[stage_idx].insert(target.clone(), sb);
                    }
                }
                Ok(split_defaults
                    .into_iter()
                    .zip(stage_maps)
                    .map(|(def, map)| Self::PerObservable {
                        default: def,
                        per_observable: ObservableBounds(map),
                    })
                    .collect())
            }
        }
    }

    pub fn exact_for(&self, target: &ObservableTarget, provenance: &DeclaredProvenance) -> bool {
        self.effective_bounds_for(target, provenance).iter().any(|bound| bound.is_exact())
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
                default.iter().any(|b| b.is_exact())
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
                default.iter().any(|b| b.is_exact())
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

    /// Screen a lossy transform against every affected subject's own
    /// allowance. Missing target information must satisfy every possible
    /// limit, without assuming any extra allowance from coarse storage.
    /// This screen never supplies evidence for runtime qualification.
    pub fn allows_narrowing_floor(
        &self,
        min_relative_rms: f64,
        target: Option<&ObservableTarget>,
        provenance: &DeclaredProvenance,
    ) -> bool {
        if let Some(target) = target {
            return provenance.aliased_targets(target).into_iter().all(|alias| {
                let noise = provenance.weight_noise_for(&alias);
                self.bounds_for(&alias).iter().all(|bound| {
                    !bound.is_exact() && min_relative_rms <= bound.relative_rms_limit(noise)
                })
            });
        }
        let within = |bound: &PrecisionBound| {
            !bound.is_exact() && min_relative_rms <= bound.relative_rms_limit(None)
        };
        self.default_bounds().iter().all(within)
            && match self {
                Self::PerObservable { per_observable, .. } =>
                    per_observable.values().all(|bounds| bounds.iter().all(within)),
                _ => true,
            }
    }

    /// With no output identity, i8 must be legal under every bound.
    pub fn allows_i8_activation_quant(&self) -> bool {
        self.allows_narrowing_floor(I8_ACTIVATION_MIN_REL_RMS, None, &DeclaredProvenance::default())
    }

    /// Observable- and alias-aware i8 activation quantization gate.
    pub fn allows_i8_activation_quant_for(
        &self,
        targets: &[ObservableTarget],
        provenance: &DeclaredProvenance,
    ) -> bool {
        if targets.is_empty() {
            return self.allows_i8_activation_quant();
        }
        targets.iter().all(|target| {
            self.allows_narrowing_floor(I8_ACTIVATION_MIN_REL_RMS, Some(target), provenance)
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
        provenance.aliased_targets(target).iter()
            .map(|t| self.bounds_for(t))
            .reduce(NonEmptyBounds::intersect)
            .expect("a producer has at least one observable")
            .0
    }

    /// A single comparison can discharge just one logical use. Overlapping
    /// views may have different reference power, length and rounding cells.
    /// Their joint admission requires the full candidate evidence map.
    pub fn satisfies_error(
        &self,
        target: &ObservableTarget,
        provenance: &DeclaredProvenance,
        error: &MeasuredErrorSummary,
    ) -> bool {
        provenance.aliased_targets(target).len() == 1
            && self.satisfies_use(target, provenance, error)
    }

    /// Check whether `error` establishes `target`'s own bounds on `target`'s
    /// own logical denominator and weight provenance. Unlike [`Self::satisfies_error`],
    /// callers verifying a complete candidate or multi-use map check every
    /// required observable independently with this method.
    pub fn satisfies_use(
        &self,
        target: &ObservableTarget,
        provenance: &DeclaredProvenance,
        error: &MeasuredErrorSummary,
    ) -> bool {
        target.is_concrete()
            && error.covers(target)
            && self.bounds_for(target).iter().all(|bound| {
                bound.satisfied_by(provenance.weight_noise_for(target), error)
            })
    }

    /// The evidence domain is declared independently of a candidate. A single
    /// producer may feed multiple outputs, and each output needs its own proof.
    pub fn required_observables(
        &self,
        provenance: &DeclaredProvenance,
    ) -> BTreeSet<ObservableTarget> {
        let mut targets = BTreeSet::new();
        if let Self::PerObservable { per_observable, .. } = self {
            for target in per_observable.keys() {
                target.collect_concrete(&mut targets);
            }
        }
        for target in provenance.tensor_writes.values().flatten()
            .chain(provenance.scalar_results.keys())
            .chain(provenance.tensor_demands.values().flatten())
            .chain(provenance.aliased_groups.iter().flatten())
            .chain(provenance.weight_noise_by_target.keys())
        {
            target.collect_concrete(&mut targets);
        }
        targets
    }
}

fn hash_precision_bound(h: &mut Sha256, bound: &PrecisionBound) {
    match bound {
        PrecisionBound::Exact => h.update([0u8]),
        PrecisionBound::FidelityMargin {
            margin_bits,
            floor_rms,
        } => {
            h.update([1u8]);
            h.update(margin_bits.get().to_bits().to_le_bytes());
            h.update(floor_rms.get().to_bits().to_le_bytes());
        }
        PrecisionBound::RelativeRms(limit) => {
            h.update([2u8]);
            h.update(limit.get().to_bits().to_le_bytes());
        }
    }
}

fn hash_observable_target(h: &mut Sha256, target: &ObservableTarget) {
    match target {
        ObservableTarget::ResultLeaf(path) => {
            h.update([0u8]);
            h.update((path.len() as u64).to_le_bytes());
            for &p in path {
                h.update(p.to_le_bytes());
            }
        }
        ObservableTarget::MutableParam(idx) => {
            h.update([1u8]);
            h.update(idx.to_le_bytes());
        }
        ObservableTarget::Shared(first, rest) => {
            h.update([4u8]);
            hash_observable_target(h, first);
            h.update((rest.len() as u64).to_le_bytes());
            for item in rest {
                hash_observable_target(h, item);
            }
        }
        ObservableTarget::Scoped { entry, target } => {
            h.update([3u8]);
            h.update(entry.to_le_bytes());
            h.update([u8::from(target.is_some())]);
            if let Some(local) = target {
                hash_observable_target(h, local);
            }
        }
        ObservableTarget::Checkpoint(id) => {
            h.update([2u8]);
            h.update(id.to_le_bytes());
        }
    }
}

/// Canonical contract digest input shared by source and executable caches.
pub fn hash_precision_contract(h: &mut Sha256, precision: &PrecisionContract) {
    match precision {
        PrecisionContract::Exact => h.update([0u8]),
        PrecisionContract::FidelityMargin {
            margin_bits,
            floor_rms,
        } => {
            h.update([1u8]);
            h.update(margin_bits.get().to_bits().to_le_bytes());
            h.update(floor_rms.get().to_bits().to_le_bytes());
        }
        PrecisionContract::RelativeRms(limit) => {
            h.update([2u8]);
            h.update(limit.get().to_bits().to_le_bytes());
        }
        PrecisionContract::PerObservable {
            default,
            per_observable,
        } => {
            h.update([3u8]);
            h.update((default.len() as u64).to_le_bytes());
            for bound in default {
                hash_precision_bound(h, bound);
            }
            h.update((per_observable.len() as u64).to_le_bytes());
            for (target, bounds) in per_observable.iter() {
                hash_observable_target(h, target);
                let slice = bounds.as_slice();
                h.update((slice.len() as u64).to_le_bytes());
                for b in slice {
                    hash_precision_bound(h, b);
                }
            }
        }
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
    /// Source lexical floors keyed by computation statement, independent of
    /// public result paths and published scan checkpoints.
    #[serde(default)]
    pub lexical_exact: BTreeSet<u32>,
    /// A tensor alias can cross an exact scope without allocating a new
    /// storage slot or emitting any statement at the binding site.
    #[serde(default)]
    pub lexical_exact_tensors: BTreeSet<u32>,
    /// Producers that require exact arithmetic after following data, control,
    /// and storage edges. Recomputed on composition and specialization.
    #[serde(default)]
    pub exact_arithmetic: BTreeSet<u32>,
    /// Observable writes indexed by the bound tensor ordinal. Source argument
    /// ordinals and tensor ordinals can differ after optional ports are elided.
    #[serde(default)]
    pub tensor_writes: BTreeMap<u32, Vec<ObservableTarget>>,
    /// Scalar result leaves and the SSA values in each return expression.
    /// Constant results still need evidence even though they reference no values.
    #[serde(default)]
    pub scalar_results: BTreeMap<ObservableTarget, Vec<u32>>,
    /// Sources reached by dataflow may have stronger demands than the
    /// direct write. These edges are directional, unlike storage aliases.
    #[serde(default)]
    pub tensor_demands: BTreeMap<u32, Vec<ObservableTarget>>,
    /// Groups of observables whose backing storage bytes may alias or overlap.
    pub aliased_groups: Vec<Vec<ObservableTarget>>,
    /// Per-observable sharpest bound matrix-weight rounding RMS (`b_w`).
    pub weight_noise_by_target: BTreeMap<ObservableTarget, Finite>,
}

impl DeclaredProvenance {
    pub fn record_tensor_write(&mut self, tensor: u32, target: ObservableTarget) {
        let targets = self.tensor_writes.entry(tensor).or_default();
        if !targets.contains(&target) {
            targets.push(target);
        }
    }

    /// Declare that all observables in `group` may share overlapping backing bytes.
    pub fn add_alias_group(&mut self, mut group: Vec<ObservableTarget>) {
        group.sort();
        group.dedup();
        if group.len() > 1 && !self.aliased_groups.contains(&group) {
            self.aliased_groups.push(group);
        }
    }

    /// Return each use and its storage aliases, sorted and deduplicated.
    /// Sharing a producer does not create an alias between its uses.
    pub fn aliased_targets(&self, target: &ObservableTarget) -> Vec<ObservableTarget> {
        let mut out = Vec::with_capacity(1);
        target.visit_uses(&mut |leaf| out.push(leaf));
        // Overlap is not an equivalence relation. Left and right may both
        // overlap a wider view without sharing a single bit with each other.
        let uses = out.len();
        for group in &self.aliased_groups {
            if out[..uses].iter().any(|target| group.contains(target)) {
                out.extend(group.iter().cloned());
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
/// This portable record can describe empirical measurements. Only a
/// comparison on the actual subject can establish local evidence.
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
    /// Preserve the reported measurements for diagnostics. Use
    /// [`MeasuredErrorSummary::observe_f32`] to compare paired values.
    ///
    /// Never mints [`ErrorReport::Exact`], honors the qualifier's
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
        MeasuredErrorSummary {
            report: ErrorReport::Measured {
                relative_rms: f64::from(self.relative_rms),
                max_abs: f64::from(self.max_abs),
                exact_invariants_hold,
            },
            domain: None,
            error_power: None,
        }
    }
}

/// Portable diagnostics. The names, field order and discriminants are part of
/// the existing observation wire. No report is itself a proof or admission.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename = "MeasuredErrorSummary")]
pub enum ErrorReport {
    Exact,
    Measured {
        relative_rms: f64,
        max_abs: f64,
        exact_invariants_hold: bool,
    },
    Bounded {
        max_relative_rms: f64,
        exact_invariants_hold: bool,
    },
    Unmeasured,
}

/// Evidence for one subject. Only the report can cross a serialization
/// boundary. A decoded report has no local reference and therefore cannot
/// establish a bound, an exact transformation, or dominance.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct MeasuredErrorSummary {
    report: ErrorReport,
    /// Relative RMS and logical denominator of the original reference domain,
    /// before adding weight noise. Only a local comparison provides this value.
    #[serde(skip)]
    domain: Option<ComparisonDomain>,
    /// Local squared error numerator `E = Σ (c_i - r_i)²` on this use's own
    /// logical domain (never crosses serialization).
    #[serde(skip)]
    error_power: Option<f64>,
}

/// Reference-owned logical domain for one concrete observable comparison.
/// Independent of the candidate's error numerator so two candidates observed on
/// the exact same reference share an identical [`ReferenceDomain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReferenceDomain {
    pub activation: crate::types::DType,
    pub sample_count: u64,
    /// Sum of squared reference coordinates `P = Σ r_i²`.
    pub reference_power: f64,
    /// Sum of reference rounding-cell powers `A = Σ width(r_i)² / 12`.
    pub cell_power: f64,
    /// Relative RMS of reference rounding cells `sqrt(A / P)` (`0.0` when `P == 0`).
    pub cell_rms: Limit,
    /// SHA-256 fingerprint of `(activation, ordered reference bits, sample_count)`.
    pub reference_digest: [u8; 32],
}

/// Complete local power breakdown retained for one concrete [`ObservableTarget`]
/// comparison. Never crosses serialization so distinct uses and checkpoints
/// cannot borrow or collapse each other's reference denominators.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogicalUseDenominator {
    pub reference: ReferenceDomain,
    /// Sum of squared signed differences `E = Σ (c_i - r_i)²`.
    pub error_power: f64,
}

/// Chunked accumulator for one concrete [`ObservableTarget`] comparison.
/// Carries partial sums `(P, E, A, sample_count)` and ordered reference bit
/// fingerprint until [`Self::finish`] produces a complete [`MeasuredErrorSummary`].
/// Distinct checkpoints or subjects cannot be merged into the same accumulator.
pub struct LogicalUseAccumulator {
    target: ObservableTarget,
    activation: crate::types::DType,
    cells: crate::lattice::RoundingCells,
    digest: Sha256,
    sample_count: u64,
    reference_power: f64,
    error_power: f64,
    cell_power: f64,
    max_abs: f64,
}

impl LogicalUseAccumulator {
    pub fn new(target: ObservableTarget, activation: crate::types::DType) -> Result<Self, String> {
        if !target.is_concrete() {
            return Err("comparison requires one concrete observable".into());
        }
        let cells = crate::lattice::RoundingCells::of(activation).map_err(|e| e.to_string())?;
        let mut digest = Sha256::new();
        digest.update(activation.name().as_bytes());
        Ok(Self {
            target,
            activation,
            cells,
            digest,
            sample_count: 0,
            reference_power: 0.0,
            error_power: 0.0,
            cell_power: 0.0,
            max_abs: 0.0,
        })
    }

    pub fn target(&self) -> &ObservableTarget {
        &self.target
    }

    pub fn sample_count(&self) -> u64 {
        self.sample_count
    }

    /// Accumulate one disjoint chunk of `(reference, actual)` coordinates for
    /// this subject, enforcing bit-exact non-finite payloads and signed zeros.
    pub fn push_chunk_f32(&mut self, reference: &[f32], actual: &[f32]) -> Result<(), String> {
        use crate::reference_math::conversion;
        if reference.len() != actual.len() {
            return Err(format!(
                "observed {} values for {} reference values",
                actual.len(),
                reference.len()
            ));
        }
        for (local_idx, (&expected, &got)) in reference.iter().zip(actual).enumerate() {
            let index = self
                .sample_count
                .checked_add(local_idx as u64)
                .ok_or_else(|| "comparison sample count overflow".to_string())?;
            self.digest.update(expected.to_bits().to_le_bytes());
            if !expected.is_finite() || !got.is_finite() || (expected == 0.0 && got == 0.0) {
                if expected.to_bits() != got.to_bits() {
                    return Err(format!(
                        "changed non-finite value or signed zero at element {index}"
                    ));
                }
                if !expected.is_finite() {
                    continue;
                }
            }
            let value = f64::from(expected);
            let delta = value - f64::from(got);
            let bits = conversion::quantize(self.activation, value);
            let width = self
                .cells
                .width(bits)
                .ok_or_else(|| format!("reference element {index} overflows {:?}", self.activation))?;
            self.cell_power += width * width / 12.0;
            self.reference_power += value * value;
            self.error_power += delta * delta;
            self.max_abs = self.max_abs.max(delta.abs());
            if !self.reference_power.is_finite()
                || !self.error_power.is_finite()
                || !self.cell_power.is_finite()
            {
                return Err(format!(
                    "power accumulation overflowed f64 at element {index}"
                ));
            }
        }
        self.sample_count = self
            .sample_count
            .checked_add(reference.len() as u64)
            .ok_or_else(|| "comparison sample count overflow".to_string())?;
        Ok(())
    }

    /// Finalize this subject's accumulated chunks into a single [`MeasuredErrorSummary`]
    /// bound to its concrete target and logical denominator.
    pub fn finish(mut self) -> Result<MeasuredErrorSummary, String> {
        if self.sample_count == 0 {
            return Err("observed 0 values for 0 reference values".into());
        }
        if self.reference_power == 0.0 && self.error_power != 0.0 {
            return Err("changed a zero-power output".into());
        }
        self.digest.update(self.sample_count.to_le_bytes());
        let reference_power = self.reference_power;
        let relative = |power: f64| {
            if reference_power == 0.0 {
                0.0
            } else {
                (power / reference_power).sqrt()
            }
        };
        let cell_rms = Limit::new(relative(self.cell_power))?;
        let reference = ReferenceDomain {
            activation: self.activation,
            sample_count: self.sample_count,
            reference_power,
            cell_power: self.cell_power,
            cell_rms,
            reference_digest: self.digest.finalize().into(),
        };
        Ok(MeasuredErrorSummary {
            report: ErrorReport::Measured {
                relative_rms: relative(self.error_power),
                max_abs: self.max_abs,
                exact_invariants_hold: true,
            },
            domain: Some(ComparisonDomain::Observed {
                target: ComparisonDomain::target_id(&self.target),
                reference,
            }),
            error_power: Some(self.error_power),
        })
    }
}

/// Local identity only. The target fixes the logical use. The reference
/// domain distinguishes equal RMS values from different comparisons.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ComparisonDomain {
    Observed {
        target: [u8; 32],
        reference: ReferenceDomain,
    },
    #[cfg(test)]
    Synthetic,
}

impl ComparisonDomain {
    fn cell_rms(self) -> Limit {
        match self {
            Self::Observed { reference, .. } => reference.cell_rms,
            #[cfg(test)]
            Self::Synthetic => Limit::ZERO,
        }
    }

    fn target_id(target: &ObservableTarget) -> [u8; 32] {
        let mut h = Sha256::new();
        hash_observable_target(&mut h, target);
        h.finalize().into()
    }
}

impl MeasuredErrorSummary {
    pub const UNMEASURED: Self = Self {
        report: ErrorReport::Unmeasured,
        domain: None,
        error_power: None,
    };

    pub const fn report(&self) -> ErrorReport {
        self.report
    }

    /// Local logical denominator and squared powers retained for this concrete
    /// use. Returns `None` for deserialized, unmeasured, or synthetic summaries.
    pub fn logical_denominator(&self) -> Option<LogicalUseDenominator> {
        match (self.domain, self.error_power) {
            (Some(ComparisonDomain::Observed { reference, .. }), Some(error_power)) => {
                Some(LogicalUseDenominator {
                    reference,
                    error_power,
                })
            }
            _ => None,
        }
    }

    /// Compare the sole result (result 0) to the reference. Use the
    /// original activation format for its rounding cells, irrespective of
    /// which formats a candidate used internally. A matching sample is
    /// empirical evidence only, even when all bits agree.
    pub fn observe_f32(
        activation: crate::types::DType,
        reference: &[f32],
        actual: &[f32],
    ) -> Result<Self, String> {
        Self::observe_use_f32(&ObservableTarget::result(0), activation, reference, actual)
    }

    /// Whether this summary was observed on the concrete logical target `target`.
    pub fn covers(&self, target: &ObservableTarget) -> bool {
        match self.domain {
            Some(ComparisonDomain::Observed { target: id, .. }) => {
                id == ComparisonDomain::target_id(target)
            }
            #[cfg(test)]
            Some(ComparisonDomain::Synthetic) => true,
            None => false,
        }
    }

    /// Compare one complete original logical view, including repeated
    /// coordinates. A shared producer is not a comparison domain.
    pub fn observe_use_f32(
        target: &ObservableTarget,
        activation: crate::types::DType,
        reference: &[f32],
        actual: &[f32],
    ) -> Result<Self, String> {
        let mut acc = LogicalUseAccumulator::new(target.clone(), activation)?;
        acc.push_chunk_f32(reference, actual)?;
        acc.finish()
    }

    /// Whether this error summary is established (proven `Exact` or empirically `Measured`).
    pub const fn is_established(&self) -> bool {
        self.established_relative_rms().is_some()
    }

    /// Established relative RMS error when `self` is `Exact` (`0.0`) or `Measured`
    /// with all hard invariants intact. Returns `None` for unmeasured `Bounded`
    /// estimates or failed hard invariants.
    pub const fn established_relative_rms(&self) -> Option<f64> {
        if self.domain.is_none() {
            return None;
        }
        match self.report {
            ErrorReport::Exact => Some(0.0),
            ErrorReport::Measured {
                relative_rms,
                max_abs,
                exact_invariants_hold: true,
                ..
            } if relative_rms.is_finite() && relative_rms >= 0.0
                && max_abs.is_finite() && max_abs >= 0.0 => Some(relative_rms),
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
        self.covers_and_satisfies(contract, provenance, &contract.required_observables(provenance))
    }

    fn covers_and_satisfies(
        &self,
        contract: &PrecisionContract,
        provenance: &DeclaredProvenance,
        required: &BTreeSet<ObservableTarget>,
    ) -> bool {
        !self.errors.is_empty()
            && required.iter().all(|target| self.errors.contains_key(target))
            && self.errors.iter().all(|(target, err)| {
                contract.satisfies_use(target, provenance, err)
            })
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

        if self.errors.is_empty() || self.errors.len() != other.errors.len() {
            return false;
        }
        for (port, b_err) in &other.errors {
            let Some(a_err) = self.errors.get(port) else {
                return false;
            };
            if a_err.domain != b_err.domain || !a_err.covers(port) {
                return false;
            }
            let (Some(a_rms), Some(b_rms)) = (
                a_err.established_relative_rms(),
                b_err.established_relative_rms(),
            ) else {
                return false;
            };
            // Norms from different reference lattices are incomparable.
            // Semantic Exact strictly beats empirical Measured even at 0.0 RMS.
            match (a_err.report, b_err.report) {
                (ErrorReport::Exact, ErrorReport::Measured { .. }) => {
                    strictly_better = true;
                }
                (ErrorReport::Measured { .. }, ErrorReport::Exact) => {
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
        let required = contract.required_observables(&provenance);
        for cand in &mut candidates {
            cand.satisfies_contract = cand.covers_and_satisfies(&contract, &provenance, &required);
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
        let required = self.contract.required_observables(&self.provenance);
        self.candidates
            .iter()
            .filter(|c| {
                constraints.permits(c)
                    && c.covers_and_satisfies(&self.contract, &self.provenance, &required)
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

/// Identifies one distinct observation event in a multi-step or nested execution.
/// Different steps, call occurrences, storage versions, or logical subjects
/// never share a denominator or overwrite each other's verdict.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CheckpointKey {
    pub step: u64,
    pub call_occurrence: u32,
    pub version: u64,
    pub target: ObservableTarget,
}

impl CheckpointKey {
    pub fn new(step: u64, call_occurrence: u32, version: u64, target: ObservableTarget) -> Self {
        Self {
            step,
            call_occurrence,
            version,
            target,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum CheckpointExpectation {
    Numerical {
        activation: crate::types::DType,
        extra_bounds: Option<NonEmptyBounds>,
        weight_noise: Option<Finite>,
    },
    ExactStatus {
        expected: i64,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum CheckpointObservation {
    Numerical(MeasuredErrorSummary),
    ExactStatus(i64),
}

/// Structured failure reported by [`CheckpointLedger::verify`].
#[derive(Clone, Debug, PartialEq)]
pub enum CheckpointFailure {
    EmptyLedger,
    MissingObservation(CheckpointKey),
    UnestablishedEvidence(CheckpointKey),
    DomainMismatch {
        key: CheckpointKey,
        reason: String,
    },
    BoundViolated {
        key: CheckpointKey,
        denominator: LogicalUseDenominator,
        relative_rms: f64,
    },
    StatusMismatch {
        key: CheckpointKey,
        expected: i64,
        actual: i64,
    },
    /// Affine closure cannot certify across a discrete routing/argmax/top-k
    /// boundary; empirical verification (`--yardstick-perturbed`) is required.
    DiscreteBoundaryUncertified {
        site: String,
        reason: String,
    },
}

/// Explicit validity domain for numerical error propagation and checkpoint
/// ledgers.
///
/// Affine propagation (`e' = A e + d`) preserves shared residuals ONLY within
/// a continuous/linear regime. Once a path crosses a discrete boundary (such as
/// MoE expert routing, argmax, top-k selection, or a discontinuous guard) where
/// a small perturbation can switch the future operator and state, the ledger
/// MUST record [`Self::DiscreteBoundary`] instead of claiming affine closure.
/// Empirical verification with natural unforced routing
/// (`--yardstick-perturbed`) is required across any discrete boundary.
#[derive(
    Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum ValidityDomain {
    #[default]
    ContinuousAffine,
    DiscreteBoundary {
        site: String,
        reason: String,
    },
}

impl ValidityDomain {
    pub const fn is_continuous_affine(&self) -> bool {
        matches!(self, Self::ContinuousAffine)
    }

    pub const fn requires_empirical_yardstick(&self) -> bool {
        !self.is_continuous_affine()
    }

    /// Monotonically join two validity domains: any [`Self::DiscreteBoundary`]
    /// dominates [`Self::ContinuousAffine`] and can never be silently upgraded
    /// back.
    pub fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::DiscreteBoundary { .. }, _) => self.clone(),
            (Self::ContinuousAffine, Self::DiscreteBoundary { .. }) => other.clone(),
            (Self::ContinuousAffine, Self::ContinuousAffine) => Self::ContinuousAffine,
        }
    }
}

fn hash_validity_domain(h: &mut Sha256, domain: &ValidityDomain) {
    match domain {
        ValidityDomain::ContinuousAffine => h.update([0u8]),
        ValidityDomain::DiscreteBoundary { site, reason } => {
            h.update([1u8]);
            h.update((site.len() as u64).to_le_bytes());
            h.update(site.as_bytes());
            h.update((reason.len() as u64).to_le_bytes());
            h.update(reason.as_bytes());
        }
    }
}

fn hash_declared_provenance(h: &mut Sha256, provenance: &DeclaredProvenance) {
    h.update((provenance.lexical_exact.len() as u64).to_le_bytes());
    for &id in &provenance.lexical_exact {
        h.update(id.to_le_bytes());
    }
    h.update((provenance.lexical_exact_tensors.len() as u64).to_le_bytes());
    for &id in &provenance.lexical_exact_tensors {
        h.update(id.to_le_bytes());
    }
    h.update((provenance.exact_arithmetic.len() as u64).to_le_bytes());
    for &id in &provenance.exact_arithmetic {
        h.update(id.to_le_bytes());
    }
    h.update((provenance.tensor_writes.len() as u64).to_le_bytes());
    for (&tensor, targets) in &provenance.tensor_writes {
        h.update(tensor.to_le_bytes());
        h.update((targets.len() as u64).to_le_bytes());
        for target in targets {
            hash_observable_target(h, target);
        }
    }
    h.update((provenance.scalar_results.len() as u64).to_le_bytes());
    for (target, values) in &provenance.scalar_results {
        hash_observable_target(h, target);
        h.update((values.len() as u64).to_le_bytes());
        for &v in values {
            h.update(v.to_le_bytes());
        }
    }
    h.update((provenance.tensor_demands.len() as u64).to_le_bytes());
    for (&tensor, targets) in &provenance.tensor_demands {
        h.update(tensor.to_le_bytes());
        h.update((targets.len() as u64).to_le_bytes());
        for target in targets {
            hash_observable_target(h, target);
        }
    }
    h.update((provenance.aliased_groups.len() as u64).to_le_bytes());
    for group in &provenance.aliased_groups {
        h.update((group.len() as u64).to_le_bytes());
        for target in group {
            hash_observable_target(h, target);
        }
    }
    h.update((provenance.weight_noise_by_target.len() as u64).to_le_bytes());
    for (target, noise) in &provenance.weight_noise_by_target {
        hash_observable_target(h, target);
        h.update(noise.get().to_bits().to_le_bytes());
    }
}

fn hash_checkpoint_key(h: &mut Sha256, key: &CheckpointKey) {
    h.update(key.step.to_le_bytes());
    h.update(key.call_occurrence.to_le_bytes());
    h.update(key.version.to_le_bytes());
    hash_observable_target(h, &key.target);
}

/// Joint reachable score-perturbation relation for certifying discrete-boundary
/// stability `z_i - z_j > sup(e_j - e_i)` across all `i in S, j notin S`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum JointScorePerturbation {
    /// Independent per-score intervals `e_i in [lo_i, hi_i]`:
    /// `sup(e_j - e_i) = hi_j - lo_i`.
    IndependentIntervals(Vec<(Finite, Finite)>),
    /// Correlated affine zonotope `e = center + Σ_r ξ_r * generators[r]` with
    /// `ξ_r in [-1, 1]`:
    /// `sup(e_j - e_i) = (center_j - center_i) + Σ_r |generators[r][j] - generators[r][i]|`.
    /// Common-mode shifts cancel identically (`sup(e_j - e_i) = 0`).
    CorrelatedZonotope {
        center: Vec<Finite>,
        generators: Vec<Vec<Finite>>,
    },
    /// Explicit pairwise upper bounds `sup_diff[j * n + i] >= sup(e_j - e_i)`.
    PairwiseUpper {
        n: usize,
        sup_diff: Vec<Finite>,
    },
}

impl JointScorePerturbation {
    /// Zero perturbation (`e_i = 0` for all `0..n`).
    pub fn zero(n: usize) -> Self {
        Self::CorrelatedZonotope {
            center: vec![Finite::from_finite(0.0); n],
            generators: Vec::new(),
        }
    }

    pub fn validate(&self) -> Result<usize, String> {
        match self {
            Self::IndependentIntervals(intervals) => {
                if intervals.is_empty() {
                    return Err("joint perturbation requires non-empty score domain".into());
                }
                for (idx, &(lo, hi)) in intervals.iter().enumerate() {
                    if lo.get() > hi.get() {
                        return Err(format!(
                            "perturbation interval {idx} inverted: {} > {}",
                            lo.get(),
                            hi.get()
                        ));
                    }
                }
                Ok(intervals.len())
            }
            Self::CorrelatedZonotope { center, generators } => {
                if center.is_empty() {
                    return Err("correlated zonotope requires non-empty score domain".into());
                }
                let n = center.len();
                for (g_idx, gen) in generators.iter().enumerate() {
                    if gen.len() != n {
                        return Err(format!(
                            "zonotope generator {g_idx} length {} disagrees with score dimension {n}",
                            gen.len()
                        ));
                    }
                }
                Ok(n)
            }
            Self::PairwiseUpper { n, sup_diff } => {
                if *n == 0 {
                    return Err("pairwise perturbation requires non-zero score dimension".into());
                }
                let expected = n
                    .checked_mul(*n)
                    .ok_or_else(|| "pairwise perturbation size overflow".to_string())?;
                if sup_diff.len() != expected {
                    return Err(format!(
                        "pairwise perturbation length {} disagrees with {n}x{n}",
                        sup_diff.len()
                    ));
                }
                Ok(*n)
            }
        }
    }

    fn sup_diff_exact(&self, j: usize, i: usize) -> Result<ExactDyadic, String> {
        match self {
            Self::IndependentIntervals(intervals) => {
                let hi_j = ExactDyadic::from_f64(intervals[j].1.get())?;
                let lo_i = ExactDyadic::from_f64(intervals[i].0.get())?;
                Ok(hi_j.sub(&lo_i))
            }
            Self::CorrelatedZonotope { center, generators } => {
                let cj = ExactDyadic::from_f64(center[j].get())?;
                let ci = ExactDyadic::from_f64(center[i].get())?;
                let mut acc = cj.sub(&ci);
                for gen in generators {
                    let gj = ExactDyadic::from_f64(gen[j].get())?;
                    let gi = ExactDyadic::from_f64(gen[i].get())?;
                    acc = acc.add(&gj.sub(&gi).abs());
                }
                Ok(acc)
            }
            Self::PairwiseUpper { n, sup_diff } => {
                ExactDyadic::from_f64(sup_diff[j * n + i].get())
            }
        }
    }
}

pub use crate::program::TieBreakLaw;

/// Sound certificate discharging a [`ValidityDomain::DiscreteBoundary`] crossing.
///
/// Can ONLY be constructed by proving top-$k$ joint score-perturbation stability
/// (`z_i - z_j > sup(e_j - e_i)`) or proving all reachable branch continuations.
/// An empirical pass can never construct a certificate or waive a mandatory
/// exact routing obligation.
#[derive(Clone, Debug, PartialEq)]
pub enum DiscreteBoundaryCertificate {
    /// Proved top-$k$ / argmax invariance under the joint perturbation relation:
    /// `z_i - z_j > sup(e_j - e_i)` for all `i in S, j notin S` (handling
    /// exact equality strictly according to `tie_law` and checking order within
    /// `S` when `order_within_selected_observable`).
    StableTopK {
        min_margin: f64,
        order_within_selected_certified: bool,
    },
    /// Stability failed or was not sought, and every reachable discrete branch
    /// continuation (`branch_count >= 1`) was independently proved inside the
    /// precision contract.
    AllReachableContinuationsProved { branch_count: usize },
}

impl DiscreteBoundaryCertificate {
    /// Certify top-$k$ / argmax stability for reference `scores` and selected
    /// indices `selected` under the joint perturbation relation `perturbation`.
    ///
    /// Uses exact arbitrary-precision dyadic arithmetic so floating-point
    /// rounding can never falsely certify stability at equality.
    pub fn certify_top_k(
        scores: &[f64],
        selected: &[usize],
        perturbation: &JointScorePerturbation,
        tie_law: crate::program::TieBreakLaw,
        order_within_selected_observable: bool,
    ) -> Result<Self, String> {
        let n = perturbation.validate()?;
        if scores.len() != n {
            return Err(format!(
                "score vector length {} disagrees with joint perturbation dimension {n}",
                scores.len()
            ));
        }
        if selected.is_empty() || selected.len() > n {
            return Err(format!(
                "selected set size {} invalid for {n} scores",
                selected.len()
            ));
        }
        let mut exact_scores = Vec::with_capacity(n);
        for (idx, &z) in scores.iter().enumerate() {
            if !z.is_finite() {
                return Err(format!(
                    "non-finite reference score {z} at index {idx} cannot certify discrete boundary"
                ));
            }
            exact_scores.push(ExactDyadic::from_f64(z)?);
        }
        let mut is_selected = vec![false; n];
        for &idx in selected {
            if idx >= n {
                return Err(format!("selected index {idx} out of bounds for {n} scores"));
            }
            if is_selected[idx] {
                return Err(format!("duplicate index {idx} in selected set"));
            }
            is_selected[idx] = true;
        }

        let mut min_margin = f64::INFINITY;
        let mut check_pair = |winner: usize, loser: usize| -> Result<(), String> {
            let gap = exact_scores[winner].sub(&exact_scores[loser]);
            let sup_err = perturbation.sup_diff_exact(loser, winner)?;
            match gap.cmp_exact(&sup_err) {
                std::cmp::Ordering::Greater => {
                    let margin = gap.sub(&sup_err).to_f64_approx().max(0.0);
                    if margin < min_margin {
                        min_margin = margin;
                    }
                    Ok(())
                }
                std::cmp::Ordering::Equal => {
                    let tie_safe = match tie_law {
                        crate::program::TieBreakLaw::LowestIndex => winner < loser,
                        crate::program::TieBreakLaw::HighestIndex => winner > loser,
                        crate::program::TieBreakLaw::AnyTyingIndex => false,
                    };
                    if tie_safe {
                        min_margin = 0.0;
                        Ok(())
                    } else {
                        Err(format!(
                            "discrete boundary tie between selected {winner} and {loser} not certified under {tie_law:?}"
                        ))
                    }
                }
                std::cmp::Ordering::Less => Err(format!(
                    "discrete boundary unstable: z[{winner}] - z[{loser}] = {} <= sup(e[{loser}] - e[{winner}]) = {}",
                    gap.to_f64_approx(),
                    sup_err.to_f64_approx(),
                )),
            }
        };

        for &i in selected {
            for j in 0..n {
                if !is_selected[j] {
                    check_pair(i, j)?;
                }
            }
        }
        if order_within_selected_observable {
            for a in 0..selected.len() {
                for b in (a + 1)..selected.len() {
                    check_pair(selected[a], selected[b])?;
                }
            }
        }
        if !min_margin.is_finite() {
            min_margin = 0.0;
        }
        Ok(Self::StableTopK {
            min_margin,
            order_within_selected_certified: order_within_selected_observable,
        })
    }

    /// Certify that all reachable branch continuations across the discrete
    /// boundary were independently proved inside the precision contract.
    pub fn all_continuations_proved(branch_count: usize) -> Result<Self, String> {
        if branch_count == 0 {
            return Err("all_continuations_proved requires branch_count >= 1".into());
        }
        Ok(Self::AllReachableContinuationsProved { branch_count })
    }
}

#[derive(Clone, Debug, PartialEq)]
struct DiscreteBoundaryRecord {
    reason: String,
    mandatory_exact_routing: bool,
    certificate: Option<DiscreteBoundaryCertificate>,
}

/// Authoritative per-checkpoint admission ledger that retains every declared
/// subject's own logical denominator, exact-status obligation, and explicit
/// [`ValidityDomain`] across nested calls and multi-step trajectories.
///
/// Soundness invariants:
/// - Declarations are fixed independently of the candidate; an omitted
///   checkpoint always fails closed.
/// - Every numerical checkpoint is evaluated strictly on its own
///   [`LogicalUseDenominator`] and bound provenance; a wider or later checkpoint
///   can never absorb or excuse a failed intermediate checkpoint.
/// - Exact status / fault predicates never inherit an RMS budget.
/// - Crossing a discrete routing/argmax/top-k boundary permanently records a
///   [`ValidityDomain::DiscreteBoundary`]; [`Self::verify`] fails closed unless
///   every recorded boundary carries a sound [`DiscreteBoundaryCertificate`].
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointLedger {
    contract: PrecisionContract,
    provenance: DeclaredProvenance,
    validity: ValidityDomain,
    discrete_boundaries: BTreeMap<String, DiscreteBoundaryRecord>,
    declared: BTreeMap<CheckpointKey, CheckpointExpectation>,
    observed: BTreeMap<CheckpointKey, CheckpointObservation>,
}

impl CheckpointLedger {
    pub fn new(contract: PrecisionContract, provenance: DeclaredProvenance) -> Self {
        Self {
            contract,
            provenance,
            validity: ValidityDomain::ContinuousAffine,
            discrete_boundaries: BTreeMap::new(),
            declared: BTreeMap::new(),
            observed: BTreeMap::new(),
        }
    }

    pub fn contract(&self) -> &PrecisionContract {
        &self.contract
    }

    pub fn provenance(&self) -> &DeclaredProvenance {
        &self.provenance
    }

    pub fn validity_domain(&self) -> &ValidityDomain {
        &self.validity
    }

    /// Monotonically record an uncertified discrete routing/argmax/top-k
    /// boundary. [`Self::verify`] fails closed until a sound
    /// [`DiscreteBoundaryCertificate`] is attached via
    /// [`Self::certify_discrete_boundary`].
    pub fn mark_discrete_boundary(
        &mut self,
        site: impl Into<String>,
        reason: impl Into<String>,
    ) {
        let mandatory = self.contract.is_exact() || self.contract.has_any_exact_observable();
        self.record_discrete_boundary_internal(site.into(), reason.into(), mandatory);
    }

    /// Record a discrete boundary whose routing decision carries a mandatory
    /// exact obligation (an empirical pass can never waive it).
    pub fn mark_mandatory_exact_discrete_boundary(
        &mut self,
        site: impl Into<String>,
        reason: impl Into<String>,
    ) {
        self.record_discrete_boundary_internal(site.into(), reason.into(), true);
    }

    fn record_discrete_boundary_internal(
        &mut self,
        site: String,
        reason: String,
        mandatory_exact_routing: bool,
    ) {
        let next = ValidityDomain::DiscreteBoundary {
            site: site.clone(),
            reason: reason.clone(),
        };
        self.validity = self.validity.join(&next);
        self.discrete_boundaries
            .entry(site)
            .and_modify(|rec| {
                rec.reason = reason.clone();
                rec.mandatory_exact_routing |= mandatory_exact_routing;
                rec.certificate = None;
            })
            .or_insert(DiscreteBoundaryRecord {
                reason,
                mandatory_exact_routing,
                certificate: None,
            });
    }

    /// Attach a proved [`DiscreteBoundaryCertificate`] to a previously marked
    /// discrete boundary `site`.
    pub fn certify_discrete_boundary(
        &mut self,
        site: &str,
        certificate: DiscreteBoundaryCertificate,
    ) -> Result<(), String> {
        let Some(entry) = self.discrete_boundaries.get_mut(site) else {
            return Err(format!(
                "cannot certify discrete boundary '{site}': site was not recorded"
            ));
        };
        entry.certificate = Some(certificate);
        Ok(())
    }

    /// Reject any attempt to waive a discrete boundary via an empirical-only
    /// pass without a stability or continuation proof. Mandatory exact routing
    /// obligations can NEVER be waived empirically.
    pub fn attempt_empirical_waiver(&self, site: &str) -> Result<(), String> {
        let Some(entry) = self.discrete_boundaries.get(site) else {
            return Err(format!("discrete boundary '{site}' was not recorded"));
        };
        if entry.mandatory_exact_routing {
            return Err(format!(
                "discrete boundary '{site}' carries a mandatory exact routing obligation; an empirical pass cannot waive it"
            ));
        }
        Err(format!(
            "discrete boundary '{site}' remains uncertified; certify joint score-perturbation stability or prove all reachable continuations"
        ))
    }

    /// Monotonically incorporate another [`ValidityDomain`] into this ledger.
    pub fn join_validity(&mut self, domain: &ValidityDomain) {
        if let ValidityDomain::DiscreteBoundary { site, reason } = domain {
            let mandatory = self.contract.is_exact() || self.contract.has_any_exact_observable();
            self.record_discrete_boundary_internal(site.clone(), reason.clone(), mandatory);
        } else {
            self.validity = self.validity.join(domain);
        }
    }

    /// Canonical SHA-256 digest of this ledger's contract, provenance,
    /// validity domain, and declared/observed checkpoints.
    pub fn stable_digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"seismic.checkpoint_ledger.v1");
        hash_precision_contract(&mut h, &self.contract);
        hash_declared_provenance(&mut h, &self.provenance);
        hash_validity_domain(&mut h, &self.validity);
        h.update((self.discrete_boundaries.len() as u64).to_le_bytes());
        for (site, rec) in &self.discrete_boundaries {
            h.update((site.len() as u64).to_le_bytes());
            h.update(site.as_bytes());
            h.update((rec.reason.len() as u64).to_le_bytes());
            h.update(rec.reason.as_bytes());
            h.update([u8::from(rec.mandatory_exact_routing)]);
            match &rec.certificate {
                None => h.update([0u8]),
                Some(DiscreteBoundaryCertificate::StableTopK {
                    min_margin,
                    order_within_selected_certified,
                }) => {
                    h.update([1u8]);
                    h.update(min_margin.to_bits().to_le_bytes());
                    h.update([u8::from(*order_within_selected_certified)]);
                }
                Some(DiscreteBoundaryCertificate::AllReachableContinuationsProved {
                    branch_count,
                }) => {
                    h.update([2u8]);
                    h.update((*branch_count as u64).to_le_bytes());
                }
            }
        }
        h.update((self.declared.len() as u64).to_le_bytes());
        for (key, expectation) in &self.declared {
            hash_checkpoint_key(&mut h, key);
            match expectation {
                CheckpointExpectation::Numerical {
                    activation,
                    extra_bounds,
                    weight_noise,
                } => {
                    h.update([0u8]);
                    h.update(activation.name().as_bytes());
                    h.update([u8::from(extra_bounds.is_some())]);
                    if let Some(bounds) = extra_bounds {
                        h.update((bounds.len() as u64).to_le_bytes());
                        for bound in bounds {
                            hash_precision_bound(&mut h, bound);
                        }
                    }
                    h.update([u8::from(weight_noise.is_some())]);
                    if let Some(noise) = weight_noise {
                        h.update(noise.get().to_bits().to_le_bytes());
                    }
                }
                CheckpointExpectation::ExactStatus { expected } => {
                    h.update([1u8]);
                    h.update(expected.to_le_bytes());
                }
            }
        }
        h.update((self.observed.len() as u64).to_le_bytes());
        for (key, observation) in &self.observed {
            hash_checkpoint_key(&mut h, key);
            match observation {
                CheckpointObservation::Numerical(summary) => {
                    h.update([0u8]);
                    match summary.report {
                        ErrorReport::Exact => h.update([0u8]),
                        ErrorReport::Measured {
                            relative_rms,
                            max_abs,
                            exact_invariants_hold,
                        } => {
                            h.update([1u8]);
                            h.update(relative_rms.to_bits().to_le_bytes());
                            h.update(max_abs.to_bits().to_le_bytes());
                            h.update([u8::from(exact_invariants_hold)]);
                        }
                        ErrorReport::Bounded {
                            max_relative_rms,
                            exact_invariants_hold,
                        } => {
                            h.update([2u8]);
                            h.update(max_relative_rms.to_bits().to_le_bytes());
                            h.update([u8::from(exact_invariants_hold)]);
                        }
                        ErrorReport::Unmeasured => h.update([3u8]),
                    }
                    if let Some(denom) = summary.logical_denominator() {
                        h.update([1u8]);
                        h.update(denom.reference.reference_digest);
                        h.update(denom.reference.reference_power.to_bits().to_le_bytes());
                        h.update(denom.reference.cell_power.to_bits().to_le_bytes());
                        h.update(denom.error_power.to_bits().to_le_bytes());
                    } else {
                        h.update([0u8]);
                    }
                }
                CheckpointObservation::ExactStatus(actual) => {
                    h.update([1u8]);
                    h.update(actual.to_le_bytes());
                }
            }
        }
        h.finalize().into()
    }

    pub fn declared_count(&self) -> usize {
        self.declared.len()
    }

    /// Declare a floating-point checkpoint evaluated on `key.target`'s own
    /// logical domain and reference denominator.
    pub fn declare_numerical(
        &mut self,
        key: CheckpointKey,
        activation: crate::types::DType,
        extra_bounds: Option<NonEmptyBounds>,
        weight_noise: Option<Finite>,
    ) -> Result<(), String> {
        if !key.target.is_concrete() {
            return Err("checkpoint target must be concrete".into());
        }
        if self.declared.contains_key(&key) {
            return Err(format!("duplicate checkpoint declaration for {key:?}"));
        }
        self.declared.insert(
            key,
            CheckpointExpectation::Numerical {
                activation,
                extra_bounds,
                weight_noise,
            },
        );
        Ok(())
    }

    /// Declare an exact discrete status / fault checkpoint that must match
    /// `expected` exactly and can never inherit an RMS budget.
    pub fn declare_exact_status(
        &mut self,
        key: CheckpointKey,
        expected: i64,
    ) -> Result<(), String> {
        if !key.target.is_concrete() {
            return Err("checkpoint target must be concrete".into());
        }
        if self.declared.contains_key(&key) {
            return Err(format!("duplicate checkpoint declaration for {key:?}"));
        }
        self.declared
            .insert(key, CheckpointExpectation::ExactStatus { expected });
        Ok(())
    }

    /// Record a completed numerical comparison for `key`. Refuses undeclared
    /// keys, duplicate overwrites, unestablished evidence, or observations
    /// measured against a different target or activation format.
    pub fn record_numerical(
        &mut self,
        key: &CheckpointKey,
        summary: MeasuredErrorSummary,
    ) -> Result<(), String> {
        let Some(CheckpointExpectation::Numerical { activation, .. }) = self.declared.get(key)
        else {
            return Err(format!("no numerical checkpoint declared for {key:?}"));
        };
        if self.observed.contains_key(key) {
            return Err(format!("checkpoint {key:?} was already recorded"));
        }
        if !summary.covers(&key.target) {
            return Err(format!(
                "measured summary does not cover checkpoint target {:?}",
                key.target
            ));
        }
        let Some(denom) = summary.logical_denominator() else {
            return Err(format!(
                "checkpoint {key:?} requires local logical denominator evidence"
            ));
        };
        if denom.reference.activation != *activation {
            return Err(format!(
                "checkpoint {key:?} expects {:?} activation, got {:?}",
                activation, denom.reference.activation
            ));
        }
        self.observed
            .insert(key.clone(), CheckpointObservation::Numerical(summary));
        Ok(())
    }

    /// Record an observed discrete status / fault verdict for `key`.
    pub fn record_exact_status(&mut self, key: &CheckpointKey, actual: i64) -> Result<(), String> {
        let Some(CheckpointExpectation::ExactStatus { .. }) = self.declared.get(key) else {
            return Err(format!("no exact-status checkpoint declared for {key:?}"));
        };
        if self.observed.contains_key(key) {
            return Err(format!("checkpoint {key:?} was already recorded"));
        }
        self.observed
            .insert(key.clone(), CheckpointObservation::ExactStatus(actual));
        Ok(())
    }

    /// Retrieve the retained logical denominator for a recorded numerical checkpoint.
    pub fn denominator(&self, key: &CheckpointKey) -> Option<LogicalUseDenominator> {
        match self.observed.get(key) {
            Some(CheckpointObservation::Numerical(summary)) => summary.logical_denominator(),
            _ => None,
        }
    }

    /// Authoritatively verify EVERY declared checkpoint on its own logical
    /// denominator and exact-status obligation. Fails closed on an empty ledger
    /// or any missing, mismatched, or violated checkpoint.
    pub fn verify(&self) -> Result<(), Vec<CheckpointFailure>> {
        if self.declared.is_empty() {
            return Err(vec![CheckpointFailure::EmptyLedger]);
        }
        let mut failures = Vec::new();
        for (key, expectation) in &self.declared {
            let Some(observation) = self.observed.get(key) else {
                failures.push(CheckpointFailure::MissingObservation(key.clone()));
                continue;
            };
            match (expectation, observation) {
                (
                    CheckpointExpectation::ExactStatus { expected },
                    CheckpointObservation::ExactStatus(actual),
                ) => {
                    if actual != expected {
                        failures.push(CheckpointFailure::StatusMismatch {
                            key: key.clone(),
                            expected: *expected,
                            actual: *actual,
                        });
                    }
                }
                (
                    CheckpointExpectation::Numerical {
                        activation,
                        extra_bounds,
                        weight_noise,
                    },
                    CheckpointObservation::Numerical(summary),
                ) => {
                    if !summary.covers(&key.target) {
                        failures.push(CheckpointFailure::DomainMismatch {
                            key: key.clone(),
                            reason: "observation target does not match checkpoint target".into(),
                        });
                        continue;
                    }
                    let Some(denominator) = summary.logical_denominator() else {
                        failures.push(CheckpointFailure::UnestablishedEvidence(key.clone()));
                        continue;
                    };
                    if denominator.reference.activation != *activation {
                        failures.push(CheckpointFailure::DomainMismatch {
                            key: key.clone(),
                            reason: format!(
                                "activation mismatch: expected {:?}, got {:?}",
                                activation, denominator.reference.activation
                            ),
                        });
                        continue;
                    }
                    let Some(relative_rms) = summary.established_relative_rms() else {
                        failures.push(CheckpointFailure::UnestablishedEvidence(key.clone()));
                        continue;
                    };
                    let mut bounds = self.contract.bounds_for(&key.target);
                    if let Some(extra) = extra_bounds {
                        bounds.require(extra);
                    }
                    let effective_weight = match (
                        weight_noise.map(Finite::get),
                        self.provenance.weight_noise_for(&key.target),
                    ) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    let ok = bounds
                        .iter()
                        .all(|bound| bound.satisfied_by(effective_weight, summary));
                    if !ok {
                        failures.push(CheckpointFailure::BoundViolated {
                            key: key.clone(),
                            denominator,
                            relative_rms,
                        });
                    }
                }
                _ => failures.push(CheckpointFailure::DomainMismatch {
                    key: key.clone(),
                    reason: "observation kind disagrees with checkpoint declaration".into(),
                }),
            }
        }
        for (site, rec) in &self.discrete_boundaries {
            if rec.certificate.is_none() {
                failures.push(CheckpointFailure::DiscreteBoundaryUncertified {
                    site: site.clone(),
                    reason: rec.reason.clone(),
                });
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures)
        }
    }

    /// Verify both every declared checkpoint AND that the ledger remains within
    /// [`ValidityDomain::ContinuousAffine`] (or every crossed discrete boundary
    /// is explicitly certified). Fails closed with
    /// [`CheckpointFailure::DiscreteBoundaryUncertified`] when any discrete
    /// routing/argmax/top-k boundary was crossed without certification.
    pub fn verify_affine_closure(&self) -> Result<(), Vec<CheckpointFailure>> {
        let mut failures = match self.verify() {
            Ok(()) => Vec::new(),
            Err(existing) => existing,
        };
        if let ValidityDomain::DiscreteBoundary { site, reason } = &self.validity {
            let certified = self
                .discrete_boundaries
                .get(site)
                .is_some_and(|rec| rec.certificate.is_some());
            let already_reported = failures.iter().any(|f| {
                matches!(
                    f,
                    CheckpointFailure::DiscreteBoundaryUncertified { site: s, .. } if s == site
                )
            });
            if !certified && !already_reported {
                failures.push(CheckpointFailure::DiscreteBoundaryUncertified {
                    site: site.clone(),
                    reason: reason.clone(),
                });
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(failures)
        }
    }
}

/// Physical backing storage identifier for affine residual provenance.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct StorageId(pub u64);

/// Non-empty half-open bit range `[start, end)` within a physical storage
/// buffer. Empty or inverted ranges (`start >= end`) are unrepresentable.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct BitRange {
    start: u64,
    end: u64,
}

impl BitRange {
    pub fn new(start: u64, end: u64) -> Result<Self, String> {
        if start >= end {
            return Err(format!(
                "bit range must be non-empty (start < end), got [{start}, {end})"
            ));
        }
        Ok(Self { start, end })
    }

    pub fn from_bytes(byte_offset: u64, byte_len: u64) -> Result<Self, String> {
        let start = byte_offset
            .checked_mul(8)
            .ok_or_else(|| "bit range start overflow".to_string())?;
        let bits = byte_len
            .checked_mul(8)
            .ok_or_else(|| "bit range length overflow".to_string())?;
        let end = start
            .checked_add(bits)
            .ok_or_else(|| "bit range end overflow".to_string())?;
        Self::new(start, end)
    }

    pub const fn start(self) -> u64 {
        self.start
    }

    pub const fn end(self) -> u64 {
        self.end
    }

    pub const fn len_bits(self) -> u64 {
        self.end - self.start
    }

    pub const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Physical perturbation origin keyed by `(storage, version, bit_range)`.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct PhysicalStorageKey {
    pub storage: StorageId,
    pub version: u64,
    pub bit_range: BitRange,
}

impl PhysicalStorageKey {
    pub const fn new(storage: StorageId, version: u64, bit_range: BitRange) -> Self {
        Self {
            storage,
            version,
            bit_range,
        }
    }

    pub const fn overlaps(self, other: Self) -> bool {
        self.storage.0 == other.storage.0
            && self.version == other.version
            && self.bit_range.overlaps(other.bit_range)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExactDyadic {
    mantissa: BigInt,
    exp2: i32,
}

impl ExactDyadic {
    fn zero() -> Self {
        Self {
            mantissa: BigInt::zero(),
            exp2: 0,
        }
    }

    fn normalize(mut self) -> Self {
        if self.mantissa.is_zero() {
            self.exp2 = 0;
            return self;
        }
        if let Some(tz) = self.mantissa.trailing_zeros() {
            if tz > 0 {
                self.mantissa >>= tz as usize;
                self.exp2 += tz as i32;
            }
        }
        self
    }

    fn from_f64(value: f64) -> Result<Self, String> {
        if !value.is_finite() {
            return Err(format!("non-finite value {value} in affine residual"));
        }
        if value == 0.0 {
            return Ok(Self::zero());
        }
        let bits = value.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mut mag, mut exp2) = if exp_bits == 0 {
            (frac, -1074)
        } else {
            ((1u64 << 52) | frac, exp_bits - 1023 - 52)
        };
        let tz = mag.trailing_zeros();
        mag >>= tz;
        exp2 += tz as i32;
        let mantissa = if neg {
            -BigInt::from(mag)
        } else {
            BigInt::from(mag)
        };
        Ok(Self { mantissa, exp2 })
    }

    fn add(&self, other: &Self) -> Self {
        if self.mantissa.is_zero() {
            return other.clone();
        }
        if other.mantissa.is_zero() {
            return self.clone();
        }
        let summed = if self.exp2 == other.exp2 {
            Self {
                mantissa: &self.mantissa + &other.mantissa,
                exp2: self.exp2,
            }
        } else if self.exp2 > other.exp2 {
            let shift = (self.exp2 - other.exp2) as usize;
            Self {
                mantissa: (&self.mantissa << shift) + &other.mantissa,
                exp2: other.exp2,
            }
        } else {
            let shift = (other.exp2 - self.exp2) as usize;
            Self {
                mantissa: &self.mantissa + (&other.mantissa << shift),
                exp2: self.exp2,
            }
        };
        summed.normalize()
    }

    fn mul(&self, other: &Self) -> Self {
        if self.mantissa.is_zero() || other.mantissa.is_zero() {
            return Self::zero();
        }
        Self {
            mantissa: &self.mantissa * &other.mantissa,
            exp2: self.exp2 + other.exp2,
        }
        .normalize()
    }

    fn sub(&self, other: &Self) -> Self {
        let neg = Self {
            mantissa: -&other.mantissa,
            exp2: other.exp2,
        };
        self.add(&neg)
    }

    fn abs(&self) -> Self {
        if self.mantissa.sign() == Sign::Minus {
            Self {
                mantissa: -&self.mantissa,
                exp2: self.exp2,
            }
        } else {
            self.clone()
        }
    }

    fn cmp_exact(&self, other: &Self) -> std::cmp::Ordering {
        let diff = self.sub(other);
        match diff.mantissa.sign() {
            Sign::Minus => std::cmp::Ordering::Less,
            Sign::NoSign => std::cmp::Ordering::Equal,
            Sign::Plus => std::cmp::Ordering::Greater,
        }
    }

    fn to_nonneg_rational(&self) -> Result<(BigUint, BigUint), String> {
        if self.mantissa.sign() == Sign::Minus {
            return Err("expected non-negative dyadic rational".into());
        }
        let mag = self.mantissa.magnitude().clone();
        if mag.is_zero() {
            return Ok((BigUint::zero(), BigUint::from(1u8)));
        }
        if self.exp2 >= 0 {
            Ok((mag << (self.exp2 as usize), BigUint::from(1u8)))
        } else {
            Ok((mag, BigUint::from(1u8) << ((-self.exp2) as usize)))
        }
    }

    fn to_f64_approx(&self) -> f64 {
        if self.mantissa.is_zero() {
            return 0.0;
        }
        let sign = if self.mantissa.sign() == Sign::Minus {
            -1.0
        } else {
            1.0
        };
        let mag = self.mantissa.magnitude();
        let bits = mag.bits();
        let shift = bits.saturating_sub(53);
        let shifted = mag >> shift;
        let top = shifted
            .iter_u64_digits()
            .next()
            .expect("non-zero magnitude has a u64 digit");
        let total_exp = i64::from(self.exp2) + shift as i64;
        sign * scale_f64_pow2(top as f64, total_exp)
    }
}

fn scale_f64_pow2(mut value: f64, mut exp2: i64) -> f64 {
    if value == 0.0 {
        return 0.0;
    }
    if exp2 > 2048 {
        return value.signum() * f64::INFINITY;
    }
    if exp2 < -2048 {
        return 0.0;
    }
    while exp2 > 1023 {
        value *= 2.0_f64.powi(1023);
        exp2 -= 1023;
    }
    while exp2 < -1022 {
        value *= 2.0_f64.powi(-1022);
        exp2 += 1022;
    }
    value * 2.0_f64.powi(exp2 as i32)
}

fn rational_to_f64_approx(num: &BigUint, den: &BigUint) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    let num_bits = num.bits() as i64;
    let den_bits = den.bits() as i64;
    // Align so quotient has ~60 significant bits.
    let scale = 60 - (num_bits - den_bits);
    let q = if scale >= 0 {
        (num << (scale as usize)) / den
    } else {
        num / (den << ((-scale) as usize))
    };
    let q_bits = q.bits();
    let shift = q_bits.saturating_sub(53);
    let top = (q >> shift).iter_u64_digits().next().unwrap_or(0);
    scale_f64_pow2(top as f64, shift as i64 - scale)
}

fn rational_to_f64_upper(num: &BigUint, den: &BigUint) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    let mut x = rational_to_f64_approx(num, den).max(0.0);
    for _ in 0..8 {
        if !x.is_finite() {
            return f64::INFINITY;
        }
        let (x_num, x_den) = ExactDyadic::from_f64(x)
            .expect("finite x")
            .to_nonneg_rational()
            .expect("nonneg x");
        if &x_num * den >= num * &x_den {
            return x;
        }
        x = x.next_up();
    }
    f64::INFINITY
}

fn rational_to_f64_lower(num: &BigUint, den: &BigUint) -> f64 {
    if num.is_zero() {
        return 0.0;
    }
    let mut x = rational_to_f64_approx(num, den).max(0.0);
    if !x.is_finite() {
        x = f64::MAX;
    }
    for _ in 0..8 {
        if x == 0.0 {
            return 0.0;
        }
        let (x_num, x_den) = ExactDyadic::from_f64(x)
            .expect("finite x")
            .to_nonneg_rational()
            .expect("nonneg x");
        if &x_num * den <= num * &x_den {
            return x;
        }
        x = x.next_down();
    }
    0.0
}

/// Exact rational fidelity-margin test for the canonical default margin
/// (`MARGIN_BITS = 1.85 = 37/20`):
///
/// `ε <= 2^(-1.85) * sqrt(b_model)` with `q = ε² = E/P` and `M = b_model²`
/// is equivalent to the exact integer inequality
/// `2^37 * q^10 <= M^5`, i.e., `2^37 * q_num^10 * m_den^5 <= m_num^5 * q_den^10`.
///
/// Returns `false` if either denominator is zero.
pub fn fidelity_margin_default_exact_rational(
    q_num: &BigUint,
    q_den: &BigUint,
    m_num: &BigUint,
    m_den: &BigUint,
) -> bool {
    if q_den.is_zero() || m_den.is_zero() {
        return false;
    }
    if q_num.is_zero() {
        return true;
    }
    let lhs = (q_num.pow(10) * m_den.pow(5)) << 37usize;
    let rhs = m_num.pow(5) * q_den.pow(10);
    lhs <= rhs
}

/// Sound fidelity-margin verification for arbitrary [`FidelityMargin`]:
/// uses the exact rational check `2^37 * q^10 <= M^5` on the canonical default
/// margin (`1.85` bits), exact `BigUint` on half-integer margins, and certified
/// outward-rounded bounds otherwise (never falsely admitting a violation).
fn check_fidelity_margin_rational(
    margin: FidelityMargin,
    q_num: &BigUint,
    q_den: &BigUint,
    m_num: &BigUint,
    m_den: &BigUint,
) -> bool {
    if q_den.is_zero() || m_den.is_zero() {
        return false;
    }
    if q_num.is_zero() {
        return true;
    }
    if margin.margin_bits == FidelityMargin::CANONICAL.margin_bits {
        return fidelity_margin_default_exact_rational(q_num, q_den, m_num, m_den);
    }
    let two_m = 2.0 * margin.margin_bits.get();
    if two_m.is_finite() && two_m.fract() == 0.0 && two_m.abs() <= 512.0 {
        let k = two_m as i32;
        // q <= 2^(-k) * sqrt(M)  <=>  (2^k * q)^2 <= M
        let q2_md = q_num.pow(2) * m_den;
        let mn_qd2 = m_num * q_den.pow(2);
        return if k >= 0 {
            (q2_md << (2 * k as usize)) <= mn_qd2
        } else {
            q2_md <= (mn_qd2 << (2 * (-k) as usize))
        };
    }
    // Sound outward-rounded bound for general real margin_bits:
    // prove q_hi <= (2^(-2m))_lo * sqrt(M_lo)_lo.
    let q_hi = rational_to_f64_upper(q_num, q_den);
    if !q_hi.is_finite() {
        return false;
    }
    let m_lo = rational_to_f64_lower(m_num, m_den);
    let mut sqrt_m_lo = m_lo.sqrt();
    while sqrt_m_lo > 0.0 {
        let sq = ExactDyadic::from_f64(sqrt_m_lo)
            .expect("finite sqrt_m_lo");
        let (sq_num, sq_den) = sq
            .mul(&sq)
            .to_nonneg_rational()
            .expect("nonneg square");
        if &sq_num * m_den <= m_num * &sq_den {
            break;
        }
        sqrt_m_lo = sqrt_m_lo.next_down();
    }
    let exp = -2.0 * margin.margin_bits.get();
    if !exp.is_finite() || exp < -1074.0 {
        return false;
    }
    let k = exp.floor();
    let frac = exp - k;
    let mut pow2_frac_lo = frac.exp2();
    for _ in 0..4 {
        pow2_frac_lo = pow2_frac_lo.next_down().max(0.0);
    }
    let scale_lo = scale_f64_pow2(pow2_frac_lo, k as i64).next_down().max(0.0);
    let rhs_lo = (scale_lo * sqrt_m_lo).next_down().max(0.0);
    rhs_lo.is_finite() && q_hi <= rhs_lo
}

/// Exact power decomposition of a propagated affine residual `e = Σ v_i`:
/// `E = Σ ||v_i||² + 2 Σ_{i<j} v_iᵀv_j`.
#[derive(Clone, Debug, PartialEq)]
pub struct AffinePowerBreakdown {
    /// Independent-error diagonal sum `Σ_i ||v_i||²`.
    pub diagonal_power: f64,
    /// Signed correlation cross term `2 Σ_{i<j} v_iᵀv_j` (positive for
    /// constructive correlation, negative for opposing cancellation).
    pub cross_term_power: f64,
    /// Exact total squared error power `E = ||Σ_i v_i||² = diagonal + cross`.
    pub total_power: f64,
    /// Transitive overlap components among active physical storage keys on the
    /// same `(storage, version)`.
    pub overlap_chains: Vec<Vec<PhysicalStorageKey>>,
    /// Validity scope of this propagated residual.
    pub validity: ValidityDomain,
}

/// Result of checking a propagated [`AffineResidualPropagator`] against a
/// [`FidelityMargin`].
#[derive(Clone, Debug, PartialEq)]
pub enum AffineVerificationVerdict {
    /// Residual stays within [`ValidityDomain::ContinuousAffine`] AND satisfies
    /// the fidelity-margin bound (exact rational `2^37 q^10 <= M^5` on default
    /// `1.85` bits; sound outward bounds otherwise).
    Certified {
        breakdown: AffinePowerBreakdown,
    },
    /// Residual violates the fidelity-margin bound within its affine segment.
    Violated {
        breakdown: AffinePowerBreakdown,
    },
    /// Path crossed a discrete routing/argmax/top-k boundary; affine closure
    /// CANNOT certify the result regardless of the local affine norm. Empirical
    /// verification (`--yardstick-perturbed`) with natural unforced routing is
    /// required.
    RequiresEmpiricalYardstick {
        site: String,
        reason: String,
        affine_power_within_margin: bool,
        breakdown: AffinePowerBreakdown,
    },
}

impl AffineVerificationVerdict {
    pub const fn is_certified(&self) -> bool {
        matches!(self, Self::Certified { .. })
    }
}

/// Correlated affine residual propagator (`e' = A e + d`) keyed by physical
/// `(StorageId, version, bit_range)` with explicit [`ValidityDomain`] scoping.
///
/// Soundness invariants:
/// - Shared perturbations keyed by the same [`PhysicalStorageKey`] are combined
///   linearly BEFORE squaring, never treated as independent local errors.
/// - Exact total error power includes full cross terms:
///   `E = Σ_i ||v_i||² + 2 Σ_{i<j} v_iᵀv_j`.
/// - Transitive overlap chains on `(storage, version)` are preserved explicitly.
/// - Any discrete routing, argmax, or top-k boundary permanently downgrades the
///   propagator to [`ValidityDomain::DiscreteBoundary`], preventing silent
///   affine certification across discontinuous operator/state switches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AffineResidualPropagator {
    dim: usize,
    terms: BTreeMap<PhysicalStorageKey, Vec<ExactDyadic>>,
    validity: ValidityDomain,
}

impl AffineResidualPropagator {
    pub fn new(dim: usize) -> Result<Self, String> {
        if dim == 0 {
            return Err("affine residual dimension must be non-zero".into());
        }
        Ok(Self {
            dim,
            terms: BTreeMap::new(),
            validity: ValidityDomain::ContinuousAffine,
        })
    }

    pub const fn dim(&self) -> usize {
        self.dim
    }

    pub fn validity_domain(&self) -> &ValidityDomain {
        &self.validity
    }

    pub fn term_count(&self) -> usize {
        self.terms.len()
    }

    /// Approximate `f64` view of every tracked physical source's propagated
    /// residual vector `v_k`.
    pub fn terms_f64(&self) -> BTreeMap<PhysicalStorageKey, Vec<f64>> {
        self.terms
            .iter()
            .map(|(&k, vec)| (k, vec.iter().map(ExactDyadic::to_f64_approx).collect()))
            .collect()
    }

    /// Inject an additive perturbation `delta` attributed to physical `source`.
    /// Multiple uses of the same physical `source` sum linearly before squaring.
    pub fn inject(&mut self, source: PhysicalStorageKey, delta: &[f64]) -> Result<(), String> {
        if delta.len() != self.dim {
            return Err(format!(
                "perturbation length {} disagrees with residual dimension {}",
                delta.len(),
                self.dim
            ));
        }
        let exact: Vec<ExactDyadic> = delta
            .iter()
            .map(|&x| ExactDyadic::from_f64(x))
            .collect::<Result<_, _>>()?;
        match self.terms.get_mut(&source) {
            Some(existing) => {
                for (acc, addend) in existing.iter_mut().zip(exact.iter()) {
                    *acc = acc.add(addend);
                }
            }
            None => {
                self.terms.insert(source, exact);
            }
        }
        Ok(())
    }

    /// Propagate this residual through an affine map `e' = A e + d`, where
    /// `matrix_row_major` is an `out_dim x self.dim` row-major linear operator.
    /// Preserves every source's [`PhysicalStorageKey`] and carries forward
    /// [`Self::validity_domain`].
    pub fn apply_affine(
        &self,
        matrix_row_major: &[f64],
        out_dim: usize,
        additive_source: Option<(PhysicalStorageKey, &[f64])>,
    ) -> Result<Self, String> {
        if out_dim == 0 {
            return Err("affine output dimension must be non-zero".into());
        }
        let expected_len = out_dim
            .checked_mul(self.dim)
            .ok_or_else(|| "affine matrix size overflow".to_string())?;
        if matrix_row_major.len() != expected_len {
            return Err(format!(
                "affine matrix has {} entries, expected {} ({}x{})",
                matrix_row_major.len(),
                expected_len,
                out_dim,
                self.dim
            ));
        }
        let matrix: Vec<ExactDyadic> = matrix_row_major
            .iter()
            .map(|&x| ExactDyadic::from_f64(x))
            .collect::<Result<_, _>>()?;

        let mut next = Self {
            dim: out_dim,
            terms: BTreeMap::new(),
            validity: self.validity.clone(),
        };
        for (&source, vec) in &self.terms {
            let mut mapped = Vec::with_capacity(out_dim);
            for row in 0..out_dim {
                let mut sum = ExactDyadic::zero();
                let base = row * self.dim;
                for col in 0..self.dim {
                    sum = sum.add(&matrix[base + col].mul(&vec[col]));
                }
                mapped.push(sum);
            }
            next.terms.insert(source, mapped);
        }
        if let Some((source, delta)) = additive_source {
            next.inject(source, delta)?;
        }
        Ok(next)
    }

    /// Propagate through scalar recurrence `e' = gain * e + d`.
    pub fn apply_scale(
        &self,
        gain: f64,
        additive_source: Option<(PhysicalStorageKey, &[f64])>,
    ) -> Result<Self, String> {
        let factor = ExactDyadic::from_f64(gain)?;
        let mut next = Self {
            dim: self.dim,
            terms: BTreeMap::new(),
            validity: self.validity.clone(),
        };
        for (&source, vec) in &self.terms {
            let mapped = vec.iter().map(|v| factor.mul(v)).collect();
            next.terms.insert(source, mapped);
        }
        if let Some((source, delta)) = additive_source {
            next.inject(source, delta)?;
        }
        Ok(next)
    }

    /// Linearly combine multiple DAG branches `e_out = Σ α_b e_b`, combining
    /// all uses of any shared [`PhysicalStorageKey`] linearly BEFORE squaring
    /// and monotonically joining every branch's [`ValidityDomain`].
    pub fn combine_linear(branches: &[(f64, &Self)]) -> Result<Self, String> {
        let Some(&(_, first)) = branches.first() else {
            return Err("combine_linear requires at least one branch".into());
        };
        let dim = first.dim;
        let mut merged = Self {
            dim,
            terms: BTreeMap::new(),
            validity: ValidityDomain::ContinuousAffine,
        };
        for &(weight, branch) in branches {
            if branch.dim != dim {
                return Err(format!(
                    "branch dimension {} disagrees with expected dimension {dim}",
                    branch.dim
                ));
            }
            let alpha = ExactDyadic::from_f64(weight)?;
            merged.validity = merged.validity.join(&branch.validity);
            for (&source, vec) in &branch.terms {
                let entry = merged
                    .terms
                    .entry(source)
                    .or_insert_with(|| vec![ExactDyadic::zero(); dim]);
                for (acc, val) in entry.iter_mut().zip(vec.iter()) {
                    *acc = acc.add(&alpha.mul(val));
                }
            }
        }
        Ok(merged)
    }

    /// Mark a discrete routing, argmax, top-k, or discontinuous guard boundary
    /// encountered in the DAG. Permanently downgrades this propagator's
    /// [`ValidityDomain`] to [`ValidityDomain::DiscreteBoundary`].
    pub fn record_discrete_boundary(
        &mut self,
        site: impl Into<String>,
        reason: impl Into<String>,
    ) {
        let next = ValidityDomain::DiscreteBoundary {
            site: site.into(),
            reason: reason.into(),
        };
        self.validity = self.validity.join(&next);
    }

    /// Connected transitive overlap chains among active [`PhysicalStorageKey`]s
    /// sharing the same `(storage, version)`. Keys on distinct storages or
    /// versions are never merged into the same overlap chain.
    pub fn overlap_chains(&self) -> Vec<Vec<PhysicalStorageKey>> {
        let mut chains: Vec<Vec<PhysicalStorageKey>> = Vec::new();
        let mut current: Vec<PhysicalStorageKey> = Vec::new();
        let mut current_sv: Option<(StorageId, u64)> = None;
        let mut current_max_end: u64 = 0;

        for &key in self.terms.keys() {
            let sv = (key.storage, key.version);
            if current_sv == Some(sv) && key.bit_range.start() < current_max_end {
                current.push(key);
                current_max_end = current_max_end.max(key.bit_range.end());
            } else {
                if !current.is_empty() {
                    chains.push(std::mem::take(&mut current));
                }
                current_sv = Some(sv);
                current_max_end = key.bit_range.end();
                current.push(key);
            }
        }
        if !current.is_empty() {
            chains.push(current);
        }
        chains
    }

    fn exact_power_components(&self) -> (ExactDyadic, ExactDyadic, ExactDyadic) {
        let vectors: Vec<&Vec<ExactDyadic>> = self.terms.values().collect();
        let mut diag = ExactDyadic::zero();
        for v in &vectors {
            for coord in *v {
                diag = diag.add(&coord.mul(coord));
            }
        }
        let mut cross = ExactDyadic::zero();
        let two = ExactDyadic {
            mantissa: BigInt::from(2u8),
            exp2: 0,
        };
        for i in 0..vectors.len() {
            for j in (i + 1)..vectors.len() {
                let mut dot = ExactDyadic::zero();
                for c in 0..self.dim {
                    dot = dot.add(&vectors[i][c].mul(&vectors[j][c]));
                }
                cross = cross.add(&two.mul(&dot));
            }
        }
        let total = diag.add(&cross);
        (diag, cross, total)
    }

    /// Compute the exact correlated power decomposition
    /// `E = Σ_i ||v_i||² + 2 Σ_{i<j} v_iᵀv_j` and active transitive overlap
    /// chains.
    pub fn power_breakdown(&self) -> AffinePowerBreakdown {
        let (diag, cross, total) = self.exact_power_components();
        AffinePowerBreakdown {
            diagonal_power: diag.to_f64_approx(),
            cross_term_power: cross.to_f64_approx(),
            total_power: total.to_f64_approx(),
            overlap_chains: self.overlap_chains(),
            validity: self.validity.clone(),
        }
    }

    /// Verify this propagated residual against `margin` and `reference`, using
    /// exact rational arithmetic (`2^37 * q^10 <= M^5`) on the canonical default
    /// margin (`1.85` bits) and sound outward bounds otherwise.
    ///
    /// If this propagator crossed a [`ValidityDomain::DiscreteBoundary`], this
    /// NEVER returns [`AffineVerificationVerdict::Certified`]; it returns
    /// [`AffineVerificationVerdict::RequiresEmpiricalYardstick`].
    pub fn check_fidelity_margin(
        &self,
        margin: FidelityMargin,
        reference: &[f64],
        weight_noise: Option<f64>,
        activation_cell_power: Option<f64>,
    ) -> Result<AffineVerificationVerdict, String> {
        if reference.len() != self.dim {
            return Err(format!(
                "reference length {} disagrees with residual dimension {}",
                reference.len(),
                self.dim
            ));
        }
        let (diag, cross, total) = self.exact_power_components();
        let breakdown = AffinePowerBreakdown {
            diagonal_power: diag.to_f64_approx(),
            cross_term_power: cross.to_f64_approx(),
            total_power: total.to_f64_approx(),
            overlap_chains: self.overlap_chains(),
            validity: self.validity.clone(),
        };

        let mut ref_power = ExactDyadic::zero();
        for &r in reference {
            let exact = ExactDyadic::from_f64(r)?;
            ref_power = ref_power.add(&exact.mul(&exact));
        }
        let (e_num, e_den) = total.to_nonneg_rational()?;
        let (p_num, p_den) = ref_power.to_nonneg_rational()?;

        let within = if p_num.is_zero() {
            e_num.is_zero()
        } else {
            let bw = match weight_noise {
                Some(w) if w.is_finite() && w >= 0.0 => ExactDyadic::from_f64(w)?,
                Some(w) => return Err(format!("invalid weight noise {w}")),
                None => ExactDyadic::zero(),
            };
            let cell_p = match activation_cell_power {
                Some(s) if s.is_finite() && s >= 0.0 => ExactDyadic::from_f64(s)?,
                Some(s) => return Err(format!("invalid activation cell power {s}")),
                None => ExactDyadic::zero(),
            };
            let floor = ExactDyadic::from_f64(margin.floor_rms.get())?;
            let (bw2_num, bw2_den) = bw.mul(&bw).to_nonneg_rational()?;
            let (s_num, s_den) = cell_p.to_nonneg_rational()?;
            // b_sto² = b_w² + S / P
            let s_over_p_num = &s_num * &p_den;
            let s_over_p_den = &s_den * &p_num;
            let sto_num = &bw2_num * &s_over_p_den + &s_over_p_num * &bw2_den;
            let sto_den = &bw2_den * &s_over_p_den;
            let (floor2_num, floor2_den) = floor.mul(&floor).to_nonneg_rational()?;
            // M = max(b_sto², floor_rms²)
            let (m_num, m_den) = if &sto_num * &floor2_den >= &floor2_num * &sto_den {
                (sto_num, sto_den)
            } else {
                (floor2_num, floor2_den)
            };
            let q_num = &e_num * &p_den;
            let q_den = &e_den * &p_num;
            check_fidelity_margin_rational(margin, &q_num, &q_den, &m_num, &m_den)
        };

        Ok(match &self.validity {
            ValidityDomain::DiscreteBoundary { site, reason } => {
                AffineVerificationVerdict::RequiresEmpiricalYardstick {
                    site: site.clone(),
                    reason: reason.clone(),
                    affine_power_within_margin: within,
                    breakdown,
                }
            }
            ValidityDomain::ContinuousAffine => {
                if within {
                    AffineVerificationVerdict::Certified { breakdown }
                } else {
                    AffineVerificationVerdict::Violated { breakdown }
                }
            }
        })
    }
}

#[cfg(test)]
mod serialization_tests {
    use super::*;

    // Synthetic proof witnesses for contract algebra. Production code has
    // no constructor that can turn a caller-supplied report into a proof.
    const EXACT: MeasuredErrorSummary = MeasuredErrorSummary {
        report: ErrorReport::Exact,
        domain: Some(ComparisonDomain::Synthetic),
        error_power: None,
    };

    fn bound(max_relative_rms: f64, exact_invariants_hold: bool) -> MeasuredErrorSummary {
        MeasuredErrorSummary {
            report: ErrorReport::Bounded { max_relative_rms, exact_invariants_hold },
            domain: Some(ComparisonDomain::Synthetic),
            error_power: None,
        }
    }

    fn measured(relative_rms: f64, max_abs: f64) -> MeasuredErrorSummary {
        MeasuredErrorSummary {
            report: ErrorReport::Measured { relative_rms, max_abs, exact_invariants_hold: true },
            domain: Some(ComparisonDomain::Synthetic),
            error_power: None,
        }
    }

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
        assert!(!quantized_inference.allows_i8_activation_quant());
        assert!(PrecisionContract::relative_rms(2.0e-2).unwrap().allows_i8_activation_quant());
        assert!(!PrecisionContract::relative_rms(1.0e-4).unwrap().allows_i8_activation_quant());
        let strict = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            [(ObservableTarget::result(0), vec![PrecisionBound::relative_rms(1.0e-4).unwrap()])],
        ).unwrap();
        assert!(!strict.allows_i8_activation_quant());
        assert!(strict.allows_i8_activation_quant_for(
            &[ObservableTarget::result(1)], &DeclaredProvenance::default(),
        ));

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
        let approx_err = measured(1e-4, 1e-4);
        assert!(
            !contract.satisfies_error(&result0, &prov, &approx_err),
            "approximate error on aliased result view must be rejected when aliased mutable state is Exact"
        );
        assert!(!contract.satisfies_error(&result0, &prov, &EXACT),
            "exact evidence for one view cannot establish its larger alias");
    }

    #[test]
    fn aliased_uses_require_independent_logical_denominators() {
        use crate::types::DType;
        let pair = ObservableTarget::result(0);
        let scalar = ObservableTarget::MutableParam(0);
        let mut prov = DeclaredProvenance::default();
        prov.add_alias_group(vec![pair.clone(), scalar.clone()]);
        let observe = |port, reference: &[f32], actual: &[f32]| {
            MeasuredErrorSummary::observe_use_f32(port, DType::F32, reference, actual).unwrap()
        };
        let pair_error = observe(&pair, &[256., 256.], &[259., 256.]);
        let scalar_error = observe(&scalar, &[256.], &[259.]);
        let contract = PrecisionContract::default_fidelity_margin();
        assert!(contract.satisfies_use(&pair, &prov, &pair_error));
        assert!(!contract.satisfies_use(&scalar, &prov, &scalar_error));
        let mut candidate = CandidateSummary {
            token: CandidateToken::new(1, [1; 32]),
            label: "views".into(),
            errors: BTreeMap::from([(pair.clone(), pair_error)]),
            cost: CandidateCost::MeasuredNs(1.),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: false,
        };
        assert!(!candidate.evaluate_contract(&contract, &prov));
        for err in [pair_error, scalar_error] {
            candidate.errors.insert(scalar.clone(), err);
            assert!(!candidate.evaluate_contract(&contract, &prov));
        }
        candidate.errors.insert(scalar.clone(), observe(&scalar, &[256.], &[256.]));
        assert!(candidate.evaluate_contract(&contract, &prov));
        let mut other = candidate.clone();
        other.cost = CandidateCost::MeasuredNs(2.);
        other.errors.insert(scalar.clone(), observe(&scalar, &[128.], &[128.]));
        assert!(!candidate.established_dominates(&other));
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
        let err_3pct = measured(0.03, 0.03);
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
        let err_5e3 = measured(5e-3, 5e-3);
        assert!(!contract.satisfies_error(&port, &prov, &err_5e3));
        let err_5e4 = measured(5e-4, 5e-4);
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
                    measured(1e-3, 1e-3),
                ),
                (
                    p1.clone(),
                    measured(1e-3, 1e-3),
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
                    measured(2e-3, 2e-3),
                ),
                (
                    p1.clone(),
                    measured(2e-3, 2e-3),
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
                    measured(5e-4, 5e-4),
                ),
                (
                    p1.clone(),
                    measured(2e-3, 2e-3),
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
                (p0.clone(), MeasuredErrorSummary::UNMEASURED),
                (p1.clone(), MeasuredErrorSummary::UNMEASURED),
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

        assert!(!MeasuredErrorSummary::UNMEASURED.is_established());
        assert_eq!(
            MeasuredErrorSummary::UNMEASURED.established_relative_rms(),
            None
        );

        for bound in [
            PrecisionBound::Exact,
            PrecisionBound::fidelity_margin_default(),
            PrecisionBound::relative_rms(0.5).unwrap(),
            PrecisionBound::relative_rms(1e6).unwrap(),
        ] {
            assert!(
                !bound.satisfied_by(Some(0.25), &MeasuredErrorSummary::UNMEASURED),
                "Unmeasured must never satisfy {bound:?}"
            );
            assert!(
                !bound.satisfied_by(None, &MeasuredErrorSummary::UNMEASURED),
                "Unmeasured must never satisfy {bound:?}"
            );
        }

        for contract in [
            PrecisionContract::Exact,
            PrecisionContract::default_fidelity_margin(),
            PrecisionContract::relative_rms(1.0).unwrap(),
        ] {
            assert!(
                !contract.satisfies_error(&port, &prov, &MeasuredErrorSummary::UNMEASURED),
                "Unmeasured must never satisfy contract {contract:?}"
            );
        }

        // Even with a faster Exact candidate at MeasuredNs, an Unmeasured candidate
        // must never be pruned by dominance.
        let exact = CandidateSummary {
            token: CandidateToken::new(1, [1; 32]),
            label: "exact".into(),
            errors: BTreeMap::from([(port.clone(), EXACT)]),
            cost: CandidateCost::MeasuredNs(5.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        let unmeasured = CandidateSummary {
            token: CandidateToken::new(2, [2; 32]),
            label: "unmeasured-lossy".into(),
            errors: BTreeMap::from([(port, MeasuredErrorSummary::UNMEASURED)]),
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
    fn proof_variants_cannot_cross_the_observation_wire() {
        for (tag, observation) in [
            (0, EXACT),
            (1, measured(0.0, 0.0)),
            (2, bound(0.0, true)),
            (3, MeasuredErrorSummary::UNMEASURED),
        ] {
            let bytes = postcard::to_allocvec(&observation).unwrap();
            assert_eq!(bytes[0], tag);
            assert_eq!(bytes, postcard::to_allocvec(&observation.report()).unwrap());
            let decoded: MeasuredErrorSummary = postcard::from_bytes(&bytes).unwrap();
            assert_eq!(decoded.report(), observation.report());
            assert!(!decoded.is_established());
            assert!(!PrecisionBound::Exact.satisfied_by(None, &decoded));
            assert!(!PrecisionBound::fidelity_margin_default().satisfied_by(None, &decoded));
        }
    }

    #[test]
    fn activation_rounding_is_counted_once_and_kept_out_of_weight_provenance() {
        use crate::types::DType;
        let reference = [129.0 / 128.0; 2];
        let observe = |values: &[f32]| MeasuredErrorSummary::observe_f32(DType::BF16, &reference, values).unwrap();
        let error = observe(&[130.0 / 128.0, 131.0 / 128.0]);
        let target = ObservableTarget::result(0);
        let prov = DeclaredProvenance::default();
        let contract = PrecisionContract::default_fidelity_margin();
        // 1.226% sits above the floor-only allowance (1.13%) and below
        // the actual BF16 cell allowance (1.312%). Counting cells twice
        // would wrongly accept the second error (1.5%).
        assert!(contract.satisfies_error(&target, &prov, &error));
        assert!(!contract.satisfies_error(&target, &prov, &observe(&[reference[0] * 1.015; 2])));
        assert!(prov.weight_noise_by_target.is_empty());
        assert!(!PrecisionContract::Exact.satisfies_error(&target, &prov, &observe(&reference)));
        assert!(MeasuredErrorSummary::observe_f32(DType::BF16, &[0.], &[1.]).is_err());
        assert!(MeasuredErrorSummary::observe_f32(DType::BF16, &[], &[]).is_err());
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
            zero_err.report(),
            ErrorReport::Measured {
                exact_invariants_hold: true,
                ..
            }
        ));
        assert!(
            !PrecisionContract::Exact.satisfies_error(&port, &prov, &zero_err),
            "empirical 0.0 RMS observation must never satisfy PrecisionContract::Exact"
        );
        let contract = PrecisionContract::default_fidelity_margin();
        assert!(!zero_err.is_established());
        assert!(!contract.satisfies_error(&port, &prov, &zero_err));
        let live = MeasuredErrorSummary::observe_f32(
            crate::types::DType::F32, &[1.0], &[1.0],
        ).unwrap();
        assert_eq!(live.report(), zero_err.report());
        assert!(contract.satisfies_error(&port, &prov, &live));
        assert!(!PrecisionContract::Exact.satisfies_error(&port, &prov, &live));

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
            violated_invariants.report(),
            ErrorReport::Measured {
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
            assert!(matches!(summary.report(), ErrorReport::Measured {
                exact_invariants_hold: false, ..
            }));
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
        let exact_err = BTreeMap::from([(port.clone(), EXACT)]);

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
    fn shared_overrides_follow_each_scoped_use_through_composition_and_admission() {
        let ret = ObservableTarget::result(0);
        let state = ObservableTarget::MutableParam(1);
        let shared = ObservableTarget::Shared(Box::new(ret.clone()), vec![state.clone()]);
        let default = PrecisionBound::fidelity_margin_default();
        let rms = PrecisionBound::relative_rms(1e-4).unwrap();
        let policy = PrecisionContract::try_per_observable(
            default,
            [
                (ret.clone(), vec![rms]),
                (shared.clone(), vec![PrecisionBound::Exact]),
                (state.clone(), vec![default]),
            ],
        ).unwrap();
        let other = PrecisionContract::default();
        let inner = PrecisionContract::compose([&other, &policy]);
        let nested = PrecisionContract::compose([&inner, &other]);
        let path = |target: &ObservableTarget| {
            ObservableTarget::scoped(0, Some(&ObservableTarget::scoped(1, Some(target))))
        };
        let provenance = DeclaredProvenance::default();
        assert_eq!(nested.effective_bounds_for(&path(&ret), &provenance), [rms, PrecisionBound::Exact]);
        assert_eq!(nested.effective_bounds_for(&path(&state), &provenance), [PrecisionBound::Exact, default]);
        assert!(nested.exact_for(&path(&shared), &provenance));
        assert!(!nested.exact_for(&path(&ObservableTarget::result(1)), &provenance));
        assert!(!nested.exact_for(&ObservableTarget::scoped(1, Some(&ret)), &provenance));

        let required = BTreeSet::from([path(&ret), path(&state)]);
        assert_eq!(nested.required_observables(&provenance), required);
        let strict = nested.intersect(&PrecisionContract::Exact);
        assert_eq!(strict.required_observables(&provenance), required);
        let mut candidate = CandidateSummary {
            token: CandidateToken::new(1, [1; 32]),
            label: "shared".into(),
            errors: BTreeMap::from([(path(&ret), EXACT)]),
            cost: CandidateCost::MeasuredNs(1.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        assert!(!candidate.evaluate_contract(&strict, &provenance));
        candidate.errors.insert(path(&state), measured(0.0, 0.0));
        assert!(!candidate.evaluate_contract(&nested, &provenance));
        candidate.errors.insert(path(&state), EXACT);
        assert!(candidate.evaluate_contract(&nested, &provenance));
    }

    #[test]
    fn shared_overrides_decode_to_independent_leaves_and_preserve_defaults() {
        let a = ObservableTarget::result(0);
        let b = ObservableTarget::Checkpoint(1);
        let shared = ObservableTarget::Scoped {
            entry: 3,
            target: Some(Box::new(ObservableTarget::Shared(Box::new(a.clone()), vec![b.clone()]))),
        };
        let scope = |t| ObservableTarget::scoped(3, t);
        let rms = PrecisionBound::relative_rms(1e-4).unwrap();
        let relaxed = PrecisionBound::fidelity_margin_default();
        let overrides = BTreeMap::from([
            (scope(None), NonEmptyBounds::single(relaxed)),
            (shared.clone(), NonEmptyBounds::single(rms)),
            (scope(Some(&a)), NonEmptyBounds::single(PrecisionBound::Exact)),
        ]);
        let raw = postcard::to_allocvec(&overrides).unwrap();
        let decoded = PrecisionContract::PerObservable {
            default: NonEmptyBounds::single(PrecisionBound::Exact),
            per_observable: postcard::from_bytes(&raw).unwrap(),
        };
        assert_eq!(decoded, PrecisionContract::per_observable(PrecisionBound::Exact, overrides));
        let provenance = DeclaredProvenance::default();
        assert!(decoded.exact_for(&shared, &provenance));
        assert_eq!(decoded.effective_bounds_for(&scope(Some(&b)), &provenance), [rms]);
        assert_eq!(decoded.effective_bounds_for(&scope(Some(&ObservableTarget::result(1))), &provenance), [relaxed]);
        assert!(decoded.exact_for(&a, &provenance));
        let bytes = postcard::to_allocvec(&decoded).unwrap();
        assert_eq!(postcard::from_bytes::<PrecisionContract>(&bytes).unwrap(), decoded);
    }

    #[test]
    fn candidate_requires_concrete_evidence_for_every_declared_subject() {
        let ret = ObservableTarget::result(0);
        let state = ObservableTarget::MutableParam(0);
        let uniform = PrecisionContract::default();
        let mixed = PrecisionContract::try_per_observable(
            PrecisionBound::fidelity_margin_default(),
            [(state.clone(), vec![PrecisionBound::Exact])],
        ).unwrap();
        let missing = CandidateSummary {
            token: CandidateToken::new(1, [1; 32]),
            label: "missing-state".into(),
            errors: BTreeMap::from([(ret.clone(), EXACT)]),
            cost: CandidateCost::MeasuredNs(1.0),
            workspace_bytes: Some(0),
            dynamic_smem_bytes: 0,
            satisfies_contract: true,
        };
        let empty = DeclaredProvenance::default();
        assert!(!missing.evaluate_contract(&mixed, &empty));
        let mut complete = missing.clone();
        complete.token = CandidateToken::new(2, [2; 32]);
        complete.cost = CandidateCost::MeasuredNs(2.0);
        complete.errors.insert(state.clone(), EXACT);
        let menu = CandidateMenu::new(mixed.clone(), empty.clone(), vec![missing.clone(), complete]);
        assert_eq!(menu.fastest_admitted().unwrap().token.id(), 2);

        let mut prov = empty.clone();
        prov.add_alias_group(vec![ret.clone(), state.clone()]);
        assert!(!missing.evaluate_contract(&uniform, &prov));
        let mut prov = empty.clone();
        prov.record_tensor_write(1, state.clone());
        assert!(!missing.evaluate_contract(&uniform, &prov));
        let mut prov = empty.clone();
        prov.tensor_demands.insert(2, vec![ObservableTarget::Shared(
            Box::new(ret.clone()), vec![state.clone()],
        )]);
        assert!(!missing.evaluate_contract(&uniform, &prov));

        let scoped = PrecisionContract::compose([&uniform, &mixed]);
        let mut candidate = missing.clone();
        candidate.errors = BTreeMap::from([(
            ObservableTarget::scoped(0, Some(&ret)), EXACT,
        )]);
        assert!(!candidate.evaluate_contract(&scoped, &empty));
        candidate.errors.insert(ObservableTarget::scoped(1, Some(&state)), EXACT);
        assert!(candidate.evaluate_contract(&scoped, &empty));
        candidate.errors = BTreeMap::from([(ObservableTarget::scoped(1, None), EXACT)]);
        assert!(!candidate.evaluate_contract(&uniform, &empty));
    }

    #[test]
    fn analytical_bounds_and_measurements_require_intact_invariants() {
        let margin = PrecisionBound::fidelity_margin_default();
        let good = bound(1e-4, true);
        assert!(margin.satisfied_by(None, &good));
        assert!(!PrecisionBound::relative_rms(1e-5).unwrap().satisfied_by(None, &good));
        assert!(!PrecisionBound::Exact.satisfied_by(None, &good));
        assert!(!good.is_established());
        for bad in [
            bound(0.0, false),
            bound(f64::NAN, true),
            bound(-1e-6, true),
            measured(0.0, f64::NAN),
            measured(0.0, -1.0),
        ] {
            assert!(!margin.satisfied_by(None, &bad));
            assert!(!bad.is_established());
            assert_eq!(bad.established_relative_rms(), None);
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
            vec![(state0.clone(), vec![PrecisionBound::Exact])],
        )
        .unwrap();

        let tok = |id: u64| CandidateToken::new(id, [id as u8; 32]);
        // Caller forges satisfies_contract = true on Unmeasured, empty errors, and
        // approximate-error-on-aliased-Exact; CandidateMenu::new must recompute all to false.
        let forged_unmeasured = CandidateSummary {
            token: tok(1),
            label: "forged-unmeasured".into(),
            errors: BTreeMap::from([(p0.clone(), MeasuredErrorSummary::UNMEASURED)]),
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
                measured(1e-5, 1e-5),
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
            errors: BTreeMap::from([
                (p0, EXACT),
                (state0, EXACT),
            ]),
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
        assert!(matches!(
            policy.to_precision_contract_with_outputs(&mapping),
            Err(PrecisionPolicyConversionError::ElementwiseRelativeUnsupported { .. })
        ));
        if let PrecisionPolicy::Bounded { default, .. } = &mut policy {
            *default = Tolerance::EXACT;
        }
        assert!(matches!(
            policy.to_precision_contract_with_outputs(&mapping),
            Err(PrecisionPolicyConversionError::ElementwiseRelativeUnsupported { .. })
        ));
        if let PrecisionPolicy::Bounded { outputs, .. } = &mut policy {
            outputs.insert("alpha".into(), Tolerance::EXACT);
        }
        assert_eq!(
            policy.to_precision_contract_with_outputs(&mapping),
            Ok(PrecisionContract::Exact)
        );
    }

    #[test]
    fn to_precision_contract_preserves_special_and_input_obligations() {
        let mut policy = PrecisionPolicy::bounded(Tolerance::EXACT);
        assert_eq!(policy.to_precision_contract(), Ok(PrecisionContract::Exact));
        if let PrecisionPolicy::Bounded { specials, .. } = &mut policy {
            specials.nan = false;
        }
        assert_eq!(
            policy.to_precision_contract(),
            Err(PrecisionPolicyConversionError::SpecialPolicyUnsupported)
        );
        if let PrecisionPolicy::Bounded { specials, inputs, .. } = &mut policy {
            *specials = SpecialPolicy::PRESERVE;
            inputs.insert("i0".into(), InputRange::magnitude(1.).unwrap());
        }
        assert_eq!(
            policy.to_precision_contract(),
            Err(PrecisionPolicyConversionError::InputRangesUnsupported)
        );
    }

    #[test]
    fn logical_use_accumulator_retains_denominators_across_chunks_and_strips_on_wire() {
        use crate::types::DType;
        let pair = ObservableTarget::result(0);
        let scalar = ObservableTarget::Checkpoint(0);
        let whole = MeasuredErrorSummary::observe_use_f32(
            &pair,
            DType::F32,
            &[256.0, 256.0],
            &[259.0, 256.0],
        )
        .unwrap();
        let mut acc = LogicalUseAccumulator::new(pair.clone(), DType::F32).unwrap();
        acc.push_chunk_f32(&[256.0], &[259.0]).unwrap();
        acc.push_chunk_f32(&[256.0], &[256.0]).unwrap();
        let chunked = acc.finish().unwrap();
        assert_eq!(whole, chunked);
        let denom = chunked.logical_denominator().unwrap();
        assert_eq!(denom.reference.sample_count, 2);
        assert_eq!(denom.reference.reference_power, 131_072.0);
        assert_eq!(denom.error_power, 9.0);
        // Wire deserialization strips local denominator evidence.
        let wire = postcard::to_allocvec(&chunked).unwrap();
        let decoded: MeasuredErrorSummary = postcard::from_bytes(&wire).unwrap();
        assert_eq!(decoded.logical_denominator(), None);
        // Overflowing f64 reference power fails closed rather than producing 0.0 relative RMS.
        assert!(MeasuredErrorSummary::observe_use_f32(
            &scalar,
            DType::F32,
            &[f32::MAX, f32::MAX],
            &[f32::MAX, f32::MAX],
        )
        .is_ok());
        // Empty chunked accumulator fails closed.
        let empty = LogicalUseAccumulator::new(scalar, DType::F32).unwrap();
        assert!(empty.finish().is_err());
    }

    #[test]
    fn checkpoint_ledger_rejects_concealed_intermediate_failure_and_denominator_substitution() {
        use crate::types::DType;
        let inner_key = CheckpointKey::new(1, 0, 0, ObservableTarget::Checkpoint(0));
        let status_key = CheckpointKey::new(1, 0, 1, ObservableTarget::Checkpoint(1));
        let final_key = CheckpointKey::new(1, 0, 2, ObservableTarget::result(0));
        let mut ledger = CheckpointLedger::new(
            PrecisionContract::default_fidelity_margin(),
            DeclaredProvenance::default(),
        );
        // Empty ledger fails closed.
        assert_eq!(ledger.verify(), Err(vec![CheckpointFailure::EmptyLedger]));

        ledger
            .declare_numerical(inner_key.clone(), DType::F32, None, None)
            .unwrap();
        ledger.declare_exact_status(status_key.clone(), 0).unwrap();
        ledger
            .declare_numerical(final_key.clone(), DType::F32, None, None)
            .unwrap();

        // Pair observation (3 / (256 * sqrt(2))) passes on final_key, but cannot be substituted for inner_key!
        let pair_pass = MeasuredErrorSummary::observe_use_f32(
            &final_key.target,
            DType::F32,
            &[256.0, 256.0],
            &[259.0, 256.0],
        )
        .unwrap();
        assert!(ledger.record_numerical(&inner_key, pair_pass).is_err());

        // Scalar residual 3 against 256 fails on inner_key's own denominator even though final_key is exact 0.0!
        let scalar_fail = MeasuredErrorSummary::observe_use_f32(
            &inner_key.target,
            DType::F32,
            &[256.0],
            &[259.0],
        )
        .unwrap();
        let final_exact = MeasuredErrorSummary::observe_use_f32(
            &final_key.target,
            DType::F32,
            &[256.0, 256.0],
            &[256.0, 256.0],
        )
        .unwrap();
        ledger.record_numerical(&inner_key, scalar_fail).unwrap();
        ledger.record_exact_status(&status_key, 0).unwrap();
        ledger.record_numerical(&final_key, final_exact).unwrap();

        let failures = ledger.verify().unwrap_err();
        assert_eq!(failures.len(), 1);
        assert!(matches!(
            &failures[0],
            CheckpointFailure::BoundViolated { key, denominator, .. }
                if *key == inner_key
                    && denominator.reference.reference_power == 65_536.0
                    && denominator.error_power == 9.0
        ));
    }

    #[test]
    fn affine_propagator_combines_correlated_terms_catches_constructive_and_preserves_overlap_chains()
    {
        // Constructive correlation: two perturbations of +4 each on ref [500.0]
        // Independent RMS summation gives diagonal = 16 + 16 = 32 (rel RMS = sqrt(32)/500 = 0.01131...
        // wait: let's pick ref = [550.0] where canonical floor allowance is 2^-1.85 * sqrt(1.66e-3) = 0.0113037:
        // allowance * 550 = 6.217, so allowance^2 * P = 38.65.
        // Diagonal-only power = 4^2 + 4^2 = 32 <= 38.65 (independent RMS misses it!),
        // True correlated power = 32 + 2*(4*4) = 64 > 38.65 (catches the violation!).
        let left = PhysicalStorageKey::new(StorageId(1), 0, BitRange::new(0, 64).unwrap());
        let both = PhysicalStorageKey::new(StorageId(1), 0, BitRange::new(0, 128).unwrap());
        let right = PhysicalStorageKey::new(StorageId(1), 0, BitRange::new(64, 128).unwrap());
        let next_ver = PhysicalStorageKey::new(StorageId(1), 1, BitRange::new(0, 64).unwrap());
        assert!(BitRange::new(64, 64).is_err(), "empty bit range must be unrepresentable");
        assert!(BitRange::new(128, 64).is_err(), "inverted bit range must be unrepresentable");

        let mut constructive = AffineResidualPropagator::new(1).unwrap();
        constructive.inject(left, &[4.0]).unwrap();
        constructive.inject(right, &[4.0]).unwrap();
        let bd = constructive.power_breakdown();
        assert_eq!(bd.diagonal_power, 32.0);
        assert_eq!(bd.cross_term_power, 32.0);
        assert_eq!(bd.total_power, 64.0);
        // Naive diagonal sqrt(32)/550 = 0.010285 <= 0.011304, so independent RMS would falsely pass;
        // exact correlated E = 64 gives 8/550 = 0.014545 > 0.011304 -> Violated!
        let verdict = constructive
            .check_fidelity_margin(FidelityMargin::CANONICAL, &[550.0], None, None)
            .unwrap();
        assert!(matches!(verdict, AffineVerificationVerdict::Violated { .. }));

        // Opposing correlated perturbations cancel cleanly via -2 v_i^T v_j.
        let mut opposing = AffineResidualPropagator::new(1).unwrap();
        opposing.inject(left, &[4.0]).unwrap();
        opposing.inject(right, &[-4.0]).unwrap();
        let opp_bd = opposing.power_breakdown();
        assert_eq!(opp_bd.diagonal_power, 32.0);
        assert_eq!(opp_bd.cross_term_power, -32.0);
        assert_eq!(opp_bd.total_power, 0.0);
        let opp_verdict = opposing
            .check_fidelity_margin(FidelityMargin::CANONICAL, &[550.0], None, None)
            .unwrap();
        assert!(opp_verdict.is_certified());

        // Shared physical source propagated along two affine branches combines linearly BEFORE squaring.
        let mut shared_src = AffineResidualPropagator::new(2).unwrap();
        shared_src.inject(both, &[2.0, -1.0]).unwrap();
        let branch_a = shared_src
            .apply_affine(&[1.0, 0.0, 0.0, 1.0], 2, Some((left, &[1.0, 0.0])))
            .unwrap();
        let branch_b = shared_src
            .apply_affine(&[-1.0, 0.0, 0.0, 1.0], 2, Some((right, &[0.0, 1.0])))
            .unwrap();
        let merged = AffineResidualPropagator::combine_linear(&[(1.0, &branch_a), (1.0, &branch_b)])
            .unwrap();
        // For `both`: [2, -1] + [-2, -1] = [0, -2] (first coord cancels linearly before squaring!).
        let merged_terms = merged.terms_f64();
        assert_eq!(merged_terms[&both], vec![0.0, -2.0]);
        assert_eq!(merged_terms[&left], vec![1.0, 0.0]);
        assert_eq!(merged_terms[&right], vec![0.0, 1.0]);
        // Combined residual vector is [1, -1] -> exact total power = 2.0.
        assert_eq!(merged.power_breakdown().total_power, 2.0);

        // Transitive overlap chain: left [0,64) <-> both [0,128) <-> right [64,128) forms ONE chain;
        // next_ver on version 1 stays a separate chain.
        let mut chained = merged.clone();
        chained.inject(next_ver, &[0.0, 0.0]).unwrap();
        let chains = chained.overlap_chains();
        assert_eq!(chains, vec![vec![left, both, right], vec![next_ver]]);
    }

    #[test]
    fn exact_rational_fidelity_margin_decides_strict_ulp_boundary_and_sound_outward_bounds() {
        // Test exact rational inequality 2^37 * q^10 <= M^5 on exact rationals:
        // M = 1/4 = 2^-2 => M^5 = 2^-10.
        // q = 1/32 = 2^-5 => 2^37 * q^10 = 2^-13 <= 2^-10 (PASS).
        // q = 1/16 = 2^-4 => 2^37 * q^10 = 2^-3 > 2^-10 (FAIL).
        let one = BigUint::from(1u8);
        assert!(fidelity_margin_default_exact_rational(
            &one,
            &BigUint::from(32u8),
            &one,
            &BigUint::from(4u8),
        ));
        assert!(!fidelity_margin_default_exact_rational(
            &one,
            &BigUint::from(16u8),
            &one,
            &BigUint::from(4u8),
        ));

        // 1-ULP boundary straddle on M = 2^-8 (b_model = 1/16):
        // real threshold for q = 2^(-3.7) * sqrt(2^-8) = 2^(-7.7).
        let mut q_approx = (-7.7_f64).exp2();
        let (m_num, m_den) = (BigUint::from(1u8), BigUint::from(256u32));
        // Walk to the exact adjacent f64 ULP pair (q_below, q_above) straddling 2^37 q^10 <= M^5.
        let eval = |q: f64| {
            let (qn, qd) = ExactDyadic::from_f64(q)
                .unwrap()
                .to_nonneg_rational()
                .unwrap();
            fidelity_margin_default_exact_rational(&qn, &qd, &m_num, &m_den)
        };
        while eval(q_approx) {
            q_approx = q_approx.next_up();
        }
        let q_fail = q_approx;
        let q_pass = q_fail.next_down();
        assert!(eval(q_pass), "1 ULP below exact threshold must pass");
        assert!(!eval(q_fail), "1 ULP above exact threshold must fail");

        // Non-default margin (e.g. 2.13 bits) uses sound outward bounds:
        // clearly inside passes, boundary/above never falsely passes.
        let custom = FidelityMargin::new(2.13, 1.660e-3).unwrap();
        let key = PhysicalStorageKey::new(StorageId(7), 0, BitRange::from_bytes(0, 4).unwrap());
        let allow = custom.allowance_for_storage_rms(0.0);
        let mut inside = AffineResidualPropagator::new(1).unwrap();
        inside.inject(key, &[allow * 0.99]).unwrap();
        assert!(inside
            .check_fidelity_margin(custom, &[1.0], None, None)
            .unwrap()
            .is_certified());
        let mut outside = AffineResidualPropagator::new(1).unwrap();
        outside.inject(key, &[allow * 1.000_001]).unwrap();
        assert!(matches!(
            outside
                .check_fidelity_margin(custom, &[1.0], None, None)
                .unwrap(),
            AffineVerificationVerdict::Violated { .. }
        ));
    }

    #[test]
    fn discrete_routing_boundary_downgrades_validity_domain_and_blocks_silent_affine_certification()
    {
        use crate::types::DType;
        let key = PhysicalStorageKey::new(StorageId(9), 0, BitRange::from_bytes(0, 4).unwrap());
        let mut prop = AffineResidualPropagator::new(2).unwrap();
        prop.inject(key, &[0.0, 0.0]).unwrap();
        assert_eq!(*prop.validity_domain(), ValidityDomain::ContinuousAffine);
        assert!(prop
            .check_fidelity_margin(FidelityMargin::CANONICAL, &[1.0, 1.0], None, None)
            .unwrap()
            .is_certified());

        // Encounter a discrete MoE top-k routing switch in one branch.
        prop.record_discrete_boundary(
            "layer0.moe_router.topk",
            "expert routing crosses a discrete top-k boundary",
        );
        assert!(prop.validity_domain().requires_empirical_yardstick());

        // Merging a DiscreteBoundary branch with a ContinuousAffine branch preserves DiscreteBoundary!
        let clean_branch = AffineResidualPropagator::new(2).unwrap();
        let merged =
            AffineResidualPropagator::combine_linear(&[(1.0, &clean_branch), (1.0, &prop)])
                .unwrap();
        assert!(merged.validity_domain().requires_empirical_yardstick());

        // Even with ZERO local affine error, check_fidelity_margin MUST NOT return Certified!
        let verdict = merged
            .check_fidelity_margin(FidelityMargin::CANONICAL, &[1.0, 1.0], None, None)
            .unwrap();
        assert!(matches!(
            verdict,
            AffineVerificationVerdict::RequiresEmpiricalYardstick {
                ref site,
                affine_power_within_margin: true,
                ..
            } if site == "layer0.moe_router.topk"
        ));
        assert!(!verdict.is_certified());

        // CheckpointLedger mirrors this: digest changes and verify_affine_closure fails closed.
        let ck = CheckpointKey::new(0, 0, 0, ObservableTarget::result(0));
        let mut ledger = CheckpointLedger::new(
            PrecisionContract::default_fidelity_margin(),
            DeclaredProvenance::default(),
        );
        ledger
            .declare_numerical(ck.clone(), DType::F32, None, None)
            .unwrap();
        let obs = MeasuredErrorSummary::observe_use_f32(
            &ck.target,
            DType::F32,
            &[1.0, 1.0],
            &[1.0, 1.0],
        )
        .unwrap();
        ledger.record_numerical(&ck, obs).unwrap();
        let digest_affine = ledger.stable_digest();
        assert!(ledger.verify_affine_closure().is_ok());

        ledger.join_validity(merged.validity_domain());
        assert_ne!(ledger.stable_digest(), digest_affine);
        // Uncertified discrete boundaries fail closed in BOTH verify() and verify_affine_closure().
        let verify_err = ledger.verify().unwrap_err();
        assert!(matches!(
            verify_err.as_slice(),
            [CheckpointFailure::DiscreteBoundaryUncertified { site, .. }]
                if site == "layer0.moe_router.topk"
        ));
        let closure_err = ledger.verify_affine_closure().unwrap_err();
        assert!(matches!(
            closure_err.as_slice(),
            [CheckpointFailure::DiscreteBoundaryUncertified { site, .. }]
                if site == "layer0.moe_router.topk"
        ));
    }

    #[test]
    fn m2b_precision_lattice_bf16_f16_incomparable_and_no_sequential_double_spending() {
        use crate::types::DType;
        use std::cmp::Ordering;

        // 1. BF16 and F16 are strictly incomparable (range alone never proves fidelity).
        assert_eq!(dtype_fidelity_order(DType::BF16, DType::F16), None);
        assert_eq!(dtype_fidelity_order(DType::F16, DType::BF16), None);
        assert_eq!(dtype_fidelity_order(DType::F32, DType::F16), Some(Ordering::Greater));
        assert_eq!(dtype_fidelity_order(DType::F32, DType::BF16), Some(Ordering::Greater));
        assert_eq!(dtype_fidelity_order(DType::F16, DType::F32), Some(Ordering::Less));
        assert_eq!(dtype_fidelity_order(DType::BF16, DType::F32), Some(Ordering::Less));
        assert_eq!(dtype_fidelity_order(DType::F16, DType::F16), Some(Ordering::Equal));

        // 2. PrecisionBound lattice partial order.
        let fm_default = PrecisionBound::fidelity_margin_default();
        let fm_tighter = PrecisionBound::fidelity_margin(2.85, BF16_ROUNDING_RMS_F64).unwrap();
        let rms_tight = PrecisionBound::relative_rms(1e-4).unwrap();
        let rms_loose = PrecisionBound::relative_rms(0.05).unwrap();
        assert!(PrecisionBound::Exact.is_at_least_as_strong_as(fm_default));
        assert!(!fm_default.is_at_least_as_strong_as(PrecisionBound::Exact));
        assert!(fm_tighter.is_at_least_as_strong_as(fm_default));
        assert!(!fm_default.is_at_least_as_strong_as(fm_tighter));
        // Tight RelativeRms (1e-4 <= 1.13% floor) is stronger than FidelityMargin;
        // loose RelativeRms (5% > 1.13% floor) is incomparable with FidelityMargin.
        assert!(rms_tight.is_at_least_as_strong_as(fm_default));
        assert!(!fm_default.is_at_least_as_strong_as(rms_tight));
        assert!(!rms_loose.is_at_least_as_strong_as(fm_default));
        assert!(!fm_default.is_at_least_as_strong_as(rms_loose));

        // 3. Exact-floor intersection and shared-producer pullback.
        let r0 = ObservableTarget::result(0);
        let r1 = ObservableTarget::result(1);
        let floors = crate::program::ExactFloorSet {
            whole_entry: false,
            exact_targets: vec![r1.clone()],
        };
        let floored = PrecisionContract::default_fidelity_margin().with_exact_floors(&floors);
        let prov = DeclaredProvenance::default();
        assert!(!floored.exact_for(&r0, &prov));
        assert!(floored.exact_for(&r1, &prov));
        let pullback = floored.pullback_shared_producer(&[r0.clone(), r1.clone()], &prov);
        assert!(pullback.iter().any(|b| b.is_exact()));

        // 4. Guarded union of alternatives requires every branch inside original.
        let alts_ok = vec![
            GuardedContractAlternative {
                guard: "fast_path".into(),
                contract: PrecisionContract::Exact,
            },
            GuardedContractAlternative {
                guard: "fallback".into(),
                contract: PrecisionContract::default_fidelity_margin(),
            },
        ];
        assert!(PrecisionContract::default_fidelity_margin().admits_guarded_alternatives(&alts_ok));
        assert!(!PrecisionContract::Exact.admits_guarded_alternatives(&alts_ok));
        assert!(!PrecisionContract::default_fidelity_margin().admits_guarded_alternatives(&[]));

        // 5. Sequential RMS budget composition forbids double-spending.
        assert!(!PrecisionBound::compose_sequential_within(
            &[fm_default, fm_default],
            fm_default
        ));
        assert!(PrecisionBound::compose_sequential_within(
            &[fm_tighter, fm_tighter],
            fm_default
        ));
        let rms_1pct = PrecisionBound::relative_rms(0.01).unwrap();
        let rms_half = PrecisionBound::relative_rms(0.005).unwrap();
        assert!(!PrecisionBound::compose_sequential_within(
            &[rms_1pct, rms_1pct],
            rms_1pct
        ));
        assert!(PrecisionBound::compose_sequential_within(
            &[rms_half, rms_half],
            rms_1pct
        ));
        // Splitting rejects shares summing > 1.0 and produces sound stage budgets.
        assert!(fm_default.split_sequential(&[0.6, 0.5]).is_err());
        let split_fm = fm_default.split_sequential(&[0.5, 0.5]).unwrap();
        assert!(PrecisionBound::compose_sequential_within(&split_fm, fm_default));
        let split_contract = PrecisionContract::default_fidelity_margin()
            .split_sequential(&[0.25, 0.75])
            .unwrap();
        assert_eq!(split_contract.len(), 2);
        assert!(split_contract[0].is_at_least_as_strong_as(&PrecisionContract::default_fidelity_margin()));
    }

    #[test]
    fn m2b_discrete_boundary_joint_perturbation_stability_and_mandatory_exact_routing() {
        use crate::program::TieBreakLaw;
        use crate::types::DType;

        // Scores: top-2 are indices [0, 1] with values [5.0, 4.0], non-selected [2, 3] = [3.0, 2.0].
        // Gap between S={0,1} and outside={2,3} is min(4.0 - 3.0) = 1.0.
        let scores = [5.0, 4.0, 3.0, 2.0];
        let selected = [0usize, 1usize];

        // 1. Independent perturbation e_i in [-0.4, 0.4] => sup(e_j - e_i) = 0.8 < 1.0: CERTIFIED!
        let small_indep = JointScorePerturbation::IndependentIntervals(vec![
            (Finite::new(-0.4).unwrap(), Finite::new(0.4).unwrap());
            4
        ]);
        let cert = DiscreteBoundaryCertificate::certify_top_k(
            &scores,
            &selected,
            &small_indep,
            TieBreakLaw::LowestIndex,
            true,
        )
        .unwrap();
        assert!(matches!(
            cert,
            DiscreteBoundaryCertificate::StableTopK {
                order_within_selected_certified: true,
                ..
            }
        ));

        // 2. Independent perturbation e_i in [-0.6, 0.6] => sup(e_j - e_i) = 1.2 > 1.0: REJECTED!
        let large_indep = JointScorePerturbation::IndependentIntervals(vec![
            (Finite::new(-0.6).unwrap(), Finite::new(0.6).unwrap());
            4
        ]);
        assert!(DiscreteBoundaryCertificate::certify_top_k(
            &scores,
            &selected,
            &large_indep,
            TieBreakLaw::LowestIndex,
            false,
        )
        .is_err());

        // 3. Joint common-mode shift e_i = 10.0 * xi (xi in [-1, 1]):
        //    independently |e_i| <= 10.0 would fail, but JOINTLY sup(e_j - e_i) = 0 < 1.0 -> CERTIFIED!
        let common_mode = JointScorePerturbation::CorrelatedZonotope {
            center: vec![Finite::from_finite(0.0); 4],
            generators: vec![vec![Finite::from_finite(10.0); 4]],
        };
        assert!(DiscreteBoundaryCertificate::certify_top_k(
            &scores,
            &selected,
            &common_mode,
            TieBreakLaw::LowestIndex,
            true,
        )
        .is_ok());

        // 4. Tie-law handling at exact boundary gap == sup(e_j - e_i) == 1.0:
        //    selected=1 vs outside=2 (1 < 2): LowestIndex PASSES, HighestIndex & AnyTyingIndex FAIL!
        let exact_tie = JointScorePerturbation::IndependentIntervals(vec![
            (Finite::new(-0.5).unwrap(), Finite::new(0.5).unwrap());
            4
        ]);
        assert!(DiscreteBoundaryCertificate::certify_top_k(
            &scores,
            &selected,
            &exact_tie,
            TieBreakLaw::LowestIndex,
            true,
        )
        .is_ok());
        assert!(DiscreteBoundaryCertificate::certify_top_k(
            &scores,
            &selected,
            &exact_tie,
            TieBreakLaw::HighestIndex,
            false,
        )
        .is_err());
        assert!(DiscreteBoundaryCertificate::certify_top_k(
            &scores,
            &selected,
            &exact_tie,
            TieBreakLaw::AnyTyingIndex,
            false,
        )
        .is_err());

        // 5. Ordering within S matters when order_within_selected_observable == true:
        //    scores [4.2, 4.0, 1.0], selected=[0, 1], independent [-0.2, 0.2] => sup=0.4 > 0.2.
        //    Unordered top-2 set is stable (gap 4.0 - 1.0 = 3.0 > 0.4), ordered top-2 FAILS!
        let close_within_s = [4.2, 4.0, 1.0];
        let eps_02 = JointScorePerturbation::IndependentIntervals(vec![
            (Finite::new(-0.2).unwrap(), Finite::new(0.2).unwrap());
            3
        ]);
        assert!(DiscreteBoundaryCertificate::certify_top_k(
            &close_within_s,
            &[0, 1],
            &eps_02,
            TieBreakLaw::LowestIndex,
            false,
        )
        .is_ok());
        assert!(DiscreteBoundaryCertificate::certify_top_k(
            &close_within_s,
            &[0, 1],
            &eps_02,
            TieBreakLaw::LowestIndex,
            true,
        )
        .is_err());

        // 6. CheckpointLedger::verify fails closed until certified, and an empirical pass
        //    never waives a mandatory exact routing obligation.
        let ck = CheckpointKey::new(0, 0, 0, ObservableTarget::result(0));
        let mut ledger = CheckpointLedger::new(
            PrecisionContract::default_fidelity_margin(),
            DeclaredProvenance::default(),
        );
        ledger.declare_numerical(ck.clone(), DType::F32, None, None).unwrap();
        let obs = MeasuredErrorSummary::observe_use_f32(&ck.target, DType::F32, &[1.0], &[1.0]).unwrap();
        ledger.record_numerical(&ck, obs).unwrap();
        ledger.mark_mandatory_exact_discrete_boundary(
            "router.topk",
            "mandatory exact MoE routing boundary",
        );
        assert!(ledger.verify().is_err());
        assert!(ledger
            .attempt_empirical_waiver("router.topk")
            .unwrap_err()
            .contains("mandatory exact routing"));
        ledger.certify_discrete_boundary("router.topk", cert).unwrap();
        assert!(ledger.verify().is_ok());
    }
}
