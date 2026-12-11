//! Whether a candidate's measurements against the default admit it: the
//! caller's requirement applied to what [`super::comparison`] measured.
//! Measurements are facts of the candidate and the default; admission is a
//! pure function of them and the requirement, so the same stored
//! measurements answer for any requirement.
//!
//! A candidate is admitted when, at every point and rotation it was
//! observed at, every subject keeps the default's representation and shape,
//! every integer, Boolean and packed subject and every unwritten row is the
//! default's bit for bit, every value not finite in either is the same
//! bits, and every floating subject's relative RMS error `ε` satisfies the
//! fidelity-margin rule:
//!
//! ```text
//! N(ε) >= 0.5 * N(b_model) + margin_bits  <=>  ε <= 2^(-margin_bits) * sqrt(b_model)
//! ```
//!
//! where `b_model = max(b_sto, BF16_ROUNDING_RMS)` and `b_sto` combines the
//! unit's sharpest bound matrix weight noise (`weight_noise`) and activation
//! rounding step power in quadrature.
use super::comparison::{Difference, SubjectComparison, SubjectMeasurement};
use super::search::LaunchKey;
use super::tune::{Configuration, Exclusion, Outcome, TuningDisposition, TuningResult};
use seismic_lang::types::DType;
use serde::{Deserialize, Serialize};

/// Single real-unit policy parameter: minimum fidelity margin (in bits)
/// relative to half the model's storage-resolution fidelity (`0.5 * N(b_model)`).
/// Equivalent to `ε <= 2^(-MARGIN_BITS) * sqrt(max(b_sto, BF16_ROUNDING_RMS))`.
/// Owned canonically by `seismic_lang::precision::MARGIN_BITS_F64`.
pub const MARGIN_BITS: f64 = seismic_lang::precision::MARGIN_BITS_F64;

/// Fixed `DType::BF16` Gaussian relative RMS rounding noise (`0.21252 * 2^-7`).
/// Floors `b_model` so finer storage (F16 activations/weights, F32 norms)
/// preserves the same 1.130% floor while preventing F16 activations from
/// collapsing the allowance for coarse weights or attention/norm operations.
/// Owned canonically by `seismic_lang::precision::BF16_ROUNDING_RMS_F64`.
pub const BF16_ROUNDING_RMS: f64 = seismic_lang::precision::BF16_ROUNDING_RMS_F64;

/// What a unit's candidates are held to against its native default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NumericalRequirement {
    /// Every subject is the default's byte for byte.
    BitExact,
    /// Every floating subject's relative RMS error `ε` must satisfy
    /// `N(ε) >= 0.5 * N(b_model) + margin_bits` (`ε <= 2^(-margin_bits) * sqrt(b_model)`).
    /// `activation` is the floating type the unit's activations are stored as,
    /// when it binds one; `weight_noise` is the sharpest closed-form relative
    /// RMS rounding noise among the unit's bound matrix weight representations,
    /// or `None` for non-weight operations.
    FidelityMargin {
        margin_bits: f64,
        activation: Option<DType>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight_noise: Option<f64>,
    },
}

impl NumericalRequirement {
    /// The activation type subjects are measured against beside their own.
    pub fn activation(&self) -> Option<DType> {
        match self {
            Self::BitExact => None,
            Self::FidelityMargin { activation, .. } => *activation,
        }
    }

    /// The bound matrix weight representation's relative RMS rounding noise,
    /// when the unit binds one.
    pub fn weight_noise(&self) -> Option<f64> {
        match self {
            Self::BitExact => None,
            Self::FidelityMargin { weight_noise, .. } => *weight_noise,
        }
    }

    /// The fidelity margin policy parameter in bits, when not bit-exact.
    pub fn margin_bits(&self) -> Option<f64> {
        match self {
            Self::BitExact => None,
            Self::FidelityMargin { margin_bits, .. } => Some(*margin_bits),
        }
    }
}

/// Which yardstick governs admission. Both ratios of every subject are
/// measured and recorded whatever this is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoverningStep {
    /// Single-parameter fidelity margin against combined storage resolution
    /// (`b_model = max(b_sto, BF16_ROUNDING_RMS)`):
    /// `ε <= 2^(-margin_bits) * sqrt(b_model)`. Uses only `reference_power`,
    /// `step_power`, and `error_power` already recorded in `Difference`.
    FidelityMargin,
}

/// The step that governs admission.
pub const GOVERNING_STEP: GoverningStep = GoverningStep::FidelityMargin;

/// One candidate's measurements at one point: every subject of every
/// rotation. `key` is what determines them there ([`LaunchKey`]): candidates
/// with the same key at a point run the same work and share the observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumericalObservation {
    pub point: String,
    pub key: LaunchKey,
    pub rotations: Vec<Vec<SubjectMeasurement>>,
}

/// The constraint a subject violates.
#[derive(Clone, Debug, PartialEq)]
pub enum Constraint {
    /// Another representation, shape or kind of value.
    Layout,
    /// `differing` elements of a subject that admits no difference.
    Exact { differing: u64 },
    /// `mismatches` values not finite in either that are not the same bits.
    NonFinite { mismatches: u64 },
    /// Relative RMS error `eps` exceeds the fidelity-margin allowance
    /// `allowance = 2^(-margin_bits) * sqrt(b_model)`.
    FidelityMargin {
        eps: f64,
        b_model: f64,
        allowance: f64,
        margin_bits: f64,
        step: DType,
    },
}

/// The first constraint a candidate violates.
#[derive(Clone, Debug, PartialEq)]
pub struct Violation {
    pub point: String,
    pub rotation: usize,
    pub subject: String,
    pub constraint: Constraint,
}

impl std::fmt::Display for Violation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "subject {} at point {} rotation {}: ",
            self.subject, self.point, self.rotation
        )?;
        match &self.constraint {
            Constraint::Layout => f.write_str("representation, shape or kind differs"),
            Constraint::Exact { differing } => {
                write!(f, "{differing} elements differ where none may")
            }
            Constraint::NonFinite { mismatches } => {
                write!(f, "{mismatches} non-finite values are not the default's bits")
            }
            Constraint::FidelityMargin {
                eps,
                b_model,
                allowance,
                margin_bits,
                step,
            } => write!(
                f,
                "relative RMS error {eps:.6} exceeds allowance {allowance:.6} \
                 (b_model {b_model:.6}, margin {margin_bits} bits, step {step})"
            ),
        }
    }
}

impl Violation {
    /// The exclusion of a candidate this violation rejects.
    pub fn exclusion(&self) -> Exclusion {
        Exclusion::Validation {
            point: self.point.clone(),
            detail: self.to_string(),
        }
    }
}

struct FidelityEvaluation {
    step: DType,
    eps: f64,
    b_model: f64,
    allowance: f64,
    admitted: bool,
}

fn evaluate_fidelity_margin(
    difference: &Difference,
    margin_bits: f64,
    activation: Option<DType>,
    weight_noise: Option<f64>,
) -> Option<FidelityEvaluation> {
    let stored = difference.stored?;
    let step = activation.unwrap_or(stored);
    let act_power = difference
        .step_power
        .iter()
        .find(|sp| sp.dtype == step)
        .expect("a floating subject is measured against its own and the activation type")
        .power;
    let invalid = |eps, b_model, allowance| FidelityEvaluation {
        step,
        eps,
        b_model,
        allowance,
        admitted: false,
    };
    if margin_bits.is_nan() {
        return Some(invalid(f64::NAN, BF16_ROUNDING_RMS, 0.0));
    }
    let b_w = match weight_noise {
        Some(b) if b.is_finite() && b >= 0.0 => b,
        Some(_) => return Some(invalid(f64::NAN, BF16_ROUNDING_RMS, 0.0)),
        None => 0.0,
    };
    if !difference.error_power.is_finite() || difference.error_power < 0.0 {
        return Some(invalid(f64::NAN, BF16_ROUNDING_RMS, 0.0));
    }
    let storage_power = b_w * b_w * difference.reference_power + act_power;
    let b_sto = if difference.reference_power.is_finite()
        && difference.reference_power > 0.0
        && storage_power.is_finite()
        && storage_power > 0.0
    {
        Some((storage_power / difference.reference_power).sqrt())
    } else {
        None
    };
    if difference.error_power == 0.0 {
        let b_model = b_sto.unwrap_or(b_w).max(BF16_ROUNDING_RMS);
        let allowance = 2.0f64.powf(-margin_bits) * b_model.sqrt();
        return Some(FidelityEvaluation {
            step,
            eps: 0.0,
            b_model,
            allowance,
            admitted: true,
        });
    }
    // Nonzero error requires positive reference power and a nonzero storage yardstick.
    if !difference.reference_power.is_finite() || difference.reference_power <= 0.0 {
        return Some(invalid(f64::INFINITY, BF16_ROUNDING_RMS, 0.0));
    }
    let eps = (difference.error_power / difference.reference_power).sqrt();
    let Some(b_sto) = b_sto else {
        return Some(invalid(eps, 0.0, 0.0));
    };
    let b_model = b_sto.max(BF16_ROUNDING_RMS);
    let allowance = 2.0f64.powf(-margin_bits) * b_model.sqrt();
    Some(FidelityEvaluation {
        step,
        eps,
        b_model,
        allowance,
        admitted: eps <= allowance,
    })
}

/// Normalized error ratio (`ε / allowance`, where `<= 1.0` is admitted) of a
/// differing floating subject under `requirement`; none for a subject with no
/// floating scale.
pub fn governing_ratio(difference: &Difference, requirement: &NumericalRequirement) -> Option<f64> {
    let _ = GOVERNING_STEP;
    match requirement {
        NumericalRequirement::BitExact => difference.ratio(difference.stored?),
        NumericalRequirement::FidelityMargin {
            margin_bits,
            activation,
            weight_noise,
        } => {
            let eval = evaluate_fidelity_margin(difference, *margin_bits, *activation, *weight_noise)?;
            Some(if eval.eps == 0.0 && eval.admitted {
                0.0
            } else if !eval.admitted && (eval.allowance == 0.0 || !eval.eps.is_finite()) {
                if eval.eps.is_nan() {
                    f64::NAN
                } else {
                    f64::INFINITY
                }
            } else if eval.allowance == f64::INFINITY {
                0.0
            } else {
                eval.eps / eval.allowance
            })
        }
    }
}

fn violated(
    measurement: &SubjectMeasurement,
    requirement: &NumericalRequirement,
) -> Option<Constraint> {
    let difference = match &measurement.comparison {
        SubjectComparison::Identical => return None,
        SubjectComparison::Mismatched => return Some(Constraint::Layout),
        SubjectComparison::Differs(difference) => difference,
    };
    if difference.exact_mismatches > 0 {
        return Some(Constraint::Exact {
            differing: difference.exact_mismatches,
        });
    }
    if difference.non_finite_mismatches > 0 {
        return Some(Constraint::NonFinite {
            mismatches: difference.non_finite_mismatches,
        });
    }
    match requirement {
        NumericalRequirement::BitExact => Some(Constraint::Exact {
            differing: difference.differing,
        }),
        NumericalRequirement::FidelityMargin {
            margin_bits,
            activation,
            weight_noise,
        } => {
            let eval =
                evaluate_fidelity_margin(difference, *margin_bits, *activation, *weight_noise)?;
            (!eval.admitted).then_some(Constraint::FidelityMargin {
                eps: eval.eps,
                b_model: eval.b_model,
                allowance: eval.allowance,
                margin_bits: *margin_bits,
                step: eval.step,
            })
        }
    }
}

/// Admit `observation` under `requirement`, or name the first constraint it
/// violates.
pub fn admit(
    observation: &NumericalObservation,
    requirement: &NumericalRequirement,
) -> Result<(), Violation> {
    for (rotation, subjects) in observation.rotations.iter().enumerate() {
        for measurement in subjects {
            if let Some(constraint) = violated(measurement, requirement) {
                return Err(Violation {
                    point: observation.point.clone(),
                    rotation,
                    subject: measurement.subject.clone(),
                    constraint,
                });
            }
        }
    }
    Ok(())
}

/// How a stored record was served under a requirement other than the one
/// it was searched under.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reselection {
    /// What the search held its candidates to.
    pub searched: NumericalRequirement,
    /// Candidates the search rejected whose recorded measurements this
    /// requirement admits. The search took no timing, confirmation or
    /// coverage of them: none can be served, and none is tried again at
    /// this load.
    pub unserved: Vec<Configuration>,
}

/// Serve a stored record under `requirement`: of the choices its search
/// served in turn (its default, then each promotion, every one timed,
/// confirmed faster than the one before and covered), the last whose
/// measurements `requirement` admits. Nothing is formed or measured.
pub fn reselect(result: &mut TuningResult, requirement: &NumericalRequirement) {
    if result.requirement == *requirement {
        return;
    }
    let admitted = |configuration: &Configuration| {
        result
            .configurations
            .iter()
            .find(|record| record.configuration == *configuration)
            .is_none_or(|record| {
                record
                    .observations
                    .iter()
                    .all(|index| admit(&result.observations[*index], requirement).is_ok())
            })
    };
    let default = result
        .served
        .first()
        .expect("a unit serves its canonical default first")
        .clone();
    let chosen = result
        .served
        .iter()
        .rev()
        .find(|configuration| admitted(configuration))
        .unwrap_or(&default)
        .clone();
    let unserved = result
        .configurations
        .iter()
        .filter(|record| {
            matches!(
                record.outcome,
                Outcome::Excluded(Exclusion::Validation { .. })
            ) && admitted(&record.configuration)
        })
        .map(|record| record.configuration.clone())
        .collect();
    if chosen != result.overall {
        result.disposition = if chosen == default {
            TuningDisposition::CanonicalFallback {
                artifact: result
                    .configurations
                    .iter()
                    .find(|record| record.configuration == chosen)
                    .and_then(|record| record.artifact.clone())
                    .expect("a searched unit records its default's artifact"),
            }
        } else {
            TuningDisposition::QualifiedCandidate
        };
        result.overall = chosen;
    }
    result.reselection = Some(Reselection {
        searched: std::mem::replace(&mut result.requirement, requirement.clone()),
        unserved,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::comparison::StepPower;

    fn noise(name: &str) -> f64 {
        let id = seismic_lang::registry::representation(name)
            .unwrap_or_else(|| panic!("unknown repr {name}"));
        seismic_lang::registry::representation_info(id)
            .relative_rounding_noise()
            .unwrap_or_else(|| panic!("repr {name} has no rounding noise"))
    }

    /// A floating subject with `reference_power = 1.0`, candidate relative
    /// RMS error `eps`, and activation rounding noise `b_act`.
    fn measured(stored: DType, act: DType, b_act: f64, eps: f64) -> NumericalObservation {
        let mut step_power = vec![StepPower {
            dtype: act,
            power: b_act * b_act,
        }];
        if stored != act {
            let b_stored = match stored {
                DType::F16 => noise("f16"),
                DType::BF16 => noise("bf16"),
                DType::F32 => noise("f32"),
                _ => 0.0,
            };
            step_power.push(StepPower {
                dtype: stored,
                power: b_stored * b_stored,
            });
        }
        observation(vec![SubjectMeasurement {
            subject: "r0".into(),
            comparison: SubjectComparison::Differs(Difference {
                stored: Some(stored),
                elements: 1024,
                differing: 1024,
                exact_mismatches: 0,
                non_finite_mismatches: 0,
                error_power: eps * eps,
                reference_power: 1.0,
                maximum_absolute_error: eps,
                step_power,
            }),
        }])
    }

    fn observation(subjects: Vec<SubjectMeasurement>) -> NumericalObservation {
        NumericalObservation {
            point: "m512".into(),
            key: LaunchKey {
                launches: vec![0],
                values: [("PACK".to_owned(), 1)].into(),
            },
            rotations: vec![Vec::new(), subjects],
        }
    }

    fn margin(margin_bits: f64) -> NumericalRequirement {
        NumericalRequirement::FidelityMargin {
            margin_bits,
            activation: Some(DType::BF16),
            weight_noise: None,
        }
    }

    /// The verdict turns exactly at `ε = 2^(-margin_bits) * sqrt(b_model)`,
    /// and its message states the subject, point, error, allowance, b_model,
    /// and margin_bits.
    #[test]
    fn verdict_turns_at_exact_fidelity_margin_boundary() {
        let b_bf16 = BF16_ROUNDING_RMS;
        let allowance = 2.0f64.powf(-MARGIN_BITS) * b_bf16.sqrt();
        let at_boundary = measured(DType::BF16, DType::BF16, b_bf16, allowance);
        let just_under = measured(DType::BF16, DType::BF16, b_bf16, allowance * 0.999999);
        let just_over = measured(DType::BF16, DType::BF16, b_bf16, allowance * 1.000001);

        let req = margin(MARGIN_BITS);
        assert_eq!(admit(&at_boundary, &req), Ok(()));
        assert_eq!(admit(&just_under, &req), Ok(()));
        let violation = admit(&just_over, &req).unwrap_err();
        assert_eq!(violation.point, "m512");
        assert_eq!(violation.rotation, 1);
        assert_eq!(violation.subject, "r0");
        assert!(matches!(
            violation.constraint,
            Constraint::FidelityMargin {
                margin_bits,
                step: DType::BF16,
                ..
            } if margin_bits == MARGIN_BITS
        ));
        let detail = violation.to_string();
        assert!(detail.contains("subject r0 at point m512 rotation 1:"));
        assert!(detail.contains("margin 1.85 bits"));
        assert!(matches!(
            violation.exclusion(),
            Exclusion::Validation { point, .. } if point == "m512"
        ));

        // Equivalence between N(ε) >= 0.5*N(b_model) + M_bits and ε <= 2^(-M)*sqrt(b_model).
        let n_eps = -allowance.log2();
        let n_model = -b_bf16.log2();
        assert!((n_eps - (0.5 * n_model + MARGIN_BITS)).abs() < 1e-12);

        // NaN error is never admitted, even with arbitrarily loose margin_bits.
        let mut undefined = at_boundary;
        if let SubjectComparison::Differs(difference) = &mut undefined.rotations[1][0].comparison {
            difference.error_power = f64::NAN;
        }
        assert!(admit(&undefined, &margin(-1000.0)).is_err());
    }

    /// Comprehensive matrix verifying EVERY cell of:
    /// - Formats: F16, BF16, Q8_0, Q4_K, NVFP4, IQ3, Q3_K, Q2, TQ2_0, plus None (non-weight)
    /// - Activations: A = BF16 and A = F16
    /// - Techniques: ACC_F16, INT8, G2, FP8/e4m3, G3, s4/b1, and Bad (50%–85% error).
    #[test]
    fn fidelity_margin_admission_table_across_all_formats_activations_and_techniques() {
        let b_bf16 = noise("bf16");
        let b_f16 = noise("f16");

        // (label, repr_name_or_none)
        let formats: &[(&str, Option<&str>)] = &[
            ("None", None),
            ("F16", Some("f16")),
            ("BF16", Some("bf16")),
            ("Q8_0", Some("q8g32s")),
            ("Q4_K", Some("q4k")),
            ("NVFP4", Some("nvfp4g16")),
            ("IQ3", Some("iq3s")),
            ("Q3_K", Some("q3k")),
            ("Q2", Some("q2k")),
            ("TQ2_0", Some("q2g256")),
        ];

        // Representative candidate relative RMS errors ε for each technique:
        // - ACC_F16:  0.05% (FP16 accumulation)
        // - INT8:     0.60% (per-row/group INT8 activation quantization)
        // - G2:       1.00% (2-lane packed accumulator)
        // - FP8/e4m3: 2.656% (E4M3 minifloat Gaussian RMS)
        // - G3:       5.00% (3-lane packed accumulator)
        // - s4/b1:    10.50% (INT4 / 1-bit activation multiplier)
        // - Bad-50:   50.00% (output-destroying)
        // - Bad-85:   85.00% (output-destroying)
        let techniques: &[(&str, f64)] = &[
            ("ACC_F16", 0.00050),
            ("INT8", 0.00600),
            ("G2", 0.01000),
            ("FP8/e4m3", 0.02656),
            ("G3", 0.05000),
            ("s4/b1", 0.10500),
            ("Bad-50", 0.50000),
            ("Bad-85", 0.85000),
        ];

        // Expected admission matrix for (format, technique) under MARGIN_BITS = 1.85.
        // BF16 floor ensures A=F16 and A=BF16 produce identical verdicts.
        let expected = |fmt: &str, tech: &str| -> bool {
            match tech {
                "ACC_F16" | "INT8" | "G2" => true,
                "FP8/e4m3" | "G3" => {
                    matches!(fmt, "Q4_K" | "NVFP4" | "IQ3" | "Q3_K" | "Q2" | "TQ2_0")
                }
                "s4/b1" => matches!(fmt, "Q3_K" | "Q2" | "TQ2_0"),
                "Bad-50" | "Bad-85" => false,
                _ => unreachable!("unknown technique {tech}"),
            }
        };

        for (act, b_act) in [(DType::BF16, b_bf16), (DType::F16, b_f16)] {
            for &(fmt, repr) in formats {
                let weight_noise = repr.map(noise);
                let req = NumericalRequirement::FidelityMargin {
                    margin_bits: MARGIN_BITS,
                    activation: Some(act),
                    weight_noise,
                };
                for &(tech, eps) in techniques {
                    let obs = measured(act, act, b_act, eps);
                    let got = admit(&obs, &req).is_ok();
                    let want = expected(fmt, tech);
                    assert_eq!(
                        got, want,
                        "format={fmt} (w_noise={weight_noise:?}) A={act} tech={tech} (eps={eps:.5}): \
                         got admitted={got}, expected {want}"
                    );
                }
            }
        }
    }

    /// Preserves all exact-match hard constraints (`Layout`, `Exact`,
    /// `NonFinite`, zero yardstick, and invalid weight_noise) regardless of
    /// `margin_bits`.
    #[test]
    fn hard_constraints_and_zero_yardstick_hold_under_any_margin() {
        let loose = NumericalRequirement::FidelityMargin {
            margin_bits: -1000.0,
            activation: Some(DType::BF16),
            weight_noise: None,
        };
        let exact = |differing| Difference {
            stored: None,
            elements: 8,
            differing,
            exact_mismatches: differing,
            non_finite_mismatches: 0,
            error_power: 0.,
            reference_power: 0.,
            maximum_absolute_error: 0.,
            step_power: Vec::new(),
        };
        let subject = |comparison| SubjectMeasurement {
            subject: "i2".into(),
            comparison,
        };
        let constraint = |comparison, requirement: &NumericalRequirement| {
            admit(&observation(vec![subject(comparison)]), requirement)
                .err()
                .map(|violation| violation.constraint)
        };
        assert_eq!(constraint(SubjectComparison::Identical, &loose), None);
        assert_eq!(
            constraint(SubjectComparison::Identical, &NumericalRequirement::BitExact),
            None
        );
        assert_eq!(
            constraint(SubjectComparison::Mismatched, &loose),
            Some(Constraint::Layout)
        );
        assert_eq!(
            constraint(SubjectComparison::Differs(exact(3)), &loose),
            Some(Constraint::Exact { differing: 3 })
        );
        let non_finite = measured(DType::BF16, DType::BF16, BF16_ROUNDING_RMS, 0.001);
        let mut non_finite_obs = non_finite;
        if let SubjectComparison::Differs(difference) = &mut non_finite_obs.rotations[1][0].comparison {
            difference.non_finite_mismatches = 2;
        }
        assert_eq!(
            admit(&non_finite_obs, &loose).err().map(|v| v.constraint),
            Some(Constraint::NonFinite { mismatches: 2 })
        );
        // Zero yardstick (`step_power == 0` and no weight_noise) permits no nonzero error.
        let zero_yardstick = measured(DType::BF16, DType::BF16, 0.0, 0.0001);
        assert!(admit(&zero_yardstick, &loose).is_err());
        assert_eq!(
            governing_ratio(
                match &zero_yardstick.rotations[1][0].comparison {
                    SubjectComparison::Differs(d) => d,
                    _ => unreachable!(),
                },
                &loose,
            ),
            Some(f64::INFINITY)
        );
        // Zero error even with zero yardstick is admitted (no difference).
        let zero_error = measured(DType::BF16, DType::BF16, 0.0, 0.0);
        assert_eq!(admit(&zero_error, &margin(MARGIN_BITS)), Ok(()));
        // Zero reference power with nonzero error is rejected.
        let mut zero_ref = measured(DType::BF16, DType::BF16, BF16_ROUNDING_RMS, 0.001);
        if let SubjectComparison::Differs(difference) = &mut zero_ref.rotations[1][0].comparison {
            difference.reference_power = 0.0;
        }
        assert!(admit(&zero_ref, &loose).is_err());
        // Invalid (negative / NaN / Inf) weight_noise never admits nonzero error.
        let obs = measured(DType::BF16, DType::BF16, BF16_ROUNDING_RMS, 0.001);
        for bad in [-0.1, f64::NAN, f64::INFINITY] {
            let bad_req = NumericalRequirement::FidelityMargin {
                margin_bits: -1000.0,
                activation: Some(DType::BF16),
                weight_noise: Some(bad),
            };
            assert!(admit(&obs, &bad_req).is_err());
        }
        // Within margin, yet BitExact rejects nonzero difference.
        assert_eq!(
            admit(&obs, &NumericalRequirement::BitExact)
                .err()
                .map(|v| v.constraint),
            Some(Constraint::Exact { differing: 1024 })
        );
    }

    /// A record searched under `MARGIN_BITS` whose search served its default,
    /// then `ROWS` 2 (ε = 0.5%), then `ROWS` 4 (ε = 1.0%), measured `ROWS` 8
    /// (ε = 0.2%) without ever promoting it, and rejected `ROWS` 16 (ε = 3.0%).
    fn searched() -> TuningResult {
        use crate::native::tune::{
            ConfigurationRecord, PointMeasurement, PointRecord, TuningMethod, TuningTime,
        };
        let configuration = |rows: u64| Configuration {
            statics: Default::default(),
            params: [("ROWS".to_owned(), rows)].into(),
            launches: Vec::new(),
        };
        let mut observations = Vec::new();
        let mut record = |rows: u64, errors: &[f64], outcome: Outcome| ConfigurationRecord {
            launches: Vec::new(),
            formation: None,
            configuration: configuration(rows),
            artifact: Some(format!("artifact-{rows}")),
            observations: ["m1", "m512"]
                .iter()
                .zip(errors)
                .map(|(point, &eps)| {
                    let mut obs = measured(DType::BF16, DType::BF16, BF16_ROUNDING_RMS, eps);
                    obs.point = (*point).into();
                    obs.key = LaunchKey {
                        launches: vec![0],
                        values: [("ROWS".to_owned(), rows)].into(),
                    };
                    obs.rotations = vec![obs.rotations[1].clone()];
                    observations.push(obs);
                    observations.len() - 1
                })
                .collect(),
            outcome,
        };
        let timed = |confirmed: bool| {
            let measured = vec![PointMeasurement {
                point: "m1".into(),
                key: LaunchKey {
                    launches: vec![0],
                    values: Default::default(),
                },
                median_seconds: 1e-3,
                deviation_seconds: 0.,
                samples: vec![1e-3],
                repetitions: 1,
                rotation_bytes: 0,
            }];
            Outcome::Measured {
                confirmed: if confirmed { measured.clone() } else { Vec::new() },
                points: measured,
            }
        };
        let configurations = vec![
            record(1, &[], timed(true)),
            record(2, &[0.005, 0.005], timed(true)),
            record(4, &[0.010, 0.006], timed(true)),
            record(8, &[0.002], timed(false)),
            record(
                16,
                &[0.030],
                Outcome::Excluded(Exclusion::Validation {
                    point: "m1".into(),
                    detail: "beyond margin".into(),
                }),
            ),
        ];
        TuningResult {
            disposition: TuningDisposition::QualifiedCandidate,
            tuning_identity: "device".into(),
            entry: "dense".into(),
            backend: "metal".into(),
            points: ["m1", "m512"]
                .map(|label| PointRecord {
                    label: label.into(),
                    weight: 1.,
                    class: None,
                })
                .into(),
            requirement: margin(MARGIN_BITS),
            observations,
            served: [1, 2, 4].map(configuration).into(),
            reselection: None,
            implementation_identity: "implementation".into(),
            parameters: Vec::new(),
            configurations,
            overall: configuration(4),
            method: TuningMethod::Census,
            time: TuningTime::default(),
            coverage: None,
            default_launches: Vec::new(),
        }
    }

    /// A stored record is served under another `margin_bits` from its
    /// measurements alone: the last choice its search served that the margin
    /// admits.
    #[test]
    fn reselection_serves_the_last_promoted_choice_the_requirement_admits() {
        let rows = |result: &TuningResult| result.overall.params["ROWS"];
        let reselected = |margin_bits: f64| {
            let mut result = searched();
            reselect(&mut result, &margin(margin_bits));
            result
        };
        // Same margin_bits: unchanged.
        assert_eq!(reselected(MARGIN_BITS), searched());
        // Stricter than ROWS 4's 1.0% error (2.5 bits -> ~0.72%), looser than ROWS 2's 0.5%:
        let stricter = reselected(2.5);
        assert_eq!(rows(&stricter), 2);
        assert_eq!(stricter.disposition, TuningDisposition::QualifiedCandidate);
        assert_eq!(stricter.requirement, margin(2.5));
        assert_eq!(
            stricter.reselection,
            Some(Reselection {
                searched: margin(MARGIN_BITS),
                unserved: Vec::new(),
            })
        );
        // Stricter than both promotions (4.0 bits -> ~0.25%): falls back to default (ROWS 1),
        // never serving unpromoted ROWS 8 (0.2%).
        let strictest = reselected(4.0);
        assert_eq!(rows(&strictest), 1);
        assert_eq!(
            strictest.disposition,
            TuningDisposition::CanonicalFallback {
                artifact: "artifact-1".into(),
            }
        );
        // Looser (0.0 bits -> ~4.07%): ROWS 4 stays served, rejected ROWS 16 (3.0%) is unserved.
        let looser = reselected(0.0);
        assert_eq!(rows(&looser), 4);
        let unserved = &looser.reselection.as_ref().unwrap().unserved;
        assert_eq!(unserved.len(), 1);
        assert_eq!(unserved[0].params["ROWS"], 16);
        // Bit-exactness admits none of them.
        let mut exact = searched();
        reselect(&mut exact, &NumericalRequirement::BitExact);
        assert_eq!(rows(&exact), 1);
        // Measurements and served history remain untouched.
        let stored = searched();
        for result in [&stricter, &strictest, &looser, &exact] {
            assert_eq!(result.observations, stored.observations);
            assert_eq!(result.configurations, stored.configurations);
            assert_eq!(result.served, stored.served);
        }
    }
}
