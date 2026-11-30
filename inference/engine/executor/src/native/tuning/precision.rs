//! The caller's numerical requirement for a load: `margin_bits`, the
//! minimum fidelity margin (in bits) relative to half the model's
//! storage-resolution fidelity (`0.5 * N(b_model)`), and whether a streamed
//! load's misses may be computed on the CPU in its own arithmetic. There are
//! no per-operation tolerances and no precision declarations.
use seismic::{BoundEntry, Entry, Finite, NumericalRequirement};

/// A load's profile. It crosses the worker wire in the load's manifest, so
/// it serializes every field; a profile file states only what differs from
/// the standard ([`Self::read`]).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericalProfile {
    pub margin_bits: Finite,
    /// Whether a streamed layer's CPU site may compute its misses: its
    /// arithmetic is admitted against `margin_bits` by its own qualification.
    /// Without, no site verdict is requested or used and every miss is the
    /// device's.
    pub cpu_sites: bool,
}

/// A checked profile.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedNumericalProfile {
    margin_bits: f64,
    cpu_sites: bool,
}

/// The standard fidelity margin in bits: `1.85` bits above half the model's
/// storage-resolution fidelity (`ε <= 2^(-1.85) * sqrt(max(b_sto, 1.660e-3))`).
const STANDARD_MARGIN_BITS: Finite = Finite::from_finite(seismic::MARGIN_BITS);

/// The element parameter a kernel's activations are stored as, where the
/// kernel has one.
const ACTIVATION_ELEMENT: &str = "A";

/// The finest (minimum) relative rounding noise among `weights`, or `None`
/// when no weight carries floating/quantized rounding noise.
fn min_weight_noise(weights: impl IntoIterator<Item = seismic::Element>) -> Option<f64> {
    weights
        .into_iter()
        .filter_map(|element| element.relative_rounding_noise())
        .reduce(f64::min)
}

impl ResolvedNumericalProfile {
    /// Fidelity margin in bits: `N(ε) >= 0.5 * N(b_model) + margin_bits`.
    pub fn margin_bits(&self) -> f64 {
        self.margin_bits
    }

    /// The engine's standard profile, resolved.
    pub fn standard() -> &'static Self {
        static STANDARD: std::sync::OnceLock<ResolvedNumericalProfile> =
            std::sync::OnceLock::new();
        STANDARD.get_or_init(|| {
            NumericalProfile::standard()
                .resolve()
                .expect("the standard profile resolves")
        })
    }

    /// What the candidates of the unit of `entry` are held to under this
    /// profile: fidelity margin against the unit's storage resolution (sharpest
    /// bound matrix weight noise combined in quadrature with activation rounding
    /// noise).
    pub(super) fn requirement<E: Entry>(&self, entry: &BoundEntry<E>) -> NumericalRequirement {
        let activation = entry
            .element(ACTIVATION_ELEMENT)
            .and_then(|element| element.dtype());
        self.requirement_with_weights(activation, entry.matrix_weights())
    }

    /// What a unit whose activations are stored as `activation` (with no bound
    /// weights) is held to under this profile.
    pub(crate) fn requirement_of(&self, activation: Option<seismic::DType>) -> NumericalRequirement {
        self.requirement_with_weights(activation, std::iter::empty())
    }

    /// What a unit with activations `activation` and bound weights `weights`
    /// is held to under this profile.
    pub(crate) fn requirement_with_weights(
        &self,
        activation: Option<seismic::DType>,
        weights: impl IntoIterator<Item = seismic::Element>,
    ) -> NumericalRequirement {
        NumericalRequirement::FidelityMargin {
            margin_bits: self.margin_bits,
            activation: activation.filter(|dtype| dtype.is_float()),
            weight_noise: min_weight_noise(weights),
        }
    }

    /// What a streamed layer's CPU site, whose pool computes in `activation`
    /// over `weights`, is held to under this profile
    /// ([`Self::requirement_with_weights`]); none where the profile approves no
    /// CPU site ([`NumericalProfile::cpu_sites`]), so no verdict is requested or
    /// read and every miss is the device's.
    pub(crate) fn site_requirement(
        &self,
        activation: Option<seismic::DType>,
        weights: impl IntoIterator<Item = seismic::Element>,
    ) -> Option<NumericalRequirement> {
        self.cpu_sites
            .then(|| self.requirement_with_weights(activation, weights))
    }
}

impl NumericalProfile {
    /// The engine's standard profile.
    pub fn standard() -> Self {
        Self {
            margin_bits: STANDARD_MARGIN_BITS,
            cpu_sites: true,
        }
    }

    /// The profile file at `path` (`--numerical-profile`).
    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        std::fs::read(path)
            .map_err(|error| error.to_string())
            .and_then(|bytes| Self::from_json(&bytes))
            .map_err(|error| format!("numerical profile {}: {error}", path.display()))
    }

    /// A profile file's: the standard profile with the fields the file's
    /// object states in place of its own, so `{"cpu_sites": false}` is the
    /// standard margin with no CPU sites. A field the profile does not have is
    /// refused.
    fn from_json(bytes: &[u8]) -> Result<Self, String> {
        let serde_json::Value::Object(stated) = serde_json::from_slice(bytes).map_err(|error| error.to_string())? else {
            return Err("a numerical profile is a JSON object".into());
        };
        let serde_json::Value::Object(mut profile) =
            serde_json::to_value(Self::standard()).expect("a profile serializes")
        else {
            unreachable!("a profile serializes as an object")
        };
        profile.extend(stated);
        serde_json::from_value(serde_json::Value::Object(profile)).map_err(|error| error.to_string())
    }

    pub fn resolve(&self) -> Result<ResolvedNumericalProfile, String> {
        Ok(ResolvedNumericalProfile {
            margin_bits: self.margin_bits.get(),
            cpu_sites: self.cpu_sites,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_resolve_to_their_margin_bits_and_refuse_unknown_fields() {
        let looser = NumericalProfile {
            margin_bits: Finite::from_finite(0.5),
            cpu_sites: true,
        };
        assert_eq!(looser.resolve().unwrap().margin_bits(), 0.5);
        assert!(Finite::new(f64::NAN).is_err());
        assert!(Finite::new(f64::INFINITY).is_err());
        let parsed = NumericalProfile::from_json(br#"{"margin_bits":2.5}"#).unwrap();
        assert_eq!(parsed.resolve().unwrap().margin_bits(), 2.5);
        assert!(
            parsed.resolve().unwrap().site_requirement(None, []).is_some(),
            "a profile approves CPU sites unless it says otherwise"
        );
        let unsited = NumericalProfile::from_json(br#"{"cpu_sites":false}"#).unwrap();
        assert_eq!(unsited, NumericalProfile { cpu_sites: false, ..NumericalProfile::standard() });
        assert_eq!(unsited.resolve().unwrap().site_requirement(None, []), None);
        assert!(NumericalProfile::from_json(br#"{"cpu_site":false}"#).is_err(), "an unknown field is refused");
        assert!(NumericalProfile::from_json(b"[]").is_err());
        assert_eq!(
            ResolvedNumericalProfile::standard(),
            &NumericalProfile::standard().resolve().unwrap()
        );
        assert_eq!(ResolvedNumericalProfile::standard().margin_bits(), seismic::MARGIN_BITS);
    }

    #[test]
    fn matrix_weights_resolve_from_typed_contract_roles_invariantly_across_renames_and_1d_norms() {
        use seismic_lang::checked::{SourceFile, check_source};

        let check_entry = |source: &str, name: &str| {
            let mut set = seismic_std::sources();
            set.push(SourceFile {
                path: "contract_test.seismic".into(),
                text: source.into(),
            });
            let module = check_source(set).unwrap();
            let id = module.entry_named(name).unwrap();
            module
                .entries()
                .iter()
                .find(|entry| entry.id == id)
                .unwrap()
                .clone()
        };

        let baseline = check_entry(
            "fn proj[M, N0, N1, K](source: &tensor[M, K] A, w0: &tensor[N0, K] W0, w1: &tensor[N1, K] W1) -> (tensor[M, N0] f32, tensor[M, N1] f32):\n    let mut y0 = tensor[M, N0] f32\n    let mut y1 = tensor[M, N1] f32\n    linear(source, w0, y0)\n    linear(source, w1, y1)\n    return (y0, y1)\n",
            "proj",
        );
        let renamed_with_norm = check_entry(
            "fn proj[M, N0, N1, K](source: &tensor[M, K] A, norm: &tensor[K] Scale, w0: &tensor[N0, K] Gate, w1: &tensor[N1, K] Coarse, eps: f32) -> (tensor[M, N0] f32, tensor[M, N1] f32):\n    let mut normed = tensor[M, K] A\n    let mut y0 = tensor[M, N0] f32\n    let mut y1 = tensor[M, N1] f32\n    rms_norm(source, norm, normed, eps)\n    linear(normed, w0, y0)\n    linear(normed, w1, y1)\n    return (y0, y1)\n",
            "proj",
        );

        assert_eq!(baseline.matrix_weights, vec!["W0", "W1"]);
        assert_eq!(renamed_with_norm.matrix_weights, vec!["Gate", "Coarse"]);

        let req_for = |entry: &seismic_lang::checked::EntryInfo, bindings: &[(&str, seismic::Element)]| {
            let activation = bindings
                .iter()
                .find(|(name, _)| *name == ACTIVATION_ELEMENT)
                .and_then(|(_, e)| e.dtype());
            let weights = bindings
                .iter()
                .filter(|(name, _)| entry.matrix_weights.iter().any(|w| w == name))
                .map(|&(_, e)| e);
            ResolvedNumericalProfile::standard().requirement_with_weights(activation, weights)
        };

        let bf16 = seismic::Element::bf16();
        let f32e = seismic::Element::f32();
        let q2k = seismic::Element::named("q2k").unwrap();

        let baseline_req = req_for(&baseline, &[("A", bf16), ("W0", bf16), ("W1", q2k)]);
        let renamed_req = req_for(
            &renamed_with_norm,
            &[("A", bf16), ("Scale", f32e), ("Gate", bf16), ("Coarse", q2k)],
        );
        assert_eq!(baseline_req, renamed_req);
        assert_eq!(
            baseline_req,
            NumericalRequirement::FidelityMargin {
                margin_bits: seismic::MARGIN_BITS,
                activation: Some(seismic::DType::BF16),
                weight_noise: bf16.relative_rounding_noise(),
            }
        );
    }

    #[test]
    fn compiled_kernel_entries_resolve_matrix_weights_excluding_1d_norms_and_2d_norm_inputs() {
        let profile = ResolvedNumericalProfile::standard();
        let bf16 = seismic::Element::bf16();
        let f32e = seismic::Element::f32();
        let q4k = seismic::Element::named("q4k").unwrap();
        let q2k = seismic::Element::named("q2k").unwrap();

        let segmented = magnitude_kernels::project_segments::native_entry_with(
            magnitude_kernels::project_segments::Elements {
                A: bf16,
                W0: bf16,
                W1: q2k,
                W2: q2k,
                W3: q2k,
                Y: bf16,
            },
        );
        assert_eq!(
            profile.requirement(&segmented),
            NumericalRequirement::FidelityMargin {
                margin_bits: seismic::MARGIN_BITS,
                activation: Some(seismic::DType::BF16),
                weight_noise: bf16.relative_rounding_noise(),
            }
        );

        let routed_shared = magnitude_kernels::routed_route_shared::native_entry_with(
            magnitude_kernels::routed_route_shared::Elements {
                NW: bf16,
                RW: q4k,
                SRW: f32e,
                SGW: q4k,
                SUW: q4k,
                A: bf16,
            },
        );
        assert_eq!(
            profile.requirement(&routed_shared),
            NumericalRequirement::FidelityMargin {
                margin_bits: seismic::MARGIN_BITS,
                activation: Some(seismic::DType::BF16),
                weight_noise: q4k.relative_rounding_noise(),
            }
        );

        let stream_down = magnitude_kernels::stream_mix_down::native_entry_with(
            magnitude_kernels::stream_mix_down::Elements {
                NW: bf16,
                DW: q4k,
                IW: q4k,
                A: bf16,
            },
        );
        assert_eq!(
            profile.requirement(&stream_down),
            NumericalRequirement::FidelityMargin {
                margin_bits: seismic::MARGIN_BITS,
                activation: Some(seismic::DType::BF16),
                weight_noise: q4k.relative_rounding_noise(),
            }
        );

        let rel_bias = magnitude_kernels::rel_bias_project::native_entry_with(
            magnitude_kernels::rel_bias_project::Elements {
                A: bf16,
                W: q4k,
            },
        );
        assert_eq!(
            profile.requirement(&rel_bias),
            NumericalRequirement::FidelityMargin {
                margin_bits: seismic::MARGIN_BITS,
                activation: Some(seismic::DType::BF16),
                weight_noise: q4k.relative_rounding_noise(),
            }
        );

        let attn_rel = magnitude_kernels::attention_rel_bias::native_entry_with(
            magnitude_kernels::attention_rel_bias::Elements { A: bf16 },
        );
        assert_eq!(
            profile.requirement(&attn_rel),
            NumericalRequirement::FidelityMargin {
                margin_bits: seismic::MARGIN_BITS,
                activation: Some(seismic::DType::BF16),
                weight_noise: None,
            }
        );
    }
}
