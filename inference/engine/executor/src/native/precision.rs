//! The caller's numerical requirement for a load: `margin_bits`, the
//! minimum fidelity margin (in bits) relative to half the model's
//! storage-resolution fidelity (`0.5 * N(b_model)`), and whether a streamed
//! load's misses may be computed on the CPU in its own arithmetic. There are
//! no per-operation tolerances and no precision declarations.
use seismic::precision::{CheckpointLedger, DeclaredProvenance, ValidityDomain};
use seismic::{FidelityMargin, Finite, PrecisionContract};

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

/// A checked profile carrying its scoped [`CheckpointLedger`] and explicit
/// [`ValidityDomain`] rather than discarding everything except scalar
/// `margin_bits`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedNumericalProfile {
    margin: FidelityMargin,
    cpu_sites: bool,
    ledger: CheckpointLedger,
}

impl ResolvedNumericalProfile {
    /// Fidelity margin in bits: `N(ε) >= 0.5 * N(b_model) + margin_bits`.
    pub fn margin_bits(&self) -> f64 {
        self.margin.margin_bits.get()
    }

    /// The engine's standard profile, resolved.
    pub fn standard() -> &'static Self {
        static STANDARD: std::sync::OnceLock<ResolvedNumericalProfile> = std::sync::OnceLock::new();
        STANDARD.get_or_init(|| {
            NumericalProfile::standard()
                .resolve()
                .expect("the standard profile resolves")
        })
    }

    /// All measured outputs share the load's policy. The evidence for each
    /// output carries its actual bound weights and activation representation.
    pub fn contract(&self) -> PrecisionContract {
        PrecisionContract::from_fidelity_margin(self.margin)
    }

    /// Scoped [`CheckpointLedger`] carried by this resolved numerical profile.
    pub fn ledger(&self) -> &CheckpointLedger {
        &self.ledger
    }

    /// Canonical SHA-256 digest of the carried [`CheckpointLedger`].
    pub fn ledger_digest(&self) -> [u8; 32] {
        self.ledger.stable_digest()
    }

    /// Explicit validity domain (`ContinuousAffine` vs `DiscreteBoundary`) of
    /// this profile's numerical scope.
    pub fn validity_domain(&self) -> &ValidityDomain {
        self.ledger.validity_domain()
    }

    /// Return a scoped copy of this profile whose ledger explicitly records a
    /// discrete routing/argmax/top-k boundary (requiring empirical
    /// `--yardstick-perturbed` verification rather than affine closure).
    pub fn with_discrete_boundary(
        &self,
        site: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        let mut scoped = self.clone();
        scoped.ledger.mark_discrete_boundary(site, reason);
        scoped
    }

    /// Construct a fresh [`CheckpointLedger`] inheriting this profile's
    /// [`PrecisionContract`] and [`ValidityDomain`] for a concrete trial or
    /// execution scope.
    pub fn scoped_ledger(&self, provenance: DeclaredProvenance) -> CheckpointLedger {
        let mut ledger = CheckpointLedger::new(self.contract(), provenance);
        ledger.join_validity(self.validity_domain());
        ledger
    }

    pub(crate) fn site_requirement(&self) -> Option<PrecisionContract> {
        self.cpu_sites.then(|| self.contract())
    }
}

impl NumericalProfile {
    /// The engine's standard profile.
    pub fn standard() -> Self {
        Self {
            margin_bits: FidelityMargin::CANONICAL.margin_bits,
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
        let serde_json::Value::Object(stated) =
            serde_json::from_slice(bytes).map_err(|error| error.to_string())?
        else {
            return Err("a numerical profile is a JSON object".into());
        };
        let serde_json::Value::Object(mut profile) =
            serde_json::to_value(Self::standard()).expect("a profile serializes")
        else {
            unreachable!("a profile serializes as an object")
        };
        profile.extend(stated);
        serde_json::from_value(serde_json::Value::Object(profile))
            .map_err(|error| error.to_string())
    }

    pub fn resolve(&self) -> Result<ResolvedNumericalProfile, String> {
        let margin = FidelityMargin {
            margin_bits: self.margin_bits,
            ..FidelityMargin::CANONICAL
        };
        let ledger = CheckpointLedger::new(
            PrecisionContract::from_fidelity_margin(margin),
            DeclaredProvenance::default(),
        );
        Ok(ResolvedNumericalProfile {
            margin,
            cpu_sites: self.cpu_sites,
            ledger,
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
            parsed.resolve().unwrap().site_requirement().is_some(),
            "a profile approves CPU sites unless it says otherwise"
        );
        let unsited = NumericalProfile::from_json(br#"{"cpu_sites":false}"#).unwrap();
        assert_eq!(
            unsited,
            NumericalProfile {
                cpu_sites: false,
                ..NumericalProfile::standard()
            }
        );
        assert_eq!(unsited.resolve().unwrap().site_requirement(), None);
        assert!(
            NumericalProfile::from_json(br#"{"cpu_site":false}"#).is_err(),
            "an unknown field is refused"
        );
        assert!(NumericalProfile::from_json(b"[]").is_err());
        assert_eq!(
            ResolvedNumericalProfile::standard(),
            &NumericalProfile::standard().resolve().unwrap()
        );
        assert_eq!(
            ResolvedNumericalProfile::standard().contract(),
            PrecisionContract::default_fidelity_margin(),
        );
        let resolved = parsed.resolve().unwrap();
        assert_eq!(
            resolved.site_requirement(),
            Some(PrecisionContract::FidelityMargin {
                margin_bits: parsed.margin_bits,
                floor_rms: FidelityMargin::CANONICAL.floor_rms,
            }),
        );
        assert_eq!(resolved.validity_domain(), &ValidityDomain::ContinuousAffine);
        assert_eq!(resolved.ledger_digest(), resolved.ledger().stable_digest());
        assert_ne!(
            resolved.ledger_digest(),
            ResolvedNumericalProfile::standard().ledger_digest()
        );
        let routed = resolved.with_discrete_boundary(
            "decoder.routed_ffn",
            "MoE routing crosses a discrete top-k boundary",
        );
        assert!(routed.validity_domain().requires_empirical_yardstick());
        assert_ne!(routed.ledger_digest(), resolved.ledger_digest());
        let child = routed.scoped_ledger(DeclaredProvenance::default());
        assert_eq!(child.validity_domain(), routed.validity_domain());
    }
}
