//! The one extension point for model architectures (integration spec §4.3).
//!
//! A family recognizes artifact headers, builds the family-neutral
//! [`ModelDefinition`], and supplies its input adapter and media placeholder
//! policy. Everything downstream consumes the definition and the adapter
//! trait only, so adding a family changes nothing above this contract.

use crate::{ModelDefinition, ModelInputAdapter, SublayerIndex, TapPoint};
use magnitude_artifacts::{
    gguf::{Directory, Value},
    PackageIdentity, TokenId, UnsupportedReason,
};
use std::{error, fmt};

/// A registered family rejected material it recognized: every unsupported
/// feature it can name, and the developer text that describes the refusal.
/// `reasons` is never empty: malformed material is `Unreadable`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyError {
    pub reasons: Vec<UnsupportedReason>,
    pub detail: String,
}

impl FamilyError {
    /// Material whose header does not describe a model the family can
    /// build: a required weight is missing, or values contradict each other.
    pub fn invalid(detail: impl Into<String>) -> Self {
        Self::unsupported(vec![UnsupportedReason::Unreadable], detail)
    }

    /// A metadata key the family requires that the header omits.
    pub fn missing_metadata(key: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::unsupported(
            vec![UnsupportedReason::MissingMetadata { key: key.into() }],
            detail,
        )
    }

    /// A metadata key present with a value the family does not read.
    pub fn metadata(key: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::unsupported(
            vec![UnsupportedReason::UnrecognizedMetadata { key: key.into() }],
            detail,
        )
    }

    /// A drafter, head or projector that disagrees with the target it is
    /// bound to.
    pub fn mismatch(detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self::unsupported(
            vec![UnsupportedReason::TargetMismatch {
                detail: detail.clone(),
            }],
            detail,
        )
    }

    pub fn unsupported(reasons: Vec<UnsupportedReason>, detail: impl Into<String>) -> Self {
        let detail = detail.into();
        debug_assert!(!reasons.is_empty(), "a family refusal names no reason: {detail}");
        Self { reasons, detail }
    }
}

impl fmt::Display for FamilyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl error::Error for FamilyError {}

/// The package tokenizer's view a family needs to configure its adapter:
/// the identity of a special marker that must encode to exactly one token.
pub trait MarkerTokens {
    fn marker(&self, text: &str) -> Result<TokenId, FamilyError>;
}

/// The input adapter a family configures for one package.
pub type FamilyInputAdapter = Box<dyn ModelInputAdapter + Send + Sync>;

pub trait ModelFamily: Send + Sync {
    /// Stable family name, for diagnostics.
    fn name(&self) -> &'static str;

    /// The `general.architecture` values this family claims. Claiming an
    /// architecture is recognition only: whether the family admits the
    /// file's feature set is decided by [`Self::inspect`], so a refusal names
    /// what it does not admit instead of disowning the file.
    fn architectures(&self) -> &'static [&'static str];

    /// Why Magnitude withholds this family from serving, when it does: a
    /// defect that makes its output wrong although its packages interpret.
    /// Recognition and inspection are unaffected, so the engine still runs
    /// the family; the service refuses to serve it, with this reason.
    fn withheld(&self) -> Option<&'static str> {
        None
    }

    /// Whether this family claims the target's architecture.
    fn recognizes(&self, target: &Directory) -> bool {
        target
            .value("general.architecture")
            .and_then(Value::string)
            .is_some_and(|architecture| self.architectures().contains(&architecture))
    }

    /// Build the numerical definition of a recognized package from headers.
    fn inspect(
        &self,
        target: &Directory,
        projector: Option<&Directory>,
        identity: PackageIdentity,
    ) -> Result<ModelDefinition, FamilyError>;

    /// The adapter that turns tokens and prepared media into the closed
    /// numerical input contract, configured with the package's markers.
    fn input_adapter(
        &self,
        definition: &ModelDefinition,
        markers: &dyn MarkerTokens,
    ) -> Result<FamilyInputAdapter, FamilyError>;

    /// The text one image renders as in the family's chat template, when the
    /// definition has a vision component.
    fn media_placeholder(&self, definition: &ModelDefinition) -> Option<&'static str>;

    /// The text one audio clip renders as in the family's chat template, when
    /// the definition has an audio component. No registered family declares one
    /// yet; the default keeps text/image-only families unchanged.
    fn audio_placeholder(&self, _definition: &ModelDefinition) -> Option<&'static str> {
        None
    }

    /// The target residual a draft component taps at the artifact's layer
    /// `layer` (a draft names target layers by their GGUF index): the input
    /// of that layer. By default a GGUF layer is one decoder block, and
    /// `layer == blocks` is the final pre-norm residual; a family whose
    /// layers are not blocks overrides this.
    fn layer_entry(
        &self,
        definition: &ModelDefinition,
        layer: u64,
    ) -> Result<TapPoint, FamilyError> {
        let blocks = definition.decoder.blocks.len() as u64;
        match layer.cmp(&blocks) {
            std::cmp::Ordering::Less => Ok(TapPoint::Sublayer(SublayerIndex {
                block: u32::try_from(layer).map_err(|_| {
                    FamilyError::mismatch(format!("target layer {layer} exceeds u32"))
                })?,
                sublayer: 0,
            })),
            std::cmp::Ordering::Equal => Ok(TapPoint::Exit),
            std::cmp::Ordering::Greater => Err(FamilyError::mismatch(format!(
                "target layer {layer} is beyond the target's {blocks} layers"
            ))),
        }
    }
}
