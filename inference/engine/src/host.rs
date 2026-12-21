//! Host-side model artifacts: everything chat semantics need, device-free.
//!
//! One resolution produces them (`EngineConfiguration::resolve`); request
//! preparation, host-only operations (count, template apply, properties) and
//! loads all share that value, a load's bounded to the images its device
//! encodes. They never open a device.

use crate::error::{ArtifactError, RequestError, ResolveError, UnsupportedModel, UnsupportedReason};
use crate::families;
use magnitude_artifacts::{
    ImageProcessor, InputLayout, Package, PackageIdentity, TokenId, TokenizerPayload,
    gguf::{Directory, Value},
};
use magnitude_chat::{
    ByteBpeTokenizer, SpecialTokens, TemplateBundle, TemplateInspection,
    artifacts::{gguf_byte_bpe, gguf_templates},
    request::ImageInput,
};
use magnitude_family_contracts::{
    FamilyError, MarkerTokens, MediaRowAttention, ModelDefinition, ModelFamily, ModelInputAdapter,
    Operator, PreparedModelInput, TokenPlan,
};
use serde::{Deserialize, Serialize};
use std::{fmt, ops::Range, path::{Path, PathBuf}, sync::Arc};

/// Upper bound on merged vision cells per image across any device.
const MAX_IMAGE_CELLS: usize = 4096;

/// How a host package selects a vision projector alongside its target GGUF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProjectorSelection {
    Discover,
    Disabled,
    Explicit(PathBuf),
}

/// Host-side selection of model package files (target shards, projector, draft).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageOptions {
    /// Target GGUF file(s) in shard order: one file for an unsplit GGUF or a
    /// standard-named split's first shard, or every shard explicitly.
    pub target_shards: Vec<PathBuf>,
    pub projector: ProjectorSelection,
    /// A separate draft model (DFlash, DSpark) for the target.
    pub draft: Option<PathBuf>,
}

impl PackageOptions {
    pub fn single(
        target: PathBuf,
        projector: ProjectorSelection,
        draft: Option<PathBuf>,
    ) -> Self {
        Self {
            target_shards: vec![target],
            projector,
            draft,
        }
    }

    pub fn target(&self) -> &Path {
        self.target_shards
            .first()
            .map(PathBuf::as_path)
            .unwrap_or_else(|| Path::new(""))
    }

    pub fn open(&self) -> Result<Package, magnitude_artifacts::Error> {
        let package = match &self.projector {
            ProjectorSelection::Discover => {
                Package::open_target_shards_discovering_projector(&self.target_shards)
            }
            ProjectorSelection::Disabled => {
                Package::open_target_shards(&self.target_shards, None)
            }
            ProjectorSelection::Explicit(projector) => {
                Package::open_target_shards(&self.target_shards, Some(projector))
            }
        }?;
        match &self.draft {
            Some(draft) => package.with_draft(draft),
            None => Ok(package),
        }
    }
}

/// Modalities a resolved model's chat template and definition accept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputModalities {
    /// Images: the definition has a vision component and its family renders
    /// images in the chat template.
    pub image: bool,
}

impl InputModalities {
    pub fn of(family: &dyn ModelFamily, definition: &ModelDefinition) -> Self {
        Self {
            image: definition.vision.is_some() && family.media_placeholder(definition).is_some(),
        }
    }
}

fn host_image_cell_limit(
    definition: &ModelDefinition,
    launch_rows: usize,
    device_cells: usize,
) -> Result<usize, String> {
    let Some(vision) = &definition.vision else {
        return Ok(0);
    };
    let declared = vision.max_cells().map_err(|error| error.to_string())?;
    let declared = usize::try_from(declared).unwrap_or(usize::MAX);
    let bidirectional = definition.decoder.sublayers().any(|(_, sublayer)| {
        matches!(
            &sublayer.op,
            Operator::Attention(attention)
                if attention.media_rows == MediaRowAttention::Bidirectional
        )
    });
    let limit = declared.min(device_cells);
    let limit = if bidirectional {
        limit.min(launch_rows)
    } else {
        limit
    };
    if limit == 0 {
        return Err("the model's images encode no cells".into());
    }
    Ok(limit)
}

/// The package's chat and input semantics: tokenizer, templates, media
/// processor and the recognized family's input adapter. Holds only pure
/// in-memory metadata and never retains an open [`Package`] or OS file
/// descriptor.
#[derive(Clone)]
pub struct HostArtifacts {
    package_identity: PackageIdentity,
    model_path: PathBuf,
    model_size_bytes: u64,
    model_name: Option<String>,
    model_architecture: Option<String>,
    family: &'static dyn ModelFamily,
    /// The definition at the served context bound.
    definition: ModelDefinition,
    #[cfg_attr(not(feature = "executor"), allow(dead_code))]
    draft_unavailable: Option<DraftUnavailable>,
    /// The same definition at the artifact's declared capability, for
    /// host-only sizing (counting).
    declared: ModelDefinition,
    tokenizer: Arc<ByteBpeTokenizer>,
    templates: Arc<TemplateBundle>,
    /// The templates' header-only chat facts, established once.
    inspection: TemplateInspection,
    media: Option<ImageProcessor>,
    input_adapter: Arc<dyn ModelInputAdapter + Send + Sync>,
}

struct TokenizerMarkers<'a>(&'a ByteBpeTokenizer);

impl MarkerTokens for TokenizerMarkers<'_> {
    fn marker(&self, text: &str) -> Result<TokenId, FamilyError> {
        let tokens = self
            .0
            .encode(text, SpecialTokens::Recognize)
            .map_err(FamilyError::invalid)?;
        let [token] = tokens.as_slice() else {
            return Err(FamilyError::invalid(format!("special token {text:?} is not atomic")));
        };
        if self.0.piece(*token, false).map_err(FamilyError::invalid)? != text.as_bytes() {
            return Err(FamilyError::invalid(format!(
                "special token {text:?} has a different vocabulary value"
            )));
        }
        Ok(*token)
    }
}

/// Host admission retains optional-component failures outside the numerical
/// model. A load whose draft does not bind serves the target without it; the
/// same binding makes assessment report that drafter `Rejected`. A drafter
/// assessment rejects for any other reason (its weight encodings, its plan)
/// is one the host leaves out of the load it requests. A projector that does
/// not bind ([`interpret_target`]) leaves the target serving text only, and
/// assessment reports that projector `Rejected`.
pub struct AdmittedDefinition {
    pub definition: ModelDefinition,
    pub draft_unavailable: Option<DraftUnavailable>,
    pub projector_unavailable: Option<UnsupportedModel>,
}

impl AdmittedDefinition {
    fn bound(definition: ModelDefinition) -> Self {
        Self {
            definition,
            draft_unavailable: None,
            projector_unavailable: None,
        }
    }

    fn without(declared: ModelDefinition, reason: DraftUnavailable) -> Self {
        Self {
            definition: declared,
            draft_unavailable: Some(reason),
            projector_unavailable: None,
        }
    }
}

/// A target interpreted with its projector, and why the projector did not
/// bind when it did not.
pub struct InterpretedTarget {
    pub definition: ModelDefinition,
    pub projector_unavailable: Option<UnsupportedModel>,
}

/// Interpret a recognized target with its optional projector. A projector the
/// family cannot bind (a text-only family, an output width that is not the
/// target's embedding width, a malformed projector header) leaves the target
/// interpreted without it, taking text input only, with the projector's
/// refusal kept apart. A target the family refuses on its own is refused
/// whatever its projector, so a projector's refusal never becomes the
/// target's verdict and never hides the target's. A payload-backed load and a
/// header-only assessment interpret the same way.
pub fn interpret_target(
    family: &dyn ModelFamily,
    target: &Directory,
    projector: Option<&Directory>,
    identity: PackageIdentity,
) -> Result<InterpretedTarget, UnsupportedModel> {
    let bound = projector.map(|projector| family.inspect(target, Some(projector), identity));
    let refusal = match bound {
        Some(Ok(definition)) => {
            return Ok(InterpretedTarget {
                definition,
                projector_unavailable: None,
            });
        }
        Some(Err(error)) => Some(UnsupportedModel::new(
            error.reasons,
            format!("projector: {}", error.detail),
        )),
        None => None,
    };
    let definition = family.inspect(target, None, identity)?;
    Ok(InterpretedTarget {
        definition,
        projector_unavailable: refusal,
    })
}

/// Why a package's separate draft is not bound: the drafter family its
/// `general.architecture` names could not interpret it against the target,
/// or it names none. The target serves without it.
#[derive(Clone, Debug, PartialEq)]
pub enum DraftUnavailable {
    /// A DFlash-family block drafter (`dflash`).
    Block(magnitude_family_dflash::Error),
    /// A Gemma 4 assistant (`gemma4-assistant`) that is not a draft head of
    /// this target.
    Assistant(magnitude_family_gemma4::Error),
    PredictionHead(magnitude_family_qwen4exp::Error),
    /// An architecture no drafter family interprets: an unknown one, or a
    /// model architecture whose prediction heads the engine binds only
    /// built into their target, if at all (a separate Nemotron-H MTP file).
    Architecture(Option<String>),
}

impl DraftUnavailable {
    /// The refusal as the engine reports it for a drafter.
    pub fn unsupported(&self) -> UnsupportedModel {
        let reasons = match self {
            Self::Block(error) => error.reasons(),
            Self::Assistant(error) | Self::PredictionHead(error) => error.reasons.clone(),
            Self::Architecture(Some(architecture)) => vec![UnsupportedReason::DraftArchitecture {
                architecture: architecture.clone(),
            }],
            Self::Architecture(None) => vec![UnsupportedReason::Unreadable],
        };
        UnsupportedModel::new(reasons, self.to_string())
    }
}

impl fmt::Display for DraftUnavailable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Block(error) => write!(formatter, "DFlash draft: {error}"),
            Self::Assistant(error) => write!(formatter, "Gemma assistant draft: {error}"),
            Self::PredictionHead(error) => write!(formatter, "prediction head: {error}"),
            Self::Architecture(Some(architecture)) => write!(
                formatter,
                "draft GGUF architecture {architecture:?} names no drafter family"
            ),
            Self::Architecture(None) => formatter.write_str("draft has no GGUF architecture"),
        }
    }
}

/// An opened package's family and declared definition: the recognized
/// target family's definition, with the package's separate draft bound
/// against it (`bind_draft`). Reads no tokenizer or template.
pub fn package_definition(
    package: &Package,
) -> Result<(&'static dyn ModelFamily, AdmittedDefinition), ResolveError> {
    let target = package.target().directory();
    let family = families::recognize(target).map_err(ResolveError::Unsupported)?;
    let interpreted = interpret_target(
        family,
        target,
        package.projector().map(|projector| projector.directory()),
        package.identity(),
    )
    .map_err(ResolveError::Unsupported)?;
    let admitted = bind_draft(
        family,
        interpreted.definition,
        package.draft().map(|draft| draft.directory()),
    );
    Ok((
        family,
        AdmittedDefinition {
            projector_unavailable: interpreted.projector_unavailable,
            ..admitted
        },
    ))
}

/// Bind an optional draft after target interpretation has succeeded. A draft
/// failure cannot hide a target failure or change target numerical semantics.
/// The draft's own `general.architecture` names the family that interprets
/// it: a block drafter's tapped layers the target family maps onto its
/// sublayers; a Gemma assistant is a draft head reading its target's history.
/// A payload-backed load and a header-only assessment bind the same draft.
pub fn bind_draft(
    family: &dyn ModelFamily,
    declared: ModelDefinition,
    draft: Option<&Directory>,
) -> AdmittedDefinition {
    let Some(draft) = draft else {
        return AdmittedDefinition::bound(declared);
    };
    match draft.value("general.architecture").and_then(Value::string) {
        Some(magnitude_family_qwen4exp::FAMILY_ID) => {
            match magnitude_family_qwen4exp::inspect_head(draft, &declared) {
                Ok(head) => AdmittedDefinition::bound(ModelDefinition { head: Some(head), ..declared }),
                Err(error) => AdmittedDefinition::without(declared, DraftUnavailable::PredictionHead(error)),
            }
        }
        Some(arch) if magnitude_family_nemochonk::ARCHITECTURES.contains(&arch) => {
            match magnitude_family_nemochonk::inspect_head(draft, &declared) {
                Ok(head) => AdmittedDefinition::bound(ModelDefinition { head: Some(head), ..declared }),
                Err(error) => AdmittedDefinition::without(declared, DraftUnavailable::PredictionHead(error)),
            }
        }
        Some(magnitude_family_dflash::ARCHITECTURE) => {
            match magnitude_family_dflash::inspect(draft, &declared, &|layer| {
                family.layer_entry(&declared, layer)
            }) {
                Ok(draft) => AdmittedDefinition::bound(ModelDefinition {
                    draft: Some(draft),
                    ..declared
                }),
                Err(error) => AdmittedDefinition::without(declared, DraftUnavailable::Block(error)),
            }
        }
        Some(magnitude_family_gemma4::ASSISTANT_ARCHITECTURE) => {
            match magnitude_family_gemma4::inspect_assistant(draft, &declared) {
                Ok(head) => AdmittedDefinition::bound(ModelDefinition {
                    head: Some(head),
                    ..declared
                }),
                Err(error) => {
                    AdmittedDefinition::without(declared, DraftUnavailable::Assistant(error))
                }
            }
        }
        architecture => AdmittedDefinition::without(
            declared,
            DraftUnavailable::Architecture(architecture.map(str::to_owned)),
        ),
    }
}

impl HostArtifacts {
    /// Interpret an opened package: family recognition, definition,
    /// tokenizer, templates, media processor and input adapter.
    /// `served_context` bounds the served definition within the declared one;
    /// `launch_rows`, a load's launch row bound, bounds its image resize to the
    /// cells a load on any device encodes ([`Self::within_image_cells`]
    /// bounds it to one device's).
    pub(crate) fn interpret(
        package: Package,
        served_context: Option<usize>,
        launch_rows: Option<usize>,
    ) -> Result<Self, ResolveError> {
        let (family, admitted) = package_definition(&package)?;
        let AdmittedDefinition {
            definition: declared,
            draft_unavailable,
            projector_unavailable,
        } = admitted;
        if let Some(reason) = &draft_unavailable {
            tracing::warn!("separate drafter disabled: {reason}");
        }
        if let Some(reason) = &projector_unavailable {
            tracing::warn!("image input disabled: {}", reason.detail);
        }
        let mut definition = declared.clone();
        definition.decoder.context_limit =
            resolve_served_context(served_context, declared.decoder.context_limit)?;
        let unsupported =
            |detail: String| ResolveError::Unsupported(UnsupportedModel::unreadable(detail));
        if let Some(launch_rows) = launch_rows {
            let cells = host_image_cell_limit(&definition, launch_rows, MAX_IMAGE_CELLS)
                .map_err(unsupported)?;
            bound_images(&mut definition, cells).map_err(unsupported)?;
        }
        let tokenizer = Arc::new(
            gguf_byte_bpe(
                package.tokenizer(),
                definition.artifact_identity.target.to_string(),
            )
            .and_then(ByteBpeTokenizer::new)
            .map_err(|error| ResolveError::Unsupported(error.into()))?,
        );
        if u64::try_from(tokenizer.vocabulary()).ok() != Some(definition.decoder.active_vocabulary())
        {
            return Err(ResolveError::Unsupported(vocabulary_mismatch(
                package.tokenizer(),
            )));
        }
        let templates = gguf_templates(package.templates(), package.tokenizer())
            .map_err(|detail| ResolveError::Unsupported(UnsupportedModel::chat_template(detail)))?;
        let inspection = templates
            .inspect_cached()
            .map_err(|detail| ResolveError::Unsupported(UnsupportedModel::chat_template(detail)))?;
        let media = media_processor(&definition).map_err(unsupported)?;
        let input_adapter = family
            .input_adapter(&definition, &TokenizerMarkers(&tokenizer))
            .map_err(|error| ResolveError::Unsupported(error.into()))?
            .into();
        let package_identity = package.identity();
        let target = package.target();
        let directory = target.directory();
        let text = |key: &str| {
            directory
                .value(key)
                .and_then(Value::string)
                .map(str::to_owned)
        };
        let model_path = target
            .sources()
            .next()
            .expect("a GGUF artifact has at least one shard")
            .path()
            .to_owned();
        let model_size_bytes = target.sources().map(|source| source.size()).sum();
        let model_name = text("general.name");
        let model_architecture = text("general.architecture");
        drop(package);
        Ok(Self {
            package_identity,
            model_path,
            model_size_bytes,
            model_name,
            model_architecture,
            family,
            definition,
            draft_unavailable,
            declared,
            tokenizer,
            templates: Arc::new(templates),
            inspection,
            media,
            input_adapter,
        })
    }

    /// These artifacts for a load whose device encodes at most `cells` cells
    /// per image: the served image resize and its media processor bounded to
    /// them, so a larger image is resized down rather than refused. Shared
    /// unchanged when the served resize admits no more.
    #[cfg(feature = "executor")]
    pub(crate) fn within_image_cells(self: Arc<Self>, cells: usize) -> Result<Arc<Self>, String> {
        let Some(vision) = &self.definition.vision else {
            return Ok(self);
        };
        let served = vision.max_cells().map_err(|error| error.to_string())?;
        if served <= cells as u64 {
            return Ok(self);
        }
        let mut bounded = (*self).clone();
        bound_images(&mut bounded.definition, cells)?;
        bounded.media = media_processor(&bounded.definition)?;
        Ok(Arc::new(bounded))
    }

    /// Open and interpret a package at its declared context.
    pub fn open(package: &PackageOptions) -> Result<Self, ResolveError> {
        let opened = package.open().map_err(|error| {
            ResolveError::Artifact(ArtifactError::from_artifacts(error, package.target()))
        })?;
        Self::interpret(opened, None, None)
    }

    pub fn package_identity(&self) -> PackageIdentity {
        self.package_identity
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn model_size_bytes(&self) -> u64 {
        self.model_size_bytes
    }

    pub fn model_name(&self) -> Option<&str> {
        self.model_name.as_deref()
    }

    pub fn model_architecture(&self) -> Option<&str> {
        self.model_architecture.as_deref()
    }

    pub fn family(&self) -> &'static dyn ModelFamily {
        self.family
    }

    /// The definition at the served context bound.
    pub fn definition(&self) -> &ModelDefinition {
        &self.definition
    }

    #[cfg(feature = "executor")]
    pub(crate) fn draft_unavailable(&self) -> Option<&DraftUnavailable> {
        self.draft_unavailable.as_ref()
    }

    /// The artifact's declared context capability.
    pub fn declared_context_limit(&self) -> u64 {
        self.declared.decoder.context_limit
    }

    pub fn tokenizer(&self) -> &ByteBpeTokenizer {
        self.tokenizer.as_ref()
    }

    pub fn shared_tokenizer(&self) -> Arc<ByteBpeTokenizer> {
        self.tokenizer.clone()
    }

    pub fn templates(&self) -> &TemplateBundle {
        &self.templates
    }

    /// The templates' chat facts, including their fingerprint.
    pub fn template_inspection(&self) -> &TemplateInspection {
        &self.inspection
    }

    /// The text one image renders as in the chat template, when the model
    /// accepts images.
    pub fn media_placeholder(&self) -> Option<&'static str> {
        self.media
            .as_ref()
            .and_then(|_| self.family.media_placeholder(&self.definition))
    }

    /// The inputs the model accepts besides text.
    pub fn modalities(&self) -> InputModalities {
        InputModalities::of(self.family, &self.definition)
    }

    /// Run the processor bound into the package identity over the request's
    /// images and let the family adapter install the resulting spans and
    /// coordinates. Bounded by the served context.
    pub fn prepare_input(
        &self,
        tokens: Vec<TokenId>,
        media_slots: Vec<Range<usize>>,
        images: &[ImageInput],
    ) -> Result<PreparedModelInput, RequestError> {
        self.prepare_with(&self.definition, tokens, media_slots, images)
    }

    /// The same preparation bounded by the artifact's declared capability,
    /// for host-only sizing; it never enlarges the served bound.
    pub fn prepare_count_input(
        &self,
        tokens: Vec<TokenId>,
        media_slots: Vec<Range<usize>>,
        images: &[ImageInput],
    ) -> Result<PreparedModelInput, RequestError> {
        self.prepare_with(&self.declared, tokens, media_slots, images)
    }

    fn prepare_with(
        &self,
        definition: &ModelDefinition,
        tokens: Vec<TokenId>,
        media_slots: Vec<Range<usize>>,
        images: &[ImageInput],
    ) -> Result<PreparedModelInput, RequestError> {
        let invalid = |reason: String| RequestError::InvalidRequest { reason };
        let layout = InputLayout::new(tokens.len(), Vec::new()).map_err(invalid)?;
        let token_plan = TokenPlan::with_media_slots(tokens, layout, media_slots)
            .map_err(|error| invalid(error.to_string()))?;
        let media = if images.is_empty() {
            Vec::new()
        } else {
            let processor = self
                .media
                .as_ref()
                .ok_or_else(|| invalid("the loaded model has no image processor".into()))?;
            let encoded = images
                .iter()
                .map(|image| image.bytes.to_vec())
                .collect::<Vec<_>>();
            vec![processor.prepare(&encoded).map_err(invalid)?]
        };
        self.input_adapter
            .prepare(definition, token_plan, &media)
            .map_err(|error| invalid(error.to_string()))
    }
}

/// Bound `definition`'s image resize to at most `cells` cells per image.
fn bound_images(definition: &mut ModelDefinition, cells: usize) -> Result<(), String> {
    match definition.vision.as_deref_mut() {
        Some(vision) => vision
            .bound_cells(cells as u64)
            .map_err(|error| error.to_string()),
        None => Ok(()),
    }
}

/// The media processor of `definition`'s image resize, when it reads images.
fn media_processor(definition: &ModelDefinition) -> Result<Option<ImageProcessor>, String> {
    definition
        .vision
        .as_ref()
        .map(|vision| {
            let config = vision
                .image_processor_config()
                .map_err(|error| error.to_string())?;
            ImageProcessor::new(config)
        })
        .transpose()
}

/// A tokenizer whose vocabulary is not the model's: the package's tokenizer
/// scheme is one this model cannot use.
pub(crate) fn vocabulary_mismatch(payload: &TokenizerPayload) -> UnsupportedModel {
    tokenizer_refusal(payload, "tokenizer vocabulary differs from model vocabulary")
}

/// The package's tokenizer scheme, refused for `detail`.
pub(crate) fn tokenizer_refusal(
    payload: &TokenizerPayload,
    detail: impl Into<String>,
) -> UnsupportedModel {
    let text = |key: &str| payload.value(key).and_then(Value::string).map(str::to_owned);
    UnsupportedModel::reason(
        UnsupportedReason::Tokenizer {
            model: text("tokenizer.ggml.model").unwrap_or_default(),
            pre: text("tokenizer.ggml.pre"),
        },
        detail,
    )
}

pub(crate) fn resolve_served_context(
    requested: Option<usize>,
    artifact_limit: u64,
) -> Result<u64, ResolveError> {
    let Some(requested) = requested else {
        return Ok(artifact_limit);
    };
    let invalid = || ResolveError::InvalidConfiguration {
        reason: format!(
            "serving context {requested} is outside the artifact limit {artifact_limit}"
        ),
    };
    let requested = u64::try_from(requested).map_err(|_| invalid())?;
    if requested == 0 || requested > artifact_limit {
        return Err(invalid());
    }
    Ok(requested)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_admission_retains_target_and_distinguishes_missing_from_invalid() {
        use magnitude_artifacts::{
            ArtifactIdentity, PackageIdentity,
            gguf::{Metadata, Scalar, Value},
        };
        use magnitude_family_common::headers;
        let family = magnitude_family_qwen35::Qwen35Family;
        let target = family
            .inspect(
                &headers::target("qwen3.6-35b-a3b:gguf:q4"),
                None,
                PackageIdentity {
                    target: ArtifactIdentity([7; 32]),
                    projector: None,
                },
            )
            .unwrap();
        let mut directory = headers::draft("qwen3.6-35b-a3b:gguf:q4");
        directory
            .metadata
            .retain(|entry| entry.name != "dflash.attention.causal");
        let missing = bind_draft(&family, target.clone(), Some(&directory));
        assert_eq!(missing.definition, target);
        assert_eq!(
            missing.draft_unavailable,
            Some(DraftUnavailable::Block(
                magnitude_family_dflash::Error::MissingCausality
            ))
        );
        directory.metadata.push(Metadata {
            name: "dflash.attention.causal".into(),
            value: Value::Scalar(Scalar::Unsigned(1)),
        });
        let invalid = bind_draft(&family, target.clone(), Some(&directory));
        assert_eq!(invalid.definition, target);
        assert!(matches!(
            invalid.draft_unavailable,
            Some(DraftUnavailable::Block(
                magnitude_family_dflash::Error::Metadata { .. }
            ))
        ));
        directory.metadata.last_mut().unwrap().value =
            Value::Array(vec![true, true, true, true, true, false].into());
        let admitted = bind_draft(&family, target.clone(), Some(&directory));
        assert!(admitted.draft_unavailable.is_none());
        assert!(admitted.definition.draft.is_some());
        assert_eq!(admitted.definition.decoder, target.decoder);
    }

    #[test]
    fn a_draft_is_interpreted_by_the_family_its_architecture_names() {
        use magnitude_artifacts::{
            ArtifactIdentity, PackageIdentity,
            gguf::{Scalar, Value},
        };
        use magnitude_family_common::headers;
        let identity = PackageIdentity {
            target: ArtifactIdentity([7; 32]),
            projector: None,
        };
        let qwen = magnitude_family_qwen35::Qwen35Family;
        let target = qwen
            .inspect(
                &headers::target("qwen3.6-35b-a3b:gguf:q4"),
                None,
                identity,
            )
            .unwrap();
        // A Gemma assistant reaches the assistant family, which names why it
        // is not a draft of this target; the target is kept whole.
        let mut assistant = headers::draft("qwen3.6-35b-a3b:gguf:q4");
        headers::set(
            &mut assistant,
            "general.architecture",
            Value::Scalar(Scalar::String(
                magnitude_family_gemma4::ASSISTANT_ARCHITECTURE.into(),
            )),
        );
        let admitted = bind_draft(&qwen, target.clone(), Some(&assistant));
        assert_eq!(admitted.definition, target);
        let Some(DraftUnavailable::Assistant(error)) = &admitted.draft_unavailable else {
            panic!(
                "an assistant is interpreted as one: {:?}",
                admitted.draft_unavailable
            );
        };
        assert!(error.to_string().contains("drafts for a Gemma 4 target"));
        // A Gemma target's assistant failure is the assistant's, not DFlash's.
        let gemma = magnitude_family_gemma4::Gemma4Family;
        let gemma_target = gemma
            .inspect(
                &headers::target("gemma-4-12b-it-qat:gguf:q4"),
                None,
                identity,
            )
            .unwrap();
        let admitted = bind_draft(&gemma, gemma_target.clone(), Some(&assistant));
        assert_eq!(admitted.definition, gemma_target);
        assert!(matches!(
            admitted.draft_unavailable,
            Some(DraftUnavailable::Assistant(_))
        ));
        let mut unknown = assistant;
        headers::set(
            &mut unknown,
            "general.architecture",
            Value::Scalar(Scalar::String("eagle3".into())),
        );
        assert_eq!(
            bind_draft(&gemma, gemma_target, Some(&unknown)).draft_unavailable,
            Some(DraftUnavailable::Architecture(Some("eagle3".into())))
        );
    }

    #[test]
    fn draft_refusals_name_their_reasons() {
        use magnitude_family_dflash::Error;
        let reasons = |unavailable: DraftUnavailable| unavailable.unsupported().reasons;
        assert_eq!(
            reasons(DraftUnavailable::Architecture(Some("eagle3".into()))),
            [UnsupportedReason::DraftArchitecture {
                architecture: "eagle3".into()
            }]
        );
        assert_eq!(
            reasons(DraftUnavailable::Block(Error::Unadmitted {
                metadata: vec!["dflash.rope.dimension_count".into()],
                tensors: vec!["d2t".into()],
            })),
            [
                UnsupportedReason::UnrecognizedMetadata {
                    key: "dflash.rope.dimension_count".into()
                },
                UnsupportedReason::UnrecognizedTensor { name: "d2t".into() },
            ]
        );
        for error in [
            Error::Target("draft width 1024 differs from the target's 2048".into()),
            Error::Geometry("draft taps no target layer".into()),
        ] {
            let expected = error.to_string();
            let reasons = reasons(DraftUnavailable::Block(error));
            assert!(
                matches!(
                    reasons.as_slice(),
                    [UnsupportedReason::TargetMismatch { detail }] if detail.contains(&expected)
                ),
                "{reasons:?}"
            );
        }
        assert_eq!(
            reasons(DraftUnavailable::Block(Error::MissingCausality)),
            [UnsupportedReason::MissingMetadata {
                key: "dflash.attention.causal".into()
            }]
        );
        assert_eq!(
            reasons(DraftUnavailable::Block(Error::MissingWeight("fc.weight".into()))),
            [UnsupportedReason::Unreadable]
        );
        assert_eq!(
            reasons(DraftUnavailable::PredictionHead(FamilyError::mismatch(
                "not a head of this target"
            ))),
            [UnsupportedReason::TargetMismatch {
                detail: "not a head of this target".into()
            }]
        );
    }

    /// QA (pq-deb13, 4 vCPU): a 2560×1600 image was one 4000-cell encode
    /// that held the CPU engine for ~57 minutes after its client left. A
    /// load's host resizes images to the cells its device encodes: on the
    /// CPU a large image is resized down to them rather than refused, and on
    /// a GPU it encodes as the resolved host resizes it.
    #[test]
    #[cfg(feature = "executor")]
    fn a_large_image_is_resized_to_the_cells_its_device_encodes() {
        use magnitude_artifacts::{ArtifactIdentity, PackageIdentity};
        use magnitude_executor::{image_cell_limit, max_image_cells, CPU_IMAGE_CELLS};
        use magnitude_family_common::headers;
        use seismic::BackendName;
        let mut resolved = magnitude_family_qwen35::Qwen35Family
            .inspect(
                &headers::target("qwen3.5-4b:gguf:q4"),
                Some(&headers::projector("qwen3.5-4b:gguf:q4")),
                PackageIdentity {
                    target: ArtifactIdentity([7; 32]),
                    projector: Some(ArtifactIdentity([8; 32])),
                },
            )
            .unwrap();
        let any_device = image_cell_limit(&resolved, 512, MAX_IMAGE_CELLS).unwrap();
        bound_images(&mut resolved, any_device).unwrap();
        let cell = {
            let p = &resolved.vision.as_deref().unwrap().preprocessing;
            (p.patch * p.merge) as usize
        };
        let encoded = |definition: &ModelDefinition, height, width| {
            let (height, width) = media_processor(definition)
                .unwrap()
                .unwrap()
                .resized_size(height, width)
                .unwrap();
            height * width / (cell * cell)
        };
        assert_eq!(encoded(&resolved, 1600, 2560), 4000);
        for (backend, large, small) in [
            (BackendName::Cpu, CPU_IMAGE_CELLS, 64),
            (BackendName::Metal, 4000, 64),
            (BackendName::Cuda, 4000, 64),
            (BackendName::Vulkan, 4000, 64),
        ] {
            let cells = image_cell_limit(&resolved, 512, max_image_cells(backend)).unwrap();
            let mut load = resolved.clone();
            bound_images(&mut load, cells).unwrap();
            let resized = encoded(&load, 1600, 2560);
            assert!(resized <= cells, "{backend:?}: {resized} cells over {cells}");
            assert!(resized * 4 >= large * 3, "{backend:?}: {resized} cells, not ~{large}");
            assert_eq!(encoded(&load, 256, 256), small, "{backend:?}");
        }
    }

    #[test]
    fn served_context_is_an_explicit_bound_within_artifact_capability() {
        assert_eq!(resolve_served_context(None, 262_144).unwrap(), 262_144);
        assert_eq!(
            resolve_served_context(Some(16_384), 262_144).unwrap(),
            16_384
        );
        assert!(resolve_served_context(Some(0), 262_144).is_err());
        assert!(resolve_served_context(Some(262_145), 262_144).is_err());
    }
}
