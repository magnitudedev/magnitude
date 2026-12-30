//! Local models: every model on this computer (added via Magnitude or found in an external
//! location), with a canonical `hf:` or `local:` identity, an origin that decides who owns its
//! files, and a serving configuration that includes its attached drafter.
//!
//! A copy's identity is `hf:<owner>/<repository>/<first shard>` when its location records its
//! Hub origin, else `local:<label>:<hash>` (see `copy_model_id`). Copies with the same identity
//! and bytes are one model, represented by the managed store, then the Hugging Face cache, LM
//! Studio, llama.cpp, Ollama and folders, in that order.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use magnitude_service_contracts::models::{
    AddedModel, AttachedDrafter, AttachedDrafterState, ContextChoice, DrafterCandidate,
    DrafterChoice, DrafterPruning, DrafterReference, DrafterVerdict, DrafterWithheldReason,
    EffectiveModel, FoundSource,
    HuggingFaceArtifactSelector, HuggingFaceRepositoryId, InstalledModelPackage,
    KnownUnsupportedReason, LoadedPackages, LocalModel, LocalModelFile, LocalModelOrigin,
    LocalModelRemoval, LocalModelState, LocalModels, LocalModelsConfiguration, LocalModelsResponse,
    ModelAssessmentSubject, ModelDomainInvalidation, ModelFailure, ModelFileRole, ModelId,
    ModelInstallationOwnership, ModelPackage, ModelPackageId, ModelPackageInstallationOrigin,
    ModelServingConfiguration, PackageRemover, PackageValidation, ResolvedModelInstallation,
    ServableModelBundle, ServingProfile, SpeculativeDraftSource, SpeculativeMethod,
    UnsupportedLocalModel, UnsupportedReason, VisionChoice,
};
use magnitude_service_contracts::{
    ExternalOrigin, HubFile, InventoryError, ModelLocation, ModelSource,
};

use crate::ManagedModelDownloads;
use crate::candidate_files::RecognizedArchitectures;
use crate::catalog::{RecommendableModelCatalog, explore_model_id, legacy_catalog_id_str};
use crate::developers::DeveloperEvidence;
use crate::gguf::{GgufBaseModel, GgufRole};
use crate::inventory::{
    InstalledPackageRecord, InstalledPackageSnapshot, InstalledPackagesObserver, ManagedModelStore,
    UNSUPPORTED_FORMAT_CODE, UnreadableDirectory, catalog_target, origin_precedence,
};
use crate::local_watch::{RootWatcher, watch_targets};
use crate::model_domains::{ModelDomainResolver, domain_changes};
use crate::model_projection::{effective_configuration_model, resolved_installation};
use crate::package_service::PrimaryEvidence;

const DEFAULT_EXTERNAL_CONTEXT: u32 = 100_000;

/// What the projection knows about one local model, for the enrichment that finds its lineage
/// and the drafter to recommend.
pub struct CustomModelFacts<'a> {
    pub model_id: &'a ModelId,
    pub origin: &'a LocalModelOrigin,
    pub display_name: &'a str,
    pub target: &'a ModelPackage,
    pub hub: Option<&'a HubFile>,
    pub ollama_name: Option<&'a str>,
    pub name: Option<&'a str>,
    pub architecture: Option<&'a str>,
    pub base_models: &'a [GgufBaseModel],
    pub context_choice: ContextChoice,
    pub vision_choice: VisionChoice,
}

/// A local model's lineage hint, license, its automatic drafter candidates (every candidate the
/// engine binds and admits, in the order automatic choice takes them, the first being the
/// recommended one), any curated drafters it matches, why its recommended drafter was withheld on
/// this machine (if withheld), and the drafter file its configuration chooses by reference.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomModelEnrichmentResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_of: Option<ModelId>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub drafters: Vec<DrafterCandidate>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curated_drafters: Vec<(DrafterReference, SpeculativeMethod)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chosen: Option<DrafterCandidate>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter_withheld_reason: Option<DrafterWithheldReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
}

impl CustomModelEnrichmentResult {
    #[must_use]
    pub fn drafter_withheld(&self) -> bool {
        self.drafter_withheld_reason.is_some()
    }

    #[must_use]
    pub fn recommended_drafter(&self) -> Option<&DrafterCandidate> {
        self.drafters.first()
    }

    /// The engine's verdict on `reference` for this model, when it is worked out.
    fn verdict(&self, reference: &DrafterReference) -> Option<&DrafterVerdict> {
        self.drafters
            .iter()
            .chain(&self.chosen)
            .find(|candidate| candidate.reference == *reference)
            .map(|candidate| &candidate.verdict)
    }
}

/// The bundle and configured choices projected from the same local-models settings.
pub struct ServingModelSnapshot {
    pub configuration: ModelServingConfiguration,
    pub drafter_choice: DrafterChoice,
    pub context_choice: ContextChoice,
    pub vision_choice: VisionChoice,
    pub hidden: bool,
}

/// Lineage and drafter recommendation for local models. It is called while the local-models
/// list is projected, so it answers from what it already knows and does no I/O; when its
/// knowledge changes it calls [`ModelDomainResolver::custom_model_enrichment_changed`]. A model
/// whose drafter choice is `Auto` uses the first of its automatic drafters that is on this
/// computer, checked against the files present at each projection.
pub trait CustomModelEnrichment: Send + Sync + 'static {
    fn enrich(&self, model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult;
    /// Whether `enrich` answers from knowledge rather than from not having computed it yet.
    fn knows(&self, _model: &CustomModelFacts<'_>) -> bool {
        true
    }
    /// Whether the local automatic-drafter fit for `(model_id, target_id, context_choice, vision_choice)` has
    /// been evaluated (or failed evaluation) so assessment will not read a stale `Auto` drafter
    /// decision from another context or vision choice.
    fn knows_local_drafter_fit(
        &self,
        _model_id: &ModelId,
        _target_id: &str,
        _context_choice: ContextChoice,
        _vision_choice: VisionChoice,
    ) -> bool {
        true
    }
    /// The bytes a drafter reference names, when known, so a copy of them anywhere on this
    /// computer is used as that drafter.
    fn drafter_content(&self, _reference: &DrafterReference) -> Option<DrafterContent> {
        None
    }
    /// Why a not-yet-installed Explore model's recommended drafter is withheld on this machine at
    /// `(context_choice, vision_choice)`, when withheld.
    fn explore_drafter_withheld_reason(
        &self,
        _model_id: &ModelId,
        _context_choice: ContextChoice,
        _vision_choice: VisionChoice,
    ) -> Option<DrafterWithheldReason> {
        None
    }
    /// Whether a not-yet-installed Explore model's recommended drafter is withheld on this machine at
    /// `(context_choice, vision_choice)`.
    fn explore_drafter_withheld(
        &self,
        model_id: &ModelId,
        context_choice: ContextChoice,
        vision_choice: VisionChoice,
    ) -> bool {
        self.explore_drafter_withheld_reason(model_id, context_choice, vision_choice)
            .is_some()
    }
    /// Whether `explore_drafter_withheld` answers from knowledge at `(context_choice, vision_choice)`
    /// rather than before fit completed.
    fn knows_explore_drafter_fit(
        &self,
        _model_id: &ModelId,
        _context_choice: ContextChoice,
        _vision_choice: VisionChoice,
    ) -> bool {
        true
    }
}

/// The bytes of a drafter's GGUF: the digest of its header and its size, and its Hub SHA-256 when
/// known. A file with these bytes in any location, another app's included, is that drafter, used
/// where it is.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrafterContent {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub header_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub size_bytes: u64,
}

impl DrafterContent {
    /// The content of a package's single weights file, by the digest its file identity records.
    #[must_use]
    pub fn of_package(package: &ModelPackage) -> Option<Self> {
        let mut weights = package
            .files
            .iter()
            .filter(|file| matches!(file.role, ModelFileRole::Weights | ModelFileRole::Draft));
        let file = weights.next()?;
        if weights.next().is_some() {
            return None;
        }
        Some(Self {
            header_digest: None,
            sha256: Some(file.sha256.clone()),
            size_bytes: file.size_bytes,
        })
    }

    /// These bytes with whatever `other`, describing the same file, knows besides.
    #[must_use]
    pub fn merge(self, other: Option<Self>) -> Self {
        match other {
            Some(other) if other.size_bytes == self.size_bytes => Self {
                header_digest: self.header_digest.or(other.header_digest),
                sha256: self.sha256.or(other.sha256),
                size_bytes: self.size_bytes,
            },
            _ => self,
        }
    }

    /// Whether an installed package's single weights file holds these bytes.
    pub(crate) fn held_by(&self, record: &InstalledPackageRecord) -> bool {
        let Some(file) = Self::of_package(&record.installed.package) else {
            return false;
        };
        file.size_bytes == self.size_bytes
            && (self.header_digest.as_deref().is_some_and(|digest| {
                record
                    .primary
                    .as_ref()
                    .is_some_and(|evidence| evidence.header_digest == digest)
            }) || self.sha256.is_some() && self.sha256 == file.sha256)
    }
}

impl ManagedModelStore {
    /// The file on this computer, in any location, holding these drafter bytes, from the copy
    /// that takes precedence; only a copy whose inspection found it valid.
    #[must_use]
    pub fn installed_drafter_path(&self, content: &DrafterContent) -> Option<PathBuf> {
        let snapshot = self.installed_packages.read().ok()?;
        snapshot
            .records
            .values()
            .filter(|record| content.held_by(record))
            .filter(|record| matches!(record.installed.validation, PackageValidation::Valid))
            .filter_map(|record| occurrence(self.config.root.as_path(), record))
            .min_by_key(|occurrence| occurrence.precedence)
            .map(|occurrence| occurrence.primary)
    }
}

struct NoEnrichment;

impl CustomModelEnrichment for NoEnrichment {
    fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
        CustomModelEnrichmentResult::default()
    }
}

/// Local-models state the domain resolver shares with the local-models service: the enrichment
/// hook and a generation that advances whenever the projection changes without the inventory
/// changing (configuration and enrichment).
pub(crate) struct LocalModelsContext {
    enrichment: RwLock<Arc<dyn CustomModelEnrichment>>,
    generation: AtomicU64,
    configuration_generation: AtomicU64,
    changes: tokio::sync::watch::Sender<u64>,
}

impl LocalModelsContext {
    pub(crate) fn with_initial_generation(initial_generation: u64) -> Self {
        let (changes, _) = tokio::sync::watch::channel(initial_generation);
        Self {
            enrichment: RwLock::new(Arc::new(NoEnrichment)),
            generation: AtomicU64::new(initial_generation),
            configuration_generation: AtomicU64::new(0),
            changes,
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
}

impl ModelDomainResolver {
    /// Installs the custom-model enrichment and republishes the local-models list.
    pub fn set_custom_model_enrichment(&self, enrichment: Arc<dyn CustomModelEnrichment>) {
        if let Ok(mut current) = self.local.enrichment.write() {
            *current = enrichment;
        }
        self.custom_model_enrichment_changed();
    }

    /// Why a not-yet-installed Explore model's recommended drafter is withheld on this machine,
    /// when withheld.
    pub fn explore_drafter_withheld_reason(
        &self,
        model_id: &ModelId,
    ) -> Option<DrafterWithheldReason> {
        let context_choice = self.model_context_choice(model_id);
        let vision_choice = self.model_vision_choice(model_id);
        self.local
            .enrichment
            .read()
            .ok()
            .and_then(|enrichment| {
                enrichment.explore_drafter_withheld_reason(model_id, context_choice, vision_choice)
            })
    }

    /// Whether a not-yet-installed Explore model's recommended drafter is withheld on this machine.
    pub fn explore_drafter_withheld(&self, model_id: &ModelId) -> bool {
        self.explore_drafter_withheld_reason(model_id).is_some()
    }

    /// Whether a not-yet-installed Explore model's drafter fit is known yet for its current
    /// configured context and vision choices.
    pub fn knows_explore_drafter_fit(&self, model_id: &ModelId) -> bool {
        let context_choice = self.model_context_choice(model_id);
        let vision_choice = self.model_vision_choice(model_id);
        self.local
            .enrichment
            .read()
            .map(|enrichment| {
                enrichment.knows_explore_drafter_fit(model_id, context_choice, vision_choice)
            })
            .unwrap_or(true)
    }

    /// Whether an installed model's local automatic-drafter fit is known for
    /// `(target_id, context_choice, vision_choice)`.
    pub fn knows_local_drafter_fit(
        &self,
        model_id: &ModelId,
        target_id: &str,
        context_choice: ContextChoice,
        vision_choice: VisionChoice,
    ) -> bool {
        self.local
            .enrichment
            .read()
            .map(|enrichment| {
                enrichment.knows_local_drafter_fit(
                    model_id,
                    target_id,
                    context_choice,
                    vision_choice,
                )
            })
            .unwrap_or(true)
    }

    /// Republishes the local-models list after the enrichment's knowledge changed.
    pub fn custom_model_enrichment_changed(&self) {
        self.local_models_changed();
    }

    /// Resolves a raw model identifier (canonical `hf:` / `local:` or legacy `<base>:<variant>`)
    /// to its canonical [`ModelId`].
    pub fn resolve_model_id(&self, raw: &str) -> Result<ModelId, InventoryError> {
        if let Ok(id) = raw.parse::<ModelId>() {
            return Ok(id);
        }
        if let Some(definition) = self
            .catalog
            .models
            .iter()
            .find(|definition| legacy_catalog_id_str(definition) == raw)
        {
            return Ok(explore_model_id(definition));
        }
        let retired = self.retired_legacy_aliases()?;
        if let Some(id) = retired.get(raw) {
            return Ok(id.clone());
        }
        Err(InventoryError::NotFound(raw.to_owned()))
    }

    /// Canonical [`ModelId`] for an existing `ModelId` (identity; retained for clarity).
    pub fn canonical_model_id(&self, model_id: ModelId) -> Result<ModelId, InventoryError> {
        Ok(model_id)
    }

    /// The serving configuration for any installed/local model.
    pub fn serving_configuration(
        &self,
        model_id: &ModelId,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        self.custom_serving_configuration(model_id)
    }

    /// Run a serving selection against one settings revision. If settings change while projecting
    /// the model or selecting its profile, discard the outcome and try again. The callback may
    /// run more than once and must not commit the selection itself.
    pub fn with_current_serving_model<T>(
        &self,
        model_id: &ModelId,
        mut select: impl FnMut(ServingModelSnapshot) -> T,
    ) -> Result<T, InventoryError> {
        loop {
            let revision = self.inventory.local_models_configuration_snapshot()?;
            let selected = self.serving_model_in(model_id, &revision).map(&mut select);
            let current = self.inventory.local_models_configuration_snapshot()?;
            if Arc::ptr_eq(&revision, &current) {
                return selected;
            }
        }
    }

    /// The configured drafter choice for `model_id` (`DrafterChoice::Auto` when unconfigured).
    pub fn drafter_choice(&self, model_id: &ModelId) -> Result<DrafterChoice, InventoryError> {
        let configuration = self.inventory.local_models_configuration_snapshot()?;
        Ok(configured_drafter_choice(&configuration, model_id))
    }

    /// The configuration to assess for `subject`: the local model's serving configuration if
    /// installed, else the Explore model's desired configuration (with its separate drafter
    /// stripped if withheld).
    pub fn assessment_configuration(
        &self,
        subject: &ModelAssessmentSubject,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        let model_id = subject.model_id();
        if let Ok(configuration) = self.custom_serving_configuration(model_id) {
            return Ok(configuration);
        }
        if let Some(definition) = self
            .catalog
            .models
            .iter()
            .find(|definition| explore_model_id(definition) == *model_id)
        {
            let mut configuration = definition.configuration.clone();
            let vision_choice = self.model_vision_choice(model_id);
            if self.explore_drafter_withheld(model_id) {
                let target = catalog_target(definition).clone();
                configuration.bundle = ServableModelBundle::Standalone {
                    package: target,
                    vision: VisionChoice::Auto,
                };
            }
            configuration.bundle = configuration.bundle.with_vision(vision_choice);
            return Ok(configuration);
        }
        Err(InventoryError::NotFound(model_id.to_string()))
    }

    /// Whether assessing `subject` should wait for Explore drafter fit to finish first.
    pub fn awaits_explore_drafter_fit(&self, subject: &ModelAssessmentSubject) -> bool {
        let model_id = subject.model_id();
        let installed = self.custom_serving_configuration(model_id).is_ok();
        !installed
            && self
                .catalog
                .models
                .iter()
                .any(|definition| {
                    explore_model_id(definition) == *model_id
                        && matches!(
                            definition.configuration.bundle,
                            ServableModelBundle::SpeculativeDecoding { .. }
                        )
                })
            && !self.knows_explore_drafter_fit(model_id)
    }

    /// Whether assessing `subject` should wait for its automatic drafter fit at the current
    /// context choice to finish first (both installed `DrafterChoice::Auto` models and
    /// not-yet-installed Explore models with speculative drafters).
    pub fn awaits_drafter_fit(&self, subject: &ModelAssessmentSubject) -> bool {
        let model_id = subject.model_id();
        if let Ok(configuration) = self.custom_serving_configuration(model_id) {
            if self.drafter_choice(model_id).ok() != Some(DrafterChoice::Auto) {
                return false;
            }
            let target_id = &configuration.bundle.target_package().id.0;
            let context_choice = self.model_context_choice(model_id);
            let vision_choice = self.model_vision_choice(model_id);
            return !self.knows_local_drafter_fit(
                model_id,
                target_id,
                context_choice,
                vision_choice,
            );
        }
        self.awaits_explore_drafter_fit(subject)
    }

    /// Why `model_id` is currently withheld from using its recommended drafter, if withheld.
    pub fn model_drafter_withheld_reason(
        &self,
        model_id: &ModelId,
    ) -> Option<DrafterWithheldReason> {
        if let Ok(projection) = self.local_projection()
            && let Some(projected) = projection
                .models
                .iter()
                .chain(&projection.hidden)
                .find(|projected| {
                    projected.model.model_id == *model_id
                        && !matches!(projected.model.state, LocalModelState::NotInstalled)
                })
        {
            return projected.model.drafter_withheld_reason.or_else(|| {
                projected
                    .model
                    .drafter_withheld
                    .then_some(DrafterWithheldReason::DoesNotFit)
            });
        }
        self.explore_drafter_withheld_reason(model_id)
    }

    /// Whether `model_id` is currently withheld from using its recommended drafter.
    pub fn model_drafter_withheld(&self, model_id: &ModelId) -> bool {
        self.model_drafter_withheld_reason(model_id).is_some()
    }

    /// The serving context choice configured for `model_id` (`Auto` when none is configured).
    pub fn model_context_choice(&self, model_id: &ModelId) -> ContextChoice {
        self.inventory
            .local_models_configuration()
            .ok()
            .and_then(|configuration| {
                configuration
                    .contexts
                    .iter()
                    .find(|attachment| attachment.model_id == *model_id)
                    .map(|attachment| attachment.context)
            })
            .unwrap_or(ContextChoice::Auto)
    }

    /// The vision choice configured for `model_id` (`Auto` when none is configured).
    pub fn model_vision_choice(&self, model_id: &ModelId) -> VisionChoice {
        self.inventory
            .local_models_configuration()
            .ok()
            .and_then(|configuration| {
                configuration
                    .vision
                    .iter()
                    .find(|attachment| attachment.model_id == *model_id)
                    .map(|attachment| attachment.vision)
            })
            .unwrap_or(VisionChoice::Auto)
    }

    /// Whether `model_id` is currently hidden from selection (and excluded from background assessments).
    pub fn is_model_hidden(&self, model_id: &ModelId) -> bool {
        self.local_projection()
            .map(|projection| {
                projection
                    .hidden
                    .iter()
                    .any(|projected| projected.model.model_id == *model_id)
            })
            .unwrap_or(false)
    }

    /// Republishes the local-models list after something it shows changed without the inventory.
    pub(crate) fn local_models_changed(&self) {
        self.local.generation.fetch_add(1, Ordering::AcqRel);
        self.publish_local_change();
    }

    fn publish_local_change(&self) {
        if let Ok(revision) = self.local_revision() {
            self.local.changes.send_replace(revision);
        }
    }

    /// What a custom model's enrichment is computed from on this side: the installed packages
    /// (every file in a location or the store, drafters included) and the local-models
    /// configuration. It advances whenever either changes, and never for the enrichment's own
    /// results, so an enrichment recomputed at a newer revision follows every change to them.
    pub fn custom_model_inputs_revision(&self) -> Result<u64, InventoryError> {
        Ok(self.inventory.installed_packages_response()?.revision
            + self.local.configuration_generation.load(Ordering::Acquire))
    }

    /// Monotonic over both the inventory and the local generation.
    pub(crate) fn local_revision(&self) -> Result<u64, InventoryError> {
        Ok(self.inventory.installed_packages_response()?.revision
            + self.local.generation.load(Ordering::Acquire))
    }

    pub(crate) fn local_projection(&self) -> Result<LocalProjection, InventoryError> {
        let configuration = self.inventory.local_models_configuration_snapshot()?;
        self.local_projection_in(&configuration)
    }

    fn local_projection_in(
        &self,
        configuration: &LocalModelsConfiguration,
    ) -> Result<LocalProjection, InventoryError> {
        let installed = self.inventory.installed_packages_response()?;
        let enrichment = self
            .local
            .enrichment
            .read()
            .map_err(|_| InventoryError::Internal("enrichment lock poisoned".to_owned()))?
            .clone();
        let records =
            self.inventory.installed_packages.read().map_err(|_| {
                InventoryError::Internal("installed package lock poisoned".to_owned())
            })?;
        let mut projection = project(
            &records,
            configuration,
            &self.catalog,
            enrichment.as_ref(),
            &self.inventory,
        );
        self.upstream.annotate(
            projection
                .models
                .iter_mut()
                .chain(&mut projection.hidden)
                .map(|projected| &mut projected.model),
            &configuration.added,
        );
        projection.revision = installed.revision + self.local.generation.load(Ordering::Acquire);
        projection.reconciliation_complete = installed.reconciliation_complete;
        Ok(projection)
    }

    /// The separate drafter packages models use (the drafter each serves with, or downloads with
    /// its target), and whether some model's automatic drafter isn't worked out yet.
    pub(crate) fn custom_drafter_use(&self) -> Result<CustomDrafterUse, InventoryError> {
        let projection = self.local_projection()?;
        let projected = || projection.models.iter().chain(&projection.hidden);
        Ok(CustomDrafterUse {
            used: projected()
                .filter_map(|projected| match &projected.configuration {
                    Ok(configuration) => separate_draft(&configuration.bundle),
                    Err(_) => projected.awaited_drafter.clone(),
                })
                .collect(),
            pending: projected().any(|projected| projected.drafter_pending),
        })
    }

    /// The Magnitude-owned drafter packages no model uses.
    fn unused_drafter_packages(&self) -> Result<Vec<ModelPackageId>, InventoryError> {
        let custom = self.custom_drafter_use()?;
        let mut used = custom.used;
        // A drafter stays while any model here would use it: as its recommended drafter, a
        // curated drafter it matches (even with its drafter turned off), or from its own repo.
        let projection = self.local_projection()?;
        let projected = projection.models.iter().chain(&projection.hidden);
        used.extend(
            projected
                .clone()
                .flat_map(|model| model.candidate_drafters.iter().cloned()),
        );
        if custom.pending {
            // While automatic drafter enrichment is pending for any model, preserve curated
            // drafters until enrichment resolves.
            used.extend(
                self.catalog
                    .models
                    .iter()
                    .filter_map(|definition| separate_draft(&definition.configuration.bundle)),
            );
        }
        let repositories = projected
            .filter_map(|model| model.lineage_repository.as_deref())
            .map(str::to_lowercase)
            .collect::<BTreeSet<_>>();
        let records =
            self.inventory.installed_packages.read().map_err(|_| {
                InventoryError::Internal("installed package lock poisoned".to_owned())
            })?;
        let unused = records
            .records
            .values()
            .filter(|record| record.installed.origin == ModelPackageInstallationOrigin::Magnitude)
            .filter(|record| {
                record
                    .primary
                    .as_ref()
                    .is_some_and(|evidence| {
                        evidence.role(&self.inventory.config.architectures) == GgufRole::Drafter
                    })
            })
            .filter(|record| {
                !matches!(
                    &record.installed.package.source,
                    magnitude_service_contracts::models::ModelPackageSource::HuggingFace { repository, .. }
                        if repositories.contains(&repository.to_lowercase())
                )
            })
            .map(|record| record.installed.package.id.clone())
            .filter(|package_id| !used.contains(package_id))
            .collect::<BTreeSet<_>>();
        Ok(unused.into_iter().collect())
    }

    /// Why drafter pruning may not delete `package_id`, checked against the inventory right
    /// before the deletion and whatever the reference accounting decided. Pruning deletes only a
    /// package of Magnitude's that holds drafter files alone (never a target's weights, which a
    /// model with built-in heads also is), that no model uses, and that shares no file with
    /// another package. Whether a resident model has it loaded is the residency's admission, at
    /// the removal itself.
    pub(crate) fn drafter_prune_refusal(
        &self,
        package_id: &ModelPackageId,
    ) -> Result<Option<&'static str>, InventoryError> {
        let projection = self.local_projection()?;
        let records =
            self.inventory.installed_packages.read().map_err(|_| {
                InventoryError::Internal("installed package lock poisoned".to_owned())
            })?;
        let managed = records
            .records
            .values()
            .filter(|record| {
                &record.installed.package.id == package_id
                    && record.installed.origin == ModelPackageInstallationOrigin::Magnitude
            })
            .collect::<Vec<_>>();
        let Some(package) = managed.first().map(|record| &record.installed.package) else {
            return Ok(Some("Magnitude holds no copy of it"));
        };
        let drafter_only = package
            .files
            .iter()
            .all(|file| matches!(file.role, ModelFileRole::Weights | ModelFileRole::Draft))
            && managed.iter().all(|record| {
                record.primary.as_ref().is_some_and(|evidence| {
                    evidence.role(&self.inventory.config.architectures) == GgufRole::Drafter
                })
            });
        if !drafter_only {
            return Ok(Some("it is not a drafter-only package"));
        }
        let files = package
            .files
            .iter()
            .map(|file| &file.id)
            .collect::<BTreeSet<_>>();
        let holds = |other: &ModelPackage| {
            &other.id == package_id || other.files.iter().any(|file| files.contains(&file.id))
        };
        let used_by_model = projection
            .models
            .iter()
            .chain(&projection.hidden)
            .any(|projected| {
                projected.managed_packages.contains(package_id)
                    || projected.awaited_drafter.as_ref() == Some(package_id)
                    || projected.configuration.as_ref().is_ok_and(|configuration| {
                        crate::model_projection::bundle_packages(&configuration.bundle)
                            .any(|package| holds(package))
                    })
            });
        if used_by_model {
            return Ok(Some("a model uses it"));
        }
        if records.shares_managed_files(package_id, &BTreeSet::new()) {
            return Ok(Some("another package is served from its files"));
        }
        Ok(None)
    }

    /// The Hub repository a custom model's lineage and drafters come from, when its files name
    /// one: its Hugging Face identity's, or an Ollama `hf.co` pull's even when no repository file
    /// has its bytes.
    pub fn custom_model_lineage_repository(
        &self,
        model_id: &ModelId,
    ) -> Result<Option<String>, InventoryError> {
        let projection = self.local_projection()?;
        Ok(projection
            .models
            .iter()
            .chain(&projection.hidden)
            .find(|projected| &projected.model.model_id == model_id)
            .and_then(|projected| projected.lineage_repository.clone()))
    }

    /// The primary file of every place a custom model's bytes are found, each with the folder
    /// its "in this folder" drafters come from. Only this model's own files: another model whose
    /// file shares their header is not one of its places.
    pub fn custom_model_locations(
        &self,
        model_id: &ModelId,
    ) -> Result<Vec<PathBuf>, InventoryError> {
        let projection = self.local_projection()?;
        Ok(projection
            .models
            .into_iter()
            .chain(projection.hidden)
            .find(|projected| &projected.model.model_id == model_id)
            .map(|projected| projected.locations)
            .unwrap_or_default())
    }

    /// The drafter a custom model's download of its drafter fetches: the one its choice serves
    /// with (under `Auto`, the recommended one) when it is not on this computer or has an update.
    /// It is what the projection attaches, so a drafter shown missing is always the one fetched.
    pub fn custom_model_fetched_drafter(
        &self,
        model_id: &ModelId,
    ) -> Result<Option<DrafterReference>, InventoryError> {
        let projection = self.local_projection()?;
        Ok(projection
            .models
            .into_iter()
            .chain(projection.hidden)
            .find(|projected| &projected.model.model_id == model_id)
            .ok_or_else(|| InventoryError::NotFound(model_id.to_string()))?
            .fetched_drafter)
    }

    pub(crate) fn custom_serving_configuration(
        &self,
        model_id: &ModelId,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        self.with_current_serving_model(model_id, |model| model.configuration)
    }

    fn serving_model_in(
        &self,
        model_id: &ModelId,
        configuration: &LocalModelsConfiguration,
    ) -> Result<ServingModelSnapshot, InventoryError> {
        let projection = self.local_projection_in(configuration)?;
        let (hidden, projected) = projection
            .models
            .into_iter()
            .map(|model| (false, model))
            .chain(projection.hidden.into_iter().map(|model| (true, model)))
            .find(|(_, projected)| projected.model.model_id == *model_id)
            .ok_or_else(|| InventoryError::NotFound(model_id.to_string()))?;
        if let Some(Withheld { architecture, reason }) = projected.withheld {
            return Err(InventoryError::ModelUnsupported {
                message: reason,
                reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                    architecture,
                })],
            });
        }
        let bundle = projected
            .configuration
            .map_err(|failure| InventoryError::ModelOperation {
                code: failure.code,
                message: failure.message,
                retryable: failure.retryable,
            })?;
        Ok(ServingModelSnapshot {
            configuration: bundle,
            drafter_choice: configured_drafter_choice(configuration, model_id),
            context_choice: projected.model.context_choice,
            vision_choice: projected.model.vision_choice,
            hidden,
        })
    }
}

#[derive(Default)]
pub(crate) struct LocalProjection {
    revision: u64,
    reconciliation_complete: bool,
    models: Vec<ProjectedModel>,
    hidden: Vec<ProjectedModel>,
    unsupported: Vec<UnsupportedLocalModel>,
}

impl LocalProjection {
    pub(crate) fn response(self) -> LocalModelsResponse {
        LocalModelsResponse {
            revision: self.revision,
            reconciliation_complete: self.reconciliation_complete,
            models: self.models.into_iter().map(|model| model.model).collect(),
            hidden: self.hidden.into_iter().map(|model| model.model).collect(),
            unsupported: self.unsupported,
        }
    }
}

pub(crate) struct CustomDrafterUse {
    pub(crate) used: BTreeSet<ModelPackageId>,
    pub(crate) pending: bool,
}

struct ProjectedModel {
    model: LocalModel,
    locations: Vec<PathBuf>,
    lineage_repository: Option<String>,
    candidate_drafters: Vec<ModelPackageId>,
    configuration: Result<ModelServingConfiguration, ModelFailure>,
    withheld: Option<Withheld>,
    managed_packages: Vec<ModelPackageId>,
    drafter_pending: bool,
    awaited_drafter: Option<ModelPackageId>,
    fetched_drafter: Option<DrafterReference>,
}

/// A model whose family is withheld from serving: the architecture its target declares, and the
/// family's reason. It is never served, whatever its configuration.
struct Withheld {
    architecture: String,
    reason: String,
}

/// The Hub file a copy in a location that records its Hub origin (the Hugging Face cache,
/// Magnitude's store) is, at its commit.
#[derive(Clone)]
struct HubIdentity {
    file: HubFile,
    commit: String,
    current: bool,
}

/// One observed occurrence of a package, with what identity needs from it. `id` is the copy's own
/// identity (see `copy_model_id`). `named` is the Hub file the copy is presented as: its Hub
/// identity's, else the one LM Studio's or llama.cpp's layout names, which never identifies it.
/// `lineage_repository` is the Hub repository the copy comes from, for lineage and drafter
/// matching only: its Hub identity's, else one its location names without recording the file's
/// origin (an LM Studio publisher folder, a llama.cpp manifest or file name, an Ollama `hf.co`
/// pull).
struct Occurrence<'a> {
    record: &'a InstalledPackageRecord,
    evidence: Option<&'a PrimaryEvidence>,
    id: Option<ModelId>,
    hub: Option<HubIdentity>,
    named: Option<HubFile>,
    lineage_repository: Option<String>,
    ollama_name: Option<&'a str>,
    base: PathBuf,
    primary: PathBuf,
    primary_size: u64,
    precedence: u8,
}

impl Occurrence<'_> {
    fn origin(&self) -> ModelPackageInstallationOrigin {
        self.record.installed.origin
    }

    /// The same bytes, wherever they are: the model's content digest and its primary file's size.
    fn content_key(&self) -> Option<(String, u64)> {
        self.evidence
            .and_then(|evidence| evidence.local_digest.clone())
            .map(|digest| (digest, self.primary_size))
    }

    fn found_source(&self) -> Option<FoundSource> {
        match self.origin() {
            ModelPackageInstallationOrigin::HuggingFaceCache => Some(FoundSource::HuggingFaceCache),
            ModelPackageInstallationOrigin::LmStudio => Some(FoundSource::LmStudio),
            ModelPackageInstallationOrigin::LlamaCpp => Some(FoundSource::LlamaCpp),
            ModelPackageInstallationOrigin::Ollama => Some(FoundSource::Ollama),
            ModelPackageInstallationOrigin::Folder => Some(FoundSource::Folder {
                path: self.base.clone(),
            }),
            ModelPackageInstallationOrigin::Magnitude => None,
        }
    }

    fn usable(&self) -> Result<(), ModelFailure> {
        match &self.record.installed.validation {
            PackageValidation::Valid => Ok(()),
            PackageValidation::Invalid { failure } | PackageValidation::Unsupported { failure } => {
                Err(failure.clone())
            }
            PackageValidation::Pending => Err(ModelFailure {
                code: "model_inspection_pending".to_owned(),
                message: "the file has not been inspected yet".to_owned(),
                retryable: true,
            }),
        }
    }
}

fn record_base(managed_root: &Path, record: &InstalledPackageRecord) -> Option<PathBuf> {
    crate::service::location_base_path(managed_root, &record.model.location, &record.model.source)
}

fn hub_file(repository: &str, selector: &str) -> Option<HubFile> {
    HuggingFaceRepositoryId::new(repository).ok()?;
    HuggingFaceArtifactSelector::new(selector).ok()?;
    Some(HubFile {
        repository: repository.to_owned(),
        selector: selector.to_owned(),
    })
}

fn occurrence<'a>(
    managed_root: &Path,
    record: &'a InstalledPackageRecord,
) -> Option<Occurrence<'a>> {
    let base = record_base(managed_root, record)?;
    let primary_file = record.installed.package.primary_weights()?;
    let selector = primary_file
        .path
        .components()
        .map(|component| component.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()
        .map(|parts| parts.join("/"));
    let (hub, named, lineage_repository, ollama_name) =
        match (&record.model.location, &record.model.source) {
            (
                ModelLocation::MagnitudeCache { .. } | ModelLocation::HuggingFaceCache { .. },
                ModelSource::HuggingFace {
                    repository,
                    requested_revision,
                    commit,
                    ..
                },
            ) => {
                let hub = selector
                    .as_deref()
                    .and_then(|selector| hub_file(repository, selector))
                    .map(|file| HubIdentity {
                        file,
                        commit: commit.clone(),
                        current: requested_revision == "main",
                    });
                let named = hub.as_ref().map(|hub| hub.file.clone());
                let lineage = named.as_ref().map(|file| file.repository.clone());
                (hub, named, lineage, None)
            }
            // A model in Ollama, LM Studio or llama.cpp outside its hub layout keeps its `local:`
            // identity: a repository its location names (an `hf.co` pull's, a publisher folder's,
            // a manifest's) serves lineage and drafter matching only, and LM Studio's and
            // llama.cpp's Hub file names the model.
            (
                ModelLocation::External {
                    origin: ExternalOrigin::Ollama { name, hub },
                    ..
                },
                _,
            ) => (
                None,
                None,
                hub.as_ref()
                    .map(|file| file.repository.clone())
                    .or_else(|| ollama_hub_repository(name)),
                Some(name.as_str()),
            ),
            (
                ModelLocation::External {
                    origin: ExternalOrigin::LmStudio { hub } | ExternalOrigin::LlamaCpp { hub },
                    ..
                },
                _,
            ) => (
                None,
                hub.clone(),
                hub.as_ref().map(|file| file.repository.clone()),
                None,
            ),
            _ => (None, None, None, None),
        };
    Some(Occurrence {
        record,
        evidence: record.primary.as_ref(),
        id: record.model_id(),
        hub,
        named,
        lineage_repository,
        ollama_name,
        primary: base.join(&primary_file.path),
        primary_size: primary_file.size_bytes,
        base,
        precedence: origin_precedence(record.installed.origin),
    })
}

/// The repository of an Ollama `hf.co/<owner>/<repository>:<tag>` pull, by its name.
fn ollama_hub_repository(name: &str) -> Option<String> {
    let rest = name
        .strip_prefix("hf.co/")
        .or_else(|| name.strip_prefix("huggingface.co/"))?;
    let repository = rest
        .split_once(':')
        .map_or(rest, |(repository, _)| repository);
    HuggingFaceRepositoryId::new(repository).ok()?;
    Some(repository.to_owned())
}

fn same_file(left: &Path, right: &Path) -> bool {
    left == right
        || matches!(
            (left.canonicalize(), right.canonicalize()),
            (Ok(left), Ok(right)) if left == right
        )
}

fn occurrence_rank(occurrence: &Occurrence<'_>) -> (u8, bool, std::cmp::Reverse<u64>) {
    (
        occurrence.precedence,
        !occurrence
            .hub
            .as_ref()
            .is_some_and(|identity| identity.current),
        std::cmp::Reverse(occurrence.record.model.updated_at),
    )
}

/// The copies of one model with the same bytes, best first.
struct CopyGroup<'a> {
    digest: String,
    occurrences: Vec<&'a Occurrence<'a>>,
}

impl<'a> CopyGroup<'a> {
    fn best(&self) -> &'a Occurrence<'a> {
        self.occurrences[0]
    }

    /// The Hub file the model is presented as (see [`Occurrence::named`]).
    fn named(&self) -> Option<&'a HubFile> {
        self.occurrences
            .iter()
            .find_map(|occurrence| occurrence.named.as_ref())
    }

    /// The Hub repository lineage and drafter matching use.
    fn lineage_repository(&self) -> Option<String> {
        self.occurrences
            .iter()
            .find_map(|occurrence| occurrence.lineage_repository.clone())
    }

    /// The added model whose pinned commit these copies are.
    fn added<'d>(&self, added: &'d [AddedModel]) -> Option<&'d AddedModel> {
        added.iter().find(|added| {
            self.occurrences.iter().any(|occurrence| {
                occurrence.hub.as_ref().is_some_and(|identity| {
                    identity.file.repository == added.repository.as_str()
                        && identity.file.selector == added.path.as_str()
                        && identity.commit == added.revision
                })
            })
        })
    }

    /// The Hugging Face repository and commit of any Magnitude-stored copy in `~/.magnitude/models/hub`
    /// (covering both newly added models and v0.3.14 upgrades whose installs predate `config.added`).
    fn managed_hub_target(&self) -> Option<(HuggingFaceRepositoryId, String)> {
        self.occurrences.iter().find_map(|occurrence| {
            if occurrence.origin() != ModelPackageInstallationOrigin::Magnitude {
                return None;
            }
            let hub = occurrence.hub.as_ref()?;
            let repository = HuggingFaceRepositoryId::new(hub.file.repository.clone()).ok()?;
            Some((repository, hub.commit.clone()))
        })
    }
}

fn custom_profile(installed: &InstalledModelPackage) -> ServingProfile {
    ServingProfile {
        context_length: installed
            .package
            .properties
            .maximum_context_length
            .unwrap_or(DEFAULT_EXTERNAL_CONTEXT),
    }
}

fn unreadable_failure(occurrence: &Occurrence<'_>) -> String {
    match &occurrence.record.installed.validation {
        PackageValidation::Invalid { failure } | PackageValidation::Unsupported { failure } => {
            failure.message.clone()
        }
        PackageValidation::Valid | PackageValidation::Pending => {
            "the GGUF header could not be read".to_owned()
        }
    }
}

fn file_stem(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("local model")
        .to_owned()
}

/// Maps each canonical `ModelId` to its legacy `<base>:<variant>` alias strings (from current
/// Explore entries and any one-time startup read of `catalog-affiliations.json`).
fn model_legacy_aliases(
    snapshot: &InstalledPackageSnapshot,
    catalog: &RecommendableModelCatalog,
    legacy_package_aliases: &BTreeMap<ModelPackageId, Vec<String>>,
) -> BTreeMap<ModelId, Vec<String>> {
    let mut by_model = BTreeMap::<ModelId, BTreeSet<String>>::new();
    for definition in &catalog.models {
        by_model
            .entry(explore_model_id(definition))
            .or_default()
            .insert(legacy_catalog_id_str(definition));
    }
    if !legacy_package_aliases.is_empty() {
        let mut by_legacy = BTreeMap::<String, BTreeSet<ModelId>>::new();
        for record in snapshot.records.values() {
            if record.installed.origin != ModelPackageInstallationOrigin::Magnitude {
                continue;
            }
            let Some(aliases) = legacy_package_aliases.get(&record.installed.package.id) else {
                continue;
            };
            let Some(model_id) = record.model_id() else {
                continue;
            };
            for alias in aliases {
                by_legacy
                    .entry(alias.clone())
                    .or_default()
                    .insert(model_id.clone());
            }
        }
        for (alias, ids) in by_legacy {
            let mut iter = ids.into_iter();
            if let (Some(id), None) = (iter.next(), iter.next()) {
                by_model.entry(id).or_default().insert(alias);
            }
        }
    }
    by_model
        .into_iter()
        .map(|(id, aliases)| (id, aliases.into_iter().collect()))
        .collect()
}

fn project(
    snapshot: &InstalledPackageSnapshot,
    configuration: &LocalModelsConfiguration,
    catalog: &RecommendableModelCatalog,
    enrichment: &dyn CustomModelEnrichment,
    inventory: &ManagedModelStore,
) -> LocalProjection {
    let managed_root = inventory.config.root.as_path();
    let architectures = &inventory.config.architectures;
    let occurrences = snapshot
        .records
        .values()
        .filter_map(|record| occurrence(managed_root, record))
        .collect::<Vec<_>>();
    let present = snapshot.records.values().fold(
        BTreeMap::<ModelPackageId, &InstalledModelPackage>::new(),
        |mut present, record| {
            present
                .entry(record.installed.package.id.clone())
                .and_modify(|selected| {
                    if origin_precedence(record.installed.origin)
                        < origin_precedence(selected.origin)
                    {
                        *selected = &record.installed;
                    }
                })
                .or_insert(&record.installed);
            present
        },
    );

    let mut projection = LocalProjection::default();
    let mut unsupported_paths = BTreeSet::new();
    let mut groups = BTreeMap::<(ModelId, String, u64), Vec<&Occurrence<'_>>>::new();
    for occurrence in &occurrences {
        match (occurrence.evidence, &occurrence.id, occurrence.content_key()) {
            (Some(evidence), Some(id), Some((digest, size))) => {
                if matches!(evidence.role(architectures), GgufRole::Model { .. }) {
                    groups
                        .entry((id.clone(), digest, size))
                        .or_default()
                        .push(occurrence);
                }
            }
            _ => {
                if let Some(unsupported) = unsupported_model(occurrence, &mut unsupported_paths) {
                    projection.unsupported.push(unsupported);
                }
            }
        }
    }
    for directory in &snapshot.unreadable_directories {
        if unsupported_paths.insert(directory.path.clone()) {
            projection.unsupported.push(unreadable_directory(directory));
        }
    }

    // One model per identity: the added model's pinned commit, else the best-represented bytes
    // (an `hf:` file at two commits is one model).
    let mut identified = BTreeMap::<ModelId, (Option<&AddedModel>, CopyGroup)>::new();
    for ((id, digest, _), mut members) in groups {
        members.sort_by_key(|occurrence| occurrence_rank(occurrence));
        let group = CopyGroup {
            digest,
            occurrences: members,
        };
        let added = group.added(&configuration.added);
        let rank = |added: bool, group: &CopyGroup| {
            (!added, occurrence_rank(group.best()), group.digest.clone())
        };
        match identified.get(&id) {
            Some((existing_added, existing))
                if rank(existing_added.is_some(), existing) <= rank(added.is_some(), &group) => {}
            _ => {
                identified.insert(id, (added, group));
            }
        }
    }

    let hidden = configuration.hidden.iter().collect::<BTreeSet<_>>();
    let legacy_aliases = model_legacy_aliases(
        snapshot,
        catalog,
        inventory.legacy_package_aliases.as_ref(),
    );
    let context = ModelContext {
        configuration,
        architectures,
        catalog,
        legacy_aliases: &legacy_aliases,
        enrichment,
        cache: inventory.derived_cache(),
        occurrences: &occurrences,
        present: &present,
    };
    for (model_id, (added, group)) in identified {
        let hidden_copy = group
            .occurrences
            .iter()
            .any(|occurrence| inventory.hidden_occurrence_in(occurrence.record, configuration));
        let Some(projected) = context.model(model_id, added, &group) else {
            continue;
        };
        if hidden_copy || hidden.contains(&projected.model.model_id) {
            projection.hidden.push(projected);
        } else {
            projection.models.push(projected);
        }
    }
    let listed = projection
        .models
        .iter()
        .chain(&projection.hidden)
        .map(|projected| projected.model.model_id.clone())
        .collect::<BTreeSet<_>>();
    for added in &configuration.added {
        if listed.contains(&added.model_id()) {
            continue;
        }
        let Some(projected) = context.pending_added(added) else {
            continue;
        };
        if hidden.contains(&projected.model.model_id) {
            projection.hidden.push(projected);
        } else {
            projection.models.push(projected);
        }
    }
    projection
}

fn unsupported_model(
    occurrence: &Occurrence<'_>,
    seen: &mut BTreeSet<PathBuf>,
) -> Option<UnsupportedLocalModel> {
    let origin = LocalModelOrigin::Found {
        source: occurrence.found_source()?,
    };
    if !seen.insert(occurrence.primary.clone()) {
        return None;
    }
    let detail = unreadable_failure(occurrence);
    Some(UnsupportedLocalModel {
        display_name: occurrence
            .ollama_name
            .map(str::to_owned)
            .unwrap_or_else(|| file_stem(&occurrence.primary)),
        origin,
        path: occurrence.primary.clone(),
        reasons: vec![UnsupportedReason::Known(unreadable_reason(occurrence))],
        detail,
    })
}

/// A directory inside a location that Magnitude can't read, listed by its path within the location
/// so the person sees which part of it is missing.
fn unreadable_directory(directory: &UnreadableDirectory) -> UnsupportedLocalModel {
    let within = directory
        .path
        .strip_prefix(&directory.root)
        .ok()
        .filter(|relative| !relative.as_os_str().is_empty())
        .unwrap_or(&directory.path);
    UnsupportedLocalModel {
        display_name: within.display().to_string(),
        origin: LocalModelOrigin::Found {
            source: directory.source.clone(),
        },
        path: directory.path.clone(),
        reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
        detail: directory.detail.clone(),
    }
}

fn unreadable_reason(occurrence: &Occurrence<'_>) -> KnownUnsupportedReason {
    match &occurrence.record.installed.validation {
        PackageValidation::Unsupported { failure } if failure.code == UNSUPPORTED_FORMAT_CODE => {
            KnownUnsupportedReason::UnsupportedFormat
        }
        _ => KnownUnsupportedReason::Unreadable,
    }
}

/// What every model's projection consults: the configuration, curated Explore metadata, enrichment,
/// every occurrence (drafters resolve among them) and the installed packages by identity.
struct ModelContext<'a> {
    configuration: &'a LocalModelsConfiguration,
    architectures: &'a RecognizedArchitectures,
    catalog: &'a RecommendableModelCatalog,
    legacy_aliases: &'a BTreeMap<ModelId, Vec<String>>,
    enrichment: &'a dyn CustomModelEnrichment,
    cache: &'a crate::ModelCache,
    occurrences: &'a [Occurrence<'a>],
    present: &'a BTreeMap<ModelPackageId, &'a InstalledModelPackage>,
}

fn configured_drafter_choice(
    configuration: &LocalModelsConfiguration,
    model_id: &ModelId,
) -> DrafterChoice {
    configuration
        .drafters
        .iter()
        .find(|attachment| attachment.model_id == *model_id)
        .map_or(DrafterChoice::Auto, |attachment| attachment.drafter.clone())
}

impl ModelContext<'_> {
    fn model(
        &self,
        model_id: ModelId,
        added: Option<&AddedModel>,
        group: &CopyGroup<'_>,
    ) -> Option<ProjectedModel> {
        let ModelContext {
            architectures,
            catalog,
            legacy_aliases,
            enrichment,
            cache,
            occurrences,
            present,
            ..
        } = self;
        let representative = group.best();
        let origin = match added {
            Some(added) => LocalModelOrigin::Added {
                repository: added.repository.clone(),
                commit: added.revision.clone(),
            },
            None => match group.managed_hub_target() {
                Some((repository, commit)) => LocalModelOrigin::Added { repository, commit },
                None => LocalModelOrigin::Found {
                    source: group
                        .occurrences
                        .iter()
                        .find_map(|occurrence| occurrence.found_source())?,
                },
            },
        };
        let installed = &representative.record.installed;
        let evidence = representative.evidence?;
        let hub = group.named();
        let explore_match = catalog
            .models
            .iter()
            .find(|definition| explore_model_id(definition) == model_id);
        let (presented_name, variant_label) = crate::candidate_files::model_presentation(
            &hub.map_or_else(
                || representative.primary.clone(),
                |hub| PathBuf::from(&hub.selector),
            ),
            hub.map(|hub| hub.repository.as_str()),
            evidence.name.as_deref(),
            &evidence.base_models,
            evidence.quantization.as_deref(),
        );
        let inspected = added.and_then(|added| cache.read_model_presentation(&model_id, &added.revision));
        let display_name = match (representative.ollama_name, hub) {
            (Some(name), None) => name.to_owned(),
            _ => presented_name,
        };
        let display_name = explore_match
            .map(|definition| definition.display_name.clone())
            .or_else(|| inspected.as_ref().map(|known| known.display_name.clone()))
            .unwrap_or(display_name);
        let variant_label = explore_match
            .map(|definition| Some(definition.variant_label.clone()))
            .or_else(|| inspected.as_ref().map(|known| Some(known.variant_label.clone())))
            .unwrap_or(variant_label);
        let context_choice = self.context_choice(&model_id);
        let vision_choice = self.vision_choice(&model_id);
        let facts = CustomModelFacts {
            model_id: &model_id,
            origin: &origin,
            display_name: &display_name,
            target: &installed.package,
            hub,
            ollama_name: group
                .occurrences
                .iter()
                .find_map(|occurrence| occurrence.ollama_name),
            name: evidence.name.as_deref(),
            architecture: evidence.architecture.as_deref(),
            base_models: &evidence.base_models,
            context_choice,
            vision_choice,
        };
        let enriched = enrichment.enrich(&facts);
        let enrichment_known = enrichment.knows(&facts);
        let withheld = evidence.architecture.as_deref().and_then(|architecture| {
            Some(Withheld {
                architecture: architecture.to_owned(),
                reason: architectures.withheld(architecture)?.to_owned(),
            })
        });

        let explore_drafter = explore_match.and_then(|definition| match &definition.configuration.bundle {
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { draft },
                method,
                ..
            } => crate::catalog::drafter_reference_for_package(draft)
                .map(|reference| (reference, method.clone())),
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Embedded,
                method,
                ..
            } => Some((DrafterReference::Embedded, method.clone())),
            ServableModelBundle::Standalone { .. } => None,
        });
        let choice = self.choice(&model_id);
        let resolve = |reference: DrafterReference, method: SpeculativeMethod| {
            let content = enrichment.drafter_content(&reference);
            locate_drafter(reference, content, occurrences).binding(Ok(method))
        };
        let mut automatic = enriched.drafters.iter().filter_map(|candidate| {
            Some(resolve(
                candidate.reference.clone(),
                candidate.method.clone()?,
            ))
        });
        let separate = |resolved: ResolvedDrafter| match resolved.source? {
            SpeculativeDraftSource::Separate { draft } => Some(draft.id),
            SpeculativeDraftSource::Embedded => None,
        };
        let mut candidate_drafters = enriched
            .recommended_drafter()
            .and_then(|candidate| {
                separate(resolve(candidate.reference.clone(), candidate.method.clone()?))
            })
            .into_iter()
            .collect::<Vec<_>>();
        candidate_drafters.extend(enriched.curated_drafters.iter().filter_map(
            |(reference, method)| separate(resolve(reference.clone(), method.clone())),
        ));
        if choice == DrafterChoice::Auto
            && let Some((reference, method)) = &explore_drafter
            && let Some(id) = separate(resolve(reference.clone(), method.clone()))
        {
            candidate_drafters.push(id);
        }
        let mut chosen_pending = false;
        let explore_withheld_reason = (choice == DrafterChoice::Auto)
            .then_some(enriched.drafter_withheld_reason)
            .flatten();
        let (drafter, fetched_drafter) = match &choice {
            DrafterChoice::None => (None, None),
            DrafterChoice::Auto => match automatic.next() {
                None => match explore_drafter {
                    Some((reference, method)) if explore_withheld_reason.is_none() => {
                        let resolved = resolve(reference, method);
                        let fetched = resolved.fetched();
                        (Some(resolved), fetched)
                    }
                    _ => (None, None),
                },
                Some(recommended) => {
                    let fetched = recommended.fetched();
                    let attached = if recommended.source.is_some() {
                        recommended
                    } else {
                        automatic
                            .find(|next| next.source.is_some())
                            .unwrap_or(recommended)
                    };
                    (Some(attached), fetched)
                }
            },
            DrafterChoice::Reference { reference } => {
                let located = locate_drafter(
                    reference.clone(),
                    enrichment.drafter_content(reference),
                    occurrences,
                );
                if let Some(SpeculativeDraftSource::Separate { draft }) = &located.source {
                    candidate_drafters.push(draft.id.clone());
                }
                let fetched = located.fetched();
                let chosen = located.chosen(chosen_method(reference, &enriched));
                chosen_pending = chosen.is_none();
                (chosen, fetched)
            }
        };
        let drafter_withheld_reason = explore_withheld_reason.filter(|_| drafter.is_none());
        let drafter_withheld = drafter_withheld_reason.is_some();

        let profile = explore_match
            .map(|definition| definition.configuration.profile.clone())
            .unwrap_or_else(|| custom_profile(installed));
        let speculative = drafter.as_ref().and_then(|drafter| {
            Some((drafter.source.clone()?, drafter.attached.method.clone()?))
        });
        let bundle = match speculative {
            Some((draft_source, method)) => ServableModelBundle::SpeculativeDecoding {
                target: installed.package.clone(),
                draft_source,
                method,
                vision: VisionChoice::Auto,
            },
            None => ServableModelBundle::Standalone {
                package: installed.package.clone(),
                vision: VisionChoice::Auto,
            },
        }
        .with_vision(vision_choice);
        let serving = ModelServingConfiguration {
            bundle,
            profile: profile.clone(),
            image_tokens: self.image_tokens(&model_id),
        };
        let mut installation = resolved_installation(installed);
        if matches!(origin, LocalModelOrigin::Added { .. })
            && group
                .occurrences
                .iter()
                .any(|occurrence| occurrence.origin() != ModelPackageInstallationOrigin::Magnitude)
            && group
                .occurrences
                .iter()
                .any(|occurrence| occurrence.origin() == ModelPackageInstallationOrigin::Magnitude)
        {
            let ResolvedModelInstallation::Resolved { ownership, .. } = &mut installation;
            *ownership = ModelInstallationOwnership::Mixed;
        }
        let (state, configuration) = match effective_configuration_model(&serving, present) {
            EffectiveModel::Ready { model } => (
                LocalModelState::Ready {
                    installation,
                    model,
                },
                Ok(serving),
            ),
            EffectiveModel::Unavailable { failure } => (
                LocalModelState::Unavailable {
                    installation,
                    failure: failure.clone(),
                },
                Err(failure),
            ),
        };

        let file = |role: ModelFileRole| {
            installed
                .package
                .files
                .iter()
                .filter(move |file| file.role == role)
                .map(|file| LocalModelFile {
                    path: representative.base.join(&file.path),
                    size_bytes: file.size_bytes,
                })
        };
        let files = file(ModelFileRole::Weights).collect::<Vec<_>>();
        let projector = file(ModelFileRole::Projector).next();
        let size_bytes = files
            .iter()
            .chain(projector.iter())
            .map(|file| file.size_bytes)
            .fold(0_u64, u64::saturating_add);
        let drafter_pending = (matches!(choice, DrafterChoice::Auto) && !enrichment_known
            || chosen_pending)
            && configuration.is_ok()
            && withheld.is_none();
        let variant_of = inspected
            .as_ref()
            .and_then(|known| known.variant_of.clone())
            .or_else(|| enriched.variant_of.clone());
        let lineage_repository = group.lineage_repository();
        let base_repositories =
            crate::candidate_files::base_model_repositories(&evidence.base_models)
                .into_iter()
                .collect::<Vec<_>>();
        let developer = explore_match
            .map(|definition| definition.developer.clone())
            .or_else(|| {
                crate::model_developers().resolve(DeveloperEvidence {
                    repository: lineage_repository.as_deref(),
                    base_repositories: &base_repositories,
                    variant_of: variant_of.as_ref(),
                    architecture: Some(installed.package.properties.architecture.as_str()),
                })
            });
        Some(ProjectedModel {
            locations: group
                .occurrences
                .iter()
                .map(|occurrence| occurrence.primary.clone())
                .collect(),
            lineage_repository,
            candidate_drafters,
            drafter_pending,
            awaited_drafter: None,
            fetched_drafter,
            managed_packages: group
                .occurrences
                .iter()
                .filter(|occurrence| {
                    occurrence.origin() == ModelPackageInstallationOrigin::Magnitude
                })
                .map(|occurrence| occurrence.record.installed.package.id.clone())
                .collect(),
            model: LocalModel {
                legacy_aliases: legacy_aliases
                    .get(&model_id)
                    .cloned()
                    .unwrap_or_default(),
                context_choice: self.context_choice(&model_id),
                vision_choice,
                model_id,
                origin,
                display_name,
                variant_label,
                variant_of,
                developer,
                files,
                size_bytes,
                projector,
                drafter_pending: drafter_pending && drafter.is_none(),
                drafter_withheld,
                drafter_withheld_reason,
                drafter: drafter.map(|drafter| drafter.attached),
                recommended_drafter: enriched
                    .recommended_drafter()
                    .filter(|_| choice != DrafterChoice::None)
                    .cloned(),
                license: explore_match
                    .map(|definition| definition.license.clone())
                    .or(enriched.license)
                    .or_else(|| inspected.as_ref().and_then(|known| known.license.clone()))
                    .or_else(|| evidence.license.clone()),
                profile,
                state,
                update_commit: None,
            },
            configuration,
            withheld,
        })
    }
}

impl ModelContext<'_> {
    /// The drafter choice the configuration makes for a model; none is automatic.
    fn choice(&self, model_id: &ModelId) -> DrafterChoice {
        configured_drafter_choice(self.configuration, model_id)
    }

    /// The context choice the configuration makes for a model; none is automatic.
    fn context_choice(&self, model_id: &ModelId) -> ContextChoice {
        self.configuration
            .contexts
            .iter()
            .find(|attachment| attachment.model_id == *model_id)
            .map_or(ContextChoice::Auto, |attachment| attachment.context)
    }

    /// The vision choice the configuration makes for a model; none is automatic.
    fn vision_choice(&self, model_id: &ModelId) -> VisionChoice {
        self.configuration
            .vision
            .iter()
            .find(|attachment| attachment.model_id == *model_id)
            .map_or(VisionChoice::Auto, |attachment| attachment.vision)
    }

    fn image_tokens(&self, model_id: &ModelId) -> Option<NonZeroU32> {
        self.configuration
            .image_tokens
            .iter()
            .find(|attachment| attachment.model_id == *model_id)
            .map(|attachment| attachment.tokens)
    }

    /// An added model whose target is not in the store yet: its row exists from the configuration,
    /// so its download shows as installation progress, and it cannot be served until it lands.
    fn pending_added(&self, added: &AddedModel) -> Option<ProjectedModel> {
        let model_id = added.model_id();
        let explore_match = self
            .catalog
            .models
            .iter()
            .find(|definition| explore_model_id(definition) == model_id);
        let choice = self.choice(&model_id);
        let located = match &choice {
            DrafterChoice::Reference { reference } => Some(locate_drafter(
                reference.clone(),
                self.enrichment.drafter_content(reference),
                self.occurrences,
            )),
            DrafterChoice::Auto | DrafterChoice::None => None,
        };
        let awaited_drafter = located
            .as_ref()
            .and_then(|located| match &located.source {
                Some(SpeculativeDraftSource::Separate { draft }) => Some(draft.id.clone()),
                _ => None,
            });
        let drafter = match &choice {
            DrafterChoice::Reference { reference } => located.and_then(|located| {
                located.chosen(chosen_method(
                    reference,
                    &CustomModelEnrichmentResult::default(),
                ))
            }),
            DrafterChoice::Auto | DrafterChoice::None => None,
        }
        .map(|resolved| resolved.attached);
        let (display_name, variant_label) = crate::candidate_files::model_presentation(
            Path::new(added.path.as_str()),
            Some(added.repository.as_str()),
            None,
            &[],
            None,
        );
        let inspected = self.cache.read_model_presentation(&model_id, &added.revision);
        let variant_of = inspected.as_ref().and_then(|known| known.variant_of.clone());
        let developer = explore_match
            .map(|definition| definition.developer.clone())
            .or_else(|| {
                crate::model_developers().resolve(DeveloperEvidence {
                    repository: Some(added.repository.as_str()),
                    base_repositories: &[],
                    variant_of: variant_of.as_ref(),
                    architecture: None,
                })
            });
        let pending_files = explore_match
            .map(|definition| {
                let target = definition.configuration.bundle.target_package();
                let mut weight_files = target
                    .files
                    .iter()
                    .filter(|file| file.role == ModelFileRole::Weights)
                    .collect::<Vec<_>>();
                weight_files.sort_by(|left, right| {
                    let left_shard = target.shard_index(&left.id);
                    let right_shard = target.shard_index(&right.id);
                    (
                        left_shard != Some(1),
                        left_shard.unwrap_or(u32::MAX),
                        left.path.as_path(),
                    )
                        .cmp(&(
                            right_shard != Some(1),
                            right_shard.unwrap_or(u32::MAX),
                            right.path.as_path(),
                        ))
                });
                weight_files
                    .into_iter()
                    .map(|file| LocalModelFile {
                        path: file.path.clone(),
                        size_bytes: 0,
                    })
                    .collect::<Vec<_>>()
            })
            .filter(|files| !files.is_empty())
            .unwrap_or_else(|| {
                crate::candidate_files::split_set(added.path.as_str())
                    .into_iter()
                    .map(|path| LocalModelFile {
                        path: PathBuf::from(path),
                        size_bytes: 0,
                    })
                    .collect()
            });
        Some(ProjectedModel {
            locations: Vec::new(),
            lineage_repository: Some(added.repository.as_str().to_owned()),
            candidate_drafters: Vec::new(),
            model: LocalModel {
                origin: LocalModelOrigin::Added {
                    repository: added.repository.clone(),
                    commit: added.revision.clone(),
                },
                display_name: explore_match
                    .map(|definition| definition.display_name.clone())
                    .or_else(|| inspected.as_ref().map(|known| known.display_name.clone()))
                    .unwrap_or(display_name),
                variant_label: explore_match
                    .map(|definition| Some(definition.variant_label.clone()))
                    .or_else(|| inspected.as_ref().map(|known| Some(known.variant_label.clone())))
                    .unwrap_or(variant_label),
                variant_of,
                developer,
                files: pending_files,
                size_bytes: 0,
                projector: None,
                drafter_pending: drafter.is_none() && choice != DrafterChoice::None,
                drafter_withheld: false,
                drafter_withheld_reason: None,
                drafter,
                recommended_drafter: None,
                license: explore_match
                    .map(|definition| definition.license.clone())
                    .or_else(|| inspected.and_then(|known| known.license)),
                profile: explore_match
                    .map(|definition| definition.configuration.profile.clone())
                    .unwrap_or(ServingProfile {
                        context_length: DEFAULT_EXTERNAL_CONTEXT,
                    }),
                context_choice: self.context_choice(&model_id),
                vision_choice: self.vision_choice(&model_id),
                state: LocalModelState::NotInstalled,
                update_commit: None,
                legacy_aliases: self
                    .legacy_aliases
                    .get(&model_id)
                    .cloned()
                    .unwrap_or_default(),
                model_id: model_id.clone(),
            },
            configuration: Err(ModelFailure {
                code: "model_not_installed".to_owned(),
                message: format!("{model_id} has not finished downloading"),
                retryable: true,
            }),
            withheld: None,
            managed_packages: Vec::new(),
            drafter_pending: false,
            awaited_drafter,
            fetched_drafter: None,
        })
    }
}

/// The separate drafter package a bundle serves with.
pub(crate) fn separate_draft(bundle: &ServableModelBundle) -> Option<ModelPackageId> {
    match bundle {
        ServableModelBundle::SpeculativeDecoding {
            draft_source: SpeculativeDraftSource::Separate { draft },
            ..
        } => Some(draft.id.clone()),
        _ => None,
    }
}

struct ResolvedDrafter {
    attached: AttachedDrafter,
    source: Option<SpeculativeDraftSource>,
}

/// What the engine says a drafter binds with for a model: its method, or why it rejects it.
type DrafterBinding = Result<SpeculativeMethod, (Vec<UnsupportedReason>, String)>;

impl ResolvedDrafter {
    /// This located drafter as the engine binds it: with its method, or rejected and unused.
    fn binding(mut self, binding: DrafterBinding) -> Self {
        match binding {
            Ok(method) => self.attached.method = Some(method),
            Err((reasons, detail)) => {
                self.attached.state = AttachedDrafterState::Rejected { reasons, detail };
                self.source = None;
            }
        }
        self
    }

    /// The reference a download fetches for this drafter: one whose bytes are not on this
    /// computer, or that serves with an earlier revision while a newer one is available.
    fn fetched(&self) -> Option<DrafterReference> {
        (matches!(self.attached.state, AttachedDrafterState::NotInstalled)
            || self.attached.update_available)
            .then(|| self.attached.reference.clone())
    }

    /// A chosen drafter as it binds when `binding` is known; one that can't be used for its own
    /// reasons is shown as it is meanwhile, and any other is not worked out yet.
    fn chosen(self, binding: Option<DrafterBinding>) -> Option<Self> {
        match binding {
            Some(binding) => Some(self.binding(binding)),
            None => matches!(self.attached.state, AttachedDrafterState::Rejected { .. })
                .then_some(self),
        }
    }
}

/// How a drafter chosen by reference binds with a model: built-in heads as MTP, and any other
/// drafter file as the engine's verdict on it for this model says, once it is worked out.
fn chosen_method(
    reference: &DrafterReference,
    enriched: &CustomModelEnrichmentResult,
) -> Option<DrafterBinding> {
    match reference {
        DrafterReference::Embedded => Some(Ok(SpeculativeMethod::Mtp)),
        DrafterReference::HuggingFace { .. } | DrafterReference::Local { .. } => {
            match enriched.verdict(reference)? {
                DrafterVerdict::Bound { method, .. } => Some(Ok(method.clone())),
                DrafterVerdict::Rejected { reasons, detail } => {
                    Some(Err((reasons.clone(), detail.clone())))
                }
                DrafterVerdict::None => None,
            }
        }
    }
}

/// Locates a drafter reference among the files on this computer: the file it names, or any file
/// holding its bytes (`content`), wherever it is. A drafter that is not here yet leaves the model
/// serving without one until it is. How it binds is [`ResolvedDrafter::binding`].
fn locate_drafter(
    reference: DrafterReference,
    content: Option<DrafterContent>,
    occurrences: &[Occurrence<'_>],
) -> ResolvedDrafter {
    let holding = |content: Option<&DrafterContent>, named: &dyn Fn(&Occurrence<'_>) -> bool| {
        occurrences
            .iter()
            .filter(|occurrence| {
                named(occurrence)
                    || content.is_some_and(|content| content.held_by(occurrence.record))
            })
            .min_by_key(|occurrence| occurrence.precedence)
    };
    let separate = |reference: DrafterReference, found: Option<&Occurrence<'_>>| match found {
        None => ResolvedDrafter {
            attached: AttachedDrafter {
                reference,
                method: None,
                state: AttachedDrafterState::NotInstalled,
                update_available: false,
            },
            source: None,
        },
        Some(occurrence) => match occurrence.usable() {
            Ok(()) => ResolvedDrafter {
                attached: AttachedDrafter {
                    reference,
                    method: None,
                    state: AttachedDrafterState::Ready,
                    update_available: false,
                },
                source: Some(SpeculativeDraftSource::Separate {
                    draft: occurrence.record.installed.package.clone(),
                }),
            },
            Err(failure) => ResolvedDrafter {
                attached: AttachedDrafter {
                    reference,
                    method: None,
                    state: AttachedDrafterState::Rejected {
                        reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
                        detail: failure.message,
                    },
                    update_available: false,
                },
                source: None,
            },
        },
    };
    // Built-in prediction heads are always present; whether the engine binds them is its drafter
    // verdict for the model's assessment, never decided here.
    let embedded = |reference: DrafterReference| ResolvedDrafter {
        attached: AttachedDrafter {
            reference,
            method: None,
            state: AttachedDrafterState::Ready,
            update_available: false,
        },
        source: Some(SpeculativeDraftSource::Embedded),
    };
    match &reference {
        DrafterReference::Embedded => embedded(reference),
        DrafterReference::HuggingFace {
            repository,
            commit,
            path,
        } => {
            let found = holding(content.as_ref(), &|occurrence| {
                occurrence.hub.as_ref().is_some_and(|identity| {
                    identity.file.repository.eq_ignore_ascii_case(repository.as_str())
                        && identity.file.selector == *path
                        && identity.commit == *commit
                })
            });
            match found {
                Some(current) => separate(reference, Some(current)),
                None => {
                    // An earlier revision of the same Hugging Face drafter file keeps serving
                    // with `update_available: true` until it is updated.
                    let earlier = holding(None, &|occurrence| {
                        occurrence.hub.as_ref().is_some_and(|identity| {
                            identity.file.repository.eq_ignore_ascii_case(repository.as_str())
                                && identity.file.selector == *path
                                && identity.commit != *commit
                        })
                    });
                    match earlier {
                        Some(earlier) => {
                            let mut resolved = separate(reference, Some(earlier));
                            resolved.attached.update_available = true;
                            resolved
                        }
                        None => separate(reference, None),
                    }
                }
            }
        }
        DrafterReference::Local { path } => {
            let found = holding(None, &|occurrence| same_file(&occurrence.primary, path));
            separate(reference, found)
        }
    }
}

pub struct ManagedLocalModels {
    resolver: Arc<ModelDomainResolver>,
    downloads: Arc<ManagedModelDownloads>,
    remover: Arc<dyn PackageRemover>,
    inventory_observer: Mutex<Option<Arc<dyn InstalledPackagesObserver>>>,
    watcher: Mutex<Option<RootWatcher>>,
    unwatched: Mutex<BTreeSet<PathBuf>>,
    readable: Mutex<BTreeMap<PathBuf, bool>>,
    this: Weak<Self>,
}

impl ManagedLocalModels {
    /// `remover` deletes packages with the residency's admission.
    pub(crate) fn new(
        resolver: Arc<ModelDomainResolver>,
        downloads: Arc<ManagedModelDownloads>,
        remover: Arc<dyn PackageRemover>,
    ) -> Arc<Self> {
        let models = Arc::new_cyclic(|this| Self {
            resolver,
            downloads,
            remover,
            inventory_observer: Mutex::new(None),
            watcher: Mutex::new(None),
            unwatched: Mutex::new(BTreeSet::new()),
            readable: Mutex::new(BTreeMap::new()),
            this: this.clone(),
        });
        models.rewatch();
        models.observe_readable_roots();
        models.start_root_recheck();
        models
    }

    pub(crate) fn attach_inventory_observer(
        &self,
        observer: Arc<dyn InstalledPackagesObserver>,
    ) -> Result<(), InventoryError> {
        self.inventory()
            .set_installed_packages_observer(Arc::downgrade(&observer))?;
        if let Ok(mut guard) = self.inventory_observer.lock() {
            *guard = Some(observer);
        }
        Ok(())
    }

    /// Records which enabled locations can be read now, the baseline `recheck_roots` compares to.
    fn observe_readable_roots(&self) {
        let Ok(configuration) = self.inventory().local_models_configuration() else {
            return;
        };
        if let Ok(mut readable) = self.readable.lock() {
            *readable = configuration
                .roots
                .iter()
                .filter(|root| root.enabled)
                .map(|root| (root.path.clone(), std::fs::read_dir(&root.path).is_ok()))
                .collect();
        }
    }

    /// Checks the enabled locations periodically: one that becomes readable, or appears, is scanned
    /// right away, and one whose watch could not start is rescanned every `UNWATCHED_RESCAN`.
    fn start_root_recheck(&self) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let this = self.this.clone();
        runtime.spawn(async move {
            let mut interval = tokio::time::interval(crate::local_watch::ROOT_RECHECK);
            let mut last_unwatched_rescan = tokio::time::Instant::now();
            loop {
                interval.tick().await;
                let Some(models) = this.upgrade() else {
                    return;
                };
                let rescan_unwatched =
                    last_unwatched_rescan.elapsed() >= crate::local_watch::UNWATCHED_RESCAN;
                if rescan_unwatched {
                    last_unwatched_rescan = tokio::time::Instant::now();
                }
                models.recheck_roots(rescan_unwatched).await;
            }
        });
    }

    /// Rescans the enabled locations that became readable since the last check, and with
    /// `rescan_unwatched` the ones whose watch could not start.
    pub(crate) async fn recheck_roots(self: Arc<Self>, rescan_unwatched: bool) {
        let Ok(configuration) = self.inventory().local_models_configuration() else {
            return;
        };
        let mut affected = BTreeSet::new();
        if let Ok(mut readable) = self.readable.lock() {
            let enabled = configuration
                .roots
                .iter()
                .filter(|root| root.enabled)
                .map(|root| root.path.clone())
                .collect::<BTreeSet<_>>();
            readable.retain(|path, _| enabled.contains(path));
            for path in enabled {
                let now = std::fs::read_dir(&path).is_ok();
                if readable.insert(path.clone(), now) == Some(false) && now {
                    affected.insert(crate::identity::stable_path(&path));
                }
            }
        }
        if rescan_unwatched && let Ok(unwatched) = self.unwatched.lock() {
            affected.extend(unwatched.iter().cloned());
        }
        if !affected.is_empty() {
            self.rescan_after_change(affected).await;
        }
    }

    pub(crate) fn installed_packages_changed(&self, _revision: u64) {
        self.resolver.publish_local_change();
        self.resolver.upstream.wake();
    }

    fn inventory(&self) -> &ManagedModelStore {
        &self.resolver.inventory
    }

    /// Watches the enabled locations and declared files of the current configuration. A watch
    /// event rescans after the location has been quiet briefly, so a copy in progress settles
    /// into one reconciliation.
    fn rewatch(&self) {
        let Ok(configuration) = self.inventory().local_models_configuration() else {
            return;
        };
        let targets = watch_targets(&configuration);
        let Ok(mut watcher) = self.watcher.lock() else {
            return;
        };
        // A watch that could not start (an unreadable location, say) is retried on every rewatch.
        if watcher.as_ref().is_some_and(|watcher| {
            watcher.targets() == targets.as_slice() && watcher.unwatched().is_empty()
        }) {
            return;
        }
        let interests = targets
            .iter()
            .map(|target| target.interest.clone())
            .collect::<BTreeSet<_>>();
        let prior_errors = watcher
            .as_ref()
            .map(|existing| existing.watch_errors().clone())
            .unwrap_or_default();
        let was_unstarted = watcher.is_none()
            && self
                .unwatched
                .lock()
                .is_ok_and(|unwatched| !unwatched.is_empty());
        let this = self.this.clone();
        *watcher = RootWatcher::start(targets, &prior_errors, move |affected| {
            if let Some(models) = this.upgrade() {
                magnitude_service_utils::owner::spawn("a custom model rescan", async move { models.rescan_after_change(affected).await });
            }
        });
        let unwatched = match watcher.as_ref() {
            Some(watcher) => watcher.unwatched().clone(),
            None => {
                if !was_unstarted {
                    tracing::warn!(
                        "model location watcher could not start; every location is rescanned periodically"
                    );
                }
                interests
            }
        };
        if let Ok(mut current) = self.unwatched.lock() {
            *current = unwatched;
        }
    }

    async fn rewatch_async(&self) {
        if let Some(models) = self.this.upgrade() {
            let _ = tokio::task::spawn_blocking(move || models.rewatch()).await;
        } else {
            self.rewatch();
        }
    }

    async fn rescan_after_change(self: Arc<Self>, affected: BTreeSet<PathBuf>) {
        if let Err(error) = self.inventory().rescan_model_roots(affected).await {
            tracing::warn!(%error, "model location rescan failed");
        }
        self.rewatch_async().await;
    }

    fn snapshot(&self) -> Result<LocalModelsResponse, InventoryError> {
        Ok(self.resolver.local_projection()?.response())
    }

    #[cfg(test)]
    pub(crate) fn watched(&self) -> Vec<crate::local_watch::WatchTarget> {
        self.watcher
            .lock()
            .ok()
            .and_then(|watcher| watcher.as_ref().map(|watcher| watcher.targets().to_vec()))
            .unwrap_or_default()
    }
}

impl LocalModels for ManagedLocalModels {
    fn configuration(&self) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        Box::pin(async { self.inventory().local_models_configuration() })
    }

    fn configure(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>> {
        Box::pin(async move {
            if self
                .inventory()
                .configure_local_models(configuration.clone())
                .await?
            {
                self.resolver
                    .local
                    .configuration_generation
                    .fetch_add(1, Ordering::AcqRel);
                self.resolver
                    .local
                    .generation
                    .fetch_add(1, Ordering::AcqRel);
                self.resolver.publish_local_change();
                self.resolver.upstream.wake();
                self.rewatch_async().await;
            }
            Ok(configuration)
        })
    }

    fn list_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        Box::pin(async { self.snapshot() })
    }

    fn refresh_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>> {
        Box::pin(async move {
            self.inventory().rescan_model_inventory().await?;
            self.rewatch_async().await;
            self.snapshot()
        })
    }

    /// Deletes Magnitude-owned files of a model (target, unshared projector, and unshared
    /// drafters). Files in external locations are never touched.
    fn remove_local(
        &self,
        model_id: &ModelId,
    ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>> {
        let model_id = model_id.clone();
        Box::pin(async move {
            self.inventory().ensure_installed_model_inventory().await?;
            let model_id = self.resolver.canonical_model_id(model_id)?;
            self.downloads.forget_requests_for(&model_id);
            let projection = self.resolver.local_projection()?;
            let projected = projection
                .models
                .iter()
                .chain(&projection.hidden)
                .find(|projected| projected.model.model_id == model_id)
                .ok_or_else(|| InventoryError::NotFound(model_id.to_string()))?;
            if !matches!(projected.model.origin, LocalModelOrigin::Added { .. }) {
                return Err(InventoryError::Unsupported(format!(
                    "{model_id} is not an added model; its files belong to their location"
                )));
            }
            let packages = projected.managed_packages.clone();
            let removed = !packages.is_empty();
            let freed_bytes = match removed {
                true => self.remover.remove_packages(packages, LoadedPackages::Stop).await?,
                false => 0,
            };
            // Clean up any Magnitude-owned drafters no remaining model references.
            let mut total_freed = freed_bytes;
            if let Ok(unused_drafters) = self.resolver.unused_drafter_packages() {
                for package_id in unused_drafters {
                    if self.resolver.drafter_prune_refusal(&package_id).ok().flatten().is_none()
                        && let Ok(freed) = self
                            .remover
                            .remove_packages(vec![package_id], LoadedPackages::Keep)
                            .await
                    {
                        total_freed = total_freed.saturating_add(freed);
                    }
                }
            }
            Ok(LocalModelRemoval {
                model_id,
                removed,
                freed_bytes: total_freed,
            })
        })
    }

    fn prune_drafters(&self) -> BoxFuture<'_, Result<DrafterPruning, InventoryError>> {
        Box::pin(async move {
            self.inventory().ensure_installed_model_inventory().await?;
            let unused = self.resolver.unused_drafter_packages()?;
            let mut removed = Vec::new();
            let mut freed_bytes = 0_u64;
            for package_id in unused {
                if let Some(reason) = self.resolver.drafter_prune_refusal(&package_id)? {
                    tracing::warn!(package_id = %package_id.0, reason, "drafter pruning kept a package it may not delete");
                    continue;
                }
                match self.remover.remove_packages(vec![package_id.clone()], LoadedPackages::Keep).await {
                    Ok(freed) => {
                        freed_bytes = freed_bytes.saturating_add(freed);
                        removed.push(package_id);
                    }
                    Err(InventoryError::Loaded(_)) => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(DrafterPruning {
                removed,
                freed_bytes,
            })
        })
    }

    fn watch_local(&self) -> BoxStream<'static, ModelDomainInvalidation> {
        let receiver = self.resolver.local.changes.subscribe();
        let initial = self.resolver.local_revision().unwrap_or_default();
        domain_changes(initial, receiver)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::time::Duration;

    use crate::{
        CatalogBaseId, CatalogQuant, CatalogVariantId, RecommendableModel,
        RecommendableModelCatalog,
    };
    use magnitude_service_contracts::models::{
        ContextAttachment, DrafterAttachment, DrafterCategory, DrafterLineage, DrafterVerdict,
        LocalModel, LocalModelLabel, LocalModelOrigin, LocalModelState, ModelAssessmentSubject,
        ModelRoot, ModelRootKind, ParsedModelId,
    };
    use magnitude_service_contracts::{ContentIdentity, ModelInventory as _};
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::download::blob_key;
    use crate::inventory::{InventoryConfig, hf_repo_dir};
    use crate::test_gguf::{
        Meta, gguf_bytes, write_dflash_drafter, write_model, write_mtp_model, write_projector,
    };

    struct Fixture {
        _temporary: tempfile::TempDir,
        root: PathBuf,
        store: PathBuf,
        resolver: Arc<ModelDomainResolver>,
        local: Arc<ManagedLocalModels>,
    }

    impl Fixture {
        /// A fixture whose Hugging Face endpoint refuses every request.
        async fn new() -> Self {
            Self::with_hub("http://127.0.0.1:9".to_owned()).await
        }

        async fn with_hub(endpoint: String) -> Self {
            Self::open(tempfile::tempdir().unwrap(), endpoint, Vec::new(), BTreeMap::new()).await
        }

        /// `header_digests` are the release catalog's header digest of each catalog file, by its
        /// Hub SHA-256.
        async fn open(
            temporary: tempfile::TempDir,
            endpoint: String,
            catalog: Vec<RecommendableModel>,
            header_digests: BTreeMap<String, String>,
        ) -> Self {
            let root = temporary.path().canonicalize().unwrap();
            let store = root.join("store");
            let mut config =
                InventoryConfig::with_roots(store.clone(), root.join("cache")).unwrap();
            config.hub_endpoint = Some(endpoint);
            config.catalog_models = catalog.clone();
            config.catalog_header_digests = header_digests;
            config.architectures = crate::test_gguf::engine_architectures();
            let inventory = Arc::new(ManagedModelStore::open_unbounded(config).await.unwrap());
            inventory.ensure_installed_model_inventory().await.unwrap();
            let resolver = ModelDomainResolver::new(
                inventory,
                RecommendableModelCatalog {
                    models: catalog,
                    diagnostics: Vec::new(),
                },
            );
            let downloads = Arc::new(
                crate::ManagedModelDownloads::open(resolver.inventory.clone())
                    .await
                    .unwrap(),
            );
            let local = ManagedLocalModels::new(
                resolver.clone(),
                downloads,
                Arc::new(StoreRemover(resolver.inventory.clone())),
            );
            Self {
                _temporary: temporary,
                root,
                store,
                resolver,
                local,
            }
        }

        async fn apply(&self, configuration: LocalModelsConfiguration) -> LocalModelsResponse {
            self.local.configure(configuration).await.unwrap();
            self.local.refresh_local().await.unwrap()
        }

        fn inventory(&self) -> &ManagedModelStore {
            &self.resolver.inventory
        }

        /// The same store opened again, as after a restart, with `catalog` as its catalog.
        async fn restart(self, catalog: Vec<RecommendableModel>) -> Self {
            self.restart_with_hub("http://127.0.0.1:9".to_owned(), catalog)
                .await
        }

        async fn restart_with_hub(
            self,
            endpoint: String,
            catalog: Vec<RecommendableModel>,
        ) -> Self {
            self.restart_with_catalog_headers(endpoint, catalog, BTreeMap::new())
                .await
        }

        async fn restart_with_catalog_headers(
            self,
            endpoint: String,
            catalog: Vec<RecommendableModel>,
            header_digests: BTreeMap<String, String>,
        ) -> Self {
            let Self {
                _temporary: temporary,
                resolver,
                local,
                ..
            } = self;
            drop(local);
            drop(resolver);
            Self::open(temporary, endpoint, catalog, header_digests).await
        }
    }

    fn root(kind: ModelRootKind, path: &Path) -> ModelRoot {
        ModelRoot {
            kind,
            path: path.to_path_buf(),
            enabled: true,
        }
    }

    fn roots(roots: Vec<ModelRoot>) -> LocalModelsConfiguration {
        LocalModelsConfiguration {
            roots,
            ..LocalModelsConfiguration::default()
        }
    }

    fn header_digest(path: &Path) -> String {
        crate::gguf::inspect(path).unwrap().header_digest
    }

    /// The `local:` ID of a single-file model, from its content digest and header.
    fn local_id(path: &Path) -> ModelId {
        let header = crate::gguf::inspect(path).unwrap();
        crate::gguf::local_model_id(
            &crate::gguf::local_model_digest_of(&[path]).unwrap(),
            header.name.as_deref(),
            header.architecture.as_deref(),
            header.file_type.as_deref(),
        )
        .unwrap()
    }

    /// The same `local:` ID stored with another label, as an earlier label rule wrote it.
    fn relabeled(id: &ModelId, label: &str) -> ModelId {
        let ParsedModelId::Local { hash, .. } = id.parsed() else {
            panic!("{id} is a local: ID");
        };
        ModelId::local(&LocalModelLabel::new(label).unwrap(), &hash)
    }

    fn added(repository: &str, path: &str, revision: &str) -> AddedModel {
        AddedModel {
            repository: HuggingFaceRepositoryId::new(repository).unwrap(),
            path: HuggingFaceArtifactSelector::new(path).unwrap(),
            revision: revision.to_owned(),
            projector: None,
        }
    }

    /// A drafter the engine binds with `method`.
    fn bound(reference: DrafterReference, method: SpeculativeMethod) -> DrafterCandidate {
        DrafterCandidate {
            category: DrafterCategory::Other,
            reference,
            name: "drafter".to_owned(),
            label: "Chosen".to_owned(),
            size_bytes: 1,
            lineage: DrafterLineage::Lineage,
            verdict: DrafterVerdict::Bound {
                method: method.clone(),
                memory_bytes: 1,
            },
            automatic: false,
            withheld_reason: None,
            on_this_computer: true,
            method: Some(method),
        }
    }

    /// `inner`, with the engine's verdict on the drafter a configuration chooses by reference.
    struct Judges<E> {
        inner: E,
        chosen: DrafterCandidate,
    }

    impl<E: CustomModelEnrichment> CustomModelEnrichment for Judges<E> {
        fn enrich(&self, model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult {
                chosen: Some(self.chosen.clone()),
                ..self.inner.enrich(model)
            }
        }

        fn knows(&self, model: &CustomModelFacts<'_>) -> bool {
            self.inner.knows(model)
        }

        fn drafter_content(&self, reference: &DrafterReference) -> Option<DrafterContent> {
            self.inner.drafter_content(reference)
        }
    }

    /// Only the engine's verdict on the chosen drafter: it binds with `method`.
    fn judges(reference: DrafterReference, method: SpeculativeMethod) -> Arc<Judges<NoEnrichment>> {
        Arc::new(Judges {
            inner: NoEnrichment,
            chosen: bound(reference, method),
        })
    }

    fn ids(models: &[LocalModel]) -> Vec<String> {
        models
            .iter()
            .map(|model| model.model_id.to_string())
            .collect()
    }

    fn explore_id(definition: &RecommendableModel) -> ModelId {
        crate::catalog::explore_model_id(definition)
    }

    fn legacy_id(definition: &RecommendableModel) -> String {
        crate::catalog::legacy_catalog_id_str(definition)
    }

    fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// A Hugging Face hub-layout snapshot: blobs named by `blob_name`, linked from the snapshot.
    fn publish_snapshot(
        hub: &Path,
        repository: &str,
        commit: &str,
        files: &[(&str, Vec<u8>)],
        blob_name: impl Fn(&str) -> String,
    ) -> PathBuf {
        let repository_root = hub.join(hf_repo_dir(repository));
        let snapshot = repository_root.join("snapshots").join(commit);
        let blobs = repository_root.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        for (name, bytes) in files {
            let blob = blobs.join(blob_name(&sha256(bytes)));
            fs::write(&blob, bytes).unwrap();
            let link = snapshot.join(name);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink(&blob, &link).unwrap();
            #[cfg(not(unix))]
            fs::hard_link(&blob, &link).unwrap();
        }
        fs::create_dir_all(repository_root.join("refs")).unwrap();
        fs::write(repository_root.join("refs/main"), commit).unwrap();
        snapshot
    }

    fn publish_managed(
        store: &Path,
        repository: &str,
        commit: &str,
        files: &[(&str, Vec<u8>)],
    ) -> PathBuf {
        publish_snapshot(&store.join("hub"), repository, commit, files, |digest| {
            blob_key(&ContentIdentity::Sha256 {
                value: digest.to_owned(),
            })
        })
    }

    fn publish_hf_cache(
        cache: &Path,
        repository: &str,
        commit: &str,
        files: &[(&str, Vec<u8>)],
    ) -> PathBuf {
        publish_snapshot(cache, repository, commit, files, str::to_owned)
    }

    fn model_bytes(name: &str) -> Vec<u8> {
        gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str(name)),
            ],
            &["token_embd.weight", "blk.0.attn_q.weight"],
        )
    }

    fn drafter_bytes(name: &str) -> Vec<u8> {
        gguf_bytes(
            &[
                ("general.architecture", Meta::Str("dflash")),
                ("general.name", Meta::Str(name)),
            ],
            &["blk.0.attn_q.weight"],
        )
    }

    #[tokio::test]
    async fn hugging_face_cache_models_use_their_hub_identity() {
        let fixture = Fixture::new().await;
        let cache = fixture.root.join("hf");
        publish_hf_cache(
            &cache,
            "owner/Model-GGUF",
            &"a".repeat(40),
            &[("Model-Q4_K_M.gguf", model_bytes("model"))],
        );

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::HuggingFaceCache, &cache)]))
            .await;

        assert_eq!(
            ids(&listed.models),
            ["hf:owner/Model-GGUF/Model-Q4_K_M.gguf"]
        );
        assert_eq!(
            listed.models[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::HuggingFaceCache
            }
        );
        assert!(matches!(
            listed.models[0].state,
            LocalModelState::Ready { .. }
        ));
    }

    /// The layout current `huggingface_hub` writes: the repository blob, named by the file's Hub
    /// hash, links into `<hub>/blobs/<xx>/<store hash>`, a store every repository shares.
    #[cfg(unix)]
    fn publish_shared_hf_cache(
        hub: &Path,
        repository: &str,
        commit: &str,
        files: &[(&str, Vec<u8>)],
    ) -> PathBuf {
        use std::os::unix::fs::symlink;

        let repository_root = hub.join(hf_repo_dir(repository));
        let snapshot = repository_root.join("snapshots").join(commit);
        let blobs = repository_root.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        for (name, bytes) in files {
            let hub_hash = sha256(bytes);
            let store_hash = sha256(hub_hash.as_bytes());
            let shard = hub.join("blobs").join(&store_hash[..2]);
            fs::create_dir_all(&shard).unwrap();
            fs::write(shard.join(&store_hash), bytes).unwrap();
            symlink(
                format!("../../blobs/{}/{store_hash}", &store_hash[..2]),
                blobs.join(&hub_hash),
            )
            .unwrap();
            let link = snapshot.join(name);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            symlink(format!("../../blobs/{hub_hash}"), &link).unwrap();
        }
        fs::create_dir_all(repository_root.join("refs")).unwrap();
        fs::write(repository_root.join("refs/main"), commit).unwrap();
        snapshot
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn shared_blob_hugging_face_caches_are_found_read_only_with_their_hub_identity() {
        let fixture = Fixture::new().await;
        let hub = fixture.root.join("hf/hub");
        let bytes = model_bytes("shared");
        let snapshot = publish_shared_hf_cache(
            &hub,
            "owner/Shared-GGUF",
            &"b".repeat(40),
            &[("Shared-Q4_K_M.gguf", bytes.clone())],
        );
        publish_hf_cache(
            &hub,
            "owner/Classic-GGUF",
            &"c".repeat(40),
            &[("Classic-Q4_K_M.gguf", model_bytes("classic"))],
        );

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::HuggingFaceCache, &hub)]))
            .await;

        assert_eq!(
            ids(&listed.models),
            [
                "hf:owner/Classic-GGUF/Classic-Q4_K_M.gguf",
                "hf:owner/Shared-GGUF/Shared-Q4_K_M.gguf"
            ]
        );
        let shared = listed
            .models
            .iter()
            .find(|model| model.model_id.as_str() == "hf:owner/Shared-GGUF/Shared-Q4_K_M.gguf")
            .unwrap();
        assert!(matches!(shared.state, LocalModelState::Ready { .. }));
        assert_eq!(shared.files[0].path, snapshot.join("Shared-Q4_K_M.gguf"));

        let inventory = fixture.inventory();
        let model = inventory
            .list()
            .await
            .unwrap()
            .into_iter()
            .find(|model| {
                matches!(
                    &model.source,
                    ModelSource::HuggingFace { repository, .. } if repository == "owner/Shared-GGUF"
                )
            })
            .expect("inventory publishes the shared-blob snapshot");
        assert_eq!(
            model.location.components()[0].content,
            ContentIdentity::Sha256 {
                value: sha256(&bytes)
            },
            "the repository blob's name, not the shared store's, identifies the content"
        );
        let resolved = inventory.resolve_ready(&model.id).await.unwrap();
        assert_eq!(
            resolved.components[0].path,
            snapshot.join("Shared-Q4_K_M.gguf")
        );
        assert!(!inventory.plan_delete(&model.id).await.unwrap().supported);
        assert!(snapshot.join("Shared-Q4_K_M.gguf").is_file());
    }

    /// LM Studio records no Hub origin: a publisher/repository folder is only a hint, so its file
    /// has its `local:` ID and the folder names the repository its lineage and drafters come from.
    #[tokio::test]
    async fn lm_studio_publisher_layout_gives_a_local_id_with_the_repository_as_lineage_and_pairs_its_projector()
     {
        let fixture = Fixture::new().await;
        let lm_studio = fixture.root.join("lmstudio");
        let repository = lm_studio.join("lmstudio-community/Vision-GGUF");
        write_model(&repository.join("Vision-Q4_K_M.gguf"), "vision");
        write_projector(&repository.join("mmproj-Vision-F16.gguf"), "projector");
        write_model(&lm_studio.join("loose.gguf"), "loose");

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::LmStudio, &lm_studio)]))
            .await;

        let vision_id = local_id(&repository.join("Vision-Q4_K_M.gguf"));
        let vision = listed
            .models
            .iter()
            .find(|model| model.model_id.as_str() == vision_id.as_str())
            .expect("a publisher/repository file has its local: ID");
        assert_eq!(
            fixture
                .resolver
                .custom_model_lineage_repository(&vision_id)
                .unwrap()
                .as_deref(),
            Some("lmstudio-community/Vision-GGUF")
        );
        let loose = local_id(&lm_studio.join("loose.gguf"));
        assert_eq!(
            fixture
                .resolver
                .custom_model_lineage_repository(&loose)
                .unwrap(),
            None,
            "a file outside the layout names no repository"
        );
        assert_eq!(
            vision.origin,
            LocalModelOrigin::Found {
                source: FoundSource::LmStudio
            }
        );
        assert_eq!(
            vision.projector.as_ref().map(|file| file.path.clone()),
            Some(repository.join("mmproj-Vision-F16.gguf"))
        );
        assert_eq!(vision.files[0].path, repository.join("Vision-Q4_K_M.gguf"));
        let mut listed_ids = ids(&listed.models);
        listed_ids.sort();
        let mut expected = vec![vision_id.to_string(), loose.to_string()];
        expected.sort();
        assert_eq!(listed_ids, expected);
    }

    /// llama.cpp's flat cache records no Hub origin: its files have `local:` IDs, and a manifest
    /// or the `<owner>_<repository>_<file>` naming convention names only the repository lineage
    /// comes from. A manifest still pairs the projector.
    #[tokio::test]
    async fn llama_cpp_flat_files_have_local_ids_with_lineage_from_manifest_or_name() {
        let fixture = Fixture::new().await;
        let llama = fixture.root.join("llama.cpp");
        write_model(
            &llama.join("ggml-org_gemma_3-1b_it_gemma-3-1b-it-Q4_K_M.gguf"),
            "manifest",
        );
        write_projector(
            &llama.join("ggml-org_gemma_3-1b_it_mmproj-model-f16.gguf"),
            "mmproj",
        );
        write_projector(&llama.join("other-projector.gguf"), "other");
        fs::write(
            llama.join("manifest=ggml-org=gemma_3-1b_it=latest.json"),
            serde_json::to_vec(&serde_json::json!({
                "ggufFile": { "rfilename": "gemma-3-1b-it-Q4_K_M.gguf" },
                "mmprojFile": { "rfilename": "mmproj-model-f16.gguf" }
            }))
            .unwrap(),
        )
        .unwrap();
        write_model(
            &llama.join("bartowski_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf"),
            "convention",
        );
        write_model(&llama.join("plain-name.gguf"), "plain");
        fs::write(
            llama.join("unsloth_x-GGUF_x.gguf.downloadInProgress"),
            b"partial",
        )
        .unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::LlamaCpp, &llama)]))
            .await;

        let gemma_id = local_id(&llama.join("ggml-org_gemma_3-1b_it_gemma-3-1b-it-Q4_K_M.gguf"));
        let qwen_id = local_id(&llama.join("bartowski_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf"));
        let plain_id = local_id(&llama.join("plain-name.gguf"));
        let mut listed_ids = ids(&listed.models);
        listed_ids.sort();
        let mut expected = vec![
            gemma_id.to_string(),
            qwen_id.to_string(),
            plain_id.to_string(),
        ];
        expected.sort();
        assert_eq!(listed_ids, expected);
        let lineage = |id: &ModelId| {
            fixture
                .resolver
                .custom_model_lineage_repository(id)
                .unwrap()
        };
        assert_eq!(lineage(&gemma_id).as_deref(), Some("ggml-org/gemma_3-1b_it"));
        assert_eq!(lineage(&qwen_id).as_deref(), Some("bartowski/Qwen3-8B-GGUF"));
        assert_eq!(lineage(&plain_id), None);
        let gemma = listed
            .models
            .iter()
            .find(|model| model.model_id == gemma_id)
            .unwrap();
        assert_eq!(
            gemma.projector.as_ref().map(|file| file.path.clone()),
            Some(llama.join("ggml-org_gemma_3-1b_it_mmproj-model-f16.gguf")),
            "the manifest pairs the projector although the directory holds two"
        );
        let qwen = listed
            .models
            .iter()
            .find(|model| model.model_id == qwen_id)
            .unwrap();
        assert_eq!(
            (gemma.display_name.as_str(), qwen.display_name.as_str()),
            ("gemma 3 1b it", "Qwen3 8B"),
            "named after the Hub file their manifest or name gives, which never identifies them"
        );
    }

    /// Current llama.cpp writes `-hf` downloads in the Hugging Face hub layout: in `LLAMA_CACHE`
    /// itself or its `hub` folder they are llama.cpp's, keep their Hub identity and commit, and are
    /// never also listed as flat llama.cpp files, which have `local:` IDs. The same layout in the
    /// shared Hugging Face cache stays the Hugging Face cache's.
    #[tokio::test]
    async fn llama_cpp_hub_layout_downloads_are_llama_cpp_models_with_their_hub_identity() {
        let fixture = Fixture::new().await;
        let llama = fixture.root.join("llama.cpp");
        publish_hf_cache(
            &llama,
            "owner/Model-GGUF",
            &"a".repeat(40),
            &[("Model-Q4_K_M.gguf", model_bytes("in-cache"))],
        );
        publish_hf_cache(
            &llama.join("hub"),
            "owner/Other-GGUF",
            &"b".repeat(40),
            &[("Other-Q8_0.gguf", model_bytes("in-hub"))],
        );
        write_model(
            &llama.join("bartowski_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf"),
            "flat",
        );
        let shared = fixture.root.join("hf");
        publish_hf_cache(
            &shared,
            "owner/Shared-GGUF",
            &"c".repeat(40),
            &[("Shared-Q4_K_M.gguf", model_bytes("shared"))],
        );

        let listed = fixture
            .apply(roots(vec![
                root(ModelRootKind::LlamaCpp, &llama),
                root(ModelRootKind::HuggingFaceCache, &shared),
            ]))
            .await;

        let source = |id: &str| {
            listed
                .models
                .iter()
                .find(|model| model.model_id.as_str() == id)
                .map(|model| model.origin.clone())
        };
        let llama_cpp = Some(LocalModelOrigin::Found {
            source: FoundSource::LlamaCpp,
        });
        assert_eq!(listed.models.len(), 4, "{:?}", ids(&listed.models));
        assert_eq!(source("hf:owner/Model-GGUF/Model-Q4_K_M.gguf"), llama_cpp);
        assert_eq!(source("hf:owner/Other-GGUF/Other-Q8_0.gguf"), llama_cpp);
        assert_eq!(
            source(
                local_id(&llama.join("bartowski_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf")).as_str()
            ),
            llama_cpp
        );
        assert_eq!(
            source("hf:owner/Shared-GGUF/Shared-Q4_K_M.gguf"),
            Some(LocalModelOrigin::Found {
                source: FoundSource::HuggingFaceCache
            })
        );
    }

    fn write_ollama(
        root: &Path,
        registry: &str,
        namespace: &str,
        model: &str,
        tag: &str,
        layers: &[(&str, &[u8])],
    ) -> Vec<u8> {
        let blobs = root.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let layers = layers
            .iter()
            .map(|(media_type, bytes)| {
                let digest = sha256(bytes);
                fs::write(blobs.join(format!("sha256-{digest}")), bytes).unwrap();
                serde_json::json!({
                    "mediaType": media_type,
                    "digest": format!("sha256:{digest}"),
                    "size": bytes.len()
                })
            })
            .collect::<Vec<_>>();
        let manifest = root
            .join("manifests")
            .join(registry)
            .join(namespace)
            .join(model)
            .join(tag);
        fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        let document =
            serde_json::to_vec(&serde_json::json!({ "schemaVersion": 2, "layers": layers }))
                .unwrap();
        fs::write(manifest, &document).unwrap();
        document
    }

    /// Ollama's newer `manifests-v2` entry: a symlink to the manifest stored as a blob.
    #[cfg(unix)]
    fn write_ollama_v2(root: &Path, registry: &str, path: &str, document: &[u8]) {
        let blob = format!("sha256-{}", sha256(document));
        fs::write(root.join("blobs").join(&blob), document).unwrap();
        let manifest = root.join("manifests-v2").join(registry).join(path);
        fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(Path::new("../../../../blobs").join(blob), manifest).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ollama_manifests_v2_are_read_and_a_pull_in_both_trees_is_one_model() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        let qwen = model_bytes("qwen library");
        let document = write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "qwen3.5",
            "0.8b",
            &[("application/vnd.ollama.image.model", &qwen)],
        );
        write_ollama_v2(&ollama, "ollama.com", "library/qwen3.5/0.8b", &document);
        let pulled = model_bytes("hub pull v2");
        let hub_document = write_ollama(
            &ollama,
            "hf.co",
            "unsloth",
            "Qwen3.5-0.8B-GGUF",
            "Q4_K_M",
            &[("application/vnd.ollama.image.model", &pulled)],
        );
        fs::remove_dir_all(ollama.join("manifests/hf.co")).unwrap();
        write_ollama_v2(
            &ollama,
            "hf.co",
            "unsloth/Qwen3.5-0.8B-GGUF/Q4_K_M",
            &hub_document,
        );

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await;

        let mut names = listed
            .models
            .iter()
            .map(|model| model.display_name.as_str())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(
            names,
            ["hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M", "qwen3.5:0.8b"]
        );
    }

    /// A store a newer Ollama wrote only `manifests-v2/` in, with no `manifests/` at all, is read.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_ollama_store_with_only_manifests_v2_is_scanned() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        let qwen = model_bytes("qwen v2 only");
        let document = write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "qwen3.5",
            "0.8b",
            &[("application/vnd.ollama.image.model", &qwen)],
        );
        fs::remove_dir_all(ollama.join("manifests")).unwrap();
        write_ollama_v2(&ollama, "ollama.com", "library/qwen3.5/0.8b", &document);

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await;
        assert_eq!(
            listed
                .models
                .iter()
                .map(|model| model.display_name.as_str())
                .collect::<Vec<_>>(),
            ["qwen3.5:0.8b"]
        );
    }

    /// The Ollama model named `name`, as the inventory publishes it.
    async fn ollama_inventory_model(
        fixture: &Fixture,
        name: &str,
    ) -> magnitude_service_contracts::InventoryModel {
        fixture
            .inventory()
            .list()
            .await
            .unwrap()
            .into_iter()
            .find(|model| {
                matches!(
                    &model.location,
                    ModelLocation::External {
                        origin: ExternalOrigin::Ollama { name: found, .. },
                        ..
                    } if found == name
                )
            })
            .expect("the Ollama model is published")
    }

    /// QA (Windows, main-qa 2026-10-20): an Ollama blob symlinked to a file on another drive made
    /// every configuration change fail with "deletion is unsafe", hiding every Ollama model and
    /// the folder just added. The link is followed: its model is listed and served through it, and
    /// nothing Magnitude does to it touches the file it leads to.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_ollama_blob_linked_to_another_drive_is_listed_and_served_through_its_link() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        let llama = model_bytes("llama gguf");
        write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "llama3.2",
            "1b",
            &[("application/vnd.ollama.image.model", &llama)],
        );
        let linked = model_bytes("linked gguf");
        write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "linked",
            "latest",
            &[("application/vnd.ollama.image.model", &linked)],
        );
        let blob = ollama
            .join("blobs")
            .join(format!("sha256-{}", sha256(&linked)));
        let elsewhere = fixture.root.join("other-drive/blob");
        fs::create_dir_all(elsewhere.parent().unwrap()).unwrap();
        fs::rename(&blob, &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &blob).unwrap();
        let folder = fixture.root.join("models");
        write_model(&folder.join("folder.gguf"), "folder");

        fixture
            .local
            .configure(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await
            .unwrap();
        let listed = fixture
            .apply(roots(vec![
                root(ModelRootKind::Ollama, &ollama),
                root(ModelRootKind::Folder, &folder),
            ]))
            .await;

        let mut names = listed
            .models
            .iter()
            .map(|model| model.display_name.as_str())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, ["folder", "linked:latest", "llama3.2:1b"]);
        assert!(
            listed
                .models
                .iter()
                .all(|model| matches!(model.state, LocalModelState::Ready { .. }))
        );
        let model = ollama_inventory_model(&fixture, "linked:latest").await;
        let inventory = fixture.inventory();
        let resolved = inventory.resolve_ready(&model.id).await.unwrap();
        assert_eq!(resolved.components[0].path, blob);
        assert!(!inventory.plan_delete(&model.id).await.unwrap().supported);
        assert!(fs::symlink_metadata(&blob).unwrap().file_type().is_symlink());
        assert_eq!(fs::read(&elsewhere).unwrap(), linked);
    }

    /// People move Ollama's storage by linking its whole blobs folder to another drive. A store a
    /// newer Ollama wrote, whose tags link to manifests kept as blobs, is then read through both
    /// links.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_ollama_store_whose_blobs_folder_is_linked_elsewhere_is_listed() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        let qwen = model_bytes("qwen moved blobs");
        let document = write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "qwen3.5",
            "0.8b",
            &[("application/vnd.ollama.image.model", &qwen)],
        );
        fs::remove_dir_all(ollama.join("manifests")).unwrap();
        write_ollama_v2(&ollama, "ollama.com", "library/qwen3.5/0.8b", &document);
        let elsewhere = fixture.root.join("other-drive/blobs");
        fs::create_dir_all(elsewhere.parent().unwrap()).unwrap();
        fs::rename(ollama.join("blobs"), &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, ollama.join("blobs")).unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await;

        assert_eq!(
            listed
                .models
                .iter()
                .map(|model| model.display_name.as_str())
                .collect::<Vec<_>>(),
            ["qwen3.5:0.8b"]
        );
        assert!(matches!(
            listed.models[0].state,
            LocalModelState::Ready { .. }
        ));
        let model = ollama_inventory_model(&fixture, "qwen3.5:0.8b").await;
        fixture.inventory().resolve_ready(&model.id).await.unwrap();
    }

    /// An Ollama blob linked to a file that is gone, such as one on a drive that was removed, lists
    /// its model as unreadable; every other model is still listed.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_ollama_blob_linked_to_a_missing_file_is_unreadable_and_hides_no_other_model() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        let llama = model_bytes("llama gguf");
        write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "llama3.2",
            "1b",
            &[("application/vnd.ollama.image.model", &llama)],
        );
        let linked = model_bytes("linked gguf");
        write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "linked",
            "latest",
            &[("application/vnd.ollama.image.model", &linked)],
        );
        let blob = ollama
            .join("blobs")
            .join(format!("sha256-{}", sha256(&linked)));
        let elsewhere = fixture.root.join("other-drive/blob");
        fs::create_dir_all(elsewhere.parent().unwrap()).unwrap();
        fs::rename(&blob, &elsewhere).unwrap();
        std::os::unix::fs::symlink(&elsewhere, &blob).unwrap();
        let folder = fixture.root.join("models");
        write_model(&folder.join("folder.gguf"), "folder");
        let configuration = roots(vec![
            root(ModelRootKind::Ollama, &ollama),
            root(ModelRootKind::Folder, &folder),
        ]);
        assert_eq!(fixture.apply(configuration).await.models.len(), 3);

        fs::remove_file(&elsewhere).unwrap();
        let listed = fixture.local.refresh_local().await.unwrap();

        let mut names = listed
            .models
            .iter()
            .map(|model| model.display_name.as_str())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, ["folder", "llama3.2:1b"]);
        assert_eq!(listed.unsupported.len(), 1);
        assert_eq!(listed.unsupported[0].display_name, "linked:latest");
        assert_eq!(
            listed.unsupported[0].reasons,
            [UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)]
        );
        assert!(fs::symlink_metadata(&blob).unwrap().file_type().is_symlink());
    }

    /// A configuration whose rescan failed is not applied, so sending it again rescans rather than
    /// finding nothing changed while its locations were never scanned.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_configuration_whose_rescan_failed_rescans_when_sent_again() {
        use std::os::unix::fs::PermissionsExt as _;
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("model.gguf"), "model");
        let hub = fixture.store.join("hub");
        fs::create_dir_all(&hub).unwrap();
        fs::set_permissions(&hub, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read_dir(&hub).is_ok() {
            // Running as a user that reads everything (root): the rescan can't be made to fail.
            fs::set_permissions(&hub, fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }
        let configuration = roots(vec![root(ModelRootKind::Folder, &folder)]);

        assert!(
            fixture
                .local
                .configure(configuration.clone())
                .await
                .is_err()
        );
        fs::set_permissions(&hub, fs::Permissions::from_mode(0o755)).unwrap();
        fixture.local.configure(configuration).await.unwrap();

        assert_eq!(fixture.local.list_local().await.unwrap().models.len(), 1);
    }

    /// A model Ollama 0.40 stores for its MLX runner, one safetensors blob per tensor, can't be
    /// read in place, so it is listed under "can't run" by its Ollama name with the format as its
    /// reason, beside the store's GGUF pulls.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_ollama_model_stored_as_mlx_tensors_is_unsupported_by_its_format() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        crate::local_roots::write_ollama_mlx_pull(&ollama, "qwen3.5", "4b", "qwen");
        let llama = model_bytes("llama gguf");
        write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "llama3.2",
            "1b",
            &[("application/vnd.ollama.image.model", &llama)],
        );

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await;

        assert_eq!(
            listed
                .models
                .iter()
                .map(|model| model.display_name.as_str())
                .collect::<Vec<_>>(),
            ["llama3.2:1b"]
        );
        assert_eq!(listed.unsupported.len(), 1);
        let unsupported = &listed.unsupported[0];
        assert_eq!(unsupported.display_name, "qwen3.5:4b");
        assert_eq!(
            unsupported.origin,
            LocalModelOrigin::Found {
                source: FoundSource::Ollama
            }
        );
        assert_eq!(
            unsupported.reasons,
            [UnsupportedReason::Known(
                KnownUnsupportedReason::UnsupportedFormat
            )]
        );
        assert!(unsupported.detail.contains("safetensors"));
    }

    /// A version added from a catalog model's repository that isn't the catalog's exact target is
    /// a custom model, even when its intrinsic identity (`general.name` and file type) is the
    /// catalog target's, as a Q4_K_M beside a catalog UD-Q4_K_XL is: once its files are in
    /// Magnitude's store it is installed under its own ID, across a restart, and the catalog
    /// model stays not installed.
    #[tokio::test]
    async fn an_added_non_target_version_from_a_catalog_repository_is_an_installed_custom_model() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;
        let quant = |description: &str| {
            gguf_bytes(
                &[
                    ("general.architecture", Meta::Str("llama")),
                    ("general.name", Meta::Str("Model")),
                    ("general.description", Meta::Str(description)),
                    ("general.file_type", Meta::U32(15)),
                ],
                &["token_embd.weight", "blk.0.attn_q.weight"],
            )
        };
        let repository = "owner/Model-GGUF";
        let commit = "a".repeat(40);

        let release = Fixture::new().await;
        publish_managed(
            &release.store,
            repository,
            &commit,
            &[("Model-UD-Q4_K_XL.gguf", quant("catalog target"))],
        );
        release.apply(LocalModelsConfiguration::default()).await;
        let target = release.inventory().list_installed().await.unwrap().packages[0]
            .package
            .clone();
        assert!(target.properties.intrinsic_quality_id.is_some());
        let catalog = vec![catalog_definition(target)];
        let explore_target_id = explore_id(&catalog[0]);

        let fixture = Fixture::new().await;
        publish_managed(
            &fixture.store,
            repository,
            &commit,
            &[("Model-Q4_K_M.gguf", quant("another version"))],
        );
        let id: ModelId = "hf:owner/Model-GGUF/Model-Q4_K_M.gguf".parse().unwrap();
        let configuration = LocalModelsConfiguration {
            added: vec![added(repository, "Model-Q4_K_M.gguf", &commit)],
            ..LocalModelsConfiguration::default()
        };
        let mut fixture = fixture.restart(catalog.clone()).await;
        for restarted in [false, true] {
            if restarted {
                fixture = fixture.restart(catalog.clone()).await;
            }
            let listed = fixture.apply(configuration.clone()).await;
            let model = listed
                .models
                .iter()
                .find(|model| model.model_id == id)
                .unwrap_or_else(|| panic!("the added model is listed (restarted: {restarted}): {listed:#?}"));
            assert!(
                matches!(model.state, LocalModelState::Ready { .. }),
                "the added model is installed (restarted: {restarted}): {:?}",
                model.state
            );
            assert!(
                !listed.models.iter().any(|model| model.model_id == explore_target_id),
                "the uninstalled Explore target is not listed as installed (restarted: {restarted})"
            );
        }
    }

    /// An added model whose same Hub file is also in the user's Hugging Face cache, a copy with the
    /// same `hf:` ID, is partly Magnitude's: its ownership is Mixed, and Magnitude alone otherwise.
    #[tokio::test]
    async fn an_added_model_also_found_elsewhere_has_mixed_ownership() {
        use magnitude_service_contracts::models::ModelInstallationOwnership;
        let fixture = Fixture::new().await;
        let commit = "c".repeat(40);
        let repository = "owner/Added-GGUF";
        let files = [("Added-Q4_K_M.gguf", model_bytes("added and found"))];
        publish_managed(&fixture.store, repository, &commit, &files);
        let cache = fixture.root.join("hf");
        let id: ModelId = "hf:owner/Added-GGUF/Added-Q4_K_M.gguf".parse().unwrap();
        let configuration = LocalModelsConfiguration {
            roots: vec![root(ModelRootKind::HuggingFaceCache, &cache)],
            added: vec![added(repository, "Added-Q4_K_M.gguf", &commit)],
            ..LocalModelsConfiguration::default()
        };
        let ownership = |listed: &LocalModelsResponse| {
            let model = listed
                .models
                .iter()
                .find(|model| model.model_id == id)
                .unwrap();
            match &model.state {
                LocalModelState::Ready { installation, .. }
                | LocalModelState::Unavailable { installation, .. } => {
                    let ResolvedModelInstallation::Resolved { ownership, .. } = installation;
                    *ownership
                }
                LocalModelState::NotInstalled => panic!("the added model is installed"),
            }
        };

        let alone = fixture.apply(configuration.clone()).await;
        assert_eq!(ownership(&alone), ModelInstallationOwnership::Magnitude);

        publish_hf_cache(&cache, repository, &commit, &files);
        let both = fixture.local.refresh_local().await.unwrap();
        assert_eq!(ids(&both.models), [id.to_string()]);
        assert_eq!(ownership(&both), ModelInstallationOwnership::Mixed);
    }

    #[tokio::test]
    async fn several_ollama_roots_are_each_scanned_and_a_pull_in_both_is_one_model() {
        let fixture = Fixture::new().await;
        let user = fixture.root.join("home/.ollama/models");
        let system = fixture.root.join("var/lib/ollama");
        let shared = model_bytes("pulled by both installs");
        for root in [&user, &system] {
            write_ollama(
                root,
                "registry.ollama.ai",
                "library",
                "qwen3.5",
                "0.8b",
                &[("application/vnd.ollama.image.model", &shared)],
            );
        }
        write_ollama(
            &user,
            "registry.ollama.ai",
            "library",
            "llama3",
            "8b",
            &[(
                "application/vnd.ollama.image.model",
                &model_bytes("user only"),
            )],
        );
        write_ollama(
            &system,
            "registry.ollama.ai",
            "library",
            "gemma3",
            "4b",
            &[(
                "application/vnd.ollama.image.model",
                &model_bytes("system only"),
            )],
        );

        let listed = fixture
            .apply(roots(vec![
                root(ModelRootKind::Ollama, &user),
                root(
                    ModelRootKind::Ollama,
                    &fixture.root.join("usr/share/ollama/.ollama/models"),
                ),
                root(ModelRootKind::Ollama, &system),
            ]))
            .await;

        let mut names = listed
            .models
            .iter()
            .map(|model| model.display_name.as_str())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(names, ["gemma3:4b", "llama3:8b", "qwen3.5:0.8b"]);
    }

    #[tokio::test]
    async fn several_hugging_face_caches_are_each_scanned() {
        let fixture = Fixture::new().await;
        let configured = fixture.root.join("custom/hub");
        let default = fixture.root.join("home/.cache/huggingface/hub");
        let shared = model_bytes("in both caches");
        publish_hf_cache(
            &configured,
            "owner/First-GGUF",
            &"a".repeat(40),
            &[
                ("first.gguf", model_bytes("first")),
                ("shared.gguf", shared.clone()),
            ],
        );
        publish_hf_cache(
            &default,
            "owner/Second-GGUF",
            &"b".repeat(40),
            &[("second.gguf", model_bytes("second"))],
        );
        publish_hf_cache(
            &default,
            "owner/First-GGUF",
            &"a".repeat(40),
            &[("shared.gguf", shared)],
        );

        let listed = fixture
            .apply(roots(vec![
                root(ModelRootKind::HuggingFaceCache, &configured),
                root(ModelRootKind::HuggingFaceCache, &default),
            ]))
            .await;

        let mut listed_ids = ids(&listed.models);
        listed_ids.sort();
        assert_eq!(
            listed_ids,
            [
                "hf:owner/First-GGUF/first.gguf",
                "hf:owner/First-GGUF/shared.gguf",
                "hf:owner/Second-GGUF/second.gguf",
            ]
        );
    }

    #[tokio::test]
    async fn ollama_manifests_name_their_blobs() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        let library = model_bytes("llama library");
        let pulled = model_bytes("hub pull");
        let projector = gguf_bytes(
            &[("general.architecture", Meta::Str("clip"))],
            &["v.patch_embd.weight"],
        );
        write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "llama3",
            "8b",
            &[
                ("application/vnd.ollama.image.model", &library),
                ("application/vnd.ollama.image.projector", &projector),
                ("application/vnd.ollama.image.template", b"{{ .Prompt }}"),
            ],
        );
        write_ollama(
            &ollama,
            "hf.co",
            "unsloth",
            "Qwen3-8B-GGUF",
            "Q4_K_M",
            &[("application/vnd.ollama.image.model", &pulled)],
        );
        // A pull in progress: the manifest names a blob that is not complete yet.
        let incomplete = model_bytes("incomplete");
        write_ollama(
            &ollama,
            "registry.ollama.ai",
            "library",
            "mistral",
            "latest",
            &[("application/vnd.ollama.image.model", &incomplete)],
        );
        let incomplete_blob = ollama.join(format!("blobs/sha256-{}", sha256(&incomplete)));
        fs::write(&incomplete_blob, &incomplete[..incomplete.len() / 2]).unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await;

        assert_eq!(listed.models.len(), 2, "{:?}", ids(&listed.models));
        let library_model = listed
            .models
            .iter()
            .find(|model| model.display_name == "llama3:8b")
            .expect("library model named as Ollama names it");
        assert!(library_model.model_id.as_str().starts_with("local:"));
        assert_eq!(
            library_model.origin,
            LocalModelOrigin::Found {
                source: FoundSource::Ollama
            }
        );
        assert!(library_model.projector.is_some());
        let hub_pull = listed
            .models
            .iter()
            .find(|model| model.display_name == "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M")
            .unwrap();
        assert_eq!(
            hub_pull.model_id,
            local_id(&ollama.join(format!("blobs/sha256-{}", sha256(&pulled)))),
            "an unresolved pull is identified by its header, never by Ollama's tag"
        );
        assert!(listed.unsupported.is_empty());
    }

    /// A Hub serving one repository's file listing at `main`.
    fn serve_repository(repository: &'static str, files: Vec<(&'static str, Vec<u8>)>) -> String {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let body = serde_json::to_vec(&serde_json::json!({
            "id": repository,
            "sha": "c".repeat(40),
            "tags": ["gguf"],
            "siblings": files.iter().map(|(path, bytes)| serde_json::json!({
                "rfilename": path,
                "size": bytes.len(),
                "lfs": { "sha256": sha256(bytes), "size": bytes.len() },
            })).collect::<Vec<_>>(),
        }))
        .unwrap();
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let mut reader = BufReader::new(connection.try_clone().unwrap());
                let mut request_line = String::new();
                let _ = reader.read_line(&mut request_line);
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                }
                let found =
                    request_line.contains(&format!("/api/models/{repository}/revision/main"));
                let (status, body) = if found {
                    ("200 OK", body.as_slice())
                } else {
                    ("404 Not Found", &b""[..])
                };
                let _ = write!(
                    connection,
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = connection.write_all(body);
            }
        });
        endpoint
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_ollama_hub_pull_keeps_its_local_id_and_takes_its_lineage_from_the_repository() {
        let pulled = model_bytes("hub pull");
        let endpoint = serve_repository(
            "unsloth/Qwen3-8B-GGUF",
            vec![
                ("Qwen3-8B-Q4_K_M.gguf", pulled.clone()),
                ("Qwen3-8B-Q8_0.gguf", model_bytes("other")),
            ],
        );
        let fixture = Fixture::with_hub(endpoint).await;
        let ollama = fixture.root.join("ollama");
        write_ollama(
            &ollama,
            "hf.co",
            "unsloth",
            "Qwen3-8B-GGUF",
            "Q4_K_M",
            &[("application/vnd.ollama.image.model", &pulled)],
        );
        let blob = ollama.join(format!("blobs/sha256-{}", sha256(&pulled)));
        let local = local_id(&blob).to_string();
        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await;
        assert_eq!(
            ids(&listed.models),
            [local.clone()],
            "an Ollama model keeps its local: ID"
        );
        assert_eq!(
            listed.models[0].display_name,
            "hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M"
        );
        let model_id: ModelId = local.parse().unwrap();
        // Resolving the pull's file in its repository serves lineage only; the ID never changes.
        for _ in 0..20 {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            let rescanned = fixture.local.refresh_local().await.unwrap();
            assert_eq!(ids(&rescanned.models), [local.clone()]);
        }
        assert_eq!(
            fixture
                .resolver
                .custom_model_lineage_repository(&model_id)
                .unwrap()
                .as_deref(),
            Some("unsloth/Qwen3-8B-GGUF")
        );

        let hub = fixture.root.join("hf/hub");
        publish_hf_cache(
            &hub,
            "unsloth/Qwen3-8B-GGUF",
            &"c".repeat(40),
            &[("Qwen3-8B-Q4_K_M.gguf", pulled)],
        );
        let both = fixture
            .apply(roots(vec![
                root(ModelRootKind::Ollama, &ollama),
                root(ModelRootKind::HuggingFaceCache, &hub),
            ]))
            .await;
        let mut listed_ids = ids(&both.models);
        listed_ids.sort();
        assert_eq!(
            listed_ids,
            [
                "hf:unsloth/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf".to_owned(),
                local.clone()
            ],
            "each copy's ID comes from its own location: the cache's is hf:, Ollama's stays local:"
        );
    }

    /// An `hf.co` pull whose repository can't be read (offline, or no file has its bytes) still
    /// takes its lineage from the repository its name gives.
    #[tokio::test]
    async fn an_unresolved_ollama_hub_pull_takes_its_lineage_from_its_name() {
        let fixture = Fixture::new().await;
        let ollama = fixture.root.join("ollama");
        let pulled = model_bytes("unresolved pull");
        write_ollama(
            &ollama,
            "hf.co",
            "unsloth",
            "Qwen3-8B-GGUF",
            "Q4_K_M",
            &[("application/vnd.ollama.image.model", &pulled)],
        );
        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Ollama, &ollama)]))
            .await;
        let model_id = listed.models[0].model_id.clone();
        assert!(model_id.as_str().starts_with("local:"));
        assert_eq!(
            fixture
                .resolver
                .custom_model_lineage_repository(&model_id)
                .unwrap()
                .as_deref(),
            Some("unsloth/Qwen3-8B-GGUF")
        );
        assert_eq!(ollama_hub_repository("qwen3:8b"), None);
        assert_eq!(ollama_hub_repository("someone/tool:latest"), None);
    }

    #[tokio::test]
    async fn folders_are_scanned_recursively_and_skip_partial_downloads() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("a/b/deep.gguf"), "deep");
        fs::write(folder.join("copying.gguf.part"), b"partial").unwrap();
        fs::write(folder.join("model.gguf.incomplete"), b"partial").unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert_eq!(
            ids(&listed.models),
            [local_id(&folder.join("a/b/deep.gguf")).to_string()]
        );
        assert_eq!(
            listed.models[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::Folder {
                    path: folder.clone()
                }
            }
        );
        assert!(listed.unsupported.is_empty());
    }

    /// Copies are grouped by their own IDs, never merged across them: the same bytes in a Hugging
    /// Face cache and in a folder are two models, `hf:` and `local:`; in two places that record no
    /// Hub origin they share their `local:` ID and are one model, represented by its copy in the
    /// location that takes precedence.
    #[tokio::test]
    async fn the_same_bytes_are_one_model_per_copy_id_represented_by_precedence() {
        let fixture = Fixture::new().await;
        let cache = fixture.root.join("hf");
        let lm_studio = fixture.root.join("lmstudio");
        let folder = fixture.root.join("models");
        let bytes = model_bytes("shared");
        publish_hf_cache(
            &cache,
            "owner/Shared-GGUF",
            &"b".repeat(40),
            &[("shared.gguf", bytes.clone())],
        );
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("copy-of-shared.gguf"), &bytes).unwrap();
        let in_lm_studio = lm_studio.join("someone/Shared-GGUF/shared.gguf");
        fs::create_dir_all(in_lm_studio.parent().unwrap()).unwrap();
        fs::write(&in_lm_studio, &bytes).unwrap();
        let local = local_id(&folder.join("copy-of-shared.gguf"));
        assert_eq!(local, local_id(&in_lm_studio));

        let listed = fixture
            .apply(roots(vec![
                root(ModelRootKind::Folder, &folder),
                root(ModelRootKind::HuggingFaceCache, &cache),
                root(ModelRootKind::LmStudio, &lm_studio),
            ]))
            .await;

        assert_eq!(
            ids(&listed.models),
            ["hf:owner/Shared-GGUF/shared.gguf".to_owned(), local.to_string()]
        );
        assert_eq!(
            listed.models[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::HuggingFaceCache
            }
        );
        assert_eq!(
            listed.models[1].origin,
            LocalModelOrigin::Found {
                source: FoundSource::LmStudio
            },
            "LM Studio's copy takes precedence over the folder's"
        );
        assert_eq!(listed.models[1].files[0].path, in_lm_studio);
        let mut locations = fixture.resolver.custom_model_locations(&local).unwrap();
        locations.sort();
        let mut expected = vec![folder.join("copy-of-shared.gguf"), in_lm_studio.clone()];
        expected.sort();
        assert_eq!(locations, expected, "one model, found in two places");
    }

    /// A copy's ID comes from that copy alone: a folder's file keeps its `local:` ID while the same
    /// bytes appear in the Hugging Face cache and after they leave it, so nothing stored under it
    /// is orphaned.
    #[tokio::test]
    async fn a_folder_copys_id_never_changes_when_the_same_bytes_come_and_go_in_the_hugging_face_cache()
     {
        let fixture = Fixture::new().await;
        let cache = fixture.root.join("hf");
        let folder = fixture.root.join("models");
        let bytes = model_bytes("shared");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("model.gguf"), &bytes).unwrap();
        let local = local_id(&folder.join("model.gguf")).to_string();
        let both = roots(vec![
            root(ModelRootKind::Folder, &folder),
            root(ModelRootKind::HuggingFaceCache, &cache),
        ]);
        let hub = "hf:owner/Shared-GGUF/shared.gguf".to_owned();

        let alone = fixture.apply(both.clone()).await;
        assert_eq!(ids(&alone.models), [local.clone()]);

        publish_hf_cache(
            &cache,
            "owner/Shared-GGUF",
            &"b".repeat(40),
            &[("shared.gguf", bytes)],
        );
        let cached = fixture.local.refresh_local().await.unwrap();
        assert_eq!(ids(&cached.models), [hub.clone(), local.clone()]);

        let disabled = fixture
            .apply(LocalModelsConfiguration {
                roots: vec![
                    root(ModelRootKind::Folder, &folder),
                    ModelRoot {
                        enabled: false,
                        ..root(ModelRootKind::HuggingFaceCache, &cache)
                    },
                ],
                ..LocalModelsConfiguration::default()
            })
            .await;
        assert_eq!(ids(&disabled.models), [local.clone()]);

        fixture.apply(both).await;
        fs::remove_dir_all(cache.join(hf_repo_dir("owner/Shared-GGUF"))).unwrap();
        let removed = fixture.local.refresh_local().await.unwrap();
        assert_eq!(ids(&removed.models), [local]);
    }

    #[tokio::test]
    async fn a_moved_file_keeps_its_identity() {
        let fixture = Fixture::new().await;
        let first = fixture.root.join("first");
        let second = fixture.root.join("second");
        write_model(&first.join("model.gguf"), "moving");
        fs::create_dir_all(&second).unwrap();
        let id = local_id(&first.join("model.gguf"));
        let configuration = roots(vec![
            root(ModelRootKind::Folder, &first),
            root(ModelRootKind::Folder, &second),
        ]);

        let before = fixture.apply(configuration).await;
        fs::rename(first.join("model.gguf"), second.join("renamed.gguf")).unwrap();
        let after = fixture.local.refresh_local().await.unwrap();

        assert_eq!(ids(&before.models), [id.to_string()]);
        assert_eq!(ids(&after.models), [id.to_string()]);
        assert_eq!(after.models[0].files[0].path, second.join("renamed.gguf"));
    }

    /// A folder of links to model files kept elsewhere lists each file once, by its link.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_folder_link_to_a_file_elsewhere_is_found_by_its_link() {
        let fixture = Fixture::new().await;
        let target = fixture.root.join("elsewhere/model.gguf");
        let folder = fixture.root.join("models");
        write_model(&target, "linked");
        fs::create_dir_all(folder.join("links")).unwrap();
        let link = folder.join("links/model-link.gguf");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert_eq!(ids(&listed.models), [local_id(&target).to_string()]);
        assert_eq!(listed.models[0].files[0].path, link);
        assert!(listed.unsupported.is_empty());

        std::os::unix::fs::symlink(&target, folder.join("second-link.gguf")).unwrap();
        let both = fixture
            .apply(roots(vec![
                root(ModelRootKind::Folder, &folder),
                root(ModelRootKind::Folder, &fixture.root.join("elsewhere")),
            ]))
            .await;
        assert_eq!(ids(&both.models), [local_id(&target).to_string()]);
    }

    /// A linked directory is never descended: following one could scan any tree on the disk.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_folder_does_not_descend_into_a_linked_directory() {
        let fixture = Fixture::new().await;
        let elsewhere = fixture.root.join("elsewhere");
        let folder = fixture.root.join("models");
        write_model(&elsewhere.join("model.gguf"), "beyond");
        fs::create_dir_all(&folder).unwrap();
        std::os::unix::fs::symlink(&elsewhere, folder.join("linked-directory")).unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert!(listed.models.is_empty());
        assert!(listed.unsupported.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_link_within_a_folder_to_a_file_in_it_is_one_model() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        let target = folder.join("real/model.gguf");
        write_model(&target, "inside");
        fs::create_dir_all(folder.join("links")).unwrap();
        std::os::unix::fs::symlink("../real/model.gguf", folder.join("links/alias.gguf")).unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert_eq!(ids(&listed.models), [local_id(&target).to_string()]);
        assert!(listed.unsupported.is_empty());
    }

    /// The `local:` identity covers more than the header: two files with the same header but
    /// different weights are two models.
    #[tokio::test]
    async fn the_same_header_with_different_weights_is_two_models() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        fs::create_dir_all(&folder).unwrap();
        let bytes = model_bytes("same header");
        let mut retrained = bytes.clone();
        *retrained.last_mut().unwrap() ^= 0xff;
        fs::write(folder.join("original.gguf"), &bytes).unwrap();
        fs::write(folder.join("retrained.gguf"), &retrained).unwrap();
        assert_eq!(
            header_digest(&folder.join("original.gguf")),
            header_digest(&folder.join("retrained.gguf"))
        );

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;
        let mut expected = vec![
            local_id(&folder.join("original.gguf")).to_string(),
            local_id(&folder.join("retrained.gguf")).to_string(),
        ];
        expected.sort();
        let mut listed_ids = ids(&listed.models);
        listed_ids.sort();
        assert_eq!(listed_ids, expected);
        assert_ne!(expected[0], expected[1]);
    }

    /// The content sample of a 512 GiB file reads its header and two MiB of its weights, never the
    /// rest.
    #[test]
    fn the_content_sample_of_a_huge_file_reads_a_few_megabytes() {
        struct Counting<R> {
            inner: R,
            read: u64,
        }
        impl<R: std::io::Read> std::io::Read for Counting<R> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                let read = self.inner.read(buffer)?;
                self.read += read as u64;
                Ok(read)
            }
        }
        impl<R: std::io::Seek> std::io::Seek for Counting<R> {
            fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
                self.inner.seek(position)
            }
        }
        let temporary = tempfile::tempdir().unwrap();
        let path = temporary.path().join("huge.gguf");
        let header = model_bytes("huge");
        let file = fs::File::create(&path).unwrap();
        std::io::Write::write_all(&mut &file, &header).unwrap();
        let length = 512 * 1024 * 1024 * 1024;
        magnitude_service_utils::sparse_file::set_sparse_len(&file, length).unwrap();
        drop(file);
        let mut counting = Counting {
            inner: fs::File::open(&path).unwrap(),
            read: 0,
        };
        let header_bytes = crate::gguf::inspect(&path).unwrap().header_bytes;
        crate::gguf::content_sample_digest(&mut counting, header_bytes, length).unwrap();
        assert!(
            counting.read <= header_bytes + 2 * crate::gguf::CONTENT_SAMPLE_BYTES,
            "read {} bytes",
            counting.read
        );
    }

    #[tokio::test]
    async fn a_huge_file_is_identified_without_reading_its_weights() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        fs::create_dir_all(&folder).unwrap();
        let path = folder.join("huge.gguf");
        let header = model_bytes("huge");
        let file = fs::File::create(&path).unwrap();
        std::io::Write::write_all(&mut &file, &header).unwrap();
        magnitude_service_utils::sparse_file::set_sparse_len(&file, 512 * 1024 * 1024 * 1024)
            .unwrap();
        drop(file);

        let listed = tokio::time::timeout(
            Duration::from_secs(30),
            fixture.apply(roots(vec![root(ModelRootKind::Folder, &folder)])),
        )
        .await
        .expect("a 512 GiB file is identified from its header and a sample of its weights");

        assert_eq!(ids(&listed.models), [local_id(&path).to_string()]);
        let LocalModelState::Ready { model, .. } = &listed.models[0].state else {
            panic!("ready model");
        };
        assert_eq!(model.metadata.storage_bytes, 512 * 1024 * 1024 * 1024);
    }

    #[tokio::test]
    async fn drafters_are_classified_by_header_and_mtp_named_targets_stay_visible() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_mtp_model(&folder.join("Qwen3.6-35B-A3B-MTP-Q4_K_M.gguf"), "target");
        write_dflash_drafter(
            &folder.join("weights.gguf"),
            "drafter without a telling name",
        );

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert_eq!(
            ids(&listed.models),
            [local_id(&folder.join("Qwen3.6-35B-A3B-MTP-Q4_K_M.gguf")).to_string()]
        );
    }

    fn catalog_definition(target: ModelPackage) -> RecommendableModel {
        RecommendableModel {
            model_id: CatalogBaseId::new("model").unwrap(),
            variant_id: CatalogVariantId::new("gguf:q4").unwrap(),
            configuration: ModelServingConfiguration {
                bundle: ServableModelBundle::Standalone {
                    package: target,
                    vision: VisionChoice::Auto,
                },
                profile: ServingProfile {
                    context_length: 4_096,
                },
                image_tokens: None,
            },
            display_name: "Model".to_owned(),
            variant_label: "Q4".to_owned(),
            description: String::new(),
            release_date: magnitude_service_contracts::models::ModelReleaseDate::new("2026-01-01")
                .unwrap(),
            license: "test".to_owned(),
            parameterization: magnitude_service_contracts::models::ModelParameterization::Dense {
                total_parameters: 1_000_000_000,
            },
            developer: magnitude_service_contracts::models::ModelDeveloper {
                lab: magnitude_service_contracts::models::LabId("alibaba".to_owned()),
                name: "Alibaba".to_owned(),
                country: "CN".to_owned(),
            },
            intelligence: 0,
            quant: CatalogQuant {
                repository: "publisher/model-GGUF".to_owned(),
                name: "Q4_K_M".to_owned(),
            },
            quantization_aware: false,
        }
    }

    /// An external HF copy matching an Explore model is unified under its canonical `hf:` ID.
    /// Hiding it moves it to `hidden` across a restart, and unhiding restores it to `models`,
    /// while the legacy alias resolves to the canonical ID throughout.
    #[tokio::test]
    async fn hiding_a_catalog_models_external_copy_makes_it_a_hidden_found_model() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;

        let fixture = Fixture::new().await;
        let cache = fixture.root.join("hf");
        publish_hf_cache(
            &cache,
            "owner/Model-GGUF",
            &"a".repeat(40),
            &[("Model-Q4_K_M.gguf", model_bytes("model"))],
        );
        let shown = roots(vec![root(ModelRootKind::HuggingFaceCache, &cache)]);
        fixture.apply(shown.clone()).await;
        let found = fixture.inventory().list_installed().await.unwrap().packages[0]
            .package
            .clone();
        let found_id = ModelId::hugging_face(
            &HuggingFaceRepositoryId::new("owner/Model-GGUF").unwrap(),
            &HuggingFaceArtifactSelector::new("Model-Q4_K_M.gguf").unwrap(),
        );
        let catalog = vec![catalog_definition(found)];
        let canonical_id = explore_id(&catalog[0]);
        let legacy_model_id = legacy_id(&catalog[0]);
        assert_eq!(canonical_id, found_id);

        // Shown, the copy is listed in local models with its legacy alias.
        let mut fixture = fixture.restart(catalog.clone()).await;
        let listed = fixture.apply(shown.clone()).await;
        assert_eq!(ids(&listed.models), [found_id.to_string()]);
        assert!(listed.hidden.is_empty());
        assert_eq!(listed.models[0].legacy_aliases, [legacy_model_id.clone()]);
        assert_eq!(
            fixture.resolver.resolve_model_id(found_id.as_str()).unwrap(),
            canonical_id
        );
        assert_eq!(
            fixture.resolver.resolve_model_id(&legacy_model_id).unwrap(),
            canonical_id
        );

        // Hidden by its canonical ID across a restart.
        let hidden = LocalModelsConfiguration {
            hidden: vec![found_id.clone()],
            ..shown.clone()
        };
        for restarted in [false, true] {
            if restarted {
                fixture = fixture.restart(catalog.clone()).await;
            }
            let listed = fixture.apply(hidden.clone()).await;
            assert!(listed.models.is_empty(), "(restarted: {restarted})");
            assert_eq!(
                ids(&listed.hidden),
                [found_id.to_string()],
                "(restarted: {restarted})"
            );
            assert_eq!(
                fixture.resolver.resolve_model_id(&legacy_model_id).unwrap(),
                found_id
            );
        }

        let listed = fixture.apply(shown.clone()).await;
        assert_eq!(ids(&listed.models), [found_id.to_string()]);
        assert!(listed.hidden.is_empty());
    }

    /// A Hub serving one repository's metadata and file metadata at `commit`, recording every
    /// request; it never serves file contents.
    fn serve_metadata_only(
        repository: &'static str,
        commit: String,
        files: Vec<(&'static str, Vec<u8>)>,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        let body = serde_json::to_vec(&serde_json::json!({
            "id": repository,
            "sha": commit,
            "siblings": files.iter().map(|(path, bytes)| serde_json::json!({
                "rfilename": path,
                "size": bytes.len(),
                "lfs": { "sha256": sha256(bytes), "size": bytes.len() },
            })).collect::<Vec<_>>(),
        }))
        .unwrap();
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let mut reader = BufReader::new(connection.try_clone().unwrap());
                let mut request_line = String::new();
                let _ = reader.read_line(&mut request_line);
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                }
                recorded
                    .lock()
                    .unwrap()
                    .push(request_line.trim().to_owned());
                let file = files.iter().find(|(path, _)| {
                    request_line.contains(&format!("/{repository}/resolve/{commit}/{path}"))
                });
                let response = if request_line
                    .contains(&format!("/api/models/{repository}/revision/{commit}"))
                {
                    let mut response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .into_bytes();
                    response.extend_from_slice(&body);
                    response
                } else if let (true, Some((_, bytes))) = (request_line.starts_with("HEAD "), file) {
                    format!(
                        "HTTP/1.1 200 OK\r\nETag: \"{}\"\r\nX-Repo-Commit: {commit}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        sha256(bytes),
                        bytes.len()
                    )
                    .into_bytes()
                } else {
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_vec()
                };
                let _ = connection.write_all(&response);
            }
        });
        (endpoint, requests)
    }

    /// A Hub serving each repository's metadata and file metadata at its commit and, for ranged
    /// GETs, its files' bytes, recording every request.
    fn serve_files(
        repositories: Vec<(&'static str, String, Vec<(&'static str, Vec<u8>)>)>,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&requests);
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let Ok(mut connection) = connection else {
                    return;
                };
                let mut reader = BufReader::new(connection.try_clone().unwrap());
                let mut request_line = String::new();
                let _ = reader.read_line(&mut request_line);
                let mut range = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some((name, value)) = line.split_once(':')
                        && name.eq_ignore_ascii_case("range")
                    {
                        range = Some(value.trim().to_owned());
                    }
                }
                recorded.lock().unwrap().push(request_line.trim().to_owned());
                let mut response =
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec();
                for (repository, commit, files) in &repositories {
                    if request_line.contains(&format!("/api/models/{repository}/revision/{commit}")) {
                        let body = serde_json::to_vec(&serde_json::json!({
                            "id": repository,
                            "sha": commit,
                            "siblings": files.iter().map(|(path, bytes)| serde_json::json!({
                                "rfilename": path,
                                "size": bytes.len(),
                                "lfs": { "sha256": sha256(bytes), "size": bytes.len() },
                            })).collect::<Vec<_>>(),
                        }))
                        .unwrap();
                        response = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        )
                        .into_bytes();
                        response.extend_from_slice(&body);
                    }
                    let Some((_, bytes)) = files.iter().find(|(path, _)| {
                        request_line.contains(&format!("/{repository}/resolve/{commit}/{path}"))
                    }) else {
                        continue;
                    };
                    if request_line.starts_with("HEAD ") {
                        response = format!(
                            "HTTP/1.1 200 OK\r\nETag: \"{}\"\r\nX-Repo-Commit: {commit}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            sha256(bytes),
                            bytes.len()
                        )
                        .into_bytes();
                        continue;
                    }
                    let (start, end) = range
                        .as_deref()
                        .and_then(|range| range.trim_start_matches("bytes=").split_once('-'))
                        .map(|(start, end)| {
                            (
                                start.parse::<usize>().unwrap_or(0),
                                end.parse::<usize>().unwrap_or(bytes.len() - 1),
                            )
                        })
                        .unwrap_or((0, bytes.len() - 1));
                    let end = end.min(bytes.len() - 1);
                    let body = &bytes[start..=end];
                    response = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{}\r\nConnection: close\r\n\r\n",
                        body.len(),
                        bytes.len()
                    )
                    .into_bytes();
                    response.extend_from_slice(body);
                }
                let _ = connection.write_all(&response);
            }
        });
        (endpoint, requests)
    }

    /// A bundle over its installed packages, as the server resolves one for serving.
    fn installed_bundle_input(
        bundle: &ServableModelBundle,
    ) -> magnitude_service_contracts::models::ModelBundleInput {
        use magnitude_service_contracts::models::{
            ModelBundleInput, ModelPackageOperand, SpeculativeDraftSourceInput,
        };
        let installed = |package: &ModelPackage| ModelPackageOperand::Installed {
            package_id: package.id.clone(),
        };
        match bundle {
            ServableModelBundle::Standalone { package, vision } => ModelBundleInput::Standalone {
                package: installed(package),
                vision: *vision,
            },
            ServableModelBundle::SpeculativeDecoding {
                target,
                draft_source,
                method,
                vision,
            } => ModelBundleInput::SpeculativeDecoding {
                target: installed(target),
                draft_source: match draft_source {
                    SpeculativeDraftSource::Embedded => SpeculativeDraftSourceInput::Embedded,
                    SpeculativeDraftSource::Separate { draft } => {
                        SpeculativeDraftSourceInput::Separate {
                            draft: installed(draft),
                        }
                    }
                },
                method: method.clone(),
                vision: *vision,
            },
        }
    }

    struct NoOptimizer;

    impl magnitude_service_contracts::models::ModelOptimizer for NoOptimizer {
        fn optimize_model(
            &self,
            _model_id: ModelId,
            _progress: Box<dyn Fn(magnitude_service_contracts::models::ModelOptimizationProgress) + Send + Sync>,
        ) -> futures_util::future::BoxFuture<'static, ()> {
            Box::pin(async {})
        }
    }

    struct StoreRemover(Arc<ManagedModelStore>);

    impl magnitude_service_contracts::models::PackageRemover for StoreRemover {
        fn remove_packages(
            &self,
            package_ids: Vec<ModelPackageId>,
            _loaded: magnitude_service_contracts::models::LoadedPackages,
        ) -> futures_util::future::BoxFuture<'_, Result<u64, InventoryError>> {
            use magnitude_service_contracts::models::InstalledModelPackages as _;
            Box::pin(async move { self.0.remove_installed_packages(&package_ids, Box::pin(async { Ok(()) })).await })
        }
    }

    /// Every model file under Magnitude's store (not its integrity records), by size.
    fn stored_files(store: &Path) -> Vec<(PathBuf, u64)> {
        fn walk(directory: &Path, files: &mut Vec<(PathBuf, u64)>) {
            let Ok(entries) = fs::read_dir(directory) else {
                return;
            };
            for entry in entries.flatten() {
                let kind = entry.file_type().unwrap();
                if kind.is_dir() {
                    walk(&entry.path(), files);
                } else if kind.is_file()
                    && entry.path().extension().is_none_or(|extension| extension != "integrity")
                {
                    files.push((entry.path(), entry.metadata().unwrap().len()));
                }
            }
        }
        let mut files = Vec::new();
        walk(&store.join("hub"), &mut files);
        files
    }

    /// An Explore model whose exact target weights are found in a Hugging Face cache, with its
    /// projector and drafter nowhere on this computer.
    struct FoundTarget {
        fixture: Fixture,
        shown: LocalModelsConfiguration,
        catalog: Vec<RecommendableModel>,
        model_id: ModelId,
        target: ModelPackage,
        draft: ModelPackage,
        weights: PathBuf,
    }

    impl FoundTarget {
        async fn new() -> Self {
            use magnitude_service_contracts::models::{
                InstalledModelPackages as _, ModelFile, ModelFileRole, SpeculativeDraftSource,
                SpeculativeMethod,
            };

            let fixture = Fixture::new().await;
            let cache = fixture.root.join("hf");
            let projector = gguf_bytes(
                &[
                    ("general.architecture", Meta::Str("clip")),
                    ("general.name", Meta::Str("projector")),
                ],
                &["v.patch_embd.weight"],
            );
            let snapshot = publish_hf_cache(
                &cache,
                "owner/Model-GGUF",
                &"a".repeat(40),
                &[
                    ("Model-Q4_K_M.gguf", model_bytes("model")),
                    ("mmproj-F16.gguf", projector),
                ],
            );
            publish_hf_cache(
                &cache,
                "owner/Model-DFlash-GGUF",
                &"b".repeat(40),
                &[("Model-DFlash.gguf", drafter_bytes("drafter"))],
            );
            let shown = roots(vec![root(ModelRootKind::HuggingFaceCache, &cache)]);
            fixture.apply(shown.clone()).await;
            let packages = fixture.inventory().list_installed().await.unwrap().packages;
            let package = |holds: &dyn Fn(&ModelFile) -> bool| {
                packages
                    .iter()
                    .map(|installed| installed.package.clone())
                    .find(|package| package.files.iter().any(holds))
                    .unwrap()
            };
            let target = package(&|file| file.role == ModelFileRole::Projector);
            let draft = package(&|file| file.path.ends_with("Model-DFlash.gguf"));
            fs::remove_file(snapshot.join("mmproj-F16.gguf")).unwrap();
            fs::remove_dir_all(cache.join(hf_repo_dir("owner/Model-DFlash-GGUF"))).unwrap();
            let mut definition = catalog_definition(target.clone());
            definition.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
                target: target.clone(),
                draft_source: SpeculativeDraftSource::Separate {
                    draft: draft.clone(),
                },
                method: SpeculativeMethod::DFlash,
                vision: VisionChoice::Auto,
            };
            let catalog = vec![definition];
            let model_id = explore_id(&catalog[0]);
            let fixture = fixture.restart(catalog.clone()).await;
            fixture.apply(shown.clone()).await;
            Self {
                fixture,
                shown,
                catalog,
                model_id,
                target,
                draft,
                weights: snapshot.join("Model-Q4_K_M.gguf"),
            }
        }

        async fn services(&self) -> Arc<crate::ManagedModelDownloads> {
            let downloads = Arc::new(
                crate::ManagedModelDownloads::open(self.fixture.resolver.inventory.clone())
                    .await
                    .unwrap(),
            );
            downloads.set_model_acquisition(Arc::new(PartAcquisition {
                target: self.target.clone(),
                draft: self.draft.clone(),
            }));
            downloads
        }

        async fn restart(self) -> (Self, Arc<crate::ManagedModelDownloads>) {
            let Self {
                fixture,
                shown,
                catalog,
                model_id,
                target,
                draft,
                weights,
            } = self;
            let fixture = fixture.restart(catalog.clone()).await;
            fixture.apply(shown.clone()).await;
            let restarted = Self {
                fixture,
                shown,
                catalog,
                model_id,
                target,
                draft,
                weights,
            };
            let downloads = restarted.services().await;
            downloads.resume_requested_downloads().await;
            (restarted, downloads)
        }

        fn queue(&self) -> Vec<seismic_io::OwnedRecord> {
            let store = crate::store_fs::model_store(&self.fixture.store).unwrap();
            ["owner/Model-GGUF", "owner/Model-DFlash-GGUF"]
                .into_iter()
                .map(|repository| store.lock_owned(&crate::store_fs::repository_record(repository)).unwrap())
                .collect()
        }
    }

    struct PartAcquisition {
        target: ModelPackage,
        draft: ModelPackage,
    }

    impl crate::ModelAcquisition for PartAcquisition {
        fn bundle(
            &self,
            _model_id: ModelId,
            part: Option<magnitude_service_contracts::models::LocalModelPart>,
        ) -> futures_util::future::BoxFuture<'_, Result<Option<ServableModelBundle>, InventoryError>>
        {
            let package = match part {
                Some(magnitude_service_contracts::models::LocalModelPart::Projector) => {
                    self.target.clone()
                }
                _ => self.draft.clone(),
            };
            Box::pin(async move {
                Ok(Some(ServableModelBundle::Standalone {
                    package,
                    vision: VisionChoice::Auto,
                }))
            })
        }
    }

    fn queued(state: &magnitude_service_contracts::models::ModelDownloadState) -> bool {
        use magnitude_service_contracts::models::ModelDownloadState;
        matches!(state, ModelDownloadState::Pending { .. } | ModelDownloadState::Downloading { .. })
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_queued_drafter_download_resumes_after_a_restart() {
        use magnitude_service_contracts::models::{
            LocalModelPart, ModelDownloads as _, StartModelDownloadRequest,
        };

        let found = FoundTarget::new().await;
        let _queue = found.queue();
        let model_id = local_id(&found.weights);
        let downloads = found.services().await;
        let started = downloads
            .start(StartModelDownloadRequest {
                model_id: model_id.clone(),
                part: Some(LocalModelPart::Drafter),
            })
            .await
            .unwrap()
            .download;
        assert!(started.is_some_and(|download| queued(&download.state)));
        drop(downloads);

        let (found, downloads) = found.restart().await;
        let listed = downloads.list().await.unwrap().downloads;
        assert!(
            matches!(listed.as_slice(), [download]
                if download.bundle == ServableModelBundle::Standalone { package: found.draft.clone(), vision: VisionChoice::Auto }
                    && download.for_model == model_id
                    && queued(&download.state)),
            "the drafter is downloading again: {listed:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_queued_projector_installation_resumes_after_a_restart() {
        use magnitude_service_contracts::models::{
            LocalModelPart, ModelDownloads as _, StartModelDownloadRequest,
        };

        let found = FoundTarget::new().await;
        let _queue = found.queue();
        let downloads = found.services().await;
        let started = downloads
            .start(StartModelDownloadRequest {
                model_id: found.model_id.clone(),
                part: Some(LocalModelPart::Projector),
            })
            .await
            .unwrap()
            .download;
        assert!(started.is_some_and(|download| queued(&download.state)));
        drop(downloads);

        let (found, downloads) = found.restart().await;
        let listed = downloads.list().await.unwrap().downloads;
        assert!(
            matches!(listed.as_slice(), [download]
                if download.bundle == ServableModelBundle::Standalone { package: found.target.clone(), vision: VisionChoice::Auto }
                    && download.for_model == found.model_id
                    && queued(&download.state)),
            "only the projector's package is fetched, never the whole model: {listed:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_cancelled_queued_download_does_not_return_after_a_restart() {
        use magnitude_service_contracts::models::{
            LocalModelPart, ModelDownloads as _, StartModelDownloadRequest,
        };

        let found = FoundTarget::new().await;
        let _queue = found.queue();
        let downloads = found.services().await;
        let pulled = downloads
            .start(StartModelDownloadRequest {
                model_id: local_id(&found.weights),
                part: Some(LocalModelPart::Drafter),
            })
            .await
            .unwrap()
            .download
            .unwrap();
        downloads
            .start(StartModelDownloadRequest {
                model_id: found.model_id.clone(),
                part: Some(LocalModelPart::Projector),
            })
            .await
            .unwrap();
        downloads.cancel(&pulled.id).await.unwrap();
        drop(downloads);

        let (found, downloads) = found.restart().await;
        let listed = downloads.list().await.unwrap().downloads;
        assert!(
            matches!(listed.as_slice(), [download]
                if download.for_model == found.model_id && queued(&download.state)),
            "only the projector, which was not cancelled, is downloading again: {listed:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_removed_found_target_resumes_nothing_after_a_restart() {
        use magnitude_service_contracts::models::{
            LocalModelPart, ModelDownloads as _, StartModelDownloadRequest,
        };

        let found = FoundTarget::new().await;
        let _queue = found.queue();
        let downloads = found.services().await;
        let started = downloads
            .start(StartModelDownloadRequest {
                model_id: found.model_id.clone(),
                part: Some(LocalModelPart::Projector),
            })
            .await
            .unwrap()
            .download
            .unwrap();
        downloads.cancel(&started.id).await.unwrap();
        drop(downloads);

        let (_found, downloads) = found.restart().await;
        assert!(downloads.list().await.unwrap().downloads.is_empty());
    }

    struct WaitingOptimizer {
        waiting: Arc<std::sync::atomic::AtomicBool>,
        stopped: Arc<std::sync::atomic::AtomicBool>,
    }

    struct SetOnDrop(Arc<std::sync::atomic::AtomicBool>);

    impl Drop for SetOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    impl magnitude_service_contracts::models::ModelOptimizer for WaitingOptimizer {
        fn optimize_model(
            &self,
            _model_id: ModelId,
            progress: Box<dyn Fn(magnitude_service_contracts::models::ModelOptimizationProgress) + Send + Sync>,
        ) -> futures_util::future::BoxFuture<'static, ()> {
            let waiting = Arc::clone(&self.waiting);
            let stopped = SetOnDrop(Arc::clone(&self.stopped));
            Box::pin(async move {
                let _stopped = stopped;
                progress(magnitude_service_contracts::models::ModelOptimizationProgress::waiting(None));
                waiting.store(true, Ordering::SeqCst);
                std::future::pending::<()>().await;
            })
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_optimization_waiting_for_the_device_reads_waiting_and_ends_with_removal() {
        use magnitude_service_contracts::models::{
            InstalledModelPackages as _, ModelDownloadState, ModelDownloads as _,
            ModelOptimizationProgress, StartModelDownloadRequest,
        };

        let fixture = Fixture::new().await;
        let cache = fixture.root.join("hf");
        let commit = "a".repeat(40);
        let bytes = model_bytes("model");
        publish_hf_cache(
            &cache,
            "owner/Model-GGUF",
            &commit,
            &[("Model-Q4_K_M.gguf", bytes.clone())],
        );
        let shown = roots(vec![root(ModelRootKind::HuggingFaceCache, &cache)]);
        fixture.apply(shown.clone()).await;
        let found = fixture.inventory().list_installed().await.unwrap().packages[0]
            .package
            .clone();
        let found_id = ModelId::hugging_face(
            &HuggingFaceRepositoryId::new("owner/Model-GGUF").unwrap(),
            &HuggingFaceArtifactSelector::new("Model-Q4_K_M.gguf").unwrap(),
        );
        let catalog = vec![catalog_definition(found.clone())];
        let model_id = explore_id(&catalog[0]);
        let (endpoint, _requests) = serve_files(vec![(
            "owner/Model-GGUF",
            commit,
            vec![("Model-Q4_K_M.gguf", bytes)],
        )]);
        let fixture = fixture.restart_with_hub(endpoint, catalog.clone()).await;
        fixture
            .apply(LocalModelsConfiguration {
                hidden: vec![found_id],
                ..shown
            })
            .await;

        let downloads = Arc::new(
            crate::ManagedModelDownloads::open(fixture.resolver.inventory.clone())
                .await
                .unwrap(),
        );
        downloads.set_model_acquisition(Arc::new(PartAcquisition {
            target: found.clone(),
            draft: found,
        }));
        let waiting = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        downloads.set_optimizer(Arc::new(WaitingOptimizer {
            waiting: Arc::clone(&waiting),
            stopped: Arc::clone(&stopped),
        }));
        let started = downloads
            .start(StartModelDownloadRequest {
                model_id: model_id.clone(),
                part: None,
            })
            .await
            .unwrap()
            .download
            .expect("the download is admitted");
        for _ in 0..200 {
            if waiting.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(waiting.load(Ordering::SeqCst), "the download completes and its optimization waits");
        let listed = downloads.list().await.unwrap().downloads;
        assert!(
            matches!(listed.as_slice(), [download]
                if download.state == ModelDownloadState::Optimizing {
                    progress: ModelOptimizationProgress::waiting(None),
                }),
            "the optimization waits for the device: {listed:?}"
        );
        assert!(!stopped.load(Ordering::SeqCst));

        downloads.cancel(&started.id).await.unwrap();
        for _ in 0..50 {
            if stopped.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(stopped.load(Ordering::SeqCst), "cancelling stops the waiting optimization");
    }

    #[tokio::test]
    async fn hidden_models_are_listed_separately() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("kept.gguf"), "kept");
        write_model(&folder.join("hidden.gguf"), "hidden");
        let hidden = local_id(&folder.join("hidden.gguf"));

        let listed = fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &folder)],
                hidden: vec![hidden.clone()],
                ..LocalModelsConfiguration::default()
            })
            .await;

        assert_eq!(
            ids(&listed.models),
            [local_id(&folder.join("kept.gguf")).to_string()]
        );
        assert_eq!(ids(&listed.hidden), [hidden.to_string()]);
        assert!(fixture.resolver.is_model_hidden(&hidden));
        assert!(!fixture.resolver.is_model_hidden(&local_id(&folder.join("kept.gguf"))));
    }

    /// Only a `local:` ID's hash names the model: a hidden entry and a drafter choice stored under
    /// an older label still apply, and the model is listed under its current label.
    #[tokio::test]
    async fn entries_stored_with_an_older_label_still_apply() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("hidden.gguf"), "hidden");
        write_mtp_model(&folder.join("heads.gguf"), "heads");
        let hidden = local_id(&folder.join("hidden.gguf"));
        let heads = local_id(&folder.join("heads.gguf"));
        let (stale_hidden, stale_heads) = (
            relabeled(&hidden, "an-older-label"),
            relabeled(&heads, "another-older-label"),
        );
        assert_ne!(stale_hidden.as_str(), hidden.as_str());

        let listed = fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &folder)],
                hidden: vec![stale_hidden],
                drafters: vec![DrafterAttachment {
                    model_id: stale_heads,
                    drafter: DrafterChoice::None,
                }],
                ..LocalModelsConfiguration::default()
            })
            .await;

        assert_eq!(ids(&listed.hidden), [hidden.to_string()]);
        assert_eq!(ids(&listed.models), [heads.to_string()]);
        assert_eq!(listed.models[0].drafter, None);
        assert!(!listed.models[0].drafter_pending, "the stored choice turns it off");
        assert!(matches!(
            fixture.resolver.serving_configuration(&heads).unwrap().bundle,
            ServableModelBundle::Standalone { .. }
        ));
    }

    #[tokio::test]
    async fn unreadable_ggufs_are_listed_as_unsupported() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("broken.gguf"), b"GGUF but not really").unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert!(listed.models.is_empty());
        assert_eq!(listed.unsupported.len(), 1);
        assert_eq!(listed.unsupported[0].path, folder.join("broken.gguf"));
        assert_eq!(
            listed.unsupported[0].reasons,
            [UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)]
        );
        assert_eq!(
            listed.unsupported[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::Folder {
                    path: folder.clone()
                }
            }
        );
    }

    /// A model of a family the engine withholds from serving, found outside the catalog (so no
    /// catalog support check sees it), is refused as unsupported with the family's reason.
    #[tokio::test]
    async fn a_found_model_of_a_withheld_family_is_refused_with_its_reason() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        fs::create_dir_all(&folder).unwrap();
        crate::test_gguf::write_gguf(
            &folder.join("DeepSeek-V4.1-Flash-Q4_K_M.gguf"),
            &[
                ("general.architecture", Meta::Str("deepseek41")),
                ("general.name", Meta::Str("DeepSeek V4.1 Flash")),
            ],
            &["token_embd.weight", "blk.0.attn_q.weight"],
        );

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert_eq!(listed.models.len(), 1);
        let model_id = &listed.models[0].model_id;
        let Err(InventoryError::ModelUnsupported { message, reasons }) =
            fixture.resolver.serving_configuration(model_id)
        else {
            panic!("a withheld family's model is refused as unsupported");
        };
        assert_eq!(message, crate::test_gguf::DEEPSEEK41_WITHHELD);
        assert_eq!(
            reasons,
            [UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                architecture: "deepseek41".to_owned(),
            })]
        );
    }

    #[tokio::test]
    async fn a_truncated_gguf_with_a_whole_header_is_unreadable() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        fs::create_dir_all(&folder).unwrap();
        let whole = model_bytes("Whole");
        fs::write(folder.join("whole.gguf"), &whole).unwrap();
        fs::write(folder.join("truncated.gguf"), &whole[..whole.len() - 1]).unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert_eq!(
            ids(&listed.models),
            [local_id(&folder.join("whole.gguf")).to_string()]
        );
        assert_eq!(listed.unsupported.len(), 1);
        assert_eq!(listed.unsupported[0].path, folder.join("truncated.gguf"));
        assert_eq!(
            listed.unsupported[0].reasons,
            [UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)]
        );
    }

    /// A subfolder Magnitude can't read hides nothing else in its folder: the folder's models, and
    /// its can't-read file, stay listed, and the subfolder is listed as can't read by its path in
    /// the folder until it becomes readable.
    #[tokio::test]
    async fn an_unreadable_subfolder_is_listed_as_unreadable_beside_the_rest_of_its_folder() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("nested/kept.gguf"), "kept");
        fs::write(folder.join("broken.gguf"), b"GGUF but not really").unwrap();
        write_model(&folder.join("locked/inside.gguf"), "inside");
        let Some(locked) = crate::test_gguf::LockedDirectory::lock(&folder.join("locked")) else {
            return;
        };
        let Some(_empty) = crate::test_gguf::LockedDirectory::lock(&folder.join("empty-locked"))
        else {
            return;
        };

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;

        assert_eq!(
            ids(&listed.models),
            [local_id(&folder.join("nested/kept.gguf")).to_string()]
        );
        let unsupported = listed
            .unsupported
            .iter()
            .map(|model| (model.display_name.as_str(), model.path.clone()))
            .collect::<Vec<_>>();
        assert_eq!(
            unsupported,
            [
                ("broken", folder.join("broken.gguf")),
                ("empty-locked", folder.join("empty-locked")),
                ("locked", folder.join("locked")),
            ]
        );
        for model in &listed.unsupported {
            assert_eq!(
                model.reasons,
                [UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)]
            );
            assert_eq!(
                model.origin,
                LocalModelOrigin::Found {
                    source: FoundSource::Folder {
                        path: folder.clone()
                    }
                }
            );
        }

        drop(locked);
        fixture
            .inventory()
            .rescan_model_roots(BTreeSet::from([folder.clone()]))
            .await
            .unwrap();
        let listed = fixture.local.list_local().await.unwrap();
        assert_eq!(listed.models.len(), 2);
        assert_eq!(
            listed
                .unsupported
                .iter()
                .map(|model| model.display_name.as_str())
                .collect::<Vec<_>>(),
            ["broken", "empty-locked"]
        );
    }

    #[tokio::test]
    async fn an_unreadable_location_does_not_hide_the_others() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("model.gguf"), "model");
        let file_as_root = fixture.root.join("not-a-directory");
        fs::write(&file_as_root, b"file").unwrap();
        let ollama = fixture.root.join("ollama");
        fs::create_dir_all(ollama.join("manifests/registry.ollama.ai/library/m")).unwrap();
        fs::write(
            ollama.join("manifests/registry.ollama.ai/library/m/latest"),
            b"not json",
        )
        .unwrap();

        let listed = fixture
            .apply(roots(vec![
                root(ModelRootKind::Folder, &folder),
                root(ModelRootKind::LmStudio, &file_as_root),
                root(ModelRootKind::Ollama, &ollama),
                root(ModelRootKind::LlamaCpp, &fixture.root.join("missing")),
            ]))
            .await;

        assert_eq!(listed.models.len(), 1);
    }

    /// A single GGUF file listed as a location is a found model in its folder, served in place:
    /// only that file, never the folder's other models. Removing it is unsupported, and dropping
    /// the location forgets it without touching the file.
    #[tokio::test]
    async fn a_file_listed_as_a_location_is_found_in_place_and_never_deleted() {
        let fixture = Fixture::new().await;
        let elsewhere = fixture.root.join("Downloads");
        let file = elsewhere.join("listed.gguf");
        write_model(&file, "listed");
        write_model(&elsewhere.join("unrelated.gguf"), "unrelated");
        let id = local_id(&file);

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &file)]))
            .await;
        assert_eq!(ids(&listed.models), [id.to_string()]);
        assert_eq!(
            listed.models[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::Folder {
                    path: elsewhere.clone()
                }
            }
        );
        assert_eq!(listed.models[0].files[0].path, file);
        assert!(matches!(
            listed.models[0].state,
            LocalModelState::Ready { .. }
        ));
        assert!(matches!(
            fixture.local.remove_local(&id).await,
            Err(InventoryError::Unsupported(_))
        ));

        let forgotten = fixture.apply(LocalModelsConfiguration::default()).await;
        assert!(forgotten.models.is_empty());
        assert!(file.exists(), "forgetting a listed file never touches it");
    }

    /// A listed file that is a split model's first shard brings its sibling shards from its
    /// folder; a later shard listed on its own is no model.
    #[tokio::test]
    async fn a_listed_first_shard_brings_its_sibling_shards() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("Downloads");
        let shards = [
            folder.join("Split-Q4_K_M-00001-of-00002.gguf"),
            folder.join("Split-Q4_K_M-00002-of-00002.gguf"),
        ];
        crate::test_gguf::write_gguf(
            &shards[0],
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("Split")),
                ("split.count", Meta::U32(2)),
                ("split.no", Meta::U32(0)),
            ],
            &["token_embd.weight"],
        );
        crate::test_gguf::write_gguf(
            &shards[1],
            &[
                ("general.architecture", Meta::Str("llama")),
                ("split.count", Meta::U32(2)),
                ("split.no", Meta::U32(1)),
            ],
            &["blk.0.attn_q.weight"],
        );
        let header = crate::gguf::inspect(&shards[0]).unwrap();
        let id = crate::gguf::local_model_id(
            &crate::gguf::local_model_digest_of(&shards).unwrap(),
            header.name.as_deref(),
            header.architecture.as_deref(),
            header.file_type.as_deref(),
        )
        .unwrap();

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &shards[0])]))
            .await;
        assert_eq!(ids(&listed.models), [id.to_string()], "{listed:#?}");
        assert_eq!(
            listed.models[0]
                .files
                .iter()
                .map(|file| file.path.clone())
                .collect::<Vec<_>>(),
            shards
        );

        let later = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &shards[1])]))
            .await;
        assert!(later.models.is_empty(), "{later:#?}");
    }

    /// A listed file and a copy of it found in LM Studio share their `local:` ID: one model with
    /// two locations, represented by LM Studio's copy, and kept by the listed file under the same
    /// ID when the found copy disappears.
    #[tokio::test]
    async fn a_listed_file_and_a_found_copy_of_it_are_one_model_kept_by_either() {
        let fixture = Fixture::new().await;
        let lm_studio = fixture.root.join("lmstudio");
        let found = lm_studio.join("lmstudio-community/Shared-GGUF/Shared-Q4_K_M.gguf");
        write_model(&found, "shared");
        let copy = fixture.root.join("Downloads/Shared-copy.gguf");
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::copy(&found, &copy).unwrap();
        let copy_id = local_id(&copy);
        assert_eq!(copy_id, local_id(&found));
        let configuration = roots(vec![
            root(ModelRootKind::LmStudio, &lm_studio),
            root(ModelRootKind::Folder, &copy),
        ]);

        let listed = fixture.apply(configuration).await;
        assert_eq!(
            ids(&listed.models),
            [copy_id.to_string()],
            "the same bytes outside the Hugging Face cache are one model"
        );
        assert_eq!(
            listed.models[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::LmStudio
            }
        );
        assert_eq!(listed.models[0].files[0].path, found);

        fs::remove_file(&found).unwrap();
        let after = fixture.local.refresh_local().await.unwrap();
        assert_eq!(
            ids(&after.models),
            [copy_id.to_string()],
            "the listed copy keeps the model when the found file disappears"
        );
        assert_eq!(
            after.models[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::Folder {
                    path: copy.parent().unwrap().to_path_buf()
                }
            }
        );
        assert_eq!(after.models[0].files[0].path, copy);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_listed_link_is_served_through_its_link_wherever_it_points() {
        let fixture = Fixture::new().await;
        let hub = fixture.root.join("hf/hub");
        let snapshot = publish_shared_hf_cache(
            &hub,
            "owner/Linked-GGUF",
            &"d".repeat(40),
            &[("Linked-Q4_K_M.gguf", model_bytes("linked"))],
        );
        let link = fixture.root.join("Downloads/linked.gguf");
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(snapshot.join("Linked-Q4_K_M.gguf"), &link).unwrap();
        let id = local_id(&link);

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &link)]))
            .await;

        assert_eq!(ids(&listed.models), [id.to_string()]);
        assert!(matches!(
            listed.models[0].state,
            LocalModelState::Ready { .. }
        ));
        assert_eq!(listed.models[0].files[0].path, link);
        let inventory = fixture.inventory();
        let model = inventory
            .list()
            .await
            .unwrap()
            .into_iter()
            .find(|model| {
                matches!(
                    model.location,
                    ModelLocation::External {
                        origin: ExternalOrigin::Folder,
                        ..
                    }
                )
            })
            .expect("the listed link is published");
        let resolved = inventory.resolve_ready(&model.id).await.unwrap();
        assert_eq!(resolved.components[0].path, link);
    }

    /// A remover as the residency's: it lets go of the resolutions it keeps of the packages (the
    /// configurations the server cached, which outlive a load), then removes them.
    struct CachingRemover {
        store: Arc<ManagedModelStore>,
        cached: std::sync::Mutex<Vec<magnitude_service_contracts::models::ResolvedServableModelBundle>>,
    }

    impl PackageRemover for CachingRemover {
        fn remove_packages(
            &self,
            package_ids: Vec<ModelPackageId>,
            _loaded: magnitude_service_contracts::models::LoadedPackages,
        ) -> futures_util::future::BoxFuture<'_, Result<u64, InventoryError>> {
            use magnitude_service_contracts::models::InstalledModelPackages as _;
            Box::pin(async move {
                self.cached.lock().unwrap().clear();
                self.store.remove_installed_packages(&package_ids, Box::pin(async { Ok(()) })).await
            })
        }
    }

    /// Removing an added model's files goes through the residency's remover, which lets go of the
    /// configuration it cached of the model before removing: the model's own resolution, kept
    /// after its last load, never refuses its removal.
    #[tokio::test]
    async fn removing_an_added_model_lets_go_of_its_cached_resolution_first() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;

        let fixture = Fixture::new().await;
        let (repository, commit) = ("owner/Added-GGUF", "c".repeat(40));
        publish_managed(&fixture.store, repository, &commit, &[("Added-Q4_K_M.gguf", model_bytes("added"))]);
        let id: ModelId = "hf:owner/Added-GGUF/Added-Q4_K_M.gguf".parse().unwrap();
        let remover = Arc::new(CachingRemover {
            store: fixture.resolver.inventory.clone(),
            cached: std::sync::Mutex::new(Vec::new()),
        });
        let downloads = Arc::new(
            crate::ManagedModelDownloads::open(fixture.resolver.inventory.clone())
                .await
                .unwrap(),
        );
        let local = ManagedLocalModels::new(fixture.resolver.clone(), downloads, remover.clone());
        local
            .configure(LocalModelsConfiguration {
                added: vec![added(repository, "Added-Q4_K_M.gguf", &commit)],
                ..LocalModelsConfiguration::default()
            })
            .await
            .unwrap();
        local.refresh_local().await.unwrap();
        let configuration = fixture.resolver.custom_serving_configuration(&id).unwrap();
        let resolved = fixture
            .inventory()
            .resolve_bundle(installed_bundle_input(&configuration.bundle))
            .await
            .unwrap();
        remover.cached.lock().unwrap().push(resolved);
        let removal = local.remove_local(&id).await.unwrap();
        assert!(removal.removed && removal.freed_bytes > 0, "{removal:?}");
        assert!(remover.cached.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn added_models_survive_rescans_pair_declared_projectors_and_remove_only_their_copy() {
        let fixture = Fixture::new().await;
        let commit = "c".repeat(40);
        let repository = "owner/Added-GGUF";
        let bytes = model_bytes("added");
        let projector = |name: &str| {
            gguf_bytes(
                &[
                    ("general.architecture", Meta::Str("clip")),
                    ("general.name", Meta::Str(name)),
                ],
                &["v.patch_embd.weight"],
            )
        };
        publish_managed(
            &fixture.store,
            repository,
            &commit,
            &[
                ("Added-Q4_K_M.gguf", bytes.clone()),
                ("mmproj-F16.gguf", projector("f16")),
                ("mmproj-Q8_0.gguf", projector("q8")),
            ],
        );
        let cache = fixture.root.join("hf");
        let id: ModelId = "hf:owner/Added-GGUF/Added-Q4_K_M.gguf".parse().unwrap();
        let configuration = LocalModelsConfiguration {
            roots: vec![root(ModelRootKind::HuggingFaceCache, &cache)],
            added: vec![AddedModel {
                projector: Some("mmproj-Q8_0.gguf".to_owned()),
                ..added(repository, "Added-Q4_K_M.gguf", &commit)
            }],
            ..LocalModelsConfiguration::default()
        };

        let listed = fixture.apply(configuration).await;
        let rescanned = fixture.local.refresh_local().await.unwrap();
        assert_eq!(
            listed,
            LocalModelsResponse {
                revision: listed.revision,
                ..rescanned.clone()
            }
        );
        assert_eq!(ids(&rescanned.models), [id.to_string()]);
        let added = &rescanned.models[0];
        assert!(matches!(added.origin, LocalModelOrigin::Added { .. }));
        assert_eq!(
            added
                .projector
                .as_ref()
                .and_then(|file| file.path.file_name())
                .and_then(|name| name.to_str()),
            Some("mmproj-Q8_0.gguf")
        );

        // The same bytes also sit in the user's Hugging Face cache.
        let external =
            publish_hf_cache(&cache, repository, &commit, &[("Added-Q4_K_M.gguf", bytes)]);
        fixture.local.refresh_local().await.unwrap();
        let removal = fixture.local.remove_local(&id).await.unwrap();
        assert!(removal.removed);
        assert!(removal.freed_bytes > 0);
        assert!(external.join("Added-Q4_K_M.gguf").exists());
        let after = fixture.local.refresh_local().await.unwrap();
        assert_eq!(ids(&after.models), [id.to_string()]);
        assert!(
            matches!(after.models[0].origin, LocalModelOrigin::Added { .. }),
            "the configuration still adds it while ACN keeps it"
        );
        assert!(after.models[0].files[0].path.starts_with(&cache));
    }

    /// QA (mac-m4, round 3c): importing a file byte-identical to an added model said it was that
    /// model, yet listed a second entry under the file's own `local:` ID. Adding a version previews its
    /// headers first, and the preview's header-only files were inspected through the cache keyed
    /// by content, so the downloaded file with the same SHA-256 took the preview's content sample
    /// (read from zeros) and a `local:` digest no copy of its bytes has. A downloaded added model's
    /// content digest is its own bytes', the one a copy of it has (which is a model of its own,
    /// listed under its `local:` ID beside the added model's `hf:` ID).
    #[tokio::test]
    async fn a_previewed_then_downloaded_model_has_its_own_bytes_digest() {
        let commit = "c".repeat(40);
        let repository = "owner/Added-GGUF";
        let mut bytes = model_bytes("previewed");
        let length = bytes.len();
        for (index, byte) in bytes[length - 32..].iter_mut().enumerate() {
            *byte = index as u8 + 1;
        }
        let (endpoint, _) = serve_files(vec![(
            repository,
            commit.clone(),
            vec![("Added-Q4_K_M.gguf", bytes.clone())],
        )]);
        let fixture = Fixture::with_hub(endpoint).await;
        let snapshot = crate::refresh_hugging_face_repository(
            &fixture.resolver.inventory,
            magnitude_service_contracts::HuggingFaceRepositoryRequest {
                repository: repository.to_owned(),
                revision: commit.clone(),
            },
        )
        .await
        .unwrap();
        fixture
            .inventory()
            .hugging_face_package(
                &magnitude_service_contracts::ModelPreviewSource {
                    repository: repository.to_owned(),
                    revision: commit.clone(),
                    shards: vec![PathBuf::from("Added-Q4_K_M.gguf")],
                    additional_components: Vec::new(),
                },
                &snapshot,
            )
            .await
            .unwrap();

        publish_managed(
            &fixture.store,
            repository,
            &commit,
            &[("Added-Q4_K_M.gguf", bytes.clone())],
        );
        let copy = fixture.root.join("Downloads/Added-copy.gguf");
        fs::create_dir_all(copy.parent().unwrap()).unwrap();
        fs::write(&copy, &bytes).unwrap();
        let added_id: ModelId = "hf:owner/Added-GGUF/Added-Q4_K_M.gguf".parse().unwrap();
        let listed = fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &copy)],
                added: vec![added(repository, "Added-Q4_K_M.gguf", &commit)],
                ..LocalModelsConfiguration::default()
            })
            .await;
        assert_eq!(
            ids(&listed.models),
            [added_id.to_string(), local_id(&copy).to_string()],
            "{listed:#?}"
        );
        let copy_digest = crate::gguf::local_model_digest_of(&[&copy]).unwrap();
        let records = fixture.inventory().installed_packages.read().unwrap();
        let digests = records
            .records
            .values()
            .filter(|record| record.installed.origin == ModelPackageInstallationOrigin::Magnitude)
            .map(|record| {
                record
                    .primary
                    .as_ref()
                    .and_then(|evidence| evidence.local_digest.clone())
            })
            .collect::<Vec<_>>();
        assert!(!digests.is_empty());
        assert!(
            digests.iter().all(|digest| digest.as_ref() == Some(&copy_digest)),
            "{digests:?}"
        );
    }

    /// The same bytes as an added model in Ollama or the llama.cpp cache are a found model of their
    /// own, under their `local:` ID. Removing the added model deletes only Magnitude's copy; once
    /// ACN drops it from the configuration, the found model stays listed and is not hidden.
    #[tokio::test]
    async fn removing_an_added_model_keeps_its_copy_in_ollama_or_llama_cpp_as_a_found_model() {
        let commit = "c".repeat(40);
        let repository = "owner/Added-GGUF";
        let added_id: ModelId = "hf:owner/Added-GGUF/Added-Q4_K_M.gguf".parse().unwrap();
        for source in [FoundSource::LlamaCpp, FoundSource::Ollama] {
            let fixture = Fixture::new().await;
            let bytes = model_bytes("added and found");
            let snapshot = publish_managed(
                &fixture.store,
                repository,
                &commit,
                &[("Added-Q4_K_M.gguf", bytes.clone())],
            );
            let location = fixture.root.join("location");
            let (kind, found_id, external) = match &source {
                FoundSource::LlamaCpp => {
                    fs::create_dir_all(&location).unwrap();
                    let file = location.join("owner_Added-GGUF_Added-Q4_K_M.gguf");
                    fs::write(&file, &bytes).unwrap();
                    (ModelRootKind::LlamaCpp, local_id(&file), file)
                }
                FoundSource::Ollama => {
                    write_ollama(
                        &location,
                        "registry.ollama.ai",
                        "library",
                        "added",
                        "latest",
                        &[("application/vnd.ollama.image.model", &bytes)],
                    );
                    let file = location
                        .join("blobs")
                        .join(format!("sha256-{}", sha256(&bytes)));
                    (ModelRootKind::Ollama, local_id(&file), file)
                }
                _ => unreachable!(),
            };
            let shown = roots(vec![root(kind, &location)]);
            let declared = LocalModelsConfiguration {
                added: vec![added(repository, "Added-Q4_K_M.gguf", &commit)],
                ..shown.clone()
            };
            let listed = fixture.apply(declared).await;
            assert_eq!(
                ids(&listed.models),
                [added_id.to_string(), found_id.to_string()],
                "{source:?}"
            );
            assert!(matches!(listed.models[0].origin, LocalModelOrigin::Added { .. }));

            let removal = fixture.local.remove_local(&added_id).await.unwrap();
            assert!(removal.removed, "{source:?}");
            let listed = fixture.apply(shown).await;
            assert!(
                !snapshot.join("Added-Q4_K_M.gguf").exists(),
                "Magnitude's copy is gone ({source:?})"
            );
            assert!(external.exists(), "the other location's file stays ({source:?})");
            assert_eq!(ids(&listed.models), [found_id.to_string()], "{source:?}");
            assert_eq!(
                listed.models[0].origin,
                LocalModelOrigin::Found { source: source.clone() }
            );
            assert!(listed.hidden.is_empty(), "{source:?}");
        }
    }

    #[tokio::test]
    async fn inspected_presentation_survives_pending_restart_and_installation() {
        let fixture = Fixture::new().await;
        let commit = "c".repeat(40);
        let repository = "HauhauCS/Qwen3.6-35B-A3B-Uncensored-GGUF";
        let path = "Qwen3.6-35B-A3B-Q4_K_P.gguf";
        let id: ModelId = format!("hf:{repository}/{path}").parse().unwrap();
        let presentation = crate::CachedModelPresentation {
            display_name: "Qwen3.6 35B A3B Uncensored".to_owned(),
            variant_label: "Q4_K_P".to_owned(),
            variant_of: Some("hf:unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf".parse().unwrap()),
            license: Some("apache-2.0".to_owned()),
        };
        fixture.inventory().derived_cache().write_model_presentation(&id, &commit, &presentation);
        let configuration = LocalModelsConfiguration {
            added: vec![added(repository, path, &commit)],
            ..LocalModelsConfiguration::default()
        };
        let assert_presentation = |model: &LocalModel| {
            assert_eq!(model.display_name, presentation.display_name);
            assert_eq!(model.variant_label.as_deref(), Some(presentation.variant_label.as_str()));
            assert_eq!(model.variant_of, presentation.variant_of);
            assert_eq!(model.license, presentation.license);
            assert_eq!(model.origin, LocalModelOrigin::Added {
                repository: HuggingFaceRepositoryId::new(repository).unwrap(),
                commit: commit.clone(),
            });
        };
        let pending = fixture.apply(configuration.clone()).await;
        assert_presentation(&pending.models[0]);
        assert_eq!(pending.models[0].state, LocalModelState::NotInstalled);

        let fixture = fixture.restart(Vec::new()).await;
        let pending = fixture.apply(configuration.clone()).await;
        assert_presentation(&pending.models[0]);
        assert_eq!(pending.models[0].state, LocalModelState::NotInstalled);

        publish_managed(&fixture.store, repository, &commit, &[(path, model_bytes("different GGUF header name"))]);
        let installed = fixture.local.refresh_local().await.unwrap();
        assert_presentation(&installed.models[0]);
        assert!(matches!(installed.models[0].state, LocalModelState::Ready { .. }));

        let different_commit = fixture.apply(LocalModelsConfiguration {
            added: vec![added(repository, path, &"d".repeat(40))],
            ..LocalModelsConfiguration::default()
        }).await;
        assert_eq!(different_commit.models[0].variant_of, None, "a different commit cannot borrow the inspected family's identity");
    }

    #[tokio::test]
    async fn an_added_model_is_listed_not_installed_until_its_download_lands() {
        let fixture = Fixture::new().await;
        let commit = "c".repeat(40);
        let repository = "owner/Pending-GGUF";
        let id: ModelId = "hf:owner/Pending-GGUF/Pending-Q4_K_M.gguf".parse().unwrap();
        let drafter = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("owner/Pending-DFlash-GGUF").unwrap(),
            commit: "d".repeat(40),
            path: "dflash.gguf".to_owned(),
        };
        let configuration = LocalModelsConfiguration {
            added: vec![added(repository, "Pending-Q4_K_M.gguf", &commit)],
            drafters: vec![DrafterAttachment {
                model_id: id.clone(),
                drafter: DrafterChoice::Reference {
                    reference: drafter.clone(),
                },
            }],
            ..LocalModelsConfiguration::default()
        };

        let pending = fixture.apply(configuration).await;
        assert_eq!(ids(&pending.models), [id.to_string()]);
        let model = &pending.models[0];
        assert_eq!(model.state, LocalModelState::NotInstalled);
        assert_eq!(model.display_name, "Pending");
        assert_eq!(model.variant_label.as_deref(), Some("Q4_K_M"));
        assert_eq!(
            model.drafter, None,
            "the engine's verdict on a chosen drafter file waits for the model's files"
        );
        assert!(model.drafter_pending);
        assert!(
            fixture
                .local
                .resolver
                .custom_serving_configuration(&id)
                .is_err()
        );

        publish_managed(
            &fixture.store,
            repository,
            &commit,
            &[("Pending-Q4_K_M.gguf", model_bytes("pending"))],
        );
        let landed = fixture.local.refresh_local().await.unwrap();
        assert_eq!(ids(&landed.models), [id.to_string()]);
        assert!(matches!(
            landed.models[0].state,
            LocalModelState::Ready { .. }
        ));
    }

    #[tokio::test]
    async fn a_rescan_that_finds_nothing_new_keeps_the_catalog_revision() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("model.gguf"), "model");
        fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;
        let before = fixture.local.resolver.local_revision().unwrap();
        fixture.local.refresh_local().await.unwrap();
        fixture.local.refresh_local().await.unwrap();
        assert_eq!(fixture.local.resolver.local_revision().unwrap(), before);

        write_model(&folder.join("other.gguf"), "other");
        fixture.local.refresh_local().await.unwrap();
        assert!(fixture.local.resolver.local_revision().unwrap() > before);
    }

    #[tokio::test]
    async fn external_files_are_never_deleted() {
        let fixture = Fixture::new().await;
        let cache = fixture.root.join("hf");
        let snapshot = publish_hf_cache(
            &cache,
            "owner/Found-GGUF",
            &"d".repeat(40),
            &[("found.gguf", model_bytes("found"))],
        );
        let folder = fixture.root.join("models");
        write_model(&folder.join("folder.gguf"), "folder");
        let listed = fixture
            .apply(roots(vec![
                root(ModelRootKind::HuggingFaceCache, &cache),
                root(ModelRootKind::Folder, &folder),
            ]))
            .await;
        assert_eq!(listed.models.len(), 2);

        for model in &listed.models {
            assert!(matches!(
                fixture.local.remove_local(&model.model_id).await,
                Err(InventoryError::Unsupported(_))
            ));
        }
        for entry in fixture.inventory().list().await.unwrap() {
            assert!(
                !fixture
                    .inventory()
                    .plan_delete(&entry.id)
                    .await
                    .unwrap()
                    .supported
            );
        }
        assert!(snapshot.join("found.gguf").exists());
        assert!(folder.join("folder.gguf").exists());
    }

    #[tokio::test]
    async fn a_drafter_downloaded_alone_survives_rescans_and_attaches() {
        let fixture = Fixture::new().await;
        let commit = "e".repeat(40);
        publish_managed(
            &fixture.store,
            "magnitudedev/Model-DFlash-GGUF",
            &commit,
            &[("Model-DFlash-Q8_0.gguf", drafter_bytes("drafter"))],
        );
        let folder = fixture.root.join("models");
        write_model(&folder.join("target.gguf"), "target");
        let target = local_id(&folder.join("target.gguf"));
        let reference = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("magnitudedev/Model-DFlash-GGUF").unwrap(),
            commit,
            path: "Model-DFlash-Q8_0.gguf".to_owned(),
        };
        fixture
            .resolver
            .set_custom_model_enrichment(judges(reference.clone(), SpeculativeMethod::DFlash));
        let configuration = LocalModelsConfiguration {
            roots: vec![root(ModelRootKind::Folder, &folder)],
            drafters: vec![DrafterAttachment {
                model_id: target.clone(),
                drafter: DrafterChoice::Reference {
                    reference: reference.clone(),
                },
            }],
            ..LocalModelsConfiguration::default()
        };

        fixture.apply(configuration).await;
        let listed = fixture.local.refresh_local().await.unwrap();

        assert_eq!(ids(&listed.models), [target.to_string()]);
        assert_eq!(
            listed.models[0].drafter,
            Some(AttachedDrafter {
                reference,
                method: Some(SpeculativeMethod::DFlash),
                state: AttachedDrafterState::Ready,
                update_available: false,
            })
        );
        let configuration = fixture.resolver.serving_configuration(&target).unwrap();
        assert!(matches!(
            configuration.bundle,
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { .. },
                method: SpeculativeMethod::DFlash,
                ..
            }
        ));
    }

    /// A drafter file chosen by reference binds with the method the engine's verdict gives it.
    /// Until the verdict is known the model has no drafter for now (pending) and serves plain,
    /// while the drafter stays in use; a bound verdict attaches it with that method, and a rejected
    /// one shows it rejected and unused.
    #[tokio::test]
    async fn a_chosen_drafter_waits_for_the_engines_verdict_and_binds_as_it_says() {
        let fixture = Fixture::new().await;
        let commit = "e".repeat(40);
        let snapshot = publish_managed(
            &fixture.store,
            "magnitudedev/Model-DFlash-GGUF",
            &commit,
            &[("Model-DFlash-Q8_0.gguf", drafter_bytes("drafter"))],
        );
        let folder = fixture.root.join("models");
        write_model(&folder.join("target.gguf"), "target");
        let target = local_id(&folder.join("target.gguf"));
        let reference = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("magnitudedev/Model-DFlash-GGUF").unwrap(),
            commit,
            path: "Model-DFlash-Q8_0.gguf".to_owned(),
        };
        let model = |listed: &LocalModelsResponse| {
            listed
                .models
                .iter()
                .find(|model| model.model_id == target)
                .cloned()
                .unwrap()
        };

        let listed = fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &folder)],
                drafters: vec![DrafterAttachment {
                    model_id: target.clone(),
                    drafter: DrafterChoice::Reference {
                        reference: reference.clone(),
                    },
                }],
                ..LocalModelsConfiguration::default()
            })
            .await;
        let pending = model(&listed);
        assert_eq!(pending.drafter, None);
        assert!(pending.drafter_pending, "no verdict yet is not no drafter");
        assert_eq!(served_drafter(&fixture, &target), None);
        let kept = fixture.local.prune_drafters().await.unwrap();
        assert!(kept.removed.is_empty(), "the awaited drafter is in use: {kept:?}");
        assert!(snapshot.join("Model-DFlash-Q8_0.gguf").exists());

        fixture
            .resolver
            .set_custom_model_enrichment(judges(reference.clone(), SpeculativeMethod::DSpark));
        let attached = model(&fixture.local.list_local().await.unwrap());
        assert_eq!(
            attached.drafter,
            Some(AttachedDrafter {
                reference: reference.clone(),
                method: Some(SpeculativeMethod::DSpark),
                state: AttachedDrafterState::Ready,
                update_available: false,
            })
        );
        assert!(!attached.drafter_pending);
        assert!(matches!(
            fixture.resolver.serving_configuration(&target).unwrap().bundle,
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { .. },
                method: SpeculativeMethod::DSpark,
                ..
            }
        ));

        let rejection = (
            vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
            "the engine does not bind this drafter".to_owned(),
        );
        fixture.resolver.set_custom_model_enrichment(Arc::new(Judges {
            inner: NoEnrichment,
            chosen: DrafterCandidate {
                verdict: DrafterVerdict::Rejected {
                    reasons: rejection.0.clone(),
                    detail: rejection.1.clone(),
                },
                method: None,
                ..bound(reference.clone(), SpeculativeMethod::DSpark)
            },
        }));
        let rejected = model(&fixture.local.list_local().await.unwrap());
        assert_eq!(
            rejected.drafter,
            Some(AttachedDrafter {
                reference,
                method: None,
                state: AttachedDrafterState::Rejected {
                    reasons: rejection.0,
                    detail: rejection.1,
                },
                update_available: false,
            })
        );
        assert!(!rejected.drafter_pending);
        assert_eq!(served_drafter(&fixture, &target), None);
    }

    /// Knows the bytes of one drafter reference, as the server learns them from its header, and
    /// that the engine binds it as DFlash.
    struct KnowsDrafter {
        reference: DrafterReference,
        content: DrafterContent,
    }

    impl CustomModelEnrichment for KnowsDrafter {
        fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult {
                chosen: Some(bound(self.reference.clone(), SpeculativeMethod::DFlash)),
                ..CustomModelEnrichmentResult::default()
            }
        }

        fn drafter_content(&self, reference: &DrafterReference) -> Option<DrafterContent> {
            (reference == &self.reference).then(|| self.content.clone())
        }
    }

    #[tokio::test]
    async fn a_drafter_already_in_another_location_is_used_where_it_is() {
        let fixture = Fixture::new().await;
        let commit = "e".repeat(40);
        let bytes = drafter_bytes("drafter");
        let lm_studio = fixture.root.join("lmstudio");
        let in_lm_studio = lm_studio.join("someone/Mirror-GGUF/drafter-copy.gguf");
        fs::create_dir_all(in_lm_studio.parent().unwrap()).unwrap();
        fs::write(&in_lm_studio, &bytes).unwrap();
        let folder = fixture.root.join("models");
        write_model(&folder.join("target.gguf"), "target");
        let target = local_id(&folder.join("target.gguf"));
        let reference = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("magnitudedev/Model-DFlash-GGUF").unwrap(),
            commit,
            path: "Model-DFlash-Q8_0.gguf".to_owned(),
        };
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(KnowsDrafter {
                reference: reference.clone(),
                content: DrafterContent {
                    header_digest: Some(header_digest(&in_lm_studio)),
                    sha256: Some(sha256(&bytes)),
                    size_bytes: bytes.len() as u64,
                },
            }));
        let configuration = LocalModelsConfiguration {
            roots: vec![
                root(ModelRootKind::Folder, &folder),
                root(ModelRootKind::LmStudio, &lm_studio),
            ],
            drafters: vec![DrafterAttachment {
                model_id: target.clone(),
                drafter: DrafterChoice::Reference {
                    reference: reference.clone(),
                },
            }],
            ..LocalModelsConfiguration::default()
        };

        let listed = fixture.apply(configuration).await;
        assert_eq!(ids(&listed.models), [target.to_string()]);
        assert_eq!(
            listed.models[0]
                .drafter
                .as_ref()
                .map(|drafter| drafter.state.clone()),
            Some(AttachedDrafterState::Ready),
            "a file with the drafter's header and size is that drafter, wherever it is"
        );
        let ServableModelBundle::SpeculativeDecoding {
            draft_source: SpeculativeDraftSource::Separate { draft },
            ..
        } = fixture
            .resolver
            .serving_configuration(&target)
            .unwrap()
            .bundle
        else {
            panic!("the model serves with the drafter found in LM Studio");
        };
        assert_eq!(
            draft.files[0].path,
            PathBuf::from("someone/Mirror-GGUF/drafter-copy.gguf")
        );
        assert!(
            !fixture.store.join("hub").exists()
                || fs::read_dir(fixture.store.join("hub"))
                    .unwrap()
                    .next()
                    .is_none(),
            "nothing is copied into Magnitude's store"
        );

        fs::remove_file(&in_lm_studio).unwrap();
        let after = fixture.local.refresh_local().await.unwrap();
        assert_eq!(
            after.models[0]
                .drafter
                .as_ref()
                .map(|drafter| drafter.state.clone()),
            Some(AttachedDrafterState::NotInstalled),
            "when the copy disappears the drafter can be downloaded again"
        );
        assert!(matches!(
            fixture
                .resolver
                .serving_configuration(&target)
                .unwrap()
                .bundle,
            ServableModelBundle::Standalone { .. }
        ));

        // A Hugging Face cache blob of another repository holds it by its Hub SHA-256 alone.
        let cache = fixture.root.join("hf");
        publish_hf_cache(
            &cache,
            "someone/Other-GGUF",
            &"f".repeat(40),
            &[("other-name.gguf", bytes.clone())],
        );
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(KnowsDrafter {
                reference: reference.clone(),
                content: DrafterContent {
                    header_digest: None,
                    sha256: Some(sha256(&bytes)),
                    size_bytes: bytes.len() as u64,
                },
            }));
        let mut configuration = fixture.local.configuration().await.unwrap();
        configuration
            .roots
            .push(root(ModelRootKind::HuggingFaceCache, &cache));
        let cached = fixture.apply(configuration).await;
        assert_eq!(
            cached.models[0]
                .drafter
                .as_ref()
                .map(|drafter| drafter.state.clone()),
            Some(AttachedDrafterState::Ready)
        );
    }

    #[tokio::test]
    async fn a_drafter_no_model_uses_is_pruned_and_one_in_use_is_kept() {
        let fixture = Fixture::new().await;
        let commit = "e".repeat(40);
        let snapshot = publish_managed(
            &fixture.store,
            "magnitudedev/Model-DFlash-GGUF",
            &commit,
            &[("Model-DFlash-Q8_0.gguf", drafter_bytes("drafter"))],
        );
        let folder = fixture.root.join("models");
        write_model(&folder.join("target.gguf"), "target");
        let target = local_id(&folder.join("target.gguf"));
        let reference = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("magnitudedev/Model-DFlash-GGUF").unwrap(),
            commit,
            path: "Model-DFlash-Q8_0.gguf".to_owned(),
        };
        let attached = LocalModelsConfiguration {
            roots: vec![root(ModelRootKind::Folder, &folder)],
            drafters: vec![DrafterAttachment {
                model_id: target.clone(),
                drafter: DrafterChoice::Reference {
                    reference: reference.clone(),
                },
            }],
            ..LocalModelsConfiguration::default()
        };
        fixture
            .resolver
            .set_custom_model_enrichment(judges(reference, SpeculativeMethod::DFlash));
        fixture.apply(attached.clone()).await;
        assert!(served_drafter(&fixture, &target).is_some());
        let kept = fixture.local.prune_drafters().await.unwrap();
        assert!(
            kept.removed.is_empty(),
            "a drafter a model serves with is kept"
        );
        assert!(snapshot.join("Model-DFlash-Q8_0.gguf").exists());

        fixture
            .apply(LocalModelsConfiguration {
                drafters: Vec::new(),
                ..attached
            })
            .await;
        let pruned = fixture.local.prune_drafters().await.unwrap();
        assert_eq!(pruned.removed.len(), 1);
        assert!(pruned.freed_bytes > 0);
        assert!(!snapshot.join("Model-DFlash-Q8_0.gguf").exists());
        assert!(
            folder.join("target.gguf").exists(),
            "the model's own files are never touched"
        );
    }

    /// Recommends each model its own drafter reference.
    struct RecommendsEach(BTreeMap<ModelId, DrafterReference>);

    impl CustomModelEnrichment for RecommendsEach {
        fn enrich(&self, model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult {
                variant_of: None,
                drafters: self
                    .0
                    .get(model.model_id)
                    .map(|reference| DrafterCandidate {
                        category: DrafterCategory::Other,
                        reference: reference.clone(),
                        name: "drafter".to_owned(),
                        label: "Recommended".to_owned(),
                        size_bytes: 1,
                        lineage: DrafterLineage::Lineage,
                        verdict: DrafterVerdict::Bound {
                            method: SpeculativeMethod::DFlash,
                            memory_bytes: 1,
                        },
                        automatic: true,
                        withheld_reason: None,
                        on_this_computer: true,
                        method: Some(SpeculativeMethod::DFlash),
                    })
                    .into_iter()
                    .collect(),
                ..CustomModelEnrichmentResult::default()
            }
        }

        fn knows(&self, _model: &CustomModelFacts<'_>) -> bool {
            true
        }
    }

    struct PruningFixture {
        fixture: Fixture,
        folder: PathBuf,
        models: [ModelId; 2],
        drafters: [(DrafterReference, PathBuf); 2],
    }

    /// Two found models, each recommended its own Magnitude-downloaded drafter.
    async fn pruning_fixture() -> PruningFixture {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("a.gguf"), "model a");
        write_model(&folder.join("b.gguf"), "model b");
        let models = [
            local_id(&folder.join("a.gguf")),
            local_id(&folder.join("b.gguf")),
        ];
        let drafter = |name: &str, seed: char| {
            let repository = format!("magnitudedev/{name}-DFlash-GGUF");
            let commit = seed.to_string().repeat(40);
            let file = format!("{name}-DFlash-Q8_0.gguf");
            let snapshot = publish_managed(
                &fixture.store,
                &repository,
                &commit,
                &[(&file, drafter_bytes(name))],
            );
            (
                DrafterReference::HuggingFace {
                    repository: HuggingFaceRepositoryId::new(repository.as_str()).unwrap(),
                    commit,
                    path: file.clone(),
                },
                snapshot.join(file),
            )
        };
        let drafters = [drafter("A", 'a'), drafter("B", 'b')];
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(RecommendsEach(BTreeMap::from([
                (models[0].clone(), drafters[0].0.clone()),
                (models[1].clone(), drafters[1].0.clone()),
            ]))));
        PruningFixture {
            fixture,
            folder,
            models,
            drafters,
        }
    }

    impl PruningFixture {
        fn configuration(&self, choices: [DrafterChoice; 2]) -> LocalModelsConfiguration {
            LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &self.folder)],
                drafters: self
                    .models
                    .iter()
                    .cloned()
                    .zip(choices)
                    .map(|(model_id, drafter)| DrafterAttachment { model_id, drafter })
                    .collect(),
                ..LocalModelsConfiguration::default()
            }
        }

        fn reference(&self, index: usize) -> DrafterChoice {
            DrafterChoice::Reference {
                reference: self.drafters[index].0.clone(),
            }
        }

        async fn remove_model(&self, file: &str) -> DrafterPruning {
            fs::remove_file(self.folder.join(file)).unwrap();
            self.fixture.local.refresh_local().await.unwrap();
            self.fixture.local.prune_drafters().await.unwrap()
        }
    }

    /// Removing one model never deletes a drafter another model here would use: model A's
    /// turned-off drafter stays while A is here, and goes once A is removed and nothing else
    /// references it.
    #[tokio::test]
    async fn pruning_keeps_a_turned_off_drafter_while_its_model_is_here() {
        let pruning = pruning_fixture().await;
        pruning
            .fixture
            .apply(pruning.configuration([DrafterChoice::None, pruning.reference(1)]))
            .await;

        let removed_b = pruning.remove_model("b.gguf").await;
        assert_eq!(removed_b.removed.len(), 1, "B's drafter goes with B");
        assert!(!pruning.drafters[1].1.exists());
        assert!(
            pruning.drafters[0].1.exists(),
            "A's turned-off drafter stays while A is here"
        );

        let removed_a = pruning.remove_model("a.gguf").await;
        assert_eq!(removed_a.removed.len(), 1);
        assert!(
            !pruning.drafters[0].1.exists(),
            "nothing references A's drafter now"
        );
    }

    /// A drafter two models use survives removing one of them.
    #[tokio::test]
    async fn a_drafter_shared_by_two_models_survives_removing_one() {
        let pruning = pruning_fixture().await;
        pruning
            .fixture
            .apply(pruning.configuration([pruning.reference(0), pruning.reference(0)]))
            .await;
        pruning.remove_model("b.gguf").await;
        assert!(
            pruning.drafters[0].1.exists(),
            "A still uses the shared drafter"
        );
    }

    #[tokio::test]
    async fn a_drafter_named_as_its_target_is_never_the_catalog_model() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;
        let fixture = Fixture::new().await;
        let drafter = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("dflash")),
                ("general.name", Meta::Str("Model")),
                ("general.file_type", Meta::U32(7)),
            ],
            &["blk.0.attn_q.weight"],
        );
        publish_managed(
            &fixture.store,
            "owner/Model-GGUF",
            &"a".repeat(40),
            &[("Model-DSpark.gguf", drafter)],
        );
        fixture.apply(LocalModelsConfiguration::default()).await;
        let packages = fixture.inventory().list_installed().await.unwrap().packages;
        let [installed] = packages.as_slice() else {
            panic!("the drafter alone is installed: {packages:?}");
        };
        let draft = installed.package.clone();
        assert_eq!(draft.properties.intrinsic_model_id.as_deref(), Some("Model"));
        assert!(draft.properties.intrinsic_quality_id.is_some());

        let mut target = draft.clone();
        target.id = ModelPackageId("package_model_target".to_owned());
        target.properties.architecture = "deepseek41".to_owned();
        for file in &mut target.files {
            file.sha256 = "f".repeat(64);
            file.id = magnitude_service_contracts::models::ModelFileId(format!("file_{}", file.sha256));
            file.path = PathBuf::from("Model-MXFP4.gguf");
        }
        let speculative = {
            let mut definition = catalog_definition(target.clone());
            definition.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
                target: target.clone(),
                draft_source: SpeculativeDraftSource::Separate { draft },
                method: SpeculativeMethod::DSpark,
                vision: VisionChoice::Auto,
            };
            definition
        };

        let mut fixture = fixture;
        for definition in [catalog_definition(target), speculative] {
            fixture = fixture.restart(vec![definition]).await;
            let listed = fixture.apply(LocalModelsConfiguration::default()).await;
            assert!(
                listed.models.is_empty(),
                "a standalone drafter file must never surface as an installed model: {listed:#?}"
            );
        }
    }

    struct DrafterFitNotWorkedOut;

    impl CustomModelEnrichment for DrafterFitNotWorkedOut {
        fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult::default()
        }
        fn knows_explore_drafter_fit(
            &self,
            _model_id: &ModelId,
            _context_choice: ContextChoice,
            _vision_choice: VisionChoice,
        ) -> bool {
            false
        }
    }

    #[tokio::test]
    async fn a_catalog_model_with_a_drafter_waits_for_its_drafter_fit_before_it_is_assessed() {
        use magnitude_service_contracts::models::{InstalledModelPackages as _, ModelAssessmentSubject};
        let fixture = Fixture::new().await;
        publish_managed(
            &fixture.store,
            "owner/Model-GGUF",
            &"c".repeat(40),
            &[("Model.gguf", drafter_bytes("model"))],
        );
        publish_managed(
            &fixture.store,
            "owner/Drafted-GGUF",
            &"d".repeat(40),
            &[("Drafted.gguf", drafter_bytes("drafted"))],
        );
        fixture.apply(LocalModelsConfiguration::default()).await;
        let packages = fixture
            .inventory()
            .list_installed()
            .await
            .unwrap()
            .packages
            .into_iter()
            .map(|entry| entry.package)
            .collect::<Vec<_>>();
        let plain_package = packages
            .iter()
            .find(|package| package.files.iter().any(|file| file.path == Path::new("Model.gguf")))
            .expect("the plain package")
            .clone();
        let drafted_package = packages
            .iter()
            .find(|package| package.files.iter().any(|file| file.path == Path::new("Drafted.gguf")))
            .expect("the drafted package")
            .clone();
        let plain = catalog_definition(plain_package);
        let mut drafted = catalog_definition(drafted_package.clone());
        drafted.model_id = CatalogBaseId::new("drafted").unwrap();
        drafted.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
            target: drafted_package.clone(),
            draft_source: SpeculativeDraftSource::Separate { draft: drafted_package },
            method: SpeculativeMethod::Mtp,
            vision: VisionChoice::Auto,
        };
        let (plain_id, drafted_id) = (explore_id(&plain), explore_id(&drafted));
        let fixture = fixture.restart(vec![plain, drafted]).await;
        let subject = |model_id: &ModelId| ModelAssessmentSubject {
            model_id: model_id.clone(),
        };
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(DrafterFitNotWorkedOut));
        assert!(
            fixture
                .resolver
                .awaits_explore_drafter_fit(&subject(&drafted_id)),
            "a drafted Explore model waits for the drafter fit"
        );
        assert!(
            !fixture
                .resolver
                .awaits_explore_drafter_fit(&subject(&plain_id)),
            "a model without a drafter never waits"
        );
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(NoEnrichment));
        assert!(
            !fixture
                .resolver
                .awaits_explore_drafter_fit(&subject(&drafted_id)),
            "once the fit is known it is assessed"
        );
    }

    /// Recommends each model the drafter beside it and reports it matching one catalog model, as
    /// enrichment does for a found model with a drafter in its folder.
    struct BesideAndCatalog {
        beside: DrafterReference,
        catalog: Option<ModelId>,
        curated: Vec<(DrafterReference, SpeculativeMethod)>,
    }

    impl CustomModelEnrichment for BesideAndCatalog {
        fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult {
                variant_of: self.catalog.clone(),
                drafters: vec![DrafterCandidate {
                    category: DrafterCategory::NextToModel,
                    reference: self.beside.clone(),
                    name: "mtp.gguf".to_owned(),
                    label: "In this folder".to_owned(),
                    size_bytes: 1,
                    lineage: DrafterLineage::Lineage,
                    verdict: DrafterVerdict::Bound {
                        method: SpeculativeMethod::Mtp,
                        memory_bytes: 1,
                    },
                    automatic: true,
                    withheld_reason: None,
                    on_this_computer: true,
                    method: Some(SpeculativeMethod::Mtp),
                }],
                curated_drafters: self.curated.clone(),
                ..CustomModelEnrichmentResult::default()
            }
        }
    }

    /// The arm64 QA case: removing an added model pruned the catalog drafter of a model still on
    /// this computer, because that model's recommended drafter was the one beside it. A model's
    /// curated drafter is kept while the model is here, whatever it recommends; with no model
    /// matching it, the drafter goes.
    #[tokio::test]
    async fn pruning_keeps_the_catalog_drafter_of_a_model_here_that_recommends_another() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;
        let fixture = Fixture::new().await;
        let drafter_commit = "b".repeat(40);
        let drafter = publish_managed(
            &fixture.store,
            "owner/Model-MTP-GGUF",
            &drafter_commit,
            &[("Model-MTP.gguf", drafter_bytes("catalog drafter"))],
        )
        .join("Model-MTP.gguf");
        fixture.apply(LocalModelsConfiguration::default()).await;
        let draft = fixture
            .inventory()
            .list_installed()
            .await
            .unwrap()
            .packages
            .into_iter()
            .map(|entry| entry.package)
            .next()
            .expect("the catalog drafter package");
        let mut target = draft.clone();
        target.id = ModelPackageId("owner-model-target-not-here".to_owned());
        for file in &mut target.files {
            file.id = magnitude_service_contracts::models::ModelFileId("file-target-not-here".to_owned());
        }
        let mut definition = catalog_definition(target.clone());
        definition.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source: SpeculativeDraftSource::Separate { draft },
            method: SpeculativeMethod::Mtp,
            vision: VisionChoice::Auto,
        };
        let catalog_model = explore_id(&definition);
        let curated_ref = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("owner/Model-MTP-GGUF").unwrap(),
            commit: drafter_commit,
            path: "Model-MTP.gguf".to_owned(),
        };
        let fixture = fixture.restart(vec![definition]).await;

        let folder = fixture.root.join("models");
        write_model(&folder.join("model.gguf"), "found");
        write_dflash_drafter(&folder.join("mtp.gguf"), "beside");
        let beside = DrafterReference::Local {
            path: folder.join("mtp.gguf"),
        };
        let enrichment = |catalog: Option<ModelId>| {
            let curated = if catalog.is_some() {
                vec![(curated_ref.clone(), SpeculativeMethod::Mtp)]
            } else {
                Vec::new()
            };
            Arc::new(BesideAndCatalog {
                beside: beside.clone(),
                catalog,
                curated,
            })
        };
        fixture
            .resolver
            .set_custom_model_enrichment(enrichment(Some(catalog_model)));
        let configuration = LocalModelsConfiguration {
            roots: vec![root(ModelRootKind::Folder, &folder)],
            ..LocalModelsConfiguration::default()
        };
        fixture.apply(configuration.clone()).await;
        let kept = fixture.local.prune_drafters().await.unwrap();
        assert!(kept.removed.is_empty(), "{kept:?}");
        assert!(drafter.exists(), "the catalog drafter of a model here is kept");

        fixture.resolver.set_custom_model_enrichment(enrichment(None));
        fixture.apply(configuration).await;
        let pruned = fixture.local.prune_drafters().await.unwrap();
        assert_eq!(pruned.removed.len(), 1, "no model here uses it any more");
        assert!(!drafter.exists());
        assert!(folder.join("mtp.gguf").exists(), "files outside the store are never touched");
    }

    /// After a restart mid-download, the drafter that finished before the target is kept for the
    /// target still arriving, so the resumed download completes the whole model.
    #[tokio::test]
    async fn the_drafter_of_an_added_model_still_downloading_is_not_pruned() {
        let fixture = Fixture::new().await;
        let drafter_commit = "e".repeat(40);
        let snapshot = publish_managed(
            &fixture.store,
            "magnitudedev/Model-DFlash-GGUF",
            &drafter_commit,
            &[("Model-DFlash-Q8_0.gguf", drafter_bytes("drafter"))],
        );
        let id: ModelId = "hf:owner/Pending-GGUF/Pending-Q4_K_M.gguf".parse().unwrap();
        let configuration = LocalModelsConfiguration {
            added: vec![added("owner/Pending-GGUF", "Pending-Q4_K_M.gguf", &"c".repeat(40))],
            drafters: vec![DrafterAttachment {
                model_id: id.clone(),
                drafter: DrafterChoice::Reference {
                    reference: DrafterReference::HuggingFace {
                        repository: HuggingFaceRepositoryId::new("magnitudedev/Model-DFlash-GGUF")
                            .unwrap(),
                        commit: drafter_commit,
                        path: "Model-DFlash-Q8_0.gguf".to_owned(),
                    },
                },
            }],
            ..LocalModelsConfiguration::default()
        };
        let pending = fixture.apply(configuration.clone()).await;
        assert_eq!(pending.models[0].state, LocalModelState::NotInstalled);

        let kept = fixture.local.prune_drafters().await.unwrap();
        assert!(
            kept.removed.is_empty(),
            "the pending model's drafter is in use"
        );
        assert!(snapshot.join("Model-DFlash-Q8_0.gguf").exists());

        fixture
            .apply(LocalModelsConfiguration {
                added: Vec::new(),
                drafters: Vec::new(),
                ..configuration
            })
            .await;
        let pruned = fixture.local.prune_drafters().await.unwrap();
        assert_eq!(
            pruned.removed.len(),
            1,
            "once the model is removed its drafter goes too"
        );
    }

    /// A Qwen3.5 4B quant with its MTP block, as unsloth's Qwen3.5-4B-MTP-GGUF ships them: every
    /// quant has the same name and file type, so only `description` tells them apart.
    fn qwen35_mtp_quant(description: &str) -> Vec<u8> {
        gguf_bytes(
            &[
                ("general.architecture", Meta::Str("qwen35")),
                ("general.name", Meta::Str("Qwen3.5-4B")),
                ("general.description", Meta::Str(description)),
                ("general.file_type", Meta::U32(18)),
                ("qwen35.block_count", Meta::U32(2)),
                ("qwen35.nextn_predict_layers", Meta::U32(1)),
            ],
            &[
                "token_embd.weight",
                "blk.0.attn_q.weight",
                "blk.1.attn_q.weight",
                "blk.1.nextn.eh_proj.weight",
            ],
        )
    }

    struct CatalogSibling {
        fixture: Fixture,
        catalog_model: ModelId,
        target: ModelPackage,
        draft: ModelPackage,
        catalog_weights: PathBuf,
        sibling: AddedModel,
    }

    const SIBLING_REPOSITORY: &str = "unsloth/Qwen3.5-4B-MTP-GGUF";

    async fn catalog_with_an_added_sibling() -> CatalogSibling {
        use magnitude_service_contracts::models::{InstalledModelPackages as _, ModelFileRole};
        let commit = "8".repeat(40);
        let draft_commit = "0".repeat(40);
        let weights = qwen35_mtp_quant("UD-Q6_K_XL");
        let projector = |name: &str| {
            gguf_bytes(
                &[
                    ("general.architecture", Meta::Str("clip")),
                    ("general.name", Meta::Str(name)),
                ],
                &["v.patch_embd.weight"],
            )
        };
        let drafter = drafter_bytes("Qwen3.5-4B-DFlash");
        let catalog_files = [
            ("Qwen3.5-4B-UD-Q6_K_XL.gguf", weights),
            ("mmproj-BF16.gguf", projector("bf16")),
        ];
        let drafter_files = [("Qwen3.5-4B-DFlash-Q8_0.gguf", drafter)];

        let release = Fixture::new().await;
        publish_managed(&release.store, SIBLING_REPOSITORY, &commit, &catalog_files);
        publish_managed(
            &release.store,
            "magnitudedev/Qwen3.5-4B-DFlash-GGUF",
            &draft_commit,
            &drafter_files,
        );
        release.apply(LocalModelsConfiguration::default()).await;
        let packages = release.inventory().list_installed().await.unwrap().packages;
        let target = packages
            .iter()
            .map(|installed| installed.package.clone())
            .find(|package| package.files.iter().any(|file| file.role == ModelFileRole::Projector))
            .expect("the catalog target pairs its projector");
        let draft = packages
            .iter()
            .map(|installed| installed.package.clone())
            .find(|package| package.id != target.id)
            .expect("the catalog drafter");
        let mut definition = catalog_definition(target.clone());
        definition.configuration.bundle = ServableModelBundle::SpeculativeDecoding {
            target: target.clone(),
            draft_source: SpeculativeDraftSource::Separate {
                draft: draft.clone(),
            },
            method: SpeculativeMethod::DFlash,
            vision: VisionChoice::Auto,
        };
        let catalog_model = explore_id(&definition);

        let fixture = Fixture::new().await.restart(vec![definition]).await;
        let snapshot =
            publish_managed(&fixture.store, SIBLING_REPOSITORY, &commit, &catalog_files);
        publish_managed(
            &fixture.store,
            "magnitudedev/Qwen3.5-4B-DFlash-GGUF",
            &draft_commit,
            &drafter_files,
        );
        fixture.apply(LocalModelsConfiguration::default()).await;
        publish_managed(
            &fixture.store,
            SIBLING_REPOSITORY,
            &commit,
            &[
                ("Qwen3.5-4B-Q6_K.gguf", qwen35_mtp_quant("Q6_K")),
                ("mmproj-F16.gguf", projector("f16")),
            ],
        );
        let sibling = AddedModel {
            projector: Some("mmproj-F16.gguf".to_owned()),
            ..added(SIBLING_REPOSITORY, "Qwen3.5-4B-Q6_K.gguf", &commit)
        };
        CatalogSibling {
            fixture,
            catalog_model,
            target,
            draft,
            catalog_weights: snapshot.join("Qwen3.5-4B-UD-Q6_K_XL.gguf"),
            sibling,
        }
    }

    impl CatalogSibling {
        fn catalog_installed(&self) -> bool {
            self.fixture
                .resolver
                .local_models_snapshot()
                .unwrap()
                .models
                .iter()
                .any(|model| {
                    model.model_id == self.catalog_model
                        && matches!(model.state, LocalModelState::Ready { .. })
                })
        }

        async fn choose_sibling_drafter(&self, drafter: DrafterChoice) {
            self.fixture
                .apply(LocalModelsConfiguration {
                    added: vec![self.sibling.clone()],
                    drafters: vec![DrafterAttachment {
                        model_id: self.sibling.model_id(),
                        drafter,
                    }],
                    ..LocalModelsConfiguration::default()
                })
                .await;
            self.fixture.local.prune_drafters().await.unwrap();
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_added_siblings_drafter_change_never_deletes_the_catalog_target() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;
        for drafter in [
            DrafterChoice::Reference {
                reference: DrafterReference::Embedded,
            },
            DrafterChoice::None,
        ] {
            let setup = catalog_with_an_added_sibling().await;
            assert!(setup.catalog_installed());
            setup.choose_sibling_drafter(drafter.clone()).await;
            let packages = setup.fixture.inventory().list_installed().await.unwrap().packages;
            assert!(
                !packages.iter().any(|installed| installed.package.id != setup.target.id
                    && installed
                        .package
                        .files
                        .iter()
                        .any(|file| setup.target.files.iter().any(|held| held.id == file.id
                            && file.role == ModelFileRole::Weights))),
                "catalog target pairs its declared projector instead of spawning a weights-only duplicate"
            );
            assert!(
                setup.catalog_weights.exists(),
                "the catalog target's weights are kept with the sibling's drafter {drafter:?}"
            );
            setup.fixture.local.refresh_local().await.unwrap();
            assert!(setup.catalog_installed(), "{drafter:?}");
            assert!(
                packages.iter().any(|installed| installed.package.id == setup.draft.id),
                "the installed catalog model's drafter is kept"
            );

            let alternate = AddedModel {
                projector: Some("mmproj-F16.gguf".to_owned()),
                ..added(
                    SIBLING_REPOSITORY,
                    "Qwen3.5-4B-UD-Q6_K_XL.gguf",
                    &"8".repeat(40),
                )
            };
            setup
                .fixture
                .apply(LocalModelsConfiguration {
                    added: vec![setup.sibling.clone(), alternate],
                    drafters: vec![DrafterAttachment {
                        model_id: setup.sibling.model_id(),
                        drafter: drafter.clone(),
                    }],
                    ..LocalModelsConfiguration::default()
                })
                .await;
            let shared_packages = setup.fixture.inventory().list_installed().await.unwrap().packages;
            assert!(
                shared_packages.iter().any(|installed| installed.package.id != setup.target.id
                    && installed
                        .package
                        .files
                        .iter()
                        .any(|file| setup.target.files.iter().any(|held| held.id == file.id
                            && file.role == ModelFileRole::Weights))),
                "explicit alternate-projector entry creates a second package sharing the weights"
            );
            setup.fixture.local.prune_drafters().await.unwrap();
            assert!(
                setup.catalog_weights.exists(),
                "shared catalog weights stay after pruning ({drafter:?})"
            );
            assert!(setup.catalog_installed(), "{drafter:?}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn drafter_pruning_refuses_target_weights_and_an_installed_catalog_bundle() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;
        let setup = catalog_with_an_added_sibling().await;
        setup
            .fixture
            .apply(LocalModelsConfiguration {
                added: vec![setup.sibling.clone()],
                ..LocalModelsConfiguration::default()
            })
            .await;
        let refusal =
            |package: &ModelPackage| setup.fixture.resolver.drafter_prune_refusal(&package.id).unwrap();
        assert_eq!(refusal(&setup.target), Some("it is not a drafter-only package"));
        assert!(refusal(&setup.draft).is_some());
        let pruned = setup.fixture.local.prune_drafters().await.unwrap();
        assert!(pruned.removed.is_empty(), "{pruned:?}");
        assert!(setup.catalog_weights.exists());

        let weights_only_commit = "7".repeat(40);
        publish_managed(
            &setup.fixture.store,
            SIBLING_REPOSITORY,
            &weights_only_commit,
            &[("Qwen3.5-4B-UD-Q6_K_XL.gguf", qwen35_mtp_quant("UD-Q6_K_XL"))],
        );
        setup.fixture.local.refresh_local().await.unwrap();
        let weights_alone = setup
            .fixture
            .inventory()
            .list_installed()
            .await
            .unwrap()
            .packages
            .into_iter()
            .map(|installed| installed.package)
            .find(|package| {
                package.id != setup.target.id
                    && package.files.len() == 1
                    && package.files[0].role == ModelFileRole::Weights
                    && package.files[0].path == Path::new("Qwen3.5-4B-UD-Q6_K_XL.gguf")
            })
            .expect("the catalog weights found on their own");
        assert_eq!(
            refusal(&weights_alone),
            Some("it is not a drafter-only package")
        );
        let pruned = setup.fixture.local.prune_drafters().await.unwrap();
        assert!(pruned.removed.is_empty(), "{pruned:?}");
        assert!(setup.catalog_weights.exists());
    }

    struct LoadedRemover;

    impl PackageRemover for LoadedRemover {
        fn remove_packages(
            &self,
            package_ids: Vec<ModelPackageId>,
            _loaded: magnitude_service_contracts::models::LoadedPackages,
        ) -> futures_util::future::BoxFuture<'_, Result<u64, InventoryError>> {
            Box::pin(async move { Err(InventoryError::Loaded(package_ids[0].0.clone())) })
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn removing_an_added_model_deletes_its_unused_drafter_and_nothing_of_the_catalog_models() {
        let setup = catalog_with_an_added_sibling().await;
        let drafter_commit = "d".repeat(40);
        let drafter = publish_managed(
            &setup.fixture.store,
            "magnitudedev/Other-DFlash-GGUF",
            &drafter_commit,
            &[("Other-DFlash-Q8_0.gguf", drafter_bytes("other drafter"))],
        )
        .join("Other-DFlash-Q8_0.gguf");
        let reference = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("magnitudedev/Other-DFlash-GGUF").unwrap(),
            commit: drafter_commit,
            path: "Other-DFlash-Q8_0.gguf".to_owned(),
        };
        setup
            .fixture
            .resolver
            .set_custom_model_enrichment(judges(reference.clone(), SpeculativeMethod::DFlash));
        let with_sibling = LocalModelsConfiguration {
            added: vec![setup.sibling.clone()],
            drafters: vec![DrafterAttachment {
                model_id: setup.sibling.model_id(),
                drafter: DrafterChoice::Reference { reference },
            }],
            ..LocalModelsConfiguration::default()
        };
        setup.fixture.apply(with_sibling).await;
        assert!(served_drafter(&setup.fixture, &setup.sibling.model_id()).is_some());
        let kept = setup.fixture.local.prune_drafters().await.unwrap();
        assert!(kept.removed.is_empty(), "the sibling serves with it: {kept:?}");

        setup
            .fixture
            .local
            .remove_local(&setup.sibling.model_id())
            .await
            .unwrap();
        setup.fixture.apply(LocalModelsConfiguration::default()).await;
        let loaded_downloads = Arc::new(
            crate::ManagedModelDownloads::open(setup.fixture.resolver.inventory.clone())
                .await
                .unwrap(),
        );
        let loaded = ManagedLocalModels::new(
            setup.fixture.resolver.clone(),
            loaded_downloads,
            Arc::new(LoadedRemover),
        );
        let refused = loaded.prune_drafters().await.unwrap();
        assert!(refused.removed.is_empty(), "a loaded drafter is kept: {refused:?}");
        assert!(drafter.exists());

        let pruned = setup.fixture.local.prune_drafters().await.unwrap();
        assert_eq!(pruned.removed.len(), 1, "{pruned:?}");
        assert!(!drafter.exists(), "the removed model's drafter goes");
        assert!(setup.catalog_weights.exists());
        assert!(setup.catalog_installed());
        use magnitude_service_contracts::models::InstalledModelPackages as _;
        assert!(
            setup
                .fixture
                .inventory()
                .list_installed()
                .await
                .unwrap()
                .packages
                .iter()
                .any(|installed| installed.package.id == setup.draft.id),
            "the catalog model's drafter stays"
        );
    }

    #[tokio::test]
    async fn built_in_prediction_heads_attach_as_chosen_and_the_engine_decides_whether_they_bind() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_mtp_model(&folder.join("with-heads.gguf"), "heads");
        write_model(&folder.join("without-heads.gguf"), "plain");
        let with_heads = local_id(&folder.join("with-heads.gguf"));
        let without_heads = local_id(&folder.join("without-heads.gguf"));
        let embedded = |model_id: &ModelId| DrafterAttachment {
            model_id: model_id.clone(),
            drafter: DrafterChoice::Reference {
                reference: DrafterReference::Embedded,
            },
        };

        fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &folder)],
                drafters: vec![embedded(&with_heads), embedded(&without_heads)],
                ..LocalModelsConfiguration::default()
            })
            .await;

        // Whether built-in heads bind is the engine's drafter verdict for the model's assessment
        // ("MTP was requested but the target has no draft head"); the service attaches them as
        // chosen and never judges the file itself.
        for model_id in [&with_heads, &without_heads] {
            assert!(matches!(
                fixture
                    .resolver
                    .serving_configuration(model_id)
                    .unwrap()
                    .bundle,
                ServableModelBundle::SpeculativeDecoding {
                    draft_source: SpeculativeDraftSource::Embedded,
                    method: SpeculativeMethod::Mtp,
                    ..
                }
            ));
        }
        let listed = fixture.local.list_local().await.unwrap();
        for model_id in [&with_heads, &without_heads] {
            let drafter = listed
                .models
                .iter()
                .find(|model| &model.model_id == model_id)
                .and_then(|model| model.drafter.as_ref())
                .unwrap();
            assert_eq!(drafter.state, AttachedDrafterState::Ready);
        }
    }

    #[tokio::test]
    async fn turning_the_drafter_off_serves_a_model_with_heads_without_them() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_mtp_model(&folder.join("with-heads.gguf"), "heads");
        let with_heads = local_id(&folder.join("with-heads.gguf"));

        fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &folder)],
                drafters: vec![DrafterAttachment {
                    model_id: with_heads.clone(),
                    drafter: DrafterChoice::None,
                }],
                ..LocalModelsConfiguration::default()
            })
            .await;

        assert!(
            matches!(
                fixture
                    .resolver
                    .serving_configuration(&with_heads)
                    .unwrap()
                    .bundle,
                ServableModelBundle::Standalone { .. }
            ),
            "no drafter is a standalone bundle, which the engine serves plain"
        );
        let listed = fixture.local.list_local().await.unwrap();
        let model = listed
            .models
            .iter()
            .find(|model| model.model_id == with_heads)
            .unwrap();
        assert!(model.drafter.is_none());
    }

    struct Recommends {
        drafter: PathBuf,
        variant_of: ModelId,
        method: SpeculativeMethod,
    }

    impl CustomModelEnrichment for Recommends {
        fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult {
                variant_of: Some(self.variant_of.clone()),
                drafters: vec![DrafterCandidate {
                    category: DrafterCategory::NextToModel,
                    reference: DrafterReference::Local {
                        path: self.drafter.clone(),
                    },
                    name: "drafter.gguf".to_owned(),
                    label: "In this folder".to_owned(),
                    size_bytes: 1,
                    lineage: DrafterLineage::Lineage,
                    verdict: DrafterVerdict::Bound {
                        method: self.method.clone(),
                        memory_bytes: 1,
                    },
                    automatic: false,
                    withheld_reason: None,
                    on_this_computer: true,
                    method: Some(self.method.clone()),
                }],
                ..CustomModelEnrichmentResult::default()
            }
        }
    }

    /// Right after a restart, before the lookup has an answer for it, a model whose drafter is
    /// automatic reports its drafter as not worked out yet rather than none, then the drafter the
    /// answer names. A model whose drafter is turned off is never pending.
    struct NotWorkedOut;

    impl CustomModelEnrichment for NotWorkedOut {
        fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult::default()
        }
        fn knows(&self, _model: &CustomModelFacts<'_>) -> bool {
            false
        }
    }

    #[tokio::test]
    async fn an_automatic_drafter_is_pending_until_the_lookup_answers() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("target.gguf"), "target");
        write_dflash_drafter(&folder.join("drafter.gguf"), "drafter");
        let target = local_id(&folder.join("target.gguf"));
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(NotWorkedOut));
        fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;
        let listed = fixture.local.list_local().await.unwrap();
        let model = listed
            .models
            .iter()
            .find(|model| model.model_id == target)
            .unwrap();
        assert_eq!(model.drafter, None);
        assert!(model.drafter_pending, "no answer yet is not no drafter");

        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(Recommends {
                drafter: folder.join("drafter.gguf"),
                variant_of: "hf:unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf".parse().unwrap(),
                method: SpeculativeMethod::DFlash,
            }));
        let listed = fixture.local.refresh_local().await.unwrap();
        let model = listed
            .models
            .iter()
            .find(|model| model.model_id == target)
            .unwrap();
        assert_eq!(
            model.drafter.as_ref().map(|drafter| drafter.state.clone()),
            Some(AttachedDrafterState::Ready)
        );
        assert!(!model.drafter_pending);

        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(NotWorkedOut));
        let listed = fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &folder)],
                drafters: vec![DrafterAttachment {
                    model_id: target.clone(),
                    drafter: DrafterChoice::None,
                }],
                ..LocalModelsConfiguration::default()
            })
            .await;
        let model = listed
            .models
            .iter()
            .find(|model| model.model_id == target)
            .unwrap();
        assert_eq!(model.drafter, None);
        assert!(!model.drafter_pending, "a drafter turned off is none");
    }

    #[tokio::test]
    async fn the_enrichment_fills_lineage_and_the_automatic_drafter() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        let drafters = fixture.root.join("drafters");
        write_model(&folder.join("target.gguf"), "target");
        write_dflash_drafter(&drafters.join("drafter.gguf"), "drafter");
        let target = local_id(&folder.join("target.gguf"));
        let variant_of: ModelId = "hf:unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf".parse().unwrap();
        let mut changes = fixture.local.watch_local();
        futures_util::StreamExt::next(&mut changes).await;

        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(Recommends {
                drafter: drafters.join("drafter.gguf"),
                variant_of: variant_of.clone(),
                method: SpeculativeMethod::DFlash,
            }));
        assert!(futures_util::StreamExt::next(&mut changes).await.is_some());
        fixture
            .apply(LocalModelsConfiguration {
                roots: vec![root(ModelRootKind::Folder, &folder)],
                // A drafter at a path outside every location is observed because a choice names it.
                drafters: vec![DrafterAttachment {
                    model_id: target.clone(),
                    drafter: DrafterChoice::Reference {
                        reference: DrafterReference::Local {
                            path: drafters.join("drafter.gguf"),
                        },
                    },
                }],
                ..LocalModelsConfiguration::default()
            })
            .await;
        assert_eq!(
            fixture.local.list_local().await.unwrap().models[0]
                .drafter
                .as_ref()
                .map(|drafter| drafter.state.clone()),
            Some(AttachedDrafterState::Ready)
        );

        // Without a choice the model uses the recommended drafter.
        fixture
            .apply(roots(vec![
                root(ModelRootKind::Folder, &folder),
                root(ModelRootKind::Folder, &drafters),
            ]))
            .await;

        let listed = fixture.local.list_local().await.unwrap();
        assert_eq!(ids(&listed.models), [target.to_string()]);
        assert_eq!(listed.models[0].variant_of, Some(variant_of));
        assert_eq!(
            listed.models[0]
                .drafter
                .as_ref()
                .map(|drafter| drafter.state.clone()),
            Some(AttachedDrafterState::Ready)
        );
        assert!(matches!(
            fixture
                .resolver
                .serving_configuration(&target)
                .unwrap()
                .bundle,
            ServableModelBundle::SpeculativeDecoding { .. }
        ));
    }

    #[tokio::test]
    async fn a_missing_drafter_is_not_installed_and_none_turns_the_recommendation_off() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        let drafters = fixture.root.join("drafters");
        write_model(&folder.join("target.gguf"), "target");
        write_dflash_drafter(&drafters.join("drafter.gguf"), "drafter");
        let target = local_id(&folder.join("target.gguf"));
        let absent = DrafterReference::Local {
            path: drafters.join("absent.gguf"),
        };
        // The engine's verdict on the chosen file, from when it was here.
        fixture.resolver.set_custom_model_enrichment(Arc::new(Judges {
            inner: Recommends {
                drafter: drafters.join("drafter.gguf"),
                variant_of: "hf:unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf".parse().unwrap(),
                method: SpeculativeMethod::DFlash,
            },
            chosen: bound(absent.clone(), SpeculativeMethod::DFlash),
        }));
        let attach = |drafter: DrafterChoice| LocalModelsConfiguration {
            roots: vec![
                root(ModelRootKind::Folder, &folder),
                root(ModelRootKind::Folder, &drafters),
            ],
            drafters: vec![DrafterAttachment {
                model_id: target.clone(),
                drafter,
            }],
            ..LocalModelsConfiguration::default()
        };

        fixture
            .apply(attach(DrafterChoice::Reference { reference: absent }))
            .await;
        let listed = fixture.local.list_local().await.unwrap();
        assert_eq!(
            listed.models[0]
                .drafter
                .as_ref()
                .map(|drafter| (drafter.method.clone(), drafter.state.clone())),
            Some((
                Some(SpeculativeMethod::DFlash),
                AttachedDrafterState::NotInstalled
            ))
        );
        assert!(matches!(
            fixture
                .resolver
                .serving_configuration(&target)
                .unwrap()
                .bundle,
            ServableModelBundle::Standalone { .. }
        ));

        fixture.apply(attach(DrafterChoice::None)).await;
        let listed = fixture.local.list_local().await.unwrap();
        assert_eq!(listed.models[0].drafter, None);
        assert_eq!(
            listed.models[0].recommended_drafter, None,
            "a model whose drafter is turned off is offered none"
        );
    }

    #[tokio::test]
    async fn configuration_is_whole_and_idempotent() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("model.gguf"), "model");
        let configuration = roots(vec![root(ModelRootKind::Folder, &folder)]);

        fixture
            .local
            .configure(configuration.clone())
            .await
            .unwrap();
        let first = fixture.local.list_local().await.unwrap();
        fixture
            .local
            .configure(configuration.clone())
            .await
            .unwrap();
        let second = fixture.local.list_local().await.unwrap();

        assert_eq!(fixture.local.configuration().await.unwrap(), configuration);
        assert_eq!(first.models.len(), 1);
        assert_eq!(
            first.revision, second.revision,
            "applying the same snapshot changes nothing"
        );

        let disabled = LocalModelsConfiguration {
            roots: vec![ModelRoot {
                enabled: false,
                ..root(ModelRootKind::Folder, &folder)
            }],
            ..LocalModelsConfiguration::default()
        };
        fixture.local.configure(disabled).await.unwrap();
        assert!(fixture.local.list_local().await.unwrap().models.is_empty());
        assert!(matches!(
            fixture
                .local
                .configure(roots(vec![root(
                    ModelRootKind::Folder,
                    Path::new("relative")
                )]))
                .await,
            Err(InventoryError::InvalidRequest(_))
        ));
    }

    #[tokio::test]
    async fn a_scoped_rescan_reads_only_its_locations() {
        let fixture = Fixture::new().await;
        let first = fixture.root.join("first");
        let second = fixture.root.join("second");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        fixture
            .apply(roots(vec![
                root(ModelRootKind::Folder, &first),
                root(ModelRootKind::Folder, &second),
            ]))
            .await;
        write_model(&first.join("one.gguf"), "one");
        write_model(&second.join("two.gguf"), "two");

        fixture
            .inventory()
            .rescan_model_roots(BTreeSet::from([first.clone()]))
            .await
            .unwrap();
        assert_eq!(
            ids(&fixture.local.list_local().await.unwrap().models),
            [local_id(&first.join("one.gguf")).to_string()]
        );

        fs::remove_file(first.join("one.gguf")).unwrap();
        fixture
            .inventory()
            .rescan_model_roots(BTreeSet::from([second.clone()]))
            .await
            .unwrap();
        assert_eq!(
            ids(&fixture.local.list_local().await.unwrap().models),
            [local_id(&second.join("two.gguf")).to_string()],
            "a location whose files vanished is rescanned rather than reused"
        );
    }

    async fn eventually(
        local: &ManagedLocalModels,
        condition: impl Fn(&LocalModelsResponse) -> bool,
    ) -> bool {
        for _ in 0..100 {
            if condition(&local.list_local().await.unwrap()) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        false
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn watched_locations_add_and_remove_models_without_a_refresh() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        fs::create_dir_all(&folder).unwrap();
        let later = fixture.root.join("later");
        fixture
            .local
            .configure(roots(vec![
                root(ModelRootKind::Folder, &folder),
                root(ModelRootKind::Folder, &later),
            ]))
            .await
            .unwrap();
        assert!(
            fixture
                .local
                .watched()
                .iter()
                .any(|target| target.path == folder && target.recursive)
        );
        tokio::time::sleep(Duration::from_millis(500)).await;

        fs::write(folder.join("arriving.gguf.part"), b"partial").unwrap();
        write_model(&folder.join("arriving.gguf"), "arriving");
        assert!(eventually(&fixture.local, |listed| listed.models.len() == 1).await);

        fs::remove_file(folder.join("arriving.gguf")).unwrap();
        assert!(eventually(&fixture.local, |listed| listed.models.is_empty()).await);

        // A location created after it was configured is noticed too.
        write_model(&later.join("model.gguf"), "later");
        assert!(eventually(&fixture.local, |listed| listed.models.len() == 1).await);
    }

    /// QA (macOS, round 4b): a link created in a watched folder to a GGUF outside it stayed unlisted
    /// until some other change in the folder. The event named the link, which resolved to its
    /// target outside every watched location, so it was dropped.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_link_created_in_a_watched_folder_is_found_without_a_refresh() {
        let fixture = Fixture::new().await;
        let target = fixture.root.join("elsewhere/model.gguf");
        write_model(&target, "linked");
        let folder = fixture.root.join("models");
        fs::create_dir_all(folder.join("links")).unwrap();
        fixture
            .local
            .configure(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await
            .unwrap();
        assert!(fixture.local.list_local().await.unwrap().models.is_empty());
        tokio::time::sleep(Duration::from_millis(500)).await;

        let link = folder.join("links/file-link.gguf");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(eventually(&fixture.local, |listed| listed.models.len() == 1).await);

        fs::remove_file(&link).unwrap();
        assert!(eventually(&fixture.local, |listed| listed.models.is_empty()).await);

        std::os::unix::fs::symlink(&target, folder.join("links/second-link.gguf")).unwrap();
        assert!(eventually(&fixture.local, |listed| listed.models.len() == 1).await);
    }

    /// A location that could not be read (a permission it lacked, say) is scanned as soon as it
    /// can be, without a restart.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_location_that_becomes_readable_is_scanned_without_a_restart() {
        use std::os::unix::fs::PermissionsExt as _;
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        write_model(&folder.join("model.gguf"), "model");
        fs::set_permissions(&folder, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::read_dir(&folder).is_ok() {
            // Running as a user that reads everything (root): nothing to observe.
            fs::set_permissions(&folder, fs::Permissions::from_mode(0o755)).unwrap();
            return;
        }
        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;
        assert!(listed.models.is_empty());
        Arc::clone(&fixture.local).recheck_roots(false).await;

        fs::set_permissions(&folder, fs::Permissions::from_mode(0o755)).unwrap();
        Arc::clone(&fixture.local).recheck_roots(false).await;
        assert_eq!(fixture.local.list_local().await.unwrap().models.len(), 1);
    }

    /// A location whose watch could not start is rescanned periodically instead.
    #[tokio::test]
    async fn a_location_without_a_watch_is_rescanned_periodically() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        fs::create_dir_all(&folder).unwrap();
        fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;
        // As when the platform refuses the watch: no watcher, the location recorded as unwatched.
        *fixture.local.watcher.lock().unwrap() = None;
        *fixture.local.unwatched.lock().unwrap() =
            BTreeSet::from([crate::identity::stable_path(&folder)]);
        write_model(&folder.join("model.gguf"), "model");

        Arc::clone(&fixture.local).recheck_roots(false).await;
        assert!(fixture.local.list_local().await.unwrap().models.is_empty());
        Arc::clone(&fixture.local).recheck_roots(true).await;
        assert_eq!(fixture.local.list_local().await.unwrap().models.len(), 1);
    }

    #[tokio::test]
    async fn a_watch_that_cannot_start_is_reported_as_unwatched() {
        let temporary = tempfile::tempdir().unwrap();
        let missing = temporary.path().join("missing");
        let watcher = RootWatcher::start(
            vec![crate::local_watch::WatchTarget {
                path: missing.clone(),
                recursive: true,
                interest: missing.clone(),
            }],
            &BTreeMap::new(),
            |_| {},
        )
        .expect("the watcher starts");
        assert_eq!(watcher.unwatched(), &BTreeSet::from([missing.clone()]));
        assert!(
            watcher
                .watch_errors()
                .contains_key(&crate::identity::stable_path(&missing))
        );
    }

    /// QA (Debian, round 3b): a model kept "Drafter None" with its drafter back in its folder,
    /// after the drafter was moved out and back and another folder was added at once. Adding the
    /// folder replaced the watcher while the move back was still settling, and the burst was
    /// dropped. A watch that stops reports what it had received at once.
    #[tokio::test(start_paused = true)]
    async fn a_watch_stopped_while_a_change_settles_still_reports_it() {
        let (events, received) = tokio::sync::mpsc::unbounded_channel();
        let (reported, mut reports) = tokio::sync::mpsc::unbounded_channel();
        let debounce = tokio::spawn(crate::local_watch::debounced(received, move |affected| {
            let _ = reported.send(affected);
        }));
        let folder = PathBuf::from("/models/A");
        events.send(BTreeSet::from([folder.clone()])).unwrap();
        tokio::time::sleep(crate::local_watch::WATCH_DEBOUNCE / 3).await;
        assert!(reports.try_recv().is_err(), "still settling");

        let stopped = tokio::time::Instant::now();
        drop(events);
        assert_eq!(reports.recv().await, Some(BTreeSet::from([folder])));
        assert_eq!(stopped.elapsed(), Duration::ZERO, "reported as the watch stops");
        debounce.await.unwrap();
    }

    /// The separate drafter file a model serves with, if any.
    fn served_drafter(fixture: &Fixture, model_id: &ModelId) -> Option<PathBuf> {
        match fixture
            .resolver
            .serving_configuration(model_id)
            .unwrap()
            .bundle
        {
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { draft },
                ..
            } => Some(draft.files[0].path.clone()),
            _ => None,
        }
    }

    fn drafter_state(
        listed: &LocalModelsResponse,
        model_id: &ModelId,
    ) -> Option<AttachedDrafterState> {
        listed
            .models
            .iter()
            .find(|model| &model.model_id == model_id)
            .and_then(|model| model.drafter.as_ref())
            .map(|drafter| drafter.state.clone())
    }

    /// A target and the drafter file beside it, as the real pairs are shaped: a DSpark/DFlash
    /// drafter (LFM2.5 with magnitudedev's DSpark), Gemma 4's `mtp-*` assistant file, and an MTP
    /// file of prediction-head tensors only.
    fn write_pair(target: &Path, drafter: &Path, shape: &str) -> SpeculativeMethod {
        let arch = |name| ("general.architecture", Meta::Str(name));
        match shape {
            "dspark" => {
                write_model(target, "LFM2.5 2.6B");
                write_dflash_drafter(drafter, "LFM2.5 2.6B DSpark");
                SpeculativeMethod::DSpark
            }
            "gemma-mtp" => {
                crate::test_gguf::write_gguf(
                    target,
                    &[
                        arch("gemma4"),
                        ("general.name", Meta::Str("gemma-4-E2B-it")),
                    ],
                    &["token_embd.weight", "blk.0.attn_q.weight"],
                );
                crate::test_gguf::write_gguf(
                    drafter,
                    &[
                        arch("gemma4-assistant"),
                        ("general.name", Meta::Str("mtp-gemma-4-E2B-it")),
                    ],
                    &["blk.0.attn_q.weight"],
                );
                SpeculativeMethod::Mtp
            }
            "nextn-mtp" => {
                crate::test_gguf::write_gguf(
                    target,
                    &[arch("qwen35"), ("general.name", Meta::Str("Qwen3.5"))],
                    &["token_embd.weight", "blk.0.attn_q.weight"],
                );
                crate::test_gguf::write_gguf(
                    drafter,
                    &[arch("qwen35"), ("general.name", Meta::Str("Qwen3.5 MTP"))],
                    &["blk.3.nextn.eh_proj.weight"],
                );
                SpeculativeMethod::Mtp
            }
            _ => unreachable!("{shape}"),
        }
    }

    #[tokio::test]
    async fn a_listed_files_automatic_drafter_beside_it_is_attached_in_place() {
        for shape in ["dspark", "gemma-mtp", "nextn-mtp"] {
            let fixture = Fixture::new().await;
            let folder = fixture.root.join("Downloads/listed");
            let target = folder.join("target-Q4_K_M.gguf");
            let drafter = folder.join("drafter-beside.gguf");
            let method = write_pair(&target, &drafter, shape);
            write_model(&folder.join("unrelated-model.gguf"), "unrelated");
            let id = local_id(&target);
            fixture
                .resolver
                .set_custom_model_enrichment(Arc::new(Recommends {
                    drafter: drafter.clone(),
                    variant_of: "hf:unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-UD-Q4_K_XL.gguf".parse().unwrap(),
                    method: method.clone(),
                }));

            // Auto: no drafter choice is stored, as a pick of the recommended drafter saves.
            let listed = fixture
                .apply(roots(vec![root(ModelRootKind::Folder, &target)]))
                .await;

            assert_eq!(
                ids(&listed.models),
                [id.to_string()],
                "{shape}: only the listed file is a model; its folder's other models are not picked up"
            );
            assert_eq!(
                drafter_state(&listed, &id),
                Some(AttachedDrafterState::Ready),
                "{shape}"
            );
            assert_eq!(
                served_drafter(&fixture, &id).as_deref(),
                Some(Path::new("drafter-beside.gguf")),
                "{shape}: the automatic drafter is served from where it is"
            );
            assert!(matches!(
                fixture.resolver.serving_configuration(&id).unwrap().bundle,
                ServableModelBundle::SpeculativeDecoding { method: served, .. } if served == method
            ));
            assert!(
                fixture
                    .local
                    .watched()
                    .iter()
                    .any(|watched| watched.path == folder),
                "{shape}: the folder holding the model and its drafter is watched"
            );

            fs::remove_file(&drafter).unwrap();
            let gone = fixture.local.refresh_local().await.unwrap();
            assert_eq!(
                drafter_state(&gone, &id),
                Some(AttachedDrafterState::NotInstalled),
                "{shape}"
            );
            assert_eq!(
                served_drafter(&fixture, &id),
                None,
                "{shape}: a model whose drafter disappeared serves plain"
            );
            assert!(matches!(
                gone.models[0].state,
                LocalModelState::Ready { .. }
            ));

            write_pair(&target, &drafter, shape);
            let back = fixture.local.refresh_local().await.unwrap();
            assert_eq!(
                drafter_state(&back, &id),
                Some(AttachedDrafterState::Ready),
                "{shape}: the drafter is found again when it comes back"
            );
            assert!(served_drafter(&fixture, &id).is_some(), "{shape}");
        }
    }

    #[tokio::test]
    async fn a_listed_files_explicit_local_drafter_elsewhere_is_attached_and_watched() {
        let fixture = Fixture::new().await;
        let target = fixture.root.join("Downloads/lfm-Q4_K_M.gguf");
        let elsewhere = fixture.root.join("Elsewhere");
        let drafter = elsewhere.join("other-drafter.gguf");
        write_model(&target, "target");
        write_dflash_drafter(&drafter, "drafter");
        write_dflash_drafter(&elsewhere.join("loose-drafter.gguf"), "loose");
        let id = local_id(&target);
        let reference = DrafterReference::Local {
            path: drafter.clone(),
        };
        fixture
            .resolver
            .set_custom_model_enrichment(judges(reference.clone(), SpeculativeMethod::DFlash));
        let configuration = LocalModelsConfiguration {
            roots: vec![root(ModelRootKind::Folder, &target)],
            drafters: vec![DrafterAttachment {
                model_id: id.clone(),
                drafter: DrafterChoice::Reference { reference },
            }],
            ..LocalModelsConfiguration::default()
        };

        let listed = fixture.apply(configuration).await;

        assert_eq!(
            drafter_state(&listed, &id),
            Some(AttachedDrafterState::Ready)
        );
        assert_eq!(
            served_drafter(&fixture, &id).as_deref(),
            Some(Path::new("other-drafter.gguf"))
        );
        assert!(
            fixture
                .local
                .watched()
                .iter()
                .any(|watched| watched.path == elsewhere),
            "the chosen drafter's folder is watched"
        );

        fs::remove_file(&drafter).unwrap();
        let gone = fixture.local.refresh_local().await.unwrap();
        assert_eq!(
            drafter_state(&gone, &id),
            Some(AttachedDrafterState::NotInstalled)
        );
        assert_eq!(served_drafter(&fixture, &id), None);
        assert!(matches!(
            gone.models[0].state,
            LocalModelState::Ready { .. }
        ));
    }

    /// Lists the automatic drafters in order: a DFlash file, then built-in heads.
    struct InOrder(PathBuf);

    impl CustomModelEnrichment for InOrder {
        fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            let candidate = |reference, method: SpeculativeMethod| DrafterCandidate {
                category: DrafterCategory::NextToModel,
                reference,
                name: "drafter".to_owned(),
                label: "In this folder".to_owned(),
                size_bytes: 1,
                lineage: DrafterLineage::Lineage,
                verdict: DrafterVerdict::Bound {
                    method: method.clone(),
                    memory_bytes: 1,
                },
                automatic: true,
                withheld_reason: None,
                on_this_computer: true,
                method: Some(method),
            };
            CustomModelEnrichmentResult {
                variant_of: None,
                drafters: vec![
                    candidate(
                        DrafterReference::Local {
                            path: self.0.clone(),
                        },
                        SpeculativeMethod::DFlash,
                    ),
                    candidate(DrafterReference::Embedded, SpeculativeMethod::Mtp),
                ],
                ..CustomModelEnrichmentResult::default()
            }
        }
    }

    #[tokio::test]
    async fn an_automatic_drafter_that_goes_missing_gives_way_to_the_next_one_on_this_computer() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        let drafter = folder.join("drafter.gguf");
        write_mtp_model(&folder.join("with-heads.gguf"), "heads");
        write_dflash_drafter(&drafter, "drafter");
        let id = local_id(&folder.join("with-heads.gguf"));
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(InOrder(drafter.clone())));
        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;
        assert_eq!(
            drafter_state(&listed, &id),
            Some(AttachedDrafterState::Ready)
        );
        assert_eq!(
            served_drafter(&fixture, &id).as_deref(),
            Some(Path::new("drafter.gguf"))
        );

        fs::remove_file(&drafter).unwrap();
        let listed = fixture.local.refresh_local().await.unwrap();
        let model = listed
            .models
            .iter()
            .find(|model| model.model_id == id)
            .unwrap();
        assert_eq!(
            model.drafter.as_ref().map(|drafter| &drafter.reference),
            Some(&DrafterReference::Embedded),
            "the next automatic drafter, already here, is attached at once"
        );
        assert!(matches!(
            fixture.resolver.serving_configuration(&id).unwrap().bundle,
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Embedded,
                method: SpeculativeMethod::Mtp,
                ..
            }
        ));
        assert_eq!(
            model
                .recommended_drafter
                .as_ref()
                .map(|candidate| &candidate.reference),
            Some(&DrafterReference::Local {
                path: drafter.clone()
            }),
            "the recommendation is the enumeration's until it is recomputed"
        );
    }

    /// Lists these automatic drafters, in order.
    struct Automatic(Vec<DrafterReference>);

    impl CustomModelEnrichment for Automatic {
        fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
            CustomModelEnrichmentResult {
                drafters: self
                    .0
                    .iter()
                    .map(|reference| DrafterCandidate {
                        category: DrafterCategory::NextToModel,
                        automatic: true,
                        ..bound(reference.clone(), SpeculativeMethod::DFlash)
                    })
                    .collect(),
                ..CustomModelEnrichmentResult::default()
            }
        }
    }

    /// An added model's drafter downloaded with it from its own repository is attached, and only
    /// the drafter its choice serves with that is not on this computer is ever fetched: the
    /// recommended one under `Auto`, even while one after it serves, and the chosen reference.
    #[tokio::test]
    async fn an_added_models_drafter_from_its_repository_is_attached_and_a_missing_one_is_fetched() {
        let fixture = Fixture::new().await;
        let repository = "owner/Model-GGUF";
        let commit = "c".repeat(40);
        publish_managed(
            &fixture.store,
            repository,
            &commit,
            &[
                ("Model-Q4_K_M.gguf", model_bytes("target")),
                ("mtp.gguf", drafter_bytes("in the repository")),
            ],
        );
        let id: ModelId = "hf:owner/Model-GGUF/Model-Q4_K_M.gguf".parse().unwrap();
        let in_repository = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new(repository).unwrap(),
            commit: commit.clone(),
            path: "mtp.gguf".to_owned(),
        };
        let elsewhere = DrafterReference::HuggingFace {
            repository: HuggingFaceRepositoryId::new("magnitudedev/Model-DFlash-GGUF").unwrap(),
            commit: "e".repeat(40),
            path: "Model-DFlash-Q8_0.gguf".to_owned(),
        };
        let configuration = LocalModelsConfiguration {
            added: vec![added(repository, "Model-Q4_K_M.gguf", &commit)],
            ..LocalModelsConfiguration::default()
        };
        let attached = |listed: &LocalModelsResponse| {
            let model = listed.models.iter().find(|model| model.model_id == id).unwrap();
            model.drafter.as_ref().map(|drafter| (drafter.reference.clone(), drafter.state.clone()))
        };

        for (automatic, served, fetched) in [
            (
                vec![in_repository.clone(), elsewhere.clone()],
                (in_repository.clone(), AttachedDrafterState::Ready),
                None,
            ),
            (
                vec![elsewhere.clone(), in_repository.clone()],
                (in_repository.clone(), AttachedDrafterState::Ready),
                Some(elsewhere.clone()),
            ),
            (
                vec![elsewhere.clone()],
                (elsewhere.clone(), AttachedDrafterState::NotInstalled),
                Some(elsewhere.clone()),
            ),
        ] {
            fixture
                .resolver
                .set_custom_model_enrichment(Arc::new(Automatic(automatic.clone())));
            let listed = fixture.apply(configuration.clone()).await;
            assert_eq!(attached(&listed), Some(served), "{automatic:?}");
            assert_eq!(
                fixture.resolver.custom_model_fetched_drafter(&id).unwrap(),
                fetched,
                "{automatic:?}"
            );
        }

        fixture
            .resolver
            .set_custom_model_enrichment(judges(elsewhere.clone(), SpeculativeMethod::DFlash));
        let chosen = |drafter: DrafterChoice| LocalModelsConfiguration {
            drafters: vec![DrafterAttachment {
                model_id: id.clone(),
                drafter,
            }],
            ..configuration.clone()
        };
        fixture
            .apply(chosen(DrafterChoice::Reference {
                reference: elsewhere.clone(),
            }))
            .await;
        assert_eq!(
            fixture.resolver.custom_model_fetched_drafter(&id).unwrap(),
            Some(elsewhere.clone())
        );
        fixture.apply(chosen(DrafterChoice::None)).await;
        assert_eq!(fixture.resolver.custom_model_fetched_drafter(&id).unwrap(), None);
    }

    #[test]
    fn watch_targets_cover_enabled_roots_listed_files_and_attached_drafters() {
        let temporary = tempfile::tempdir().unwrap();
        let present = temporary.path().join("present");
        fs::create_dir_all(&present).unwrap();
        let drafters = temporary.path().join("drafters");
        fs::create_dir_all(&drafters).unwrap();
        let configuration = LocalModelsConfiguration {
            roots: vec![
                root(ModelRootKind::Folder, &present),
                // A listed file is watched through its folder.
                root(ModelRootKind::Folder, &present.join("file.gguf")),
                ModelRoot {
                    enabled: false,
                    ..root(ModelRootKind::Folder, &temporary.path().join("disabled"))
                },
                root(
                    ModelRootKind::Ollama,
                    &temporary.path().join("missing/models"),
                ),
            ],
            drafters: vec![DrafterAttachment {
                model_id: "local:file:aaaaaaaaaaaa".parse().unwrap(),
                drafter: DrafterChoice::Reference {
                    reference: DrafterReference::Local {
                        path: drafters.join("drafter.gguf"),
                    },
                },
            }],
            ..LocalModelsConfiguration::default()
        };
        let targets = crate::local_watch::watch_targets(&configuration);
        let watched = targets
            .iter()
            .map(|target| (target.path.clone(), target.recursive))
            .collect::<BTreeSet<_>>();
        assert_eq!(
            watched,
            BTreeSet::from([
                (present.clone(), true),
                (present.clone(), false),
                (drafters.clone(), false),
                (temporary.path().to_path_buf(), false),
            ])
        );
    }

    /// Listing the catalog never takes the installed-package lock again while it holds it: the
    /// standard library's lock queues a reader behind a waiting writer, so a second read while a
    /// reconciliation waits to publish would block every reader and that writer for good.
    #[tokio::test(flavor = "multi_thread")]
    async fn listing_the_catalog_while_the_inventory_publishes_does_not_deadlock() {
        let fixture = Fixture::new().await;
        let cache = fixture.root.join("hf");
        publish_hf_cache(
            &cache,
            "owner/Model-GGUF",
            &"a".repeat(40),
            &[("Model-Q4_K_M.gguf", model_bytes("model"))],
        );
        fixture
            .apply(roots(vec![root(ModelRootKind::HuggingFaceCache, &cache)]))
            .await;
        let (done, finished) = std::sync::mpsc::channel();
        let lister = {
            let resolver = Arc::clone(&fixture.resolver);
            let done = done.clone();
            std::thread::spawn(move || {
                for _ in 0..20_000 {
                    let _ = resolver.explore_snapshot();
                    resolver.local_models_snapshot().unwrap();
                }
                let _ = done.send(());
            })
        };
        let publisher = {
            let resolver = Arc::clone(&fixture.resolver);
            std::thread::spawn(move || {
                let snapshot = resolver.inventory.installed_packages.read().unwrap().clone();
                for _ in 0..20_000 {
                    *resolver.inventory.installed_packages.write().unwrap() = snapshot.clone();
                }
                let _ = done.send(());
            })
        };
        for _ in 0..2 {
            finished
                .recv_timeout(Duration::from_secs(20))
                .expect("listing local/explore and publishing the inventory deadlocked");
        }
        lister.join().unwrap();
        publisher.join().unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_retired_catalog_model_remains_listed_servable_and_removable() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;

        let fixture = Fixture::new().await;
        let repository = "openbmb/MiniCPM5-1B-GGUF";
        let commit = "3".repeat(40);
        let file = "MiniCPM5-1B-Q4_K_M.gguf";
        let snapshot = publish_managed(
            &fixture.store,
            repository,
            &commit,
            &[(file, model_bytes("MiniCPM5-1B"))],
        );
        fixture.apply(LocalModelsConfiguration::default()).await;
        let target = fixture.inventory().list_installed().await.unwrap().packages[0]
            .package
            .clone();
        let custom_id: ModelId = format!("hf:{repository}/{file}").parse().unwrap();
        let retired_catalog_id = "minicpm5-1b:gguf:q4";

        // Seed a pre-upgrade `catalog-affiliations.json` (v0.3.14 format).
        let affiliations_path = fixture.store.join("catalog-affiliations.json");
        let affiliations_json = serde_json::json!({
            "affiliations": [{
                "packageId": target.id.0.clone(),
                "role": "Target",
                "modelId": "minicpm5-1b",
                "variantId": "gguf:q4"
            }]
        });
        let raw_affiliations = serde_json::to_string_pretty(&affiliations_json).unwrap();
        fs::write(&affiliations_path, &raw_affiliations).unwrap();

        let fixture = fixture.restart(Vec::new()).await;
        let listed = fixture.apply(LocalModelsConfiguration::default()).await;
        assert_eq!(ids(&listed.models), [custom_id.to_string()]);
        let model = &listed.models[0];
        assert_eq!(model.legacy_aliases, [retired_catalog_id]);
        assert_eq!(
            model.origin,
            LocalModelOrigin::Added {
                repository: HuggingFaceRepositoryId::new(repository).unwrap(),
                commit: commit.clone(),
            }
        );
        assert!(matches!(
            &model.state,
            LocalModelState::Ready {
                installation: ResolvedModelInstallation::Resolved {
                    ownership: ModelInstallationOwnership::Magnitude,
                    ..
                },
                ..
            }
        ));
        assert_eq!(
            fixture.resolver.resolve_model_id(retired_catalog_id).unwrap(),
            custom_id
        );
        assert!(fixture.resolver.serving_configuration(&custom_id).is_ok());

        let removal = fixture.local.remove_local(&custom_id).await.unwrap();
        assert!(removal.removed);
        assert!(removal.freed_bytes > 0);
        assert!(!snapshot.join(file).exists());
        let after = fixture.local.refresh_local().await.unwrap();
        assert!(after.models.is_empty());
        assert_eq!(fs::read_to_string(&affiliations_path).unwrap(), raw_affiliations);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_retired_catalog_model_with_unsupported_architecture_stays_visible_and_removable() {
        let fixture = Fixture::new().await;
        let repository = "owner/RetiredArch-GGUF";
        let commit = "4".repeat(40);
        let file = "RetiredArch-Q4_K_M.gguf";
        let bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("retired_arch")),
                ("general.name", Meta::Str("RetiredArch")),
            ],
            &["token_embd.weight", "blk.0.attn_q.weight"],
        );
        let snapshot = publish_managed(&fixture.store, repository, &commit, &[(file, bytes)]);
        let custom_id: ModelId = format!("hf:{repository}/{file}").parse().unwrap();

        let fixture = fixture.restart(Vec::new()).await;
        let listed = fixture.apply(LocalModelsConfiguration::default()).await;
        assert_eq!(ids(&listed.models), [custom_id.to_string()]);
        assert_eq!(
            listed.models[0].origin,
            LocalModelOrigin::Added {
                repository: HuggingFaceRepositoryId::new(repository).unwrap(),
                commit,
            }
        );

        let removal = fixture.local.remove_local(&custom_id).await.unwrap();
        assert!(removal.removed && removal.freed_bytes > 0);
        assert!(!snapshot.join(file).exists());
        assert!(fixture.local.refresh_local().await.unwrap().models.is_empty());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_retired_catalog_model_also_in_hf_cache_has_mixed_ownership_and_keeps_external_copy_on_remove() {
        let fixture = Fixture::new().await;
        let repository = "openbmb/MiniCPM5-1B-GGUF";
        let commit = "5".repeat(40);
        let file = "MiniCPM5-1B-Q4_K_M.gguf";
        let bytes = model_bytes("MiniCPM5-1B");
        let managed = publish_managed(&fixture.store, repository, &commit, &[(file, bytes.clone())]);
        let cache = fixture.root.join("hf");
        let external = publish_hf_cache(&cache, repository, &commit, &[(file, bytes)]);
        let custom_id: ModelId = format!("hf:{repository}/{file}").parse().unwrap();

        let fixture = fixture.restart(Vec::new()).await;
        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::HuggingFaceCache, &cache)]))
            .await;
        assert_eq!(ids(&listed.models), [custom_id.to_string()]);
        assert!(matches!(
            &listed.models[0].state,
            LocalModelState::Ready {
                installation: ResolvedModelInstallation::Resolved {
                    ownership: ModelInstallationOwnership::Mixed,
                    ..
                },
                ..
            }
        ));

        let removal = fixture.local.remove_local(&custom_id).await.unwrap();
        assert!(removal.removed && removal.freed_bytes > 0);
        assert!(!managed.join(file).exists());
        assert!(external.join(file).exists());
        let after = fixture.local.refresh_local().await.unwrap();
        assert_eq!(ids(&after.models), [custom_id.to_string()]);
        assert_eq!(
            after.models[0].origin,
            LocalModelOrigin::Found {
                source: FoundSource::HuggingFaceCache,
            }
        );
    }

    #[tokio::test]
    async fn withheld_drafter_reports_reason_and_preserves_manual_override() {
        struct WithheldDoesNotFit(DrafterReference);

        impl CustomModelEnrichment for WithheldDoesNotFit {
            fn enrich(&self, _model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
                CustomModelEnrichmentResult {
                    drafter_withheld_reason: Some(DrafterWithheldReason::DoesNotFit),
                    chosen: Some(bound(self.0.clone(), SpeculativeMethod::DFlash2)),
                    ..CustomModelEnrichmentResult::default()
                }
            }
        }

        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        let target_path = folder.join("target.gguf");
        let drafter_path = folder.join("drafter.gguf");
        write_model(&target_path, "target");
        write_dflash_drafter(&drafter_path, "drafter");
        let id = local_id(&target_path);
        let reference = DrafterReference::Local {
            path: drafter_path.clone(),
        };
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(WithheldDoesNotFit(reference.clone())));

        let listed = fixture
            .apply(roots(vec![root(ModelRootKind::Folder, &folder)]))
            .await;
        let model = listed
            .models
            .iter()
            .find(|model| model.model_id == id)
            .expect("listed model");
        assert!(model.drafter_withheld);
        assert_eq!(
            model.drafter_withheld_reason,
            Some(DrafterWithheldReason::DoesNotFit)
        );
        assert!(model.drafter.is_none());
        assert_eq!(
            fixture.resolver.model_drafter_withheld_reason(&id),
            Some(DrafterWithheldReason::DoesNotFit)
        );
        assert!(matches!(
            fixture.resolver.serving_configuration(&id).unwrap().bundle,
            ServableModelBundle::Standalone { .. }
        ));

        // Manual override still attaches the drafter and clears withheld state.
        let mut config = fixture.local.configuration().await.unwrap();
        config.drafters.push(DrafterAttachment {
            model_id: id.clone(),
            drafter: DrafterChoice::Reference {
                reference: reference.clone(),
            },
        });
        let overridden = fixture.apply(config).await;
        let model = overridden
            .models
            .iter()
            .find(|model| model.model_id == id)
            .expect("overridden model");
        assert!(!model.drafter_withheld);
        assert_eq!(model.drafter_withheld_reason, None);
        assert_eq!(
            model.drafter.as_ref().map(|d| (&d.reference, &d.state)),
            Some((&reference, &AttachedDrafterState::Ready))
        );
        assert!(matches!(
            fixture.resolver.serving_configuration(&id).unwrap().bundle,
            ServableModelBundle::SpeculativeDecoding { .. }
        ));
    }

    #[tokio::test]
    async fn serving_selection_retries_when_the_drafter_changes_during_the_verdict() {
        let fixture = Fixture::new().await;
        let folder = fixture.root.join("models");
        let target = folder.join("target.gguf");
        let drafter = folder.join("drafter.gguf");
        write_model(&target, "target");
        write_dflash_drafter(&drafter, "drafter");
        let model_id = local_id(&target);
        let reference = DrafterReference::Local { path: drafter };
        fixture
            .resolver
            .set_custom_model_enrichment(judges(reference.clone(), SpeculativeMethod::DFlash2));

        let mut configuration = roots(vec![root(ModelRootKind::Folder, &folder)]);
        let manual_drafter = DrafterChoice::Reference { reference };
        configuration.drafters.push(DrafterAttachment {
            model_id: model_id.clone(),
            drafter: manual_drafter.clone(),
        });
        fixture.apply(configuration.clone()).await;
        configuration.drafters[0].drafter = DrafterChoice::None;
        let fixed_context = ContextChoice::Fixed { tokens: 32_768 };
        configuration.contexts.push(ContextAttachment {
            model_id: model_id.clone(),
            context: fixed_context,
        });

        let resolver = Arc::clone(&fixture.resolver);
        let runtime = tokio::runtime::Handle::current();
        let selected = tokio::task::spawn_blocking(move || {
            let mut next_configuration = Some(configuration);
            resolver.with_current_serving_model(&model_id, |snapshot| {
                if let Some(configuration) = next_configuration.take() {
                    assert!(matches!(
                        snapshot.configuration.bundle,
                        ServableModelBundle::SpeculativeDecoding { .. }
                    ));
                    assert_eq!(snapshot.drafter_choice, manual_drafter);
                    assert_eq!(snapshot.context_choice, ContextChoice::Auto);
                    // The settings are already visible to requests, before local-model listeners
                    // are notified through the resolver. A matching old verdict must be discarded.
                    assert!(
                        runtime
                            .block_on(resolver.inventory.configure_local_models(configuration))
                            .unwrap()
                    );
                }
                snapshot
            })
        })
        .await
        .unwrap()
        .unwrap();

        assert!(matches!(
            selected.configuration.bundle,
            ServableModelBundle::Standalone { .. }
        ));
        assert_eq!(selected.drafter_choice, DrafterChoice::None);
        assert_eq!(selected.context_choice, fixed_context);
    }

    #[tokio::test]
    async fn not_installed_added_explore_model_falls_through_to_explore_drafter_withheld_reason() {
        struct ExploreWithheld(ModelId);
        impl CustomModelEnrichment for ExploreWithheld {
            fn enrich(&self, _: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
                CustomModelEnrichmentResult::default()
            }

            fn explore_drafter_withheld_reason(
                &self,
                model_id: &ModelId,
                _context_choice: ContextChoice,
                _vision_choice: VisionChoice,
            ) -> Option<DrafterWithheldReason> {
                (*model_id == self.0).then_some(DrafterWithheldReason::DoesNotFit)
            }
        }

        let fixture = Fixture::new().await;
        let pending = added(
            "owner/explore-GGUF",
            "model-Q4_K_M.gguf",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        );
        let id: ModelId = "hf:owner/explore-GGUF/model-Q4_K_M.gguf"
            .parse()
            .expect("model ID");
        fixture
            .resolver
            .set_custom_model_enrichment(Arc::new(ExploreWithheld(id.clone())));

        let mut config = fixture.local.configuration().await.unwrap();
        config.added.push(pending);
        let listed = fixture.apply(config).await;
        let model = listed
            .models
            .iter()
            .find(|model| model.model_id == id)
            .expect("not-installed added model");
        assert!(matches!(model.state, LocalModelState::NotInstalled));
        assert!(!model.drafter_withheld);
        assert_eq!(
            fixture.resolver.model_drafter_withheld_reason(&id),
            Some(DrafterWithheldReason::DoesNotFit)
        );
    }
}
