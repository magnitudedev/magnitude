use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use futures_util::future::BoxFuture;
use magnitude_service_contracts::models::{
    InstalledModelPackage, InstalledModelPackages, InstalledModelPackagesResponse,
    LocalModelsConfiguration, ModelBundleInput, ModelFailure, ModelFile, ModelFileId,
    ModelFileRelationship, ModelFileRole, ModelId, ModelPackage, ModelPackageId,
    ModelPackageInstallationOrigin, ModelPackageOperand, ModelPackageProperties,
    ModelPackageSource, ModelServingConfiguration, PackageValidation, ResolvedServableModelBundle,
    ServableModelBundle,
};
use magnitude_service_contracts::{
    ComponentRelationship, ComponentRole, ContentIdentity, ExternalOrigin, HubCacheOwner,
    InventoryError, InventoryModel, InventoryProperties, ModelAvailability, ModelComponent,
    ModelLocation, ModelPreviewComponentSource, ModelPreviewSource, ModelSource,
    ResolvedModel,
};
use sha2::{Digest, Sha256};

use crate::cache::{CachedModelAssessment, ModelIndexKind};
use crate::inventory::{
    InstalledPackageRecord, InstalledPackageSnapshot, ManagedModelStore, UnreadableDirectory,
    catalog_projector_package, catalog_target, origin_precedence,
};

/// Resolved boxed ([`ManagedModelStore::resolve_package_operand`]): a package
/// and its model are kilobytes, which each result and step of a bundle's
/// resolution would otherwise copy through its future.
struct ResolvedPackageOperand {
    package: ModelPackage,
    model: ResolvedModel,
    /// What keeps what it resolved there while the resolution lives: the readers' hold of
    /// Magnitude's files of it ([`crate::store_fs::Readers::hold`]), or a preview's workspace.
    resolution_guard: Option<Box<dyn Send + Sync>>,
}

/// Private structural fingerprint used only by ICN's material caches and work coordination.
#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(transparent)]
pub struct ServableModelBundleKey(pub String);

#[derive(Debug)]
pub(crate) struct ValidatedModelPackage {
    pub(crate) package: ModelPackage,
    pub(crate) validation: PackageValidation,
    pub(crate) primary: Option<PrimaryEvidence>,
}

/// Header facts of a package's primary weights file that local-model identity and lineage need.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PrimaryEvidence {
    pub(crate) header_digest: String,
    pub(crate) local_digest: Option<String>,
    pub(crate) tensors: crate::gguf::GgufTensors,
    pub(crate) name: Option<String>,
    pub(crate) architecture: Option<String>,
    pub(crate) base_models: Vec<crate::gguf::GgufBaseModel>,
    #[serde(default)]
    pub(crate) license: Option<String>,
    #[serde(default)]
    pub(crate) quantization: Option<String>,
    pub(crate) file_type: Option<String>,
    #[serde(default)]
    pub(crate) tags: Vec<String>,
}

impl PrimaryEvidence {
    fn with_local_digest(mut self, local_digest: Option<String>) -> Self {
        self.local_digest = local_digest;
        self
    }

    /// The `local:` ID of the model this file is the first shard of.
    pub(crate) fn local_model_id(&self) -> Option<ModelId> {
        crate::gguf::local_model_id(
            self.local_digest.as_deref()?,
            self.name.as_deref(),
            self.architecture.as_deref(),
            self.file_type.as_deref(),
        )
        .ok()
    }

    pub(crate) fn role(
        &self,
        architectures: &crate::candidate_files::RecognizedArchitectures,
    ) -> crate::gguf::GgufRole {
        crate::gguf::role(
            self.architecture.as_deref(),
            &self.tags,
            self.tensors,
            architectures,
        )
    }

    fn from_inspection(inspection: &crate::gguf::GgufInspection) -> Self {
        Self {
            header_digest: inspection.header_digest.clone(),
            local_digest: None,
            tensors: inspection.tensors,
            name: inspection.name.clone(),
            architecture: inspection.architecture.clone(),
            base_models: inspection.base_models.clone(),
            license: inspection.license.clone(),
            quantization: inspection.quantization.clone(),
            file_type: inspection.file_type.clone(),
            tags: inspection.tags.clone(),
        }
    }
}

/// The file identity of external content whose SHA-256 is unknown: its content sample (header,
/// length, and both ends of its tensor data), so files sharing a header but not their weights are
/// different files, never one package served from either. Without a sample it is the header
/// digest and size. Building a package never reads all of a file's tensor data.
fn inspected_file_digest(
    header_digest: &str,
    content_sample: Option<&str>,
    size_bytes: u64,
) -> String {
    let mut digest = Sha256::new();
    match content_sample {
        Some(sample) => {
            digest.update(b"magnitude-sampled-file-v1\0");
            digest.update(sample.as_bytes());
        }
        None => {
            digest.update(b"magnitude-header-file-v1\0");
            digest.update(header_digest.as_bytes());
        }
    }
    digest.update(b"\0");
    digest.update(size_bytes.to_le_bytes());
    format!("{:x}", digest.finalize())
}

/// The file identity of external content that cannot be inspected: its observed identity, so an
/// unreadable file still forms one stable, invalid package.
fn unreadable_file_digest(content: &ContentIdentity, size_bytes: u64) -> String {
    let mut digest = Sha256::new();
    digest.update(b"magnitude-unreadable-file-v1\0");
    digest.update(serde_json::to_vec(content).unwrap_or_default());
    digest.update(size_bytes.to_le_bytes());
    format!("{:x}", digest.finalize())
}

fn file_id(sha256: &str) -> ModelFileId {
    ModelFileId(format!("file_{sha256}"))
}

fn ordered_weight_inspections(
    inspected: &[(ComponentRole, Option<u32>, crate::gguf::GgufInspection)],
) -> Vec<&crate::gguf::GgufInspection> {
    let mut weights = inspected
        .iter()
        .filter(|(role, _, _)| matches!(role, ComponentRole::Weights | ComponentRole::Shard))
        .map(|(_, shard_index, inspection)| (*shard_index, inspection))
        .collect::<Vec<_>>();
    weights.sort_by_key(|(shard_index, _)| *shard_index);
    weights.into_iter().map(|(_, inspection)| inspection).collect()
}

fn intrinsic_target_identity(
    inspected: &[(ComponentRole, Option<u32>, crate::gguf::GgufInspection)],
) -> (Option<String>, Option<String>) {
    let weights = ordered_weight_inspections(inspected);
    let model_ids = weights
        .iter()
        .filter_map(|inspection| inspection.name.clone())
        .collect::<BTreeSet<_>>();
    let declared_file_types = weights
        .iter()
        .filter_map(|inspection| inspection.body_weights.declared_file_type)
        .collect::<BTreeSet<_>>();
    let quality = crate::gguf::quantization_for_shards(weights.iter().copied()).0;
    let complete =
        !weights.is_empty() && model_ids.len() == 1 && declared_file_types.len() <= 1 && quality.is_some();
    if !complete {
        return (None, None);
    }
    (model_ids.into_iter().next(), quality)
}

/// What a GGUF package intrinsically is, as its weights' headers declare it: the model they name,
/// the architecture they are built on and the quantization they hold. The architecture belongs to
/// it: a drafter (DFlash, DSpark, EAGLE) is published under its target's name and quantization, and
/// only its architecture says it is not that model. Release catalog targets carry the same
/// properties, read from their headers when the catalog is built.
#[derive(Clone, Copy, PartialEq, Eq)]
struct IntrinsicIdentity<'a> {
    model: &'a str,
    architecture: &'a str,
    quality: &'a str,
}

impl std::fmt::Display for IntrinsicIdentity<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "({}, {}, {})", self.model, self.architecture, self.quality)
    }
}

impl<'a> IntrinsicIdentity<'a> {
    fn of(properties: &'a ModelPackageProperties) -> Option<Self> {
        Some(Self {
            model: properties.intrinsic_model_id.as_deref()?,
            architecture: properties.architecture.as_str(),
            quality: properties.intrinsic_quality_id.as_deref()?,
        })
    }
}

fn package_properties(
    resolved: &ResolvedModel,
    inspections: &[(ComponentRole, Option<u32>, crate::gguf::GgufInspection)],
    split_quantization: (Option<String>, Option<String>),
) -> ModelPackageProperties {
    let properties = &resolved.model.properties;
    let (intrinsic_model_id, intrinsic_quality_id) = intrinsic_target_identity(inspections);
    let (combined_quantization, combined_quantization_name) = split_quantization;
    match properties {
        InventoryProperties::Inspected {
            architecture,
            quantization,
            quantization_name,
            training_context_length,
            ..
        } => ModelPackageProperties {
            format: "gguf".to_owned(),
            quantization: combined_quantization
                .or_else(|| quantization.clone())
                .unwrap_or_else(|| "unknown".to_owned()),
            quantization_name: combined_quantization_name
                .or_else(|| quantization_name.clone())
                .unwrap_or_else(|| "unknown".to_owned()),
            architecture: architecture.clone().unwrap_or_else(|| "unknown".to_owned()),
            maximum_context_length: *training_context_length,
            intrinsic_model_id,
            intrinsic_quality_id,
        },
        InventoryProperties::Pending | InventoryProperties::Unavailable { .. } => {
            ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "unknown".to_owned(),
                maximum_context_length: None,
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            }
        }
    }
}

fn package_source(model: &InventoryModel, resolved: &ResolvedModel) -> ModelPackageSource {
    match &model.source {
        ModelSource::HuggingFace {
            repository, commit, ..
        } => ModelPackageSource::HuggingFace {
            repository: repository.clone(),
            revision: commit.clone(),
        },
        ModelSource::Local { .. } => {
            let root =
                match &model.location {
                    ModelLocation::Directory { root, .. }
                    | ModelLocation::External { root, .. } => root.clone(),
                    ModelLocation::File { path, .. } => path
                        .parent()
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from(".")),
                    ModelLocation::MagnitudeCache { .. }
                    | ModelLocation::HuggingFaceCache { .. } => resolved
                        .components
                        .first()
                        .and_then(|component| component.path.parent())
                        .map(Path::to_path_buf)
                        .unwrap_or_else(|| PathBuf::from(".")),
                };
            ModelPackageSource::Local { path: root }
        }
    }
}

pub fn canonical_package_id(
    files: &[ModelFile],
    relationships: &[ModelFileRelationship],
) -> ModelPackageId {
    let mut digest = Sha256::new();
    digest.update(b"magnitude-model-package-v1\0");
    for file in files {
        digest.update(file.id.0.as_bytes());
        digest.update(b"\0");
        digest.update(format!("{:?}", file.role).as_bytes());
        digest.update(b"\0");
    }
    for relationship in relationships {
        digest.update(format!("{relationship:?}").as_bytes());
        digest.update(b"\0");
    }
    ModelPackageId(format!("package_{:x}", digest.finalize()))
}

/// Private implementation fingerprint for an exact derived serving configuration.
/// This is never a model identity and must not cross the ICN boundary.
pub fn serving_configuration_fingerprint(
    bundle_key: &ServableModelBundleKey,
    configuration: &ModelServingConfiguration,
) -> String {
    let mut digest = Sha256::new();
    digest.update(bundle_key.0.as_bytes());
    digest.update(configuration.profile.context_length.to_le_bytes());
    if let Some(tokens) = configuration.image_tokens {
        digest.update(tokens.get().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn package_relationship(
    relationship: &ComponentRelationship,
    ids_by_declared_path: &BTreeMap<PathBuf, ModelFileId>,
) -> Option<ModelFileRelationship> {
    match relationship {
        ComponentRelationship::ProjectorFor { projector, model } => {
            Some(ModelFileRelationship::ProjectorFor {
                projector_file_id: ids_by_declared_path.get(projector)?.clone(),
                weights_file_id: ids_by_declared_path.get(model)?.clone(),
            })
        }
        ComponentRelationship::MtpFor { mtp, model } => Some(ModelFileRelationship::MtpFor {
            mtp_file_id: ids_by_declared_path.get(mtp)?.clone(),
            weights_file_id: ids_by_declared_path.get(model)?.clone(),
        }),
        ComponentRelationship::DraftFor {
            draft,
            model,
            method,
        } => Some(ModelFileRelationship::DraftFor {
            draft_file_id: ids_by_declared_path.get(draft)?.clone(),
            weights_file_id: ids_by_declared_path.get(model)?.clone(),
            method: method.clone(),
        }),
    }
}

/// Builds a resolved model's package. `catalog_sha256` names the Hub SHA-256 of a file whose blob
/// name gives none (a Hugging Face cache written without symlinks keeps plain copies in its
/// snapshots) when a catalog file is that exact file.
fn package_from_resolved_with(
    resolved: &ResolvedModel,
    inspect: impl Fn(&Path, &ContentIdentity) -> Option<crate::gguf::GgufInspection>,
    catalog_sha256: impl Fn(&ModelPackageSource, &ModelComponent, &str) -> Option<String>,
) -> Result<
    (
        ModelPackage,
        Option<crate::gguf::GgufInspection>,
        Option<String>,
    ),
    InventoryError,
> {
    let model = &resolved.model;
    let source = package_source(model, resolved);
    let declared_components = model.location.components();
    if declared_components.len() != resolved.components.len() {
        return Err(InventoryError::Integrity(format!(
            "resolved model {} has {} declared components but {} resolved components",
            model.id.0,
            declared_components.len(),
            resolved.components.len(),
        )));
    }

    let mut files = Vec::with_capacity(declared_components.len());
    let mut ids_by_declared_path = BTreeMap::new();
    let mut inspections = Vec::new();
    let mut samples = Vec::new();
    for (declared, resolved_component) in declared_components.iter().zip(&resolved.components) {
        let absolute = resolved_component.path.as_path();
        let inspection = matches!(model.properties, InventoryProperties::Inspected { .. })
            .then(|| inspect(absolute, &declared.content))
            .flatten();
        if let Some(inspection) = inspection.as_ref() {
            inspections.push((
                declared.role.clone(),
                declared.shard_index,
                inspection.clone(),
            ));
        }
        if matches!(declared.role, ComponentRole::Weights | ComponentRole::Shard) {
            samples.push((
                declared.shard_index,
                inspection
                    .as_ref()
                    .and_then(|inspection| inspection.content_sample.clone()),
            ));
        }
        let sha256 = match &declared.content {
            ContentIdentity::Sha256 { value }
                if value.len() == 64
                    && value
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)) =>
            {
                value.clone()
            }
            content => match inspection.as_ref() {
                Some(inspection) => catalog_sha256(&source, declared, &inspection.header_digest)
                    .unwrap_or_else(|| {
                        inspected_file_digest(
                            &inspection.header_digest,
                            inspection.content_sample.as_deref(),
                            declared.size_bytes,
                        )
                    }),
                None => unreadable_file_digest(content, declared.size_bytes),
            },
        };
        let id = file_id(&sha256);
        ids_by_declared_path.insert(declared.path.clone(), id.clone());
        files.push(ModelFile {
            id,
            path: declared.path.clone(),
            role: match declared.role {
                ComponentRole::Weights | ComponentRole::Shard => ModelFileRole::Weights,
                ComponentRole::Projector => ModelFileRole::Projector,
                ComponentRole::Draft => ModelFileRole::Draft,
                ComponentRole::Mtp => ModelFileRole::Mtp,
                ComponentRole::Auxiliary => ModelFileRole::Auxiliary,
            },
            size_bytes: declared.size_bytes,
            tensor_storage_bytes: inspection.map(|inspection| inspection.tensor_storage_bytes),
            sha256,
        });
    }
    files.sort_by(|left, right| left.path.cmp(&right.path));

    let shard_count = shard_count(
        model
            .location
            .components()
            .iter()
            .map(|component| component.shard_index),
    );
    let mut relationships = Vec::new();
    for component in model.location.components() {
        let Some(file_id) = ids_by_declared_path.get(&component.path).cloned() else {
            continue;
        };
        if let Some(index) = component.shard_index {
            relationships.push(ModelFileRelationship::Shard {
                file_id: file_id.clone(),
                index,
                count: shard_count.max(1),
            });
        }
        if let Some(relationship) = component
            .relationship
            .as_ref()
            .and_then(|relationship| package_relationship(relationship, &ids_by_declared_path))
        {
            relationships.push(relationship);
        }
    }
    relationships.sort_by_key(|relationship| format!("{relationship:?}"));
    let weight_inspections = ordered_weight_inspections(&inspections);
    let split_quantization = crate::gguf::quantization_for_shards(weight_inspections.iter().copied());
    let properties = package_properties(resolved, &inspections, split_quantization.clone());
    let id = canonical_package_id(&files, &relationships);
    let primary = weight_inspections.first().map(|inspection| {
        let mut primary = (*inspection).clone();
        if split_quantization.0.is_some() {
            primary.quantization = split_quantization.0;
            primary.quantization_name = split_quantization.1;
        }
        primary
    });
    samples.sort_by_key(|(index, _)| *index);
    let local_digest = samples
        .into_iter()
        .map(|(_, sample)| sample)
        .collect::<Option<Vec<_>>>()
        .filter(|samples| !samples.is_empty())
        .map(|samples| crate::gguf::local_model_digest(samples.iter().map(String::as_str)));
    Ok((
        ModelPackage {
            id,
            source,
            files,
            relationships,
            properties,
        },
        primary,
        local_digest,
    ))
}

fn shard_count(indices: impl IntoIterator<Item = Option<u32>>) -> u32 {
    indices.into_iter().flatten().max().unwrap_or(0)
}

fn invalid_package_validation(code: &str, message: impl Into<String>) -> PackageValidation {
    PackageValidation::Invalid {
        failure: ModelFailure {
            code: code.to_owned(),
            message: message.into(),
            retryable: false,
        },
    }
}

fn package_validation_for(model: &InventoryModel, package: &ModelPackage) -> PackageValidation {
    match &model.availability {
        ModelAvailability::InvalidArtifact { code, message, .. } => {
            return PackageValidation::Invalid {
                failure: ModelFailure {
                    code: code.clone(),
                    message: message.clone(),
                    retryable: false,
                },
            };
        }
        ModelAvailability::IncompatibleArtifact { code, message, .. } => {
            return PackageValidation::Unsupported {
                failure: ModelFailure {
                    code: code.clone(),
                    message: message.clone(),
                    retryable: false,
                },
            };
        }
        ModelAvailability::Available { .. }
        | ModelAvailability::Downloading { .. }
        | ModelAvailability::Interrupted { .. } => {}
    }

    match &model.properties {
        InventoryProperties::Pending => PackageValidation::Pending,
        InventoryProperties::Unavailable { reason } => PackageValidation::Invalid {
            failure: ModelFailure {
                code: "inspection_unavailable".to_owned(),
                message: reason.clone(),
                retryable: true,
            },
        },
        InventoryProperties::Inspected { .. } => {
            let projectors = package
                .files
                .iter()
                .filter(|file| file.role == ModelFileRole::Projector)
                .collect::<Vec<_>>();
            match projectors.as_slice() {
                [] => {}
                // A projector package holds only the projector of a target found elsewhere.
                [_] if package.files.len() == 1 => {}
                [projector] => {
                    let related_to_weights = package.relationships.iter().any(|relationship| {
                        matches!(
                            relationship,
                            ModelFileRelationship::ProjectorFor {
                                projector_file_id,
                                weights_file_id,
                            } if projector_file_id == &projector.id
                                && package.files.iter().any(|file| {
                                    file.id == *weights_file_id && file.role == ModelFileRole::Weights
                                })
                        )
                    });
                    if !related_to_weights {
                        return invalid_package_validation(
                            "invalid_projector_relationship",
                            "the multimodal projector is not related to package weights",
                        );
                    }
                }
                _ => {
                    return invalid_package_validation(
                        "ambiguous_projector_components",
                        "a model package may contain at most one multimodal projector",
                    );
                }
            }
            PackageValidation::Valid
        }
    }
}

fn validated_package_from_resolved_with(
    resolved: &ResolvedModel,
    inspect_gguf: impl Fn(&Path, &ContentIdentity) -> Option<crate::gguf::GgufInspection>,
    catalog_sha256: impl Fn(&ModelPackageSource, &ModelComponent, &str) -> Option<String>,
) -> Result<ValidatedModelPackage, InventoryError> {
    let (package, primary, local_digest) =
        package_from_resolved_with(resolved, inspect_gguf, catalog_sha256)?;
    let validation = package_validation_for(&resolved.model, &package);
    Ok(ValidatedModelPackage {
        package,
        validation,
        primary: primary.map(|inspection| {
            PrimaryEvidence::from_inspection(&inspection).with_local_digest(local_digest)
        }),
    })
}

pub(crate) fn validated_package_from_resolved(
    resolved: &ResolvedModel,
) -> Result<ValidatedModelPackage, InventoryError> {
    validated_package_from_resolved_with(
        resolved,
        |path, _| crate::gguf::inspect_complete(path).ok(),
        |_, _, _| None,
    )
}

/// The package a header-only preview describes. Its files hold headers and no weights, so they are
/// inspected apart from the inspection cache, which is keyed by content: a preview's content sample
/// (read from zeros) must never stand in for the downloaded file's with the same SHA-256.
pub(crate) fn preview_package(resolved: &ResolvedModel) -> Result<ModelPackage, InventoryError> {
    validated_package_from_resolved(resolved).map(|validated| validated.package)
}

fn installed_path(root: &Path, model: &InventoryModel, resolved: &ResolvedModel) -> PathBuf {
    match &model.location {
        ModelLocation::File { path, .. } => path.clone(),
        _ => crate::service::location_base_path(root, &model.location, &model.source)
            .or_else(|| {
                resolved
                    .components
                    .first()
                    .and_then(|component| component.path.parent())
                    .map(Path::to_path_buf)
            })
            .unwrap_or_default(),
    }
}

/// Who owns an observed occurrence. Only the managed store is Magnitude's; every other location,
/// an imported file and the process's active file are external.
fn installation_origin(location: &ModelLocation) -> ModelPackageInstallationOrigin {
    match location {
        ModelLocation::MagnitudeCache { .. } => ModelPackageInstallationOrigin::Magnitude,
        ModelLocation::HuggingFaceCache { owner, .. } => match owner {
            HubCacheOwner::HuggingFace => ModelPackageInstallationOrigin::HuggingFaceCache,
            HubCacheOwner::LlamaCpp => ModelPackageInstallationOrigin::LlamaCpp,
        },
        ModelLocation::External { origin, .. } => match origin {
            ExternalOrigin::LmStudio { .. } => ModelPackageInstallationOrigin::LmStudio,
            ExternalOrigin::LlamaCpp { .. } => ModelPackageInstallationOrigin::LlamaCpp,
            ExternalOrigin::Ollama { .. } => ModelPackageInstallationOrigin::Ollama,
            ExternalOrigin::Folder => ModelPackageInstallationOrigin::Folder,
        },
        ModelLocation::Directory { .. } | ModelLocation::File { .. } => {
            ModelPackageInstallationOrigin::Folder
        }
    }
}

pub fn servable_model_bundle_key(package_ids: &[&ModelPackageId]) -> ServableModelBundleKey {
    let mut digest = Sha256::new();
    digest.update(b"magnitude-servable-model-bundle-v1\0");
    for package_id in package_ids {
        digest.update(package_id.0.as_bytes());
        digest.update(b"\0");
    }
    ServableModelBundleKey(format!("bundle_{:x}", digest.finalize()))
}

pub fn speculative_servable_model_bundle_key(
    target: &ModelPackageId,
    draft: Option<&ModelPackageId>,
    method: &magnitude_service_contracts::models::SpeculativeMethod,
) -> ServableModelBundleKey {
    let mut digest = Sha256::new();
    digest.update(b"magnitude-servable-model-bundle-v2\0speculative\0");
    digest.update(target.0.as_bytes());
    digest.update(b"\0");
    digest.update(serde_json::to_vec(method).expect("speculative method is serializable"));
    digest.update(b"\0");
    match draft {
        None => digest.update(b"embedded\0"),
        Some(draft) => {
            digest.update(b"separate\0");
            digest.update(draft.0.as_bytes());
            digest.update(b"\0");
        }
    }
    ServableModelBundleKey(format!("bundle_{:x}", digest.finalize()))
}

pub fn servable_model_bundle_key_for_bundle(
    bundle: &ServableModelBundle,
) -> ServableModelBundleKey {
    let base = match bundle {
        ServableModelBundle::Standalone { package, .. } => servable_model_bundle_key(&[&package.id]),
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            method,
            ..
        } => speculative_servable_model_bundle_key(
            &target.id,
            match draft_source {
                magnitude_service_contracts::models::SpeculativeDraftSource::Embedded => None,
                magnitude_service_contracts::models::SpeculativeDraftSource::Separate { draft } => {
                    Some(&draft.id)
                }
            },
            method,
        ),
    };
    if !bundle.vision_enabled() && bundle.target_package().has_projector() {
        let mut digest = Sha256::new();
        digest.update(b"magnitude-servable-model-bundle-no-vision-v1\0");
        digest.update(base.0.as_bytes());
        digest.update(b"\0");
        ServableModelBundleKey(format!("bundle_{:x}", digest.finalize()))
    } else {
        base
    }
}

/// The ID one copy of a model has as a custom model, from that copy alone: `hf:<repository>/<path
/// of its first shard>` for a package whose location records its Hub origin (the Hugging Face
/// cache, a llama.cpp hub cache, Magnitude's store), else its `local:` ID. Copies are never merged
/// across locations: the same bytes outside those locations are `local:`.
pub(crate) fn copy_model_id(
    package: &ModelPackage,
    primary: Option<&PrimaryEvidence>,
) -> Option<ModelId> {
    hub_model_id(package).or_else(|| primary?.local_model_id())
}

fn hub_model_id(package: &ModelPackage) -> Option<ModelId> {
    let ModelPackageSource::HuggingFace { repository, .. } = &package.source else {
        return None;
    };
    let selector = package
        .primary_weights()?
        .path
        .components()
        .map(|component| component.as_os_str().to_str())
        .collect::<Option<Vec<_>>>()?
        .join("/");
    Some(ModelId::hugging_face(
        &magnitude_service_contracts::models::HuggingFaceRepositoryId::new(repository.clone())
            .ok()?,
        &magnitude_service_contracts::models::HuggingFaceArtifactSelector::new(selector).ok()?,
    ))
}

impl InstalledPackageRecord {
    /// This copy's ID as a custom model (see [`copy_model_id`]).
    pub(crate) fn model_id(&self) -> Option<ModelId> {
        copy_model_id(&self.installed.package, self.primary.as_ref())
    }
}

/// Whether `package` holds exactly `target`'s weights: the same Hugging Face repository and commit,
/// and the same weight files by path and content. A projector the package lacks doesn't change
/// what its weights are; the catalog fetches only what is missing.
pub(crate) fn exact_target_weights(target: &ModelPackage, package: &ModelPackage) -> bool {
    let (
        ModelPackageSource::HuggingFace {
            repository: target_repository,
            revision: target_revision,
        },
        ModelPackageSource::HuggingFace {
            repository,
            revision,
        },
    ) = (&target.source, &package.source)
    else {
        return false;
    };
    let weights = |package: &ModelPackage| {
        package
            .files
            .iter()
            .filter(|file| file.role == ModelFileRole::Weights)
            .map(|file| (file.path.clone(), file.id.clone()))
            .collect::<BTreeSet<_>>()
    };
    let target_weights = weights(target);
    target_repository.eq_ignore_ascii_case(repository)
        && target_revision == revision
        && !target_weights.is_empty()
        && target_weights == weights(package)
}

impl ManagedModelStore {
    /// Whether a copy outside Magnitude's store is a found model the configuration hides: by the
    /// ID it has as a found model, or by the Explore model whose exact target it is.
    pub(crate) fn hidden_occurrence(&self, record: &InstalledPackageRecord) -> bool {
        self.local_models_configuration_snapshot()
            .is_ok_and(|configuration| self.hidden_occurrence_in(record, &configuration))
    }

    pub(crate) fn hidden_occurrence_in(
        &self,
        record: &InstalledPackageRecord,
        configuration: &LocalModelsConfiguration,
    ) -> bool {
        if record.installed.origin == ModelPackageInstallationOrigin::Magnitude {
            return false;
        }
        let package = &record.installed.package;
        record
            .model_id()
            .is_some_and(|model_id| configuration.hidden.contains(&model_id))
            || self.config.catalog_models.iter().any(|model| {
                let target = catalog_target(model);
                (target.id == package.id || exact_target_weights(target, package))
                    && configuration
                        .hidden
                        .contains(&crate::catalog::explore_model_id(model))
            })
    }

    pub(crate) fn inspect_package_from_resolved(
        &self,
        resolved: &ResolvedModel,
    ) -> Result<ValidatedModelPackage, InventoryError> {
        validated_package_from_resolved_with(
            resolved,
            |path, content| self.inspect_gguf(path, content),
            |source, component, header_digest| {
                self.catalog_file_sha256(source, component, header_digest)
            },
        )
    }

    /// The Hub SHA-256 of a file found at the same repository, commit and path as a curated
    /// Explore file, with that file's size and header digest.
    fn catalog_file_sha256(
        &self,
        source: &ModelPackageSource,
        component: &ModelComponent,
        header_digest: &str,
    ) -> Option<String> {
        let ModelPackageSource::HuggingFace {
            repository,
            revision,
        } = source
        else {
            return None;
        };
        self.config
            .catalog_models
            .iter()
            .flat_map(|model| {
                let target = catalog_target(model);
                let draft = match &model.configuration.bundle {
                    ServableModelBundle::SpeculativeDecoding {
                        draft_source:
                            magnitude_service_contracts::models::SpeculativeDraftSource::Separate {
                                draft,
                            },
                        ..
                    } => Some(draft),
                    _ => None,
                };
                std::iter::once(target).chain(draft)
            })
            .filter(|package| {
                matches!(
                    &package.source,
                    ModelPackageSource::HuggingFace {
                        repository: catalog_repository,
                        revision: catalog_revision,
                    } if catalog_repository.eq_ignore_ascii_case(repository)
                        && catalog_revision == revision
                )
            })
            .flat_map(|package| &package.files)
            .find(|file| {
                file.path == component.path
                    && file.size_bytes == component.size_bytes
                    && self
                        .config
                        .catalog_header_digests
                        .get(&file.sha256)
                        .is_some_and(|digest| digest == header_digest)
            })
            .map(|file| file.sha256.clone())
    }

    fn gguf_inspection_cache_key(path: &Path, content: &ContentIdentity) -> Option<String> {
        let evidence =
            serde_json::to_vec(&(
                "gguf-inspection-v10",
                crate::gguf::RULES,
                content,
                path.metadata().ok()?.len(),
            ))
                .ok()?;
        Some(format!("gguf_inspection_{:x}", Sha256::digest(evidence)))
    }

    fn inspect_gguf(
        &self,
        path: &Path,
        content: &ContentIdentity,
    ) -> Option<crate::gguf::GgufInspection> {
        let key = Self::gguf_inspection_cache_key(path, content)?;
        if let Some(inspection) = self.cache.read_index(ModelIndexKind::GgufInspection, &key) {
            return Some(inspection);
        }
        let inspection = crate::gguf::inspect_complete(path).ok()?;
        self.cache
            .write_index(ModelIndexKind::GgufInspection, &key, &inspection);
        Some(inspection)
    }

    pub(crate) fn build_installed_package_snapshot(
        &self,
        models: &BTreeMap<magnitude_service_contracts::InventoryEntryId, InventoryModel>,
        unreadable_directories: BTreeSet<UnreadableDirectory>,
    ) -> Result<InstalledPackageSnapshot, InventoryError> {
        let mut records = BTreeMap::new();
        for model in models.values() {
            if !matches!(
                model.availability,
                ModelAvailability::Available { .. }
                    | ModelAvailability::InvalidArtifact { .. }
                    | ModelAvailability::IncompatibleArtifact { .. }
            ) {
                continue;
            }
            let resolved = ResolvedModel {
                components: crate::service::resolve_components(&self.config.root, model)?,
                model: model.clone(),
            };
            let ValidatedModelPackage {
                package,
                validation,
                primary,
            } = self.inspect_package_from_resolved(&resolved)?;
            let record = InstalledPackageRecord {
                installed: InstalledModelPackage {
                    path: installed_path(&self.config.root, model, &resolved),
                    origin: installation_origin(&model.location),
                    validation,
                    package,
                },
                model: model.clone(),
                primary,
            };
            records.insert(model.id.clone(), record);
        }
        Ok(InstalledPackageSnapshot {
            records,
            unreadable_directories,
        })
    }

    #[must_use]
    pub fn read_model_assessment(&self, evidence: &str) -> Option<CachedModelAssessment> {
        if let Some(assessment) = self.model_assessments.read().ok()?.get(evidence).cloned() {
            return Some(assessment);
        }
        let assessment = self.cache.read_model_assessment(evidence)?;
        self.model_assessments
            .write()
            .ok()?
            .insert(evidence.to_owned(), assessment.clone());
        Some(assessment)
    }

    pub fn write_model_assessment(&self, evidence: &str, assessment: &CachedModelAssessment) {
        if let Ok(mut memory) = self.model_assessments.write() {
            memory.insert(evidence.to_owned(), assessment.clone());
        }
        self.cache.write_model_assessment(evidence, assessment);
    }

    #[must_use]
    pub fn read_catalog_facts(&self, evidence: &str) -> Option<crate::cache::CachedCatalogFacts> {
        self.cache.read_catalog_facts(evidence)
    }

    pub fn write_catalog_facts(&self, evidence: &str, facts: &crate::cache::CachedCatalogFacts) {
        self.cache.write_catalog_facts(evidence, facts);
    }

    #[must_use]
    pub fn read_local_model_enrichment(
        &self,
        evidence: &str,
    ) -> Option<crate::cache::CachedLocalModelEnrichment> {
        self.cache.read_local_model_enrichment(evidence)
    }

    pub fn write_local_model_enrichment(
        &self,
        evidence: &str,
        enrichment: &crate::cache::CachedLocalModelEnrichment,
    ) {
        self.cache.write_local_model_enrichment(evidence, enrichment);
    }

    #[must_use]
    pub fn read_explore_drafter_fit(
        &self,
        evidence: &str,
    ) -> Option<crate::cache::CachedExploreDrafterFit> {
        self.cache.read_explore_drafter_fit(evidence)
    }

    pub fn write_explore_drafter_fit(
        &self,
        evidence: &str,
        fit: &crate::cache::CachedExploreDrafterFit,
    ) {
        self.cache.write_explore_drafter_fit(evidence, fit);
    }

    /// Content digest of all currently valid installed packages, used to key derived caches
    /// whose output depends on which drafter/model files are present on this computer.
    #[must_use]
    pub fn installed_packages_digest(&self) -> String {
        let mut hasher = Sha256::new();
        if let Ok(snapshot) = self.installed_packages.read() {
            for (entry_id, record) in &snapshot.records {
                if !matches!(record.installed.validation, PackageValidation::Valid) {
                    continue;
                }
                hasher.update(entry_id.0.as_bytes());
                hasher.update(b"\0");
                hasher.update(record.installed.package.id.0.as_bytes());
                hasher.update(b"\0");
                if let Some(primary) = &record.primary {
                    hasher.update(primary.header_digest.as_bytes());
                }
                hasher.update(b"\0");
                for file in &record.installed.package.files {
                    hasher.update(file.sha256.as_bytes());
                    hasher.update(b":");
                    hasher.update(file.size_bytes.to_le_bytes());
                    hasher.update(b"\0");
                }
                hasher.update(record.model.content_id.0.as_bytes());
                hasher.update(b"\0");
                if let Ok(location) = serde_json::to_string(&record.model.location) {
                    hasher.update(location.as_bytes());
                }
                hasher.update(b"\0");
            }
        }
        format!("{:x}", hasher.finalize())
    }

    #[must_use]
    pub fn read_search_recommendation(
        &self,
        evidence: &str,
    ) -> Option<crate::search_shape::SearchRecommendation> {
        self.cache.read_search_recommendation(evidence)
    }

    pub fn write_search_recommendation(
        &self,
        evidence: &str,
        recommendation: &crate::search_shape::SearchRecommendation,
    ) {
        self.cache.write_search_recommendation(evidence, recommendation);
    }

    pub(crate) fn installed_package_from_snapshot(
        &self,
        package_id: &ModelPackageId,
    ) -> Result<(ModelPackage, ResolvedModel), InventoryError> {
        self.installed_package_where(package_id, |_| true)
    }

    /// What acquiring `package` fetches. A catalog target whose exact weights are found in another
    /// app's location (and not hidden) is acquired as its projector package: the found weights are
    /// never copied into Magnitude's store, and the target is served composed of the two.
    pub(crate) fn acquisition_package(&self, package: ModelPackage) -> Result<ModelPackage, InventoryError> {
        let Some(projector) = catalog_projector_package(&package) else {
            return Ok(package);
        };
        if !self
            .config
            .catalog_models
            .iter()
            .any(|model| catalog_target(model).id == package.id)
        {
            return Ok(package);
        }
        let records = self
            .installed_packages
            .read()
            .map_err(|_| InventoryError::Internal("installed package snapshot lock poisoned".to_owned()))?;
        let installed = records
            .records
            .values()
            .any(|record| record.installed.package.id == package.id);
        let found = records.records.values().any(|record| {
            record.installed.origin != ModelPackageInstallationOrigin::Magnitude
                && !self.hidden_occurrence(record)
                && exact_target_weights(&package, &record.installed.package)
        });
        Ok(if found && !installed { projector } else { package })
    }

    /// The installation an acquisition of `package_id` already has. A hidden found copy is not
    /// one: acquiring the package makes Magnitude's own copy, from that copy's bytes when they
    /// verify (see `local_sources`), and leaves it where it is.
    pub(crate) fn acquired_package_from_snapshot(
        &self,
        package_id: &ModelPackageId,
    ) -> Result<(ModelPackage, ResolvedModel), InventoryError> {
        self.installed_package_where(package_id, |record| !self.hidden_occurrence(record))
    }

    fn installed_package_where(
        &self,
        package_id: &ModelPackageId,
        include: impl Fn(&InstalledPackageRecord) -> bool,
    ) -> Result<(ModelPackage, ResolvedModel), InventoryError> {
        let record = self
            .installed_packages
            .read()
            .map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })?
            .records
            .values()
            .filter(|record| record.installed.package.id == *package_id)
            .filter(|record| include(record))
            .min_by_key(|record| (origin_precedence(record.installed.origin), &record.model.id))
            .cloned()
            .ok_or_else(|| InventoryError::NotFound(package_id.0.clone()))?;
        let resolved = ResolvedModel {
            components: crate::service::resolve_components(&self.config.root, &record.model)
                .map_err(|error| match error {
                    InventoryError::Io(_) => InventoryError::NotFound(package_id.0.clone()),
                    other => other,
                })?,
            model: record.model,
        };
        let observed = self.inspect_package_from_resolved(&resolved)?;
        if observed.package.id != record.installed.package.id {
            return Err(InventoryError::NotFound(package_id.0.clone()));
        }
        Ok((record.installed.package, resolved))
    }

    pub(crate) async fn installed_package(
        &self,
        package_id: &ModelPackageId,
    ) -> Result<(ModelPackage, ResolvedModel), InventoryError> {
        let observed = |store: &Self| match store.installed_package_from_snapshot(package_id) {
            Err(InventoryError::NotFound(_)) => store.composed_catalog_target(package_id),
            observed => observed,
        };
        match observed(self) {
            Ok(installed) => Ok(installed),
            Err(InventoryError::NotFound(_)) => {
                self.ensure_installed_model_inventory().await?;
                observed(self)
            }
            Err(error) => Err(error),
        }
    }

    /// A standalone bundle's resolution. Each kind of bundle resolves in a
    /// future of its own: the bundles and models it builds are kilobytes,
    /// which one future polling both kinds would hold together.
    fn resolve_standalone(
        &self,
        package: ModelPackageOperand,
        vision: magnitude_service_contracts::models::VisionChoice,
    ) -> BoxFuture<'_, Result<ResolvedServableModelBundle, InventoryError>> {
        Box::pin(async move {
            let resolved = self.resolve_package_operand(package).await?;
            let bundle = ServableModelBundle::Standalone {
                package: resolved.package,
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            }
            .with_vision(vision);
            let mut result = ResolvedServableModelBundle::new(bundle, resolved.model, None);
            if let Some(guard) = resolved.resolution_guard {
                result = result.retain_resolution_guard(guard);
            }
            Ok(result)
        })
    }

    /// A speculative-decoding bundle's resolution ([`Self::resolve_standalone`]).
    fn resolve_speculative(
        &self,
        target: ModelPackageOperand,
        draft_source: magnitude_service_contracts::models::SpeculativeDraftSourceInput,
        method: magnitude_service_contracts::models::SpeculativeMethod,
        vision: magnitude_service_contracts::models::VisionChoice,
    ) -> BoxFuture<'_, Result<ResolvedServableModelBundle, InventoryError>> {
        Box::pin(async move {
            let target = self.resolve_package_operand(target).await?;
            let (draft_source, draft_model, draft_guard) = match draft_source {
                magnitude_service_contracts::models::SpeculativeDraftSourceInput::Embedded => (
                    magnitude_service_contracts::models::SpeculativeDraftSource::Embedded,
                    None,
                    None,
                ),
                magnitude_service_contracts::models::SpeculativeDraftSourceInput::Separate {
                    draft,
                } => {
                    let resolved = self.resolve_package_operand(draft).await?;
                    if resolved.package.id == target.package.id {
                        return Err(InventoryError::InvalidRequest(
                            "a separate speculative draft must be distinct from its target"
                                .to_owned(),
                        ));
                    }
                    (
                        magnitude_service_contracts::models::SpeculativeDraftSource::Separate {
                            draft: resolved.package,
                        },
                        Some(resolved.model),
                        resolved.resolution_guard,
                    )
                }
            };
            let bundle = ServableModelBundle::SpeculativeDecoding {
                target: target.package,
                draft_source,
                method,
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            }
            .with_vision(vision);
            let mut result = ResolvedServableModelBundle::new(bundle, target.model, draft_model);
            for guard in [target.resolution_guard, draft_guard].into_iter().flatten() {
                result = result.retain_resolution_guard(guard);
            }
            Ok(result)
        })
    }

    fn resolve_package_operand<'a>(
        &'a self,
        operand: ModelPackageOperand,
    ) -> BoxFuture<'a, Result<Box<ResolvedPackageOperand>, InventoryError>> {
        Box::pin(async move {
            match operand {
                ModelPackageOperand::Installed { package_id } => {
                    let (package, model) = self.installed_package(&package_id).await?;
                    let resolution_guard = self.readers_guard(&model).await?;
                    Ok(Box::new(ResolvedPackageOperand {
                        package,
                        model,
                        resolution_guard,
                    }))
                }
                ModelPackageOperand::SourceBacked { package } => {
                    match self.installed_package(&package.id).await {
                        Ok((package, model)) => {
                            let resolution_guard = self.readers_guard(&model).await?;
                            return Ok(Box::new(ResolvedPackageOperand {
                                package,
                                model,
                                resolution_guard,
                            }));
                        }
                        Err(InventoryError::NotFound(_)) | Err(InventoryError::NotReady(_)) => {}
                        Err(error) => return Err(error),
                    }
                    let ModelPackageSource::HuggingFace {
                        repository,
                        revision,
                    } = &package.source
                    else {
                        return Err(InventoryError::NotReady(package.id.0));
                    };
                    let primary = package.primary_weights().ok_or_else(|| {
                        InventoryError::InvalidRequest(format!(
                            "package {} has no weights",
                            package.id.0
                        ))
                    })?;
                    let mut weight_files = package
                        .files
                        .iter()
                        .filter(|file| file.role == ModelFileRole::Weights)
                        .collect::<Vec<_>>();
                    weight_files.sort_by(|left, right| {
                        let left_shard = package.shard_index(&left.id);
                        let right_shard = package.shard_index(&right.id);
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
                    let shards = weight_files
                        .iter()
                        .map(|file| file.path.clone())
                        .collect::<Vec<_>>();
                    let additional_components = package
                        .files
                        .iter()
                        .filter(|file| file.id != primary.id)
                        .filter_map(|file| {
                            let role = match file.role {
                                ModelFileRole::Projector => {
                                    magnitude_service_contracts::ModelPreviewComponentRole::Projector
                                }
                                ModelFileRole::Draft => {
                                    let method =
                                        package.relationships.iter().find_map(|relationship| {
                                            match relationship {
                                                ModelFileRelationship::DraftFor {
                                                    draft_file_id,
                                                    weights_file_id,
                                                    method,
                                                } if draft_file_id == &file.id
                                                    && weights_file_id == &primary.id =>
                                                {
                                                    Some(method.clone())
                                                }
                                                _ => None,
                                            }
                                        });
                                    let Some(method) = method else {
                                        return Some(Err(InventoryError::InvalidRequest(format!(
                                            "draft file {} has no typed relationship to target {}",
                                            file.id.0, primary.id.0
                                        ))));
                                    };
                                    return Some(Ok(ModelPreviewComponentSource {
                                        path: file.path.clone(),
                                        role: magnitude_service_contracts::ModelPreviewComponentRole::Draft {
                                            method,
                                        },
                                    }));
                                }
                                ModelFileRole::Mtp => magnitude_service_contracts::ModelPreviewComponentRole::Mtp,
                                ModelFileRole::Auxiliary => return None,
                                ModelFileRole::Weights => return None,
                            };
                            Some(Ok(ModelPreviewComponentSource {
                                path: file.path.clone(),
                                role,
                            }))
                        })
                        .collect::<Result<Vec<_>, InventoryError>>()?;
                    let prepared = self
                        .prepare_preview(&ModelPreviewSource {
                            repository: repository.clone(),
                            revision: revision.clone(),
                            shards,
                            additional_components,
                        })
                        .await?;
                    let resolved_package = preview_package(&prepared.model)?;
                    if resolved_package.id != package.id {
                        return Err(InventoryError::Integrity(format!(
                            "source-backed package {} resolved as {}",
                            package.id.0, resolved_package.id.0
                        )));
                    }
                    let model = prepared.model.clone();
                    Ok(Box::new(ResolvedPackageOperand {
                        package: resolved_package,
                        model,
                        resolution_guard: Some(Box::new(prepared)),
                    }))
                }
            }
        })
    }

    /// The readers' hold of Magnitude's files of `model`, as a resolution's guard: a removal of
    /// them, in this process or another, refuses at or waits for it while the resolution lives,
    /// and it is refused while a removal holds them.
    async fn readers_guard(&self, model: &ResolvedModel) -> Result<Option<Box<dyn Send + Sync>>, InventoryError> {
        Ok(self
            .readers
            .hold(&self.config.root, &model.model)
            .await?
            .map(|hold| Box::new(hold) as Box<dyn Send + Sync>))
    }
}

impl InstalledModelPackages for ManagedModelStore {
    fn list_installed(
        &self,
    ) -> BoxFuture<'_, Result<InstalledModelPackagesResponse, InventoryError>> {
        Box::pin(async move { self.installed_packages_response() })
    }

    fn resolve_bundle(
        &self,
        bundle: ModelBundleInput,
    ) -> BoxFuture<'_, Result<ResolvedServableModelBundle, InventoryError>> {
        match bundle {
            ModelBundleInput::Standalone { package, vision } => {
                self.resolve_standalone(package, vision)
            }
            ModelBundleInput::SpeculativeDecoding {
                target,
                draft_source,
                method,
                vision,
            } => self.resolve_speculative(target, draft_source, method, vision),
        }
    }

    fn remove_installed_packages<'a>(
        &'a self,
        package_ids: &'a [ModelPackageId],
        release_resident: BoxFuture<'a, Result<(), InventoryError>>,
    ) -> BoxFuture<'a, Result<u64, InventoryError>> {
        Box::pin(self.remove_managed_packages(package_ids, release_resident))
    }
}

impl ManagedModelStore {
    /// Deletes every Magnitude occurrence of `package_ids` as one removal: the bytes freed.
    async fn remove_managed_packages(
        &self,
        package_ids: &[ModelPackageId],
        release_resident: BoxFuture<'_, Result<(), InventoryError>>,
    ) -> Result<u64, InventoryError> {
        // Occurrence ids must come from the same observation that the removal validates against.
        self.ensure_installed_model_inventory().await?;
        let occurrences = {
            let installed = self.installed_packages.read().map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })?;
            let mut occurrences = Vec::new();
            for package_id in package_ids {
                let managed = installed
                    .records
                    .values()
                    .filter(|record| {
                        &record.installed.package.id == package_id
                            && record.installed.origin == ModelPackageInstallationOrigin::Magnitude
                    })
                    .map(|record| record.model.id.clone())
                    .collect::<Vec<_>>();
                if managed.is_empty() {
                    return Err(InventoryError::NotFound(package_id.0.clone()));
                }
                occurrences.extend(managed);
            }
            occurrences.sort();
            occurrences.dedup();
            occurrences
        };
        let freed_bytes = self
            .remove_entries(&occurrences, release_resident)
            .await
            .inspect_err(|error| {
                tracing::warn!(?package_ids, %error, "installed model package removal failed");
            })?;
        tracing::info!(?package_ids, freed_bytes, "removed installed model packages");
        Ok(freed_bytes)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    use magnitude_service_contracts::models::{
        ModelFile, ModelFileId, ModelFileRelationship, ModelFileRole, ModelPackage, ModelPackageId,
        ModelPackageProperties, ModelPackageSource, PackageValidation, SpeculativeMethod,
    };
    use magnitude_service_contracts::{
        ComponentRelationship, ComponentRole, ContentId, ContentIdentity, Integrity,
        InventoryEntryId, InventoryModel, InventoryProperties, LocalDeclaration, ModelAvailability,
        ModelComponent, ModelLocation, ModelSource, ResolvedComponent, ResolvedModel,
    };

    use super::{
        package_relationship, package_validation_for, shard_count,
        speculative_servable_model_bundle_key,
    };

    fn inspected_resolved_model(components: Vec<ModelComponent>) -> ResolvedModel {
        let resolved = components
            .iter()
            .map(|component| ResolvedComponent {
                path: PathBuf::from("/models").join(&component.path),
                role: component.role.clone(),
                shard_index: component.shard_index,
                relationship: component.relationship.clone(),
            })
            .collect();
        ResolvedModel {
            model: InventoryModel {
                id: InventoryEntryId("model".to_owned()),
                content_id: ContentId("content".to_owned()),
                created: 0,
                name: "model".to_owned(),
                supported_parameters: Vec::new(),
                availability: ModelAvailability::Available { ready_at: 0 },
                source: ModelSource::Local {
                    declared_by: LocalDeclaration::Discovery,
                },
                location: ModelLocation::Directory {
                    source_id: "source".to_owned(),
                    root: PathBuf::from("/models"),
                    components,
                    total_bytes: 2,
                    integrity: Integrity::Unverified {
                        reason: "test".to_owned(),
                    },
                },
                properties: InventoryProperties::Inspected {
                    architecture: Some("test".to_owned()),
                    quantization: None,
                    quantization_name: None,
                    parameter_count: None,
                    active_parameter_count: None,
                    training_context_length: Some(32_768),
                    nextn_predict_layers: None,
                    tokenizer: None,
                    base_models: Vec::new(),
                    evidence_fingerprint: "test".to_owned(),
                },
                operations: Vec::new(),
                updated_at: 0,
            },
            components: resolved,
        }
    }

    fn package(with_projector: bool) -> ModelPackage {
        let weights_id = ModelFileId("weights".to_owned());
        let projector_id = ModelFileId("projector".to_owned());
        ModelPackage {
            id: ModelPackageId("package".to_owned()),
            source: ModelPackageSource::Local {
                path: PathBuf::from("/models"),
            },
            files: std::iter::once(ModelFile {
                id: weights_id.clone(),
                path: PathBuf::from("model.gguf"),
                role: ModelFileRole::Weights,
                size_bytes: 1,
                tensor_storage_bytes: None,
                sha256: "a".repeat(64),
            })
            .chain(with_projector.then_some(ModelFile {
                id: projector_id.clone(),
                path: PathBuf::from("mmproj.gguf"),
                role: ModelFileRole::Projector,
                size_bytes: 1,
                tensor_storage_bytes: None,
                sha256: "b".repeat(64),
            }))
            .collect(),
            relationships: with_projector
                .then_some(ModelFileRelationship::ProjectorFor {
                    projector_file_id: projector_id,
                    weights_file_id: weights_id,
                })
                .into_iter()
                .collect(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "test".to_owned(),
                maximum_context_length: Some(32_768),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        }
    }

    fn components(with_projector: bool) -> Vec<ModelComponent> {
        let weights = PathBuf::from("model.gguf");
        let mut components = vec![ModelComponent {
            path: weights.clone(),
            role: ComponentRole::Weights,
            size_bytes: 1,
            content: ContentIdentity::Unknown,
            shard_index: None,
            relationship: None,
        }];
        if with_projector {
            let projector = PathBuf::from("mmproj.gguf");
            components.push(ModelComponent {
                path: projector.clone(),
                role: ComponentRole::Projector,
                size_bytes: 1,
                content: ContentIdentity::Unknown,
                shard_index: None,
                relationship: Some(ComponentRelationship::ProjectorFor {
                    projector,
                    model: weights,
                }),
            });
        }
        components
    }

    #[test]
    fn shard_count_uses_one_based_component_indices() {
        assert_eq!(shard_count([Some(1), Some(2), Some(3)]), 3);
        assert_eq!(shard_count([None, None]), 0);
    }

    #[test]
    fn draft_relationship_preserves_method_and_does_not_collapse_to_mtp() {
        let target = PathBuf::from("target.gguf");
        let draft = PathBuf::from("dflash.gguf");
        let ids = BTreeMap::from([
            (target.clone(), ModelFileId("target".to_owned())),
            (draft.clone(), ModelFileId("draft".to_owned())),
        ]);

        let relationship = package_relationship(
            &ComponentRelationship::DraftFor {
                draft,
                model: target,
                method: SpeculativeMethod::DFlash,
            },
            &ids,
        );

        assert!(matches!(
            relationship,
            Some(ModelFileRelationship::DraftFor {
                method: SpeculativeMethod::DFlash,
                ..
            })
        ));
    }

    #[test]
    fn speculative_bundle_identity_includes_source_method_and_separate_draft() {
        let target = ModelPackageId("target".to_owned());
        let draft = ModelPackageId("draft".to_owned());
        let embedded =
            speculative_servable_model_bundle_key(&target, None, &SpeculativeMethod::Mtp);
        let dflash = speculative_servable_model_bundle_key(
            &target,
            Some(&draft),
            &SpeculativeMethod::DFlash,
        );
        let dspark = speculative_servable_model_bundle_key(
            &target,
            Some(&draft),
            &SpeculativeMethod::DSpark,
        );

        assert_ne!(embedded, dflash);
        assert_ne!(dflash, dspark);
    }

    #[test]
    fn package_without_projector_is_structurally_valid() {
        let resolved = inspected_resolved_model(components(false));
        let validation = package_validation_for(&resolved.model, &package(false));

        assert_eq!(validation, PackageValidation::Valid);
    }

    #[test]
    fn related_projector_is_structurally_valid_without_native_inspection() {
        let resolved = inspected_resolved_model(components(true));
        let validation = package_validation_for(&resolved.model, &package(true));

        assert_eq!(validation, PackageValidation::Valid);
    }

    #[test]
    fn unbound_projector_makes_the_package_invalid() {
        let resolved = inspected_resolved_model(components(true));
        let mut model_package = package(true);
        model_package.relationships.clear();
        let inspection = package_validation_for(&resolved.model, &model_package);

        assert!(matches!(
            inspection,
            PackageValidation::Invalid { failure }
                if failure.code == "invalid_projector_relationship"
        ));
    }

    #[test]
    fn subdirectory_sharded_magnitude_cache_primary_model_path_does_not_duplicate_subdir() {
        let store = tempfile::tempdir().expect("tempdir");
        let repository = "magnitudedev/Qwen4-35B-A3B-GGUF";
        let commit = "6205f4e2717c518d64219e7e67013b1553b12290";
        let snapshot = store
            .path()
            .join(crate::store_fs::repository_record(repository))
            .join("snapshots")
            .join(commit);
        let subdir = snapshot.join("NVFP4");
        std::fs::create_dir_all(&subdir).expect("create snapshot subdir");

        let shard1_rel = PathBuf::from("NVFP4/Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf");
        let shard2_rel = PathBuf::from("NVFP4/Qwen4-35B-A3B-NVFP4-00002-of-00002.gguf");
        let shard1_disk = subdir.join("Qwen4-35B-A3B-NVFP4-00001-of-00002.gguf");
        let shard2_disk = subdir.join("Qwen4-35B-A3B-NVFP4-00002-of-00002.gguf");
        std::fs::write(&shard1_disk, b"shard1").expect("write shard1");
        std::fs::write(&shard2_disk, b"shard2").expect("write shard2");

        let components = vec![
            ModelComponent {
                path: shard1_rel.clone(),
                role: ComponentRole::Shard,
                size_bytes: 6,
                content: ContentIdentity::Sha256 {
                    value: "a".repeat(64),
                },
                shard_index: Some(1),
                relationship: None,
            },
            ModelComponent {
                path: shard2_rel.clone(),
                role: ComponentRole::Shard,
                size_bytes: 6,
                content: ContentIdentity::Sha256 {
                    value: "b".repeat(64),
                },
                shard_index: Some(2),
                relationship: None,
            },
        ];
        let model = InventoryModel {
            id: InventoryEntryId("qwen4-nvfp4".to_owned()),
            content_id: ContentId("content".to_owned()),
            created: 0,
            name: "Qwen4-35B-A3B-NVFP4".to_owned(),
            supported_parameters: Vec::new(),
            availability: ModelAvailability::Available { ready_at: 0 },
            source: ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: "main".to_owned(),
                commit: commit.to_owned(),
                metadata: None,
            },
            location: ModelLocation::MagnitudeCache {
                components: components.clone(),
                total_bytes: 12,
                integrity: Integrity::Unverified {
                    reason: "test".to_owned(),
                },
            },
            properties: InventoryProperties::Inspected {
                architecture: Some("qwen3moe".to_owned()),
                quantization: Some("NVFP4".to_owned()),
                quantization_name: Some("NVFP4".to_owned()),
                parameter_count: None,
                active_parameter_count: None,
                training_context_length: Some(32_768),
                nextn_predict_layers: None,
                tokenizer: None,
                base_models: Vec::new(),
                evidence_fingerprint: "test".to_owned(),
            },
            operations: Vec::new(),
            updated_at: 0,
        };
        let resolved = ResolvedModel {
            components: crate::service::resolve_components(store.path(), &model)
                .expect("resolve components"),
            model: model.clone(),
        };
        let validated = super::validated_package_from_resolved(&resolved).expect("package");
        let installed = magnitude_service_contracts::models::InstalledModelPackage {
            path: super::installed_path(store.path(), &model, &resolved),
            origin: magnitude_service_contracts::models::ModelPackageInstallationOrigin::Magnitude,
            validation: validated.validation,
            package: validated.package,
        };

        assert_eq!(installed.path, snapshot);
        assert_eq!(
            crate::model_projection::primary_model_path(&installed),
            shard1_disk
        );
    }

    #[test]
    fn split_gguf_quantization_weighs_all_shards_and_excludes_per_layer_token_embd() {
        fn build_complete_gguf(
            file_type: Option<u32>,
            split_no: u32,
            split_count: u32,
            tensors: &[(&str, &[u64], u32, u64)],
        ) -> Vec<u8> {
            fn push_str(buf: &mut Vec<u8>, s: &str) {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
            fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
                push_str(buf, k);
                buf.extend_from_slice(&8_u32.to_le_bytes());
                push_str(buf, v);
            }
            fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
                push_str(buf, k);
                buf.extend_from_slice(&4_u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let mut entries = Vec::new();
            push_kv_str(&mut entries, "general.architecture", "qwen4exp");
            push_kv_str(&mut entries, "general.name", "Swift-1.5-Qwen3.8-Flash-Next");
            push_kv_u32(&mut entries, "split.no", split_no);
            push_kv_u32(&mut entries, "split.count", split_count);
            let mut count = 4_u64;
            if let Some(ft) = file_type {
                push_kv_u32(&mut entries, "general.file_type", ft);
                count += 1;
            }
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"GGUF");
            bytes.extend_from_slice(&3_u32.to_le_bytes());
            bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(&entries);
            let mut offset = 0_u64;
            for (name, dims, ggml_type, size) in tensors {
                push_str(&mut bytes, name);
                bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for dim in *dims {
                    bytes.extend_from_slice(&dim.to_le_bytes());
                }
                bytes.extend_from_slice(&ggml_type.to_le_bytes());
                bytes.extend_from_slice(&offset.to_le_bytes());
                offset = (offset + size).next_multiple_of(32);
            }
            bytes.resize(bytes.len().next_multiple_of(32), 0);
            let total_len = bytes.len() + usize::try_from(offset).unwrap();
            bytes.resize(total_len, 0);
            bytes
        }

        // Shard 1 declares file_type = 26 (IQ3_S) and carries a huge IQ4_NL PLE table plus
        // high-precision early Q6_K body weights (and a small IQ3_S block) so shard 1's own body
        // is mostly Q6_K; shard 2 carries the bulk of the decoder layers in IQ3_S (type 21).
        let temp = tempfile::tempdir().expect("tempdir");
        let model_dir = temp.path().join("swift-iq3s");
        std::fs::create_dir_all(&model_dir).unwrap();
        let shard1_name = PathBuf::from("Swift-IQ3_S-00001-of-00002.gguf");
        let shard2_name = PathBuf::from("Swift-IQ3_S-00002-of-00002.gguf");
        let shard1_bytes = build_complete_gguf(
            Some(26),
            0,
            2,
            &[
                ("per_layer_token_embd.weight", &[256, 2048], 20, 256 * 2048 / 32 * 18),
                ("blk.0.ffn_up.weight", &[256, 512], 14, 512 * 210),
                ("blk.0.ffn_down.weight", &[256, 512], 14, 512 * 210),
                ("blk.1.ffn_up.weight", &[256, 64], 21, 64 * 110),
            ],
        );
        let shard2_bytes = build_complete_gguf(
            None,
            1,
            2,
            &[
                ("blk.2.ffn_gate_exps.weight", &[256, 2048], 21, 2048 * 110),
                ("blk.2.ffn_down_exps.weight", &[256, 2048], 21, 2048 * 110),
                ("blk.3.ffn_gate_exps.weight", &[256, 2048], 21, 2048 * 110),
            ],
        );
        let shard1_path = model_dir.join(&shard1_name);
        let shard2_path = model_dir.join(&shard2_name);
        std::fs::write(&shard1_path, &shard1_bytes).unwrap();
        std::fs::write(&shard2_path, &shard2_bytes).unwrap();

        let components = vec![
            ModelComponent {
                path: shard1_name.clone(),
                role: ComponentRole::Shard,
                size_bytes: shard1_bytes.len() as u64,
                content: ContentIdentity::Sha256 { value: "1".repeat(64) },
                shard_index: Some(1),
                relationship: None,
            },
            ModelComponent {
                path: shard2_name.clone(),
                role: ComponentRole::Shard,
                size_bytes: shard2_bytes.len() as u64,
                content: ContentIdentity::Sha256 { value: "2".repeat(64) },
                shard_index: Some(2),
                relationship: None,
            },
        ];
        let cache = crate::cache::ModelCache::new(&temp.path().join("cache")).unwrap();
        let location = ModelLocation::External {
            origin: magnitude_service_contracts::ExternalOrigin::Folder,
            root: model_dir.clone(),
            total_bytes: (shard1_bytes.len() + shard2_bytes.len()) as u64,
            components: components.clone(),
            integrity: Integrity::Unverified { reason: "test".to_owned() },
        };
        let model = crate::inventory::build_model(
            InventoryEntryId("swift-iq3s".to_owned()),
            ContentId("swift-iq3s-content".to_owned()),
            0,
            0,
            ModelSource::Local {
                declared_by: magnitude_service_contracts::LocalDeclaration::Discovery,
            },
            location,
            &shard1_path,
            false,
            &cache,
        )
        .expect("build_model");
        assert!(
            matches!(
                &model.properties,
                InventoryProperties::Inspected {
                    quantization: Some(q),
                    quantization_name: Some(bits),
                    ..
                } if q == "IQ3_S - 3.4375 bpw" && bits == "3-bit"
            ),
            "inventory properties must combine all shards: {:?}",
            model.properties
        );

        let resolved = ResolvedModel {
            components: vec![
                magnitude_service_contracts::ResolvedComponent {
                    path: shard1_path,
                    role: ComponentRole::Shard,
                    shard_index: Some(1),
                    relationship: None,
                },
                magnitude_service_contracts::ResolvedComponent {
                    path: shard2_path,
                    role: ComponentRole::Shard,
                    shard_index: Some(2),
                    relationship: None,
                },
            ],
            model,
        };
        let validated = super::validated_package_from_resolved(&resolved).expect("validated package");
        assert_eq!(validated.package.properties.quantization, "IQ3_S - 3.4375 bpw");
        assert_eq!(validated.package.properties.quantization_name, "3-bit");
        assert_eq!(
            validated.primary.as_ref().and_then(|p| p.quantization.as_deref()),
            Some("IQ3_S - 3.4375 bpw")
        );
        assert_eq!(
            crate::candidate_files::version_label(
                std::path::Path::new("Swift-IQ3_S-00001-of-00002.gguf"),
                validated.primary.as_ref().and_then(|p| p.quantization.as_deref()),
            ),
            "IQ3_S"
        );
    }

    #[test]
    fn bundle_key_incorporates_vision_only_when_disabled_on_projector_target() {
        use magnitude_service_contracts::models::{ServableModelBundle, VisionChoice};

        let weights = ModelFile {
            id: ModelFileId("file_w".to_owned()),
            path: PathBuf::from("model.gguf"),
            role: ModelFileRole::Weights,
            size_bytes: 100,
            tensor_storage_bytes: None,
            sha256: "a".repeat(64),
        };
        let projector = ModelFile {
            id: ModelFileId("file_p".to_owned()),
            path: PathBuf::from("mmproj.gguf"),
            role: ModelFileRole::Projector,
            size_bytes: 50,
            tensor_storage_bytes: None,
            sha256: "b".repeat(64),
        };
        let make_pkg = |id: &str, with_projector: bool| ModelPackage {
            id: ModelPackageId(id.to_owned()),
            source: ModelPackageSource::Local {
                path: PathBuf::from("/models"),
            },
            files: if with_projector {
                vec![weights.clone(), projector.clone()]
            } else {
                vec![weights.clone()]
            },
            relationships: if with_projector {
                vec![ModelFileRelationship::ProjectorFor {
                    projector_file_id: projector.id.clone(),
                    weights_file_id: weights.id.clone(),
                }]
            } else {
                Vec::new()
            },
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "Q4_K_M".to_owned(),
                quantization_name: "4-bit".to_owned(),
                architecture: "qwen35".to_owned(),
                maximum_context_length: Some(32_768),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        };

        let vlm = make_pkg("pkg_vlm", true);
        let vlm_auto = ServableModelBundle::Standalone {
            package: vlm.clone(),
            vision: VisionChoice::Auto,
        };
        let vlm_off = ServableModelBundle::Standalone {
            package: vlm.clone(),
            vision: VisionChoice::Disabled,
        };
        assert_eq!(
            super::servable_model_bundle_key_for_bundle(&vlm_auto),
            super::servable_model_bundle_key(&[&vlm.id]),
            "Auto vision preserves the canonical v1 bundle key"
        );
        assert_ne!(
            super::servable_model_bundle_key_for_bundle(&vlm_auto),
            super::servable_model_bundle_key_for_bundle(&vlm_off),
            "Disabled vision on a VLM produces a distinct bundle key"
        );

        let text = make_pkg("pkg_text", false);
        let text_auto = ServableModelBundle::Standalone {
            package: text.clone(),
            vision: VisionChoice::Auto,
        };
        let text_off = ServableModelBundle::Standalone {
            package: text,
            vision: VisionChoice::Disabled,
        };
        assert_eq!(
            super::servable_model_bundle_key_for_bundle(&text_auto),
            super::servable_model_bundle_key_for_bundle(&text_off),
            "Disabled vision on a text-only model leaves the bundle key unchanged"
        );
    }
}
