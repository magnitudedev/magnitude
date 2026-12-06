use std::collections::BTreeMap;

use magnitude_service_contracts::models::{
    EffectiveModel, InstalledModelPackage, ModelFailure, ModelInstallationOwnership,
    ModelMetadata, ModelPackage, ModelPackageId, ModelPackageInstallationOrigin,
    ModelServingConfiguration, PackageValidation, ReadyModel, ResolvedModelInstallation,
    ServableModelBundle, ServingProfile,
};

const MINIMUM_EXTERNAL_CONTEXT: u32 = 4_096;

pub(crate) fn resolved_installation(
    installed: &InstalledModelPackage,
) -> ResolvedModelInstallation {
    let installed_bytes = installed
        .package
        .files
        .iter()
        .map(|file| file.size_bytes)
        .fold(0_u64, u64::saturating_add);
    ResolvedModelInstallation::Resolved {
        installed_bytes,
        primary_path: primary_model_path(installed),
        ownership: match installed.origin {
            ModelPackageInstallationOrigin::Magnitude => ModelInstallationOwnership::Magnitude,
            ModelPackageInstallationOrigin::HuggingFaceCache
            | ModelPackageInstallationOrigin::LmStudio
            | ModelPackageInstallationOrigin::LlamaCpp
            | ModelPackageInstallationOrigin::Ollama
            | ModelPackageInstallationOrigin::Folder => ModelInstallationOwnership::External,
        },
    }
}

pub(crate) fn primary_model_path(installed: &InstalledModelPackage) -> std::path::PathBuf {
    if !installed.path.is_dir() {
        return installed.path.clone();
    }
    installed.package.primary_weights().map_or_else(
        || installed.path.clone(),
        |file| join_relative_path(&installed.path, &file.path),
    )
}

/// Joins a relative package path (which may carry POSIX `/` separators from a
/// Hugging Face repository) onto a local base directory using the platform's
/// native path separator.
fn join_relative_path(base: &std::path::Path, relative: &std::path::Path) -> std::path::PathBuf {
    let mut joined = base.to_path_buf();
    for component in relative.components() {
        joined.push(component);
    }
    joined
}

pub(crate) fn effective_configuration_model(
    configuration: &ModelServingConfiguration,
    present: &BTreeMap<ModelPackageId, &InstalledModelPackage>,
) -> EffectiveModel {
    let target = match &configuration.bundle {
        ServableModelBundle::Standalone { package }
        | ServableModelBundle::SpeculativeDecoding {
            target: package, ..
        } => package,
    };
    let Some(installed_target) = present.get(&target.id).copied() else {
        return EffectiveModel::Unavailable {
            failure: ModelFailure {
                code: "model_material_missing".to_owned(),
                message: "The selected model target is not installed".to_owned(),
                retryable: true,
            },
        };
    };
    for package in bundle_packages(&configuration.bundle) {
        let Some(installed) = present.get(&package.id).copied() else {
            return EffectiveModel::Unavailable {
                failure: ModelFailure {
                    code: "model_dependency_missing".to_owned(),
                    message: "Required model material is not installed".to_owned(),
                    retryable: true,
                },
            };
        };
        if let Some(failure) = validation_failure(installed) {
            return EffectiveModel::Unavailable { failure };
        }
    }
    if configuration.profile.context_length < MINIMUM_EXTERNAL_CONTEXT {
        return EffectiveModel::Unavailable {
            failure: ModelFailure {
                code: "model_context_too_small".to_owned(),
                message: "The selected target has no supported serving context".to_owned(),
                retryable: false,
            },
        };
    }
    let PackageValidation::Valid = &installed_target.validation else {
        unreachable!("inspection failures returned before effective model construction")
    };
    EffectiveModel::Ready {
        model: ready_model(&configuration.bundle, configuration.profile.clone()),
    }
}

fn validation_failure(installed: &InstalledModelPackage) -> Option<ModelFailure> {
    match &installed.validation {
        PackageValidation::Valid => None,
        PackageValidation::Invalid { failure } | PackageValidation::Unsupported { failure } => {
            Some(failure.clone())
        }
        PackageValidation::Pending => Some(ModelFailure {
            code: "model_inspection_pending".to_owned(),
            message: "The selected target has not been inspected yet".to_owned(),
            retryable: true,
        }),
    }
}

pub(crate) fn ready_model(bundle: &ServableModelBundle, profile: ServingProfile) -> ReadyModel {
    let package = match bundle {
        ServableModelBundle::Standalone { package }
        | ServableModelBundle::SpeculativeDecoding {
            target: package, ..
        } => package,
    };
    ReadyModel {
        metadata: ModelMetadata {
            format: package.properties.format.clone(),
            architecture: package.properties.architecture.clone(),
            quantization: package.properties.quantization.clone(),
            quantization_name: package.properties.quantization_name.clone(),
            storage_bytes: bundle_packages(bundle)
                .flat_map(|package| &package.files)
                .map(|file| file.size_bytes)
                .fold(0_u64, u64::saturating_add),
            maximum_context_length: package.properties.maximum_context_length,
        },
        profile,
        speculative_method: match bundle {
            ServableModelBundle::Standalone { .. } => None,
            ServableModelBundle::SpeculativeDecoding { method, .. } => Some(method.clone()),
        },
    }
}

pub(crate) fn bundle_packages(
    bundle: &ServableModelBundle,
) -> Box<dyn Iterator<Item = &ModelPackage> + '_> {
    match bundle {
        ServableModelBundle::Standalone { package } => Box::new(std::iter::once(package)),
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            ..
        } => match draft_source {
            magnitude_service_contracts::models::SpeculativeDraftSource::Embedded => {
                Box::new(std::iter::once(target))
            }
            magnitude_service_contracts::models::SpeculativeDraftSource::Separate { draft } => {
                Box::new([target, draft].into_iter())
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use magnitude_service_contracts::models::{
        InstalledModelPackage, ModelFile, ModelFileId, ModelFileRelationship, ModelFileRole,
        ModelPackage, ModelPackageId, ModelPackageInstallationOrigin, ModelPackageProperties,
        ModelPackageSource, PackageValidation,
    };

    use super::primary_model_path;

    fn sample_package(files: Vec<ModelFile>, relationships: Vec<ModelFileRelationship>) -> ModelPackage {
        ModelPackage {
            id: ModelPackageId("pkg".to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: "magnitudedev/Qwen4-35B-A3B-GGUF".to_owned(),
                revision: "6205f4e2717c518d64219e7e67013b1553b12290".to_owned(),
            },
            files,
            relationships,
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "NVFP4".to_owned(),
                quantization_name: "NVFP4".to_owned(),
                architecture: "qwen3moe".to_owned(),
                maximum_context_length: Some(32_768),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        }
    }

    #[test]
    fn primary_model_path_joins_subdirectory_and_flat_and_standalone_file_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let subdir = dir.path().join("NVFP4");
        std::fs::create_dir_all(&subdir).expect("create subdir");
        let shard1 = subdir.join("model-00001-of-00002.gguf");
        std::fs::write(&shard1, b"x").expect("write shard1");

        let sharded_installed = InstalledModelPackage {
            path: dir.path().to_path_buf(),
            origin: ModelPackageInstallationOrigin::Magnitude,
            validation: PackageValidation::Valid,
            package: sample_package(
                vec![
                    ModelFile {
                        id: ModelFileId("s2".to_owned()),
                        path: PathBuf::from("NVFP4/model-00002-of-00002.gguf"),
                        role: ModelFileRole::Weights,
                        size_bytes: 1,
                        tensor_storage_bytes: None,
                        sha256: "b".repeat(64),
                    },
                    ModelFile {
                        id: ModelFileId("s1".to_owned()),
                        path: PathBuf::from("NVFP4/model-00001-of-00002.gguf"),
                        role: ModelFileRole::Weights,
                        size_bytes: 1,
                        tensor_storage_bytes: None,
                        sha256: "a".repeat(64),
                    },
                ],
                vec![
                    ModelFileRelationship::Shard {
                        file_id: ModelFileId("s1".to_owned()),
                        index: 1,
                        count: 2,
                    },
                    ModelFileRelationship::Shard {
                        file_id: ModelFileId("s2".to_owned()),
                        index: 2,
                        count: 2,
                    },
                ],
            ),
        };
        assert_eq!(primary_model_path(&sharded_installed), shard1);

        let flat_installed = InstalledModelPackage {
            path: dir.path().to_path_buf(),
            origin: ModelPackageInstallationOrigin::Magnitude,
            validation: PackageValidation::Valid,
            package: sample_package(
                vec![ModelFile {
                    id: ModelFileId("w".to_owned()),
                    path: PathBuf::from("model-Q4_K_M.gguf"),
                    role: ModelFileRole::Weights,
                    size_bytes: 1,
                    tensor_storage_bytes: None,
                    sha256: "c".repeat(64),
                }],
                Vec::new(),
            ),
        };
        assert_eq!(
            primary_model_path(&flat_installed),
            dir.path().join("model-Q4_K_M.gguf")
        );

        let standalone_installed = InstalledModelPackage {
            path: shard1.clone(),
            origin: ModelPackageInstallationOrigin::Folder,
            validation: PackageValidation::Valid,
            package: flat_installed.package,
        };
        assert_eq!(primary_model_path(&standalone_installed), shard1);
    }
}
