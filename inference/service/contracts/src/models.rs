//! Transport-neutral local-model package, assessment, download, and residency contracts.

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::path::PathBuf;
use std::str::FromStr;

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use unicode_normalization::UnicodeNormalization;

use crate::{DownloadFailure, DownloadStage, InventoryError, ResolvedModel};

pub use schema::{
    AddedModel, AssessmentEnvironmentId, AttachedDrafter, AttachedDrafterState, CandidateDrafter,
    CandidateFile, CandidateInspection, CandidateInspectionEvent, CandidateInspectionPhase,
    CandidateInspectionProgress, CandidateInspectionRequest, CandidateSource, CandidateVersion,
    CandidateVersionProgress, ColdExperts, ContextAttachment, ContextCandidatesRequest,
    ContextCandidatesResponse, ContextChoice, ContextDrafterEffect, ContextRungPreview,
    DrafterAttachment, DrafterCandidate,
    DrafterCandidatesRequest, DrafterCandidatesResponse, DrafterCategory, DrafterChoice,
    DrafterLineage, DrafterPruning, DrafterReference, DrafterVerdict, DrafterWithheldReason,
    EffectiveModel,
    ExploreDrafter, ExploreModel, ExploreProjector, ExploreQuant, ExploreResponse, FoundSource,
    HuggingFaceArtifactSelector, HuggingFaceRepositoryId, ImageTokensAttachment,
    InstalledModelPackage,
    InstalledModelPackagesResponse, KernelStatic, KnownUnsupportedReason, LabId, LocalModel,
    LocalModelFile, LocalModelHash, LocalModelLabel, LocalModelOrigin, LocalModelPart,
    LocalModelRemoval, LocalModelState, LocalModelsConfiguration, LocalModelsResponse,
    MeasurementPhase, MeasurementProgress, MeasurementState, MemoryAssessment, MemoryBreakdown,
    MemoryShortage, MemoryShortageDomain, ModelAssessment, ModelAssessmentDomainSnapshot, ModelAssessmentEntry,
    ModelAssessmentEntryState, ModelAssessmentId, ModelAssessmentProfile, ModelAssessmentSubject,
    ModelAssessmentsSnapshot, ModelBundleInput, ModelCandidate, ModelCapabilities, ModelDeveloper,
    ModelDownload, ModelDownloadId, ModelDownloadState, ModelDownloadsResponse, ModelFailure,
    ModelFamily, ModelFamilyStatus, ModelFile, ModelFileId, ModelFileRelationship, ModelFileRole,
    ModelFingerprint, ModelId, ModelInstallation, ModelInstallationOwnership, ModelInstance,
    ModelInstanceAllocation, ModelInstanceFailure, ModelInstanceId, ModelInstanceLifecycle,
    ModelInstanceMemoryDomain, ModelInstancesInvalidation, ModelInstancesSnapshot, ModelLoadDevice,
    ModelLoadPlan, ModelLoadStage, ModelMeshPlacement, ModelMetadata, ModelOptimizationProgress,
    ModelOptimizationStage, ModelPackage, ModelPackageId, ModelPackageInstallationOrigin,
    ModelPackageOperand, ModelPackageProperties, ModelPackageSource, ModelParameterization,
    ModelPerformance, ModelPlacement, ModelReasoningCapabilities, ModelReleaseDate,
    ModelReleaseReason, ModelResidency, ModelRoot, ModelRootKind, ModelServingConfiguration,
    ModelStoppingAllocation, ModelStreamingStatus, PackageValidation, PerformanceEvidence,
    ProjectorVerdict, PromptGroupPlaces, ReadyModel, ResolvedModelInstallation,
    SamplingAttachment, SamplingParameters, ServableModelBundle, ServingProfile,
    SpeculativeDraftSource, SpeculativeDraftSourceInput,
    SpeculativeMethod, StartModelDownloadRequest, StartModelDownloadResponse, StreamedBank,
    StreamingHostStatus, StreamingResize, StreamingTableStatus, StreamingTierStatus,
    TightFitContext,
    UnrecognizedUnsupportedReason, UnsupportedLocalModel, VisionAttachment, VisionChoice,
    WeightTypeCount,
};

/// The model contract types, in a module of their own for the lint their
/// derived schemas need.
mod schema {
    #![cfg_attr(
        feature = "openapi",
        allow(
            clippy::large_stack_frames,
            reason = "utoipa's derived `ToSchema::schema` builds a whole type's schema in one generated frame, which this module cannot split; it runs only as the OpenAPI document is built"
        )
    )]

    use super::*;

    macro_rules! string_id {
        ($name:ident) => {
            #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
            #[derive(
                Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
            )]
            #[serde(transparent)]
            pub struct $name(pub String);
        };
    }

    string_id!(ModelFileId);
    string_id!(ModelPackageId);
    string_id!(ModelDownloadId);
    string_id!(ModelAssessmentId);
    string_id!(AssessmentEnvironmentId);
    string_id!(ModelInstanceId);
    string_id!(LabId);

    /// A model's identity. Two `local:` IDs are the same model exactly when their hashes match: the
    /// label is for reading only, so equality, order and hashing ignore it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema), schema(value_type = String))]
    #[derive(Debug, Clone)]
    pub struct ModelId(pub(super) String);

    /// A canonical Hugging Face model repository (`owner/repository`).
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema), schema(value_type = String))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct HuggingFaceRepositoryId(pub(super) String);

    /// The repository-relative GGUF weights selector used in a Hugging Face model identity.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema), schema(value_type = String))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct HuggingFaceArtifactSelector(pub(super) String);

    /// The identity of a custom model with no Hugging Face identity: the first
    /// [`LocalModelHash::LENGTH`] lowercase hex characters of its content digest.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema), schema(value_type = String))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct LocalModelHash(pub(super) String);

    /// The readable part of a `local:` ID (`<name>-<quant>`), which never identifies the model.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema), schema(value_type = String))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct LocalModelLabel(pub(super) String);

    #[cfg_attr(
        feature = "openapi",
        derive(utoipa::ToSchema),
        schema(value_type = String, format = Date)
    )]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct ModelReleaseDate(pub(super) String);

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelInstanceMemoryDomain {
        pub memory_domain_id: crate::MemoryDomainId,
        pub model_bytes: u64,
        pub context_bytes: u64,
        pub compute_bytes: u64,
        pub auxiliary_bytes: u64,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelInstanceAllocation {
        pub context_window_tokens: u32,
        /// The engine heap's observed standing per memory domain at the last observation. Memory is
        /// elastic, so this is not a fixed reservation.
        pub memory_domains: Vec<ModelInstanceMemoryDomain>,
        /// The places granted to the load's prompt groups at the last observation.
        pub prompt_group_places: PromptGroupPlaces,
        /// Where an elastic expert bank's experts are; absent for a load without one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub streaming: Option<ModelStreamingStatus>,
    }

    /// The places a prompt group holds now, of the most it may take: each place runs one chunk of
    /// a prompt in the group's pass. It holds at most its capacity.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields, try_from = "PromptGroupPlacesParts")]
    pub struct PromptGroupPlaces {
        #[cfg_attr(feature = "openapi", schema(value_type = u64, minimum = 1))]
        pub(super) held: NonZeroU64,
        #[cfg_attr(feature = "openapi", schema(value_type = u64, minimum = 1))]
        pub(super) capacity: NonZeroU64,
    }

    /// Where an elastic expert bank's routed experts are at the last observation: the experts of
    /// each routed layer it holds (its slots), between the floor it never shrinks below and the
    /// ceiling it never grows past, at most every expert; its bytes in each memory domain; the
    /// host-RAM tier holding cold experts beside it; the bytes of the experts in neither, read
    /// from the model file on demand; the stored tables it holds; and its experts' last resize.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields, try_from = "ModelStreamingStatusParts")]
    pub struct ModelStreamingStatus {
        /// Each routed layer's experts.
        #[cfg_attr(feature = "openapi", schema(value_type = u64, minimum = 1))]
        pub(super) experts: NonZeroU64,
        pub(super) slots: u64,
        pub(super) floor_slots: u64,
        pub(super) ceiling_slots: u64,
        /// The memory domains holding the bank, device memory first.
        pub(super) tiers: Vec<StreamingTierStatus>,
        /// The host-RAM tier a discrete device's bank keeps its cold experts in,
        /// exclusive of the bank; absent on unified memory.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub(super) host: Option<StreamingHostStatus>,
        /// The experts in neither the bank nor the host tier, as the model file
        /// stores them.
        pub(super) disk_bytes: u64,
        /// The stored tables (n-gram tables) the bank holds beside its experts.
        pub(super) tables: Vec<StreamingTableStatus>,
        /// The experts' last resize; absent before their first.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub(super) last_resize: Option<StreamingResize>,
    }

    /// A stored table an expert bank holds: the records its slots use now, between the floor and
    /// ceiling it resizes within; the bytes they hold; and its last resize.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields, try_from = "StreamingTableStatusParts")]
    pub struct StreamingTableStatus {
        pub(super) records: u64,
        pub(super) floor_records: u64,
        #[cfg_attr(feature = "openapi", schema(value_type = u64, minimum = 1))]
        pub(super) ceiling_records: NonZeroU64,
        pub(super) bytes: u64,
        /// Absent before the table's first resize.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub(super) last_resize: Option<StreamingResize>,
    }

    /// A discrete device's host-RAM tier, in its memory domain: its host slots now (each an expert
    /// of every streamed layer) up to its ceiling, the host memory its records take, and its last
    /// resize.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields, try_from = "StreamingHostStatusParts")]
    pub struct StreamingHostStatus {
        pub(super) memory_domain_id: crate::MemoryDomainId,
        pub(super) slots: u64,
        /// At most every expert; none beside the landing reserve where a
        /// weight cap leaves the tier no slots.
        pub(super) ceiling_slots: u64,
        pub(super) bytes: u64,
        /// Absent before the tier's first resize.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub(super) last_resize: Option<StreamingResize>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct StreamingTierStatus {
        pub memory_domain_id: crate::MemoryDomainId,
        pub bytes: u64,
    }

    /// A holding's finished resize, in its units (slots, records or host slots), at `atUnixMs`
    /// (milliseconds since the Unix epoch): shrunk by `by` to `to` as memory grew short, or grown
    /// by `by` from `from` into free memory. Each changes its size by at least one.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum StreamingResize {
        #[serde(rename_all = "camelCase")]
        Shrank {
            to: u64,
            #[cfg_attr(feature = "openapi", schema(value_type = u64, minimum = 1))]
            by: NonZeroU64,
            at_unix_ms: u64,
        },
        #[serde(rename_all = "camelCase")]
        Grew {
            from: u64,
            #[cfg_attr(feature = "openapi", schema(value_type = u64, minimum = 1))]
            by: NonZeroU64,
            at_unix_ms: u64,
        },
    }

    impl StreamingResize {
        /// Whether both endpoints of this resize lie within `0..=bound`
        /// (overflow-safe).
        pub(super) fn within(self, bound: u64) -> bool {
            let peak = match self {
                Self::Shrank { to, by, .. } => to.checked_add(by.get()),
                Self::Grew { from, by, .. } => from.checked_add(by.get()),
            };
            peak.is_some_and(|peak| peak <= bound)
        }
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ModelReleaseReason {
        UserStop,
        IdleTimeout,
        Replacement,
        MemoryPressure,
        Failure,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelStoppingAllocation {
        Planned {
            #[serde(skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            allocation: Option<ModelLoadPlan>,
        },
        Resident {
            allocation: ModelInstanceAllocation,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelInstanceFailure {
        Operation {
            code: String,
            message: String,
            retryable: bool,
        },
        /// The model fits this machine but could not be given its memory now.
        MemoryShortage {
            code: String,
            message: String,
            retryable: bool,
            shortage: MemoryShortage,
        },
    }

    /// Which memory domain could not admit a model load.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum MemoryShortageDomain {
        /// Dedicated GPU memory (VRAM).
        GpuMemory,
        /// Host system RAM (or unified memory).
        SystemMemory,
        /// Local storage volume.
        Storage,
    }

    /// Why a model that fits the machine could not be given its memory.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum MemoryShortage {
        /// Memory that cannot be moved is in the way of the load's claim in its limiting memory
        /// domain. `available_bytes` is what the domain's ledger could give the claim there once
        /// every cache yielded.
        #[serde(rename_all = "camelCase")]
        Blocked {
            required_bytes: u64,
            available_bytes: u64,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            domain: Option<MemoryShortageDomain>,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelInstanceLifecycle {
        #[serde(rename_all = "camelCase")]
        Loading {
            stage: ModelLoadStage,
            /// The load's completed fraction in `[0, 1]`, by measured work: tuning, when the load
            /// tunes, is the first half and weight import the rest. Monotonic within a load; only
            /// `Ready` means the load is complete.
            fraction: f32,
            #[serde(skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            planned_allocation: Option<ModelLoadPlan>,
        },
        Ready {
            allocation: ModelInstanceAllocation,
            /// The primary device the worker opened and serves on (rank 0 for multi-GPU).
            device: ModelLoadDevice,
            /// All active devices the worker opened and serves on, in rank order.
            #[serde(default, skip_serializing_if = "Vec::is_empty")]
            devices: Vec<ModelLoadDevice>,
            /// Multi-GPU placement summary when assessed or loaded on a multi-GPU host.
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            mesh: Option<ModelMeshPlacement>,
        },
        #[serde(rename_all = "camelCase")]
        Stopping {
            reason: ModelReleaseReason,
            allocation: ModelStoppingAllocation,
        },
        Stopped {
            reason: ModelReleaseReason,
        },
        Failed {
            failure: ModelInstanceFailure,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelInstance {
        pub id: ModelInstanceId,
        pub model_id: ModelId,
        pub lifecycle: ModelInstanceLifecycle,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelInstancesSnapshot {
        pub revision: u64,
        /// The latest terminal instance of each model in lifecycle-update order,
        /// oldest first, followed by the current instance when present.
        pub instances: Vec<ModelInstance>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelInstancesInvalidation {
        pub revision: u64,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ModelFileRole {
        Weights,
        Projector,
        Draft,
        Mtp,
        Auxiliary,
    }

    /// Native algorithm used by a speculative decoding stage.
    ///
    /// Method and artifact packaging are intentionally independent. The enclosing speculative bundle
    /// declares whether the selected method is embedded in the target or supplied by a separate draft
    /// package.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum SpeculativeMethod {
        Mtp,
        DFlash,
        DFlash2,
        DSpark,
        LiLiCorr,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelFile {
        pub id: ModelFileId,
        #[cfg_attr(feature = "openapi", schema(value_type = String))]
        pub path: PathBuf,
        pub role: ModelFileRole,
        pub size_bytes: u64,
        /// Exact encoded tensor storage, when bounded GGUF inspection succeeded.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub tensor_storage_bytes: Option<u64>,
        pub sha256: String,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelPackageSource {
        HuggingFace {
            repository: String,
            revision: String,
        },
        Local {
            #[cfg_attr(feature = "openapi", schema(value_type = String))]
            path: PathBuf,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum ModelFileRelationship {
        #[serde(rename_all = "camelCase")]
        Shard {
            file_id: ModelFileId,
            index: u32,
            count: u32,
        },
        #[serde(rename_all = "camelCase")]
        ProjectorFor {
            projector_file_id: ModelFileId,
            weights_file_id: ModelFileId,
        },
        #[serde(rename_all = "camelCase")]
        MtpFor {
            mtp_file_id: ModelFileId,
            weights_file_id: ModelFileId,
        },
        #[serde(rename_all = "camelCase")]
        DraftFor {
            draft_file_id: ModelFileId,
            weights_file_id: ModelFileId,
            method: SpeculativeMethod,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelPackageProperties {
        pub format: String,
        pub quantization: String,
        pub quantization_name: String,
        pub architecture: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub maximum_context_length: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub intrinsic_model_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub intrinsic_quality_id: Option<String>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelPackage {
        pub id: ModelPackageId,
        pub source: ModelPackageSource,
        pub files: Vec<ModelFile>,
        pub relationships: Vec<ModelFileRelationship>,
        pub properties: ModelPackageProperties,
    }

    impl ModelPackage {
        /// The 1-based shard index declared for `file_id`, if any.
        #[must_use]
        pub fn shard_index(&self, file_id: &ModelFileId) -> Option<u32> {
            self.relationships.iter().find_map(|relationship| {
                if let ModelFileRelationship::Shard {
                    file_id: id, index, ..
                } = relationship
                    && id == file_id
                {
                    Some(*index)
                } else {
                    None
                }
            })
        }

        /// The package's weights files in shard order (shard 1 first, ascending by shard index,
        /// then path for unindexed files).
        #[must_use]
        pub fn ordered_weights(&self) -> Vec<&ModelFile> {
            let mut weights: Vec<&ModelFile> = self
                .files
                .iter()
                .filter(|file| file.role == ModelFileRole::Weights)
                .collect();
            weights.sort_by(|left, right| {
                let left_shard = self.shard_index(&left.id);
                let right_shard = self.shard_index(&right.id);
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
            weights
        }

        /// The package's primary weights file: the `Weights` file with `Shard { index: 1, .. }`,
        /// or the sole `Weights` file if unsharded, falling back to minimum shard index then path.
        #[must_use]
        pub fn primary_weights(&self) -> Option<&ModelFile> {
            self.ordered_weights().into_iter().next()
        }

        /// Whether the package carries a vision projector file.
        #[must_use]
        pub fn has_projector(&self) -> bool {
            self.files
                .iter()
                .any(|file| file.role == ModelFileRole::Projector)
        }
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelFailure {
        pub code: String,
        pub message: String,
        pub retryable: bool,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum PackageValidation {
        Pending,
        Valid,
        Invalid { failure: ModelFailure },
        Unsupported { failure: ModelFailure },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum ModelPackageInstallationOrigin {
        Magnitude,
        HuggingFaceCache,
        LmStudio,
        LlamaCpp,
        Ollama,
        Folder,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct InstalledModelPackage {
        pub package: ModelPackage,
        #[cfg_attr(feature = "openapi", schema(value_type = String))]
        pub path: PathBuf,
        pub origin: ModelPackageInstallationOrigin,
        pub validation: PackageValidation,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct InstalledModelPackagesResponse {
        pub revision: u64,
        pub reconciliation_complete: bool,
        pub packages: Vec<InstalledModelPackage>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum ServableModelBundle {
        Standalone {
            package: ModelPackage,
            #[serde(default, skip_serializing_if = "VisionChoice::is_auto")]
            vision: VisionChoice,
        },
        #[serde(rename_all = "camelCase")]
        SpeculativeDecoding {
            target: ModelPackage,
            draft_source: SpeculativeDraftSource,
            method: SpeculativeMethod,
            #[serde(default, skip_serializing_if = "VisionChoice::is_auto")]
            vision: VisionChoice,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum SpeculativeDraftSource {
        Embedded,
        Separate { draft: ModelPackage },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ServingProfile {
        pub context_length: u32,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelServingConfiguration {
        pub bundle: ServableModelBundle,
        pub profile: ServingProfile,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(value_type = Option<u32>, minimum = 1, nullable = false))]
        pub image_tokens: Option<NonZeroU32>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelReasoningCapabilities {
        pub supported: bool,
        pub efforts: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pub default_effort: Option<String>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelCapabilities {
        pub vision: bool,
        pub tools: bool,
        pub structured_output: bool,
        pub reasoning: ModelReasoningCapabilities,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelMetadata {
        pub format: String,
        pub architecture: String,
        pub quantization: String,
        pub quantization_name: String,
        pub storage_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub maximum_context_length: Option<u32>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ReadyModel {
        pub metadata: ModelMetadata,
        pub profile: ServingProfile,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub speculative_method: Option<SpeculativeMethod>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum EffectiveModel {
        Ready { model: ReadyModel },
        Unavailable { failure: ModelFailure },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum ModelInstallationOwnership {
        Magnitude,
        External,
        Mixed,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelInstallation {
        #[serde(rename_all = "camelCase")]
        Resolved {
            installed_bytes: u64,
            #[cfg_attr(feature = "openapi", schema(value_type = String))]
            primary_path: PathBuf,
            ownership: ModelInstallationOwnership,
        },
        #[serde(rename_all = "camelCase")]
        Unresolved {
            installed_bytes: u64,
            ownership: ModelInstallationOwnership,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ResolvedModelInstallation {
        #[serde(rename_all = "camelCase")]
        Resolved {
            installed_bytes: u64,
            #[cfg_attr(feature = "openapi", schema(value_type = String))]
            primary_path: PathBuf,
            ownership: ModelInstallationOwnership,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "architecture", rename_all = "camelCase", deny_unknown_fields)]
    pub enum ModelParameterization {
        Dense {
            #[serde(rename = "totalParameters")]
            total_parameters: u64,
        },
        MixtureOfExperts {
            #[serde(rename = "totalParameters")]
            total_parameters: u64,
            #[serde(rename = "activeParameters")]
            active_parameters: u64,
        },
    }

    /// The lab that develops a model, from the catalog's lab table. `country` is its ISO 3166-1
    /// alpha-2 code.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelDeveloper {
        pub lab: LabId,
        pub name: String,
        pub country: String,
    }

    /// Whether Magnitude runs a model family now or will.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum ModelFamilyStatus {
        Supported,
        ComingSoon,
    }

    /// A family of models Magnitude runs, by the GGUF architectures its models declare; fine-tunes and
    /// re-uploads of these architectures run too.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelFamily {
        pub name: String,
        pub developer: ModelDeveloper,
        pub architectures: Vec<String>,
        pub status: ModelFamilyStatus,
    }

    /// The projector bundled with a curated Explore quant, if it supports vision input.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ExploreProjector {
        pub path: String,
        pub size_bytes: u64,
    }

    /// The Hugging Face artifact for a curated Explore quant, sufficient to install it through
    /// the unified Hugging Face add/download pipeline.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ExploreQuant {
        pub repository: HuggingFaceRepositoryId,
        pub path: HuggingFaceArtifactSelector,
        pub revision: String,
        pub name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub projector: Option<ExploreProjector>,
        pub download_bytes: u64,
    }

    /// A curated Explore model's separately packaged drafter: its method, direct artifact reference,
    /// publishing repository, and download size.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ExploreDrafter {
        pub method: SpeculativeMethod,
        pub reference: DrafterReference,
        pub repository: HuggingFaceRepositoryId,
        pub size_bytes: u64,
    }

    /// Read-only Explore overlay metadata for a recommended Hugging Face model variant.
    /// `id` is its canonical Hugging Face model ID (`hf:<owner>/<repo>/<first-shard>`).
    /// `group_id` groups quant variants of the same model into one recommendation ladder.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ExploreModel {
        pub id: ModelId,
        pub group_id: String,
        pub display_name: String,
        pub variant_label: String,
        pub description: String,
        pub release_date: ModelReleaseDate,
        pub license: String,
        pub source_urls: Vec<String>,
        pub parameterization: ModelParameterization,
        pub developer: ModelDeveloper,
        pub intelligence: u32,
        pub quant: ExploreQuant,
        pub quantization_aware: bool,
        pub desired: ReadyModel,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub drafter: Option<ExploreDrafter>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub legacy_aliases: Vec<String>,
    }

    /// Read-only Explore feed: recommended models, supported model families, and one-way legacy
    /// alias migration maps for pre-upgrade `<base>:<variant>` model and drafter IDs.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ExploreResponse {
        pub models: Vec<ExploreModel>,
        pub families: Vec<ModelFamily>,
        #[serde(default)]
        pub legacy_aliases: std::collections::BTreeMap<String, ModelId>,
        #[serde(default)]
        pub legacy_drafter_aliases: std::collections::BTreeMap<String, DrafterReference>,
    }

    /// Where a scanned local model was found.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum FoundSource {
        HuggingFaceCache,
        LmStudio,
        LlamaCpp,
        Ollama,
        Folder {
            #[cfg_attr(feature = "openapi", schema(value_type = String))]
            path: PathBuf,
        },
    }

    /// How a local model came to be on this computer, which decides who owns its files.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum LocalModelOrigin {
        Added {
            repository: HuggingFaceRepositoryId,
            commit: String,
        },
        Found {
            source: FoundSource,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct LocalModelFile {
        #[cfg_attr(feature = "openapi", schema(value_type = String))]
        pub path: PathBuf,
        pub size_bytes: u64,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum LocalModelState {
        NotInstalled,
        #[serde(rename_all = "camelCase")]
        Ready {
            installation: ResolvedModelInstallation,
            model: ReadyModel,
        },
        #[serde(rename_all = "camelCase")]
        Unavailable {
            installation: ResolvedModelInstallation,
            failure: ModelFailure,
        },
    }

    /// A reason the engine raises, typed where it raises it. `DraftArchitecture` is a separate drafter
    /// whose architecture no drafter family binds, such as a Nemotron-H MTP file. `UnsupportedFormat`
    /// is the service's own: a found model whose files are not GGUF, such as an Ollama model stored for
    /// its MLX runner.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum KnownUnsupportedReason {
        Architecture {
            architecture: String,
        },
        WeightTypes {
            types: Vec<WeightTypeCount>,
        },
        RopeScaling {
            kind: String,
        },
        UnrecognizedTensor {
            name: String,
        },
        UnrecognizedMetadata {
            key: String,
        },
        MissingMetadata {
            key: String,
        },
        Tokenizer {
            model: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            pre: Option<String>,
        },
        ChatTemplate,
        KernelDomain {
            backend: String,
            entry: String,
            statics: Vec<KernelStatic>,
        },
        Backend {
            backend: String,
        },
        TargetMismatch {
            detail: String,
        },
        TiedOutputHead,
        DraftArchitecture {
            architecture: String,
        },
        Unreadable,
        UnsupportedFormat,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct UnrecognizedUnsupportedReason {
        #[serde(rename = "_tag")]
        pub tag: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub detail: Option<String>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct WeightTypeCount {
        pub ggml_type: String,
        pub tensor_count: u32,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct KernelStatic {
        pub name: String,
        pub value: u64,
    }

    /// The shape a drafter binds to. Requantizations, finetunes and abliterations keep it, so it
    /// matches a model to its parent catalog model when nothing else does.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelFingerprint {
        pub architecture: String,
        pub block_count: u32,
        pub embedding_length: u32,
        pub head_count: u32,
        pub head_count_kv: u32,
        pub key_length: u32,
        pub vocab_size: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub expert_count: Option<u32>,
        pub tokenizer_digest: String,
    }

    /// Whether the engine binds a model's drafter. `None` means no drafter was configured.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum DrafterVerdict {
        None,
        #[serde(rename_all = "camelCase")]
        Bound {
            method: SpeculativeMethod,
            memory_bytes: u64,
        },
        Rejected {
            reasons: Vec<UnsupportedReason>,
            detail: String,
        },
    }

    /// Whether the engine binds a model's projector. `None` means the model has no projector; a
    /// `Rejected` projector leaves the model assessed and served without it, taking text input only.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ProjectorVerdict {
        None,
        Bound,
        Rejected {
            reasons: Vec<UnsupportedReason>,
            detail: String,
        },
    }

    /// A drafter's files, independent of which model uses it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum DrafterReference {
        Embedded,
        HuggingFace {
            repository: HuggingFaceRepositoryId,
            commit: String,
            path: String,
        },
        Local {
            #[cfg_attr(feature = "openapi", schema(value_type = String))]
            path: PathBuf,
        },
    }

    /// Where a drafter candidate comes from, in the order automatic choice prefers: a separate drafter
    /// in the model's own repository or folder, a curated Magnitude drafter, MTP heads built
    /// into the model, then a drafter the user entered, which is never chosen automatically.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum DrafterCategory {
        NextToModel,
        CuratedDrafter,
        BuiltIn,
        Other,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum DrafterLineage {
        Exact,
        Lineage,
        Fingerprint,
        None,
    }

    /// Why a model's automatic drafter was withheld on this machine.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum DrafterWithheldReason {
        /// The model does not fit this computer with its automatic drafter (or does not fit
        /// plain).
        DoesNotFit,
    }

    /// One drafter a model may use. `automatic` says whether automatic choice may take it: the engine
    /// binds it, the user didn't enter it, and with it the model still fits when it fits without one.
    /// `withheld_reason` names why an eligible bound candidate was not marked `automatic`.
    /// The first automatic candidate, in order, is the preselected drafter.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct DrafterCandidate {
        pub category: DrafterCategory,
        pub reference: DrafterReference,
        pub name: String,
        pub label: String,
        pub size_bytes: u64,
        pub lineage: DrafterLineage,
        pub verdict: DrafterVerdict,
        pub automatic: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub withheld_reason: Option<DrafterWithheldReason>,
        pub on_this_computer: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub method: Option<SpeculativeMethod>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum AttachedDrafterState {
        Ready,
        NotInstalled,
        Rejected {
            reasons: Vec<UnsupportedReason>,
            detail: String,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct AttachedDrafter {
        pub reference: DrafterReference,
        /// How the engine binds it; a drafter it rejects has no method.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub method: Option<SpeculativeMethod>,
        pub state: AttachedDrafterState,
        pub update_available: bool,
    }

    /// The drafter a custom model should use: the recommended one, none, or an exact reference, whose
    /// method the engine works out from the drafter and the model.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum DrafterChoice {
        Auto,
        None,
        Reference { reference: DrafterReference },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct DrafterAttachment {
        pub model_id: ModelId,
        pub drafter: DrafterChoice,
    }

    /// A model's configured serving context: automatic (largest fitting rung at or above 32K) or a
    /// fixed rung on the model's context ladder.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ContextChoice {
        #[default]
        Auto,
        Fixed {
            tokens: u32,
        },
    }

    impl ContextChoice {
        pub fn is_auto(&self) -> bool {
            matches!(self, Self::Auto)
        }
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ContextAttachment {
        pub model_id: ModelId,
        pub context: ContextChoice,
    }

    /// Whether a model's vision projector is served: automatic (use paired projector if present)
    /// or disabled (never load or assess the projector).
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum VisionChoice {
        #[default]
        Auto,
        Disabled,
    }

    impl VisionChoice {
        pub fn is_auto(&self) -> bool {
            matches!(self, Self::Auto)
        }

        pub fn is_disabled(&self) -> bool {
            matches!(self, Self::Disabled)
        }
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct VisionAttachment {
        pub model_id: ModelId,
        pub vision: VisionChoice,
    }

    /// Per-model default sampling parameters applied by local inference APIs when a request omits them.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct SamplingParameters {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub temperature: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub top_p: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub top_k: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub min_p: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub repetition_penalty: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub presence_penalty: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub frequency_penalty: Option<f32>,
    }

    impl SamplingParameters {
        /// Validate every present field against the engine's sampling bounds.
        pub fn validate(&self) -> Result<(), &'static str> {
            let finite_in = |value: f32, range: std::ops::RangeInclusive<f32>| {
                value.is_finite() && range.contains(&value)
            };
            if let Some(temperature) = self.temperature
                && !finite_in(temperature, 0.0..=2.0)
            {
                return Err("temperature must be finite and between 0 and 2");
            }
            if let Some(top_p) = self.top_p
                && (!finite_in(top_p, 0.0..=1.0) || top_p == 0.0)
            {
                return Err("top_p must be finite, greater than 0 and at most 1");
            }
            if let Some(top_k) = self.top_k
                && top_k > 1 << 24
            {
                return Err("top_k exceeds the supported range");
            }
            if let Some(min_p) = self.min_p
                && !finite_in(min_p, 0.0..=1.0)
            {
                return Err("min_p must be finite and between 0 and 1");
            }
            if let Some(repetition_penalty) = self.repetition_penalty
                && (!repetition_penalty.is_finite() || repetition_penalty <= 0.0)
            {
                return Err("repetition_penalty must be finite and positive");
            }
            if let Some(presence_penalty) = self.presence_penalty
                && !finite_in(presence_penalty, -2.0..=2.0)
            {
                return Err(
                    "presence_penalty and frequency_penalty must be finite and between -2 and 2",
                );
            }
            if let Some(frequency_penalty) = self.frequency_penalty
                && !finite_in(frequency_penalty, -2.0..=2.0)
            {
                return Err(
                    "presence_penalty and frequency_penalty must be finite and between -2 and 2",
                );
            }
            Ok(())
        }
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct SamplingAttachment {
        pub model_id: ModelId,
        pub sampling: SamplingParameters,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ImageTokensAttachment {
        pub model_id: ModelId,
        #[cfg_attr(feature = "openapi", schema(value_type = u32, minimum = 1))]
        pub tokens: NonZeroU32,
    }

    /// A model on this computer (added via Magnitude or found in an external location).
    /// `drafter_pending`: its drafter choice is automatic and its automatic drafter isn't worked out
    /// yet, so it has no drafter for now rather than none. `drafter_withheld`: its drafter choice is
    /// automatic and the model only fits this computer without its recommended drafter, so it is
    /// fetched and served without one. `update_commit` is set only for an added model whose
    /// repository's `main` has moved to a commit where its target file has other content.
    /// `legacy_aliases` are historical `<base>:<variant>` IDs or matching external `local:` IDs that
    /// clients resolve to this model so references stored before an upgrade keep working.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct LocalModel {
        pub model_id: ModelId,
        pub origin: LocalModelOrigin,
        pub display_name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub variant_label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub variant_of: Option<ModelId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub developer: Option<ModelDeveloper>,
        pub files: Vec<LocalModelFile>,
        pub size_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub projector: Option<LocalModelFile>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub drafter: Option<AttachedDrafter>,
        pub drafter_pending: bool,
        #[serde(default)]
        pub drafter_withheld: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub drafter_withheld_reason: Option<DrafterWithheldReason>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub recommended_drafter: Option<DrafterCandidate>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub license: Option<String>,
        pub profile: ServingProfile,
        #[serde(default)]
        pub context_choice: ContextChoice,
        #[serde(default)]
        pub vision_choice: VisionChoice,
        pub state: LocalModelState,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub update_commit: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub legacy_aliases: Vec<String>,
    }

    /// A GGUF found on this computer that the engine cannot execute, or a directory inside a model
    /// location that Magnitude can't read, which may hold more models.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct UnsupportedLocalModel {
        pub display_name: String,
        pub origin: LocalModelOrigin,
        #[cfg_attr(feature = "openapi", schema(value_type = String))]
        pub path: PathBuf,
        pub reasons: Vec<UnsupportedReason>,
        pub detail: String,
    }

    /// `models` are the local models to offer and assess; `hidden` are the ones the configuration
    /// hides, listed so a client can unhide them, and never assessed. `unsupported` are GGUF groups
    /// that cannot be read at all, and directories inside a location that cannot be read (the rest of
    /// the location is still listed); a readable model the engine rejects stays in `models` with an
    /// `Unsupported` assessment.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct LocalModelsResponse {
        pub revision: u64,
        pub reconciliation_complete: bool,
        pub models: Vec<LocalModel>,
        pub hidden: Vec<LocalModel>,
        pub unsupported: Vec<UnsupportedLocalModel>,
    }

    /// The result of removing an added model's Magnitude-owned files. Files in external locations
    /// are never touched, so the model may remain as found.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct LocalModelRemoval {
        pub model_id: ModelId,
        pub removed: bool,
        pub freed_bytes: u64,
    }

    /// Magnitude-owned drafter packages removed because no model uses them any more.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct DrafterPruning {
        pub removed: Vec<ModelPackageId>,
        pub freed_bytes: u64,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum ModelRootKind {
        HuggingFaceCache,
        LmStudio,
        LlamaCpp,
        Ollama,
        Folder,
    }

    /// One resolved location ICN scans. ACN resolves the paths; ICN never guesses them.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelRoot {
        pub kind: ModelRootKind,
        #[cfg_attr(feature = "openapi", schema(value_type = String))]
        pub path: PathBuf,
        pub enabled: bool,
    }

    /// A model added from Hugging Face: its repository and the path of its first shard, which its
    /// `hf:` ID names (the other shards of a split model follow from that shard's name), the pinned
    /// commit, and a projector path in the repository at it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct AddedModel {
        pub repository: HuggingFaceRepositoryId,
        pub path: HuggingFaceArtifactSelector,
        pub revision: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub projector: Option<String>,
    }

    /// The whole local-models configuration ACN owns and hands to ICN, at spawn and after every
    /// change. Applying it is idempotent.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct LocalModelsConfiguration {
        pub roots: Vec<ModelRoot>,
        pub added: Vec<AddedModel>,
        pub hidden: Vec<ModelId>,
        pub drafters: Vec<DrafterAttachment>,
        #[serde(default)]
        pub contexts: Vec<ContextAttachment>,
        #[serde(default)]
        pub sampling: Vec<SamplingAttachment>,
        #[serde(default)]
        pub vision: Vec<VisionAttachment>,
        #[serde(default)]
        pub image_tokens: Vec<ImageTokensAttachment>,
    }

    /// Files not yet added: a Hugging Face repository at a commit, or a local directory.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum CandidateSource {
        HuggingFace {
            repository: HuggingFaceRepositoryId,
            commit: String,
        },
        Local {
            #[cfg_attr(feature = "openapi", schema(value_type = String))]
            path: PathBuf,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct CandidateFile {
        pub path: String,
        pub size_bytes: u64,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct CandidateDrafter {
        pub reference: DrafterReference,
        pub method: SpeculativeMethod,
    }

    /// A target (shards in order), projector and drafter, by paths relative to `source`.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelCandidate {
        pub source: CandidateSource,
        pub target: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub projector: Option<CandidateFile>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub drafter: Option<CandidateDrafter>,
        #[serde(default, skip_serializing_if = "ContextChoice::is_auto")]
        pub context: ContextChoice,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum CandidateInspectionRequest {
        HuggingFace {
            repository: HuggingFaceRepositoryId,
            revision: String,
        },
        Local {
            #[cfg_attr(feature = "openapi", schema(value_type = String))]
            path: PathBuf,
        },
    }

    /// One version of a candidate. `download_bytes` is what adding it downloads before any drafter:
    /// its files and the repository's projector, or nothing when it is already on this computer or
    /// is a local file used in place.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct CandidateVersion {
        pub label: String,
        pub model_id: ModelId,
        pub files: Vec<CandidateFile>,
        pub size_bytes: u64,
        pub download_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub assessment: Option<ModelAssessment>,
        pub recommended: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub on_this_computer: Option<ModelId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub drafter: Option<DrafterCandidate>,
    }

    /// The repository step: every version with the engine's verdict, or why none can run.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct CandidateInspection {
        pub source: CandidateSource,
        pub display_name: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub license: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub variant_of: Option<ModelId>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub developer: Option<ModelDeveloper>,
        pub versions: Vec<CandidateVersion>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub projector: Option<CandidateFile>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub unsupported_architecture: Option<Vec<UnsupportedReason>>,
    }

    /// What an inspection is doing, with how much of it is done: reading each file's GGUF header,
    /// checking each version against this computer, then checking the drafters of the version it
    /// recommends. A drafter total counts the drafter checks known so far, so it can grow.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum CandidateInspectionPhase {
        ReadingHeaders { completed: u32, total: u32 },
        CheckingVersions { completed: u32, total: u32 },
        CheckingDrafters { version: String, completed: u32, total: u32 },
    }

    /// A version as an inspection in progress knows it: its label and size, and its plain verdict
    /// once checked. While headers are read, the rows are the repository's GGUFs named by their files;
    /// from the version checks on, they are the versions the inspection returns.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct CandidateVersionProgress {
        pub label: String,
        pub size_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub assessment: Option<ModelAssessment>,
    }

    /// How far an inspection has got, each version's verdict included as soon as it is known.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct CandidateInspectionProgress {
        pub phase: CandidateInspectionPhase,
        pub versions: Vec<CandidateVersionProgress>,
    }

    /// One event of an inspection's stream: progress, in order, then the inspection itself.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum CandidateInspectionEvent {
        Progress { progress: CandidateInspectionProgress },
        Inspected { inspection: CandidateInspection },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum DrafterCandidatesRequest {
        Candidate {
            candidate: ModelCandidate,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            other: Option<String>,
        },
        #[serde(rename_all = "camelCase")]
        Model {
            model_id: ModelId,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            other: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            vision: Option<VisionChoice>,
        },
    }

    /// Drafter candidates for one target, in the product's category order. `entered` is the listed
    /// reference the request's different drafter resolves to: a listed candidate that is the same file
    /// (a catalog drafter by its package, otherwise the same repository, commit and path), else the
    /// different drafter's own Other row; absent without a different drafter.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct DrafterCandidatesResponse {
        pub candidates: Vec<DrafterCandidate>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub entered: Option<DrafterReference>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ContextCandidatesRequest {
        Candidate {
            candidate: ModelCandidate,
        },
        #[serde(rename_all = "camelCase")]
        Model {
            model_id: ModelId,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            vision: Option<VisionChoice>,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ContextDrafterEffect {
        Unlocks { method: SpeculativeMethod },
        Withholds { method: SpeculativeMethod },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ContextRungPreview {
        pub tokens: u32,
        pub is_native: bool,
        pub fits: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub shortfall_bytes: Option<u64>,
        pub memory_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub placement: Option<ModelPlacement>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub residency: Option<ModelResidency>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub drafter_effect: Option<ContextDrafterEffect>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ContextCandidatesResponse {
        pub native_limit: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub auto_rung: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub auto_shortfall_bytes: Option<u64>,
        pub rungs: Vec<ContextRungPreview>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ModelOptimizationStage {
        Waiting,
        Preparing,
        Compiling,
        Tuning,
    }

    /// Kernel tuning after a verified download, in tuning work units. `Waiting` has not finished and
    /// waits for the device, which a resident or loading model holds (0 of 0); `Preparing` opens the
    /// device and counts the units (0 of 0); `device` is the device a load would select, once
    /// previewed. A load of the model whose own Prepare tunes reports that Prepare's progress.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelOptimizationProgress {
        pub stage: ModelOptimizationStage,
        pub completed: u64,
        pub total: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub device: Option<ModelLoadDevice>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum ModelPackageOperand {
        #[serde(rename_all = "camelCase")]
        Installed { package_id: ModelPackageId },
        #[serde(rename_all = "camelCase")]
        SourceBacked { package: ModelPackage },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum ModelBundleInput {
        #[serde(rename_all = "camelCase")]
        Standalone {
            package: ModelPackageOperand,
            #[serde(default, skip_serializing_if = "VisionChoice::is_auto")]
            vision: VisionChoice,
        },
        #[serde(rename_all = "camelCase")]
        SpeculativeDecoding {
            target: ModelPackageOperand,
            draft_source: SpeculativeDraftSourceInput,
            method: SpeculativeMethod,
            #[serde(default, skip_serializing_if = "VisionChoice::is_auto")]
            vision: VisionChoice,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum SpeculativeDraftSourceInput {
        Embedded,
        Separate { draft: ModelPackageOperand },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelAssessmentProfile {
        pub profile: ServingProfile,
        pub performance_context_tokens: Vec<u32>,
        #[serde(default, skip_serializing_if = "ContextChoice::is_auto")]
        pub context_choice: ContextChoice,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelAssessmentSubject {
        pub model_id: ModelId,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct MemoryAssessment {
        pub memory_domain_id: crate::MemoryDomainId,
        pub capacity_bytes: u64,
        pub required_bytes: u64,
        pub remaining_bytes: i64,
    }

    /// What a fitting model's required memory holds across every domain: its weights, the
    /// conversation's state at the served context, and everything else the load holds.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct MemoryBreakdown {
        pub weights_bytes: u64,
        pub context_bytes: u64,
        pub overhead_bytes: u64,
    }

    /// Where a fitting model's weights are held as it runs, as its files store them, so the four sum
    /// to its weights: `device_bytes` in the serving device's memory (GPU memory, or unified memory on
    /// Apple silicon); `host_bytes` in host RAM beside a discrete device; `disk_bytes` the routed
    /// experts neither holds, streamed from the model file as steps miss them; `lookup_disk_bytes` the
    /// rows of tables read by row (an embedding) that host RAM has no room to cache beside the model,
    /// which each token looks up a few rows of on disk. What it holds beside its weights is its memory
    /// breakdown's.
    /// Multi-GPU placement details for an assessed or loaded model.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelMeshPlacement {
        pub gpu_count: u32,
        #[serde(default)]
        pub devices: Vec<crate::HardwareDeviceId>,
        #[serde(default)]
        pub split_percents: Vec<u8>,
        #[serde(default)]
        pub gpu_split_bytes: Vec<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub interconnect: Option<crate::HardwareInterconnect>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub single_gpu_reason: Option<String>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelPlacement {
        pub device_bytes: u64,
        pub host_bytes: u64,
        pub disk_bytes: u64,
        pub lookup_disk_bytes: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub mesh: Option<ModelMeshPlacement>,
    }

    /// An estimated decode speed at one context depth, in tokens per second per conversation, from
    /// the costs measured of this machine's selected executor: what the engine's own kernels achieve
    /// on it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct PerformanceEvidence {
        pub context_tokens: u32,
        pub estimated_tokens_per_second: f64,
    }

    /// A fitting model's speed estimates from this machine's measurements.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelPerformance {
        /// This machine's measurements do not exist yet: the measurement job has not stored them.
        Pending,
        /// A measurement the estimate needs could not be taken on this machine.
        Unavailable { failure: ModelFailure },
        /// One decode-speed estimate per requested depth, ascending.
        Estimated { samples: Vec<PerformanceEvidence> },
    }

    /// How a fitting model holds its weights, and its decode speed held that way.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelResidency {
        /// Every weight in memory.
        Resident { performance: ModelPerformance },
        /// The routed experts streamed through an expert bank (`bank`). `performance` is at the
        /// bank's slots; `floor_performance` is at its floor.
        #[serde(rename_all = "camelCase")]
        Streamed {
            bank: StreamedBank,
            performance: ModelPerformance,
            floor_performance: ModelPerformance,
        },
    }

    /// A streamed fit's expert bank: of each routed layer's `experts`, at least `floorSlots` in
    /// memory, growing to `slots` where this machine's memory allows, fewer than every expert; and
    /// where the experts it lacks are kept (`coldExperts`).
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields, try_from = "StreamedBankParts")]
    pub struct StreamedBank {
        #[cfg_attr(feature = "openapi", schema(value_type = u64, minimum = 1))]
        pub(super) experts: NonZeroU64,
        pub(super) slots: u64,
        pub(super) floor_slots: u64,
        pub(super) cold_experts: ColdExperts,
    }

    /// Where a streamed fit keeps the experts its bank lacks.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ColdExperts {
        /// Read from the model file on demand (unified memory).
        Disk,
        /// In a host-RAM tier as host memory lets it grow, the rest read from the model file (a
        /// discrete device). `cache_bytes` is what the tier holds past its floor: cache the load
        /// grows into free host RAM, which no memory domain's required bytes count.
        #[serde(rename_all = "camelCase")]
        HostRam { cache_bytes: u64 },
    }

    /// The state of the measurement job, which measures this machine's selected executor in a
    /// worker process of its own, so that speed estimates can be made. It runs while no model is
    /// loading or being optimized, and while no request holds a loaded model, beside which it runs
    /// once that model has made room for it. It moves from `Unmeasured` to `Measuring`, then to
    /// `Measured`, or to `Failed` and back to `Measuring` at its retry, or back to `Unmeasured` when
    /// a load or a request preempts the job.
    /// Phase of the one-time hardware benchmark job, advancing monotonically.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum MeasurementPhase {
        /// Baseline GPU/CPU compute, attention, and dispatch probes.
        Baseline,
        /// Memory transfer, expert conversion, and SSD read speed probes.
        MemoryAndStorage,
        /// Decode token-generation kernel probes.
        TokenGeneration,
        /// Prompt-processing kernel probes.
        PromptProcessing,
        /// Long-context KV-cache attention probes.
        LongContextAttention,
    }

    /// Standing progress reported while the hardware benchmark job runs.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct MeasurementProgress {
        pub completed: u32,
        pub total: u32,
        pub phase: MeasurementPhase,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum MeasurementState {
        /// Measurements are missing and no job has run yet: it waits for the device to be free.
        Unmeasured,
        /// A job is measuring this machine.
        #[serde(rename_all = "camelCase")]
        Measuring {
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            progress: Option<MeasurementProgress>,
        },
        /// Every measurement that estimates read is stored, or recorded as unobtainable on this
        /// machine.
        Measured,
        /// The last job did not store every measurement; the next starts at `retry_at`
        /// (milliseconds since the Unix epoch).
        #[serde(rename_all = "camelCase")]
        Failed { retry_at: u64 },
    }

    /// The highest context rung below 32K at which an otherwise `DoesNotFit` model still fits.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct TightFitContext {
        pub tokens: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub estimated_tokens_per_second: Option<f64>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum ModelAssessment {
        /// A fitting model at `served`, the largest context tier within `profile` at which its
        /// standard workload fits this computer, where it is placed by tier, how it holds its weights,
        /// and its decode-speed estimates held that way up to `served`.
        #[serde(rename_all = "camelCase")]
        Fits {
            profile: ServingProfile,
            served: ServingProfile,
            assessment_id: ModelAssessmentId,
            memory: Vec<MemoryAssessment>,
            memory_breakdown: MemoryBreakdown,
            placement: ModelPlacement,
            residency: ModelResidency,
            projector: ProjectorVerdict,
            drafter: DrafterVerdict,
        },
        /// A model that fits at no context tier: `deficit_bytes` is its shortfall at the smallest,
        /// `shortfall`.
        #[serde(rename_all = "camelCase")]
        DoesNotFit {
            profile: ServingProfile,
            shortfall: ServingProfile,
            assessment_id: ModelAssessmentId,
            memory: Vec<MemoryAssessment>,
            limiting_resource: String,
            deficit_bytes: u64,
            projector: ProjectorVerdict,
            drafter: DrafterVerdict,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            tight_fit_context: Option<TightFitContext>,
            #[serde(default, skip_serializing_if = "std::ops::Not::not")]
            fits_without_vision: bool,
        },
        /// The engine cannot execute a custom model, with every reason it found. A catalog model is
        /// never unsupported: the pool drops a catalog target the engine cannot execute as a release
        /// defect. An unreadable file has no serving profile.
        Unsupported {
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            profile: Option<ServingProfile>,
            reasons: Vec<UnsupportedReason>,
            detail: String,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum ModelAssessmentEntryState {
        Assessing,
        #[serde(rename_all = "camelCase")]
        Assessed {
            capabilities: ModelCapabilities,
            template_fingerprint: String,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            fingerprint: Option<ModelFingerprint>,
            #[serde(default)]
            drafter_withheld: bool,
            #[serde(default)]
            context_choice: ContextChoice,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            drafter_withheld_reason: Option<DrafterWithheldReason>,
            profiles: Vec<ModelAssessment>,
        },
        Dropped,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelAssessmentEntry {
        pub subject: ModelAssessmentSubject,
        pub state: ModelAssessmentEntryState,
    }

    /// Model assessments snapshot. `Pending` until local models have been reconciled.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum ModelAssessmentDomainSnapshot {
        #[serde(rename_all = "camelCase")]
        Pending { source_revision: u64 },
        #[serde(rename_all = "camelCase")]
        Available {
            source_revision: u64,
            entries: Vec<ModelAssessmentEntry>,
        },
    }

    /// Every model assessment in the service's current environment: its structure is established at
    /// service start, and its identity changes when the measurement job stores this machine's
    /// measurements.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelAssessmentsSnapshot {
        pub revision: u64,
        pub environment_id: AssessmentEnvironmentId,
        pub models: ModelAssessmentDomainSnapshot,
        /// Whether this machine's measurements, which speed estimates read, exist.
        pub measurement: MeasurementState,
    }

    /// A download of a model's `part`, by intent: the service works out its files from the
    /// local-models configuration and keeps the request until it ends, resolving it again after a
    /// restart. Every `ModelDownload` it produces is for `model_id`.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct StartModelDownloadRequest {
        pub model_id: ModelId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub part: Option<LocalModelPart>,
    }

    /// Which part of a model a download fetches: without one, an added model's files at its pinned
    /// commit with the drafter it downloads with; `Projector`, only its vision projector; `Drafter`,
    /// only the drafter its choice resolves to; `Update`, an added model's files at the commit its
    /// repository has moved to.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "PascalCase")]
    pub enum LocalModelPart {
        Projector,
        Drafter,
        Update,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum ModelDownloadState {
        #[serde(rename_all = "camelCase")]
        Pending {
            completed_bytes: u64,
            total_bytes: u64,
        },
        #[serde(rename_all = "camelCase")]
        Downloading {
            stage: DownloadStage,
            completed_bytes: u64,
            total_bytes: u64,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            bytes_per_second: Option<u64>,
        },
        Optimizing {
            progress: ModelOptimizationProgress,
        },
        Completed,
        #[serde(rename_all = "camelCase")]
        Failed {
            completed_bytes: u64,
            total_bytes: u64,
            failure: DownloadFailure,
            acknowledged: bool,
        },
        #[serde(rename_all = "camelCase")]
        Cancelled {
            completed_bytes: u64,
            total_bytes: u64,
        },
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelDownload {
        pub id: ModelDownloadId,
        pub bundle: ServableModelBundle,
        pub for_model: ModelId,
        pub state: ModelDownloadState,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct StartModelDownloadResponse {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub download: Option<ModelDownload>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    pub struct ModelDownloadsResponse {
        pub downloads: Vec<ModelDownload>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelLoadPlan {
        /// The engine-resolved supported maximum context: the serving ceiling.
        pub context_window_tokens: u32,
        /// The load's startup peak claim in the selected device's allocation domain (system RAM or
        /// dedicated VRAM). It excludes future context growth, which is claimed as history grows.
        pub required_memory_bytes: u64,
        pub device: ModelLoadDevice,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        pub devices: Vec<ModelLoadDevice>,
    }

    /// The execution device a model load uses.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct ModelLoadDevice {
        pub id: crate::HardwareDeviceId,
        pub backend: crate::ExecutionBackend,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ModelLoadStage {
        /// Waiting for memory admission.
        Queued,
        /// Resolving, planning and opening the device.
        Preparing,
        /// Compiling baseline kernels for the device; only a cold load enters it.
        Compiling,
        /// Tuning kernels for the device; only a load that tunes enters it.
        Optimizing,
        /// Loading/qualifying compiled programs and planning execution graphs.
        Initializing,
        LoadingWeights,
        /// State allocation, warm-up and readiness verification.
        Finalizing,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid model ID: {message}")]
pub struct ModelIdError {
    message: String,
}

fn model_id_error(message: impl Into<String>) -> ModelIdError {
    ModelIdError {
        message: message.into(),
    }
}

fn validate_normalized_component(value: &str, label: &str) -> Result<(), ModelIdError> {
    if value.is_empty() {
        return Err(model_id_error(format!("{label} must not be empty")));
    }
    if matches!(value, "." | "..") {
        return Err(model_id_error(format!(
            "{label} must not be a traversal component"
        )));
    }
    if value.contains('\\') {
        return Err(model_id_error(format!(
            "{label} must not contain a backslash"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(model_id_error(format!(
            "{label} must not contain control characters"
        )));
    }
    if value.nfc().ne(value.chars()) {
        return Err(model_id_error(format!(
            "{label} must be NFC-normalized UTF-8"
        )));
    }
    Ok(())
}

impl LocalModelHash {
    /// 48 bits: about one chance in 560 million of two models clashing among 1,000 on a computer.
    /// Fixed, so an ID never depends on other files.
    pub const LENGTH: usize = 12;

    pub fn new(value: impl Into<String>) -> Result<Self, ModelIdError> {
        let value = value.into();
        if value.len() != Self::LENGTH
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(model_id_error(format!(
                "local model hash must be {} lowercase hex characters",
                Self::LENGTH
            )));
        }
        Ok(Self(value))
    }

    /// The hash of a model's lowercase hex content digest.
    pub fn of_digest(digest: &str) -> Result<Self, ModelIdError> {
        Self::new(digest.get(..Self::LENGTH).unwrap_or(digest))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for LocalModelHash {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl LocalModelLabel {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelIdError> {
        let value = value.into();
        if value.is_empty()
            || !value.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || b"._-".contains(&byte)
            })
        {
            return Err(model_id_error(
                "local model label must be lowercase ASCII letters, digits, '.', '_' and '-'",
            ));
        }
        Ok(Self(value))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for LocalModelLabel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl HuggingFaceRepositoryId {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelIdError> {
        let value = value.into();
        let mut components = value.split('/');
        let owner = components.next().unwrap_or_default();
        let repository = components.next().unwrap_or_default();
        if components.next().is_some() {
            return Err(model_id_error(
                "repository must have exactly owner and repository components",
            ));
        }
        validate_normalized_component(owner, "owner")?;
        validate_normalized_component(repository, "repository")?;
        Ok(Self(value))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Serialize for HuggingFaceRepositoryId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for HuggingFaceRepositoryId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(de::Error::custom)
    }
}

impl HuggingFaceArtifactSelector {
    pub fn new(value: impl Into<String>) -> Result<Self, ModelIdError> {
        let value = value.into();
        if value.starts_with('/') {
            return Err(model_id_error(
                "artifact selector must be repository-relative",
            ));
        }
        if value.contains('\\') {
            return Err(model_id_error(
                "artifact selector must not contain a backslash",
            ));
        }
        if !value.to_ascii_lowercase().ends_with(".gguf") {
            return Err(model_id_error(
                "artifact selector must identify a GGUF file",
            ));
        }
        for component in value.split('/') {
            validate_normalized_component(component, "artifact selector component")?;
        }
        Ok(Self(value))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Serialize for HuggingFaceArtifactSelector {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for HuggingFaceArtifactSelector {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::new(String::deserialize(deserializer)?).map_err(de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ParsedModelId {
    HuggingFace {
        repository_id: HuggingFaceRepositoryId,
        artifact_selector: HuggingFaceArtifactSelector,
    },
    Local {
        label: LocalModelLabel,
        hash: LocalModelHash,
    },
}

impl ModelId {
    #[must_use]
    pub fn hugging_face(
        repository_id: &HuggingFaceRepositoryId,
        artifact_selector: &HuggingFaceArtifactSelector,
    ) -> Self {
        Self(format!("hf:{}/{}", repository_id.0, artifact_selector.0))
    }

    #[must_use]
    pub fn local(label: &LocalModelLabel, hash: &LocalModelHash) -> Self {
        Self(format!("local:{}:{}", label.0, hash.0))
    }

    /// What names the model: a `local:` ID's hash, or an `hf:` ID whole.
    fn identity(&self) -> (bool, &str) {
        match self.0.strip_prefix("local:").and_then(|rest| rest.rsplit_once(':')) {
            Some((_, hash)) => (true, hash),
            None => (false, &self.0),
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn parsed(&self) -> ParsedModelId {
        parse_model_id(&self.0).expect("ModelId construction validates its private representation")
    }
}

impl FromStr for ModelId {
    type Err = ModelIdError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        parse_model_id(value)?;
        Ok(Self(value.to_owned()))
    }
}

fn parse_model_id(value: &str) -> Result<ParsedModelId, ModelIdError> {
    if let Some(remainder) = value.strip_prefix("hf:") {
        let mut components = remainder.splitn(3, '/');
        let owner = components.next().unwrap_or_default();
        let repository = components.next().unwrap_or_default();
        let selector = components.next().unwrap_or_default();
        return Ok(ParsedModelId::HuggingFace {
            repository_id: HuggingFaceRepositoryId::new(format!("{owner}/{repository}"))?,
            artifact_selector: HuggingFaceArtifactSelector::new(selector)?,
        });
    }

    if let Some(rest) = value.strip_prefix("local:") {
        let (label, hash) = rest
            .rsplit_once(':')
            .ok_or_else(|| model_id_error("local model ID must be local:<label>:<hash>"))?;
        return Ok(ParsedModelId::Local {
            label: LocalModelLabel::new(label)?,
            hash: LocalModelHash::new(hash)?,
        });
    }

    Err(model_id_error(
        "model ID must begin with hf: or local:",
    ))
}

impl fmt::Display for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl PartialEq for ModelId {
    fn eq(&self, other: &Self) -> bool {
        self.identity() == other.identity()
    }
}

impl Eq for ModelId {}

impl PartialOrd for ModelId {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ModelId {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.identity().cmp(&other.identity())
    }
}

impl std::hash::Hash for ModelId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.identity().hash(state);
    }
}

impl Serialize for ModelId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ModelId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse()
            .map_err(de::Error::custom)
    }
}

macro_rules! impl_validated_string {
    ($type:ty, $constructor:expr) => {
        impl Serialize for $type {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
            {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $type {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                ($constructor)(String::deserialize(deserializer)?).map_err(de::Error::custom)
            }
        }
    };
}

impl_validated_string!(LocalModelHash, LocalModelHash::new);
impl_validated_string!(LocalModelLabel, LocalModelLabel::new);

#[cfg(test)]
mod model_id_tests {
    use std::str::FromStr;

    use super::{
        HuggingFaceArtifactSelector, LocalModelHash, LocalModelLabel, ModelId, ParsedModelId,
    };

    #[test]
    fn parses_and_round_trips_standalone_and_nested_artifacts() {
        for value in [
            "hf:unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q8_0.gguf",
            "hf:owner/repo/quants/Q4/model-00001-of-00004.gguf",
        ] {
            let parsed = ModelId::from_str(value).expect("parse model ID");
            assert_eq!(parsed.to_string(), value);
            assert_eq!(
                serde_json::to_string(&parsed).expect("serialize"),
                format!("\"{value}\"")
            );
            assert_eq!(
                serde_json::from_str::<ModelId>(&format!("\"{value}\"")).expect("deserialize"),
                parsed,
            );
        }
    }

    #[test]
    fn rejects_non_canonical_or_non_gguf_identities() {
        for value in [
            "HF:owner/repo/model.gguf",
            "hf:owner/repo",
            "hf:owner//model.gguf",
            "hf:/repo/model.gguf",
            "hf:owner/repo//model.gguf",
            "hf:owner/repo/../model.gguf",
            "hf:owner/repo/model.safetensors",
            "hf:owner/repo/Cafe\u{301}.gguf",
            "hf:owner/repo/folder\\model.gguf",
            "hf:owner/repo/model\n.gguf",
        ] {
            assert!(ModelId::from_str(value).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn artifact_selector_rejects_traversal_and_interior_dot_segments() {
        for value in [
            "./model.gguf",
            "sub/./model.gguf",
            "sub/../model.gguf",
            "../model.gguf",
        ] {
            assert!(
                HuggingFaceArtifactSelector::new(value).is_err(),
                "accepted {value}"
            );
        }
        assert!(HuggingFaceArtifactSelector::new("sub/model.gguf").is_ok());
    }

    #[test]
    fn rejects_legacy_catalog_form_as_canonical_model_id() {
        for value in [
            "qwen3.5-4b:gguf:q4",
            "LOCAL:model:41ad09c2e7f3",
            "local:gguf:q4",
        ] {
            assert!(ModelId::from_str(value).is_err(), "accepted {value}");
        }
    }

    #[test]
    fn composes_parses_and_round_trips_local_identity() {
        let label = LocalModelLabel::new("gemma-4-12b-instruct-q8_0").expect("label");
        let hash = LocalModelHash::of_digest(&"41ad09c2e7f3".repeat(6)).expect("hash");
        let id = ModelId::local(&label, &hash);
        assert_eq!(id.as_str(), "local:gemma-4-12b-instruct-q8_0:41ad09c2e7f3");
        assert_eq!(id.parsed(), ParsedModelId::Local { label, hash });
        let encoded = serde_json::to_string(&id).expect("serialize");
        assert_eq!(
            serde_json::from_str::<ModelId>(&encoded).expect("deserialize"),
            id
        );
    }

    #[test]
    fn local_identities_with_the_same_hash_are_the_same_model_whatever_their_labels() {
        let old = ModelId::from_str("local:my-finetune:9f2c1a7b3e04").expect("old");
        let current = ModelId::from_str("local:my-finetune-q4_k_m:9f2c1a7b3e04").expect("current");
        let other = ModelId::from_str("local:my-finetune-q4_k_m:9f2c1a7b3e05").expect("other");
        assert_eq!(old, current);
        assert_ne!(current, other);
        assert_eq!(
            std::collections::BTreeSet::from([old.clone(), current.clone()]).len(),
            1
        );
        assert_eq!(old.as_str(), "local:my-finetune:9f2c1a7b3e04");
    }

    #[test]
    fn rejects_non_canonical_local_identities() {
        for value in [
            "local:",
            "local:41ad09c2e7f3",
            "local::41ad09c2e7f3",
            "local:model:41AD09C2E7F3",
            "local:model:41ad09c2e7f",
            "local:model:41ad09c2e7f3a",
            "local:model:41ad09c2e7g3",
            "local:Model:41ad09c2e7f3",
            "local:my model:41ad09c2e7f3",
        ] {
            assert!(ModelId::from_str(value).is_err(), "accepted {value}");
        }
    }
}

impl ModelReleaseDate {
    pub fn new(value: impl Into<String>) -> Result<Self, String> {
        let value = value.into();
        if is_valid_iso_date(&value) {
            Ok(Self(value))
        } else {
            Err(format!(
                "invalid model release date {value:?}; expected YYYY-MM-DD"
            ))
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Serialize for ModelReleaseDate {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ModelReleaseDate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::new(value).map_err(de::Error::custom)
    }
}

fn is_valid_iso_date(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 10
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes
            .iter()
            .enumerate()
            .any(|(index, byte)| index != 4 && index != 7 && !byte.is_ascii_digit())
    {
        return false;
    }

    let year = value[0..4].parse::<u32>().expect("validated date digits");
    let month = value[5..7].parse::<u32>().expect("validated date digits");
    let day = value[8..10].parse::<u32>().expect("validated date digits");
    if year == 0 {
        return false;
    }
    let leap_year =
        year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days_in_month = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap_year => 29,
        2 => 28,
        _ => return false,
    };
    day > 0 && day <= days_in_month
}

#[cfg(test)]
mod model_release_date_tests {
    use super::ModelReleaseDate;

    #[test]
    fn accepts_real_iso_calendar_dates() {
        let date: ModelReleaseDate =
            serde_json::from_str(r#""2024-02-29""#).expect("deserialize leap-day release date");
        assert_eq!(date.as_str(), "2024-02-29");
        assert_eq!(
            serde_json::to_string(&date).expect("serialize date"),
            r#""2024-02-29""#
        );
    }

    #[test]
    fn rejects_malformed_and_impossible_dates() {
        for value in ["2026-8-13", "2026-02-29", "2026-13-01", "0000-01-01"] {
            assert!(ModelReleaseDate::new(value).is_err(), "accepted {value}");
        }
    }
}

/// A contract bound a value breaks: the rule, in words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutOfBounds(pub &'static str);

impl fmt::Display for OutOfBounds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "out of the contract's bounds: {}", self.0)
    }
}

impl std::error::Error for OutOfBounds {}

impl OutOfBounds {
    /// `rule` holds, or the bound `statement` states is broken.
    pub fn check(rule: bool, statement: &'static str) -> Result<(), Self> {
        rule.then_some(()).ok_or(Self(statement))
    }
}

/// [`PromptGroupPlaces`]' fields, before their bound is checked.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PromptGroupPlacesParts {
    pub held: NonZeroU64,
    pub capacity: NonZeroU64,
}

impl TryFrom<PromptGroupPlacesParts> for PromptGroupPlaces {
    type Error = OutOfBounds;

    fn try_from(parts: PromptGroupPlacesParts) -> Result<Self, OutOfBounds> {
        let PromptGroupPlacesParts { held, capacity } = parts;
        OutOfBounds::check(held <= capacity, "a prompt group holds at most its capacity")?;
        Ok(Self { held, capacity })
    }
}

/// [`ModelStreamingStatus`]' fields, before their bounds are checked.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelStreamingStatusParts {
    pub experts: NonZeroU64,
    pub slots: u64,
    pub floor_slots: u64,
    pub ceiling_slots: u64,
    pub tiers: Vec<StreamingTierStatus>,
    #[serde(default)]
    pub host: Option<StreamingHostStatus>,
    pub disk_bytes: u64,
    pub tables: Vec<StreamingTableStatus>,
    #[serde(default)]
    pub last_resize: Option<StreamingResize>,
}

impl TryFrom<ModelStreamingStatusParts> for ModelStreamingStatus {
    type Error = OutOfBounds;

    fn try_from(parts: ModelStreamingStatusParts) -> Result<Self, OutOfBounds> {
        let ModelStreamingStatusParts {
            experts,
            slots,
            floor_slots,
            ceiling_slots,
            tiers,
            host,
            disk_bytes,
            tables,
            last_resize,
        } = parts;
        OutOfBounds::check(
            floor_slots <= slots && slots <= ceiling_slots && ceiling_slots <= experts.get(),
            "an expert bank holds between its floor and its ceiling, at most every expert",
        )?;
        OutOfBounds::check(
            host.as_ref().is_none_or(|h| h.ceiling_slots <= experts.get()),
            "a host tier holds at most every expert",
        )?;
        OutOfBounds::check(
            last_resize.is_none_or(|r| r.within(experts.get())),
            "an expert bank resize stays within its experts",
        )?;
        Ok(Self { experts, slots, floor_slots, ceiling_slots, tiers, host, disk_bytes, tables, last_resize })
    }
}

/// [`StreamingTableStatus`]' fields, before their bounds are checked.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StreamingTableStatusParts {
    pub records: u64,
    pub floor_records: u64,
    pub ceiling_records: NonZeroU64,
    pub bytes: u64,
    #[serde(default)]
    pub last_resize: Option<StreamingResize>,
}

impl TryFrom<StreamingTableStatusParts> for StreamingTableStatus {
    type Error = OutOfBounds;

    fn try_from(parts: StreamingTableStatusParts) -> Result<Self, OutOfBounds> {
        let StreamingTableStatusParts { records, floor_records, ceiling_records, bytes, last_resize } = parts;
        OutOfBounds::check(
            floor_records <= records && records <= ceiling_records.get(),
            "a table holds between its floor and its ceiling",
        )?;
        OutOfBounds::check(
            last_resize.is_none_or(|r| r.within(ceiling_records.get())),
            "a table resize stays within its ceiling",
        )?;
        Ok(Self { records, floor_records, ceiling_records, bytes, last_resize })
    }
}

/// [`StreamingHostStatus`]' fields, before their bound is checked.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StreamingHostStatusParts {
    pub memory_domain_id: crate::MemoryDomainId,
    pub slots: u64,
    pub ceiling_slots: u64,
    pub bytes: u64,
    #[serde(default)]
    pub last_resize: Option<StreamingResize>,
}

impl TryFrom<StreamingHostStatusParts> for StreamingHostStatus {
    type Error = OutOfBounds;

    fn try_from(parts: StreamingHostStatusParts) -> Result<Self, OutOfBounds> {
        let StreamingHostStatusParts { memory_domain_id, slots, ceiling_slots, bytes, last_resize } = parts;
        OutOfBounds::check(slots <= ceiling_slots, "a host tier holds at most its ceiling")?;
        OutOfBounds::check(
            last_resize.is_none_or(|r| r.within(ceiling_slots)),
            "a host tier resize stays within its ceiling",
        )?;
        Ok(Self { memory_domain_id, slots, ceiling_slots, bytes, last_resize })
    }
}

#[cfg(test)]
mod model_streaming_status_tests {
    use super::*;

    fn allocation(streaming: Option<ModelStreamingStatus>) -> ModelInstanceAllocation {
        ModelInstanceAllocation {
            context_window_tokens: 4_096,
            memory_domains: Vec::new(),
            prompt_group_places: PromptGroupPlacesParts {
                held: NonZeroU64::MIN,
                capacity: NonZeroU64::new(8).unwrap(),
            }
            .try_into()
            .unwrap(),
            streaming,
        }
    }

    #[test]
    fn an_allocation_without_a_bank_omits_streaming() {
        let json = serde_json::to_value(allocation(None)).expect("serialize");
        assert_eq!(
            json,
            serde_json::json!({
                "contextWindowTokens": 4096,
                "memoryDomains": [],
                "promptGroupPlaces": { "held": 1, "capacity": 8 }
            })
        );
        let decoded: ModelInstanceAllocation =
            serde_json::from_value(json).expect("deserialize resident allocation");
        assert_eq!(decoded, allocation(None));
    }

    #[test]
    fn a_streamed_allocation_round_trips_in_its_wire_shape() {
        let json = serde_json::json!({
            "contextWindowTokens": 4096,
            "memoryDomains": [],
            "promptGroupPlaces": { "held": 3, "capacity": 8 },
            "streaming": {
                "experts": 256,
                "slots": 64,
                "floorSlots": 26,
                "ceilingSlots": 256,
                "tiers": [{ "memoryDomainId": "cuda-0", "bytes": 300 }, { "memoryDomainId": "system", "bytes": 400 }],
                "host": {
                    "memoryDomainId": "system",
                    "slots": 20,
                    "ceilingSlots": 256,
                    "bytes": 650,
                    "lastResize": { "_tag": "Grew", "from": 19, "by": 1, "atUnixMs": 1200 }
                },
                "diskBytes": 300,
                "tables": [{
                    "records": 40, "floorRecords": 1, "ceilingRecords": 42, "bytes": 500,
                    "lastResize": { "_tag": "Shrank", "to": 40, "by": 1, "atUnixMs": 1234 }
                }],
                "lastResize": { "_tag": "Shrank", "to": 64, "by": 8, "atUnixMs": 1100 }
            }
        });
        let decoded: ModelInstanceAllocation =
            serde_json::from_value(json.clone()).expect("deserialize streamed allocation");
        assert_eq!(serde_json::to_value(&decoded).expect("serialize"), json);
    }

    /// No value outside a bound decodes: each bounded quantity is refused out of order, a
    /// resize that changes nothing is refused, and no resize names a cause.
    #[test]
    fn values_outside_the_bounds_never_decode() {
        let status = |slots: u64, ceiling: u64| {
            serde_json::json!({
                "experts": 256, "slots": slots, "floorSlots": 26, "ceilingSlots": ceiling,
                "tiers": [], "diskBytes": 0, "tables": []
            })
        };
        assert!(serde_json::from_value::<ModelStreamingStatus>(status(64, 200)).is_ok());
        for (slots, ceiling) in [(20, 200), (201, 200), (64, 257)] {
            assert!(serde_json::from_value::<ModelStreamingStatus>(status(slots, ceiling)).is_err());
        }
        assert!(serde_json::from_value::<PromptGroupPlaces>(serde_json::json!({ "held": 9, "capacity": 8 })).is_err());
        assert!(serde_json::from_value::<StreamingTableStatus>(serde_json::json!({
            "records": 43, "floorRecords": 1, "ceilingRecords": 42, "bytes": 0
        }))
        .is_err());
        assert!(serde_json::from_value::<StreamingHostStatus>(serde_json::json!({
            "memoryDomainId": "system", "slots": 3, "ceilingSlots": 2, "bytes": 0
        }))
        .is_err());
        let status_with_host = |host_ceiling: u64| {
            serde_json::json!({
                "experts": 256, "slots": 64, "floorSlots": 26, "ceilingSlots": 200,
                "tiers": [],
                "host": { "memoryDomainId": "system", "slots": 128, "ceilingSlots": host_ceiling, "bytes": 0 },
                "diskBytes": 0, "tables": []
            })
        };
        assert!(serde_json::from_value::<ModelStreamingStatus>(status_with_host(256)).is_ok());
        assert!(serde_json::from_value::<ModelStreamingStatus>(status_with_host(257)).is_err());
        for resize in [
            serde_json::json!({ "_tag": "Grew", "from": 4, "by": 0, "atUnixMs": 1 }),
            serde_json::json!({ "_tag": "Grew", "from": 4, "by": 1, "cause": "reclaim", "atUnixMs": 1 }),
            serde_json::json!({ "_tag": "Shrank", "cause": "reclaim", "to": 4, "by": 1, "atUnixMs": 1 }),
        ] {
            assert!(serde_json::from_value::<StreamingResize>(resize).is_err());
        }
        // Issue #1006: `last_resize` must stay within `experts` (no >100% raw 1D coordinates).
        let status_with_resize = |resize: serde_json::Value| {
            serde_json::json!({
                "experts": 256, "slots": 200, "floorSlots": 26, "ceilingSlots": 256,
                "tiers": [], "diskBytes": 0, "tables": [], "lastResize": resize
            })
        };
        assert!(serde_json::from_value::<ModelStreamingStatus>(status_with_resize(
            serde_json::json!({ "_tag": "Shrank", "to": 254, "by": 2, "atUnixMs": 1 })
        ))
        .is_ok());
        assert!(serde_json::from_value::<ModelStreamingStatus>(status_with_resize(
            serde_json::json!({ "_tag": "Grew", "from": 250, "by": 6, "atUnixMs": 1 })
        ))
        .is_ok());
        for out_of_bounds in [
            serde_json::json!({ "_tag": "Shrank", "to": 443, "by": 2, "atUnixMs": 1 }),
            serde_json::json!({ "_tag": "Shrank", "to": 255, "by": 2, "atUnixMs": 1 }),
            serde_json::json!({ "_tag": "Grew", "from": 250, "by": 7, "atUnixMs": 1 }),
            serde_json::json!({ "_tag": "Grew", "from": u64::MAX, "by": 1, "atUnixMs": 1 }),
        ] {
            assert!(
                serde_json::from_value::<ModelStreamingStatus>(status_with_resize(out_of_bounds)).is_err(),
                "lastResize exceeding experts must be rejected"
            );
        }
    }
}

#[cfg(test)]
mod model_release_reason_tests {
    use super::ModelReleaseReason;

    #[test]
    fn serializes_the_complete_product_release_vocabulary() {
        let cases = [
            (ModelReleaseReason::UserStop, "\"user_stop\""),
            (ModelReleaseReason::IdleTimeout, "\"idle_timeout\""),
            (ModelReleaseReason::Replacement, "\"replacement\""),
            (ModelReleaseReason::MemoryPressure, "\"memory_pressure\""),
            (ModelReleaseReason::Failure, "\"failure\""),
        ];

        for (reason, expected) in cases {
            assert_eq!(
                serde_json::to_string(&reason).expect("serialize reason"),
                expected
            );
        }
    }
}

impl From<ModelFailure> for ModelInstanceFailure {
    fn from(failure: ModelFailure) -> Self {
        Self::Operation {
            code: failure.code,
            message: failure.message,
            retryable: failure.retryable,
        }
    }
}

impl ServableModelBundle {
    /// The installed packages the bundle reads: its target, and a separate draft.
    pub fn package_ids(&self) -> Vec<ModelPackageId> {
        match self {
            Self::Standalone { package, .. } => vec![package.id.clone()],
            Self::SpeculativeDecoding { target, draft_source, .. } => match draft_source {
                SpeculativeDraftSource::Embedded => vec![target.id.clone()],
                SpeculativeDraftSource::Separate { draft } => vec![target.id.clone(), draft.id.clone()],
            },
        }
    }

    /// The bundle's target package.
    pub fn target_package(&self) -> &ModelPackage {
        match self {
            Self::Standalone { package, .. } | Self::SpeculativeDecoding { target: package, .. } => {
                package
            }
        }
    }

    /// Whether vision projector loading is allowed for this bundle.
    pub fn vision(&self) -> VisionChoice {
        match self {
            Self::Standalone { vision, .. } | Self::SpeculativeDecoding { vision, .. } => *vision,
        }
    }

    /// Whether this bundle serves its projector when the target carries one.
    pub fn vision_enabled(&self) -> bool {
        !self.vision().is_disabled()
    }

    /// This bundle with its vision choice replaced (normalized to `Auto` when the target has no
    /// projector so text-only models never produce distinct bundle keys).
    pub fn with_vision(self, choice: VisionChoice) -> Self {
        let vision = if choice.is_disabled() && self.target_package().has_projector() {
            VisionChoice::Disabled
        } else {
            VisionChoice::Auto
        };
        match self {
            Self::Standalone { package, .. } => Self::Standalone { package, vision },
            Self::SpeculativeDecoding {
                target,
                draft_source,
                method,
                ..
            } => Self::SpeculativeDecoding {
                target,
                draft_source,
                method,
                vision,
            },
        }
    }
}

/// Why the engine cannot execute a model. The engine updates independently of its clients, so the
/// contract stays open: a reason this contract does not name yet arrives as `Unrecognized` with its
/// tag, and clients render it with its `detail`. The service itself only emits `Known` reasons. A
/// reason decodes as the first case it matches, so the schema is an `anyOf`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UnsupportedReason {
    Known(KnownUnsupportedReason),
    Unrecognized(UnrecognizedUnsupportedReason),
}

#[cfg(feature = "openapi")]
impl utoipa::PartialSchema for UnsupportedReason {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        use utoipa::ToSchema;
        utoipa::openapi::schema::AnyOfBuilder::new()
            .item(utoipa::openapi::Ref::from_schema_name(
                KnownUnsupportedReason::name(),
            ))
            .item(utoipa::openapi::Ref::from_schema_name(
                UnrecognizedUnsupportedReason::name(),
            ))
            .description(Some(
                "Why the engine cannot execute a model; a tag this contract does not name yet \
                 matches the unrecognized case.",
            ))
            .into()
    }
}

#[cfg(feature = "openapi")]
impl utoipa::ToSchema for UnsupportedReason {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        use utoipa::PartialSchema;
        schemas.push((
            KnownUnsupportedReason::name().into(),
            KnownUnsupportedReason::schema(),
        ));
        <KnownUnsupportedReason as utoipa::ToSchema>::schemas(schemas);
        schemas.push((
            UnrecognizedUnsupportedReason::name().into(),
            UnrecognizedUnsupportedReason::schema(),
        ));
    }
}

impl From<KnownUnsupportedReason> for UnsupportedReason {
    fn from(reason: KnownUnsupportedReason) -> Self {
        Self::Known(reason)
    }
}

impl AddedModel {
    #[must_use]
    pub fn model_id(&self) -> ModelId {
        ModelId::hugging_face(&self.repository, &self.path)
    }
}

/// Where an inspection reports its progress; `none` discards it.
#[derive(Clone, Default)]
pub struct CandidateInspectionProgressSink(
    Option<std::sync::Arc<dyn Fn(CandidateInspectionProgress) + Send + Sync>>,
);

impl CandidateInspectionProgressSink {
    pub fn new(report: impl Fn(CandidateInspectionProgress) + Send + Sync + 'static) -> Self {
        Self(Some(std::sync::Arc::new(report)))
    }

    #[must_use]
    pub fn none() -> Self {
        Self(None)
    }

    #[must_use]
    pub fn is_reporting(&self) -> bool {
        self.0.is_some()
    }

    pub fn report(&self, progress: CandidateInspectionProgress) {
        if let Some(report) = &self.0 {
            report(progress);
        }
    }
}

impl fmt::Debug for CandidateInspectionProgressSink {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("CandidateInspectionProgressSink")
            .field(&self.is_reporting())
            .finish()
    }
}

impl ModelOptimizationProgress {
    #[must_use]
    pub const fn waiting(device: Option<ModelLoadDevice>) -> Self {
        Self {
            stage: ModelOptimizationStage::Waiting,
            completed: 0,
            total: 0,
            device,
        }
    }

    #[must_use]
    pub const fn preparing(device: Option<ModelLoadDevice>) -> Self {
        Self {
            stage: ModelOptimizationStage::Preparing,
            completed: 0,
            total: 0,
            device,
        }
    }
}

impl ModelAssessmentSubject {
    #[must_use]
    pub fn model_id(&self) -> &ModelId {
        &self.model_id
    }
}

/// [`StreamedBank`]'s fields, before their bounds are checked.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StreamedBankParts {
    pub experts: NonZeroU64,
    pub slots: u64,
    pub floor_slots: u64,
    pub cold_experts: ColdExperts,
}

impl TryFrom<StreamedBankParts> for StreamedBank {
    type Error = OutOfBounds;

    fn try_from(parts: StreamedBankParts) -> Result<Self, OutOfBounds> {
        let StreamedBankParts { experts, slots, floor_slots, cold_experts } = parts;
        OutOfBounds::check(
            floor_slots <= slots && slots < experts.get(),
            "a streamed bank holds at least its floor and fewer than every expert",
        )?;
        Ok(Self { experts, slots, floor_slots, cold_experts })
    }
}

#[cfg(test)]
mod model_residency_tests {
    use super::*;

    #[test]
    fn residencies_round_trip_in_their_wire_shape() {
        let estimated = |tokens_per_second: f64| ModelPerformance::Estimated {
            samples: vec![PerformanceEvidence {
                context_tokens: 4_096,
                estimated_tokens_per_second: tokens_per_second,
            }],
        };
        let wire = |tokens_per_second: f64| {
            serde_json::json!({
                "_tag": "Estimated",
                "samples": [{ "contextTokens": 4096, "estimatedTokensPerSecond": tokens_per_second }]
            })
        };
        let bank = |cold_experts| {
            StreamedBank::try_from(StreamedBankParts {
                experts: NonZeroU64::new(256).unwrap(),
                slots: 154,
                floor_slots: 26,
                cold_experts,
            })
            .unwrap()
        };
        let wire_bank = |cold: serde_json::Value| {
            serde_json::json!({ "experts": 256, "slots": 154, "floorSlots": 26, "coldExperts": cold })
        };
        for (residency, json) in [
            (
                ModelResidency::Resident {
                    performance: ModelPerformance::Pending,
                },
                serde_json::json!({ "_tag": "Resident", "performance": { "_tag": "Pending" } }),
            ),
            (
                ModelResidency::Streamed {
                    bank: bank(ColdExperts::HostRam { cache_bytes: 9_000_000_000 }),
                    performance: estimated(20.0),
                    floor_performance: estimated(5.5),
                },
                serde_json::json!({
                    "_tag": "Streamed",
                    "bank": wire_bank(serde_json::json!({ "_tag": "HostRam", "cacheBytes": 9_000_000_000u64 })),
                    "performance": wire(20.0),
                    "floorPerformance": wire(5.5)
                }),
            ),
            (
                ModelResidency::Streamed {
                    bank: bank(ColdExperts::Disk),
                    performance: ModelPerformance::Pending,
                    floor_performance: ModelPerformance::Pending,
                },
                serde_json::json!({
                    "_tag": "Streamed",
                    "bank": wire_bank(serde_json::json!({ "_tag": "Disk" })),
                    "performance": { "_tag": "Pending" },
                    "floorPerformance": { "_tag": "Pending" }
                }),
            ),
        ] {
            assert_eq!(serde_json::to_value(&residency).expect("serialize"), json);
            assert_eq!(
                serde_json::from_value::<ModelResidency>(json).expect("deserialize"),
                residency
            );
        }
        // A streamed bank holds at least its floor, and fewer than every expert.
        for (slots, floor_slots) in [(20, 26), (256, 26)] {
            assert!(serde_json::from_value::<StreamedBank>(serde_json::json!({
                "experts": 256, "slots": slots, "floorSlots": floor_slots, "coldExperts": { "_tag": "Disk" }
            }))
            .is_err());
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelAssessmentsInvalidation {
    pub revision: u64,
}

#[derive(Clone)]
pub struct ResolvedServableModelBundle {
    pub bundle: ServableModelBundle,
    pub target_model: ResolvedModel,
    pub draft_model: Option<ResolvedModel>,
    resolution_guards: Vec<std::sync::Arc<dyn Send + Sync>>,
}

impl std::fmt::Debug for ResolvedServableModelBundle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResolvedServableModelBundle")
            .field("bundle", &self.bundle)
            .field("target_model", &self.target_model)
            .field("draft_model", &self.draft_model)
            .finish_non_exhaustive()
    }
}

impl ResolvedServableModelBundle {
    #[must_use]
    pub fn new(
        bundle: ServableModelBundle,
        target_model: ResolvedModel,
        draft_model: Option<ResolvedModel>,
    ) -> Self {
        Self {
            bundle,
            target_model,
            draft_model,
            resolution_guards: Vec::new(),
        }
    }

    #[must_use]
    pub fn retain_resolution_guard(mut self, guard: impl Send + Sync + 'static) -> Self {
        self.resolution_guards.push(std::sync::Arc::new(guard));
        self
    }
}

/// Installed package and exact-bundle resolution boundary.
pub trait InstalledModelPackages: Send + Sync + 'static {
    fn list_installed(
        &self,
    ) -> BoxFuture<'_, Result<InstalledModelPackagesResponse, InventoryError>>;
    fn resolve_bundle(
        &self,
        bundle: ModelBundleInput,
    ) -> BoxFuture<'_, Result<ResolvedServableModelBundle, InventoryError>>;
    /// Removes Magnitude's copies of `package_ids` as one removal, returning the bytes freed: a
    /// file another installed package is served from stays. Its files are taken from every
    /// acquirer at once, never waiting for a download or a load, refused retryably
    /// ([`InventoryError::Busy`]) while another holds one; then `release_resident` lets go of the
    /// model loading or serving them (stops it, or refuses the removal), the removal waits for the
    /// readers left here, which are finite, and unpublishes them in one step. A refusal or a
    /// failure up to that step leaves the packages installed. Only the residency's remover
    /// ([`PackageRemover`]) calls it.
    fn remove_installed_packages<'a>(
        &'a self,
        package_ids: &'a [ModelPackageId],
        release_resident: BoxFuture<'a, Result<(), InventoryError>>,
    ) -> BoxFuture<'a, Result<u64, InventoryError>>;
}

/// Read-only Explore overlay: recommended Hugging Face models, supported families, and legacy
/// alias migration maps.
pub trait ExploreCatalog: Send + Sync + 'static {
    fn explore(&self) -> BoxFuture<'_, Result<ExploreResponse, InventoryError>>;
}

/// Local models: the configuration ACN hands over, the models it yields, and rescans.
pub trait LocalModels: Send + Sync + 'static {
    fn configuration(&self) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>>;
    fn configure(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> BoxFuture<'_, Result<LocalModelsConfiguration, InventoryError>>;
    fn list_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>>;
    fn refresh_local(&self) -> BoxFuture<'_, Result<LocalModelsResponse, InventoryError>>;
    fn remove_local(
        &self,
        model_id: &ModelId,
    ) -> BoxFuture<'_, Result<LocalModelRemoval, InventoryError>>;
    /// Removes the Magnitude-owned drafter packages that no model uses. Drafters in other locations
    /// are never touched.
    fn prune_drafters(&self) -> BoxFuture<'_, Result<DrafterPruning, InventoryError>>;
    fn watch_local(&self) -> BoxStream<'static, ModelDomainInvalidation>;
}

/// Files not yet added: inspection, drafter enumeration and assessment, all header-only.
pub trait ModelCandidates: Send + Sync + 'static {
    /// Inspects a candidate, reporting its progress to `progress` as it goes.
    fn inspect_with_progress(
        &self,
        request: CandidateInspectionRequest,
        progress: CandidateInspectionProgressSink,
    ) -> BoxFuture<'_, Result<CandidateInspection, InventoryError>>;
    fn inspect(
        &self,
        request: CandidateInspectionRequest,
    ) -> BoxFuture<'_, Result<CandidateInspection, InventoryError>> {
        self.inspect_with_progress(request, CandidateInspectionProgressSink::none())
    }
    fn drafters(
        &self,
        request: DrafterCandidatesRequest,
    ) -> BoxFuture<'_, Result<DrafterCandidatesResponse, InventoryError>>;
    fn contexts(
        &self,
        request: ContextCandidatesRequest,
    ) -> BoxFuture<'_, Result<ContextCandidatesResponse, InventoryError>>;
    fn assess_candidate(
        &self,
        candidate: ModelCandidate,
    ) -> BoxFuture<'_, Result<ModelAssessment, InventoryError>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDomainInvalidation {
    pub revision: u64,
}

/// Tunes a freshly downloaded model's kernels for the device a load would select, so its first load
/// does not. Reports progress until it finishes, `Waiting` while the job waits for the device; the
/// future ends once the model is tuned, or tuning is unneeded or cannot finish, and dropping it
/// stops the job. A failure is the optimizer's to log: the model is installed either way.
pub trait ModelOptimizer: Send + Sync + 'static {
    fn optimize_model(
        &self,
        model_id: ModelId,
        progress: Box<dyn Fn(ModelOptimizationProgress) + Send + Sync>,
    ) -> BoxFuture<'static, ()>;
}

/// What a removal does when a resident model has one of its packages loaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadedPackages {
    /// The model is stopped first, as its user stops it, and then its files go: a removal its
    /// user asked of that model, which succeeds whether it is loaded or not.
    Stop,
    /// The removal is refused ([`InventoryError::Loaded`]): one no user asked of the running
    /// model (maintenance, drafter pruning, an update's cleanup), which leaves it serving.
    Keep,
}

/// The one way installed packages are removed: the residency's, which, as `loaded` says, stops
/// or keeps a model loading or serving one of them, and removes them
/// ([`InstalledModelPackages::remove_installed_packages`]). Whether it can is decided before the
/// model is stopped: one meeting a download or another reader of the files refuses with a
/// retryable error and changes nothing. It runs to its end whatever its caller does.
pub trait PackageRemover: Send + Sync + 'static {
    fn remove_packages(
        &self,
        package_ids: Vec<ModelPackageId>,
        loaded: LoadedPackages,
    ) -> BoxFuture<'_, Result<u64, InventoryError>>;
}

pub trait ModelAssessments: Send + Sync + 'static {
    fn snapshot(&self) -> BoxFuture<'_, Result<ModelAssessmentsSnapshot, InventoryError>>;
    fn watch(&self) -> BoxStream<'static, ModelAssessmentsInvalidation>;
}

pub trait ModelDownloads: Send + Sync + 'static {
    fn start(
        &self,
        request: StartModelDownloadRequest,
    ) -> BoxFuture<'_, Result<StartModelDownloadResponse, InventoryError>>;
    fn list(&self) -> BoxFuture<'_, Result<ModelDownloadsResponse, InventoryError>>;
    fn cancel(&self, id: &ModelDownloadId) -> BoxFuture<'_, Result<ModelDownload, InventoryError>>;
    fn acknowledge_failure(
        &self,
        id: &ModelDownloadId,
    ) -> BoxFuture<'_, Result<ModelDownload, InventoryError>>;
    fn watch(&self) -> BoxStream<'static, ModelDownloadsInvalidation>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelDownloadsInvalidation {
    pub revision: u64,
}

#[cfg(test)]
mod custom_model_wire_tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn unsupported_reasons_are_pascal_tagged_with_camel_case_fields() {
        let reasons = vec![
            UnsupportedReason::Known(KnownUnsupportedReason::Architecture {
                architecture: "deepseek4".to_owned(),
            }),
            UnsupportedReason::Known(KnownUnsupportedReason::WeightTypes {
                types: vec![WeightTypeCount {
                    ggml_type: "Q2_K".to_owned(),
                    tensor_count: 2,
                }],
            }),
            UnsupportedReason::Known(KnownUnsupportedReason::Tokenizer {
                model: "gpt2".to_owned(),
                pre: None,
            }),
            UnsupportedReason::Known(KnownUnsupportedReason::KernelDomain {
                backend: "metal".to_owned(),
                entry: "matmul".to_owned(),
                statics: vec![KernelStatic {
                    name: "head_dim".to_owned(),
                    value: 80,
                }],
            }),
            UnsupportedReason::Known(KnownUnsupportedReason::MissingMetadata {
                key: "dflash.attention.causal".to_owned(),
            }),
            UnsupportedReason::Known(KnownUnsupportedReason::TargetMismatch {
                detail: "hidden size".to_owned(),
            }),
            UnsupportedReason::Known(KnownUnsupportedReason::TiedOutputHead),
            UnsupportedReason::Known(KnownUnsupportedReason::DraftArchitecture {
                architecture: "nemotron_h_moe".to_owned(),
            }),
            UnsupportedReason::Known(KnownUnsupportedReason::Unreadable),
            UnsupportedReason::Known(KnownUnsupportedReason::UnsupportedFormat),
        ];
        let encoded = serde_json::to_value(&reasons).expect("serialize");
        assert_eq!(
            encoded,
            json!([
                { "_tag": "Architecture", "architecture": "deepseek4" },
                { "_tag": "WeightTypes", "types": [{ "ggmlType": "Q2_K", "tensorCount": 2 }] },
                { "_tag": "Tokenizer", "model": "gpt2" },
                {
                    "_tag": "KernelDomain",
                    "backend": "metal",
                    "entry": "matmul",
                    "statics": [{ "name": "head_dim", "value": 80 }]
                },
                { "_tag": "MissingMetadata", "key": "dflash.attention.causal" },
                { "_tag": "TargetMismatch", "detail": "hidden size" },
                { "_tag": "TiedOutputHead" },
                { "_tag": "DraftArchitecture", "architecture": "nemotron_h_moe" },
                { "_tag": "Unreadable" },
                { "_tag": "UnsupportedFormat" }
            ])
        );
        assert_eq!(
            serde_json::from_value::<Vec<UnsupportedReason>>(encoded).expect("deserialize"),
            reasons
        );
    }

    #[test]
    fn unsupported_reason_tags_from_a_newer_engine_stay_readable() {
        let reason: UnsupportedReason = serde_json::from_value(json!({
            "_tag": "SlidingWindowPattern",
            "detail": "interleaved sliding window",
            "pattern": [1, 0, 1]
        }))
        .expect("deserialize");
        assert_eq!(
            reason,
            UnsupportedReason::Unrecognized(UnrecognizedUnsupportedReason {
                tag: "SlidingWindowPattern".to_owned(),
                detail: Some("interleaved sliding window".to_owned()),
            })
        );
        assert_eq!(
            serde_json::to_value(&reason).expect("serialize"),
            json!({ "_tag": "SlidingWindowPattern", "detail": "interleaved sliding window" })
        );
        assert_eq!(
            serde_json::from_value::<UnsupportedReason>(json!({ "_tag": "Unreadable" }))
                .expect("deserialize"),
            UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)
        );
    }

    #[test]
    fn unsupported_assessment_carries_reasons_and_detail() {
        let assessment = ModelAssessment::Unsupported {
            profile: Some(ServingProfile {
                context_length: 4096,
            }),
            reasons: vec![UnsupportedReason::Known(
                KnownUnsupportedReason::UnrecognizedTensor {
                    name: "rope_freqs.weight".to_owned(),
                },
            )],
            detail: "unrecognized tensor".to_owned(),
        };
        assert_eq!(
            serde_json::to_value(&assessment).expect("serialize"),
            json!({
                "_tag": "Unsupported",
                "profile": { "contextLength": 4096 },
                "reasons": [{ "_tag": "UnrecognizedTensor", "name": "rope_freqs.weight" }],
                "detail": "unrecognized tensor"
            })
        );
    }

    #[test]
    fn unreadable_assessment_serializes_without_a_profile() {
        let assessment = ModelAssessment::Unsupported {
            profile: None,
            reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
            detail: "truncated".to_owned(),
        };
        let encoded = json!({
            "_tag": "Unsupported",
            "reasons": [{ "_tag": "Unreadable" }],
            "detail": "truncated"
        });
        assert_eq!(
            serde_json::to_value(&assessment).expect("serialize"),
            encoded
        );
        assert_eq!(
            serde_json::from_value::<ModelAssessment>(encoded).expect("deserialize"),
            assessment
        );
    }

    #[test]
    fn local_models_configuration_round_trips() {
        let local = "local:my-finetune-q4_k_m:9f2c1a7b3e04";
        let configuration: LocalModelsConfiguration = serde_json::from_value(json!({
            "roots": [
                { "kind": "LmStudio", "path": "/home/u/.lmstudio/models", "enabled": true },
                { "kind": "Folder", "path": "/models/finetune.gguf", "enabled": true }
            ],
            "added": [
                {
                    "repository": "owner/repo",
                    "path": "model-Q4_K_M.gguf",
                    "revision": "c".repeat(40),
                    "projector": "mmproj.gguf"
                }
            ],
            "hidden": [local],
            "drafters": [
                { "modelId": "hf:owner/repo/model-Q4_K_M.gguf", "drafter": { "_tag": "None" } },
                {
                    "modelId": local,
                    "drafter": {
                        "_tag": "Reference",
                        "reference": {
                            "_tag": "HuggingFace",
                            "repository": "magnitudedev/Qwen3.6-35B-A3B-DFlash-GGUF",
                            "commit": "d".repeat(40),
                            "path": "Qwen3.6-35B-A3B-DFlash.gguf"
                        }
                    }
                }
            ],
            "sampling": [
                {
                    "modelId": "hf:owner/repo/model-Q4_K_M.gguf",
                    "sampling": { "temperature": 0.7, "repetitionPenalty": 1.15 }
                }
            ]
        }))
        .expect("deserialize configuration");
        assert_eq!(configuration.roots[0].kind, ModelRootKind::LmStudio);
        assert_eq!(
            configuration.added[0].model_id().as_str(),
            "hf:owner/repo/model-Q4_K_M.gguf"
        );
        assert_eq!(configuration.sampling.len(), 1);
        assert_eq!(configuration.sampling[0].sampling.temperature, Some(0.7));
        assert_eq!(
            configuration.sampling[0].sampling.repetition_penalty,
            Some(1.15)
        );
        assert!(configuration.sampling[0].sampling.validate().is_ok());
        let encoded = serde_json::to_value(&configuration).expect("serialize");
        assert_eq!(
            serde_json::from_value::<LocalModelsConfiguration>(encoded).expect("round trip"),
            configuration
        );
    }

    #[test]
    fn local_model_origins_name_their_found_source() {
        let origin = LocalModelOrigin::Found {
            source: FoundSource::Folder {
                path: "/models".into(),
            },
        };
        assert_eq!(
            serde_json::to_value(&origin).expect("serialize"),
            json!({ "_tag": "Found", "source": { "_tag": "Folder", "path": "/models" } })
        );
        assert_eq!(
            serde_json::to_value(LocalModelOrigin::Found {
                source: FoundSource::Ollama
            })
            .expect("serialize"),
            json!({ "_tag": "Found", "source": { "_tag": "Ollama" } })
        );
    }

    #[test]
    fn drafter_verdicts_and_subjects_use_the_unified_vocabulary() {
        assert_eq!(
            serde_json::to_value(DrafterVerdict::Bound {
                method: SpeculativeMethod::Mtp,
                memory_bytes: 10
            })
            .expect("serialize"),
            json!({ "_tag": "Bound", "method": { "_tag": "Mtp" }, "memoryBytes": 10 })
        );
        assert_eq!(
            serde_json::to_value(ProjectorVerdict::Rejected {
                reasons: vec![UnsupportedReason::Known(KnownUnsupportedReason::TargetMismatch {
                    detail: "no vision projector".to_owned()
                })],
                detail: "projector: no vision projector".to_owned()
            })
            .expect("serialize"),
            json!({
                "_tag": "Rejected",
                "reasons": [{ "_tag": "TargetMismatch", "detail": "no vision projector" }],
                "detail": "projector: no vision projector"
            })
        );
        let subject = ModelAssessmentSubject {
            model_id: "local:model:000000000000"
                .parse()
                .expect("model ID"),
        };
        assert_eq!(
            serde_json::to_value(&subject).expect("serialize")["modelId"],
            "local:model:000000000000"
        );
    }

    #[test]
    fn drafter_withheld_reason_is_explicit_and_backward_compatible() {
        assert_eq!(
            serde_json::to_value(DrafterWithheldReason::DoesNotFit).expect("serialize"),
            json!("DoesNotFit")
        );
        let candidate = DrafterCandidate {
            category: DrafterCategory::CuratedDrafter,
            reference: DrafterReference::Embedded,
            name: "DFlash2".to_owned(),
            label: "Trained for model".to_owned(),
            size_bytes: 790_000_000,
            lineage: DrafterLineage::Exact,
            verdict: DrafterVerdict::Bound {
                method: SpeculativeMethod::DFlash2,
                memory_bytes: 790_000_000,
            },
            automatic: false,
            withheld_reason: Some(DrafterWithheldReason::DoesNotFit),
            on_this_computer: false,
            method: Some(SpeculativeMethod::DFlash2),
        };
        let encoded = serde_json::to_value(&candidate).expect("serialize candidate");
        assert_eq!(encoded["withheldReason"], "DoesNotFit");
        assert_eq!(
            serde_json::from_value::<DrafterCandidate>(encoded).expect("round trip"),
            candidate
        );
        // Legacy payload without `withheldReason` deserializes cleanly to `None`.
        let mut legacy = serde_json::to_value(&candidate).expect("serialize");
        legacy.as_object_mut().unwrap().remove("withheldReason");
        let decoded: DrafterCandidate = serde_json::from_value(legacy).expect("legacy deserialize");
        assert_eq!(decoded.withheld_reason, None);
        // `None` is omitted on the wire.
        let omitted = serde_json::to_value(&decoded).expect("serialize omitted");
        assert!(omitted.get("withheldReason").is_none());
    }
}
