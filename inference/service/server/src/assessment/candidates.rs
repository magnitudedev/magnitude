//! Candidates: files not yet added (a Hugging Face repository at a commit, or a local path), and
//! the drafters any model can use. Inspection groups a candidate's GGUFs into versions and asks
//! the engine for each version's verdict from its headers alone; drafter enumeration lists the
//! drafters offered for a target in automatic-choice order, each with the engine's binding
//! verdict. Assessments here are cached by the exact header material they read, like every
//! assessment.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use magnitude_artifacts::Error as ArtifactError;
use magnitude_artifacts::gguf::{Array, Directory, FileHeader, FileHeaders, HeaderSource};
use magnitude_engine::assessment::{
    ContextRungAssessment, ModelExecution, ModelPackagePaths, PreparedModelAssessment,
    SERVED_CONTEXT_FLOOR, assess_tight_fit_context, finish_model_assessment_at_tiers,
    select_auto_context_rung,
};
use magnitude_engine::fingerprint::ModelFingerprint as EngineModelFingerprint;
use magnitude_engine::options::{ModelMethod, PROFILE_SEQUENCES};
use magnitude_service_contracts::models::{
    AddedModel, AssessmentEnvironmentId, CandidateDrafter, CandidateFile, CandidateInspection,
    CandidateInspectionProgressSink, CandidateInspectionRequest, CandidateSource, CandidateVersion,
    ContextCandidatesRequest, ContextCandidatesResponse, ContextChoice, ContextDrafterEffect,
    ContextRungPreview, DrafterCandidate, DrafterCandidatesRequest, DrafterCandidatesResponse,
    DrafterCategory, DrafterChoice, DrafterLineage, DrafterReference, DrafterVerdict,
    DrafterWithheldReason, HuggingFaceRepositoryId, LocalModel, LocalModelOrigin, LocalModelPart,
    LocalModelState, LocalModels, ModelAssessment, ModelAssessmentProfile, ModelAssessmentSubject,
    ModelCandidate, ModelCandidates, ModelDeveloper, ModelFileRole, ModelFingerprint, ModelId,
    ModelPackage, ModelPackageSource, ModelPerformance, ModelResidency, ParsedModelId,
    ProjectorVerdict, ServableModelBundle, ServingProfile, SpeculativeDraftSource,
    SpeculativeMethod, VisionChoice,
};
use magnitude_service_models::SearchRecommendation;
use magnitude_service_contracts::{
    ComponentRole, ContentIdentity, HuggingFaceRecommendedVersion, HuggingFaceRepositoryFile,
    HuggingFaceRepositoryRequest, HuggingFaceRepositorySnapshot, InventoryError,
    ModelPreviewComponentRole, ModelPreviewComponentSource, ModelPreviewSource, ResolvedModel,
};
use magnitude_service_models::candidate_files::{
    CandidateFileRole, CandidateGguf, GgufGroup, RecognizedArchitectures, base_model_repositories,
    display_name, group_ggufs, header_inspection, hugging_face_repository_from_url, is_q4_k_class,
    local_directory, split_shard, version_label,
};
use magnitude_service_models::developers::DeveloperEvidence;
use magnitude_service_models::lineage::{CatalogLineage, CatalogLineageMatch};
use magnitude_service_models::{
    CachedCatalogFacts, CachedExploreDrafterFit, CachedLocalModelEnrichment, CachedModelAssessment,
    CachedModelPresentation, CatalogFingerprints, CustomModelEnrichment,
    CustomModelEnrichmentResult, CustomModelFacts, DrafterContent, ManagedModelStore,
    ModelAcquisition, ModelDomainResolver, ModelShape, RecommendedVersions,
    ServableModelBundleKey, WeightSample, refresh_hugging_face_repository,
    servable_model_bundle_key_for_bundle,
};
use sha2::{Digest, Sha256};

use super::assessor::{
    AssessmentAdmission, BackgroundPriority, ModelAssessor, map_model_placement,
    map_model_residency, model_assessment_search, model_assessment_with_tight_fit,
    performance_depths, preparation_error, tiers_for_choice, tight_fit_from_execution,
};
use super::environment::AssessmentEnvironment;
use super::inspection_progress::InspectionProgress;

/// Concurrent header requests while classifying a repository's files.
const HEADER_CONCURRENCY: usize = 12;
/// Versions a search recommendation assesses at once.
const SEARCH_RECOMMENDATION_BATCH: usize = 2;
/// Hard ceiling on target versions assessed during a single repository quick check so giant
/// 30–60 quant repositories never stall Explore or peg CPU.
const MAX_SEARCH_RECOMMENDATION_VERSIONS: usize = 4;
/// Soft wall-clock budget for `search_recommendation` (strictly below `preview.rs`'s 30s hard
/// `RECOMMENDATION_TIMEOUT`). Once at least one batch has settled and this budget has elapsed,
/// return and cache the best recommendation found so far rather than timing out to `Unknown`
/// and discarding completed work.
const SEARCH_RECOMMENDATION_SOFT_BUDGET: std::time::Duration = std::time::Duration::from_secs(18);
/// Versions the disk-cached repository search recommendation format.
const SEARCH_RECOMMENDATION_CACHE_VERSION: &str = "search-recommendation.v1";
/// Versions the disk-cached release-catalog representative fingerprint table.
const CATALOG_FACTS_CACHE_VERSION: &str = "catalog-facts.v1";
/// Versions the disk-cached local (`Reach::Local`) enrichment result format.
const LOCAL_ENRICHMENT_CACHE_VERSION: &str = "local-enrichment.v1";
/// Versions the disk-cached Explore model drafter-withholding decision format.
const EXPLORE_DRAFTER_FIT_CACHE_VERSION: &str = "explore-drafter-fit.v1";
const MAX_LOCAL_SCAN_DEPTH: usize = 2;
/// Drafters "in this folder" are the folder's own files, never a subfolder's.
const DRAFTER_SCAN_DEPTH: usize = 1;
const MAX_LOCAL_SCAN_FILES: usize = 512;
/// Initial delay a custom model or Explore drafter check whose enrichment failed waits before it
/// is tried again; consecutive failures double up to [`MAX_ENRICHMENT_RETRY_DELAY`].
const ENRICHMENT_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(300);
/// Maximum delay between retries of a failing background enrichment or Explore drafter check.
const MAX_ENRICHMENT_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(6 * 60 * 60);

/// Capped exponential backoff for background enrichment and Explore drafter retries:
/// starts at [`ENRICHMENT_RETRY_DELAY`] on the first failure (`consecutive_failures == 1`) and
/// doubles on each consecutive failure up to [`MAX_ENRICHMENT_RETRY_DELAY`].
fn enrichment_retry_delay(consecutive_failures: u32) -> std::time::Duration {
    let shift = consecutive_failures.saturating_sub(1).min(30);
    let multiplier = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
    ENRICHMENT_RETRY_DELAY
        .saturating_mul(multiplier)
        .min(MAX_ENRICHMENT_RETRY_DELAY)
}

#[derive(Clone, Debug)]
struct FailedEnrichment {
    revision: u64,
    env_id: AssessmentEnvironmentId,
    last_failed: std::time::Instant,
    failures: u32,
}

impl FailedEnrichment {
    fn cooling_down(&self, revision: u64, env_id: &AssessmentEnvironmentId) -> bool {
        self.revision == revision
            && self.env_id == *env_id
            && self.last_failed.elapsed() < enrichment_retry_delay(self.failures)
    }

    fn remaining(&self) -> std::time::Duration {
        enrichment_retry_delay(self.failures).saturating_sub(self.last_failed.elapsed())
    }
}
const MAX_WEIGHT_SAMPLE_CACHE_ENTRIES: usize = 256;
const MAX_DRAFTER_CONTENT_CACHE_ENTRIES: usize = 512;

type Guard = Arc<dyn Send + Sync>;

/// A target's header material: its ordered target shard paths, its projector, the identity
/// of exactly those bytes, the header digest of each file whose digest is known (so the engine
/// reads that header from the header cache rather than the file), and the logical size of any
/// virtual header-cache-backed path not present on disk.
struct TargetMaterial {
    target_shards: Vec<PathBuf>,
    projector: Option<PathBuf>,
    identity: String,
    headers: BTreeMap<PathBuf, String>,
    known_sizes: BTreeMap<PathBuf, u64>,
    /// The exact package when this material came from a `ServableModelBundle`, so assessment can
    /// share `ModelAssessor`'s preparation cache and in-memory release catalog headers.
    package: Option<ModelPackage>,
    _guards: Vec<Guard>,
}

impl TargetMaterial {
    fn primary(&self) -> &Path {
        &self.target_shards[0]
    }

    fn with_vision(mut self, vision: VisionChoice) -> Self {
        if vision.is_disabled() && self.projector.take().is_some() {
            self.identity = format!("{}:no-vision", self.identity);
        }
        self
    }

    fn without_projector(&self) -> Option<Self> {
        self.projector.as_ref()?;
        Some(Self {
            target_shards: self.target_shards.clone(),
            projector: None,
            identity: format!("{}:no-vision", self.identity),
            headers: self.headers.clone(),
            known_sizes: self.known_sizes.clone(),
            package: self.package.clone(),
            _guards: self._guards.clone(),
        })
    }
}

/// A separate drafter's header material.
struct DrafterMaterial {
    path: PathBuf,
    identity: String,
    headers: BTreeMap<PathBuf, String>,
    known_sizes: BTreeMap<PathBuf, u64>,
    /// Optional draft-only in-memory release headers when this drafter came from the release
    /// catalog, allowing pairing with any Hub or local target without materializing sparse files.
    release: Option<magnitude_service_models::ReleaseBundleHeaders>,
    /// The exact draft package when this material came from a `ServableModelBundle`, so assessment
    /// can share `ModelAssessor`'s preparation cache and in-memory release catalog headers.
    package: Option<ModelPackage>,
    _guards: Vec<Guard>,
}

/// GGUF headers for the engine from this service's caches: a header whose digest the material
/// names is read from its skeleton in the content-addressed header cache (its large payloads read
/// only when the engine needs their elements), and any other file's through its identity cache,
/// so assessing a file again never rereads it.
struct StoredHeaders {
    store: Arc<ManagedModelStore>,
    known: BTreeMap<PathBuf, String>,
    /// Logical file sizes for virtual paths served solely from the content-addressed header cache
    /// (such as Hugging Face preview headers), never backed by files on disk.
    known_sizes: BTreeMap<PathBuf, u64>,
    /// Optional in-memory release headers for catalog targets (`target/...`) and/or curated
    /// drafters (`draft/...`) whose virtual paths do not exist on disk.
    releases: Vec<magnitude_service_models::ReleaseBundleHeaders>,
    /// The digests whose skeleton lost a payload in an earlier pass of the same read: never
    /// served again, whether or not discarding the cache entry took effect.
    lost: BTreeSet<String>,
    /// Each skeleton served, by its header's digest, with its arrays.
    served: Mutex<Vec<(String, Vec<Array>)>>,
}

impl StoredHeaders {
    /// Runs `read` on headers from `store`'s caches, the file of each digest in `known` read from
    /// that header's skeleton: the one way anything is concluded from a cached skeleton. A result
    /// never rests on a payload that failed to read: when one apart from a skeleton is lost (gone
    /// or damaged), its header's cache entry is discarded and `read` runs again with that digest
    /// not cached, its header read from its file, or, where none is known, not at all. A pass
    /// that loses a payload adds its digest to those never served again, so the passes end.
    fn read<T>(
        store: &Arc<ManagedModelStore>,
        known: BTreeMap<PathBuf, String>,
        known_sizes: BTreeMap<PathBuf, u64>,
        releases: Vec<magnitude_service_models::ReleaseBundleHeaders>,
        read: impl Fn(&Self) -> T,
    ) -> T {
        let mut headers = Self {
            store: Arc::clone(store),
            known,
            known_sizes,
            releases,
            lost: BTreeSet::new(),
            served: Mutex::default(),
        };
        loop {
            let result = read(&headers);
            let lost = headers.newly_lost();
            if lost.is_empty() {
                return result;
            }
            for digest in &lost {
                store.discard_cached_header(digest);
            }
            headers.lost.extend(lost);
            headers.served = Mutex::default();
        }
    }

    /// The digests of the skeletons served whose payload apart failed to read, none of them in
    /// `lost`, which are never served.
    fn newly_lost(&self) -> BTreeSet<String> {
        self.served
            .lock()
            .expect("no reader panics holding the served skeletons")
            .iter()
            .filter(|(_, arrays)| arrays.iter().any(Array::lost_payload))
            .map(|(digest, _)| digest.clone())
            .collect()
    }

    /// The directory of the cached header with this digest, read from its skeleton and recorded
    /// as served, or the error reading the whole header gives for one with tensors of types the
    /// reader doesn't know, which carries it. `None` when the cache doesn't hold the header, when
    /// it lost a payload earlier in this read, or when it holds a skeleton that doesn't read: that
    /// entry is discarded and the header isn't cached.
    fn cached(&self, digest: &str) -> Option<Result<Directory, ArtifactError>> {
        if self.lost.contains(digest) {
            return None;
        }
        let read = self.store.cached_header_directory(digest)?;
        let directory = match &read {
            Ok(directory) => directory,
            Err(ArtifactError::UnknownTensorTypes { directory, .. }) => &**directory,
            Err(_) => {
                self.store.discard_cached_header(digest);
                return None;
            }
        };
        let arrays = directory
            .metadata
            .iter()
            .filter_map(|entry| match &entry.value {
                magnitude_artifacts::gguf::Value::Array(array) => Some(array.clone()),
                magnitude_artifacts::gguf::Value::Scalar(_) => None,
            })
            .collect();
        self.served
            .lock()
            .expect("no reader panics holding the served skeletons")
            .push((digest.to_owned(), arrays));
        Some(read)
    }
}

impl HeaderSource for StoredHeaders {
    fn header(&self, path: &Path) -> Result<FileHeader, ArtifactError> {
        for release in &self.releases {
            if release.contains(path) {
                return release.header(path);
            }
        }
        if let Some(&size) = self.known_sizes.get(path) {
            let directory = self
                .known
                .get(path)
                .and_then(|digest| self.cached(digest))
                .ok_or_else(|| {
                    ArtifactError::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!("cached GGUF header for {} is unavailable", path.display()),
                    ))
                })??;
            return Ok(FileHeader { directory, size });
        }
        let size = std::fs::metadata(path)?.len();
        let directory = match self.known.get(path).and_then(|digest| self.cached(digest)) {
            Some(directory) => directory?,
            None => {
                let read = self.store.local_gguf_header(path);
                let (_, header) = read.map_err(|error| match error {
                    InventoryError::Integrity(detail) => ArtifactError::Invalid(detail),
                    other => ArtifactError::Io(std::io::Error::other(other.to_string())),
                })?;
                magnitude_artifacts::gguf::read_header(header)?
            }
        };
        Ok(FileHeader { directory, size })
    }

    fn same_file(&self, left: &Path, right: &Path) -> Result<bool, ArtifactError> {
        let is_virtual = |path: &Path| {
            self.known_sizes.contains_key(path)
                || self.releases.iter().any(|release| release.contains(path))
        };
        if is_virtual(left) || is_virtual(right) {
            return Ok(left == right);
        }
        FileHeaders.same_file(left, right)
    }
}

/// Everything drafter enumeration knows about one target.
struct DrafterTarget {
    material: TargetMaterial,
    repository: Option<(String, String)>,
    primary: Option<PathBuf>,
    folders: Vec<DrafterFolder>,
    snapshot: Option<HuggingFaceRepositorySnapshot>,
    downloaded_from: Option<HuggingFaceRepositorySnapshot>,
    lineage: BTreeSet<String>,
    catalog: Option<ModelId>,
    reach: Reach,
    weights: Option<WeightSource>,
}

/// What one pass read of the repository a custom model comes from: its snapshot from the Hub, or
/// locally the cached snapshot an added model was downloaded from, and the lineage it declares.
struct RepositoryReach {
    snapshot: Option<HuggingFaceRepositorySnapshot>,
    downloaded_from: Option<HuggingFaceRepositorySnapshot>,
    lineage: BTreeSet<String>,
}

/// Where a target's own weights are read for its weight sample: a file holding its bytes, or its
/// file in a Hub repository at a commit.
enum WeightSource {
    Files(Vec<PathBuf>),
    Hub {
        snapshot: HuggingFaceRepositorySnapshot,
        shards: Vec<PathBuf>,
    },
}

/// The folder whose own files are offered as drafters "in this folder". A model from a known Hub
/// repository whose snapshot can't be read (offline) is offered only that repository's files a
/// flat cache root names with its prefix (llama.cpp's `<owner>_<repository>_<file>`).
#[derive(PartialEq, Eq)]
struct DrafterFolder {
    path: PathBuf,
    prefix: Option<String>,
}

impl DrafterFolder {
    fn whole(path: PathBuf) -> Self {
        Self { path, prefix: None }
    }

    fn admits(&self, relative: &Path) -> bool {
        self.prefix.as_deref().is_none_or(|prefix| {
            relative
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with(prefix))
        })
    }
}

/// One classified complete GGUF of a candidate. A file whose header is invalid stays a target
/// version with `unreadable` naming why, so the rest of its repository is still inspected.
pub(super) struct ClassifiedGroup {
    pub(super) group: GgufGroup,
    pub(super) role: CandidateFileRole,
    pub(super) header_digest: String,
    pub(super) local_digest: Option<String>,
    /// The `local:` ID a group read on this computer has.
    pub(super) local_id: Option<ModelId>,
    pub(super) quantization: Option<String>,
    pub(super) embedded_mtp: bool,
    pub(super) base_repositories: BTreeSet<String>,
    pub(super) unreadable: Option<String>,
}

/// What the release bundle says about each catalog model, for matching models without declared
/// lineage: its target's shape fingerprint and weight sample.
#[derive(Default)]
struct CatalogFacts {
    fingerprints: Vec<(ModelId, ModelFingerprint)>,
    weight_samples: BTreeMap<ModelId, WeightSample>,
}

/// What an enrichment reads: only what is on this computer (the files here, the release catalog,
/// and Hub answers already cached), or the Hugging Face Hub as well (repository snapshots, Hub
/// lineage, drafter headers). What the files here say never waits for the Hub.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reach {
    Local,
    Hub,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FitChoice {
    context: ContextChoice,
    vision: VisionChoice,
}

struct RecordedEnrichment {
    target_id: String,
    revision: u64,
    environment_id: AssessmentEnvironmentId,
    fit_choice: FitChoice,
    measured: bool,
    reach: Reach,
    result: CustomModelEnrichmentResult,
}

type ExploreDrafterFit = (
    AssessmentEnvironmentId,
    FitChoice,
    Option<DrafterWithheldReason>,
);

/// Computed lineage hints and automatic drafters, keyed by model (carrying its exact target
/// package, the local-model inputs revision, the assessment environment, the configured context
/// and vision choices it was computed in, and what it read), and the bytes of every drafter
/// reference whose header has been read, keyed by reference.
struct CandidateEnrichment {
    results: std::sync::RwLock<BTreeMap<ModelId, RecordedEnrichment>>,
    /// Local models whose enrichment attempt failed for `(target_id, fit_choice)`, so
    /// [`CustomModelEnrichment::knows_local_drafter_fit`] releases assessment rather than waiting
    /// indefinitely on an unreadable or transient failure.
    failed_local_fits: std::sync::RwLock<BTreeMap<ModelId, (String, FitChoice)>>,
    drafter_contents: std::sync::RwLock<super::BoundedMap<String, DrafterContent>>,
    explore_drafter_withheld: std::sync::RwLock<BTreeMap<ModelId, ExploreDrafterFit>>,
    explore_drafter_fits_unreachable: std::sync::atomic::AtomicBool,
}

impl Default for CandidateEnrichment {
    fn default() -> Self {
        Self {
            results: std::sync::RwLock::new(BTreeMap::new()),
            failed_local_fits: std::sync::RwLock::new(BTreeMap::new()),
            drafter_contents: std::sync::RwLock::new(super::BoundedMap::new(
                MAX_DRAFTER_CONTENT_CACHE_ENTRIES,
            )),
            explore_drafter_withheld: std::sync::RwLock::new(BTreeMap::new()),
            explore_drafter_fits_unreachable: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

impl CandidateEnrichment {
    /// Whether the Hub-reaching result for `key` at `fit_choice` is known: the model's
    /// automatic drafter is worked out, not only from what is on this computer.
    fn knows_key(
        &self,
        model_id: &ModelId,
        target_id: &str,
        fit_choice: FitChoice,
    ) -> bool {
        self.results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(model_id)
            .is_some_and(|entry| {
                entry.target_id == target_id
                    && entry.fit_choice == fit_choice
                    && entry.reach == Reach::Hub
            })
    }

    /// Whether any result of `reach` is known for the model, for whichever target.
    fn knows_model(&self, model_id: &ModelId, reach: Reach) -> bool {
        self.results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(model_id)
            .is_some_and(|entry| entry.reach == reach)
    }

    /// Whether `model_id` already has a measured enrichment recorded in `environment_id` for
    /// `fit_choice`.
    fn computed_in(
        &self,
        model_id: &ModelId,
        environment_id: &AssessmentEnvironmentId,
        fit_choice: FitChoice,
    ) -> bool {
        self.results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(model_id)
            .is_some_and(|entry| {
                entry.environment_id == *environment_id
                    && entry.fit_choice == fit_choice
                    && entry.measured
            })
    }

    fn is_current_in(
        &self,
        key: &(ModelId, String),
        revision: u64,
        environment_id: &AssessmentEnvironmentId,
        fit_choice: FitChoice,
        measured: bool,
        reach: Reach,
    ) -> bool {
        let results = self
            .results
            .read()
            .expect("candidate enrichment results lock poisoned");
        results.get(&key.0).is_some_and(|entry| {
            (entry.measured
                && !measured
                && entry.target_id == key.1
                && entry.revision == revision
                && entry.fit_choice == fit_choice)
                || (reach == Reach::Local
                    && entry.reach == Reach::Hub
                    && entry.target_id == key.1
                    && entry.fit_choice == fit_choice)
                || (entry.target_id == key.1
                    && entry.revision == revision
                    && entry.environment_id == *environment_id
                    && entry.fit_choice == fit_choice
                    && entry.reach == reach)
        })
    }

    #[cfg(test)]
    fn is_current(
        &self,
        key: &(ModelId, String),
        revision: u64,
        environment_id: &AssessmentEnvironmentId,
        reach: Reach,
    ) -> bool {
        self.is_current_in(
            key,
            revision,
            environment_id,
            FitChoice::default(),
            true,
            reach,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_in(
        &self,
        key: (ModelId, String),
        revision: u64,
        environment_id: AssessmentEnvironmentId,
        fit_choice: FitChoice,
        measured: bool,
        reach: Reach,
        mut result: CustomModelEnrichmentResult,
    ) -> bool {
        let mut results = self
            .results
            .write()
            .expect("candidate enrichment results lock poisoned");
        let mut failed = self
            .failed_local_fits
            .write()
            .expect("failed local fits lock poisoned");
        if let Some(previous) = results.get(&key.0) {
            if previous.measured
                && !measured
                && previous.target_id == key.1
                && previous.revision == revision
                && previous.fit_choice == fit_choice
            {
                return false;
            }
            if reach == Reach::Local
                && previous.reach == Reach::Hub
                && previous.target_id == key.1
                && previous.fit_choice == fit_choice
            {
                return false;
            }
            if reach == Reach::Local && previous.fit_choice != fit_choice {
                if result.license.is_none() {
                    result.license = previous.result.license.clone();
                }
                if result.variant_of.is_none() {
                    result.variant_of = previous.result.variant_of.clone();
                }
            }
        }
        let had_failure = failed.remove(&key.0).is_some();
        let previous = results.insert(
            key.0,
            RecordedEnrichment {
                target_id: key.1.clone(),
                revision,
                environment_id,
                fit_choice,
                measured,
                reach,
                result: result.clone(),
            },
        );
        had_failure
            || previous.is_none_or(|entry| {
                entry.result != result
                    || entry.fit_choice != fit_choice
                    || entry.target_id != key.1
            })
    }

    #[cfg(test)]
    fn record(
        &self,
        key: (ModelId, String),
        revision: u64,
        environment_id: AssessmentEnvironmentId,
        reach: Reach,
        result: CustomModelEnrichmentResult,
    ) -> bool {
        self.record_in(
            key,
            revision,
            environment_id,
            FitChoice::default(),
            true,
            reach,
            result,
        )
    }

    fn record_measured_refresh(
        &self,
        key: (ModelId, String),
        revision: u64,
        environment_id: AssessmentEnvironmentId,
        fit_choice: FitChoice,
        mut result: CustomModelEnrichmentResult,
    ) -> bool {
        let mut results = self
            .results
            .write()
            .expect("candidate enrichment results lock poisoned");
        let mut failed = self
            .failed_local_fits
            .write()
            .expect("failed local fits lock poisoned");
        if let Some(previous) = results.get(&key.0) {
            if previous.environment_id == environment_id
                && previous.fit_choice == fit_choice
                && previous.measured
            {
                return false;
            }
            if result.license.is_none() {
                result.license = previous.result.license.clone();
            }
            if result.variant_of.is_none() {
                result.variant_of = previous.result.variant_of.clone();
            }
        }
        let had_failure = failed.remove(&key.0).is_some();
        let previous = results.insert(
            key.0,
            RecordedEnrichment {
                target_id: key.1.clone(),
                revision,
                environment_id,
                fit_choice,
                measured: true,
                reach: Reach::Local,
                result: result.clone(),
            },
        );
        had_failure
            || previous.is_none_or(|entry| {
                entry.result != result
                    || entry.fit_choice != fit_choice
                    || entry.target_id != key.1
            })
    }

    fn record_context_refresh(
        &self,
        key: (ModelId, String),
        revision: u64,
        environment_id: AssessmentEnvironmentId,
        fit_choice: FitChoice,
        measured: bool,
        mut result: CustomModelEnrichmentResult,
    ) -> bool {
        let mut results = self
            .results
            .write()
            .expect("candidate enrichment results lock poisoned");
        let mut failed = self
            .failed_local_fits
            .write()
            .expect("failed local fits lock poisoned");
        if let Some(previous) = results.get(&key.0) {
            if result.license.is_none() {
                result.license = previous.result.license.clone();
            }
            if result.variant_of.is_none() {
                result.variant_of = previous.result.variant_of.clone();
            }
        }
        let had_failure = failed.remove(&key.0).is_some();
        let previous = results.insert(
            key.0,
            RecordedEnrichment {
                target_id: key.1.clone(),
                revision,
                environment_id,
                fit_choice,
                measured,
                reach: Reach::Local,
                result: result.clone(),
            },
        );
        had_failure
            || previous.is_none_or(|entry| {
                entry.result != result
                    || entry.fit_choice != fit_choice
                    || entry.target_id != key.1
            })
    }

    fn record_local_fit_failed(
        &self,
        reach: Reach,
        model_id: ModelId,
        target_id: String,
        fit_choice: FitChoice,
    ) -> bool {
        if reach != Reach::Local {
            return false;
        }
        let mut failed = self
            .failed_local_fits
            .write()
            .expect("failed local fits lock poisoned");
        failed.insert(model_id, (target_id.clone(), fit_choice))
            != Some((target_id, fit_choice))
    }

    /// Drop cached enrichment results for models no longer present in the local listing.
    fn retain_models(&self, active_models: &BTreeSet<&ModelId>) {
        self.results
            .write()
            .expect("candidate enrichment results lock poisoned")
            .retain(|model_id, _| active_models.contains(model_id));
        self.failed_local_fits
            .write()
            .expect("failed local fits lock poisoned")
            .retain(|model_id, _| active_models.contains(model_id));
    }

    fn has_explore_drafter_fit(
        &self,
        model_id: &ModelId,
        environment_id: &AssessmentEnvironmentId,
        fit_choice: FitChoice,
    ) -> bool {
        self.explore_drafter_withheld
            .read()
            .expect("explore drafter fits lock poisoned")
            .get(model_id)
            .is_some_and(|(known_env, known_fit, _)| {
                known_env == environment_id && *known_fit == fit_choice
            })
    }

    fn has_explore_drafter_fit_for_choice(
        &self,
        model_id: &ModelId,
        fit_choice: FitChoice,
    ) -> bool {
        self.explore_drafter_withheld
            .read()
            .expect("explore drafter fits lock poisoned")
            .get(model_id)
            .is_some_and(|(_, known_fit, _)| *known_fit == fit_choice)
    }

    fn record_explore_drafter_withheld(
        &self,
        model_id: ModelId,
        environment_id: AssessmentEnvironmentId,
        fit_choice: FitChoice,
        reason: Option<DrafterWithheldReason>,
    ) -> bool {
        let mut known = self
            .explore_drafter_withheld
            .write()
            .expect("explore drafter fits lock poisoned");
        let previous = known.insert(model_id, (environment_id, fit_choice, reason));
        match previous {
            None => true,
            Some((_, previous_fit, previous_reason)) => {
                previous_fit != fit_choice || previous_reason != reason
            }
        }
    }

    fn record_explore_drafter_fits_unreachable(&self) -> bool {
        !self
            .explore_drafter_fits_unreachable
            .swap(true, std::sync::atomic::Ordering::AcqRel)
    }

    /// Record a drafter reference's bytes; whether they are new.
    fn record_drafter_content(
        &self,
        reference: &DrafterReference,
        content: DrafterContent,
    ) -> bool {
        let mut contents = self
            .drafter_contents
            .write()
            .expect("drafter contents lock poisoned");
        contents.insert(reference_key(reference), content.clone()) != Some(content)
    }
}

impl CustomModelEnrichment for CandidateEnrichment {
    fn enrich(&self, model: &CustomModelFacts<'_>) -> CustomModelEnrichmentResult {
        self.results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(model.model_id)
            .map(|entry| entry.result.clone())
            .unwrap_or_default()
    }

    fn knows(&self, model: &CustomModelFacts<'_>) -> bool {
        self.knows_key(
            model.model_id,
            &model.target.id.0,
            FitChoice {
                context: model.context_choice,
                vision: model.vision_choice,
            },
        )
    }

    fn knows_local_drafter_fit(
        &self,
        model_id: &ModelId,
        target_id: &str,
        context_choice: ContextChoice,
        vision_choice: VisionChoice,
    ) -> bool {
        let fit_choice = FitChoice {
            context: context_choice,
            vision: vision_choice,
        };
        self.results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(model_id)
            .is_some_and(|entry| entry.target_id == target_id && entry.fit_choice == fit_choice)
            || self
                .failed_local_fits
                .read()
                .expect("failed local fits lock poisoned")
                .get(model_id)
                .is_some_and(|(failed_target, failed_fit)| {
                    failed_target == target_id && *failed_fit == fit_choice
                })
    }

    fn drafter_content(&self, reference: &DrafterReference) -> Option<DrafterContent> {
        self.drafter_contents
            .read()
            .expect("drafter contents lock poisoned")
            .get(&reference_key(reference))
            .cloned()
    }

    fn explore_drafter_withheld_reason(
        &self,
        model_id: &ModelId,
        context_choice: ContextChoice,
        vision_choice: VisionChoice,
    ) -> Option<DrafterWithheldReason> {
        let fit_choice = FitChoice {
            context: context_choice,
            vision: vision_choice,
        };
        self.explore_drafter_withheld
            .read()
            .expect("explore drafter fits lock poisoned")
            .get(model_id)
            .and_then(|(_, known_fit, reason)| {
                (*known_fit == fit_choice).then_some(*reason).flatten()
            })
    }

    fn knows_explore_drafter_fit(
        &self,
        model_id: &ModelId,
        context_choice: ContextChoice,
        vision_choice: VisionChoice,
    ) -> bool {
        self.has_explore_drafter_fit_for_choice(
            model_id,
            FitChoice {
                context: context_choice,
                vision: vision_choice,
            },
        ) || self
            .explore_drafter_fits_unreachable
            .load(std::sync::atomic::Ordering::Acquire)
    }
}

pub struct ManagedModelCandidates {
    assessor: Arc<ModelAssessor>,
    lineage: Arc<CatalogLineage>,
    catalog_digest: String,
    architectures: RecognizedArchitectures,
    local: Arc<dyn LocalModels>,
    catalog_facts: tokio::sync::OnceCell<CatalogFacts>,
    gates: super::KeyedGate<String>,
    enrichment: Arc<CandidateEnrichment>,
    resolver: std::sync::OnceLock<Arc<ModelDomainResolver>>,
    weight_samples: std::sync::RwLock<super::BoundedMap<String, Option<WeightSample>>>,
    enrichment_tasks: std::sync::Mutex<Vec<magnitude_service_utils::owner::Owner>>,
    host: super::HostDevice,
}

fn compute_catalog_digest(assessor: &ModelAssessor, lineage: &CatalogLineage) -> String {
    let mut hasher = Sha256::new();
    for (file_sha, header_digest) in assessor.release_catalog().file_header_digests() {
        hasher.update(file_sha.as_bytes());
        hasher.update(b"=");
        hasher.update(header_digest.as_bytes());
        hasher.update(b"\n");
    }
    for model in &lineage.catalog().models {
        hasher.update(model.model_id.as_str().as_bytes());
        hasher.update(b"\0");
        let bundle_key = servable_model_bundle_key_for_bundle(&model.configuration.bundle);
        hasher.update(bundle_key.0.as_bytes());
        hasher.update(b"\n");
    }
    format!("{:x}", hasher.finalize())
}

/// The engine's recognized architectures, which search and file classification use.
#[must_use]
pub fn engine_architectures() -> RecognizedArchitectures {
    let architectures = magnitude_engine::families::architectures();
    RecognizedArchitectures::new(architectures.targets, architectures.drafters)
        .withholding(architectures.withheld)
}

impl ManagedModelCandidates {
    pub fn new(
        assessor: Arc<ModelAssessor>,
        lineage: Arc<CatalogLineage>,
        architectures: RecognizedArchitectures,
        local: Arc<dyn LocalModels>,
        host: super::HostDevice,
    ) -> Arc<Self> {
        let catalog_digest = compute_catalog_digest(&assessor, &lineage);
        Arc::new(Self {
            assessor,
            lineage,
            catalog_digest,
            architectures,
            local,
            catalog_facts: tokio::sync::OnceCell::new(),
            gates: super::KeyedGate::new(),
            enrichment: Arc::new(CandidateEnrichment::default()),
            resolver: std::sync::OnceLock::new(),
            weight_samples: std::sync::RwLock::new(super::BoundedMap::new(
                MAX_WEIGHT_SAMPLE_CACHE_ENTRIES,
            )),
            enrichment_tasks: std::sync::Mutex::new(Vec::new()),
            host,
        })
    }

    fn models(&self) -> &Arc<ManagedModelStore> {
        self.assessor.models()
    }

    /// Rebuild a missing presentation from the exact version's cached header; the Hub pass may
    /// refill that header, but neither pass needs the target's weight download to finish.
    async fn restore_pending_presentation(
        &self,
        model: &LocalModel,
        reach: Reach,
    ) -> Result<bool, InventoryError> {
        let LocalModelOrigin::Added { repository, commit } = &model.origin else {
            return Ok(false);
        };
        if !matches!(model.state, LocalModelState::NotInstalled) {
            return Ok(false);
        }
        let ParsedModelId::HuggingFace { artifact_selector, .. } = model.model_id.parsed() else {
            return Ok(false);
        };
        let (shape, variant_label, license) = match reach {
            Reach::Local => {
                let store = Arc::clone(self.models());
                let model_id = model.model_id.clone();
                let repository = repository.as_str().to_owned();
                let commit = commit.clone();
                let artifact_selector = artifact_selector.as_str().to_owned();
                let Some(extracted) = magnitude_service_utils::blocking::run(move || {
                    if store
                        .derived_cache()
                        .read_model_presentation(&model_id, &commit)
                        .is_some()
                    {
                        return Ok(None);
                    }
                    let request = HuggingFaceRepositoryRequest {
                        repository: repository.clone(),
                        revision: commit.clone(),
                    };
                    let Some(snapshot) =
                        magnitude_service_models::cached_hugging_face_repository(&store, &request)
                    else {
                        return Ok(None);
                    };
                    let file = snapshot_file(&snapshot, Path::new(&artifact_selector))?;
                    let Some(header) = store
                        .cached_hugging_face_header_digest(&repository, &commit, file)
                        .and_then(|digest| store.cached_header(&digest))
                    else {
                        return Ok(None);
                    };
                    let (directory, classified) = header_inspection(header)?;
                    Ok::<_, InventoryError>(Some((
                        ModelShape::from_header_directory(&directory),
                        version_label(&file.path, classified.quantization.as_deref()),
                        snapshot.license,
                    )))
                })
                .await?
                else {
                    return Ok(false);
                };
                extracted
            }
            Reach::Hub => {
                let store = Arc::clone(self.models());
                let model_id = model.model_id.clone();
                let commit_check = commit.clone();
                let already_present = magnitude_service_utils::blocking::run(move || {
                    store
                        .derived_cache()
                        .read_model_presentation(&model_id, &commit_check)
                        .is_some()
                })
                .await;
                if already_present {
                    return Ok(false);
                }
                let snapshot = self.snapshot(repository.as_str(), commit).await?;
                let file = snapshot_file(&snapshot, Path::new(artifact_selector.as_str()))?;
                let header = self
                    .models()
                    .hugging_face_gguf_header(repository.as_str(), commit, file, &[])
                    .await?
                    .bytes;
                let file_path = file.path.clone();
                let (shape, variant_label) = magnitude_service_utils::blocking::run(move || {
                    let (directory, classified) = header_inspection(header)?;
                    Ok::<_, InventoryError>((
                        ModelShape::from_header_directory(&directory),
                        version_label(&file_path, classified.quantization.as_deref()),
                    ))
                })
                .await?;
                (shape, variant_label, snapshot.license)
            }
        };
        let variant_of = match shape {
            Some(shape) => shape.variant_of(&self.catalog_facts().await.fingerprints),
            None => None,
        };
        let store = Arc::clone(self.models());
        let model_id = model.model_id.clone();
        let commit = commit.clone();
        let presentation = CachedModelPresentation {
            display_name: display_name(repository.as_str()),
            variant_label,
            variant_of,
            license,
        };
        Ok(magnitude_service_utils::blocking::run(move || {
            remember_presentation_in_store(&store, &model_id, &commit, presentation)
        })
        .await)
    }

    #[cfg(test)]
    fn remember_presentation(
        &self,
        model_id: &ModelId,
        commit: &str,
        presentation: CachedModelPresentation,
    ) -> bool {
        remember_presentation_in_store(self.models(), model_id, commit, presentation)
    }

    /// The drafter a model is recommended: the first candidate the engine binds and admits at its
    /// configured context choice.
    pub async fn recommended_drafter(
        &self,
        model_id: &ModelId,
    ) -> Result<Option<DrafterCandidate>, InventoryError> {
        let target = self.model_target(model_id, Reach::Hub).await?;
        let context_choice = self.assessor.model_context_choice(model_id);
        Ok(recommended(
            self.enumerate_drafters(&target, context_choice, None, true)
                .await?,
        ))
    }

    /// How a catalog model serves without its catalog drafter. Catalog models use their catalog
    /// drafter whenever it fits: withheld only when the engine binds it and the model does not fit
    /// with it, so the model is served plain, and loads when it fits plain or is refused with its
    /// own shortfall. Runtime adaptive draft control decides whether drafting pays off on real
    /// traffic.
    fn model_fit_choice(&self, model_id: &ModelId) -> FitChoice {
        FitChoice {
            context: self.assessor.model_context_choice(model_id),
            vision: self.assessor.model_vision_choice(model_id),
        }
    }

    fn explore_drafter_fit_evidence(
        &self,
        environment_id: &AssessmentEnvironmentId,
        model_id: &ModelId,
        fit_choice: FitChoice,
    ) -> String {
        if fit_choice.vision.is_disabled() {
            serde_json::to_string(&(
                EXPLORE_DRAFTER_FIT_CACHE_VERSION,
                &environment_id.0,
                model_id.as_str(),
                fit_choice.context,
                fit_choice.vision,
                &self.catalog_digest,
            ))
            .expect("explore drafter fit cache evidence is serializable")
        } else {
            serde_json::to_string(&(
                EXPLORE_DRAFTER_FIT_CACHE_VERSION,
                &environment_id.0,
                model_id.as_str(),
                fit_choice.context,
                &self.catalog_digest,
            ))
            .expect("explore drafter fit cache evidence is serializable")
        }
    }

    fn explore_drafter_withheld_in<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        model_id: &'a ModelId,
        admission: AssessmentAdmission<'a>,
    ) -> BoxFuture<'a, Result<Option<DrafterWithheldReason>, InventoryError>> {
        Box::pin(async move {
            let matched = self
                .lineage
                .variant(model_id)
                .ok_or_else(|| InventoryError::NotFound(model_id.as_str().to_owned()))?;
            let fit_choice = self.model_fit_choice(model_id);
            let bundle = matched
                .model
                .configuration
                .bundle
                .clone()
                .with_vision(fit_choice.vision);
            let evidence =
                self.explore_drafter_fit_evidence(&environment.id, model_id, fit_choice);
            {
                let models = Arc::clone(self.models());
                let key = evidence.clone();
                if let Some(cached) =
                    magnitude_service_utils::blocking::run(move || {
                        models.read_explore_drafter_fit(&key)
                    })
                    .await
                {
                    return Ok(cached.withheld_reason);
                }
            }
            let (target, drafter) = self.catalog_bundle_materials(&bundle).await?;
            let target = target.with_vision(fit_choice.vision);
            let withheld = match &bundle {
                ServableModelBundle::SpeculativeDecoding { method, .. } => {
                    let drafted = self
                        .assess_in_with_context_admission(
                            environment,
                            &target,
                            drafter.as_ref(),
                            engine_method(method),
                            fit_choice.context,
                            admission,
                        )
                        .await?;
                    let verdict = verdict_of(&drafted.profile);
                    drafter_fit_withheld(&verdict, None, &drafted.profile)
                }
                ServableModelBundle::Standalone { .. } => None,
            };
            {
                let models = Arc::clone(self.models());
                let fit = CachedExploreDrafterFit {
                    withheld_reason: withheld,
                };
                magnitude_service_utils::blocking::run(move || {
                    models.write_explore_drafter_fit(&evidence, &fit);
                })
                .await;
            }
            Ok(withheld)
        })
    }

    #[cfg(test)]
    fn explore_drafter_withheld<'a>(
        &'a self,
        model_id: &'a ModelId,
    ) -> BoxFuture<'a, Result<bool, InventoryError>> {
        Box::pin(async move {
            let environment = self.assessor.environment();
            let permit = self
                .assessor
                .acquire_background_permit(BackgroundPriority::CatalogFrontier)
                .await;
            Ok(self
                .explore_drafter_withheld_in(
                    &environment,
                    model_id,
                    AssessmentAdmission::Background(&permit),
                )
                .await?
                .is_some())
        })
    }

    /// A local model's lineage hint and recommended drafter, from what `reach` reads.
    #[cfg(test)]
    async fn enrich_model(
        &self,
        model_id: &ModelId,
        reach: Reach,
    ) -> Result<CustomModelEnrichmentResult, InventoryError> {
        let environment = self.assessor.environment();
        let permit = self
            .assessor
            .acquire_background_permit(BackgroundPriority::BackgroundCatalog)
            .await;
        self.enrich_model_in(
            &environment,
            model_id,
            reach,
            AssessmentAdmission::Background(&permit),
        )
        .await
    }

    async fn local_enrichment_evidence(
        &self,
        environment: &AssessmentEnvironment,
        model_id: &ModelId,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        chosen_drafter: Option<&DrafterReference>,
    ) -> String {
        let snapshot_digest = target.snapshot.as_ref().map(|snapshot| {
            let mut files = snapshot
                .gguf_files
                .iter()
                .map(|file| {
                    (
                        path_string(&file.path),
                        file.size_bytes,
                        sha256_of(file).map(str::to_owned),
                    )
                })
                .collect::<Vec<_>>();
            files.sort();
            (
                snapshot.repository.clone(),
                snapshot.commit.clone(),
                snapshot.license.clone(),
                files,
            )
        });
        let downloaded_from_digest = target.downloaded_from.as_ref().map(|snapshot| {
            let mut files = snapshot
                .gguf_files
                .iter()
                .map(|file| {
                    let cached_classification = self
                        .models()
                        .cached_hugging_face_classification(
                            &snapshot.repository,
                            &snapshot.commit,
                            file,
                            &self.architectures,
                        )
                        .map(|(digest, _)| digest);
                    (
                        path_string(&file.path),
                        file.size_bytes,
                        sha256_of(file).map(str::to_owned),
                        cached_classification,
                    )
                })
                .collect::<Vec<_>>();
            files.sort();
            (
                snapshot.repository.clone(),
                snapshot.commit.clone(),
                snapshot.license.clone(),
                files,
            )
        });
        let folder_inputs = target
            .folders
            .iter()
            .map(|folder| (folder.path.clone(), folder.prefix.clone()))
            .collect::<Vec<_>>();
        let chosen_local_path = chosen_drafter.and_then(|reference| match reference {
            DrafterReference::Local { path } => Some(path.clone()),
            _ => None,
        });
        let (folders_digest, chosen_file_digest) = if folder_inputs.is_empty()
            && chosen_local_path.is_none()
        {
            (Vec::new(), None)
        } else {
            magnitude_service_utils::blocking::run(move || {
                let folders = folder_inputs
                    .into_iter()
                    .map(|(path, prefix)| {
                        let entries = local_enrichment_folder_entries(&path, prefix.as_deref());
                        (path_string(&path), prefix, entries)
                    })
                    .collect::<Vec<_>>();
                let chosen_file = chosen_local_path.map(|path| {
                    let meta = std::fs::metadata(&path).ok().map(|meta| {
                        let modified = meta
                            .modified()
                            .ok()
                            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                            .map(|d| (d.as_secs(), d.subsec_nanos()));
                        (meta.len(), modified)
                    });
                    (path_string(&path), meta)
                });
                (folders, chosen_file)
            })
            .await
        };
        let installed_digest = self.models().installed_packages_digest();
        serde_json::to_string(&(
            LOCAL_ENRICHMENT_CACHE_VERSION,
            &environment.id.0,
            model_id.as_str(),
            &target.material.identity,
            target.catalog.as_ref().map(ModelId::as_str),
            &target.repository,
            target.primary.as_ref().map(|p| path_string(p)),
            &target.lineage,
            snapshot_digest,
            downloaded_from_digest,
            folders_digest,
            context_choice,
            chosen_drafter,
            chosen_file_digest,
            installed_digest,
            &self.catalog_digest,
        ))
        .expect("local enrichment cache evidence is serializable")
    }

    fn collect_drafter_contents(
        &self,
        result: &CustomModelEnrichmentResult,
    ) -> Vec<(DrafterReference, DrafterContent)> {
        let mut seen = BTreeSet::new();
        let mut contents = Vec::new();
        for reference in result
            .drafters
            .iter()
            .map(|candidate| &candidate.reference)
            .chain(
                result
                    .curated_drafters
                    .iter()
                    .map(|(reference, _)| reference),
            )
            .chain(result.chosen.iter().map(|candidate| &candidate.reference))
        {
            let key = reference_key(reference);
            if seen.insert(key)
                && let Some(content) = self.enrichment.drafter_content(reference)
            {
                contents.push((reference.clone(), content));
            }
        }
        contents
    }

    async fn read_cached_local_enrichment(
        &self,
        environment: &AssessmentEnvironment,
        model_id: &ModelId,
        context_choice: ContextChoice,
    ) -> Option<CachedLocalModelEnrichment> {
        let target = self.model_target(model_id, Reach::Local).await.ok()?;
        let chosen = self.chosen_drafter(model_id).await;
        let evidence = self
            .local_enrichment_evidence(environment, model_id, &target, context_choice, chosen.as_ref())
            .await;
        let models = Arc::clone(self.models());
        magnitude_service_utils::blocking::run(move || models.read_local_model_enrichment(&evidence))
            .await
    }

    /// A local model's lineage hint and recommended drafter, assessed consistently in
    /// `environment` from what `reach` reads.
    async fn enrich_model_in(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        model_id: &ModelId,
        reach: Reach,
        admission: AssessmentAdmission<'_>,
    ) -> Result<CustomModelEnrichmentResult, InventoryError> {
        let target = self.model_target(model_id, reach).await?;
        let context_choice = self.assessor.model_context_choice(model_id);
        let chosen_ref = self.chosen_drafter(model_id).await;
        let local_cache_evidence = if reach == Reach::Local {
            let evidence = self
                .local_enrichment_evidence(
                    environment,
                    model_id,
                    &target,
                    context_choice,
                    chosen_ref.as_ref(),
                )
                .await;
            let models = Arc::clone(self.models());
            let key = evidence.clone();
            if let Some(cached) =
                magnitude_service_utils::blocking::run(move || {
                    models.read_local_model_enrichment(&key)
                })
                .await
            {
                for (reference, content) in cached.drafter_contents {
                    self.enrichment.record_drafter_content(&reference, content);
                }
                return Ok(cached.result);
            }
            Some(evidence)
        } else {
            None
        };
        let plain = self
            .assess_in_with_context_admission(
                environment,
                &target.material,
                None,
                ModelMethod::Auto,
                ContextChoice::Auto,
                admission,
            )
            .await?;
        let matches = self
            .catalog_matches(&target, plain.fingerprint.as_ref())
            .await;
        let variant_of = match matches
            .first()
            .filter(|(_, lineage)| *lineage == DrafterLineage::Exact)
        {
            Some((exact, _)) => Some(exact.model_id.clone()),
            None => self.shape_variant_of(plain.fingerprint.as_ref()).await,
        };
        let curated_drafters = matches
            .into_iter()
            .filter_map(|(matched, _)| {
                let ServableModelBundle::SpeculativeDecoding { method, .. } =
                    &matched.model.configuration.bundle
                else {
                    return None;
                };
                Some((catalog_draft_reference(&matched.model)?, method.clone()))
            })
            .collect();
        let license = target
            .snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.license.clone());
        let all_candidates = self
            .drafter_list_in(
                environment,
                &target,
                context_choice,
                None,
                false,
                &InspectionProgress::silent(),
                admission,
            )
            .await?
            .candidates;
        let drafter_withheld_reason = (!all_candidates.iter().any(|candidate| candidate.automatic))
            .then(|| {
                all_candidates
                    .iter()
                    .filter(|candidate| {
                        known_to_work(candidate)
                            && matches!(
                                candidate.category,
                                DrafterCategory::NextToModel
                                    | DrafterCategory::CuratedDrafter
                                    | DrafterCategory::BuiltIn
                            )
                    })
                    .find_map(|candidate| candidate.withheld_reason)
            })
            .flatten();
        let drafters = automatic(all_candidates.clone());
        let chosen = match chosen_ref {
            Some(reference) => {
                if reach == Reach::Hub {
                    self.learn_drafter_content(&reference).await;
                }
                if drafters.iter().any(|candidate| candidate.reference == reference) {
                    None
                } else if let Some(candidate) = all_candidates
                    .iter()
                    .find(|candidate| candidate.reference == reference)
                    .cloned()
                {
                    Some(candidate)
                } else {
                    self.chosen_candidate(
                        environment,
                        &target,
                        context_choice,
                        &reference,
                        &drafters,
                        admission,
                    )
                    .await
                }
            }
            None => None,
        };
        let result = CustomModelEnrichmentResult {
            variant_of,
            drafters,
            curated_drafters,
            chosen,
            drafter_withheld_reason,
            license,
        };
        if let Some(evidence) = local_cache_evidence {
            let cached = CachedLocalModelEnrichment {
                drafter_contents: self.collect_drafter_contents(&result),
                result: result.clone(),
            };
            let models = Arc::clone(self.models());
            magnitude_service_utils::blocking::run(move || {
                models.write_local_model_enrichment(&evidence, &cached);
            })
            .await;
        }
        Ok(result)
    }

    /// The engine's verdict on a drafter file the model's configuration chooses, when automatic
    /// choice doesn't list it: a file on this computer from any pass, a Hub file only from the
    /// pass that reaches the Hub. A catalog drafter's and built-in heads' methods are known
    /// without one.
    async fn chosen_candidate(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        reference: &DrafterReference,
        listed: &[DrafterCandidate],
        admission: AssessmentAdmission<'_>,
    ) -> Option<DrafterCandidate> {
        if listed.iter().any(|candidate| candidate.reference == *reference) {
            return None;
        }
        let input = match reference {
            DrafterReference::Local { path } => path.to_str()?.to_owned(),
            DrafterReference::HuggingFace {
                repository,
                commit,
                path,
            } if target.reach == Reach::Hub => format!("{}@{commit}:{path}", repository.as_str()),
            DrafterReference::HuggingFace { .. } | DrafterReference::Embedded => return None,
        };
        self.other_drafter(
            environment,
            target,
            context_choice,
            &target.lineage,
            &input,
            admission,
        )
        .await
        .map_err(|error| tracing::warn!(%error, "the chosen drafter could not be checked"))
        .ok()
        .filter(|candidate| candidate.reference == *reference)
    }

    /// Fill every custom model's lineage hint and automatic drafters. The projection asks the
    /// enrichment synchronously, so results are computed here in the background, one model at a
    /// time, keyed by the model and its exact target package, and the list is republished when
    /// they change. A result is recomputed whenever the custom-model inputs revision moves past
    /// the one it was computed at: a file appearing, moving or disappearing in any location (a
    /// model's folder or repository included), a drafter package installed or removed, a catalog
    /// installation, or a configuration change. Candidate enumeration is the only source of the
    /// automatic order, so the list and the attachment never disagree for long.
    ///
    /// Two passes run side by side: one publishes what is on this computer (the file's shape,
    /// the lineage its header and its repository's Hub answers already here declare, drafters in
    /// its folder, its built-in heads, the catalog drafter of a catalog model it matches by shape
    /// or that lineage) for every model with no Hub-reaching result yet,
    /// and the other adds what the Hub says. A model is never kept waiting on a slow or
    /// unreachable Hub for what its own files decide, and a load meanwhile uses that.
    pub fn start_enrichment(self: &Arc<Self>, resolver: Arc<ModelDomainResolver>) {
        let mut tasks = self
            .enrichment_tasks
            .lock()
            .expect("enrichment tasks lock poisoned");
        resolver.set_custom_model_enrichment(self.enrichment.clone());
        let _ = self.resolver.set(Arc::clone(&resolver));
        let explore_fits = Arc::clone(self);
        let explore_resolver = Arc::clone(&resolver);
        tasks.push(magnitude_service_utils::owner::spawn("explore drafter fits", async move {
            explore_fits.run_explore_drafter_fits(&explore_resolver).await;
        }));
        for reach in [Reach::Local, Reach::Hub] {
            let candidates = Arc::clone(self);
            let resolver = Arc::clone(&resolver);
            tasks.push(magnitude_service_utils::owner::spawn("a custom models' enrichment", async move {
                candidates.enrich_custom_models(&resolver, reach).await
            }));
        }
    }

    /// Stop background enrichment tasks started by [`Self::start_enrichment`].
    pub fn shutdown(&self) {
        let tasks = std::mem::take(
            &mut *self
                .enrichment_tasks
                .lock()
                .expect("enrichment tasks lock poisoned"),
        );
        for task in tasks {
            task.abort();
        }
    }

    /// Ensure `model_id`'s local automatic-drafter enrichment has been evaluated in `environment`
    /// at its current configured context choice.
    /// Returns `Ok(false)` immediately when a measured result for `model_id` is already recorded
    /// for `(environment.id, context_choice)`; otherwise evaluates local headers in `environment`,
    /// records the measured decision, notifies the resolver if changed, and returns `Ok(true)`.
    pub async fn settle_model_enrichment(
        &self,
        model_id: &ModelId,
        environment: &Arc<AssessmentEnvironment>,
    ) -> Result<bool, InventoryError> {
        if matches!(
            environment.setup.measurements,
            magnitude_engine::assessment::Measurements::Pending(_)
        ) {
            return Ok(false);
        }
        let Some(resolver) = self.resolver.get() else {
            return Ok(false);
        };
        let fit_choice = self.model_fit_choice(model_id);
        if self
            .enrichment
            .computed_in(model_id, &environment.id, fit_choice)
        {
            return Ok(false);
        }
        let revision = resolver.custom_model_inputs_revision()?;
        let configuration = self.assessor.configuration_for(&ModelAssessmentSubject {
            model_id: model_id.clone(),
        })?;
        let key = (
            model_id.clone(),
            bundle_target(&configuration.bundle).id.0.clone(),
        );
        let result = self
            .enrich_model_in(
                environment,
                model_id,
                Reach::Local,
                AssessmentAdmission::Interactive,
            )
            .await?;
        if self.enrichment.record_measured_refresh(
            key,
            revision,
            environment.id.clone(),
            fit_choice,
            result,
        ) {
            resolver.custom_model_enrichment_changed();
        }
        Ok(true)
    }

    /// Synchronously re-evaluate `model_id`'s automatic-drafter admission under its current
    /// configured context choice (both installed/local models and not-yet-installed Explore
    /// models), publishing the updated decision immediately before `configure` returns.
    pub fn refresh_context_drafter_fit<'a>(
        &'a self,
        model_id: &'a ModelId,
    ) -> BoxFuture<'a, Result<(), InventoryError>> {
        Box::pin(async move {
            let Some(resolver) = self.resolver.get() else {
                return Ok(());
            };
            let environment = self.assessor.environment();
            let fit_choice = self.model_fit_choice(model_id);
            if let Ok(configuration) = resolver.serving_configuration(model_id) {
                let revision = resolver.custom_model_inputs_revision()?;
                let target_id = bundle_target(&configuration.bundle).id.0.clone();
                let measured = !matches!(
                    environment.setup.measurements,
                    magnitude_engine::assessment::Measurements::Pending(_)
                );
                match Box::pin(self.enrich_model_in(
                    &environment,
                    model_id,
                    Reach::Local,
                    AssessmentAdmission::Interactive,
                ))
                .await
                {
                    Ok(result) => {
                        if self.enrichment.record_context_refresh(
                            (model_id.clone(), target_id),
                            revision,
                            environment.id.clone(),
                            fit_choice,
                            measured,
                            result,
                        ) {
                            resolver.custom_model_enrichment_changed();
                        }
                        return Ok(());
                    }
                    Err(error) => {
                        if self.enrichment.record_local_fit_failed(
                            Reach::Local,
                            model_id.clone(),
                            target_id,
                            fit_choice,
                        ) {
                            resolver.custom_model_enrichment_changed();
                        }
                        return Err(error);
                    }
                }
            }
            if self.lineage.variant(model_id).is_some_and(|matched| {
                matches!(
                    matched.model.configuration.bundle,
                    ServableModelBundle::SpeculativeDecoding { .. }
                )
            }) {
                let withheld = self
                    .explore_drafter_withheld_in(
                        &environment,
                        model_id,
                        AssessmentAdmission::Interactive,
                    )
                    .await?;
                if self.enrichment.record_explore_drafter_withheld(
                    model_id.clone(),
                    environment.id.clone(),
                    fit_choice,
                    withheld,
                ) {
                    resolver.custom_model_enrichment_changed();
                }
            }
            Ok(())
        })
    }
}

impl super::LocalEnrichmentHydrator for ManagedModelCandidates {
    fn hydrate_cached_enrichment<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        local_model_ids: &'a [ModelId],
        explore_model_ids: &'a [ModelId],
    ) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            let mut changed = false;
            let env_id = &environment.id;
            let measured = !matches!(
                environment.setup.measurements,
                magnitude_engine::assessment::Measurements::Pending(_)
            );
            if !explore_model_ids.is_empty() {
                let lookups = explore_model_ids
                    .iter()
                    .filter_map(|model_id| {
                        let fit_choice = self.model_fit_choice(model_id);
                        if self
                            .enrichment
                            .has_explore_drafter_fit(model_id, env_id, fit_choice)
                        {
                            return None;
                        }
                        let evidence =
                            self.explore_drafter_fit_evidence(env_id, model_id, fit_choice);
                        Some((model_id.clone(), fit_choice, evidence))
                    })
                    .collect::<Vec<_>>();
                if !lookups.is_empty() {
                    let models = Arc::clone(self.models());
                    let hydrated = magnitude_service_utils::blocking::run(move || {
                        lookups
                            .into_iter()
                            .filter_map(|(model_id, fit_choice, evidence)| {
                                let cached = models.read_explore_drafter_fit(&evidence)?;
                                Some((model_id, fit_choice, cached.withheld_reason))
                            })
                            .collect::<Vec<_>>()
                    })
                    .await;
                    for (model_id, fit_choice, withheld) in hydrated {
                        if self.enrichment.record_explore_drafter_withheld(
                            model_id,
                            env_id.clone(),
                            fit_choice,
                            withheld,
                        ) {
                            changed = true;
                        }
                    }
                }
            }
            if !local_model_ids.is_empty()
                && let Some(resolver) = self.resolver.get()
                && let Ok(revision) = resolver.custom_model_inputs_revision()
            {
                let concurrency = self.assessor.background_concurrency().max(2);
                let mut stream = futures_util::stream::iter(local_model_ids.iter().cloned())
                    .map(|model_id| async move {
                        let configuration = self
                            .assessor
                            .configuration_for(&ModelAssessmentSubject {
                                model_id: model_id.clone(),
                            })
                            .ok()?;
                        let target_id = bundle_target(&configuration.bundle).id.0.clone();
                        let fit_choice = self.model_fit_choice(&model_id);
                        let key = (model_id.clone(), target_id);
                        if self.enrichment.is_current_in(
                            &key,
                            revision,
                            env_id,
                            fit_choice,
                            measured,
                            Reach::Local,
                        ) {
                            return None;
                        }
                        let cached = self
                            .read_cached_local_enrichment(environment, &model_id, fit_choice.context)
                            .await?;
                        Some((key, fit_choice, cached))
                    })
                    .buffer_unordered(concurrency);
                while let Some(item) = stream.next().await {
                    let Some((key, fit_choice, cached)) = item else {
                        continue;
                    };
                    for (reference, content) in cached.drafter_contents {
                        self.enrichment.record_drafter_content(&reference, content);
                    }
                    if self.enrichment.record_in(
                        key,
                        revision,
                        env_id.clone(),
                        fit_choice,
                        measured,
                        Reach::Local,
                        cached.result,
                    ) {
                        changed = true;
                    }
                }
            }
            if changed && let Some(resolver) = self.resolver.get() {
                resolver.custom_model_enrichment_changed();
            }
            changed
        })
    }
}

impl crate::residency::controller::AutoDrafterSettler for ManagedModelCandidates {
    fn settle_auto_drafter<'a>(
        &'a self,
        model_id: &'a ModelId,
        environment: &'a Arc<AssessmentEnvironment>,
    ) -> BoxFuture<'a, Result<bool, InventoryError>> {
        Box::pin(async move { self.settle_model_enrichment(model_id, environment).await })
    }
}

impl ManagedModelCandidates {

    /// The enrichment pass of `reach` (see `start_enrichment`). Re-evaluates whenever local inputs
    /// change or the assessor adopts a new environment (such as when hardware measurements finish).
    async fn enrich_custom_models(&self, resolver: &ModelDomainResolver, reach: Reach) {
        let enrichment = &self.enrichment;
        let mut changes = self.local.watch_local();
        let mut environments = self.assessor.watch_environment();
        let mut failed = BTreeMap::<(ModelId, String), FailedEnrichment>::new();
        loop {
            let environment = Arc::clone(&environments.borrow_and_update());
            let env_id = environment.id.clone();
            let measured = !matches!(
                environment.setup.measurements,
                magnitude_engine::assessment::Measurements::Pending(_)
            );
            let Ok(revision) = resolver.custom_model_inputs_revision() else {
                return;
            };
            let (models, listed) = match self.local.list_local().await {
                Ok(response) => (
                    response
                        .models
                        .into_iter()
                        .chain(response.hidden)
                        .collect::<Vec<_>>(),
                    true,
                ),
                Err(_) => (Vec::new(), false),
            };
            if listed {
                let active_models = models
                    .iter()
                    .map(|model| &model.model_id)
                    .collect::<BTreeSet<_>>();
                enrichment.retain_models(&active_models);
                failed.retain(|(model_id, _), entry| {
                    entry.revision == revision
                        && entry.env_id == env_id
                        && active_models.contains(model_id)
                });
            } else {
                failed.retain(|_, entry| entry.revision == revision && entry.env_id == env_id);
            }
            for model in &models {
                let key = (model.model_id.clone(), "presentation".to_owned());
                if failed
                    .get(&key)
                    .is_some_and(|entry| entry.cooling_down(revision, &env_id))
                {
                    continue;
                }
                match self.restore_pending_presentation(model, reach).await {
                    Ok(changed) => {
                        failed.remove(&key);
                        if changed {
                            resolver.custom_model_enrichment_changed();
                        }
                    }
                    Err(error) => {
                        tracing::warn!(model.id = %model.model_id.as_str(), ?reach, %error, "pending model presentation could not be restored");
                        let failures = failed
                            .get(&key)
                            .map_or(1, |entry| entry.failures.saturating_add(1));
                        failed.insert(
                            key,
                            FailedEnrichment {
                                revision,
                                env_id: env_id.clone(),
                                last_failed: std::time::Instant::now(),
                                failures,
                            },
                        );
                    }
                }
            }
            // Models with no result yet come first, so a model just added or installed is
            // never kept waiting behind recomputing the others; each result is published as
            // soon as it is known, and a pass restarts as soon as the inputs or environment move.
            let mut pending = models
                .into_iter()
                .filter(|model| matches!(model.state, LocalModelState::Ready { .. }))
                .map(|model| model.model_id)
                .filter_map(|model_id| {
                    let configuration = self
                        .assessor
                        .configuration_for(&ModelAssessmentSubject {
                            model_id: model_id.clone(),
                        })
                        .ok()?;
                    let key = (
                        model_id.clone(),
                        bundle_target(&configuration.bundle).id.0.clone(),
                    );
                    Some((enrichment.knows_model(&model_id, reach), key))
                })
                .collect::<Vec<_>>();
            pending.sort_by_key(|(known, _)| *known);
            let priority = match reach {
                Reach::Local => BackgroundPriority::LocalModels,
                Reach::Hub => BackgroundPriority::BackgroundCatalog,
            };
            let concurrency = match reach {
                Reach::Local => self.assessor.background_concurrency(),
                Reach::Hub => 1,
            };
            let runnable = pending
                .into_iter()
                .filter_map(|(_, key)| {
                    let fit_choice = self.model_fit_choice(&key.0);
                    if enrichment.is_current_in(
                        &key,
                        revision,
                        &env_id,
                        fit_choice,
                        measured,
                        reach,
                    ) || failed
                        .get(&key)
                        .is_some_and(|entry| entry.cooling_down(revision, &env_id))
                    {
                        return None;
                    }
                    Some((key, fit_choice))
                })
                .collect::<Vec<_>>();
            let env_ref = &environment;
            let env_id_ref = &env_id;
            let mut results = futures_util::stream::iter(runnable)
                .map(|(key, fit_choice)| async move {
                    if resolver.custom_model_inputs_revision().ok() != Some(revision)
                        || self.assessor.environment().id != *env_id_ref
                    {
                        return None;
                    }
                    let permit = self.assessor.acquire_background_permit(priority).await;
                    if resolver.custom_model_inputs_revision().ok() != Some(revision)
                        || self.assessor.environment().id != *env_id_ref
                    {
                        return None;
                    }
                    let result = self
                        .enrich_model_in(
                            env_ref,
                            &key.0,
                            reach,
                            AssessmentAdmission::Background(&permit),
                        )
                        .await;
                    Some((key, fit_choice, result))
                })
                .buffer_unordered(concurrency);
            while let Some(item) = results.next().await {
                if resolver.custom_model_inputs_revision().ok() != Some(revision)
                    || self.assessor.environment().id != env_id
                {
                    break;
                }
                let Some((key, fit_choice, result)) = item else {
                    break;
                };
                match result {
                    Ok(result) => {
                        failed.remove(&key);
                        if enrichment.record_in(
                            key,
                            revision,
                            env_id.clone(),
                            fit_choice,
                            measured,
                            reach,
                            result,
                        ) {
                            resolver.custom_model_enrichment_changed();
                        }
                    }
                    Err(error) => {
                        tracing::warn!(model.id = %key.0.as_str(), ?reach, %error, "custom model enrichment failed");
                        if enrichment.record_local_fit_failed(
                            reach,
                            key.0.clone(),
                            key.1.clone(),
                            fit_choice,
                        ) {
                            resolver.custom_model_enrichment_changed();
                        }
                        let failures = failed
                            .get(&key)
                            .map_or(1, |entry| entry.failures.saturating_add(1));
                        failed.insert(
                            key,
                            FailedEnrichment {
                                revision,
                                env_id: env_id.clone(),
                                last_failed: std::time::Instant::now(),
                                failures,
                            },
                        );
                    }
                }
            }
            let next_retry = failed
                .values()
                .map(FailedEnrichment::remaining)
                .min()
                .unwrap_or(ENRICHMENT_RETRY_DELAY);
            tokio::select! {
                change = changes.next() => if change.is_none() { return },
                changed = environments.changed() => if changed.is_err() { return },
                () = tokio::time::sleep(next_retry), if !failed.is_empty() => {}
            }
        }
    }

    /// Works out each Explore model's drafter admission in the assessor's current environment and
    /// configured context choice, retrying on transient failure with capped exponential backoff
    /// until every one is known, and re-evaluating immediately whenever [`ModelAssessor::adopt`]
    /// moves the environment (such as `Pending -> Measured`) or local model configuration
    /// (including context overrides) changes.
    async fn run_explore_drafter_fits(&self, resolver: &ModelDomainResolver) {
        let mut environments = self.assessor.watch_environment();
        let mut changes = self.local.watch_local();
        let mut local_open = true;
        let mut consecutive_failures: u32 = 0;
        loop {
            let environment = Arc::clone(&environments.borrow_and_update());
            let complete = self.fit_explore_drafters(resolver, &environment).await;
            if complete {
                consecutive_failures = 0;
                tokio::select! {
                    changed = environments.changed() => if changed.is_err() { return },
                    change = changes.next(), if local_open => {
                        if change.is_none() {
                            local_open = false;
                        }
                    }
                }
            } else {
                consecutive_failures = consecutive_failures.saturating_add(1);
                let retry_delay = enrichment_retry_delay(consecutive_failures);
                tokio::select! {
                    changed = environments.changed() => {
                        if changed.is_err() {
                            return;
                        }
                        consecutive_failures = 0;
                    }
                    change = changes.next(), if local_open => {
                        if change.is_none() {
                            local_open = false;
                        }
                        consecutive_failures = 0;
                    }
                    () = tokio::time::sleep(retry_delay) => {}
                }
            }
        }
    }

    fn fit_explore_drafters<'a>(
        &'a self,
        resolver: &'a ModelDomainResolver,
        environment: &'a Arc<AssessmentEnvironment>,
    ) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            let env_id = &environment.id;
            let pending_defs = self
                .lineage
                .catalog()
                .models
                .iter()
                .filter(|definition| {
                    matches!(
                        definition.configuration.bundle,
                        ServableModelBundle::SpeculativeDecoding { .. }
                    )
                })
                .filter_map(|definition| {
                    let model_id = magnitude_service_models::explore_model_id(definition);
                    let fit_choice = self.model_fit_choice(&model_id);
                    (!self
                        .enrichment
                        .has_explore_drafter_fit(&model_id, env_id, fit_choice))
                    .then_some((definition, model_id, fit_choice))
                })
                .collect::<Vec<_>>();
            let pending = super::prioritize_catalog_items(pending_defs, |(definition, _, _)| {
                (
                    definition.model_id.as_str(),
                    definition.intelligence,
                    definition.developer.country.as_str(),
                )
            })
            .into_iter()
            .map(|((_, model_id, fit_choice), priority)| (model_id, fit_choice, priority))
            .collect::<Vec<_>>();
            let mut complete = true;
            let concurrency = self.assessor.background_concurrency();
            let mut results = futures_util::stream::iter(pending)
                .map(|(model_id, fit_choice, priority)| async move {
                    let permit = self.assessor.acquire_background_permit(priority).await;
                    let result = self
                        .explore_drafter_withheld_in(
                            environment,
                            &model_id,
                            AssessmentAdmission::Background(&permit),
                        )
                        .await;
                    (model_id, fit_choice, result)
                })
                .buffer_unordered(concurrency);
            while let Some((model_id, fit_choice, result)) = results.next().await {
                match result {
                    Ok(withheld) => {
                        if self.enrichment.record_explore_drafter_withheld(
                            model_id,
                            env_id.clone(),
                            fit_choice,
                            withheld,
                        ) {
                            resolver.custom_model_enrichment_changed();
                        }
                    }
                    Err(error) => {
                        tracing::warn!(model.id = %model_id.as_str(), %error, "explore drafter fit failed");
                        complete = false;
                        if self.enrichment.record_explore_drafter_fits_unreachable() {
                            resolver.custom_model_enrichment_changed();
                        }
                    }
                }
            }
            complete
        })
    }

    /// The drafter reference a model's configuration chooses explicitly.
    async fn chosen_drafter(&self, model_id: &ModelId) -> Option<DrafterReference> {
        let configuration = self.local.configuration().await.ok()?;
        configuration
            .drafters
            .into_iter()
            .find(|attachment| &attachment.model_id == model_id)
            .and_then(|attachment| match attachment.drafter {
                DrafterChoice::Reference { reference } => Some(reference),
                DrafterChoice::Auto | DrafterChoice::None => None,
            })
    }

    /// Remembers a drafter reference's bytes for the local-models projection, which then uses a
    /// copy of them found anywhere on this computer, and republishes the list when they are new.
    fn remember_drafter_content(&self, reference: &DrafterReference, content: &DrafterContent) {
        if self
            .enrichment
            .record_drafter_content(reference, content.clone())
            && let Some(resolver) = self.resolver.get()
        {
            resolver.custom_model_enrichment_changed();
        }
    }

    /// Finds a curated drafter package matching an exact Hugging Face `(repository, commit, path)`
    /// reference so Magnitude-published drafters resolve offline without a Hub round-trip.
    fn curated_drafter_bundle(
        &self,
        reference: &DrafterReference,
    ) -> Option<(ServableModelBundleKey, ModelPackage)> {
        let DrafterReference::HuggingFace { .. } = reference else {
            return None;
        };
        let key = reference_key(reference);
        self.assessor
            .release_catalog()
            .catalog()
            .models
            .iter()
            .find_map(|model| {
                let candidate_ref = catalog_draft_reference(model)?;
                if reference_key(&candidate_ref) != key {
                    return None;
                }
                let ServableModelBundle::SpeculativeDecoding {
                    draft_source: SpeculativeDraftSource::Separate { draft },
                    ..
                } = &model.configuration.bundle
                else {
                    return None;
                };
                Some((
                    servable_model_bundle_key_for_bundle(&model.configuration.bundle),
                    draft.clone(),
                ))
            })
    }

    /// Reads a drafter reference's header to learn its bytes, and remembers them.
    async fn learn_drafter_content(&self, reference: &DrafterReference) -> Option<DrafterContent> {
        let content = match reference {
            DrafterReference::HuggingFace {
                repository,
                commit,
                path,
            } => {
                if let Some((bundle_key, _draft)) = self.curated_drafter_bundle(reference) {
                    if let Some(content) = self.assessor.release_catalog().draft_content(&bundle_key)
                    {
                        content
                    } else {
                        let snapshot = self.snapshot(repository.as_str(), commit).await.ok()?;
                        let file = snapshot_file(&snapshot, Path::new(path)).ok()?;
                        let material = self
                            .hugging_face_drafter(&snapshot, Path::new(path))
                            .await
                            .ok()?;
                        hugging_face_drafter_content(file, &material)
                    }
                } else {
                    let snapshot = self.snapshot(repository.as_str(), commit).await.ok()?;
                    let file = snapshot_file(&snapshot, Path::new(path)).ok()?;
                    let material = self
                        .hugging_face_drafter(&snapshot, Path::new(path))
                        .await
                        .ok()?;
                    hugging_face_drafter_content(file, &material)
                }
            }
            DrafterReference::Local { .. } | DrafterReference::Embedded => return None,
        };
        self.remember_drafter_content(reference, &content);
        Some(content)
    }

    // Assessment ---------------------------------------------------------------------------

    /// Assess exact header material: the engine prepares it, its supported context becomes the
    /// profile, and the result is cached by the material's identity and the method. Its
    /// preparation shares the measured device where that is the host's cores, as the pool's
    /// attempts do ([`super::HostDevice`]): a catalog model's drafter fit is worked out for minutes
    /// after a start, beside the measurement job.
    fn assess<'a>(
        &'a self,
        target: &'a TargetMaterial,
        drafter: Option<&'a DrafterMaterial>,
        method: ModelMethod,
    ) -> BoxFuture<'a, Result<CachedModelAssessment, InventoryError>> {
        self.assess_with_context(target, drafter, method, ContextChoice::Auto)
    }

    fn assess_with_context<'a>(
        &'a self,
        target: &'a TargetMaterial,
        drafter: Option<&'a DrafterMaterial>,
        method: ModelMethod,
        context_choice: ContextChoice,
    ) -> BoxFuture<'a, Result<CachedModelAssessment, InventoryError>> {
        Box::pin(async move {
            let environment = self.assessor.environment();
            self.assess_in_with_context(&environment, target, drafter, method, context_choice)
                .await
        })
    }

    /// Assess exact header material in `environment` at automatic context.
    fn assess_in<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        target: &'a TargetMaterial,
        drafter: Option<&'a DrafterMaterial>,
        method: ModelMethod,
    ) -> BoxFuture<'a, Result<CachedModelAssessment, InventoryError>> {
        self.assess_in_with_context(environment, target, drafter, method, ContextChoice::Auto)
    }

    /// Assess exact header material in `environment` at `context_choice` with
    /// [`AssessmentAdmission::Interactive`].
    fn assess_in_with_context<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        target: &'a TargetMaterial,
        drafter: Option<&'a DrafterMaterial>,
        method: ModelMethod,
        context_choice: ContextChoice,
    ) -> BoxFuture<'a, Result<CachedModelAssessment, InventoryError>> {
        self.assess_in_with_context_admission(
            environment,
            target,
            drafter,
            method,
            context_choice,
            AssessmentAdmission::Interactive,
        )
    }

    fn assess_in_with_context_admission<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        target: &'a TargetMaterial,
        drafter: Option<&'a DrafterMaterial>,
        method: ModelMethod,
        context_choice: ContextChoice,
        admission: AssessmentAdmission<'a>,
    ) -> BoxFuture<'a, Result<CachedModelAssessment, InventoryError>> {
        self.assess_in_with_context_cancellable(
            environment,
            target,
            drafter,
            method,
            context_choice,
            admission,
            None,
            false,
        )
    }

    fn assess_in_with_context_cancellable<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        target: &'a TargetMaterial,
        drafter: Option<&'a DrafterMaterial>,
        method: ModelMethod,
        context_choice: ContextChoice,
        admission: AssessmentAdmission<'a>,
        cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,
        search: bool,
    ) -> BoxFuture<'a, Result<CachedModelAssessment, InventoryError>> {
        Box::pin(async move {
            let is_cancelled = || {
                cancelled
                    .as_ref()
                    .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
            };
            if is_cancelled() {
                return Err(InventoryError::ModelOperation {
                    code: "assessment_cancelled".to_owned(),
                    message: "model assessment cancelled".to_owned(),
                    retryable: true,
                });
            }
            let evidence = assessment_evidence(
                &environment.id,
                &target.identity,
                drafter.map(|drafter| drafter.identity.as_str()),
                &method,
                context_choice,
            );
            if let Some(cached) = self.read_cached_assessment(&evidence).await {
                return Ok(cached);
            }
            // Search checks cache separately from full assessments so their lighter
            // performance samples never replace a full assessment.
            let cache_key = if search {
                format!("{evidence}:search")
            } else {
                evidence.clone()
            };
            if search && let Some(cached) = self.read_cached_assessment(&cache_key).await {
                return Ok(cached);
            }
            // Acquire the host CPU share before the per-evidence gate (matching
            // `ManagedModelAssessments::run_attempt` -> `ModelAssessor::work_gates`).
            // Non-interactive callers (carrying a `BackgroundPermit` from `L0'`) yield to active
            // residency loads/serving inside `DeviceLock::share_for_background_host`; holding
            // `self.gates` across that wait deadlocks an interactive load (`EngineResidency::load`
            // -> `refresh_auto_target_if_measured` -> `settle_model_enrichment`) that holds
            // residency's `DeviceShare` and awaits the same evidence gate.
            let _share = self.host.share(admission).await;
            if is_cancelled() {
                return Err(InventoryError::ModelOperation {
                    code: "assessment_cancelled".to_owned(),
                    message: "model assessment cancelled".to_owned(),
                    retryable: true,
                });
            }
            if let Some(cached) = self.read_cached_assessment(&cache_key).await {
                return Ok(cached);
            }
            let _admitted = self.gates.lock(cache_key.clone()).await;
            if is_cancelled() {
                return Err(InventoryError::ModelOperation {
                    code: "assessment_cancelled".to_owned(),
                    message: "model assessment cancelled".to_owned(),
                    retryable: true,
                });
            }
            if let Some(cached) = self.read_cached_assessment(&cache_key).await {
                return Ok(cached);
            }
            let (prepared, fallback_context) = self
                .prepare_material_cancellable(
                    environment,
                    target,
                    drafter,
                    method,
                    admission,
                    cancelled.as_ref(),
                )
                .await?;
            let context = match prepared.as_ref() {
                PreparedModelAssessment::Planned { facts, .. } => facts.context_limit,
                PreparedModelAssessment::Unsupported { .. } => fallback_context,
            };
            let tiers_override = if search {
                Some(vec![context.min(196_608)])
            } else {
                tiers_for_choice(&prepared, context_choice)?
            };
            let profile = ModelAssessmentProfile {
                profile: ServingProfile {
                    context_length: context,
                },
                performance_context_tokens: if search {
                    vec![context.min(50_000)]
                } else {
                    performance_depths(context)
                },
                context_choice,
            };
            let depths = profile.performance_context_tokens.clone();
            let check_tight_fit = context_choice.is_auto() && !search;
            let finish_environment = Arc::clone(environment);
            let finish_work = move || {
                let mut outcome = finish_model_assessment_at_tiers(
                    &prepared,
                    &finish_environment.setup,
                    tiers_override.as_deref(),
                    &depths,
                    PROFILE_SEQUENCES,
                )?;
                if search
                    && context > SERVED_CONTEXT_FLOOR
                    && matches!(
                        outcome,
                        magnitude_engine::assessment::ModelAssessment::Assessed {
                            execution: ModelExecution::DoesNotFit(_),
                            ..
                        }
                    )
                {
                    outcome = finish_model_assessment_at_tiers(
                        &prepared,
                        &finish_environment.setup,
                        Some(&[SERVED_CONTEXT_FLOOR]),
                        &depths,
                        PROFILE_SEQUENCES,
                    )?;
                }
                let tight_fit = if check_tight_fit
                    && matches!(
                        outcome,
                        magnitude_engine::assessment::ModelAssessment::Assessed {
                            execution: ModelExecution::DoesNotFit(_),
                            ..
                        }
                    ) {
                    assess_tight_fit_context(
                        &prepared,
                        &finish_environment.setup,
                        &depths,
                        PROFILE_SEQUENCES,
                    )?
                } else {
                    None
                };
                Ok::<_, magnitude_engine::assessment::ModelAssessmentError>(Box::new((
                    outcome, tight_fit,
                )))
            };
            let finish_boxed = match cancelled.as_ref() {
                Some(flag) => Box::pin(self.assessor.run_preparation_cancellable_with_admission(
                    admission,
                    flag,
                    finish_work,
                ))
                .await
                .ok_or_else(|| InventoryError::ModelOperation {
                    code: "assessment_cancelled".to_owned(),
                    message: "model assessment cancelled".to_owned(),
                    retryable: true,
                })?
                .map_err(preparation_error)?,
                None => Box::pin(
                    self.assessor
                        .run_preparation_with_admission(admission, finish_work),
                )
                .await
                .map_err(preparation_error)?,
            };
            let (assessed, tight_fit) = *finish_boxed;
            let key = ServableModelBundleKey(format!(
                "candidate_{:x}",
                Sha256::digest(cache_key.as_bytes())
            ));
            let mut cached = if search {
                model_assessment_search(assessed, &key, profile.clone(), environment)?
            } else {
                model_assessment_with_tight_fit(
                    assessed,
                    tight_fit_from_execution(tight_fit),
                    &key,
                    profile.clone(),
                    environment,
                )?
            };
            if let ModelAssessment::DoesNotFit {
                projector: ProjectorVerdict::Bound,
                ref mut fits_without_vision,
                ..
            } = cached.profile
                && let Some(no_vision_target) = target.without_projector()
                && !is_cancelled()
                && let Ok((no_vision_prepared, _)) = self
                    .prepare_material_cancellable(
                        environment,
                        &no_vision_target,
                        drafter,
                        method,
                        admission,
                        cancelled.as_ref(),
                    )
                    .await
            {
                let tiers_override = tiers_for_choice(&no_vision_prepared, context_choice)?;
                let depths = profile.performance_context_tokens.clone();
                let check_env = Arc::clone(environment);
                let check_work = move || {
                    let outcome = finish_model_assessment_at_tiers(
                        &no_vision_prepared,
                        &check_env.setup,
                        tiers_override.as_deref(),
                        &depths,
                        PROFILE_SEQUENCES,
                    )?;
                    Ok::<_, magnitude_engine::assessment::ModelAssessmentError>(matches!(
                        outcome,
                        magnitude_engine::assessment::ModelAssessment::Assessed {
                            execution: ModelExecution::Fits { .. },
                            ..
                        }
                    ))
                };
                let fits = match cancelled.as_ref() {
                    Some(flag) => Box::pin(self.assessor.run_preparation_cancellable_with_admission(
                        admission,
                        flag,
                        check_work,
                    ))
                    .await
                    .and_then(Result::ok)
                    .unwrap_or(false),
                    None => Box::pin(
                        self.assessor
                            .run_preparation_with_admission(admission, check_work),
                    )
                    .await
                    .unwrap_or(false),
                };
                *fits_without_vision = fits;
            }
            let store = Arc::clone(self.models());
            let cached = magnitude_service_utils::blocking::run(move || {
                store.write_model_assessment(&cache_key, &cached);
                cached
            })
            .await;
            Ok(cached)
        })
    }

    async fn prepare_material(
        &self,
        environment: &Arc<super::environment::AssessmentEnvironment>,
        target: &TargetMaterial,
        drafter: Option<&DrafterMaterial>,
        method: ModelMethod,
        admission: AssessmentAdmission<'_>,
    ) -> Result<(Arc<PreparedModelAssessment>, u32), InventoryError> {
        self.prepare_material_cancellable(environment, target, drafter, method, admission, None)
            .await
    }

    async fn prepare_material_cancellable(
        &self,
        environment: &Arc<super::environment::AssessmentEnvironment>,
        target: &TargetMaterial,
        drafter: Option<&DrafterMaterial>,
        method: ModelMethod,
        admission: AssessmentAdmission<'_>,
        cancelled: Option<&Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<(Arc<PreparedModelAssessment>, u32), InventoryError> {
        if let Some(bundle) = bundle_for_assessment(target, drafter, method) {
            let prepared = Box::pin(self.assessor.prepare_bundle_cached_with_admission(
                environment,
                bundle,
                admission,
            ))
            .await
            .map_err(|failure| InventoryError::ModelOperation {
                code: failure.code,
                message: failure.message,
                retryable: failure.retryable,
            })?;
            let fallback_context = match prepared.as_ref() {
                PreparedModelAssessment::Unsupported { .. } => target
                    .package
                    .as_ref()
                    .and_then(|package| package.properties.maximum_context_length)
                    .unwrap_or_default(),
                PreparedModelAssessment::Planned { .. } => 0,
            };
            Ok((prepared, fallback_context))
        } else {
            let (paths, source) = self.candidate_header_source(target, drafter, method)?;
            let setup_environment = Arc::clone(environment);
            let work = move || source.prepare(&paths, &setup_environment.setup.structure);
            let (prepared, fallback_context) = match cancelled {
                Some(flag) => self
                    .assessor
                    .run_preparation_cancellable_with_admission(admission, flag, work)
                    .await
                    .ok_or_else(|| InventoryError::ModelOperation {
                        code: "assessment_cancelled".to_owned(),
                        message: "model preparation cancelled".to_owned(),
                        retryable: true,
                    })??,
                None => {
                    self.assessor
                        .run_preparation_with_admission(admission, work)
                        .await?
                }
            };
            Ok((Arc::new(prepared), fallback_context))
        }
    }

    async fn assess_auto_drafter_rungs(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        model_id: &ModelId,
        target: &DrafterTarget,
        vision_choice: VisionChoice,
    ) -> Result<Option<(SpeculativeMethod, Vec<ContextRungAssessment>)>, InventoryError> {
        let admission = AssessmentAdmission::Interactive;
        // When Auto has a recommended/catalog drafter (built-in or separate),
        // evaluate rungs with it too so the picker can show where the drafter fits.
        if let Some(matched) = self.lineage.variant(model_id)
            && let ServableModelBundle::SpeculativeDecoding { method, .. } =
                &matched.model.configuration.bundle
        {
            let bundle = matched
                .model
                .configuration
                .bundle
                .clone()
                .with_vision(vision_choice);
            let (cat_target, cat_drafter) = Box::pin(self.catalog_bundle_materials(&bundle))
                .await?;
            let (prepared, _) = Box::pin(self.prepare_material(
                environment,
                &cat_target,
                cat_drafter.as_ref(),
                engine_method(method),
                admission,
            ))
            .await?;
            Ok(Box::pin(self.assessor.assess_rungs_prepared(
                prepared,
                Arc::clone(environment),
                admission,
            ))
            .await?
            .map(|(_, rungs)| (method.clone(), rungs)))
        } else if let Ok(list) = Box::pin(self.drafter_list(
            target,
            ContextChoice::Auto,
            None,
            true,
            &InspectionProgress::silent(),
        ))
        .await
            && let Some(best) = list
                .candidates
                .into_iter()
                .find(|candidate| known_to_work(candidate) && is_bound(&candidate.verdict))
            && let Some(method) = best.method.clone()
        {
            let drafter_material = Box::pin(self.candidate_drafter_material(&CandidateDrafter {
                reference: best.reference.clone(),
                method: method.clone(),
            }))
            .await
            .ok()
            .flatten();
            if best.reference == DrafterReference::Embedded || drafter_material.is_some() {
                let (prepared, _) = Box::pin(self.prepare_material(
                    environment,
                    &target.material,
                    drafter_material.as_ref(),
                    engine_method(&method),
                    admission,
                ))
                .await?;
                Ok(Box::pin(self.assessor.assess_rungs_prepared(
                    prepared,
                    Arc::clone(environment),
                    admission,
                ))
                .await?
                .map(|(_, rungs)| (method, rungs)))
            } else {
                Ok(None)
            }
        } else {
            Ok(None)
        }
    }

    /// Evaluate every selectable context rung for a model or Explore/Hugging Face candidate.
    async fn assess_contexts(
        &self,
        request: ContextCandidatesRequest,
    ) -> Result<ContextCandidatesResponse, InventoryError> {
        let environment = self.assessor.environment();
        let admission = AssessmentAdmission::Interactive;
        let (plain_rungs, drafted_rungs) = match request {
            ContextCandidatesRequest::Model { model_id, vision } => {
                let target = Box::pin(self.model_target_with_vision(
                    &model_id,
                    Reach::Local,
                    vision,
                ))
                .await?;
                let effective_vision =
                    vision.unwrap_or_else(|| self.assessor.model_vision_choice(&model_id));
                let configuration = Box::pin(self.local.configuration()).await?;
                let drafter_choice = configuration
                    .drafters
                    .iter()
                    .find(|attachment| attachment.model_id == model_id)
                    .map_or(DrafterChoice::Auto, |attachment| attachment.drafter.clone());
                let (plain_prepared, _) = Box::pin(self.prepare_material(
                    &environment,
                    &target.material,
                    None,
                    ModelMethod::Plain,
                    admission,
                ))
                .await?;
                let plain = Box::pin(self.assessor.assess_rungs_prepared(
                    plain_prepared,
                    Arc::clone(&environment),
                    admission,
                ))
                .await?;
                let drafted = match drafter_choice {
                    DrafterChoice::None => None,
                    DrafterChoice::Auto => {
                        Box::pin(self.assess_auto_drafter_rungs(
                            &environment,
                            &model_id,
                            &target,
                            effective_vision,
                        ))
                        .await?
                    }
                    DrafterChoice::Reference { reference } => {
                        let subject = ModelAssessmentSubject {
                            model_id: model_id.clone(),
                        };
                        if let Ok(config) = self.assessor.configuration_for(&subject)
                            && matches!(
                                config.bundle,
                                ServableModelBundle::SpeculativeDecoding { .. }
                            )
                        {
                            let rungs = Box::pin(self.assessor.assess_rungs_for_bundle(
                                config.bundle.with_vision(effective_vision),
                                admission,
                            ))
                            .await?;
                            // Explicit pinned drafter: all rungs evaluate with that drafter.
                            return build_context_candidates_response(rungs, None);
                        }
                        let _ = reference;
                        None
                    }
                };
                (plain, drafted)
            }
            ContextCandidatesRequest::Candidate { candidate } => {
                let target = Box::pin(self.candidate_target(&candidate)).await?;
                let (drafter, method) = match &candidate.drafter {
                    Some(drafter) => (
                        Box::pin(self.candidate_drafter_material(drafter)).await?,
                        engine_method(&drafter.method),
                    ),
                    None => (None, ModelMethod::Plain),
                };
                let (prepared, _) = Box::pin(self.prepare_material(
                    &environment,
                    &target.material,
                    drafter.as_ref(),
                    method,
                    admission,
                ))
                .await?;
                let rungs = Box::pin(self.assessor.assess_rungs_prepared(
                    prepared,
                    Arc::clone(&environment),
                    admission,
                ))
                .await?;
                (rungs, None)
            }
        };
        build_context_candidates_response(plain_rungs, drafted_rungs)
    }

    async fn read_cached_assessment(&self, evidence: &str) -> Option<CachedModelAssessment> {
        let store = Arc::clone(self.models());
        let evidence = evidence.to_owned();
        magnitude_service_utils::blocking::run(move || store.read_model_assessment(&evidence)).await
    }

    fn candidate_header_source(
        &self,
        target: &TargetMaterial,
        drafter: Option<&DrafterMaterial>,
        method: ModelMethod,
    ) -> Result<(ModelPackagePaths, CandidateHeaderSource), InventoryError> {
        let target_release = match &target.package {
            Some(target_pkg) => self.assessor.release_catalog().bundle_headers(
                &ServableModelBundle::Standalone {
                    package: target_pkg.clone(),
                    vision: VisionChoice::Auto,
                },
            )?,
            None => None,
        };
        if drafter.is_none()
            && let Some(headers) = target_release
        {
            let paths = ModelPackagePaths {
                target_shards: headers.target_shards().to_vec(),
                projector: target
                    .projector
                    .as_ref()
                    .and_then(|_| headers.projector().map(PathBuf::from)),
                draft: None,
                method,
            };
            return Ok((paths, CandidateHeaderSource::Release(headers)));
        }
        let paths = ModelPackagePaths {
            target_shards: target.target_shards.clone(),
            projector: target.projector.clone(),
            draft: drafter.map(|drafter| drafter.path.clone()),
            method,
        };
        let known = target
            .headers
            .iter()
            .chain(drafter.iter().flat_map(|drafter| &drafter.headers))
            .map(|(path, digest)| (path.clone(), digest.clone()))
            .collect::<BTreeMap<_, _>>();
        let known_sizes = target
            .known_sizes
            .iter()
            .chain(drafter.iter().flat_map(|drafter| &drafter.known_sizes))
            .map(|(path, size)| (path.clone(), *size))
            .collect::<BTreeMap<_, _>>();
        let mut releases = Vec::new();
        if let Some(headers) = target_release {
            releases.push(headers);
        }
        if let Some(headers) = drafter.and_then(|drafter| drafter.release.clone()) {
            releases.push(headers);
        }
        let source = if known.is_empty() && known_sizes.is_empty() && releases.is_empty() {
            CandidateHeaderSource::Files
        } else {
            CandidateHeaderSource::Stored {
                store: Arc::clone(self.models()),
                known,
                known_sizes,
                releases,
            }
        };
        Ok((paths, source))
    }

    /// The assessment cached in this service's environment, while it is current there.
    async fn cached_assessment(
        &self,
        target: &str,
        drafter: Option<&str>,
        method: &ModelMethod,
    ) -> Option<CachedModelAssessment> {
        let environment = self.assessor.environment();
        let evidence = assessment_evidence(
            &environment.id,
            target,
            drafter,
            method,
            ContextChoice::Auto,
        );
        self.read_cached_assessment(&evidence).await
    }

    /// The identity `hugging_face_target` would give a version's material, from cached header
    /// digests alone, or `None` when a header was never fetched.
    async fn cached_hugging_face_identity(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        group: &GgufGroup,
        projector: Option<&Path>,
    ) -> Option<String> {
        let store = Arc::clone(self.models());
        let snapshot = snapshot.clone();
        let group = group.clone();
        let projector = projector.map(Path::to_path_buf);
        magnitude_service_utils::blocking::run(move || {
            cached_hugging_face_identity_in_store(&store, &snapshot, &group, projector.as_deref())
        })
        .await
    }

    // Material -------------------------------------------------------------------------------

    async fn snapshot(
        &self,
        repository: &str,
        revision: &str,
    ) -> Result<HuggingFaceRepositorySnapshot, InventoryError> {
        let request = HuggingFaceRepositoryRequest {
            repository: repository.to_owned(),
            revision: revision.to_owned(),
        };
        if is_commit(revision) {
            magnitude_service_models::pinned_hugging_face_repository(self.models(), request).await
        } else {
            refresh_hugging_face_repository(self.models(), request).await
        }
    }

    async fn hugging_face_target(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        shards: Vec<PathBuf>,
        projector: Option<&Path>,
    ) -> Result<TargetMaterial, InventoryError> {
        let source = ModelPreviewSource {
            repository: snapshot.repository.clone(),
            revision: snapshot.commit.clone(),
            shards,
            additional_components: projector
                .map(|projector| ModelPreviewComponentSource {
                    path: projector.to_path_buf(),
                    role: ModelPreviewComponentRole::Projector,
                })
                .into_iter()
                .collect(),
        };
        let prepared = self
            .models()
            .prepare_preview_headers_from_repository_snapshot(&source, snapshot)
            .await?;
        let identity = header_identity(
            prepared
                .target_shards
                .iter()
                .chain(prepared.projector.iter())
                .map(|header| (path_string(&header.path), header.digest.clone())),
        );
        let mut headers = BTreeMap::new();
        let mut known_sizes = BTreeMap::new();
        let mut target_shards = Vec::with_capacity(prepared.target_shards.len());
        for shard in prepared.target_shards {
            let virtual_path = virtual_hf_path(&prepared.repository, &prepared.commit, &shard.path);
            headers.insert(virtual_path.clone(), shard.digest);
            known_sizes.insert(virtual_path.clone(), shard.size_bytes);
            target_shards.push(virtual_path);
        }
        let projector = prepared.projector.map(|proj| {
            let virtual_path = virtual_hf_path(&prepared.repository, &prepared.commit, &proj.path);
            headers.insert(virtual_path.clone(), proj.digest);
            known_sizes.insert(virtual_path.clone(), proj.size_bytes);
            virtual_path
        });
        Ok(TargetMaterial {
            target_shards,
            projector,
            identity,
            headers,
            known_sizes,
            package: None,
            _guards: Vec::new(),
        })
    }

    async fn hugging_face_drafter(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        path: &Path,
    ) -> Result<DrafterMaterial, InventoryError> {
        let source = ModelPreviewSource {
            repository: snapshot.repository.clone(),
            revision: snapshot.commit.clone(),
            shards: vec![path.to_path_buf()],
            additional_components: Vec::new(),
        };
        let prepared = self
            .models()
            .prepare_preview_headers_from_repository_snapshot(&source, snapshot)
            .await?;
        let header = prepared
            .target_shards
            .into_iter()
            .next()
            .ok_or_else(|| InventoryError::NotReady("drafter has no runnable weights".to_owned()))?;
        let virtual_path = virtual_hf_path(&prepared.repository, &prepared.commit, &header.path);
        let identity = header.digest.clone();
        Ok(DrafterMaterial {
            headers: BTreeMap::from([(virtual_path.clone(), header.digest)]),
            known_sizes: BTreeMap::from([(virtual_path.clone(), header.size_bytes)]),
            path: virtual_path,
            identity,
            release: None,
            package: None,
            _guards: Vec::new(),
        })
    }

    /// Local material, identified by header digests from the identity cache: an unchanged file is
    /// never read again, and the engine reads its header from the header cache.
    fn local_target(
        &self,
        target_shards: Vec<PathBuf>,
        projector: Option<PathBuf>,
    ) -> Result<TargetMaterial, InventoryError> {
        local_target_in_store(self.models(), target_shards, projector)
    }

    fn local_drafter(&self, path: PathBuf) -> Result<DrafterMaterial, InventoryError> {
        let identity = self.models().local_gguf(&path)?.inspection.header_digest;
        Ok(DrafterMaterial {
            headers: BTreeMap::from([(path.clone(), identity.clone())]),
            known_sizes: BTreeMap::new(),
            identity,
            path,
            release: None,
            package: None,
            _guards: Vec::new(),
        })
    }

    /// The repositories a GGUF names as its base models: from its cached header when the header
    /// cache holds it, else from its file's cached facts.
    fn header_lineage(&self, path: &Path, known: &BTreeMap<PathBuf, String>) -> BTreeSet<String> {
        let base_models = known
            .get(path)
            .and_then(|digest| {
                self.read_cached(digest, |directory| {
                    Some(magnitude_service_models::gguf::base_models(directory))
                })
            })
            .unwrap_or_else(|| {
                self.models()
                    .local_gguf(path)
                    .map(|gguf| gguf.inspection.base_models)
                    .unwrap_or_default()
            });
        base_model_repositories(&base_models)
    }

    /// `read` of the directory of the GGUF header with this digest, its tensors of types the
    /// engine doesn't know left out, when the header cache holds it: read from its skeleton as
    /// assessment reads it ([`StoredHeaders::read`]), so a payload that fails to read discards
    /// the entry and the header counts as not cached.
    fn read_cached<T>(&self, digest: &str, read: impl Fn(&Directory) -> Option<T>) -> Option<T> {
        read_cached_in_store(self.models(), digest, read)
    }

    /// A bundle's target (and projector) as material, resolved and identified by its exact
    /// package.
    fn target_material(
        &self,
        bundle: ServableModelBundle,
    ) -> BoxFuture<'_, Result<TargetMaterial, InventoryError>> {
        Box::pin(async move {
            let resolved = self.assessor.resolve_material(bundle).await?;
            let (target_shards, projector) = resolved_paths(&resolved.target_model)?;
            let target_package = bundle_target(&resolved.bundle).clone();
            let identity = format!("package:{}", target_package.id.0);
            Ok(TargetMaterial {
                target_shards,
                projector,
                identity,
                headers: BTreeMap::new(),
                known_sizes: BTreeMap::new(),
                package: Some(target_package),
                _guards: vec![Arc::new(resolved)],
            })
        })
    }

    /// Target and separate-draft header material for a catalog bundle, resolved in one lookup from
    /// the in-memory release headers when present or `ModelAssessor::resolve_material` otherwise.
    fn catalog_bundle_materials<'a>(
        &'a self,
        bundle: &'a ServableModelBundle,
    ) -> BoxFuture<'a, Result<(TargetMaterial, Option<DrafterMaterial>), InventoryError>> {
        Box::pin(async move {
            let target_package = bundle_target(bundle).clone();
            let separate_draft = match bundle {
                ServableModelBundle::SpeculativeDecoding {
                    draft_source: SpeculativeDraftSource::Separate { draft },
                    ..
                } => Some(draft.clone()),
                _ => None,
            };
            if let Some(headers) = self.assessor.release_catalog().bundle_headers(bundle)? {
                let target = TargetMaterial {
                    target_shards: headers.target_shards().to_vec(),
                    projector: headers.projector().map(PathBuf::from),
                    identity: format!("package:{}", target_package.id.0),
                    headers: BTreeMap::new(),
                    known_sizes: BTreeMap::new(),
                    package: Some(target_package),
                    _guards: Vec::new(),
                }
                .with_vision(bundle.vision());
                let drafter = match separate_draft {
                    Some(draft) => {
                        let path = headers
                            .draft()
                            .ok_or_else(|| {
                                InventoryError::Integrity(
                                    "catalog speculative bundle has no draft header".to_owned(),
                                )
                            })?
                            .to_path_buf();
                        let draft_headers = headers.into_draft_only();
                        Some(DrafterMaterial {
                            path,
                            identity: format!("package:{}", draft.id.0),
                            headers: BTreeMap::new(),
                            known_sizes: BTreeMap::new(),
                            release: draft_headers,
                            package: Some(draft),
                            _guards: Vec::new(),
                        })
                    }
                    None => None,
                };
                return Ok((target, drafter));
            }
            let resolved = self.assessor.resolve_material(bundle.clone()).await?;
            let (target_shards, projector) = resolved_paths(&resolved.target_model)?;
            let draft_path = separate_draft
                .as_ref()
                .map(|_| draft_weight_path(resolved.draft_model.as_ref()))
                .transpose()?;
            let guard: Guard = Arc::new(resolved);
            let target = TargetMaterial {
                target_shards,
                projector,
                identity: format!("package:{}", target_package.id.0),
                headers: BTreeMap::new(),
                known_sizes: BTreeMap::new(),
                package: Some(target_package),
                _guards: vec![Arc::clone(&guard)],
            }
            .with_vision(bundle.vision());
            let drafter = separate_draft
                .zip(draft_path)
                .map(|(draft, path)| DrafterMaterial {
                    path,
                    identity: format!("package:{}", draft.id.0),
                    headers: BTreeMap::new(),
                    known_sizes: BTreeMap::new(),
                    release: None,
                    package: Some(draft),
                    _guards: vec![guard],
                });
            Ok((target, drafter))
        })
    }

    /// A bundle's separate draft as material, resolved from in-memory release headers when
    /// available (without materializing temporary sparse files on disk) or via
    /// `ModelAssessor::resolve_material` otherwise; none when the bundle has no separate draft.
    fn drafter_material(
        &self,
        bundle: ServableModelBundle,
    ) -> BoxFuture<'_, Result<Option<DrafterMaterial>, InventoryError>> {
        Box::pin(async move {
            let ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { draft },
                ..
            } = &bundle
            else {
                return Ok(None);
            };
            if let Some(headers) = self.assessor.release_catalog().bundle_headers(&bundle)? {
                let path = headers
                    .draft()
                    .ok_or_else(|| {
                        InventoryError::Integrity(
                            "catalog speculative bundle has no draft header".to_owned(),
                        )
                    })?
                    .to_path_buf();
                let draft_headers = headers.into_draft_only();
                return Ok(Some(DrafterMaterial {
                    path,
                    identity: format!("package:{}", draft.id.0),
                    headers: BTreeMap::new(),
                    known_sizes: BTreeMap::new(),
                    release: draft_headers,
                    package: Some(draft.clone()),
                    _guards: Vec::new(),
                }));
            }
            let resolved = self.assessor.resolve_material(bundle).await?;
            let ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { draft },
                ..
            } = &resolved.bundle
            else {
                return Ok(None);
            };
            let draft_package = draft.clone();
            let identity = format!("package:{}", draft_package.id.0);
            let path = draft_weight_path(resolved.draft_model.as_ref())?;
            Ok(Some(DrafterMaterial {
                path,
                identity,
                headers: BTreeMap::new(),
                known_sizes: BTreeMap::new(),
                release: None,
                package: Some(draft_package),
                _guards: vec![Arc::new(resolved)],
            }))
        })
    }

    // Classification -------------------------------------------------------------------------

    /// Every complete GGUF of a snapshot, classified from its header. Classifications are cached
    /// by header, so only files never seen before are read: one whole header first, whose large
    /// metadata entries (the tokenizer) the others then share (see the store's
    /// `hugging_face_gguf_header`), read concurrently.
    /// Resolve a repository snapshot's GGUF files into complete groups using GGUF split header
    /// metadata when any stem-matched split set is incomplete (e.g. a shared Engram shard).
    async fn resolve_hugging_face_groups(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
    ) -> Result<Vec<GgufGroup>, InventoryError> {
        let files = snapshot
            .gguf_files
            .iter()
            .map(|file| CandidateGguf {
                path: file.path.clone(),
                size_bytes: file.size_bytes,
            })
            .collect::<Vec<_>>();
        let partitioned = magnitude_service_models::candidate_files::partition_ggufs(&files);
        if partitioned.incomplete_splits.is_empty() {
            return Ok(magnitude_service_models::candidate_files::resolve_split_groups(
                partitioned,
                &BTreeMap::new(),
            ));
        }
        Box::pin(self.complete_hugging_face_groups(snapshot, partitioned)).await
    }

    async fn complete_hugging_face_groups(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        partitioned: magnitude_service_models::candidate_files::PartitionedGgufs,
    ) -> Result<Vec<GgufGroup>, InventoryError> {
        let mut to_inspect = Vec::new();
        for incomplete in &partitioned.incomplete_splits {
            if let Some(probe) = incomplete.probe_shard() {
                to_inspect.push(probe.path.clone());
            }
        }
        for file in &partitioned.unstemmed {
            to_inspect.push(file.path.clone());
        }
        let fetched = futures_util::stream::iter(to_inspect)
            .map(|path| async move {
                let Ok(file) = snapshot_file(snapshot, &path) else {
                    return Ok::<_, InventoryError>((path, None));
                };
                let header = self
                    .models()
                    .hugging_face_gguf_header(&snapshot.repository, &snapshot.commit, file, &[])
                    .await?;
                let split = magnitude_service_models::gguf::known_tensors(
                    magnitude_artifacts::gguf::read_header(header.bytes),
                )
                .ok()
                .and_then(|directory| {
                    magnitude_service_models::candidate_files::SplitMetadata::of(&directory)
                });
                Ok((path, split))
            })
            .buffer_unordered(6)
            .collect::<Vec<_>>()
            .await;
        let mut headers = BTreeMap::new();
        for item in fetched {
            let (path, split) = item?;
            headers.insert(path, split);
        }
        Ok(magnitude_service_models::candidate_files::resolve_split_groups(
            partitioned,
            &headers,
        ))
    }

    async fn classify_hugging_face(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        progress: &InspectionProgress,
    ) -> Result<Vec<ClassifiedGroup>, InventoryError> {
        let groups = Box::pin(self.resolve_hugging_face_groups(snapshot)).await?;
        // Until their headers are read, the rows are the files that may be versions, named by
        // their files; a name only orders and labels them here, and headers decide every role.
        progress.reading_headers(
            groups
                .iter()
                .filter(|group| !is_projector_name(&group.primary().path))
                .map(|group| (version_label(&group.primary().path, None), group.size_bytes()))
                .collect(),
            0,
            groups.len(),
        );
        let store = Arc::clone(self.models());
        let architectures = self.architectures.clone();
        let snapshot_for_cache = snapshot.clone();
        let (mut classified, mut uncached, mut reference) =
            magnitude_service_utils::blocking::run(move || {
                let mut cached = Vec::new();
                let mut uncached = Vec::new();
                for group in groups {
                    let file = snapshot_file(&snapshot_for_cache, &group.primary().path)?;
                    match store.cached_hugging_face_classification(
                        &snapshot_for_cache.repository,
                        &snapshot_for_cache.commit,
                        file,
                        &architectures,
                    ) {
                        Some((digest, classification)) => {
                            cached.push(classified_group(group, digest, classification));
                        }
                        None => uncached.push(group),
                    }
                }
                let reference = if uncached.is_empty() {
                    None
                } else {
                    cached
                        .iter()
                        .map(|classified| &classified.group)
                        .max_by_key(|group| {
                            (!is_projector_name(&group.primary().path), group.size_bytes())
                        })
                        .and_then(|group| {
                            let file =
                                snapshot_file(&snapshot_for_cache, &group.primary().path).ok()?;
                            store.hugging_face_reference_header(
                                &snapshot_for_cache.repository,
                                &snapshot_for_cache.commit,
                                file,
                            )
                        })
                };
                Ok::<_, InventoryError>((cached, uncached, reference))
            })
            .await?;
        for _ in 0..classified.len() {
            progress.header_read();
        }
        if uncached.is_empty() {
            return Ok(classified);
        }
        // Read one header whole to lend its tokenizer to the others: an already cached one, or
        // the largest file's, the likeliest to be a complete model carrying the tokenizer (a
        // projector, an imatrix or a drafter may carry none). Names only order the requests;
        // headers decide every role. A probe whose header holds nothing to share (an imatrix)
        // or can't be read at all leaves the next largest file to be read whole.
        let probe_order =
            |group: &GgufGroup| (!is_projector_name(&group.primary().path), group.size_bytes());
        while reference.is_none() && !uncached.is_empty() {
            let probe = uncached
                .iter()
                .enumerate()
                .max_by_key(|(_, group)| probe_order(group))
                .map_or(0, |(index, _)| index);
            let probe = uncached.remove(probe);
            let probe_file = snapshot_file(snapshot, &probe.primary().path)?.clone();
            classified.push(
                self.classify_hugging_face_group(snapshot, probe, &[])
                    .await?,
            );
            progress.header_read();
            let store = Arc::clone(self.models());
            let repository = snapshot.repository.clone();
            let commit = snapshot.commit.clone();
            reference = magnitude_service_utils::blocking::run(move || {
                store.hugging_face_reference_header(&repository, &commit, &probe_file)
            })
            .await;
        }
        let references = reference.as_deref().into_iter().collect::<Vec<_>>();
        let rest = futures_util::stream::iter(
            uncached.into_iter().map(|group| async {
                let classified = self
                    .classify_hugging_face_group(snapshot, group, &references)
                    .await;
                progress.header_read();
                classified
            }),
        )
        .buffered(HEADER_CONCURRENCY)
        .collect::<Vec<_>>()
        .await;
        for group in rest {
            classified.push(group?);
        }
        let order = snapshot
            .gguf_files
            .iter()
            .enumerate()
            .map(|(index, file)| (file.path.clone(), index))
            .collect::<BTreeMap<_, _>>();
        classified.sort_by_key(|group| order.get(&group.group.primary().path).copied());
        Ok(classified)
    }

    async fn classify_hugging_face_group(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        group: GgufGroup,
        references: &[&[u8]],
    ) -> Result<ClassifiedGroup, InventoryError> {
        let file = snapshot_file(snapshot, &group.primary().path)?;
        match self
            .models()
            .classify_hugging_face_gguf(
                &snapshot.repository,
                &snapshot.commit,
                file,
                &self.architectures,
                references,
            )
            .await
        {
            Ok((header_digest, classification)) => {
                Ok(classified_group(group, header_digest, classification))
            }
            Err(InventoryError::Integrity(detail)) => Ok(unreadable_group(group, detail)),
            Err(error) => Err(error),
        }
    }

    /// A version's verdict, when its header is readable and its architecture is one the engine
    /// runs; an invalid header is `Unreadable`. A failure to read its material leaves the version
    /// without a verdict rather than failing the inspection.
    async fn version_assessment(
        &self,
        group: &ClassifiedGroup,
        identity: Option<String>,
        material: impl std::future::Future<Output = Result<TargetMaterial, InventoryError>>,
    ) -> Option<CachedModelAssessment> {
        self.version_assessment_cancellable(group, identity, material, false, None, false)
            .await
    }

    async fn version_assessment_cancellable(
        &self,
        group: &ClassifiedGroup,
        identity: Option<String>,
        material: impl std::future::Future<Output = Result<TargetMaterial, InventoryError>>,
        background: bool,
        cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,
        search: bool,
    ) -> Option<CachedModelAssessment> {
        let is_cancelled = || {
            cancelled
                .as_ref()
                .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
        };
        if is_cancelled() {
            return None;
        }
        if let Some(detail) = &group.unreadable {
            return Some(super::assessor::unreadable_assessment(detail.clone()));
        }
        // Every readable version gets the engine's plain verdict, an architecture it doesn't
        // recognize included, so its reasons are the engine's own. Its drafter (built-in heads
        // among them) is composed only for the recommended version; see `compose_recommended`.
        if let Some(identity) = identity
            && let Some(cached) = self
                .cached_assessment(&identity, None, &ModelMethod::Plain)
                .await
        {
            return Some(cached);
        }
        let material = material
            .await
            .map_err(|error| tracing::warn!(%error, "candidate version material is unavailable"))
            .ok()?;
        if is_cancelled() {
            return None;
        }
        let background_permit = if background {
            let permit = self
                .assessor
                .acquire_background_permit(BackgroundPriority::IdleDrip)
                .await;
            if is_cancelled() {
                return None;
            }
            Some(permit)
        } else {
            None
        };
        let admission = match background_permit.as_ref() {
            Some(permit) => AssessmentAdmission::Background(permit),
            None => AssessmentAdmission::Interactive,
        };
        let environment = self.assessor.environment();
        self.assess_in_with_context_cancellable(
            &environment,
            &material,
            None,
            ModelMethod::Plain,
            ContextChoice::Auto,
            admission,
            cancelled,
            search,
        )
        .await
        .map_err(|error| tracing::warn!(%error, "candidate version assessment failed"))
        .ok()
    }

    /// A version's verdict is the one adding it gives the installed model: its target and
    /// projector with the drafter preselected for it (see `enumerate_drafters`). An unsupported
    /// version keeps its own verdict, and so does one whose drafters can't be worked out.
    ///
    /// Resolves the preselected drafter once from the recommended version and composes it across
    /// every fitting version sharing the same model fingerprint so all quants in a repository
    /// compare like-for-like (drafter-boosted speeds side by side instead of only the recommended
    /// quant carrying the drafter). Versions whose composed assessment fails or no longer fits
    /// retain their plain verdict.
    async fn compose_recommended(
        &self,
        source: &CandidateSource,
        targets: &[&ClassifiedGroup],
        assessments: Vec<Option<CachedModelAssessment>>,
        projector: Option<CandidateFile>,
        progress: &InspectionProgress,
    ) -> Vec<ComposedVersion> {
        let recommended = recommended_version(
            targets
                .iter()
                .zip(&assessments)
                .map(|(group, assessment)| (*group, assessment.as_ref())),
        );
        let mut composed = assessments
            .into_iter()
            .map(|assessment| ComposedVersion { assessment, drafter: None })
            .collect::<Vec<_>>();
        let Some(seed_index) = recommended else {
            return composed;
        };
        let seed_fingerprint = composed[seed_index]
            .assessment
            .as_ref()
            .and_then(|assessment| assessment.fingerprint.clone());
        let seed_unsupported = composed[seed_index]
            .assessment
            .as_ref()
            .is_none_or(|assessment| matches!(assessment.profile, ModelAssessment::Unsupported { .. }));
        if seed_unsupported {
            return composed;
        }
        progress.checking_drafters(seed_index);
        let seed_candidate = version_candidate(source, targets[seed_index], projector.clone());
        let resolved = match self.resolve_preselected_drafter(&seed_candidate, progress).await {
            Ok(resolved) => resolved,
            Err(error) => {
                tracing::warn!(%error, "the preselected drafter of a candidate version is unavailable");
                return composed;
            }
        };
        let Some((chosen, drafter_material, engine)) = resolved else {
            return composed;
        };
        let eligible = composed
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| {
                let assessment = entry.assessment.as_ref()?;
                if !matches!(assessment.profile, ModelAssessment::Fits { .. }) {
                    return None;
                }
                if index != seed_index
                    && (seed_fingerprint.is_none() || assessment.fingerprint != seed_fingerprint)
                {
                    return None;
                }
                Some(index)
            })
            .collect::<Vec<_>>();
        let environment = self.assessor.environment();
        let drafter_ref = drafter_material.as_ref();
        let eligible_plain = eligible
            .into_iter()
            .filter_map(|index| {
                let plain = composed[index].assessment.as_ref()?.profile.clone();
                Some((index, plain))
            })
            .collect::<Vec<_>>();
        let results = futures_util::stream::iter(eligible_plain.into_iter().map(|(index, plain)| {
            let candidate = version_candidate(source, targets[index], projector.clone());
            let environment = &environment;
            async move {
                let target = match self.candidate_target(&candidate).await {
                    Ok(target) => target,
                    Err(error) => {
                        tracing::warn!(%error, index, "failed to load candidate target for drafter composition");
                        return (index, None);
                    }
                };
                match self.assess_in(environment, &target.material, drafter_ref, engine).await {
                    Ok(assessed) if drafter_admission(&plain, &assessed.profile).is_ok() => {
                        (index, Some(assessed))
                    }
                    Ok(_) => (index, None),
                    Err(error) => {
                        tracing::warn!(%error, index, "composed drafter assessment failed for candidate version");
                        (index, None)
                    }
                }
            }
        }))
        .buffer_unordered(super::background_assessment_concurrency())
        .collect::<Vec<_>>()
        .await;
        for (index, assessed) in results {
            if let Some(assessed) = assessed {
                composed[index] = ComposedVersion {
                    assessment: Some(assessed),
                    drafter: Some(chosen.clone()),
                };
            }
        }
        composed
    }

    /// Resolve the preselected drafter for `candidate`, returning its metadata, resolved
    /// `DrafterMaterial` (or `None` for embedded MTP heads), and the engine `ModelMethod` to
    /// assess with. Returns `Ok(None)` when no drafter is preselected or the preselected drafter
    /// has no known method (the plain verdict stands).
    async fn resolve_preselected_drafter(
        &self,
        candidate: &ModelCandidate,
        progress: &InspectionProgress,
    ) -> Result<Option<(DrafterCandidate, Option<DrafterMaterial>, ModelMethod)>, InventoryError> {
        let target = self.candidate_target(candidate).await?;
        let drafters = self
            .drafter_list(&target, candidate.context, None, true, progress)
            .await?;
        let Some(chosen) = recommended(drafters.candidates) else {
            return Ok(None);
        };
        let Some(method) = chosen.method.clone() else {
            return Ok(None);
        };
        let engine = match &chosen.reference {
            DrafterReference::Embedded => {
                return Ok(Some((chosen, None, ModelMethod::Auto)));
            }
            DrafterReference::HuggingFace { .. } if chosen.category == DrafterCategory::CuratedDrafter => {
                engine_method(&method)
            }
            DrafterReference::HuggingFace { .. } | DrafterReference::Local { .. } => {
                ModelMethod::Auto
            }
        };
        let drafter = self
            .candidate_drafter_material(&CandidateDrafter {
                reference: chosen.reference.clone(),
                method,
            })
            .await?;
        Ok(Some((chosen, drafter, engine)))
    }

    /// A local folder's GGUFs, found and classified off the async runtime: reading headers is
    /// file I/O and hashing.
    async fn scan_local(
        &self,
        root: &Path,
        depth: usize,
    ) -> (Vec<CandidateGguf>, Vec<ClassifiedGroup>) {
        let root = root.to_path_buf();
        let architectures = self.architectures.clone();
        let store = Arc::clone(self.models());
        magnitude_service_utils::blocking::run(move || {
            let files = scan_ggufs(&root, depth);
            let classified = classify_local(&store, &root, &files, &architectures);
            (files, classified)
        })
        .await
    }

    /// The version a repository's inspection would recommend, assessing only what that choice
    /// needs. The recommended version is the largest that fits, served at a working context, that
    /// keeps up (`recommended_version`). Results are cached persistently on disk per
    /// `(environment, repository, commit)` so repeat launches need zero Hub header downloads.
    /// Versions are assessed largest first in small batches, stopping early once a Resident
    /// winner settles, pruning intermediate quants that cannot fit Resident once a fast Streamed
    /// winner settles on discrete GPUs, probing the smallest quant immediately when the largest
    /// quants do not fit, and capping total versions evaluated per repository.
    async fn search_recommendation(
        &self,
        repository: &HuggingFaceRepositoryId,
        commit: &str,
        background: bool,
    ) -> Result<SearchRecommendation, InventoryError> {
        let environment = self.assessor.environment();
        let cache_key = search_recommendation_cache_key(&environment.id, repository, commit);
        {
            let store = Arc::clone(self.models());
            let key = cache_key.clone();
            if let Some(cached) =
                magnitude_service_utils::blocking::run(move || store.read_search_recommendation(&key))
                    .await
            {
                tracing::debug!(
                    repository = %repository.as_str(),
                    commit,
                    "search recommendation disk cache hit"
                );
                return Ok(cached);
            }
        }
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _cancel_on_drop = CancelOnDrop(Arc::clone(&cancelled));
        let discrete_vram_ceiling = discrete_vram_ceiling_bytes(&environment);
        let started = std::time::Instant::now();
        let snapshot = self.snapshot(repository.as_str(), commit).await?;
        let snapshot_ms = started.elapsed().as_millis();
        let groups = self.resolve_hugging_face_groups(&snapshot).await?;
        // The projector a download brings along, by name: the smallest, as inspection's choice is.
        let projector_bytes = groups
            .iter()
            .filter(|group| is_projector_name(&group.primary().path))
            .map(GgufGroup::size_bytes)
            .min()
            .unwrap_or(0);
        let mut order = groups
            .into_iter()
            .filter(|group| !is_projector_name(&group.primary().path))
            .collect::<Vec<_>>();
        // Quantized versions first (largest first), then full precision (largest first):
        // `recommended_version` prefers any fitting quant over BF16/F16/F32, so assessing quants
        // first settles in the opening batch instead of spending it on unquantized files.
        order.sort_by_key(|group| {
            (
                full_precision_name(&group.primary().path),
                std::cmp::Reverse(group.size_bytes()),
            )
        });
        let mut remaining: std::collections::VecDeque<GgufGroup> = order.into();
        let mut reference: Option<Vec<u8>> = {
            let store = Arc::clone(self.models());
            let repository = snapshot.repository.clone();
            let commit = snapshot.commit.clone();
            let files = snapshot.gguf_files.clone();
            magnitude_service_utils::blocking::run(move || {
                files.iter().find_map(|file| {
                    store.hugging_face_reference_header(&repository, &commit, file)
                })
            })
            .await
        };
        let mut assessed: Vec<(ClassifiedGroup, Option<CachedModelAssessment>)> = Vec::new();
        let mut probed_smallest = false;
        while !remaining.is_empty() {
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                return Ok(SearchRecommendation::Unknown);
            }
            if !assessed.is_empty() && started.elapsed() >= SEARCH_RECOMMENDATION_SOFT_BUDGET {
                break;
            }
            let budget = MAX_SEARCH_RECOMMENDATION_VERSIONS.saturating_sub(assessed.len());
            if budget == 0 {
                break;
            }
            let batch_len = SEARCH_RECOMMENDATION_BATCH.min(budget).min(remaining.len());
            let batch: Vec<GgufGroup> = remaining.drain(..batch_len).collect();
            let references = reference.as_deref().into_iter().collect::<Vec<_>>();
            let snapshot_ref = &snapshot;
            let checks = batch.into_iter().map(|group| {
                let references = &references;
                let cancelled = Arc::clone(&cancelled);
                async move {
                    if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                        return None;
                    }
                    let read = std::time::Instant::now();
                    let classified = self
                        .classify_hugging_face_group(snapshot_ref, group, references)
                        .await
                        .ok()?;
                    let read_ms = read.elapsed().as_millis();
                    if !matches!(classified.role, CandidateFileRole::Target { .. }) {
                        return None;
                    }
                    if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                        return None;
                    }
                    let assess = std::time::Instant::now();
                    let shard_paths = classified
                        .group
                        .files
                        .iter()
                        .map(|file| file.path.clone())
                        .collect::<Vec<_>>();
                    let identity = self
                        .cached_hugging_face_identity(snapshot_ref, &classified.group, None)
                        .await;
                    let assessment = self
                        .version_assessment_cancellable(
                            &classified,
                            identity,
                            self.hugging_face_target(snapshot_ref, shard_paths, None),
                            background,
                            Some(cancelled),
                            true,
                        )
                        .await;
                    tracing::debug!(
                        repository = %snapshot_ref.repository,
                        version = %classified.group.primary().path.display(),
                        read_ms,
                        assess_ms = assess.elapsed().as_millis(),
                        "search recommendation version"
                    );
                    Some((classified, assessment))
                }
            });
            assessed.extend(futures_util::future::join_all(checks).await.into_iter().flatten());
            if reference.is_none()
                && let Some(first_file) = assessed
                    .iter()
                    .find_map(|(group, _)| snapshot_file(&snapshot, &group.group.primary().path).ok().cloned())
            {
                let store = Arc::clone(self.models());
                let repository = snapshot.repository.clone();
                let commit = snapshot.commit.clone();
                reference = magnitude_service_utils::blocking::run(move || {
                    store.hugging_face_reference_header(&repository, &commit, &first_file)
                })
                .await;
            }
            if matches!(
                prune_search_recommendation_queue(
                    &assessed,
                    &mut remaining,
                    &mut probed_smallest,
                    discrete_vram_ceiling,
                ),
                SearchProgress::Done
            ) {
                break;
            }
        }
        tracing::debug!(
            repository = %snapshot.repository,
            snapshot_ms,
            total_ms = started.elapsed().as_millis(),
            versions = assessed.len(),
            "search recommendation"
        );
        let versions = assessed
            .iter()
            .filter_map(|(group, assessment)| {
                Some(AssessedVersion {
                    group,
                    assessment: assessment.clone(),
                    model_id: hugging_face_model_id(&snapshot.repository, &group.group)?,
                    on_this_computer: None,
                    drafter: None,
                })
            })
            .collect::<Vec<_>>();
        let versions = candidate_versions(versions, Some(projector_bytes));
        let shown = versions
            .iter()
            .find(|version| version.recommended)
            .or_else(|| {
                // Nothing fits: the smallest version that would run, with what it needs.
                versions
                    .iter()
                    .filter(|version| matches!(version.assessment, Some(ModelAssessment::DoesNotFit { .. })))
                    .min_by_key(|version| version.size_bytes)
            });
        let recommendation = if let Some(version) = shown {
            match version.assessment.clone() {
                Some(assessment) => SearchRecommendation::Version(HuggingFaceRecommendedVersion {
                    label: version.label.clone(),
                    model_id: version.model_id.clone(),
                    size_bytes: version.size_bytes,
                    download_bytes: version.download_bytes,
                    assessment,
                }),
                None => SearchRecommendation::Unknown,
            }
        } else {
            // Every version was assessed and the engine refused each: the reasons of the largest.
            let refused = versions
                .iter()
                .filter_map(|version| match &version.assessment {
                    Some(ModelAssessment::Unsupported { reasons, .. }) => Some(reasons.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            match refused.first() {
                Some(reasons) if refused.len() == versions.len() && !versions.is_empty() => {
                    SearchRecommendation::Unsupported(reasons.clone())
                }
                _ => SearchRecommendation::Unknown,
            }
        };
        if !matches!(recommendation, SearchRecommendation::Unknown) {
            let store = Arc::clone(self.models());
            let to_cache = recommendation.clone();
            magnitude_service_utils::blocking::run(move || {
                store.write_search_recommendation(&cache_key, &to_cache);
            })
            .await;
        }
        Ok(recommendation)
    }

    // Inspection -----------------------------------------------------------------------------

    fn inspect_hugging_face<'a>(
        &'a self,
        repository: HuggingFaceRepositoryId,
        revision: String,
        progress: &'a InspectionProgress,
    ) -> BoxFuture<'a, Result<CandidateInspection, InventoryError>> {
        Box::pin(async move {
            let snapshot = self.snapshot(repository.as_str(), &revision).await?;
            let classified = self.classify_hugging_face(&snapshot, progress).await?;
            let projector = choose_projector(&classified);
            let targets = classified
                .iter()
                .filter(|group| matches!(group.role, CandidateFileRole::Target { .. }))
                .collect::<Vec<_>>();
            let unsupported_architecture = self.unsupported_architecture(&targets);
            let custom = self.custom_models().await;
            let projector_path = projector.map(|projector| projector.group.primary().path.clone());
            progress.checking_versions(version_rows(&targets));
            let identities = {
                let store = Arc::clone(self.models());
                let snapshot = snapshot.clone();
                let projector_path = projector_path.clone();
                let target_groups = targets
                    .iter()
                    .map(|group| group.group.clone())
                    .collect::<Vec<_>>();
                magnitude_service_utils::blocking::run(move || {
                    target_groups
                        .iter()
                        .map(|group| {
                            cached_hugging_face_identity_in_store(
                                &store,
                                &snapshot,
                                group,
                                projector_path.as_deref(),
                            )
                        })
                        .collect::<Vec<_>>()
                })
                .await
            };
            let mut pending = Vec::with_capacity(targets.len());
            for (group, identity) in targets.iter().zip(identities) {
                let shard_paths = group
                    .group
                    .files
                    .iter()
                    .map(|file| file.path.clone())
                    .collect::<Vec<_>>();
                pending.push(self.version_assessment(
                    group,
                    identity,
                    self.hugging_face_target(&snapshot, shard_paths, projector_path.as_deref()),
                ));
            }
            let assessments = checked_versions(pending, progress).await;
            let source = CandidateSource::HuggingFace {
                repository: repository.clone(),
                commit: snapshot.commit.clone(),
            };
            let projector_file = projector.map(|projector| candidate_file(projector.group.primary()));
            let assessments = self
                .compose_recommended(&source, &targets, assessments, projector_file.clone(), progress)
                .await;
            let versions = targets
                .iter()
                .copied()
                .zip(assessments)
                .filter_map(|(group, ComposedVersion { assessment, drafter })| {
                    let model_id = hugging_face_model_id(&snapshot.repository, &group.group)?;
                    let on_this_computer = on_this_computer(
                        self.models(),
                        &custom,
                        Some((&model_id, snapshot.commit.as_str())),
                        group,
                        None,
                    );
                    Some(AssessedVersion {
                        group,
                        assessment,
                        model_id,
                        on_this_computer,
                        drafter,
                    })
                })
                .collect::<Vec<_>>();
            let variant_of = self.inspection_variant_of(&versions).await;
            let catalog = &self.catalog_facts().await.fingerprints;
            let header_shapes = {
                let store = Arc::clone(self.models());
                let digests = versions
                    .iter()
                    .map(|version| version.group.header_digest.clone())
                    .collect::<Vec<_>>();
                magnitude_service_utils::blocking::run(move || {
                    digests
                        .into_iter()
                        .map(|digest| {
                            read_cached_in_store(&store, &digest, ModelShape::from_header_directory)
                        })
                        .collect::<Vec<_>>()
                })
                .await
            };
            let families = versions
                .iter()
                .zip(header_shapes)
                .map(|(version, header_shape)| {
                    let shape = header_shape.or_else(|| {
                        version
                            .assessment
                            .as_ref()?
                            .fingerprint
                            .as_ref()
                            .map(ModelShape::of)
                    });
                    let family = shape.and_then(|shape| shape.variant_of(catalog));
                    (version.model_id.clone(), family)
                })
                .collect::<BTreeMap<_, _>>();
            let projector_bytes = projector.map_or(0, |projector| projector.group.size_bytes());
            let inspection = CandidateInspection {
                source: CandidateSource::HuggingFace {
                    repository: HuggingFaceRepositoryId::new(snapshot.repository.clone())
                        .map_err(|error| InventoryError::InvalidRequest(error.to_string()))?,
                    commit: snapshot.commit.clone(),
                },
                display_name: display_name(&snapshot.repository),
                license: snapshot.license.clone(),
                developer: inspection_developer(
                    Some(&snapshot.repository),
                    &targets,
                    variant_of.as_ref(),
                ),
                variant_of,
                versions: candidate_versions(versions, Some(projector_bytes)),
                projector: projector.map(|projector| candidate_file(projector.group.primary())),
                unsupported_architecture,
            };
            let presentations = inspection
                .versions
                .iter()
                .map(|version| {
                    (
                        version.model_id.clone(),
                        CachedModelPresentation {
                            display_name: inspection.display_name.clone(),
                            variant_label: version.label.clone(),
                            variant_of: families.get(&version.model_id).cloned().flatten(),
                            license: inspection.license.clone(),
                        },
                    )
                })
                .collect::<Vec<_>>();
            let store = Arc::clone(self.models());
            let commit = snapshot.commit.clone();
            let changed = magnitude_service_utils::blocking::run(move || {
                let mut changed = false;
                for (model_id, presentation) in presentations {
                    changed |=
                        remember_presentation_in_store(&store, &model_id, &commit, presentation);
                }
                changed
            })
            .await;
            if changed && let Some(resolver) = self.resolver.get() {
                resolver.custom_model_enrichment_changed();
            }
            Ok(inspection)
        })
    }

    async fn inspect_local(
        &self,
        path: PathBuf,
        progress: &InspectionProgress,
    ) -> Result<CandidateInspection, InventoryError> {
        let metadata_path = path.clone();
        let metadata = magnitude_service_utils::blocking::run(move || {
            std::fs::metadata(&metadata_path)
                .map_err(|error| InventoryError::NotFound(format!("{}: {error}", metadata_path.display())))
        })
        .await?;
        let (root, selected) = if metadata.is_file() {
            let root = path.parent().map(Path::to_path_buf).ok_or_else(|| {
                InventoryError::InvalidRequest("a file needs a folder".to_owned())
            })?;
            let name = path
                .file_name()
                .map(PathBuf::from)
                .ok_or_else(|| InventoryError::InvalidRequest("invalid file path".to_owned()))?;
            (root, Some(name))
        } else {
            (path.clone(), None)
        };
        let depth = if selected.is_some() {
            1
        } else {
            MAX_LOCAL_SCAN_DEPTH
        };
        let (mut root, mut selected) = (root, selected);
        let (_, mut classified) = self.scan_local(&root, depth).await;
        let has_selected_target = |classified: &[ClassifiedGroup], selected: &Option<PathBuf>| {
            classified
                .iter()
                .filter(|group| matches!(group.role, CandidateFileRole::Target { .. }))
                .any(|group| {
                    selected.as_ref().is_none_or(|selected| {
                        group.group.files.iter().any(|file| &file.path == selected)
                    })
                })
        };
        if selected.is_some()
            && (!has_selected_target(&classified, &selected)
                && magnitude_service_models::candidate_files::split_shard(&path).is_some()
                || choose_projector(&classified).is_none()
                    && root
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(magnitude_service_models::candidate_files::is_quantization_dir_name))
            && let Some(parent_root) = root.parent().map(Path::to_path_buf)
            && !(parent_root.is_absolute() && parent_root.parent().is_none())
            && let Ok(rel_selected) = path.strip_prefix(&parent_root).map(Path::to_path_buf)
        {
            let (_, parent_classified) = self.scan_local(&parent_root, 2).await;
            let rel_selected = Some(rel_selected);
            let widened_has_target = has_selected_target(&parent_classified, &rel_selected);
            let had_target = has_selected_target(&classified, &selected);
            let widened_adds_root_projector = had_target
                && parent_classified.iter().any(|group| {
                    group.role == CandidateFileRole::Projector
                        && group.group.files.len() == 1
                        && group.group.primary().path.parent() == Some(Path::new(""))
                });
            if widened_has_target && (!had_target || widened_adds_root_projector) {
                root = parent_root;
                selected = rel_selected;
                classified = parent_classified;
            }
        }
        let projector = if let Some(selected_rel) = selected.as_ref() {
            let selected_dir = selected_rel.parent().unwrap_or_else(|| Path::new(""));
            let same_dir = classified
                .iter()
                .filter(|group| {
                    group.role == CandidateFileRole::Projector
                        && group.group.files.len() == 1
                        && group.group.primary().path.parent().unwrap_or_else(|| Path::new(""))
                            == selected_dir
                })
                .min_by_key(|group| (group.group.size_bytes(), group.group.primary().path.clone()));
            same_dir.or_else(|| {
                (selected_dir != Path::new("")).then(|| {
                    classified
                        .iter()
                        .filter(|group| {
                            group.role == CandidateFileRole::Projector
                                && group.group.files.len() == 1
                                && group.group.primary().path.parent() == Some(Path::new(""))
                        })
                        .min_by_key(|group| {
                            (group.group.size_bytes(), group.group.primary().path.clone())
                        })
                })?
            })
        } else {
            choose_projector(&classified)
        };
        let targets = classified
            .iter()
            .filter(|group| matches!(group.role, CandidateFileRole::Target { .. }))
            .filter(|group| {
                selected.as_ref().is_none_or(|selected| {
                    group.group.files.iter().any(|file| &file.path == selected)
                })
            })
            .collect::<Vec<_>>();
        if selected.is_some() && targets.is_empty() {
            let inspect_path = path.clone();
            let read_result =
                magnitude_service_utils::blocking::run(move || local_directory(&inspect_path))
                    .await;
            if let Err(error) = read_result {
                return Err(InventoryError::InvalidRequest(format!(
                    "{} can't be read as a GGUF model: {error}",
                    path.display()
                )));
            }
            return Err(InventoryError::InvalidRequest(format!(
                "{} is not a model the engine could run on its own (it is a projector, a drafter or an incomplete split file)",
                path.display()
            )));
        }
        let unsupported_architecture = self.unsupported_architecture(&targets);
        let custom = self.custom_models().await;
        let projector_path = projector.map(|projector| root.join(&projector.group.primary().path));
        progress.checking_versions(version_rows(&targets));
        let local_targets = {
            let store = Arc::clone(self.models());
            let root = root.clone();
            let projector_path = projector_path.clone();
            let target_groups = targets
                .iter()
                .map(|group| group.group.clone())
                .collect::<Vec<_>>();
            magnitude_service_utils::blocking::run(move || {
                target_groups
                    .into_iter()
                    .map(|group| {
                        let shard_paths = group
                            .files
                            .iter()
                            .map(|file| root.join(&file.path))
                            .collect::<Vec<_>>();
                        let material =
                            local_target_in_store(&store, shard_paths, projector_path.clone());
                        let unreadable = unreadable_local_group(&store, &root, &group);
                        (unreadable, material)
                    })
                    .collect::<Vec<_>>()
            })
            .await
        };
        let mut pending = Vec::with_capacity(targets.len());
        for (group, (unreadable, material)) in targets.iter().zip(local_targets) {
            pending.push(async move {
                match unreadable {
                    Some(assessment) => Some(assessment),
                    None => {
                        self.version_assessment(group, None, async { material })
                            .await
                    }
                }
            });
        }
        let assessments = checked_versions(pending, progress).await;
        let source = CandidateSource::Local { path: root.clone() };
        let projector_file = projector.map(|projector| candidate_file(projector.group.primary()));
        let assessments = self
            .compose_recommended(&source, &targets, assessments, projector_file.clone(), progress)
            .await;
        let versions = targets
            .iter()
            .copied()
            .zip(assessments)
            .filter_map(|(group, ComposedVersion { assessment, drafter })| {
                let on_this_computer = group
                    .local_digest
                    .as_deref()
                    .and_then(|digest| {
                        self.models().installed_model_with_content(
                            digest,
                            group.group.primary().size_bytes,
                        )
                    })
                    .or_else(|| {
                        on_this_computer(self.models(), &custom, None, group, Some(&root))
                    });
                let model_id = listed_at(&custom, &group.group, &root)
                    .or_else(|| group.local_id.clone())?;
                Some(AssessedVersion {
                    group,
                    assessment,
                    model_id,
                    on_this_computer,
                    drafter,
                })
            })
            .collect::<Vec<_>>();
        let variant_of = self.inspection_variant_of(&versions).await;
        let name = selected
            .as_ref()
            .and_then(|selected| selected.file_stem())
            .or_else(|| root.file_name())
            .and_then(|name| name.to_str())
            .unwrap_or_default();
        Ok(CandidateInspection {
            source: CandidateSource::Local { path: root.clone() },
            display_name: display_name(name),
            license: None,
            developer: inspection_developer(None, &targets, variant_of.as_ref()),
            variant_of,
            versions: candidate_versions(versions, None),
            projector: projector.map(|projector| candidate_file(projector.group.primary())),
            unsupported_architecture,
        })
    }

    fn recognized(&self, group: &ClassifiedGroup) -> bool {
        matches!(
            &group.role,
            CandidateFileRole::Target { architecture: Some(architecture) }
                if self.architectures.targets.contains(architecture)
        )
    }

    /// When no version's architecture is one the engine runs, why: one reason per architecture.
    fn unsupported_architecture(
        &self,
        targets: &[&ClassifiedGroup],
    ) -> Option<Vec<magnitude_service_contracts::models::UnsupportedReason>> {
        let readable = targets
            .iter()
            .filter(|group| group.unreadable.is_none())
            .collect::<Vec<_>>();
        if readable.is_empty() || readable.iter().any(|group| self.recognized(group)) {
            return None;
        }
        Some(
            readable
                .iter()
                .filter_map(|group| match &group.role {
                    CandidateFileRole::Target { architecture } => Some(architecture.clone()),
                    _ => None,
                })
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|architecture| {
                    // A file whose header names no architecture can't be read as a model, as in
                    // search; an architecture is never empty.
                    magnitude_service_contracts::models::UnsupportedReason::Known(match architecture {
                        Some(architecture) => {
                            magnitude_service_contracts::models::KnownUnsupportedReason::Architecture {
                                architecture,
                            }
                        }
                        None => magnitude_service_contracts::models::KnownUnsupportedReason::Unreadable,
                    })
                })
                .collect(),
        )
    }

    /// Every local model ICN lists, hidden ones included: hiding never changes a file's identity.
    async fn custom_models(&self) -> Vec<LocalModel> {
        self.local
            .list_local()
            .await
            .map(|response| response.models.into_iter().chain(response.hidden).collect())
            .unwrap_or_default()
    }

    // Catalog matching ----------------------------------------------------------------------

    fn catalog_facts_evidence(&self) -> String {
        serde_json::to_string(&(
            CATALOG_FACTS_CACHE_VERSION,
            magnitude_engine::worker::protocol::EngineBuild::current().0,
            &self.catalog_digest,
        ))
        .expect("catalog facts cache evidence is serializable")
    }

    /// Each catalog model's shape fingerprint, loaded from [`ModelCache`] when present or computed
    /// once and concurrently from the release header bundle, and its target's weight sample from
    /// the same bundle.
    async fn catalog_facts(&self) -> &CatalogFacts {
        self.catalog_facts
            .get_or_init(|| async {
                let release = self.assessor.release_catalog();
                let weight_samples = self
                    .lineage
                    .representatives()
                    .filter_map(|candidate| {
                        let bundle = servable_model_bundle_key_for_bundle(
                            &candidate.model.configuration.bundle,
                        );
                        Some((candidate.model_id, release.target_weight_sample(&bundle)?.clone()))
                    })
                    .collect();
                let evidence = self.catalog_facts_evidence();
                {
                    let models = Arc::clone(self.models());
                    let key = evidence.clone();
                    if let Some(cached) =
                        magnitude_service_utils::blocking::run(move || {
                            models.read_catalog_facts(&key)
                        })
                        .await
                    {
                        return CatalogFacts {
                            fingerprints: cached.fingerprints,
                            weight_samples,
                        };
                    }
                }
                let representatives = self.lineage.representatives().collect::<Vec<_>>();
                let facts = futures_util::stream::iter(representatives.into_iter().map(|candidate| async move {
                    let model_id = candidate.model_id;
                    let bundle = candidate.model.configuration.bundle.clone();
                    match self.assessor.release_catalog().bundle_headers(&bundle) {
                        Ok(Some(headers)) => {
                            let result = magnitude_service_utils::blocking::run(move || {
                                let (directory, _) =
                                    magnitude_artifacts::gguf::inspect_component_headers(
                                        headers.target_shards(),
                                        &headers,
                                    )
                                    .map_err(|error| {
                                        InventoryError::Integrity(format!(
                                            "release bundle target headers could not be read: {error}"
                                        ))
                                    })?;
                                let fingerprint =
                                    EngineModelFingerprint::from_directory(&directory)
                                        .map_err(|error| {
                                            InventoryError::Integrity(format!(
                                                "release bundle target headers could not be fingerprinted: {error}"
                                            ))
                                        })?;
                                Ok::<_, InventoryError>(Some(super::assessor::model_fingerprint(
                                    &fingerprint,
                                )))
                            })
                            .await;
                            return match result {
                                Ok(fingerprint) => Some((model_id, fingerprint)),
                                Err(error) => {
                                    tracing::warn!(%error, model.id = %model_id.as_str(), "catalog fingerprint failed");
                                    None
                                }
                            };
                        }
                        Err(error) => {
                            tracing::warn!(%error, model.id = %model_id.as_str(), "catalog bundle headers invalid");
                            return None;
                        }
                        Ok(None) => {}
                    }
                    let resolved = self
                        .assessor
                        .resolve_material(bundle)
                        .await
                        .map_err(|error| tracing::warn!(%error, model.id = %model_id.as_str(), "catalog fingerprint material is unavailable"))
                        .ok()?;
                    magnitude_service_utils::blocking::run(move || {
                        let target_shards = resolved_paths(&resolved.target_model).ok()?.0;
                        let target = target_shards.first()?;
                        let fingerprint = EngineModelFingerprint::from_path(target)
                            .ok()
                            .as_ref()
                            .map(super::assessor::model_fingerprint);
                        Some((model_id, fingerprint))
                    })
                    .await
                }))
                .buffered(super::background_assessment_concurrency())
                .filter_map(std::future::ready)
                .collect::<Vec<_>>()
                .await;
                let mut fingerprints = Vec::new();
                for (model_id, fingerprint) in facts {
                    if let Some(fingerprint) = fingerprint {
                        fingerprints.push((model_id, fingerprint));
                    }
                }
                {
                    let models = Arc::clone(self.models());
                    let cached = CachedCatalogFacts {
                        fingerprints: fingerprints.clone(),
                    };
                    magnitude_service_utils::blocking::run(move || {
                        models.write_catalog_facts(&evidence, &cached);
                    })
                    .await;
                }
                CatalogFacts {
                    fingerprints,
                    weight_samples,
                }
            })
            .await
    }

    /// The catalog model a model of `fingerprint`'s shape is a variant of, by the rule search uses
    /// (see `ModelShape::variant_of`).
    async fn shape_variant_of(&self, fingerprint: Option<&ModelFingerprint>) -> Option<ModelId> {
        ModelShape::of(fingerprint?).variant_of(&self.catalog_facts().await.fingerprints)
    }

    /// The catalog model an inspected candidate is a variant of: the catalog model a version is,
    /// else the shape match of the first version whose header states a shape, read from its
    /// metadata as search reads it (so a weight type the engine doesn't run never hides it), else
    /// of the first version the engine fingerprinted.
    async fn inspection_variant_of(&self, versions: &[AssessedVersion<'_>]) -> Option<ModelId> {
        let store = Arc::clone(self.models());
        let digests = versions
            .iter()
            .map(|version| version.group.header_digest.clone())
            .collect::<Vec<_>>();
        let header_shape = magnitude_service_utils::blocking::run(move || {
            digests.iter().find_map(|digest| {
                read_cached_in_store(&store, digest, ModelShape::from_header_directory)
            })
        })
        .await;
        match header_shape {
            Some(shape) => shape.variant_of(&self.catalog_facts().await.fingerprints),
            None => {
                let fingerprint = versions
                    .iter()
                    .find_map(|version| version.assessment.as_ref()?.fingerprint.clone());
                self.shape_variant_of(fingerprint.as_ref()).await
            }
        }
    }

    /// The catalog models a target derives from, best first: an exact catalog target alone; else
    /// the lineage match that is the target's fingerprint match, else the first lineage match in
    /// catalog order; then the fingerprint match when it is another one, whose drafter is the
    /// fallback when the lineage match's is rejected. Locally, catalog upstreams match as far as
    /// the Hub's answers are on this computer.
    ///
    /// The fingerprint match is the catalog model of the target's shape whose target weights the
    /// target's weights derive from (see `weight_match`), which is lineage; when weight comparison
    /// explicitly rejects a catalog model (same shape, different generation), neither exact
    /// fingerprint nor shape-only `ModelShape::variant_of` falls back to that rejected model.
    /// Otherwise (when no weight comparison was possible), falls back to the catalog model whose
    /// fingerprint equals the target's, else the one the target is a variant of by shape (see
    /// `ModelShape::variant_of`), so every model shown as a variant of a catalog model is offered
    /// that model's drafter even when its converter wrote another token table (Ollama writes
    /// unused entries as `[PAD<n>]`). The engine's verdict decides whether it binds, and a drafter
    /// matched by shape alone is never automatic (see `known_to_work`).
    async fn catalog_matches(
        &self,
        target: &DrafterTarget,
        fingerprint: Option<&ModelFingerprint>,
    ) -> Vec<(CatalogLineageMatch, DrafterLineage)> {
        if let (Some((repository, commit)), Some(primary)) = (&target.repository, &target.primary)
            && let Some(matched) = self.lineage.exact_target(repository, commit, primary)
        {
            return vec![(matched, DrafterLineage::Exact)];
        }
        let weight_match = match fingerprint {
            Some(fingerprint) => self.weight_match(target, fingerprint).await,
            None => WeightMatch::Unavailable,
        };
        let weighed = match &weight_match {
            WeightMatch::Matched(model_id) => Some(model_id.clone()),
            WeightMatch::Rejected(_) | WeightMatch::Unavailable => None,
        };
        let fingerprinted = match fingerprint {
            Some(fingerprint) => {
                let catalog = &self.catalog_facts().await.fingerprints;
                resolve_fingerprint_match(fingerprint, catalog, &weight_match)
            }
            None => None,
        };
        let mut lineage_matches = match target.reach {
            Reach::Local => self.lineage.match_known_lineages(&target.lineage),
            Reach::Hub => self.lineage.match_lineages(&target.lineage).await,
        };
        if let Some(weighed) = &weighed
            && !lineage_matches
                .iter()
                .any(|matched| matched.model_id == *weighed)
            && let Some(matched) = self.lineage.variant(weighed)
        {
            lineage_matches.push(matched);
        }
        if let Some(fingerprinted) = &fingerprinted {
            lineage_matches.sort_by_key(|matched| matched.model_id != *fingerprinted);
        }
        let mut matches = lineage_matches
            .into_iter()
            .take(1)
            .map(|matched| (matched, DrafterLineage::Lineage))
            .collect::<Vec<_>>();
        if let Some(fingerprinted) = fingerprinted
            && !matches
                .iter()
                .any(|(matched, _)| matched.model_id == fingerprinted)
            && let Some(matched) = self.lineage.variant(&fingerprinted)
        {
            matches.push((matched, DrafterLineage::Fingerprint));
        }
        matches
    }

    /// The catalog model of `fingerprint`'s shape whose target weights the target's weights
    /// derive from, the least divergent when several do: the same weights requantized, or
    /// fine-tuned, abliterated or quantization-aware trained from them, never another generation
    /// of the shape (see `WeightSample`). The target's weights are sampled only when a catalog
    /// model of its shape carries a sample.
    async fn weight_match(
        &self,
        target: &DrafterTarget,
        fingerprint: &ModelFingerprint,
    ) -> WeightMatch {
        let facts = self.catalog_facts().await;
        let shape = ModelShape::of(fingerprint);
        let references = facts
            .fingerprints
            .iter()
            .filter(|(_, catalog)| shape.matches(catalog))
            .filter_map(|(model_id, _)| Some((model_id, facts.weight_samples.get(model_id)?)))
            .collect::<Vec<_>>();
        if references.is_empty() {
            return WeightMatch::Unavailable;
        }
        let Some(sample) = self.target_weight_sample(target).await else {
            return WeightMatch::Unavailable;
        };
        evaluate_weight_match(&sample, &references)
    }

    /// The weight sample of the target's own weights: read from its file once per content (see
    /// the content sample), or from its Hub file by range requests, cached with the commit.
    async fn target_weight_sample(&self, target: &DrafterTarget) -> Option<WeightSample> {
        match target.weights.as_ref()? {
            WeightSource::Files(shards) => {
                let primary = shards.first()?.clone();
                let models = Arc::clone(self.models());
                let content = magnitude_service_utils::blocking::run(move || {
                    models.local_gguf(&primary).ok()?.inspection.content_sample
                })
                .await?;
                if let Some(known) = self
                    .weight_samples
                    .read()
                    .expect("weight samples lock poisoned")
                    .get(&content)
                    .cloned()
                {
                    return known;
                }
                let models = Arc::clone(self.models());
                let shards = shards.clone();
                let sample = magnitude_service_utils::blocking::run(move || {
                    models.local_weight_sample_shards(&shards)
                })
                .await
                .map_err(|error| tracing::warn!(%error, "weight sample unavailable"))
                .ok()?;
                self.weight_samples
                    .write()
                    .expect("weight samples lock poisoned")
                    .insert(content, sample.clone());
                sample
            }
            WeightSource::Hub { snapshot, shards } => {
                Box::pin(self.models().hub_weight_sample_shards(snapshot, shards))
                    .await
                    .map_err(|error| tracing::warn!(%error, "Hub weight sample unavailable"))
                    .ok()?
            }
        }
    }

    // Drafter targets ------------------------------------------------------------------------

    async fn candidate_target(
        &self,
        candidate: &ModelCandidate,
    ) -> Result<DrafterTarget, InventoryError> {
        let shards = candidate
            .target
            .iter()
            .map(PathBuf::from)
            .collect::<Vec<_>>();
        let primary = shards.first().cloned().ok_or_else(|| {
            InventoryError::InvalidRequest("a candidate names its target".to_owned())
        })?;
        match &candidate.source {
            CandidateSource::HuggingFace { repository, commit } => {
                let snapshot = self.snapshot(repository.as_str(), commit).await?;
                let shards = if shards
                    .iter()
                    .all(|path| snapshot.gguf_files.iter().any(|file| file.path == *path))
                {
                    shards
                } else if snapshot.gguf_files.iter().any(|file| file.path == primary)
                    && (shards.len() == 1
                        || shards
                            .iter()
                            .map(|path| path_string(path))
                            .collect::<Vec<_>>()
                            == magnitude_service_models::candidate_files::split_set(&path_string(
                                &primary,
                            )))
                {
                    // Callers that only knew the primary shard or a stem-guessed `split_set`
                    // (e.g. a NotInstalled shared-shard model whose later shard lives in `ngram/`)
                    // delegate to the single shard-resolution authority on the pinned snapshot.
                    Box::pin(self.models().resolve_snapshot_shards(&snapshot, &primary)).await?
                } else {
                    shards
                };
                let projector = candidate
                    .projector
                    .as_ref()
                    .map(|file| PathBuf::from(&file.path));
                let material = self
                    .hugging_face_target(&snapshot, shards.clone(), projector.as_deref())
                    .await?;
                let mut lineage = self
                    .lineage
                    .hub()
                    .lineage(&snapshot.repository, Some(snapshot.base_models.clone()))
                    .await;
                lineage.extend(self.header_lineage(material.primary(), &material.headers));
                Ok(DrafterTarget {
                    material,
                    repository: Some((snapshot.repository.clone(), snapshot.commit.clone())),
                    weights: Some(WeightSource::Hub {
                        snapshot: snapshot.clone(),
                        shards,
                    }),
                    primary: Some(primary),
                    folders: Vec::new(),
                    snapshot: Some(snapshot),
                    downloaded_from: None,
                    lineage,
                    catalog: None,
                    reach: Reach::Hub,
                })
            }
            CandidateSource::Local { path } => {
                let target_shards = shards.iter().map(|shard| path.join(shard)).collect();
                let projector = candidate
                    .projector
                    .as_ref()
                    .map(|file| path.join(&file.path));
                let material = self.local_target(target_shards, projector)?;
                let lineage = self.header_lineage(material.primary(), &material.headers);
                let folders = material
                    .primary()
                    .parent()
                    .map(|parent| DrafterFolder::whole(parent.to_path_buf()))
                    .into_iter()
                    .collect();
                Ok(DrafterTarget {
                    weights: Some(WeightSource::Files(material.target_shards.clone())),
                    material,
                    repository: None,
                    primary: None,
                    folders,
                    snapshot: None,
                    downloaded_from: None,
                    lineage,
                    catalog: None,
                    reach: Reach::Hub,
                })
            }
        }
    }

    /// A model's target: a catalog model's release material, or a custom model's installed
    /// target package. Locally, a model from a known Hub repository has no snapshot, and the
    /// lineage its header declares and its repository's Hub lineage already on this computer; an
    /// added model has the repository snapshot it was downloaded from, when that is cached.
    fn model_target<'a>(
        &'a self,
        model_id: &'a ModelId,
        reach: Reach,
    ) -> BoxFuture<'a, Result<DrafterTarget, InventoryError>> {
        self.model_target_with_vision(model_id, reach, None)
    }

    fn model_target_with_vision<'a>(
        &'a self,
        model_id: &'a ModelId,
        reach: Reach,
        vision_override: Option<VisionChoice>,
    ) -> BoxFuture<'a, Result<DrafterTarget, InventoryError>> {
        Box::pin(async move {
            let effective_vision =
                vision_override.unwrap_or_else(|| self.assessor.model_vision_choice(model_id));
            let mut target = if self.lineage.variant(model_id).is_some() {
                self.catalog_target(model_id, reach).await?
            } else {
                self.custom_target(model_id, reach).await?
            };
            target.material = target.material.with_vision(effective_vision);
            Ok(target)
        })
    }

    /// A catalog model's target: its release material, plus any local folders where its weights
    /// are installed so sibling drafters (such as `DFlash2-EQ4.gguf`) next to it are discovered.
    fn catalog_target<'a>(
        &'a self,
        model_id: &'a ModelId,
        reach: Reach,
    ) -> BoxFuture<'a, Result<DrafterTarget, InventoryError>> {
        Box::pin(async move {
            let matched = self
                .lineage
                .variant(model_id)
                .ok_or_else(|| InventoryError::NotFound(model_id.as_str().to_owned()))?;
            let bundle = matched.model.configuration.bundle.clone();
            let material = if let Some(headers) =
                self.assessor.release_catalog().bundle_headers(&bundle)?
            {
                let target_package = bundle_target(&bundle).clone();
                let identity = format!("package:{}", target_package.id.0);
                TargetMaterial {
                    target_shards: headers.target_shards().to_vec(),
                    projector: headers.projector().map(PathBuf::from),
                    identity,
                    headers: BTreeMap::new(),
                    known_sizes: BTreeMap::new(),
                    package: Some(target_package),
                    _guards: Vec::new(),
                }
            } else {
                self.target_material(bundle).await?
            };
            let mut folders = Vec::new();
            let locations = self
                .resolver
                .get()
                .and_then(|resolver| resolver.custom_model_locations(model_id).ok())
                .filter(|locations| !locations.is_empty());
            if let Some(locations) = locations {
                for location in locations {
                    if let Some(parent) = location.parent() {
                        let folder = DrafterFolder::whole(parent.to_path_buf());
                        if !folders.contains(&folder) {
                            folders.push(folder);
                        }
                    }
                }
            }
            Ok(DrafterTarget {
                material,
                repository: None,
                primary: None,
                folders,
                snapshot: None,
                downloaded_from: None,
                lineage: BTreeSet::new(),
                catalog: Some(model_id.clone()),
                reach,
                weights: None,
            })
        })
    }

    /// A custom model's target: its installed target package, with the lineage and drafter
    /// folders of the repository it comes from as `reach` reads them.
    fn custom_target<'a>(
        &'a self,
        model_id: &'a ModelId,
        reach: Reach,
    ) -> BoxFuture<'a, Result<DrafterTarget, InventoryError>> {
        Box::pin(async move {
            let model = self
                .custom_models()
                .await
                .into_iter()
                .find(|model| &model.model_id == model_id)
                .ok_or_else(|| InventoryError::NotFound(model_id.as_str().to_owned()))?;
            let configuration = self
                .assessor
                .configuration_for(&ModelAssessmentSubject {
                    model_id: model_id.clone(),
                })?;
            let target = bundle_target(&configuration.bundle).clone();
            let material = self
                .target_material(ServableModelBundle::Standalone {
                    package: target.clone(),
                    vision: configuration.bundle.vision(),
                })
                .await?;
            let repository = match (&model.origin, &target.source) {
                (LocalModelOrigin::Added { repository, commit }, _) => {
                    Some((repository.as_str().to_owned(), commit.clone()))
                }
                (
                    _,
                    ModelPackageSource::HuggingFace {
                        repository,
                        revision,
                    },
                ) => Some((repository.clone(), revision.clone())),
                _ => match model_id.parsed() {
                    ParsedModelId::HuggingFace { repository_id, .. } => {
                        Some((repository_id.as_str().to_owned(), String::new()))
                    }
                    // A `local:` model whose location names a repository (an Ollama `hf.co` pull)
                    // takes its lineage and drafters from it, even when no file there has its bytes.
                    _ => self
                        .resolver
                        .get()
                        .and_then(|resolver| resolver.custom_model_lineage_repository(model_id).ok())
                        .flatten()
                        .map(|repository| (repository, String::new())),
                },
            };
            let hub_shards = target
                .files
                .iter()
                .filter(|file| file.role == ModelFileRole::Weights)
                .map(|file| file.path.clone())
                .collect::<Vec<_>>();
            let primary = hub_shards.first().cloned();
            let mut lineage = self.header_lineage(material.primary(), &material.headers);
            let (snapshot, downloaded_from) = match &repository {
                Some(repository) => {
                    let added = matches!(model.origin, LocalModelOrigin::Added { .. });
                    let reached = self.repository_reach(repository, added, reach).await?;
                    lineage.extend(reached.lineage);
                    (reached.snapshot, reached.downloaded_from)
                }
                None => (None, None),
            };
            let (folders, weights) = self.own_bytes(
                model_id,
                &model,
                repository
                    .as_ref()
                    .map(|(repository, _)| repository.as_str()),
                snapshot.as_ref(),
                &material.target_shards,
                &hub_shards,
            );
            Ok(DrafterTarget {
                material,
                repository,
                primary,
                folders,
                snapshot,
                downloaded_from,
                lineage,
                catalog: None,
                reach,
                weights,
            })
        })
    }

    /// What `reach` reads of the repository a custom model comes from, at its commit or else at
    /// `main`. A model from a known Hub repository takes the lineage that repository declares and
    /// lists that repository's drafters; never whatever else shares its folder. Locally, the
    /// lineage is the Hub's answers already on this computer, and an `added` model lists the
    /// drafters of its repository already downloaded. A Hub pass that can't read the repository
    /// fails, to be retried, rather than answering without its drafters; a repository the Hub says
    /// isn't there has none.
    fn repository_reach<'a>(
        &'a self,
        (repository, commit): &'a (String, String),
        added: bool,
        reach: Reach,
    ) -> BoxFuture<'a, Result<RepositoryReach, InventoryError>> {
        Box::pin(async move {
            let revision = if is_commit(commit) {
                commit.as_str()
            } else {
                "main"
            };
            Ok(match reach {
                Reach::Hub => {
                    let snapshot = match self.snapshot(repository, revision).await {
                        Ok(snapshot) => Some(snapshot),
                        Err(error) if error.transient() => return Err(error),
                        Err(_) => None,
                    };
                    let first_hop = snapshot
                        .as_ref()
                        .map(|snapshot| snapshot.base_models.clone());
                    RepositoryReach {
                        lineage: self.lineage.hub().lineage(repository, first_hop).await,
                        snapshot,
                        downloaded_from: None,
                    }
                }
                Reach::Local => {
                    let cached = magnitude_service_models::cached_hugging_face_repository(
                        self.models(),
                        &HuggingFaceRepositoryRequest {
                            repository: repository.clone(),
                            revision: revision.to_owned(),
                        },
                    );
                    let first_hop = cached.as_ref().map(|snapshot| snapshot.base_models.clone());
                    RepositoryReach {
                        lineage: self.lineage.hub().known_lineage(repository, first_hop),
                        snapshot: None,
                        downloaded_from: cached.filter(|_| added),
                    }
                }
            })
        })
    }

    /// A custom model's drafter folders and the source of its own weights. Each place its own
    /// bytes are found gives its folder; never the folder of the file its target package resolves
    /// to, nor of another model sharing its header. Its weights are its own bytes where they are
    /// found, else its Hub file when its repository is known.
    fn own_bytes(
        &self,
        model_id: &ModelId,
        model: &LocalModel,
        repository: Option<&str>,
        snapshot: Option<&HuggingFaceRepositorySnapshot>,
        target_shards: &[PathBuf],
        hub_shards: &[PathBuf],
    ) -> (Vec<DrafterFolder>, Option<WeightSource>) {
        let locations = self
            .resolver
            .get()
            .and_then(|resolver| resolver.custom_model_locations(model_id).ok())
            .filter(|locations| !locations.is_empty())
            .unwrap_or_else(|| {
                model
                    .files
                    .iter()
                    .map(|file| file.path.clone())
                    .take(1)
                    .collect()
            });
        let mut folders = Vec::<DrafterFolder>::new();
        for location in &locations {
            if let Some(folder) = drafter_folder(
                &model.origin,
                repository,
                snapshot.is_some(),
                location.parent(),
            ) && !folders.contains(&folder)
            {
                folders.push(folder);
            }
        }
        let weights = match (
            locations.iter().find(|location| location.is_file()),
            snapshot,
            !hub_shards.is_empty(),
        ) {
            (Some(_), _, _) => Some(WeightSource::Files(target_shards.to_vec())),
            (None, Some(snapshot), true) => Some(WeightSource::Hub {
                snapshot: snapshot.clone(),
                shards: hub_shards.to_vec(),
            }),
            _ => None,
        };
        (folders, weights)
    }

    // Drafter enumeration --------------------------------------------------------------------

    /// The drafters offered for a target, in automatic-choice order (see `in_choice_order`), each
    /// with the engine's verdict, then the explicit `other` reference when one is given. With
    /// `stop_at_first_automatic`, sources after the first one automatic choice may take are not
    /// assessed.
    ///
    /// A drafter the engine binds is automatic only when the model fits with it: a drafter never
    /// makes a model that fits not fit, so the next candidate, or none, is chosen instead. When the
    /// model doesn't fit without a drafter, served plain, never with its built-in heads, no drafter
    /// is automatic, so a refusal reports the model's own shortfall. A catalog model, and a catalog
    /// model's exact target, are offered only the catalog drafter, under the same rule.
    async fn enumerate_drafters(
        &self,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        other: Option<&str>,
        stop_at_first_automatic: bool,
    ) -> Result<Vec<DrafterCandidate>, InventoryError> {
        self.drafter_list(
            target,
            context_choice,
            other,
            stop_at_first_automatic,
            &InspectionProgress::silent(),
        )
        .await
        .map(|list| list.candidates)
    }

    /// The drafter list of `enumerate_drafters`, with the listed reference a different drafter
    /// resolves to: a candidate already listed that is the same file (the catalog drafter's
    /// package, or the same repository, commit and path), else its own Other row.
    /// `progress` counts the drafter checks: the target's own built-in heads, each drafter next to
    /// it and each catalog drafter, as each is about to run.
    fn drafter_list<'a>(
        &'a self,
        target: &'a DrafterTarget,
        context_choice: ContextChoice,
        other: Option<&'a str>,
        stop_at_first_automatic: bool,
        progress: &'a InspectionProgress,
    ) -> BoxFuture<'a, Result<DrafterList, InventoryError>> {
        Box::pin(async move {
            let environment = self.assessor.environment();
            self.drafter_list_in(
                &environment,
                target,
                context_choice,
                other,
                stop_at_first_automatic,
                progress,
                AssessmentAdmission::Interactive,
            )
            .await
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn drafter_list_in<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        target: &'a DrafterTarget,
        context_choice: ContextChoice,
        other: Option<&'a str>,
        stop_at_first_automatic: bool,
        progress: &'a InspectionProgress,
        admission: AssessmentAdmission<'a>,
    ) -> BoxFuture<'a, Result<DrafterList, InventoryError>> {
        Box::pin(async move {
            let bare = self
                .assess_in_with_context_admission(
                    environment,
                    &target.material,
                    None,
                    ModelMethod::Plain,
                    context_choice,
                    admission,
                )
                .await?;
            if matches!(bare.profile, ModelAssessment::Unsupported { .. }) {
                return Ok(DrafterList::default());
            }
            let plain = &bare.profile;
            let catalog_match = target
                .catalog
                .as_ref()
                .and_then(|model_id| self.lineage.variant(model_id));
            let skip_own = catalog_match.as_ref().is_some_and(|matched| {
                matches!(
                    &matched.model.configuration.bundle,
                    ServableModelBundle::SpeculativeDecoding {
                        draft_source: SpeculativeDraftSource::Embedded,
                        ..
                    }
                ) || {
                    let bundle_key =
                        servable_model_bundle_key_for_bundle(&matched.model.configuration.bundle);
                    self.assessor
                        .release_catalog()
                        .target_has_embedded_heads(&bundle_key)
                        == Some(false)
                }
            });
            // The target as the engine takes it on its own: with its built-in heads when it has any.
            progress.drafters_planned(1);
            let own = if skip_own {
                progress.drafter_checked();
                bare.clone()
            } else {
                let own = self
                    .assess_in_with_context_admission(
                        environment,
                        &target.material,
                        None,
                        ModelMethod::Auto,
                        context_choice,
                        admission,
                    )
                    .await;
                progress.drafter_checked();
                own?
            };
            let matches = match catalog_match {
                Some(matched) => vec![(matched, DrafterLineage::Exact)],
                None if target.catalog.is_some() => Vec::new(),
                None => self.catalog_matches(target, own.fingerprint.as_ref()).await,
            };
            let matched = matches.first().cloned();
            let embedded_catalog = matched.as_ref().is_some_and(|(matched, _)| {
                matches!(
                    &matched.model.configuration.bundle,
                    ServableModelBundle::SpeculativeDecoding {
                        draft_source: SpeculativeDraftSource::Embedded,
                        ..
                    }
                )
            });
            // The target's built-in heads, when it has any and the catalog drafter isn't them.
            let built_in = || {
                let verdict = verdict_of(&own.profile);
                (!embedded_catalog && !matches!(verdict, DrafterVerdict::None)).then(|| {
                    let (automatic, withheld_reason) =
                        automatic_admission(true, &verdict, plain, &own.profile);
                    DrafterCandidate {
                        category: DrafterCategory::BuiltIn,
                        automatic,
                        withheld_reason,
                        reference: DrafterReference::Embedded,
                        name: embedded_drafter_name(bound_method(&verdict).as_ref()),
                        label: "Built into this model".to_owned(),
                        size_bytes: 0,
                        lineage: DrafterLineage::Exact,
                        method: bound_method(&verdict),
                        verdict,
                        on_this_computer: true,
                    }
                })
            };
            // Always include sibling drafters (`next_to_model`, e.g. local `DFlash2-EQ4.gguf`
            // sitting beside a catalog or exact-catalog model) and always evaluate an explicit
            // `other` drafter reference even for catalog/exact-catalog targets.
            let exact_catalog = matches!(&matched, Some((_, DrafterLineage::Exact)));
            let done = |candidates: &[DrafterCandidate]| {
                stop_at_first_automatic && candidates.iter().any(|candidate| candidate.automatic)
            };
            let catalog_file = matched
                .as_ref()
                .and_then(|(matched, _)| catalog_draft_key(&matched.model));
            let mut candidates = self
                .next_to_model(
                    environment,
                    target,
                    context_choice,
                    plain,
                    catalog_file.as_deref(),
                    progress,
                    admission,
                )
                .await?;
            // Deduplicate sibling drafters cleanly by canonical path.
            {
                let mut seen_paths = BTreeSet::new();
                candidates.retain(|candidate| match &candidate.reference {
                    DrafterReference::Local { path } => {
                        let canonical = path.canonicalize().unwrap_or_else(|_| path.clone());
                        seen_paths.insert(canonical)
                    }
                    _ => true,
                });
            }
            let catalog_matches: &[_] = if target.catalog.is_some() || exact_catalog {
                &matches[..matches.len().min(1)]
            } else {
                &matches
            };
            // The best catalog match's drafter; when the engine rejects it on a non-catalog target,
            // the fingerprint-matched catalog model's drafter is offered too.
            for (matched, lineage) in catalog_matches {
                if done(&candidates) {
                    break;
                }
                let Some(candidate) = self
                    .catalog_drafter(
                        environment,
                        target,
                        context_choice,
                        plain,
                        matched,
                        *lineage,
                        progress,
                        admission,
                    )
                    .await
                else {
                    continue;
                };
                // Deduplicate only when `next_to_model` produced the exact same reference key
                // (never drop a user's local folder `NextToModel` drafter just because its bytes
                // match a remote curated drafter).
                let catalog_key = reference_key(&candidate.reference);
                candidates.retain(|existing| reference_key(&existing.reference) != catalog_key);
                let bound = is_bound(&candidate.verdict);
                candidates.push(candidate);
                if bound {
                    break;
                }
            }
            if !done(&candidates) {
                candidates.extend(built_in());
            }
            let mut candidates = in_choice_order(candidates);
            let mut entered = None;
            if let Some(other) = other {
                if let Some(matched_catalog) = other
                    .trim()
                    .parse::<ModelId>()
                    .ok()
                    .and_then(|id| self.lineage.variant(&id))
                {
                    let target_ref = catalog_draft_reference(&matched_catalog.model);
                    if let Some(listed) = target_ref.as_ref().and_then(|wanted| {
                        let key = reference_key(wanted);
                        candidates
                            .iter()
                            .find(|listed| reference_key(&listed.reference) == key)
                    }) {
                        entered = Some(listed.reference.clone());
                    } else if let Some(candidate) = self
                        .catalog_drafter(
                            environment,
                            target,
                            context_choice,
                            plain,
                            &matched_catalog,
                            DrafterLineage::None,
                            &InspectionProgress::silent(),
                            admission,
                        )
                        .await
                    {
                        entered = Some(candidate.reference.clone());
                        candidates.push(candidate);
                    }
                }
                if entered.is_none() {
                    let mut related = target.lineage.clone();
                    if let Some((matched, _)) = &matched {
                        related.extend(self.lineage.lineage_of(&matched.model_id).await);
                    }
                    let candidate = self
                        .other_drafter(
                            environment,
                            target,
                            context_choice,
                            &related,
                            other,
                            admission,
                        )
                        .await?;
                    let key = reference_key(&candidate.reference);
                    match candidates
                        .iter()
                        .find(|listed| self.drafter_file_key(&listed.reference) == key)
                    {
                        Some(listed) => entered = Some(listed.reference.clone()),
                        None => {
                            entered = Some(candidate.reference.clone());
                            candidates.push(candidate);
                        }
                    }
                }
            }
            Ok(DrafterList {
                candidates,
                entered,
            })
        })
    }

    /// The file a listed drafter is, as a reference key.
    fn drafter_file_key(&self, reference: &DrafterReference) -> String {
        reference_key(reference)
    }

    #[allow(clippy::too_many_arguments)]
    fn catalog_drafter<'a>(
        &'a self,
        environment: &'a Arc<AssessmentEnvironment>,
        target: &'a DrafterTarget,
        context_choice: ContextChoice,
        plain: &'a ModelAssessment,
        matched: &'a CatalogLineageMatch,
        lineage: DrafterLineage,
        progress: &'a InspectionProgress,
        admission: AssessmentAdmission<'a>,
    ) -> BoxFuture<'a, Option<DrafterCandidate>> {
        Box::pin(async move {
            let ServableModelBundle::SpeculativeDecoding {
                draft_source,
                method,
                ..
            } = &matched.model.configuration.bundle
            else {
                return None;
            };
            progress.drafters_planned(1);
            let candidate = self
                .catalog_drafter_candidate(
                    environment,
                    target,
                    context_choice,
                    plain,
                    matched,
                    lineage,
                    draft_source,
                    method,
                    admission,
                )
                .await;
            progress.drafter_checked();
            candidate
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn catalog_drafter_candidate(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        plain: &ModelAssessment,
        matched: &CatalogLineageMatch,
        lineage: DrafterLineage,
        draft_source: &SpeculativeDraftSource,
        method: &SpeculativeMethod,
        admission: AssessmentAdmission<'_>,
    ) -> Option<DrafterCandidate> {
        let (drafter, size_bytes, on_this_computer, reference) = match draft_source {
            SpeculativeDraftSource::Embedded => (None, 0, true, DrafterReference::Embedded),
            SpeculativeDraftSource::Separate { draft } => {
                let material = match self
                    .drafter_material(matched.model.configuration.bundle.clone())
                    .await
                {
                    Ok(Some(material)) => material,
                    Ok(None) => return None,
                    Err(error) => {
                        tracing::warn!(%error, "catalog drafter material is unavailable");
                        return None;
                    }
                };
                let reference = catalog_draft_reference(&matched.model)?;
                let content = match target.reach {
                    Reach::Local => self.enrichment.drafter_content(&reference),
                    Reach::Hub => self.learn_drafter_content(&reference).await,
                };
                let on_this_computer = self.models().has_installed_package(&draft.id)
                    || content
                        .or_else(|| DrafterContent::of_package(draft))
                        .is_some_and(|content| self.models().has_installed_content(&content));
                (Some(material), package_bytes(draft), on_this_computer, reference)
            }
        };
        let assessed = self
            .assess_in_with_context_admission(
                environment,
                &target.material,
                drafter.as_ref(),
                engine_method(method),
                context_choice,
                admission,
            )
            .await
            .map_err(|error| tracing::warn!(%error, "catalog drafter assessment failed"))
            .ok()?;
        let verdict = verdict_of(&assessed.profile);
        let trained_for = format!("Trained for {}", matched.model.display_name);
        let mut candidate = DrafterCandidate {
            category: DrafterCategory::CuratedDrafter,
            automatic: false,
            withheld_reason: None,
            reference,
            name: catalog_drafter_name(method, &matched.model.display_name),
            label: match lineage {
                DrafterLineage::Fingerprint => format!("Untested · {trained_for}"),
                _ => trained_for,
            },
            size_bytes,
            lineage,
            method: bound_method(&verdict).or(Some(method.clone())),
            verdict,
            on_this_computer,
        };
        let (automatic, withheld_reason) = automatic_admission(
            known_to_work(&candidate),
            &candidate.verdict,
            plain,
            &assessed.profile,
        );
        candidate.automatic = automatic;
        candidate.withheld_reason = withheld_reason;
        Some(candidate)
    }

    /// The separate drafters in the target's own repository snapshot, or its own folder when it
    /// has no repository snapshot: GGUFs whose header declares a drafter role. The catalog
    /// drafter's own file is left to the catalog candidate. Without the Hub, an added model's are
    /// those of the repository it was downloaded from that are on this computer, classified when
    /// it was added; the Hub pass lists the rest. A Hub read that fails fails the enumeration,
    /// so no answer leaves out a drafter of the repository for a failure that may not recur.
    #[allow(clippy::too_many_arguments)]
    async fn next_to_model(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        plain: &ModelAssessment,
        catalog_file: Option<&str>,
        progress: &InspectionProgress,
        admission: AssessmentAdmission<'_>,
    ) -> Result<Vec<DrafterCandidate>, InventoryError> {
        let outside_catalog = |snapshot: &HuggingFaceRepositorySnapshot, path: &Path| {
            let key = reference_key(&DrafterReference::HuggingFace {
                repository: hugging_face_id(&snapshot.repository),
                commit: snapshot.commit.clone(),
                path: path_string(path),
            });
            catalog_file != Some(key.as_str())
        };
        if let Some(snapshot) = &target.snapshot {
            let classified = match self
                .classify_hugging_face(snapshot, &InspectionProgress::silent())
                .await
            {
                Ok(classified) => classified,
                Err(error) if error.transient() => return Err(error),
                Err(_) => return Ok(Vec::new()),
            };
            let pending = classified
                .into_iter()
                .filter(|group| matches!(group.role, CandidateFileRole::Drafter { .. }))
                .filter(|group| group.group.files.len() == 1)
                .map(|group| group.group.primary().path.clone())
                .filter(|path| outside_catalog(snapshot, path))
                .map(|path| async move {
                    let material = match self.hugging_face_drafter(snapshot, &path).await {
                        Ok(material) => material,
                        Err(error) if error.transient() => return Err(error),
                        Err(_) => return Ok(None),
                    };
                    Ok(self
                        .hugging_face_drafter_candidate(
                            environment,
                            target,
                            context_choice,
                            plain,
                            snapshot,
                            path,
                            material,
                            admission,
                        )
                        .await)
                })
                .collect::<Vec<_>>();
            return collect_candidates(pending, progress).await;
        }
        if let Some(snapshot) = &target.downloaded_from {
            let files = snapshot
                .gguf_files
                .iter()
                .map(|file| CandidateGguf {
                    path: file.path.clone(),
                    size_bytes: file.size_bytes,
                })
                .collect::<Vec<_>>();
            let pending = group_ggufs(&files)
                .into_iter()
                .filter(|group| group.files.len() == 1)
                .filter_map(|group| {
                    let file = snapshot_file(snapshot, &group.primary().path).ok()?;
                    let (digest, classification) =
                        self.models().cached_hugging_face_classification(
                            &snapshot.repository,
                            &snapshot.commit,
                            file,
                            &self.architectures,
                        )?;
                    let classified = classified_group(group, digest.clone(), classification);
                    let path = classified.group.primary().path.clone();
                    (matches!(classified.role, CandidateFileRole::Drafter { .. })
                        && outside_catalog(snapshot, &path))
                    .then_some(())?;
                    let here = self.models().installed_drafter_path(&DrafterContent {
                        header_digest: Some(digest),
                        sha256: sha256_of(file).map(str::to_owned),
                        size_bytes: file.size_bytes,
                    })?;
                    Some(async move {
                        let Ok(material) = self.local_drafter(here) else {
                            return Ok(None);
                        };
                        Ok(self
                            .hugging_face_drafter_candidate(
                                environment,
                                target,
                                context_choice,
                                plain,
                                snapshot,
                                path,
                                material,
                                admission,
                            )
                            .await)
                    })
                })
                .collect::<Vec<_>>();
            return collect_candidates(pending, progress).await;
        }
        let mut pending = Vec::new();
        for folder in &target.folders {
            let (_, classified) = self.scan_local(&folder.path, DRAFTER_SCAN_DEPTH).await;
            pending.extend(
                classified
                    .into_iter()
                    .filter(|group| matches!(group.role, CandidateFileRole::Drafter { .. }))
                    .filter(|group| group.group.files.len() == 1)
                    .filter(|group| folder.admits(&group.group.primary().path))
                    .map(|group| async move {
                        Ok(self
                            .local_drafter_candidate(
                                environment,
                                target,
                                context_choice,
                                plain,
                                folder.path.join(&group.group.primary().path),
                                group.group.size_bytes(),
                                admission,
                            )
                            .await)
                    }),
            );
        }
        collect_candidates(pending, progress).await
    }

    /// A drafter file in the target's Hugging Face repository, with the engine's verdict on its
    /// `material`: its header from the Hub, or from its copy on this computer.
    #[allow(clippy::too_many_arguments)]
    async fn hugging_face_drafter_candidate(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        plain: &ModelAssessment,
        snapshot: &HuggingFaceRepositorySnapshot,
        path: PathBuf,
        material: DrafterMaterial,
        admission: AssessmentAdmission<'_>,
    ) -> Option<DrafterCandidate> {
        let file = snapshot_file(snapshot, &path).ok()?;
        let assessed = self
            .drafter_assessment(environment, target, &material, context_choice, admission)
            .await?;
        let verdict = verdict_of(&assessed);
        let (automatic, withheld_reason) = automatic_admission(true, &verdict, plain, &assessed);
        let reference = DrafterReference::HuggingFace {
            repository: hugging_face_id(&snapshot.repository),
            commit: snapshot.commit.clone(),
            path: path_string(&path),
        };
        let content = hugging_face_drafter_content(file, &material);
        self.remember_drafter_content(&reference, &content);
        Some(DrafterCandidate {
            category: DrafterCategory::NextToModel,
            automatic,
            withheld_reason,
            reference,
            // The whole path: a repository may ship same-named drafters in several subfolders.
            name: format!("{}/{}", snapshot.repository, path_string(&path)),
            label: "In this repository".to_owned(),
            size_bytes: file.size_bytes,
            lineage: DrafterLineage::Lineage,
            method: bound_method(&verdict),
            verdict,
            on_this_computer: self.models().has_installed_content(&content),
        })
    }

    /// A drafter file in the target's folder, with the engine's verdict.
    #[allow(clippy::too_many_arguments)]
    async fn local_drafter_candidate(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        plain: &ModelAssessment,
        path: PathBuf,
        size_bytes: u64,
        admission: AssessmentAdmission<'_>,
    ) -> Option<DrafterCandidate> {
        let material = self.local_drafter(path.clone()).ok()?;
        let assessed = self
            .drafter_assessment(environment, target, &material, context_choice, admission)
            .await?;
        let verdict = verdict_of(&assessed);
        let (automatic, withheld_reason) = automatic_admission(true, &verdict, plain, &assessed);
        Some(DrafterCandidate {
            category: DrafterCategory::NextToModel,
            automatic,
            withheld_reason,
            name: file_name(&path),
            reference: DrafterReference::Local { path },
            label: "In this folder".to_owned(),
            size_bytes,
            lineage: DrafterLineage::Lineage,
            method: bound_method(&verdict),
            verdict,
            on_this_computer: true,
        })
    }

    /// An explicit drafter: a Hugging Face reference (`owner/repo`, `owner/repo:path`,
    /// `owner/repo/path`, `owner/repo@revision:path`, any of them after `hf:`, or a model URL) or
    /// a local file.
    async fn other_drafter(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        target: &DrafterTarget,
        context_choice: ContextChoice,
        related: &BTreeSet<String>,
        reference: &str,
        admission: AssessmentAdmission<'_>,
    ) -> Result<DrafterCandidate, InventoryError> {
        let reference = reference.trim();
        let local = Path::new(reference);
        if local.is_absolute() {
            let material = self.local_drafter(local.to_path_buf())?;
            let lineage = lineage_kind(
                &self.header_lineage(&material.path, &material.headers),
                related,
            );
            let assessed = self
                .drafter_assessment(environment, target, &material, context_choice, admission)
                .await
                .ok_or_else(|| InventoryError::Internal("drafter assessment failed".to_owned()))?;
            let verdict = verdict_of(&assessed);
            let withheld_reason = drafter_fit_withheld(&verdict, None, &assessed);
            return Ok(DrafterCandidate {
                category: DrafterCategory::Other,
                automatic: false,
                withheld_reason,
                reference: DrafterReference::Local {
                    path: local.to_path_buf(),
                },
                name: file_name(local),
                label: other_drafter_label(lineage),
                size_bytes: std::fs::metadata(local)
                    .map(|metadata| metadata.len())
                    .unwrap_or(0),
                lineage,
                method: bound_method(&verdict),
                verdict,
                on_this_computer: true,
            });
        }
        let (repository, revision, path) = parse_hugging_face_reference(reference)?;
        let snapshot = self.snapshot(&repository, &revision).await?;
        let path = match path {
            Some(path) => PathBuf::from(path),
            None => {
                let classified = self
                    .classify_hugging_face(&snapshot, &InspectionProgress::silent())
                    .await?;
                classified
                    .into_iter()
                    .filter(|group| matches!(group.role, CandidateFileRole::Drafter { .. }))
                    .filter(|group| group.group.files.len() == 1)
                    .min_by_key(|group| group.group.size_bytes())
                    .map(|group| group.group.primary().path.clone())
                    .ok_or_else(|| {
                        InventoryError::InvalidRequest(format!("{repository} has no drafter GGUF"))
                    })?
            }
        };
        let file = snapshot_file(&snapshot, &path)?;
        let material = self.hugging_face_drafter(&snapshot, &path).await?;
        let mut lineage = self
            .lineage
            .hub()
            .lineage(&snapshot.repository, Some(snapshot.base_models.clone()))
            .await;
        lineage.extend(self.header_lineage(&material.path, &material.headers));
        let lineage = lineage_kind(&lineage, related);
        let assessed = self
            .drafter_assessment(environment, target, &material, context_choice, admission)
            .await
            .ok_or_else(|| InventoryError::Internal("drafter assessment failed".to_owned()))?;
        let verdict = verdict_of(&assessed);
        let withheld_reason = drafter_fit_withheld(&verdict, None, &assessed);
        let reference = DrafterReference::HuggingFace {
            repository: hugging_face_id(&snapshot.repository),
            commit: snapshot.commit.clone(),
            path: path_string(&path),
        };
        let content = hugging_face_drafter_content(file, &material);
        self.remember_drafter_content(&reference, &content);
        Ok(DrafterCandidate {
            category: DrafterCategory::Other,
            automatic: false,
            withheld_reason,
            reference,
            name: format!("{}/{}", snapshot.repository, path_string(&path)),
            label: other_drafter_label(lineage),
            size_bytes: file.size_bytes,
            lineage,
            method: bound_method(&verdict),
            verdict,
            on_this_computer: self.models().has_installed_content(&content),
        })
    }

    /// The engine's assessment of a drafter for the target in `environment` at `context_choice`.
    async fn drafter_assessment(
        &self,
        environment: &Arc<AssessmentEnvironment>,
        target: &DrafterTarget,
        drafter: &DrafterMaterial,
        context_choice: ContextChoice,
        admission: AssessmentAdmission<'_>,
    ) -> Option<ModelAssessment> {
        self.assess_in_with_context_admission(
            environment,
            &target.material,
            Some(drafter),
            ModelMethod::Auto,
            context_choice,
            admission,
        )
        .await
        .map(|assessed| assessed.profile)
        .map_err(|error| tracing::warn!(%error, "drafter assessment failed"))
        .ok()
    }

    // Candidate assessment and bundles --------------------------------------------------------

    /// Finds the full catalog bundle matching a curated Hugging Face drafter reference so
    /// Magnitude-published drafters resolve offline without a Hub round-trip.
    fn curated_drafter_model_bundle(&self, reference: &DrafterReference) -> Option<ServableModelBundle> {
        let DrafterReference::HuggingFace { .. } = reference else {
            return None;
        };
        let key = reference_key(reference);
        self.assessor
            .release_catalog()
            .catalog()
            .models
            .iter()
            .find_map(|model| {
                let candidate_ref = catalog_draft_reference(model)?;
                (reference_key(&candidate_ref) == key)
                    .then(|| model.configuration.bundle.clone())
            })
    }

    async fn candidate_drafter_material(
        &self,
        drafter: &CandidateDrafter,
    ) -> Result<Option<DrafterMaterial>, InventoryError> {
        match &drafter.reference {
            DrafterReference::Embedded => Ok(None),
            DrafterReference::HuggingFace {
                repository,
                commit,
                path,
            } => {
                if let Some(bundle) = self.curated_drafter_model_bundle(&drafter.reference)
                    && let Ok(Some(material)) = self.drafter_material(bundle).await
                {
                    return Ok(Some(material));
                }
                let snapshot = self.snapshot(repository.as_str(), commit).await?;
                Ok(Some(
                    self.hugging_face_drafter(&snapshot, Path::new(path))
                        .await?,
                ))
            }
            DrafterReference::Local { path } => Ok(Some(self.local_drafter(path.clone())?)),
        }
    }

    async fn hugging_face_package(
        &self,
        snapshot: &HuggingFaceRepositorySnapshot,
        shards: &[PathBuf],
        projector: Option<&Path>,
    ) -> Result<ModelPackage, InventoryError> {
        let source = ModelPreviewSource {
            repository: snapshot.repository.clone(),
            revision: snapshot.commit.clone(),
            shards: shards.to_vec(),
            additional_components: projector
                .map(|projector| ModelPreviewComponentSource {
                    path: projector.to_path_buf(),
                    role: ModelPreviewComponentRole::Projector,
                })
                .into_iter()
                .collect(),
        };
        Ok(self
            .models()
            .hugging_face_package(&source, snapshot)
            .await?
            .0)
    }

    /// The downloadable package of a drafter, with the method its bundle declares.
    async fn drafter_package(
        &self,
        drafter: &CandidateDrafter,
    ) -> Result<Option<(SpeculativeDraftSource, SpeculativeMethod)>, InventoryError> {
        match &drafter.reference {
            DrafterReference::Embedded => Ok(Some((
                SpeculativeDraftSource::Embedded,
                SpeculativeMethod::Mtp,
            ))),
            DrafterReference::HuggingFace { .. } => {
                Ok(self.separate_drafter_package(&drafter.reference).await?.map(|draft| {
                    (
                        SpeculativeDraftSource::Separate { draft },
                        drafter.method.clone(),
                    )
                }))
            }
            DrafterReference::Local { .. } => Ok(None),
        }
    }

    /// The downloadable package of a separate drafter: a curated or Hugging Face file. Built-in
    /// heads and a file on this computer have none.
    async fn separate_drafter_package(
        &self,
        reference: &DrafterReference,
    ) -> Result<Option<ModelPackage>, InventoryError> {
        match reference {
            DrafterReference::Embedded | DrafterReference::Local { .. } => Ok(None),
            DrafterReference::HuggingFace {
                repository,
                commit,
                path,
            } => {
                if let Some((_, draft)) = self.curated_drafter_bundle(reference) {
                    return Ok(Some(draft));
                }
                let snapshot = self.snapshot(repository.as_str(), commit).await?;
                Ok(Some(
                    self.hugging_face_package(&snapshot, &[PathBuf::from(path)], None)
                        .await?,
                ))
            }
        }
    }
}

/// How the "different drafter" input names a drafter file, so a configured reference is checked
/// as one; built-in heads are listed by themselves.
fn drafter_input(reference: &DrafterReference) -> Option<String> {
    match reference {
        DrafterReference::Local { path } => path.to_str().map(str::to_owned),
        DrafterReference::HuggingFace {
            repository,
            commit,
            path,
        } => Some(format!("{}@{commit}:{path}", repository.as_str())),
        DrafterReference::Embedded => None,
    }
}

impl ManagedModelCandidates {
    /// The drafter an added model's download fetches with its target, for `choice`: the
    /// preselected automatic one, or the chosen reference as the engine binds it. A separate
    /// drafter already on this computer, in any location, is used where it is and never fetched;
    /// built-in heads come with the target. Once the model is here its projection attaches the
    /// same drafter, from the same enumeration (see `CustomModelPart::Drafter` for later fetches).
    async fn fetched_drafter(
        &self,
        candidate: &ModelCandidate,
        choice: &DrafterChoice,
    ) -> Result<Option<CandidateDrafter>, InventoryError> {
        let request = |other| DrafterCandidatesRequest::Candidate {
            candidate: candidate.clone(),
            other,
        };
        let chosen = match choice {
            DrafterChoice::None => return Ok(None),
            DrafterChoice::Auto => self
                .drafters(request(None))
                .await?
                .candidates
                .into_iter()
                .find(|candidate| candidate.automatic),
            DrafterChoice::Reference { reference } => self
                .drafters(request(drafter_input(reference)))
                .await?
                .candidates
                .into_iter()
                .find(|candidate| candidate.reference == *reference),
        };
        Ok(chosen
            .filter(|candidate| {
                candidate.reference == DrafterReference::Embedded || !candidate.on_this_computer
            })
            .and_then(|candidate| {
                Some(CandidateDrafter {
                    method: bound_method(&candidate.verdict)?,
                    reference: candidate.reference,
                })
            }))
    }

    /// An added model's files at `commit` with its projector (when `include_projector` is true)
    /// and the drafter it downloads with.
    async fn added_bundle(
        &self,
        added: &AddedModel,
        commit: String,
        choice: &DrafterChoice,
        include_projector: bool,
    ) -> Result<ServableModelBundle, InventoryError> {
        let snapshot = self.snapshot(added.repository.as_str(), &commit).await?;
        let primary = PathBuf::from(added.path.as_str());
        let shards = Box::pin(self.models().resolve_snapshot_shards(&snapshot, &primary)).await?;
        let projector_rel = include_projector
            .then(|| added.projector.as_deref())
            .flatten();
        let candidate = ModelCandidate {
            source: CandidateSource::HuggingFace {
                repository: added.repository.clone(),
                commit: commit.clone(),
            },
            target: shards
                .iter()
                .map(|path| path.to_string_lossy().into_owned())
                .collect(),
            projector: projector_rel.map(|path| CandidateFile {
                path: path.to_owned(),
                size_bytes: 0,
            }),
            drafter: None,
            context: ContextChoice::Auto,
        };
        let drafter = self.fetched_drafter(&candidate, choice).await?;
        let drafter = match &drafter {
            Some(drafter) => self.drafter_package(drafter).await?,
            None => None,
        };
        let projector = projector_rel.map(Path::new);
        let target = self
            .hugging_face_package(&snapshot, &shards, projector)
            .await?;
        let expected = shards.iter().cloned().collect::<BTreeSet<_>>();
        let resolved = target
            .files
            .iter()
            .filter(|file| file.role == ModelFileRole::Weights)
            .map(|file| file.path.clone())
            .collect::<BTreeSet<_>>();
        if expected != resolved {
            return Err(InventoryError::InvalidRequest(format!(
                "{} is not one complete GGUF at {commit}",
                added.model_id()
            )));
        }
        let vision = if include_projector {
            VisionChoice::Auto
        } else {
            VisionChoice::Disabled
        };
        Ok(match drafter {
            None => ServableModelBundle::Standalone {
                package: target,
                vision,
            },
            Some((draft_source, method)) => ServableModelBundle::SpeculativeDecoding {
                target,
                draft_source,
                method,
                vision,
            },
        })
    }

    /// An added model's update: its files at the commit its repository has moved to, keeping its
    /// projector where that commit still has it (unless vision is disabled), and a drafter it chose
    /// from the same repository moved to that commit where it is still there.
    async fn update_bundle(
        &self,
        added: &AddedModel,
        choice: &DrafterChoice,
        include_projector: bool,
    ) -> Result<ServableModelBundle, InventoryError> {
        let resolver = self.resolver.get().ok_or_else(|| {
            InventoryError::NotReady("custom models are not ready yet".to_owned())
        })?;
        let update = resolver.added_model_update(added).await?.ok_or_else(|| {
            InventoryError::NotFound(format!("{} has no update", added.model_id()))
        })?;
        let snapshot = self.snapshot(added.repository.as_str(), &update).await?;
        let has = |path: &str| snapshot_file(&snapshot, Path::new(path)).is_ok();
        let added = AddedModel {
            projector: added.projector.clone().filter(|projector| has(projector)),
            ..added.clone()
        };
        let choice = match choice {
            DrafterChoice::Reference {
                reference:
                    DrafterReference::HuggingFace {
                        repository, path, ..
                    },
            } if *repository == added.repository && has(path) => DrafterChoice::Reference {
                reference: DrafterReference::HuggingFace {
                    repository: repository.clone(),
                    commit: snapshot.commit.clone(),
                    path: path.clone(),
                },
            },
            choice => choice.clone(),
        };
        self.added_bundle(&added, snapshot.commit.clone(), &choice, include_projector)
            .await
    }
}

impl ModelAcquisition for ManagedModelCandidates {
    fn bundle(
        &self,
        model_id: ModelId,
        part: Option<LocalModelPart>,
    ) -> BoxFuture<'_, Result<Option<ServableModelBundle>, InventoryError>> {
        Box::pin(async move {
            let configuration = self.local.configuration().await?;
            let choice = configuration
                .drafters
                .iter()
                .find(|attachment| attachment.model_id == model_id)
                .map_or(DrafterChoice::Auto, |attachment| attachment.drafter.clone());
            let vision_choice = configuration
                .vision
                .iter()
                .find(|attachment| attachment.model_id == model_id)
                .map_or(VisionChoice::Auto, |attachment| attachment.vision);
            let include_projector = !vision_choice.is_disabled();
            let mut added = configuration
                .added
                .iter()
                .find(|added| added.model_id() == model_id)
                .cloned();
            let installed_local = if added.is_none() || matches!(part, Some(LocalModelPart::Projector))
            {
                self.local.list_local().await.ok().and_then(|listed| {
                    listed
                        .models
                        .into_iter()
                        .chain(listed.hidden)
                        .find(|model| model.model_id == model_id)
                        .map(|local| {
                            (
                                local.origin,
                                matches!(local.state, LocalModelState::Ready { .. }),
                                local.projector.map(|p| p.path),
                            )
                        })
                })
            } else {
                None
            };
            if added.is_none()
                && let Some((LocalModelOrigin::Added { repository, commit }, _, projector)) =
                    installed_local.as_ref()
                && let ParsedModelId::HuggingFace {
                    artifact_selector, ..
                } = model_id.parsed()
            {
                added = Some(AddedModel {
                    repository: repository.clone(),
                    path: artifact_selector,
                    revision: commit.clone(),
                    projector: projector
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().into_owned()),
                });
            }
            let not_added =
                || InventoryError::NotFound(format!("{model_id} is not a model added from Hugging Face"));
            match part {
                None => {
                    drop(installed_local);
                    let added = added.as_ref().ok_or_else(not_added)?;
                    // Fast path for exact Explore variants at their locked revision on Auto:
                    // reuse the verified locked package definition (respecting drafter_withheld).
                    if choice == DrafterChoice::Auto
                        && let Some(matched) = self.lineage.variant(&model_id)
                    {
                        let locked = &matched.model.configuration.bundle;
                        let target = magnitude_service_models::lineage::catalog_target(
                            &matched.model,
                        );
                        if matches!(
                            &target.source,
                            ModelPackageSource::HuggingFace {
                                repository,
                                revision,
                            } if repository.eq_ignore_ascii_case(added.repository.as_str())
                                && revision == &added.revision
                        ) {
                            let withheld = self
                                .resolver
                                .get()
                                .is_some_and(|r| r.model_drafter_withheld(&model_id));
                            let bundle = if withheld {
                                ServableModelBundle::Standalone {
                                    package: target.clone(),
                                    vision: VisionChoice::Auto,
                                }
                            } else {
                                locked.clone()
                            };
                            let bundle = if include_projector {
                                bundle
                            } else {
                                match bundle {
                                    ServableModelBundle::Standalone { package, .. } => {
                                        ServableModelBundle::Standalone {
                                            package: without_projector_package(&package),
                                            vision: VisionChoice::Disabled,
                                        }
                                    }
                                    ServableModelBundle::SpeculativeDecoding {
                                        target,
                                        draft_source,
                                        method,
                                        ..
                                    } => ServableModelBundle::SpeculativeDecoding {
                                        target: without_projector_package(&target),
                                        draft_source,
                                        method,
                                        vision: VisionChoice::Disabled,
                                    },
                                }
                            };
                            return Ok(Some(bundle));
                        }
                    }
                    self.added_bundle(added, added.revision.clone(), &choice, include_projector)
                        .await
                        .map(Some)
                }
                Some(LocalModelPart::Projector) => {
                    if let Some(matched) = self.lineage.variant(&model_id) {
                        let target = magnitude_service_models::lineage::catalog_target(
                            &matched.model,
                        );
                        if let Some(projector) = target
                            .files
                            .iter()
                            .find(|file| file.role == ModelFileRole::Projector)
                        {
                            if let Some((origin, true, Some(installed_projector))) =
                                installed_local.as_ref()
                                && installed_projector.ends_with(&projector.path)
                                && match (origin, &target.source) {
                                    (
                                        LocalModelOrigin::Added { commit, .. },
                                        ModelPackageSource::HuggingFace { revision, .. },
                                    ) => commit == revision,
                                    _ => true,
                                }
                            {
                                return Ok(None);
                            }
                            let files = vec![projector.clone()];
                            let package = ModelPackage {
                                id: magnitude_service_models::canonical_package_id(&files, &[]),
                                source: target.source.clone(),
                                files,
                                relationships: Vec::new(),
                                properties: target.properties.clone(),
                            };
                            return Ok(Some(ServableModelBundle::Standalone {
                                package,
                                vision: VisionChoice::Auto,
                            }));
                        }
                    }
                    let added = added.as_ref().ok_or_else(not_added)?;
                    let Some(projector_path) = &added.projector else {
                        return Ok(None);
                    };
                    if let Some((origin, true, Some(installed_projector))) =
                        installed_local.as_ref()
                        && matches!(
                            origin,
                            LocalModelOrigin::Added { commit, .. } if commit == &added.revision
                        )
                        && installed_projector.ends_with(Path::new(projector_path))
                    {
                        return Ok(None);
                    }
                    drop(installed_local);
                    let bundle = self
                        .added_bundle(added, added.revision.clone(), &DrafterChoice::None, true)
                        .await?;
                    let target = match bundle {
                        ServableModelBundle::Standalone { package, .. }
                        | ServableModelBundle::SpeculativeDecoding { target: package, .. } => {
                            package
                        }
                    };
                    let Some(projector) = target
                        .files
                        .iter()
                        .find(|file| {
                            file.role == ModelFileRole::Projector
                                && file.path.to_string_lossy() == *projector_path
                        })
                        .or_else(|| {
                            target
                                .files
                                .iter()
                                .find(|file| file.role == ModelFileRole::Projector)
                        })
                    else {
                        return Ok(None);
                    };
                    let files = vec![projector.clone()];
                    let package = ModelPackage {
                        id: magnitude_service_models::canonical_package_id(&files, &[]),
                        source: target.source.clone(),
                        files,
                        relationships: Vec::new(),
                        properties: target.properties.clone(),
                    };
                    Ok(Some(ServableModelBundle::Standalone {
                        package,
                        vision: VisionChoice::Auto,
                    }))
                }
                Some(LocalModelPart::Update) => self
                    .update_bundle(
                        added.as_ref().ok_or_else(not_added)?,
                        &choice,
                        include_projector,
                    )
                    .await
                    .map(Some),
                Some(LocalModelPart::Drafter) => {
                    let resolver = self.resolver.get().ok_or_else(|| {
                        InventoryError::NotReady("local models are not ready yet".to_owned())
                    })?;
                    let Some(reference) = resolver.custom_model_fetched_drafter(&model_id)? else {
                        return Ok(None);
                    };
                    Ok(self.separate_drafter_package(&reference).await?.map(|draft| {
                        ServableModelBundle::Standalone {
                            package: draft,
                            vision: VisionChoice::Auto,
                        }
                    }))
                }
            }
        })
    }
}

impl CatalogFingerprints for ManagedModelCandidates {
    fn catalog_fingerprints(&self) -> BoxFuture<'_, Vec<(ModelId, ModelFingerprint)>> {
        Box::pin(async move { self.catalog_facts().await.fingerprints.clone() })
    }
}

impl RecommendedVersions for ManagedModelCandidates {
    /// The version the repository's inspection at `commit` would recommend, with its verdict,
    /// found by assessing as few versions as that choice needs (see `search_recommendation`).
    fn recommended_version(
        &self,
        repository: String,
        commit: String,
        background: bool,
    ) -> BoxFuture<'_, SearchRecommendation> {
        Box::pin(async move {
            let Ok(repository) = HuggingFaceRepositoryId::new(repository) else {
                return SearchRecommendation::Unknown;
            };
            self.search_recommendation(&repository, &commit, background)
                .await
                .unwrap_or_else(|error| {
                    tracing::debug!(%error, "search recommendation failed");
                    SearchRecommendation::Unknown
                })
        })
    }
}

impl ModelCandidates for ManagedModelCandidates {
    fn inspect_with_progress(
        &self,
        request: CandidateInspectionRequest,
        progress: CandidateInspectionProgressSink,
    ) -> BoxFuture<'_, Result<CandidateInspection, InventoryError>> {
        Box::pin(async move {
            let progress = InspectionProgress::new(progress);
            match request {
                CandidateInspectionRequest::HuggingFace {
                    repository,
                    revision,
                } => {
                    self.inspect_hugging_face(repository, revision, &progress)
                        .await
                }
                CandidateInspectionRequest::Local { path } => {
                    self.inspect_local(path, &progress).await
                }
            }
        })
    }

    fn drafters(
        &self,
        request: DrafterCandidatesRequest,
    ) -> BoxFuture<'_, Result<DrafterCandidatesResponse, InventoryError>> {
        Box::pin(async move {
            let (target, context_choice, other) = match request {
                DrafterCandidatesRequest::Candidate { candidate, other } => {
                    let context = candidate.context;
                    (self.candidate_target(&candidate).await?, context, other)
                }
                DrafterCandidatesRequest::Model {
                    model_id,
                    other,
                    vision,
                } => {
                    let context = self.assessor.model_context_choice(&model_id);
                    (
                        self.model_target_with_vision(&model_id, Reach::Hub, vision)
                            .await?,
                        context,
                        other,
                    )
                }
            };
            let list = self
                .drafter_list(
                    &target,
                    context_choice,
                    other.as_deref(),
                    false,
                    &InspectionProgress::silent(),
                )
                .await?;
            Ok(DrafterCandidatesResponse {
                candidates: list.candidates,
                entered: list.entered,
            })
        })
    }

    fn contexts(
        &self,
        request: ContextCandidatesRequest,
    ) -> BoxFuture<'_, Result<ContextCandidatesResponse, InventoryError>> {
        Box::pin(async move { self.assess_contexts(request).await })
    }

    fn assess_candidate(
        &self,
        candidate: ModelCandidate,
    ) -> BoxFuture<'_, Result<ModelAssessment, InventoryError>> {
        Box::pin(async move {
            let target = self.candidate_target(&candidate).await?;
            let (drafter, method) = match &candidate.drafter {
                Some(drafter) => (
                    self.candidate_drafter_material(drafter).await?,
                    engine_method(&drafter.method),
                ),
                None => (None, ModelMethod::Plain),
            };
            Ok(self
                .assess_with_context(&target.material, drafter.as_ref(), method, candidate.context)
                .await?
                .profile)
        })
    }
}

// Helpers ------------------------------------------------------------------------------------

/// Run drafter verdicts with bounded concurrency, keeping their order and dropping the ones that
/// could not be assessed; a check that failed to read what it needs fails them all.
async fn collect_candidates(
    pending: Vec<
        impl std::future::Future<Output = Result<Option<DrafterCandidate>, InventoryError>>,
    >,
    progress: &InspectionProgress,
) -> Result<Vec<DrafterCandidate>, InventoryError> {
    progress.drafters_planned(pending.len());
    let checked = futures_util::stream::iter(pending.into_iter().map(|check| async {
        let candidate = check.await;
        progress.drafter_checked();
        candidate
    }))
    .buffered(super::background_assessment_concurrency())
    .collect::<Vec<_>>()
    .await;
    checked
        .into_iter()
        .filter_map(Result::transpose)
        .collect()
}

/// Runs the versions' checks with bounded concurrency, keeping their order and reporting each
/// version's verdict as soon as its own check finishes.
async fn checked_versions(
    pending: Vec<impl std::future::Future<Output = Option<CachedModelAssessment>>>,
    progress: &InspectionProgress,
) -> Vec<Option<CachedModelAssessment>> {
    futures_util::stream::iter(pending.into_iter().enumerate().map(|(index, check)| async move {
        let assessment = check.await;
        progress.version_checked(
            index,
            assessment.as_ref().map(|assessment| assessment.profile.clone()),
        );
        assessment
    }))
    .buffered(super::background_assessment_concurrency())
    .collect()
    .await
}

/// The versions an inspection returns, by label and size, before any is checked.
fn version_rows(targets: &[&ClassifiedGroup]) -> Vec<(String, u64)> {
    let labels = distinct_labels(
        &targets
            .iter()
            .map(|group| (&group.group, group.quantization.as_deref(), group.embedded_mtp))
            .collect::<Vec<_>>(),
    );
    labels
        .into_iter()
        .zip(targets)
        .map(|(label, group)| (label, group.group.size_bytes()))
        .collect()
}

/// Whether a file's name calls it a projector, which only orders and hides it before its header
/// is read.
fn is_projector_name(path: &Path) -> bool {
    path_string(path).to_lowercase().contains("mmproj")
}

fn is_commit(revision: &str) -> bool {
    (40..=64).contains(&revision.len())
        && revision
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

enum CandidateHeaderSource {
    Release(magnitude_service_models::ReleaseBundleHeaders),
    Files,
    Stored {
        store: Arc<ManagedModelStore>,
        known: BTreeMap<PathBuf, String>,
        known_sizes: BTreeMap<PathBuf, u64>,
        releases: Vec<magnitude_service_models::ReleaseBundleHeaders>,
    },
}

impl CandidateHeaderSource {
    fn prepare(
        self,
        paths: &ModelPackagePaths,
        structure: &magnitude_engine::assessment::AssessmentStructure,
    ) -> Result<(PreparedModelAssessment, u32), InventoryError> {
        match self {
            Self::Release(headers) => ModelAssessor::prepare_from_headers(paths, &headers, structure),
            Self::Files => ModelAssessor::prepare_from_headers(paths, &FileHeaders, structure),
            Self::Stored {
                store,
                known,
                known_sizes,
                releases,
            } => StoredHeaders::read(&store, known, known_sizes, releases, |headers| {
                ModelAssessor::prepare_from_headers(paths, headers, structure)
            }),
        }
    }
}

fn bundle_for_assessment(
    target: &TargetMaterial,
    drafter: Option<&DrafterMaterial>,
    method: ModelMethod,
) -> Option<ServableModelBundle> {
    let target_pkg = target.package.as_ref()?;
    let vision = if target.projector.is_none() && target_pkg.has_projector() {
        VisionChoice::Disabled
    } else {
        VisionChoice::Auto
    };
    match (drafter, method) {
        (None, ModelMethod::Plain) => Some(ServableModelBundle::Standalone {
            package: target_pkg.clone(),
            vision,
        }),
        (None, ModelMethod::Mtp) => Some(ServableModelBundle::SpeculativeDecoding {
            target: target_pkg.clone(),
            draft_source: SpeculativeDraftSource::Embedded,
            method: SpeculativeMethod::Mtp,
            vision,
        }),
        (Some(drafter), method) => {
            let draft_pkg = drafter.package.as_ref()?;
            let method = match method {
                ModelMethod::DFlash => SpeculativeMethod::DFlash,
                ModelMethod::DFlash2 => SpeculativeMethod::DFlash2,
                ModelMethod::DSpark => SpeculativeMethod::DSpark,
                ModelMethod::LiLiCorr => SpeculativeMethod::LiLiCorr,
                ModelMethod::Mtp => SpeculativeMethod::Mtp,
                ModelMethod::Plain | ModelMethod::Auto => return None,
            };
            Some(ServableModelBundle::SpeculativeDecoding {
                target: target_pkg.clone(),
                draft_source: SpeculativeDraftSource::Separate {
                    draft: draft_pkg.clone(),
                },
                method,
                vision,
            })
        }
        _ => None,
    }
}

fn without_projector_package(package: &ModelPackage) -> ModelPackage {
    let files: Vec<_> = package
        .files
        .iter()
        .filter(|file| file.role != ModelFileRole::Projector)
        .cloned()
        .collect();
    let relationships: Vec<_> = package
        .relationships
        .iter()
        .filter(|rel| {
            !matches!(
                rel,
                magnitude_service_contracts::models::ModelFileRelationship::ProjectorFor { .. }
            )
        })
        .cloned()
        .collect();
    ModelPackage {
        id: magnitude_service_models::canonical_package_id(&files, &relationships),
        source: package.source.clone(),
        files,
        relationships,
        properties: package.properties.clone(),
    }
}

fn engine_method(method: &SpeculativeMethod) -> ModelMethod {
    match method {
        SpeculativeMethod::Mtp => ModelMethod::Mtp,
        SpeculativeMethod::DFlash => ModelMethod::DFlash,
        SpeculativeMethod::DFlash2 => ModelMethod::DFlash2,
        SpeculativeMethod::DSpark => ModelMethod::DSpark,
        SpeculativeMethod::LiLiCorr => ModelMethod::LiLiCorr,
    }
}

fn verdict_of(assessment: &ModelAssessment) -> DrafterVerdict {
    match assessment {
        ModelAssessment::Fits { drafter, .. } | ModelAssessment::DoesNotFit { drafter, .. } => {
            drafter.clone()
        }
        ModelAssessment::Unsupported {
            reasons, detail, ..
        } => DrafterVerdict::Rejected {
            reasons: reasons.clone(),
            detail: detail.clone(),
        },
    }
}

fn bound_method(verdict: &DrafterVerdict) -> Option<SpeculativeMethod> {
    match verdict {
        DrafterVerdict::Bound { method, .. } => Some(method.clone()),
        DrafterVerdict::None | DrafterVerdict::Rejected { .. } => None,
    }
}

/// Outcome of comparing a target's early normalization weights against catalog
/// models of the same shape.
#[derive(Clone, Debug, PartialEq, Eq)]
enum WeightMatch {
    /// Weights share lineage with this catalog model.
    Matched(ModelId),
    /// Weights were sampled and compared against catalog references of this
    /// shape, and explicitly diverged beyond `LINEAGE_DIVERGENCE` from every
    /// listed catalog model (for example a different generation of the same
    /// architecture shape such as Qwen3.6-35B-A3B vs Qwen3.5-35B-A3B).
    Rejected(BTreeSet<ModelId>),
    /// No comparable weight sample was available for either the target or any
    /// catalog model of its shape.
    Unavailable,
}

fn evaluate_weight_match(
    sample: &WeightSample,
    references: &[(&ModelId, &WeightSample)],
) -> WeightMatch {
    let mut best: Option<(f64, &ModelId)> = None;
    let mut rejected = BTreeSet::new();
    for &(model_id, reference) in references {
        let Some(divergence) = sample.divergence(reference) else {
            continue;
        };
        if sample.shares_lineage_with(reference) {
            if best.is_none_or(|(best_div, _)| divergence < best_div) {
                best = Some((divergence, model_id));
            }
        } else {
            rejected.insert(model_id.clone());
        }
    }
    if let Some((_, model_id)) = best {
        WeightMatch::Matched(model_id.clone())
    } else if !rejected.is_empty() {
        WeightMatch::Rejected(rejected)
    } else {
        WeightMatch::Unavailable
    }
}

fn resolve_fingerprint_match(
    fingerprint: &ModelFingerprint,
    catalog: &[(ModelId, ModelFingerprint)],
    weight_match: &WeightMatch,
) -> Option<ModelId> {
    match weight_match {
        WeightMatch::Matched(model_id) => Some(model_id.clone()),
        WeightMatch::Rejected(rejected) => catalog
            .iter()
            .find(|(model_id, candidate)| {
                !rejected.contains(model_id) && candidate == fingerprint
            })
            .map(|(model_id, _)| model_id.clone())
            .or_else(|| {
                ModelShape::of(fingerprint)
                    .variant_of(catalog)
                    .filter(|model_id| !rejected.contains(model_id))
            }),
        WeightMatch::Unavailable => catalog
            .iter()
            .find(|(_, candidate)| candidate == fingerprint)
            .map(|(model_id, _)| model_id.clone())
            .or_else(|| ModelShape::of(fingerprint).variant_of(catalog)),
    }
}

fn lineage_kind(drafter: &BTreeSet<String>, related: &BTreeSet<String>) -> DrafterLineage {
    if drafter.is_disjoint(related) {
        DrafterLineage::None
    } else {
        DrafterLineage::Lineage
    }
}

fn is_bound(verdict: &DrafterVerdict) -> bool {
    matches!(verdict, DrafterVerdict::Bound { .. })
}

/// Whether automatic choice may take a candidate the engine binds: its source shows it was made
/// for this target. A drafter the user entered never is, nor is a catalog drafter matched by shape
/// alone: one architecture and size share every fingerprinted dimension and often the token table
/// across model generations, and a drafter trained on another generation's hidden states binds but
/// slows decoding.
fn known_to_work(candidate: &DrafterCandidate) -> bool {
    candidate.category != DrafterCategory::Other
        && candidate.lineage != DrafterLineage::Fingerprint
}

fn fits(assessment: &ModelAssessment) -> bool {
    matches!(assessment, ModelAssessment::Fits { .. })
}

/// Single-owner pre-load drafter admission gate: compares a bound automatic drafter
/// assessment against plain serving on this machine.
///
/// Pre-load admission is strictly fit-based: any bound automatic drafter that fits is admitted,
/// and runtime adaptive draft control decides whether drafting pays off on real traffic.
/// Rejects with [`DrafterWithheldReason::DoesNotFit`] only when either plain or drafted does
/// not fit.
fn drafter_admission(
    plain: &ModelAssessment,
    drafted: &ModelAssessment,
) -> Result<(), DrafterWithheldReason> {
    if fits(plain) && fits(drafted) {
        Ok(())
    } else {
        Err(DrafterWithheldReason::DoesNotFit)
    }
}

/// Evaluates the single-owner fit-based drafter admission rule on a pair of engine context-rung
/// assessments (`plain`, `drafted`), so `context_candidates`, model assessment, and live load all
/// agree on when an `Auto` drafter is admitted vs withheld at any rung.
fn rung_drafter_admitted(
    plain: &ContextRungAssessment,
    drafted: &ContextRungAssessment,
) -> Result<(), DrafterWithheldReason> {
    match (&plain.execution, &drafted.execution) {
        (ModelExecution::Fits { .. }, ModelExecution::Fits { .. }) => Ok(()),
        _ => Err(DrafterWithheldReason::DoesNotFit),
    }
}

/// Single-owner drafter fit verdict shared across automatic candidates,
/// fingerprint-matched catalog drafters, explicit `other_drafter` candidates
/// (`DrafterReference::Local` and `HuggingFace`), and Explore drafter fit
/// checks: returns `Some(DrafterWithheldReason::DoesNotFit)` whenever `verdict`
/// is bound and either `drafted` (or `plain`, when provided) does not fit.
fn drafter_fit_withheld(
    verdict: &DrafterVerdict,
    plain: Option<&ModelAssessment>,
    drafted: &ModelAssessment,
) -> Option<DrafterWithheldReason> {
    if !is_bound(verdict) {
        return None;
    }
    if !fits(drafted) || plain.is_some_and(|plain| !fits(plain)) {
        Some(DrafterWithheldReason::DoesNotFit)
    } else {
        None
    }
}

/// Whether a candidate should be selected automatically, and its single-owner
/// fit verdict (`DoesNotFit` when bound and unable to fit on this machine).
fn automatic_admission(
    eligible: bool,
    verdict: &DrafterVerdict,
    plain: &ModelAssessment,
    drafted: &ModelAssessment,
) -> (bool, Option<DrafterWithheldReason>) {
    let withheld_reason = drafter_fit_withheld(verdict, Some(plain), drafted);
    let automatic = eligible && is_bound(verdict) && withheld_reason.is_none();
    (automatic, withheld_reason)
}

/// Candidates in automatic-choice order: by category (`DrafterCategory`'s order), then by method
/// (LiLiCorr, DFlash2, DSpark, DFlash, MTP; one with no known method last), then the smaller
/// download (0 when already on this computer), then smaller actual file/memory size (`size_bytes`)
/// so a cached `EQ4` beats a cached `BF16` instead of alphabetical filename order.
fn in_choice_order(mut candidates: Vec<DrafterCandidate>) -> Vec<DrafterCandidate> {
    candidates.sort_by_key(|candidate| {
        (
            candidate.category,
            candidate.method.as_ref().map_or(usize::MAX, method_rank),
            download_bytes(candidate),
            candidate.size_bytes,
        )
    });
    candidates
}

/// The speculation order of the model radar: LiLiCorr (DFlash2's
/// convolved backbone with a corrector over its candidates), DFlash2,
/// DSpark, DFlash, then MTP.
fn method_rank(method: &SpeculativeMethod) -> usize {
    match method {
        SpeculativeMethod::LiLiCorr => 0,
        SpeculativeMethod::DFlash2 => 1,
        SpeculativeMethod::DSpark => 2,
        SpeculativeMethod::DFlash => 3,
        SpeculativeMethod::Mtp => 4,
    }
}

fn download_bytes(candidate: &DrafterCandidate) -> u64 {
    if candidate.on_this_computer {
        0
    } else {
        candidate.size_bytes
    }
}

/// Each file of a version with its SHA-256 as the snapshot lists it; `None` when any is unknown.
fn snapshot_weights(
    snapshot: &HuggingFaceRepositorySnapshot,
    group: &GgufGroup,
) -> Option<BTreeSet<(PathBuf, String)>> {
    group
        .files
        .iter()
        .map(
            |file| match &snapshot_file(snapshot, &file.path).ok()?.content {
                ContentIdentity::Sha256 { value } => Some((file.path.clone(), value.clone())),
                _ => None,
            },
        )
        .collect()
}

fn draft_weight_path(draft_model: Option<&ResolvedModel>) -> Result<PathBuf, InventoryError> {
    draft_model
        .and_then(|model| {
            model
                .components
                .iter()
                .filter(|component| {
                    matches!(
                        component.role,
                        ComponentRole::Weights | ComponentRole::Draft
                    )
                })
                .map(|component| component.path.clone())
                .min()
        })
        .ok_or_else(|| InventoryError::Integrity("the draft resolved without weights".to_owned()))
}

/// The candidates automatic choice may take, in its order (see `DrafterCandidate::automatic`).
fn automatic(candidates: Vec<DrafterCandidate>) -> Vec<DrafterCandidate> {
    candidates
        .into_iter()
        .filter(|candidate| candidate.automatic)
        .collect()
}

fn recommended(candidates: Vec<DrafterCandidate>) -> Option<DrafterCandidate> {
    automatic(candidates).into_iter().next()
}

fn other_drafter_label(lineage: DrafterLineage) -> String {
    match lineage {
        DrafterLineage::None => "Untested".to_owned(),
        DrafterLineage::Exact | DrafterLineage::Lineage | DrafterLineage::Fingerprint => {
            "Entered by you".to_owned()
        }
    }
}

/// A target's drafter candidates, and the listed reference its different drafter resolves to.
#[derive(Default)]
struct DrafterList {
    candidates: Vec<DrafterCandidate>,
    entered: Option<DrafterReference>,
}

fn reference_key(reference: &DrafterReference) -> String {
    match reference {
        DrafterReference::HuggingFace {
            repository,
            commit,
            path,
        } => format!("hf:{}@{commit}/{path}", repository.as_str().to_lowercase()),
        DrafterReference::Local { path } => format!("local:{}", path.display()),
        DrafterReference::Embedded => "embedded".to_owned(),
    }
}

/// The catalog drafter's file as a Hugging Face reference.
fn catalog_draft_reference(
    model: &magnitude_service_models::RecommendableModel,
) -> Option<DrafterReference> {
    let ServableModelBundle::SpeculativeDecoding {
        draft_source: SpeculativeDraftSource::Separate { draft },
        ..
    } = &model.configuration.bundle
    else {
        return None;
    };
    let ModelPackageSource::HuggingFace {
        repository,
        revision,
    } = &draft.source
    else {
        return None;
    };
    let path = draft
        .files
        .iter()
        .filter(|file| matches!(file.role, ModelFileRole::Weights | ModelFileRole::Draft))
        .map(|file| file.path.clone())
        .min()?;
    Some(DrafterReference::HuggingFace {
        repository: hugging_face_id(repository),
        commit: revision.clone(),
        path: path_string(&path),
    })
}

/// The catalog drafter's file as a Hugging Face reference key, so the same file found elsewhere
/// is not listed twice.
fn catalog_draft_key(
    model: &magnitude_service_models::RecommendableModel,
) -> Option<String> {
    catalog_draft_reference(model).map(|reference| reference_key(&reference))
}

/// A single-file Hugging Face drafter's bytes: the header digest its material was read with, its
/// size, and its Hub SHA-256 when the Hub gives one.
fn hugging_face_drafter_content(
    file: &HuggingFaceRepositoryFile,
    material: &DrafterMaterial,
) -> DrafterContent {
    DrafterContent {
        header_digest: Some(material.identity.clone()),
        sha256: sha256_of(file).map(str::to_owned),
        size_bytes: file.size_bytes,
    }
}

/// The name Magnitude gives the drafter it ships for a catalog model, such as "Magnitude DFlash
/// for Qwen3.5 4B".
fn catalog_drafter_name(method: &SpeculativeMethod, model: &str) -> String {
    format!("Magnitude {} for {model}", method_name(method))
}

fn embedded_drafter_name(method: Option<&SpeculativeMethod>) -> String {
    match method {
        Some(SpeculativeMethod::Mtp) | None => "MTP heads".to_owned(),
        Some(method) => format!("{} heads", method_name(method)),
    }
}

fn method_name(method: &SpeculativeMethod) -> &'static str {
    match method {
        SpeculativeMethod::Mtp => "MTP",
        SpeculativeMethod::DFlash => "DFlash",
        SpeculativeMethod::DFlash2 => "DFlash2",
        SpeculativeMethod::DSpark => "DSpark",
        SpeculativeMethod::LiLiCorr => "LiLiCorr",
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map_or_else(
        || path_string(path),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// The identity of exact header material: each file's path and header digest, in path order.
fn header_identity(headers: impl IntoIterator<Item = (String, String)>) -> String {
    let mut headers = headers.into_iter().collect::<Vec<_>>();
    headers.sort();
    headers
        .into_iter()
        .map(|(path, digest)| format!("{path}={digest}"))
        .collect::<Vec<_>>()
        .join(",")
}

fn hugging_face_id(repository: &str) -> HuggingFaceRepositoryId {
    HuggingFaceRepositoryId::new(repository.to_owned())
        .unwrap_or_else(|_| HuggingFaceRepositoryId::new("invalid/repository").expect("valid id"))
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

fn package_bytes(package: &ModelPackage) -> u64 {
    package.files.iter().map(|file| file.size_bytes).sum()
}

fn bundle_target(bundle: &ServableModelBundle) -> &ModelPackage {
    bundle.target_package()
}

/// The resolved ordered target shard paths and optional projector.
fn resolved_paths(model: &ResolvedModel) -> Result<(Vec<PathBuf>, Option<PathBuf>), InventoryError> {
    let mut weight_components = model
        .components
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Shard | ComponentRole::Draft
            )
        })
        .collect::<Vec<_>>();
    weight_components.sort_by_key(|component| (component.shard_index.unwrap_or(0), &component.path));
    let target_shards = weight_components
        .into_iter()
        .map(|component| component.path.clone())
        .collect::<Vec<_>>();
    if target_shards.is_empty() {
        return Err(InventoryError::NotReady(
            "model has no runnable weights".to_owned(),
        ));
    }
    let projector = model
        .components
        .iter()
        .find(|component| component.role == ComponentRole::Projector)
        .map(|component| component.path.clone());
    Ok((target_shards, projector))
}

fn snapshot_file<'a>(
    snapshot: &'a HuggingFaceRepositorySnapshot,
    path: &Path,
) -> Result<&'a HuggingFaceRepositoryFile, InventoryError> {
    snapshot
        .gguf_files
        .iter()
        .find(|file| file.path == path)
        .ok_or_else(|| {
            InventoryError::NotFound(format!(
                "{} is not in {} at {}",
                path.display(),
                snapshot.repository,
                snapshot.commit
            ))
        })
}

fn sha256_of(file: &HuggingFaceRepositoryFile) -> Option<&str> {
    match &file.content {
        magnitude_service_contracts::ContentIdentity::Sha256 { value } => Some(value),
        _ => None,
    }
}

/// GGUFs beneath `root`, relative to it, at most `depth` directories deep. Partial downloads and
/// hidden files are skipped.
fn classified_group(
    group: GgufGroup,
    header_digest: String,
    classification: magnitude_service_models::candidate_files::HeaderClassification,
) -> ClassifiedGroup {
    ClassifiedGroup {
        role: classification.role,
        quantization: classification.quantization,
        embedded_mtp: classification.embedded_mtp,
        base_repositories: classification.base_repositories,
        header_digest,
        local_digest: None,
        local_id: None,
        group,
        unreadable: None,
    }
}

/// An inspected repository's or folder's developer: its repository's organization, else a base
/// model its versions' headers declare, else the catalog model it is a variant of, else the lab of
/// its target architecture's catalog family.
fn inspection_developer(
    repository: Option<&str>,
    targets: &[&ClassifiedGroup],
    variant_of: Option<&ModelId>,
) -> Option<ModelDeveloper> {
    let base_repositories = targets
        .iter()
        .flat_map(|group| group.base_repositories.iter().cloned())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let architecture = targets.iter().find_map(|group| match &group.role {
        CandidateFileRole::Target { architecture } => architecture.as_deref(),
        _ => None,
    });
    magnitude_service_models::model_developers().resolve(DeveloperEvidence {
        repository,
        base_repositories: &base_repositories,
        variant_of,
        architecture,
    })
}

/// A file whose header is invalid, such as one with a tensor type the engine doesn't know: a
/// version of its repository that can't be read, never a reason to fail the inspection.
fn unreadable_group(group: GgufGroup, detail: String) -> ClassifiedGroup {
    ClassifiedGroup {
        role: CandidateFileRole::Target { architecture: None },
        header_digest: String::new(),
        local_digest: None,
        local_id: None,
        quantization: None,
        embedded_mtp: false,
        base_repositories: BTreeSet::new(),
        group,
        unreadable: Some(detail),
    }
}

/// A local folder's GGUF groups classified through the identity cache: each file is read at most
/// once, and an unchanged one not at all.
fn classify_local(
    store: &ManagedModelStore,
    root: &Path,
    files: &[CandidateGguf],
    architectures: &RecognizedArchitectures,
) -> Vec<ClassifiedGroup> {
    magnitude_service_models::candidate_files::resolve_local_split_groups(root, files)
        .into_iter()
        .filter_map(|group| {
            let (gguf, classification) = store
                .classify_local_gguf(&root.join(&group.primary().path), architectures)
                .ok()?;
            let local_digest =
                local_digest(store, group.files.iter().map(|file| root.join(&file.path)));
            let inspection = gguf.inspection;
            Some(ClassifiedGroup {
                role: classification.role,
                quantization: classification.quantization,
                embedded_mtp: classification.embedded_mtp,
                base_repositories: classification.base_repositories,
                local_id: local_digest.as_deref().and_then(|digest| {
                    magnitude_service_models::gguf::local_model_id(
                        digest,
                        inspection.name.as_deref(),
                        inspection.architecture.as_deref(),
                        inspection.file_type.as_deref(),
                    )
                    .ok()
                }),
                header_digest: inspection.header_digest,
                local_digest,
                group,
                unreadable: None,
            })
        })
        .collect()
}

/// The `local:` digest of a model's shards, first shard first, from the identity cache.
fn local_digest(
    store: &ManagedModelStore,
    shards: impl IntoIterator<Item = PathBuf>,
) -> Option<String> {
    let samples = shards
        .into_iter()
        .map(|shard| store.local_gguf(&shard).ok()?.inspection.content_sample)
        .collect::<Option<Vec<_>>>()?;
    Some(magnitude_service_models::gguf::local_model_digest(
        samples.iter().map(String::as_str),
    ))
}

/// The header digest of a file, from the identity cache.
fn header_digest(store: &ManagedModelStore, path: &Path) -> Option<String> {
    store
        .local_gguf(path)
        .ok()
        .map(|gguf| gguf.inspection.header_digest)
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
struct LocalEnrichmentFolderEntry {
    name: String,
    len: u64,
    modified: Option<(u64, u32)>,
    link_target: Option<String>,
}

/// Digest entries for `.gguf` files in a local folder matching `scan_ggufs`:
/// skips dotfiles and follows symlinks (`std::fs::metadata`) so symlinked
/// Hugging Face snapshot entries (`snapshots/<rev>/*.gguf -> ../../blobs/<sha>`)
/// participate in `local_enrichment_evidence` invalidation.
fn local_enrichment_folder_entries(
    path: &Path,
    prefix: Option<&str>,
) -> Vec<LocalEnrichmentFolderEntry> {
    let mut entries = Vec::new();
    if let Ok(read_dir) = std::fs::read_dir(path) {
        for entry in read_dir.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.starts_with('.') {
                continue;
            }
            if !name_str.to_ascii_lowercase().ends_with(".gguf") {
                continue;
            }
            if prefix.is_some_and(|prefix| !name_str.starts_with(prefix)) {
                continue;
            }
            let entry_path = entry.path();
            if let Ok(meta) = std::fs::metadata(&entry_path)
                && meta.is_file()
            {
                let modified = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| (d.as_secs(), d.subsec_nanos()));
                let link_target = std::fs::read_link(&entry_path)
                    .ok()
                    .map(|target| path_string(&target));
                entries.push(LocalEnrichmentFolderEntry {
                    name: name_str.to_owned(),
                    len: meta.len(),
                    modified,
                    link_target,
                });
            }
        }
    }
    entries.sort();
    entries
}

/// GGUF files under `root`, named by the paths the user sees: a symlinked file (a Hugging Face
/// cache snapshot entry, or any link) is listed under its own name and read through the link.
fn scan_ggufs(root: &Path, depth: usize) -> Vec<CandidateGguf> {
    let mut found = Vec::new();
    let mut pending = vec![(root.to_path_buf(), 0_usize)];
    while let Some((directory, level)) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            if found.len() >= MAX_LOCAL_SCAN_FILES {
                return found;
            }
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if file_type.is_dir() && level + 1 < depth {
                pending.push((path, level + 1));
            } else if (file_type.is_file() || file_type.is_symlink())
                && name.to_ascii_lowercase().ends_with(".gguf")
                && let Ok(metadata) = std::fs::metadata(&path)
                && metadata.is_file()
                && let Ok(relative) = path.strip_prefix(root)
            {
                found.push(CandidateGguf {
                    path: relative.to_path_buf(),
                    size_bytes: metadata.len(),
                });
            }
        }
    }
    found.sort_by(|left, right| left.path.cmp(&right.path));
    found
}

/// The projector a vision target uses: the only one, or the smallest of several.
fn choose_projector(classified: &[ClassifiedGroup]) -> Option<&ClassifiedGroup> {
    classified
        .iter()
        .filter(|group| group.role == CandidateFileRole::Projector && group.group.files.len() == 1)
        .min_by_key(|group| (group.group.size_bytes(), group.group.primary().path.clone()))
}

/// The candidate one version of an inspection is: its shards in order and the inspection's
/// projector, with the drafter left to automatic choice.
fn version_candidate(
    source: &CandidateSource,
    group: &ClassifiedGroup,
    projector: Option<CandidateFile>,
) -> ModelCandidate {
    ModelCandidate {
        source: source.clone(),
        target: group
            .group
            .files
            .iter()
            .map(|file| path_string(&file.path))
            .collect(),
        projector,
        drafter: None,
        context: ContextChoice::Auto,
    }
}

fn candidate_file(file: &CandidateGguf) -> CandidateFile {
    CandidateFile {
        path: path_string(&file.path),
        size_bytes: file.size_bytes,
    }
}

/// One target version with its verdict, its canonical identity, and the model already on this
/// computer with the same bytes.
struct AssessedVersion<'a> {
    group: &'a ClassifiedGroup,
    assessment: Option<CachedModelAssessment>,
    model_id: ModelId,
    on_this_computer: Option<ModelId>,
    drafter: Option<DrafterCandidate>,
}

/// A version's assessment as inspection composes it: the recommended version with the drafter it
/// is served with and that drafter, every other version plain.
struct ComposedVersion {
    assessment: Option<CachedModelAssessment>,
    drafter: Option<DrafterCandidate>,
}

fn hugging_face_model_id(repository: &str, group: &GgufGroup) -> Option<ModelId> {
    let repository = HuggingFaceRepositoryId::new(repository.to_owned()).ok()?;
    let selector = magnitude_service_contracts::models::HuggingFaceArtifactSelector::new(
        path_string(&group.primary().path),
    )
    .ok()?;
    Some(ModelId::hugging_face(&repository, &selector))
}

/// Where a model's "in this folder" drafters come from. An added model and a model whose Hub
/// repository snapshot was read list that repository's drafters instead; a model from a known
/// repository read offline is offered only that repository's flat files; any other model, its
/// own folder.
fn drafter_folder(
    origin: &LocalModelOrigin,
    repository: Option<&str>,
    snapshot_read: bool,
    parent: Option<&Path>,
) -> Option<DrafterFolder> {
    let path = parent?.to_path_buf();
    match (origin, repository) {
        (LocalModelOrigin::Added { .. }, _) => None,
        (_, Some(_)) if snapshot_read => None,
        (_, Some(repository)) => {
            let (owner, name) = repository.split_once('/')?;
            Some(DrafterFolder {
                path,
                prefix: Some(magnitude_service_models::llama_cpp_flat_prefix(owner, name)),
            })
        }
        (_, None) => Some(DrafterFolder::whole(path)),
    }
}

/// The cache key of an assessment: the environment (engine build, backend, device and its
/// bandwidth), the exact header material and the method. Material is identified by header digest,
/// so copies of the same file share one assessment.
fn build_context_candidates_response(
    plain: Option<(u32, Vec<ContextRungAssessment>)>,
    drafted: Option<(SpeculativeMethod, Vec<ContextRungAssessment>)>,
) -> Result<ContextCandidatesResponse, InventoryError> {
    let Some((native_limit, plain_rungs)) = plain else {
        return Err(InventoryError::ModelUnsupported {
            message: "Magnitude can't run this model on this computer".to_owned(),
            reasons: Vec::new(),
        });
    };
    let floor = native_limit.min(SERVED_CONTEXT_FLOOR);
    let drafted_by_tokens: BTreeMap<u32, &ContextRungAssessment> = drafted
        .as_ref()
        .map(|(_, rungs)| rungs.iter().map(|r| (r.tokens, r)).collect())
        .unwrap_or_default();
    let draft_method = drafted.as_ref().map(|(method, _)| method.clone());

    let plain_auto = select_auto_context_rung(native_limit, &plain_rungs);
    let drafted_auto = drafted
        .as_ref()
        .and_then(|(_, rungs)| select_auto_context_rung(native_limit, rungs));
    let auto_fits_with_drafter = match (plain_auto, drafted_auto) {
        (Some(plain_rung), Some(drafted_rung)) => {
            rung_drafter_admitted(plain_rung, drafted_rung).is_ok()
        }
        _ => false,
    };
    let auto_rung = if auto_fits_with_drafter {
        drafted_auto.map(|r| r.tokens)
    } else {
        plain_auto.map(|r| r.tokens)
    };
    let auto_shortfall_bytes = if auto_rung.is_none() {
        plain_rungs
            .iter()
            .rev()
            .find(|r| r.tokens >= floor)
            .and_then(|r| match &r.execution {
                ModelExecution::DoesNotFit(shortfall) => Some(shortfall.deficit_bytes.get()),
                ModelExecution::Fits { .. } => None,
            })
    } else {
        None
    };

    let mut previews = Vec::with_capacity(plain_rungs.len());
    for plain_rung in &plain_rungs {
        let drafted_rung = drafted_by_tokens.get(&plain_rung.tokens).copied();
        let drafted_admitted = match drafted_rung {
            Some(drafted_rung) => rung_drafter_admitted(plain_rung, drafted_rung).is_ok(),
            None => false,
        };
        let chosen = if drafted_admitted {
            drafted_rung.unwrap()
        } else {
            plain_rung
        };
        let drafter_effect = match (&draft_method, auto_rung.is_some()) {
            (Some(method), true) => {
                if !auto_fits_with_drafter && drafted_admitted {
                    Some(ContextDrafterEffect::Unlocks {
                        method: method.clone(),
                    })
                } else if auto_fits_with_drafter
                    && !drafted_admitted
                    && matches!(plain_rung.execution, ModelExecution::Fits { .. })
                {
                    Some(ContextDrafterEffect::Withholds {
                        method: method.clone(),
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
        let preview = match &chosen.execution {
            ModelExecution::Fits { fit, residency } => {
                let memory_bytes = fit.breakdown.weights_bytes
                    + fit.breakdown.context_bytes
                    + fit.breakdown.overhead_bytes;
                ContextRungPreview {
                    tokens: chosen.tokens,
                    is_native: chosen.tokens == native_limit,
                    fits: true,
                    shortfall_bytes: None,
                    memory_bytes,
                    placement: Some(map_model_placement(&fit.placement, chosen.mesh.as_ref())),
                    residency: Some(map_model_residency(
                        residency.clone(),
                        &performance_depths(fit.fit_context_tokens),
                    )?),
                    drafter_effect,
                }
            }
            ModelExecution::DoesNotFit(shortfall) => {
                let memory_bytes = shortfall
                    .domains
                    .iter()
                    .map(|d| d.required_bytes)
                    .fold(0_u64, u64::saturating_add);
                ContextRungPreview {
                    tokens: chosen.tokens,
                    is_native: chosen.tokens == native_limit,
                    fits: false,
                    shortfall_bytes: Some(shortfall.deficit_bytes.get()),
                    memory_bytes,
                    placement: None,
                    residency: None,
                    drafter_effect: None,
                }
            }
        };
        previews.push(preview);
    }

    Ok(ContextCandidatesResponse {
        native_limit,
        auto_rung,
        auto_shortfall_bytes,
        rungs: previews,
    })
}

fn assessment_evidence(
    environment: &magnitude_service_contracts::models::AssessmentEnvironmentId,
    target: &str,
    drafter: Option<&str>,
    method: &ModelMethod,
    context_choice: ContextChoice,
) -> String {
    use serde_json::Value;
    let context = match context_choice {
        ContextChoice::Auto => Value::Null,
        ContextChoice::Fixed { tokens } => Value::from(tokens),
    };
    Value::Array(vec![
        Value::from("candidate-assessment-v4"),
        Value::from(environment.0.as_str()),
        Value::from(target),
        drafter.map_or(Value::Null, Value::from),
        Value::from(format!("{method:?}")),
        context,
    ])
    .to_string()
}

/// The custom model already on this computer with the same bytes: the same `local:` identity,
/// the same Hugging Face identity and weights size (a projector it was found with, such as an
/// Ollama pull's, is not part of the version), the same files, or files with the same header and
/// sizes wherever they are.
fn on_this_computer(
    store: &ManagedModelStore,
    custom: &[LocalModel],
    hugging_face: Option<(&ModelId, &str)>,
    classified: &ClassifiedGroup,
    root: Option<&Path>,
) -> Option<ModelId> {
    let ClassifiedGroup {
        group,
        header_digest,
        local_digest,
        local_id: local,
        ..
    } = classified;
    let local_digest = local_digest.as_deref();
    let paths = root
        .map(|root| {
            group
                .files
                .iter()
                .map(|file| root.join(&file.path))
                .collect::<BTreeSet<_>>()
        })
        .unwrap_or_default();
    let listed = || {
        custom
            .iter()
            .filter(|model| !matches!(model.state, LocalModelState::NotInstalled))
    };
    // A model this version is by identity or location wins over one that merely has its bytes,
    // so a file is never answered with a same-header twin.
    listed()
        .find(|model| {
            Some(&model.model_id) == local.as_ref()
                || hugging_face.is_some_and(|(model_id, commit)| {
                    &model.model_id == model_id
                        && known_commit(model).is_none_or(|known| known == commit)
                        && model.files.iter().map(|file| file.size_bytes).sum::<u64>()
                            == group.size_bytes()
                })
                || (!paths.is_empty() && model.files.iter().any(|file| paths.contains(&file.path)))
        })
        .or_else(|| {
            listed().find(|model| same_bytes(store, model, group, header_digest, local_digest))
        })
        .map(|model| model.model_id.clone())
}

/// The repository commit a listed model is known to be at: an added model's.
fn known_commit(model: &LocalModel) -> Option<&str> {
    match &model.origin {
        LocalModelOrigin::Added { commit, .. } => Some(commit),
        LocalModelOrigin::Found { .. } => None,
    }
}

/// The listed model found at exactly these files.
fn listed_at(custom: &[LocalModel], group: &GgufGroup, root: &Path) -> Option<ModelId> {
    let paths = group
        .files
        .iter()
        .map(|file| root.join(&file.path))
        .collect::<BTreeSet<_>>();
    custom
        .iter()
        .filter(|model| !matches!(model.state, LocalModelState::NotInstalled))
        .find(|model| model.files.iter().any(|file| paths.contains(&file.path)))
        .map(|model| model.model_id.clone())
}

/// Whether a model's weights are the version's bytes: the same file sizes, then the same `local:`
/// digest, which samples the weights, for a local version, or the same header for a remote one
/// whose weights can't be sampled. Files are read only for a model whose sizes already match.
fn same_bytes(
    store: &ManagedModelStore,
    model: &LocalModel,
    group: &GgufGroup,
    header_digest: &str,
    local_digest: Option<&str>,
) -> bool {
    model.files.len() == group.files.len()
        && model
            .files
            .iter()
            .zip(&group.files)
            .all(|(file, version)| file.size_bytes == version.size_bytes)
        && match local_digest {
            Some(local_digest) => {
                self::local_digest(store, model.files.iter().map(|file| file.path.clone()))
                    .is_some_and(|digest| digest == local_digest)
            }
            None => model.files.first().is_some_and(|primary| {
                self::header_digest(store, &primary.path).is_some_and(|digest| digest == header_digest)
            }),
        }
}

/// The verdict of a local file shorter than its header declares, which the engine never reads.
fn unreadable_local_group(
    store: &ManagedModelStore,
    root: &Path,
    group: &GgufGroup,
) -> Option<CachedModelAssessment> {
    let detail = group
        .files
        .iter()
        .find_map(|file| match store.local_gguf(&root.join(&file.path)) {
            Ok(gguf) => gguf.truncated,
            Err(error) => Some(error.to_string()),
        })?;
    Some(super::assessor::unreadable_assessment(detail))
}

/// Virtual non-disk path identifying a Hugging Face file whose header is served directly from
/// `HeaderCache` without materializing `.work` files on disk.
fn virtual_hf_path(repository: &str, commit: &str, relative: &Path) -> PathBuf {
    PathBuf::from(format!("hf/{repository}/{commit}/{}", path_string(relative)))
}

pub(super) struct CancelOnDrop(pub(super) Arc<std::sync::atomic::AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

fn search_recommendation_cache_key(
    environment: &AssessmentEnvironmentId,
    repository: &HuggingFaceRepositoryId,
    commit: &str,
) -> String {
    serde_json::to_string(&(
        SEARCH_RECOMMENDATION_CACHE_VERSION,
        &environment.0,
        repository.as_str(),
        commit,
    ))
    .expect("search recommendation cache key is serializable")
}

/// Total dedicated VRAM across all selected discrete GPU devices, or `None` when any selected
/// device uses unified/host memory (so resident weight capacity is not separated from host RAM).
fn discrete_vram_ceiling_bytes(environment: &AssessmentEnvironment) -> Option<u64> {
    let structure = &environment.setup.structure;
    if structure.devices.is_empty() {
        return None;
    }
    let mut physicals = std::collections::BTreeSet::new();
    for device in &structure.devices {
        let phys_id = device.info.physical();
        let physical = structure.topology.physical_device(phys_id)?;
        if physical.memory() != seismic::DeviceMemory::Own {
            return None;
        }
        physicals.insert(phys_id);
    }
    let total = structure
        .topology
        .stores()
        .iter()
        .filter_map(|store| match store.kind() {
            seismic::StoreKind::DeviceMemory(id) if physicals.contains(id) => {
                Some(store.capacity().value)
            }
            _ => None,
        })
        .fold(0u64, u64::saturating_add);
    (total > 0).then_some(total)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SearchProgress {
    Done,
    Continue,
}

/// Decide whether `search_recommendation` has settled or how to prune/reorder `remaining` for the
/// next batch:
/// 1. Settled `Resident` winner (working context + keeps up, or Q4_K before measurements): done.
/// 2. Model-wide header refusal on every assessed target: done.
/// 3. Settled `Streamed` winner (working context + `>= TARGET_TOKENS_PER_SECOND`) on a discrete
///    GPU: drop all remaining groups `>= discrete_vram_ceiling` (none can beat it as Resident or
///    as a larger Streamed quant); if nothing remains below VRAM, done.
/// 4. Every assessed verdict so far is `DoesNotFit`: probe the smallest quantized version next;
///    if the smallest quantized version also returned `DoesNotFit`, no quant can fit, so done.
/// 5. Hard cap `MAX_SEARCH_RECOMMENDATION_VERSIONS`: done.
pub(super) fn prune_search_recommendation_queue(
    assessed: &[(ClassifiedGroup, Option<CachedModelAssessment>)],
    remaining: &mut std::collections::VecDeque<GgufGroup>,
    probed_smallest: &mut bool,
    discrete_vram_ceiling: Option<u64>,
) -> SearchProgress {
    let best = recommended_version(
        assessed
            .iter()
            .map(|(group, assessment)| (group, assessment.as_ref())),
    );
    let settled_resident = best.is_some_and(|index| {
        !full_precision(&assessed[index].0)
            && matches!(
                assessed[index].1.as_ref().map(|assessment| &assessment.profile),
                Some(ModelAssessment::Fits {
                    profile,
                    served,
                    residency: residency @ ModelResidency::Resident { .. },
                    ..
                }) if working_context(profile, served)
                    && match comparison_speed(served, residency) {
                        Some(speed) => speed >= TARGET_TOKENS_PER_SECOND,
                        None => assessed[index]
                            .0
                            .quantization
                            .as_deref()
                            .is_some_and(is_q4_k_class),
                    }
            )
    });
    if settled_resident {
        return SearchProgress::Done;
    }
    let refused_model_wide = !assessed.is_empty()
        && assessed.iter().all(|(_, assessment)| {
            assessment
                .as_ref()
                .is_some_and(|assessment| is_model_wide_unsupported(&assessment.profile))
        });
    if refused_model_wide {
        return SearchProgress::Done;
    }
    let settled_streamed = best.is_some_and(|index| {
        !full_precision(&assessed[index].0)
            && matches!(
                assessed[index].1.as_ref().map(|assessment| &assessment.profile),
                Some(ModelAssessment::Fits {
                    profile,
                    served,
                    residency: residency @ ModelResidency::Streamed { .. },
                    ..
                }) if working_context(profile, served)
                    && comparison_speed(served, residency)
                        .is_some_and(|speed| speed >= TARGET_TOKENS_PER_SECOND)
            )
    });
    if settled_streamed
        && let Some(vram_ceiling) = discrete_vram_ceiling
    {
        remaining.retain(|group| {
            !full_precision_name(&group.primary().path) && group.size_bytes() < vram_ceiling
        });
        if remaining.is_empty() {
            return SearchProgress::Done;
        }
    }
    // Slow Streamed fit on a discrete GPU where NO remaining quant fits < VRAM (e.g. giant
    // 180B–235B MoE streaming from host RAM/NVMe at < 10 tok/s): probe the smallest quantized
    // version once (in case a smaller quant streams faster) and then stop instead of assessing
    // 8 slow intermediate quants.
    let slow_streamed = !settled_streamed
        && best.is_some_and(|index| {
            !full_precision(&assessed[index].0)
                && matches!(
                    assessed[index].1.as_ref().map(|assessment| &assessment.profile),
                    Some(ModelAssessment::Fits {
                        residency: ModelResidency::Streamed { .. },
                        ..
                    })
                )
        });
    if slow_streamed
        && let Some(vram_ceiling) = discrete_vram_ceiling
        && !remaining.iter().any(|group| {
            !full_precision_name(&group.primary().path) && group.size_bytes() < vram_ceiling
        })
    {
        if *probed_smallest {
            return SearchProgress::Done;
        }
        if let Some(pos) = remaining
            .iter()
            .rposition(|group| !full_precision_name(&group.primary().path))
            && let Some(smallest) = remaining.remove(pos)
        {
            remaining.clear();
            remaining.push_front(smallest);
            *probed_smallest = true;
            return SearchProgress::Continue;
        }
        return SearchProgress::Done;
    }
    let verdicts_present = assessed.iter().any(|(_, a)| a.is_some());
    let all_does_not_fit = best.is_none()
        && verdicts_present
        && assessed.iter().all(|(_, assessment)| {
            assessment
                .as_ref()
                .is_none_or(|a| matches!(a.profile, ModelAssessment::DoesNotFit { .. }))
        });
    if all_does_not_fit {
        if *probed_smallest {
            return SearchProgress::Done;
        }
        if let Some(pos) = remaining
            .iter()
            .rposition(|group| !full_precision_name(&group.primary().path))
            && let Some(smallest) = remaining.remove(pos)
        {
            remaining.push_front(smallest);
            *probed_smallest = true;
        }
    }
    if assessed.len() >= MAX_SEARCH_RECOMMENDATION_VERSIONS {
        return SearchProgress::Done;
    }
    SearchProgress::Continue
}

/// Versions with their verdicts. The recommended version is the largest fitting Q4_K-class
/// version, else the largest fitting version.
/// `projector_bytes` is the projector a download adds, or `None` for local files used in place.
fn candidate_versions(
    versions: Vec<AssessedVersion<'_>>,
    projector_bytes: Option<u64>,
) -> Vec<CandidateVersion> {
    let recommended = recommended_version(
        versions
            .iter()
            .map(|version| (version.group, version.assessment.as_ref())),
    );
    let labels = distinct_labels(
        &versions
            .iter()
            .map(|version| (&version.group.group, version.group.quantization.as_deref(), version.group.embedded_mtp))
            .collect::<Vec<_>>(),
    );
    versions
        .into_iter()
        .zip(labels)
        .enumerate()
        .map(|(index, (version, label))| {
            let group = version.group;
            CandidateVersion {
                label,
                model_id: version.model_id,
                files: group.group.files.iter().map(candidate_file).collect(),
                size_bytes: group.group.size_bytes(),
                download_bytes: match (projector_bytes, &version.on_this_computer) {
                    (Some(projector_bytes), None) => group.group.size_bytes() + projector_bytes,
                    _ => 0,
                },
                assessment: version.assessment.map(|assessment| assessment.profile),
                recommended: Some(index) == recommended,
                on_this_computer: version.on_this_computer,
                drafter: version.drafter,
            }
        })
        .collect()
}

/// The recommended version, by the rule the catalog's recommendations follow: among the fitting
/// versions, those served at a working context first (see [`WORKING_CONTEXT`]); of those, the
/// largest that decodes at [`TARGET_TOKENS_PER_SECOND`] in a long conversation, one held whole in
/// memory before one streamed, else the largest within [`NEAR_FASTEST`] of the fastest: a 1-bit
/// file a few percent faster than a 4-bit one is no better choice. A Q8 served at 32K is a worse coding model than a
/// Q6 served at 128K, and a quant held in memory that keeps up beats a larger one streamed.
/// Full-precision files are references, recommended only when a repository holds nothing else.
/// Before this machine's speed measurements exist, Q4_K-class versions, then the largest.
fn recommended_version<'a>(
    versions: impl Iterator<Item = (&'a ClassifiedGroup, Option<&'a CachedModelAssessment>)>,
) -> Option<usize> {
    let fitting = versions
        .enumerate()
        .filter_map(|(index, (group, assessment))| match assessment.map(|assessment| &assessment.profile) {
            Some(ModelAssessment::Fits { profile, served, residency, .. }) => Some((
                index,
                group,
                working_context(profile, served),
                comparison_speed(served, residency),
                matches!(residency, ModelResidency::Resident { .. }),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    let working = fitting.iter().any(|candidate| candidate.2);
    let quantized = fitting.iter().any(|candidate| !full_precision(candidate.1));
    let pool = fitting
        .into_iter()
        .filter(|candidate| (candidate.2 || !working) && (!full_precision(candidate.1) || !quantized))
        .collect::<Vec<_>>();
    if pool.iter().all(|candidate| candidate.3.is_none()) {
        return pool
            .iter()
            .max_by_key(|candidate| {
                (
                    candidate.1.quantization.as_deref().is_some_and(is_q4_k_class),
                    candidate.1.group.size_bytes(),
                )
            })
            .map(|candidate| candidate.0);
    }
    let fastest = pool
        .iter()
        .filter_map(|candidate| candidate.3)
        .fold(0.0, f64::max);
    let keeps_up = |speed: f64| speed >= TARGET_TOKENS_PER_SECOND;
    let near_fastest = |speed: f64| speed >= fastest * NEAR_FASTEST;
    pool.iter()
        .filter(|candidate| candidate.3.is_some_and(keeps_up))
        .max_by_key(|candidate| (candidate.4, candidate.1.group.size_bytes()))
        .or_else(|| {
            pool.iter()
                .filter(|candidate| candidate.3.is_some_and(near_fastest))
                .max_by_key(|candidate| (candidate.4, candidate.1.group.size_bytes()))
        })
        .map(|candidate| candidate.0)
}

/// Whether a version label names unquantized floats: 16 or 32 bits.
fn is_full_precision_label(label: &str) -> bool {
    let label = label.to_ascii_uppercase();
    ["BF16", "F16", "FP16", "F32", "FP32"]
        .iter()
        .any(|kind| label == *kind || label.ends_with(&format!("-{kind}")))
}

/// Whether a version's weights are unquantized floats: 16 or 32 bits.
fn full_precision(group: &ClassifiedGroup) -> bool {
    is_full_precision_label(&version_label(
        &group.group.primary().path,
        group.quantization.as_deref(),
    ))
}

/// Whether a GGUF's filename labels it as unquantized floats, used only to order search reads
/// after quantized candidates; headers still decide every version's classification and verdict.
fn full_precision_name(path: &Path) -> bool {
    is_full_precision_label(&version_label(path, None))
}

/// Whether `reason` holds for every quantization of a model (architecture, tensor layout,
/// metadata, tokenizer, chat template, backend) rather than a single file's weight types or
/// corruption.
fn is_model_wide_refusal(
    reason: &magnitude_service_contracts::models::UnsupportedReason,
) -> bool {
    use magnitude_service_contracts::models::{KnownUnsupportedReason, UnsupportedReason};
    match reason {
        UnsupportedReason::Known(known) => match known {
            KnownUnsupportedReason::Architecture { .. }
            | KnownUnsupportedReason::RopeScaling { .. }
            | KnownUnsupportedReason::UnrecognizedTensor { .. }
            | KnownUnsupportedReason::UnrecognizedMetadata { .. }
            | KnownUnsupportedReason::MissingMetadata { .. }
            | KnownUnsupportedReason::Tokenizer { .. }
            | KnownUnsupportedReason::ChatTemplate
            | KnownUnsupportedReason::Backend { .. }
            | KnownUnsupportedReason::TiedOutputHead
            | KnownUnsupportedReason::DraftArchitecture { .. } => true,
            KnownUnsupportedReason::WeightTypes { .. }
            | KnownUnsupportedReason::KernelDomain { .. }
            | KnownUnsupportedReason::TargetMismatch { .. }
            | KnownUnsupportedReason::Unreadable
            | KnownUnsupportedReason::UnsupportedFormat => false,
        },
        UnsupportedReason::Unrecognized(_) => false,
    }
}

/// Whether `assessment` is a model-wide header refusal rather than a per-quant weight or file
/// failure.
fn is_model_wide_unsupported(assessment: &ModelAssessment) -> bool {
    matches!(
        assessment,
        ModelAssessment::Unsupported { reasons, .. }
            if reasons.iter().any(is_model_wide_refusal)
    )
}

/// The decode speed recommendations compare: the estimate at the depth nearest
/// [`COMPARISON_CONTEXT_TOKENS`], or the served context when that is shorter.
fn comparison_speed(served: &ServingProfile, residency: &ModelResidency) -> Option<f64> {
    let (ModelResidency::Resident { performance } | ModelResidency::Streamed { performance, .. }) =
        residency;
    let ModelPerformance::Estimated { samples } = performance else {
        return None;
    };
    let depth = served.context_length.min(COMPARISON_CONTEXT_TOKENS);
    samples
        .iter()
        .min_by_key(|sample| sample.context_tokens.abs_diff(depth))
        .map(|sample| sample.estimated_tokens_per_second)
}

/// The decode speed a recommended version should reach: a long agent conversation stays
/// responsive. The catalog's recommendations hold the same target.
const TARGET_TOKENS_PER_SECOND: f64 = 10.0;
/// The depth decode speeds are compared at: a long agent conversation.
const COMPARISON_CONTEXT_TOKENS: u32 = 50_000;
/// The share of the fastest version's speed within which versions decode alike, so the largest of
/// them is recommended when none reaches [`TARGET_TOKENS_PER_SECOND`]. The catalog's
/// recommendations hold the same share.
const NEAR_FASTEST: f64 = 0.9;

/// The context a version should be served at to be recommended over one that fits only a smaller
/// context: 64K, or the model's whole context when it is trained for less.
const WORKING_CONTEXT: u32 = 65_536;

fn working_context(profile: &ServingProfile, served: &ServingProfile) -> bool {
    served.context_length >= profile.context_length.min(WORKING_CONTEXT)
}

fn stem_without_shard(path: &Path) -> String {
    if let Some((prefix, _, _)) = split_shard(path) {
        return prefix;
    }
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default()
        .to_owned()
}

fn path_without_shard(path: &Path) -> String {
    if let Some((prefix, _, _)) = split_shard(path) {
        let extension = path
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("gguf");
        let file = format!("{prefix}.{extension}");
        let stripped = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.join(file),
            _ => PathBuf::from(file),
        };
        return path_string(&stripped);
    }
    path_string(path)
}

/// Each version's label, distinct among its candidate's: its quantization label (see
/// `version_label`); among versions sharing one, `· MTP` for those whose header carries built-in
/// prediction heads; then the quantization each file's name spells, where those differ; then the
/// name words that tell them apart (those not every one of them has, `· QAD` for `…-QAD-Q4_0`
/// beside `…-Q4_0`, ignoring GGUF multi-shard suffixes); and the file path only when even those
/// don't.
fn distinct_labels(versions: &[(&GgufGroup, Option<&str>, bool)]) -> Vec<String> {
    fn duplicated(labels: &[String]) -> BTreeMap<String, Vec<usize>> {
        let mut by_label = BTreeMap::<String, Vec<usize>>::new();
        for (index, label) in labels.iter().enumerate() {
            by_label.entry(label.clone()).or_default().push(index);
        }
        by_label.retain(|_, indices| indices.len() > 1);
        by_label
    }
    let mut labels = versions
        .iter()
        .map(|(group, quantization, _)| version_label(&group.primary().path, *quantization))
        .collect::<Vec<_>>();
    for indices in duplicated(&labels).into_values() {
        if indices.iter().any(|&index| versions[index].2 != versions[indices[0]].2) {
            for &index in &indices {
                if versions[index].2 {
                    labels[index].push_str(" · MTP");
                }
            }
        }
    }
    // A header label shared by files whose names spell different quantizations (`UD-Q8_K_XL` and
    // `Q8_0`, both Q8_0 by their headers) takes each file's own spelling.
    for indices in duplicated(&labels).into_values() {
        let named = indices
            .iter()
            .map(|&index| version_label(&versions[index].0.primary().path, None))
            .collect::<Vec<_>>();
        for (position, &index) in indices.iter().enumerate() {
            if named.iter().filter(|other| **other == named[position]).count() == 1 {
                let heads = if labels[index].ends_with(" · MTP") { " · MTP" } else { "" };
                labels[index] = format!("{}{heads}", named[position]);
            }
        }
    }
    let words = |index: usize| {
        let name = stem_without_shard(&versions[index].0.primary().path);
        name.split(['-', '.'])
            .filter(|word| !word.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    for indices in duplicated(&labels).into_values() {
        let shared = indices
            .iter()
            .map(|&index| words(index).into_iter().collect::<BTreeSet<_>>())
            .reduce(|left, right| left.intersection(&right).cloned().collect())
            .unwrap_or_default();
        for &index in &indices {
            let distinct = words(index)
                .into_iter()
                .filter(|word| !shared.contains(word) && !(versions[index].2 && word.eq_ignore_ascii_case("mtp")))
                .collect::<Vec<_>>();
            if !distinct.is_empty() {
                labels[index] = format!("{} · {}", labels[index], distinct.join("-"));
            }
        }
    }
    for indices in duplicated(&labels).into_values() {
        for index in indices {
            labels[index] = path_without_shard(&versions[index].0.primary().path);
        }
    }
    for indices in duplicated(&labels).into_values() {
        for index in indices {
            labels[index] = path_string(&versions[index].0.primary().path);
        }
    }
    labels
}

/// `(repository, revision, path)` from `owner/repo`, `owner/repo:path`, `owner/repo/path`,
/// `owner/repo@rev:path`, any of those after `hf:`, or a Hugging Face URL (`…/blob/<rev>/<path>`
/// or `…/resolve/<rev>/<path>` included).
fn parse_hugging_face_reference(
    reference: &str,
) -> Result<(String, String, Option<String>), InventoryError> {
    let original_reference = reference;
    let reference = reference.strip_prefix("hf:").unwrap_or(reference);
    let invalid = || {
        InventoryError::InvalidRequest(format!(
            "{original_reference} is not a Hugging Face reference or an absolute file path"
        ))
    };
    if let Some(repository) = hugging_face_repository_from_url(reference) {
        let rest = reference
            .split_once("huggingface.co/")
            .or_else(|| reference.split_once("hf.co/"))
            .map(|(_, rest)| rest)
            .unwrap_or_default();
        let parts = rest.split('/').collect::<Vec<_>>();
        let original = parts.iter().take(2).copied().collect::<Vec<_>>().join("/");
        let _ = repository;
        return match parts.get(2).copied() {
            Some("blob" | "resolve") if parts.len() > 4 => {
                Ok((original, parts[3].to_owned(), Some(parts[4..].join("/"))))
            }
            _ => Ok((original, "main".to_owned(), None)),
        };
    }
    let (repository, path) = match reference.split_once(':') {
        Some((repository, path)) => (repository, Some(path.to_owned())),
        None => match reference.match_indices('/').nth(1) {
            Some((split, _)) if split + 1 < reference.len() => {
                (&reference[..split], Some(reference[split + 1..].to_owned()))
            }
            _ => (reference, None),
        },
    };
    let (repository, revision) = match repository.split_once('@') {
        Some((repository, revision)) => (repository, revision.to_owned()),
        None => (repository, "main".to_owned()),
    };
    HuggingFaceRepositoryId::new(repository.to_owned()).map_err(|_| invalid())?;
    Ok((repository.to_owned(), revision, path))
}

/// Remember the inspected version before ACN can declare it. The list can then show the
/// same identity while downloading, including after the service or desktop restarts.
fn remember_presentation_in_store(
    store: &ManagedModelStore,
    model_id: &ModelId,
    commit: &str,
    presentation: CachedModelPresentation,
) -> bool {
    let cache = store.derived_cache();
    if cache.read_model_presentation(model_id, commit).as_ref() == Some(&presentation) {
        return false;
    }
    cache.write_model_presentation(model_id, commit, &presentation);
    // Cache writes are best effort. Publishing a change after a failed write would wake
    // the restoration pass again with the same miss, creating an endless refresh loop.
    cache.read_model_presentation(model_id, commit).as_ref() == Some(&presentation)
}

fn cached_hugging_face_identity_in_store(
    store: &ManagedModelStore,
    snapshot: &HuggingFaceRepositorySnapshot,
    group: &GgufGroup,
    projector: Option<&Path>,
) -> Option<String> {
    let mut headers = Vec::new();
    for path in group
        .files
        .iter()
        .map(|file| file.path.as_path())
        .chain(projector)
    {
        let file = snapshot_file(snapshot, path).ok()?;
        let digest =
            store.cached_hugging_face_header_digest(&snapshot.repository, &snapshot.commit, file)?;
        headers.push((path_string(path), digest));
    }
    Some(header_identity(headers))
}

fn local_target_in_store(
    store: &ManagedModelStore,
    target_shards: Vec<PathBuf>,
    projector: Option<PathBuf>,
) -> Result<TargetMaterial, InventoryError> {
    let mut identity = Vec::new();
    let mut headers = BTreeMap::new();
    for path in target_shards.iter().chain(projector.iter()) {
        let digest = store.local_gguf(path)?.inspection.header_digest;
        identity.push(digest.clone());
        headers.insert(path.clone(), digest);
    }
    Ok(TargetMaterial {
        target_shards,
        projector,
        identity: identity.join(","),
        headers,
        known_sizes: BTreeMap::new(),
        package: None,
        _guards: Vec::new(),
    })
}

fn read_cached_in_store<T>(
    store: &Arc<ManagedModelStore>,
    digest: &str,
    read: impl Fn(&Directory) -> Option<T>,
) -> Option<T> {
    StoredHeaders::read(store, BTreeMap::new(), BTreeMap::new(), Vec::new(), |headers| {
        let directory = magnitude_service_models::gguf::known_tensors(headers.cached(digest)?);
        read(&directory.ok()?)
    })
}

#[cfg(test)]
#[path = "candidate_tests.rs"]
pub(crate) mod hub_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_recommended_version_is_served_at_a_working_context_first() {
        let group = |name: &str, quantization: &str, size_bytes: u64| ClassifiedGroup {
            group: GgufGroup {
                files: vec![CandidateGguf {
                    path: PathBuf::from(name),
                    size_bytes,
                }],
            },
            role: CandidateFileRole::Target { architecture: None },
            header_digest: String::new(),
            local_digest: None,
            local_id: None,
            quantization: Some(quantization.to_owned()),
            embedded_mtp: false,
            base_repositories: BTreeSet::new(),
            unreadable: None,
        };
        let fits = |ceiling: u32, served: u32| CachedModelAssessment {
            capabilities: serde_json::from_value(serde_json::json!({
                "vision": false, "tools": false, "structuredOutput": false,
                "reasoning": { "supported": false, "efforts": [] },
            }))
            .unwrap(),
            template_fingerprint: String::new(),
            fingerprint: None,
            profile: ModelAssessment::Fits {
                profile: ServingProfile {
                    context_length: ceiling,
                },
                served: ServingProfile {
                    context_length: served,
                },
                assessment_id: magnitude_service_contracts::models::ModelAssessmentId(String::new()),
                memory: Vec::new(),
                memory_breakdown: magnitude_service_contracts::models::MemoryBreakdown {
                    weights_bytes: 0,
                    context_bytes: 0,
                    overhead_bytes: 0,
                },
                placement: magnitude_service_contracts::models::ModelPlacement {
                    device_bytes: 0,
                    host_bytes: 0,
                    disk_bytes: 0,
                    lookup_disk_bytes: 0,
                    mesh: None,
                },
                residency: magnitude_service_contracts::models::ModelResidency::Resident {
                    performance: magnitude_service_contracts::models::ModelPerformance::Pending,
                },
                projector: magnitude_service_contracts::models::ProjectorVerdict::None,
                drafter: magnitude_service_contracts::models::DrafterVerdict::None,
            },
        };
        let versions = [
            group("q8.gguf", "Q8_0", 30),
            group("q6.gguf", "Q6_K", 22),
            group("q4.gguf", "Q4_K_M", 16),
        ];
        let pick = |assessments: [CachedModelAssessment; 3]| {
            recommended_version(versions.iter().zip(assessments.iter().map(Some)))
        };
        // Every version at 256K: the Q4_K-class one.
        assert_eq!(
            pick([fits(262_144, 262_144), fits(262_144, 262_144), fits(262_144, 262_144)]),
            Some(2)
        );
        // The Q4 and Q6 reach 64K, the Q8 only 32K: the largest at 64K or more.
        assert_eq!(
            pick([fits(262_144, 32_768), fits(262_144, 65_536), fits(262_144, 131_072)]),
            Some(2)
        );
        assert_eq!(
            pick([fits(262_144, 32_768), fits(262_144, 65_536), fits(262_144, 32_768)]),
            Some(1)
        );
        // None reaches 64K: the Q4_K-class one at 32K.
        assert_eq!(
            pick([fits(262_144, 32_768), fits(262_144, 32_768), fits(262_144, 32_768)]),
            Some(2)
        );
        // A model trained for 40K works at its whole context.
        assert_eq!(
            pick([fits(40_960, 40_960), fits(40_960, 32_768), fits(40_960, 32_768)]),
            Some(0)
        );
    }

    fn minimal_gguf() -> Vec<u8> {
        let string = |bytes: &mut Vec<u8>, value: &str| {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        };
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8_u32.to_le_bytes());
        string(&mut bytes, "llama");
        string(&mut bytes, "llama.context_length");
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&4096_u32.to_le_bytes());
        string(&mut bytes, "token_embd.weight");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&32_u64.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.resize(bytes.len() + 128, 0);
        bytes
    }

    #[test]
    fn assessments_are_cached_per_environment_and_shared_by_copies_of_the_same_file() {
        use magnitude_service_contracts::models::AssessmentEnvironmentId;
        let root = tempfile::tempdir().unwrap();
        let first = root.path().join("first/model.gguf");
        let copy = root.path().join("second/copy.gguf");
        for path in [&first, &copy] {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, minimal_gguf()).unwrap();
        }
        let identity = |path: &Path| {
            magnitude_service_models::candidate_files::local_header_digest(path).unwrap()
        };
        let here = AssessmentEnvironmentId("environment_metal_m3".to_owned());
        let elsewhere = AssessmentEnvironmentId("environment_cuda_4090".to_owned());
        let key = |environment: &AssessmentEnvironmentId, path: &Path| {
            assessment_evidence(
                environment,
                &identity(path),
                None,
                &ModelMethod::Auto,
                ContextChoice::Auto,
            )
        };
        assert_eq!(
            key(&here, &first),
            key(&here, &copy),
            "copies of the same file share one assessment"
        );
        assert_ne!(
            key(&here, &first),
            key(&elsewhere, &first),
            "another backend or device misses the cache"
        );
        assert_ne!(
            key(&here, &first),
            assessment_evidence(
                &here,
                &identity(&first),
                None,
                &ModelMethod::Plain,
                ContextChoice::Auto,
            ),
            "the method is part of the key"
        );
        assert_ne!(
            key(&here, &first),
            assessment_evidence(
                &here,
                &identity(&first),
                None,
                &ModelMethod::Auto,
                ContextChoice::Fixed { tokens: 24_576 },
            ),
            "the context choice is part of the key"
        );
    }

    #[tokio::test]
    async fn a_truncated_local_candidate_is_unreadable_and_a_whole_one_is_assessed() {
        let (_directory, store) = super::hub_tests::bare_store().await;
        let root = tempfile::tempdir().unwrap();
        let whole = minimal_gguf();
        std::fs::write(root.path().join("whole.gguf"), &whole).unwrap();
        std::fs::write(
            root.path().join("truncated.gguf"),
            &whole[..whole.len() - 1],
        )
        .unwrap();
        let group = |name: &str| GgufGroup {
            files: vec![CandidateGguf {
                path: PathBuf::from(name),
                size_bytes: 0,
            }],
        };

        assert!(unreadable_local_group(&store, root.path(), &group("whole.gguf")).is_none());
        let truncated =
            unreadable_local_group(&store, root.path(), &group("truncated.gguf")).unwrap();
        let ModelAssessment::Unsupported {
            profile, reasons, ..
        } = truncated.profile
        else {
            panic!("a truncated file is unsupported");
        };
        assert_eq!(profile, None);
        assert_eq!(
            reasons,
            [
                magnitude_service_contracts::models::UnsupportedReason::Known(
                    magnitude_service_contracts::models::KnownUnsupportedReason::Unreadable
                )
            ]
        );
    }

    #[test]
    fn duplicate_quantization_labels_are_told_apart_by_header_then_by_the_words_that_differ() {
        let group = |path: &str| GgufGroup {
            files: vec![CandidateGguf {
                path: PathBuf::from(path),
                size_bytes: 1,
            }],
        };
        let lfm = [group("LFM2.5-1.2B-Instruct-Q4_0.gguf"), group("LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf")];
        assert_eq!(
            distinct_labels(&[(&lfm[0], Some("Q4_0"), false), (&lfm[1], Some("Q4_0"), false)]),
            ["Q4_0", "Q4_0 · QAD"]
        );
        let fable = [
            group("Fable-NEO-MAX-Q8_0.gguf"),
            group("Fable-NEO-MAX-MTP-Q8_0.gguf"),
            group("Fable-plusIQ-NEO-MAX-MTP-Q8_0.gguf"),
            group("Fable-plusIQ-TOOLS-NEO-MAX-MTP-Q8_0.gguf"),
            group("Fable-NEO-MAX-Q6_K.gguf"),
        ];
        assert_eq!(
            distinct_labels(&[
                (&fable[0], Some("Q8_0"), false),
                (&fable[1], Some("Q8_0"), true),
                (&fable[2], Some("Q8_0"), true),
                (&fable[3], Some("Q8_0"), true),
                (&fable[4], Some("Q6_K"), false),
            ]),
            ["Q8_0", "Q8_0 · MTP", "Q8_0 · MTP · plusIQ", "Q8_0 · MTP · plusIQ-TOOLS", "Q6_K"],
            "built-in heads come from the header; only words that differ are added"
        );
        let same = [group("a/model-Q4_K_M.gguf"), group("b/model-Q4_K_M.gguf")];
        assert_eq!(
            distinct_labels(&[(&same[0], Some("Q4_K_M"), false), (&same[1], Some("Q4_K_M"), false)]),
            ["a/model-Q4_K_M.gguf", "b/model-Q4_K_M.gguf"],
            "files whose names differ in no word are told apart by their paths"
        );
        let gemma = [group("gemma-4-12b-it-Q8_0.gguf"), group("gemma-4-12b-it-UD-Q8_K_XL.gguf")];
        assert_eq!(
            distinct_labels(&[(&gemma[0], Some("Q8_0"), false), (&gemma[1], Some("Q8_0"), false)]),
            ["Q8_0", "UD-Q8_K_XL"],
            "one header label over two spelled quantizations takes each name's spelling"
        );
        let sharded_words = [
            group("Model-Q4_K_M-00001-of-00002.gguf"),
            group("Model-QAD-Q4_K_M-00001-of-00003.gguf"),
        ];
        assert_eq!(
            distinct_labels(&[
                (&sharded_words[0], Some("Q4_K_M"), false),
                (&sharded_words[1], Some("Q4_K_M"), false),
            ]),
            ["Q4_K_M", "Q4_K_M · QAD"],
            "multi-shard suffixes are stripped before splitting stems"
        );
        let mixed_sharded = [
            group("Model-Q4_K_M.gguf"),
            group("Model-QAD-Q4_K_M-00001-of-00002.gguf"),
        ];
        assert_eq!(
            distinct_labels(&[
                (&mixed_sharded[0], Some("Q4_K_M"), false),
                (&mixed_sharded[1], Some("Q4_K_M"), false),
            ]),
            ["Q4_K_M", "Q4_K_M · QAD"],
            "a sharded sibling beside an unsharded file never leaks 00001-of-0000N into its label"
        );
        let sharded_paths = [
            group("a/Model-Q4_K_M-00001-of-00002.gguf"),
            group("b/Model-Q4_K_M-00001-of-00003.gguf"),
        ];
        assert_eq!(
            distinct_labels(&[
                (&sharded_paths[0], Some("Q4_K_M"), false),
                (&sharded_paths[1], Some("Q4_K_M"), false),
            ]),
            ["a/Model-Q4_K_M.gguf", "b/Model-Q4_K_M.gguf"],
            "path fallback strips shard suffixes when directories already disambiguate"
        );
        let same_dir_sharded = [
            group("Model-Q4_K_M-00001-of-00002.gguf"),
            group("Model-Q4_K_M-00001-of-00003.gguf"),
        ];
        assert_eq!(
            distinct_labels(&[
                (&same_dir_sharded[0], Some("Q4_K_M"), false),
                (&same_dir_sharded[1], Some("Q4_K_M"), false),
            ]),
            [
                "Model-Q4_K_M-00001-of-00002.gguf",
                "Model-Q4_K_M-00001-of-00003.gguf",
            ],
            "same-directory collisions that differ only by shard count retain the full path so labels stay distinct"
        );
    }

    #[test]
    fn hugging_face_references_parse_every_accepted_form() {
        assert_eq!(
            parse_hugging_face_reference("z-lab/Qwen3.6-35B-A3B-DFlash").unwrap(),
            (
                "z-lab/Qwen3.6-35B-A3B-DFlash".to_owned(),
                "main".to_owned(),
                None
            )
        );
        assert_eq!(
            parse_hugging_face_reference("owner/repo@abc:MTP/mtp.gguf").unwrap(),
            (
                "owner/repo".to_owned(),
                "abc".to_owned(),
                Some("MTP/mtp.gguf".to_owned())
            )
        );
        assert_eq!(
            parse_hugging_face_reference("https://huggingface.co/owner/repo/blob/main/draft.gguf")
                .unwrap(),
            (
                "owner/repo".to_owned(),
                "main".to_owned(),
                Some("draft.gguf".to_owned())
            )
        );
        let path_form = (
            "magnitudedev/Qwen3.5-4B-DFlash-GGUF".to_owned(),
            "main".to_owned(),
            Some("Qwen3.5-4B-DFlash-Q8_0.gguf".to_owned()),
        );
        assert_eq!(
            parse_hugging_face_reference(
                "magnitudedev/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash-Q8_0.gguf"
            )
            .unwrap(),
            path_form
        );
        assert_eq!(
            parse_hugging_face_reference(
                "hf:magnitudedev/Qwen3.5-4B-DFlash-GGUF/Qwen3.5-4B-DFlash-Q8_0.gguf"
            )
            .unwrap(),
            path_form
        );
        assert_eq!(
            parse_hugging_face_reference("hf:owner/repo/MTP/mtp.gguf").unwrap(),
            (
                "owner/repo".to_owned(),
                "main".to_owned(),
                Some("MTP/mtp.gguf".to_owned())
            )
        );
        assert_eq!(
            parse_hugging_face_reference("hf:owner/repo").unwrap(),
            ("owner/repo".to_owned(), "main".to_owned(), None)
        );
        assert!(parse_hugging_face_reference("not a reference").is_err());
    }

    fn candidate(
        category: DrafterCategory,
        method: Option<SpeculativeMethod>,
        size_bytes: u64,
        name: &str,
    ) -> DrafterCandidate {
        DrafterCandidate {
            category,
            reference: DrafterReference::Local {
                path: PathBuf::from(format!("/{name}")),
            },
            name: name.to_owned(),
            label: name.to_owned(),
            size_bytes,
            lineage: DrafterLineage::Lineage,
            verdict: match &method {
                Some(method) => DrafterVerdict::Bound {
                    method: method.clone(),
                    memory_bytes: 1,
                },
                None => DrafterVerdict::Rejected {
                    reasons: Vec::new(),
                    detail: "rejected".to_owned(),
                },
            },
            automatic: category != DrafterCategory::Other && method.is_some(),
            withheld_reason: None,
            on_this_computer: false,
            method,
        }
    }

    fn names(candidates: &[DrafterCandidate]) -> Vec<&str> {
        candidates
            .iter()
            .map(|candidate| candidate.name.as_str())
            .collect()
    }

    #[test]
    fn repository_drafters_order_by_method_then_the_smaller_download() {
        use SpeculativeMethod::{DFlash, DFlash2, DSpark, Mtp};
        let ordered = in_choice_order(vec![
            candidate(DrafterCategory::NextToModel, Some(Mtp), 1, "mtp"),
            candidate(
                DrafterCategory::NextToModel,
                Some(DFlash),
                9,
                "dflash-large",
            ),
            candidate(DrafterCategory::NextToModel, None, 1, "rejected"),
            candidate(DrafterCategory::NextToModel, Some(DSpark), 5, "dspark"),
            candidate(
                DrafterCategory::NextToModel,
                Some(DFlash),
                3,
                "dflash-small",
            ),
            candidate(DrafterCategory::NextToModel, Some(DFlash2), 7, "dflash2"),
        ]);
        assert_eq!(
            names(&ordered),
            [
                "dflash2",
                "dspark",
                "dflash-small",
                "dflash-large",
                "mtp",
                "rejected"
            ]
        );
        assert_eq!(recommended(ordered).unwrap().name, "dflash2");
    }

    #[test]
    fn a_repository_drafter_of_any_method_precedes_the_catalog_drafter_and_built_in_heads() {
        use SpeculativeMethod::{DFlash2, Mtp};
        let ordered = in_choice_order(vec![
            candidate(DrafterCategory::BuiltIn, Some(Mtp), 0, "heads"),
            candidate(DrafterCategory::CuratedDrafter, Some(DFlash2), 1, "catalog"),
            candidate(DrafterCategory::NextToModel, Some(Mtp), 9, "mtp-file"),
        ]);
        assert_eq!(names(&ordered), ["mtp-file", "catalog", "heads"]);
        assert_eq!(recommended(ordered).unwrap().name, "mtp-file");
    }

    #[test]
    fn the_catalog_drafter_precedes_built_in_heads_and_any_separate_drafter_beats_heads() {
        use SpeculativeMethod::{DFlash, Mtp};
        let catalog = in_choice_order(vec![
            candidate(DrafterCategory::BuiltIn, Some(Mtp), 0, "heads"),
            candidate(DrafterCategory::CuratedDrafter, Some(DFlash), 9, "catalog"),
        ]);
        assert_eq!(recommended(catalog).unwrap().name, "catalog");
        let built_in = in_choice_order(vec![candidate(
            DrafterCategory::BuiltIn,
            Some(Mtp),
            0,
            "heads",
        )]);
        assert_eq!(recommended(built_in).unwrap().name, "heads");
    }

    #[test]
    fn rejected_and_user_entered_drafters_are_never_recommended() {
        use SpeculativeMethod::Mtp;
        let ordered = in_choice_order(vec![
            candidate(DrafterCategory::NextToModel, None, 1, "rejected-repository"),
            candidate(DrafterCategory::CuratedDrafter, None, 1, "rejected-catalog"),
            candidate(DrafterCategory::Other, Some(Mtp), 1, "entered"),
        ]);
        assert_eq!(recommended(ordered.clone()), None);
        let with_heads = in_choice_order(
            ordered
                .into_iter()
                .chain([candidate(DrafterCategory::BuiltIn, Some(Mtp), 0, "heads")])
                .collect(),
        );
        assert_eq!(recommended(with_heads).unwrap().name, "heads");
    }

    #[test]
    fn a_drafter_already_here_counts_as_no_download() {
        use SpeculativeMethod::DFlash;
        let mut here = candidate(DrafterCategory::NextToModel, Some(DFlash), 9, "here");
        here.on_this_computer = true;
        let ordered = in_choice_order(vec![
            candidate(DrafterCategory::NextToModel, Some(DFlash), 3, "remote"),
            here,
        ]);
        assert_eq!(names(&ordered), ["here", "remote"]);
    }

    #[test]
    fn cached_drafters_prefer_smaller_size_over_alphabetical_order() {
        use SpeculativeMethod::DFlash2;
        let mut bf16 = candidate(
            DrafterCategory::NextToModel,
            Some(DFlash2),
            2_600_000_000,
            "Qwen3.8-DFlash2-BF16.gguf",
        );
        bf16.on_this_computer = true;
        let mut eq4 = candidate(
            DrafterCategory::NextToModel,
            Some(DFlash2),
            700_000_000,
            "Qwen3.8-DFlash2-EQ4.gguf",
        );
        eq4.on_this_computer = true;
        let ordered = in_choice_order(vec![bf16, eq4]);
        assert_eq!(
            names(&ordered),
            ["Qwen3.8-DFlash2-EQ4.gguf", "Qwen3.8-DFlash2-BF16.gguf"],
            "smaller local/cached DFlash2-EQ4 must beat larger DFlash2-BF16 instead of alphabetical order"
        );
    }

    #[test]
    fn candidate_enrichment_keeps_a_single_entry_per_model() {
        let model_id: ModelId = "hf:test/enrichment-model/enrichment-model-q4.gguf"
            .parse()
            .expect("model ID");
        let env_pending = AssessmentEnvironmentId("env-pending".to_owned());
        let env_measured = AssessmentEnvironmentId("env-measured".to_owned());
        let enrichment = CandidateEnrichment::default();
        let first = CustomModelEnrichmentResult {
            license: Some("apache-2.0".to_owned()),
            ..CustomModelEnrichmentResult::default()
        };
        let second = CustomModelEnrichmentResult {
            license: Some("mit".to_owned()),
            ..CustomModelEnrichmentResult::default()
        };

        assert!(enrichment.record(
            (model_id.clone(), "target-a".to_owned()),
            1,
            env_pending.clone(),
            Reach::Local,
            first.clone(),
        ));
        assert!(enrichment.knows_model(&model_id, Reach::Local));
        assert!(!enrichment.knows_key(&model_id, "target-a", FitChoice::default()));

        // Recording a Hub result for a new target replaces the model's single entry.
        assert!(enrichment.record(
            (model_id.clone(), "target-b".to_owned()),
            2,
            env_pending.clone(),
            Reach::Hub,
            second.clone(),
        ));
        assert_eq!(
            enrichment
                .results
                .read()
                .expect("candidate enrichment results lock poisoned")
                .len(),
            1
        );
        assert!(enrichment.knows_key(&model_id, "target-b", FitChoice::default()));
        assert!(!enrichment.knows_key(&model_id, "target-a", FitChoice::default()));
        assert!(enrichment.is_current(
            &(model_id.clone(), "target-b".to_owned()),
            2,
            &env_pending,
            Reach::Hub,
        ));
        // A new assessment environment invalidates the Hub result so it re-evaluates.
        assert!(!enrichment.is_current(
            &(model_id.clone(), "target-b".to_owned()),
            2,
            &env_measured,
            Reach::Hub,
        ));

        // A later local result never overwrites a Hub result for the same target.
        assert!(!enrichment.record(
            (model_id.clone(), "target-b".to_owned()),
            3,
            env_measured.clone(),
            Reach::Local,
            first,
        ));
        assert!(enrichment.knows_key(&model_id, "target-b", FitChoice::default()));
        assert!(enrichment.is_current(
            &(model_id.clone(), "target-b".to_owned()),
            3,
            &env_measured,
            Reach::Local,
        ));

        // Pruning drops models no longer in the active set.
        enrichment.retain_models(&BTreeSet::new());
        assert!(!enrichment.knows_model(&model_id, Reach::Hub));
        assert!(
            enrichment
                .results
                .read()
                .expect("candidate enrichment results lock poisoned")
                .is_empty()
        );
    }

    #[test]
    fn measured_enrichment_refresh_supersedes_pending_hub_and_rejects_stale_pending_regression() {
        let model_id: ModelId = "hf:test/enrichment-model/enrichment-model-q4.gguf"
            .parse()
            .expect("model ID");
        let env_pending = AssessmentEnvironmentId("env-pending".to_owned());
        let env_measured = AssessmentEnvironmentId("env-measured".to_owned());
        let enrichment = CandidateEnrichment::default();
        let pending_result = CustomModelEnrichmentResult {
            license: Some("apache-2.0".to_owned()),
            drafter_withheld_reason: None,
            ..CustomModelEnrichmentResult::default()
        };
        let measured_result = CustomModelEnrichmentResult {
            license: None,
            drafter_withheld_reason: Some(DrafterWithheldReason::DoesNotFit),
            ..CustomModelEnrichmentResult::default()
        };

        // Startup Hub pass records an unmeasured (Pending) result.
        assert!(enrichment.record_in(
            (model_id.clone(), "target-a".to_owned()),
            1,
            env_pending.clone(),
            FitChoice::default(),
            false,
            Reach::Hub,
            pending_result.clone(),
        ));
        assert!(!enrichment.computed_in(&model_id, &env_measured, FitChoice::default()));

        // Synchronous measured refresh supersedes the stale Pending Hub entry and preserves
        // prior remote metadata (license) while publishing the updated fit decision immediately.
        assert!(enrichment.record_measured_refresh(
            (model_id.clone(), "target-a".to_owned()),
            1,
            env_measured.clone(),
            FitChoice::default(),
            measured_result,
        ));
        assert!(enrichment.computed_in(&model_id, &env_measured, FitChoice::default()));
        let stored = enrichment
            .results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(&model_id)
            .expect("stored")
            .result
            .clone();
        assert_eq!(
            stored.drafter_withheld_reason,
            Some(DrafterWithheldReason::DoesNotFit)
        );
        assert_eq!(stored.license.as_deref(), Some("apache-2.0"));

        // A lagging background Pending pass must NOT overwrite the measured result.
        assert!(enrichment.is_current_in(
            &(model_id.clone(), "target-a".to_owned()),
            1,
            &env_pending,
            FitChoice::default(),
            false,
            Reach::Hub,
        ));
        assert!(!enrichment.record_in(
            (model_id.clone(), "target-a".to_owned()),
            1,
            env_pending,
            FitChoice::default(),
            false,
            Reach::Hub,
            pending_result,
        ));
        let still_measured = enrichment
            .results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(&model_id)
            .expect("stored")
            .result
            .clone();
        assert_eq!(
            still_measured.drafter_withheld_reason,
            Some(DrafterWithheldReason::DoesNotFit)
        );

        // Background Hub pass in env_measured still sees itself as not yet Hub-current and
        // can upgrade reach to Hub once assessor.adopt lands.
        assert!(!enrichment.is_current_in(
            &(model_id.clone(), "target-a".to_owned()),
            1,
            &env_measured,
            FitChoice::default(),
            true,
            Reach::Hub,
        ));
    }

    /// Regression test (GitHub #269): when both target and catalog reference
    /// have `WeightSample`s and `weight_match` explicitly rejects lineage
    /// (`divergence > LINEAGE_DIVERGENCE`, e.g. Qwen3.6-35B-A3B vs
    /// Qwen3.5-35B-A3B), `resolve_fingerprint_match` must NOT fall back to
    /// shape-only `ModelShape::variant_of` (or an identical-shape/tokenizer
    /// fingerprint) to offer a cross-generation drafter.
    #[test]
    fn explicit_weight_lineage_rejection_does_not_fall_back_to_shape_variant() {
        let qwen35: ModelId = "hf:unsloth/Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4.gguf"
            .parse()
            .expect("model ID");

        let qwen35_fp = ModelFingerprint {
            architecture: "qwen35moe".to_owned(),
            block_count: 40,
            embedding_length: 2048,
            head_count: 16,
            head_count_kv: 2,
            key_length: 256,
            vocab_size: 248320,
            expert_count: Some(256),
            tokenizer_digest: "tok-v1".to_owned(),
        };
        let mut qwen36_different_tok = qwen35_fp.clone();
        qwen36_different_tok.tokenizer_digest = "tok-v2".to_owned();

        let catalog = vec![(qwen35.clone(), qwen35_fp.clone())];

        let sample_from = |offset: f32, slope: f32| -> WeightSample {
            let mut tensors = BTreeMap::new();
            for (idx, name) in [
                "blk.0.attn_norm.weight",
                "blk.1.attn_norm.weight",
                "output_norm.weight",
            ]
            .into_iter()
            .enumerate()
            {
                let values: Vec<f32> = (0..64)
                    .map(|i| {
                        let x = (i as f32) * 0.1 + (idx as f32) * 0.3;
                        x.sin() + offset * (x * slope).cos()
                    })
                    .collect();
                tensors.insert(name.to_owned(), values);
            }
            WeightSample::decode(&serde_json::to_vec(&tensors).expect("encode tensors"))
                .expect("decode weight sample")
        };

        let ref_sample = sample_from(0.0, 1.0);
        let same_lineage = sample_from(0.0, 1.0);
        // Diverges well past LINEAGE_DIVERGENCE (2.5e-4), modelling a new generation.
        let other_generation = sample_from(0.25, 2.3);
        assert!(!other_generation.shares_lineage_with(&ref_sample));
        assert!(same_lineage.shares_lineage_with(&ref_sample));

        let rejected = evaluate_weight_match(&other_generation, &[(&qwen35, &ref_sample)]);
        assert_eq!(rejected, WeightMatch::Rejected(BTreeSet::from([qwen35.clone()])));

        // Neither exact fingerprint nor shape-only variant_of falls back to the rejected model.
        assert_eq!(
            resolve_fingerprint_match(&qwen35_fp, &catalog, &rejected),
            None
        );
        assert_eq!(
            resolve_fingerprint_match(&qwen36_different_tok, &catalog, &rejected),
            None
        );

        // When no weight comparison was possible, shape-only variant_of still matches.
        assert_eq!(
            resolve_fingerprint_match(&qwen36_different_tok, &catalog, &WeightMatch::Unavailable),
            Some(qwen35.clone())
        );

        // When weights share lineage, it matches directly.
        let matched = evaluate_weight_match(&same_lineage, &[(&qwen35, &ref_sample)]);
        assert_eq!(matched, WeightMatch::Matched(qwen35.clone()));
        assert_eq!(
            resolve_fingerprint_match(&qwen36_different_tok, &catalog, &matched),
            Some(qwen35)
        );
    }

    #[test]
    fn full_precision_name_orders_quantized_files_before_reference_floats() {
        assert!(full_precision_name(Path::new("BF16/model-BF16-00001-of-00002.gguf")));
        assert!(full_precision_name(Path::new("model-f16.gguf")));
        assert!(full_precision_name(Path::new("model-FP32.gguf")));
        assert!(!full_precision_name(Path::new("model-Q8_0.gguf")));
        assert!(!full_precision_name(Path::new("model-UD-Q4_K_XL.gguf")));
    }

    #[test]
    fn model_wide_unsupported_distinguishes_header_refusals_from_weight_types() {
        use magnitude_service_contracts::models::{
            KnownUnsupportedReason, UnsupportedReason, WeightTypeCount,
        };
        let unsupported = |reason: KnownUnsupportedReason| ModelAssessment::Unsupported {
            profile: None,
            reasons: vec![UnsupportedReason::Known(reason)],
            detail: String::new(),
        };
        assert!(is_model_wide_unsupported(&unsupported(
            KnownUnsupportedReason::TiedOutputHead
        )));
        assert!(is_model_wide_unsupported(&unsupported(
            KnownUnsupportedReason::UnrecognizedTensor {
                name: "rope_freqs.weight".to_owned(),
            }
        )));
        assert!(!is_model_wide_unsupported(&unsupported(
            KnownUnsupportedReason::WeightTypes {
                types: vec![WeightTypeCount {
                    ggml_type: "IQ1_M".to_owned(),
                    tensor_count: 1,
                }],
            }
        )));
        assert!(!is_model_wide_unsupported(&unsupported(
            KnownUnsupportedReason::Unreadable
        )));
    }

    fn test_fit_assessment(
        served_context: u32,
        performance: ModelPerformance,
        drafter: DrafterVerdict,
    ) -> ModelAssessment {
        ModelAssessment::Fits {
            profile: ServingProfile {
                context_length: 131_072,
            },
            served: ServingProfile {
                context_length: served_context,
            },
            assessment_id: magnitude_service_contracts::models::ModelAssessmentId(
                "test-assessment".to_owned(),
            ),
            memory: Vec::new(),
            memory_breakdown: magnitude_service_contracts::models::MemoryBreakdown {
                weights_bytes: 0,
                context_bytes: 0,
                overhead_bytes: 0,
            },
            placement: magnitude_service_contracts::models::ModelPlacement {
                device_bytes: 0,
                host_bytes: 0,
                disk_bytes: 0,
                lookup_disk_bytes: 0,
                mesh: None,
            },
            residency: ModelResidency::Resident { performance },
            projector: magnitude_service_contracts::models::ProjectorVerdict::None,
            drafter,
        }
    }

    fn test_does_not_fit(drafter: DrafterVerdict) -> ModelAssessment {
        ModelAssessment::DoesNotFit {
            profile: ServingProfile {
                context_length: 131_072,
            },
            shortfall: ServingProfile {
                context_length: 16_384,
            },
            assessment_id: magnitude_service_contracts::models::ModelAssessmentId(
                "test-shortfall".to_owned(),
            ),
            memory: Vec::new(),
            limiting_resource: "device".to_owned(),
            deficit_bytes: 1_000_000,
            projector: magnitude_service_contracts::models::ProjectorVerdict::None,
            drafter,
            tight_fit_context: None,
            fits_without_vision: false,
        }
    }

    fn estimated(samples: &[(u32, f64)]) -> ModelPerformance {
        use magnitude_service_contracts::models::PerformanceEvidence;
        ModelPerformance::Estimated {
            samples: samples
                .iter()
                .map(|&(context_tokens, estimated_tokens_per_second)| PerformanceEvidence {
                    context_tokens,
                    estimated_tokens_per_second,
                })
                .collect(),
        }
    }

    #[test]
    fn drafter_admission_admits_any_fitting_drafter_regardless_of_estimated_speed() {
        let bound = DrafterVerdict::Bound {
            method: SpeculativeMethod::DFlash2,
            memory_bytes: 790_000_000,
        };
        let plain_128k = test_fit_assessment(
            131_072,
            estimated(&[(25_000, 79.6), (50_000, 78.6), (75_000, 77.8), (131_072, 70.9)]),
            DrafterVerdict::None,
        );
        // Even when pre-load speed estimates are lower than plain (e.g. conservative priors or
        // smaller VRAM bank), pre-load admission admits any fitting drafter so runtime adaptive
        // draft control can decide on real traffic.
        let drafted_lower_est = test_fit_assessment(
            131_072,
            estimated(&[(25_000, 75.0), (50_000, 74.0), (75_000, 73.0), (131_072, 66.0)]),
            bound.clone(),
        );
        assert_eq!(drafter_admission(&plain_128k, &drafted_lower_est), Ok(()));
        assert_eq!(
            automatic_admission(true, &bound, &plain_128k, &drafted_lower_est),
            (true, None)
        );

        // Fitting at a smaller context tier also admits; runtime decides whether it pays.
        let drafted_64k_tie = test_fit_assessment(
            65_536,
            estimated(&[(25_000, 29.0), (50_000, 28.73), (65_536, 28.4)]),
            bound.clone(),
        );
        assert_eq!(drafter_admission(&plain_128k, &drafted_64k_tie), Ok(()));
        assert_eq!(
            automatic_admission(true, &bound, &plain_128k, &drafted_64k_tie),
            (true, None)
        );
    }

    #[test]
    fn drafter_admission_handles_pending_fit_failures_and_ineligible_candidates() {
        let bound = DrafterVerdict::Bound {
            method: SpeculativeMethod::DFlash2,
            memory_bytes: 790_000_000,
        };
        let plain_pending =
            test_fit_assessment(131_072, ModelPerformance::Pending, DrafterVerdict::None);
        let drafted_pending =
            test_fit_assessment(65_536, ModelPerformance::Pending, bound.clone());

        assert_eq!(drafter_admission(&plain_pending, &drafted_pending), Ok(()));
        assert_eq!(
            automatic_admission(true, &bound, &plain_pending, &drafted_pending),
            (true, None)
        );

        // Fit failures withhold with DoesNotFit.
        let no_fit_drafted = test_does_not_fit(bound.clone());
        let no_fit_plain = test_does_not_fit(DrafterVerdict::None);
        assert_eq!(
            drafter_admission(&plain_pending, &no_fit_drafted),
            Err(DrafterWithheldReason::DoesNotFit)
        );
        assert_eq!(
            drafter_admission(&no_fit_plain, &drafted_pending),
            Err(DrafterWithheldReason::DoesNotFit)
        );

        // Ineligible (user-entered Other or untested Fingerprint) and rejected candidates are
        // never marked automatic; when an ineligible bound candidate does not fit, it still
        // reports DoesNotFit so the UI never presents an un-fittable drafter as fitting.
        assert_eq!(
            automatic_admission(false, &bound, &plain_pending, &drafted_pending),
            (false, None)
        );
        assert_eq!(
            automatic_admission(false, &bound, &plain_pending, &no_fit_drafted),
            (false, Some(DrafterWithheldReason::DoesNotFit))
        );
        let rejected = DrafterVerdict::Rejected {
            reasons: Vec::new(),
            detail: "incompatible".to_owned(),
        };
        assert_eq!(
            automatic_admission(true, &rejected, &plain_pending, &drafted_pending),
            (false, None)
        );
        assert_eq!(
            automatic_admission(true, &rejected, &plain_pending, &no_fit_drafted),
            (false, None)
        );
    }

    #[test]
    fn candidate_enrichment_tracks_context_choice_for_local_drafter_fit() {
        use magnitude_service_models::CustomModelEnrichment;

        let model_id: ModelId = "hf:test/ctx-model/ctx-model-q4.gguf"
            .parse()
            .expect("model ID");
        let env = AssessmentEnvironmentId("env-measured".to_owned());
        let enrichment = CandidateEnrichment::default();
        let auto_result = CustomModelEnrichmentResult {
            license: Some("apache-2.0".to_owned()),
            drafter_withheld_reason: None,
            ..CustomModelEnrichmentResult::default()
        };
        let fixed_64k = ContextChoice::Fixed { tokens: 65_536 };
        let fixed_result = CustomModelEnrichmentResult {
            drafter_withheld_reason: Some(DrafterWithheldReason::DoesNotFit),
            ..CustomModelEnrichmentResult::default()
        };

        let auto_fit = FitChoice::default();
        let fixed_64k_fit = FitChoice {
            context: fixed_64k,
            vision: VisionChoice::Auto,
        };
        assert!(!enrichment.knows_local_drafter_fit(
            &model_id,
            "target-a",
            ContextChoice::Auto,
            VisionChoice::Auto,
        ));
        assert!(enrichment.record_in(
            (model_id.clone(), "target-a".to_owned()),
            1,
            env.clone(),
            auto_fit,
            true,
            Reach::Hub,
            auto_result.clone(),
        ));
        assert!(enrichment.knows_local_drafter_fit(
            &model_id,
            "target-a",
            ContextChoice::Auto,
            VisionChoice::Auto,
        ));
        assert!(!enrichment.knows_local_drafter_fit(
            &model_id,
            "target-a",
            fixed_64k,
            VisionChoice::Auto,
        ));
        assert!(!enrichment.computed_in(&model_id, &env, fixed_64k_fit));
        assert!(!enrichment.is_current_in(
            &(model_id.clone(), "target-a".to_owned()),
            2,
            &env,
            fixed_64k_fit,
            true,
            Reach::Local,
        ));

        // Synchronous local context refresh supersedes the prior Auto Hub entry while preserving
        // Hub metadata (`license`) and immediately releasing assessment for Fixed(64K).
        assert!(enrichment.record_context_refresh(
            (model_id.clone(), "target-a".to_owned()),
            2,
            env.clone(),
            fixed_64k_fit,
            true,
            fixed_result,
        ));
        assert!(enrichment.knows_local_drafter_fit(
            &model_id,
            "target-a",
            fixed_64k,
            VisionChoice::Auto,
        ));
        assert!(enrichment.computed_in(&model_id, &env, fixed_64k_fit));
        let stored = enrichment
            .results
            .read()
            .expect("candidate enrichment results lock poisoned")
            .get(&model_id)
            .expect("stored")
            .result
            .clone();
        assert_eq!(
            stored.drafter_withheld_reason,
            Some(DrafterWithheldReason::DoesNotFit)
        );
        assert_eq!(stored.license.as_deref(), Some("apache-2.0"));

        // Resetting back to Auto invalidates Fixed(64K) until refreshed for Auto again.
        assert!(!enrichment.knows_local_drafter_fit(
            &model_id,
            "target-a",
            ContextChoice::Auto,
            VisionChoice::Auto,
        ));
        assert!(enrichment.record_context_refresh(
            (model_id.clone(), "target-a".to_owned()),
            3,
            env,
            auto_fit,
            true,
            auto_result,
        ));
        assert!(enrichment.knows_local_drafter_fit(
            &model_id,
            "target-a",
            ContextChoice::Auto,
            VisionChoice::Auto,
        ));
    }

    #[test]
    fn build_context_candidates_response_shares_single_owner_drafter_admission() {
        use magnitude_engine::assessment::{
            DrafterVerdict as EngineDrafterVerdict, ModelResidency as EngineResidency, Performance,
        };
        use magnitude_executor::assessment::{
            ExecutionFit, ExecutionShortfall, MemoryBreakdown, ModelPlacement, PerformanceEstimate,
        };
        use std::num::NonZeroU64;

        let fit_rung = |tokens: u32, memory_bytes: u64, tok_s: Option<f64>| -> ContextRungAssessment {
            let performance = match tok_s {
                Some(rate) => Performance::Estimated(
                    performance_depths(tokens)
                        .into_iter()
                        .map(|context_tokens| PerformanceEstimate {
                            context_tokens,
                            tokens_per_second: rate,
                        })
                        .collect(),
                ),
                None => Performance::Pending,
            };
            ContextRungAssessment {
                tokens,
                execution: ModelExecution::Fits {
                    fit: ExecutionFit {
                        fit_context_tokens: tokens,
                        domains: Vec::new(),
                        breakdown: MemoryBreakdown {
                            weights_bytes: memory_bytes,
                            context_bytes: 0,
                            overhead_bytes: 0,
                        },
                        placement: ModelPlacement {
                            device_bytes: memory_bytes,
                            host_bytes: 0,
                            disk_bytes: 0,
                            lookup_disk_bytes: 0,
                        },
                        bank: None,
                        short_context_resident: false,
                    },
                    residency: EngineResidency::Resident { performance },
                },
                drafter: EngineDrafterVerdict::None,
                mesh: None,
            }
        };
        let limiting_store = seismic::Devices::discover(&[])
            .expect("devices")
            .topology()
            .stores()[0]
            .id();
        let shortfall_rung = |tokens: u32, deficit: u64| -> ContextRungAssessment {
            ContextRungAssessment {
                tokens,
                execution: ModelExecution::DoesNotFit(ExecutionShortfall {
                    fit_context_tokens: tokens,
                    domains: Vec::new(),
                    limiting: limiting_store,
                    deficit_bytes: NonZeroU64::new(deficit).expect("non-zero"),
                }),
                drafter: EngineDrafterVerdict::None,
                mesh: None,
            }
        };

        // Case 1 (BUG-054): 32K fits drafted faster than plain (55 vs 29 tok/s), 64K only fits plain.
        let plain = vec![
            fit_rung(65_536, 9_300_000_000, Some(29.0)),
            fit_rung(32_768, 8_800_000_000, Some(29.0)),
        ];
        let drafted = vec![
            shortfall_rung(65_536, 138_200_000),
            fit_rung(32_768, 9_600_000_000, Some(55.0)),
        ];
        let response = build_context_candidates_response(
            Some((65_536, plain.clone())),
            Some((SpeculativeMethod::Mtp, drafted.clone())),
        )
        .expect("response");
        assert_eq!(response.auto_rung, Some(32_768));
        let rung_64k = response.rungs.iter().find(|r| r.tokens == 65_536).unwrap();
        assert!(rung_64k.fits);
        assert_eq!(
            rung_64k.drafter_effect,
            Some(ContextDrafterEffect::Withholds {
                method: SpeculativeMethod::Mtp
            })
        );
        let rung_32k = response.rungs.iter().find(|r| r.tokens == 32_768).unwrap();
        assert!(rung_32k.fits);
        assert_eq!(rung_32k.drafter_effect, None);

        // Case 2 (Fit-only admission): even when 32K drafted has a lower pre-load speed estimate
        // than 64K plain, Auto still admits the fitting drafter and lets runtime control decide.
        let slow_drafted = vec![
            shortfall_rung(65_536, 138_200_000),
            fit_rung(32_768, 9_600_000_000, Some(31.0)),
        ];
        let slow_response = build_context_candidates_response(
            Some((65_536, plain)),
            Some((SpeculativeMethod::Mtp, slow_drafted)),
        )
        .expect("slow response");
        assert_eq!(slow_response.auto_rung, Some(32_768));
        assert_eq!(
            slow_response
                .rungs
                .iter()
                .find(|r| r.tokens == 65_536)
                .unwrap()
                .drafter_effect,
            Some(ContextDrafterEffect::Withholds {
                method: SpeculativeMethod::Mtp
            })
        );

        // Case 3 (Explicit pinned drafter): drafted rungs passed as the sole rung set -> 64K
        // honestly refuses (`fits: false`) and never claims `Without MTP`.
        let pinned_response =
            build_context_candidates_response(Some((65_536, drafted)), None).expect("pinned");
        let pinned_64k = pinned_response
            .rungs
            .iter()
            .find(|r| r.tokens == 65_536)
            .unwrap();
        assert!(!pinned_64k.fits);
        assert_eq!(pinned_64k.drafter_effect, None);

        // Case 4 (Resident Auto 64K floor): prefers 64K resident over 256K streamed,
        // but keeps 256K streamed when only 48K/32K are resident.
        let streamed_rung = |tokens: u32, memory_bytes: u64, tok_s: f64| -> ContextRungAssessment {
            let mut rung = fit_rung(tokens, memory_bytes, Some(tok_s));
            if let ModelExecution::Fits { residency, .. } = &mut rung.execution {
                let performance = Performance::Estimated(
                    performance_depths(tokens)
                        .into_iter()
                        .map(|context_tokens| PerformanceEstimate {
                            context_tokens,
                            tokens_per_second: tok_s,
                        })
                        .collect(),
                );
                *residency = EngineResidency::Streamed {
                    performance: performance.clone(),
                    floor_performance: performance,
                    shares: magnitude_executor::assessment::ExpertShares::new(
                        64,
                        192,
                        NonZeroU64::new(256).unwrap(),
                        magnitude_executor::assessment::ColdSource::HostTier {
                            slots: 256,
                            cache_bytes: 9_000_000_000,
                        },
                    ),
                };
            }
            rung
        };
        let prefers_64k_resident = build_context_candidates_response(
            Some((
                262_144,
                vec![
                    streamed_rung(262_144, 24_000_000_000, 40.0),
                    fit_rung(65_536, 22_000_000_000, Some(120.0)),
                    fit_rung(32_768, 21_000_000_000, Some(120.0)),
                ],
            )),
            None,
        )
        .expect("prefers 64K resident");
        assert_eq!(prefers_64k_resident.auto_rung, Some(65_536));

        let keeps_256k_streamed_above_48k_resident = build_context_candidates_response(
            Some((
                262_144,
                vec![
                    streamed_rung(262_144, 24_000_000_000, 40.0),
                    fit_rung(49_152, 22_000_000_000, Some(120.0)),
                    fit_rung(32_768, 21_000_000_000, Some(120.0)),
                ],
            )),
            None,
        )
        .expect("keeps 256K streamed");
        assert_eq!(
            keeps_256k_streamed_above_48k_resident.auto_rung,
            Some(262_144)
        );
    }

    /// Background enrichment and Explore drafter retries double exponentially from
    /// `ENRICHMENT_RETRY_DELAY` (5 min) and cap at `MAX_ENRICHMENT_RETRY_DELAY` (6 h)
    /// without overflowing on repeated failures.
    #[test]
    fn enrichment_retry_delay_backs_off_exponentially_and_caps() {
        assert_eq!(enrichment_retry_delay(0), ENRICHMENT_RETRY_DELAY);
        assert_eq!(enrichment_retry_delay(1), std::time::Duration::from_secs(300));
        assert_eq!(enrichment_retry_delay(2), std::time::Duration::from_secs(600));
        assert_eq!(enrichment_retry_delay(3), std::time::Duration::from_secs(1200));
        assert_eq!(enrichment_retry_delay(4), std::time::Duration::from_secs(2400));
        assert_eq!(enrichment_retry_delay(8), MAX_ENRICHMENT_RETRY_DELAY);
        assert_eq!(enrichment_retry_delay(u32::MAX), MAX_ENRICHMENT_RETRY_DELAY);
    }

    #[test]
    fn hub_enrichment_for_old_target_does_not_suppress_local_enrichment_for_new_target() {
        let model_id: ModelId = "hf:test/explore-download/model-q4.gguf"
            .parse()
            .expect("model ID");
        let env = AssessmentEnvironmentId("env-measured".to_owned());
        let enrichment = CandidateEnrichment::default();
        let old_target = (model_id.clone(), "catalog-target".to_owned());
        let new_target = (model_id.clone(), "installed-target".to_owned());
        let hub_result = CustomModelEnrichmentResult {
            license: Some("apache-2.0".to_owned()),
            ..CustomModelEnrichmentResult::default()
        };
        let local_result = CustomModelEnrichmentResult {
            drafter_withheld_reason: Some(DrafterWithheldReason::DoesNotFit),
            ..CustomModelEnrichmentResult::default()
        };

        assert!(enrichment.record_in(
            old_target.clone(),
            1,
            env.clone(),
            FitChoice::default(),
            true,
            Reach::Hub,
            hub_result,
        ));
        // Same target_id: Hub entry still satisfies/shields Local for the same context choice.
        assert!(enrichment.is_current_in(
            &old_target,
            2,
            &env,
            FitChoice::default(),
            true,
            Reach::Local,
        ));
        assert!(!enrichment.record_in(
            old_target,
            2,
            env.clone(),
            FitChoice::default(),
            true,
            Reach::Local,
            local_result.clone(),
        ));

        // New target_id: stale Hub entry for the old target must not suppress Local enrichment.
        assert!(!enrichment.is_current_in(
            &new_target,
            2,
            &env,
            FitChoice::default(),
            true,
            Reach::Local,
        ));
        assert!(enrichment.record_in(
            new_target.clone(),
            2,
            env.clone(),
            FitChoice::default(),
            true,
            Reach::Local,
            local_result.clone(),
        ));
        let results = enrichment
            .results
            .read()
            .expect("candidate enrichment results lock poisoned");
        let stored = results.get(&model_id).expect("stored");
        assert_eq!(stored.target_id, new_target.1);
        assert_eq!(stored.reach, Reach::Local);
        assert_eq!(stored.result, local_result);
    }

    #[cfg(unix)]
    #[test]
    fn local_enrichment_folder_entries_follow_symlinks_and_skip_dotfiles() {
        let dir = tempfile::tempdir().expect("tempdir");
        let blobs = dir.path().join("blobs");
        let snapshot = dir.path().join("snapshot");
        std::fs::create_dir_all(&blobs).expect("create blobs");
        std::fs::create_dir_all(&snapshot).expect("create snapshot");

        let blob_a = blobs.join("sha-a");
        let blob_b = blobs.join("sha-b");
        std::fs::write(&blob_a, b"draft-v1").expect("write blob a");
        std::fs::write(&blob_b, b"draft-v2-longer").expect("write blob b");

        // Dotfile must be ignored (matching `scan_ggufs`).
        std::fs::write(snapshot.join(".hidden-draft.gguf"), b"hidden").expect("write hidden");
        let base = local_enrichment_folder_entries(&snapshot, None);
        assert!(base.is_empty(), "dotfiles must be skipped: {base:?}");

        // Adding a symlinked `.gguf` drafter changes the folder digest.
        let link = snapshot.join("drafter.gguf");
        std::os::unix::fs::symlink(&blob_a, &link).expect("symlink blob a");
        let with_a = local_enrichment_folder_entries(&snapshot, None);
        assert_eq!(with_a.len(), 1);
        assert_eq!(with_a[0].name, "drafter.gguf");
        assert_eq!(with_a[0].len, 8);
        assert_ne!(with_a, base);

        // Retargeting the symlink to another blob changes the folder digest.
        std::fs::remove_file(&link).expect("remove old symlink");
        std::os::unix::fs::symlink(&blob_b, &link).expect("symlink blob b");
        let with_b = local_enrichment_folder_entries(&snapshot, None);
        assert_eq!(with_b.len(), 1);
        assert_eq!(with_b[0].len, 15);
        assert_ne!(with_b, with_a);

        // Removing the symlink changes the folder digest back to empty.
        std::fs::remove_file(&link).expect("remove symlink");
        let after_remove = local_enrichment_folder_entries(&snapshot, None);
        assert_eq!(after_remove, base);
    }

    #[test]
    fn without_projector_package_strips_projector_files_and_relationships() {
        use magnitude_service_contracts::models::{
            ModelFile, ModelFileId, ModelFileRelationship, ModelFileRole, ModelPackage,
            ModelPackageId, ModelPackageProperties, ModelPackageSource,
        };

        let weights = ModelFile {
            id: ModelFileId("file_w".to_owned()),
            path: PathBuf::from("model.gguf"),
            role: ModelFileRole::Weights,
            size_bytes: 1000,
            tensor_storage_bytes: None,
            sha256: "a".repeat(64),
        };
        let projector = ModelFile {
            id: ModelFileId("file_p".to_owned()),
            path: PathBuf::from("mmproj.gguf"),
            role: ModelFileRole::Projector,
            size_bytes: 200,
            tensor_storage_bytes: None,
            sha256: "b".repeat(64),
        };
        let package = ModelPackage {
            id: ModelPackageId("pkg_vlm".to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: "owner/vlm-GGUF".to_owned(),
                revision: "a".repeat(40),
            },
            files: vec![weights.clone(), projector.clone()],
            relationships: vec![ModelFileRelationship::ProjectorFor {
                projector_file_id: projector.id.clone(),
                weights_file_id: weights.id.clone(),
            }],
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

        let stripped = without_projector_package(&package);
        assert_eq!(stripped.files.len(), 1);
        assert_eq!(stripped.files[0].role, ModelFileRole::Weights);
        assert!(stripped.relationships.is_empty());
        assert!(!stripped.has_projector());
        assert_ne!(stripped.id, package.id);
    }
}
