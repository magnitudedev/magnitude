use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

use futures_util::future::BoxFuture;
use hf_hub::HFClient;
use magnitude_service_contracts::models::{
    FoundSource, InstalledModelPackage, InstalledModelPackagesResponse, LocalModelsConfiguration,
    ModelFileRelationship, ModelFileRole, ModelId, ModelPackage, ModelPackageId,
    ModelPackageInstallationOrigin, ModelPackageSource, ModelRoot, ModelRootKind,
    PackageValidation, ServableModelBundle,
};
use magnitude_service_contracts::{
    ComponentRelationship, ComponentRole, ContentIdentity, HubCacheOwner, Integrity,
    InventoryEntryId, InventoryError, InventoryModel, InventoryProperties, LocalDeclaration,
    ModelAvailability, ModelComponent, ModelLocation, ModelOperation, ModelSource,
    ResolvedComponent, ResolvedModel,
};
use magnitude_service_utils::file_cache::recover_map;
use sha2::{Digest, Sha256};

use crate::cache::{ModelCache, ModelIndexKind};
use crate::candidate_files::RecognizedArchitectures;
use crate::catalog::RecommendableModel;
use crate::download::blob_key;
use crate::gguf;
use crate::hugging_face::HubCredential;
use crate::identity::{content_id, fingerprint, inventory_entry_id, stable_path};
use crate::package_service::PrimaryEvidence;
use crate::snapshot_blobs::RepositoryBlobs;
use crate::store_fs::ensure_store_layout;

/// The failure code of a model whose files are in a format the engine can't read.
pub(crate) const UNSUPPORTED_FORMAT_CODE: &str = "unsupported_format";
/// The failure code of a found model whose file can't be opened.
const UNREADABLE_CODE: &str = "unreadable";
const MAX_SCAN_ENTRIES: usize = 100_000;
/// Upper bound on total filesystem entries visited during one recursive model scan, keeping
/// broad directories (such as a drive root) bounded even when few `.gguf` files are present.
const MAX_SCAN_VISITED_ENTRIES: usize = 100_000;
const MAX_SCAN_DEPTH: usize = 8;
const BACKGROUND_RECONCILIATION_RETRY_DELAY: std::time::Duration =
    std::time::Duration::from_secs(1);

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct CacheEvidence {
    content_id: String,
    observation_key: String,
    metadata_key: String,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct CachedModelMetadata {
    pub(crate) name: String,
    pub(crate) properties: InventoryProperties,
    pub(crate) supported_parameters: Vec<String>,
}

/// The inventory index: what a scan found, and the evidence each cacheable model was inspected
/// from, which the next scan reuses where it still holds. It is derived from the models on disk
/// alone, so what it lacks is inspected again; the installed packages are derived from its models
/// whenever they are read, and are not kept in it.
#[derive(Debug, serde::Serialize)]
struct InventoryCache {
    models: BTreeMap<InventoryEntryId, InventoryModel>,
    evidence: BTreeMap<InventoryEntryId, CacheEvidence>,
}

type HydratedInventory = (
    BTreeMap<InventoryEntryId, InventoryModel>,
    BTreeMap<InventoryEntryId, CacheEvidence>,
);

/// What a process changes of the inventory index ([`persist_inventory_index`]).
enum IndexChange {
    /// A whole scan: the index is then what it found.
    Scanned {
        models: BTreeMap<InventoryEntryId, InventoryModel>,
        evidence: BTreeMap<InventoryEntryId, CacheEvidence>,
    },
    /// One model published, with its evidence where it is cacheable.
    Published {
        model: InventoryModel,
        evidence: Option<CacheEvidence>,
    },
    /// One managed snapshot reconciled: stale entries for that snapshot are dropped and the
    /// newly grouped snapshot entries are published atomically without touching other entries.
    SnapshotReconciled {
        removed: Vec<InventoryEntryId>,
        published: Vec<(InventoryModel, Option<CacheEvidence>)>,
    },
    /// One model removed.
    Removed(InventoryEntryId),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct InstalledPackageRecord {
    pub(crate) installed: InstalledModelPackage,
    pub(crate) model: InventoryModel,
    pub(crate) primary: Option<PrimaryEvidence>,
}

/// Every installed package occurrence, and every directory inside a location that could not be
/// read. An unreadable directory is skipped so the rest of its location is still listed.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct InstalledPackageSnapshot {
    pub(crate) records: BTreeMap<InventoryEntryId, InstalledPackageRecord>,
    pub(crate) unreadable_directories: BTreeSet<UnreadableDirectory>,
}

/// A directory inside the location `source` names, rooted at `root`, that Magnitude could not
/// read, with why.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct UnreadableDirectory {
    pub(crate) source: FoundSource,
    pub(crate) root: PathBuf,
    pub(crate) path: PathBuf,
    pub(crate) detail: String,
}

impl UnreadableDirectory {
    fn of(root: &ModelRoot, path: PathBuf, detail: String) -> Self {
        let source = match root.kind {
            ModelRootKind::HuggingFaceCache => FoundSource::HuggingFaceCache,
            ModelRootKind::LmStudio => FoundSource::LmStudio,
            ModelRootKind::LlamaCpp => FoundSource::LlamaCpp,
            ModelRootKind::Ollama => FoundSource::Ollama,
            ModelRootKind::Folder => FoundSource::Folder {
                path: root.path.clone(),
            },
        };
        Self {
            source,
            root: root.path.clone(),
            path,
            detail,
        }
    }
}

impl InstalledPackageSnapshot {
    pub(crate) fn response(
        &self,
        revision: u64,
        reconciliation_complete: bool,
    ) -> InstalledModelPackagesResponse {
        self.response_of(revision, reconciliation_complete, |_| true)
    }

    /// One package per content among the occurrences `include` keeps, each represented by its
    /// highest-precedence occurrence.
    pub(crate) fn response_of(
        &self,
        revision: u64,
        reconciliation_complete: bool,
        include: impl Fn(&InstalledPackageRecord) -> bool,
    ) -> InstalledModelPackagesResponse {
        let packages = self
            .records
            .values()
            .filter(|record| include(record))
            .fold(
                BTreeMap::<ModelPackageId, InstalledModelPackage>::new(),
                |mut packages, record| {
                    packages
                        .entry(record.installed.package.id.clone())
                        .and_modify(|selected| {
                            if origin_precedence(record.installed.origin)
                                < origin_precedence(selected.origin)
                            {
                                *selected = record.installed.clone();
                            }
                        })
                        .or_insert_with(|| record.installed.clone());
                    packages
                },
            );
        InstalledModelPackagesResponse {
            revision,
            reconciliation_complete,
            packages: packages.into_values().collect(),
        }
    }

    /// The snapshot files Magnitude's copies of `package_id` are made of, each by repository,
    /// commit and path.
    fn managed_entries(&self, package_id: &ModelPackageId) -> BTreeSet<(String, String, PathBuf)> {
        self.records
            .values()
            .filter(|record| &record.installed.package.id == package_id)
            .flat_map(occurrence_entries)
            .collect()
    }

    /// Whether deleting Magnitude's copies of `package_id` would unlink a snapshot file that a
    /// Magnitude package outside `removing` is served from too. Two packages can name the same
    /// file in one snapshot (a target with its projector, and the same weights found on their own
    /// when the snapshot has several projectors); deleting one deletes the other's file.
    pub(crate) fn shares_managed_files(
        &self,
        package_id: &ModelPackageId,
        removing: &BTreeSet<ModelPackageId>,
    ) -> bool {
        let removed = self.managed_entries(package_id);
        self.records
            .values()
            .filter(|record| {
                &record.installed.package.id != package_id
                    && !removing.contains(&record.installed.package.id)
            })
            .flat_map(occurrence_entries)
            .any(|entry| removed.contains(&entry))
    }
}

/// The snapshot files of a Magnitude occurrence, each by repository, commit and path; none for an
/// occurrence elsewhere.
fn occurrence_entries(record: &InstalledPackageRecord) -> Vec<(String, String, PathBuf)> {
    let (
        ModelPackageInstallationOrigin::Magnitude,
        ModelLocation::MagnitudeCache { components, .. },
        ModelSource::HuggingFace {
            repository, commit, ..
        },
    ) = (
        record.installed.origin,
        &record.model.location,
        &record.model.source,
    )
    else {
        return Vec::new();
    };
    components
        .iter()
        .map(|component| {
            (
                repository.to_lowercase(),
                commit.clone(),
                component.path.clone(),
            )
        })
        .collect()
}

/// Which occurrence of the same content represents it: the managed store, then the Hugging Face
/// cache, LM Studio, llama.cpp, Ollama, and user folders and files.
pub(crate) fn origin_precedence(origin: ModelPackageInstallationOrigin) -> u8 {
    match origin {
        ModelPackageInstallationOrigin::Magnitude => 0,
        ModelPackageInstallationOrigin::HuggingFaceCache => 1,
        ModelPackageInstallationOrigin::LmStudio => 2,
        ModelPackageInstallationOrigin::LlamaCpp => 3,
        ModelPackageInstallationOrigin::Ollama => 4,
        ModelPackageInstallationOrigin::Folder => 5,
    }
}

/// Inventory settings. `local_models` is the local-models configuration in effect before ACN
/// supplies one at runtime: the model roots to scan, added models, hidden models and drafters.
#[derive(Debug, Clone)]
pub struct InventoryConfig {
    /// The model store's root, as given. A store path is named under it by the store's layout
    /// and only joined to it, never compared with a resolved path, which may reach the same file
    /// through links or, on Windows, in the verbatim form: a comparison is between paths resolved
    /// alike (`identity::stable_path`).
    pub root: PathBuf,
    pub cache_root: PathBuf,
    pub local_models: LocalModelsConfiguration,
    pub max_concurrent_downloads: usize,
    pub catalog_models: Vec<RecommendableModel>,
    pub catalog_header_digests: BTreeMap<String, String>,
    pub header_seed: Option<Arc<dyn crate::HeaderSeed>>,
    pub hub_endpoint: Option<String>,
    pub architectures: RecognizedArchitectures,
    pub header_cache_capacity: u64,
    /// The threads root scans may run at once: the service's share of the machine for
    /// background work; one unless the service sets it.
    pub scan_threads: std::num::NonZeroUsize,
}

pub(crate) fn catalog_target(model: &RecommendableModel) -> &ModelPackage {
    match &model.configuration.bundle {
        ServableModelBundle::Standalone { package, .. } => package,
        ServableModelBundle::SpeculativeDecoding { target, .. } => target,
    }
}

/// A model target's projector as a package of its own: what Magnitude stores when the target's
/// weights are found in another app's location, so those weights are never copied. Its one file
/// is the target's projector file, so the target composed of the found weights and this package
/// is exactly the target package.
pub(crate) fn catalog_projector_package(target: &ModelPackage) -> Option<ModelPackage> {
    let projector = target
        .files
        .iter()
        .find(|file| file.role == ModelFileRole::Projector)?;
    let files = vec![projector.clone()];
    Some(ModelPackage {
        id: crate::package_service::canonical_package_id(&files, &[]),
        source: target.source.clone(),
        files,
        relationships: Vec::new(),
        properties: target.properties.clone(),
    })
}

/// The file a store package is known by: its first weights file, or the projector of a projector
/// package.
pub(crate) fn package_primary_path(root: &Path, components: &[ModelComponent]) -> Option<PathBuf> {
    primary_path(root, components).or_else(|| match components {
        [component] if component.role == ComponentRole::Projector => {
            Some(root.join(&component.path))
        }
        _ => None,
    })
}

impl InventoryConfig {
    /// Validate the configuration and establish the paths the store serves, which hardware
    /// volume discovery reads ([`ManagedModelStore::served_paths`]).
    async fn prepare_roots(&self) -> Result<(), InventoryError> {
        validate_config(self)?;
        ensure_store_layout(&self.root).await?;
        tokio::fs::create_dir_all(&self.cache_root)
            .await
            .map_err(io_error)
    }

    fn user_home_dir() -> Option<PathBuf> {
        std::env::var_os("HOME")
            .filter(|value| !value.is_empty())
            .or_else(|| std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()))
            .map(PathBuf::from)
    }

    pub fn default_root() -> Result<PathBuf, InventoryError> {
        let home = Self::user_home_dir().ok_or_else(|| {
            InventoryError::InvalidRequest(
                "cannot determine the user home directory for the model store".to_owned(),
            )
        })?;
        Ok(home.join(".magnitude").join("models"))
    }

    pub fn default_cache_root() -> Result<PathBuf, InventoryError> {
        let home = Self::user_home_dir().ok_or_else(|| {
            InventoryError::InvalidRequest(
                "cannot determine the user home directory for the cache".to_owned(),
            )
        })?;
        Ok(home.join(".magnitude").join("cache"))
    }

    /// Adds enabled Hugging Face cache locations to the initial configuration.
    pub fn add_hugging_face_caches(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        self.local_models
            .roots
            .extend(paths.into_iter().map(|path| ModelRoot {
                kind: ModelRootKind::HuggingFaceCache,
                path,
                enabled: true,
            }));
    }

    pub fn with_roots(root: PathBuf, cache_root: PathBuf) -> Result<Self, InventoryError> {
        if !root.is_absolute() || !cache_root.is_absolute() {
            return Err(InventoryError::InvalidRequest(
                "model store and cache roots must be absolute".to_owned(),
            ));
        }
        Ok(Self {
            root,
            cache_root,
            local_models: LocalModelsConfiguration::default(),
            max_concurrent_downloads: 2,
            catalog_models: Vec::new(),
            catalog_header_digests: BTreeMap::new(),
            header_seed: None,
            architectures: RecognizedArchitectures::default(),
            hub_endpoint: None,
            header_cache_capacity: crate::header_cache::HEADER_CAPACITY_BYTES,
            scan_threads: std::num::NonZeroUsize::MIN,
        })
    }
}

/// Connect timeout for Hub/registry metadata and header-range requests so
/// blackholed endpoints fail promptly instead of stalling ~127 s per OS TCP SYN retry.
pub(crate) const HUB_HTTP_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);
/// Per-request timeout for Hub/registry metadata and small header-range reads
/// (bulk model weight downloads use their own streaming client with stall detection).
pub(crate) const HUB_HTTP_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// Build the HTTP client used for Hub/registry metadata and header-range requests.
pub(crate) fn build_metadata_http_client() -> Result<reqwest::Client, InventoryError> {
    crate::http_tls::with_extra_ca_certificates(reqwest::Client::builder())
        .connect_timeout(HUB_HTTP_CONNECT_TIMEOUT)
        .timeout(HUB_HTTP_REQUEST_TIMEOUT)
        .build()
        .map_err(|error| InventoryError::Upstream(error.to_string()))
}

/// A Hub client presenting `token`, or an anonymous one. ICN starts with implicit Hub credentials
/// disabled (`isolate_hub_credentials` in the service), so an anonymous client never picks up a
/// token from the environment or the Hugging Face token file.
fn hub_client(config: &InventoryConfig, token: Option<String>) -> Result<HFClient, InventoryError> {
    let mut builder = HFClient::builder().cache_dir(config.root.join("hub"));
    let extra_certs = crate::http_tls::extra_ca_certificates_from_env();
    if !extra_certs.is_empty() {
        let mut client_builder = reqwest::Client::builder().user_agent(format!(
            "magnitude-inference/{}",
            env!("CARGO_PKG_VERSION")
        ));
        for cert in extra_certs {
            client_builder = client_builder.add_root_certificate(cert);
        }
        let custom = client_builder
            .build()
            .map_err(|error| InventoryError::Upstream(error.to_string()))?;
        builder = builder.client(custom);
    }
    if let Some(endpoint) = &config.hub_endpoint {
        builder = builder.endpoint(endpoint.clone());
    }
    if let Some(token) = token {
        builder = builder.token(token);
    }
    builder
        .build()
        .map_err(|error| InventoryError::Upstream(error.to_string()))
}

pub struct ManagedModelStore {
    pub(crate) config: InventoryConfig,
    pub(crate) volume: Arc<crate::download::VolumeWrites>,
    pub(crate) client: HFClient,
    hub_credential: Arc<RwLock<Option<HubCredential>>>,
    pub(crate) http: reqwest::Client,
    pub(crate) models: Arc<RwLock<BTreeMap<InventoryEntryId, InventoryModel>>>,
    pub(crate) operations:
        Arc<tokio::sync::Mutex<BTreeMap<String, Arc<crate::download::DownloadOperation>>>>,
    pub(crate) download_slots: Arc<tokio::sync::Semaphore>,
    pub(crate) repository_gates:
        Arc<std::sync::Mutex<BTreeMap<String, Weak<tokio::sync::Semaphore>>>>,
    pub(crate) cache: ModelCache,
    local_models: Arc<RwLock<Arc<LocalModelsConfiguration>>>,
    root_scans: Arc<std::sync::Mutex<RootScans>>,
    pub(crate) installed_packages: Arc<RwLock<InstalledPackageSnapshot>>,
    pub(crate) model_assessments:
        Arc<RwLock<BTreeMap<String, crate::cache::CachedModelAssessment>>>,
    /// Legacy `<base>:<variant>` aliases read once at startup from any pre-upgrade
    /// `catalog-affiliations.json` for retired models. Never written.
    pub(crate) legacy_package_aliases: Arc<BTreeMap<ModelPackageId, Vec<String>>>,
    cache_evidence: Arc<RwLock<BTreeMap<InventoryEntryId, CacheEvidence>>>,
    ensure_gate: Arc<tokio::sync::Mutex<()>>,
    ensure_generation: Arc<AtomicU64>,
    /// Advances only when the published installed packages change, so a rescan that finds
    /// nothing new leaves every revision derived from them current.
    packages_revision: Arc<AtomicU64>,
    reconciliation_running: Arc<AtomicBool>,
    reconciliation_complete: Arc<AtomicBool>,
    installed_packages_observer: Arc<RwLock<Option<Weak<dyn InstalledPackagesObserver>>>>,
    ollama_hub_resolution: Arc<AtomicBool>,
    /// The readers of the store's files here, and which of them a removal has claimed.
    pub(crate) readers: Arc<crate::store_fs::Readers>,
}

/// The space the model store's downloads may take on its volume, above the
/// volume's reserve. The composition root supplies it from the volume's
/// reserve owner (`magnitude_executor::platform::volume_space`).
pub trait DownloadSpace: Send + Sync {
    /// The bytes the store's downloads may still write to the volume now,
    /// having written `written` bytes there so far, which the reserve tells
    /// from other programs' writes.
    fn available_bytes(&self, written: u64) -> Result<u64, InventoryError>;
}

impl<F, E> DownloadSpace for F
where
    F: Fn(u64) -> Result<u64, E> + Send + Sync,
    E: std::fmt::Display,
{
    fn available_bytes(&self, written: u64) -> Result<u64, InventoryError> {
        self(written).map_err(|error| InventoryError::Internal(error.to_string()))
    }
}

#[cfg(test)]
impl ManagedModelStore {
    /// [`Self::open`] with download space without bound, for tests that
    /// download nothing.
    pub(crate) async fn open_unbounded(config: InventoryConfig) -> Result<Self, InventoryError> {
        Self::open(config, Arc::new(|_| Ok::<_, InventoryError>(u64::MAX))).await
    }
}

pub(crate) trait InstalledPackagesObserver: Send + Sync {
    fn installed_packages_changed(&self, revision: u64);
}

struct ReconciliationLease(Arc<AtomicBool>);

impl Drop for ReconciliationLease {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Clone for ManagedModelStore {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            volume: Arc::clone(&self.volume),
            client: self.client.clone(),
            hub_credential: Arc::clone(&self.hub_credential),
            http: self.http.clone(),
            models: Arc::clone(&self.models),
            operations: Arc::clone(&self.operations),
            download_slots: Arc::clone(&self.download_slots),
            repository_gates: Arc::clone(&self.repository_gates),
            cache: self.cache.clone(),
            local_models: Arc::clone(&self.local_models),
            root_scans: Arc::clone(&self.root_scans),
            installed_packages: Arc::clone(&self.installed_packages),
            model_assessments: Arc::clone(&self.model_assessments),
            legacy_package_aliases: Arc::clone(&self.legacy_package_aliases),
            cache_evidence: Arc::clone(&self.cache_evidence),
            ensure_gate: Arc::clone(&self.ensure_gate),
            ensure_generation: Arc::clone(&self.ensure_generation),
            packages_revision: Arc::clone(&self.packages_revision),
            reconciliation_running: Arc::clone(&self.reconciliation_running),
            reconciliation_complete: Arc::clone(&self.reconciliation_complete),
            installed_packages_observer: Arc::clone(&self.installed_packages_observer),
            ollama_hub_resolution: Arc::clone(&self.ollama_hub_resolution),
            readers: Arc::clone(&self.readers),
        }
    }
}

impl ManagedModelStore {
    /// Returns the per-repository in-process gate (1 permit) keyed by the normalized repository
    /// directory name, pruning entries whose semaphore has no remaining holders.
    pub(crate) fn repository_gate(&self, repository: &str) -> Arc<tokio::sync::Semaphore> {
        let key = hf_repo_dir(repository);
        let mut gates = self
            .repository_gates
            .lock()
            .expect("repository gates mutex is never poisoned");
        gates.retain(|_, weak| weak.strong_count() > 0);
        if let Some(existing) = gates.get(&key).and_then(Weak::upgrade) {
            return existing;
        }
        let gate = Arc::new(tokio::sync::Semaphore::new(1));
        gates.insert(key, Arc::downgrade(&gate));
        gate
    }

    pub(crate) fn set_installed_packages_observer(
        &self,
        observer: Weak<dyn InstalledPackagesObserver>,
    ) -> Result<(), InventoryError> {
        *self.installed_packages_observer.write().map_err(|_| {
            InventoryError::Internal("installed-package observer lock poisoned".to_owned())
        })? = Some(observer);
        self.notify_installed_packages_changed();
        Ok(())
    }

    fn notify_installed_packages_changed(&self) {
        self.pin_headers();
        let observer = self
            .installed_packages_observer
            .read()
            .ok()
            .and_then(|observer| observer.as_ref().and_then(Weak::upgrade));
        if let Some(observer) = observer {
            observer.installed_packages_changed(self.packages_revision.load(Ordering::Acquire));
        }
    }

    pub(crate) fn installed_packages_response(
        &self,
    ) -> Result<InstalledModelPackagesResponse, InventoryError> {
        self.installed_packages
            .read()
            .map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })
            .map(|snapshot| {
                snapshot.response(
                    self.packages_revision.load(Ordering::Acquire),
                    self.reconciliation_complete.load(Ordering::Acquire),
                )
            })
    }

    /// The installed packages catalog models are made of: every occurrence except hidden found
    /// copies (see `hidden_occurrence`).
    pub(crate) fn catalog_packages_response(
        &self,
    ) -> Result<InstalledModelPackagesResponse, InventoryError> {
        self.installed_packages
            .read()
            .map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })
            .map(|snapshot| {
                let mut response = snapshot.response_of(
                    self.packages_revision.load(Ordering::Acquire),
                    self.reconciliation_complete.load(Ordering::Acquire),
                    |record| !self.hidden_occurrence(record),
                );
                for (composed, _, _) in self.composed_catalog_targets(&snapshot) {
                    if !response.packages.iter().any(|installed| installed.package.id == composed.package.id) {
                        response.packages.push(composed);
                    }
                }
                response
            })
    }

    /// Catalog targets composed of a found exact copy of their weights and Magnitude's projector
    /// package (see `catalog_projector_package`): each the target's own package, installed where its
    /// weights are, plus the records of its weights and projector. Hidden copies compose nothing.
    pub(crate) fn composed_catalog_targets(
        &self,
        records: &InstalledPackageSnapshot,
    ) -> Vec<(InstalledModelPackage, InstalledPackageRecord, InstalledPackageRecord)> {
        self.config
            .catalog_models
            .iter()
            .filter_map(|model| {
                let target = catalog_target(model);
                let projector = catalog_projector_package(target)?;
                let visible = |record: &&InstalledPackageRecord| !self.hidden_occurrence(record);
                let weights = records
                    .records
                    .values()
                    .filter(visible)
                    .filter(|record| {
                        record.installed.package.id != target.id
                            && crate::package_service::exact_target_weights(target, &record.installed.package)
                    })
                    .min_by_key(|record| origin_precedence(record.installed.origin))?;
                let stored = records.records.values().find(|record| {
                    record.installed.package.id == projector.id
                        && record.installed.origin == ModelPackageInstallationOrigin::Magnitude
                })?;
                let validation = [&weights.installed.validation, &stored.installed.validation]
                    .into_iter()
                    .find(|validation| !matches!(validation, PackageValidation::Valid))
                    .cloned()
                    .unwrap_or(PackageValidation::Valid);
                Some((
                    InstalledModelPackage {
                        path: weights.installed.path.clone(),
                        package: target.clone(),
                        origin: weights.installed.origin,
                        validation,
                    },
                    weights.clone(),
                    stored.clone(),
                ))
            })
            .collect()
    }

    /// The composed catalog target `package_id` resolved for serving: its found weights' components
    /// and Magnitude's projector.
    pub(crate) fn composed_catalog_target(
        &self,
        package_id: &ModelPackageId,
    ) -> Result<(ModelPackage, ResolvedModel), InventoryError> {
        let snapshot = self
            .installed_packages
            .read()
            .map_err(|_| InventoryError::Internal("installed package snapshot lock poisoned".to_owned()))?
            .clone();
        let (composed, weights, stored) = self
            .composed_catalog_targets(&snapshot)
            .into_iter()
            .find(|(composed, _, _)| composed.package.id == *package_id)
            .ok_or_else(|| InventoryError::NotFound(package_id.0.clone()))?;
        let resolve = |record: &InstalledPackageRecord| {
            crate::service::resolve_components(&self.config.root, &record.model).map_err(|error| {
                match error {
                    InventoryError::Io(_) => InventoryError::NotFound(package_id.0.clone()),
                    other => other,
                }
            })
        };
        let mut components = resolve(&weights)?;
        let weights_path = composed
            .package
            .primary_weights()
            .map(|file| file.path.clone())
            .ok_or_else(|| InventoryError::NotFound(package_id.0.clone()))?;
        for projector in resolve(&stored)? {
            let declared = stored
                .installed
                .package
                .files
                .first()
                .map(|file| file.path.clone())
                .unwrap_or_else(|| projector.path.clone());
            components.push(ResolvedComponent {
                relationship: Some(ComponentRelationship::ProjectorFor {
                    projector: declared,
                    model: weights_path.clone(),
                }),
                ..projector
            });
        }
        Ok((
            composed.package,
            ResolvedModel {
                model: weights.model,
                components,
            },
        ))
    }

    #[must_use]
    pub fn derived_cache(&self) -> &ModelCache {
        &self.cache
    }

    /// Open the store of `config`, whose downloads take the space
    /// `download_space` reports.
    pub fn open(
        config: InventoryConfig,
        download_space: Arc<dyn DownloadSpace>,
    ) -> BoxFuture<'static, Result<Self, InventoryError>> {
        Box::pin(async move {
            config.prepare_roots().await?;
            let client = hub_client(&config, None)?;
            let http = build_metadata_http_client()?;
            let cache = ModelCache::with_header_capacity_and_seed(
                &config.cache_root,
                config.header_cache_capacity,
                config.header_seed.clone(),
            )
            .map_err(io_error)?;
            let legacy_package_aliases = crate::catalog::load_legacy_package_aliases(&config.root);
            let local_models = Arc::new(RwLock::new(Arc::new(config.local_models.clone())));
            let manager = Self {
                volume: Arc::new(crate::download::VolumeWrites::new(download_space)),
                download_slots: Arc::new(tokio::sync::Semaphore::new(config.max_concurrent_downloads)),
                repository_gates: Arc::new(std::sync::Mutex::new(BTreeMap::new())),
                config,
                client,
                hub_credential: Arc::new(RwLock::new(None)),
                http,
                models: Arc::new(RwLock::new(BTreeMap::new())),
                operations: Arc::new(tokio::sync::Mutex::new(BTreeMap::new())),
                cache,
                local_models,
                root_scans: Arc::default(),
                installed_packages: Arc::new(RwLock::new(InstalledPackageSnapshot::default())),
                model_assessments: Arc::new(RwLock::new(BTreeMap::new())),
                legacy_package_aliases: Arc::new(legacy_package_aliases),
                cache_evidence: Arc::new(RwLock::new(BTreeMap::new())),
                ensure_gate: Arc::new(tokio::sync::Mutex::new(())),
                ensure_generation: Arc::new(AtomicU64::new(0)),
                packages_revision: Arc::new(AtomicU64::new(0)),
                reconciliation_running: Arc::new(AtomicBool::new(false)),
                reconciliation_complete: Arc::new(AtomicBool::new(false)),
                installed_packages_observer: Arc::new(RwLock::new(None)),
                ollama_hub_resolution: Arc::new(AtomicBool::new(false)),
                readers: Arc::default(),
            };
            // The release catalog's headers are pinned from the start; the installed packages' once
            // reconciliation finds them.
            manager.pin_headers();
            manager.request_installed_model_reconciliation();
            Ok(manager)
        })
    }

    /// Resolves the Hub files of unresolved `hf.co` Ollama pulls in the background, and rescans the
    /// Ollama locations when any resolved, so their models take their Hub identity.
    fn request_ollama_hub_resolution(&self) {
        if self
            .ollama_hub_resolution
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let store = self.clone();
        magnitude_service_utils::owner::spawn("the Ollama hub's resolution", async move {
            let _lease = ReconciliationLease(Arc::clone(&store.ollama_hub_resolution));
            let roots = store.resolve_ollama_hub_files().await;
            if !roots.is_empty()
                && let Err(error) = store.rescan_model_roots(roots).await
            {
                tracing::warn!(%error, "rescanning Ollama after resolving Hub files failed");
            }
        });
    }

    pub(crate) fn request_installed_model_reconciliation(&self) {
        if self
            .reconciliation_running
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        let reconciliation = self.clone();
        magnitude_service_utils::owner::spawn("the inventory's reconciliation", async move {
            let _lease = ReconciliationLease(Arc::clone(&reconciliation.reconciliation_running));
            while !reconciliation
                .reconciliation_complete
                .load(Ordering::Acquire)
            {
                match reconciliation.ensure_installed_model_inventory().await {
                    Ok(()) => break,
                    Err(error) => {
                        tracing::warn!(
                            %error,
                            retry_delay_ms = BACKGROUND_RECONCILIATION_RETRY_DELAY.as_millis(),
                            "installed-model reconciliation failed; retrying"
                        );
                        tokio::time::sleep(BACKGROUND_RECONCILIATION_RETRY_DELAY).await;
                    }
                }
            }
        });
    }

    pub async fn ensure_model_inventory(&self) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(false, &ScanScope::All).await
    }

    pub(crate) async fn ensure_installed_model_inventory(&self) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(false, &ScanScope::All).await
    }

    /// Reconciles even when another reconciliation completed meanwhile, because the filesystem or
    /// the configuration changed after it started.
    pub(crate) async fn rescan_model_inventory(&self) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(true, &ScanScope::All).await
    }

    /// Rescans only the named locations; every other location keeps its last scan.
    pub(crate) async fn rescan_model_roots(
        &self,
        roots: BTreeSet<PathBuf>,
    ) -> Result<(), InventoryError> {
        self.reconcile_model_inventory(true, &ScanScope::Roots(roots))
            .await
    }

    pub(crate) fn local_models_configuration(
        &self,
    ) -> Result<LocalModelsConfiguration, InventoryError> {
        self.local_models_configuration_snapshot()
            .map(|configuration| (*configuration).clone())
    }

    /// The allocation's identity is the settings revision, visible before reconciliation finishes.
    pub(crate) fn local_models_configuration_snapshot(
        &self,
    ) -> Result<Arc<LocalModelsConfiguration>, InventoryError> {
        self.local_models
            .read()
            .map(|configuration| Arc::clone(&configuration))
            .map_err(|_| {
                InventoryError::Internal("local-models configuration lock poisoned".to_owned())
            })
    }

    /// The configured per-model sampling defaults for `model_id`, or all-default if none are set.
    pub fn sampling_defaults(
        &self,
        model_id: &ModelId,
    ) -> magnitude_service_contracts::models::SamplingParameters {
        self.local_models_configuration_snapshot()
            .ok()
            .and_then(|configuration| {
                configuration
                    .sampling
                    .iter()
                    .find(|attachment| attachment.model_id == *model_id)
                    .map(|attachment| attachment.sampling)
            })
            .unwrap_or_default()
    }

    /// Applies a whole configuration and rescans when it differs from the current one. Applying
    /// the same configuration again does nothing. A configuration whose rescan fails is not
    /// applied, so sending it again rescans again.
    pub(crate) async fn configure_local_models(
        &self,
        configuration: LocalModelsConfiguration,
    ) -> Result<bool, InventoryError> {
        validate_local_models(&configuration)?;
        let configuration = Arc::new(configuration);
        let (previous, roots, inventory_changed) = {
            let mut current = self.local_models.write().map_err(|_| {
                InventoryError::Internal("local-models configuration lock poisoned".to_owned())
            })?;
            if current.as_ref() == configuration.as_ref() {
                return Ok(false);
            }
            let inventory_changed = current.roots != configuration.roots
                || current.added != configuration.added
                || current.hidden != configuration.hidden
                || current.drafters != configuration.drafters
                || current.contexts != configuration.contexts
                || current.vision != configuration.vision;
            let roots = configuration
                .roots
                .iter()
                .filter(|root| !current.roots.contains(root))
                .map(|root| stable_path(&root.path))
                .collect::<BTreeSet<_>>();
            (
                std::mem::replace(&mut *current, Arc::clone(&configuration)),
                roots,
                inventory_changed,
            )
        };
        if inventory_changed
            && let Err(error) = self.rescan_model_roots(roots).await
        {
            let mut current = self.local_models.write().map_err(|_| {
                InventoryError::Internal("local-models configuration lock poisoned".to_owned())
            })?;
            if Arc::ptr_eq(&current, &configuration) {
                // Restoring the prior settings still publishes a new revision.
                *current = Arc::new((*previous).clone());
            }
            return Err(error);
        }
        Ok(inventory_changed)
    }

    async fn reconcile_model_inventory(
        &self,
        force: bool,
        scope: &ScanScope,
    ) -> Result<(), InventoryError> {
        let observed_generation = self.ensure_generation.load(Ordering::Acquire);
        let _guard = self.ensure_gate.lock().await;
        if !force && self.ensure_generation.load(Ordering::Acquire) != observed_generation {
            return Ok(());
        }

        let live_models = self
            .models
            .read()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
            .clone();
        let mut attempt = 0_u8;
        let (discovered, next_evidence, installed_packages) =
            loop {
                let config = self.config.clone();
                let local = self.local_models_configuration()?;
                let cache = self.cache.clone();
                let scan_live_models = live_models.clone();
                let previous = self
                    .root_scans
                    .lock()
                    .map_err(|_| InventoryError::Internal("root scan lock poisoned".to_owned()))?
                    .clone();
                let scan_scope = if attempt == 0 {
                    scope.clone()
                } else {
                    ScanScope::All
                };
                let scan_result = magnitude_service_utils::blocking::run(move || {
                    scan(
                        &config,
                        &local,
                        &cache,
                        &scan_live_models,
                        &ScannedRoots {
                            scope: scan_scope,
                            previous,
                        },
                    )
                })
                .await?;
                *self.root_scans.lock().map_err(|_| {
                    InventoryError::Internal("root scan lock poisoned".to_owned())
                })? = scan_result.root_scans.clone();
                let discovered = scan_result.models;

                let mut next_evidence = BTreeMap::new();

                for model in discovered.values() {
                    if !is_cacheable_model(model)? {
                        continue;
                    }
                    let evidence = CacheEvidence {
                        content_id: model.content_id.0.clone(),
                        observation_key: scan_result
                            .observations
                            .get(&model.id)
                            .cloned()
                            .ok_or_else(|| {
                                InventoryError::Internal(format!(
                                    "ready model {} has no discovery observation",
                                    model.id.0
                                ))
                            })?,
                        metadata_key: scan_result
                            .metadata_keys
                            .get(&model.id)
                            .cloned()
                            .ok_or_else(|| {
                                InventoryError::Internal(format!(
                                    "ready model {} has no metadata evidence",
                                    model.id.0
                                ))
                            })?,
                    };
                    next_evidence.insert(model.id.clone(), evidence);
                }

                let package_manager = self.clone();
                let package_models = discovered.clone();
                let unreadable_directories = scan_result.unreadable_directories;
                let installed_packages = magnitude_service_utils::blocking::run(move || {
                    package_manager
                        .build_installed_package_snapshot(&package_models, unreadable_directories)
                })
                .await?;

                if inventory_snapshot_is_current(
                    &self.config.root,
                    &discovered,
                    &scan_result.observations,
                ) {
                    break (discovered, next_evidence, installed_packages);
                }
                attempt += 1;
                if attempt >= 3 {
                    return Err(InventoryError::ConcurrentMutation(
                        "model artifacts changed during three consecutive inventory attempts"
                            .to_owned(),
                    ));
                }
            };

        persist_inventory_index(
            &self.cache,
            IndexChange::Scanned {
                models: discovered.clone(),
                evidence: next_evidence.clone(),
            },
        )
        .await;
        *self
            .models
            .write()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))? =
            discovered;
        *self
            .cache_evidence
            .write()
            .map_err(|_| InventoryError::Internal("inventory cache lock poisoned".to_owned()))? =
            next_evidence;
        let installed_packages_changed = {
            let mut current = self.installed_packages.write().map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })?;
            let changed = *current != installed_packages;
            *current = installed_packages;
            changed
        };
        self.ensure_generation.fetch_add(1, Ordering::AcqRel);
        self.request_ollama_hub_resolution();
        let became_authoritative = !self.reconciliation_complete.swap(true, Ordering::AcqRel);
        if installed_packages_changed {
            self.pin_headers();
        }
        if !(installed_packages_changed || became_authoritative) {
            return Ok(());
        }
        let revision = self.packages_revision.fetch_add(1, Ordering::AcqRel) + 1;
        if let Some(observer) = self
            .installed_packages_observer
            .read()
            .ok()
            .and_then(|observer| observer.as_ref().and_then(Weak::upgrade))
        {
            observer.installed_packages_changed(revision);
        }
        Ok(())
    }

    /// Who a saved read of a gated or private repository's files belongs to: the anonymous caller, or
    /// the credential that read them. Public repositories share one scope (empty), so their reads are
    /// cached for everyone; a restricted repository's reads are served again only to the same
    /// credential, so signing out (or into another account) never shows files it can no longer read.
    pub(crate) fn restricted_access_scope(&self, restricted: bool) -> String {
        if !restricted {
            return String::new();
        }
        self.hub_token().map_or_else(
            || ":anonymous".to_owned(),
            |token| {
                use sha2::{Digest, Sha256};
                format!(":credential-{:x}", Sha256::digest(token.as_bytes()))
            },
        )
    }

    /// The Hugging Face token presented on Hub requests, when one is configured.
    #[must_use]
    pub fn hub_token(&self) -> Option<String> {
        self.hub_credential().map(|credential| credential.token)
    }

    pub(crate) fn hub_credential(&self) -> Option<HubCredential> {
        self.hub_credential
            .read()
            .ok()
            .and_then(|credential| credential.clone())
    }

    /// Replaces the Hugging Face token presented on every later Hub request; `None` makes them
    /// anonymous. Every clone of this store shares the credential.
    pub fn configure_hub_credential(&self, token: Option<String>) -> Result<(), InventoryError> {
        let credential = match token {
            Some(token) => {
                let token = token.trim().to_owned();
                if token.is_empty() {
                    return Err(InventoryError::InvalidRequest(
                        "a Hugging Face token must not be empty".to_owned(),
                    ));
                }
                Some(HubCredential {
                    client: hub_client(&self.config, Some(token.clone()))?,
                    token,
                })
            }
            None => None,
        };
        *self
            .hub_credential
            .write()
            .map_err(|_| InventoryError::Internal("Hub credential lock poisoned".to_owned()))? =
            credential;
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.config.root
    }

    /// The paths the store serves, which exist once it is open: the volumes of its own root,
    /// which downloads write, and of the derived cache. Discovery serves them.
    pub fn served_paths(&self) -> Vec<PathBuf> {
        vec![self.config.root.clone(), self.config.cache_root.clone()]
    }

    /// Ensure the model currently selected by the process has an inventory
    /// identity, even when its file is outside configured discovery roots.
    pub async fn register_active_model(
        &self,
        path: &Path,
        display_name: Option<&str>,
    ) -> Result<InventoryEntryId, InventoryError> {
        let canonical = path.canonicalize().map_err(io_error)?;
        if !canonical.is_file() {
            return Err(InventoryError::InvalidRequest(format!(
                "active model is not a regular file: {}",
                path.display()
            )));
        }
        let existing = self
            .models
            .read()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
            .values()
            .find(|model| model_primary_path(&self.config.root, model).as_ref() == Some(&canonical))
            .map(|model| model.id.clone());
        if let Some(id) = existing {
            return Ok(id);
        }

        let metadata = canonical.metadata().map_err(io_error)?;
        let component = ModelComponent {
            path: canonical.file_name().map(PathBuf::from).ok_or_else(|| {
                InventoryError::InvalidRequest("active model has no filename".to_owned())
            })?,
            role: ComponentRole::Weights,
            size_bytes: metadata.len(),
            content: ContentIdentity::FileIdentity {
                value: file_identity(&canonical, &metadata),
            },
            shard_index: None,
            relationship: None,
        };
        let content = content_id(std::slice::from_ref(&component));
        let id = inventory_entry_id("active-file", &canonical, &content);
        let timestamp = now();
        let mut model = build_model(
            id.clone(),
            content,
            timestamp,
            timestamp,
            ModelSource::Local {
                declared_by: LocalDeclaration::ActiveProcess,
            },
            ModelLocation::File {
                path: canonical.clone(),
                component,
                integrity: Integrity::Unverified {
                    reason: "active_process".to_owned(),
                },
            },
            &canonical,
            false,
            &self.cache,
        )?;
        if let Some(name) = display_name {
            model.name = name.to_owned();
        }
        self.complete_and_publish_model(model).await?;
        Ok(id)
    }

    /// Reconcile the inventory state for a single managed Hugging Face snapshot after a download
    /// publishes files into it, using the same per-snapshot discovery and grouping logic as full
    /// managed scans.
    ///
    /// Replaces only `planned_model_id` and terminal (`Available`, `InvalidArtifact`,
    /// `IncompatibleArtifact`) `MagnitudeCache` entries belonging to `(repository, commit)`,
    /// preserving all other repositories, snapshots, external roots, and unrelated concurrent
    /// `Downloading` / `Interrupted` entries.
    pub(crate) async fn reconcile_managed_snapshot(
        &self,
        repository: &str,
        commit: &str,
        planned_model_id: &InventoryEntryId,
        fallback: InventoryModel,
    ) -> Result<InventoryModel, InventoryError> {
        let _guard = self.ensure_gate.lock().await;
        let config = self.config.clone();
        let local = self.local_models_configuration()?;
        let cache = self.cache.clone();
        let live_models = self
            .models
            .read()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
            .clone();
        let repository_owned = repository.to_owned();
        let commit_owned = commit.to_owned();

        let (reconciled_models, observations, metadata_keys) =
            magnitude_service_utils::blocking::run(move || {
                let declared = DeclaredProjectors::new(&local, &config.catalog_models);
                let repository_root = config.root.join("hub").join(hf_repo_dir(&repository_owned));
                let snapshot = repository_root.join("snapshots").join(&commit_owned);
                let mut discovered = Vec::new();
                scan_managed_snapshot(
                    &config,
                    &repository_owned,
                    &repository_root,
                    &snapshot,
                    &commit_owned,
                    &declared,
                    &cache,
                    &mut discovered,
                )?;
                let removed = crate::store_fs::committed_entries(
                    &crate::store_fs::model_store(&config.root)?,
                )?;
                if !removed.is_empty() {
                    discovered.retain(|candidate| !removed_by(&removed, candidate));
                }
                enrich_discovered_candidates(&config, &cache, &live_models, discovered)
            })
            .await?;

        let mut published = Vec::with_capacity(reconciled_models.len());
        let mut reconciled_evidence = BTreeMap::new();
        for model in reconciled_models.values() {
            let evidence = if is_cacheable_model(model)? {
                let evidence = CacheEvidence {
                    content_id: model.content_id.0.clone(),
                    observation_key: observations
                        .get(&model.id)
                        .cloned()
                        .ok_or_else(|| {
                            InventoryError::Internal(format!(
                                "ready model {} has no discovery observation",
                                model.id.0
                            ))
                        })?,
                    metadata_key: metadata_keys
                        .get(&model.id)
                        .cloned()
                        .ok_or_else(|| {
                            InventoryError::Internal(format!(
                                "ready model {} has no metadata evidence",
                                model.id.0
                            ))
                        })?,
                };
                reconciled_evidence.insert(model.id.clone(), evidence.clone());
                Some(evidence)
            } else {
                None
            };
            published.push((model.clone(), evidence));
        }

        let (removed, installed) = {
            let mut snapshot_models = self
                .models
                .read()
                .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
                .clone();
            let mut removed = snapshot_models
                .iter()
                .filter(|(id, model)| {
                    (*id == planned_model_id
                        || is_terminal_managed_snapshot_entry(model, repository, commit))
                        && !reconciled_models.contains_key(*id)
                })
                .map(|(id, _)| id.clone())
                .collect::<Vec<_>>();
            if !reconciled_models.contains_key(planned_model_id)
                && !removed.contains(planned_model_id)
            {
                removed.push(planned_model_id.clone());
            }
            for id in &removed {
                snapshot_models.remove(id);
            }
            for (id, model) in &reconciled_models {
                snapshot_models.insert(id.clone(), model.clone());
            }
            let unreadable_directories = self
                .installed_packages
                .read()
                .map_err(|_| {
                    InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
                })?
                .unreadable_directories
                .clone();
            let package_manager = self.clone();
            let installed = magnitude_service_utils::blocking::run(move || {
                package_manager
                    .build_installed_package_snapshot(&snapshot_models, unreadable_directories)
            })
            .await?;
            (removed, installed)
        };

        persist_inventory_index(
            &self.cache,
            IndexChange::SnapshotReconciled {
                removed: removed.clone(),
                published,
            },
        )
        .await;

        {
            let mut models = self
                .models
                .write()
                .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?;
            for id in &removed {
                if id == planned_model_id
                    || models.get(id).is_some_and(|model| {
                        is_terminal_managed_snapshot_entry(model, repository, commit)
                    })
                {
                    models.remove(id);
                }
            }
            for (id, model) in &reconciled_models {
                models.insert(id.clone(), model.clone());
            }
        }
        {
            let mut cache = self.cache_evidence.write().map_err(|_| {
                InventoryError::Internal("inventory cache lock poisoned".to_owned())
            })?;
            for id in &removed {
                cache.remove(id);
            }
            for id in reconciled_models.keys() {
                if let Some(evidence) = reconciled_evidence.get(id) {
                    cache.insert(id.clone(), evidence.clone());
                } else {
                    cache.remove(id);
                }
            }
        }
        *self.installed_packages.write().map_err(|_| {
            InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
        })? = installed;
        self.ensure_generation.fetch_add(1, Ordering::AcqRel);
        self.packages_revision.fetch_add(1, Ordering::Release);
        self.notify_installed_packages_changed();

        let ready = reconciled_models
            .get(planned_model_id)
            .cloned()
            .or_else(|| {
                let expected = fallback.location.components();
                reconciled_models
                    .values()
                    .find(|model| {
                        let actual = model.location.components();
                        !expected.is_empty()
                            && expected.iter().all(|wanted| {
                                actual.iter().any(|present| {
                                    present.path == wanted.path
                                        && present.content == wanted.content
                                })
                            })
                    })
                    .cloned()
            })
            .unwrap_or(fallback);
        Ok(ready)
    }

    pub(crate) async fn complete_and_publish_model(
        &self,
        model: InventoryModel,
    ) -> Result<InventoryModel, InventoryError> {
        let _guard = self.ensure_gate.lock().await;
        let evidence = is_cacheable_model(&model)?
            .then(|| {
                Ok::<_, InventoryError>(CacheEvidence {
                    content_id: model.content_id.0.clone(),
                    observation_key: model_observation_key(&self.config.root, &model)?,
                    metadata_key: model_metadata_evidence_for_model(&model)?,
                })
            })
            .transpose()?;
        let installed = {
            let mut snapshot_models = self
                .models
                .read()
                .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
                .clone();
            snapshot_models.insert(model.id.clone(), model.clone());
            let unreadable_directories = self
                .installed_packages
                .read()
                .map_err(|_| {
                    InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
                })?
                .unreadable_directories
                .clone();
            self.build_installed_package_snapshot(&snapshot_models, unreadable_directories)?
        };
        persist_inventory_index(
            &self.cache,
            IndexChange::Published {
                model: model.clone(),
                evidence: evidence.clone(),
            },
        )
        .await;
        self.models
            .write()
            .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?
            .insert(model.id.clone(), model.clone());
        {
            let mut cache = self.cache_evidence.write().map_err(|_| {
                InventoryError::Internal("inventory cache lock poisoned".to_owned())
            })?;
            if let Some(evidence) = evidence {
                cache.insert(model.id.clone(), evidence);
            } else {
                cache.remove(&model.id);
            }
        }
        *self.installed_packages.write().map_err(|_| {
            InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
        })? = installed;
        self.ensure_generation.fetch_add(1, Ordering::Release);
        self.packages_revision.fetch_add(1, Ordering::Release);
        self.notify_installed_packages_changed();
        Ok(model)
    }

    /// Let the models `ids` go from the inventory, in one step.
    pub(crate) async fn remove_published_models(
        &self,
        ids: &[InventoryEntryId],
    ) -> Result<(), InventoryError> {
        let _guard = self.ensure_gate.lock().await;
        for id in ids {
            persist_inventory_index(&self.cache, IndexChange::Removed(id.clone())).await;
        }
        {
            let mut models = self
                .models
                .write()
                .map_err(|_| InventoryError::Internal("inventory lock poisoned".to_owned()))?;
            for id in ids {
                models.remove(id);
            }
        }
        {
            let mut cache = self.cache_evidence.write().map_err(|_| {
                InventoryError::Internal("inventory cache lock poisoned".to_owned())
            })?;
            for id in ids {
                cache.remove(id);
            }
        }
        {
            let mut installed = self.installed_packages.write().map_err(|_| {
                InventoryError::Internal("installed package snapshot lock poisoned".to_owned())
            })?;
            for id in ids {
                installed.records.remove(id);
            }
        }
        self.ensure_generation.fetch_add(1, Ordering::Release);
        self.packages_revision.fetch_add(1, Ordering::Release);
        self.notify_installed_packages_changed();
        Ok(())
    }
}

fn is_cacheable_model(model: &InventoryModel) -> Result<bool, InventoryError> {
    match (&model.availability, &model.properties) {
        (ModelAvailability::Available { .. }, InventoryProperties::Inspected { .. }) => Ok(true),
        (ModelAvailability::InvalidArtifact { .. }, InventoryProperties::Unavailable { .. }) => {
            Ok(true)
        }
        (
            ModelAvailability::IncompatibleArtifact { .. },
            InventoryProperties::Unavailable { .. },
        ) => Ok(true),
        (ModelAvailability::Available { .. }, _) => Err(InventoryError::Internal(format!(
            "ready model {} has incomplete properties",
            model.id.0
        ))),
        (
            ModelAvailability::InvalidArtifact { .. }
            | ModelAvailability::IncompatibleArtifact { .. },
            _,
        ) => Err(InventoryError::Internal(format!(
            "unavailable model {} has inconsistent properties",
            model.id.0
        ))),
        _ => Ok(false),
    }
}

fn inventory_snapshot_is_current(
    root: &Path,
    models: &BTreeMap<InventoryEntryId, InventoryModel>,
    observations: &BTreeMap<InventoryEntryId, String>,
) -> bool {
    models
        .values()
        .filter(|model| {
            matches!(
                model.availability,
                ModelAvailability::Available { .. }
                    | ModelAvailability::InvalidArtifact { .. }
                    | ModelAvailability::IncompatibleArtifact { .. }
            )
        })
        .all(|model| {
            observations.get(&model.id).is_some_and(|observed| {
                model_observation_key(root, model).is_ok_and(|current| current == *observed)
            })
        })
}

fn load_inventory_index(cache: &ModelCache) -> HydratedInventory {
    decode_inventory_index(cache.read_inventory())
}

/// The models and evidence of the inventory index `index`, each entry that decodes, none where
/// there is no index.
fn decode_inventory_index(
    index: Option<serde_json::Map<String, serde_json::Value>>,
) -> HydratedInventory {
    let Some(mut index) = index else {
        return (BTreeMap::new(), BTreeMap::new());
    };
    let raw_models = recover_map::<InventoryModel>(index.remove("models"), MAX_SCAN_ENTRIES);
    let raw_evidence = recover_map::<CacheEvidence>(index.remove("evidence"), MAX_SCAN_ENTRIES);
    let mut models = BTreeMap::new();
    for (raw_id, model) in raw_models {
        let Ok(id) = InventoryEntryId::parse(raw_id) else {
            continue;
        };
        if model.id != id {
            continue;
        }
        models.insert(id, model);
    }
    let mut evidence = BTreeMap::new();
    for (raw_id, entry) in raw_evidence {
        let Ok(id) = InventoryEntryId::parse(raw_id) else {
            continue;
        };
        if !models.contains_key(&id) {
            continue;
        }
        evidence.insert(id, entry);
    }
    (models, evidence)
}

/// Apply `change` to the inventory index as it is on disk, its record's lock held from the read
/// to the write, so what another process published or removed meanwhile is kept: a model
/// published or removed changes its own entry alone. A scan replaces the whole index, as it is
/// the index derived again from every model on disk; a model another process published after the
/// scan read the disk is then inspected again by the next scan, never served from evidence that
/// does not hold. It runs on the blocking pool, as another process may hold the lock.
async fn persist_inventory_index(cache: &ModelCache, change: IndexChange) {
    let cache = cache.clone();
    magnitude_service_utils::blocking::run(move || {
        cache.update_inventory(|held| {
            let (models, evidence) = match change {
                IndexChange::Scanned { models, evidence } => (models, evidence),
                IndexChange::Published {
                    model,
                    evidence: published,
                } => {
                    let (mut models, mut evidence) = decode_inventory_index(held);
                    match published {
                        Some(published) => {
                            evidence.insert(model.id.clone(), published);
                        }
                        None => {
                            evidence.remove(&model.id);
                        }
                    }
                    models.insert(model.id.clone(), model);
                    (models, evidence)
                }
                IndexChange::SnapshotReconciled { removed, published } => {
                    let (mut models, mut evidence) = decode_inventory_index(held);
                    for id in removed {
                        models.remove(&id);
                        evidence.remove(&id);
                    }
                    for (model, entry_evidence) in published {
                        match entry_evidence {
                            Some(entry_evidence) => {
                                evidence.insert(model.id.clone(), entry_evidence);
                            }
                            None => {
                                evidence.remove(&model.id);
                            }
                        }
                        models.insert(model.id.clone(), model);
                    }
                    (models, evidence)
                }
                IndexChange::Removed(id) => {
                    let (mut models, mut evidence) = decode_inventory_index(held);
                    models.remove(&id);
                    evidence.remove(&id);
                    (models, evidence)
                }
            };
            InventoryCache { models, evidence }
        });
    })
    .await;
}

fn model_primary_path(root: &Path, model: &InventoryModel) -> Option<PathBuf> {
    let component = primary_weight_component(model.location.components())?;
    let path = match (&model.location, &model.source) {
        (
            ModelLocation::MagnitudeCache { .. },
            ModelSource::HuggingFace {
                repository, commit, ..
            },
        ) => root
            .join("hub")
            .join(hf_repo_dir(repository))
            .join("snapshots")
            .join(commit)
            .join(&component.path),
        (ModelLocation::HuggingFaceCache { cache_root, .. }, _) => cache_root.join(&component.path),
        (ModelLocation::Directory { root, .. } | ModelLocation::External { root, .. }, _) => {
            root.join(&component.path)
        }
        (ModelLocation::File { path, .. }, _) => path.clone(),
        _ => return None,
    };
    path.canonicalize().ok()
}

fn validate_config(config: &InventoryConfig) -> Result<(), InventoryError> {
    if !config.root.is_absolute() {
        return Err(InventoryError::InvalidRequest(
            "model store root must be absolute".to_owned(),
        ));
    }
    if !config.cache_root.is_absolute() {
        return Err(InventoryError::InvalidRequest(
            "cache root must be absolute".to_owned(),
        ));
    }
    if config.max_concurrent_downloads == 0 {
        return Err(InventoryError::InvalidRequest(
            "max_concurrent_downloads must be positive".to_owned(),
        ));
    }
    validate_local_models(&config.local_models)
}

fn validate_local_models(configuration: &LocalModelsConfiguration) -> Result<(), InventoryError> {
    for root in &configuration.roots {
        if !root.path.is_absolute() {
            return Err(InventoryError::InvalidRequest(format!(
                "model location must be absolute: {}",
                root.path.display()
            )));
        }
    }
    for attachment in &configuration.contexts {
        if let magnitude_service_contracts::models::ContextChoice::Fixed { tokens: 0 } =
            attachment.context
        {
            return Err(InventoryError::InvalidRequest(format!(
                "context length for {} must be positive",
                attachment.model_id
            )));
        }
    }
    for attachment in &configuration.sampling {
        if let Err(reason) = attachment.sampling.validate() {
            return Err(InventoryError::InvalidRequest(format!(
                "invalid sampling defaults for {}: {reason}",
                attachment.model_id
            )));
        }
    }
    Ok(())
}

struct InventoryScan {
    models: BTreeMap<InventoryEntryId, InventoryModel>,
    observations: BTreeMap<InventoryEntryId, String>,
    metadata_keys: BTreeMap<InventoryEntryId, String>,
    root_scans: RootScans,
    unreadable_directories: BTreeSet<UnreadableDirectory>,
}

/// Which locations a reconciliation scans. `Roots` names canonical location paths.
#[derive(Debug, Clone)]
pub(crate) enum ScanScope {
    All,
    Roots(BTreeSet<PathBuf>),
}

/// The last scan of each location, by kind and canonical path, reused for locations outside a
/// reconciliation's scope.
type RootScans = BTreeMap<(ModelRootKind, PathBuf), LocationScan>;

/// Directories a scan could not read, each with why.
pub(crate) type UnreadableDirectories = BTreeMap<PathBuf, String>;

/// What scanning one location found: its candidates, and the directories inside it that could not
/// be read, which the scan skipped.
#[derive(Debug, Clone, Default)]
pub(crate) struct LocationScan {
    pub(crate) candidates: Vec<DiscoveryCandidate>,
    pub(crate) unreadable: UnreadableDirectories,
}

struct ScannedRoots {
    scope: ScanScope,
    previous: RootScans,
}

impl ScannedRoots {
    /// The previous scan of a location outside the scope, while all its files are still there.
    fn reusable(
        &self,
        key: &(ModelRootKind, PathBuf),
        inventory_root: &Path,
    ) -> Option<&LocationScan> {
        let in_scope = match &self.scope {
            ScanScope::All => true,
            ScanScope::Roots(roots) => roots.contains(&key.1),
        };
        if in_scope {
            return None;
        }
        self.previous.get(key).filter(|scan| {
            scan.candidates
                .iter()
                .all(|DiscoveryCandidate::Artifact(candidate)| {
                    artifact_observation_key(inventory_root, &candidate.source, &candidate.location)
                        .is_ok()
                })
        })
    }
}

fn scan(
    config: &InventoryConfig,
    local: &LocalModelsConfiguration,
    cache: &ModelCache,
    live_models: &BTreeMap<InventoryEntryId, InventoryModel>,
    scanned: &ScannedRoots,
) -> Result<InventoryScan, InventoryError> {
    let declared = DeclaredProjectors::new(local, &config.catalog_models);
    let mut discovered = Vec::new();
    scan_managed(config, &declared, cache, &mut discovered)?;

    // Roots scan in precedence order, so the first occurrence of a path is the preferred one. A
    // root that cannot be read is skipped for this reconciliation rather than hiding every other
    // location's models; a directory inside a root that cannot be read is skipped and reported,
    // rather than hiding the rest of its root. Each root is keyed by its path resolved once, so
    // a link changed during the scan never splits one root's keys.
    let managed_hub = stable_path(&config.root.join("hub"));
    let mut distinct = BTreeSet::new();
    let mut roots = local
        .roots
        .iter()
        .filter(|root| root.enabled)
        .map(|root| ((root.kind, stable_path(&root.path)), root.clone()))
        .collect::<Vec<_>>();
    roots.sort_by_key(|((kind, _), _)| *kind);
    roots.retain(|((_, resolved), _)| *resolved != managed_hub && distinct.insert(resolved.clone()));
    let mut root_scans = RootScans::new();
    let mut stale_roots = Vec::new();
    for (key, root) in &roots {
        match scanned.reusable(key, &config.root) {
            Some(scan) => {
                root_scans.insert(key.clone(), scan.clone());
            }
            None => stale_roots.push((key.clone(), root.clone())),
        }
    }
    let concurrency = config.scan_threads.get().min(8);
    for roots in stale_roots.chunks(concurrency) {
        let root_results = std::thread::scope(|scope| {
            roots
                .iter()
                .map(|(_, root)| {
                    let declared = &declared;
                    seismic_threads::spawn_scoped(scope, "inventory-scan", move || {
                        crate::local_roots::scan_root(
                            root,
                            declared,
                            cache,
                            &config.architectures,
                        )
                    }).expect("invariant violated: the host starts a thread")
                })
                .collect::<Vec<_>>()
                .into_iter()
                .zip(roots)
                .map(|(handle, (_, root))| {
                    let result = handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    result.unwrap_or_else(|error| {
                        tracing::warn!(
                            root = %root.path.display(),
                            kind = ?root.kind,
                            %error,
                            "model location could not be scanned"
                        );
                        LocationScan::default()
                    })
                })
                .collect::<Vec<_>>()
        });
        for ((key, _), scan) in roots.iter().zip(root_results) {
            root_scans.insert(key.clone(), scan);
        }
    }
    let mut unreadable_directories = BTreeSet::new();
    for (key, root) in &roots {
        if let Some(scan) = root_scans.get(key) {
            discovered.extend(scan.candidates.iter().cloned());
            unreadable_directories.extend(scan.unreadable.iter().map(|(path, detail)| {
                UnreadableDirectory::of(root, path.clone(), detail.clone())
            }));
        }
    }
    crate::local_roots::scan_attached_drafters(local, &mut discovered);
    let (models, observations, metadata_keys) =
        enrich_discovered_candidates(config, cache, live_models, discovered)?;
    Ok(InventoryScan {
        models,
        observations,
        metadata_keys,
        root_scans,
        unreadable_directories,
    })
}

fn is_terminal_managed_snapshot_entry(
    model: &InventoryModel,
    repository: &str,
    commit: &str,
) -> bool {
    matches!(
        model.availability,
        ModelAvailability::Available { .. }
            | ModelAvailability::InvalidArtifact { .. }
            | ModelAvailability::IncompatibleArtifact { .. }
    ) && matches!(model.location, ModelLocation::MagnitudeCache { .. })
        && matches!(
            &model.source,
            ModelSource::HuggingFace {
                repository: entry_repo,
                commit: entry_commit,
                ..
            } if entry_repo.eq_ignore_ascii_case(repository) && entry_commit == commit
        )
}

#[allow(clippy::type_complexity)]
fn enrich_discovered_candidates(
    config: &InventoryConfig,
    cache: &ModelCache,
    live_models: &BTreeMap<InventoryEntryId, InventoryModel>,
    discovered: Vec<DiscoveryCandidate>,
) -> Result<
    (
        BTreeMap<InventoryEntryId, InventoryModel>,
        BTreeMap<InventoryEntryId, String>,
        BTreeMap<InventoryEntryId, String>,
    ),
    InventoryError,
> {
    let (mut cached_models, cached_evidence) = load_inventory_index(cache);
    // The durable entry controls cache validity. Overlay only transient runtime state for an entry
    // that independently survived durable schema validation.
    for (id, durable) in &mut cached_models {
        if let Some(live) = live_models
            .get(id)
            .filter(|live| live.content_id == durable.content_id)
        {
            *durable = live.clone();
        }
    }

    // Earlier external sources have higher precedence for the same canonical path. Catalog-derived
    // packages retain distinct identities when they intentionally share a primary weights file.
    let mut seen_paths = BTreeSet::new();
    let mut models = BTreeMap::new();
    let mut observations = BTreeMap::new();
    let mut metadata_keys = BTreeMap::new();
    let mut stale = Vec::new();
    for candidate in discovered {
        let canonical = stable_path(candidate.primary_path());
        let path_is_distinct = match &candidate {
            DiscoveryCandidate::Artifact(candidate) => {
                if matches!(candidate.location, ModelLocation::MagnitudeCache { .. }) {
                    // Catalog packages can intentionally share a primary weights file. They remain
                    // distinct by complete package content while claiming the path against later
                    // external-cache discovery.
                    seen_paths.insert(canonical);
                    true
                } else {
                    seen_paths.insert(canonical)
                }
            }
        };
        if path_is_distinct {
            match candidate {
                DiscoveryCandidate::Artifact(candidate) => {
                    let observation_key = artifact_observation_key(
                        &config.root,
                        &candidate.source,
                        &candidate.location,
                    )?;
                    let metadata_key = model_metadata_evidence(
                        &candidate.content_id,
                        candidate
                            .primary
                            .file_name()
                            .and_then(|value| value.to_str())
                            .unwrap_or("local model"),
                    )?;
                    observations.insert(candidate.id.clone(), observation_key.clone());
                    metadata_keys.insert(candidate.id.clone(), metadata_key.clone());
                    if let Some(model) = reuse_metadata(
                        &candidate,
                        &observation_key,
                        &metadata_key,
                        &cached_models,
                        &cached_evidence,
                    ) {
                        models.insert(model.id.clone(), model);
                    } else {
                        stale.push(candidate);
                    }
                }
            }
        }
    }

    // Enrichment is bounded across candidates, rather than being serialized by directory.
    let concurrency = config.scan_threads.get().min(8);
    for candidates in stale.chunks(concurrency) {
        let enriched = std::thread::scope(|scope| {
            candidates
                .iter()
                .map(|candidate| {
                    seismic_threads::spawn_scoped(scope, "inventory-enrich", move || {
                        enrich_candidate(candidate, cache)
                    })
                    .expect("invariant violated: the host starts a thread")
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
                .collect::<Result<Vec<_>, InventoryError>>()
        })?;
        for model in enriched {
            models.insert(model.id.clone(), model);
        }
    }
    Ok((models, observations, metadata_keys))
}

#[allow(clippy::too_many_arguments)]
fn scan_managed_snapshot(
    config: &InventoryConfig,
    repository: &str,
    repository_root: &Path,
    snapshot: &Path,
    commit: &str,
    declared: &DeclaredProjectors,
    cache: &ModelCache,
    output: &mut Vec<DiscoveryCandidate>,
) -> Result<(), InventoryError> {
    if !snapshot.is_dir() {
        return Ok(());
    }
    append_discovered_groups(
        repository,
        repository_root,
        snapshot,
        commit,
        &declared.for_snapshot(repository, commit, snapshot),
        cache,
        &config.architectures,
        output,
    )?;
    for package in config.catalog_models.iter().flat_map(|model| {
        let target = catalog_target(model);
        let draft = match &model.configuration.bundle {
            ServableModelBundle::SpeculativeDecoding {
                draft_source:
                    magnitude_service_contracts::models::SpeculativeDraftSource::Separate { draft },
                ..
            } => Some(draft.clone()),
            _ => None,
        };
        std::iter::once(target.clone())
            .chain(draft)
            .chain(catalog_projector_package(target))
    }) {
        let ModelPackageSource::HuggingFace {
            repository: package_repository,
            revision,
        } = &package.source
        else {
            continue;
        };
        if !package_repository.eq_ignore_ascii_case(repository) {
            continue;
        }
        let components = components_for_catalog_package(&package)?;
        if !catalog_components_present(snapshot, repository_root, &components) {
            continue;
        }
        let primary = match package_primary_path(snapshot, &components) {
            Some(path) => path,
            None => continue,
        };
        let content = content_id(&components);
        let id = inventory_entry_id("magnitude-cache", snapshot, &content);
        let timestamp = modified_seconds(snapshot).unwrap_or_else(now);
        output.push(DiscoveryCandidate::Artifact(Box::new(ArtifactCandidate {
            id,
            content_id: content,
            created: timestamp,
            ready_at: timestamp,
            source: ModelSource::HuggingFace {
                repository: package_repository.clone(),
                requested_revision: revision.clone(),
                commit: commit.to_owned(),
                metadata: None,
            },
            location: ModelLocation::MagnitudeCache {
                total_bytes: components
                    .iter()
                    .map(|item| item.size_bytes)
                    .fold(0_u64, u64::saturating_add),
                components,
                integrity: Integrity::Verified {
                    method: "catalog_content_identity".to_owned(),
                },
            },
            primary,
            deletable: true,
            unsupported_format: None,
        })));
    }
    Ok(())
}

fn scan_managed(
    config: &InventoryConfig,
    declared: &DeclaredProjectors,
    cache: &ModelCache,
    output: &mut Vec<DiscoveryCandidate>,
) -> Result<(), InventoryError> {
    #[cfg(test)]
    tests::failing_scan(&config.root)?;
    let managed = config.root.join("hub");
    if !managed.is_dir() {
        return Ok(());
    }
    // A committed removal's models are gone, whatever of their files is left on disk.
    let removed = crate::store_fs::committed_entries(&crate::store_fs::model_store(&config.root)?)?;
    let found = output.len();
    let mut count = 0;
    for repo_entry in read_dir_sorted(&managed)? {
        let repo_name = repo_entry.file_name().to_string_lossy().into_owned();
        let Some(repository) = parse_hf_repo_dir(&repo_name) else {
            continue;
        };
        let repository_root = repo_entry.path();
        let snapshots = read_dir_sorted(&repository_root.join("snapshots"))?;
        for snapshot_entry in snapshots {
            let snapshot_kind = snapshot_entry.file_type().map_err(io_error)?;
            // A snapshot being staged, or set aside, is the store's temporary
            // (`seismic_io::Store::stage`), never a commit.
            if !snapshot_kind.is_dir()
                || snapshot_kind.is_symlink()
                || snapshot_entry.file_name().to_string_lossy().starts_with('.')
            {
                continue;
            }
            count += 1;
            if count > MAX_SCAN_ENTRIES {
                return Err(InventoryError::Io(
                    "managed model scan exceeded entry bound".to_owned(),
                ));
            }
            let snapshot = snapshot_entry.path();
            let commit = snapshot_entry.file_name().to_string_lossy().into_owned();
            scan_managed_snapshot(
                config,
                &repository,
                &repository_root,
                &snapshot,
                &commit,
                declared,
                cache,
                output,
            )?;
        }
    }
    if !removed.is_empty() {
        let mut scanned = output.split_off(found);
        scanned.retain(|candidate| !removed_by(&removed, candidate));
        output.append(&mut scanned);
    }
    Ok(())
}

/// Whether a committed removal named one of `candidate`'s snapshot entries ([`scan_managed`]).
fn removed_by(removed: &BTreeSet<PathBuf>, candidate: &DiscoveryCandidate) -> bool {
    let DiscoveryCandidate::Artifact(candidate) = candidate;
    let (ModelLocation::MagnitudeCache { components, .. }, ModelSource::HuggingFace { repository, commit, .. }) =
        (&candidate.location, &candidate.source)
    else {
        return false;
    };
    components
        .iter()
        .any(|component| removed.contains(&crate::store_fs::snapshot_entry(repository, commit, &component.path)))
}

pub(crate) fn components_for_catalog_package(
    package: &ModelPackage,
) -> Result<Vec<ModelComponent>, InventoryError> {
    let paths = package
        .files
        .iter()
        .map(|file| (file.id.clone(), file.path.clone()))
        .collect::<BTreeMap<_, _>>();
    package
        .files
        .iter()
        .map(|file| {
            let shard_index = package.relationships.iter().find_map(|relationship| {
                if let ModelFileRelationship::Shard { file_id, index, .. } = relationship
                    && file_id == &file.id
                {
                    Some(*index)
                } else {
                    None
                }
            });
            let relationship =
                package
                    .relationships
                    .iter()
                    .find_map(|relationship| match relationship {
                        ModelFileRelationship::ProjectorFor {
                            projector_file_id,
                            weights_file_id,
                        } if projector_file_id == &file.id => Some(
                            magnitude_service_contracts::ComponentRelationship::ProjectorFor {
                                projector: paths.get(projector_file_id)?.clone(),
                                model: paths.get(weights_file_id)?.clone(),
                            },
                        ),
                        ModelFileRelationship::MtpFor {
                            mtp_file_id,
                            weights_file_id,
                        } if mtp_file_id == &file.id => {
                            Some(magnitude_service_contracts::ComponentRelationship::MtpFor {
                                mtp: paths.get(mtp_file_id)?.clone(),
                                model: paths.get(weights_file_id)?.clone(),
                            })
                        }
                        ModelFileRelationship::DraftFor {
                            draft_file_id,
                            weights_file_id,
                            method,
                        } if draft_file_id == &file.id => Some(
                            magnitude_service_contracts::ComponentRelationship::DraftFor {
                                draft: paths.get(draft_file_id)?.clone(),
                                model: paths.get(weights_file_id)?.clone(),
                                method: method.clone(),
                            },
                        ),
                        _ => None,
                    });
            Ok(ModelComponent {
                path: file.path.clone(),
                role: match file.role {
                    ModelFileRole::Weights if shard_index.is_some() => ComponentRole::Shard,
                    ModelFileRole::Weights => ComponentRole::Weights,
                    ModelFileRole::Projector => ComponentRole::Projector,
                    ModelFileRole::Draft => ComponentRole::Draft,
                    ModelFileRole::Mtp => ComponentRole::Mtp,
                    ModelFileRole::Auxiliary => ComponentRole::Auxiliary,
                },
                size_bytes: file.size_bytes,
                content: ContentIdentity::Sha256 {
                    value: file.sha256.clone(),
                },
                shard_index,
                relationship,
            })
        })
        .collect()
}

pub(crate) fn catalog_components_present(
    snapshot: &Path,
    repository_root: &Path,
    components: &[ModelComponent],
) -> bool {
    let canonical_blobs = match repository_root.join("blobs").canonicalize() {
        Ok(root) => root,
        Err(_) => return false,
    };
    components.iter().all(|component| {
        let blob = repository_root
            .join("blobs")
            .join(blob_key(&component.content));
        let destination = snapshot.join(&component.path);
        if !destination
            .metadata()
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == component.size_bytes)
        {
            return false;
        }
        let linked = blob.canonicalize().is_ok_and(|canonical_blob| {
            canonical_blob.starts_with(&canonical_blobs)
                && blob
                    .metadata()
                    .is_ok_and(|metadata| metadata.is_file() && metadata.len() == component.size_bytes)
                && same_file::is_same_file(&destination, &canonical_blob).unwrap_or(false)
        });
        // On a volume without hard links the blob's bytes were moved into the entry.
        linked || crate::snapshot_blobs::publishes(repository_root, &blob, &destination)
    })
}

// Every complete group is published, drafters included: a drafter downloaded on its own is a
// package a custom model's configuration resolves, and it survives rescans like any other.
fn append_discovered_groups(
    repository: &str,
    repository_root: &Path,
    snapshot: &Path,
    commit: &str,
    declared: &BTreeMap<PathBuf, PathBuf>,
    cache: &ModelCache,
    architectures: &RecognizedArchitectures,
    output: &mut Vec<DiscoveryCandidate>,
) -> Result<(), InventoryError> {
    let blobs = RepositoryBlobs::open(repository_root).map_err(io_error)?;
    let mut unreadable = UnreadableDirectories::new();
    let groups = discover_groups(
        snapshot,
        repository_root,
        LinkedFiles::WithinRoot,
        ProjectorScope::WithinRepository(snapshot),
        cache,
        architectures,
        declared,
        &mut unreadable,
    )?;
    for (path, detail) in unreadable {
        tracing::warn!(path = %path.display(), %detail, "managed snapshot directory could not be read");
    }
    for group in groups {
        let components = components_for_group(snapshot, &group, Some(&blobs))?;
        let Some(primary) = primary_path(snapshot, &components) else {
            continue;
        };
        let content = content_id(&components);
        let id = inventory_entry_id("magnitude-cache", snapshot, &content);
        let timestamp = modified_seconds(snapshot).unwrap_or_else(now);
        output.push(DiscoveryCandidate::Artifact(Box::new(ArtifactCandidate {
            id,
            content_id: content,
            created: timestamp,
            ready_at: timestamp,
            source: ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.to_owned(),
                commit: commit.to_owned(),
                metadata: None,
            },
            location: ModelLocation::MagnitudeCache {
                total_bytes: components
                    .iter()
                    .map(|item| item.size_bytes)
                    .fold(0_u64, u64::saturating_add),
                components,
                integrity: Integrity::Unverified {
                    reason: "filesystem_discovery".to_owned(),
                },
            },
            primary,
            deletable: true,
            unsupported_format: None,
        })));
    }
    Ok(())
}

/// Snapshot entries may link anywhere inside the hub: current `huggingface_hub` keeps the bytes in
/// a blob store every repository shares. A repository or snapshot that can't be read is skipped
/// and recorded, so it never hides the rest of the cache.
pub(crate) fn scan_hf_cache(
    owner: HubCacheOwner,
    cache: &Path,
    declared: &DeclaredProjectors,
    inspections: &ModelCache,
    architectures: &RecognizedArchitectures,
    output: &mut LocationScan,
) -> Result<(), InventoryError> {
    if !cache.is_dir() {
        return Ok(());
    }
    let mut count = 0;
    for repo_entry in readable_entries(cache, &mut output.unreadable) {
        let repo_name = repo_entry.file_name().to_string_lossy().into_owned();
        let Some(repository) = parse_hf_repo_dir(&repo_name) else {
            continue;
        };
        let repo_root = repo_entry.path();
        let current_commit = std::fs::read_to_string(repo_root.join("refs/main"))
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty());
        let snapshots = repo_root.join("snapshots");
        for snapshot_entry in readable_entries(&snapshots, &mut output.unreadable) {
            count += 1;
            if count > MAX_SCAN_ENTRIES {
                return Err(InventoryError::Io(
                    "Hugging Face cache scan exceeded entry bound".to_owned(),
                ));
            }
            let commit = snapshot_entry.file_name().to_string_lossy().into_owned();
            let snapshot = snapshot_entry.path();
            let groups = discover_groups(
                &snapshot,
                cache,
                LinkedFiles::WithinRoot,
                ProjectorScope::WithinRepository(&snapshot),
                inspections,
                architectures,
                &declared.for_snapshot(&repository, &commit, &snapshot),
                &mut output.unreadable,
            )?;
            let blobs = match RepositoryBlobs::open(&repo_root) {
                Ok(blobs) => blobs,
                Err(error) => {
                    output.unreadable.insert(repo_root.clone(), error.to_string());
                    continue;
                }
            };
            for group in groups {
                let components = components_for_group(&snapshot, &group, Some(&blobs))?;
                let primary = match primary_path(&snapshot, &components) {
                    Some(path) => path,
                    None => continue,
                };
                let content = content_id(&components);
                let kind = match owner {
                    HubCacheOwner::HuggingFace => "hugging-face-cache",
                    HubCacheOwner::LlamaCpp => "llama-cpp",
                };
                let id = inventory_entry_id(kind, &snapshot, &content);
                let created = modified_seconds(&snapshot).unwrap_or_else(now);
                output.candidates.push(DiscoveryCandidate::Artifact(Box::new(ArtifactCandidate {
                    id,
                    content_id: content,
                    created,
                    ready_at: created,
                    source: ModelSource::HuggingFace {
                        repository: repository.clone(),
                        requested_revision: if current_commit.as_deref() == Some(commit.as_str()) {
                            "main".to_owned()
                        } else {
                            commit.clone()
                        },
                        commit: commit.clone(),
                        metadata: None,
                    },
                    location: ModelLocation::HuggingFaceCache {
                        owner,
                        cache_root: snapshot.clone(),
                        repository: repository.clone(),
                        commit: commit.clone(),
                        total_bytes: components
                            .iter()
                            .map(|item| item.size_bytes)
                            .fold(0_u64, u64::saturating_add),
                        components,
                        integrity: Integrity::Unverified {
                            reason: "external_cache".to_owned(),
                        },
                    },
                    primary,
                    deletable: false,
                    unsupported_format: None,
                })));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct ArtifactCandidate {
    pub(crate) id: InventoryEntryId,
    pub(crate) content_id: magnitude_service_contracts::ContentId,
    pub(crate) created: u64,
    pub(crate) ready_at: u64,
    pub(crate) source: ModelSource,
    pub(crate) location: ModelLocation,
    pub(crate) primary: PathBuf,
    pub(crate) deletable: bool,
    pub(crate) unsupported_format: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum DiscoveryCandidate {
    Artifact(Box<ArtifactCandidate>),
}

impl DiscoveryCandidate {
    fn primary_path(&self) -> &Path {
        match self {
            Self::Artifact(candidate) => &candidate.primary,
        }
    }
}

// Discovery resolves stable identity and location before enrichment. An unchanged artifact can
// therefore reuse its persisted terminal inspection without reopening or reprobeing the GGUF.
fn reuse_metadata(
    candidate: &ArtifactCandidate,
    observation_key: &str,
    metadata_key: &str,
    cached_models: &BTreeMap<InventoryEntryId, InventoryModel>,
    cached_evidence: &BTreeMap<InventoryEntryId, CacheEvidence>,
) -> Option<InventoryModel> {
    let reusable = cached_evidence
        .get(&candidate.id)
        .filter(|evidence| evidence.content_id == candidate.content_id.0)
        .filter(|evidence| evidence.observation_key == observation_key)
        .filter(|evidence| evidence.metadata_key == metadata_key)
        .and_then(|_| cached_models.get(&candidate.id))
        .filter(|model| {
            matches!(
                (&model.availability, &model.properties),
                (
                    ModelAvailability::Available { .. },
                    InventoryProperties::Inspected { .. }
                ) | (
                    ModelAvailability::InvalidArtifact { .. }
                        | ModelAvailability::IncompatibleArtifact { .. },
                    InventoryProperties::Unavailable { .. },
                )
            )
        });
    reusable.map(|cached| {
        let mut model = cached.clone();
        model.content_id = candidate.content_id.clone();
        model.source = candidate.source.clone();
        model.location = candidate.location.clone();
        model.operations = match &model.availability {
            ModelAvailability::Available { .. } => {
                let mut operations = vec![ModelOperation::Load, ModelOperation::Unload];
                if candidate.deletable {
                    operations.push(ModelOperation::Delete);
                }
                operations
            }
            ModelAvailability::InvalidArtifact { .. }
            | ModelAvailability::IncompatibleArtifact { .. } => candidate
                .deletable
                .then_some(ModelOperation::Delete)
                .into_iter()
                .collect(),
            _ => unreachable!("only terminal discovery records are reusable"),
        };
        model
    })
}

/// A candidate whose files are in a format the engine can't read is incompatible as found; its
/// files are never opened. One whose primary file can't be opened, such as a link to a removed
/// drive, is listed as unreadable, whatever an earlier inspection of the same content found.
fn enrich_candidate(
    candidate: &ArtifactCandidate,
    cache: &ModelCache,
) -> Result<InventoryModel, InventoryError> {
    if let Err(error) = fs::File::open(&candidate.primary) {
        return Ok(unavailable_model(
            candidate.id.clone(),
            candidate.content_id.clone(),
            candidate.created,
            candidate.ready_at,
            candidate.source.clone(),
            candidate.location.clone(),
            &candidate.primary,
            candidate.deletable,
            UNREADABLE_CODE,
            format!("{} can't be read: {error}", candidate.primary.display()),
            false,
        ));
    }
    if let Some(detail) = &candidate.unsupported_format {
        return Ok(unavailable_model(
            candidate.id.clone(),
            candidate.content_id.clone(),
            candidate.created,
            candidate.ready_at,
            candidate.source.clone(),
            candidate.location.clone(),
            &candidate.primary,
            candidate.deletable,
            UNSUPPORTED_FORMAT_CODE,
            detail.clone(),
            true,
        ));
    }
    let model = build_model(
        candidate.id.clone(),
        candidate.content_id.clone(),
        candidate.created,
        candidate.ready_at,
        candidate.source.clone(),
        candidate.location.clone(),
        &candidate.primary,
        candidate.deletable,
        cache,
    )?;
    Ok(model)
}

// This construction boundary intentionally lists every independently acquired inventory field;
// grouping them would introduce an otherwise meaningless intermediate domain type.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_model(
    id: InventoryEntryId,
    content_id: magnitude_service_contracts::ContentId,
    created: u64,
    ready_at: u64,
    source: ModelSource,
    location: ModelLocation,
    primary: &Path,
    deletable: bool,
    cache: &ModelCache,
) -> Result<InventoryModel, InventoryError> {
    let primary_name = primary
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("local model");
    let metadata_evidence = model_metadata_evidence(&content_id, primary_name)?;
    let cached_metadata = cache
        .read_index::<CachedModelMetadata>(ModelIndexKind::InventoryMetadata, &metadata_evidence);
    let ephemeral = matches!(
        &location,
        ModelLocation::Directory { source_id, .. } if source_id == "remote_preview"
    );
    let inspect_file = |path: &Path| -> Result<gguf::GgufInspection, gguf::GgufError> {
        if ephemeral {
            gguf::read_local(path)?.gguf.complete()
        } else {
            let metadata = path.metadata().map_err(gguf::GgufError::from)?;
            local_gguf_of(cache, path, &metadata, |_| {})?.complete()
        }
    };
    let inspected = match cached_metadata {
        Some(inspection) => inspection,
        None => match inspect_file(primary) {
            Ok(inspection) => {
                let sibling_shards = sibling_weight_shard_paths(&location, primary);
                let (quantization, quantization_name) = if sibling_shards.is_empty() {
                    (
                        inspection.quantization.clone(),
                        inspection.quantization_name.clone(),
                    )
                } else {
                    let mut all_shards = Vec::with_capacity(1 + sibling_shards.len());
                    all_shards.push(inspection.clone());
                    for shard_path in sibling_shards {
                        if let Ok(shard) = inspect_file(&shard_path) {
                            all_shards.push(shard);
                        }
                    }
                    gguf::quantization_for_shards(&all_shards)
                };
                let evidence = fingerprint(&inspection.fingerprint_material);
                let name = inspection.name.clone().unwrap_or_else(|| {
                    primary
                        .file_stem()
                        .and_then(|value| value.to_str())
                        .unwrap_or("local model")
                        .to_owned()
                });
                let inspected = CachedModelMetadata {
                    name,
                    properties: InventoryProperties::Inspected {
                        architecture: inspection.architecture,
                        quantization,
                        quantization_name,
                        parameter_count: inspection.parameter_count,
                        active_parameter_count: inspection.active_parameter_count,
                        training_context_length: inspection.training_context_length,
                        nextn_predict_layers: inspection.nextn_predict_layers,
                        tokenizer: inspection.tokenizer,
                        base_models: inspection
                            .base_models
                            .into_iter()
                            .filter_map(|base| base.name.or(base.repo_url))
                            .collect(),
                        evidence_fingerprint: evidence,
                    },
                    supported_parameters: Vec::new(),
                };
                cache.write_index(
                    ModelIndexKind::InventoryMetadata,
                    &metadata_evidence,
                    &inspected,
                );
                inspected
            }
            Err(error) => {
                let incompatible = matches!(error, gguf::GgufError::UnsupportedVersion(_));
                return Ok(unavailable_model(
                    id,
                    content_id,
                    created,
                    ready_at,
                    source,
                    location,
                    primary,
                    deletable,
                    if incompatible {
                        "unsupported_gguf_version"
                    } else {
                        "invalid_gguf"
                    },
                    error.to_string(),
                    incompatible,
                ));
            }
        },
    };
    let mut operations = vec![ModelOperation::Load, ModelOperation::Unload];
    if deletable {
        operations.push(ModelOperation::Delete);
    }
    Ok(InventoryModel {
        id,
        content_id,
        created,
        name: inspected.name,
        supported_parameters: inspected.supported_parameters,
        availability: ModelAvailability::Available { ready_at },
        source,
        location,
        properties: inspected.properties,
        operations,
        updated_at: ready_at,
    })
}

fn model_metadata_evidence(
    content_id: &magnitude_service_contracts::ContentId,
    primary_name: &str,
) -> Result<String, InventoryError> {
    serde_json::to_string(&(gguf::RULES, &content_id.0, primary_name))
        .map_err(|error| InventoryError::Internal(error.to_string()))
}

/// Non-primary weight shard paths belonging to `location`, sorted by `shard_index`, so split GGUF
/// quantization weighs decoder body tensors across all shards rather than shard 1 alone.
fn sibling_weight_shard_paths(location: &ModelLocation, primary: &Path) -> Vec<PathBuf> {
    let base: PathBuf = match location {
        ModelLocation::File { .. } => return Vec::new(),
        ModelLocation::Directory { root, .. }
        | ModelLocation::External { root, .. }
        | ModelLocation::HuggingFaceCache {
            cache_root: root, ..
        } => root.clone(),
        ModelLocation::MagnitudeCache { components, .. } => {
            let Some(primary_component) = primary_weight_component(components) else {
                return Vec::new();
            };
            let Some(stripped) = strip_path_suffix(primary, &primary_component.path) else {
                return Vec::new();
            };
            stripped
        }
    };
    let mut shards = location
        .components()
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Shard
            )
        })
        .map(|component| (component.shard_index.unwrap_or(0), base.join(&component.path)))
        .filter(|(_, path)| path != primary)
        .collect::<Vec<_>>();
    shards.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    shards.into_iter().map(|(_, path)| path).collect()
}

fn strip_path_suffix(path: &Path, suffix: &Path) -> Option<PathBuf> {
    let suffix_count = suffix.components().count();
    let mut current = path;
    for expected in suffix.components().rev() {
        let actual = current.components().next_back()?;
        if actual != expected {
            return None;
        }
        current = current.parent()?;
    }
    (suffix_count > 0).then(|| current.to_path_buf())
}

fn model_metadata_evidence_for_model(model: &InventoryModel) -> Result<String, InventoryError> {
    let primary_name = primary_weight_component(model.location.components())
        .and_then(|component| Path::new(&component.path).file_name())
        .and_then(|value| value.to_str())
        .unwrap_or("local model");
    model_metadata_evidence(&model.content_id, primary_name)
}

#[allow(clippy::too_many_arguments)]
fn unavailable_model(
    id: InventoryEntryId,
    content_id: magnitude_service_contracts::ContentId,
    created: u64,
    detected_at: u64,
    source: ModelSource,
    location: ModelLocation,
    primary: &Path,
    deletable: bool,
    code: &str,
    message: String,
    incompatible: bool,
) -> InventoryModel {
    let availability = if incompatible {
        ModelAvailability::IncompatibleArtifact {
            detected_at,
            code: code.to_owned(),
            message: message.clone(),
        }
    } else {
        ModelAvailability::InvalidArtifact {
            detected_at,
            code: code.to_owned(),
            message: message.clone(),
        }
    };
    InventoryModel {
        id,
        content_id,
        created,
        name: primary
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("local model")
            .to_owned(),
        supported_parameters: Vec::new(),
        availability,
        source,
        location,
        properties: InventoryProperties::Unavailable { reason: message },
        operations: deletable
            .then_some(ModelOperation::Delete)
            .into_iter()
            .collect(),
        updated_at: detected_at,
    }
}

#[derive(Debug)]
pub(crate) struct ModelGroup {
    pub(crate) paths: Vec<PathBuf>,
    pub(crate) projector: Option<PathBuf>,
}

/// Projectors that catalog models and user-added models pair with their targets, by absolute path.
/// Explicit declarations win over directory-level guessing, and repository lookup is ASCII
/// case-insensitive to match Hugging Face repository identifiers.
pub(crate) struct DeclaredProjectors {
    /// `(repository.to_ascii_lowercase(), commit)` -> `target_posix_path -> projector_posix_path`.
    by_snapshot: BTreeMap<(String, String), BTreeMap<String, String>>,
}

impl DeclaredProjectors {
    pub(crate) fn new(
        configuration: &LocalModelsConfiguration,
        catalog_models: &[RecommendableModel],
    ) -> Self {
        let mut by_snapshot = BTreeMap::<(String, String), BTreeMap<String, String>>::new();
        for definition in catalog_models {
            let target = catalog_target(definition);
            let ModelPackageSource::HuggingFace {
                repository,
                revision,
            } = &target.source
            else {
                continue;
            };
            let Some(primary) = target.primary_weights() else {
                continue;
            };
            let Some(projector) = target
                .files
                .iter()
                .find(|file| file.role == ModelFileRole::Projector)
            else {
                continue;
            };
            by_snapshot
                .entry((repository.to_ascii_lowercase(), revision.clone()))
                .or_default()
                .insert(
                    crate::identity::normalize_relative_posix(&primary.path),
                    crate::identity::normalize_relative_posix(&projector.path),
                );
        }
        // User-added models override catalog defaults for the same `(repository, commit, target)`.
        for model in &configuration.added {
            if let Some(projector) = &model.projector {
                by_snapshot
                    .entry((
                        model.repository.as_str().to_ascii_lowercase(),
                        model.revision.clone(),
                    ))
                    .or_default()
                    .insert(
                        model.path.as_str().to_owned(),
                        crate::identity::normalize_relative_posix(Path::new(projector)),
                    );
            }
        }
        Self { by_snapshot }
    }

    /// Declared `(target -> projector)` pairings for `repository` that agree across all declared
    /// commits of that repository, used when no commit-exact declaration exists (such as LM Studio
    /// layouts or another commit of the same repository).
    fn repository_pairings(&self, repository: &str) -> BTreeMap<String, String> {
        let repo_lower = repository.to_ascii_lowercase();
        let mut agreed = BTreeMap::<String, Option<String>>::new();
        for ((repo, _), entries) in self
            .by_snapshot
            .range((repo_lower.clone(), String::new())..)
        {
            if repo != &repo_lower {
                break;
            }
            for (target, projector) in entries {
                agreed
                    .entry(target.clone())
                    .and_modify(|existing| {
                        if existing.as_deref() != Some(projector.as_str()) {
                            *existing = None;
                        }
                    })
                    .or_insert_with(|| Some(projector.clone()));
            }
        }
        agreed
            .into_iter()
            .filter_map(|(target, projector)| Some((target, projector?)))
            .collect()
    }

    pub(crate) fn for_repository(
        &self,
        repository: &str,
        repository_root: &Path,
    ) -> BTreeMap<PathBuf, PathBuf> {
        self.repository_pairings(repository)
            .into_iter()
            .map(|(target, projector)| (repository_root.join(target), repository_root.join(projector)))
            .collect()
    }

    pub(crate) fn for_snapshot(
        &self,
        repository: &str,
        commit: &str,
        snapshot: &Path,
    ) -> BTreeMap<PathBuf, PathBuf> {
        let mut resolved = self.for_repository(repository, snapshot);
        if let Some(exact) = self
            .by_snapshot
            .get(&(repository.to_ascii_lowercase(), commit.to_owned()))
        {
            for (target, projector) in exact {
                resolved.insert(snapshot.join(target), snapshot.join(projector));
            }
        }
        resolved
    }

    /// Declared pairings for every `<publisher>/<repository>` directory present under an LM Studio
    /// models root.
    pub(crate) fn for_lm_studio(&self, root: &Path) -> BTreeMap<PathBuf, PathBuf> {
        if self.by_snapshot.is_empty() {
            return BTreeMap::new();
        }
        let mut resolved = BTreeMap::new();
        let Ok(publishers) = fs::read_dir(root) else {
            return resolved;
        };
        for publisher_entry in publishers.flatten() {
            if !publisher_entry
                .file_type()
                .is_ok_and(|file_type| file_type.is_dir())
            {
                continue;
            }
            let publisher = publisher_entry.file_name();
            let Some(publisher_str) = publisher.to_str() else {
                continue;
            };
            if publisher_str.starts_with('.') {
                continue;
            }
            let Ok(repos) = fs::read_dir(publisher_entry.path()) else {
                continue;
            };
            for repo_entry in repos.flatten() {
                if !repo_entry
                    .file_type()
                    .is_ok_and(|file_type| file_type.is_dir())
                {
                    continue;
                }
                let repo = repo_entry.file_name();
                let Some(repo_str) = repo.to_str() else {
                    continue;
                };
                if repo_str.starts_with('.') {
                    continue;
                }
                let repository = format!("{publisher_str}/{repo_str}");
                resolved.extend(self.for_repository(&repository, &repo_entry.path()));
            }
        }
        resolved
    }
}

/// Header inspection of a complete file found while scanning (see [`local_gguf_cached`]).
pub(crate) fn inspect_cached(cache: &ModelCache, path: &Path) -> Option<gguf::GgufInspection> {
    local_gguf_cached(cache, path, |_| {})
        .ok()
        .filter(|gguf| gguf.truncated.is_none())
        .map(|gguf| gguf.inspection)
}

/// What one read of a local GGUF establishes, cached by its path, size and modification time, so
/// an unchanged file is never read again (the inventory's scan, its models and the assessment's
/// candidates all take it from here). `read` receives the read of a file that had to be read: its
/// header bytes and their directory.
pub(crate) fn local_gguf_cached(
    cache: &ModelCache,
    path: &Path,
    read: impl FnOnce(&gguf::LocalGgufRead),
) -> Result<gguf::LocalGguf, InventoryError> {
    let metadata = path.metadata().map_err(io_error)?;
    local_gguf_of(cache, path, &metadata, read)
        .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))
}

/// [`local_gguf_cached`] for a file with this `metadata`.
fn local_gguf_of(
    cache: &ModelCache,
    path: &Path,
    metadata: &fs::Metadata,
    read: impl FnOnce(&gguf::LocalGgufRead),
) -> Result<gguf::LocalGguf, gguf::GgufError> {
    let evidence = format!(
        "gguf-file-v9\0{}\0{}",
        gguf::RULES,
        file_identity(path, metadata)
    );
    if let Some(gguf) = cache.read_index(ModelIndexKind::GgufInspection, &evidence) {
        return Ok(gguf);
    }
    let local = gguf::read_local(path)?;
    read(&local);
    cache.write_index(ModelIndexKind::GgufInspection, &evidence, &local.gguf);
    Ok(local.gguf)
}

impl ManagedModelStore {
    /// A local GGUF's identity and header facts, read at most once while the file is unchanged.
    /// A file that is read has its header kept in the content-addressed header cache, so its
    /// header is read from there afterwards.
    pub fn local_gguf(&self, path: &Path) -> Result<gguf::LocalGguf, InventoryError> {
        local_gguf_cached(&self.cache, path, |read| {
            self.write_header(&read.header);
        })
    }

    /// A local GGUF's facts with its header bytes: from the header cache when it holds them, else
    /// from one read of the file.
    pub fn local_gguf_header(
        &self,
        path: &Path,
    ) -> Result<(gguf::LocalGguf, Vec<u8>), InventoryError> {
        let mut read = None;
        let gguf = local_gguf_cached(&self.cache, path, |local| {
            self.write_header(&local.header);
            read = Some(local.header.to_vec());
        })?;
        if let Some(header) = read.or_else(|| self.cache.read_header(&gguf.inspection.header_digest))
        {
            return Ok((gguf, header));
        }
        let gguf::LocalGgufRead {
            gguf,
            header,
            directory,
        } = gguf::read_local(path)
            .map_err(|error| InventoryError::Integrity(format!("{}: {error}", path.display())))?;
        self.write_header(&header);
        // The directory's arrays share the header's bytes; without them the bytes are the
        // header's alone.
        drop(directory);
        Ok((gguf, Arc::unwrap_or_clone(header)))
    }

    /// The GGUF header with this digest, when the header cache holds it.
    #[must_use]
    pub fn cached_header(&self, digest: &str) -> Option<Vec<u8>> {
        self.cache.read_header(digest)
    }

    /// Discards the GGUF header with this digest from the header cache: a payload of its skeleton
    /// failed to read ([`magnitude_artifacts::gguf::Array::lost_payload`]).
    pub fn discard_cached_header(&self, digest: &str) {
        self.cache.discard_header(digest);
    }

    /// The directory of the GGUF header with this digest, as reading the header gives it, when
    /// the header cache holds it: read from the header's skeleton, each large array's payload
    /// read from the cache only when a reader needs its elements.
    #[must_use]
    pub fn cached_header_directory(
        &self,
        digest: &str,
    ) -> Option<Result<magnitude_artifacts::gguf::Directory, magnitude_artifacts::Error>> {
        self.cache
            .read_header_skeleton(digest)
            .map(magnitude_artifacts::gguf::read_skeleton)
    }
}

/// Where a symlinked GGUF found under a root may lead. A cache keeps its files inside itself; a
/// user's folder is often links to model files kept elsewhere, which are read in place through the
/// link like any found file. A symlinked directory is never descended either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinkedFiles {
    WithinRoot,
    Anywhere,
}

/// How far from a model's directory a single unambiguous projector may sit when no declaration
/// names one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProjectorScope<'a> {
    /// Only in the model's immediate directory (flat caches).
    SameDirectory,
    /// User folders: the model's immediate directory first, else its immediate parent directory
    /// (depth 1 up, never above `root`) when the model lives in a quantization subdirectory
    /// (such as `EQ4/` or `UD-IQ3_XXS/`) or its split shards already span that parent directory.
    Folder(&'a Path),
    /// Anywhere inside a single repository root (a Hugging Face or llama.cpp hub snapshot),
    /// preferring the closest ancestor directory up to the repository root before falling back to
    /// a sole projector elsewhere in that repository.
    WithinRepository(&'a Path),
    /// Per `<publisher>/<repository>` directory under an LM Studio models root; files shallower
    /// than `<publisher>/<repository>/<file>` stay scoped to their own directory.
    LmStudioRoot(&'a Path),
}

/// Every complete GGUF group under `root`. Projectors are recognized from their headers and pair
/// with a model by declaration, else as the unique projector within `projector_scope`. Drafters and
/// unreadable files form their own groups; what they are is decided from their headers later,
/// never from their names. A directory that can't be read is recorded in `unreadable` and the
/// rest of `root` is still discovered.
#[allow(clippy::too_many_arguments)]
pub(crate) fn discover_groups(
    root: &Path,
    containment_root: &Path,
    linked_files: LinkedFiles,
    projector_scope: ProjectorScope<'_>,
    cache: &ModelCache,
    architectures: &RecognizedArchitectures,
    declared: &BTreeMap<PathBuf, PathBuf>,
    unreadable: &mut UnreadableDirectories,
) -> Result<Vec<ModelGroup>, InventoryError> {
    let mut files = Vec::new();
    collect_gguf(
        root,
        &stable_path(containment_root),
        linked_files,
        0,
        &mut files,
        unreadable,
    );
    let candidate_files = files
        .into_iter()
        .map(|path| crate::candidate_files::CandidateGguf {
            path,
            size_bytes: 0,
        })
        .collect::<Vec<_>>();
    let resolved_groups =
        crate::candidate_files::resolve_local_split_groups(Path::new(""), &candidate_files);
    let mut projectors = Vec::new();
    let mut candidates = Vec::new();
    for group in resolved_groups {
        let primary = &group.primary().path;
        let role = inspect_cached(cache, primary).map(|inspection| inspection.role(architectures));
        if group.files.len() == 1 && role == Some(gguf::GgufRole::Projector) {
            projectors.push(primary.clone());
        } else if role != Some(gguf::GgufRole::Projector) {
            candidates.push((group, role));
        }
    }
    let pairing = |path: &Path, shards: &[PathBuf], role: Option<&gguf::GgufRole>| match role {
        Some(gguf::GgufRole::Model { .. }) => declared
            .get(path)
            .filter(|projector| projectors.contains(projector))
            .cloned()
            .or_else(|| unique_projector_for(path, shards, &projectors, projector_scope)),
        _ => None,
    };
    let output = candidates
        .into_iter()
        .map(|(group, role)| {
            let first = group.primary().path.clone();
            let paths = group
                .files
                .into_iter()
                .map(|file| file.path)
                .collect::<Vec<_>>();
            ModelGroup {
                projector: pairing(&first, &paths, role.as_ref()),
                paths,
            }
        })
        .collect::<Vec<_>>();
    Ok(output)
}

pub(crate) fn components_for_group(
    root: &Path,
    group: &ModelGroup,
    blobs: Option<&RepositoryBlobs>,
) -> Result<Vec<ModelComponent>, InventoryError> {
    let mut components = Vec::new();
    for (offset, path) in group.paths.iter().enumerate() {
        let relative = PathBuf::from(crate::identity::normalize_relative_posix(
            path.strip_prefix(root).map_err(|_| {
                InventoryError::Io("discovered model escaped its configured root".to_owned())
            })?,
        ));
        let metadata = path.metadata().map_err(io_error)?;
        components.push(ModelComponent {
            path: relative,
            role: if group.paths.len() == 1 {
                ComponentRole::Weights
            } else {
                ComponentRole::Shard
            },
            size_bytes: metadata.len(),
            content: content_identity_for_file(path, &metadata, blobs),
            shard_index: (group.paths.len() > 1).then_some(offset as u32 + 1),
            relationship: None,
        });
    }
    if let Some(projector) = group.projector.as_ref() {
        let relative = PathBuf::from(crate::identity::normalize_relative_posix(
            projector.strip_prefix(root).map_err(|_| {
                InventoryError::Io("discovered projector escaped its configured root".to_owned())
            })?,
        ));
        let metadata = projector.metadata().map_err(io_error)?;
        components.push(ModelComponent {
            path: relative.clone(),
            role: ComponentRole::Projector,
            size_bytes: metadata.len(),
            content: content_identity_for_file(projector, &metadata, blobs),
            shard_index: None,
            relationship: components.first().map(|model| {
                magnitude_service_contracts::ComponentRelationship::ProjectorFor {
                    projector: relative,
                    model: model.path.clone(),
                }
            }),
        });
    }
    Ok(components)
}

fn collect_gguf(
    directory: &Path,
    containment_root: &Path,
    linked_files: LinkedFiles,
    depth: usize,
    output: &mut Vec<PathBuf>,
    unreadable: &mut UnreadableDirectories,
) {
    let mut visited = 0_usize;
    collect_gguf_bounded(
        directory,
        containment_root,
        linked_files,
        depth,
        MAX_SCAN_VISITED_ENTRIES,
        &mut visited,
        output,
        unreadable,
    );
}

#[allow(clippy::too_many_arguments)]
fn collect_gguf_bounded(
    directory: &Path,
    containment_root: &Path,
    linked_files: LinkedFiles,
    depth: usize,
    max_visited: usize,
    visited: &mut usize,
    output: &mut Vec<PathBuf>,
    unreadable: &mut UnreadableDirectories,
) {
    if depth > MAX_SCAN_DEPTH || output.len() >= MAX_SCAN_ENTRIES || *visited >= max_visited {
        return;
    }
    for entry in readable_entries(directory, unreadable) {
        if *visited >= max_visited || output.len() >= MAX_SCAN_ENTRIES {
            break;
        }
        *visited += 1;
        let path = entry.path();
        if crate::local_roots::is_ignored_dir_name(&entry.file_name())
            || crate::local_roots::is_partial_download(&path)
        {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            let canonical = match path.canonicalize() {
                Ok(canonical)
                    if linked_files == LinkedFiles::Anywhere
                        || canonical.starts_with(containment_root) =>
                {
                    canonical
                }
                _ => continue,
            };
            if canonical.is_file()
                && path
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
            {
                output.push(path);
            }
        } else if file_type.is_dir() {
            collect_gguf_bounded(
                &path,
                containment_root,
                linked_files,
                depth + 1,
                max_visited,
                visited,
                output,
                unreadable,
            );
        } else if file_type.is_file()
            && path
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
        {
            output.push(path);
        }
        if output.len() >= MAX_SCAN_ENTRIES || *visited >= max_visited {
            break;
        }
    }
}

fn lm_studio_repository_root(root: &Path, path: &Path) -> Option<PathBuf> {
    let mut components = path.strip_prefix(root).ok()?.components();
    let (
        Some(std::path::Component::Normal(publisher)),
        Some(std::path::Component::Normal(repository)),
        Some(std::path::Component::Normal(_)),
    ) = (components.next(), components.next(), components.next())
    else {
        return None;
    };
    Some(root.join(publisher).join(repository))
}

fn unique_projector_for(
    model: &Path,
    shards: &[PathBuf],
    projectors: &[PathBuf],
    scope: ProjectorScope<'_>,
) -> Option<PathBuf> {
    let parent = model.parent()?;
    if let ProjectorScope::Folder(root) = scope {
        let same_dir = projectors
            .iter()
            .filter(|path| path.parent() == Some(parent))
            .collect::<Vec<_>>();
        if !same_dir.is_empty() {
            return (same_dir.len() == 1).then(|| same_dir[0].clone());
        }
        let repo_dir = crate::candidate_files::folder_model_repo_root(model, shards)?;
        if parent == root || !repo_dir.starts_with(root) {
            return None;
        }
        let parent_dir = projectors
            .iter()
            .filter(|path| path.parent() == Some(repo_dir))
            .collect::<Vec<_>>();
        return (parent_dir.len() == 1).then(|| parent_dir[0].clone());
    }
    let repo_root = match scope {
        ProjectorScope::SameDirectory | ProjectorScope::Folder(_) => None,
        ProjectorScope::WithinRepository(root) => {
            parent.starts_with(root).then(|| root.to_path_buf())
        }
        ProjectorScope::LmStudioRoot(root) => lm_studio_repository_root(root, model),
    };
    let stop = repo_root.as_deref().unwrap_or(parent);
    let mut current = Some(parent);
    while let Some(dir) = current.filter(|dir| dir.starts_with(stop)) {
        let matches = projectors
            .iter()
            .filter(|path| path.parent() == Some(dir))
            .collect::<Vec<_>>();
        if !matches.is_empty() {
            return (matches.len() == 1).then(|| matches[0].clone());
        }
        current = dir.parent();
    }
    let repo_root = repo_root?;
    let in_repo = projectors
        .iter()
        .filter(|path| path.starts_with(&repo_root))
        .collect::<Vec<_>>();
    (in_repo.len() == 1).then(|| in_repo[0].clone())
}

fn primary_weight_component(components: &[ModelComponent]) -> Option<&ModelComponent> {
    components
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Shard
            )
        })
        .min_by_key(|component| component.shard_index.unwrap_or(0))
}

pub(crate) fn primary_path(root: &Path, components: &[ModelComponent]) -> Option<PathBuf> {
    primary_weight_component(components).map(|component| root.join(&component.path))
}

pub(crate) fn read_dir_sorted(path: &Path) -> Result<Vec<fs::DirEntry>, InventoryError> {
    if !path.is_dir() {
        return Ok(Vec::new());
    }
    list_sorted(path).map_err(io_error)
}

/// The entries of a directory inside a location, sorted. One that can't be read is recorded in
/// `unreadable` and walked as empty, so it never hides the rest of its location; one that vanished
/// during the scan is just empty.
pub(crate) fn readable_entries(
    directory: &Path,
    unreadable: &mut UnreadableDirectories,
) -> Vec<fs::DirEntry> {
    let listed = fs::metadata(directory).and_then(|metadata| {
        if metadata.is_dir() {
            list_sorted(directory)
        } else {
            Ok(Vec::new())
        }
    });
    listed.unwrap_or_else(|error| {
        if !matches!(
            error.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
        ) {
            unreadable.insert(directory.to_path_buf(), error.to_string());
        }
        Vec::new()
    })
}

fn list_sorted(path: &Path) -> std::io::Result<Vec<fs::DirEntry>> {
    let mut entries = fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(fs::DirEntry::file_name);
    Ok(entries)
}

fn parse_hf_repo_dir(value: &str) -> Option<String> {
    let rest = value.strip_prefix("models--")?;
    let (owner, name) = rest.split_once("--")?;
    (!owner.is_empty() && !name.is_empty()).then(|| format!("{owner}/{name}"))
}

pub(crate) fn hf_repo_dir(repository: &str) -> String {
    format!("models--{}", repository.replace('/', "--"))
}

pub(crate) fn modified_seconds(path: &Path) -> Option<u64> {
    path.metadata()
        .ok()?
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|duration| duration.as_secs())
}

fn artifact_observation_key(
    inventory_root: &Path,
    source: &ModelSource,
    location: &ModelLocation,
) -> Result<String, InventoryError> {
    let base = match (location, source) {
        (
            ModelLocation::MagnitudeCache { .. },
            ModelSource::HuggingFace {
                repository, commit, ..
            },
        ) => inventory_root
            .join("hub")
            .join(hf_repo_dir(repository))
            .join("snapshots")
            .join(commit),
        (ModelLocation::HuggingFaceCache { cache_root, .. }, _) => cache_root.clone(),
        (ModelLocation::Directory { root, .. } | ModelLocation::External { root, .. }, _) => {
            root.clone()
        }
        (ModelLocation::File { path, .. }, _) => path
            .parent()
            .ok_or_else(|| InventoryError::Internal("ad-hoc model has no parent".to_owned()))?
            .to_path_buf(),
        _ => {
            return Err(InventoryError::Internal(
                "model source and location are inconsistent".to_owned(),
            ));
        }
    };
    let mut paths = location
        .components()
        .iter()
        .map(|component| match location {
            ModelLocation::File { path, .. } => path.clone(),
            _ => base.join(&component.path),
        })
        .collect::<Vec<_>>();
    paths.sort();
    let mut digest = Sha256::new();
    digest.update(b"magnitude-filesystem-observation-v1\0");
    for path in paths {
        let identity = match path.metadata() {
            Ok(metadata) if metadata.is_file() => file_identity(&path, &metadata),
            Ok(_) => {
                return Err(InventoryError::Io(format!(
                    "model component is not a regular file: {}",
                    path.display()
                )));
            }
            Err(error) => broken_link_identity(&path).ok_or_else(|| io_error(error))?,
        };
        digest.update(path.to_string_lossy().as_bytes());
        digest.update(b"\0");
        digest.update(identity.as_bytes());
        digest.update(b"\0");
    }
    Ok(format!("sha256:{:x}", digest.finalize()))
}

fn model_observation_key(
    inventory_root: &Path,
    model: &InventoryModel,
) -> Result<String, InventoryError> {
    artifact_observation_key(inventory_root, &model.source, &model.location)
}

/// A component that is a link whose target can't be read is still on disk, as the link, and is
/// observed by where it points; its model is listed as unreadable.
fn broken_link_identity(path: &Path) -> Option<String> {
    let target = fs::read_link(path).ok()?;
    let mut digest = Sha256::new();
    digest.update(b"broken-link\0");
    digest.update(target.to_string_lossy().as_bytes());
    Some(format!("{:x}", digest.finalize()))
}

fn file_identity(path: &Path, metadata: &fs::Metadata) -> String {
    let mut digest = Sha256::new();
    digest.update(stable_path(path).to_string_lossy().as_bytes());
    digest.update(metadata.len().to_le_bytes());
    if let Ok(modified) = metadata.modified()
        && let Ok(duration) = modified.duration_since(UNIX_EPOCH)
    {
        digest.update(duration.as_nanos().to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

fn content_identity_for_file(
    path: &Path,
    metadata: &fs::Metadata,
    blobs: Option<&RepositoryBlobs>,
) -> ContentIdentity {
    let blob = blobs.and_then(|blobs| blobs.resolve(path).ok().flatten());
    let in_blob_store = blob.is_some();
    let name = blob.as_ref().and_then(|blob| blob.name().to_str());
    if in_blob_store
        && let Some(value) = name.and_then(|value| value.strip_prefix("lfs-sha256-"))
        && value.len() == 64
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return ContentIdentity::Sha256 {
            value: value.to_ascii_lowercase(),
        };
    }
    if in_blob_store
        && let Some(value) = name
        && value.len() == 64
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return ContentIdentity::Sha256 {
            value: value.to_ascii_lowercase(),
        };
    }
    if in_blob_store
        && let Some(value) = name
        && value.len() == 40
        && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return ContentIdentity::GitOid {
            value: value.to_ascii_lowercase(),
        };
    }
    ContentIdentity::FileIdentity {
        value: file_identity(path, metadata),
    }
}

pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub(crate) fn io_error(error: impl std::fmt::Display) -> InventoryError {
    InventoryError::Io(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    use crate::{
        CatalogBaseId, CatalogQuant, CatalogVariantId, RecommendableModel,
        RecommendableModelCatalog,
    };
    use magnitude_service_contracts::models::{
        InstalledModelPackages, ModelFile, ModelFileId, ModelFileRole,
        ModelPackageInstallationOrigin, ModelPackageProperties, ModelReleaseDate,
        ModelServingConfiguration, PackageValidation, ServableModelBundle, ServingProfile,
    };

    fn catalog_model(package: ModelPackage) -> RecommendableModel {
        RecommendableModel {
            model_id: CatalogBaseId::new("catalog").expect("catalog base ID"),
            variant_id: CatalogVariantId::new("gguf:q4").expect("catalog variant ID"),
            configuration: ModelServingConfiguration {
                bundle: ServableModelBundle::Standalone {
                    package,
                    vision: magnitude_service_contracts::models::VisionChoice::Auto,
                },
                profile: ServingProfile {
                    context_length: 4_096,
                },
                image_tokens: None,
            },
            display_name: "Catalog model".to_owned(),
            variant_label: "Q4".to_owned(),
            description: String::new(),
            release_date: ModelReleaseDate::new("2026-01-01").expect("valid test date"),
            license: "test".to_owned(),
            parameterization: magnitude_service_contracts::models::ModelParameterization::Dense {
                total_parameters: 8_000_000_000,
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
    use magnitude_service_contracts::ModelInventory;

    #[test]
    fn configured_store_does_not_adopt_host_hugging_face_caches() {
        let root = std::env::temp_dir().join("icn-owned-model-store");
        let config =
            InventoryConfig::with_roots(root, std::env::temp_dir().join("icn-owned-model-cache"))
                .expect("absolute model and cache roots");

        assert!(config.local_models.roots.is_empty());
    }

    #[test]
    fn managed_inventory_derives_catalog_packages_from_files() {
        let temporary = tempfile::tempdir().expect("temporary root");
        let store = temporary
            .path()
            .canonicalize()
            .expect("canonical temp")
            .join("store");
        let cache = ModelCache::new(&temporary.path().join("cache")).unwrap();
        let repository = "owner/model";
        let commit = "commit";
        let repository_root = store.join("hub").join(hf_repo_dir(repository));
        let snapshot = repository_root.join("snapshots").join(commit);
        let blobs = repository_root.join("blobs");
        fs::create_dir_all(&snapshot).expect("snapshot");
        fs::create_dir_all(&blobs).expect("blobs");

        let source = blobs.join("source.gguf");
        write_minimal_gguf(&source);
        let bytes = fs::read(&source).expect("model bytes");
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let artifact_name = blob_key(&ContentIdentity::Sha256 {
            value: digest.clone(),
        });
        fs::rename(&source, blobs.join(&artifact_name)).expect("publish model blob");
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            PathBuf::from("../../blobs").join(&artifact_name),
            snapshot.join(&artifact_name),
        )
        .expect("snapshot link");
        #[cfg(not(unix))]
        fs::hard_link(blobs.join(&artifact_name), snapshot.join(&artifact_name))
            .expect("snapshot link");

        let model_file = ModelFile {
            id: ModelFileId(format!("file_{digest}")),
            path: PathBuf::from(&artifact_name),
            role: ModelFileRole::Weights,
            size_bytes: u64::try_from(bytes.len()).expect("fixture size"),
            tensor_storage_bytes: None,
            sha256: digest,
        };
        let mut config =
            InventoryConfig::with_roots(store, temporary.path().join("cache")).expect("config");
        config.catalog_models = vec![catalog_model(ModelPackage {
            id: ModelPackageId("package_catalog".to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: repository.to_owned(),
                revision: commit.to_owned(),
            },
            files: vec![model_file],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "unknown".to_owned(),
                maximum_context_length: Some(4_096),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        })];

        let result = scan(
            &config,
            &LocalModelsConfiguration::default(),
            &cache,
            &BTreeMap::new(),
            &ScannedRoots {
                scope: ScanScope::All,
                previous: RootScans::new(),
            },
        )
        .expect("filesystem-derived inventory");

        assert_eq!(result.models.len(), 1);
        let discovered = result.models.values().next().expect("catalog model");
        assert!(matches!(
            discovered.location,
            ModelLocation::MagnitudeCache { .. }
        ));
        assert!(matches!(
            discovered.availability,
            ModelAvailability::Available { .. }
        ));
        assert!(
            same_file::is_same_file(snapshot.join(&artifact_name), blobs.join(&artifact_name),)
                .expect("snapshot refers to the verified blob")
        );

        fs::remove_file(snapshot.join(&artifact_name)).expect("remove installed link");
        let after_delete = scan(
            &config,
            &LocalModelsConfiguration::default(),
            &cache,
            &BTreeMap::new(),
            &ScannedRoots {
                scope: ScanScope::All,
                previous: RootScans::new(),
            },
        )
        .expect("read-only filesystem-derived inventory");
        assert!(after_delete.models.is_empty());
        assert!(!snapshot.join(&artifact_name).exists());

        fs::copy(blobs.join(&artifact_name), snapshot.join(&artifact_name))
            .expect("unlinked copy with identical bytes");
        let after_copy = scan(
            &config,
            &LocalModelsConfiguration::default(),
            &cache,
            &BTreeMap::new(),
            &ScannedRoots {
                scope: ScanScope::All,
                previous: RootScans::new(),
            },
        )
        .expect("scan unlinked copy");
        assert!(after_copy.models.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn managed_inventory_scans_each_complete_snapshot_independently() {
        let temporary = tempfile::tempdir().expect("temporary root");
        let store = temporary
            .path()
            .canonicalize()
            .expect("canonical temp")
            .join("store");
        let cache = ModelCache::new(&temporary.path().join("cache")).unwrap();
        let repository = "owner/model";
        let repository_root = store.join("hub").join(hf_repo_dir(repository));
        let snapshot = repository_root.join("snapshots/commit");
        let blobs = repository_root.join("blobs");
        fs::create_dir_all(&snapshot).expect("snapshot");
        fs::create_dir_all(&blobs).expect("blobs");

        let mut catalog_bytes = Vec::new();
        catalog_bytes.extend_from_slice(b"GGUF");
        catalog_bytes.extend_from_slice(&3_u32.to_le_bytes());
        catalog_bytes.extend_from_slice(&0_u64.to_le_bytes());
        catalog_bytes.extend_from_slice(&0_u64.to_le_bytes());
        catalog_bytes.resize(32, 0);
        let mut other_bytes = catalog_bytes.clone();
        other_bytes.extend_from_slice(&[1, 2, 3, 4]);
        let catalog_digest = format!("{:x}", Sha256::digest(&catalog_bytes));
        let other_digest = format!("{:x}", Sha256::digest(&other_bytes));
        let catalog_blob = blob_key(&ContentIdentity::Sha256 {
            value: catalog_digest.clone(),
        });
        let other_blob = blob_key(&ContentIdentity::Sha256 {
            value: other_digest,
        });
        fs::write(blobs.join(&catalog_blob), catalog_bytes).expect("catalog blob");
        fs::write(blobs.join(&other_blob), other_bytes).expect("other blob");
        std::os::unix::fs::symlink(
            PathBuf::from("../../blobs").join(&catalog_blob),
            snapshot.join("catalog.gguf"),
        )
        .expect("catalog snapshot link");
        std::os::unix::fs::symlink(
            PathBuf::from("../../blobs").join(&other_blob),
            snapshot.join("other.gguf"),
        )
        .expect("other snapshot link");

        let mut config =
            InventoryConfig::with_roots(store, temporary.path().join("cache")).expect("config");
        config.catalog_models = vec![catalog_model(ModelPackage {
            id: ModelPackageId("package_catalog".to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: repository.to_owned(),
                revision: "commit".to_owned(),
            },
            files: vec![ModelFile {
                id: ModelFileId(format!("file_{catalog_digest}")),
                path: PathBuf::from("catalog.gguf"),
                role: ModelFileRole::Weights,
                size_bytes: 32,
                tensor_storage_bytes: None,
                sha256: catalog_digest,
            }],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "unknown".to_owned(),
                maximum_context_length: Some(4_096),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        })];

        let discovered = scan(
            &config,
            &LocalModelsConfiguration::default(),
            &cache,
            &BTreeMap::new(),
            &ScannedRoots {
                scope: ScanScope::All,
                previous: RootScans::new(),
            },
        )
        .expect("single managed revision");
        assert_eq!(discovered.models.len(), 2);

        fs::create_dir_all(repository_root.join("snapshots/other-commit"))
            .expect("second snapshot");
        let with_incomplete_second_snapshot = scan(
            &config,
            &LocalModelsConfiguration::default(),
            &cache,
            &BTreeMap::new(),
            &ScannedRoots {
                scope: ScanScope::All,
                previous: RootScans::new(),
            },
        )
        .expect("managed snapshots");
        assert_eq!(with_incomplete_second_snapshot.models.len(), 2);
    }

    fn write_minimal_gguf(path: &Path) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.resize(32, 0);
        fs::write(path, bytes).unwrap();
    }

    fn write_minimal_gguf_with_string_metadata(path: &Path, entries: &[(&str, &str)]) {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
        for (key, value) in entries {
            bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
            bytes.extend_from_slice(key.as_bytes());
            bytes.extend_from_slice(&8_u32.to_le_bytes());
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let aligned = bytes.len().div_ceil(32) * 32;
        bytes.resize(aligned, 0);
        fs::write(path, bytes).unwrap();
    }

    fn create_hf_snapshot(root: &Path) -> (PathBuf, PathBuf) {
        let cache = root.join("hf-cache");
        let snapshot = cache
            .join("models--test--model")
            .join("snapshots")
            .join("0123456789abcdef");
        fs::create_dir_all(&snapshot).unwrap();
        (cache, snapshot)
    }

    /// Windows publishes snapshot entries as hard links, and the download assigns the entry id
    /// before the snapshot exists. Removal must find that id and reclaim the blob.
    #[tokio::test]
    async fn hard_linked_catalog_package_is_listed_once_and_removed_with_its_blob() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;

        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let repository = "owner/model";
        let commit = "commit";
        let repository_root = store.join("hub").join(hf_repo_dir(repository));
        let snapshot = repository_root.join("snapshots").join(commit);
        let blobs = repository_root.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        let source = temporary.path().join("source.gguf");
        write_minimal_gguf(&source);
        let bytes = fs::read(&source).unwrap();
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let blob = blobs.join(blob_key(&ContentIdentity::Sha256 {
            value: digest.clone(),
        }));
        let package = ModelPackage {
            id: ModelPackageId("package_catalog".to_owned()),
            source: ModelPackageSource::HuggingFace {
                repository: repository.to_owned(),
                revision: commit.to_owned(),
            },
            files: vec![ModelFile {
                id: ModelFileId(format!("file_{digest}")),
                path: PathBuf::from("model.gguf"),
                role: ModelFileRole::Weights,
                size_bytes: u64::try_from(bytes.len()).unwrap(),
                tensor_storage_bytes: None,
                sha256: digest,
            }],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "unknown".to_owned(),
                maximum_context_length: Some(4_096),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        };
        let download_time_id = inventory_entry_id(
            "magnitude-cache",
            &snapshot,
            &content_id(&components_for_catalog_package(&package).unwrap()),
        );
        fs::rename(&source, &blob).unwrap();
        fs::create_dir_all(&snapshot).unwrap();
        fs::hard_link(&blob, snapshot.join("model.gguf")).unwrap();

        let mut config =
            InventoryConfig::with_roots(store, temporary.path().join("cache")).unwrap();
        config.catalog_models = vec![catalog_model(package.clone())];
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        let models = manager.list().await.unwrap();
        assert_eq!(
            models.len(),
            1,
            "a hard-linked snapshot must not add a discovered duplicate"
        );
        assert_eq!(models[0].id, download_time_id);

        let installed = manager.list_installed().await.unwrap();
        assert_eq!(installed.packages.len(), 1);
        assert_eq!(
            installed.packages[0].origin,
            ModelPackageInstallationOrigin::Magnitude
        );
        // A resolution of its files here delays the removal while it lives: no removal unlinks
        // a file a load reads.
        let resolution = manager
            .resolve_bundle(magnitude_service_contracts::models::ModelBundleInput::Standalone {
                package: magnitude_service_contracts::models::ModelPackageOperand::Installed {
                    package_id: installed.packages[0].package.id.clone(),
                },
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            })
            .await
            .unwrap();
        let package_ids = [installed.packages[0].package.id.clone()];
        let (begun, on_begun) = tokio::sync::oneshot::channel();
        let mut removal = manager.remove_installed_packages(
            &package_ids,
            Box::pin(async move {
                let _ = begun.send(());
                Ok(())
            }),
        );
        tokio::select! {
            _ = &mut removal => panic!("the removal ends before the resolution goes"),
            _ = on_begun => {}
        }
        assert!(blob.exists());
        drop(resolution);
        let freed_bytes = removal.await.unwrap();
        assert_eq!(freed_bytes, u64::try_from(bytes.len()).unwrap());
        assert!(!blob.exists());
        assert!(!snapshot.join("model.gguf").exists());
        assert!(
            !repository_root.exists(),
            "a repository folder left without a model is removed from Magnitude's store"
        );
        assert!(manager.list().await.unwrap().is_empty());
    }

    /// A catalog package of `repository` at `commit`, one weights file `file` of its own bytes
    /// (named `name`), stored in Magnitude's store at `store` as a download leaves it.
    fn stored_catalog_package(store: &Path, repository: &str, commit: &str, file: &str, name: &str) -> ModelPackage {
        let repository_root = store.join("hub").join(hf_repo_dir(repository));
        let (snapshot, blobs) = (repository_root.join("snapshots").join(commit), repository_root.join("blobs"));
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(&blobs).unwrap();
        let written = snapshot.join(file);
        write_minimal_gguf_with_string_metadata(&written, &[("general.name", name)]);
        let bytes = fs::read(&written).unwrap();
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let blob = blobs.join(blob_key(&ContentIdentity::Sha256 { value: digest.clone() }));
        fs::rename(&written, &blob).unwrap();
        fs::hard_link(&blob, &written).unwrap();
        ModelPackage {
            id: ModelPackageId(format!("package_{name}")),
            source: ModelPackageSource::HuggingFace {
                repository: repository.to_owned(),
                revision: commit.to_owned(),
            },
            files: vec![ModelFile {
                id: ModelFileId(format!("file_{digest}")),
                path: PathBuf::from(file),
                role: ModelFileRole::Weights,
                size_bytes: u64::try_from(bytes.len()).unwrap(),
                tensor_storage_bytes: None,
                sha256: digest,
            }],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "unknown".to_owned(),
                maximum_context_length: Some(4_096),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        }
    }

    /// The installed package Magnitude's store at `store` holds as `file` of `repository`'s
    /// snapshot `commit`.
    async fn installed_id(manager: &ManagedModelStore, repository: &str, commit: &str, file: &str) -> ModelPackageId {
        use magnitude_service_contracts::models::InstalledModelPackages as _;
        manager
            .list_installed()
            .await
            .unwrap()
            .packages
            .into_iter()
            .find(|installed| {
                matches!(&installed.package.source, ModelPackageSource::HuggingFace { repository: found, revision }
                    if found == repository && revision == commit)
                    && installed.package.files.iter().any(|stored| stored.path == Path::new(file))
            })
            .unwrap_or_else(|| panic!("{file} of {repository} at {commit} is installed"))
            .package
            .id
    }

    /// The installed packages of Magnitude's store at `store`, each a catalog model's variant.
    async fn store_of(temporary: &Path, store: &Path, packages: &[(&ModelPackage, &str)]) -> ManagedModelStore {
        let mut config = InventoryConfig::with_roots(store.to_owned(), temporary.join("cache")).unwrap();
        config.catalog_models = packages
            .iter()
            .map(|(package, variant)| RecommendableModel {
                variant_id: CatalogVariantId::new(*variant).unwrap(),
                ..catalog_model((*package).clone())
            })
            .collect();
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        manager
    }

    fn resolve<'a>(manager: &'a ManagedModelStore, package_id: &ModelPackageId) -> futures_util::future::BoxFuture<'a, Result<magnitude_service_contracts::models::ResolvedServableModelBundle, InventoryError>> {
        use magnitude_service_contracts::models::{InstalledModelPackages as _, ModelBundleInput, ModelPackageOperand};
        manager.resolve_bundle(ModelBundleInput::Standalone {
            package: ModelPackageOperand::Installed { package_id: package_id.clone() },
            vision: magnitude_service_contracts::models::VisionChoice::Auto,
        })
    }

    /// A removal that lets go of no resident model.
    fn alone<'a>() -> futures_util::future::BoxFuture<'a, Result<(), InventoryError>> {
        Box::pin(async { Ok(()) })
    }

    /// A resolution here holds exactly the files it reads: while one of a repository's Q4 lives
    /// (a load), the same snapshot's Q8 is removed, and so is an older commit's copy an update
    /// replaced; the Q4's own removal waits for it (T6), refusing every resolution of the file
    /// meanwhile, and ends once it goes.
    #[tokio::test]
    async fn a_resolution_delays_only_the_removal_of_the_files_it_reads() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;

        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let repository = "owner/model";
        let q4 = stored_catalog_package(&store, repository, "new", "model-Q4.gguf", "q4");
        let q8 = stored_catalog_package(&store, repository, "new", "model-Q8.gguf", "q8");
        let replaced = stored_catalog_package(&store, repository, "old", "model-Q4.gguf", "replaced");
        let manager = store_of(temporary.path(), &store, &[(&q4, "gguf:q4"), (&q8, "gguf:q8"), (&replaced, "gguf:old")]).await;
        assert_eq!(manager.list_installed().await.unwrap().packages.len(), 3);
        let [q4, q8, replaced] = [("new", "model-Q4.gguf"), ("new", "model-Q8.gguf"), ("old", "model-Q4.gguf")];
        let (q4, q8, replaced) = (
            installed_id(&manager, repository, q4.0, q4.1).await,
            installed_id(&manager, repository, q8.0, q8.1).await,
            installed_id(&manager, repository, replaced.0, replaced.1).await,
        );
        let resolution = resolve(&manager, &q4).await.unwrap();
        assert!(manager.remove_installed_packages(std::slice::from_ref(&q8), alone()).await.unwrap() > 0, "the same snapshot's other file");
        assert!(manager.remove_installed_packages(std::slice::from_ref(&replaced), alone()).await.unwrap() > 0, "the replaced commit's copy");
        let (begun, on_begun) = tokio::sync::oneshot::channel();
        let mut removal = manager.remove_installed_packages(
            std::slice::from_ref(&q4),
            Box::pin(async move {
                let _ = begun.send(());
                Ok(())
            }),
        );
        tokio::select! {
            _ = &mut removal => panic!("the removal ends before the resolution goes"),
            _ = on_begun => {}
        }
        assert!(matches!(resolve(&manager, &q4).await, Err(InventoryError::Busy(_))), "no resolution begins once the removal has");
        drop(resolution);
        assert!(removal.await.unwrap() > 0);
    }

    /// A reader in another process refuses a removal at once, naming it, before any model is
    /// released (T3), and the files stay installed; a holder here (an assessment reading the
    /// headers) is waited for (T6), as the resident model the removal releases (T4) is, and
    /// no resolution of the files begins meanwhile.
    #[tokio::test]
    async fn a_removal_refuses_another_process_at_once_and_waits_for_this_ones() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;

        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let packages = [
            stored_catalog_package(&store, "owner/model", "commit", "model-Q4.gguf", "resident"),
            stored_catalog_package(&store, "owner/model", "commit", "model-Q8.gguf", "assessed"),
        ];
        let manager = store_of(temporary.path(), &store, &[(&packages[0], "gguf:q4"), (&packages[1], "gguf:q8")]).await;
        let resident = installed_id(&manager, "owner/model", "commit", "model-Q4.gguf").await;
        let assessed = installed_id(&manager, "owner/model", "commit", "model-Q8.gguf").await;
        let snapshot = store.join("hub").join(hf_repo_dir("owner/model")).join("snapshots/commit");
        let package_ids = [resident.clone(), assessed.clone()];
        let loaded = resolve(&manager, &resident).await.unwrap();

        // Another process reads the resident model's file.
        let elsewhere = crate::store_fs::model_store(&store)
            .unwrap()
            .lease(&Path::new("readers").join(hf_repo_dir("owner/model")).join("commit/model-Q4.gguf"))
            .unwrap();
        let released = AtomicBool::new(false);
        let refused = manager
            .remove_installed_packages(&package_ids, Box::pin(async {
                released.store(true, Ordering::Release);
                Ok(())
            }))
            .await;
        assert!(matches!(&refused, Err(InventoryError::Busy(holder)) if holder.contains("process")), "{refused:?}");
        assert!(!released.load(Ordering::Acquire), "a refused removal releases no model");
        assert!(snapshot.join("model-Q4.gguf").exists() && snapshot.join("model-Q8.gguf").exists());
        assert_eq!(manager.list_installed().await.unwrap().packages.len(), 2);
        drop(elsewhere);

        // An assessment here reads the other file.
        let assessing = resolve(&manager, &assessed).await.unwrap();
        let (begun, on_begun) = tokio::sync::oneshot::channel();
        let mut removal = manager.remove_installed_packages(
            &package_ids,
            Box::pin(async move {
                let _ = begun.send(());
                drop(loaded);
                Ok(())
            }),
        );
        tokio::select! {
            _ = &mut removal => panic!("the removal ends before the assessment does"),
            _ = on_begun => {}
        }
        assert!(matches!(resolve(&manager, &resident).await, Err(InventoryError::Busy(_))), "no load of the files begins once the removal has");
        assert!(snapshot.join("model-Q4.gguf").exists() && snapshot.join("model-Q8.gguf").exists());
        drop(assessing);
        assert!(removal.await.unwrap() > 0);
        assert!(!snapshot.join("model-Q4.gguf").exists() && !snapshot.join("model-Q8.gguf").exists());
        assert!(manager.list_installed().await.unwrap().packages.is_empty());
    }

    /// A committed removal is final whatever is left of its files: garbage that cannot be deleted
    /// now leaves the models gone, here and from every scan of the store (another process's
    /// opening), and the repository's next holder deletes it once it can. An entry that becomes
    /// a non-empty directory once the removal has resolved its files cannot be deleted as a
    /// file by any user, root included.
    #[tokio::test]
    async fn a_committed_removal_is_final_and_its_garbage_goes_with_the_repositorys_next_holder() {
        use magnitude_service_contracts::models::InstalledModelPackages as _;

        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let packages = [
            stored_catalog_package(&store, "owner/model", "a", "model.gguf", "first"),
            stored_catalog_package(&store, "owner/model", "b", "model.gguf", "second"),
        ];
        let installed = [(&packages[0], "gguf:a"), (&packages[1], "gguf:b")];
        let manager = store_of(temporary.path(), &store, &installed).await;
        let package_ids = [
            installed_id(&manager, "owner/model", "a", "model.gguf").await,
            installed_id(&manager, "owner/model", "b", "model.gguf").await,
        ];
        // The second snapshot's entry cannot be deleted: it is replaced by a non-empty directory
        // after the removal resolved it, before the commit.
        let snapshots = store.join("hub").join(hf_repo_dir("owner/model")).join("snapshots");
        let undeletable = snapshots.join("b/model.gguf");
        let release = {
            let undeletable = undeletable.clone();
            Box::pin(async move {
                fs::remove_file(&undeletable).unwrap();
                fs::create_dir(&undeletable).unwrap();
                fs::write(undeletable.join("kept"), b"kept").unwrap();
                Ok::<(), InventoryError>(())
            })
        };
        manager.remove_installed_packages(&package_ids, release).await.expect("the removal commits");
        assert!(snapshots.join("b/model.gguf").exists(), "what cannot be deleted is left");
        assert!(manager.list_installed().await.unwrap().packages.is_empty());
        for package_id in &package_ids {
            assert!(resolve(&manager, package_id).await.is_err(), "a removed model does not resolve");
        }
        drop(manager);

        let reopened = store_of(temporary.path(), &store, &installed).await;
        assert!(reopened.list_installed().await.unwrap().packages.is_empty(), "no scan finds a removed model");
        assert!(snapshots.join("b/model.gguf").exists());
        drop(reopened);

        fs::remove_dir_all(&undeletable).unwrap();
        fs::write(&undeletable, b"deletable").unwrap();
        let reopened = store_of(temporary.path(), &store, &installed).await;
        assert!(!snapshots.join("b/model.gguf").exists(), "the opening finishes the removal");
        assert!(reopened.list_installed().await.unwrap().packages.is_empty());
        assert!(crate::store_fs::model_store(&store).unwrap().list(Path::new("removed")).unwrap().is_empty(), "its record goes with its garbage");
    }

    #[tokio::test]
    async fn installed_package_listing_reports_discovered_package() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("model.gguf"));

        let mut config =
            InventoryConfig::with_roots(store, temporary.path().join("cache")).unwrap();
        config.add_hugging_face_caches([hf_cache]);
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        let installed = manager.list_installed().await.unwrap();

        assert_eq!(installed.packages.len(), 1);
        assert_eq!(
            installed.packages[0].origin,
            magnitude_service_contracts::models::ModelPackageInstallationOrigin::HuggingFaceCache
        );
        let assessed = manager.list().await.unwrap();
        assert_eq!(assessed.len(), 1);
    }

    #[tokio::test]
    async fn external_exact_catalog_package_is_attributed_without_changing_ownership() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let cache = temporary.path().join("cache");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("model.gguf"));

        let mut initial = InventoryConfig::with_roots(store.clone(), cache.clone()).unwrap();
        initial.add_hugging_face_caches([hf_cache.clone()]);
        let manager = ManagedModelStore::open_unbounded(initial).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        let package = manager.list_installed().await.unwrap().packages[0]
            .package
            .clone();
        drop(manager);

        let mut configured = InventoryConfig::with_roots(store.clone(), cache.clone()).unwrap();
        configured.add_hugging_face_caches([hf_cache.clone()]);
        configured.catalog_models = vec![catalog_model(package.clone())];
        let manager = ManagedModelStore::open_unbounded(configured).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        let installed = manager.list_installed().await.unwrap();
        assert_eq!(
            installed.packages[0].origin,
            ModelPackageInstallationOrigin::HuggingFaceCache
        );
        assert_eq!(installed.packages[0].package.id, package.id);
        drop(manager);

        let mut future_package = package.clone();
        future_package.id = ModelPackageId("future-package".to_owned());
        let mut updated = InventoryConfig::with_roots(store, cache).unwrap();
        updated.add_hugging_face_caches([hf_cache]);
        updated.catalog_models = vec![catalog_model(future_package)];
        let manager = ManagedModelStore::open_unbounded(updated).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        let installed = manager.list_installed().await.unwrap();
        assert_eq!(installed.packages[0].package.id, package.id);
    }

    /// The catalog's exact target found in a Hugging Face cache, the same repository, commit and
    /// weight file, is the catalog model even when the catalog's package also holds a projector
    /// the cache lacks. Another commit of the same file is not.
    #[tokio::test]
    async fn external_exact_catalog_target_weights_are_attributed_without_its_projector() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let cache = temporary.path().join("cache");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("model.gguf"));

        let mut initial = InventoryConfig::with_roots(store.clone(), cache.clone()).unwrap();
        initial.add_hugging_face_caches([hf_cache.clone()]);
        let manager = ManagedModelStore::open_unbounded(initial).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        let found = manager.list_installed().await.unwrap().packages[0]
            .package
            .clone();
        drop(manager);

        let weights = found.files[0].clone();
        let projector = ModelFile {
            id: ModelFileId(format!("file_{}", "b".repeat(64))),
            path: PathBuf::from("mmproj-BF16.gguf"),
            role: ModelFileRole::Projector,
            size_bytes: 1_000,
            tensor_storage_bytes: None,
            sha256: "b".repeat(64),
        };
        let mut target = found.clone();
        target.id = ModelPackageId("package_catalog_target".to_owned());
        target.files = vec![weights.clone(), projector.clone()];
        target.relationships = vec![
            magnitude_service_contracts::models::ModelFileRelationship::ProjectorFor {
                projector_file_id: projector.id.clone(),
                weights_file_id: weights.id.clone(),
            },
        ];
        let found_id = crate::package_service::copy_model_id(&found, None).unwrap();
        assert_eq!(found_id.to_string(), "hf:test/model/model.gguf");

        // An external HF copy matching an Explore model is unified under the canonical `hf:` ID,
        // and the legacy `<base>:<variant>` ID resolves to that canonical ID.
        let mut configured = InventoryConfig::with_roots(store.clone(), cache.clone()).unwrap();
        configured.add_hugging_face_caches([hf_cache.clone()]);
        let definition = catalog_model(target.clone());
        configured.catalog_models = vec![definition.clone()];
        let manager = Arc::new(ManagedModelStore::open_unbounded(configured).await.unwrap());
        manager.ensure_installed_model_inventory().await.unwrap();
        let resolver = crate::model_domains::ModelDomainResolver::new(
            manager,
            RecommendableModelCatalog {
                models: vec![definition.clone()],
                diagnostics: Vec::new(),
            },
        );
        let legacy_catalog_id = crate::catalog::legacy_catalog_id_str(&definition);
        let canonical_catalog_id = crate::catalog::explore_model_id(&definition);
        assert_eq!(canonical_catalog_id, found_id);
        assert_eq!(
            resolver.resolve_model_id(found_id.as_str()).unwrap(),
            canonical_catalog_id
        );
        assert_eq!(
            resolver.resolve_model_id(&legacy_catalog_id).unwrap(),
            canonical_catalog_id
        );
        assert_eq!(
            resolver.explore_snapshot().unwrap().legacy_aliases.get(&legacy_catalog_id),
            Some(&canonical_catalog_id)
        );
        let locals = resolver.local_models_snapshot().unwrap();
        assert_eq!(locals.models.len(), 1);
        assert_eq!(locals.models[0].model_id, found_id);
        assert_eq!(locals.models[0].legacy_aliases, vec![legacy_catalog_id.clone()]);
        drop(resolver);

        // Hidden, the copy stays hidden under its canonical ID, and the legacy alias still
        // resolves to it so unhiding by legacy ID works.
        let mut hidden = InventoryConfig::with_roots(store.clone(), cache.clone()).unwrap();
        hidden.add_hugging_face_caches([hf_cache.clone()]);
        hidden.local_models.hidden = vec![found_id.clone()];
        hidden.catalog_models = vec![definition.clone()];
        let manager = Arc::new(ManagedModelStore::open_unbounded(hidden).await.unwrap());
        manager.ensure_installed_model_inventory().await.unwrap();
        let resolver = crate::model_domains::ModelDomainResolver::new(
            manager,
            RecommendableModelCatalog {
                models: vec![definition.clone()],
                diagnostics: Vec::new(),
            },
        );
        assert_eq!(
            resolver.resolve_model_id(found_id.as_str()).unwrap(),
            found_id
        );
        assert_eq!(
            resolver.resolve_model_id(&legacy_catalog_id).unwrap(),
            found_id
        );
        let locals = resolver.local_models_snapshot().unwrap();
        assert!(locals.models.is_empty());
        assert_eq!(locals.hidden.len(), 1);
        assert_eq!(locals.hidden[0].model_id, found_id);
        drop(resolver);
    }

    /// `huggingface_hub` without symlink support (Windows without Developer Mode, or
    /// `HF_HUB_DISABLE_SYMLINKS`) keeps a plain copy in the snapshot and no blob, so no blob name
    /// gives the file's Hub SHA-256. A copy at a catalog file's repository, commit and path, with its
    /// size and header digest, is that file: the catalog's exact target, not a second custom model.
    #[tokio::test]
    async fn plain_copy_layout_catalog_target_is_identified_by_its_hub_hash() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let cache = temporary.path().join("cache");
        let hf_cache = temporary.path().join("hub");
        let commit = "3d55fac80935ae6456986ad2384b5cbcc4d6c948";
        let repository_root = hf_cache.join("models--Owner--Model-GGUF");
        let snapshot = repository_root.join("snapshots").join(commit);
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(repository_root.join("refs")).unwrap();
        fs::write(repository_root.join("refs/main"), commit).unwrap();
        let file = snapshot.join("Model-Q4_K_M.gguf");
        write_minimal_gguf_with_string_metadata(&file, &[("general.name", "Model")]);
        let bytes = fs::read(&file).unwrap();
        let sha256 = format!("{:x}", Sha256::digest(&bytes));
        let header_digest = crate::gguf::inspect_complete(&file).unwrap().header_digest;

        let weights = ModelFile {
            id: ModelFileId(format!("file_{sha256}")),
            path: PathBuf::from("Model-Q4_K_M.gguf"),
            role: ModelFileRole::Weights,
            size_bytes: bytes.len() as u64,
            tensor_storage_bytes: None,
            sha256: sha256.clone(),
        };
        let target = ModelPackage {
            id: crate::package_service::canonical_package_id(std::slice::from_ref(&weights), &[]),
            source: ModelPackageSource::HuggingFace {
                repository: "owner/Model-GGUF".to_owned(),
                revision: commit.to_owned(),
            },
            files: vec![weights],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "unknown".to_owned(),
                maximum_context_length: None,
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        };
        let installed = |header_digests: BTreeMap<String, String>| {
            let (store, cache, hf_cache, target) = (
                store.clone(),
                cache.clone(),
                hf_cache.clone(),
                target.clone(),
            );
            async move {
                let mut configured = InventoryConfig::with_roots(store, cache).unwrap();
                configured.add_hugging_face_caches([hf_cache]);
                configured.catalog_models = vec![catalog_model(target)];
                configured.catalog_header_digests = header_digests;
                let manager = ManagedModelStore::open_unbounded(configured).await.unwrap();
                manager.ensure_installed_model_inventory().await.unwrap();
                manager.list_installed().await.unwrap().packages
            }
        };

        let packages = installed(BTreeMap::from([(sha256.clone(), header_digest)])).await;
        assert_eq!(packages.len(), 1);
        assert_eq!(packages[0].package.files[0].sha256, sha256);
        assert_eq!(packages[0].package.id, target.id);

        // A copy whose header differs from the catalog file's is not that file.
        let packages = installed(BTreeMap::from([(sha256.clone(), "0".repeat(64))])).await;
        assert_eq!(packages.len(), 1);
        assert_ne!(packages[0].package.files[0].sha256, sha256);
        assert_ne!(packages[0].package.id, target.id);
    }

    #[tokio::test]
    async fn completed_publication_updates_installed_snapshot_before_returning() {
        let temporary = tempfile::tempdir().unwrap();
        let model_path = temporary.path().join("active.gguf");
        write_minimal_gguf(&model_path);
        let manager = ManagedModelStore::open_unbounded(
            InventoryConfig::with_roots(
                temporary.path().join("store"),
                temporary.path().join("cache"),
            )
            .unwrap(),
        )
        .await
        .unwrap();

        manager
            .register_active_model(&model_path, None)
            .await
            .unwrap();

        assert_eq!(manager.list_installed().await.unwrap().packages.len(), 1);
    }

    #[tokio::test]
    async fn installed_package_reconciliation_refreshes_hugging_face_cache_after_startup() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("first.gguf"));

        let mut config =
            InventoryConfig::with_roots(store, temporary.path().join("cache")).unwrap();
        config.add_hugging_face_caches([hf_cache]);
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        assert_eq!(manager.list_installed().await.unwrap().packages.len(), 1);

        write_minimal_gguf_with_string_metadata(
            &source.join("second.gguf"),
            &[("general.name", "second")],
        );
        manager.ensure_installed_model_inventory().await.unwrap();
        let packages = manager.list_installed().await.unwrap().packages;

        assert_eq!(packages.len(), 2);
    }

    #[tokio::test]
    async fn installed_package_query_never_waits_for_reconciliation() {
        let temporary = tempfile::tempdir().unwrap();
        let manager = ManagedModelStore::open_unbounded(
            InventoryConfig::with_roots(
                temporary.path().join("store"),
                temporary.path().join("cache"),
            )
            .unwrap(),
        )
        .await
        .unwrap();
        let _reconciliation = manager.ensure_gate.lock().await;

        let snapshot = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            manager.list_installed(),
        )
        .await
        .expect("snapshot query must not wait for reconciliation")
        .unwrap();

        assert!(snapshot.packages.is_empty());
    }

    #[tokio::test]
    async fn structural_failure_isolated_to_the_affected_installed_model() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("working.gguf"));
        fs::write(source.join("broken.gguf"), b"not a gguf").unwrap();

        let mut config =
            InventoryConfig::with_roots(store, temporary.path().join("cache")).unwrap();
        config.add_hugging_face_caches([hf_cache]);
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();

        manager.ensure_installed_model_inventory().await.unwrap();
        let installed = manager.list_installed().await.unwrap();

        assert_eq!(installed.packages.len(), 2);
        assert_eq!(
            installed
                .packages
                .iter()
                .filter(|package| matches!(package.validation, PackageValidation::Valid))
                .count(),
            1,
        );
        assert_eq!(
            installed
                .packages
                .iter()
                .filter(|package| {
                    matches!(package.validation, PackageValidation::Invalid { .. })
                })
                .count(),
            1,
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn managed_download_publication_only_requires_structural_inspection() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let manager = ManagedModelStore::open_unbounded(
            InventoryConfig::with_roots(store.clone(), temporary.path().join("cache")).unwrap(),
        )
        .await
        .unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();

        let repository = "owner/repository";
        let commit = "a".repeat(40);
        let repository_root = store.join("hub").join(hf_repo_dir(repository));
        let snapshot = repository_root.join("snapshots").join(&commit);
        let blobs = repository_root.join("blobs");
        fs::create_dir_all(&snapshot).unwrap();
        fs::create_dir_all(&blobs).unwrap();
        let fixture = temporary.path().join("fixture.gguf");
        write_minimal_gguf(&fixture);
        let bytes = fs::read(&fixture).unwrap();
        let sha256 = format!("{:x}", Sha256::digest(&bytes));
        let content_identity = ContentIdentity::Sha256 {
            value: sha256.clone(),
        };
        let blob = blobs.join(blob_key(&content_identity));
        fs::write(&blob, &bytes).unwrap();
        let primary = snapshot.join("model.gguf");
        std::os::unix::fs::symlink(
            PathBuf::from("../../blobs").join(blob.file_name().unwrap()),
            &primary,
        )
        .unwrap();
        let components = vec![ModelComponent {
            path: PathBuf::from("model.gguf"),
            role: ComponentRole::Weights,
            size_bytes: u64::try_from(bytes.len()).unwrap(),
            content: ContentIdentity::Sha256 { value: sha256 },
            shard_index: None,
            relationship: None,
        }];
        let content = content_id(&components);
        let model_id = inventory_entry_id("magnitude-cache", &snapshot, &content);
        let ready_at = now();
        let model = build_model(
            model_id,
            content,
            ready_at,
            ready_at,
            ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.clone(),
                commit,
                metadata: None,
            },
            ModelLocation::MagnitudeCache {
                total_bytes: components
                    .iter()
                    .map(|component| component.size_bytes)
                    .sum(),
                components,
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &primary,
            true,
            &manager.cache,
        )
        .unwrap();
        let published = manager.complete_and_publish_model(model).await.unwrap();

        assert!(matches!(
            published.availability,
            ModelAvailability::Available { .. }
        ));
        assert!(matches!(
            published.properties,
            InventoryProperties::Inspected { .. }
        ));
    }

    #[cfg(unix)]
    #[test]
    fn discovers_case_insensitive_gguf_snapshot_links() {
        let temporary = tempfile::tempdir().unwrap();
        let blob = temporary.path().join("blob");
        write_minimal_gguf(&blob);
        let snapshot = temporary.path().join("snapshot");
        fs::create_dir(&snapshot).unwrap();
        std::os::unix::fs::symlink(&blob, snapshot.join("MODEL.GGUF")).unwrap();

        let groups = discover_groups(
            &snapshot,
            &temporary
                .path()
                .canonicalize()
                .expect("canonical temporary root"),
            LinkedFiles::WithinRoot,
            ProjectorScope::WithinRepository(&snapshot),
            &ModelCache::new(&temporary.path().join("cache")).unwrap(),
            &RecognizedArchitectures::default(),
            &BTreeMap::new(),
            &mut UnreadableDirectories::new(),
        )
        .unwrap();

        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].paths[0], snapshot.join("MODEL.GGUF"));
    }

    /// A file a download tool is still writing (llama.cpp and browsers name it `*-partial.gguf`)
    /// is never a model: the watcher ignores its removal, so discovering it would leave it stale.
    #[test]
    fn partial_downloads_named_gguf_are_not_discovered() {
        let temporary = tempfile::tempdir().unwrap();
        let folder = temporary.path().join("models");
        fs::create_dir(&folder).unwrap();
        write_minimal_gguf(&folder.join("model.gguf"));
        write_minimal_gguf(&folder.join("other.gguf-partial.gguf"));
        write_minimal_gguf(&folder.join("third-partial.gguf"));

        let groups = discover_groups(
            &folder,
            &folder,
            LinkedFiles::WithinRoot,
            ProjectorScope::SameDirectory,
            &ModelCache::new(&temporary.path().join("cache")).unwrap(),
            &RecognizedArchitectures::default(),
            &BTreeMap::new(),
            &mut UnreadableDirectories::new(),
        )
        .unwrap();

        assert_eq!(
            groups
                .iter()
                .map(|group| group.paths.clone())
                .collect::<Vec<_>>(),
            vec![vec![folder.join("model.gguf")]]
        );
    }

    #[test]
    fn groups_files_by_header_role_not_by_name() {
        use crate::test_gguf::{
            write_dflash_drafter, write_model, write_mtp_model, write_projector,
        };
        let temporary = tempfile::tempdir().unwrap();
        let cache = ModelCache::new(&temporary.path().join("cache")).unwrap();
        let models = temporary.path().join("models");
        write_model(&models.join("laguna-s-2.1-Q4_K_M.gguf"), "laguna");
        write_dflash_drafter(&models.join("unlabelled-companion.gguf"), "drafter");
        write_mtp_model(&models.join("Qwen3.6-MTP-Q4_K_M.gguf"), "qwen mtp");
        write_projector(&models.join("vision.gguf"), "projector");
        fs::write(models.join("partial.gguf.part"), b"partial").unwrap();
        fs::write(models.join(".hidden.gguf"), b"resource fork").unwrap();

        let groups = discover_groups(
            &models,
            &models,
            LinkedFiles::WithinRoot,
            ProjectorScope::SameDirectory,
            &cache,
            &crate::test_gguf::engine_architectures(),
            &BTreeMap::new(),
            &mut UnreadableDirectories::new(),
        )
        .unwrap();

        let names = groups
            .iter()
            .map(|group| {
                (
                    group.paths[0]
                        .file_name()
                        .unwrap()
                        .to_str()
                        .unwrap()
                        .to_owned(),
                    group.projector.as_ref().map(|projector| {
                        projector.file_name().unwrap().to_str().unwrap().to_owned()
                    }),
                )
            })
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            names,
            BTreeMap::from([
                (
                    "Qwen3.6-MTP-Q4_K_M.gguf".to_owned(),
                    Some("vision.gguf".to_owned())
                ),
                (
                    "laguna-s-2.1-Q4_K_M.gguf".to_owned(),
                    Some("vision.gguf".to_owned())
                ),
                ("unlabelled-companion.gguf".to_owned(), None),
            ])
        );
    }

    #[test]
    fn declared_projector_wins_over_directory_guess() {
        use crate::test_gguf::{write_model, write_projector};
        let temporary = tempfile::tempdir().unwrap();
        let cache = ModelCache::new(&temporary.path().join("cache")).unwrap();
        let models = temporary.path().join("models");
        write_model(&models.join("model.gguf"), "model");
        write_projector(&models.join("mmproj-f16.gguf"), "f16");
        write_projector(&models.join("mmproj-q8.gguf"), "q8");

        let undeclared = discover_groups(
            &models,
            &models,
            LinkedFiles::WithinRoot,
            ProjectorScope::SameDirectory,
            &cache,
            &RecognizedArchitectures::default(),
            &BTreeMap::new(),
            &mut UnreadableDirectories::new(),
        )
        .unwrap();
        assert_eq!(
            undeclared[0].projector, None,
            "two projectors are ambiguous"
        );

        let declared = BTreeMap::from([(models.join("model.gguf"), models.join("mmproj-q8.gguf"))]);
        let groups = discover_groups(
            &models,
            &models,
            LinkedFiles::WithinRoot,
            ProjectorScope::SameDirectory,
            &cache,
            &RecognizedArchitectures::default(),
            &declared,
            &mut UnreadableDirectories::new(),
        )
        .unwrap();
        assert_eq!(groups[0].projector, Some(models.join("mmproj-q8.gguf")));
    }

    /// Writes a blob into a Hugging Face cache repository's `blobs/` and links `relative` inside
    /// `snapshots/<commit>/` to it, returning `(sha256, size_bytes)`.
    #[cfg(unix)]
    fn write_hf_blob_link(
        repo_root: &Path,
        commit: &str,
        relative: &str,
        bytes: &[u8],
    ) -> (String, u64) {
        let sha256 = format!("{:x}", Sha256::digest(bytes));
        let blobs = repo_root.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join(&sha256), bytes).unwrap();
        let entry = repo_root.join("snapshots").join(commit).join(relative);
        fs::create_dir_all(entry.parent().unwrap()).unwrap();
        let depth = Path::new(relative).components().count();
        let mut target = PathBuf::new();
        for _ in 0..depth {
            target.push("..");
        }
        target.push("..");
        target.push("blobs");
        target.push(&sha256);
        std::os::unix::fs::symlink(target, &entry).unwrap();
        (sha256, bytes.len() as u64)
    }

    /// Builds a catalog `ModelPackage` for a two-shard subdirectory model paired with a root
    /// projector.
    fn sharded_vlm_catalog_package(
        repository: &str,
        commit: &str,
        shard1: (&str, &str, u64),
        shard2: (&str, &str, u64),
        projector: (&str, &str, u64),
    ) -> ModelPackage {
        let shard1_file = ModelFile {
            id: ModelFileId(format!("file_{}", shard1.1)),
            path: PathBuf::from(shard1.0),
            role: ModelFileRole::Weights,
            size_bytes: shard1.2,
            tensor_storage_bytes: None,
            sha256: shard1.1.to_owned(),
        };
        let shard2_file = ModelFile {
            id: ModelFileId(format!("file_{}", shard2.1)),
            path: PathBuf::from(shard2.0),
            role: ModelFileRole::Weights,
            size_bytes: shard2.2,
            tensor_storage_bytes: None,
            sha256: shard2.1.to_owned(),
        };
        let projector_file = ModelFile {
            id: ModelFileId(format!("file_{}", projector.1)),
            path: PathBuf::from(projector.0),
            role: ModelFileRole::Projector,
            size_bytes: projector.2,
            tensor_storage_bytes: None,
            sha256: projector.1.to_owned(),
        };
        let mut files = vec![shard1_file.clone(), shard2_file.clone(), projector_file.clone()];
        files.sort_by(|left, right| left.path.cmp(&right.path));
        let mut relationships = vec![
            ModelFileRelationship::Shard {
                file_id: shard1_file.id.clone(),
                index: 1,
                count: 2,
            },
            ModelFileRelationship::Shard {
                file_id: shard2_file.id.clone(),
                index: 2,
                count: 2,
            },
            ModelFileRelationship::ProjectorFor {
                projector_file_id: projector_file.id.clone(),
                weights_file_id: shard1_file.id.clone(),
            },
        ];
        relationships.sort_by_key(|relationship| format!("{relationship:?}"));
        ModelPackage {
            id: crate::package_service::canonical_package_id(&files, &relationships),
            source: ModelPackageSource::HuggingFace {
                repository: repository.to_owned(),
                revision: commit.to_owned(),
            },
            files,
            relationships,
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "llama".to_owned(),
                maximum_context_length: None,
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn external_hf_subdir_shards_pair_with_single_root_projector_for_custom_and_catalog_models() {
        use crate::test_gguf::{Meta, gguf_bytes};
        use magnitude_service_contracts::models::LocalModelState;

        let temporary = tempfile::tempdir().unwrap();
        let hf_cache = temporary.path().join("hf");
        let repository = "unsloth/DeepSeek-V4.1-Flash-1017-GGUF";
        let commit = "1".repeat(40);
        let repo_root = hf_cache.join(hf_repo_dir(repository));
        fs::create_dir_all(repo_root.join("refs")).unwrap();
        fs::write(repo_root.join("refs/main"), &commit).unwrap();

        let shard1_path = "UD-IQ3_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ3_XXS-00001-of-00002.gguf";
        let shard2_path = "UD-IQ3_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ3_XXS-00002-of-00002.gguf";
        let projector_path = "mmproj-BF16.gguf";
        let shard1_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("DeepSeek-V4.1-Flash")),
            ],
            &["token_embd.weight", "blk.0.attn_q.weight"],
        );
        let shard2_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("DeepSeek-V4.1-Flash")),
            ],
            &["blk.1.attn_q.weight"],
        );
        let projector_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("clip")),
                ("general.name", Meta::Str("mmproj-bf16")),
            ],
            &["v.patch_embd.weight"],
        );
        let (shard1_sha, shard1_size) = write_hf_blob_link(&repo_root, &commit, shard1_path, &shard1_bytes);
        let (shard2_sha, shard2_size) = write_hf_blob_link(&repo_root, &commit, shard2_path, &shard2_bytes);
        let (proj_sha, proj_size) = write_hf_blob_link(&repo_root, &commit, projector_path, &projector_bytes);

        // 1. Custom model (no catalog entry): still pairs the sole root projector.
        let mut custom_config = InventoryConfig::with_roots(
            temporary.path().join("store-custom"),
            temporary.path().join("cache-custom"),
        )
        .unwrap();
        custom_config.add_hugging_face_caches([hf_cache.clone()]);
        let custom_store = ManagedModelStore::open_unbounded(custom_config).await.unwrap();
        custom_store.ensure_installed_model_inventory().await.unwrap();
        let custom_packages = custom_store.list_installed().await.unwrap().packages;
        assert_eq!(custom_packages.len(), 1);
        assert!(
            custom_packages[0]
                .package
                .files
                .iter()
                .any(|file| file.role == ModelFileRole::Projector
                    && file.path == Path::new(projector_path)),
            "custom sharded VLM in HF cache must pair root mmproj: {:?}",
            custom_packages[0].package.files
        );
        assert_eq!(custom_packages[0].validation, PackageValidation::Valid);

        // 2. Catalog model: exact target is matched with its projector and has no missing Projector.
        let target = sharded_vlm_catalog_package(
            repository,
            &commit,
            (shard1_path, &shard1_sha, shard1_size),
            (shard2_path, &shard2_sha, shard2_size),
            (projector_path, &proj_sha, proj_size),
        );
        let definition = catalog_model(target.clone());
        let mut catalog_config = InventoryConfig::with_roots(
            temporary.path().join("store-catalog"),
            temporary.path().join("cache-catalog"),
        )
        .unwrap();
        catalog_config.add_hugging_face_caches([hf_cache]);
        catalog_config.catalog_models = vec![definition.clone()];
        let manager = Arc::new(ManagedModelStore::open_unbounded(catalog_config).await.unwrap());
        manager.ensure_installed_model_inventory().await.unwrap();
        let packages = manager.list_installed().await.unwrap().packages;
        assert_eq!(packages.len(), 1);
        assert_eq!(packages[0].package.id, target.id);
        let resolver = crate::model_domains::ModelDomainResolver::new(
            manager,
            RecommendableModelCatalog {
                models: vec![definition],
                diagnostics: Vec::new(),
            },
        );
        let snapshot = resolver.local_models_snapshot().unwrap();
        assert_eq!(snapshot.models.len(), 1);
        assert!(matches!(snapshot.models[0].state, LocalModelState::Ready { .. }));
        assert!(
            snapshot.models[0]
                .projector
                .as_ref()
                .is_some_and(|file| file.path.ends_with(projector_path)),
            "external sharded VLM with root mmproj must pair its projector: {:?}",
            snapshot.models[0].projector
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn external_hf_subdir_shards_pair_with_declared_catalog_projector_among_multiple_root_projectors_case_insensitively() {
        use crate::test_gguf::{Meta, gguf_bytes};
        use magnitude_service_contracts::models::{
            AddedModel, HuggingFaceArtifactSelector, HuggingFaceRepositoryId, LocalModelState,
        };

        let temporary = tempfile::tempdir().unwrap();
        let hf_cache = temporary.path().join("hf");
        // Disk uses mixed case while catalog/added declarations use lowercase owner.
        let disk_repository = "Unsloth/DeepSeek-V4.1-Flash-1017-GGUF";
        let catalog_repository = "unsloth/DeepSeek-V4.1-Flash-1017-GGUF";
        let commit = "2".repeat(40);
        let repo_root = hf_cache.join(hf_repo_dir(disk_repository));
        fs::create_dir_all(repo_root.join("refs")).unwrap();
        fs::write(repo_root.join("refs/main"), &commit).unwrap();

        let shard1_path = "UD-IQ3_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ3_XXS-00001-of-00002.gguf";
        let shard2_path = "UD-IQ3_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ3_XXS-00002-of-00002.gguf";
        let bf16_path = "mmproj-BF16.gguf";
        let f16_path = "mmproj-F16.gguf";
        let shard1_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("DeepSeek-V4.1-Flash")),
            ],
            &["token_embd.weight", "blk.0.attn_q.weight"],
        );
        let shard2_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("DeepSeek-V4.1-Flash")),
            ],
            &["blk.1.attn_q.weight"],
        );
        let bf16_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("clip")),
                ("general.name", Meta::Str("mmproj-bf16")),
            ],
            &["v.patch_embd.weight"],
        );
        let f16_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("clip")),
                ("general.name", Meta::Str("mmproj-f16")),
            ],
            &["v.patch_embd.weight"],
        );
        let (shard1_sha, shard1_size) = write_hf_blob_link(&repo_root, &commit, shard1_path, &shard1_bytes);
        let (shard2_sha, shard2_size) = write_hf_blob_link(&repo_root, &commit, shard2_path, &shard2_bytes);
        let (bf16_sha, bf16_size) = write_hf_blob_link(&repo_root, &commit, bf16_path, &bf16_bytes);
        write_hf_blob_link(&repo_root, &commit, f16_path, &f16_bytes);

        // 1. Catalog model disambiguates between mmproj-BF16.gguf and mmproj-F16.gguf despite repo case difference.
        let target = sharded_vlm_catalog_package(
            catalog_repository,
            &commit,
            (shard1_path, &shard1_sha, shard1_size),
            (shard2_path, &shard2_sha, shard2_size),
            (bf16_path, &bf16_sha, bf16_size),
        );
        let definition = catalog_model(target.clone());
        let mut config = InventoryConfig::with_roots(
            temporary.path().join("store-catalog"),
            temporary.path().join("cache-catalog"),
        )
        .unwrap();
        config.add_hugging_face_caches([hf_cache.clone()]);
        config.catalog_models = vec![definition.clone()];
        let manager = Arc::new(ManagedModelStore::open_unbounded(config).await.unwrap());
        manager.ensure_installed_model_inventory().await.unwrap();
        let packages = manager.list_installed().await.unwrap().packages;
        assert_eq!(packages.len(), 1);
        assert_eq!(packages[0].package.id, target.id);
        let resolver = crate::model_domains::ModelDomainResolver::new(
            manager,
            RecommendableModelCatalog {
                models: vec![definition],
                diagnostics: Vec::new(),
            },
        );
        let snapshot = resolver.local_models_snapshot().unwrap();
        assert_eq!(snapshot.models.len(), 1);
        assert!(matches!(snapshot.models[0].state, LocalModelState::Ready { .. }));
        assert!(
            snapshot.models[0]
                .projector
                .as_ref()
                .is_some_and(|file| file.path.ends_with(bf16_path)),
            "declared catalog projector must pair across multiple root projectors: {:?}",
            snapshot.models[0].projector
        );

        // 2. AddedModel declaration also matches repository case-insensitively and disambiguates.
        let mut added_config = InventoryConfig::with_roots(
            temporary.path().join("store-added"),
            temporary.path().join("cache-added"),
        )
        .unwrap();
        added_config.add_hugging_face_caches([hf_cache]);
        added_config.local_models.added.push(AddedModel {
            repository: HuggingFaceRepositoryId::new(catalog_repository).unwrap(),
            path: HuggingFaceArtifactSelector::new(shard1_path).unwrap(),
            revision: commit,
            projector: Some(f16_path.to_owned()),
        });
        let added_store = ManagedModelStore::open_unbounded(added_config).await.unwrap();
        added_store.ensure_installed_model_inventory().await.unwrap();
        let added_packages = added_store.list_installed().await.unwrap().packages;
        assert_eq!(added_packages.len(), 1);
        assert!(
            added_packages[0]
                .package
                .files
                .iter()
                .any(|file| file.role == ModelFileRole::Projector
                    && file.path == Path::new(f16_path)),
            "added model must pair declared projector case-insensitively: {:?}",
            added_packages[0].package.files
        );
    }

    #[test]
    fn parses_hugging_face_cache_repository_directory() {
        assert_eq!(
            parse_hf_repo_dir("models--Qwen--Qwen3"),
            Some("Qwen/Qwen3".to_owned())
        );
        assert_eq!(parse_hf_repo_dir("datasets--owner--name"), None);
    }

    #[tokio::test]
    async fn list_is_complete_shared_and_reuses_inspection_evidence() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("model.gguf"));

        let mut config = InventoryConfig::with_roots(store.clone(), cache_root.clone()).unwrap();
        config.add_hugging_face_caches([hf_cache]);
        let manager = ManagedModelStore::open_unbounded(config.clone()).await.unwrap();
        assert!(manager.models.read().unwrap().is_empty());
        manager.ensure_model_inventory().await.unwrap();
        let (first, second) = tokio::join!(manager.list(), manager.list());
        let first = first.unwrap();
        assert_eq!(first, second.unwrap());
        assert_eq!(first.len(), 1);
        assert!(matches!(
            first[0].availability,
            ModelAvailability::Available { .. }
        ));
        assert!(matches!(
            first[0].properties,
            InventoryProperties::Inspected { .. }
        ));
        let persisted_bytes = fs::read(cache_root.join("indexes/inventory.json")).unwrap();
        let persisted: serde_json::Value = serde_json::from_slice(&persisted_bytes).unwrap();
        assert!(persisted.get("version").is_none());

        fs::remove_file(source.join("model.gguf")).unwrap();
        let reopened = ManagedModelStore::open_unbounded(config.clone())
            .await
            .unwrap();
        let warm = reopened.list().await.unwrap();
        assert!(warm.is_empty());
        reopened.ensure_model_inventory().await.unwrap();
        assert!(reopened.list().await.unwrap().is_empty());

        // A changed identity is the only candidate enriched on the next reconciliation.
        write_minimal_gguf(&source.join("model.gguf"));
        fs::OpenOptions::new()
            .append(true)
            .open(source.join("model.gguf"))
            .unwrap()
            .write_all(&[0])
            .unwrap();
        reopened.ensure_model_inventory().await.unwrap();
        let changed = reopened.list().await.unwrap();
        assert_eq!(changed.len(), 1);
    }

    #[tokio::test]
    async fn an_inspection_persisted_under_earlier_rules_is_derived_again() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("model.gguf"));
        let mut config = InventoryConfig::with_roots(store, cache_root.clone()).unwrap();
        config.add_hugging_face_caches([hf_cache]);
        ManagedModelStore::open_unbounded(config.clone())
            .await
            .unwrap()
            .ensure_installed_model_inventory()
            .await
            .unwrap();

        // Rewrite what an install under earlier rules left: the inventory entry, its evidence and
        // the inspection index, all keyed without the rules and labelled by them.
        let index_path = cache_root.join("indexes/inventory.json");
        let mut index: serde_json::Value =
            serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
        let (id, model) = index["models"]
            .as_object_mut()
            .unwrap()
            .iter_mut()
            .next()
            .unwrap();
        let id = id.clone();
        model["properties"]["quantization"] = serde_json::json!("IQ2_XS");
        let stale: InventoryModel = serde_json::from_value(model.clone()).unwrap();
        let earlier_key =
            serde_json::to_string(&(&stale.content_id.0, "model.gguf")).unwrap();
        index["evidence"][&id]["metadata_key"] = serde_json::json!(earlier_key);
        fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
        ModelCache::new(&cache_root).unwrap().write_index(
            ModelIndexKind::InventoryMetadata,
            &earlier_key,
            &CachedModelMetadata {
                name: stale.name.clone(),
                properties: stale.properties.clone(),
                supported_parameters: Vec::new(),
            },
        );

        let reopened = ManagedModelStore::open_unbounded(config).await.unwrap();
        reopened.ensure_installed_model_inventory().await.unwrap();
        let current = gguf::inspect_complete(&source.join("model.gguf"))
            .unwrap()
            .quantization;
        let models = reopened.list().await.unwrap();
        assert!(matches!(
            &models[0].properties,
            InventoryProperties::Inspected { quantization, .. } if *quantization == current
        ));
        let packages = reopened.installed_packages_response().unwrap().packages;
        assert_eq!(
            packages[0].package.properties.quantization,
            current.unwrap_or_else(|| "unknown".to_owned())
        );
    }

    /// The store roots whose managed scan fails, so a test can fail a scan by a means no
    /// privilege bypasses (a directory's mode does not stop root). Keyed by root, so tests
    /// running in parallel never see each other's failures.
    static FAILING_SCANS: std::sync::Mutex<BTreeSet<PathBuf>> = std::sync::Mutex::new(BTreeSet::new());

    pub(super) fn failing_scan(root: &Path) -> Result<(), InventoryError> {
        if FAILING_SCANS.lock().unwrap().contains(root) {
            return Err(InventoryError::Io("a managed scan failed by its test".to_owned()));
        }
        Ok(())
    }

    #[tokio::test]
    async fn startup_reconciliation_retries_after_a_scan_failure() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        fs::create_dir_all(store.join("hub/models--owner--model/snapshots")).unwrap();
        FAILING_SCANS.lock().unwrap().insert(store.clone());

        let config =
            InventoryConfig::with_roots(store.clone(), temporary.path().join("cache")).unwrap();
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();

        // Keep the scan failing beyond the first retry boundary. A one-shot startup
        // reconciliation would have exited permanently before the scan recovers.
        tokio::time::sleep(BACKGROUND_RECONCILIATION_RETRY_DELAY.saturating_mul(2)).await;
        assert!(
            !manager
                .installed_packages_response()
                .unwrap()
                .reconciliation_complete
        );
        FAILING_SCANS.lock().unwrap().remove(&store);

        tokio::time::timeout(
            BACKGROUND_RECONCILIATION_RETRY_DELAY.saturating_mul(3),
            async {
                loop {
                    if manager
                        .installed_packages_response()
                        .unwrap()
                        .reconciliation_complete
                    {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            },
        )
        .await
        .expect("background reconciliation should recover");
    }

    #[tokio::test]
    async fn malformed_index_entry_is_isolated_from_other_candidates() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let (hf_cache, source) = create_hf_snapshot(temporary.path());
        write_minimal_gguf(&source.join("first.gguf"));
        write_minimal_gguf(&source.join("second.gguf"));

        let mut config = InventoryConfig::with_roots(store.clone(), cache_root.clone()).unwrap();
        config.add_hugging_face_caches([hf_cache]);
        let manager = ManagedModelStore::open_unbounded(config.clone()).await.unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();
        assert_eq!(manager.list().await.unwrap().len(), 2);

        let index_path = cache_root.join("indexes/inventory.json");
        let mut index: serde_json::Value =
            serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
        let models = index
            .get_mut("models")
            .and_then(serde_json::Value::as_object_mut)
            .unwrap();
        let malformed_id = models.keys().next().unwrap().clone();
        models.insert(malformed_id, serde_json::json!({ "invalid": true }));
        fs::write(&index_path, serde_json::to_vec_pretty(&index).unwrap()).unwrap();

        let reopened = ManagedModelStore::open_unbounded(config.clone())
            .await
            .unwrap();
        reopened.ensure_installed_model_inventory().await.unwrap();
        assert_eq!(reopened.list().await.unwrap().len(), 2);

        let metadata_dir = cache_root.join("indexes/inventory/model-metadata");
        let one_metadata = fs::read_dir(&metadata_dir)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        fs::write(one_metadata, b"not json").unwrap();
        fs::write(&index_path, b"not json").unwrap();
        let corrupted = ManagedModelStore::open_unbounded(config.clone())
            .await
            .unwrap();
        corrupted.ensure_installed_model_inventory().await.unwrap();
        assert_eq!(corrupted.list().await.unwrap().len(), 2);

        fs::remove_file(&index_path).unwrap();
        fs::create_dir(&index_path).unwrap();
        let uncached = ManagedModelStore::open_unbounded(config).await.unwrap();
        uncached.ensure_installed_model_inventory().await.unwrap();
        assert_eq!(uncached.list().await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn complete_and_remove_published_models_preserve_concurrent_downloading_entries() {
        let temporary = tempfile::tempdir().unwrap();
        let store = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let model_file = temporary.path().join("published.gguf");
        write_minimal_gguf(&model_file);

        let config = InventoryConfig::with_roots(store, cache_root).unwrap();
        let manager = ManagedModelStore::open_unbounded(config).await.unwrap();

        let downloading_id = InventoryEntryId("mdl_downloading_concurrent".to_owned());
        let downloading_model = InventoryModel {
            id: downloading_id.clone(),
            content_id: content_id(&[]),
            created: 1,
            name: "owner/concurrent".to_owned(),
            supported_parameters: Vec::new(),
            availability: ModelAvailability::Downloading {
                operation_id: "op_1".to_owned(),
                stage: magnitude_service_contracts::DownloadStage::Downloading,
                completed_bytes: 5,
                total_bytes: 10,
                current_component: None,
                started_at: 1,
                updated_at: 1,
            },
            source: ModelSource::HuggingFace {
                repository: "owner/concurrent".to_owned(),
                requested_revision: "main".to_owned(),
                commit: "abc123".to_owned(),
                metadata: None,
            },
            location: ModelLocation::MagnitudeCache {
                components: Vec::new(),
                total_bytes: 10,
                integrity: Integrity::Unverified {
                    reason: "download_in_progress".to_owned(),
                },
            },
            properties: InventoryProperties::Pending,
            operations: Vec::new(),
            updated_at: 1,
        };
        manager
            .models
            .write()
            .unwrap()
            .insert(downloading_id.clone(), downloading_model);

        let published_id = manager
            .register_active_model(&model_file, Some("published"))
            .await
            .unwrap();
        {
            let models = manager.models.read().unwrap();
            assert!(models.contains_key(&published_id));
            assert!(
                models.contains_key(&downloading_id),
                "complete_and_publish_model must not clobber unrelated entries"
            );
        }

        manager
            .remove_published_models(std::slice::from_ref(&published_id))
            .await
            .unwrap();
        {
            let models = manager.models.read().unwrap();
            assert!(!models.contains_key(&published_id));
            assert!(
                models.contains_key(&downloading_id),
                "remove_published_models must not clobber unrelated entries"
            );
        }
    }

    /// The Hub metadata HTTP client configures bounded connect and request timeouts
    /// so unreachable endpoints fail promptly instead of stalling on OS TCP SYN retries.
    #[test]
    fn metadata_http_client_builds_with_bounded_timeouts() {
        assert!(HUB_HTTP_CONNECT_TIMEOUT >= std::time::Duration::from_secs(5));
        assert!(HUB_HTTP_CONNECT_TIMEOUT <= std::time::Duration::from_secs(30));
        assert!(HUB_HTTP_REQUEST_TIMEOUT >= HUB_HTTP_CONNECT_TIMEOUT);
        assert!(HUB_HTTP_REQUEST_TIMEOUT <= std::time::Duration::from_secs(120));
        let _client = build_metadata_http_client().expect("metadata http client builds");
    }

    #[test]
    fn collect_gguf_skips_volume_system_dirs_and_dot_dirs() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path();
        let good = root.join("models").join("valid.gguf");
        fs::create_dir_all(good.parent().unwrap()).unwrap();
        fs::write(&good, b"gguf").unwrap();

        for ignored_dir in [
            "$RECYCLE.BIN",
            "System Volume Information",
            "$WinREAgent",
            "Config.Msi",
            "Recovery",
            "lost+found",
            ".Spotlight-V100",
            ".Trashes",
        ] {
            let dir = root.join(ignored_dir);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("ignored.gguf"), b"gguf").unwrap();
        }

        let mut files = Vec::new();
        let mut unreadable = UnreadableDirectories::new();
        collect_gguf(
            root,
            &stable_path(root),
            LinkedFiles::Anywhere,
            0,
            &mut files,
            &mut unreadable,
        );
        assert_eq!(files, vec![good]);
        assert!(unreadable.is_empty());
    }

    #[test]
    fn collect_gguf_enforces_total_visited_entry_bound() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path();
        for idx in 0..20 {
            fs::write(root.join(format!("file-{idx:02}.txt")), b"x").unwrap();
        }
        // Sorted after all `file-*.txt` entries, so a cap of 5 visited entries must stop before
        // reaching `zzz-model.gguf`.
        fs::write(root.join("zzz-model.gguf"), b"gguf").unwrap();

        let mut visited = 0;
        let mut files = Vec::new();
        let mut unreadable = UnreadableDirectories::new();
        collect_gguf_bounded(
            root,
            &stable_path(root),
            LinkedFiles::Anywhere,
            0,
            5,
            &mut visited,
            &mut files,
            &mut unreadable,
        );
        assert_eq!(visited, 5);
        assert!(files.is_empty());
        assert!(unreadable.is_empty());
    }

    #[test]
    fn validate_local_models_rejects_out_of_range_sampling_defaults() {
        use magnitude_service_contracts::models::{SamplingAttachment, SamplingParameters};

        let model_id: ModelId = "hf:owner/repo/model-Q4_K_M.gguf".parse().unwrap();
        let bad_cases = [
            SamplingParameters {
                temperature: Some(2.5),
                ..SamplingParameters::default()
            },
            SamplingParameters {
                temperature: Some(f32::NAN),
                ..SamplingParameters::default()
            },
            SamplingParameters {
                top_p: Some(0.0),
                ..SamplingParameters::default()
            },
            SamplingParameters {
                top_k: Some((1 << 24) + 1),
                ..SamplingParameters::default()
            },
            SamplingParameters {
                min_p: Some(-0.1),
                ..SamplingParameters::default()
            },
            SamplingParameters {
                repetition_penalty: Some(0.0),
                ..SamplingParameters::default()
            },
            SamplingParameters {
                presence_penalty: Some(2.5),
                ..SamplingParameters::default()
            },
            SamplingParameters {
                frequency_penalty: Some(-2.5),
                ..SamplingParameters::default()
            },
        ];
        for sampling in bad_cases {
            let configuration = LocalModelsConfiguration {
                sampling: vec![SamplingAttachment {
                    model_id: model_id.clone(),
                    sampling,
                }],
                ..LocalModelsConfiguration::default()
            };
            assert!(
                matches!(
                    validate_local_models(&configuration),
                    Err(InventoryError::InvalidRequest(_))
                ),
                "expected InvalidRequest for {sampling:?}"
            );
        }

        let valid = LocalModelsConfiguration {
            sampling: vec![SamplingAttachment {
                model_id,
                sampling: SamplingParameters {
                    temperature: Some(0.7),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    min_p: Some(0.05),
                    repetition_penalty: Some(1.15),
                    presence_penalty: Some(0.5),
                    frequency_penalty: Some(-0.5),
                },
            }],
            ..LocalModelsConfiguration::default()
        };
        assert!(validate_local_models(&valid).is_ok());
    }

    #[tokio::test]
    async fn configure_local_models_updates_sampling_defaults_live_without_rescan() {
        use magnitude_service_contracts::models::{SamplingAttachment, SamplingParameters};

        let temporary = tempfile::tempdir().unwrap();
        let store = ManagedModelStore::open_unbounded(
            InventoryConfig::with_roots(
                temporary.path().join("models"),
                temporary.path().join("cache"),
            )
            .unwrap(),
        )
        .await
        .unwrap();
        let model_id: ModelId = "local:my-model-q4_k_m:9f2c1a7b3e04".parse().unwrap();
        let relabeled: ModelId = "local:renamed-label:9f2c1a7b3e04".parse().unwrap();
        assert_eq!(store.sampling_defaults(&model_id), SamplingParameters::default());

        let configured = SamplingParameters {
            temperature: Some(0.65),
            repetition_penalty: Some(1.12),
            ..SamplingParameters::default()
        };
        let inventory_changed = store
            .configure_local_models(LocalModelsConfiguration {
                sampling: vec![SamplingAttachment {
                    model_id: model_id.clone(),
                    sampling: configured,
                }],
                ..LocalModelsConfiguration::default()
            })
            .await
            .unwrap();
        assert!(!inventory_changed);
        assert_eq!(store.sampling_defaults(&model_id), configured);
        assert_eq!(store.sampling_defaults(&relabeled), configured);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn projector_only_download_merges_into_existing_managed_weights_live() {
        use crate::test_gguf::{Meta, gguf_bytes};
        use magnitude_service_contracts::ComponentRelationship;
        use magnitude_service_contracts::models::{
            AddedModel, HuggingFaceArtifactSelector, HuggingFaceRepositoryId, LocalModelState,
        };

        let temporary = tempfile::tempdir().unwrap();
        let store_root = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let repository = "LiquidAI/LFM3-VL-2B-GGUF";
        let commit = "a".repeat(40);
        let weights_path = "LFM3-VL-2B-Q8_0.gguf";
        let projector_path = "mmproj-F16.gguf";

        let weights_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("LFM3-VL-2B")),
            ],
            &["token_embd.weight", "blk.0.attn_q.weight"],
        );
        let projector_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("clip")),
                ("general.name", Meta::Str("mmproj-f16")),
            ],
            &["v.patch_embd.weight"],
        );

        let mut config = InventoryConfig::with_roots(store_root.clone(), cache_root).unwrap();
        config.local_models.added.push(AddedModel {
            repository: HuggingFaceRepositoryId::new(repository.to_owned()).unwrap(),
            path: HuggingFaceArtifactSelector::new(weights_path.to_owned()).unwrap(),
            revision: commit.clone(),
            projector: Some(projector_path.to_owned()),
        });
        let manager = Arc::new(ManagedModelStore::open_unbounded(config).await.unwrap());
        manager.ensure_installed_model_inventory().await.unwrap();
        let resolver = crate::model_domains::ModelDomainResolver::new(
            Arc::clone(&manager),
            RecommendableModelCatalog {
                models: Vec::new(),
                diagnostics: Vec::new(),
            },
        );

        let repo_root = store_root.join("hub").join(hf_repo_dir(repository));
        let snapshot = repo_root.join("snapshots").join(&commit);

        // Step 1: weights-only download into managed snapshot.
        let (weights_sha, weights_size) =
            write_hf_blob_link(&repo_root, &commit, weights_path, &weights_bytes);
        let weights_component = ModelComponent {
            path: PathBuf::from(weights_path),
            role: ComponentRole::Weights,
            size_bytes: weights_size,
            content: ContentIdentity::Sha256 { value: weights_sha },
            shard_index: None,
            relationship: None,
        };
        let weights_content = content_id(std::slice::from_ref(&weights_component));
        let weights_id = inventory_entry_id("magnitude-cache", &snapshot, &weights_content);
        let weights_fallback = build_model(
            weights_id.clone(),
            weights_content,
            1,
            1,
            ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            ModelLocation::MagnitudeCache {
                total_bytes: weights_size,
                components: vec![weights_component],
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &snapshot.join(weights_path),
            true,
            &manager.cache,
        )
        .unwrap();
        manager
            .reconcile_managed_snapshot(repository, &commit, &weights_id, weights_fallback)
            .await
            .unwrap();

        let before = resolver.local_models_snapshot().unwrap();
        assert_eq!(before.models.len(), 1);
        assert!(before.models[0].projector.is_none());
        assert_eq!(before.models[0].size_bytes, weights_size);

        // Step 2: projector-only download into the SAME (repo, commit) snapshot — NO restart!
        let (proj_sha, proj_size) =
            write_hf_blob_link(&repo_root, &commit, projector_path, &projector_bytes);
        let proj_component = ModelComponent {
            path: PathBuf::from(projector_path),
            role: ComponentRole::Projector,
            size_bytes: proj_size,
            content: ContentIdentity::Sha256 { value: proj_sha },
            shard_index: None,
            relationship: None,
        };
        let proj_content = content_id(std::slice::from_ref(&proj_component));
        let proj_planned_id = inventory_entry_id("magnitude-cache", &snapshot, &proj_content);
        // Simulate run_download_inner inserting the Downloading placeholder before publishing.
        let proj_fallback = build_model(
            proj_planned_id.clone(),
            proj_content.clone(),
            2,
            2,
            ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            ModelLocation::MagnitudeCache {
                total_bytes: proj_size,
                components: vec![proj_component],
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &snapshot.join(projector_path),
            true,
            &manager.cache,
        )
        .unwrap();
        manager.models.write().unwrap().insert(
            proj_planned_id.clone(),
            InventoryModel {
                availability: ModelAvailability::Downloading {
                    operation_id: "op_proj".to_owned(),
                    stage: magnitude_service_contracts::DownloadStage::Downloading,
                    completed_bytes: proj_size,
                    total_bytes: proj_size,
                    current_component: Some(PathBuf::from(projector_path)),
                    started_at: 2,
                    updated_at: 2,
                },
                properties: InventoryProperties::Pending,
                ..proj_fallback.clone()
            },
        );

        let ready = manager
            .reconcile_managed_snapshot(repository, &commit, &proj_planned_id, proj_fallback)
            .await
            .unwrap();

        // Returned Ready model is the merged [weights, mmproj] entry with ProjectorFor.
        assert_ne!(ready.id, proj_planned_id);
        assert_ne!(ready.id, weights_id);
        assert_eq!(ready.location.components().len(), 2);
        assert!(ready.location.components().iter().any(|c| {
            c.role == ComponentRole::Projector
                && c.path == Path::new(projector_path)
                && matches!(
                    &c.relationship,
                    Some(ComponentRelationship::ProjectorFor { projector, model })
                        if projector == Path::new(projector_path) && model == Path::new(weights_path)
                )
        }));

        // In-memory self.models has exactly 1 merged entry, no stale weights-only or orphan clip.
        let in_memory = manager.models.read().unwrap();
        assert_eq!(in_memory.len(), 1);
        assert!(in_memory.contains_key(&ready.id));
        assert!(!in_memory.contains_key(&weights_id));
        assert!(!in_memory.contains_key(&proj_planned_id));
        drop(in_memory);

        // Durable inventory.json has exactly 1 merged entry, no orphan clip entry.
        let (persisted_models, _) = load_inventory_index(&manager.cache);
        assert_eq!(persisted_models.len(), 1);
        assert!(persisted_models.contains_key(&ready.id));
        assert!(!persisted_models.values().any(|model| {
            matches!(
                &model.properties,
                InventoryProperties::Inspected { architecture, .. }
                    if architecture.as_deref() == Some("clip")
            )
        }));

        // list_local immediately sees the attached projector and updated total size without restart.
        let after = resolver.local_models_snapshot().unwrap();
        assert_eq!(after.models.len(), 1);
        assert!(matches!(after.models[0].state, LocalModelState::Ready { .. }));
        assert!(
            after.models[0]
                .projector
                .as_ref()
                .is_some_and(|file| file.path.ends_with(projector_path)),
            "projector must be live-attached: {:?}",
            after.models[0].projector
        );
        assert_eq!(after.models[0].size_bytes, weights_size + proj_size);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn projector_only_download_attaches_to_all_sibling_quants_live() {
        use crate::test_gguf::{Meta, gguf_bytes};

        let temporary = tempfile::tempdir().unwrap();
        let store_root = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let repository = "LiquidAI/LFM3-VL-2B-GGUF";
        let commit = "b".repeat(40);
        let q8_path = "LFM3-VL-2B-Q8_0.gguf";
        let q4_path = "LFM3-VL-2B-Q4_K_M.gguf";
        let projector_path = "mmproj-F16.gguf";

        let q8_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("LFM3-VL-2B-Q8")),
            ],
            &["token_embd.weight"],
        );
        let q4_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("LFM3-VL-2B-Q4")),
            ],
            &["token_embd.weight", "blk.0.attn_q.weight"],
        );
        let projector_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("clip")),
                ("general.name", Meta::Str("mmproj-f16")),
            ],
            &["v.patch_embd.weight"],
        );

        let manager = Arc::new(
            ManagedModelStore::open_unbounded(
                InventoryConfig::with_roots(store_root.clone(), cache_root).unwrap(),
            )
            .await
            .unwrap(),
        );
        manager.ensure_installed_model_inventory().await.unwrap();
        let resolver = crate::model_domains::ModelDomainResolver::new(
            Arc::clone(&manager),
            RecommendableModelCatalog {
                models: Vec::new(),
                diagnostics: Vec::new(),
            },
        );

        let repo_root = store_root.join("hub").join(hf_repo_dir(repository));
        let snapshot = repo_root.join("snapshots").join(&commit);
        let _ = write_hf_blob_link(&repo_root, &commit, q8_path, &q8_bytes);
        let _ = write_hf_blob_link(&repo_root, &commit, q4_path, &q4_bytes);
        manager.rescan_model_inventory().await.unwrap();
        assert_eq!(manager.models.read().unwrap().len(), 2);

        // Download shared projector into the same snapshot and reconcile live.
        let (proj_sha, proj_size) =
            write_hf_blob_link(&repo_root, &commit, projector_path, &projector_bytes);
        let proj_component = ModelComponent {
            path: PathBuf::from(projector_path),
            role: ComponentRole::Projector,
            size_bytes: proj_size,
            content: ContentIdentity::Sha256 { value: proj_sha },
            shard_index: None,
            relationship: None,
        };
        let proj_content = content_id(std::slice::from_ref(&proj_component));
        let proj_planned_id = inventory_entry_id("magnitude-cache", &snapshot, &proj_content);
        let proj_fallback = build_model(
            proj_planned_id.clone(),
            proj_content,
            3,
            3,
            ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            ModelLocation::MagnitudeCache {
                total_bytes: proj_size,
                components: vec![proj_component],
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &snapshot.join(projector_path),
            true,
            &manager.cache,
        )
        .unwrap();

        manager
            .reconcile_managed_snapshot(repository, &commit, &proj_planned_id, proj_fallback)
            .await
            .unwrap();

        let in_memory = manager.models.read().unwrap();
        assert_eq!(in_memory.len(), 2);
        assert!(in_memory.values().all(|model| {
            model
                .location
                .components()
                .iter()
                .any(|c| c.role == ComponentRole::Projector && c.path == Path::new(projector_path))
        }));
        drop(in_memory);

        let (persisted_models, _) = load_inventory_index(&manager.cache);
        assert_eq!(persisted_models.len(), 2);

        let local = resolver.local_models_snapshot().unwrap();
        assert_eq!(local.models.len(), 2);
        assert!(local.models.iter().all(|model| {
            model
                .projector
                .as_ref()
                .is_some_and(|p| p.path.ends_with(projector_path))
        }));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reconcile_managed_snapshot_preserves_external_weights_catalog_projector() {
        use crate::test_gguf::{Meta, gguf_bytes};

        let temporary = tempfile::tempdir().unwrap();
        let hf_cache = temporary.path().join("external-hf");
        let store_root = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let repository = "owner/Catalog-VL-GGUF";
        let commit = "c".repeat(40);
        let weights_path = "Catalog-VL-Q4_K_M.gguf";
        let projector_path = "mmproj-F16.gguf";

        let weights_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("Catalog-VL")),
            ],
            &["token_embd.weight"],
        );
        let projector_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("clip")),
                ("general.name", Meta::Str("mmproj-f16")),
            ],
            &["v.patch_embd.weight"],
        );

        let ext_repo_root = hf_cache.join(hf_repo_dir(repository));
        fs::create_dir_all(ext_repo_root.join("refs")).unwrap();
        fs::write(ext_repo_root.join("refs/main"), &commit).unwrap();
        let (weights_sha, weights_size) =
            write_hf_blob_link(&ext_repo_root, &commit, weights_path, &weights_bytes);

        let managed_repo_root = store_root.join("hub").join(hf_repo_dir(repository));
        let managed_snapshot = managed_repo_root.join("snapshots").join(&commit);
        let proj_sha = format!("{:x}", Sha256::digest(&projector_bytes));
        let proj_size = u64::try_from(projector_bytes.len()).unwrap();
        let publish_managed_projector = || {
            let blobs = managed_repo_root.join("blobs");
            fs::create_dir_all(&blobs).unwrap();
            let blob = blobs.join(blob_key(&ContentIdentity::Sha256 {
                value: proj_sha.clone(),
            }));
            fs::write(&blob, &projector_bytes).unwrap();
            fs::create_dir_all(&managed_snapshot).unwrap();
            let link = managed_snapshot.join(projector_path);
            let _ = fs::remove_file(&link);
            std::os::unix::fs::symlink(&blob, &link).unwrap();
        };

        let weights_file_id = ModelFileId(format!("file_{weights_sha}"));
        let proj_file_id = ModelFileId(format!("file_{proj_sha}"));
        let files = vec![
            ModelFile {
                id: weights_file_id.clone(),
                path: PathBuf::from(weights_path),
                role: ModelFileRole::Weights,
                size_bytes: weights_size,
                tensor_storage_bytes: None,
                sha256: weights_sha,
            },
            ModelFile {
                id: proj_file_id.clone(),
                path: PathBuf::from(projector_path),
                role: ModelFileRole::Projector,
                size_bytes: proj_size,
                tensor_storage_bytes: None,
                sha256: proj_sha.clone(),
            },
        ];
        let relationships = vec![ModelFileRelationship::ProjectorFor {
            projector_file_id: proj_file_id,
            weights_file_id,
        }];
        let target = ModelPackage {
            id: crate::package_service::canonical_package_id(&files, &relationships),
            source: ModelPackageSource::HuggingFace {
                repository: repository.to_owned(),
                revision: commit.clone(),
            },
            files,
            relationships,
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "q4_k_m".to_owned(),
                quantization_name: "Q4_K_M".to_owned(),
                architecture: "llama".to_owned(),
                maximum_context_length: Some(8_192),
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        };
        let definition = catalog_model(target.clone());

        let mut config = InventoryConfig::with_roots(store_root, cache_root).unwrap();
        config.add_hugging_face_caches([hf_cache]);
        config.catalog_models = vec![definition.clone()];

        // Start with only external weights present (no managed projector yet).
        let manager = Arc::new(ManagedModelStore::open_unbounded(config).await.unwrap());
        manager.ensure_installed_model_inventory().await.unwrap();
        let resolver = crate::model_domains::ModelDomainResolver::new(
            Arc::clone(&manager),
            RecommendableModelCatalog {
                models: vec![definition],
                diagnostics: Vec::new(),
            },
        );
        assert!(resolver.local_models_snapshot().unwrap().models[0].projector.is_none());

        // Publish catalog projector package into MagnitudeCache and reconcile snapshot live.
        publish_managed_projector();
        let projector_package = catalog_projector_package(&target).unwrap();
        let proj_components = components_for_catalog_package(&projector_package).unwrap();
        let proj_content = content_id(&proj_components);
        let proj_planned_id =
            inventory_entry_id("magnitude-cache", &managed_snapshot, &proj_content);
        let proj_fallback = build_model(
            proj_planned_id.clone(),
            proj_content,
            4,
            4,
            ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            ModelLocation::MagnitudeCache {
                total_bytes: proj_size,
                components: proj_components,
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &managed_snapshot.join(projector_path),
            true,
            &manager.cache,
        )
        .unwrap();

        let ready = manager
            .reconcile_managed_snapshot(repository, &commit, &proj_planned_id, proj_fallback)
            .await
            .unwrap();
        assert_eq!(ready.id, proj_planned_id);

        // Both the external weights and the managed catalog projector survive, composing target.
        assert_eq!(manager.models.read().unwrap().len(), 2);
        let (persisted_models, _) = load_inventory_index(&manager.cache);
        assert_eq!(persisted_models.len(), 2);
        let catalog_installed = manager.catalog_packages_response().unwrap().packages;
        assert!(
            catalog_installed
                .iter()
                .any(|installed| installed.package.id == target.id),
            "composed catalog target must be present live: {catalog_installed:?}"
        );
        let (composed_package, resolved) = manager
            .composed_catalog_target(&target.id)
            .expect("composed catalog target resolves live");
        assert_eq!(composed_package.id, target.id);
        assert!(
            resolved.components.iter().any(|component| {
                component.role == ComponentRole::Projector
                    && component.path.ends_with(projector_path)
            }),
            "resolved composed target must include managed projector: {:?}",
            resolved.components
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn reconcile_managed_snapshot_preserves_unrelated_concurrent_downloading_entries() {
        use crate::test_gguf::{Meta, gguf_bytes};

        let temporary = tempfile::tempdir().unwrap();
        let store_root = temporary.path().join("store");
        let cache_root = temporary.path().join("cache");
        let repository = "owner/model-repo";
        let commit = "d".repeat(40);
        let weights_path = "model-Q8_0.gguf";
        let weights_bytes = gguf_bytes(
            &[
                ("general.architecture", Meta::Str("llama")),
                ("general.name", Meta::Str("Concurrent-Test")),
            ],
            &["token_embd.weight"],
        );

        let manager = ManagedModelStore::open_unbounded(
            InventoryConfig::with_roots(store_root.clone(), cache_root).unwrap(),
        )
        .await
        .unwrap();
        manager.ensure_installed_model_inventory().await.unwrap();

        let make_non_terminal = |id: &str, repo: &str, rev: &str, availability: ModelAvailability| {
            InventoryModel {
                id: InventoryEntryId(id.to_owned()),
                content_id: content_id(&[]),
                created: 1,
                name: repo.to_owned(),
                supported_parameters: Vec::new(),
                availability,
                source: ModelSource::HuggingFace {
                    repository: repo.to_owned(),
                    requested_revision: rev.to_owned(),
                    commit: rev.to_owned(),
                    metadata: None,
                },
                location: ModelLocation::MagnitudeCache {
                    components: Vec::new(),
                    total_bytes: 10,
                    integrity: Integrity::Unverified {
                        reason: "download_in_progress".to_owned(),
                    },
                },
                properties: InventoryProperties::Pending,
                operations: Vec::new(),
                updated_at: 1,
            }
        };
        let other_repo_dl = InventoryEntryId("mdl_other_repo_dl".to_owned());
        let same_repo_dl = InventoryEntryId("mdl_same_repo_dl".to_owned());
        let same_repo_interrupted = InventoryEntryId("mdl_same_repo_interrupted".to_owned());
        {
            let mut models = manager.models.write().unwrap();
            models.insert(
                other_repo_dl.clone(),
                make_non_terminal(
                    &other_repo_dl.0,
                    "owner/other-repo",
                    &"e".repeat(40),
                    ModelAvailability::Downloading {
                        operation_id: "op_other".to_owned(),
                        stage: magnitude_service_contracts::DownloadStage::Downloading,
                        completed_bytes: 1,
                        total_bytes: 10,
                        current_component: None,
                        started_at: 1,
                        updated_at: 1,
                    },
                ),
            );
            models.insert(
                same_repo_dl.clone(),
                make_non_terminal(
                    &same_repo_dl.0,
                    repository,
                    &commit,
                    ModelAvailability::Downloading {
                        operation_id: "op_same".to_owned(),
                        stage: magnitude_service_contracts::DownloadStage::Downloading,
                        completed_bytes: 2,
                        total_bytes: 10,
                        current_component: None,
                        started_at: 1,
                        updated_at: 1,
                    },
                ),
            );
            models.insert(
                same_repo_interrupted.clone(),
                make_non_terminal(
                    &same_repo_interrupted.0,
                    repository,
                    &commit,
                    ModelAvailability::Interrupted {
                        completed_bytes: 3,
                        total_bytes: 10,
                        resumable: true,
                        failure: magnitude_service_contracts::DownloadFailure::Interrupted,
                        updated_at: 1,
                    },
                ),
            );
        }

        let repo_root = store_root.join("hub").join(hf_repo_dir(repository));
        let snapshot = repo_root.join("snapshots").join(&commit);
        let (weights_sha, weights_size) =
            write_hf_blob_link(&repo_root, &commit, weights_path, &weights_bytes);
        let weights_component = ModelComponent {
            path: PathBuf::from(weights_path),
            role: ComponentRole::Weights,
            size_bytes: weights_size,
            content: ContentIdentity::Sha256 { value: weights_sha },
            shard_index: None,
            relationship: None,
        };
        let weights_content = content_id(std::slice::from_ref(&weights_component));
        let planned_id = inventory_entry_id("magnitude-cache", &snapshot, &weights_content);
        let fallback = build_model(
            planned_id.clone(),
            weights_content,
            2,
            2,
            ModelSource::HuggingFace {
                repository: repository.to_owned(),
                requested_revision: commit.clone(),
                commit: commit.clone(),
                metadata: None,
            },
            ModelLocation::MagnitudeCache {
                total_bytes: weights_size,
                components: vec![weights_component],
                integrity: Integrity::Verified {
                    method: "content_identity".to_owned(),
                },
            },
            &snapshot.join(weights_path),
            true,
            &manager.cache,
        )
        .unwrap();

        let ready = manager
            .reconcile_managed_snapshot(repository, &commit, &planned_id, fallback)
            .await
            .unwrap();

        let models = manager.models.read().unwrap();
        assert!(models.contains_key(&ready.id));
        assert!(
            models.contains_key(&other_repo_dl),
            "unrelated repo Downloading entry must be preserved"
        );
        assert!(
            models.contains_key(&same_repo_dl),
            "unrelated same-repo Downloading entry must be preserved"
        );
        assert!(
            models.contains_key(&same_repo_interrupted),
            "unrelated same-repo Interrupted entry must be preserved"
        );
    }
}
