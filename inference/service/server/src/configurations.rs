//! The one host-side resolution path (integration spec §8.5): a model's installed material
//! resolved into the engine's device-free configuration, cached by exact material identity.
//! Loads, host-only operations (counting, template application, properties) and protocol
//! request preparation share it; there is no second tokenizer, template or properties path.

use std::collections::{BTreeMap, VecDeque};
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use futures_util::future::BoxFuture;

use magnitude_engine::assessment::ModelPackagePaths;
use magnitude_engine::composition::EngineConfiguration;
use magnitude_engine::error::ResolveError;
use magnitude_engine::host::HostArtifacts;
use magnitude_engine::options::{
    ExecutionManifest, ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection, standard_service_limits,
};
use magnitude_executor::ExecutionPath;
use magnitude_executor::platform::ReleaseRate;
use magnitude_service_contracts::InventoryError;
use magnitude_service_contracts::models::{
    InstalledModelPackages as _, ModelBundleInput, ModelPackageId, ModelPackageOperand,
    ModelServingConfiguration, ResolvedServableModelBundle, ServableModelBundle,
    SpeculativeDraftSource, SpeculativeDraftSourceInput,
};
use magnitude_service_models::{
    ManagedModelStore, ServableModelBundleKey, servable_model_bundle_key_for_bundle,
};

use crate::assessment::assessor::engine_material;
use crate::assessment::environment::{ServingDevice, serving_policy};

/// Resolved configurations kept for reuse beyond those still held elsewhere. A resolution holds
/// the model's package metadata, tokenizers and templates, 100 to 250 MB for a 250K-token
/// vocabulary, so only the most recently used one is kept; one still held, such as the resident
/// model's, is found again without being kept here.
const RETAINED_CONFIGURATIONS: usize = 1;

/// What an evaluation service bounds every load by, so that a machine serves a cell it would
/// otherwise hold resident or refuse. The product bounds nothing: its loads are what assessment
/// admits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadBounds {
    /// The bound on every load's weights (`ModelPolicy::weight_bound`).
    pub weight_bound: Option<magnitude_executor::WeightBound>,
    /// The context every load serves, in place of its model's declared one.
    pub context_tokens: Option<usize>,
    /// Every load decodes plainly, its drafter left out.
    pub plain: bool,
}

/// One model's device-free engine configuration.
pub struct ResolvedConfiguration {
    /// Chat semantics: tokenizer, templates, properties.
    pub host: Arc<HostArtifacts>,
    /// What a worker loads, on exactly the serving device: its preview and its load open that
    /// device or fail.
    pub manifest: ExecutionManifest,
    /// The installed packages the configuration reads.
    pub package_ids: Vec<ModelPackageId>,
}

/// A configuration as one user of it holds it: the shared configuration, and that user's own
/// resolution of the material it reads, which holds the material's files for as long as the user
/// does. The cache keeps configurations only, never a file: a removal of the files waits for no
/// cached configuration.
pub struct HeldConfiguration {
    pub configuration: Arc<ResolvedConfiguration>,
    _material: ResolvedServableModelBundle,
}

impl std::ops::Deref for HeldConfiguration {
    type Target = ResolvedConfiguration;

    fn deref(&self) -> &ResolvedConfiguration {
        &self.configuration
    }
}

/// The shared resolved-configuration cache.
pub struct ResolvedConfigurations {
    models: Arc<ManagedModelStore>,
    kernel_directory: PathBuf,
    release: ReleaseRate,
    serving: ServingDevice,
    bounds: LoadBounds,
    memory_limits: seismic::MemoryLimits,
    cache: ResolutionCache<ResolvedConfiguration>,
}

impl ResolvedConfigurations {
    pub fn new(
        models: Arc<ManagedModelStore>,
        kernel_directory: PathBuf,
        release: ReleaseRate,
        serving: ServingDevice,
        bounds: LoadBounds,
    ) -> Self {
        Self {
            models,
            kernel_directory,
            release,
            serving,
            bounds,
            memory_limits: seismic::MemoryLimits::default(),
            cache: ResolutionCache::new(RETAINED_CONFIGURATIONS),
        }
    }

    /// Attach configured [`seismic::MemoryLimits`] stamped onto every resolved
    /// [`ExecutionManifest`] so workers enforce the exact same limits as assessment.
    pub fn with_memory_limits(mut self, memory_limits: seismic::MemoryLimits) -> Self {
        self.memory_limits = memory_limits;
        self
    }

    /// The kernel cache directory where standing machine measurement records are stored.
    pub fn kernel_directory(&self) -> &std::path::Path {
        &self.kernel_directory
    }

    /// The configuration's resolution at its profile's context, held by the caller, resolving the
    /// configuration once for concurrent callers. A resolution is kept by its bundle, its context and the files its packages are at
    /// now: a package is named by its content, which may be in several places or move, so a file
    /// moved, or the copy that served it gone, resolves afresh from where the package is, never
    /// from where it was.
    pub fn resolve<'a>(
        &'a self,
        configuration: &'a ModelServingConfiguration,
    ) -> BoxFuture<'a, Result<HeldConfiguration, InventoryError>> {
        Box::pin(async move {
            let (input, package_ids) = (installed_bundle(&configuration.bundle), configuration.bundle.package_ids());
            let material = self.models.resolve_bundle(input).await?;
            let paths = engine_material(&material)?;
            let context_tokens = configuration.profile.context_length;
            let image_tokens = configuration.image_tokens;
            let key = ResolutionKey {
                bundle: servable_model_bundle_key_for_bundle(&configuration.bundle),
                context_tokens,
                image_tokens,
                files: paths
                    .target_shards
                    .iter()
                    .cloned()
                    .chain(paths.projector.clone())
                    .chain(paths.draft.clone())
                    .collect(),
            };
            let configuration = self
                .cache
                .resolve(key, || {
                    self.resolve_material(paths, package_ids, context_tokens, image_tokens)
                })
                .await?;
            Ok(HeldConfiguration { configuration, _material: material })
        })
    }

    async fn resolve_material(
        &self,
        paths: ModelPackagePaths,
        package_ids: Vec<ModelPackageId>,
        context_tokens: u32,
        image_tokens: Option<NonZeroU32>,
    ) -> Result<Arc<ResolvedConfiguration>, InventoryError> {
        let device_selection = self.serving.device_selection();
        let configuration = engine_configuration(
            paths,
            self.kernel_directory.clone(),
            self.release,
            &self.serving,
            self.bounds,
            context_tokens,
            image_tokens,
        );
        let resolved = magnitude_service_utils::blocking::run(move || configuration.resolve())
            .await
            .map_err(resolve_failure)?;
        let manifest = resolved
            .manifest
            .with_device_selection(device_selection)
            .with_memory_limits(self.memory_limits.clone());
        Ok(Arc::new(ResolvedConfiguration {
            host: resolved.host,
            manifest,
            package_ids,
        }))
    }

    /// Evict any cached configurations referencing one of `package_ids` so their
    /// tokenizers and templates are freed immediately when packages are removed.
    pub fn evict_packages(&self, package_ids: &[ModelPackageId]) {
        if package_ids.is_empty() {
            return;
        }
        self.cache.evict_where(|config| {
            config
                .package_ids
                .iter()
                .any(|id| package_ids.contains(id))
        });
    }

    /// Drop retained idle configurations (and their tokenizer/template
    /// [`HostArtifacts`]) that are not held by any active resident engine or
    /// caller, freeing host RSS before loading a model (#685).
    pub fn release_idle(&self) {
        self.cache.release_idle();
    }
}

/// The engine configuration serving a bundle's material: its components, its declared method
/// (a separate draft's method is the bundle's, never `Auto`), the standard service limits, on
/// the serving device, at `served` tokens of context, the profile's (the tier assessment serves
/// it at; 0, a package not read yet, the artifact's), unless the bounds fix every load's.
fn engine_configuration(
    package: ModelPackagePaths,
    kernel_directory: PathBuf,
    release: ReleaseRate,
    serving: &ServingDevice,
    bounds: LoadBounds,
    served: u32,
    image_tokens: Option<NonZeroU32>,
) -> EngineConfiguration {
    EngineConfiguration {
        package: PackageOptions {
            target_shards: package.target_shards,
            projector: match package.projector {
                Some(projector) => ProjectorSelection::Explicit(projector),
                None => ProjectorSelection::Disabled,
            },
            draft: package.draft.filter(|_| !bounds.plain),
        },
        model: ModelPolicy {
            method: if bounds.plain { ModelMethod::Plain } else { package.method },
            weight_bound: bounds.weight_bound,
            ..serving_policy()
        },
        context_tokens: bounds
            .context_tokens
            .or((served > 0).then_some(served as usize)),
        image_cells: image_tokens
            .map(|tokens| NonZeroUsize::try_from(tokens).unwrap_or(NonZeroUsize::MAX)),
        service: standard_service_limits(),
        path: ExecutionPath::Native,
        device: serving.request(),
        kernel_cache: Some(kernel_directory),
        release,
    }
}

/// The bundle over its installed packages.
fn installed_bundle(bundle: &ServableModelBundle) -> ModelBundleInput {
    let installed = |package_id: &ModelPackageId| ModelPackageOperand::Installed {
        package_id: package_id.clone(),
    };
    match bundle {
        ServableModelBundle::Standalone { package, vision } => ModelBundleInput::Standalone {
            package: installed(&package.id),
            vision: *vision,
        },
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            method,
            vision,
        } => ModelBundleInput::SpeculativeDecoding {
            target: installed(&target.id),
            draft_source: match draft_source {
                SpeculativeDraftSource::Embedded => SpeculativeDraftSourceInput::Embedded,
                SpeculativeDraftSource::Separate { draft } => SpeculativeDraftSourceInput::Separate {
                    draft: installed(&draft.id),
                },
            },
            method: method.clone(),
            vision: *vision,
        },
    }
}

/// A resolution failure as the service reports it.
pub fn resolve_failure(error: ResolveError) -> InventoryError {
    let code = match &error {
        ResolveError::Unsupported(_) => "unsupported_model",
        ResolveError::Artifact(_) => "invalid_model_package",
        ResolveError::InvalidConfiguration { .. } => "invalid_model_configuration",
    };
    InventoryError::ModelOperation {
        code: code.to_owned(),
        message: error.to_string(),
        retryable: false,
    }
}

/// A resolution's identity: the bundle, and the files its material is read from.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ResolutionKey {
    bundle: ServableModelBundleKey,
    context_tokens: u32,
    image_tokens: Option<NonZeroU32>,
    files: Vec<PathBuf>,
}

type Entry<T> = Arc<tokio::sync::OnceCell<Arc<T>>>;

/// Resolutions by key: the `retained` most recently used, and every one something else still
/// holds, which is found again rather than resolved twice. Concurrent callers for one key share
/// one resolution; a failed resolution is not kept.
struct ResolutionCache<T, K = ResolutionKey> {
    retained: usize,
    recent: Mutex<VecDeque<(K, Entry<T>)>>,
    held: Mutex<BTreeMap<K, Weak<T>>>,
}

impl<T, K: Clone + Ord> ResolutionCache<T, K> {
    fn new(retained: usize) -> Self {
        Self {
            retained,
            recent: Mutex::new(VecDeque::new()),
            held: Mutex::new(BTreeMap::new()),
        }
    }

    async fn resolve<E, F, Fut>(&self, key: K, resolve: F) -> Result<Arc<T>, E>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<Arc<T>, E>>,
    {
        let entry = self.entry(&key);
        let resolved = entry
            .get_or_try_init(|| async {
                match self.still_held(&key) {
                    Some(resolved) => Ok(resolved),
                    None => resolve().await,
                }
            })
            .await
            .cloned();
        match &resolved {
            Ok(resolved) => self.hold(key, resolved),
            Err(_) => self.forget(&key, &entry),
        }
        resolved
    }

    fn entry(&self, key: &K) -> Entry<T> {
        let mut recent = self.recent.lock().expect("resolution cache lock");
        if let Some(position) = recent.iter().position(|(existing, _)| existing == key) {
            let used = recent.remove(position).expect("position is in range");
            let entry = Arc::clone(&used.1);
            recent.push_back(used);
            return entry;
        }
        let entry = Entry::default();
        recent.push_back((key.clone(), Arc::clone(&entry)));
        while recent.len() > self.retained {
            recent.pop_front();
        }
        entry
    }

    fn still_held(&self, key: &K) -> Option<Arc<T>> {
        self.held
            .lock()
            .expect("resolution cache lock")
            .get(key)
            .and_then(Weak::upgrade)
    }

    fn hold(&self, key: K, resolved: &Arc<T>) {
        let mut held = self.held.lock().expect("resolution cache lock");
        held.retain(|_, resolved| resolved.strong_count() > 0);
        held.insert(key, Arc::downgrade(resolved));
    }

    fn forget(&self, key: &K, entry: &Entry<T>) {
        self.recent
            .lock()
            .expect("resolution cache lock")
            .retain(|(existing, existing_entry)| {
                existing != key || !Arc::ptr_eq(existing_entry, entry)
            });
    }

    fn evict_where(&self, mut predicate: impl FnMut(&T) -> bool) {
        {
            let mut recent = self.recent.lock().expect("resolution cache lock");
            recent.retain(|(_, entry)| match entry.get() {
                Some(resolved) => !predicate(resolved),
                None => true,
            });
        }
        {
            let mut held = self.held.lock().expect("resolution cache lock");
            held.retain(|_, weak| match weak.upgrade() {
                Some(resolved) => !predicate(&resolved),
                None => false,
            });
        }
    }

    fn release_idle(&self) {
        {
            let mut recent = self.recent.lock().expect("resolution cache lock");
            recent.retain(|(_, entry)| match entry.get() {
                // Keep resolutions currently held by an active caller (e.g. a
                // resident engine: `strong_count > 1`) or still initializing;
                // drop idle cache-only entries immediately so their
                // `HostArtifacts` RSS returns to the OS.
                Some(resolved) => Arc::strong_count(resolved) > 1,
                None => true,
            });
        }
        {
            let mut held = self.held.lock().expect("resolution cache lock");
            held.retain(|_, weak| weak.strong_count() > 0);
        }
    }

    #[cfg(test)]
    fn sizes(&self) -> (usize, usize) {
        (
            self.recent.lock().expect("resolution cache lock").len(),
            self.held.lock().expect("resolution cache lock").len(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_engine::options::{ModelMethod, ResolvedMethod};

    fn material(method: ModelMethod) -> ModelPackagePaths {
        let path = |variable: &str| {
            PathBuf::from(std::env::var_os(variable).unwrap_or_else(|| panic!("set {variable}")))
        };
        ModelPackagePaths {
            target_shards: vec![path("MAGNITUDE_TEST_TARGET_GGUF")],
            projector: None,
            draft: Some(path("MAGNITUDE_TEST_DRAFT_GGUF")),
            method,
        }
    }

    /// A speculative bundle serves its declared separate draft; a declared
    /// method the draft does not implement refuses the bundle instead of
    /// serving its target plain.
    #[test]
    #[ignore = "requires MAGNITUDE_TEST_TARGET_GGUF and its DSpark MAGNITUDE_TEST_DRAFT_GGUF"]
    fn a_draft_bundle_serves_its_declared_method_or_is_refused() {
        let kernels = std::env::temp_dir();
        let serving = ServingDevice::of(seismic::ExecutorSelector::HostCpu);
        let resolved = engine_configuration(
            material(ModelMethod::DSpark),
            kernels.clone(),
            ReleaseRate::of_machine(None),
            &serving,
            LoadBounds::default(),
            0,
            None,
        )
        .resolve()
        .unwrap();
        assert!(matches!(
            resolved.manifest.model.method,
            ResolvedMethod::DFlash { proposals } if proposals > 0
        ));
        let draft = resolved.manifest.definition.draft.as_ref().unwrap();
        assert_eq!(draft.method.variant().to_string(), "DSpark");
        assert!(resolved.manifest.package.draft.is_some());

        for method in [
            ModelMethod::DFlash,
            ModelMethod::DFlash2,
            ModelMethod::LiLiCorr,
        ] {
            let Err(error) = engine_configuration(
                material(method),
                kernels.clone(),
                ReleaseRate::of_machine(None),
                &serving,
                LoadBounds::default(),
                0,
                None,
            )
            .resolve() else {
                panic!("{method:?} resolved over a DSpark draft")
            };
            let InventoryError::ModelOperation { code, message, .. } = resolve_failure(error)
            else {
                panic!("a resolution failure is a model operation failure")
            };
            assert_eq!(code, "invalid_model_configuration");
            assert!(message.contains("the package's draft is DSpark"), "{message}");
        }
    }

    /// Every configuration, so every preview and load, is on exactly the serving device.
    #[test]
    fn a_configuration_is_on_the_serving_device() {
        let serving = ServingDevice::of(seismic::ExecutorSelector::HostCpu);
        let configuration = engine_configuration(
            ModelPackagePaths {
                target_shards: vec![PathBuf::from("target.gguf")],
                projector: None,
                draft: None,
                method: ModelMethod::Plain,
            },
            std::env::temp_dir(),
            ReleaseRate::of_machine(None),
            &serving,
            LoadBounds::default(),
            0,
            None,
        );
        assert_eq!(configuration.device, serving.request());
    }

    fn key(index: usize) -> ServableModelBundleKey {
        ServableModelBundleKey(format!("bundle-{index}"))
    }

    async fn resolve_counting(
        cache: &ResolutionCache<String, ServableModelBundleKey>,
        index: usize,
        resolutions: &std::sync::atomic::AtomicUsize,
    ) -> Arc<String> {
        cache
            .resolve(key(index), || async {
                resolutions.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok::<_, ()>(Arc::new(format!("model {index}")))
            })
            .await
            .unwrap()
    }

    /// However many models are previewed, loaded or counted against, only the most recent
    /// resolution and those still held stay in memory.
    #[tokio::test]
    async fn a_long_run_of_resolutions_keeps_only_the_recent_and_the_held() {
        let cache =
            ResolutionCache::<String, ServableModelBundleKey>::new(RETAINED_CONFIGURATIONS);
        let resolutions = std::sync::atomic::AtomicUsize::new(0);
        let resident = resolve_counting(&cache, 0, &resolutions).await;
        for round in 0..2_000 {
            resolve_counting(&cache, 1 + round % 200, &resolutions).await;
            let (recent, held) = cache.sizes();
            assert!(
                recent <= RETAINED_CONFIGURATIONS,
                "round {round}: {recent} recent"
            );
            assert!(held <= 2, "round {round}: {held} held");
        }
        let before = resolutions.load(std::sync::atomic::Ordering::Relaxed);
        let again = resolve_counting(&cache, 0, &resolutions).await;
        assert!(
            Arc::ptr_eq(&resident, &again),
            "a held resolution is found again"
        );
        assert_eq!(
            resolutions.load(std::sync::atomic::Ordering::Relaxed),
            before
        );

        drop((resident, again));
        resolve_counting(&cache, 7, &resolutions).await;
        resolve_counting(&cache, 8, &resolutions).await;
        assert_eq!(cache.sizes(), (1, 1));
        resolve_counting(&cache, 0, &resolutions).await;
        assert_eq!(
            resolutions.load(std::sync::atomic::Ordering::Relaxed),
            before + 3,
            "a released resolution is resolved again"
        );
    }

    #[tokio::test]
    async fn a_failure_is_not_kept() {
        let cache =
            ResolutionCache::<String, ServableModelBundleKey>::new(RETAINED_CONFIGURATIONS);
        let resolutions = std::sync::atomic::AtomicUsize::new(0);
        let failed = cache
            .resolve(key(9), || async { Err::<Arc<String>, _>("unreadable") })
            .await;
        assert_eq!(failed, Err("unreadable"));
        resolve_counting(&cache, 9, &resolutions).await;
        assert_eq!(resolutions.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn evict_where_drops_matching_entries_immediately_and_retains_others() {
        let cache = ResolutionCache::<String, ServableModelBundleKey>::new(4);
        let resolutions = std::sync::atomic::AtomicUsize::new(0);
        let first = resolve_counting(&cache, 1, &resolutions).await;
        let second = resolve_counting(&cache, 2, &resolutions).await;
        let weak_first = Arc::downgrade(&first);
        let weak_second = Arc::downgrade(&second);
        drop(first);
        drop(second);
        assert_eq!(cache.sizes(), (2, 2));
        assert!(weak_first.upgrade().is_some(), "recent entry stays alive before eviction");

        // Evict only model 1; its Arc drops immediately while model 2 stays cached.
        cache.evict_where(|value| value == "model 1");
        assert!(weak_first.upgrade().is_none(), "evicted entry must be dropped immediately");
        assert!(weak_second.upgrade().is_some(), "unrelated entry must stay cached");
        assert_eq!(cache.sizes(), (1, 1));

        // Re-resolving model 1 resolves fresh; model 2 is still a cache hit.
        let before = resolutions.load(std::sync::atomic::Ordering::Relaxed);
        let _ = resolve_counting(&cache, 2, &resolutions).await;
        assert_eq!(resolutions.load(std::sync::atomic::Ordering::Relaxed), before);
        let _ = resolve_counting(&cache, 1, &resolutions).await;
        assert_eq!(resolutions.load(std::sync::atomic::Ordering::Relaxed), before + 1);
    }

    #[tokio::test]
    async fn release_idle_drops_unheld_entries_while_preserving_active_resident() {
        let cache = ResolutionCache::<String, ServableModelBundleKey>::new(4);
        let resolutions = std::sync::atomic::AtomicUsize::new(0);
        let active = resolve_counting(&cache, 1, &resolutions).await;
        let idle = resolve_counting(&cache, 2, &resolutions).await;
        let weak_active = Arc::downgrade(&active);
        let weak_idle = Arc::downgrade(&idle);
        drop(idle);
        assert_eq!(cache.sizes(), (2, 2));
        assert!(weak_idle.upgrade().is_some(), "idle entry retained before release_idle");

        // Releasing idle entries drops the unheld configuration immediately while
        // keeping the active resident's entry alive and a cache hit.
        cache.release_idle();
        assert!(weak_idle.upgrade().is_none(), "unheld idle entry must be dropped immediately");
        assert!(weak_active.upgrade().is_some(), "actively held entry must stay alive");
        assert_eq!(cache.sizes(), (1, 1));

        let before = resolutions.load(std::sync::atomic::Ordering::Relaxed);
        let hit = resolve_counting(&cache, 1, &resolutions).await;
        assert!(Arc::ptr_eq(&active, &hit));
        assert_eq!(resolutions.load(std::sync::atomic::Ordering::Relaxed), before);

        // Once the active caller drops its handle, `release_idle` frees that too.
        drop((active, hit));
        cache.release_idle();
        assert!(weak_active.upgrade().is_none());
        assert_eq!(cache.sizes(), (0, 0));
    }
}
