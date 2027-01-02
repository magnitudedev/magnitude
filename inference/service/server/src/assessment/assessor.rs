//! Per-target model assessment: exact material resolution, the per-profile cache, deduplication
//! of concurrent equivalent work, and the engine's analytical assessment on the blocking pool.
//!
//! Assessment reads only GGUF headers (the release catalog's header bundle before download,
//! installed files after), opens no device and loads no model.

use std::path::PathBuf;
use std::sync::Arc;

use futures_util::future::BoxFuture;

use magnitude_engine::assessment::{
    AssessmentSetup, AssessmentStructure, ContextRungAssessment,
    DrafterVerdict as EngineDrafterVerdict, HeaderExtent as EngineHeaderExtent,
    ModelAssessment as EngineAssessment, ModelAssessmentError,
    ModelCapabilities as EngineCapabilities, ModelExecution, ModelPackagePaths,
    ModelResidency as EngineResidency, Performance, PreparedModelAssessment,
    ProjectorVerdict as EngineProjectorVerdict, SpeculativeMethod as EngineSpeculativeMethod,
    assess_context_rungs, assess_tight_fit_context, context_rungs,
    finish_model_assessment_at_tiers, header_refusal, prepare_model_assessment,
    prepare_model_assessment_from,
};
use magnitude_artifacts::gguf::{Directory, HeaderSource};
use magnitude_engine::error::{UnsupportedModel, UnsupportedReason as EngineUnsupportedReason};
use magnitude_engine::fingerprint::ModelFingerprint as EngineModelFingerprint;
use magnitude_engine::options::{ModelMethod, PROFILE_SEQUENCES};
use magnitude_executor::assessment::{DomainFit, ExecutionFit, ExecutionShortfall, PerformanceEstimate};
use magnitude_service_contracts::models::{
    AssessmentEnvironmentId, ColdExperts, ContextChoice, DrafterVerdict, DrafterWithheldReason,
    InstalledModelPackages as _, KernelStatic, KnownUnsupportedReason, MemoryAssessment,
    MemoryBreakdown, ModelAssessment, ModelAssessmentId, ModelAssessmentProfile, ModelBundleInput,
    ModelCapabilities, ModelFailure, ModelFingerprint, ModelPackageOperand, ModelPerformance,
    ModelPlacement, ModelReasoningCapabilities, ModelResidency, ModelServingConfiguration,
    PerformanceEvidence, ProjectorVerdict, ResolvedServableModelBundle, ServableModelBundle,
    SpeculativeDraftSource, SpeculativeDraftSourceInput, SpeculativeMethod, StreamedBank,
    StreamedBankParts, TightFitContext, UnsupportedReason, WeightTypeCount,
};
use magnitude_service_contracts::{ComponentRole, InventoryError, MemoryDomainId, ResolvedModel};
use magnitude_service_models::{
    CachedModelAssessment, HeaderExtent, HeaderVerdicts, ManagedModelStore, ModelDomainResolver,
    ReleaseBundleHeaders, ReleaseCatalog, ServableModelBundleKey,
    servable_model_bundle_key_for_bundle,
};
use sha2::{Digest, Sha256};

use super::environment::AssessmentEnvironment;

/// The service's performance depths: 25K, 50K and 75K where the context admits them, then the
/// full context. ACN ranking reads `min(50_000, context)`, which this set contains. A profile
/// asks for the depths of its ceiling; a model is estimated at those of the context it is served
/// at.
pub fn performance_depths(context_length: u32) -> Vec<u32> {
    let mut depths = [25_000, 50_000, 75_000]
        .into_iter()
        .filter(|depth| *depth < context_length)
        .collect::<Vec<_>>();
    depths.push(context_length);
    depths
}

/// One exact unit of assessment work: an environment, a resolved bundle and one profile.
#[derive(Clone)]
pub struct AssessmentWork {
    pub key: AssessmentWorkKey,
    pub environment: Arc<AssessmentEnvironment>,
    pub profile: ModelAssessmentProfile,
    pub configuration: ModelServingConfiguration,
}

pub type PreparationResult = Result<Arc<PreparedModelAssessment>, ModelFailure>;

fn preparation_failure(error: ModelAssessmentError) -> ModelFailure {
    inventory_model_failure(preparation_error(error))
}

/// An engine failure that produced no verdict. Material that is truncated or not a GGUF is never
/// worth retrying; other failures may be.
pub(crate) fn preparation_error(error: ModelAssessmentError) -> InventoryError {
    let (code, retryable) = match &error {
        ModelAssessmentError::Artifact(artifact) if artifact.unreadable() => {
            ("unreadable_artifact", false)
        }
        _ => ("assessment_failed", true),
    };
    InventoryError::ModelOperation {
        code: code.to_owned(),
        message: error.to_string(),
        retryable,
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AssessmentWorkKey(pub String);

impl AssessmentWorkKey {
    pub fn new(
        environment: &AssessmentEnvironmentId,
        bundle: &ServableModelBundleKey,
        profile: &ModelAssessmentProfile,
    ) -> Self {
        Self(
            serde_json::to_string(&(&environment.0, &bundle.0, profile))
                .expect("assessment work identity is serializable"),
        )
    }
}

pub struct AssessmentOutcome {
    pub key: AssessmentWorkKey,
    pub result: Result<CachedModelAssessment, ModelFailure>,
}

const MAX_PREPARATION_CACHE_ENTRIES: usize = 256;

/// Strict 5-tier priority ordering for model assessment and preparation CPU work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AssessmentPriority {
    /// Live Explore/Search, card expand/hover, ListContextRungs, ListDrafterCandidates, model load.
    Interactive = 0,
    /// Installed ready local models (enrichment + assessment); directly gates Chat & `/v1/models`.
    LocalModels = 1,
    /// Top-ECI global & top-3 US uninstalled Explore ladders + their drafter fits.
    CatalogFrontier = 2,
    /// Remaining lower-ECI catalog ladders, tail refinish, Hub enrichment.
    BackgroundCatalog = 3,
    /// Concurrency-1 background Popular HF warming; yields to all higher tiers.
    IdleDrip = 4,
}

impl AssessmentPriority {
    const TIERS: [Self; 5] = [
        Self::Interactive,
        Self::LocalModels,
        Self::CatalogFrontier,
        Self::BackgroundCatalog,
        Self::IdleDrip,
    ];

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }
}

/// Background priority tiers admitted through `ModelAssessor::background_scheduler`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackgroundPriority {
    /// Installed ready local models (enrichment + assessment); directly gates Chat & `/v1/models`.
    LocalModels,
    /// Top-ECI global & top-3 US uninstalled Explore ladders + their drafter fits.
    CatalogFrontier,
    /// Remaining lower-ECI catalog ladders, tail refinish, Hub enrichment.
    BackgroundCatalog,
    /// Concurrency-1 background Popular HF warming; yields to all higher tiers.
    IdleDrip,
}

impl BackgroundPriority {
    pub(crate) const fn as_assessment_priority(self) -> AssessmentPriority {
        match self {
            Self::LocalModels => AssessmentPriority::LocalModels,
            Self::CatalogFrontier => AssessmentPriority::CatalogFrontier,
            Self::BackgroundCatalog => AssessmentPriority::BackgroundCatalog,
            Self::IdleDrip => AssessmentPriority::IdleDrip,
        }
    }
}

impl From<BackgroundPriority> for AssessmentPriority {
    fn from(priority: BackgroundPriority) -> Self {
        priority.as_assessment_priority()
    }
}

/// RAII permit proving the caller has already been admitted through
/// `ModelAssessor::background_scheduler` (lock level `L0'`) at a background tier before touching
/// `DeviceLock` (`L1`), per-key gates / preparation `OnceCell`s (`L2`), or the non-pausable
/// `preparation_scheduler` (`L3`).
pub struct BackgroundPermit {
    _permit: SchedulerPermit,
    priority: BackgroundPriority,
}

impl BackgroundPermit {
    pub(crate) fn priority(&self) -> BackgroundPriority {
        self.priority
    }
}

/// Compile-time proof of admission for assessment work entering `HostDevice::share` (`L1`),
/// per-key gates / preparation `OnceCell`s (`L2`), or `preparation_scheduler` (`L3`).
///
/// Interactive callers bypass `background_scheduler`; every background tier (including
/// [`BackgroundPriority::IdleDrip`]) must borrow an already-acquired [`BackgroundPermit`], making
/// it a compile error for background work to acquire `DeviceLock`, gates, `OnceCell`, or
/// `preparation_scheduler` without first clearing `L0'`.
#[derive(Clone, Copy)]
pub enum AssessmentAdmission<'a> {
    Interactive,
    Background(&'a BackgroundPermit),
}

impl AssessmentAdmission<'_> {
    pub(crate) fn priority(self) -> AssessmentPriority {
        match self {
            Self::Interactive => AssessmentPriority::Interactive,
            Self::Background(permit) => permit.priority().as_assessment_priority(),
        }
    }
}

struct SchedulerState {
    active_total: usize,
    active_background: usize,
    active_idle_drip: usize,
    background_pauses: usize,
    waiters: [std::collections::VecDeque<tokio::sync::oneshot::Sender<SchedulerPermit>>; 5],
    background_idle_waiters: Vec<tokio::sync::oneshot::Sender<()>>,
}

impl SchedulerState {
    fn has_live_waiters(&mut self, tier: usize) -> bool {
        let queue = &mut self.waiters[tier];
        while queue
            .front()
            .is_some_and(tokio::sync::oneshot::Sender::is_closed)
        {
            queue.pop_front();
        }
        !queue.is_empty()
    }

    fn has_higher_waiter(&mut self, priority: AssessmentPriority) -> bool {
        (0..priority.index()).any(|tier| self.has_live_waiters(tier))
    }

    fn can_admit(
        &mut self,
        priority: AssessmentPriority,
        background_concurrency: usize,
        total_cap: usize,
    ) -> bool {
        if self.active_total >= total_cap || self.has_higher_waiter(priority) {
            return false;
        }
        match priority {
            AssessmentPriority::Interactive => true,
            AssessmentPriority::LocalModels
            | AssessmentPriority::CatalogFrontier
            | AssessmentPriority::BackgroundCatalog => {
                self.background_pauses == 0 && self.active_background < background_concurrency
            }
            AssessmentPriority::IdleDrip => {
                self.background_pauses == 0
                    && self.active_background < background_concurrency
                    && self.active_idle_drip == 0
            }
        }
    }

    fn record_admit(&mut self, priority: AssessmentPriority) {
        self.active_total += 1;
        if priority != AssessmentPriority::Interactive {
            self.active_background += 1;
        }
        if priority == AssessmentPriority::IdleDrip {
            self.active_idle_drip += 1;
        }
    }

    fn record_release(&mut self, priority: AssessmentPriority) {
        self.active_total -= 1;
        if priority != AssessmentPriority::Interactive {
            self.active_background -= 1;
            if self.active_background == 0 {
                for waiter in self.background_idle_waiters.drain(..) {
                    let _ = waiter.send(());
                }
            }
        }
        if priority == AssessmentPriority::IdleDrip {
            self.active_idle_drip -= 1;
        }
    }
}

/// RAII pause hold on an [`AssessmentScheduler`]. Dropping it decrements the
/// pause counter and wakes eligible queued waiters automatically.
pub(crate) struct SchedulerPauseGuard {
    scheduler: Option<Arc<AssessmentScheduler>>,
}

impl Drop for SchedulerPauseGuard {
    fn drop(&mut self) {
        if let Some(scheduler) = self.scheduler.take() {
            scheduler.resume();
        }
    }
}

/// RAII guard holding `background_scheduler` (`L0'`) paused across all four background tiers
/// (`LocalModels`, `CatalogFrontier`, `BackgroundCatalog`, `IdleDrip`) while a foreground model
/// load is active. Leaf `preparation_scheduler` (`L3`) is non-pausable by construction so
/// already-admitted background work always drains cleanly. Dropping this guard immediately
/// resumes queued background assessments.
pub struct ForegroundLoadGuard {
    _background: SchedulerPauseGuard,
}

/// Strictly non-pausable leaf scheduler (`L3`) for synchronous engine assessment closures
/// (`prepare_model_assessment*`, `finish_model_assessment_at_tiers`, `assess_tight_fit_context`,
/// `assess_context_rungs`). Exposes no `pause` method by construction so nothing held at
/// `L1`/`L2` (`DeviceLock`, `gates`, `work_gates`, `OnceCell`) can ever block behind a
/// foreground pause.
pub(crate) struct PreparationScheduler(Arc<AssessmentScheduler>);

impl PreparationScheduler {
    pub(crate) fn for_host() -> Self {
        Self(AssessmentScheduler::for_host())
    }

    pub(crate) async fn wait_background_idle(&self) {
        self.0.wait_background_idle().await;
    }

    #[cfg(test)]
    pub(crate) fn active_counts(&self) -> (usize, usize, usize) {
        self.0.active_counts()
    }
}

/// Single-owner 5-tier priority scheduler for assessment work:
/// - Background tiers (`LocalModels`, `CatalogFrontier`, `BackgroundCatalog`, `IdleDrip`) never
///   exceed `background_concurrency`, with installed `LocalModels` strictly ahead of uninstalled
///   `CatalogFrontier` / `BackgroundCatalog` work.
/// - `Interactive` strictly dequeues ahead of lower tiers and may use up to `total_cap`
///   (half the machine quota), giving live user requests parallel assessment closures even when
///   `background_concurrency == 1`; the other half of the quota is available as burst pool workers.
/// - `IdleDrip` is strictly capped at concurrency 1 and only admitted when no higher-tier waiter
///   is queued.
pub(crate) struct AssessmentScheduler {
    background_concurrency: usize,
    total_cap: usize,
    state: std::sync::Mutex<SchedulerState>,
}

/// The interactive split of the machine quota: at most `assessments` concurrent
/// assessment closures and `pool_workers` shared `seismic-pool` workers.
fn interactive_thread_split() -> (usize, usize) {
    let budget = crate::machine_budget::MachineBudget::host();
    let quota = budget
        .share(crate::machine_budget::Duty::Serving)
        .get()
        .get();
    let background_concurrency = budget.service_split().assessment_concurrency.get();
    // Let live search use up to eight workers on desktop CPUs, never more than the
    // machine quota. More workers oversubscribe P/E cores and slow each check down.
    let workers = background_concurrency.max(2).min(8).min(quota).max(1);
    (workers, workers)
}

/// RAII permit owned by an admitted task (or in flight inside a wakeup oneshot channel). Dropping it
/// always releases the slot and wakes the highest-priority eligible waiter without leaking permits
/// on caller cancellation.
pub(crate) struct SchedulerPermit {
    scheduler: Option<Arc<AssessmentScheduler>>,
    priority: AssessmentPriority,
}

impl SchedulerPermit {
    fn defuse(mut self) {
        self.scheduler = None;
    }
}

impl Drop for SchedulerPermit {
    fn drop(&mut self) {
        if let Some(scheduler) = self.scheduler.take() {
            scheduler.release(self.priority);
        }
    }
}

impl AssessmentScheduler {
    pub(crate) fn new(background_concurrency: usize, total_cap: usize) -> Arc<Self> {
        let background_concurrency = background_concurrency.max(1);
        let total_cap = total_cap.max(background_concurrency);
        Arc::new(Self {
            background_concurrency,
            total_cap,
            state: std::sync::Mutex::new(SchedulerState {
                active_total: 0,
                active_background: 0,
                active_idle_drip: 0,
                background_pauses: 0,
                waiters: std::array::from_fn(|_| std::collections::VecDeque::new()),
                background_idle_waiters: Vec::new(),
            }),
        })
    }

    pub(crate) fn for_host() -> Arc<Self> {
        let background_concurrency = crate::machine_budget::MachineBudget::host()
            .service_split()
            .assessment_concurrency
            .get();
        // Interactive work gets half the quota as concurrent closures; the other half is
        // available as burst pool workers (see `interactive_thread_split`). Background work
        // keeps its own smaller cap in `can_admit` and pool workers stay at the baseline share.
        let (total_cap, _) = interactive_thread_split();
        Self::new(background_concurrency, total_cap)
    }

    pub(crate) async fn acquire(
        self: &Arc<Self>,
        priority: AssessmentPriority,
    ) -> SchedulerPermit {
        let rx = {
            let mut state = self
                .state
                .lock()
                .expect("assessment scheduler lock poisoned");
            if !state.has_live_waiters(priority.index())
                && state.can_admit(priority, self.background_concurrency, self.total_cap)
            {
                state.record_admit(priority);
                return SchedulerPermit {
                    scheduler: Some(Arc::clone(self)),
                    priority,
                };
            }
            let (tx, rx) = tokio::sync::oneshot::channel();
            state.waiters[priority.index()].push_back(tx);
            rx
        };
        rx.await
            .expect("assessment scheduler waiter sender dropped without waking")
    }

    fn release(self: &Arc<Self>, priority: AssessmentPriority) {
        let mut state = self
            .state
            .lock()
            .expect("assessment scheduler lock poisoned");
        state.record_release(priority);
        dispatch_locked(self, &mut state);
    }

    pub(crate) fn pause(self: &Arc<Self>) -> SchedulerPauseGuard {
        let mut state = self
            .state
            .lock()
            .expect("assessment scheduler lock poisoned");
        state.background_pauses += 1;
        SchedulerPauseGuard {
            scheduler: Some(Arc::clone(self)),
        }
    }

    fn resume(self: &Arc<Self>) {
        let mut state = self
            .state
            .lock()
            .expect("assessment scheduler lock poisoned");
        state.background_pauses -= 1;
        dispatch_locked(self, &mut state);
    }

    #[cfg(test)]
    pub(crate) async fn acquire_background(
        self: &Arc<Self>,
        priority: BackgroundPriority,
    ) -> BackgroundPermit {
        let permit = self.acquire(priority.as_assessment_priority()).await;
        BackgroundPermit {
            _permit: permit,
            priority,
        }
    }

    pub(crate) async fn wait_background_idle(self: &Arc<Self>) {
        let rx = {
            let mut state = self
                .state
                .lock()
                .expect("assessment scheduler lock poisoned");
            if state.active_background == 0 {
                return;
            }
            let (tx, rx) = tokio::sync::oneshot::channel();
            state.background_idle_waiters.push(tx);
            rx
        };
        let _ = rx.await;
    }

    #[cfg(test)]
    pub(crate) fn active_counts(&self) -> (usize, usize, usize) {
        let state = self
            .state
            .lock()
            .expect("assessment scheduler lock poisoned");
        (
            state.active_total,
            state.active_background,
            state.active_idle_drip,
        )
    }
}

fn dispatch_locked(scheduler: &Arc<AssessmentScheduler>, state: &mut SchedulerState) {
    for priority in AssessmentPriority::TIERS {
        loop {
            if !state.can_admit(
                priority,
                scheduler.background_concurrency,
                scheduler.total_cap,
            ) {
                break;
            }
            let Some(tx) = state.waiters[priority.index()].pop_front() else {
                break;
            };
            if tx.is_closed() {
                continue;
            }
            state.record_admit(priority);
            let permit = SchedulerPermit {
                scheduler: Some(Arc::clone(scheduler)),
                priority,
            };
            if let Err(returned) = tx.send(permit) {
                returned.defuse();
                state.record_release(priority);
            }
        }
    }
}

/// Assesses resolved targets in the current environment: one structure, under whatever the
/// measurement job has stored of the machine.
pub struct ModelAssessor {
    models: Arc<ManagedModelStore>,
    model_domains: Arc<ModelDomainResolver>,
    release_catalog: Arc<ReleaseCatalog>,
    environment: tokio::sync::watch::Sender<Arc<AssessmentEnvironment>>,
    work_gates: super::KeyedGate<String>,
    /// Shared per-(structure, bundle) preparation cache so the assessment pool, candidate drafter
    /// checks and post-measurement refinishes never prepare the same bundle twice.
    preparations: std::sync::Mutex<
        super::BoundedMap<
            (Arc<str>, ServableModelBundleKey),
            Arc<tokio::sync::OnceCell<Arc<PreparedModelAssessment>>>,
        >,
    >,
    /// Shared concurrency cap across all background assessment loops (catalog assessment,
    /// post-measurement refinish, Explore drafter fits, and custom-model enrichment) so
    /// concurrent subscribers cannot fan out and saturate desktop CPUs.
    background_concurrency: usize,
    background_scheduler: Arc<AssessmentScheduler>,
    /// Strictly non-pausable leaf priority scheduler (`L3`) for synchronous engine assessment
    /// closures (`prepare_model_assessment*`, `finish_model_assessment_at_tiers`,
    /// `assess_tight_fit_context`, `assess_context_rungs`). Kept separate from
    /// `background_scheduler` (`L0'`) so leaf preparations never deadlock when invoked from
    /// background tasks that already hold a `BackgroundPermit`, `DeviceLock`, or cache gate.
    preparation_scheduler: PreparationScheduler,
}

impl ModelAssessor {
    /// The assessor of targets in `environment`.
    pub fn new(
        models: Arc<ManagedModelStore>,
        model_domains: Arc<ModelDomainResolver>,
        release_catalog: Arc<ReleaseCatalog>,
        environment: Arc<AssessmentEnvironment>,
    ) -> Self {
        let (environment, _) = tokio::sync::watch::channel(environment);
        let background_concurrency = super::background_assessment_concurrency();
        Self {
            models,
            model_domains,
            release_catalog,
            environment,
            work_gates: super::KeyedGate::new(),
            preparations: std::sync::Mutex::new(super::BoundedMap::new(
                MAX_PREPARATION_CACHE_ENTRIES,
            )),
            background_concurrency,
            background_scheduler: AssessmentScheduler::new(
                background_concurrency,
                background_concurrency,
            ),
            preparation_scheduler: PreparationScheduler::for_host(),
        }
    }

    /// Maximum concurrent background assessment tasks allowed across all pools sharing this
    /// assessor.
    pub(crate) fn background_concurrency(&self) -> usize {
        self.background_concurrency
    }

    /// Acquire one permit from the shared background assessment scheduler (`L0'`) at `priority`.
    pub(crate) async fn acquire_background_permit(
        &self,
        priority: BackgroundPriority,
    ) -> BackgroundPermit {
        let permit = self
            .background_scheduler
            .acquire(priority.as_assessment_priority())
            .await;
        BackgroundPermit {
            _permit: permit,
            priority,
        }
    }

    /// Execute one synchronous engine assessment closure (`prepare_model_assessment*`,
    /// `finish_model_assessment_at_tiers`, `assess_tight_fit_context`, `assess_context_rungs`) on
    /// the blocking pool under the non-pausable `preparation_scheduler` (`L3`).
    pub(crate) async fn run_preparation_with_admission<T, F>(
        &self,
        admission: AssessmentAdmission<'_>,
        work: F,
    ) -> T
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        run_with_preparation_permit(&self.preparation_scheduler.0, admission.priority(), work).await
    }

    /// Execute one synchronous engine assessment closure under the non-pausable
    /// `preparation_scheduler` (`L3`), aborting immediately without consuming CPU if `cancelled`
    /// is set before queuing, after waking, or inside the blocking closure before calling `work`.
    pub(crate) async fn run_preparation_cancellable_with_admission<T, F>(
        &self,
        admission: AssessmentAdmission<'_>,
        cancelled: &Arc<std::sync::atomic::AtomicBool>,
        work: F,
    ) -> Option<T>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        run_with_preparation_permit_cancellable(
            &self.preparation_scheduler.0,
            admission.priority(),
            cancelled,
            work,
        )
        .await
    }

    /// The environment new work is assessed in.
    pub fn environment(&self) -> Arc<AssessmentEnvironment> {
        Arc::clone(&self.environment.borrow())
    }

    /// Observe transitions to new assessment environments (such as when hardware measurements
    /// finish and [`Self::adopt`] moves the assessor to a measured environment).
    pub fn watch_environment(&self) -> tokio::sync::watch::Receiver<Arc<AssessmentEnvironment>> {
        self.environment.subscribe()
    }

    /// Assess new work under `stored`, what the stored records give assessment now
    /// ([`AssessmentEnvironment::stored`]). The new environment when its identity differs from
    /// the current one's; `None` when the records change nothing of it.
    pub fn adopt(&self, stored: AssessmentSetup) -> Option<Arc<AssessmentEnvironment>> {
        let mut moved = None;
        self.environment.send_if_modified(|current| {
            let next = current.stored(stored);
            let changed = next.id != current.id;
            let next = Arc::new(next);
            if changed {
                moved = Some(Arc::clone(&next));
            }
            *current = next;
            changed
        });
        moved
    }

    pub fn models(&self) -> &Arc<ManagedModelStore> {
        &self.models
    }

    pub fn release_catalog(&self) -> &Arc<ReleaseCatalog> {
        &self.release_catalog
    }

    /// Pause `background_scheduler` (`L0'`) across all four background tiers while a foreground
    /// model load runs, without blocking `Interactive` assessments or already-admitted background
    /// work draining through the non-pausable `preparation_scheduler` (`L3`).
    pub fn pause_background_for_load(&self) -> ForegroundLoadGuard {
        ForegroundLoadGuard {
            _background: self.background_scheduler.pause(),
        }
    }

    /// Pause background assessment queues for the lifetime of an active
    /// foreground model load, wait briefly for any currently running
    /// background preparation closures to finish so caches are not evicted out
    /// from under them, and then release cached preparations and release
    /// headers. Dropping the returned [`ForegroundLoadGuard`] resumes
    /// background assessments automatically.
    pub async fn quiesce_and_release_caches_for_load(&self) -> ForegroundLoadGuard {
        let guard = self.pause_background_for_load();
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            self.preparation_scheduler.wait_background_idle(),
        )
        .await;
        self.release_caches();
        guard
    }

    /// Release cached model preparations and decompressed release planner headers,
    /// then ask the platform allocator to return freed pages to the OS so
    /// `magnitude-main` does not hold gigabytes of stale planning graphs when a
    /// worker measures available RAM.
    pub fn release_caches(&self) {
        {
            let mut cells = self
                .preparations
                .lock()
                .expect("assessment preparations lock poisoned");
            cells.clear();
        }
        self.release_catalog.release_cached_headers();
        crate::allocator::release_now();
    }

    #[cfg(test)]
    pub(crate) fn preparation_cache_len(&self) -> usize {
        self.preparations
            .lock()
            .expect("assessment preparations lock poisoned")
            .len()
    }

    #[cfg(test)]
    pub(crate) fn preparation_active_counts(&self) -> (usize, usize, usize) {
        self.preparation_scheduler.active_counts()
    }

    /// Resolve a bundle's exact material: release headers for a catalog bundle, installed files
    /// or source-backed previews for everything else.
    pub fn resolve_material<'a>(
        &'a self,
        bundle: ServableModelBundle,
    ) -> BoxFuture<'a, Result<ResolvedServableModelBundle, InventoryError>> {
        Box::pin(async move {
            let bundle_key = servable_model_bundle_key_for_bundle(&bundle);
            self.resolve(&bundle_key, bundle).await
        })
    }

    /// Whether `subject`'s configuration still waits on its Explore drafter's fit.
    pub fn awaits_explore_drafter_fit(
        &self,
        subject: &magnitude_service_contracts::models::ModelAssessmentSubject,
    ) -> bool {
        self.model_domains.awaits_explore_drafter_fit(subject)
    }

    /// Whether `subject`'s configuration still waits on its automatic drafter fit at its current
    /// configured context choice.
    pub fn awaits_drafter_fit(
        &self,
        subject: &magnitude_service_contracts::models::ModelAssessmentSubject,
    ) -> bool {
        self.model_domains.awaits_drafter_fit(subject)
    }

    /// Why `model_id` is currently withheld from using its recommended drafter, if withheld.
    pub fn model_drafter_withheld_reason(
        &self,
        model_id: &magnitude_service_contracts::models::ModelId,
    ) -> Option<DrafterWithheldReason> {
        self.model_domains.model_drafter_withheld_reason(model_id)
    }

    /// Whether `model_id` is currently withheld from using its recommended drafter.
    pub fn model_drafter_withheld(
        &self,
        model_id: &magnitude_service_contracts::models::ModelId,
    ) -> bool {
        self.model_domains.model_drafter_withheld(model_id)
    }

    /// The serving context choice configured for `model_id` (`Auto` when none is set).
    pub fn model_context_choice(
        &self,
        model_id: &magnitude_service_contracts::models::ModelId,
    ) -> ContextChoice {
        self.model_domains.model_context_choice(model_id)
    }

    /// The vision choice configured for `model_id` (`Auto` when none is set).
    pub fn model_vision_choice(
        &self,
        model_id: &magnitude_service_contracts::models::ModelId,
    ) -> magnitude_service_contracts::models::VisionChoice {
        self.model_domains.model_vision_choice(model_id)
    }

    pub fn configuration_for(
        &self,
        subject: &magnitude_service_contracts::models::ModelAssessmentSubject,
    ) -> Result<ModelServingConfiguration, InventoryError> {
        self.model_domains.assessment_configuration(subject)
    }

    /// The work of assessing `configuration` at `profile` and `context_choice` in `environment`.
    pub fn work_for(
        environment: &Arc<AssessmentEnvironment>,
        configuration: ModelServingConfiguration,
        profile: magnitude_service_contracts::models::ServingProfile,
        context_choice: ContextChoice,
    ) -> AssessmentWork {
        let profile = ModelAssessmentProfile {
            performance_context_tokens: performance_depths(profile.context_length),
            profile,
            context_choice,
        };
        let bundle = servable_model_bundle_key_for_bundle(&configuration.bundle);
        AssessmentWork {
            key: AssessmentWorkKey::new(&environment.id, &bundle, &profile),
            environment: Arc::clone(environment),
            profile,
            configuration,
        }
    }

    /// Evaluate every selectable context rung for `bundle` in the current environment, reusing the
    /// preparation cache.
    pub(crate) async fn assess_rungs_for_bundle(
        &self,
        bundle: ServableModelBundle,
        admission: AssessmentAdmission<'_>,
    ) -> Result<Option<(u32, Vec<ContextRungAssessment>)>, InventoryError> {
        let environment = self.environment();
        let prepared = Box::pin(self.prepare_bundle_cached_with_admission(
            &environment,
            bundle,
            admission,
        ))
        .await
        .map_err(|failure| InventoryError::ModelOperation {
            code: failure.code,
            message: failure.message,
            retryable: failure.retryable,
        })?;
        self.assess_rungs_prepared(prepared, environment, admission)
            .await
    }

    pub(crate) fn preparation_cell(
        &self,
        key: &(Arc<str>, ServableModelBundleKey),
    ) -> Arc<tokio::sync::OnceCell<Arc<PreparedModelAssessment>>> {
        let mut cells = self
            .preparations
            .lock()
            .expect("assessment preparations lock poisoned");
        Arc::clone(
            cells.get_or_insert_with(key.clone(), || Arc::new(tokio::sync::OnceCell::new())),
        )
    }

    /// Resolve and prepare `bundle` on `environment`'s structure under `admission`, reusing any
    /// prior preparation for `(environment.structure_id, bundle_key)` and deduplicating concurrent
    /// work.
    pub async fn prepare_bundle_cached_with_admission(
        &self,
        environment: &AssessmentEnvironment,
        bundle: ServableModelBundle,
        admission: AssessmentAdmission<'_>,
    ) -> PreparationResult {
        let bundle_key = servable_model_bundle_key_for_bundle(&bundle);
        let cache_key = (Arc::clone(&environment.structure_id), bundle_key.clone());
        let cell = self.preparation_cell(&cache_key);
        let structure = Arc::clone(&environment.setup.structure);
        let result = cell
            .get_or_try_init(|| {
                self.prepare_bundle_uncached(structure, bundle_key, bundle, admission)
            })
            .await
            .map(Arc::clone);
        if result.is_err() {
            let mut cells = self
                .preparations
                .lock()
                .expect("assessment preparations lock poisoned");
            if cells
                .get(&cache_key)
                .is_some_and(|cached| Arc::ptr_eq(cached, &cell))
            {
                cells.remove(&cache_key);
            }
        }
        result
    }

    /// Resolve and prepare one bundle from its headers on `structure`, all a preparation reads
    /// of its environment.
    async fn prepare_bundle_uncached(
        &self,
        structure: Arc<AssessmentStructure>,
        bundle_key: ServableModelBundleKey,
        bundle: ServableModelBundle,
        admission: AssessmentAdmission<'_>,
    ) -> PreparationResult {
        if let Some(headers) = self
            .release_catalog
            .bundle_headers(&bundle)
            .map_err(assessment_drop_failure)?
        {
            let package =
                engine_release_material(&bundle, &headers).map_err(assessment_drop_failure)?;
            let prepared = self
                .run_preparation_with_admission(admission, move || {
                    prepare_model_assessment_from(&package, &headers, &structure)
                })
                .await
                .map_err(preparation_failure)?;
            return Ok(Arc::new(prepared));
        }
        let resolved = self
            .resolve(&bundle_key, bundle)
            .await
            .map_err(assessment_drop_failure)?;
        let package = engine_material(&resolved).map_err(assessment_drop_failure)?;
        let prepared = self
            .run_preparation_with_admission(admission, move || {
                // The resolved material (a catalog bundle's materialized headers) lives until
                // preparation has read it.
                let _material = resolved;
                prepare_model_assessment(&package, &structure)
            })
            .await
            .map_err(preparation_failure)?;
        Ok(Arc::new(prepared))
    }

    /// Prepare `paths` against `headers` on `structure`, also returning the target's training
    /// context length when the model is unsupported.
    pub(crate) fn prepare_from_headers(
        paths: &ModelPackagePaths,
        headers: &dyn HeaderSource,
        structure: &AssessmentStructure,
    ) -> Result<(PreparedModelAssessment, u32), InventoryError> {
        let prepared =
            prepare_model_assessment_from(paths, headers, structure).map_err(preparation_error)?;
        let fallback_context = match &prepared {
            PreparedModelAssessment::Unsupported { .. } => match headers.header(paths.target()) {
                Ok(header) => {
                    magnitude_service_models::gguf::training_context_length(&header.directory)
                        .unwrap_or_default()
                }
                Err(magnitude_artifacts::Error::UnknownTensorTypes { directory, .. }) => {
                    magnitude_service_models::gguf::training_context_length(&directory)
                        .unwrap_or_default()
                }
                Err(
                    magnitude_artifacts::Error::Invalid(_)
                    | magnitude_artifacts::Error::Split(_)
                    | magnitude_artifacts::Error::Truncated { .. }
                    | magnitude_artifacts::Error::AmbiguousProjectors(_)
                    | magnitude_artifacts::Error::ShortPayload
                    | magnitude_artifacts::Error::TrailingPayload,
                ) => 0,
                Err(
                    error @ (magnitude_artifacts::Error::Io(_)
                    | magnitude_artifacts::Error::PayloadRead { .. }
                    | magnitude_artifacts::Error::DamagedPayload { .. }
                    | magnitude_artifacts::Error::DigestOfNonText),
                ) => return Err(preparation_error(ModelAssessmentError::Artifact(error))),
            },
            PreparedModelAssessment::Planned { .. } => 0,
        };
        Ok((prepared, fallback_context))
    }

    /// One attempt at `work` at [`AssessmentAdmission::Interactive`] (for on-demand serving/load
    /// paths). `Ok` carries the target's terminal disposition; `Err` is an operational failure the
    /// pool records as `Dropped`.
    pub async fn assess(&self, work: AssessmentWork) -> Result<AssessmentOutcome, InventoryError> {
        self.assess_with_admission(work, AssessmentAdmission::Interactive)
            .await
    }

    /// One attempt at `work` scheduled under `admission`. `Ok` carries the target's terminal
    /// disposition; `Err` is an operational failure the pool records as `Dropped`.
    pub async fn assess_with_admission(
        &self,
        work: AssessmentWork,
        admission: AssessmentAdmission<'_>,
    ) -> Result<AssessmentOutcome, InventoryError> {
        let AssessmentWork {
            key,
            environment,
            profile,
            configuration,
        } = work;
        let bundle_key = servable_model_bundle_key_for_bundle(&configuration.bundle);
        // The exact work identity is the assessment's identity, so it keys the cache.
        let evidence = key.0.clone();
        if let Some(cached) = self.read_cached_assessment(&evidence).await {
            return Ok(AssessmentOutcome {
                key,
                result: Ok(cached),
            });
        }
        // Serialize misses for one exact target in one environment; a waiter rechecks the cache
        // after admission so overlapping equivalent work reuses the owner's result.
        let gate_key = serde_json::to_string(&(&bundle_key.0, &environment.id.0))
            .expect("assessment gate identity is serializable");
        let _gate = self.work_gates.lock(gate_key).await;
        if let Some(cached) = self.read_cached_assessment(&evidence).await {
            return Ok(AssessmentOutcome {
                key,
                result: Ok(cached),
            });
        }
        let bundle_for_fallback = configuration.bundle.clone();
        let prepared = match Box::pin(self.prepare_bundle_cached_with_admission(
            &environment,
            configuration.bundle,
            admission,
        ))
        .await
        {
            Ok(prepared) => prepared,
            Err(failure) => {
                return Ok(AssessmentOutcome {
                    key,
                    result: Err(failure),
                });
            }
        };
        let mut assessed = Box::pin(assess_prepared(
            &self.preparation_scheduler,
            admission,
            prepared,
            &bundle_key,
            profile.clone(),
            Arc::clone(&environment),
        ))
        .await?;
        if let ModelAssessment::DoesNotFit {
            projector: ProjectorVerdict::Bound,
            ref mut fits_without_vision,
            ..
        } = assessed.profile
            && bundle_for_fallback.vision_enabled()
            && bundle_for_fallback.target_package().has_projector()
        {
            let no_vision = bundle_for_fallback
                .with_vision(magnitude_service_contracts::models::VisionChoice::Disabled);
            if let Ok(no_vision_prepared) = Box::pin(self.prepare_bundle_cached_with_admission(
                &environment,
                no_vision,
                admission,
            ))
            .await
            {
                let tiers_override = tiers_for_choice(&no_vision_prepared, profile.context_choice)?;
                let depths = profile.performance_context_tokens.clone();
                let engine_environment = Arc::clone(&environment);
                let fits = run_with_preparation_permit(
                    &self.preparation_scheduler.0,
                    admission.priority(),
                    move || {
                        let outcome = finish_model_assessment_at_tiers(
                            &no_vision_prepared,
                            &engine_environment.setup,
                            tiers_override.as_deref(),
                            &depths,
                            PROFILE_SEQUENCES,
                        )?;
                        Ok::<_, ModelAssessmentError>(matches!(
                            outcome,
                            EngineAssessment::Assessed {
                                execution: ModelExecution::Fits { .. },
                                ..
                            }
                        ))
                    },
                )
                .await
                .unwrap_or(false);
                *fits_without_vision = fits;
            }
        }
        let assessed = Box::pin(self.write_cached_assessment(evidence, assessed)).await;
        Ok(AssessmentOutcome {
            key,
            result: Ok(assessed),
        })
    }

    async fn read_cached_assessment(&self, evidence: &str) -> Option<CachedModelAssessment> {
        let models = Arc::clone(&self.models);
        let evidence = evidence.to_owned();
        magnitude_service_utils::blocking::run(move || models.read_model_assessment(&evidence)).await
    }

    async fn write_cached_assessment(
        &self,
        evidence: String,
        assessed: CachedModelAssessment,
    ) -> CachedModelAssessment {
        let models = Arc::clone(&self.models);
        magnitude_service_utils::blocking::run(move || {
            models.write_model_assessment(&evidence, &assessed);
            assessed
        })
        .await
    }

    /// The bundle's exact material: the release catalog's header bundle for catalog bundles,
    /// installed files for everything else.
    async fn resolve(
        &self,
        _bundle_key: &ServableModelBundleKey,
        bundle: ServableModelBundle,
    ) -> Result<ResolvedServableModelBundle, InventoryError> {
        let vision = bundle.vision();
        let release_catalog = Arc::clone(&self.release_catalog);
        let release_key = servable_model_bundle_key_for_bundle(
            &bundle
                .clone()
                .with_vision(magnitude_service_contracts::models::VisionChoice::Auto),
        );
        let release =
            magnitude_service_utils::blocking::run(move || release_catalog.resolve_bundle(&release_key))
                .await?;
        match release {
            Some(mut resolved) => {
                resolved.bundle = resolved.bundle.with_vision(vision);
                Ok(resolved)
            }
            None => self.models.resolve_bundle(bundle_input(bundle)).await,
        }
    }
}

fn bundle_method(
    bundle: &ServableModelBundle,
    has_draft: bool,
) -> Result<ModelMethod, InventoryError> {
    match bundle {
        ServableModelBundle::Standalone { .. } => Ok(ModelMethod::Plain),
        ServableModelBundle::SpeculativeDecoding {
            draft_source,
            method,
            ..
        } => match (draft_source, method, has_draft) {
            (SpeculativeDraftSource::Embedded, SpeculativeMethod::Mtp, false) => {
                Ok(ModelMethod::Mtp)
            }
            (SpeculativeDraftSource::Separate { .. }, method, true) => Ok(match method {
                SpeculativeMethod::DFlash => ModelMethod::DFlash,
                SpeculativeMethod::DFlash2 => ModelMethod::DFlash2,
                SpeculativeMethod::DSpark => ModelMethod::DSpark,
                SpeculativeMethod::LiLiCorr => ModelMethod::LiLiCorr,
                SpeculativeMethod::Mtp => ModelMethod::Mtp,
            }),
            (SpeculativeDraftSource::Embedded, _, _) => Err(InventoryError::InvalidRequest(
                "an embedded draft is an MTP head; DFlash, DFlash2, DSpark and LiLiCorr need a separate draft"
                    .to_owned(),
            )),
            (SpeculativeDraftSource::Separate { .. }, _, false) => Err(InventoryError::Integrity(
                "a separate-draft bundle resolved without its draft".to_owned(),
            )),
        },
    }
}

fn engine_release_material(
    bundle: &ServableModelBundle,
    headers: &ReleaseBundleHeaders,
) -> Result<ModelPackagePaths, InventoryError> {
    let method = bundle_method(bundle, headers.draft().is_some())?;
    Ok(ModelPackagePaths {
        target_shards: headers.target_shards().to_vec(),
        projector: bundle
            .vision_enabled()
            .then(|| headers.projector().map(PathBuf::from))
            .flatten(),
        draft: headers.draft().map(PathBuf::from),
        method,
    })
}

/// The components the engine reads: the target GGUF (a split target by its first shard, beside
/// which the engine finds the others), its projector and a separate draft, with the method the
/// bundle declares. A standalone package is served plain, even when its file carries MTP heads:
/// heads are used only through a bundle that declares them. A speculative bundle declares its
/// method, and the engine rejects a draft that does not implement it rather than serving the
/// target plain.
pub(crate) fn engine_material(
    resolved: &ResolvedServableModelBundle,
) -> Result<ModelPackagePaths, InventoryError> {
    let method = bundle_method(&resolved.bundle, resolved.draft_model.is_some())?;
    let draft = match (&resolved.bundle, &resolved.draft_model) {
        (
            ServableModelBundle::SpeculativeDecoding {
                draft_source: SpeculativeDraftSource::Separate { .. },
                ..
            },
            Some(draft),
        ) => Some(draft_weights(draft)?),
        _ => None,
    };
    let components = &resolved.target_model.components;
    let mut target_components = components
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Shard
            )
        })
        .collect::<Vec<_>>();
    target_components.sort_by_key(|component| (component.shard_index.unwrap_or(0), &component.path));
    let target_shards = target_components
        .into_iter()
        .map(|component| component.path.clone())
        .collect::<Vec<_>>();
    if target_shards.is_empty() {
        return Err(InventoryError::NotReady(
            "model has no runnable weights".to_owned(),
        ));
    }
    let projector = if resolved.bundle.vision_enabled() {
        let projectors = components
            .iter()
            .filter(|component| component.role == ComponentRole::Projector)
            .map(|component| component.path.clone())
            .collect::<Vec<PathBuf>>();
        match projectors.as_slice() {
            [] => None,
            [projector] => Some(projector.clone()),
            _ => {
                return Err(InventoryError::InvalidRequest(
                    "model resolves more than one projector".to_owned(),
                ));
            }
        }
    } else {
        None
    };
    Ok(ModelPackagePaths {
        target_shards,
        projector,
        draft,
        method,
    })
}

/// A separate draft package's one GGUF.
fn draft_weights(draft: &ResolvedModel) -> Result<PathBuf, InventoryError> {
    let weights = draft
        .components
        .iter()
        .filter(|component| {
            matches!(
                component.role,
                ComponentRole::Weights | ComponentRole::Draft
            )
        })
        .map(|component| component.path.clone())
        .collect::<Vec<_>>();
    match weights.as_slice() {
        [path] => Ok(path.clone()),
        [] => Err(InventoryError::NotReady(
            "the draft has no runnable weights".to_owned(),
        )),
        _ => Err(InventoryError::InvalidRequest(
            "the draft resolves more than one weights file".to_owned(),
        )),
    }
}

impl ModelAssessor {
    pub(crate) async fn assess_rungs_prepared(
        &self,
        prepared: Arc<PreparedModelAssessment>,
        environment: Arc<AssessmentEnvironment>,
        admission: AssessmentAdmission<'_>,
    ) -> Result<Option<(u32, Vec<ContextRungAssessment>)>, InventoryError> {
        let context_limit = match prepared.as_ref() {
            PreparedModelAssessment::Unsupported { .. } => return Ok(None),
            PreparedModelAssessment::Planned { facts, .. } => facts.context_limit,
        };
        let depths = performance_depths(context_limit);
        let engine_environment = Arc::clone(&environment);
        let rungs = self
            .run_preparation_with_admission(admission, move || {
                assess_context_rungs(&prepared, &engine_environment.setup, &depths, PROFILE_SEQUENCES)
            })
            .await
            .map_err(|error| InventoryError::ModelOperation {
                code: "assessment_failed".to_owned(),
                message: error.to_string(),
                retryable: true,
            })?;
        Ok(rungs.map(|rungs| (context_limit, rungs)))
    }
}

pub(crate) fn tiers_for_choice(
    prepared: &PreparedModelAssessment,
    context_choice: ContextChoice,
) -> Result<Option<Vec<u32>>, InventoryError> {
    let ContextChoice::Fixed { tokens } = context_choice else {
        return Ok(None);
    };
    let PreparedModelAssessment::Planned { facts, .. } = prepared else {
        return Ok(None);
    };
    let valid = context_rungs(facts.context_limit);
    if !valid.contains(&tokens) {
        return Err(InventoryError::InvalidRequest(format!(
            "{tokens} is not a supported context rung for this model (max {})",
            facts.context_limit
        )));
    }
    Ok(Some(vec![tokens]))
}

pub(crate) fn tight_fit_from_execution(execution: Option<ModelExecution>) -> Option<TightFitContext> {
    let ModelExecution::Fits { fit, residency } = execution? else {
        return None;
    };
    let samples = match &residency {
        EngineResidency::Resident { performance }
        | EngineResidency::Streamed { performance, .. } => match performance {
            Performance::Estimated(samples) => Some(samples.as_slice()),
            Performance::Pending | Performance::Unavailable { .. } => None,
        },
    };
    let estimated_tokens_per_second = samples.and_then(|samples| {
        samples
            .iter()
            .find(|sample| sample.context_tokens == fit.fit_context_tokens)
            .or_else(|| samples.last())
            .map(|sample| sample.tokens_per_second)
    });
    Some(TightFitContext {
        tokens: fit.fit_context_tokens,
        estimated_tokens_per_second,
    })
}

async fn assess_prepared(
    scheduler: &PreparationScheduler,
    admission: AssessmentAdmission<'_>,
    prepared: Arc<PreparedModelAssessment>,
    bundle_key: &ServableModelBundleKey,
    profile: ModelAssessmentProfile,
    environment: Arc<AssessmentEnvironment>,
) -> Result<CachedModelAssessment, InventoryError> {
    let tiers_override = tiers_for_choice(&prepared, profile.context_choice)?;
    let depths = profile.performance_context_tokens.clone();
    let check_tight_fit = profile.context_choice.is_auto();
    let engine_environment = Arc::clone(&environment);
    let started = std::time::Instant::now();
    let assessed = run_with_preparation_permit(&scheduler.0, admission.priority(), move || {
        let setup = &engine_environment.setup;
        let outcome = finish_model_assessment_at_tiers(
            &prepared,
            setup,
            tiers_override.as_deref(),
            &depths,
            PROFILE_SEQUENCES,
        )?;
        let tight_fit = if matches!(
            outcome,
            EngineAssessment::Assessed {
                execution: ModelExecution::DoesNotFit(_),
                ..
            }
        ) {
            if check_tight_fit {
                assess_tight_fit_context(&prepared, setup, &depths, PROFILE_SEQUENCES)?
            } else if let ContextChoice::Fixed { tokens } = profile.context_choice {
                let below_fixed: Vec<u32> = context_rungs(profile.profile.context_length)
                    .into_iter()
                    .filter(|&tier| tier < tokens)
                    .collect();
                if below_fixed.is_empty() {
                    None
                } else {
                    match finish_model_assessment_at_tiers(
                        &prepared,
                        setup,
                        Some(&below_fixed),
                        &depths,
                        PROFILE_SEQUENCES,
                    )? {
                        EngineAssessment::Assessed {
                            execution: fits @ ModelExecution::Fits { .. },
                            ..
                        } => Some(fits),
                        _ => None,
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        Ok::<_, ModelAssessmentError>((outcome, tight_fit))
    })
    .await;
    tracing::info!(
        target.id = %bundle_key.0,
        assessment_microseconds = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        outcome = if assessed.is_ok() { "assessed" } else { "failed" },
        "engine model assessment completed"
    );
    if let Err(error) = &assessed {
        tracing::warn!(
            target.id = %bundle_key.0,
            %error,
            "engine model assessment failed"
        );
    }
    let (assessed, tight_fit) = assessed.map_err(|error| InventoryError::ModelOperation {
        code: "assessment_failed".to_owned(),
        message: error.to_string(),
        retryable: true,
    })?;
    model_assessment_with_tight_fit(
        assessed,
        tight_fit_from_execution(tight_fit),
        bundle_key,
        profile,
        &environment,
    )
}

/// Map the engine's complete result onto the service contract.
pub(crate) fn model_assessment(
    assessed: EngineAssessment,
    bundle_key: &ServableModelBundleKey,
    requested: ModelAssessmentProfile,
    environment: &AssessmentEnvironment,
) -> Result<CachedModelAssessment, InventoryError> {
    model_assessment_with_tight_fit(assessed, None, bundle_key, requested, environment)
}

pub(crate) fn model_assessment_with_tight_fit(
    assessed: EngineAssessment,
    tight_fit_context: Option<TightFitContext>,
    bundle_key: &ServableModelBundleKey,
    requested: ModelAssessmentProfile,
    environment: &AssessmentEnvironment,
) -> Result<CachedModelAssessment, InventoryError> {
    model_assessment_mapped(
        assessed,
        tight_fit_context,
        bundle_key,
        requested,
        environment,
        false,
    )
}

/// Map a cheap search recommendation assessment: fewer performance depths than a full
/// assessment, and no exact-depth validation, so search checks stay quick.
pub(crate) fn model_assessment_search(
    assessed: EngineAssessment,
    bundle_key: &ServableModelBundleKey,
    requested: ModelAssessmentProfile,
    environment: &AssessmentEnvironment,
) -> Result<CachedModelAssessment, InventoryError> {
    model_assessment_mapped(assessed, None, bundle_key, requested, environment, true)
}

fn model_assessment_mapped(
    assessed: EngineAssessment,
    tight_fit_context: Option<TightFitContext>,
    bundle_key: &ServableModelBundleKey,
    requested: ModelAssessmentProfile,
    environment: &AssessmentEnvironment,
    lenient_depths: bool,
) -> Result<CachedModelAssessment, InventoryError> {
    let (facts, execution) = match assessed {
        EngineAssessment::Unsupported {
            unsupported,
            fingerprint,
        } => {
            return Ok(unsupported_model(
                requested,
                unsupported,
                fingerprint.as_ref().map(model_fingerprint),
            ));
        }
        EngineAssessment::Assessed { facts, execution } => (facts, execution),
    };
    if facts.context_limit != requested.profile.context_length {
        return Err(InventoryError::ModelOperation {
            code: "assessment_context_mismatch".to_owned(),
            message: format!(
                "the engine serves {} context tokens but the profile names {}",
                facts.context_limit, requested.profile.context_length
            ),
            retryable: false,
        });
    }
    let projector = projector_verdict(facts.projector);
    let drafter = drafter_verdict(facts.drafter);
    let assessment_id = assessment_id(bundle_key, &requested, &environment.id);
    let profile = requested.profile;
    let assessment = match execution {
        ModelExecution::Fits {
            fit:
                ExecutionFit {
                    fit_context_tokens,
                    domains,
                    breakdown,
                    placement,
                    ..
                },
            residency,
        } => ModelAssessment::Fits {
            profile,
            served: magnitude_service_contracts::models::ServingProfile {
                context_length: fit_context_tokens,
            },
            assessment_id,
            memory: memory_assessments(&domains, environment),
            memory_breakdown: MemoryBreakdown {
                weights_bytes: breakdown.weights_bytes,
                context_bytes: breakdown.context_bytes,
                overhead_bytes: breakdown.overhead_bytes,
            },
            placement: map_model_placement(&placement, facts.mesh.as_ref()),
            residency: if lenient_depths {
                model_residency(residency, None)?
            } else {
                model_residency(residency, Some(&performance_depths(fit_context_tokens)))?
            },
            projector,
            drafter,
        },
        ModelExecution::DoesNotFit(ExecutionShortfall {
            fit_context_tokens,
            domains,
            limiting,
            deficit_bytes,
        }) => ModelAssessment::DoesNotFit {
            profile,
            shortfall: magnitude_service_contracts::models::ServingProfile {
                context_length: fit_context_tokens,
            },
            assessment_id,
            memory: memory_assessments(&domains, environment),
            limiting_resource: domain_id(limiting, environment).as_str().to_owned(),
            deficit_bytes: deficit_bytes.get(),
            projector,
            drafter,
            tight_fit_context,
            fits_without_vision: false,
        },
    };
    Ok(CachedModelAssessment {
        capabilities: capabilities(facts.capabilities),
        template_fingerprint: facts.template_fingerprint,
        fingerprint: facts.fingerprint.as_ref().map(model_fingerprint),
        profile: assessment,
    })
}

/// A package the engine cannot execute has no engine-derived capabilities or template.
fn unsupported_reason(reason: EngineUnsupportedReason) -> UnsupportedReason {
    UnsupportedReason::Known(match reason {
        EngineUnsupportedReason::Architecture { architecture } => {
            KnownUnsupportedReason::Architecture { architecture }
        }
        EngineUnsupportedReason::WeightTypes { types } => KnownUnsupportedReason::WeightTypes {
            types: types
                .into_iter()
                .map(|count| WeightTypeCount {
                    ggml_type: count.ggml_type,
                    tensor_count: count.tensor_count,
                })
                .collect(),
        },
        EngineUnsupportedReason::RopeScaling { kind } => {
            KnownUnsupportedReason::RopeScaling { kind }
        }
        EngineUnsupportedReason::UnrecognizedTensor { name } => {
            KnownUnsupportedReason::UnrecognizedTensor { name }
        }
        EngineUnsupportedReason::UnrecognizedMetadata { key } => {
            KnownUnsupportedReason::UnrecognizedMetadata { key }
        }
        EngineUnsupportedReason::Tokenizer { model, pre } => {
            KnownUnsupportedReason::Tokenizer { model, pre }
        }
        EngineUnsupportedReason::MissingMetadata { key } => {
            KnownUnsupportedReason::MissingMetadata { key }
        }
        EngineUnsupportedReason::ChatTemplate => KnownUnsupportedReason::ChatTemplate,
        EngineUnsupportedReason::KernelDomain {
            backend,
            entry,
            elements: _,
            statics,
        } => KnownUnsupportedReason::KernelDomain {
            backend,
            entry,
            statics: statics
                .into_iter()
                .map(|(name, value)| KernelStatic { name, value })
                .collect(),
        },
        EngineUnsupportedReason::Backend { backend } => KnownUnsupportedReason::Backend { backend },
        EngineUnsupportedReason::Unreadable => KnownUnsupportedReason::Unreadable,
        EngineUnsupportedReason::TargetMismatch { detail } => {
            KnownUnsupportedReason::TargetMismatch { detail }
        }
        EngineUnsupportedReason::TiedOutputHead => KnownUnsupportedReason::TiedOutputHead,
        EngineUnsupportedReason::DraftArchitecture { architecture } => {
            KnownUnsupportedReason::DraftArchitecture { architecture }
        }
    })
}

/// The engine's refusal of a model file's header alone, which search shows on a result: the
/// header interpretation assessment admits a target by, without weight types or this machine.
pub struct EngineHeaderVerdicts;

impl HeaderVerdicts for EngineHeaderVerdicts {
    fn identity(&self) -> String {
        crate::build_identity::native_build()
    }

    fn refusal(&self, header: &Directory, extent: HeaderExtent) -> Vec<UnsupportedReason> {
        let extent = match extent {
            HeaderExtent::Whole => EngineHeaderExtent::Whole,
            HeaderExtent::Leading => EngineHeaderExtent::Leading,
        };
        header_refusal(header, extent)
            .map(|unsupported| unsupported_reasons(unsupported).0)
            .unwrap_or_default()
    }
}

fn unsupported_reasons(unsupported: UnsupportedModel) -> (Vec<UnsupportedReason>, String) {
    (
        unsupported
            .reasons
            .into_iter()
            .map(unsupported_reason)
            .collect(),
        unsupported.detail,
    )
}

fn projector_verdict(verdict: EngineProjectorVerdict) -> ProjectorVerdict {
    match verdict {
        EngineProjectorVerdict::None => ProjectorVerdict::None,
        EngineProjectorVerdict::Bound => ProjectorVerdict::Bound,
        EngineProjectorVerdict::Rejected(unsupported) => {
            let (reasons, detail) = unsupported_reasons(unsupported);
            ProjectorVerdict::Rejected { reasons, detail }
        }
    }
}

fn drafter_verdict(verdict: EngineDrafterVerdict) -> DrafterVerdict {
    match verdict {
        EngineDrafterVerdict::None => DrafterVerdict::None,
        EngineDrafterVerdict::Bound {
            method,
            memory_bytes,
        } => DrafterVerdict::Bound {
            method: match method {
                EngineSpeculativeMethod::Mtp => SpeculativeMethod::Mtp,
                EngineSpeculativeMethod::DFlash => SpeculativeMethod::DFlash,
                EngineSpeculativeMethod::DFlash2 => SpeculativeMethod::DFlash2,
                EngineSpeculativeMethod::DSpark => SpeculativeMethod::DSpark,
                EngineSpeculativeMethod::LiLiCorr => SpeculativeMethod::LiLiCorr,
            },
            memory_bytes,
        },
        EngineDrafterVerdict::Rejected(unsupported) => {
            let (reasons, detail) = unsupported_reasons(unsupported);
            DrafterVerdict::Rejected { reasons, detail }
        }
    }
}

/// The contract's form of the engine's fingerprint, which shares its every field: it
/// destructures its source and builds its target whole, so a field either form gains or loses
/// fails to compile until it follows.
pub(crate) fn model_fingerprint(fingerprint: &EngineModelFingerprint) -> ModelFingerprint {
    let EngineModelFingerprint {
        architecture,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        vocab_size,
        expert_count,
        tokenizer_digest,
    } = fingerprint.clone();
    ModelFingerprint {
        architecture,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        vocab_size,
        expert_count,
        tokenizer_digest,
    }
}

fn unsupported_model(
    requested: ModelAssessmentProfile,
    unsupported: UnsupportedModel,
    fingerprint: Option<ModelFingerprint>,
) -> CachedModelAssessment {
    let (reasons, detail) = unsupported_reasons(unsupported);
    // A file the engine refused before establishing a context (and with no training context in its
    // header) has no serving profile, never a zero-token one.
    let profile = Some(requested.profile).filter(|profile| profile.context_length > 0);
    unsupported_assessment(profile, reasons, detail, fingerprint)
}

/// A file whose header or bytes cannot be read: refused before the engine sees it, without a
/// serving profile.
pub(crate) fn unreadable_assessment(detail: String) -> CachedModelAssessment {
    refused_assessment(
        vec![UnsupportedReason::Known(KnownUnsupportedReason::Unreadable)],
        detail,
    )
}

/// A model refused for `reasons` before the engine sees it, without a serving profile.
pub(crate) fn refused_assessment(
    reasons: Vec<UnsupportedReason>,
    detail: String,
) -> CachedModelAssessment {
    unsupported_assessment(None, reasons, detail, None)
}

fn unsupported_assessment(
    profile: Option<magnitude_service_contracts::models::ServingProfile>,
    reasons: Vec<UnsupportedReason>,
    detail: String,
    fingerprint: Option<ModelFingerprint>,
) -> CachedModelAssessment {
    CachedModelAssessment {
        capabilities: ModelCapabilities {
            vision: false,
            tools: false,
            structured_output: false,
            reasoning: ModelReasoningCapabilities {
                supported: false,
                efforts: Vec::new(),
                default_effort: None,
            },
        },
        template_fingerprint: String::new(),
        fingerprint,
        profile: ModelAssessment::Unsupported {
            profile,
            reasons,
            detail,
        },
    }
}

fn capabilities(capabilities: EngineCapabilities) -> ModelCapabilities {
    ModelCapabilities {
        vision: capabilities.vision,
        tools: capabilities.tools,
        structured_output: capabilities.structured_output,
        reasoning: ModelReasoningCapabilities {
            supported: capabilities.reasoning.supported(),
            efforts: capabilities.reasoning.efforts,
            default_effort: capabilities.reasoning.default_effort,
        },
    }
}

fn domain_id(domain: seismic::StoreId, environment: &AssessmentEnvironment) -> MemoryDomainId {
    crate::memory_domains::store_domain_id(&environment.setup.structure.topology, domain)
}

/// How a fitting model holds its weights on the contract, with its speed held so.
pub(crate) fn map_model_residency(
    residency: EngineResidency,
    depths: &[u32],
) -> Result<ModelResidency, InventoryError> {
    model_residency(residency, Some(depths))
}

pub(crate) fn map_model_placement(
    placement: &magnitude_executor::assessment::ModelPlacement,
    mesh: Option<&magnitude_engine::assessment::MeshAssessmentSummary>,
) -> ModelPlacement {
    ModelPlacement {
        device_bytes: placement.device_bytes,
        host_bytes: placement.host_bytes,
        disk_bytes: placement.disk_bytes,
        lookup_disk_bytes: placement.lookup_disk_bytes,
        mesh: mesh.map(|m| magnitude_service_contracts::models::ModelMeshPlacement {
            gpu_count: u32::try_from(m.gpu_count).unwrap_or(1),
            devices: m
                .devices
                .iter()
                .map(|sel| magnitude_service_contracts::HardwareDeviceId::new(sel.to_string()))
                .collect(),
            split_percents: m.split_percents.clone(),
            gpu_split_bytes: m.gpu_split_bytes.clone(),
            interconnect: m.interconnect.map(crate::assessment::environment::hardware_interconnect),
            single_gpu_reason: m.single_gpu_reason.clone(),
        }),
    }
}

fn model_residency(
    residency: EngineResidency,
    depths: Option<&[u32]>,
) -> Result<ModelResidency, InventoryError> {
    Ok(match residency {
        EngineResidency::Resident { performance } => ModelResidency::Resident {
            performance: model_performance(performance, depths)?,
        },
        EngineResidency::Streamed {
            shares,
            performance,
            floor_performance,
            ..
        } => ModelResidency::Streamed {
            bank: streamed_bank(shares),
            performance: model_performance(performance, depths)?.into(),
            floor_performance: model_performance(floor_performance, depths)?.into(),
        },
    })
}

/// A streamed fit's bank on the contract, whose bounds its shares uphold.
fn streamed_bank(shares: magnitude_executor::assessment::ExpertShares) -> StreamedBank {
    StreamedBankParts {
        experts: shares.experts(),
        slots: shares.slots(),
        floor_slots: shares.floor(),
        cold_experts: match shares.cold() {
            magnitude_executor::assessment::ColdSource::HostTier { cache_bytes, .. } => ColdExperts::HostRam { cache_bytes: *cache_bytes },
            magnitude_executor::assessment::ColdSource::File(_) => ColdExperts::Disk,
        },
    }
    .try_into()
    .expect("expert shares uphold a streamed bank's bounds")
}

/// A fitting model's speed on the contract: estimated at exactly the requested depths, pending,
/// or unavailable with why.
fn model_performance(
    performance: Performance,
    depths: Option<&[u32]>,
) -> Result<ModelPerformance, InventoryError> {
    Ok(match performance {
        Performance::Pending => ModelPerformance::Pending,
        Performance::Unavailable { reason } => ModelPerformance::Unavailable {
            failure: ModelFailure {
                code: "performance_unavailable".to_owned(),
                message: reason,
                retryable: false,
            },
        },
        Performance::Estimated(estimates) => {
            let samples = estimates
                .iter()
                .map(performance_evidence)
                .collect::<Vec<_>>();
            if depths.is_some_and(|depths| {
                samples
                    .iter()
                    .map(|sample| sample.context_tokens)
                    .ne(depths.iter().copied())
            }) {
                return Err(InventoryError::ModelOperation {
                    code: "assessment_incomplete".to_owned(),
                    message: "the engine did not estimate every requested depth".to_owned(),
                    retryable: false,
                });
            }
            ModelPerformance::Estimated { samples }
        }
    })
}

fn memory_assessments(
    domains: &[DomainFit],
    environment: &AssessmentEnvironment,
) -> Vec<MemoryAssessment> {
    domains
        .iter()
        .map(|domain| MemoryAssessment {
            memory_domain_id: domain_id(domain.domain, environment),
            capacity_bytes: domain.capacity_bytes,
            required_bytes: domain.required_bytes,
            remaining_bytes: domain.remaining_bytes,
        })
        .collect()
}

fn performance_evidence(estimate: &PerformanceEstimate) -> PerformanceEvidence {
    PerformanceEvidence {
        context_tokens: estimate.context_tokens,
        estimated_tokens_per_second: estimate.tokens_per_second,
    }
}

fn assessment_id(
    bundle_key: &ServableModelBundleKey,
    profile: &ModelAssessmentProfile,
    environment: &AssessmentEnvironmentId,
) -> ModelAssessmentId {
    let mut digest = Sha256::new();
    digest.update(bundle_key.0.as_bytes());
    digest.update(profile.profile.context_length.to_le_bytes());
    match profile.context_choice {
        ContextChoice::Auto => digest.update([0u8]),
        ContextChoice::Fixed { tokens } => {
            digest.update([1u8]);
            digest.update(tokens.to_le_bytes());
        }
    }
    digest.update(environment.0.as_bytes());
    for context_tokens in &profile.performance_context_tokens {
        digest.update(context_tokens.to_le_bytes());
    }
    ModelAssessmentId(format!("assessment_{:x}", digest.finalize()))
}

fn bundle_input(bundle: ServableModelBundle) -> ModelBundleInput {
    match bundle {
        ServableModelBundle::Standalone { package, vision } => ModelBundleInput::Standalone {
            package: ModelPackageOperand::SourceBacked { package },
            vision,
        },
        ServableModelBundle::SpeculativeDecoding {
            target,
            draft_source,
            method,
            vision,
        } => ModelBundleInput::SpeculativeDecoding {
            target: ModelPackageOperand::SourceBacked { package: target },
            draft_source: match draft_source {
                SpeculativeDraftSource::Embedded => SpeculativeDraftSourceInput::Embedded,
                SpeculativeDraftSource::Separate { draft } => {
                    SpeculativeDraftSourceInput::Separate {
                        draft: ModelPackageOperand::SourceBacked { package: draft },
                    }
                }
            },
            method,
            vision,
        },
    }
}

/// The dropped disposition of a target whose material could not be resolved.
pub fn assessment_drop_failure(error: InventoryError) -> ModelFailure {
    match error {
        error @ (InventoryError::InvalidId(_)
        | InventoryError::InvalidRequest(_)
        | InventoryError::NotFound(_)) => ModelFailure {
            code: "invalid_target".to_owned(),
            message: error.to_string(),
            retryable: false,
        },
        InventoryError::ModelOperation {
            code,
            message,
            retryable: false,
        } => ModelFailure {
            code,
            message,
            retryable: false,
        },
        error => inventory_model_failure(error),
    }
}

pub fn inventory_model_failure(error: InventoryError) -> ModelFailure {
    let (code, retryable) = match &error {
        InventoryError::InvalidId(_) => ("invalid_id".to_owned(), false),
        InventoryError::InvalidRequest(_) => ("invalid_request".to_owned(), false),
        InventoryError::NotFound(_) => ("not_found".to_owned(), false),
        InventoryError::NotReady(_) => ("not_ready".to_owned(), true),
        InventoryError::Busy(_) => ("busy".to_owned(), true),
        InventoryError::Loaded(_) => ("already_loaded".to_owned(), false),
        InventoryError::DeletionUnsafe(_) => ("deletion_unsafe".to_owned(), false),
        InventoryError::Unsupported(_) => ("unsupported".to_owned(), false),
        InventoryError::DoesNotFit(_) => ("model_does_not_fit".to_owned(), false),
        InventoryError::ModelUnsupported { .. } => ("model_unsupported".to_owned(), false),
        InventoryError::Io(_) => ("io_failed".to_owned(), true),
        InventoryError::Upstream(_) => ("upstream_failed".to_owned(), true),
        InventoryError::Integrity(_) => ("integrity_failed".to_owned(), false),
        InventoryError::ConcurrentMutation(_) => ("concurrent_mutation".to_owned(), true),
        InventoryError::ModelOperation {
            code, retryable, ..
        } => (code.clone(), *retryable),
        InventoryError::Internal(_) => ("internal".to_owned(), true),
    };
    ModelFailure {
        code,
        message: error.to_string(),
        retryable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An unsupported file whose context is unknown has no serving profile, never a zero-token one;
    /// one with a context keeps it.
    #[test]
    fn an_unsupported_model_never_has_a_zero_context_profile() {
        let profile = |context_length| ModelAssessmentProfile {
            profile: magnitude_service_contracts::models::ServingProfile { context_length },
            performance_context_tokens: Vec::new(),
            context_choice: ContextChoice::Auto,
        };
        let unsupported = || {
            UnsupportedModel::reason(
                EngineUnsupportedReason::Architecture {
                    architecture: "deepseek4".to_owned(),
                },
                "no registered model family",
            )
        };
        let profile_of = |assessment: CachedModelAssessment| match assessment.profile {
            ModelAssessment::Unsupported { profile, .. } => profile,
            other => panic!("not unsupported: {other:?}"),
        };
        assert_eq!(
            profile_of(unsupported_model(profile(0), unsupported(), None)),
            None
        );
        assert_eq!(
            profile_of(unsupported_model(profile(4096), unsupported(), None)),
            Some(magnitude_service_contracts::models::ServingProfile {
                context_length: 4096
            })
        );
        assert_eq!(
            profile_of(unreadable_assessment("truncated".to_owned())),
            None
        );
    }

    /// A readable header that omits a required key names it rather than reading as unreadable.
    #[test]
    fn a_missing_key_keeps_its_name_in_the_contract() {
        let key = "nemotron_h_moe.attention.layer_norm_epsilon";
        let (reasons, detail) = unsupported_reasons(UnsupportedModel::reason(
            EngineUnsupportedReason::MissingMetadata {
                key: key.to_owned(),
            },
            format!("missing metadata {key}"),
        ));
        assert_eq!(
            reasons,
            [UnsupportedReason::Known(
                KnownUnsupportedReason::MissingMetadata {
                    key: key.to_owned()
                }
            )]
        );
        assert_eq!(detail, format!("missing metadata {key}"));
    }

    fn resolved_model(path: &str) -> ResolvedModel {
        use magnitude_service_contracts::{
            ContentId, InventoryEntryId, InventoryModel, InventoryProperties, ModelAvailability,
            ModelLocation, ModelSource, ResolvedComponent,
        };
        ResolvedModel {
            model: InventoryModel {
                id: InventoryEntryId(path.to_owned()),
                content_id: ContentId(path.to_owned()),
                created: 0,
                name: path.to_owned(),
                supported_parameters: Vec::new(),
                availability: ModelAvailability::Available { ready_at: 0 },
                source: ModelSource::Local {
                    declared_by: magnitude_service_contracts::LocalDeclaration::Discovery,
                },
                location: ModelLocation::Directory {
                    source_id: "source".to_owned(),
                    root: PathBuf::from("/models"),
                    components: Vec::new(),
                    total_bytes: 1,
                    integrity: magnitude_service_contracts::Integrity::Unverified {
                        reason: "test".to_owned(),
                    },
                },
                properties: InventoryProperties::Inspected {
                    architecture: None,
                    quantization: None,
                    quantization_name: None,
                    parameter_count: None,
                    active_parameter_count: None,
                    training_context_length: None,
                    nextn_predict_layers: None,
                    tokenizer: None,
                    base_models: Vec::new(),
                    evidence_fingerprint: "test".to_owned(),
                },
                operations: Vec::new(),
                updated_at: 0,
            },
            components: vec![ResolvedComponent {
                path: PathBuf::from("/models").join(path),
                role: ComponentRole::Weights,
                shard_index: None,
                relationship: None,
            }],
        }
    }

    fn package(id: &str) -> magnitude_service_contracts::models::ModelPackage {
        use magnitude_service_contracts::models::{
            ModelFile, ModelFileId, ModelFileRole, ModelPackage, ModelPackageId,
            ModelPackageProperties, ModelPackageSource,
        };
        ModelPackage {
            id: ModelPackageId(id.to_owned()),
            source: ModelPackageSource::Local {
                path: PathBuf::from("/models"),
            },
            files: vec![ModelFile {
                id: ModelFileId(id.to_owned()),
                path: PathBuf::from(format!("{id}.gguf")),
                role: ModelFileRole::Weights,
                size_bytes: 1,
                tensor_storage_bytes: None,
                sha256: "a".repeat(64),
            }],
            relationships: Vec::new(),
            properties: ModelPackageProperties {
                format: "gguf".to_owned(),
                quantization: "unknown".to_owned(),
                quantization_name: "unknown".to_owned(),
                architecture: "test".to_owned(),
                maximum_context_length: None,
                intrinsic_model_id: None,
                intrinsic_quality_id: None,
            },
        }
    }

    fn speculative(draft: bool, method: SpeculativeMethod) -> ResolvedServableModelBundle {
        ResolvedServableModelBundle::new(
            ServableModelBundle::SpeculativeDecoding {
                target: package("target"),
                draft_source: if draft {
                    SpeculativeDraftSource::Separate {
                        draft: package("draft"),
                    }
                } else {
                    SpeculativeDraftSource::Embedded
                },
                method,
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            resolved_model("target.gguf"),
            draft.then(|| resolved_model("draft.gguf")),
        )
    }

    /// The engine reads a separate-draft bundle's draft with the bundle's
    /// declared method; a method its draft source cannot carry is refused.
    #[test]
    fn engine_material_carries_the_declared_draft_and_method() {
        for (method, expected) in [
            (SpeculativeMethod::DFlash, ModelMethod::DFlash),
            (SpeculativeMethod::DFlash2, ModelMethod::DFlash2),
            (SpeculativeMethod::DSpark, ModelMethod::DSpark),
            (SpeculativeMethod::LiLiCorr, ModelMethod::LiLiCorr),
            (SpeculativeMethod::Mtp, ModelMethod::Mtp),
        ] {
            let material = engine_material(&speculative(true, method)).unwrap();
            assert_eq!(material.target(), std::path::Path::new("/models/target.gguf"));
            assert_eq!(material.draft, Some(PathBuf::from("/models/draft.gguf")));
            assert_eq!(material.method, expected);
        }
        let standalone = engine_material(&ResolvedServableModelBundle::new(
            ServableModelBundle::Standalone {
                package: package("target"),
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            resolved_model("target.gguf"),
            None,
        ))
        .unwrap();
        assert_eq!(
            (standalone.draft, standalone.method),
            (None, ModelMethod::Plain),
            "a standalone package never drafts with heads its file carries"
        );
        let embedded = engine_material(&speculative(false, SpeculativeMethod::Mtp)).unwrap();
        assert_eq!((embedded.draft, embedded.method), (None, ModelMethod::Mtp));
        for (draft, method) in [
            (false, SpeculativeMethod::DFlash),
            (false, SpeculativeMethod::DFlash2),
            (false, SpeculativeMethod::DSpark),
            (false, SpeculativeMethod::LiLiCorr),
        ] {
            assert!(matches!(
                engine_material(&speculative(draft, method)),
                Err(InventoryError::InvalidRequest(_))
            ));
        }
    }

    #[test]
    fn engine_material_drops_projector_when_vision_is_disabled() {
        use magnitude_service_contracts::models::VisionChoice;
        use magnitude_service_contracts::{ComponentRole, ResolvedComponent};

        let mut target_resolved = resolved_model("target.gguf");
        target_resolved.components.push(ResolvedComponent {
            path: PathBuf::from("/models/mmproj.gguf"),
            role: ComponentRole::Projector,
            shard_index: None,
            relationship: None,
        });

        let with_vision = engine_material(&ResolvedServableModelBundle::new(
            ServableModelBundle::Standalone {
                package: package("target"),
                vision: VisionChoice::Auto,
            },
            target_resolved.clone(),
            None,
        ))
        .unwrap();
        assert_eq!(
            with_vision.projector,
            Some(PathBuf::from("/models/mmproj.gguf"))
        );

        let without_vision = engine_material(&ResolvedServableModelBundle::new(
            ServableModelBundle::Standalone {
                package: package("target"),
                vision: VisionChoice::Disabled,
            },
            target_resolved,
            None,
        ))
        .unwrap();
        assert_eq!(without_vision.projector, None);
    }

    /// A streamed fit reaches the contract with its bank's shares of each routed layer's experts
    /// and its speeds; a resident fit keeps its speed.
    #[test]
    fn a_streamed_fit_reaches_the_contract_with_its_shares() {
        let shares = magnitude_executor::assessment::ExpertShares::new(
            64,
            192,
            std::num::NonZeroU64::new(256).unwrap(),
            magnitude_executor::assessment::ColdSource::HostTier { slots: 256, cache_bytes: 9_000_000_000 },
        );
        assert_eq!(
            model_residency(
                EngineResidency::Streamed {
                    shares,
                    performance: Performance::Pending,
                    floor_performance: Performance::Pending,
                },
                Some(&[25_000]),
            )
            .unwrap(),
            ModelResidency::Streamed {
                bank: StreamedBankParts {
                    experts: std::num::NonZeroU64::new(256).unwrap(),
                    slots: 192,
                    floor_slots: 64,
                    cold_experts: ColdExperts::HostRam { cache_bytes: 9_000_000_000 },
                }
                .try_into()
                .unwrap(),
                performance: ModelPerformance::Pending,
                floor_performance: ModelPerformance::Pending,
            }
        );
        assert_eq!(
            model_residency(
                EngineResidency::Resident {
                    performance: Performance::Pending,
                },
                Some(&[25_000]),
            )
            .unwrap(),
            ModelResidency::Resident {
                performance: ModelPerformance::Pending,
            }
        );
    }

    #[test]
    fn performance_depths_filter_to_the_context_and_end_at_it() {
        assert_eq!(
            performance_depths(262_144),
            [25_000, 50_000, 75_000, 262_144]
        );
        assert_eq!(performance_depths(50_000), [25_000, 50_000]);
        assert_eq!(performance_depths(32_768), [25_000, 32_768]);
        assert_eq!(performance_depths(8_192), [8_192]);
    }

    #[test]
    fn desired_effective_and_discovered_targets_share_one_assessment_identity() {
        let environment = AssessmentEnvironmentId("environment".to_owned());
        let bundle = ServableModelBundleKey("bundle".to_owned());
        let profile = ModelAssessmentProfile {
            profile: magnitude_service_contracts::models::ServingProfile {
                context_length: 8_192,
            },
            performance_context_tokens: vec![8_192],
            context_choice: ContextChoice::Auto,
        };
        assert_eq!(
            AssessmentWorkKey::new(&environment, &bundle, &profile),
            AssessmentWorkKey::new(&environment, &bundle, &profile.clone()),
        );
        assert_ne!(
            AssessmentWorkKey::new(&environment, &bundle, &profile),
            AssessmentWorkKey::new(
                &AssessmentEnvironmentId("other".to_owned()),
                &bundle,
                &profile
            ),
        );
    }

    #[test]
    fn stable_artifact_rejection_is_scoped_to_one_assessment_target() {
        let failure = assessment_drop_failure(InventoryError::ModelOperation {
            code: "invalid_split_layout".to_owned(),
            message: "the shard layout is invalid".to_owned(),
            retryable: false,
        });
        assert_eq!(failure.code, "invalid_split_layout");
        assert!(!failure.retryable);

        let operational = assessment_drop_failure(InventoryError::ModelOperation {
            code: "assessment_failed".to_owned(),
            message: "the header could not be read".to_owned(),
            retryable: true,
        });
        assert_eq!(operational.code, "assessment_failed");
        assert!(operational.retryable);
    }

    #[test]
    fn unreadable_material_is_not_retried() {
        let unreadable = preparation_error(ModelAssessmentError::Artifact(
            magnitude_artifacts::Error::Invalid("truncated header".to_owned()),
        ));
        assert!(matches!(
            unreadable,
            InventoryError::ModelOperation { retryable: false, ref code, .. } if code == "unreadable_artifact"
        ));
        let operational = preparation_error(ModelAssessmentError::Planning("busy".to_owned()));
        assert!(matches!(
            operational,
            InventoryError::ModelOperation {
                retryable: true,
                ..
            }
        ));
    }

    #[test]
    fn engine_estimates_map_one_to_one() {
        let evidence = performance_evidence(&PerformanceEstimate {
            context_tokens: 50_000,
            tokens_per_second: 10.0,
        });
        assert_eq!(evidence.context_tokens, 50_000);
        assert_eq!(evidence.estimated_tokens_per_second, 10.0);
    }

    #[tokio::test]
    async fn preparation_permit_bounds_concurrency_even_on_caller_cancellation() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let scheduler = AssessmentScheduler::new(1, 1);
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(std::sync::Barrier::new(2));

        // Start a first preparation and cancel its caller future while the blocking
        // closure is still running. Because the permit moves into the blocking closure,
        // a second caller must still wait until the first blocking closure exits.
        let p1 = Arc::clone(&scheduler);
        let a1 = Arc::clone(&active);
        let pk1 = Arc::clone(&peak);
        let s1 = Arc::clone(&started);
        let r1 = Arc::clone(&release);
        let cancelled = tokio::spawn(async move {
            run_with_preparation_permit(&p1, AssessmentPriority::BackgroundCatalog, move || {
                let now = a1.fetch_add(1, Ordering::SeqCst) + 1;
                pk1.fetch_max(now, Ordering::SeqCst);
                s1.notify_one();
                r1.wait();
                a1.fetch_sub(1, Ordering::SeqCst);
            })
            .await
        });
        started.notified().await;
        cancelled.abort();
        let _ = cancelled.await;

        let p2 = Arc::clone(&scheduler);
        let a2 = Arc::clone(&active);
        let pk2 = Arc::clone(&peak);
        let second = tokio::spawn(async move {
            run_with_preparation_permit(&p2, AssessmentPriority::BackgroundCatalog, move || {
                let now = a2.fetch_add(1, Ordering::SeqCst) + 1;
                pk2.fetch_max(now, Ordering::SeqCst);
                a2.fetch_sub(1, Ordering::SeqCst);
            })
            .await
        });

        tokio::time::sleep(Duration::from_millis(25)).await;
        assert!(
            !second.is_finished(),
            "second preparation started before cancelled blocking preparation released its permit"
        );
        release.wait();
        second.await.expect("second preparation finished");
        assert_eq!(peak.load(Ordering::SeqCst), 1);
        assert_eq!(scheduler.active_counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn cancelled_preparation_skips_blocking_work_after_waiting_for_permit() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::Duration;

        let scheduler = AssessmentScheduler::new(1, 1);
        let held = scheduler.acquire(AssessmentPriority::BackgroundCatalog).await;
        let cancelled = Arc::new(AtomicBool::new(false));
        let ran = Arc::new(AtomicUsize::new(0));

        let p = Arc::clone(&scheduler);
        let c = Arc::clone(&cancelled);
        let r = Arc::clone(&ran);
        let waiter = tokio::spawn(async move {
            run_with_preparation_permit_cancellable(
                &p,
                AssessmentPriority::BackgroundCatalog,
                &c,
                move || {
                    r.fetch_add(1, Ordering::SeqCst);
                },
            )
            .await
        });

        tokio::time::sleep(Duration::from_millis(20)).await;
        cancelled.store(true, Ordering::SeqCst);
        drop(held);

        let result = waiter.await.expect("waiter finished");
        assert!(result.is_none(), "cancelled task must skip blocking work");
        assert_eq!(ran.load(Ordering::SeqCst), 0);
        assert_eq!(scheduler.active_counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn interactive_overtakes_queued_background_jobs_in_priority_order() {
        let scheduler = AssessmentScheduler::new(1, 1);
        let holder = scheduler.acquire(AssessmentPriority::BackgroundCatalog).await;

        let order = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let mut bg_handles = Vec::new();
        for i in 0..60 {
            let s = Arc::clone(&scheduler);
            let o = Arc::clone(&order);
            bg_handles.push(tokio::spawn(async move {
                let _permit = s.acquire(AssessmentPriority::BackgroundCatalog).await;
                o.lock().unwrap().push(format!("bg-{i}"));
            }));
        }
        // Let background tasks queue behind `holder`.
        tokio::task::yield_now().await;
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;

        let s_frontier = Arc::clone(&scheduler);
        let o_frontier = Arc::clone(&order);
        let frontier_handle = tokio::spawn(async move {
            let _permit = s_frontier.acquire(AssessmentPriority::CatalogFrontier).await;
            o_frontier.lock().unwrap().push("frontier".to_owned());
        });

        let s_local = Arc::clone(&scheduler);
        let o_local = Arc::clone(&order);
        let local_handle = tokio::spawn(async move {
            let _permit = s_local.acquire(AssessmentPriority::LocalModels).await;
            o_local.lock().unwrap().push("local".to_owned());
        });

        let s_interactive = Arc::clone(&scheduler);
        let o_interactive = Arc::clone(&order);
        let interactive_handle = tokio::spawn(async move {
            let _permit = s_interactive.acquire(AssessmentPriority::Interactive).await;
            o_interactive.lock().unwrap().push("interactive".to_owned());
        });

        tokio::task::yield_now().await;
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        drop(holder);

        interactive_handle.await.unwrap();
        local_handle.await.unwrap();
        frontier_handle.await.unwrap();
        for handle in bg_handles {
            handle.await.unwrap();
        }

        let recorded = order.lock().unwrap();
        assert_eq!(recorded.len(), 63);
        assert_eq!(recorded[0], "interactive");
        assert_eq!(recorded[1], "local");
        assert_eq!(recorded[2], "frontier");
        assert_eq!(scheduler.active_counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn interactive_gets_reserved_fast_lane_when_background_concurrency_is_one() {
        let scheduler = AssessmentScheduler::new(1, 2);
        let bg_holder = scheduler.acquire(AssessmentPriority::BackgroundCatalog).await;
        assert_eq!(scheduler.active_counts(), (1, 1, 0));

        // A second background job must wait because background_concurrency == 1.
        let s_bg2 = Arc::clone(&scheduler);
        let bg2 = tokio::spawn(async move {
            let _permit = s_bg2.acquire(AssessmentPriority::CatalogFrontier).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        assert!(!bg2.is_finished(), "second background job must respect background_concurrency=1");

        // An Interactive job enters the reserved fast-lane slot immediately without waiting on bg_holder.
        let interactive_permit = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            scheduler.acquire(AssessmentPriority::Interactive),
        )
        .await
        .expect("interactive job must enter reserved fast lane immediately");
        assert_eq!(scheduler.active_counts(), (2, 1, 0));

        drop(interactive_permit);
        drop(bg_holder);
        bg2.await.unwrap();
        assert_eq!(scheduler.active_counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn idle_drip_is_capped_at_one_and_yields_to_higher_tiers() {
        let scheduler = AssessmentScheduler::new(2, 3);
        let drip1 = scheduler.acquire(AssessmentPriority::IdleDrip).await;
        assert_eq!(scheduler.active_counts(), (1, 1, 1));

        // Second IdleDrip must wait even though background_concurrency == 2.
        let s_drip2 = Arc::clone(&scheduler);
        let order = Arc::new(std::sync::Mutex::new(Vec::<&'static str>::new()));
        let o_drip2 = Arc::clone(&order);
        let drip2 = tokio::spawn(async move {
            let _permit = s_drip2.acquire(AssessmentPriority::IdleDrip).await;
            o_drip2.lock().unwrap().push("drip2");
        });
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        assert!(!drip2.is_finished(), "IdleDrip concurrency must be capped at 1");

        // Fill the second background slot with BackgroundCatalog, then queue another BackgroundCatalog.
        let bg1 = scheduler.acquire(AssessmentPriority::BackgroundCatalog).await;
        assert_eq!(scheduler.active_counts(), (2, 2, 1));
        let s_bg2 = Arc::clone(&scheduler);
        let o_bg2 = Arc::clone(&order);
        let bg2 = tokio::spawn(async move {
            let _permit = s_bg2.acquire(AssessmentPriority::BackgroundCatalog).await;
            o_bg2.lock().unwrap().push("bg2");
        });
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;

        // Releasing drip1 must wake bg2 ahead of drip2.
        drop(drip1);
        bg2.await.unwrap();
        drop(bg1);
        drip2.await.unwrap();

        assert_eq!(*order.lock().unwrap(), vec!["bg2", "drip2"]);
        assert_eq!(scheduler.active_counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn cancelling_waiters_before_or_after_wakeup_never_leaks_permits() {
        let scheduler = AssessmentScheduler::new(1, 1);
        let holder = scheduler.acquire(AssessmentPriority::BackgroundCatalog).await;

        // Queue a CatalogFrontier waiter and an IdleDrip waiter, then abort CatalogFrontier before wake.
        let s_cancelled = Arc::clone(&scheduler);
        let cancelled = tokio::spawn(async move {
            let _permit = s_cancelled.acquire(AssessmentPriority::CatalogFrontier).await;
        });
        let s_drip = Arc::clone(&scheduler);
        let drip = tokio::spawn(async move {
            let _permit = s_drip.acquire(AssessmentPriority::IdleDrip).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;

        cancelled.abort();
        let _ = cancelled.await;

        // Drop holder: closed CatalogFrontier waiter is skipped and IdleDrip wakes cleanly.
        drop(holder);
        tokio::time::timeout(std::time::Duration::from_millis(100), drip)
            .await
            .expect("IdleDrip must wake after higher waiter is cancelled")
            .unwrap();
        assert_eq!(scheduler.active_counts(), (0, 0, 0));

        // Now test cancelling a waiter AFTER wakeup permit is sent into its oneshot channel:
        let holder2 = scheduler.acquire(AssessmentPriority::BackgroundCatalog).await;
        let mut rx_future = Box::pin(scheduler.acquire(AssessmentPriority::CatalogFrontier));
        // Poll once so it registers its waiter in the queue.
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(rx_future.as_mut(), &mut cx).is_pending());
        // Drop holder2: sends SchedulerPermit into rx_future's oneshot channel.
        drop(holder2);
        assert_eq!(scheduler.active_counts(), (1, 1, 0));
        // Drop rx_future WITHOUT polling it again: must drop the buffered SchedulerPermit and release!
        drop(rx_future);
        assert_eq!(scheduler.active_counts(), (0, 0, 0));
    }

    #[tokio::test]
    async fn foreground_pause_blocks_background_allows_interactive_and_resumes_on_drop() {
        let scheduler = AssessmentScheduler::new(2, 3);
        let in_flight = scheduler.acquire(AssessmentPriority::BackgroundCatalog).await;

        let pause = scheduler.pause();

        // New background tiers must wait while paused, while Interactive is admitted immediately.
        let s_bg = Arc::clone(&scheduler);
        let bg_task = tokio::spawn(async move {
            let _permit = s_bg.acquire(AssessmentPriority::LocalModels).await;
        });
        let s_drip = Arc::clone(&scheduler);
        let drip_task = tokio::spawn(async move {
            let _permit = s_drip.acquire(AssessmentPriority::IdleDrip).await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        assert!(!bg_task.is_finished(), "background work must remain paused");
        assert!(!drip_task.is_finished(), "idle drip must remain paused");

        let interactive = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            scheduler.acquire(AssessmentPriority::Interactive),
        )
        .await
        .expect("Interactive must not be blocked by foreground background pause");
        drop(interactive);

        // wait_background_idle completes as soon as the already-running background permit drops.
        let s_idle = Arc::clone(&scheduler);
        let idle_wait = tokio::spawn(async move {
            s_idle.wait_background_idle().await;
        });
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert!(!idle_wait.is_finished(), "must wait for in-flight background work");
        drop(in_flight);
        tokio::time::timeout(std::time::Duration::from_millis(100), idle_wait)
            .await
            .expect("idle wait must wake once in-flight background work finishes")
            .unwrap();
        assert!(!bg_task.is_finished(), "paused background waiters stay queued after drain");

        // Dropping the pause guard immediately resumes queued background waiters.
        drop(pause);
        tokio::time::timeout(std::time::Duration::from_millis(100), bg_task)
            .await
            .expect("background waiter must wake after pause drops")
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_millis(100), drip_task)
            .await
            .expect("idle drip waiter must wake after pause drops")
            .unwrap();
        assert_eq!(scheduler.active_counts(), (0, 0, 0));
    }
}

async fn run_with_preparation_permit<T, F>(
    scheduler: &Arc<AssessmentScheduler>,
    priority: AssessmentPriority,
    work: F,
) -> T
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let permit = scheduler.acquire(priority).await;
    let burst_workers = (priority == AssessmentPriority::Interactive)
        .then(|| interactive_thread_split().1);
    // Move the permit into the blocking closure so cancelling the caller future (e.g. a
    // search recommendation timeout) cannot release the permit before the blocking thread
    // finishes. Throttled heap trimming runs at most once every 3s (never per-prep storm),
    // alongside full release on settle (`release_caches`).
    magnitude_service_utils::blocking::run(move || {
        let output = {
            let _permit = permit;
            let _burst = burst_workers.map(seismic::threads::pool::acquire_burst);
            work()
        };
        crate::allocator::release_throttled();
        output
    })
    .await
}

async fn run_with_preparation_permit_cancellable<T, F>(
    scheduler: &Arc<AssessmentScheduler>,
    priority: AssessmentPriority,
    cancelled: &Arc<std::sync::atomic::AtomicBool>,
    work: F,
) -> Option<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    use std::sync::atomic::Ordering;

    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let permit = scheduler.acquire(priority).await;
    if cancelled.load(Ordering::Relaxed) {
        return None;
    }
    let cancelled = Arc::clone(cancelled);
    let burst_workers = (priority == AssessmentPriority::Interactive)
        .then(|| interactive_thread_split().1);
    magnitude_service_utils::blocking::run(move || {
        let output = {
            let _permit = permit;
            if cancelled.load(Ordering::Relaxed) {
                return None;
            }
            let _burst = burst_workers.map(seismic::threads::pool::acquire_burst);
            Some(work())
        };
        crate::allocator::release_throttled();
        output
    })
    .await
}
