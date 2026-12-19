//! Model residency: the singleton residency actor that owns instance identity, lifecycle,
//! leases, FIFO replacement, idle release, stop and retirement proof (integration spec §10).
//!
//! The actor is independent of what is resident. A [`ModelResidencyDriver`] loads, supervises
//! and releases workers and names the resident payload a lease hands out.

pub mod controller;
mod optimization;
pub mod supervisor;
pub mod worker;

use std::sync::Arc;

use magnitude_serving::source::ModelLoadDetails;

use magnitude_service_contracts::InventoryError;
use magnitude_service_contracts::models::{
    ContextChoice, DrafterChoice, LoadedPackages, MemoryShortage, MemoryShortageDomain, ModelId,
    ModelInstance, ModelInstanceAllocation, ModelInstanceFailure, ModelInstanceId,
    ModelInstanceLifecycle, ModelInstancesInvalidation, ModelInstancesSnapshot, ModelLoadDevice,
    ModelLoadPlan, ModelLoadStage, ModelPackageId, ModelReleaseReason, ModelServingConfiguration,
    ModelStoppingAllocation,
};

/// The failure code of a load that fits the machine but could not be given its memory.
pub const MEMORY_SHORTAGE_FAILURE_CODE: &str = "memory_shortage";

/// The failure code of a load or serving worker terminated by GPU device loss.
pub const DEVICE_LOST_FAILURE_CODE: &str = "device_lost";

/// Consecutive `device_lost` failures without a healthy recovery before
/// automatic inference-triggered loads trip the circuit breaker.
///
/// One transient `device_lost` allows a single recovery attempt so a transient
/// GPU reset can self-heal; a second consecutive `device_lost` confirms the
/// fault persists and halts automatic reloads until an explicit model load
/// (`ResidencyAcquisition::Warm`) or service/hardware reset.
const DEVICE_LOST_TRIP_THRESHOLD: u32 = 2;

/// Minimum time a `Ready` instance must remain alive without failing before
/// its stability clears a prior `device_lost` streak.
const DEVICE_LOST_HEALTHY_WINDOW: std::time::Duration = std::time::Duration::from_secs(30);

/// Single-owner circuit breaker for consecutive GPU `device_lost` failures in
/// [`ModelResidency`].
#[derive(Default)]
struct DeviceLostBreaker {
    consecutive: u32,
    last_message: Option<String>,
}

impl DeviceLostBreaker {
    fn is_tripped(&self) -> bool {
        self.consecutive >= DEVICE_LOST_TRIP_THRESHOLD
    }

    fn reset(&mut self) {
        self.consecutive = 0;
        self.last_message = None;
    }

    fn tripped_message(&self) -> String {
        let base = format!(
            "automatic model recovery paused after {} consecutive GPU device loss failures; reload the model explicitly or restart the service once the GPU has recovered",
            self.consecutive,
        );
        match &self.last_message {
            Some(detail) if !detail.is_empty() => format!("{base} (last failure: {detail})"),
            _ => base,
        }
    }

    fn tripped_inventory_error(&self) -> InventoryError {
        InventoryError::ModelOperation {
            code: DEVICE_LOST_FAILURE_CODE.to_owned(),
            message: self.tripped_message(),
            retryable: false,
        }
    }

    /// Record a `device_lost` failure (during load or while serving). Returns
    /// the failure unchanged below threshold (`retryable: true` for a single
    /// transient loss), or non-retryable with breaker-tripped guidance once
    /// [`DEVICE_LOST_TRIP_THRESHOLD`] consecutive failures occur.
    fn record(&mut self, failure: ModelOperationFailure) -> ModelOperationFailure {
        debug_assert_eq!(failure.code(), DEVICE_LOST_FAILURE_CODE);
        self.consecutive = self.consecutive.saturating_add(1);
        self.last_message = Some(failure.message());
        if self.is_tripped() {
            ModelOperationFailure::new(
                DEVICE_LOST_FAILURE_CODE,
                self.tripped_message(),
                false,
            )
        } else {
            failure
        }
    }
}

/// Observes model loading: its stage and completed fraction in `[0, 1]`.
pub type LoadingObserver = Arc<dyn Fn(ModelLoadStage, f32, Option<ModelLoadDetails>) + Send + Sync>;

pub enum ResidencyAcquisition {
    Inference { progress: Option<LoadingObserver> },
    Warm,
}

pub enum ResidencyGrant<R> {
    Lease(ResidencyLease<R>),
    Ready(ModelInstance),
}

/// One hold on a ready instance. While any lease is held the instance is neither idle-released
/// nor drained; dropping the lease releases the hold.
pub struct ResidencyLease<R> {
    instance_id: ModelInstanceId,
    resident: R,
    release: LeaseRelease,
}

struct LeaseRelease {
    notifier: ResidencyNotifier,
    instance_id: ModelInstanceId,
    token: u64,
}

impl Drop for LeaseRelease {
    fn drop(&mut self) {
        self.notifier.send(ResidencyNotification::LeaseReleased {
            instance_id: self.instance_id.clone(),
            token: self.token,
        });
    }
}

impl<R> ResidencyLease<R> {
    pub fn instance_id(&self) -> &ModelInstanceId {
        &self.instance_id
    }

    pub fn resident(&self) -> &R {
        &self.resident
    }

    /// The resident payload and the guard whose drop releases the lease.
    pub fn into_parts(self) -> (R, impl Send + Sync + 'static) {
        (self.resident, self.release)
    }
}

struct AcquisitionWaiter<R> {
    target: ResolvedResidencyTarget,
    purpose: ResidencyAcquisition,
    reply: tokio::sync::oneshot::Sender<Result<ResidencyGrant<R>, InventoryError>>,
}

impl<R> AcquisitionWaiter<R> {
    fn is_warm(&self) -> bool {
        matches!(self.purpose, ResidencyAcquisition::Warm)
    }

    fn is_inference(&self) -> bool {
        matches!(self.purpose, ResidencyAcquisition::Inference { .. })
    }
}

#[derive(Clone, PartialEq, Eq)]
pub struct ResolvedResidencyTarget {
    pub model_id: ModelId,
    pub configuration: ModelServingConfiguration,
    pub drafter_choice: DrafterChoice,
    pub context_choice: ContextChoice,
    /// The serving configuration fingerprint: exact bundle identity and serving profile.
    pub configuration_key: String,
    /// When the model's drafter is selected automatically (`DrafterChoice::Auto`), the
    /// fingerprint of its target package and serving profile alone (excluding the auto-selected
    /// drafter). Two targets with the same `model_id` and matching `stable_auto_key` are
    /// compatible so background `Auto` drafter admission flips never tear down an in-flight
    /// or ready instance; explicit user drafter choices (`None` / `Reference`), target package
    /// changes, and context profile changes leave this `None` or change it and still trigger
    /// immediate replacement.
    pub stable_auto_key: Option<String>,
}

impl ResolvedResidencyTarget {
    /// Whether `self` and `other` represent compatible serving targets for the same instance.
    pub fn matches(&self, other: &Self) -> bool {
        target_matches(
            &self.model_id,
            &self.configuration_key,
            self.stable_auto_key.as_deref(),
            other,
        )
    }
}

fn target_matches(
    model_id: &ModelId,
    configuration_key: &str,
    stable_auto_key: Option<&str>,
    other: &ResolvedResidencyTarget,
) -> bool {
    if *model_id != other.model_id {
        return false;
    }
    if configuration_key == other.configuration_key {
        return true;
    }
    stable_auto_key.is_some() && stable_auto_key == other.stable_auto_key.as_deref()
}

/// The process that holds a resident model.
pub trait ResidencyWorker: Send + Sync {
    fn pid(&self) -> Option<u32>;
    fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>>;
    /// End the worker now, attached requests failing: the kill is sent, never waited for (a
    /// driver can delay the kernel's reap without bound), and its retirement is shown by
    /// [`Self::try_wait`]. An error is a kill that could not be sent.
    fn terminate(&self, code: &str, reason: &str) -> std::io::Result<()>;
    /// [`Self::terminate`] where what follows shows the worker's retirement or reports it
    /// unproven (its owner polls [`Self::try_wait`]): a kill that could not be sent is logged.
    fn end(&self, code: &str, reason: &str) {
        if let Err(error) = self.terminate(code, reason) {
            tracing::error!(%error, code, "the inference worker's kill could not be sent");
        }
    }
    /// Ask the worker to unload and exit; attached requests end with the unload.
    fn shutdown(&self);
    /// Whether the worker has answered its shutdown: it serves nothing more, every request it
    /// held answered, and what is left of it is its release.
    fn answered_shutdown(&self) -> bool;
    /// Whether the worker's IPC connection has already closed without answering `Unloaded`
    /// (e.g. crash, `SIGKILL`/`SIGABRT`, or broken pipe). When true, sending `shutdown()` and
    /// waiting for an `Unloaded` answer cannot succeed; release terminates immediately if the
    /// process has not yet exited.
    fn connection_closed(&self) -> bool {
        false
    }
    /// Non-blocking OS-level check for whether the worker process has already exited
    /// or entered an exiting/zombie state (such as macOS `?E` / `P_WEXIT` while its
    /// IPC pipe file descriptors remain open). Returns `Some(reason)` when the
    /// process is definitely gone or tearing down and cannot keep serving.
    fn process_exiting_reason(&self) -> Option<String> {
        match self.try_wait() {
            Ok(Some(status)) => Some(format!("inference worker process exited ({status})")),
            _ => None,
        }
    }
    /// The loss of the worker, `error`, as the service reports it, whether the worker was loading
    /// or serving: with its exit status and the tail of its standard error, where a panic or a
    /// fault reported itself. Blocking: the status is observed for up to a second, as the
    /// protocol stream closes just before the process is reaped.
    fn loss(&self, error: &dyn std::fmt::Display) -> String;
    /// Non-blocking [`Self::loss`]: inspects any already-available exit status (`try_wait`) and
    /// buffered stderr diagnostics immediately without sleeping on `EXIT_OBSERVATION`, so
    /// supervising a dead resident transitions residency out of `Ready` immediately.
    fn loss_now(&self, error: &dyn std::fmt::Display) -> String {
        self.loss(error)
    }
}

fn verify_worker_retirement(worker: &dyn ResidencyWorker) -> Result<(), ModelOperationFailure> {
    match worker.try_wait() {
        Ok(Some(_)) => Ok(()),
        Ok(None) => Err(ModelOperationFailure::new(
            "worker_retirement_failed",
            "inference worker retirement remains unproven",
            true,
        )),
        Err(error) => Err(ModelOperationFailure::new(
            "worker_retirement_failed",
            format!("cannot verify inference worker retirement: {error}"),
            true,
        )),
    }
}

pub struct PreparedResidency<R> {
    pub package_ids: Vec<ModelPackageId>,
    /// Opaque handle keeping the instance's file-reader holds (`HeldConfiguration` /
    /// `ReadersHold`) owned by [`ModelResidency`] across `Ready` and `Releasing` until worker
    /// retirement is verified in `finish_stopped`.
    pub file_hold: Option<Arc<dyn Send + Sync>>,
    pub allocation: ModelInstanceAllocation,
    /// The primary device the worker opened.
    pub device: ModelLoadDevice,
    /// All active devices the worker opened, in rank order.
    pub devices: Vec<ModelLoadDevice>,
    /// Multi-GPU placement summary when applicable.
    pub mesh: Option<magnitude_service_contracts::models::ModelMeshPlacement>,
    pub worker: Arc<dyn ResidencyWorker>,
    pub resident: R,
}

struct LoadingResidency<R> {
    details: Option<ModelLoadDetails>,
    instance: ModelInstance,
    configuration: ModelServingConfiguration,
    configuration_key: String,
    stable_auto_key: Option<String>,
    operation: tokio::task::JoinHandle<()>,
    gate: LoadGate,
    worker: Option<Arc<dyn ResidencyWorker>>,
    warm: bool,
    waiters: Vec<AcquisitionWaiter<R>>,
}

impl<R> LoadingResidency<R> {
    fn matches(&self, target: &ResolvedResidencyTarget) -> bool {
        target_matches(
            &self.instance.model_id,
            &self.configuration_key,
            self.stable_auto_key.as_deref(),
            target,
        )
    }
}

struct ReadyResidency<R> {
    instance: ModelInstance,
    configuration_key: String,
    stable_auto_key: Option<String>,
    resources: ResidentResources<R>,
    idle_deadline: Option<tokio::time::Instant>,
    ready_since: tokio::time::Instant,
}

impl<R> ReadyResidency<R> {
    fn matches(&self, target: &ResolvedResidencyTarget) -> bool {
        target_matches(
            &self.instance.model_id,
            &self.configuration_key,
            self.stable_auto_key.as_deref(),
            target,
        )
    }
}

impl<R> ReadyResidency<R> {
    fn stopping(&self, reason: ModelReleaseReason) -> ModelInstance {
        ModelInstance {
            id: self.instance.id.clone(),
            model_id: self.instance.model_id.clone(),
            lifecycle: ModelInstanceLifecycle::Stopping {
                reason,
                allocation: ModelStoppingAllocation::Resident {
                    allocation: match &self.instance.lifecycle {
                        ModelInstanceLifecycle::Ready { allocation, .. } => allocation.clone(),
                        _ => unreachable!("Ready residency must project Ready lifecycle"),
                    },
                },
            },
        }
    }
}

struct ResidentResources<R> {
    package_ids: Vec<ModelPackageId>,
    file_hold: Option<Arc<dyn Send + Sync>>,
    worker: Arc<dyn ResidencyWorker>,
    resident: R,
    leases: std::collections::BTreeSet<u64>,
}

#[derive(Clone)]
pub struct ReleaseControl {
    interrupt: tokio::sync::watch::Sender<bool>,
    worker: Arc<dyn ResidencyWorker>,
}

impl ReleaseControl {
    pub fn new(
        interrupt: tokio::sync::watch::Sender<bool>,
        worker: Arc<dyn ResidencyWorker>,
    ) -> Self {
        Self { interrupt, worker }
    }

    fn interrupt(&self) {
        self.interrupt.send_replace(true);
    }
}

enum ReleaseOperation<R> {
    StoppingLoad {
        operation: magnitude_service_utils::owner::Owner,
        worker: Option<Arc<dyn ResidencyWorker>>,
    },
    Draining {
        resources: ResidentResources<R>,
    },
    Stopping {
        control: ReleaseControl,
    },
    RetirementFailed {
        worker: Arc<dyn ResidencyWorker>,
        failure: ModelOperationFailure,
    },
}

struct ReleasingResidency<R> {
    instance: ModelInstance,
    package_ids: Vec<ModelPackageId>,
    /// File-reader hold kept alive until `finish_stopped` proves the worker has exited and drops
    /// `ReleasingResidency` synchronously before replying `Ok(())` to `stop_replies`.
    file_hold: Option<Arc<dyn Send + Sync>>,
    reason: ModelReleaseReason,
    terminal_failure: Option<ModelOperationFailure>,
    operation: ReleaseOperation<R>,
    stop_replies: Vec<tokio::sync::oneshot::Sender<Result<(), InventoryError>>>,
}

enum ResidencyState<R> {
    Vacant,
    Loading(LoadingResidency<R>),
    Ready(ReadyResidency<R>),
    Releasing(ReleasingResidency<R>),
}

/// Actor inputs that carry no resident payload: every lease, permit and driver task sends
/// these, whatever is resident. They share the command channel so their order with load
/// completion is preserved.
pub enum ResidencyNotification {
    LoadWorkerStarted {
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
    },
    LoadProgress {
        instance_id: ModelInstanceId,
        stage: ModelLoadStage,
        fraction: f32,
        details: Option<ModelLoadDetails>,
        planned_allocation: Option<ModelLoadPlan>,
    },
    LoadingStopCompleted {
        instance_id: ModelInstanceId,
    },
    LeaseReleased {
        instance_id: ModelInstanceId,
        token: u64,
    },
    ReleaseFinished {
        instance_id: ModelInstanceId,
        result: Result<(), ModelOperationFailure>,
    },
    WorkerFailed {
        instance_id: ModelInstanceId,
        failure: ModelOperationFailure,
    },
    ReleaseRequested {
        instance_id: ModelInstanceId,
        reason: ModelReleaseReason,
    },
    /// The loading instance refreshed its automatic-drafter configuration after standing
    /// measurements settled, before spawning its load worker.
    LoadConfigurationUpdated {
        instance_id: ModelInstanceId,
        configuration: Box<ModelServingConfiguration>,
        configuration_key: String,
        stable_auto_key: Option<String>,
    },
    /// The resident instance's latest memory standing.
    AllocationObserved {
        instance_id: ModelInstanceId,
        allocation: ModelInstanceAllocation,
    },
}

enum ResidencyCommand<R> {
    Acquire(AcquisitionWaiter<R>),
    AcquisitionCancelled,
    Lease {
        instance_id: ModelInstanceId,
        reply: tokio::sync::oneshot::Sender<Result<ResidencyLease<R>, InventoryError>>,
    },
    Stop {
        instance_id: ModelInstanceId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    },
    ReleaseIdleModel {
        model_id: ModelId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    },
    RefreshIdleTimeout {
        reply: tokio::sync::oneshot::Sender<()>,
    },
    Snapshot {
        reply: tokio::sync::oneshot::Sender<ModelInstancesSnapshot>,
    },
    ActiveModel {
        reply: tokio::sync::oneshot::Sender<Option<ModelId>>,
    },
    ReleasePackages {
        package_ids: Vec<ModelPackageId>,
        loaded: LoadedPackages,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    },
    LoadFinished {
        instance_id: ModelInstanceId,
        result: Result<PreparedResidency<R>, ModelOperationFailure>,
    },
    Shutdown {
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    },
    Notification(ResidencyNotification),
}

/// Sends payload-free notifications to the actor, whatever its resident type.
#[derive(Clone)]
pub struct ResidencyNotifier {
    send: Arc<dyn Fn(ResidencyNotification) + Send + Sync>,
}

impl ResidencyNotifier {
    pub fn send(&self, notification: ResidencyNotification) {
        (self.send)(notification);
    }
}

/// Sends the result of a load to the actor.
pub struct LoadCompletion<R> {
    commands: tokio::sync::mpsc::UnboundedSender<ResidencyCommand<R>>,
}

impl<R> Clone for LoadCompletion<R> {
    fn clone(&self) -> Self {
        Self {
            commands: self.commands.clone(),
        }
    }
}

impl<R> LoadCompletion<R> {
    pub fn finish(
        &self,
        instance_id: ModelInstanceId,
        result: Result<PreparedResidency<R>, ModelOperationFailure>,
    ) {
        let _ = self.commands.send(ResidencyCommand::LoadFinished {
            instance_id,
            result,
        });
    }
}

/// The actor's inbound channel and change broadcast.
pub struct ResidencyClient<R> {
    commands: tokio::sync::mpsc::UnboundedSender<ResidencyCommand<R>>,
    changes: tokio::sync::broadcast::Sender<ModelInstancesInvalidation>,
}

impl<R> Clone for ResidencyClient<R> {
    fn clone(&self) -> Self {
        Self {
            commands: self.commands.clone(),
            changes: self.changes.clone(),
        }
    }
}

/// The receiving end of a [`ResidencyClient`], consumed by the actor.
pub struct ResidencyInbox<R> {
    commands: tokio::sync::mpsc::UnboundedReceiver<ResidencyCommand<R>>,
}

fn owner_stopped() -> InventoryError {
    InventoryError::Internal("model residency owner stopped".to_owned())
}

/// Wake the actor after a waiting caller disappears, even when a lease keeps its
/// replacement from progressing. Close the reply before waking the owner.
struct PendingAcquisition<'a, R> {
    commands: &'a tokio::sync::mpsc::UnboundedSender<ResidencyCommand<R>>,
    response: tokio::sync::oneshot::Receiver<Result<ResidencyGrant<R>, InventoryError>>,
    pending: bool,
}

impl<R> Drop for PendingAcquisition<'_, R> {
    fn drop(&mut self) {
        if self.pending {
            self.response.close();
            let _ = self.commands.send(ResidencyCommand::AcquisitionCancelled);
        }
    }
}

impl<R: Send + 'static> ResidencyClient<R> {
    pub fn channel() -> (Self, ResidencyInbox<R>) {
        let (commands, command_receiver) = tokio::sync::mpsc::unbounded_channel();
        let (changes, _) = tokio::sync::broadcast::channel(16);
        (
            Self { commands, changes },
            ResidencyInbox {
                commands: command_receiver,
            },
        )
    }

    pub fn notifier(&self) -> ResidencyNotifier {
        let commands = self.commands.clone();
        ResidencyNotifier {
            send: Arc::new(move |notification| {
                let _ = commands.send(ResidencyCommand::Notification(notification));
            }),
        }
    }

    pub fn load_completion(&self) -> LoadCompletion<R> {
        LoadCompletion {
            commands: self.commands.clone(),
        }
    }

    pub async fn acquire(
        &self,
        target: ResolvedResidencyTarget,
        purpose: ResidencyAcquisition,
    ) -> Result<ResidencyGrant<R>, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Acquire(AcquisitionWaiter {
                target,
                purpose,
                reply,
            }))
            .map_err(|_| owner_stopped())?;
        let mut acquisition = PendingAcquisition { commands: &self.commands, response, pending: true };
        let result = (&mut acquisition.response).await;
        acquisition.pending = false;
        result.map_err(|_| owner_stopped())?
    }

    pub async fn lease(
        &self,
        instance_id: ModelInstanceId,
    ) -> Result<ResidencyLease<R>, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Lease { instance_id, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    pub async fn stop(&self, instance_id: ModelInstanceId) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Stop { instance_id, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    /// Unload `model_id` immediately if it is currently resident and idle (no active leases and no
    /// queued waiters). If it is actively serving a request or not loaded, this is a no-op.
    pub async fn release_idle_model(&self, model_id: ModelId) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::ReleaseIdleModel { model_id, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    /// Recompute the active idle-unload deadline from the driver's current timeout without
    /// unloading or restarting the resident model.
    pub async fn refresh_idle_timeout(&self) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::RefreshIdleTimeout { reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())
    }

    pub async fn snapshot(&self) -> Result<ModelInstancesSnapshot, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Snapshot { reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())
    }

    /// The currently active model ID for inference fallback: the `Ready` or `Loading` model, or
    /// the next queued replacement if one is pending.
    pub async fn active_model(&self) -> Result<Option<ModelId>, InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::ActiveModel { reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())
    }

    /// Let go of the model loading or serving one of `package_ids`, for their removal, which
    /// no load of them begins during (T4 of the removal state machine): it refuses the removal
    /// ([`InventoryError::Loaded`]), or, as `loaded` says, is stopped as its user stops it, and
    /// this answers once its release has ended.
    pub async fn release_packages(
        &self,
        package_ids: Vec<ModelPackageId>,
        loaded: LoadedPackages,
    ) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::ReleasePackages { package_ids, loaded, reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    /// Gracefully stop any active or loading model instance and prove its worker has exited
    /// before the residency actor itself is torn down.
    pub async fn shutdown(&self) -> Result<(), InventoryError> {
        let (reply, response) = tokio::sync::oneshot::channel();
        self.commands
            .send(ResidencyCommand::Shutdown { reply })
            .map_err(|_| owner_stopped())?;
        response.await.map_err(|_| owner_stopped())?
    }

    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<ModelInstancesInvalidation> {
        self.changes.subscribe()
    }
}

#[derive(Clone, Debug)]
pub enum ModelOperationFailure {
    Operation {
        code: String,
        message: String,
        retryable: bool,
    },
    MemoryShortage {
        store: seismic::StoreIdentity,
        shortage: MemoryShortage,
    },
    /// The weight bound is below the load's least weights: the caller's bound, which no wait
    /// clears, so never retryable. Reported to clients as an operation failure of its own code
    /// with both numbers in its message: the bound is the service's evaluation's
    /// (`serve --weight-cap`), which no client sets.
    WeightBound(magnitude_engine::error::WeightBoundBelowWeights),
}

pub(super) fn memory_shortage_domain(store: &seismic::StoreIdentity) -> MemoryShortageDomain {
    match store {
        seismic::StoreIdentity::HostRam => MemoryShortageDomain::SystemMemory,
        seismic::StoreIdentity::DeviceMemory(_) => MemoryShortageDomain::GpuMemory,
        seismic::StoreIdentity::Volume(_) => MemoryShortageDomain::Storage,
    }
}

#[derive(Clone, Copy)]
enum RoundingMode {
    Up,
    Down,
}

/// Format a byte count in decimal MB/GB/TB/PB with 1 decimal digit (trimming
/// `.0`), matching `packages/client-common/src/utils/format-bytes.ts`'s
/// `formatMemorySize`.
///
/// Uses exact integer tenths (`div_ceil` for `Up`, truncating `/` for `Down`)
/// so whenever `required_bytes > available_bytes`, formatting `required_bytes`
/// with [`RoundingMode::Up`] and `available_bytes` with [`RoundingMode::Down`]
/// strictly guarantees `formatted_required > formatted_available` with zero
/// IEEE-754 boundary drift.
fn format_memory_size(bytes: u64, rounding: RoundingMode) -> String {
    const UNITS: [(&str, u64); 4] = [
        ("MB", 1_000_000),
        ("GB", 1_000_000_000),
        ("TB", 1_000_000_000_000),
        ("PB", 1_000_000_000_000_000),
    ];
    let mut unit_index = 0usize;
    while unit_index + 1 < UNITS.len() && bytes >= UNITS[unit_index + 1].1 {
        unit_index += 1;
    }
    let to_tenths = |idx: usize| -> u64 {
        let tenth_bytes = UNITS[idx].1 / 10;
        match rounding {
            RoundingMode::Up => bytes.div_ceil(tenth_bytes),
            RoundingMode::Down => bytes / tenth_bytes,
        }
    };
    let mut tenths = to_tenths(unit_index);
    if tenths >= 10_000 && unit_index + 1 < UNITS.len() {
        unit_index += 1;
        tenths = to_tenths(unit_index);
    }
    let whole = tenths / 10;
    let frac = tenths % 10;
    let unit = UNITS[unit_index].0;
    if frac == 0 {
        format!("{whole} {unit}")
    } else {
        format!("{whole}.{frac} {unit}")
    }
}

fn memory_shortage_message(store: &seismic::StoreIdentity, shortage: &MemoryShortage) -> String {
    match shortage {
        MemoryShortage::Blocked {
            required_bytes,
            available_bytes,
            domain,
        } => {
            let domain = domain.unwrap_or_else(|| memory_shortage_domain(store));
            let required = format_memory_size(*required_bytes, RoundingMode::Up);
            let available = format_memory_size(*available_bytes, RoundingMode::Down);
            match domain {
                MemoryShortageDomain::GpuMemory => format!(
                    "Not enough GPU memory (VRAM) right now. This model needs {required} of GPU memory (VRAM) and {available} is available. Close other apps or services using the GPU, or choose a smaller model."
                ),
                MemoryShortageDomain::SystemMemory => format!(
                    "Not enough system memory right now. This model needs {required} of system memory and {available} is available. Quit apps you aren't using, or choose a smaller model."
                ),
                MemoryShortageDomain::Storage => format!(
                    "Not enough storage right now. This model needs {required} of storage and {available} is available. Free up disk space, or choose a smaller model."
                ),
            }
        }
    }
}

impl ModelOperationFailure {
    pub fn new(code: impl Into<String>, message: impl Into<String>, retryable: bool) -> Self {
        Self::Operation {
            code: code.into(),
            message: message.into(),
            retryable,
        }
    }

    pub fn code(&self) -> &str {
        match self {
            Self::Operation { code, .. } => code,
            Self::MemoryShortage { .. } => MEMORY_SHORTAGE_FAILURE_CODE,
            Self::WeightBound(_) => magnitude_serving::error::WEIGHT_BOUND_BELOW_WEIGHTS,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::Operation { message, .. } => message.clone(),
            Self::MemoryShortage { store, shortage } => memory_shortage_message(store, shortage),
            Self::WeightBound(bound) => bound.to_string(),
        }
    }

    pub fn retryable(&self) -> bool {
        match self {
            Self::Operation { retryable, .. } => *retryable,
            Self::MemoryShortage { .. } => true,
            Self::WeightBound(_) => false,
        }
    }

    fn into_instance_failure(self) -> ModelInstanceFailure {
        match self {
            Self::Operation {
                code,
                message,
                retryable,
            } => ModelInstanceFailure::Operation {
                code,
                message,
                retryable,
            },
            Self::MemoryShortage { store, shortage } => ModelInstanceFailure::MemoryShortage {
                code: MEMORY_SHORTAGE_FAILURE_CODE.to_owned(),
                message: memory_shortage_message(&store, &shortage),
                retryable: true,
                shortage,
            },
            Self::WeightBound(bound) => ModelInstanceFailure::Operation {
                code: magnitude_serving::error::WEIGHT_BOUND_BELOW_WEIGHTS.to_owned(),
                message: bound.to_string(),
                retryable: false,
            },
        }
    }
}

fn stopped_instance_preparation_error(reason: &ModelReleaseReason) -> InventoryError {
    if matches!(
        reason,
        ModelReleaseReason::UserStop | ModelReleaseReason::Replacement
    ) {
        return InventoryError::ModelOperation {
            code: "model_instance_stopped".to_owned(),
            message: "model instance was stopped".to_owned(),
            retryable: false,
        };
    }
    InventoryError::NotReady(format!(
        "model instance stopped during request preparation: {reason:?}"
    ))
}

impl From<InventoryError> for ModelOperationFailure {
    fn from(error: InventoryError) -> Self {
        match error {
            InventoryError::ModelOperation {
                code,
                message,
                retryable,
            } => Self::new(code, message, retryable),
            error => Self::new("model_transition_failed", error.to_string(), true),
        }
    }
}

/// A load's sequence of workers, which the driver's load runs: it starts each worker through
/// [`Self::start`] and holds the sequence until its last worker is done with. Its pair
/// ([`LoadGate`]) is the actor's.
pub struct LoadSequence {
    abandoned: Arc<std::sync::atomic::AtomicBool>,
    ended: tokio::sync::watch::Sender<bool>,
}

/// The actor's end of a load's sequence: abandoning it closes the sequence to new workers at
/// once, and its end is when the sequence, dropped by its load, is done with every worker.
pub struct LoadGate {
    abandoned: Arc<std::sync::atomic::AtomicBool>,
    ended: tokio::sync::watch::Receiver<bool>,
}

/// A load's sequence and the actor's gate on it.
fn load_sequence() -> (LoadSequence, LoadGate) {
    let abandoned = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (ended, receiver) = tokio::sync::watch::channel(false);
    (
        LoadSequence { abandoned: Arc::clone(&abandoned), ended },
        LoadGate { abandoned, ended: receiver },
    )
}

impl LoadSequence {
    /// Start a worker by `start` (its spawn and the announcement that hands it to the actor),
    /// unless the load is abandoned. A start begun before the abandonment announces its worker to
    /// the stopping load, which ends it; the stop completes only once the sequence is done
    /// ([`LoadGate::ended`]), so no worker is announced after.
    pub fn start<T>(&self, start: impl FnOnce() -> T) -> Option<T> {
        (!self.abandoned.load(std::sync::atomic::Ordering::Acquire)).then(start)
    }
}

impl Drop for LoadSequence {
    fn drop(&mut self) {
        self.ended.send_replace(true);
    }
}

impl LoadGate {
    /// Start no further worker of the load.
    fn abandon(&self) {
        self.abandoned.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Once the sequence is done with every worker it started.
    fn ended(&self) -> impl std::future::Future<Output = ()> + Send + 'static {
        let mut ended = self.ended.clone();
        async move {
            // A dropped sequence sent its end as it dropped.
            let _ = ended.wait_for(|ended| *ended).await;
        }
    }
}

/// Liveness verdict for a currently `Ready` resident engine observed on demand
/// (e.g. before granting a lease or serving a snapshot) before the supervisor's
/// asynchronous notification arrives.
pub enum ResidentHealth {
    /// The worker connection is still open and serving.
    Serving,
    /// The worker unloaded its model under memory pressure.
    MemoryPressure,
    /// The worker stopped serving unexpectedly (crash, exit, device lost, broken pipe).
    Failed(ModelOperationFailure),
}

/// Loads, supervises and releases workers for the actor.
pub trait ModelResidencyDriver: Clone + Send + Sync + 'static {
    /// What a lease on a ready instance hands out.
    type Resident: Clone + Send + Sync + 'static;
    fn client(&self) -> &ResidencyClient<Self::Resident>;
    fn next_instance_id(&self) -> ModelInstanceId;
    /// Start loading `target` as `instance_id`, its workers started through `sequence`, which
    /// the load holds until it is done with every worker.
    fn start_model_load(
        &self,
        instance_id: ModelInstanceId,
        target: ResolvedResidencyTarget,
        sequence: LoadSequence,
    ) -> Result<tokio::task::JoinHandle<()>, InventoryError>;
    fn start_worker_release(
        &self,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        interrupt_immediately: bool,
    ) -> ReleaseControl;
    fn supervise_worker(
        &self,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        resident: Self::Resident,
    );
    /// Non-blocking liveness check for a currently `Ready` resident engine.
    fn check_resident(
        &self,
        _resident: &Self::Resident,
        _worker: &dyn ResidencyWorker,
    ) -> ResidentHealth {
        ResidentHealth::Serving
    }
    fn idle_timeout(&self) -> Option<std::time::Duration>;
    /// Residency's demand for the device (an instance loading, ready or releasing, or a load
    /// queued) ended: the driver lets go of the device it held across the gaps between a release
    /// and the next load.
    fn demand_ended(&self);
    /// The ready instance holding `resident` is idle (no lease holds it), or none is.
    fn resident_idle(&self, resident: Option<(&ModelInstanceId, &Self::Resident)>);
    /// The idle ready instance was leased for a request, which ends its idleness.
    fn resident_leased(&self);
}

pub struct ModelResidency<D: ModelResidencyDriver> {
    controller: D,
    state: ResidencyState<D::Resident>,
    queue: std::collections::VecDeque<AcquisitionWaiter<D::Resident>>,
    /// Each model's most recent terminal occurrence, in publication order.
    terminals: Vec<ModelInstance>,
    revision: u64,
    next_lease_token: u64,
    /// The ready instance last published idle ([`ModelResidencyDriver::resident_idle`]).
    idle: Option<ModelInstanceId>,
    /// Whether residency has demand for the device, as it last stood: its end is the driver's
    /// to act on ([`ModelResidencyDriver::demand_ended`]).
    demanded: bool,
    /// Circuit breaker tracking consecutive `device_lost` failures across loads and serving.
    device_lost: DeviceLostBreaker,
    /// Once graceful shutdown has begun, no new load or acquisition may start.
    shutting_down: bool,
}

impl<D: ModelResidencyDriver> ModelResidency<D> {
    pub fn new(controller: D) -> Self {
        Self::new_with_revision(controller, 0)
    }

    pub fn new_with_revision(controller: D, initial_revision: u64) -> Self {
        Self {
            controller,
            state: ResidencyState::Vacant,
            queue: std::collections::VecDeque::new(),
            terminals: Vec::new(),
            revision: initial_revision,
            next_lease_token: 1,
            idle: None,
            demanded: false,
            device_lost: DeviceLostBreaker::default(),
            shutting_down: false,
        }
    }

    /// Publish the ready instance's idleness once it changes: idle while no lease holds it.
    fn publish_idle(&mut self) {
        let idle = match &self.state {
            ResidencyState::Ready(ready) if ready.resources.leases.is_empty() => Some(ready),
            _ => None,
        };
        let instance = idle.map(|ready| ready.instance.id.clone());
        if instance != self.idle {
            self.controller.resident_idle(idle.map(|ready| (&ready.instance.id, &ready.resources.resident)));
            self.idle = instance;
        }
    }

    /// Serve the actor until its client and every load completion are gone.
    pub async fn run(mut self, mut inbox: ResidencyInbox<D::Resident>) {
        let mut retirement_retry_deadline: Option<tokio::time::Instant> = None;
        loop {
            let idle_deadline = match &self.state {
                ResidencyState::Ready(ready) => ready.idle_deadline,
                _ => None,
            };
            if matches!(
                &self.state,
                ResidencyState::Releasing(ReleasingResidency {
                    operation: ReleaseOperation::RetirementFailed { .. },
                    ..
                })
            ) {
                retirement_retry_deadline
                    .get_or_insert_with(|| tokio::time::Instant::now() + worker::RETIREMENT_RETRY);
            } else {
                retirement_retry_deadline = None;
            }
            let idle = async move {
                match idle_deadline {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending().await,
                }
            };
            let retry_retirement = async move {
                match retirement_retry_deadline {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                biased;
                command = inbox.commands.recv() => match command {
                    Some(command) => self.handle(command),
                    None => break,
                },
                () = idle => {}
                () = retry_retirement => {
                    retirement_retry_deadline = None;
                    self.reconcile_retirement_failure();
                }
            }
            self.idle_expired();
            self.publish_idle();
            self.publish_demand();
        }
        self.shutdown();
        self.publish_idle();
        self.publish_demand();
    }

    /// Tell the driver once residency's demand for the device ends: a load takes the device as
    /// demand begins, so its start is the load's, and only its end the driver's.
    fn publish_demand(&mut self) {
        let demanded = !matches!(self.state, ResidencyState::Vacant) || !self.queue.is_empty();
        if self.demanded && !demanded {
            self.controller.demand_ended();
        }
        self.demanded = demanded;
    }

    fn handle(&mut self, command: ResidencyCommand<D::Resident>) {
        match command {
            ResidencyCommand::Acquire(waiter) => self.acquire(waiter),
            ResidencyCommand::AcquisitionCancelled => {
                self.reconcile_loading();
                self.reconcile_waiters();
            }
            ResidencyCommand::Lease { instance_id, reply } => {
                let result = self.lease_exact(&instance_id);
                let _ = reply.send(result);
            }
            ResidencyCommand::Stop { instance_id, reply } => self.stop(instance_id, reply),
            ResidencyCommand::ReleaseIdleModel { model_id, reply } => {
                self.release_idle_model(model_id, reply);
            }
            ResidencyCommand::RefreshIdleTimeout { reply } => {
                self.refresh_idle_deadline();
                let _ = reply.send(());
            }
            ResidencyCommand::Snapshot { reply } => {
                self.reconcile_retirement_failure();
                self.evict_dead_ready();
                let _ = reply.send(self.snapshot());
            }
            ResidencyCommand::ActiveModel { reply } => {
                self.reconcile_retirement_failure();
                self.evict_dead_ready();
                let _ = reply.send(self.active_model());
            }
            ResidencyCommand::ReleasePackages { package_ids, loaded, reply } => {
                self.release_packages(&package_ids, loaded, reply);
            }
            ResidencyCommand::LoadFinished {
                instance_id,
                result,
            } => self.load_finished(instance_id, result),
            ResidencyCommand::Shutdown { reply } => self.begin_shutdown(reply),
            ResidencyCommand::Notification(notification) => self.notify(notification),
        }
    }

    fn notify(&mut self, notification: ResidencyNotification) {
        match notification {
            ResidencyNotification::LoadWorkerStarted {
                instance_id,
                worker,
            } => {
                if let ResidencyState::Loading(loading) = &mut self.state
                    && loading.instance.id == instance_id
                {
                    loading.worker = Some(worker);
                } else if let ResidencyState::Releasing(releasing) = &mut self.state
                    && releasing.instance.id == instance_id
                    && let ReleaseOperation::StoppingLoad {
                        worker: retained, ..
                    } = &mut releasing.operation
                {
                    // The start notification may already be queued when cancellation is admitted.
                    worker.end("model_instance_stopped", "model instance was stopped");
                    *retained = Some(worker);
                } else {
                    // Every worker a sequence starts is announced before its load's end or its
                    // stop's completion ([`LoadSequence::start`]); only a shutdown, which ends
                    // the load with no completion, leaves one announced after. Nothing owns it but
                    // here.
                    worker.end("service_shutdown", "the inference service stopped");
                }
            }
            ResidencyNotification::LoadProgress {
                instance_id,
                stage,
                fraction,
                details,
                planned_allocation,
            } => self.load_progress(instance_id, stage, fraction, details, planned_allocation),
            ResidencyNotification::LoadConfigurationUpdated {
                instance_id,
                configuration,
                configuration_key,
                stable_auto_key,
            } => {
                if let ResidencyState::Loading(loading) = &mut self.state
                    && loading.instance.id == instance_id
                {
                    loading.configuration = *configuration;
                    loading.configuration_key = configuration_key;
                    loading.stable_auto_key = stable_auto_key;
                }
            }
            ResidencyNotification::AllocationObserved {
                instance_id,
                allocation,
            } => self.allocation_observed(instance_id, allocation),
            ResidencyNotification::LoadingStopCompleted { instance_id } => {
                if let ResidencyState::Releasing(releasing) = &mut self.state
                    && releasing.instance.id == instance_id
                    && let ReleaseOperation::StoppingLoad { worker, .. } = &mut releasing.operation
                {
                    if let Some(worker) = worker.take() {
                        let control =
                            self.controller
                                .start_worker_release(instance_id, worker, true);
                        releasing.operation = ReleaseOperation::Stopping { control };
                    } else {
                        self.finish_stopped(instance_id);
                    }
                }
            }
            ResidencyNotification::LeaseReleased { instance_id, token } => {
                self.lease_released(instance_id, token);
            }
            ResidencyNotification::ReleaseFinished {
                instance_id,
                result,
            } => self.release_finished(instance_id, result),
            ResidencyNotification::WorkerFailed {
                instance_id,
                failure,
            } => self.worker_failed(instance_id, failure),
            ResidencyNotification::ReleaseRequested {
                instance_id,
                reason,
            } => self.release_requested(instance_id, reason),
        }
    }

    /// A newer standing replaces the published allocation of the exact ready instance.
    fn allocation_observed(
        &mut self,
        instance_id: ModelInstanceId,
        allocation: ModelInstanceAllocation,
    ) {
        let ResidencyState::Ready(ready) = &mut self.state else {
            return;
        };
        if ready.instance.id != instance_id {
            return;
        }
        let ModelInstanceLifecycle::Ready {
            allocation: published,
            ..
        } = &mut ready.instance.lifecycle
        else {
            unreachable!("Ready residency must project Ready lifecycle")
        };
        if *published == allocation {
            return;
        }
        *published = allocation;
        self.publish_current();
    }

    /// If a `Ready` resident engine's connection has already closed (before
    /// `MemorySupervisor`'s async `WorkerFailed` / `ReleaseRequested` arrives),
    /// transition out of `Ready` immediately so neither `acquire`, `lease_exact`,
    /// `reconcile_waiters`, nor `snapshot` ever hands out or reports a dead worker.
    fn evict_dead_ready(&mut self) -> bool {
        let (instance_id, health) = match &self.state {
            ResidencyState::Ready(ready) => (
                ready.instance.id.clone(),
                self.controller
                    .check_resident(&ready.resources.resident, ready.resources.worker.as_ref()),
            ),
            _ => return false,
        };
        match health {
            ResidentHealth::Serving => false,
            ResidentHealth::MemoryPressure => {
                self.begin_ready_release(ModelReleaseReason::MemoryPressure, Vec::new());
                true
            }
            ResidentHealth::Failed(failure) => {
                self.worker_failed(instance_id, failure);
                true
            }
        }
    }

    /// If a previous release left `RetirementFailed` because the OS had not yet
    /// shown the process gone, re-check non-blocking `try_wait()` and finish
    /// transitioning to `Vacant` as soon as retirement is proven.
    fn reconcile_retirement_failure(&mut self) {
        let retired_instance = match &self.state {
            ResidencyState::Releasing(ReleasingResidency {
                instance,
                operation: ReleaseOperation::RetirementFailed { worker, .. },
                ..
            }) if verify_worker_retirement(worker.as_ref()).is_ok() => Some(instance.id.clone()),
            _ => None,
        };
        if let Some(instance_id) = retired_instance {
            self.finish_stopped(instance_id);
        }
    }

    fn acquire(&mut self, waiter: AcquisitionWaiter<D::Resident>) {
        if waiter.reply.is_closed() {
            return;
        }
        if self.shutting_down {
            let _ = waiter.reply.send(Err(owner_stopped()));
            return;
        }
        self.reconcile_retirement_failure();
        if let Some(failure) = self.retirement_failure() {
            let _ = waiter.reply.send(Err(Self::inventory_failure(failure)));
            return;
        }
        self.evict_dead_ready();
        if waiter.is_warm() && self.device_lost.is_tripped() {
            tracing::info!(
                model.id = %waiter.target.model_id,
                "clearing device_lost circuit breaker on explicit model load"
            );
            self.device_lost.reset();
        } else if waiter.is_inference() && self.device_lost.is_tripped() {
            let _ = waiter
                .reply
                .send(Err(self.device_lost.tripped_inventory_error()));
            return;
        }
        let had_queue = !self.queue.is_empty();
        self.supersede_queued_warm(&waiter.target);
        match &mut self.state {
            ResidencyState::Loading(loading) if loading.matches(&waiter.target) => {
                loading.warm |= waiter.is_warm();
                Self::notify_progress(
                    &waiter,
                    &loading.instance.lifecycle,
                    loading.details.as_ref(),
                );
                loading.waiters.push(waiter);
            }
            ResidencyState::Ready(ready)
                if self.queue.is_empty() && ready.matches(&waiter.target) =>
            {
                self.grant_ready(waiter);
                if had_queue {
                    self.publish_current();
                }
            }
            ResidencyState::Vacant => self.start_loading(waiter),
            ResidencyState::Loading(loading) => {
                loading.waiters.retain(|candidate| !candidate.reply.is_closed());
                let has_live_inference = loading
                    .waiters
                    .iter()
                    .any(AcquisitionWaiter::is_inference);
                let preempt = waiter.is_warm() || !has_live_inference;
                self.enqueue_by_priority(waiter);
                if preempt {
                    self.cancel_loading(ModelReleaseReason::Replacement, Vec::new());
                }
            }
            ResidencyState::Releasing(_) => {
                self.enqueue_by_priority(waiter);
            }
            ResidencyState::Ready(_) => {
                self.enqueue_by_priority(waiter);
                self.reconcile_waiters();
                if !had_queue
                    && !self.queue.is_empty()
                    && matches!(self.state, ResidencyState::Ready(_))
                {
                    self.publish_current();
                }
            }
        }
    }

    /// Re-evaluate an in-progress load after a waiter disconnects: cancel it immediately if a
    /// queued replacement is waiting behind a load with no live inference callers, or if an
    /// inference-only load has no remaining callers. Warm loads with no competing demand keep
    /// going so a detached HTTP caller does not abort an explicit load.
    fn reconcile_loading(&mut self) {
        self.queue.retain(|waiter| !waiter.reply.is_closed());
        let cancel_reason = match &mut self.state {
            ResidencyState::Loading(loading) => {
                loading.waiters.retain(|waiter| !waiter.reply.is_closed());
                let has_live_inference = loading
                    .waiters
                    .iter()
                    .any(AcquisitionWaiter::is_inference);
                if !has_live_inference && !self.queue.is_empty() {
                    Some(ModelReleaseReason::Replacement)
                } else if loading.waiters.is_empty() && !loading.warm {
                    Some(ModelReleaseReason::UserStop)
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(reason) = cancel_reason {
            self.cancel_loading(reason, Vec::new());
        }
    }

    /// A newer acquisition supersedes queued warm loads for a different target so rapid switching
    /// skips obsolete intermediate models rather than loading and immediately unloading them.
    fn supersede_queued_warm(&mut self, incoming: &ResolvedResidencyTarget) {
        let mut retained = std::collections::VecDeque::with_capacity(self.queue.len());
        while let Some(waiter) = self.queue.pop_front() {
            if waiter.is_warm() && !waiter.target.matches(incoming) {
                let _ = waiter.reply.send(Err(stopped_instance_preparation_error(
                    &ModelReleaseReason::Replacement,
                )));
            } else {
                retained.push_back(waiter);
            }
        }
        self.queue = retained;
    }

    /// A replacement waits on its caller's demand until the final lease returns.
    /// Recheck the reply channels at that boundary even if its command beats the
    /// cancellation wakeup. Requests for the resident at the head of the queue
    /// can proceed on it once the earlier conflicting waiter is gone.
    fn reconcile_waiters(&mut self) {
        let had_waiters = !self.queue.is_empty();
        self.queue.retain(|waiter| !waiter.reply.is_closed());
        if self.evict_dead_ready() {
            return;
        }
        while let ResidencyState::Ready(ready) = &self.state {
            let Some(next) = self.queue.front() else {
                if had_waiters {
                    self.publish_current();
                }
                break;
            };
            if !ready.matches(&next.target) {
                if ready.resources.leases.is_empty() {
                    self.begin_ready_release(ModelReleaseReason::Replacement, Vec::new());
                }
                break;
            }
            let waiter = self.queue.pop_front().expect("the ready instance has a queued waiter");
            self.grant_ready(waiter);
        }
    }

    /// Waiting for residency is a model wait, before the engine has a request to schedule.
    /// Explicit warm loads take precedence over queued inference requests; concurrent inference
    /// requests wait in FIFO order.
    fn enqueue_by_priority(&mut self, waiter: AcquisitionWaiter<D::Resident>) {
        Self::notify_progress(
            &waiter,
            &ModelInstanceLifecycle::Loading {
                stage: ModelLoadStage::Queued,
                fraction: 0.0,
                planned_allocation: None,
            },
            None,
        );
        if waiter.is_warm() {
            self.queue.push_front(waiter);
        } else {
            self.queue.push_back(waiter);
        }
    }

    fn release_packages(
        &mut self,
        package_ids: &[ModelPackageId],
        loaded: LoadedPackages,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        self.reconcile_retirement_failure();
        if let Some(failure) = self.retirement_failure() {
            let _ = reply.send(Err(Self::inventory_failure(failure)));
            return;
        }
        let reading = |read: &[ModelPackageId]| {
            package_ids
                .iter()
                .find(|package_id| read.contains(package_id))
                .cloned()
        };
        match &mut self.state {
            ResidencyState::Vacant => {
                let _ = reply.send(Ok(()));
            }
            ResidencyState::Loading(loading) => {
                match (reading(&loading.configuration.bundle.package_ids()), loaded) {
                    (None, _) => {
                        let _ = reply.send(Ok(()));
                    }
                    (Some(package_id), LoadedPackages::Keep) => {
                        let _ = reply.send(Err(InventoryError::Loaded(package_id.0)));
                    }
                    (Some(_), LoadedPackages::Stop) => {
                        let instance_id = loading.instance.id.clone();
                        self.stop(instance_id, reply);
                    }
                }
            }
            ResidencyState::Ready(ready) => {
                match (reading(&ready.resources.package_ids), loaded) {
                    (None, _) => {
                        let _ = reply.send(Ok(()));
                    }
                    (Some(package_id), LoadedPackages::Keep) => {
                        let _ = reply.send(Err(InventoryError::Loaded(package_id.0)));
                    }
                    (Some(_), LoadedPackages::Stop) => {
                        let instance_id = ready.instance.id.clone();
                        self.stop(instance_id, reply);
                    }
                }
            }
            ResidencyState::Releasing(releasing) => {
                let Some(package_id) = reading(&releasing.package_ids) else {
                    let _ = reply.send(Ok(()));
                    return;
                };
                match loaded {
                    LoadedPackages::Stop => {
                        let instance_id = releasing.instance.id.clone();
                        self.stop(instance_id, reply);
                    }
                    LoadedPackages::Keep => match &releasing.operation {
                        ReleaseOperation::Draining { .. } => {
                            let _ = reply.send(Err(InventoryError::Loaded(package_id.0)));
                        }
                        ReleaseOperation::Stopping { .. }
                        | ReleaseOperation::StoppingLoad { .. } => {
                            // Passively wait for the already-stopping instance to retire without
                            // escalating or interrupting a graceful unload.
                            releasing.stop_replies.push(reply);
                        }
                        ReleaseOperation::RetirementFailed { failure, .. } => {
                            let _ = reply.send(Err(Self::inventory_failure(failure)));
                        }
                    },
                }
            }
        }
    }

    fn start_loading(&mut self, first: AcquisitionWaiter<D::Resident>) {
        let instance_id = self.controller.next_instance_id();
        let (sequence, gate) = load_sequence();
        let operation = match self
            .controller
            .start_model_load(instance_id.clone(), first.target.clone(), sequence)
        {
            Ok(operation) => operation,
            Err(error) => {
                let _ = first.reply.send(Err(error));
                self.start_next_queued();
                return;
            }
        };
        let instance = ModelInstance {
            id: instance_id.clone(),
            model_id: first.target.model_id.clone(),
            lifecycle: ModelInstanceLifecycle::Loading {
                stage: ModelLoadStage::Preparing,
                fraction: 0.0,
                planned_allocation: None,
            },
        };
        let warm = first.is_warm();
        Self::notify_progress(&first, &instance.lifecycle, None);
        let target = first.target.clone();
        self.state = ResidencyState::Loading(LoadingResidency {
            details: None,
            instance,
            configuration: first.target.configuration.clone(),
            configuration_key: first.target.configuration_key.clone(),
            stable_auto_key: first.target.stable_auto_key.clone(),
            operation,
            gate,
            worker: None,
            warm,
            waiters: vec![first],
        });
        self.publish_current();

        let mut retained = std::collections::VecDeque::new();
        while let Some(waiter) = self.queue.pop_front() {
            if waiter.reply.is_closed() {
                continue;
            }
            if target.matches(&waiter.target) {
                if let ResidencyState::Loading(loading) = &mut self.state {
                    loading.warm |= waiter.is_warm();
                    Self::notify_progress(&waiter, &loading.instance.lifecycle, loading.details.as_ref());
                    loading.waiters.push(waiter);
                }
            } else {
                retained.push_back(waiter);
            }
        }
        self.queue = retained;
    }

    fn grant_ready(&mut self, waiter: AcquisitionWaiter<D::Resident>) {
        let ResidencyState::Ready(mut ready) =
            std::mem::replace(&mut self.state, ResidencyState::Vacant)
        else {
            unreachable!("ready grant requires Ready residency")
        };
        match waiter.purpose {
            ResidencyAcquisition::Inference { .. } => {
                let lease = self.make_lease(&mut ready);
                let _ = waiter.reply.send(Ok(ResidencyGrant::Lease(lease)));
            }
            ResidencyAcquisition::Warm => {
                let _ = waiter
                    .reply
                    .send(Ok(ResidencyGrant::Ready(ready.instance.clone())));
            }
        }
        self.state = ResidencyState::Ready(ready);
        self.refresh_idle_deadline();
    }

    fn make_lease(
        &mut self,
        ready: &mut ReadyResidency<D::Resident>,
    ) -> ResidencyLease<D::Resident> {
        let token = self.next_lease_token;
        self.next_lease_token = self.next_lease_token.saturating_add(1);
        // The instance stops being idle before the lease is handed out, so nothing measured
        // beside it starts once its holder could be served.
        if self.idle.take().is_some() {
            self.controller.resident_leased();
        }
        ready.resources.leases.insert(token);
        ready.idle_deadline = None;
        ResidencyLease {
            instance_id: ready.instance.id.clone(),
            resident: ready.resources.resident.clone(),
            release: LeaseRelease {
                notifier: self.controller.client().notifier(),
                instance_id: ready.instance.id.clone(),
                token,
            },
        }
    }

    fn lease_exact(
        &mut self,
        instance_id: &ModelInstanceId,
    ) -> Result<ResidencyLease<D::Resident>, InventoryError> {
        self.evict_dead_ready();
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Ready(mut ready) = state else {
            self.state = state;
            return Err(InventoryError::NotReady(format!(
                "model instance {} is not loaded",
                instance_id.0
            )));
        };
        if ready.instance.id != *instance_id || !self.queue.is_empty() {
            self.state = ResidencyState::Ready(ready);
            return Err(InventoryError::NotReady(format!(
                "model instance {} is not loaded",
                instance_id.0
            )));
        }
        let lease = self.make_lease(&mut ready);
        self.state = ResidencyState::Ready(ready);
        Ok(lease)
    }

    fn stop(
        &mut self,
        instance_id: ModelInstanceId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        match &self.state {
            ResidencyState::Loading(loading) if loading.instance.id == instance_id => {
                self.cancel_loading(ModelReleaseReason::UserStop, vec![reply]);
            }
            ResidencyState::Ready(ready) if ready.instance.id == instance_id => {
                self.begin_ready_release(ModelReleaseReason::UserStop, vec![reply]);
            }
            ResidencyState::Releasing(releasing) if releasing.instance.id == instance_id => {
                self.escalate_release(reply);
            }
            _ => {
                let _ = reply.send(Ok(()));
            }
        }
    }

    fn release_idle_model(
        &mut self,
        model_id: ModelId,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        if let ResidencyState::Ready(ready) = &self.state
            && ready.instance.model_id == model_id
            && ready.resources.leases.is_empty()
            && self.queue.is_empty()
        {
            self.begin_ready_release(ModelReleaseReason::Replacement, vec![reply]);
        } else {
            let _ = reply.send(Ok(()));
        }
    }

    fn cancel_loading(
        &mut self,
        reason: ModelReleaseReason,
        stop_replies: Vec<tokio::sync::oneshot::Sender<Result<(), InventoryError>>>,
    ) {
        let ResidencyState::Loading(mut loading) =
            std::mem::replace(&mut self.state, ResidencyState::Vacant)
        else {
            unreachable!()
        };
        for waiter in loading.waiters.drain(..) {
            let _ = waiter
                .reply
                .send(Err(stopped_instance_preparation_error(&reason)));
        }
        // The load's sequence is closed before its worker ends: it reacts to that end by starting
        // its next worker, which the closed sequence refuses. A worker it started before is
        // announced before the stop completes, which waits for the sequence to be done with every
        // worker, so the next load never starts beside one.
        loading.gate.abandon();
        loading.operation.abort();
        let worker = loading.worker.take();
        if let Some(worker) = &worker {
            worker.end("model_instance_stopped", "model instance was stopped");
        }
        let notifier = self.controller.client().notifier();
        let instance_id = loading.instance.id.clone();
        let operation = loading.operation;
        let ended = loading.gate.ended();
        let completion = magnitude_service_utils::owner::spawn("a stopped load's completion", async move {
            let _ = operation.await;
            ended.await;
            notifier.send(ResidencyNotification::LoadingStopCompleted { instance_id });
        });
        let stopping = ModelInstance {
            id: loading.instance.id,
            model_id: loading.instance.model_id,
            lifecycle: ModelInstanceLifecycle::Stopping {
                reason,
                allocation: ModelStoppingAllocation::Planned {
                    allocation: match loading.instance.lifecycle {
                        ModelInstanceLifecycle::Loading {
                            planned_allocation, ..
                        } => planned_allocation,
                        _ => None,
                    },
                },
            },
        };
        let package_ids = loading.configuration.bundle.package_ids();
        self.state = ResidencyState::Releasing(ReleasingResidency {
            instance: stopping,
            package_ids,
            file_hold: None,
            reason,
            terminal_failure: None,
            operation: ReleaseOperation::StoppingLoad {
                operation: completion,
                worker,
            },
            stop_replies,
        });
        self.publish_current();
    }

    fn escalate_release(
        &mut self,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        let ResidencyState::Releasing(releasing) = &mut self.state else {
            unreachable!()
        };
        releasing.reason = ModelReleaseReason::UserStop;
        releasing.stop_replies.push(reply);
        match &mut releasing.operation {
            ReleaseOperation::StoppingLoad { .. } => {}
            ReleaseOperation::Draining { resources } => {
                let control = self.controller.start_worker_release(
                    releasing.instance.id.clone(),
                    Arc::clone(&resources.worker),
                    true,
                );
                let _ = std::mem::replace(
                    &mut releasing.operation,
                    ReleaseOperation::Stopping { control },
                );
            }
            ReleaseOperation::Stopping { control } => control.interrupt(),
            ReleaseOperation::RetirementFailed { worker, .. } => {
                let control = self.controller.start_worker_release(
                    releasing.instance.id.clone(),
                    Arc::clone(worker),
                    true,
                );
                releasing.operation = ReleaseOperation::Stopping { control };
            }
        }
        releasing.instance.lifecycle = ModelInstanceLifecycle::Stopping {
            reason: ModelReleaseReason::UserStop,
            allocation: match &releasing.instance.lifecycle {
                ModelInstanceLifecycle::Stopping { allocation, .. } => allocation.clone(),
                _ => ModelStoppingAllocation::Planned { allocation: None },
            },
        };
        self.publish_current();
    }

    fn begin_shutdown(
        &mut self,
        reply: tokio::sync::oneshot::Sender<Result<(), InventoryError>>,
    ) {
        self.shutting_down = true;
        for waiter in self.queue.drain(..) {
            let _ = waiter
                .reply
                .send(Err(stopped_instance_preparation_error(&ModelReleaseReason::UserStop)));
        }
        match std::mem::replace(&mut self.state, ResidencyState::Vacant) {
            ResidencyState::Vacant => {
                let _ = reply.send(Ok(()));
            }
            ResidencyState::Loading(loading) => {
                self.state = ResidencyState::Loading(loading);
                self.cancel_loading(ModelReleaseReason::UserStop, vec![reply]);
            }
            ResidencyState::Ready(ready) => {
                // Use the graceful shutdown path (`interrupted = false`) so GPU/Metal workers can
                // finish in-flight command buffers, answer `Unloaded`, and release device buffers
                // cleanly before the service exits instead of getting `SIGKILL`'d mid-execution.
                if ready.ready_since.elapsed() >= DEVICE_LOST_HEALTHY_WINDOW {
                    self.device_lost.reset();
                }
                let stopping = ready.stopping(ModelReleaseReason::UserStop);
                let control = self.controller.start_worker_release(
                    ready.instance.id.clone(),
                    ready.resources.worker,
                    false,
                );
                self.state = ResidencyState::Releasing(ReleasingResidency {
                    instance: stopping,
                    package_ids: ready.resources.package_ids,
                    file_hold: ready.resources.file_hold,
                    reason: ModelReleaseReason::UserStop,
                    terminal_failure: None,
                    operation: ReleaseOperation::Stopping { control },
                    stop_replies: vec![reply],
                });
                self.publish_current();
            }
            ResidencyState::Releasing(mut releasing) => {
                releasing.reason = ModelReleaseReason::UserStop;
                releasing.stop_replies.push(reply);
                match &mut releasing.operation {
                    ReleaseOperation::StoppingLoad { .. } | ReleaseOperation::Stopping { .. } => {}
                    ReleaseOperation::Draining { resources } => {
                        let control = self.controller.start_worker_release(
                            releasing.instance.id.clone(),
                            Arc::clone(&resources.worker),
                            false,
                        );
                        releasing.operation = ReleaseOperation::Stopping { control };
                    }
                    ReleaseOperation::RetirementFailed { worker, .. } => {
                        let control = self.controller.start_worker_release(
                            releasing.instance.id.clone(),
                            Arc::clone(worker),
                            false,
                        );
                        releasing.operation = ReleaseOperation::Stopping { control };
                    }
                }
                self.state = ResidencyState::Releasing(releasing);
                self.publish_current();
            }
        }
    }

    fn load_progress(
        &mut self,
        instance_id: ModelInstanceId,
        stage: ModelLoadStage,
        fraction: f32,
        details: Option<ModelLoadDetails>,
        planned_allocation: Option<ModelLoadPlan>,
    ) {
        let ResidencyState::Loading(loading) = &mut self.state else {
            return;
        };
        if loading.instance.id != instance_id {
            return;
        }
        let lifecycle = ModelInstanceLifecycle::Loading {
            stage,
            fraction,
            planned_allocation,
        };
        if loading.instance.lifecycle == lifecycle && loading.details == details {
            return;
        }
        let lifecycle_changed = loading.instance.lifecycle != lifecycle;
        loading.details = details;
        loading.instance.lifecycle = lifecycle;
        for waiter in &loading.waiters {
            Self::notify_progress(waiter, &loading.instance.lifecycle, loading.details.as_ref());
        }
        if lifecycle_changed {
            self.publish_current();
        }
    }

    fn load_finished(
        &mut self,
        instance_id: ModelInstanceId,
        result: Result<PreparedResidency<D::Resident>, ModelOperationFailure>,
    ) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Loading(mut loading) = state else {
            self.state = state;
            return;
        };
        if loading.instance.id != instance_id {
            self.state = ResidencyState::Loading(loading);
            return;
        }
        match result {
            Ok(prepared) => {
                let instance = ModelInstance {
                    id: instance_id.clone(),
                    model_id: loading.instance.model_id,
                    lifecycle: ModelInstanceLifecycle::Ready {
                        allocation: prepared.allocation,
                        device: prepared.device,
                        devices: prepared.devices,
                        mesh: prepared.mesh,
                    },
                };
                let mut ready = ReadyResidency {
                    instance,
                    configuration_key: loading.configuration_key,
                    stable_auto_key: loading.stable_auto_key,
                    resources: ResidentResources {
                        package_ids: prepared.package_ids,
                        file_hold: prepared.file_hold,
                        worker: prepared.worker,
                        resident: prepared.resident,
                        leases: std::collections::BTreeSet::new(),
                    },
                    idle_deadline: None,
                    ready_since: tokio::time::Instant::now(),
                };
                for waiter in loading.waiters.drain(..) {
                    match waiter.purpose {
                        ResidencyAcquisition::Inference { .. } => {
                            let lease = self.make_lease(&mut ready);
                            let _ = waiter.reply.send(Ok(ResidencyGrant::Lease(lease)));
                        }
                        ResidencyAcquisition::Warm => {
                            let _ = waiter
                                .reply
                                .send(Ok(ResidencyGrant::Ready(ready.instance.clone())));
                        }
                    }
                }
                self.controller.supervise_worker(
                    instance_id,
                    ready.resources.worker.clone(),
                    ready.resources.resident.clone(),
                );
                self.state = ResidencyState::Ready(ready);
                self.publish_current();
                self.refresh_idle_deadline();
                self.reconcile_waiters();
            }
            Err(failure) => {
                let failure = self.record_failure(failure);
                for waiter in loading.waiters.drain(..) {
                    let _ = waiter.reply.send(Err(Self::inventory_failure(&failure)));
                }
                if let Some(worker) = loading.worker {
                    let package_ids = loading.configuration.bundle.package_ids();
                    self.begin_failed_release(loading.instance, package_ids, None, worker, failure);
                } else {
                    self.finish_failed(instance_id, loading.instance.model_id, failure);
                }
            }
        }
    }

    fn begin_ready_release(
        &mut self,
        reason: ModelReleaseReason,
        stop_replies: Vec<tokio::sync::oneshot::Sender<Result<(), InventoryError>>>,
    ) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Ready(ready) = state else {
            self.state = state;
            return;
        };
        if ready.ready_since.elapsed() >= DEVICE_LOST_HEALTHY_WINDOW {
            self.device_lost.reset();
        }
        let stopping = ready.stopping(reason);
        if reason == ModelReleaseReason::UserStop || ready.resources.leases.is_empty() {
            let control = self.controller.start_worker_release(
                ready.instance.id.clone(),
                ready.resources.worker,
                reason == ModelReleaseReason::UserStop,
            );
            self.state = ResidencyState::Releasing(ReleasingResidency {
                instance: stopping,
                package_ids: ready.resources.package_ids,
                file_hold: ready.resources.file_hold,
                reason,
                terminal_failure: None,
                operation: ReleaseOperation::Stopping { control },
                stop_replies,
            });
        } else {
            let package_ids = ready.resources.package_ids.clone();
            let mut resources = ready.resources;
            let file_hold = resources.file_hold.take();
            self.state = ResidencyState::Releasing(ReleasingResidency {
                instance: stopping,
                package_ids,
                file_hold,
                reason,
                terminal_failure: None,
                operation: ReleaseOperation::Draining { resources },
                stop_replies,
            });
        }
        self.publish_current();
    }

    fn lease_released(&mut self, instance_id: ModelInstanceId, token: u64) {
        let mut refresh_idle_deadline = false;
        match &mut self.state {
            ResidencyState::Ready(ready) if ready.instance.id == instance_id => {
                if ready.resources.leases.remove(&token) {
                    refresh_idle_deadline = ready.resources.leases.is_empty();
                }
            }
            ResidencyState::Releasing(ReleasingResidency {
                instance,
                operation: ReleaseOperation::Draining { resources },
                ..
            }) if instance.id == instance_id => {
                resources.leases.remove(&token);
                if resources.leases.is_empty() {
                    self.start_drained_release();
                }
            }
            _ => {}
        }
        if refresh_idle_deadline {
            self.refresh_idle_deadline();
            self.reconcile_waiters();
        }
    }

    fn start_drained_release(&mut self) {
        let ResidencyState::Releasing(releasing) = &mut self.state else {
            return;
        };
        let ReleaseOperation::Draining { resources } = &releasing.operation else {
            return;
        };
        if !resources.leases.is_empty() {
            return;
        }
        let control = self.controller.start_worker_release(
            releasing.instance.id.clone(),
            Arc::clone(&resources.worker),
            false,
        );
        let _ = std::mem::replace(
            &mut releasing.operation,
            ReleaseOperation::Stopping { control },
        );
    }

    fn release_finished(
        &mut self,
        instance_id: ModelInstanceId,
        result: Result<(), ModelOperationFailure>,
    ) {
        let ResidencyState::Releasing(releasing) = &self.state else {
            return;
        };
        if releasing.instance.id != instance_id {
            return;
        }
        let ReleaseOperation::Stopping { control } = &releasing.operation else {
            return;
        };
        let worker = Arc::clone(&control.worker);
        // Release completion is a notification, not evidence that native resources are gone.
        let result = result.and_then(|()| verify_worker_retirement(worker.as_ref()));
        match result {
            Ok(()) => self.finish_stopped(instance_id),
            Err(failure) => {
                let ResidencyState::Releasing(releasing) = &mut self.state else {
                    unreachable!();
                };
                for reply in releasing.stop_replies.drain(..) {
                    let _ = reply.send(Err(Self::inventory_failure(&failure)));
                }
                for waiter in self.queue.drain(..) {
                    let _ = waiter.reply.send(Err(Self::inventory_failure(&failure)));
                }
                releasing.operation = ReleaseOperation::RetirementFailed { worker, failure };
                self.publish_current();
            }
        }
    }

    fn retirement_failure(&self) -> Option<&ModelOperationFailure> {
        match &self.state {
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::RetirementFailed { failure, .. },
                ..
            }) => Some(failure),
            _ => None,
        }
    }

    fn record_failure(&mut self, failure: ModelOperationFailure) -> ModelOperationFailure {
        if failure.code() != DEVICE_LOST_FAILURE_CODE {
            return failure;
        }
        let failure = self.device_lost.record(failure);
        if self.device_lost.is_tripped() {
            tracing::warn!(
                consecutive = self.device_lost.consecutive,
                "device_lost circuit breaker tripped; rejecting automatic inference loads until explicit reload"
            );
            let mut retained = std::collections::VecDeque::with_capacity(self.queue.len());
            while let Some(waiter) = self.queue.pop_front() {
                if waiter.is_inference() {
                    let _ = waiter
                        .reply
                        .send(Err(self.device_lost.tripped_inventory_error()));
                } else {
                    retained.push_back(waiter);
                }
            }
            self.queue = retained;
        }
        failure
    }

    fn worker_failed(&mut self, instance_id: ModelInstanceId, failure: ModelOperationFailure) {
        let ResidencyState::Ready(ready) = &self.state else {
            return;
        };
        if ready.instance.id != instance_id {
            return;
        }
        let ResidencyState::Ready(ready) =
            std::mem::replace(&mut self.state, ResidencyState::Vacant)
        else {
            unreachable!()
        };
        if ready.ready_since.elapsed() >= DEVICE_LOST_HEALTHY_WINDOW {
            self.device_lost.reset();
        }
        let failure = self.record_failure(failure);
        self.begin_failed_release(
            ready.instance,
            ready.resources.package_ids,
            ready.resources.file_hold,
            ready.resources.worker,
            failure,
        );
    }

    fn begin_failed_release(
        &mut self,
        mut instance: ModelInstance,
        package_ids: Vec<ModelPackageId>,
        file_hold: Option<Arc<dyn Send + Sync>>,
        worker: Arc<dyn ResidencyWorker>,
        failure: ModelOperationFailure,
    ) {
        let allocation = match instance.lifecycle {
            ModelInstanceLifecycle::Loading {
                planned_allocation, ..
            } => ModelStoppingAllocation::Planned {
                allocation: planned_allocation,
            },
            ModelInstanceLifecycle::Ready { allocation, .. } => {
                ModelStoppingAllocation::Resident { allocation }
            }
            _ => unreachable!("only a loading or ready worker can fail"),
        };
        instance.lifecycle = ModelInstanceLifecycle::Stopping {
            reason: ModelReleaseReason::Failure,
            allocation,
        };
        let control = self
            .controller
            .start_worker_release(instance.id.clone(), worker, true);
        self.state = ResidencyState::Releasing(ReleasingResidency {
            instance,
            package_ids,
            file_hold,
            reason: ModelReleaseReason::Failure,
            terminal_failure: Some(failure),
            operation: ReleaseOperation::Stopping { control },
            stop_replies: Vec::new(),
        });
        self.publish_current();
    }

    fn release_requested(&mut self, instance_id: ModelInstanceId, reason: ModelReleaseReason) {
        if matches!(&self.state, ResidencyState::Ready(ready) if ready.instance.id == instance_id) {
            self.begin_ready_release(reason, Vec::new());
        }
    }

    fn idle_expired(&mut self) {
        let now = tokio::time::Instant::now();
        if matches!(
            &self.state,
            ResidencyState::Ready(ready)
                if ready.resources.leases.is_empty()
                    && ready.idle_deadline.is_some_and(|deadline| deadline <= now)
        ) {
            self.begin_ready_release(ModelReleaseReason::IdleTimeout, Vec::new());
        }
    }

    fn refresh_idle_deadline(&mut self) {
        let timeout = self.controller.idle_timeout();
        let ResidencyState::Ready(ready) = &mut self.state else {
            return;
        };
        ready.idle_deadline = if ready.resources.leases.is_empty() {
            timeout.map(|duration| tokio::time::Instant::now() + duration)
        } else {
            None
        };
    }

    fn finish_stopped(&mut self, instance_id: ModelInstanceId) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let ResidencyState::Releasing(mut releasing) = state else {
            self.state = state;
            return;
        };
        if releasing.instance.id != instance_id {
            self.state = ResidencyState::Releasing(releasing);
            return;
        }
        let terminal = ModelInstance {
            id: releasing.instance.id.clone(),
            model_id: releasing.instance.model_id.clone(),
            lifecycle: match releasing.terminal_failure.take() {
                Some(failure) => ModelInstanceLifecycle::Failed {
                    failure: failure.into_instance_failure(),
                },
                None => ModelInstanceLifecycle::Stopped {
                    reason: releasing.reason,
                },
            },
        };
        let stop_replies = std::mem::take(&mut releasing.stop_replies);
        // Drop `releasing` (including `file_hold` / `ReadersHold` and worker handles)
        // synchronously BEFORE answering `stop_replies` or starting the next queued load.
        drop(releasing);
        self.publish_terminal(terminal);
        for reply in stop_replies {
            let _ = reply.send(Ok(()));
        }
        self.start_next_queued();
    }

    fn finish_failed(
        &mut self,
        instance_id: ModelInstanceId,
        model_id: ModelId,
        failure: ModelOperationFailure,
    ) {
        let state = std::mem::replace(&mut self.state, ResidencyState::Vacant);
        let stop_replies = match state {
            ResidencyState::Releasing(releasing) if releasing.instance.id == instance_id => {
                releasing.stop_replies
            }
            _ => Vec::new(),
        };
        let error = Self::inventory_failure(&failure);
        self.publish_terminal(ModelInstance {
            id: instance_id,
            model_id,
            lifecycle: ModelInstanceLifecycle::Failed {
                failure: failure.into_instance_failure(),
            },
        });
        for reply in stop_replies {
            let _ = reply.send(Err(match &error {
                InventoryError::ModelOperation {
                    code,
                    message,
                    retryable,
                } => InventoryError::ModelOperation {
                    code: code.clone(),
                    message: message.clone(),
                    retryable: *retryable,
                },
                _ => InventoryError::Internal(error.to_string()),
            }));
        }
        self.start_next_queued();
    }

    fn start_next_queued(&mut self) {
        if !matches!(self.state, ResidencyState::Vacant) {
            return;
        }
        while let Some(waiter) = self.queue.pop_front() {
            if waiter.reply.is_closed() {
                continue;
            }
            if waiter.is_inference() && self.device_lost.is_tripped() {
                let _ = waiter
                    .reply
                    .send(Err(self.device_lost.tripped_inventory_error()));
                continue;
            }
            if waiter.is_warm() && self.device_lost.is_tripped() {
                tracing::info!(
                    model.id = %waiter.target.model_id,
                    "clearing device_lost circuit breaker on queued explicit model load"
                );
                self.device_lost.reset();
            }
            self.start_loading(waiter);
            break;
        }
    }

    fn publish_current(&mut self) {
        self.revision = self.revision.saturating_add(1);
        match &self.state {
            ResidencyState::Loading(loading) => tracing::info!(
                model.id = %loading.instance.model_id,
                model.instance.id = %loading.instance.id.0,
                residency.state = "loading",
                residency.revision = self.revision,
                "model residency transitioned"
            ),
            ResidencyState::Ready(ready) => tracing::info!(
                model.id = %ready.instance.model_id,
                model.instance.id = %ready.instance.id.0,
                residency.state = if self.queue.is_empty() { "ready" } else { "draining" },
                residency.revision = self.revision,
                "model residency transitioned"
            ),
            ResidencyState::Releasing(releasing) => tracing::info!(
                model.id = %releasing.instance.model_id,
                model.instance.id = %releasing.instance.id.0,
                residency.state = "releasing",
                residency.release.reason = ?releasing.reason,
                residency.revision = self.revision,
                "model residency transitioned"
            ),
            ResidencyState::Vacant => tracing::info!(
                residency.state = "vacant",
                residency.revision = self.revision,
                "model residency transitioned"
            ),
        }
        let _ = self
            .controller
            .client()
            .changes
            .send(ModelInstancesInvalidation {
                revision: self.revision,
            });
    }

    fn publish_terminal(&mut self, instance: ModelInstance) {
        self.revision = self.revision.saturating_add(1);
        tracing::info!(
            model.id = %instance.model_id,
            model.instance.id = %instance.id.0,
            residency.state = "vacant",
            model.instance.lifecycle = ?instance.lifecycle,
            residency.revision = self.revision,
            "model residency terminalized instance"
        );
        self.terminals.retain(|prior| prior.model_id != instance.model_id);
        self.terminals.push(instance);
        let _ = self
            .controller
            .client()
            .changes
            .send(ModelInstancesInvalidation {
                revision: self.revision,
            });
    }

    fn active_model(&self) -> Option<ModelId> {
        match &self.state {
            ResidencyState::Ready(ready) => self
                .queue
                .front()
                .map(|waiter| waiter.target.model_id.clone())
                .or_else(|| Some(ready.instance.model_id.clone())),
            ResidencyState::Loading(loading) => Some(loading.instance.model_id.clone()),
            ResidencyState::Releasing(_) => self
                .queue
                .front()
                .map(|waiter| waiter.target.model_id.clone()),
            ResidencyState::Vacant => None,
        }
    }

    fn snapshot(&self) -> ModelInstancesSnapshot {
        let current = match &self.state {
            ResidencyState::Vacant => None,
            ResidencyState::Loading(loading) => Some(loading.instance.clone()),
            ResidencyState::Ready(ready) if !self.queue.is_empty() => Some(ready.stopping(ModelReleaseReason::Replacement)),
            ResidencyState::Ready(ready) => Some(ready.instance.clone()),
            ResidencyState::Releasing(releasing) => Some(releasing.instance.clone()),
        };
        ModelInstancesSnapshot {
            revision: self.revision,
            instances: self.terminals.iter().cloned().chain(current).collect(),
        }
    }

    fn notify_progress(waiter: &AcquisitionWaiter<D::Resident>, lifecycle: &ModelInstanceLifecycle, details: Option<&ModelLoadDetails>) {
        let ResidencyAcquisition::Inference {
            progress: Some(observer),
        } = &waiter.purpose
        else {
            return;
        };
        let (stage, fraction) = match lifecycle {
            ModelInstanceLifecycle::Loading {
                stage, fraction, ..
            } => (*stage, *fraction),
            // The load's last report: its final stage, complete.
            ModelInstanceLifecycle::Ready { .. } => (ModelLoadStage::Finalizing, 1.0),
            _ => return,
        };
        let _ = seismic_threads::recoverable(|| observer(stage, fraction, details.cloned()));
    }

    fn inventory_failure(failure: &ModelOperationFailure) -> InventoryError {
        InventoryError::ModelOperation {
            code: failure.code().to_owned(),
            message: failure.message(),
            retryable: failure.retryable(),
        }
    }

    fn shutdown(&mut self) {
        match std::mem::replace(&mut self.state, ResidencyState::Vacant) {
            ResidencyState::Loading(loading) => {
                loading.gate.abandon();
                loading.operation.abort();
                if let Some(worker) = loading.worker {
                    worker.end("service_shutdown", "the inference service stopped");
                }
            }
            ResidencyState::Ready(ready) => ready
                .resources
                .worker
                .end("service_shutdown", "the inference service stopped"),
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::Draining { resources },
                ..
            }) => resources
                .worker
                .end("service_shutdown", "the inference service stopped"),
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::Stopping { control },
                ..
            }) => control.interrupt(),
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::StoppingLoad { operation, worker },
                ..
            }) => {
                operation.abort();
                if let Some(worker) = worker {
                    worker.end("service_shutdown", "the inference service stopped");
                }
            }
            ResidencyState::Releasing(ReleasingResidency {
                operation: ReleaseOperation::RetirementFailed { worker, .. },
                ..
            }) => worker.end("service_shutdown", "the inference service stopped"),
            ResidencyState::Vacant => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_service_contracts::models::ServableModelBundle;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    /// A load's allocation holding nothing, without an expert bank.
    fn allocation(context_window_tokens: u32) -> ModelInstanceAllocation {
        ModelInstanceAllocation {
            context_window_tokens,
            memory_domains: Vec::new(),
            prompt_group_places: magnitude_service_contracts::models::PromptGroupPlacesParts {
                held: std::num::NonZeroU64::MIN,
                capacity: std::num::NonZeroU64::MIN,
            }
            .try_into()
            .unwrap(),
            streaming: None,
        }
    }

    fn test_configuration(model_id: &str) -> ModelServingConfiguration {
        ModelServingConfiguration {
            bundle: ServableModelBundle::Standalone {
                package: magnitude_service_contracts::models::ModelPackage {
                    id: ModelPackageId(format!("package:{model_id}")),
                    source: magnitude_service_contracts::models::ModelPackageSource::Local {
                        path: PathBuf::from(format!("/test/{model_id}.gguf")),
                    },
                    files: Vec::new(),
                    relationships: Vec::new(),
                    properties: magnitude_service_contracts::models::ModelPackageProperties {
                        format: "gguf".to_owned(),
                        quantization: "f16".to_owned(),
                        quantization_name: "F16".to_owned(),
                        architecture: "test".to_owned(),
                        maximum_context_length: Some(8_192),
                        intrinsic_model_id: Some(model_id.to_owned()),
                        intrinsic_quality_id: None,
                    },
                },
                vision: magnitude_service_contracts::models::VisionChoice::Auto,
            },
            profile: magnitude_service_contracts::models::ServingProfile {
                context_length: 8_192,
            },
            image_tokens: None,
        }
    }

    #[test]
    fn model_transition_preserves_typed_model_operation_failure() {
        let failure = ModelOperationFailure::from(InventoryError::ModelOperation {
            code: "invalid_split_layout".to_owned(),
            message: "the shard layout is invalid".to_owned(),
            retryable: false,
        });

        assert_eq!(failure.code(), "invalid_split_layout");
        assert_eq!(failure.message(), "the shard layout is invalid");
        assert!(!failure.retryable());
    }

    #[test]
    fn a_memory_shortage_keeps_its_kind_store_and_is_retryable() {
        for (store, expected_domain, expected_phrase) in [
            (
                seismic::StoreIdentity::HostRam,
                MemoryShortageDomain::SystemMemory,
                "system memory",
            ),
            (
                seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([9; 16])),
                MemoryShortageDomain::GpuMemory,
                "GPU memory (VRAM)",
            ),
        ] {
            let shortage = MemoryShortage::Blocked {
                required_bytes: 12_701_536_596,
                available_bytes: 10_595_991_552,
                domain: Some(expected_domain),
            };
            let failure = ModelOperationFailure::MemoryShortage {
                store: store.clone(),
                shortage: shortage.clone(),
            };
            assert_eq!(failure.code(), MEMORY_SHORTAGE_FAILURE_CODE);
            assert!(failure.retryable());
            let message = failure.message();
            assert!(
                message.contains(expected_phrase),
                "expected {expected_phrase:?} in {message:?}"
            );
            assert!(
                message.contains("12.8 GB") && message.contains("10.5 GB"),
                "expected human-readable sizes in {message:?}"
            );
            if expected_domain == MemoryShortageDomain::GpuMemory {
                assert!(
                    message.contains("using the GPU"),
                    "GPU shortage must hint about other GPU apps/services: {message:?}"
                );
            }
            assert_eq!(
                failure.into_instance_failure(),
                ModelInstanceFailure::MemoryShortage {
                    code: MEMORY_SHORTAGE_FAILURE_CODE.to_owned(),
                    message: memory_shortage_message(&store, &shortage),
                    retryable: true,
                    shortage: shortage.clone(),
                }
            );
        }
    }

    #[test]
    fn memory_shortage_message_never_rounds_required_and_available_to_same_value() {
        let gpu = seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([7; 16]));
        // Exact QA boundary from w11-v710: required = 8,083,705,280 vs available = 8,055,992,320.
        // Must NEVER produce "needs 8.1 GB ... and 8.1 GB is available".
        let cases = [
            (8_083_705_280u64, 8_055_992_320u64, "8.1 GB", "8 GB"),
            (8_000_000_001, 8_000_000_000, "8.1 GB", "8 GB"),
            (8_000_000_000, 7_999_999_999, "8 GB", "7.9 GB"),
            (1_000_000_000, 999_999_999, "1 GB", "999.9 MB"),
            (999_999_999, 999_900_000, "1 GB", "999.9 MB"),
            (500_050_000, 500_040_000, "500.1 MB", "500 MB"),
            (1_100_000_000, 1_099_999_999, "1.1 GB", "1 GB"),
            (1_050_000_000_000, 1_049_000_000_000, "1.1 TB", "1 TB"),
            (1, 0, "0.1 MB", "0 MB"),
        ];
        for (required_bytes, available_bytes, expected_required, expected_available) in cases {
            let shortage = MemoryShortage::Blocked {
                required_bytes,
                available_bytes,
                domain: Some(MemoryShortageDomain::GpuMemory),
            };
            let msg = memory_shortage_message(&gpu, &shortage);
            assert!(
                msg.contains(&format!("needs {expected_required} of GPU memory (VRAM) and {expected_available} is available")),
                "for ({required_bytes}, {available_bytes}) expected {expected_required} vs {expected_available}, got: {msg}"
            );
            assert_ne!(expected_required, expected_available);
        }
    }

    /// Test residents name the model their load was for.
    type TestResident = String;

    /// An idleness residency published.
    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Published {
        Idle(TestResident),
        /// A request's lease ended the idleness.
        Leased,
        /// The idleness ended otherwise: no idle instance is ready.
        Gone,
    }

    #[derive(Clone)]
    struct TestResidencyDriver {
        client: ResidencyClient<TestResident>,
        next_instance_id: Arc<AtomicU64>,
        loads: tokio::sync::mpsc::UnboundedSender<(ModelInstanceId, String)>,
        auto_ready: bool,
        workers: Arc<Mutex<Vec<Arc<TestResidencyWorker>>>>,
        idle_timeout: Arc<Mutex<Option<std::time::Duration>>>,
        /// Every idleness published, in order.
        idles: Arc<Mutex<Vec<Published>>>,
        /// Each load's sequence, held by its load's task until the task ends or is aborted.
        sequences: Arc<Mutex<Vec<std::sync::Weak<LoadSequence>>>>,
        /// How many times residency's demand for the device ended.
        demand_ends: Arc<AtomicUsize>,
    }

    #[derive(Default)]
    struct TestResidencyWorker {
        interrupted: AtomicU64,
        shutdown: AtomicU64,
        retired: std::sync::atomic::AtomicBool,
        fail_retirement: std::sync::atomic::AtomicBool,
        /// Simulates a worker whose IPC connection already closed (`EngineClient::check().is_err()`).
        dead: std::sync::atomic::AtomicBool,
    }

    impl ResidencyWorker for TestResidencyWorker {
        fn pid(&self) -> Option<u32> {
            None
        }

        fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
            #[cfg(unix)]
            use std::os::unix::process::ExitStatusExt;
            #[cfg(windows)]
            use std::os::windows::process::ExitStatusExt;
            Ok(self
                .retired
                .load(Ordering::Acquire)
                .then(|| std::process::ExitStatus::from_raw(0)))
        }

        fn loss(&self, error: &dyn std::fmt::Display) -> String {
            error.to_string()
        }

        fn terminate(&self, _code: &str, _reason: &str) -> std::io::Result<()> {
            self.interrupted.fetch_add(1, Ordering::AcqRel);
            let fails = self.fail_retirement.load(Ordering::Acquire);
            self.retired.store(!fails, Ordering::Release);
            match fails {
                true => Err(std::io::Error::other("the test worker refuses its kill")),
                false => Ok(()),
            }
        }

        fn shutdown(&self) {
            self.shutdown.fetch_add(1, Ordering::AcqRel);
            self.retired.store(
                !self.fail_retirement.load(Ordering::Acquire),
                Ordering::Release,
            );
        }

        fn connection_closed(&self) -> bool {
            self.dead.load(Ordering::Acquire)
        }

        /// Its shutdown retires it at once, or leaves it to the bound and its kill.
        fn answered_shutdown(&self) -> bool {
            false
        }
    }

    impl ModelResidencyDriver for TestResidencyDriver {
        type Resident = TestResident;

        fn check_resident(
            &self,
            _resident: &Self::Resident,
            worker: &dyn ResidencyWorker,
        ) -> ResidentHealth {
            if worker.connection_closed() {
                ResidentHealth::Failed(ModelOperationFailure::new(
                    "worker_exited",
                    "inference worker stopped serving: the worker ended",
                    true,
                ))
            } else {
                ResidentHealth::Serving
            }
        }

        fn client(&self) -> &ResidencyClient<TestResident> {
            &self.client
        }

        fn next_instance_id(&self) -> ModelInstanceId {
            ModelInstanceId(format!(
                "test-instance-{}",
                self.next_instance_id.fetch_add(1, Ordering::Relaxed)
            ))
        }

        fn start_model_load(
            &self,
            instance_id: ModelInstanceId,
            target: ResolvedResidencyTarget,
            sequence: LoadSequence,
        ) -> Result<tokio::task::JoinHandle<()>, InventoryError> {
            let model_id = target.model_id;
            let sequence = Arc::new(sequence);
            self.sequences.lock().expect("test sequences lock").push(Arc::downgrade(&sequence));
            self.loads
                .send((instance_id.clone(), model_id.to_string()))
                .expect("test load observer remains alive");
            if self.auto_ready {
                let worker = Arc::new(TestResidencyWorker::default());
                self.workers
                    .lock()
                    .expect("test worker lock")
                    .push(Arc::clone(&worker));
                let notifier = self.client.notifier();
                let completion = self.client.load_completion();
                return Ok(tokio::spawn(async move {
                    let _sequence = sequence;
                    tokio::task::yield_now().await;
                    let worker: Arc<dyn ResidencyWorker> = worker;
                    notifier.send(ResidencyNotification::LoadWorkerStarted {
                        instance_id: instance_id.clone(),
                        worker: Arc::clone(&worker),
                    });
                    completion.finish(
                        instance_id,
                        Ok(PreparedResidency {
                            // One package, named as its model.
                            package_ids: vec![ModelPackageId(model_id.to_string())],
                            file_hold: None,
                            allocation: allocation(1),
                            device: test_device(),
                            devices: vec![test_device()],
                            mesh: None,
                            worker,
                            resident: model_id.to_string(),
                        }),
                    );
                }));
            }
            Ok(tokio::spawn(async move {
                let _sequence = sequence;
                std::future::pending::<()>().await
            }))
        }

        fn start_worker_release(
            &self,
            instance_id: ModelInstanceId,
            worker: Arc<dyn ResidencyWorker>,
            interrupt_immediately: bool,
        ) -> ReleaseControl {
            let (interrupt, _) = tokio::sync::watch::channel(interrupt_immediately);
            if interrupt_immediately {
                worker.end("model_instance_stopped", "model instance was stopped");
            } else {
                worker.shutdown();
            }
            let notifier = self.client.notifier();
            tokio::spawn(async move {
                tokio::task::yield_now().await;
                notifier.send(ResidencyNotification::ReleaseFinished {
                    instance_id,
                    result: Ok(()),
                });
            });
            ReleaseControl { interrupt, worker }
        }

        fn supervise_worker(
            &self,
            _instance_id: ModelInstanceId,
            _worker: Arc<dyn ResidencyWorker>,
            _resident: TestResident,
        ) {
        }

        fn idle_timeout(&self) -> Option<std::time::Duration> {
            *self.idle_timeout.lock().expect("test idle timeout lock")
        }

        fn demand_ended(&self) {
            self.demand_ends.fetch_add(1, Ordering::AcqRel);
        }

        fn resident_idle(&self, resident: Option<(&ModelInstanceId, &TestResident)>) {
            self.idles.lock().unwrap().push(match resident {
                Some((_, resident)) => Published::Idle(resident.clone()),
                None => Published::Gone,
            });
        }

        fn resident_leased(&self) {
            self.idles.lock().unwrap().push(Published::Leased);
        }
    }

    fn test_residency(
        auto_ready: bool,
    ) -> (
        ResidencyClient<TestResident>,
        tokio::sync::mpsc::UnboundedReceiver<(ModelInstanceId, String)>,
        Arc<Mutex<Vec<Arc<TestResidencyWorker>>>>,
        tokio::task::JoinHandle<()>,
    ) {
        test_residency_with_idle_timeout(auto_ready, Some(std::time::Duration::from_secs(600)))
    }

    struct MutableTestResidency {
        client: ResidencyClient<TestResident>,
        loads: tokio::sync::mpsc::UnboundedReceiver<(ModelInstanceId, String)>,
        workers: Arc<Mutex<Vec<Arc<TestResidencyWorker>>>>,
        idle_timeout: Arc<Mutex<Option<std::time::Duration>>>,
        actor: tokio::task::JoinHandle<()>,
    }

    fn test_residency_with_idle_timeout(
        auto_ready: bool,
        idle_timeout: Option<std::time::Duration>,
    ) -> (
        ResidencyClient<TestResident>,
        tokio::sync::mpsc::UnboundedReceiver<(ModelInstanceId, String)>,
        Arc<Mutex<Vec<Arc<TestResidencyWorker>>>>,
        tokio::task::JoinHandle<()>,
    ) {
        let harness = test_residency_with_mutable_idle_timeout(auto_ready, idle_timeout);
        (harness.client, harness.loads, harness.workers, harness.actor)
    }

    fn test_residency_with_mutable_idle_timeout(
        auto_ready: bool,
        idle_timeout: Option<std::time::Duration>,
    ) -> MutableTestResidency {
        let (client, inbox) = ResidencyClient::channel();
        let (loads, load_events) = tokio::sync::mpsc::unbounded_channel();
        let workers = Arc::new(Mutex::new(Vec::new()));
        let timeout_cell = Arc::new(Mutex::new(idle_timeout));
        let driver = TestResidencyDriver {
            client: client.clone(),
            next_instance_id: Arc::new(AtomicU64::new(1)),
            loads,
            auto_ready,
            workers: Arc::clone(&workers),
            idle_timeout: Arc::clone(&timeout_cell),
            idles: Arc::default(),
            sequences: Arc::default(),
            demand_ends: Arc::default(),
        };
        let actor = tokio::spawn(ModelResidency::new(driver).run(inbox));
        MutableTestResidency {
            client,
            loads: load_events,
            workers,
            idle_timeout: timeout_cell,
            actor,
        }
    }

    /// The ready instance is published idle while no lease holds it, and no longer once one does
    /// or it stops: what a measurement beside it runs in, and is preempted by.
    #[tokio::test]
    async fn the_ready_instance_is_published_idle_while_no_lease_holds_it() {
        let (client, inbox) = ResidencyClient::channel();
        let (loads, _loads) = tokio::sync::mpsc::unbounded_channel();
        let idles = Arc::new(Mutex::new(Vec::new()));
        let driver = TestResidencyDriver {
            client: client.clone(),
            next_instance_id: Arc::new(AtomicU64::new(1)),
            loads,
            auto_ready: true,
            workers: Arc::default(),
            idle_timeout: Arc::new(Mutex::new(Some(std::time::Duration::from_secs(600)))),
            idles: Arc::clone(&idles),
            sequences: Arc::default(),
            demand_ends: Arc::default(),
        };
        let _actor = tokio::spawn(ModelResidency::new(driver).run(inbox));
        let published = || idles.lock().unwrap().clone();
        let ResidencyGrant::Lease(lease) = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Inference { progress: None })
            .await
            .expect("inference acquisition")
        else {
            panic!("an inference acquisition is leased")
        };
        let instance = lease.instance_id().clone();
        let resident = lease.resident().clone();
        client.snapshot().await.unwrap();
        assert!(published().is_empty(), "a leased instance is not idle");
        drop(lease);
        client.snapshot().await.unwrap();
        assert_eq!(published(), [Published::Idle(resident.clone())]);
        let lease = client.lease(instance.clone()).await.unwrap();
        assert_eq!(
            published(),
            [Published::Idle(resident), Published::Leased],
            "a request's lease ends its idleness before it holds the lease"
        );
        drop(lease);
        client.stop(instance).await.unwrap();
        assert_eq!(published().last(), Some(&Published::Gone), "a stopped instance is not idle, and no lease ended that");
    }

    /// Residency's demand for the device holds from the first load through a replacement, the
    /// release and the next load among it, and ends only once nothing is resident or queued:
    /// the device is never free between a release and the load queued behind it.
    #[tokio::test]
    async fn the_device_demand_spans_a_replacement_and_ends_when_nothing_is_resident() {
        let (client, inbox) = ResidencyClient::channel();
        let (loads, _loads) = tokio::sync::mpsc::unbounded_channel();
        let demand_ends = Arc::new(AtomicUsize::new(0));
        let driver = TestResidencyDriver {
            client: client.clone(),
            next_instance_id: Arc::new(AtomicU64::new(1)),
            loads,
            auto_ready: true,
            workers: Arc::default(),
            idle_timeout: Arc::new(Mutex::new(Some(std::time::Duration::from_secs(600)))),
            idles: Arc::default(),
            sequences: Arc::default(),
            demand_ends: Arc::clone(&demand_ends),
        };
        let _actor = tokio::spawn(ModelResidency::new(driver).run(inbox));
        let inference = || ResidencyAcquisition::Inference { progress: None };
        let ResidencyGrant::Lease(first) = client.acquire(test_target("model-a"), inference()).await.unwrap() else {
            panic!("an inference acquisition is leased")
        };
        drop(first);
        let ResidencyGrant::Lease(second) = client.acquire(test_target("model-b"), inference()).await.unwrap() else {
            panic!("an inference acquisition is leased")
        };
        assert_eq!(demand_ends.load(Ordering::Acquire), 0, "the replacement keeps the demand");
        let instance = second.instance_id().clone();
        drop(second);
        client.stop(instance).await.unwrap();
        client.snapshot().await.unwrap();
        assert_eq!(demand_ends.load(Ordering::Acquire), 1, "the demand ends once nothing is resident");
    }

    fn assert_explicit_stop(result: Result<ResidencyGrant<TestResident>, InventoryError>) {
        assert!(matches!(
            result,
            Err(InventoryError::ModelOperation {
                code,
                retryable: false,
                ..
            }) if code == "model_instance_stopped"
        ));
    }

    fn test_target(model_id: &str) -> ResolvedResidencyTarget {
        test_target_with_key(model_id, &format!("configuration:{model_id}"))
    }

    /// The device every test worker opens.
    fn test_device() -> ModelLoadDevice {
        ModelLoadDevice {
            id: magnitude_service_contracts::HardwareDeviceId::new(
                "vulkan:00112233-4455-6677-8899-aabbccddeeff",
            ),
            backend: magnitude_service_contracts::ExecutionBackend::Vulkan,
        }
    }

    /// A ready instance carries the device its worker opened, through a newer allocation
    /// standing, and its stopped state carries none.
    #[tokio::test]
    async fn a_ready_instance_carries_its_workers_device_until_it_stops() {
        let (client, mut loads, _, actor) = test_residency(true);
        let ResidencyGrant::Ready(ready) = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("warm acquisition")
        else {
            panic!("warm acquisition returned a lease")
        };
        let (instance_id, _) = loads.recv().await.expect("model load");
        let ModelInstanceLifecycle::Ready { device, .. } = &ready.lifecycle else {
            panic!("a warm grant is ready")
        };
        assert_eq!(*device, test_device());

        let observed = allocation(2);
        client
            .notifier()
            .send(ResidencyNotification::AllocationObserved {
                instance_id: instance_id.clone(),
                allocation: observed.clone(),
            });
        let snapshot = client.snapshot().await.unwrap();
        assert_eq!(
            snapshot.instances.last().map(|instance| &instance.lifecycle),
            Some(&ModelInstanceLifecycle::Ready {
                allocation: observed,
                device: test_device(),
                devices: vec![test_device()],
                mesh: None,
            })
        );

        client.stop(instance_id).await.expect("ready stop");
        let snapshot = client.snapshot().await.unwrap();
        assert!(matches!(
            snapshot.instances.last().map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Stopped {
                reason: ModelReleaseReason::UserStop
            })
        ));
        actor.abort();
    }

    fn test_target_with_key(model_id: &str, configuration_key: &str) -> ResolvedResidencyTarget {
        ResolvedResidencyTarget {
            model_id: format!("hf:test/{model_id}/{model_id}.gguf")
                .parse()
                .expect("valid test model ID"),
            configuration: test_configuration(model_id),
            drafter_choice: DrafterChoice::None,
            context_choice: ContextChoice::Auto,
            configuration_key: configuration_key.to_owned(),
            stable_auto_key: None,
        }
    }

    fn test_auto_target(
        model_id: &str,
        configuration_key: &str,
        stable_auto_key: &str,
    ) -> ResolvedResidencyTarget {
        ResolvedResidencyTarget {
            stable_auto_key: Some(stable_auto_key.to_owned()),
            ..test_target_with_key(model_id, configuration_key)
        }
    }

    #[tokio::test]
    async fn equivalent_loading_demand_joins_one_instance_and_stop_terminalizes_every_waiter() {
        let (client, mut loads, _, actor) = test_residency(false);
        let first = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (instance_id, model_id) = loads.recv().await.expect("first load admitted");
        assert_eq!(model_id, "hf:test/model-a/model-a.gguf");
        let second = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        tokio::task::yield_now().await;

        assert!(loads.try_recv().is_err());
        let snapshot = client.snapshot().await.unwrap();
        assert_eq!(snapshot.instances.len(), 1);
        assert_eq!(snapshot.instances[0].id, instance_id);
        assert!(matches!(
            snapshot.instances[0].lifecycle,
            ModelInstanceLifecycle::Loading { .. }
        ));

        client
            .stop(instance_id.clone())
            .await
            .expect("stop completes");
        assert_explicit_stop(first.await.expect("first waiter task"));
        assert_explicit_stop(second.await.expect("second waiter task"));
        let snapshot = client.snapshot().await.unwrap();
        assert!(matches!(
            snapshot
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Stopped {
                reason: ModelReleaseReason::UserStop
            })
        ));
        actor.abort();
    }

    #[tokio::test]
    async fn changed_configuration_replaces_residency_for_the_same_model_id() {
        let (client, mut loads, _, actor) = test_residency(true);
        let first = client
            .acquire(
                test_target_with_key("model-a", "configuration:v1"),
                ResidencyAcquisition::Warm,
            )
            .await
            .expect("first configuration becomes ready");
        let ResidencyGrant::Ready(first) = first else {
            panic!("warm acquisition returned an inference lease");
        };
        let _ = loads.recv().await.expect("first configuration load");

        let replacement = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target_with_key("model-a", "configuration:v2"),
                        ResidencyAcquisition::Warm,
                    )
                    .await
            }
        });
        let (replacement_id, replacement_model_id) =
            loads.recv().await.expect("replacement configuration load");
        assert_eq!(replacement_model_id, "hf:test/model-a/model-a.gguf");
        assert_ne!(replacement_id, first.id);
        assert!(matches!(
            replacement.await.expect("replacement task"),
            Ok(ResidencyGrant::Ready(_))
        ));

        client.stop(replacement_id).await.expect("replacement stop");
        actor.abort();
    }

    /// A removal releases the model reading its packages as its caller says: one no user asked
    /// of the model is refused while it serves, which it goes on doing; one its user asked
    /// stops it, and is answered once it has stopped. A model reading none of them is left
    /// serving.
    #[tokio::test]
    async fn a_removal_stops_or_keeps_the_model_reading_its_packages() {
        let (client, mut loads, _, actor) = test_residency(true);
        let ready = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("warm acquisition");
        let _ = loads.recv().await.expect("resident load");
        let package = ModelPackageId("hf:test/model-a/model-a.gguf".to_owned());
        let lifecycle = || async {
            client.snapshot().await.unwrap().instances.last().map(|instance| instance.lifecycle.clone())
        };
        client
            .release_packages(vec![ModelPackageId("another".to_owned())], LoadedPackages::Stop)
            .await
            .expect("no model reads another package");
        assert!(matches!(
            client.release_packages(vec![package.clone()], LoadedPackages::Keep).await,
            Err(InventoryError::Loaded(_))
        ));
        assert!(matches!(lifecycle().await, Some(ModelInstanceLifecycle::Ready { .. })));
        drop(ready);
        client
            .release_packages(vec![package], LoadedPackages::Stop)
            .await
            .expect("the model reading the package stopped");
        assert!(matches!(
            lifecycle().await,
            Some(ModelInstanceLifecycle::Stopped { reason: ModelReleaseReason::UserStop })
        ));
        actor.abort();
    }

    #[tokio::test]
    async fn conflicting_loading_demand_is_fifo_and_stale_stop_cannot_touch_the_successor() {
        let (client, mut loads, _, actor) = test_residency(false);
        let request = |model_id: &'static str| {
            let client = client.clone();
            tokio::spawn(async move {
                client
                    .acquire(
                        test_target(model_id),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            })
        };
        let first = request("model-a");
        let (first_id, _) = loads.recv().await.expect("first load admitted");
        let second = request("model-b");
        let third = request("model-c");
        tokio::task::yield_now().await;
        assert!(loads.try_recv().is_err());

        client.stop(first_id.clone()).await.expect("first stop");
        let (second_id, second_model) = loads.recv().await.expect("second load admitted");
        assert_eq!(second_model, "hf:test/model-b/model-b.gguf");
        client
            .stop(first_id)
            .await
            .expect("stale stop is idempotent");
        assert_eq!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.id),
            Some(&second_id),
        );

        client.stop(second_id).await.expect("second stop");
        let (third_id, third_model) = loads.recv().await.expect("third load admitted");
        assert_eq!(third_model, "hf:test/model-c/model-c.gguf");
        client.stop(third_id).await.expect("third stop");
        assert_explicit_stop(first.await.expect("first task"));
        assert_explicit_stop(second.await.expect("second task"));
        assert_explicit_stop(third.await.expect("third task"));
        actor.abort();
    }

    #[tokio::test]
    async fn each_models_latest_terminal_preserves_its_diagnosis_and_publication_order() {
        let (client, _loads, _workers, actor) = test_residency(true);
        let warm = |model| {
            let client = &client;
            async move {
                let ResidencyGrant::Ready(instance) =
                    client.acquire(test_target(model), ResidencyAcquisition::Warm).await.unwrap()
                else { panic!("expected a warmed model") };
                instance.id
            }
        };
        let first = warm("model-a").await;
        client.notifier().send(ResidencyNotification::WorkerFailed {
            instance_id: first.clone(),
            failure: ModelOperationFailure::Operation {
                code: "worker_lost".into(), message: "first worker exited".into(), retryable: true,
            },
        });
        // Queuing B after the failure waits for A's worker to retire.
        let second = warm("model-b").await;
        client.stop(second.clone()).await.unwrap();
        let snapshot = client.snapshot().await.unwrap();
        let [failed, stopped] = snapshot.instances.as_slice() else { panic!("two completed models") };
        assert_eq!(failed.id, first);
        assert!(matches!(failed.lifecycle, ModelInstanceLifecycle::Failed { .. }));
        assert_eq!(stopped.id, second);
        assert!(matches!(stopped.lifecycle, ModelInstanceLifecycle::Stopped { reason: ModelReleaseReason::UserStop }));
        let retry = warm("model-a").await;
        let snapshot = client.snapshot().await.unwrap();
        assert_eq!(snapshot.instances.iter().map(|instance| &instance.id).collect::<Vec<_>>(), [&first, &second, &retry]);
        client.stop(retry.clone()).await.unwrap();
        let current = warm("model-c").await;
        client.stop(first).await.expect("stopping a superseded occurrence is idempotent");
        let snapshot = client.snapshot().await.unwrap();
        assert_eq!(snapshot.instances.iter().map(|instance| &instance.id).collect::<Vec<_>>(), [&second, &retry, &current]);
        assert!(matches!(snapshot.instances[2].lifecycle, ModelInstanceLifecycle::Ready { .. }));
        client.stop(current).await.unwrap();
        actor.abort();
    }

    #[tokio::test]
    async fn cancelled_waiter_detaches_without_cancelling_the_shared_load() {
        let (client, mut loads, _, actor) = test_residency(false);
        let cancelled = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (instance_id, _) = loads.recv().await.expect("load admitted");
        cancelled.abort();
        let joined = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        tokio::task::yield_now().await;
        assert!(loads.try_recv().is_err());
        assert_eq!(client.snapshot().await.unwrap().instances.len(), 1);

        client.stop(instance_id).await.expect("stop completes");
        assert_explicit_stop(joined.await.expect("joined task"));
        actor.abort();
    }

    #[tokio::test]
    async fn ready_stop_interrupts_active_execution_and_a_later_request_gets_a_new_instance() {
        let (client, mut loads, workers, actor) = test_residency(true);
        let first_lease = match client
            .acquire(
                test_target("model-a"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("first acquisition")
        {
            ResidencyGrant::Lease(lease) => lease,
            ResidencyGrant::Ready(_) => panic!("inference acquisition returned warm result"),
        };
        let (first_id, _) = loads.recv().await.expect("first load");
        client.stop(first_id.clone()).await.expect("ready stop");
        assert_eq!(
            workers.lock().expect("test worker lock")[0]
                .interrupted
                .load(Ordering::Acquire),
            1,
        );
        drop(first_lease);

        let second_lease = match client
            .acquire(
                test_target("model-a"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("second acquisition")
        {
            ResidencyGrant::Lease(lease) => lease,
            ResidencyGrant::Ready(_) => panic!("inference acquisition returned warm result"),
        };
        let (second_id, _) = loads.recv().await.expect("second load");
        assert_ne!(first_id, second_id);
        drop(second_lease);
        client.stop(second_id).await.expect("second stop");
        actor.abort();
    }

    #[tokio::test]
    async fn canceled_load_retains_worker_before_or_after_stop_notification() {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            for start_after_stop in [false, true] {
                let (client, mut loads, _, actor) = test_residency(false);
                let loading = tokio::spawn({ let client = client.clone(); async move {
                    client.acquire(test_target("model-a"), ResidencyAcquisition::Warm).await
                }});
                let (instance_id, _) = loads.recv().await.unwrap();
                let worker = Arc::new(TestResidencyWorker::default());
                worker.fail_retirement.store(true, Ordering::Release);
                let started = ResidencyCommand::Notification(ResidencyNotification::LoadWorkerStarted { instance_id: instance_id.clone(), worker: worker.clone() });
                let (reply, stopped) = tokio::sync::oneshot::channel();
                let stop = ResidencyCommand::Stop { instance_id: instance_id.clone(), reply };
                let commands = if start_after_stop { [stop, started] } else { [started, stop] };
                for command in commands { client.commands.send(command).unwrap(); }
                assert!(matches!(stopped.await.unwrap(), Err(InventoryError::ModelOperation { code, .. }) if code == "worker_retirement_failed"));
                assert_explicit_stop(loading.await.unwrap());
                let snapshot = client.snapshot().await.unwrap();
                assert_eq!(snapshot.instances[0].id, instance_id);
                assert!(matches!(snapshot.instances[0].lifecycle, ModelInstanceLifecycle::Stopping { .. }));
                assert!(client.acquire(test_target("model-b"), ResidencyAcquisition::Warm).await.is_err());
                assert!(client.release_packages(vec![ModelPackageId("test-package".into())], LoadedPackages::Stop).await.is_err());
                assert!(loads.try_recv().is_err());
                worker.fail_retirement.store(false, Ordering::Release);
                client.stop(instance_id).await.expect("retry retires canceled load worker");
                let next = tokio::spawn({ let client = client.clone(); async move {
                    client.acquire(test_target("model-b"), ResidencyAcquisition::Warm).await
                }});
                let (next_id, _) = loads.recv().await.unwrap();
                client.stop(next_id).await.unwrap();
                assert_explicit_stop(next.await.unwrap());
                actor.abort();
            }
        }).await.expect("cancellation lost worker ownership or a reply");
    }

    /// A stop during a load's Prepare ends the load. Its sequence outlives
    /// the load's task, so the stop closes it: the next worker (the Load after the Prepare) never
    /// starts, and the stop completes, and the next load may start, only once the sequence is
    /// done with every worker it started.
    #[tokio::test]
    async fn a_stop_during_a_loads_prepare_starts_no_further_worker_and_waits_for_the_sequence() {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            let (client, inbox) = ResidencyClient::channel();
            let (loads, mut load_events) = tokio::sync::mpsc::unbounded_channel();
            let sequences = Arc::new(Mutex::new(Vec::new()));
            let driver = TestResidencyDriver {
                client: client.clone(),
                next_instance_id: Arc::new(AtomicU64::new(1)),
                loads,
                auto_ready: false,
                workers: Arc::default(),
                idle_timeout: Arc::new(Mutex::new(Some(std::time::Duration::from_secs(600)))),
                idles: Arc::default(),
                sequences: Arc::clone(&sequences),
                demand_ends: Arc::default(),
            };
            let actor = tokio::spawn(ModelResidency::new(driver).run(inbox));
            let loading = tokio::spawn({ let client = client.clone(); async move {
                client.acquire(test_target("model-a"), ResidencyAcquisition::Warm).await
            }});
            let (instance_id, _) = load_events.recv().await.unwrap();
            // The sequence as its blocking thread holds it, past its task's abort.
            let sequence = sequences.lock().unwrap()[0].upgrade().expect("the load holds its sequence");
            let prepare = Arc::new(TestResidencyWorker::default());
            sequence
                .start(|| client.notifier().send(ResidencyNotification::LoadWorkerStarted {
                    instance_id: instance_id.clone(),
                    worker: prepare.clone(),
                }))
                .expect("an open sequence starts its worker");
            client.snapshot().await.unwrap();
            let stop = tokio::spawn({ let client = client.clone(); let instance_id = instance_id.clone(); async move {
                client.stop(instance_id).await
            }});
            // The stop closes the sequence: its next worker is never started.
            while sequence.start(|| ()).is_some() {
                tokio::task::yield_now().await;
            }
            assert_explicit_stop(loading.await.unwrap());
            assert!(prepare.interrupted.load(Ordering::Acquire) > 0, "the Prepare worker is ended");
            for _ in 0..64 {
                tokio::task::yield_now().await;
            }
            assert!(!stop.is_finished(), "the stop completes only once the sequence ends");
            drop(sequence);
            stop.await.unwrap().expect("the stop completes as the sequence ends");
            assert!(load_events.try_recv().is_err(), "no further load starts");
            let snapshot = client.snapshot().await.unwrap();
            assert!(snapshot.instances.iter().all(|instance| !matches!(instance.lifecycle, ModelInstanceLifecycle::Loading { .. })));
            actor.abort();
        }).await.expect("a stopped load's sequence started a worker or the stop outran it");
    }

    #[tokio::test]
    async fn failed_load_and_ready_worker_retain_ownership_until_cleanup_succeeds() {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            for ready in [false, true] {
                let (client, mut loads, workers, actor) = test_residency(ready);
                let mut acquisition = Some(tokio::spawn({ let client = client.clone(); async move {
                    client.acquire(test_target("model-a"), ResidencyAcquisition::Warm).await
                }}));
                let (instance_id, _) = loads.recv().await.unwrap();
                let worker = if ready {
                    acquisition.take().unwrap().await.unwrap().unwrap();
                    Arc::clone(&workers.lock().unwrap()[0])
                } else {
                    let worker = Arc::new(TestResidencyWorker::default());
                    client.notifier().send(ResidencyNotification::LoadWorkerStarted {
                        instance_id: instance_id.clone(), worker: worker.clone(),
                    });
                    worker
                };
                worker.fail_retirement.store(true, Ordering::Release);
                let failure = ModelOperationFailure::new("fixture_failure", "original worker failure", false);
                let command = if ready {
                    ResidencyCommand::Notification(ResidencyNotification::WorkerFailed { instance_id: instance_id.clone(), failure })
                } else {
                    ResidencyCommand::LoadFinished { instance_id: instance_id.clone(), result: Err(failure) }
                };
                client.commands.send(command).unwrap();
                if let Some(acquisition) = acquisition {
                    assert!(matches!(acquisition.await.unwrap(),
                        Err(InventoryError::ModelOperation { code, .. }) if code == "fixture_failure"));
                }
                // The next admission waits on cleanup and must receive its failure, not start a successor.
                assert!(matches!(client.acquire(test_target("model-b"), ResidencyAcquisition::Warm).await,
                    Err(InventoryError::ModelOperation { code, .. }) if code == "worker_retirement_failed"));
                let snapshot = client.snapshot().await.unwrap();
                assert_eq!(snapshot.instances.len(), 1);
                assert_eq!(snapshot.instances[0].id, instance_id);
                assert!(matches!(snapshot.instances[0].lifecycle,
                    ModelInstanceLifecycle::Stopping { reason: ModelReleaseReason::Failure, .. }));
                assert!(client.release_packages(vec![ModelPackageId("test-package".into())], LoadedPackages::Stop).await.is_err());
                assert!(loads.try_recv().is_err());
                worker.fail_retirement.store(false, Ordering::Release);
                client.stop(instance_id.clone()).await.expect("cleanup retry retires failed worker");
                let snapshot = client.snapshot().await.unwrap();
                let terminal = snapshot.instances.iter().find(|instance| instance.id == instance_id).unwrap();
                assert!(matches!(&terminal.lifecycle, ModelInstanceLifecycle::Failed { failure }
                    if serde_json::to_string(failure).unwrap().contains("fixture_failure")));
                let next = tokio::spawn({ let client = client.clone(); async move {
                    client.acquire(test_target("model-b"), ResidencyAcquisition::Warm).await
                }});
                let (next_id, _) = loads.recv().await.unwrap();
                client.stop(next_id).await.unwrap();
                let _ = next.await.unwrap();
                actor.abort();
            }
        }).await.expect("failure cleanup lost ownership or admission reply");
    }

    #[tokio::test]
    async fn unproven_ready_release_blocks_loads_and_removal_until_exact_stop_retry() {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            for explicit_stop in [true, false] {
                let (client, mut loads, workers, actor) = test_residency(true);
                client.acquire(test_target("model-a"), ResidencyAcquisition::Warm).await.unwrap();
                let (first_id, _) = loads.recv().await.unwrap();
                let worker = Arc::clone(&workers.lock().unwrap()[0]);
                worker.fail_retirement.store(true, Ordering::Release);
                let failed = if explicit_stop {
                    client.stop(first_id.clone()).await
                } else {
                    client.acquire(test_target("model-b"), ResidencyAcquisition::Warm).await.map(|_| ())
                };
                assert!(matches!(failed, Err(InventoryError::ModelOperation { code, .. }) if code == "worker_retirement_failed"));
                let snapshot = client.snapshot().await.unwrap();
                assert_eq!(snapshot.instances.len(), 1);
                assert_eq!(snapshot.instances[0].id, first_id);
                assert!(matches!(snapshot.instances[0].lifecycle, ModelInstanceLifecycle::Stopping { .. }));
                assert!(client.acquire(test_target("model-b"), ResidencyAcquisition::Warm).await.is_err());
                assert!(client.release_packages(vec![ModelPackageId("test-package".into())], LoadedPackages::Stop).await.is_err());
                assert!(loads.try_recv().is_err(), "unproven retirement admitted a new load");
                worker.fail_retirement.store(false, Ordering::Release);
                client.stop(first_id.clone()).await.expect("retry retires the same worker");
                client.acquire(test_target("model-b"), ResidencyAcquisition::Warm).await.unwrap();
                let (next_id, _) = loads.recv().await.unwrap();
                assert_ne!(first_id, next_id);
                client.stop(next_id).await.unwrap();
                actor.abort();
            }
        }).await.expect("retirement failure or retry lost a reply");
    }

    /// Queue commands in the current-thread actor's mailbox before yielding to
    /// it. Each snapshot is a fence after the preceding commands.
    #[tokio::test]
    async fn vanished_replacement_preserves_the_ready_worker() {
        let (client, mut loads, workers, actor) = test_residency(true);
        let ResidencyGrant::Ready(instance) =
            client.acquire(test_target("model-a"), ResidencyAcquisition::Warm).await.unwrap()
        else { panic!("expected a warmed model") };
        loads.recv().await.unwrap();
        let replace = || Box::pin(client.acquire(test_target("model-b"), ResidencyAcquisition::Warm));

        // Abandoned before admission, with no lease to protect the resident.
        let mut queued = replace();
        assert!(futures_util::poll!(&mut queued).is_pending());
        drop(queued);
        assert_eq!(client.snapshot().await.unwrap().instances.as_slice(), std::slice::from_ref(&instance));

        // Cancel while draining and reopen admissions while the lease still exists.
        let lease = client.lease(instance.id.clone()).await.unwrap();
        let mut draining = replace();
        assert!(futures_util::poll!(&mut draining).is_pending());
        assert!(matches!(client.snapshot().await.unwrap().instances[0].lifecycle,
            ModelInstanceLifecycle::Stopping { reason: ModelReleaseReason::Replacement, .. }));
        let mut same = Box::pin(client.acquire(test_target("model-a"), ResidencyAcquisition::Warm));
        assert!(futures_util::poll!(&mut same).is_pending());
        drop(draining);
        assert!(matches!(same.await.unwrap(), ResidencyGrant::Ready(ready) if ready == instance));
        assert_eq!(client.snapshot().await.unwrap().instances.as_slice(), std::slice::from_ref(&instance));

        // The final lease's notification is received before the cancellation wakeup.
        let mut racing = replace();
        assert!(futures_util::poll!(&mut racing).is_pending());
        assert!(matches!(client.snapshot().await.unwrap().instances[0].lifecycle,
            ModelInstanceLifecycle::Stopping { reason: ModelReleaseReason::Replacement, .. }));
        drop(lease);
        drop(racing);
        assert_eq!(client.snapshot().await.unwrap().instances.as_slice(), std::slice::from_ref(&instance));
        assert!(loads.try_recv().is_err());
        assert_eq!(workers.lock().unwrap()[0].shutdown.load(Ordering::Acquire), 0);
        client.stop(instance.id).await.unwrap();
        actor.abort();
    }

    #[tokio::test]
    async fn replacement_drains_the_accepted_lease_before_starting_the_next_model() {
        let (client, mut loads, workers, actor) = test_residency(true);
        let lease = match client
            .acquire(
                test_target("model-a"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("first acquisition")
        {
            ResidencyGrant::Lease(lease) => lease,
            ResidencyGrant::Ready(_) => panic!("inference acquisition returned warm result"),
        };
        let _ = loads.recv().await.expect("first load");
        let replacement = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-b"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        tokio::task::yield_now().await;
        assert!(loads.try_recv().is_err());
        assert_eq!(
            workers.lock().expect("test worker lock")[0]
                .shutdown
                .load(Ordering::Acquire),
            0,
        );

        drop(lease);
        let (_, model_id) = loads.recv().await.expect("replacement load");
        assert_eq!(model_id, "hf:test/model-b/model-b.gguf");
        assert!(matches!(
            replacement.await.expect("replacement task"),
            Ok(ResidencyGrant::Ready(_))
        ));
        assert_eq!(
            workers.lock().expect("test worker lock")[0]
                .shutdown
                .load(Ordering::Acquire),
            1,
        );
        let current = client
            .snapshot()
            .await
            .unwrap()
            .instances
            .last()
            .expect("current instance")
            .id
            .clone();
        client.stop(current).await.expect("cleanup stop");
        actor.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn inference_lease_blocks_idle_release_and_final_release_starts_a_full_interval() {
        let timeout = std::time::Duration::from_secs(60);
        let (client, mut loads, workers, actor) = test_residency_with_idle_timeout(true, Some(timeout));
        let lease = match client
            .acquire(
                test_target("model-a"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("inference acquisition")
        {
            ResidencyGrant::Lease(lease) => lease,
            ResidencyGrant::Ready(_) => panic!("inference acquisition returned warm result"),
        };
        let _ = loads.recv().await.expect("model load");

        tokio::time::advance(timeout * 2).await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));

        drop(lease);
        tokio::task::yield_now().await;
        tokio::time::advance(timeout - std::time::Duration::from_secs(1)).await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));
        tokio::time::advance(std::time::Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
        tokio::task::yield_now().await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Stopped {
                reason: ModelReleaseReason::IdleTimeout
            })
        ));
        assert_eq!(
            workers.lock().expect("test worker lock")[0]
                .shutdown
                .load(Ordering::Acquire),
            1,
        );
        actor.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn equivalent_warm_demand_restarts_the_idle_interval() {
        let timeout = std::time::Duration::from_secs(60);
        let (client, mut loads, _, actor) = test_residency_with_idle_timeout(true, Some(timeout));
        let first = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("warm acquisition");
        assert!(matches!(first, ResidencyGrant::Ready(_)));
        let _ = loads.recv().await.expect("model load");

        tokio::time::advance(timeout - std::time::Duration::from_secs(1)).await;
        let second = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("equivalent warm acquisition");
        assert!(matches!(second, ResidencyGrant::Ready(_)));
        tokio::time::advance(timeout - std::time::Duration::from_secs(1)).await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));
        actor.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn unrelated_package_removal_does_not_restart_the_idle_interval() {
        let timeout = std::time::Duration::from_secs(60);
        let (client, mut loads, _, actor) = test_residency_with_idle_timeout(true, Some(timeout));
        let ready = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("warm acquisition");
        assert!(matches!(ready, ResidencyGrant::Ready(_)));
        let _ = loads.recv().await.expect("model load");

        tokio::time::advance(timeout / 2).await;
        client
            .release_packages(vec![ModelPackageId("unrelated-package".to_owned())], LoadedPackages::Keep)
            .await
            .expect("no model reads an unrelated package");
        tokio::task::yield_now().await;

        tokio::time::advance(timeout / 2).await;
        tokio::task::yield_now().await;
        tokio::task::yield_now().await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Stopped {
                reason: ModelReleaseReason::IdleTimeout
            })
        ));
        actor.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn disabled_idle_timeout_keeps_resident_model_loaded_indefinitely() {
        let (client, mut loads, _, actor) = test_residency_with_idle_timeout(true, None);
        let ready = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("warm acquisition");
        assert!(matches!(ready, ResidencyGrant::Ready(_)));
        let _ = loads.recv().await.expect("model load");

        tokio::time::advance(std::time::Duration::from_secs(24 * 60 * 60)).await;
        tokio::task::yield_now().await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));
        actor.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn live_idle_timeout_update_applies_immediately_without_unloading_resident_model() {
        let MutableTestResidency {
            client,
            mut loads,
            idle_timeout: timeout_cell,
            actor,
            ..
        } = test_residency_with_mutable_idle_timeout(
            true,
            Some(std::time::Duration::from_secs(60 * 60)),
        );
        let ready = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("warm acquisition");
        assert!(matches!(ready, ResidencyGrant::Ready(_)));
        let _ = loads.recv().await.expect("model load");

        // Advance 30 minutes, then switch to Never (None) -> model stays loaded well past 60m.
        tokio::time::advance(std::time::Duration::from_secs(30 * 60)).await;
        *timeout_cell.lock().unwrap() = None;
        client.refresh_idle_timeout().await.unwrap();

        tokio::time::advance(std::time::Duration::from_secs(10 * 60 * 60)).await;
        tokio::task::yield_now().await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));

        // Switch from Never to 15 minutes -> stays loaded right away, unloads after 15 minutes.
        *timeout_cell.lock().unwrap() = Some(std::time::Duration::from_secs(15 * 60));
        client.refresh_idle_timeout().await.unwrap();

        tokio::time::advance(std::time::Duration::from_secs(15 * 60 - 1)).await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));

        tokio::time::advance(std::time::Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
        tokio::task::yield_now().await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Stopped {
                reason: ModelReleaseReason::IdleTimeout
            })
        ));
        actor.abort();
    }

    #[tokio::test(start_paused = true)]
    async fn live_idle_timeout_update_during_active_lease_takes_effect_after_release() {
        let MutableTestResidency {
            client,
            mut loads,
            idle_timeout: timeout_cell,
            actor,
            ..
        } = test_residency_with_mutable_idle_timeout(true, None);
        let ResidencyGrant::Lease(lease) = client
            .acquire(
                test_target("model-a"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("inference acquisition")
        else {
            panic!("inference acquisition must return lease");
        };
        let _ = loads.recv().await.expect("model load");

        *timeout_cell.lock().unwrap() = Some(std::time::Duration::from_secs(5 * 60));
        client.refresh_idle_timeout().await.unwrap();

        tokio::time::advance(std::time::Duration::from_secs(10 * 60)).await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));

        drop(lease);
        tokio::task::yield_now().await;
        tokio::time::advance(std::time::Duration::from_secs(5 * 60 - 1)).await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Ready { .. })
        ));

        tokio::time::advance(std::time::Duration::from_secs(1)).await;
        tokio::task::yield_now().await;
        tokio::task::yield_now().await;
        assert!(matches!(
            client
                .snapshot()
                .await
                .unwrap()
                .instances
                .last()
                .map(|instance| &instance.lifecycle),
            Some(ModelInstanceLifecycle::Stopped {
                reason: ModelReleaseReason::IdleTimeout
            })
        ));
        actor.abort();
    }

    #[test]
    fn explicit_stop_is_a_canonical_non_retryable_preparation_result() {
        for reason in [ModelReleaseReason::UserStop, ModelReleaseReason::Replacement] {
            match stopped_instance_preparation_error(&reason) {
                InventoryError::ModelOperation {
                    code,
                    message,
                    retryable,
                } => {
                    assert_eq!(code, "model_instance_stopped");
                    assert_eq!(message, "model instance was stopped");
                    assert!(!retryable);
                }
                error => panic!("unexpected stopped-instance result for {reason:?}: {error:?}"),
            }
        }
    }

    #[tokio::test]
    async fn warm_load_preempts_in_progress_warm_load_immediately() {
        let (client, mut loads, _, actor) = test_residency(false);
        let first = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (first_id, first_model) = loads.recv().await.expect("first load admitted");
        assert_eq!(first_model, "hf:test/model-a/model-a.gguf");

        let second = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-b"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (second_id, second_model) = loads.recv().await.expect("second load preempts first");
        assert_eq!(second_model, "hf:test/model-b/model-b.gguf");
        assert_ne!(first_id, second_id);
        assert_explicit_stop(first.await.expect("first task"));

        let snapshot = client.snapshot().await.unwrap();
        assert!(snapshot.instances.iter().any(|instance| {
            instance.id == first_id
                && matches!(
                    instance.lifecycle,
                    ModelInstanceLifecycle::Stopped {
                        reason: ModelReleaseReason::Replacement
                    }
                )
        }));
        assert!(snapshot.instances.iter().any(|instance| {
            instance.id == second_id
                && matches!(instance.lifecycle, ModelInstanceLifecycle::Loading { .. })
        }));

        client.stop(second_id).await.expect("cleanup stop");
        assert_explicit_stop(second.await.expect("second task"));
        actor.abort();
    }

    #[tokio::test]
    async fn warm_load_preempts_in_progress_inference_load_immediately() {
        let (client, mut loads, _, actor) = test_residency(false);
        let first = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target("model-a"),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            }
        });
        let (first_id, _) = loads.recv().await.expect("first inference load admitted");

        let second = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-b"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (second_id, second_model) = loads.recv().await.expect("warm load preempts inference");
        assert_eq!(second_model, "hf:test/model-b/model-b.gguf");
        assert_ne!(first_id, second_id);
        assert_explicit_stop(first.await.expect("preempted inference gets stopped error"));

        client.stop(second_id).await.expect("cleanup stop");
        assert_explicit_stop(second.await.expect("second task"));
        actor.abort();
    }

    #[tokio::test]
    async fn inference_load_preempts_in_progress_warm_load_immediately() {
        let (client, mut loads, _, actor) = test_residency(false);
        let first = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (first_id, _) = loads.recv().await.expect("warm load admitted");

        let second = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target("model-b"),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            }
        });
        let (second_id, second_model) = loads.recv().await.expect("inference preempts warm load");
        assert_eq!(second_model, "hf:test/model-b/model-b.gguf");
        assert_ne!(first_id, second_id);
        assert_explicit_stop(first.await.expect("warm load superseded"));

        client.stop(second_id).await.expect("cleanup stop");
        assert_explicit_stop(second.await.expect("second task"));
        actor.abort();
    }

    #[tokio::test]
    async fn cancelled_inference_load_preempts_for_queued_inference_immediately() {
        let (client, mut loads, _, actor) = test_residency(false);
        let first = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target("model-a"),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            }
        });
        let (first_id, _) = loads.recv().await.expect("first inference admitted");

        let second = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target("model-b"),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            }
        });
        tokio::task::yield_now().await;
        assert!(
            loads.try_recv().is_err(),
            "second inference queues politely behind active first inference"
        );

        first.abort();
        let (second_id, second_model) = loads
            .recv()
            .await
            .expect("cancelling first inference immediately advances to second");
        assert_eq!(second_model, "hf:test/model-b/model-b.gguf");
        assert_ne!(first_id, second_id);

        client.stop(second_id).await.expect("cleanup stop");
        assert_explicit_stop(second.await.expect("second task"));
        actor.abort();
    }

    #[tokio::test]
    async fn orphaned_inference_load_cancels_only_when_its_last_waiter_cancels() {
        let (client, mut loads, _, actor) = test_residency(false);
        let first = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target("model-a"),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            }
        });
        let (instance_id, _) = loads.recv().await.expect("first inference admitted");
        let second = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target("model-a"),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            }
        });
        tokio::task::yield_now().await;

        // Dropping one of two inference waiters keeps the shared load going.
        first.abort();
        tokio::task::yield_now().await;
        let snapshot = client.snapshot().await.unwrap();
        assert!(snapshot.instances.iter().any(|instance| {
            instance.id == instance_id
                && matches!(instance.lifecycle, ModelInstanceLifecycle::Loading { .. })
        }));

        // Dropping the last inference waiter cancels the orphaned load immediately.
        second.abort();
        let mut stopped = false;
        for _ in 0..32 {
            let snapshot = client.snapshot().await.unwrap();
            if snapshot.instances.iter().any(|instance| {
                instance.id == instance_id
                    && matches!(
                        instance.lifecycle,
                        ModelInstanceLifecycle::Stopped {
                            reason: ModelReleaseReason::UserStop
                        }
                    )
            }) {
                stopped = true;
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(stopped, "orphaned inference load should cancel immediately");
        actor.abort();
    }

    #[tokio::test]
    async fn rapid_warm_switching_skips_obsolete_intermediate_models() {
        let (client, inbox) = ResidencyClient::channel();
        let (loads_tx, mut loads) = tokio::sync::mpsc::unbounded_channel();
        let sequences = Arc::new(Mutex::new(Vec::new()));
        let driver = TestResidencyDriver {
            client: client.clone(),
            next_instance_id: Arc::new(AtomicU64::new(1)),
            loads: loads_tx,
            auto_ready: false,
            workers: Arc::default(),
            idle_timeout: Arc::new(Mutex::new(Some(std::time::Duration::from_secs(600)))),
            idles: Arc::default(),
            sequences: Arc::clone(&sequences),
            demand_ends: Arc::default(),
        };
        let actor = tokio::spawn(ModelResidency::new(driver).run(inbox));

        let a = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (a_id, _) = loads.recv().await.expect("model-a admitted");

        // Keep model-a's load sequence alive briefly so model-a stays in StoppingLoad while
        // model-b and model-c arrive back-to-back.
        let held_sequence = sequences
            .lock()
            .unwrap()
            .first()
            .and_then(std::sync::Weak::upgrade)
            .expect("model-a sequence is live");

        let b = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-b"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        // Wait until model-a transitions to Stopping (preempted by B) while still held by sequence.
        let mut stopping = false;
        for _ in 0..32 {
            let snapshot = client.snapshot().await.unwrap();
            if snapshot.instances.iter().any(|instance| {
                instance.id == a_id
                    && matches!(
                        instance.lifecycle,
                        ModelInstanceLifecycle::Stopping {
                            reason: ModelReleaseReason::Replacement,
                            ..
                        }
                    )
            }) {
                stopping = true;
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(stopping, "model-a should be stopping for replacement");

        // Model-c arrives before model-a finishes retiring: model-b is superseded immediately.
        let c = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-c"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        assert_explicit_stop(b.await.expect("model-b superseded while queued"));
        assert!(loads.try_recv().is_err(), "model-b must never start loading");

        // Release model-a's sequence: model-c starts directly.
        drop(held_sequence);
        let (c_id, c_model) = loads.recv().await.expect("model-c starts directly");
        assert_eq!(c_model, "hf:test/model-c/model-c.gguf");
        assert_explicit_stop(a.await.expect("model-a task"));

        client.stop(c_id).await.expect("cleanup stop");
        assert_explicit_stop(c.await.expect("model-c task"));
        actor.abort();
    }

    #[tokio::test]
    async fn warm_load_for_draining_ready_model_cancels_queued_warm_replacement() {
        let (client, mut loads, _, actor) = test_residency(true);
        let lease = match client
            .acquire(
                test_target("model-a"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("model-a ready")
        {
            ResidencyGrant::Lease(lease) => lease,
            ResidencyGrant::Ready(_) => panic!("expected lease"),
        };
        let (a_id, _) = loads.recv().await.unwrap();

        let b = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-b"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        tokio::task::yield_now().await;
        assert!(matches!(
            client.snapshot().await.unwrap().instances[0].lifecycle,
            ModelInstanceLifecycle::Stopping {
                reason: ModelReleaseReason::Replacement,
                ..
            }
        ));

        // Switching back to model-a cancels queued model-b and restores Ready(model-a).
        let mut invalidations = client.subscribe();
        let granted = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("re-acquiring draining resident succeeds immediately");
        assert!(matches!(granted, ResidencyGrant::Ready(instance) if instance.id == a_id));
        assert_explicit_stop(b.await.expect("queued model-b superseded"));
        assert!(
            invalidations.try_recv().is_ok(),
            "restoring Ready from draining must publish an invalidation"
        );
        assert!(matches!(
            client.snapshot().await.unwrap().instances[0].lifecycle,
            ModelInstanceLifecycle::Ready { .. }
        ));

        drop(lease);
        tokio::task::yield_now().await;
        assert!(loads.try_recv().is_err(), "model-b must not start after lease drop");
        client.stop(a_id).await.expect("cleanup stop");
        actor.abort();
    }

    #[tokio::test]
    async fn stop_escalates_preempted_load_and_unload_load_unload_cycles_cleanly() {
        let (client, mut loads, _, actor) = test_residency(true);
        // Repeated load -> unload -> load -> unload across models leaves clean residency.
        for model in ["model-a", "model-b", "model-a"] {
            let ResidencyGrant::Ready(instance) = client
                .acquire(test_target(model), ResidencyAcquisition::Warm)
                .await
                .expect("warm load succeeds")
            else {
                panic!("expected ready instance");
            };
            let (loaded_id, loaded_model) = loads.recv().await.unwrap();
            assert_eq!(loaded_id, instance.id);
            assert_eq!(loaded_model, format!("hf:test/{model}/{model}.gguf"));
            client.stop(instance.id.clone()).await.expect("unload succeeds");
            let snapshot = client.snapshot().await.unwrap();
            assert!(snapshot.instances.iter().any(|entry| {
                entry.id == instance.id
                    && matches!(
                        entry.lifecycle,
                        ModelInstanceLifecycle::Stopped {
                            reason: ModelReleaseReason::UserStop
                        }
                    )
            }));
        }
        actor.abort();
    }

    #[tokio::test]
    async fn auto_drafter_flip_while_ready_keeps_instance_while_explicit_or_profile_changes_replace() {
        let (client, mut loads, _, actor) = test_residency(true);
        // Load model-a under DrafterChoice::Auto (initially drafted).
        let ResidencyGrant::Ready(initial) = client
            .acquire(
                test_auto_target("model-a", "auto-drafted", "target-v1-ctx32k"),
                ResidencyAcquisition::Warm,
            )
            .await
            .expect("initial auto load succeeds")
        else {
            panic!("expected ready instance");
        };
        let (first_id, _) = loads.recv().await.expect("first load started");
        assert_eq!(first_id, initial.id);

        // Background Refining -> Settled flips Auto drafter verdict to standalone without changing
        // target package, profile, or user DrafterChoice: inference keeps reusing the Ready instance.
        let ResidencyGrant::Lease(lease) = client
            .acquire(
                test_auto_target("model-a", "auto-standalone", "target-v1-ctx32k"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("inference reuses ready instance across background auto flip")
        else {
            panic!("expected lease");
        };
        assert_eq!(lease.instance_id(), &first_id);
        assert!(loads.try_recv().is_err(), "background auto flip must not trigger Replacement");
        drop(lease);
        tokio::task::yield_now().await;

        // Explicit user DrafterChoice change (stable_auto_key = None) triggers Replacement immediately.
        let ResidencyGrant::Lease(explicit_lease) = client
            .acquire(
                test_target_with_key("model-a", "auto-standalone"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("explicit drafter choice replaces ready instance")
        else {
            panic!("expected lease");
        };
        let (second_id, _) = loads.recv().await.expect("replacement load started");
        assert_ne!(second_id, first_id);
        assert_eq!(explicit_lease.instance_id(), &second_id);
        drop(explicit_lease);
        tokio::task::yield_now().await;

        // Reload as Auto, then verify a context/profile change (different stable_auto_key) replaces.
        let ResidencyGrant::Ready(auto_ready) = client
            .acquire(
                test_auto_target("model-a", "auto-drafted", "target-v1-ctx32k"),
                ResidencyAcquisition::Warm,
            )
            .await
            .expect("switch back to auto replaces explicit standalone")
        else {
            panic!("expected ready instance");
        };
        let (third_id, _) = loads.recv().await.expect("third load started");
        assert_eq!(third_id, auto_ready.id);

        let ResidencyGrant::Lease(profile_lease) = client
            .acquire(
                test_auto_target("model-a", "auto-drafted-ctx64k", "target-v1-ctx64k"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("profile change triggers Replacement")
        else {
            panic!("expected lease");
        };
        let (fourth_id, _) = loads.recv().await.expect("fourth load started");
        assert_ne!(fourth_id, third_id);
        assert_eq!(profile_lease.instance_id(), &fourth_id);
        drop(profile_lease);
        client.stop(fourth_id).await.expect("cleanup stop");
        actor.abort();
    }

    #[tokio::test]
    async fn load_configuration_updated_after_pending_settle_avoids_replacement_and_respects_explicit_choice() {
        let (client, mut loads, _, actor) = test_residency(false);
        let warm = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_auto_target("model-a", "pending-drafted", "target-v1-ctx32k"),
                        ResidencyAcquisition::Warm,
                    )
                    .await
            }
        });
        let (instance_id, _) = loads.recv().await.expect("cold load started");

        // Mid-load standing measurements settle: Auto flips from pending-drafted to measured-plain.
        client
            .notifier()
            .send(ResidencyNotification::LoadConfigurationUpdated {
                instance_id: instance_id.clone(),
                configuration: Box::new(test_configuration("model-a")),
                configuration_key: "measured-plain".to_owned(),
                stable_auto_key: Some("target-v1-ctx32k".to_owned()),
            });

        // Finish loading the refreshed standalone configuration.
        let worker = Arc::new(TestResidencyWorker::default());
        client.load_completion().finish(
            instance_id.clone(),
            Ok(PreparedResidency {
                package_ids: vec![ModelPackageId("pkg-model-a".to_owned())],
                file_hold: None,
                allocation: allocation(1),
                device: test_device(),
                devices: Vec::new(),
                mesh: None,
                worker,
                resident: "model-a".to_owned(),
            }),
        );
        let ResidencyGrant::Ready(ready) = warm.await.unwrap().expect("warm load ready") else {
            panic!("expected ready instance");
        };
        assert_eq!(ready.id, instance_id);

        // First inference request with measured-plain reuses instance_id with zero Replacement.
        let ResidencyGrant::Lease(lease) = client
            .acquire(
                test_auto_target("model-a", "measured-plain", "target-v1-ctx32k"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("first inference reuses settled instance")
        else {
            panic!("expected lease");
        };
        assert_eq!(lease.instance_id(), &instance_id);
        assert!(loads.try_recv().is_err());
        drop(lease);
        tokio::task::yield_now().await;

        // Explicit DrafterChoice::None also matching measured-plain reuses without reloading.
        let ResidencyGrant::Lease(plain_lease) = client
            .acquire(
                test_target_with_key("model-a", "measured-plain"),
                ResidencyAcquisition::Inference { progress: None },
            )
            .await
            .expect("explicit none matching loaded plain bundle reuses")
        else {
            panic!("expected lease");
        };
        assert_eq!(plain_lease.instance_id(), &instance_id);
        assert!(loads.try_recv().is_err());
        drop(plain_lease);
        tokio::task::yield_now().await;

        // Explicit DrafterChoice::Reference requesting a drafter replaces the plain instance.
        let explicit = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(
                        test_target_with_key("model-a", "explicit-drafted"),
                        ResidencyAcquisition::Inference { progress: None },
                    )
                    .await
            }
        });
        let (replacement_id, _) = loads.recv().await.expect("explicit drafter triggers Replacement");
        assert_ne!(replacement_id, instance_id);
        client.stop(replacement_id).await.expect("cleanup stop");
        let _ = explicit.await;
        actor.abort();
    }

    #[tokio::test]
    async fn active_model_tracks_loading_ready_and_queued_replacement() {
        let (client, mut loads, _, actor) = test_residency(false);

        // Vacant -> None.
        assert_eq!(client.active_model().await.unwrap(), None);

        // Loading model-a -> Some(model-a).
        let target_a = test_target("model-a");
        let target_b = test_target("model-b");
        let model_a = target_a.model_id.clone();
        let model_b = target_b.model_id.clone();
        let load_a = tokio::spawn({
            let client = client.clone();
            let target_a = target_a.clone();
            async move { client.acquire(target_a, ResidencyAcquisition::Warm).await }
        });
        let (instance_a, _) = loads.recv().await.expect("model-a load started");
        assert_eq!(client.active_model().await.unwrap(), Some(model_a.clone()));

        // Ready model-a -> Some(model-a).
        let worker_a = Arc::new(TestResidencyWorker::default());
        client.load_completion().finish(
            instance_a.clone(),
            Ok(PreparedResidency {
                package_ids: vec![ModelPackageId("pkg-model-a".to_owned())],
                file_hold: None,
                allocation: allocation(1),
                device: test_device(),
                devices: Vec::new(),
                mesh: None,
                worker: worker_a,
                resident: "model-a".to_owned(),
            }),
        );
        let _ = load_a.await.unwrap().expect("model-a ready");
        assert_eq!(client.active_model().await.unwrap(), Some(model_a.clone()));

        // Hold a lease on model-a and queue replacement for model-b -> active_model switches to incoming model-b.
        let ResidencyGrant::Lease(lease_a) = client
            .acquire(target_a, ResidencyAcquisition::Inference { progress: None })
            .await
            .expect("lease model-a")
        else {
            panic!("expected lease");
        };
        let load_b = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(target_b, ResidencyAcquisition::Warm).await }
        });
        // Give the actor a turn to enqueue model-b while model-a is still leased.
        tokio::task::yield_now().await;
        assert_eq!(client.active_model().await.unwrap(), Some(model_b.clone()));

        // Drop lease -> model-a releases and model-b starts loading -> active_model remains model-b.
        drop(lease_a);
        let (instance_b, _) = loads.recv().await.expect("model-b load started");
        assert_eq!(client.active_model().await.unwrap(), Some(model_b.clone()));

        client.stop(instance_b).await.expect("cleanup stop");
        let _ = load_b.await;
        actor.abort();
    }

    fn test_prepared(model: &str) -> PreparedResidency<String> {
        PreparedResidency {
            package_ids: vec![ModelPackageId(format!("pkg-{model}"))],
            file_hold: None,
            allocation: allocation(1),
            device: test_device(),
            devices: Vec::new(),
            mesh: None,
            worker: Arc::new(TestResidencyWorker::default()),
            resident: model.to_owned(),
        }
    }

    /// Issue #571 regression: 1 transient `device_lost` allows one recovery
    /// attempt, while 2 consecutive `device_lost` failures trip the circuit
    /// breaker so subsequent inference requests fail immediately (`retryable:
    /// false`) without spawning any worker.
    #[tokio::test]
    async fn consecutive_device_lost_trips_circuit_breaker_and_stops_spawning_workers() {
        let (client, mut loads, _, actor) = test_residency(false);
        let inference = || ResidencyAcquisition::Inference { progress: None };

        // 1st inference load fails with device_lost -> retryable: true (1 transient allowed).
        let first = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (first_id, _) = loads.recv().await.expect("first worker spawned");
        client.load_completion().finish(
            first_id,
            Err(ModelOperationFailure::new("device_lost", "vkGetQueryPoolResults: device lost", true)),
        );
        let err = first.await.unwrap().err().expect("first load fails");
        assert!(
            matches!(
                err,
                InventoryError::ModelOperation {
                    ref code,
                    retryable: true,
                    ..
                } if code == "device_lost"
            ),
            "first transient device_lost must remain retryable: {err:?}"
        );

        // 2nd inference load is allowed as a single recovery attempt; failing again trips the breaker.
        let second = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (second_id, _) = loads.recv().await.expect("second recovery worker spawned");
        client.load_completion().finish(
            second_id,
            Err(ModelOperationFailure::new("device_lost", "vkWaitSemaphores: device lost", true)),
        );
        let err = second.await.unwrap().err().expect("second load fails");
        assert!(
            matches!(
                err,
                InventoryError::ModelOperation {
                    ref code,
                    retryable: false,
                    ..
                } if code == "device_lost"
            ),
            "second consecutive device_lost must trip the breaker as non-retryable: {err:?}"
        );

        // 3rd inference request must fail immediately (0ms) without spawning a worker.
        let third = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            client.acquire(test_target("model-a"), inference()),
        )
        .await
        .expect("tripped circuit breaker must fail immediately without entering Loading");
        let err = third.err().expect("third request rejected by tripped breaker");
        assert!(
            matches!(
                err,
                InventoryError::ModelOperation {
                    ref code,
                    retryable: false,
                    ..
                } if code == "device_lost"
            ),
            "tripped breaker must return non-retryable device_lost: {err:?}"
        );
        assert!(
            loads.try_recv().is_err(),
            "tripped breaker must never spawn another worker for automatic inference"
        );

        actor.abort();
    }

    /// Issue #571 regression: `Unloaded(DeviceLost)` followed by
    /// `LoadFailed(DeviceLost)` trips the breaker; an explicit manual load
    /// (`ResidencyAcquisition::Warm`) resets the breaker and recovers.
    #[tokio::test]
    async fn device_lost_breaker_covers_unloaded_then_load_failed_and_resets_on_explicit_load() {
        let (client, mut loads, _, actor) = test_residency(false);
        let inference = || ResidencyAcquisition::Inference { progress: None };

        // Bring instance 1 to Ready.
        let load1 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (id1, _) = loads.recv().await.expect("worker 1 spawned");
        client.load_completion().finish(id1.clone(), Ok(test_prepared("model-a")));
        let ResidencyGrant::Lease(lease1) = load1.await.unwrap().expect("worker 1 ready") else {
            panic!("expected lease");
        };
        drop(lease1);

        // Resident worker fails with Unloaded(DeviceLost) -> consecutive = 1.
        client.notifier().send(ResidencyNotification::WorkerFailed {
            instance_id: id1,
            failure: ModelOperationFailure::new("device_lost", "engine unloaded: device lost", true),
        });

        // Next inference request triggers automatic reload -> LoadFailed(DeviceLost) -> consecutive = 2 (tripped!).
        let load2 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (id2, _) = loads.recv().await.expect("recovery worker 2 spawned");
        client.load_completion().finish(
            id2,
            Err(ModelOperationFailure::new("device_lost", "load failed: device lost", true)),
        );
        let err = load2.await.unwrap().err().expect("load 2 fails");
        assert!(matches!(
            err,
            InventoryError::ModelOperation {
                ref code,
                retryable: false,
                ..
            } if code == "device_lost"
        ));

        // Automatic inference fails immediately with 0 worker spawns.
        let rejected = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            client.acquire(test_target("model-a"), inference()),
        )
        .await
        .expect("tripped breaker rejects immediately");
        assert!(matches!(
            rejected,
            Err(InventoryError::ModelOperation {
                ref code,
                retryable: false,
                ..
            }) if code == "device_lost"
        ));
        assert!(loads.try_recv().is_err(), "no worker spawned while tripped");

        // Explicit manual load (Warm) resets the breaker and loads cleanly.
        let explicit = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), ResidencyAcquisition::Warm).await }
        });
        let (id3, _) = loads.recv().await.expect("explicit load spawns worker 3");
        client.load_completion().finish(id3.clone(), Ok(test_prepared("model-a")));
        let ResidencyGrant::Ready(ready) = explicit.await.unwrap().expect("explicit load recovers") else {
            panic!("expected ready");
        };
        assert_eq!(ready.id, id3);

        // Inference works again on the recovered instance.
        let ResidencyGrant::Lease(lease3) = client
            .acquire(test_target("model-a"), inference())
            .await
            .expect("inference succeeds after explicit recovery")
        else {
            panic!("expected lease");
        };
        assert_eq!(lease3.instance_id(), &id3);
        drop(lease3);
        client.stop(id3).await.expect("cleanup stop");
        actor.abort();
    }

    /// Issue #571 regression: an instance that crashes immediately after
    /// becoming Ready does NOT reset the consecutive `device_lost` counter
    /// (even if its lease drops first), whereas an instance that stays healthy
    /// past the stability window DOES reset the counter.
    #[tokio::test(start_paused = true)]
    async fn device_lost_breaker_resets_after_healthy_window_but_not_immediate_crash() {
        let (client, mut loads, _, actor) = test_residency(false);
        let inference = || ResidencyAcquisition::Inference { progress: None };

        // 1st failure: LoadFailed(device_lost) -> consecutive = 1.
        let load1 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (id1, _) = loads.recv().await.expect("worker 1 spawned");
        client.load_completion().finish(
            id1,
            Err(ModelOperationFailure::new("device_lost", "first loss", true)),
        );
        let _ = load1.await.unwrap().err().expect("load 1 fails");

        // 2nd worker reaches Ready, hands out a lease that drops immediately, then crashes within 1s.
        let load2 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (id2, _) = loads.recv().await.expect("worker 2 spawned");
        client.load_completion().finish(id2.clone(), Ok(test_prepared("model-a")));
        let ResidencyGrant::Lease(lease2) = load2.await.unwrap().expect("worker 2 ready") else {
            panic!("expected lease");
        };
        tokio::time::advance(std::time::Duration::from_secs(1)).await;
        // Drop lease BEFORE WorkerFailed arrives (simulating the request error racing ahead of supervisor).
        drop(lease2);
        client.snapshot().await.unwrap();
        client.notifier().send(ResidencyNotification::WorkerFailed {
            instance_id: id2,
            failure: ModelOperationFailure::new("device_lost", "immediate post-ready loss", true),
        });
        client.snapshot().await.unwrap();

        // Must be tripped now: immediate rejection with 0 spawns.
        let rejected = tokio::time::timeout(
            std::time::Duration::from_millis(100),
            client.acquire(test_target("model-a"), inference()),
        )
        .await
        .expect("immediate crash after ready must trip breaker");
        assert!(matches!(
            rejected,
            Err(InventoryError::ModelOperation {
                ref code,
                retryable: false,
                ..
            }) if code == "device_lost"
        ));
        assert!(loads.try_recv().is_err());

        // Explicit Warm load resets breaker and brings worker 3 Ready.
        let load3 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), ResidencyAcquisition::Warm).await }
        });
        let (id3, _) = loads.recv().await.expect("worker 3 spawned");
        client.load_completion().finish(id3.clone(), Ok(test_prepared("model-a")));
        let _ = load3.await.unwrap().expect("worker 3 ready");

        // Advance past the healthy stability window, then hit a fresh transient device_lost.
        tokio::time::advance(std::time::Duration::from_secs(31)).await;
        client.notifier().send(ResidencyNotification::WorkerFailed {
            instance_id: id3,
            failure: ModelOperationFailure::new("device_lost", "later transient loss", true),
        });
        client.snapshot().await.unwrap();

        // Because worker 3 ran healthy past the window, consecutive reset to 0 -> now 1 (NOT tripped).
        let load4 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (id4, _) = loads.recv().await.expect("recovery worker 4 allowed after healthy reset");
        client.load_completion().finish(id4.clone(), Ok(test_prepared("model-a")));
        let ResidencyGrant::Lease(lease4) = load4.await.unwrap().expect("worker 4 ready") else {
            panic!("expected lease");
        };
        drop(lease4);
        client.stop(id4).await.expect("cleanup stop");
        actor.abort();
    }

    /// Issue #571 regression: queued inference waiters behind a failing load
    /// are immediately rejected without spawning another worker when the
    /// breaker trips.
    #[tokio::test]
    async fn device_lost_breaker_fails_queued_inference_waiters_when_tripped() {
        let (client, mut loads, _, actor) = test_residency(false);
        let inference = || ResidencyAcquisition::Inference { progress: None };

        // 1st failure: consecutive = 1.
        let load1 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (id1, _) = loads.recv().await.expect("worker 1 spawned");
        client.load_completion().finish(
            id1,
            Err(ModelOperationFailure::new("device_lost", "first loss", true)),
        );
        let _ = load1.await.unwrap().err().expect("load 1 fails");

        // 2nd load for model-a starts, and an inference waiter for model-b queues behind it.
        let load2 = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-a"), inference()).await }
        });
        let (id2, _) = loads.recv().await.expect("worker 2 spawned");
        let queued = tokio::spawn({
            let client = client.clone();
            async move { client.acquire(test_target("model-b"), inference()).await }
        });
        client.snapshot().await.unwrap();

        // 2nd load fails with device_lost -> trips breaker -> queued model-b must fail without spawning!
        client.load_completion().finish(
            id2,
            Err(ModelOperationFailure::new("device_lost", "second loss", true)),
        );
        let err2 = load2.await.unwrap().err().expect("load 2 fails");
        assert!(matches!(
            err2,
            InventoryError::ModelOperation { ref code, retryable: false, .. } if code == "device_lost"
        ));
        let queued_err = tokio::time::timeout(std::time::Duration::from_millis(100), queued)
            .await
            .expect("queued inference waiter must fail immediately when breaker trips")
            .unwrap()
            .err()
            .expect("queued waiter fails");
        assert!(matches!(
            queued_err,
            InventoryError::ModelOperation { ref code, retryable: false, .. } if code == "device_lost"
        ));
        assert!(loads.try_recv().is_err(), "queued model-b must NOT spawn a worker");
        actor.abort();
    }

    /// Issue #696 (Bug 2B + auto-reload + RetirementFailed self-heal):
    /// 1. When a Ready worker's connection is already closed (BEFORE `WorkerFailed`
    ///    is delivered), `lease_exact()` never hands out the dead client and evicts it.
    /// 2. When `acquire()` arrives against a dead Ready worker (BEFORE `WorkerFailed`),
    ///    it NEVER hands out the dead lease, transitions out of Ready, retires the
    ///    dead worker, automatically reloads a fresh worker, and resolves with the
    ///    new live instance (zero zombie `"loaded"` / HTTP 500 loop!).
    /// 3. `snapshot()` on a dead Ready worker never reports `Ready`.
    /// 4. If `RetirementFailed` occurred while the worker was still exiting, once
    ///    `try_wait()` later proves exit, the next `acquire()` self-heals to Vacant
    ///    and loads cleanly without needing manual `magnitude models stop`.
    #[tokio::test]
    async fn dead_ready_worker_evicted_on_acquire_lease_exact_snapshot_and_reloads_cleanly() {
        let (client, mut loads, workers, actor) = test_residency(true);
        let inference = || ResidencyAcquisition::Inference { progress: None };

        // 1. Load worker 1 and mark its connection dead WITHOUT sending WorkerFailed.
        let ResidencyGrant::Lease(lease1) = client
            .acquire(test_target("model-a"), inference())
            .await
            .expect("worker 1 ready")
        else {
            panic!("expected lease");
        };
        let (id1, _) = loads.recv().await.expect("worker 1 spawned");
        assert_eq!(lease1.instance_id(), &id1);
        drop(lease1);

        let worker1 = Arc::clone(&workers.lock().unwrap()[0]);
        worker1.dead.store(true, Ordering::Release);

        // `acquire()` arriving before `WorkerFailed` must NOT hand out dead `id1`:
        // it must evict `id1`, reap it, auto-reload `id2`, and grant a lease on `id2`!
        let ResidencyGrant::Lease(lease2) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            client.acquire(test_target("model-a"), inference()),
        )
        .await
        .expect("acquire after dead ready worker must auto-reload promptly")
        .expect("auto-reload must succeed")
        else {
            panic!("expected lease");
        };
        let (id2, _) = loads.recv().await.expect("worker 2 spawned after evicting dead worker 1");
        assert_ne!(id1, id2, "dead worker 1 must be replaced by fresh worker 2");
        assert_eq!(lease2.instance_id(), &id2, "caller must receive live worker 2 lease, never dead worker 1");
        drop(lease2);

        // 2. Mark worker 2 dead WITHOUT sending WorkerFailed: `lease_exact(&id2)`
        //    must reject with NotReady and transition out of Ready immediately.
        let worker2 = Arc::clone(&workers.lock().unwrap()[1]);
        worker2.dead.store(true, Ordering::Release);
        assert!(
            matches!(client.lease(id2.clone()).await, Err(InventoryError::NotReady(_))),
            "lease_exact must never hand out a dead resident"
        );
        // After release completes, snapshot shows Failed terminal (never zombie Ready).
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        let snap = client.snapshot().await.unwrap();
        assert!(
            snap.instances.iter().all(|i| !matches!(i.lifecycle, ModelInstanceLifecycle::Ready { .. })),
            "dead worker must not remain Ready in snapshot: {:?}",
            snap.instances
        );

        // 3. Load worker 3, mark dead WITHOUT WorkerFailed, verify `snapshot()` immediately
        //    evicts it out of Ready (never reports zombie loaded).
        let ResidencyGrant::Ready(inst3) = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("worker 3 ready")
        else {
            panic!("expected warm ready");
        };
        let (id3, _) = loads.recv().await.expect("worker 3 spawned");
        assert_eq!(inst3.id, id3);
        let worker3 = Arc::clone(&workers.lock().unwrap()[2]);
        worker3.dead.store(true, Ordering::Release);
        let snap_after_death = client.snapshot().await.unwrap();
        assert!(
            snap_after_death
                .instances
                .iter()
                .all(|i| !matches!(i.lifecycle, ModelInstanceLifecycle::Ready { .. })),
            "snapshot() must immediately evict dead ready worker instead of reporting Ready: {:?}",
            snap_after_death.instances
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        // 4. RetirementFailed self-heals once the OS finishes reaping the worker.
        let ResidencyGrant::Ready(inst4) = client
            .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
            .await
            .expect("worker 4 ready")
        else {
            panic!("expected warm ready");
        };
        let (id4, _) = loads.recv().await.expect("worker 4 spawned");
        assert_eq!(inst4.id, id4);
        let worker4 = Arc::clone(&workers.lock().unwrap()[3]);
        worker4.fail_retirement.store(true, Ordering::Release);
        worker4.dead.store(true, Ordering::Release);
        // Trigger retirement failure via snapshot + wait for release_finished.
        let _ = client.snapshot().await.unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        // While worker4 is STILL unproven (retired == false), acquire must still refuse.
        assert!(matches!(
            client.acquire(test_target("model-a"), inference()).await,
            Err(InventoryError::ModelOperation { code, .. }) if code == "worker_retirement_failed"
        ));
        // Now the OS finishes reaping worker4 (`retired = true`): next acquire self-heals!
        worker4.retired.store(true, Ordering::Release);
        let ResidencyGrant::Lease(lease5) = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            client.acquire(test_target("model-a"), inference()),
        )
        .await
        .expect("self-heal acquire after worker finally exits")
        .expect("must reload cleanly once worker retirement is proven")
        else {
            panic!("expected lease");
        };
        let (id5, _) = loads.recv().await.expect("worker 5 spawned after self-heal");
        assert_eq!(lease5.instance_id(), &id5);
        drop(lease5);
        client.stop(id5).await.unwrap();
        actor.abort();
    }

    #[tokio::test]
    async fn shutdown_gracefully_unloads_ready_worker_and_rejects_new_acquisitions() {
        let (client, mut loads, workers, actor) = test_residency(true);
        let inference = || ResidencyAcquisition::Inference { progress: None };

        let ResidencyGrant::Lease(lease) = client
            .acquire(test_target("model-a"), inference())
            .await
            .expect("ready lease")
        else {
            panic!("expected lease");
        };
        let _ = loads.recv().await.expect("worker spawned");
        let worker = Arc::clone(&workers.lock().unwrap()[0]);

        // Even with an active lease held, graceful service shutdown must request worker.shutdown()
        // (not instant terminate/SIGKILL) and prove the worker retired before returning.
        client.shutdown().await.expect("graceful shutdown");
        assert_eq!(worker.shutdown.load(Ordering::Acquire), 1);
        assert_eq!(worker.interrupted.load(Ordering::Acquire), 0);
        assert!(worker.retired.load(Ordering::Acquire));

        // New acquisitions after shutdown starts are rejected immediately.
        assert!(client.acquire(test_target("model-a"), inference()).await.is_err());

        drop(lease);
        actor.abort();
    }

    #[tokio::test]
    async fn shutdown_cancels_in_flight_warm_load_and_retires_worker() {
        let (client, mut loads, _workers, actor) = test_residency(false);

        let warm_handle = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .acquire(test_target("model-a"), ResidencyAcquisition::Warm)
                    .await
            }
        });
        let (instance_id, _) = loads.recv().await.expect("loading instance started");
        let worker = Arc::new(TestResidencyWorker::default());
        client.notifier().send(ResidencyNotification::LoadWorkerStarted {
            instance_id,
            worker: Arc::clone(&worker) as Arc<dyn ResidencyWorker>,
        });
        // Wait for the actor to process LoadWorkerStarted before cancelling.
        let _ = client.snapshot().await.expect("snapshot");

        // Dropping the HTTP caller's ensure_resident future cancels its waiter before
        // runtime.shutdown() runs; residency shutdown must still cancel the in-flight
        // warm load and retire its worker promptly.
        warm_handle.abort();
        let _ = warm_handle.await;

        tokio::time::timeout(std::time::Duration::from_secs(2), client.shutdown())
            .await
            .expect("mid-load residency shutdown must complete promptly")
            .expect("residency shutdown succeeds");
        assert!(worker.interrupted.load(Ordering::Acquire) >= 1);
        assert!(worker.retired.load(Ordering::Acquire));

        actor.abort();
    }

    struct ReleaseStart {
        interrupt_immediately: bool,
        interrupt_rx: tokio::sync::watch::Receiver<bool>,
    }

    #[derive(Clone)]
    struct DeferredReleaseDriver {
        client: ResidencyClient<TestResident>,
        next_instance_id: Arc<AtomicU64>,
        loads: tokio::sync::mpsc::UnboundedSender<(ModelInstanceId, String)>,
        releases: tokio::sync::mpsc::UnboundedSender<ReleaseStart>,
    }

    impl ModelResidencyDriver for DeferredReleaseDriver {
        type Resident = TestResident;

        fn client(&self) -> &ResidencyClient<TestResident> {
            &self.client
        }

        fn next_instance_id(&self) -> ModelInstanceId {
            ModelInstanceId(format!(
                "deferred-instance-{}",
                self.next_instance_id.fetch_add(1, Ordering::Relaxed)
            ))
        }

        fn start_model_load(
            &self,
            instance_id: ModelInstanceId,
            target: ResolvedResidencyTarget,
            sequence: LoadSequence,
        ) -> Result<tokio::task::JoinHandle<()>, InventoryError> {
            self.loads
                .send((instance_id, target.model_id.to_string()))
                .expect("load channel open");
            Ok(tokio::spawn(async move {
                let _sequence = sequence;
                std::future::pending::<()>().await
            }))
        }

        fn start_worker_release(
            &self,
            _instance_id: ModelInstanceId,
            worker: Arc<dyn ResidencyWorker>,
            interrupt_immediately: bool,
        ) -> ReleaseControl {
            let (interrupt, interrupt_rx) = tokio::sync::watch::channel(interrupt_immediately);
            let _ = self.releases.send(ReleaseStart {
                interrupt_immediately,
                interrupt_rx,
            });
            ReleaseControl { interrupt, worker }
        }

        fn supervise_worker(
            &self,
            _instance_id: ModelInstanceId,
            _worker: Arc<dyn ResidencyWorker>,
            _resident: TestResident,
        ) {
        }

        fn idle_timeout(&self) -> Option<std::time::Duration> {
            None
        }

        fn demand_ended(&self) {}

        fn resident_idle(&self, _resident: Option<(&ModelInstanceId, &TestResident)>) {}

        fn resident_leased(&self) {}
    }

    struct DropFlag(Arc<std::sync::atomic::AtomicBool>);

    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    type DeferredResidencyHandle = (
        ResidencyClient<TestResident>,
        tokio::sync::mpsc::UnboundedReceiver<(ModelInstanceId, String)>,
        tokio::sync::mpsc::UnboundedReceiver<ReleaseStart>,
        tokio::task::JoinHandle<()>,
    );

    fn deferred_residency() -> DeferredResidencyHandle {
        let (client, inbox) = ResidencyClient::channel();
        let (loads_tx, loads_rx) = tokio::sync::mpsc::unbounded_channel();
        let (releases_tx, releases_rx) = tokio::sync::mpsc::unbounded_channel();
        let driver = DeferredReleaseDriver {
            client: client.clone(),
            next_instance_id: Arc::new(AtomicU64::new(1)),
            loads: loads_tx,
            releases: releases_tx,
        };
        let actor = tokio::spawn(ModelResidency::new(driver).run(inbox));
        (client, loads_rx, releases_rx, actor)
    }

    async fn load_ready_with_hold(
        client: &ResidencyClient<TestResident>,
        loads: &mut tokio::sync::mpsc::UnboundedReceiver<(ModelInstanceId, String)>,
        model: &str,
        package_id: &str,
        file_hold: Option<Arc<dyn Send + Sync>>,
    ) -> (ModelInstanceId, Arc<TestResidencyWorker>) {
        let warm = tokio::spawn({
            let client = client.clone();
            let target = test_target(model);
            async move { client.acquire(target, ResidencyAcquisition::Warm).await }
        });
        let (instance_id, _) = loads.recv().await.expect("load started");
        let worker = Arc::new(TestResidencyWorker::default());
        client.load_completion().finish(
            instance_id.clone(),
            Ok(PreparedResidency {
                package_ids: vec![ModelPackageId(package_id.to_owned())],
                file_hold,
                allocation: allocation(1),
                device: test_device(),
                devices: Vec::new(),
                mesh: None,
                worker: Arc::clone(&worker) as Arc<dyn ResidencyWorker>,
                resident: model.to_owned(),
            }),
        );
        warm.await.unwrap().expect("warm ready");
        (instance_id, worker)
    }

    #[tokio::test]
    async fn release_packages_stop_during_stopping_waits_for_retirement_and_drops_file_hold_before_reply()
    {
        let (client, mut loads, mut releases, actor) = deferred_residency();
        let hold_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold: Arc<dyn Send + Sync> = Arc::new(DropFlag(Arc::clone(&hold_dropped)));
        let (instance_id, worker) =
            load_ready_with_hold(&client, &mut loads, "model-a", "pkg-a", Some(hold)).await;

        // Begin a graceful idle-release -> Releasing(Stopping), worker not yet retired.
        client.notifier().send(ResidencyNotification::ReleaseRequested {
            instance_id: instance_id.clone(),
            reason: ModelReleaseReason::IdleTimeout,
        });
        let started = releases.recv().await.expect("release started");
        assert!(!started.interrupt_immediately);
        assert!(
            !hold_dropped.load(Ordering::Acquire),
            "file_hold must stay alive while worker is still stopping"
        );

        // release_packages(Stop) must escalate (interrupt) and wait until retirement is verified.
        let release_pkg = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .release_packages(vec![ModelPackageId("pkg-a".to_owned())], LoadedPackages::Stop)
                    .await
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        assert!(
            !release_pkg.is_finished(),
            "release_packages(Stop) must not return Ok(()) while worker is still Stopping"
        );
        assert!(
            *started.interrupt_rx.borrow(),
            "release_packages(Stop) during Stopping must interrupt the release"
        );
        assert!(
            !hold_dropped.load(Ordering::Acquire),
            "file_hold must remain held until worker retirement is verified"
        );

        // Retire worker and send ReleaseFinished: file_hold MUST already be dropped when Ok(()) arrives.
        worker.retired.store(true, Ordering::Release);
        client.notifier().send(ResidencyNotification::ReleaseFinished {
            instance_id,
            result: Ok(()),
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), release_pkg)
            .await
            .expect("release_packages timed out after retirement")
            .expect("join")
            .expect("release_packages succeeded");
        assert!(
            hold_dropped.load(Ordering::Acquire),
            "file_hold must be dropped deterministically before release_packages replies Ok(())"
        );
        actor.abort();
    }

    #[tokio::test]
    async fn release_packages_stop_during_draining_escalates_and_waits_for_retirement() {
        let (client, mut loads, mut releases, actor) = deferred_residency();
        let hold_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold: Arc<dyn Send + Sync> = Arc::new(DropFlag(Arc::clone(&hold_dropped)));
        let (instance_id, worker) =
            load_ready_with_hold(&client, &mut loads, "model-a", "pkg-a", Some(hold)).await;
        let lease = client.lease(instance_id.clone()).await.expect("lease");

        // Trigger Draining while lease is held.
        client.notifier().send(ResidencyNotification::ReleaseRequested {
            instance_id: instance_id.clone(),
            reason: ModelReleaseReason::MemoryPressure,
        });
        let _ = client.snapshot().await.unwrap();
        assert!(releases.try_recv().is_err(), "Draining must not start worker release yet");

        // release_packages(Stop) escalates Draining -> Stopping immediately and waits for retirement.
        let release_pkg = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .release_packages(vec![ModelPackageId("pkg-a".to_owned())], LoadedPackages::Stop)
                    .await
            }
        });
        let started = tokio::time::timeout(std::time::Duration::from_secs(2), releases.recv())
            .await
            .expect("Draining did not escalate to Stopping")
            .expect("release started");
        assert!(started.interrupt_immediately);
        assert!(!release_pkg.is_finished());
        assert!(!hold_dropped.load(Ordering::Acquire));

        worker.retired.store(true, Ordering::Release);
        client.notifier().send(ResidencyNotification::ReleaseFinished {
            instance_id,
            result: Ok(()),
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), release_pkg)
            .await
            .expect("release_packages timed out")
            .expect("join")
            .expect("release_packages ok");
        assert!(hold_dropped.load(Ordering::Acquire));
        drop(lease);
        actor.abort();
    }

    #[tokio::test]
    async fn release_packages_keep_during_draining_returns_loaded_without_escalating() {
        let (client, mut loads, mut releases, actor) = deferred_residency();
        let (instance_id, _worker) =
            load_ready_with_hold(&client, &mut loads, "model-a", "pkg-a", None).await;
        let lease = client.lease(instance_id.clone()).await.expect("lease");

        client.notifier().send(ResidencyNotification::ReleaseRequested {
            instance_id: instance_id.clone(),
            reason: ModelReleaseReason::MemoryPressure,
        });
        let _ = client.snapshot().await.unwrap();

        let err = client
            .release_packages(vec![ModelPackageId("pkg-a".to_owned())], LoadedPackages::Keep)
            .await
            .expect_err("Keep during Draining must report Loaded");
        assert!(matches!(err, InventoryError::Loaded(ref id) if id == "pkg-a"));
        assert!(
            releases.try_recv().is_err(),
            "Keep during Draining must not escalate to Stopping"
        );
        drop(lease);
        actor.abort();
    }

    #[tokio::test]
    async fn release_packages_keep_during_stopping_waits_passively_without_escalating() {
        let (client, mut loads, mut releases, actor) = deferred_residency();
        let hold_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold: Arc<dyn Send + Sync> = Arc::new(DropFlag(Arc::clone(&hold_dropped)));
        let (instance_id, worker) =
            load_ready_with_hold(&client, &mut loads, "model-a", "pkg-a", Some(hold)).await;

        client.notifier().send(ResidencyNotification::ReleaseRequested {
            instance_id: instance_id.clone(),
            reason: ModelReleaseReason::IdleTimeout,
        });
        let started = releases.recv().await.expect("release started");
        assert!(!started.interrupt_immediately);

        let release_pkg = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .release_packages(vec![ModelPackageId("pkg-a".to_owned())], LoadedPackages::Keep)
                    .await
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        assert!(
            !release_pkg.is_finished(),
            "Keep during Stopping must wait passively until worker retires"
        );
        assert!(
            !*started.interrupt_rx.borrow(),
            "Keep during Stopping must NOT escalate or interrupt graceful unload"
        );

        worker.retired.store(true, Ordering::Release);
        client.notifier().send(ResidencyNotification::ReleaseFinished {
            instance_id,
            result: Ok(()),
        });
        tokio::time::timeout(std::time::Duration::from_secs(2), release_pkg)
            .await
            .expect("passive Keep wait timed out")
            .expect("join")
            .expect("passive Keep wait ok");
        assert!(hold_dropped.load(Ordering::Acquire));
        let snapshot = client.snapshot().await.unwrap();
        assert!(matches!(
            snapshot.instances.last().map(|i| &i.lifecycle),
            Some(ModelInstanceLifecycle::Stopped {
                reason: ModelReleaseReason::IdleTimeout
            })
        ));
        actor.abort();
    }

    #[tokio::test]
    async fn release_packages_during_stopping_propagates_retirement_failure() {
        let (client, mut loads, mut releases, actor) = deferred_residency();
        let hold_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold: Arc<dyn Send + Sync> = Arc::new(DropFlag(Arc::clone(&hold_dropped)));
        let (instance_id, _worker) =
            load_ready_with_hold(&client, &mut loads, "model-a", "pkg-a", Some(hold)).await;

        client.notifier().send(ResidencyNotification::ReleaseRequested {
            instance_id: instance_id.clone(),
            reason: ModelReleaseReason::IdleTimeout,
        });
        let _started = releases.recv().await.expect("release started");

        let release_pkg = tokio::spawn({
            let client = client.clone();
            async move {
                client
                    .release_packages(vec![ModelPackageId("pkg-a".to_owned())], LoadedPackages::Keep)
                    .await
            }
        });
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        // Worker is NOT marked retired -> verify_worker_retirement fails -> RetirementFailed.
        client.notifier().send(ResidencyNotification::ReleaseFinished {
            instance_id,
            result: Ok(()),
        });
        let err = tokio::time::timeout(std::time::Duration::from_secs(2), release_pkg)
            .await
            .expect("release_packages timed out on retirement failure")
            .expect("join")
            .expect_err("must propagate worker_retirement_failed");
        assert!(matches!(
            err,
            InventoryError::ModelOperation { ref code, .. } if code == "worker_retirement_failed"
        ));
        assert!(
            !hold_dropped.load(Ordering::Acquire),
            "file_hold must remain held while worker retirement is unproven"
        );
        actor.abort();
    }

    #[tokio::test]
    async fn release_packages_for_unrelated_package_does_not_block_on_releasing_instance() {
        let (client, mut loads, mut releases, actor) = deferred_residency();
        let (instance_id, _worker) =
            load_ready_with_hold(&client, &mut loads, "model-a", "pkg-a", None).await;

        client.notifier().send(ResidencyNotification::ReleaseRequested {
            instance_id,
            reason: ModelReleaseReason::IdleTimeout,
        });
        let _started = releases.recv().await.expect("release started");

        // Unrelated package B returns Ok(()) immediately even though model A is stuck in Stopping.
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            client.release_packages(
                vec![ModelPackageId("pkg-unrelated".to_owned())],
                LoadedPackages::Stop,
            ),
        )
        .await
        .expect("unrelated package must not block on releasing model-a")
        .expect("unrelated package release ok");
        actor.abort();
    }

    /// Issue #807: When `release_worker_process` times out after `POST_KILL_REAP`
    /// and leaves `ReleaseOperation::RetirementFailed`, `ModelResidency::run`
    /// must autonomously poll `reconcile_retirement_failure()` every
    /// `worker::RETIREMENT_RETRY` with zero incoming commands, transitioning
    /// from `Stopping` (`RetirementFailed`) to `Vacant`, releasing `file_hold`
    /// and the worker (`DeviceHold`), calling `demand_ended()`, and broadcasting
    /// a `ModelInstancesInvalidation` with a terminal `Failed` instance as soon
    /// as `try_wait()` begins returning `Ok(Some(_))`.
    #[tokio::test(start_paused = true)]
    async fn retirement_failed_polls_autonomously_and_recovers_without_incoming_commands() {
        let (client, inbox) = ResidencyClient::channel();
        let (loads_tx, mut loads) = tokio::sync::mpsc::unbounded_channel();
        let demand_ends = Arc::new(AtomicUsize::new(0));
        let driver = TestResidencyDriver {
            client: client.clone(),
            next_instance_id: Arc::new(AtomicU64::new(1)),
            loads: loads_tx,
            auto_ready: false,
            workers: Arc::default(),
            idle_timeout: Arc::new(Mutex::new(None)),
            idles: Arc::default(),
            sequences: Arc::default(),
            demand_ends: Arc::clone(&demand_ends),
        };
        let actor = tokio::spawn(ModelResidency::new(driver).run(inbox));
        let mut invalidations = client.subscribe();

        let hold_dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hold: Arc<dyn Send + Sync> = Arc::new(DropFlag(Arc::clone(&hold_dropped)));
        let (instance_id, worker) =
            load_ready_with_hold(&client, &mut loads, "model-a", "pkg-a", Some(hold)).await;
        worker.fail_retirement.store(true, Ordering::Release);

        // Fail the ready worker -> begin_failed_release -> start_worker_release -> ReleaseFinished.
        // Because `worker.retired` stays false, `verify_worker_retirement` fails and residency
        // enters `ReleaseOperation::RetirementFailed` while staying in `Stopping`.
        client.notifier().send(ResidencyNotification::WorkerFailed {
            instance_id: instance_id.clone(),
            failure: ModelOperationFailure::new(
                "worker_stalled",
                "inference worker stalled",
                true,
            ),
        });
        // Let the actor process WorkerFailed + the spawned ReleaseFinished notification.
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        // Drain invalidations emitted during load + failure transitions.
        while invalidations.try_recv().is_ok() {}
        assert!(
            !hold_dropped.load(Ordering::Acquire),
            "file_hold must stay held while worker retirement is unproven"
        );
        assert_eq!(
            demand_ends.load(Ordering::Acquire),
            0,
            "demand must remain active while in RetirementFailed"
        );

        // Advance one RETIREMENT_RETRY tick while the worker is still NOT retired:
        // must poll cleanly without transitioning or emitting an invalidation.
        tokio::time::advance(worker::RETIREMENT_RETRY).await;
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            invalidations.try_recv().is_err(),
            "must not emit terminal invalidation while worker is still unreaped"
        );
        assert!(!hold_dropped.load(Ordering::Acquire));
        assert_eq!(demand_ends.load(Ordering::Acquire), 0);

        // Now the OS finally finishes tearing down the worker (`try_wait()` -> `Ok(Some(_))`).
        // Send ZERO incoming commands to the actor — recovery must happen purely on the timer!
        worker.retired.store(true, Ordering::Release);
        tokio::time::advance(worker::RETIREMENT_RETRY).await;

        let invalidation = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            invalidations.recv(),
        )
        .await
        .expect("residency must autonomously broadcast invalidation without incoming commands")
        .expect("invalidation channel open");
        assert!(invalidation.revision > 0);
        assert!(
            hold_dropped.load(Ordering::Acquire),
            "file_hold must be dropped upon autonomous retirement recovery"
        );
        assert_eq!(
            demand_ends.load(Ordering::Acquire),
            1,
            "demand_ended() must fire once residency autonomously returns to Vacant"
        );
        assert_eq!(
            Arc::strong_count(&worker),
            1,
            "residency must drop its Arc<dyn ResidencyWorker> (and DeviceHold) upon recovery"
        );

        let snapshot = client.snapshot().await.expect("snapshot");
        assert_eq!(snapshot.revision, invalidation.revision);
        assert!(
            snapshot.instances.iter().all(|inst| !matches!(
                inst.lifecycle,
                ModelInstanceLifecycle::Stopping { .. }
            )),
            "no instance may remain stuck in Stopping: {:?}",
            snapshot.instances
        );
        assert!(
            snapshot.instances.iter().any(|inst| {
                inst.id == instance_id
                    && matches!(inst.lifecycle, ModelInstanceLifecycle::Failed { .. })
            }),
            "recovered instance must publish terminal Failed lifecycle: {:?}",
            snapshot.instances
        );
        actor.abort();
    }
}
