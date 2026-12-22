//! Resident-worker supervision (integration spec §10).
//!
//! The engine owns its memory: it reads the machine on events, answers a real shortage in order,
//! and unloads only on one that persists. The service holds no memory figure of its own and
//! samples nothing. It waits on the resident engine's connection ending, which is the one event
//! of both the worker's unload and its exit (the worker's stream ends only as its process does):
//!
//! - an engine unload for memory pressure releases the instance as `memory_pressure`. Nothing
//!   reloads, and the next load's plan decides in the room the host then has;
//! - any other end fails the instance.
//!
//! It also publishes the resident engine's census as the engine pushes each change, which the
//! instance's status shows.

use std::sync::{Arc, Mutex};

use futures_util::future::BoxFuture;
use magnitude_engine::census::AllocationCensus;
use magnitude_engine::error::{RequestError, UnloadCause};
use magnitude_engine::worker::EngineClient;
use magnitude_engine::worker::protocol::MemoryObservation;
use magnitude_service_contracts::models::{ModelInstanceId, ModelReleaseReason};

use super::{ModelOperationFailure, ResidencyNotification, ResidencyNotifier, ResidencyWorker};
use crate::memory_domains::instance_allocation;

/// How often [`MemorySupervisor`] polls OS-level worker process state alongside
/// `engine.closed()` so an exited or macOS `?E` (`P_WEXIT`) worker whose IPC
/// pipe fds have not yet closed is detected promptly.
const PROCESS_WATCH_INTERVAL: std::time::Duration = std::time::Duration::from_secs(1);

/// What the supervisor needs of a resident engine.
pub trait SupervisedEngine: Send + Sync + 'static {
    /// Why the engine stopped serving, once it stops: its own unload, or its worker's exit or
    /// loss.
    fn closed(&self) -> BoxFuture<'_, RequestError>;
    /// The engine heap's current standing and a fresh reading of its memory domains.
    fn observe(&self) -> BoxFuture<'_, Result<MemoryObservation, RequestError>>;
    /// The census once the engine pushed more than `seen` changes of it, with how many it
    /// pushed ([`EngineClient::census`]).
    fn census(&self, seen: u64) -> BoxFuture<'_, Result<(u64, AllocationCensus), RequestError>>;
    /// Close the underlying client as lost for `reason` when out-of-band
    /// process supervision observes the worker exited or entered kernel exit
    /// teardown before its IPC stream closed.
    fn close_lost(&self, _reason: String) {}
}

impl SupervisedEngine for EngineClient {
    fn closed(&self) -> BoxFuture<'_, RequestError> {
        Box::pin(EngineClient::closed(self))
    }

    fn observe(&self) -> BoxFuture<'_, Result<MemoryObservation, RequestError>> {
        Box::pin(EngineClient::observe(self))
    }

    fn census(&self, seen: u64) -> BoxFuture<'_, Result<(u64, AllocationCensus), RequestError>> {
        Box::pin(EngineClient::census(self, seen))
    }

    fn close_lost(&self, reason: String) {
        EngineClient::close_lost(self, reason);
    }
}

struct Supervised {
    instance_id: ModelInstanceId,
    worker: Arc<dyn ResidencyWorker>,
    engine: Arc<dyn SupervisedEngine>,
}

struct Inner {
    notifier: ResidencyNotifier,
    supervised: Mutex<Option<Supervised>>,
}

/// The resident-worker supervisor. Cloning shares one supervisor.
#[derive(Clone)]
pub struct MemorySupervisor {
    inner: Arc<Inner>,
}

impl MemorySupervisor {
    /// Supervise resident workers, reporting to the residency actor through `notifier`.
    pub fn new(notifier: ResidencyNotifier) -> Self {
        Self {
            inner: Arc::new(Inner {
                notifier,
                supervised: Mutex::new(None),
            }),
        }
    }

    /// Read the worker resident at the start of the observation. Its failure is the
    /// result of that reading, even if the resident changes while it is answering.
    pub async fn observe_resident(&self) -> Result<Option<MemoryObservation>, RequestError> {
        let engine = self.inner.lock().as_ref().map(|resident| Arc::clone(&resident.engine));
        match engine {
            Some(engine) => engine.observe().await.map(Some),
            None => Ok(None),
        }
    }

    /// Supervise a ready worker until its engine stops serving or another is supervised.
    pub fn supervise(
        &self,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        engine: Arc<dyn SupervisedEngine>,
        context_window_tokens: u32,
    ) {
        *self.inner.lock() = Some(Supervised {
            instance_id: instance_id.clone(),
            worker: Arc::clone(&worker),
            engine: Arc::clone(&engine),
        });
        magnitude_service_utils::owner::spawn(
            "a resident's end",
            Arc::clone(&self.inner).watch(instance_id.clone(), worker, Arc::clone(&engine)),
        );
        magnitude_service_utils::owner::spawn(
            "a resident's memory census",
            Arc::clone(&self.inner).publish_census(instance_id, engine, context_window_tokens),
        );
    }
}

impl Inner {
    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Supervised>> {
        self.supervised.lock().expect("supervisor state lock")
    }

    /// Wait for the engine of `instance_id` to stop serving (either via IPC
    /// closure or OS-level child process exit/teardown detection), and answer
    /// its end.
    async fn watch(
        self: Arc<Self>,
        instance_id: ModelInstanceId,
        worker: Arc<dyn ResidencyWorker>,
        engine: Arc<dyn SupervisedEngine>,
    ) {
        let closed = engine.closed();
        tokio::pin!(closed);
        let mut interval = tokio::time::interval(PROCESS_WATCH_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        interval.tick().await;
        let error = loop {
            tokio::select! {
                biased;
                error = &mut closed => break error,
                _ = interval.tick() => {
                    let still_supervised = self
                        .lock()
                        .as_ref()
                        .is_some_and(|supervised| supervised.instance_id == instance_id);
                    if !still_supervised {
                        return;
                    }
                    if let Some(reason) = worker.process_exiting_reason() {
                        tracing::warn!(
                            worker.pid = worker.pid(),
                            %reason,
                            "worker process exited or entered teardown while IPC remained open; closing client"
                        );
                        engine.close_lost(reason.clone());
                        break match tokio::time::timeout(
                            std::time::Duration::from_millis(50),
                            &mut closed,
                        )
                        .await
                        {
                            Ok(error) => error,
                            Err(_) => RequestError::WorkerLost { reason },
                        };
                    }
                }
            }
        };
        self.ended(&instance_id, error).await;
    }

    /// The engine of `instance_id` stopped serving with `error`: release the instance as one
    /// unloaded under memory pressure, or fail it. An instance no longer supervised is past it.
    async fn ended(&self, instance_id: &ModelInstanceId, error: RequestError) {
        let Some(supervised) = self.lock().take_if(|supervised| supervised.instance_id == *instance_id) else {
            return;
        };
        if let RequestError::ModelUnloaded {
            cause: UnloadCause::MemoryPressure,
        } = error
        {
            tracing::warn!(
                worker.pid = supervised.worker.pid(),
                "the engine unloaded its model under memory pressure"
            );
            self.notifier.send(ResidencyNotification::ReleaseRequested {
                instance_id: supervised.instance_id,
                reason: ModelReleaseReason::MemoryPressure,
            });
            return;
        }
        let code = request_failure_code(&error);
        // Report immediately without blocking on `EXIT_OBSERVATION` so residency
        // leaves `Ready` at once and never hands out a dead worker client while
        // waiting for the OS to reap the process (`release_worker_process` reaps
        // and logs the final exit status).
        let reason = match error {
            RequestError::WorkerLost { .. } => supervised.worker.loss_now(&error),
            error => error.to_string(),
        };
        self.notifier.send(ResidencyNotification::WorkerFailed {
            instance_id: supervised.instance_id,
            failure: ModelOperationFailure::new(code, format!("inference worker stopped serving: {reason}"), true),
        });
    }

    /// Publish the resident engine's census as the engine pushes each change, while it stays the
    /// supervised instance.
    async fn publish_census(
        self: Arc<Self>,
        instance_id: ModelInstanceId,
        engine: Arc<dyn SupervisedEngine>,
        context_window_tokens: u32,
    ) {
        let (mut seen, mut published) = (0, None);
        loop {
            // A closed engine is its watch's to report.
            let Ok((pushed, census)) = engine.census(seen).await else { return };
            seen = pushed;
            let current = self
                .lock()
                .as_ref()
                .is_some_and(|supervised| supervised.instance_id == instance_id);
            if !current {
                return;
            }
            let allocation = match instance_allocation(context_window_tokens, &census) {
                Ok(allocation) => allocation,
                // A census outside the contract's bounds is the engine's failure.
                Err(error) => {
                    if let Some(supervised) = self.lock().take_if(|supervised| supervised.instance_id == instance_id) {
                        self.notifier.send(ResidencyNotification::WorkerFailed {
                            instance_id: supervised.instance_id,
                            failure: ModelOperationFailure::new("worker_census_invalid", error.to_string(), false),
                        });
                    }
                    return;
                }
            };
            if published.as_ref() != Some(&allocation) {
                published = Some(allocation.clone());
                self.notifier.send(ResidencyNotification::AllocationObserved {
                    instance_id: instance_id.clone(),
                    allocation,
                });
            }
        }
    }
}

/// The residency failure code of an engine that stopped serving.
pub(super) fn request_failure_code(error: &RequestError) -> &'static str {
    match error {
        RequestError::ModelUnloaded {
            cause: UnloadCause::DeviceLost { .. },
        }
        | RequestError::DeviceLost { .. } => super::DEVICE_LOST_FAILURE_CODE,
        RequestError::ModelUnloaded { .. } => "model_unloaded",
        RequestError::WorkerLost { .. } => "worker_exited",
        _ => "worker_failed",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// An engine that never ends on its own: the tests hand its end to the supervisor.
    struct ScriptedEngine;

    impl SupervisedEngine for ScriptedEngine {
        fn closed(&self) -> BoxFuture<'_, RequestError> {
            Box::pin(std::future::pending())
        }

        fn observe(&self) -> BoxFuture<'_, Result<MemoryObservation, RequestError>> {
            Box::pin(async { Err(RequestError::Overloaded) })
        }

        fn census(&self, _: u64) -> BoxFuture<'_, Result<(u64, AllocationCensus), RequestError>> {
            Box::pin(std::future::pending())
        }
    }

    #[derive(Default)]
    struct ScriptedWorker {
        terminated: AtomicBool,
    }

    impl ResidencyWorker for ScriptedWorker {
        fn pid(&self) -> Option<u32> {
            None
        }
        fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
            #[cfg(unix)]
            use std::os::unix::process::ExitStatusExt;
            #[cfg(windows)]
            use std::os::windows::process::ExitStatusExt;
            Ok(self
                .terminated
                .load(Ordering::Acquire)
                .then(|| std::process::ExitStatus::from_raw(9)))
        }
        fn terminate(&self, _code: &str, _reason: &str) -> std::io::Result<()> {
            self.terminated.store(true, Ordering::Release);
            Ok(())
        }
        fn shutdown(&self) {}
        fn answered_shutdown(&self) -> bool {
            false
        }
        fn loss(&self, error: &dyn std::fmt::Display) -> String {
            format!("{error}; worker exited")
        }
    }

    struct Fixture {
        inner: Arc<Inner>,
        notifications: tokio::sync::mpsc::UnboundedReceiver<ResidencyNotification>,
    }

    fn fixture() -> Fixture {
        let (sender, notifications) = tokio::sync::mpsc::unbounded_channel();
        let notifier = ResidencyNotifier {
            send: Arc::new(move |notification| {
                let _ = sender.send(notification);
            }),
        };
        Fixture {
            inner: MemorySupervisor::new(notifier).inner,
            notifications,
        }
    }

    fn instance() -> ModelInstanceId {
        ModelInstanceId("instance".to_owned())
    }

    fn supervise(fixture: &Fixture) -> Arc<ScriptedWorker> {
        let worker = Arc::new(ScriptedWorker::default());
        *fixture.inner.lock() = Some(Supervised {
            instance_id: instance(),
            worker: worker.clone(),
            engine: Arc::new(ScriptedEngine),
        });
        worker
    }

    #[tokio::test]
    async fn an_observation_reports_an_absent_worker_or_its_error() {
        let fixture = fixture();
        let supervisor = MemorySupervisor { inner: fixture.inner.clone() };
        assert!(matches!(supervisor.observe_resident().await, Ok(None)));
        supervise(&fixture);
        assert!(matches!(supervisor.observe_resident().await, Err(RequestError::Overloaded)));
    }

    /// An engine unload for memory pressure releases the instance as such, without terminating
    /// its worker; nothing reloads, and the instance is supervised no more.
    #[tokio::test]
    async fn engine_unload_for_memory_pressure_releases_the_instance() {
        let mut fixture = fixture();
        let worker = supervise(&fixture);
        fixture
            .inner
            .ended(
                &instance(),
                RequestError::ModelUnloaded {
                    cause: UnloadCause::MemoryPressure,
                },
            )
            .await;
        assert!(!worker.terminated.load(Ordering::Acquire));
        assert!(matches!(
            fixture.notifications.try_recv().unwrap(),
            ResidencyNotification::ReleaseRequested {
                reason: ModelReleaseReason::MemoryPressure,
                ..
            }
        ));
        assert!(fixture.inner.lock().is_none());
        assert!(fixture.notifications.try_recv().is_err(), "nothing reloads");
    }

    /// A worker lost fails the instance, reported as its loss ([`ResidencyWorker::loss`]): its
    /// exit and what it said of it. The end of an instance no longer supervised reports nothing.
    #[tokio::test]
    async fn worker_loss_fails_the_instance_once() {
        let mut fixture = fixture();
        supervise(&fixture);
        let lost = || RequestError::WorkerLost {
            reason: "gone".to_owned(),
        };
        fixture.inner.ended(&instance(), lost()).await;
        assert!(matches!(
            fixture.notifications.try_recv().unwrap(),
            ResidencyNotification::WorkerFailed { failure, .. }
                if failure.code() == "worker_exited" && failure.message().ends_with("gone; worker exited")
        ));
        fixture.inner.ended(&instance(), lost()).await;
        assert!(fixture.notifications.try_recv().is_err());
    }

    /// Issue #696 (Bug 2A): `MemorySupervisor::ended` must emit `WorkerFailed`
    /// immediately via non-blocking `loss_now()` without awaiting blocking
    /// `loss()` / `EXIT_OBSERVATION` when the worker process has not exited yet.
    #[tokio::test]
    async fn worker_loss_notifies_immediately_without_blocking_on_exit_observation() {
        struct SlowLossWorker;
        impl ResidencyWorker for SlowLossWorker {
            fn pid(&self) -> Option<u32> {
                Some(4242)
            }
            fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
                Ok(None)
            }
            fn terminate(&self, _code: &str, _reason: &str) -> std::io::Result<()> {
                Ok(())
            }
            fn shutdown(&self) {}
            fn answered_shutdown(&self) -> bool {
                false
            }
            fn loss(&self, _error: &dyn std::fmt::Display) -> String {
                panic!("supervisor must NOT invoke blocking loss() on live supervision path");
            }
            fn loss_now(&self, error: &dyn std::fmt::Display) -> String {
                format!("{error}; immediate diagnostics")
            }
        }

        let mut fixture = fixture();
        *fixture.inner.lock() = Some(Supervised {
            instance_id: instance(),
            worker: Arc::new(SlowLossWorker),
            engine: Arc::new(ScriptedEngine),
        });
        let start = std::time::Instant::now();
        fixture
            .inner
            .ended(
                &instance(),
                RequestError::WorkerLost {
                    reason: "the worker ended".to_owned(),
                },
            )
            .await;
        assert!(
            start.elapsed() < std::time::Duration::from_millis(50),
            "WorkerFailed must be emitted immediately, took {:?}",
            start.elapsed()
        );
        assert!(matches!(
            fixture.notifications.try_recv().unwrap(),
            ResidencyNotification::WorkerFailed { failure, .. }
                if failure.code() == "worker_exited" && failure.message().contains("immediate diagnostics")
        ));
    }

    /// Issue #807 (Part B): when the worker process enters OS-level exiting
    /// state (e.g. macOS `?E` / `P_WEXIT`) while its IPC pipe remains open,
    /// `MemorySupervisor::watch` must detect it, close the `EngineClient` via
    /// `close_lost` (failing active streams), and emit `WorkerFailed`.
    #[tokio::test(start_paused = true)]
    async fn watch_detects_exiting_worker_process_closes_client_and_emits_worker_failed() {
        struct ClosableEngine {
            closed_tx: Mutex<Option<tokio::sync::oneshot::Sender<RequestError>>>,
            closed_rx: tokio::sync::Mutex<Option<tokio::sync::oneshot::Receiver<RequestError>>>,
            closed_reason: Mutex<Option<String>>,
        }
        impl ClosableEngine {
            fn new() -> Self {
                let (tx, rx) = tokio::sync::oneshot::channel();
                Self {
                    closed_tx: Mutex::new(Some(tx)),
                    closed_rx: tokio::sync::Mutex::new(Some(rx)),
                    closed_reason: Mutex::new(None),
                }
            }
        }
        impl SupervisedEngine for ClosableEngine {
            fn closed(&self) -> BoxFuture<'_, RequestError> {
                Box::pin(async move {
                    let rx = self.closed_rx.lock().await.take().expect("closed awaited once");
                    rx.await.expect("closed channel")
                })
            }
            fn observe(&self) -> BoxFuture<'_, Result<MemoryObservation, RequestError>> {
                Box::pin(async { Err(RequestError::Overloaded) })
            }
            fn census(&self, _: u64) -> BoxFuture<'_, Result<(u64, AllocationCensus), RequestError>> {
                Box::pin(std::future::pending())
            }
            fn close_lost(&self, reason: String) {
                *self.closed_reason.lock().unwrap() = Some(reason.clone());
                if let Some(tx) = self.closed_tx.lock().unwrap().take() {
                    let _ = tx.send(RequestError::WorkerLost { reason });
                }
            }
        }

        struct ExitingWorker {
            exiting: AtomicBool,
        }
        impl ResidencyWorker for ExitingWorker {
            fn pid(&self) -> Option<u32> {
                Some(9999)
            }
            fn try_wait(&self) -> std::io::Result<Option<std::process::ExitStatus>> {
                Ok(None)
            }
            fn terminate(&self, _code: &str, _reason: &str) -> std::io::Result<()> {
                Ok(())
            }
            fn shutdown(&self) {}
            fn answered_shutdown(&self) -> bool {
                false
            }
            fn process_exiting_reason(&self) -> Option<String> {
                self.exiting
                    .load(Ordering::Acquire)
                    .then(|| "inference worker process 9999 is exiting in kernel teardown (P_WEXIT)".to_owned())
            }
            fn loss(&self, error: &dyn std::fmt::Display) -> String {
                error.to_string()
            }
        }

        let mut fixture = fixture();
        let engine = Arc::new(ClosableEngine::new());
        let worker = Arc::new(ExitingWorker {
            exiting: AtomicBool::new(false),
        });
        *fixture.inner.lock() = Some(Supervised {
            instance_id: instance(),
            worker: worker.clone(),
            engine: engine.clone(),
        });

        let watch_task = tokio::spawn(Arc::clone(&fixture.inner).watch(
            instance(),
            worker.clone(),
            engine.clone(),
        ));

        // Healthy for two intervals: must stay supervised and not fail.
        tokio::time::advance(PROCESS_WATCH_INTERVAL * 2).await;
        tokio::task::yield_now().await;
        assert!(fixture.notifications.try_recv().is_err());
        assert!(engine.closed_reason.lock().unwrap().is_none());

        // Worker enters macOS `?E` (`P_WEXIT`) while IPC pipe stays open.
        worker.exiting.store(true, Ordering::Release);
        tokio::time::advance(PROCESS_WATCH_INTERVAL).await;
        watch_task.await.unwrap();

        assert!(
            engine
                .closed_reason
                .lock()
                .unwrap()
                .as_deref()
                .is_some_and(|r| r.contains("P_WEXIT")),
            "watch must call engine.close_lost with P_WEXIT reason"
        );
        assert!(matches!(
            fixture.notifications.try_recv().unwrap(),
            ResidencyNotification::WorkerFailed { failure, .. }
                if failure.code() == "worker_exited" && failure.message().contains("P_WEXIT")
        ));
    }
}
