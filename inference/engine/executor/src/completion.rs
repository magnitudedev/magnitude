use crate::error::DeviceError;
use seismic::kernel::{StepCompletion, StepGraphError};
use std::sync::{mpsc, Arc, Condvar, Mutex};

/// Exactly one wake for an outstanding executor completion, independent of the
/// bounded control queue. Completion owners may move it across threads.
pub struct CompletionWake(Option<Box<dyn FnOnce() + Send>>);

impl CompletionWake {
    pub fn new(wake: impl FnOnce() + Send + 'static) -> Self {
        Self(Some(Box::new(wake)))
    }

    pub fn complete(mut self) {
        self.0.take().expect("one completion wake")();
    }
}

/// Completion covers numerical execution, deferred transfers, and selection.
/// A result may be read only after completion, including failed submissions.
pub trait Completion {
    fn is_complete(&self) -> bool;
    fn result(&mut self) -> Result<(), DeviceError>;

    /// Register the reserved host wake after all completion obligations.
    /// Invoke it immediately if already complete. This must not poll or block.
    fn notify(&mut self, wake: CompletionWake);
}

/// Completion of work that finished before submission returned.
pub struct Completed {
    result: Result<(), DeviceError>,
}

impl Completed {
    pub fn success() -> Self {
        Self { result: Ok(()) }
    }

    pub fn failure(error: DeviceError) -> Self {
        Self { result: Err(error) }
    }
}

impl Completion for Completed {
    fn is_complete(&self) -> bool {
        true
    }

    fn result(&mut self) -> Result<(), DeviceError> {
        self.result.clone()
    }

    fn notify(&mut self, wake: CompletionWake) {
        wake.complete();
    }
}

type WaitJob = Box<dyn FnOnce() + Send>;

/// One host thread that blocks on submitted device work so the owning
/// thread never does. It observes completions in submission order and
/// then delivers each reserved wake; it exits once every handle is dropped.
#[derive(Clone)]
pub(crate) struct CompletionWaiter {
    jobs: mpsc::Sender<WaitJob>,
}

impl CompletionWaiter {
    pub(crate) fn spawn() -> Result<Self, String> {
        let (jobs, receiver) = mpsc::channel::<WaitJob>();
        seismic::threads::spawn("magnitude-device-wait", move || {
            while let Ok(job) = receiver.recv() {
                job();
            }
        })
        .map_err(|error| format!("device completion waiter did not start: {error}"))?;
        Ok(Self { jobs })
    }

    /// Drain every issued step, including its collectives, before the caller
    /// may reuse workspace or publish an error. A failed poll still needs a wait.
    pub(crate) fn completion(&self, steps: Vec<StepCompletion>) -> DeviceCompletion {
        if steps
            .iter()
            .all(|step| matches!(step.is_completed(), Ok(true)))
        {
            return DeviceCompletion {
                outcome: Arc::new(SharedOutcome::new(Outcome::Retired(wait_steps(steps)))),
            };
        }
        self.wait_for(move || wait_steps(steps))
    }

    /// Start retirement immediately. Pipelined callers can depend on the
    /// outcome even when the owner never registers a wake.
    pub(crate) fn wait_for(
        &self,
        work: impl FnOnce() -> Result<(), DeviceError> + Send + 'static,
    ) -> DeviceCompletion {
        let outcome = Arc::new(SharedOutcome::pending());
        let published = Arc::clone(&outcome);
        let job: WaitJob = Box::new(move || published.publish(work()));
        if let Err(mpsc::SendError(job)) = self.jobs.send(job) {
            job();
        }
        DeviceCompletion { outcome }
    }
}

/// The runtime reports Unfenced only when some issued work may still be
/// running. A completed device fault invalidates its outputs but has drained.
pub(crate) fn step_error(error: StepGraphError) -> DeviceError {
    match error {
        StepGraphError::Unfenced(reason) => DeviceError::Lost(reason),
        StepGraphError::TransferFailed(reason) => DeviceError::Transfer(reason),
        StepGraphError::DispatchFailed(reason) => DeviceError::Execution(reason),
        other => DeviceError::Execution(format!("step failed: {other:?}")),
    }
}

/// Keep the initiating error and subsequent cleanup failures. A lost device
/// makes the entire result terminal regardless of which operation failed first.
pub(crate) fn join_retirement(
    prior: Result<(), DeviceError>,
    next: Result<(), DeviceError>,
) -> Result<(), DeviceError> {
    match (prior, next) {
        (Ok(()), result) | (result, Ok(())) => result,
        (Err(first), Err(other)) => {
            let message = format!("{first}, {other}");
            Err(match (first, other) {
                (DeviceError::Lost(_), _) | (_, DeviceError::Lost(_)) => DeviceError::Lost(message),
                (DeviceError::Transfer(_), _) => DeviceError::Transfer(message),
                _ => DeviceError::Execution(message),
            })
        }
    }
}

pub(crate) fn wait_steps(
    steps: impl IntoIterator<Item = StepCompletion>,
) -> Result<(), DeviceError> {
    steps.into_iter().fold(Ok(()), |prior, step| {
        join_retirement(prior, step.wait().map(|_| ()).map_err(step_error))
    })
}

enum Outcome {
    Pending(Option<CompletionWake>),
    Retired(Result<(), DeviceError>),
}

/// The wake and the result change under one lock. A successor may share
/// this fence to protect its own scratch reuse without owning the submission.
pub(crate) struct SharedOutcome {
    state: Mutex<Outcome>,
    finished: Condvar,
}

impl SharedOutcome {
    fn new(state: Outcome) -> Self {
        Self {
            state: Mutex::new(state),
            finished: Condvar::new(),
        }
    }

    pub(crate) fn pending() -> Self {
        Self::new(Outcome::Pending(None))
    }

    pub(crate) fn publish(&self, result: Result<(), DeviceError>) {
        let wake = {
            let mut state = self.state.lock().expect("device completion outcome lock");
            let Outcome::Pending(wake) = std::mem::replace(&mut *state, Outcome::Retired(result))
            else {
                panic!("a device completion retires exactly once")
            };
            wake
        };
        self.finished.notify_all();
        if let Some(wake) = wake {
            wake.complete();
        }
    }

    pub(crate) fn is_retired(&self) -> bool {
        matches!(
            *self.state.lock().expect("device completion outcome lock"),
            Outcome::Retired(_)
        )
    }

    /// A wait may return a result without proving the end of physical use.
    /// Leave that failure attached to the resource for every future attempt.
    pub(crate) fn wait_for_reuse(previous: &mut Option<Arc<Self>>) -> Result<(), DeviceError> {
        let Some(fence) = previous.as_ref() else { return Ok(()) };
        let result = fence.wait_retired();
        if !matches!(&result, Err(DeviceError::Lost(_))) {
            *previous = None;
        }
        result
    }

    pub(crate) fn wait_retired(&self) -> Result<(), DeviceError> {
        let _host_phase = seismic::host_trace::phase(seismic::host_trace::Phase::SyncWait);
        let mut state = self.state.lock().expect("device completion outcome lock");
        loop {
            match &*state {
                Outcome::Retired(result) => return result.clone(),
                Outcome::Pending(_) => {
                    state = self
                        .finished
                        .wait(state)
                        .expect("device completion outcome lock");
                }
            }
        }
    }
}

/// The first field of a device submission. Its destructor waits for retirement
/// before the submission releases its launch, workspace and output leases.
pub(crate) struct DeviceCompletion {
    outcome: Arc<SharedOutcome>,
}

impl DeviceCompletion {
    pub(crate) fn outcome(&self) -> Arc<SharedOutcome> {
        Arc::clone(&self.outcome)
    }
}

impl Completion for DeviceCompletion {
    fn is_complete(&self) -> bool {
        self.outcome.is_retired()
    }

    fn result(&mut self) -> Result<(), DeviceError> {
        self.outcome.wait_retired()
    }

    fn notify(&mut self, wake: CompletionWake) {
        {
            let mut state = self
                .outcome
                .state
                .lock()
                .expect("device completion outcome lock");
            if let Outcome::Pending(slot) = &mut *state {
                assert!(
                    slot.is_none(),
                    "a device completion accepts exactly one wake"
                );
                *slot = Some(wake);
                return;
            }
        }
        wake.complete();
    }
}

impl Drop for DeviceCompletion {
    fn drop(&mut self) {
        let _ = self.outcome.wait_retired();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    #[test]
    fn failed_observation_prevents_reuse_on_every_retry() {
        for error in [DeviceError::Lost("context".into()), DeviceError::Execution("fault".into())] {
            let fence = Arc::new(SharedOutcome::pending());
            fence.publish(Err(error.clone()));
            let mut previous = Some(fence);
            assert_eq!(SharedOutcome::wait_for_reuse(&mut previous), Err(error.clone()));
            let retry = SharedOutcome::wait_for_reuse(&mut previous);
            if matches!(error, DeviceError::Lost(_)) {
                assert_eq!(retry, Err(error));
                assert!(previous.is_some());
            } else {
                assert_eq!(retry, Ok(()));
                assert!(previous.is_none());
            }
        }
    }

    #[test]
    fn completed_wakes_immediately_and_preserves_result() {
        let fired = Arc::new(AtomicBool::new(false));
        let observed = Arc::clone(&fired);
        let mut completion =
            Completed::failure(DeviceError::Execution("native stage failed".into()));
        completion.notify(CompletionWake::new(move || {
            observed.store(true, Ordering::SeqCst);
        }));
        assert!(fired.load(Ordering::SeqCst));
        assert!(completion.is_complete());
        assert_eq!(
            completion.result(),
            Err(DeviceError::Execution("native stage failed".into()))
        );
    }

    #[test]
    fn queued_failure_is_visible_to_successor_before_wake() {
        let waiter = CompletionWaiter::spawn().unwrap();
        let (release, blocked) = mpsc::channel();
        let mut completion = waiter.wait_for(move || {
            blocked.recv().unwrap();
            Err(DeviceError::Execution("failed step".into()))
        });
        let successor = completion.outcome();
        let (woke, reported) = mpsc::channel();
        completion.notify(CompletionWake::new(move || {
            woke.send(successor.wait_retired()).unwrap();
        }));
        assert!(!completion.is_complete());
        release.send(()).unwrap();
        let expected = Err(DeviceError::Execution("failed step".into()));
        assert_eq!(
            reported
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap(),
            expected
        );
        assert!(completion.is_complete());
        assert_eq!(completion.result(), expected);
        assert_eq!(completion.result(), expected);
    }

    #[test]
    fn later_unfenced_work_cannot_hide_behind_an_initial_execution_error() {
        let error = join_retirement(
            Err(step_error(StepGraphError::DispatchFailed("rank 0".into()))),
            Err(step_error(StepGraphError::Unfenced("rank 1".into()))),
        );
        let result = join_retirement(error, Err(DeviceError::Execution("site cleanup".into())));
        assert!(matches!(result, Err(DeviceError::Lost(reason))
            if ["rank 0", "rank 1", "site cleanup"].iter().all(|s| reason.contains(*s))));
    }

    #[test]
    fn an_empty_submission_wakes_inline() {
        let mut completion = CompletionWaiter::spawn().unwrap().completion(Vec::new());
        let (woke, reported) = mpsc::channel();
        completion.notify(CompletionWake::new(move || woke.send(()).unwrap()));
        assert!(reported.try_recv().is_ok());
        assert_eq!(completion.result(), Ok(()));
    }

    #[test]
    fn dropping_waiter_owned_completion_waits_before_output_release() {
        let shared = Arc::new(SharedOutcome::pending());
        let completion = DeviceCompletion {
            outcome: shared.clone(),
        };
        let (started, entered) = mpsc::sync_channel(0);
        let (finished, dropped) = mpsc::channel();
        let owner = std::thread::spawn(move || {
            started.send(()).unwrap();
            drop(completion);
            finished.send(()).unwrap();
        });
        entered.recv().unwrap();
        // This is deliberately an unresolved completion, not a device timer.
        assert!(matches!(
            dropped.recv_timeout(std::time::Duration::from_millis(30)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        shared.publish(Ok(()));
        dropped
            .recv_timeout(std::time::Duration::from_secs(2))
            .unwrap();
        owner.join().unwrap();
    }
}
