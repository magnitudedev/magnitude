//! The measurement job's owner (device topology spec §2.15). Measuring opens executors and runs
//! kernels, which can fault or hang in a driver, and a native submission cannot be cancelled once
//! started; so the service never measures in its own process and nothing waits on a measurement.
//! The job is a mode of the inference worker, run with the device to itself or beside a resident
//! model in its idle time ([`DeviceLock::measurement`]), whose worker first shrinks what it holds
//! to make room for what the job lays out at most, takes the room back when the job ends, and
//! prices its experts again on what the job stored. Its time ([`job_time`]) runs from its
//! device's opening, as the worker's own does, and decides only when it begins no more points:
//! each it begins is formed and timed to its end. It is killed only as hung: silent past
//! [`hang_silence`], [`OPENING_LIMIT`] before it opens and [`POINT_LIMIT`] after, the longest
//! one point takes between the events it reports; the device is released once its process is proven gone. A load wanting the
//! device, or a request for the idle model it runs beside, preempts it, killing it at once. A
//! killed job's records stand, as each is stored as it is made. A preempted job's attempts are
//! released rather than counted, as preemption says nothing of its points; a hung one's count,
//! as what it was inside hung. The next job resumes from what is stored. A job that ends without
//! opening the device, but for one it refused as busy (out of memory, or held by another
//! process), or hangs in the opening, could not open it: once
//! [`UNOPENED_JOBS`] in a row could not, what is stored is published unavailable where it gives
//! assessment no costs, so onboarding finishes, and the jobs go on at the failures' backoff until
//! one opens it, whose records are published again. The account is this service's run's, as the
//! device's present state is no point's property: a new run opens it anew. Its state moves
//! `Unmeasured → Measuring → Measured | Failed { retry_at }` (a
//! preempted job to what is stored, as the records it stored price the model it ran beside); it
//! is `Measured` once what is stored gives assessment its costs, and the jobs that measure the
//! rest leave it so. What each job stores reaches the
//! assessment pool, which re-finishes every assessed model under it.

use std::sync::Arc;
use std::time::Duration;

use magnitude_engine::assessment::{AssessmentSetup, AssessmentStructure, Measurements};
use magnitude_engine::error::RequestError;
use magnitude_engine::worker::protocol::{RoomAnswer, RoomRefusal};
use magnitude_engine::worker::measure::{
    EngineMeasurementPhase, JobLost, MeasureEvent, MeasureFailure, MeasureJob, MeasureRequest,
    MeasurementProgress as EngineMeasurementProgress, OPENING_LIMIT, POINT_LIMIT, hang_silence,
    job_time, measure_worker, record_attempt_failure, release_killed,
};
use magnitude_service_contracts::models::{MeasurementPhase, MeasurementProgress, MeasurementState};
use seismic::PointKey;
use seismic::measure::Record;
use tokio::sync::{mpsc, watch};

use crate::device_lock::{DeviceJob, DeviceLock, Requested, ResidentRoom};
use crate::residency::worker::{JobWorker, RETIREMENT_RETRY};
use crate::worker_process::WorkerLauncher;

/// The first retry's delay after a failed job. A retry waits at least twice as long as the failed
/// job ran, so a job that fails every time occupies the device at most a third of the time, and
/// each further failure doubles the delay, up to [`LAST_RETRY`].
const FIRST_RETRY: Duration = Duration::from_secs(40);
/// The longest retry delay: a failure is retried at least hourly while the service runs.
const LAST_RETRY: Duration = Duration::from_secs(60 * 60);

/// The jobs in a row that could not open the device before what is stored, where it gives
/// assessment no costs, is published unavailable: the second confirms the first was no
/// transient, as a point's ended jobs do.
const UNOPENED_JOBS: u32 = 2;

/// What the measurement job reports: its state, and what is stored of the machine for
/// assessment.
#[derive(Clone)]
pub struct MeasurementStatus<S = AssessmentSetup> {
    pub state: MeasurementState,
    pub measurements: S,
}

impl<S: StoredRecords> MeasurementStatus<S> {
    /// The status of `stored`, what is stored of the machine, before any job runs: `Measured`
    /// once it gives assessment its costs, whether or not a later point is still to be measured.
    pub fn stored(stored: S) -> Self {
        let state = match stored.stage() {
            Stage::Unmeasured => MeasurementState::Unmeasured,
            Stage::Refining | Stage::Settled => MeasurementState::Measured,
        };
        Self {
            state,
            measurements: stored,
        }
    }

    /// When the machine's measurements are permanently unavailable (for example,
    /// the measurement job could not open the device), returns the refusal reason.
    pub fn unavailable_reason(&self) -> Option<&str> {
        self.measurements.unavailable_reason()
    }
}

/// How far what is stored has come, all the job reads of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// It gives assessment no costs yet.
    Unmeasured,
    /// It gives assessment its costs, and a later point is still to be measured.
    Refining,
    /// Nothing is left to measure: the costs are complete, or there are none to be had.
    Settled,
}

/// What is stored of the machine, as far as the job reads it.
pub trait StoredRecords: Clone + Send + Sync + 'static {
    fn stage(&self) -> Stage;
    /// What is stored, its costs unavailable for `reason`: settled, so every model counts as
    /// measured, its speed unavailable.
    fn unavailable(&self, reason: String) -> Self;
    /// When costs are permanently unavailable, the refusal reason.
    fn unavailable_reason(&self) -> Option<&str>;
    /// Whether `other` has different graph memory pricing from `self` (for example,
    /// `PointRequest::GraphCost` landed for the selected device or a secondary mesh device).
    fn graph_cost_changed(&self, _other: &Self) -> bool {
        false
    }
}

impl StoredRecords for AssessmentSetup {
    fn stage(&self) -> Stage {
        match &self.measurements {
            Measurements::Pending(_) => Stage::Unmeasured,
            Measurements::Measured { pending: true, .. } => Stage::Refining,
            Measurements::Measured { pending: false, .. } | Measurements::Unavailable { .. } => Stage::Settled,
        }
    }

    fn unavailable(&self, reason: String) -> Self {
        Self {
            structure: Arc::clone(&self.structure),
            measurements: Measurements::Unavailable { reason },
        }
    }

    fn unavailable_reason(&self) -> Option<&str> {
        match &self.measurements {
            Measurements::Unavailable { reason } => Some(reason.as_str()),
            Measurements::Pending(_) | Measurements::Measured { .. } => None,
        }
    }

    fn graph_cost_changed(&self, other: &Self) -> bool {
        self.structure.selected.graph_cost != other.structure.selected.graph_cost
            || self.structure.devices.len() != other.structure.devices.len()
            || self
                .structure
                .devices
                .iter()
                .zip(&other.structure.devices)
                .any(|(a, b)| a.graph_cost != b.graph_cost)
    }
}

/// Publish `next` onto `status` only when the observable `MeasurementState` changes or `next`
/// crosses a semantic measurement boundary:
/// - stage transition (`Unmeasured -> Refining`, `Unmeasured -> Settled`, `Refining -> Settled`),
/// - availability transition (`Unavailable` <-> measured/unmeasured),
/// - `graph_cost` change (`PointRequest::GraphCost`), or
/// - `just_settled` (a post-`Settled` refinement pass requested by a load returned to `Settled`).
///
/// Intermediate `Refining -> Refining` jobs with unchanged availability and `graph_cost` do NOT
/// update `status`, avoiding redundant throwaway `AssessmentEnvironmentId` churn and full catalog
/// re-assessment storms while live resident loads still reprice directly from disk via
/// `resident.reprice()` after every job.
fn publish_status<S: StoredRecords>(
    status: &watch::Sender<MeasurementStatus<S>>,
    state: MeasurementState,
    next: S,
    just_settled: bool,
) -> bool {
    status.send_if_modified(|current| {
        let semantic_change = just_settled
            || current.measurements.stage() != next.stage()
            || current.measurements.unavailable_reason().is_some()
                != next.unavailable_reason().is_some()
            || current.measurements.graph_cost_changed(&next);
        if semantic_change {
            current.state = state;
            current.measurements = next;
            true
        } else if current.state != state {
            current.state = state;
            true
        } else {
            false
        }
    })
}

/// The jobs in a row, of this service's run, that could not open the device, and why the last
/// could not.
struct Unopened {
    jobs: u32,
    reason: String,
}

/// What is published of `stored`: unavailable where it gives assessment no costs and
/// [`UNOPENED_JOBS`] jobs in a row could not open the device, as it is otherwise.
fn published<S: StoredRecords>(stored: S, unopened: Option<&Unopened>) -> S {
    match unopened {
        Some(Unopened { jobs, reason }) if *jobs >= UNOPENED_JOBS && stored.stage() == Stage::Unmeasured => {
            stored.unavailable(format!("the measurement job could not open the device in {jobs} jobs in a row: {reason}"))
        }
        _ => stored,
    }
}

/// Minimum interval between steady-state progress publications during a measurement job; phase
/// transitions and completion publish immediately.
const PROGRESS_THROTTLE: Duration = Duration::from_millis(120);

fn contract_phase(phase: EngineMeasurementPhase) -> MeasurementPhase {
    match phase {
        EngineMeasurementPhase::Baseline => MeasurementPhase::Baseline,
        EngineMeasurementPhase::MemoryAndStorage => MeasurementPhase::MemoryAndStorage,
        EngineMeasurementPhase::TokenGeneration => MeasurementPhase::TokenGeneration,
        EngineMeasurementPhase::PromptProcessing => MeasurementPhase::PromptProcessing,
        EngineMeasurementPhase::LongContextAttention => MeasurementPhase::LongContextAttention,
    }
}

fn contract_progress(progress: EngineMeasurementProgress) -> MeasurementProgress {
    MeasurementProgress {
        completed: progress.completed,
        total: progress.total,
        phase: contract_phase(progress.phase),
    }
}

/// What a job's reader passes on, in order: its opening of the device, then each point it
/// attempts and each record it stores, then the outcome.
pub enum JobFrame {
    Probed,
    Opened,
    Progress(EngineMeasurementProgress),
    Attempting(PointKey),
    Recorded(PointKey, Record),
    Finished(Result<Vec<MeasureFailure>, JobLost>),
}

/// How a retired job process exited.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetiredProcess {
    /// Whether the process was terminated by an external shutdown signal (`SIGTERM` or `SIGINT`),
    /// rather than crashing or being killed by its host.
    pub interrupted: bool,
}

/// A started job's process.
pub trait JobProcess: Send + 'static {
    /// Return once the process is gone. One that `reported` its outcome is given
    /// [`GRACEFUL_EXIT`](crate::residency::controller::GRACEFUL_EXIT) to exit on its own, as a
    /// reported Prepare is; any other is killed. Blocking. A process whose end the system will
    /// not show comes back with why ([`crate::residency::worker::RETIREMENT_RETRY`]).
    fn retire(self: Box<Self>, reported: bool) -> Result<RetiredProcess, (Box<dyn JobProcess>, std::io::Error)>;
    /// The process's recent standard error, for a lost job's report.
    fn diagnostics(&self) -> String;
    /// The process, where it is one of the system's.
    fn process(&self) -> Option<seismic::ProcessId> {
        None
    }
}

/// A running job: its identity, its reader's frames and its process.
pub struct StartedJob {
    pub job: MeasureJob,
    pub frames: mpsc::Receiver<JobFrame>,
    pub process: Box<dyn JobProcess>,
}

/// The machine the job measures: what is stored of it for assessment, and a job that measures
/// the rest.
pub trait MeasuredMachine: Send + Sync + 'static {
    /// What assessment reads of the stored records.
    type Stored: StoredRecords;
    /// What the stored records give assessment now. Blocking; measures nothing.
    fn stored(&self) -> Self::Stored;
    /// Start a measurement job that has `time` from its device's opening to begin points in.
    /// Blocking.
    fn start(&self, time: Duration) -> anyhow::Result<StartedJob>;
    /// Release preempted `job`'s attempts of `keys`, so none is counted. Blocking.
    fn release_killed(&self, job: MeasureJob, keys: &[PointKey]) -> anyhow::Result<()>;
    /// Record why `job`'s active attempt of `key` ended (a hang kill or unexpected worker crash)
    /// so that if the point later becomes unobtainable its recorded reason includes the actual
    /// failure diagnostic. Blocking.
    fn record_failure(&self, _job: MeasureJob, _key: &PointKey, _reason: &str) -> anyhow::Result<()> {
        Ok(())
    }
    /// The room a job takes of its device's storage at most, its worker's own bytes among it,
    /// which a job beside an idle resident model claims of it first. Blocking.
    fn room(&self) -> anyhow::Result<u64>;
}

/// This service's machine: the assessment structure and the job it runs in an inference worker
/// process.
pub struct ServiceMachine {
    pub structure: Arc<AssessmentStructure>,
    pub launcher: WorkerLauncher,
    /// The paths the service discovered with, which the job discovers with.
    pub served: Vec<std::path::PathBuf>,
    /// The kernel cache the job stores its records and attempts in.
    pub kernels: std::path::PathBuf,
    /// The model store, whose volume's read line the job measures.
    pub storage: std::path::PathBuf,
}

impl ServiceMachine {
    /// The job measuring `structure`'s selected executor and the model store `storage` into the
    /// kernel cache `kernels`, discovering with the paths `served`, which the service discovered
    /// with.
    pub fn new(
        structure: Arc<AssessmentStructure>,
        launcher: WorkerLauncher,
        served: Vec<std::path::PathBuf>,
        kernels: std::path::PathBuf,
        storage: std::path::PathBuf,
    ) -> Self {
        Self {
            structure,
            launcher,
            served,
            kernels,
            storage,
        }
    }
}

/// A job identity distinct from the jobs before it: the time it starts, in nanoseconds since the
/// Unix epoch. Jobs on a device run one at a time, each after the last ended, so their start
/// times differ unless the system clock is set back (a clock before the epoch reads as the
/// epoch).
fn next_job() -> MeasureJob {
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    MeasureJob(u64::try_from(since.as_nanos()).unwrap_or(u64::MAX))
}

impl MeasuredMachine for ServiceMachine {
    type Stored = AssessmentSetup;

    fn stored(&self) -> AssessmentSetup {
        self.structure.stored(&self.kernels, &self.storage)
    }

    fn start(&self, time: Duration) -> anyhow::Result<StartedJob> {
        let job = next_job();
        let target = self
            .structure
            .next_measurement_device(&self.kernels, &self.storage);
        let request = MeasureRequest {
            paths: self.served.clone(),
            kernels: self.kernels.clone(),
            storage: self.storage.clone(),
            executor: target.info.selector(),
            job,
            time,
        };
        let (worker, transport) = JobWorker::spawn(&self.launcher)?;
        let (frames, receiver) = mpsc::channel(64);
        let reader = seismic::threads::spawn(format!("measurement-job-{}", worker.pid()), move || {
            // A driver past its deadline has stopped reading: what is left is dropped.
            let outcome = measure_worker(transport, request, |event| {
                let _ = frames.blocking_send(match event {
                    MeasureEvent::Attempting(key) => JobFrame::Attempting(key),
                    MeasureEvent::Probed => JobFrame::Probed,
                    MeasureEvent::Opened => JobFrame::Opened,
                    MeasureEvent::Progress(progress) => JobFrame::Progress(progress),
                    MeasureEvent::Recorded(key, record) => JobFrame::Recorded(key, record),
                });
            });
            let _ = frames.blocking_send(JobFrame::Finished(outcome));
        });
        if let Err(error) = reader {
            worker.retire(false).map_err(|(_, error)| error)?;
            return Err(error.into());
        }
        Ok(StartedJob {
            job,
            frames: receiver,
            process: Box::new(worker),
        })
    }

    fn release_killed(&self, job: MeasureJob, keys: &[PointKey]) -> anyhow::Result<()> {
        for key in keys {
            release_killed(&self.kernels, job, key)?;
        }
        Ok(())
    }

    fn record_failure(&self, job: MeasureJob, key: &PointKey, reason: &str) -> anyhow::Result<()> {
        record_attempt_failure(&self.kernels, job, key, reason)?;
        Ok(())
    }

    fn room(&self) -> anyhow::Result<u64> {
        let target = self
            .structure
            .next_measurement_device(&self.kernels, &self.storage);
        self.structure
            .measurement_room_for(target)
            .map_err(anyhow::Error::msg)
    }
}

#[cfg(unix)]
fn terminated_by_shutdown_signal(status: std::process::ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt as _;
    matches!(status.signal(), Some(libc::SIGTERM | libc::SIGINT))
}

#[cfg(not(unix))]
fn terminated_by_shutdown_signal(_status: std::process::ExitStatus) -> bool {
    false
}

impl JobProcess for JobWorker {
    fn retire(self: Box<Self>, reported: bool) -> Result<RetiredProcess, (Box<dyn JobProcess>, std::io::Error)> {
        JobWorker::retire(*self, reported)
            .map(|status| RetiredProcess {
                interrupted: terminated_by_shutdown_signal(status),
            })
            .map_err(|(worker, error)| (Box::new(worker) as Box<dyn JobProcess>, error))
    }

    fn diagnostics(&self) -> String {
        JobWorker::diagnostics(self)
    }

    fn process(&self) -> Option<seismic::ProcessId> {
        Some(seismic::ProcessId::of(self.pid()))
    }
}

/// Wait until `shutdown` signals true. A dropped sender never triggers shutdown on its own.
async fn wait_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if shutdown.wait_for(|shutting_down| *shutting_down).await.is_err() {
        std::future::pending::<()>().await;
    }
}

/// Start owning the measurement job of `machine` on `device`, from `stored`, what was stored of
/// it at start, each job starting only once `settled` holds (the assessment pool's work on the
/// device is done, [`crate::assessment::HostDevice`]), stopping cleanly when `shutdown` signals
/// true so any in-flight job is retired and its attempt markers released before the service exits.
/// Returns the job's status receiver (from [`MeasurementStatus::stored`] on) and its owner handle.
pub fn start<M: MeasuredMachine>(
    machine: Arc<M>,
    stored: M::Stored,
    device: DeviceLock,
    settled: watch::Receiver<bool>,
    shutdown: watch::Receiver<bool>,
) -> (
    watch::Receiver<MeasurementStatus<M::Stored>>,
    magnitude_service_utils::owner::Owner,
) {
    let (status, receiver) = watch::channel(MeasurementStatus::stored(stored));
    let owner = magnitude_service_utils::owner::spawn(
        "the measurement job",
        run(machine, device, settled, shutdown, status),
    );
    (receiver, owner)
}

/// What the stored records give assessment, read on the blocking pool.
async fn read_stored<M: MeasuredMachine>(machine: &Arc<M>) -> M::Stored {
    let machine = Arc::clone(machine);
    magnitude_service_utils::blocking::run(move || machine.stored()).await
}

/// Run jobs, each given the [`job_time`], while a point request is outstanding: assessment's
/// standing requests, whatever the models assessed, and what loads request (`PointRequests`). A job
/// measures assessment's standing points first, their samples sharing `MEASUREMENT_SECONDS` of
/// sampling, each point it begins formed and timed to its end and what it does not reach left to
/// the next job, which resumes it; assessment has its costs, and the state is `Measured`, once the
/// probe and the required figures are stored, and the jobs after that measure the rest and what
/// loads request. Each
/// job runs with the device to itself or beside an idle resident model, once that model's worker
/// made its room, deferring while a model in use or loading shares it or a catalog optimization
/// holds it ([`DeviceLock::measurement`]) and while `settled` does not hold, preempted when
/// residency wants it back or a request the idle model, and retried after a failure with a backoff that doubles. A preempted
/// job is no failure: the next resumes from what it stored. Nor is a job that ended with records
/// stored and no point failing: the next follows at once. A figure that could not be read outside
/// its points' timings fails each job alike and stays priced, so it is no job's failure. A job
/// that stored nothing failed, as one begins a point whenever it opens the device, and so did one
/// that hung, whatever it stored, the attempt it was inside counted. Jobs that cannot open the device are kept account of, and once
/// [`UNOPENED_JOBS`] in a row could not, what is stored is published unavailable while the jobs
/// go on ([`published`]). The hardware and driver identities are the inventory's revision, fixed for the
/// service's life, so the backoff is this process's and a changed identity is the next process's discovery, starting anew.
async fn run<M: MeasuredMachine>(
    machine: Arc<M>,
    device: DeviceLock,
    mut settled: watch::Receiver<bool>,
    mut shutdown: watch::Receiver<bool>,
    status: watch::Sender<MeasurementStatus<M::Stored>>,
) {
    // A streamed load stores its point requests while it holds the device:
    // what it stored is read again once the device changes, as the job's records are after each
    // job, and requests it left run jobs again.
    let mut changes = device.changes();
    let mut requests = device.requests();
    let mut demands = device.measurement_demands();
    let mut backoff = FIRST_RETRY;
    // What is stored, as the jobs read it: what is published may be unavailable instead
    // (`published`), and intermediate `Refining` updates are coalesced until `Settled`.
    let mut stage = status.borrow().measurements.stage();
    loop {
        if *shutdown.borrow() {
            return;
        }
        // The jobs in a row that could not open the device, since one last did.
        let mut unopened: Option<Unopened> = None;
        while stage != Stage::Settled {
            if *shutdown.borrow() {
                return;
            }
            // Defer background measurement on the host CPU until the assessment pool settles,
            // unless a foreground waiter is actively blocked on pending figures (`demands`): a
            // foreground load pauses background assessments before settling prices, so waiting for
            // `settled` here would deadlock, and `DeviceLock` excludes any in-flight host shares
            // while the measurement job holds the device.
            tokio::select! {
                biased;
                () = wait_shutdown(&mut shutdown) => return,
                _ = settled.wait_for(|settled| *settled) => {}
                () = demands.wait_active() => {}
            }
            let mut held = tokio::select! {
                biased;
                () = wait_shutdown(&mut shutdown) => return,
                held = device.measurement() => held,
            };
            // Beside an idle resident model, the model's worker makes room for what the job lays out
            // first; a model that cannot leaves the job to wait for it to change. The hold's end
            // releases the room (`DeviceJob`'s drop).
            let beside = held.beside().cloned();
            if let Some(resident) = &beside {
                match make_room(&machine, resident.as_ref(), &mut held, &mut shutdown).await {
                    Room::Made => {}
                    Room::Preempted => continue,
                    Room::Shutdown => {
                        drop(held);
                        return;
                    }
                    // The job cannot say what it lays out: it fails, as one that stored nothing.
                    Room::Unsized(error) => {
                        tracing::warn!(%error, "the measurement job's room could not be computed");
                        drop(held);
                        if !retry(&status, &mut backoff, Duration::ZERO, &mut requests, &mut shutdown).await {
                            return;
                        }
                        continue;
                    }
                    Room::Unmade(reason) => {
                        tracing::info!(%reason, "the resident model cannot make the measurement job's room");
                        let mut preemption = held.preemption();
                        drop(held);
                        tokio::select! {
                            biased;
                            () = wait_shutdown(&mut shutdown) => return,
                            () = preemption.preempted() => {}
                        }
                        continue;
                    }
                }
            }
            // A job refining measured costs leaves them measured, whatever becomes of it.
            let measured = status.borrow().measurements.stage() != Stage::Unmeasured;
            if !measured {
                status.send_modify(|status| {
                    if !matches!(status.state, MeasurementState::Measuring { .. }) {
                        status.state = MeasurementState::Measuring { progress: None };
                    }
                });
            }
            let started = tokio::time::Instant::now();
            requests.mark_seen();
            let mut last_published: Option<(MeasurementProgress, tokio::time::Instant)> = None;
            let (end, released, failed_attempt) = run_job(&machine, held, &mut shutdown, |progress| {
                if measured {
                    return;
                }
                let now = tokio::time::Instant::now();
                let should_publish = match last_published {
                    None => true,
                    Some((prev, at)) => {
                        prev != progress
                            && (prev.phase != progress.phase
                                || progress.completed >= progress.total
                                || now.duration_since(at) >= PROGRESS_THROTTLE)
                    }
                };
                if should_publish {
                    last_published = Some((progress, now));
                    status.send_if_modified(|status| {
                        let next = MeasurementState::Measuring {
                            progress: Some(progress),
                        };
                        if status.state == next {
                            false
                        } else {
                            status.state = next;
                            true
                        }
                    });
                }
            })
            .await;
            if matches!(end.outcome, JobOutcome::Shutdown) {
                if let Some((job, keys)) = released {
                    if let Err(error) = release_killed_attempts(&machine, job, &keys).await {
                        tracing::error!(
                            error = %format!("{error:#}"),
                            "a shutdown measurement job's attempts could not be released"
                        );
                    }
                }
                return;
            }
            // A preempted or signal-interrupted job's attempts are released before what is stored
            // is read, and before the next job starts: a counted attempt would read as its point's
            // failure. A release that fails is retried on the failure's backoff until it succeeds,
            // and the job's end is then taken as any other's.
            if let Some((job, keys)) = released {
                while let Err(error) = release_killed_attempts(&machine, job, &keys).await {
                    tracing::error!(error = %format!("{error:#}"), "a preempted measurement job's attempts could not be released");
                    if !retry(&status, &mut backoff, Duration::ZERO, &mut requests, &mut shutdown).await {
                        return;
                    }
                }
            }
            // Persist the concrete diagnostic (hang timeout + stderr or worker crash reason) onto
            // the active point's attempt marker before the next job reads it.
            if let Some((job, key, reason)) = failed_attempt {
                if let Err(error) = record_failed_attempt(&machine, job, key, reason).await {
                    tracing::warn!(
                        error = %format!("{error:#}"),
                        "a failed measurement job's attempt diagnostic could not be recorded"
                    );
                }
            }
            // The room was the model's again as the hold ended, and what the job stored prices its
            // experts, read from what is stored, measuring nothing.
            let JobEnd { outcome, recorded, probed, opened } = end;
            if let (Some(resident), true) = (&beside, recorded > 0) {
                resident.reprice();
            }
            // Whether the job could not open the device: it ended without, or hung in the
            // opening. One the device refused as busy may open it later, and one never started
            // says nothing of the device: each is retried on the failures' backoff alone.
            let (outcome, hung_detail, unopened_job) = match outcome {
                JobOutcome::Unstarted(reason) => (
                    Some(Err(JobLost(format!("starting the job: {reason}")))),
                    None,
                    false,
                ),
                JobOutcome::Ended(outcome) => {
                    let busy = matches!(&outcome, Ok(failures) if failures.iter().any(|failure| matches!(failure, MeasureFailure::Busy { .. })));
                    (Some(outcome), None, !opened && !busy)
                }
                JobOutcome::Hung { reason, point } => (None, Some((reason, point)), !opened),
                // No failure and no progress: the state is what is stored, the records the job
                // stored before it was killed among it, as they already price the model it ran
                // beside.
                JobOutcome::Preempted => {
                    let prev_stage = stage;
                    let stored = read_stored(&machine).await;
                    stage = stored.stage();
                    let next = published(stored, unopened.as_ref());
                    let state = MeasurementStatus::stored(next.clone()).state;
                    let just_settled = prev_stage != Stage::Settled && stage == Stage::Settled;
                    publish_status(&status, state, next, just_settled);
                    // Give a simultaneous process-group shutdown signal a turn before starting a
                    // replacement job.
                    tokio::task::yield_now().await;
                    continue;
                }
                JobOutcome::Shutdown => unreachable!("shutdown returns immediately after releasing attempts"),
            };
            if opened {
                unopened = None;
            } else if unopened_job {
                let reason = match (&outcome, &hung_detail) {
                    (Some(Ok(failures)), _) => failures.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "),
                    (Some(Err(lost)), _) => lost.to_string(),
                    (None, Some((reason, _))) => format!("opening it did not end within {OPENING_LIMIT:?} ({reason})"),
                    (None, None) => format!("opening it did not end within {OPENING_LIMIT:?}"),
                };
                let jobs = unopened.as_ref().map_or(0, |unopened| unopened.jobs) + 1;
                tracing::warn!(jobs, %reason, "the measurement job could not open the device");
                unopened = Some(Unopened { jobs, reason });
            }
            let failed = match &outcome {
                Some(Ok(failures)) => {
                    for failure in failures {
                        tracing::warn!(%failure, "the measurement job could not measure");
                    }
                    failures.iter().any(MeasureFailure::fails_job)
                }
                Some(Err(error)) => {
                    tracing::warn!(%error, "the measurement job was lost");
                    true
                }
                None => {
                    match &hung_detail {
                        Some((reason, Some(point))) => tracing::warn!(
                            %reason,
                            configuration = ?point.configuration,
                            point = ?point.point,
                            "the measurement job hung, and was killed"
                        ),
                        Some((reason, None)) => tracing::warn!(
                            %reason,
                            "the measurement job hung, and was killed"
                        ),
                        None => tracing::warn!("the measurement job hung, and was killed"),
                    }
                    true
                }
            };
            let progressed = (recorded > 0 || probed > 0) && !failed;
            let prev_stage = stage;
            let stored = read_stored(&machine).await;
            stage = stored.stage();
            let measurements = published(stored, unopened.as_ref());
            let state = match measurements.stage() {
                Stage::Unmeasured => MeasurementState::Measuring {
                    progress: last_published.map(|(progress, _)| progress),
                },
                Stage::Refining | Stage::Settled => MeasurementState::Measured,
            };
            let just_settled = prev_stage != Stage::Settled && stage == Stage::Settled;
            publish_status(&status, state, measurements, just_settled);
            // It ended with what it measured stored: the next job takes the rest. One that stored
            // nothing, failed or hung otherwise fails: the next one, after the backoff, takes it.
            if stage == Stage::Settled || progressed {
                backoff = FIRST_RETRY;
            } else if !retry(&status, &mut backoff, started.elapsed(), &mut requests, &mut shutdown).await {
                return;
            }
        }
        // The last state stands for as long as anything reads it, what is stored read again after
        // each change of the device: a load's requests leave it unsettled, and the jobs resume.
        tokio::select! {
            biased;
            () = wait_shutdown(&mut shutdown) => return,
            () = status.closed() => return,
            () = changes.changed() => {}
        }
        if *shutdown.borrow() {
            return;
        }
        let stored = read_stored(&machine).await;
        stage = stored.stage();
        if stage == Stage::Settled {
            status.send_modify(|status| status.measurements = stored);
        } else if stage == Stage::Unmeasured {
            publish_status(&status, MeasurementState::Unmeasured, stored, false);
        }
    }
}

/// Wait out the backoff after a job that ran for `ran` failed, at least twice `ran` and at most
/// [`LAST_RETRY`], which then doubles: reported as the state where what is stored gives
/// assessment no costs yet, and otherwise only refining them, so the state stays `Measured`.
/// Wakes immediately when an explicit [`DeviceLock::requested`] arrives (e.g. `models load` after
/// VRAM contention clears) instead of stalling up to [`LAST_RETRY`].
/// Returns `false` if `shutdown` fires before the backoff finishes.
async fn retry<S: StoredRecords>(
    status: &watch::Sender<MeasurementStatus<S>>,
    backoff: &mut Duration,
    ran: Duration,
    requests: &mut Requested,
    shutdown: &mut watch::Receiver<bool>,
) -> bool {
    let delay = (*backoff).max(ran.saturating_mul(2)).min(LAST_RETRY);
    retrying(status, delay);
    tokio::select! {
        biased;
        () = wait_shutdown(shutdown) => return false,
        () = requests.requested() => {
            *backoff = FIRST_RETRY;
            return true;
        }
        () = tokio::time::sleep(delay) => {}
    }
    *backoff = delay.saturating_mul(2).min(LAST_RETRY);
    true
}

/// Report the job as failed, retried after `delay`, where what is stored gives assessment no
/// costs yet; otherwise it only refines them, and the state stays `Measured`.
fn retrying<S: StoredRecords>(status: &watch::Sender<MeasurementStatus<S>>, delay: Duration) {
    let retry_at = std::time::SystemTime::now() + delay;
    status.send_if_modified(|status| {
        let failed = status.measurements.stage() == Stage::Unmeasured;
        if failed {
            status.state = MeasurementState::Failed {
                retry_at: epoch_millis(retry_at),
            };
        }
        failed
    });
}

/// How one job ended: its outcome, the records it stored, and whether it opened the device.
struct JobEnd {
    outcome: JobOutcome,
    recorded: usize,
    probed: usize,
    opened: bool,
}

/// What ended a job.
enum JobOutcome {
    /// Its worker could not be started, and why.
    Unstarted(String),
    /// It reported its outcome, or was lost.
    Ended(Result<Vec<MeasureFailure>, JobLost>),
    /// It hung: it was silent past [`hang_silence`]. It was killed, and the attempt it was inside
    /// counts, carrying its timeout + worker diagnostics and active point when known.
    Hung {
        reason: String,
        point: Option<PointKey>,
    },
    /// Residency wanted the device, a request wanted the idle model the job ran beside, or an
    /// external shutdown signal interrupted the worker: the job was killed, and its attempts
    /// released.
    Preempted,
    /// The service is shutting down: the job was retired, its attempts released, and the owner
    /// stops cleanly.
    Shutdown,
}

/// How making a measurement job's room beside an idle resident model ended.
enum Room {
    Made,
    /// The job was preempted first.
    Preempted,
    /// The service is shutting down.
    Shutdown,
    /// Why the job's room could not be computed.
    Unsized(String),
    /// Why the room is not made.
    Unmade(Unmade),
}

/// Why a measurement job's room beside an idle resident model is not made.
enum Unmade {
    /// The model cannot make it.
    Refused(RoomRefusal),
    /// The model's worker cannot answer.
    Unanswered(RequestError),
}

impl std::fmt::Display for Unmade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(refusal) => refusal.fmt(f),
            Self::Unanswered(error) => error.fmt(f),
        }
    }
}

/// Ask `resident`'s worker to make room for what the job lays out at most
/// ([`MeasuredMachine::room`]), unless `job` is preempted or `shutdown` fires first.
async fn make_room<M: MeasuredMachine>(
    machine: &Arc<M>,
    resident: &dyn ResidentRoom,
    job: &mut DeviceJob,
    shutdown: &mut watch::Receiver<bool>,
) -> Room {
    if *shutdown.borrow() {
        return Room::Shutdown;
    }
    if job.check_preempted() {
        return Room::Preempted;
    }
    let room = {
        let machine = Arc::clone(machine);
        let sizing = magnitude_service_utils::blocking::run(move || machine.room());
        tokio::select! {
            biased;
            () = wait_shutdown(shutdown) => return Room::Shutdown,
            () = job.preempted() => return Room::Preempted,
            room = sizing => room,
        }
    };
    let bytes = match room {
        Ok(bytes) => bytes,
        Err(error) => return Room::Unsized(format!("{error:#}")),
    };
    if *shutdown.borrow() {
        return Room::Shutdown;
    }
    if job.check_preempted() {
        return Room::Preempted;
    }
    tokio::select! {
        biased;
        () = wait_shutdown(shutdown) => Room::Shutdown,
        () = job.preempted() => Room::Preempted,
        answer = resident.claim(bytes) => match answer {
            Ok(RoomAnswer::Made) => Room::Made,
            Ok(RoomAnswer::Refused(refusal)) => Room::Unmade(Unmade::Refused(refusal)),
            Ok(RoomAnswer::Released) => unreachable!("the job's room is released only by the end of its hold"),
            Err(error) => Room::Unmade(Unmade::Unanswered(error)),
        },
    }
}

/// Why a job was killed before it reported.
enum Killed {
    Hung,
    Preempted,
    Shutdown,
}

/// Release the attempts killed job `job` reported, `keys`, on the blocking pool.
async fn release_killed_attempts<M: MeasuredMachine>(
    machine: &Arc<M>,
    job: MeasureJob,
    keys: &[PointKey],
) -> anyhow::Result<()> {
    let (machine, keys) = (Arc::clone(machine), keys.to_vec());
    magnitude_service_utils::blocking::run(move || machine.release_killed(job, &keys)).await
}

/// Record the concrete failure diagnostic for `job`'s active attempt of `key` on the blocking pool.
async fn record_failed_attempt<M: MeasuredMachine>(
    machine: &Arc<M>,
    job: MeasureJob,
    key: PointKey,
    reason: String,
) -> anyhow::Result<()> {
    let machine = Arc::clone(machine);
    magnitude_service_utils::blocking::run(move || machine.record_failure(job, &key, &reason)).await
}

/// A failed attempt diagnostic to attach to `job`'s active point marker: `(job, key, reason)`.
type FailedAttempt = (MeasureJob, PointKey, String);

/// One job on `exclusive`, given the [`job_time`] from its device's opening, in which it begins
/// points and each it begins runs to its end. Its frames are read until it reports its outcome,
/// it hangs (silent past [`hang_silence`] since its start or its last frame), residency wants
/// the device, or `shutdown` signals true, any of which kills it at once; its process
/// is then proven retired, and only then the device released. A preempted, shutdown, or
/// signal-interrupted job's attempts are returned, its process gone and every one it reported
/// read, for its owner to release, so normal preemption or shutdown does not count against a
/// point; a hung or crashed job's are not, as what it was inside hung or crashed, and its
/// active point's failure diagnostic is returned to record on the attempt marker.
async fn run_job<M: MeasuredMachine>(
    machine: &Arc<M>,
    mut exclusive: DeviceJob,
    shutdown: &mut watch::Receiver<bool>,
    mut on_progress: impl FnMut(MeasurementProgress),
) -> (JobEnd, Option<(MeasureJob, Vec<PointKey>)>, Option<FailedAttempt>) {
    if *shutdown.borrow() {
        return (
            JobEnd {
                outcome: JobOutcome::Shutdown,
                recorded: 0,
                probed: 0,
                opened: false,
            },
            None,
            None,
        );
    }
    if exclusive.check_preempted() {
        return (
            JobEnd {
                outcome: JobOutcome::Preempted,
                recorded: 0,
                probed: 0,
                opened: false,
            },
            None,
            None,
        );
    }
    let time = job_time();
    let started = {
        let machine = Arc::clone(machine);
        magnitude_service_utils::blocking::run(move || machine.start(time)).await
    };
    let StartedJob {
        job,
        mut frames,
        process,
    } = match started {
        Ok(started) => started,
        Err(error) => {
            let outcome = JobOutcome::Unstarted(format!("{error:#}"));
            return (JobEnd { outcome, recorded: 0, probed: 0, opened: false }, None, None);
        }
    };
    // Beside an idle resident model, the room it made is credited by the job's footprint.
    if let Some(process) = process.process() {
        exclusive.credit(process);
    }
    let started = tokio::time::Instant::now();
    // Every point the job reported attempting: those a killed job's markers may count.
    let mut attempted = Vec::new();
    // The point currently in flight (last `Attempting` not yet `Recorded`).
    let mut active_point: Option<PointKey> = None;
    // Whether the job reported opening the device.
    let mut opened = false;
    // The records the job reported storing.
    let mut recorded = 0;
    // Device-property probe completions reported by the job.
    let mut probed = 0;
    let outcome = loop {
        tokio::select! {
            biased;
            () = wait_shutdown(shutdown) => break Err(Killed::Shutdown),
            () = exclusive.preempted() => break Err(Killed::Preempted),
            frame = frames.recv() => {
                match frame {
                    Some(JobFrame::Attempting(key)) => {
                        tracing::info!(
                            elapsed_ms = u64::try_from(started.elapsed().as_millis())
                                .unwrap_or(u64::MAX),
                            configuration = ?key.configuration,
                            point = ?key.point,
                            "measurement attempting"
                        );
                        active_point = Some(key.clone());
                        attempted.push(key);
                    }
                    Some(JobFrame::Probed) => {
                        probed += 1;
                    }
                    Some(JobFrame::Opened) => {
                        tracing::info!(
                            elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
                            "measurement opened the device"
                        );
                        opened = true;
                    }
                    Some(JobFrame::Progress(progress)) => {
                        on_progress(contract_progress(progress));
                    }
                    Some(JobFrame::Recorded(key, record)) => {
                        recorded += 1;
                        if active_point.as_ref() == Some(&key) {
                            active_point = None;
                        }
                        log_record(&key, &record);
                    }
                    Some(JobFrame::Finished(outcome)) => break Ok(outcome),
                    None => break Ok(Err(JobLost("the job's reader ended".into()))),
                }
            }
            // Each frame ends the silence: a job is hung only once silent past its limit.
            () = tokio::time::sleep(hang_silence(opened)) => break Err(Killed::Hung),
        }
    };
    let hung_diagnostics = matches!(outcome, Err(Killed::Hung)).then(|| process.diagnostics());
    tracing::info!(
        elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        outcome = match &outcome {
            Ok(Ok(_)) => "reported",
            Ok(Err(_)) => "lost",
            Err(Killed::Hung) => "hung",
            Err(Killed::Preempted) => "preempted",
            Err(Killed::Shutdown) => "shutdown",
        },
        "measurement job ended"
    );
    let outcome = outcome.map(|outcome| {
        outcome.map_err(|lost| match process.diagnostics() {
            diagnostics if diagnostics.is_empty() => lost,
            diagnostics => JobLost(format!("{lost}; worker diagnostics: {diagnostics}")),
        })
    });
    // The device is released only once the process is proven gone, however long the kernel takes
    // to reap it, so no load or request starts beside a job still holding memory. The hold moves
    // with the retirement: a dropped wait detaches it, and the device stays held until it ends.
    // A process whose kill or reap the system refused keeps the device, and is tried again every
    // [`RETIREMENT_RETRY`], or at once when the device is wanted meanwhile, its outcome
    // standing until it is shown gone. Its failure to end is no failure of the job.
    let mut reported = matches!(outcome, Ok(Ok(_)));
    if outcome.is_ok() {
        exclusive.finished();
    }
    let job_failed = match &outcome {
        Ok(Ok(failures)) => failures.iter().any(MeasureFailure::fails_job),
        Ok(Err(_)) | Err(Killed::Hung | Killed::Shutdown) => true,
        Err(Killed::Preempted) => false,
    };
    if (recorded > 0 || probed > 0) && !job_failed {
        exclusive.progressed();
    }
    let mut retiring = (process, exclusive);
    let retired_exit = loop {
        let (process, exclusive) = retiring;
        let retired = magnitude_service_utils::blocking::run(move || {
            let retired = process.retire(reported);
            match retired {
                Ok(exit) => {
                    // The device is released, and with the room its footprint's credit, only now
                    // that no reused pid can be credited: a waiting share proceeds.
                    drop(exclusive);
                    Ok(exit)
                }
                Err((process, error)) => Err((process, exclusive, error)),
            }
        })
        .await;
        match retired {
            Ok(exit) => break exit,
            Err((process, mut exclusive, error)) => {
                tracing::error!(%error, "the measurement job could not be shown to have ended; it keeps the device and is tried again");
                // Asked to exit once already: it is stopped from here on.
                reported = false;
                tokio::select! {
                    () = tokio::time::sleep(RETIREMENT_RETRY) => {}
                    () = exclusive.preempted() => {}
                }
                retiring = (process, exclusive);
            }
        }
    };
    let killed = match outcome {
        // The worker lost its stream while the service is shutting down (for example a Unix
        // process-group `SIGTERM` that terminated the child before or concurrently with the
        // parent's signal task): treat as shutdown and release its attempts.
        Ok(Err(_)) if *shutdown.borrow() => Killed::Shutdown,
        // The worker was terminated by an external shutdown signal (`SIGTERM` or `SIGINT`) before
        // the parent observed shutdown: treat as preempted so its attempts are released.
        Ok(Err(_)) if retired_exit.interrupted => Killed::Preempted,
        Ok(outcome) => {
            let failed_attempt = match (&outcome, active_point) {
                (Err(lost), Some(key)) => Some((job, key, lost.0.clone())),
                _ => None,
            };
            return (
                JobEnd {
                    outcome: JobOutcome::Ended(outcome),
                    recorded,
                    probed,
                    opened,
                },
                None,
                failed_attempt,
            );
        }
        Err(killed) => killed,
    };
    // The process is gone, so its stream has ended: every attempt it reported, one its markers may
    // count, and every record it reported, which is stored, is read.
    while let Some(frame) = frames.recv().await {
        match frame {
            JobFrame::Attempting(key) => {
                active_point = Some(key.clone());
                attempted.push(key);
            }
            JobFrame::Probed => probed += 1,
            JobFrame::Opened => opened = true,
            JobFrame::Recorded(key, record) => {
                recorded += 1;
                if active_point.as_ref() == Some(&key) {
                    active_point = None;
                }
                log_record(&key, &record);
            }
            JobFrame::Progress(_) | JobFrame::Finished(_) => {}
        }
    }
    // A preempted or shutdown job says nothing of its points: their attempts are released. A hung
    // one hung in the point it was inside, whose attempt stays counted, as one that ended the job,
    // with its timeout and stderr diagnostics attached.
    let (outcome, released, failed_attempt) = match killed {
        Killed::Hung => {
            let limit = hang_silence(opened);
            let mut reason = format!("hung after {}s", limit.as_secs());
            if let Some(diagnostics) = hung_diagnostics
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                reason.push_str("; worker diagnostics: ");
                reason.push_str(diagnostics);
            }
            let failed_attempt = active_point
                .as_ref()
                .map(|key| (job, key.clone(), reason.clone()));
            (
                JobOutcome::Hung {
                    reason,
                    point: active_point,
                },
                false,
                failed_attempt,
            )
        }
        Killed::Preempted => (JobOutcome::Preempted, true, None),
        Killed::Shutdown => (JobOutcome::Shutdown, true, None),
    };
    (
        JobEnd {
            outcome,
            recorded,
            probed,
            opened,
        },
        released.then_some((job, attempted)),
        failed_attempt,
    )
}

fn log_record(key: &PointKey, record: &Record) {
    tracing::info!(key = ?key, record = ?record, "measurement recorded");
}

/// `time` in milliseconds since the Unix epoch, as the contract states times. A system clock
/// set before the epoch cannot state it: that is reported, and the time reads as the epoch.
fn epoch_millis(time: std::time::SystemTime) -> u64 {
    match time.duration_since(std::time::UNIX_EPOCH) {
        Ok(since) => u64::try_from(since.as_millis()).unwrap_or(u64::MAX),
        Err(error) => {
            tracing::error!(%error, "the system clock is set before the Unix epoch");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device_lock::IdleResident;
    use magnitude_service_contracts::models::ModelInstanceId;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// What the scripted jobs left stored, its stage alone, or that stage published unavailable.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Scripted {
        Stored(Stage),
        Unavailable,
    }

    impl StoredRecords for Scripted {
        fn stage(&self) -> Stage {
            match self {
                Self::Stored(stage) => *stage,
                Self::Unavailable => Stage::Settled,
            }
        }

        fn unavailable(&self, _: String) -> Self {
            Self::Unavailable
        }

        fn unavailable_reason(&self) -> Option<&str> {
            match self {
                Self::Stored(_) => None,
                Self::Unavailable => Some("unavailable"),
            }
        }
    }

    const PENDING: Scripted = Scripted::Stored(Stage::Unmeasured);
    const REFINING: Scripted = Scripted::Stored(Stage::Refining);
    const COMPLETE: Scripted = Scripted::Stored(Stage::Settled);
    const UNAVAILABLE: Scripted = Scripted::Unavailable;

    /// A machine whose jobs are scripted: each start hands out the next job's frames, and
    /// `stored` reads what the jobs left.
    struct ScriptedMachine {
        jobs: Mutex<Vec<StartedJob>>,
        stored: Mutex<Scripted>,
        /// What the reads find, one each, in order; the last stands after them.
        reads: Mutex<std::collections::VecDeque<Scripted>>,
        started: AtomicUsize,
        /// The time each job was given.
        given: Mutex<Vec<Duration>>,
        /// Every killed job's released attempts.
        released: Mutex<Vec<(MeasureJob, Vec<PointKey>)>>,
        /// Every hung or crashed job's recorded failure diagnostic.
        recorded_failures: Mutex<Vec<(MeasureJob, PointKey, String)>>,
        /// How many releases are refused before one succeeds.
        refusals: AtomicUsize,
        /// Each job's start and what a resident model beside it was asked, in order.
        log: Arc<Mutex<Vec<String>>>,
        /// Optional gate that pauses `MeasuredMachine::room()` until released, signaling
        /// entry on the first channel and blocking on the second.
        room_gate: Mutex<Option<(tokio::sync::oneshot::Sender<()>, std::sync::mpsc::Receiver<()>)>>,
    }

    impl ScriptedMachine {
        fn new(jobs: Vec<StartedJob>, reads: Vec<Scripted>) -> Arc<Self> {
            Arc::new(Self {
                jobs: Mutex::new(jobs),
                stored: Mutex::new(PENDING),
                reads: Mutex::new(reads.into()),
                started: AtomicUsize::new(0),
                given: Mutex::new(Vec::new()),
                released: Mutex::new(Vec::new()),
                recorded_failures: Mutex::new(Vec::new()),
                refusals: AtomicUsize::new(0),
                log: Arc::default(),
                room_gate: Mutex::new(None),
            })
        }

        fn log(&self) -> Vec<String> {
            self.log.lock().unwrap().clone()
        }
    }

    /// What every scripted job lays out at most.
    const SCRATCH: u64 = 4096;

    /// An idle resident model that answers each claim with `answer`, logging what it is asked.
    struct ScriptedRoom {
        answer: RoomAnswer,
        log: Arc<Mutex<Vec<String>>>,
    }

    impl ResidentRoom for ScriptedRoom {
        fn claim(&self, bytes: u64) -> futures_util::future::BoxFuture<'static, Result<RoomAnswer, RequestError>> {
            self.log.lock().unwrap().push(format!("claim {bytes}"));
            let answer = self.answer;
            Box::pin(async move { Ok(answer) })
        }

        fn release(&self) {
            self.log.lock().unwrap().push("release".into());
        }

        fn reprice(&self) {
            self.log.lock().unwrap().push("reprice".into());
        }
    }

    /// `machine`'s idle resident model, answering each claim with `answer`.
    fn room(machine: &ScriptedMachine, answer: RoomAnswer) -> IdleResident {
        IdleResident {
            instance: ModelInstanceId("resident".to_owned()),
            room: Arc::new(ScriptedRoom {
                answer,
                log: Arc::clone(&machine.log),
            }),
        }
    }

    impl MeasuredMachine for ScriptedMachine {
        type Stored = Scripted;

        fn stored(&self) -> Scripted {
            if let Some(read) = self.reads.lock().unwrap().pop_front() {
                *self.stored.lock().unwrap() = read;
            }
            *self.stored.lock().unwrap()
        }

        fn start(&self, time: Duration) -> anyhow::Result<StartedJob> {
            self.started.fetch_add(1, Ordering::SeqCst);
            self.log.lock().unwrap().push("start".into());
            self.given.lock().unwrap().push(time);
            // Past its script, a job fails to start, as one whose worker cannot be spawned.
            let mut jobs = self.jobs.lock().unwrap();
            anyhow::ensure!(!jobs.is_empty(), "no job is scripted");
            Ok(jobs.remove(0))
        }

        fn release_killed(&self, job: MeasureJob, keys: &[PointKey]) -> anyhow::Result<()> {
            let refused = self.refusals.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1)).is_ok();
            anyhow::ensure!(!refused, "the scripted store refuses the release");
            self.released.lock().unwrap().push((job, keys.to_vec()));
            Ok(())
        }

        fn record_failure(&self, job: MeasureJob, key: &PointKey, reason: &str) -> anyhow::Result<()> {
            self.recorded_failures
                .lock()
                .unwrap()
                .push((job, key.clone(), reason.to_owned()));
            Ok(())
        }

        fn room(&self) -> anyhow::Result<u64> {
            if let Some((entered, release)) = self.room_gate.lock().unwrap().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            Ok(SCRATCH)
        }
    }

    /// A process that records how it was retired, and whose stream ends as it retires, as a real
    /// one's ends once the process is gone.
    struct RecordedProcess {
        retired: Arc<Mutex<Option<bool>>>,
        interrupted: bool,
        _stream: mpsc::Sender<JobFrame>,
    }

    impl JobProcess for RecordedProcess {
        fn retire(self: Box<Self>, reported: bool) -> Result<RetiredProcess, (Box<dyn JobProcess>, std::io::Error)> {
            *self.retired.lock().unwrap() = Some(reported);
            Ok(RetiredProcess {
                interrupted: self.interrupted,
            })
        }

        fn diagnostics(&self) -> String {
            String::new()
        }
    }

    /// A job that opens the device, then reports `frames` and keeps its stream open until its
    /// process retires, with how it was retired, and what sends it more frames while it runs.
    fn job(frames: Vec<JobFrame>) -> (StartedJob, Arc<Mutex<Option<bool>>>, mpsc::WeakSender<JobFrame>) {
        unopened(std::iter::once(JobFrame::Opened).chain(frames).collect())
    }

    /// A job as [`job`]'s that does not open the device first: one still opening it, or that
    /// could not.
    fn unopened(
        frames: Vec<JobFrame>,
    ) -> (StartedJob, Arc<Mutex<Option<bool>>>, mpsc::WeakSender<JobFrame>) {
        let (sender, receiver) = mpsc::channel(8);
        for frame in frames {
            assert!(sender.try_send(frame).is_ok());
        }
        let retired = Arc::new(Mutex::new(None));
        let more = sender.downgrade();
        (
            StartedJob {
                job: MeasureJob(7),
                frames: receiver,
                process: Box::new(RecordedProcess {
                    retired: Arc::clone(&retired),
                    interrupted: false,
                    _stream: sender,
                }),
            },
            retired,
            more,
        )
    }

    async fn settle() {
        for _ in 0..64 {
            tokio::task::yield_now().await;
        }
    }

    /// The times `machine` gave its jobs, once `count` of them started: a job starts on the
    /// blocking pool after the status reads measuring.
    fn given(machine: &ScriptedMachine, count: usize) -> Vec<Duration> {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while machine.given.lock().unwrap().len() < count && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        machine.given.lock().unwrap().clone()
    }

    /// How the process was retired, once its retirement, on the blocking pool, has run.
    fn retirement(retired: &Mutex<Option<bool>>) -> Option<bool> {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while retired.lock().unwrap().is_none() && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        *retired.lock().unwrap()
    }

    /// A process the system refuses to show gone `refusals` times before it does, recording how
    /// it was last retired.
    struct RefusingProcess {
        refusals: Arc<AtomicUsize>,
        retired: Arc<Mutex<Option<bool>>>,
        _stream: mpsc::Sender<JobFrame>,
    }

    impl JobProcess for RefusingProcess {
        fn retire(self: Box<Self>, reported: bool) -> Result<RetiredProcess, (Box<dyn JobProcess>, std::io::Error)> {
            *self.retired.lock().unwrap() = Some(reported);
            match self.refusals.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| left.checked_sub(1)) {
                Ok(_) => Err((self, std::io::Error::other("the system will not show the process gone"))),
                Err(_) => Ok(RetiredProcess::default()),
            }
        }

        fn diagnostics(&self) -> String {
            String::new()
        }
    }

    /// A service that does not shut down during the test.
    fn unstopped() -> watch::Receiver<bool> {
        watch::channel(false).1
    }

    /// A job whose end the system will not show keeps the device and is tried again every
    /// [`RETIREMENT_RETRY`], not on a failure's backoff: no failure is published, and once it is
    /// shown gone its own end stands, here what it stored.
    #[tokio::test(start_paused = true)]
    async fn an_unretired_job_is_retried_on_its_own_clock_and_keeps_its_end() {
        let (sender, frames) = mpsc::channel(8);
        assert!(sender.try_send(JobFrame::Finished(Ok(Vec::new()))).is_ok());
        let refusals = Arc::new(AtomicUsize::new(2));
        let retired = Arc::new(Mutex::new(None));
        let process = RefusingProcess { refusals: Arc::clone(&refusals), retired: Arc::clone(&retired), _stream: sender };
        let running = StartedJob { job: MeasureJob(7), frames, process: Box::new(process) };
        let machine = ScriptedMachine::new(vec![running], vec![COMPLETE]);
        let device = DeviceLock::default();
        let begun = tokio::time::Instant::now();
        let mut status = start(machine.clone(), PENDING, device.clone(), settled(), unstopped()).0;
        let ended = status
            .wait_for(|status| matches!(status.state, MeasurementState::Measured | MeasurementState::Failed { .. }))
            .await
            .unwrap()
            .clone();
        assert_eq!(ended.state, MeasurementState::Measured, "an unretired job is no failure");
        assert_eq!(refusals.load(Ordering::SeqCst), 0, "tried until shown gone");
        assert_eq!(*retired.lock().unwrap(), Some(false), "tried again as a stop");
        assert!(begun.elapsed() < FIRST_RETRY, "retried on its own clock, not the failure backoff");
        assert!(device.try_job().is_some(), "the device is released once the job is shown gone");
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
    }

    /// A job is given the job's time, and is killed only as hung: silent [`POINT_LIMIT`] since
    /// its last frame, however long it ran with frames coming. The attempts of a hung job count,
    /// as what it was inside hung, and it fails with a retry, while everything else (here the
    /// test itself, and the status it reads) goes on.
    #[tokio::test(start_paused = true)]
    async fn a_job_is_killed_only_once_it_falls_silent() {
        let (running, retired, frames) = job(Vec::new());
        let machine = ScriptedMachine::new(vec![running], Vec::new());
        let mut status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Measuring { .. }))
            .await
            .unwrap();
        assert_eq!(given(&machine, 1), [job_time()]);
        // Each frame within a point's limit of the last keeps it running, far past its time.
        let tick = POINT_LIMIT - Duration::from_secs(1);
        for point in 0..7 {
            tokio::time::sleep(tick).await;
            frames
                .upgrade()
                .expect("the job runs")
                .send(JobFrame::Attempting(key(&point.to_string())))
                .await
                .unwrap();
            settle().await;
        }
        assert_eq!(*retired.lock().unwrap(), None, "killed before it hung");
        let silent = tokio::time::Instant::now();
        let failed = status
            .wait_for(|status| matches!(status.state, MeasurementState::Failed { .. }))
            .await
            .unwrap()
            .clone();
        assert_eq!(failed.measurements, PENDING);
        assert!(silent.elapsed() >= POINT_LIMIT, "killed only once silent its limit");
        assert_eq!(retirement(&retired), Some(false), "the hung job is killed");
        assert!(machine.released.lock().unwrap().is_empty(), "a hung job's attempts count");
    }

    /// A preempted job's attempts that cannot be released hold off the next job, which would
    /// count them against their points: it starts only once they are released.
    #[tokio::test(start_paused = true)]
    async fn a_preempted_jobs_unreleased_attempts_hold_off_the_next_job() {
        let (preempted, _, _preempted) = job(vec![JobFrame::Attempting(key("probe"))]);
        let (finishing, _, _finished) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![preempted, finishing], vec![PENDING, COMPLETE]);
        machine.refusals.store(2, Ordering::SeqCst);
        let device = DeviceLock::default();
        let mut status = start(machine.clone(), PENDING, device.clone(), settled(), unstopped()).0;
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Measuring { .. }))
            .await
            .unwrap();
        settle().await;
        drop(device.share().await);
        status.wait_for(|status| matches!(status.state, MeasurementState::Failed { .. })).await.unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 1, "no job starts beside unreleased attempts");
        status.wait_for(|status| status.measurements == COMPLETE).await.unwrap();
        assert_eq!(*machine.released.lock().unwrap(), [(MeasureJob(7), vec![key("probe")])]);
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
    }

    /// A job that hangs after storing records keeps them, published, and the attempt it hung in
    /// counts: it failed, and the next job follows on the failures' backoff.
    #[tokio::test(start_paused = true)]
    async fn a_job_that_hangs_after_storing_keeps_its_records_and_fails() {
        let record = Record::Measured(seismic::measure::Timing { median: 1e-3, interval: None, samples: 1 });
        let (hung, _, _hung) = job(vec![
            JobFrame::Attempting(key("probe")),
            JobFrame::Recorded(key("probe"), record),
            JobFrame::Attempting(key("launch")),
        ]);
        let (finishing, _, _finished) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![hung, finishing], vec![REFINING, COMPLETE]);
        let began = tokio::time::Instant::now();
        let mut status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        let refining = status.wait_for(|status| status.measurements == REFINING).await.unwrap().clone();
        assert_eq!(refining.state, MeasurementState::Measured, "what it stored stands");
        status.wait_for(|status| status.measurements == COMPLETE).await.unwrap();
        assert!(machine.released.lock().unwrap().is_empty(), "the attempt it hung in counts");
        assert!(
            began.elapsed() >= POINT_LIMIT + FIRST_RETRY,
            "the next job followed on the failures' backoff"
        );
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
    }

    /// A failed job is retried after at least twice as long as it ran, so a job that fails every
    /// time occupies the device at most a third of the time.
    #[tokio::test(start_paused = true)]
    async fn a_failed_job_is_retried_after_twice_its_running_time() {
        let (silent, _, _open) = job(Vec::new());
        let (finishing, _, _finished) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![silent, finishing], vec![PENDING, COMPLETE]);
        let mut status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Failed { .. }))
            .await
            .unwrap();
        tokio::time::sleep(POINT_LIMIT * 2 - Duration::from_secs(1)).await;
        settle().await;
        assert_eq!(
            machine.started.load(Ordering::SeqCst),
            1,
            "retried too soon"
        );
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
    }

    /// A job ending with a failed point still publishes what it stored, and its reported
    /// process is left to exit.
    #[tokio::test(start_paused = true)]
    async fn a_failed_key_does_not_stop_the_others() {
        let failure = MeasureFailure::Attempt {
            reason: "read-only cache".into(),
        };
        let (reported, retired, _open) = job(vec![JobFrame::Finished(Ok(vec![failure]))]);
        let machine = ScriptedMachine::new(vec![reported], vec![COMPLETE]);
        let mut status = start(machine, PENDING, DeviceLock::default(), settled(), unstopped()).0;
        let measured = status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap()
            .clone();
        assert_eq!(measured.measurements, COMPLETE);
        assert_eq!(
            retirement(&retired),
            Some(true),
            "a reported job is left to exit"
        );
    }

    /// The job never starts while residency shares the device, and starts once the share ends.
    #[tokio::test(start_paused = true)]
    async fn the_job_defers_while_a_model_is_resident() {
        let (reported, _, _open) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![reported], vec![COMPLETE]);
        let device = DeviceLock::default();
        let resident = device.try_share().unwrap();
        let mut status = start(machine.clone(), PENDING, device, settled(), unstopped()).0;
        tokio::time::sleep(FIRST_RETRY * 3).await;
        settle().await;
        assert_eq!(machine.started.load(Ordering::SeqCst), 0);
        assert_eq!(status.borrow().state, MeasurementState::Unmeasured);
        drop(resident);
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
    }

    /// A model resident and idle does not defer the job: its worker is asked for the job's room
    /// before the job starts, the room is released once the job ends, and what the job stored
    /// reprices the model. The share stays the model's throughout.
    #[tokio::test(start_paused = true)]
    async fn a_job_runs_beside_an_idle_resident_model_in_the_room_it_made() {
        let record = Record::Measured(seismic::measure::Timing {
            median: 1e-3,
            interval: None,
            samples: 1,
        });
        let (reported, _, _open) = job(vec![
            JobFrame::Recorded(key("probe"), record),
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        let machine = ScriptedMachine::new(vec![reported], vec![COMPLETE]);
        let device = DeviceLock::default();
        let _resident = device.try_share().unwrap();
        device.resident_idle(Some(room(&machine, RoomAnswer::Made)));
        let mut status = start(machine.clone(), PENDING, device.clone(), settled(), unstopped()).0;
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(
            machine.log(),
            [format!("claim {SCRATCH}"), "start".into(), "release".into(), "reprice".into()]
        );
        assert!(device.try_job().is_none(), "the resident model still shares the device");
    }

    /// A request for the idle model the job runs beside preempts it as a load does: the job is
    /// killed at once and its attempts released, its room released and what it stored reprices
    /// the model, and the state is what is stored, those records among it. The next job runs once
    /// the model is idle again.
    #[tokio::test(start_paused = true)]
    async fn a_request_for_the_idle_model_preempts_the_job() {
        let record = Record::Measured(seismic::measure::Timing {
            median: 1e-3,
            interval: None,
            samples: 1,
        });
        let (running, retired, _open) = job(vec![
            JobFrame::Attempting(key("probe")),
            JobFrame::Recorded(key("probe"), record),
            JobFrame::Attempting(key("launch")),
        ]);
        let (finishing, _, _finished) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![running, finishing], vec![REFINING, COMPLETE]);
        let device = DeviceLock::default();
        let _resident = device.try_share().unwrap();
        let idle = room(&machine, RoomAnswer::Made);
        device.resident_idle(Some(idle.clone()));
        let mut status = start(machine.clone(), PENDING, device.clone(), settled(), unstopped()).0;
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Measuring { .. }))
            .await
            .unwrap();
        settle().await;
        // A request leases the model, and is served once admitted: by then the job's process has
        // been killed, so no point it times overlaps the request.
        device.resident_leased();
        device.admit_request().await;
        assert_eq!(*retired.lock().unwrap(), Some(false), "the job was killed before the request was served");
        status
            .wait_for(|status| status.state == MeasurementState::Measured && status.measurements == REFINING)
            .await
            .unwrap();
        settle().await;
        assert_eq!(
            *machine.released.lock().unwrap(),
            [(MeasureJob(7), vec![key("probe"), key("launch")])],
            "every attempt the job reported is released"
        );
        assert_eq!(
            machine.log(),
            [format!("claim {SCRATCH}"), "start".into(), "release".into(), "reprice".into()]
        );
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
        // The request ended.
        device.resident_idle(Some(idle));
        status
            .wait_for(|status| status.measurements == COMPLETE)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
    }

    /// A resident model that cannot make the job's room is not measured beside: the job waits
    /// for it to change, and runs with the device to itself once the model's share ends.
    #[tokio::test(start_paused = true)]
    async fn a_job_the_resident_model_has_no_room_for_waits_for_it() {
        let (reported, _, _open) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![reported], vec![COMPLETE]);
        let device = DeviceLock::default();
        let resident = device.try_share().unwrap();
        device.resident_idle(Some(room(&machine, RoomAnswer::Refused(RoomRefusal::Short { bytes: SCRATCH }))));
        let mut status = start(machine.clone(), PENDING, device.clone(), settled(), unstopped()).0;
        tokio::time::sleep(FIRST_RETRY * 3).await;
        settle().await;
        assert_eq!(machine.started.load(Ordering::SeqCst), 0);
        assert_eq!(machine.log(), [format!("claim {SCRATCH}"), "release".to_owned()]);
        // The model is released.
        device.resident_idle(None);
        drop(resident);
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
    }

    /// An assessment pool that is settled for good.
    fn settled() -> watch::Receiver<bool> {
        watch::channel(true).1
    }

    /// The job never starts while the assessment pool works the device, and starts once it
    /// settles.
    #[tokio::test(start_paused = true)]
    async fn the_job_defers_while_the_assessment_pool_works() {
        let (reported, _, _open) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![reported], vec![COMPLETE]);
        let (settling, settled) = watch::channel(false);
        let mut status = start(machine.clone(), PENDING, DeviceLock::default(), settled, unstopped()).0;
        tokio::time::sleep(FIRST_RETRY * 3).await;
        settle().await;
        assert_eq!(machine.started.load(Ordering::SeqCst), 0);
        settling.send_replace(true);
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
    }

    /// A foreground load waiting on pending standing figures (`demand_measurement`) must not
    /// deadlock behind an unsettled background assessment pool (which the foreground load itself
    /// pauses): the measurement job starts immediately and finishes while `settled` stays false.
    #[tokio::test(start_paused = true)]
    async fn foreground_demand_bypasses_unsettled_pool_and_measures_immediately() {
        let (reported, _, _open) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![reported], vec![COMPLETE]);
        let device = DeviceLock::default();
        let (_settling, settled) = watch::channel(false);
        let mut status = start(machine.clone(), PENDING, device.clone(), settled, unstopped()).0;

        // Without foreground demand, background measurement still defers while unsettled.
        tokio::time::sleep(FIRST_RETRY * 3).await;
        settle().await;
        assert_eq!(machine.started.load(Ordering::SeqCst), 0);

        // Once a foreground load registers demand, measurement runs immediately even though
        // `settled` never becomes true.
        let _demand = device.demand_measurement();
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
    }

    /// When a job fails while the assessment pool is unsettled, a subsequent foreground
    /// `demand_measurement()` must wake both `retry()` backoff and the unsettled-pool gate on the
    /// next loop iteration without losing the wakeup.
    #[tokio::test(start_paused = true)]
    async fn foreground_demand_survives_failed_job_retry_while_pool_unsettled() {
        let (failed, _, _open1) = job(vec![JobFrame::Finished(Ok(vec![MeasureFailure::Busy {
            reason: "transient busy".into(),
        }]))]);
        let (succeeded, _, _open2) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![failed, succeeded], vec![PENDING, COMPLETE]);
        let device = DeviceLock::default();
        let (_settling, settled) = watch::channel(false);
        let mut status = start(machine.clone(), PENDING, device.clone(), settled, unstopped()).0;

        let demand1 = device.demand_measurement();
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Failed { .. }))
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
        drop(demand1);

        // Retry wakes immediately on a fresh foreground demand and bypasses the unsettled gate.
        let _demand2 = device.demand_measurement();
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
    }

    /// A point key of the scripted jobs.
    fn key(name: &str) -> PointKey {
        PointKey {
            subject: seismic::PointSubject::executor(&seismic::Identity {
                physical: seismic::PhysicalIdentity::Uuid([3; 16]),
                backend: seismic::BackendName::Vulkan,
                driver: "580".into(),
            }),
            kernels: Vec::new(),
            configuration: Default::default(),
            point: [(name.to_owned(), 1)].into(),
        }
    }

    /// A load during a job preempts it: the job is killed at once and its attempts released,
    /// not counted; the load gets the device without waiting for the job's time to end, and the
    /// state goes back to `Unmeasured`, not `Failed`. The next job runs once the load's share
    /// ends.
    #[tokio::test(start_paused = true)]
    async fn a_load_during_a_job_preempts_it() {
        let (running, retired, _open) = job(vec![
            JobFrame::Attempting(key("launch")),
            JobFrame::Attempting(key("history")),
        ]);
        let (finishing, _, _finished) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![running, finishing], vec![PENDING, COMPLETE]);
        let device = DeviceLock::default();
        let mut status = start(machine.clone(), PENDING, device.clone(), settled(), unstopped()).0;
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Measuring { .. }))
            .await
            .unwrap();
        settle().await;
        let asked = tokio::time::Instant::now();
        let share = device.share().await;
        assert!(
            asked.elapsed() < job_time(),
            "the load waited for the job's time to end"
        );
        assert_eq!(retirement(&retired), Some(false), "the job is killed");
        status
            .wait_for(|status| status.state == MeasurementState::Unmeasured)
            .await
            .unwrap();
        settle().await;
        assert_eq!(
            *machine.released.lock().unwrap(),
            [(MeasureJob(7), vec![key("launch"), key("history")])],
            "every attempt the job reported is released"
        );
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
        drop(share);
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
    }

    /// Measured costs that are still refining keep the state measured through every job that
    /// refines them, one that fails included, until every point is stored.
    #[tokio::test(start_paused = true)]
    async fn jobs_refining_measured_costs_leave_them_measured() {
        let record = Record::Measured(seismic::measure::Timing {
            median: 1e-3,
            interval: None,
            samples: 1,
        });
        let (failing, _, _failing) = job(vec![JobFrame::Finished(Ok(Vec::new()))]);
        let (refining, _, _refining) = job(vec![
            JobFrame::Recorded(key("deep"), record),
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        let machine = ScriptedMachine::new(vec![failing, refining], vec![REFINING, COMPLETE]);
        let status = start(machine.clone(), REFINING, DeviceLock::default(), settled(), unstopped()).0;
        assert_eq!(status.borrow().state, MeasurementState::Measured);
        let mut seen = status.clone();
        let states = tokio::spawn(async move {
            let mut states = Vec::new();
            while seen.changed().await.is_ok() {
                let status = seen.borrow_and_update().clone();
                states.push(status.state);
                if status.measurements == COMPLETE {
                    break;
                }
            }
            states
        })
        .await
        .unwrap();
        assert!(
            states
                .iter()
                .all(|state| *state == MeasurementState::Measured),
            "{states:?}"
        );
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
    }

    /// States `status` publishes until what it publishes is `last`, as a collector of them.
    fn states_until(
        status: &watch::Receiver<MeasurementStatus<Scripted>>,
        last: Scripted,
    ) -> tokio::task::JoinHandle<Vec<MeasurementStatus<Scripted>>> {
        let mut seen = status.clone();
        tokio::spawn(async move {
            let mut states = Vec::new();
            while seen.changed().await.is_ok() {
                let status = seen.borrow_and_update().clone();
                let ended = status.measurements == last;
                states.push(status);
                if ended {
                    break;
                }
            }
            states
        })
    }

    /// A slow opening (a cold compile, a slow disk) within [`OPENING_LIMIT`] is waited for: the
    /// job is not killed, and once it opens the device its records are published. Nothing is
    /// published unavailable.
    #[tokio::test(start_paused = true)]
    async fn a_slow_opening_within_its_limit_is_waited_for() {
        let record = Record::Measured(seismic::measure::Timing { median: 1e-3, interval: None, samples: 1 });
        let (slow, retired, frames) = unopened(Vec::new());
        let machine = ScriptedMachine::new(vec![slow], vec![COMPLETE]);
        let status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        let states = states_until(&status, COMPLETE);
        tokio::time::sleep(OPENING_LIMIT - Duration::from_secs(1)).await;
        let frames = frames.upgrade().expect("the job is still opening");
        for frame in [JobFrame::Opened, JobFrame::Recorded(key("probe"), record), JobFrame::Finished(Ok(Vec::new()))] {
            frames.send(frame).await.unwrap();
        }
        drop(frames);
        let states = states.await.unwrap();
        assert!(states.iter().all(|status| status.measurements != UNAVAILABLE), "{:?}", states.iter().map(|status| status.measurements).collect::<Vec<_>>());
        assert_eq!(states.last().unwrap().state, MeasurementState::Measured);
        assert_eq!(retirement(&retired), Some(true), "the job reported, and is left to exit");
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
    }

    /// An opening that hangs is killed at [`OPENING_LIMIT`], as a job that could not open the
    /// device: after [`UNOPENED_JOBS`] in a row, what is stored is published unavailable, so
    /// every model counts as measured, while the jobs go on. Nothing is released.
    #[tokio::test(start_paused = true)]
    async fn an_opening_that_hangs_is_published_unavailable() {
        let hung: Vec<_> = (0..UNOPENED_JOBS).map(|_| unopened(Vec::new())).collect();
        let retired: Vec<_> = hung.iter().map(|(_, retired, _)| Arc::clone(retired)).collect();
        let (jobs, _streams): (Vec<_>, Vec<_>) = hung.into_iter().map(|(job, _, stream)| (job, stream)).unzip();
        let machine = ScriptedMachine::new(jobs, vec![PENDING]);
        let began = tokio::time::Instant::now();
        let mut status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        let ended = status.wait_for(|status| status.measurements == UNAVAILABLE).await.unwrap().clone();
        assert_eq!(ended.state, MeasurementState::Measured, "onboarding counts every model measured");
        assert!(began.elapsed() >= OPENING_LIMIT * UNOPENED_JOBS, "each opening was given its limit");
        assert_eq!(machine.started.load(Ordering::SeqCst), UNOPENED_JOBS as usize);
        assert!(retired.iter().all(|retired| retirement(retired) == Some(false)), "each hung job is killed");
        assert!(machine.released.lock().unwrap().is_empty(), "a hung job's attempts count");
    }

    /// Two jobs that fail to open the device publish what is stored unavailable; the jobs go on
    /// at the failures' backoff, and the first that opens the device publishes its records.
    #[tokio::test(start_paused = true)]
    async fn a_device_that_could_not_be_opened_is_measured_once_it_opens() {
        let failure = || unopened(vec![JobFrame::Finished(Ok(vec![MeasureFailure::Machine { reason: "no device".into() }]))]);
        let ((first, _, _a), (second, _, _b)) = (failure(), failure());
        let record = Record::Measured(seismic::measure::Timing { median: 1e-3, interval: None, samples: 1 });
        let (third, _, _c) = job(vec![JobFrame::Recorded(key("probe"), record), JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![first, second, third], vec![PENDING, PENDING, COMPLETE]);
        let mut status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        let states = states_until(&status, COMPLETE);
        status.wait_for(|status| matches!(status.state, MeasurementState::Failed { .. })).await.unwrap();
        let unavailable = status.wait_for(|status| status.measurements == UNAVAILABLE).await.unwrap().clone();
        assert_eq!(unavailable.state, MeasurementState::Measured);
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
        let states = states.await.unwrap();
        let last = states.last().unwrap();
        assert_eq!((&last.state, last.measurements), (&MeasurementState::Measured, COMPLETE));
        assert!(
            states.iter().skip_while(|status| status.measurements != UNAVAILABLE).all(|status| status.state == MeasurementState::Measured),
            "the retry after it leaves every model measured"
        );
        assert_eq!(machine.started.load(Ordering::SeqCst), 3);
    }

    /// A device out of memory, as another process holds it, refuses two openings as busy: they
    /// are retried on the failures' backoff and never counted, so nothing is published
    /// unavailable, and the job that opens it once the memory is free measures.
    #[tokio::test(start_paused = true)]
    async fn a_busy_device_is_retried_and_never_published_unavailable() {
        let busy = || unopened(vec![JobFrame::Finished(Ok(vec![MeasureFailure::Busy { reason: "out of memory".into() }]))]);
        let ((first, _, _a), (second, _, _b)) = (busy(), busy());
        let record = Record::Measured(seismic::measure::Timing { median: 1e-3, interval: None, samples: 1 });
        let (third, _, _c) = job(vec![JobFrame::Recorded(key("probe"), record), JobFrame::Finished(Ok(Vec::new()))]);
        let machine = ScriptedMachine::new(vec![first, second, third], vec![PENDING, PENDING, COMPLETE]);
        let began = tokio::time::Instant::now();
        let status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        let states = states_until(&status, COMPLETE).await.unwrap();
        assert!(states.iter().all(|status| status.measurements != UNAVAILABLE), "{:?}", states.iter().map(|status| status.measurements).collect::<Vec<_>>());
        assert!(states.iter().any(|status| matches!(status.state, MeasurementState::Failed { .. })), "each busy job shows failed");
        assert_eq!(states.last().unwrap().state, MeasurementState::Measured);
        assert_eq!(machine.started.load(Ordering::SeqCst), 3);
        let elapsed = began.elapsed();
        assert!(elapsed >= FIRST_RETRY * 3 && elapsed < LAST_RETRY, "retried on the failures' backoff: {elapsed:?}");
    }

    /// Measurements stored at start leave nothing to measure.
    #[tokio::test(start_paused = true)]
    async fn a_start_with_everything_stored_runs_no_job() {
        let machine = ScriptedMachine::new(Vec::new(), Vec::new());
        let status = start(machine.clone(), COMPLETE, DeviceLock::default(), settled(), unstopped()).0;
        settle().await;
        assert_eq!(status.borrow().state, MeasurementState::Measured);
        assert_eq!(machine.started.load(Ordering::SeqCst), 0);
    }

    /// Standing progress frames update `MeasurementState::Measuring` with real phase transitions
    /// and completion counts while the benchmark runs.
    #[tokio::test(start_paused = true)]
    async fn progress_frames_publish_phase_and_completion() {
        let (running, _, frames) = job(Vec::new());
        let machine = ScriptedMachine::new(vec![running], vec![COMPLETE]);
        let mut status = start(machine.clone(), PENDING, DeviceLock::default(), settled(), unstopped()).0;
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Measuring { .. }))
            .await
            .unwrap();
        let tx = frames.upgrade().expect("the job runs");
        tx.send(JobFrame::Progress(EngineMeasurementProgress {
            completed: 0,
            total: 100,
            phase: EngineMeasurementPhase::Baseline,
        }))
        .await
        .unwrap();
        status
            .wait_for(|status| {
                status.state
                    == MeasurementState::Measuring {
                        progress: Some(MeasurementProgress {
                            completed: 0,
                            total: 100,
                            phase: MeasurementPhase::Baseline,
                        }),
                    }
            })
            .await
            .unwrap();
        // Phase transitions publish immediately even without waiting for the throttle interval.
        tx.send(JobFrame::Progress(EngineMeasurementProgress {
            completed: 15,
            total: 100,
            phase: EngineMeasurementPhase::MemoryAndStorage,
        }))
        .await
        .unwrap();
        status
            .wait_for(|status| {
                status.state
                    == MeasurementState::Measuring {
                        progress: Some(MeasurementProgress {
                            completed: 15,
                            total: 100,
                            phase: MeasurementPhase::MemoryAndStorage,
                        }),
                    }
            })
            .await
            .unwrap();
        tx.send(JobFrame::Finished(Ok(Vec::new()))).await.unwrap();
        status
            .wait_for(|status| status.state == MeasurementState::Measured)
            .await
            .unwrap();
    }

    /// A clean service shutdown while a measurement job is mid-point retires the worker, releases
    /// every reported attempt marker so the shutdown cannot poison the point, and exits the owner
    /// cleanly without starting another job.
    #[tokio::test(start_paused = true)]
    async fn a_clean_shutdown_retires_the_job_and_releases_its_attempts() {
        let (running_job, retired, _open) = job(vec![JobFrame::Attempting(key("converted"))]);
        let machine = ScriptedMachine::new(vec![running_job], vec![PENDING]);
        let device = DeviceLock::default();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (mut status, owner) = start(machine.clone(), PENDING, device.clone(), settled(), shutdown_rx);
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Measuring { .. }))
            .await
            .unwrap();
        assert_eq!(given(&machine, 1), [job_time()]);
        settle().await;
        shutdown_tx.send_replace(true);
        owner.ended().await;
        assert_eq!(retirement(&retired), Some(false), "the job is stopped on shutdown");
        assert_eq!(
            *machine.released.lock().unwrap(),
            [(MeasureJob(7), vec![key("converted")])],
            "every attempt in progress is released on clean shutdown"
        );
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);
        assert!(device.try_job().is_some(), "the device is released once retired");
    }

    /// Repeated clean service shutdowns while measuring the same point release every job's
    /// attempt and never leave an uncredited failure behind.
    #[tokio::test(start_paused = true)]
    async fn repeated_clean_shutdowns_release_every_restart_attempt() {
        for restart in 1..=3_u64 {
            let (sender, receiver) = mpsc::channel(8);
            assert!(sender.try_send(JobFrame::Opened).is_ok());
            assert!(sender.try_send(JobFrame::Attempting(key("converted"))).is_ok());
            let retired = Arc::new(Mutex::new(None));
            let running_job = StartedJob {
                job: MeasureJob(restart),
                frames: receiver,
                process: Box::new(RecordedProcess {
                    retired: Arc::clone(&retired),
                    interrupted: false,
                    _stream: sender,
                }),
            };
            let machine = ScriptedMachine::new(vec![running_job], vec![PENDING]);
            let (shutdown_tx, shutdown_rx) = watch::channel(false);
            let (mut status, owner) = start(
                machine.clone(),
                PENDING,
                DeviceLock::default(),
                settled(),
                shutdown_rx,
            );
            status
                .wait_for(|status| matches!(status.state, MeasurementState::Measuring { .. }))
                .await
                .unwrap();
            assert_eq!(given(&machine, 1), [job_time()]);
            settle().await;
            shutdown_tx.send_replace(true);
            owner.ended().await;
            assert_eq!(retirement(&retired), Some(false));
            assert_eq!(
                *machine.released.lock().unwrap(),
                [(MeasureJob(restart), vec![key("converted")])],
                "restart {restart} must release its in-flight attempt"
            );
        }
    }

    /// On Unix process-group shutdown (`SIGTERM` to `-pgid`), the child worker may die and close
    /// its stream before the parent's signal task flips `shutdown`. When retirement observes an
    /// external shutdown signal (`RetiredProcess::interrupted`), its attempts are still released.
    #[tokio::test(start_paused = true)]
    async fn a_worker_terminated_by_shutdown_signal_releases_its_attempts() {
        let (sender, receiver) = mpsc::channel(8);
        assert!(sender.try_send(JobFrame::Opened).is_ok());
        assert!(sender.try_send(JobFrame::Attempting(key("converted"))).is_ok());
        assert!(
            sender
                .try_send(JobFrame::Finished(Err(JobLost(
                    "the job's reader ended".into()
                ))))
                .is_ok()
        );
        let retired = Arc::new(Mutex::new(None));
        let signaled = StartedJob {
            job: MeasureJob(11),
            frames: receiver,
            process: Box::new(RecordedProcess {
                retired: Arc::clone(&retired),
                interrupted: true,
                _stream: sender,
            }),
        };
        let machine = ScriptedMachine::new(vec![signaled], vec![COMPLETE]);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (mut status, owner) = start(
            machine.clone(),
            PENDING,
            DeviceLock::default(),
            settled(),
            shutdown_rx,
        );
        status
            .wait_for(|status| status.measurements == COMPLETE)
            .await
            .unwrap();
        assert_eq!(
            *machine.released.lock().unwrap(),
            [(MeasureJob(11), vec![key("converted")])],
            "an externally signal-terminated worker releases its attempts"
        );
        shutdown_tx.send_replace(true);
        owner.ended().await;
    }

    /// A genuine worker crash (stream lost without shutdown or external shutdown signal) does NOT
    /// release its attempts, so repeated crashes still mark the point unobtainable. Signalling
    /// shutdown during the subsequent retry backoff exits immediately.
    #[tokio::test(start_paused = true)]
    async fn a_worker_crash_keeps_its_attempt_counted() {
        let (crashed, retired, _open) = job(vec![
            JobFrame::Attempting(key("converted")),
            JobFrame::Finished(Err(JobLost("worker crashed with SIGSEGV".into()))),
        ]);
        let machine = ScriptedMachine::new(vec![crashed], vec![PENDING]);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (mut status, owner) = start(
            machine.clone(),
            PENDING,
            DeviceLock::default(),
            settled(),
            shutdown_rx,
        );
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Failed { .. }))
            .await
            .unwrap();
        assert_eq!(retirement(&retired), Some(false));
        assert!(
            machine.released.lock().unwrap().is_empty(),
            "a crashed worker's attempt must stay counted"
        );
        let shutting_down = tokio::time::Instant::now();
        shutdown_tx.send_replace(true);
        owner.ended().await;
        assert!(
            shutting_down.elapsed() < FIRST_RETRY,
            "shutdown exits the retry backoff immediately"
        );
        let failures = machine.recorded_failures.lock().unwrap();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].1, key("converted"));
        assert!(failures[0].2.contains("worker crashed with SIGSEGV"), "{:?}", failures[0]);
    }

    /// A hung job captures worker stderr diagnostics and attaches the hang timeout +
    /// diagnostics to the active point's attempt marker via `record_failure`.
    #[tokio::test(start_paused = true)]
    async fn a_hung_job_captures_worker_diagnostics_and_records_active_point_failure() {
        struct DiagnosticProcess {
            retired: Arc<Mutex<Option<bool>>>,
            diagnostics: String,
            _stream: mpsc::Sender<JobFrame>,
        }
        impl JobProcess for DiagnosticProcess {
            fn retire(
                self: Box<Self>,
                reported: bool,
            ) -> Result<RetiredProcess, (Box<dyn JobProcess>, std::io::Error)> {
                *self.retired.lock().unwrap() = Some(reported);
                Ok(RetiredProcess::default())
            }
            fn diagnostics(&self) -> String {
                self.diagnostics.clone()
            }
        }

        let (sender, receiver) = mpsc::channel(8);
        assert!(sender.try_send(JobFrame::Opened).is_ok());
        assert!(sender.try_send(JobFrame::Attempting(key("probe"))).is_ok());
        let retired = Arc::new(Mutex::new(None));
        let hung = StartedJob {
            job: MeasureJob(42),
            frames: receiver,
            process: Box::new(DiagnosticProcess {
                retired: Arc::clone(&retired),
                diagnostics: "CUDA NVRTC compile stalled on bf16 expand".into(),
                _stream: sender,
            }),
        };
        let machine = ScriptedMachine::new(vec![hung], vec![PENDING]);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (mut status, owner) = start(
            machine.clone(),
            PENDING,
            DeviceLock::default(),
            settled(),
            shutdown_rx,
        );
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Failed { .. }))
            .await
            .unwrap();
        assert_eq!(retirement(&retired), Some(false));
        assert!(machine.released.lock().unwrap().is_empty());
        let failures = machine.recorded_failures.lock().unwrap();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].0, MeasureJob(42));
        assert_eq!(failures[0].1, key("probe"));
        assert!(
            failures[0].2.contains(&format!("hung after {}s", POINT_LIMIT.as_secs())),
            "{}",
            failures[0].2
        );
        assert!(
            failures[0].2.contains("CUDA NVRTC compile stalled on bf16 expand"),
            "{}",
            failures[0].2
        );
        shutdown_tx.send_replace(true);
        owner.ended().await;
    }

    /// Issue #448: when standing measurement is sleeping in retry backoff after a
    /// transient `MeasureFailure::Busy` (e.g. VRAM contention), an explicit
    /// `device.requested()` (from `models load`) wakes `retry()` immediately
    /// instead of stalling up to `FIRST_RETRY`..`LAST_RETRY`.
    #[tokio::test(start_paused = true)]
    async fn models_load_requested_wakes_backed_off_retry_immediately() {
        let (first, _, _a) = job(vec![JobFrame::Finished(Ok(vec![MeasureFailure::Busy {
            reason: "driver refused allocation while VRAM busy".into(),
        }]))]);
        let record = Record::Measured(seismic::measure::Timing {
            median: 1e-3,
            interval: None,
            samples: 1,
        });
        let (second, _, _b) = job(vec![
            JobFrame::Recorded(key("probe"), record),
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        let machine = ScriptedMachine::new(vec![first, second], vec![PENDING, COMPLETE]);
        let device = DeviceLock::default();
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let began = tokio::time::Instant::now();
        let (mut status, owner) = start(
            machine.clone(),
            PENDING,
            device.clone(),
            settled(),
            shutdown_rx,
        );
        // Wait for the first busy job to enter backoff (`MeasurementState::Failed`).
        status
            .wait_for(|status| matches!(status.state, MeasurementState::Failed { .. }))
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 1);

        // Advance only 1 second (well short of `FIRST_RETRY` = 40 s), then trigger
        // `device.requested()` as `models load` does once VRAM frees up.
        tokio::time::sleep(Duration::from_secs(1)).await;
        device.requested();

        let measured = status
            .wait_for(|status| status.measurements == COMPLETE)
            .await
            .unwrap()
            .clone();
        assert_eq!(measured.state, MeasurementState::Measured);
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
        let elapsed = began.elapsed();
        assert!(
            elapsed < FIRST_RETRY / 2,
            "explicit device.requested() must wake retry() immediately, not sleep {elapsed:?}"
        );
        shutdown_tx.send_replace(true);
        owner.ended().await;
    }

    /// Issue #507: multi-job `Unmeasured -> Refining_1 -> Refining_2 -> Refining_3 -> Settled`
    /// must publish to assessment only on semantic boundaries (`Unmeasured -> Measured` and
    /// `Refining -> Settled`) rather than churning intermediate `Refining` environments, while
    /// `resident.reprice()` still fires after every job that records new measurements.
    #[tokio::test(start_paused = true)]
    async fn multi_job_refining_publishes_only_measured_and_settled_while_repricing_resident() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct VersionedStored {
            stage: Stage,
            version: u64,
            unavailable: bool,
            graph_cost: u64,
        }

        impl StoredRecords for VersionedStored {
            fn stage(&self) -> Stage {
                if self.unavailable {
                    Stage::Settled
                } else {
                    self.stage
                }
            }

            fn unavailable(&self, _: String) -> Self {
                Self {
                    stage: Stage::Settled,
                    version: self.version,
                    unavailable: true,
                    graph_cost: self.graph_cost,
                }
            }

            fn unavailable_reason(&self) -> Option<&str> {
                self.unavailable.then_some("unavailable")
            }

            fn graph_cost_changed(&self, other: &Self) -> bool {
                self.graph_cost != other.graph_cost
            }
        }

        struct VersionedMachine {
            jobs: Mutex<Vec<StartedJob>>,
            stored: Mutex<VersionedStored>,
            reads: Mutex<std::collections::VecDeque<VersionedStored>>,
            started: AtomicUsize,
        }

        impl MeasuredMachine for VersionedMachine {
            type Stored = VersionedStored;

            fn stored(&self) -> VersionedStored {
                if let Some(read) = self.reads.lock().unwrap().pop_front() {
                    *self.stored.lock().unwrap() = read;
                }
                *self.stored.lock().unwrap()
            }

            fn start(&self, _time: Duration) -> anyhow::Result<StartedJob> {
                self.started.fetch_add(1, Ordering::SeqCst);
                let mut jobs = self.jobs.lock().unwrap();
                anyhow::ensure!(!jobs.is_empty(), "no job is scripted");
                Ok(jobs.remove(0))
            }

            fn release_killed(&self, _job: MeasureJob, _keys: &[PointKey]) -> anyhow::Result<()> {
                Ok(())
            }

            fn room(&self) -> anyhow::Result<u64> {
                Ok(SCRATCH)
            }
        }

        let record = || {
            Record::Measured(seismic::measure::Timing {
                median: 1e-3,
                interval: None,
                samples: 3,
            })
        };
        let (j1, _, _s1) = job(vec![
            JobFrame::Recorded(key("required"), record()),
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        let (j2, _, _s2) = job(vec![
            JobFrame::Recorded(key("format_a"), record()),
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        let (j3, _, _s3) = job(vec![
            JobFrame::Recorded(key("format_b"), record()),
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        let (j4, _, _s4) = job(vec![
            JobFrame::Recorded(key("final"), record()),
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        let initial = VersionedStored {
            stage: Stage::Unmeasured,
            version: 0,
            unavailable: false,
            graph_cost: 0,
        };
        let reads = vec![
            VersionedStored { stage: Stage::Refining, version: 1, unavailable: false, graph_cost: 1 },
            VersionedStored { stage: Stage::Refining, version: 2, unavailable: false, graph_cost: 1 },
            VersionedStored { stage: Stage::Refining, version: 3, unavailable: false, graph_cost: 1 },
            VersionedStored { stage: Stage::Settled, version: 4, unavailable: false, graph_cost: 1 },
        ];
        let log = Arc::new(Mutex::new(Vec::new()));
        let machine = Arc::new(VersionedMachine {
            jobs: Mutex::new(vec![j1, j2, j3, j4]),
            stored: Mutex::new(initial),
            reads: Mutex::new(reads.into()),
            started: AtomicUsize::new(0),
        });

        let device = DeviceLock::default();
        let _resident = device.try_share().unwrap();
        device.resident_idle(Some(IdleResident {
            instance: ModelInstanceId("resident".to_owned()),
            room: Arc::new(ScriptedRoom {
                answer: RoomAnswer::Made,
                log: Arc::clone(&log),
            }),
        }));

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (status, owner) = start(machine.clone(), initial, device, settled(), shutdown_rx);
        let mut seen = status.clone();
        let published_versions = tokio::spawn(async move {
            let mut versions = Vec::new();
            while seen.changed().await.is_ok() {
                let s = seen.borrow_and_update().clone();
                if s.state == MeasurementState::Measured {
                    versions.push(s.measurements.version);
                    if s.measurements.stage == Stage::Settled {
                        break;
                    }
                }
            }
            versions
        })
        .await
        .unwrap();

        assert_eq!(machine.started.load(Ordering::SeqCst), 4);
        let reprices = log.lock().unwrap().iter().filter(|entry| *entry == "reprice").count();
        assert_eq!(reprices, 4, "resident.reprice() must still fire after every job");
        assert_eq!(
            published_versions,
            vec![1, 4],
            "must publish only Unmeasured->Measured (v1) and Refining->Settled (v4), not intermediate Refining jobs: {published_versions:?}"
        );
        shutdown_tx.send_replace(true);
        owner.ended().await;

        // Also verify that a `graph_cost` change during `Refining` IS a semantic boundary
        // and publishes immediately.
        let (gc_status, mut gc_rx) = watch::channel(MeasurementStatus::stored(VersionedStored {
            stage: Stage::Refining,
            version: 1,
            unavailable: false,
            graph_cost: 1,
        }));
        assert!(
            !publish_status(
                &gc_status,
                MeasurementState::Measured,
                VersionedStored {
                    stage: Stage::Refining,
                    version: 2,
                    unavailable: false,
                    graph_cost: 1,
                },
                false,
            ),
            "unchanged graph_cost during Refining must not publish"
        );
        assert!(
            publish_status(
                &gc_status,
                MeasurementState::Measured,
                VersionedStored {
                    stage: Stage::Refining,
                    version: 3,
                    unavailable: false,
                    graph_cost: 2,
                },
                false,
            ),
            "graph_cost change during Refining must publish immediately"
        );
        assert!(gc_rx.has_changed().unwrap());
        assert_eq!(gc_rx.borrow_and_update().measurements.version, 3);
    }

    /// On a probe-revision upgrade (`records/` already cached, only backend probes
    /// unrun), a job that emits `JobFrame::Probed` with zero `Recorded` points
    /// counts as progress: a partial probe job advances to the next job immediately
    /// without retry backoff, and once all probes are stored the loop settles cleanly.
    #[tokio::test(start_paused = true)]
    async fn probe_only_upgrade_job_progresses_without_backoff() {
        let (partial, _, _p1) = job(vec![
            JobFrame::Probed,
            JobFrame::Finished(Ok(vec![MeasureFailure::Probe {
                reason: "probe `wide_accumulators` was not started before the job's deadline".into(),
            }])),
        ]);
        let (final_probe, _, _p2) = job(vec![
            JobFrame::Probed,
            JobFrame::Finished(Ok(Vec::new())),
        ]);
        // Start in `Refining` (cached costs + unrun probes), stay `Refining` after
        // the partial probe job, then become `COMPLETE` (`Settled`) after the second job.
        let machine = ScriptedMachine::new(
            vec![partial, final_probe],
            vec![REFINING, COMPLETE],
        );
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (mut status, owner) = start(
            machine.clone(),
            REFINING,
            DeviceLock::default(),
            settled(),
            shutdown,
        );
        let began = tokio::time::Instant::now();
        status
            .wait_for(|status| status.measurements.stage() == Stage::Settled)
            .await
            .unwrap();
        assert_eq!(machine.started.load(Ordering::SeqCst), 2);
        assert!(
            began.elapsed() < FIRST_RETRY,
            "partial probe-only job must progress without retry backoff, elapsed={:?}",
            began.elapsed()
        );
        shutdown_tx.send_replace(true);
        owner.ended().await;
    }

    /// Regression for the 18-35s beside-idle admission stall and spurious `IdleClass` eviction:
    /// when a request arrives while `make_room()` is blocked inside `machine.room()`, `make_room()`
    /// must preempt immediately, release the beside-idle `DeviceJob` so `admit_request()` unblocks
    /// at once, and never call `resident.claim()` or `machine.start()`.
    #[tokio::test(start_paused = true)]
    async fn preemption_during_machine_room_admits_request_immediately_without_claiming_room() {
        let machine = ScriptedMachine::new(Vec::new(), vec![PENDING]);
        let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        *machine.room_gate.lock().unwrap() = Some((entered_tx, release_rx));

        let device = DeviceLock::default();
        let _resident = device.try_share().unwrap();
        let idle = room(&machine, RoomAnswer::Made);
        device.resident_idle(Some(idle));

        let (shutdown_tx, shutdown) = watch::channel(false);
        let (_status, owner) = start(
            machine.clone(),
            PENDING,
            device.clone(),
            settled(),
            shutdown,
        );

        // Wait until `measurement::run` has acquired the beside-idle hold and entered `machine.room()`.
        entered_rx
            .await
            .expect("measurement loop entered machine.room()");

        // A request arrives while `machine.room()` is STILL blocked on `release_rx`!
        device.resident_leased();
        // `admit_request()` MUST unblock immediately without waiting for `machine.room()`.
        let admit = tokio::spawn({
            let device = device.clone();
            async move { device.admit_request().await }
        });
        for _ in 0..64 {
            if admit.is_finished() {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            admit.is_finished(),
            "admit_request must unblock immediately when preemption arrives during machine.room()"
        );
        admit.await.unwrap();
        assert_eq!(
            machine.log(),
            vec!["release".to_owned()],
            "preempted make_room must never call resident.claim() or machine.start()"
        );
        assert_eq!(machine.started.load(Ordering::SeqCst), 0);

        // Shut down cleanly and unblock the detached blocking thread.
        shutdown_tx.send_replace(true);
        owner.ended().await;
        let _ = release_tx.send(());
    }

    /// An already-preempted `DeviceJob` entering `make_room()` or `run_job()` must return
    /// `Preempted` immediately without calling `resident.claim()` or `machine.start()`.
    #[tokio::test(start_paused = true)]
    async fn already_preempted_job_never_claims_room_or_spawns_worker() {
        let (unused, _, _open) = job(Vec::new());
        let machine = ScriptedMachine::new(vec![unused], vec![PENDING]);
        let device = DeviceLock::default();
        let _resident = device.try_share().unwrap();
        let idle = room(&machine, RoomAnswer::Made);
        device.resident_idle(Some(idle.clone()));
        let mut held = device.measurement().await;
        // Request arrives and preempts `held` BEFORE `make_room` or `run_job` starts.
        device.resident_leased();
        let (_shutdown_tx, mut shutdown) = watch::channel(false);
        let room_outcome = make_room(&machine, idle.room.as_ref(), &mut held, &mut shutdown).await;
        assert!(matches!(room_outcome, Room::Preempted));
        assert!(
            machine.log().is_empty(),
            "already-preempted make_room must not call resident.claim(): {:?}",
            machine.log()
        );
        drop(held);
        drop(_resident);

        // Same guarantee for `run_job`: an already-preempted exclusive hold must not call `machine.start()`.
        let exclusive = device.try_job().expect("device is free");
        let waiting_share = tokio::spawn({
            let device = device.clone();
            async move { device.share().await }
        });
        settle().await;
        let (end, released, failed) = run_job(&machine, exclusive, &mut shutdown, |_| {}).await;
        assert!(matches!(end.outcome, JobOutcome::Preempted));
        assert!(released.is_none());
        assert!(failed.is_none());
        assert_eq!(machine.started.load(Ordering::SeqCst), 0);
        drop(waiting_share.await.unwrap());
    }

    /// Regression for shutdown hanging when worker retirement releases `DeviceLock` and notifies
    /// `changes` right as service shutdown begins: once `shutdown` is signaled, `measurement::run`
    /// must exit immediately without waking on `changes.changed()` into a blocking `stored()` scan.
    #[tokio::test(start_paused = true)]
    async fn shutdown_with_device_change_skips_read_stored() {
        let machine = ScriptedMachine::new(Vec::new(), vec![COMPLETE]);
        let device = DeviceLock::default();
        let resident = device.try_share().expect("acquire resident share");
        let (shutdown_tx, shutdown) = watch::channel(false);
        let (_status, owner) = start(
            machine.clone(),
            COMPLETE,
            device.clone(),
            settled(),
            shutdown,
        );
        settle().await;
        assert_eq!(
            machine.reads.lock().unwrap().len(),
            1,
            "settled measurement loop should park without calling stored()"
        );

        // Signal shutdown before retiring the resident share (matching StoreRuntime::shutdown_compute).
        shutdown_tx.send_replace(true);
        drop(resident);
        owner.ended().await;

        assert_eq!(
            machine.reads.lock().unwrap().len(),
            1,
            "shutdown must win over changes.changed() and never invoke stored()"
        );
    }
}
