//! The measurement job (device topology spec §2.15): a mode of the worker
//! process that measures this machine for assessment, so that nothing in the
//! host process opens an executor or waits on a native submission.
//!
//! The job discovers the machine, opens the selected executor and measures
//! the point requests outstanding on it
//! ([`magnitude_executor::assessment::requests`]: assessment's standing
//! requests first, their samples sharing `MEASUREMENT_SECONDS` of sampling
//! whatever time the job is given; then the loads', the load that waited
//! latest first; each point begun while the job's time lasts, from its
//! device's opening ([`job_time`]), formed and timed to its end, what it
//! does not reach the next job's), through
//! `seismic-measure`, each record stored in the kernel cache as it is
//! taken, and ends with the points it could not measure. Before each point it records the key it is
//! attempting ([`AttemptMarkers`]): a point that ends two jobs (the second
//! confirms the first was no transient) is recorded unobtainable with its
//! reason and not measured again while the hardware and driver it names are
//! the machine's; the costs complete without it, and only estimates that
//! need it are unavailable. Opening the device is no point's attempt: it is
//! the machine's present state, not a property of a point, so the job
//! reports that it opened ([`MeasureEvent::Opened`]) and its host keeps
//! account of the jobs that could not. A point whose timing fails is left unrecorded
//! and counts as one ended job, so only this rule makes a timing failure
//! permanent, as does a point whose operands could not be made now; a
//! kernel that cannot be formed is recorded unobtainable at once, as
//! formation is deterministic for its key.

use super::client::{handshake, receive, Lost};
use super::protocol::{EngineBuild, HostMessage, WorkerMessage};
use super::transport::{HostTransport, MessageSender};
use super::{Held, Served, WorkerExit};
use magnitude_executor::assessment::{
    requests, CostWalk, ExecutorCosts, MeasurementPhase, PointRequest, PointRequests, StoredCosts, Whose,
};
use magnitude_executor::KernelCache;
use seismic::measure::{Attempt, JsonFileStore, Outcome, Reason, Record, RecordStore, StoreError};
use seismic::{Devices, KernelIdentity, Measurer, PointKey};
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The jobs a point may end before it is unobtainable: the second confirms
/// the first was not a transient.
const ENDED_JOBS: u32 = 2;

/// The time each measurement job is given to begin points in, whichever
/// host runs the jobs: in its own process ([`InProcessJobs`]) or in a worker
/// beside it, from the moment the job's device is open
/// ([`MeasureEvent::Opened`]; `requests::JobDeadlines`), so discovering the
/// machine, probing the device and opening it take none of it. It is the
/// standing points' budget for their samples (`MEASUREMENT_SECONDS`), so a
/// job on an idle host reaches all of them that sampling alone allows. It
/// decides only when the job begins no more points: each begun is formed
/// and timed to its end, and one not begun is left unrecorded, the next job
/// resuming from the records stored. So a busy host stretches each sample,
/// and fewer points begin in a job, but no point begun expires and none is
/// priced for want of time: how busy the host is decides which job reads a
/// figure, never what is recorded of it.
pub fn job_time() -> std::time::Duration {
    std::time::Duration::from_secs_f64(magnitude_executor::assessment::MEASUREMENT_SECONDS)
}

/// How long a running job may be silent before it has hung: the hang
/// guard every host of a job keeps ([`hang_silence`]), its silence counted
/// from the job's last event ([`MeasureEvent`]), or its start. A job reports
/// a point's attempt as it begins it and its record as it stores it, so
/// once it is open its longest silence is one point's forming and sampling,
/// the two things it does between those events: the worst cold formation
/// of a point's kernels measured, 23 s (`routed_land` for the convert point
/// on CUDA, an RTX 3090, 2026-11-17, against 0.18 s once stored), plus a
/// point's most sampling, a standing point's whole `MEASUREMENT_SECONDS`;
/// and, as [`seismic::PROBE_LIMIT`] is over the longest probes seen, 7.5x
/// their sum, for slower compilers and hosts no rig has shown. A compile and
/// a sample are each one native call, which reports nothing until it ends,
/// so no finer event bounds them. A job silent past it has hung (as in a
/// driver), and the point it was inside counts as one its job ended.
pub const POINT_LIMIT: std::time::Duration = std::time::Duration::from_secs(250);

/// How long a job may be silent before it opens its device
/// ([`MeasureEvent::Opened`]), its first event: its probes begin within
/// [`seismic::PROBE_LIMIT`] of its start (`measure_machine`), the last begun
/// runs at most another, and opening the device is what a probe's process
/// does before it probes (a start and a device open, which that limit
/// covers), so a third covers it. A job not open by then has hung in its
/// opening, and could not open the machine.
pub const OPENING_LIMIT: std::time::Duration = std::time::Duration::from_secs(3 * seismic::PROBE_LIMIT.as_secs());

/// How long a job, `opened` its device or not, may be silent from its last
/// event (or its start) before it has hung, and its host kills it: the one
/// hang policy of every host of a job, which reads its events as they come
/// ([`observe_measurement`], [`measure_worker`]).
pub fn hang_silence(opened: bool) -> std::time::Duration {
    if opened {
        POINT_LIMIT
    } else {
        OPENING_LIMIT
    }
}

/// What one measurement job measures.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasureRequest {
    /// Jobs beside a resident model run only the work that the model
    /// made room for. Exclusive jobs can take the latest requests.
    pub reserved: Option<magnitude_executor::assessment::Outstanding>,
    /// The paths the host's inventory serves: the job discovers with them,
    /// as the host did.
    pub paths: Vec<PathBuf>,
    /// The kernel cache the records and their attempts are stored in.
    pub kernels: PathBuf,
    /// The model store, whose volume's read line the job measures
    /// (`PointRequest::Storage`).
    pub storage: PathBuf,
    /// The executor whose cost points are measured: the one a native load
    /// selects.
    pub executor: seismic::ExecutorSelector,
    /// This job, as its attempt markers name it, so the attempt of a job
    /// its host preempts or shuts down is released rather than counted
    /// ([`release_killed`]).
    pub job: MeasureJob,
    /// The time the job has to begin points in from its device's opening
    /// ([`job_time`]), however many are requested (`requests::JobDeadlines`).
    pub time: std::time::Duration,
}

/// One measurement job's identity, which its host chooses distinct from the
/// jobs before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasureJob(pub u64);

pub use magnitude_executor::assessment::MeasurementPhase as EngineMeasurementPhase;

/// Standing hardware benchmark progress reported while a measurement job runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeasurementProgress {
    pub completed: u32,
    pub total: u32,
    pub phase: MeasurementPhase,
}

/// What a running job reports as it goes, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum MeasureEvent {
    /// It is about to record its attempt of the point and time it.
    Attempting(PointKey),
    /// It opened its device, before any attempt: a job that ends, or is
    /// killed, before reporting this could not open the machine, which no
    /// point's attempt counts, as it is the machine's present state rather
    /// than a point's; its host keeps account of it.
    Opened,
    /// Standing benchmark progress advanced (point completed or phase changed).
    Progress(MeasurementProgress),
    /// It stored the point's record.
    Recorded(PointKey, Record),
}

/// What a job could not measure; everything else it measured is stored.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeasureFailure {
    /// The machine could not be discovered, or the selected executor opened.
    Machine { reason: String },
    /// The selected executor could not be opened now: it is out of memory,
    /// or another process holds it (`seismic::TargetError::DeviceBusy`).
    /// Opening it later may succeed.
    Busy { reason: String },
    /// One cost point: its kernel could not be formed (it is recorded
    /// unobtainable with the failure), its timing failed (it is left
    /// unrecorded, for the next job), or its record could not be read or
    /// written.
    Point { key: PointKey, reason: String },
    /// An attempt could not be recorded, so a point ran unrecorded.
    Attempt { reason: String },
    /// A figure after the probe could not be read outside its points'
    /// timings: the costs keep pricing it from those read.
    Figure { reason: String },
    /// A device-property probe kept no result (`seismic::ProbeFailure`):
    /// the device keeps that probe's safe value, and the next job runs it
    /// again. What was measured stands.
    Probe { reason: String },
}

impl fmt::Display for MeasureFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Machine { reason } | Self::Busy { reason } => write!(formatter, "the machine: {reason}"),
            Self::Point { key, reason } => {
                write!(formatter, "the point")?;
                for (name, value) in key.configuration.iter().chain(&key.point) {
                    write!(formatter, " {name}={value}")?;
                }
                // The executor is the request's; the kernels' identities tell
                // the points' kinds apart.
                let kernels = key.kernels.iter().map(KernelIdentity::as_str);
                let kernels = kernels.collect::<Vec<_>>().join(", ");
                write!(formatter, " of kernels {kernels}: {reason}")
            }
            Self::Attempt { reason } => write!(formatter, "recording an attempt: {reason}"),
            Self::Figure { reason } => write!(formatter, "a priced figure: {reason}"),
            Self::Probe { reason } => write!(formatter, "a device probe: {reason}"),
        }
    }
}

impl MeasureFailure {
    /// Whether it is the job's own failure. A figure that could not be read
    /// outside its points' timings fails each job alike and stays priced,
    /// and a probe that kept nothing leaves its property at its safe value,
    /// so neither is any job's.
    pub fn fails_job(&self) -> bool {
        !matches!(self, Self::Figure { .. } | Self::Probe { .. })
    }
}

/// A job that ended without reporting its outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobLost(pub String);

impl fmt::Display for JobLost {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for JobLost {}

/// The maximum byte length of an attempt failure diagnostic stored in
/// [`AttemptRecord::last_reason`], kept bounded so every read stays small.
const MAX_ATTEMPT_REASON_BYTES: usize = 1024;

fn truncate_attempt_reason(reason: &str) -> String {
    let trimmed = reason.trim();
    if trimmed.len() <= MAX_ATTEMPT_REASON_BYTES {
        return trimmed.to_owned();
    }
    let mut end = MAX_ATTEMPT_REASON_BYTES;
    while !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    trimmed[..end].to_owned()
}

/// The jobs that ended while measuring one point, since it last resolved,
/// the job whose attempt counted last, and the concrete failure diagnostic of
/// the last failed, lost, or hung attempt (if known).
///
/// Keyed under the current [`EngineBuild`] schema so upgrading Magnitude
/// starts attempt counts anew instead of carrying over pre-upgrade failures.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct AttemptRecord {
    ended_jobs: u32,
    job: Option<MeasureJob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_reason: Option<String>,
}

impl AttemptRecord {
    fn largest() -> u64 {
        static LARGEST: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
            let widest = AttemptRecord {
                ended_jobs: u32::MAX,
                job: Some(MeasureJob(u64::MAX)),
                last_reason: Some("\u{1}".repeat(MAX_ATTEMPT_REASON_BYTES)),
            };
            serde_json::to_vec(&widest)
                .expect("an attempt record serializes")
                .len() as u64
        });
        *LARGEST
    }
}

impl seismic::measure::Stored for AttemptRecord {
    const SCHEMA: &'static str = "";

    fn schema() -> &'static str {
        static SCHEMA: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
            format!("attempt.2.{}", EngineBuild::current())
        });
        SCHEMA.as_str()
    }
}

/// The measurement job's attempts, kept in the kernel cache beside the
/// records ([`KernelCache::measurement_attempts`]). An attempt is recorded
/// as one more ended job before its point is formed and timed, and cleared
/// when the point resolves with a record; so a job that ends while timing
/// it, or whose timing of it fails, leaves its key counted along with the
/// last concrete failure reason. Keyed by the point's key and scoped to the
/// current engine build, so a changed driver, device, or Magnitude release
/// starts its count anew.
struct AttemptMarkers {
    files: JsonFileStore,
}

impl AttemptMarkers {
    /// The attempts kept in the kernel cache at `kernels`.
    fn new(kernels: &Path) -> Self {
        Self {
            files: KernelCache::measurement_attempts(kernels),
        }
    }

    fn record(&self, key: &impl Serialize) -> Result<AttemptRecord, StoreError> {
        Ok(self.files.load(key, AttemptRecord::largest())?.unwrap_or_default())
    }

    /// Replace `key`'s record by `change` of it, every other change of it,
    /// from this job, another or the host, waiting
    /// ([`JsonFileStore::update`]); none leaves it as it is.
    fn change(&self, key: &impl Serialize, change: impl FnOnce(AttemptRecord) -> Option<AttemptRecord>) -> Result<(), StoreError> {
        self.files
            .update(key, AttemptRecord::largest(), |record: Option<AttemptRecord>| {
                change(record.unwrap_or_default()).map(Some).ok_or(())
            })
            .map(|_changed_or_left| ())
    }

    /// Why `key` cannot be measured on this machine: it ended two jobs,
    /// carrying the concrete last failure diagnostic when recorded.
    /// `None` while it may be attempted.
    fn unobtainable(&self, key: &impl Serialize) -> Result<Option<String>, StoreError> {
        let record = self.record(key)?;
        let ended = record.ended_jobs;
        Ok((ended >= ENDED_JOBS).then(|| match record.last_reason.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(cause) => format!(
                "measuring it ended {ended} measurement jobs on this hardware and driver (last failure: {cause})"
            ),
            None => format!(
                "measuring it ended {ended} measurement jobs on this hardware and driver"
            ),
        }))
    }

    /// Record that `job` is about to time `key`, preserving any failure
    /// diagnostic from an earlier ended job until superseded.
    fn attempting(&self, key: &impl Serialize, job: MeasureJob) -> Result<(), StoreError> {
        self.change(key, |record| {
            Some(AttemptRecord {
                ended_jobs: record.ended_jobs.saturating_add(1),
                job: Some(job),
                last_reason: record.last_reason,
            })
        })
    }

    /// Attach a concrete failure diagnostic (`reason`) to `job`'s active
    /// attempt of `key` (from `Outcome::Unmade`, `Outcome::Failed`, a hung
    /// kill, or a lost worker). Ignored if another job has since updated `key`.
    fn note_failure(&self, key: &impl Serialize, job: MeasureJob, reason: &str) -> Result<(), StoreError> {
        let note = truncate_attempt_reason(reason);
        if note.is_empty() {
            return Ok(());
        }
        self.change(key, |record| {
            (record.job == Some(job)).then(|| AttemptRecord {
                ended_jobs: record.ended_jobs,
                job: record.job,
                last_reason: Some(note),
            })
        })
    }

    /// Undo `job`'s attempt of `key`, where it is the attempt counted last:
    /// its host preempted or shut down the job, which says nothing of the point.
    fn release(&self, key: &impl Serialize, job: MeasureJob) -> Result<(), StoreError> {
        self.change(key, |record| {
            (record.job == Some(job)).then(|| {
                let ended_jobs = record.ended_jobs.saturating_sub(1);
                AttemptRecord {
                    ended_jobs,
                    job: None,
                    last_reason: (ended_jobs > 0).then_some(record.last_reason).flatten(),
                }
            })
        })
    }

    /// Record that `key`'s point resolved, with a record: the job did not
    /// end on it.
    fn resolved(&self, key: &impl Serialize) -> Result<(), StoreError> {
        self.change(key, |record| (record.ended_jobs != 0).then(AttemptRecord::default))
    }
}

/// Release `job`'s attempt of `key` in the kernel cache at `kernels`: its
/// host preempted or shut down the job while timing it, which says nothing
/// of the point, so it is attempted again uncounted. Only `job`'s own attempt is
/// undone; a key it never marked is left as it is.
pub fn release_killed(
    kernels: &Path,
    job: MeasureJob,
    key: &PointKey,
) -> Result<(), StoreError> {
    AttemptMarkers::new(kernels).release(key, job)
}

/// Record why `job`'s attempt of `key` ended (e.g. a hang kill with stderr
/// diagnostics or an unexpected worker crash) in the kernel cache at `kernels`,
/// so that if the point later becomes unobtainable its recorded reason includes
/// the actual root cause. Only attaches to `job`'s own attempt.
pub fn record_attempt_failure(
    kernels: &Path,
    job: MeasureJob,
    key: &PointKey,
    reason: &str,
) -> Result<(), StoreError> {
    AttemptMarkers::new(kernels).note_failure(key, job, reason)
}

/// A Measure: run the job of `request` and report each attempt and each
/// record it stores, then what could not be measured. The process ends
/// after the outcome, with what the job's points still hold.
pub(super) fn measure_only(request: MeasureRequest, sender: impl MessageSender<WorkerMessage>) -> Served {
    report_measurement(&request, sender, measure_machine)
}

/// The job of `request` run by `job` ([`measure_machine`], or a tool's
/// other job), its events and outcome reported to its host over `sender` as
/// a worker reports a Measure, greeting it first: what a host reads to keep
/// the job's hang guard ([`observe_measurement`]). The process ends after
/// the outcome, with what the job's points still hold.
pub fn report_measurement(
    request: &MeasureRequest,
    mut sender: impl MessageSender<WorkerMessage>,
    job: fn(&MeasureRequest, &mut dyn FnMut(MeasureEvent)) -> MeasureEnd,
) -> Served {
    let hello = WorkerMessage::Hello {
        build: EngineBuild::current(),
    };
    if let Err(error) = sender.send(hello) {
        return WorkerExit::TransportFailed(error.to_string()).into();
    }
    let mut lost = None;
    let MeasureEnd { failures, held } = job(request, &mut |event| {
        if lost.is_none() {
            let message = match event {
                MeasureEvent::Attempting(key) => WorkerMessage::Attempting { key },
                MeasureEvent::Opened => WorkerMessage::Opened,
                MeasureEvent::Progress(progress) => WorkerMessage::MeasureProgress { progress },
                MeasureEvent::Recorded(key, record) => WorkerMessage::Recorded { key, record },
            };
            lost = sender.send(message).err().map(|error| error.to_string());
        }
    });
    let exit = match lost {
        Some(error) => WorkerExit::TransportFailed(error),
        None => match sender.send(WorkerMessage::MeasureFinished { failures }) {
            Ok(()) => WorkerExit::Measured,
            Err(error) => WorkerExit::TransportFailed(error.to_string()),
        },
    };
    // Every record is stored: what the points hold is released as the
    // process ends, past the job's report ([`end_measured`]).
    Served {
        exit,
        _held: held.map(|points| Held::Measurement { _points: points }),
    }
}

/// End a measurement job's process with `code` once the job is reported,
/// with what its points hold (`held`): at once ([`super::end_at_once`]),
/// with no wait for compiles still forming. A job that held nothing exits
/// normally.
pub fn end_measured(held: Option<magnitude_executor::assessment::Held>, code: i32) -> ! {
    match held {
        // Held, not dropped, until the process ends.
        Some(_points) => super::end_at_once(code),
        None => std::process::exit(code),
    }
}

/// How a measurement job ended: what it could not measure, and what its
/// points were made in and from, which its caller releases once it has
/// reported the job ([`magnitude_executor::assessment::Measurement::held`]).
pub struct MeasureEnd {
    pub failures: Vec<MeasureFailure>,
    pub held: Option<magnitude_executor::assessment::Held>,
}

/// Measurement jobs run in this process ([`measure_machine`]), one after
/// another, on the executor a load of a manifest selects, each given the
/// [`job_time`]: how a host that runs no job beside it (a tool, a load in its
/// own process) has what a load waits on measured.
pub struct InProcessJobs {
    request: MeasureRequest,
    topology: Arc<seismic::DeviceTopology>,
    /// Distinct-model active executors in priority order (index 0 is primary).
    executors: Vec<seismic::Executor>,
    /// Whether the jobs take the machine's line alone ([`Self::of_line`]).
    #[cfg(feature = "machine-line")]
    line: bool,
}

/// What the in-process jobs measured.
pub struct JobRun {
    /// The requests still outstanding after them.
    pub outstanding: magnitude_executor::assessment::Outstanding,
    /// What the job that measured could not.
    pub failures: Vec<MeasureFailure>,
}

/// Why the in-process jobs stopped measuring.
#[derive(Debug)]
pub enum JobsStopped {
    /// The outstanding requests could not be read.
    Requests(String),
    /// A job measured nothing: every point it began failed, or it was
    /// given no time to begin one.
    Stalled {
        outstanding: magnitude_executor::assessment::Outstanding,
        failures: Vec<MeasureFailure>,
    },
}

impl fmt::Display for JobsStopped {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Requests(reason) => write!(formatter, "the outstanding point requests: {reason}"),
            Self::Stalled { outstanding, failures } => {
                write!(formatter, "a measurement job measured nothing of {outstanding:?}")?;
                for failure in failures {
                    write!(formatter, "; {failure}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for JobsStopped {}

impl InProcessJobs {
    /// Jobs for `manifest`'s load on the machine `catalog` discovered with
    /// `paths`, its records in its kernel cache; none without one, where
    /// nothing measured reaches a load.
    pub fn of_load(catalog: &Devices, paths: Vec<PathBuf>, manifest: &crate::options::ExecutionManifest) -> Result<Option<Self>, String> {
        let Some(kernels) = manifest.kernel_cache.clone() else { return Ok(None) };
        let candidates = if manifest.device_selection.is_single() {
            vec![crate::planning::select_load_device(catalog, manifest).map_err(|error| error.to_string())?]
        } else {
            crate::planning::select_mesh_devices(catalog, manifest).map_err(|error| error.to_string())?
        };
        let topology = catalog.topology();
        let executors: Vec<_> = candidates.into_iter().map(|dev| dev.info).collect();
        let primary = executors
            .first()
            .ok_or("no executor selected for in-process measurement")?;
        Ok(Some(Self {
            request: MeasureRequest {
                reserved: None,
                paths,
                kernels,
                storage: manifest.store().to_path_buf(),
                executor: primary.selector(),
                job: MeasureJob(0),
                time: job_time(),
            },
            topology,
            executors,
            #[cfg(feature = "machine-line")]
            line: false,
        }))
    }

    /// Jobs for the machine's line alone on `executor` of the machine
    /// `catalog` discovered, its records in `kernels`: a development tool
    /// that needs an executor's line (the host CPU's beside a GPU's load)
    /// asks for it and no other figure.
    #[cfg(feature = "machine-line")]
    pub fn of_line(catalog: &Devices, kernels: PathBuf, storage: PathBuf, executor: seismic::Executor) -> Self {
        Self {
            request: MeasureRequest {
                reserved: None,
                paths: Vec::new(),
                kernels,
                storage,
                executor: executor.selector(),
                job: MeasureJob(0),
                time: job_time(),
            },
            topology: catalog.topology(),
            executors: vec![executor],
            line: true,
        }
    }

    fn outstanding_for(
        &self,
        executor: &seismic::Executor,
    ) -> Result<magnitude_executor::assessment::Outstanding, String> {
        let records = KernelCache::measurement_records(&self.request.kernels);
        let costs = StoredCosts::outstanding_of(&ExecutorCosts::stored(&self.topology, executor, &records));
        #[cfg(feature = "machine-line")]
        if self.line {
            use magnitude_executor::assessment::line_outstanding;
            return Ok(line_outstanding(&self.topology, executor, &records, costs));
        }
        PointRequests::new(&self.request.kernels).outstanding(&self.topology, executor, &self.request.storage, &records, costs)
    }

    /// The executor and blocking outstanding requests (required standing
    /// prerequisites + waiting load requests, excluding optional
    /// `CostWalk::Whole` refinement) the next job should measure: the first
    /// distinct-model executor with blocking work, or rank 0 when all blocking
    /// prerequisites are settled.
    fn next_blocking_target(
        &self,
    ) -> Result<(seismic::ExecutorSelector, magnitude_executor::assessment::Outstanding), String> {
        let mut last = None;
        for executor in &self.executors {
            let outstanding = self.outstanding_for(executor)?;
            #[cfg(feature = "machine-line")]
            let blocking = if self.line { outstanding } else { outstanding.blocking() };
            #[cfg(not(feature = "machine-line"))]
            let blocking = outstanding.blocking();
            if !blocking.is_empty() {
                return Ok((executor.selector(), blocking));
            }
            last = Some((executor.selector(), blocking));
        }
        Ok(last.unwrap_or_else(|| {
            (
                self.request.executor,
                magnitude_executor::assessment::Outstanding {
                    standing: Vec::new(),
                    loads: Vec::new(),
                },
            )
        }))
    }

    /// The executor and full outstanding requests (including `CostWalk::Whole`
    /// fallback when a caller explicitly invokes [`Self::run`] after all
    /// blocking prerequisites are satisfied — e.g., a discrete GPU whose
    /// `host_reads()` explicitly needs `CostWalk::Whole` to unblock preview).
    fn next_run_target(
        &self,
    ) -> Result<(seismic::ExecutorSelector, magnitude_executor::assessment::Outstanding), String> {
        let (selector, blocking) = self.next_blocking_target()?;
        if !blocking.is_empty() {
            return Ok((selector, blocking));
        }
        let mut last = None;
        for executor in &self.executors {
            let outstanding = self.outstanding_for(executor)?;
            if !outstanding.is_empty() {
                return Ok((executor.selector(), outstanding));
            }
            last = Some((executor.selector(), outstanding));
        }
        Ok(last.unwrap_or((selector, blocking)))
    }

    /// The blocking requests a waiting load still has points of left to
    /// measure (excluding optional `CostWalk::Whole` background refinement).
    pub fn outstanding(&self) -> Result<magnitude_executor::assessment::Outstanding, String> {
        self.next_blocking_target().map(|(_, outstanding)| outstanding)
    }

    /// Run a job to its end, releasing what it held: what blocking requests it
    /// left outstanding, or that it measured nothing.
    pub fn run(&mut self) -> Result<JobRun, JobsStopped> {
        let (target_selector, before) = self.next_run_target().map_err(JobsStopped::Requests)?;
        self.request.executor = target_selector;
        self.request.job = MeasureJob(self.request.job.0 + 1);
        let mut recorded = false;
        let mut report = |event: MeasureEvent| recorded |= matches!(event, MeasureEvent::Recorded(..));
        #[cfg(feature = "machine-line")]
        let end = match self.line {
            true => measure_line(&self.request, &mut report),
            false => measure_machine(&self.request, &mut report),
        };
        #[cfg(not(feature = "machine-line"))]
        let end = measure_machine(&self.request, &mut report);
        drop(end.held);
        let (next_selector, after_run) = self.next_run_target().map_err(JobsStopped::Requests)?;
        let (_, outstanding) = self.next_blocking_target().map_err(JobsStopped::Requests)?;
        match recorded || next_selector != target_selector || after_run != before {
            true => Ok(JobRun { outstanding, failures: end.failures }),
            false => Err(JobsStopped::Stalled { outstanding, failures: end.failures }),
        }
    }
}

/// Measure `requests` (a load's) on the device of `charges`, which its
/// points allocate through, in this process, as the
/// measurement job measures them (`assessment::requests::measure`), each
/// walk given the [`job_time`], into `store`, until no point is
/// left expired: for a caller that holds the device already (a tool, or a
/// tiered load's transfer-queue line before it streams). Why the walks
/// could not run, or stopped before measuring the rest; a point left
/// unrecorded otherwise is the caller's to report, from what is stored.
pub fn measure_in_process(
    charges: &seismic::Charges,
    store: &dyn RecordStore<PointKey>,
    requests: &[magnitude_executor::assessment::PointRequest],
) -> Result<(), String> {
    use magnitude_executor::assessment::{ExecutorCosts, PointRequest};
    let device = charges.device();
    let (topology, info) = (device.topology(), device.info());
    let has_costs = requests.iter().any(|request| matches!(request, PointRequest::Costs(_)));
    let pending_requests = || -> Vec<PointRequest> {
        let costs_outstanding = has_costs
            .then(|| ExecutorCosts::stored(topology, info, store).ok().and_then(|stored| stored.outstanding()))
            .flatten();
        requests
            .iter()
            .filter(|request| request.outstanding(topology, info, store, costs_outstanding))
            .cloned()
            .collect()
    };
    // Cap non-expired remeasure passes: `TierCopy` has at most 4 independent
    // derived checks (`FasterBeside`, `Transfer`, `ConcurrentHostRead`,
    // `RoutedZeroCopy`), and each remeasure pass either resolves cleanly or
    // records `Unobtainable` so `outstanding` clears.
    const MAX_REMEASURE_PASSES: usize = 8;
    let mut remeasure_passes = 0usize;
    loop {
        let pending = pending_requests();
        if pending.is_empty() {
            return Ok(());
        }
        let mut measurer = Measurer::new(magnitude_executor::MEASUREMENT_ERROR_RATE, magnitude_executor::MIN_SAMPLE_SECONDS);
        let deadline = requests::JobDeadlines::new(std::time::Instant::now(), job_time());
        let (mut measured, mut failed, mut expired) = (false, None::<String>, false);
        let walked = requests::measure(
            &mut measurer,
            charges,
            store,
            &magnitude_executor::assessment::Outstanding { standing: Vec::new(), loads: pending },
            deadline,
            &mut |_| Attempt::Proceed,
            &mut |_, outcome| match outcome {
                Outcome::Loaded(_) => {}
                Outcome::Measured(_) | Outcome::Skipped(_) | Outcome::Unformed(_) => measured = true,
                Outcome::Unmade(error) => {
                    failed.get_or_insert_with(|| error.to_string());
                }
                Outcome::Failed(error) => {
                    failed.get_or_insert_with(|| error.to_string());
                }
                Outcome::Store(error) => {
                    failed.get_or_insert_with(|| error.to_string());
                }
                Outcome::Expired => expired = true,
            },
        )
        .map_err(|error| error.to_string())?;
        if let Some(error) = walked.ended.into_iter().chain(walked.failures).next() {
            return Err(error.to_string());
        }
        if !expired {
            let remaining = pending_requests();
            if remaining.is_empty() {
                return Ok(());
            }
            if !measured {
                let detail = failed
                    .as_deref()
                    .map(|reason| format!(": {reason}"))
                    .unwrap_or_default();
                return Err(format!(
                    "the measurement walk left {} request(s) pending without progress{detail}",
                    remaining.len(),
                ));
            }
            remeasure_passes += 1;
            if remeasure_passes >= MAX_REMEASURE_PASSES {
                return Err(format!(
                    "the measurement walk still had {} request(s) pending after {MAX_REMEASURE_PASSES} passes",
                    remaining.len(),
                ));
            }
            continue;
        }
        // A point begun runs to its end, so a walk whose time ended having
        // measured nothing never will.
        if !measured {
            return Err(format!(
                "the measurement walk stopped: it measured nothing{}",
                if failed.is_some() { " and failed" } else { "" }
            ));
        }
    }
}

/// The measurement job's probing of the device alone, as a job probes before
/// it measures ([`measure_machine`]): executor `executor` of the machine
/// discovered with `paths` runs each of its probes the process's store
/// (`seismic::ProgramStore::user`, which every device opens with) holds no
/// result of, in a process of its own, within `time`. A tool whose check
/// reads probed properties runs it before the load it checks; a load never
/// does.
pub fn probe_machine(
    paths: &[PathBuf],
    executor: seismic::ExecutorSelector,
    time: std::time::Duration,
) -> Result<seismic::ProbeRun, String> {
    let deadline = std::time::Instant::now() + time;
    let catalog = Devices::discover(paths).map_err(|error| error.to_string())?;
    let executor = catalog.resolve(executor).map_err(|error| error.to_string())?;
    catalog.probe(executor, &*seismic::ProgramStore::user(), deadline).map_err(|error| error.to_string())
}

/// Measure the outstanding point requests of the request's executor, in
/// the order of who waits on them ([`PointRequests::outstanding`]), by
/// the job's time from its device's opening (`requests::JobDeadlines`):
/// assessment's first, then the loads', each begun while the request's time
/// lasts formed and timed to its end, what it does not reach left for the
/// next job, its attempts released. A point that ended two jobs is not timed: it
/// is recorded unobtainable, so the executor's costs complete without it. Each attempt reaches `report`
/// before it is recorded, and each record as soon as the job stores it.
/// Returns what could not be measured, and what the job's points were made
/// in and from. The worker's measure mode runs it; a tool may run it in its
/// own process.
pub fn measure_machine(
    request: &MeasureRequest,
    report: &mut dyn FnMut(MeasureEvent),
) -> MeasureEnd {
    measure_job(request, report, &|topology, executor, records, costs| {
        let outstanding = match &request.reserved {
            Some(work) => work.clone(),
            None => PointRequests::new(&request.kernels).outstanding(topology, executor, &request.storage, records, costs)?,
        };
        Ok(outstanding.for_job())
    })
}

/// The job of [`measure_machine`] for the machine's line alone: a
/// development measurement no served engine's job takes, which a tool that
/// needs an executor's line asks for and no other figure.
#[cfg(feature = "machine-line")]
pub fn measure_line(request: &MeasureRequest, report: &mut dyn FnMut(MeasureEvent)) -> MeasureEnd {
    measure_job(request, report, &|topology, executor, records, costs| {
        Ok(magnitude_executor::assessment::line_outstanding(topology, executor, records, costs))
    })
}

/// The requests a job measures: those of the executor on the topology that
/// are outstanding beside the records, given the costs' outstanding walk.
type Requests<'a> = &'a dyn Fn(
    &seismic::DeviceTopology,
    &seismic::Executor,
    &dyn RecordStore<PointKey>,
    Option<CostWalk>,
) -> Result<magnitude_executor::assessment::Outstanding, String>;

/// Static capacity along `paths` (each distinct store's path bounded by its
/// static grant when granted, or its store capacity when ungranted).
fn paths_static_capacity(
    topology: &seismic::DeviceTopology,
    paths: &[seismic::AccessPathId],
) -> u64 {
    let mut seen = Vec::new();
    let mut total = 0u64;
    for &path_id in paths {
        let Some(path) = topology.access_path(path_id) else {
            continue;
        };
        let store_id = path.store();
        if seen.contains(&store_id) {
            continue;
        }
        seen.push(store_id);
        let Some(store) = topology.store(store_id) else {
            continue;
        };
        let cap = path.grant().map_or(store.capacity().value, |grant| {
            grant.bytes.value.min(store.capacity().value)
        });
        total = total.saturating_add(cap);
    }
    total
}

/// Static single-allocation physical capacity ceiling for a measurement point
/// in `scope` on `executor`, derived from the typed [`StoreScope`] rather than
/// string-probing keys or defaulting blindly to `DeviceOnly`.
fn point_physical_capacity(
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    scope: magnitude_executor::assessment::StoreScope,
) -> u64 {
    use magnitude_executor::assessment::StoreScope;
    let max_alloc = executor.limits().max_allocation.bytes();
    match scope {
        StoreScope::NativeKind(route_id) => topology
            .kinds()
            .iter()
            .find(|kind| kind.executor() == executor.id() && kind.native().id == route_id)
            .map(|kind| {
                let along = paths_static_capacity(topology, kind.paths());
                let cap = match kind.memory() {
                    seismic::KindMemory::Heap { bytes, .. } => along.min(bytes),
                    seismic::KindMemory::DeviceMemory | seismic::KindMemory::HostRam => along,
                };
                cap.min(max_alloc)
            })
            .unwrap_or(0),
        StoreScope::Contract(contract) => {
            paths_static_capacity(topology, executor.paths(contract)).min(max_alloc)
        }
        StoreScope::HostRam => topology.host_ram().capacity().value,
        StoreScope::DeviceAndHost => {
            let dev = paths_static_capacity(topology, executor.paths(seismic::Contract::DeviceOnly))
                .min(max_alloc);
            let shared = paths_static_capacity(topology, executor.paths(seismic::Contract::Shared))
                .min(max_alloc);
            dev.max(shared)
        }
    }
}

/// Whether `error` is a transient memory-capacity refusal that fits within the
/// store's physical capacity (`required <= store_physical_capacity`) and must
/// therefore NEVER increment `ended_jobs` or cache `Record::Unobtainable`.
fn is_transient_capacity_refusal(
    error: &magnitude_executor::assessment::ExecutorCostsError,
    store_physical_capacity: u64,
) -> bool {
    store_physical_capacity > 0
        && error
            .capacity_refusal()
            .is_some_and(|(required, _available)| required <= store_physical_capacity)
}

/// Record or release a point failure from `Outcome::Unmade` or `Outcome::Failed`.
/// Transient capacity refusals (`required <= store_physical_capacity`) release
/// the attempt marker and emit `MeasureFailure::Busy`; all other failures note
/// the failure reason on the attempt marker and emit `MeasureFailure::Point`.
fn handle_point_failure(
    markers: &AttemptMarkers,
    job: MeasureJob,
    key: PointKey,
    error: &magnitude_executor::assessment::ExecutorCostsError,
    store_physical_capacity: u64,
    failures: &mut Vec<MeasureFailure>,
    unrecorded: &RefCell<Vec<StoreError>>,
) {
    let reason = error.to_string();
    if is_transient_capacity_refusal(error, store_physical_capacity) {
        if let Err(err) = markers.release(&key, job) {
            unrecorded.borrow_mut().push(err);
        }
        failures.push(MeasureFailure::Busy { reason });
        return;
    }
    if error.is_device_lost() {
        tracing::warn!(
            point = ?key.point,
            configuration = ?key.configuration,
            %reason,
            "logical device lost on measurement point; remaining job points will be aborted"
        );
    }
    if let Err(err) = markers.note_failure(&key, job, &reason) {
        unrecorded.borrow_mut().push(err);
    }
    failures.push(MeasureFailure::Point { key, reason });
}

/// A measurement job of `requests` ([`measure_machine`]).
fn measure_job(request: &MeasureRequest, report: &mut dyn FnMut(MeasureEvent), requests: Requests<'_>) -> MeasureEnd {
    // Probes begin within a probe's limit of the job's start, so the job
    // opens within its host's `OPENING_LIMIT`.
    let probes_begin_until = std::time::Instant::now() + seismic::PROBE_LIMIT;
    let machine = |reason: String| MeasureEnd {
        failures: vec![MeasureFailure::Machine { reason }],
        held: None,
    };
    let catalog = match Devices::discover(&request.paths) {
        Ok(catalog) => catalog,
        Err(error) => return machine(error.to_string()),
    };
    // The device forms through the process's one store, as a load's does: a
    // program this job or a load compiled is loaded, not compiled again. It
    // holds no limit: the walk passes over its paths by holding them. Its
    // property probes run first, each in a process of its own, and keep
    // their results in the same store, so the device opens with them, as
    // every later load does; a probe that keeps nothing is reported, its
    // property at its safe value. A probe begins only within a probe's limit
    // of the job's start, and one begun runs to its own end; one not begun
    // leaves its property for the next job. None of it is the job's time.
    let mut probing = Vec::new();
    // An opening the device refused as busy (out of memory, or held by
    // another process) is the device's for now, not the machine's.
    let opening = |error: seismic::OpenError| match error {
        seismic::OpenError::Backend(seismic::TargetError::DeviceBusy(_)) => MeasureFailure::Busy { reason: error.to_string() },
        error => MeasureFailure::Machine { reason: error.to_string() },
    };
    let device = match catalog
        .resolve(request.executor)
        .map_err(|error| MeasureFailure::Machine { reason: error.to_string() })
        .and_then(|executor| {
            let probes = catalog
                .probe(executor, &*seismic::ProgramStore::user(), probes_begin_until)
                .map_err(opening)?;
            for kept in &probes.kept {
                tracing::info!(probe = kept.probe, result = %kept.result.line(), report = %kept.report, "probed the device");
            }
            probing.extend(probes.failures.iter().map(|failure| MeasureFailure::Probe { reason: failure.to_string() }));
            catalog
                .open_with(
                    executor,
                    seismic::DeviceOptions {
                        artifacts: None,
                        // The job's point of it (`PointRequest::GraphCost`).
                        graph_cost: None,
                    },
                )
                .map_err(opening)
        }) {
        Ok(device) => device,
        Err(failure) => return MeasureEnd { failures: vec![failure], held: None },
    };
    report(MeasureEvent::Opened);
    // The job's time runs from its device's opening, as its host's does:
    // discovering the machine, probing and opening it take none of it.
    let deadlines = requests::JobDeadlines::new(std::time::Instant::now(), request.time);
    let records = KernelCache::measurement_records(&request.kernels);
    let (topology, executor) = (device.topology(), device.info());
    let costs = StoredCosts::outstanding_of(&ExecutorCosts::stored(topology, executor, &records));
    let outstanding = requests(topology, executor, &records, costs);
    let outstanding = match outstanding {
        Ok(outstanding) => outstanding,
        Err(reason) => return machine(format!("the point requests: {reason}")),
    };
    let markers = AttemptMarkers::new(&request.kernels);
    let unrecorded = RefCell::new(Vec::new());
    let mut measurer = Measurer::new(
        magnitude_executor::MEASUREMENT_ERROR_RATE,
        magnitude_executor::MIN_SAMPLE_SECONDS,
    );
    // Reports attempts, progress, and records as the walk goes; a RefCell as the request,
    // attempting, and visiting closures all report.
    let report = RefCell::new(report);
    let total_standing = requests::standing_points(topology, executor, &outstanding.standing)
        .and_then(|points| u32::try_from(points).ok());
    let current_request: RefCell<Option<(Whose, PointRequest)>> = RefCell::new(None);
    let seen_standing: RefCell<HashSet<PointKey>> = RefCell::new(HashSet::new());
    let phase = Cell::new(MeasurementPhase::Baseline);
    let last_reported: Cell<Option<MeasurementProgress>> = Cell::new(None);
    let emit_progress = |completed: u32, next_phase: MeasurementPhase| {
        let Some(total_standing) = total_standing.filter(|&total| total > 0) else {
            return;
        };
        let clamped = completed.min(total_standing);
        let monotonic_phase = phase.get().max(next_phase);
        phase.set(monotonic_phase);
        let progress = MeasurementProgress {
            completed: clamped,
            total: total_standing,
            phase: monotonic_phase,
        };
        if last_reported.get() != Some(progress) {
            last_reported.set(Some(progress));
            (report.borrow_mut())(MeasureEvent::Progress(progress));
        }
    };
    emit_progress(0, MeasurementPhase::Baseline);
    let mut failures = probing;
    // The job's process opened its device on tallies of its own
    // (`Devices::open_with`): every byte it allocates is the job's.
    let measured = requests::measure_observed(
        &mut measurer,
        &seismic::Charges::tally(&device),
        &records,
        &outstanding,
        deadlines,
        &mut |whose, req| {
            *current_request.borrow_mut() = Some((whose, req.clone()));
            if whose == Whose::Standing {
                let completed = u32::try_from(seen_standing.borrow().len()).unwrap_or(u32::MAX);
                emit_progress(completed, requests::request_phase(req));
            }
        },
        &mut |key| {
            // A point that ended two jobs is not timed again; the measurer
            // records it unobtainable with this reason.
            match markers.unobtainable(key) {
                Ok(Some(reason)) => return Attempt::Skip(Reason::new(reason)),
                Ok(None) => {}
                Err(error) => unrecorded.borrow_mut().push(error),
            }
            let next_phase = current_request
                .borrow()
                .as_ref()
                .filter(|(whose, _)| *whose == Whose::Standing)
                .map(|(_, req)| requests::phase_of(req, key));
            if let Some(next_phase) = next_phase {
                let completed = u32::try_from(seen_standing.borrow().len()).unwrap_or(u32::MAX);
                emit_progress(completed, next_phase);
            }
            // Reported before it is recorded, so a host that kills the job
            // knows every attempt the job may have counted.
            (report.borrow_mut())(MeasureEvent::Attempting(key.clone()));
            if let Err(error) = markers.attempting(key, request.job) {
                unrecorded.borrow_mut().push(error);
            }
            Attempt::Proceed
        },
        &mut |key, outcome| {
            let is_standing = current_request
                .borrow()
                .as_ref()
                .is_some_and(|(whose, _)| *whose == Whose::Standing);
            // Only advance the displayed phase for points actually measured now; already-cached
            // `Costs(Required)` points revisited as `Loaded` during `Costs(Whole)` must not jump
            // the phase ahead to `LongContextAttention`.
            let measured_phase = (!matches!(outcome, Outcome::Loaded(_)))
                .then(|| {
                    current_request
                        .borrow()
                        .as_ref()
                        .filter(|(whose, _)| *whose == Whose::Standing)
                        .map(|(_, req)| requests::phase_of(req, &key))
                })
                .flatten();
            let resolved_standing = is_standing
                && matches!(
                    outcome,
                    Outcome::Loaded(_) | Outcome::Measured(_) | Outcome::Skipped(_) | Outcome::Unformed(_)
                );
            let record = match outcome {
                Outcome::Loaded(_) => None,
                Outcome::Measured(timing) => Some(Record::Measured(timing)),
                Outcome::Skipped(reason) => Some(Record::Unobtainable { reason }),
                // Formation is deterministic for its key: the measurer
                // recorded it unobtainable with the failure, and the job
                // reports it too.
                Outcome::Unformed(error) => {
                    let reason = error.to_string();
                    failures.push(MeasureFailure::Point {
                        key: key.clone(),
                        reason: reason.clone(),
                    });
                    Some(Record::Unobtainable {
                        reason: Reason::new(reason),
                    })
                }
                // Transient capacity refusals (`required <= point_physical_capacity`)
                // release this job's attempt marker and emit `MeasureFailure::Busy`
                // so VRAM contention from another process never increments
                // `ended_jobs` toward `ENDED_JOBS = 2` or caches `Record::Unobtainable`.
                // Non-transient failures (e.g. `required` exceeding the route's
                // physical heap or `max_allocation`) remain counted toward the two-job rule.
                Outcome::Unmade(error) => {
                    let scope = current_request
                        .borrow()
                        .as_ref()
                        .map(|(_, req)| requests::store_scope(req, &key))
                        .expect("point outcome belongs to an active measurement request");
                    let capacity = point_physical_capacity(topology, executor, scope);
                    handle_point_failure(
                        &markers,
                        request.job,
                        key,
                        &error,
                        capacity,
                        &mut failures,
                        &unrecorded,
                    );
                    return;
                }
                Outcome::Failed(error) => {
                    let scope = current_request
                        .borrow()
                        .as_ref()
                        .map(|(_, req)| requests::store_scope(req, &key))
                        .expect("point outcome belongs to an active measurement request");
                    let capacity = point_physical_capacity(topology, executor, scope);
                    handle_point_failure(
                        &markers,
                        request.job,
                        key,
                        &error,
                        capacity,
                        &mut failures,
                        &unrecorded,
                    );
                    return;
                }
                // The job's time ended before the point was begun: it was
                // never attempted, and the next job takes it.
                Outcome::Expired => return,
                // A store failure did NOT resolve the point: preserve/note the
                // attempt marker instead of resetting it via `markers.resolved`.
                Outcome::Store(error) => {
                    let reason = error.to_string();
                    if let Err(err) = markers.note_failure(&key, request.job, &reason) {
                        unrecorded.borrow_mut().push(err);
                    }
                    failures.push(MeasureFailure::Point { key, reason });
                    return;
                }
            };
            if let Err(error) = markers.resolved(&key) {
                unrecorded.borrow_mut().push(error);
            }
            if resolved_standing {
                let inserted = seen_standing.borrow_mut().insert(key.clone());
                let completed = u32::try_from(seen_standing.borrow().len()).unwrap_or(u32::MAX);
                let next_phase = measured_phase.unwrap_or_else(|| phase.get());
                if inserted || next_phase > phase.get() {
                    emit_progress(completed, next_phase);
                }
            }
            if let Some(record) = record {
                (report.borrow_mut())(MeasureEvent::Recorded(key, record));
            }
        },
    );
    let measurement = match measured {
        Ok(measurement) => measurement,
        Err(error) => return machine(error.to_string()),
    };
    failures.extend(measurement.ended.into_iter().map(|error| MeasureFailure::Machine {
        reason: error.to_string(),
    }));
    failures.extend(
        measurement
            .failures
            .into_iter()
            .map(|error| MeasureFailure::Figure {
                reason: error.to_string(),
            }),
    );
    failures.extend(
        unrecorded
            .into_inner()
            .into_iter()
            .map(|error| MeasureFailure::Attempt {
                reason: error.to_string(),
            }),
    );
    MeasureEnd {
        failures,
        held: Some(measurement.held),
    }
}

/// Run the measurement job of `request` in the worker at the other end of
/// `transport`, passing each attempt and each record it stores to `report`
/// as the worker reports it. Returns what the job could not measure, or how
/// it was lost. Blocking until the worker reports its outcome or its stream
/// ends: the caller keeps the job's hang guard ([`hang_silence`]) over the
/// events and ends the process.
pub fn measure_worker(
    transport: impl HostTransport,
    request: MeasureRequest,
    report: impl FnMut(MeasureEvent),
) -> Result<Vec<MeasureFailure>, JobLost> {
    observed(transport, Some(HostMessage::Measure { request }), report)
}

/// [`measure_worker`] for a job its process was given directly, which
/// reports over `transport` ([`report_measurement`]): a tool's own job
/// process.
pub fn observe_measurement(
    transport: impl HostTransport,
    report: impl FnMut(MeasureEvent),
) -> Result<Vec<MeasureFailure>, JobLost> {
    observed(transport, None, report)
}

/// A job's events read off `transport`, once its worker greeted this build
/// (and was sent `first`, where it takes its job from its host), each
/// reported as it comes, until its outcome.
fn observed(
    transport: impl HostTransport,
    first: Option<HostMessage>,
    mut report: impl FnMut(MeasureEvent),
) -> Result<Vec<MeasureFailure>, JobLost> {
    let (mut receiver, mut sender) = transport.split();
    let ended = "it reported its outcome";
    let lost = |lost: Lost| JobLost(lost.reason);
    handshake(&mut sender, &mut receiver, first, ended, lost)?;
    // The device opens once, before any point: a host reads a job that
    // reported no opening as one that could not open the machine.
    let mut opened = false;
    loop {
        match receive(&mut receiver, ended, lost)? {
            WorkerMessage::Opened if !opened => {
                opened = true;
                report(MeasureEvent::Opened);
            }
            WorkerMessage::MeasureProgress { progress } if opened => report(MeasureEvent::Progress(progress)),
            WorkerMessage::Attempting { key } if opened => report(MeasureEvent::Attempting(key)),
            WorkerMessage::Recorded { key, record } if opened => report(MeasureEvent::Recorded(key, record)),
            WorkerMessage::Attempting { .. }
            | WorkerMessage::MeasureProgress { .. }
            | WorkerMessage::Recorded { .. } => {
                return Err(JobLost("a point was reported before the device opened".into()))
            }
            WorkerMessage::MeasureFinished { failures } => return Ok(failures),
            _ => return Err(JobLost("unexpected message during measurement".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A point a job ends on once may be attempted again; the second job it
    /// ends makes it unobtainable. A point that resolves clears the count,
    /// and every key counts on its own.
    #[test]
    fn a_key_that_ends_two_jobs_becomes_unobtainable() {
        let kernels = tempfile::tempdir().unwrap();
        let markers = AttemptMarkers::new(kernels.path());
        let key = "cuda driver 12.8: launch chain";
        // The first job ends while timing the point.
        markers.attempting(&key, MeasureJob(1)).unwrap();
        assert_eq!(markers.unobtainable(&key).unwrap(), None);
        // The second resolves it: the first was a transient.
        markers.attempting(&key, MeasureJob(2)).unwrap();
        markers.resolved(&key).unwrap();
        assert_eq!(markers.unobtainable(&key).unwrap(), None);
        // Two jobs end on it in a row.
        markers.attempting(&key, MeasureJob(3)).unwrap();
        let markers = AttemptMarkers::new(kernels.path());
        markers.attempting(&key, MeasureJob(4)).unwrap();
        let reason = markers.unobtainable(&key).unwrap();
        assert!(reason.is_some_and(|reason| reason.contains("ended 2 measurement jobs")));
        // Another driver's key is its own.
        let other = "cuda driver 13.0: launch chain";
        assert_eq!(markers.unobtainable(&other).unwrap(), None);
    }

    /// A killed job's attempt is released, not counted: only the job's
    /// own attempt, and an earlier job's ended attempt still counts.
    #[test]
    fn a_killed_attempt_is_released() {
        let kernels = tempfile::tempdir().unwrap();
        let markers = AttemptMarkers::new(kernels.path());
        let key = "vulkan driver 580: composition chain";
        // A job ends on the point, then the next is killed on it twice.
        markers.attempting(&key, MeasureJob(1)).unwrap();
        markers.attempting(&key, MeasureJob(2)).unwrap();
        markers.release(&key, MeasureJob(2)).unwrap();
        // Releasing again, or another job's release, changes nothing.
        markers.release(&key, MeasureJob(2)).unwrap();
        markers.release(&key, MeasureJob(3)).unwrap();
        markers.attempting(&key, MeasureJob(3)).unwrap();
        markers.release(&key, MeasureJob(3)).unwrap();
        assert_eq!(markers.record(&key).unwrap().ended_jobs, 1);
        assert_eq!(markers.unobtainable(&key).unwrap(), None);
    }

    /// Repeated clean shutdowns across process restarts release each active
    /// attempt and never poison a point as unobtainable, while two genuine
    /// unreleased crashes still bound retries at `ENDED_JOBS`.
    #[test]
    fn repeated_released_shutdowns_never_poison_while_genuine_crashes_still_bound() {
        let kernels = tempfile::tempdir().unwrap();
        let key = PointKey {
            subject: seismic::PointSubject::executor(&seismic::Identity {
                physical: seismic::PhysicalIdentity::Uuid([9; 16]),
                backend: seismic::BackendName::Metal,
                driver: "27.2.1".into(),
            }),
            kernels: Vec::new(),
            configuration: Default::default(),
            point: [("converted".to_owned(), 64)].into(),
        };
        for job_id in 1..=5 {
            let markers = AttemptMarkers::new(kernels.path());
            markers.attempting(&key, MeasureJob(job_id)).unwrap();
            release_killed(kernels.path(), MeasureJob(job_id), &key).unwrap();
            assert_eq!(markers.record(&key).unwrap().ended_jobs, 0);
            assert_eq!(markers.unobtainable(&key).unwrap(), None);
        }
        // Two genuine worker crashes (never released) still mark the point unobtainable.
        let markers = AttemptMarkers::new(kernels.path());
        markers.attempting(&key, MeasureJob(10)).unwrap();
        assert_eq!(markers.unobtainable(&key).unwrap(), None);
        markers.attempting(&key, MeasureJob(11)).unwrap();
        let reason = markers.unobtainable(&key).unwrap();
        assert!(reason.is_some_and(|reason| reason.contains("ended 2 measurement jobs")));
    }

    /// Failure diagnostics recorded on ended or hung jobs are preserved into the
    /// `Unobtainable` reason instead of being discarded, and a stale job cannot
    /// overwrite a newer job's diagnostic.
    #[test]
    fn attempt_failure_diagnostics_survive_into_unobtainable_reason() {
        let kernels = tempfile::tempdir().unwrap();
        let key = PointKey {
            subject: seismic::PointSubject::executor(&seismic::Identity {
                physical: seismic::PhysicalIdentity::Uuid([4; 16]),
                backend: seismic::BackendName::Cuda,
                driver: "570.124".into(),
            }),
            kernels: Vec::new(),
            configuration: Default::default(),
            point: [("probe".to_owned(), 1)].into(),
        };
        let markers = AttemptMarkers::new(kernels.path());
        markers.attempting(&key, MeasureJob(1)).unwrap();
        record_attempt_failure(
            kernels.path(),
            MeasureJob(1),
            &key,
            "hung after 250s; worker diagnostics: NVRTC stalled",
        )
        .unwrap();
        // Job 2 starts and dies abruptly without writing a new note: job 1's diagnostic is kept.
        markers.attempting(&key, MeasureJob(2)).unwrap();
        // Stale job 1 cannot overwrite job 2's record.
        record_attempt_failure(kernels.path(), MeasureJob(1), &key, "stale note").unwrap();
        let reason = markers.unobtainable(&key).unwrap().expect("should be unobtainable");
        assert!(reason.contains("ended 2 measurement jobs"), "{reason}");
        assert!(reason.contains("hung after 250s; worker diagnostics: NVRTC stalled"), "{reason}");

        // Job 2 writing a fresher diagnostic supersedes job 1's note.
        record_attempt_failure(
            kernels.path(),
            MeasureJob(2),
            &key,
            "CUDA_ERROR_OUT_OF_MEMORY allocating operand",
        )
        .unwrap();
        let updated = markers.unobtainable(&key).unwrap().expect("should be unobtainable");
        assert!(updated.contains("CUDA_ERROR_OUT_OF_MEMORY allocating operand"), "{updated}");
        assert!(!updated.contains("NVRTC stalled"), "{updated}");
    }

    /// Pre-upgrade unscoped `Record::Unobtainable` records written by older
    /// Magnitude releases are treated as absent by `KernelCache::measurement_records`
    /// while valid `Record::Measured` records are preserved intact.
    #[test]
    fn measurement_records_invalidates_legacy_unobtainable_while_keeping_measured() {
        let kernels = tempfile::tempdir().unwrap();
        let legacy = JsonFileStore::new(&kernels.path().join("records"));
        let current = KernelCache::measurement_records(kernels.path());
        let measured_key = PointKey {
            subject: seismic::PointSubject::executor(&seismic::Identity {
                physical: seismic::PhysicalIdentity::Uuid([1; 16]),
                backend: seismic::BackendName::Cuda,
                driver: "570.124".into(),
            }),
            kernels: Vec::new(),
            configuration: Default::default(),
            point: [("good".to_owned(), 1)].into(),
        };
        let poisoned_key = PointKey {
            subject: measured_key.subject.clone(),
            kernels: Vec::new(),
            configuration: Default::default(),
            point: [("poisoned".to_owned(), 2)].into(),
        };
        let timing = seismic::measure::Timing {
            median: 0.001,
            interval: Some((0.0009, 0.0011)),
            samples: 8,
        };
        RecordStore::store(&legacy, &measured_key, &Record::Measured(timing.into())).unwrap();
        RecordStore::store(
            &legacy,
            &poisoned_key,
            &Record::Unobtainable {
                reason: Reason::new("measuring it ended 2 measurement jobs on this hardware and driver"),
            },
        )
        .unwrap();

        assert_eq!(RecordStore::load(&current, &measured_key).unwrap(), Some(Record::Measured(timing.into())));
        assert_eq!(RecordStore::load(&current, &poisoned_key).unwrap(), None);

        // Current build's own Unobtainable persists within the same build.
        let fresh = Record::Unobtainable {
            reason: Reason::new("measuring it ended 2 measurement jobs (last failure: hung after 250s)"),
        };
        RecordStore::store(&current, &poisoned_key, &fresh).unwrap();
        assert_eq!(RecordStore::load(&current, &poisoned_key).unwrap(), Some(fresh));
    }

    /// In-process jobs on the host's CPU executor, their records and their
    /// model store in `root`, the first job given no time.
    fn cut_off_jobs(root: &Path) -> InProcessJobs {
        let topology = Devices::discover(&[]).unwrap().topology();
        let executor = topology.executors().iter().find(|executor| executor.backend() == seismic::BackendName::Cpu).unwrap().clone();
        InProcessJobs {
            request: MeasureRequest {
                reserved: None,
                paths: Vec::new(),
                kernels: root.to_path_buf(),
                storage: root.to_path_buf(),
                executor: executor.selector(),
                job: MeasureJob(0),
                time: std::time::Duration::ZERO,
            },
            topology,
            executors: vec![executor],
            #[cfg(feature = "machine-line")]
            line: false,
        }
    }

    /// A job given no time stores nothing: it begins no point, leaving every
    /// one unrecorded, and reports it measured nothing, with no failure of
    /// its own. The next, given a job's time, begins its points and measures.
    #[test]
    fn a_job_given_no_time_leaves_every_point_to_the_next() {
        let root = tempfile::tempdir().unwrap();
        let mut jobs = cut_off_jobs(root.path());
        match jobs.run() {
            Err(JobsStopped::Stalled { failures, .. }) => {
                assert!(failures.iter().all(|failure| !failure.fails_job()), "{failures:?}")
            }
            Err(stopped) => panic!("{stopped}"),
            Ok(_) => panic!("a job given no time measured"),
        }
        jobs.request.time = job_time();
        let run = jobs.run().unwrap();
        assert_eq!(jobs.request.job, MeasureJob(2), "the cut-off job stored nothing, and the next measured");
        assert!(run.failures.iter().all(|failure| !failure.fails_job()), "{:?}", run.failures);
    }

    /// Issue #448: transient VRAM capacity refusals (`required <= store_physical_capacity`)
    /// must release the attempt marker, emit `MeasureFailure::Busy`, NEVER increment
    /// `ended_jobs` toward `ENDED_JOBS = 2` or poison `Record::Unobtainable`, and recover
    /// cleanly once memory frees up; structurally oversized allocations (`required >
    /// store_physical_capacity`) still count toward `ENDED_JOBS = 2`.
    #[test]
    fn transient_capacity_refusal_releases_attempt_emits_busy_and_recovers_on_retry() {
        use magnitude_executor::assessment::ExecutorCostsError;

        const GIB: u64 = 1 << 30;
        const STORE_CAPACITY: u64 = 12 * GIB;

        let kernels = tempfile::tempdir().unwrap();
        let markers = AttemptMarkers::new(kernels.path());
        let key = PointKey {
            subject: seismic::PointSubject::executor(&seismic::Identity {
                physical: seismic::PhysicalIdentity::Uuid([0x48; 16]),
                backend: seismic::BackendName::Cuda,
                driver: "550.144".into(),
            }),
            kernels: Vec::new(),
            configuration: Default::default(),
            point: [("probe".to_owned(), 1)].into(),
        };

        let transient = ExecutorCostsError::with_capacity_refusal(
            "rotated operands: the driver refused an allocation of 1073741824 bytes",
            Some((1 * GIB, 256 << 20)),
        );
        assert!(is_transient_capacity_refusal(&transient, STORE_CAPACITY));

        // 5 consecutive contended jobs: none increments `ended_jobs`, none marks
        // the point unobtainable, and every job reports `MeasureFailure::Busy`.
        for job_id in 1..=5 {
            let job = MeasureJob(job_id);
            markers.attempting(&key, job).unwrap();
            let mut failures = Vec::new();
            let unrecorded = RefCell::new(Vec::new());
            handle_point_failure(
                &markers,
                job,
                key.clone(),
                &transient,
                STORE_CAPACITY,
                &mut failures,
                &unrecorded,
            );
            assert!(unrecorded.borrow().is_empty());
            assert_eq!(markers.record(&key).unwrap().ended_jobs, 0);
            assert_eq!(markers.unobtainable(&key).unwrap(), None);
            assert!(
                matches!(failures.as_slice(), [MeasureFailure::Busy { .. }]),
                "expected Busy failure, got {failures:?}"
            );
        }

        // Once external VRAM is freed, the next job succeeds and resolves cleanly.
        markers.attempting(&key, MeasureJob(6)).unwrap();
        markers.resolved(&key).unwrap();
        assert_eq!(markers.record(&key).unwrap().ended_jobs, 0);
        assert_eq!(markers.unobtainable(&key).unwrap(), None);

        // Contrast: a point requiring MORE than physical store capacity (20 GiB > 12 GiB)
        // is NOT transient and still counts toward `ENDED_JOBS = 2`.
        let oversized = ExecutorCostsError::with_capacity_refusal(
            "rotated operands: allocation requires 21474836480 bytes",
            Some((20 * GIB, 12 * GIB)),
        );
        assert!(!is_transient_capacity_refusal(&oversized, STORE_CAPACITY));
        for job_id in 10..=11 {
            let job = MeasureJob(job_id);
            markers.attempting(&key, job).unwrap();
            let mut failures = Vec::new();
            let unrecorded = RefCell::new(Vec::new());
            handle_point_failure(
                &markers,
                job,
                key.clone(),
                &oversized,
                STORE_CAPACITY,
                &mut failures,
                &unrecorded,
            );
            assert!(matches!(failures.as_slice(), [MeasureFailure::Point { .. }]));
        }
        let reason = markers
            .unobtainable(&key)
            .unwrap()
            .expect("oversized allocation becomes unobtainable after ENDED_JOBS");
        assert!(reason.contains("ended 2 measurement jobs"), "{reason}");
    }

    /// Issue #507: `ExecutionError::DeviceLost` on point #1 records failure on point #1
    /// (so a genuinely hanging point is still accounted for) without touching point #2's
    /// attempt markers.
    #[test]
    fn device_lost_records_only_the_triggering_point_and_leaves_other_points_untouched() {
        use magnitude_executor::assessment::ExecutorCostsError;

        let kernels = tempfile::tempdir().unwrap();
        let markers = AttemptMarkers::new(kernels.path());
        let subject = seismic::PointSubject::executor(&seismic::Identity {
            physical: seismic::PhysicalIdentity::Uuid([0x57; 16]),
            backend: seismic::BackendName::Vulkan,
            driver: "25.2.8".into(),
        });
        let key1 = PointKey {
            subject: subject.clone(),
            kernels: Vec::new(),
            configuration: [("rows".to_owned(), 64)].into(),
            point: [("features".to_owned(), 4096)].into(),
        };
        let key2 = PointKey {
            subject,
            kernels: Vec::new(),
            configuration: [("rows".to_owned(), 64)].into(),
            point: [("features".to_owned(), 8192)].into(),
        };

        let lost = ExecutorCostsError::with_device_lost(
            "timing a point: device lost: vkGetQueryPoolResults: The logical device has been lost",
        );
        assert!(lost.is_device_lost());
        let job = MeasureJob(1);
        markers.attempting(&key1, job).unwrap();
        let mut failures = Vec::new();
        let unrecorded = RefCell::new(Vec::new());
        handle_point_failure(
            &markers,
            job,
            key1.clone(),
            &lost,
            16 << 30,
            &mut failures,
            &unrecorded,
        );
        assert!(unrecorded.borrow().is_empty());
        assert_eq!(markers.record(&key1).unwrap().ended_jobs, 1);
        assert_eq!(
            markers.record(&key2).unwrap().ended_jobs,
            0,
            "subsequent point must never have its AttemptMarkers touched when walk aborts on DeviceLost"
        );
        assert!(matches!(
            failures.as_slice(),
            [MeasureFailure::Point { key, .. }] if *key == key1
        ));
    }

    /// Issue #539: `point_physical_capacity` must bound a confined route's
    /// capacity by that route's own Vulkan heap size and `max_allocation`
    /// rather than summing raw `HostRam` + `DeviceMemory` store capacities.
    ///
    /// On a Windows 11 Ryzen 5 7530U (16 GB RAM, 256 MiB `heap[0]` DL carve-out,
    /// 7.45 GiB `heap[1]` shared, 2 GiB `max_allocation`):
    /// - A 1 GiB allocation refused on `route = 0` (256 MiB heap) exceeds
    ///   `point_physical_capacity` (256 MiB), so it counts toward `ENDED_JOBS = 2`
    ///   and becomes `Record::Unobtainable` instead of looping forever as `Busy`.
    /// - A 256 MiB allocation refused on `route = 1` (7.45 GiB heap, 2 GiB
    ///   `max_allocation`) is still treated as transient `Busy` (Issue #448).
    /// - An allocation exceeding `max_allocation` (3 GiB > 2 GiB) on `route = 1`
    ///   is permanent (`MeasureFailure::Point`), not transient `Busy`.
    #[test]
    fn ryzen_7530u_route_capacity_classifies_oversized_carveout_refusal_as_permanent() {
        use magnitude_executor::assessment::ExecutorCostsError;

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let topology = seismic::fixtures::recorded::ryzen_7530u_windows();
        let gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
            seismic::fixtures::RYZEN_7530U_WINDOWS_UUID,
        ));
        let executor = seismic::fixtures::executor(&topology, seismic::BackendName::Vulkan, &gpu);
        let subject = seismic::PointSubject::executor(
            &topology.executor_identity(executor.id()).unwrap(),
        );
        let key_for_route = |route: u64| PointKey {
            subject: subject.clone(),
            kernels: Vec::new(),
            configuration: [("rows".to_owned(), 1)].into(),
            point: [("storage".to_owned(), 0), ("route".to_owned(), route)].into(),
        };

        let key_carveout = key_for_route(0);
        let key_shared = key_for_route(1);
        let req_costs = magnitude_executor::assessment::PointRequest::Costs(
            magnitude_executor::assessment::CostWalk::Required,
        );
        let scope_carveout = requests::store_scope(&req_costs, &key_carveout);
        let scope_shared = requests::store_scope(&req_costs, &key_shared);
        assert_eq!(
            point_physical_capacity(&topology, executor, scope_carveout),
            256 * MIB,
            "route 0 is confined to the 256 MiB carve-out heap"
        );
        assert_eq!(
            point_physical_capacity(&topology, executor, scope_shared),
            2 * GIB,
            "route 1 on the 7.45 GiB shared heap is capped by max_allocation (2 GiB)"
        );

        let kernels = tempfile::tempdir().unwrap();
        let markers = AttemptMarkers::new(kernels.path());

        // Exact refusal from Issue #539 on route 0: 1 GiB + 32 B > 256 MiB -> permanent!
        let oversized_carveout = ExecutorCostsError::with_capacity_refusal(
            "rotated operands: allocation requires 1073741856 bytes; 252929328 bytes available",
            Some((1_073_741_856, 252_929_328)),
        );
        let carveout_cap = point_physical_capacity(&topology, executor, scope_carveout);
        assert!(!is_transient_capacity_refusal(&oversized_carveout, carveout_cap));
        for job_id in 1..=2 {
            let job = MeasureJob(job_id);
            markers.attempting(&key_carveout, job).unwrap();
            let mut failures = Vec::new();
            let unrecorded = RefCell::new(Vec::new());
            handle_point_failure(
                &markers,
                job,
                key_carveout.clone(),
                &oversized_carveout,
                carveout_cap,
                &mut failures,
                &unrecorded,
            );
            assert!(matches!(failures.as_slice(), [MeasureFailure::Point { .. }]));
        }
        assert!(
            markers.unobtainable(&key_carveout).unwrap().is_some(),
            "structurally oversized refusal on 256 MiB heap must settle as unobtainable after 2 jobs"
        );

        // Transient refusal on route 1 (256 MiB <= 2 GiB): still Busy (Issue #448).
        let shared_cap = point_physical_capacity(&topology, executor, scope_shared);
        let transient_shared = ExecutorCostsError::with_capacity_refusal(
            "rotated operands: allocation requires 268435456 bytes; 67108864 bytes available",
            Some((256 * MIB, 64 * MIB)),
        );
        assert!(is_transient_capacity_refusal(&transient_shared, shared_cap));
        let job = MeasureJob(3);
        markers.attempting(&key_shared, job).unwrap();
        let mut failures = Vec::new();
        let unrecorded = RefCell::new(Vec::new());
        handle_point_failure(
            &markers,
            job,
            key_shared.clone(),
            &transient_shared,
            shared_cap,
            &mut failures,
            &unrecorded,
        );
        assert!(matches!(failures.as_slice(), [MeasureFailure::Busy { .. }]));
        assert_eq!(markers.record(&key_shared).unwrap().ended_jobs, 0);

        // Oversized refusal exceeding max_allocation (3 GiB > 2 GiB) on route 1: permanent.
        let over_max_alloc = ExecutorCostsError::with_capacity_refusal(
            "rotated operands: allocation requires 3221225472 bytes",
            Some((3 * GIB, 2 * GIB)),
        );
        assert!(!is_transient_capacity_refusal(&over_max_alloc, shared_cap));
    }

    /// Requests and outcomes cross the process encoding.
    #[test]
    fn measurement_messages_round_trip_through_the_worker_encoding() {
        let request = MeasureRequest {
            reserved: Some(magnitude_executor::assessment::Outstanding {
                standing: vec![PointRequest::Costs(CostWalk::Required)],
                loads: vec![PointRequest::TierCopy],
            }),
            paths: vec!["/models".into(), "/cache".into()],
            kernels: "/cache/kernels".into(),
            storage: "/models".into(),
            executor: seismic::ExecutorSelector::Cuda { uuid: [7; 16] },
            job: MeasureJob(9),
            time: std::time::Duration::from_millis(9_500),
        };
        let encoded = postcard::to_allocvec(&HostMessage::Measure {
            request: request.clone(),
        })
        .unwrap();
        let HostMessage::Measure { request: decoded } = postcard::from_bytes(&encoded).unwrap()
        else {
            panic!("the request changed shape")
        };
        assert_eq!(decoded, request);
        let failures = vec![
            MeasureFailure::Machine {
                reason: "no executor".into(),
            },
            MeasureFailure::Attempt {
                reason: "read-only cache".into(),
            },
            MeasureFailure::Figure {
                reason: "no implementation".into(),
            },
        ];
        let encoded = postcard::to_allocvec(&WorkerMessage::MeasureFinished {
            failures: failures.clone(),
        })
        .unwrap();
        let WorkerMessage::MeasureFinished { failures: decoded } =
            postcard::from_bytes(&encoded).unwrap()
        else {
            panic!("the outcome changed shape")
        };
        assert_eq!(decoded, failures);
    }
}
