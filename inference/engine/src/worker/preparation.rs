//! Loading with preparation: the one way a host loads a model, and the one
//! way a model's kernels are searched.
//!
//! A load never searches. The search runs in a Prepare worker, a process of
//! its own that publishes each tuning unit's record to the kernel cache and
//! exits; a load, in another process, reads the records. So nothing the
//! search allocated exists in the process that serves, and a first load's
//! serving process is a later load's.
//!
//! [`load_prepared`] is the sequence every host runs. The load is first
//! asked to report tuning units without a stored record: one that finds
//! every unit decided is simply the load, at no further cost. One that meets
//! such a unit places nothing and ends; the model's Prepare then runs to its
//! end and its process is shown gone; and the load is started again, now
//! total: a unit still without a record, because the Prepare was stopped,
//! failed or could not run, is served at its canonical default. A load
//! under a development pin that tunes nothing is total from the start: no
//! Prepare runs for it.

use super::client::prepare_worker;
use super::protocol::{HostMessage, LoadProgress, WorkerMessage};
use super::transport::{FramedTransport, HostTransport};
use crate::error::{LoadError, PreviewError};
use crate::execution::LoadAttempt;
use crate::options::ExecutionManifest;
use magnitude_executor::{UnpreparedUnits, pinned_tuning};
use magnitude_scheduler::PrefillAllowance;
use magnitude_service_utils::worker_ipc::{
    SpawnedWorkerChild, WorkerChildProcess, WorkerDiagnostics, clone_command, spawn_worker_child,
};
use std::fs::File;
use std::future::Future;
use std::io::BufReader;
use std::process::{Command, ExitStatus};

/// A worker process a host started for one request.
pub struct WorkerProcess<T, R> {
    /// The host's end of the process's transport.
    pub transport: T,
    /// Returns how the process ended, once it no longer exists; an error
    /// when that cannot be established. A worker that reported its outcome,
    /// or whose stream ended, exits on its own and is waited for, never
    /// killed: killing it would skip everything a normal exit completes, the
    /// system's compiled-kernel cache its search wrote among it. Only a
    /// worker that reported nothing and may still run is ended.
    pub retire: R,
}

/// What a worker had told its host when the host retires it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerReport {
    /// The worker reported its outcome: it is exiting on its own.
    Reported,
    /// The worker's stream ended before it reported an outcome: its process
    /// is ending, on its own or killed, and its exit says how.
    Ended,
    /// The worker reported no outcome and its stream did not end: it broke
    /// the protocol or its stream failed, and it may still run.
    Unreported,
}

/// How a retired worker's process ended ([`WorkerProcess::retire`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerEnd {
    /// It ended on its own, with this status: an exit code, or the signal
    /// that ended it (a crash, or a kill from outside, such as the
    /// system's under memory pressure).
    Exited(ExitStatus),
    /// Its host ended it, having had no outcome from it.
    Stopped,
    /// No process was there to observe: a worker in the host's own process.
    Unobserved,
}

impl std::fmt::Display for WorkerEnd {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exited(status) => write!(formatter, "its process ended: {status}"),
            Self::Stopped => formatter.write_str("its host ended its process"),
            Self::Unobserved => formatter.write_str("no process was observed"),
        }
    }
}

/// What became of preparation in a [`load_prepared`]. None of these fails
/// the load.
#[derive(Debug)]
pub enum Preparation {
    /// The load found every tuning unit decided, or a development pin
    /// decides them: nothing was started besides it.
    Unneeded,
    /// The load met a unit without a record, the Prepare ran to its end,
    /// and the load that followed read its records.
    Prepared,
    /// The manifest names no kernel cache, so no record could reach the
    /// load: no Prepare was started, and the load serves canonical defaults.
    Unshared,
    /// The Prepare did not run to its end. The records it published stand;
    /// the load serves canonical defaults for the units without one.
    Incomplete(LoadError),
}

/// Whether one price-settling attempt inside [`run_priced`] recorded
/// measurement progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettleProgress {
    /// At least one new measurement record was stored (or the outstanding
    /// request set shrank). Another preview/settle cycle is warranted even
    /// when the coarse pending request (such as a multi-point
    /// `CostWalk::Required`) still has points left to measure.
    Progressed,
    /// Settling ended without recording progress (for example, the job failed,
    /// stalled, or stored nothing). Continue only if the pending set itself
    /// changed; otherwise propagate `PricesPending`.
    Unchanged,
}

/// Failure of the `run` capability inside [`run_priced`].
pub enum PricedFailure<H, C, S = ()> {
    /// A load or Prepare worker failed with [`LoadError`], carrying caller
    /// context `C` and returning caller state `S` so [`run_priced`] can retry
    /// on [`LoadError::PricesPending`] without shared interior mutability.
    Load(LoadError, C, S),
    /// A non-worker host failure; propagated immediately without settling.
    Host(H),
}

/// Final error returned by [`run_priced`].
#[derive(Debug)]
pub enum PricedError<H, C> {
    /// Preview failed (including [`PreviewError::PricesPending`] when settling
    /// left the pending set unchanged).
    Preview(PreviewError),
    /// A load or Prepare worker failed (including [`LoadError::PricesPending`]
    /// when settling made no progress).
    Load(LoadError, C),
    /// A host capability (`settle`, `acquire_device`, or `run`) failed.
    Host(H),
}

/// Run a priced operation (`load_prepared` or `prepare`) as the single owner
/// of price settling and device-hold release/re-acquire.
///
/// 1. Acquire the device via `acquire_device` first so any background holder
///    (measurement or optimization) is preempted and retired before live
///    memory is observed.
/// 2. Preview while holding the device. If preview reports
///    [`PreviewError::PricesPending`], release the device via `release_device`
///    first (never settling while holding the device), compare its typed
///    pending set against the previous attempt's: if unchanged and the last
///    settle reported [`SettleProgress::Unchanged`], propagate the pending
///    error immediately; otherwise call `settle` and return to step 1.
///    If preview reports any other error, release the device and propagate it.
/// 3. Run the operation with the preview, held device, and caller state `S`.
///    If it reports [`LoadError::PricesPending`], release the device via
///    `release_device` first (never settling while holding the device),
///    compare its typed pending set against the previous load attempt's: if
///    unchanged and the last load settle reported [`SettleProgress::Unchanged`],
///    propagate the pending error immediately; otherwise call `settle` and
///    return to step 1 with the returned state `S`.
pub async fn run_priced<P, D, S, T, H, C, PF, SF, AF, RF>(
    mut preview: impl FnMut() -> PF,
    mut settle: impl FnMut() -> SF,
    mut acquire_device: impl FnMut() -> AF,
    mut release_device: impl FnMut(D),
    mut state: S,
    mut run: impl FnMut(&P, &D, S) -> RF,
) -> Result<(T, P, D), PricedError<H, C>>
where
    PF: Future<Output = Result<P, PreviewError>>,
    SF: Future<Output = Result<SettleProgress, H>>,
    AF: Future<Output = Result<D, H>>,
    RF: Future<Output = Result<T, PricedFailure<H, C, S>>>,
{
    let mut previous_preview_pending: Option<crate::error::PendingPrices> = None;
    let mut last_preview_settle = SettleProgress::Progressed;
    let mut previous_load_pending: Option<crate::error::PendingPrices> = None;
    let mut last_load_settle = SettleProgress::Progressed;
    loop {
        let mut preview_settled = false;
        let (previewed, device) = loop {
            let device = acquire_device().await.map_err(PricedError::Host)?;
            match preview().await {
                Ok(value) => {
                    previous_preview_pending = None;
                    last_preview_settle = SettleProgress::Progressed;
                    break (value, device);
                }
                Err(PreviewError::PricesPending { reason, pending }) => {
                    release_device(device);
                    if previous_preview_pending.as_ref() == Some(&pending)
                        && last_preview_settle == SettleProgress::Unchanged
                    {
                        return Err(PricedError::Preview(PreviewError::PricesPending {
                            reason,
                            pending,
                        }));
                    }
                    tracing::info!(%reason, "the load waits for the machine's standing figures");
                    previous_preview_pending = Some(pending);
                    last_preview_settle = settle().await.map_err(PricedError::Host)?;
                    preview_settled = true;
                }
                Err(error) => {
                    release_device(device);
                    return Err(PricedError::Preview(error));
                }
            }
        };
        if preview_settled {
            previous_load_pending = None;
            last_load_settle = SettleProgress::Progressed;
        }
        match run(&previewed, &device, state).await {
            Ok(value) => return Ok((value, previewed, device)),
            Err(PricedFailure::Load(error @ LoadError::PricesPending { .. }, context, returned)) => {
                release_device(device);
                let LoadError::PricesPending { ref reason, ref pending } = error else {
                    unreachable!();
                };
                if previous_load_pending.as_ref() == Some(pending)
                    && last_load_settle == SettleProgress::Unchanged
                {
                    return Err(PricedError::Load(error, context));
                }
                tracing::info!(%reason, "the load waits for the machine's standing figures");
                previous_load_pending = Some(pending.clone());
                last_load_settle = settle().await.map_err(PricedError::Host)?;
                state = returned;
            }
            Err(PricedFailure::Load(error, context, _)) => {
                return Err(PricedError::Load(error, context));
            }
            Err(PricedFailure::Host(error)) => return Err(PricedError::Host(error)),
        }
    }
}

/// Load `manifest`'s model, having its kernels searched first when records
/// are missing.
///
/// `load` makes one attempt to load, in the mode it is given; when it
/// returns [`LoadAttempt::Unprepared`], nothing of that attempt may remain
/// (a worker process has ended; an in-process attempt has dropped all it
/// opened). `start_prepare` starts a worker process for the model's
/// Prepare, whose progress reaches `prepare_progress`.
///
/// Besides `load`'s own failures and [`LoadError::PricesPending`] (which a
/// caller handles through [`run_priced`]), the only failure is a Prepare
/// process that cannot be shown to have ended: a load beside it would share
/// the device with a search. A Prepare that reported its outcome is waited
/// for and never killed ([`WorkerProcess::retire`]).
pub fn load_prepared<L, T, R>(
    manifest: &ExecutionManifest,
    mut load: impl FnMut(UnpreparedUnits) -> Result<LoadAttempt<L>, LoadError>,
    start_prepare: impl FnOnce() -> Result<WorkerProcess<T, R>, LoadError>,
    prepare_progress: impl FnMut(LoadProgress),
) -> Result<(L, Preparation), LoadError>
where
    T: HostTransport,
    R: FnOnce(WorkerReport) -> Result<WorkerEnd, String>,
{
    // Without a kernel cache a Prepare's records reach no load.
    if manifest.kernel_cache.is_none() {
        return Ok((serve_defaults(&mut load)?, Preparation::Unshared));
    }
    if pinned_tuning::tunes_nothing() {
        return Ok((serve_defaults(&mut load)?, Preparation::Unneeded));
    }
    let planned_prefill_rows = match load(UnpreparedUnits::Report)? {
        LoadAttempt::Loaded(loaded) => return Ok((*loaded, Preparation::Unneeded)),
        LoadAttempt::Unprepared { planned_prefill_rows } => planned_prefill_rows,
    };
    let mut searched = manifest.clone();
    if let Some(rows) = planned_prefill_rows {
        searched.service.prefill = PrefillAllowance::Explicit(rows);
    }
    let preparation = prepare(&searched, start_prepare, prepare_progress)?;
    Ok((serve_defaults(&mut load)?, preparation))
}

/// Run `manifest`'s Prepare to its end in the worker process `start`
/// starts, reporting its progress, and return once that process no longer
/// exists. [`load_prepared`] does this for a load that found records
/// missing; a host calls it directly only to prepare a model no load is
/// waiting for (after an installation).
///
/// [`LoadError::PricesPending`] and [`LoadError::DeviceLost`] are returned as
/// `Err` (never absorbed as [`Preparation::Incomplete`]), as is a Prepare
/// process that cannot be shown to have ended; callers settle pending prices
/// through [`run_priced`], and a lost device (e.g. Windows TDR) must not be
/// masked by immediately starting a default load into a mid-reset GPU driver.
pub fn prepare<T, R>(
    manifest: &ExecutionManifest,
    start: impl FnOnce() -> Result<WorkerProcess<T, R>, LoadError>,
    mut progress: impl FnMut(LoadProgress),
) -> Result<Preparation, LoadError>
where
    T: HostTransport,
    R: FnOnce(WorkerReport) -> Result<WorkerEnd, String>,
{
    if manifest.kernel_cache.is_none() {
        return Ok(Preparation::Unshared);
    }
    let WorkerProcess { transport, retire } = match start() {
        Ok(process) => process,
        Err(error @ (LoadError::PricesPending { .. } | LoadError::DeviceLost { .. })) => {
            return Err(error);
        }
        Err(error) => return Ok(Preparation::Incomplete(error)),
    };
    // The host's end of the transport is closed by now: the worker waits on
    // nothing of the host's to exit.
    let prepared = prepare_worker(transport, manifest.clone(), &mut progress);
    let report = match &prepared {
        Ok(_) => WorkerReport::Reported,
        Err(lost) if lost.ended => WorkerReport::Ended,
        Err(_) => WorkerReport::Unreported,
    };
    let end = retire(report).map_err(|reason| LoadError::WorkerLost {
        reason: format!("the Prepare worker could not be shown to have ended: {reason}"),
    })?;
    // A worker lost says how its process ended: a crash or a kill leaves
    // no other trace.
    match prepared {
        Ok(Ok(())) => Ok(Preparation::Prepared),
        Ok(Err(error @ (LoadError::PricesPending { .. } | LoadError::DeviceLost { .. }))) => {
            Err(error)
        }
        Ok(Err(error)) => Ok(Preparation::Incomplete(error)),
        Err(lost) => Ok(Preparation::Incomplete(LoadError::WorkerLost {
            reason: format!("{}; {end}", lost.reason),
        })),
    }
}

/// The total load: every unit without a record at its canonical default.
fn serve_defaults<L>(
    load: &mut impl FnMut(UnpreparedUnits) -> Result<LoadAttempt<L>, LoadError>,
) -> Result<L, LoadError> {
    match load(UnpreparedUnits::ServeDefaults)? {
        LoadAttempt::Loaded(loaded) => Ok(*loaded),
        LoadAttempt::Unprepared { .. } => Err(LoadError::Internal {
            reason: "a load serving canonical defaults stopped unprepared".into(),
        }),
    }
}

/// The host end of a child worker process's dedicated IPC transport.
pub type ChildTransport = FramedTransport<BufReader<File>, File, WorkerMessage, HostMessage>;

/// Start `command` as a worker process speaking the worker protocol over its
/// stdin and a dedicated inherited IPC write pipe, with its stdout redirected
/// to this process's standard error: a host executable's own worker entry,
/// which runs [`super::serve_worker`] over
/// [`super::transport::worker_process_transport`].
pub fn start_worker_process(
    command: &mut Command,
) -> Result<
    WorkerProcess<ChildTransport, impl FnOnce(WorkerReport) -> Result<WorkerEnd, String>>,
    LoadError,
> {
    spawn_worker(clone_command(command), WorkerDiagnostics::Inherited).map(|(process, _)| process)
}

/// [`start_worker_process`], its diagnostics (both stderr and redirected
/// stdout) on a pipe this process reads rather than on this process's standard
/// error: for a host that observes what the worker reports as it runs. The
/// host keeps the pipe drained, or the worker stops once its buffer fills.
pub fn observe_worker_process(
    command: Command,
) -> Result<
    (
        WorkerProcess<ChildTransport, impl FnOnce(WorkerReport) -> Result<WorkerEnd, String>>,
        File,
    ),
    LoadError,
> {
    let (process, stderr) = spawn_worker(command, WorkerDiagnostics::Piped)?;
    let stderr = stderr.ok_or_else(|| LoadError::WorkerLost {
        reason: "the worker process has no diagnostic stream".into(),
    })?;
    Ok((process, stderr))
}

/// `command` started with a dedicated IPC write pipe and its diagnostics wired
/// according to `diagnostics`.
fn spawn_worker(
    command: Command,
    diagnostics: WorkerDiagnostics,
) -> Result<
    (
        WorkerProcess<ChildTransport, impl FnOnce(WorkerReport) -> Result<WorkerEnd, String>>,
        Option<File>,
    ),
    LoadError,
> {
    let lost = |reason: String| LoadError::WorkerLost { reason };
    let program = format!("{command:?}");
    let SpawnedWorkerChild {
        process,
        stdin,
        ipc_read,
        stderr,
    } = spawn_worker_child(command, diagnostics)
        .map_err(|error| lost(format!("starting {program}: {error}")))?;
    Ok((
        WorkerProcess {
            transport: FramedTransport::new(BufReader::new(ipc_read), stdin),
            retire: move |report| retire(process, report),
        },
        stderr,
    ))
}

/// Return once `child` is gone, with how it ended. A worker that reported
/// its outcome, or whose stream ended, is waited for, however long its exit
/// takes: after its report it only drops what it held and exits, with
/// nothing of the host's to wait on, and its stream ends only as its
/// process does; nothing here bounds that wait, so a worker that reported
/// and then never exits holds its host here. A worker that reported nothing
/// is ended if it still runs.
fn retire(child: WorkerChildProcess, report: WorkerReport) -> Result<WorkerEnd, String> {
    ended(child, report).map_err(|error| error.to_string())
}

/// How `child` ended, once it is gone ([`retire`]).
#[cfg(unix)]
fn ended(mut child: WorkerChildProcess, report: WorkerReport) -> std::io::Result<WorkerEnd> {
    if report == WorkerReport::Unreported {
        if let Some(status) = child.try_wait()? {
            return Ok(WorkerEnd::Exited(status));
        }
        // A process that ended between the two calls is gone either way.
        let _ = child.kill();
        child.wait()?;
        return Ok(WorkerEnd::Stopped);
    }
    child.wait().map(WorkerEnd::Exited)
}

/// How `child` ended, once it is gone ([`retire`]).
#[cfg(windows)]
fn ended(child: WorkerChildProcess, report: WorkerReport) -> std::io::Result<WorkerEnd> {
    if report == WorkerReport::Unreported {
        if let Some(status) = child.try_retirement()? {
            return Ok(WorkerEnd::Exited(status));
        }
        child.retire()?;
        return Ok(WorkerEnd::Stopped);
    }
    child.wait().map(WorkerEnd::Exited)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::protocol::EngineBuild;
    use crate::worker::transport::{
        channel_pair, ChannelTransport, MessageReceiver as _, MessageSender as _, Transport as _,
    };
    use std::cell::{Cell, RefCell};

    type HostEnd = ChannelTransport<WorkerMessage, HostMessage>;
    type Retire<'a> = Box<dyn FnOnce(WorkerReport) -> Result<WorkerEnd, String> + 'a>;

    fn manifest(kernel_cache: Option<std::path::PathBuf>) -> ExecutionManifest {
        crate::options::tests::manifest_with_kernel_cache(kernel_cache)
    }

    /// A Prepare worker that answers the host's request with `script`.
    fn scripted_prepare<'a>(
        script: Vec<WorkerMessage>,
        events: &'a RefCell<Vec<&'static str>>,
    ) -> impl FnMut() -> Result<WorkerProcess<HostEnd, Retire<'a>>, LoadError> + 'a {
        let mut script = Some(script);
        move || {
            let script = script.take().expect("scripted_prepare called once");
            events.borrow_mut().push("prepare started");
            let (host_end, worker_end) = channel_pair();
            std::thread::spawn(move || {
                let (mut receiver, mut sender) = worker_end.split();
                let Ok(Some(HostMessage::Hello { .. })) = receiver.receive() else {
                    panic!("the host greets first");
                };
                let Ok(Some(HostMessage::Prepare { .. })) = receiver.receive() else {
                    panic!("the host asks this worker for a Prepare");
                };
                sender
                    .send(WorkerMessage::Hello {
                        build: EngineBuild::current(),
                    })
                    .unwrap();
                for message in script {
                    sender.send(message).unwrap();
                }
            });
            Ok(WorkerProcess {
                transport: host_end,
                retire: Box::new(move |report| {
                    events.borrow_mut().push(match report {
                        WorkerReport::Reported => "prepare waited for",
                        WorkerReport::Ended => "prepare waited for its end",
                        WorkerReport::Unreported => "prepare killed",
                    });
                    Ok(WorkerEnd::Unobserved)
                }) as Retire<'a>,
            })
        }
    }

    /// Loads that record the mode of each attempt and stop unprepared while
    /// `missing` units lack a record and the load reports them.
    fn attempts<'a>(
        missing: &'a Cell<bool>,
        events: &'a RefCell<Vec<&'static str>>,
    ) -> impl FnMut(UnpreparedUnits) -> Result<LoadAttempt<&'static str>, LoadError> + 'a {
        move |unprepared| {
            Ok(match (unprepared, missing.get()) {
                (UnpreparedUnits::Report, true) => {
                    events.borrow_mut().push("load reported unprepared");
                    LoadAttempt::Unprepared { planned_prefill_rows: None }
                }
                (UnpreparedUnits::Report, false) => {
                    events.borrow_mut().push("load (reporting) loaded");
                    LoadAttempt::Loaded(Box::new("stored records"))
                }
                (UnpreparedUnits::ServeDefaults, true) => {
                    events.borrow_mut().push("load (defaults) loaded");
                    LoadAttempt::Loaded(Box::new("canonical defaults"))
                }
                (UnpreparedUnits::ServeDefaults, false) => {
                    events.borrow_mut().push("load (defaults) loaded");
                    LoadAttempt::Loaded(Box::new("stored records"))
                }
            })
        }
    }

    /// Complete records: the first load is the load. No Prepare is started
    /// and nothing else is paid.
    #[test]
    fn a_load_with_every_record_stored_is_one_load() {
        let (missing, events) = (Cell::new(false), RefCell::new(Vec::new()));
        let (loaded, preparation) = load_prepared(
            &manifest(Some("kernels".into())),
            attempts(&missing, &events),
            || -> Result<WorkerProcess<HostEnd, Retire<'static>>, _> {
                panic!("no Prepare is started when no record is missing")
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(loaded, "stored records");
        assert!(matches!(preparation, Preparation::Unneeded));
        assert_eq!(*events.borrow(), ["load (reporting) loaded"]);
    }

    /// Missing records: the reporting load ends unprepared, the Prepare
    /// runs to its end with its progress reported, its process, which
    /// reported, is waited for and not killed, and only then is the load
    /// started again, serving what is stored.
    #[test]
    fn a_first_load_is_a_prepare_and_then_a_load() {
        let (missing, events) = (Cell::new(true), RefCell::new(Vec::new()));
        let tuning = LoadProgress::Tuning {
            completed: 1,
            total: 2,
            work: None,
            measured_configurations: 0,
            formed_programs: 0,
        };
        let mut reported = Vec::new();
        let (loaded, preparation) = load_prepared(
            &manifest(Some("kernels".into())),
            attempts(&missing, &events),
            scripted_prepare(
                vec![
                    WorkerMessage::LoadProgress { progress: tuning.clone() },
                    WorkerMessage::Prepared,
                ],
                &events,
            ),
            |progress| {
                // The Prepare published the records.
                missing.set(false);
                reported.push(progress);
            },
        )
        .unwrap();
        assert_eq!(loaded, "stored records");
        assert!(matches!(preparation, Preparation::Prepared));
        assert_eq!(reported, [tuning]);
        assert_eq!(
            *events.borrow(),
            [
                "load reported unprepared",
                "prepare started",
                "prepare waited for",
                "load (defaults) loaded"
            ]
        );
    }

    #[test]
    fn a_prepare_searches_the_prefill_rows_the_unprepared_load_planned() {
        let manifest = manifest(Some("kernels".into()));
        for (planned_prefill_rows, searched) in [
            (Some(1024), PrefillAllowance::Explicit(1024)),
            (Some(512), PrefillAllowance::Explicit(512)),
            (None, manifest.service.prefill),
        ] {
            let (asked, received) = std::sync::mpsc::channel();
            let (loaded, preparation) = load_prepared(
                &manifest,
                |unprepared| {
                    Ok(match unprepared {
                        UnpreparedUnits::Report => LoadAttempt::Unprepared { planned_prefill_rows },
                        UnpreparedUnits::ServeDefaults => LoadAttempt::Loaded(Box::new(())),
                    })
                },
                move || {
                    let (host_end, worker_end) = channel_pair();
                    std::thread::spawn(move || {
                        let (mut receiver, mut sender) = worker_end.split();
                        let Ok(Some(HostMessage::Hello { .. })) = receiver.receive() else {
                            panic!("the host greets first");
                        };
                        let Ok(Some(HostMessage::Prepare { manifest })) = receiver.receive() else {
                            panic!("the host asks this worker for a Prepare");
                        };
                        asked.send(manifest.service.prefill).unwrap();
                        sender
                            .send(WorkerMessage::Hello {
                                build: EngineBuild::current(),
                            })
                            .unwrap();
                        sender.send(WorkerMessage::Prepared).unwrap();
                    });
                    Ok(WorkerProcess {
                        transport: host_end,
                        retire: |_| Ok(WorkerEnd::Unobserved),
                    })
                },
                |_| {},
            )
            .unwrap();
            assert_eq!(loaded, ());
            assert!(matches!(preparation, Preparation::Prepared));
            assert_eq!(received.recv().unwrap(), searched);
        }
    }

    /// A Prepare that fails, is killed, or cannot be started never fails the
    /// load: its process is still retired first, and the load serves
    /// canonical defaults. One that reported its failure is waited for, as
    /// is one whose stream ended without an outcome, which only its
    /// process's end closes.
    #[test]
    fn an_unfinished_prepare_leaves_the_load_to_canonical_defaults() {
        let failure = LoadError::Internal {
            reason: "a canonical kernel did not form".into(),
        };
        // Reported failure, then a transport that closes without an outcome.
        for (script, retired) in [
            (
                vec![WorkerMessage::LoadFailed {
                    error: failure.clone(),
                }],
                "prepare waited for",
            ),
            (Vec::new(), "prepare waited for its end"),
        ] {
            let (missing, events) = (Cell::new(true), RefCell::new(Vec::new()));
            let (loaded, preparation) = load_prepared(
                &manifest(Some("kernels".into())),
                attempts(&missing, &events),
                scripted_prepare(script, &events),
                |_| {},
            )
            .unwrap();
            assert_eq!(loaded, "canonical defaults");
            assert!(matches!(preparation, Preparation::Incomplete(_)));
            assert_eq!(
                events.borrow()[1..],
                ["prepare started", retired, "load (defaults) loaded"]
            );
        }
        // A host that cannot start a worker.
        let (missing, events) = (Cell::new(true), RefCell::new(Vec::new()));
        let (loaded, preparation) = load_prepared(
            &manifest(Some("kernels".into())),
            attempts(&missing, &events),
            || -> Result<WorkerProcess<HostEnd, Retire<'static>>, _> {
                Err(LoadError::WorkerLost {
                    reason: "no worker executable".into(),
                })
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(loaded, "canonical defaults");
        assert!(matches!(preparation, Preparation::Incomplete(_)));
    }

    /// A worker process that reported its outcome is waited for and exits
    /// as it chose to, however long that takes; one that reported nothing is
    /// killed.
    #[cfg(unix)]
    #[test]
    fn a_worker_that_reported_is_waited_for_and_one_that_did_not_is_killed() {
        let shell = |script: &str| Command::new("/bin/sh").args(["-c", script]).spawn().unwrap();
        // Still running when its host retires it: it finishes on its own.
        let code = |end: WorkerEnd| match end {
            WorkerEnd::Exited(status) => status.code(),
            end => panic!("{end:?}"),
        };
        let reported = ended(shell("sleep 0.3; exit 7"), WorkerReport::Reported).unwrap();
        assert_eq!(code(reported), Some(7));
        // No outcome: it is ended, by its host.
        let unreported = ended(shell("sleep 60"), WorkerReport::Unreported).unwrap();
        assert_eq!(unreported, WorkerEnd::Stopped);
        // One that reported nothing and is already gone is left as it ended.
        let mut gone = shell("exit 3");
        while gone.try_wait().unwrap().is_none() {
            std::thread::yield_now();
        }
        let gone = ended(gone, WorkerReport::Unreported).unwrap();
        assert_eq!(code(gone), Some(3));
    }

    /// A Prepare worker killed before it reported (as the system kills one
    /// under memory pressure) is a worker lost whose reason names the signal
    /// that ended it: a kill leaves no other trace, no diagnostics and no
    /// exit code.
    #[cfg(unix)]
    #[test]
    fn a_prepare_worker_killed_names_its_signal() {
        // It takes the host's request into its pipe, then kills itself.
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "sleep 0.5; kill -9 $$"]);
        let preparation = prepare(
            &manifest(Some("kernels".into())),
            || start_worker_process(&mut command),
            |_| {},
        )
        .unwrap();
        let Preparation::Incomplete(LoadError::WorkerLost { reason }) = preparation else {
            panic!("a killed Prepare is a worker lost: {preparation:?}");
        };
        assert!(reason.contains("SIGKILL"), "the reason names the signal: {reason}");
    }

    /// Without a kernel cache no record can cross to the load's process:
    /// the load serves defaults at once, and never reports.
    #[test]
    fn a_load_without_a_kernel_cache_serves_defaults_directly() {
        let (missing, events) = (Cell::new(true), RefCell::new(Vec::new()));
        let (loaded, preparation) = load_prepared(
            &manifest(None),
            attempts(&missing, &events),
            || -> Result<WorkerProcess<HostEnd, Retire<'static>>, _> {
                panic!("no Prepare is started without a kernel cache")
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(loaded, "canonical defaults");
        assert!(matches!(preparation, Preparation::Unshared));
        assert_eq!(*events.borrow(), ["load (defaults) loaded"]);
    }

    /// A Prepare process that cannot be shown gone fails the load: it would
    /// run beside a search.
    #[test]
    fn an_unretired_prepare_process_fails_the_load() {
        let (missing, events) = (Cell::new(true), RefCell::new(Vec::new()));
        let outcome = load_prepared(
            &manifest(Some("kernels".into())),
            attempts(&missing, &events),
            || {
                let (host_end, worker_end) = channel_pair();
                drop(worker_end);
                Ok(WorkerProcess {
                    transport: host_end,
                    retire: |_| Err("still running".to_owned()),
                })
            },
            |_| {},
        );
        assert!(matches!(outcome, Err(LoadError::WorkerLost { .. })));
        assert_eq!(*events.borrow(), ["load reported unprepared"]);
    }

    /// `run_priced` acquires the device before previewing (preempting any
    /// background job holding VRAM before live memory is observed), releases
    /// the device before settling to avoid deadlocking, retries
    /// `LoadError::PricesPending`, releases on preview failure, and terminates
    /// when settling makes no progress.
    #[test]
    fn run_priced_acquires_before_preview_releases_before_settling_and_terminates_without_progress() {
        let events = RefCell::new(Vec::new());
        let device_held = Cell::new(false);
        let pending_a = crate::error::PendingPrices::new(magnitude_executor::assessment::Outstanding {
            standing: vec![magnitude_executor::assessment::PointRequest::GraphCost],
            loads: Vec::new(),
        })
        .unwrap();
        let pending_b = crate::error::PendingPrices::new(magnitude_executor::assessment::Outstanding {
            standing: vec![magnitude_executor::assessment::PointRequest::TierCopy],
            loads: Vec::new(),
        })
        .unwrap();
        let mut previews = std::collections::VecDeque::from([
            Err(PreviewError::PricesPending { reason: "cold".into(), pending: pending_a.clone() }),
            Err(PreviewError::PricesPending { reason: "more".into(), pending: pending_b.clone() }),
            Ok("plan-1"),
            Err(PreviewError::PricesPending { reason: "invalidated".into(), pending: pending_a.clone() }),
            Ok("plan-2"),
        ]);
        let run_pending = Cell::new(true);
        let (loaded, preview, device) = crate::preview::now(run_priced(
            || {
                assert!(device_held.get(), "preview must run while holding the device");
                let next = previews.pop_front().expect("preview");
                events.borrow_mut().push(if next.is_ok() { "preview ok" } else { "preview pending" });
                std::future::ready(next)
            },
            || {
                assert!(!device_held.get(), "settle must never run while holding the device");
                events.borrow_mut().push("settle");
                std::future::ready(Ok::<_, &'static str>(SettleProgress::Unchanged))
            },
            || {
                assert!(!device_held.replace(true), "acquire while already held");
                events.borrow_mut().push("acquire");
                std::future::ready(Ok("share"))
            },
            |share| {
                assert_eq!(share, "share");
                assert!(device_held.replace(false), "release without device held");
                events.borrow_mut().push("release");
            },
            "state-token",
            |&plan, &share, token| {
                assert_eq!((share, token), ("share", "state-token"));
                assert!(device_held.get(), "run requires held device");
                if run_pending.replace(false) {
                    assert_eq!(plan, "plan-1");
                    events.borrow_mut().push("run pending");
                    return std::future::ready(Err(PricedFailure::Load(
                        LoadError::PricesPending {
                            reason: "worker pending".into(),
                            pending: pending_a.clone(),
                        },
                        "worker-1",
                        token,
                    )));
                }
                assert_eq!(plan, "plan-2");
                events.borrow_mut().push("run ok");
                std::future::ready(Ok("loaded"))
            },
        ))
        .unwrap();
        assert_eq!((loaded, preview, device), ("loaded", "plan-2", "share"));
        assert_eq!(
            *events.borrow(),
            [
                "acquire",
                "preview pending",
                "release",
                "settle",
                "acquire",
                "preview pending",
                "release",
                "settle",
                "acquire",
                "preview ok",
                "run pending",
                "release",
                "settle",
                "acquire",
                "preview pending",
                "release",
                "settle",
                "acquire",
                "preview ok",
                "run ok",
            ]
        );

        // A background holder occupying memory is preempted by `acquire_device`
        // before `preview` observes live memory, preventing a spurious
        // `InsufficientMemory` error.
        let background_job_running = Cell::new(true);
        let outcome = crate::preview::now(run_priced(
            || {
                if background_job_running.get() {
                    std::future::ready(Err(PreviewError::InsufficientMemory {
                        store: seismic::StoreIdentity::HostRam,
                        memory: crate::error::InsufficientMemory {
                            required: 10 << 30,
                            available: 2 << 30,
                        },
                    }))
                } else {
                    std::future::ready(Ok("plan-after-preempt"))
                }
            },
            || std::future::ready(Ok::<_, &'static str>(SettleProgress::Unchanged)),
            || {
                background_job_running.set(false);
                std::future::ready(Ok("share"))
            },
            |_share| {},
            (),
            |&plan, &_share, ()| std::future::ready(Ok::<_, PricedFailure<&str, (), ()>>(plan)),
        ));
        assert_eq!(outcome.unwrap(), ("plan-after-preempt", "plan-after-preempt", "share"));

        // Non-pending preview failure releases the held device before returning.
        let held_on_err = Cell::new(false);
        let outcome = crate::preview::now(run_priced(
            || {
                std::future::ready(Err::<&str, _>(PreviewError::InsufficientMemory {
                    store: seismic::StoreIdentity::HostRam,
                    memory: crate::error::InsufficientMemory {
                        required: 10 << 30,
                        available: 2 << 30,
                    },
                }))
            },
            || std::future::ready(Ok::<_, &'static str>(SettleProgress::Unchanged)),
            || {
                assert!(!held_on_err.replace(true));
                std::future::ready(Ok("share"))
            },
            |_share| assert!(held_on_err.replace(false)),
            (),
            |&_plan, &_share, ()| std::future::ready(Ok::<_, PricedFailure<&str, (), ()>>(())),
        ));
        assert!(!held_on_err.get(), "device must be released on preview failure");
        assert!(matches!(
            outcome,
            Err(PricedError::Preview(PreviewError::InsufficientMemory { .. }))
        ));

        // Worker pending while preview succeeds (#412): when the worker needs
        // measurements that preview never requested (e.g. streamed multi-GPU
        // plan_banked figures), run_priced releases the device, settles, and
        // retries cleanly without returning a spurious PricesPending error.
        let worker_settles = Cell::new(0usize);
        let held_worker_settle = Cell::new(false);
        let outcome = crate::preview::now(run_priced(
            || std::future::ready(Ok("plan-streamed")),
            || {
                assert!(!held_worker_settle.get(), "settle must never run while holding the device");
                worker_settles.set(worker_settles.get() + 1);
                std::future::ready(Ok::<_, &'static str>(SettleProgress::Progressed))
            },
            || {
                assert!(!held_worker_settle.replace(true));
                std::future::ready(Ok("share"))
            },
            |_share| assert!(held_worker_settle.replace(false)),
            (),
            |&plan, &_share, ()| {
                if worker_settles.get() == 0 {
                    std::future::ready(Err(PricedFailure::Load(
                        LoadError::PricesPending {
                            reason: "streamed standing pending".into(),
                            pending: pending_a.clone(),
                        },
                        "worker-streamed",
                        (),
                    )))
                } else {
                    std::future::ready(Ok(plan))
                }
            },
        ));
        assert_eq!(worker_settles.get(), 1);
        assert!(held_worker_settle.get());
        assert_eq!(outcome.unwrap(), ("plan-streamed", "plan-streamed", "share"));

        // Termination by construction (worker pending unchanged after settle
        // reports Unchanged while preview succeeds): settles once, observes the
        // same pending set again, releases the device, and propagates the
        // worker's PricesPending instead of looping forever.
        let settles_no_progress = Cell::new(0usize);
        let held_no_progress = Cell::new(false);
        let outcome = crate::preview::now(run_priced(
            || std::future::ready(Ok("plan")),
            || {
                assert!(!held_no_progress.get());
                settles_no_progress.set(settles_no_progress.get() + 1);
                std::future::ready(Ok::<_, &'static str>(SettleProgress::Unchanged))
            },
            || {
                assert!(!held_no_progress.replace(true));
                std::future::ready(Ok("share"))
            },
            |_share| assert!(held_no_progress.replace(false)),
            (),
            |&_plan, &_share, ()| {
                std::future::ready(Err::<(), _>(PricedFailure::Load(
                    LoadError::PricesPending {
                        reason: "still pending".into(),
                        pending: pending_a.clone(),
                    },
                    "worker-2",
                    (),
                )))
            },
        ));
        assert_eq!(settles_no_progress.get(), 1);
        assert!(!held_no_progress.get(), "device must be released when terminating without progress");
        assert!(matches!(
            outcome,
            Err(PricedError::Load(LoadError::PricesPending { .. }, "worker-2"))
        ));

        // Termination by construction (preview pending unchanged after settle
        // reports Unchanged): settles once, observes the same pending set,
        // releases the device, and propagates PreviewError::PricesPending
        // instead of looping forever.
        let settles = Cell::new(0);
        let held_unchanged = Cell::new(false);
        let outcome = crate::preview::now(run_priced(
            || {
                std::future::ready(Err::<&str, _>(PreviewError::PricesPending {
                    reason: "unmeasurable".into(),
                    pending: pending_a.clone(),
                }))
            },
            || {
                assert!(!held_unchanged.get());
                settles.set(settles.get() + 1);
                std::future::ready(Ok::<_, &'static str>(SettleProgress::Unchanged))
            },
            || {
                assert!(!held_unchanged.replace(true));
                std::future::ready(Ok("share"))
            },
            |_share| assert!(held_unchanged.replace(false)),
            (),
            |&_plan, &_share, ()| std::future::ready(Ok::<_, PricedFailure<&str, (), ()>>(())),
        ));
        assert_eq!(settles.get(), 1);
        assert!(!held_unchanged.get());
        assert!(matches!(
            outcome,
            Err(PricedError::Preview(PreviewError::PricesPending { .. }))
        ));

        // Multi-job progress on the same coarse `PendingPrices` (e.g. a
        // multi-point `CostWalk::Required` spanning multiple measurement jobs)
        // keeps waiting while settling reports `Progressed`, then succeeds once
        // preview completes; if a subsequent job reports `Unchanged`, it stops.
        let remaining_jobs = Cell::new(2usize);
        let settles_progressed = Cell::new(0usize);
        let outcome = crate::preview::now(run_priced(
            || {
                if remaining_jobs.get() == 0 {
                    std::future::ready(Ok("settled-plan"))
                } else {
                    std::future::ready(Err(PreviewError::PricesPending {
                        reason: "still measuring required costs".into(),
                        pending: pending_a.clone(),
                    }))
                }
            },
            || {
                settles_progressed.set(settles_progressed.get() + 1);
                remaining_jobs.set(remaining_jobs.get().saturating_sub(1));
                std::future::ready(Ok::<_, &'static str>(SettleProgress::Progressed))
            },
            || std::future::ready(Ok("share")),
            |_share| {},
            (),
            |&plan, &_share, ()| std::future::ready(Ok::<_, PricedFailure<&str, (), ()>>(plan)),
        ));
        assert_eq!(settles_progressed.get(), 2);
        assert_eq!(outcome.unwrap(), ("settled-plan", "settled-plan", "share"));

        let mut progress_outcomes = std::collections::VecDeque::from([
            SettleProgress::Progressed,
            SettleProgress::Unchanged,
        ]);
        let settles_then_stall = Cell::new(0usize);
        let outcome = crate::preview::now(run_priced(
            || {
                std::future::ready(Err::<&str, _>(PreviewError::PricesPending {
                    reason: "stalled on second job".into(),
                    pending: pending_a.clone(),
                }))
            },
            || {
                settles_then_stall.set(settles_then_stall.get() + 1);
                let next = progress_outcomes.pop_front().unwrap();
                std::future::ready(Ok::<_, &'static str>(next))
            },
            || std::future::ready(Ok("share")),
            |_share| {},
            (),
            |&_plan, &_share, ()| std::future::ready(Ok::<_, PricedFailure<&str, (), ()>>(())),
        ));
        assert_eq!(settles_then_stall.get(), 2);
        assert!(matches!(
            outcome,
            Err(PricedError::Preview(PreviewError::PricesPending { .. }))
        ));
    }

    /// A Prepare that reports `PricesPending` propagates it as `Err` and
    /// never becomes `Preparation::Incomplete`.
    #[test]
    fn pending_prepare_never_becomes_incomplete() {
        let events = RefCell::new(Vec::new());
        let outcome = prepare(
            &manifest(Some("kernels".into())),
            scripted_prepare(
                vec![WorkerMessage::LoadFailed {
                    error: LoadError::PricesPending {
                        reason: "standing figures pending".into(),
                        pending: crate::error::PendingPrices::new(
                            magnitude_executor::assessment::Outstanding {
                                standing: vec![magnitude_executor::assessment::PointRequest::GraphCost],
                                loads: Vec::new(),
                            },
                        )
                        .unwrap(),
                    },
                }],
                &events,
            ),
            |_| {},
        );
        assert!(matches!(outcome, Err(LoadError::PricesPending { .. })));
    }

    /// A Prepare that reports `DeviceLost` (e.g. Windows TDR during tuning)
    /// propagates it as `Err` and never becomes `Preparation::Incomplete`, so
    /// `load_prepared` does not immediately launch a default load into a
    /// mid-reset GPU driver.
    #[test]
    fn device_lost_prepare_never_becomes_incomplete() {
        let events = RefCell::new(Vec::new());
        let outcome = prepare(
            &manifest(Some("kernels".into())),
            scripted_prepare(
                vec![WorkerMessage::LoadFailed {
                    error: LoadError::DeviceLost {
                        reason: "vkQueueSubmit2: The logical device has been lost.".into(),
                    },
                }],
                &events,
            ),
            |_| {},
        );
        assert!(matches!(outcome, Err(LoadError::DeviceLost { .. })));
    }

    const HOOK_POLLUTION_FIXTURE_ENV: &str = "MAGNITUDE_TEST_PREPARE_HOOK_FIXTURE";

    #[test]
    fn prepare_hook_pollution_fixture() {
        use crate::worker::transport::worker_process_transport;
        use std::io::Write as _;

        let Ok(mode) = std::env::var(HOOK_POLLUTION_FIXTURE_ENV) else {
            return;
        };
        // Write exact issue #565 bytes (0x6b6f6f48 == b"Hook" == 1802465096) to stdout BEFORE
        // claiming the dedicated IPC pipe.
        let _ = std::io::stdout().write_all(b"Hook initialized before IPC\n");
        println!("Hook initialized via println");
        let _ = std::io::stdout().flush();

        let (mut receiver, mut sender) = worker_process_transport()
            .expect("open dedicated worker transport")
            .split();

        match mode.as_str() {
            "framed_exchange" => {
                let first = receiver.receive().expect("receive Hello");
                assert!(matches!(first, Some(HostMessage::Hello { .. })));

                let _ = std::io::stdout().write_all(b"Hook during frame 1\n");
                let _ = std::io::stdout().flush();
                sender
                    .send(WorkerMessage::Hello {
                        build: EngineBuild::current(),
                    })
                    .expect("send Hello");

                println!("Hook during frame 2");
                let _ = std::io::stdout().flush();
                eprintln!("worker diagnostic message");
                sender.send(WorkerMessage::Prepared).expect("send Prepared");

                magnitude_service_utils::process::end(0);
            }
            "crash_after_hello" => {
                let _ = receiver.receive();
                let _ = std::io::stdout().write_all(b"Hook before crash\n");
                let _ = std::io::stdout().flush();
                sender
                    .send(WorkerMessage::Hello {
                        build: EngineBuild::current(),
                    })
                    .expect("send Hello");
                magnitude_service_utils::process::end(137);
            }
            other => panic!("unknown fixture mode: {other}"),
        }
    }

    /// Reproduces issue #565 (`frame of 1802465096 bytes exceeds 1073741824` == `b"Hook"`):
    /// foreign writes to `stdout` before and during framed postcard IPC land in worker
    /// diagnostics and never corrupt binary framing; abrupt worker exit delivers clean EOF.
    #[test]
    fn observed_worker_process_isolates_hook_stdout_and_delivers_clean_eof_on_crash() {
        use std::io::Read as _;
        use std::time::{Duration, Instant};

        // 1. Full framed postcard round-trip under heavy `"Hook..."` stdout pollution.
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "worker::preparation::tests::prepare_hook_pollution_fixture",
                "--nocapture",
            ])
            .env(HOOK_POLLUTION_FIXTURE_ENV, "framed_exchange");
        let (WorkerProcess { transport, retire }, mut stderr) =
            observe_worker_process(command).expect("spawn observed worker");

        let diag_reader = seismic::threads::spawn("test-diag-reader", move || {
            let mut buf = Vec::new();
            stderr.read_to_end(&mut buf).unwrap();
            String::from_utf8_lossy(&buf).into_owned()
        })
        .unwrap();

        let (mut receiver, mut sender) = transport.split();
        sender
            .send(HostMessage::Hello {
                build: EngineBuild::current(),
            })
            .expect("send host Hello");
        assert!(matches!(
            receiver.receive().expect("decode worker Hello cleanly"),
            Some(WorkerMessage::Hello { build }) if build == EngineBuild::current()
        ));
        assert!(matches!(
            receiver.receive().expect("decode worker Prepared cleanly"),
            Some(WorkerMessage::Prepared)
        ));
        assert!(
            receiver.receive().expect("clean EOF after exit").is_none(),
            "expected clean EOF after worker exit"
        );
        let ended = retire(WorkerReport::Reported).expect("retire worker");
        assert!(matches!(ended, WorkerEnd::Exited(status) if status.success()));

        let diagnostics = diag_reader.join().unwrap();
        assert!(
            diagnostics.contains("Hook initialized before IPC"),
            "stdout Hook bytes must appear in diagnostics: {diagnostics:?}"
        );
        assert!(
            diagnostics.contains("Hook during frame 1"),
            "mid-flight stdout Hook bytes must appear in diagnostics: {diagnostics:?}"
        );
        assert!(
            diagnostics.contains("worker diagnostic message"),
            "stderr must appear in diagnostics: {diagnostics:?}"
        );

        // 2. Abrupt crash delivers immediate clean EOF (no leaked write handle hang).
        let mut crash_cmd = Command::new(std::env::current_exe().unwrap());
        crash_cmd
            .args([
                "--exact",
                "worker::preparation::tests::prepare_hook_pollution_fixture",
                "--nocapture",
            ])
            .env(HOOK_POLLUTION_FIXTURE_ENV, "crash_after_hello");
        let (WorkerProcess { transport, retire }, mut stderr) =
            observe_worker_process(crash_cmd).expect("spawn crashing worker");
        let diag_drain = seismic::threads::spawn("test-crash-diag", move || {
            let mut sink = Vec::new();
            let _ = stderr.read_to_end(&mut sink);
            String::from_utf8_lossy(&sink).into_owned()
        })
        .unwrap();

        let (mut receiver, mut sender) = transport.split();
        sender
            .send(HostMessage::Hello {
                build: EngineBuild::current(),
            })
            .expect("send host Hello");
        assert!(matches!(
            receiver.receive().expect("decode pre-crash Hello"),
            Some(WorkerMessage::Hello { .. })
        ));
        let started = Instant::now();
        assert!(
            receiver.receive().expect("clean EOF on crash").is_none(),
            "expected immediate EOF when worker crashed"
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "EOF took too long after worker crash"
        );
        let _ = retire(WorkerReport::Ended).expect("retire crashed worker");
        let crash_diag = diag_drain.join().unwrap();
        assert!(
            crash_diag.contains("Hook before crash"),
            "pre-crash stdout must appear in diagnostics: {crash_diag:?}"
        );
    }
}
