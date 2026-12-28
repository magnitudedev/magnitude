//! The probes of device properties (`seismic_lang::device`, a backend's
//! `probes`): what the measurement job stored of them, which opening a
//! device reads, and the job's running of them, which opening never does.
//!
//! Each probe runs in a process of its own, since a probe can crash the
//! driver's compiler: the running executable started again as a probe
//! process (`EXECUTABLE seismic-probe BACKEND DEVICE PROBE`), which every
//! executable that runs the measurement job serves first thing in `main`
//! ([`serve_probe_if_asked`]). What it finds is kept in the device's
//! artifact store, keyed by the executor's identity (its device's UUID, its
//! backend, and its driver as the backend reports it, the version among
//! it), the backend's probe revision and its declared probes: a driver
//! update, or a changed probe, runs the probes again, as do kept results
//! that do not decode, a miss like none kept ([`stored`]). Until then every
//! probe takes its safe value (`seismic_lang::device`): a load before the job has
//! run claims no capability a probe has not shown, so it may be slower, and
//! where a probe decides a numeric mode (fp32 round-to-nearest-even
//! division) it computes in the device's default mode until the probe holds.

use crate::artifacts::{ArtifactKey, ArtifactStore};
use seismic_lang::device::{ProbeResult, Probes, PROBING};
use seismic_topology::Identity;
use std::io::Read;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// The artifact namespace of stored probe results ([`seismic_native_target::PROBES`]).
pub use seismic_native_target::PROBES as NAMESPACE;

/// The measurement job's probes this process has started, each in a probe
/// process of its own ([`run`]).
static JOB_PROBES_RUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many device probes this process has run: each of the measurement
/// job's probes it started in a probe process ([`run`]), and each Metal
/// capability probe set run where the store lacked its answers
/// (`seismic_metal::profile::probe_runs`). A process that finds every
/// answer stored, and runs no measurement job, runs none.
pub fn probe_runs() -> u64 {
    let runs = JOB_PROBES_RUN.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_os = "macos")]
    let runs = runs + seismic_metal::profile::probe_runs();
    runs
}

/// Stored probe results this process found damaged ([`stored`]).
static PROBE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many stored probe results this process found damaged, each a miss
/// probed again: the measurement job's ([`stored`]) and Metal's capability
/// answers (`seismic_metal::profile::probe_misses`).
pub fn probe_misses() -> u64 {
    let misses = PROBE_MISSES.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_os = "macos")]
    let misses = misses + seismic_metal::profile::probe_misses();
    misses
}

/// Carry each probe result kept in `directory`, one file per key as a
/// store keeps them, that the user's store lacks into it, synced: how many
/// were carried, once every one is on disk; why not, where the user's store
/// is held in memory (its directory did not open) or a write failed. What
/// is not carried stays in `directory`.
pub fn carry(directory: &Path) -> Result<usize, String> {
    let Some(user) = crate::artifacts::user_on_disk() else {
        return Err("the user's program store is held in memory".into());
    };
    let listing = match std::fs::read_dir(directory) {
        Ok(listing) => listing,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(format!("{} does not list: {error}", directory.display())),
    };
    let mut carried = 0;
    for item in listing {
        let item = item.map_err(|error| format!("{} does not list: {error}", directory.display()))?;
        // A temporary file names no key.
        let Some(key) = item.file_name().to_str().and_then(ArtifactKey::parse) else {
            continue;
        };
        if ArtifactStore::contains(user, NAMESPACE, &key) {
            continue;
        }
        let bytes = std::fs::read(item.path()).map_err(|error| format!("{} does not read: {error}", item.path().display()))?;
        if !user.put_synced(NAMESPACE, &key, &bytes) {
            return Err(format!("{} is not written to the user's program store", key.as_str()));
        }
        carried += 1;
    }
    Ok(carried)
}

/// The first argument that starts the running executable as a probe
/// process ([`serve_probe_if_asked`]).
pub const PROBE_COMMAND: &str = "seismic-probe";

/// The longest one probe's process runs. All four Vulkan probes, each in its
/// own process (start and device open included), took 3.1 to 7.9 s
/// together on an RTX 3090 (615.71.09) and 5.8 to 6.7 s on a GB10
/// (580.159.03, with its compiler's trap and core dump); this is 7.5x the
/// longest of those, for slower compilers no host has shown. A probe still
/// running at it has hung (as in the driver) and is stopped, keeping
/// nothing, rather than hold the job until its deadline on every run.
pub const PROBE_LIMIT: Duration = Duration::from_secs(60);

/// The key of the probe results of the executor of `identity`, of a
/// backend whose probes are at `revision`. It covers the declared probes,
/// whose order and types are the stored bytes' layout.
fn key<P: Probes>(identity: &Identity, revision: u32) -> ArtifactKey {
    let identity = postcard::to_allocvec(identity).expect("an executor identity serializes");
    seismic_native_target::probe_artifact_key::<P>(&identity, revision)
}

/// What `store` holds of the probes of the executor of `identity`: each
/// probe it keeps no result of is unrun, and takes its safe value. Bytes the
/// store returns were written here under a key that covers their layout,
/// and synced: bytes that do not decode were damaged, which is reported and
/// is a miss, the same as none kept. Every probe is then unrun, so the
/// measurement job, which reads them here ([`run`]), runs each again,
/// counted as any run, and stores the results over the damaged bytes.
pub(crate) fn stored<P: Probes>(store: &dyn ArtifactStore, identity: &Identity, revision: u32) -> P {
    let key = key::<P>(identity, revision);
    let Some(bytes) = store.get(NAMESPACE, &key) else {
        return P::default();
    };
    match postcard::from_bytes(&bytes) {
        Ok(probed) => probed,
        Err(error) => {
            PROBE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::warn!(
                "artifact store: the probe results {NAMESPACE}/{} do not decode ({error}): a miss, so the measurement job runs every probe again",
                key.as_str()
            );
            P::default()
        }
    }
}

/// Whether `store` lacks any device-property probe result declared by `info`'s
/// backend at its current probe revision (`Probes::unrun`). Opens no device
/// and runs no probes; backends without declared probes return `false`.
pub fn has_unrun(
    topology: &seismic_topology::DeviceTopology,
    info: &seismic_topology::Executor,
    store: &dyn ArtifactStore,
) -> bool {
    match info.selector() {
        #[cfg(not(target_os = "macos"))]
        seismic_topology::ExecutorSelector::Vulkan { .. } => {
            let Some(identity) = topology.executor_identity(info.id()) else {
                return false;
            };
            !stored::<seismic_vulkan::Probed>(store, &identity, seismic_vulkan::probe::REVISION)
                .unrun()
                .is_empty()
        }
        #[cfg(target_os = "macos")]
        seismic_topology::ExecutorSelector::Vulkan { .. } => false,
        seismic_topology::ExecutorSelector::HostCpu
        | seismic_topology::ExecutorSelector::Metal { .. }
        | seismic_topology::ExecutorSelector::Cuda { .. } => false,
    }
}

/// The floor-refusal diagnostic when `store` already holds a failed or
/// unanswerable floor-gating probe result for `info` at its backend's current
/// probe revision, or `None` when no floor probe has failed. Opens no device
/// and runs no probes.
///
/// Used by assessment/measurement scheduling so a floor-disqualified GPU on a
/// multi-GPU host transitions immediately to `Measurements::Unavailable`
/// instead of staying `Pending` and deadlocking measurement of healthy peers
/// (#757).
pub fn floor_failure(
    topology: &seismic_topology::DeviceTopology,
    info: &seismic_topology::Executor,
    store: &dyn ArtifactStore,
) -> Option<String> {
    match info.selector() {
        #[cfg(not(target_os = "macos"))]
        seismic_topology::ExecutorSelector::Vulkan { .. } => {
            let identity = topology.executor_identity(info.id())?;
            let subgroup_lanes = match info.properties() {
                Some(seismic_lang::device::DeviceProperties::Vulkan(props)) => {
                    Some(props.subgroup_width.get())
                }
                _ => None,
            };
            seismic_vulkan::stored_floor_probe_failure(
                store,
                &identity,
                info.name(),
                info.driver(),
                subgroup_lanes,
            )
        }
        #[cfg(target_os = "macos")]
        seismic_topology::ExecutorSelector::Vulkan { .. } => None,
        seismic_topology::ExecutorSelector::HostCpu
        | seismic_topology::ExecutorSelector::Metal { .. }
        | seismic_topology::ExecutorSelector::Cuda { .. } => None,
    }
}

/// Record Vulkan probe results in `store` under the current revision for
/// `identity` (test helper avoiding key-layout duplication outside `probes`).
#[doc(hidden)]
#[cfg(not(target_os = "macos"))]
pub fn store_vulkan_for_test(
    store: &dyn ArtifactStore,
    identity: &Identity,
    results: &[(&str, ProbeResult<u64>)],
) {
    let mut probed = seismic_vulkan::Probed::default();
    for (name, result) in results {
        probed
            .record(name, result.clone())
            .unwrap_or_else(|error| panic!("invalid Vulkan probe `{name}`: {error}"));
    }
    store.put(
        NAMESPACE,
        &key::<seismic_vulkan::Probed>(identity, seismic_vulkan::probe::REVISION),
        &postcard::to_allocvec(&probed).expect("probe results serialize"),
    );
}

/// One probe's run that kept nothing, which the next job runs again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeFailure {
    /// The probe could not run, for a reason that says nothing of the
    /// device (its process could not be started, failed to open the device
    /// or panicked, or ended before it began probing), or its process wrote
    /// no result.
    Failed { probe: &'static str, reason: String },
    /// The probe had not ended within its limit ([`PROBE_LIMIT`]) and was
    /// stopped.
    Stopped { probe: &'static str, after: Duration },
    /// The job's deadline had passed before the probe was started.
    Unstarted { probe: &'static str },
}

impl std::fmt::Display for ProbeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Failed { probe, reason } => write!(f, "probe `{probe}`: {reason}"),
            Self::Stopped { probe, after } => write!(f, "probe `{probe}` had not ended after {:.1} s and was stopped", after.as_secs_f64()),
            Self::Unstarted { probe } => write!(f, "probe `{probe}` was not started before the job's deadline"),
        }
    }
}

/// One probe's result kept, with what its process reported of its run on
/// standard error (its measurements, a mismatch, a crash's last words).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeptProbe {
    pub probe: &'static str,
    pub result: ProbeResult<u64>,
    pub report: String,
}

/// What running an executor's probes did: each result kept, and each run
/// that kept nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProbeRun {
    pub kept: Vec<KeptProbe>,
    pub failures: Vec<ProbeFailure>,
}

/// Run, each in a process of `program` (`program seismic-probe DEVICE...
/// PROBE`, `device` naming the backend and its device), the probes `store`
/// holds no result of for the executor of `identity`, keeping each result
/// as it comes. A process writes [`PROBING`] once it has opened the device
/// and begins the probe. One that exits 0 then writes its result's line;
/// one that a crash signal ends after [`PROBING`] ([`crash`], as of the
/// driver's compiler) is kept as the probe's finding: unanswerable, its safe
/// value. Every other end keeps nothing: exit 1 is a failure that says
/// nothing of the device, and a kill (the system's, out of memory, or ours at
/// the probe's limit) or termination says nothing of the probe. Each runs at
/// most [`PROBE_LIMIT`]; none is started at or past `deadline`, and one
/// started runs to its end: how busy its host was decides whether a probe
/// runs in this job, never what it keeps.
pub(crate) fn run<P: Probes>(
    store: &dyn ArtifactStore,
    identity: &Identity,
    revision: u32,
    program: &Path,
    device: &[&str],
    deadline: Instant,
) -> ProbeRun {
    let mut probed: P = stored(store, identity, revision);
    let mut run = ProbeRun::default();
    for probe in probed.unrun() {
        if Instant::now() >= deadline {
            run.failures.push(ProbeFailure::Unstarted { probe });
            continue;
        }
        JOB_PROBES_RUN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (result, report) = match process(program, device, probe) {
            Ok(kept) => kept,
            Err(failure) => {
                run.failures.push(failure);
                continue;
            }
        };
        if let Err(reason) = probed.record(probe, result.clone()) {
            run.failures.push(ProbeFailure::Failed { probe, reason });
            continue;
        }
        store.put(NAMESPACE, &key::<P>(identity, revision), &postcard::to_allocvec(&probed).expect("probe results serialize"));
        run.kept.push(KeptProbe { probe, result, report });
    }
    run
}

/// One probe's process: its result, or how it kept nothing.
fn process(
    program: &Path,
    device: &[&str],
    probe: &'static str,
) -> Result<(ProbeResult<u64>, String), ProbeFailure> {
    let failed = |reason: String| ProbeFailure::Failed { probe, reason };
    let mut child = Command::new(program)
        .arg(PROBE_COMMAND)
        .args(device)
        .arg(probe)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| failed(format!("starting {}: {error}", program.display())))?;
    let output = drain(child.stdout.take().expect("stdout is piped"));
    let report = drain(child.stderr.take().expect("stderr is piped"));
    let started = Instant::now();
    let limit = started + PROBE_LIMIT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= limit => {
                // If the child exited between `try_wait` and `kill`, Unix
                // reports `InvalidInput` and Windows may report `PermissionDenied`.
                match child.kill() {
                    Ok(()) => {}
                    Err(error)
                        if matches!(
                            error.kind(),
                            std::io::ErrorKind::InvalidInput | std::io::ErrorKind::PermissionDenied
                        ) => {}
                    Err(error) => {
                        let _ = child.wait();
                        let _ = output.join();
                        let _ = report.join();
                        return Err(failed(format!("stopping its hung process: {error}")));
                    }
                }
                let waited = child.wait();
                let _ = output.join();
                let _ = report.join();
                return match waited {
                    Ok(_) => Err(ProbeFailure::Stopped { probe, after: started.elapsed() }),
                    Err(error) => Err(failed(format!("waiting for its stopped process: {error}"))),
                };
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(error) => return Err(failed(format!("waiting for its process: {error}"))),
        }
    };
    let joined = |pipe: std::thread::JoinHandle<std::io::Result<Vec<u8>>>, name: &str| {
        pipe.join()
            .expect("a pipe's reader does not panic")
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .map_err(|error| failed(format!("reading its standard {name}: {error}")))
    };
    let (output, report) = (joined(output, "output")?, joined(report, "error")?);
    // A crash's report can hold a whole compiler log: its end is kept.
    let report = truncate_report_tail(report.trim(), MAX_REPORT_BYTES).to_owned();
    let mut lines = output.lines();
    let began = lines.next() == Some(PROBING);
    match status.code() {
        Some(0) => lines
            .next()
            .filter(|_| began)
            .and_then(ProbeResult::parse)
            .map(|result| (result, report))
            .ok_or_else(|| failed(format!("its process wrote no result: `{}`", output.trim()))),
        Some(1) => Err(failed(report)),
        _ if !began => Err(failed(format!("its process ended with {status} before it began probing: {report}"))),
        _ => match crash(status) {
            Some(crash) => Ok((ProbeResult::Unanswerable(format!("its process crashed ({crash}): {report}")), String::new())),
            None => Err(failed(format!("its process ended with {status}, which is no crash: {report}"))),
        },
    }
}

/// Maximum bytes retained from the tail of a probe process's stderr report.
const MAX_REPORT_BYTES: usize = 4096;

/// Retain at most `max_bytes` from the end of `text`, advancing past any
/// split multi-byte UTF-8 sequence so the result always begins on a character
/// boundary and never falls back to returning an untruncated log.
fn truncate_report_tail(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut start = text.len() - max_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

/// The crash that ended a process of `status`, which a probe keeps as its
/// finding: a fault, trap or abort (as a driver's compiler ends in), never
/// a kill or termination from outside, which says nothing of the probe.
#[cfg(unix)]
fn crash(status: ExitStatus) -> Option<&'static str> {
    use std::os::unix::process::ExitStatusExt;
    match status.signal()? {
        libc::SIGSEGV => Some("SIGSEGV"),
        libc::SIGTRAP => Some("SIGTRAP"),
        libc::SIGABRT => Some("SIGABRT"),
        libc::SIGILL => Some("SIGILL"),
        libc::SIGBUS => Some("SIGBUS"),
        _ => None,
    }
}

/// The crash that ended a process of `status`: on Windows its exit code is
/// the exception's status (an abort fails fast, as a stack buffer overrun).
#[cfg(windows)]
fn crash(status: ExitStatus) -> Option<&'static str> {
    use windows_sys::Win32::Foundation::{
        STATUS_ACCESS_VIOLATION, STATUS_BREAKPOINT, STATUS_DATATYPE_MISALIGNMENT, STATUS_ILLEGAL_INSTRUCTION,
        STATUS_STACK_BUFFER_OVERRUN,
    };
    match status.code()? {
        STATUS_ACCESS_VIOLATION => Some("access violation"),
        STATUS_BREAKPOINT => Some("breakpoint"),
        STATUS_STACK_BUFFER_OVERRUN => Some("fail fast"),
        STATUS_ILLEGAL_INSTRUCTION => Some("illegal instruction"),
        STATUS_DATATYPE_MISALIGNMENT => Some("misalignment"),
        _ => None,
    }
}

/// Read all of `source` on a thread of its own, so neither of a process's
/// pipes fills while the other is read.
fn drain(mut source: impl Read + Send + 'static) -> std::thread::JoinHandle<std::io::Result<Vec<u8>>> {
    seismic_threads::spawn("probe-drain", move || {
        let mut bytes = Vec::new();
        source.read_to_end(&mut bytes).map(|_| bytes)
    })
    .expect("invariant violated: the host starts a thread")
}

/// Whether this process was started as a probe process (its first argument
/// is [`PROBE_COMMAND`]).
pub fn is_probe_invocation() -> bool {
    std::env::args_os().nth(1).is_some_and(|first| first == PROBE_COMMAND)
}

/// Serve one probe and exit, where this process was started as a probe
/// process (its first argument is [`PROBE_COMMAND`]); return at once
/// otherwise. Every executable that runs the measurement job calls it first
/// thing in its program (the engine's process entry does, for every engine
/// binary). An executable that does not starts again as itself,
/// never writes [`PROBING`], and so keeps nothing ([`run`]).
pub fn serve_probe_if_asked() {
    if !is_probe_invocation() {
        return;
    }
    let arguments = std::env::args_os()
        .skip(2)
        .map(|argument| argument.into_string())
        .collect::<Result<Vec<_>, _>>();
    std::process::exit(match arguments {
        Ok(arguments) => serve(&arguments),
        Err(argument) => {
            eprintln!("the probe argument {argument:?} is not UTF-8");
            1
        }
    })
}

/// The probe process: open the device `BACKEND DEVICE` names, write
/// [`PROBING`], run probe `PROBE`, and write its result's line, exiting 0.
/// A failure that says nothing of the device, a panic included, exits 1 with
/// its reason on standard error. A probe that crashes the driver ends the
/// process otherwise, which its spawner keeps as the probe's finding.
fn serve(arguments: &[String]) -> i32 {
    // A panic is this program's failure, not the device's: it keeps
    // nothing, so it ends as the probe's failure.
    let outcome = seismic_threads::recoverable(|| -> Result<ProbeResult<u64>, String> {
        let [backend, device, probe] = arguments else {
            return Err(format!("usage: EXECUTABLE {PROBE_COMMAND} BACKEND DEVICE PROBE"));
        };
        match backend.as_str() {
            #[cfg(not(target_os = "macos"))]
            "vulkan" => {
                let device = seismic_vulkan::probe::open(device)?;
                use std::io::Write;
                let mut stdout = std::io::stdout();
                writeln!(stdout, "{PROBING}").and_then(|()| stdout.flush()).map_err(|error| error.to_string())?;
                seismic_vulkan::probe::run(&device, probe)
            }
            other => {
                let _ = (device, probe);
                Err(format!("this build has no probes of backend `{other}`"))
            }
        }
    })
    .unwrap_or_else(|panic| Err(format!("the probe panicked: {panic}")));
    match outcome {
        Ok(result) => {
            println!("{}", result.line());
            0
        }
        Err(reason) => {
            eprintln!("{reason}");
            1
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use seismic_native_target::MemoryStore;
    use seismic_lang::device::vulkan::Probed;

    /// A process's answer is kept, and its crash after it began probing is
    /// kept as unanswerable; its failure (exit 1), a crash before it began or
    /// a kill keeps nothing, so the next run asks it again, and only it; a program
    /// that cannot start runs nothing; what is kept is keyed by the
    /// identity, so another driver keeps nothing of it; and stored bytes that
    /// do not decode are a miss.
    #[test]
    fn probe_processes_keep_answers_and_crashes_and_retry_failures() {
        let directory = std::env::temp_dir().join(format!("seismic-probes-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        let program = directory.join("probe");
        std::fs::write(
            &program,
            "#!/bin/sh\n[ \"$1 $2 $3\" = 'seismic-probe vulkan device' ] || exit 1\ncase \"$4\" in\n  rte_32_division) echo probing; echo 'answer 1' ;;\n  denorm_preserve_32) echo probing; echo 'answer 1' ;;\n  float16_arithmetic) echo probing; echo 'answer 1' ;;\n  logical_subgroup_ops) echo probing; echo 'answer 1' ;;\n  shader_fma_32) echo probing; echo 'answer 1' ;;\n  maximal_reconvergence) echo probing; echo 'answer 1' ;;\n  compute_numerics) echo probing; echo 'answer 1' ;;\n  cooperative_matrix_f16) echo probing; echo 'answer 1' ;;\n  wide_accumulators) echo probing; echo 'the compiler trapped' >&2; kill -SEGV $$ ;;\n  thread_registers) [ -e \"$0.ran\" ] && { echo probing; kill -KILL $$; }; touch \"$0.ran\"; echo 'no device' >&2; kill -SEGV $$ ;;\n  register_file) echo probing; echo 'registers: measured' >&2; echo 'answer 65536' ;;\nesac\n",
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        let identity = Identity {
            physical: seismic_topology::PhysicalIdentity::Uuid([7; 16]),
            backend: seismic_topology::BackendName::Vulkan,
            driver: "vulkan driver 4 version 1".into(),
        };
        let store = MemoryStore::default();
        let later = Instant::now() + std::time::Duration::from_secs(30);
        let device = ["vulkan", "device"];
        let first = run::<Probed>(&store, &identity, 1, &program, &device, later);
        let kept = first.kept.iter().map(|kept| (kept.probe, kept.result.clone())).collect::<Vec<_>>();
        assert_eq!(kept[0], ("rte_32_division", ProbeResult::Answer(1)));
        assert_eq!(kept[1], ("denorm_preserve_32", ProbeResult::Answer(1)));
        assert_eq!(kept[2], ("float16_arithmetic", ProbeResult::Answer(1)));
        assert_eq!(kept[3], ("logical_subgroup_ops", ProbeResult::Answer(1)));
        assert_eq!(kept[4], ("shader_fma_32", ProbeResult::Answer(1)));
        assert_eq!(kept[5], ("maximal_reconvergence", ProbeResult::Answer(1)));
        assert_eq!(kept[6], ("compute_numerics", ProbeResult::Answer(1)));
        assert_eq!(kept[7], ("cooperative_matrix_f16", ProbeResult::Answer(1)));
        assert!(matches!(&kept[8], ("wide_accumulators", ProbeResult::Unanswerable(reason)) if reason.contains("the compiler trapped")));
        assert_eq!(kept[9], ("register_file", ProbeResult::Answer(65536)));
        assert_eq!(first.kept[9].report, "registers: measured");
        assert!(matches!(&first.failures[..], [ProbeFailure::Failed { probe: "thread_registers", reason }] if reason.contains("before it began probing")));
        let probed: Probed = stored(&store, &identity, 1);
        assert_eq!(probed.unrun(), ["thread_registers"]);
        let again = run::<Probed>(&store, &identity, 1, &program, &device, later);
        assert!(
            again.kept.is_empty() && matches!(&again.failures[..], [ProbeFailure::Failed { probe: "thread_registers", reason }] if reason.contains("no crash")),
            "only the failed probe runs again, and its kill keeps nothing: {:?}",
            again.failures
        );
        let total = <Probed as Probes>::PROBES.len();
        let updated = Identity { driver: "vulkan driver 4 version 2".into(), ..identity.clone() };
        assert_eq!(stored::<Probed>(&store, &updated, 1).unrun().len(), total);
        assert_eq!(stored::<Probed>(&store, &identity, 2).unrun().len(), total);
        let absent = run::<Probed>(&store, &updated, 1, &directory.join("absent"), &device, later);
        assert!(absent.kept.is_empty() && absent.failures.len() == total);
        store.put(NAMESPACE, &key::<Probed>(&identity, 1), &[0xff; 3]);
        assert_eq!(stored::<Probed>(&store, &identity, 1).unrun().len(), total, "damaged results are a miss");
        let runs = JOB_PROBES_RUN.load(std::sync::atomic::Ordering::Relaxed);
        let reprobed = run::<Probed>(&store, &identity, 1, &program, &device, later);
        assert!(JOB_PROBES_RUN.load(std::sync::atomic::Ordering::Relaxed) - runs >= total as u64, "every probe of damaged results runs again, counted");
        assert_eq!(reprobed.kept.len(), total - 1, "and what they keep is stored over the damage");
        assert_eq!(stored::<Probed>(&store, &identity, 1).unrun(), ["thread_registers"]);
        std::fs::remove_dir_all(&directory).unwrap();
    }
}

#[cfg(test)]
mod report_truncation_tests {
    use super::*;

    #[test]
    fn truncate_report_tail_handles_utf8_boundaries() {
        assert_eq!(truncate_report_tail("short", 4096), "short");
        assert_eq!(truncate_report_tail("abcdef", 4), "cdef");

        // 4-byte UTF-8 characters ('🦀' = 4 bytes) with a 1-byte ASCII suffix so
        // `len - MAX_REPORT_BYTES` lands inside a multi-byte character.
        let mut log = String::new();
        while log.len() <= MAX_REPORT_BYTES + 20 {
            log.push('🦀');
        }
        log.push('y');
        assert!(!log.is_char_boundary(log.len() - MAX_REPORT_BYTES));

        let truncated = truncate_report_tail(&log, MAX_REPORT_BYTES);
        assert!(truncated.len() <= MAX_REPORT_BYTES);
        assert!(truncated.len() > MAX_REPORT_BYTES - 4);
        assert!(log.ends_with(truncated));
        assert!(truncated.ends_with('y'));
        assert!(truncated[..truncated.len() - 1].chars().all(|c| c == '🦀'));

        // Edge case: max_bytes smaller than the final character.
        assert_eq!(truncate_report_tail("🦀", 2), "");
        assert_eq!(truncate_report_tail("🦀", 0), "");
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn has_unrun_detects_missing_and_stale_vulkan_probe_revisions() {
        use crate::artifacts::MemoryStore;
        use seismic_lang::device::{ProbeResult, Probes};

        let store = MemoryStore::default();
        let topology = seismic_topology::fixtures::recorded::ryzen_7530u_windows();
        let gpu = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic_topology::BackendName::Vulkan)
            .expect("fixture Vulkan GPU");
        let cpu = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic_topology::BackendName::Cpu)
            .expect("fixture CPU");
        let identity = topology.executor_identity(gpu.id()).unwrap();

        // CPU has no probes; Vulkan GPU with an empty store has unrun probes.
        assert!(!has_unrun(&topology, cpu, &store));
        assert!(has_unrun(&topology, gpu, &store));

        // Storing all probes under an older revision still leaves the current revision unrun.
        let mut complete = seismic_vulkan::Probed::default();
        for (name, _) in <seismic_vulkan::Probed as Probes>::PROBES {
            complete.record(name, ProbeResult::Answer(1)).unwrap();
        }
        let encoded = postcard::to_allocvec(&complete).unwrap();
        let stale_rev = seismic_vulkan::probe::REVISION.saturating_sub(1);
        store.put(NAMESPACE, &key::<seismic_vulkan::Probed>(&identity, stale_rev), &encoded);
        assert!(
            has_unrun(&topology, gpu, &store),
            "stale probe revision must still report unrun probes for the current revision"
        );

        // Once all probes are stored at the current revision, has_unrun becomes false.
        store.put(
            NAMESPACE,
            &key::<seismic_vulkan::Probed>(&identity, seismic_vulkan::probe::REVISION),
            &encoded,
        );
        assert!(!has_unrun(&topology, gpu, &store));
        assert!(floor_failure(&topology, gpu, &store).is_none());

        // Storing a failed compute_numerics probe with a detailed reason surfaces it via floor_failure.
        let mut failed = complete.clone();
        failed
            .record(
                "compute_numerics",
                ProbeResult::Unanswerable("repack planar_qs[0]: got 0x00, expected 0xab (16 mismatches)".into()),
            )
            .unwrap();
        store.put(
            NAMESPACE,
            &key::<seismic_vulkan::Probed>(&identity, seismic_vulkan::probe::REVISION),
            &postcard::to_allocvec(&failed).unwrap(),
        );
        let reason = floor_failure(&topology, gpu, &store)
            .expect("failed compute_numerics probe must report floor_failure");
        assert!(reason.contains("compute_numerics"), "missing probe name: {reason}");
        assert!(
            reason.contains("repack planar_qs[0]"),
            "missing detailed mismatch diagnostic: {reason}"
        );
        assert!(floor_failure(&topology, cpu, &store).is_none());
    }
}
