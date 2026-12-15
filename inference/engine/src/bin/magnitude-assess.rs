//! Metadata-only model assessment on this machine's selected device.
//!
//! Measures the machine first, in process, through the function the
//! measurement job runs (`worker::measure::measure_machine`): the records of
//! the selected executor's cost points the kernel cache holds are kept, and
//! only the points without one are timed (which opens the executor). Then
//! derives the executor's costs from the records as a start does, prepares
//! every model from its headers and assesses it against stable memory
//! capacity and, when it fits, estimates its decode speed from those costs;
//! prints one JSON object per model, shaped like the service's per-profile
//! assessment result, with the model's capabilities and template
//! fingerprint alongside. `--topology` prints the topology, its discovery
//! diagnostics and the executor's costs (each with its samples and interval)
//! instead; `--breakdown` prints each model's step call by call. Built with
//! the `machine-line` feature, `--line` also measures the machine's line,
//! in a job of its own, and `--topology` prints it: a development
//! measurement, which no served engine's job takes. The evaluation rig
//! runs it per model, and for the topology.

use magnitude_engine::{
    assessment::{
        finish_model_assessment, prepare_model_assessment, AssessmentSetup, AssessmentStructure,
        DrafterVerdict, Measurements, ModelAssessment, ModelExecution, ModelPackagePaths,
        ModelResidency, Performance, PreparedModelAssessment,
    },
    error::UnsupportedModel,
    options::{standard_service_limits, ModelMethod, ModelPolicy, PROFILE_SEQUENCES},
    worker::measure::{hang_silence, measure_machine, observe_measurement, report_measurement, MeasureEvent, MeasureJob, MeasureRequest},
    worker::transport::{worker_process_transport, Transport},
    worker::{start_worker_process, WorkerExit, WorkerProcess, WorkerReport},
};
#[cfg(feature = "machine-line")]
use magnitude_engine::worker::measure::measure_line;
use magnitude_executor::{
    assessment::{
        lookahead, Derived, DomainFit, ExecutionFit, ExecutionShortfall, ExecutorCosts, FormatRates,
        HistoryCosts, MatrixCosts, MeasuredCost, Outstanding, PointRequests, StoredCosts,
        WeightRate, MEASUREMENT_SECONDS,
    },
    platform::{DeviceRequest, ReleaseRate},
    KernelCache,
};
use seismic::measure::pricing::{CallSeconds, DevicePrice, Pricing, Storage};
use seismic::{Devices, DiagnosticSource, Element, ExecutorSelector, StoreId, StoreIdentity};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const STANDARD_DEPTHS: [u32; 3] = [25_000, 50_000, 75_000];

struct Options {
    device: DeviceRequest,
    /// The kernel cache, which holds the machine's measurements.
    kernels: PathBuf,
    /// The model store, whose volume's read line prices streamed models'
    /// file reads: the kernel cache's directory by default.
    storage: PathBuf,
    depths: Vec<u32>,
    /// The conversations decoding together.
    sequences: u32,
    /// Print each model's step call by call at each depth.
    breakdown: bool,
    /// The measurement job's time, its service's by default.
    time: Duration,
    /// This process is the measurement job of the process that started it
    /// ([`bounded_job`]), of the executor that process selected, taking the
    /// requests of the kind: measure, and assess nothing.
    job: Option<(ExecutorSelector, Job)>,
    /// Also measure the machine's line (`--line`): a development measurement
    /// the runtime never takes, in a job of its own after the machine's.
    #[cfg(feature = "machine-line")]
    line: bool,
    /// Print the topology, its discovery diagnostics, its measurements and
    /// the executor costs rather than assess models.
    topology: bool,
    /// The bound on a load's weights (`ModelPolicy::weight_bound`): a cap on
    /// every weight byte, or a device room.
    weight_bound: Option<magnitude_executor::WeightBound>,
    /// The one context each model is assessed at, as a load serving it there
    /// (`AssessmentStructure::served_context`): the largest of its served
    /// tiers that fits when none.
    context: Option<usize>,
    models: Vec<ModelPackagePaths>,
}

/// The flag a job's own process is started with ([`bounded_job`]), with the
/// executor its starter selected, so the job discovers the machine once, as
/// its measurement does, and not again to select it.
const JOB_ONLY: &str = "--measurement-job-only";

/// As [`JOB_ONLY`], for the job of the machine's line alone ([`Job::Line`]).
#[cfg(feature = "machine-line")]
const LINE_JOB_ONLY: &str = "--measurement-line-job-only";

const USAGE: &str = "magnitude-assess --device auto|metal|cuda|vulkan|cpu --kernels DIR \
     [--storage DIR] [--seconds 10] [--depths 25000,50000,75000] [--sequences 1] [--breakdown] \
     [--method auto|plain] [--weight-cap BYTES | --device-room BYTES] [--context TOKENS] \
     (--topology | TARGET.gguf[,[PROJECTOR.gguf][,DRAFT.gguf]]...)";

/// The requests a measurement job takes.
#[derive(Clone, Copy)]
enum Job {
    /// The machine's.
    Machine,
    /// The machine's line alone, a development measurement.
    #[cfg(feature = "machine-line")]
    Line,
}

fn value(flag: &str, args: &mut impl Iterator<Item = String>) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

/// The executor a job's flag `argument` names.
fn job_executor(argument: &str, args: &mut impl Iterator<Item = String>) -> Result<ExecutorSelector, String> {
    value(argument, args)?.parse().map_err(|error| format!("{argument}: {error}"))
}

fn parse() -> Result<Options, String> {
    let mut device = None;
    let mut kernels = None;
    let mut storage = None;
    let mut depths = STANDARD_DEPTHS.to_vec();
    // A serving profile's, as the service estimates.
    let mut sequences = PROFILE_SEQUENCES;
    let mut breakdown = false;
    let mut seconds = MEASUREMENT_SECONDS;
    let mut method = ModelMethod::Auto;
    let mut topology = false;
    #[cfg(feature = "machine-line")]
    let mut line = false;
    let mut weight_bound = None;
    let mut context = None;
    let mut job = None;
    let mut models = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--device" => {
                device = Some(
                    value(&argument, &mut args)?
                        .parse()
                        .map_err(|error| format!("{error}"))?,
                )
            }
            "--depths" => {
                depths = value(&argument, &mut args)?
                    .split(',')
                    .map(|depth| {
                        depth
                            .parse::<u32>()
                            .map_err(|error| format!("--depths {depth}: {error}"))
                    })
                    .collect::<Result<_, _>>()?
            }
            "--sequences" => {
                sequences = value(&argument, &mut args)?
                    .parse()
                    .map_err(|error| format!("--sequences: {error}"))?
            }
            "--seconds" => {
                seconds = value(&argument, &mut args)?
                    .parse()
                    .map_err(|error| format!("--seconds: {error}"))?
            }
            "--kernels" => kernels = Some(PathBuf::from(value(&argument, &mut args)?)),
            "--storage" => storage = Some(PathBuf::from(value(&argument, &mut args)?)),
            "--breakdown" => breakdown = true,
            "--method" => {
                method = match value(&argument, &mut args)?.as_str() {
                    "auto" => ModelMethod::Auto,
                    "plain" => ModelMethod::Plain,
                    other => return Err(format!("--method takes auto or plain, not {other}")),
                }
            }
            "--topology" => topology = true,
            #[cfg(feature = "machine-line")]
            "--line" => line = true,
            "--weight-cap" | "--device-room" => {
                let bytes = value(&argument, &mut args)?
                    .parse()
                    .map_err(|error| format!("{argument}: {error}"))?;
                if weight_bound.is_some() {
                    return Err("--weight-cap and --device-room are one bound each: give one, once".into());
                }
                weight_bound = Some(match argument.as_str() {
                    "--weight-cap" => magnitude_executor::WeightBound::Cap(bytes),
                    _ => magnitude_executor::WeightBound::Room(bytes),
                });
            }
            "--context" => {
                context = Some(
                    value(&argument, &mut args)?
                        .parse()
                        .map_err(|error| format!("--context: {error}"))?,
                )
            }
            "--artifacts" => {
                let path = PathBuf::from(value(&argument, &mut args)?);
                let text = std::fs::read_to_string(&path)
                    .map_err(|error| format!("--artifacts {}: {error}", path.display()))?;
                let raw: Value = serde_json::from_str(&text)
                    .map_err(|error| format!("--artifacts {}: {error}", path.display()))?;
                let target_shards = raw
                    .get("target_files")
                    .and_then(Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .map(|item| {
                                item.as_str()
                                    .map(PathBuf::from)
                                    .ok_or_else(|| format!("--artifacts {}: target_files entry must be a string", path.display()))
                            })
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .transpose()?
                    .filter(|files| !files.is_empty())
                    .map(Ok)
                    .unwrap_or_else(|| {
                        raw.get("target")
                            .and_then(Value::as_str)
                            .map(|target| vec![PathBuf::from(target)])
                            .ok_or_else(|| format!("--artifacts {}: missing target", path.display()))
                    })?;
                let projector = raw
                    .get("projector")
                    .and_then(|value| value.get("path"))
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                let draft = raw
                    .get("drafter")
                    .and_then(|value| value.get("path"))
                    .and_then(Value::as_str)
                    .map(PathBuf::from);
                models.push(ModelPackagePaths {
                    target_shards,
                    projector,
                    draft,
                    method: ModelMethod::Auto,
                });
            }
            JOB_ONLY => job = Some((job_executor(&argument, &mut args)?, Job::Machine)),
            #[cfg(feature = "machine-line")]
            LINE_JOB_ONLY => job = Some((job_executor(&argument, &mut args)?, Job::Line)),
            "--help" | "-h" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            flag if flag.starts_with("--") => {
                return Err(format!("unknown flag: {flag} (try --help)"));
            }
            model => {
                // TARGET[,PROJECTOR[,DRAFT]]; an empty projector names none.
                let mut components = model.splitn(3, ',');
                let component = |path: Option<&str>| {
                    path.filter(|path| !path.is_empty()).map(PathBuf::from)
                };
                models.push(ModelPackagePaths::single(
                    PathBuf::from(components.next().expect("split yields one part")),
                    component(components.next()),
                    component(components.next()),
                    ModelMethod::Auto,
                ));
            }
        }
    }
    if topology == !models.is_empty() {
        return Err(format!(
            "give --topology or models, not both or neither\n{USAGE}"
        ));
    }
    for model in &mut models {
        model.method = method;
    }
    let kernels: PathBuf = kernels.ok_or("--kernels is required")?;
    Ok(Options {
        device: device.ok_or("--device is required")?,
        storage: storage.unwrap_or_else(|| kernels.clone()),
        kernels,
        depths,
        sequences,
        breakdown,
        time: Duration::try_from_secs_f64(seconds)
            .map_err(|error| format!("--seconds: {error}"))?,
        job,
        #[cfg(feature = "machine-line")]
        line,
        topology,
        weight_bound,
        context,
        models,
    })
}

/// Outcome of one measurement job process ([`bounded_job`]).
struct JobOutcome {
    seconds: f64,
    /// Whether the job reported its outcome with no failures.
    measured: bool,
    /// Whether the job stored at least one record.
    recorded: bool,
    /// Whether the job hung or was lost without reporting its outcome.
    ended_abnormally: bool,
}

/// Run the measurement job in a process of its own, reading its events as
/// it reports them ([`report_measurement`]), until it reports its outcome
/// or hangs: silent past [`hang_silence`], the one hang policy every host
/// of a job keeps, when it is killed. A native submission, a driver call or
/// a compile cannot be cancelled, so only the kill bounds it, whatever the
/// kernel cache holds. What it stored stands; a point it was attempting
/// counts as ended this job, and one that ends two is recorded unobtainable,
/// so a point that hangs does not hang every job.
fn bounded_job(time: Duration, executor: ExecutorSelector, scope: Job) -> Result<JobOutcome, String> {
    eprintln!("magnitude-assess: measuring this machine, {:.0} s", time.as_secs_f64());
    let started = Instant::now();
    let mut command = std::process::Command::new(std::env::current_exe().map_err(|error| error.to_string())?);
    command
        .args(std::env::args_os().skip(1))
        .arg(match scope {
            Job::Machine => JOB_ONLY,
            #[cfg(feature = "machine-line")]
            Job::Line => LINE_JOB_ONLY,
        })
        .arg(executor.to_string());
    let WorkerProcess { transport, retire } =
        start_worker_process(&mut command).map_err(|error| format!("the measurement job: {error}"))?;
    let (events, heard) = std::sync::mpsc::channel();
    let reader = seismic::threads::spawn("measurement-job-reader", move || {
        observe_measurement(transport, |event| {
            let _ = events.send(event);
        })
    })
    .map_err(|error| format!("the measurement job's reader: {error}"))?;
    let mut opened = false;
    let mut recorded = false;
    let hung = loop {
        match heard.recv_timeout(hang_silence(opened)) {
            Ok(MeasureEvent::Opened) => opened = true,
            Ok(MeasureEvent::Recorded(key, record)) => {
                recorded = true;
                eprintln!("magnitude-assess: {:.3} s: {key:?}: {record:?}", started.elapsed().as_secs_f64())
            }
            Ok(MeasureEvent::Attempting(_) | MeasureEvent::Progress(_)) => {}
            // The reader ended: the job reported its outcome, or its stream ended.
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break false,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => break true,
        }
    };
    let retire = |report| retire(report).map_err(|error| format!("the measurement job: {error}"));
    let joined = |reader: std::thread::JoinHandle<_>| reader.join().expect("the measurement job's reader's panic ends the process");
    let (measured, ended_abnormally) = if hung {
        // Killing it ends its stream, and so its reader.
        let ended = retire(WorkerReport::Unreported)?;
        let _ = joined(reader);
        eprintln!("magnitude-assess: the measurement job hung and was killed ({ended}); what it stored stands");
        (false, true)
    } else {
        // Its stream ended, its outcome reported or not: it is waited for.
        let outcome = joined(reader);
        let ended = retire(match outcome {
            Ok(_) => WorkerReport::Reported,
            Err(_) => WorkerReport::Ended,
        })?;
        match outcome {
            Ok(failures) => {
                for failure in &failures {
                    eprintln!("magnitude-assess: not measured: {failure}");
                }
                (failures.is_empty(), false)
            }
            Err(lost) => {
                eprintln!("magnitude-assess: the measurement job was lost: {lost}; it {ended}");
                (false, true)
            }
        }
    };
    let seconds = started.elapsed().as_secs_f64();
    eprintln!("magnitude-assess: measured in {seconds:.3} s");
    Ok(JobOutcome { seconds, measured, recorded, ended_abnormally })
}

/// The requests a measurement job of `scope` still has points of left to
/// measure, in its order.
fn outstanding_requests(
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    options: &Options,
    scope: Job,
) -> Result<Outstanding, String> {
    let records = KernelCache::measurement_records(&options.kernels);
    let costs = StoredCosts::outstanding_of(&ExecutorCosts::stored(topology, executor, &records));
    match scope {
        Job::Machine => PointRequests::new(&options.kernels).outstanding(
            topology,
            executor,
            &options.storage,
            &records,
            costs,
        ),
        #[cfg(feature = "machine-line")]
        Job::Line => Ok(magnitude_executor::assessment::line_outstanding(
            topology, executor, &records, costs,
        )),
    }
}

/// Run [`bounded_job`] for `scope` until nothing of `scope` remains
/// outstanding, or a job makes no progress (recorded nothing and left the
/// outstanding set unchanged) or ends abnormally.
///
/// Returns `(total_seconds, measured)` where `measured` is true only when
/// every job reported no failures and nothing of `scope` remains outstanding.
fn settle_bounded_jobs(
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    options: &Options,
    scope: Job,
) -> Result<(f64, bool), String> {
    let mut total_seconds = 0.0;
    let mut measured = true;
    let mut before = outstanding_requests(topology, executor, options, scope)?;
    loop {
        let outcome = bounded_job(options.time, executor.selector(), scope)?;
        total_seconds += outcome.seconds;
        measured &= outcome.measured;
        let after = outstanding_requests(topology, executor, options, scope)?;
        if after.is_empty() {
            return Ok((total_seconds, measured));
        }
        if outcome.ended_abnormally {
            return Ok((total_seconds, false));
        }
        if !outcome.recorded && after == before {
            eprintln!("magnitude-assess: not measured: a measurement job measured nothing of {after:?}");
            return Ok((total_seconds, false));
        }
        before = after;
    }
}

fn main() {
    magnitude_executor::main("magnitude-main", start)
}

fn start() {
    if let Err(error) = magnitude_engine::telemetry::log_to_stderr() {
        eprintln!("magnitude-assess: {error}");
        std::process::exit(1);
    }
    match run() {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(error) => {
            eprintln!("magnitude-assess: {error}");
            std::process::exit(1);
        }
    }
}

/// Returns whether every model produced a result.
fn run() -> Result<bool, String> {
    let options = parse()?;
    // The kernel cache's volume is a served path, and so is the directory
    // of each model, whose volume its assessed load reads from.
    std::fs::create_dir_all(&options.kernels).map_err(|error| error.to_string())?;
    let mut served = vec![options.kernels.clone()];
    for model in &options.models {
        let directory = std::path::absolute(model.target())
            .map_err(|error| error.to_string())?
            .parent()
            .ok_or_else(|| format!("{} has no directory", model.target().display()))?
            .to_path_buf();
        if !served.contains(&directory) {
            served.push(directory);
        }
    }
    if let Some((executor, scope)) = options.job {
        // Measured as the job measures, its events reported to the process
        // that started it ([`bounded_job`]), which keeps its hang guard.
        let job = match scope {
            Job::Machine => measure_machine,
            #[cfg(feature = "machine-line")]
            Job::Line => measure_line,
        };
        let request = MeasureRequest {
            reserved: None,
            paths: served,
            kernels: options.kernels.clone(),
            storage: options.storage.clone(),
            executor,
            // Nothing preempts the tool's job; its process names it.
            job: MeasureJob(u64::from(std::process::id())),
            time: options.time,
        };
        let (_, sender) = worker_process_transport()
            .map_err(|error| format!("failed to open measurement worker transport: {error}"))?
            .split();
        let served = report_measurement(&request, sender, job);
        // Every record is stored: the job's process ends as the service's
        // measurement worker's does.
        let code = match &served.exit {
            WorkerExit::Measured => 0,
            _ => 1,
        };
        served.end_process(code);
    }
    let catalog = Devices::discover(&served).map_err(|error| error.to_string())?;
    let mut structure = AssessmentStructure::discover(
        &catalog,
        options.device,
        Some(options.kernels.as_path()),
        ReleaseRate::of_machine(Some((options.kernels.as_path(), &*catalog.topology()))),
        ModelPolicy { weight_bound: options.weight_bound, ..ModelPolicy::default() },
        standard_service_limits(),
    )
    .map_err(|error| error.to_string())?;
    structure.served_context = options.context;
    let executor = &structure.selected.info;
    eprintln!(
        "magnitude-assess: {} ({})",
        executor.name(),
        executor.backend().as_str()
    );

    // The models are prepared from their headers; the measurements are
    // the executor's own, whatever the models read.
    let prepared = options
        .models
        .iter()
        .map(|model| {
            let started = Instant::now();
            (
                prepare_model_assessment(model, &structure),
                started.elapsed(),
            )
        })
        .collect::<Vec<_>>();
    let topology = catalog.topology();
    #[cfg_attr(not(feature = "machine-line"), allow(unused_mut))]
    let (mut measure_seconds, mut measured) =
        settle_bounded_jobs(&topology, executor, &options, Job::Machine)?;
    #[cfg(feature = "machine-line")]
    if options.line {
        let (seconds, line_measured) =
            settle_bounded_jobs(&topology, executor, &options, Job::Line)?;
        measure_seconds += seconds;
        measured &= line_measured;
    }
    let measurements = structure.stored_measurements(&options.kernels, &options.storage);

    if options.topology {
        let costs = match &measurements {
            Measurements::Measured {
                costs: measured,
                pending,
                ..
            } => costs(measured, executor.backend(), *pending),
            Measurements::Pending(_) => json!("pending"),
            Measurements::Unavailable { reason } => json!({ "unavailable": reason }),
        };
        // Why a backend or adapter is absent from the graph (an absent
        // driver, an enumeration failure), as discovery retained it.
        let diagnostics = topology
            .diagnostics()
            .iter()
            .map(|diagnostic| {
                let source = match diagnostic.source {
                    DiagnosticSource::Backend(backend) => json!({ "backend": backend.as_str() }),
                    DiagnosticSource::Adapters => json!("adapters"),
                    DiagnosticSource::Host => json!("host"),
                };
                json!({ "source": source, "message": diagnostic.message })
            })
            .collect::<Vec<_>>();
        let normalized: Value =
            serde_json::from_str(&topology.normalized()).expect("the normalized topology is JSON");
        #[cfg_attr(not(feature = "machine-line"), allow(unused_mut))]
        let mut report = json!({
            "topology": normalized,
            "diagnostics": diagnostics,
            "executor": executor.selector().to_string(),
            "executorCosts": costs,
            "measured": measured,
            "measureSeconds": measure_seconds,
        });
        #[cfg(feature = "machine-line")]
        {
            report["machineLine"] = machine_line::stored(&topology, executor, &options.kernels);
        }
        println!("{report}");
        return Ok(measured);
    }

    let setup = AssessmentSetup {
        structure: Arc::new(structure),
        measurements,
    };
    let mut complete = true;
    for (model, (prepared, preparation)) in options.models.iter().zip(prepared) {
        let started = Instant::now();
        let assessed = prepared.and_then(|prepared| {
            if options.breakdown {
                print_breakdown(model, &prepared, &setup, &options)?;
            }
            finish_model_assessment(&prepared, &setup, &options.depths, options.sequences)
        });
        match assessed {
            Ok(assessment) => {
                let mut object = render(&setup, &assessment);
                object["model"] = json!(model.target().display().to_string());
                object["assessmentSeconds"] =
                    json!((preparation + started.elapsed()).as_secs_f64());
                println!("{object}");
            }
            Err(error) => {
                complete = false;
                eprintln!("magnitude-assess: {}: {error}", model.target().display());
            }
        }
    }
    Ok(complete)
}

fn cost(cost: &MeasuredCost) -> Value {
    json!({ "value": cost.value, "interval": cost.interval, "samples": cost.samples })
}

/// The machine's line as the topology report holds it, a development
/// measurement (`--line`).
#[cfg(feature = "machine-line")]
mod machine_line {
    use super::cost;
    use magnitude_executor::assessment::{Line, MachineLine, Peak, Stream};
    use magnitude_executor::KernelCache;
    use serde_json::{json, Value};
    use std::path::Path;

    /// The line `kernels`' records give `executor`, or why there is none.
    pub(super) fn stored(topology: &seismic::DeviceTopology, executor: &seismic::Executor, kernels: &Path) -> Value {
        match MachineLine::stored(topology, executor, &KernelCache::measurement_records(kernels)) {
            Ok(line) => report(&line),
            Err(error) => json!({ "unavailable": error.to_string() }),
        }
    }

    /// The machine's line: the stream's bytes a second and each operand's
    /// operations a second (its marginal rate, where its work scales with the
    /// steps; otherwise unscaled, with the ratio of its increments, 2 where
    /// the work is done), each at the UNROLL it was fastest at and whether a
    /// larger one ran no faster (its launch is the executor costs'), a
    /// device's stream also at the row length it was fastest in.
    fn report(line: &MachineLine) -> Value {
        let figure = |line: &Line, reached: bool| {
            json!({ "perSecond": cost(&line.per_second), "unroll": line.unroll, "reached": reached })
        };
        json!({
            "streamBytes": match &line.stream {
                Stream::Kernel(rate) => {
                    let mut stream = figure(&rate.figure().line, rate.is_reached());
                    stream["rowBytes"] = json!(rate.figure().row_bytes);
                    stream
                }
                Stream::Host(rate) => json!({
                    "perSecond": cost(&rate.figure().per_second),
                    "readers": rate.figure().readers,
                    "reached": rate.is_reached(),
                    "hostMemory": true,
                }),
                Stream::Defect(reason) => json!({ "defect": reason.as_str() }),
                Stream::Unobtainable(reason) => json!({ "unobtainable": reason.as_str() }),
            },
            "peakOps": line.peaks.iter().map(|(operand, peak)| match peak {
                Peak::Rate(rate) => {
                    json!({ "operand": operand.name(), "line": figure(rate.figure(), rate.is_reached()) })
                }
                Peak::Unscaled { unroll, ratio, seconds } => json!({
                    "operand": operand.name(),
                    "unscaled": {
                        "unroll": unroll,
                        "incrementRatio": ratio,
                        "secondsAtSAnd2SAnd4S": seconds.iter().map(cost).collect::<Vec<_>>(),
                    },
                }),
                Peak::Defect(reason) => json!({ "operand": operand.name(), "defect": reason.as_str() }),
                Peak::Unobtainable(reason) => json!({ "operand": operand.name(), "unobtainable": reason.as_str() }),
            }).collect::<Vec<_>>(),
        })
    }
}

/// The executor's costs, each with its interval and samples, the figures
/// priced from them of `backend`'s formats, and whether a point is still
/// pending.
fn costs(costs: &ExecutorCosts, backend: seismic::BackendName, pending: bool) -> Value {
    let rate = |format: Element, rate: &WeightRate| {
        // The launch cost's share of one call: its two weights of F × 4096
        // at the rate measured.
        let call = format
            .canonical_byte_len(&[rate.features, 4096])
            .map(|bytes| 2.0 * bytes as f64 / rate.bytes_per_second.value)
            .ok();
        json!({
            "format": format.name(),
            "bytesPerSecond": cost(&rate.bytes_per_second),
            "features": rate.features,
            "launchFraction": call.map(|call| costs.launch() / call),
        })
    };
    let matrix = |format: Element, matrix: &MatrixCosts| {
        json!({
            "format": format.name(),
            "flops": cost(&matrix.flops),
            "features": matrix.features,
        })
    };
    let route = |route: seismic::NativeKind,
                 activation: Option<&WeightRate>,
                 formats: &[(Element, FormatRates)]| {
        json!({
            "route": route,
            "rates": activation
                .map(|activation| rate(Element::bf16(), activation))
                .into_iter()
                .chain(formats.iter().map(|(format, rates)| {
                    // Its streaming rate where read, with its pilot's.
                    let mut read = rate(*format, rates.streamed.as_ref().unwrap_or(&rates.pilot));
                    read["streamed"] = json!(rates.streamed.is_some());
                    read["pilotBytesPerSecond"] = cost(&rates.pilot.bytes_per_second);
                    read
                }))
                .collect::<Vec<_>>(),
        })
    };
    let history = |history: &HistoryCosts| {
        json!({
            "layout": history.layout().identity(),
            "rungs": history.rungs().map(|(depth, seconds)| json!({
                "depth": depth,
                "seconds": cost(seconds),
            })).collect::<Vec<_>>(),
        })
    };
    json!({
        // Device storage's first route, its bf16 rate the probe, then the rest.
        "weightRates": std::iter::once(route(
            costs.first.route,
            Some(&costs.first.activation),
            &costs.first.formats,
        ))
        .chain(costs.routes.iter().map(|other| {
            route(other.route, other.activation.as_ref(), &other.formats)
        }))
        .collect::<Vec<_>>(),
        "matrixFlopsPerSecond": costs
            .activation_matrix
            .iter()
            .map(|measured| matrix(Element::bf16(), measured))
            .chain(costs.matrices.iter().map(|(format, measured)| matrix(*format, measured)))
            .collect::<Vec<_>>(),
        "decodeLine": costs.decode_line.map(|line| json!({
            "fixedSecondsPerFlop": line.fixed,
            "rowSecondsPerFlop": line.row,
        })),
        "history": [history(&costs.dense), history(&costs.affine)],
        "composition": match costs.composition() {
            Ok(composition) => cost(&composition),
            Err(error) => json!({ "unavailable": error.to_string() }),
        },
        "launchSeconds": cost(&costs.launch_seconds),
        "stepPipelinedSeconds": cost(&costs.step_pipelined_seconds),
        "stepRoundTripSeconds": cost(&costs.step_round_trip_seconds),
        // Priced from the figures read until measured.
        "derived": costs.derived(backend).iter().map(|derived| match derived {
            Derived::ActivationRate(route) => json!({ "activationRate": route }),
            Derived::WeightRate(route, format) => {
                json!({ "weightRate": { "route": route, "format": format.name() } })
            }
            Derived::ActivationMatrix => json!("activationMatrix"),
            Derived::DecodeLine => json!("decodeLine"),
            Derived::MatrixThroughput(format) => {
                json!({ "matrixThroughput": format.name() })
            }
            Derived::History(layout) => json!({ "history": layout.identity() }),
        }).collect::<Vec<_>>(),
        "pending": pending,
    })
}

/// Each call of the step at each depth, on stderr: whether its bytes or its
/// arithmetic bound it, its launches, and the step cost, to compare with a
/// real decode.
fn print_breakdown(
    model: &ModelPackagePaths,
    prepared: &PreparedModelAssessment,
    setup: &AssessmentSetup,
    options: &Options,
) -> Result<(), magnitude_engine::assessment::ModelAssessmentError> {
    let PreparedModelAssessment::Planned { execution, .. } = prepared else {
        return Ok(());
    };
    let definition = execution.definition();
    let Measurements::Measured { costs, .. } = &setup.measurements else {
        eprintln!(
            "magnitude-assess: {}: no breakdown without measurements",
            model.target().display()
        );
        return Ok(());
    };
    let charge = execution.memory_charge(definition, setup.structure.selected.graph_cost).map_err(magnitude_engine::assessment::ModelAssessmentError::Assessment)?;
    let bounds = &charge.bounds;
    let host = &bounds.host_process;
    eprintln!(
        "magnitude-assess: {}: memory {}",
        model.target().display(),
        json!({
            "exact_resident_bytes": charge.exact_resident_bytes,
            "state_bytes": charge.state_bytes,
            "startup_state_bytes": charge.startup_state_bytes,
            "graph_bytes": bounds.graph_bytes,
            "recorded_graph_bytes": bounds.recorded_graph_bytes,
            "qualification_peak_bytes": bounds.qualification_peak_bytes,
            "target_upload_peak_bytes": bounds.target_upload_peak_bytes,
            "component_upload_bytes": bounds.component_upload_bytes,
            "serving_bytes": charge.serving_bytes,
            "phase_b_allocation_bytes": charge.phase_b_allocation_bytes,
            "allocation_bytes": charge.allocation_bytes,
            "host_table_bytes": charge.host_table_bytes,
            "sealed_graph_host_bytes": bounds.sealed_graph_host_bytes.at_most,
            "bound_graph_host_bytes": bounds.bound_graph_host_bytes,
            "drafter_graph_host_bytes": bounds.drafter_graph_host_bytes,
            "host_runtime_bytes": host.runtime,
            "host_vocabulary_bytes": host.vocabulary,
            "host_program_bytes": host.programs,
            "host_vision_bytes": host.vision,
            "device_context_bytes": bounds.device_process.context,
            "device_program_bytes": bounds.device_process.programs,
            "device_slack_bytes": bounds.device_process.slack,
            "kernels": host.kernels,
            "host_bytes": charge.host_bytes().ok(),
        })
    );
    let failed = magnitude_engine::assessment::ModelAssessmentError::Assessment;
    let sequences = u64::from(options.sequences);
    let census = execution.demand().census();
    let figures = costs.figures(&[&census]);
    let pricing = Pricing { figures: &figures, lookahead: lookahead(execution.draft()) };
    eprintln!(
        "magnitude-assess: {}: {} calls of {} kinds, {sequences} sequences, lookahead {}, activations at \
         {:.1} GB/s, uploads at {:.1} GB/s",
        model.target().display(),
        (0..census.kinds().len()).map(|kind| census.multiplicity(kind)).sum::<u64>(),
        census.kinds().len(),
        pricing.lookahead,
        figures.rates.require_weight_rate(Storage::Device, figures.rates.activation).map_err(|error| failed(error.into()))? / 1e9,
        figures.rates.require_weight_rate(Storage::Upload, figures.rates.activation).map_err(|error| failed(error.into()))? / 1e9,
    );
    for &depth in &options.depths {
        let step = magnitude_cost_model::step_seconds(&census, &pricing, sequences, depth).map_err(|error| failed(error.into()))?;
        let (calls, launches, dispatch_seconds, composition) = match &step.device {
            DevicePrice::Selected(estimate) => {
                eprintln!(
                    "magnitude-assess:   at {depth}: {:.1} µs conditional on class {} and symbolic extents ({} visible history inputs, routes unbound), {} launches, {} DRAM bytes, {} L2 bytes, span {:.1} µs, capacity {:.1} µs, device {:.1} µs, host {:.1} µs, {} search gaps",
                    step.total() * 1e6, estimate.class_rows, estimate.history_tokens.len(), estimate.launches, estimate.dram_bytes,
                    estimate.l2_bytes, estimate.critical_path_us, estimate.capacity_us, estimate.wall_us,
                    (step.step + step.boundaries) * 1e6, estimate.unresolved.len(),
                );
                continue;
            }
            DevicePrice::Forecast { calls, launches, dispatch_seconds, composition } => {
                (calls, launches, dispatch_seconds, composition)
            }
        };
        let sum = |part: &dyn Fn(&CallSeconds) -> f64| calls.iter().map(|call| call.multiplicity as f64 * part(&call.seconds)).sum::<f64>();
        let bound = |compute: bool| sum(&|call| if call.compute_bound() == compute { call.bytes.max(call.compute) } else { 0. });
        eprintln!(
            "magnitude-assess:   at {depth}: {:.1} µs workload forecast per step = {:.3} × (bytes-bound {:.1} + \
             compute-bound {:.1} + attention fixed {:.1} + {} launches {:.1}) + step {:.1} + boundaries {:.1}",
            step.total() * 1e6,
            composition,
            bound(false) * 1e6,
            bound(true) * 1e6,
            sum(&|call| call.fixed) * 1e6,
            launches,
            dispatch_seconds * 1e6,
            step.step * 1e6,
            step.boundaries * 1e6,
        );
        for (kind, call) in calls.iter().enumerate() {
            eprintln!(
                "magnitude-assess:     kind {kind:<3} × {:<4} {:>9.2} µs bytes {:>9.2} µs compute \
                 {:>7.2} µs fixed",
                call.multiplicity,
                call.seconds.bytes * 1e6,
                call.seconds.compute * 1e6,
                call.seconds.fixed * 1e6,
            );
        }
    }
    Ok(())
}

fn render(setup: &AssessmentSetup, assessment: &ModelAssessment) -> Value {
    let (facts, execution) = match assessment {
        ModelAssessment::Unsupported {
            unsupported,
            fingerprint,
        } => {
            let mut object = unsupported_json(unsupported);
            object["_tag"] = json!("Unsupported");
            object["fingerprint"] = json!(fingerprint);
            return object;
        }
        ModelAssessment::Assessed { facts, execution } => (facts, execution),
    };
    let memory = |domains: &[DomainFit]| {
        domains
            .iter()
            .map(|domain| {
                json!({
                    "memoryDomainId": domain_id(setup, domain.domain),
                    "capacityBytes": domain.capacity_bytes,
                    "requiredBytes": domain.required_bytes,
                    "remainingBytes": domain.remaining_bytes,
                })
            })
            .collect::<Vec<_>>()
    };
    let performance = |performance: &Performance| match performance {
        Performance::Pending => json!({ "_tag": "Pending" }),
        Performance::Unavailable { reason } => {
            json!({ "_tag": "Unavailable", "reason": reason })
        }
        Performance::Estimated(estimates) => json!({
            "_tag": "Estimated",
            "decode": estimates.iter().map(|estimate| json!({
                "contextTokens": estimate.context_tokens,
                "estimatedTokensPerSecond": estimate.tokens_per_second,
            })).collect::<Vec<_>>(),
        }),
    };
    let cold = |cold: &magnitude_executor::assessment::ColdSource| {
        use magnitude_executor::assessment::{ColdSource, FileOnly};
        match cold {
            ColdSource::HostTier { slots, cache_bytes } => json!({ "hostRam": { "slots": slots, "cacheBytes": cache_bytes } }),
            ColdSource::File(FileOnly::Unified) => json!({ "file": "unified memory" }),
            ColdSource::File(FileOnly::NoHostRoom) => json!({ "file": "host memory admits no tier slot" }),
        }
    };
    // The plan's expert bank, whole or streamed: what the planner decided
    // beside the fit.
    let bank = |bank: &magnitude_executor::ExpertBankPlan| {
        json!({
            "slots": bank.slots,
            "ceiling": bank.ceiling,
            "whole": bank.whole(),
            "hostSlots": bank.host_slots,
            "places": bank.places,
            "passLaunches": bank.pass.get(),
        })
    };
    let mut object = match execution {
        ModelExecution::Fits {
            fit:
                ExecutionFit {
                    fit_context_tokens,
                    domains,
                    breakdown,
                    placement,
                    bank: planned,
                },
            residency,
        } => json!({
            "_tag": "Fits",
            "servedContextTokens": fit_context_tokens,
            "memory": memory(domains),
            "memoryBreakdown": {
                "weightsBytes": breakdown.weights_bytes,
                "contextBytes": breakdown.context_bytes,
                "overheadBytes": breakdown.overhead_bytes,
            },
            "placement": {
                "deviceBytes": placement.device_bytes,
                "hostBytes": placement.host_bytes,
                "diskBytes": placement.disk_bytes,
            },
            "expertBank": planned.as_ref().map(bank),
            "residency": match residency {
                ModelResidency::Resident { performance: resident } => json!({
                    "_tag": "Resident",
                    "performance": performance(resident),
                }),
                ModelResidency::Streamed {
                    shares,
                    performance: at_share,
                    floor_performance,
                } => json!({
                    "_tag": "Streamed",
                    "expertFloorShare": shares.floor_share(),
                    "expertShare": shares.share(),
                    "coldExperts": cold(shares.cold()),
                    "performance": performance(at_share),
                    "floorPerformance": performance(floor_performance),
                }),
            },
        }),
        ModelExecution::DoesNotFit(ExecutionShortfall {
            fit_context_tokens,
            domains,
            limiting,
            deficit_bytes,
        }) => json!({
            "_tag": "DoesNotFit",
            "shortfallContextTokens": fit_context_tokens,
            "memory": memory(domains),
            "limitingResource": domain_id(setup, *limiting),
            "deficitBytes": deficit_bytes,
        }),
    };
    let reasoning = &facts.capabilities.reasoning;
    object["capabilities"] = json!({
        "vision": facts.capabilities.vision,
        "tools": facts.capabilities.tools,
        "structuredOutput": facts.capabilities.structured_output,
        "reasoning": {
            "supported": reasoning.supported(),
            "efforts": reasoning.efforts,
            "defaultEffort": reasoning.default_effort,
        },
    });
    object["templateFingerprint"] = json!(facts.template_fingerprint);
    object["contextLimit"] = json!(facts.context_limit);
    object["fingerprint"] = json!(facts.fingerprint);
    object["drafter"] = match &facts.drafter {
        DrafterVerdict::None => json!({ "_tag": "None" }),
        DrafterVerdict::Bound {
            method,
            memory_bytes,
        } => json!({
            "_tag": "Bound",
            "method": format!("{method:?}"),
            "memoryBytes": memory_bytes,
        }),
        DrafterVerdict::Rejected(unsupported) => {
            let mut object = unsupported_json(unsupported);
            object["_tag"] = json!("Rejected");
            object
        }
    };
    object
}

/// The reasons (by their debug form, developer output) and detail of a
/// refusal.
fn unsupported_json(unsupported: &UnsupportedModel) -> Value {
    json!({
        "reasons": unsupported
            .reasons
            .iter()
            .map(|reason| format!("{reason:?}"))
            .collect::<Vec<_>>(),
        "detail": unsupported.detail,
    })
}

/// Host RAM is the `system` domain; every other store is named by its store
/// identity.
fn domain_id(setup: &AssessmentSetup, domain: StoreId) -> String {
    match setup
        .structure
        .topology
        .store_identity(domain)
        .expect("assessment domain belongs to topology")
    {
        StoreIdentity::HostRam => "system".to_owned(),
        identity => identity.to_string(),
    }
}
