//! `magnitude-harness`: the only in-process driver of the engine for
//! evaluation. Every engine subcommand takes a catalog model (its acquired
//! paths, `--artifacts`) and template files (`--template`, repeatable), renders
//! each template's lanes sized to its context through the engine's own serving
//! chat path, and writes an evaluation result record
//! (`result.json`) with its traces
//! into a run directory. `mrig` runs it; each subcommand serves instruments:
//!
//! - `render`: the exact tokens of each lane (`rendered.jsonl`).
//! - `time`: prefill and decode throughput at each template's context and
//!   concurrency (`step`).
//! - `logits`: the distributions at every scored position (`logits.f32`,
//!   `logits.json`), judged by `magnitude-references kl` (`kl`).
//! - `draft`: the catalog drafter's proposals at anchors in the scored spans
//!   (`draft.jsonl`, `draft`).
//! - `prepare`: form the executable set without loading weights for serving.
//! - `memory`: one load's host memory against its charge.
//!
//! Every optimized engine run writes per-rank compiler formation records to tuning.jsonl.
//! A supplied artifact reference is compared before accepting a result.

#![cfg_attr(test, allow(clippy::disallowed_methods, reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"))]

mod bar;
mod challenge;
mod development;
mod draft;
mod engine;
mod logits;
mod machine;
mod memory;
mod rest;
mod routes;
mod selection;
mod steps;
mod time;
mod tuning;

use clap::{Args, Parser, Subcommand};
use engine::EngineOptions;
use magnitude_engine::options::ModelMethod;
use magnitude_executor::STANDARD_TUNING_BUDGET;
use magnitude_harness::{
    Inputs, RunArgs, artifacts, digest, host, render, run_render, template,
};
use render::Renderer;
use serde_json::{Map, Value, json};
use std::cell::Cell;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "magnitude-harness",
    about = "Run benchmark templates through the engine in process"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compare two admitted realizations of the same stateless entry.
    Challenge(challenge::Options),
    /// Preparation worker over standard streams.
    #[command(hide = true, name = engine::WORKER_COMMAND)]
    Worker,
    /// Render every template's lanes, sized to its context, to the exact
    /// tokens the engine serves.
    Render {
        #[command(flatten)]
        run: RunArgs,
    },
    /// Prefill and decode throughput.
    Time {
        #[command(flatten)]
        run: RunArgs,
        #[command(flatten)]
        engine: EngineArgs,
        /// Time one plain resident shape on an explicit device with private
        /// feasible programs. Synchronized steps only. No tuning, optimized
        /// performance claim, serving authority or numerical qualification.
        #[arg(long, conflicts_with_all = [
            "cache_dir", "tuning_budget", "fresh_tuning", "tuning_record", "tuning_replay",
            "tuning_defaults", "tuning_select", "weight_cap", "device_room",
            "resident_decode", "untimed", "record_routes",
        ])]
        feasible_experiment: bool,
        /// Sequences prefilled or decoded together: lanes 0 … C − 1 of each
        /// template.
        #[arg(long, value_delimiter = ',', default_value = "1,4",
            default_value_if("feasible_experiment", "true", "1"), value_parser = positive)]
        concurrency: Vec<usize>,
        /// Decode steps before measuring.
        #[arg(long, default_value_t = 16)]
        warm: usize,
        /// Measured decode steps, at least two.
        #[arg(long, default_value_t = 32, value_parser = at_least_two)]
        steps: usize,
        /// Decode prefix steps replayed launch by launch after timing.
        /// Counts beyond the window repeat from the prompt. At least one is
        /// required for timed cells. Zero is reserved for untimed counts.
        #[arg(long, default_value_t = 3)]
        attribution_steps: usize,
        /// Request a separate per-launch prefill sample. Always enabled
        /// with decode attribution, including feasible experiments.
        #[arg(long)]
        prefill_attribution: bool,
        /// Prefill samples, the first of them cold and at least one warm.
        #[arg(long, default_value_t = 4, value_parser = at_least_two)]
        prefill_samples: usize,
        /// Queue each decode step's successor before it completes, as served.
        /// Defaults to on for standard timing and off for feasible experiments.
        #[arg(long, value_parser = on_off, action = clap::ArgAction::Set)]
        lookahead: Option<bool>,
        /// A resident load's `time` result on this host, whose decode at each
        /// context and concurrency is the resident step a streamed load's
        /// decode is priced on (`assessment::cost`).
        #[arg(long)]
        resident_decode: Option<PathBuf>,
        /// The run counts rather than times (a routing trace): no overlap
        /// efficiency is measured, the one timing a resident load adds.
        #[arg(long)]
        untimed: bool,
        /// The decode cells of each context and concurrency, in order, in
        /// the one loaded process: `plain`, or `two-row` (each pass an exact
        /// row and a front row a token ahead of it, every token its exact
        /// row's; concurrency 1).
        #[arg(long, value_delimiter = ',', default_value = "plain")]
        decode_modes: Vec<time::DecodeMode>,
        /// Record each decode cell's routes into the run directory's
        /// `routes/`: every step's choices and selection key of every expert
        /// at each streamed layer, its front rows' verdicts and the tokens (a
        /// diagnostic of a streamed load's one-sequence decode).
        #[arg(long)]
        record_routes: bool,
    },
    /// One load's host memory against its charge, in a worker process
    /// (`memory`).
    Memory {
        /// A unified-memory backend: metal or cpu.
        #[arg(long)]
        device: String,
        /// Load at this context; the model's declared one by default, and
        /// a decoded template's context and decode tokens under --template.
        #[arg(long, conflicts_with = "template")]
        context: Option<usize>,
        /// A ceiling on every weight byte the load holds.
        #[arg(long, value_name = "BYTES")]
        weight_cap: Option<u64>,
        /// Decode lane 0 of this template file once loaded, rendered at its
        /// context; the load's context is that and the decode's tokens.
        #[arg(long, value_name = "FILE", requires = "decode_tokens")]
        template: Option<PathBuf>,
        /// Tokens the decode generates; under --pressure, the tokens before
        /// pressing (a quarter), under the held pressure (half) and after
        /// it (a quarter), the decode sized to fit them.
        #[arg(long, requires = "template")]
        decode_tokens: Option<usize>,
        /// Decode from the lane's first N tokens: a pressured decode's
        /// prompt, as it printed it (`decode_prompt_tokens`), for the same
        /// decode resident.
        #[arg(long, value_name = "N", requires = "template", conflicts_with = "pressure_store")]
        decode_prompt_tokens: Option<usize>,
        /// Another process takes what this physical store gives the load,
        /// past the guarantee its ledger keeps free there, over a window of
        /// the decode; device resolves every allocation placement.
        #[arg(long, requires = "template")]
        pressure_store: Option<memory::PressureStore>,
        /// The pressure starts once the request is admitted, so its prompt's
        /// groups run under it.
        #[arg(long, requires = "pressure_store")]
        pressure_prompt: bool,
        /// Keep the loaded worker until standard input closes.
        #[arg(long)]
        hold: bool,
        /// The kernel cache the load prepares from and keeps its
        /// measurements in, as a served load's: its executor's costs price
        /// the expert bank's growth.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Explicitly approved complete numerical computations (JSON).
        #[arg(long, value_name = "FILE")]
        numerical_profile: Option<PathBuf>,
        /// The target model file(s), in shard order.
        #[arg(required = true)]
        target: Vec<PathBuf>,
    },
    /// Another process's memory: what `memory --pressure-store` starts
    /// beside a load to take what its store gives past its guarantee.
    #[command(hide = true)]
    Occupy {
        #[arg(long)]
        device: String,
        #[arg(long)]
        pressure_store: memory::PressureStore,
    },
    /// Next-token distributions at every scored position.
    Logits {
        #[command(flatten)]
        run: RunArgs,
        #[command(flatten)]
        engine: EngineArgs,
        /// Uncached numerical evidence only, without performance or tuning output.
        #[arg(long, conflicts_with_all = [
            "cache_dir", "tuning_budget", "fresh_tuning", "tuning_record", "tuning_replay",
            "tuning_defaults", "tuning_select", "passes", "weight_cap", "device_room",
        ])]
        numerical_qualification: bool,
        /// Lanes decoded together.
        #[arg(long, default_value_t = 8, value_parser = positive)]
        batch: usize,
        /// Scored rows per teacher-forced forward; above one they run as one
        /// verification forward.
        #[arg(long, default_value_t = 1, value_parser = positive)]
        verify_width: usize,
        /// Passes over the lanes on the one load, each past the first
        /// written beside the first's logits as `logits-<pass>.f32`.
        #[arg(long, default_value_t = 1, value_parser = positive)]
        passes: usize,
        /// Score only WINDOWS runs of STEPS predicting positions per lane,
        /// spread evenly over its scored spans, the tokens between them
        /// prefilled.
        #[arg(long, value_name = "WINDOWS,STEPS", value_parser = sample)]
        sample: Option<logits::Sample>,
    },
    /// Prewarm compiler-selected programs without serving requests.
    Prepare {
        #[command(flatten)]
        run: RunArgs,
        #[command(flatten)]
        engine: EngineArgs,
        /// Fail when a selected kernel shows register pressure on this device,
        /// listing each spilling launch.
        #[arg(long)]
        check_default_spills: bool,
    },
    /// The catalog drafter's proposals at anchors in the scored spans.
    Draft {
        #[command(flatten)]
        run: RunArgs,
        #[command(flatten)]
        engine: EngineArgs,
        /// How the load drafts: the catalog's drafter or the package's draft head (auto), or a named method.
        #[arg(long, default_value = "auto", value_parser = parse_method)]
        method: ModelMethod,
        /// Anchors per lane, spread over its scored positions.
        #[arg(long, default_value_t = 8)]
        anchors: usize,
        /// Proposals per draft; the drafter's own width when absent.
        #[arg(long)]
        proposals: Option<u8>,
        /// Time each anchor's draft, verification and a plain decode step
        /// on the device (a diagnostic).
        #[arg(long)]
        attribute: bool,
    },
}

/// The engine's `ModelMethod` of `name`, as the engine names it.
fn parse_method(name: &str) -> Result<ModelMethod, String> {
    ModelMethod::named(name).ok_or_else(|| {
        let names = ModelMethod::ALL.map(ModelMethod::name).join(", ");
        format!("{name}: not a drafting method ({names})")
    })
}

#[derive(Args)]
struct EngineArgs {
    /// The engine's kernel cache (formed kernels and tuning results).
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    /// auto, metal, cuda, vulkan, cpu or an exact device selector.
    #[arg(long, default_value = "auto")]
    device: String,
    /// The target history codec of unrounded history; the engine's serving
    /// default when absent.
    #[arg(long)]
    kv_codec: Option<String>,
    /// Explicitly approved complete numerical computations (JSON).
    #[arg(long, value_name = "FILE")]
    numerical_profile: Option<PathBuf>,
    /// Time budget for optional program preparation.
    #[arg(long, value_name = "SECONDS", default_value_t = Seconds(STANDARD_TUNING_BUDGET), value_parser = positive_seconds)]
    tuning_budget: Seconds,
    /// Request preparation on the first load even if previously completed.
    #[arg(long)]
    fresh_tuning: bool,
    /// A ceiling on every weight byte a load holds, its host tier's among
    /// them: past it, the routed experts stream through an expert bank.
    #[arg(long, value_name = "BYTES", conflicts_with = "device_room")]
    weight_cap: Option<u64>,
    /// A bound on the weights the device holds alone: past it, the routed
    /// experts stream through an expert bank, a discrete GPU's host tier
    /// sized by host memory.
    #[arg(long, value_name = "BYTES")]
    device_room: Option<u64>,
    #[command(flatten)]
    pin: development::PinArgs,
}

impl EngineArgs {
    /// The load's one weight bound, of whichever flag gave it (clap admits
    /// one of them).
    fn weight_bound(&self) -> Option<magnitude_executor::WeightBound> {
        use magnitude_executor::WeightBound;
        self.weight_cap.map(WeightBound::Cap).or(self.device_room.map(WeightBound::Room))
    }
}

fn on_off(value: &str) -> Result<bool, String> {
    match value {
        "on" => Ok(true),
        "off" => Ok(false),
        other => Err(format!("takes on or off, not {other}")),
    }
}

/// A count of at least `least`, refused at parse rather than on the host.
fn count_of_at_least(value: &str, least: usize) -> Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|&count| count >= least)
        .ok_or_else(|| format!("takes a count of at least {least}, not {value}"))
}

fn positive(value: &str) -> Result<usize, String> {
    count_of_at_least(value, 1)
}

fn at_least_two(value: &str) -> Result<usize, String> {
    count_of_at_least(value, 2)
}

/// A positive duration given in seconds.
#[derive(Clone, Copy, Debug)]
struct Seconds(Duration);

impl std::fmt::Display for Seconds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0.as_secs_f64())
    }
}

fn positive_seconds(value: &str) -> Result<Seconds, String> {
    value
        .parse::<f64>()
        .ok()
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .filter(|budget| !budget.is_zero())
        .map(Seconds)
        .ok_or_else(|| format!("takes a positive number of seconds, not {value}"))
}

fn sample(value: &str) -> Result<logits::Sample, String> {
    match value.split_once(',').map(|(windows, steps)| (positive(windows), positive(steps))) {
        Some((Ok(windows), Ok(steps))) => Ok(logits::Sample { windows, steps }),
        _ => Err(format!("takes two positive counts WINDOWS,STEPS, not {value}")),
    }
}

fn main() {
    magnitude_executor::main("magnitude-main", start)
}

fn start() {
    if let Err(error) = run(Cli::parse().command) {
        eprintln!("magnitude-harness: {error}");
        std::process::exit(1);
    }
}

/// The engine options of a run whose tuning trace is in `inputs`' run
/// directory.
fn engine_options(
    engine: &EngineArgs,
    inputs: &Inputs,
) -> Result<EngineOptions, String> {
    let budget = engine.tuning_budget.0;
    let numerical_profile = engine.numerical_profile.as_deref().map(magnitude_executor::NumericalProfile::read).transpose()?;
    Ok(EngineOptions {
        cache_dir: engine.cache_dir.clone(),
        device: engine
            .device
            .parse()
            .map_err(|error| format!("--device: {error}"))?,
        kv_codec: engine
            .kv_codec
            .as_deref()
            .map(str::parse)
            .transpose()
            .map_err(|error| format!("--kv-codec: {error}"))?,
        numerical_profile,
        weight_bound: engine.weight_bound(),
        budget,
        fresh: Cell::new(engine.fresh_tuning),
        tuning_trace: inputs.run.path(tuning::TRACE),
    })
}

/// The measurements every engine run records: its tuning, and the trace
/// it is read from, for any further reading of it.
fn tuned(
    engine: &EngineArgs,
    options: &EngineOptions,
) -> Result<(Map<String, Value>, Map<String, Value>, tuning::Trace), String> {
    let trace = tuning::Trace::read(&options.tuning_trace)?;
    let mut measurements = Map::new();
    engine.pin.check(&trace, &options.tuning_trace.with_file_name("selection.json"))?;
    measurements.insert("tuning".into(), trace.measurement(options.budget.as_secs_f64(), engine.fresh_tuning));
    let mut traces = Map::new();
    traces.insert("tuning".into(), json!(tuning::TRACE));
    Ok((measurements, traces, trace))
}

// The untimed gate records routing counts only. Every timed result has
// both phases, regardless of which CLI launched the harness.
fn attribute_prefill(steps: usize, requested: bool, untimed: bool) -> Result<bool, String> {
    if steps == 0 && !untimed {
        return Err("timed cells require --attribution-steps greater than zero".into());
    }
    Ok(requested || steps > 0)
}

fn run(command: Command) -> Result<(), String> {
    // The memory step's decisions (each growth step offered, each resize
    // finished) print as a run takes them. The memory instrument reads each streamed
    // step's reads from the worker; elsewhere a step's reads are its result's.
    memory::print_events(match command {
        Command::Worker => memory::Scope::Steps,
        _ => memory::Scope::Decisions,
    })?;
    match command {
        Command::Worker => {
            use magnitude_engine::worker::{
                WorkerExit, serve_worker, transport::worker_process_transport,
            };
            let transport = worker_process_transport()
                .map_err(|error| format!("opening worker transport: {error}"))?;
            let served = serve_worker(transport);
            let code = match &served.exit {
                WorkerExit::Prepared | WorkerExit::Unprepared | WorkerExit::Shutdown => 0,
                exit => {
                    eprintln!("magnitude-harness: worker ended: {exit:?}");
                    1
                }
            };
            served.end_process(code)
        }
        Command::Render { run } => run_render(&run),
        Command::Challenge(options) => challenge::run(options),
        Command::Time {
            run,
            engine,
            feasible_experiment,
            concurrency,
            warm,
            steps,
            attribution_steps,
            prefill_attribution,
            prefill_samples,
            lookahead,
            resident_decode,
            untimed,
            decode_modes,
            record_routes,
        } => {
            let prefill_attribution = attribute_prefill(attribution_steps, prefill_attribution, untimed)?;
            let lookahead = lookahead.unwrap_or(!feasible_experiment);
            let (tool, timing) = if feasible_experiment {
                if engine.device == "auto" || concurrency.len() != 1 || decode_modes != [time::DecodeMode::Plain] || lookahead {
                    return Err("--feasible-experiment requires an explicit device, one concurrency, plain decode and --lookahead off".into());
                }
                ("harness.time.step_experiment", engine::Timing::FeasibleExperiment)
            } else {
                ("harness.time", engine::Timing::Standard)
            };
            let inputs = Inputs::read(&run, tool)?;
            let options = engine_options(&engine, &inputs)?;
            let host = host(&inputs.artifacts)?;
            let renderer = Renderer::new(
                &host,
                &inputs.artifacts.artifacts.model,
                &inputs.request_options,
            );
            let timed = time::run(
                &inputs.artifacts.artifacts,
                &inputs.templates,
                &renderer,
                &options,
                &time::TimeOptions {
                    timing,
                    concurrency,
                    warm,
                    steps,
                    attribution_steps,
                    prefill_attribution,
                    prefill_samples,
                    lookahead,
                    resident_decode,
                    untimed,
                    modes: decode_modes,
                    routes: record_routes.then(|| inputs.run.path("routes")),
                },
            )?;
            let digest = inputs.write_rendered(&timed.rendered)?;
            if let Some(plan) = timed.experiment_plan {
                let experiment = json!({
                    "objective": "feasible_step_experiment",
                    "plan": plan,
                    "load": timed.load,
                    "cells": timed.speed,
                });
                return inputs.finish(
                    digest, Some(timed.devices),
                    Map::from_iter([("experiment".into(), experiment)]), Map::new(),
                );
            }
            let (mut measurements, traces, _) = tuned(&engine, &options)?;
            measurements.insert("speed".into(), Value::from(timed.speed));
            measurements.insert("load".into(), timed.load);
            inputs.finish(digest, Some(timed.devices), measurements, traces)
        }
        Command::Prepare {
            run,
            engine,
            check_default_spills,
        } => {
            let inputs = Inputs::read(&run, "harness.prepare")?;
            let rendered = inputs.render()?;
            // The load would serve the longest template.
            let context = inputs
                .templates
                .iter()
                .map(|file| file.context)
                .max()
                .expect("a run reads at least one template");
            let digest = inputs.write_rendered(&rendered)?;
            let options = engine_options(&engine, &inputs)?;
            let load = engine::Load {
                method: magnitude_engine::options::ModelMethod::Plain,
                proposals: None,
                context_tokens: context,
                sequences: std::num::NonZeroUsize::MIN,
                decode_rows: 1,
                exported_logits_rows: 0,
                lookahead: true,
                record_routes: false,
            };
            // The check reads the device's register limits, which Vulkan's
            // probes establish.
            if check_default_spills {
                engine::probe(&inputs.artifacts.artifacts, &options, &load)?;
            }
            engine::prepare(&inputs.artifacts.artifacts, &options, &load)?;
            let (measurements, traces, trace) = tuned(&engine, &options)?;
            inputs.finish(digest, None, measurements, traces)?;
            if check_default_spills {
                let spills = trace.default_spills()?;
                if !spills.is_empty() {
                    return Err(format!("compiler-selected launches at risk of spilling:\n{}", spills.join("\n")));
                }
            }
            Ok(())
        }
        Command::Logits {
            run,
            engine,
            batch,
            verify_width,
            passes,
            sample,
            numerical_qualification,
        } => {
            let tool = if numerical_qualification { "harness.logits.numerical_qualification" } else { "harness.logits" };
            let inputs = Inputs::read(&run, tool)?;
            let rendered = inputs.render()?;
            let digest = inputs.write_rendered(&rendered)?;
            let options = engine_options(&engine, &inputs)?;
            let device = logits::run(
                &inputs.artifacts.artifacts,
                &options,
                &logits::LogitsOptions {
                    numerical_qualification,
                    batch,
                    verify_width,
                    passes,
                    sample,
                },
                &rendered,
                &digest,
                &inputs.run.path("logits"),
            )?;
            if numerical_qualification {
                let mut traces = Map::new();
                traces.insert("numerical_qualification".into(), json!("logits.json"));
                return inputs.finish(digest, Some(vec![device]), Map::new(), traces);
            }
            let (measurements, traces, _) = tuned(&engine, &options)?;
            inputs.finish(digest, Some(vec![device]), measurements, traces)
        }
        Command::Memory {
            device,
            context,
            weight_cap,
            template,
            decode_tokens,
            decode_prompt_tokens,
            pressure_prompt,
            pressure_store,
            hold,
            cache_dir,
            numerical_profile,
            target,
        } => memory::load(memory::Load {
            backend: memory::backend(&device)?,
            target,
            kernel_cache: cache_dir,
            numerical_profile: numerical_profile.as_deref().map(magnitude_executor::NumericalProfile::read).transpose()?,
            context_tokens: context,
            weight_cap,
            decode: template.zip(decode_tokens).map(|(template, tokens)| memory::Decode {
                template,
                tokens,
                prompt_tokens: decode_prompt_tokens,
            }),
            pressure: pressure_store.map(|store| memory::Pressing { store, from_prompt: pressure_prompt }),
            hold,
        }),
        Command::Occupy { device, pressure_store } => memory::occupy(memory::backend(&device)?, pressure_store),
        Command::Draft {
            run,
            engine,
            method,
            anchors,
            proposals,
            attribute,
        } => {
            let inputs = Inputs::read(&run, "harness.draft")?;
            let rendered = inputs.render()?;
            let digest = inputs.write_rendered(&rendered)?;
            let options = engine_options(&engine, &inputs)?;
            let (drafting, device) = draft::run(
                &inputs.artifacts.artifacts,
                &options,
                &draft::DraftOptions {
                    method,
                    anchors,
                    proposals,
                    attribute,
                },
                &rendered,
                &inputs.run.path("draft.jsonl"),
            )?;
            let (mut measurements, traces, _) = tuned(&engine, &options)?;
            measurements.insert("drafting".into(), drafting);
            inputs.finish(digest, Some(vec![device]), measurements, traces)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timed_cells_require_launch_attribution() {
        for flags in [&[][..], &["--feasible-experiment", "--device", "cuda"]] {
            let command = Cli::try_parse_from(["harness", "time", "--artifacts", "a",
                "--template", "t", "--output", "o"].into_iter().chain(flags.iter().copied()))
                .unwrap().command;
            let Command::Time { attribution_steps, prefill_attribution, untimed, .. } = command else {
                unreachable!()
            };
            assert_eq!(attribution_steps, 3);
            assert!(attribute_prefill(attribution_steps, prefill_attribution, untimed).unwrap());
            assert!(attribute_prefill(0, true, untimed).is_err());
        }
        assert!(!attribute_prefill(0, false, true).unwrap());
    }

    #[test]
    fn feasible_experiment_is_disjoint_from_serving_and_qualification() {
        let parse = |command, extra: &[&str]| {
            Cli::try_parse_from(["harness", command, "--artifacts", "a", "--template", "t",
                "--output", "o", "--feasible-experiment", "--device", "cuda",
                "--concurrency", "1"].into_iter().chain(extra.iter().copied()))
        };
        parse("time", &["--lookahead", "off"]).unwrap();
        for flags in [
            &["--untimed"][..], &["--cache-dir", "d"], &["--resident-decode", "r"],
            &["--weight-cap", "300"], &["--tuning-defaults"], &["--tuning-record", "f"],
            &["--numerical-qualification"], &["--record-routes"],
        ] {
            assert!(parse("time", flags).is_err(), "{flags:?}");
        }
        assert!(parse("logits", &[]).is_err());
    }

    /// One `time` invocation alternates its decode cells' modes in the
    /// order given, in one loaded process.
    #[test]
    fn a_time_run_takes_its_decode_modes_in_order() {
        let parsed = |modes: &[&str]| {
            let arguments = ["magnitude-harness", "time", "--artifacts", "a.json", "--template", "f.json", "--output", "out"];
            match Cli::try_parse_from(arguments.iter().chain(modes)).expect("the arguments parse").command {
                Command::Time { decode_modes, .. } => decode_modes,
                _ => unreachable!("a time command"),
            }
        };
        use time::DecodeMode::{Plain, TwoRow};
        assert_eq!(parsed(&[]), [Plain]);
        assert_eq!(parsed(&["--decode-modes", "plain,two-row,two-row,plain"]), [Plain, TwoRow, TwoRow, Plain]);
        assert!(Cli::try_parse_from(["magnitude-harness", "time", "--artifacts", "a", "--template", "f", "--output", "o", "--decode-modes", "three-row"]).is_err());
    }
}

#[cfg(test)]
mod qualification_tests {
    use super::*;

    #[test]
    fn numerical_qualification_only_accepts_untuned_logits() {
        let parse = |command, extra: &[&str]| {
            Cli::try_parse_from(["harness", command, "--artifacts", "a", "--template", "t",
                "--output", "o", "--numerical-qualification"].into_iter().chain(extra.iter().copied()))
        };
        parse("logits", &["--verify-width", "2", "--batch", "1"]).unwrap();
        parse("logits", &["--residual-prefix", "1"]).unwrap();
        assert!(parse("logits", &["--residual-prefix", "0"]).is_err());
        assert!(parse("logits", &["--residual-prefix", "1", "--verify-width", "2"]).is_err());
        for args in [
            &["--cache-dir", "cache"][..], &["--tuning-budget", "1"], &["--fresh-tuning"],
            &["--tuning-select", "trace"], &["--tuning-defaults"], &["--tuning-record", "out"],
            &["--tuning-replay", "in"], &["--passes", "2"], &["--weight-cap", "128"],
        ] {
            assert!(parse("logits", args).is_err(), "{args:?}");
        }
        assert!(parse("time", &[]).is_err());
    }
}
