//! Placement parity with the resident-only planner this one replaced: every
//! served catalog target, on every executor of every recorded machine, at
//! the standard service's limits and at the KL harness's, each at one
//! conversation (the load the resident-only planner charged), is placed
//! whole (and fits) wherever the resident-only planner's charge fits. And
//! the assessment's closed form over the same plan (`assess_execution_fit`
//! over its floor forms) fits it whole exactly where the load planner
//! places it whole and fitting. Plans only: no device is opened and no
//! payload read.
//!
//! The resident-only planner's charge is ported from its source at
//! `c15abaf8a`, `inference/engine/executor/src/planning/assessment.rs`
//! (cited below as `main:<line>`). Its composition and the terms it held
//! differently are its own exact expressions; every other term is this
//! planner's own derivation of the same quantity for the same load, a
//! resident load of one prompt-group place and one conversation, which the
//! resident-only planner derived the same way. Each such reuse is named
//! where it is made.

use super::catalog::served_targets;
use crate::platform::{DomainRole, GraphPricing, ReleaseRate};
use crate::{
    AssessmentFit, AssessmentFitVerdict, AssessmentMemoryCharge, AttestedPrograms, ComponentSelection, ExecutionPath,
    ExecutionPlanDraft, ExecutionPlanner, MemoryBudget, Placed, PlannedMethod, ResourceLimits,
};
use magnitude_family_contracts::ModelDefinition;
use magnitude_state::KvCodec;
use seismic::fixtures::recorded;
use seismic::{BackendName, DeviceTopology, Executor, Status};
use std::num::NonZeroUsize;

/// The service's KV codec (`ModelPolicy::default`), on both sides.
const CODEC: KvCodec = KvCodec::AffineK8V4;

/// The KL harness's fixtures decoded together and scored rows per forward
/// (`harness logits`, `--batch 8 --verify-width 1`).
const KL_BATCH: usize = 8;
const KL_VERIFY: usize = 1;

/// Contexts the KL harness is measured at (`mrig kl --context`).
const KL_CONTEXTS: [u64; 2] = [4096, 16_384];

/// The smallest context a model is served at (`SERVED_CONTEXT_FLOOR`).
const SERVED_FLOOR: u64 = 32_768;

/// One workload a row plans: its label, its context, and its limits.
#[derive(Clone, Copy)]
struct Workload {
    label: &'static str,
    context: u64,
    limits: ResourceLimits,
}

/// The standard service's limits (`standard_service_limits`: 512 prefill
/// tokens, 32 decode tokens, one conversation) as the engine resolves them
/// (`planning::resource_limits`): lookahead where the backend is not the
/// CPU's and the entry gathers no per-layer inputs (`ModelPolicy::resolve`).
fn service(backend: BackendName, definition: &ModelDefinition) -> ResourceLimits {
    ResourceLimits {
        max_launch_rows: 512,
        max_prefill_rows: 512,
        max_launch_slots: 512,
        max_selected_rows: 32,
        max_drafting_slots: 32,
        exported_logits_rows: 0,
        max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
        max_image_cells: 0,
        lookahead: backend != BackendName::Cpu && definition.decoder.entry.per_layer.is_none(),
        chain_capacity: NonZeroUsize::MIN,
        conversations: NonZeroUsize::MIN,
    }
}

/// The KL harness's load (`harness::logits::run`): 512 prefill rows,
/// `batch × verify` decode rows, logits exported for the larger of those and
/// 512, no lookahead, `batch` sequences.
fn kl(conversations: usize) -> ResourceLimits {
    let rows = KL_BATCH * KL_VERIFY;
    ResourceLimits {
        max_launch_rows: 512,
        max_prefill_rows: 512,
        max_launch_slots: 512,
        max_selected_rows: rows,
        max_drafting_slots: rows,
        exported_logits_rows: rows.max(512),
        max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
        max_image_cells: 0,
        lookahead: false,
        chain_capacity: NonZeroUsize::MIN,
        conversations: NonZeroUsize::new(conversations).unwrap(),
    }
}

/// The workloads of `definition` on `backend`: the service at its largest
/// served tier (its declared context) and at the served floor below it, and
/// the KL harness at each of its contexts within the declared one (a
/// fixture of `context` tokens loads `context + verify`).
fn workloads(backend: BackendName, definition: &ModelDefinition) -> Vec<Workload> {
    let declared = definition.decoder.context_limit;
    let mut workloads = vec![Workload { label: "service", context: declared, limits: service(backend, definition) }];
    if declared > SERVED_FLOOR {
        workloads.push(Workload { label: "service", context: SERVED_FLOOR, limits: service(backend, definition) });
    }
    for context in KL_CONTEXTS.map(|context| context + KL_VERIFY as u64) {
        if context <= declared {
            workloads.push(Workload { label: "kl", context, limits: kl(KL_BATCH) });
        }
    }
    workloads
}

/// What the RTX 3090's graphs hold as each backend measured them, as the
/// engine's recorded setups price them (`tests/recorded`); every other
/// recorded device is priced at its backend's bound, as an unmeasured load
/// is (`platform::graph_pricing`). A macOS host builds no Vulkan backend, so
/// it knows no Vulkan bound.
fn pricing(machine: &str, backend: BackendName) -> Option<GraphPricing> {
    Some(match (machine, backend) {
        ("rtx3090", BackendName::Cuda) => {
            GraphPricing::Measured(seismic::GraphCost::Pooled { graph: 92_663, launch: 8_102, granule: 2 << 20 })
        }
        ("rtx3090", BackendName::Vulkan) => GraphPricing::Measured(seismic::GraphCost::Chunked { launch: 0, chunk: 256 << 10 }),
        (_, BackendName::Vulkan) if cfg!(target_os = "macos") => return None,
        _ => GraphPricing::Bound(seismic::unmeasured_graph_cost(backend)),
    })
}

/// A recorded machine's reading before any load: stable fit reads no
/// headroom (the engine's recorded setups, `tests/recorded`).
fn unopened(topology: &DeviceTopology) -> Status {
    Status {
        sample: seismic::Sample {
            taken: std::time::SystemTime::now(),
            host: crate::memory::ledger::tests::host_sample(topology.host_ram().capacity().value, 0),
            volumes: Vec::new(),
            executors: topology.executors().iter().map(|executor| executor.id()).collect(),
            grants: Vec::new(),
            memory_limits: seismic::MemoryLimits::default(),
        },
        runtime: Default::default(),
    }
}

/// The resident-only planner's charge of a resident load whose terms this
/// planner charges as `base` (a load of one prompt-group place and one
/// conversation, `main_basis`), on `backend`. Its composition, `main:862`
/// (`AssessmentMemoryTerms::charge`), term by term:
/// - prepared = weights + `AttestedPrograms::DEVICE_BYTES` + graph pools +
///   recorded graphs + the worker's device bytes (`main:719`);
/// - recorded graphs = `seismic::recorded_graph_device_bytes(backend)`, a
///   fixed 192 MiB on CUDA and Vulkan and none elsewhere (`c15abaf8a`
///   `seismic/runtime/src/native/mod.rs:47`, `graph_replays.rs:24`), in
///   device storage, never the census of the graphs a load records;
/// - loading = startup state + the startup import peak (`main:869`), with no
///   loaded-state phase;
/// - serving peak = state + the component import peak (`main:879`);
/// - allocation = prepared + max(serving peak, loading) (`main:882`);
/// - serving = prepared + state;
/// - no prompt group's class, which it had no term for.
///
/// Reused from `base`, as this planner derives them for the same load: the
/// weights (each in the storage it lies in: `main:966` placed all but the
/// shared tables on the device and those in upload storage, which an
/// unbanked load's demand is, asserted), the state at the fit depth and at
/// startup (one conversation, `1 + lookahead` successor banks at one place,
/// as `main:771` counts), the graph pools at one place, the worker's device
/// bytes, the import peaks and every host term (`main:906`).
fn main_charge(base: &AssessmentMemoryCharge, backend: BackendName) -> AssessmentMemoryCharge {
    let demand = base.weight_demand;
    assert_eq!(demand.host, 0, "a resident load holds weights in host storage: {demand:?}");
    let weights = demand.checked_bytes().unwrap();
    let recorded_graph_bytes = match backend {
        BackendName::Cuda | BackendName::Vulkan => 192 << 20,
        BackendName::Metal | BackendName::Cpu => 0,
    };
    let bounds = crate::AssessmentMemoryBounds { recorded_graph_bytes, recorded_graph_upload_bytes: 0, ..base.bounds };
    let prepared = weights
        + AttestedPrograms::DEVICE_BYTES
        + bounds.graph_bytes
        + bounds.recorded_graph_bytes
        + bounds.device_process.bytes().unwrap();
    let loading = base.startup_state_bytes
        + bounds
            .target_upload_peak_bytes
            .max(bounds.head_upload_peak_bytes);
    let serving_peak = base.state_bytes + bounds.component_upload_bytes;
    let phase_b = prepared + serving_peak.max(loading);
    let qualification = bounds.qualification_phase_bytes().unwrap();
    AssessmentMemoryCharge {
        exact_resident_bytes: weights + base.state_bytes,
        bounds,
        serving_bytes: prepared + base.state_bytes,
        phase_b_allocation_bytes: phase_b,
        allocation_bytes: qualification.max(phase_b),
        staging_bytes: bounds
            .target_upload_peak_bytes
            .max(bounds.head_upload_peak_bytes)
            .max(bounds.component_upload_bytes),
        components: None,
        ..base.clone()
    }
}

/// The allocation domain's room and requirement in `fit`, and its verdict.
fn need(fit: &AssessmentFit) -> (u64, u64, bool) {
    let allocation = fit
        .domains
        .iter()
        .find(|domain| domain.role == DomainRole::Allocation)
        .expect("a fit reaches its allocation domain");
    (
        allocation.capacity_bytes,
        allocation.required_bytes,
        matches!(fit.verdict, AssessmentFitVerdict::Fits),
    )
}

/// A charge's terms, as the table prints them, in GB.
fn terms(charge: &AssessmentMemoryCharge, chain: usize, successors: usize) -> String {
    let gb = |bytes: u64| bytes as f64 / 1e9;
    let bounds = &charge.bounds;
    format!(
        "weights {:.2} state {:.2} startup {:.2} succ {successors} pools {:.3}@{chain} recorded {:.3}+{:.3}up \
         process {:.3} import {:.2} component {:.2} allocation {:.2}",
        gb(charge.weight_demand.checked_bytes().unwrap()),
        gb(charge.state_bytes),
        gb(charge.startup_state_bytes),
        gb(bounds.graph_bytes),
        gb(bounds.recorded_graph_bytes - bounds.recorded_graph_upload_bytes),
        gb(bounds.recorded_graph_upload_bytes),
        gb(bounds.device_process.bytes().unwrap()),
        gb(bounds.target_upload_peak_bytes),
        gb(bounds.component_upload_bytes),
        gb(charge.allocation_bytes),
    )
}

/// One row: a target on one executor of one machine under one workload.
struct Row {
    line: String,
    /// Main fits resident and this planner does not place it whole and
    /// fitting.
    regression: bool,
    /// The assessment's verdict of holding it whole differs from this
    /// planner's placement.
    diverged: bool,
    /// The row's planning broke an invariant.
    panicked: bool,
}

fn plan(definition: &ModelDefinition, manifest: &magnitude_artifacts::PackageManifest, device: &crate::platform::SelectedDevice, limits: ResourceLimits) -> Result<ExecutionPlanDraft, String> {
    ExecutionPlanner::prepare(
        device,
        manifest,
        definition,
        ComponentSelection { head: false, vision: false },
        ExecutionPath::Native,
        PlannedMethod::Plain,
        CODEC,
        limits,
    )
    .map_err(|error| error.to_string())
}

#[allow(clippy::too_many_arguments)]
fn row(
    name: &str,
    definition: &ModelDefinition,
    manifest: &magnitude_artifacts::PackageManifest,
    machine: &str,
    topology: &DeviceTopology,
    status: &Status,
    executor: &Executor,
    workload: Workload,
) -> Row {
    let began = std::time::Instant::now();
    let release = ReleaseRate::of_machine(None);
    let backend = executor.backend();
    let head = format!("{name} | {machine}:{} | {}@{}", backend.as_str(), workload.label, workload.context);
    let failed = |stage: &str, error: String| Row { line: format!("{head} | {stage} fails: {error}"), regression: false, diverged: false, panicked: false };
    let mut definition = definition.clone();
    definition.decoder.context_limit = workload.context;
    let Some(pricing) = pricing(machine, backend) else {
        return failed("pricing", "this host knows no Vulkan graph bound".to_owned());
    };
    let device = crate::platform::selected(topology, status, &release, executor.clone(), pricing);
    let budget = match MemoryBudget::stable(topology, executor, status) {
        Ok(budget) => budget,
        Err(error) => return failed("budget", error.to_string()),
    };
    // Both planners are compared at one load: this workload at one
    // conversation (`main` charged one, whatever the harness decoded).
    let limits = ResourceLimits { conversations: NonZeroUsize::MIN, ..workload.limits };
    let main_basis = match plan(&definition, manifest, &device, limits) {
        Ok(draft) => draft,
        Err(error) => return failed("planning", error),
    };
    let main = match crate::assessment::execution_memory_charge(&definition, &main_basis) {
        Ok(base) => main_charge(&base, backend),
        Err(error) => return failed("charging", format!("{error:?}")),
    };
    let (main_room, main_need, main_fits) = match main.assess_fit(topology, executor, status) {
        Ok(fit) => need(&fit),
        Err(error) => return failed("main's fit", error),
    };
    // This planner's placement of the same load, as `plan_banked` places it.
    let draft = match plan(&definition, manifest, &device, limits) {
        Ok(draft) => draft,
        Err(error) => return failed("planning", error),
    };
    let whole = match draft.held_whole(&definition) {
        Ok(whole) => whole,
        Err(error) => return failed("holding whole", error.to_string()),
    };
    let whole_charge = match crate::assessment::execution_memory_charge(&definition, &whole) {
        Ok(charge) => charge,
        Err(error) => return failed("charging whole", format!("{error:?}")),
    };
    let (_, whole_need, whole_fits) = match budget.fit(topology, executor, &whole_charge) {
        Ok(fit) => need(&fit),
        Err(error) => return failed("whole's fit", error.to_string()),
    };
    // The assessment's closed form over the same plan: whole where it fits
    // a whole form at its floor of places.
    let assessing = std::time::Instant::now();
    let assessed = match assessed(&definition, &draft, pricing, topology, status) {
        Ok(assessed) => assessed,
        Err(error) => return failed("assessment", error),
    };
    let assessment_ms = assessing.elapsed().as_secs_f64() * 1e3;
    let verdict = match draft.placed::<AssessmentMemoryCharge>(&definition, None, &crate::assessment::Priced::Unavailable("parity places from memory alone".into()), &budget) {
        Ok(Placed::Whole(placed)) => {
            let fits = match budget.fit(topology, executor, placed.charge()) {
                Ok(fit) => need(&fit).2,
                Err(error) => return failed("placed fit", error.to_string()),
            };
            let form = if placed.draft().load().expert_bank().is_some() { "whole bank" } else { "resident" };
            (format!("{form}, {}", if fits { "fits" } else { "short" }), fits)
        }
        Ok(Placed::Short(_)) => ("streams".to_owned(), false),
        Err(error) => (format!("refused: {error}"), false),
    };
    let gb = |bytes: u64| bytes as f64 / 1e9;
    let whole_limits = whole.policy().limits();
    let line = format!(
        "{head} | room {:.2} | main {:.2} {} | ours whole {:.2} {} | placed {} | assessed {} | assessment {assessment_ms:.1} ms of {:.1} ms | main: {} | ours: {}",
        gb(main_room),
        gb(main_need),
        if main_fits { "fits" } else { "short" },
        gb(whole_need),
        if whole_fits { "fits" } else { "short" },
        verdict.0,
        assessed.0,
        began.elapsed().as_secs_f64() * 1e3,
        terms(&main, 1, 1 + usize::from(limits.lookahead)),
        terms(&whole_charge, whole_limits.chain_capacity.get(), whole_limits.target_successor_banks()),
    );
    Row { line, regression: main_fits && !verdict.1, diverged: assessed.1 != verdict.1, panicked: false }
}

/// The assessment's verdict of `draft` (`assess_execution_fit` over its
/// floor forms) and whether it fits it whole.
fn assessed(
    definition: &ModelDefinition,
    draft: &ExecutionPlanDraft,
    pricing: GraphPricing,
    topology: &DeviceTopology,
    status: &Status,
) -> Result<(String, bool), String> {
    let forms = draft
        .floor_forms(definition, None, |draft| {
            super::StructuralCharge::of(definition, draft).map(|charge| (charge, ())).map_err(|error| crate::PlanError::ResourcePlanning(format!("{error:?}")))
        })
        .map_err(|error| error.to_string())?;
    let prepared = super::prepare_execution_assessment(definition.clone(), forms).map_err(|error| format!("{error:?}"))?;
    Ok(match super::assess_execution_fit(definition, &prepared, pricing, topology, status).map_err(|error| format!("{error:?}"))? {
        super::ExecutionAssessment::Fits(fit) => match fit.bank.as_ref().is_none_or(|bank| bank.whole()) {
            true => ("whole, fits".to_owned(), true),
            false => (format!("streams {} slots", fit.bank.as_ref().map_or(0, |bank| bank.slots)), false),
        },
        super::ExecutionAssessment::DoesNotFit(_) => ("short".to_owned(), false),
    })
}

/// The chain a served target's load is placed whole on, of `context` on
/// `machine`'s `backend` at the service's limits; none where it is not
/// placed whole.
fn placed_chain(target: &(String, ModelDefinition, magnitude_artifacts::PackageManifest), machine: &str, topology: &DeviceTopology, backend: BackendName, context: u64) -> Option<usize> {
    let executor = topology.executors().iter().find(|executor| executor.backend() == backend).unwrap();
    let status = unopened(topology);
    let release = ReleaseRate::of_machine(None);
    let device = crate::platform::selected(topology, &status, &release, executor.clone(), pricing(machine, backend).unwrap());
    let mut definition = target.1.clone();
    definition.decoder.context_limit = context;
    match plan(&definition, &target.2, &device, service(backend, &definition)).unwrap().placed::<AssessmentMemoryCharge>(&definition, None, &crate::assessment::Priced::Unavailable("parity places from memory alone".into()), &MemoryBudget::of_selected_stable(&device).unwrap()).unwrap() {
        Placed::Whole(placed) => Some(
            placed
                .draft()
                .load()
                .expert_bank()
                .map_or_else(|| placed.draft().policy().limits().chain_capacity.get(), |bank| bank.pass.get()),
        ),
        Placed::Short(_) => None,
    }
}

/// LFM2.5 8B-A1B q4 (a pinned artifact outside the catalog) on the A10-8Q's CUDA, graphs at CUDA's unmeasured
/// bound, at the service's limits. At its declared 128,000 tokens main's
/// charge fits (a chain of one launch), while every expert held whole at a
/// whole-context prompt's chain of 250 launches is short of the room: the
/// load is placed whole on the longest shorter chain the room holds. At the
/// served floor of 32,768 it fits on its whole-context chain of 64 launches,
/// which it keeps.
#[test]
fn lfm2_5_8b_on_an_a10_8q_is_placed_whole_on_the_longest_chain_its_room_holds() {
    let target = super::catalog::artifact_target("lfm2.5-8b-a1b-q4");
    let topology = recorded::a10_8q();
    let status = unopened(&topology);
    let executor = topology.executors().iter().find(|executor| executor.backend() == BackendName::Cuda).unwrap();
    // At 128,000 and 32,768 on a10_8q (6.60 GB room vs 7.37 GB resident),
    // the load is placed whole via its expert bank (1-PassSet `bank.pass = 1`).
    for (context, chain) in [(128_000, None), (SERVED_FLOOR, Some(1))] {
        let workload = Workload { label: "service", context, limits: service(BackendName::Cuda, &target.1) };
        let row = row(&target.0, &target.1, &target.2, "a10_8q", &topology, &status, executor, workload);
        assert!(!row.regression && !row.panicked, "{}", row.line);
        let placed = placed_chain(&target, "a10_8q", &topology, BackendName::Cuda, context).expect("placed whole");
        match chain {
            Some(chain) => assert_eq!(placed, chain, "at {context} the load keeps its whole-context chain: {}", row.line),
            None => assert!(placed < 250, "at {context} the load runs a shorter chain than a whole-context prompt's: {}", row.line),
        }
    }
}

/// Every served catalog target is placed whole, fitting, on every recorded
/// machine's every executor of `backend` under every workload where the
/// resident-only planner's charge of it fits; the table of both charges,
/// term by term, is printed for every row.
fn every_target_is_placed_whole_wherever_the_resident_planner_fits_it(backend: BackendName) {
    let machines: [(&str, DeviceTopology); 9] = [
        ("m4_pro", recorded::m4_pro()),
        ("m4_pro_without_unified_memory", recorded::m4_pro_without_unified_memory()),
        ("rtx3090", recorded::rtx3090()),
        ("gb10", recorded::gb10()),
        ("strix_halo_linux", recorded::strix_halo_linux()),
        ("strix_halo_windows", recorded::strix_halo_windows()),
        ("lunar_lake", recorded::lunar_lake()),
        ("ryzen_igpu_and_rtx4070", recorded::ryzen_igpu_and_rtx4070()),
        ("a10_8q", recorded::a10_8q()),
    ];
    let targets = served_targets();
    let jobs = targets
        .iter()
        .flat_map(|target| machines.iter().map(move |machine| (target, machine)))
        .collect::<Vec<_>>();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = seismic::threads::quota().get();
    let mut rows: Vec<Row> = std::thread::scope(|scope| {
        let workers = (0..threads)
            .map(|_| {
                seismic::threads::spawn_scoped(scope, "parity-rows", || {
                    let mut rows = Vec::new();
                    while let Some(&(target, machine)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                        let (name, definition, manifest) = (&target.0, &target.1, &target.2);
                        let (machine, topology) = (machine.0, &machine.1);
                        let status = unopened(topology);
                        for executor in topology.executors().iter().filter(|executor| executor.backend() == backend) {
                            for workload in workloads(backend, definition) {
                                // A row that panics is reported as its own failure, so
                                // the rest of the sweep still prints.
                                let computed = seismic::threads::recoverable(|| {
                                    row(name, definition, manifest, machine, topology, &status, executor, workload)
                                })
                                .unwrap_or_else(|panic| Row {
                                    line: format!(
                                        "{name} | {machine}:{} | {}@{} | panics: {}",
                                        executor.backend().as_str(),
                                        workload.label,
                                        workload.context,
                                        panic.message()
                                    ),
                                    regression: false,
                                    diverged: false,
                                    panicked: true,
                                });
                                // Each row as it is computed, so a partial sweep still
                                // yields its rows.
                                println!(
                                    "{}{}{}",
                                    if computed.regression { "REGRESSION " } else { "" },
                                    if computed.diverged { "DIVERGED " } else { "" },
                                    computed.line
                                );
                                rows.push(computed);
                            }
                        }
                    }
                    rows
                }).expect("invariant violated: the host starts a thread")
            })
            .collect::<Vec<_>>();
        workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect::<Vec<_>>()
    });
    rows.sort_by(|a, b| a.line.cmp(&b.line));
    let panicked = rows.iter().filter(|row| row.panicked).map(|row| row.line.as_str()).collect::<Vec<_>>();
    let regressions = rows.iter().filter(|row| row.regression).map(|row| row.line.as_str()).collect::<Vec<_>>();
    let diverged = rows.iter().filter(|row| row.diverged).map(|row| row.line.as_str()).collect::<Vec<_>>();
    assert!(
        panicked.is_empty() && regressions.is_empty() && diverged.is_empty(),
        "of {} rows, {} broke an invariant, {} fit the resident-only planner and are not placed whole and fitting, and {} are assessed whole where they are not placed whole and fitting or the reverse:\n{}\n{}\n{}",
        rows.len(),
        panicked.len(),
        regressions.len(),
        diverged.len(),
        panicked.join("\n"),
        regressions.join("\n"),
        diverged.join("\n")
    );
}

#[test]
fn every_target_is_placed_whole_wherever_the_resident_planner_fits_it_on_cpu() {
    every_target_is_placed_whole_wherever_the_resident_planner_fits_it(BackendName::Cpu);
}

#[test]
fn every_target_is_placed_whole_wherever_the_resident_planner_fits_it_on_metal() {
    every_target_is_placed_whole_wherever_the_resident_planner_fits_it(BackendName::Metal);
}

#[test]
fn every_target_is_placed_whole_wherever_the_resident_planner_fits_it_on_cuda() {
    every_target_is_placed_whole_wherever_the_resident_planner_fits_it(BackendName::Cuda);
}

#[test]
fn every_target_is_placed_whole_wherever_the_resident_planner_fits_it_on_vulkan() {
    every_target_is_placed_whole_wherever_the_resident_planner_fits_it(BackendName::Vulkan);
}

/// LFM2.5 8B-A1B q4 on the discrete Metal fixture (an Intel Mac's AMD GPU: its own memory under the
/// recommended working set, host-mapped storage in host RAM), at the service's limits: planned and placed
/// without breaking an invariant, whole and fitting wherever the resident-only planner's charge fits,
/// and assessed as the load planner places it. One row of the Metal sweep, for the one fixture whose
/// placement is split between two memories.
#[test]
fn lfm2_5_8b_on_a_discrete_metal_gpu_is_placed_as_the_resident_planner_fits_it() {
    let target = super::catalog::artifact_target("lfm2.5-8b-a1b-q4");
    let topology = recorded::m4_pro_without_unified_memory();
    let status = unopened(&topology);
    let executor = topology.executors().iter().find(|executor| executor.backend() == BackendName::Metal).unwrap();
    let workload = Workload { label: "service", context: SERVED_FLOOR, limits: service(BackendName::Metal, &target.1) };
    let row = row(&target.0, &target.1, &target.2, "m4_pro_without_unified_memory", &topology, &status, executor, workload);
    println!("{}", row.line);
    assert!(!row.regression && !row.panicked && !row.diverged, "{}", row.line);
}

/// Qwen3.6 35B-A3B q4 with its catalog draft at 4,096 tokens, on the
/// recorded M4 Pro's Metal and RTX 3090's CUDA at the service's limits, is
/// placed as its assessment places it: its drafted plan's charge certifies
/// the target's family and the family of the target alone, whose block
/// shapes the draft's taps leave as a tapped block's untapped shape.
#[test]
fn qwen3_6_with_its_draft_is_placed_on_an_m4_pro_and_an_rtx3090() {
    use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest};
    use magnitude_family_contracts::ModelFamily;
    use magnitude_family_qwen35::Qwen35Family;
    let target = "qwen3.6-35b-a3b:gguf:q4";
    let draft = super::catalog::catalog_draft(target);
    let (target_directory, draft_directory) =
        (magnitude_family_common::headers::target(target), super::catalog::synthetic_separate_draft_directory(draft));
    let identity = PackageIdentity { target: ArtifactIdentity([7; 32]), projector: None };
    let component = |file: &str, directory: &magnitude_artifacts::gguf::Directory, identity| ComponentManifest {
        files: vec![ComponentFile { path: file.into(), size: directory.tensors.iter().map(|tensor| tensor.nbytes).sum() }],
        identity,
        tensors: directory.tensors.clone(),
    };
    let declared = Qwen35Family.inspect(&target_directory, None, identity).unwrap();
    let bound = magnitude_family_dflash::inspect(&draft_directory, &declared, &|layer| Qwen35Family.layer_entry(&declared, layer)).unwrap();
    let proposals = crate::draft_proposals(&bound);
    let mut definition = ModelDefinition { head: None, draft: Some(bound), ..declared };
    definition.decoder.context_limit = 4096;
    let manifest = PackageManifest {
        identity,
        target: component(target, &target_directory, identity.target),
        projector: None,
        draft: Some(component(&draft.to_string(), &draft_directory, ArtifactIdentity([9; 32]))),
    };
    let method = PlannedMethod::DFlash { proposals, widths: crate::DraftWidths::Adaptive };
    for (machine, topology, backend) in [("m4_pro", recorded::m4_pro(), BackendName::Metal), ("rtx3090", recorded::rtx3090(), BackendName::Cuda)] {
        let status = unopened(&topology);
        let executor = topology.executors().iter().find(|executor| executor.backend() == backend).unwrap();
        let release = ReleaseRate::of_machine(None);
        let device = crate::platform::selected(&topology, &status, &release, executor.clone(), pricing(machine, backend).unwrap());
        let draft = ExecutionPlanner::prepare(
            &device,
            &manifest,
            &definition,
            ComponentSelection { head: true, vision: false },
            ExecutionPath::Native,
            method,
            CODEC,
            service(backend, &definition),
        )
        .unwrap_or_else(|error| panic!("{machine}: {error}"));
        let planned = draft.device().clone();
        let budget = MemoryBudget::of_stable(&planned).unwrap();
        if let Err(error) = draft.placed::<crate::AssessmentMemoryCharge>(&definition, None, &crate::assessment::Priced::Unavailable("parity places from memory alone".into()), &budget) {
            panic!("{machine}: {error}");
        }
    }
}

/// GLM-5.3-Flash FP8 at the 32,768 served floor has ~14.30 GB of non-expert
/// resident weights and ~7.25 GB of widest-layer expert scratch (288 routed
/// experts × 25.17 MB). On a 24 GB RTX 3090 it fits streamed with exact
/// runtime-placement / assessment parity; on a tighter CUDA card whose VRAM
/// room sits below the unwindowed `W = 288` device floor, bounding the scratch
/// tier to `W < 288` (`W = 144, P = 2`) closes the deficit cleanly in both
/// runtime placement (`ExecutionPlanDraft::placed`) and assessment
/// (`assess_execution_fit`) with identical `window_slots`, `ceiling`, and
/// allocation requirement; and on 12–16 GB CUDA cards (where non-expert
/// weights plus state/graph overhead exceed VRAM room even at `W = round_records`)
/// both stay `DoesNotFit`.
#[test]
fn glm_5_3_flash_at_32k_fits_on_an_rtx3090_by_windowing_its_scratch_and_not_on_a_16gb_rtx4070() {
    let (_, base_definition, manifest) = super::catalog::artifact_target("glm-5.3-flash-fp8");
    let manifest = &manifest;
    let mut definition = base_definition.clone();
    definition.decoder.context_limit = SERVED_FLOOR;
    let limits = service(BackendName::Cuda, &definition);
    let release = ReleaseRate::of_machine(None);
    let prices = crate::assessment::Priced::Measured(crate::assessment::synthetic::plan_prices());

    let check_fitting_cuda = |label: &str, topology: &DeviceTopology, require_windowed: bool| -> (u64, u64) {
        let status = unopened(topology);
        let executor = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == BackendName::Cuda)
            .unwrap();
        let card_pricing = pricing("rtx3090", BackendName::Cuda).unwrap();
        let device = crate::platform::selected(topology, &status, &release, executor.clone(), card_pricing);
        let draft = plan(&definition, manifest, &device, limits).unwrap();
        let budget = MemoryBudget::stable(topology, executor, &status).unwrap();

        let placed = match draft
            .clone()
            .placed::<AssessmentMemoryCharge>(
                &definition,
                None,
                &crate::assessment::Priced::Unavailable("parity places from memory alone".into()),
                &budget,
            )
            .unwrap()
        {
            Placed::Short(short) => short.streamed(&definition, &prices, &budget).unwrap(),
            Placed::Whole(_) => panic!("GLM-5.3-Flash FP8 cannot fit whole on {label}"),
        };
        let bank = placed.draft().load().expert_bank().expect("streamed through expert bank");
        let (cap, placed_need, placed_fits) = need(&budget.fit(topology, executor, placed.charge()).unwrap());
        assert!(
            placed_fits && placed_need <= cap,
            "{label}: placed plan must fit: need {placed_need} <= cap {cap}"
        );
        // The structural assessment charge of the runtime-placed draft itself must
        // match the runtime placement charge to the exact byte.
        let recharged = super::StructuralCharge::of(&definition, placed.draft())
            .unwrap()
            .charge(&definition, placed.draft())
            .unwrap();
        assert_eq!(
            recharged.allocation_bytes,
            placed.charge().allocation_bytes,
            "{label}: runtime placement charge and assessment StructuralCharge must agree to the byte"
        );

        let forms = draft
            .floor_forms(&definition, None, |draft| {
                super::StructuralCharge::of(&definition, draft)
                    .map(|charge| (charge, ()))
                    .map_err(|error| crate::PlanError::ResourcePlanning(format!("{error:?}")))
            })
            .unwrap();
        let bank_form = forms.bank().expect("banked floor forms");
        let unwindowed_floor_draft = bank_form
            .at_slots(bank_form.points[0])
            .unwrap()
            .with_graph_pricing(card_pricing);
        let unwindowed_floor_charge = bank_form
            .form
            .structure
            .charge(&definition, &unwindowed_floor_draft)
            .unwrap();
        // Compare device-store allocation bytes against device capacity (not
        // pre-split `charge.allocation_bytes`, which also sums host-RAM weight
        // staging on discrete GPUs).
        let unwindowed_floor_device = unwindowed_floor_charge
            .store_demands(topology, executor)
            .unwrap()
            .allocation_bytes();
        let form_ceiling = if bank.window_slots() == bank.widest().get() {
            bank_form.form.draft.load().expert_bank().unwrap().ceiling
        } else {
            bank_form
                .windowed
                .iter()
                .find(|win| win.draft.load().expert_bank().unwrap().window_slots() == bank.window_slots())
                .expect("matching windowed bank form")
                .draft
                .load()
                .expert_bank()
                .unwrap()
                .ceiling
        };
        let prepared = super::prepare_execution_assessment(definition.clone(), forms).unwrap();
        match super::assess_execution_fit(&definition, &prepared, card_pricing, topology, &status).unwrap() {
            super::ExecutionAssessment::Fits(assessed) => {
                let alloc = assessed
                    .domains
                    .iter()
                    .find(|domain| domain.role == DomainRole::Allocation)
                    .expect("allocation domain present");
                if require_windowed {
                    assert!(
                        unwindowed_floor_device > alloc.capacity_bytes,
                        "{label}: unwindowed W=288 device floor ({unwindowed_floor_device}) must exceed capacity ({}) so windowing is required",
                        alloc.capacity_bytes,
                    );
                    assert!(
                        bank.window_slots() < bank.widest().get() && bank.windows() >= 2,
                        "{label}: expected bounded window when unwindowed floor exceeds room, got window_slots={} of widest={} (windows={})",
                        bank.window_slots(),
                        bank.widest(),
                        bank.windows(),
                    );
                } else if unwindowed_floor_device > alloc.capacity_bytes {
                    assert!(
                        bank.window_slots() < bank.widest().get() && bank.windows() >= 2,
                        "{label}: expected bounded window when unwindowed floor ({unwindowed_floor_device}) > room ({}), got window_slots={} of widest={} (windows={})",
                        alloc.capacity_bytes,
                        bank.window_slots(),
                        bank.widest(),
                        bank.windows(),
                    );
                } else {
                    assert_eq!(
                        bank.window_slots(),
                        bank.widest().get(),
                        "{label}: when unwindowed W=288 device floor ({unwindowed_floor_device}) fits in room ({}), placement must stay at P=1",
                        alloc.capacity_bytes,
                    );
                }
                let assessed_bank = assessed.bank.as_ref().expect("assessed streamed bank");
                assert_eq!(
                    assessed_bank.window_slots(),
                    bank.window_slots(),
                    "{label}: runtime placement and assessment must select identical window_slots"
                );
                // `floor_forms` computes structural ceilings under `BankPaths::Unpriced`,
                // while runtime `short.streamed` settles `BankPaths::Priced` (adding
                // ahead/reserve staging records), so `bank.ceiling <= form_ceiling`.
                assert!(
                    bank.ceiling <= form_ceiling,
                    "{label}: priced runtime structural bank ceiling ({}) cannot exceed unpriced floor_forms ceiling ({form_ceiling})",
                    bank.ceiling,
                );
                assert_eq!(
                    assessed_bank.ceiling,
                    form_ceiling,
                    "{label}: assessed bank preserves its structural device-capacity ceiling independent of unallocated KV"
                );
                assert!(
                    assessed_bank.slots <= form_ceiling,
                    "{label}: assessed slots ({}) cannot exceed structural bank ceiling ({form_ceiling})",
                    assessed_bank.slots,
                );
                assert!(
                    assessed_bank.slots >= bank.slots,
                    "{label}: floor-pass assessment ({}) must hold at least as many bank slots as settled pass {:?} ({})",
                    assessed_bank.slots,
                    bank.pass,
                    bank.slots,
                );
                if bank.pass == crate::PassLaunches::FLOOR && bank.paths == assessed_bank.paths {
                    assert_eq!(
                        assessed_bank.slots, bank.slots,
                        "{label}: at PassLaunches::FLOOR with matching paths, assessment and runtime placement must select identical bank slots"
                    );
                    assert_eq!(
                        alloc.required_bytes, placed_need,
                        "{label}: at PassLaunches::FLOOR with matching paths, assessment and runtime placement must charge identical bytes"
                    );
                }
                // Priced assessment using the exact same synthetic costs/figures as
                // runtime `short.streamed` must also fit with identical `window_slots`
                // and (at `PassLaunches::FLOOR`) identical slots and bytes.
                let synth_costs = crate::assessment::synthetic::costs();
                let synth_figures = crate::assessment::synthetic::streamed_figures();
                match super::assess::assess_execution_fit_at_context(
                    SERVED_FLOOR,
                    &prepared,
                    card_pricing,
                    topology,
                    &status,
                    Some((&synth_costs, &synth_figures)),
                )
                .unwrap()
                {
                    super::ExecutionAssessment::Fits(priced_assessed) => {
                        let priced_alloc = priced_assessed
                            .domains
                            .iter()
                            .find(|domain| domain.role == DomainRole::Allocation)
                            .expect("allocation domain present");
                        let priced_bank = priced_assessed.bank.as_ref().expect("priced assessed streamed bank");
                        assert_eq!(
                            priced_bank.window_slots(),
                            bank.window_slots(),
                            "{label}: priced assessment and runtime placement must select identical window_slots"
                        );
                        if bank.pass == crate::PassLaunches::FLOOR {
                            assert_eq!(
                                priced_bank.slots, bank.slots,
                                "{label}: at PassLaunches::FLOOR, priced assessment and runtime placement must select identical bank slots"
                            );
                            assert_eq!(
                                priced_alloc.required_bytes, placed_need,
                                "{label}: at PassLaunches::FLOOR, priced assessment and runtime placement must charge identical bytes"
                            );
                        }
                    }
                    super::ExecutionAssessment::DoesNotFit(not_fit) => {
                        panic!(
                            "{label}: priced assessment must fit GLM-5.3-Flash FP8 at 32K: deficit {} bytes ({:?})",
                            not_fit.deficit_bytes, not_fit.domains
                        );
                    }
                }
                assert!(
                    alloc.required_bytes <= alloc.capacity_bytes,
                    "{label}: assessed plan must fit: required {} <= capacity {}",
                    alloc.required_bytes,
                    alloc.capacity_bytes,
                );
                println!(
                    "glm-5.3-flash:gguf:fp8 @ 32K on {label}: room {:.2} GB | unwindowed_floor_dev {:.2} GB (total {:.2} GB) | service_need {:.2} GB (slots {}, ceiling {}, pass {}, host_slots {}) | floor_need {:.2} GB (slots {}, host_slots {}) | window_slots {} / {} (windows {})",
                    alloc.capacity_bytes as f64 / 1e9,
                    unwindowed_floor_device as f64 / 1e9,
                    unwindowed_floor_charge.allocation_bytes as f64 / 1e9,
                    placed_need as f64 / 1e9,
                    bank.slots,
                    bank.ceiling,
                    bank.pass.get(),
                    bank.host_slots,
                    alloc.required_bytes as f64 / 1e9,
                    assessed_bank.slots,
                    assessed_bank.host_slots,
                    bank.window_slots(),
                    bank.widest(),
                    bank.windows(),
                );
                (unwindowed_floor_device, alloc.capacity_bytes)
            }
            super::ExecutionAssessment::DoesNotFit(not_fit) => {
                panic!(
                    "GLM-5.3-Flash FP8 at 32K must fit on {label}: deficit {} bytes ({:?})",
                    not_fit.deficit_bytes, not_fit.domains
                );
            }
        }
    };

    // 1. 24 GB RTX 3090: fits streamed with exact runtime/assessment parity.
    let topology_3090 = recorded::rtx3090();
    let (unwindowed_floor_3090, room_3090) = check_fitting_cuda("rtx3090", &topology_3090, false);

    // 1b. If the full-layer `W = 288` device floor fits inside the 24 GB RTX
    // 3090's room, also verify bounded scratch windowing (`W < 288, P >= 2`)
    // and runtime/assessment parity on a tighter CUDA card whose VRAM grant
    // lies strictly below `unwindowed_floor_3090`.
    if unwindowed_floor_3090 <= room_3090 {
        let windowed_grant = unwindowed_floor_3090.saturating_sub(256 << 20);
        let topology_windowed = seismic::fixtures::topology(&seismic::fixtures::rtx3090_granting(
            BackendName::Cuda,
            windowed_grant,
        ));
        check_fitting_cuda("cuda-windowed", &topology_windowed, true);
    }

    // 2. 12-16 GB CUDA GPUs (e.g. 12 GB RTX 4070 at 12.22 GB and 16 GB RTX 4070
    // Ti at 16.00 GB): non-expert resident weights (~14.30 GB) plus state/graph
    // overhead exceed VRAM room even at `W = round_records`, so both runtime
    // placement and assessment refuse cleanly (`DoesNotFit`).
    for grant_bytes in [12_220_000_000_u64, 16_000_000_000_u64] {
        let topology_16g = seismic::fixtures::topology(&seismic::fixtures::rtx3090_granting(
            BackendName::Cuda,
            grant_bytes,
        ));
        let status_16g = unopened(&topology_16g);
        let executor_16g = topology_16g
            .executors()
            .iter()
            .find(|executor| executor.backend() == BackendName::Cuda)
            .unwrap();
        let pricing_16g = pricing("rtx3090", BackendName::Cuda).unwrap();
        let device_16g = crate::platform::selected(&topology_16g, &status_16g, &release, executor_16g.clone(), pricing_16g);
        let draft_16g = plan(&definition, manifest, &device_16g, limits).unwrap();
        assert!(
            draft_16g.clone().with_bank::<AssessmentMemoryCharge>(&definition, None, &prices).is_err(),
            "{:.2} GB CUDA card must not place GLM-5.3-Flash FP8",
            grant_bytes as f64 / 1e9,
        );
        let forms_16g = draft_16g
            .floor_forms(&definition, None, |draft| {
                super::StructuralCharge::of(&definition, draft)
                    .map(|charge| (charge, ()))
                    .map_err(|error| crate::PlanError::ResourcePlanning(format!("{error:?}")))
            })
            .unwrap();
        let prepared_16g = super::prepare_execution_assessment(definition.clone(), forms_16g).unwrap();
        assert!(
            matches!(
                super::assess_execution_fit(&definition, &prepared_16g, pricing_16g, &topology_16g, &status_16g).unwrap(),
                super::ExecutionAssessment::DoesNotFit(_)
            ),
            "{:.2} GB CUDA card must assess GLM-5.3-Flash FP8 as DoesNotFit",
            grant_bytes as f64 / 1e9,
        );
    }
}

/// Device-dependent `.seismic` contracts (`device.shared_bytes_per_group`,
/// `device.units`, `device.max_group_threads`, `device.subgroup_width`) must
/// evaluate cleanly with zero `ContractError::DeviceDependent` failures during
/// both direct `EntryContract` evaluation (with `Some(&device)`) and full
/// assessment graph construction (`StructuralCharge::of`) across CUDA and Metal.
#[test]
fn device_dependent_contracts_build_assessment_graphs_without_device_dependent_errors() {
    use seismic::{ContractError, Element, EntryContract};

    struct StubDevice {
        units: u64,
        shared_bytes_per_group: u64,
        max_group_threads: u64,
        subgroup_width: u64,
    }
    impl seismic::device::DeviceValues for StubDevice {
        fn value(&self, name: &str) -> u64 {
            match name {
                "units" => self.units,
                "shared_bytes_per_group" | "shared_bytes_per_unit" => self.shared_bytes_per_group,
                "max_group_threads" => self.max_group_threads,
                "subgroup_width" => self.subgroup_width,
                "tensor_ops" => 1,
                "fp4_mma" => 0,
                other => panic!("unexpected device property {other:?}"),
            }
        }

        fn measured(&self, name: &str) -> Option<u64> {
            Some(self.value(name))
        }
    }

    let rtx3090_dev = StubDevice {
        units: 82,
        shared_bytes_per_group: 98_304,
        max_group_threads: 1024,
        subgroup_width: 32,
    };
    let m4_pro_dev = StubDevice {
        units: 20,
        shared_bytes_per_group: 32_768,
        max_group_threads: 1024,
        subgroup_width: 32,
    };

    let bf16 = Element::bf16();

    // 1. Direct `EntryContract` checks across attention_prefill, dense, routed,
    //    streams, and sampling: `Some(&dev)` succeeds with zero DeviceDependent
    //    errors; `None` still reports `DeviceDependent` when a property is read.
    let prefill_dims = [
        ("M", 128),
        ("T", 4096),
        ("KV", 8),
        ("G", 4),
        ("P", 64),
        ("S", 0),
        ("I", 0),
        ("U", 0),
        ("F", 1),
        ("NQ", 1),
        ("N", 1),
        ("NV", 0),
        ("R", 1),
        ("B", 0),
        ("BR", 1),
        ("SK", 0),
        ("RA", 0),
        ("RT", 0),
        ("RO", 0),
        ("VK", 0),
        ("KR", 0),
        ("AB", 0),
        ("KS", 0),
        ("TS", 0),
    ];
    assert!(
        matches!(
            magnitude_kernels::attention_prefill::Entry::contract_default_params(
                BackendName::Cuda,
                None,
                &[("A", bf16)],
                &prefill_dims,
            ),
            Err(ContractError::DeviceDependent(_))
        ),
        "attention_prefill on CUDA without a device must report DeviceDependent"
    );
    for (backend, dev) in [(BackendName::Cuda, &rtx3090_dev), (BackendName::Metal, &m4_pro_dev)] {
        magnitude_kernels::attention_prefill::Entry::contract_default_params(
            backend,
            Some(dev),
            &[("A", bf16)],
            &prefill_dims,
        )
        .unwrap_or_else(|e| panic!("attention_prefill default_params on {backend:?}: {e:?}"));
        magnitude_kernels::attention_prefill::Entry::contract_scratch_configs(
            backend,
            Some(dev),
            &[("A", bf16)],
            &prefill_dims,
        )
        .unwrap_or_else(|e| panic!("attention_prefill scratch_configs on {backend:?}: {e:?}"));

        magnitude_kernels::dense_output::Entry::contract_default_params(
            backend,
            Some(dev),
            &[("A", bf16), ("DW", bf16)],
            &[("M", 32), ("O", 32), ("H", 2048), ("SN", 1), ("IN", 0), ("F", 5632), ("DS", 0), ("DB", 0)],
        )
        .unwrap_or_else(|e| panic!("dense_output default_params on {backend:?}: {e:?}"));

        magnitude_kernels::routed_expand::Entry::contract_default_params(
            backend,
            Some(dev),
            &[("A", bf16), ("EGW", bf16), ("EUW", bf16), ("SGW", bf16), ("SUW", bf16)],
            &[
                ("M", 16), ("H", 2048), ("E", 64), ("K", 8), ("F", 1536), ("S", 0),
                ("GS", 0), ("GR", 0), ("US", 0), ("UR", 0),
                ("SGS", 0), ("SUS", 0), ("RHT", 0), ("SRHT", 0),
            ],
        )
        .unwrap_or_else(|e| panic!("routed_expand default_params on {backend:?}: {e:?}"));

        magnitude_kernels::stream_mix_sinkhorn::Entry::contract_default_params(
            backend,
            Some(dev),
            &[],
            &[("M", 16), ("H", 2048), ("S", 4), ("P", 4)],
        )
        .unwrap_or_else(|e| panic!("stream_mix_sinkhorn default_params on {backend:?}: {e:?}"));

        magnitude_kernels::sample_rows::Entry::contract_default_params(
            backend,
            Some(dev),
            &[],
            &[("M", 1), ("V", 151_936)],
        )
        .unwrap_or_else(|e| panic!("sample_rows default_params on {backend:?}: {e:?}"));
    }

    // 2. Full assessment graph construction (`StructuralCharge::of`) for
    //    `glm-5.3-flash-fp8` and a served Qwen3.8/Qwen3.6 MoE model on both
    //    RTX 3090 (CUDA) and M4 Pro (Metal).
    let mut models = vec![super::catalog::artifact_target("glm-5.3-flash-fp8")];
    let served = served_targets();
    if let Some(qwen) = served
        .iter()
        .find(|(id, _, _)| id == "qwen3.8-flash-next:gguf:q6")
        .or_else(|| served.iter().find(|(id, _, _)| id.starts_with("qwen3.8")))
        .or_else(|| served.iter().find(|(id, _, _)| id.starts_with("qwen3.6")))
    {
        models.push(qwen.clone());
    }

    let release = ReleaseRate::of_machine(None);
    for (name, base_definition, manifest) in &models {
        let mut definition = base_definition.clone();
        definition.decoder.context_limit = 4096;
        for (machine, topology, backend) in [
            ("rtx3090", recorded::rtx3090(), BackendName::Cuda),
            ("m4_pro", recorded::m4_pro(), BackendName::Metal),
        ] {
            let status = unopened(&topology);
            let executor = topology
                .executors()
                .iter()
                .find(|executor| executor.backend() == backend)
                .unwrap();
            let pricing = pricing(machine, backend).unwrap();
            let device = crate::platform::selected(&topology, &status, &release, executor.clone(), pricing);
            let limits = service(backend, &definition);
            let draft = plan(&definition, manifest, &device, limits)
                .unwrap_or_else(|e| panic!("{name} on {machine}: plan failed: {e}"));
            let structure = super::StructuralCharge::of(&definition, &draft)
                .unwrap_or_else(|e| panic!("{name} on {machine}: StructuralCharge::of failed: {e:?}"));
            let charge = structure
                .charge(&definition, &draft)
                .unwrap_or_else(|e| panic!("{name} on {machine}: StructuralCharge::charge failed: {e:?}"));
            assert!(
                charge.allocation_bytes > 0,
                "{name} on {machine}: expected non-zero allocation_bytes"
            );
        }
    }
}

/// Regression test for the `v710-sc` (AMD RDNA3 Vulkan, 64 KiB shared memory)
/// load failure where certifying a graph without binding the device's
/// `DeviceProperties` fell back to `BackendFloor(Vulkan)` (32 KiB shared
/// memory). At `qwen3.6-35b-a3b` head geometry (`2*P+S = 256, KV = 2, G = 8,
/// M = 16`), `attention_prefill_k8v4` admits `ROWS = 128` on 64 KiB shared
/// memory (`queries` scratch = 196608 bytes) but rejects it at the 32 KiB
/// floor (`queries` scratch = 163840 bytes). Certifying inside
/// `SizingScope::enter_with_device(Some(props))` covers the full 196608-byte
/// scratch across both `NativeGraphLayout` and `SizingOutline` and records
/// `props` on the resulting `NativeGraphLayout`.
#[test]
fn device_certified_layout_covers_above_floor_shared_memory_scratch() {
    use crate::programs::graph::draft::Certified;
    use crate::programs::graph::sizing::{SizingOutline, SizingScope};
    use seismic::device::{vulkan, DeviceProperties};
    use seismic::{Element, NativeGraphLayout, NativeSpecialization};

    struct Rdna3Vulkan;
    impl vulkan::Queries for Rdna3Vulkan {
        fn amd_compute_units(&self) -> Option<u64> { Some(54) }
        fn nv_shader_sm_count(&self) -> Option<u64> { None }
        fn fallback_units(&self) -> Option<u64> { Some(54) }
        fn required_subgroup_32(&self) -> Option<u64> { Some(32) }
        fn fixed_subgroup_size(&self) -> Option<u64> { Some(32) }
        fn max_compute_work_group_invocations(&self) -> Option<u64> { Some(1024) }
        fn max_compute_shared_memory_size(&self) -> Option<u64> { Some(65_536) }
        fn max_compute_work_group_count_x(&self) -> Option<u64> { Some(65_535) }
        fn max_compute_work_group_count_y(&self) -> Option<u64> { Some(65_535) }
        fn max_compute_work_group_count_z(&self) -> Option<u64> { Some(65_535) }
        fn shader_float16(&self) -> Option<bool> { Some(true) }
        fn shader_rounding_mode_rte_float16(&self) -> Option<bool> { Some(true) }
        fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> { Some(true) }
        fn cooperative_matrix(&self) -> Option<bool> { Some(true) }
        fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> { Some(true) }
        fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> { Some(true) }
        fn integer_dot_product_4x8_signed_accelerated(&self) -> Option<bool> { Some(true) }
        fn shader_buffer_float32_atomic_add(&self) -> Option<bool> { Some(true) }
        fn shader_shared_int64_atomics(&self) -> Option<bool> { Some(true) }
        fn shader_denorm_preserve_float32(&self) -> Option<bool> { Some(true) }
        fn shader_fma_float32(&self) -> Option<bool> { Some(true) }
        fn shader_rounding_mode_rte_float32(&self) -> Option<bool> { Some(true) }
        fn shader_subgroup_uniform_control_flow(&self) -> Option<bool> { Some(true) }
        fn shader_maximal_reconvergence(&self) -> Option<bool> { Some(true) }
    }

    let rdna3 = DeviceProperties::Vulkan(
        vulkan::describe(&Rdna3Vulkan, &vulkan::Probed::default()).unwrap(),
    );

    // `qwen3.6-35b-a3b` K8/V4 attention block geometry at row class 16.
    let dims: [(&str, u64); 25] = [
        ("M", 16),
        ("T", 4096),
        ("KV", 2),
        ("G", 8),
        ("P", 32),
        ("S", 192),
        ("I", 0),
        ("U", 0),
        ("F", 1),
        ("NQ", 1),
        ("N", 1),
        ("NV", 0),
        ("R", 1),
        ("B", 0),
        ("BR", 1),
        ("KC", 64),
        ("KP", 16),
        ("VC", 32),
        ("VP", 16),
        ("SK", 0),
        ("RA", 0),
        ("RT", 0),
        ("RO", 0),
        ("VK", 0),
        ("HT", 0),
    ];
    let dim_lookup = |name: &str| dims.iter().find(|(n, _)| *n == name).map(|(_, v)| *v);
    let implementation = seismic::generated::native_implementation_at::<
        magnitude_kernels::attention_prefill_k8v4::Entry,
    >(BackendName::Vulkan, &[("A", Element::bf16())])
    .unwrap()
    .expect("attention_prefill_k8v4 exists on Vulkan");

    // 1. Verify the exact scratch_bound difference: 163840 at 32 KiB floor vs
    //    196608 on 64 KiB RDNA3 where `ROWS = 128` is admitted.
    let floor_bound = implementation
        .at_device(&seismic::device::BackendFloor(BackendName::Vulkan))
        .scratch_bound(&dim_lookup)
        .unwrap();
    let rdna3_bound = implementation
        .at_device(&rdna3)
        .scratch_bound(&dim_lookup)
        .unwrap();
    assert_eq!(floor_bound[0], 163_840, "32 KiB floor admits only ROWS=64");
    assert_eq!(rdna3_bound[0], 196_608, "64 KiB RDNA3 admits ROWS=128");

    // Verify ROWS=128 is rejected at the floor and admitted on RDNA3.
    let mut spec = NativeSpecialization::new()
        .with_param("ROWS", 128)
        .with_param("SPLIT_GROUPS", 256);
    for &(name, value) in &dims {
        if implementation.statics.iter().any(|s| s == name) {
            spec = spec.with_static(name, value);
        }
    }
    assert!(
        implementation
            .at_device(&seismic::device::BackendFloor(BackendName::Vulkan))
            .admits(&spec)
            .is_err(),
        "ROWS=128 must be rejected at 32 KiB Vulkan floor"
    );
    assert!(
        implementation.at_device(&rdna3).admits(&spec).is_ok(),
        "ROWS=128 must be admitted on 64 KiB RDNA3"
    );

    // 2. Certifying via `Certified::certify_group` with `SizingScope::enter_with_device`
    //    records `Some(rdna3)` on `NativeGraphLayout`, while omitting the scope
    //    records `None` (floor), which `Device::native_graph_with_layout` rejects.
    fn build_copy<G: crate::programs::graph::draft::ElementBoundDraft>(
        mut graph: G,
        rows: u64,
    ) -> Result<(G, ()), crate::GraphError> {
        use crate::programs::graph::draft::GraphDraft;
        use magnitude_kernels::copy_rows;
        let elements = [("A", Element::f32())];
        let entry = G::bind::<copy_rows::Entry>(&elements[..]);
        let n = seismic::Dim::from(rows);
        let t = seismic::Dim::from(32u64);
        let kv = seismic::Dim::from(2u64);
        let w = seismic::Dim::from(16u64);
        let dimensions = [("N", &n), ("T", &t), ("KV", &kv), ("W", &w)];
        let data = graph.port(Element::f32(), &[&t, &kv, &w])?;
        let from = graph.input_for(entry, "from", &dimensions)?;
        let to = graph.input_for(entry, "to", &dimensions)?;
        let mut data_tensor = data.tensor().clone();
        graph.enqueue::<copy_rows::Entry>(
            entry,
            &dimensions,
            copy_rows::WorkflowArgs {
                rows: (&mut data_tensor).into(),
                from: from.tensor().into(),
                to: to.tensor().into(),
                slab_rows: seismic::Argument::from(32u32),
            },
        )?;
        Ok((graph, ()))
    }
    let (floor_layout, _) =
        NativeGraphLayout::certify_group(BackendName::Vulkan, &[16u64], build_copy).unwrap();
    assert_eq!(floor_layout.device(), None);

    let (device_layout, _) = {
        let _scope = SizingScope::enter_with_device(Some(rdna3));
        NativeGraphLayout::certify_group(BackendName::Vulkan, &[16u64], build_copy).unwrap()
    };
    assert_eq!(device_layout.device(), Some(rdna3));

    // Verify SizingOutline and NativeGraphLayout agree on storage under RDNA3.
    let (outline, _) = {
        let _scope = SizingScope::enter_with_device(Some(rdna3));
        SizingOutline::certify_group(BackendName::Vulkan, &[16u64], build_copy).unwrap()
    };
    assert_eq!(outline.storage_bytes(), device_layout.storage_bytes());
}

/// Regression test for `#314` / `#310` / `#308` / `#303`: Vulkan and Metal
/// kernels with `repeat (ROUNDS)` (`attention_prefill`, `attention_prefill_k8v4`)
/// expand launches by `ROUNDS` at seal time (`NativeGraphDraft::seal`) and in
/// assessment (`SizingOutline`). Load-time certification (`NativeGraphLayout` via
/// `NativeGraphMetadata`) must charge the exact same repeat-expanded launch
/// census—even when `ROUNDS` exceeds 64 (e.g. Intel Arc iGPUs with `units = 1`,
/// where `ROUNDS = 516` at 256K context).
#[test]
fn vulkan_and_metal_repeat_prefill_parity_between_sizing_outline_and_native_graph_layout() {
    use super::catalog::{LIMITS, SELECTION};
    use crate::programs::graph::sizing::SizingScope;
    use crate::{ModelLoadPlan, ResourceCapacity, ResourcePlanner, TensorOperations, resident_layout};
    use seismic::device::{DeviceProperties, Probes, vulkan};

    struct SyntheticVulkan {
        amd_units: Option<u64>,
        nv_units: Option<u64>,
        fallback_units: u64,
        shared_bytes: u64,
    }
    impl vulkan::Queries for SyntheticVulkan {
        fn amd_compute_units(&self) -> Option<u64> { self.amd_units }
        fn nv_shader_sm_count(&self) -> Option<u64> { self.nv_units }
        fn fallback_units(&self) -> Option<u64> { Some(self.fallback_units) }
        fn required_subgroup_32(&self) -> Option<u64> { Some(32) }
        fn fixed_subgroup_size(&self) -> Option<u64> { Some(32) }
        fn max_compute_work_group_invocations(&self) -> Option<u64> { Some(1024) }
        fn max_compute_shared_memory_size(&self) -> Option<u64> { Some(self.shared_bytes) }
        fn max_compute_work_group_count_x(&self) -> Option<u64> { Some(65_535) }
        fn max_compute_work_group_count_y(&self) -> Option<u64> { Some(65_535) }
        fn max_compute_work_group_count_z(&self) -> Option<u64> { Some(65_535) }
        fn shader_float16(&self) -> Option<bool> { Some(true) }
        fn shader_rounding_mode_rte_float16(&self) -> Option<bool> { Some(true) }
        fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> { Some(true) }
        fn cooperative_matrix(&self) -> Option<bool> { Some(true) }
        fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> { Some(true) }
        fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> { Some(true) }
        fn integer_dot_product_4x8_signed_accelerated(&self) -> Option<bool> { Some(true) }
        fn shader_buffer_float32_atomic_add(&self) -> Option<bool> { Some(true) }
        fn shader_shared_int64_atomics(&self) -> Option<bool> { Some(true) }
        fn shader_denorm_preserve_float32(&self) -> Option<bool> { Some(true) }
        fn shader_fma_float32(&self) -> Option<bool> { Some(true) }
        fn shader_rounding_mode_rte_float32(&self) -> Option<bool> { Some(true) }
        fn shader_subgroup_uniform_control_flow(&self) -> Option<bool> { Some(true) }
        fn shader_maximal_reconvergence(&self) -> Option<bool> { Some(true) }
    }

    let make_vulkan = |amd_units, nv_units, fallback_units, shared_bytes| {
        let mut probed = vulkan::Probed::default();
        let _ = probed.record("float16_arithmetic", seismic::device::ProbeResult::Answer(1));
        let _ = probed.record("cooperative_matrix_f16", seismic::device::ProbeResult::Answer(1));
        DeviceProperties::Vulkan(
            vulkan::describe(
                &SyntheticVulkan { amd_units, nv_units, fallback_units, shared_bytes },
                &probed,
            )
            .unwrap(),
        )
    };
    let intel_arc = make_vulkan(None, None, 1, 32_768);
    let strix_halo = make_vulkan(Some(40), None, 40, 65_536);
    let rtx_a4000 = make_vulkan(None, Some(48), 48, 49_152);
    let m4_pro_metal = recorded::m4_pro()
        .executors()
        .iter()
        .find(|executor| executor.backend() == BackendName::Metal)
        .and_then(Executor::properties);

    let mut definition = crate::planning::fixtures::fixture_definition();
    definition.decoder.context_limit = 262_144;
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let devices = [
        ("intel-arc-vulkan", BackendName::Vulkan, Some(intel_arc)),
        ("strix-halo-vulkan", BackendName::Vulkan, Some(strix_halo)),
        ("rtx-a4000-vulkan", BackendName::Vulkan, Some(rtx_a4000)),
        ("m4-pro-metal", BackendName::Metal, m4_pro_metal),
    ];

    for codec in [KvCodec::Dense, KvCodec::AffineK8V4] {
        for (label, backend, properties) in devices {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                SELECTION,
                layout,
                PlannedMethod::Plain,
                LIMITS,
            )
            .unwrap_or_else(|e| panic!("{codec:?} on {label}: derive failed: {e}"));
            let program = load
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{codec:?} on {label}: program_plan failed: {e}"));
            let state = ResourcePlanner::state_plan(
                &definition,
                &load,
                PlannedMethod::Plain,
                codec,
                LIMITS,
                ResourceCapacity {
                    domain_bytes: 64 << 30,
                    tensor_operations: TensorOperations::Absent,
                    allocations: seismic::NativeAllocations::EXACT,
                },
            )
            .unwrap_or_else(|e| panic!("{codec:?} on {label}: state_plan failed: {e}"));

            let _scope = SizingScope::enter_with_device(properties);
            let (differences, _, _) = crate::programs::native_target_graph::target_outline_differences(
                backend,
                &load,
                &definition.decoder,
                &state,
                program.target(),
                LIMITS,
                load.pass(LIMITS),
            );
            assert!(
                differences.is_empty(),
                "{codec:?} on {label}: SizingOutline and NativeGraphLayout must match:\n{}",
                differences.join("\n"),
            );
            if label == "intel-arc-vulkan" {
                let checked = crate::programs::native_target_graph::checked_target_family(
                    backend,
                    &load,
                    &definition.decoder,
                    &state,
                    program.target(),
                    LIMITS,
                    load.pass(LIMITS),
                )
                .unwrap();
                assert!(
                    checked.graphs.union.launches > 64 * checked.graphs.union.graphs,
                    "{codec:?} on {label}: expected repeat expansion well above 64 launches/graph, got {:?}",
                    checked.graphs.union,
                );
            }
        }
    }
}

/// Real-device Vulkan regression test for `#314` / `#310` / `#308` / `#303`:
/// seals the full target graph family via `AttestedPrograms::prepare_target_graphs`
/// at long context (`context_limit = 262_144`) on a live Vulkan GPU (skipped when
/// no Vulkan device is present on the host). Verifies `prepared.rs`'s
/// `sealed.within(&bound)` invariant holds for both `Dense` (`attention_prefill`)
/// and `AffineK8V4` (`attention_prefill_k8v4`) multi-round repeat graphs.
#[test]
fn vulkan_long_context_repeat_prefill_prepares_target_graphs_on_device() {
    use super::catalog::LIMITS;
    use crate::{ResourceCapacity, ResourcePlanner, TensorOperations};

    let catalog = seismic::Devices::discover(&[]).unwrap();
    let Ok(chosen) = crate::platform::select_device(
        &catalog,
        ExecutionPath::Native,
        crate::platform::DeviceRequest::Backend(BackendName::Vulkan),
        &crate::platform::ReleaseRate::of_machine(None),
    ) else {
        return;
    };
    let device = catalog
        .open(catalog.resolve(chosen.info.selector()).unwrap())
        .unwrap();
    let mut definition = crate::planning::fixtures::fixture_definition();
    definition.decoder.context_limit = 262_144;
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let limits = LIMITS;

    for codec in [KvCodec::Dense, KvCodec::AffineK8V4] {
        let draft = ExecutionPlanner::prepare(
            &chosen,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            codec,
            limits,
        )
        .unwrap_or_else(|e| panic!("Vulkan {codec:?}: prepare failed: {e}"));
        let state = ResourcePlanner::state_plan(
            &definition,
            draft.load(),
            PlannedMethod::Plain,
            codec,
            limits,
            ResourceCapacity {
                domain_bytes: MemoryBudget::of_selected_stable(&chosen)
                    .unwrap()
                    .capacity()
                    .min(4 << 30),
                tensor_operations: TensorOperations::of(chosen.info.forms_tensor_operations()),
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap_or_else(|e| panic!("Vulkan {codec:?}: state_plan failed: {e}"));
        let programs = AttestedPrograms::prepare_draft(
            &draft,
            &seismic::Charges::tally(&device),
            crate::TuningContext {
                definition: &definition,
                weights: &crate::ZeroTuningWeights,
                observer: &crate::UnreportedTuning,
                cache: None,
                numerical_profile: crate::ResolvedNumericalProfile::standard(),
                settings: crate::TuningSettings::STANDARD,
            },
            crate::UnpreparedUnits::ServeDefaults,
        )
        .unwrap_or_else(|e| panic!("Vulkan {codec:?}: prepare_draft failed: {e}"));
        programs
            .prepare_target_graphs(
                &device,
                draft.load(),
                &definition.decoder,
                &state,
                draft.programs().target(),
                limits,
                draft.load().pass(limits),
                &seismic::Workers::new(seismic::threads::quota().get().min(8)),
            )
            .unwrap_or_else(|e| panic!("Vulkan {codec:?}: prepare_target_graphs failed: {e}"));
    }
}

/// Regression test for Issue #425: `deepseek41` and `glm5-next` on AMD Radeon
/// Pro W7800 32 GB Vulkan RADV (`units = 70`, `max_allocation_bytes = 4 GiB - 4`)
/// must scale `attention_prefill` vector partitions (`VECTOR_PARTS`) by `M * SLICES`
/// so `prefill_arena` fits well under both RADV's `4 GiB - 4` and Windows AMD's
/// `2 GiB` single-allocation ceilings instead of demanding ~8.7 GiB.
#[test]
fn vulkan_w7800_radv_deepseek41_and_glm5_next_prefill_arena_fits_allocation_limits() {
    use super::catalog::{LIMITS, SELECTION};
    use crate::programs::graph::sizing::SizingScope;
    use crate::{ModelLoadPlan, ResourceCapacity, ResourcePlanner, TensorOperations, resident_layout};
    use seismic::device::{DeviceProperties, Probes, vulkan};

    struct W7800Radv;
    impl vulkan::Queries for W7800Radv {
        fn amd_compute_units(&self) -> Option<u64> { Some(70) }
        fn nv_shader_sm_count(&self) -> Option<u64> { None }
        fn fallback_units(&self) -> Option<u64> { Some(70) }
        fn required_subgroup_32(&self) -> Option<u64> { Some(32) }
        fn fixed_subgroup_size(&self) -> Option<u64> { Some(32) }
        fn max_compute_work_group_invocations(&self) -> Option<u64> { Some(1024) }
        fn max_compute_shared_memory_size(&self) -> Option<u64> { Some(65_536) }
        fn max_compute_work_group_count_x(&self) -> Option<u64> { Some(65_535) }
        fn max_compute_work_group_count_y(&self) -> Option<u64> { Some(65_535) }
        fn max_compute_work_group_count_z(&self) -> Option<u64> { Some(65_535) }
        fn shader_float16(&self) -> Option<bool> { Some(true) }
        fn shader_rounding_mode_rte_float16(&self) -> Option<bool> { Some(true) }
        fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> { Some(true) }
        fn cooperative_matrix(&self) -> Option<bool> { Some(true) }
        fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> { Some(true) }
        fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> { Some(true) }
        fn integer_dot_product_4x8_signed_accelerated(&self) -> Option<bool> { Some(true) }
        fn shader_buffer_float32_atomic_add(&self) -> Option<bool> { Some(true) }
        fn shader_shared_int64_atomics(&self) -> Option<bool> { Some(true) }
        fn shader_denorm_preserve_float32(&self) -> Option<bool> { Some(true) }
        fn shader_fma_float32(&self) -> Option<bool> { Some(true) }
        fn shader_rounding_mode_rte_float32(&self) -> Option<bool> { Some(true) }
        fn shader_subgroup_uniform_control_flow(&self) -> Option<bool> { Some(true) }
        fn shader_maximal_reconvergence(&self) -> Option<bool> { Some(true) }
    }

    let mut probed = vulkan::Probed::default();
    let _ = probed.record("float16_arithmetic", seismic::device::ProbeResult::Answer(1));
    let _ = probed.record("cooperative_matrix_f16", seismic::device::ProbeResult::Answer(1));
    let w7800 = DeviceProperties::Vulkan(vulkan::describe(&W7800Radv, &probed).unwrap());

    const RADV_MAX_ALLOCATION_BYTES: u64 = (4u64 << 30) - 4;
    const WINDOWS_AMD_MAX_ALLOCATION_BYTES: u64 = 2u64 << 30;
    const EXPECTED_PREFILL_ARENA_CEILING: u64 = 512u64 << 20;

    let make_mla_target = |label: &str, absorbed: bool| {
        use magnitude_family_contracts::{
            Attention, AttentionGate, AttentionSinks, HeadNorm, HistoryRows, HistorySource,
            MediaRowAttention, Operator, OutputProjection, ProjectedRows, QueryKeys,
            QueryProjection, RmsNorm, Rotary, RowProducer, RowRounding, TokenDomain, ValueNorm,
            ValueSource, WeightDescriptor,
        };
        let mut definition = crate::planning::fixtures::fixture_definition();
        let hidden = definition.decoder.hidden;
        definition.decoder.context_limit = 4096;
        const HEADS: u64 = 64;
        const WIDTH: u64 = 512;
        const LATENT_HEAD: u64 = 128;
        let desc = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
        let attention = Attention {
            heads: HEADS,
            kv_heads: 1,
            width: WIDTH,
            query: QueryProjection::Full(desc(
                "q",
                &[HEADS * if absorbed { LATENT_HEAD } else { WIDTH }, hidden],
            )),
            query_keys: if absorbed {
                QueryKeys::Absorbed {
                    weight: desc("k_b", &[HEADS * WIDTH, LATENT_HEAD]),
                    width: LATENT_HEAD,
                }
            } else {
                QueryKeys::Direct
            },
            gate: AttentionGate::None,
            query_norm: HeadNorm::None,
            history: vec![HistorySource::visible(HistoryRows::Own(RowProducer::Projected(
                ProjectedRows {
                    key: desc("k", &[WIDTH, hidden]),
                    value: ValueSource::StoredKey,
                    key_norm: HeadNorm::Rms(RmsNorm {
                        weight: desc("kn", &[WIDTH]),
                        epsilon: 1e-6,
                    }),
                    value_norm: ValueNorm::None,
                    key_conv: None,
                    value_conv: None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                },
            )))],
            rotary: Rotary::None,
            relative_bias: None,
            scale: 1.0 / (WIDTH as f64).sqrt(),
            log_scale: None,
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: if absorbed {
                OutputProjection::GroupedLowRank {
                    groups: HEADS,
                    rank: LATENT_HEAD,
                    a: desc("v_b", &[HEADS * LATENT_HEAD, WIDTH]),
                    b: desc("o", &[hidden, HEADS * LATENT_HEAD]),
                }
            } else {
                OutputProjection::Full(desc("o", &[hidden, HEADS * WIDTH]))
            },
        };
        definition.decoder.blocks[0].sublayers[0].op = Operator::Attention(Box::new(attention));
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        (label.to_owned(), definition, manifest)
    };

    let targets = [
        make_mla_target("deepseek41-mla (VK=1, AB=0, G=64, W=512)", false),
        make_mla_target("glm5-next-mla (VK=1, AB=1, G=64, W=512)", true),
    ];

    for (name, definition, manifest) in targets {
        let layout = resident_layout(ExecutionPath::Native, BackendName::Vulkan);
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            SELECTION,
            layout,
            PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap_or_else(|e| panic!("{name} on W7800 Vulkan: derive failed: {e}"));
        let program = load
            .program_plan(&definition, KvCodec::Dense)
            .unwrap_or_else(|e| panic!("{name} on W7800 Vulkan: program_plan failed: {e}"));
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
            ResourceCapacity {
                domain_bytes: 32u64 << 30,
                tensor_operations: TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap_or_else(|e| panic!("{name} on W7800 Vulkan: state_plan failed: {e}"));

        let _scope = SizingScope::enter_with_device(Some(w7800));
        let checked = crate::programs::native_target_graph::checked_target_family(
            BackendName::Vulkan,
            &load,
            &definition.decoder,
            &state,
            program.target(),
            LIMITS,
            load.pass(LIMITS),
        )
        .unwrap_or_else(|e| panic!("{name} on W7800 Vulkan: checked_target_family failed: {e}"));
        let prefill_arena = *checked.prefill_arena.at(crate::PassLaunches::FLOOR);
        eprintln!(
            "{name} on W7800 RADV Vulkan: prefill_arena = {} bytes ({:.2} MiB)",
            prefill_arena,
            prefill_arena as f64 / (1024.0 * 1024.0)
        );
        assert!(
            prefill_arena < EXPECTED_PREFILL_ARENA_CEILING,
            "{name} on W7800 Vulkan: prefill_arena {prefill_arena} B exceeds 512 MiB ceiling \
             (RADV max={RADV_MAX_ALLOCATION_BYTES}, Windows AMD max={WINDOWS_AMD_MAX_ALLOCATION_BYTES})"
        );
        assert!(prefill_arena <= WINDOWS_AMD_MAX_ALLOCATION_BYTES);
        assert!(prefill_arena <= RADV_MAX_ALLOCATION_BYTES);

        let (differences, _, _) = crate::programs::native_target_graph::target_outline_differences(
            BackendName::Vulkan,
            &load,
            &definition.decoder,
            &state,
            program.target(),
            LIMITS,
            load.pass(LIMITS),
        );
        assert!(
            differences.is_empty(),
            "{name} on W7800 Vulkan: SizingOutline and NativeGraphLayout must match:\n{}",
            differences.join("\n"),
        );
    }
}

/// Issue #478 & WDDM NON_LOCAL assessment verification:
/// Evaluates the self-contained 35B-A3B MoE geometry (`QWEN35_CONFIGURATIONS[3]`,
/// 40 blocks, 256 experts, top-8) across IQ2_S, Q8_0, and Q4_K encodings on:
/// - Case A (#478): Windows WDDM RTX 4060 Laptop (8 GiB VRAM, 16 GiB RAM, 8 GiB SharedSystemMemory)
/// - Case B: Windows WDDM RTX 4080 Super (16 GiB VRAM, 32 GiB RAM, 16 GiB SharedSystemMemory)
/// - Case C1 (negative control): Linux CUDA RTX 4060 (8 GiB VRAM, 16 GiB RAM, ungranted HostRam)
/// - Case C2 (negative control): Windows WDDM RTX 4080 Super (16 GiB VRAM, 64 GiB RAM, 32 GiB SharedSystemMemory)
#[test]
fn wddm_non_local_ceiling_accurately_sizes_host_tier_disk_spill_and_decode_speed() {
    use magnitude_artifacts::gguf::Encoding;
    use seismic::measure::pricing::Pricing;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    let build_qwen35b = |expert_enc: Encoding, other_enc: Encoding| {
        let (def, mut manifest) =
            super::fixtures::declared_model(&super::fixtures::QWEN35_CONFIGURATIONS[3]);
        let mut offset = 0u64;
        for t in &mut manifest.target.tensors {
            if t.encoding != Encoding::F32 {
                let enc = if t.name.contains("_exps") {
                    expert_enc
                } else {
                    other_enc
                };
                t.encoding = enc;
                t.nbytes = crate::source_element(enc, *t.shape.last().unwrap())
                    .unwrap()
                    .canonical_byte_len(&t.shape)
                    .unwrap();
            }
            t.offset = offset;
            offset += t.nbytes;
        }
        manifest.target.files[0].size = offset;
        (def, manifest)
    };

    let build_cuda_topology = |vram_gib: u64, ram_gib: u64, wddm_shared_gib: Option<u64>| {
        let uuid = seismic::fixtures::rtx3090_uuid();
        let mut reports = if wddm_shared_gib.is_some() {
            seismic::fixtures::windows_host(ram_gib * GIB, seismic::fixtures::STRIX_HALO_WINDOWS_OS)
        } else {
            seismic::fixtures::linux_host(ram_gib * GIB)
        };
        let mut cuda = seismic::fixtures::rtx3090_cuda(uuid);
        cuda.total = vram_gib * GIB;
        cuda.max_allocation = vram_gib * GIB;
        // Realistic usable VRAM after CUDA driver/context reservation.
        cuda.memory = seismic::fixtures::CudaMemory::Own {
            usable: Ok(vram_gib * GIB - 256 * MIB),
        };
        if let Some(shared_gib) = wddm_shared_gib {
            let luid = [0x40, 0x60, vram_gib as u8, ram_gib as u8, 0, 0, 0, 0];
            cuda.luid = Some(luid);
            reports.adapters.push(seismic::fixtures::AdapterReport {
                luid,
                dedicated: vram_gib * GIB,
                shared: shared_gib * GIB,
            });
        } else {
            cuda.luid = None;
        }
        reports.cuda.push(cuda);
        seismic::fixtures::topology(&reports)
    };

    let release = ReleaseRate::of_machine(None);
    let card_pricing = pricing("rtx3090", BackendName::Cuda).unwrap();
    let costs = super::synthetic::costs();
    let figures = super::synthetic::streamed_figures();

    struct EvalRow {
        host_budget: u64,
        gpu_slots: u64,
        host_slots: u64,
        max_slots: u64,
        device_bytes: u64,
        host_bytes: u64,
        disk_bytes: u64,
        lookup_disk_bytes: u64,
        tps_4k: f64,
        tps_ctx: f64,
    }

    let evaluate = |label: &str,
                    expert_enc: Encoding,
                    other_enc: Encoding,
                    context: u64,
                    topology: &DeviceTopology|
     -> EvalRow {
        let (mut definition, manifest) = build_qwen35b(expert_enc, other_enc);
        definition.decoder.context_limit = context.min(definition.decoder.context_limit);
        let status = unopened(topology);
        let executor = topology
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Cuda)
            .unwrap();
        let budget = MemoryBudget::stable(topology, executor, &status).unwrap();
        let host_budget = budget.host.expect("discrete CUDA has split host store").available;
        let device =
            crate::platform::selected(topology, &status, &release, executor.clone(), card_pricing);
        let limits = service(BackendName::Cuda, &definition);
        let draft = plan(&definition, &manifest, &device, limits).unwrap();
        let forms = draft
            .floor_forms(&definition, None, |d| {
                super::StructuralCharge::of(&definition, d)
                    .map(|c| (c, ()))
                    .map_err(|e| crate::PlanError::ResourcePlanning(format!("{e:?}")))
            })
            .unwrap();
        let prepared = super::prepare_execution_assessment(definition.clone(), forms).unwrap();
        let super::ExecutionAssessment::Fits(assessed) =
            super::assess_execution_fit(&definition, &prepared, card_pricing, topology, &status)
                .unwrap()
        else {
            panic!("{label}: expected fit");
        };
        let bank = assessed.streamed_bank().expect("expected streamed MoE bank");
        let super::Priced::Measured(layers) = super::streamed_layers(bank, &costs, &figures) else {
            panic!("{label}: synthetic figures must produce measured streamed layers");
        };
        let priced_figures = costs.figures(&prepared.all_censuses());
        let step_pricing = Pricing {
            figures: &priced_figures,
            lookahead: true,
        };
        let tps_at = |depth: u32, held: &magnitude_cost_model::HeldSlots| -> f64 {
            let compute = prepared
                .target_census()
                .each(|census| magnitude_cost_model::step_seconds(census, &step_pricing, 1, depth))
                .unwrap();
            1.0 / layers
                .step_seconds(None, figures.read, held, 1.0, compute)
                .total_seconds
        };
        let depth_4k = 4_096u32.min(assessed.fit_context_tokens);
        let held_4k = prepared
            .projected_held_slots_at_depth(
                bank,
                u64::from(depth_4k),
                1,
                device.graph_cost,
                topology,
                &status,
            )
            .unwrap()
            .unwrap_or_else(|| bank.held_slots_runtime(bank.slots, bank.host_slots));
        let held_ctx = bank.held_slots_runtime(bank.slots, bank.host_slots);
        let tps_4k = tps_at(depth_4k, &held_4k);
        let tps_ctx = tps_at(assessed.fit_context_tokens, &held_ctx);
        let p = assessed.placement;
        let total_w =
            (p.device_bytes + p.host_bytes + p.disk_bytes + p.lookup_disk_bytes).max(1) as f64;
        eprintln!(
            "AFTER  | {label} | model={:.2} GB | ctx={} | host_budget={:.2} GiB | slots={}/{}/{} | GPU={:.1}% ({:.2} GB) RAM={:.1}% ({:.2} GB) Disk={:.1}% ({:.2} GB) | Est@4K={:.1} tok/s | Est@ctx={:.1} tok/s",
            total_w / 1e9,
            assessed.fit_context_tokens,
            host_budget as f64 / GIB as f64,
            bank.slots,
            bank.host_slots,
            bank.max_slots(),
            100.0 * p.device_bytes as f64 / total_w,
            p.device_bytes as f64 / 1e9,
            100.0 * p.host_bytes as f64 / total_w,
            p.host_bytes as f64 / 1e9,
            100.0 * (p.disk_bytes + p.lookup_disk_bytes) as f64 / total_w,
            (p.disk_bytes + p.lookup_disk_bytes) as f64 / 1e9,
            tps_4k,
            tps_ctx,
        );
        EvalRow {
            host_budget,
            gpu_slots: bank.slots,
            host_slots: bank.host_slots,
            max_slots: bank.max_slots(),
            device_bytes: p.device_bytes,
            host_bytes: p.host_bytes,
            disk_bytes: p.disk_bytes,
            lookup_disk_bytes: p.lookup_disk_bytes,
            tps_4k,
            tps_ctx,
        }
    };

    // Case A (#478): Windows WDDM RTX 4060 Laptop 8 GiB VRAM + 16 GiB RAM (8 GiB shared -> 7.5 GiB usable)
    let wddm_4060_16g = build_cuda_topology(8, 16, Some(8));
    let case_a_256k = evaluate(
        "CaseA_WDDM_4060_8G_16G_256K_IQ2S",
        Encoding::Iq2S,
        Encoding::Q4K,
        262_144,
        &wddm_4060_16g,
    );
    let case_a_32k = evaluate(
        "CaseA_WDDM_4060_8G_16G_32K_IQ2S",
        Encoding::Iq2S,
        Encoding::Q4K,
        32_768,
        &wddm_4060_16g,
    );
    assert_eq!(case_a_256k.host_budget, 7 * GIB + 512 * MIB);
    assert!(
        case_a_256k.disk_bytes > 0 && case_a_256k.host_slots < case_a_256k.max_slots,
        "Case A (256K): 16 GiB WDDM NON_LOCAL cap must force expert disk spill (got disk={} host_slots={}/{})",
        case_a_256k.disk_bytes,
        case_a_256k.host_slots,
        case_a_256k.max_slots,
    );
    assert!(
        case_a_32k.disk_bytes + case_a_32k.lookup_disk_bytes > 0
            && case_a_32k.host_slots < case_a_32k.max_slots,
        "Case A (32K): 16 GiB WDDM NON_LOCAL cap must reduce host_slots and spill lookup/cold bytes to disk (got disk={} lookup={} host_slots={}/{})",
        case_a_32k.disk_bytes,
        case_a_32k.lookup_disk_bytes,
        case_a_32k.host_slots,
        case_a_32k.max_slots,
    );

    // Case B: Windows WDDM RTX 4080 Super 16 GiB VRAM + 32 GiB RAM (16 GiB shared -> 15 GiB usable), Q8_0
    let wddm_4080_32g = build_cuda_topology(16, 32, Some(16));
    let case_b = evaluate(
        "CaseB_WDDM_4080S_16G_32G_Q8",
        Encoding::Q8_0,
        Encoding::Q8_0,
        262_144,
        &wddm_4080_32g,
    );
    assert_eq!(case_b.host_budget, 15 * GIB);
    assert!(
        case_b.disk_bytes > 0 && case_b.host_slots < case_b.max_slots,
        "Case B: 32 GiB WDDM NON_LOCAL cap (15 GiB) must spill Q8_0 experts to disk"
    );

    // Case C1 (negative control): Linux CUDA RTX 4060 8 GiB VRAM + 16 GiB RAM ->
    // no WDDM 50% cap, preserves only the 2 GiB OS working-set reserve (14 GiB HostRam, #822), 0 disk spill
    let linux_4060_16g = build_cuda_topology(8, 16, None);
    let case_c1 = evaluate(
        "CaseC1_Linux_4060_8G_16G_256K_IQ2S",
        Encoding::Iq2S,
        Encoding::Q4K,
        262_144,
        &linux_4060_16g,
    );
    assert_eq!(case_c1.host_budget, 14 * GIB);
    assert_eq!(case_c1.disk_bytes, 0, "Linux CUDA must not be nerfed by WDDM 50% cap");
    assert!(
        case_c1.tps_ctx > case_a_256k.tps_ctx,
        "Linux 0% disk ({:.2} tok/s @ 256K) must exceed WDDM disk-spilled ({:.2} tok/s @ 256K)",
        case_c1.tps_ctx,
        case_a_256k.tps_ctx
    );

    // Case C2 (negative control): Windows WDDM RTX 4080 Super 16 GiB VRAM + 64 GiB RAM (32 GiB shared -> 31 GiB usable),
    // ~20 GB Q4_K/NVFP4 fits cleanly inside VRAM + 31 GiB NON_LOCAL with 0 disk spill!
    let wddm_4080_64g = build_cuda_topology(16, 64, Some(32));
    let case_c2 = evaluate(
        "CaseC2_WDDM_4080S_16G_64G_Q4K",
        Encoding::Q4K,
        Encoding::Q4K,
        262_144,
        &wddm_4080_64g,
    );
    assert_eq!(case_c2.host_budget, 31 * GIB);
    assert_eq!(
        case_c2.disk_bytes, 0,
        "20 GB model on 16 GiB VRAM + 64 GiB RAM WDDM fits inside 31 GiB NON_LOCAL with 0 disk spill"
    );
    assert!(case_c2.device_bytes > 0 && case_c2.host_bytes > 0 && case_c2.gpu_slots > 0 && case_c2.tps_4k > 0.0);
}
