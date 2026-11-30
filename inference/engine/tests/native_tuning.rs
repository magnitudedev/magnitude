//! Program preparation of pinned models on the host's accelerator: every
//! parameterized entry is tuned on real resident weights of the model, each
//! distinct case once, selecting a numerically qualified candidate. This composes a model family with the
//! executor, so it lives at the engine layer (the executor stays
//! family-agnostic). The 4B covers the dense, attention, recurrent-state and
//! selection cases; the 35B covers the routed ones (route, group, expand,
//! output, experts, combine). With a kernel cache, a second load uses every
//! stored tuning result and tunes nothing.
//!
//! `cargo test --release -p magnitude-engine --test native_tuning -- --ignored
//! --test-threads 1 --nocapture` (CUDA: with `SEISMIC_NVRTC_DIRECTORY` naming
//! a CUDA 12.9 NVRTC).

use magnitude_artifacts::Package;
use magnitude_executor::{
    platform::{self, DeviceRequest, ReleaseRate, PlatformConfig},
    memory::{ClaimDemand, ledger::{CommittedKind, DeviceLedgers, LoadShape}},
    AttestedPrograms, ComponentSelection, DeviceReader, ExecutionPath, ExecutionPlanner, KernelCache,
    PlannedMethod, ResourceLimits, TunedEntry, TuningContext, TuningOrigin, UnreportedTuning, MachineReading,
    DEFAULT_KERNEL_CACHE_BYTES,
};
use magnitude_state::KvCodec;
use seismic::BackendName;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

/// The pinned 4B file on the Metal hosts and on the CUDA host.
const PINNED_4B: [&str; 2] = [
    "/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf",
    "/models/unsloth-qwen3.5-4b-gguf/Qwen3.5-4B-Q4_K_M.gguf",
];
/// The pinned 35B-A3B file (same hub path on every host).
const PINNED_35B: [&str; 1] = [
    "/.cache/huggingface/hub/models--unsloth--Qwen3.5-35B-A3B-GGUF/snapshots/bc014a17be43adabd7066b7a86075ff935c6a4e2/Qwen3.5-35B-A3B-Q4_K_M.gguf",
];

/// Prepare every program of the first existing file of `candidates` on the
/// automatically selected accelerator `loads` times, with `cache` as the
/// kernel cache, and return each load's tunings. Every entry of the first
/// load must select a measured, numerically qualified candidate.
fn prepare_every_entry(
    candidates: &[&str],
    cache: Option<Arc<KernelCache>>,
    loads: usize,
) -> (BackendName, Vec<Vec<TunedEntry>>) {
    let home = std::env::var("HOME").unwrap();
    let path = candidates
        .iter()
        .map(|relative| PathBuf::from(home.clone() + *relative))
        .find(|path| path.exists())
        .unwrap_or_else(|| panic!("none of {candidates:?} exists under {home}"));
    let catalog = std::rc::Rc::new(seismic::Devices::discover(&[]).unwrap());
    let release = ReleaseRate::of_machine(None);
    let selected = platform::select_device(
        &catalog,
        ExecutionPath::Native,
        DeviceRequest::Automatic,
        &release,
    )
    .unwrap_or_else(|error| panic!("no accelerator: {error}"));
    let package = Package::open_without_projector(&path).unwrap();
    let definition = magnitude_family_qwen35::inspect_package(&package).unwrap();
    let limits = ResourceLimits {
        max_launch_rows: 512,
        max_prefill_rows: 512,
        max_launch_slots: 8,
        max_selected_rows: 8,
        max_drafting_slots: 8,
        exported_logits_rows: 0,
        max_images_per_request: 1,
        max_image_cells: 0,
        lookahead: false,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let draft = ExecutionPlanner::prepare(
        &selected,
        &package.manifest(),
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        ExecutionPath::Native,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
    )
    .unwrap();
    let opened = platform::open_selected(
        &catalog,
        draft.device().selector(),
        PlatformConfig {
            graph_cost: None,
            path: ExecutionPath::Native,
        },
    )
    .unwrap();
    // Its stores are read as a load's are once it opens: every judgment
    // Seismic asks of them (tuning's room) follows that reading.
    let reader = DeviceReader::open(std::rc::Rc::new(MachineReading::new(catalog.clone())), release, std::rc::Rc::new(opened.device().clone())).unwrap();
    let (ledgers, reading) = reader.read_opened(DeviceLedgers::open(opened.device(), Arc::new(LoadShape { stores: Vec::new() })));
    // This thread prepares as a load's does: its programs' storage is made
    // under its claim, one change of the ledgers it owns.
    let _owner = ledgers.changes().own();
    let backend = opened.device().backend();
    let mut tunings = Vec::with_capacity(loads);
    for load in 0..loads {
        let began = std::time::Instant::now();
        let demand = ClaimDemand { device: AttestedPrograms::DEVICE_BYTES, ..ClaimDemand::default() };
        let mut programs_claim = ledgers
            .changes()
            .change(|keeping| ledgers.claim_at(&keeping.claims(), &reading, opened.device(), CommittedKind::Load, demand))
            .unwrap_or_else(|short| panic!("the programs' storage is claimed: {short:?}"));
        let programs = programs_claim.allocate(opened.device(), |charges| AttestedPrograms::prepare_draft(
            &draft,
            charges,
            TuningContext {
                definition: &definition,
                weights: &package,
                observer: &UnreportedTuning,
                cache: cache.as_deref(),
                numerical_profile: magnitude_executor::ResolvedNumericalProfile::standard(),
                settings: magnitude_executor::TuningSettings::STANDARD,
            },
            magnitude_executor::UnpreparedUnits::ServeDefaults,
        ))
        .unwrap_or_else(|error| panic!("{error}"));
        let seconds = began.elapsed().as_secs_f64();
        let mut cases = HashSet::new();
        for tuned in programs.tuned() {
            eprintln!(
                "{:.2} s {} [{}] {:?} {:?} ({} measured, {} excluded, {} qualification rejections)",
                tuned.seconds,
                tuned.entry,
                tuned.bindings,
                tuned.origin,
                tuned.overall.params,
                tuned.measured,
                tuned.excluded,
                tuned.rejections
            );
            assert!(
                cases.insert((tuned.entry, tuned.bindings.clone())),
                "{} [{}] was tuned twice",
                tuned.entry,
                tuned.bindings
            );
        }
        eprintln!(
            "{backend:?} {} load {load}: prepared in {seconds:.2} s, {:.2} s tuning {} entries",
            path.file_name().unwrap().to_string_lossy(),
            programs
                .tuned()
                .iter()
                .map(|tuned| tuned.seconds)
                .sum::<f64>(),
            programs.tuned().len()
        );
        tunings.push(programs.tuned().to_vec());
    }
    let unmeasured = tunings[0]
        .iter()
        .filter(|tuned| tuned.measured == 0)
        .map(|tuned| {
            format!(
                "{} [{}]: {:?}",
                tuned.entry, tuned.bindings, tuned.first_rejection
            )
        })
        .collect::<Vec<_>>();
    assert!(unmeasured.is_empty(), "{unmeasured:#?}");
    (backend, tunings)
}

#[test]
#[ignore = "reads the pinned 4B GGUF; needs Metal or CUDA"]
fn the_pinned_4b_tunes_every_entry_once_on_real_weights() {
    prepare_every_entry(&PINNED_4B, None, 1);
}

#[test]
#[ignore = "reads the pinned 35B GGUF; needs Metal or CUDA and ~24 GiB"]
fn the_pinned_35b_tunes_every_entry_once_on_real_weights() {
    prepare_every_entry(&PINNED_35B, None, 1);
}

/// Tuning spec §C and §E4 check 2: the first load with an empty kernel cache
/// searches every unit and stores its result; the second load uses every
/// stored result, choosing the same configurations without forming or
/// measuring anything to tune.
#[test]
#[ignore = "reads the pinned 4B GGUF; needs Metal or CUDA"]
fn the_pinned_4b_uses_stored_tuning_on_its_second_load() {
    let root =
        std::env::temp_dir().join(format!("magnitude-kernel-cache-4b-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let cache = Arc::new(KernelCache::open(root.clone(), DEFAULT_KERNEL_CACHE_BYTES).unwrap());
    let (_, loads) = prepare_every_entry(&PINNED_4B, Some(cache), 2);
    let files = |directory: &str| std::fs::read_dir(root.join(directory)).unwrap().count();
    let (first, second) = (&loads[0], &loads[1]);
    assert!(first
        .iter()
        .all(|tuned| tuned.origin == TuningOrigin::Searched));
    assert_eq!(files("tuning"), first.len());
    assert!(second
        .iter()
        .all(|tuned| tuned.origin == TuningOrigin::Stored
            && tuned.time.forming_seconds == 0.0
            && tuned.time.measuring_seconds == 0.0
            && tuned.time.validating_seconds == 0.0));
    let choices = |load: &[TunedEntry]| {
        load.iter()
            .map(|tuned| (tuned.entry, tuned.bindings.clone(), tuned.overall.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(choices(first), choices(second));
    std::fs::remove_dir_all(root).unwrap();
}
