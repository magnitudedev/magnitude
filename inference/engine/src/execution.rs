//! One production composition root from an admitted manifest to a ready
//! executor domain. Every device-bound value is created inside the numerical
//! worker that runs this.

use crate::error::{
    ArtifactError, InsufficientMemory, LoadError, classify_catalog, classify_plan_on,
    classify_platform,
};
use crate::options::{ExecutionManifest, ResolvedMethod};
use crate::worker::protocol::{LoadProgress, TuningOperation, TuningWork};
use std::cell::RefCell;
use std::collections::BTreeMap;
use magnitude_artifacts::{ArtifactIdentity, Package, PackageIdentity};
use magnitude_batching::Demand;
use magnitude_executor::{
    AllocatedResources, AttestedPrograms, ComponentLoader, DEFAULT_KERNEL_CACHE_BYTES, DeviceReader, MachineReading,
    ExecutionPlan, ExecutionPlanDraft, ExecutorDomain, KernelCache, MemoryBudget, ModelLoadPlan, Operation, ReloadableComponents, RequestId, ReservedResources,
    LoadPools, ResidencyStore, ResidentTarget, ResourceAllocator, ResourceCapacity, ResourceDomainId,
    CatalogError, CatalogFailure, ResourcePlan, ResourcePlanner, StateResourcePlan, SEARCH_VERSION, StateBindings,
    TokenId, TracedWork, TunedEntry, TuningCacheKey, TuningContext, TuningEvent, TuningObserver,
    TuningOrigin, TuningSettings, TuningTrace, UnpreparedUnits, WorkKind,
    memory::{ClaimDemand, ledger::{Claim, CommittedKind, DeviceLedgers, DeviceReading, Held, Ledgers, LoadShape, OpenChange, OpenPoolError, Recorded, Sample, Short}},
    platform::{self, DeviceRequest, OpenedPlatform, PlatformConfig, PlatformError},
};
use magnitude_family_contracts::{HeadHistory, InputLayout, PreparedModelInput, TokenPlan};
#[cfg(test)]
use seismic::BackendName;
use seismic::{Devices, ExecutorSelector};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

/// A constructed executor domain with the facts readiness reports.
pub(crate) struct NativeDomain {
    /// The domain's one right to change its stores' bindings. Declared before
    /// `domain` so store handles drop while `domain`'s ledger owner is alive.
    pub bindings: StateBindings,
    pub plan: ResourcePlan,
    pub device: ExecutorSelector,
    /// Opened device handle reused by `load_mesh_domain` (`P == 1`) without
    /// opening a duplicate platform handle.
    pub opened_device: seismic::Device,
    /// What prices the load again.
    pub pricing: LoadPricing,
    /// Dropped last so its ledger owner and teardown change cover every other
    /// field's drop.
    pub domain: Box<ExecutorDomain>,
}

fn internal(reason: impl Into<String>) -> LoadError {
    LoadError::Internal {
        reason: reason.into(),
    }
}

/// Classify a program preparation / tuning / qualification failure against the
/// live `device`: if the logical device has entered device loss (e.g. Windows
/// TDR during tuning), preserve `LoadError::DeviceLost` so `prepare()` aborts
/// instead of swallowing it and launching a default load into a resetting GPU.
fn catalog_load_error(device: &seismic::Device, error: magnitude_executor::CatalogError) -> LoadError {
    if device.is_lost() {
        return LoadError::DeviceLost {
            reason: error.to_string(),
        };
    }
    LoadError::from(classify_catalog(error))
}

fn open_pool_error(error: OpenPoolError, ledgers: &DeviceLedgers) -> LoadError {
    match error {
        OpenPoolError::Short { purpose, short } => refused(&purpose, short, ledgers),
        OpenPoolError::Internal(reason) => internal(reason),
    }
}

fn plan_load_error(
    error: magnitude_executor::PlanError,
    selected: &platform::SelectedDevice,
) -> LoadError {
    classify_plan_on(error, &selected.reading.topology, &selected.info).into()
}

pub(crate) fn planning_load_error(
    error: crate::planning::ExecutionPlanningError,
    selected: &platform::SelectedDevice,
) -> LoadError {
    match error {
        crate::planning::ExecutionPlanningError::Plan(error) => plan_load_error(error, selected),
        error => internal(error.to_string()),
    }
}

/// Partition shared host-RAM and discrete host-aperture budgets across `ranks`
/// mesh ranks in one process so banked `host_slots` never over-subscribe
/// physical `HostRam` by `P`x or Windows WDDM's shared non-local aperture (#714).
fn partition_mesh_host_budget(budget: MemoryBudget, ranks: usize, is_wddm: bool) -> MemoryBudget {
    budget.partition_for_mesh(ranks, is_wddm)
}

/// Shared check before device opening for all `P >= 1` loads: a load asked to
/// report unprepared units stops before opening any device when no finished
/// `Prepare` marker exists for `manifest` or `manifest.tuning.fresh` is set.
fn prepared_marker_ready(
    manifest: &ExecutionManifest,
    unprepared: UnpreparedUnits,
) -> Result<bool, LoadError> {
    if unprepared != UnpreparedUnits::Report {
        return Ok(true);
    }
    let Some(root) = &manifest.kernel_cache else {
        return Ok(true);
    };
    let cache = KernelCache::open(root.clone(), DEFAULT_KERNEL_CACHE_BYTES)
        .map_err(|error| internal(error.to_string()))?;
    Ok(!manifest.tuning.fresh && cache.prepared(&prepared_key(manifest)?).map_err(internal)?)
}

fn platform_error(error: PlatformError) -> LoadError {
    classify_platform(error).into()
}

/// Construct the executor domain from an admitted manifest, opening and
/// charging nothing a load would not: this is a load, so it reads stored
/// tuning records and searches nothing. Measurement and memory tools call
/// this to drive the domain below the scheduler; with `unprepared` as
/// [`UnpreparedUnits::Report`] it is the load step of
/// [`crate::worker::load_prepared`].
pub fn load_native_domain(
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    unprepared: UnpreparedUnits,
) -> Result<LoadAttempt<(Box<ExecutorDomain>, StateBindings, ResourcePlan)>, LoadError> {
    let catalog = Rc::new(
        Devices::discover_with_limits(&[], manifest.memory_limits.clone())
            .map_err(|error| internal(error.to_string()))?,
    );
    Ok(
        match build(catalog, manifest, package, unprepared, Rc::new(|_| {}))? {
            LoadAttempt::Loaded(built) => {
                LoadAttempt::Loaded(Box::new((built.domain, built.bindings, built.plan)))
            }
            LoadAttempt::Unprepared { planned_prefill_rows } => {
                LoadAttempt::Unprepared { planned_prefill_rows }
            }
        },
    )
}

/// Active runtime inside a [`MeshLoadedDomain`].
///
/// Correct by construction:
/// - `Single` (`P == 1`): untouched single-device `ExecutorDomain` with
///   `CollectiveGroup::Local` and 0 host submission threads.
/// - `Sharded` (`P >= 2`): real per-rank sharded [`magnitude_executor::ShardedMeshExecutor`]
///   with sliced GGUF weights (`1/P` VRAM per GPU), [`magnitude_state::MeshStateStore`],
///   and live `CollectiveGroup` (CUDA `DirectP2p`/`HostStaged` as well as Vulkan/mixed-vendor
///   `HostStaged`; never loads a duplicate unsharded rank-0 model).
pub enum MeshRuntime {
    Single {
        domain: Box<ExecutorDomain>,
        bindings: Box<StateBindings>,
        plan: Box<ResourcePlan>,
        device_group: Box<magnitude_executor::DeviceGroup>,
    },
    Sharded(Box<magnitude_executor::ShardedMeshExecutor>),
}

/// A loaded unified `P >= 1` execution domain pairing its [`MeshRuntime`]
/// with its [`magnitude_executor::MeshShardPlan`], [`magnitude_cost_model::PlacementPlan`],
/// [`magnitude_executor::MeshBudget`], requested KV budget, and measured group links.
pub struct MeshLoadedDomain {
    pub runtime: MeshRuntime,
    pub shard_plan: magnitude_executor::MeshShardPlan,
    pub placement: magnitude_cost_model::PlacementPlan,
    pub budget: magnitude_executor::MeshBudget,
    pub target_kv_budget_bytes: u64,
    pub admitted_history_rows: usize,
    pub measured_group_links:
        std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
    pub device: seismic::ExecutorSelector,
    /// Ordered participating execution devices (`[device]` when `P == 1`,
    /// all active ranks when `P >= 2`).
    pub active_devices: Vec<seismic::ExecutorSelector>,
    /// Number of candidate devices considered by the placement solver.
    pub candidate_count: usize,
    /// Physical interconnect class between the active devices, when `P >= 2`
    /// or when multi-GPU candidates were compared against single-GPU.
    pub interconnect: Option<seismic::InterconnectKind>,
    pub backend: seismic::BackendName,
    pub(crate) pricing: Option<LoadPricing>,
    pub(crate) sharded_pricings: Vec<Option<LoadPricing>>,
}

/// Single-owner admitted history capacity for multi-GPU serving:
/// bounded by `context_limit` (never inflated above `context_limit` when
/// `context_limit < 512`, and never artificially capped by `prefill_tokens * 8`
/// so multi-chunk conversations crossing 4096 tokens work seamlessly).
pub fn admitted_mesh_history_rows(
    context_limit: u64,
    kv_capacity_rows: Option<usize>,
) -> usize {
    let model_limit = (context_limit as usize).max(1);
    match kv_capacity_rows {
        Some(cap) => model_limit.min(cap.max(1)),
        None => model_limit,
    }
}

/// Convert a measured [`seismic_collectives::LinkCurve`] into a cost-model
/// [`magnitude_cost_model::LinkCurve`], preserving both low-latency decode and
/// high-bandwidth prefill regimes and the detected [`seismic::InterconnectKind`].
fn cost_model_link_curve(
    measured: &seismic_collectives::LinkCurve,
) -> magnitude_cost_model::LinkCurve {
    let dec = measured.decode_terms();
    let pre = measured.prefill_terms();
    let dec_bw = if dec.slope() > 0.0 {
        1.0 / dec.slope()
    } else {
        measured.bandwidth_bytes_per_sec()
    };
    let pre_bw = if pre.slope() > 0.0 {
        1.0 / pre.slope()
    } else {
        dec_bw
    };
    let dec_lat = dec.fixed().max(1e-9);
    let pre_lat = pre.fixed().max(1e-9);
    let exposed_host_submit = dec_lat;
    let interconnect = match measured.interconnect() {
        seismic::InterconnectKind::NvLink => magnitude_cost_model::InterconnectKind::NvLink,
        seismic::InterconnectKind::PcieP2p => magnitude_cost_model::InterconnectKind::PcieP2p,
        seismic::InterconnectKind::HostStaged => magnitude_cost_model::InterconnectKind::HostStaged,
    };
    magnitude_cost_model::LinkCurve::two_regime(
        interconnect,
        seismic_collectives::LOW_LATENCY_THRESHOLD_BYTES as u64,
        magnitude_cost_model::LinkRegime::new(dec_lat, dec_bw),
        magnitude_cost_model::LinkRegime::new(pre_lat, pre_bw),
        exposed_host_submit,
    )
}

pub(crate) use crate::planning::{
    candidate_mesh_groups, sharded_mesh_unsupported_feature,
};

/// Measure candidate ordered groups and install every actually measured group
/// key into `group_links`. Under `auto_mesh`, a failed probe on one subset
/// (e.g. a 3-GPU group containing one incompatible device) is logged and
/// skipped so viable subsets (e.g. `[0, 1]`) remain available to placement.
fn collect_measured_group_links<F>(
    device_count: usize,
    auto_mesh: bool,
    mut measure_group: F,
) -> Result<std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>, LoadError>
where
    F: FnMut(&[usize]) -> Result<Option<magnitude_cost_model::LinkCurve>, LoadError>,
{
    let mut out = std::collections::BTreeMap::new();
    for group in candidate_mesh_groups(device_count, auto_mesh) {
        match measure_group(&group) {
            Ok(Some(curve)) => {
                // Install ONLY the actually measured ordered key; never alias an
                // unmeasured reverse device ordering as if it were measured.
                out.insert(group, curve);
            }
            Ok(None) => {}
            Err(err) if auto_mesh => {
                tracing::warn!(
                    ?group,
                    error = %err,
                    "skipping AutoMesh candidate group after link measurement failure"
                );
            }
            Err(err) => return Err(err),
        }
    }
    Ok(out)
}

/// Discover the peer interconnect kind from `catalog.topology()` and measure
/// real ordered group [`magnitude_cost_model::LinkCurve`]s on the candidate
/// devices via [`seismic_collectives::measure_links`] (or host-staged probes).
///
/// Persists measured link records under `manifest.kernel_cache` when present
/// (`mesh_links.json`) so subsequent loads reuse cached measurements in <1 ms.
/// Open a sharded mesh device embedded in [`Ledgers::process()`] (matching
/// [`platform::open_selected`]) so `device.memory.embedded == true` and any
/// unledgered [`seismic::Charges::tally`] bypass panics immediately by
/// construction.
fn open_sharded_device(
    catalog: &Devices,
    sel: &platform::SelectedDevice,
) -> Result<seismic::Device, LoadError> {
    let id = sel.info.id();
    let stores = Ledgers::process().stores(catalog.reached_stores(id));
    catalog
        .open_in(
            id,
            seismic::DeviceOptions {
                artifacts: None,
                graph_cost: Some(sel.graph_cost.cost()),
            },
            stores,
        )
        .map_err(|e| platform_error(PlatformError::Open(e)))
}

pub fn discover_and_measure_group_links(
    catalog: &Devices,
    manifest: &ExecutionManifest,
    selected: &[magnitude_executor::platform::SelectedDevice],
    opened_devices: &[seismic::Device],
) -> Result<std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>, LoadError> {
    if selected.len() < 2 || sharded_mesh_unsupported_feature(&manifest.definition).is_some() {
        return Ok(std::collections::BTreeMap::new());
    }
    if opened_devices.len() != selected.len() {
        return Err(internal(format!(
            "mesh link probe device count {} differs from selected count {}",
            opened_devices.len(),
            selected.len()
        )));
    }
    let auto_mesh = matches!(
        manifest.device_selection,
        crate::options::DeviceSelection::AutoMesh { .. }
    );
    let topology = catalog.topology();
    let options = seismic_collectives::MeasureLinksOptions {
        measure_directed_pairs: false,
        ..seismic_collectives::MeasureLinksOptions::default()
    };
    let file_store = manifest.kernel_cache.as_deref().map(|cache_dir| {
        let store_path = cache_dir.join("mesh_links");
        seismic::measure::JsonFileStore::scoped_unobtainable(
            &store_path,
            magnitude_executor::executor_build(),
        )
    });
    let held_store = seismic::measure::HeldStore::default();

    collect_measured_group_links(selected.len(), auto_mesh, |group| {
        let sub_selected: Vec<magnitude_executor::platform::SelectedDevice> =
            group.iter().map(|&i| selected[i].clone()).collect();
        let sub_opened: Vec<seismic::Device> =
            group.iter().map(|&i| opened_devices[i].clone()).collect();
        if !sub_selected
            .iter()
            .all(|s| s.info.backend() == seismic::BackendName::Cuda)
        {
            return measure_host_staged_group_link_curve(catalog, &sub_opened);
        }

        // Discover peer interconnect class from topology transfer paths where BOTH
        // endpoints and the copy executor belong to this subset.
        let interconnect = mesh_peer_interconnect(&topology, &sub_selected);
        let mut participants = Vec::with_capacity(sub_selected.len());
        for (pos, (sel, dev)) in sub_selected.iter().zip(&sub_opened).enumerate() {
            let ordinal = dev.cuda_ordinal().ok_or_else(|| {
                internal(format!(
                    "candidate rank {} (device {}) is not an opened CUDA device",
                    pos, group[pos]
                ))
            })?;
            participants.push(seismic_collectives::LinkParticipant {
                ordinal,
                identity: sel.identity.clone(),
            });
        }

        let measured = if let Some(store) = file_store.as_ref() {
            seismic_collectives::measure_links(&participants, interconnect, store, &options)
                .map_err(|e| internal(format!("measure mesh links: {e}")))?
        } else {
            seismic_collectives::measure_links(&participants, interconnect, &held_store, &options)
                .map_err(|e| internal(format!("measure mesh links: {e}")))?
        };
        let ordered_ids: Vec<seismic::Identity> =
            participants.iter().map(|p| p.identity.clone()).collect();
        Ok(measured.group(&ordered_ids).map(cost_model_link_curve))
    })
}

fn peer_interconnect_over_paths(
    paths: impl Iterator<
        Item = (
            seismic::StoreId,
            seismic::StoreId,
            seismic::ExecutorId,
            Option<seismic::InterconnectKind>,
        ),
    >,
    selected_ids: &[seismic::ExecutorId],
    selected_stores: &[seismic::StoreId],
) -> seismic::InterconnectKind {
    let mut interconnect = seismic::InterconnectKind::HostStaged;
    for (from, to, by, kind) in paths {
        if from != to
            && selected_stores.contains(&from)
            && selected_stores.contains(&to)
            && selected_ids.contains(&by)
        {
            if let Some(kind) = kind {
                interconnect = match (interconnect, kind) {
                    (seismic::InterconnectKind::NvLink, _)
                    | (_, seismic::InterconnectKind::NvLink) => seismic::InterconnectKind::NvLink,
                    (seismic::InterconnectKind::PcieP2p, _)
                    | (_, seismic::InterconnectKind::PcieP2p) => {
                        seismic::InterconnectKind::PcieP2p
                    }
                    _ => seismic::InterconnectKind::HostStaged,
                };
            }
        }
    }
    interconnect
}

fn mesh_peer_interconnect_for(
    topology: &seismic::DeviceTopology,
    selected_ids: &[seismic::ExecutorId],
    selected_stores: &[seismic::StoreId],
) -> seismic::InterconnectKind {
    peer_interconnect_over_paths(
        topology
            .transfer_paths()
            .iter()
            .map(|p| (p.from(), p.to(), p.by(), p.interconnect())),
        selected_ids,
        selected_stores,
    )
}

fn mesh_peer_interconnect(
    topology: &seismic::DeviceTopology,
    selected: &[magnitude_executor::platform::SelectedDevice],
) -> seismic::InterconnectKind {
    let selected_ids: Vec<seismic::ExecutorId> = selected.iter().map(|s| s.info.id()).collect();
    let selected_stores: Vec<seismic::StoreId> = selected
        .iter()
        .filter_map(|s| {
            s.info
                .paths(seismic::Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .map(seismic::AccessPath::store)
        })
        .collect();
    mesh_peer_interconnect_for(topology, &selected_ids, &selected_stores)
}

#[derive(Debug)]
enum HostStagedProbeError {
    Unsupported,
    Failed(String),
}

fn measure_host_staged_samples_with<F>(
    probe_bytes: &[usize],
    mut run_probe: F,
) -> Result<Option<magnitude_cost_model::LinkCurve>, LoadError>
where
    F: FnMut(usize) -> Result<f64, HostStagedProbeError>,
{
    let mut samples: Vec<(usize, f64)> = Vec::with_capacity(probe_bytes.len());
    for &payload_bytes in probe_bytes {
        match run_probe(payload_bytes) {
            Ok(seconds) => samples.push((payload_bytes, seconds)),
            Err(HostStagedProbeError::Unsupported) => return Ok(None),
            Err(HostStagedProbeError::Failed(reason)) => return Err(internal(reason)),
        }
    }
    let fitted = seismic_collectives::LinkCurve::fit(
        seismic::InterconnectKind::HostStaged,
        &samples,
    )
    .map_err(|e| {
        internal(format!(
            "fit host-staged link curve from {} samples: {e}",
            samples.len()
        ))
    })?;
    Ok(Some(cost_model_link_curve(&fitted)))
}

fn classify_probe_tensor_error(stage: &str, payload_bytes: usize, error: seismic::TensorError) -> HostStagedProbeError {
    match error {
        seismic::TensorError::UnsupportedRepresentation { .. } => HostStagedProbeError::Unsupported,
        _ => HostStagedProbeError::Failed(format!(
            "host-staged link probe {stage} failed at {payload_bytes} bytes: {error}"
        )),
    }
}

fn classify_probe_collective_error(
    payload_bytes: usize,
    error: seismic_collectives::CollectiveError,
) -> HostStagedProbeError {
    match error {
        seismic_collectives::CollectiveError::InvalidParticipant(_)
        | seismic_collectives::CollectiveError::DuplicateParticipant { .. }
        | seismic_collectives::CollectiveError::RankCountMismatch { .. } => {
            HostStagedProbeError::Unsupported
        }
        _ => HostStagedProbeError::Failed(format!(
            "host-staged link probe collective reduce failed at {payload_bytes} bytes: {error}"
        )),
    }
}

/// Measure a real two-regime `HostStaged` [`magnitude_cost_model::LinkCurve`]
/// for non-CUDA or mixed-vendor (`CUDA + Vulkan`, `Vulkan`, `Metal`, `CPU`)
/// device groups via [`magnitude_executor::DeviceGroup::from_devices`].
///
/// Returns `Ok(None)` when the device pair does not support the probe transfer
/// or collective, `Err(LoadError)` on D2H/reduce/H2D/allocation/fit failure,
/// and never fabricates a fallback curve on failure.
fn measure_host_staged_group_link_curve(
    catalog: &Devices,
    opened_devices: &[seismic::Device],
) -> Result<Option<magnitude_cost_model::LinkCurve>, LoadError> {
    use seismic_collectives::{CollectiveDType, ReduceWriteMode};

    const PROBE_BYTES: &[usize] = &[8 * 1024, 64 * 1024, 512 * 1024, 2 * 1024 * 1024];
    const TIMED_ITERS: usize = 3;

    let mut group = magnitude_executor::DeviceGroup::from_devices(opened_devices.to_vec())
        .map_err(|e| internal(format!("construct host-staged collective group: {e}")))?;

    let mut charges: Vec<seismic::Charges> = Vec::with_capacity(opened_devices.len());
    for dev in opened_devices {
        let unread = DeviceLedgers::open(dev, Arc::new(LoadShape { stores: Vec::new() }));
        let sample = Sample::settled(unread.changes(), dev, Instant::now, || {
            catalog.device_status(dev)
        });
        let (ledgers, _reading) = unread.read(dev, &sample);
        charges.push(ledgers.growing_charges(dev, CommittedKind::Measurement));
    }

    measure_host_staged_samples_with(PROBE_BYTES, |payload_bytes| {
        let count = payload_bytes / 4;
        let mut tensors = Vec::with_capacity(opened_devices.len());
        for c in &charges {
            let t = seismic::Tensor::zeros(c, seismic::Element::f32(), &[count as u64])
                .map_err(|e| classify_probe_tensor_error("buffer allocation", payload_bytes, e))?;
            tensors.push(t);
        }

        let mut dst_bufs: Vec<Vec<u8>> = vec![vec![0u8; payload_bytes]; opened_devices.len()];
        let mut iter_secs = Vec::with_capacity(TIMED_ITERS);

        for iter in 0..=TIMED_ITERS {
            let start = std::time::Instant::now();
            let mut partials: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
            for t in &tensors {
                let bytes = t
                    .read_to_host()
                    .map_err(|e| classify_probe_tensor_error("D2H transfer", payload_bytes, e))?;
                partials.push(bytes);
            }
            let partial_refs: Vec<&[u8]> = partials.iter().map(|b| b.as_slice()).collect();
            let mut dst_refs: Vec<&mut [u8]> =
                dst_bufs.iter_mut().map(|b| b.as_mut_slice()).collect();
            group
                .collectives_mut()
                .all_reduce_host_slices_with_mode(
                    CollectiveDType::F32,
                    count,
                    &partial_refs,
                    &mut dst_refs,
                    ReduceWriteMode::OverwriteDst,
                )
                .map_err(|e| classify_probe_collective_error(payload_bytes, e))?;
            for (t, dst) in tensors.iter_mut().zip(&dst_bufs) {
                t.write_from_host(dst)
                    .map_err(|e| classify_probe_tensor_error("H2D transfer", payload_bytes, e))?;
            }
            if iter > 0 {
                iter_secs.push(start.elapsed().as_secs_f64().max(1e-9));
            }
        }
        iter_secs.sort_by(|a, b| a.total_cmp(b));
        Ok(iter_secs[iter_secs.len() / 2])
    })
}

struct CountingTuningObserver {
    stored: std::sync::atomic::AtomicUsize,
    searched: std::sync::atomic::AtomicUsize,
    unprepared: std::sync::atomic::AtomicUsize,
    optional_active_start: std::sync::Mutex<Option<Instant>>,
    optional_elapsed: std::sync::Mutex<std::time::Duration>,
}

impl CountingTuningObserver {
    fn new() -> Self {
        Self {
            stored: std::sync::atomic::AtomicUsize::new(0),
            searched: std::sync::atomic::AtomicUsize::new(0),
            unprepared: std::sync::atomic::AtomicUsize::new(0),
            optional_active_start: std::sync::Mutex::new(None),
            optional_elapsed: std::sync::Mutex::new(std::time::Duration::ZERO),
        }
    }

    fn finish_optional_window(&self) {
        let mut active = self
            .optional_active_start
            .lock()
            .expect("optional window lock");
        if let Some(began) = active.take() {
            let mut elapsed = self.optional_elapsed.lock().expect("optional elapsed lock");
            *elapsed += began.elapsed();
        }
    }

    fn optional_search_elapsed(&self) -> std::time::Duration {
        self.finish_optional_window();
        *self.optional_elapsed.lock().expect("optional elapsed lock")
    }

    fn counts(&self) -> (usize, usize, usize) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.stored.load(Relaxed),
            self.searched.load(Relaxed),
            self.unprepared.load(Relaxed),
        )
    }
}

impl TuningObserver for CountingTuningObserver {
    fn event(&self, event: &TuningEvent) {
        use std::sync::atomic::Ordering::Relaxed;
        match event {
            TuningEvent::Compiling { .. }
            | TuningEvent::Mandatory { .. }
            | TuningEvent::Untuned { .. }
            | TuningEvent::Budget(_) => {
                self.finish_optional_window();
            }
            TuningEvent::Progress { .. }
            | TuningEvent::Started { .. }
            | TuningEvent::Stage(_)
            | TuningEvent::Published { .. } => {
                let mut active = self
                    .optional_active_start
                    .lock()
                    .expect("optional window lock");
                if active.is_none() {
                    *active = Some(Instant::now());
                }
            }
            TuningEvent::Finished(entry) => match entry.origin {
                TuningOrigin::Stored => {
                    self.stored.fetch_add(1, Relaxed);
                }
                TuningOrigin::Searched => {
                    self.searched.fetch_add(1, Relaxed);
                }
            },
            TuningEvent::Unprepared { .. } => {
                self.unprepared.fetch_add(1, Relaxed);
            }
            _ => {}
        }
    }
}

fn descriptor_scale_grid(
    desc: &magnitude_family_contracts::WeightDescriptor,
) -> Option<seismic::Grid> {
    desc.transforms.iter().find_map(|t| match t {
        magnitude_family_contracts::ImportTransform::ScaleBlocks { tile, codes, .. } => {
            let scale = match codes {
                magnitude_family_contracts::ScaleCodes::F32 => seismic::GridScale::F32,
                magnitude_family_contracts::ScaleCodes::Ue8m0 => seismic::GridScale::E8m0,
            };
            Some(seismic::Grid { tile: *tile, scale })
        }
        _ => None,
    })
}

/// Resolve the required K-axis alignments (`lcm` across layers) for
/// `ExpertDown`, `SharedDown`, and `RecurrentOutput` from the target artifact's
/// actual encodings.
fn resolve_mesh_k_aligns(
    definition: &magnitude_family_contracts::ModelDefinition,
    target_artifact: &magnitude_artifacts::gguf::GgufArtifact,
) -> (u64, u64, u64) {
    let mut expert_align = 1u64;
    let mut shared_align = 1u64;
    let mut recurrent_align = 1u64;
    let mut saw_expert = false;
    let mut saw_shared = false;
    let mut saw_recurrent = false;
    for block in &definition.decoder.blocks {
        for sublayer in &block.sublayers {
            match &sublayer.op {
                magnitude_family_contracts::Operator::RoutedFfn(routed) => {
                    if let Ok(info) = target_artifact.tensor(&routed.expert_down.name) {
                        let a = magnitude_executor::mesh::k_align_for(
                            info.encoding,
                            descriptor_scale_grid(&routed.expert_down),
                        );
                        expert_align = magnitude_executor::mesh::lcm(expert_align, a);
                        saw_expert = true;
                    }
                    if let Some(shared) = &routed.shared {
                        if let Ok(info) = target_artifact.tensor(&shared.down.name) {
                            let a = magnitude_executor::mesh::k_align_for(
                                info.encoding,
                                descriptor_scale_grid(&shared.down),
                            );
                            shared_align = magnitude_executor::mesh::lcm(shared_align, a);
                            saw_shared = true;
                        }
                    }
                }
                magnitude_family_contracts::Operator::GatedDelta(delta) => {
                    if let Ok(info) = target_artifact.tensor(&delta.output.name) {
                        let a = magnitude_executor::mesh::k_align_for(
                            info.encoding,
                            descriptor_scale_grid(&delta.output),
                        );
                        recurrent_align = magnitude_executor::mesh::lcm(recurrent_align, a);
                        saw_recurrent = true;
                    }
                }
                _ => {}
            }
        }
    }
    (
        if saw_expert {
            expert_align
        } else {
            magnitude_executor::mesh::UNIVERSAL_K_ALIGN
        },
        if saw_shared {
            shared_align
        } else {
            magnitude_executor::mesh::UNIVERSAL_K_ALIGN
        },
        if saw_recurrent {
            recurrent_align
        } else {
            magnitude_executor::mesh::UNIVERSAL_K_ALIGN
        },
    )
}

/// Load a real `P >= 2` [`magnitude_executor::ShardedMeshExecutor`] directly
/// from an explicit [`magnitude_cost_model::PlacementPlan`] and ordered
/// `devices` (`len == P`).
///
/// Uses each opened device's **actual** CUDA ordinal (`Device::cuda_ordinal()`)
/// so reversed or non-contiguous selections (e.g. `[GPU1, GPU0]`) preserve
/// exact hardware rank ordering in `CollectiveGroup::Cuda`.
type StagedRankEntry = (
    usize,
    seismic::Device,
    Box<magnitude_executor::platform::SelectedDevice>,
    Box<magnitude_executor::ExecutionPlanDraft>,
    Box<magnitude_executor::ExecutionPlanDraft>,
    Box<magnitude_family_contracts::ModelDefinition>,
    Box<ModelLoadPlan>,
);

struct StagedShardedMesh {
    shard_plan: magnitude_executor::MeshShardPlan,
    staged_ranks: Vec<StagedRankEntry>,
    readout_vocabs: Vec<magnitude_executor::RankReadoutVocab>,
    max_rows: u64,
    numerical_profile: magnitude_executor::ResolvedNumericalProfile,
    kernel_cache: Option<Arc<magnitude_executor::KernelCache>>,
}

struct UnstaffOnDrop(Vec<seismic::Device>);

impl Drop for UnstaffOnDrop {
    fn drop(&mut self) {
        for dev in &self.0 {
            dev.staff(None);
        }
    }
}

/// Resolve whether `manifest` admits a Rank-0 speculative drafter on `P >= 2`
/// and return `(head_enabled, rank0_planned_method)`.
///
/// Embedded MTP (`HeadHistory::Own` -> `NativeHeadProgram`) and separate
/// block-diffusion drafters (`DFlash` / `DSpark` -> `NativeDraftProgram`) keep
/// their own `head_state` on Rank 0 and are admitted. Separate-file MTP reading
/// unsharded target KV (`HeadHistory::Target` -> `NativeSharedHeadProgram`) is
/// explicitly capped to `PlannedMethod::Plain`.
fn admitted_sharded_drafter_method_for(
    method: ResolvedMethod,
    draft_policy: Option<crate::options::DraftPolicy>,
    has_head: bool,
    has_draft: bool,
) -> (bool, magnitude_executor::PlannedMethod) {
    let widths = match draft_policy {
        Some(crate::options::DraftPolicy::Fixed(budget)) => {
            magnitude_executor::DraftWidths::Fixed(budget.generated as u8)
        }
        Some(crate::options::DraftPolicy::Adaptive) | None => {
            magnitude_executor::DraftWidths::Adaptive
        }
    };
    match method {
        ResolvedMethod::Plain => (false, magnitude_executor::PlannedMethod::Plain),
        ResolvedMethod::Mtp {
            history: HeadHistory::Target,
            ..
        } => (false, magnitude_executor::PlannedMethod::Plain),
        ResolvedMethod::Mtp {
            history: HeadHistory::Own,
            greedy_proposals,
            sampled_proposals,
        } if has_head => (
            true,
            magnitude_executor::PlannedMethod::Mtp {
                greedy_proposals,
                sampled_proposals,
                widths,
            },
        ),
        ResolvedMethod::DFlash { proposals } if has_draft => (
            true,
            magnitude_executor::PlannedMethod::DFlash { proposals, widths },
        ),
        _ => (false, magnitude_executor::PlannedMethod::Plain),
    }
}

pub(crate) fn admitted_sharded_drafter_method(
    manifest: &ExecutionManifest,
) -> (bool, magnitude_executor::PlannedMethod) {
    admitted_sharded_drafter_method_for(
        manifest.model.method,
        manifest.model.draft_policy,
        manifest.definition.head.is_some(),
        manifest.definition.draft.is_some(),
    )
}

#[inline(never)]
#[allow(clippy::large_stack_frames)]
fn stage_sharded_mesh_ranks(
    catalog: &Devices,
    manifest: &ExecutionManifest,
    package: &Package,
    placement: &magnitude_cost_model::PlacementPlan,
    devices: Vec<seismic::Device>,
) -> Result<StagedShardedMesh, LoadError> {
    let p = devices.len();
    if p < 2 {
        return Err(internal(format!(
            "sharded mesh requires P >= 2 devices, got {p}"
        )));
    }
    let (expert_k_align, shared_k_align, recurrent_k_align) =
        resolve_mesh_k_aligns(&manifest.definition, package.target());
    let mut shard_plan =
        magnitude_executor::MeshShardPlan::from_definition_with_k_align_for_streamed(
            &manifest.definition,
            placement,
            expert_k_align,
            shared_k_align,
            recurrent_k_align,
            placement.streamed_experts,
        )
        .map_err(internal)?;

    let (drafter_admitted, rank0_method) = admitted_sharded_drafter_method(manifest);
    let image_cells = magnitude_executor::image_cell_limit(&manifest.definition, magnitude_executor::MAX_IMAGE_CELLS)
        .map_err(|error| internal(error.to_string()))?;
    let max_rows = manifest
        .service
        .prefill_tokens()
        .max(64)
        .max(magnitude_executor::image_launch_rows(&manifest.definition, image_cells)) as u64;
    let numerical_profile = numerical_profile(manifest)?;
    let kernel_cache = open_kernel_cache(manifest)?;
    let needs_bank_planning = placement.streamed_experts
        || manifest.model.weight_bound.is_some()
        || matches!(manifest.plan_form, Some(magnitude_executor::PlanForm::Streamed));
    let rank_plan_form = manifest.plan_form.or_else(|| {
        placement
            .streamed_experts
            .then_some(magnitude_executor::PlanForm::Streamed)
    });

    // Per-rank unbanked draft preparation (`ExecutionPlanner::prepare`), clamp
    // vocab, slice each rank's `ModelLoadPlan` against `shard_plan` FIRST so
    // bounded `Whole` / `plan_banked` admission judges each rank's actual
    // sliced weight demand (not the full unsliced model), then reconcile
    // streamed banks via `MeshShardPlan::reconcile_streamed_bank` and, only if
    // streamed banks are active, re-slice and size the reconciled streamed bank
    // against each rank's sliced non-banked weights.
    let mut prepared_drafts = Vec::with_capacity(p);
    for (rank, device) in devices.into_iter().enumerate() {
        let selected = Box::new(
            platform::select_device(
                catalog,
                manifest.path,
                DeviceRequest::Selector(device.info().selector()),
                &manifest.release,
            )
            .map_err(platform_error)?,
        );
        let rank_budget = partition_mesh_host_budget(
            MemoryBudget::of_selected_stable(&selected).map_err(|e| plan_load_error(e, &selected))?,
            p,
            selected.info.is_wddm(),
        );
        let vision = rank == 0 && manifest.definition.vision.is_some();
        let head = rank == 0 && drafter_admitted;
        let rank_method = if head {
            rank0_method
        } else {
            magnitude_executor::PlannedMethod::Plain
        };
        let rank_def: std::borrow::Cow<'_, magnitude_family_contracts::ModelDefinition> =
            if rank > 0
                && (manifest.definition.vision.is_some()
                    || manifest.definition.head.is_some()
                    || manifest.definition.draft.is_some())
            {
                let mut stripped = manifest.definition.clone();
                stripped.vision = None;
                stripped.head = None;
                stripped.draft = None;
                std::borrow::Cow::Owned(stripped)
            } else {
                std::borrow::Cow::Borrowed(&manifest.definition)
            };
        let mut rank_limits =
            magnitude_executor::mesh::default_sharded_limits_for_method(max_rows, rank_method);
        if vision {
            let image_cells = magnitude_executor::image_cell_limit(
                &manifest.definition,
                magnitude_executor::max_image_cells(selected.info.backend()),
            )
            .map_err(|e| plan_load_error(e, &selected))?;
            rank_limits.max_image_cells = image_cells;
            rank_limits.max_images_per_request = magnitude_artifacts::MAX_IMAGES_PER_REQUEST;
        }
        let base_draft = Box::new(
            magnitude_executor::ExecutionPlanner::prepare(
                &selected,
                &manifest.package,
                &rank_def,
                magnitude_executor::ComponentSelection { head, vision },
                manifest.path,
                rank_method,
                manifest.model.kv_codec,
                rank_limits,
            )
            .map_err(|e| plan_load_error(e, &selected))?,
        );
        prepared_drafts.push((device, selected, rank_budget, base_draft));
    }

    let output_role = magnitude_family_contracts::WeightRole {
        scope: magnitude_family_contracts::WeightScope::Target,
        kind: magnitude_family_contracts::WeightKind::Output,
    };
    if let Some(output_weight) = prepared_drafts[0]
        .3
        .load()
        .weights()
        .find(|w| w.role == output_role)
    {
        if let Some(&actual_vocab) = output_weight.shape.first() {
            shard_plan.clamp_vocab(actual_vocab);
        }
    }
    shard_plan
        .verify_prefill_decode_coverage(manifest.service.prefill_tokens() as u64, 1)
        .map_err(internal)?;

    let target_artifact = package.target();
    let resolve_encoding = |w: &magnitude_executor::WeightPlan| -> Result<
        (magnitude_artifacts::gguf::Encoding, Option<seismic::Grid>),
        magnitude_executor::PlanError,
    > {
        let info = target_artifact
            .tensor(&w.descriptor.name)
            .map_err(|e| magnitude_executor::PlanError::ResourcePlanning(e.to_string()))?;
        Ok((info.encoding, descriptor_scale_grid(&w.descriptor)))
    };

    // Slice each rank BEFORE bounded Whole / bank planning so admission judges
    // rank-local sliced weight demand rather than the full unsliced model.
    let mut pre_reconcile = Vec::with_capacity(p);
    for (rank, (device, selected, rank_budget, base_draft)) in
        prepared_drafts.into_iter().enumerate()
    {
        let sharded_def = Box::new(
            magnitude_executor::mesh::shard_model_definition(
                &manifest.definition,
                &shard_plan,
                rank,
            )
            .map_err(internal)?,
        );
        let sharded_load = Box::new(
            base_draft
                .load()
                .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
                .map_err(|e| plan_load_error(e, &selected))?,
        );
        let (resident_draft, planned_draft, planned_load) = if needs_bank_planning {
            let mut rank_manifest = manifest.clone();
            rank_manifest.definition = (*sharded_def).clone();
            // Pin every rank's bank planning to the shared `chunk_rows` so
            // single-rank `promote_streamed_prefill` never inflates one rank's
            // scratch or disagrees on `pass` / `pass_experts_shared` across ranks.
            rank_manifest.service.prefill =
                magnitude_scheduler::PrefillAllowance::Explicit(manifest.service.prefill_tokens());
            let sharded_resident_draft = (*base_draft)
                .clone()
                .with_sharded_load(&sharded_def, (*sharded_load).clone())
                .map_err(|e| plan_load_error(e, &selected))?;
            let resident_copy = Box::new(sharded_resident_draft.clone());
            let (charged, _) = crate::planning::plan_banked::<
                magnitude_executor::AssessmentMemoryCharge,
            >(
                &rank_manifest,
                &selected,
                sharded_resident_draft,
                rank_plan_form,
                &rank_budget,
            )
            .map_err(|e| planning_load_error(e, &selected))?;
            let planned = Box::new(charged.into_draft());
            let load = Box::new(planned.load().clone());
            (resident_copy, planned, load)
        } else {
            let unbanked = Box::new((*base_draft).clone());
            (Box::new((*unbanked).clone()), unbanked, sharded_load)
        };
        pre_reconcile.push((
            rank,
            device,
            selected,
            rank_budget,
            base_draft,
            resident_draft,
            planned_draft,
            sharded_def,
            planned_load,
        ));
    }

    let mut rank_has_bank: Vec<bool> = pre_reconcile
        .iter()
        .map(|(_, _, _, _, _, _, _, _, planned_load)| planned_load.expert_bank().is_some())
        .collect();
    let any_banked = rank_has_bank.iter().any(|&b| b);
    let all_banked = rank_has_bank.iter().all(|&b| b);
    // If bounded/auto bank planning placed some ranks (e.g. rank 0 carrying
    // drafter/vision) into a streamed `ExpertBank` while a lighter peer rank
    // fit `Whole`, uniformly promote non-banked ranks to `PlanForm::Streamed`
    // before reconciling `shard_plan` rather than failing on mixed ranks.
    if needs_bank_planning
        && any_banked
        && !all_banked
        && !matches!(manifest.plan_form, Some(magnitude_executor::PlanForm::Whole))
    {
        for (
            idx,
            (_, _, selected, rank_budget, _, resident_draft, planned_draft, sharded_def, planned_load),
        ) in pre_reconcile.iter_mut().enumerate()
        {
            if !rank_has_bank[idx] {
                let mut rank_manifest = manifest.clone();
                rank_manifest.definition = (**sharded_def).clone();
                rank_manifest.service.prefill =
                    magnitude_scheduler::PrefillAllowance::Explicit(manifest.service.prefill_tokens());
                let (charged, _) = crate::planning::plan_banked::<
                    magnitude_executor::AssessmentMemoryCharge,
                >(
                    &rank_manifest,
                    selected,
                    (**resident_draft).clone(),
                    Some(magnitude_executor::PlanForm::Streamed),
                    rank_budget,
                )
                .map_err(|e| planning_load_error(e, selected))?;
                let promoted = Box::new(charged.into_draft());
                *planned_load = Box::new(promoted.load().clone());
                *planned_draft = promoted;
                rank_has_bank[idx] = planned_load.expert_bank().is_some();
            }
        }
    }
    shard_plan
        .reconcile_streamed_bank(placement, &rank_has_bank)
        .map_err(internal)?;

    let mut staged_ranks = Vec::with_capacity(p);
    for (
        rank,
        device,
        selected,
        rank_budget,
        unbanked_base_draft,
        mut resident_draft,
        mut planned_draft,
        mut sharded_def,
        mut sharded_load,
    ) in pre_reconcile
    {
        if needs_bank_planning && any_banked && !placement.streamed_experts {
            // `reconcile_streamed_bank` switched experts to full-width disjoint
            // streamed EP and pinned shared experts to rank 0; re-slice from the
            // original unbanked draft against the reconciled `shard_plan` and
            // re-size the bank.
            sharded_def = Box::new(
                magnitude_executor::mesh::shard_model_definition(
                    &manifest.definition,
                    &shard_plan,
                    rank,
                )
                .map_err(internal)?,
            );
            let reconciled_load = unbanked_base_draft
                .load()
                .sliced_for_rank(&shard_plan, rank, &resolve_encoding)
                .map_err(|e| plan_load_error(e, &selected))?;
            let mut rank_manifest = manifest.clone();
            rank_manifest.definition = (*sharded_def).clone();
            rank_manifest.service.prefill =
                magnitude_scheduler::PrefillAllowance::Explicit(manifest.service.prefill_tokens());
            let re_form = if sharded_load.expert_bank().is_some_and(|b| !b.whole()) {
                // Preserve streamed bank form committed in `reconcile_streamed_bank`
                // so rank `sharded_load` never silently drops its `ExpertBank`
                // after non-owner ranks drop shared experts.
                Some(magnitude_executor::PlanForm::Streamed)
            } else {
                manifest.plan_form
            };
            let sharded_resident_draft = unbanked_base_draft
                .with_sharded_load(&sharded_def, reconciled_load)
                .map_err(|e| plan_load_error(e, &selected))?;
            resident_draft = Box::new(sharded_resident_draft.clone());
            let (re_charged, _) = crate::planning::plan_banked::<
                magnitude_executor::AssessmentMemoryCharge,
            >(
                &rank_manifest,
                &selected,
                sharded_resident_draft,
                re_form,
                &rank_budget,
            )
            .map_err(|e| planning_load_error(e, &selected))?;
            let re_draft = re_charged.into_draft();
            sharded_load = Box::new(re_draft.load().clone());
            planned_draft = Box::new(re_draft);
        }
        staged_ranks.push((
            rank,
            device,
            selected,
            resident_draft,
            planned_draft,
            sharded_def,
            sharded_load,
        ));
    }

    let output_plan_refs: Vec<&magnitude_executor::WeightPlan> = staged_ranks
        .iter()
        .map(|(rank, _, _, _, _, _, sharded_load)| {
            sharded_load
                .weights()
                .find(|w| w.role == output_role)
                .ok_or_else(|| internal(format!("rank {rank} missing Target Output weight plan")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (_, readout_vocabs) = magnitude_executor::resolve_readout_vocab(
        &mut shard_plan,
        &output_plan_refs,
        |r, start, end| {
            output_plan_refs[r]
                .resident
                .can_slice_leading(&output_plan_refs[r].shape, start, end)
        },
    )
    .map_err(internal)?;

    Ok(StagedShardedMesh {
        shard_plan,
        staged_ranks,
        readout_vocabs,
        max_rows,
        numerical_profile,
        kernel_cache,
    })
}

/// Compute the remaining optional search allowance for `rank` given one shared
/// `total_budget` across the mesh (`optional_spent` excludes mandatory canonical
/// compilation during `census`). Returns `None` once the shared budget is
/// exhausted before a subsequent rank (`rank > 0`).
fn remaining_sharded_search_budget(
    rank: usize,
    total_budget: std::time::Duration,
    optional_spent: std::time::Duration,
) -> Option<std::time::Duration> {
    if rank > 0 && optional_spent >= total_budget {
        None
    } else {
        Some(total_budget.saturating_sub(optional_spent))
    }
}

/// Search and publish auto-tuned kernel records for every sharded rank's draft
/// into `manifest.kernel_cache`.
///
/// Shares [`stage_sharded_mesh_ranks`] with [`load_sharded_mesh_executor`] so
/// searched `(K, N)` sharded shapes match serving keys by construction. On
/// symmetric devices, rank 0 publishes every shared unit and subsequent ranks
/// hit `TuningOrigin::Stored`, only searching any asymmetric tail shape.
#[inline(never)]
#[allow(clippy::large_stack_frames)]
pub fn search_sharded_mesh(
    manifest: &ExecutionManifest,
    package: &Package,
    placement: &magnitude_cost_model::PlacementPlan,
    devices: Vec<seismic::Device>,
) -> Result<(usize, usize), LoadError> {
    let catalog = Rc::new(
        Devices::discover_with_limits(&[], manifest.memory_limits.clone())
            .map_err(|e| internal(e.to_string()))?,
    );
    search_sharded_mesh_in(&catalog, manifest, package, placement, devices)
}

#[inline(never)]
#[allow(clippy::large_stack_frames)]
pub(crate) fn search_sharded_mesh_in(
    catalog: &Rc<Devices>,
    manifest: &ExecutionManifest,
    package: &Package,
    placement: &magnitude_cost_model::PlacementPlan,
    devices: Vec<seismic::Device>,
) -> Result<(usize, usize), LoadError> {
    let _planning = seismic::PlanningSession::begin();
    let StagedShardedMesh {
        staged_ranks,
        readout_vocabs,
        numerical_profile,
        kernel_cache,
        ..
    } = stage_sharded_mesh_ranks(catalog, manifest, package, placement, devices)?;
    if kernel_cache.is_none() {
        return Ok((0, 0));
    }

    let workers = staged_ranks.first().map_or_else(
        || Arc::new(seismic::Workers::of_the_host()),
        |(_, dev, ..)| dev.formation_workers(),
    );
    let staffed_devices: Vec<seismic::Device> = staged_ranks
        .iter()
        .map(|(_, dev, ..)| {
            dev.staff(Some(Arc::clone(&workers)));
            dev.clone()
        })
        .collect();
    let _unstaff = UnstaffOnDrop(staffed_devices);

    let mut optional_spent = std::time::Duration::ZERO;
    let mut total_searched = 0usize;
    let mut total_stored = 0usize;
    for (
        (rank, device, selected, _resident_draft, base_draft, sharded_def, sharded_load),
        readout_vocab,
    ) in staged_ranks.into_iter().zip(readout_vocabs)
    {
        let optional_remaining =
            remaining_sharded_search_budget(rank, manifest.tuning.budget, optional_spent);
        if optional_remaining.is_none() {
            tracing::info!(
                "sharded search optional budget ({:.2}s) exhausted before rank {rank}; publishing mandatory canonical records only",
                manifest.tuning.budget.as_secs_f64()
            );
        }
        let sharded_load_for_prepare = (*sharded_load)
            .clone()
            .with_target_readout_vocabulary(readout_vocab.vocab_len);
        let draft = Box::new(
            base_draft
                .with_sharded_load(&sharded_def, sharded_load_for_prepare)
                .map_err(|e| plan_load_error(e, &selected))?,
        );
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(Rc::clone(catalog))),
            manifest.release,
            Rc::new(device.clone()),
        )
        .map_err(|e| platform_error(PlatformError::Memory(e)))?;
        let (ledgers, reading) = reader.read_opened(DeviceLedgers::open_for_rank(
            &device,
            Arc::new(LoadShape { stores: Vec::new() }),
            rank as u32,
        ));
        let _ledger_owner = ledgers.changes().own();
        let room =
            magnitude_executor::LoadRoom::new(&reading, &ledgers, reader.release_rate());
        let charges = ledgers.growing_charges(&device, CommittedKind::Arena);
        let observer = CountingTuningObserver::new();
        // Never pass a pre-census `Instant` cutoff to Rank 0: mandatory NVRTC
        // canonical compilation (`census`) must not starve optional challenger
        // search. For `rank > 0`, cap optional search to `optional_remaining`
        // (or `Duration::ZERO` once exhausted, still publishing mandatory
        // canonical records so later ranks never stop `Unprepared`, #883).
        let rank_cutoff = (rank > 0)
            .then(|| Instant::now() + optional_remaining.unwrap_or(std::time::Duration::ZERO));
        let tuned = AttestedPrograms::search_draft_with_cutoff(
            &draft,
            &charges,
            TuningContext {
                definition: &sharded_def,
                weights: package,
                observer: &observer,
                cache: kernel_cache.as_deref(),
                numerical_profile: &numerical_profile,
                settings: manifest.tuning,
            },
            Some(&room),
            rank_cutoff,
        )
        .map_err(|e| catalog_load_error(&device, e))?;
        optional_spent += observer.optional_search_elapsed();
        let searched = tuned
            .iter()
            .filter(|t| t.origin == TuningOrigin::Searched)
            .count();
        let stored = tuned
            .iter()
            .filter(|t| t.origin == TuningOrigin::Stored)
            .count();
        total_searched += searched;
        total_stored += stored;
        tracing::info!(
            "sharded rank {rank} search complete: searched={searched} stored={stored} optional_spent={:.2}s",
            optional_spent.as_secs_f64()
        );
    }
    Ok((total_searched, total_stored))
}

pub fn load_sharded_mesh_executor(
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    placement: &magnitude_cost_model::PlacementPlan,
    devices: Vec<seismic::Device>,
    unprepared: UnpreparedUnits,
    max_seq_len: usize,
) -> Result<magnitude_executor::ShardedMeshExecutor, LoadError> {
    let catalog = Rc::new(
        Devices::discover_with_limits(&[], manifest.memory_limits.clone())
            .map_err(|e| internal(e.to_string()))?,
    );
    match load_sharded_mesh_executor_in(
        &catalog,
        manifest,
        package,
        placement,
        devices,
        unprepared,
        max_seq_len,
    )? {
        LoadAttempt::Loaded(loaded) => Ok(loaded.0),
        LoadAttempt::Unprepared { .. } => Err(internal(
            "a sharded load reporting unprepared units stopped without a stored tuning record",
        )),
    }
}

pub(crate) fn load_sharded_mesh_executor_in(
    catalog: &Rc<Devices>,
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    placement: &magnitude_cost_model::PlacementPlan,
    devices: Vec<seismic::Device>,
    unprepared: UnpreparedUnits,
    max_seq_len: usize,
) -> Result<LoadAttempt<(magnitude_executor::ShardedMeshExecutor, Vec<Option<LoadPricing>>)>, LoadError> {
    let planning = seismic::PlanningSession::begin();
    let p = devices.len();
    if p < 2 {
        return Err(internal(format!(
            "load_sharded_mesh_executor requires P >= 2 devices, got {p}"
        )));
    }
    if !prepared_marker_ready(manifest, unprepared)? {
        return Ok(LoadAttempt::Unprepared { planned_prefill_rows: None });
    }

    let device_group = magnitude_executor::DeviceGroup::from_devices(devices.clone())
        .map_err(|e| internal(e.to_string()))?;

    let StagedShardedMesh {
        shard_plan,
        staged_ranks,
        readout_vocabs,
        max_rows,
        numerical_profile,
        kernel_cache,
    } = stage_sharded_mesh_ranks(catalog, manifest, &package, placement, devices)?;

    // Staff every rank's device with the host compiler worker pool for parallel
    // kernel compilation across `prepare_draft` and `ShardedMeshExecutor::load`
    // (matching `P = 1` `prepare()`), then release the pool once loaded.
    let workers = staged_ranks.first().map_or_else(
        || Arc::new(seismic::Workers::of_the_host()),
        |(_, dev, ..)| dev.formation_workers(),
    );
    let staffed_devices: Vec<seismic::Device> = staged_ranks
        .iter()
        .map(|(_, dev, ..)| {
            dev.staff(Some(Arc::clone(&workers)));
            dev.clone()
        })
        .collect();
    let _unstaff = UnstaffOnDrop(staffed_devices);

    let mut rank_inits = Vec::with_capacity(p);
    let mut rank_pricings = Vec::with_capacity(p);
    for (
        (rank, device, selected, resident_draft, base_draft, sharded_def, sharded_load),
        readout_vocab,
    ) in staged_ranks.into_iter().zip(readout_vocabs)
    {
        let owned_experts = shard_plan.ranks[rank].physical_owned_experts_len();
        let kv_budget_bytes = placement
            .device_kv_bytes
            .get(rank)
            .copied()
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                internal(format!(
                    "sharded rank {rank} missing positive KV budget in placement.device_kv_bytes"
                ))
            })?;
        let (init, pricing) = match load_sharded_rank(
            catalog,
            manifest,
            &package,
            &selected,
            readout_vocab,
            owned_experts,
            resident_draft,
            base_draft,
            sharded_def,
            sharded_load,
            max_rows,
            max_seq_len,
            kv_budget_bytes,
            &numerical_profile,
            kernel_cache.as_deref(),
            unprepared,
            rank,
            device,
        )? {
            LoadAttempt::Loaded(loaded) => *loaded,
            LoadAttempt::Unprepared { planned_prefill_rows } => {
                return Ok(LoadAttempt::Unprepared { planned_prefill_rows })
            }
        };
        rank_inits.push(init);
        rank_pricings.push(pricing);
    }

    let executor = magnitude_executor::ShardedMeshExecutor::load(
        device_group,
        shard_plan,
        rank_inits,
        max_seq_len,
    )
    .map_err(internal)?;
    for dev in &_unstaff.0 {
        dev.release_formation_cache();
    }
    let _ = planning.finish();
    Ok(LoadAttempt::Loaded(Box::new((executor, rank_pricings))))
}

#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::large_stack_frames)]
fn load_sharded_rank(
    catalog: &Rc<Devices>,
    manifest: &ExecutionManifest,
    package: &Arc<Package>,
    selected: &platform::SelectedDevice,
    readout_vocab: magnitude_executor::RankReadoutVocab,
    owned_experts: Option<u64>,
    resident_draft: Box<magnitude_executor::ExecutionPlanDraft>,
    base_draft: Box<magnitude_executor::ExecutionPlanDraft>,
    sharded_def: Box<magnitude_family_contracts::ModelDefinition>,
    sharded_load: Box<ModelLoadPlan>,
    max_rows: u64,
    max_seq_len: usize,
    kv_budget_bytes: u64,
    numerical_profile: &magnitude_executor::ResolvedNumericalProfile,
    kernel_cache: Option<&magnitude_executor::KernelCache>,
    unprepared: UnpreparedUnits,
    rank: usize,
    device: seismic::Device,
) -> Result<LoadAttempt<(magnitude_executor::ShardedRankInit, Option<LoadPricing>)>, LoadError> {
    // All ranks share the mesh's admitted speculative method when planning
    // target state so every rank sizes target recurrent banks (`ConvWindow`
    // and `DeltaTape`/`SsmTape`) with identical `tape_rows = method.draft_rows()`.
    // Drafter `head_state` is gated separately on `sharded_load.head.is_some()`,
    // which is only present on rank 0.
    let target_method = admitted_sharded_drafter_method(manifest).1;
    let state_plan = Box::new(
        magnitude_executor::mesh::plan_sharded_state_with_method_and_allocations(
            &sharded_def,
            &sharded_load,
            target_method,
            manifest.model.kv_codec,
            max_rows,
            kv_budget_bytes,
            device.native_allocations(),
        )
        .map_err(internal)?,
    );
    let sharded_load_for_prepare = (*sharded_load)
        .clone()
        .with_target_readout_vocabulary(readout_vocab.vocab_len);
    let draft = Box::new(
        base_draft
            .with_sharded_load(&sharded_def, sharded_load_for_prepare)
            .map_err(|e| plan_load_error(e, selected))?,
    );

    let reader = DeviceReader::open(
        Rc::new(MachineReading::new(Rc::clone(catalog))),
        manifest.release,
        Rc::new(device.clone()),
    )
    .map_err(|e| platform_error(PlatformError::Memory(e)))?;
    let (ledgers, mut reading) = reader.read_opened(DeviceLedgers::open_for_rank(
        &device,
        Arc::new(LoadShape { stores: Vec::new() }),
        rank as u32,
    ));
    let prepare_charges = ledgers.growing_charges(&device, CommittedKind::Arena);
    let observer = CountingTuningObserver::new();
    let mut attested = match AttestedPrograms::prepare_draft(
        &draft,
        &prepare_charges,
        TuningContext {
            definition: &sharded_def,
            weights: package.as_ref(),
            observer: &observer,
            cache: kernel_cache,
            numerical_profile,
            settings: manifest.tuning,
        },
        unprepared,
    ) {
        Ok(programs) => programs,
        Err(CatalogError {
            failure: CatalogFailure::Unprepared { entry, bindings },
            ..
        }) => {
            tracing::info!(
                "sharded rank {rank} found no stored tuning record for {entry} [{bindings}]: stopping unprepared"
            );
            return Ok(LoadAttempt::Unprepared { planned_prefill_rows: None });
        }
        Err(error) => return Err(catalog_load_error(&device, error)),
    };
    drop(prepare_charges);
    let vision_enabled = rank == 0 && sharded_def.vision.is_some();
    let drafter_enabled = rank == 0
        && draft.policy().selection().head
        && state_plan.head_state().is_some();
    let max_image_cells = draft.policy().limits().max_image_cells;
    if vision_enabled {
        attested
            .prepare_vision_graphs(&device, draft.load(), &sharded_def, max_image_cells)
            .map_err(internal)?;
    }
    if drafter_enabled {
        attested
            .prepare_drafter_graphs(
                &device,
                draft.load(),
                &sharded_def,
                draft.programs(),
                &state_plan,
                draft.policy().limits(),
                target_method,
            )
            .map_err(internal)?;
    }
    let (stored, searched, unprep) = observer.counts();
    tracing::info!(
        "sharded rank {rank} kernel tuning: stored={stored} searched={searched} unprepared={unprep}"
    );
    let draft = Box::new(
        draft
            .finalize_sites(|bank| attested.sited_layers(bank))
            .map_err(|e| plan_load_error(e, selected))?,
    );
    let site_requests = draft.site_requests(numerical_profile).map_err(internal)?;
    let mut planned_draft = Box::new((*draft).clone());

    let resources = ResourcePlanner::plan_sharded((*state_plan).clone()).map_err(internal)?;
    let mut execution_plan = draft.admit(resources).map_err(|e| plan_load_error(e, selected))?;

    let attested_rc = Rc::new(attested);
    // Measure `TierCopyCosts` BEFORE acquiring `ledgers.changes().own()` and
    // before opening pools / filling VRAM with the expert bank (matching
    // `load_native_domain`): `measure_in_process` allocates and releases
    // temporary probe tensors through `claim_measurement` while `changes` is
    // unowned (`changes.alone()`).
    if execution_plan
        .load()
        .expert_bank()
        .is_some_and(magnitude_executor::ExpertBankPlan::tiered)
    {
        measure_tier_copy(manifest.kernel_cache.as_deref(), &device, &ledgers)?;
        reading = reader.settled_read(&ledgers);
    }
    let _ledger_owner = ledgers.changes().own();
    if let Some(root) = &manifest.kernel_cache {
        adopt_volumes(root, &device, package.target(), execution_plan.load().expert_bank())
            .map_err(internal)?;
    }
    let pools = LoadPools::open_sharded_at(&device, &ledgers, Some(&reading), &execution_plan)
        .map_err(|error| open_pool_error(error, &ledgers))?;
    let domain_id = ResourceDomainId::new(format!("sharded-rank-{rank}")).map_err(internal)?;
    let vision = if vision_enabled {
        let vision_store = ResidencyStore::for_component(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan.clone(),
            domain_id.clone(),
            &ledgers,
            pools.clone(),
        )
        .map_err(|e| internal(e.to_string()))?;
        let loader = ComponentLoader::vision_for_owned(
            vision_store,
            Rc::new((*sharded_def).clone()),
            Arc::clone(package),
            owned_experts,
        )
        .map_err(|e| internal(e.to_string()))?;
        Some(
            magnitude_executor::ShardedVisionRuntime::new(
                loader,
                &attested_rc,
                &sharded_def,
                domain_id.clone(),
                max_image_cells,
            )
            .map_err(internal)?,
        )
    } else {
        None
    };
    let drafter_head_state_plan = if drafter_enabled {
        Some(
            state_plan
                .head_state()
                .ok_or_else(|| internal("rank 0 drafter enabled without head_state plan"))?
                .clone(),
        )
    } else {
        None
    };
    let host_table_bytes = execution_plan
        .load()
        .host_table_bytes()
        .map_err(|e| internal(e.to_string()))?;
    let host_tables = ledgers
        .changes()
        .back(|claiming| {
            ledgers.claim_at(
                &claiming,
                &reading,
                &device,
                CommittedKind::Component,
                ClaimDemand {
                    host: host_table_bytes,
                    ..ClaimDemand::default()
                },
            )
        })
        .map_err(|short| refused("sharded host tables", short, &ledgers))?;
    let (resident, target_store) = if let Some(bank) = execution_plan.load().expert_bank().cloned() {
        device.release_formation_cache();
        let _ = seismic::return_freed_pages();
        let live_reading = reader.settled_read(&ledgers);
        let state_tables_bytes = state_plan
            .target_state()
            .table_bytes()
            .and_then(|target| {
                state_plan
                    .head_state()
                    .map_or(Ok(0), |head| head.table_bytes())
                    .and_then(|head| {
                        target
                            .checked_add(head)
                            .ok_or_else(|| "state table charge overflows".to_owned())
                    })
            })
            .map_err(internal)?;
        let state_startup_bytes = state_plan.startup_state_bytes().map_err(internal)?;
        let kv_reserve = state_tables_bytes
            .checked_add(state_startup_bytes)
            .ok_or_else(|| internal("sharded state startup bytes overflow"))?;
        let _kv_startup_reserve = (kv_reserve > 0)
            .then(|| {
                ledgers
                    .changes()
                    .back(|claiming| {
                        ledgers.claim_at(
                            &claiming,
                            &live_reading,
                            &device,
                            CommittedKind::StateTables,
                            ClaimDemand {
                                device: kv_reserve,
                                ..ClaimDemand::default()
                            },
                        )
                    })
                    .map_err(|short| refused("sharded state startup", short, &ledgers))
            })
            .transpose()?;
        // Reserve recorded-graph driver pool headroom (sublayer `SlotGraphs`,
        // whole-step decode graphs, and `CachedWholePrefill` DAG across all
        // layers) before `admit_most_pair` claims remaining VRAM for
        // `ExpertBank` slots, matching `P = 1`'s startup graph reserve.
        let recorded_graphs_demand = uncharged_recorded_graph_demand(
            magnitude_executor::ResourcePlan::sharded_recorded_graph_demand(
                &sharded_def.decoder,
                device.graph_cost(),
            )
            .map_err(internal)?,
            device.recorded_graph_bytes(),
        );
        let _recorded_graphs_reserve = (recorded_graphs_demand.bytes() > 0)
            .then(|| {
                ledgers
                    .changes()
                    .back(|claiming| {
                        ledgers.claim_at(
                            &claiming,
                            &live_reading,
                            &device,
                            CommittedKind::Arena,
                            recorded_graphs_demand,
                        )
                    })
                    .map_err(|short| refused("sharded recorded graphs", short, &ledgers))
            })
            .transpose()?;
        let demand_for = |load: &ModelLoadPlan, slots: u64, host_slots: u64| -> Result<ClaimDemand, LoadError> {
            load.clone()
                .with_load_slots(slots, host_slots)
                .map_err(|e| plan_load_error(e, selected))?
                .target_weight_demand()
                .map_err(internal)
        };
        // Hard load-phase barrier (Pillar 3): whole-resident banks allocate all
        // committed slots, while streamed banks (`!bank.whole()`) allocate
        // strictly `bank.floor()` device slots and 0 elastic host slots during
        // `BankPhase::Loading`. Post-seal `ShardedMeshExecutor::load` calls
        // `seal_load(LoadComplete)` -> `settle_streamed_banks()` ->
        // `begin_host_backing()` once all ranks have finished loading.
        let planned_host = bank.host_slots;
        let try_admit_rank = |load: &ModelLoadPlan| {
            let floor = bank.floor();
            let device_ceiling = if bank.whole() { bank.slots } else { floor };
            ledgers.changes().change(|keeping| {
                ledgers.admit_most_pair(
                    &keeping.claims(),
                    &live_reading,
                    &device,
                    CommittedKind::Component,
                    (floor, device_ceiling),
                    (0, 0),
                    |slots, host_slots| demand_for(load, slots, host_slots),
                )
            })
        };
        let (admitted_slots, _, mut weights) = match try_admit_rank(execution_plan.load())? {
            Ok(ok) => ok,
            Err(initial_short) => {
                let max_stage = (0..bank.groups().len())
                    .map(|g| bank.decode_stage_slots(g))
                    .max()
                    .unwrap_or(0);
                let mut fitted = None;
                let mut last_short = initial_short;
                for cap in (0..max_stage).rev() {
                    let capped = execution_plan
                        .clone()
                        .with_decode_stage_cap(cap)
                        .map_err(|e| plan_load_error(e, selected))?;
                    match try_admit_rank(capped.load())? {
                        Ok(ok) => {
                            tracing::info!(
                                "sharded rank {rank} fitted decode_stage_slots cap to {cap} (of {max_stage})"
                            );
                            execution_plan = capped;
                            fitted = Some(ok);
                            break;
                        }
                        Err(short) => last_short = short,
                    }
                }
                match fitted {
                    Some(ok) => ok,
                    None => return Err(refused("sharded banked weights", last_short, &ledgers)),
                }
            }
        };
        execution_plan = execution_plan
            .with_load_slots(admitted_slots, planned_host)
            .map_err(|e| plan_load_error(e, selected))?;
        planned_draft = Box::new(
            planned_draft
                .with_load_slots(admitted_slots, planned_host)
                .map_err(|e| plan_load_error(e, selected))?,
        );
        let mut store = ResidencyStore::for_target(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan.clone(),
            domain_id.clone(),
            &ledgers,
            &mut weights,
            pools,
        )
        .map_err(|e| import_refused(&e.into(), &device, &ledgers))?;
        if let Some(cache) = &manifest.kernel_cache {
            store.keep_table_rows(cache.join("table-rows"));
            store.keep_cpu_site(stored_cpu_site(cache, &device, &site_requests).map_err(internal)?);
        }
        let target = weights
            .allocate(&device, |bank_charges| {
                store.load_target_with_placement(
                    bank_charges,
                    &sharded_def,
                    package,
                    &host_tables,
                    Box::new(|_, _| {}),
                    rank == 0,
                )
            })
            .map_err(|e| import_refused(&e, &device, &ledgers))?;
        (target, store)
    } else {
        let live_reading = reader.settled_read(&ledgers);
        let weight_demand = execution_plan
            .load()
            .target_weight_demand()
            .map_err(internal)?;
        let mut weights = ledgers
            .changes()
            .back(|claiming| {
                ledgers.claim_at(
                    &claiming,
                    &live_reading,
                    &device,
                    CommittedKind::Component,
                    weight_demand,
                )
            })
            .map_err(|short| refused("sharded target weights", short, &ledgers))?;
        let mut store = ResidencyStore::for_target_without_bank(
            Rc::new(device.clone()),
            Rc::clone(&attested_rc),
            execution_plan.clone(),
            domain_id.clone(),
            &ledgers,
            pools,
        )
        .map_err(|e| import_refused(&e.into(), &device, &ledgers))?;
        if let Some(cache) = &manifest.kernel_cache {
            store.keep_table_rows(cache.join("table-rows"));
        }
        let target = weights
            .allocate(&device, |target_charges| {
                store.load_target_without_bank_for_owned_experts(
                    target_charges,
                    &sharded_def,
                    package,
                    &host_tables,
                    Box::new(|_, _| {}),
                    owned_experts,
                )
            })
            .map_err(|e| import_refused(&e, &device, &ledgers))?;
        (target, store)
    };
    // Share rank 0's populated target `ResidencyStore` with `ComponentLoader::head`
    // (identical to single-device `assemble_domain`) so drafters sharing
    // `Target::Embedding` / `Target::Output` reuse the resident target tensors
    // with zero VRAM duplication instead of re-importing a second full copy.
    let drafter = if let Some(head_state_plan) = drafter_head_state_plan.as_ref() {
        let loader = ComponentLoader::head_for_owned(
            target_store,
            Rc::new((*sharded_def).clone()),
            Arc::clone(package),
            owned_experts,
        )
        .map_err(|e| internal(e.to_string()))?;
        Some(
            magnitude_executor::ShardedDrafterRuntime::new(
                loader,
                &device,
                head_state_plan,
                &attested_rc,
                &sharded_def,
                domain_id,
                target_method,
                execution_plan.policy().limits(),
                max_seq_len,
            )
            .map_err(internal)?,
        )
    } else {
        None
    };
    let rank_pricing = if let Some(bank_lines) = resident.expert_bank_lines() {
        let mut rank_manifest = manifest.clone();
        rank_manifest.definition = (*sharded_def).clone();
        let bank_plan = execution_plan
            .load()
            .expert_bank()
            .ok_or_else(|| internal("a streamed sharded rank opened a bank without a bank plan"))?;
        let bank_pricing = BankPricing::new(&rank_manifest, bank_plan, bank_lines, site_requests)?;
        let pricing = LoadPricing::new(
            &rank_manifest,
            *resident_draft,
            *planned_draft,
            device.clone(),
            Some(bank_pricing),
        )?;
        match load_measures(&pricing) {
            Ok(measures) => {
                resident
                    .apply_expert_bank_measures(&measures)
                    .map_err(internal)?;
            }
            Err(err) => {
                tracing::warn!(
                    rank,
                    error = %err,
                    "sharded rank bank pricing deferred until executor costs are stored"
                );
            }
        }
        Some(pricing)
    } else {
        None
    };
    let final_load_plan = execution_plan.load().clone();

    Ok(LoadAttempt::Loaded(Box::new((
        magnitude_executor::ShardedRankInit {
            rank,
            device,
            definition: *sharded_def,
            load_plan: final_load_plan,
            resident,
            attested: attested_rc,
            state_plan: *state_plan,
            readout_vocab,
            vision,
            drafter,
        },
        rank_pricing,
    ))))
}

/// Unified `P >= 1` loader wiring `select_mesh_devices` → `plan_mesh_execution`
/// → `ExecutorDomain` (`P == 1`) or `ShardedMeshExecutor` (`P >= 2`).
///
/// For `P == 1` (`DeviceSelection::Single` or single-device placement), runs
/// the exact single-device load path with `DeviceGroup::single`.
pub fn load_mesh_domain(
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    unprepared: UnpreparedUnits,
    group_links: std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
) -> Result<LoadAttempt<MeshLoadedDomain>, LoadError> {
    let catalog = Rc::new(
        Devices::discover_with_limits(&[], manifest.memory_limits.clone())
            .map_err(|error| internal(error.to_string()))?,
    );
    load_mesh_domain_in(&catalog, manifest, package, unprepared, group_links)
}

pub(crate) fn load_mesh_domain_in(
    catalog: &Rc<Devices>,
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    unprepared: UnpreparedUnits,
    mut group_links: std::collections::BTreeMap<Vec<usize>, magnitude_cost_model::LinkCurve>,
) -> Result<LoadAttempt<MeshLoadedDomain>, LoadError> {
    let planning = seismic::PlanningSession::begin();
    if !prepared_marker_ready(manifest, unprepared)? {
        return Ok(LoadAttempt::Unprepared { planned_prefill_rows: None });
    }
    let mut selected = crate::planning::select_mesh_devices(catalog, manifest)
        .map_err(platform_error)?;

    let candidate_count = selected.len();
    let topology_interconnect =
        crate::planning::topology_interconnect(&catalog.topology(), &selected);

    // Derive requested KV/state VRAM budget from manifest.service + kv_codec + definition.
    let (target_kv_budget_bytes, planned_history_rows) =
        crate::planning::requested_kv_plan(manifest, &selected[0])
            .map_err(|e| planning_load_error(e, &selected[0]))?;

    // Gate unsupported decoder features (PostNorm, LowRankGated HyperConnections,
    // HyperConnections + GatedDelta, QSA PooledSelectionAttention, Parallel)
    // BEFORE opening peer links or selecting a multi-device placement so the
    // model cleanly falls back to `P = 1` single-device execution on the same
    // primary device (`selected[0]`) that `preview()` and `search()` measure.
    let mut preopened: Option<Vec<seismic::Device>> = None;
    if let Some(unsupported) = sharded_mesh_unsupported_feature(&manifest.definition) {
        if selected.len() >= 2 || !group_links.is_empty() {
            tracing::info!(
                feature = unsupported,
                "sharded multi-device ineligible for {unsupported}; falling back to single-device execution"
            );
            selected.truncate(1);
            group_links.clear();
        }
    } else if selected.len() >= 2 && group_links.is_empty() {
        let mut opened = Vec::with_capacity(selected.len());
        for sel in &selected {
            opened.push(open_sharded_device(catalog, sel)?);
        }
        group_links =
            discover_and_measure_group_links(catalog, manifest, &selected, &opened)?;
        preopened = Some(opened);
    }

    let measured_group_links = group_links.clone();
    let primary_selected = selected[0].clone();
    let mesh_plan =
        crate::planning::plan_mesh_execution::<magnitude_executor::AssessmentMemoryCharge>(
            manifest,
            selected,
            group_links,
            target_kv_budget_bytes,
        )
        .map_err(|e| planning_load_error(e, &primary_selected))?;
    mesh_plan
        .shards
        .verify_prefill_decode_coverage(manifest.service.prefill_tokens() as u64, 1)
        .map_err(internal)?;

    let measured_interconnect = measured_group_links
        .values()
        .next()
        .map(|curve| match curve.interconnect {
            magnitude_cost_model::InterconnectKind::NvLink => seismic::InterconnectKind::NvLink,
            magnitude_cost_model::InterconnectKind::PcieP2p => seismic::InterconnectKind::PcieP2p,
            magnitude_cost_model::InterconnectKind::HostStaged => {
                seismic::InterconnectKind::HostStaged
            }
        })
        .or(topology_interconnect);
    let active_devices: Vec<seismic::ExecutorSelector> = mesh_plan
        .devices
        .iter()
        .map(|dev| dev.info.selector())
        .collect();

    if mesh_plan.devices.len() == 1 {
        // Release the mesh planning session before single-device build so
        // `build_inner`'s own `PlanningSession::finish()` reclaims decoded
        // ASTs right after `seal_graphs` and before weight import.
        let _ = planning.finish();
        // Drop any preopened multi-GPU candidate handles before single-device build,
        // and target the exact collapsed device while preserving `manifest` as the
        // `prepared_key` owner so `search()` and `load()` agree by construction.
        drop(preopened);
        let collapsed = mesh_plan.devices.into_iter().next().expect("P == 1 device");
        let loaded = match build_on_selected(
            Rc::clone(catalog),
            manifest,
            collapsed,
            package,
            unprepared,
            Rc::new(|_| {}),
        )? {
            LoadAttempt::Loaded(built) => built,
            LoadAttempt::Unprepared { planned_prefill_rows } => {
                return Ok(LoadAttempt::Unprepared { planned_prefill_rows })
            }
        };
        let device_group = magnitude_executor::DeviceGroup::single(loaded.opened_device);
        let device_selector = loaded.device;
        let backend = loaded.domain.execution_backend();
        let pricing = loaded.pricing;
        let admitted_history_rows = loaded.plan.capacity().history_rows;
        return Ok(LoadAttempt::Loaded(Box::new(MeshLoadedDomain {
            runtime: MeshRuntime::Single {
                domain: loaded.domain,
                bindings: Box::new(loaded.bindings),
                plan: Box::new(loaded.plan),
                device_group: Box::new(device_group),
            },
            shard_plan: mesh_plan.shards,
            placement: mesh_plan.placement,
            budget: mesh_plan.budget,
            target_kv_budget_bytes,
            admitted_history_rows,
            measured_group_links,
            device: device_selector,
            active_devices: vec![device_selector],
            candidate_count,
            interconnect: measured_interconnect,
            backend,
            pricing: Some(pricing),
            sharded_pricings: Vec::new(),
        })));
    }

    // P >= 2: reuse preopened devices (in placement.active_devices order) or
    // open active devices when caller pre-supplied group_links.
    let opened_devices: Vec<seismic::Device> = if let Some(opened) = preopened {
        mesh_plan
            .placement
            .active_devices
            .iter()
            .map(|&idx| opened[idx].clone())
            .collect()
    } else {
        let mut opened = Vec::with_capacity(mesh_plan.devices.len());
        for sel in &mesh_plan.devices {
            opened.push(open_sharded_device(catalog, sel)?);
        }
        opened
    };

    let device_selector = mesh_plan.devices[0].info.selector();
    let backend = mesh_plan.devices[0].info.backend();
    let admitted_history_rows = admitted_mesh_history_rows(
        manifest.definition.decoder.context_limit,
        Some(planned_history_rows),
    );
    let (sharded, sharded_pricings) = match load_sharded_mesh_executor_in(
        catalog,
        manifest,
        package,
        &mesh_plan.placement,
        opened_devices,
        unprepared,
        admitted_history_rows,
    )? {
        LoadAttempt::Loaded(loaded) => *loaded,
        LoadAttempt::Unprepared { planned_prefill_rows } => {
            return Ok(LoadAttempt::Unprepared { planned_prefill_rows })
        }
    };
    if planning.finish().is_some() {
        let _ = seismic::return_freed_pages();
    }

    Ok(LoadAttempt::Loaded(Box::new(MeshLoadedDomain {
        runtime: MeshRuntime::Sharded(Box::new(sharded)),
        shard_plan: mesh_plan.shards,
        placement: mesh_plan.placement,
        budget: mesh_plan.budget,
        target_kv_budget_bytes,
        admitted_history_rows,
        measured_group_links,
        device: device_selector,
        active_devices,
        candidate_count,
        interconnect: measured_interconnect,
        backend,
        pricing: None,
        sharded_pricings,
    })))
}

/// [`load_native_domain`] serving canonical defaults for every tuning unit
/// without a stored record: the load of a host that has no search run.
pub fn build_native_domain(
    manifest: &ExecutionManifest,
    package: Arc<Package>,
) -> Result<(Box<ExecutorDomain>, StateBindings, ResourcePlan), LoadError> {
    match load_native_domain(manifest, package, UnpreparedUnits::ServeDefaults)? {
        LoadAttempt::Loaded(built) => Ok(*built),
        LoadAttempt::Unprepared { .. } => Err(internal(
            "a load serving canonical defaults stopped unprepared",
        )),
    }
}

/// A load's front half on its opened device: the selected device, the plan
/// draft and the attested programs, prepared from the kernel cache's stored
/// tuning records.
pub(crate) struct PreparedPrograms {
    startup: Startup,
    pub draft: ExecutionPlanDraft,
    /// `draft` before the weight cap: every expert resident.
    pub resident: ExecutionPlanDraft,
    pub opened: OpenedPlatform,
    pub programs: AttestedPrograms,
    /// Each streamed layer's request of its CPU site's verdict
    /// (`ExecutionPlanDraft::site_requests`).
    site_requests: Vec<Option<magnitude_executor::assessment::SiteRequest>>,
    /// The load's state plan, planned once with its draft (`plan_load`).
    pub state: StateResourcePlan,
    /// The pass the load's in-process figure was priced at
    /// (`LoadPlans::held_pass`), which its target graphs are prepared for.
    pub held_pass: magnitude_executor::PassLaunches,
    /// The load's one set of worker threads: everything its preparation
    /// does off the calling thread runs on these and no others. It is lent
    /// to the opened device for the programs the load forms, and seals the
    /// load's graphs.
    pub workers: Arc<seismic::Workers>,
}

/// A manifest's model planned on its selected and opened device: where a
/// search and a load both start, so both derive the same tuning keys.
struct PlannedModel {
    startup: Startup,
    /// The programs' device storage, claimed as preparation begins.
    programs_claim: Held,
    /// The qualification fixtures' room beside it, while preparation runs.
    qualification_claim: Held,
    draft: ExecutionPlanDraft,
    /// `draft` before the weight cap: every expert resident.
    resident: ExecutionPlanDraft,
    opened: OpenedPlatform,
    state: StateResourcePlan,
    held_pass: magnitude_executor::PassLaunches,
    kernel_cache: Option<Arc<KernelCache>>,
    numerical_profile: magnitude_executor::ResolvedNumericalProfile,
}

/// The numerical profile `manifest`'s load is held to.
fn numerical_profile(manifest: &ExecutionManifest) -> Result<magnitude_executor::ResolvedNumericalProfile, LoadError> {
    manifest
        .model
        .numerical_profile
        .clone()
        .unwrap_or_else(magnitude_executor::NumericalProfile::standard)
        .resolve()
        .map_err(internal)
}

/// A device opened for a load, with the reading the load holds of it: where
/// its plan is sized, its search and its claims read the one room
/// (`DeviceReading::room_after`).
struct ReadDevice {
    opened: OpenedPlatform,
    ledgers: DeviceLedgers,
    reader: DeviceReader,
    /// The reading the load plans, searches and claims at, until its target
    /// import reads afresh (`Startup::claim_target_import`).
    reading: DeviceReading,
}

/// The device `selected` names, opened, its ledgers sizing no state yet (no
/// allocation admitted before the load's state is planned is a sequence's)
/// and its reading taken once.
fn read_device(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    selected: &platform::SelectedDevice,
) -> Result<ReadDevice, LoadError> {
    let opened = platform::open_selected(
        &catalog,
        selected.info.selector(),
        PlatformConfig {
            path: manifest.path,
            graph_cost: Some(selected.graph_cost.cost()),
        },
    )
    .map_err(platform_error)?;
    let reader = DeviceReader::open(Rc::new(MachineReading::new(catalog)), manifest.release, Rc::new(opened.device().clone()))
        .map_err(|error| platform_error(PlatformError::Memory(error)))?;
    let (ledgers, reading) = reader.read_opened(DeviceLedgers::open(opened.device(), Arc::new(LoadShape { stores: Vec::new() })));
    Ok(ReadDevice { opened, ledgers, reader, reading })
}

/// The kernel cache the manifest keeps, opened.
fn open_kernel_cache(manifest: &ExecutionManifest) -> Result<Option<Arc<KernelCache>>, LoadError> {
    manifest
        .kernel_cache
        .clone()
        .map(|root| KernelCache::open(root, DEFAULT_KERNEL_CACHE_BYTES).map(Arc::new))
        .transpose()
        .map_err(|error| internal(error.to_string()))
}

/// What a load of a manifest plans on its read device.
struct LoadPlans {
    /// The plan before the weight cap: every expert resident, what a streamed
    /// load's growth is priced on.
    resident: ExecutionPlanDraft,
    /// The plan the load runs.
    draft: ExecutionPlanDraft,
    /// The pass its certified family holds (`AssessmentMemoryCharge::held_pass`).
    held_pass: magnitude_executor::PassLaunches,
    /// The state `draft` plans, its domain bounded by the room the load's
    /// claims read (`PlanningRoom::net`): planned once, here, for the load.
    state: StateResourcePlan,
}

/// Plan `manifest`'s load on `device`: the same derivation metadata-only
/// assessment and preview plan through (`planning::plan_resident`,
/// `planning::plan_banked`), its resident plan kept, but sized from the
/// reading the load holds, not from the assessment's stable fit: its plan
/// settles into the room its search and claims read
/// ([`magnitude_executor::PlanningRoom`], `DeviceReading::room_after`), so a
/// plan that fits is granted at the reading.
fn plan_load(manifest: &ExecutionManifest, selected: &platform::SelectedDevice, device: &ReadDevice) -> Result<LoadPlans, LoadError> {
    let planned = |error| planning_load_error(error, selected);
    let tensor_operations = magnitude_executor::TensorOperations::of(selected.info.forms_tensor_operations());
    let own_untracked = seismic::ProcessMemory::footprint_now()
        .unwrap_or(0)
        .saturating_sub(device.reading.room_after(&device.ledgers).device.allocated());
    let budget = MemoryBudget::live_ledger(
        &selected.reading.topology,
        &selected.info,
        &device.reading,
        &device.ledgers,
        0,
    )
    .credit_own_host_footprint(own_untracked);
    let resident = crate::planning::plan_resident(manifest, selected).map_err(planned)?;
    let (charged, _) = crate::planning::plan_banked::<magnitude_executor::AssessmentMemoryCharge>(
        manifest,
        selected,
        resident.clone(),
        manifest.plan_form,
        &budget,
    )
    .map_err(planned)?;
    let held_pass = charged.charge().held_pass;
    let draft = charged.into_draft();
    let resident = if draft.policy().limits().max_prefill_rows != resident.policy().limits().max_prefill_rows {
        if draft.load().expert_bank().is_none() {
            draft.clone()
        } else {
            let mut promoted_manifest = manifest.clone();
            promoted_manifest.service.prefill = magnitude_scheduler::PrefillAllowance::Explicit(
                draft.policy().limits().max_prefill_rows,
            );
            crate::planning::plan_resident(&promoted_manifest, selected).map_err(planned)?
        }
    } else {
        resident
    };
    let state = ResourcePlanner::state_plan(
        &manifest.definition,
        draft.load(),
        draft.policy().method(),
        manifest.model.kv_codec,
        draft.policy().limits(),
        ResourceCapacity {
            domain_bytes: budget.capacity().max(budget.available()),
            tensor_operations,
            allocations: selected.info.limits().allocations(),
        },
    )
    .map_err(internal)?;
    Ok(LoadPlans { resident, draft, held_pass, state })
}

/// Select the manifest's device and plan the model on it.
fn plan_on_device(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    package: &Package,
    progress: &dyn Fn(LoadProgress),
) -> Result<Box<PlannedModel>, LoadError> {
    // This runs inside the numerical worker: its own Seismic catalog and its
    // own process-scoped observations decide selection and admission. An
    // exact selector from the host is re-resolved here; a missing or
    // ambiguous match is refused, never substituted.
    let selected = crate::planning::select_load_device(&catalog, manifest).map_err(platform_error)?;
    plan_on_selected(catalog, manifest, selected, package, progress)
}

/// Open `selected` and plan `manifest`'s model on it.
#[inline(never)]
fn plan_on_selected(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    selected: platform::SelectedDevice,
    package: &Package,
    progress: &dyn Fn(LoadProgress),
) -> Result<Box<PlannedModel>, LoadError> {
    let mut phase_started = Instant::now();
    if package.manifest() != manifest.package {
        return Err(LoadError::Artifact(ArtifactError::Invalid {
            reason: "opened package differs from the execution manifest".into(),
        }));
    }
    progress(LoadProgress::Preparing);
    report_load_phase("device selection", &mut phase_started);
    let kernel_cache = open_kernel_cache(manifest)?;
    let read = read_device(catalog, manifest, &selected)?;
    report_load_phase("device open", &mut phase_started);
    report_load_memory("device opened", read.opened.device());
    let LoadPlans { resident, draft, held_pass, state } = plan_load(manifest, &selected, &read)?;
    let ReadDevice { opened, ledgers, reader, reading } = read;
    if let Some(bank) = draft.load().expert_bank() {
        let weights = draft.load().weight_bytes().map_err(internal)?;
        let slot = bank.slot_bytes().map_err(internal)?;
        tracing::info!(
            "expert bank: {} of the widest routed layer's {} experts in {} groups; \
             weights {weights} bytes, {slot} more a slot",
            bank.slots,
            bank.widest(),
            bank.groups().len(),
        );
    }
    tracing::info!(
        "prompt groups chain up to {} places",
        draft.policy().limits().chain_capacity,
    );
    report_load_phase("planning", &mut phase_started);
    let numerical_profile = numerical_profile(manifest)?;
    let startup = Startup { reader, reading, recorded: Recorded::default(), ledgers };
    // Preparation holds the programs' device storage and runs qualification
    // fixtures beside it before any model weights are imported: the first
    // allocations the load's ledgers claim.
    let programs_claim = startup.claim_device("program preparation", AttestedPrograms::DEVICE_BYTES)?;
    let qualification = AttestedPrograms::qualification_peak_bytes(draft.load()).map_err(internal)?;
    let qualification_claim = startup.claim_as(
        "program qualification",
        CommittedKind::Qualification,
        ClaimDemand { device: qualification, ..ClaimDemand::default() },
    )?;
    Ok(Box::new(PlannedModel {
        startup,
        programs_claim,
        qualification_claim,
        draft,
        resident,
        opened,
        state,
        held_pass,
        kernel_cache,
        numerical_profile,
    }))
}

/// The tuning report of `work` on `manifest`: progress to the host, units to
/// the diagnostic stream, every event to the trace the host asked for.
fn tuning_report(
    manifest: &ExecutionManifest,
    work: TracedWork,
    numerical_profile: &magnitude_executor::ResolvedNumericalProfile,
    device: &seismic::Device,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<TuningReport, LoadError> {
    Ok(TuningReport {
        progress,
        live: RefCell::new(LiveTuning::default()),
        trace: manifest
            .tuning_trace
            .as_deref()
            .map(|path| TuningTrace::begin(path, work, manifest.tuning, numerical_profile, device.properties()))
            .transpose()
            .map_err(internal)?,
    })
}

/// The Prepare request's work, and the engine's only search: on the device a
/// load of `manifest` selects, search every tuning unit the kernel cache has
/// no record for, within the manifest's tuning budget, publishing each
/// unit's record as it stands. Nothing is prepared for serving and the model
/// is not imported: the process ends here, and a load reads the records.
#[inline(never)]
fn resolve_search_target(
    catalog: &Rc<Devices>,
    manifest: &ExecutionManifest,
    package: &Package,
) -> Result<Option<Option<platform::SelectedDevice>>, LoadError> {
    if matches!(
        manifest.device_selection,
        crate::options::DeviceSelection::Single(_)
    ) {
        return Ok(Some(None));
    }
    let selected =
        crate::planning::select_mesh_devices(catalog, manifest).map_err(platform_error)?;
    if selected.len() == 1 {
        return Ok(Some(Some(
            selected.into_iter().next().expect("selected len == 1"),
        )));
    }
    let (target_kv_budget_bytes, _) =
        crate::planning::requested_kv_plan(manifest, &selected[0])
            .map_err(|e| planning_load_error(e, &selected[0]))?;
    let (opened, group_links) =
        if let Some(unsupported) = sharded_mesh_unsupported_feature(&manifest.definition) {
            tracing::info!(
                unsupported_feature = unsupported,
                "sharded multi-device search ineligible for {unsupported}; falling back to single-device search"
            );
            (Vec::new(), std::collections::BTreeMap::new())
        } else {
            let mut opened = Vec::with_capacity(selected.len());
            for sel in &selected {
                opened.push(open_sharded_device(catalog, sel)?);
            }
            let group_links =
                discover_and_measure_group_links(catalog, manifest, &selected, &opened)?;
            (opened, group_links)
        };
    let primary_selected = selected[0].clone();
    let mesh_plan = crate::planning::plan_mesh_execution::<
        magnitude_executor::AssessmentMemoryCharge,
    >(manifest, selected, group_links, target_kv_budget_bytes)
    .map_err(|e| planning_load_error(e, &primary_selected))?;
    if mesh_plan.devices.len() >= 2 {
        let active_devices: Vec<seismic::Device> = mesh_plan
            .placement
            .active_devices
            .iter()
            .map(|&idx| opened[idx].clone())
            .collect();
        let _ =
            search_sharded_mesh_in(catalog, manifest, package, &mesh_plan.placement, active_devices)?;
        if let Some(cache) = open_kernel_cache(manifest)? {
            cache
                .store_prepared(&prepared_key(manifest)?)
                .map_err(internal)?;
        }
        return Ok(None);
    }
    // Drop preopened candidate handles before opening the collapsed
    // single device under process ledgers; tune that exact device.
    drop(opened);
    Ok(Some(Some(
        mesh_plan.devices.into_iter().next().expect("P == 1 device"),
    )))
}

#[inline(never)]
fn search_planned_model(
    planned: Box<PlannedModel>,
    manifest: &ExecutionManifest,
    package: &Package,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<(), LoadError> {
    let PlannedModel {
        startup,
        // Held while the search prepares and qualifies its programs.
        mut programs_claim,
        qualification_claim: _qualification_claim,
        draft,
        opened,
        kernel_cache,
        numerical_profile,
        ..
    } = *planned;
    let searching = Instant::now();
    let report =
        tuning_report(manifest, TracedWork::Search, &numerical_profile, opened.device(), progress)?;
    let room = startup.room();
    let tuned = programs_claim
        .allocate(opened.device(), |charges| {
            AttestedPrograms::search_draft(
                &draft,
                charges,
                TuningContext {
                    definition: &manifest.definition,
                    weights: package,
                    observer: &report,
                    cache: kernel_cache.as_deref(),
                    numerical_profile: &numerical_profile,
                    settings: manifest.tuning,
                },
                // The search reads its room from the load's ledgers.
                Some(&room),
            )
        })
        .map_err(|error| catalog_load_error(opened.device(), error))?;
    if let Some(trace) = &report.trace {
        trace.conclude(&tuned).map_err(internal)?;
    }
    let sum = |part: fn(&TunedEntry) -> f64| tuned.iter().map(part).sum::<f64>();
    tracing::info!(
        "searched in {:.2} s, {:.2} s of it tuning {} entries \
         ({} searched, {} stored; building inputs {:.2} s, forming {:.2} s, measuring {:.2} s, \
         validating {:.2} s)",
        searching.elapsed().as_secs_f64(),
        sum(|tuned| tuned.seconds),
        tuned.len(),
        tuned
            .iter()
            .filter(|tuned| tuned.origin == TuningOrigin::Searched)
            .count(),
        tuned
            .iter()
            .filter(|tuned| tuned.origin == TuningOrigin::Stored)
            .count(),
        sum(|tuned| tuned.time.building_seconds),
        sum(|tuned| tuned.time.forming_seconds),
        sum(|tuned| tuned.time.measuring_seconds),
        sum(|tuned| tuned.time.validating_seconds),
    );
    report_load_memory("searched", opened.device());
    if let Some(cache) = &kernel_cache {
        cache.store_prepared(&prepared_key(manifest)?).map_err(internal)?;
    }
    Ok(())
}

pub(crate) fn search(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    package: &Package,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<(), LoadError> {
    let _search = OpenChange::begin(Ledgers::process().changes());
    let _planning = seismic::PlanningSession::begin();
    let Some(target_selected) = resolve_search_target(&catalog, manifest, package)? else {
        return Ok(());
    };
    let planned = match target_selected {
        Some(selected) => plan_on_selected(catalog, manifest, selected, package, progress.as_ref())?,
        None => plan_on_device(catalog, manifest, package, progress.as_ref())?,
    };
    search_planned_model(planned, manifest, package, progress)
}

/// The kernel cache key under which a finished Prepare of `manifest` is
/// recorded ([`KernelCache::prepared`]): everything of the manifest that
/// decides what a Prepare searches, and the search's version. The key
/// outlives the process that resolved the manifest, so nothing the process
/// or the boot names is part of it: not the package's artifact identities,
/// which are process-local ([`ArtifactIdentity`]; the components' files and
/// tensors stand for them), and not the device request, whose selector
/// names the device as this boot enumerated it. The device's part is its
/// tuning identity, which is in every unit's record key and is known only
/// once the device is opened: a load on a device whose records are missing
/// meets that unit and reports it unprepared all the same. Where the host
/// keeps its cache and trace is not part of the key either, nor whether the
/// Prepare searched afresh.
fn prepared_key(manifest: &ExecutionManifest) -> Result<TuningCacheKey, LoadError> {
    let device_selection = match &manifest.device_selection {
        crate::options::DeviceSelection::Single(_) => {
            crate::options::DeviceSelection::Single(DeviceRequest::Automatic)
        }
        other => other.clone(),
    };
    let mut load = ExecutionManifest {
        device: DeviceRequest::Automatic,
        device_selection,
        kernel_cache: None,
        model_store: None,
        tuning_trace: None,
        memory_limits: manifest.memory_limits.clone(),
        tuning: TuningSettings {
            fresh: false,
            ..manifest.tuning
        },
        ..manifest.clone()
    };
    let unnamed = ArtifactIdentity([0; 32]);
    let package = &mut load.package;
    package.identity = PackageIdentity {
        target: unnamed,
        projector: package.identity.projector.map(|_| unnamed),
    };
    for component in [
        Some(&mut package.target),
        package.projector.as_mut(),
        package.draft.as_mut(),
    ]
    .into_iter()
    .flatten()
    {
        component.identity = unnamed;
    }
    load.definition.artifact_identity = package.identity;
    let load = match &manifest.device_selection {
        crate::options::DeviceSelection::Single(_)
            if manifest.memory_limits == seismic::MemoryLimits::default() =>
        {
            // Hash the exact pre-multi-device P = 1 JSON representation (without
            // `device_selection` or `memory_limits`) so existing uncapped P = 1
            // prepared markers on disk stay valid.
            #[derive(serde::Serialize)]
            struct LegacySinglePreparedManifest<'a> {
                package: &'a magnitude_artifacts::PackageManifest,
                definition: &'a magnitude_family_contracts::ModelDefinition,
                model: &'a crate::options::ResolvedModelPolicy,
                service: &'a magnitude_scheduler::ServiceLimits,
                path: &'a magnitude_executor::ExecutionPath,
                device: &'a DeviceRequest,
                kernel_cache: &'a Option<std::path::PathBuf>,
                model_store: &'a Option<std::path::PathBuf>,
                release: &'a platform::ReleaseRate,
                tuning: &'a TuningSettings,
                tuning_trace: &'a Option<std::path::PathBuf>,
                plan_form: &'a Option<magnitude_executor::PlanForm>,
            }
            let ExecutionManifest {
                ref package,
                ref definition,
                ref model,
                ref service,
                ref path,
                ref device,
                device_selection: _,
                ref kernel_cache,
                ref model_store,
                ref release,
                ref tuning,
                ref tuning_trace,
                ref plan_form,
                memory_limits: _,
            } = load;
            serde_json::to_string(&LegacySinglePreparedManifest {
                package,
                definition,
                model,
                service,
                path,
                device,
                kernel_cache,
                model_store,
                release,
                tuning,
                tuning_trace,
                plan_form,
            })
        }
        crate::options::DeviceSelection::Single(_)
        | crate::options::DeviceSelection::Mesh(_)
        | crate::options::DeviceSelection::AutoMesh { .. } => serde_json::to_string(&load),
    }
    .map_err(|error| internal(error.to_string()))?;
    Ok(TuningCacheKey::of(&format!(
        "prepared {SEARCH_VERSION}\n{load}"
    )))
}

/// How an attempt to load ended, short of failing. What loaded is boxed:
/// a load's results (its domain, its prepared programs) are tens of
/// kilobytes, which every frame that passes an attempt on would otherwise
/// hold again, and an unoptimized build in each of its temporaries.
#[derive(Debug)]
pub enum LoadAttempt<L> {
    Loaded(Box<L>),
    /// A load asked to report tuning units without a stored record
    /// ([`UnpreparedUnits::Report`]) met one. Nothing of the model was
    /// placed, and nothing of the attempt remains: the host has the model's
    /// Prepare run and loads again ([`crate::worker::load_prepared`]).
    Unprepared { planned_prefill_rows: Option<usize> },
}

/// A load's front half: select and open the manifest's device, plan the
/// model on it and prepare its programs from the kernel cache's stored
/// tuning records. A load never searches: at a unit without a record it
/// stops unprepared or prepares the unit at its canonical default, as
/// `unprepared` says.
#[inline(never)]
fn finalize_prepared_draft(
    startup: &Startup,
    draft: ExecutionPlanDraft,
    programs: &mut AttestedPrograms,
    manifest: &ExecutionManifest,
    numerical_profile: &magnitude_executor::ResolvedNumericalProfile,
) -> Result<(ExecutionPlanDraft, Vec<Option<magnitude_executor::assessment::SiteRequest>>), LoadError>
{
    let own_untracked = seismic::ProcessMemory::footprint_now()
        .unwrap_or(0)
        .saturating_sub(startup.reading.room_after(&startup.ledgers).device.allocated());
    let budget = MemoryBudget::live_ledger(
        draft.device().topology(),
        draft.device().executor(),
        &startup.reading,
        &startup.ledgers,
        AttestedPrograms::DEVICE_BYTES,
    )
    .credit_prepared_host_footprint(own_untracked);
    let (draft_topology, draft_executor) =
        (draft.device().topology().clone(), draft.device().executor().clone());
    let draft = draft
        .finalize_readout(&manifest.definition, programs.readout_choices(), &budget)
        .and_then(|draft| draft.finalize_sites(|bank| programs.sited_layers(bank)))
        .map_err(|error| LoadError::from(classify_plan_on(error, &draft_topology, &draft_executor)))?;
    if draft.load().readout_choices() != programs.readout_choices() {
        programs
            .discard_readout_choices()
            .map_err(|error| LoadError::from(classify_plan_on(error, &draft_topology, &draft_executor)))?;
    }
    let site_requests = draft.site_requests(numerical_profile).map_err(internal)?;
    Ok((draft, site_requests))
}

#[inline(never)]
fn prepare_from_planned(
    planned: Box<PlannedModel>,
    manifest: &ExecutionManifest,
    package: &Package,
    unprepared: UnpreparedUnits,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<LoadAttempt<PreparedPrograms>, LoadError> {
    let PlannedModel {
        mut startup,
        mut programs_claim,
        qualification_claim,
        draft,
        resident,
        opened,
        state,
        held_pass,
        kernel_cache,
        numerical_profile,
    } = *planned;
    progress(LoadProgress::Initializing);
    let preparing = Instant::now();
    let workers = opened.device().formation_workers();
    opened.device().staff(Some(workers.clone()));
    let report =
        tuning_report(manifest, TracedWork::Load, &numerical_profile, opened.device(), progress)?;
    // The programs' storage is made under its claim, one change with its
    // record.
    let mut programs = match programs_claim.allocate(opened.device(), |charges| {
        AttestedPrograms::prepare_draft(
            &draft,
            charges,
            TuningContext {
                definition: &manifest.definition,
                weights: package,
                observer: &report,
                cache: kernel_cache.as_deref(),
                numerical_profile: &numerical_profile,
                settings: manifest.tuning,
            },
            unprepared,
        )
    }) {
        Ok(programs) => programs,
        Err(CatalogError {
            failure: CatalogFailure::Unprepared { entry, bindings },
            ..
        }) => {
            tracing::info!(
                "no stored tuning record for {entry} [{bindings}]: the load \
                 stops unprepared, before placing anything"
            );
            // The load that follows the Prepare writes the load's trace.
            if let Some(trace) = report.trace {
                trace.abandon().map_err(internal)?;
            }
            return Ok(LoadAttempt::Unprepared {
                planned_prefill_rows: Some(draft.policy().limits().max_prefill_rows),
            });
        }
        Err(error) => return Err(catalog_load_error(opened.device(), error)),
    };
    // Qualification ran, its fixtures freed; the programs' storage stays.
    drop(qualification_claim);
    startup.recorded.record(programs_claim);
    let (draft, site_requests) =
        finalize_prepared_draft(&startup, draft, &mut programs, manifest, &numerical_profile)?;
    let tuned = programs.tuned();
    if let Some(trace) = &report.trace {
        trace.conclude(tuned).map_err(internal)?;
    }
    let formed = opened.device().programs_formed();
    tracing::info!(
        "prepared programs in {:.2} s: {} tuned entries from stored records, \
         {} at canonical defaults for want of one; this process compiled {} programs, {} of them \
         stored ones that did not load (damaged, or declined by the platform)",
        preparing.elapsed().as_secs_f64(),
        tuned.len(),
        programs.unprepared(),
        formed.compiles,
        formed.load_misses,
    );
    report_load_memory("programs prepared", opened.device());
    Ok(LoadAttempt::Loaded(Box::new(PreparedPrograms {
        startup,
        draft,
        resident,
        opened,
        programs,
        site_requests,
        state,
        held_pass,
        workers,
    })))
}

fn prepare(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    selected: Option<platform::SelectedDevice>,
    package: &Package,
    unprepared: UnpreparedUnits,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<LoadAttempt<PreparedPrograms>, LoadError> {
    // A load asked to report stops here when no Prepare of it has finished,
    // or when its Prepare is to search afresh: before the device is opened,
    // so a host that loads in its own process has formed no program when
    // its Prepare runs ([`KernelCache::prepared`]).
    if !prepared_marker_ready(manifest, unprepared)? {
        return Ok(LoadAttempt::Unprepared { planned_prefill_rows: None });
    }
    let planned = match selected {
        Some(selected) => plan_on_selected(catalog, manifest, selected, package, progress.as_ref())?,
        None => plan_on_device(catalog, manifest, package, progress.as_ref())?,
    };
    prepare_from_planned(planned, manifest, package, unprepared, progress)
}

/// A load: one code path whose `unprepared` decides only what happens at a
/// tuning unit without a stored record, which it meets while its programs
/// are prepared, before anything of the model is placed. Honors the
/// manifest's decided [`PlanForm`] without mid-load form toggling or untuned
/// fallback; if an external process steals RAM mid-load, returns
/// `LoadError::InsufficientMemory` cleanly.
pub(crate) fn build(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    unprepared: UnpreparedUnits,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<LoadAttempt<NativeDomain>, LoadError> {
    build_inner(catalog, manifest, None, package, unprepared, progress)
}

pub(crate) fn build_on_selected(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    selected: platform::SelectedDevice,
    package: Arc<Package>,
    unprepared: UnpreparedUnits,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<LoadAttempt<NativeDomain>, LoadError> {
    build_inner(catalog, manifest, Some(selected), package, unprepared, progress)
}

fn build_inner(
    catalog: Rc<Devices>,
    manifest: &ExecutionManifest,
    selected: Option<platform::SelectedDevice>,
    package: Arc<Package>,
    unprepared: UnpreparedUnits,
    progress: Rc<dyn Fn(LoadProgress)>,
) -> Result<LoadAttempt<NativeDomain>, LoadError> {
    // The load is one change of the process's memory, until everything it
    // leaves behind has dropped: the owner reads between its allocations,
    // each recorded as it is made, and a failed load's frees are part of it.
    let _load = OpenChange::begin(Ledgers::process().changes());
    let planning = seismic::PlanningSession::begin();
    let prepared = match prepare(catalog, manifest, selected, &package, unprepared, progress.clone())? {
        LoadAttempt::Loaded(prepared) => prepared,
        LoadAttempt::Unprepared { planned_prefill_rows } => {
            return Ok(LoadAttempt::Unprepared { planned_prefill_rows })
        }
    };
    let sealed = seal_graphs(prepared, manifest, planning)?;
    let imported = import_target(sealed, manifest, &package, &progress)?;
    let domain = assemble_domain(imported, manifest, package, &progress)?;
    Ok(LoadAttempt::Loaded(domain))
}

/// A load whose graphs are sealed and whose plan is admitted on the device
/// it opened ([`seal_graphs`]): what its target import starts from.
struct SealedLoad {
    startup: Box<Startup>,
    /// The plan before the weight cap: every expert resident.
    resident: Box<ExecutionPlanDraft>,
    /// The plan the load runs, which its pricing derives its step from
    /// ([`LoadPricing`]).
    planned: ExecutionPlanDraft,
    execution_plan: ExecutionPlan,
    device: Rc<seismic::Device>,
    device_selector: ExecutorSelector,
    programs: Rc<AttestedPrograms>,
    resource_identity: ResourceDomainId,
    site_requests: Vec<Option<magnitude_executor::assessment::SiteRequest>>,
    head_enabled: bool,
    phase_started: Instant,
}

/// The load's graphs prepared, planned and sealed, and its plan admitted
/// at the resources they need: the load's preparation off the calling
/// thread ends here.
fn seal_graphs(
    prepared: Box<PreparedPrograms>,
    manifest: &ExecutionManifest,
    planning: seismic::PlanningSession,
) -> Result<Box<SealedLoad>, LoadError> {
    let PreparedPrograms {
        startup,
        draft,
        resident,
        opened,
        mut programs,
        site_requests,
        state,
        held_pass,
        workers,
    } = *prepared;
    let limits = draft.policy().limits();
    let head_enabled = draft.policy().selection().head;
    let mut phase_started = Instant::now();
    let target_graphs = programs
        .prepare_target_graphs(
            opened.device(),
            draft.load(),
            &manifest.definition.decoder,
            &state,
            draft.programs().target(),
            limits,
            held_pass,
            &workers,
        )
        .map_err(internal)?;
    let target_readout_graphs = programs
        .prepare_target_readout_graphs(
            opened.device(),
            draft.load(),
            &manifest.definition.decoder,
            limits,
        )
        .map_err(internal)?;
    programs
        .prepare_auxiliary_graphs(
            opened.device(),
            draft.load(),
            &manifest.definition,
            draft.programs(),
            &state,
            limits,
            draft.policy().method(),
        )
        .map_err(internal)?;
    let resources = ResourcePlanner::plan_with_state(
        state,
        &target_graphs,
        &target_readout_graphs,
        programs.drafter_graphs(),
        programs.vision_graphs().map(|graphs| graphs.as_ref()),
        programs
            .state_graphs()
            .ok_or_else(|| internal("prepared program set has no state graphs"))?
            .as_ref(),
    )
    .map_err(internal)?;
    report_sealed_graphs(
        &target_graphs,
        &programs,
        opened.device().graph_cost(),
        resources.arena_bytes(),
    );
    programs.install_target_graphs(target_graphs);
    programs.install_target_readout_graphs(target_readout_graphs);
    // The plan the load runs, which its pricing derives its step from
    // ([`LoadPricing`]).
    let planned = draft.clone();
    let execution_plan = draft
        .admit(resources)
        .map_err(|error| LoadError::from(classify_plan_on(error, planned.device().topology(), planned.device().executor())))?;
    // The load's preparation off the calling thread is over: its threads
    // are taken back from the device and joined.
    opened.device().staff(None);
    drop(workers);
    // Every graph family of the load is checked and sealed: the shapes its
    // checked entries evaluated for them, class by class, and the decoded
    // bundle modules, formation-store cache, and preparation metadata serve
    // nothing further and are released. The moments on either side say what
    // they held.
    report_load_memory("graphs sealed", opened.device());
    programs.release_preparation_metadata();
    opened.device().release_formation_cache();
    let released = planning.finish();
    let trimmed = seismic::return_freed_pages();
    if let Some(released) = released {
        tracing::info!("released {released} evaluated entry shapes, returned {trimmed} freed host bytes");
    } else if trimmed > 0 {
        tracing::info!("returned {trimmed} freed host bytes");
    }
    report_load_phase("graph and resource planning", &mut phase_started);
    report_load_memory("graphs planned", opened.device());
    if opened.selector() != execution_plan.device().selector() {
        return Err(internal(
            "opened device differs from the selected execution plan",
        ));
    }
    let device_selector = opened.selector();
    let resource_identity = ResourceDomainId::new(format!(
        "{}:{}",
        manifest.package.identity,
        opened.selector(),
    ))
    .map_err(internal)?;
    Ok(Box::new(SealedLoad {
        startup: Box::new(startup),
        resident: Box::new(resident),
        planned,
        execution_plan,
        device: Rc::new(opened.into_device()),
        device_selector,
        programs: Rc::new(programs),
        resource_identity,
        site_requests,
        head_enabled,
        phase_started,
    }))
}

/// A load whose resources are allocated and whose target is imported
/// ([`import_target`]): what its domain is made of.
struct ImportedTarget {
    startup: Box<Startup>,
    execution_plan: ExecutionPlan,
    /// The plan before the weight cap: every expert resident.
    resident: Box<ExecutionPlanDraft>,
    /// The plan the load runs, at the slots its import admitted.
    planned: ExecutionPlanDraft,
    plan: Box<ResourcePlan>,
    device: Rc<seismic::Device>,
    device_selector: ExecutorSelector,
    programs: Rc<AttestedPrograms>,
    resources: AllocatedResources,
    resource_identity: ResourceDomainId,
    pools: LoadPools,
    residency: ResidencyStore,
    target: ResidentTarget,
    target_state: magnitude_state::StoreBindings,
    head_state: Option<magnitude_state::StoreBindings>,
    constants_claim: Held,
    request_slot: Claim,
    drafter_reserve: Option<Held>,
    recorded_graphs_reserve: Option<Held>,
    site_requests: Vec<Option<magnitude_executor::assessment::SiteRequest>>,
    head_enabled: bool,
    primes_drafter: bool,
}

/// Remaining startup recorded-graph demand not yet charged to the device's
/// retained driver graph pool (e.g. decode graphs already instantiated by
/// `NativeGraphPool::new` -> `record_decode()` on CUDA).
fn uncharged_recorded_graph_demand(
    mut demand: ClaimDemand,
    already_charged_device: u64,
) -> ClaimDemand {
    demand.device = demand.device.saturating_sub(already_charged_device);
    demand
}

/// Reserve the drafter's resident weights, binding constants, and priming
/// boundary in Phase B1b (after `upload_window` / `target_upload_peak_bytes` is
/// released and before `claim_bank_growth` / `enable_decode_copies_if_headroom`
/// sizes elastic device holdings).
#[inline(never)]
fn reserve_drafter(
    startup: &mut Startup,
    load: &ModelLoadPlan,
    programs: &AttestedPrograms,
    manifest: &ExecutionManifest,
    head_enabled: bool,
    primes_drafter: bool,
    unclaimed_target_device_weights: u64,
) -> Result<Option<Held>, LoadError> {
    if !head_enabled {
        return Ok(None);
    }
    let backend = startup.reader.device().backend();
    let head_weight_demand = load.head_weight_demand().map_err(internal)?;
    let head_device_weights = startup
        .ledgers
        .placed(startup.reader.device(), head_weight_demand)
        .0;
    let boundary_bytes = if primes_drafter {
        let decoder = &manifest.definition.decoder;
        manifest.definition.head.as_ref().map_or(
            decoder.hidden * decoder.activation_dtype.bytes() as u64,
            |head| head.conditioning_width(decoder) * if head.residual_conditioning() { 4 } else { decoder.activation_dtype.bytes() as u64 },
        )
    } else {
        0
    };
    let available_room = Some(
        startup
            .reading
            .room_after(&startup.ledgers)
            .device
            .room()
            .saturating_sub(unclaimed_target_device_weights)
            .saturating_sub(head_device_weights)
            .saturating_sub(boundary_bytes),
    );
    let head_allocs = programs
        .drafter_graphs()
        .map_or(Ok(Vec::new()), |graphs| graphs.binding_constant_allocations())
        .map_err(internal)?;
    let head_binding_constants = magnitude_executor::device_claim_bytes_for_allocations(
        backend,
        head_allocs,
        available_room,
    )
    .map_err(internal)?;
    let drafter_extra_device = head_binding_constants
        .checked_add(boundary_bytes)
        .ok_or_else(|| internal("drafter reserve bytes overflow"))?;
    let drafter_demand = head_weight_demand
        .checked_plus(ClaimDemand {
            device: drafter_extra_device,
            ..ClaimDemand::default()
        })
        .ok_or_else(|| internal("drafter reserve bytes overflow"))?;
    Ok(Some(startup.claim_as(
        "drafter reserve",
        CommittedKind::Component,
        drafter_demand,
    )?))
}

/// The sealed load's resources allocated and every allocation after the
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn allocate_target_resources(
    scratch: &mut Held,
    device: &seismic::Device,
    execution_plan: &ExecutionPlan,
    resource_identity: ResourceDomainId,
    programs: &AttestedPrograms,
    ledgers: &DeviceLedgers,
) -> Result<AllocatedResources, LoadError> {
    let target_graphs = programs
        .target_graphs()
        .ok_or_else(|| internal("qualified program set has no target graphs"))?;
    let target_readout_graphs = programs
        .target_readout_graphs()
        .ok_or_else(|| internal("qualified program set has no target readout graphs"))?;
    let state_graphs = programs
        .state_graphs()
        .ok_or_else(|| internal("qualified program set has no state graphs"))?;
    scratch
        .allocate(device, |charges| {
            ResourceAllocator::allocate(
                execution_plan,
                charges,
                resource_identity,
                target_graphs,
                target_readout_graphs,
                programs.drafter_graphs(),
                programs.vision_graphs().map(|graphs| graphs.as_ref()),
                state_graphs.as_ref(),
                ledgers,
            )
        })
        .map_err(|error| internal(error.to_string()))
}

/// Post-import Phase B1b drafter reservation, floor bank claim, and bank open
/// when the target was imported without its bank (`floor_demand` present).
/// Extracted out of [`import_target`] to keep both functions below the
/// workspace 64 KiB `large_stack_frames` stack frame limit.
///
/// Transient `head_upload_peak_bytes` is NOT held across `claim_bank_growth`:
/// `assemble_domain` imports the drafter head while the bank is still locked
/// at `bank.floor()` (`BankPhase::Loading`) and immediately releases the
/// transient upload window before `seal_load` -> `settle_bank_after_startup`
/// grows elastic slots past floor.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn open_target_bank_after_import(
    startup: &mut Startup,
    device: &seismic::Device,
    programs: &AttestedPrograms,
    manifest: &ExecutionManifest,
    package: &Arc<Package>,
    residency: &mut ResidencyStore,
    weights: &mut Held,
    target: &mut ResidentTarget,
    execution_plan: ExecutionPlan,
    planned: ExecutionPlanDraft,
    floor_demand: ClaimDemand,
    defer_bank_floor: bool,
    head_enabled: bool,
    primes_drafter: bool,
    remaining_target_device_weights: u64,
) -> Result<(ExecutionPlan, ExecutionPlanDraft, Option<Held>), LoadError> {
    // Refresh `startup.reading` once after `release_upload()` so
    // `drafter_reserve` and `claim_bank_growth` observe live post-import
    // device and host headroom. Reserve only the resident drafter footprint
    // (`drafter_reserve`) BEFORE opening the bank at floor; transient
    // `head_upload_peak_bytes` is claimed and immediately released in
    // `assemble_domain` before elastic bank growth (`settle_bank_after_startup`).
    startup.reading = startup.reader.settled_read(&startup.ledgers);
    let drafter_reserve = reserve_drafter(
        startup,
        execution_plan.load(),
        programs,
        manifest,
        head_enabled,
        primes_drafter,
        remaining_target_device_weights,
    )?;
    let (sized_plan, sized_planned, mut bank_growth) =
        startup.claim_bank_growth(execution_plan, planned, floor_demand, defer_bank_floor)?;
    residency
        .prepare_target_bank(&startup.ledgers, sized_plan.clone(), &mut bank_growth, defer_bank_floor)
        .map_err(|error| import_refused(&error, device, &startup.ledgers))?;
    let bank_claim_for_open = if defer_bank_floor { &mut bank_growth } else { weights };
    bank_claim_for_open.allocate(device, |charges| {
        residency
            .open_target_bank(charges, package, target)
            .map_err(|error| import_refused(&error, device, &startup.ledgers))
    })?;
    startup.recorded.record(bank_growth);
    Ok((sized_plan, sized_planned, drafter_reserve))
}

/// target import claimed, then the target imported at what its claim admits.
fn import_target(
    sealed: Box<SealedLoad>,
    manifest: &ExecutionManifest,
    package: &Arc<Package>,
    progress: &Rc<dyn Fn(LoadProgress)>,
) -> Result<Box<ImportedTarget>, LoadError> {
    let SealedLoad {
        mut startup,
        resident,
        planned,
        execution_plan,
        device,
        device_selector,
        programs,
        resource_identity,
        site_requests,
        head_enabled,
        mut phase_started,
    } = *sealed;
    let plan = Box::new(execution_plan.resources().clone());
    let target_graphs = programs
        .target_graphs()
        .ok_or_else(|| internal("qualified program set has no target graphs"))?;
    let planned_target_device_weights = execution_plan
        .load()
        .target_weight_demand()
        .map_err(internal)?
        .device;
    // A tiered bank prices and paces every promotion by the transfer queue's
    // line (`PointRequest::TierCopy`). Measure it before the post-sealing
    // reading and before `claim_target_import` fills VRAM with the expert
    // bank, so even a tight GPU whose bank leaves no room above its floor
    // measures cleanly with zero bank evictions and any one-time driver
    // overhead is already reflected in `startup.reading`.
    if execution_plan.load().expert_bank().is_some_and(magnitude_executor::ExpertBankPlan::tiered) {
        measure_tier_copy(manifest.kernel_cache.as_deref(), &device, &startup.ledgers)?;
    }
    // The device's store ledgers as the planned load sizes its state; every
    // allocation from here is claimed on them from one post-sealing reading
    // taken now (after `seal_graphs` dropped its workers and shapes).
    startup.ledgers = startup.ledgers.shaped(Arc::new(LoadShape::of(&execution_plan)));
    startup.reading = startup.reader.settled_read(&startup.ledgers);
    let scratch_demand = plan.scratch_demand().map_err(internal)?;
    let mut scratch = startup.claim_as(
        "graph scratch",
        CommittedKind::Arena,
        scratch_demand,
    )?;
    let resources = allocate_target_resources(
        &mut scratch,
        &device,
        &execution_plan,
        resource_identity.clone(),
        &programs,
        &startup.ledgers,
    )?;
    startup.recorded.record(scratch);
    report_load_phase("resource allocation", &mut phase_started);
    report_load_memory("resources allocated", &device);
    let host_tables = execution_plan.load().host_table_bytes().map_err(|error| internal(error.to_string()))?;
    let host_tables = startup.claim("host tables", ClaimDemand { host: host_tables, ..ClaimDemand::default() })?;
    // The allocations after the target import are claimed before it, so the
    // import's bank holds what they leave.
    // The state stores' address tables lie outside the pool: a claim of
    // their own, charged as the stores are made and held for the domain's
    // life.
    let table_bytes = plan
        .target_state()
        .table_bytes()
        .and_then(|target| {
            plan.head_state()
                .map_or(Ok(0), |state| state.table_bytes())
                .and_then(|head| target.checked_add(head).ok_or_else(|| "state table charge overflows".to_owned()))
        })
        .map_err(internal)?;
    let mut state_tables = startup.claim_as("state tables", CommittedKind::StateTables, ClaimDemand { device: table_bytes, ..ClaimDemand::default() })?;
    // What admission needs for one request to make progress is its opening
    // reservation, the request slot: committed beside the weights and the
    // bank's floor, before the import, so the bank never imports into it,
    // and held for the domain's life. The state stores' first slabs are
    // granules within it. Every request's rows past it are reserved as it
    // opens and grows, the bank yielding them by relief.
    let slot = magnitude_executor::request_slot_bytes(&execution_plan).map_err(internal)?;
    let request_slot = startup
        .ledgers
        .changes()
        .change(|keeping| {
            let demand = ClaimDemand { device: slot, ..ClaimDemand::default() };
            startup.ledgers.claim_request_slot_at(&keeping.claims(), &startup.reading, startup.reader.device(), demand)
        })
        .map_err(|short| refused("one request's opening", short, &startup.ledgers))?;
    let target_binding_constants = magnitude_executor::device_claim_bytes_for_allocations(
        device.backend(),
        target_graphs.binding_constant_allocations().map_err(internal)?,
        Some(
            startup
                .reading
                .room_after(&startup.ledgers)
                .device
                .room()
                .saturating_sub(planned_target_device_weights),
        ),
    )
    .map_err(internal)?;
    let constants_claim = startup.claim_as(
        "target binding constants",
        CommittedKind::Arena,
        ClaimDemand { device: target_binding_constants, ..ClaimDemand::default() },
    )?;
    // A drafter that keeps its own history is primed by the warm-up; a draft
    // head reading the target's history keeps none to prime.
    let primes_drafter = head_enabled
        && !matches!(
            manifest.model.method,
            ResolvedMethod::Mtp {
                history: HeadHistory::Target,
                ..
            }
        );
    // Reserve only the startup recorded-graph headroom NOT already charged to
    // the device's retained graph pool during `allocate_target_resources`
    // (`NativeGraphPool::new` -> `record_decode()` on CUDA), so already-
    // instantiated graphs are never double-counted while un-instantiated
    // warm-up / Vulkan graphs stay protected from bank growth.
    let recorded_graphs_demand = uncharged_recorded_graph_demand(
        plan.recorded_graph_demand(device.graph_cost()).map_err(internal)?,
        device.recorded_graph_bytes(),
    );
    let recorded_graphs_reserve = (recorded_graphs_demand.bytes() > 0)
        .then(|| startup.claim_as("recorded graphs", CommittedKind::Arena, recorded_graphs_demand))
        .transpose()?;
    // Each store's one granule pool, opened once at the store's granule
    // BEFORE `claim_target_import`: each pool allocates its absent granule
    // (claimed at the load's reading) and the initial state stores allocate
    // their first slabs (and any first-block rounding in the state pool) so
    // `claim_target_import` sizes the expert bank to what they actually leave.
    let pools = LoadPools::open_at(&device, &startup.ledgers, Some(&startup.reading), &execution_plan)
        .map_err(|error| open_pool_error(error, &startup.ledgers))?;
    let target_state = state_tables.allocate(&device, |charges| plan.allocate_target_state(charges, pools.state_pools())).map_err(internal)?;
    let head_state = plan
        .head_state()
        .map(|state| state_tables.allocate(&device, |charges| state.allocate(charges, pools.state.clone())).map_err(internal))
        .transpose()?;
    // The served file's volume as the job probed it; with no record it reads
    // at its bounds until a later load's.
    if let Some(root) = &manifest.kernel_cache {
        adopt_volumes(root, &device, package.target(), execution_plan.load().expert_bank()).map_err(internal)?;
    }
    // Phase B1a: import any oversized front weights (`ImportPlan::front`, e.g.
    // `output.weight` / `token_embd.weight`) one-by-one before claiming the
    // rest of the target weights, dropping each front upload window immediately
    // after its tensor lands so it never coexists with the full target weight
    // footprint. Then reserve the tighter tail upload window and claim the
    // remaining target weights.
    let initial_plan_for_front = match execution_plan
        .load()
        .expert_bank()
        .filter(|bank| !bank.resident)
        .map(|bank| bank.floor())
    {
        Some(floor) => execution_plan
            .clone()
            .with_load_slots(floor, 0)
            .map_err(|error| internal(error.to_string()))?,
        None => execution_plan.clone(),
    };
    let mut residency = ResidencyStore::for_target_without_bank(
        device.clone(),
        programs.clone(),
        initial_plan_for_front.clone(),
        resource_identity.clone(),
        &startup.ledgers,
        pools.clone(),
    )
    .map_err(|error| internal(error.to_string()))?;
    let mut front_claimed = ClaimDemand::default();
    let front_weights: Vec<_> = initial_plan_for_front
        .load()
        .target_front_weights()
        .map_err(internal)?
        .into_iter()
        .cloned()
        .collect();
    if !front_weights.is_empty() {
        for weight in front_weights {
            let weight_demand = initial_plan_for_front
                .load()
                .weight_storage_demand(&weight)
                .map_err(internal)?;
            let mut front_weight = startup.claim("target import", weight_demand)?;
            let front_upload_demand = ClaimDemand {
                device: weight.source_bytes,
                staged: weight.source_bytes,
                ..ClaimDemand::default()
            };
            let front_upload =
                startup.claim_as("target import", CommittedKind::Upload, front_upload_demand)?;
            front_weight.allocate(&device, |charges| {
                residency
                    .preload_target_weight(charges, front_upload, &manifest.definition, package, &weight)
                    .map_err(|error| import_refused(&error, &device, &startup.ledgers))
            })?;
            startup.recorded.record(front_weight);
            front_claimed = front_claimed
                .checked_plus(weight_demand)
                .ok_or_else(|| internal("front weight claim demand overflows"))?;
        }
    }
    let target_upload = execution_plan.load().target_upload_demand().map_err(internal)?;
    let upload_window = startup.claim_as("target import", CommittedKind::Upload, target_upload)?;
    // For a streamed expert bank (`!bank.whole()`), claim only the bank's floor
    // beside `upload_window`, import non-banked target weights, release
    // `upload_window`, and THEN size and open the bank's slots past floor so
    // transient `target_upload_peak_bytes` never steals bank slots.
    let ImportClaim { mut execution_plan, mut planned, floor_demand, defer_bank_floor, mut weights } =
        startup.claim_import(execution_plan, planned, front_claimed)?;
    startup.recorded.record(state_tables);
    // A linked host tier backs to its load-time slots from the bank's open
    // (`ExpertBank::back_host`): its claim is split from the target import's
    // before opening the bank.
    if !defer_bank_floor && initial_plan_for_front.load().expert_bank().is_some() {
        residency
            .split_bank_records(&mut weights)
            .map_err(|error| internal(error.to_string()))?;
    }
    residency.with_upload(upload_window);
    // The rows steps name of a streamed table are kept beside the kernels,
    // for the next load of the model.
    if let Some(cache) = &manifest.kernel_cache {
        residency.keep_table_rows(cache.join("table-rows"));
        residency.keep_cpu_site(stored_cpu_site(cache, &device, &site_requests).map_err(internal)?);
    }
    let import_progress = progress.clone();
    let observer = Box::new(move |completed_bytes, total_bytes| {
        import_progress(LoadProgress::ImportingWeights {
            completed_bytes,
            total_bytes,
        });
    });
    // The import and its record, its host tables' row caches with it, are
    // one change: the caches charged to their own claim.
    let mut target = weights.allocate(&device, |charges| {
        if floor_demand.is_some() {
            residency.load_target_without_bank(charges, &manifest.definition, package, &host_tables, observer)
        } else {
            residency.load_target(charges, &manifest.definition, package, &host_tables, observer)
        }
        .map_err(|error| import_refused(&error, &device, &startup.ledgers))
    })?;
    residency.release_upload();
    device.release_formation_cache();
    let trimmed = seismic::return_freed_pages();
    if trimmed > 0 {
        tracing::info!("returned {trimmed} freed host bytes after weight import");
    }
    // Phase B1b: `upload_window` (`target_upload_peak_bytes`) is released, so
    // the drafter's resident weights, binding constants, and priming boundary
    // never overlap with target import staging.
    let mut drafter_reserve = None;
    if let Some(floor_demand) = floor_demand {
        let remaining_target_weights = planned_target_device_weights.saturating_sub(floor_demand.device);
        let (sized_plan, sized_planned, drafter) = open_target_bank_after_import(
            &mut startup,
            &device,
            &programs,
            manifest,
            package,
            &mut residency,
            &mut weights,
            &mut target,
            execution_plan,
            planned,
            floor_demand,
            defer_bank_floor,
            head_enabled,
            primes_drafter,
            remaining_target_weights,
        )?;
        execution_plan = sized_plan;
        planned = sized_planned;
        drafter_reserve = drafter;
    } else if execution_plan.load().expert_bank().is_some() {
        drafter_reserve = reserve_drafter(
            &mut startup,
            execution_plan.load(),
            &programs,
            manifest,
            head_enabled,
            primes_drafter,
            0,
        )?;
    }
    programs.release_target_imports(
        execution_plan.load(),
        ReloadableComponents {
            drafter: head_enabled,
            vision: manifest.definition.vision.is_some(),
        },
    );
    startup.recorded.record(weights);
    startup.recorded.record(host_tables);
    tracing::info!(
        "resident target imported in {:.2} s ({} distinct weights)",
        phase_started.elapsed().as_secs_f64(),
        residency.len(),
    );
    let import = residency.import_report();
    if import.batches != 0 {
        tracing::info!(
            "import {} weights in {} batches: prepare {:.3} s, submit {:.3} s, \
             wait {:.3} s, publish {:.3} s",
            import.weights,
            import.batches,
            import.preparing.as_secs_f64(),
            import.submitting.as_secs_f64(),
            import.waiting.as_secs_f64(),
            import.publishing.as_secs_f64(),
        );
    }
    report_load_memory("target imported", &device);
    Ok(Box::new(ImportedTarget {
        startup,
        execution_plan,
        resident,
        planned,
        plan,
        device,
        device_selector,
        programs,
        resources,
        resource_identity,
        pools,
        residency,
        target,
        target_state,
        head_state,
        constants_claim,
        request_slot,
        drafter_reserve,
        recorded_graphs_reserve,
        site_requests,
        head_enabled,
        primes_drafter,
    }))
}

/// The imported load's domain: its optional components' loaders and its
/// state allocated, the domain made of them, warmed up and priced.
fn assemble_domain(
    imported: Box<ImportedTarget>,
    manifest: &ExecutionManifest,
    package: Arc<Package>,
    progress: &Rc<dyn Fn(LoadProgress)>,
) -> Result<Box<NativeDomain>, LoadError> {
    let ImportedTarget {
        mut startup,
        execution_plan,
        resident,
        planned,
        plan,
        device,
        device_selector,
        programs,
        resources,
        resource_identity,
        pools,
        residency,
        target,
        target_state,
        head_state,
        constants_claim,
        request_slot,
        drafter_reserve,
        recorded_graphs_reserve,
        site_requests,
        head_enabled,
        primes_drafter,
    } = *imported;
    let mut phase_started = Instant::now();
    progress(LoadProgress::Finalizing);
    let definition = Rc::new(manifest.definition.clone());
    let head_loader = head_enabled
        .then(|| ComponentLoader::head(residency, definition.clone(), package.clone()))
        .transpose()
        .map_err(|error| internal(error.to_string()))?;
    // Phase B1b: before `ExecutorDomain` exists and while any streamed expert
    // bank is still locked at `bank.floor()` (`BankPhase::Loading`, before
    // `seal_load` -> `settle_bank_after_startup` / `begin_host_backing`),
    // pre-import the drafter head while `drafter_reserve` and `request_slot`
    // are temporarily released. No bank can grow into `request_slot` during
    // this synchronous startup phase, `head_upload_peak_bytes` is claimed and
    // immediately released by `loader.import` (`release_upload()`), and
    // `request_slot` is immediately re-claimed before constructing the domain.
    let (drafter_reserve, request_slot) = match head_loader.as_ref() {
        Some(loader) => {
            startup.reading = startup.reader.settled_read(&startup.ledgers);
            let slot_bytes = request_slot.bytes();
            startup.ledgers.changes().change(|_| {
                drop(drafter_reserve);
                drop(request_slot);
            });
            let head_weight_demand = execution_plan
                .load()
                .head_weight_demand()
                .map_err(internal)?;
            let head_peak = execution_plan.load().head_upload_peak_bytes();
            let import_result = startup.ledgers.changes().change(|keeping| {
                let claiming = &keeping.claims();
                let weights = startup
                    .ledgers
                    .claim_at(
                        claiming,
                        &startup.reading,
                        startup.reader.device(),
                        CommittedKind::Component,
                        head_weight_demand,
                    )
                    .map_err(|short| refused("the drafter head weights", short, &startup.ledgers))?;
                let upload = startup
                    .ledgers
                    .claim_at(
                        claiming,
                        &startup.reading,
                        startup.reader.device(),
                        CommittedKind::Upload,
                        ClaimDemand { device: head_peak, staged: head_peak, ..ClaimDemand::default() },
                    )
                    .map_err(|short| refused("the drafter head upload", short, &startup.ledgers))?;
                loader
                    .import(weights, upload)
                    .map(|_| ())
                    .map_err(|error| import_refused(&error, &device, &startup.ledgers))
            });
            import_result?;
            device.release_formation_cache();
            let trimmed = seismic::return_freed_pages();
            if trimmed > 0 {
                tracing::info!("returned {trimmed} freed host bytes after head import");
            }
            let reclaimed_slot = startup
                .ledgers
                .changes()
                .change(|keeping| {
                    let demand = ClaimDemand { device: slot_bytes, ..ClaimDemand::default() };
                    startup.ledgers.claim_request_slot_at(
                        &keeping.claims(),
                        &startup.reading,
                        startup.reader.device(),
                        demand,
                    )
                })
                .map_err(|short| refused("one request's opening", short, &startup.ledgers))?;
            (None, reclaimed_slot)
        }
        None => (drafter_reserve, request_slot),
    };
    let vision_loader = definition
        .vision
        .as_ref()
        .map(|_| {
            let store = ResidencyStore::for_component(
                device.clone(),
                programs.clone(),
                execution_plan.clone(),
                resource_identity.clone(),
                &startup.ledgers,
                pools.clone(),
            )?;
            ComponentLoader::vision(store, definition.clone(), package.clone())
        })
        .transpose()
        .map_err(|error| internal(error.to_string()))?;
    // All mandatory startup allocations (weights, KV floor, expert bank,
    // drafter) are now claimed on `startup.ledgers`. Opportunistically pin a
    // second decode-class graph copy ONLY from true surplus beyond the elastic
    // serving headroom not yet allocated at startup (full-context KV growth,
    // any 1-place elastic prefill arena beyond the shared startup arena, and
    // lazy vision serving headroom), because CUDA's graph pool retains
    // instantiated graph memory monotonically for the worker's lifetime.
    let reserved_serving_device_bytes = {
        let res = execution_plan.resources();
        let bytes = res.bytes();
        let startup_state = bytes.history.saturating_add(bytes.recurrent_banks);
        let elastic_kv = res
            .capacity()
            .workload_state_bytes
            .saturating_sub(startup_state);
        let prefill_floor_elastic = programs
            .target_graphs()
            .and_then(|tg| {
                let covered = tg.covered_workspace_bytes(resources.arena_bytes());
                tg.group_demand_beyond(1, covered).ok()
            })
            .map_or(0, |d| d.device);
        let vision_headroom = if vision_loader.is_some() {
            let vision_upload = execution_plan.load().vision_upload_peak_bytes();
            let vision_consts = programs
                .vision_graphs()
                .and_then(|vg| vg.binding_constant_bytes().ok())
                .unwrap_or(0);
            let vision_runtime = programs
                .vision_graphs()
                .and_then(|vg| vg.max_runtime_slot_demand(&device).ok())
                .map_or(0, |demand| startup.ledgers.placed(&device, demand).0);
            let vision_device_weights = execution_plan
                .load()
                .vision_weight_demand()
                .map_or(bytes.vision_weights, |d| startup.ledgers.placed(&device, d).0);
            let head_device_weights = execution_plan
                .load()
                .head_weight_demand()
                .map_or(bytes.head_weights, |d| startup.ledgers.placed(&device, d).0);
            let vision_need = vision_device_weights
                .saturating_add(vision_consts)
                .saturating_add(vision_upload.max(vision_runtime));
            let unified = startup.ledgers.host().store() == startup.ledgers.device().store();
            if !unified && head_enabled {
                // Discrete GPU: drafter head parks to host RAM during vision encode.
                vision_need.saturating_sub(head_device_weights)
            } else {
                vision_need
            }
        } else {
            0
        };
        let head_binding_headroom = if head_enabled {
            programs
                .drafter_graphs()
                .and_then(|dg| dg.binding_constant_bytes().ok())
                .unwrap_or(0)
        } else {
            0
        };
        if let Some(bank) = execution_plan.load().expert_bank().filter(|b| b.may_hold_homes()) {
            // An elastic bank whose ceiling holds every expert settles to whole
            // residency at short contexts and shrinks toward `floor()` only if
            // KV grows near max-context. Reserve enough room for BOTH:
            // (a) growing the bank from `bank.slots` to `bank.ceiling` plus the
            //     whole-bank prefill pass (`whole_pass_cap`) so short-context
            //     prompts never evict whole residency, AND
            // (b) full-context `elastic_kv` net of the bank's reclaimable cache
            //     above `floor()`.
            let bank_at_start = bank.resident_charge(bank.slots).unwrap_or(0);
            let bank_at_ceiling = bank.resident_charge(bank.ceiling).unwrap_or(bank_at_start);
            let bank_at_floor = bank.resident_charge(bank.floor()).unwrap_or(0);
            let bank_to_ceiling = bank_at_ceiling.saturating_sub(bank_at_start);
            let bank_reclaimable = bank_at_start.saturating_sub(bank_at_floor);
            let whole_places = bank.whole_pass_cap(execution_plan.policy().limits().max_launch_rows as u64);
            let prefill_whole_elastic = programs
                .target_graphs()
                .and_then(|tg| {
                    let covered = tg.covered_workspace_bytes(resources.arena_bytes());
                    tg.group_demand_beyond(whole_places, covered).ok()
                })
                .map_or(prefill_floor_elastic, |d| d.device.max(prefill_floor_elastic));
            let short_context_reserve = bank_to_ceiling
                .saturating_add(prefill_whole_elastic)
                .saturating_add(vision_headroom)
                .saturating_add(head_binding_headroom);
            let full_context_reserve = elastic_kv
                .saturating_sub(bank_reclaimable)
                .saturating_add(prefill_floor_elastic)
                .saturating_add(vision_headroom)
                .saturating_add(head_binding_headroom);
            short_context_reserve.max(full_context_reserve)
        } else {
            elastic_kv
                .saturating_add(prefill_floor_elastic)
                .saturating_add(vision_headroom)
                .saturating_add(head_binding_headroom)
        }
    };
    resources.enable_decode_copies_if_headroom(&device, reserved_serving_device_bytes);
    let (mut domain, mut bindings) = ExecutorDomain::new(
        Rc::new(execution_plan),
        definition,
        startup.reader,
        programs,
        resources,
        head_loader,
        vision_loader,
        target,
        target_state,
        head_state,
        startup.recorded,
        constants_claim,
        request_slot,
    )
    .map_err(|error| domain_refused(error, &startup.ledgers))?;
    report_load_phase("state and domain allocation", &mut phase_started);
    report_load_memory("domain allocated", &device);
    // Release any remaining pre-claimed drafter reserve into the ledger.
    // Head weights were already pre-imported (and `head_upload_peak_bytes`
    // released) while the bank was locked at `bank.floor()` above, so
    // `domain.bind_head()` only binds the head graphs and constants before
    // `seal_load` -> `settle_bank_after_startup` grows elastic bank slots.
    if let Some(reserve) = drafter_reserve {
        startup.ledgers.changes().change(|_| drop(reserve));
    }
    if head_enabled {
        // Absorb one-time `open_target_bank` / driver / graph host RSS into
        // `others` before `bind_head()` claims head binding constants.
        domain.settle_startup_memory();
        retry_on_startup_capacity(
            &mut domain,
            |domain| domain.bind_head(),
            |domain, cap| relieve_startup_capacity(domain, cap),
        )
        .map_err(|error| domain_refused(error, &startup.ledgers))?;
    }
    if let Some(reserve) = recorded_graphs_reserve {
        startup.ledgers.changes().change(|_| drop(reserve));
    }
    // What the load is doing from its pricing and warm-up until it serves, in
    // the process's report on demand (`magnitude_executor::diagnostics`).
    // Price the load BEFORE `warm_up` so a tiered bank's `TierCopyCosts`
    // (already measured before `open_target_bank`) and cost lines are installed
    // before the warm-up forward runs any demand miss or bank release.
    let phase = magnitude_executor::diagnostics::Phase::new(
        "load",
        "pricing the load: its step, shrink moves and host storage's routes",
    );
    let bank = planned
        .load()
        .expert_bank()
        .map(|bank| -> Result<BankPricing, LoadError> {
            let lines = domain.expert_bank_lines().ok_or_else(|| internal("a streamed load opened no expert bank"))?;
            BankPricing::new(manifest, bank, lines, site_requests)
        })
        .transpose()?;
    let pricing = LoadPricing::new(manifest, *resident, planned, (*device).clone(), bank)?;
    domain
        .measure_load(load_measures(&pricing).map_err(internal)?, &mut bindings)
        .map_err(|error| domain_refused(error, &startup.ledgers))?;
    phase.enter("warm-up forward");
    let bindings = warm_up(&mut domain, bindings, primes_drafter)?;
    // Hard load-phase barrier (Pillar 3): seal `BankPhase::Loading` ->
    // `BankPhase::Serving` only after ALL committed load allocations,
    // `bind_head()`, `measure_load()`, and `warm_up()` graph recording have
    // completed, then grow the elastic device bank and start background
    // host-tier backing against settled post-warmup headroom.
    domain.seal_load(magnitude_executor::LoadComplete::sealed());
    domain
        .settle_bank_after_startup()
        .map_err(|error| domain_refused(error, &startup.ledgers))?;
    domain
        .begin_host_backing()
        .map_err(|error| domain_refused(error, &startup.ledgers))?;
    phase.enter("loaded memory report");
    report_loaded_memory(&domain, &device).map_err(internal)?;
    phase.enter("serving");
    Ok(Box::new(NativeDomain {
        domain,
        bindings,
        plan: *plan,
        device: device_selector,
        opened_device: (*device).clone(),
        pricing,
    }))
}

/// The load's sealed target graphs, reported: the seal, the census beside
/// what it costs on the device, and the host heap the graphs hold against
/// what the plan held them to. A frame of its own: the report's values are
/// many, and the load's frame would hold each one.
fn report_sealed_graphs(
    target_graphs: &magnitude_executor::PreparedTargetGraphs,
    programs: &AttestedPrograms,
    graph_cost: seismic::GraphCost,
    arena_bytes: u64,
) {
    let seal = target_graphs.seal_report();
    tracing::info!(
        "sealed {} target graph classes ({} graphs) in {:.2} s; a group's pass covers at most {} rows; workspace arena {} bytes",
        seal.classes,
        seal.sealed_graphs,
        seal.seconds,
        target_graphs.pass_rows(),
        arena_bytes
    );
    // What the target's graphs are made of, beside what they cost on this
    // device: what each launch in flight beside another holds, its
    // decode launches' pinned graphs, as the family is charged for it
    // (`LaunchGraphs::pinned`), and its largest launch
    // class's, which the family's live slots hold of its device's graph
    // budget.
    let family = target_graphs.family();
    let census = family.census();
    // The family was charged at this cost, so its every census prices.
    let cost = |graphs: seismic::GraphCensus| {
        let bytes = graph_cost
            .bytes(graphs)
            .expect("a charged family's graphs price at its device's cost");
        bytes.device + bytes.upload
    };
    let pinned = family.graphs().pinned;
    // Every plan of a family runs in one of its launches, so it has one.
    let largest = census
        .launches
        .iter()
        .copied()
        .max_by_key(|graphs| cost(*graphs))
        .expect("a target family has a launch class");
    tracing::info!(
        "target graph census: {} layouts; of {} launch classes, each launch in flight beside another replays {} graphs of {} launches ({} bytes charged), the largest {} of {} ({} bytes charged)",
        census.layouts,
        census.launches.len(),
        pinned.graphs,
        pinned.launches,
        cost(pinned),
        largest.graphs,
        largest.launches,
        cost(largest),
    );
    // What the sealed graphs hold on the host against what the plan held
    // them to before any was sealed, from both sides: one line of JSON,
    // beside the memory moments around it (`programs prepared`, `graphs
    // planned`). Each heap is requested bytes, its allocations, and the
    // bound of the allocator's rounding of them, which no plan counts.
    let heap = |heap: seismic::HostHeap| {
        serde_json::json!({
            "bytes": heap.bytes,
            "allocations": heap.allocations,
            "rounding_bound": heap.rounding,
        })
    };
    let graphs = |graphs: &magnitude_executor::SealedGraphsHeap| {
        serde_json::json!({
            "graphs": graphs.graphs,
            "plans": heap(graphs.plans),
            "storage": heap(graphs.storage),
            "owned": heap(graphs.owned),
        })
    };
    let held = seal.held();
    let total = |graphs: &magnitude_executor::SealedGraphsHeap, constants: seismic::HostHeap| {
        graphs
            .heap()
            .and_then(|graphs| graphs.plus(constants))
            .map(heap)
    };
    tracing::info!(
        "sealed graph host heap {}",
        serde_json::json!({
            "planned_exact": seal.planned.exact(),
            "planned_at_most": graphs(&seal.planned.at_most),
            "planned_at_least": graphs(&seal.planned.at_least),
            "planned_constants": heap(seal.planned.constants),
            "planned_at_most_total": total(&seal.planned.at_most, seal.planned.constants),
            "planned_at_least_total": total(&seal.planned.at_least, seal.planned.constants),
            "held": graphs(&held),
            "held_constants": heap(seal.constants),
            "held_total": total(&held, seal.constants),
        })
    );
    if let Some(state_graphs) = programs.state_graphs() {
        tracing::info!(
            "state copy graph host heap {}",
            serde_json::json!({
                "planned": heap(state_graphs.planned_host_heap()),
                "held": heap(state_graphs.host_heap()),
            })
        );
    }
}

/// A host tier's copies' points (`PointRequest::TierCopy`: the transfer
/// queue's line, which every promotion is priced and paced by), measured on
/// the load's own device before `claim_target_import` fills VRAM with the
/// expert bank where its kernel cache holds none yet. A promotion is never
/// priced without the line, so no tiered load streams before it is stored; it
/// takes milliseconds, once a machine. Without a kernel cache the load is
/// unpriced and promotes nothing. A point the device cannot take (no transfer
/// queue) is stored unobtainable, and the load's tier copy prices as
/// unavailable.
fn measure_tier_copy(
    kernel_cache: Option<&std::path::Path>,
    device: &seismic::Device,
    ledgers: &DeviceLedgers,
) -> Result<(), LoadError> {
    use magnitude_executor::assessment::PointRequest;
    let Some(root) = kernel_cache else {
        return Ok(());
    };
    let store = KernelCache::measurement_records(root);
    let (topology, info) = (device.topology(), device.info());
    let requests = [PointRequest::TierCopy];
    if !requests[0].outstanding(topology, info, &store, None) {
        return Ok(());
    }
    let demand = PointRequest::measure_demand(device, &requests)
        .map_err(|error| internal(format!("the transfer queue's line: {error}")))?;
    // Run `claim_measurement`, `measure_in_process`, and the measurement
    // claim's drop inside one ledger change so every temporary probe tensor
    // allocation/release is journaled (`Changes::back` is re-entrant).
    ledgers.changes().back(|_| {
        let measurement = ledgers
            .claim_measurement(device, demand)
            .map_err(|short| refused("the transfer queue's line", short, ledgers))?;
        crate::worker::measure::measure_in_process(measurement.charges(), &store, &requests)
            .map_err(|error| internal(format!("the transfer queue's line: {error}")))
    })
}

/// What a load unpriced without a kernel cache lacks: where the executor's
/// costs are.
const UNPRICED: &str = "the load keeps no kernel cache, where the executor's costs are";

/// What prices a load ([`load_measures`]): held by the load's worker,
/// which prices it once its warm-up ends and again each time the service's
/// measurement job stores new records. No load measures: what is not stored
/// yet a streamed load requests of the job ([`BankPricing::new`]).
///
/// Its definition and plans are boxed: a pricing is moved by value through
/// a load's deep frames, whose stacks hold every by-value copy
/// (`seismic_threads::STACK_BYTES`).
pub(crate) struct LoadPricing {
    kernel_cache: Option<std::path::PathBuf>,
    definition: Box<magnitude_family_contracts::ModelDefinition>,
    /// The plan before the weight cap: every expert resident.
    resident: Box<ExecutionPlanDraft>,
    /// The plan the load runs.
    planned: Box<ExecutionPlanDraft>,
    /// The load's executor's identity.
    executor: seismic::Identity,
    device: seismic::Device,
    /// What prices its bank's experts; none without a bank.
    bank: Option<BankPricing>,
}

/// What prices a streamed load's experts beside its executor's costs.
struct BankPricing {
    /// The model's target file: its volume's read line is what its file
    /// misses take.
    storage: std::path::PathBuf,
    /// Each layer's lines the bank holds.
    lines: Arc<[magnitude_executor::assessment::BankLines]>,
    /// Each layer's request of its CPU site's verdict, where it holds a
    /// site: its CPU lines wait on it.
    sites: Vec<Option<magnitude_executor::assessment::SiteRequest>>,
    /// The points the load's decisions wait on, which it requests of the
    /// measurement job as it loads and touches each time it prices again
    /// while their inputs are pending ([`load_measures`]), so the job
    /// measures them first.
    requests: Vec<magnitude_executor::assessment::PointRequest>,
}

impl LoadPricing {
    /// What prices the load of `manifest` planned as `planned` (`resident`
    /// before the weight cap) on `device`, measuring nothing: its
    /// executor's costs as the measurement job stores them, read at each
    /// pricing ([`load_measures`]), and a streamed load's experts by `bank`.
    fn new(
        manifest: &ExecutionManifest,
        resident: ExecutionPlanDraft,
        planned: ExecutionPlanDraft,
        device: seismic::Device,
        bank: Option<BankPricing>,
    ) -> Result<Self, LoadError> {
        let executor = device
            .topology()
            .executor_identity(device.info().id())
            .ok_or_else(|| internal("the load's executor is not of its topology's revision"))?;
        if bank.is_some() != planned.load().expert_bank().is_some() {
            return Err(internal("a load's experts are priced where, and only where, its plan banks them"));
        }
        // Requested as the load loads, before its model is resident: the
        // service's job reads them once it is ([`load_measures`] touches
        // those still pending with every pricing).
        if let (Some(root), Some(bank)) = (&manifest.kernel_cache, &bank) {
            touch(root, &executor, &bank.requests);
        }
        Ok(Self {
            kernel_cache: manifest.kernel_cache.clone(),
            definition: Box::new(manifest.definition.clone()),
            resident: Box::new(resident),
            planned: Box::new(planned),
            executor,
            device,
            bank,
        })
    }

    /// The load's bank, which a streamed load's plan holds.
    fn bank_plan(&self) -> Option<&magnitude_executor::ExpertBankPlan> {
        self.planned.load().expert_bank()
    }

    /// A pricing of the streamed fixture model planned on the device
    /// `device_request` selects, `banked` as its largest bank there, if it
    /// plans one, or unbanked, its executor's costs kept in `kernel_cache`
    /// where it keeps one, measured nothing of its own: a bank's layers take
    /// no lines and its shrink no move line. What a test prices a live load
    /// by as costs are stored, through the path a load's worker prices it;
    /// and the device it plans on.
    #[cfg(test)]
    pub(crate) fn fixture(
        device_request: magnitude_executor::platform::DeviceRequest,
        banked: bool,
        kernel_cache: Option<std::path::PathBuf>,
    ) -> (Self, seismic::Device) {
        use magnitude_executor::{fixtures, platform, ComponentSelection, ExecutionPath, ExecutionPlanner, PlannedMethod};
        let catalog = Devices::discover(&[]).unwrap();
        let release = platform::ReleaseRate::of_machine(None);
        let selected = platform::select_device(&catalog, ExecutionPath::Native, device_request, &release).unwrap();
        let device = catalog.open(catalog.resolve(selected.info.selector()).unwrap()).unwrap();
        let definition = fixtures::qwen4exp_fixture_definition();
        let manifest = fixtures::streamed_experts_manifest(&definition);
        let resident = ExecutionPlanner::prepare(
            &selected,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            magnitude_state::KvCodec::Dense,
            fixtures::limits(2, 1, false),
        )
        .unwrap();
        let planned = match banked {
            true => {
                let structure = |draft: &magnitude_executor::ExecutionPlanDraft| {
                    magnitude_executor::assessment::StructuralCharge::of(&definition, draft)
                        .map(|charge| (charge, ()))
                        .map_err(|error| -> magnitude_executor::PlanError { panic!("the fixture outlines: {error}") })
                };
                match resident.floor_forms(&definition, None, structure).unwrap() {
                    magnitude_executor::FloorForms::Banked { bank, .. } => bank.form.draft,
                    // A backend that streams no experts (CPU) holds them whole.
                    magnitude_executor::FloorForms::Resident(held) => held.draft,
                }
            }
            false => resident.clone(),
        };
        let executor = device.topology().executor_identity(device.info().id()).expect("a device is of its topology's revision");
        let bank = planned.load().expert_bank().map(|_| BankPricing {
            storage: kernel_cache.clone().unwrap_or_default(),
            lines: Arc::from([]),
            sites: Vec::new(),
            requests: Vec::new(),
        });
        let pricing = Self {
            kernel_cache,
            definition: Box::new(definition),
            resident: Box::new(resident),
            planned: Box::new(planned),
            executor,
            device: device.clone(),
            bank,
        };
        (pricing, device)
    }
}

/// Store the required figures of `executor` of `topology` in the kernel
/// cache at `cache` as a machine's measurements, fixed rather than timed,
/// so what a test asserts of them holds on any host however loaded: each
/// required point the walk's retrace finds unrecorded stored at 1 ms, the
/// launch graph's host times 0.15 ms (each run waited for) and 0.05 ms
/// (queued) past its device time.
#[cfg(test)]
pub(crate) fn store_fixed_costs(topology: &seismic::DeviceTopology, executor: &seismic::Executor, cache: &std::path::Path) {
    store_fixed_costs_scaled(topology, executor, cache, 1.0);
}

#[cfg(test)]
fn store_fixed_costs_scaled(
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
    cache: &std::path::Path,
    scale: f64,
) {
    use magnitude_executor::assessment::{ExecutorCosts, StoredCosts};
    use seismic::measure::{Record, RecordStore, Timing};
    let records = KernelCache::measurement_records(cache);
    loop {
        let key = match ExecutorCosts::stored(topology, executor, &records).unwrap() {
            StoredCosts::Missing(key) => key,
            StoredCosts::Complete { .. } => return,
        };
        let median = scale
            * match key.point.get("timing") {
                Some(&1) => 1.15e-3,
                Some(&2) => 1.05e-3,
                _ => 1e-3,
            };
        RecordStore::store(&records, &key, &Record::Measured(Timing { median, interval: None, samples: 1 })).unwrap();
    }
}

impl BankPricing {
    /// What prices `bank`'s experts, measuring nothing: each layer's lines
    /// the bank holds (`lines`, `ExpertBank::lines`), beside what the
    /// measurement job stores: a host tier's link line and host memory
    /// line, and each group's shrink move line. Those the load waits on it
    /// requests of the job as it loads ([`LoadPricing::new`]), so the job
    /// measures them first.
    fn new(
        manifest: &ExecutionManifest,
        bank: &magnitude_executor::ExpertBankPlan,
        lines: Arc<[magnitude_executor::assessment::BankLines]>,
        sites: Vec<Option<magnitude_executor::assessment::SiteRequest>>,
    ) -> Result<Self, LoadError> {
        let requests = expert_requests(bank, &sites)?;
        tracing::info!(
            "the expert host lines of {} layers, {} with CPU lines",
            lines.len(),
            lines.iter().filter(|line| line.cpu.is_some()).count(),
        );
        Ok(Self {
            storage: manifest.store().to_path_buf(),
            lines,
            sites,
            requests,
        })
    }
}

/// What the load is priced on now, by `pricing`, measuring nothing: on the
/// executor's stored costs, its own (`LoadCosts::of`, `resident` the plan
/// before the weight cap and `planned` the plan the load runs) and a
/// streamed load's experts', each input in its state
/// ([`expert_measures`]). Each call reads what is stored then, so a pricing
/// after the measurement job stored more is priced on it.
///
/// A load plans only once the costs' required figures are stored
/// (`planning::plan_banked`), so they are never pending here: costs found
/// pending are an invariant violation, the error. Without a kernel cache
/// they are unavailable.
pub(crate) fn load_measures(pricing: &LoadPricing) -> Result<magnitude_executor::LoadMeasures, String> {
    use magnitude_executor::assessment::Priced;
    let Some(root) = &pricing.kernel_cache else {
        fn unpriced<T>() -> Priced<T> {
            Priced::Unavailable(UNPRICED.into())
        }
        return Ok(magnitude_executor::LoadMeasures {
            costs: Err(UNPRICED.into()),
            experts: pricing.bank.as_ref().map(|_| magnitude_executor::ExpertMeasures {
                lines: unpriced(),
                read: unpriced(),
                pass: unpriced(),
                tier_copy: unpriced(),
                convert: unpriced(),
            }),
        });
    };
    let records = KernelCache::measurement_records(root);
    // The executor's costs walked once through the single-owner peer-sharing
    // lookup (so homogeneous non-primary GPUs reuse their measured peer's
    // standing costs, matching `planning::plan_banked` and `assessment`).
    let (_source_info, walked) = crate::assessment::stored_executor_costs_or_peer(
        pricing.device.topology(),
        pricing.device.info(),
        &records,
    );
    let costs_outstanding = magnitude_executor::assessment::StoredCosts::outstanding_of(&walked);
    let costs = crate::assessment::priced_costs(walked);
    if let Priced::Pending(reason) = &costs {
        return Err(format!("a load priced before its executor's costs were stored, which it plans on: {reason}"));
    }
    let experts = pricing.bank.as_ref().zip(pricing.bank_plan()).map(|(bank, plan)| expert_measures(pricing, bank, plan, root, &costs, costs_outstanding));
    let host_memory = magnitude_executor::assessment::MemoryCosts::stored(
        pricing.device.topology(),
        pricing.device.info(),
        magnitude_executor::assessment::MemoryCosts::readers(pricing.device.topology()),
        &records,
    )
    .ok();
    calibrate_global_io_plane(&costs, host_memory.as_ref(), experts.as_ref());
    let own = match costs {
        Priced::Measured(costs) => magnitude_executor::LoadCosts::of(&pricing.definition, &pricing.resident, &pricing.planned, &costs).map_err(|error| error.to_string()),
        Priced::Unavailable(reason) => Err(reason),
        Priced::Pending(_) => unreachable!("pending costs returned above"),
    };
    Ok(magnitude_executor::LoadMeasures { costs: own, experts })
}

/// Push measured hardware probe rates (`StorageCosts`, `TierCopyCosts`,
/// `MemoryCosts`, `ExecutorCosts`) into the process-wide
/// [`seismic_io::global_plane`] so bus saturation, HoL bounds, and lock-free
/// quotes reflect the actual machine rather than bootstrap defaults.
fn calibrate_global_io_plane(
    costs: &magnitude_executor::assessment::Priced<magnitude_executor::assessment::ExecutorCosts>,
    host_memory: Option<&magnitude_executor::assessment::MemoryCosts>,
    experts: Option<&magnitude_executor::ExpertMeasures>,
) {
    let plane = seismic_io::global_plane();

    if let Some(exec_costs) = costs.measured() {
        let unified_bps = exec_costs.first.activation.bytes_per_second.value;
        if unified_bps.is_finite() && unified_bps > 0.0 {
            let unc = plane
                .bus_spec(seismic_io::BUS_UNIFIED_FABRIC)
                .map_or(0.05, |s| s.uncertainty_rel);
            let _ = plane.update_bus_spec(seismic_io::BUS_UNIFIED_FABRIC, unified_bps, unc);
        }
    }

    if let Some(mem) = host_memory {
        if mem.byte_seconds.is_finite() && mem.byte_seconds > 0.0 {
            let ddr_bps = 1.0 / mem.byte_seconds;
            if ddr_bps.is_finite() && ddr_bps > 0.0 {
                let unc = plane
                    .bus_spec(seismic_io::BUS_HOST_DDR)
                    .map_or(0.05, |s| s.uncertainty_rel);
                let _ = plane.update_bus_spec(seismic_io::BUS_HOST_DDR, ddr_bps, unc);
            }
        }
    }

    if let Some(experts) = experts {
        if let Some(read) = experts.read.measured() {
            if let Some(mut curve) = plane.link_curve(seismic_io::LINK_STORAGE_NVME) {
                let lat = read.latency_seconds();
                if lat.is_finite() && lat >= 0.0 {
                    curve.latency_s = lat;
                }
                let spb = read.seconds_per_byte();
                if spb.is_finite() && spb > 0.0 {
                    let peak_bps = 1.0 / spb;
                    if peak_bps.is_finite() && peak_bps > 0.0 {
                        curve.peak_bps = peak_bps;
                    }
                }
                let _ = plane.update_link_curve(seismic_io::LINK_STORAGE_NVME, curve);
            }
        }

        if let Some(Some(tc)) = experts.tier_copy.measured() {
            let mut pcie_peak_bps = 0.0_f64;
            for (link, line) in [
                (seismic_io::LINK_COPY_H2D, tc.transfer),
                (seismic_io::LINK_COPY_D2H, tc.back),
            ] {
                if let Some(mut curve) = plane.link_curve(link) {
                    let lat = line.latency_seconds();
                    if lat.is_finite() && lat >= 0.0 {
                        curve.latency_s = lat;
                    }
                    let spb = line.seconds_per_byte();
                    if spb.is_finite() && spb > 0.0 {
                        let peak_bps = 1.0 / spb;
                        if peak_bps.is_finite() && peak_bps > 0.0 {
                            curve.peak_bps = peak_bps;
                            pcie_peak_bps = pcie_peak_bps.max(peak_bps);
                        }
                    }
                    let _ = plane.update_link_curve(link, curve);
                }
            }
            if pcie_peak_bps.is_finite() && pcie_peak_bps > 0.0 {
                let unc = plane
                    .bus_spec(seismic_io::BUS_PCIE_ROOT)
                    .map_or(0.05, |s| s.uncertainty_rel);
                let _ = plane.update_bus_spec(seismic_io::BUS_PCIE_ROOT, pcie_peak_bps, unc);
            }
        }
    }
}

/// What a streamed load's experts are priced on now, by `pricing` of
/// `load`, its bank `bank`, measuring nothing, each input in its state:
/// the bank's lines beside the host memory line, the link line and the move
/// lines the job stored under `root`; its store's read line; and, on the
/// executor's stored `costs`, the routed pass each streamed layer's prompt
/// groups and GPU lines are priced on (`assessment::expert_lines`, beside the
/// load's host lines). It touches the points the load still waits on, so
/// the job measures them first, the costs' as `costs_outstanding` reads
/// them (`PointRequest::outstanding`).
fn expert_measures(
    load: &LoadPricing,
    pricing: &BankPricing,
    bank: &magnitude_executor::ExpertBankPlan,
    root: &std::path::Path,
    costs: &magnitude_executor::assessment::Priced<magnitude_executor::assessment::ExecutorCosts>,
    costs_outstanding: Option<magnitude_executor::assessment::CostWalk>,
) -> magnitude_executor::ExpertMeasures {
    use magnitude_executor::assessment::{
        expert_lines, expert_pass, host_lines, BankLines, ConvertCosts, MemoryCosts, Priced,
        StorageCosts, TierCopyCosts,
    };
    let (topology, info) = (load.device.topology(), load.device.info());
    let records = KernelCache::measurement_records(root);
    // The model store's read line, a standing request of the job.
    let read = StorageCosts::priced(topology, info, &pricing.storage, &records);
    let pass = costs.as_ref().derive(|costs| expert_pass(bank, costs));
    // A host tier's record read from host memory, at its memory line.
    let memory = match bank.tiered() {
        false => Priced::Measured(None),
        true => MemoryCosts::priced(topology, info, MemoryCosts::readers(topology), &records)
            .and_then(|memory| Priced::Measured(Some(memory.byte_seconds))),
    };
    // A CPU site's lines as the job stored them, and whose verdict admits it:
    // with either missing the site serves nothing, and a pricing reads them
    // once they are here.
    let bank_lines = pricing
        .lines
        .iter()
        .zip(&pricing.sites)
        .map(|(lines, site)| {
            let Some(site) = site else { return Ok(*lines) };
            let costs = site.costs(topology, info, &records).map_err(|error| error.to_string())?;
            let admitted = site.verdict(topology, info, &records).measured().is_some();
            Ok(BankLines { cpu: costs.filter(|_| admitted).map(|costs| costs.lines), ..*lines })
        })
        .collect::<Result<Vec<_>, String>>();
    let host = match bank_lines {
        Ok(bank_lines) => memory.derive(|byte_seconds| host_lines(bank, &bank_lines, byte_seconds)),
        Err(reason) => Priced::Unavailable(reason),
    };
    let lines = host.and_then(|host| pass.as_ref().and_then(|pass| expert_lines(&host, pass)));
    // A host tier's copy on the blocks the job measured: until then a list's
    // whole grid, as the bank opened.
    let tier_copy = match bank.tiered() {
        false => Priced::Measured(None),
        true => TierCopyCosts::priced(topology, info, &records).and_then(|costs| Priced::Measured(Some(costs))),
    };
    // The device's convert on unified memory on the line the job measured:
    // until then the host lands every miss.
    let convert = match bank.tiered() {
        true => Priced::Measured(None),
        false => ConvertCosts::priced_lines(topology, info, bank, &records)
            .and_then(|lines| Priced::Measured(Some(lines.into()))),
    };
    // The load waits now on its requests the job has points of left to
    // measure: the job measures them after assessment's standing requests.
    let waiting = pricing
        .requests
        .iter()
        .filter(|request| request.outstanding(topology, info, &records, costs_outstanding))
        .cloned()
        .collect::<Vec<_>>();
    touch(root, &load.executor, &waiting);
    magnitude_executor::ExpertMeasures {
        lines,
        read,
        pass,
        tier_copy,
        convert,
    }
}

/// What `bank` waits on of the measurement job at runtime, in the order
/// the job measures it after assessment's standing requests ([`touch`]):
/// a host tier's copies' blocks are the tier copy's points; each of its
/// `sites` (by streamed layer) serves once admitted with its lines stored.
/// A load serves without them until the job has measured them.
fn expert_requests(
    bank: &magnitude_executor::ExpertBankPlan,
    sites: &[Option<magnitude_executor::assessment::SiteRequest>],
) -> Result<Vec<magnitude_executor::assessment::PointRequest>, LoadError> {
    use magnitude_executor::assessment::{ConvertCosts, PointRequest};
    let tier = bank.tiered().then_some(PointRequest::TierCopy).into_iter();
    let sites = sites.iter().flatten().cloned().map(PointRequest::Site);
    let converts = (!bank.tiered()).then(|| ConvertCosts::forms(bank).map(PointRequest::Convert)).into_iter().flatten();
    Ok(tier.chain(sites).chain(converts).collect())
}

/// Order `sources`'s volume requests for `urgent`: every decode request
/// (`Some(urgent)`, where that shard can hold a probed range) ahead of bulk
/// `loads` (`None`) so a measurement job calibrates decode first and reuses
/// its 128 KiB line for `loads` in the same pass.
fn order_volumes(
    sources: Vec<Arc<magnitude_artifacts::FileSource>>,
    urgent: Option<seismic_io::Urgent>,
) -> Vec<(Arc<magnitude_artifacts::FileSource>, Option<seismic_io::Urgent>)> {
    let widest = urgent.as_ref().and_then(|urgent| urgent.parts.iter().copied().max()).unwrap_or(0);
    let decode = sources.iter().filter_map(|source| {
        urgent.clone().filter(|_| source.size() >= widest).map(|urgent| (source.clone(), Some(urgent)))
    });
    let loads = sources.iter().map(|source| (source.clone(), None));
    decode.chain(loads).collect()
}

/// The volumes a load of `artifact` reads for: the largest shard on each
/// storage volume, for `bank`'s urgent request (where that shard can hold a
/// probed range) ahead of a reader no step waits on.
fn volumes(
    artifact: &magnitude_artifacts::gguf::GgufArtifact,
    bank: Option<&magnitude_executor::ExpertBankPlan>,
) -> Result<Vec<(Arc<magnitude_artifacts::FileSource>, Option<seismic_io::Urgent>)>, String> {
    let urgent = bank.map(magnitude_executor::ExpertBankPlan::urgent).transpose()?;
    Ok(order_volumes(artifact.volume_sources(), urgent))
}

/// The request of `source`'s volume for `urgent`.
fn volume_request(
    source: &magnitude_artifacts::FileSource,
    urgent: Option<&seismic_io::Urgent>,
) -> magnitude_executor::assessment::PointRequest {
    magnitude_executor::assessment::PointRequest::Volume {
        file: source.path().to_owned(),
        urgent: urgent.map(|urgent| (urgent.parts.clone(), urgent.records)),
    }
}

/// Request every point a load of `manifest` waits on of the measurement job,
/// loading nothing: what a load requests as it loads, for a tool that runs
/// the job before it times a load, so the load finds what a served load
/// finds once its job has run. Nothing to do without a kernel cache.
pub fn request_load_points(catalog: &Rc<Devices>, manifest: &ExecutionManifest, package: &Package) -> Result<(), LoadError> {
    let Some(root) = &manifest.kernel_cache else {
        return Ok(());
    };
    let selected = crate::planning::select_load_device(catalog, manifest).map_err(platform_error)?;
    // Planned on the reading a load of it holds, as that load plans.
    let read = read_device(catalog.clone(), manifest, &selected)?;
    let LoadPlans { draft, .. } = plan_load(manifest, &selected, &read)?;
    let bank = draft.load().expert_bank();
    let sites = draft.site_requests(&numerical_profile(manifest)?).map_err(internal)?;
    let mut requests = Vec::new();
    if let Some(bank) = bank {
        requests.extend(expert_requests(bank, &sites)?);
    }
    let volumes = volumes(package.target(), bank).map_err(internal)?;
    requests.extend(volumes.iter().map(|(source, urgent)| volume_request(source, urgent.as_ref())));
    touch(root, &selected.identity, &requests);
    Ok(())
}

/// What the job stored of the load's CPU sites (`sites`, by streamed layer):
/// their pool's workers, where one is stored, and each layer's lines.
fn stored_cpu_site(
    root: &std::path::Path,
    device: &seismic::Device,
    sites: &[Option<magnitude_executor::assessment::SiteRequest>],
) -> Result<magnitude_executor::assessment::StoredCpuSite, String> {
    use magnitude_executor::assessment::StoredCpuSite;
    let records = KernelCache::measurement_records(root);
    let mut stored = StoredCpuSite::default();
    for (layer, site) in sites.iter().enumerate() {
        let Some(site) = site else { continue };
        if let Some(costs) = site.costs(device.topology(), device.info(), &records).map_err(|error| error.to_string())? {
            stored.workers = stored.workers.max(Some(costs.workers));
            stored.lines.insert(layer, costs.lines);
        }
    }
    Ok(stored)
}

/// Read `artifact`'s volumes as the job's records say, for `bank`'s urgent
/// request ahead of a reader no step waits on; request what they lack.
fn adopt_volumes(
    root: &std::path::Path,
    device: &seismic::Device,
    artifact: &magnitude_artifacts::gguf::GgufArtifact,
    bank: Option<&magnitude_executor::ExpertBankPlan>,
) -> Result<(), String> {
    use magnitude_executor::assessment::{StoredVolume, VolumeCosts};
    let records = KernelCache::measurement_records(root);
    let mut requests = Vec::new();
    for (source, urgent) in volumes(artifact, bank)? {
        let urgent = urgent.as_ref();
        let stored = VolumeCosts::stored(device.topology(), device.info(), source.path(), urgent, &records).map_err(|error| error.to_string())?;
        let reads = if urgent.is_some() { "decode" } else { "loads" };
        match &stored {
            Some(StoredVolume::Current(curve)) => {
                tracing::info!("volume of {} for {reads}: its curve, {} points", source.path().display(), curve.points.len());
                seismic_io::adopt_volume(&*source, urgent, curve).map_err(|error| error.to_string())?;
            }
            Some(StoredVolume::Earlier(choice)) => {
                tracing::info!(
                    "volume of {} for {reads}: earlier rule's choice, window {} KiB, demand {} KiB, read {} KiB, demand read {} KiB",
                    source.path().display(),
                    choice.window >> 10,
                    choice.demand >> 10,
                    choice.read >> 10,
                    choice.demand_read >> 10,
                );
                seismic_io::adopt_earlier(&*source, urgent, *choice).map_err(|error| error.to_string())?;
            }
            None => tracing::info!("volume of {} for {reads}: unprobed, read at the probe's bounds", source.path().display()),
        }
        let shape = seismic_io::link_shape(&*source, urgent).map_err(|error| error.to_string())?;
        tracing::info!("volume of {} for {reads}: link {shape}", source.path().display());
        // An earlier rule's choice stands until the job probes the current one.
        if !matches!(stored, Some(StoredVolume::Current(_))) {
            requests.push(volume_request(&source, urgent));
        }
    }
    let executor = device
        .topology()
        .executor_identity(device.info().id())
        .ok_or("the load's executor is not of its topology's revision")?;
    touch(root, &executor, &requests);
    Ok(())
}

/// Request `requests` of the measurement job in the kernel cache at `root`, on `executor`, a
/// load waiting on them now (`assessment::PointRequests`), in the order the job measures them:
/// each at its place in `requests`, which orders a touch's requests (`Waiter::rank`).
/// Requests that cannot be stored are reported: the load serves without them as it does until
/// the job measures them.
fn touch(root: &std::path::Path, executor: &seismic::Identity, requests: &[magnitude_executor::assessment::PointRequest]) {
    if let Err(error) = request(root, executor, requests) {
        tracing::warn!("{error}");
    }
}

/// [`touch`]'s requests, the first that cannot be stored failing them.
fn request(
    root: &std::path::Path,
    executor: &seismic::Identity,
    requests: &[magnitude_executor::assessment::PointRequest],
) -> Result<(), String> {
    use magnitude_executor::assessment::Waiter;
    let requested = magnitude_executor::assessment::PointRequests::new(root);
    let now = Waiter::now(0);
    for (rank, request) in (0u64..).zip(requests) {
        requested
            .request(executor, request.clone(), Waiter { rank, ..now })
            .map_err(|error| format!("the load's request of {request:?} could not be stored: {error}"))?;
    }
    Ok(())
}

impl ExecutionManifest {
    /// Ask the measurement job for the standing figures a plan of this manifest on `catalog`
    /// prices its holdings on (`planning::plan_banked`): assessment's standing requests
    /// (`requests::standing`) of the model's own store, in the load's kernel cache, a load
    /// waiting on them now. Its plan's prices pending ([`crate::error::PreviewError::PricesPending`]),
    /// a load asks before it waits for them without the device. Opens no device and measures
    /// nothing.
    pub fn request_prices(&self, catalog: &Devices) -> Result<(), String> {
        let root = self
            .kernel_cache
            .as_deref()
            .ok_or("the load keeps no kernel cache, which holds the machine's figures")?;
        let candidates = if self.device_selection.is_single() {
            vec![crate::planning::select_load_device(catalog, self).map_err(|error| error.to_string())?]
        } else {
            crate::planning::select_mesh_devices(catalog, self).map_err(|error| error.to_string())?
        };
        // Request standing figures once per distinct hardware model & memory tier:
        // identical peers share standing measurements via `same_device_model`,
        // while heterogeneous secondary GPUs each receive their own standing requests.
        let mut distinct: Vec<&platform::SelectedDevice> = Vec::with_capacity(candidates.len());
        for dev in &candidates {
            let unified = dev.reading.topology.shared_ranges_lie_in_device_memory(&dev.info);
            let duplicate = distinct.iter().any(|prev| {
                crate::planning::same_device_model(&prev.info, &dev.info)
                    && prev.reading.topology.shared_ranges_lie_in_device_memory(&prev.info)
                        == unified
            });
            if !duplicate {
                distinct.push(dev);
            }
        }
        for selected in distinct {
            let requests = magnitude_executor::assessment::requests::standing(
                &selected.reading.topology,
                &selected.info,
                self.store(),
            )?;
            request(root, &selected.identity, &requests)?;
        }
        Ok(())
    }
}

fn report_load_phase(name: &str, started: &mut Instant) {
    tracing::info!(
        "{name} in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    *started = Instant::now();
}

/// Report what the process holds at one moment of a load, by what holds it
/// ([`seismic::ProcessMemory`]), with Seismic's charges on the opened device
/// and the most the footprint has been so far: one event (`load memory`)
/// whose `record` is a JSON object. Every load reports the same moments, so
/// two loads compare line by line, part by part; a search reports the
/// device's opening and its own end (`searched`), whose peak is its
/// process's.
fn report_load_memory(moment: &str, device: &seismic::Device) {
    tracing::info!(record = %load_memory_record(moment, device), "load memory");
}

/// The load's end (`loaded`): its memory record with what the ledgers hold
/// allocated beside the plan's terms that charge it (`LoadCharge`), and the
/// device ledger's unallocated room (`device_free_bytes`) split from its
/// evictable cache (`device_evictable_bytes`, e.g. elastic expert bank slots
/// above floor, idle graph slots, and retained prefixes) so `device_room_bytes`
/// is unambiguous at load end.
fn report_loaded_memory(
    domain: &ExecutorDomain,
    device: &seismic::Device,
) -> Result<(), String> {
    let charge = domain.load_charge()?;
    let estimate = domain.device_estimate();
    let record = loaded_memory_record(device, &charge, &estimate)?;
    tracing::info!(%record, "load memory");
    Ok(())
}

fn loaded_memory_record(
    device: &seismic::Device,
    charge: &magnitude_executor::LoadCharge,
    estimate: &magnitude_executor::memory::ledger::Estimate,
) -> Result<serde_json::Value, String> {
    let sum = |terms: &[u64]| {
        terms
            .iter()
            .try_fold(0u64, |sum, &term| sum.checked_add(term))
            .ok_or_else(|| format!("the load's charge terms {terms:?} overflow"))
    };
    let mut record = load_memory_record("loaded", device);
    record["device_free_bytes"] = serde_json::json!(estimate.free());
    record["device_evictable_bytes"] = serde_json::json!(estimate.cache());
    record["charge"] = serde_json::json!({
        "allocated": charge.allocated,
        "weights": sum(&[charge.target_weights, charge.optional_weights])?,
        "state": charge.state.committed(),
        "graphs": sum(&[charge.graph_pools, charge.bound_constants])?,
        "programs": charge.prepared_programs,
        "owned_features": charge.owned_features,
    });
    Ok(record)
}

fn load_memory_record(moment: &str, device: &seismic::Device) -> serde_json::Value {
    let memory = seismic::ProcessMemory::read();
    device.reconcile_driver_memory();
    let large = seismic::large_page_backing();
    // The host the load runs beside: its binding scope, and what the OS
    // can give a taker of it (`seismic::Supply`).
    let host = device.host_sample();
    let host = serde_json::json!({
        "total_bytes": host.total,
        "supply_bytes": host.supply.total(),
        "free_beyond_target_bytes": host.supply.free_beyond_target,
        "clean_cache_bytes": host.supply.clean_cache,
        "cold_reclaimable_bytes": host.supply.cold_reclaimable,
    });
    serde_json::json!({
        "host": host,
        "moment": moment,
        "footprint_bytes": memory.footprint_bytes,
        "malloc_live_bytes": memory.malloc_live_bytes,
        "graphics_bytes": memory.graphics_bytes,
        "mapped_bytes": memory.mapped_bytes,
        "rest_bytes": memory.rest_bytes(),
        // The ledger's count of the device store: on a device whose memory
        // is the host's, every charge it makes in that memory, and what it
        // still admits.
        "device_allocated_bytes": device.allocated(),
        "device_room_bytes": device.room(seismic::Contract::DeviceOnly),
        // Host pages devices read over their link (CUDA's registered and
        // Vulkan's imported host storage, `seismic_memory`'s
        // `PageSize::Large`) where the host has large pages, by what backs
        // them: through a translating IOMMU small-page granules read at a
        // fraction of the line, which the transfer line (measured over
        // small-page mapped memory) prices, never the large pages' rate.
        "host_large_page_bytes": large.large_bytes,
        "host_small_page_bytes": large.small_bytes,
        "peak_footprint_bytes": seismic::ProcessMemory::peak_footprint(),
    })
}

/// What the target import's claim took ([`Startup::claim_target_import`]).
enum Imported {
    /// The import as planned, its weights claimed.
    Planned(Held),
    /// The import with its expert bank at `(slots, host_slots)`, fewer than
    /// planned, its weights claimed.
    Fitted(u64, u64, Held),
}

/// The target import's claim ([`Startup::claim_import`]): the load's plans
/// at the slots it admits, the plan the import opens at, the bank's floor
/// when the bank is streamed, and the weights claimed.
struct ImportClaim {
    execution_plan: ExecutionPlan,
    planned: ExecutionPlanDraft,
    floor_demand: Option<ClaimDemand>,
    defer_bank_floor: bool,
    weights: Held,
}

impl Imported {
    /// The load's plans at the slots this import admitted, and its claim:
    /// as planned, or with the expert bank at the fitted slots. Its own
    /// frame, beside the load's.
    #[inline(never)]
    fn fit(self, execution_plan: ExecutionPlan, planned: ExecutionPlanDraft) -> Result<(ExecutionPlan, ExecutionPlanDraft, Held), LoadError> {
        match self {
            Self::Planned(held) => Ok((execution_plan, planned, held)),
            Self::Fitted(slots, host_slots, held) => Ok((
                execution_plan.with_load_slots(slots, host_slots).map_err(|error| internal(error.to_string()))?,
                planned.with_load_slots(slots, host_slots).map_err(|error| internal(error.to_string()))?,
                held,
            )),
        }
    }
}

/// A load's memory as it starts: the device's reader; the one reading of
/// the device's stores the load holds ([`DeviceReader::settled_read`]),
/// taken at its start and once more right before its target import, the
/// one large decision ([`Self::claim_target_import`]), which it plans,
/// searches and claims at, its OS figures fixed and every holding since
/// counted; the device's store ledgers, which claim each allocation the
/// load makes before it is made
/// ([`magnitude_executor::memory::ledger::DeviceLedgers::claim_at`]); and
/// the record of what it allocated ([`Recorded`]), which the domain's
/// holdings carve their bytes out of, so no allocation is ever admitted
/// twice nor read as others' memory.
struct Startup {
    reader: DeviceReader,
    reading: DeviceReading,
    ledgers: DeviceLedgers,
    recorded: Recorded,
}

impl Startup {
    /// The room a search is held to: the load's own
    /// ([`magnitude_executor::LoadRoom`]).
    fn room(&self) -> magnitude_executor::LoadRoom<'_> {
        magnitude_executor::LoadRoom::new(&self.reading, &self.ledgers, self.reader.release_rate())
    }

    /// Claim `demand`, an allocation the load makes and keeps, at the
    /// load's reading, in a change that keeps nothing; refused as
    /// insufficient memory for `purpose`.
    fn claim(&self, purpose: &str, demand: ClaimDemand) -> Result<Held, LoadError> {
        self.claim_as(purpose, CommittedKind::Load, demand)
    }

    /// [`Self::claim`] of an allocation of `kind`: the arena's (its graph
    /// scratch and bound constants, which the arena's claim gathers), the
    /// minimum request state's, or one the load frees as it starts (its
    /// qualification fixtures, its upload window).
    fn claim_as(&self, purpose: &str, kind: CommittedKind, demand: ClaimDemand) -> Result<Held, LoadError> {
        let device = self.reader.device();
        self.ledgers
            .changes()
            .change(|keeping| self.ledgers.claim_at(&keeping.claims(), &self.reading, device, kind, demand))
            .map_err(|short| refused(purpose, short, &self.ledgers))
    }

    /// [`Self::claim`] of `bytes` of device storage.
    fn claim_device(&self, purpose: &str, bytes: u64) -> Result<Held, LoadError> {
        self.claim(purpose, ClaimDemand { device: bytes, ..ClaimDemand::default() })
    }

    /// The target import's claim: for a streamed expert bank only its floor,
    /// beside the upload window, the bank's slots past it sized once the
    /// non-banked weights are imported ([`Self::claim_bank_growth`]), so the
    /// transient upload peak never steals bank slots; otherwise the whole
    /// import, fitted to what the device admits. Its own frame, beside the
    /// load's.
    #[inline(never)]
    fn claim_import(
        &mut self,
        execution_plan: ExecutionPlan,
        planned: ExecutionPlanDraft,
        already_claimed: ClaimDemand,
    ) -> Result<ImportClaim, LoadError> {
        let streamed_bank_floor = execution_plan
            .load()
            .expert_bank()
            .filter(|bank| !bank.resident)
            .map(|bank| (bank.floor(), bank.tiered()));
        if let Some((floor, tiered)) = streamed_bank_floor {
            let initial_plan = execution_plan.clone().with_load_slots(floor, 0).map_err(|error| internal(error.to_string()))?;
            // On discrete GPUs (`Placer::Tier`), claim strictly the non-banked
            // target weights beside the transient `upload_window` so VRAM
            // upload staging and bank floor/tail-stage never overlap. On
            // unified memory (`Placer::Bank`), `bank.floor()` covers the bulk
            // of RAM and must be reserved upfront before post-import
            // `settled_read()`, with elastic slots above floor claimed after
            // `release_upload()`.
            let floor_demand = if tiered {
                initial_plan.load().target_weight_demand_without_bank().map_err(internal)?
            } else {
                initial_plan.load().target_weight_demand().map_err(internal)?
            };
            let remaining = floor_demand
                .checked_minus(already_claimed)
                .ok_or_else(|| internal("front weight claim exceeds target floor demand"))?;
            let weights = self.claim("target import", remaining)?;
            Ok(ImportClaim {
                execution_plan,
                planned,
                floor_demand: Some(floor_demand),
                defer_bank_floor: tiered,
                weights,
            })
        } else {
            let imported = self.claim_target_import(execution_plan.load(), already_claimed)?;
            let (execution_plan, planned, weights) = imported.fit(execution_plan, planned)?;
            Ok(ImportClaim {
                execution_plan,
                planned,
                floor_demand: None,
                defer_bank_floor: false,
                weights,
            })
        }
    }

    /// Claim the target import of `load`: each weight allocation in the
    /// storage it lies in, beside the upload window and every allocation
    /// claimed before it. A streamed load's bank imports at its derived
    /// target at the load's reading ([`magnitude_executor::import_slots`],
    /// beside the speed guarantee and the load's request slot), the
    /// most of those slots, down to its floor, every store holds: what its
    /// first reading keeps. Experts held whole that do not fit are handed
    /// back ([`Imported::Unheld`]).
    ///
    /// The import is the load's one large decision, so it is judged at a
    /// reading taken now ([`DeviceReader::settled_read`]), which the load
    /// holds from here: the reading it held since its start is as old as
    /// its preparation and qualification, and another program's growth
    /// since is in no figure of it. The search, the qualification and the
    /// claims before the import were priced at that first reading; the
    /// import's slots and its claim both read the new one, so what it
    /// prices is what it claims.
    fn claim_target_import(
        &mut self,
        load: &ModelLoadPlan,
        already_claimed: ClaimDemand,
    ) -> Result<Imported, LoadError> {
        const PURPOSE: &str = "target import";
        let bank = load.expert_bank();
        let demand = |slots: u64, host_slots: u64| -> Result<ClaimDemand, LoadError> {
            let full = match bank {
                Some(_) => load
                    .clone()
                    .with_load_slots(slots, host_slots)
                    .map_err(|error| internal(error.to_string()))?
                    .target_weight_demand(),
                None => load.target_weight_demand(),
            }
            .map_err(internal)?;
            full.checked_minus(already_claimed)
                .ok_or_else(|| internal("front weight claim exceeds target weight demand"))
        };
        let (floor, planned, most, planned_host, most_host) = match bank {
            None => (0, 0, 0, 0, 0),
            Some(bank) if bank.resident => (bank.slots, bank.slots, bank.slots, bank.host_slots, 0),
            Some(_) => unreachable!("invariant violated: non-resident bank imports route through claim_bank_growth"),
        };
        let device = self.reader.device();
        let admitted = self.ledgers.changes().change(|keeping| {
            self.ledgers.admit_most_pair(
                &keeping.claims(),
                &self.reading,
                device,
                CommittedKind::Load,
                (floor, most),
                (0, most_host),
                demand,
            )
        })?;
        match admitted {
            Ok((slots, host_slots, held)) if slots == planned && host_slots == planned_host => Ok(Imported::Planned(held)),
            Ok((slots, host_slots, held)) => {
                tracing::info!(
                    "the target import holds {slots} of the expert bank's {planned} planned slots \
                     and {host_slots} of {planned_host} planned host slots: \
                     its derived target now, beside the allocations claimed before it and the speed guarantee",
                );
                Ok(Imported::Fitted(slots, host_slots, held))
            }
            Err(short) => Err(refused(PURPOSE, short, &self.ledgers)),
        }
    }

    /// Admit a streamed expert bank (`load`) for `claim_bank_growth`: prices
    /// `delta(slots, host_slots)` (including deferred floor when
    /// `defer_bank_floor`, elastic records, tail decode-stage scratch, layout,
    /// placed allocations, and tables) through `import_slots_with_demand`
    /// alongside any still-unclaimed `vision_weights`, then claims the fitted
    /// `(slots, host_slots)` pair via `admit_most_pair`.
    fn admit_bank_growth(
        &self,
        load: &ModelLoadPlan,
        floor_demand: ClaimDemand,
        defer_bank_floor: bool,
        vision_weights: u64,
    ) -> Result<Result<Imported, Short>, LoadError> {
        let bank = load
            .expert_bank()
            .expect("invariant violated: claim_bank_growth requires an expert bank");
        let floor_load = load
            .clone()
            .with_load_slots(bank.floor(), 0)
            .map_err(|error| internal(error.to_string()))?;
        let floor_bank = floor_load
            .expert_bank()
            .expect("invariant violated: floor_load has an expert bank");
        let backend = self.reader.device().backend();
        let live_room = self.reading.room_after(&self.ledgers).device.room();
        let delta = |slots: u64, host_slots: u64| -> Result<ClaimDemand, LoadError> {
            let candidate = load
                .clone()
                .with_load_slots(slots, host_slots)
                .map_err(|error| internal(error.to_string()))?;
            let full = candidate.target_weight_demand().map_err(internal)?;
            let mut growth = full
                .checked_minus(floor_demand)
                .ok_or_else(|| internal("bank growth demand underflows floor demand"))?;
            let candidate_bank = candidate
                .expert_bank()
                .expect("invariant violated: claim_bank_growth requires an expert bank");
            growth.device = magnitude_executor::bank_growth_device_claim_bytes(
                backend,
                candidate_bank,
                floor_bank,
                growth.device,
                defer_bank_floor,
                live_room,
            )
            .map_err(internal)?;
            Ok(growth)
        };
        let device = self.reader.device();
        // Hard load-phase barrier (Pillar 3): during `BankPhase::Loading`, a
        // streamed expert bank (`!bank.whole()`) admits strictly `bank.floor()`
        // device slots and 0 elastic host-tier slots. Elastic device bank
        // growth (`settle_bank_after_startup`) and host-tier backing
        // (`begin_host_backing`) run only after `seal_load(LoadComplete)`
        // following `bind_head`, `measure_load`, and `warm_up`.
        let (floor, planned_slots, planned_host) = (bank.floor(), bank.slots, bank.host_slots);
        let device_ceiling = if bank.whole() {
            let at_load = self.reading.room_after(&self.ledgers);
            magnitude_executor::import_slots_with_demand(
                &at_load,
                &self.ledgers,
                device,
                bank,
                vision_weights,
                &|slots| delta(slots, 0),
            )?
        } else {
            floor
        };
        let admitted = self.ledgers.changes().change(|keeping| {
            self.ledgers.admit_most_pair(
                &keeping.claims(),
                &self.reading,
                device,
                CommittedKind::Load,
                (floor, device_ceiling),
                (0, 0),
                delta,
            )
        })?;
        Ok(match admitted {
            Ok((slots, _, held)) if slots == planned_slots => Ok(Imported::Planned(held)),
            Ok((slots, _, held)) => {
                tracing::info!(
                    "the target import opens at {slots} of the expert bank's {planned_slots} planned slots \
                     (deferring elastic VRAM growth and up to {planned_host} planned host slots until post-warmup seal_load)",
                );
                Ok(Imported::Fitted(slots, planned_host, held))
            }
            Err(short) => Err(short),
        })
    }

    /// Claim the streamed expert bank (floor, tail decode-stage scratch, and
    /// elastic VRAM / host-tier slots) AFTER `upload_window` has been released,
    /// `self.reading` has been refreshed via `settled_read`, and any
    /// `head_upload_reserve` and non-bank `floor_demand` are already held on
    /// `self.ledgers`. If full tail decode-stage scratch exceeds remaining VRAM
    /// beside the bank floor, fits the largest per-group `decode_stage_cap` in
    /// `[0, max_stage)` that fits cleanly.
    #[inline(never)]
    fn claim_bank_growth(
        &mut self,
        mut execution_plan: ExecutionPlan,
        mut planned: ExecutionPlanDraft,
        floor_demand: ClaimDemand,
        defer_bank_floor: bool,
    ) -> Result<(ExecutionPlan, ExecutionPlanDraft, Held), LoadError> {
        const PURPOSE: &str = "target import";
        let vision_weights = execution_plan.resources().bytes().vision_weights;
        let try_admit = |this: &Self, load: &ModelLoadPlan| -> Result<Result<Imported, _>, LoadError> {
            this.admit_bank_growth(load, floor_demand, defer_bank_floor, vision_weights)
        };
        let first = try_admit(self, execution_plan.load())?;
        let imported = match first {
            Ok(imported) => imported,
            Err(initial_short) => {
                let max_stage = execution_plan
                    .load()
                    .expert_bank()
                    .map(|bank| (0..bank.groups().len()).map(|g| bank.decode_stage_slots(g)).max().unwrap_or(0))
                    .unwrap_or(0);
                let mut fitted = None;
                let mut last_short = initial_short;
                for cap in (0..max_stage).rev() {
                    let capped_load = execution_plan
                        .load()
                        .clone()
                        .with_decode_stage_cap(cap)
                        .map_err(|error| internal(error.to_string()))?;
                    match try_admit(self, &capped_load)? {
                        Ok(imported) => {
                            tracing::info!(
                                "fitted decode_stage_slots cap to {cap} per group (of {max_stage}) to fit available VRAM",
                            );
                            execution_plan = execution_plan
                                .with_decode_stage_cap(cap)
                                .map_err(|error| internal(error.to_string()))?;
                            planned = planned
                                .with_decode_stage_cap(cap)
                                .map_err(|error| internal(error.to_string()))?;
                            fitted = Some(imported);
                            break;
                        }
                        Err(short) => last_short = short,
                    }
                }
                match fitted {
                    Some(imported) => imported,
                    None => return Err(refused(PURPOSE, last_short, &self.ledgers)),
                }
            }
        };
        imported.fit(execution_plan, planned)
    }
}

/// The executor domain's refusal to be made: a store short of what the
/// domain commits there (its arena, its expert bank's floor, landing rows
/// or cache) is the store's [`Short`], refused as a startup allocation is
/// ([`refused`]); anything else is internal.
fn domain_refused(error: magnitude_executor::DomainError, ledgers: &DeviceLedgers) -> LoadError {
    use magnitude_executor::{DomainError, ResourceKind};
    let store = |resource| match resource {
        ResourceKind::DeviceMemory | ResourceKind::RequestState => Some(ledgers.device().store()),
        ResourceKind::HostStaging => Some(ledgers.host().store()),
        ResourceKind::StateRows
        | ResourceKind::RecurrentBanks
        | ResourceKind::Workspace
        | ResourceKind::Output
        | ResourceKind::Feature => None,
    };
    match error {
        DomainError::Capacity(error) => match store(error.resource) {
            Some(store) => refused(
                "the executor domain",
                Short::new(store, error.required, error.lacks()),
                ledgers,
            ),
            None => internal(format!("the executor domain: {error}")),
        },
        error => internal(error.to_string()),
    }
}

/// The target import's failure: an allocation its store had no room for
/// is that store's [`Short`], reported as cumulative load demand against
/// the store's physically available memory; anything else is internal.
fn import_refused(error: &magnitude_executor::ResidencyError, device: &seismic::Device, ledgers: &DeviceLedgers) -> LoadError {
    use magnitude_executor::{AllocationError, ResidencyError, ResourceKind, SubmitError, WeightImportError};
    let refused = match error {
        ResidencyError::Import(WeightImportError::Refused { contract, required, available, reason }) => {
            Some((*contract, *required, *available, reason.as_str()))
        }
        ResidencyError::Import(WeightImportError::Allocation(
            AllocationError::Tensor(seismic::TensorError::Execution(execution))
            | AllocationError::Workflow(seismic::WorkflowError::TensorView(
                seismic::TensorError::Execution(execution),
            )),
        )) => execution
            .capacity_refusal()
            .map(|(required, available)| (seismic::Contract::DeviceOnly, required, available, "")),
        ResidencyError::Import(WeightImportError::Submit(SubmitError::Capacity(capacity))) => {
            let contract = match capacity.resource {
                ResourceKind::HostStaging => seismic::Contract::Upload,
                _ => seismic::Contract::DeviceOnly,
            };
            Some((contract, capacity.required, capacity.available, ""))
        }
        _ => None,
    };
    match refused {
        Some((contract, required, available, reason)) => {
            // The ledger's own figures at the refusal: what Seismic's bound
            // lacked of the allocation, against what the ledger holds.
            let ledger = ledgers.of_contract(device, contract);
            let estimate = ledger.estimate();
            tracing::warn!(
                ?contract,
                required,
                available,
                reason = %reason,
                committed = estimate.committed(),
                cache = estimate.cache(),
                allocated = estimate.allocated(),
                releasing = estimate.releasing(),
                budget = estimate.budget(),
                others = estimate.others(),
                allocatable = estimate.allocatable(),
                "the target import was refused: the ledger's figures at the refusal",
            );
            // Physical allocations during target import run inside an already-
            // committed `Held` claim: report the model's total committed/needed
            // bytes in this store against what this store actually provided
            // (already allocated + remaining driver room), never just one
            // incremental block with `0` available.
            let allocated = estimate.allocated();
            let total_required = estimate.committed().max(allocated.saturating_add(required));
            let total_available = allocated
                .saturating_add(available)
                .min(total_required.saturating_sub(required.saturating_sub(available)));
            LoadError::InsufficientMemory {
                purpose: "target import".to_owned(),
                store: shortage_store(ledger.store(), ledgers),
                memory: InsufficientMemory {
                    required: total_required,
                    available: total_available,
                },
            }
        }
        None => internal(error.to_string()),
    }
}

fn ledger_for<'a>(
    ledgers: &'a DeviceLedgers,
    store: &seismic::StoreIdentity,
) -> Option<&'a magnitude_executor::memory::ledger::Ledger> {
    if ledgers.device().store() == *store {
        Some(ledgers.device())
    } else if ledgers.host().store() == *store {
        Some(ledgers.host())
    } else {
        None
    }
}

/// Normalize a ledger's store identity for user-facing `InsufficientMemory`
/// reporting: unified-host ledgers (including Windows iGPUs whose `DeviceOnly`
/// Path 0 is a DXGI compatibility `DeviceMemory` carve-out) share host RAM and
/// report `StoreIdentity::HostRam`, while discrete GPUs preserve their
/// `StoreIdentity::DeviceMemory` (#904).
fn shortage_store(store: seismic::StoreIdentity, ledgers: &DeviceLedgers) -> seismic::StoreIdentity {
    normalize_shortage_store(store, !ledgers.has_separate_host(), &ledgers.device().store())
}

fn normalize_shortage_store(
    store: seismic::StoreIdentity,
    unified_host: bool,
    device_store: &seismic::StoreIdentity,
) -> seismic::StoreIdentity {
    if unified_host && &store == device_store {
        seismic::StoreIdentity::HostRam
    } else {
        store
    }
}

/// A startup allocation `short` refused, for `purpose`.
///
/// Reports the load's cumulative demand in `short.store` (already-held bytes
/// plus the refused incremental claim) against the store's effective available
/// memory for the load, preserving the exact shortfall `short.over`.
fn refused(purpose: &str, short: Short, ledgers: &DeviceLedgers) -> LoadError {
    let held = ledger_for(ledgers, &short.store).map_or(0, |ledger| {
        let estimate = ledger.estimate();
        estimate
            .committed()
            .saturating_add(estimate.cache())
            .saturating_add(estimate.shed())
            .max(estimate.allocated())
    });
    let required = held.saturating_add(short.required).max(short.over);
    let available = required.saturating_sub(short.over);
    LoadError::InsufficientMemory {
        purpose: purpose.to_owned(),
        store: shortage_store(short.store, ledgers),
        memory: InsufficientMemory { required, available },
    }
}

/// Run one throwaway single-row forward before readiness, so a broken device
/// path fails the load instead of the first request, and the process's
/// one-time first-forward cost is paid here. No row class carries its own
/// first-use cost, so one row suffices. An enabled drafter that keeps its
/// own history also receives one state-only priming row (`primes_drafter`),
/// so its component import and binding complete before readiness; a draft
/// head reading the target's history keeps none, and its component was
/// imported and bound at load. On a load that fronts
/// (`ExecutorDomain::fronts`) the row closes its prompt instead: it
/// selects, and the head's front launch behind it enters its selection with
/// its boundary feature and makes a chain (`ChainEntry`), so that path too
/// runs before readiness. The request's state advances are aborted, so no
/// state survives it.
/// Synchronously relieve cache memory (e.g. elastic expert bank slots) when
/// startup (`bind_head` or `warm_up`) hits a `DomainError::Capacity` shortage
/// before the serving scheduler's `MemoryHost::relieve` loop exists. Returns
/// `true` whenever physical cache bytes were reclaimed so the caller can retry.
fn relieve_startup_capacity(
    domain: &ExecutorDomain,
    capacity: &magnitude_executor::CapacityError,
) -> bool {
    use magnitude_executor::memory::ledger::Relief;
    let lacks = capacity.lacks();
    if lacks == 0 {
        return false;
    }
    let mut exhausted = std::collections::BTreeSet::new();
    while let Some(plan) = domain.plan_relief_excluding(
        capacity.resource,
        lacks,
        Relief::CacheOnly,
        &exhausted,
    ) {
        let owed = domain.execute_relief(plan);
        let newly_exhausted = owed
            .exhausted
            .iter()
            .fold(false, |any, &id| exhausted.insert(id) || any);
        if owed.reclaimed > 0 {
            return true;
        }
        if !newly_exhausted && owed.yielded == 0 {
            return false;
        }
    }
    false
}

/// Run a fallible startup allocation/binding step (`bind_head` or `warm_up`),
/// retrying whenever `DomainError::Capacity` is returned and `relieve`
/// reclaims physical cache bytes.
fn retry_on_startup_capacity<S, T, F, R>(
    state: &mut S,
    mut op: F,
    mut relieve: R,
) -> Result<T, magnitude_executor::DomainError>
where
    F: FnMut(&mut S) -> Result<T, magnitude_executor::DomainError>,
    R: FnMut(&mut S, &magnitude_executor::CapacityError) -> bool,
{
    loop {
        match op(state) {
            Ok(value) => return Ok(value),
            Err(magnitude_executor::DomainError::Capacity(ref cap)) if relieve(state, cap) => {
                continue;
            }
            Err(error) => return Err(error),
        }
    }
}

/// The bindings travel with the forward and return with it.
fn warm_up(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    primes_drafter: bool,
) -> Result<StateBindings, LoadError> {
    let began = std::time::Instant::now();
    let request = RequestId(u64::MAX);
    let failed = |error: String| internal(format!("load warm-up forward: {error}"));
    let input = PreparedModelInput::from_text_coordinates(
        TokenPlan::new(
            vec![TokenId(0)],
            InputLayout::new(1, Vec::new()).map_err(|error| failed(error.to_string()))?,
        )
        .map_err(|error| failed(error.to_string()))?,
        vec![[0; 3]],
    )
    .map_err(|error| failed(error.to_string()))?;
    domain.install_input(request, input).map_err(failed)?;
    // Its one row: no chain is under way before the load's first step.
    loop {
        let unchained = domain
            .unchained(&mut bindings)
            .ok_or_else(|| failed("a chain is under way before the load's first step".into()))?;
        match domain.open_state(unchained, request, None, 1) {
            Ok(_) => break,
            Err(magnitude_executor::DomainError::Capacity(ref cap))
                if relieve_startup_capacity(domain, cap) =>
            {
                continue;
            }
            Err(error) => return Err(failed(format!("open_state: {error}"))),
        }
    }
    // Its token is host-known, as an admitted prompt's are: its table rows
    // are prefetched before its step is queued, so it waits on none.
    for prefetched in domain
        .prefetch_prompt(request, 0, &[TokenId(0)])
        .map_err(|error| failed(format!("prefetch_prompt: {error}")))?
    {
        prefetched.wait();
    }
    let closes = primes_drafter && domain.fronts();
    let operations = [Operation::Forward {
        request,
        kind: if primes_drafter {
            WorkKind::Prefill
        } else {
            WorkKind::Replay
        },
        tokens: vec![TokenId(0)],
        position: 0,
        conditioning: None,
        demand: match (primes_drafter, closes) {
            (_, true) => Demand::SELECT | Demand::FEATURES,
            (true, false) => Demand::FEATURES,
            (false, false) => Demand::NONE,
        },
        select: closes
            .then(|| magnitude_executor::SelectSpec {
                sampling: magnitude_executor::Sampling::Greedy,
                seed: 0,
                position: 0,
                domain: 0,
                mask: None,
                shaping: magnitude_executor::Shaping { temperature: 0.0, ..Default::default() },
                history: None,
            })
            .into_iter()
            .collect(),
        committed: 1,
        // A closing row primes across its boundary: its one row's feature
        // is the boundary its selection enters the head with.
        prime: primes_drafter.then(|| magnitude_executor::Priming {
            boundary: closes,
            tokens: match closes {
                true => Vec::new(),
                false => vec![TokenId(0)],
            },
            position: 0,
            draft_from: 1,
        }),
        front: Vec::new(),
        chain: closes.then_some(magnitude_executor::ChainEntry { position: 0 }),
    }];
    let flight = loop {
        let resources = match domain.reserve(&mut bindings, &operations) {
            Ok(reserved) => reserved.into_resources(),
            Err(magnitude_executor::DomainError::Capacity(ref cap))
                if relieve_startup_capacity(domain, cap) =>
            {
                continue;
            }
            Err(error) => return Err(failed(format!("reserve: {error}"))),
        };
        let ReservedResources::Target(reservation) = resources else {
            return Err(failed("reserved a non-target lane".into()));
        };
        match domain.submit_target(bindings, &operations, reservation) {
            Ok(flight) => break flight,
            Err(magnitude_executor::SubmitFailure::Refused(
                magnitude_executor::DomainError::Capacity(ref cap),
                recovered,
            )) if relieve_startup_capacity(domain, cap) => {
                bindings = recovered;
                continue;
            }
            Err(failure) => return Err(failed(format!("submit_target: {}", failure.error()))),
        }
    };
    let (pending, bindings) = domain
        .finish_target(flight)
        .map_err(|error| failed(format!("finish_target: {error}")))?;
    // A forward whose experts or table rows the step could not obtain (a
    // read that failed, or a park the device gave up) fails the load with
    // why, as it would fail a request.
    let unread = pending.iter().find_map(|pending| match pending.outcome() {
        magnitude_executor::Outcome::WeightReadFailed(error) => Some(error.to_string()),
        // Interrupted at the load: nothing is served yet, so nothing re-runs
        // it; the load fails with why.
        magnitude_executor::Outcome::Interrupted { reason, .. } => Some(reason.clone()),
        _ => None,
    });
    for pending in pending {
        domain
            .abort(pending)
            .map_err(|error| failed(error.to_string()))?;
    }
    if let Some(unread) = unread {
        return Err(failed(unread));
    }
    domain.close(request).map_err(failed)?;
    tracing::info!(
        "warm-up forward in {:.0} ms",
        began.elapsed().as_secs_f64() * 1000.0
    );
    Ok(bindings)
}

/// Reports a search's tuning, or the records a load read: a search's
/// progress to the host, each unit on the engine's diagnostic stream, and
/// every event to the tuning trace the host asked for.
#[derive(Default)]
struct LiveTuning {
    completed: u64,
    total: u64,
    work: Option<TuningWork>,
    units: BTreeMap<(String, String, BTreeMap<String, u64>), (u64, u64)>,
}

struct TuningReport {
    live: RefCell<LiveTuning>,
    progress: Rc<dyn Fn(LoadProgress)>,
    trace: Option<TuningTrace>,
}

impl TuningReport {
    fn report_live(&self, live: &LiveTuning) {
        if live.total == 0 {
            return;
        }
        let (measured_configurations, formed_programs) = live.units.values().fold(
            (0u64, 0u64),
            |(measured, programs), (next_measured, next_programs)| (
                measured.saturating_add(*next_measured),
                programs.saturating_add(*next_programs),
            ),
        );
        (self.progress)(LoadProgress::Tuning {
            completed: live.completed,
            total: live.total,
            work: live.work.clone(),
            measured_configurations,
            formed_programs,
        });
    }
}

impl TuningObserver for TuningReport {
    fn needs_receipts(&self) -> bool {
        self.trace.is_some()
    }

    fn event(&self, event: &TuningEvent) {
        if let Some(trace) = &self.trace {
            trace.event(event);
        }
        match event {
            TuningEvent::Compiling { completed, total } => {
                (self.progress)(LoadProgress::Compiling {
                    completed: *completed as u64,
                    total: *total as u64,
                });
            }
            // Only a search that finds a unit without a record reports
            // progress; a load never does.
            TuningEvent::Progress { completed, total } => {
                let mut live = self.live.borrow_mut();
                live.completed = *completed as u64;
                live.total = *total as u64;
                self.report_live(&live);
            }
            TuningEvent::WorkStarted { entry, stage } => {
                let mut live = self.live.borrow_mut();
                live.work = Some(TuningWork {
                    entry: (*entry).to_owned(),
                    operation: match stage {
                        seismic::Stage::Discovery => TuningOperation::Discovery,
                        seismic::Stage::Form => TuningOperation::Form,
                        seismic::Stage::Measure => TuningOperation::Measure,
                        seismic::Stage::Promote => TuningOperation::Promote,
                        seismic::Stage::Confirm => TuningOperation::Confirm,
                    },
                });
                self.report_live(&live);
            }
            TuningEvent::Stage(stage) => {
                let mut live = self.live.borrow_mut();
                live.work = None;
                if let Some(counts) = &stage.counts {
                    live.units.insert(
                        (stage.entry.to_owned(), stage.bindings.clone(), stage.statics.clone()),
                        (counts.measured as u64, counts.programs as u64),
                    );
                }
                self.report_live(&live);
            }
            TuningEvent::Started {
                entry,
                bindings,
                points,
            } => tracing::info!("tuning {entry} [{bindings}] at {points} points"),
            TuningEvent::Surveyed {
                entry,
                bindings,
                progress,
            } => match progress.formed {
                0 => tracing::info!(
                    "surveying {entry} [{bindings}]: forming and measuring {} configurations",
                    progress.configurations
                ),
                formed => tracing::info!(
                    "surveying {entry} [{bindings}]: {formed} of {} configurations formed, {} measured",
                    progress.configurations,
                    progress.measured
                ),
            },
            // Each unit's mandatory work, each piece of optional work and
            // each record published when the optional work stops are in
            // the tuning trace, the latter two with their forecasts.
            TuningEvent::Mandatory { .. }
            | TuningEvent::Published { .. } => {}
            TuningEvent::Untuned {
                programs,
                forming_seconds,
            } => tracing::info!(
                "formed {programs} untuned programs for the load in \
                 {forming_seconds:.2} s"
            ),
            TuningEvent::Budget(budget) => {
                let mut live = self.live.borrow_mut();
                live.work = None;
                self.report_live(&live);
                // Each refused piece by its unit, so a void load says which
                // units it left unfinished.
                let refused = budget
                    .refused
                    .iter()
                    .map(|refused| {
                        format!(
                            "{} ({:?} piece, {:.2} s priced, refused for its {})",
                            refused.unit, refused.stage, refused.priced_seconds, refused.reason
                        )
                    })
                    .collect::<Vec<_>>();
                tracing::info!(
                    "tuning budget {:.2} s: {} pieces of work used {:.2} s, \
                     {:.2} s unused, {:.2} s over; {} offered pieces did not fit{}{}",
                    budget.budget_seconds,
                    budget.stages,
                    budget.used_seconds,
                    budget.unused_seconds,
                    budget.overrun_seconds,
                    budget.refused.len(),
                    if refused.is_empty() { "" } else { ": " },
                    refused.join("; ")
                );
            }
            TuningEvent::Unprepared {
                entry,
                bindings,
                statics,
            } => tracing::info!(
                "no stored tuning record for {entry} [{bindings}] {statics:?}: \
                 canonical default"
            ),
            TuningEvent::Pinned {
                entry,
                bindings,
                statics,
                choice,
                ..
            } => tracing::info!(
                "pinned {entry} [{bindings}] {statics:?}: {choice:?} (not tuned)"
            ),
            TuningEvent::Finished(tuned) => {
                let origin = match (tuned.origin, tuned.stop) {
                    (TuningOrigin::Stored, _) => "stored".to_owned(),
                    (TuningOrigin::Searched, Some(stop)) => format!("stop {stop:?}"),
                    (TuningOrigin::Searched, None) if tuned.progress.is_some() => {
                        "not searched".to_owned()
                    }
                    (TuningOrigin::Searched, None) => "surveyed".to_owned(),
                };
                // How far the unit's search got: reported here, not stored.
                if let Some(progress) = &tuned.progress {
                    let standing = progress.standing;
                    tracing::info!(
                        "searched {} [{}]: share {:.1}% of step time; {} \
                         pieces of work: {} of the {} configurations asked for measured, {} \
                         programs formed, serving {:.3} of the defaults; building {:.2} s, \
                         references {:.2} s, forming {:.2} s, measuring {:.2} s, validating \
                         {:.2} s",
                        tuned.entry,
                        tuned.bindings,
                        progress.share * 100.0,
                        progress.stages,
                        standing.measured,
                        standing.generated,
                        standing.programs,
                        standing.cost,
                        tuned.time.building_seconds,
                        tuned.time.reference_seconds,
                        tuned.time.forming_seconds,
                        tuned.time.measuring_seconds,
                        tuned.time.validating_seconds
                    );
                }
                tracing::info!(
                    "tuned {} [{}] in {:.2} s ({origin}, {}): {:?} ({} \
                     measured, {} excluded, {} qualification rejections)",
                    tuned.entry,
                    tuned.bindings,
                    tuned.seconds,
                    if tuned.qualified {
                        "qualified"
                    } else {
                        "canonical default, unqualified"
                    },
                    tuned.overall.params,
                    tuned.measured,
                    tuned.excluded,
                    tuned.rejections
                );
                if let Some(rejection) = &tuned.first_rejection {
                    tracing::info!(
                        "first qualification rejection of {}: {rejection}",
                        tuned.entry
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::options::tests::manifest_with_kernel_cache;
    use std::path::PathBuf;

    /// Another process, after a reboot, resolves the same model under other
    /// artifact identities (they count the packages each process opened)
    /// and names the same device by another selector (its registry id is
    /// assigned at boot); its load finds the Prepare this one recorded.
    /// Another model does not.
    #[test]
    fn a_prepare_is_found_by_another_process_resolving_the_same_load() {
        let prepared = manifest_with_kernel_cache(Some(PathBuf::from("/cache/kernels")));
        let mut elsewhere = manifest_with_kernel_cache(Some(PathBuf::from("/other/kernels")));
        let identity = ArtifactIdentity([7; 32]);
        elsewhere.package.identity.target = identity;
        elsewhere.package.target.identity = identity;
        elsewhere.definition.artifact_identity.target = identity;
        elsewhere = elsewhere.with_device_selection(
            crate::options::DeviceSelection::Single(
                "metal:000000010000050f".parse().unwrap(),
            ),
        );
        assert_eq!(
            prepared_key(&prepared).unwrap(),
            prepared_key(&elsewhere).unwrap()
        );
        let mut other = prepared.clone();
        other.package.target.files[0].size += 1;
        assert_ne!(
            prepared_key(&prepared).unwrap(),
            prepared_key(&other).unwrap()
        );
    }

    /// The job measures a load's requests in the order the load lists
    /// them, after assessment's standing requests, which no load names.
    #[test]
    fn a_load_s_requests_are_measured_in_its_order() {
        use magnitude_executor::assessment::{PointRequest, PointRequests};
        let root = tempfile::tempdir().unwrap();
        let topology = Devices::discover(&[]).unwrap().topology();
        let executor = topology.executors().iter().find(|executor| executor.backend() == BackendName::Cpu).unwrap().clone();
        let identity = topology.executor_identity(executor.id()).unwrap();
        let requests = [PointRequest::HostMemory { readers: 2 }, PointRequest::HostMemory { readers: 1 }];
        touch(root.path(), &identity, &requests);
        let records = seismic::measure::HeldStore::default();
        let costs = magnitude_executor::assessment::StoredCosts::outstanding_of(&magnitude_executor::assessment::ExecutorCosts::stored(&topology, &executor, &records));
        let storage = root.path();
        let mut standing = magnitude_executor::assessment::requests::standing(&topology, &executor, storage).unwrap();
        // A CPU executor's graphs hold no memory: its graph cost is never outstanding.
        standing.retain(|request| request.outstanding(&topology, &executor, &records, costs));
        assert_eq!(
            PointRequests::new(root.path()).outstanding(&topology, &executor, storage, &records, costs).unwrap(),
            magnitude_executor::assessment::Outstanding { standing, loads: requests.to_vec() }
        );
    }

    /// A target import an allocation's store had no room for reaches the
    /// client as that store's insufficient memory, with its figures, never
    /// as an internal failure: a 929,955,840-byte bank allocation with
    /// 60,887,171 bytes left in device storage's store.
    #[test]
    fn an_import_short_of_room_is_its_stores_insufficient_memory() {
        use magnitude_executor::{ResidencyError, WeightImportError, memory::ledger::Ledgers};
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let device = catalog.open_backend(BackendName::Cpu).unwrap();
        let reader = DeviceReader::open(Rc::new(MachineReading::new(catalog)), platform::ReleaseRate::of_machine(None), Rc::new(device.clone())).unwrap();
        let (ledgers, _) = reader.read_opened(DeviceLedgers::open_in(&Ledgers::new(), &device, Arc::new(LoadShape { stores: Vec::new() })));
        let short = ResidencyError::Import(WeightImportError::Refused {
            contract: seismic::Contract::DeviceOnly,
            required: 929_955_840,
            available: 60_887_171,
            reason: "allocation requires 929955840 bytes; 60887171 bytes available".into(),
        });
        match import_refused(&short, &device, &ledgers) {
            LoadError::InsufficientMemory { store, memory, .. } => {
                assert_eq!(store, ledgers.device().store());
                assert_eq!((memory.required, memory.available), (929_955_840, 60_887_171));
            }
            other => panic!("an import short of room is refused for memory: {other:?}"),
        }
    }

    /// The execution factory's device phase on each backend this host
    /// opens, unified memory (CPU, Metal) and discrete alike: the device a
    /// load selects opens, charging what it holds as it opens (Metal's
    /// order buffer, the profile's probe buffer, CUDA's host word) before
    /// any reading of its stores exists; its stores are then read once, and
    /// a load's first claim is judged at that reading. The process's ledgers
    /// are shared by the tests of this binary: run alone, it opens its
    /// stores unread.
    #[test]
    fn a_selected_device_opens_and_its_stores_are_read_before_a_load_claims() {
        use magnitude_executor::platform;
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let topology = catalog.topology();
        let backends: std::collections::BTreeSet<_> = topology.executors().iter().map(|executor| executor.backend()).collect();
        assert!(backends.contains(&BackendName::Cpu), "every host opens its CPU");
        let mut manifest = crate::options::tests::manifest_with_kernel_cache(None);
        for backend in backends {
            manifest = manifest.with_device_selection(crate::options::DeviceSelection::Single(
                platform::DeviceRequest::Backend(backend),
            ));
            let selected = crate::planning::select_load_device(&catalog, &manifest).unwrap();
            let read = read_device(catalog.clone(), &manifest, &selected).unwrap_or_else(|error| panic!("{backend:?} opens and is read: {error:?}"));
            let demand = ClaimDemand { device: 1 << 20, ..ClaimDemand::default() };
            let claim = read.ledgers.changes().back(|claiming| read.ledgers.claim_at(&claiming, &read.reading, read.opened.device(), CommittedKind::Qualification, demand));
            assert!(claim.is_ok(), "{backend:?}: a load claims in the store its open read: {:?}", claim.err());
        }
    }

    /// Cold preparation (`execution::search`, used by `Prepare` and kernel
    /// surveys) opens a change on the process ledgers and runs
    /// `AttestedPrograms::search_draft` inside `programs_claim.allocate(...)`
    /// without panicking outside a charging scope or deadlocking `startup.room()`.
    fn tiny_search_fixture(cache: &std::path::Path, file_name: &str) -> (Package, ExecutionManifest) {
        use magnitude_executor::{ExecutionPath, fixtures, platform};

        let mut definition = fixtures::tiny_definition();
        let template = fixtures::tiny_manifest(&definition);
        let gguf_path = cache.join(file_name);
        {
            let mut header = Vec::new();
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&(template.target.tensors.len() as u64).to_le_bytes());
            header.extend_from_slice(&0u64.to_le_bytes());
            let mut payload_len = 0usize;
            for tensor in &template.target.tensors {
                payload_len = payload_len.div_ceil(32) * 32;
                header.extend_from_slice(&(tensor.name.len() as u64).to_le_bytes());
                header.extend_from_slice(tensor.name.as_bytes());
                header.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
                for extent in tensor.shape.iter().rev() {
                    header.extend_from_slice(&extent.to_le_bytes());
                }
                header.extend_from_slice(&tensor.encoding.ggml_id().to_le_bytes());
                header.extend_from_slice(&(payload_len as u64).to_le_bytes());
                payload_len += usize::try_from(tensor.nbytes).unwrap();
            }
            header.resize(header.len().div_ceil(32) * 32 + payload_len, 0);
            std::fs::write(&gguf_path, header).unwrap();
        }
        let package = Package::open_without_projector(&gguf_path).unwrap();
        definition.artifact_identity = package.manifest().identity;
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            package.manifest().clone(),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            platform::DeviceRequest::Backend(BackendName::Cpu),
            Some(cache.to_owned()),
            Some(cache.to_owned()),
            platform::ReleaseRate::of_machine(None),
        )
        .unwrap();
        (package, manifest)
    }

    #[test]
    fn search_charges_program_preparation_and_marks_cache_prepared() {
        let cache = tempfile::tempdir().unwrap();
        let (package, manifest) = tiny_search_fixture(cache.path(), "tiny-search-fixture.gguf");
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let selected = crate::planning::select_load_device(&catalog, &manifest).unwrap();
        store_fixed_costs(&catalog.topology(), &selected.info, cache.path());
        search(catalog, &manifest, &package, Rc::new(|_| ())).unwrap();
        let kernel_cache = KernelCache::open(cache.path().to_owned(), DEFAULT_KERNEL_CACHE_BYTES).unwrap();
        assert!(kernel_cache.prepared(&prepared_key(&manifest).unwrap()).unwrap());
    }

    /// A prepared marker recorded by a pre-multi-device `P = 1` build (hashed
    /// without `device_selection`) matches `prepared_key(&manifest)` for
    /// `DeviceSelection::Single(_)` and passes the `UnpreparedUnits::Report`
    /// check/load path with zero cache invalidation.
    #[test]
    fn legacy_p1_prepared_marker_matches_and_loads_as_prepared() {
        let cache = tempfile::tempdir().unwrap();
        let (package, manifest) =
            tiny_search_fixture(cache.path(), "tiny-legacy-p1-fixture.gguf");
        let package = Arc::new(package);
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let selected = crate::planning::select_load_device(&catalog, &manifest).unwrap();
        store_fixed_costs(&catalog.topology(), &selected.info, cache.path());
        search(Rc::clone(&catalog), &manifest, &package, Rc::new(|_| ())).unwrap();

        // Remove the marker written by `search()` so the load/check path starts
        // with no prepared marker on disk.
        let prepared_dir = cache.path().join("prepared");
        for entry in std::fs::read_dir(&prepared_dir).unwrap() {
            std::fs::remove_file(entry.unwrap().path()).unwrap();
        }
        assert!(matches!(
            build(
                Rc::clone(&catalog),
                &manifest,
                Arc::clone(&package),
                UnpreparedUnits::Report,
                Rc::new(|_| ()),
            )
            .unwrap(),
            LoadAttempt::Unprepared { planned_prefill_rows: None }
        ));

        // Independently construct the exact pre-multi-device P = 1 prepared key
        // (JSON with `device_selection` omitted, exact P = 1 field order, and
        // unnamed artifact identities).
        let unnamed = ArtifactIdentity([0; 32]);
        let mut legacy_package = manifest.package.clone();
        legacy_package.identity = PackageIdentity {
            target: unnamed,
            projector: legacy_package.identity.projector.map(|_| unnamed),
        };
        legacy_package.target.identity = unnamed;
        let mut legacy_definition = manifest.definition.clone();
        legacy_definition.artifact_identity = legacy_package.identity;
        let legacy_json_str = format!(
            r#"{{"package":{},"definition":{},"model":{},"service":{},"path":{},"device":{},"kernel_cache":null,"model_store":null,"release":{},"tuning":{},"tuning_trace":null,"plan_form":{}}}"#,
            serde_json::to_string(&legacy_package).unwrap(),
            serde_json::to_string(&legacy_definition).unwrap(),
            serde_json::to_string(&manifest.model).unwrap(),
            serde_json::to_string(&manifest.service).unwrap(),
            serde_json::to_string(&manifest.path).unwrap(),
            serde_json::to_string(&DeviceRequest::Automatic).unwrap(),
            serde_json::to_string(&manifest.release).unwrap(),
            serde_json::to_string(&TuningSettings {
                fresh: false,
                ..manifest.tuning
            })
            .unwrap(),
            serde_json::to_string(&manifest.plan_form).unwrap(),
        );
        assert!(!legacy_json_str.contains("device_selection"));
        let legacy_key =
            TuningCacheKey::of(&format!("prepared {SEARCH_VERSION}\n{legacy_json_str}"));

        // `prepared_key` on any `DeviceSelection::Single(_)` matches `legacy_key`,
        // while `Mesh`/`AutoMesh` (`P >= 2`) keep `device_selection` in the hash.
        assert_eq!(prepared_key(&manifest).unwrap(), legacy_key);
        let mut mutated = manifest.clone();
        mutated.device = DeviceRequest::Selector(seismic::ExecutorSelector::HostCpu);
        assert_eq!(prepared_key(&mutated).unwrap(), legacy_key);
        let mesh_manifest = manifest.clone().with_device_selection(
            crate::options::DeviceSelection::AutoMesh {
                backend: Some(BackendName::Cpu),
            },
        );
        assert_ne!(prepared_key(&mesh_manifest).unwrap(), legacy_key);

        // Store ONLY the legacy P = 1 marker and confirm the load/check path
        // recognizes it as prepared and loads cleanly.
        let kernel_cache =
            KernelCache::open(cache.path().to_owned(), DEFAULT_KERNEL_CACHE_BYTES).unwrap();
        kernel_cache.store_prepared(&legacy_key).unwrap();
        assert!(kernel_cache.prepared(&prepared_key(&manifest).unwrap()).unwrap());
        assert!(matches!(
            build(
                catalog,
                &manifest,
                package,
                UnpreparedUnits::Report,
                Rc::new(|_| ()),
            )
            .unwrap(),
            LoadAttempt::Loaded(_)
        ));
    }

    #[test]
    fn standing_host_memory_follows_topology_quota() {
        use magnitude_executor::assessment::{MemoryCosts, PointRequest, Priced, StreamedFigures};
        let live = seismic::threads::quota().get();
        let quota = live + 7;
        let mut reports = seismic::fixtures::rtx3090();
        reports.processors = seismic::Processors::flat(
            (0..quota).collect(),
            std::num::NonZeroUsize::new(quota).unwrap(),
        );
        let topology = seismic::fixtures::topology(&reports);
        let cuda = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == BackendName::Cuda)
            .expect("rtx3090 fixture has a CUDA executor");
        let expected = quota as u64;
        assert_eq!(MemoryCosts::readers(&topology), expected);

        let dir = std::env::temp_dir();
        let standing = magnitude_executor::assessment::requests::standing(&topology, cuda, &dir).unwrap();
        assert!(
            standing.contains(&PointRequest::HostMemory { readers: expected }),
            "standing requests must key HostMemory by topology quota {expected}: {standing:?}"
        );

        let store = seismic::measure::HeldStore::default();
        let Priced::Pending(pending) = MemoryCosts::priced(&topology, cuda, MemoryCosts::readers(&topology), &store) else {
            panic!("empty store must leave MemoryCosts pending");
        };
        assert_eq!(pending.outstanding().standing, vec![PointRequest::HostMemory { readers: expected }]);

        let (figures, _) = StreamedFigures::stored(&topology, cuda, &dir, &store);
        let Priced::Pending(pending) = figures else {
            panic!("empty store must leave StreamedFigures pending");
        };
        assert!(
            pending.outstanding().standing.contains(&PointRequest::HostMemory { readers: expected }),
            "StreamedFigures must request HostMemory under topology quota {expected}: {:?}",
            pending.outstanding().standing
        );
    }

    /// `prepared_key` distinguishes `PlanForm::Whole`, `PlanForm::Streamed`,
    /// and `None`, so Prepare and Load always tune and execute the exact same
    /// form by construction.
    #[test]
    fn prepared_key_differs_between_whole_and_streamed_plan_forms() {
        use magnitude_executor::{fixtures, platform::ReleaseRate, ExecutionPath, PlanForm};
        let definition = fixtures::tiny_definition();
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let base = ExecutionManifest::new(
            fixtures::tiny_manifest(&definition),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Backend(BackendName::Cpu),
            None,
            None,
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let key_none = prepared_key(&base).unwrap();
        let key_whole = prepared_key(&base.clone().with_plan_form(PlanForm::Whole)).unwrap();
        let key_streamed = prepared_key(&base.clone().with_plan_form(PlanForm::Streamed)).unwrap();
        assert_ne!(key_whole, key_streamed, "Whole and Streamed must have distinct prepared_keys");
        assert_ne!(key_whole, key_none, "Whole must differ from undecided None");
        assert_ne!(key_streamed, key_none, "Streamed must differ from undecided None");
        // Deterministic for identical form.
        assert_eq!(
            key_whole,
            prepared_key(&base.clone().with_plan_form(PlanForm::Whole)).unwrap()
        );
    }

    #[test]
    fn search_invalid_explicit_mesh_errors_without_storing_prepared_key() {
        use magnitude_executor::{fixtures, platform::ReleaseRate, ExecutionPath};
        let cache = tempfile::tempdir().unwrap();
        let gguf_path = cache.path().join("tiny_mesh_err.gguf");
        let mut definition = fixtures::tiny_definition();
        let manifest_fixture = fixtures::tiny_manifest(&definition);
        {
            let mut header = Vec::new();
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&(manifest_fixture.target.tensors.len() as u64).to_le_bytes());
            header.extend_from_slice(&0u64.to_le_bytes());
            let mut payload_len = 0usize;
            for tensor in &manifest_fixture.target.tensors {
                payload_len = payload_len.div_ceil(32) * 32;
                header.extend_from_slice(&(tensor.name.len() as u64).to_le_bytes());
                header.extend_from_slice(tensor.name.as_bytes());
                header.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
                for &dim in tensor.shape.iter().rev() {
                    header.extend_from_slice(&dim.to_le_bytes());
                }
                header.extend_from_slice(&tensor.encoding.ggml_id().to_le_bytes());
                header.extend_from_slice(&(payload_len as u64).to_le_bytes());
                payload_len += usize::try_from(tensor.nbytes).unwrap();
            }
            header.resize(header.len().div_ceil(32) * 32 + payload_len, 0);
            std::fs::write(&gguf_path, header).unwrap();
        }
        let package = Package::open_without_projector(&gguf_path).unwrap();
        definition.artifact_identity = package.manifest().identity;
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            package.manifest().clone(),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            platform::DeviceRequest::Backend(BackendName::Cpu),
            Some(cache.path().to_owned()),
            Some(cache.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap();
        let manifest = manifest.with_device_selection(crate::options::DeviceSelection::Mesh(vec![
            seismic::ExecutorSelector::Cuda { uuid: [0xEE; 16] },
            seismic::ExecutorSelector::Cuda { uuid: [0xFF; 16] },
        ]));
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let err = search(catalog, &manifest, &package, Rc::new(|_| ()))
            .expect_err("explicit invalid DeviceSelection::Mesh must error instead of falling back");
        let msg = format!("{err:?}");
        assert!(
            !msg.is_empty(),
            "explicit invalid DeviceSelection::Mesh must surface a platform error"
        );
        let kernel_cache =
            KernelCache::open(cache.path().to_owned(), DEFAULT_KERNEL_CACHE_BYTES).unwrap();
        assert!(
            !kernel_cache
                .prepared(&prepared_key(&manifest).unwrap())
                .unwrap(),
            "failed explicit Mesh search must never store prepared_key"
        );
    }

    /// On a tight-VRAM load (e.g. `stage_slots == 0` where startup leaves the
    /// executor domain short by ~192 KiB during `bind_head`), reclaiming an
    /// elastic cache slot lets `bind_head` succeed on retry; when no cache
    /// bytes can be reclaimed (or on a non-capacity error), failure surfaces
    /// immediately without looping.
    #[test]
    fn startup_bind_head_retries_after_reclaiming_tight_vram_capacity() {
        use magnitude_executor::{CapacityError, DomainError, ResourceKind};

        let tight_shortfall =
            CapacityError::new(ResourceKind::DeviceMemory, 1_073_741_824, 1_073_545_216);
        assert_eq!(tight_shortfall.lacks(), 196_608);

        let mut attempts = 0usize;
        let mut reliefs = 0usize;
        let mut reclaimed_bytes = 0u64;
        let res = retry_on_startup_capacity(
            &mut reclaimed_bytes,
            |reclaimed| {
                attempts += 1;
                if *reclaimed < tight_shortfall.lacks() {
                    Err(DomainError::Capacity(tight_shortfall.clone()))
                } else {
                    Ok("bound")
                }
            },
            |reclaimed, cap| {
                reliefs += 1;
                assert_eq!(cap.resource, ResourceKind::DeviceMemory);
                *reclaimed += 8 * 1024 * 1024;
                true
            },
        );
        assert_eq!(res.unwrap(), "bound");
        assert_eq!((attempts, reliefs), (2, 1));

        let mut exhausted_attempts = 0usize;
        let mut state = ();
        let err = retry_on_startup_capacity(
            &mut state,
            |_| -> Result<(), DomainError> {
                exhausted_attempts += 1;
                Err(DomainError::Capacity(tight_shortfall.clone()))
            },
            |_, _| false,
        )
        .unwrap_err();
        assert_eq!(exhausted_attempts, 1);
        assert!(matches!(err, DomainError::Capacity(c) if c == tight_shortfall));

        let mut relief_called = false;
        let non_cap = retry_on_startup_capacity(
            &mut state,
            |_| -> Result<(), DomainError> { Err(DomainError::Input("bad head".into())) },
            |_, _| {
                relief_called = true;
                true
            },
        )
        .unwrap_err();
        assert!(!relief_called);
        assert!(matches!(non_cap, DomainError::Input(msg) if msg == "bad head"));
    }

    fn make_whole_resident_bank_load() -> (Rc<Devices>, seismic::Device, ModelLoadPlan) {
        use magnitude_executor::{
            fixtures::{self, qwen4exp_fixture_definition, streamed_experts_manifest},
            resident_layout, BankSubstrate, ComponentSelection, ExecutionPath, HostTier,
            PlannedMethod,
        };
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let device = catalog.open_backend(BackendName::Cpu).unwrap();
        let definition = qwen4exp_fixture_definition();
        let manifest = streamed_experts_manifest(&definition);
        let limits = fixtures::limits(2, 1, false);
        let resident = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, BackendName::Cpu),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let substrate = BankSubstrate::new(
            BackendName::Cpu,
            seismic::NativeAllocations::EXACT,
            HostTier::Linked,
        );
        let load = resident
            .with_whole_expert_bank(&definition, None, 1, limits.flights(), substrate)
            .unwrap();
        assert!(load.expert_bank().unwrap().resident);
        (catalog, device, load)
    }

    fn startup_with_scripted_room(
        catalog: Rc<Devices>,
        device: &seismic::Device,
        total: u64,
        target_room: u64,
    ) -> Startup {
        use magnitude_executor::{
            memory::ledger::{DeviceGrant, Ledgers, Sample},
            BankTier,
        };
        let now = std::time::Instant::now();
        let lag = seismic::Lag {
            release: std::time::Duration::ZERO,
            growth: std::time::Duration::ZERO,
        };
        let make_sample = |free_beyond_target: i64| seismic::HostSample {
            at: now,
            page_bytes: 16_384,
            total,
            supply: seismic::Supply {
                free_beyond_target,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
            cold: seismic::ColdPages { machine: 0, own: None },
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag,
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let shape = Arc::new(LoadShape { stores: Vec::new() });
        let base_free = total as i64 / 2;
        let probe_scope = Ledgers::new();
        let (probe_ledgers, probe_reading) =
            DeviceLedgers::open_in(&probe_scope, device, shape.clone())
                .read_granted(&Sample::scripted(probe_scope.changes(), make_sample(base_free)), DeviceGrant::Host);
        let probe_room = probe_reading.room_after(&probe_ledgers).of(BankTier::Bank).room();
        let calibrated_free = base_free + (target_room as i64 - probe_room as i64);

        let scope = Ledgers::new();
        let (ledgers, reading) = DeviceLedgers::open_in(&scope, device, shape)
            .read_granted(&Sample::scripted(scope.changes(), make_sample(calibrated_free)), DeviceGrant::Host);
        assert_eq!(reading.room_after(&ledgers).of(BankTier::Bank).room(), target_room);
        let reader = DeviceReader::open(
            Rc::new(MachineReading::new(catalog)),
            platform::ReleaseRate::of_machine(None),
            Rc::new(device.clone()),
        )
        .unwrap();
        Startup {
            reader,
            reading,
            ledgers,
            recorded: Recorded::default(),
        }
    }

    /// Sealed resident imports (`bank.resident == true`) claim the exact
    /// `(bank.slots, bank.slots)` interval directly: when live room matches
    /// `demand(full, 0)` tightly, `claim_target_import` succeeds without
    /// running `import_slots` (which previously produced `most < least` and
    /// panicked in `admit_most_pair`).
    #[test]
    fn claim_target_import_resident_tight_fit_succeeds_at_full_slots() {
        let (catalog, device, load) = make_whole_resident_bank_load();
        let full_bytes = load.target_weight_demand().unwrap().bytes();
        let mut startup = startup_with_scripted_room(catalog, &device, full_bytes * 2, full_bytes);
        match startup.claim_target_import(&load, ClaimDemand::default()) {
            Ok(Imported::Planned(_)) => {}
            Ok(Imported::Fitted(slots, host, _)) => {
                panic!("resident tight fit should admit Planned, got Fitted({slots}, {host})");
            }
            Err(err) => panic!("resident tight fit should succeed, got {err:?}"),
        }
    }

    /// When live room falls one block short of `demand(full, 0)`, a sealed
    /// resident import returns an ordinary `InsufficientMemory` refusal instead
    /// of panicking on `least <= most`.
    #[test]
    fn claim_target_import_resident_one_block_short_refuses_without_panicking() {
        let (catalog, device, load) = make_whole_resident_bank_load();
        let full_bytes = load.target_weight_demand().unwrap().bytes();
        let mut startup =
            startup_with_scripted_room(catalog, &device, full_bytes * 2, full_bytes.saturating_sub(4096));
        match startup.claim_target_import(&load, ClaimDemand::default()) {
            Err(LoadError::InsufficientMemory { .. }) => {}
            other => panic!(
                "resident import one block short must refuse with InsufficientMemory, got {}",
                match other {
                    Ok(Imported::Planned(_)) => "Ok(Planned)".to_owned(),
                    Ok(Imported::Fitted(s, h, _)) => format!("Ok(Fitted({s}, {h}))"),
                    Err(e) => format!("Err({e:?})"),
                }
            ),
        }
    }

    /// Startup-path boundary test calling `Startup::claim_bank_growth` directly
    /// with a real streamed `ExecutionPlan` whose `resources().bytes().vision_weights`
    /// differs by 1 byte (`0` vs `1`): held `drafter_reserve` and
    /// `head_upload_reserve` on `startup.ledgers` are counted once (admitting
    /// `bank.slots` at `vision_weights = 0`), while `vision_weights = 1` on
    /// `execution_plan.resources()` reduces the returned plan's bank slots
    /// strictly below `bank.slots` (changing `claim_bank_growth` to pass `0`
    /// fails this test).
    #[test]
    fn claim_bank_growth_slot_selection_reserves_unclaimed_vision_without_double_counting_held_reserves() {
        use magnitude_executor::{
            fixtures::{self, qwen4exp_fixture_definition, streamed_experts_manifest},
            platform::{self, DeviceRequest, ReleaseRate},
            BankSubstrate, ComponentSelection, ExecutionPath, ExecutionPlanner, HostTier,
            PlannedMethod, ResourceCapacity, ResourcePlan, ResourcePlanner,
        };
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let release = ReleaseRate::of_machine(None);
        let selected = platform::select_device(
            &catalog,
            ExecutionPath::Native,
            DeviceRequest::Backend(BackendName::Cpu),
            &release,
        )
        .unwrap();
        let opened = catalog.open_backend(BackendName::Cpu).unwrap();
        let definition = qwen4exp_fixture_definition();
        let manifest = streamed_experts_manifest(&definition);
        let limits = fixtures::limits(2, 1, false);
        let resident_draft = ExecutionPlanner::prepare(
            &selected,
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            ExecutionPath::Native,
            PlannedMethod::Plain,
            magnitude_state::KvCodec::Dense,
            limits,
        )
        .unwrap();
        let substrate = BankSubstrate::new(
            BackendName::Cpu,
            seismic::NativeAllocations::EXACT,
            HostTier::Linked,
        );
        let load = resident_draft
            .load()
            .clone()
            .with_whole_expert_bank(&definition, None, 1, limits.flights(), substrate)
            .unwrap();
        let planned = resident_draft.with_load_for_test(load.clone());
        let bank = load.expert_bank().expect("banked fixture has expert bank");
        let floor = bank.floor();
        let next = (floor + 1).min(bank.ceiling);
        assert!(next > floor, "fixture bank must have at least one optional slot above floor");

        let floor_demand = load.target_weight_demand_without_bank().unwrap();
        let whole_full = load.target_weight_demand().unwrap();
        let whole_delta = whole_full.checked_minus(floor_demand).unwrap();
        let whole_delta_bytes = whole_delta.bytes();
        assert!(whole_delta_bytes > 0, "whole bank above non-bank floor must add positive demand");

        let state_plan = ResourcePlanner::state_plan(
            &definition,
            &load,
            planned.policy().method(),
            magnitude_state::KvCodec::Dense,
            planned.policy().limits(),
            ResourceCapacity {
                domain_bytes: 32u64 << 30,
                tensor_operations: magnitude_executor::TensorOperations::of(selected.info.forms_tensor_operations()),
                allocations: selected.info.limits().allocations(),
            },
        )
        .unwrap();

        let held_drafter = 64 * 1024u64;
        let held_head_upload = 32 * 1024u64;
        let target_room = held_drafter + held_head_upload + whole_delta_bytes;
        let admitted_slots = |vision_weights: u64| -> u64 {
            let mut startup = startup_with_scripted_room(catalog.clone(), &opened, target_room * 4, target_room);
            let _drafter_reserve = startup
                .claim_as(
                    "drafter reserve",
                    CommittedKind::Component,
                    ClaimDemand { device: held_drafter, ..ClaimDemand::default() },
                )
                .expect("drafter reserve fits");
            let _head_upload_reserve = startup
                .claim_as(
                    "the drafter head upload",
                    CommittedKind::Upload,
                    ClaimDemand { device: held_head_upload, ..ClaimDemand::default() },
                )
                .expect("head upload reserve fits");
            let resources = ResourcePlan::with_vision_weights_for_test(state_plan.clone(), vision_weights);
            let execution_plan = planned.clone().admit(resources).unwrap();
            let (sized_plan, _sized_planned, _held) = startup
                .claim_bank_growth(execution_plan, planned.clone(), floor_demand, true)
                .expect("claim_bank_growth succeeds");
            sized_plan.load().expert_bank().unwrap().slots
        };

        // With `drafter_reserve` + `head_upload_reserve` held on `ledgers` and
        // `vision_weights = 0`, exact room for `whole_delta` admits `bank.slots`
        // (proving held reserves are counted once, never double-counted).
        let without_vision = admitted_slots(0);
        assert_eq!(
            without_vision, bank.slots,
            "held reserves must be counted once and admit whole bank ({}) through claim_bank_growth",
            bank.slots
        );

        // Adding 1 byte of still-unclaimed `vision_weights` on `execution_plan.resources()`
        // drops the returned plan's bank slots strictly below `bank.slots`.
        let with_vision = admitted_slots(1);
        assert!(
            with_vision < without_vision,
            "1 byte of unclaimed vision_weights must reduce admitted slots below {without_vision}, got {with_vision}"
        );
    }

    /// Volume probe requests place every streamed decode request (`Some(urgent)`)
    /// ahead of bulk `loads` (`None`) and skip decode on shards smaller than the
    /// widest range, so the measurement job calibrates decode first and reuses
    /// its 128 KiB line for `loads` in the same pass.
    #[test]
    fn order_volumes_prioritizes_decode_before_loads_and_filters_small_shards() {
        use magnitude_executor::assessment::{PointRequest, PointRequests};
        let dir = tempfile::tempdir().unwrap();
        let big_path = dir.path().join("big.gguf");
        let small_path = dir.path().join("small.gguf");
        std::fs::write(&big_path, vec![0u8; 4096]).unwrap();
        std::fs::write(&small_path, vec![0u8; 1024]).unwrap();
        let big = Arc::new(magnitude_artifacts::FileSource::open(&big_path).unwrap());
        let small = Arc::new(magnitude_artifacts::FileSource::open(&small_path).unwrap());
        let urgent = seismic_io::Urgent { parts: vec![2048, 2048], records: 4 };

        let ordered = order_volumes(vec![big.clone(), small.clone()], Some(urgent.clone()));
        assert_eq!(ordered.len(), 3, "big gets decode+loads; small only gets loads");
        assert_eq!(ordered[0].0.path(), big.path());
        assert_eq!(ordered[0].1.as_ref(), Some(&urgent));
        assert_eq!(ordered[1].0.path(), big.path());
        assert_eq!(ordered[1].1, None);
        assert_eq!(ordered[2].0.path(), small.path());
        assert_eq!(ordered[2].1, None);

        // Touching the ordered requests puts decode ahead of loads in `PointRequests::outstanding`.
        let root = tempfile::tempdir().unwrap();
        let topology = Devices::discover(&[]).unwrap().topology();
        let executor = topology.executors().iter().find(|executor| executor.backend() == BackendName::Cpu).unwrap().clone();
        let identity = topology.executor_identity(executor.id()).unwrap();
        let requests: Vec<PointRequest> = ordered
            .iter()
            .map(|(source, urgent)| volume_request(source, urgent.as_ref()))
            .collect();
        touch(root.path(), &identity, &requests);
        let records = seismic::measure::HeldStore::default();
        let costs = magnitude_executor::assessment::StoredCosts::outstanding_of(
            &magnitude_executor::assessment::ExecutorCosts::stored(&topology, &executor, &records),
        );
        let outstanding = PointRequests::new(root.path())
            .outstanding(&topology, &executor, root.path(), &records, costs)
            .unwrap();
        assert_eq!(outstanding.loads, requests);
    }

    #[test]
    fn sharded_search_shared_budget_clamps_partial_and_stops_exhausted() {
        let budget = std::time::Duration::from_secs(60);
        // Rank 0 always gets the full remaining budget.
        assert_eq!(
            remaining_sharded_search_budget(0, budget, std::time::Duration::ZERO),
            Some(std::time::Duration::from_secs(60))
        );
        // Partial remaining budget: rank 0 took 59s -> rank 1 gets exactly 1s (not a fresh 60s).
        assert_eq!(
            remaining_sharded_search_budget(1, budget, std::time::Duration::from_secs(59)),
            Some(std::time::Duration::from_secs(1))
        );
        // Already exhausted at exact boundary or past -> None (skip remaining cold ranks).
        assert_eq!(
            remaining_sharded_search_budget(1, budget, std::time::Duration::from_secs(60)),
            None
        );
        assert_eq!(
            remaining_sharded_search_budget(2, budget, std::time::Duration::from_secs(75)),
            None
        );
    }

    #[test]
    fn sharded_drafter_admission_caps_shared_head_and_admits_own_mtp_and_dflash() {
        use magnitude_executor::{DraftWidths, PlannedMethod};

        // SharedHead (HeadHistory::Target) must be explicitly capped to Plain on P >= 2.
        assert_eq!(
            admitted_sharded_drafter_method_for(
                ResolvedMethod::Mtp {
                    greedy_proposals: 3,
                    sampled_proposals: 2,
                    history: HeadHistory::Target,
                },
                None,
                true,
                false,
            ),
            (false, PlannedMethod::Plain)
        );
        // Embedded MTP (HeadHistory::Own) is admitted on Rank 0 when head is present.
        assert_eq!(
            admitted_sharded_drafter_method_for(
                ResolvedMethod::Mtp {
                    greedy_proposals: 3,
                    sampled_proposals: 2,
                    history: HeadHistory::Own,
                },
                None,
                true,
                false,
            ),
            (
                true,
                PlannedMethod::Mtp {
                    greedy_proposals: 3,
                    sampled_proposals: 2,
                    widths: DraftWidths::Adaptive,
                }
            )
        );
        // Separate DFlash / DSpark drafter is admitted on Rank 0 when draft is present.
        assert_eq!(
            admitted_sharded_drafter_method_for(
                ResolvedMethod::DFlash { proposals: 15 },
                Some(crate::options::DraftPolicy::Fixed(
                    crate::options::DraftBudget {
                        generated: 8,
                        verified: 8,
                    }
                )),
                false,
                true,
            ),
            (
                true,
                PlannedMethod::DFlash {
                    proposals: 15,
                    widths: DraftWidths::Fixed(8),
                }
            )
        );
        // Missing definition component never silently enables head.
        assert_eq!(
            admitted_sharded_drafter_method_for(
                ResolvedMethod::DFlash { proposals: 15 },
                None,
                false,
                false,
            ),
            (false, PlannedMethod::Plain)
        );
    }

    #[test]
    fn reconcile_streamed_bank_shard_plan_assigns_disjoint_ep_and_rank0_shared() {
        use magnitude_cost_model::{
            solve_placement, DeviceCapability, ExpertPlacement, IndexRange, InterconnectKind,
            LinkCurve, ModelGeometry, PlacementInput, WorkloadPrior,
        };
        use magnitude_executor::{
            fixtures::qwen4exp_fixture_definition, mesh::shard_model_definition, MeshShardPlan,
        };
        use magnitude_family_contracts::Operator;

        let def = qwen4exp_fixture_definition();
        let routed = def
            .decoder
            .blocks
            .iter()
            .flat_map(|b| &b.sublayers)
            .find_map(|s| match &s.op {
                Operator::RoutedFfn(r) => Some(r),
                _ => None,
            })
            .expect("qwen4exp has RoutedFfn");
        let total_e = routed.experts;
        let total_f = routed.intermediate;
        let total_s = routed.shared.as_ref().expect("shared expert").intermediate;
        let hidden = def.decoder.hidden;
        let vocab = def.decoder.vocabulary;
        let layers = def.decoder.blocks.len() as u64;

        let (q_heads, kv_heads) = def
            .decoder
            .blocks
            .iter()
            .flat_map(|b| &b.sublayers)
            .find_map(|s| match &s.op {
                Operator::Attention(a) => Some((a.heads, a.kv_heads)),
                _ => None,
            })
            .expect("qwen4exp has Attention");

        let link = LinkCurve::single_regime(InterconnectKind::HostStaged, 10e-6, 14.56e9, 15e-6);
        let gpu = DeviceCapability::measured(1.79e12, 209e12, 16 << 30, 12e-6);
        let geom = ModelGeometry::dense(hidden, total_f, kv_heads, q_heads, layers, vocab, 0.5, 64);
        let base_placement = solve_placement(&PlacementInput::two_device(
            [gpu.clone(), gpu],
            link,
            geom,
            256 << 20,
            WorkloadPrior::default(),
        ))
        .expect("2-GPU base placement");

        let make_two_rank_placement = |expert_placement: ExpertPlacement| {
            let mut p = base_placement.clone();
            p.active_devices = vec![0, 1];
            p.decode_active_devices = vec![0, 1];
            p.prefill_active_devices = vec![0, 1];
            p.full_model_overlap_funded = false;
            let ffn_mid = total_f / 2;
            let r0_ffn = IndexRange::new(0, ffn_mid);
            let r1_ffn = IndexRange::new(ffn_mid, total_f);
            let mut r0_res = p.sublayers.ffn.residency[0];
            r0_res.exclusive = r0_ffn;
            r0_res.resident = r0_ffn;
            r0_res.overlap_bytes = 0;
            let mut r1_res = r0_res;
            r1_res.exclusive = r1_ffn;
            r1_res.resident = r1_ffn;
            p.sublayers.ffn.residency = vec![r0_res, r1_res];
            for dispatch in &mut p.sublayers.ffn.dispatch_by_row_class {
                dispatch.cuts = vec![ffn_mid];
                dispatch.ranges = vec![r0_ffn, r1_ffn];
            }
            p.sublayers.attention.q_head_ranges =
                vec![IndexRange::new(0, q_heads / 2), IndexRange::new(q_heads / 2, q_heads)];
            p.sublayers.attention.kv_head_ranges =
                vec![IndexRange::new(0, kv_heads), IndexRange::new(0, kv_heads)];
            p.sublayers.attention.kv_replicated = true;
            let v_mid = (vocab / 2) & !31;
            p.sublayers.vocab.ranges =
                vec![IndexRange::new(0, v_mid), IndexRange::new(v_mid, vocab)];
            p.expert_placement = expert_placement;
            p
        };

        // 1. Mixed banked/unbanked ranks MUST be rejected.
        let repl_placement = make_two_rank_placement(ExpertPlacement::Replicated);
        let mut repl_plan =
            MeshShardPlan::from_definition_with_k_align(&def, &repl_placement, 32, 32, 32)
                .expect("replicated shard plan");
        assert!(
            repl_plan
                .reconcile_streamed_bank(&repl_placement, &[true, false])
                .is_err(),
            "mixed banked/unbanked ranks must fail"
        );

        // 2. ExpertOwned + streamed bank MUST be rejected.
        let eo_placement = make_two_rank_placement(ExpertPlacement::ExpertOwned {
            expert_ranges: vec![
                IndexRange::new(0, total_e / 2),
                IndexRange::new(total_e / 2, total_e),
            ],
            shared_owner: Some(0),
        });
        let mut eo_plan =
            MeshShardPlan::from_definition_with_k_align(&def, &eo_placement, 32, 32, 32)
                .expect("ExpertOwned shard plan");
        assert!(
            eo_plan
                .reconcile_streamed_bank(&eo_placement, &[true, true])
                .is_err(),
            "ExpertOwned must reject streamed expert bank"
        );

        let verify_streamed_ep = |plan: &MeshShardPlan, label: &str| {
            let e0 = plan.ranks[0].expert.as_ref().unwrap();
            let e1 = plan.ranks[1].expert.as_ref().unwrap();
            assert!(e0.is_sharded() && e1.is_sharded(), "{label}: must be sharded");
            assert!(
                e0.streamed_bank && e1.streamed_bank,
                "{label}: streamed_bank must be true"
            );
            assert_eq!(
                e0.physical_owned_experts(),
                None,
                "{label}: streamed rank 0 stacks remain global [E, ...]"
            );
            assert_eq!(
                e1.physical_owned_experts(),
                None,
                "{label}: streamed rank 1 stacks remain global [E, ...]"
            );
            let r0 = e0.owned_experts.expect("rank 0 owned_experts");
            let r1 = e1.owned_experts.expect("rank 1 owned_experts");
            assert_eq!(r0.start, 0, "{label}: rank 0 starts at 0");
            assert_eq!(r0.end, r1.start, "{label}: contiguous expert ownership");
            assert_eq!(r1.end, total_e, "{label}: rank 1 ends at total_e");
            assert!(r0.len() > 0 && r1.len() > 0, "{label}: non-empty expert slices");
            assert_eq!(e0.intermediate, IndexRange::new(0, total_f));
            assert_eq!(e1.intermediate, IndexRange::new(0, total_f));
            assert!(e0.owns_shared, "{label}: rank 0 owns shared");
            assert_eq!(e0.shared_intermediate, Some(IndexRange::new(0, total_s)));
            assert!(!e1.owns_shared, "{label}: rank 1 drops shared");
            assert_eq!(e1.shared_intermediate, None);

            let inspect_routed = |d: &magnitude_family_contracts::ModelDefinition| {
                d.decoder
                    .blocks
                    .iter()
                    .flat_map(|b| &b.sublayers)
                    .find_map(|s| match &s.op {
                        Operator::RoutedFfn(r) => Some((
                            r.experts,
                            r.expert_down.shape[0],
                            r.shared.as_ref().map(|sh| sh.intermediate),
                        )),
                        _ => None,
                    })
                    .expect("RoutedFfn present")
            };
            let d0 = shard_model_definition(&def, plan, 0).expect("rank 0 def");
            let d1 = shard_model_definition(&def, plan, 1).expect("rank 1 def");
            assert_eq!(inspect_routed(&d0), (total_e, total_e, Some(total_s)));
            assert_eq!(inspect_routed(&d1), (total_e, total_e, None));
        };

        // 3. Replicated + streamed bank assigns disjoint EP across ranks and rank-0-only shared.
        repl_plan
            .reconcile_streamed_bank(&repl_placement, &[true, true])
            .expect("reconcile streamed Replicated plan");
        verify_streamed_ep(&repl_plan, "Replicated");

        // 4. FeatureSplit + streamed bank assigns disjoint EP, full intermediate, and rank-0-only shared.
        let fsplit_placement = make_two_rank_placement(ExpertPlacement::FeatureSplit {
            ranges: Vec::new(),
            shared_ranges: Vec::new(),
        });
        let mut fsplit_plan =
            MeshShardPlan::from_definition_with_k_align(&def, &fsplit_placement, 32, 32, 32)
                .expect("FeatureSplit shard plan");
        fsplit_plan
            .reconcile_streamed_bank(&fsplit_placement, &[true, true])
            .expect("reconcile streamed FeatureSplit plan");
        verify_streamed_ep(&fsplit_plan, "FeatureSplit");
    }

    #[test]
    fn host_staged_probe_distinguishes_failed_or_unsupported_transfers_from_valid_measurements() {
        const PROBE_BYTES: &[usize] = &[8 * 1024, 64 * 1024, 512 * 1024, 2 * 1024 * 1024];

        // 1. Transfer/D2H/reduce/H2D errors propagate rather than fabricating 15 us / 8 GB/s.
        let err = measure_host_staged_samples_with(PROBE_BYTES, |bytes| {
            Err(HostStagedProbeError::Failed(format!(
                "D2H transfer failed at {bytes}"
            )))
        })
        .expect_err("failed HostStaged probe transfer must return Err");
        assert!(
            err.to_string().contains("D2H transfer failed"),
            "unexpected error: {err}"
        );

        // 2. Unsupported transfer marks the pair unsupported (`Ok(None)`), never fabricating a curve.
        let unsupported =
            measure_host_staged_samples_with(PROBE_BYTES, |_| Err(HostStagedProbeError::Unsupported))
                .expect("unsupported HostStaged probe must succeed with None");
        assert!(
            unsupported.is_none(),
            "unsupported transfer must not fabricate a LinkCurve"
        );

        // 3. Underdetermined / failed fit (< 2 samples) errors instead of fabricating 15 us / 8 GB/s.
        let fit_err = measure_host_staged_samples_with(&[8 * 1024], |_| Ok(1e-4))
            .expect_err("underdetermined HostStaged samples must fail fit instead of fabricating fallback");
        assert!(
            fit_err.to_string().contains("fit host-staged link curve"),
            "unexpected fit error: {fit_err}"
        );

        // 4. Valid timing measurements fit a real curve reflecting measured bandwidth/latency.
        let lat = 50e-6;
        let bw = 2.0e9;
        let curve = measure_host_staged_samples_with(PROBE_BYTES, |bytes| {
            Ok(lat + (bytes as f64) / bw)
        })
        .unwrap()
        .expect("valid probe timings must produce a fitted LinkCurve");
        assert!(
            (curve.decode_regime.latency_seconds - lat).abs() < 1e-6,
            "expected fitted decode latency ~{lat}, got {}",
            curve.decode_regime.latency_seconds
        );
        assert!(
            (curve.prefill_regime.bandwidth_bytes_per_sec - bw).abs() / bw < 1e-3,
            "expected fitted prefill bandwidth ~{bw}, got {}",
            curve.prefill_regime.bandwidth_bytes_per_sec
        );

        // 5. Real CPU pair exercises actual D2H -> all_reduce -> H2D without error or fallback.
        let catalog = Devices::discover(&[]).unwrap();
        let cpu_id = catalog.resolve(ExecutorSelector::HostCpu).unwrap();
        let opened = vec![catalog.open(cpu_id).unwrap(), catalog.open(cpu_id).unwrap()];
        let cpu_curve = measure_host_staged_group_link_curve(&catalog, &opened)
            .unwrap()
            .expect("CPU pair supports host-staged probe");
        assert!(cpu_curve.decode_regime.latency_seconds.is_finite());
    }

    #[test]
    fn search_and_load_collapse_to_non_primary_singleton_target_exact_collapsed_device() {
        use magnitude_executor::{fixtures, platform::ReleaseRate, ExecutionPath};

        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let topology = catalog.topology();
        let cpu_sel = ExecutorSelector::HostCpu;
        // Find a faster discrete/integrated GPU if present (e.g. Metal on macOS) so
        // `Mesh([HostCpu, GPU])` has non-primary singleton collapse `[GPU]` (B != A).
        let gpu_exec = topology.executors().iter().find(|ex| {
            ex.selector() != cpu_sel
                && platform::unusable_reason(ex).is_none()
                && matches!(
                    ex.kind(),
                    seismic::ExecutorKind::DiscreteGpu | seismic::ExecutorKind::IntegratedGpu
                )
        });
        let Some(gpu_exec) = gpu_exec else {
            return;
        };
        let gpu_sel = gpu_exec.selector();

        let dir = tempfile::tempdir().unwrap();
        let gguf_path = dir.path().join("collapse-fixture.gguf");
        let mut definition = fixtures::tiny_definition();
        let manifest_fixture = fixtures::tiny_manifest(&definition);
        {
            let mut header = Vec::new();
            header.extend_from_slice(b"GGUF");
            header.extend_from_slice(&3u32.to_le_bytes());
            header.extend_from_slice(&(manifest_fixture.target.tensors.len() as u64).to_le_bytes());
            header.extend_from_slice(&0u64.to_le_bytes());
            let mut payload_len = 0usize;
            for tensor in &manifest_fixture.target.tensors {
                payload_len = payload_len.div_ceil(32) * 32;
                header.extend_from_slice(&(tensor.name.len() as u64).to_le_bytes());
                header.extend_from_slice(tensor.name.as_bytes());
                header.extend_from_slice(&(tensor.shape.len() as u32).to_le_bytes());
                for &dim in tensor.shape.iter().rev() {
                    header.extend_from_slice(&dim.to_le_bytes());
                }
                header.extend_from_slice(&tensor.encoding.ggml_id().to_le_bytes());
                header.extend_from_slice(&(payload_len as u64).to_le_bytes());
                payload_len += usize::try_from(tensor.nbytes).unwrap();
            }
            header.resize(header.len().div_ceil(32) * 32 + payload_len, 0);
            std::fs::write(&gguf_path, header).unwrap();
        }
        let package = Arc::new(Package::open_without_projector(&gguf_path).unwrap());
        definition.artifact_identity = package.manifest().identity;
        let model = crate::options::ModelPolicy::default().resolve(&definition).unwrap();
        let manifest = ExecutionManifest::new(
            package.manifest().clone(),
            definition,
            model,
            crate::options::standard_service_limits(),
            ExecutionPath::Native,
            DeviceRequest::Selector(cpu_sel),
            Some(dir.path().to_owned()),
            Some(dir.path().to_owned()),
            ReleaseRate::of_machine(None),
        )
        .unwrap()
        .with_device_selection(crate::options::DeviceSelection::Mesh(vec![
            cpu_sel, gpu_sel,
        ]));

        // Store fixed measurements for both candidates (making CPU strictly slower than
        // GPU) so placement evaluates both and collapses to non-primary GPU (`gpu_sel`).
        let cpu_exec = topology.resolve(cpu_sel).unwrap();
        store_fixed_costs_scaled(&topology, cpu_exec, dir.path(), 100.0);
        store_fixed_costs(&topology, gpu_exec, dir.path());

        // `search()` must tune B (`gpu_sel`), NOT A (`cpu_sel`), and `load_mesh_domain_in`
        // with `UnpreparedUnits::Report` must find B tuned and load B directly.
        search(Rc::clone(&catalog), &manifest, &package, Rc::new(|_| ())).unwrap();
        let LoadAttempt::Loaded(loaded) = load_mesh_domain_in(
            &catalog,
            &manifest,
            package,
            UnpreparedUnits::Report,
            std::collections::BTreeMap::new(),
        )
        .unwrap() else {
            panic!("load_mesh_domain_in must not stop Unprepared after search() on collapsed singleton B");
        };
        assert_eq!(
            loaded.device, gpu_sel,
            "load must target exact collapsed singleton device B ({gpu_sel}), not primary A ({cpu_sel})"
        );
        assert!(matches!(loaded.runtime, MeshRuntime::Single { .. }));
    }

    #[test]
    fn mesh_peer_interconnect_checks_both_endpoints_and_executor() {
        use seismic::{BackendName, InterconnectKind, PhysicalIdentity, StoreKind, fixtures};

        let uuid0 = fixtures::rtx3090_uuid();
        let mut uuid1 = uuid0;
        uuid1[15] ^= 0x01;
        let mut uuid2 = uuid0;
        uuid2[15] ^= 0x02;

        let mut reports = fixtures::rtx3090_host();
        reports.cuda.push(fixtures::rtx3090_cuda(uuid0));
        reports.cuda.push(fixtures::rtx3090_cuda(uuid1));
        reports.cuda.push(fixtures::rtx3090_cuda(uuid2));
        let topo = fixtures::topology(&reports);

        let resolve_pair = |uuid: [u8; 16]| {
            let ex = topo
                .executors()
                .iter()
                .find(|e| {
                    e.backend() == BackendName::Cuda
                        && topo.physical_device(e.physical()).map(|p| p.identity())
                            == Some(&PhysicalIdentity::Uuid(uuid))
                })
                .unwrap();
            let store = topo
                .stores()
                .iter()
                .find(|s| matches!(s.kind(), StoreKind::DeviceMemory(p) if *p == ex.physical()))
                .unwrap();
            (ex.id(), store.id())
        };
        let (e0, s0) = resolve_pair(uuid0);
        let (e1, s1) = resolve_pair(uuid1);
        let (e2, s2) = resolve_pair(uuid2);

        // Real multi-GPU topology without peer links defaults to HostStaged.
        assert_eq!(
            mesh_peer_interconnect_for(&topo, &[e1, e2], &[s1, s2]),
            InterconnectKind::HostStaged
        );

        let paths = [
            (s0, s1, e0, Some(InterconnectKind::NvLink)),
            (s1, s0, e1, Some(InterconnectKind::NvLink)),
            (s0, s2, e0, Some(InterconnectKind::PcieP2p)),
            (s2, s0, e2, Some(InterconnectKind::PcieP2p)),
            (s1, s2, e1, Some(InterconnectKind::HostStaged)),
            (s2, s1, e2, Some(InterconnectKind::HostStaged)),
        ];

        // Selecting [gpu1, gpu2] has only HostStaged paths between s1 and s2;
        // s1 <-> s0 (NvLink) and s2 <-> s0 (PcieP2p) must NOT leak via one-sided endpoint matching.
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e1, e2], &[s1, s2]),
            InterconnectKind::HostStaged
        );
        // Selecting [s0, s2] without e0 or e2 in `selected_ids` must also ignore s0<->s2 PcieP2p.
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e1], &[s0, s2]),
            InterconnectKind::HostStaged
        );
        // Self-path (from == to) must be ignored even with NvLink.
        assert_eq!(
            peer_interconnect_over_paths(
                [(s0, s0, e0, Some(InterconnectKind::NvLink))].into_iter(),
                &[e0],
                &[s0],
            ),
            InterconnectKind::HostStaged
        );
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e0, e2], &[s0, s2]),
            InterconnectKind::PcieP2p
        );
        assert_eq!(
            peer_interconnect_over_paths(paths.iter().copied(), &[e0, e1], &[s0, s1]),
            InterconnectKind::NvLink
        );
    }

    #[test]
    fn partition_mesh_host_budget_splits_host_ram_across_ranks() {
        let base = MemoryBudget::fixed(32 << 30, Some(64 << 30)).with_unified_host_ram(40 << 30);

        assert_eq!(partition_mesh_host_budget(base, 1, false), base);
        assert_eq!(partition_mesh_host_budget(base, 1, true), base);
        let per_rank = partition_mesh_host_budget(base, 2, false);
        assert_eq!(per_rank.device, base.device);
        assert_eq!(per_rank.host.unwrap().capacity, 32 << 30);
        assert_eq!(per_rank.host.unwrap().available, 32 << 30);
        assert_eq!(per_rank.unified_host_ram.unwrap().capacity, 20 << 30);
        assert_eq!(per_rank.unified_host_ram.unwrap().available, 20 << 30);

        // Windows WDDM 2x RTX 3060 + 64 GiB RAM (31 GiB usable WDDM non-local
        // aperture, #714): each rank's pinned host budget is bounded to
        // `31 GiB / 4 = 7.75 GiB` so 2 ranks * 2-way WDDM accounting stays
        // within 31 GiB (while remaining HostRam spills into pageable HostOverflow).
        let wddm_base = MemoryBudget::fixed(12 << 30, Some(60 << 30)).with_host_aperture(31 << 30);
        let wddm_rank = partition_mesh_host_budget(wddm_base, 2, true);
        assert_eq!(wddm_rank.host.unwrap().capacity, (31u64 << 30) / 4);
        assert_eq!(wddm_rank.host.unwrap().available, (31u64 << 30) / 4);
        // Non-WDDM discrete Vulkan GTT splits 1/P (15.5 GiB per rank).
        let gtt_rank = partition_mesh_host_budget(wddm_base, 2, false);
        assert_eq!(gtt_rank.host.unwrap().capacity, (31u64 << 30) / 2);
        // User-capped RAM below WDDM share (`10 GiB / 2 = 5 GiB < 7.75 GiB`) is not over-clamped.
        let capped_wddm =
            MemoryBudget::fixed(12 << 30, Some(10 << 30)).with_host_aperture(31 << 30);
        assert_eq!(
            partition_mesh_host_budget(capped_wddm, 2, true)
                .host
                .unwrap()
                .capacity,
            5 << 30
        );
    }

    #[test]
    fn counting_tuning_observer_excludes_census_from_optional_budget() {
        use std::time::Duration;

        let observer = CountingTuningObserver::new();
        observer.event(&TuningEvent::Compiling {
            completed: 0,
            total: 1,
        });
        observer.event(&TuningEvent::WorkStarted {
            entry: "canonical",
            stage: seismic::Stage::Discovery,
        });
        std::thread::sleep(Duration::from_millis(15));
        observer.event(&TuningEvent::Mandatory {
            entry: "canonical",
            bindings: String::new(),
            began_seconds: 0.0,
            forming_seconds: 0.015,
            publishing_seconds: 0.0,
        });
        observer.event(&TuningEvent::Untuned {
            programs: 1,
            forming_seconds: 0.001,
        });
        assert!(
            observer.optional_search_elapsed() < Duration::from_millis(5),
            "census Compiling/WorkStarted/Mandatory/Untuned must not charge optional time: {:?}",
            observer.optional_search_elapsed()
        );

        observer.event(&TuningEvent::Progress {
            completed: 0,
            total: 100,
        });
        std::thread::sleep(Duration::from_millis(15));
        // A closing census/end event closes the open optional window cleanly.
        observer.event(&TuningEvent::Compiling {
            completed: 1,
            total: 1,
        });
        assert!(
            observer.optional_search_elapsed() >= Duration::from_millis(10),
            "optional window after Progress must accumulate search duration"
        );

        assert_eq!(
            remaining_sharded_search_budget(0, Duration::from_millis(100), Duration::from_millis(150)),
            Some(Duration::ZERO),
            "Rank 0 never skips on remaining budget"
        );
        assert_eq!(
            remaining_sharded_search_budget(1, Duration::from_millis(100), Duration::from_millis(100)),
            None
        );
        assert_eq!(
            remaining_sharded_search_budget(1, Duration::from_millis(100), Duration::from_millis(40)),
            Some(Duration::from_millis(60))
        );
    }

    #[test]
    fn load_sharded_mesh_executor_checks_prepared_marker_and_rejects_zero_kv_budget() {
        use magnitude_cost_model::{
            DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry, PlacementInput,
            WorkloadPrior, solve_placement,
        };

        let cache = tempfile::tempdir().unwrap();
        let (package, manifest) = tiny_search_fixture(cache.path(), "sharded-check.gguf");
        let package = Arc::new(package);
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let d0 = catalog.open_backend(BackendName::Cpu).unwrap();
        let d1 = catalog.open_backend(BackendName::Cpu).unwrap();

        let def = &manifest.definition;
        let cap = DeviceCapability::measured(100e9, 1e12, 4 << 30, 10e-6);
        let geom = ModelGeometry::dense(def.decoder.hidden, 128, 1, 2, 1, def.decoder.vocabulary, 4.0, 64);
        let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
        let mut placement = solve_placement(&PlacementInput::two_device(
            [cap.clone(), cap],
            link,
            geom,
            64 << 20,
            WorkloadPrior::default(),
        ))
        .unwrap();
        assert_eq!(placement.active_devices.len(), 2);

        // 1. Without Prepare marker, UnpreparedUnits::Report stops upfront before opening devices.
        assert!(!prepared_marker_ready(&manifest, UnpreparedUnits::Report).unwrap());
        assert!(matches!(
            load_sharded_mesh_executor_in(
                &catalog,
                &manifest,
                Arc::clone(&package),
                &placement,
                vec![d0.clone(), d1.clone()],
                UnpreparedUnits::Report,
                64,
            )
            .unwrap(),
            LoadAttempt::Unprepared { planned_prefill_rows: None }
        ));

        // 2. Store Prepare marker -> prepared_marker_ready succeeds; zero KV budget is rejected.
        let kc = KernelCache::open(cache.path().to_owned(), DEFAULT_KERNEL_CACHE_BYTES).unwrap();
        kc.store_prepared(&prepared_key(&manifest).unwrap()).unwrap();
        assert!(prepared_marker_ready(&manifest, UnpreparedUnits::Report).unwrap());

        placement.active_devices = vec![0, 1];
        placement.decode_active_devices = vec![0, 1];
        placement.prefill_active_devices = vec![0, 1];
        placement.device_kv_bytes = vec![64 << 20, 0];
        let err = match load_sharded_mesh_executor_in(
            &catalog,
            &manifest,
            package,
            &placement,
            vec![d0, d1],
            UnpreparedUnits::ServeDefaults,
            64,
        ) {
            Err(e) => e,
            Ok(_) => panic!("zero device_kv_bytes must be rejected cleanly"),
        };
        assert!(
            matches!(err, LoadError::Internal { ref reason } if reason.contains("device_kv_bytes")),
            "expected device_kv_bytes rejection, got {err:?}"
        );
    }

    #[test]
    fn sharded_stage_bounded_whole_admits_rank_local_sliced_weights() {
        use magnitude_cost_model::{
            DeviceCapability, IndexRange, InterconnectKind, LinkCurve, ModelGeometry,
            PlacementInput, WorkloadPrior, solve_placement,
        };
        use magnitude_family_contracts::Operator;

        let cache = tempfile::tempdir().unwrap();
        let (package, mut manifest) = tiny_search_fixture(cache.path(), "sharded-bounded-whole.gguf");
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let d0 = catalog.open_backend(BackendName::Cpu).unwrap();
        let d1 = catalog.open_backend(BackendName::Cpu).unwrap();
        let sel0 = platform::select_device(
            &catalog,
            manifest.path,
            DeviceRequest::Selector(d0.info().selector()),
            &manifest.release,
        )
        .unwrap();

        let def = &manifest.definition;
        let total_f = def
            .decoder
            .blocks
            .iter()
            .flat_map(|b| &b.sublayers)
            .find_map(|s| match &s.op {
                Operator::DenseFfn(d) => Some(d.intermediate),
                _ => None,
            })
            .expect("tiny_search_fixture has DenseFfn");
        let (q_heads, kv_heads) = def
            .decoder
            .blocks
            .iter()
            .flat_map(|b| &b.sublayers)
            .find_map(|s| match &s.op {
                Operator::Attention(a) => Some((a.heads, a.kv_heads)),
                _ => None,
            })
            .expect("tiny_search_fixture has Attention");
        let cap = DeviceCapability::measured(100e9, 1e12, 4 << 30, 10e-6);
        let geom = ModelGeometry::dense(
            def.decoder.hidden,
            total_f,
            kv_heads,
            q_heads,
            def.decoder.blocks.len() as u64,
            def.decoder.vocabulary,
            4.0,
            64,
        );
        let link = LinkCurve::single_regime(InterconnectKind::NvLink, 0.0, 1e12, 0.0);
        let mut placement = solve_placement(&PlacementInput::two_device(
            [cap.clone(), cap],
            link,
            geom,
            64 << 20,
            WorkloadPrior::default(),
        ))
        .unwrap();
        assert_eq!(placement.active_devices.len(), 2);
        placement.active_devices = vec![0, 1];
        placement.decode_active_devices = vec![0, 1];
        placement.prefill_active_devices = vec![0, 1];
        placement.device_kv_bytes = vec![64 << 20, 64 << 20];
        placement.full_model_overlap_funded = false;
        let ffn_mid = total_f / 2;
        let r0_ffn = IndexRange::new(0, ffn_mid);
        let r1_ffn = IndexRange::new(ffn_mid, total_f);
        let mut r0_res = placement.sublayers.ffn.residency[0];
        r0_res.exclusive = r0_ffn;
        r0_res.resident = r0_ffn;
        r0_res.overlap_bytes = 0;
        let mut r1_res = r0_res;
        r1_res.exclusive = r1_ffn;
        r1_res.resident = r1_ffn;
        placement.sublayers.ffn.residency = vec![r0_res, r1_res];
        for dispatch in &mut placement.sublayers.ffn.dispatch_by_row_class {
            dispatch.cuts = vec![ffn_mid];
            dispatch.ranges = vec![r0_ffn, r1_ffn];
        }
        placement.sublayers.attention.q_head_ranges = vec![
            IndexRange::new(0, q_heads / 2),
            IndexRange::new(q_heads / 2, q_heads),
        ];
        placement.sublayers.attention.kv_head_ranges = if kv_heads >= 2 {
            vec![
                IndexRange::new(0, kv_heads / 2),
                IndexRange::new(kv_heads / 2, kv_heads),
            ]
        } else {
            vec![IndexRange::new(0, kv_heads), IndexRange::new(0, kv_heads)]
        };

        // First stage without a weight bound to measure unsliced vs rank-local sliced weight bytes.
        let unbanked_draft = magnitude_executor::ExecutionPlanner::prepare(
            &sel0,
            &manifest.package,
            &manifest.definition,
            magnitude_executor::ComponentSelection { head: false, vision: false },
            manifest.path,
            magnitude_executor::PlannedMethod::Plain,
            manifest.model.kv_codec,
            magnitude_executor::mesh::default_sharded_limits_for_method(
                manifest.service.prefill_tokens().max(64) as u64,
                magnitude_executor::PlannedMethod::Plain,
            ),
        )
        .unwrap();
        let unsliced_bytes = unbanked_draft.load().weight_bytes().unwrap();

        let baseline = stage_sharded_mesh_ranks(
            &catalog,
            &manifest,
            &package,
            &placement,
            vec![d0.clone(), d1.clone()],
        )
        .unwrap();
        let max_rank_sliced_bytes = baseline
            .staged_ranks
            .iter()
            .map(|(_, _, _, _, _, _, load)| load.weight_bytes().unwrap())
            .max()
            .unwrap();
        assert!(
            max_rank_sliced_bytes < unsliced_bytes,
            "sharded rank weight bytes ({max_rank_sliced_bytes}) must be strictly smaller than unsliced ({unsliced_bytes})"
        );

        // Choose a weight bound strictly between max rank-local sliced bytes and full unsliced bytes.
        // Unsliced `plan_banked(..., Some(PlanForm::Whole))` would reject this; rank-local slicing
        // BEFORE `plan_banked` must admit `PlanForm::Whole` on every rank.
        let mid_bound = max_rank_sliced_bytes + (unsliced_bytes - max_rank_sliced_bytes) / 2;
        manifest.kernel_cache = None;
        manifest.plan_form = Some(magnitude_executor::PlanForm::Whole);
        manifest.model.weight_bound = Some(magnitude_executor::WeightBound::Cap(mid_bound));

        let rank_budget = partition_mesh_host_budget(
            MemoryBudget::of_selected_stable(&sel0).unwrap(),
            2,
            sel0.info.is_wddm(),
        );
        let unsliced_res = crate::planning::plan_banked::<magnitude_executor::AssessmentMemoryCharge>(
            &manifest,
            &sel0,
            unbanked_draft,
            manifest.plan_form,
            &rank_budget,
        );
        assert!(
            unsliced_res.is_err(),
            "unsliced bounded Whole must reject when unsliced_bytes ({unsliced_bytes}) > mid_bound ({mid_bound})"
        );

        let staged = stage_sharded_mesh_ranks(&catalog, &manifest, &package, &placement, vec![d0, d1])
            .expect("rank-local sliced bounded Whole must succeed when each rank fits mid_bound");
        assert_eq!(staged.staged_ranks.len(), 2);
        for (_, _, _, _, _, _, load) in &staged.staged_ranks {
            assert!(load.expert_bank().is_none(), "bounded Whole must remain unbanked");
            assert!(load.weight_bytes().unwrap() <= mid_bound);
        }
    }

    #[test]
    fn sharded_auto_mesh_2_of_3_viable_subset_selected() {
        use magnitude_cost_model::{
            DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry, PlacementInput,
            WorkloadPrior, solve_placement,
        };

        assert_eq!(
            candidate_mesh_groups(3, true),
            vec![vec![0, 1], vec![0, 2], vec![1, 2], vec![0, 1, 2]]
        );
        assert_eq!(candidate_mesh_groups(3, false), vec![vec![0, 1, 2]]);

        // N = 5 (AutoMesh): must enumerate all 2^5 - 5 - 1 = 26 subsets of size 2..=5,
        // including non-prefix triples such as [1, 2, 3] and [0, 2, 3].
        let n5_groups = candidate_mesh_groups(5, true);
        assert_eq!(n5_groups.len(), 26);
        assert!(n5_groups.contains(&vec![1, 2, 3]));
        assert!(n5_groups.contains(&vec![0, 2, 3]));
        assert!(n5_groups.contains(&vec![1, 2, 3, 4]));
        assert!(n5_groups.contains(&vec![0, 1, 2, 3, 4]));
        let n5_unique: std::collections::BTreeSet<&Vec<usize>> = n5_groups.iter().collect();
        assert_eq!(n5_unique.len(), n5_groups.len());

        // N = 7 (AutoMesh): all C(7,2)=21 pairs + all C(7,3)=35 triples + 4 prefix groups (4..=7).
        let n7_groups = candidate_mesh_groups(7, true);
        assert_eq!(n7_groups.len(), 21 + 35 + 4);
        assert!(n7_groups.contains(&vec![1, 2, 3]));
        assert!(n7_groups.contains(&vec![4, 5, 6]));
        assert!(n7_groups.contains(&vec![0, 1, 2, 3]));
        assert!(n7_groups.contains(&vec![0, 1, 2, 3, 4, 5, 6]));
        let n7_unique: std::collections::BTreeSet<&Vec<usize>> = n7_groups.iter().collect();
        assert_eq!(n7_unique.len(), n7_groups.len());

        let fast_link = LinkCurve::single_regime(InterconnectKind::NvLink, 5e-6, 400e9, 5e-6);

        // Under AutoMesh, when [0, 1] is viable while [0, 2] returns None and [1, 2] / [0, 1, 2]
        // fail link probing, collect_measured_group_links retains [0, 1] without failing.
        let group_links = collect_measured_group_links(3, true, |group| match group {
            [0, 1] => Ok(Some(fast_link.clone())),
            [0, 2] => Ok(None),
            _ => Err(internal("peer link probe failed on device 2")),
        })
        .expect("AutoMesh must survive partial subset probe failures");
        assert_eq!(group_links.len(), 1);
        assert!(group_links.contains_key(&vec![0, 1]));

        // Explicit Mesh still propagates probe errors for the requested group.
        assert!(
            collect_measured_group_links(3, false, |_| {
                Err(internal("peer link probe failed on device 2"))
            })
            .is_err()
        );

        // Feed the discovered 2-of-3 group_links into solve_placement on a 3-GPU host where
        // the model requires 2 GPUs of VRAM: solver must select the viable [0, 1] mesh.
        let cap = DeviceCapability::measured(1e12, 100e12, 16 << 30, 10e-6);
        let geom = ModelGeometry::dense(4096, 14336, 32, 32, 8, 32768, 2.0, 128);
        let input = PlacementInput {
            devices: vec![cap.clone(), cap.clone(), cap],
            group_links,
            model: geom,
            target_kv_budget_bytes: 1 << 30,
            workload: WorkloadPrior::default(),
        };
        let placement = solve_placement(&input).expect("2-of-3 viable subset must be selected");
        assert_eq!(placement.active_devices, vec![0, 1]);
    }

    #[test]
    fn sharded_post_norm_and_scaled_post_norm_gated_before_multi_device() {
        use magnitude_family_contracts::{OutputForm, RmsNorm, WeightDescriptor};

        let cache = tempfile::tempdir().unwrap();
        let (_package, mut manifest) = tiny_search_fixture(cache.path(), "sharded-postnorm.gguf");
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let d0 = catalog.open_backend(BackendName::Cpu).unwrap();
        let d1 = catalog.open_backend(BackendName::Cpu).unwrap();
        let sel0 = platform::select_device(
            &catalog,
            manifest.path,
            DeviceRequest::Selector(d0.info().selector()),
            &manifest.release,
        )
        .unwrap();
        let sel1 = sel0.clone();

        // Standard Residual form is eligible for multi-device.
        assert_eq!(sharded_mesh_unsupported_feature(&manifest.definition), None);

        // Qwen4Exp (LowRankGated HyperConnections + GatedDelta) and GLM5Next-style
        // source-0 PooledSelectionAttention are now eligible for ShardedMeshExecutor.
        let qwen4_def = magnitude_executor::fixtures::qwen4exp_fixture_definition();
        assert_eq!(sharded_mesh_unsupported_feature(&qwen4_def), None);

        let mut glm5next_def = manifest.definition.clone();
        if let magnitude_family_contracts::Operator::Attention(attn) =
            &mut glm5next_def.decoder.blocks[0].sublayers[0].op
        {
            let h = glm5next_def.decoder.hidden;
            attn.history[0].reads = magnitude_family_contracts::HistoryReads::Selected(
                magnitude_family_contracts::Selection::Own(Box::new(
                    magnitude_family_contracts::Indexer {
                        heads: 2,
                        width: 16,
                        top: 4,
                        scale: 1.0,
                        query: magnitude_family_contracts::IndexerQuery {
                            input: magnitude_family_contracts::IndexerInput::Hidden,
                            pre_norm: None,
                            projection: WeightDescriptor::stored("blk.0.idx_q", vec![32, h]),
                            norm: magnitude_family_contracts::HeadNorm::None,
                            rounding: magnitude_family_contracts::RowRounding::None,
                        },
                        head_weights: magnitude_family_contracts::HeadWeights::Uniform,
                        keys: magnitude_family_contracts::IndexerKeys::Pooled(
                            magnitude_family_contracts::PooledRows {
                                rate: 4,
                                projection: WeightDescriptor::stored("blk.0.idx_k", vec![16, h]),
                                pool: magnitude_family_contracts::Pool::Mean,
                                norm: magnitude_family_contracts::PoolNorm::Pooled(RmsNorm {
                                    weight: WeightDescriptor::stored("blk.0.idx_kn", vec![16]),
                                    epsilon: 1e-6,
                                }),
                                rounding: magnitude_family_contracts::RowRounding::None,
                            },
                        ),
                        candidates: magnitude_family_contracts::Candidates::All,
                    },
                )),
            );
        }
        assert_eq!(sharded_mesh_unsupported_feature(&glm5next_def), None);

        let hidden = manifest.definition.decoder.hidden;
        let norm = RmsNorm {
            weight: WeightDescriptor::stored("blk.0.post_attn_norm.weight", vec![hidden]),
            epsilon: 1e-6,
        };

        // PostNorm, ScaledPostNorm, and GatedPostNorm are now supported by ShardedMeshExecutor.
        manifest.definition.decoder.blocks[0].sublayers[0].output =
            OutputForm::PostNorm(norm.clone());
        assert_eq!(sharded_mesh_unsupported_feature(&manifest.definition), None);

        manifest.definition.decoder.blocks[0].sublayers[0].output = OutputForm::ScaledPostNorm {
            norm: norm.clone(),
            layer_scale: WeightDescriptor::stored("blk.0.layer_scale.weight", vec![1]),
        };
        assert_eq!(sharded_mesh_unsupported_feature(&manifest.definition), None);

        manifest.definition.decoder.blocks[0].sublayers[0].output = OutputForm::GatedPostNorm {
            norm,
            residual_scale: WeightDescriptor::stored("blk.0.residual_scale.weight", vec![hidden]),
        };
        assert_eq!(
            crate::planning::sharded_mesh_unsupported_feature(&manifest.definition),
            None
        );

        // Genuinely unsupported features (e.g. ShortConv) must still skip
        // multi-device link discovery cleanly.
        let mut gated_manifest = manifest.clone();
        gated_manifest.definition.decoder.blocks[0].sublayers[0].op =
            magnitude_family_contracts::Operator::ShortConv(Box::new(
                magnitude_family_contracts::ShortConv {
                    channels: hidden,
                    width: 3,
                    input_gate: WeightDescriptor::stored("blk.0.sc.b", vec![hidden, hidden]),
                    output_gate: WeightDescriptor::stored("blk.0.sc.c", vec![hidden, hidden]),
                    value: WeightDescriptor::stored("blk.0.sc.x", vec![hidden, hidden]),
                    convolution: WeightDescriptor::stored("blk.0.sc.conv", vec![hidden, 3]),
                    output: WeightDescriptor::stored("blk.0.sc.out", vec![hidden, hidden]),
                },
            ));
        assert_eq!(
            sharded_mesh_unsupported_feature(&gated_manifest.definition),
            Some("ShortConv")
        );
        let links = discover_and_measure_group_links(
            &catalog,
            &gated_manifest,
            &[sel0, sel1],
            &[d0, d1],
        )
        .unwrap();
        assert!(
            links.is_empty(),
            "ShortConv must skip multi-device link discovery"
        );
    }

    #[test]
    fn domain_refused_maps_device_capacity_error_to_insufficient_memory() {
        let scope = magnitude_executor::memory::ledger::Ledgers::new();
        let now = std::time::Instant::now();
        let host = seismic::HostSample {
            at: now,
            page_bytes: 4_096,
            total: 32 << 30,
            supply: seismic::Supply {
                free_beyond_target: 16 << 30,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: std::time::Duration::ZERO },
            cold: seismic::ColdPages { machine: 0, own: None },
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag {
                release: std::time::Duration::ZERO,
                growth: std::time::Duration::ZERO,
            },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let sample = magnitude_executor::memory::ledger::Sample::scripted(scope.changes(), host);
        let (ledgers, _) = DeviceLedgers::discrete_in(
            &scope,
            Arc::new(magnitude_executor::memory::ledger::LoadShape { stores: Vec::new() }),
        )
        .read_granted(
            &sample,
            magnitude_executor::memory::ledger::DeviceGrant::Own {
                capacity: 8 << 30,
                free: 8 << 30,
                cache_reserve: 256 << 20,
                reserve_policy: magnitude_executor::memory::supply::DiscreteCacheReservePolicy::Fixed,
            },
        );
        let cap_error = magnitude_executor::DomainError::Capacity(
            magnitude_executor::CapacityError::new(
                magnitude_executor::ResourceKind::DeviceMemory,
                12,
                0,
            ),
        );
        let load_err = domain_refused(cap_error, &ledgers);
        assert!(
            matches!(load_err, LoadError::InsufficientMemory { .. }),
            "DomainError::Capacity from measure_load/write_blocks must map to LoadError::InsufficientMemory, got {load_err:?}"
        );
    }

    #[test]
    fn uncharged_recorded_graph_demand_never_double_counts_charged_graphs() {
        let demand = ClaimDemand {
            device: 119_537_664,
            upload: 4_194_304,
            ..ClaimDemand::default()
        };
        // Nothing charged yet (Vulkan / unrecorded): full demand preserved.
        assert_eq!(uncharged_recorded_graph_demand(demand, 0), demand);
        // Partially charged (e.g. decode flights recorded, prefill union pending):
        // only the uncharged device remainder is reserved; upload stays intact.
        assert_eq!(
            uncharged_recorded_graph_demand(demand, 100_663_296),
            ClaimDemand {
                device: 119_537_664 - 100_663_296,
                upload: 4_194_304,
                ..ClaimDemand::default()
            }
        );
        // Fully charged (or exceeded by prior qualification peak): device
        // remainder clamps to 0 without underflowing, never double-charging.
        assert_eq!(
            uncharged_recorded_graph_demand(demand, 119_537_664),
            ClaimDemand {
                device: 0,
                upload: 4_194_304,
                ..ClaimDemand::default()
            }
        );
        assert_eq!(
            uncharged_recorded_graph_demand(demand, 200_000_000),
            ClaimDemand {
                device: 0,
                upload: 4_194_304,
                ..ClaimDemand::default()
            }
        );
    }

    /// Regression for BUG-018: on a tight 8 GB discrete GPU where Phase B1a
    /// (`target_weights + target_upload_peak + startup_state + recorded_graphs`)
    /// and Phase B1b (`target_weights + head_weights + head_upload_peak +
    /// startup_state + recorded_graphs`) each fit individually within VRAM
    /// (matching `AssessmentMemoryCharge::phase_peaks`), Phase B1a must admit
    /// `target import` without overlapping `drafter_reserve` (`head_weights`)
    /// or double-counting already-charged `recorded_graphs`, and Phase B1b
    /// must then admit the drafter once `upload_window` is released.
    #[test]
    fn phase_b1a_target_import_disjoint_from_b1b_drafter_and_recorded_graphs_not_double_counted() {
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let opened = catalog.open_backend(BackendName::Cpu).unwrap();

        let target_weights: u64 = 64 << 20;
        let target_upload_peak: u64 = 8 << 20;
        let head_weights: u64 = 4 << 20;
        let head_upload_peak: u64 = 2 << 20;
        let startup_state: u64 = 4 << 20;
        let recorded_graphs_planned: u64 = 3 << 20;
        let recorded_graphs_already_charged: u64 = 2 << 20;

        // Exact Phase B1a peak (disjoint from `head_weights`, recorded graphs counted once).
        let phase_b1a_peak =
            target_weights + target_upload_peak + startup_state + recorded_graphs_planned;
        let phase_b1b_peak =
            target_weights + head_weights + head_upload_peak + startup_state + recorded_graphs_planned;
        let budget = phase_b1a_peak.max(phase_b1b_peak);
        // Confirm the overlap bug would have exceeded `budget`.
        assert!(
            phase_b1a_peak + head_weights > budget,
            "fixture must exceed budget if Phase B1b drafter overlaps Phase B1a target upload"
        );
        assert!(
            phase_b1a_peak + recorded_graphs_already_charged > budget,
            "fixture must exceed budget if already-charged recorded graphs are double-counted"
        );

        let startup = startup_with_scripted_room(catalog, &opened, budget * 2, budget);

        // Simulate `record_decode()` having already charged `recorded_graphs_already_charged`
        // to the ledger, plus `startup_state` (`request_slot`).
        let _already_charged_graphs = startup
            .claim_as(
                "already charged recorded graphs",
                CommittedKind::Arena,
                ClaimDemand { device: recorded_graphs_already_charged, ..ClaimDemand::default() },
            )
            .expect("already-charged graphs fit");
        let _startup_state_claim = startup
            .claim_as(
                "startup state",
                CommittedKind::Load,
                ClaimDemand { device: startup_state, ..ClaimDemand::default() },
            )
            .expect("startup state fits");

        // Reserve ONLY the uncharged remainder of recorded graphs (no double-count).
        let remaining_graphs = uncharged_recorded_graph_demand(
            ClaimDemand { device: recorded_graphs_planned, ..ClaimDemand::default() },
            recorded_graphs_already_charged,
        );
        let _recorded_graphs_reserve = startup
            .claim_as("recorded graphs", CommittedKind::Arena, remaining_graphs)
            .expect("uncharged recorded graphs remainder fits");

        // Phase B1a: claim `upload_window` and `target_weights` WITHOUT `drafter_reserve`.
        let upload_window = startup
            .claim_as(
                "target import",
                CommittedKind::Upload,
                ClaimDemand { device: target_upload_peak, ..ClaimDemand::default() },
            )
            .expect("target upload window fits");
        let _target_weights = startup
            .claim(
                "target import",
                ClaimDemand { device: target_weights, ..ClaimDemand::default() },
            )
            .expect("Phase B1a target import must succeed without drafter overlap or graph double-count");

        // Release Phase B1a upload window, then enter Phase B1b (drafter + head upload).
        startup.ledgers.changes().change(|_| drop(upload_window));
        let _head_weights = startup
            .claim_as(
                "drafter reserve",
                CommittedKind::Component,
                ClaimDemand { device: head_weights, ..ClaimDemand::default() },
            )
            .expect("Phase B1b drafter weights fit once target upload window is released");
        let _head_upload = startup
            .claim_as(
                "the drafter head upload",
                CommittedKind::Upload,
                ClaimDemand { device: head_upload_peak, ..ClaimDemand::default() },
            )
            .expect("Phase B1b head upload fits once target upload window is released");
    }

    /// Regression for #504: when startup has already claimed/held memory in a
    /// store (e.g. 10.6 GB out of a 10.6 GB budget while another process uses
    /// VRAM) and a subsequent incremental 541.1 MB claim is refused, the
    /// resulting `LoadError::InsufficientMemory` must report the load's total
    /// demand vs the store's actual available memory rather than the misleading
    /// incremental figures (`541.1 MB required / 0 MB available`).
    #[test]
    fn incremental_startup_shortage_reports_cumulative_load_demand_and_store_budget() {
        let catalog = Rc::new(Devices::discover(&[]).unwrap());
        let opened = catalog.open_backend(BackendName::Cpu).unwrap();

        let total_vram: u64 = 16_000_000_000;
        let available_vram: u64 = 10_595_991_552;
        let incremental_claim: u64 = 541_100_000;

        let startup = startup_with_scripted_room(catalog, &opened, total_vram, available_vram);
        let _weights = startup
            .claim(
                "target import",
                ClaimDemand { device: available_vram, ..ClaimDemand::default() },
            )
            .expect("initial claim filling the available budget succeeds");

        let err = match startup.claim_as(
            "recorded graphs",
            CommittedKind::Arena,
            ClaimDemand { device: incremental_claim, ..ClaimDemand::default() },
        ) {
            Err(err) => err,
            Ok(_) => panic!("incremental claim beyond budget must fail with InsufficientMemory"),
        };

        match err {
            LoadError::InsufficientMemory { memory, .. } => {
                assert_eq!(
                    (memory.required, memory.available),
                    (available_vram + incremental_claim, available_vram),
                    "must report cumulative demand vs store budget, not incremental {incremental_claim} / 0"
                );
            }
            other => panic!("expected LoadError::InsufficientMemory, got {other:?}"),
        }
    }

    /// Issue #904: unified-host shortage normalization maps carve-out
    /// `DeviceMemory` identities (e.g. Windows Intel Arc iGPU Path 0) to
    /// `StoreIdentity::HostRam` while preserving `DeviceMemory` on discrete GPUs
    /// and `Volume` stores everywhere.
    #[test]
    fn shortage_store_normalizes_unified_carveout_to_host_ram_and_preserves_discrete_vram() {
        let igpu = seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0x12; 16]));
        let vol = seismic::StoreIdentity::Volume(seismic::VolumeId {
            device: 1,
            uuid: Some("disk-0".to_owned()),
        });
        assert_eq!(
            normalize_shortage_store(igpu.clone(), true, &igpu),
            seismic::StoreIdentity::HostRam,
            "unified carve-out device shortage must report HostRam"
        );
        assert_eq!(
            normalize_shortage_store(vol.clone(), true, &igpu),
            vol,
            "volume shortage on unified host must remain Volume"
        );
        assert_eq!(
            normalize_shortage_store(igpu.clone(), false, &igpu),
            igpu,
            "discrete GPU VRAM shortage must preserve DeviceMemory"
        );
        assert_eq!(
            normalize_shortage_store(seismic::StoreIdentity::HostRam, false, &igpu),
            seismic::StoreIdentity::HostRam,
            "discrete GPU host-staging shortage must remain HostRam"
        );
    }

    #[test]
    fn issue_883_prepared_key_distinguishes_memory_limits_for_mesh_and_capped_single() {
        const GIB: u64 = 1 << 30;
        let base_single = manifest_with_kernel_cache(Some(PathBuf::from("/cache/kernels")));
        let base_mesh = base_single.clone().with_device_selection(
            crate::options::DeviceSelection::AutoMesh {
                backend: Some(BackendName::Cuda),
            },
        );

        let mut limits_2x12 = seismic::MemoryLimits::default();
        limits_2x12.vram = seismic::StoreMemoryLimit {
            max_bytes: Some(12 * GIB),
            reserve_bytes: None,
        };
        let mut limits_12_8 = seismic::MemoryLimits::default();
        limits_12_8.devices.insert(
            seismic::PhysicalIdentity::Uuid([0x11; 16]),
            seismic::StoreMemoryLimit {
                max_bytes: Some(12 * GIB),
                reserve_bytes: None,
            },
        );
        limits_12_8.devices.insert(
            seismic::PhysicalIdentity::Uuid([0x22; 16]),
            seismic::StoreMemoryLimit {
                max_bytes: Some(8 * GIB),
                reserve_bytes: None,
            },
        );

        let mesh_default = prepared_key(&base_mesh).unwrap();
        let mesh_2x12 = prepared_key(&base_mesh.clone().with_memory_limits(limits_2x12.clone())).unwrap();
        let mesh_12_8 = prepared_key(&base_mesh.clone().with_memory_limits(limits_12_8)).unwrap();
        assert_ne!(
            mesh_default, mesh_2x12,
            "#883: AutoMesh 2x24 GiB and 2x12 GiB must have distinct prepared_keys"
        );
        assert_ne!(
            mesh_2x12, mesh_12_8,
            "#883: AutoMesh 2x12 GiB and 12+8 GiB must have distinct prepared_keys"
        );
        assert_ne!(
            mesh_default, mesh_12_8,
            "#883: AutoMesh 2x24 GiB and 12+8 GiB must have distinct prepared_keys"
        );

        let single_default = prepared_key(&base_single).unwrap();
        let single_capped = prepared_key(&base_single.clone().with_memory_limits(limits_2x12)).unwrap();
        assert_ne!(
            single_default, single_capped,
            "#883: capped single-GPU must not collide with uncapped prepared_key"
        );
    }

    /// Issue #865: the `"loaded"` memory log splits raw unallocated room
    /// (`device_free_bytes = estimate.free()`) from evictable cache
    /// (`device_evictable_bytes = estimate.cache()`) alongside existing
    /// `device_allocated_bytes`, `device_room_bytes`, and `charge` fields.
    #[test]
    fn issue_865_loaded_memory_record_splits_device_free_and_evictable_cache() {
        use magnitude_executor::memory::ledger::{CacheKind, DeviceGrant, Ledgers, Reclaim, Sample};
        use magnitude_executor::memory::supply::DiscreteCacheReservePolicy;
        use magnitude_executor::{LoadCharge, StateBytes, StoreStateBytes};
        use std::time::{Duration, Instant};

        const GIB: u64 = 1 << 30;
        let catalog = Devices::discover(&[]).unwrap();
        let device = catalog.open_backend(BackendName::Cpu).unwrap();

        let scope = Ledgers::new();
        let now = Instant::now();
        let host = seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: 64 * GIB,
            supply: seismic::Supply {
                free_beyond_target: (32 * GIB) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let sample = Sample::scripted(scope.changes(), host);
        let (ledgers, _) = DeviceLedgers::discrete_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(
                &sample,
                DeviceGrant::Own {
                    capacity: 16 * GIB,
                    free: 16 * GIB,
                    cache_reserve: 0,
                    reserve_policy: DiscreteCacheReservePolicy::Fixed,
                },
            );
        let ledger = ledgers.device();
        let committed_claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 4 * GIB))
            .expect("committed load claim fits");
        let cached_bank = ledger
            .cache(CacheKind::Bank, 3 * GIB, Reclaim::Unbacked)
            .expect("evictable bank cache fits");

        let estimate = ledger.estimate();
        assert_eq!(estimate.cache(), 3 * GIB);
        assert_eq!(estimate.free(), 9 * GIB);

        let charge = LoadCharge {
            allocated: 7 * GIB,
            state: StateBytes {
                target: StoreStateBytes { committed: GIB, occupied: 0 },
                head: None,
            },
            graph_pools: 256 << 20,
            owned_features: 64 << 20,
            target_weights: 5 * GIB,
            optional_weights: 0,
            prepared_programs: 32 << 20,
            bound_constants: 16 << 20,
        };

        let record = loaded_memory_record(&device, &charge, &estimate).unwrap();
        assert_eq!(record["moment"], "loaded");
        assert!(record["device_allocated_bytes"].is_u64());
        assert!(record["device_room_bytes"].is_u64());
        assert_eq!(record["device_free_bytes"], 9 * GIB);
        assert_eq!(record["device_evictable_bytes"], 3 * GIB);
        assert_eq!(record["charge"]["allocated"], 7 * GIB);
        assert_eq!(record["charge"]["weights"], 5 * GIB);
        assert_eq!(record["charge"]["state"], GIB);

        drop((cached_bank, committed_claim));
    }
}
