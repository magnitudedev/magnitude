//! The driver memory a device's instantiated graphs hold
//! ([`GraphCost::Pooled`]), measured once per device in a process.
//!
//! Instantiating a graph and uploading it takes device memory no allocation
//! charges, all of it then (a first launch takes none): for the executable
//! graph, and for each kernel node whatever its parameters. On an RTX 3090
//! (2026-11-02, instantiated and uploaded) that was about 90 KiB a graph
//! and 7.9 KiB a node, each linear in its count. The driver takes it in
//! steps of the device's allocation granule, and keeps what a
//! destroyed graph held for the graphs instantiated after it, so a
//! measurement is of fresh memory only before any graph is destroyed.
//!
//! Each term bounds a slope, measured over enough of its unit that the granule
//! resolves it to [`SPAN`]ths: one-node graphs (a graph and a node each)
//! and chains of [`CHAIN`] nodes (a graph and that many nodes), each
//! instantiated in batches until what the process holds on the device grew
//! by [`SPAN`] granules. Every graph stays instantiated until all are
//! measured.
//!
//! What a slope reads is the memory the device holds for this process, as
//! NVML counts it ([`Holdings`]), never the device's free memory: other
//! programs move that, and on a device whose memory is the host's (GB10)
//! so does every allocation and page the system makes, so a measurement
//! beside other work read 3.96 MB a one-node graph and nothing a chain, a
//! negative term. Where NVML counts no process (no NVML: Windows) it reads
//! what the device holds of everyone's, and says so. Either reading can
//! still move under the measurement (another thread of the process, a
//! graph the process destroyed whose memory the driver hands on), so each
//! slope is measured twice, interleaved. An unresolved slope supports
//! context-local attempts only. Each such attempt has to demonstrate
//! actual reuse before it can issue.

use crate::driver::{self, Edge, KernelNodeParams};
use crate::executor::Device;
use crate::CudaPtxPrograms;
use seismic_native_target::errors::ExecutionError;
use seismic_native_target::{ProgramEntry, ProgramSource};
use seismic_native_target::graph_cost::{GraphCensus, GraphCost};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, OnceLock};

/// The granules each measurement spans at least: each term is resolved to
/// a granule in this many, what the free memory's granular readings allow.
const SPAN: u64 = 16;
/// The nodes of each chain the node term is measured over.
const CHAIN: u64 = 1024;
/// The most units a measurement takes: where they span fewer than
/// [`SPAN`] granules, a unit costs less than a 4096th of a granule per
/// granule of span, and the slope is still what they took.
const MOST_UNITS: u64 = 1 << 16;

/// The empty kernel a calibration node launches, taking one word, as PTX
/// (NUL-terminated, as the driver's loader reads it), and its entry.
/// Targets `sm_80` / PTX 7.1 rather than deprecated Maxwell (`sm_50`) PTX
/// targets that CUDA 13+ drivers (such as GB10) reject during JIT compilation.
const KERNEL: (&str, &str) = (
    ".version 7.1\n.target sm_80\n.address_size 64\n.visible .entry seismic_graph(.param .u64 seismic_word)\n{\n\tret;\n}\n\0",
    "seismic_graph",
);

/// Share resolved prices across openings of a physical device only.
static COSTS: Mutex<BTreeMap<[u8; 16], GraphCost>> = Mutex::new(BTreeMap::new());

/// `CUDA_ERROR_NOT_SUPPORTED`.
const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;

/// Why a CUDA device's driver failed the minimal graph-support probe required
/// for execution and graph-memory measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GraphSupportError {
    /// A required CUDA graph driver entry point is absent from the loaded library.
    MissingSymbol(&'static str),
    /// The driver returned `CUDA_ERROR_NOT_SUPPORTED` (801) for a required
    /// graph operation (for example ZLUDA shims that stub `cuGraphAddKernelNode`
    /// or `cuGraphCreate`).
    Unsupported(driver::DriverError),
    /// Another driver or JIT error prevented the minimal graph lifecycle from
    /// completing.
    ProbeFailed(String),
    /// The device is transiently busy; never cached across discovery refreshes.
    Busy(String),
}

/// Process-wide cache of permanent CUDA graph-support probe outcomes per device
/// ordinal. Transient `Busy` results are not cached so a later discovery retry
/// can re-probe once the device becomes free.
static GRAPH_SUPPORT: OnceLock<Mutex<HashMap<u32, Result<(), GraphSupportError>>>> =
    OnceLock::new();

/// Verify that `driver` exposes every CUDA graph entry point that execution
/// and graph-memory measurement unconditionally call.
fn required_graph_symbols(driver: &driver::Driver) -> Result<(), &'static str> {
    let required: [(&'static str, bool); 9] = [
        ("cuGraphCreate", driver.graph_create.is_some()),
        ("cuGraphAddKernelNode_v2", driver.graph_add_kernel_node.is_some()),
        ("cuGraphInstantiateWithFlags", driver.graph_instantiate.is_some()),
        ("cuGraphDestroy", driver.graph_destroy.is_some()),
        ("cuGraphExecDestroy", driver.graph_exec_destroy.is_some()),
        (
            "cuGraphExecKernelNodeSetParams_v2",
            driver.graph_exec_kernel_node_set_params.is_some(),
        ),
        ("cuGraphNodeSetEnabled", driver.graph_node_set_enabled.is_some()),
        ("cuGraphUpload", driver.graph_upload.is_some()),
        ("cuGraphLaunch", driver.enqueue.has_graph_launch()),
    ];
    for (symbol, present) in required {
        if !present {
            return Err(symbol);
        }
    }
    Ok(())
}

fn classify_driver_error(error: driver::DriverError) -> GraphSupportError {
    if error.code == CUDA_ERROR_NOT_SUPPORTED {
        GraphSupportError::Unsupported(error)
    } else if error.is_busy() {
        GraphSupportError::Busy(error.to_string())
    } else {
        GraphSupportError::ProbeFailed(error.to_string())
    }
}

fn classify_jit_error(error: driver::JitError) -> GraphSupportError {
    match error {
        driver::JitError::Driver(err) => classify_driver_error(err),
        driver::JitError::Toolchain { error: err, log } => match classify_driver_error(err) {
            GraphSupportError::ProbeFailed(detail) => {
                let log = log.trim();
                if log.is_empty() {
                    GraphSupportError::ProbeFailed(detail)
                } else {
                    GraphSupportError::ProbeFailed(format!("{detail}: {log}"))
                }
            }
            other => other,
        },
        driver::JitError::MalformedImage(detail) => GraphSupportError::ProbeFailed(detail),
    }
}

/// Exercise the minimal CUDA graph lifecycle on `ordinal` in a temporary
/// primary context: module load of the empty calibration kernel, graph create,
/// kernel node add, instantiate, kernel-node param update, node enable toggle,
/// upload, launch, and synchronize. Releasing the temporary context tears down
/// the probe's resources when no live context is held.
fn probe_graph_support_live(ordinal: u32) -> Result<(), GraphSupportError> {
    let driver = driver::Driver::load().map_err(GraphSupportError::ProbeFailed)?;
    required_graph_symbols(&driver).map_err(GraphSupportError::MissingSymbol)?;
    let ordinal_c = c_int::try_from(ordinal)
        .map_err(|_| GraphSupportError::ProbeFailed(format!("ordinal {ordinal} exceeds the driver ABI")))?;
    let context = driver::Context::retain(driver, ordinal_c).map_err(classify_driver_error)?;
    let (source, entry) = KERNEL;
    let (_module, functions) = driver::load_module(&context, source.as_bytes(), &[entry])
        .map_err(classify_jit_error)?;
    let mut word = [0u8; 8];
    let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
    let launch = node(functions[0], &mut parameters);
    let mut graph = driver::Graph::new(&context).map_err(classify_driver_error)?;
    graph
        .push_kernel(&launch, Edge::Complete, &[])
        .map_err(classify_driver_error)?;
    let exec = graph.instantiate().map_err(classify_driver_error)?;
    exec.set_kernel(graph.node(0), &launch)
        .map_err(classify_driver_error)?;
    exec.set_enabled(graph.node(0), false)
        .map_err(classify_driver_error)?;
    exec.set_enabled(graph.node(0), true)
        .map_err(classify_driver_error)?;
    let stream = driver::Stream::new(&context).map_err(classify_driver_error)?;
    exec.upload(&stream).map_err(classify_driver_error)?;
    exec.launch(&stream).map_err(classify_driver_error)?;
    stream.synchronize_direct().map_err(classify_driver_error)?;
    Ok(())
}

/// Probe and cache whether `ordinal`'s CUDA driver supports the graph
/// operations required by Magnitude's CUDA backend. Runs at most once per
/// process per ordinal for any permanent outcome (`Ok` or unsupported/failed),
/// so discovery rejects incomplete CUDA shims (such as ZLUDA returning
/// `CUDA_ERROR_NOT_SUPPORTED` 801) before automatic selection commits to CUDA.
pub(crate) fn probe_graph_support(ordinal: u32) -> Result<(), GraphSupportError> {
    probe_graph_support_cached(ordinal, probe_graph_support_live)
}

fn probe_graph_support_cached(
    ordinal: u32,
    probe: impl FnOnce(u32) -> Result<(), GraphSupportError>,
) -> Result<(), GraphSupportError> {
    let cache = GRAPH_SUPPORT.get_or_init(Mutex::default);
    {
        let guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.get(&ordinal) {
            return cached.clone();
        }
    }
    let outcome = probe(ordinal);
    if !matches!(outcome, Err(GraphSupportError::Busy(_))) {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(ordinal, outcome.clone());
    }
    outcome
}

/// What graphs instantiated on `device` hold, measured on its first call
/// in the process and kept for the physical device after.
/// Its kernel forms through `programs`, the device's.
pub fn graph_cost(device: &Device, programs: &CudaPtxPrograms) -> Result<GraphCost, ExecutionError> {
    if let Some(cost) = device.resolved_graph_cost() {
        return Ok(cost);
    }
    let uuid = device.graphs().uuid;
    let cost = {
        let mut costs = COSTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cost) = device.resolved_graph_cost() {
            return Ok(cost);
        }
        let cost = if let Some(cost) = costs.get(&uuid) {
            *cost
        } else {
            let cost = measure(device, programs)?;
            if matches!(cost, GraphCost::Pooled { .. }) {
                costs.insert(uuid, cost);
            }
            cost
        };
        device.graphs().install(cost);
        cost
    };
    Ok(cost)
}

/// The driver memory a device's instantiated graphs hold: the graphs and
/// launches of every live graph priced at the device's cost
/// (`GraphPoolState::price_of`), rounded to the granule once over them all, as the
/// driver takes it. A context-only witness rechecks incremental holdings
/// on upload. Because CUDA retains destroyed graph memory for subsequent graphs
/// until the context is released, the pool's ledger charge and driver memory
/// track the context-lifetime high-water mark: instantiating a graph raises
/// the charge on [`driver::Context`] only when the live price exceeds the
/// prior peak, dropping a graph reduces only the live census so later graphs
/// reuse the pool without double-charging, and the retained peak is released
/// in [`driver::Context::drop`].
pub(crate) struct GraphPool {
    uuid: [u8; 16],
    own: std::sync::Arc<dyn seismic_memory::entry::Entry>,
    context: std::sync::Arc<driver::Context>,
    state: Mutex<GraphPoolState>,
}

/// Pure high-water-mark accounting for a device's graph pool: the device's
/// graph cost, live graph census, and the monotonic context-lifetime peak
/// bytes already charged.
#[derive(Default)]
struct GraphPoolState {
    cost: Option<GraphCost>,
    live: GraphCensus,
    peak_bytes: u64,
}

impl GraphPoolState {
    fn price_of(&self, census: GraphCensus) -> Result<u64, ExecutionError> {
        self.cost.ok_or_else(|| failure("CUDA graph memory has not been measured"))?
            .bytes(census)
            .map(|bytes| bytes.device)
            .ok_or_else(|| match self.cost {
                Some(GraphCost::CudaObserved { .. }) => failure("graph census exceeds the observed CUDA context"),
                _ => failure("the live graphs' census prices past the address range"),
            })
    }

    fn growth(&self, census: GraphCensus) -> Result<(GraphCensus, u64), ExecutionError> {
        let live = self.live.plus(census)
            .ok_or_else(|| failure("the live graphs' census overflows"))?;
        Ok((live, self.price_of(live)?))
    }

    fn instantiated(&mut self, census: GraphCensus) -> Result<Option<u64>, ExecutionError> {
        let (live, price) = self.growth(census)?;
        self.live = live;
        Ok(self.grow_to(price))
    }

    fn retain(&mut self, bytes: u64) -> Result<Option<u64>, ExecutionError> {
        let peak = self.peak_bytes.checked_add(bytes)
            .ok_or_else(|| failure("retained CUDA graph storage exceeds u64"))?;
        Ok(self.grow_to(peak))
    }

    fn grow_to(&mut self, price: u64) -> Option<u64> {
        if price <= self.peak_bytes {
            return None;
        }
        self.peak_bytes = price;
        Some(price)
    }

    fn dropped(&mut self, census: GraphCensus) {
        let left = |live: u64, dropped: u64| {
            live.checked_sub(dropped)
                .expect("a dropped graph was counted live")
        };
        self.live = GraphCensus {
            graphs: left(self.live.graphs, census.graphs),
            launches: left(self.live.launches, census.launches),
            ..self.live
        };
    }
}

impl GraphPool {
    pub(crate) fn new(
        uuid: [u8; 16],
        own: std::sync::Arc<dyn seismic_memory::entry::Entry>,
        context: std::sync::Arc<driver::Context>,
    ) -> Self {
        Self { uuid, own, context, state: Mutex::default() }
    }

    /// Install the device's resolved [`GraphCost`] (either freshly measured by
    /// [`graph_cost`] or supplied from cached platform configuration at device
    /// open) so every subsequent graph instantiation prices at the exact same
    /// cost as planning and `Device::graph_cost()`.
    pub(crate) fn set_cost(&self, cost: GraphCost) {
        assert!(cost.applies_to(seismic_lang::registry::BackendName::Cuda));
        self.install(cost);
    }

    fn install(&self, cost: GraphCost) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(cost.applies_to(seismic_lang::registry::BackendName::Cuda)
            || matches!(cost, GraphCost::CudaObserved { graphs, launches } if graphs > 0 && launches >= graphs));
        assert_eq!(*state.cost.get_or_insert(cost), cost, "a live pool cannot change its price");
    }

    /// The resolved [`GraphCost`] recorded on this graph pool, if any.
    pub(crate) fn resolved_cost(&self) -> Option<GraphCost> {
        let state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.cost
    }

    /// Context-lifetime high-water mark bytes currently charged to `self.own`
    /// for instantiated graphs on this device.
    pub(crate) fn peak_bytes(&self) -> u64 {
        let state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.peak_bytes
    }

    /// The entry the graphs' memory is charged to: a graph's instantiation
    /// and its record are one change.
    pub(crate) fn entry(&self) -> &std::sync::Arc<dyn seismic_memory::entry::Entry> {
        &self.own
    }

    /// Prepare before publishing a graph or issuing any kernel. For a
    /// context-only observation the combined live census must fit *and*
    /// the actual upload must still reuse backing. Serialize this trial
    /// with graph acquisition and release, including driver destruction.
    pub(crate) fn prepare<T>(
        &self,
        device: &Device,
        census: GraphCensus,
        prepare: impl FnOnce(u64) -> Result<T, ExecutionError>,
    ) -> Result<T, ExecutionError> {
        let change = self.entry().change();
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let required = state.price_of(census)?;
        if matches!(state.cost, Some(GraphCost::CudaObserved { .. })) {
            let (live, _) = state.growth(census)?;
            let holdings = Holdings::of(device)?;
            let trial = reuse(|| holdings.read(device), || prepare(required), |retained| {
                if let Some(peak) = state.retain(retained)? {
                    self.context.grow_graph_charge(&change, &self.own, peak);
                }
                Ok(())
            })?;
            state.live = live;
            return Ok(trial);
        }
        // A resolved slope needs no per-upload telemetry or exclusion.
        drop(state);
        let trial = prepare(required)?;
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(peak) = state.instantiated(census)? {
            self.context.grow_graph_charge(&change, &self.own, peak);
        }
        Ok(trial)
    }

    /// A graph of `census` dropped on `device`: reduces the live census so
    /// subsequent graphs reuse the retained pool up to the high-water mark,
    /// without freeing the ledger charge or driver memory (CUDA retains the
    /// backing memory until the context drops).
    pub(crate) fn dropped(&self, census: GraphCensus, exec: Option<driver::GraphExec>) {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        drop(exec);
        state.dropped(census);
    }
}

/// An upload that exceeded a zero-increment attempt is destroyed before
/// observing its retained bytes. A failed upload can retain storage too.
fn reuse<T>(
    mut held: impl FnMut() -> Result<u64, ExecutionError>,
    prepare: impl FnOnce() -> Result<T, ExecutionError>,
    retain: impl FnOnce(u64) -> Result<(), ExecutionError>,
) -> Result<T, ExecutionError> {
    let before = held()?;
    let error = match prepare() {
        Ok(trial) => match held() {
            Ok(after) if after <= before => return Ok(trial),
            Ok(after) => failure(format!("CUDA graph needed {} additional bytes before issue", after - before)),
            Err(error) => error,
        },
        Err(error) => error,
    };
    retain(held()?.saturating_sub(before))?;
    Err(error)
}

fn failure(error: impl std::fmt::Debug) -> ExecutionError {
    ExecutionError::SubmissionFailed(format!("measuring the graphs' driver memory: {error:?}"))
}

/// One graph's kernel node: an empty kernel of `function` taking
/// `parameters`.
fn node(function: driver::Handle, parameters: &mut [*mut c_void; 1]) -> KernelNodeParams {
    KernelNodeParams {
        function,
        grid: [1; 3],
        block: [1; 3],
        shared_bytes: 0,
        parameters: parameters.as_mut_ptr(),
        extra: std::ptr::null_mut(),
        kernel: std::ptr::null_mut(),
        context: std::ptr::null_mut(),
    }
}

/// A chain of `count` nodes launching `launch`.
fn chain(
    context: &std::sync::Arc<driver::Context>,
    launch: &KernelNodeParams,
    count: u64,
) -> Result<driver::Graph, ExecutionError> {
    let mut graph = driver::Graph::new(context).map_err(failure)?;
    for index in 0..count as usize {
        let after: &[usize] = if index == 0 { &[] } else { &[index - 1] };
        graph.push_kernel(launch, Edge::Complete, after).map_err(failure)?;
    }
    Ok(graph)
}

/// `graph` instantiated and uploaded, as a replay prepares its graphs
/// (`DirectGraphBuilder::instantiate`).
fn prepared(device: &Device, graph: driver::Graph) -> Result<driver::GraphExec, ExecutionError> {
    let exec = graph.instantiate().map_err(failure)?;
    exec.upload(device.stream()).map_err(failure)?;
    device.stream().synchronize_direct().map_err(failure)?;
    Ok(exec)
}

/// What the device holds that a slope reads: this process's memory on it as
/// NVML counts it, or, where NVML counts no process, everything it holds.
/// Windows reads no NVML: under WDDM the device's reading is this process's
/// own budget.
enum Holdings {
    #[cfg(not(target_os = "windows"))]
    Process(crate::nvml::NvmlDevice, u32),
    Device,
}

impl Holdings {
    #[cfg(target_os = "windows")]
    fn of(_device: &Device) -> Result<Self, ExecutionError> {
        Ok(Self::Device)
    }

    #[cfg(not(target_os = "windows"))]
    fn of(device: &Device) -> Result<Self, ExecutionError> {
        let uuid = device.graphs().uuid;
        let pid = std::process::id();
        Ok(match crate::nvml::NvmlDevice::open(uuid) {
            Some(nvml) if nvml.process_bytes(pid).is_ok() => Self::Process(nvml, pid),
            _ => Self::Device,
        })
    }

    fn read(&self, device: &Device) -> Result<u64, ExecutionError> {
        match self {
            #[cfg(not(target_os = "windows"))]
            Self::Process(nvml, pid) => nvml.process_bytes(*pid).map_err(failure),
            Self::Device => {
                let info = device.memory_info()?;
                info.total_bytes.checked_sub(info.free_bytes)
                    .ok_or_else(|| failure("device free bytes exceed total bytes"))
            }
        }
    }
}

fn measure(device: &Device, programs: &CudaPtxPrograms) -> Result<GraphCost, ExecutionError> {
    let context = device.context();
    let granule = driver::allocation_granularity(context).map_err(failure)?;
    let (source, entry) = KERNEL;
    let entry = ProgramEntry::named(entry);
    let source = ProgramSource {
        text: source.strip_suffix('\0').expect("the kernel's PTX is NUL-terminated").to_owned(),
        entries: vec![entry.clone()],
    };
    let formed = programs.form(std::slice::from_ref(&source)).map_err(failure)?;
    let (module, position) = formed[0].program(&entry);
    let function = module.function(position);
    let mut word = [0u8; 8];
    let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
    let launch = node(function, &mut parameters);
    let holdings = Holdings::of(device)?;
    let held = || holdings.read(device);
    // Calibration creates driver graphs outside the production builder.
    // Its retained memory belongs to this context only, even when the
    // slopes are cached for later openings of the same device.
    let pool = device.graphs();
    let change = pool.entry().change();
    let baseline = held()?;
    let span = granule.checked_mul(SPAN).filter(|&bytes| bytes > 0)
        .ok_or_else(|| failure("invalid driver allocation granularity"))?;
    let mut kept = Vec::new();
    let mut samples = [Batch::default(); 4];
    // Do not propagate a failed formation, upload, sync or reading until
    // all executables are gone and the retained delta has been charged.
    let result = (|| -> Result<(), ExecutionError> {
        for (sample, nodes) in samples.iter_mut().zip([1, CHAIN, 1, CHAIN]) {
            sample.before = held()?;
            sample.nodes = nodes;
            // Even a large concurrent rise cannot skip the first graph.
            // Bound executable count as well as nodes when a pool is hot.
            loop {
                kept.push(prepared(device, chain(context, &launch, nodes)?)?);
                sample.graphs += 1;
                sample.after = held()?;
                if sample.growth() >= span || sample.graphs >= CHAIN || sample.graphs * nodes >= MOST_UNITS {
                    break;
                }
            }
        }
        Ok(())
    })();
    drop(kept);
    let delta = held()?.saturating_sub(baseline);
    // On interruption the last upload may have retained memory without
    // returning a handle or a final reading. Include its post-drop delta.
    let retained = if result.is_ok() {
        delta.min(samples.iter().fold(0u64, |sum, s| sum.saturating_add(s.growth())))
    } else {
        delta
    };
    drop(formed);
    let mut state = pool.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(peak) = state.retain(retained)? {
        context.grow_graph_charge(&change, pool.entry(), peak);
    }
    result?;
    let cost = observed_cost(samples, granule)?;
    tracing::info!(?samples, ?cost, retained, device_wide = matches!(holdings, Holdings::Device),
        "CUDA graph calibration");
    Ok(cost)
}

#[derive(Clone, Copy, Default, Debug)]
struct Batch {
    nodes: u64,
    graphs: u64,
    before: u64,
    after: u64,
}

impl Batch {
    fn growth(&self) -> u64 {
        self.after.saturating_sub(self.before)
    }

}

/// Every contiguous span bills G * graph + L * launch. The unknown
/// position within the current allocation granule is shared by consecutive
/// readings. Its change between any two endpoints is less than a granule,
/// regardless of span length. Add the raw byte uncertainty before dividing
/// by the *actual* counts. Intersect spans, including across batch boundaries,
/// so that one initial position must explain the whole retained pool.
#[derive(Clone, Copy)]
struct Span {
    graphs: i128,
    launches: i128,
    low: i128,
    high: i128,
}

fn pooled_terms(samples: &[Batch; 4], granule: u64) -> Option<(u64, u64)> {
    let minimum = granule.checked_mul(SPAN)?;
    let mut spans = Vec::with_capacity(10);
    for (start, first) in samples.iter().enumerate() {
        let mut graphs = 0;
        let mut launches = 0;
        let mut previous = first.before;
        for s in &samples[start..] {
            if previous != s.before || s.growth() < minimum {
                return None;
            }
            previous = s.after;
            graphs += i128::from(s.graphs);
            launches += i128::from(s.graphs * s.nodes);
            let growth = i128::from(s.after) - i128::from(first.before);
            // Integer holdings have residual positions 0..granule-1.
            let error = i128::from(granule - 1);
            spans.push(Span { graphs, launches, low: growth - error, high: growth + error });
        }
    }
    let graph = upper_term(&spans, |s| (s.graphs, s.launches))?;
    let launch = upper_term(&spans, |s| (s.launches, s.graphs))?;
    Some((graph, launch))
}

/// Project the common feasible region onto one coefficient x. For each
/// pair of spans require (low_i - a_i*x)/b_i <= (high_j - a_j*x)/b_j.
/// Cross products are exact: observations use at most 65 bits and counts
/// at most 18 bits (four batches each bounded by MOST_UNITS). Both terms
/// must be provably positive. Round each supremum up independently so
/// every nonnegative graph census is covered, even if the two maxima
/// occur at different feasible points.
fn upper_term(spans: &[Span], counts: impl Fn(&Span) -> (i128, i128)) -> Option<u64> {
    let mut lower = (0, 1);
    let mut upper = (i128::from(u64::MAX) + 1, 1);
    for i in spans {
        let (a, b) = counts(i);
        for j in spans {
            let (c, d) = counts(j);
            let coefficient = c * b - a * d;
            let limit = j.high * b - i.low * d;
            if coefficient > 0 {
                if limit * upper.1 < upper.0 * coefficient {
                    upper = (limit, coefficient);
                }
            } else if coefficient < 0 {
                if -limit * lower.1 > lower.0 * -coefficient {
                    lower = (-limit, -coefficient);
                }
            } else if limit < 0 {
                return None;
            }
        }
    }
    if lower.0 == 0 || lower.0 * upper.1 > upper.0 * lower.1 {
        return None;
    }
    u64::try_from((upper.0 + upper.1 - 1) / upper.1).ok()
}

/// Only reproducible, positive, resolved growth provides a transferable
/// price. A censored or noisy reading witnesses the simultaneous census
/// instead. Its next use must recheck the actual upload before publication.
fn observed_cost(samples: [Batch; 4], granule: u64) -> Result<GraphCost, ExecutionError> {
    granule.checked_mul(SPAN).filter(|&bytes| bytes > 0)
        .ok_or_else(|| failure("invalid driver allocation granularity"))?;
    let mut graphs = 0;
    let mut launches = 0;
    for (s, nodes) in samples.iter().zip([1, CHAIN, 1, CHAIN]) {
        if s.nodes != nodes || !(1..=CHAIN.min(MOST_UNITS / nodes)).contains(&s.graphs) {
            return Err(failure("incomplete CUDA graph calibration"));
        }
        graphs += s.graphs;
        launches += s.graphs * nodes;
    }
    Ok(match pooled_terms(&samples, granule) {
        Some((graph, launch)) => GraphCost::Pooled { graph, launch, granule },
        None => GraphCost::CudaObserved { graphs, launches },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batches(readings: [(u64, u64); 4]) -> [Batch; 4] {
        let mut held = 0;
        let mut sequence = [1, CHAIN, 1, CHAIN].into_iter();
        readings.map(|(graphs, delta)| {
            let nodes = sequence.next().unwrap();
            let before = held;
            held += delta;
            Batch { nodes, graphs, before, after: held }
        })
    }

    #[test]
    fn observed_graph_census_distinguishes_censoring_noise_and_missing_work() {
        let single = (1, 128);
        let chain = (1, 128 + (CHAIN - 1) * 4);
        let priced = batches([single, chain, single, chain]);
        assert_eq!(observed_cost(priced, 1).unwrap(),
            GraphCost::Pooled { graph: 124, launch: 4, granule: 1 });
        for trial in [
            priced.map(|s| Batch { before: s.after, ..s }),
            batches([single, chain, (1, 8000), chain]),
            batches([single, chain, (1, 0), chain]),
            batches([chain, single, chain, single]),
            batches([single, (1, 128 * CHAIN + 1), single, (1, 128 * CHAIN + 1)]),
        ] {
            assert_eq!(observed_cost(trial, 8).unwrap(),
                GraphCost::CudaObserved { graphs: 4, launches: 2 * CHAIN + 2 });
        }
        assert!(observed_cost(priced, 0).is_err());
        assert!(observed_cost([Batch::default(); 4], 8).is_err());
    }

    #[test]
    fn observed_graph_resolution_uses_batch_counts_and_shared_rounding() {
        let granule = 2 << 20;
        let span = SPAN * granule;
        let disagree = batches([(512, span), (4, span), (171, span), (4, span)]);
        assert!(matches!(observed_cost(disagree, granule).unwrap(), GraphCost::CudaObserved { .. }));
        // Both repeat pairs overlap separately. The two adjacent sums
        // differ by two granules, impossible for one common pair of slopes.
        let incompatible = batches([(1, 128), (1, 4096), (1, 136), (1, 4104)]);
        assert!(matches!(observed_cost(incompatible, 8).unwrap(), GraphCost::CudaObserved { .. }));
    }

    #[test]
    fn observed_graph_price_bounds_all_rounding_phases_and_mixed_censuses() {
        let granule = 256u64;
        for offset in 0..granule {
            let mut actual = offset;
            let samples = [(1, 43), (CHAIN, 2), (1, 47), (CHAIN, 3)].map(|(nodes, graphs)| {
                let before = actual.next_multiple_of(granule);
                actual += graphs * (113 + nodes * 7);
                Batch { nodes, graphs, before, after: actual.next_multiple_of(granule) }
            });
            let cost = observed_cost(samples, granule).unwrap();
            let GraphCost::Pooled { graph, launch, .. } = cost else { panic!("{cost:?}") };
            assert!(graph >= 113 && launch >= 7);
            for (graphs, launches) in [(1, 1), (32, 32), (8, 8192), (128, 129)] {
                let census = GraphCensus { graphs, launches, ..Default::default() };
                let rounded = (graphs * 113 + launches * 7).next_multiple_of(granule);
                assert!(cost.bytes(census).unwrap().device >= rounded);
            }
        }
    }

    #[test]
    fn observed_graph_rollback_preserves_retained_growth_and_prior_peak() {
        use std::cell::Cell;
        let mut pool = GraphPoolState {
            cost: Some(GraphCost::CudaObserved { graphs: 1, launches: 2 }),
            peak_bytes: 128,
            ..Default::default()
        };
        let census = GraphCensus::graph(GraphCensus::launch(0)).unwrap();
        let held = Cell::new(128);
        struct Trial<'a>(&'a Cell<u64>);
        impl Drop for Trial<'_> {
            fn drop(&mut self) { self.0.set(144); }
        }
        let trial = reuse(|| Ok(held.get()), || {
            held.set(192);
            Ok(Trial(&held))
        }, |bytes| pool.retain(bytes).map(|_| ()));
        assert!(trial.is_err());
        assert_eq!(pool.peak_bytes, 144);
        assert_eq!(pool.live, GraphCensus::default());
        let failed: Result<(), _> = reuse(|| Ok(held.get()), || {
            held.set(152);
            Err(failure("failed upload"))
        }, |bytes| pool.retain(bytes).map(|_| ()));
        assert!(failed.is_err());
        assert_eq!(pool.peak_bytes, 152);
        reuse(|| Ok(held.get()), || Ok(()), |_| panic!("no increment")).unwrap();
        assert_eq!(pool.instantiated(census).unwrap(), None);
        assert!(pool.instantiated(census).is_err());
        assert_eq!(pool.live, census);
    }

    /// A measurement after other work on the same device (graphs
    /// instantiated and destroyed, whose memory the driver keeps, and
    /// memory allocated and freed) reads what one before it did, within a
    /// span's resolution, or is refused: never another cost.
    #[test]
    fn a_measurement_after_other_work_reads_the_same_cost_or_none() {
        let Some((_exclusive, opened)) = crate::test_device() else {
            return;
        };
        let record = seismic_lang::registry::TestDevice::opened(seismic_lang::registry::BackendName::Cuda);
        let programs = crate::test_ptx_programs(&opened);
        let device = opened.service;
        let first = measure(&device, &programs).unwrap();
        // Calibration has uploaded and synchronized every measured graph.
        if let Some(record) = record {
            record.ran();
        }
        let context = device.context();
        let (source, entry) = KERNEL;
        let (_module, functions) = driver::load_module(context, source.as_bytes(), &[entry]).unwrap();
        let function = functions[0];
        let mut word = [0u8; 8];
        let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
        let launch = node(function, &mut parameters);
        let other = (0..256).map(|count| prepared(&device, chain(context, &launch, 1 + count % 64).unwrap()).unwrap()).collect::<Vec<_>>();
        drop(other);
        let buffers = (0..8).map(|_| device.allocate_device(64 << 20, 256, &crate::test_entry()).unwrap()).collect::<Vec<_>>();
        drop(buffers);
        let second = measure(&device, &programs).unwrap();
        let (GraphCost::Pooled { graph, launch, granule }, GraphCost::Pooled { graph: again, launch: launched, .. }) = (first, second) else {
            assert!(matches!(first, GraphCost::CudaObserved { .. }) || matches!(second, GraphCost::CudaObserved { .. }));
            eprintln!("driver pool not resolved to slopes: {first:?} then {second:?}");
            return;
        };
        let close = |a: u64, b: u64| a.abs_diff(b) as f64 <= a.max(b) as f64 / SPAN as f64 + granule as f64 / SPAN as f64;
        assert!(close(graph, again) && close(launch, launched), "{first:?} then {graph}/{launch} vs {again}/{launched}");
    }

    /// Graphs unlike the calibration's, as a class's are: many graphs of
    /// chains of a length the calibration measures none of. What instantiating them
    /// takes, in a fresh process, is what the measured cost prices their
    /// census at, to within a granule and a [`SPAN`]th (on a device; none
    /// skips). Run alone, before any other graph of the process.
    #[test]
    fn the_measured_cost_prices_a_class_of_graphs() {
        const GRAPHS: u64 = 64;
        const NODES: u64 = 256;
        let Some((_exclusive, opened)) = crate::test_device() else {
            return;
        };
        let record = seismic_lang::registry::TestDevice::opened(seismic_lang::registry::BackendName::Cuda);
        let programs = crate::test_ptx_programs(&opened);
        let device = opened.service;
        let context = device.context();
        let (source, entry) = KERNEL;
        let (_module, functions) = driver::load_module(context, source.as_bytes(), &[entry]).unwrap();
        let function = functions[0];
        let mut word = [0u8; 8];
        let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
        let launch = node(function, &mut parameters);
        let mut census = GraphCensus::default();
        let mut graphs = Vec::new();
        for _ in 0..GRAPHS {
            let mut graph = driver::Graph::new(context).unwrap();
            let mut launches = GraphCensus::default();
            for index in 0..NODES as usize {
                let after: &[usize] = if index == 0 { &[] } else { &[index - 1] };
                graph.push_kernel(&launch, Edge::Complete, after).unwrap();
                launches = launches.plus(GraphCensus::launch(0)).unwrap();
            }
            census = census.plus(GraphCensus::graph(launches).unwrap()).unwrap();
            graphs.push(graph);
        }
        // Measured before the calibration, whose destroyed graphs' memory
        // the driver would hand these; kept while it measures, so it takes
        // fresh memory too. Read as the calibration reads: the process's own
        // holdings, which no other process's work moves.
        let holdings = Holdings::of(&device).unwrap();
        let before = holdings.read(&device).unwrap();
        let _instantiated = graphs.into_iter().map(|graph| prepared(&device, graph).unwrap()).collect::<Vec<_>>();
        let taken = holdings.read(&device).unwrap() - before;
        if let Some(record) = record {
            record.ran();
        }
        let cost = measure(&device, &programs).unwrap();
        let GraphCost::Pooled { granule, .. } = cost else {
            panic!("CUDA prices graphs pooled: {cost:?}");
        };
        let priced = cost.bytes(census).unwrap().device;
        eprintln!("{cost:?}: {census:?} took {taken} bytes, priced at {priced}");
        assert!(
            priced.abs_diff(taken) <= granule + taken / SPAN,
            "{census:?} took {taken} bytes; {cost:?} prices it at {priced}"
        );
    }

    /// Where instantiated graphs' device memory goes, step by step, in a
    /// fresh process with nothing destroyed: per one-node graph, per node
    /// by its parameter bytes, and what a first launch adds. Run alone (`--ignored graph_memory_probe`).
    #[test]
    #[ignore = "a measurement of the driver's graph memory"]
    fn graph_memory_probe() {
        let Some((_exclusive, opened)) = crate::test_device() else {
            return;
        };
        let device = opened.service;
        let context = device.context();
        let load = |parameters: u64| {
            let source = format!(
                ".version 7.1\n.target sm_80\n.address_size 64\n\
                 .visible .entry seismic_graph(.param .align 8 .b8 seismic_words[{parameters}])\n{{\n\tret;\n}}\n\0"
            );
            let (module, functions) = driver::load_module(context, source.as_bytes(), &["seismic_graph"]).unwrap();
            (module, functions[0])
        };
        let (_small_module, small) = load(8);
        let (_medium_module, medium) = load(1040);
        let (_large_module, large) = load(4096);
        let mut word = vec![0u8; 8];
        let mut medium_words = vec![0u8; 1040];
        let mut words = vec![0u8; 4096];
        let mut small_parameters = [word.as_mut_ptr().cast::<c_void>()];
        let mut medium_parameters = [medium_words.as_mut_ptr().cast::<c_void>()];
        let mut large_parameters = [words.as_mut_ptr().cast::<c_void>()];
        let small = node(small, &mut small_parameters);
        let medium = node(medium, &mut medium_parameters);
        let large = node(large, &mut large_parameters);
        let chain = |launch: &KernelNodeParams, count: u64| chain(context, launch, count).unwrap();
        let free = || device.memory_info().unwrap().free_bytes as i64;
        let start = free();
        let mut kept = Vec::new();
        let step = |what: &str, graphs: Vec<driver::Graph>, kept: &mut Vec<driver::GraphExec>| {
            let before = free();
            for graph in graphs {
                kept.push(graph.instantiate().unwrap());
            }
            let taken = before - free();
            eprintln!("probe {what}: {taken} bytes ({:.3} MiB)", taken as f64 / 1048576.0);
        };
        step("a chain of 4096 small nodes", vec![chain(&small, 4096)], &mut kept);
        step("a chain of 4096 1040-byte nodes", vec![chain(&medium, 4096)], &mut kept);
        step("a chain of 4096 4096-byte nodes", vec![chain(&large, 4096)], &mut kept);
        step("512 one-node graphs", (0..512).map(|_| chain(&small, 1)).collect(), &mut kept);
        step("64 chains of 64 small nodes", (0..64).map(|_| chain(&small, 64)).collect(), &mut kept);
        let stream = device.stream();
        for (what, graph) in [("512 small", chain(&small, 512)), ("4096 small", chain(&small, 4096))] {
            let exec = graph.instantiate().unwrap();
            let before = free();
            exec.launch(stream).unwrap();
            stream.synchronize().unwrap();
            eprintln!("probe first launch of {what}: {} bytes", before - free());
            kept.push(exec);
        }
        let before = free();
        kept.truncate(1);
        eprintln!("probe destroying all but one returned {} bytes", free() - before);
        step("512 one-node graphs after", (0..512).map(|_| chain(&small, 1)).collect(), &mut kept);
        eprintln!("probe total held: {} bytes", start - free());
    }

    /// What an instantiated graph's parameters may change without a new
    /// instantiation, as shape-shared graphs need (one graph per layout,
    /// every class, place and encoding a parameter): a kernel node's
    /// function, grid and block dimensions and arguments
    /// (`cuGraphExecKernelNodeSetParams`), and whether it runs at all
    /// (`cuGraphNodeSetEnabled`); whether either waits for queued work; and
    /// what a disabled node costs a launch. Run alone
    /// (`--ignored graph_parameters_probe --nocapture`).
    #[test]
    #[ignore = "a probe of the driver's graph parameter updates"]
    fn graph_parameters_probe() {
        let Some((_exclusive, opened)) = crate::test_device() else {
            return;
        };
        let device = opened.service;
        let context = device.context();
        let stream = device.stream();
        // `fill` writes `value` at each thread's index; `twice` writes twice
        // `value`, from a module of its own; `spin` runs for `cycles`.
        let source = |name: &str, scale: u32| {
            format!(
                ".version 7.1\n.target sm_80\n.address_size 64\n\
                 .visible .entry {name}(.param .u64 out, .param .u32 value)\n{{\n\
                 \t.reg .u64 %a, %o;\n\t.reg .u32 %v, %t, %b, %d, %i;\n\
                 \tld.param.u64 %a, [out];\n\tld.param.u32 %v, [value];\n\tmul.lo.u32 %v, %v, {scale};\n\
                 \tmov.u32 %t, %tid.x;\n\tmov.u32 %b, %ctaid.x;\n\tmov.u32 %d, %ntid.x;\n\
                 \tmad.lo.u32 %i, %b, %d, %t;\n\tmul.wide.u32 %o, %i, 4;\n\tadd.u64 %a, %a, %o;\n\
                 \tst.global.u32 [%a], %v;\n\tret;\n}}\n\0"
            )
        };
        let (_fill_module, fill_fns) = driver::load_module(context, source("fill", 1).as_bytes(), &["fill"]).unwrap();
        let fill = fill_fns[0];
        let (_twice_module, twice_fns) = driver::load_module(context, source("twice", 2).as_bytes(), &["twice"]).unwrap();
        let twice = twice_fns[0];
        let spin_source = ".version 7.1\n.target sm_80\n.address_size 64\n\
             .visible .entry spin(.param .u64 cycles)\n{\n\t.reg .u64 %s, %n, %c;\n\t.reg .pred %p;\n\
             \tld.param.u64 %n, [cycles];\n\tmov.u64 %s, %clock64;\nLOOP:\n\tmov.u64 %c, %clock64;\n\
             \tsub.u64 %c, %c, %s;\n\tsetp.lt.u64 %p, %c, %n;\n\t@%p bra LOOP;\n\tret;\n}\n\0";
        let (_spin_module, spin_fns) = driver::load_module(context, spin_source.as_bytes(), &["spin"]).unwrap();
        let spin = spin_fns[0];
        const ELEMENTS: usize = 1024;
        let out = driver::HostMapped::new(context, &device.stores().host.own(), ELEMENTS * 4).unwrap();
        out.write_at(0, &[0u8; ELEMENTS * 4]);
        let read = || {
            let mut bytes = vec![0u8; ELEMENTS * 4];
            out.read_at(0, &mut bytes);
            bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect::<Vec<_>>()
        };
        // The driver copies the values the parameters point to at each
        // update, so they are changed in place between updates.
        let (address, value) = (std::cell::Cell::new(out.device), std::cell::Cell::new(7u32));
        let mut parameters = [address.as_ptr().cast::<c_void>(), value.as_ptr().cast::<c_void>()];
        let params = |function, grid: u32, block: u32, parameters: &mut [*mut c_void; 2]| KernelNodeParams {
            function,
            grid: [grid, 1, 1],
            block: [block, 1, 1],
            shared_bytes: 0,
            parameters: parameters.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kernel: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
        };
        // A graph of one `fill` node over 1 block of 32 threads.
        let mut graph = driver::Graph::new(context).unwrap();
        graph.push_kernel(&params(fill, 1, 32, &mut parameters), Edge::Complete, &[]).unwrap();
        let exec = graph.instantiate().unwrap();
        exec.launch(stream).unwrap();
        stream.synchronize().unwrap();
        assert_eq!(read()[..33], [[7; 32].as_slice(), &[0]].concat(), "the recorded node");

        // 1. Another function, grid and block, and argument.
        value.set(5);
        let changed = exec.set_kernel(graph.node(0), &params(twice, 4, 64, &mut parameters));
        eprintln!("probe set another function, grid 4, block 64: {changed:?}");
        if changed.is_ok() {
            exec.launch(stream).unwrap();
            stream.synchronize().unwrap();
            let read = read();
            eprintln!("probe after: first {:?}, at 255 {}, at 256 {}", &read[..2], read[255], read[256]);
            assert!(read[..256].iter().all(|&word| word == 10), "the updated function, grid and block ran");
        }
        // The same function, other dims only.
        out.write_at(0, &[0u8; ELEMENTS * 4]);
        value.set(3);
        let dims = exec.set_kernel(graph.node(0), &params(fill, 8, 128, &mut parameters));
        exec.launch(stream).unwrap();
        stream.synchronize().unwrap();
        eprintln!("probe set grid 8, block 128 on the same function: {dims:?}, all 1024 written: {}", read().iter().all(|&word| word == 3));

        // 2. Disabled: the node does nothing.
        out.write_at(0, &[0u8; ELEMENTS * 4]);
        exec.set_enabled(graph.node(0), false).unwrap();
        exec.launch(stream).unwrap();
        stream.synchronize().unwrap();
        assert!(read().iter().all(|&word| word == 0), "a disabled node writes nothing");
        exec.set_enabled(graph.node(0), true).unwrap();
        exec.launch(stream).unwrap();
        stream.synchronize().unwrap();
        assert!(read().iter().all(|&word| word == 3), "enabled again, it runs");

        // 3. Neither update waits for queued work: each is timed on the host
        // while a ~0.5 s kernel runs ahead of it on the stream.
        let mut cycles = 1_000_000_000u64;
        let mut spin_parameters = [(&mut cycles as *mut u64).cast::<c_void>()];
        let spin_node = KernelNodeParams {
            function: spin,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_bytes: 0,
            parameters: spin_parameters.as_mut_ptr(),
            extra: std::ptr::null_mut(),
            kernel: std::ptr::null_mut(),
            context: std::ptr::null_mut(),
        };
        let mut spinning = driver::Graph::new(context).unwrap();
        spinning.push_kernel(&spin_node, Edge::Complete, &[]).unwrap();
        let spinning = spinning.instantiate().unwrap();
        let start = std::time::Instant::now();
        spinning.launch(stream).unwrap();
        let queued = start.elapsed();
        value.set(9);
        let update = std::time::Instant::now();
        exec.set_kernel(graph.node(0), &params(fill, 8, 128, &mut parameters)).unwrap();
        let set = update.elapsed();
        let toggle = std::time::Instant::now();
        exec.set_enabled(graph.node(0), false).unwrap();
        exec.set_enabled(graph.node(0), true).unwrap();
        let toggled = toggle.elapsed();
        exec.launch(stream).unwrap();
        let before_sync = start.elapsed();
        stream.synchronize().unwrap();
        let spun = start.elapsed();
        eprintln!(
            "probe behind a spinning kernel: queued {queued:?}; set params {set:?}; two toggles {toggled:?}; \
             launched by {before_sync:?}; spin ended {spun:?}"
        );
        assert!(read().iter().all(|&word| word == 9), "the update behind the spin ran");
        assert!(before_sync * 4 < spun, "an update or toggle waited for the queued kernel");

        // What a disabled node costs: a chain of 256 `fill` nodes launched
        // 200 times all enabled, all disabled, and a one-node graph.
        let mut fills = |count: usize| {
            let mut chain = driver::Graph::new(context).unwrap();
            for index in 0..count {
                let after: &[usize] = if index == 0 { &[] } else { &[index - 1] };
                chain.push_kernel(&params(fill, 1, 32, &mut parameters), Edge::Complete, after).unwrap();
            }
            chain
        };
        let timed = |exec: &driver::GraphExec| {
            exec.launch(stream).unwrap();
            stream.synchronize().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..200 {
                exec.launch(stream).unwrap();
            }
            stream.synchronize().unwrap();
            start.elapsed() / 200
        };
        let long = fills(256);
        let long_exec = long.instantiate().unwrap();
        let enabled = timed(&long_exec);
        for node in 0..256 {
            long_exec.set_enabled(long.node(node), false).unwrap();
        }
        let disabled = timed(&long_exec);
        let one = fills(1);
        let one_exec = one.instantiate().unwrap();
        let single = timed(&one_exec);
        eprintln!(
            "probe launch of 256 nodes: enabled {enabled:?}, disabled {disabled:?}; one node {single:?}; \
             a disabled node {:?}",
            disabled.saturating_sub(single) / 255
        );
    }

    /// What a replay's parameter update costs at a decode run's shape: a
    /// chain of 16 nodes, each of 24 pointers and a 512-byte words struct,
    /// launched 400 times alternating two bindings of every pointer (a step
    /// and its lookahead successor on two slots) against the same with no
    /// update, and against two instantiations replayed in turn; host time
    /// per launch, its updates included. Run alone
    /// (`--ignored graph_update_cost_probe --nocapture`).
    #[test]
    #[ignore = "a probe of the driver's graph parameter update cost"]
    fn graph_update_cost_probe() {
        const NODES: usize = 16;
        const POINTERS: usize = 24;
        const WORDS: usize = 512;
        const LAUNCHES: usize = 400;
        let Some((_exclusive, opened)) = crate::test_device() else {
            return;
        };
        let device = opened.service;
        let context = device.context();
        let stream = device.stream();
        let params = (0..POINTERS).map(|index| format!(".param .u64 p{index}")).collect::<Vec<_>>().join(", ");
        let source = format!(
            ".version 7.1\n.target sm_80\n.address_size 64\n\
             .visible .entry decode_node({params}, .param .align 8 .b8 words[{WORDS}])\n{{\n\tret;\n}}\n\0"
        );
        let (_module, functions) = driver::load_module(context, source.as_bytes(), &["decode_node"]).unwrap();
        let function = functions[0];
        let bindings = [0x7000_0000_0000u64, 0x7100_0000_0000u64];
        let pointers = (0..2).map(|_| std::cell::RefCell::new(vec![0u64; POINTERS])).collect::<Vec<_>>();
        let words = std::cell::RefCell::new(vec![0u8; WORDS]);
        for (binding, pointers) in bindings.iter().zip(&pointers) {
            for (index, pointer) in pointers.borrow_mut().iter_mut().enumerate() {
                *pointer = binding + 256 * index as u64;
            }
        }
        let node_params = |binding: usize, parameters: &mut Vec<*mut c_void>| {
            parameters.clear();
            let mut pointers = pointers[binding].borrow_mut();
            parameters.extend(pointers.iter_mut().map(|pointer| (pointer as *mut u64).cast::<c_void>()));
            parameters.push(words.borrow_mut().as_mut_ptr().cast());
            KernelNodeParams {
                function,
                grid: [1, 1, 1],
                block: [32, 1, 1],
                shared_bytes: 0,
                parameters: parameters.as_mut_ptr(),
                extra: std::ptr::null_mut(),
                kernel: std::ptr::null_mut(),
                context: std::ptr::null_mut(),
            }
        };
        let mut parameters = Vec::new();
        let graph_of = |binding: usize, parameters: &mut Vec<*mut c_void>| {
            let mut graph = driver::Graph::new(context).unwrap();
            for index in 0..NODES {
                let after: &[usize] = if index == 0 { &[] } else { &[index - 1] };
                graph.push_kernel(&node_params(binding, parameters), Edge::Complete, after).unwrap();
            }
            let exec = graph.instantiate().unwrap();
            exec.upload(stream).unwrap();
            (graph, exec)
        };
        let (graph, exec) = graph_of(0, &mut parameters);
        let (_other_graph, other) = graph_of(1, &mut parameters);
        let timed = |each: &mut dyn FnMut(usize)| {
            each(0);
            stream.synchronize().unwrap();
            let start = std::time::Instant::now();
            for launch in 0..LAUNCHES {
                each(launch);
            }
            let host = start.elapsed() / LAUNCHES as u32;
            stream.synchronize().unwrap();
            (host, start.elapsed() / LAUNCHES as u32)
        };
        let unchanged = timed(&mut |_| exec.launch(stream).unwrap());
        let mut set = std::time::Duration::ZERO;
        let updated = timed(&mut |launch| {
            let start = std::time::Instant::now();
            for node in 0..NODES {
                exec.set_kernel(graph.node(node), &node_params(launch % 2, &mut parameters)).unwrap();
            }
            set += start.elapsed();
            exec.launch(stream).unwrap();
        });
        let instances = timed(&mut |launch| [&exec, &other][launch % 2].launch(stream).unwrap());
        eprintln!(
            "probe {NODES} nodes of {POINTERS} pointers and {WORDS} bytes: launch unchanged {:?} host, {:?} with the device; \
             every node updated then launched {:?} host ({:?} of it setting, {:?} a node), {:?} with the device; \
             two instances in turn {:?} host, {:?} with the device",
            unchanged.0, unchanged.1, updated.0, set / (LAUNCHES as u32 + 1), set / ((LAUNCHES as u32 + 1) * NODES as u32), updated.1,
            instances.0, instances.1
        );
    }

    /// CUDA retains destroyed graph memory for subsequent graphs until the
    /// context is released: dropping a graph lowers only the live census so
    /// later graphs reuse the retained pool without double-charging, while the
    /// charged high-water mark never shrinks.
    #[test]
    fn graph_pool_high_water_mark_never_shrinks_on_drop() {
        let cost = GraphCost::Pooled { graph: 128 << 10, launch: 8 << 10, granule: 2 << 20 };
        let graph_with = |launches: u64| {
            let mut acc = GraphCensus::default();
            for _ in 0..launches {
                acc = acc.plus(GraphCensus::launch(0)).unwrap();
            }
            GraphCensus::graph(acc).unwrap()
        };

        let mut pool = GraphPoolState { cost: Some(cost), ..Default::default() };
        let small = graph_with(10); // 128 KiB + 80 KiB -> 2 MiB granule
        let medium = graph_with(300); // 128 KiB + 2.4 MiB -> 4 MiB granule

        // First graph raises peak to 2 MiB.
        assert_eq!(pool.instantiated(small).unwrap(), Some(2 << 20));
        assert_eq!(pool.peak_bytes, 2 << 20);

        // Second graph raises live total to ~2.7 MiB -> 4 MiB peak.
        assert_eq!(pool.instantiated(medium).unwrap(), Some(4 << 20));
        assert_eq!(pool.peak_bytes, 4 << 20);

        // Dropping both lowers live census to 0, but peak stays at 4 MiB.
        pool.dropped(medium);
        pool.dropped(small);
        assert_eq!(pool.live, GraphCensus::default());
        assert_eq!(pool.peak_bytes, 4 << 20);

        // Re-instantiating within the retained 4 MiB pool incurs no new charge.
        assert_eq!(pool.instantiated(small).unwrap(), None);
        assert_eq!(pool.instantiated(medium).unwrap(), None);
        assert_eq!(pool.peak_bytes, 4 << 20);

        // Exceeding 4 MiB grows peak only to the new granule (6 MiB).
        assert_eq!(pool.instantiated(medium).unwrap(), Some(6 << 20));
        assert_eq!(pool.peak_bytes, 6 << 20);
    }

    #[test]
    fn graph_pool_requires_a_measurement_and_preserves_worker_pricing() {
        let mut pool = GraphPoolState::default();
        let census = GraphCensus { graphs: 484, launches: 6_246, ..Default::default() };
        assert!(pool.instantiated(census).is_err());
        assert_eq!(pool.live, GraphCensus::default());
        assert_eq!(pool.peak_bytes, 0);
        let measured = GraphCost::Pooled { graph: 98_687, launch: 8_352, granule: 2 << 20 };
        pool.cost = Some(measured);
        let price = measured.bytes(census).unwrap().device;
        assert_eq!(pool.instantiated(census).unwrap(), Some(price));
        assert_eq!(pool.peak_bytes, price);

        let mut calibrated = GraphPoolState { cost: Some(measured), ..Default::default() };
        assert_eq!(calibrated.grow_to(price), Some(price));
        assert_eq!(calibrated.live, GraphCensus::default());
        assert_eq!(calibrated.instantiated(census).unwrap(), None);
        calibrated.dropped(census);
        assert_eq!(calibrated.peak_bytes, price);
    }

    #[test]
    fn graph_support_probe_classifies_not_supported_and_caches_permanent_outcomes() {
        let not_supported = driver::DriverError {
            operation: "kernel graph node",
            code: CUDA_ERROR_NOT_SUPPORTED,
            description: "operation not supported".into(),
        };
        assert_eq!(
            classify_driver_error(not_supported.clone()),
            GraphSupportError::Unsupported(not_supported.clone())
        );

        let busy_ordinal = u32::MAX - 101;
        let mut calls = 0u32;
        assert!(matches!(
            probe_graph_support_cached(busy_ordinal, |_| {
                calls += 1;
                Err(GraphSupportError::Busy("busy".into()))
            }),
            Err(GraphSupportError::Busy(_))
        ));
        // Transient Busy must NOT be cached so the next discovery retries.
        assert_eq!(
            probe_graph_support_cached(busy_ordinal, |_| {
                calls += 1;
                Ok(())
            }),
            Ok(())
        );
        // Permanent Ok IS cached so subsequent discovery refreshes do not re-probe.
        assert_eq!(
            probe_graph_support_cached(busy_ordinal, |_| {
                calls += 1;
                panic!("cached Ok outcome must not re-run probe")
            }),
            Ok(())
        );
        assert_eq!(calls, 2);

        // Permanent Unsupported (e.g. ZLUDA error 801) IS cached.
        let zluda_ordinal = u32::MAX - 102;
        let mut zluda_calls = 0u32;
        assert_eq!(
            probe_graph_support_cached(zluda_ordinal, |_| {
                zluda_calls += 1;
                Err(GraphSupportError::Unsupported(not_supported.clone()))
            }),
            Err(GraphSupportError::Unsupported(not_supported.clone()))
        );
        assert_eq!(
            probe_graph_support_cached(zluda_ordinal, |_| {
                zluda_calls += 1;
                panic!("cached Unsupported outcome must not re-run probe")
            }),
            Err(GraphSupportError::Unsupported(not_supported))
        );
        assert_eq!(zluda_calls, 1);
    }

    #[test]
    fn graph_support_probe_targets_baseline_sm80_and_preserves_jit_log() {
        assert!(
            KERNEL.0.starts_with(".version 7.1\n.target sm_80\n.address_size 64\n"),
            "graph probe kernel must target sm_80 (PTX 7.1), got:\n{}",
            KERNEL.0
        );
        let jit_error = driver::JitError::Toolchain {
            error: driver::DriverError {
                operation: "native image loading",
                code: 218,
                description: "a PTX JIT compilation failed".into(),
            },
            log: "  ptxas fatal : Unsupported target  \n".into(),
        };
        assert_eq!(
            classify_jit_error(jit_error),
            GraphSupportError::ProbeFailed(
                "CUDA native image loading: a PTX JIT compilation failed (218): ptxas fatal : Unsupported target".into()
            )
        );
        let busy_jit = driver::JitError::Toolchain {
            error: driver::DriverError {
                operation: "native image loading",
                code: 2,
                description: "out of memory".into(),
            },
            log: "transient".into(),
        };
        assert!(matches!(classify_jit_error(busy_jit), GraphSupportError::Busy(_)));
    }

    /// On a live CUDA device, the graph-support probe completes cleanly end to
    /// end (module load, graph create, kernel node, instantiate, set_kernel,
    /// set_enabled, upload, launch, synchronize).
    #[test]
    fn live_cuda_device_passes_graph_support_probe() {
        let Some((_exclusive, opened)) = crate::test_device() else {
            return;
        };
        let ordinal = opened.service.ordinal();
        probe_graph_support_live(ordinal).expect("healthy CUDA device must pass graph probe");
        probe_graph_support(ordinal).expect("cached CUDA graph probe must succeed");
    }
}
