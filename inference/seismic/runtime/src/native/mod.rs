//! The explicitly selected direct-native route
//! (`docs/seismic/language/functions-and-capabilities.md`).
//!
//! A checked entry's authored implementation for the opened device's backend
//! is formed under one [`NativeSpecialization`] and executed without a
//! compiler plan. Metal, CUDA and Vulkan sources receive the generated
//! prefix of [`abi`]; CPU implementations are Rust compiled into the binary
//! and reached through [`cpu`].
//!
//! Submission is asynchronous. Launches of one submission share one command
//! buffer of concurrent encoders, each beginning where [`hazard`] finds a
//! dependency (Metal), one stream (CUDA), one command buffer on the device's
//! queue (Vulkan) or the worker pool (CPU); the device queue orders
//! submissions, and allocation fences order host access after them.

pub(crate) mod abi;
mod admission;
mod batch;
mod budget;
mod comparison;
#[cfg(feature = "coverage")]
pub mod coverage;
pub(crate) use batch::{NativeTensorBatch, NativeTensorBatchCompletion};

/// The engine's kernel sources, for the tests that check them: the tree
/// beside this crate's directory, as cargo names it to the running test.
#[cfg(test)]
pub(crate) fn engine_kernels() -> std::path::PathBuf {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    std::path::Path::new(&manifest).join("../../engine/kernels/kernels")
}

#[cfg(test)]
mod bundle_identity_tests;
#[cfg(test)]
pub(crate) mod test_support;
pub mod cpu;
mod cuda;
pub mod dimension;
pub mod graph;
mod graph_replays;
pub(crate) mod moves;
// The order a submission's launches need: Metal encodes them concurrently
// by level, and CUDA records their exact buffer-hazard DAG.
pub(crate) mod hazard;
#[cfg(test)]
mod handoff_tests;
mod observation;
pub mod plan;
pub(crate) mod point;
pub mod replay;
pub mod sampling;
pub mod search;
pub mod survey;
pub mod spans;
pub mod timeline;
mod timing;
pub mod trace;
pub mod transfer;
pub mod tune;
mod validation;
#[cfg(not(target_os = "macos"))]
pub(crate) mod vulkan;

use crate::api::device::DeviceInner;
use crate::api::kernel::{DecodedResults, DecodedValue, EncodedArgs, EncodedOutputs, PrepareError};
use crate::api::tensor::Records;
use crate::api::tensor::{exclusive_pairs, Reaching, TensorInner};
use crate::api::{CallError, OutputError};
use crate::artifacts::ArtifactKey;
use crate::backends::{CpuOpened, CudaOpened, OpenedKind};
use crate::completion::{Committed, DeviceCompletion, IssuedFailure};
pub(crate) use crate::completion::RouteSubmission;
use crate::backends::cpu_buffer;
#[cfg(target_os = "macos")]
use crate::backends::metal_buffer;
use crate::storage::{collect_native_access, write_zeros, Allocation};
pub(crate) use crate::formation::FormationClass;
use crate::formation::{Keyed, ProgramFormer};
use seismic_native_target::Compile;
pub use budget::{Footprint, Linear, Observed, Quote};
pub use graph_replays::GraphReplays;
pub use point::{GraphPending, GraphPoint, GraphTiming, KernelPoint, Point, PointPending};
pub use seismic_native_target::{LaunchProgram, ProgramStatistic, StatisticValue};
pub use spans::NativeSpans;
use seismic_native_target::errors::{ExecutionError, InvocationError, PreparationError};
use seismic_native_target::graph_cost::{GraphCensus, LaunchGraphs};
use seismic_native_target::invocation::{
    validate_invocation, ArgumentValue, DeviceIdentity, InvocationContract,
};
use seismic_lang::checked::{
    CheckedModule, NativeCondition, NativeImplementation, NativeNatExpr, NativeSpecialization,
    NativeSpecializationError, OnDevice,
};
use seismic_lang::entry::{
    CallSchema, CheckedProgramSubject, ElementBindings, LogicalEntry, ParameterKind, ResultClass,
    ResultKind,
};
use seismic_lang::expr::compiled::{CompiledNat, InvocationValues};
use seismic_lang::expr::{SymbolId, SymbolValue};
use seismic_lang::ids::{EntryId, RepresentationId};
use seismic_lang::registry::BackendName;
use seismic_native_target::{ProgramEntry, ProgramSource, Toolchain};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

pub use cpu::{CpuInvocation, CpuKernelFn, CpuLaunchVariants, CpuNativeKernels, CpuVariant};

#[cfg(target_os = "macos")]
use crate::backends::MetalOpened;

#[derive(Clone)]
pub(crate) enum NativeResult {
    Tensor {
        representation: RepresentationId,
        axes: Vec<CompiledNat>,
    },
    Scalar(seismic_lang::types::DType),
    Index,
    Range,
}

impl NativeResult {
    fn class(&self) -> ResultClass {
        match self {
            Self::Tensor { .. } => ResultClass::Tensor,
            Self::Scalar(_) => ResultClass::Scalar,
            Self::Index => ResultClass::Index,
            Self::Range => ResultClass::Range,
        }
    }
}

#[derive(Clone)]
pub(crate) struct NativeTensorSpec {
    pub(crate) representation: RepresentationId,
    pub(crate) extents: Vec<u64>,
    pub(crate) strides: Vec<u64>,
    pub(crate) byte_len: u64,
}

/// Evaluated geometry of one launch of one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaunchGeometry {
    /// The groups on each axis; of a launch with `grid`, the most it reads
    /// (on CUDA, the blocks of its grid-stride loop).
    pub(crate) groups: [u64; 3],
    /// The ABI buffer holding the grid the launch dispatches, written by an
    /// earlier launch (`NativeLaunch::grid`).
    pub(crate) grid: Option<usize>,
    /// The ABI buffer holding a resident launch's barrier
    /// (`NativeLaunch::resident`), whose give-up word the host reads once
    /// the work completes ([`NativeSubmission::wait`]).
    pub(crate) barrier: Option<usize>,
    pub(crate) threads: [u64; 3],
    pub(crate) shared_bytes: u64,
}

impl LaunchGeometry {
    /// Whether the grid is empty: the launch does no device work. A grid
    /// read at dispatch is empty when its bound is.
    pub(crate) fn is_empty(&self) -> bool {
        self.groups.contains(&0) || self.threads.contains(&0)
    }
}

/// The launches of one call.
pub(crate) struct CallLaunches {
    /// Geometry by declaration ordinal; `None` for a launch whose `when`
    /// condition does not hold (not encoded).
    pub(crate) geometry: Vec<Option<LaunchGeometry>>,
    /// How often the implementation's repeat block is dispatched; 1 without
    /// one.
    pub(crate) rounds: u64,
}

/// Alignment of the base of every buffer the route places: standalone
/// scratch, and every graph result, local, host-written input, export and
/// scratch buffer, on every device the launch contract's
/// (`seismic_native_cpu::tensor::BUFFER_ALIGNMENT`). Device allocations are
/// at least this aligned, so kernels may rely on it for vector access to any
/// placed buffer, as they do for a standalone call's.
pub(crate) const BUFFER_ALIGNMENT: u64 = seismic_native_cpu::tensor::BUFFER_ALIGNMENT as u64;

/// Minimum host-only schedule cache capacity on Metal while any graph hold is
/// live: prevents thrashing when alternating across draft/target/prefill or
/// multiple active KV slab layouts while keeping host memory strictly bounded.
#[cfg(target_os = "macos")]
const METAL_SCHEDULE_CAPACITY: u64 = 64;

#[cfg(target_os = "macos")]
fn metal_schedule_budget(budget: GraphCensus) -> GraphCensus {
    if budget.graphs == 0 {
        GraphCensus::default()
    } else {
        GraphCensus { graphs: budget.graphs.max(METAL_SCHEDULE_CAPACITY), ..budget }
    }
}

/// Per-device state of native submission, on every native queue.
#[derive(Default)]
pub(crate) struct NativeState {
    /// Held from encoding a submission to recording its allocation fences.
    order: Mutex<()>,
    /// CUDA graphs of sealed-plan submissions (CUDA devices only).
    cuda_replays: cuda::CudaReplays,
    /// Recorded Vulkan graphs of sealed-plan submissions (Vulkan devices
    /// only).
    #[cfg(not(target_os = "macos"))]
    vulkan_replays: vulkan::VulkanReplays,
    /// Side-queue transfer queue for `submit_fill_copies` on Vulkan devices
    /// with `side_family`.
    #[cfg(not(target_os = "macos"))]
    vulkan_fill_queue: Mutex<Option<Arc<vulkan::VulkanFillQueue>>>,
    /// Schedules of sealed-plan submissions (Metal devices only).
    #[cfg(target_os = "macos")]
    metal_schedules: graph_replays::Replays<hazard::Schedule>,
    /// Reusable scratch for Metal schedule key hashing (zero per-step allocs).
    #[cfg(target_os = "macos")]
    metal_placement: Mutex<hazard::PlacementScratch>,
    /// What the graphs the device keeps may be made of.
    graph_budget: Mutex<GraphBudget>,
    /// Whole-step `DirectGraph` replay vs direct-fallback submission counts.
    whole_step_replayed: std::sync::atomic::AtomicU64,
    whole_step_direct_fallback: std::sync::atomic::AtomicU64,
    /// Permanent 256-byte zeroed device allocation reused by CUDA layout graph
    /// recording (`over_placeholders`), allocated and accounted once to the
    /// device's own entry so newly instantiated graphs never reference an
    /// immediately freed placeholder address. Holds no `DeviceInner` reference
    /// (zero ownership cycle).
    recording_placeholder: Mutex<Option<Arc<Allocation>>>,
}

/// The device's graph budget: the sum of every live [`GraphHold`]'s census
/// and how many are live. What the census holds on the device is charged by
/// its backend as the driver takes it, never predicted here.
#[derive(Default)]
struct GraphBudget {
    /// Ordinary replay-cache graph budget shared by `cuda_replays` /
    /// `vulkan_replays` / `metal_schedules`.
    census: GraphCensus,
    /// Private whole-step graph holds excluded from ordinary replay budget so
    /// `ordinary + private` can never overspend total admitted device budget.
    private_census: GraphCensus,
    holds: usize,
}

impl GraphBudget {
    fn total_census(&self) -> GraphCensus {
        self.census
            .plus(self.private_census)
            .expect("a device's combined graph budget fits u64")
    }

    /// The budget's census becoming `(census, private_census)`: the bytes of
    /// what the device's graphs cost (`DeviceInner::graph_cost`) the change
    /// gives up, none for a growth.
    fn charge(
        &mut self,
        device: &DeviceInner,
        census: GraphCensus,
        private_census: GraphCensus,
    ) -> Result<u64, ExecutionError> {
        let cost = |census| {
            let bytes = device.graph_cost.bytes(census).expect("a device's graph budget's memory fits u64");
            bytes.device + bytes.upload
        };
        let total = census
            .plus(private_census)
            .expect("a device's combined graph budget fits u64");
        let before = cost(self.total_census());
        self.census = census;
        self.private_census = private_census;
        Ok(before.saturating_sub(cost(total)))
    }
}

impl NativeState {
    /// What the device's graphs cost its submissions so far: graphs
    /// recorded (a submission during which one was paid its recording, not
    /// only its launches) and replays that updated their graph's parameters.
    /// A Metal schedule is host data no device holds, derived without a
    /// recording, and is not counted.
    pub(crate) fn graph_replays(&self) -> graph_replays::GraphReplays {
        let counts = self.cuda_replays.counts();
        #[cfg(not(target_os = "macos"))]
        let counts = counts.plus(self.vulkan_replays.counts());
        counts
    }

    /// Return the device's permanent recording placeholder allocation,
    /// allocating and accounting it once on first use.
    pub(super) fn recording_placeholder(
        &self,
        device: &Arc<DeviceInner>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let mut slot = self
            .recording_placeholder
            .lock()
            .expect("recording placeholder lock is never poisoned");
        if let Some(existing) = &*slot {
            return Ok(existing.clone());
        }
        let allocated = crate::memory::Charges::recording(device)
            .allocate_zeroed(BUFFER_ALIGNMENT, BUFFER_ALIGNMENT)?;
        *slot = Some(allocated.clone());
        Ok(allocated)
    }

    /// Cumulative host wall time (seconds) spent recording/instantiating graphs.
    pub(crate) fn graph_record_seconds(&self) -> f64 {
        let seconds = self.cuda_replays.record_seconds();
        #[cfg(not(target_os = "macos"))]
        let seconds = seconds + self.vulkan_replays.record_seconds();
        seconds
    }

    /// What the graphs of plan `plan`'s runs cost so far
    /// ([`Self::graph_replays`]).
    pub(crate) fn plan_graph_replays(&self, plan: u64) -> graph_replays::GraphReplays {
        let counts = self.cuda_replays.plan_counts(plan);
        #[cfg(not(target_os = "macos"))]
        let counts = counts.plus(self.vulkan_replays.plan_counts(plan));
        counts
    }

    /// What the graphs the device keeps may be made of: what every live
    /// slot's runs may record.
    pub(crate) fn graph_budget(&self) -> GraphCensus {
        self.graph_budget.lock().expect("graph budget lock is never poisoned").census
    }

    pub(crate) fn record_whole_step_replay(&self) {
        self.whole_step_replayed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn record_whole_step_direct_fallback(&self) {
        self.whole_step_direct_fallback
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// `(replayed, direct_fallback)` counts for whole-step `DirectGraph` submissions.
    pub fn whole_step_counts(&self) -> (u64, u64) {
        (
            self.whole_step_replayed
                .load(std::sync::atomic::Ordering::Relaxed),
            self.whole_step_direct_fallback
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Track a live plan key so its `by_plan` counters are pruned when dropped.
    pub(crate) fn register_plan_key(&self, backend: BackendName, plan: u64) {
        match backend {
            BackendName::Cuda => self.cuda_replays.register_plan(plan),
            #[cfg(not(target_os = "macos"))]
            BackendName::Vulkan => self.vulkan_replays.register_plan(plan),
            _ => {}
        }
    }

    /// Release a live plan key when its plan drops.
    pub(crate) fn unregister_plan_key(&self, backend: BackendName, plan: u64) {
        match backend {
            BackendName::Cuda => self.cuda_replays.unregister_plan(plan),
            #[cfg(not(target_os = "macos"))]
            BackendName::Vulkan => self.vulkan_replays.unregister_plan(plan),
            _ => {}
        }
    }

    /// Release graphs of every kind beyond `budget`, the device's graph
    /// budget as a hold of it shrank ([`graph_replays::Replays::fit_to`]).
    fn fit_graphs(&self, budget: GraphCensus) {
        self.cuda_replays.fit_to(budget);
        #[cfg(not(target_os = "macos"))]
        self.vulkan_replays.fit_to(budget);
        #[cfg(target_os = "macos")]
        self.metal_schedules.fit_to(metal_schedule_budget(budget));
    }

    /// Drop every recorded graph, of every kind, while no hold of the graph
    /// budget is live, checked under each kind's lock.
    fn clear_unheld_graphs(&self) {
        let unheld = || self.graph_budget.lock().expect("graph budget lock is never poisoned").holds == 0;
        self.cuda_replays.clear_unheld(unheld);
        #[cfg(not(target_os = "macos"))]
        self.vulkan_replays.clear_unheld(unheld);
        #[cfg(target_os = "macos")]
        self.metal_schedules.clear_unheld(unheld);
    }
}

/// A share of a device's graph budget: graphs of `census` the device may
/// keep recorded, held until dropped ([`SlotGraphs`]). The device keeps no
/// more graphs than its holds' census bounds.
pub struct GraphHold {
    device: Arc<DeviceInner>,
    census: GraphCensus,
    /// When `true`, this hold is a private whole-step allowance excluded from
    /// the device's ordinary replay-cache budget (`GraphBudget::census`).
    private: bool,
    /// Portion of `self.census` currently debited by live compiled whole-step
    /// descriptors (and any permanently quarantined whole-step descriptors).
    debited: Mutex<GraphCensus>,
}

/// RAII debit against a private [`GraphHold`], ensuring multiple live
/// [`graph::CompiledWholeStep`] descriptors cannot concurrently over-borrow the
/// same hold's census. Dropping credits the hold back; `std::mem::forget` on
/// quarantine keeps the debit permanently held.
pub(crate) struct WholeStepGraphReservation {
    hold: Arc<GraphHold>,
    census: GraphCensus,
}

impl Drop for WholeStepGraphReservation {
    fn drop(&mut self) {
        let mut debited = self
            .hold
            .debited
            .lock()
            .expect("whole-step graph debit lock is never poisoned");
        *debited = debited
            .minus(self.census)
            .expect("whole-step reservation census is part of hold debit");
    }
}

impl GraphHold {
    /// A hold of `census`, its memory charged to the device's ledger with
    /// the rest of the budget's; refused, holding nothing, where the ledger
    /// has no room for it.
    fn new(device: &Arc<DeviceInner>, census: GraphCensus) -> Result<Self, ExecutionError> {
        let mut budget = device.native.graph_budget.lock().expect("graph budget lock is never poisoned");
        let grown = budget.census.plus(census).expect("a device's graph budget fits u64");
        let private_census = budget.private_census;
        budget.charge(device, grown, private_census)?;
        budget.holds += 1;
        Ok(Self {
            device: device.clone(),
            census,
            private: false,
            debited: Mutex::new(GraphCensus::default()),
        })
    }

    /// Reserve private budget in `device`'s graph ledger for `graphs`
    /// whole-step graphs of `launches_per_graph` launches each (including
    /// embedded external ops), excluded from the device's ordinary replay
    /// budget. Released automatically on `Drop`.
    pub fn whole_step(
        device: &Arc<DeviceInner>,
        launches_per_graph: u64,
        graphs: u64,
    ) -> Result<Self, ExecutionError> {
        let one = GraphCensus::launch(0)
            .times(launches_per_graph)
            .and_then(GraphCensus::graph)
            .ok_or_else(|| {
                ExecutionError::SubmissionFailed("whole-step graph census overflows".into())
            })?;
        let census = one.times(graphs).ok_or_else(|| {
            ExecutionError::SubmissionFailed("whole-step graph census overflows".into())
        })?;
        Self::whole_step_census(device, census)
    }

    /// Reserve an exact private [`GraphCensus`] in `device`'s graph ledger,
    /// excluded from the device's ordinary replay budget. Released on `Drop`.
    pub fn whole_step_census(
        device: &Arc<DeviceInner>,
        census: GraphCensus,
    ) -> Result<Self, ExecutionError> {
        let mut budget = device
            .native
            .graph_budget
            .lock()
            .expect("graph budget lock is never poisoned");
        let ordinary = budget.census;
        let grown_private = budget
            .private_census
            .plus(census)
            .ok_or_else(|| {
                ExecutionError::SubmissionFailed("private graph budget overflows".into())
            })?;
        budget.charge(device, ordinary, grown_private)?;
        Ok(Self {
            device: device.clone(),
            census,
            private: true,
            debited: Mutex::new(GraphCensus::default()),
        })
    }

    /// The private graph census reserved by this hold.
    pub fn census(&self) -> GraphCensus {
        self.census
    }

    /// The portion of [`Self::census`] currently debited by live whole-step
    /// reservations.
    pub fn debited_census(&self) -> GraphCensus {
        *self
            .debited
            .lock()
            .expect("whole-step graph debit lock is never poisoned")
    }

    /// Atomically debit `required` from this hold's private census, returning a
    /// RAII reservation guard that credits back on `Drop`. Returns `None` if
    /// `debited + required` would exceed `self.census`.
    pub(crate) fn try_reserve_whole_step(
        self: &Arc<Self>,
        required: GraphCensus,
    ) -> Option<WholeStepGraphReservation> {
        let mut debited = self
            .debited
            .lock()
            .expect("whole-step graph debit lock is never poisoned");
        let next = debited.plus(required)?;
        if !next.within(self.census) {
            return None;
        }
        *debited = next;
        Some(WholeStepGraphReservation {
            hold: Arc::clone(self),
            census: required,
        })
    }

    /// Whether this hold belongs to `device`.
    pub(crate) fn is_for_device(&self, device: &Arc<DeviceInner>) -> bool {
        Arc::ptr_eq(&self.device, device)
    }
}

impl GraphHold {
    /// Hold `census` instead: a growth reserved whole, or refused with
    /// nothing changed; a shrink releases the graphs beyond the smaller
    /// budget, the least recently replayed first, so the graphs never hold
    /// more than their owners do. The bytes the device is no longer
    /// charged, none for a growth.
    fn resize(&mut self, census: GraphCensus) -> Result<u64, ExecutionError> {
        debug_assert!(!self.private, "private whole-step holds are not resized");
        let shrinks = census.within(self.census);
        let (budget, freed) = {
            let mut budget = self.device.native.graph_budget.lock().expect("graph budget lock is never poisoned");
            let resized = budget
                .census
                .minus(self.census)
                .and_then(|rest| rest.plus(census))
                .expect("a hold's census is part of its device's budget");
            let private_census = budget.private_census;
            let freed = budget.charge(&self.device, resized, private_census)?;
            (budget.census, freed)
        };
        self.census = census;
        if shrinks {
            self.device.native.fit_graphs(budget);
        }
        Ok(freed)
    }

    /// Release the hold as its drop does: the bytes the device is no longer
    /// charged.
    fn release(self) -> u64 {
        let hold = std::mem::ManuallyDrop::new(self);
        // SAFETY: `hold` is never used or dropped again; its fields are read
        // out once, and dropped once `unhold` returns.
        let device = unsafe { std::ptr::read(&hold.device) };
        let debited = unsafe { std::ptr::read(&hold.debited) };
        drop(debited);
        Self::unhold(&device, hold.census, hold.private)
    }

    /// The budget shrinks by `census`, a hold's. Once no hold is live the
    /// device keeps no graph: only a live hold's runs replay one, and each
    /// graph keeps its plans, which hold the device (a device whose last
    /// hold dropped would otherwise never be freed). A submission that
    /// records or fits graphs holds its runs' holds throughout, so this
    /// never runs beneath one. The bytes the device is no longer charged.
    fn unhold(device: &Arc<DeviceInner>, census: GraphCensus, private: bool) -> u64 {
        if private {
            let mut budget = device
                .native
                .graph_budget
                .lock()
                .expect("graph budget lock is never poisoned");
            let ordinary = budget.census;
            let shrunk_private = budget
                .private_census
                .minus(census)
                .expect("a private hold's census is part of its device's private budget");
            return budget
                .charge(device, ordinary, shrunk_private)
                .expect("a smaller census reserves nothing, so its charge is never refused");
        }
        let (unheld, shrunk, freed) = {
            let mut budget = device.native.graph_budget.lock().expect("graph budget lock is never poisoned");
            let shrunk = budget.census.minus(census).expect("a hold's census is part of its device's budget");
            let private_census = budget.private_census;
            let freed = budget
                .charge(device, shrunk, private_census)
                .expect("a smaller census reserves nothing, so its charge is never refused");
            budget.holds -= 1;
            (budget.holds == 0, shrunk, freed)
        };
        match unheld {
            true => device.native.clear_unheld_graphs(),
            // The graphs never hold more than the holds left do.
            false => device.native.fit_graphs(shrunk),
        }
        freed
    }
}

/// The CUDA graph of one layout a family runs: a word per call of its
/// plans, a bit set for each launch of the call any plan of the layout
/// makes (`cuda::launch_structure`'s words, or'ed), each a node of the
/// layout's graph, and those plans, over which a run that finds no graph
/// of its shape records one (`graph::record_layout`). One graph serves
/// every class, block, place and encoding sealed into the layout, each run
/// enabling the nodes of the launches it makes (`cuda::issue`), so a family
/// holds graphs by layout, never by class. Empty words on every other
/// backend, whose graphs are their plans'.
pub(crate) struct LayoutGraph {
    pub(crate) form: Arc<[u64]>,
    pub(crate) plans: Vec<Arc<graph::NativeGraphPlan>>,
    /// 256-bit digest of the exact recorded CUDA dependency graph
    /// (predecessor lists + PDL eligibility + barrier resets) derived from
    /// `plans` and `form` via the same single-owner `DagOrder` walker used by
    /// `cuda::record`. Zeroed on non-CUDA backends where `form` is empty.
    pub(crate) dep_topology: [u64; 4],
}

impl LayoutGraph {
    pub(crate) fn new(form: Arc<[u64]>, plans: Vec<Arc<graph::NativeGraphPlan>>) -> Self {
        let dep_topology = if form.is_empty() {
            [0; 4]
        } else {
            cuda::layout_dep_topology_hash(&plans, &form)
        };
        Self { form, plans, dep_topology }
    }
}

/// A family's [`LayoutGraph`]s, by plan identity (plans sharing a graph
/// point to the same [`Arc<LayoutGraph>`]).
pub(crate) struct LayoutForms {
    forms: std::collections::HashMap<u64, Arc<LayoutGraph>>,
}

impl LayoutForms {
    pub(crate) fn new(forms: impl IntoIterator<Item = (u64, Arc<LayoutGraph>)>) -> Self {
        Self { forms: forms.into_iter().collect() }
    }

    /// `plan`'s graph.
    pub(crate) fn of(&self, plan: u64) -> Arc<LayoutGraph> {
        self.forms
            .get(&plan)
            .cloned()
            .expect("a family runs only plans whose graphs were made for it")
    }
}

/// A family's share of its device's graph budget and the layouts its runs
/// replay ([`LayoutForms`]): what its live slots' launches in flight can
/// need at once ([`Self::census`]), held from its first live slot to its
/// last. Graphs are recorded as a run first needs one, never as a slot is
/// made (`cuda::issue`).
struct FamilyHold {
    /// Total live slots of the family.
    slots: u64,
    /// Upper bound on decode-capable (floor) slots that pin decode graphs.
    /// Defaults to `u64::MAX` (all slots decode-capable) until capped by
    /// [`FamilyGraphs::cap_decode_flights`].
    decode_cap: u64,
    /// Decode-class copies pinned per decode-capable slot (default `1`,
    /// optionally grown to `2` via [`FamilyGraphs::try_set_decode_copies`]
    /// when VRAM headroom permits so alternating decode classes such as
    /// `M=4` and `M=8` stay warm without `cuGraphExecUpdate`).
    decode_copies: u64,
    /// Active graph budget hold, `None` while `slots == 0`.
    hold: Option<GraphHold>,
}

impl FamilyHold {
    fn decode_slots(&self) -> u64 {
        self.slots.min(self.decode_cap)
    }

    fn decode_flights(&self) -> u64 {
        self.decode_slots().saturating_mul(self.decode_copies)
    }
}

pub struct FamilyGraphs {
    device: Arc<DeviceInner>,
    layouts: LayoutForms,
    /// What it pins for each launch in flight, which each launch in flight
    /// beside another holds, and the union of every launch's, which any
    /// one may (`LaunchGraphs::held`).
    launches: LaunchGraphs,
    /// Its live slots, decode-flight cap, and the hold of their census, none
    /// while no slot lives.
    held: Mutex<FamilyHold>,
    /// Its live decode-capable slots, as the hold counts them: no more than
    /// its census holds, read without the hold's lock by a release of graphs
    /// (`graph_replays::Pinned`), which runs beneath it.
    flights: Arc<std::sync::atomic::AtomicUsize>,
}

impl FamilyGraphs {
    /// `layout`'s graph ([`LayoutForms::of`]).
    pub(crate) fn layout(&self, layout: u64) -> Arc<LayoutGraph> {
        self.layouts.of(layout)
    }

    pub(crate) fn new(device: &Arc<DeviceInner>, layouts: LayoutForms, launches: LaunchGraphs) -> Arc<Self> {
        Arc::new(Self {
            device: device.clone(),
            layouts,
            launches,
            held: Mutex::new(FamilyHold { slots: 0, decode_cap: u64::MAX, decode_copies: 1, hold: None }),
            flights: Arc::default(),
        })
    }

    /// What it pins for each launch in flight and the union of its
    /// launches' graphs.
    pub(crate) fn launches(&self) -> LaunchGraphs {
        self.launches.clone()
    }

    /// Its live decode-capable slots, as its hold counts them.
    pub(crate) fn flights(&self) -> &Arc<std::sync::atomic::AtomicUsize> {
        &self.flights
    }

    /// Cap how many live slots of this family are decode-capable (floor)
    /// flights that pin decode graphs; slots beyond `cap` serve prefill chains
    /// only and never run decode (`LaunchGraphs::held_with_decode`).
    pub(crate) fn cap_decode_flights(&self, cap: u64) -> Result<(), ExecutionError> {
        let mut held = self.held.lock().expect("family graph hold lock is never poisoned");
        let decode_slots = held.slots.min(cap);
        let decode_flights = decode_slots.saturating_mul(held.decode_copies);
        let census = self.census(held.slots, decode_slots, held.decode_copies);
        let prev = self.flights.load(std::sync::atomic::Ordering::Acquire) as u64;
        if decode_flights <= prev {
            // Uncount before shrinking so `fit_graphs` can evict surplus pins.
            self.flights.store(decode_flights as usize, std::sync::atomic::Ordering::Release);
        }
        if let Some(hold) = &mut held.hold {
            if let Err(err) = hold.resize(census) {
                self.flights.store(prev as usize, std::sync::atomic::Ordering::Release);
                return Err(err);
            }
        }
        held.decode_cap = cap;
        self.flights.store(decode_flights as usize, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// Best-effort resize of decode-class copies pinned per decode-capable
    /// slot. Returns `true` if the hold covered `copies`, or `false` (leaving
    /// the prior count untouched) if the device ledger lacked headroom.
    pub(crate) fn try_set_decode_copies(&self, copies: u64) -> bool {
        let copies = copies.max(1);
        let mut held = self.held.lock().expect("family graph hold lock is never poisoned");
        if held.decode_copies == copies {
            return true;
        }
        let decode_slots = held.decode_slots();
        let next_flights = decode_slots.saturating_mul(copies);
        let census = self.census(held.slots, decode_slots, copies);
        let prev = self.flights.load(std::sync::atomic::Ordering::Acquire) as u64;
        if next_flights <= prev {
            self.flights.store(next_flights as usize, std::sync::atomic::Ordering::Release);
        }
        if let Some(hold) = &mut held.hold {
            if hold.resize(census).is_err() {
                self.flights.store(prev as usize, std::sync::atomic::Ordering::Release);
                return false;
            }
        }
        held.decode_copies = copies;
        self.flights.store(next_flights as usize, std::sync::atomic::Ordering::Release);
        true
    }

    /// What the family's graphs hold at most with `slots` live slots of which
    /// `decode_slots` (`<= slots`) run decode, each pinning `decode_copies`
    /// copies of the family's pinned decode layouts.
    fn census(&self, slots: u64, decode_slots: u64, decode_copies: u64) -> GraphCensus {
        let base = self
            .launches
            .held_with_decode(slots, decode_slots)
            .expect("a family's graph census fits u64");
        let extra = self
            .launches
            .pinned
            .times(decode_slots.saturating_mul(decode_copies.saturating_sub(1)))
            .expect("a family's extra decode copies census fits u64");
        base.plus(extra).expect("a family's graph census fits u64")
    }

    /// A live slot's share: the family's hold grown to one more slot's
    /// census, or refused, holding nothing more, where the ledger has no
    /// room for it.
    pub(crate) fn slot(self: &Arc<Self>) -> Result<Arc<SlotGraphs>, ExecutionError> {
        let mut held = self.held.lock().expect("family graph hold lock is never poisoned");
        let next_slots = held.slots + 1;
        let next_decode_slots = next_slots.min(held.decode_cap);
        let next_flights = next_decode_slots.saturating_mul(held.decode_copies);
        let census = self.census(next_slots, next_decode_slots, held.decode_copies);
        match &mut held.hold {
            Some(hold) => drop(hold.resize(census)?),
            None => held.hold = Some(GraphHold::new(&self.device, census)?),
        }
        held.slots = next_slots;
        // Counted once the hold covers it.
        self.flights.store(next_flights as usize, std::sync::atomic::Ordering::Release);
        Ok(Arc::new(SlotGraphs { family: self.clone() }))
    }
}

/// A live slot of a family ([`FamilyGraphs::slot`]), held by every run
/// queued from it until replayed, so a submission of its runs always fits
/// ([`graph_replays::Replays::record`]).
pub struct SlotGraphs {
    family: Arc<FamilyGraphs>,
}

impl SlotGraphs {
    /// `layout`'s graph ([`LayoutForms::of`]).
    pub(crate) fn layout(&self, layout: u64) -> Arc<LayoutGraph> {
        self.family.layouts.of(layout)
    }
}

impl SlotGraphs {
    /// Release `graphs` where the slot alone held them, as their drop
    /// does: the bytes the device is no longer charged; none where a queued
    /// run shares them, which releases them with its own.
    pub(crate) fn release(graphs: Arc<Self>) -> u64 {
        Arc::try_unwrap(graphs).map_or(0, |graphs| {
            let graphs = std::mem::ManuallyDrop::new(graphs);
            // SAFETY: `graphs` is never used or dropped again; its family is
            // read out of it once, and dropped once `unhold` returns.
            let family = unsafe { std::ptr::read(&graphs.family) };
            Self::unhold(&family)
        })
    }

    /// `family`'s hold shrinks to one slot fewer, and goes with its last:
    /// the bytes the device is no longer charged.
    fn unhold(family: &FamilyGraphs) -> u64 {
        let mut held = family.held.lock().expect("family graph hold lock is never poisoned");
        held.slots -= 1;
        let decode_slots = held.decode_slots();
        let decode_flights = held.decode_flights();
        // Uncounted before the hold shrinks and releases graphs beyond it.
        family.flights.store(decode_flights as usize, std::sync::atomic::Ordering::Release);
        let census = family.census(held.slots, decode_slots, held.decode_copies);
        let hold = held.hold.take().expect("a family holds its graphs while a slot lives");
        match held.slots {
            0 => hold.release(),
            _ => {
                let hold = held.hold.insert(hold);
                hold.resize(census).expect("a smaller census reserves nothing, so its charge is never refused")
            }
        }
    }
}

impl Drop for SlotGraphs {
    fn drop(&mut self) {
        Self::unhold(&self.family);
    }
}

impl Drop for GraphHold {
    fn drop(&mut self) {
        Self::unhold(&self.device, self.census, self.private);
    }
}

/// Bytes charged to a scratch buffer that is empty or inactive: it keeps
/// its ABI slot.
pub const MINIMUM_SCRATCH_BYTES: u64 = 1;

/// One call-private scratch buffer: its bytes, whether it holds arrival
/// counters (`sync`), which live in their execution's sync region
/// ([`ScratchRegions`]), the operand it holds, if any (`ScratchOperand`),
/// and the result whose emission it serves, if any
/// (`NativeScratch::emission`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchNeed {
    pub bytes: u64,
    pub sync: bool,
    pub operand: Option<ScratchOperand>,
    pub emission: Option<u32>,
}

impl ScratchNeed {
    /// Declared buffer `buffer` at `bytes`.
    pub fn of(buffer: &seismic_lang::checked::NativeScratch, bytes: u64) -> Self {
        Self {
            bytes,
            sync: buffer.sync,
            operand: buffer.operand.as_ref().map(ScratchOperand::of),
            emission: buffer.emission,
        }
    }

    pub(crate) fn of_prepared(buffer: &abi::PreparedScratch, bytes: u64) -> Self {
        Self {
            bytes,
            sync: buffer.sync,
            operand: buffer.operand.as_ref().map(ScratchOperand::of),
            emission: buffer.emission,
        }
    }

    /// Declared buffer `self` at the larger of `self.bytes` and
    /// `other.bytes`, where `other` is the same buffer at other classes.
    pub fn cover(self, other: Self) -> Self {
        assert_eq!(
            (self.sync, self.operand, self.emission),
            (other.sync, other.operand, other.emission),
            "one template's scratch buffer has the same declaration at every class",
        );
        Self { bytes: self.bytes.max(other.bytes), ..self }
    }
}

/// Charge the minimum to each of a call's buffers `needs` that serves the
/// emission of a result (`ScratchNeed::emission`) the call does not emit
/// (`emits`): its launches never reach it, so it keeps only its ABI slot. A
/// standalone call emits nothing; a sealed graph's node emits each result
/// whose operand a consumer reads, in the graph or through a carry.
pub(crate) fn charge_emissions(needs: &mut [ScratchNeed], emits: impl Fn(u32) -> bool) {
    for need in needs {
        if need.emission.is_some_and(|result| !emits(result)) {
            need.bytes = MINIMUM_SCRATCH_BYTES;
        }
    }
}

/// The element parameter every operand entry binds its activation rows to:
/// a pair's producer and consumer, and a carry's, bind it alike.
pub const OPERAND_ACTIVATION: &str = "A";

/// How a formed operand buffer (`NativeOperand::Formed`) stands at one
/// call: whether a producer's operand stands for it (`pairs`), whether its
/// formation writes it (`formed`), and the operand recipe (`recipe`) its
/// rows take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FormedAt {
    pub(crate) pairs: bool,
    pub(crate) formed: bool,
    pub(crate) recipe: seismic_lang::registry::OperandRecipe,
}

/// The operand form a buffer holds (`checked::NativeOperand`), as storage
/// planning pairs them: a graph places a consumer's buffer of a tensor's
/// operand where the node that produces the tensor emits that form, under
/// the same norm (`graph::operand_pairs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScratchOperand {
    /// The operand of the call's tensor parameter `parameter` (its ordinal
    /// among the entry's parameters), which launch `formation` forms.
    Formed { parameter: u32, formation: u32, rows: bool, norm: Option<NativeOperandNorm> },
    /// The operand of the call's tensor result `result`.
    Emitted { result: u32, rows: bool, norm: Option<NativeOperandNorm> },
}

pub use seismic_lang::checked::NativeOperandNorm;

impl ScratchOperand {
    pub fn of(operand: &seismic_lang::checked::NativeOperand) -> Self {
        match *operand {
            seismic_lang::checked::NativeOperand::Formed { parameter, formation, rows, norm, .. } => {
                Self::Formed { parameter, formation, rows, norm }
            }
            seismic_lang::checked::NativeOperand::Emitted { result, rows, norm } => Self::Emitted { result, rows, norm },
        }
    }
}

/// The two regions an execution's scratch is placed in. `sync` scratch
/// (arrival counters) lies in a region of its own, zeroed when allocated and
/// zero whenever a launch starts: each launch restores its counters to zero
/// before it ends, and the executions that share a sync region run one after
/// another (a device runs its compute submissions in submission order).
/// Every other buffer lies in the body, whose bytes a launch finds as the
/// last execution left them. Each region is sized by what its execution
/// places there, so no placement exceeds it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScratchRegions {
    pub(crate) sync: u64,
    pub(crate) body: u64,
}

/// Place one standalone call's scratch buffers: `sync` buffers in the sync
/// region, the rest in the body. Returns the offsets in declaration order,
/// each in its buffer's region, and the regions' bytes: a region a buffer
/// lies in holds at least its minimum, so it exists.
fn place_scratch(needs: &[ScratchNeed]) -> (Vec<u64>, ScratchRegions) {
    let mut regions = ScratchRegions::default();
    let offsets = needs
        .iter()
        .map(|need| {
            let cursor = if need.sync { &mut regions.sync } else { &mut regions.body };
            let offset = cursor.next_multiple_of(BUFFER_ALIGNMENT);
            *cursor = offset + need.bytes.max(MINIMUM_SCRATCH_BYTES);
            offset
        })
        .collect();
    (offsets, regions)
}

#[derive(Clone)]
enum NativeRoute {
    Cpu(cpu::CpuRoute),
    CompiledCpu {
        opened: Arc<CpuOpened>,
        launches: Vec<Arc<seismic_codegen::cpu::CompiledCpuKernel>>,
    },
    #[cfg(target_os = "macos")]
    Metal {
        opened: Arc<MetalOpened>,
        launches: Launches<Vec<seismic_metal::DirectPipeline>>,
    },
    Cuda {
        opened: Arc<CudaOpened>,
        launches: Launches<seismic_cuda::direct::DirectModule>,
    },
    #[cfg(not(target_os = "macos"))]
    Vulkan {
        opened: Arc<crate::backends::VulkanOpened>,
        launches: Launches<seismic_vulkan::formation::DirectModule>,
    },
}

impl NativeRoute {
    /// Deterministic fingerprint of this route's compiled launch family
    /// (loaded module / `CUfunction` entry identities), independent of per-seal
    /// `NativeGraphPlan::identity`.
    pub(crate) fn regime_fingerprint(&self) -> u64 {
        match self {
            Self::Cpu(_) => 0,
            Self::CompiledCpu { launches, .. } => {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for k in launches {
                    h ^= Arc::as_ptr(k) as usize as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                h
            }
            #[cfg(target_os = "macos")]
            Self::Metal { launches, .. } => launches.regime_fingerprint(),
            Self::Cuda { launches, .. } => launches.regime_fingerprint(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan { launches, .. } => launches.regime_fingerprint(),
        }
    }

    /// The route as serving holds it: what its launches run and nothing
    /// formed beside them. A Metal launch keeps its own pipeline
    /// ([`Launches::alone`]); a CUDA or Vulkan module is one loaded image
    /// of every entry it was compiled with and is held whole.
    fn served(&self) -> Self {
        match self {
            #[cfg(target_os = "macos")]
            Self::Metal { opened, launches } => Self::Metal {
                opened: opened.clone(),
                launches: launches.alone(),
            },
            other => other.clone(),
        }
    }
}

/// An implementation's launches in compiles formed on its device, by
/// launch ordinal: each launch's compile, its entry in it and the key of
/// its source's text. A whole-entry source is one compile with one entry
/// per launch; a launch-scoped source is one text per launch, whose
/// compile may hold more variants than the launch uses. The implementation
/// holds the compiles its launches run and no other of their texts. A
/// launch no call within the specialization's ranges activates is not
/// formed (`None`).
pub(crate) struct Launches<P> {
    launches: Vec<Option<(Arc<Compile<P>>, usize, ArtifactKey)>>,
}

impl<P> Clone for Launches<P> {
    fn clone(&self) -> Self {
        Self {
            launches: self.launches.clone(),
        }
    }
}

impl<P> Launches<P> {
    /// Form `sources` through `former` and place each launch at its entry:
    /// `requests` names, by launch ordinal, the source and entry it runs
    /// (`None` for a launch that is not formed).
    pub(crate) fn form<T: Toolchain<Program = P> + Sync>(
        former: &ProgramFormer<T>,
        sources: &[ProgramSource],
        requests: &[Option<(usize, ProgramEntry)>],
    ) -> Result<Self, seismic_native_target::NativeCompilationError>
    where
        P: Send + Sync,
    {
        let formed = former.form(sources)?;
        let launches = requests
            .iter()
            .map(|request| {
                request.as_ref().map(|(source, entry)| {
                    let (compile, position) = formed[*source].entry(entry);
                    (compile.clone(), position, formed[*source].key().clone())
                })
            })
            .collect();
        Ok(Self { launches })
    }

    /// The program and entry of active launch `ordinal`. A launch is active
    /// only for a call within the specialization's ranges
    /// ([`NativePrepared::launches`] refuses any other), and every launch
    /// such a call can activate is formed.
    fn launch(&self, ordinal: usize) -> (&P, usize) {
        let (program, entry, _) = self
            .formed(ordinal)
            .expect("an active launch is formed: its call is within the specialization's ranges");
        (program, entry)
    }

    /// The program, entry ordinal and entry of launch `ordinal`, where it
    /// is formed.
    pub(crate) fn formed(&self, ordinal: usize) -> Option<(&P, usize, &ProgramEntry)> {
        self.launches[ordinal]
            .as_ref()
            .map(|(compile, entry, _)| (compile.program(), *entry, &compile.entries()[*entry]))
    }

    /// Deterministic fingerprint of this launch family's compiled program/entry
    /// identities (e.g. loaded CUDA `DirectModule` + `CUfunction` entry indices).
    pub(crate) fn regime_fingerprint(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for slot in &self.launches {
            match slot {
                Some((compile, entry, _)) => {
                    h ^= (Arc::as_ptr(compile) as usize as u64) ^ 0x9e37_79b9_7f4a_7c15;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    h ^= *entry as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                None => {
                    h ^= 0x517c_c1b7_2722_0a95;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        h
    }

    /// The content-addressed [`ArtifactKey`] of launch `ordinal`, where it is
    /// formed.
    pub(crate) fn key(&self, ordinal: usize) -> Option<&ArtifactKey> {
        self.launches[ordinal].as_ref().map(|(_, _, key)| key)
    }

    /// What each launch's program uses, in ordinal order, as `T`, the
    /// toolchain that formed it, reports it; none for a launch not formed.
    fn programs<T: Toolchain<Program = P>>(&self) -> Vec<Option<seismic_native_target::LaunchProgram>> {
        (0..self.launches.len())
            .map(|ordinal| {
                self.formed(ordinal).map(|(program, entry, at)| seismic_native_target::LaunchProgram {
                    threads: at.group_size.map(|size| size.iter().map(|extent| u64::from(*extent)).product()),
                    statistics: T::statistics(program, entry).to_vec(),
                })
            })
            .collect()
    }

    /// Each launch's program text address and entry, which with the
    /// toolchain identity determine the implementation's code.
    pub(crate) fn identify(&self, digest: &mut Sha256) {
        for launch in &self.launches {
            match launch {
                Some((compile, entry, key)) => {
                    digest.update(key.as_str());
                    digest.update(format!("{:?}", compile.entries()[*entry]));
                }
                None => digest.update(b"unformed"),
            }
        }
    }
}

#[cfg(target_os = "macos")]
impl Launches<Vec<seismic_metal::DirectPipeline>> {
    /// The same launches, each holding its own pipeline and no other of
    /// the compile it was formed in. A tuning compile forms many variants
    /// of a launch at once (up to 64), and a kernel that kept its compile
    /// kept every one of them for as long as it served, where a load from
    /// stored results forms the one it runs. A pipeline is its own object:
    /// holding one keeps nothing of the others.
    fn alone(&self) -> Self {
        Self {
            launches: self
                .launches
                .iter()
                .map(|launch| {
                    launch.as_ref().map(|(compile, entry, key)| {
                        (
                            Arc::new(Compile::new(
                                vec![compile.entries()[*entry].clone()],
                                vec![compile.program()[*entry].clone()],
                            )),
                            0,
                            key.clone(),
                        )
                    })
                })
                .collect(),
        }
    }

    fn pipeline(&self, ordinal: usize) -> &seismic_metal::DirectPipeline {
        let (pipelines, entry) = self.launch(ordinal);
        &pipelines[entry]
    }
}

/// Programs held so that implementations formed while they live share them:
/// a tuning run holds every launch variant it may assemble.
pub(crate) struct HeldPrograms(#[allow(dead_code)] Box<dyn Send + Sync>);

/// What was formed, for tuning records and measurement attribution: the
/// backend, entry, element bindings, specialization, rendered-source digest
/// and toolchain.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeArtifactIdentity(pub String);

/// One authored native implementation formed for one device, element
/// bindings and specialization.
pub struct NativePrepared {
    name: String,
    device: DeviceIdentity,
    public_device: Arc<DeviceInner>,
    /// The entry's call schema and parameter shapes: all a formed
    /// implementation reads of its logical entry once formed, so the
    /// entry's lowered semantics (its arena and program) are not kept.
    parameters: seismic_lang::entry::ParameterShapes,
    handoff: NativeHandoffKey,
    invocation: InvocationContract,
    abi: abi::PreparedAbi,
    specialization: NativeSpecialization,
    /// Static dimensions: name, invocation symbol and fixed value.
    statics: Vec<(String, SymbolId, u64)>,
    /// Tensor parameters (by schema ordinal) whose static extents render
    /// constant canonical strides (S10), with those strides.
    canonical_parameters: Vec<(usize, Vec<u64>)>,
    /// The element bound to the entry's activation parameter
    /// ([`OPERAND_ACTIVATION`]), where it has one: what its operands' rows
    /// are rounded to.
    activation: Option<RepresentationId>,
    /// Whether a launch writes each buffer and whether its host rewrites it
    /// once it sees the launch, in ABI order ([`abi::buffer_writes`],
    /// [`abi::host_writes`]), which Metal's encoding orders by ([`hazard`]).
    buffer_writes: Vec<bool>,
    host_writes: Vec<bool>,
    /// Whether each buffer, in ABI order, is bound in the kernel's argument
    /// table ([`abi::bound`]): a host port is ordered by, never bound.
    bound: Vec<bool>,
    /// Per launch, in ordinal order, whether each buffer, in ABI order, is
    /// one of its record ports, bound as the table of its view's records
    /// ([`abi::records`]); the launches a call runs agree ([`Self::records`]).
    records: Vec<Vec<bool>>,
    /// Per launch, in ordinal order, the launch conditions the host writes
    /// the words of (`NativeLaunch::conditions`): each ABI
    /// buffer, the word of it and the value the launch is encoded under, a
    /// conjunction. The call or graph that binds the buffers resolves each
    /// to its host-written word ([`condition_holds`]).
    conditions: Vec<Vec<(usize, u64, seismic_lang::checked::Encoded)>>,
    results: Vec<NativeResult>,
    /// Scalar-result slots, of an entry with scalar results. Graph nodes
    /// publish no scalars, so only standalone calls write them.
    scalars: Option<ScalarSlots>,
    artifact: NativeArtifactIdentity,
    /// Complete formed-execution identity digest covering compiled/authored
    /// launch code + dispatch geometry (`DispatchGrid`/block/dynamic SMEM) +
    /// protocol steps (`in_dispatch_wait`/host wait placement) + bind
    /// obligations (`BindRequirement`s / record-port ABI).
    execution_digest: String,
    /// Immutable Lifetime-1 [`CompiledArtifact`] retained through
    /// bind -> issue -> retire for kernels compiled via the 4-layer compiler.
    /// `None` for hand-authored native implementations.
    compiled_artifact: Option<Arc<seismic_schedule::CompiledArtifact>>,
    /// Typed per-launch dispatch descriptors resolved from `compiled_artifact`
    /// (preserving `DispatchGrid::Indirect` without collapsing to `[1, 1, 1]`).
    /// Empty for hand-authored native implementations.
    compiled_dispatches: Vec<crate::compile_bridge::NativeLaunchDispatch>,
    /// Validated, launch-anchored host-device and split-phase page-prefetch
    /// protocol plan lowered from `compiled_artifact`'s [`StepGraph`]. Empty
    /// for hand-authored native implementations.
    protocol_plan: crate::compile_bridge::CompiledStepProtocolPlan,
    /// Schema-buffer ordinals (matching `abi::buffer_writes`, `buffers`, and
    /// `node.sites`, including `TensorAccess::Host` ports) whose 4-layer
    /// compiled code assumes 16-byte origin alignment
    /// (`tensor_origin_aligned_16b`). Enforced fail-closed at runtime binding
    /// time.
    origin_aligned_16b_buffers: Vec<usize>,
    /// Schema-buffer ordinals requiring canonical row-major contiguous strides
    /// (`BindRequirement::ContiguousLayout`). Enforced fail-closed at runtime
    /// binding time.
    contiguous_layout_buffers: Vec<usize>,
    /// Schema-buffer ordinals requiring decoded weights to fit in finite FP16
    /// (`BindRequirement::DecodedWeightFitsF16`). Enforced fail-closed against
    /// actual weight bytes (cached per allocation write generation).
    decoded_weight_fits_f16_buffers: Vec<usize>,
    /// Mandatory ring-slot physical view requirements (`BindRequirement::RingSlotLayout`)
    /// enforced fail-closed in BOTH direct bind and graph bind.
    ring_slot_layout_buffers: Vec<crate::compile_bridge::RingSlotBindRequirement>,
    route: NativeRoute,
}

impl crate::api::kernel::NativePreparedAny {
    /// Immutable Lifetime-1 [`CompiledArtifact`](seismic_schedule::CompiledArtifact)
    /// retained through bind -> issue -> retire when prepared via the 4-layer
    /// compiler.
    pub fn compiled_artifact(&self) -> Option<&seismic_schedule::CompiledArtifact> {
        self.inner.compiled_artifact()
    }

    /// Shared handle to the retained [`CompiledArtifact`](seismic_schedule::CompiledArtifact),
    /// when prepared via the 4-layer compiler.
    pub fn compiled_artifact_arc(&self) -> Option<&Arc<seismic_schedule::CompiledArtifact>> {
        self.inner.compiled_artifact_arc()
    }

    /// Typed per-launch dispatch descriptors resolved from the retained
    /// [`CompiledArtifact`](seismic_schedule::CompiledArtifact).
    pub fn launch_dispatches(&self) -> &[crate::compile_bridge::NativeLaunchDispatch] {
        self.inner.launch_dispatches()
    }

    /// Validated host-device and split-phase page-prefetch protocol plan
    /// lowered from the retained [`CompiledArtifact`](seismic_schedule::CompiledArtifact)'s
    /// [`StepGraph`](seismic_schedule::StepGraph).
    pub fn protocol_plan(&self) -> &crate::compile_bridge::CompiledStepProtocolPlan {
        self.inner.protocol_plan()
    }
}

/// The device words an entry's scalar results are written to
/// ([`abi::scalar_word_count`]): held only by an entry with scalar results.
pub(crate) struct ScalarSlots {
    slots: Arc<Allocation>,
    words: usize,
    /// Standalone calls share the slots: it serializes their placement,
    /// reset, execution and read.
    calls: Mutex<()>,
}

impl ScalarSlots {
    /// The slots of `words` scalar-result words on `device`, its own as
    /// the kernel's programs are; none for none.
    fn allocate(device: &Arc<DeviceInner>, words: usize) -> Result<Option<Self>, ExecutionError> {
        match words {
            0 => Ok(None),
            words => Ok(Some(Self {
                slots: crate::memory::Charges::result_slots(device).allocate(Self::bytes_of(words), ResultClass::WORD_BYTES)?,
                words,
                calls: Mutex::new(()),
            })),
        }
    }

    fn bytes_of(words: usize) -> u64 {
        words as u64 * ResultClass::WORD_BYTES
    }

    fn bytes(&self) -> u64 {
        Self::bytes_of(self.words)
    }
}

/// Formed resources awaiting serving preparation. This lives on the device,
/// so it must not own a prepared kernel's strong reference back to that device.
pub(crate) struct NativeHandoff {
    route: NativeRoute,
    scalars: Option<ScalarSlots>,
    artifact: NativeArtifactIdentity,
}

/// Exact formation request within one device. Stable entry labels identify
/// the unbound declaration, so they cannot distinguish element bindings.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct NativeHandoffKey {
    subject: Arc<CheckedProgramSubject>,
    entry: usize,
    specialization: NativeSpecialization,
    asset: Option<Arc<str>>,
    cpu_digest: Option<&'static str>,
}

impl NativeHandoffKey {
    fn new(
        module: &CheckedModule,
        entry: EntryId,
        logical: &LogicalEntry,
        specialization: &NativeSpecialization,
        backend: BackendName,
        cpu: Option<&'static CpuNativeKernels>,
    ) -> Self {
        Self {
            subject: logical.program().subject().clone(),
            entry: module
                .entries()
                .iter()
                .position(|candidate| candidate.id == entry)
                .expect("entry belongs to its module"),
            specialization: specialization.clone(),
            asset: module.native_asset(entry, backend).map(|asset| Arc::from(asset.text)),
            cpu_digest: if backend == BackendName::Cpu {
                cpu.map(|kernels| kernels.digest)
            } else {
                None
            },
        }
    }
}

/// The launches `implementation` forms at `specialization`, by declaration
/// ordinal: those some call within the specialization's ranges activates
/// ([`NativeImplementation::reachable`]). Every other launch has no entry
/// and nothing of it is formed or evaluated: a guarded launch's extents
/// mean something only where its guard holds.
fn formed_launches(
    implementation: &OnDevice,
    specialization: &NativeSpecialization,
) -> Vec<bool> {
    (0..implementation.launches.len())
        .map(|ordinal| implementation.reachable(specialization, ordinal))
        .collect()
}

/// The geometry a pipeline fixes for one launch (Vulkan's specialization
/// constants): its threads per group and group-shared bytes.
#[cfg(any(test, feature = "coverage", not(target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PipelineGeometry {
    threads: [u64; 3],
    shared_bytes: u64,
}

/// The pipeline geometry of every launch `formed` names, by declaration
/// ordinal (`None` for a launch not formed, whose extents are never
/// evaluated). Both read only static dimensions and parameters (the
/// checker's Vulkan rule), so they are known at preparation. A formed launch
/// with no thread on an axis is a declaration that cannot run the work it
/// is formed for: refused.
#[cfg(any(test, feature = "coverage", not(target_os = "macos")))]
fn pipeline_geometry(
    name: &str,
    implementation: &NativeImplementation,
    specialization: &NativeSpecialization,
    formed: &[bool],
) -> Result<Vec<Option<PipelineGeometry>>, String> {
    implementation
        .launches
        .iter()
        .zip(formed)
        .enumerate()
        .map(|(ordinal, (launch, &formed))| {
            if !formed {
                return Ok(None);
            }
            let kernel = &launch.kernel;
            let evaluate = |expression: &NativeNatExpr| {
                expression
                    .evaluate(&|dimension| specialization.static_value(dimension), &|parameter| {
                        specialization.launch_param(ordinal, parameter).or_else(|| specialization.param(parameter))
                    })
                    .map_err(|error| format!("`{name}` launch `{kernel}`: {error}"))
            };
            let threads = [
                evaluate(&launch.group_extent[0])?,
                evaluate(&launch.group_extent[1])?,
                evaluate(&launch.group_extent[2])?,
            ];
            if threads.contains(&0) {
                return Err(format!("`{name}` launch `{kernel}` is formed with {threads:?} threads per group"));
            }
            Ok(Some(PipelineGeometry { threads, shared_bytes: evaluate(&launch.shared_bytes)? }))
        })
        .collect()
}

/// The entry of every launch of a Vulkan implementation that `formed`
/// names, by declaration ordinal, as preparation forms it on any device,
/// with the geometry it is of ([`pipeline_geometry`]): its workgroup size,
/// and as its constants its group-memory view lengths, which follow the
/// workgroup size in the pipeline's specialization. A launch not formed has
/// none. Preparation checks these against its device
/// ([`vulkan_device_entries`]); coverage forms them as they are.
#[cfg(any(test, feature = "coverage", not(target_os = "macos")))]
fn vulkan_entries(
    name: &str,
    implementation: &NativeImplementation,
    specialization: &NativeSpecialization,
    formed: &[bool],
) -> Result<Vec<Option<(ProgramEntry, PipelineGeometry)>>, String> {
    let narrow = |value: u64, what: &str| {
        u32::try_from(value).map_err(|_| format!("`{name}`: {what} {value} exceeds the Vulkan ABI"))
    };
    pipeline_geometry(name, implementation, specialization, formed)?
        .into_iter()
        .zip(&implementation.launches)
        .map(|(geometry, launch)| {
            let Some(geometry) = geometry else {
                return Ok(None);
            };
            let [x, y, z] = geometry.threads;
            let entry = ProgramEntry {
                symbol: launch.kernel.clone(),
                group_size: Some([
                    narrow(x, "a workgroup extent")?,
                    narrow(y, "a workgroup extent")?,
                    narrow(z, "a workgroup extent")?,
                ]),
                constants: abi::vulkan::shared_view_lengths(geometry.shared_bytes)
                    .into_iter()
                    .map(|length| narrow(length, "a shared view length"))
                    .collect::<Result<_, _>>()?,
            };
            Ok(Some((entry, geometry)))
        })
        .collect()
}

/// The entry of every formed launch of a Vulkan implementation
/// ([`vulkan_entries`]), its geometry checked against the device. Every
/// pipeline is formed, and checked, at preparation.
#[cfg(not(target_os = "macos"))]
fn vulkan_device_entries(
    opened: &crate::backends::VulkanOpened,
    name: &str,
    implementation: &NativeImplementation,
    specialization: &NativeSpecialization,
    formed: &[bool],
) -> Result<Vec<Option<ProgramEntry>>, PrepareError> {
    let limits = opened.service().info().limits;
    let properties = *opened.service().properties();
    vulkan_entries(name, implementation, specialization, formed)
        .map_err(preparation)?
        .into_iter()
        .map(|launch| {
            let Some((entry, PipelineGeometry { threads, shared_bytes })) = launch else {
                return Ok(None);
            };
            let kernel = &entry.symbol;
            let invocations = threads.iter().try_fold(1u64, |product, value| product.checked_mul(*value));
            if invocations.is_none_or(|invocations| invocations > properties.max_group_threads.get())
                || threads.iter().zip(limits.max_group_size).any(|(threads, limit)| *threads > limit)
            {
                return Err(preparation(format!(
                    "launch `{kernel}` requests {threads:?} threads per workgroup; the device allows {:?} and {} in total",
                    limits.max_group_size, properties.max_group_threads.get()
                )));
            }
            let footprint = abi::vulkan::shared_footprint(shared_bytes);
            if footprint > properties.shared_bytes_per_group.get() {
                return Err(preparation(format!(
                    "launch `{kernel}` needs {footprint} shared bytes; the device allows {}",
                    properties.shared_bytes_per_group.get()
                )));
            }
            Ok(Some(entry))
        })
        .collect()
}

/// What preparation decides of a native request before it reaches a device:
/// the backend's implementation, its formation at the element bindings, and
/// the specialization it takes ([`admission`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeAdmission {
    /// Preparation takes the request.
    Admitted,
    /// Preparation refuses the request, with the message it fails with.
    Refused(String),
    /// What decides it reads a device (a `device.NAME`, or a parameter only a
    /// device's binding holds): only preparation on one decides.
    Unchecked(String),
}

/// Why preparation refuses an implementation it has found: the checks it makes
/// of the declaration before any device work ([`specialized`]).
enum Refusal {
    Elements,
    LaunchScoped,
    Specialization(NativeSpecializationError),
    Ranged(String),
    NoCpuFunctions,
}

impl Refusal {
    fn message(&self, name: &str, backend: BackendName) -> String {
        match self {
            Self::Elements => format!(
                "`{name}` has no `{}` implementation at these element bindings",
                backend.as_str()
            ),
            Self::LaunchScoped => format!(
                "`{name}` has launch-scoped parameters but per-launch native formation is not available for `{}`",
                backend.as_str()
            ),
            Self::Specialization(error) => format!("`{name}`: {error}"),
            Self::Ranged(ranged) => {
                format!("`{name}`: `{ranged}` is not a dimension of the entry and takes no range")
            }
            Self::NoCpuFunctions => {
                format!("`{name}` has no compiled CPU native functions in this build")
            }
        }
    }
}

/// The specialization preparation forms of `implementation` (the backend's
/// declaration at the request's element bindings, bound on a device or not)
/// for `specialization`, or why it refuses it: every check preparation makes
/// of the declaration, so preparation and [`admission`] decide alike.
fn specialized(
    implementation: &NativeImplementation,
    backend: BackendName,
    dimensions: &[String],
    specialization: NativeSpecialization,
    cpu: Option<&'static CpuNativeKernels>,
) -> Result<NativeSpecialization, Refusal> {
    if implementation.launch_scoped() && !matches!(backend, BackendName::Metal | BackendName::Cuda) {
        return Err(Refusal::LaunchScoped);
    }
    let specialization = implementation
        .prepared(specialization)
        .map_err(Refusal::Specialization)?;
    // A range holds a call-time dimension of the entry; the declaration
    // alone does not know them.
    if let Some(ranged) = specialization
        .ranges()
        .keys()
        .find(|ranged| !dimensions.contains(ranged))
    {
        return Err(Refusal::Ranged(ranged.clone()));
    }
    if backend == BackendName::Cpu && cpu.is_none() {
        return Err(Refusal::NoCpuFunctions);
    }
    Ok(specialization)
}

/// Whether preparation on a `backend` device takes `specialization` of
/// `entry` at `bindings`, decided without a device: the checks preparation
/// makes before any device work, of the declaration a device would bind.
/// What the declaration reads of a device has no value here, so where the
/// decision reads it, it is [`NativeAdmission::Unchecked`], never admitted.
pub fn admission(
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
    backend: BackendName,
    specialization: NativeSpecialization,
    cpu: Option<&'static CpuNativeKernels>,
) -> NativeAdmission {
    use seismic_lang::checked::NativeEvalError;
    let name = entry_name(module, entry);
    let Some(implementation) = module.native_implementation(entry, backend) else {
        return NativeAdmission::Refused(no_implementation(&name, backend));
    };
    if let Err(error) = module.entry(entry, bindings) {
        return NativeAdmission::Refused(error.to_string());
    }
    let formed = implementation
        .at_elements(bindings)
        .ok_or(Refusal::Elements)
        .and_then(|implementation| {
            specialized(
                &implementation,
                backend,
                &entry_info(module, entry).dimensions,
                specialization,
                cpu,
            )
        });
    match formed {
        Ok(_) => NativeAdmission::Admitted,
        Err(Refusal::Specialization(NativeSpecializationError::Evaluation(NativeEvalError::Unbound(read)))) => {
            NativeAdmission::Unchecked(format!(
                "`{name}`: its `{}` declaration reads `{read}`, which only a device binds",
                backend.as_str()
            ))
        }
        Err(refusal) => NativeAdmission::Refused(refusal.message(&name, backend)),
    }
}

fn no_implementation(name: &str, backend: BackendName) -> String {
    format!("`{name}` has no native implementation for `{}`", backend.as_str())
}

/// `implementation` as `device` offers it, bound on it: on a CPU device
/// with the Seismic-owned participant count of each launch and the tier
/// appended, their domains exact for the device (its pool size, the tiers
/// below its detected one), and every `device.NAME` it reads at the
/// device's value ([`NativeImplementation::at_device`]). Idempotent. The
/// one binder of an implementation on a device: every other path binds
/// through it ([`offered`]).
pub fn on_device(
    device: &DeviceInner,
    mut implementation: NativeImplementation,
) -> OnDevice {
    use seismic_lang::checked::{NativeParameter, NativeParameterRole};
    if let OpenedKind::Cpu(opened) = &device.kind {
        if implementation
            .params
            .iter()
            .all(|parameter| parameter.role == NativeParameterRole::Declared)
        {
            let lower = seismic_native_cpu::Tier::detected()
                .map(|detected| {
                    detected
                        .at_or_below()
                        .filter(|tier| *tier != detected)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            implementation.params.extend(NativeParameter::cpu_parameters(
                implementation.launches.len(),
                opened.executor().workers(),
                &lower,
            ));
        }
    }
    implementation.at_device(device.properties())
}

/// `implementation`'s declared defaults as `device` offers them at
/// `bindings`. On a CPU whose tier forms quantized dots from vector integer
/// products (AVX2, AVX-512, VNNI or NEON `sdot`, `Tier::quantized_dots`, a
/// fact of the device), a projection over a packed weight the quantized dot
/// takes (`form(W, INT8)`) defaults to its `INT8` form: it quantizes the
/// staged rows to Q8 blocks and runs the representation's integer dot, and
/// the F32 form is the challenger; where `where` refuses it, the walk from
/// the defaults takes the F32 form. Elsewhere (x86-64-v2, NEON without
/// `dotprod`, dense weights, GPUs) the declaration's defaults stand.
pub(crate) fn device_defaults(
    device: &DeviceInner,
    mut implementation: NativeImplementation,
    bindings: &ElementBindings,
) -> NativeImplementation {
    use seismic_lang::checked::{NativeDefault, NativeNatExpr, NativeParameterRole};
    let OpenedKind::Cpu(_) = &device.kind else {
        return implementation;
    };
    if !seismic_native_cpu::Tier::detected().is_some_and(|tier| tier.quantized_dots() > 0) {
        for parameter in &mut implementation.params {
            if parameter.role == NativeParameterRole::Declared
                && parameter.form
                && parameter.name == "INT8"
                && parameter.values.contains(&0)
            {
                parameter.default = NativeDefault::Value(NativeNatExpr::Constant(0));
            }
        }
        return implementation;
    }
    let packed = bindings.iter().any(|(_, representation)| {
        matches!(
            seismic_lang::registry::representation_info(representation).kind,
            seismic_lang::registry::RepresentationKind::PackedRows(_)
        ) && seismic_lang::forms::cpu_int8_of(representation)
    });
    if !packed {
        return implementation;
    }
    for parameter in &mut implementation.params {
        if parameter.role == NativeParameterRole::Declared
            && parameter.form
            && parameter.name == "INT8"
            && parameter.values.contains(&1)
        {
            parameter.default = NativeDefault::Value(NativeNatExpr::Constant(1));
        }
    }
    implementation
}

/// `entry`'s implementation at `bindings` ([`CheckedModule::native_implementation_at`])
/// as `device` offers it ([`device_defaults`], [`on_device`]): the
/// declaration whose configurations preparation forms at these bindings,
/// bound on the device. `None` when the backend has no implementation.
pub fn offered(
    device: &DeviceInner,
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
) -> Option<OnDevice> {
    module
        .native_implementation_at(entry, backend_name(&device.kind), bindings)
        .cloned()
        .map(|implementation| on_device(device, device_defaults(device, implementation, bindings)))
}

/// Check a choice against the implementation as it exists on this device
/// at `bindings` ([`offered`]), as preparation takes it
/// ([`NativeImplementation::prepared`]): CPU worker and ISA parameters are
/// Seismic-owned additions to the checked declaration, which a cached
/// choice carries and a caller's may leave at their defaults.
pub fn specialization_valid(
    device: &Arc<DeviceInner>,
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
    specialization: &NativeSpecialization,
) -> bool {
    offered(device, module, entry, bindings)
        .is_some_and(|implementation| implementation.prepared(specialization.clone()).is_ok())
}

/// The default specialization of `entry` at `bindings` and `statics` as
/// `device` offers the implementation ([`offered`]): on a CPU device it
/// also values the Seismic-owned worker counts and tier, which a stored
/// choice carries and the bare declaration's default lacks. `None` when the
/// backend has no implementation or nothing is admissible at `statics`.
pub fn default_specialization(
    device: &Arc<DeviceInner>,
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
    statics: &NativeSpecialization,
) -> Option<NativeSpecialization> {
    offered(device, module, entry, bindings)
        .and_then(|implementation| implementation.default_specialization(statics).ok())
}

/// The numerical validation reference specialization at `statics` as `device`
/// offers the implementation ([`offered`]). Identical to
/// [`default_specialization`] unless an `arithmetic` parameter declares a
/// distinct `reference`.
pub fn reference_specialization(
    device: &Arc<DeviceInner>,
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
    statics: &NativeSpecialization,
) -> Option<NativeSpecialization> {
    offered(device, module, entry, bindings)
        .and_then(|implementation| implementation.reference_specialization(statics).ok())
}

/// The CPU route of `implementation` (as [`on_device`] offers it) for a
/// validated `specialization`: the tier it runs at, one function per launch
/// for that tier and the bound dense elements, the participants of each
/// launch and the declared parameter values.
fn cpu_route(
    opened: &Arc<CpuOpened>,
    name: &str,
    kernels: &CpuNativeKernels,
    implementation: &NativeImplementation,
    specialization: &NativeSpecialization,
    bindings: &ElementBindings,
    entry: &seismic_lang::checked::EntryInfo,
) -> Result<cpu::CpuRoute, PrepareError> {
    use seismic_lang::checked::NativeParameterRole;
    use seismic_native_cpu::Tier;
    let mut tier = Tier::detected().ok_or_else(|| {
        preparation(format!(
            "`{name}`: the host has no CPU instruction-set tier"
        ))
    })?;
    let mut workers = vec![0usize; implementation.launches.len()];
    let mut params = Vec::new();
    for parameter in &implementation.params {
        let value = specialization
            .param(&parameter.name)
            .expect("validated specialization values every parameter");
        match parameter.role {
            NativeParameterRole::Declared => params.push(value),
            NativeParameterRole::Workers { launch } => workers[launch as usize] = value as usize,
            NativeParameterRole::Tier if value == 0 => {}
            NativeParameterRole::Tier => {
                tier = Tier::with_id(value)
                    .filter(|tier| Tier::all().contains(tier))
                    .expect("the device offers only its own tiers");
            }
        }
    }
    // Every weight is bound in a form the tier's components read where it
    // lies (a CPU row layout, or a device's).
    for (element, representation) in bindings.iter() {
        if implementation.cpu_binding(entry, element) != Some(seismic_lang::checked::CpuBinding::Weights) {
            continue;
        }
        if seismic_native_cpu::WeightOperand::of(tier, representation).is_none() {
            let bound = seismic_lang::registry::representation_info(representation).name;
            return Err(preparation(format!(
                "`{name}`: weight `{element}` is bound to `{bound}`, which no `{}` component reads",
                tier.name()
            )));
        }
    }
    let elements = kernels
        .elements
        .iter()
        .map(|parameter| {
            let representation = bindings
                .get(parameter)
                .expect("admitted bindings bind every element parameter");
            seismic_lang::registry::representation_info(representation).name
        })
        .collect::<Vec<_>>();
    let launches = (0..implementation.launches.len())
        .map(|launch| {
            kernels.function(launch, tier, &elements).ok_or_else(|| {
                preparation(format!(
                    "`{name}` launch {launch} has no CPU form for tier `{}` and elements {elements:?}",
                    tier.name()
                ))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Identify prepared packed-weight projection compute launches eligible for
    // SMT sibling scaling at logical `M == 1`: strictly driven by the checked
    // `formation` metadata (single-group ungrouped operands sharing one logical
    // row-count dimension, bound to packed weights, sole non-staging compute
    // launch with automatic worker count).
    let has_packed_weights = bindings.iter().any(|(element, representation)| {
        implementation.cpu_binding(entry, element) == Some(seismic_lang::checked::CpuBinding::Weights)
            && matches!(
                seismic_lang::registry::representation_info(representation).kind,
                seismic_lang::registry::RepresentationKind::PackedRows(_)
            )
    });
    let formation_row_dim = implementation.formation.as_ref().and_then(|formation| {
        if !has_packed_weights || formation.operands.is_empty() {
            return None;
        }
        let mut dim_idx: Option<usize> = None;
        for operand in &formation.operands {
            if operand.groups != seismic_lang::checked::NativeNatExpr::Constant(1) {
                return None;
            }
            let seismic_lang::checked::NativeNatExpr::Dimension(ref dim_name) = operand.rows else {
                return None;
            };
            let idx = entry.dimensions.iter().position(|d| d == dim_name)?;
            match dim_idx {
                None => dim_idx = Some(idx),
                Some(prev) if prev != idx => return None,
                Some(_) => {}
            }
        }
        dim_idx
    });
    let compute_launches = implementation
        .launches
        .iter()
        .enumerate()
        .filter(|(idx, launch)| {
            !launch.staging
                && implementation
                    .formation
                    .as_ref()
                    .is_none_or(|f| *idx != f.launch as usize)
        })
        .count();
    let smt_single_row_dim = implementation
        .launches
        .iter()
        .enumerate()
        .map(|(idx, launch)| {
            let eligible = compute_launches == 1
                && !launch.staging
                && launch.grid.is_none()
                && workers[idx] == 0
                && implementation
                    .formation
                    .as_ref()
                    .is_some_and(|f| idx != f.launch as usize);
            eligible.then_some(formation_row_dim).flatten()
        })
        .collect::<Vec<_>>();
    Ok(cpu::CpuRoute {
        opened: opened.clone(),
        tier,
        launches,
        workers,
        smt_single_row_dim,
        params,
    })
}

fn entry_info(module: &CheckedModule, entry: EntryId) -> &seismic_lang::checked::EntryInfo {
    module
        .entries()
        .iter()
        .find(|candidate| candidate.id == entry)
        .expect("entry belongs to its module")
}

fn entry_name(module: &CheckedModule, entry: EntryId) -> String {
    entry_info(module, entry).name.clone()
}

fn preparation(message: impl Into<String>) -> PrepareError {
    PrepareError::Preparation(PreparationError::NativeSpecialization(message.into()))
}

fn compilation(error: seismic_native_target::NativeCompilationError) -> PrepareError {
    PrepareError::Preparation(PreparationError::NativeCompilation(error))
}

/// `entry` with the group size its launch runs, on Metal: the pipeline is
/// formed to admit that many threads, so its register allocation never lowers
/// the limit below the declared size.
fn bounded(
    dialect: abi::Dialect,
    mut entry: ProgramEntry,
    group_size: Option<[u64; 3]>,
) -> ProgramEntry {
    if matches!(dialect, abi::Dialect::Metal(_)) {
        entry.group_size = group_size.and_then(|size| {
            Some([
                u32::try_from(size[0]).ok()?,
                u32::try_from(size[1]).ok()?,
                u32::try_from(size[2]).ok()?,
            ])
        });
    }
    entry
}

/// The entry of one code variant of `kernel`: the kernel itself, or its
/// template instance for the variant's code values.
fn template_instance(kernel: &str, values: &[u64]) -> ProgramEntry {
    ProgramEntry::named(if values.is_empty() {
        kernel.to_owned()
    } else {
        format!(
            "{kernel}<{}>",
            values
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    })
}

/// The dialect of an opened Metal device's native sources: MSL with its
/// feature and device macros.
#[cfg(target_os = "macos")]
pub(crate) fn metal_dialect(opened: &crate::backends::MetalOpened) -> abi::Dialect {
    abi::Dialect::Metal(abi::MetalFeatures::of(
        opened.info().properties(),
    ))
}

/// The dialect of an opened CUDA device's native sources: CUDA C++ with its
/// device macros.
pub(crate) fn cuda_dialect(opened: &crate::backends::CudaOpened) -> abi::Dialect {
    abi::Dialect::Cuda(abi::CudaFeatures::of(
        &opened.info().properties,
    ))
}

/// One launch's program with `variants` as its entries. Every variant of a
/// launch shares its source, so tuning forms all of them in one compile and
/// preparation's single variant is served from that program. Variants that
/// differ only in a group size a backend does not form for share an entry.
fn launch_program(
    dialect: abi::Dialect,
    logical: &LogicalEntry,
    bindings: &ElementBindings,
    implementation: &NativeImplementation,
    specialization: &NativeSpecialization,
    asset: seismic_lang::checked::NativeAsset<'_>,
    ordinal: usize,
    variants: &[plan::LaunchVariant],
) -> ProgramSource {
    let kernel = &implementation.launches[ordinal].kernel;
    let mut entries = Vec::<ProgramEntry>::new();
    for variant in variants {
        let entry = bounded(
            dialect,
            template_instance(kernel, &variant.code),
            variant.group_size,
        );
        if !entries.contains(&entry) {
            entries.push(entry);
        }
    }
    ProgramSource {
        text: abi::render_launch_source(
            dialect,
            logical,
            bindings,
            implementation,
            specialization,
            asset,
            ordinal,
        ),
        entries,
    }
}

/// The programs of a Metal or CUDA implementation at `specialization`: one
/// per launch for launch-scoped parameters, holding `variants[launch]` as its
/// entries, else the entry's whole source with one entry per launch.
pub(crate) fn implementation_programs(
    dialect: abi::Dialect,
    logical: &LogicalEntry,
    bindings: &ElementBindings,
    implementation: &NativeImplementation,
    specialization: &NativeSpecialization,
    asset: seismic_lang::checked::NativeAsset<'_>,
    variants: &[Vec<plan::LaunchVariant>],
) -> Vec<ProgramSource> {
    if implementation.launch_scoped() {
        return (0..implementation.launches.len())
            .map(|ordinal| {
                launch_program(
                    dialect,
                    logical,
                    bindings,
                    implementation,
                    specialization,
                    asset,
                    ordinal,
                    &variants[ordinal],
                )
            })
            .collect();
    }
    let entries = implementation
        .launches
        .iter()
        .enumerate()
        .map(|(ordinal, launch)| {
            bounded(
                dialect,
                ProgramEntry::named(launch.kernel.as_str()),
                implementation.static_group_size(specialization, ordinal),
            )
        })
        .collect();
    vec![ProgramSource {
        text: abi::render_source(
            dialect,
            logical,
            bindings,
            implementation,
            specialization,
            asset,
        ),
        entries,
    }]
}

/// The program sources a device's toolchain forms `implementation` at
/// `specialization` from, and by launch the source and the entry of it the
/// launch runs: each launch's single variant, the specialization's code
/// values and static group size. A launch no call within the
/// specialization's ranges activates has no entry and no source of its own,
/// so nothing of it is formed: a backend forms a pipeline or function per
/// entry, and on some drivers that is most of the compile. The CPU backend
/// renders nothing and is never asked.
fn rendered_programs(
    device: &Arc<DeviceInner>,
    module: &CheckedModule,
    entry: EntryId,
    logical: &LogicalEntry,
    bindings: &ElementBindings,
    implementation: &OnDevice,
    specialization: &NativeSpecialization,
) -> Result<(Vec<ProgramSource>, Vec<Option<(usize, ProgramEntry)>>), PrepareError> {
    let reachable = formed_launches(implementation, specialization);
    // A whole-entry source keeps the entries of its reachable launches, and
    // each reachable launch runs its own entry of it.
    let whole = |mut source: ProgramSource| {
        let requests = source
            .entries
            .iter()
            .zip(&reachable)
            .map(|(entry, &reachable)| reachable.then(|| (0, entry.clone())))
            .collect::<Vec<_>>();
        source.entries = requests
            .iter()
            .flatten()
            .map(|(_, entry)| entry.clone())
            .collect();
        (vec![source], requests)
    };
    let asset = |backend| {
        module.native_asset(entry, backend).ok_or_else(|| {
            preparation(format!(
                "native asset of `{}` is absent from the module",
                entry_name(module, entry)
            ))
        })
    };
    let variants = (0..implementation.launches.len())
        .map(|ordinal| {
            vec![plan::LaunchVariant {
                code: plan::code_values(implementation, specialization, ordinal),
                group_size: implementation.static_group_size(specialization, ordinal),
            }]
        })
        .collect::<Vec<_>>();
    let programs = |dialect: abi::Dialect, asset: seismic_lang::checked::NativeAsset<'_>| {
        let sources = implementation_programs(
            dialect,
            logical,
            bindings,
            implementation,
            specialization,
            asset,
            &variants,
        );
        if implementation.launch_scoped() {
            // One source per launch: the reachable launches' sources, each
            // launch at its own.
            let mut kept = Vec::new();
            let requests = sources
                .into_iter()
                .zip(&reachable)
                .map(|(source, &reachable)| {
                    reachable.then(|| {
                        let request = (kept.len(), source.entries[0].clone());
                        kept.push(source);
                        request
                    })
                })
                .collect();
            (kept, requests)
        } else {
            whole(sources.into_iter().next().expect(
                "`implementation_programs` renders a whole-entry implementation as one source",
            ))
        }
    };
    match &device.kind {
        OpenedKind::Cpu(_) => unreachable!("the CPU backend renders no programs"),
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => {
            Ok(programs(metal_dialect(opened), asset(BackendName::Metal)?))
        }
        OpenedKind::Cuda(opened) => Ok(programs(cuda_dialect(opened), asset(BackendName::Cuda)?)),
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            let entries = vulkan_device_entries(
                opened,
                &entry_name(module, entry),
                implementation,
                specialization,
                &reachable,
            )?;
            // A launch not formed keeps its place by name only, and `whole`
            // drops it.
            let source = ProgramSource {
                text: abi::render_source(
                    abi::Dialect::Vulkan(opened.features()),
                    logical,
                    bindings,
                    implementation,
                    specialization,
                    asset(BackendName::Vulkan)?,
                ),
                entries: implementation
                    .launches
                    .iter()
                    .zip(entries)
                    .map(|(launch, entry)| entry.unwrap_or_else(|| ProgramEntry::named(launch.kernel.as_str())))
                    .collect(),
            };
            Ok(whole(source))
        }
    }
}

/// The programs a formation forms, rendered: what its
/// class is read from ([`ProgramFormer::class`]). Rendering depends only on
/// what is formed, so it is kept; the class is read again whenever it is
/// asked, because what is live on the device and kept by the store changes
/// with every unit's work, not only with the work of the unit asking. Units
/// whose launches render the same text share its live compiles: a class
/// kept from when another unit held such a compile read as kept after that
/// unit had given it up (a GB10 load, 2026-10-12, priced compiles that took
/// 0.45 s at nothing). Programs that cannot be rendered are classed as
/// compiled with every entry they name: forming them fails as it starts,
/// and nothing was learned of what it would have taken.
#[derive(Clone)]
pub(crate) enum Rendered {
    Sources(Vec<Keyed>),
    Unrendered(usize),
}

impl Rendered {
    /// What forming the programs on `device` does now.
    pub(crate) fn class(&self, device: &DeviceInner) -> (FormationClass, usize) {
        match self {
            Self::Sources(sources) => device.programs.class(sources),
            Self::Unrendered(entries) => (FormationClass::Compiled, *entries),
        }
    }

}

/// The programs `sources` of a launch-scoped implementation are formed
/// from, one per launch with all its variants; none on a backend without
/// launch-scoped programs.
fn launch_programs(
    device: &Arc<DeviceInner>,
    module: &CheckedModule,
    entry: EntryId,
    bindings: &ElementBindings,
    statics: &NativeSpecialization,
    implementation: &NativeImplementation,
    sources: &[plan::LaunchSource],
) -> Result<Option<Vec<ProgramSource>>, PrepareError> {
    let backend = backend_name(&device.kind);
    let dialect = match &device.kind {
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => metal_dialect(opened),
        OpenedKind::Cuda(opened) => cuda_dialect(opened),
        _ => return Ok(None),
    };
    let logical = module
        .entry(entry, bindings)
        .map_err(PrepareError::Source)?;
    let asset = module.native_asset(entry, backend).ok_or_else(|| {
        preparation(format!(
            "native asset of `{}` is absent from the module",
            entry_name(module, entry)
        ))
    })?;
    Ok(Some(
        sources
            .iter()
            .map(|source| {
                launch_program(
                    dialect,
                    &logical,
                    bindings,
                    implementation,
                    statics,
                    asset,
                    source.ordinal,
                    &source.variants,
                )
            })
            .collect(),
    ))
}

/// Form `sources` and place each launch at its entry: `requests` names, by
/// launch ordinal, the source and entry it runs (none for a launch that is
/// not formed).
fn form_launches<T: Toolchain + Sync>(
    former: &ProgramFormer<T>,
    sources: &[ProgramSource],
    requests: &[Option<(usize, ProgramEntry)>],
) -> Result<Launches<T::Program>, PrepareError>
where
    T::Program: Send + Sync,
{
    Launches::form(former, sources, requests).map_err(compilation)
}

pub(crate) fn backend_name(kind: &OpenedKind) -> BackendName {
    match kind {
        OpenedKind::Cpu(_) => BackendName::Cpu,
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => BackendName::Metal,
        OpenedKind::Cuda(_) => BackendName::Cuda,
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(_) => BackendName::Vulkan,
    }
}

impl NativePrepared {
    /// What each launch's program uses, in ordinal order: its workgroup's
    /// threads and what its backend's compiler reports
    /// ([`Toolchain::statistics`]: CUDA's function attributes, Vulkan's
    /// pipeline executable statistics); none for a launch not formed, and
    /// nothing of the CPU backend, which forms no programs.
    pub fn launch_programs(&self) -> Vec<Option<seismic_native_target::LaunchProgram>> {
        match &self.route {
            NativeRoute::Cpu(_) | NativeRoute::CompiledCpu { .. } => Vec::new(),
            #[cfg(target_os = "macos")]
            NativeRoute::Metal { launches, .. } => launches.programs::<seismic_metal::toolchain::MetalToolchain>(),
            NativeRoute::Cuda { launches, .. } => launches.programs::<seismic_cuda::toolchain::CudaToolchain>(),
            #[cfg(not(target_os = "macos"))]
            NativeRoute::Vulkan { launches, .. } => launches.programs::<seismic_vulkan::toolchain::VulkanToolchain>(),
        }
    }

    /// Hand this kernel's formed programs, chosen by tuning, to the serving
    /// preparation of its specialization on its device: serving gets its own
    /// kernel over the same programs, with fresh call state, and forms
    /// nothing.
    pub(crate) fn hand_off(&self) -> Result<(), ExecutionError> {
        self.hand_off_replacing(None)
    }

    /// Hand this kernel off as its tuning unit's choice in place of
    /// `previous`, the unit's choice until now. A unit's handoff is its one
    /// current published choice: under one hold of the device's lock the
    /// previous handoff is withdrawn with its device allocation and this
    /// one takes its place, so no handoff that serving will never take is
    /// left on the device.
    pub(crate) fn hand_off_replacing(
        &self,
        previous: Option<&NativePrepared>,
    ) -> Result<(), ExecutionError> {
        let scalars = ScalarSlots::allocate(&self.public_device, self.scalar_words())?;
        let served = NativeHandoff {
            scalars,
            artifact: self.artifact.clone(),
            route: self.route.served(),
        };
        let mut chosen = self
            .public_device
            .chosen
            .lock()
            .expect("chosen-kernel lock is never poisoned");
        if let Some(previous) = previous {
            chosen.remove(&previous.handoff);
        }
        chosen.insert(self.handoff.clone(), served);
        Ok(())
    }

    /// This kernel's formed programs, held apart from the kernel: while
    /// they are held, forming its specialization again forms nothing, and
    /// none of the kernel's call state (its scalar slots and scratch) is
    /// kept with them.
    pub(crate) fn programs(&self) -> HeldPrograms {
        HeldPrograms(Box::new(self.route.clone()))
    }

    /// Form each launch in `sources` with all its code variants, one
    /// program per launch, and hold the programs, so that each
    /// specialization a tuning run assembles from them while they are held
    /// forms nothing. Backends without launch-scoped programs hold none.
    pub(crate) fn hold_launch_variants(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        bindings: &ElementBindings,
        statics: &NativeSpecialization,
        implementation: &NativeImplementation,
        sources: &[plan::LaunchSource],
    ) -> Result<HeldPrograms, PrepareError> {
        let Some(programs) = launch_programs(
            device,
            module,
            entry,
            bindings,
            statics,
            implementation,
            sources,
        )?
        else {
            return Ok(HeldPrograms(Box::new(())));
        };
        Ok(HeldPrograms(match &device.programs {
            #[cfg(target_os = "macos")]
            crate::backends::DevicePrograms::Metal { metal } => {
                Box::new(metal.form(&programs).map_err(compilation)?)
            }
            crate::backends::DevicePrograms::Cuda { cuda, .. } => {
                Box::new(cuda.form(&programs).map_err(compilation)?)
            }
            _ => unreachable!("only Metal and CUDA form launch-scoped programs"),
        }))
    }

    /// The programs [`NativePrepared::hold_launch_variants`] of `sources`
    /// forms, what its class is read from ([`Rendered`]). A formation that
    /// cannot be rendered names every variant of its launches.
    pub(crate) fn launch_variants_rendered(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        bindings: &ElementBindings,
        statics: &NativeSpecialization,
        implementation: &NativeImplementation,
        sources: &[plan::LaunchSource],
    ) -> Rendered {
        match launch_programs(
            device,
            module,
            entry,
            bindings,
            statics,
            implementation,
            sources,
        ) {
            Ok(programs) => Rendered::Sources(device.programs.keyed(programs.unwrap_or_default())),
            Err(_) => Rendered::Unrendered(
                sources
                    .iter()
                    .map(|source| source.variants.len())
                    .max()
                    .unwrap_or(0),
            ),
        }
    }

    /// The programs [`NativePrepared::prepare_implementation`] of
    /// `specialization` forms, what its class is read from ([`Rendered`]):
    /// none on the CPU backend, which compiles nothing at run time.
    pub(crate) fn implementation_rendered(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        logical: &LogicalEntry,
        bindings: &ElementBindings,
        specialization: &NativeSpecialization,
        implementation: &NativeImplementation,
    ) -> Rendered {
        if matches!(device.kind, OpenedKind::Cpu(_)) {
            return Rendered::Sources(Vec::new());
        }
        let implementation = on_device(device, implementation.clone());
        let specialization = implementation.with_owned_defaults(specialization.clone());
        match rendered_programs(
            device,
            module,
            entry,
            logical,
            bindings,
            &implementation,
            &specialization,
        ) {
            Ok((sources, _)) => Rendered::Sources(device.programs.keyed(sources)),
            Err(_) => Rendered::Unrendered(implementation.launches.len()),
        }
    }

    /// Form the entry's native implementation for `device`'s backend.
    /// `cpu` carries the compiled CPU launch functions when the build
    /// generated them.
    pub(crate) fn prepare(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        bindings: ElementBindings,
        specialization: NativeSpecialization,
        cpu: Option<&'static CpuNativeKernels>,
    ) -> Result<Arc<Self>, PrepareError> {
        let backend = backend_name(&device.kind);
        let implementation = module
            .native_implementation(entry, backend)
            .cloned()
            .ok_or_else(|| preparation(no_implementation(&entry_name(module, entry), backend)))?;
        let logical = Arc::new(
            module
                .entry(entry, &bindings)
                .map_err(PrepareError::Source)?,
        );
        Self::prepare_implementation(
            device,
            module,
            entry,
            &logical,
            bindings,
            specialization,
            cpu,
            implementation,
        )
    }

    /// Form `implementation` of the entry, which may differ from the
    /// module's declaration in its parameter domains only (a tuning
    /// survey's widened domains).
    /// `logical` is the entry at `bindings`, built once by the caller for
    /// every configuration it forms.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_implementation(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        logical: &Arc<LogicalEntry>,
        bindings: ElementBindings,
        specialization: NativeSpecialization,
        cpu: Option<&'static CpuNativeKernels>,
        implementation: NativeImplementation,
    ) -> Result<Arc<Self>, PrepareError> {
        let backend = backend_name(&device.kind);
        let name = entry_name(module, entry);
        let refused = |refusal: Refusal| preparation(refusal.message(&name, backend));
        let implementation = on_device(device, implementation)
            .at_elements(&bindings)
            .ok_or_else(|| refused(Refusal::Elements))?;
        let specialization = specialized(
            &implementation,
            backend,
            &entry_info(module, entry).dimensions,
            specialization,
            cpu,
        )
        .map_err(refused)?;
        let handoff = NativeHandoffKey::new(module, entry, logical, &specialization, backend, cpu);
        // A specialization tuning already formed and chose is served as
        // formed: it is never formed twice.
        let handed_off = device
            .chosen
            .lock()
            .expect("chosen-kernel lock is never poisoned")
            .remove(&handoff);
        let schema = logical.schema();
        let statics = implementation
            .statics
            .iter()
            .map(|dimension| {
                let symbol = schema
                    .dimensions()
                    .iter()
                    .find(|candidate| &candidate.name == dimension)
                    .expect("checked static names an entry dimension")
                    .symbol;
                let value = specialization
                    .static_value(dimension)
                    .expect("validated specialization fixes every static dimension");
                (dimension.clone(), symbol, value)
            })
            .collect::<Vec<_>>();
        let invocation = InvocationContract::compile_entry(&logical);
        let results = schema
            .results()
            .iter()
            .map(|result| match &result.kind {
                ResultKind::Tensor {
                    representation,
                    axes,
                } => NativeResult::Tensor {
                    representation: *representation,
                    axes: axes
                        .iter()
                        .map(|axis| logical.arena().compile_nat(*axis))
                        .collect(),
                },
                ResultKind::Scalar(dtype) => NativeResult::Scalar(*dtype),
                ResultKind::Index { .. } => NativeResult::Index,
                ResultKind::Range { .. } => NativeResult::Range,
            })
            .collect::<Vec<_>>();
        let abi = abi::PreparedAbi::from_legacy(&implementation);
        let words = abi::native_word_count(schema, &abi);
        let scalar_words = abi::scalar_word_count(schema);
        let rendered = || {
            rendered_programs(
                device,
                module,
                entry,
                logical,
                &bindings,
                &implementation,
                &specialization,
            )
        };
        let form = || -> Result<_, PrepareError> {
            let mut digest = Sha256::new();
            let (route, toolchain) = match &device.kind {
                OpenedKind::Cpu(opened) => {
                    let kernels =
                        cpu.expect("a CPU specialization is formed with its CPU native functions");
                    let route = cpu_route(
                        opened,
                        &name,
                        kernels,
                        &implementation,
                        &specialization,
                        &bindings,
                        entry_info(module, entry),
                    )?;
                    digest.update(kernels.digest.as_bytes());
                    let toolchain = format!(
                        "cpu;{};{};{}",
                        std::env::consts::ARCH,
                        route.tier.name(),
                        seismic_native_cpu::VERSION
                    );
                    (NativeRoute::Cpu(route), toolchain)
                }
                #[cfg(target_os = "macos")]
                OpenedKind::Metal(opened) => {
                    let slots = abi::buffer_slots(schema, &abi);
                    if slots > seismic_metal::DIRECT_BUFFER_SLOTS {
                        return Err(PrepareError::Preparation(
                            PreparationError::NativeBufferSlots {
                                entry: name.clone(),
                                slots,
                                limit: seismic_metal::DIRECT_BUFFER_SLOTS,
                            },
                        ));
                    }
                    if words * 8 > seismic_metal::DIRECT_WORD_BYTES_LIMIT {
                        return Err(preparation(format!(
                            "`{name}` needs {} argument bytes, beyond Metal's setBytes limit",
                            words * 8
                        )));
                    }
                    let (sources, requests) = rendered()?;
                    let former = device.programs.metal();
                    let launches = form_launches(former, &sources, &requests)?;
                    launches.identify(&mut digest);
                    (
                        NativeRoute::Metal {
                            opened: opened.clone(),
                            launches,
                        },
                        former.toolchain().identity().material.clone(),
                    )
                }
                OpenedKind::Cuda(opened) => {
                    let (sources, requests) = rendered()?;
                    let former = device.programs.cuda();
                    let launches = form_launches(former, &sources, &requests)?;
                    launches.identify(&mut digest);
                    // Measurements depend on the driver the CUBIN runs under.
                    let toolchain = format!(
                        "{};driver {}",
                        former.toolchain().identity().material,
                        opened.info().driver_api.0
                    );
                    (
                        NativeRoute::Cuda {
                            opened: opened.clone(),
                            launches,
                        },
                        toolchain,
                    )
                }
                #[cfg(not(target_os = "macos"))]
                OpenedKind::Vulkan(opened) => {
                    let (sources, requests) = rendered()?;
                    let former = device.programs.vulkan();
                    let launches = form_launches(former, &sources, &requests)?;
                    launches.identify(&mut digest);
                    (
                        NativeRoute::Vulkan {
                            opened: opened.clone(),
                            launches,
                        },
                        former.toolchain().identity().material.clone(),
                    )
                }
            };
            let bindings_text = bindings
                .iter()
                .map(|(parameter, representation)| {
                    format!(
                        "{parameter}={}",
                        seismic_lang::registry::representation_info(representation).name
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let artifact = NativeArtifactIdentity(format!(
                "{};{name};{bindings_text};{specialization:?};{};{toolchain}",
                backend.as_str(),
                crate::telemetry::hex(&digest.finalize())
            ));
            Ok((route, artifact))
        };
        // S10: tensor parameters whose extents are static render constant
        // canonical strides, so binding them requires those strides.
        let canonical_parameters = abi::static_geometry(&logical, &specialization)
            .parameters
            .into_iter()
            .enumerate()
            .filter_map(|(ordinal, fixed)| {
                fixed
                    .and_then(|fixed| fixed.strides)
                    .map(|strides| (ordinal, strides))
            })
            .collect();
        let (route, artifact, scalars) = if let Some(formed) = handed_off {
            (formed.route, formed.artifact, formed.scalars)
        } else {
            let (route, artifact) = form()?;
            let scalars = ScalarSlots::allocate(device, scalar_words).map_err(|error| {
                PrepareError::Preparation(PreparationError::NativeScalarSlotAllocation(
                    error.to_string(),
                ))
            })?;
            (route, artifact, scalars)
        };
        let buffer_writes = abi::buffer_writes(logical.schema(), &abi);
        let host_writes = abi::host_writes(logical.schema(), &abi);
        let bound = abi::bound(logical.schema(), &abi);
        let records: Vec<Vec<bool>> = (0..abi.launches.len())
            .map(|launch| abi::records(logical.schema(), &abi, launch))
            .collect();
        let conditions: Vec<Vec<(usize, u64, seismic_lang::checked::Encoded)>> = implementation
            .launches
            .iter()
            .map(|launch| {
                launch
                    .conditions
                    .iter()
                    .map(|condition| {
                        let word = abi::tensor_buffer(logical.schema(), &condition.word)
                            .expect("a checked launch condition is a tensor parameter");
                        (word, condition.index, condition.encoded)
                    })
                    .collect()
            })
            .collect();
        let implementation = implementation.into_implementation();
        let execution_digest = compute_authored_execution_digest(
            &artifact.0,
            &implementation.launches,
            implementation.repeat.as_ref(),
            &implementation.scratch,
            &records,
            &conditions,
        );
        Ok(Arc::new(Self {
            name,
            device: device.kind.identity(),
            public_device: device.clone(),
            parameters: logical.parameter_shapes(),
            handoff,
            invocation,
            abi,
            specialization,
            statics,
            canonical_parameters,
            activation: bindings.get(OPERAND_ACTIVATION),
            buffer_writes,
            host_writes,
            bound,
            records,
            conditions,
            results,
            scalars,
            artifact,
            execution_digest,
            compiled_artifact: None,
            compiled_dispatches: Vec::new(),
            protocol_plan: crate::compile_bridge::CompiledStepProtocolPlan::default(),
            origin_aligned_16b_buffers: Vec::new(),
            contiguous_layout_buffers: Vec::new(),
            decoded_weight_fits_f16_buffers: Vec::new(),
            ring_slot_layout_buffers: Vec::new(),
            route,
        }))
    }

    /// Compile a checked [`LogicalEntry`] through the 4-layer compiler
    /// (`compile_bridge::form_compiled_logical_entry`), form its backend
    /// artifact through `device`'s [`ProgramFormer`], and assemble a
    /// [`NativePrepared`] ready for [`NativeGraphDraft`](graph::NativeGraphDraft)
    /// binding alongside its immutable [`CompiledArtifact`](seismic_schedule::CompiledArtifact).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_from_logical_entry(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        logical: &LogicalEntry,
        specialization: &NativeSpecialization,
        admit: seismic_loop_ir::AdmitContract,
        batch_m: u32,
        options: &seismic_schedule::ScheduleProgramOptions,
        lowering_ctx: &seismic_codegen::lower::LoweringContext,
    ) -> Result<(Arc<Self>, seismic_schedule::CompiledArtifact), PrepareError> {
        // Never scrape dimension values by parameter name ("M"/"N"/"K"/"D"/"HD"/"DH")
        // from `specialization`: `try_lift_entry_with_statics` already substitutes
        // every static dimension into each tensor's IR extents and loop bounds, and
        // codegen derives structural vector/head dimensions directly from IR.
        let mut effective_lowering_ctx = lowering_ctx.clone();
        let declared_records =
            Self::populate_declared_record_ports(device, logical, &mut effective_lowering_ctx);

        let formed = crate::compile_bridge::form_compiled_logical_entry_with_statics(
            device,
            logical,
            admit,
            batch_m,
            options,
            &effective_lowering_ctx,
            specialization.statics(),
        )
        .map_err(|err| preparation(err.to_string()))?;

        Self::assemble_from_formed(
            device,
            module,
            entry,
            logical,
            specialization,
            declared_records,
            formed,
        )
    }

    pub(crate) fn populate_declared_record_ports(
        device: &Arc<DeviceInner>,
        logical: &LogicalEntry,
        lowering_ctx: &mut seismic_codegen::lower::LoweringContext,
    ) -> Vec<seismic_lang::checked::RecordPort> {
        let streams_records = !matches!(device.kind, OpenedKind::Cpu(_));
        let declared_records: Vec<seismic_lang::checked::RecordPort> = logical
            .records()
            .iter()
            .filter(|port| {
                streams_records || !matches!(port, seismic_lang::checked::RecordPort::Result(_))
            })
            .cloned()
            .collect();
        for port in &declared_records {
            match port {
                seismic_lang::checked::RecordPort::Parameter(name) => {
                    lowering_ctx.abi.record_param_names.insert(name.clone());
                }
                seismic_lang::checked::RecordPort::Result(ordinal) => {
                    lowering_ctx.abi.record_result_ordinals.insert(*ordinal);
                }
            }
        }
        declared_records
    }

    /// Form the exact retained candidate identified by `token` in `candidates`
    /// without recompiling, after verifying domain binding (including declared
    /// record-port ABI) and `satisfies_contract`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_from_selected_candidate(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        logical: &LogicalEntry,
        specialization: &NativeSpecialization,
        candidates: &crate::compile_bridge::CompiledCandidateSet,
        token: seismic_lang::precision::CandidateToken,
        batch_m: u32,
    ) -> Result<(Arc<Self>, seismic_schedule::CompiledArtifact), PrepareError> {
        candidates
            .verify_domain_for_device(device, logical, batch_m, specialization.statics())
            .map_err(|err| preparation(err.to_string()))?;
        let Some(selected) = candidates.resolve(&token) else {
            return Err(preparation(format!(
                "unknown candidate token {}",
                token.id()
            )));
        };
        let mut expected_ctx = selected.lowering_ctx.clone();
        expected_ctx.abi.record_param_names.clear();
        expected_ctx.abi.record_result_ordinals.clear();
        let declared_records =
            Self::populate_declared_record_ports(device, logical, &mut expected_ctx);
        let entry_name = logical.program().family(logical.program().root()).name();
        candidates
            .verify_abi_digest(
                crate::compile_bridge::digest_candidate_abi(&expected_ctx.abi),
                entry_name,
            )
            .map_err(|err| preparation(err.to_string()))?;

        let formed = crate::compile_bridge::form_selected_candidate(
            device,
            logical,
            candidates,
            token,
            batch_m,
            specialization.statics(),
        )
        .map_err(|err| preparation(err.to_string()))?;

        Self::assemble_from_formed(
            device,
            module,
            entry,
            logical,
            specialization,
            declared_records,
            formed,
        )
    }

    fn assemble_from_formed(
        device: &Arc<DeviceInner>,
        module: &CheckedModule,
        entry: EntryId,
        logical: &LogicalEntry,
        specialization: &NativeSpecialization,
        declared_records: Vec<seismic_lang::checked::RecordPort>,
        formed: crate::compile_bridge::FormedCompiledLogicalEntry,
    ) -> Result<(Arc<Self>, seismic_schedule::CompiledArtifact), PrepareError> {
        let schema = logical.schema();
        let statics: Vec<(String, seismic_lang::expr::SymbolId, u64)> = schema
            .dimensions()
            .iter()
            .filter_map(|dim| {
                specialization
                    .static_value(&dim.name)
                    .map(|value| (dim.name.clone(), dim.symbol, value))
            })
            .collect();
        let abi = abi::PreparedAbi::from_formed(&formed, declared_records);

        let words = abi::native_word_count(schema, &abi);
        let scalar_words = abi::scalar_word_count(schema);
        #[cfg(target_os = "macos")]
        if matches!(device.kind, OpenedKind::Metal(_)) {
            let slots = abi::buffer_slots(schema, &abi);
            if slots > seismic_metal::DIRECT_BUFFER_SLOTS {
                return Err(PrepareError::Preparation(
                    PreparationError::NativeBufferSlots {
                        entry: formed.compiled.entry_name.clone(),
                        slots,
                        limit: seismic_metal::DIRECT_BUFFER_SLOTS,
                    },
                ));
            }
            if words * 8 > seismic_metal::DIRECT_WORD_BYTES_LIMIT {
                return Err(preparation(format!(
                    "`{}` needs {} argument bytes, beyond Metal's setBytes limit",
                    formed.compiled.entry_name,
                    words * 8
                )));
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = words;

        let scalars = ScalarSlots::allocate(device, scalar_words).map_err(|error| {
            PrepareError::Preparation(PreparationError::NativeScalarSlotAllocation(
                error.to_string(),
            ))
        })?;

        let results = schema
            .results()
            .iter()
            .map(|result| match &result.kind {
                ResultKind::Tensor {
                    representation,
                    axes,
                } => NativeResult::Tensor {
                    representation: *representation,
                    axes: axes
                        .iter()
                        .map(|axis| logical.arena().compile_nat(*axis))
                        .collect(),
                },
                ResultKind::Scalar(dtype) => NativeResult::Scalar(*dtype),
                ResultKind::Index { .. } => NativeResult::Index,
                ResultKind::Range { .. } => NativeResult::Range,
            })
            .collect::<Vec<_>>();

        let entry_ordinal = module
            .entries()
            .iter()
            .position(|candidate| candidate.id == entry)
            .expect("entry belongs to its module");
        let handoff = NativeHandoffKey {
            subject: logical.program().subject().clone(),
            entry: entry_ordinal,
            specialization: specialization.clone(),
            asset: Some(Arc::from(formed.artifact_identity.0.as_str())),
            cpu_digest: None,
        };

        let buffer_writes = abi::buffer_writes(schema, &abi);
        let host_writes = abi::host_writes(schema, &abi);
        let bound = abi::bound(schema, &abi);
        let records: Vec<Vec<bool>> = (0..abi.launches.len())
            .map(|launch| abi::records(schema, &abi, launch))
            .collect();
        let conditions = vec![Vec::new(); abi.launches.len()];

        let execution_digest = {
            use sha2::Digest;
            let mut h = sha2::Sha256::new();
            h.update(b"native-formed-execution-v1\0");
            h.update((formed.artifact_identity.0.len() as u64).to_le_bytes());
            h.update(formed.artifact_identity.0.as_bytes());
            crate::compile_bridge::hash_compiled_execution_semantics(&mut h, &formed.compiled);
            crate::compile_bridge::hash_protocol_plan(&mut h, &formed.protocol_plan);
            h.update((records.len() as u64).to_le_bytes());
            for launch_rec in &records {
                h.update((launch_rec.len() as u64).to_le_bytes());
                for &is_rec in launch_rec {
                    h.update([u8::from(is_rec)]);
                }
            }
            crate::telemetry::hex(&h.finalize())
        };

        let route = match formed.route {
            #[cfg(target_os = "macos")]
            crate::compile_bridge::FormedCompiledRoute::Metal { opened, launches } => {
                NativeRoute::Metal { opened, launches }
            }
            crate::compile_bridge::FormedCompiledRoute::Cuda { opened, launches } => {
                NativeRoute::Cuda { opened, launches }
            }
            #[cfg(not(target_os = "macos"))]
            crate::compile_bridge::FormedCompiledRoute::Vulkan { opened, launches } => {
                NativeRoute::Vulkan { opened, launches }
            }
            crate::compile_bridge::FormedCompiledRoute::Cpu { opened, launches } => {
                NativeRoute::CompiledCpu { opened, launches }
            }
        };

        let compiled_artifact = Arc::clone(&formed.compiled_artifact);
        let compiled_dispatches = formed
            .launches
            .iter()
            .map(|launch| launch.dispatch.clone())
            .collect();

        // Owner 2 (Runtime Bind): merge mandatory `BindRequirement::RingSlotLayout`
        // from the compiled entry with every `&await` (`PortBinding::Awaited`)
        // tensor parameter so BOTH direct and graph bind discharge contiguity,
        // 8-byte origin alignment, and minimum byte length on the bound view.
        let mut ring_slot_map = std::collections::BTreeMap::new();
        for &req in &formed.compiled.ring_slot_layout_requirements {
            ring_slot_map.insert(req.ordinal, req);
        }
        let mut contiguous_layout_buffers = formed.compiled.contiguous_layout_ordinals.clone();
        let mut schema_buf_ord = 0usize;
        for param in logical.schema().parameters() {
            if matches!(param.kind, ParameterKind::Tensor { .. }) {
                if param.binding == seismic_lang::entry::PortBinding::Awaited {
                    if !contiguous_layout_buffers.contains(&schema_buf_ord) {
                        contiguous_layout_buffers.push(schema_buf_ord);
                    }
                    ring_slot_map
                        .entry(schema_buf_ord)
                        .and_modify(|cur| {
                            cur.align_bytes = cur.align_bytes.max(8);
                            cur.contiguous = true;
                        })
                        .or_insert(crate::compile_bridge::RingSlotBindRequirement {
                            ordinal: schema_buf_ord,
                            align_bytes: 8,
                            contiguous: true,
                            min_bytes: 0,
                        });
                }
                schema_buf_ord += 1;
            }
        }
        let ring_slot_layout_buffers: Vec<_> = ring_slot_map.into_values().collect();

        let prepared = Arc::new(Self {
            name: formed.compiled.entry_name.clone(),
            device: device.kind.identity(),
            public_device: device.clone(),
            parameters: logical.parameter_shapes(),
            handoff,
            invocation: InvocationContract::compile_entry(logical),
            abi,
            specialization: specialization.clone(),
            statics,
            canonical_parameters: Vec::new(),
            activation: None,
            buffer_writes,
            host_writes,
            bound,
            records,
            conditions,
            results,
            scalars,
            artifact: formed.artifact_identity,
            execution_digest,
            compiled_artifact: Some(Arc::clone(&compiled_artifact)),
            compiled_dispatches,
            protocol_plan: formed.protocol_plan,
            origin_aligned_16b_buffers: formed.compiled.origin_aligned_16b_ordinals.clone(),
            contiguous_layout_buffers,
            decoded_weight_fits_f16_buffers: formed.compiled.decoded_weight_fits_f16_ordinals.clone(),
            ring_slot_layout_buffers,
            route,
        });

        Ok((prepared, (*compiled_artifact).clone()))
    }

    pub(crate) fn abi(&self) -> &abi::PreparedAbi {
        &self.abi
    }

    /// The element bound to its activation parameter
    /// ([`OPERAND_ACTIVATION`]), where the entry has one.
    pub(crate) fn activation(&self) -> Option<RepresentationId> {
        self.activation
    }

    /// Whether a launch reads its grid from tensor parameter `ordinal`
    /// (`NativeLaunch::grid`): one binding no slab view may take.
    pub(crate) fn reads_grid(&self, ordinal: usize) -> bool {
        let name = &self.schema().parameters()[ordinal].name;
        self.abi.launches.iter().any(|launch| {
            matches!(&launch.grid, Some(seismic_lang::checked::LaunchGrid::Parameter(grid)) if grid == name)
        })
    }

    /// Whether tensor parameter `ordinal` is a slab port (`&slab`), whose
    /// binding the kernel reads as a slab address table.
    pub(crate) fn addresses_slab(&self, ordinal: usize) -> bool {
        self.schema().parameters()[ordinal].binding.is_slab()
    }

    /// Whether a launch writes buffer `buffer` (ABI order), or its host
    /// rewrites it once it sees the launch: what its hazards order it as
    /// and what binding keeps apart from its other buffers
    /// ([`crate::api::tensor::exclusive_pairs`]).
    pub(crate) fn writes(&self, buffer: usize) -> bool {
        self.buffer_writes[buffer] || self.host_writes[buffer]
    }

    /// The buffers the kernel's argument table binds: every one but its
    /// host ports.
    pub(crate) fn bound_buffers(&self) -> usize {
        self.bound.iter().filter(|&&bound| bound).count()
    }

    /// `buffers`, one per buffer in ABI order, as the kernel's argument
    /// table binds them (without its host ports), appended to `into`.
    pub(crate) fn bind<T>(&self, buffers: impl IntoIterator<Item = T>, into: &mut Vec<T>) {
        into.extend(
            buffers
                .into_iter()
                .zip(&self.bound)
                .filter_map(|(buffer, bound)| bound.then_some(buffer)),
        );
    }

    /// The host-written launch conditions launch `ordinal` declares
    /// (`NativeLaunch::conditions`): each ABI buffer, its
    /// word and the value the launch is encoded under.
    pub(crate) fn conditions(&self, ordinal: usize) -> &[(usize, u64, seismic_lang::checked::Encoded)] {
        &self.conditions[ordinal]
    }

    /// The ABI buffers a launch condition reads a word of.
    pub(crate) fn conditioned(&self) -> impl Iterator<Item = usize> + '_ {
        self.conditions.iter().flatten().map(|&(buffer, _, _)| buffer)
    }

    /// The position in the kernel's argument table of ABI buffer `buffer`,
    /// a bound one.
    fn argument(&self, buffer: usize) -> usize {
        self.bound[..buffer].iter().filter(|bound| **bound).count()
    }
    pub(crate) fn specialization(&self) -> &NativeSpecialization {
        &self.specialization
    }
    pub(crate) fn artifact(&self) -> &NativeArtifactIdentity {
        &self.artifact
    }
    /// Complete formed-execution identity digest covering compiled/authored
    /// launch code, dispatch geometry (`DispatchGrid`/block/dynamic SMEM),
    /// protocol steps (`in_dispatch_wait`/host wait placement), and bind
    /// obligations (`BindRequirement`s / record-port ABI).
    pub(crate) fn artifact_execution_digest(&self) -> &str {
        &self.execution_digest
    }
    /// Immutable Lifetime-1 [`CompiledArtifact`](seismic_schedule::CompiledArtifact)
    /// retained through bind -> issue -> retire when prepared via the 4-layer
    /// compiler.
    pub fn compiled_artifact(&self) -> Option<&seismic_schedule::CompiledArtifact> {
        self.compiled_artifact.as_deref()
    }
    /// Shared handle to the retained [`CompiledArtifact`](seismic_schedule::CompiledArtifact),
    /// when prepared via the 4-layer compiler.
    pub fn compiled_artifact_arc(&self) -> Option<&Arc<seismic_schedule::CompiledArtifact>> {
        self.compiled_artifact.as_ref()
    }
    /// Typed per-launch dispatch descriptors resolved from the retained
    /// [`CompiledArtifact`](seismic_schedule::CompiledArtifact).
    pub fn launch_dispatches(&self) -> &[crate::compile_bridge::NativeLaunchDispatch] {
        &self.compiled_dispatches
    }
    /// Validated host-device and split-phase page-prefetch protocol plan
    /// lowered from the retained [`CompiledArtifact`](seismic_schedule::CompiledArtifact)'s
    /// [`StepGraph`](seismic_schedule::StepGraph).
    pub fn protocol_plan(&self) -> &crate::compile_bridge::CompiledStepProtocolPlan {
        &self.protocol_plan
    }
    /// Whether this prepared kernel parks for a host answer, either via its
    /// checked schema (`&awaited` port) or via a lowered `StepNode::HostWait`.
    pub(crate) fn parks(&self) -> bool {
        self.schema().parks() || self.protocol_plan.requires_host_park()
    }
    /// External ABI buffer ordinals requiring 16-byte runtime origin alignment
    /// (`byte_offset % 16 == 0`) for 4-layer compiled kernels.
    pub(crate) fn origin_aligned_16b_buffers(&self) -> &[usize] {
        &self.origin_aligned_16b_buffers
    }
    /// External ABI buffer ordinals requiring canonical row-major contiguous
    /// strides (`BindRequirement::ContiguousLayout`) for 4-layer compiled kernels.
    pub(crate) fn contiguous_layout_buffers(&self) -> &[usize] {
        &self.contiguous_layout_buffers
    }
    /// External ABI buffer ordinals requiring decoded weights to fit in finite
    /// FP16 (`BindRequirement::DecodedWeightFitsF16`) for 4-layer compiled kernels.
    pub(crate) fn decoded_weight_fits_f16_buffers(&self) -> &[usize] {
        &self.decoded_weight_fits_f16_buffers
    }
    /// Mandatory ring-slot physical view requirements (`BindRequirement::RingSlotLayout`)
    /// enforced at direct and graph bind.
    pub(crate) fn ring_slot_layout_buffers(
        &self,
    ) -> &[crate::compile_bridge::RingSlotBindRequirement] {
        &self.ring_slot_layout_buffers
    }
    pub(crate) fn schema(&self) -> &CallSchema {
        self.parameters.schema()
    }
    /// Device storage this prepared implementation holds for its calls: its
    /// scalar-result slots, none without scalar results. A standalone call's
    /// scratch is its own, released when the call ends.
    pub(crate) fn scalar_result_bytes(&self) -> u64 {
        self.scalars.as_ref().map_or(0, ScalarSlots::bytes)
    }

    /// The words of its scalar results.
    fn scalar_words(&self) -> usize {
        self.scalars.as_ref().map_or(0, |scalars| scalars.words)
    }

    /// Its scalar-result slots, as a launch binds them: none for an entry
    /// without scalar results.
    pub(crate) fn scalar_slots(&self) -> Option<&Arc<Allocation>> {
        self.scalars.as_ref().map(|scalars| &scalars.slots)
    }
    pub(crate) fn result_count(&self) -> u32 {
        u32::try_from(self.results.len()).expect("native result ordinal space exhausted")
    }

    /// Validate arguments against the checked contract and the fixed static
    /// dimensions.
    pub(crate) fn validate(
        &self,
        arguments: &[ArgumentValue],
    ) -> Result<InvocationValues, CallError> {
        let values = validate_invocation(&self.invocation, self.device, arguments)
            .map_err(CallError::Invocation)?;
        for (dimension, symbol, expected) in &self.statics {
            match values.get(*symbol) {
                Some(SymbolValue::Nat(actual)) if actual == (*expected).into() => {}
                Some(SymbolValue::Nat(actual)) => {
                    return Err(CallError::Invocation(InvocationError::StaticDimension {
                        dimension: dimension.clone(),
                        expected: *expected,
                        actual,
                    }));
                }
                _ => panic!("validated invocation omitted a native static dimension"),
            }
        }
        for (ordinal, strides) in &self.canonical_parameters {
            let ArgumentValue::Tensor(tensor) = &arguments[*ordinal] else {
                panic!("validated invocation bound a non-tensor to a tensor parameter")
            };
            if &tensor.strides != strides {
                return Err(CallError::Invocation(
                    InvocationError::NoncanonicalStaticTensor {
                        parameter: self.schema().parameters()[*ordinal].name.clone(),
                    },
                ));
            }
        }
        Ok(values)
    }

    fn dimension(&self, values: &InvocationValues, name: &str) -> Option<u64> {
        let symbol = self
            .schema()
            .dimensions()
            .iter()
            .find(|dimension| dimension.name == name)?
            .symbol;
        match values.get(symbol) {
            Some(SymbolValue::Nat(value)) => u64::try_from(value).ok(),
            _ => None,
        }
    }

    fn evaluation_error(&self, error: seismic_lang::checked::NativeEvalError) -> CallError {
        CallError::Execution(ExecutionError::SubmissionFailed(format!(
            "native expression of `{}`: {error}",
            self.name
        )))
    }

    fn evaluate(
        &self,
        expression: &NativeNatExpr,
        values: &InvocationValues,
        launch: Option<usize>,
    ) -> Result<u64, CallError> {
        self.evaluate_at(expression, &|name| self.dimension(values, name), launch)
    }

    /// `expression` where `dimension` gives the entry's dimensions.
    fn evaluate_at(
        &self,
        expression: &NativeNatExpr,
        dimension: &dyn Fn(&str) -> Option<u64>,
        launch: Option<usize>,
    ) -> Result<u64, CallError> {
        expression
            .evaluate(&|name| dimension(name), &|name| {
                launch
                    .and_then(|ordinal| self.specialization.launch_param(ordinal, name))
                    .or_else(|| self.specialization.param(name))
            })
            .map_err(|error| self.evaluation_error(error))
    }

    /// Whether a launch or scratch buffer with this `when` condition is
    /// active for one invocation.
    fn active(
        &self,
        when: &Option<NativeCondition>,
        values: &InvocationValues,
        launch: Option<usize>,
    ) -> Result<bool, CallError> {
        self.active_at(when, &|name| self.dimension(values, name), launch)
    }

    /// Whether each buffer, in ABI order, is a record port of a call that
    /// runs `launches`: the record ports of its active launches, which
    /// agree, as each buffer binds once for all of them; with none active,
    /// the first launch's.
    ///
    /// # Panics
    /// Where launches active together list different record ports: the
    /// native's declaration is wrong.
    /// Whether result `ordinal` is bound as a record port (`records (result ordinal)`).
    pub(crate) fn records_result(&self, ordinal: usize) -> bool {
        let parameter_buffers = self
            .schema()
            .parameters()
            .iter()
            .filter(|parameter| matches!(parameter.kind, ParameterKind::Tensor { .. }))
            .count();
        self.records
            .first()
            .and_then(|records| records.get(parameter_buffers + ordinal))
            .copied()
            .unwrap_or(false)
    }

    pub(crate) fn records(&self, launches: &CallLaunches) -> &[bool] {
        let mut active = launches
            .geometry
            .iter()
            .zip(&self.records)
            .filter_map(|(geometry, records)| geometry.as_ref().map(|_| records));
        let records = active.next().unwrap_or(&self.records[0]);
        assert!(
            active.all(|other| other == records),
            "launches of a native that run together list different record ports"
        );
        records
    }

    /// [`Self::active`] where `dimension` gives the entry's dimensions.
    fn active_at(
        &self,
        when: &Option<NativeCondition>,
        dimension: &dyn Fn(&str) -> Option<u64>,
        launch: Option<usize>,
    ) -> Result<bool, CallError> {
        match when {
            None => Ok(true),
            Some(condition) => condition
                .holds(&|name| dimension(name), &|name| {
                    launch
                        .and_then(|ordinal| self.specialization.launch_param(ordinal, name))
                        .or_else(|| self.specialization.param(name))
                })
                .map_err(|error| self.evaluation_error(error)),
        }
    }

    /// Geometry of every launch for one invocation, checked against the
    /// formed functions and device limits. An inactive launch is `None`:
    /// its geometry is neither evaluated nor checked.
    pub(crate) fn launches(&self, values: &InvocationValues) -> Result<CallLaunches, CallError> {
        self.launches_at(&|name| self.dimension(values, name))
    }

    /// Check the launches of a call whose dimensions are `dimensions`
    /// against the formed functions and the device limits, as
    /// [`Self::shape`] checks a call's from its arguments. A call the kernel
    /// serves at a shape no argument set at hand takes (more history
    /// segments than a tuning point's) is checked here before the kernel is
    /// chosen for it.
    pub(crate) fn admits(&self, dimensions: &BTreeMap<String, u64>) -> Result<(), CallError> {
        self.launches_at(&|name| dimensions.get(name).copied())
            .map(|_| ())
    }

    fn launches_at(
        &self,
        dimension: &dyn Fn(&str) -> Option<u64>,
    ) -> Result<CallLaunches, CallError> {
        // Only the launches a call within the ranges can activate are
        // formed, so a call outside them is refused before any launch is.
        for (name, &(low, high)) in self.specialization.ranges() {
            let actual = dimension(name).ok_or_else(|| {
                self.evaluation_error(seismic_lang::checked::NativeEvalError::Unbound(
                    name.clone(),
                ))
            })?;
            if !(low..=high).contains(&actual) {
                return Err(CallError::Invocation(InvocationError::OutsideRange {
                    dimension: name.clone(),
                    low,
                    high,
                    actual,
                }));
            }
        }
        let mut geometry = Vec::with_capacity(self.abi.launches.len());
        for (ordinal, launch) in self.abi.launches.iter().enumerate() {
            if !self.active_at(&launch.when, dimension, Some(ordinal))? {
                geometry.push(None);
                continue;
            }
            let axes = |expressions: &[NativeNatExpr; 3]| -> Result<[u64; 3], CallError> {
                Ok([
                    self.evaluate_at(&expressions[0], dimension, Some(ordinal))?,
                    self.evaluate_at(&expressions[1], dimension, Some(ordinal))?,
                    self.evaluate_at(&expressions[2], dimension, Some(ordinal))?,
                ])
            };
            let mut groups = axes(&launch.groups)?;
            let threads = axes(&launch.group_extent)?;
            let shared_bytes = self.evaluate_at(&launch.shared_bytes, dimension, Some(ordinal))?;
            let limit =
                |message: String| CallError::Execution(ExecutionError::SubmissionFailed(message));
            let participants = threads
                .iter()
                .try_fold(1u64, |product, value| product.checked_mul(*value))
                .ok_or_else(|| {
                    limit(format!("launch `{}` thread count overflows", launch.kernel))
                })?;
            match &self.route {
                NativeRoute::Cpu(_) | NativeRoute::CompiledCpu { .. } => {}
                #[cfg(target_os = "macos")]
                NativeRoute::Metal { opened, launches } => {
                    let pipeline = launches.pipeline(ordinal);
                    if participants > pipeline.max_threads_per_threadgroup() {
                        return Err(limit(format!(
                            "launch `{}` requests {participants} threads per threadgroup; the pipeline allows {}",
                            launch.kernel,
                            pipeline.max_threads_per_threadgroup()
                        )));
                    }
                    let available = opened.max_workgroup_bytes();
                    let group_bytes = shared_bytes + pipeline.static_threadgroup_bytes();
                    if group_bytes > available {
                        return Err(limit(format!(
                            "launch `{}` needs {group_bytes} threadgroup bytes; the device allows {available}",
                            launch.kernel,
                        )));
                    }
                    // `RESIDENT`: co-resident threadgroups across the device's
                    // GPU cores. Metal exposes no per-core occupancy or
                    // threadgroup-slot query, only the per-threadgroup
                    // ceilings (`maxTotalThreadsPerThreadgroup` and
                    // `maxThreadgroupMemoryLength`) that every core fits at
                    // least once. Capping the pre-halving per-core factor at 2
                    // dispatches at most one threadgroup per core (or
                    // `cores / 2` when a single group exceeds half of either
                    // ceiling), avoiding oversubscribing per-core threadgroup
                    // and barrier slots on smaller threadgroups (e.g. 64
                    // threads on Apple7/M1), while the barrier's bounded wait
                    // still catches any grid that is not co-resident.
                    if launch.resident.is_some() {
                        let cores = opened.info().properties().units.get();
                        let resident = metal_resident_groups(
                            groups[0],
                            cores,
                            pipeline.max_threads_per_threadgroup(),
                            participants,
                            available,
                            group_bytes,
                        );
                        groups = [resident, 1, 1];
                    }
                    let max_grid = opened.max_grid();
                    if let Some(axis) = (0..3).find(|axis| groups[*axis] > max_grid[*axis]) {
                        return Err(limit(format!(
                            "launch `{}` requests {} threadgroups on axis {axis}; the device allows {}",
                            launch.kernel, groups[axis], max_grid[axis]
                        )));
                    }
                }
                NativeRoute::Cuda { opened, launches } => {
                    let (module, function) = launches.launch(ordinal);
                    if participants > module.max_threads_per_block(function) {
                        return Err(limit(format!(
                            "launch `{}` requests {participants} threads per block; the function allows {}",
                            launch.kernel,
                            module.max_threads_per_block(function)
                        )));
                    }
                    let available = opened.max_workgroup_bytes();
                    if shared_bytes + module.static_shared_bytes(function) > available {
                        return Err(limit(format!(
                            "launch `{}` needs {} shared bytes; the device allows {available}",
                            launch.kernel,
                            shared_bytes + module.static_shared_bytes(function)
                        )));
                    }
                    // A written grid's blocks run as a grid-stride loop
                    // (`abi`): as many blocks as the device holds at once,
                    // never more than the grid's bound.
                    if launch.grid.is_some() {
                        let resident = module
                            .active_blocks(opened.service(), function, participants, shared_bytes)
                            .map_err(CallError::Execution)?
                            * opened.info().properties.units.get();
                        if resident == 0 {
                            return Err(limit(format!(
                                "launch `{}`: no multiprocessor holds one of its blocks",
                                launch.kernel
                            )));
                        }
                        let bound = groups.iter().product::<u64>();
                        groups = [bound.min(resident), 1, 1];
                    }
                    let max_grid = opened.max_grid();
                    if let Some(axis) = (0..3).find(|axis| groups[*axis] > max_grid[*axis]) {
                        return Err(limit(format!(
                            "launch `{}` requests {} blocks on axis {axis}; the device allows {}",
                            launch.kernel, groups[axis], max_grid[axis]
                        )));
                    }
                }
                // The workgroup size and group memory are the pipeline's,
                // checked at preparation; only the grid varies per call.
                #[cfg(not(target_os = "macos"))]
                NativeRoute::Vulkan { opened, .. } => {
                    let available = opened.service().info().limits.max_group_count;
                    if let Some(axis) = (0..3).find(|axis| groups[*axis] > available[*axis]) {
                        return Err(limit(format!(
                            "launch `{}` requests {} workgroups on axis {axis}; the device allows {}",
                            launch.kernel, groups[axis], available[axis]
                        )));
                    }
                }
            }
            let grid = launch
                .grid
                .as_ref()
                .map(|grid| abi::grid_buffer(self.schema(), &self.abi, grid));
            let barrier = launch
                .resident
                .as_ref()
                .map(|resident| abi::scratch_buffer(self.schema(), &self.abi, &resident.barrier));
            geometry.push(Some(LaunchGeometry {
                groups,
                grid,
                barrier,
                threads,
                shared_bytes,
            }));
        }
        let rounds = match &self.abi.repeat {
            None => 1,
            Some(repeat) => self.evaluate_at(&repeat.count, dimension, None)?,
        };
        Ok(CallLaunches { geometry, rounds })
    }

    /// Every scratch buffer of one invocation. An inactive buffer is charged
    /// the minimum without evaluating its size.
    pub(crate) fn scratch_needs(
        &self,
        values: &InvocationValues,
    ) -> Result<Vec<ScratchNeed>, CallError> {
        self.abi
            .scratch
            .iter()
            .map(|scratch| {
                let bytes = if self.active(&scratch.when, values, None)? {
                    self.evaluate(&scratch.bytes, values, None)?
                        .max(MINIMUM_SCRATCH_BYTES)
                } else {
                    MINIMUM_SCRATCH_BYTES
                };
                Ok(ScratchNeed::of_prepared(scratch, bytes))
            })
            .collect()
    }

    fn result_extents(
        &self,
        values: &InvocationValues,
    ) -> Result<Vec<Option<(RepresentationId, Vec<u64>)>>, CallError> {
        self.results
            .iter()
            .map(|result| match result {
                NativeResult::Tensor {
                    representation,
                    axes,
                } => Ok(Some((
                    *representation,
                    axes.iter()
                        .map(|axis| evaluate_compiled(axis, values))
                        .collect::<Result<Vec<_>, _>>()?,
                ))),
                NativeResult::Scalar(_) | NativeResult::Index | NativeResult::Range => Ok(None),
            })
            .collect()
    }

    /// The parts of one call its arguments' geometry and scalar values fix,
    /// after full contract validation: result specs, scratch sizes, argument
    /// words and launch geometry. A standalone call evaluates it per call; a
    /// sealed graph evaluates it once per node, at seal.
    pub(crate) fn shape(&self, arguments: &[ArgumentValue]) -> Result<CallShape, CallError> {
        let values = self.validate(arguments)?;
        let launches = self.launches(&values)?;
        let results = self
            .result_extents(&values)?
            .into_iter()
            .map(|result| {
                result
                    .map(|(representation, extents)| {
                        let layout = crate::layout::canonical(representation, &extents)
                            .map_err(CallError::Execution)?;
                        Ok(NativeTensorSpec {
                            representation,
                            extents,
                            strides: layout.strides,
                            byte_len: layout.byte_len,
                        })
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, CallError>>()?;
        let words = native_words(
            self.schema(),
            &self.abi,
            &self.specialization,
            arguments,
            &results,
            &values,
        )?;
        let forms = self
            .abi
            .scratch
            .iter()
            .map(|scratch| match &scratch.operand {
                Some(seismic_lang::checked::NativeOperand::Formed { pairs, formed, recipe, .. }) => {
                    let holds = |condition: &NativeCondition| self.active(&Some(condition.clone()), &values, None);
                    let code = self.evaluate(recipe, &values, None)?;
                    let recipe = seismic_lang::registry::OperandRecipe::from_code(code)
                        .unwrap_or_else(|| panic!("invalid operand recipe code {code}"));
                    Ok(Some(FormedAt { pairs: holds(pairs)?, formed: holds(formed)?, recipe }))
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>, CallError>>()?;
        Ok(CallShape {
            scratch: self.scratch_needs(&values)?,
            forms,
            results,
            words,
            launches,
        })
    }

    pub(crate) fn tensor_parameter_spec(
        &self,
        name: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativeTensorSpec, CallError> {
        let failure =
            |message: String| CallError::Execution(ExecutionError::SubmissionFailed(message));
        let shape = self
            .parameters
            .tensor_parameter_shape(name, dimensions)
            .map_err(|error| failure(error.to_string()))?;
        let layout = crate::layout::canonical(shape.representation, &shape.extents)
            .map_err(CallError::Execution)?;
        Ok(NativeTensorSpec {
            representation: shape.representation,
            extents: shape.extents,
            strides: layout.strides,
            byte_len: layout.byte_len,
        })
    }

    /// Graph nodes cannot publish scalar results: a scalar crosses a host
    /// boundary.
    pub(crate) fn validate_graph_node(&self, device: DeviceIdentity) -> Result<(), CallError> {
        if self.device != device {
            return Err(CallError::Workflow(
                crate::api::WorkflowError::NativeGraphSlotMismatch,
            ));
        }
        if self
            .results
            .iter()
            .any(|result| !matches!(result, NativeResult::Tensor { .. }))
        {
            return Err(CallError::Workflow(
                crate::api::WorkflowError::HostBoundaryRequired,
            ));
        }
        Ok(())
    }

    pub(crate) fn call(self: &Arc<Self>, charges: &crate::memory::Charges, args: EncodedArgs) -> Result<DecodedResults, CallError> {
        self.call_with(charges, args, None, Parking::Unanswered, || {})
    }

    /// A standalone call whose every awaited word already holds its answer
    /// (the host wrote it before the call), as a graph's park bound
    /// answered is (`NativeGraphBindings::set_answered`): it waits for
    /// nothing, so every backend runs it, wherever its parks are realized.
    pub(crate) fn call_answered(self: &Arc<Self>, charges: &crate::memory::Charges, args: EncodedArgs) -> Result<DecodedResults, CallError> {
        self.call_with(charges, args, None, Parking::Answered, || {})
    }

    pub(crate) fn call_into(
        self: &Arc<Self>,
        charges: &crate::memory::Charges,
        args: EncodedArgs,
        outputs: EncodedOutputs,
    ) -> Result<DecodedResults, CallError> {
        self.call_with(charges, args, Some(outputs), Parking::Unanswered, || {})
    }

    /// Enqueue multiple zero-scratch, tensor-output invocations of this native
    /// kernel onto `transfer`'s CUDA stream inside one signaled `DirectBatch`,
    /// waiting on any pending slab-adoption copies (`AdoptFence`) for all
    /// inputs and supplied outputs, ordering after `wait_fences`, validating
    /// same-device ownership, recording `BatchFence` hazards on every input
    /// and output allocation, preserving pre-issue vs possibly-issued
    /// [`transfer::TransferError`] disposition, and returning
    /// `(value, TransferSync)` for downstream stream or host consumers (or
    /// `None` when `items` is empty).
    pub(crate) fn enqueue_many_into_transfer(
        self: &Arc<Self>,
        transfer: &transfer::TransferInner,
        wait_fences: &[&transfer::TransferSync],
        items: Vec<(EncodedArgs, EncodedOutputs)>,
    ) -> Result<Option<(u64, transfer::TransferSync)>, transfer::TransferError> {
        if items.is_empty() {
            return Ok(None);
        }
        if self.scalars.is_some() {
            return Err(transfer::TransferError::RefusedBeforeIssue(
                ExecutionError::SubmissionFailed(
                    "enqueue_many_into_transfer does not support scalar-result kernels".into(),
                ),
            ));
        }
        for (args, outputs) in &items {
            transfer::TransferInner::wait_adopted_tensors(
                args.tensors().flatten().chain(outputs.tensors().iter()),
            )?;
        }
        let mut calls = Vec::with_capacity(items.len());
        for (args, outputs) in items {
            calls.push(
                self.prepare_call_inner(None, args, Some(outputs), Parking::Unanswered)
                    .map_err(|err| {
                        transfer::TransferError::RefusedBeforeIssue(
                            ExecutionError::SubmissionFailed(err.to_string()),
                        )
                    })?,
            );
        }
        let access = merge_access(calls.iter().flat_map(|call| call.access.iter().cloned()));
        let list = StandaloneCalls {
            kernel: self,
            calls: &calls,
        };
        transfer
            .enqueue_cuda_kernel_batch(
                self.public_device.device_id(),
                wait_fences,
                &access,
                |queue, value, wait_events, record_event| {
                    cuda::launch_on_transfer(queue, value, wait_events, record_event, &list)
                },
            )
            .map(Some)
    }

    pub(crate) fn call_with_commit(
        self: &Arc<Self>,
        charges: &crate::memory::Charges,
        args: EncodedArgs,
        commit: impl FnOnce(),
    ) -> Result<DecodedResults, CallError> {
        self.call_with(charges, args, None, Parking::Unanswered, commit)
    }

    pub(crate) fn standalone_scratch_bytes(&self, args: EncodedArgs) -> Result<u64, CallError> {
        let shape = self.shape(&args.values())?;
        let regions = place_scratch(&shape.scratch).1;
        Ok(regions.sync + regions.body)
    }

    /// Validate a standalone call, place its results and its scratch (in
    /// `arena`, which the calls placed together share, through its
    /// charges), and fix its executable form.
    ///
    /// # Panics
    /// Where the arena's charges are another device's.
    fn prepare_call(
        &self,
        arena: &mut ScratchArena,
        args: EncodedArgs,
        outputs: Option<EncodedOutputs>,
        parking: Parking,
    ) -> Result<NativeBoundCall, CallError> {
        self.prepare_call_inner(Some(arena), args, outputs, parking)
    }

    fn prepare_call_inner(
        &self,
        mut arena: Option<&mut ScratchArena>,
        args: EncodedArgs,
        outputs: Option<EncodedOutputs>,
        parking: Parking,
    ) -> Result<NativeBoundCall, CallError> {
        if let Some(arena) = arena.as_deref() {
            arena.charges.of_device(&self.public_device);
        }
        validate_standalone_protocol_parking(
            self.parks(),
            self.protocol_plan.has_internal_protocol_boundaries(),
            self.public_device.info().backend(),
            parking,
        )?;
        for (parameter, tensor) in self.schema().parameters().iter().zip(args.tensors()) {
            if let (ParameterKind::Tensor { access, .. }, Some(tensor)) = (&parameter.kind, tensor)
            {
                if access.writer().is_some() && tensor.is_read_only() {
                    return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                        format!(
                            "native parameter `{}` cannot write a mapped tensor",
                            parameter.name
                        ),
                    )));
                }
            }
        }
        let mut shape = self.shape(&args.values())?;
        // A call alone emits no operand: no consumer of it reads one.
        charge_emissions(&mut shape.scratch, |_| false);
        let specs = shape.results.iter().flatten().collect::<Vec<_>>();
        let supplied = outputs.map(EncodedOutputs::into_tensors);
        if let Some(outputs) = &supplied {
            if outputs.len() != specs.len() {
                return Err(CallError::Output(OutputError::Count {
                    expected: specs.len(),
                    actual: outputs.len(),
                }));
            }
        }
        let mut results = Vec::with_capacity(specs.len());
        for (index, spec) in specs.into_iter().enumerate() {
            let tensor = match &supplied {
                Some(outputs) => {
                    let tensor = outputs[index].clone();
                    validate_output(
                        index,
                        &tensor,
                        self.device,
                        spec.representation,
                        &spec.extents,
                    )?;
                    tensor
                }
                None => {
                    let arena = arena.as_deref().ok_or_else(|| {
                        CallError::Execution(ExecutionError::SubmissionFailed(
                            "zero-scratch enqueue requires caller-supplied output tensors".into(),
                        ))
                    })?;
                    Arc::new(
                        TensorInner::zeros(&arena.charges, spec.representation, &spec.extents)
                            .map_err(tensor_error)?,
                    )
                }
            };
            results.push(tensor);
        }
        let schema = self.schema();
        // Tensor parameters by schema ordinal, then results by ordinal: the
        // tensor buffers in ABI order.
        let parameters = schema
            .parameters()
            .iter()
            .enumerate()
            .filter(|(_, parameter)| matches!(parameter.kind, ParameterKind::Tensor { .. }))
            .map(|(ordinal, _)| {
                let tensor = args
                    .tensor(ordinal)
                    .expect("validated native tensor argument disappeared");
                (Ok(ordinal), tensor)
            });
        let produced = results.iter().enumerate().map(|(ordinal, tensor)| (Err(ordinal), tensor));
        let tensors: Vec<(Result<usize, usize>, &Arc<TensorInner>)> = parameters.chain(produced).collect();
        // No two of them it writes either of share a bound byte; scratch,
        // placed apart in the call's arena, never meets them.
        let reaching: Vec<Reaching<'_>> = tensors.iter().map(|&(_, tensor)| Reaching::new(tensor)).collect();
        if let Some((first, second)) = exclusive_pairs(tensors.len(), |buffer| self.writes(buffer)).find(|&(first, second)| {
            let ((_, first_tensor), (_, second_tensor)) = (tensors[first], tensors[second]);
            reaching[first].meets(0..first_tensor.byte_len(), &reaching[second], 0..second_tensor.byte_len())
        }) {
            return Err(match tensors[second].0 {
                Ok(_) => CallError::Invocation(InvocationError::IllegalAliasing {
                    first: abi::tensor_buffer_name(schema, first).to_owned(),
                    second: abi::tensor_buffer_name(schema, second).to_owned(),
                }),
                Err(result) => CallError::Output(OutputError::IllegalAliasing { result }),
            });
        }
        let (scratch, regions) = place_scratch(&shape.scratch);
        let (sync, body) = match arena.as_deref_mut() {
            Some(arena) => arena.holding(regions)?,
            None => {
                if regions.sync > 0 || regions.body > 0 {
                    return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                        "enqueue_into_transfer requires a zero-scratch kernel".into(),
                    )));
                }
                (None, None)
            }
        };

        let mut buffers = Vec::new();
        let mut slabs = Vec::new();
        let mut records = Vec::new();
        let mut representations = Vec::new();
        let mut access = collect_native_access(schema, &args);
        let record_ports = self.records(&shape.launches);
        for &(port, tensor) in &tensors {
            let name = || match port {
                Ok(ordinal) => schema.parameters()[ordinal].name.clone(),
                Err(ordinal) => format!("result {ordinal}"),
            };
            if port.is_ok_and(|ordinal| self.reads_grid(ordinal)) && tensor.is_slab_view() {
                return Err(CallError::Invocation(InvocationError::SlabGrid { parameter: name() }));
            }
            let addresses_slab = port.is_ok_and(|ordinal| self.addresses_slab(ordinal));
            if addresses_slab && !tensor.binds_slab_port() {
                return Err(CallError::Workflow(crate::api::WorkflowError::PlainSlabBinding {
                    parameter: name(),
                }));
            }
            let buffer = buffers.len();
            if !record_ports[buffer]
                && !addresses_slab
                && self.bound[buffer]
                && tensor.is_slab_view()
                && tensor.byte_len() > 0
            {
                return Err(CallError::Workflow(crate::api::WorkflowError::SlabPlainBinding {
                    parameter: name(),
                }));
            }
            if record_ports[buffer] {
                // A table the view's storage does not hold yet is formed
                // through the call's charges, as its scratch is.
                let bound = match arena.as_deref() {
                    Some(arena) => tensor.forming_records(&arena.charges).map_err(tensor_error)?,
                    None => tensor
                        .forming_records_without_charges()
                        .map_err(tensor_error)?
                        .ok_or_else(|| {
                            CallError::Execution(ExecutionError::SubmissionFailed(format!(
                                "zero-scratch enqueue cannot form record table for parameter `{}`",
                                name(),
                            )))
                        })?,
                };
                buffers.push((
                    bound.table.clone(),
                    bound.table_offset,
                    seismic_lang::registry::record_table_entry(bound.count),
                ));
                if let Some(slab) = tensor.slab_reach() {
                    slabs.push((buffer, slab));
                }
                records.push((buffer, bound));
            } else if let Some(slab) = tensor.slab_reach() {
                let table_bytes = slab.table_bytes;
                slabs.push((buffer, slab));
                buffers.push((
                    tensor.allocation().clone(),
                    tensor.byte_offset(),
                    table_bytes,
                ));
            } else {
                buffers.push((
                    tensor.allocation().clone(),
                    tensor.byte_offset(),
                    tensor.byte_len(),
                ));
            }
            representations.push(representation_name(tensor.representation()));
        }
        // Fail closed if any runtime binding violates a 16-byte origin-alignment
        // assumption made during 4-layer codegen (`tensor_origin_aligned_16b`).
        // `origin_aligned_16b_buffers` stores canonical schema-buffer ordinals
        // matching `buffers` and `tensors` (including `TensorAccess::Host` ports).
        for &ord in &self.origin_aligned_16b_buffers {
            if let Some((_, byte_offset, byte_len)) = buffers.get(ord) {
                if *byte_len > 0 && *byte_offset % 16 != 0 {
                    return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                        format!(
                            "4-layer compiled kernel `{}` requires 16-byte origin alignment on buffer ordinal {ord}, got byte_offset={byte_offset}",
                            self.name
                        ),
                    )));
                }
            }
            if record_ports.get(ord).copied().unwrap_or(false) {
                if let Some(&(_, tensor)) = tensors.get(ord) {
                    if tensor.byte_len() > 0 && tensor.byte_offset() % 16 != 0 {
                        return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                            format!(
                                "4-layer compiled kernel `{}` requires 16-byte origin alignment on record buffer ordinal {ord}, got byte_offset={}",
                                self.name,
                                tensor.byte_offset()
                            ),
                        )));
                    }
                }
            }
        }
        // Fail closed if any runtime binding violates a contiguous-layout
        // requirement (`BindRequirement::ContiguousLayout`, e.g. flattened
        // rank-3 contractions).
        for &ord in &self.contiguous_layout_buffers {
            if let Some(&(_, tensor)) = tensors.get(ord) {
                if !tensor.is_contiguous() {
                    return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                        format!(
                            "4-layer compiled kernel `{}` requires contiguous row-major layout on buffer ordinal {ord}, got extents={:?} strides={:?}",
                            self.name,
                            tensor.extents(),
                            tensor.strides(),
                        ),
                    )));
                }
            }
        }
        // Fail closed if any runtime binding violates a ring-slot physical view
        // requirement (`BindRequirement::RingSlotLayout`: contiguous layout,
        // 8-byte origin alignment, and minimum record byte length).
        for req in &self.ring_slot_layout_buffers {
            if let Some(&(_, tensor)) = tensors.get(req.ordinal) {
                if req.contiguous && !tensor.is_contiguous() {
                    return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                        format!(
                            "4-layer compiled kernel `{}` requires contiguous ring-slot layout on buffer ordinal {}, got extents={:?} strides={:?}",
                            self.name,
                            req.ordinal,
                            tensor.extents(),
                            tensor.strides(),
                        ),
                    )));
                }
                let align = u64::from(req.align_bytes.max(8));
                if tensor.byte_offset() % align != 0 {
                    return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                        format!(
                            "4-layer compiled kernel `{}` requires {align}-byte aligned ring-slot origin on buffer ordinal {}, got byte_offset={}",
                            self.name,
                            req.ordinal,
                            tensor.byte_offset(),
                        ),
                    )));
                }
                let byte_len = tensor.byte_len() as u64;
                let is_schema_empty = byte_len == 0 && tensor.extents().contains(&0);
                if !is_schema_empty && byte_len < req.min_bytes {
                    return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                        format!(
                            "4-layer compiled kernel `{}` requires at least {} bytes for ring-slot buffer ordinal {}, got {} bytes",
                            self.name,
                            req.min_bytes,
                            req.ordinal,
                            byte_len,
                        ),
                    )));
                }
            }
        }
        // Fail closed if any runtime binding violates a DecodedWeightFitsF16
        // requirement (`BindRequirement::DecodedWeightFitsF16`, e.g. F16-only
        // quantized WMMA on Q8_0 whose block scales could overflow FP16).
        // Retain the returned proofs on `NativeBoundCall` until submission
        // ordering records the device read fence so no concurrent writer can
        // mutate verified bytes ahead of launch.
        let mut f16_ords = self.decoded_weight_fits_f16_buffers.clone();
        f16_ords.sort_by_key(|&ord| {
            tensors
                .get(ord)
                .map_or(u64::MAX, |(_, t)| t.allocation().identity())
        });
        let mut decoded_f16_proofs = Vec::with_capacity(f16_ords.len());
        for ord in f16_ords {
            let Some(&(_, tensor)) = tensors.get(ord) else {
                return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                    format!(
                        "4-layer compiled kernel `{}` requires DecodedWeightFitsF16 on missing buffer ordinal {ord}",
                        self.name,
                    ),
                )));
            };
            let mutated_in_call = tensor.bound_allocations().any(|a| {
                access
                    .iter()
                    .any(|(aa, w)| *w && a.shares_access_with(aa))
                    || results
                        .iter()
                        .any(|r| r.bound_allocations().any(|ra| a.shares_access_with(&ra)))
            });
            if mutated_in_call {
                return Err(CallError::Execution(ExecutionError::SubmissionFailed(
                    format!(
                        "4-layer compiled kernel `{}` cannot certify DecodedWeightFitsF16 on buffer ordinal {ord}: weight view is mutated by the same call",
                        self.name,
                    ),
                )));
            }
            let proof = tensor.verify_decoded_weight_fits_f16().map_err(|err| {
                CallError::Execution(ExecutionError::SubmissionFailed(format!(
                    "4-layer compiled kernel `{}` failed DecodedWeightFitsF16 on buffer ordinal {ord}: {err}",
                    self.name,
                )))
            })?;
            decoded_f16_proofs.push(proof);
        }
        // Each launch condition's word is one the host reads as the call is
        // encoded (through `condition_allocation()`, so mirrored device views
        // read their paired host mirror): refused here unless the host
        // addresses its storage.
        let mut condition_buffers = Vec::new();
        for buffer in self.conditioned() {
            let tensor = tensors[buffer].1;
            let alloc = tensor.condition_allocation().clone();
            if alloc.storage().host_address().is_none() {
                let parameter = abi::tensor_buffer_name(schema, buffer).to_owned();
                return Err(CallError::Workflow(crate::api::WorkflowError::UnaddressedCondition { parameter }));
            }
            condition_buffers.push((buffer, alloc, tensor.byte_offset()));
        }
        for tensor in &results {
            access.extend(tensor.bound_allocations().map(|allocation| (allocation, true)));
        }
        for (offset, need) in scratch.into_iter().zip(&shape.scratch) {
            let region = if need.sync { &sync } else { &body };
            let region = region.as_ref().expect("a region a buffer is placed in is held");
            buffers.push((region.clone(), offset, need.bytes));
            representations.push("bytes");
        }
        access.extend([sync, body].into_iter().flatten().map(|region| (region, true)));
        access.extend(self.scalar_slots().map(|slots| (slots.clone(), true)));
        // The kernel's arguments: its bound buffers'.
        let mut bound = Vec::with_capacity(representations.len());
        self.bind(representations, &mut bound);
        let binding_leases = args
            .tensors()
            .flatten()
            .chain(results.iter())
            .filter(|tensor| tensor.holds_binding_lease())
            .cloned()
            .collect();
        Ok(NativeBoundCall {
            results,
            buffers,
            condition_buffers,
            slabs,
            records,
            representations: bound,
            words: shape.words,
            launches: shape.launches,
            access,
            binding_leases,
            decoded_f16_proofs,
        })
    }

    fn call_with(
        self: &Arc<Self>,
        charges: &crate::memory::Charges,
        args: EncodedArgs,
        outputs: Option<EncodedOutputs>,
        parking: Parking,
        commit: impl FnOnce(),
    ) -> Result<DecodedResults, CallError> {
        let _slots = self.scalars.as_ref().map(|scalars| {
            scalars
                .calls
                .lock()
                .expect("native scalar-result slots lock poisoned")
        });
        // A standalone call's scratch is its own, allocated and zeroed per
        // call, deliberately: an arena kept on the kernel between calls held
        // 17.1 MB per Qwen3.6 35B load that no plan term counted
        // (`standalone_scratch_is_the_calls_own`), and no hot path makes
        // standalone calls. Batches and tuning points share one arena.
        let call = self.prepare_call(&mut ScratchArena::new(charges.clone()), args, outputs, parking)?;
        self.reset_scalar_results()?;
        commit();
        let calls = [call];
        StandaloneCalls {
            kernel: self,
            calls: &calls,
        }
        .submit(1, false)?
        .wait()?;
        self.read_call_results(&calls[0])
    }

    fn reset_scalar_results(&self) -> Result<(), CallError> {
        if let Some(scalars) = &self.scalars {
            let _host = scalars.slots.acquire(true).map_err(CallError::Execution)?;
            write_zeros(scalars.slots.storage(), 0, scalars.bytes()).map_err(CallError::Execution)?;
        }
        Ok(())
    }

    fn read_call_results(&self, call: &NativeBoundCall) -> Result<DecodedResults, CallError> {
        let mut scalar_bytes = Vec::new();
        if let Some(scalars) = &self.scalars {
            scalar_bytes.resize(scalars.bytes() as usize, 0);
            scalars
                .slots
                .acquire(false)
                .map_err(CallError::Execution)?
                .read(&scalars.slots, 0, &mut scalar_bytes)
                .map_err(CallError::Execution)?;
        }
        let mut offset = 0usize;
        let mut tensors = call.results.iter().cloned();
        let mut decoded = Vec::with_capacity(self.results.len());
        for result in &self.results {
            match result {
                NativeResult::Tensor { .. } => decoded.push(DecodedValue::Tensor(
                    tensors.next().expect("native result tensor count changed"),
                )),
                NativeResult::Scalar(dtype) => decoded.push(DecodedValue::scalar(scalar_value(
                    *dtype,
                    read_word(&scalar_bytes, offset),
                ))),
                NativeResult::Index => decoded.push(DecodedValue::scalar(ArgumentValue::Index(
                    read_word(&scalar_bytes, offset).into(),
                ))),
                NativeResult::Range => decoded.push(DecodedValue::scalar(ArgumentValue::Range {
                    start: read_word(&scalar_bytes, offset).into(),
                    end: read_word(&scalar_bytes, offset + 1).into(),
                })),
            }
            offset += result.class().scalar_words();
        }
        Ok(DecodedResults::new(decoded))
    }
}

/// The scratch of standalone calls placed together (one call, a batch, a
/// tuning point): a sync region and a body ([`ScratchRegions`]), each grown
/// to the largest call's and reused by every later one (the device queue
/// orders its users). Each placed call keeps the regions it was placed in,
/// so the storage lives as long as the calls do, never as long as their
/// kernel. A grown region is a new zeroed allocation, so the sync region is
/// zero whenever a call starts.
pub(crate) struct ScratchArena {
    /// What the calls placed in it allocate through: their scratch and
    /// results.
    charges: crate::memory::Charges,
    sync: Option<Arc<Allocation>>,
    body: Option<Arc<Allocation>>,
}

impl ScratchArena {
    /// An empty arena of calls whose allocations are charged to `charges`.
    pub(crate) fn new(charges: crate::memory::Charges) -> Self {
        Self { charges, sync: None, body: None }
    }

    /// The sync region and the body, holding at least `regions`' bytes
    /// each; `None` for a region the call places nothing in.
    fn holding(
        &mut self,
        regions: ScratchRegions,
    ) -> Result<(Option<Arc<Allocation>>, Option<Arc<Allocation>>), CallError> {
        let charges = &self.charges;
        let hold = |held: &mut Option<Arc<Allocation>>, bytes: u64| -> Result<Option<Arc<Allocation>>, CallError> {
            if bytes == 0 {
                return Ok(None);
            }
            if let Some(region) = held.as_ref().filter(|region| region.bytes() >= bytes) {
                return Ok(Some(region.clone()));
            }
            let region = charges
                .allocate_zeroed(bytes, BUFFER_ALIGNMENT)
                .map_err(CallError::Execution)?;
            *held = Some(region.clone());
            Ok(Some(region))
        };
        Ok((hold(&mut self.sync, regions.sync)?, hold(&mut self.body, regions.body)?))
    }
}

/// What a call's argument geometry and scalar values fix
/// ([`NativePrepared::shape`]).
pub(crate) struct CallShape {
    /// Per result ordinal; `None` for a scalar result.
    pub(crate) results: Vec<Option<NativeTensorSpec>>,
    /// Each scratch buffer, in declaration order.
    pub(crate) scratch: Vec<ScratchNeed>,
    /// Per scratch buffer, how it stands at this call where it is a formed
    /// operand (`FormedAt`); `None` for every other buffer.
    pub(crate) forms: Vec<Option<FormedAt>>,
    pub(crate) words: Vec<u64>,
    pub(crate) launches: CallLaunches,
}

/// Argument words as device argument ABIs read them: each word's
/// little-endian bytes, which on the little-endian hosts the runtime builds
/// for are the words' own memory. One owner serves CPU (native words) and
/// device (bytes) encoders alike.
pub(crate) fn word_bytes(words: &[u64]) -> &[u8] {
    const _: () = assert!(cfg!(target_endian = "little"), "argument words are little-endian in memory");
    // SAFETY: `u64` has no padding and every byte is initialized; `u8` has
    // alignment 1; the length covers exactly the words' bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words)) }
}

/// Whether a standalone call's awaited words may still be waiting for their
/// answers (`Unanswered`), or already hold them (`Answered`,
/// [`NativePrepared::call_answered`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Parking {
    Unanswered,
    Answered,
}

/// Standalone calls and points have no timeline binding that can answer a
/// park: an awaited entry whose answers may still come is called standalone
/// only where the device's kernels park themselves; one already answered
/// waits for nothing, on every backend. A graph binds its parks explicitly.
fn validate_standalone_protocol_parking(
    parks: bool,
    has_internal_protocol_boundaries: bool,
    backend: BackendName,
    parking: Parking,
) -> Result<(), CallError> {
    if parking == Parking::Unanswered
        && ((parks && !backend.parks_in_kernels()) || has_internal_protocol_boundaries)
    {
        return Err(CallError::Workflow(crate::api::WorkflowError::ParkRequiresGraph));
    }
    Ok(())
}

fn validate_standalone_parking(schema: &CallSchema, backend: BackendName, parking: Parking) -> Result<(), CallError> {
    validate_standalone_protocol_parking(schema.parks(), false, backend, parking)
}

fn representation_name(representation: RepresentationId) -> &'static str {
    seismic_lang::registry::representation_info(representation).name
}

/// One validated standalone call ready for submission: its arguments,
/// results, buffers, argument words and launch geometry are fixed.
struct NativeBoundCall {
    /// The result views, read back by a standalone call once it completes.
    /// Their storage is also in `buffers`.
    results: Vec<Arc<TensorInner>>,
    /// Buffers in ABI order with their byte offsets and the bytes the call
    /// reaches there.
    buffers: Vec<(Arc<Allocation>, u64, u64)>,
    /// Condition-reading allocations (from `condition_allocation()`) for ABI
    /// buffers referenced by kernel launch conditions.
    condition_buffers: Vec<(usize, Arc<Allocation>, u64)>,
    /// Each buffer bound to a slab view, by ABI ordinal, with what it
    /// reaches (the encodings order by it).
    slabs: Vec<(usize, Arc<crate::api::tensor::SlabReach>)>,
    /// Each buffer bound to a record port, by ABI ordinal, with the records
    /// its table reaches.
    records: Vec<(usize, Arc<Records>)>,
    /// The bound buffers' representations, in argument order.
    representations: Vec<&'static str>,
    words: Vec<u64>,
    launches: CallLaunches,
    /// Every allocation the call touches, with whether it writes it.
    access: Vec<(Arc<Allocation>, bool)>,
    /// Keep slab placements and pinned reserved regions fixed while the
    /// call holds them: a standalone call until it is dropped, past its
    /// completion; a batch's call only until its submission records its
    /// fences ([`Self::release_views`]), which order any release after the
    /// work.
    binding_leases: Vec<Arc<TensorInner>>,
    /// Host read proofs for mutable `DecodedWeightFitsF16` weights, held until
    /// submission ordering records the device read fence (`release_views`).
    decoded_f16_proofs: Vec<crate::storage::DecodedWeightF16Proof>,
}

impl NativeBoundCall {
    /// Whether launch `ordinal` of `kernel`, this call's, is encoded: each
    /// of its launch conditions' words, of the buffers the call binds, holds
    /// ([`condition_holds`]).
    fn encodes(&self, kernel: &NativePrepared, ordinal: usize) -> bool {
        kernel.conditions(ordinal).iter().all(|&(buffer, index, encoded)| {
            let (_, allocation, offset) = self
                .condition_buffers
                .iter()
                .find(|(b, _, _)| *b == buffer)
                .expect("every conditioned buffer was validated in prepare_call");
            condition_holds(allocation, offset + 4 * index, encoded)
        })
    }

    /// The submission has recorded its fences: the call's argument and
    /// result views end, and with them any slab or region lease they hold,
    /// so placement may change from now on. The call keeps its storage
    /// (`buffers`, `access`), whose fences defer any physical release to
    /// completion. For a call whose results nobody reads back (a batch's:
    /// its caller owns the output tensors).
    fn release_views(&mut self) {
        self.binding_leases = Vec::new();
        self.decoded_f16_proofs = Vec::new();
        self.results = Vec::new();
    }
}

#[cfg(any(test, target_os = "macos"))]
fn metal_resident_groups(
    work: u64,
    cores: u64,
    max_threads: u64,
    participants: u64,
    available_bytes: u64,
    group_bytes: u64,
) -> u64 {
    let per_core = (max_threads / participants.max(1))
        .min(available_bytes / group_bytes.max(1))
        .min(2);
    work.min((cores.saturating_mul(per_core) / 2).max(1))
}

impl NativeBoundCall {
    /// What the call's launches reach, into `reaches`.
    fn reaches(&self, reaches: &mut Vec<hazard::Reach>) {
        for (buffer, (allocation, offset, bytes)) in self.buffers.iter().enumerate() {
            // A slab view's, record port or not, reaches its slabs wherever
            // they lie now.
            let stored = self.records.iter().find(|(bound, records)| *bound == buffer && records.storage.is_some());
            if let Some((_, records)) = stored {
                records.extend(buffer, 0, records.count, reaches);
                continue;
            }
            match self.slabs.iter().find(|(slabbed, _)| *slabbed == buffer) {
                Some((_, slab)) => slab.extend_whole(buffer, allocation, *offset, reaches),
                None => reaches.push(hazard::Reach {
                    buffer,
                    allocation: allocation.identity(),
                    offset: *offset,
                    bytes: *bytes,
                    through: hazard::Through::Binding,
                }),
            }
        }
    }
}

/// Standalone calls of one prepared implementation, in submission order.
struct StandaloneCalls<'k> {
    kernel: &'k Arc<NativePrepared>,
    calls: &'k [NativeBoundCall],
}

impl StandaloneCalls<'_> {
    fn submit(&self, repetitions: usize, observed: bool) -> Result<NativeSubmission, CallError> {
        let access = merge_access(
            self.calls
                .iter()
                .flat_map(|call| call.access.iter().cloned()),
        );
        let f16_proofs: Vec<&crate::storage::DecodedWeightF16Proof> = self
            .calls
            .iter()
            .flat_map(|call| call.decoded_f16_proofs.iter())
            .collect();
        submit_with_f16_proofs(
            self,
            &access,
            self.kernel.clone(),
            repetitions,
            observed,
            NativeQueue::Compute,
            &f16_proofs,
        )
    }
}

impl DispatchList for StandaloneCalls<'_> {
    fn count(&self) -> usize {
        self.calls.len()
    }

    fn dispatch<'s>(
        &'s self,
        index: usize,
        buffers: &mut Vec<(&'s Allocation, u64)>,
    ) -> Dispatch<'s> {
        let call = &self.calls[index];
        self.kernel.bind(
            call.buffers
                .iter()
                .map(|(allocation, offset, _)| (&**allocation, *offset)),
            buffers,
        );
        Dispatch {
            kernel: self.kernel,
            words: &call.words,
            launches: &call.launches.geometry,
            rounds: call.launches.rounds,
            representations: &call.representations,
        }
    }

    fn reaches(&self, index: usize, reaches: &mut Vec<hazard::Reach>) {
        self.calls[index].reaches(reaches);
    }

    fn encodes(&self, index: usize, ordinal: usize) -> bool {
        self.calls[index].encodes(self.kernel, ordinal)
    }

    fn runs(&self) -> Option<Vec<PlanRun>> {
        None
    }
}

/// One call as the encoder consumes it: everything but its buffers is
/// fixed.
pub(crate) struct Dispatch<'a> {
    pub(crate) kernel: &'a NativePrepared,
    pub(crate) words: &'a [u64],
    /// By declaration ordinal; `None` for an inactive launch.
    pub(crate) launches: &'a [Option<LaunchGeometry>],
    /// How often the kernel's repeat block is dispatched.
    pub(crate) rounds: u64,
    /// Registry name of each bound buffer's representation, in argument
    /// order.
    pub(crate) representations: &'a [&'static str],
}

/// Whether a launch condition holds now: the `i32` word at byte `offset` of
/// `allocation`, which the host writes between submissions, at the value
/// the launch is encoded under. The call or graph that binds the word
/// refused storage the host cannot address as it formed.
pub(crate) fn condition_holds(allocation: &Allocation, offset: u64, encoded: seismic_lang::checked::Encoded) -> bool {
    let base = allocation
        .storage()
        .host_address()
        .expect("a launch condition's word is host-addressed: its call or graph checked it as it formed");
    // SAFETY: a live, aligned i32 of the bound view (the check bounds the
    // word by the view's extent); the host touches shared words only
    // through atomics.
    let word = unsafe { std::sync::atomic::AtomicU32::from_ptr(base.as_ptr().add(offset as usize).cast()) };
    encoded.encodes(word.load(std::sync::atomic::Ordering::Acquire))
}

/// The calls of one submission, in order. Every call belongs to one device.
pub(crate) trait DispatchList {
    fn count(&self) -> usize;
    /// Call `index`; the buffers its kernel binds (every buffer but a host
    /// port, [`abi::bound`]), in ABI order with byte offsets, are appended to
    /// `buffers`.
    fn dispatch<'s>(
        &'s self,
        index: usize,
        buffers: &mut Vec<(&'s Allocation, u64)>,
    ) -> Dispatch<'s>;
    /// What call `index`'s launches reach through all its buffers, host
    /// ports included (each by its ABI ordinal), appended to `reaches`.
    /// Metal's concurrent encoding and CUDA's graph DAG order by them ([`hazard`]).
    fn reaches(&self, index: usize, reaches: &mut Vec<hazard::Reach>);
    /// The sealed plans' runs that make up the list, in order, each with
    /// its calls: a run's segments between timeline boundaries are replayed
    /// as graphs of their shape ([`ReplayKeys`]). `None` for lists launched
    /// call by call.
    fn runs(&self) -> Option<Vec<PlanRun>>;
    /// Whether launch `ordinal` of call `index` is encoded in this
    /// submission: every launch condition it carries holds
    /// ([`condition_holds`]).
    fn encodes(&self, index: usize, ordinal: usize) -> bool;
    /// Per call, whether each of its launches, by ordinal, is encoded in
    /// this submission ([`Self::encodes`]).
    fn encoded(&self) -> Vec<Vec<bool>> {
        let mut buffers = Vec::new();
        (0..self.count())
            .map(|index| {
                buffers.clear();
                let launches = self.dispatch(index, &mut buffers).launches.len();
                (0..launches).map(|ordinal| self.encodes(index, ordinal)).collect()
            })
            .collect()
    }
    /// The timeline operations at `boundary`, before call `boundary`
    /// (`count()` after the last), in order.
    fn timelines(&self, _boundary: usize) -> &[timeline::TimelineOperation] {
        &[]
    }
    /// Whether any boundary has timeline operations.
    fn has_timelines(&self) -> bool {
        false
    }
    /// The stamps of sampled runs' marks at `boundary` (`spans`), in order.
    fn stamps(&self, _boundary: usize) -> &[spans::Stamp] {
        &[]
    }
    /// Host-to-device upload mirror `(host, device, bytes)` to copy before the
    /// run starting at `call` on discrete GPUs where `Region::Upload` is
    /// mirrored into VRAM. `None` when `call` does not start a mirrored run.
    fn upload_mirror(&self, _call: usize) -> Option<(&Allocation, &Allocation, u64)> {
        None
    }
    /// External CUDA operations (`DirectExternalOp`) placed at `boundary`,
    /// before call `boundary` (`count()` after the last), in order.
    fn cuda_external_ops(&self, _boundary: usize) -> &[seismic_cuda::DirectExternalOp] {
        &[]
    }
    /// Whether any boundary carries external CUDA operations.
    fn has_cuda_external_ops(&self) -> bool {
        false
    }
    /// Private `GraphHold` census authorizing whole-sequence CUDA graph
    /// recording when `has_cuda_external_ops()` is true (`None` = unauthorized,
    /// must fall back to direct stream launch without borrowing unrelated
    /// device graph budget).
    fn whole_step_hold_budget(&self) -> Option<GraphCensus> {
        None
    }
    /// Optional fault-injection hook for testing direct-fallback partial
    /// enqueue: fail after issuing `n` CUDA external ops in direct mode.
    fn fail_direct_after_external_ops(&self) -> Option<usize> {
        None
    }
    /// True view extent (`site_bytes`) and optional suballocation owner
    /// `(lease_identity, WeakDep)` (e.g. [`crate::pool::SlabHold`] for pooled
    /// views inside a shared `PoolBlock`) for each buffer bound by call
    /// `index`, in the exact order appended by [`Self::dispatch`]. Empty for
    /// lists that do not distinguish sub-views from their parent allocation.
    fn buffer_views(&self, _index: usize, _views: &mut Vec<(u64, Option<(u64, graph_replays::WeakDep)>)>) {}
    /// Optional O(ports) binding-key summary for a replayable run `range`
    /// (bypassing per-call `dispatch()`/`buffer_views()` when a sealed plan
    /// owns all internal sites). Returns `true` if `bindings` was populated.
    fn extend_run_bindings(
        &self,
        _range: std::ops::Range<usize>,
        _bindings: &mut Vec<u64>,
        _pointer: &dyn Fn(&Allocation) -> u64,
    ) -> bool {
        false
    }
    /// Optional dependency-set collection for a replayable run `range`, called
    /// lazily only on Tier-1 cache misses when updating/recording a replay.
    fn collect_run_deps(
        &self,
        _range: std::ops::Range<usize>,
        _push_dep: &mut dyn FnMut(graph_replays::WeakDep),
    ) -> bool {
        false
    }
}

/// One entry per access group with merged write access, in group order:
/// the order device permits are taken in, so concurrent submitters cannot
/// deadlock. Slab regions and their address table share one group.
pub(crate) fn merge_access(
    access: impl IntoIterator<Item = (Arc<Allocation>, bool)>,
) -> Vec<(Arc<Allocation>, bool)> {
    let mut merged: BTreeMap<usize, (Arc<Allocation>, bool)> = BTreeMap::new();
    for (allocation, write) in access {
        merged
            .entry(allocation.access_identity())
            .and_modify(|(_, current)| *current |= write)
            .or_insert((allocation, write));
    }
    merged.into_values().collect()
}

/// Submitted native work. It retains the formed functions it executes;
/// allocation fences keep every touched storage alive and order host access
/// until the work completes. Opaque outside the runtime: its seconds are
/// read through [`seismic_measure::Pending`].
pub struct NativeSubmission {
    route: Arc<RouteSubmission>,
    /// Each host gate the work waits at: its timeline and value.
    gates: Vec<(Arc<timeline::TimelineInner>, u64)>,
    /// Each resident launch's barrier, whose give-up fails the work.
    barriers: Vec<ResidentBarrier>,
    /// Completion-owned resource lease acquired before matching, updating, or
    /// issuing work; dropped only after `Drop` retires `route` first.
    _lease: graph_replays::BindingLease,
}

impl NativeSubmission {
    /// Wrap a directly launched CUDA `DirectSubmission` (e.g. from a cached
    /// immutable [`graph::CompiledWholeStep`]) into a [`NativeSubmission`]
    /// retaining `retained` until completion retires.
    pub(super) fn from_cuda_direct(
        submission: seismic_cuda::direct::DirectSubmission,
        retained: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Self {
        let mut lease = graph_replays::BindingLease::new();
        lease.push(retained);
        Self {
            route: Arc::new(RouteSubmission::Committed(Committed::Cuda(submission))),
            gates: Vec::new(),
            barriers: Vec::new(),
            _lease: lease,
        }
    }

    pub(super) fn completion(&self) -> Arc<dyn DeviceCompletion> {
        self.route.clone()
    }
}

impl Drop for NativeSubmission {
    /// A binding lease can be the last lease without being the allocation's
    /// last owner: the work retires before its leases and formed functions
    /// are released, measured runs included.
    fn drop(&mut self) {
        self.route.retire();
    }
}

impl NativeSubmission {
    /// Whether the work ended, so [`Self::wait`] reports its outcome
    /// without blocking: it completed, or faulted.
    pub(crate) fn is_complete(&self) -> bool {
        match self.route.completed() {
            Ok(complete) => complete,
            Err(_fault) => true,
        }
    }

    /// Whether encoding failed partway through issuing this submission, so
    /// trailing work was never submitted and [`Self::wait`] will wait for the
    /// committed prefix and return the issue error.
    pub(crate) fn has_issue_failure(&self) -> bool {
        matches!(&*self.route, RouteSubmission::Failed(_))
    }

    /// Wait for completion and report the work's outcome.
    pub(crate) fn wait(&self) -> Result<(), CallError> {
        self.route.finish()?;
        // Work behind a gate its timeline's release opened read what the
        // host never put in place (`timeline`).
        if let Some(error) = self
            .gates
            .iter()
            .find_map(|(timeline, value)| timeline.released_unsignalled(*value))
        {
            return Err(CallError::Execution(error));
        }
        // A give-up is terminal: its word stays set, so every later launch
        // over the barrier gives up at once, and the device is lost to the
        // load, not a call to retry.
        if self.barriers.iter().any(ResidentBarrier::gave_up) {
            return Err(CallError::Execution(ExecutionError::DeviceLost(
                "a resident launch's threadgroups were not all on the device at once: its grid barrier gave up".into(),
            )));
        }
        Ok(())
    }

    /// Device execution time of the completed submission.
    pub(crate) fn device_seconds(&self) -> Result<f64, CallError> {
        self.wait()?;
        match &*self.route {
            RouteSubmission::Committed(committed) => committed.device_seconds().map_err(CallError::Execution),
            RouteSubmission::Failed(failure) => Err(failure.outcome()),
        }
    }
}

/// The device queue a native submission runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeQueue {
    /// The device's compute queue.
    Compute,
    /// Fill work: moves into device memory and their waits, which overlap
    /// compute where the backend runs a fill queue beside it
    /// ([`BackendName::fills_beside_compute`]), and are compute work
    /// elsewhere.
    ///
    /// [`BackendName::fills_beside_compute`]: seismic_lang::registry::BackendName::fills_beside_compute
    Fill,
}

impl NativeQueue {
    pub(crate) const ALL: [Self; 2] = [Self::Compute, Self::Fill];

    /// The queue compute-kernel submissions run on: only CUDA has a second
    /// compute stream (`NativeStream::Fill`); Vulkan's side queue runs DMA
    /// transfers (`submit_fill_copies`), not compute shaders.
    fn on_compute(self, backend: seismic_lang::registry::BackendName) -> Self {
        match self {
            Self::Fill if backend == seismic_lang::registry::BackendName::Cuda => Self::Fill,
            Self::Compute | Self::Fill => Self::Compute,
        }
    }

    /// The queue fill-copy DMA runs on: `NativeQueue::Fill` wherever the
    /// opened device has a side/fill queue beside compute.
    fn on_fill_copies(device: &DeviceInner) -> Self {
        if device.fills_beside_compute() {
            Self::Fill
        } else {
            Self::Compute
        }
    }
}

/// Encode `list` `repetitions` times as one unit of device work on `queue`
/// and commit it. `access` names every allocation the work touches exactly
/// once ([`merge_access`]); `retained` keeps the formed functions alive with
/// the submission. Before any of it runs, the device waits for the work of
/// the other native queue it must follow by what it touches
/// ([`Allocation::queue_order`]): order across queues follows from the
/// allocations alone, as within one.
pub(crate) fn submit(
    list: &impl DispatchList,
    access: &[(Arc<Allocation>, bool)],
    retained: Arc<dyn std::any::Any + Send + Sync>,
    repetitions: usize,
    observed: bool,
    queue: NativeQueue,
) -> Result<NativeSubmission, CallError> {
    submit_with_f16_proofs(list, access, retained, repetitions, observed, queue, &[])
}

pub(crate) fn submit_with_f16_proofs(
    list: &impl DispatchList,
    access: &[(Arc<Allocation>, bool)],
    retained: Arc<dyn std::any::Any + Send + Sync>,
    repetitions: usize,
    observed: bool,
    queue: NativeQueue,
    f16_proofs: &[&crate::storage::DecodedWeightF16Proof],
) -> Result<NativeSubmission, CallError> {
    submit_after_transfers_inner(
        list,
        access,
        retained,
        graph_replays::BindingLease::new(),
        repetitions,
        observed,
        queue,
        &[],
        &[],
        f16_proofs,
        false,
    )
    .map(|(sub, _)| sub)
}

pub(crate) struct LeadingCopy {
    pub(crate) source: Arc<Allocation>,
    pub(crate) source_offset: u64,
    pub(crate) destination: Arc<Allocation>,
    pub(crate) destination_offset: u64,
    pub(crate) bytes: u64,
}

pub(crate) fn submit_after_transfers(
    list: &impl DispatchList,
    access: &[(Arc<Allocation>, bool)],
    retained: Arc<dyn std::any::Any + Send + Sync>,
    lease: graph_replays::BindingLease,
    repetitions: usize,
    observed: bool,
    queue: NativeQueue,
    after_transfers: &[transfer::TransferSync],
) -> Result<NativeSubmission, CallError> {
    submit_after_transfers_inner(
        list,
        access,
        retained,
        lease,
        repetitions,
        observed,
        queue,
        after_transfers,
        &[],
        &[],
        false,
    )
    .map(|(sub, _)| sub)
}

pub(crate) fn submit_after_transfers_with_copies(
    list: &impl DispatchList,
    access: &[(Arc<Allocation>, bool)],
    retained: Arc<dyn std::any::Any + Send + Sync>,
    lease: graph_replays::BindingLease,
    repetitions: usize,
    observed: bool,
    queue: NativeQueue,
    after_transfers: &[transfer::TransferSync],
    leading_copies: &[LeadingCopy],
    f16_proofs: &[&crate::storage::DecodedWeightF16Proof],
) -> Result<NativeSubmission, CallError> {
    submit_after_transfers_inner(
        list,
        access,
        retained,
        lease,
        repetitions,
        observed,
        queue,
        after_transfers,
        leading_copies,
        f16_proofs,
        false,
    )
    .map(|(sub, _)| sub)
}

fn submit_signaled_after_transfers_with_copies(
    list: &impl DispatchList,
    access: &[(Arc<Allocation>, bool)],
    retained: Arc<dyn std::any::Any + Send + Sync>,
    lease: graph_replays::BindingLease,
    repetitions: usize,
    observed: bool,
    queue: NativeQueue,
    after_transfers: &[transfer::TransferSync],
    leading_copies: &[LeadingCopy],
    f16_proofs: &[&crate::storage::DecodedWeightF16Proof],
) -> Result<(NativeSubmission, transfer::TransferSync), CallError> {
    submit_after_transfers_inner(
        list,
        access,
        retained,
        lease,
        repetitions,
        observed,
        queue,
        after_transfers,
        leading_copies,
        f16_proofs,
        true,
    )
    .map(|(sub, fence)| (sub, fence.expect("signal=true always produces a TransferSync")))
}

#[allow(clippy::too_many_arguments)]
fn submit_after_transfers_inner(
    list: &impl DispatchList,
    access: &[(Arc<Allocation>, bool)],
    retained: Arc<dyn std::any::Any + Send + Sync>,
    mut lease: graph_replays::BindingLease,
    repetitions: usize,
    observed: bool,
    queue: NativeQueue,
    after_transfers: &[transfer::TransferSync],
    leading_copies: &[LeadingCopy],
    f16_proofs: &[&crate::storage::DecodedWeightF16Proof],
    signal: bool,
) -> Result<(NativeSubmission, Option<transfer::TransferSync>), CallError> {
    if list.count() == 0 {
        return Err(CallError::Workflow(crate::api::WorkflowError::Empty));
    }
    // Fail closed if any certified DecodedWeightFitsF16 weight is also written
    // within this submission (e.g. a batch pushing A certifying W then B writing W).
    for proof in f16_proofs {
        if let Some(alloc) = proof.allocation() {
            if access
                .iter()
                .any(|(a, write)| *write && alloc.shares_access_with(a))
                || leading_copies
                    .iter()
                    .any(|c| alloc.shares_access_with(&c.destination))
            {
                return Err(CallError::Execution(ExecutionError::SubmissionFailed(format!(
                    "DecodedWeightFitsF16 failed closed: weight allocation {} is mutated within the same submission",
                    alloc.identity()
                ))));
            }
        }
    }
    // Acquire the complete binding lease BEFORE matching, updating, or issuing
    // any replay (declared before `issued` so unwind retires `issued` before
    // dropping `lease`). Every referenced allocation, timeline, stamp, and
    // static plan stays alive until proven completion or quarantine on an
    // unfenced partial issue.
    lease.push(retained.clone());
    for (allocation, _) in access {
        lease.push(allocation.clone());
    }
    for boundary in 0..=list.count() {
        for operation in list.timelines(boundary) {
            lease.push(operation.timeline.clone());
        }
        for stamp in list.stamps(boundary) {
            lease.push(stamp.stamps.clone());
        }
    }
    // Owns retirement until the submission takes it. Declared after `lease`
    // and before the submission's permits and order lock so that unwinding
    // releases permits before retiring work, and retires work before dropping
    // `lease`.
    let mut issued = IssuedWork(None);
    // Host access is excluded while the work is encoded. Immutable read-only
    // allocations cannot conflict with host or device writes and stay alive via
    // `lease` until after retirement, so they skip all three access mutexes.
    let mut permits = Vec::with_capacity(access.len());
    for (allocation, write) in access {
        if !*write && allocation.storage().read_only() {
            continue;
        }
        permits.push(allocation.acquire_for_device(*write));
    }
    let first = list.dispatch(0, &mut Vec::new()).kernel;
    for sync in after_transfers {
        sync.validate_for_device(&first.public_device)
            .map_err(CallError::Execution)?;
    }
    // Commit and fence recording in one order: allocation fences rely on
    // being recorded in the queue's execution order.
    let _order = first
        .public_device
        .native
        .order
        .lock()
        .expect("native submission order lock is never poisoned");
    // Re-verify all mutable DecodedWeightFitsF16 proofs under canonical device
    // permits + submission order so no concurrent writer could mutate verified
    // bytes between verification and fence recording (`md6q9t #1`).
    for proof in f16_proofs {
        proof.assert_pinned().map_err(CallError::Execution)?;
    }
    let queue = queue.on_compute(first.public_device.info().backend());
    // Each fence once: work touching several allocations another queue's
    // submission used waits for it once.
    let mut after: Vec<Arc<dyn DeviceCompletion>> = Vec::new();
    for (allocation, write) in access {
        if !*write && allocation.storage().read_only() {
            continue;
        }
        for fence in allocation.queue_order(queue, *write).map_err(CallError::Execution)? {
            if !after.iter().any(|known| Arc::ptr_eq(known, &fence)) {
                after.push(fence);
            }
        }
    }
    first.public_device.ran_work();
    let trace = first.public_device.active_trace();
    let encode_start = trace::host_seconds();
    let labels = trace
        .as_deref()
        .filter(|sink| sink.detail() == trace::TraceDetail::Launches)
        .map(|_| launch_labels(list, repetitions));
    let timed = trace
        .as_deref()
        .filter(|sink| sink.detail() == trace::TraceDetail::Launches)
        .map(|sink| (sink, labels.as_ref().map_or(0, Vec::len)));
    // Work committed before an issue failure runs on as this submission:
    // its caller receives it, and can answer a park it reached, before the
    // failure is reported by its outcome.
    #[cfg(target_os = "macos")]
    let metal_signal_event = if signal {
        if let NativeRoute::Metal { opened, .. } = &first.route {
            Some(Arc::new(
                seismic_metal::SharedEvent::new(opened.service()).map_err(CallError::Execution)?,
            ))
        } else {
            None
        }
    } else {
        None
    };
    let work = Encoding {
        device_id: first.public_device.device_id(),
        list,
        repetitions,
        timed,
        observed: observed || trace.is_some(),
        retained: &retained,
        queue,
        after: &after,
        after_transfers,
        leading_copies,
        #[cfg(target_os = "macos")]
        signal_metal: metal_signal_event.as_deref().map(|ev| (ev, 1u64)),
    };
    let (route, lease) = resolve_encoded_lease(
        encode(first, &work),
        lease,
    )?;
    let route = issued.0.insert(route);
    // Fences are published before any trace allocation that could unwind:
    // later host access and the storage's release order after the work.
    let completion: Arc<dyn DeviceCompletion> = route.clone();
    for (allocation, write) in access {
        if !*write && allocation.storage().read_only() {
            continue;
        }
        allocation.record_device_use(crate::storage::DeviceQueue::Native(queue), completion.clone(), *write);
    }
    #[cfg(test)]
    if FAIL_AFTER_PUBLICATION.replace(false) {
        panic!("injected failure after fence publication");
    }
    if let Some(sink) = trace {
        sink.record(route.clone(), labels.unwrap_or_default(), encode_start, trace::host_seconds());
    }
    drop(permits);
    let gates = (0..=list.count())
        .flat_map(|boundary| list.timelines(boundary))
        .filter(|operation| operation.action == timeline::TimelineAction::Wait)
        .map(|operation| (operation.timeline.clone(), operation.value))
        .collect();
    let barriers = if first.public_device.info().backend() == seismic_lang::registry::BackendName::Metal {
        resident_barriers(list, access)
    } else {
        Vec::new()
    };
    let route = issued.take();
    let fence = signal.then(|| {
        transfer::TransferSync::from_compute_submission(
            &first.public_device,
            &route,
            transfer::next_queue_id(),
            1,
            #[cfg(target_os = "macos")]
            metal_signal_event,
        )
    });
    Ok((
        NativeSubmission {
            route,
            gates,
            barriers,
            _lease: lease,
        },
        fence,
    ))
}

/// One byte-identical copy in [`submit_fill_copies`].
pub struct FillCopyRun<'a> {
    pub source: &'a crate::api::tensor::TensorInner,
    pub source_offset: u64,
    pub destination: &'a crate::api::tensor::TensorInner,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// Queue `runs` as one hardware-ordered copy batch on `NativeQueue::Fill`
/// (on CUDA: `cuMemcpyHtoDAsync` / `cuMemcpyDtoDAsync` on `NativeStream::Fill`,
/// followed by `cuEventRecord` so subsequent `NativeQueue::Compute` work
/// reading any written allocation waits via `cuStreamWaitEvent`).
pub fn submit_fill_copies(
    device: &Arc<crate::api::device::DeviceInner>,
    runs: &[FillCopyRun<'_>],
) -> Result<graph::NativeGraphCompletion, CallError> {
    submit_fill_copies_with(device, runs, |device, after, runs| match &device.kind {
        OpenedKind::Cuda(opened) => cuda::encode_fill_copies(opened.service(), after, runs),
        OpenedKind::Cpu(_) => {
            let start = trace::host_seconds();
            let mut steps = Vec::with_capacity(runs.len());
            for run in runs {
                if run.bytes == 0 {
                    continue;
                }
                let src_base = cpu_buffer(run.source.allocation()).data_pointer();
                let dst_base = run
                    .destination
                    .allocation()
                    .storage()
                    .host_address()
                    .ok_or_else(|| {
                        EncodeFailure::uncommitted(CallError::Execution(ExecutionError::SubmissionFailed(
                            "a CPU fill copy destination has no host address".into(),
                        )))
                    })?;
                let src_off = (run.source.byte_offset() + run.source_offset) as usize;
                let dst_off = (run.destination.byte_offset() + run.destination_offset) as usize;
                // SAFETY: bounds checked above.
                steps.push((unsafe { src_base.add(src_off) }, unsafe { dst_base.as_ptr().add(dst_off) }, run.bytes as usize));
            }
            for (src, dst, len) in steps {
                // SAFETY: live, bounds-checked views held by `access` permits.
                unsafe { std::ptr::copy(src, dst, len) };
            }
            let end = trace::host_seconds();
            Ok(Committed::Cpu { outcome: Ok(()), interval: (start, end), launches: None })
        }
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(_) => Err(EncodeFailure::uncommitted(CallError::Execution(
            ExecutionError::SubmissionFailed("fill DMA copies are not supported on Metal".into()),
        ))),
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => vulkan::encode_fill_copies(
            opened.service(),
            &device.native.vulkan_fill_queue,
            device.device_id(),
            after,
            runs,
        ),
    })
}

fn submit_fill_copies_with(
    device: &Arc<crate::api::device::DeviceInner>,
    runs: &[FillCopyRun<'_>],
    encode_runs: impl FnOnce(
        &Arc<crate::api::device::DeviceInner>,
        &[Arc<dyn DeviceCompletion>],
        &[FillCopyRun<'_>],
    ) -> Result<Committed, EncodeFailure>,
) -> Result<graph::NativeGraphCompletion, CallError> {
    if runs.is_empty() {
        return Err(CallError::Workflow(crate::api::WorkflowError::Empty));
    }
    seismic_memory::assert_blocking_allocation_allowed("submit_fill_copies");
    let refused = |why: String| CallError::Execution(ExecutionError::SubmissionFailed(why));
    for run in runs {
        if !Arc::ptr_eq(run.source.device(), device) || !Arc::ptr_eq(run.destination.device(), device) {
            return Err(refused("a fill copy tensor belongs to another device".into()));
        }
        if run.source.is_slab_view() || run.destination.is_slab_view() {
            return Err(refused("a fill copy cannot transfer a slab view directly".into()));
        }
        if run.destination.is_read_only()
            && !(run.destination.is_host_mirror_of(run.source)
                && run.source_offset == run.destination_offset)
        {
            return Err(refused("a fill copy destination is read-only".into()));
        }
        let within = |tensor: &crate::api::tensor::TensorInner, offset: u64| {
            offset.checked_add(run.bytes).is_some_and(|end| end <= tensor.byte_len())
        };
        if !within(run.source, run.source_offset) || !within(run.destination, run.destination_offset) {
            return Err(refused("a fill copy range lies outside its tensor".into()));
        }
    }
    for run in runs {
        run.source.wait_adopted().map_err(CallError::Execution)?;
        run.destination.wait_adopted().map_err(CallError::Execution)?;
    }
    let access = merge_access(runs.iter().flat_map(|run| {
        [
            (run.source.allocation().clone(), false),
            (run.destination.allocation().clone(), true),
        ]
    }));
    let mut issued = IssuedWork(None);
    let permits = access
        .iter()
        .map(|(allocation, write)| allocation.acquire_for_device(*write))
        .collect::<Vec<_>>();
    let _order = device
        .native
        .order
        .lock()
        .expect("native submission order lock is never poisoned");
    let queue = NativeQueue::on_fill_copies(device);
    let mut after: Vec<Arc<dyn DeviceCompletion>> = Vec::new();
    for (allocation, write) in &access {
        for fence in allocation.queue_order(queue, *write).map_err(CallError::Execution)? {
            if !after.iter().any(|known| Arc::ptr_eq(known, &fence)) {
                after.push(fence);
            }
        }
    }
    device.ran_work();
    let encoded = encode_runs(device, &after, runs);
    let mut lease = graph_replays::BindingLease::new();
    for (allocation, _) in &access {
        lease.push(allocation.clone());
    }
    let (route, lease) = resolve_encoded_lease(encoded, lease)?;
    let route = issued.0.insert(route);
    let completion: Arc<dyn DeviceCompletion> = route.clone();
    for (allocation, write) in &access {
        allocation.record_device_use(crate::storage::DeviceQueue::Native(queue), completion.clone(), *write);
    }
    drop(permits);
    Ok(graph::NativeGraphCompletion::from_submission(NativeSubmission {
        route: issued.take(),
        gates: Vec::new(),
        barriers: Vec::new(),
        _lease: lease,
    }))
}

fn resolve_encoded_lease(
    encoded: Result<Committed, EncodeFailure>,
    lease: graph_replays::BindingLease,
) -> Result<(Arc<RouteSubmission>, graph_replays::BindingLease), CallError> {
    match encoded.map(RouteSubmission::Committed).or_else(EncodeFailure::completion) {
        Ok(route) => Ok((Arc::new(route), lease)),
        Err(err) => {
            if matches!(err, CallError::Unfenced { .. }) {
                lease.quarantine();
            }
            Err(err)
        }
    }
}

/// Mirror `bytes` bytes from pinned host upload storage `host` into its paired
/// device VRAM allocation `device_alloc` on `NativeQueue::Compute`, so shared
/// launch-control tensors returned by [`graph::NativeGraphFamilySlot::upload`]
/// are read from L1/L2-cached VRAM by every subsequent compute submission in
/// stream order with zero host synchronization.
pub(super) fn submit_upload_mirror(
    device: &Arc<DeviceInner>,
    host: &Arc<Allocation>,
    device_alloc: &Arc<Allocation>,
    bytes: u64,
) -> Result<(), ExecutionError> {
    if bytes == 0 {
        return Ok(());
    }
    let OpenedKind::Cuda(opened) = &device.kind else {
        unreachable!("submit_upload_mirror is only called when device.mirrors_upload_to_device() is true");
    };
    let access = merge_access([(host.clone(), false), (device_alloc.clone(), true)]);
    let permits = access
        .iter()
        .map(|(allocation, write)| allocation.acquire_for_device(*write))
        .collect::<Vec<_>>();
    let _order = device
        .native
        .order
        .lock()
        .expect("native submission order lock is never poisoned");
    let queue = NativeQueue::Compute;
    let mut after: Vec<Arc<dyn DeviceCompletion>> = Vec::new();
    for (allocation, write) in &access {
        for fence in allocation.queue_order(queue, *write)? {
            if !after.iter().any(|known| Arc::ptr_eq(known, &fence)) {
                after.push(fence);
            }
        }
    }
    device.ran_work();
    let encoded = cuda::encode_upload_mirror(opened.service(), &after, host, device_alloc, bytes);
    let route = Arc::new(match encoded {
        Ok(committed) => RouteSubmission::Committed(committed),
        Err(failure) => {
            if let Some(committed) = failure.committed {
                let completion: Arc<dyn DeviceCompletion> = Arc::new(RouteSubmission::Committed(committed));
                for (allocation, write) in &access {
                    allocation.record_device_use(crate::storage::DeviceQueue::Native(queue), completion.clone(), *write);
                }
            }
            return Err(match failure.error {
                CallError::Execution(error) => error,
                CallError::Unfenced { issue, fence } => {
                    let mut lease = graph_replays::BindingLease::new();
                    for (allocation, _) in &access {
                        lease.push(allocation.clone());
                    }
                    lease.quarantine();
                    let issue = match *issue {
                        CallError::Execution(exec) => exec,
                        other => ExecutionError::SubmissionFailed(other.to_string()),
                    };
                    ExecutionError::IssueAndCompletionFailed {
                        issue: Box::new(issue),
                        completion: Box::new(fence),
                    }
                }
                other => ExecutionError::SubmissionFailed(other.to_string()),
            });
        }
    });
    let completion: Arc<dyn DeviceCompletion> = route;
    for (allocation, write) in &access {
        allocation.record_device_use(crate::storage::DeviceQueue::Native(queue), completion.clone(), *write);
    }
    drop(permits);
    Ok(())
}

/// Each resident launch's barrier of `list` (`NativeLaunch::resident`), once:
/// the host address of its give-up word, with the allocation of `access`
/// that keeps it alive.
fn resident_barriers(list: &impl DispatchList, access: &[(Arc<Allocation>, bool)]) -> Vec<ResidentBarrier> {
    let mut barriers: Vec<ResidentBarrier> = Vec::new();
    let mut bound = Vec::new();
    for index in 0..list.count() {
        bound.clear();
        let dispatch = list.dispatch(index, &mut bound);
        for barrier in dispatch.launches.iter().flatten().filter_map(|launch| launch.barrier) {
            let (allocation, offset) = bound[dispatch.kernel.argument(barrier)];
            let base = allocation
                .storage()
                .host_address()
                .expect("a resident launch's barrier is host-addressed scratch: only Metal runs resident launches");
            // SAFETY: the barrier's checked bytes lie inside the bound view.
            let give_up = unsafe { base.as_ptr().add((offset + seismic_lang::registry::RESIDENT_GIVE_UP_BYTE) as usize) } as usize;
            if barriers.iter().any(|known| known.give_up == give_up) {
                continue;
            }
            let (held, _) = access
                .iter()
                .find(|(held, _)| allocation.shares_access_with(held))
                .expect("a submission's access names every allocation its launches bind");
            barriers.push(ResidentBarrier { give_up, _held: held.clone() });
        }
    }
    barriers
}

/// A resident launch's barrier, read once its submission completes.
struct ResidentBarrier {
    /// The host address of its give-up word.
    give_up: usize,
    /// Keeps the word's storage alive.
    _held: Arc<Allocation>,
}

impl ResidentBarrier {
    /// Whether a threadgroup of a launch over this barrier stopped waiting
    /// for the others: the device did not hold its grid at once, so the
    /// launch's results are not its kernel's. The word stays set, the one
    /// word of `sync` scratch no launch restores: a host reset races the
    /// work queued after it, and a grid sized at half of what the cores hold
    /// that still was not co-resident is a broken premise, so it is
    /// terminal (`ExecutionError::DeviceLost`).
    fn gave_up(&self) -> bool {
        // SAFETY: the address is a word of storage `_held` keeps alive; the
        // device's writes are visible once the work completed.
        unsafe { std::sync::atomic::AtomicU32::from_ptr(self.give_up as *mut u32) }
            .load(std::sync::atomic::Ordering::Acquire)
            != 0
    }
}

/// Issued work's retirement, until its [`NativeSubmission`] takes it: on
/// unwind it waits for the work, so nothing the work uses is released
/// while it runs.
struct IssuedWork(Option<Arc<RouteSubmission>>);

impl IssuedWork {
    fn take(mut self) -> Arc<RouteSubmission> {
        self.0.take().expect("issued work has a route")
    }
}

impl Drop for IssuedWork {
    fn drop(&mut self) {
        if let Some(route) = &self.0 {
            route.retire();
        }
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_AFTER_PUBLICATION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Evaluated physical work of every launch, in encode order. Recording it
/// requires no per-launch timestamps and does not change device dispatch.
fn launch_labels(list: &impl DispatchList, repetitions: usize) -> Vec<trace::TracedLaunch> {
    let mut labels = Vec::new();
    for _ in 0..repetitions {
        for index in 0..list.count() {
            let dispatch = list.dispatch(index, &mut Vec::new());
            let mut occurrences = vec![0; dispatch.launches.len()];
            for launch in dispatch
                .kernel
                .abi
                .dispatch_order(dispatch.rounds)
            {
                labels.push(trace::TracedLaunch {
                    entry: dispatch.kernel.name.clone(),
                    launch,
                    occurrence: occurrences[launch],
                    geometry: dispatch.launches[launch].map(|geometry| {
                        trace::TracedLaunchGeometry {
                            workgroups: geometry.groups,
                            threads_per_workgroup: geometry.threads,
                            shared_bytes: geometry.shared_bytes,
                        }
                    }),
                    device: None,
                });
                occurrences[launch] += 1;
            }
        }
    }
    labels
}

/// One submission's work as its backend encodes it: `list` `repetitions`
/// times on `queue`, after the work of the other native queue `after` names,
/// which only a backend with a fill queue beside compute has. `timed` (a
/// launch-detail trace and the launch count) encodes every launch in its own
/// timed unit; `observed` says whether its device time is read; `retained`
/// keeps the formed functions alive with the submission.
struct Encoding<'a, L> {
    device_id: u64,
    list: &'a L,
    repetitions: usize,
    timed: Option<(&'a trace::TraceSink, usize)>,
    observed: bool,
    retained: &'a Arc<dyn std::any::Any + Send + Sync>,
    queue: NativeQueue,
    after: &'a [Arc<dyn DeviceCompletion>],
    after_transfers: &'a [transfer::TransferSync],
    leading_copies: &'a [LeadingCopy],
    #[cfg(target_os = "macos")]
    signal_metal: Option<(&'a seismic_metal::SharedEvent, u64)>,
}

/// Encode and commit `work`.
fn encode(first: &NativePrepared, work: &Encoding<'_, impl DispatchList>) -> Result<Committed, EncodeFailure> {
    #[cfg(target_os = "macos")]
    let Encoding { device_id: _, list, repetitions, timed, observed, retained: _, queue, after: _, after_transfers, leading_copies: _, signal_metal } = *work;
    #[cfg(not(target_os = "macos"))]
    let Encoding { device_id: _, list, repetitions, timed, observed, retained: _, queue, after: _, after_transfers: _, leading_copies: _ } = *work;
    #[cfg(target_os = "macos")]
    let mut buffers = Vec::new();
    assert!(
        matches!(first.route, NativeRoute::Cuda { .. }) || queue == NativeQueue::Compute,
        "only CUDA runs native compute work on the fill queue"
    );
    match &first.route {
        NativeRoute::Cpu(cpu::CpuRoute { opened, .. })
        | NativeRoute::CompiledCpu { opened, .. } => {
            let (outcome, interval, launches) = cpu::run(opened, list, repetitions, timed.is_some());
            Ok(Committed::Cpu { outcome, interval, launches })
        }
        #[cfg(target_os = "macos")]
        NativeRoute::Metal { opened, .. } => {
            let mut batch = match timed {
                Some((sink, _)) => {
                    seismic_metal::DirectBatch::timed(opened.service(), sink.metal_timestamps())
                }
                None if observed => seismic_metal::DirectBatch::observed(opened.service()),
                None => seismic_metal::DirectBatch::new(opened.service()),
            }
            .map_err(CallError::Execution)
            .map_err(EncodeFailure::uncommitted)?;
            for sync in after_transfers {
                if let Some((event, value)) = sync.metal_wait() {
                    batch
                        .wait_event(event, value)
                        .map_err(CallError::Execution)
                        .map_err(EncodeFailure::uncommitted)?;
                }
            }
            let mut typed = Vec::new();
            let timelines = |batch: &mut seismic_metal::DirectBatch, boundary: usize| {
                for operation in list.timelines(boundary) {
                    let timeline::TimelineKind::Metal(timeline) = operation.timeline.kind() else {
                        unreachable!("a run binds timelines of its own device");
                    };
                    match operation.action {
                        timeline::TimelineAction::Wait => batch
                            .wait_event(&timeline.gate, operation.value)
                            .map_err(CallError::Execution)?,
                        timeline::TimelineAction::Signal => {
                            batch.signal_event(&timeline.reached, operation.value)
                        }
                    }
                }
                Ok::<(), CallError>(())
            };
            // Encode launch `ordinal` of dispatch `index`.
            let mut launch = |batch: &mut seismic_metal::DirectBatch, index: usize, ordinal: usize| {
                buffers.clear();
                let dispatch = list.dispatch(index, &mut buffers);
                let NativeRoute::Metal {
                    launches: pipelines,
                    ..
                } = &dispatch.kernel.route
                else {
                    unreachable!("one device has one native route");
                };
                let Some(launch) = &dispatch.launches[ordinal] else {
                    batch.skip();
                    return Ok(());
                };
                // A launch its conditions leave out of this run: the cached
                // order of the others stands.
                if !list.encodes(index, ordinal) {
                    batch.skip();
                    return Ok(());
                }
                typed.clear();
                typed.extend(buffers.iter().map(|(allocation, offset)| {
                    (metal_buffer(allocation), *offset)
                }));
                // A grid's binding is its three words: a `&tensor[3] i32`
                // binds with canonical strides and never as a slab
                // view (`NativePrepared::reads_grid`).
                let grid = launch
                    .grid
                    .map(|buffer| typed[dispatch.kernel.argument(buffer)]);
                batch
                    .encode(&seismic_metal::DirectLaunch {
                        pipeline: pipelines.pipeline(ordinal),
                        buffers: &typed,
                        words: word_bytes(dispatch.words),
                        scalar_results: dispatch
                            .kernel
                            .scalar_slots()
                            .map(|slots| (metal_buffer(slots), 0)),
                        threadgroups: launch.groups,
                        grid,
                        threads_per_threadgroup: launch.threads,
                        threadgroup_bytes: launch.shared_bytes,
                    })
                    .map_err(CallError::Execution)
            };
            let mut encode_all = |batch: &mut seismic_metal::DirectBatch| {
                if timed.is_some() {
                    // A timed batch times each launch in its own encoder, in
                    // submission order: its labels are in that order.
                    for _ in 0..repetitions {
                        for index in 0..list.count() {
                            timelines(batch, index)?;
                            let dispatch = list.dispatch(index, &mut Vec::new());
                            for ordinal in dispatch
                                .kernel
                                .abi
                                .dispatch_order(dispatch.rounds)
                            {
                                launch(batch, index, ordinal)?;
                            }
                        }
                        timelines(batch, list.count())?;
                    }
                } else {
                    let mut scheduled = |schedule: &hazard::Schedule| {
                        for step in &schedule.0 {
                            match *step {
                                hazard::Scheduled::Timelines(boundary) => {
                                    timelines(batch, boundary)?
                                }
                                hazard::Scheduled::Level(launches) => batch.group(launches),
                                hazard::Scheduled::Launch { index, ordinal } => {
                                    launch(batch, index, ordinal)?
                                }
                            }
                        }
                        Ok(())
                    };
                    let derive = || hazard::Schedule(hazard::schedule(list, repetitions));
                    match list.runs() {
                        Some(runs) => {
                            // A schedule holds no parameter: its shape is
                            // its plans, its repetitions and a fixed-size
                            // digest of how their reaches meet.
                            let key = {
                                let mut scratch = first
                                    .public_device
                                    .native
                                    .metal_placement
                                    .lock()
                                    .expect("metal placement scratch is never poisoned");
                                hazard::schedule_key(&mut scratch, &runs, repetitions, list)
                            };
                            let schedules = &first.public_device.native.metal_schedules;
                            let budget = metal_schedule_budget(first.public_device.native.graph_budget());
                            schedules.with_unbound(&key, budget, derive, |schedule| scheduled(schedule))?
                        }
                        None => scheduled(&derive())?,
                    }
                }
                Ok::<(), CallError>(())
            };
            match encode_all(&mut batch) {
                Ok(()) => {
                    if let Some((event, value)) = signal_metal {
                        batch.signal_event(event, value);
                    }
                    Ok(Committed::Metal(batch.commit()))
                }
                Err(error) => Err(EncodeFailure {
                    error,
                    committed: batch.abandon().map(Committed::Metal),
                }),
            }
        }
        NativeRoute::Cuda { opened, .. } => cuda::encode(
            opened.service(),
            &first.public_device.native.cuda_replays,
            first.public_device.native.graph_budget(),
            &first.public_device.native,
            work,
        ),
        #[cfg(not(target_os = "macos"))]
        NativeRoute::Vulkan { opened, .. } => vulkan::encode(
            opened.service(),
            &first.public_device.native.vulkan_replays,
            first.public_device.native.graph_budget(),
            work,
        ),
    }
}

/// Encoding failed: the error, and the device work committed before it,
/// which runs on the storage the work touches ([`Self::completion`]).
pub(super) struct EncodeFailure {
    pub(super) error: CallError,
    pub(super) committed: Option<Committed>,
}

impl EncodeFailure {
    /// The submission's outcome: work committed before the failure is
    /// issued work whose completion reports the failure; only entirely
    /// unissued work is refused at once.
    fn completion(self) -> Result<RouteSubmission, CallError> {
        match self.committed {
            Some(submitted) => Ok(RouteSubmission::Failed(Box::new(IssuedFailure {
                submitted,
                issue: self.error,
            }))),
            None => Err(self.error),
        }
    }

    /// A failure before any device work was committed.
    fn uncommitted(error: CallError) -> Self {
        Self {
            error,
            committed: None,
        }
    }
}

fn validate_output(
    result: usize,
    tensor: &Arc<TensorInner>,
    device: DeviceIdentity,
    representation: RepresentationId,
    extents: &[u64],
) -> Result<(), CallError> {
    if tensor.is_read_only() {
        return Err(CallError::Execution(ExecutionError::SubmissionFailed(
            "native result cannot write a mapped tensor".into(),
        )));
    }
    let descriptor = tensor.descriptor();
    if descriptor.device != device {
        return Err(CallError::Output(OutputError::WrongDevice { result }));
    }
    if descriptor.representation != representation {
        return Err(CallError::Output(OutputError::WrongRepresentation {
            result,
        }));
    }
    if descriptor.extents.len() != extents.len() {
        return Err(CallError::Output(OutputError::ShapeMismatch {
            result,
            axis: descriptor.extents.len().min(extents.len()),
        }));
    }
    for (axis, (actual, expected)) in descriptor.extents.iter().zip(extents).enumerate() {
        if actual != expected {
            return Err(CallError::Output(OutputError::ShapeMismatch {
                result,
                axis,
            }));
        }
    }
    let layout = crate::layout::canonical(representation, extents).map_err(CallError::Execution)?;
    if descriptor.strides != layout.strides || descriptor.byte_len != layout.byte_len {
        return Err(CallError::Output(OutputError::NoncanonicalLayout {
            result,
        }));
    }
    Ok(())
}

fn tensor_error(error: crate::api::TensorError) -> CallError {
    match error {
        crate::api::TensorError::Execution(error) => CallError::Execution(error),
        other => CallError::Execution(ExecutionError::AllocationFailed(other.to_string())),
    }
}

fn evaluate_compiled(
    expression: &CompiledNat,
    values: &InvocationValues,
) -> Result<u64, CallError> {
    expression.evaluate_u64(values).map_err(|error| {
        CallError::Execution(ExecutionError::SubmissionFailed(format!(
            "native ABI expression failed after invocation validation: {error:?}"
        )))
    })
}

fn native_words(
    schema: &CallSchema,
    abi: &abi::PreparedAbi,
    specialization: &NativeSpecialization,
    arguments: &[ArgumentValue],
    results: &[Option<NativeTensorSpec>],
    values: &InvocationValues,
) -> Result<Vec<u64>, CallError> {
    let mut words = Vec::with_capacity(abi::native_word_count(schema, abi));
    for dimension in schema.dimensions() {
        match values.get(dimension.symbol) {
            Some(SymbolValue::Nat(value)) => words.push(word(SymbolValue::Nat(value))?),
            _ => panic!("validated invocation omitted a native ABI dimension"),
        }
    }
    for (parameter, argument) in schema.parameters().iter().zip(arguments) {
        match (&parameter.kind, argument) {
            (ParameterKind::Tensor { .. }, ArgumentValue::Tensor(tensor)) => {
                words.extend_from_slice(&tensor.extents);
                words.extend_from_slice(&tensor.strides);
            }
            (ParameterKind::Tensor { .. }, _) => {
                panic!("validated native tensor argument is not a tensor")
            }
            (ParameterKind::Scalar { symbol, .. } | ParameterKind::Index { symbol, .. }, _) => {
                words.push(word(
                    values.get(*symbol).expect("validated scalar disappeared"),
                )?);
            }
            (ParameterKind::Range { start, end, .. }, _) => {
                words.push(word(
                    values
                        .get(*start)
                        .expect("validated range start disappeared"),
                )?);
                words.push(word(
                    values.get(*end).expect("validated range end disappeared"),
                )?);
            }
        }
    }
    for spec in results.iter().flatten() {
        words.extend_from_slice(&spec.extents);
        words.extend_from_slice(&spec.strides);
    }
    // A call emits no operand until a sealed graph pairs it
    // (`abi::emitted_words`).
    words.extend(std::iter::repeat_n(0, abi::emitted_words(abi)));
    for address in &abi.runtime_parameters {
        words.push(address.value(specialization));
    }
    Ok(words)
}

fn word(value: SymbolValue) -> Result<u64, CallError> {
    value.try_word64().map_err(|error| {
        CallError::Execution(ExecutionError::ConstructionContradiction(format!(
            "native ABI quantity does not fit its word: {error:?}"
        )))
    })
}

fn scalar_value(dtype: seismic_lang::types::DType, value: u64) -> ArgumentValue {
    match dtype {
        seismic_lang::types::DType::F32 => ArgumentValue::F32(f32::from_bits(value as u32)),
        seismic_lang::types::DType::F16 => ArgumentValue::F16(value as u16),
        seismic_lang::types::DType::BF16 => ArgumentValue::BF16(value as u16),
        seismic_lang::types::DType::I32 => ArgumentValue::I32(value as u32 as i32),
        seismic_lang::types::DType::U32 => ArgumentValue::U32(value as u32),
        seismic_lang::types::DType::U64 => ArgumentValue::U64(value),
        seismic_lang::types::DType::Bool => ArgumentValue::Bool(value != 0),
    }
}

fn read_word(bytes: &[u8], word: usize) -> u64 {
    let start = word * ResultClass::WORD_BYTES as usize;
    u64::from_le_bytes(
        bytes[start..start + ResultClass::WORD_BYTES as usize]
            .try_into()
            .expect("native scalar word"),
    )
}

/// Canonical execution identity fingerprint for an authored native artifact.
///
/// Covers the compiled artifact payload, every execution-affecting field of each
/// [`NativeLaunch`] (including dispatch activation `when` and co-residency
/// `resident`), [`NativeRepeat`] rounds, [`NativeScratch`] declarations (including
/// `when`, `operand`, and `emission`), record flags, and resolved host-word
/// conditions so qualification receipts can never collide across distinct
/// execution descriptors.
fn compute_authored_execution_digest(
    artifact: &str,
    launches: &[seismic_lang::checked::NativeLaunch],
    repeat: Option<&seismic_lang::checked::NativeRepeat>,
    scratch: &[seismic_lang::checked::NativeScratch],
    records: &[Vec<bool>],
    conditions: &[Vec<(usize, u64, seismic_lang::checked::Encoded)>],
) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(b"native-authored-execution-v3\0");
    h.update((artifact.len() as u64).to_le_bytes());
    h.update(artifact.as_bytes());
    h.update((launches.len() as u64).to_le_bytes());
    for launch in launches {
        let repr = format!(
            "{}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}",
            launch.kernel,
            launch.when,
            launch.resident,
            launch.groups,
            launch.grid,
            launch.group_extent,
            launch.shared_bytes,
            launch.conditions,
            launch.params,
            launch.staging
        );
        h.update((repr.len() as u64).to_le_bytes());
        h.update(repr.as_bytes());
    }
    let repeat_repr = format!("{repeat:?}");
    h.update((repeat_repr.len() as u64).to_le_bytes());
    h.update(repeat_repr.as_bytes());
    h.update((scratch.len() as u64).to_le_bytes());
    for s in scratch {
        let repr = format!(
            "{}|{:?}|{}|{:?}|{:?}|{:?}",
            s.name, s.bytes, s.sync, s.when, s.operand, s.emission
        );
        h.update((repr.len() as u64).to_le_bytes());
        h.update(repr.as_bytes());
    }
    h.update((records.len() as u64).to_le_bytes());
    for launch_rec in records {
        h.update((launch_rec.len() as u64).to_le_bytes());
        for &is_rec in launch_rec {
            h.update([u8::from(is_rec)]);
        }
    }
    let cond_repr = format!("{conditions:?}");
    h.update((cond_repr.len() as u64).to_le_bytes());
    h.update(cond_repr.as_bytes());
    crate::telemetry::hex(&h.finalize())
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use seismic_lang::checked::{check_source_with, SourceFile, SourceSet};

    /// A module built without seismic-build (which rejects this at build
    /// time) reaches preparation, which rejects it before compiling.
    #[test]
    #[ignore = "requires Metal device"]
    fn metal_preparation_rejects_implementations_beyond_the_buffer_table() {
        let parameters = (0..29)
            .map(|index| format!("x{index}: &tensor[N] f32"))
            .collect::<Vec<_>>()
            .join(", ");
        let module = check_source_with(
            SourceSet::new(vec![SourceFile {
                path: "wide.seismic".into(),
                text: format!("fn wide[N]({parameters}) -> tensor[N] f32:\n    let mut output = tensor[N] f32\n    for i in 0..N:\n        output[i] = x0[i]\n    return output\n\nnative wide for metal from \"wide.metal\":\n    launch wide:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n"),
            }]),
            &mut |_entry: &str, _native: &NativeImplementation| {
                Ok::<_, std::convert::Infallible>(Some("kernel void wide() {}\n".into()))
            },
        )
        .expect("wide source checks");
        let entry = module.entry_named("wide").expect("wide entry");
        let device = crate::devices::Devices::discover(&[])
            .expect("device discovery")
            .open_backend(BackendName::Metal)
            .expect("Metal device");
        match NativePrepared::prepare(
            &device,
            &module,
            entry,
            ElementBindings::default(),
            NativeSpecialization::new(),
            None,
        ) {
            Err(PrepareError::Preparation(PreparationError::NativeBufferSlots {
                entry,
                slots,
                limit,
            })) => {
                assert_eq!(entry, "wide");
                assert_eq!(slots, 32);
                assert_eq!(limit, 31);
            }
            Err(other) => panic!("unexpected preparation error: {other:?}"),
            Ok(_) => panic!("32 Metal buffer slots were prepared"),
        }
    }

    /// A resident launch's grid is `RESIDENT`: half of what the cores hold
    /// of its pipeline at once, never more than its work bound, and the
    /// launch names its barrier's ABI buffer.
    #[test]
    #[ignore = "requires Metal device"]
    fn a_resident_launch_dispatches_at_most_half_of_what_the_cores_hold() {
        let module = check_source_with(
            SourceSet::new(vec![SourceFile {
                path: "spread.seismic".into(),
                text: "fn spread[N](x: &mut tensor[N] f32):\n    for i in 0..N:\n        x[i] = 0.0\n\nnative spread for metal from \"spread.metal\":\n    scratch barrier bytes (16) sync\n    launch spread resident (barrier):\n        threadgroups (N, 1, 1)\n        threads_per_threadgroup (256, 1, 1)\n".into(),
            }]),
            &mut |_entry: &str, _native: &NativeImplementation| {
                Ok::<_, std::convert::Infallible>(Some("kernel void spread() {}\n".into()))
            },
        )
        .expect("spread source checks");
        let entry = module.entry_named("spread").expect("spread entry");
        let device = crate::devices::Devices::discover(&[])
            .expect("device discovery")
            .open_backend(BackendName::Metal)
            .expect("Metal device");
        let prepared = NativePrepared::prepare(
            &device,
            &module,
            entry,
            ElementBindings::default(),
            NativeSpecialization::new(),
            None,
        )
        .expect("spread prepares");
        let NativeRoute::Metal { opened, launches } = &prepared.route else {
            unreachable!("a Metal device's route");
        };
        let cores = opened.info().properties().units.get();
        let pipeline = launches.pipeline(0);
        let available = opened.max_workgroup_bytes();
        let resident = metal_resident_groups(
            u64::MAX,
            cores,
            pipeline.max_threads_per_threadgroup(),
            256,
            available,
            pipeline.static_threadgroup_bytes(),
        );
        for (work, expected) in [(1, 1), (resident, resident), (resident + 1, resident), (1 << 20, resident)] {
            let geometry = prepared
                .launches_at(&|name| (name == "N").then_some(work))
                .expect("spread's launches")
                .geometry[0]
                .expect("the launch is active");
            assert_eq!(geometry.groups, [expected, 1, 1], "work {work}, {cores} cores");
            assert_eq!(geometry.barrier, Some(1), "the barrier follows x");
        }
    }

    /// A launch condition reads its own word of its parameter: of a launch
    /// under `unless (policy[2])` and `if (policy[0])`, word 2 and word 0
    /// of the bound view decide alone, at the view's offset (one rule,
    /// `condition_holds`, every run-encoding backend reads).
    #[test]
    #[ignore = "requires Metal device"]
    fn an_indexed_launch_condition_reads_its_word() {
        let module = check_source_with(
            SourceSet::new(vec![SourceFile {
                path: "policy.seismic".into(),
                text: "const WHOLE = 2\n\nfn fill[N](policy: &tensor[3] i32, x: &mut tensor[N] f32):\n    for i in 0..N:\n        x[i] = 0.0\n\nnative fill for metal from \"fill.metal\":\n    launch fill:\n        threadgroups (1, 1, 1)\n        unless (policy[WHOLE])\n        if (policy[0])\n        threads_per_threadgroup (1, 1, 1)\n".into(),
            }]),
            &mut |_entry: &str, _native: &NativeImplementation| {
                Ok::<_, std::convert::Infallible>(Some("kernel void fill() {}\n".into()))
            },
        )
        .expect("policy source checks");
        let entry = module.entry_named("fill").expect("fill entry");
        let device = crate::devices::Devices::discover(&[])
            .expect("device discovery")
            .open_backend(BackendName::Metal)
            .expect("Metal device");
        let prepared = NativePrepared::prepare(
            &device,
            &module,
            entry,
            ElementBindings::default(),
            NativeSpecialization::new(),
            None,
        )
        .expect("fill prepares");
        // A view of three words past a leading word, so the offset counts.
        let allocation = crate::memory::Charges::tally(&device).allocate_mapped_zeroed(seismic_topology::Contract::Words, 16, 16).expect("shared words");
        let base = allocation.storage().host_address().expect("host-addressed words");
        let store = |word: usize, value: u32| unsafe {
            std::sync::atomic::AtomicU32::from_ptr(base.as_ptr().add(4 + 4 * word).cast())
                .store(value, std::sync::atomic::Ordering::Release)
        };
        // The launch's conditions read `policy`, buffer 0, bound at byte 4.
        let encodes = || {
            prepared.conditions(0).iter().all(|&(buffer, index, encoded)| {
                assert_eq!(buffer, 0, "the conditions read policy");
                condition_holds(&allocation, 4 + 4 * index, encoded)
            })
        };
        for (set, cleared, encoded) in [(1, 0, true), (1, 1, false), (0, 0, false), (0, 1, false)] {
            store(0, set);
            store(2, cleared);
            // The other word never decides.
            store(1, 7);
            assert_eq!(encodes(), encoded, "policy[0] {set}, policy[2] {cleared}");
        }
    }
}

/// One sealed plan's run in a submission ([`DispatchList::runs`]): the
/// plan, what its graphs are keyed by (`graph::PlanShape`), the run's calls,
/// its timeline nodes, each where it sits from the run's first call (where
/// graphs hold none, each ends a graph whether or not the run binds it,
/// [`graph_segments`]), where the span marks its graphs hold sit, whether
/// its plan is launched (`NativeGraphDraft::seal_launched`), and whether
/// its graph holds its timeline nodes.
#[derive(Clone)]
pub(crate) struct PlanRun {
    pub(crate) plan: u64,
    /// Compiled launch-family / `CUfunction` regime fingerprint, shared by
    /// independently sealed plans that invoke the same compiled kernels.
    pub(crate) regime: u64,
    pub(crate) layout: u64,
    pub(crate) calls: Range<usize>,
    pub(crate) timelines: Vec<(usize, timeline::TimelineNode)>,
    /// The span marks inside its graphs, each the call it precedes, in
    /// order (`NativeGraphPlan::held_marks`).
    pub(crate) marks: Vec<usize>,
    pub(crate) launched: bool,
    /// Whether its graph holds the timeline nodes inside it, as nodes of
    /// its own (`NativeGraphPlan::holds_timelines`).
    pub(crate) holds_timelines: bool,
    /// Whether its layout's CUDA graph holds a leading host-to-device upload
    /// mirror memcpy node (`NativeGraphPlan::mirrors_upload`).
    pub(crate) mirrors_upload: bool,
    /// Its layout's graph ([`LayoutGraph`]): its words, a word per call of
    /// the run, and the plans it is recorded from.
    pub(crate) graph: Arc<LayoutGraph>,
}

/// The calls of `list` a graph each, every range with the boundary that
/// ends it: those between timeline operations and, where the list is made
/// of `runs`, between runs and at each run's timeline nodes its graphs do
/// not hold (a graph is one run's, divided where its plan may bind a
/// timeline, so a run binding none there divides alike), from a leading
/// empty range for the operations before the first call to the range
/// ending at the list's end. A boundary that divides only runs or unbound
/// nodes has no timeline operations. A run whose graph holds the timeline
/// nodes inside it ([`PlanRun::holds_timelines`]) is not divided at them.
/// A stamp divides only where no graph holds
/// its mark ([`PlanRun::marks`]): at a run's edges and in lists launched one
/// by one, where it falls between launches on the stream and a graph is not
/// cut.
pub(super) fn graph_segments(list: &impl DispatchList, runs: Option<&[PlanRun]>) -> Vec<(Range<usize>, usize)> {
    let runs = runs.unwrap_or_default();
    let starts = runs
        .iter()
        .flat_map(|run| {
            let bounds = run.timelines.iter().filter(|_| !run.holds_timelines);
            std::iter::once(run.calls.start).chain(bounds.map(|&(position, _)| run.calls.start + position))
        })
        .collect::<std::collections::BTreeSet<_>>();
    let mut segments = Vec::new();
    let mut first = 0;
    for boundary in 0..=list.count() {
        let divides = boundary > first && starts.contains(&boundary);
        let inside = || runs.iter().find(|run| run.inside(boundary));
        let held = || inside().is_some_and(|run| run.holds(boundary));
        let stamped = !list.stamps(boundary).is_empty() && !held();
        let timelines = !list.timelines(boundary).is_empty()
            && !inside().is_some_and(|run| run.holds_timelines);
        if boundary == list.count() || timelines || stamped || divides {
            segments.push((first..boundary, boundary));
            first = boundary;
        }
    }
    segments
}

impl PlanRun {
    /// Whether `boundary` of the list lies inside the run, between two of
    /// its calls.
    fn inside(&self, boundary: usize) -> bool {
        self.calls.start < boundary && boundary < self.calls.end
    }

    /// Whether a graph of the run holds its marks at `boundary` of the list.
    fn holds(&self, boundary: usize) -> bool {
        self.inside(boundary) && self.marks.binary_search(&(boundary - self.calls.start)).is_ok()
    }

    /// The run's timeline nodes its graph of `calls` holds, each the call of
    /// the list it precedes, with what it does, in order: those strictly
    /// inside the graph, of a run whose graph holds them.
    pub(super) fn held_timelines<'a>(&'a self, calls: &Range<usize>) -> impl Iterator<Item = (usize, timeline::TimelineNode)> + 'a {
        let inside = calls.start + 1..calls.end;
        let start = self.calls.start;
        self.timelines
            .iter()
            .filter(move |_| self.holds_timelines)
            .map(move |&(position, node)| (start + position, node))
            .filter(move |(at, _)| inside.contains(at))
    }
}

/// The shapes a sealed-plan submission's graphs are recorded and replayed
/// under ([`graph_replays::Replays`]): a graph is one run's calls between
/// timeline nodes ([`graph_segments`]), and its key is what fixes its form
/// wherever it runs (`graph::PlanShape`): on CUDA the run's layout, the
/// calls' place in the run and the words the backend adds (`form`: the
/// launches its layout's graph holds of each call, [`LayoutForms`]),
/// every class, block, place and encoding of the layout replaying the
/// graph; elsewhere the run's plan with the launches the calls encode. No
/// key holds an address: a run on any place or slot replays its shape's
/// graph, updated to what it binds.
pub(super) struct ReplayKeys<'a> {
    pub(super) runs: Vec<PlanRun>,
    /// The launches each call encodes, where they are part of the shape
    /// (none on CUDA, which enables a graph's launches by parameter).
    pub(super) encoded: Option<&'a [Vec<bool>]>,
}

impl ReplayKeys<'_> {
    /// The graph of the segment of `calls`, which lies in one run, with the
    /// backend's words `form`, the launch parameters `launch_bound`, and any
    /// timeline-word parameters `word_bound`.
    pub(super) fn shaped(
        &self,
        calls: &Range<usize>,
        form: impl IntoIterator<Item = u64>,
        launch_bound: Vec<u64>,
        word_bound: Vec<u64>,
        deps: Vec<graph_replays::WeakDep>,
    ) -> graph_replays::Shaped {
        graph_replays::Shaped {
            key: self.key(calls, form),
            regime: self.run(calls).regime,
            launch_bound,
            word_bound,
            deps,
        }
    }

    /// The plan of the run `calls` lie in.
    pub(super) fn plan(&self, calls: &Range<usize>) -> u64 {
        self.run(calls).plan
    }

    /// Whether the run `calls` lie in is of a launched plan
    /// (`NativeGraphDraft::seal_launched`).
    pub(super) fn launched(&self, calls: &Range<usize>) -> bool {
        self.run(calls).launched
    }

    /// The words of the graph of `calls`, which lie in one run, a word per
    /// call ([`LayoutForms`]).
    pub(super) fn form(&self, calls: &Range<usize>) -> &[u64] {
        let run = self.run(calls);
        &run.graph.form[calls.start - run.calls.start..calls.end - run.calls.start]
    }

    /// The marks the graph of `calls` holds, each the call of the list it
    /// precedes, in order: those strictly inside it.
    pub(super) fn marks(&self, calls: &Range<usize>) -> impl Iterator<Item = usize> + '_ {
        let run = self.run(calls);
        let inside = calls.start + 1..calls.end;
        run.marks.iter().map(|mark| run.calls.start + mark).filter(move |mark| inside.contains(mark))
    }

    /// The stamps of a sampled run at the marks the graph of `calls` holds,
    /// in order; none where the run isn't sampled.
    pub(super) fn stamps<'l>(&self, list: &'l impl DispatchList, calls: &Range<usize>) -> Vec<&'l spans::Stamp> {
        let mut marks = self.marks(calls).collect::<Vec<_>>();
        marks.dedup();
        marks.into_iter().flat_map(|mark| list.stamps(mark)).collect()
    }

    /// The run `calls` lie in.
    fn run(&self, calls: &Range<usize>) -> &PlanRun {
        let at = self.runs.partition_point(|run| run.calls.end <= calls.start);
        &self.runs[at]
    }

    /// The key of the segment of `calls`, which lies in one run, with the
    /// backend's words `form`.
    fn key(&self, calls: &Range<usize>, form: impl IntoIterator<Item = u64>) -> Vec<u64> {
        let run = self.run(calls);
        assert!(
            run.calls.start <= calls.start && calls.end <= run.calls.end,
            "a graph's calls lie in one run"
        );
        let shape = match self.encoded {
            None => run.layout,
            Some(_) => run.plan,
        };
        let mut key = vec![shape, (calls.start - run.calls.start) as u64, (calls.end - run.calls.start) as u64];
        if let Some(encoded) = self.encoded {
            key.extend(encoded_words(encoded, calls.clone()));
        }
        key.extend(form);
        key
    }
}

/// The encoded launches of `calls` as words of a replay key, one bit a
/// launch: two submissions of one plan encoding different launches replay
/// different graphs.
pub(super) fn encoded_words(encoded: &[Vec<bool>], calls: Range<usize>) -> Vec<u64> {
    let mut words = Vec::new();
    for (bit, launch) in encoded[calls].iter().flatten().enumerate() {
        if bit % 64 == 0 {
            words.push(0);
        }
        if *launch {
            *words.last_mut().expect("a word per 64 launches") |= 1 << (bit % 64);
        }
    }
    words
}

#[cfg(test)]
mod issue_lifecycle_tests {
    use super::*;
    use seismic_lang::checked::{check_source, SourceFile, SourceSet};

    fn cpu_noop() -> Arc<NativePrepared> {
        static KERNELS: CpuNativeKernels = CpuNativeKernels {
            digest: "issue-lifecycle-unwind",
            elements: &[],
            launches: &[CpuLaunchVariants {
                kernel: "entry",
                variants: &crate::native::cpu::UNRUN_VARIANTS,
            }],
        };
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "unwind.seismic".into(),
            text: "fn entry(x: &mut tensor[1] f32):\n    return\n\nnative entry for cpu from \"entry.rs\":\n    launch entry:\n        threadgroups (1, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n".into(),
        }])).unwrap();
        let device = crate::devices::Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
        NativePrepared::prepare(&device, &module, module.entry_named("entry").unwrap(),
            ElementBindings::new(), NativeSpecialization::new(), Some(&KERNELS)).unwrap()
    }

    #[test]
    fn issued_failure_returns_its_completion_and_reports_issue_and_retirement() {
        let issue = CallError::Workflow(crate::api::WorkflowError::Empty);
        assert!(matches!(EncodeFailure::uncommitted(issue.clone()).completion(), Err(error) if error == issue));
        for outcome in [Ok(()), Err(ExecutionError::SubmissionFailed("retire failed".into()))] {
            let route = EncodeFailure {
                error: issue.clone(),
                committed: Some(Committed::Cpu { outcome: outcome.clone(), interval: (1., 2.), launches: None }),
            }
            .completion()
            .ok()
            .expect("issued work returns its completion");
            assert_eq!(route.completed(), outcome.clone().map(|()| true));
            let expected = match outcome {
                Ok(()) => issue.clone(),
                Err(fence) => CallError::Unfenced { issue: Box::new(issue.clone()), fence },
            };
            assert_eq!(route.finish(), Err(expected));
        }
    }

    /// A failure after the work is issued and fenced unwinds through its
    /// retirement, releasing the submission's permits and order lock: the
    /// storage it touched stays ordered after the work and usable.
    #[test]
    fn unwinding_after_issue_retires_the_work_and_releases_submission_locks() {
        let kernel = cpu_noop();
        let device = kernel.public_device.clone();
        let tensor = Arc::new(TensorInner::zeros(&crate::memory::Charges::tally(&device), seismic_lang::registry::dense(
            seismic_lang::types::DType::F32), &[1]).unwrap());
        let mut args = EncodedArgs::new();
        args.push_tensor(tensor.clone());
        let call = kernel.prepare_call(&mut ScratchArena::new(crate::memory::Charges::tally(&device)), args, None, Parking::Unanswered).unwrap();
        let calls = [call];
        FAIL_AFTER_PUBLICATION.set(true);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            StandaloneCalls { kernel: &kernel, calls: &calls }.submit(1, false).map(drop)
        }));
        assert!(outcome.is_err(), "the injected failure unwinds");
        assert!(!FAIL_AFTER_PUBLICATION.get());
        assert!(!matches!(device.native.order.try_lock(), Err(std::sync::TryLockError::WouldBlock)),
            "the order lock is released");
        assert!(tensor.allocation().try_acquire(true).is_some(), "the device permit is released");
    }

    #[test]
    fn prepared_packed_projection_marks_only_compute_launch_smt_eligible() {
        static KERNELS: CpuNativeKernels = CpuNativeKernels {
            digest: "smt-projection-route",
            elements: &[],
            launches: &[
                CpuLaunchVariants {
                    kernel: "form",
                    variants: &crate::native::cpu::UNRUN_VARIANTS,
                },
                CpuLaunchVariants {
                    kernel: "proj_rows",
                    variants: &crate::native::cpu::UNRUN_VARIANTS,
                },
            ],
        };
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "proj.seismic".into(),
            text: "\
fn proj[M, N, K](x: &tensor[M, K] f32, w: &tensor[N, K] W) -> tensor[M, N] f32:
    let mut out = tensor[M, N] f32
    parallel for m in 0..M:
        parallel for n in 0..N:
            let mut sum = 0.0
            for k in 0..K:
                sum = sum + x[m, k] * f32(w[n, k])
            out[m, n] = sum
    return out

projection quantized for cpu:
    let FORM_ROWS = M for tiled
    params (ROWS in [8, 4, 2, 1] default 8, arithmetic form INT8 in [0, 1] default 0 for tiled)
    scratch quantized bytes (M * ceil_div(K, Q8_VALUES) * Q8_BYTES) operand formed (INT8 == 1) for tiled
    scratch rows bytes (M * K * 4) operand rows for tiled
    launch form for tiled:
        threadgroups (FORM_ROWS, 1, 1)
        threads_per_threadgroup (1, 1, 1)

native proj for cpu from \"proj.rs\":
    project quantized tiled (W) over (M, K) operand (x)
    launch proj_rows:
        threadgroups (ceil_div(N, ROWS), 1, 1)
        threads_per_threadgroup (1, 1, 1)
"
            .into(),
        }]))
        .expect("proj source checks");
        let entry = module.entry_named("proj").expect("proj entry");
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(BackendName::Cpu)
            .unwrap();
        let q4k = seismic_lang::registry::representation("q4k@rows8").expect("q4k@rows8 representation");
        let prepared = NativePrepared::prepare(
            &device,
            &module,
            entry,
            ElementBindings::new().bind("W", q4k),
            NativeSpecialization::new().with_param("ROWS", 8).with_param("INT8", 1),
            Some(&KERNELS),
        )
        .expect("packed projection prepares");
        let NativeRoute::Cpu(route) = &prepared.route else {
            unreachable!("CPU device prepares a CPU route");
        };
        assert_eq!(route.smt_single_row_dim, vec![None, Some(0)]);
        // Staging/form launch stays on physical cores even at M == 1.
        assert_eq!(
            cpu::smt_step_workers(8, 16, route.workers[0], route.smt_single_row_dim[0], &[1, 2560, 2560], 64),
            8
        );
        // Compute launch scales to sibling count at logical M == 1.
        assert_eq!(
            cpu::smt_step_workers(8, 16, route.workers[1], route.smt_single_row_dim[1], &[1, 2560, 2560], 64),
            16
        );
        // Compute launch stays on physical cores at M > 1.
        assert_eq!(
            cpu::smt_step_workers(8, 16, route.workers[1], route.smt_single_row_dim[1], &[2, 2560, 2560], 64),
            8
        );

        // Unpacked weight binding (f32) is never SMT-eligible.
        let f32_rep = seismic_lang::registry::representation("f32").expect("f32 representation");
        let unpacked = NativePrepared::prepare(
            &device,
            &module,
            entry,
            ElementBindings::new().bind("W", f32_rep),
            NativeSpecialization::new().with_param("ROWS", 8).with_param("INT8", 0),
            Some(&KERNELS),
        )
        .expect("unpacked projection prepares");
        let NativeRoute::Cpu(unpacked_route) = &unpacked.route else {
            unreachable!("CPU device prepares a CPU route");
        };
        assert_eq!(unpacked_route.smt_single_row_dim, vec![None, None]);

        let x = Arc::new(
            TensorInner::zeros(&crate::memory::Charges::tally(&device), f32_rep, &[1, 16]).unwrap(),
        );
        let w = Arc::new(
            TensorInner::zeros(&crate::memory::Charges::tally(&device), f32_rep, &[16, 16]).unwrap(),
        );
        let mut args = EncodedArgs::new();
        args.push_tensor(x);
        args.push_tensor(w);
        let call = unpacked
            .prepare_call(
                &mut ScratchArena::new(crate::memory::Charges::tally(&device)),
                args,
                None,
                Parking::Unanswered,
            )
            .unwrap();
        let calls = [call];
        StandaloneCalls { kernel: &unpacked, calls: &calls }
            .submit(1, false)
            .unwrap();
    }

    #[test]
    fn standalone_awaited_calls_require_kernel_parking() {
        for borrow in ["&", "&await ", "&await mut "] {
            let module = check_source(SourceSet::new(vec![SourceFile {
                path: "standalone-park.seismic".into(),
                text: format!("fn entry(words: {borrow}tensor[1] i32):\n    return\n"),
            }])).unwrap();
            let entry = module.entry(module.entry_named("entry").unwrap(),
                &seismic_lang::entry::ElementBindings::default()).unwrap();
            for backend in [BackendName::Cpu, BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
                let result = validate_standalone_parking(entry.schema(), backend, Parking::Unanswered);
                if borrow.contains("await") && !backend.parks_in_kernels() {
                    assert_eq!(result, Err(CallError::Workflow(crate::api::WorkflowError::ParkRequiresGraph)));
                } else {
                    result.unwrap();
                }
                // Answered, it waits for nothing: every backend calls it.
                validate_standalone_parking(entry.schema(), backend, Parking::Answered).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use seismic_lang::checked::{check_source_with, SourceFile, SourceSet};

    /// A launch no call at the specialization activates is not formed, so
    /// its pipeline geometry is never evaluated: a guarded launch's extent
    /// need hold only under its guard (here `P` threads, zero where
    /// `RO == 0`, as `attention_prefill_rotate` declares), and the launches
    /// that are formed take theirs.
    #[test]
    fn an_inactive_launch_has_no_pipeline_geometry() {
        let module = check_source_with(
            SourceSet::new(vec![SourceFile {
                path: "rotate.seismic".into(),
                text: "fn rotate[N, P, RO](x: &mut tensor[N] f32, pairs: &tensor[P] f32, form: &tensor[RO] i32):\n    \
                       for i in 0..N:\n        x[i] = 0.0\n\n\
                       native rotate for vulkan from \"rotate.comp\":\n    static (P, RO)\n    \
                       where RO <= 1 and (RO == 0 or P > 0)\n    launch body:\n        \
                       threadgroups (N, 1, 1)\n        threads_per_threadgroup (64, 1, 1)\n    \
                       launch rotate when RO == 1:\n        threadgroups (N, 1, 1)\n        \
                       threads_per_threadgroup (ceil_div(P, 32) * 32, 1, 1)\n"
                    .into(),
            }]),
            &mut |_entry: &str, _native: &NativeImplementation| {
                Ok::<_, std::convert::Infallible>(Some("void body() {}\nvoid rotate() {}\n".into()))
            },
        )
        .expect("rotate source checks");
        let entry = module.entry_named("rotate").expect("rotate entry");
        let implementation = module
            .native_implementation(entry, BackendName::Vulkan)
            .expect("Vulkan implementation")
            .at_device(&seismic_lang::device::BackendFloor(BackendName::Vulkan));
        let geometry = |pairs, rotates| {
            let specialization = NativeSpecialization::new()
                .with_static("P", pairs)
                .with_static("RO", rotates);
            let formed = formed_launches(&implementation, &specialization);
            pipeline_geometry("rotate", &implementation, &specialization, &formed)
                .expect("every formed launch has threads")
        };
        let body = Some(PipelineGeometry { threads: [64, 1, 1], shared_bytes: 0 });
        assert_eq!(geometry(0, 0), vec![body, None]);
        assert_eq!(
            geometry(4, 1),
            vec![body, Some(PipelineGeometry { threads: [32, 1, 1], shared_bytes: 0 })]
        );
    }

    /// A request's admission is decided without a device, by preparation's own
    /// checks: admitted where the declaration takes it, refused with
    /// preparation's message where it does not, and unchecked, never
    /// admitted, where the decision reads a device.
    #[test]
    fn a_request_is_admitted_refused_or_left_to_a_device_without_one() {
        let module = check_source_with(
            SourceSet::new(vec![SourceFile {
                path: "parts.seismic".into(),
                text: "fn parts[N](x: &mut tensor[N] f32):\n    for i in 0..N:\n        x[i] = 0.0\n\n\
                       native parts for cuda from \"parts.cu\":\n    static (N)\n    params (PARTS in [1, 2, 4] default 1)\n    \
                       where PARTS <= N and PARTS <= device.subgroup_width\n    launch parts:\n        \
                       threadgroups (PARTS, 1, 1)\n        threads_per_threadgroup (1, 1, 1)\n\n\
                       native parts for vulkan from \"parts.comp\":\n    static (N)\n    params (PARTS in [1, 2, 4] default 1)\n    \
                       where PARTS <= N\n    launch parts:\n        threadgroups (PARTS, 1, 1)\n        \
                       threads_per_threadgroup (1, 1, 1)\n"
                    .into(),
            }]),
            &mut |_entry: &str, _native: &NativeImplementation| {
                Ok::<_, std::convert::Infallible>(Some("void parts() {}\n".into()))
            },
        )
        .expect("parts source checks");
        let entry = module.entry_named("parts").expect("parts entry");
        let admit = |backend, n, parts| {
            admission(
                &module,
                entry,
                &ElementBindings::default(),
                backend,
                NativeSpecialization::new().with_static("N", n).with_param("PARTS", parts),
                None,
            )
        };
        assert_eq!(admit(BackendName::Vulkan, 4, 2), NativeAdmission::Admitted);
        assert_eq!(
            admit(BackendName::Vulkan, 2, 4),
            NativeAdmission::Refused("`parts`: configuration violates the native `where` condition".into())
        );
        assert_eq!(
            admit(BackendName::Vulkan, 4, 3),
            NativeAdmission::Refused("`parts`: native parameter `PARTS` does not admit 3".into())
        );
        assert_eq!(
            admit(BackendName::Metal, 4, 2),
            NativeAdmission::Refused("`parts` has no native implementation for `metal`".into())
        );
        // Its `where` holds or fails only on a device's warp width.
        assert_eq!(
            admit(BackendName::Cuda, 4, 2),
            NativeAdmission::Unchecked(
                "`parts`: its `cuda` declaration reads `device.subgroup_width`, which only a device binds".into()
            )
        );
    }
}

#[cfg(test)]
mod resident_grid_tests {
    use super::metal_resident_groups;

    #[test]
    fn metal_resident_groups_caps_at_one_threadgroup_per_core() {
        // M1 8-core AGX G13G with `resident_reverse` (64 threads, 16 B shared):
        // previously 8 * (1024 / 64) / 2 = 64 groups (8/core), which exceeded
        // per-core co-residency and failed the grid barrier 3/3 times at N=64.
        assert_eq!(metal_resident_groups(64, 8, 1024, 64, 32_768, 16), 8);
        assert_eq!(metal_resident_groups(1 << 20, 8, 1024, 64, 32_768, 16), 8);
        // Work smaller than `cores` stays bounded by `work`.
        assert_eq!(metal_resident_groups(1, 8, 1024, 64, 32_768, 16), 1);
        assert_eq!(metal_resident_groups(4, 8, 1024, 64, 32_768, 16), 4);
        // Tiny threadgroups never explode per-core group counts.
        assert_eq!(metal_resident_groups(1 << 20, 8, 1024, 1, 32_768, 16), 8);
        assert_eq!(metal_resident_groups(1 << 20, 20, 1024, 64, 32_768, 16), 20);
        // Heavy threadgroups exceeding half of a core's thread or threadgroup-memory
        // limit keep the 50% core margin (`cores / 2`).
        assert_eq!(metal_resident_groups(1 << 20, 8, 1024, 1024, 32_768, 16), 4);
        assert_eq!(metal_resident_groups(1 << 20, 8, 1024, 64, 32_768, 24_576), 4);
        // Unstated core count (1 core) always yields at least 1 group.
        assert_eq!(metal_resident_groups(1 << 20, 1, 1024, 1024, 32_768, 32_768), 1);
    }
}

#[cfg(test)]
mod graph_segments_tests {
    use super::timeline::TimelineNode;
    use super::{graph_segments, Dispatch, DispatchList, LayoutGraph, PlanRun};
    use crate::storage::Allocation;
    use std::sync::Arc;

    struct StubList {
        count: usize,
    }

    impl DispatchList for StubList {
        fn count(&self) -> usize {
            self.count
        }
        fn dispatch<'s>(&'s self, _index: usize, _buffers: &mut Vec<(&'s Allocation, u64)>) -> Dispatch<'s> {
            unreachable!("graph_segments never dispatches")
        }
        fn reaches(&self, _index: usize, _reaches: &mut Vec<super::hazard::Reach>) {}
        fn runs(&self) -> Option<Vec<PlanRun>> {
            None
        }
        fn encodes(&self, _index: usize, _ordinal: usize) -> bool {
            true
        }
    }

    #[test]
    fn direct_fallback_splits_internal_timelines() {
        let list = StubList { count: 4 };
        let graph = Arc::new(LayoutGraph::new(Arc::from([]), Vec::new()));

        // A graphed CUDA run holding an internal Signal at boundary 2 stays unsplit
        // because the CUDA graph itself owns the word-write node.
        let graphed_run = PlanRun {
            plan: 1,
            regime: 1,
            layout: 1,
            calls: 0..4,
            timelines: vec![(2, TimelineNode::Signal)],
            marks: vec![1],
            launched: false,
            holds_timelines: true,
            mirrors_upload: false,
            graph: graph.clone(),
        };
        assert_eq!(graph_segments(&list, Some(&[graphed_run])), vec![(0..4, 4)]);

        // When a run falls back to direct stream-ordered launch (e.g. due to
        // cross-port external aliasing), `launched: true` MUST pair with
        // `holds_timelines: false` and `marks: []` so `graph_segments` splits
        // at internal timeline boundaries and `cuda::issue` emits every signal/wait.
        let direct_run = PlanRun {
            plan: 1,
            regime: 1,
            layout: 1,
            calls: 0..4,
            timelines: vec![(2, TimelineNode::Signal)],
            marks: Vec::new(),
            launched: true,
            holds_timelines: false,
            mirrors_upload: false,
            graph,
        };
        assert_eq!(graph_segments(&list, Some(&[direct_run])), vec![(0..2, 2), (2..4, 4)]);
    }

    #[test]
    fn cuda_fill_commit_issue_and_completion_failure_quarantines_source_and_destination_on_owner_drop() {
        use super::*;
        use seismic_lang::registry::BackendName;
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(BackendName::Cpu)
            .unwrap();
        let make_tensor = |fill: u8| {
            let repr = seismic_lang::registry::dense(seismic_lang::types::DType::I32);
            crate::api::tensor::TensorInner::from_host(
                &crate::memory::Charges::tally(&device),
                repr,
                &[4],
                &[fill; 16],
            )
            .unwrap()
        };

        // Case 1: proven pre-issue `ExecutionError::SubmissionFailed` through `cuda::commit_batch_error`
        // remains `CallError::Execution` (retryable) and drops source/destination cleanly on owner drop.
        let src_ok = make_tensor(1);
        let dst_ok = make_tensor(2);
        let weak_src_ok = Arc::downgrade(src_ok.allocation());
        let weak_dst_ok = Arc::downgrade(dst_ok.allocation());
        let run_ok = FillCopyRun {
            source: &src_ok,
            source_offset: 0,
            destination: &dst_ok,
            destination_offset: 0,
            bytes: 16,
        };
        let Err(err_ok) = submit_fill_copies_with(&device, &[run_ok], |_, _, _| {
            Err(EncodeFailure::uncommitted(cuda::commit_batch_error(
                ExecutionError::SubmissionFailed("synthetic proven pre-issue failure".into()),
            )))
        }) else {
            panic!("proven pre-issue failure must return Err");
        };
        assert!(matches!(err_ok, CallError::Execution(ExecutionError::SubmissionFailed(_))));
        drop(src_ok);
        drop(dst_ok);
        assert!(weak_src_ok.upgrade().is_none(), "proven pre-issue error must release source");
        assert!(weak_dst_ok.upgrade().is_none(), "proven pre-issue error must release destination");

        // Case 2: commit-time `ExecutionError::IssueAndCompletionFailed` through `cuda::commit_batch_error`
        // surfaces as `CallError::Unfenced` and quarantines BOTH source and destination backings across
        // owner drop via `submit_fill_copies_with`'s `BindingLease`.
        let src_unfenced = make_tensor(3);
        let dst_unfenced = make_tensor(4);
        let weak_src_unfenced = Arc::downgrade(src_unfenced.allocation());
        let weak_dst_unfenced = Arc::downgrade(dst_unfenced.allocation());
        let run_unfenced = FillCopyRun {
            source: &src_unfenced,
            source_offset: 0,
            destination: &dst_unfenced,
            destination_offset: 0,
            bytes: 16,
        };
        let Err(err_unfenced) = submit_fill_copies_with(&device, &[run_unfenced], |_, _, _| {
            Err(EncodeFailure::uncommitted(cuda::commit_batch_error(
                ExecutionError::IssueAndCompletionFailed {
                    issue: Box::new(ExecutionError::SubmissionFailed(
                        "synthetic end-event record failure".into(),
                    )),
                    completion: Box::new(ExecutionError::SynchronizationFailed(
                        "synthetic stream synchronize failure".into(),
                    )),
                },
            )))
        }) else {
            panic!("commit-time IssueAndCompletionFailed must return Err");
        };
        assert!(matches!(err_unfenced, CallError::Unfenced { .. }));
        drop(src_unfenced);
        drop(dst_unfenced);
        assert!(
            weak_src_unfenced.upgrade().is_some(),
            "unfenced IssueAndCompletionFailed must quarantine source allocation across owner drop"
        );
        assert!(
            weak_dst_unfenced.upgrade().is_some(),
            "unfenced IssueAndCompletionFailed must quarantine destination allocation across owner drop"
        );
    }

    #[test]
    fn whole_step_graph_hold_debits_exclusively_across_live_reservations() {
        use super::{GraphCensus, GraphHold};
        let device = crate::devices::Devices::discover(&[])
            .expect("discover devices")
            .open_backend(seismic_lang::registry::BackendName::Cpu)
            .expect("open CPU device");
        let hold = Arc::new(
            GraphHold::whole_step(&device, 64, 1).expect("reserve 1 whole-step graph"),
        );
        let full = hold.census();
        assert_eq!(hold.debited_census(), GraphCensus::default());

        // First live compile debits the full census of `hold`.
        let first = hold
            .try_reserve_whole_step(full)
            .expect("first live compile reserves full hold census");
        assert_eq!(hold.debited_census(), full);

        // Second concurrent compile against the SAME hold MUST be refused while
        // the first reservation is live (cannot over-borrow the full census).
        assert!(
            hold.try_reserve_whole_step(full).is_none(),
            "second live compile must not over-borrow an already-debited GraphHold"
        );
        let one_launch = GraphCensus::graph(GraphCensus::launch(0)).unwrap();
        assert!(
            hold.try_reserve_whole_step(one_launch).is_none(),
            "even a 1-launch graph must be refused when hold census is fully debited"
        );

        // Dropping the first reservation credits the hold back so a subsequent
        // compile succeeds.
        drop(first);
        assert_eq!(hold.debited_census(), GraphCensus::default());
        let second = hold
            .try_reserve_whole_step(full)
            .expect("compile succeeds once prior reservation is dropped");
        assert_eq!(hold.debited_census(), full);
        drop(second);
        assert_eq!(hold.debited_census(), GraphCensus::default());
    }

    #[test]
    fn mftsy8_authored_execution_digest_distinguishes_launch_when_and_resident() {
        use seismic_lang::checked::{
            CmpOp, NativeCondition, NativeLaunch, NativeNatExpr, NativeRepeat, NativeScratch,
            ResidentLaunch,
        };

        let one = [
            NativeNatExpr::Constant(1),
            NativeNatExpr::Constant(1),
            NativeNatExpr::Constant(1),
        ];
        let base_launch = NativeLaunch {
            kernel: "k_main".to_string(),
            params: vec![],
            reads: vec![],
            alike: None,
            staging: false,
            when: None,
            groups: one.clone(),
            grid: None,
            conditions: vec![],
            group_extent: one,
            shared_bytes: NativeNatExpr::Constant(0),
            resident: None,
        };

        let mut when_launch = base_launch.clone();
        when_launch.when = Some(NativeCondition::Compare {
            comparison: CmpOp::Eq,
            left: NativeNatExpr::Constant(1),
            right: NativeNatExpr::Constant(1),
        });

        let mut resident_launch = base_launch.clone();
        resident_launch.resident = Some(ResidentLaunch {
            barrier: "sync_bar".to_string(),
        });

        let repeat_1 = NativeRepeat {
            first: 0,
            launches: 1,
            count: NativeNatExpr::Constant(1),
        };
        let repeat_2 = NativeRepeat {
            first: 0,
            launches: 1,
            count: NativeNatExpr::Constant(2),
        };

        let scratch_always = NativeScratch {
            name: "tmp".to_string(),
            bytes: NativeNatExpr::Constant(64),
            sync: false,
            when: None,
            operand: None,
            emission: None,
        };
        let mut scratch_cond = scratch_always.clone();
        scratch_cond.when = Some(NativeCondition::Compare {
            comparison: CmpOp::Eq,
            left: NativeNatExpr::Constant(1),
            right: NativeNatExpr::Constant(1),
        });

        let artifact = "compiled-binary-payload";
        let records = vec![vec![false]];
        let conditions = vec![vec![]];

        let d_base = super::compute_authored_execution_digest(
            artifact,
            std::slice::from_ref(&base_launch),
            None,
            &[],
            &records,
            &conditions,
        );
        let d_when = super::compute_authored_execution_digest(
            artifact,
            &[when_launch],
            None,
            &[],
            &records,
            &conditions,
        );
        let d_resident = super::compute_authored_execution_digest(
            artifact,
            &[resident_launch],
            None,
            &[],
            &records,
            &conditions,
        );
        let d_repeat_1 = super::compute_authored_execution_digest(
            artifact,
            std::slice::from_ref(&base_launch),
            Some(&repeat_1),
            &[],
            &records,
            &conditions,
        );
        let d_repeat_2 = super::compute_authored_execution_digest(
            artifact,
            std::slice::from_ref(&base_launch),
            Some(&repeat_2),
            &[],
            &records,
            &conditions,
        );
        let d_scratch_always = super::compute_authored_execution_digest(
            artifact,
            std::slice::from_ref(&base_launch),
            None,
            &[scratch_always],
            &records,
            &conditions,
        );
        let d_scratch_cond = super::compute_authored_execution_digest(
            artifact,
            &[base_launch],
            None,
            &[scratch_cond],
            &records,
            &conditions,
        );

        assert_ne!(
            d_base, d_when,
            "identical launch code with different `launch.when` must produce distinct execution_digest"
        );
        assert_ne!(
            d_base, d_resident,
            "identical launch code with different `launch.resident` must produce distinct execution_digest"
        );
        assert_ne!(
            d_when, d_resident,
            "distinct `launch.when` and `launch.resident` descriptors must produce distinct execution_digest"
        );
        assert_ne!(
            d_base, d_repeat_1,
            "repeat=None vs repeat=1 must produce distinct execution_digest"
        );
        assert_ne!(
            d_repeat_1, d_repeat_2,
            "repeat=1 vs repeat=2 must produce distinct execution_digest"
        );
        assert_ne!(
            d_scratch_always, d_scratch_cond,
            "distinct `scratch.when` predicates must produce distinct execution_digest"
        );
    }
}
