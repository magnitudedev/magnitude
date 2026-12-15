//! Seismic devices, tensors and programs. Generated Rust bindings implement
//! [`kernel::KernelEntry`]. Runtime-discovered modules use [`dynamic`].

pub use seismic_runtime::api::{
    ExecutionError, RefusalReading, TargetError, LaunchProgram, ProgramStatistic, StatisticValue,
};
pub use kernel::{DeviceSpec, FixedExactKernel};
pub use seismic_runtime::{
    CalibrationFailure, CalibrationRecord, DevicePhysics, DialectVersionFloor,
    MatrixLayoutTransparency,
};
pub use seismic_runtime::floor;
pub use seismic_runtime::host_trace;
pub use seismic_runtime::hardware_profile::HardwareProfile;
#[cfg(feature = "machine-line")]
pub use seismic_runtime::hardware_profile::{HARDWARE_PROBE_REV, line};
pub use seismic_runtime::probes::NAMESPACE as PROBES_NAMESPACE;
pub use seismic_lang::precision::{
    CandidateCost, CandidateMenu, CandidateSummary, CandidateToken, DeclaredProvenance,
    EmpiricalErrorObservation, FidelityMargin, Finite, Limit, MeasuredErrorSummary,
    ObservableTarget, PrecisionBound, PrecisionContract, PrecisionPolicy, SelectionConstraints,
    SpecialPolicy, Tolerance,
};
pub use cpu::repack::ScaledCodeRows;
pub use seismic_runtime::compile_cache::SEISMIC_COMPILER_BUILD_ID;
pub use seismic_runtime::{BatchOpKind, DeviceLocalHeadroom, DirectExternalOp, HostTierHeadroom};
/// Numerical comparison helpers used by validation frontends, and the one
/// selector of the backends a test runs on.
pub mod testing {
    /// One calibrated ledger-bound device with private stores and a run-local
    /// record. No numerical-only qualification or serving cache is reused.
    #[cfg(feature = "machine-line")]
    pub fn discover_for_step_experiment(
        paths: &[std::path::PathBuf],
    ) -> Result<super::Devices, super::DiscoveryError> {
        seismic_runtime::devices::Devices::discover_for_step_experiment(paths)
            .map(|inner| super::Devices { inner })
    }

    /// Resolve the exact call and inspect the qualification image against
    /// the supplied target. The host owns the actual fixture tensors.
    #[cfg(feature = "fixtures")]
    pub fn verify_qualification_bind<E: crate::kernel::DirectEntry>(
        host: &crate::Device,
        target: &crate::DeviceSpec,
        spec: &E::Spec,
        regime: crate::kernel::RowRegime,
        args: &crate::kernel::DispatchEncoder<'_>,
        history_tokens: Option<&crate::measure::pricing::ObservedHistory>,
        scan_visits: Option<&crate::measure::pricing::RecurrentScanVisits>,
        fixed_exact: bool,
    ) -> Result<(), String> {
        let precision = E::spec_precision(spec);
        let bindings = host.resolve_entry_bindings(
            E::SOURCE_MODULE, E::ENTRY_NAME, &E::encode_spec(spec), precision, args,
        ).map_err(|e| e.to_string())?;
        crate::fixtures::verify_qualification_bind(
            host.inner(), target, E::SOURCE_MODULE, E::ENTRY_NAME, &bindings,
            precision, regime, args.as_runtime(), history_tokens, scan_visits, fixed_exact,
        )
    }


    /// The logits harness and numerical fixtures form and record evidence
    /// only within this invocation. Serving cannot construct this catalog.
    #[cfg(any(feature = "machine-line", feature = "fixtures"))]
    pub fn discover_for_numerical_qualification(
        paths: &[std::path::PathBuf],
    ) -> Result<super::Devices, super::DiscoveryError> {
        seismic_runtime::devices::Devices::discover_for_numerical_qualification(paths)
            .map(|inner| super::Devices { inner })
    }

    pub use seismic_runtime::observation::{compare_element, ElementComparison};
    use super::{Availability, BackendName, DeviceTopology, Executor};

    /// The backend the test runner requests
    /// ([`seismic_lang::registry::requested_test_backend`]), recorded as the
    /// current test asking it: a test that chooses its devices by it is a
    /// device test, judged by what it ran
    /// ([`seismic_lang::registry::record_test_asked`]).
    pub fn requested_backend() -> Option<BackendName> {
        let requested = seismic_lang::registry::requested_test_backend();
        seismic_lang::registry::record_test_asked(requested);
        requested
    }
    pub use seismic_lang::registry::record_test_selected_none as record_selected_none;
    pub use seismic_lang::registry::{
        test_setup_only as setup_only, TEST_SETUP_CHECKED as SETUP_CHECKED,
        TEST_SETUP_UNCHECKED as SETUP_UNCHECKED,
    };

    /// Open a numerical test session with its own ledger and no timing authority.
    #[cfg(feature = "fixtures")]
    pub fn open_numerical_fixture(
        devices: &super::Devices,
        id: super::ExecutorId,
    ) -> Result<super::Device, super::OpenError> {
        devices.inner.open_numerical_fixture(id).map(|inner| super::Device { inner })
    }

    /// Open executor `id` of `devices` with `options` as a device of its
    /// own, charging `stores`, shared with no other open: a test's, beside
    /// other tests in one process, reads and bounds what its own stores
    /// count ([`super::memory::Tally`]).
    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_own(
        devices: &super::Devices,
        id: super::ExecutorId,
        options: super::DeviceOptions,
        stores: Vec<std::sync::Arc<dyn super::memory::Store>>,
    ) -> Result<super::Device, super::OpenError> {
        devices.inner.open_own(id, options, stores).map(|inner| super::Device { inner })
    }

    /// [`open_own`] of the first executor of `backend`.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_backend_own(
        devices: &super::Devices,
        backend: BackendName,
        options: super::DeviceOptions,
        stores: Vec<std::sync::Arc<dyn super::memory::Store>>,
    ) -> Result<super::Device, super::OpenError> {
        open_own(devices, devices.inner.executor_of(backend)?, options, stores)
    }

    /// Open executor `id` of `devices` with `options` as a device of its
    /// own ([`open_own`]) over unbounded tallies of its stores
    /// ([`super::Devices::tallies`]): the device, and its device store's
    /// tally, which a test reads and bounds.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_tallied(
        devices: &super::Devices,
        id: super::ExecutorId,
        options: super::DeviceOptions,
    ) -> Result<(super::Device, super::memory::Tally), super::OpenError> {
        let tallies = devices.tallies(id);
        let stores = tallies.iter().map(|tally| std::sync::Arc::new(tally.clone()) as std::sync::Arc<dyn super::memory::Store>).collect();
        let device = open_own(devices, id, options, stores)?;
        let identity = device.topology().store_identity(device.device_store()).expect("the device store is of its topology");
        let tally = tallies.into_iter().find(|tally| super::memory::Store::identity(tally) == &identity).expect("a tally of every store the device reaches");
        Ok((device, tally))
    }

    /// [`open_tallied`] of the first executor of `backend`.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_backend_tallied(
        devices: &super::Devices,
        backend: BackendName,
        options: super::DeviceOptions,
    ) -> Result<(super::Device, super::memory::Tally), super::OpenError> {
        open_tallied(devices, devices.inner.executor_of(backend)?, options)
    }

    /// The executor a test runs `backend` on: the first available one of
    /// it in `topology`, where the runner requests `backend` or none. A
    /// test runs on each backend this names one for, and fails where it
    /// does not open. Where the runner requests `backend` and the host has
    /// no available executor of it this panics, naming what discovery
    /// listed: a run never passes by skipping the backend it was booked
    /// for.
    pub fn selected(topology: &DeviceTopology, backend: BackendName) -> Option<&Executor> {
        selected_under(requested_backend(), topology, backend)
    }

    /// [`selected`] under the backend `requested`.
    fn selected_under(requested: Option<BackendName>, topology: &DeviceTopology, backend: BackendName) -> Option<&Executor> {
        if let Some(requested) = requested.filter(|requested| *requested != backend) {
            // Selecting `backend`, the test selects none of the backend the run requests.
            seismic_lang::registry::record_test_selected_none(requested);
            return None;
        }
        let found = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == backend && matches!(executor.availability(), Availability::Available));
        if found.is_none() && requested.is_some() {
            let listed = topology
                .executors()
                .iter()
                .filter(|executor| executor.backend() == backend)
                .map(|executor| format!("{}: {:?}", executor.selector(), executor.availability()))
                .collect::<Vec<_>>();
            panic!("the run requests {backend:?}, and this host has no available {backend:?} executor: {listed:?}");
        }
        if found.is_none() {
            seismic_lang::registry::record_test_selected_none(backend);
        }
        found
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// A run that requests a backend the host lacks panics naming it, a
        /// run that requests another backend or none selects nothing of it
        /// quietly, and a requested backend the host has is selected.
        #[test]
        fn a_requested_backend_the_host_lacks_panics() {
            let devices = super::super::Devices::discover(&[]).expect("devices are discovered");
            let topology = devices.topology();
            let available = |backend| selected_under(None, &topology, backend).is_some();
            assert!(available(BackendName::Cpu), "every host has the CPU");
            assert!(selected_under(Some(BackendName::Cpu), &topology, BackendName::Cpu).is_some());
            let missing = [BackendName::Cuda, BackendName::Metal, BackendName::Vulkan]
                .into_iter()
                .find(|backend| !available(*backend))
                .expect("no host has CUDA and Metal and Vulkan all");
            assert!(selected_under(Some(BackendName::Cpu), &topology, missing).is_none());
            assert!(selected_under(None, &topology, missing).is_none());
            let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| selected_under(Some(missing), &topology, missing).is_some()))
                .expect_err("the requested backend is missing");
            let message = panic.downcast_ref::<String>().expect("a formatted panic");
            assert!(message.contains(&format!("no available {missing:?} executor")), "{message}");
        }
    }
}
pub use seismic_runtime::memory::{process_footprint, ProcessFootprint, ProcessId};
pub use seismic_runtime::memory::{return_freed_pages, ProcessMemory};
pub use seismic_runtime::artifacts::{
    ArtifactKey, ArtifactStore, DeviceOptions, DirectoryStore, Eviction, Examining, MemoryStore, ProgramStore,
    DEFAULT_CAPACITY as DEFAULT_STORE_CAPACITY,
};
/// The embedder's ledger as Seismic charges it: every byte a device takes is
/// charged to one [`memory::Entry`] of the [`memory::Store`] it lies in.
pub mod memory;
pub mod inspection;
#[cfg(feature = "coverage")]
pub mod formation;
pub mod group;
pub mod step;
pub mod source;

pub mod hardware_profile {
    pub use seismic_runtime::hardware_profile::{
        CalibratedPhysics, CalibrationApplicability, CalibrationMiss, HardwareProfile,
        StoredDevicePhysics, load_stored_device_physics, load_stored_device_physics_from_roots,
    };
}
pub mod rht {
    pub use seismic_lang::rht::{Role, BLOCK_SIZE, transform_row_f32, transform_block_f32};
}
pub use seismic_lang::program::DeviceId;
pub use seismic_lang::reference_math::float_literal;

pub use seismic_runtime::probes::{carry as carry_probe_results, is_probe_invocation, probe_misses, probe_runs, serve_probe_if_asked, KeptProbe, ProbeFailure, ProbeRun, NAMESPACE as PROBE_NAMESPACE, PROBE_COMMAND, PROBE_LIMIT};
/// What a native declaration reads of the device it runs on, `device.NAME`,
/// and how each backend establishes it.
pub use seismic_lang::device;
pub use seismic_runtime::formation::FormedPrograms;
pub use seismic_runtime::execution::qualification::{QualificationReceipt, StepExperimentReceipt};
pub use seismic_runtime::execution::trace::{FormationTrace, KernelStatistics};
pub use seismic_runtime::{large_page_backing, LargePageBacking};
pub use seismic_runtime::native::trace::{
    host_seconds, GateOpening, SubmissionTrace, TraceDetail, TraceError, TracedLaunch,
    TracedLaunchGeometry, TracedQueueSubmission, TracedSubmission, TracedWork,
};
pub use seismic_runtime::native::{FillCompletion, GraphReplays, NativeQueue, Workers};

/// Device-independent argument sizing and accounting for recorded graphs.
pub use seismic_runtime::api::{
    graph_argument_bytes, GraphBytes, GraphCensus, GraphCost, LaunchGraphs,
    LaunchedGraph,
};
pub use seismic_lang::expr::{BigInt, BigUint};
pub use seismic_lang::ids::StableEntryId;
pub use seismic_lang::reference_math::conversion::exact_f64;
pub use seismic_lang::registry::{
    bf16_round, f16_bits, f16_to_f32, record_table_bytes, BackendName, GgufScales, Grid, GridScale, Layout,
    MultiPlaneReprProjection, OperandRecipe,
};
pub use seismic_lang::types::DType;
/// The Seismic CPU library every CPU native kernel builds on.
pub use seismic_runtime::cpu;
pub use seismic_runtime::api::tensor::RecordPlacement;
pub use seismic_runtime::api::HostRegion;
pub use seismic_runtime::api::{
    CallError, RegionError, SharedWordError, TensorError, ViewChargeError,
};

/// The largest block a dedicated device's allocator takes from its driver
/// for an ordinary allocation (blocks grow from 64 MiB to it).
pub use seismic_runtime::api::DEVICE_BLOCK_CAP_BYTES;
pub mod kernel;
pub use seismic_runtime::execution::replay;
/// Device-independent memory sizing and placement.
pub mod sizing {
    pub use seismic_lang::cpu::CPU_Q8_VALUES;
    pub use seismic_lang::ids::RepresentationId;
    pub use seismic_runtime::memory::placement::{
        aligned, colour_ends, liveness_floor, padded, place, place_dag, Buffer,
        CompiledDagPlacement, CompiledPlacement, DagBuffer, DagBufferLife, DagTopology, Placed,
        ReachBitset, Span,
    };
    pub use seismic_runtime::memory::BUFFER_ALIGNMENT;
}
mod flight;
pub use flight::{FlightCompletion, FlightRing};
pub mod dim;
pub use dim::{Argument, ArgumentWord, Dim, Reals, Table};

pub use seismic_runtime::api::replay_device_blocks;

mod slab;

pub use seismic_lang::forms::MetalPacking;
pub use seismic_runtime::api::{measure, threads};
pub use seismic_runtime::devices::{OpenError, ResolveError};
pub use seismic_runtime::api::host::*;

mod point;
pub use point::{GraphTiming, Point, PointPending};
pub use seismic_runtime::operational::ReplayObservation;
mod measurer;
pub use measurer::{KernelIdentity, PointKey, PointSubject};
pub use measure::Measurer;
mod pool;
pub use pool::{block_bytes, BlockSize, BlockSizing, NativeAllocations, Pool, PoolCharges, SizingError, WeakPool, BLOCK_ALIGNMENT};
pub use slab::{SlabFill, SlabLayout, SlabRegion, SlabTensor};

use seismic_lang::ids::RepresentationId;
use std::fmt;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------

/// Execution resources over the machine's inventory: opening executors by
/// identity, and the status of what this process holds.
pub struct Devices {
    inner: seismic_runtime::devices::Devices,
}

impl Devices {
    /// Devices over `inventory`, which owns discovery and its revisions.
    pub fn new(inventory: Arc<Inventory>) -> Self {
        Self {
            inner: seismic_runtime::devices::Devices::new(inventory),
        }
    }

    /// Devices over a newly discovered inventory serving `paths`.
    pub fn discover(paths: &[std::path::PathBuf]) -> Result<Self, DiscoveryError> {
        seismic_runtime::devices::Devices::discover(paths).map(|inner| Self { inner })
    }

    /// Devices over a newly discovered inventory serving `paths` with
    /// configured [`MemoryLimits`] overlaid onto all samples and opened devices.
    pub fn discover_with_limits(
        paths: &[std::path::PathBuf],
        limits: MemoryLimits,
    ) -> Result<Self, DiscoveryError> {
        seismic_runtime::devices::Devices::discover_with_limits(paths, limits)
            .map(|inner| Self { inner })
    }

    /// Configured memory limits active on these devices' inventory.
    pub fn memory_limits(&self) -> &Arc<MemoryLimits> {
        self.inner.memory_limits()
    }

    /// The inventory the devices are opened over.
    pub fn inventory(&self) -> &Arc<Inventory> {
        self.inner.inventory()
    }

    /// The current immutable topology revision.
    pub fn topology(&self) -> Arc<DeviceTopology> {
        self.inner.topology()
    }

    /// Resolves a same-machine selector, rejecting a missing executor.
    /// Never substitutes another executor.
    pub fn resolve(&self, selector: ExecutorSelector) -> Result<ExecutorId, ResolveError> {
        self.inner.resolve(selector)
    }

    /// Open executor `id` of the current revision without an artifact
    /// store. An executor already open is shared.
    pub fn open(&self, id: ExecutorId) -> Result<Device, OpenError> {
        self.inner.open(id).map(|inner| Device { inner })
    }

    /// Open with `options` (for example an artifact store), outside any
    /// embedder's ledger: an executor already open is shared, and one not
    /// open yet counts its memory in tallies of its own. Asking an open
    /// executor for a different artifact store is an error.
    pub fn open_with(&self, id: ExecutorId, options: DeviceOptions) -> Result<Device, OpenError> {
        self.inner
            .open_with(id, options)
            .map(|inner| Device { inner })
    }

    /// Every store executor `id` reaches, host RAM's among them, each once:
    /// the stores a device is opened charging ([`Self::open_in`]).
    pub fn reached_stores(&self, id: ExecutorId) -> Vec<StoreIdentity> {
        self.inner.reached_stores(id)
    }

    /// An unbounded tally of each store executor `id` reaches: the stores a
    /// device is opened in ([`Self::open_in`]) by a user with no ledger of
    /// its own, which reads and bounds them.
    pub fn tallies(&self, id: ExecutorId) -> Vec<memory::Tally> {
        self.reached_stores(id).into_iter().map(memory::Tally::unbounded).collect()
    }

    /// Open with `options`, charging `stores`, the embedder's ledger of
    /// every store the executor reaches: an executor already open is shared
    /// where it charges these same stores; asking it for others, or for a
    /// different artifact store, is an error.
    pub fn open_in(&self, id: ExecutorId, options: DeviceOptions, stores: Vec<Arc<dyn memory::Store>>) -> Result<Device, OpenError> {
        self.inner
            .open_in(id, options, stores)
            .map(|inner| Device { inner })
    }

    /// The measurement job's running of executor `id`'s probes, each in a
    /// probe process of the running executable, which serves it first thing
    /// in `main` ([`serve_probe_if_asked`]), keeping each result in `store`,
    /// before `deadline`; opening the executor with `store` afterwards reads
    /// them. A load never calls this.
    pub fn probe(
        &self,
        id: ExecutorId,
        store: &dyn ArtifactStore,
        deadline: std::time::Instant,
    ) -> Result<ProbeRun, OpenError> {
        self.inner.probe(id, store, deadline)
    }

    /// Low-level control: opens the first discovered executor of a backend.
    /// Managed callers select by requirements and open by identity.
    pub fn open_backend(&self, backend: BackendName) -> Result<Device, OpenError> {
        self.inner
            .open_backend(backend)
            .map(|inner| Device { inner })
    }

    /// [`Devices::open_backend`] with `options`, as [`Devices::open_with`].
    pub fn open_backend_with(&self, backend: BackendName, options: DeviceOptions) -> Result<Device, OpenError> {
        self.inner
            .open_backend_with(backend, options)
            .map(|inner| Device { inner })
    }

    /// The status of `executor` of `topology`: a sample of the stores and
    /// of the executor's grants, with what this process's opened executors
    /// hold.
    pub fn status(&self, topology: &DeviceTopology, executor: ExecutorId) -> Status {
        self.inner.status(topology, executor)
    }

    /// The status of opened `device`, as [`Self::status`] reads it.
    pub fn device_status(&self, device: &Device) -> Status {
        self.inner.device_status(&device.inner)
    }

    /// What executor `id`'s recorded graphs hold for their census
    /// ([`Device::graph_cost`]): its backend measures it on opening, once
    /// per device in a process, so this opens the executor, sharing it
    /// where it is open. A load reads it from records and never calls this.
    pub fn graph_cost(&self, id: ExecutorId) -> Result<GraphCost, OpenError> {
        self.open(id).map(|device| device.graph_cost())
    }
}

impl fmt::Debug for Devices {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Devices")
            .field("topology", &self.topology())
            .finish()
    }
}

/// One open device. Cloning shares the device.
#[derive(Clone)]
pub struct Device {
    inner: Arc<seismic_runtime::api::device::DeviceInner>,
}

/// What every allocation through a device is charged to: one entry of the
/// embedder's ledger in each store the device reaches, minted for the
/// device by that ledger ([`Device::charges`]); each store's own entry, of
/// a device opened on tallies ([`Charges::tally`]); or none, for work that
/// allocates nothing ([`Charges::none`]). Every allocating call takes the
/// charges it allocates through, which carry their device, so no
/// allocation is made that names no entry. Not `Clone`: a caller cannot
/// accidentally keep lent charges past the lender's change ([`Device::charges`]'s
/// minter); what allocates later is handed charges at its allocating call.
/// Holders scoped to a change may explicitly retain a handle via
/// [`Charges::share`].
pub struct Charges {
    inner: seismic_runtime::memory::Charges,
}

impl Charges {
    /// Each store's one entry of `device`, opened on tallies of its own
    /// ([`Devices::open_with`], `testing::open_tallied`, or
    /// [`Devices::open_in`] over [`memory::Tally`] stores): every
    /// allocation on it. For tests, tools, frontends with no ledger of
    /// their own.
    ///
    /// # Panics
    /// Where `device` was opened in an embedder's ledger, whose holders
    /// each have an entry it mints ([`Device::charges`]).
    pub fn tally(device: &Device) -> Self {
        Self { inner: seismic_runtime::memory::Charges::tally(&device.inner) }
    }

    /// Charges of `device` for work whose plan needs no storage: an
    /// allocation of any byte through them is an invariant violation, and
    /// panics.
    pub fn none(device: &Device) -> Self {
        Self { inner: seismic_runtime::memory::Charges::none(&device.inner) }
    }

    /// These charges, every allocation made through them landing in `kind`
    /// (and lying along its access path) or refused, never moving on to
    /// its placement's other kinds; an allocation whose contract's
    /// placement does not name `kind` is refused.
    ///
    /// # Panics
    /// Where `kind` is none of the device's executor's kinds.
    pub fn confined(&self, kind: NativeKind) -> Self {
        Self { inner: self.inner.confined(kind) }
    }

    /// The device allocations through these are made on: the one their
    /// runtime charges hold, shared.
    pub fn device(&self) -> Device {
        Device { inner: self.inner.device().clone() }
    }

    /// Their entry of the store `contract`'s storage lies in. None where
    /// they allocate nothing there ([`Self::none`], [`Device::charges_in`]
    /// of another store).
    pub fn entry(&self, contract: Contract) -> Option<Arc<dyn memory::Entry>> {
        self.inner.entry(contract).cloned()
    }

    pub(crate) fn inner(&self) -> &seismic_runtime::memory::Charges {
        &self.inner
    }

    /// Run hardware probes on this opening, charged to these same store entries.
    #[cfg(feature = "machine-line")]
    pub fn line_probes(&self) -> line::LineProbes {
        line::LineProbes::new(&self.inner)
    }

    /// Share these exact charges (all reached store entries, single-store
    /// confinement, and kind confinement intact) with a bound holder formed
    /// within the lender's change and dropped with it.
    pub fn share(&self) -> Self {
        Self { inner: self.inner.clone() }
    }
}

impl Device {
    pub fn is_step_experiment(&self) -> bool {
        self.inner.is_step_experiment()
    }

    pub fn step_experiment_receipt(&self) -> Option<StepExperimentReceipt> {
        self.inner.step_experiment_receipt()
    }

    /// Whether this opening is confined to numerical qualification.
    pub fn is_qualification(&self) -> bool {
        self.inner.is_qualification()
    }

    /// Non-empty submissions recorded by this qualification invocation.
    pub fn qualification_dispatch_count(&self) -> Option<u64> {
        self.inner.qualification_dispatch_count()
    }

    /// Snapshot execution evidence for this qualification invocation.
    pub fn qualification_receipt(&self) -> Option<QualificationReceipt> {
        self.inner.qualification_receipt()
    }

    /// Charges of this device, each store's entry the one `entry_in`
    /// names for it, called once with the identity of each store the device
    /// reaches: how an embedder's ledger mints what a holding allocates
    /// through. Handed no store, it cannot name a store's own entry
    /// ([`memory::Store::own`]).
    ///
    /// # Panics
    /// Where `entry_in` names an entry of another store than it was given.
    pub fn charges(&self, entry_in: impl FnMut(&StoreIdentity) -> Arc<dyn memory::Entry>) -> Charges {
        Charges { inner: self.inner.charges(entry_in) }
    }

    /// Charges of this device in the store `contract`'s storage lies in
    /// alone, to `entry`, an entry of that store: what a granule pool of it
    /// is made through ([`PoolCharges`]). An allocation of any byte
    /// through them in another store panics, as through [`Charges::none`].
    ///
    /// # Panics
    /// Where `entry` is an entry of another store.
    pub fn charges_in(&self, contract: Contract, entry: Arc<dyn memory::Entry>) -> Charges {
        Charges { inner: seismic_runtime::memory::Charges::in_store(&self.inner, contract, entry) }
    }

    pub fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
    pub fn info(&self) -> &Executor {
        self.inner.info()
    }
    /// The device's properties (`seismic::device`), its probes as the
    /// measurement job stored them when it opened.
    pub fn properties(&self) -> &device::DeviceProperties {
        self.inner.properties()
    }
    /// Empirically measured [`HardwareProfile`](seismic_runtime::hardware_profile::HardwareProfile)
    /// for this opened device.
    pub fn hardware_profile(&self) -> &seismic_runtime::hardware_profile::HardwareProfile {
        self.inner.hardware_profile()
    }
    /// Complete topology and measured services for physical selection.
    pub fn device_physics(&self) -> &Arc<DevicePhysics> {
        self.inner.device_physics()
    }
    /// Eligibility and emission description of the opened device.
    pub fn device_spec(&self) -> Result<Arc<DeviceSpec>, String> {
        Ok(Arc::clone(self.inner.device_spec()))
    }
    /// Read a cached [`HardwareProfile`](seismic_runtime::hardware_profile::HardwareProfile)
    /// from the user artifact store without opening the device.
    pub fn stored_hardware_profile(
        identity: &Identity,
    ) -> Option<seismic_runtime::hardware_profile::HardwareProfile> {
        let store = seismic_runtime::artifacts::ProgramStore::user();
        seismic_runtime::hardware_profile::stored_hardware_profile(&*store, identity)
    }
    /// Whether a Vulkan device forms the cooperative-matrix path, which a
    /// matrix program is empty without; `None` on every other backend.
    pub fn forms_matrix_path(&self) -> Option<bool> {
        self.inner.forms_matrix_path()
    }
    /// What this device's graphs cost its submissions so far: graphs
    /// recorded (a submission during which that count grew recorded one on
    /// the host, so its duration is not its launches' alone) and replays
    /// that updated a graph's parameters first. Serving records none in
    /// steady state: every shape's graph is recorded at its first use and
    /// shared by every place after.
    pub fn graph_replays(&self) -> GraphReplays {
        self.inner.graph_replays()
    }
    /// `(replayed, direct_fallback)` counts for whole-step `DirectGraph`
    /// submissions on this device.
    pub fn whole_step_graph_counts(&self) -> (u64, u64) {
        self.inner.whole_step_graph_counts()
    }
    /// Cumulative host wall time (seconds) spent recording/instantiating
    /// graphs on this device.
    pub fn graph_record_seconds(&self) -> f64 {
        self.inner.graph_record_seconds()
    }
    /// Live recorded graph capacity for this device.
    pub fn graph_budget(&self) -> GraphCensus {
        self.inner.graph_budget()
    }
    /// What the device's recorded graphs hold for their census, measured
    /// when it opened.
    pub fn graph_cost(&self) -> GraphCost {
        self.inner.graph_cost()
    }
    /// Physical bytes charged to a ledger `Entry` for a single
    /// `Contract::DeviceOnly` allocation of `logical_bytes` on this device
    /// (accounting for CPU carved block minimums and Metal page rounding).
    pub fn backing_bytes_for_allocation(&self, logical_bytes: u64) -> u64 {
        self.inner.backing_bytes_for_allocation(logical_bytes)
    }
    /// Device bytes currently charged to the driver's retained graph pool
    /// (non-zero on CUDA after graphs are instantiated; `0` on backends
    /// whose recorded-graph memory is not pre-charged through a context pool).
    pub fn recorded_graph_bytes(&self) -> u64 {
        self.inner.recorded_graph_bytes()
    }
    /// Complete capability summary acquired from this opened device.
    pub fn capabilities(&self) -> &[String] {
        self.inner.capabilities()
    }
    pub fn backend(&self) -> BackendName {
        self.inner.info().backend()
    }
    /// The opened device's process-local identifier in host traces.
    pub fn device_id(&self) -> u64 {
        self.inner.device_id()
    }
    /// The host threads this device's own execution keeps busy while its
    /// work runs: a CPU device's worker pool's participants, the submitting
    /// thread among them; an accelerator's submitting thread alone.
    pub fn host_threads(&self) -> usize {
        self.inner.host_threads()
    }
    /// The host memory node the device is attached to.
    pub fn host_node(&self) -> HostNode {
        self.inner.host_node()
    }
    /// Stable key of this device's model and configuration for native
    /// tuning records.
    pub fn tuning_identity(&self) -> String {
        self.inner.tuning_identity()
    }
    /// Lend the device `workers` for the programs it forms off the calling
    /// thread, or take them back (none): whoever owns a span of formation
    /// on the device (a load's tuner) owns its threads. Without workers the
    /// device forms in turn on the thread that asks.
    pub fn staff(&self, workers: Option<Arc<Workers>>) {
        self.inner.staff(workers)
    }
    /// The threads currently lent to this device for program formation, if
    /// any.
    pub fn workers(&self) -> Option<Arc<Workers>> {
        self.inner.workers()
    }
    /// Narrow concurrent background artifact persistence on this device's
    /// [`ProgramStore`] to at most `max_concurrent.max(1)` active workers
    /// until the returned guard drops.
    pub fn narrow_store_persistence(
        &self,
        max_concurrent: usize,
    ) -> seismic_runtime::artifacts::PersistenceNarrow {
        self.inner.narrow_store_persistence(max_concurrent)
    }
    /// Drop cached program-store lookup entries held by this device's program
    /// formers once load-time kernel formation has completed.
    pub fn release_formation_cache(&self) {
        self.inner.release_formation_cache()
    }
    /// Whether this opened device forms Metal tensor operations (false on
    /// every other backend).
    pub fn forms_tensor_operations(&self) -> bool {
        self.inner.forms_tensor_operations()
    }
    /// Policy for submitting large multi-kernel step graphs on this device.
    pub fn graph_replay_policy(&self) -> GraphReplayPolicy {
        self.inner.graph_replay_policy()
    }
    /// Whether this opened device exposes a distinct side queue for async
    /// transfers / fill DMA beside compute.
    pub fn has_side_queue(&self) -> bool {
        self.inner.has_side_queue()
    }
    /// Whether this opened device runs fill/transfer DMA beside compute.
    pub fn fills_beside_compute(&self) -> bool {
        self.inner.fills_beside_compute()
    }
    /// Whether this opened device runs under Windows WDDM
    /// ([`Executor::is_wddm`]).
    pub fn is_wddm(&self) -> bool {
        self.inner.is_wddm()
    }
    /// Whether this opened logical device has observed a terminal device loss
    /// (e.g. `VK_ERROR_DEVICE_LOST` from a GPU driver timeout / TDR).
    pub fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }
    /// Whether this device mirrors graph upload regions from pinned host
    /// memory (`Contract::Upload`) into device-local VRAM (`Contract::DeviceOnly`).
    pub fn mirrors_upload_to_device(&self) -> bool {
        self.inner.mirrors_upload_to_device()
    }
    /// Live headroom for host-tier pool blocks on a discrete device's
    /// non-device-local / shared system heap (Vulkan GTT / WDDM shared heap, or
    /// Windows WDDM CUDA DXGI non-local segment), keeping command-submission
    /// headroom free; `None` on backends without a separate driver-bounded
    /// host-tier heap.
    pub fn host_tier_headroom(&self) -> Option<HostTierHeadroom> {
        self.inner.host_tier_headroom()
    }
    /// Live local VRAM budget and remaining headroom on a Windows WDDM
    /// discrete device; `None` on non-WDDM or unified devices.
    pub fn device_local_headroom(&self) -> Option<DeviceLocalHeadroom> {
        self.inner.device_local_headroom()
    }
    /// Live read-only Vulkan heap headroom (`left`, `device_local_left`,
    /// `max_block_left`) on a unified Vulkan device, for per-block elastic
    /// bank growth guards; `None` on discrete or non-Vulkan devices.
    pub fn unified_heap_headroom(&self) -> Option<memory::Grant> {
        self.inner.unified_heap_headroom()
    }
    /// Configured RAM/VRAM limits active on the inventory this device was opened from.
    pub fn memory_limits(&self) -> &Arc<MemoryLimits> {
        self.inner.memory_limits()
    }
    /// Fresh host RAM sample read with this device's configured host limits.
    pub fn host_sample(&self) -> HostSample {
        self.inner.host_sample()
    }
    /// Ensure the device's command queue can hold at least `count` uncompleted
    /// command buffers at once. On Metal, sizes or grows the idle
    /// `MTLCommandQueue` when its capacity is unset or below `count`; no-op on
    /// backends without a fixed command-buffer ceiling.
    pub fn ensure_command_buffer_capacity(&self, count: usize) -> Result<(), ExecutionError> {
        self.inner.ensure_command_buffer_capacity(count)
    }
    /// Observe the artifacts and launch statistics formed on this opening.
    pub fn trace_formation(&self) -> Result<FormationTrace<'_>, &'static str> {
        self.inner.trace_formation()
    }

    /// Record every native submission on this device until the returned
    /// trace is dropped (measurement only; see `TraceDetail`).
    pub fn trace_submissions(&self, detail: TraceDetail) -> Result<SubmissionTrace, TraceError> {
        SubmissionTrace::start(&self.inner, detail)
    }
    /// Submit byte-identical transfers on the device fill queue. Allocation
    /// hazards order subsequent compute submissions after the copies.
    pub fn submit_fill_copies(&self, runs: &[TransferRun<'_>]) -> Result<FillCompletion, CallError> {
        let runs = runs
            .iter()
            .map(|run| seismic_runtime::native::FillCopyRun {
                source: run.source.inner(),
                source_offset: run.source_offset,
                destination: run.destination.inner(),
                destination_offset: run.destination_offset,
                bytes: run.bytes,
            })
            .collect::<Vec<_>>();
        seismic_runtime::native::submit_fill_copies(&self.inner, &runs)
    }
    /// The native programs this device has formed (compiled, or loaded from
    /// its artifact store) and the seconds forming took: for checks that
    /// preparation forms nothing, and a load's account of its time.
    pub fn programs_formed(&self) -> FormedPrograms {
        self.inner.programs_formed()
    }
    /// The topology revision this device was opened in.
    pub fn topology(&self) -> &Arc<DeviceTopology> {
        self.inner.topology()
    }
    /// Whether this device's allocations count in the process's footprint
    /// (CPU, Metal) rather than being held by a driver beside it.
    pub fn allocations_in_process_footprint(&self) -> bool {
        self.inner.allocations_in_process_footprint()
    }
    /// Raw CUDA driver `CUstream` handle for this device's compute stream, or
    /// `None` on non-CUDA backends.
    pub fn cuda_compute_stream_raw(&self) -> Option<*mut std::ffi::c_void> {
        self.inner.cuda_compute_stream_raw()
    }
    /// CUDA device ordinal for this device, or `None` on non-CUDA backends.
    pub fn cuda_ordinal(&self) -> Option<u32> {
        self.inner.cuda_ordinal()
    }
    /// The store device storage is placed on first.
    pub fn device_store(&self) -> StoreId {
        self.inner.device_store()
    }
    /// The bytes the embedder's ledger counts the process holding in the
    /// device store ([`memory::Store::allocated`]).
    pub fn allocated(&self) -> u64 {
        self.inner.allocated()
    }
    /// Bring the memory the device's driver took that only asking shows
    /// (Vulkan's) up to date in the ledger: called once before each reading
    /// of the device's stores. Where the backend reads its grant in that
    /// same query (Vulkan), the grant, of the same instant as the usage
    /// just charged; otherwise none.
    pub fn reconcile_driver_memory(&self) -> Option<memory::Grant> {
        self.inner.reconcile_driver_memory()
    }
    /// The most [`Self::allocated`] has been since the last
    /// [`Self::restart_high_water`].
    pub fn high_water(&self) -> u64 {
        self.inner.high_water()
    }
    /// Start [`Self::high_water`] again from what is allocated now.
    pub fn restart_high_water(&self) {
        self.inner.restart_high_water()
    }
    /// What fixed buffers of `contract` can still take on this device: an
    /// allocation needing more is refused as a capacity shortfall.
    pub fn room(&self, contract: Contract) -> u64 {
        self.inner.room(contract)
    }
    pub(crate) fn inner(&self) -> &Arc<seismic_runtime::api::device::DeviceInner> {
        &self.inner
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device").field("info", self.info()).finish()
    }
}

// ---------------------------------------------------------------------------
// Elements and tensors
// ---------------------------------------------------------------------------

/// An element representation by registry identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Element(RepresentationId);

/// An element is kept by its unique storage name ([`Element::name`]), the
/// registry's stable identity of it; a name the registry no longer holds
/// reads as no element.
impl serde::Serialize for Element {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

impl<'de> serde::Deserialize<'de> for Element {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Element::named(&name)
            .ok_or_else(|| serde::de::Error::custom(format!("no element is named {name}")))
    }
}

/// The integer codes of a packed representation ([`Element::integer_codes`]):
/// every code is a value in `min ..= max`, and `group` consecutive values
/// along the packing axis share one scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerCodes {
    pub min: i32,
    pub max: i32,
    pub group: u64,
}

impl Element {
    /// Whether the CPU has a packed eight-bit dot form for this representation.
    pub fn cpu_int8(&self) -> bool {
        seismic_lang::forms::cpu_int8_of(self.id())
    }

    /// The storage registered under a unique storage name (`q4k`,
    /// `q4k@rows16`, `f32`, `gguf_q4_k`).
    pub fn named(name: &str) -> Option<Element> {
        seismic_lang::registry::representation(name).map(Element)
    }
    /// Code and coefficient planes of this writable packed representation.
    pub fn multi_plane_projection(self) -> Option<MultiPlaneReprProjection> {
        seismic_lang::registry::multi_plane_projection(self.0)
    }
    /// The element of storage `storage` (`q4k`, `nvfp4g16a4` for NVFP4's W4A4
    /// element) in `layout`.
    pub fn stored(storage: &str, layout: Layout) -> Option<Element> {
        seismic_lang::registry::storage(storage, layout).map(Element)
    }
    /// The external storage rows of `width` stored values of `encoding`,
    /// scaled as `scales` says, are read as, when the registry converts
    /// from it.
    pub fn gguf_source(
        encoding: seismic_lang::registry::Encoding,
        scales: GgufScales,
        width: u64,
    ) -> Option<Element> {
        seismic_lang::registry::gguf_source(encoding, scales, width).map(Element)
    }
    /// The registered source of `encoding` scaled as `scales` says,
    /// whatever its rows' width.
    pub fn gguf_packet_source(
        encoding: seismic_lang::registry::Encoding,
        scales: GgufScales,
    ) -> Option<Element> {
        seismic_lang::registry::gguf_packet_source(encoding, scales).map(Element)
    }
    /// Every external (artifact-format) storage the registry converts from.
    pub fn external_sources() -> impl Iterator<Item = Element> {
        seismic_lang::registry::representations()
            .iter()
            .filter(|info| {
                matches!(
                    info.kind,
                    seismic_lang::registry::RepresentationKind::External(_)
                )
            })
            .map(|info| Element(info.id))
    }
    /// The storage this external source's registered conversion writes in
    /// `layout` for products taking `operands`; `None` when it has none.
    pub fn converted(&self, layout: Layout, operands: OperandRecipe) -> Option<Element> {
        seismic_lang::registry::conversion_destination(self.0, layout, operands).map(Element)
    }
    /// How products over this element take their activation operands
    /// (`operands(W)`).
    pub fn operand_recipe(&self) -> OperandRecipe {
        seismic_lang::registry::representation_info(self.0).operands
    }
    /// Unique storage name.
    pub fn name(&self) -> &'static str {
        seismic_lang::registry::representation_info(self.0).name
    }
    /// Closed-form relative RMS rounding noise of this element's stored
    /// values (`RepresentationInfo::relative_rounding_noise`).
    pub fn relative_rounding_noise(&self) -> Option<f64> {
        seismic_lang::registry::representation_info(self.0).relative_rounding_noise()
    }
    /// Canonicalizes every NaN in `bytes` (whole elements of a dense floating
    /// representation) to the registry's one NaN, leaving other representations
    /// unchanged: the out-of-engine canonicalization [`Tensor::read_to_host`]
    /// applies.
    pub fn canonicalize_in_place(&self, bytes: &mut [u8]) {
        seismic_runtime::api::canonicalize_in_place(self.0, bytes);
    }
    /// This element as a weight operand of the CPU's components on `tier`,
    /// read where it lies, a device's row layout too
    /// (`cpu::WeightOperand::of`); `None` when the CPU reads no rows of it.
    pub fn cpu_operand(&self, tier: cpu::Tier) -> Option<cpu::WeightOperand> {
        cpu::WeightOperand::of(tier, self.0)
    }
    /// The logical representation this storage encodes.
    pub fn representation(&self) -> &'static str {
        seismic_lang::registry::representation_info(self.0).representation
    }
    pub fn layout(&self) -> Layout {
        seismic_lang::registry::representation_info(self.0).layout
    }
    /// Logical values per packet along the packing axis of packed or external
    /// storage; `None` for dense storage.
    pub fn logical_group(&self) -> Option<u64> {
        match &seismic_lang::registry::representation_info(self.0).kind {
            seismic_lang::registry::RepresentationKind::Dense(_) => None,
            seismic_lang::registry::RepresentationKind::Packed(layout) => {
                Some(u64::from(layout.group))
            }
            seismic_lang::registry::RepresentationKind::PackedRows(layout) => {
                Some(u64::from(layout.group()))
            }
            seismic_lang::registry::RepresentationKind::External(layout) => {
                Some(u64::from(layout.logical_group))
            }
        }
    }
    /// The integer codes of packed storage, as the registry decodes them:
    /// the values a code takes and the columns that share one scale. `None`
    /// for dense storage, for floating codes and for grid codes (vector
    /// entries indexing a value grid, whose indices are not magnitudes).
    pub fn integer_codes(&self) -> Option<IntegerCodes> {
        // A pure function of the registry's recipe: derived once per
        // representation rather than re-interpreting its codes per query.
        type Codes = std::collections::HashMap<RepresentationId, Option<IntegerCodes>>;
        static CODES: std::sync::OnceLock<std::sync::RwLock<Codes>> = std::sync::OnceLock::new();
        let codes = CODES.get_or_init(Default::default);
        if let Some(known) = codes.read().unwrap().get(&self.0) {
            return *known;
        }
        let derived = self.derive_integer_codes();
        *codes.write().unwrap().entry(self.0).or_insert(derived)
    }

    /// Whether CUDA's GEMM folds this element's exact codes, scaling each
    /// group's F32 partial (`_FORM_GEMM_FOLD`), rather than rounding its
    /// values to the operand type.
    pub fn cuda_gemm_fold(&self) -> bool {
        seismic_lang::forms::cuda_gemm_fold_of(self.0)
    }

    /// This element's admission to Metal's token-packing GEMM, as Metal's
    /// native libraries read it (`_FORM_PACK`); `None` where the form does
    /// not serve it.
    pub fn metal_packing(&self) -> Option<MetalPacking> {
        seismic_lang::forms::metal_packing_of(self.0)
    }

    /// Columns sharing one packing bound in this resident representation.
    pub fn packing_run(&self) -> Option<u64> {
        seismic_lang::forms::packing_run(self.0)
    }

    fn derive_integer_codes(&self) -> Option<IntegerCodes> {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::{DecodeComponent, DecodeStep, QuantizedComponent};
        let recipe = seismic_lang::registry::decode_recipe(self.0, DType::F32)?;
        let DecodeComponent::Temporary(code) = recipe.component(QuantizedComponent::Code)? else {
            return None;
        };
        let grid = recipe.steps().iter().any(
            |step| matches!(step, DecodeStep::InterpretGridCode { into, .. } if *into == code),
        );
        if grid {
            return None;
        }
        let constant = |role| match recipe.component(role) {
            Some(DecodeComponent::Constant(ReferenceScalar::I32(value))) => Some(value),
            _ => None,
        };
        Some(IntegerCodes {
            min: constant(QuantizedComponent::CodeMin)?,
            max: constant(QuantizedComponent::CodeMax)?,
            group: u64::try_from(constant(QuantizedComponent::GroupSize)?).ok()?,
        })
    }
    /// Rows of one row tile of row-layout storage (`rows8`: 8); 1 for every
    /// other storage. A matrix view of tiled storage selects whole tiles, or
    /// runs to the end of its tensor.
    pub fn tile_rows(&self) -> u64 {
        match &seismic_lang::registry::representation_info(self.0).kind {
            seismic_lang::registry::RepresentationKind::PackedRows(layout) => layout.tile_rows(),
            _ => 1,
        }
    }

    /// Whether canonical storage of `extents` in this element has zero
    /// unpopulated row, column-group, or inter-plane padding bytes, so a
    /// full-extent write (`import_dense` / `repack_weight`) overwrites every
    /// physical byte of the allocation.
    pub fn has_zero_canonical_padding(&self, extents: &[u64]) -> bool {
        match &seismic_lang::registry::representation_info(self.0).kind {
            seismic_lang::registry::RepresentationKind::Dense(_) => true,
            seismic_lang::registry::RepresentationKind::PackedRows(layout) => {
                let Some(&k) = extents.last() else {
                    return false;
                };
                let n = if extents.len() >= 2 {
                    extents[extents.len() - 2]
                } else {
                    1
                };
                let tile_rows = layout.tile_rows();
                let group_unit = u64::from(layout.packet.group)
                    .saturating_mul(u64::from(layout.group_multiple));
                if tile_rows == 0 || group_unit == 0 || n % tile_rows != 0 || k % group_unit != 0 {
                    return false;
                }
                let Some(geom) = layout.geometry(k) else {
                    return false;
                };
                let payload_bytes: u64 = geom.bytes_per_row.iter().copied().sum();
                payload_bytes == geom.stride
            }
            _ => false,
        }
    }
    /// The host's repack of a tensor of `shape` from `source` into this
    /// storage, as a device's repack binding converts it: between dense
    /// float elements by elements, each decoded to F32 and rounded into
    /// this element (`import_dense`'s conversion, which no registry entry
    /// holds); otherwise by the registered conversion
    /// (`cpu::repack::convert`). `None` when neither converts the pair or
    /// `bytes` is not the source's canonical byte count.
    pub fn repack_host(self, source: Element, shape: &[u64], bytes: &[u8]) -> Option<Vec<u8>> {
        match (source.dtype(), self.dtype()) {
            (Some(from), Some(to)) if from.is_float() && to.is_float() => {
                let width = to.bytes() as usize;
                let values = source.decode_host(shape, bytes)?;
                Some(
                    values
                        .into_iter()
                        .flat_map(|value| {
                            let decoded = f64::from(value as f32);
                            let rounded = seismic_lang::reference_math::float_literal(to, decoded);
                            rounded.bits().to_le_bytes().into_iter().take(width)
                        })
                        .collect(),
                )
            }
            _ => {
                let conversion =
                    seismic_lang::registry::representation_conversion(source.0, self.0)?;
                cpu::repack::convert(conversion, shape, bytes)
            }
        }
    }
    /// The registry's reference of [`Element::repack_host`]'s conversion
    /// (`seismic_lang::interp::repack`), for other crates' tests of the
    /// host's conversions. `None` as `repack_host`, or for a pair of dense
    /// float elements, which no registry entry converts.
    #[cfg(feature = "fixtures")]
    pub fn repack_reference(self, source: Element, shape: &[u64], bytes: &[u8]) -> Option<Vec<u8>> {
        let conversion = seismic_lang::registry::representation_conversion(source.0, self.0)?;
        let shape = shape
            .iter()
            .map(|extent| usize::try_from(*extent).ok())
            .collect::<Option<Vec<_>>>()?;
        seismic_lang::interp::repack(conversion.id, &shape, bytes)
    }
    /// `bytes`, arbitrary bytes of a tensor of `extents` of `source`,
    /// brought into the domain of the registered conversion from `source`
    /// into this storage (`RepresentationConversion::admit_source`): what a
    /// check of a repack against [`Element::repack_host`] may convert.
    /// `None` when no conversion is registered or `bytes` is not the
    /// source's canonical bytes of `extents`.
    pub fn repack_source(self, source: Element, extents: &[u64], bytes: Vec<u8>) -> Option<Vec<u8>> {
        self.sourced(
            source,
            extents,
            bytes,
            seismic_lang::registry::RepresentationConversion::admit_source,
        )
    }
    /// `bytes`, arbitrary bytes of a tensor of `extents` of `source`,
    /// brought into the domain of the registered conversion from `source`
    /// into this storage with every number this storage reads from them
    /// finite (`RepresentationConversion::finite_source`): a record whose
    /// arithmetic compares. `None` as [`Element::repack_source`].
    pub fn finite_source(self, source: Element, extents: &[u64], bytes: Vec<u8>) -> Option<Vec<u8>> {
        self.sourced(
            source,
            extents,
            bytes,
            seismic_lang::registry::RepresentationConversion::finite_source,
        )
    }
    fn sourced(
        self,
        source: Element,
        extents: &[u64],
        mut bytes: Vec<u8>,
        admit: fn(&seismic_lang::registry::RepresentationConversion, &[u64], &mut [u8]),
    ) -> Option<Vec<u8>> {
        let conversion = seismic_lang::registry::representation_conversion(source.0, self.0)?;
        if seismic_lang::registry::canonical_bytes(source.0, extents)? != bytes.len() as u64 {
            return None;
        }
        admit(conversion, extents, &mut bytes);
        Some(bytes)
    }
    /// Host reference decode of canonical packed or dense bytes of a tensor
    /// of `shape` into logical values in row-major order. `None` for external
    /// storage or a wrong byte count.
    pub fn decode_host(self, shape: &[u64], bytes: &[u8]) -> Option<Vec<f64>> {
        let shape = shape
            .iter()
            .map(|extent| usize::try_from(*extent).ok())
            .collect::<Option<Vec<_>>>()?;
        seismic_lang::interp::decode_values(self.0, &shape, bytes).ok()
    }
    /// Fast native CPU decode of canonical dense, packed-row, or external GGUF
    /// bytes of a tensor of `shape` into row-major `f32` values
    /// (`cpu::decode::decode_f32`), parallelized across host
    /// threads. `None` when the representation has no native decode path or
    /// `bytes` is not its canonical byte count.
    pub fn decode_f32_host(self, shape: &[u64], bytes: &[u8]) -> Option<Vec<f32>> {
        cpu::decode::decode_f32(self.0, shape, bytes)
    }
    /// Fast native CPU decode of canonical dense, packed-row, or external GGUF
    /// bytes of a tensor of `shape` into row-major little-endian `f32` bytes
    /// (`cpu::decode::decode_f32_bytes`), parallelized across
    /// host threads. `None` as [`Element::decode_f32_host`].
    pub fn decode_f32_bytes_host(self, shape: &[u64], bytes: &[u8]) -> Option<Vec<u8>> {
        cpu::decode::decode_f32_bytes(self.0, shape, bytes)
    }
    /// Rows of `columns` values stored as `source`, through the registered
    /// conversion of `source` into this storage, whose values are integer
    /// codes times one stored scale (`ScaledCodeRows::admit`), placed by
    /// [`ScaledCodeRows::placement`]. `None` when no conversion is
    /// registered, this storage's values are not such codes, the rows are
    /// not whole packets of `source`, or `source` lies under a grid.
    pub fn scaled_code_rows(
        self,
        source: Element,
        columns: std::num::NonZeroU32,
    ) -> Option<ScaledCodeRows> {
        let conversion = seismic_lang::registry::representation_conversion(source.0, self.0)?;
        ScaledCodeRows::admit(conversion, columns)
    }
    pub fn id(&self) -> RepresentationId {
        self.0
    }
    pub fn from_id(id: RepresentationId) -> Self {
        Self(id)
    }
    pub fn dense(dtype: DType) -> Element {
        Element(seismic_lang::registry::dense(dtype))
    }
    pub fn dtype(self) -> Option<DType> {
        match &seismic_lang::registry::representation_info(self.0).kind {
            seismic_lang::registry::RepresentationKind::Dense(dtype) => Some(*dtype),
            seismic_lang::registry::RepresentationKind::Packed(_)
            | seismic_lang::registry::RepresentationKind::PackedRows(_)
            | seismic_lang::registry::RepresentationKind::External(_) => None,
        }
    }
    /// Exact bytes of the runtime's canonical tensor layout for these
    /// logical extents, including per-row packets and packet alignment.
    pub fn canonical_byte_len(self, extents: &[u64]) -> Result<u64, TensorError> {
        seismic_runtime::api::tensor::TensorInner::canonical_byte_len(self.id(), extents)
    }
    /// Whether a canonical tensor of this element and `extents` admits
    /// `Tensor::slice_leading(start, end)`, evaluated through the runtime's
    /// single-owner layout rule without allocating storage.
    pub fn can_slice_leading(self, extents: &[u64], start: u64, end: u64) -> bool {
        seismic_runtime::api::tensor::TensorInner::can_leading_slice(self.id(), extents, start, end)
    }
    /// Whether this is a source under a companion grid of scales, which a
    /// file keeps apart from its codes (`ExternalPacketLayout::planes`).
    pub fn is_planar(self) -> bool {
        matches!(
            &seismic_lang::registry::representation_info(self.0).kind,
            seismic_lang::registry::RepresentationKind::External(layout) if layout.planes.is_some()
        )
    }
    /// The bytes of each part one record's `extents` (`[1, rows, columns]`)
    /// are stored as, in the order they lie: its codes, then under a
    /// companion grid of scales its grid, which a file keeps apart
    /// (`ExternalPacketLayout::planes`); one part, the whole, otherwise.
    /// `None` where the extents are not one matrix of a planar source, or
    /// overflow.
    pub fn record_parts(self, extents: &[u64]) -> Option<Vec<u64>> {
        let whole = self.canonical_byte_len(extents).ok()?;
        match &seismic_lang::registry::representation_info(self.0).kind {
            seismic_lang::registry::RepresentationKind::External(layout) if layout.planes.is_some() => {
                let matrix = layout.matrices(extents).filter(|matrix| matrix.count == 1)?;
                let codes = matrix.rows * matrix.row_packets() * u64::from(layout.code_bytes());
                Some(vec![codes, whole.checked_sub(codes)?])
            }
            _ => Some(vec![whole]),
        }
    }
    pub fn f32() -> Element {
        Element(seismic_lang::registry::dense(
            seismic_lang::types::DType::F32,
        ))
    }
    pub fn f16() -> Element {
        Element(seismic_lang::registry::dense(
            seismic_lang::types::DType::F16,
        ))
    }
    pub fn bf16() -> Element {
        Element(seismic_lang::registry::dense(
            seismic_lang::types::DType::BF16,
        ))
    }
    pub fn i32() -> Element {
        Element(seismic_lang::registry::dense(
            seismic_lang::types::DType::I32,
        ))
    }
    pub fn u32() -> Element {
        Element(seismic_lang::registry::dense(
            seismic_lang::types::DType::U32,
        ))
    }
    pub fn u64() -> Element {
        Element(seismic_lang::registry::dense(
            seismic_lang::types::DType::U64,
        ))
    }
    pub fn bool() -> Element {
        Element(seismic_lang::registry::dense(
            seismic_lang::types::DType::Bool,
        ))
    }
}

impl From<DType> for Element {
    fn from(value: DType) -> Self {
        Self::dense(value)
    }
}

/// IEEE-754 binary16 scalar value, preserved as bits at the Rust boundary.
/// Seismic performs any widening explicitly according to the authored
/// kernel and selected numerical policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct F16(u16);

impl F16 {
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    pub const fn to_bits(self) -> u16 {
        self.0
    }
}

/// bfloat16 scalar value, preserved as bits at the Rust boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BF16(u16);

impl BF16 {
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    pub const fn to_bits(self) -> u16 {
        self.0
    }
}

pub use seismic_runtime::native::timeline::{AnsweredBy, ParkAnswer};

/// Timeline roles and node kinds (`seismic_runtime::native::timeline`).
pub mod timeline {
    pub use seismic_runtime::native::timeline::{
        Gate, Park, Parks, Publish, Reached, Signal, TimelineNodeKind, TimelineOperation, TimelineRole, ValuedRole, Wait,
    };
}

/// A shared monotonic value. The timeline role determines which operations
/// are available on the host and which are available on the device.
///
/// Clones are handles of one timeline. Dropping the last opens every wait a
/// run binds on it, and each such run whose wait was never reached fails its
/// completion: a teardown leaves no device work waiting. So a handle lives
/// as long as runs wait on the timeline, whoever is to raise it.
pub struct Timeline<R: timeline::TimelineRole> {
    host: Arc<seismic_runtime::native::timeline::TimelineHost<R>>,
}

impl<R: timeline::TimelineRole> Clone for Timeline<R> {
    fn clone(&self) -> Self {
        Self { host: self.host.clone() }
    }
}

impl<R: timeline::TimelineRole> Timeline<R> {
    /// A timeline at 0 on `device`.
    pub fn new(device: &Device) -> Result<Self, TensorError> {
        seismic_runtime::native::timeline::TimelineHost::new(device.inner()).map(|host| Self { host: Arc::new(host) })
    }
}

impl Timeline<timeline::Gate> {
    /// Bind a wait for a batch or a step event. The binding does not keep
    /// the last host handle alive.
    pub fn wait_at(&self, value: u64) -> timeline::TimelineOperation {
        self.host.wait_at(value)
    }

    /// Raise the gate to `value` from the host, after every host write
    /// before it; a value it has reached already changes nothing.
    pub fn signal(&self, value: u64) -> Result<(), ExecutionError> {
        self.host.signal(value)
    }

    /// Whether the host has raised the gate to `value`; the device's loss
    /// where it cannot say.
    pub fn signalled(&self, value: u64) -> Result<bool, ExecutionError> {
        self.host.signalled(value)
    }

    /// Wait at most `timeout` for the host (another thread) to raise the
    /// gate to `value`, after which this thread sees every host write before
    /// that signal; whether it did, or the device's loss where it cannot
    /// say.
    pub fn wait_signalled(&self, value: u64, timeout: std::time::Duration) -> Result<bool, ExecutionError> {
        self.host.wait_signalled(value, timeout)
    }

    /// The device address of the gate word on CUDA (`HostWord`), allowing
    /// device kernels to self-gate (`st.release.sys.global.u32`) when zero
    /// host work is required; `None` on other backends.
    pub fn device_address(&self) -> Option<u64> {
        self.host.device_address()
    }
}

impl Timeline<timeline::Reached> {
    /// Bind a signal after a batch or step prefix completes.
    pub fn record_at(&self, value: u64) -> timeline::TimelineOperation {
        self.host.record_at(value)
    }

    /// Whether the device has raised the timeline to `value`; the device's
    /// loss where it cannot say.
    pub fn reached(&self, value: u64) -> Result<bool, ExecutionError> {
        self.host.reached(value)
    }

    /// The value the device has raised the timeline to; the device's loss
    /// where it cannot say.
    pub fn current(&self) -> Result<u64, ExecutionError> {
        self.host.current()
    }

    /// Whether a reading `current` obtained from [`Self::current`] has reached
    /// `value`, respecting the backend's timeline width.
    pub fn covers(&self, current: u64, value: u64) -> bool {
        self.host.covers(current, value)
    }

    /// Wait at most `timeout` for the device to raise the timeline to
    /// `value`, after which the host sees every device write before the
    /// signal; whether it did, or the device's loss where it cannot say.
    pub fn wait(&self, value: u64, timeout: std::time::Duration) -> Result<bool, ExecutionError> {
        self.host.wait(value, timeout)
    }

    /// Raise the timeline to `value` in the device's place: the host
    /// completes a signal no device work will raise (a step queued but
    /// never run), or plays the device (a test). Precondition: no device
    /// signal of the timeline is pending.
    pub fn reach(&self, value: u64) -> Result<(), ExecutionError> {
        self.host.reach(value)
    }

    /// The device address of the reached word on CUDA (`HostWord`); `None` on
    /// other backends.
    pub fn device_address(&self) -> Option<u64> {
        self.host.device_address()
    }
}

impl Timeline<timeline::Parks> {
    /// Whether the device reached the park or publication that took `value`
    /// with every device write before it visible
    /// to the host; a park's call waits there unless the host answered it.
    /// The device's loss where it cannot say.
    pub fn reached(&self, value: u64) -> Result<bool, ExecutionError> {
        self.host.reached(value)
    }

    /// Wait at most `timeout` for the device to reach the park or publication
    /// that took `value`, after which every device write before it is visible
    /// to the host; whether it did, or the device's loss where it cannot say.
    pub fn wait(&self, value: u64, timeout: std::time::Duration) -> Result<bool, ExecutionError> {
        self.host.wait(value, timeout)
    }

    /// The value the device has raised the timeline to; the device's loss
    /// where it cannot say.
    pub fn current(&self) -> Result<u64, ExecutionError> {
        self.host.current()
    }

    /// Whether a reading `current` obtained from [`Self::current`] has reached
    /// `value`, respecting the backend's timeline width.
    pub fn covers(&self, current: u64, value: u64) -> bool {
        self.host.covers(current, value)
    }

    /// Raise what the device raises to `value`, as the device would: a host
    /// that plays the device (a test).
    pub fn reach(&self, value: u64) -> Result<(), ExecutionError> {
        self.host.reach(value)
    }

    /// Whether the host answered the park that took `value`, whether or not
    /// the device reached it; never where the dropping of the last handle
    /// opened its gate unanswered. The device's loss where it cannot say.
    pub fn answered(&self, value: u64) -> Result<bool, ExecutionError> {
        self.host.answered(value)
    }

    /// Whether the device's kernels wait for a park's answer themselves, so
    /// a park binds no operation of this timeline.
    pub fn parks_in_kernels(&self) -> bool {
        self.host.parks_in_kernels()
    }

    /// Answer the park that took `value`, after every host write the call
    /// reads, before or after the device reaches it: where the device's
    /// side is its own (Vulkan) the device runs on through it, and an
    /// answer never reads as the device reaching anything.
    /// `answer` is why the host answers now, which a trace keeps
    /// (`TracedQueueSubmission::opened`).
    pub fn answer(&self, value: u64, answer: ParkAnswer) -> Result<(), ExecutionError> {
        self.host.answer(value, answer)
    }
}

pub use seismic_runtime::native::transfer::TransferError;

/// One device's transfer queue (`seismic_runtime::native::transfer`):
/// batches of copies between host memory and the device's storage, either
/// way, that run beside its compute, each batch complete once its value is
/// reached. Where the device's every storage is
/// host-addressed (Metal) there is none, and the host writes in place.
///
/// The caller orders each batch against device work: it copies only into
/// bytes no queued work reaches, and lets work read them only after seeing
/// the batch complete (a host gate it answers then). The sources' bytes
/// stay untouched until then.
#[derive(Clone)]
pub struct Transfer {
    inner: Arc<seismic_runtime::native::transfer::TransferInner>,
}

/// One copy of a [`Transfer`] batch: `bytes` bytes of `source` from byte
/// `source_offset` of its view into `destination` from byte
/// `destination_offset` of its view: host memory into the device's storage,
/// or back.
pub struct TransferRun<'a> {
    pub source: &'a Tensor,
    pub source_offset: u64,
    pub destination: &'a Tensor,
    pub destination_offset: u64,
    pub bytes: u64,
}

/// One step of a [`Transfer`] batch, in order: a copy, or a signal: the i32
/// word `index` of `word` (the device's storage, a dense i32 tensor) set to
/// `value` once every run of the batch before it has landed, which device
/// work may wait for by equality.
pub enum TransferItem<'a> {
    Run(TransferRun<'a>),
    Signal {
        word: &'a Tensor,
        index: u64,
        value: i32,
    },
}

pub use seismic_runtime::native::transfer::{
    FenceCapability, FenceError, TimelineObserver, TimelinePoint,
};

/// Unified typed timeline fence alias for [`TransferSync`].
pub type TimelineFence = TransferSync;

/// A device-side completion handle for transfers and kernel batches. It maps CUDA `CUevent`, Metal `MTLSharedEvent`,
/// Vulkan `VK_KHR_timeline_semaphore`, and CPU `HostOnly` timelines with
/// `seismic-io`'s [`TimelinePoint`] and [`TimelineObserver`].
#[derive(Clone)]
pub struct TransferSync {
    inner: seismic_runtime::native::transfer::TransferSync,
}

impl TransferSync {
    /// Typed [`TimelinePoint`] carrying `(DeviceId, ProducerId, value, capability)`.
    pub fn timeline_point(&self) -> TimelinePoint {
        self.inner.timeline_point()
    }

    /// Non-blocking host check whether this fence has been reached.
    pub fn is_reached(&self) -> Result<bool, FenceError> {
        self.inner.is_reached()
    }

    /// Block the host up to `timeout` waiting for this fence to be reached.
    pub fn wait(&self, timeout: std::time::Duration) -> Result<bool, FenceError> {
        self.inner.wait(timeout)
    }

    /// Whether `self` and `other` are one batch's handle, so following
    /// one follows the other.
    pub fn same_batch(&self, other: &Self) -> bool {
        self.inner.same_batch(&other.inner)
    }
}

impl TimelineObserver for TransferSync {
    fn is_reached(&self, point: TimelinePoint) -> Result<bool, FenceError> {
        <seismic_runtime::native::transfer::TransferSync as TimelineObserver>::is_reached(
            &self.inner,
            point,
        )
    }

    fn wait(&self, point: TimelinePoint, timeout: std::time::Duration) -> Result<bool, FenceError> {
        <seismic_runtime::native::transfer::TransferSync as TimelineObserver>::wait(
            &self.inner,
            point,
            timeout,
        )
    }
}

impl Transfer {
    /// The transfer queue of `device`; why it has none.
    pub fn new(device: &Device) -> Result<Self, TransferError> {
        seismic_runtime::native::transfer::TransferInner::new(device.inner()).map(|inner| Self {
            inner: Arc::new(inner),
        })
    }

    /// A dedicated high-priority transfer queue on `device` (highest CUDA
    /// stream priority on CUDA, independent queue on other backends).
    pub fn new_high_priority(device: &Device) -> Result<Self, TransferError> {
        seismic_runtime::native::transfer::TransferInner::new_high_priority(device.inner()).map(|inner| Self {
            inner: Arc::new(inner),
        })
    }

    /// Raise `gate` to `value` once all previously queued copies on this
    /// transfer queue have landed (on CUDA via `cuStreamWriteValue32` directly
    /// on the copy stream with zero host wait on DMA).
    pub fn signal_gate(&self, gate: &Timeline<timeline::Gate>, value: u64) -> Result<(), TransferError> {
        self.inner.signal_gate(&gate.host, value)
    }

    /// [`Self::signal_gate`], also ordering the gate signal after every
    /// cross-stream [`TransferSync`] fence in `wait_fences`.
    pub fn signal_gate_after(
        &self,
        gate: &Timeline<timeline::Gate>,
        value: u64,
        wait_fences: &[&TransferSync],
    ) -> Result<(), TransferError> {
        let inner_fences: Vec<&seismic_runtime::native::transfer::TransferSync> =
            wait_fences.iter().map(|f| &f.inner).collect();
        self.inner.signal_gate_after(&gate.host, value, &inner_fences)
    }

    /// Queue `items` as one batch: the value it completes at. The caller
    /// queues it only once the device work that read the bytes it
    /// overwrites has ended.
    pub fn copy(&self, items: &[TransferItem<'_>]) -> Result<u64, TransferError> {
        self.copy_with(items, |inner, items| inner.copy(items))
    }

    /// [`Self::copy`], also returning a [`TransferSync`] handle so a
    /// subsequent device work can wait on the batch.
    pub fn copy_synced(&self, items: &[TransferItem<'_>]) -> Result<(u64, TransferSync), TransferError> {
        self.copy_with(items, |inner, items| {
            inner.copy_synced(items).map(|(value, sync)| (value, TransferSync { inner: sync }))
        })
    }

    /// [`Self::copy_synced`], first ordering this transfer batch after every
    /// [`TransferSync`] fence in `wait_fences` (`cuStreamWaitEvent` on CUDA,
    /// `vkQueueSubmit2` timeline wait on Vulkan, host wait on CPU).
    pub fn copy_after(
        &self,
        items: &[TransferItem<'_>],
        wait_fences: &[&TransferSync],
    ) -> Result<(u64, TransferSync), TransferError> {
        let inner_fences: Vec<&seismic_runtime::native::transfer::TransferSync> =
            wait_fences.iter().map(|f| &f.inner).collect();
        self.copy_with(items, |inner, items| {
            inner
                .copy_after(items, &inner_fences)
                .map(|(value, sync)| (value, TransferSync { inner: sync }))
        })
    }

    fn copy_with<R>(
        &self,
        items: &[TransferItem<'_>],
        f: impl FnOnce(
            &seismic_runtime::native::transfer::TransferInner,
            &[seismic_runtime::native::transfer::TransferItem<'_>],
        ) -> Result<R, TransferError>,
    ) -> Result<R, TransferError> {
        use seismic_runtime::native::transfer as native;
        let items = items
            .iter()
            .map(|item| match item {
                TransferItem::Run(run) => Ok(native::TransferItem::Run(native::TransferRun {
                    source: run.source.inner(),
                    source_offset: run.source_offset,
                    destination: run.destination.inner(),
                    destination_offset: run.destination_offset,
                    bytes: run.bytes,
                })),
                TransferItem::Signal { word, index, value } => {
                    let offset = index.checked_mul(4).ok_or_else(|| {
                        TransferError::Run(format!(
                            "signal word index {index} overflows byte offset"
                        ))
                    })?;
                    Ok(native::TransferItem::Signal {
                        word: word.inner(),
                        offset,
                        value: *value,
                    })
                }
            })
            .collect::<Result<Vec<_>, TransferError>>()?;
        f(&self.inner, &items)
    }

    /// Whether the batch that took `value` is complete; why none can
    /// complete (a copy faulted, or the device is lost).
    pub fn completed(&self, value: u64) -> Result<bool, TransferError> {
        self.inner.completed(value)
    }

    /// Wait at most `timeout` for the batch that took `value`; whether it
    /// completed, or why none can.
    pub fn wait(&self, value: u64, timeout: std::time::Duration) -> Result<bool, TransferError> {
        self.inner.wait(value, timeout)
    }
}

/// A device tensor: an owned allocation or a view, with device identity,
/// representation, extents and strides (§14.3). Shapes come from here.
/// One read-only host window wrapped by the device. Every tensor view shares
/// one allocation and one charge; submitted work retains that allocation and
/// its host mapping until completion.
pub struct ReadOnlyMappedRegion {
    inner: seismic_runtime::api::tensor::MappedRegionInner,
}

impl ReadOnlyMappedRegion {
    pub fn new(device: &Device, region: HostRegion) -> Result<Self, TensorError> {
        seismic_runtime::api::tensor::MappedRegionInner::new(device.inner(), region)
            .map(|inner| Self { inner })
    }

    /// Whether a tensor of `element` and `extents` over a region's bytes
    /// from `byte_offset` keeps the element's alignment: a region starts at
    /// a host page, so its bytes are aligned as their offset is.
    pub fn keeps_alignment(
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Result<bool, TensorError> {
        seismic_runtime::api::tensor::MappedRegionInner::keeps_alignment(
            element.id(),
            extents,
            byte_offset,
        )
    }

    /// A tensor of `element` and `extents` over the region's bytes from
    /// `byte_offset`, which must keep the element's alignment
    /// ([`Self::keeps_alignment`]).
    pub fn tensor(
        &self,
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Result<Tensor, TensorError> {
        self.inner
            .tensor(element.id(), extents, byte_offset)
            .map(|inner| Tensor {
                inner: Arc::new(inner),
            })
    }
}

#[derive(Clone)]
pub struct Tensor {
    inner: Arc<seismic_runtime::api::tensor::TensorInner>,
}

/// A weak view of one tensor's physical storage. It never pins the
/// allocation; callers can classify storage still charged after ownership
/// moves without maintaining a second byte ledger.
#[derive(Clone)]
pub struct TensorStorageObserver {
    inner: seismic_runtime::api::tensor::TensorStorageObserver,
}

impl TensorStorageObserver {
    /// The observed allocation's charge to each store; `None` once released.
    pub fn store_charges(&self) -> Option<Vec<(StoreId, u64)>> {
        self.inner.store_charges()
    }
    /// The observed allocation's charge along each access path; `None`
    /// once released.
    pub fn path_charges(&self) -> Option<Vec<(AccessPathId, u64)>> {
        self.inner.path_charges()
    }
    pub fn identity(&self) -> u64 {
        self.inner.identity()
    }

    pub fn charged_bytes(&self) -> Option<u64> {
        self.inner.charged_bytes()
    }
}

impl Tensor {
    pub(crate) fn of_inner(inner: seismic_runtime::api::tensor::TensorInner) -> Tensor {
        Tensor { inner: Arc::new(inner) }
    }

    /// Snapshot mutable bindings for isolated execution. Submit all views
    /// together so partial aliases and slab-backed views keep sharing the
    /// same bytes. No returned view can reach the source allocations.
    pub fn isolated_views(charges: &Charges, views: &[&Tensor]) -> Result<Vec<Tensor>, TensorError> {
        let inputs = views.iter().map(|view| view.inner.as_ref()).collect::<Vec<_>>();
        seismic_runtime::api::tensor::TensorInner::isolated_views(charges.inner(), &inputs)
            .map(|copies| copies.into_iter().map(Self::of_inner).collect())
    }

    /// Canonical storage footprint and required alignment of a tensor shape.
    pub fn canonical_layout(element: Element, extents: &[u64]) -> Result<(u64, u64), TensorError> {
        seismic_runtime::api::tensor::TensorInner::canonical_layout(element.id(), extents)
    }

    /// A canonical-layout tensor of `element` and `extents` viewing this
    /// tensor's bytes from `byte_offset`: it shares the allocation and its
    /// device-use lifetime. This tensor must be one contiguous byte range of
    /// an allocation (not slabbed), and the region must lie within it,
    /// starting at a multiple of its layout's alignment in the allocation
    /// ([`TensorError::Region`] otherwise).
    pub fn region(
        &self,
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Result<Tensor, TensorError> {
        self.inner
            .region(element.id(), extents, byte_offset)
            .map(|inner| Tensor {
                inner: Arc::new(inner),
            })
    }

    /// [`Self::region`] of another form's records this tensor's records
    /// carry whole (an expert bank's lent records, carrying its conveyor or
    /// its scratch): a dense floating tensor may also be viewed as a
    /// non-dense form (`TensorInner::carried_region`).
    pub fn carried_region(
        &self,
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Result<Tensor, TensorError> {
        self.inner
            .carried_region(element.id(), extents, byte_offset)
            .map(|inner| Tensor {
                inner: Arc::new(inner),
            })
    }

    /// A strided-record view of another element carried by this contiguous
    /// tensor (`TensorInner::carried_records`).
    pub fn carried_records(
        &self,
        element: Element,
        extents: &[u64],
        slot_bytes: u64,
    ) -> Result<Tensor, TensorError> {
        self.inner
            .carried_records(element.id(), extents, slot_bytes)
            .map(|inner| Tensor {
                inner: Arc::new(inner),
            })
    }

    /// Records `start..end` of this tensor (its leading-axis rows) as a
    /// region of their own (`TensorInner::record_region`).
    pub fn record_region(&self, start: u64, end: u64) -> Result<Tensor, TensorError> {
        self.inner.record_region(start, end).map(|inner| Tensor { inner: Arc::new(inner) })
    }

    /// Where this canonical tensor's records (leading-axis rows) lie: one
    /// after another from its first byte. None for a tensor without records
    /// of their own (no rows, rows of no bytes, or rows laid out together).
    pub fn record_placement(&self) -> Option<RecordPlacement> {
        self.inner.record_placement()
    }

    /// Allocate without initializing storage. A pure-output kernel can use
    /// this to avoid a host zero-fill before writing the result.
    ///
    /// # Safety
    /// Every byte of the tensor's physical layout, including padding, must
    /// be initialized before the tensor is read or passed as a device input.
    pub unsafe fn uninitialized(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        // SAFETY: the caller upholds the complete-initialization contract.
        unsafe {
            seismic_runtime::api::tensor::TensorInner::uninitialized(
                charges.inner(),
                element.id(),
                extents,
            )
        }
        .map(|inner| Tensor {
            inner: Arc::new(inner),
        })
    }

    /// A zero-filled tensor in storage the host writes and reads in place
    /// while device work that uses it is queued or running
    /// (`Contract::Shared`): memory cached for the host's reads and stores
    /// on every backend (mapped pinned host memory on CUDA, a host-cached
    /// type on Vulkan, never a BAR window): the slots of a table the host
    /// fills while steps that read it wait at a gate (`Timeline`), or a
    /// notice the device writes for the host. On Metal it is
    /// `MTLStorageModeShared`, as is every Metal tensor.
    pub fn shared(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::shared(charges.inner(), element.id(), extents)
            .map(|inner| Tensor {
                inner: Arc::new(inner),
            })
    }

    pub fn shared_records(
        charges: &Charges,
        element: Element,
        extents: &[u64],
        slot_bytes: u64,
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::shared_records(
            charges.inner(),
            element.id(),
            extents,
            slot_bytes,
        )
        .map(|inner| Tensor {
            inner: Arc::new(inner),
        })
    }

    /// A zero-filled tensor of coherent words the host and running device
    /// work exchange (`Contract::Words`; [`Tensor::load_acquire`],
    /// [`Tensor::store_release`]): timelines, park and answer words, maps
    /// and directories.
    pub fn words(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::words(charges.inner(), element.id(), extents).map(
            |inner| Tensor {
                inner: Arc::new(inner),
            },
        )
    }

    /// A [`Tensor::words`] tensor whose every order across the
    /// device's queues the protocol of the work that uses them gives: work
    /// of one native queue never waits for another's use of them (host
    /// access still waits for every use). A slot of an exchange that one
    /// queue's work requests and another's waits on, which the host
    /// answers.
    pub fn protocol_words(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::protocol_words(
            charges.inner(),
            element.id(),
            extents,
        )
        .map(|inner| Tensor {
            inner: Arc::new(inner),
        })
    }

    /// A zero-filled tensor in upload storage (`Contract::Upload`): what
    /// the host only writes in place while device work reads it, where a
    /// graph run's inputs lie (a large BAR's on Vulkan, whose host reads
    /// are uncached). The host never reads it.
    pub fn upload(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::upload(charges.inner(), element.id(), extents)
            .map(|inner| Tensor {
                inner: Arc::new(inner),
            })
    }

    /// Write `bytes` at `offset` bytes into this view without waiting for
    /// device work that uses its storage.
    ///
    /// # Safety
    /// The tensor was made by [`Tensor::shared`] (or is a view of one), and
    /// no device work in flight reads or writes these bytes: what the device
    /// reads after it, it reads after a gate the host opens once written.
    pub unsafe fn write_shared(&self, offset: u64, bytes: &[u8]) -> Result<(), TensorError> {
        // SAFETY: the caller upholds the contract.
        unsafe { self.inner.write_shared(offset, bytes) }
    }

    /// The host address of this view's first byte, where the host addresses
    /// its storage in place (a [`Tensor::shared`] view); none otherwise.
    /// Valid while the tensor lives. Bytes written through it are written
    /// under [`Tensor::write_shared`]'s contract, in place (a read from a
    /// file landing straight in a staging record, or an in-engine co-processor
    /// slot); floating values read out to a caller leave through
    /// [`Tensor::read_to_host`] or [`Element::canonicalize_in_place`], never
    /// raw, so NaN payloads are unobservable.
    pub fn shared_address(&self) -> Option<std::ptr::NonNull<u8>> {
        self.inner.host_address()
    }

    /// Wait for any pending slab-adoption copy (`Pool::return_freed`)
    /// populating this view's slab to finish before direct host access via
    /// [`Self::shared_address`]. Lock-free no-op for non-slab tensors and
    /// already settled slabs.
    pub fn wait_adopted(&self) -> Result<(), TensorError> {
        self.inner.wait_adopted().map_err(TensorError::Execution)
    }

    /// Whether any pending slab-adoption copy populating this view's slab has
    /// settled. Lock-free and driver-free; safe inside a no-blocking-allocation
    /// scope.
    pub fn is_adopted(&self) -> bool {
        self.inner.is_adopted()
    }

    /// Read `into.len()` bytes at `offset` bytes into this view without
    /// waiting for device work that uses its storage. A dense floating
    /// tensor is refused ([`TensorError::FloatingSharedRead`]): its values
    /// leave only through the reads that give every NaN as the registry's
    /// one NaN.
    ///
    /// # Safety
    /// The tensor was made by [`Tensor::shared`] (or is a view of one), and
    /// no device work in flight writes these bytes: the device wrote them
    /// before a signal the host waited for.
    pub unsafe fn read_shared(&self, offset: u64, into: &mut [u8]) -> Result<(), TensorError> {
        // SAFETY: the caller upholds the contract.
        unsafe { self.inner.read_shared(offset, into) }
    }

    /// A [`Tensor::shared`] view's 32-bit words, for stores that order
    /// nothing: a device reading one sees the store in time, and no other
    /// write by it. [`TensorError::SharedWord`] as [`Tensor::load_acquire`].
    pub fn shared_words(&self) -> Result<&[std::sync::atomic::AtomicU32], TensorError> {
        self.inner.shared_words()
    }

    /// The 32-bit word at `offset` bytes into a [`Tensor::shared`] view (or
    /// any view of host-addressed storage), loaded with acquire ordering
    /// while device work that uses it may be running: what the device wrote
    /// before publishing the word (a store after a system-scope fence) is
    /// visible after it. It neither waits for nor excludes device work.
    /// [`TensorError::SharedWord`] when the word is not 4-byte aligned, lies
    /// outside the view, or its storage is not host-addressed.
    pub fn load_acquire(&self, offset: u64) -> Result<u32, TensorError> {
        self.inner.load_acquire(offset)
    }

    /// Publish `value` as the 32-bit word at `offset` bytes into a
    /// [`Tensor::shared`] view to device work that may be running: a
    /// release store, then a sequentially consistent fence. Every earlier
    /// host write is visible to a device load of the word under a
    /// system-scope acquire (a system-coherent load, then a system-scope
    /// fence), and the store is ordered before every later host load. It
    /// neither waits for nor excludes device work; errors as
    /// [`Tensor::load_acquire`].
    pub fn store_release(&self, offset: u64, value: u32) -> Result<(), TensorError> {
        self.inner.store_release(offset, value)
    }

    /// The 64-bit word at `offset` bytes, loaded as one access with acquire
    /// ordering, as [`Tensor::load_acquire`] loads a 32-bit one; the word
    /// 8-byte aligned.
    pub fn load_acquire_u64(&self, offset: u64) -> Result<u64, TensorError> {
        self.inner.load_acquire_u64(offset)
    }

    /// Publish `value` as the 64-bit word at `offset` bytes as one store, as
    /// [`Tensor::store_release`] publishes a 32-bit one: a reader never
    /// assembles a value the host never held. The word 8-byte aligned.
    pub fn store_release_u64(&self, offset: u64, value: u64) -> Result<(), TensorError> {
        self.inner.store_release_u64(offset, value)
    }

    /// Publish `update` of the 64-bit word at `offset` bytes as one
    /// read-modify-write, where it returns a value for what the word holds,
    /// as [`Tensor::store_release_u64`] publishes a store; none leaves the
    /// word as it is. Whether it published. The word 8-byte aligned.
    pub fn update_release_u64(
        &self,
        offset: u64,
        update: impl FnMut(u64) -> Option<u64>,
    ) -> Result<bool, TensorError> {
        self.inner.update_release_u64(offset, update)
    }

    /// A zero-filled owned tensor.
    pub fn zeros(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::zeros(charges.inner(), element.id(), extents).map(
            |inner| Tensor {
                inner: Arc::new(inner),
            },
        )
    }
    /// A zero-filled device-local mirror paired with an authoritative
    /// host-addressed `host` tensor of identical layout. GPU kernels read the
    /// device allocation while host-evaluated launch conditions read `host`.
    pub fn mirrored(charges: &Charges, host: &Tensor) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::mirrored(charges.inner(), &host.inner).map(
            |inner| Tensor {
                inner: Arc::new(inner),
            },
        )
    }
    /// An owned tensor initialized from host bytes in the representation's
    /// canonical dense layout.
    pub fn from_host(
        charges: &Charges,
        element: Element,
        extents: &[u64],
        bytes: &[u8],
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::from_host(
            charges.inner(),
            element.id(),
            extents,
            bytes,
        )
        .map(|inner| Tensor {
            inner: Arc::new(inner),
        })
    }
    pub fn read_to_host(&self) -> Result<Vec<u8>, TensorError> {
        self.inner.read_to_host()
    }
    /// Replaces the bytes of this exact tensor view.  The byte count must
    /// match its canonical representation layout; allocation-level access
    /// exclusion makes this safe even when other views share the allocation.
    pub fn write_from_host(&mut self, bytes: &[u8]) -> Result<(), TensorError> {
        self.inner.write_from_host(bytes)
    }
    /// Write a canonical upload tensor's physical bytes in place as `fill`
    /// hands them over, each chunk at its byte offset, holding the tensor's
    /// host access until `fill` returns: never a second whole tensor on the
    /// host. Covering every byte is `fill`'s to do; on error the tensor is
    /// only partly initialized and must not be used.
    pub fn write_chunks(
        &mut self,
        fill: impl FnOnce(&mut dyn FnMut(u64, &[u8]) -> std::io::Result<()>) -> std::io::Result<()>,
    ) -> Result<(), TensorError> {
        self.inner.write_chunks(fill)
    }
    pub fn device(&self) -> Device {
        Device {
            inner: seismic_runtime::api::tensor::opening(&self.inner).clone(),
        }
    }
    pub fn element(&self) -> Element {
        Element(self.inner.representation())
    }
    pub fn extents(&self) -> &[u64] {
        self.inner.extents()
    }
    pub fn strides(&self) -> &[u64] {
        self.inner.strides()
    }
    /// A view over a contiguous range of the leading axis.
    pub fn slice_leading(&self, start: u64, end: u64) -> Result<Tensor, TensorError> {
        self.inner.slice_leading(start, end).map(|inner| Tensor {
            inner: Arc::new(inner),
        })
    }
    /// A plain (non-slab) view over a contiguous range `[start, end)` within a
    /// single backing slab, even when the range spans an entire slab (suitable
    /// for `Device::submit_fill_copies` and direct host reads/writes).
    pub fn physical_slab_slice(&self, start: u64, end: u64) -> Result<Tensor, TensorError> {
        self.inner
            .physical_slab_slice(start, end)
            .map(|inner| Tensor {
                inner: Arc::new(inner),
            })
    }
    /// A canonical-layout view with different logical extents and identical
    /// physical byte coverage.
    pub fn reshape(&self, extents: &[u64]) -> Result<Tensor, TensorError> {
        self.inner.reshape(extents).map(|inner| Tensor {
            inner: Arc::new(inner),
        })
    }
    pub fn byte_len(&self) -> u64 {
        self.inner.byte_len()
    }
    pub fn storage_bytes(&self) -> u64 {
        self.inner.storage_bytes()
    }
    /// Raw device virtual address for this tensor's backing allocation (for
    /// native cross-device collectives).
    pub fn device_address(&self) -> u64 {
        self.inner.device_address()
    }
    /// Physical bytes charged to this tensor's backing allocation.
    pub fn charged_bytes(&self) -> u64 {
        self.inner.charged_bytes()
    }
    /// The bytes of this contiguous view charged to each store: the share
    /// of its allocation's path charges its byte range covers.
    pub fn view_store_charges(&self) -> Result<Vec<(StoreId, u64)>, TensorError> {
        self.inner.view_store_charges()
    }
    pub fn observe_storage(&self) -> TensorStorageObserver {
        TensorStorageObserver {
            inner: self.inner.observe_storage(),
        }
    }
    pub fn belongs_to(&self, device: &Device) -> bool {
        Arc::ptr_eq(seismic_runtime::api::tensor::opening(&self.inner), device.inner())
    }
    pub fn shares_allocation(&self, other: &Tensor) -> bool {
        self.inner.shares_allocation(&other.inner)
    }

    /// Physical bytes released if exactly these tensor handles are dropped.
    /// Views and clones outside the supplied set continue to pin storage.
    pub fn reclaimable_bytes<'a>(
        tensors: impl IntoIterator<Item = &'a Tensor>,
    ) -> Result<u64, TensorError> {
        seismic_runtime::api::tensor::TensorInner::reclaimable_bytes(
            tensors.into_iter().map(|tensor| &tensor.inner),
        )
    }
    pub(crate) fn descriptor(&self) -> seismic_runtime::api::tensor::TensorDescriptor {
        self.inner.descriptor()
    }
    pub(crate) fn inner(&self) -> &Arc<seismic_runtime::api::tensor::TensorInner> {
        &self.inner
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("element", &self.element().name())
            .field("extents", &self.extents())
            .finish()
    }
}

/// Checked dynamic integration for runtime-discovered functions.
pub mod dynamic;

/// Numerical policy values shared by every host language.
pub mod precision {
    pub use seismic_lang::precision::*;
}

#[cfg(test)]
mod transfer_tests {
    use super::*;

    #[test]
    fn copy_rejects_signal_index_overflow() {
        let devices = Devices::discover(&[]).expect("devices are discovered");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("cpu device opens");
        let charges = Charges::tally(&device);
        let word = Tensor::zeros(&charges, Element::i32(), &[1]).expect("signal tensor allocates");
        let transfer = Transfer::new(&device).expect("cpu transfer opens");
        let err = transfer
            .copy(&[TransferItem::Signal {
                word: &word,
                index: u64::MAX / 4 + 1,
                value: 1,
            }])
            .expect_err("signal index overflowing byte offset must return TransferError");
        assert!(
            matches!(err, TransferError::Run(_)),
            "expected TransferError::Run, got {err:?}"
        );
    }

    #[test]
    fn charges_share_preserves_entries_and_confinement() {
        let devices = Devices::discover(&[]).expect("devices are discovered");
        let device = devices
            .open_backend(BackendName::Cpu)
            .expect("cpu device opens");

        // `Charges::none` stays unallocating when shared.
        let none = Charges::none(&device);
        let shared_none = none.share();
        for contract in Contract::ALL {
            assert!(shared_none.entry(contract).is_none());
        }

        // `device.charges` preserves every minted entry when shared.
        let tally = Arc::new(memory::Tally::unbounded(StoreIdentity::HostRam));
        let full = device.charges(|_| tally.clone());
        let shared_full = full.share();
        for contract in Contract::ALL {
            assert_eq!(
                shared_full.entry(contract).map(|e| e.store().clone()),
                full.entry(contract).map(|e| e.store().clone()),
            );
        }

        // Single-store `charges_in` preserves its entry when shared.
        let single = device.charges_in(Contract::DeviceOnly, tally);
        let shared_single = single.share();
        assert_eq!(
            shared_single
                .entry(Contract::DeviceOnly)
                .map(|e| e.store().clone()),
            Some(StoreIdentity::HostRam)
        );
        let alloc = Tensor::zeros(&shared_single, Element::f32(), &[4])
            .expect("shared charges allocate through the preserved entry");
        assert!(alloc.extents() == [4]);
    }
}


