//! The public Seismic API (spec §14): devices, tensors, prepared kernels,
//! runtime-discovered functions, and the helpers generated bindings compose.
//! This crate re-exports and
//! composes; it contains no second implementation.
//!
//! Consumers import only this crate and `seismic-build`. Nothing here
//! exposes `PlanSpace`, `FrozenPlan`, `ExecutableVariant`, target domains,
//! solver decisions, raw backend buffers, binding indices, or manual arena
//! allocation (§14.6).
//!
//! W9-B owns device/tensor internals, W9-C owns invocation, W9-A owns the
//! generated-code contract. Dynamic callers use [`dynamic`] without implementing
//! the unsafe generated entry contract.

pub use seismic_compiler::errors::{
    CheckedBundleError, ExecutionError, InvocationError, PreparationError, RefusalReading,
    TargetError,
};
pub use seismic_compiler::feedback::{
    EvaluationMethod, FeedbackOptions, FeedbackReport, InvocationRange, InvocationScope,
    PreparationOptions,
};
pub use seismic_lang::checked::{
    CmpOp, Encoded as LaunchEncoding, NativeCondition, NativeImplementation,
    NativeLaunch, NativeNatExpr, NativeParameter, NativeScratch, NativeSpecialization,
    NativeSpecializationError, DeviceBound, OnDevice, RecordPort,
};
pub use seismic_lang::precision::{Finite, Limit, PrecisionPolicy, SpecialPolicy, Tolerance};
pub use seismic_native_cpu::repack::ScaledCodeRows;
pub use seismic_runtime::native::graph::DagNode;
pub use seismic_runtime::{
    harden_process_dll_search, quiesce_for_process_exit, BatchOpKind, DeviceLocalHeadroom,
    DirectExternalOp, HostTierHeadroom,
};
/// Numerical comparison helpers used by validation frontends, and the one
/// selector of the backends a test runs on.
pub mod testing {
    pub use seismic_compiler::numerics::{compare_element, ElementComparison};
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

    /// Open executor `id` of `devices` with `options` as a device of its
    /// own, charging `stores`, shared with no other open: a test's, beside
    /// other tests in one process, reads and bounds what its own stores
    /// count ([`super::memory::Tally`]).
    #[cfg(feature = "fixtures")]
    pub fn open_own(
        devices: &super::Devices,
        id: super::ExecutorId,
        options: super::DeviceOptions,
        stores: Vec<std::sync::Arc<dyn super::memory::Store>>,
    ) -> Result<super::Device, super::OpenError> {
        devices.inner.open_own(id, options, stores).map(|inner| super::Device { inner })
    }

    /// [`open_own`] of the first executor of `backend`.
    #[cfg(feature = "fixtures")]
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
    #[cfg(feature = "fixtures")]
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
    #[cfg(feature = "fixtures")]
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
pub use seismic_runtime::memory::process_footprint;
pub use seismic_runtime::artifacts::{
    ArtifactKey, ArtifactStore, DeviceOptions, DirectoryStore, Eviction, Examining, MemoryStore, ProgramStore,
    DEFAULT_CAPACITY as DEFAULT_STORE_CAPACITY,
};
/// The embedder's ledger as Seismic charges it: every byte a device takes is
/// charged to one [`memory::Entry`] of the [`memory::Store`] it lies in.
pub mod memory {
    pub use crate::Charges;
    pub use seismic_runtime::memory::{
        AllocationFailure, Backed, BackedCharge, CarvableCharge, Carved, Change, Charge, Charging,
        DropInChange, Entry, Grant, HostBlock, NoBlockingAllocationGuard, PageSize, Refused,
        ScopedDrop, Store, Tally, TransientBuffer, Wiring, assert_blocking_allocation_allowed,
        enter_no_blocking_allocation,
    };
}
pub use seismic_runtime::probes::{carry as carry_probe_results, floor_failure as probe_floor_failure, has_unrun as has_unrun_probes, is_probe_invocation, probe_misses, probe_runs, serve_probe_if_asked, KeptProbe, ProbeFailure, ProbeRun, NAMESPACE as PROBE_NAMESPACE, PROBE_COMMAND, PROBE_LIMIT};
#[doc(hidden)]
#[cfg(not(target_os = "macos"))]
pub use seismic_runtime::probes::store_vulkan_for_test as store_vulkan_probes_for_test;
/// What a native declaration reads of the device it runs on, `device.NAME`,
/// and how each backend establishes it.
pub use seismic_lang::device;
pub use seismic_runtime::formation::FormedPrograms;
pub use seismic_runtime::{large_page_backing, unmeasured_graph_cost, LargePageBacking};
/// Offline formation coverage of a generated module's native
/// implementations, and offline formation of the kernels a program requests.
#[cfg(feature = "coverage")]
pub mod coverage {
    use crate::{generated::Module, KernelRequest, NativeSpecialization};
    pub use seismic_runtime::native::coverage::{
        form, Configuration, Coverage, CoverageError, Formation, FormationFailure, Forming,
        GroupSite, InProcess, ProgramEntry, ProgramSource, Progress, RequestFailure, Target,
        Toolchain, Untaken, Verdict,
    };

    /// Every resident weight representation a weight slot of `module`'s
    /// native implementations does not take while it takes another, on
    /// `toolchain`'s backend, by preprocessing alone.
    pub fn untaken(module: &Module, toolchain: &Toolchain) -> Result<Vec<Untaken>, CoverageError> {
        seismic_runtime::native::coverage::untaken(module.checked(), toolchain)
    }

    /// Form every native implementation of `module` with `toolchain`,
    /// through `forming`, until every preprocessor group of its sources has
    /// been formed under some configuration. `progress` counts the entries
    /// searched.
    pub fn cover(
        module: &Module,
        toolchain: &Toolchain,
        forming: &dyn Forming,
        progress: &Progress,
    ) -> Result<Coverage, CoverageError> {
        seismic_runtime::native::coverage::cover(module.checked(), toolchain, forming, progress)
    }

    /// Form the base configuration of every native implementation of
    /// `module` with `toolchain`, through `forming`, in parallel across
    /// entries. `progress` counts the entries formed.
    pub fn form_bases(
        module: &Module,
        toolchain: &Toolchain,
        forming: &dyn Forming,
        progress: &Progress,
    ) -> Result<Coverage, CoverageError> {
        seismic_runtime::native::coverage::form_bases(module.checked(), toolchain, forming, progress)
    }

    fn lower_requests(
        module: &Module,
        toolchain: &Toolchain,
        requests: &[KernelRequest],
    ) -> Vec<seismic_runtime::native::coverage::Request> {
        requests
            .iter()
            .map(|request| {
                assert_eq!(
                    request.backend,
                    toolchain.backend(),
                    "a request forms on its own backend"
                );
                seismic_runtime::native::coverage::Request {
                    entry: module
                        .checked()
                        .entry_named(request.entry)
                        .expect("a request names an entry of its module"),
                    bindings: request.elements.iter().fold(
                        seismic_lang::entry::ElementBindings::new(),
                        |bindings, (name, element)| bindings.bind(name, element.id()),
                    ),
                    statics: request
                        .statics
                        .iter()
                        .fold(NativeSpecialization::new(), |statics, (name, value)| {
                            statics.with_static(name.clone(), *value)
                        }),
                }
            })
            .collect()
    }

    /// Form every kernel request at its default specialization on
    /// `toolchain`'s base configuration, in parallel through `forming`;
    /// results in request order. `progress` counts the requests formed.
    pub fn form_requests(
        module: &Module,
        toolchain: &Toolchain,
        forming: &dyn Forming,
        requests: &[KernelRequest],
        progress: &Progress,
    ) -> Vec<Result<(), RequestFailure>> {
        let requests = lower_requests(module, toolchain, requests);
        seismic_runtime::native::coverage::form_requests(
            module.checked(),
            toolchain,
            forming,
            &requests,
            progress,
        )
    }

    /// Like [`form_requests`], forming each request across every base device
    /// configuration of `toolchain` (on Vulkan: Wave32/Wave64, `MATRIX=0/1`,
    /// `MAXIMAL_RECONVERGENCE=0/1`).
    pub fn form_requests_on_bases(
        module: &Module,
        toolchain: &Toolchain,
        forming: &dyn Forming,
        requests: &[KernelRequest],
        progress: &Progress,
    ) -> Vec<Result<(), RequestFailure>> {
        let requests = lower_requests(module, toolchain, requests);
        seismic_runtime::native::coverage::form_requests_on_bases(
            module.checked(),
            toolchain,
            forming,
            &requests,
            progress,
        )
    }

    /// Like [`form_requests`], forming each request across explicit device
    /// `configurations` (e.g. a non-floor Vulkan `FormationTarget`).
    pub fn form_requests_on(
        module: &Module,
        toolchain: &Toolchain,
        forming: &dyn Forming,
        requests: &[KernelRequest],
        configurations: &[Configuration],
        progress: &Progress,
    ) -> Vec<Result<(), RequestFailure>> {
        let requests = lower_requests(module, toolchain, requests);
        seismic_runtime::native::coverage::form_requests_on(
            module.checked(),
            toolchain,
            forming,
            &requests,
            configurations,
            progress,
        )
    }
}
/// Replay of the tuning search against recorded surveys (development).
pub use seismic_runtime::native::replay;
pub use seismic_runtime::native::survey::{
    SurveyIndex, SurveyRecord, SurveyedPoint, SurveyedRow, SurveyedWork, WorkOutcome,
};
pub use seismic_runtime::native::search::{
    Cost, LaunchKey, ParameterValues, SearchSettings, SearchStop,
};
pub use seismic_runtime::native::trace::{
    host_seconds, GateOpening, SubmissionTrace, TraceDetail, TraceError, TracedLaunch,
    TracedLaunchGeometry, TracedQueueSubmission, TracedSubmission,
};
pub use seismic_runtime::native::tune::{
    admit, governing_ratio, reselect, return_freed_pages, BuildError, Configuration, ProcessFootprint, ProcessId,
    ConfigurationRecord, Constraint, CoverageCheck, CoverageOutcome, DeclaredParameter, Difference,
    Exclusion, FormationRecord, Formed, GoverningStep, Grounded, Narrowed, NumericalObservation,
    NumericalRequirement, Outcome, Performed, PieceMemory, PointInputs, PointMeasurement,
    PointRecord, PointSpec, ProcessMemory, Reselection, SearchPlan, Spent, Stage,
    Standing, StepPower, Strategy, SubjectComparison, SubjectMeasurement, SurveyPlan, SurveyProgress, TuneError,
    TuningDisposition, TuningInitializer, TuningMethod, TuningResult, TuningTime, UnitPlan,
    Violation, Work, Workers, WorkloadRotation, WrittenRows, BF16_ROUNDING_RMS,
    COMPARISON_VERSION, GOVERNING_STEP, MARGIN_BITS,
};
pub use seismic_runtime::api::formation_worker_count;
pub use seismic_runtime::native::{
    Footprint, GraphReplays, NativeAdmission, NativeArtifactIdentity, NativeQueue, Observed, Quote,
};

/// Result of checking one native entry's element bindings without device
/// formation. Acceptance proves only checked source semantics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeBindingCheck {
    AcceptedByCheckedEntry,
    Unsupported(String),
}

/// One checked tensor port or result before device or native implementation formation.
/// The byte count uses the registered canonical representation layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeTensorMetadata {
    pub element: Element,
    pub extents: Vec<u64>,
    pub canonical_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeTensorParameterCheck {
    Checked(NativeTensorMetadata),
    Unsupported(String),
}

/// Checked result leaves in schema order; `None` is a scalar leaf. Native
/// graph formation still has to reject scalar results and validate the node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeTensorResultsCheck {
    Checked(Vec<Option<NativeTensorMetadata>>),
    Unsupported(String),
}

/// The CPU native ABI that generated bindings wrap. Kernel authors use the
/// generated `Context` of their entry instead.
pub mod native_cpu {
    pub use seismic_native_cpu::abi::{
        CpuInvocation, CpuKernelFn, CpuLaunchVariants, CpuNativeKernels, CpuVariant,
    };
}

/// What recorded graphs are made of and what a device's hold for it.
pub use seismic_compiler::graph_cost::{GraphBytes, GraphCensus, GraphCost, LaunchGraphs, LaunchedGraph};
pub use seismic_lang::expr::{BigInt, BigUint};
pub use seismic_lang::ids::StableEntryId;
pub use seismic_lang::reference_math::conversion::exact_f64;
pub use seismic_lang::registry::{
    f16_bits, f16_to_f32, record_table_bytes, BackendName, GgufScales, Grid, GridScale, Layout, OperandRecipe,
};
pub use seismic_lang::types::DType;
/// The Seismic CPU library every CPU native kernel builds on.
pub use seismic_native_cpu as cpu;
pub use seismic_runtime::api::tensor::RecordPlacement;
pub use seismic_runtime::api::HostRegion;
pub use seismic_runtime::api::{
    CallError, CompletionOutcome, OutputError, RegionError, SharedWordError, TensorError,
    ViewChargeError, WorkflowError,
};

/// The largest block a dedicated device's allocator takes from its driver
/// for an ordinary allocation (blocks grow from 64 MiB to it).
pub use seismic_compiler::blocks::BLOCK_CAP_BYTES as DEVICE_BLOCK_CAP_BYTES;
pub mod contract;
pub use contract::{
    ContractError, ContractNodeShape, ContractScratchMeta, EntryContract, EntrySizing,
    NativeOperandNorm, OperandFormSpec, OperandRole, ScratchMeta, ScratchSpec, TensorParamSpec,
    TensorResultSpec,
};
/// Primitives for direct graph sizing without bundle decoding or device handles.
pub mod sizing {
    pub use seismic_lang::cpu::CPU_Q8_VALUES;
    pub use seismic_lang::ids::RepresentationId;
    pub use seismic_memory::placement::{
        aligned, colour_ends, liveness_floor, padded, place, Buffer, CompiledPlacement, Placed,
        Span,
    };
    pub use seismic_memory::BUFFER_ALIGNMENT;
    pub use seismic_runtime::api::kernel::{
        EncodedScalar, EncodedWorkflowArgs, EncodedWorkflowArgument, PendingWorkflowResults,
        WorkflowResultRef, WorkflowTensorArgument,
    };
    pub use seismic_runtime::native::graph::{
        argument_reference, bindings_heap, cuda_recorded_census, make_native_port,
        make_timeline_port, operand_carry_ports, plan_heap_of, plan_storage_sizes,
        plan_storage_with_links, recorded_census_of, resolve_operand_links, topology_heap_of,
        CarriedBuffer,
        CompiledStoragePlan, OperandCarrySide, OperandCarrySpec, OperandLinks, OperandNode,
        OperandPair, PlanHeapNode, PlannedStorage, StorageNode, StoragePlacement, StoragePort,
        StorageSizes, INPUT_NODE,
    };
    pub use seismic_runtime::native::timeline::TimelineNode;
    pub use seismic_runtime::native::{
        ScratchNeed, ScratchOperand, MINIMUM_SCRATCH_BYTES, OPERAND_ACTIVATION,
    };
}
mod flight;
pub use flight::{FlightCompletion, FlightRing};
pub mod dim;
pub use dim::{Argument, ArgumentWord, Dim, Reals, Table};

pub use seismic_compiler::blocks::Packing as DeviceBlockPacking;

/// A replay of `backend`'s device block allocator, the rule its blocks are
/// placed by (`DeviceBlockPacking`), or `None` for a backend whose memory is
/// the host's. CUDA blocks are whole granules of the driver's recommended
/// allocation granularity, 2 MiB on every device measured, with ranges 256
/// aligned; Vulkan blocks are exact, capped at 1 GiB (a device whose
/// allocation limit is lower caps them lower), with ranges 256 aligned
/// (matching Vulkan's `MINIMUM_ALIGNMENT` for CPU/GPU cache-line isolation).
pub fn device_block_packing(backend: BackendName) -> Option<DeviceBlockPacking> {
    match backend {
        BackendName::Cuda => Some(DeviceBlockPacking::new(DEVICE_BLOCK_CAP_BYTES, 2 << 20, 256)),
        BackendName::Vulkan => Some(DeviceBlockPacking::new(DEVICE_BLOCK_CAP_BYTES, 1, 256)),
        BackendName::Metal | BackendName::Cpu => None,
    }
}
mod slab;
pub use seismic_discovery::{
    device_node, discover_processors, host_commit_headroom, host_sample, host_sample_with_limits,
    parse_gpu_physical_identity, pin, place_process, reset_host_sample_history,
    unplaced_processors, volume_available, volume_identity, ColdPages, Core, Counted,
    DiscoveryError, FormFactor, HardwareIdentity, Harm, HostNode, HostSample, Inventory, Lag,
    MemoryLimits, MemoryNode, ObservationError, OwnReclaimed, PciLocation, PressureEvents,
    PressureLevel, PressureWaker, ProcessPlacement, Processors, PsiStallUs, RuntimeStatus, Sample,
    Status, StoreMemoryLimit, Supply, SystemIdentity, Wake, WiredFigures, WiredLimit,
    IOGPU_WIRE_RELEASE_LAG, MACOS_STATISTICS_WINDOW, PSI_FULL_CRITICAL_PCT,
};
pub use seismic_lang::forms::MetalPacking;
/// The threads this process may run at once (`seismic-threads`): its share
/// of the machine, which every thread pool of the process sizes itself by.
pub use seismic_threads as threads;
pub use seismic_runtime::native::{LaunchProgram, ProgramStatistic, StatisticValue};
/// Measuring work on a device (`seismic-measure`): the timing session, the
/// sustained clock, the statistics and the records of measured points. The
/// runtime's measurable work is [`KernelPoint`] and [`GraphPoint`].
pub use seismic_measure as measure;
/// Native multi-device collectives and link curve measurement (`seismic-collectives`).
pub use seismic_collectives as collectives;
pub use seismic_runtime::devices::{OpenError, ResolveError};
pub use seismic_runtime::native::{
    GraphPending, GraphPoint, GraphTiming, KernelPoint, NativeSpans, Point, PointPending,
};
pub use seismic_topology::{
    discrete_host_aperture_reserve, discrete_host_aperture_usable, mirrors_upload_to_device,
    shared_discrete_host_aperture_share, unified_multi_heap_device_local_reserve,
    vulkan_non_device_local_submit_reserve, wddm_non_local_headroom, wddm_non_local_reserve,
    wddm_non_local_room, wddm_shared_aperture_multiplier, AccessPath,
    AccessPathId, AllocationLimit, Availability, CacheSize,
    Contract, DeviceMemory, DeviceTopology, Diagnostic, DiagnosticSource, DrmMemory, Executor,
    ExecutorId, ExecutorKind, ExecutorSelector, Grant, GrantKind, Host, HostReads, Identity,
    InterconnectKind, Kind, KindId, KindMemory, Limits, NativeKind, PhysicalDevice,
    PhysicalDeviceId, PhysicalIdentity, Reach, Reported, ReportedBy, Revision, Store, StoreId,
    StoreIdentity, StoreKind, TransferPath, TransferPathId, VolumeId,
};
mod measurer;
pub use measurer::{KernelIdentity, Measurer, PointKey, PointSubject};
/// The recorded machines (`fixtures::recorded`), for other crates' tests.
#[cfg(feature = "fixtures")]
pub use seismic_topology::fixtures;
/// Host samples recorded on real machines (`seismic_discovery::fixtures`),
/// for other crates' tests.
#[cfg(feature = "fixtures")]
pub use seismic_discovery::fixtures as host_samples;
mod pool;
pub use pool::{block_bytes, block_bytes_for_capacity, BlockSize, BlockSizing, NativeAllocations, Pool, PoolCharges, SizingError, WeakPool, BLOCK_ALIGNMENT};
pub use slab::{SlabFill, SlabLayout, SlabRegion, SlabTensor};

use seismic_compiler::prepared::ArgumentValue;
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
        let topology = self.topology();
        let mut identities: Vec<StoreIdentity> = Vec::new();
        let reached = topology
            .access_paths()
            .iter()
            .filter(|path| path.executor() == id)
            .map(|path| path.store())
            .chain([topology.host_ram().id()]);
        for store in reached {
            let identity = topology.store_identity(store).expect("a path's store belongs to its topology");
            if !identities.contains(&identity) {
                identities.push(identity);
            }
        }
        identities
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
/// Bound holders formed within a change and dropped with it (a [`Kernel`], a
/// `Workflow`, a feedback campaign, a `PoolCharges`, or a bound executor
/// program) explicitly retain a handle via [`Charges::share`].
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

    /// Share these exact charges (all reached store entries, single-store
    /// confinement, and kind confinement intact) with a bound holder formed
    /// within the lender's change and dropped with it.
    pub fn share(&self) -> Self {
        Self { inner: self.inner.clone() }
    }
}

impl Device {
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
    /// Reserve budget in this device's graph ledger for `graphs` whole-step
    /// graphs of `launches_per_graph` launches each (including embedded
    /// external ops).
    pub fn hold_whole_step_graph(
        &self,
        launches_per_graph: u64,
        graphs: u64,
    ) -> Result<WholeStepGraphHold, ExecutionError> {
        self.inner
            .hold_whole_step_graph(launches_per_graph, graphs)
            .map(|h| WholeStepGraphHold(Arc::new(h)))
    }
    /// Reserve an exact private [`GraphCensus`] in this device's graph ledger.
    pub fn hold_whole_step_census(
        &self,
        census: GraphCensus,
    ) -> Result<WholeStepGraphHold, ExecutionError> {
        self.inner
            .hold_whole_step_census(census)
            .map(|h| WholeStepGraphHold(Arc::new(h)))
    }
    /// Cumulative host wall time (seconds) spent recording/instantiating
    /// graphs on this device.
    pub fn graph_record_seconds(&self) -> f64 {
        self.inner.graph_record_seconds()
    }
    /// What the graphs the device keeps may be made of: what its graph
    /// families' and plans' live slots hold
    /// ([`NativeGraphFamily::graphs`]).
    pub fn graph_budget(&self) -> GraphCensus {
        self.inner.graph_budget()
    }
    /// What the device's recorded graphs hold for their census, measured
    /// when it opened.
    pub fn graph_cost(&self) -> GraphCost {
        self.inner.graph_cost()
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
    /// Create a formation worker pool sized for this device's backend and live
    /// OS-managed host RAM supply ([`formation_worker_count`]).
    pub fn formation_workers(&self) -> Arc<Workers> {
        self.inner.formation_workers()
    }
    /// Drop cached program-store lookup entries held by this device's program
    /// formers once load-time kernel formation has completed.
    pub fn release_formation_cache(&self) {
        self.inner.release_formation_cache()
    }
    /// Clear accumulated toolchain compile-time observations so optional
    /// tuning search prices challenger compiles without mandatory-census
    /// parallel-contention bias.
    pub fn reset_compile_pricing(&self) {
        self.inner.reset_compile_pricing()
    }
    /// Whether this opened device forms Metal tensor operations (false on
    /// every other backend).
    pub fn forms_tensor_operations(&self) -> bool {
        self.inner.forms_tensor_operations()
    }
    /// Whether large compute-heavy prefill runs should bypass CUDA graph
    /// replay and execute as direct stream launches (`sm_121` / GB10).
    pub fn prefers_direct_prefill(&self) -> bool {
        self.inner.prefers_direct_prefill()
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
    /// Record every native submission on this device until the returned
    /// trace is dropped (measurement only; see `TraceDetail`).
    pub fn trace_submissions(&self, detail: TraceDetail) -> Result<SubmissionTrace, TraceError> {
        SubmissionTrace::start(&self.inner, detail)
    }
    /// Begin a checked direct-native graph on this opened device.
    pub fn native_graph(&self) -> NativeGraph {
        NativeGraph {
            inner: seismic_runtime::native::graph::NativeGraphDraft::new(&self.inner),
        }
    }
    /// Begin a checked metadata graph bound to this device's hardware
    /// properties, for certifying layouts sealed on this device.
    pub fn native_graph_metadata(&self) -> NativeGraphMetadata {
        NativeGraphMetadata::new_for_device(self.backend(), Some(*self.properties()))
    }
    /// Begin an exact graph using a certified Seismic placement.
    ///
    /// Panics if `layout` was not certified for this device's properties:
    /// kernel scratch bounds and active launch masks depend on hardware
    /// properties (`device.shared_bytes_per_group`, `device.units`, etc.), so
    /// sealing against a layout certified for the backend floor or a different
    /// device is an invariant violation.
    pub fn native_graph_with_layout(&self, layout: &NativeGraphLayout) -> NativeGraph {
        assert_eq!(
            layout.device,
            Some(*self.properties()),
            "native graph layout was not certified for this device's properties"
        );
        NativeGraph {
            inner: seismic_runtime::native::graph::NativeGraphDraft::with_layout(
                &self.inner,
                layout.inner.clone(),
            ),
        }
    }
    /// An empty sequence of graph runs to submit together on `queue`.
    pub fn native_sequence(&self, queue: NativeQueue) -> NativeGraphSequence {
        NativeGraphSequence {
            inner: seismic_runtime::native::graph::NativeGraphSequence::new(&self.inner, queue),
        }
    }
    /// Queue byte-identical copies on the device's fill queue
    /// (`NativeQueue::Fill`), ordered against compute work by allocation
    /// hazards (on CUDA: `cuMemcpyHtoDAsync` / `cuMemcpyDtoDAsync` on
    /// `NativeStream::Fill`, followed by `cuEventRecord` so subsequent
    /// `NativeQueue::Compute` readers wait via `cuStreamWaitEvent`).
    pub fn submit_fill_copies(&self, runs: &[TransferRun<'_>]) -> Result<NativeGraphCompletion, CallError> {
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
            .map(|inner| NativeGraphCompletion { inner })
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
    /// The storage registered under a unique storage name (`q4k`,
    /// `q4k@rows16`, `f32`, `gguf_q4_k`).
    pub fn named(name: &str) -> Option<Element> {
        seismic_lang::registry::representation(name).map(Element)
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
        encoding: magnitude_ggml::Encoding,
        scales: GgufScales,
        width: u64,
    ) -> Option<Element> {
        seismic_lang::registry::gguf_source(encoding, scales, width).map(Element)
    }
    /// The registered source of `encoding` scaled as `scales` says,
    /// whatever its rows' width.
    pub fn gguf_packet_source(
        encoding: magnitude_ggml::Encoding,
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
    /// Whether this element uses Trellis/Elastic quantization (`el1..el8`).
    pub fn is_trellis(&self) -> bool {
        seismic_lang::registry::representation_info(self.0).is_trellis()
    }
    /// Whether this element is a residual Trellis format (`el6`, `el8`) whose
    /// base trellis planes can be projected in-place without reading `codes_hi`.
    pub fn has_trellis_residual(&self) -> bool {
        seismic_lang::registry::representation_info(self.0).has_trellis_residual()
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
        // representation in a lock-free table indexed by RepresentationId::position.
        static CODES: std::sync::OnceLock<Vec<std::sync::OnceLock<Option<IntegerCodes>>>> =
            std::sync::OnceLock::new();
        let table = CODES.get_or_init(|| {
            (0..seismic_lang::registry::representations().len())
                .map(|_| std::sync::OnceLock::new())
                .collect()
        });
        *table[self.0.position()].get_or_init(|| self.derive_integer_codes())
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

    fn derive_integer_codes(&self) -> Option<IntegerCodes> {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry::{DecodeComponent, DecodeStep, QuantizedComponent};
        let recipe = seismic_lang::registry::decode_recipe(self.0, DType::F32)?;
        let DecodeComponent::Temporary(code) = recipe.component(QuantizedComponent::Code)? else {
            return None;
        };
        let grid = recipe.steps().iter().any(|step| {
            matches!(
                step,
                DecodeStep::InterpretGridCode { into, .. }
                    | DecodeStep::InterpretTrellisCode { into, .. }
                    if *into == code
            )
        });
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
                seismic_native_cpu::repack::convert(conversion, shape, bytes)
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
    /// (`seismic_native_cpu::decode::decode_f32`), parallelized across host
    /// threads. `None` when the representation has no native decode path or
    /// `bytes` is not its canonical byte count.
    pub fn decode_f32_host(self, shape: &[u64], bytes: &[u8]) -> Option<Vec<f32>> {
        seismic_native_cpu::decode::decode_f32(self.0, shape, bytes)
    }
    /// Fast native CPU decode of canonical dense, packed-row, or external GGUF
    /// bytes of a tensor of `shape` into row-major little-endian `f32` bytes
    /// (`seismic_native_cpu::decode::decode_f32_bytes`), parallelized across
    /// host threads. `None` as [`Element::decode_f32_host`].
    pub fn decode_f32_bytes_host(self, shape: &[u64], bytes: &[u8]) -> Option<Vec<u8>> {
        seismic_native_cpu::decode::decode_f32_bytes(self.0, shape, bytes)
    }
    /// Fast native CPU decode of canonical dense, packed-row, or external GGUF
    /// bytes of a tensor of `shape` directly into caller-owned `out`
    /// (`element_count * 4` little-endian `f32` bytes), avoiding intermediate
    /// heap allocations.
    pub fn decode_f32_bytes_into_host(
        self,
        shape: &[u64],
        bytes: &[u8],
        out: &mut [u8],
    ) -> Option<()> {
        seismic_native_cpu::decode::decode_f32_bytes_into(self.0, shape, bytes, out)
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

pub use seismic_runtime::native::graph::NativeTimelinePort;
pub use seismic_runtime::native::timeline::{AnsweredBy, ParkAnswer};

/// Timeline roles and node kinds (`seismic_runtime::native::timeline`).
pub mod timeline {
    pub use seismic_runtime::native::timeline::{
        Gate, Park, Parks, Publish, Reached, Signal, TimelineNodeKind, TimelineRole, ValuedRole, Wait,
    };
}

/// A monotonic value between the host and one device's native work, of role
/// `R` (`timeline::Gate`, `Reached` or `Parks`), which says who raises it and
/// who waits on it; the handle has only the operations of its role, and a
/// graph's timeline node binds only a timeline of its own role
/// (`NativeGraphBindings::set_timeline`). A sealed graph's node binds it per
/// run: at a wait node (a `Gate`) the device runs nothing after it until the
/// host has raised the timeline to the run's value; at a signal node (a
/// `Reached`) the device raises it to the run's value once the work before
/// has completed, its writes visible to the host.
///
/// So the host never waits on what only it raises, nor the device on what
/// only it raises: on Metal, CUDA and Vulkan each side is its own event,
/// word or semaphore, and such a wait would never return.
///
/// Each side has its own operations and nodes:
///
/// ```
/// use seismic::timeline::{Gate, Reached, Signal, Wait};
/// fn each_side_its_own(
///     graph: &mut seismic::NativeGraph,
///     bindings: &mut seismic::NativeGraphBindings,
///     gate: &seismic::Timeline<Gate>,
///     read: &seismic::Timeline<Reached>,
/// ) {
///     let (opened, done) = (graph.timeline(Wait), graph.timeline(Signal));
///     bindings.set_timeline(opened, gate, 1).unwrap();
///     bindings.set_timeline(done, read, 1).unwrap();
///     gate.signal(1).unwrap();
///     read.wait(1, std::time::Duration::from_secs(1)).unwrap();
/// }
/// ```
///
/// and neither the other's:
///
/// ```compile_fail
/// fn host_waits_on_its_own_gate(gate: &seismic::Timeline<seismic::timeline::Gate>) {
///     gate.wait(1, std::time::Duration::from_secs(1));
/// }
/// ```
///
/// ```compile_fail
/// fn host_signals_the_devices_side(read: &seismic::Timeline<seismic::timeline::Reached>) {
///     read.signal(1);
/// }
/// ```
///
/// ```compile_fail
/// fn gate_bound_to_a_signal_node(
///     graph: &mut seismic::NativeGraph,
///     bindings: &mut seismic::NativeGraphBindings,
///     gate: &seismic::Timeline<seismic::timeline::Gate>,
/// ) {
///     let signal = graph.timeline(seismic::timeline::Signal);
///     bindings.set_timeline(signal, gate, 1);
/// }
/// ```
///
/// ```compile_fail
/// fn park_bound_at_a_value(
///     graph: &mut seismic::NativeGraph,
///     bindings: &mut seismic::NativeGraphBindings,
///     parks: &seismic::Timeline<seismic::timeline::Parks>,
/// ) {
///     let park = graph.timeline(seismic::timeline::Park);
///     bindings.set_timeline(park, parks, 1);
/// }
/// ```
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
    /// (`NativeGraphOutputs::park`), every device write before it visible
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

/// A device-side completion handle for a [`Transfer`] batch or signaled
/// [`NativeGraphSequence`], bridging CUDA `CUevent`, Metal `MTLSharedEvent`,
/// Vulkan `VK_KHR_timeline_semaphore`, and CPU `HostOnly` timelines with
/// `seismic-io` v2's [`TimelinePoint`] and [`TimelineObserver`].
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
    /// [`NativeGraphSequence`] can wait on the batch via `cuStreamWaitEvent`.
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

    /// Order this fresh tensor's allocation across native device queues by
    /// the caller's explicit protocol (`Allocation::order_by_protocol`)
    /// rather than automatic per-allocation cross-queue fences. Must be
    /// called before any device or host access uses the allocation.
    pub fn order_by_protocol(&self) {
        self.inner.order_by_protocol();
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

    /// Allocate an uninitialized tensor in upload storage (`Contract::Upload`).
    ///
    /// # Safety
    /// The caller must initialize every byte before any host read or device
    /// input use.
    pub unsafe fn upload_uninitialized(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        // SAFETY: the caller upholds the initialization contract.
        unsafe {
            seismic_runtime::api::tensor::TensorInner::upload_uninitialized(
                charges.inner(),
                element.id(),
                extents,
            )
        }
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
    /// A zero-filled owned tensor whose records' address table, which a
    /// native record port binds them through, is formed with it through
    /// `charges` and held with its storage: a view of a run of its records
    /// (a streamed table's landed slots) binds through that table, and
    /// binding one allocates nothing.
    pub fn zeros_recorded(
        charges: &Charges,
        element: Element,
        extents: &[u64],
    ) -> Result<Tensor, TensorError> {
        seismic_runtime::api::tensor::TensorInner::zeros_recorded(charges.inner(), element.id(), extents).map(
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
            inner: self.inner.device().clone(),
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
    /// What this tensor's allocation is charged, the record tables its
    /// storage holds included.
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
        Arc::ptr_eq(self.inner.device(), device.inner())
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
    pub(crate) fn descriptor(&self) -> seismic_compiler::prepared::TensorDescriptor {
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

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

/// Failure of `for_device`.
#[derive(Debug)]
pub enum LoadError {
    Bundle(CheckedBundleError),
    Source(SourceLoadError),
    Preparation(PreparationError),
}

impl LoadError {
    fn from_prepare(error: seismic_runtime::api::kernel::PrepareError) -> Self {
        match error {
            seismic_runtime::api::kernel::PrepareError::Source(error) => {
                Self::Source(SourceLoadError::from_internal(error))
            }
            seismic_runtime::api::kernel::PrepareError::Preparation(error) => {
                Self::Preparation(error)
            }
        }
    }
}

/// A checked source/binding error discovered while instantiating a generated
/// entry. The checked compiler object and its internal IDs are deliberately
/// not part of the public API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLoadError {
    message: String,
}

impl SourceLoadError {
    fn from_internal(error: seismic_lang::checked::SourceError) -> Self {
        Self {
            message: error.to_string(),
        }
    }
}

impl fmt::Display for SourceLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SourceLoadError {}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bundle(e) => write!(f, "{e}"),
            Self::Source(e) => write!(f, "{e}"),
            Self::Preparation(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for LoadError {}

/// Symbolic tensor result owned by one workflow draft. It has no ordinary
/// tensor operations and cannot be passed to `Kernel::call`.
#[derive(Clone)]
pub struct WorkflowTensor {
    inner: seismic_runtime::api::kernel::WorkflowResultRef,
}

#[derive(Clone)]
pub struct WorkflowTensorView {
    inner: seismic_runtime::api::kernel::WorkflowResultRef,
    operations: Vec<seismic_runtime::api::kernel::ViewOperation>,
}

impl WorkflowTensor {
    /// Raw workflow result reference for direct graph sizing.
    pub fn raw_ref(&self) -> seismic_runtime::api::kernel::WorkflowResultRef {
        self.inner
    }
    /// A symbolic contiguous view of the leading axis. Bounds and packet
    /// alignment are validated during whole-workflow admission, once the
    /// producer's exact result descriptor exists.
    pub fn slice_leading<S, E>(&self, start: S, end: E) -> WorkflowTensorView
    where
        Dim: From<S> + From<E>,
    {
        WorkflowTensorView {
            inner: self.inner,
            operations: Vec::new(),
        }
        .slice_leading(start, end)
    }
    /// A symbolic canonical reshape of a workflow result. Seismic checks
    /// physical byte coverage and representation before graph execution.
    pub fn reshape<D: Clone>(&self, extents: &[D]) -> WorkflowTensorView
    where
        Dim: From<D>,
    {
        WorkflowTensorView {
            inner: self.inner,
            operations: Vec::new(),
        }
        .reshape(extents)
    }
}

impl WorkflowTensorView {
    pub fn slice_leading<S, E>(&self, start: S, end: E) -> Self
    where
        Dim: From<S> + From<E>,
    {
        let (start, end) = (Dim::from(start), Dim::from(end));
        let mut operations = self.operations.clone();
        operations.push(seismic_runtime::api::kernel::ViewOperation::LeadingSlice {
            start: start.recorded(),
            end: end.recorded(),
        });
        Self { inner: self.inner, operations }
    }
    pub fn reshape<D: Clone>(&self, extents: &[D]) -> Self
    where
        Dim: From<D>,
    {
        let extents = extents.iter().cloned().map(Dim::from).collect::<Vec<_>>();
        let mut operations = self.operations.clone();
        operations.push(seismic_runtime::api::kernel::ViewOperation::Reshape {
            extents: extents.iter().map(Dim::recorded).collect(),
        });
        Self { inner: self.inner, operations }
    }
}

pub enum WorkflowTensorRef<'a> {
    External(&'a Tensor),
    Result(&'a WorkflowTensor),
    View(&'a WorkflowTensorView),
}

impl<'a> From<&'a Tensor> for WorkflowTensorRef<'a> {
    fn from(value: &'a Tensor) -> Self {
        Self::External(value)
    }
}

impl<'a> From<&'a WorkflowTensor> for WorkflowTensorRef<'a> {
    fn from(value: &'a WorkflowTensor) -> Self {
        Self::Result(value)
    }
}

impl<'a> From<&'a WorkflowTensorView> for WorkflowTensorRef<'a> {
    fn from(value: &'a WorkflowTensorView) -> Self {
        Self::View(value)
    }
}

pub enum WorkflowTensorMut<'a> {
    External(&'a mut Tensor),
    Result(&'a mut WorkflowTensor),
    View(&'a mut WorkflowTensorView),
}

impl<'a> From<&'a mut Tensor> for WorkflowTensorMut<'a> {
    fn from(value: &'a mut Tensor) -> Self {
        Self::External(value)
    }
}

impl<'a> From<&'a mut WorkflowTensor> for WorkflowTensorMut<'a> {
    fn from(value: &'a mut WorkflowTensor) -> Self {
        Self::Result(value)
    }
}

impl<'a> From<&'a mut WorkflowTensorView> for WorkflowTensorMut<'a> {
    fn from(value: &'a mut WorkflowTensorView) -> Self {
        Self::View(value)
    }
}

enum WorkflowTensorOwnedValue {
    External(Tensor),
    Result(WorkflowTensor),
}

pub struct WorkflowTensorOwned<'a> {
    value: WorkflowTensorOwnedValue,
    marker: std::marker::PhantomData<&'a ()>,
}

impl<'a> From<Tensor> for WorkflowTensorOwned<'a> {
    fn from(value: Tensor) -> Self {
        Self {
            value: WorkflowTensorOwnedValue::External(value),
            marker: std::marker::PhantomData,
        }
    }
}

impl<'a> From<WorkflowTensor> for WorkflowTensorOwned<'a> {
    fn from(value: WorkflowTensor) -> Self {
        Self {
            value: WorkflowTensorOwnedValue::Result(value),
            marker: std::marker::PhantomData,
        }
    }
}

#[derive(Clone)]
pub struct WorkflowScalar<T> {
    inner: seismic_runtime::api::kernel::WorkflowResultRef,
    marker: std::marker::PhantomData<fn() -> T>,
}

pub enum WorkflowScalarValue<'a, T> {
    Immediate(T),
    Result(&'a WorkflowScalar<T>),
}

/// The contract a generated entry type satisfies.
///
/// # Safety
///
/// Implementations must be emitted together with the content-addressed
/// checked bundle by `seismic-build`. `Args`, `OutputArgs`, `Results`, their
/// encoders, `decode`, and `resolve` must describe that bundle entry exactly. Safe consumers
/// never implement this trait; the unsafe boundary is what lets the runtime
/// treat a schema mismatch as a compiler/generator invariant rather than a
/// recoverable invocation condition.
pub unsafe trait Entry: 'static {
    /// Typed arguments.
    type Args<'a>;
    /// Typed results.
    type Results;
    /// Caller-owned tensor storage for checked native results.
    type OutputArgs<'a>;
    /// Typed arguments whose tensor/scalar leaves may reference results of
    /// earlier nodes in the same workflow draft.
    type WorkflowArgs<'a>;
    /// Typed symbolic results returned while constructing a workflow.
    type WorkflowResults;
    const NAME: &'static str;
    /// Element parameters binding contraction/matrix weights (`rank >= 2`,
    /// read-only), resolved at check time from typed roles on the contract.
    const MATRIX_WEIGHTS: &'static [&'static str];
    /// Fixed device bytes one prepared direct native entry holds: its
    /// scalar-result slots, none without scalar results.
    const NATIVE_SCALAR_RESULT_BYTES: u64;
    /// The checked module this entry belongs to.
    fn module() -> Result<Arc<generated::Module>, CheckedBundleError>;
    fn resolve(module: &generated::Module) -> Result<generated::EntryToken, CheckedBundleError>;
    fn encode(args: Self::Args<'_>) -> generated::EncodedArgs;
    fn encode_outputs(outputs: Self::OutputArgs<'_>) -> generated::EncodedOutputs;
    fn decode(results: generated::DecodedResults) -> Self::Results;
    fn encode_workflow(args: Self::WorkflowArgs<'_>) -> generated::EncodedWorkflowArgs;
    fn decode_workflow(results: generated::PendingWorkflowResults) -> Self::WorkflowResults;
    fn workflow_outputs(results: Self::WorkflowResults) -> Vec<generated::WorkflowResultRef>;
}

/// An entry none of whose native implementations, on any backend, declares
/// a tuning parameter: its static values alone specialize it, so it is
/// prepared without a tuning case. `seismic-build` implements it for every
/// such entry and for no other, so preparing an entry that declares tuning
/// parameters as an untuned one does not compile.
pub trait Untuned: Entry {}

/// A prepared kernel for one entry on one device under one precision
/// policy. `call` validates, selects, allocates, and executes (§14.4).
pub struct Kernel<E: Entry> {
    inner: Arc<seismic_runtime::api::kernel::PreparedAny>,
    marker: std::marker::PhantomData<E>,
}

/// Mutable feedback search state. Kernels returned by this preparation own
/// their executable resources independently and are never changed by continuation.
pub struct FeedbackPreparation<'device, E: Entry> {
    inner: seismic_runtime::api::kernel::FeedbackPreparation<'device>,
    marker: std::marker::PhantomData<E>,
}

impl<'device, E: Entry> FeedbackPreparation<'device, E> {
    /// Start the search on `charges`' device, its trials allocated through
    /// `charges`.
    fn start(
        charges: &'device Charges,
        precision: PrecisionPolicy,
        options: FeedbackOptions,
        bindings: seismic_lang::entry::ElementBindings,
    ) -> Result<(Self, Kernel<E>), LoadError> {
        let module = E::module().map_err(LoadError::Bundle)?;
        let entry = E::resolve(&module).map_err(LoadError::Bundle)?;
        let (inner, kernel) = seismic_runtime::api::kernel::start_feedback(
            module.checked(),
            entry.id(),
            bindings,
            charges.inner(),
            precision,
            options,
        )
        .map_err(LoadError::from_prepare)?;
        Ok((
            Self {
                inner,
                marker: std::marker::PhantomData,
            },
            Kernel {
                inner: Arc::new(kernel),
                marker: std::marker::PhantomData,
            },
        ))
    }

    pub fn continue_for(
        &mut self,
        additional: std::time::Duration,
    ) -> Result<Kernel<E>, LoadError> {
        self.inner
            .continue_for(additional)
            .map(|inner| Kernel {
                inner: Arc::new(inner),
                marker: std::marker::PhantomData,
            })
            .map_err(LoadError::from_prepare)
    }

    pub fn report(&self) -> &FeedbackReport {
        self.inner.report()
    }
}

/// An explicitly selected, top-level native implementation of one entry.
/// It has the same typed call contract as [`Kernel`]. It can be composed into
/// a direct-native graph, but is not a portable workflow/compiler candidate.
pub struct NativeKernel<E: Entry> {
    inner: Arc<seismic_runtime::api::kernel::NativePreparedAny>,
    marker: std::marker::PhantomData<E>,
}

/// Tensor-result native calls from any prepared entries on one device,
/// encoded in order and completed with one device wait.
pub struct NativeTensorBatch {
    inner: seismic_runtime::api::kernel::NativeTensorBatchAny,
}

pub struct NativeTensorBatchCompletion {
    inner: seismic_runtime::api::kernel::NativeTensorBatchCompletionAny,
}

impl NativeTensorBatch {
    /// A batch whose calls' scratch is charged to `charges`.
    pub fn new(charges: &Charges) -> Self {
        Self {
            inner: seismic_runtime::api::kernel::NativeTensorBatchAny::new(charges.inner()),
        }
    }

    pub fn push<E: Entry>(
        &mut self,
        kernel: &NativeKernel<E>,
        args: E::Args<'_>,
        outputs: E::OutputArgs<'_>,
    ) -> Result<(), CallError> {
        self.inner
            .push(&kernel.inner, E::encode(args), E::encode_outputs(outputs))
    }

    pub fn submit(self) -> Result<NativeTensorBatchCompletion, CallError> {
        self.inner
            .submit()
            .map(|inner| NativeTensorBatchCompletion { inner })
    }
}

impl NativeTensorBatchCompletion {
    /// Whether the device has finished the batch, without waiting.
    pub fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }

    /// Observe completion and any device failure. Dropping an unobserved
    /// completion still waits so its mapped inputs stay alive.
    pub fn wait(self) -> Result<(), CallError> {
        self.inner.wait()
    }
}

/// The points of one native tuning unit, whose inputs are built on request
/// and held by the tuner only while its work uses them.
pub trait PointSource<'a, E: Entry> {
    /// The tuner gave up the inputs built for `point`: drop what the source
    /// kept of them. A later [`PointSource::build`] builds them again.
    fn release(&mut self, _point: usize) {}
    /// Every point, in ascending cost.
    fn points(&self) -> Vec<PointSpec>;
    /// The dimensions of calls the unit's configuration serves at shapes its
    /// points' inputs do not take, each naming every dimension its launches
    /// read: a configuration whose launches at any exceed the formed
    /// functions' or the device's limits is excluded as it is formed.
    fn served(&self) -> Vec<std::collections::BTreeMap<String, u64>> {
        Vec::new()
    }
    /// Build point `point`'s inputs, or say why they cannot be built: an
    /// allocation the device refused is [`BuildError::Refused`] (what a
    /// [`TensorError`] or [`CallError`] of allocation capacity converts to),
    /// which the tuner prices and offers again rather than failing the unit.
    fn build(&mut self, point: usize) -> Result<PointInputs<'a>, BuildError>;
    /// A survey ([`Strategy::Survey`]) came this far: reported once its
    /// configurations are counted, before it forms any, and as each batch
    /// of them is formed and measured.
    fn surveyed(&mut self, _progress: SurveyProgress) {}
}

impl<'a, E: Entry, S: PointSource<'a, E> + ?Sized> PointSource<'a, E> for &mut S {
    fn release(&mut self, point: usize) {
        (**self).release(point);
    }
    fn points(&self) -> Vec<PointSpec> {
        (**self).points()
    }

    fn served(&self) -> Vec<std::collections::BTreeMap<String, u64>> {
        (**self).served()
    }

    fn build(&mut self, point: usize) -> Result<PointInputs<'a>, BuildError> {
        (**self).build(point)
    }

    fn surveyed(&mut self, progress: SurveyProgress) {
        (**self).surveyed(progress);
    }
}

/// A typed point source as Seismic's runtime asks it.
struct TypedPoints<'s, 'a, E: Entry>(&'s mut dyn PointSource<'a, E>);

impl<'a, E: Entry> seismic_runtime::native::tune::PointSource<'a> for TypedPoints<'_, 'a, E> {
    fn release(&mut self, point: usize) {
        self.0.release(point);
    }
    fn points(&self) -> Vec<PointSpec> {
        self.0.points()
    }

    fn served(&self) -> Vec<std::collections::BTreeMap<String, u64>> {
        self.0.served()
    }

    fn build(&mut self, point: usize) -> Result<PointInputs<'a>, BuildError> {
        self.0.build(point)
    }

    fn surveyed(&mut self, progress: SurveyProgress) {
        self.0.surveyed(progress);
    }
}

/// The tuning of one native unit of entry `E`, advanced one piece of work at
/// a time. From [`NativeSearch::prepare_defaults`] on the unit holds a legal
/// served choice with a complete record ([`NativeSearch::terminal`]);
/// everything after is optional and can only replace that choice with a
/// better one. A consumer tuning several units decides which unit's next
/// piece ([`NativeSearch::next`]) is worth starting, and whether its whole
/// price fits the budget left ([`Quote::fits`]); a piece begun
/// ([`NativeSearch::perform`]) runs to its end.
pub struct NativeSearch<'a, E: Entry> {
    inner: seismic_runtime::native::tune::UnitSearch<'a>,
    entry: std::marker::PhantomData<E>,
}

/// The compile of a unit's next piece of work ([`NativeSearch::forming`]).
pub type Forming = seismic_runtime::native::tune::Forming;
/// The compile of a unit's canonical program ([`NativeSearch::grounding`]).
pub type Grounding = seismic_runtime::native::tune::Grounding;
pub use seismic_runtime::native::tune::GroundingKey;
impl<'a, E: Entry> NativeSearch<'a, E> {
    /// The unit's mandatory work: form the declared canonical program and
    /// hand it to serving, without building point inputs or observations.
    pub fn prepare_defaults(
        &mut self,
        points: &mut dyn PointSource<'a, E>,
    ) -> Result<(), TuneError> {
        self.inner.prepare_defaults(&mut TypedPoints(points))
    }

    /// The compile of the mandatory work, to run on any thread; none once
    /// the canonical program is formed. [`NativeSearch::grounded`] takes
    /// what it formed and ends the mandatory work.
    pub fn grounding(
        &mut self,
        points: &mut dyn PointSource<'a, E>,
    ) -> Result<Option<Grounding>, TuneError> {
        self.inner.grounding(&TypedPoints(points))
    }

    pub fn grounded(&mut self, grounded: Grounded) -> Result<(), TuneError> {
        self.inner.grounded(grounded)
    }

    /// The compile of the next piece of work ([`Work::forming`]), to run
    /// ahead of it on any thread; none when the piece compiles nothing
    /// ahead.
    pub fn forming(&self) -> Option<Forming> {
        self.inner.forming()
    }

    /// Give up what only running work needs: every point's inputs
    /// (`points` drops what it built), the default's observations of them
    /// and result storage; with no work left, the held programs too. The
    /// served choice and the record stay, and work that follows builds the
    /// inputs again, priced with that.
    pub fn release(&mut self, points: &mut dyn PointSource<'a, E>) {
        self.inner.release(&mut TypedPoints(points))
    }

    /// Offer the next piece with one challenger fewer; false when it has
    /// no fewer to offer.
    pub fn narrow(&mut self) -> bool {
        self.inner.narrow()
    }

    /// Whether any of the unit's points has its inputs resident.
    pub fn holds_inputs(&self) -> bool {
        self.inner.holds_inputs()
    }

    /// The allocations the unit's resident inputs bind, each once: its
    /// identity and its backed bytes. None when the unit holds no inputs.
    pub fn bound_allocations(&self) -> Option<Vec<(u64, u64)>> {
        self.inner.bound_allocations()
    }

    /// How many programs the unit's search holds formed.
    pub fn programs_held(&self) -> usize {
        self.inner.programs_held()
    }

    /// What the unit's held programs hold, as forming them was observed to
    /// add.
    pub fn held_programs(&self) -> u64 {
        self.inner.held_programs()
    }

    /// Give up the programs the unit's search holds; a piece that follows
    /// forms what it runs again, priced with that.
    pub fn give_up_programs(&mut self) {
        self.inner.give_up_programs()
    }

    /// The most a single piece of the unit's work has added to the bytes
    /// held beyond the inputs it kept resident: what an unpriced footprint
    /// is held to; none until a piece of it has been measured.
    pub fn largest_footprint(&self) -> Option<u64> {
        self.inner.largest_footprint()
    }

    /// Hold what the next piece's compile formed. Returns what the
    /// compile took.
    pub fn formed(&mut self, formed: Formed) -> Result<std::time::Duration, TuneError> {
        self.inner.formed(formed)
    }

    /// How the unit's optional work measures and searches.
    pub fn plan(&mut self, plan: UnitPlan) {
        self.inner.plan(plan)
    }

    /// The unit's complete record as it stands.
    pub fn terminal(&self) -> Result<TuningResult, TuneError> {
        self.inner.terminal()
    }

    pub fn terminal_best(&self) -> Result<TuningResult, TuneError> {
        self.inner.terminal_best()
    }

    /// The unit's next piece of work with its whole price; none when it
    /// has none left.
    pub fn next(&self) -> Option<Work> {
        self.inner.next()
    }

    /// Run optional work before the consumer's cutoff. None is for an
    /// explicitly unbounded caller, such as a kernel survey or test.
    pub fn perform(
        &mut self,
        points: &mut dyn PointSource<'a, E>,
        before: Option<std::time::Instant>,
    ) -> Result<Performed, TuneError> {
        self.inner.perform(&mut TypedPoints(points), before)
    }

    /// The longest single operation the unit has completed.
    pub fn longest_operation(&self) -> std::time::Duration {
        self.inner.longest_operation()
    }

    /// What building the inputs the unit holds took: what giving them up
    /// is held to before the load has observed inputs given up.
    pub fn inputs_built(&self) -> Quote {
        self.inner.inputs_built()
    }

    /// The defaults' measurements at the points discovered so far.
    pub fn service_measurements(&self) -> Vec<PointMeasurement> {
        self.inner.service_measurements()
    }

    /// Weigh the unit's points by `weights`, in the order its source gave
    /// them ([`UnitSearch::reweigh`]).
    pub fn reweigh(&mut self, weights: &[f64]) -> Result<bool, TuneError> {
        self.inner.reweigh(weights)
    }

    /// Whether the unit's defaults are measured at every discovery point.
    pub fn discovered(&self) -> bool {
        self.inner.discovered()
    }

    /// Where the unit's tuning stands.
    pub fn standing(&self) -> Standing {
        self.inner.standing()
    }
}

/// Complete numerical `rotation`, its declared performance `workload`, and
/// state initialization/observation as a point's inputs.
pub fn point_inputs<'a, E: Entry>(
    rotation: Vec<E::Args<'_>>,
    workload: WorkloadRotation,
    initialize: Option<TuningInitializer<'a>>,
    written: std::collections::BTreeMap<String, WrittenRows>,
) -> PointInputs<'a> {
    PointInputs {
        rotation: rotation.into_iter().map(E::encode).collect(),
        workload,
        initialize,
        written,
    }
}

/// One workload for native tuning with its inputs built up front: argument
/// sets forming its full numerical contract, an explicit performance workload,
/// and the point's invocation demand. Built up front, its inputs are handed
/// over once: a tuner that gave them up cannot have them built again.
pub struct TuningPoint<'a, E: Entry> {
    pub label: String,
    pub weight: f64,
    /// Served-region identity for keyed reuse and discovery; it does not
    /// independently normalize the expected elapsed-service objective.
    pub class: Option<String>,
    /// The point's cost relative to the unit's other points: points come in
    /// ascending cost, and the tuner predicts a point's time from the
    /// previous one's by the ratio of their costs.
    pub cost: f64,
    pub rotation: Vec<E::Args<'a>>,
    /// Performance invocations selected from the full numerical witness vector.
    pub workload: WorkloadRotation,
    /// Required when the entry has `&mut` parameters: restores every writable
    /// tensor in every rotation. The caller owns the pristine bytes; the tuner
    /// invokes this initializer before reference and validation executions.
    /// Timed passes after a candidate's validated invocation run without it.
    pub initialize: Option<TuningInitializer<'a>>,
    /// The leading-axis rows each named `&mut` parameter's entry writes. A
    /// `&mut` parameter absent here is observed whole, as written
    /// everywhere.
    pub written: std::collections::BTreeMap<String, WrittenRows>,
}

impl<'a, E: Entry> PointSource<'a, E> for Vec<TuningPoint<'a, E>> {
    fn points(&self) -> Vec<PointSpec> {
        self.iter()
            .map(|point| PointSpec {
                label: point.label.clone(),
                weight: point.weight,
                class: point.class.clone(),
                cost: point.cost,
                census: point.weight > 0.0,
            })
            .collect()
    }

    fn build(&mut self, point: usize) -> Result<PointInputs<'a>, BuildError> {
        let point = &mut self[point];
        if point.rotation.is_empty() {
            return Err(BuildError::Failed(format!(
                "the inputs of `{}` were built up front and handed over already",
                point.label
            )));
        }
        Ok(point_inputs::<E>(
            std::mem::take(&mut point.rotation),
            point.workload.clone(),
            point.initialize.take(),
            std::mem::take(&mut point.written),
        ))
    }
}

/// A direct-native graph is assembled from generated entry arguments and
/// symbolic result edges. Seismic derives every intermediate tensor from the
/// checked entry contracts and owns its storage plan.
pub struct NativeGraph {
    inner: seismic_runtime::native::graph::NativeGraphDraft,
}

/// Backend-free storage projection of a native graph. The caller follows the
/// same checked topology as a prepared graph. Native scratch uses the largest
/// checked charge across the declaration's finite tuning choices.
pub struct NativeGraphMetadata {
    backend: BackendName,
    device: Option<crate::device::DeviceProperties>,
    inner: seismic_runtime::native::graph::NativeGraphMetadataDraft,
    planning: PlanningSession,
    /// Per-draft L1 cache of checked entries and calls so repeated nodes inside
    /// a single draft never touch shared `PlanningCaches` locks.
    local_entries: std::collections::HashMap<
        (std::any::TypeId, Vec<(String, Element)>),
        generated::NativeGraphCheckedEntry,
    >,
    local_calls: CheckedCallsCache,
}

/// Checked entries for the active planning session, keyed by the backend, the
/// entry's Rust type (`TypeId::of::<E>()`) and its element bindings: what each
/// binds to is a pure function of those, derived once per active planning wave,
/// which every layer of a graph and every graph of every model, form and load
/// binds again. Keying by `TypeId::of::<E>()` avoids calling `E::module()` on
/// cache hits. Only successes are held, so every failure is the binding's own.
type CheckedEntries = std::collections::HashMap<EntryKey, generated::NativeGraphCheckedEntry>;

type EntryKey = (BackendName, std::any::TypeId, Vec<(String, Element)>);

/// Entry caps on each [`PlanningCaches`] memoization map so long waves of
/// overlapping [`PlanningSession`]s (where `active` does not drop to zero)
/// cannot accumulate unbounded graph-planning state in RAM. Every map is a
/// pure memoization cache; clearing on cap changes no result.
const MAX_CHECKED_ENTRIES: usize = 1_024;
const MAX_CHECKED_CALLS: usize = 4_096;
const MAX_WALKED_CONFIGS: usize = 2_048;

fn insert_bounded<K: Eq + std::hash::Hash, V>(
    map: &mut std::collections::HashMap<K, V>,
    cap: usize,
    key: K,
    value: V,
) {
    if map.len() >= cap && !map.contains_key(&key) {
        *map = std::collections::HashMap::new();
    }
    map.insert(key, value);
}

/// Build-only planning caches shared across all active [`PlanningSession`]s
/// and dropped completely when the last active session ends.
struct PlanningCaches {
    generation: u64,
    checked_entries: std::sync::RwLock<CheckedEntries>,
    checked_calls: std::sync::RwLock<CheckedCallsCache>,
    scratch_walked: std::sync::RwLock<WalkedConfigsCache>,
    launch_walked: std::sync::RwLock<WalkedConfigsCache>,
    modules: std::sync::Mutex<Vec<Arc<generated::Module>>>,
}

impl PlanningCaches {
    fn new(generation: u64) -> Self {
        Self {
            generation,
            checked_entries: Default::default(),
            checked_calls: Default::default(),
            scratch_walked: Default::default(),
            launch_walked: Default::default(),
            modules: Default::default(),
        }
    }

    fn cached_entry_count(&self) -> usize {
        self.checked_entries.read().map_or(0, |map| map.len())
            + self.checked_calls.read().map_or(0, |map| map.len())
            + self.scratch_walked.read().map_or(0, |map| map.len())
            + self.launch_walked.read().map_or(0, |map| map.len())
            + self.modules.lock().map_or(0, |modules| modules.len())
    }
}

/// Active [`PlanningSession`] wave generation (`0` when no planning session is
/// active). Each new planning wave gets a strictly greater nonzero generation,
/// allowing `pin_module_in_active_planning` to skip locking `PLANNING_STATE`
/// whenever no session is active or a module is already pinned for this wave.
static ACTIVE_PLANNING_GENERATION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static NEXT_PLANNING_GENERATION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Pin `module` in `caches` if it has not yet been pinned for `caches`'s wave.
fn pin_module_in_caches(caches: &PlanningCaches, module: &Arc<generated::Module>) {
    if module.is_pinned_for(caches.generation) {
        return;
    }
    let mut pinned = caches.modules.lock().expect("planning modules poisoned");
    if !pinned.iter().any(|existing| Arc::ptr_eq(existing, module)) {
        pinned.push(Arc::clone(module));
    }
    module.mark_pinned_for(caches.generation);
}

/// Pin `module` in the active [`PlanningSession`] wave's caches so repeated
/// `E::module()` calls during planning share one decoded [`generated::Module`]
/// and drop it automatically when the last active planning session ends.
/// Outside any active planning session this is a lock-free no-op; once pinned
/// for the current wave, subsequent calls are also lock-free.
fn pin_module_in_active_planning(module: &Arc<generated::Module>) {
    let active_generation =
        ACTIVE_PLANNING_GENERATION.load(std::sync::atomic::Ordering::Acquire);
    if active_generation == 0 || module.is_pinned_for(active_generation) {
        return;
    }
    let caches = PLANNING_STATE
        .lock()
        .expect("planning session state poisoned")
        .caches
        .clone();
    if let Some(caches) = caches {
        pin_module_in_caches(&caches, module);
    }
}

struct ActivePlanningState {
    active: usize,
    caches: Option<Arc<PlanningCaches>>,
}

static PLANNING_STATE: std::sync::Mutex<ActivePlanningState> =
    std::sync::Mutex::new(ActivePlanningState {
        active: 0,
        caches: None,
    });

/// RAII scope owning the process's active graph-planning caches
/// (`checked_entries`, `checked_calls`, `scratch_walked`, `launch_walked`,
/// and pinned bundle modules).
///
/// Concurrent loads each hold their own `PlanningSession`. Finishing or
/// dropping one session never clears caches while another session is still
/// active; when the last active session ends, all planning caches are dropped
/// (releasing their heap allocations and unpinning decoded bundle modules).
pub struct PlanningSession {
    caches: Option<Arc<PlanningCaches>>,
}

impl PlanningSession {
    /// Enter a graph-planning session, sharing the active caches with any
    /// concurrent session or allocating fresh ones if none is active.
    pub fn begin() -> Self {
        let mut state = PLANNING_STATE
            .lock()
            .expect("planning session state poisoned");
        state.active += 1;
        let caches = state
            .caches
            .get_or_insert_with(|| {
                let generation = NEXT_PLANNING_GENERATION
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ACTIVE_PLANNING_GENERATION
                    .store(generation, std::sync::atomic::Ordering::Release);
                Arc::new(PlanningCaches::new(generation))
            })
            .clone();
        Self {
            caches: Some(caches),
        }
    }

    /// End this planning session explicitly. Returns `Some(released)` with the
    /// number of cached planning entries released if this was the last active
    /// session, or `None` if another session is still active.
    pub fn finish(mut self) -> Option<usize> {
        self.release()
    }

    fn caches(&self) -> &PlanningCaches {
        self.caches
            .as_deref()
            .expect("live PlanningSession always holds caches")
    }

    fn release(&mut self) -> Option<usize> {
        let own_caches = self.caches.take()?;
        let (dropped_caches, released) = {
            let mut state = PLANNING_STATE
                .lock()
                .expect("planning session state poisoned");
            state.active = state
                .active
                .checked_sub(1)
                .expect("planning session count underflow");
            if state.active == 0 {
                ACTIVE_PLANNING_GENERATION.store(0, std::sync::atomic::Ordering::Release);
                let dropped = state.caches.take();
                let released = dropped
                    .as_deref()
                    .map_or(0, PlanningCaches::cached_entry_count);
                (dropped, Some(released))
            } else {
                (None, None)
            }
        };
        drop(dropped_caches);
        drop(own_caches);
        released
    }
}

impl Drop for PlanningSession {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

/// A node's checked shapes and scratch, and the entry they were checked by.
struct CheckedNode {
    checked: generated::NativeGraphCheckedEntry,
    parameters: Vec<Option<(RepresentationId, Vec<u64>)>>,
    results: Vec<Option<(RepresentationId, Vec<u64>)>>,
    scratch: Vec<seismic_runtime::native::ScratchNeed>,
    active_launches: Option<seismic_runtime::native::graph::NodeLaunches>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NativeGraphMetadataError {
    Bundle(CheckedBundleError),
    Unsupported(String),
    /// A call at statics outside its implementation's domain.
    Inadmissible(KernelDomainViolation),
    Tensor(TensorError),
    Call(CallError),
    Workflow(WorkflowError),
}

impl fmt::Display for NativeGraphMetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bundle(error) => write!(f, "{error}"),
            Self::Unsupported(reason) => write!(f, "{reason}"),
            Self::Inadmissible(violation) => write!(f, "{violation}"),
            Self::Tensor(error) => write!(f, "{error}"),
            Self::Call(error) => write!(f, "{error}"),
            Self::Workflow(error) => write!(f, "{error}"),
        }
    }
}

/// An entry call whose statics or bound elements lie outside its
/// implementation's domain on a backend: no configuration satisfies the
/// implementation's `where`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelDomainViolation {
    pub entry: &'static str,
    pub backend: BackendName,
    /// The call's bound element representations, by parameter name.
    pub elements: Vec<(String, String)>,
    /// The call's static dimensions, by name.
    pub statics: Vec<(String, u64)>,
}

impl fmt::Display for KernelDomainViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "`{}` has no admissible {} configuration",
            self.entry,
            self.backend.as_str()
        )?;
        if !self.elements.is_empty() {
            f.write_str(" for [")?;
            for (index, (name, repr)) in self.elements.iter().enumerate() {
                if index > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{name}={repr}")?;
            }
            f.write_str("]")?;
        }
        let statics = self
            .statics
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join(", ");
        write!(f, " at {statics}")
    }
}

impl std::error::Error for NativeGraphMetadataError {}

pub use seismic_runtime::native::graph::{
    GraphFamilyCensus, HostHeap, NativeGraphStorageBytes, UploadRegionFootprint,
};

#[derive(Clone)]
pub struct NativeGraphLayout {
    device: Option<crate::device::DeviceProperties>,
    inner: Arc<seismic_runtime::native::graph::NativeGraphLayout>,
}

impl NativeGraphLayout {
    /// The device properties this layout was certified against, or `None` when
    /// certified offline against the backend floor.
    pub fn device(&self) -> Option<crate::device::DeviceProperties> {
        self.device
    }

    /// Unique identifier of this layout, shared across clones of it.
    pub fn identity(&self) -> u64 {
        self.inner.identity()
    }

    /// The host heap of each plan sealed into this layout, known from the
    /// layout's topology before any plan is sealed
    /// (`NativeGraphPlan::host_heap` is what a sealed plan holds).
    pub fn plan_heap(&self) -> HostHeap {
        self.inner.plan_heap()
    }

    /// The host heap of the shared static topology held once across all plans
    /// sealed into this layout (`NativeGraphPlan::topology_heap`).
    pub fn topology_heap(&self) -> HostHeap {
        self.inner.topology_heap()
    }

    /// The host heap of one static binding of a plan sealed into this
    /// layout, known before any plan is sealed or bound
    /// (`BoundNativeGraphPlan::host_heap` is what a binding holds).
    pub fn bound_heap(&self) -> HostHeap {
        self.inner.bound_heap()
    }

    pub fn storage_bytes(&self) -> NativeGraphStorageBytes {
        self.inner.storage_bytes()
    }
}

fn owned_dimensions(dimensions: &[(&str, u64)]) -> Vec<(String, u64)> {
    dimensions
        .iter()
        .map(|(name, value)| ((*name).to_owned(), *value))
        .collect()
}

/// Named dimensions as a graph takes them, each a [`Dim`] or a `u64`.
fn dims<'n>(dimensions: &[(&'n str, impl Clone + Into<Dim>)]) -> Vec<(&'n str, Dim)> {
    dimensions
        .iter()
        .map(|(name, dimension)| (*name, dimension.clone().into()))
        .collect()
}

/// Each dimension at the recording's facts: what the graph records at.
fn recorded_dimensions<'n>(dimensions: &[(&'n str, Dim)]) -> Vec<(&'n str, u64)> {
    dimensions
        .iter()
        .map(|(name, dimension)| (*name, dimension.recorded()))
        .collect()
}

/// A node's call: its contract and implementation, its entry, backend and
/// dimensions, of which what it checks to is a pure function
/// ([`check_node`]).
#[derive(Clone, PartialEq, Eq, Hash)]
struct CallKey {
    contract: usize,
    implementation: usize,
    entry: &'static str,
    backend: BackendName,
    device: Option<crate::device::DeviceProperties>,
    dimensions: Vec<(String, u64)>,
}

type CheckedCallsCache =
    std::collections::HashMap<CallKey, Result<Arc<CheckedNode>, NativeGraphMetadataError>>;
type WalkedConfigsCache = std::collections::HashMap<
    (usize, Option<crate::device::DeviceProperties>, Vec<u64>),
    Arc<Vec<NativeSpecialization>>,
>;

/// What a call of `checked` (entry `entry` on `backend`) at `dimensions`
/// checks to ([`check_node`]), refusal included, cached for the active
/// [`PlanningSession`] wave: every layer of a graph, every recording and every
/// trace's admission at another model's dimensions repeat the same calls.
fn checked_call(
    caches: &PlanningCaches,
    checked: &generated::NativeGraphCheckedEntry,
    key: CallKey,
    dimensions: &[(&str, u64)],
) -> Result<Arc<CheckedNode>, NativeGraphMetadataError> {
    if let Some(call) = caches
        .checked_calls
        .read()
        .expect("checked calls are never poisoned")
        .get(&key)
    {
        return call.clone();
    }
    let call = check_node(
        caches,
        checked.clone(),
        key.entry,
        key.backend,
        key.device,
        dimensions,
    )
    .map(Arc::new);
    insert_bounded(
        &mut caches
            .checked_calls
            .write()
            .expect("checked calls are never poisoned"),
        MAX_CHECKED_CALLS,
        key,
        call.clone(),
    );
    call
}

/// A native kernel a program needs on a backend: an entry at element
/// bindings and static values. Every specialization of it (its tuning
/// choices) shares the request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct KernelRequest {
    pub backend: BackendName,
    pub entry: &'static str,
    pub elements: std::collections::BTreeMap<String, Element>,
    pub statics: std::collections::BTreeMap<String, u64>,
}

impl KernelRequest {
    fn new(
        backend: BackendName,
        entry: &'static str,
        elements: &[(&str, Element)],
        statics: &NativeSpecialization,
    ) -> Self {
        Self {
            backend,
            entry,
            elements: elements
                .iter()
                .map(|(name, element)| ((*name).to_owned(), *element))
                .collect(),
            statics: statics.statics().clone(),
        }
    }
}

impl fmt::Display for KernelRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let elements = self
            .elements
            .iter()
            .map(|(name, element)| format!("{name}={}", element.name()))
            .collect::<Vec<_>>()
            .join(",");
        let statics = self
            .statics
            .iter()
            .map(|(name, value)| format!("{name}={value}"))
            .collect::<Vec<_>>()
            .join(",");
        write!(
            f,
            "{} `{}` [{elements}] {{{statics}}}",
            self.backend.as_str(),
            self.entry
        )
    }
}

/// An entry bound to its element bindings: prepared on a device, or named,
/// without one, as the request preparing it makes.
pub struct BoundEntry<E> {
    elements: Vec<(&'static str, Element)>,
    cpu: Option<&'static native_cpu::CpuNativeKernels>,
    entry: std::marker::PhantomData<fn() -> E>,
}

impl<E> Clone for BoundEntry<E> {
    fn clone(&self) -> Self {
        Self {
            elements: self.elements.clone(),
            cpu: self.cpu,
            entry: std::marker::PhantomData,
        }
    }
}

impl<E: Entry> BoundEntry<E> {
    /// Every element parameter of the entry with the element it is bound
    /// to: with the entry and its static values, what the entry's native
    /// implementation on a device is a function of.
    pub fn elements(&self) -> &[(&'static str, Element)] {
        &self.elements
    }

    /// The element the entry's element parameter `name` is bound to.
    pub fn element(&self, name: &str) -> Option<Element> {
        self.elements
            .iter()
            .find(|(bound, _)| *bound == name)
            .map(|(_, element)| *element)
    }

    /// The bound elements of this entry's contraction/matrix weight parameters,
    /// resolved from typed contract roles rather than parameter naming.
    pub fn matrix_weights(&self) -> impl Iterator<Item = Element> + '_ {
        self.elements
            .iter()
            .filter(|(name, _)| E::MATRIX_WEIGHTS.contains(name))
            .map(|&(_, element)| element)
    }

    /// The default specialization at `statics` as `device` offers this entry.
    pub fn default_specialization(
        &self,
        device: &Device,
        statics: &NativeSpecialization,
    ) -> Result<Option<NativeSpecialization>, CheckedBundleError> {
        generated::native_default_specialization::<E>(device, statics, &self.elements)
    }

    /// The numerical validation reference specialization at `statics` as
    /// `device` offers this entry.
    pub fn reference_specialization(
        &self,
        device: &Device,
        statics: &NativeSpecialization,
    ) -> Result<Option<NativeSpecialization>, CheckedBundleError> {
        generated::native_reference_specialization::<E>(device, statics, &self.elements)
    }

    /// The entry's native implementation as `device` offers it at this
    /// entry's elements ([`generated::native_offered`]).
    pub fn offered(&self, device: &Device) -> Result<Option<OnDevice>, CheckedBundleError> {
        generated::native_offered::<E>(device, &self.elements)
    }

    /// Validate a stored choice for this entry's actual element bindings.
    pub fn specialization_valid(
        &self,
        device: &Device,
        specialization: &NativeSpecialization,
    ) -> Result<bool, CheckedBundleError> {
        generated::native_specialization_valid::<E>(device, specialization, &self.elements)
    }

    /// The identity of this entry's implementation at `statics` on `device`.
    pub fn digest(
        &self,
        device: &Device,
        statics: &NativeSpecialization,
    ) -> Result<String, TuneError> {
        generated::digest_native::<E>(device, statics, &self.elements, self.cpu)
    }

    pub fn prepare(
        &self,
        device: &Device,
        specialization: &NativeSpecialization,
    ) -> Result<NativeKernel<E>, LoadError> {
        generated::prepare_native::<E>(device, specialization, &self.elements, self.cpu)
    }

    pub fn request(
        &self,
        backend: BackendName,
        specialization: &NativeSpecialization,
    ) -> KernelRequest {
        KernelRequest::new(backend, E::NAME, &self.elements, specialization)
    }
}

thread_local! {
    static RECORDING: std::cell::RefCell<Option<Vec<KernelRequest>>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `run`, recording the request of every kernel this thread prepares
/// meanwhile. Recordings do not nest.
pub fn record_kernel_requests<R>(run: impl FnOnce() -> R) -> (R, Vec<KernelRequest>) {
    /// Ends the recording however `run` exits.
    struct Recording;
    impl Drop for Recording {
        fn drop(&mut self) {
            RECORDING.with(|recording| recording.borrow_mut().take());
        }
    }
    RECORDING.with(|recording| {
        let mut recording = recording.borrow_mut();
        assert!(recording.is_none(), "kernel request recordings do not nest");
        *recording = Some(Vec::new());
    });
    let guard = Recording;
    let result = run();
    let requests = RECORDING
        .with(|recording| recording.borrow_mut().take())
        .expect("the recording is active until its guard drops");
    drop(guard);
    (result, requests)
}

fn record(request: impl FnOnce() -> KernelRequest) {
    RECORDING.with(|recording| {
        if let Some(requests) = recording.borrow_mut().as_mut() {
            requests.push(request());
        }
    });
}

impl NativeGraphMetadata {
    pub fn new(backend: BackendName) -> Self {
        Self::new_for_device(backend, None)
    }

    /// Construct a metadata graph bound to `device`'s hardware properties when
    /// known (falling back to conservative backend floor properties when `None`).
    pub fn new_for_device(
        backend: BackendName,
        device: Option<crate::device::DeviceProperties>,
    ) -> Self {
        Self {
            backend,
            device: device.filter(|d| d.backend() == backend),
            inner: seismic_runtime::native::graph::NativeGraphMetadataDraft::new(backend),
            planning: PlanningSession::begin(),
            local_entries: std::collections::HashMap::new(),
            local_calls: std::collections::HashMap::new(),
        }
    }

    /// The backend whose native declarations the graph checks.
    pub fn backend(&self) -> BackendName {
        self.backend
    }

    /// Number of enqueued nodes whose checked entry name equals `entry`.
    pub fn entry_count(&self, entry: &str) -> usize {
        self.inner.entry_count(entry)
    }

    /// A timeline node after every node enqueued so far
    /// (`NativeGraph::timeline`).
    pub fn timeline<N: timeline::TimelineNodeKind>(&mut self, node: N) -> NativeTimelinePort<N::Role> {
        self.inner.timeline(node)
    }

    /// A conditional publication node after every node enqueued so far
    /// (`NativeGraph::publish_under`).
    pub fn publish_under(
        &mut self,
        conditions: &[(&NativePort, u64, LaunchEncoding)],
    ) -> Result<NativeTimelinePort<timeline::Parks>, NativeGraphMetadataError> {
        let conditions: Vec<_> = conditions
            .iter()
            .map(|&(port, index, encoded)| seismic_runtime::native::graph::NodeCondition {
                port: port.inner,
                index,
                encoded,
            })
            .collect();
        self.inner
            .publish_under(&conditions)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    /// A span mark after every node enqueued so far, its ordinal returned
    /// (`NativeGraph::span_mark`).
    pub fn span_mark(&mut self) -> usize {
        self.inner.span_mark()
    }

    pub fn port<D: Clone>(
        &mut self,
        element: Element,
        extents: &[D],
    ) -> Result<NativePort, NativeGraphMetadataError>
    where
        Dim: From<D>,
    {
        let extents = extents.iter().cloned().map(Dim::from).collect::<Vec<_>>();
        let values = extents.iter().map(Dim::recorded).collect::<Vec<_>>();
        let inner = self
            .inner
            .port(element.id(), &values, false, false)
            .map_err(NativeGraphMetadataError::Tensor)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    /// `NativeGraph::local`.
    pub fn local<D: Clone>(
        &mut self,
        element: Element,
        extents: &[D],
    ) -> Result<NativePort, NativeGraphMetadataError>
    where
        Dim: From<D>,
    {
        let extents = extents.iter().cloned().map(Dim::from).collect::<Vec<_>>();
        let values = extents.iter().map(Dim::recorded).collect::<Vec<_>>();
        let inner = self
            .inner
            .port(element.id(), &values, true, false)
            .map_err(NativeGraphMetadataError::Tensor)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    fn bind_checked<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
    ) -> Result<generated::NativeGraphCheckedEntry, NativeGraphMetadataError> {
        let type_id = std::any::TypeId::of::<E>();
        let owned_elements: Vec<(String, Element)> = elements
            .iter()
            .map(|(name, element)| ((*name).to_owned(), *element))
            .collect();
        let local_key = (type_id, owned_elements);
        if let Some(checked) = self.local_entries.get(&local_key) {
            return Ok(checked.clone());
        }
        let shared_key: EntryKey = (self.backend, local_key.0, local_key.1.clone());
        let entries = &self.planning.caches().checked_entries;
        if let Some(checked) = entries
            .read()
            .expect("checked entries are never poisoned")
            .get(&shared_key)
            .cloned()
        {
            self.local_entries.insert(local_key, checked.clone());
            return Ok(checked);
        }
        let checked =
            generated::NativeGraphCheckedEntry::bind_in::<E>(self.planning.caches(), self.backend, elements)
                .map_err(NativeGraphMetadataError::Bundle)?
                .map_err(NativeGraphMetadataError::Unsupported)?;
        insert_bounded(
            &mut entries.write().expect("checked entries are never poisoned"),
            MAX_CHECKED_ENTRIES,
            shared_key,
            checked.clone(),
        );
        self.local_entries.insert(local_key, checked.clone());
        Ok(checked)
    }

    fn checked_port<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        parameter: &str,
        dimensions: &[(&str, Dim)],
        local: bool,
        owned_input: bool,
    ) -> Result<NativePort, NativeGraphMetadataError> {
        let checked = self.bind_checked::<E>(elements)?;
        let metadata = checked
            .parameter(parameter, &recorded_dimensions(dimensions))
            .map_err(NativeGraphMetadataError::Unsupported)?;
        let inner = self
            .inner
            .port(metadata.element.id(), &metadata.extents, local, owned_input)
            .map_err(NativeGraphMetadataError::Tensor)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    pub fn input_for<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        parameter: &str,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
    ) -> Result<NativePort, NativeGraphMetadataError> {
        self.checked_port::<E>(elements, parameter, &dims(dimensions), true, true)
    }

    pub fn local_for<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        parameter: &str,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
    ) -> Result<NativePort, NativeGraphMetadataError> {
        self.checked_port::<E>(elements, parameter, &dims(dimensions), true, false)
    }

    /// An external port from a checked parameter (`NativeGraph::port_for`).
    pub fn port_for<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        parameter: &str,
        dimensions: &[(&str, impl Clone + Into<Dim>)],
    ) -> Result<NativePort, NativeGraphMetadataError> {
        self.checked_port::<E>(elements, parameter, &dims(dimensions), false, false)
    }

    pub fn prewrite(&mut self, port: &NativePort) -> Result<(), NativeGraphMetadataError> {
        self.inner
            .prewrite(port.inner)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    pub fn enqueue<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        dimensions: &[(&str, impl Clone + Into<Dim>)],
        args: E::WorkflowArgs<'_>,
    ) -> Result<E::WorkflowResults, NativeGraphMetadataError> {
        self.enqueue_node::<E>(elements, &dims(dimensions), args, None)
    }

    /// [`Self::enqueue`] under a condition (`NativeGraph::enqueue_under`):
    /// planning holds the node as any other, its condition kept for the
    /// proof that results may share storage ([`Self::share`]).
    pub fn enqueue_under<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        dimensions: &[(&str, impl Clone + Into<Dim>)],
        args: E::WorkflowArgs<'_>,
        port: &NativePort,
        index: u64,
        encoded: LaunchEncoding,
    ) -> Result<E::WorkflowResults, NativeGraphMetadataError> {
        let condition = seismic_runtime::native::graph::NodeCondition {
            port: port.inner,
            index,
            encoded,
        };
        self.enqueue_node::<E>(elements, &dims(dimensions), args, Some(condition))
    }

    /// `NativeGraph::share`.
    pub fn share(
        &mut self,
        other: &WorkflowTensor,
        primary: &WorkflowTensor,
    ) -> Result<(), NativeGraphMetadataError> {
        self.inner
            .share(other.inner, primary.inner)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    fn enqueue_node<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        dimensions: &[(&str, Dim)],
        args: E::WorkflowArgs<'_>,
        condition: Option<seismic_runtime::native::graph::NodeCondition>,
    ) -> Result<E::WorkflowResults, NativeGraphMetadataError> {
        let node = self.checked_node::<E>(elements, &recorded_dimensions(dimensions))?;
        let encoded = E::encode_workflow(args);
        let (parameters, results, scratch, sealed) = (
            node.parameters.clone(),
            node.results.clone(),
            node.scratch.clone(),
            node.checked.sealed_node().clone(),
        );
        let activation = elements
            .iter()
            .find(|(name, _)| *name == seismic_runtime::native::OPERAND_ACTIVATION)
            .map(|(_, element)| element.id());
        let pending = match condition {
            Some(condition) => self.inner.enqueue_under(
                E::NAME,
                encoded,
                parameters,
                results,
                scratch,
                activation,
                sealed,
                node.active_launches,
                condition,
            ),
            None => self.inner.enqueue(
                E::NAME,
                encoded,
                parameters,
                results,
                scratch,
                activation,
                sealed,
                node.active_launches,
            ),
        }
        .map_err(NativeGraphMetadataError::Call)?;
        Ok(E::decode_workflow(pending))
    }

    /// What a call of `E` at `dimensions` checks to: its shapes, its domain
    /// (a call at statics outside it is refused) and its scratch.
    fn checked_node<E: Entry>(
        &mut self,
        elements: &[(&str, Element)],
        dimensions: &[(&str, u64)],
    ) -> Result<Arc<CheckedNode>, NativeGraphMetadataError> {
        let checked = self.bind_checked::<E>(elements)?;
        let device = self.device.filter(|d| d.backend() == self.backend);
        let key = CallKey {
            contract: checked.identity(),
            implementation: std::ptr::from_ref(checked.implementation()) as usize,
            entry: E::NAME,
            backend: self.backend,
            device,
            dimensions: owned_dimensions(dimensions),
        };
        if let Some(call) = self.local_calls.get(&key) {
            return call.clone();
        }
        let call = checked_call(self.planning.caches(), &checked, key.clone(), dimensions);
        self.local_calls.insert(key, call.clone());
        call
    }

    pub fn export(&mut self, result: &WorkflowTensor) -> Result<(), NativeGraphMetadataError> {
        self.inner
            .export(result.inner)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    /// `NativeGraph::store`.
    pub fn store(
        &mut self,
        result: &WorkflowTensor,
        port: &NativePort,
    ) -> Result<(), NativeGraphMetadataError> {
        self.inner
            .store(result.inner, port.inner)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    /// `NativeGraph::store_slice`.
    pub fn store_slice(
        &mut self,
        result: &WorkflowTensor,
        port: &NativePort,
        leading_offset: u64,
    ) -> Result<(), NativeGraphMetadataError> {
        self.inner
            .store_slice(result.inner, port.inner, leading_offset)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    /// `NativeGraph::operand_carry`: its ports are this graph's, of extents
    /// over the recording's facts where `rows` or `width` are.
    pub fn operand_carry<D: Clone>(
        &mut self,
        rows: D,
        width: D,
        activation: Element,
    ) -> Result<OperandCarry, NativeGraphMetadataError>
    where
        Dim: From<D>,
    {
        self.operand_carry_over(Dim::from(rows), Dim::from(width), activation)
    }

    /// [`Self::operand_carry`] over `Dim`s: outside the generic body, whose
    /// `Dim: From<D>` would bind every other conversion here to `D`.
    fn operand_carry_over(
        &mut self,
        rows: Dim,
        width: Dim,
        activation: Element,
    ) -> Result<OperandCarry, NativeGraphMetadataError> {
        let shape = [rows.recorded(), width.recorded()];
        let [(rows_repr, rows_extents), (quantized_repr, quantized_extents)] =
            seismic_runtime::native::graph::operand_carry_ports(self.backend, rows, width);
        Ok(OperandCarry {
            rows: self.port(Element(rows_repr), &rows_extents)?,
            quantized: self.port(Element(quantized_repr), &quantized_extents)?,
            activation,
            backend: self.backend,
            shape,
        })
    }

    /// `NativeGraph::carry_out`, in no form: what the graph reserves for a
    /// carry is the same in each ([`OperandForms`]).
    pub fn carry_out(&mut self, result: &WorkflowTensor, carry: &OperandCarry) -> Result<(), NativeGraphMetadataError> {
        self.inner
            .carry_out(result.inner, &carry.inner())
            .map_err(NativeGraphMetadataError::Workflow)
    }

    /// `NativeGraph::carry_in`, in no form.
    pub fn carry_in(
        &mut self,
        hidden: &NativePort,
        carry: &OperandCarry,
        norm: &NativePort,
        epsilon: f32,
    ) -> Result<(), NativeGraphMetadataError> {
        self.inner
            .carry_in(hidden.inner, &carry.inner(), norm.inner, epsilon)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    /// The host heap of the plan this exact topology seals to, from the
    /// lengths its entries' schemas and declarations fix.
    pub fn plan_heap(&self) -> HostHeap {
        self.inner.plan_heap()
    }

    /// The host heap of the shared static topology for this exact graph
    /// (`NativeGraphPlan::topology_heap`).
    pub fn topology_heap(&self) -> HostHeap {
        self.inner.topology_heap()
    }

    pub fn seal(self) -> Result<NativeGraphStorageBytes, NativeGraphMetadataError> {
        self.inner
            .seal()
            .map_err(NativeGraphMetadataError::Workflow)
    }

    pub fn seal_with_layout(
        self,
        layout: &NativeGraphLayout,
    ) -> Result<NativeGraphStorageBytes, NativeGraphMetadataError> {
        if self.device != layout.device {
            return Err(NativeGraphMetadataError::Workflow(
                WorkflowError::NativeGraphLayoutMismatch(
                    seismic_runtime::api::LayoutMismatch::Topology,
                ),
            ));
        }
        self.inner
            .seal_with_layout(&layout.inner)
            .map_err(NativeGraphMetadataError::Workflow)
    }

    /// Certify a single [`NativeGraphLayout`] as the element-wise maximum of
    /// buffer capacities and active launch counts across a non-empty sequence
    /// of concrete exact-shape drafts sharing one topology and device
    /// properties.
    pub fn certify_group(
        drafts: impl IntoIterator<Item = NativeGraphMetadata>,
    ) -> Result<NativeGraphLayout, NativeGraphMetadataError> {
        let mut device: Option<Option<crate::device::DeviceProperties>> = None;
        let mut inner_drafts = Vec::new();
        for draft in drafts {
            match device {
                None => device = Some(draft.device),
                Some(expected) if expected != draft.device => {
                    return Err(NativeGraphMetadataError::Workflow(
                        WorkflowError::NativeGraphLayoutMismatch(
                            seismic_runtime::api::LayoutMismatch::Topology,
                        ),
                    ));
                }
                Some(_) => {}
            }
            inner_drafts.push(draft.inner);
        }
        seismic_runtime::native::graph::ValidatedMetadataDraft::certify_group(inner_drafts)
            .map(|inner| NativeGraphLayout {
                device: device.flatten(),
                inner: Arc::new(inner),
            })
            .map_err(NativeGraphMetadataError::Workflow)
    }
}


/// Each scratch buffer's bound at `dimension`
/// ([`NativeImplementation::scratch_bound`]), the declaration's admitted
/// configurations cached for the active [`PlanningSession`] wave for each
/// value of its statics ([`NativeImplementation::scratch_configurations`]):
/// every point at statics already walked is each configuration's charges,
/// arithmetic.
fn scratch_bound(
    caches: &PlanningCaches,
    implementation_key: usize,
    device: Option<crate::device::DeviceProperties>,
    bound: &seismic_lang::checked::OnDevice,
    dimension: &impl Fn(&str) -> Option<u64>,
) -> Result<Vec<u64>, String> {
    let statics = bound
        .statics
        .iter()
        .map(|name| dimension(name).ok_or_else(|| NativeSpecializationError::MissingStatic(name.clone()).to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let key = (implementation_key, device, statics);
    let walked = &caches.scratch_walked;
    let known = walked.read().expect("walked configurations are never poisoned").get(&key).cloned();
    let configurations = match known {
        Some(configurations) => configurations,
        None => {
            let statics = bound
                .statics
                .iter()
                .zip(&key.2)
                .fold(NativeSpecialization::new(), |statics, (name, &value)| statics.with_static(name.clone(), value));
            let configurations =
                Arc::new(bound.scratch_configurations(&statics).map_err(|error| error.to_string())?);
            insert_bounded(
                &mut walked.write().expect("walked configurations are never poisoned"),
                MAX_WALKED_CONFIGS,
                key,
                Arc::clone(&configurations),
            );
            configurations
        }
    };
    bound
        .scratch_bound_over(&configurations, dimension)
        .map_err(|error| error.to_string())
}

/// Active-launch bitmasks per admitted launch-guard configuration at `dimension`
/// ([`OnDevice::launch_masks_over`]), with the declaration's
/// admitted configurations cached for the active [`PlanningSession`] wave for
/// Cached admitted launch configurations at the call's statics
/// (`OnDevice::launch_configurations`).
fn launch_configurations_bound(
    caches: &PlanningCaches,
    implementation_key: usize,
    device: Option<crate::device::DeviceProperties>,
    bound: &seismic_lang::checked::OnDevice,
    dimension: &impl Fn(&str) -> Option<u64>,
) -> Result<Arc<Vec<NativeSpecialization>>, String> {
    let statics = bound
        .statics
        .iter()
        .map(|name| dimension(name).ok_or_else(|| NativeSpecializationError::MissingStatic(name.clone()).to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let key = (implementation_key, device, statics);
    let walked = &caches.launch_walked;
    if let Some(configurations) = walked
        .read()
        .expect("walked launch configurations are never poisoned")
        .get(&key)
        .cloned()
    {
        return Ok(configurations);
    }
    let statics = bound
        .statics
        .iter()
        .zip(&key.2)
        .fold(NativeSpecialization::new(), |statics, (name, &value)| statics.with_static(name.clone(), value));
    let configurations =
        Arc::new(bound.launch_configurations(&statics).map_err(|error| error.to_string())?);
    insert_bounded(
        &mut walked
            .write()
            .expect("walked launch configurations are never poisoned"),
        MAX_WALKED_CONFIGS,
        key,
        Arc::clone(&configurations),
    );
    Ok(configurations)
}

/// Active-launch bitmasks across all admissible launch-guard configurations.
fn launch_masks_bound(
    caches: &PlanningCaches,
    implementation_key: usize,
    device: Option<crate::device::DeviceProperties>,
    bound: &seismic_lang::checked::OnDevice,
    dimension: &impl Fn(&str) -> Option<u64>,
) -> Result<Vec<u64>, String> {
    let configurations = launch_configurations_bound(caches, implementation_key, device, bound, dimension)?;
    bound
        .launch_masks_over(&configurations, dimension)
        .map_err(|error| error.to_string())
}

/// Repeat-expanded active launch counts across all admissible configurations.
fn launch_counts_bound(
    caches: &PlanningCaches,
    implementation_key: usize,
    device: Option<crate::device::DeviceProperties>,
    bound: &seismic_lang::checked::OnDevice,
    dimension: &impl Fn(&str) -> Option<u64>,
) -> Result<Vec<u64>, String> {
    let configurations = launch_configurations_bound(caches, implementation_key, device, bound, dimension)?;
    bound
        .launch_counts_over(&configurations, dimension)
        .map_err(|error| error.to_string())
}

/// What a call of `checked` (entry `entry` on `backend`) at `dimensions`
/// checks to: its shapes, its domain (a call at statics outside it is
/// refused) and its scratch at those dimensions.
fn check_node(
    caches: &PlanningCaches,
    checked: generated::NativeGraphCheckedEntry,
    entry: &'static str,
    backend: BackendName,
    device: Option<crate::device::DeviceProperties>,
    dimensions: &[(&str, u64)],
) -> Result<CheckedNode, NativeGraphMetadataError> {
    let (parameters, results) = checked
        .shapes(dimensions)
        .map_err(NativeGraphMetadataError::Unsupported)?;
    let implementation = checked.implementation();
    let implementation_key = std::ptr::from_ref(implementation) as usize;
    let bound = match device.filter(|d| d.backend() == backend) {
        Some(props) => implementation.at_device(&props),
        None => implementation.at_device(&crate::device::BackendFloor(backend)),
    };
    // A graph can only call an entry at statics its implementation
    // admits, so every checked call can be prepared.
    let mut statics = NativeSpecialization::new();
    for name in &bound.statics {
        let value = dimensions
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, value)| *value)
            .ok_or_else(|| {
                NativeGraphMetadataError::Unsupported(format!(
                    "`{}` declares `{name}` static, but the call supplies no value",
                    entry
                ))
            })?;
        statics = statics.with_static(name.clone(), value);
    }
    match bound.admits(&statics) {
        Ok(()) => {}
        Err(NativeSpecializationError::Inadmissible) => {
            return Err(NativeGraphMetadataError::Inadmissible(
                KernelDomainViolation {
                    entry,
                    backend,
                    elements: checked.elements().to_vec(),
                    statics: statics
                        .statics()
                        .iter()
                        .map(|(name, value)| (name.clone(), *value))
                        .collect(),
                },
            ));
        }
        Err(error) => {
            return Err(NativeGraphMetadataError::Unsupported(format!(
                "`{}`: {error}",
                entry
            )));
        }
    }
    let dim_lookup = |name: &str| {
        dimensions
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map(|(_, value)| *value)
    };
    let scratch = scratch_bound(caches, implementation_key, device, &bound, &dim_lookup)
        .map_err(|reason| {
            NativeGraphMetadataError::Unsupported(format!(
                "`{}` scratch bound at {dimensions:?}: {reason}",
                entry
            ))
        })?
        .into_iter()
        .zip(&bound.scratch)
        .map(|(bytes, buffer)| seismic_runtime::native::ScratchNeed::of(buffer, bytes))
        .collect();
    let active_launches = if backend == BackendName::Cuda {
        let masks = launch_masks_bound(caches, implementation_key, device, &bound, &dim_lookup)
            .map_err(|reason| {
                NativeGraphMetadataError::Unsupported(format!(
                    "`{}` launch masks at {dimensions:?}: {reason}",
                    entry
                ))
            })?;
        // Union of active launch bits across every admissible specialization:
        // matches `NativeGraphFamily::with_launches` bitwise-OR layout form.
        Some(seismic_runtime::native::graph::NodeLaunches::Mask(
            masks.into_iter().fold(0u64, |acc, m| acc | m),
        ))
    } else if bound.repeat.is_some() {
        let counts = launch_counts_bound(caches, implementation_key, device, &bound, &dim_lookup)
            .map_err(|reason| {
                NativeGraphMetadataError::Unsupported(format!(
                    "`{}` launch counts at {dimensions:?}: {reason}",
                    entry
                ))
            })?;
        // Maximum repeat-expanded active launch count across every admissible
        // specialization: matches `SizingDraft` and `NativeGraphDraft::seal`.
        counts
            .into_iter()
            .max()
            .filter(|&count| count > 0)
            .map(seismic_runtime::native::graph::NodeLaunches::Count)
    } else {
        None
    };
    Ok(CheckedNode {
        parameters: parameters
            .into_iter()
            .map(|parameter| {
                parameter.map(|metadata| (metadata.element.id(), metadata.extents))
            })
            .collect(),
        results: results
            .into_iter()
            .map(|result| result.map(|metadata| (metadata.element.id(), metadata.extents)))
            .collect(),
        scratch,
        active_launches,
        checked,
    })
}

#[derive(Clone)]
pub struct NativePort {
    inner: seismic_runtime::native::graph::NativePort,
    tensor: WorkflowTensor,
}

impl NativePort {
    /// Construct a [`NativePort`] for direct graph sizing.
    pub fn from_raw(workflow: u64, result: u32) -> Self {
        let inner = seismic_runtime::native::graph::make_native_port(workflow, result);
        Self {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        }
    }
    /// Port ordinal within its graph.
    pub fn ordinal(&self) -> u32 {
        self.inner.reference().result
    }
    pub fn tensor(&self) -> &WorkflowTensor {
        &self.tensor
    }
    pub fn tensor_mut(&mut self) -> &mut WorkflowTensor {
        &mut self.tensor
    }
}

impl seismic_runtime::native::graph::CarryExtent for Dim {
    fn ceil_div_mul(&self, divisor: u64, factor: u64) -> Self {
        self.ceil_div(divisor) * factor
    }
}

pub use seismic_runtime::native::graph::{cuda_recorded_census, OperandForms};

/// An operand carried from one graph to the next
/// ([`NativeGraph::operand_carry`]): a graph's producer of a tensor writes
/// its operand, normed for the next graph's consumers, into the tensors a run
/// binds to these ports ([`NativeGraph::carry_out`]), and the next graph's
/// consumers read it from the tensors bound to its own carry's ports in
/// place of forming it ([`NativeGraph::carry_in`]). A run binds the same
/// tensors ([`Self::allocate`]) to the producer's ports and then to the
/// consumer's. Its ports are the same in every form the operand takes
/// ([`OperandForms`]), which only a graph of kernels names, at each end.
#[derive(Clone, Debug)]
pub struct OperandCarry {
    /// F32 `[ROWS, WIDTH]`: the formed rows.
    pub rows: NativePort,
    /// U32 words `[q_rows, ceil(WIDTH / 256) * Q8_BYTES / 4]`: the rows' Q8
    /// blocks, where `q_rows` is `ROWS` rounded up to the backend's Q8 row
    /// tile (`operand_carry_row_tile`).
    pub quantized: NativePort,
    /// The activation element both ends bind, which the rows are rounded to.
    pub activation: Element,
    /// The backend whose carry port layout this carry was declared for.
    backend: BackendName,
    /// Its rows and width, which its tensors take.
    shape: [u64; 2],
}

impl std::fmt::Debug for NativePort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl OperandCarry {
    /// Construct an [`OperandCarry`] from already-declared ports (for direct graph sizing).
    pub fn from_ports(
        rows: NativePort,
        quantized: NativePort,
        activation: Element,
        backend: BackendName,
        shape: [u64; 2],
    ) -> Self {
        Self {
            rows,
            quantized,
            activation,
            backend,
            shape,
        }
    }

    /// Tensors to bind to its ports, one run's carry: its rows, then its Q8
    /// blocks.
    pub fn allocate(&self, charges: &Charges) -> Result<[Tensor; 2], TensorError> {
        let [(rows, rows_extents), (quantized, quantized_extents)] =
            seismic_runtime::native::graph::operand_carry_ports(self.backend, self.shape[0], self.shape[1]);
        Ok([
            Tensor::zeros(charges, Element(rows), &rows_extents)?,
            Tensor::zeros(charges, Element(quantized), &quantized_extents)?,
        ])
    }

    /// It as the graph records it.
    fn inner(&self) -> seismic_runtime::native::graph::OperandCarry {
        seismic_runtime::native::graph::OperandCarry {
            rows: self.rows.inner,
            quantized: self.quantized.inner,
            activation: self.activation.id(),
        }
    }
}

impl NativeGraph {
    /// A timeline node after every node enqueued so far: a host gate the
    /// device waits at, or a signal the host waits for (`Timeline`). Each
    /// run binds it (`NativeGraphBindings::set_timeline`; a park,
    /// `set_park` or `set_answered`).
    pub fn timeline<N: timeline::TimelineNodeKind>(&mut self, node: N) -> NativeTimelinePort<N::Role> {
        self.inner.timeline(node)
    }

    /// A publication node (`timeline::Publish`) after every node enqueued so
    /// far, gated on the conjunction of `conditions` rather than the
    /// immediately preceding node's encoding.
    pub fn publish_under(
        &mut self,
        conditions: &[(&NativePort, u64, LaunchEncoding)],
    ) -> Result<NativeTimelinePort<timeline::Parks>, WorkflowError> {
        let conditions: Vec<_> = conditions
            .iter()
            .map(|&(port, index, encoded)| seismic_runtime::native::graph::NodeCondition {
                port: port.inner,
                index,
                encoded,
            })
            .collect();
        self.inner.publish_under(&conditions)
    }

    /// A span mark after every node enqueued so far, its ordinal returned: a
    /// boundary of the plan's calls where a sampled run
    /// ([`ReadyNativeGraphRun::queue_sampled`]) stamps the device's time, so
    /// the device time between two marks is the calls' between them. It
    /// divides no graph. Every plan of one layout marks alike.
    pub fn span_mark(&mut self) -> usize {
        self.inner.span_mark()
    }

    /// Declare an external tensor descriptor from model metadata. Sealing
    /// checks each use against its generated Seismic entry contract.
    pub fn port(&mut self, element: Element, extents: &[u64]) -> Result<NativePort, TensorError> {
        let inner = self.inner.port(element.id(), extents)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    /// Declare a graph-local workspace tensor descriptor writable by
    /// [`Self::store_slice`].
    pub fn local(&mut self, element: Element, extents: &[u64]) -> Result<NativePort, TensorError> {
        let inner = self.inner.local(element.id(), extents)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    /// Declare graph-owned mutable storage using a checked tensor parameter.
    /// The entry contract derives its representation and extents from the
    /// supplied dimension values; callers provide no independent shape.
    pub fn local_for<E: Entry>(
        &mut self,
        kernel: &NativeKernel<E>,
        parameter: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativePort, CallError> {
        let inner = self.inner.local_for(&kernel.inner, parameter, dimensions)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    /// Declare a Seismic-owned host upload tensor from a checked input
    /// parameter. Its storage remains live from upload through its last use.
    pub fn input_for<E: Entry>(
        &mut self,
        kernel: &NativeKernel<E>,
        parameter: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativePort, CallError> {
        let inner = self.inner.input_for(&kernel.inner, parameter, dimensions)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    /// Declare an external tensor from a checked parameter: each run binds
    /// it, in the layout the entry contract derives from the dimension
    /// values.
    pub fn port_for<E: Entry>(
        &mut self,
        kernel: &NativeKernel<E>,
        parameter: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativePort, CallError> {
        let inner = self.inner.port_for(&kernel.inner, parameter, dimensions)?;
        Ok(NativePort {
            tensor: WorkflowTensor {
                inner: inner.reference(),
            },
            inner,
        })
    }

    /// Mark a checked local as filled before graph execution. Seismic keeps
    /// its storage live from the start, including across earlier nodes.
    pub fn prewrite(&mut self, port: &NativePort) -> Result<(), WorkflowError> {
        self.inner.prewrite(port.inner)
    }

    pub fn enqueue<E: Entry>(
        &mut self,
        kernel: &NativeKernel<E>,
        args: E::WorkflowArgs<'_>,
    ) -> Result<E::WorkflowResults, WorkflowError> {
        let pending = self
            .inner
            .enqueue(&kernel.inner, E::encode_workflow(args))?;
        Ok(E::decode_workflow(pending))
    }

    /// [`Self::enqueue`] under a condition on word `index` of the i32 tensor
    /// each run binds to external port `port`: the node's launches are
    /// encoded only while the word is nonzero (`LaunchEncoding::WhileSet`)
    /// or zero (`WhileClear`), as the host reads it when the run is queued,
    /// and a park before it waits only where they are.
    pub fn enqueue_under<E: Entry>(
        &mut self,
        kernel: &NativeKernel<E>,
        args: E::WorkflowArgs<'_>,
        port: &NativePort,
        index: u64,
        encoded: LaunchEncoding,
    ) -> Result<E::WorkflowResults, WorkflowError> {
        let condition = seismic_runtime::native::graph::NodeCondition {
            port: port.inner,
            index,
            encoded,
        };
        let pending =
            self.inner
                .enqueue_under(&kernel.inner, E::encode_workflow(args), condition)?;
        Ok(E::decode_workflow(pending))
    }

    /// Keep a result beyond the graph run. Exported tensors receive separate
    /// storage so releasing a scratch slot does not reclaim a retained output.
    pub fn export(&mut self, result: &WorkflowTensor) -> Result<(), WorkflowError> {
        self.inner.export(result.inner)
    }

    /// Place node result `other` where node result `primary` lies, one
    /// storage for both: their nodes' conditions are on one word, under
    /// opposite encodings (`enqueue_under`), so each run has exactly one
    /// writer, and every reader reads `primary`. Sealing proves it.
    pub fn share(
        &mut self,
        other: &WorkflowTensor,
        primary: &WorkflowTensor,
    ) -> Result<(), WorkflowError> {
        self.inner.share(other.inner, primary.inner)
    }

    /// Write the node result `result` into the tensor each run binds to the
    /// external port `port`, which describes exactly that result, instead of
    /// into graph storage.
    pub fn store(
        &mut self,
        result: &WorkflowTensor,
        port: &NativePort,
    ) -> Result<(), WorkflowError> {
        self.inner.store(result.inner, port.inner)
    }

    /// Write the node result `result` directly into a leading-axis slice of
    /// `port` (external or graph-local workspace port) starting at
    /// `leading_offset` rows, zero-copy.
    pub fn store_slice(
        &mut self,
        result: &WorkflowTensor,
        port: &NativePort,
        leading_offset: u64,
    ) -> Result<(), WorkflowError> {
        self.inner
            .store_slice(result.inner, port.inner, leading_offset)
    }

    /// Declare an operand carry of `rows` rows of `width` values, rounded
    /// to `activation`: two external ports each run binds
    /// ([`OperandCarry`]).
    pub fn operand_carry(
        &mut self,
        rows: u64,
        width: u64,
        activation: Element,
    ) -> Result<OperandCarry, TensorError> {
        let backend = self.inner.backend();
        let inner = self.inner.operand_carry(rows, width, activation.id())?;
        let port = |inner: seismic_runtime::native::graph::NativePort| NativePort {
            tensor: WorkflowTensor { inner: inner.reference() },
            inner,
        };
        Ok(OperandCarry {
            rows: port(inner.rows),
            quantized: port(inner.quantized),
            activation,
            backend,
            shape: [rows, width],
        })
    }

    /// The producer of `result` emits its normed operand into `carry`'s
    /// ports in `forms`, those the carry's readers in the next graph take.
    /// Sealing refuses a producer that emits no normed operand of it in
    /// both forms, or one of another activation element.
    pub fn carry_out(
        &mut self,
        result: &WorkflowTensor,
        carry: &OperandCarry,
        forms: OperandForms,
    ) -> Result<(), WorkflowError> {
        self.inner.carry_out(result.inner, &carry.inner(), forms)
    }

    /// Consumers of the tensor bound to `hidden` whose operand is normed by
    /// the tensor bound to `norm` under `epsilon` read it from `carry`,
    /// which holds it in `forms`, the launch forming it left out. Sealing
    /// refuses a carry no consumer reads, and a consumer whose forms at its
    /// call are not `forms` or whose activation element is not the carry's.
    pub fn carry_in(
        &mut self,
        hidden: &NativePort,
        carry: &OperandCarry,
        forms: OperandForms,
        norm: &NativePort,
        epsilon: f32,
    ) -> Result<(), WorkflowError> {
        self.inner.carry_in(hidden.inner, &carry.inner(), forms, norm.inner, epsilon)
    }

    pub fn seal(self) -> Result<NativeGraphPlan, CallError> {
        self.inner.seal().map(|inner| NativeGraphPlan {
            inner: Arc::new(inner),
        })
    }

    /// Seal per-use work whose shapes no load can enumerate ahead (rows a
    /// request brings): no slot of it instantiates a graph, so one may be
    /// made with work in flight (`seismic_runtime`'s `seal_launched`).
    pub fn seal_launched(self) -> Result<NativeGraphPlan, CallError> {
        self.inner.seal_launched().map(|inner| NativeGraphPlan {
            inner: Arc::new(inner),
        })
    }
}

#[derive(Clone)]
pub struct NativeGraphPlan {
    inner: Arc<seismic_runtime::native::graph::NativeGraphPlan>,
}

impl NativeGraphPlan {
    /// The host heap this sealed plan holds, at its vectors' capacities.
    pub fn host_heap(&self) -> HostHeap {
        self.inner.host_heap()
    }

    /// Whether `self` and `other` share the same immutable sealed topology
    /// allocation (true for every plan sealed from one [`NativeGraphLayout`]).
    pub fn shares_topology(&self, other: &Self) -> bool {
        self.inner.shares_topology(&other.inner)
    }

    /// The host heap of the shared immutable sealed topology referenced by
    /// this plan (held once per [`NativeGraphLayout`], or once per standalone
    /// plan).
    pub fn topology_heap(&self) -> HostHeap {
        self.inner.topology_heap()
    }

    /// Address identity of the shared sealed topology allocation, equal across
    /// every plan that shares it (`Self::shares_topology`).
    pub fn topology_identity(&self) -> usize {
        self.inner.topology_identity()
    }
    /// The bytes of `host_heap`.
    pub fn host_bytes(&self) -> u64 {
        self.inner.host_bytes()
    }
    pub fn workspace_bytes(&self) -> u64 {
        self.inner.workspace_bytes()
    }
    /// The bytes of a slot's own sync region a run of the plan uses.
    pub fn sync_bytes(&self) -> u64 {
        self.inner.sync_bytes()
    }
    pub fn output_bytes(&self) -> u64 {
        self.inner.output_bytes()
    }
    pub fn slot_storage_bytes(&self) -> u64 {
        self.inner.slot_storage_bytes()
    }
    /// Bytes of one submission's host-written inputs.
    pub fn upload_bytes(&self) -> u64 {
        self.inner.upload_bytes()
    }
    /// What recording one of its runs takes: its graphs, which every run of
    /// it replays.
    pub fn recorded(&self) -> GraphCensus {
        self.inner.recorded()
    }
    /// What its runs' graphs cost serving so far: graphs recorded and
    /// replays that updated them ([`Device::graph_replays`]).
    pub fn graph_replays(&self) -> GraphReplays {
        self.inner.graph_replays()
    }
    /// Whether any port of this plan keeps a prewritten value in workspace
    /// across runs (forbidding shared [`NativeExecutionArena`] placement).
    pub fn has_prewritten_ports(&self) -> bool {
        self.inner.has_prewritten_ports()
    }
    /// A slot of the plan, its storage allocated through `charges`.
    pub fn new_slot(&self, charges: &Charges) -> Result<NativeGraphSlot, TensorError> {
        self.inner.new_slot(charges.inner()).map(|inner| NativeGraphSlot { inner })
    }
    /// A slot of the plan whose workspace is the shared `arena`, with its own
    /// sync and upload regions allocated through `charges`.
    pub fn new_slot_in(
        &self,
        charges: &Charges,
        arena: &NativeExecutionArena,
    ) -> Result<NativeGraphSlot, WorkflowError> {
        self.inner
            .new_slot_in(charges.inner(), &arena.inner)
            .map(|inner| NativeGraphSlot { inner })
    }
    /// Runs of the plan with `bindings`, on a slot of their own allocated
    /// through `charges`, as [`measure`] times them, each pass one run
    /// timed as `timing` says. A plan with timeline nodes is refused.
    pub fn point(
        &self,
        charges: &Charges,
        bindings: NativeGraphBindings,
        timing: GraphTiming,
    ) -> Result<GraphPoint, CallError> {
        self.inner.point(charges.inner(), bindings.inner, timing)
    }
    /// A run's outputs, allocated through `charges`.
    pub fn new_outputs(&self, charges: &Charges) -> Result<NativeGraphOutputs, TensorError> {
        self.inner
            .new_outputs(charges.inner())
            .map(|inner| NativeGraphOutputs { inner })
    }
    /// A run's outputs backed by the shared `arena` (exact counterpart of
    /// [`Self::new_slot_in`]).
    pub fn new_outputs_in(
        &self,
        arena: &NativeExecutionArena,
    ) -> Result<NativeGraphOutputs, WorkflowError> {
        self.inner
            .new_outputs_in(&arena.inner)
            .map(|inner| NativeGraphOutputs { inner })
    }
    pub fn bindings(&self) -> NativeGraphBindings {
        NativeGraphBindings {
            inner: self.inner.bindings(),
        }
    }
    /// Bind the ports that stay fixed across runs, each through
    /// [`NativeGraphBindings::set`]: a fixed record port's records formed
    /// through `charges`.
    pub fn bind_static(
        &self,
        charges: &Charges,
        fixed: &[(&NativePort, &Tensor)],
    ) -> Result<BoundNativeGraphPlan, CallError> {
        let fixed = fixed
            .iter()
            .map(|(port, tensor)| (port.inner, tensor.inner.clone()))
            .collect::<Vec<_>>();
        self.inner
            .bind_static(charges.inner(), &fixed)
            .map(|inner| BoundNativeGraphPlan { inner })
    }
}

pub struct NativeGraphOutputReclaim {
    inner: seismic_runtime::native::graph::NativeGraphOutputReclaim,
}

impl NativeGraphOutputReclaim {
    pub fn take(&self) -> Option<Result<NativeGraphFamilyOutputSlot, WorkflowError>> {
        self.inner
            .take()
            .map(|result| result.map(|inner| NativeGraphFamilyOutputSlot { inner }))
    }
}

pub struct NativeGraphFamilyOutputSlot {
    inner: seismic_runtime::native::graph::NativeGraphFamilyOutputSlot,
}

impl NativeGraphFamilyOutputSlot {
    /// Release the slot's storage: the bytes the device is no longer
    /// charged, those of each allocation the slot alone held; one another
    /// holder shares stays charged until it releases it.
    pub fn release(self) -> u64 {
        self.inner.release()
    }

    pub fn activate(self, plan: &NativeGraphPlan) -> Result<NativeGraphOutputs, WorkflowError> {
        self.inner
            .activate(&plan.inner)
            .map(|inner| NativeGraphOutputs { inner })
    }

    pub fn activate_reclaimable(
        self,
        plan: &NativeGraphPlan,
    ) -> Result<(NativeGraphOutputs, NativeGraphOutputReclaim), (Self, WorkflowError)> {
        self.inner
            .activate_reclaimable(&plan.inner)
            .map(|(outputs, reclaim)| {
                (
                    NativeGraphOutputs { inner: outputs },
                    NativeGraphOutputReclaim { inner: reclaim },
                )
            })
            .map_err(|(slot, error)| (Self { inner: slot }, error))
    }
}

pub struct BoundNativeGraphPlan {
    inner: seismic_runtime::native::graph::BoundNativeGraphPlan,
}

impl BoundNativeGraphPlan {
    pub fn bindings(&self) -> NativeGraphBindings {
        NativeGraphBindings {
            inner: self.inner.bindings(),
        }
    }

    /// Create a fresh `NativeGraphBindings` for `plan`, pre-populated with
    /// this binding's statically bound ports. `plan` must share the same
    /// topology as the plan this binding was created for.
    pub fn bindings_for(&self, plan: &NativeGraphPlan) -> NativeGraphBindings {
        NativeGraphBindings {
            inner: self.inner.bindings_for(&plan.inner),
        }
    }

    /// Verify that this static binding can be reused for `plan` via
    /// [`Self::bindings_for`].
    pub fn check_compatible(&self, plan: &NativeGraphPlan) -> Result<(), CallError> {
        self.inner.check_compatible(&plan.inner)
    }

    /// The host heap this binding holds, at its vectors' capacities.
    pub fn host_heap(&self) -> HostHeap {
        self.inner.host_heap()
    }
}

#[derive(Clone)]
pub struct NativeGraphFamily {
    inner: Arc<seismic_runtime::native::graph::NativeGraphFamily>,
}

impl NativeGraphFamily {
    /// A family of `plans` whose launch is one run of one of them, the
    /// first `decodes` those a decode step may make, kept live for each
    /// launch in flight.
    pub fn new(plans: &[NativeGraphPlan], decodes: usize) -> Result<Self, WorkflowError> {
        let plans = plans.iter().map(|plan| plan.inner.clone()).collect::<Vec<_>>();
        seismic_runtime::native::graph::NativeGraphFamily::new(&plans, decodes)
            .map(|inner| Self { inner: Arc::new(inner) })
    }
    /// A family of `plans` whose launches each make the runs of one of
    /// `launches`, a plan once for each of its runs, the first `decodes`
    /// those a decode step may make, kept live for each launch in flight:
    /// its plans of one layout
    /// share one graph, recorded as a run
    /// first needs it, within what its live slots hold ([`Self::graphs`]).
    /// A chain of `k + 2` launches in one submission further runs
    /// `chains[k]`, each plan its count of runs, beyond each launch's own.
    pub fn with_launches(
        plans: &[NativeGraphPlan],
        launches: &[Vec<NativeGraphPlan>],
        decodes: usize,
        chains: &[Vec<(NativeGraphPlan, u64)>],
    ) -> Result<Self, WorkflowError> {
        let inner = |plans: &[NativeGraphPlan]| {
            plans
                .iter()
                .map(|plan| plan.inner.clone())
                .collect::<Vec<_>>()
        };
        let launches = launches.iter().map(|runs| inner(runs)).collect::<Vec<_>>();
        let chains = chains
            .iter()
            .map(|runs| runs.iter().map(|(plan, count)| (plan.inner.clone(), *count)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        seismic_runtime::native::graph::NativeGraphFamily::with_launches(&inner(plans), &launches, decodes, &chains)
            .map(|inner| Self {
                inner: Arc::new(inner),
            })
    }
    /// What it pins for each launch in flight and the union of its
    /// launches' graphs, which its live slots, each a
    /// launch in flight, hold of its device's graph budget
    /// ([`LaunchGraphs::held`]).
    pub fn graphs(&self) -> LaunchGraphs {
        self.inner.graphs()
    }
    /// Whether [`Self::record_decode`] records ahead (CUDA's only): elsewhere
    /// a graph is recorded at its shape's first use, a bank shrink's step
    /// included.
    pub fn records_decode_ahead(&self) -> bool {
        self.inner.records_decode_ahead()
    }
    /// Cap how many live slots of this family are decode-capable (floor)
    /// flights that pin decode graphs; slots beyond `flights` serve prefill
    /// chains only and never run decode (`LaunchGraphs::held_with_decode`).
    pub fn cap_decode_flights(&self, flights: usize) -> Result<(), TensorError> {
        self.inner.cap_decode_flights(flights)
    }
    /// Best-effort resize of decode-class copies pinned per decode-capable
    /// flight on CUDA when multiple decode plans share a layout.
    pub fn try_set_decode_copies(&self, copies: usize) -> bool {
        self.inner.try_set_decode_copies(copies)
    }
    /// Record, ahead of it, every graph its decode launch replays that is
    /// not kept, once the device's queued work has drained (CUDA's; other
    /// backends record at a shape's first use, with no wait): a step of it
    /// then records none, even the first after the bank shrank.
    pub fn record_decode(&self) -> Result<(), TensorError> {
        self.inner.record_decode()
    }
    /// What its graphs are made of: its layouts and what each launch's runs
    /// replay.
    pub fn census(&self) -> GraphFamilyCensus {
        self.inner.census()
    }
    /// What its plans' graphs cost serving so far: graphs recorded and
    /// replays that updated them, this family's alone of what its device
    /// counts ([`Device::graph_replays`]).
    pub fn graph_replays(&self) -> GraphReplays {
        self.inner.graph_replays()
    }
    pub fn workspace_bytes(&self) -> u64 {
        self.inner.workspace_bytes()
    }
    /// The bytes of each slot's own sync region.
    pub fn sync_bytes(&self) -> u64 {
        self.inner.sync_bytes()
    }
    /// The workspace no placement of the family's plans fits in less than.
    pub fn workspace_floor_bytes(&self) -> u64 {
        self.inner.workspace_floor_bytes()
    }
    pub fn output_bytes(&self) -> u64 {
        self.inner.output_bytes()
    }
    /// The most input bytes one of the family's runs writes.
    pub fn upload_bytes(&self) -> u64 {
        self.inner.upload_bytes()
    }
    /// Whether this family's device mirrors upload regions from pinned host
    /// storage into device-local VRAM.
    pub fn mirrors_upload(&self) -> bool {
        self.inner.mirrors_upload()
    }
    /// Per-contract runtime footprint of allocating `regions` for one slot of
    /// this family (`UploadRegionFootprint::of`).
    pub fn upload_footprint(&self, regions: &[u64]) -> Option<UploadRegionFootprint> {
        self.inner.upload_footprint(regions)
    }
    /// A slot of outputs, allocated through `charges`.
    pub fn new_output_slot(&self, charges: &Charges) -> Result<NativeGraphFamilyOutputSlot, TensorError> {
        self.inner
            .new_output_slot(charges.inner())
            .map(|inner| NativeGraphFamilyOutputSlot { inner })
    }
    /// [`Self::new_output_slot`] of outputs the host reads as they complete
    /// (`Contract::Shared`), with no copy queued behind later runs.
    pub fn new_host_output_slot(&self, charges: &Charges) -> Result<NativeGraphFamilyOutputSlot, TensorError> {
        self.inner
            .new_host_output_slot(charges.inner())
            .map(|inner| NativeGraphFamilyOutputSlot { inner })
    }
    /// A slot whose upload regions, of `regions` bytes each (one per run it
    /// keeps in flight at once, holding that run's input), are allocated
    /// here through `charges`; activation never allocates.
    pub fn new_slot(&self, charges: &Charges, regions: &[u64]) -> Result<NativeGraphFamilySlot, TensorError> {
        self.inner
            .new_slot(charges.inner(), regions)
            .map(|inner| NativeGraphFamilySlot { inner })
    }
    /// A slot whose workspace is the shared `arena`, with upload regions of
    /// `regions` bytes each of its own, allocated through `charges`.
    pub fn new_slot_in(
        &self,
        charges: &Charges,
        arena: &NativeExecutionArena,
        regions: &[u64],
    ) -> Result<NativeGraphFamilySlot, WorkflowError> {
        self.inner
            .new_slot_in(charges.inner(), &arena.inner, regions)
            .map(|inner| NativeGraphFamilySlot { inner })
    }
    /// Like [`Self::new_slot_in`], requiring `arena` to cover only plans up to
    /// `workspace_limit` bytes.
    pub fn new_slot_in_bounded(
        &self,
        charges: &Charges,
        arena: &NativeExecutionArena,
        regions: &[u64],
        workspace_limit: u64,
    ) -> Result<NativeGraphFamilySlot, WorkflowError> {
        self.inner
            .new_slot_in_bounded(charges.inner(), &arena.inner, regions, workspace_limit)
            .map(|inner| NativeGraphFamilySlot { inner })
    }
    /// Allocate an elastic workspace arena of `bytes` bound to this family.
    pub fn new_arena(
        &self,
        charges: &Charges,
        bytes: u64,
    ) -> Result<NativeGraphArena, WorkflowError> {
        self.inner
            .new_arena(charges.inner(), bytes)
            .map(|inner| NativeGraphArena { inner })
    }
}

/// An elastic workspace arena bound to one [`NativeGraphFamily`].
pub struct NativeGraphArena {
    inner: seismic_runtime::native::graph::NativeGraphArena,
}

impl NativeGraphArena {
    pub fn bytes(&self) -> u64 {
        self.inner.bytes()
    }

    pub fn charged_bytes(&self) -> u64 {
        self.inner.charged_bytes()
    }
}

/// One device's graph workspace, shared by the family slots created in it.
#[derive(Clone)]
pub struct NativeExecutionArena {
    inner: seismic_runtime::native::graph::NativeExecutionArena,
}

impl NativeExecutionArena {
    /// A device's shared graph workspace of `bytes`, allocated through
    /// `charges`: every family slot created in it binds the one allocation.
    pub fn new(charges: &Charges, bytes: u64) -> Result<Self, TensorError> {
        seismic_runtime::native::graph::NativeExecutionArena::new(charges.inner(), bytes).map(|inner| Self { inner })
    }

    pub fn bytes(&self) -> u64 {
        self.inner.bytes()
    }

    /// What the arena is charged: its bytes, and the record tables graph
    /// slots formed over it while they live.
    pub fn charged_bytes(&self) -> u64 {
        self.inner.charged_bytes()
    }
}

pub struct NativeGraphFamilySlot {
    inner: seismic_runtime::native::graph::NativeGraphFamilySlot,
}

impl NativeGraphFamilySlot {
    /// Release the slot's storage: the bytes the device is no longer
    /// charged, those of each allocation the slot alone held; one another
    /// holder shares stays charged until it releases it.
    pub fn release(self) -> u64 {
        self.inner.release()
    }

    pub fn activate<'a>(
        &'a mut self,
        plan: &NativeGraphPlan,
    ) -> Result<NativeGraphFamilyActive<'a>, WorkflowError> {
        self.inner
            .activate(&plan.inner)
            .map(|inner| NativeGraphFamilyActive { inner })
    }

    /// Activate `plan` against an elastic [`NativeGraphArena`] bound to this
    /// slot's family.
    pub fn activate_in<'a>(
        &'a mut self,
        plan: &NativeGraphPlan,
        arena: &NativeGraphArena,
    ) -> Result<NativeGraphFamilyActive<'a>, WorkflowError> {
        self.inner
            .activate_in(&plan.inner, &arena.inner)
            .map(|inner| NativeGraphFamilyActive { inner })
    }

    /// Tensors of `tensors`' elements and extents, each holding its bytes,
    /// written once into one of the slot's idle upload regions for several
    /// runs to bind as external ports. The region stays taken while any of
    /// them or a view of one lives and until the device's last use of it
    /// completes. It holds [`upload_region_bytes`] of them.
    pub fn upload(
        &mut self,
        tensors: &[(Element, &[u64], &[u8])],
    ) -> Result<Vec<Tensor>, WorkflowError> {
        let tensors = tensors
            .iter()
            .map(|&(element, extents, bytes)| (element.id(), extents, bytes))
            .collect::<Vec<_>>();
        Ok(self
            .inner
            .upload(&tensors)?
            .into_iter()
            .map(|inner| Tensor { inner })
            .collect())
    }
}

/// The bytes of the upload region [`NativeGraphFamilySlot::upload`] takes
/// for tensors of `tensors`' elements and extents.
pub fn upload_region_bytes(tensors: &[(Element, &[u64])]) -> Result<u64, WorkflowError> {
    let tensors = tensors
        .iter()
        .map(|&(element, extents)| (element.id(), extents))
        .collect::<Vec<_>>();
    seismic_runtime::native::graph::upload_region_bytes(&tensors)
}

pub struct NativeGraphFamilyActive<'a> {
    inner: seismic_runtime::native::graph::NativeGraphFamilyActive<'a>,
}

impl NativeGraphFamilyActive<'_> {
    pub fn local(&mut self, port: &NativePort) -> Option<Tensor> {
        self.inner.local(port.inner).map(|inner| Tensor { inner })
    }

    pub fn write_input(&mut self, port: &NativePort, bytes: &[u8]) -> Result<(), TensorError> {
        self.inner.write_input(port.inner, bytes)
    }
    pub fn write_input_with(
        &mut self,
        port: &NativePort,
        byte_len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), TensorError> {
        self.inner.write_input_with(port.inner, byte_len, fill)
    }
    pub fn attach(
        &mut self,
        bindings: NativeGraphBindings,
        outputs: NativeGraphOutputs,
    ) -> Result<ReadyNativeGraphRun<'_>, CallError> {
        self.inner
            .attach(bindings.inner, outputs.inner)
            .map(|inner| ReadyNativeGraphRun { inner })
    }
}

pub struct NativeGraphBindings {
    inner: seismic_runtime::native::graph::NativeGraphBindings,
}

impl NativeGraphBindings {
    /// Bind external port `port` to `tensor`. Where a record port binds it,
    /// the address table of its records is formed now, through `charges`
    /// (the binder's), where its storage holds none yet, and held with the
    /// storage: binding it again finds the table, and a run allocates
    /// nothing.
    pub fn set(&mut self, charges: &Charges, port: &NativePort, tensor: &Tensor) -> Result<(), WorkflowError> {
        self.inner.set(charges.inner(), port.inner, tensor.inner.clone())
    }

    /// Bind timeline node `port` to `timeline` at `value` for this run: a
    /// gate waits until the timeline reaches the value, a signal raises it
    /// to the value.
    pub fn set_timeline<R: timeline::ValuedRole>(
        &mut self,
        port: NativeTimelinePort<R>,
        timeline: &Timeline<R>,
        value: u64,
    ) -> Result<(), WorkflowError> {
        self.inner.set_timeline(port, &timeline.host, value)
    }

    /// Bind park node `port` to `timeline`: where the device's kernels do
    /// not wait for the host themselves, a queued run that encodes the
    /// park's call takes the timeline's next park value `v`, reported by
    /// its outputs (`NativeGraphOutputs::park`): the device signals `v`
    /// once the call waits, every write before visible to the host, and
    /// goes on once the host answers (`Timeline::answer`). The timeline's
    /// values are the runtime's: no node binds it at a value.
    pub fn set_park(
        &mut self,
        port: NativeTimelinePort<timeline::Parks>,
        timeline: &Timeline<timeline::Parks>,
    ) -> Result<(), WorkflowError> {
        self.inner.set_park(port, &timeline.host)
    }

    /// Bind park node `port` as answered before the run is submitted (the
    /// words its call awaits already hold the answer): it binds no
    /// operation, and a run of only such parks is the same work each time.
    pub fn set_answered(&mut self, port: NativeTimelinePort<timeline::Parks>) -> Result<(), WorkflowError> {
        self.inner.set_answered(port)
    }

    /// Bind an unsubmitted exported output lease as a graph destination
    /// ([`Self::set`]). The tensor is only exposed to the checked graph
    /// attachment.
    pub fn set_reserved_export(
        &mut self,
        charges: &Charges,
        port: &NativePort,
        outputs: &NativeGraphOutputs,
        result: &WorkflowTensor,
    ) -> Result<(), WorkflowError> {
        self.inner
            .set_reserved_export(charges.inner(), port.inner, &outputs.inner, result.inner)
    }
}

pub struct NativeGraphSlot {
    inner: seismic_runtime::native::graph::NativeGraphSlot,
}

impl NativeGraphSlot {
    pub fn write_input(&mut self, port: &NativePort, bytes: &[u8]) -> Result<(), TensorError> {
        self.inner.write_input(port.inner, bytes)
    }
    pub fn write_input_with(
        &mut self,
        port: &NativePort,
        byte_len: usize,
        fill: impl FnOnce(&mut [u8]),
    ) -> Result<(), TensorError> {
        self.inner.write_input_with(port.inner, byte_len, fill)
    }
    pub fn attach(
        &mut self,
        bindings: NativeGraphBindings,
        outputs: NativeGraphOutputs,
    ) -> Result<ReadyNativeGraphRun<'_>, CallError> {
        self.inner
            .attach(bindings.inner, outputs.inner)
            .map(|inner| ReadyNativeGraphRun { inner })
    }
}

pub struct NativeGraphOutputs {
    inner: seismic_runtime::native::graph::NativeGraphOutputs,
}

impl NativeGraphOutputs {
    /// Reset a completed run's outputs in place for reuse by the same plan
    /// after all exported tensor handles have been released.
    pub fn reuse(self) -> Result<Self, WorkflowError> {
        self.inner
            .reuse()
            .map(|inner| NativeGraphOutputs { inner })
    }
    pub fn recycle(self) -> Result<NativeGraphFamilyOutputSlot, WorkflowError> {
        self.inner
            .recycle()
            .map(|inner| NativeGraphFamilyOutputSlot { inner })
    }
    pub fn exported(&self, result: &WorkflowTensor) -> Option<Tensor> {
        self.inner
            .exported_tensor(result.inner)
            .map(|inner| Tensor { inner })
    }

    /// The value park node `port` of the queued run took on its timeline
    /// (`NativeGraphBindings::set_park`); `None` where it binds nothing:
    /// the device's kernels park themselves, it was bound answered, or the
    /// run encodes none of its call's launches.
    pub fn park(&self, port: NativeTimelinePort<timeline::Parks>) -> Option<u64> {
        self.inner.park(port)
    }
}

pub struct ReadyNativeGraphRun<'a> {
    inner: seismic_runtime::native::graph::ReadyNativeGraphRun<'a>,
}

impl ReadyNativeGraphRun<'_> {
    /// Submit without waiting. The outputs can be bound into later runs at
    /// once; host reads of exported tensors wait for this run. The
    /// completion reports its outcome.
    pub fn submit(self) -> Result<(NativeGraphOutputs, NativeGraphCompletion), CallError> {
        self.inner.submit().map(|(inner, completion)| {
            (
                NativeGraphOutputs { inner },
                NativeGraphCompletion { inner: completion },
            )
        })
    }

    /// Append this run to `sequence` instead of submitting it: every run
    /// queued on a sequence is submitted as one unit of device work, in
    /// queue order. The outputs may be bound into later queued runs at
    /// once; host reads of them are valid only after the sequence is
    /// submitted.
    pub fn queue(
        self,
        sequence: &mut NativeGraphSequence,
    ) -> Result<NativeGraphOutputs, CallError> {
        self.inner
            .queue(&mut sequence.inner)
            .map(|inner| NativeGraphOutputs { inner })
    }

    /// [`Self::queue`], the run sampled for its spans' device time: each
    /// mark of its plan ([`NativeGraph::span_mark`]) stamped as the device
    /// passes it, read through the returned spans once the run's work
    /// completes ([`NativeSpans::seconds`]). Why the device's backend times
    /// no span (Metal, the CPU).
    pub fn queue_sampled(
        self,
        sequence: &mut NativeGraphSequence,
    ) -> Result<(NativeGraphOutputs, NativeSpans), CallError> {
        self.inner
            .queue_sampled(&mut sequence.inner)
            .map(|(inner, spans)| (NativeGraphOutputs { inner }, spans))
    }
}

/// Ledger reservation for whole-step `DirectGraph`s on a [`Device`]; released
/// automatically when this hold and all [`CompiledWholeStep`] / in-flight
/// completions authorized by it drop.
pub struct WholeStepGraphHold(Arc<seismic_runtime::native::GraphHold>);

impl WholeStepGraphHold {
    /// The private graph census reserved by this hold.
    pub fn census(&self) -> GraphCensus {
        self.0.census()
    }

    /// The portion of [`Self::census`] currently debited by live compiled
    /// whole-step descriptors.
    pub fn debited_census(&self) -> GraphCensus {
        self.0.debited_census()
    }
}

/// Graph runs queued for one submission (one Metal command buffer, one
/// CUDA graph launch), executed in queue order as if submitted one by one.
pub struct NativeGraphSequence {
    inner: seismic_runtime::native::graph::NativeGraphSequence,
}

impl NativeGraphSequence {
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    /// Wait on `fence` (`cuStreamWaitEvent` on CUDA, `MTLSharedEvent` on Metal,
    /// timeline semaphore on Vulkan) before running any work queued in this
    /// sequence.
    pub fn wait_fence(&mut self, fence: TransferSync) -> Result<(), CallError> {
        self.inner.wait_fence(fence.inner)
    }
    /// Wait on `sync` before running any work queued in this sequence
    /// (delegates to [`Self::wait_fence`]).
    pub fn follow_transfer(&mut self, sync: TransferSync) -> Result<(), CallError> {
        self.wait_fence(sync)
    }
    /// Issue a same-stream device-to-device copy (`cuMemcpyDtoDAsync` on CUDA)
    /// from `source` to `destination` immediately before this sequence's graph
    /// launches.
    pub fn copy_device(
        &mut self,
        source: &Tensor,
        destination: &Tensor,
        bytes: u64,
    ) -> Result<(), CallError> {
        self.inner.copy_device(source.inner(), destination.inner(), bytes)
    }
    /// Insert a `Timeline<Gate>` wait at the current point in the sequence
    /// (before the next queued run), enabling non-blocking submission ahead of
    /// asynchronous host/DMA completion.
    pub fn wait_gate(&mut self, gate: &Timeline<timeline::Gate>, value: u64) -> Result<(), CallError> {
        self.inner.wait_gate(&gate.host, value)
    }
    /// Insert an external CUDA operation (`BatchMemOp` or raw `Kernel`) at the
    /// current point in the sequence (before run 0, between any two runs, or
    /// after the last run).
    ///
    /// # Safety
    /// Every address, kernel handle, parameter layout, and backing allocation
    /// referenced by `op` must be valid for this sequence's CUDA device and
    /// outlive GPU completion (including permanent quarantine on drain/fence
    /// failure).
    pub unsafe fn push_cuda_external_op(&mut self, op: seismic_runtime::DirectExternalOp) {
        unsafe { self.inner.push_cuda_external_op(op) };
    }
    /// Inject a direct-fallback enqueue failure right after issuing `after_ops`
    /// CUDA external ops to verify non-blocking partial-enqueue quarantine.
    pub fn fail_direct_after_external_ops(&mut self, after_ops: usize) {
        self.inner.fail_direct_after_external_ops(after_ops);
    }
    /// Compile this whole-step CUDA sequence into an immutable, zero-rebuild
    /// [`CompiledWholeStep`] replay descriptor authorized strictly by `hold`'s
    /// private ledger census. Returns `Ok(Err(self))` if `hold` is `None`,
    /// not eligible, or the sequence exceeds `hold`'s private census.
    /// Exact [`GraphCensus`] required to compile this sequence with
    /// [`Self::compile_whole_step`], or `None` if ineligible.
    /// Return the exact [`GraphCensus`] required by [`Self::compile_whole_step`].
    pub fn whole_step_census(&self) -> Option<GraphCensus> {
        self.inner.whole_step_census()
    }

    /// Return the exact [`GraphCensus`] required by [`Self::compile_whole_step_dag`].
    pub fn whole_step_dag_census(&self) -> Option<GraphCensus> {
        self.inner.whole_step_dag_census()
    }

    pub fn compile_whole_step(
        self,
        hold: Option<&WholeStepGraphHold>,
    ) -> Result<Result<CompiledWholeStep, Self>, CallError> {
        match self.inner.compile_whole_step(hold.map(|h| &h.0))? {
            Ok(inner) => Ok(Ok(CompiledWholeStep { inner })),
            Err(inner) => Ok(Err(Self { inner })),
        }
    }

    /// Compile this multi-lane DAG sequence into one reusable [`CompiledWholeStep`].
    pub fn compile_whole_step_dag(
        self,
        hold: Option<&WholeStepGraphHold>,
    ) -> Result<Result<CompiledWholeStep, Self>, CallError> {
        match self.inner.compile_whole_step_dag(hold.map(|h| &h.0))? {
            Ok(inner) => Ok(Ok(CompiledWholeStep { inner })),
            Err(inner) => Ok(Err(Self { inner })),
        }
    }

    /// Queue one or more compute runs inside a multi-lane DAG depending on
    /// `deps`, returning `(output, sink_node)`.
    pub fn dag_run<T, E>(
        &mut self,
        deps: &[DagNode],
        build: impl FnOnce(&mut Self) -> Result<T, E>,
    ) -> Result<(T, DagNode), E> {
        let start_run = self.inner.begin_dag_run(deps);
        match build(self) {
            Ok(out) => {
                let node = self.inner.finish_dag_run(start_run, deps);
                Ok((out, node))
            }
            Err(err) => {
                self.inner.abort_dag_run(start_run);
                Err(err)
            }
        }
    }

    /// Combine multiple [`DagNode`]s into a single dependency handle with zero
    /// extra CUDA graph nodes.
    pub fn dag_join(&mut self, deps: &[DagNode]) -> DagNode {
        self.inner.dag_join(deps)
    }

    /// Append an external CUDA kernel node depending on explicit `deps`.
    ///
    /// # Safety
    /// Same safety contract as [`DirectExternalOp::kernel`].
    pub unsafe fn push_dag_kernel(&mut self, op: DirectExternalOp, deps: &[DagNode]) -> DagNode {
        unsafe { self.inner.push_dag_kernel(op, deps) }
    }

    /// Append a `cuGraphAddBatchMemOpNode` depending on explicit `deps`.
    ///
    /// # Safety
    /// Same safety contract as [`DirectExternalOp::batch_mem_op`].
    pub unsafe fn push_dag_batch_mem_op(
        &mut self,
        ops: Vec<(BatchOpKind, u64, u32)>,
        deps: &[DagNode],
    ) -> DagNode {
        unsafe { self.inner.push_dag_batch_mem_op(ops, deps) }
    }

    /// Append a Copy-Engine `cuGraphAddMemcpyNode` (`DtoH`) depending on `deps`.
    ///
    /// # Safety
    /// `dst_host` and `src_dev` must name valid live allocations of at least
    /// `bytes` bytes (`bytes > 0`) outliving GPU completion.
    pub unsafe fn push_dag_memcpy_dtoh(
        &mut self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
        deps: &[DagNode],
    ) -> DagNode {
        unsafe { self.inner.push_dag_memcpy_dtoh(dst_host, src_dev, bytes, deps) }
    }

    /// Append a Copy-Engine `cuGraphAddMemcpyNode` (`HtoD`) depending on `deps`.
    ///
    /// # Safety
    /// `dst_dev` and `src_host` must name valid live allocations of at least
    /// `bytes` bytes (`bytes > 0`) outliving GPU completion.
    pub unsafe fn push_dag_memcpy_htod(
        &mut self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagNode],
    ) -> DagNode {
        unsafe { self.inner.push_dag_memcpy_htod(dst_dev, src_host, bytes, deps) }
    }

    /// Emit all CUDA Graph DAG nodes for one Copy-Engine pipelined `AllReduce`
    /// barrier with explicit TX/RX/reduce concurrency dependencies.
    ///
    /// # Safety
    /// `ops` must have been produced by `collectives::CollectiveGroup::pipelined_all_reduce_dag_ops`
    /// for this rank's prepared flight, with all referenced buffers outliving
    /// GPU completion (including quarantine).
    pub unsafe fn push_pipelined_all_reduce_dag(
        &mut self,
        ops: &seismic_collectives::PipelinedAllReduceDagOps,
        graph_entry: DagNode,
        compute_ready: DagNode,
        prev_tx_done: Option<DagNode>,
        prev_reduce_done: Option<DagNode>,
    ) -> PipelinedAllReduceDagTokens {
        let tx_src_ready = if let Some(ref pack_op) = ops.pack_op {
            let mut pack_deps = Vec::with_capacity(2);
            pack_deps.push(compute_ready);
            if let Some(prev_tx) = prev_tx_done {
                pack_deps.push(prev_tx);
            }
            unsafe { self.push_dag_kernel(pack_op.clone(), &pack_deps) }
        } else {
            compute_ready
        };

        let tx_reuse_tok = ops.tx_reuse_wait_op.as_ref().map(|wait_op| {
            let dep = prev_tx_done.unwrap_or(graph_entry);
            let wait_ops = wait_op
                .as_batch_mem_ops()
                .expect("tx_reuse_wait_op must be BatchMemOp")
                .to_vec();
            unsafe { self.push_dag_batch_mem_op(wait_ops, &[dep]) }
        });

        let mut prev_tx_copy: Option<DagNode> = None;
        for (c, chunk) in ops.tx_chunks.iter().enumerate() {
            let mut copy_deps = Vec::with_capacity(2);
            if c == 0 {
                copy_deps.push(tx_src_ready);
                if let Some(reuse_tok) = tx_reuse_tok {
                    copy_deps.push(reuse_tok);
                } else if ops.pack_op.is_none() {
                    if let Some(prev_tx) = prev_tx_done {
                        copy_deps.push(prev_tx);
                    }
                }
            } else {
                copy_deps.push(prev_tx_copy.expect("TX chunk > 0 has preceding TX copy"));
            }
            let copy_tok = unsafe {
                self.push_dag_memcpy_dtoh(
                    chunk.dst_host as *mut u8,
                    chunk.src_dev,
                    chunk.bytes,
                    &copy_deps,
                )
            };
            let _flag_tok = unsafe {
                self.push_dag_batch_mem_op(
                    vec![(BatchOpKind::Write, chunk.tx_flag_dev_addr, 1)],
                    &[copy_tok],
                )
            };
            prev_tx_copy = Some(copy_tok);
        }
        let tx_done = prev_tx_copy.expect("PipelinedAllReduceDagOps has >= 1 TX chunk");

        let mut prev_rx_wait: Option<DagNode> = None;
        let mut prev_rx_copy: Option<DagNode> = None;
        for (c, chunk) in ops.rx_chunks.iter().enumerate() {
            let wait_dep = if c == 0 {
                prev_reduce_done.unwrap_or(graph_entry)
            } else {
                prev_rx_wait.expect("RX chunk > 0 has preceding RX wait")
            };
            let wait_tok = unsafe {
                self.push_dag_batch_mem_op(
                    vec![(BatchOpKind::WaitEq, chunk.wait_tx_flag_dev_addr, 1)],
                    &[wait_dep],
                )
            };
            let mut copy_deps = Vec::with_capacity(2);
            copy_deps.push(wait_tok);
            if let Some(prev_copy) = prev_rx_copy {
                copy_deps.push(prev_copy);
            }
            let copy_tok = unsafe {
                self.push_dag_memcpy_htod(
                    chunk.dst_dev,
                    chunk.src_host as *const u8,
                    chunk.bytes,
                    &copy_deps,
                )
            };
            prev_rx_wait = Some(wait_tok);
            prev_rx_copy = Some(copy_tok);
        }
        let last_rx_copy = prev_rx_copy.expect("PipelinedAllReduceDagOps has >= 1 RX chunk");
        let rx_done_ops = ops
            .rx_done_write_op
            .as_batch_mem_ops()
            .expect("rx_done_write_op must be BatchMemOp")
            .to_vec();
        let rx_done = unsafe { self.push_dag_batch_mem_op(rx_done_ops, &[last_rx_copy]) };
        let reduce_done =
            unsafe { self.push_dag_kernel(ops.reduce_op.clone(), &[compute_ready, last_rx_copy]) };
        PipelinedAllReduceDagTokens {
            tx_done,
            rx_done,
            reduce_done,
        }
    }
    /// Submit every queued run without waiting; the completion reports all
    /// of them.
    pub fn submit(self) -> Result<NativeGraphCompletion, CallError> {
        self.inner
            .submit()
            .map(|inner| NativeGraphCompletion { inner })
    }
    /// Submit every queued run and return both its [`NativeGraphCompletion`]
    /// and a [`TransferSync`] signal fence (`DeviceAndHost` on GPU backends,
    /// `HostOnly` on CPU).
    pub fn submit_signaled(self) -> Result<(NativeGraphCompletion, TransferSync), CallError> {
        self.inner
            .submit_signaled()
            .map(|(inner, sync)| (NativeGraphCompletion { inner }, TransferSync { inner: sync }))
    }
    pub fn submit_on_transfer(self, transfer: &Transfer) -> Result<(u64, TransferSync), TransferError> {
        self.inner
            .submit_on_transfer(&transfer.inner)
            .map(|(value, sync)| (value, TransferSync { inner: sync }))
    }
}

/// Node handles returned by [`NativeGraphSequence::push_pipelined_all_reduce_dag`]
/// for wiring explicit Copy-Engine + compute reduction dependencies across
/// layers and microbatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelinedAllReduceDagTokens {
    /// Final TX chunk completion token (`MemcpyDtoH`), guarding `local_bf16` and
    /// `tx_reuse_wait` across subslot reuse.
    pub tx_done: DagNode,
    /// Completion token of `Write(rx_done_flag[b][rank], 1)`.
    pub rx_done: DagNode,
    /// Local HBM reduction completion token (`reduce2_{f32|bf16}`), guarding
    /// subsequent compute and `peer_vram` anti-overwrite across subslot reuse.
    pub reduce_done: DagNode,
}

/// Dynamic timeline binding passed to [`CompiledWholeStep::launch_with_timelines`]
/// matching the compiled sequence's `Wait` / `Signal` timeline operations in
/// exact order.
#[derive(Clone)]
pub enum WholeStepTimelineBinding {
    Wait {
        timeline: Timeline<timeline::Gate>,
        value: u64,
    },
    Signal {
        timeline: Timeline<timeline::Reached>,
        value: u64,
    },
}

/// Immutable, pre-validated whole-step CUDA `DirectGraph` replay descriptor
/// launching in one `cuGraphLaunch` without per-step sequence reconstruction.
pub struct CompiledWholeStep {
    inner: seismic_runtime::native::graph::CompiledWholeStep,
}

impl CompiledWholeStep {
    /// Inject a post-launch event-record failure on the next [`Self::launch`]
    /// call (for testing non-blocking `Unfenced` quarantine).
    pub fn fail_next_event_record(&self) {
        self.inner.fail_next_event_record();
    }

    /// Launch this compiled whole-step graph on the compute stream.
    pub fn launch(&self) -> Result<NativeGraphCompletion, CallError> {
        self.inner
            .launch()
            .map(|inner| NativeGraphCompletion { inner })
    }

    /// Launch this compiled whole-step graph after updating its dynamic
    /// `Wait`/`Signal` timeline word nodes via `cuGraphExecBatchMemOpNodeSetParams`.
    pub fn launch_with_timelines(
        &self,
        bindings: &[WholeStepTimelineBinding],
    ) -> Result<NativeGraphCompletion, CallError> {
        if bindings.is_empty() {
            return self.launch();
        }
        let runtime_bindings: Vec<seismic_runtime::native::graph::WholeStepTimelineBinding> =
            bindings
                .iter()
                .map(|b| match b {
                    WholeStepTimelineBinding::Wait { timeline, value } => {
                        seismic_runtime::native::graph::WholeStepTimelineBinding::Wait {
                            timeline: Arc::clone(&timeline.host),
                            value: *value,
                        }
                    }
                    WholeStepTimelineBinding::Signal { timeline, value } => {
                        seismic_runtime::native::graph::WholeStepTimelineBinding::Signal {
                            timeline: Arc::clone(&timeline.host),
                            value: *value,
                        }
                    }
                })
                .collect();
        self.inner
            .launch_with_timelines(&runtime_bindings)
            .map(|inner| NativeGraphCompletion { inner })
    }
}

/// The outcome of one submitted native graph run.
#[must_use = "a native graph completion reports whether the run succeeded"]
pub struct NativeGraphCompletion {
    inner: seismic_runtime::native::graph::NativeGraphCompletion,
}

impl NativeGraphCompletion {
    pub fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }
    pub fn has_issue_failure(&self) -> bool {
        self.inner.has_issue_failure()
    }
    pub fn wait(self) -> Result<(), CallError> {
        self.inner.wait()
    }
    pub fn wait_outcome(self) -> CompletionOutcome {
        self.inner.wait_outcome()
    }
}

/// The only workflow phase that accepts nodes. It owns symbolic producer edges
/// and no bound policy or live device resources.
pub struct WorkflowDraft {
    inner: seismic_runtime::api::kernel::WorkflowDraftAny,
}

/// A completely bound workflow. Selection, concrete output descriptors,
/// hazards, lifetimes, and allocation requirements are fixed; no capacity or
/// native resources have been acquired.
pub struct BoundWorkflow {
    inner: seismic_runtime::api::kernel::BoundWorkflowAny,
}

/// A graph-wide admitted workflow. It owns all reservations, allocations,
/// persistent leases, and access permits required for submission.
pub struct AdmittedWorkflow {
    inner: seismic_runtime::api::kernel::AdmittedWorkflowAny,
}

/// Completion owner for a submitted workflow. It retains the native execution
/// and all admitted resources until the first typed resolution completes it;
/// later result groups resolve from the completed table without resubmission.
pub struct WorkflowCompletion {
    inner: seismic_runtime::api::kernel::WorkflowCompletionAny,
}

impl WorkflowDraft {
    /// A planned workflow on `charges`' device, every allocation its runs
    /// make charged to them; refused on a native-only backend.
    pub fn new(charges: &Charges) -> Result<Self, WorkflowError> {
        seismic_runtime::api::kernel::workflow(charges.inner()).map(|inner| Self { inner })
    }

    pub fn enqueue<E: Entry>(
        &mut self,
        kernel: &Kernel<E>,
        args: E::WorkflowArgs<'_>,
    ) -> Result<E::WorkflowResults, WorkflowError> {
        let encoded = E::encode_workflow(args);
        let pending =
            seismic_runtime::api::kernel::enqueue(&mut self.inner, &kernel.inner, encoded)?;
        Ok(E::decode_workflow(pending))
    }

    pub fn bind(self) -> Result<BoundWorkflow, CallError> {
        seismic_runtime::api::kernel::bind_workflow(self.inner).map(|inner| BoundWorkflow { inner })
    }
}

impl BoundWorkflow {
    pub fn admit(self) -> Result<AdmittedWorkflow, CallError> {
        seismic_runtime::api::kernel::admit_workflow(self.inner)
            .map(|inner| AdmittedWorkflow { inner })
    }
}

impl AdmittedWorkflow {
    pub fn submit(self) -> Result<WorkflowCompletion, CallError> {
        seismic_runtime::api::kernel::submit_workflow(self.inner)
            .map(|inner| WorkflowCompletion { inner })
    }
}

impl WorkflowCompletion {
    pub fn resolve<E: Entry>(&self, outputs: E::WorkflowResults) -> Result<E::Results, CallError> {
        let outputs = E::workflow_outputs(outputs);
        let decoded = self.inner.resolve(outputs)?;
        Ok(E::decode(decoded))
    }
}

impl<E: Entry> Kernel<E> {
    pub fn feedback_report(&self) -> Option<&FeedbackReport> {
        self.inner.feedback_report()
    }

    /// Prepare on `charges`' device, a feedback preparation's trials
    /// allocated through `charges`.
    fn prepare(
        charges: &Charges,
        options: PreparationOptions,
        bindings: seismic_lang::entry::ElementBindings,
    ) -> Result<Self, LoadError> {
        let module = E::module().map_err(LoadError::Bundle)?;
        let entry = E::resolve(&module).map_err(LoadError::Bundle)?;
        seismic_runtime::api::kernel::prepare(
            module.checked(),
            entry.id(),
            bindings,
            charges.inner(),
            options,
        )
        .map(|inner| Self {
            inner: Arc::new(inner),
            marker: std::marker::PhantomData,
        })
        .map_err(LoadError::from_prepare)
    }

    /// A call, every allocation it makes charged to `charges`.
    pub fn call(&self, charges: &Charges, args: E::Args<'_>) -> Result<E::Results, CallError> {
        let encoded = E::encode(args);
        let decoded = seismic_runtime::api::kernel::call(&self.inner, charges.inner(), encoded)?;
        Ok(E::decode(decoded))
    }
}

impl<E: Entry> NativeKernel<E> {
    /// The device storage this prepared specialization holds: its
    /// scalar-result slots ([`Entry::NATIVE_SCALAR_RESULT_BYTES`]).
    pub fn scalar_result_bytes(&self) -> u64 {
        self.inner.scalar_result_bytes()
    }

    /// The unrounded bytes placed in a standalone call's scratch
    /// regions for `args`: its sync region and its body together.
    pub fn standalone_scratch_bytes(&self, args: E::Args<'_>) -> Result<u64, CallError> {
        self.inner.standalone_scratch_bytes(E::encode(args))
    }

    /// Whether result `ordinal` binds through a record table (`records (result ordinal)`).
    pub fn records_result(&self, ordinal: usize) -> bool {
        self.inner.records_result(ordinal)
    }

    fn prepare(
        device: &Device,
        specialization: NativeSpecialization,
        bindings: seismic_lang::entry::ElementBindings,
        cpu: Option<&'static native_cpu::CpuNativeKernels>,
    ) -> Result<Self, LoadError> {
        let module = E::module().map_err(LoadError::Bundle)?;
        let entry = E::resolve(&module).map_err(LoadError::Bundle)?;
        seismic_runtime::api::kernel::prepare_native(
            module.checked(),
            entry.id(),
            bindings,
            device.inner(),
            specialization,
            cpu,
        )
        .map(|inner| Self {
            inner: Arc::new(inner),
            marker: std::marker::PhantomData,
        })
        .map_err(LoadError::from_prepare)
    }

    /// The specialization this kernel was formed under.
    pub fn specialization(&self) -> &NativeSpecialization {
        self.inner.specialization()
    }

    /// Check the launches of a call whose dimensions are `dimensions`
    /// against the formed functions and the device limits, as a call's are
    /// checked from its arguments: whether the kernel serves a shape no
    /// argument set at hand takes.
    pub fn admits(
        &self,
        dimensions: &std::collections::BTreeMap<String, u64>,
    ) -> Result<(), CallError> {
        self.inner.admits(dimensions)
    }

    /// What was formed: backend, bindings, specialization, source digest
    /// and toolchain.
    pub fn artifact(&self) -> &NativeArtifactIdentity {
        self.inner.artifact()
    }

    /// What each launch's program uses, in ordinal order: its threads and
    /// what its backend's compiler reports (CUDA's registers and local
    /// bytes a thread, Vulkan's pipeline statistics); none for a launch not
    /// formed.
    pub fn launch_programs(&self) -> Vec<Option<LaunchProgram>> {
        self.inner.launch_programs()
    }

    /// Calls cycling through `rotation`, each argument set validated and
    /// placed once with results of its own, as [`measure::measure`] times
    /// them.
    pub fn point(&self, charges: &Charges, rotation: Vec<E::Args<'_>>) -> Result<KernelPoint, CallError> {
        self.inner
            .point(charges.inner(), rotation.into_iter().map(E::encode).collect())
    }

    /// A call, its results and scratch allocated through `charges`.
    pub fn call(&self, charges: &Charges, args: E::Args<'_>) -> Result<E::Results, CallError> {
        let encoded = E::encode(args);
        let decoded = seismic_runtime::api::kernel::call_native(&self.inner, charges.inner(), encoded)?;
        Ok(E::decode(decoded))
    }

    /// [`Self::call`] of a call whose every awaited (`&await`) word already
    /// holds its answer, written by the host before the call: it waits for
    /// nothing, so it runs on every backend, where kernels park and where a
    /// graph's park is a submission boundary alike (a graph binds such a
    /// park answered: `NativeGraphBindings::set_answered`).
    pub fn call_answered(&self, charges: &Charges, args: E::Args<'_>) -> Result<E::Results, CallError> {
        let encoded = E::encode(args);
        let decoded = seismic_runtime::api::kernel::call_native_answered(&self.inner, charges.inner(), encoded)?;
        Ok(E::decode(decoded))
    }

    /// Execute into caller-owned tensor results after validating their checked
    /// representation, device, and extents. Scalar results remain returned.
    pub fn call_into(
        &self,
        charges: &Charges,
        args: E::Args<'_>,
        outputs: E::OutputArgs<'_>,
    ) -> Result<E::Results, CallError> {
        let encoded = E::encode(args);
        let encoded_outputs = E::encode_outputs(outputs);
        let decoded =
            seismic_runtime::api::kernel::call_native_into(&self.inner, charges.inner(), encoded, encoded_outputs)?;
        Ok(E::decode(decoded))
    }

    /// Enqueue multiple zero-scratch, tensor-output invocations of this native
    /// kernel onto `transfer`'s CUDA stream inside one signaled `DirectBatch`,
    /// waiting on any pending slab-adoption copies (`AdoptFence`) for all
    /// inputs and supplied outputs, ordering after `wait_fences`, validating
    /// same-device ownership, fence-tracking every input and output allocation
    /// on the transfer queue, preserving pre-issue vs possibly-issued
    /// [`TransferError`] disposition, and returning `(value, TransferSync)`
    /// for downstream consumers (or `None` when `items` is empty).
    pub fn enqueue_many_into_transfer<'a>(
        &self,
        transfer: &Transfer,
        wait_fences: &[&TransferSync],
        items: impl IntoIterator<Item = (E::Args<'a>, E::OutputArgs<'a>)>,
    ) -> Result<Option<(u64, TransferSync)>, TransferError> {
        let encoded: Vec<_> = items
            .into_iter()
            .map(|(args, outputs)| (E::encode(args), E::encode_outputs(outputs)))
            .collect();
        let inner_fences: Vec<&seismic_runtime::native::transfer::TransferSync> =
            wait_fences.iter().map(|fence| &fence.inner).collect();
        let out = seismic_runtime::api::kernel::enqueue_native_many_into_transfer(
            &self.inner,
            &transfer.inner,
            &inner_fences,
            encoded,
        )?;
        Ok(out.map(|(value, inner)| (value, TransferSync { inner })))
    }
}

impl<E: Entry> Clone for NativeKernel<E> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            marker: std::marker::PhantomData,
        }
    }
}

impl<E: Entry> fmt::Debug for NativeKernel<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeKernel")
            .field("entry", &E::NAME)
            .finish()
    }
}

impl<E: Entry> Clone for Kernel<E> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            marker: std::marker::PhantomData,
        }
    }
}

impl<E: Entry> fmt::Debug for Kernel<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Kernel").field("entry", &E::NAME).finish()
    }
}

/// Helpers generated code composes. Not for hand-written use.
#[doc(hidden)]
pub mod generated {
    use super::*;

    pub use std::sync::OnceLock;

    use seismic_runtime::api::kernel::EncodedScalar;
    pub use seismic_runtime::api::kernel::{
        DecodedResults, EncodedArgs, EncodedOutputs, EncodedWorkflowArgs, PendingWorkflowResults,
        WorkflowResultRef,
    };

    type EntryContractKey = (
        seismic_lang::ids::EntryId,
        seismic_lang::entry::ElementBindings,
    );
    type EntryContractSlot =
        Arc<OnceLock<Result<EntryContract, seismic_lang::checked::SourceError>>>;

    /// Opaque checked module token used only by generated bindings. Consumers
    /// can name the type because Rust trait implementations must, but cannot
    /// inspect or construct the compiler artifact it owns.
    pub struct Module {
        checked: Arc<seismic_lang::checked::CheckedModule>,
        /// The contract of every entry and element binding graph metadata
        /// has bound in this module (`EntryContract`), each formed at most once
        /// under per-key `OnceLock` singleflight: concurrent threads targeting
        /// the same cold `(entry, bindings)` share one monomorphization instead
        /// of repeating it in lockstep.
        entry_contracts: std::sync::RwLock<std::collections::HashMap<EntryContractKey, EntryContractSlot>>,
        /// Highest [`PlanningSession`] generation in which this `Module` has
        /// already been pinned into `PlanningCaches::modules`.
        pinned_generation: std::sync::atomic::AtomicU64,
    }

    /// What graph metadata reads of one checked entry at one element
    /// binding: its call schema and its compiled tensor shapes. The
    /// monomorphized entry they are derived from (`LogicalEntry`, its
    /// arena and semantic program) is formed to derive them and dropped:
    /// nothing else of it is read, and it is most of its size.
    #[derive(Clone)]
    struct EntryContract {
        schema: Arc<seismic_lang::entry::CallSchema>,
        shapes: Arc<seismic_lang::entry::CompiledEntryShapes>,
    }

    /// Opaque proof that a generated entry name resolved in its own checked
    /// module. Generated code can pass it back to Seismic, but consumers
    /// never observe or fabricate compiler entry identifiers.
    pub struct EntryToken(seismic_lang::ids::EntryId);

    pub use seismic_compiler::feedback::InvocationParameter;
    pub use seismic_lang::expr::SymbolValue;

    pub fn invocation_scope<E: Entry>() -> Result<InvocationScope, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        let stable = module
            .checked()
            .entries()
            .iter()
            .find(|candidate| candidate.id == entry.id())
            .expect("resolved entry belongs to module")
            .stable;
        Ok(InvocationScope::for_entry(stable))
    }

    impl EntryToken {
        pub(super) fn id(&self) -> seismic_lang::ids::EntryId {
            self.0
        }
    }

    impl Module {
        fn new(checked: seismic_lang::checked::CheckedModule) -> Self {
            Self {
                checked: Arc::new(checked),
                entry_contracts: std::sync::RwLock::new(std::collections::HashMap::new()),
                pinned_generation: std::sync::atomic::AtomicU64::new(0),
            }
        }

        pub(super) fn is_pinned_for(&self, generation: u64) -> bool {
            self.pinned_generation
                .load(std::sync::atomic::Ordering::Acquire)
                == generation
        }

        pub(super) fn mark_pinned_for(&self, generation: u64) {
            self.pinned_generation
                .fetch_max(generation, std::sync::atomic::Ordering::Release);
        }

        /// The checked module the bundle holds: every source the build
        /// checked, over the standard library, as the generated bindings
        /// prepare and interpret it.
        pub fn checked(&self) -> &seismic_lang::checked::CheckedModule {
            &self.checked
        }

        fn checked_arc(&self) -> Arc<seismic_lang::checked::CheckedModule> {
            Arc::clone(&self.checked)
        }
        #[doc(hidden)]
        pub fn entry_named(&self, name: &str) -> Option<EntryToken> {
            self.checked.entry_named(name).map(EntryToken)
        }

        /// The call schema and compiled tensor shapes of `entry` at
        /// `bindings` (`EntryContract`), formed once under per-key singleflight.
        fn entry_contract(
            &self,
            entry: seismic_lang::ids::EntryId,
            bindings: &seismic_lang::entry::ElementBindings,
        ) -> Result<
            (
                Arc<seismic_lang::entry::CallSchema>,
                Arc<seismic_lang::entry::CompiledEntryShapes>,
            ),
            seismic_lang::checked::SourceError,
        > {
            self.entry_contract_with_hook(entry, bindings, || {})
        }

        fn entry_contract_with_hook(
            &self,
            entry: seismic_lang::ids::EntryId,
            bindings: &seismic_lang::entry::ElementBindings,
            on_build: impl FnOnce(),
        ) -> Result<
            (
                Arc<seismic_lang::entry::CallSchema>,
                Arc<seismic_lang::entry::CompiledEntryShapes>,
            ),
            seismic_lang::checked::SourceError,
        > {
            let key = (entry, bindings.clone());
            let slot = {
                let contracts = self
                    .entry_contracts
                    .read()
                    .expect("entry contract lock poisoned");
                contracts.get(&key).cloned()
            }
            .unwrap_or_else(|| {
                let mut contracts = self
                    .entry_contracts
                    .write()
                    .expect("entry contract lock poisoned");
                Arc::clone(contracts.entry(key).or_insert_with(|| Arc::new(OnceLock::new())))
            });
            slot.get_or_init(|| {
                on_build();
                let logical = self.checked.entry(entry, bindings)?;
                let schema = logical.shared_schema();
                let shapes = Arc::new(logical.compile_tensor_shapes());
                drop(logical);
                Ok(EntryContract { schema, shapes })
            })
            .clone()
            .map(|contract| (contract.schema, contract.shapes))
        }
    }

    #[cfg(test)]
    mod entry_contract_tests {
        use super::*;
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};

        #[test]
        fn forms_one_contract_per_element_binding() {
            let source = SourceSet::new(vec![SourceFile {
                path: "cache.seismic".into(),
                text:
                    "fn copy[N](input: &tensor[N] A) -> tensor[N] A:\n    return to_owned(input)\n"
                        .into(),
            }]);
            let module = Module::new(check_source(source).unwrap());
            let entry = module.entry_named("copy").unwrap().id();
            let f32_binding =
                seismic_lang::entry::ElementBindings::new().bind("A", Element::f32().id());
            let (first_schema, first_shapes) = module.entry_contract(entry, &f32_binding).unwrap();
            let (schema, shapes) = module.entry_contract(entry, &f32_binding).unwrap();
            assert!(Arc::ptr_eq(&first_schema, &schema));
            assert!(Arc::ptr_eq(&first_shapes, &shapes));
            assert_eq!(module.entry_contracts.read().unwrap().len(), 1);
        }

        /// Serializes tests that observe process-global `PLANNING_STATE.active == 0`.
        static PLANNING_STATE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

        #[test]
        fn planning_session_isolates_concurrent_loads_and_releases_on_last_end() {
            let _serial = PLANNING_STATE_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());

            let source = SourceSet::new(vec![SourceFile {
                path: "session.seismic".into(),
                text:
                    "fn copy[N](input: &tensor[N] A) -> tensor[N] A:\n    return to_owned(input)\n"
                        .into(),
            }]);
            let module = Arc::new(Module::new(check_source(source).unwrap()));
            let entry = module.entry_named("copy").unwrap().id();
            let f32_binding =
                seismic_lang::entry::ElementBindings::new().bind("A", Element::f32().id());
            let (_, shapes) = module.entry_contract(entry, &f32_binding).unwrap();

            let session_a = crate::PlanningSession::begin();
            let session_b = crate::PlanningSession::begin();
            assert!(Arc::ptr_eq(
                session_a.caches.as_ref().unwrap(),
                session_b.caches.as_ref().unwrap(),
            ));

            // Populate both a session-owned cache and a pinned module.
            let cache_key = (0x1234usize, None, vec![64u64]);
            session_a
                .caches()
                .scratch_walked
                .write()
                .unwrap()
                .insert(cache_key.clone(), Arc::new(Vec::new()));
            crate::pin_module_in_active_planning(&module);
            let module_weak = Arc::downgrade(&module);
            drop(module);
            let _ = shapes.parameter_shape("input", &[("N", 16)]).unwrap();

            // Ending session A while session B is still active must NOT wipe B's
            // working set or unpin the module.
            assert_eq!(session_a.finish(), None);
            assert!(
                session_b
                    .caches()
                    .scratch_walked
                    .read()
                    .unwrap()
                    .contains_key(&cache_key),
                "finishing one session must not clear another active session's cache"
            );
            assert!(
                module_weak.upgrade().is_some(),
                "finishing one session must not unpin modules while another session is active"
            );

            // Ending the last active session drops the caches and unpins modules.
            let released = session_b
                .finish()
                .expect("last active session must release caches");
            assert!(
                released >= 2,
                "expected at least 2 cached planning entries released, got {released}"
            );
            assert!(
                module_weak.upgrade().is_none(),
                "last active session must release pinned modules"
            );
            {
                let state = crate::PLANNING_STATE.lock().unwrap();
                assert_eq!(state.active, 0);
                assert!(state.caches.is_none());
            }

            // A subsequent session starts with fresh, empty caches, and RAII
            // drop (e.g. on error unwind) releases them too.
            {
                let session_c = crate::PlanningSession::begin();
                assert!(session_c.caches().scratch_walked.read().unwrap().is_empty());
                session_c
                    .caches()
                    .launch_walked
                    .write()
                    .unwrap()
                    .insert(cache_key, Arc::new(Vec::new()));
                let _ = shapes.parameter_shape("input", &[("N", 32)]).unwrap();
            }
            {
                let state = crate::PLANNING_STATE.lock().unwrap();
                assert_eq!(state.active, 0);
                assert!(state.caches.is_none());
            }
        }

        #[test]
        fn overlapping_planning_sessions_bound_caches_and_evaluate_shapes_statelessly() {
            let _serial = PLANNING_STATE_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let source = SourceSet::new(vec![SourceFile {
                path: "cache_bound.seismic".into(),
                text:
                    "fn copy[N](input: &tensor[N] A) -> tensor[N] A:\n    return to_owned(input)\n"
                        .into(),
            }]);
            let module = Module::new(check_source(source).unwrap());
            let entry = module.entry_named("copy").unwrap().id();
            let f32_binding =
                seismic_lang::entry::ElementBindings::new().bind("A", Element::f32().id());
            let (_, shapes) = module.entry_contract(entry, &f32_binding).unwrap();

            let session_a = crate::PlanningSession::begin();
            let session_b = crate::PlanningSession::begin();

            {
                let mut walked = session_a.caches().scratch_walked.write().unwrap();
                for i in 0..(crate::MAX_WALKED_CONFIGS + 64) {
                    crate::insert_bounded(
                        &mut walked,
                        crate::MAX_WALKED_CONFIGS,
                        (i, None, vec![i as u64]),
                        Arc::new(Vec::new()),
                    );
                }
                assert!(walked.len() <= crate::MAX_WALKED_CONFIGS);
                assert!(walked.len() >= 64);
            }

            // Evaluate many distinct shapes across overlapping sessions:
            // CompiledEntryShapes holds no mutable cache and evaluates accurately.
            for n in 1..=(2_048 + 32) {
                let shape = shapes.parameter_shape("input", &[("N", n as u64)]).unwrap();
                assert_eq!(shape.extents, vec![n as u64]);
            }

            assert_eq!(session_a.finish(), None);
            assert!(session_b.finish().is_some());
        }

        #[test]
        fn thirty_two_thread_entry_contract_singleflight_and_lock_free_shapes() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Barrier;

            const THREADS: usize = 32;
            let source = SourceSet::new(vec![SourceFile {
                path: "singleflight.seismic".into(),
                text:
                    "fn copy[N](input: &tensor[N] A) -> tensor[N] A:\n    return to_owned(input)\n"
                        .into(),
            }]);
            let module = Arc::new(Module::new(check_source(source).unwrap()));
            let entry = module.entry_named("copy").unwrap().id();
            let f32_binding =
                seismic_lang::entry::ElementBindings::new().bind("A", Element::f32().id());

            let build_count = Arc::new(AtomicUsize::new(0));
            let barrier = Arc::new(Barrier::new(THREADS));
            let handles: Vec<_> = (0..THREADS)
                .map(|tid| {
                    let module = Arc::clone(&module);
                    let binding = f32_binding.clone();
                    let build_count = Arc::clone(&build_count);
                    let barrier = Arc::clone(&barrier);
                    seismic_threads::spawn("entry-contract-stress", move || {
                        barrier.wait();
                        let (schema, shapes) = module
                            .entry_contract_with_hook(entry, &binding, || {
                                build_count.fetch_add(1, Ordering::SeqCst);
                            })
                            .unwrap();
                        for step in 0..64u64 {
                            let n = (tid as u64 + 1) * 16 + step;
                            let shape = shapes.parameter_shape("input", &[("N", n)]).unwrap();
                            assert_eq!(shape.extents, vec![n]);
                            let (params, results) = shapes.all_shapes(&[("N", n)]).unwrap();
                            assert_eq!(params[0].as_ref().unwrap().extents, vec![n]);
                            assert_eq!(results[0].as_ref().unwrap().extents, vec![n]);
                        }
                        let _ = Element::f32().integer_codes();
                        (schema, shapes)
                    })
                    .expect("spawn entry contract stress worker")
                })
                .collect();

            let contracts: Vec<_> = handles
                .into_iter()
                .map(|handle| handle.join().expect("worker thread must not panic"))
                .collect();
            assert_eq!(
                build_count.load(Ordering::SeqCst),
                1,
                "cold entry_contract must monomorphize exactly once across 32 concurrent threads"
            );
            assert_eq!(module.entry_contracts.read().unwrap().len(), 1);
            let (first_schema, first_shapes) = &contracts[0];
            for (schema, shapes) in &contracts[1..] {
                assert!(Arc::ptr_eq(first_schema, schema));
                assert!(Arc::ptr_eq(first_shapes, shapes));
            }
        }

        #[test]
        fn thirty_two_thread_module_slot_singleflight_and_reclamation() {
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Barrier;

            let _serial = PLANNING_STATE_TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            const THREADS: usize = 32;
            let slot = Arc::new(ModuleSlot::new());
            let decode_count = Arc::new(AtomicUsize::new(0));
            let barrier = Arc::new(Barrier::new(THREADS));

            let session = crate::PlanningSession::begin();
            let handles: Vec<_> = (0..THREADS)
                .map(|_| {
                    let slot = Arc::clone(&slot);
                    let decode_count = Arc::clone(&decode_count);
                    let barrier = Arc::clone(&barrier);
                    seismic_threads::spawn("module-slot-stress", move || {
                        barrier.wait();
                        module_from_slot(&slot, || {
                            decode_count.fetch_add(1, Ordering::SeqCst);
                            let source = SourceSet::new(vec![SourceFile {
                                path: "slot.seismic".into(),
                                text: "fn copy[N](input: &tensor[N] A) -> tensor[N] A:\n    return to_owned(input)\n"
                                    .into(),
                            }]);
                            Ok(check_source(source).unwrap())
                        })
                        .unwrap()
                    })
                    .expect("spawn module slot stress worker")
                })
                .collect();

            let modules: Vec<_> = handles
                .into_iter()
                .map(|handle| handle.join().expect("worker thread must not panic"))
                .collect();
            assert_eq!(
                decode_count.load(Ordering::SeqCst),
                1,
                "cold ModuleSlot must decode exactly once across 32 concurrent threads"
            );
            let weak = Arc::downgrade(&modules[0]);
            for module in &modules[1..] {
                assert!(Arc::ptr_eq(&modules[0], module));
            }
            drop(modules);
            // Pinned inside the active PlanningSession, so weak stays alive.
            assert!(
                weak.upgrade().is_some(),
                "active PlanningSession must keep decoded Module pinned"
            );
            assert!(session.finish().is_some());
            // Once the last PlanningSession ends, the Weak slot releases the Module.
            assert!(
                weak.upgrade().is_none(),
                "ending last PlanningSession must reclaim Module from ModuleSlot"
            );
        }
    }

    /// Opaque generated-code encoder. It preserves parameter order without
    /// exposing compiler argument enums or mutable ABI vectors to consumers.
    pub struct ArgsEncoder {
        inner: EncodedArgs,
    }

    impl ArgsEncoder {
        pub fn new() -> Self {
            Self {
                inner: EncodedArgs::new(),
            }
        }
        pub fn tensor(&mut self, tensor: &Tensor) {
            self.inner.push_tensor(tensor.inner().clone());
        }
        pub fn f32(&mut self, value: f32) {
            self.inner.push_scalar(EncodedScalar::from_f32(value));
        }
        pub fn f16(&mut self, value: F16) {
            self.inner.push_scalar(EncodedScalar::F16(value.to_bits()));
        }
        pub fn bf16(&mut self, value: BF16) {
            self.inner.push_scalar(EncodedScalar::BF16(value.to_bits()));
        }
        pub fn i32(&mut self, value: i32) {
            self.inner.push_scalar(EncodedScalar::I32(value));
        }
        pub fn u32(&mut self, value: u32) {
            self.inner.push_scalar(EncodedScalar::U32(value));
        }
        pub fn u64(&mut self, value: u64) {
            self.inner.push_scalar(EncodedScalar::U64(value));
        }
        pub fn bool(&mut self, value: bool) {
            self.inner.push_scalar(EncodedScalar::Bool(value));
        }
        pub fn index(&mut self, value: BigUint) {
            self.inner.push_scalar(EncodedScalar::Index(value));
        }
        pub fn range(&mut self, value: (BigUint, BigUint)) {
            self.inner.push_scalar(EncodedScalar::Range {
                start: value.0,
                end: value.1,
            });
        }
        pub fn finish(self) -> EncodedArgs {
            self.inner
        }
    }

    /// Generated-code encoder for caller-supplied native result tensors.
    pub struct OutputArgsEncoder {
        inner: EncodedOutputs,
    }

    impl OutputArgsEncoder {
        pub fn new() -> Self {
            Self {
                inner: EncodedOutputs::new(),
            }
        }
        pub fn tensor(&mut self, tensor: &mut Tensor) {
            self.inner.push_tensor(tensor.inner().clone());
        }
        pub fn finish(self) -> EncodedOutputs {
            self.inner
        }
    }

    pub struct WorkflowArgsEncoder {
        inner: EncodedWorkflowArgs,
    }

    impl WorkflowArgsEncoder {
        pub fn new() -> Self {
            Self {
                inner: EncodedWorkflowArgs::new(),
            }
        }
        pub fn shared_tensor(&mut self, tensor: WorkflowTensorRef<'_>) {
            match tensor {
                WorkflowTensorRef::External(tensor) => {
                    self.inner.push_external_tensor(tensor.inner().clone())
                }
                WorkflowTensorRef::Result(result) => self.inner.push_result_tensor(result.inner),
                WorkflowTensorRef::View(view) => self
                    .inner
                    .push_result_tensor_view(view.inner, view.operations.clone(), None),
            }
        }
        pub fn mutable_tensor(&mut self, tensor: WorkflowTensorMut<'_>) {
            match tensor {
                WorkflowTensorMut::External(tensor) => {
                    self.inner.push_external_tensor(tensor.inner().clone())
                }
                WorkflowTensorMut::Result(result) => self.inner.push_result_tensor(result.inner),
                WorkflowTensorMut::View(view) => self
                    .inner
                    .push_result_tensor_view(view.inner, view.operations.clone(), None),
            }
        }
        pub fn owned_tensor(&mut self, tensor: WorkflowTensorOwned<'_>) {
            match tensor.value {
                WorkflowTensorOwnedValue::External(tensor) => {
                    self.inner.push_external_tensor(tensor.inner().clone())
                }
                WorkflowTensorOwnedValue::Result(result) => {
                    self.inner.push_result_tensor(result.inner)
                }
            }
        }
        pub fn f32(&mut self, value: crate::Argument<f32>) {
            let value = value.value();
            self.inner.push_scalar(EncodedScalar::from_f32(value));
        }
        pub fn f16(&mut self, value: crate::Argument<F16>) {
            let value = value.value();
            self.inner.push_scalar(EncodedScalar::F16(value.to_bits()));
        }
        pub fn bf16(&mut self, value: crate::Argument<BF16>) {
            let value = value.value();
            self.inner.push_scalar(EncodedScalar::BF16(value.to_bits()));
        }
        pub fn i32(&mut self, value: crate::Argument<i32>) {
            let value = value.value();
            self.inner.push_scalar(EncodedScalar::I32(value));
        }
        pub fn u32(&mut self, value: crate::Argument<u32>) {
            let value = value.value();
            self.inner.push_scalar(EncodedScalar::U32(value));
        }
        pub fn u64(&mut self, value: crate::Argument<u64>) {
            let value = value.value();
            self.inner.push_scalar(EncodedScalar::U64(value));
        }
        pub fn bool(&mut self, value: crate::Argument<bool>) {
            let value = value.value();
            self.inner.push_scalar(EncodedScalar::Bool(value));
        }
        pub fn index(&mut self, value: BigUint) {
            self.inner.push_scalar(EncodedScalar::Index(value));
        }
        pub fn range(&mut self, value: (BigUint, BigUint)) {
            self.inner.push_scalar(EncodedScalar::Range {
                start: value.0,
                end: value.1,
            });
        }
        pub fn scalar_result<T>(&mut self, value: &WorkflowScalar<T>) {
            self.inner.push_result_scalar(value.inner)
        }
        pub fn finish(self) -> EncodedWorkflowArgs {
            self.inner
        }
    }

    pub fn take_workflow_tensor(results: &mut PendingWorkflowResults) -> WorkflowTensor {
        WorkflowTensor {
            inner: results.take(),
        }
    }

    pub fn take_workflow_scalar<T>(results: &mut PendingWorkflowResults) -> WorkflowScalar<T> {
        WorkflowScalar {
            inner: results.take(),
            marker: std::marker::PhantomData,
        }
    }

    pub fn workflow_tensor_ref(value: WorkflowTensor) -> WorkflowResultRef {
        value.inner
    }
    pub fn workflow_scalar_ref<T>(value: WorkflowScalar<T>) -> WorkflowResultRef {
        value.inner
    }

    /// Prepare `E` on `charges`' device, a feedback preparation's trials
    /// allocated through `charges`.
    pub fn prepare<E: Entry>(
        charges: &Charges,
        options: PreparationOptions,
        elements: &[(&str, Element)],
    ) -> Result<Kernel<E>, LoadError> {
        let bindings = elements.iter().fold(
            seismic_lang::entry::ElementBindings::new(),
            |bindings, (name, element)| bindings.bind(name, element.id()),
        );
        Kernel::prepare(charges, options, bindings)
    }

    /// Start a feedback preparation of `E` on `charges`' device, its trials
    /// allocated through `charges`.
    pub fn start_feedback<'device, E: Entry>(
        charges: &'device Charges,
        precision: PrecisionPolicy,
        options: FeedbackOptions,
        elements: &[(&str, Element)],
    ) -> Result<(FeedbackPreparation<'device, E>, Kernel<E>), LoadError> {
        let bindings = elements.iter().fold(
            seismic_lang::entry::ElementBindings::new(),
            |bindings, (name, element)| bindings.bind(name, element.id()),
        );
        FeedbackPreparation::start(charges, precision, options, bindings)
    }

    fn element_bindings(elements: &[(&str, Element)]) -> seismic_lang::entry::ElementBindings {
        elements.iter().fold(
            seismic_lang::entry::ElementBindings::new(),
            |bindings, (name, element)| bindings.bind(name, element.id()),
        )
    }

    pub fn bound_entry<E: Entry>(
        elements: &[(&'static str, Element)],
        cpu: Option<&'static native_cpu::CpuNativeKernels>,
    ) -> super::BoundEntry<E> {
        super::BoundEntry {
            elements: elements.to_vec(),
            cpu,
            entry: std::marker::PhantomData,
        }
    }

    pub fn prepare_native<E: Entry>(
        device: &Device,
        specialization: &NativeSpecialization,
        elements: &[(&str, Element)],
        cpu: Option<&'static native_cpu::CpuNativeKernels>,
    ) -> Result<NativeKernel<E>, LoadError> {
        super::record(|| {
            super::KernelRequest::new(device.backend(), E::NAME, elements, specialization)
        });
        NativeKernel::prepare(
            device,
            specialization.clone(),
            element_bindings(elements),
            cpu,
        )
    }

    /// Whether preparation on a `backend` device takes `specialization` at
    /// `elements`, decided without a device by the checks preparation makes
    /// of the declaration (`seismic_runtime::native::admission`).
    pub fn admit_native<E: Entry>(
        backend: BackendName,
        specialization: &NativeSpecialization,
        elements: &[(&str, Element)],
        cpu: Option<&'static native_cpu::CpuNativeKernels>,
    ) -> Result<NativeAdmission, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        Ok(seismic_runtime::native::admission(
            module.checked(),
            entry.id(),
            &element_bindings(elements),
            backend,
            specialization.clone(),
            cpu,
        ))
    }

    /// The checked native implementation of an entry for a backend, without
    /// opening a device: its declaration-level facts (statics, parameters,
    /// constraint, whether one is declared). Its expressions may read the
    /// bound elements (`operands(W)`, `form(W, NAME)`), so evaluating them,
    /// and enumerating or validating configurations where `where` reads
    /// them, takes [`native_implementation_at`].
    pub fn native_implementation_for_backend<E: Entry>(
        backend: BackendName,
    ) -> Result<Option<NativeImplementation>, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        Ok(module
            .checked()
            .native_implementation(entry.id(), backend)
            .cloned())
    }

    /// The checked native implementation of an entry for a backend at
    /// element bindings `elements`, every element read substituted: the
    /// declaration a request of these bindings prepares, evaluable without a
    /// device. Metadata-only assessment inspects the same declaration that
    /// execution later prepares.
    pub fn native_implementation_at<E: Entry>(
        backend: BackendName,
        elements: &[(&str, Element)],
    ) -> Result<Option<Arc<NativeImplementation>>, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        Ok(module
            .checked()
            .native_implementation_at(entry.id(), backend, &element_bindings(elements))
            .cloned()
            .map(Arc::new))
    }

    /// Resolve one metadata graph call from one checked entry and one set of
    /// element bindings. The graph still validates every argument edge and
    /// Seismic still places its storage when the graph seals.
    pub enum CheckedNativeGraphCall {
        Checked {
            implementation: NativeImplementation,
            parameters: Vec<Option<NativeTensorMetadata>>,
            results: Vec<Option<NativeTensorMetadata>>,
        },
        Unsupported(String),
    }

    /// A checked entry and its backend declaration resolved once for a graph
    /// resource template. Numeric dimensions can then be evaluated without
    /// repeating module resolution or element monomorphization.
    #[derive(Clone)]
    pub struct NativeGraphCheckedEntry {
        shapes: Arc<seismic_lang::entry::CompiledEntryShapes>,
        /// The module's declaration at these element bindings (its element
        /// reads substituted, `native_implementation_at`), shared via `Arc`
        /// so `CheckedModule` can drop after planning completes.
        implementation: Arc<NativeImplementation>,
        /// The lengths of the vectors a sealed node calling the entry holds.
        sealed_node: seismic_runtime::native::graph::SealedNodeShape,
        /// The bound element representations `(parameter_name, repr_name)`.
        elements: Arc<[(String, String)]>,
    }

    impl NativeGraphCheckedEntry {
        pub fn bind<E: Entry>(
            backend: BackendName,
            elements: &[(&str, Element)],
        ) -> Result<Result<Self, String>, CheckedBundleError> {
            let module = E::module()?;
            Self::bind_module::<E>(&module, backend, elements)
        }

        pub(super) fn bind_in<E: Entry>(
            caches: &crate::PlanningCaches,
            backend: BackendName,
            elements: &[(&str, Element)],
        ) -> Result<Result<Self, String>, CheckedBundleError> {
            let module = E::module()?;
            crate::pin_module_in_caches(caches, &module);
            Self::bind_module::<E>(&module, backend, elements)
        }

        fn bind_module<E: Entry>(
            module: &Module,
            backend: BackendName,
            elements: &[(&str, Element)],
        ) -> Result<Result<Self, String>, CheckedBundleError> {
            let entry = E::resolve(module)?;
            let bindings = element_bindings(elements);
            let Some(implementation) = module
                .checked()
                .native_implementation_at(entry.id(), backend, &bindings)
                .cloned()
                .map(Arc::new)
            else {
                return Ok(Err(format!(
                    "`{}` has no native implementation for `{}`",
                    E::NAME,
                    backend.as_str()
                )));
            };
            let (schema, shapes) = match module.entry_contract(entry.id(), &bindings) {
                Ok(contract) => contract,
                Err(error) => return Ok(Err(error.to_string())),
            };
            let element_names: Arc<[(String, String)]> = elements
                .iter()
                .map(|(name, element)| ((*name).to_owned(), element.name().to_owned()))
                .collect();
            Ok(Ok(Self {
                shapes,
                sealed_node: seismic_runtime::native::graph::SealedNodeShape::of(
                    &schema,
                    &implementation,
                ),
                implementation,
                elements: element_names,
            }))
        }

        pub fn implementation(&self) -> &NativeImplementation {
            &self.implementation
        }

        pub fn elements(&self) -> &[(String, String)] {
            &self.elements
        }

        pub(crate) fn sealed_node(&self) -> &seismic_runtime::native::graph::SealedNodeShape {
            &self.sealed_node
        }

        /// The identity of the entry and element bindings this contract
        /// checks: contracts share the module's one shape table for them.
        pub(crate) fn identity(&self) -> usize {
            Arc::as_ptr(&self.shapes) as usize
        }

        /// The entry dimensions a tensor parameter's checked shape reads.
        pub fn parameter_dimensions(&self, name: &str) -> Result<Vec<&str>, String> {
            self.shapes
                .parameter_dimensions(name)
                .map_err(|error| error.to_string())
        }

        /// The entry dimensions a tensor result's checked shape reads.
        pub fn result_dimensions(&self, ordinal: usize) -> Result<Vec<&str>, String> {
            self.shapes
                .result_dimensions(ordinal)
                .map_err(|error| error.to_string())
        }

        pub fn result_count(&self) -> usize {
            self.shapes.result_count()
        }

        /// `tensor`'s canonical bytes as a function of the dimensions
        /// `varying` (in their order), every other dimension fixed at
        /// `dimensions` (`CompiledEntryShapes::bound`).
        pub(crate) fn bound_bytes(
            &self,
            tensor: seismic_lang::entry::TensorSlot<'_>,
            dimensions: &[(&str, u64)],
            varying: &[&str],
        ) -> Result<impl Fn(&[u64]) -> Result<u64, String> + Send + Sync + 'static, String> {
            let bound = self
                .shapes
                .bound(tensor, dimensions, varying)
                .map_err(|error| error.to_string())?;
            Ok(move |values: &[u64]| {
                bound
                    .at(values)
                    .map_err(|error| error.to_string())
                    .and_then(tensor_metadata)
                    .map(|metadata| metadata.canonical_bytes)
            })
        }

        pub fn result(
            &self,
            ordinal: usize,
            dimensions: &[(&str, u64)],
        ) -> Result<NativeTensorMetadata, String> {
            self.shapes
                .result_shape(ordinal, dimensions)
                .map_err(|error| error.to_string())
                .and_then(tensor_metadata)
        }

        pub fn parameter(
            &self,
            name: &str,
            dimensions: &[(&str, u64)],
        ) -> Result<NativeTensorMetadata, String> {
            self.shapes
                .parameter_shape(name, dimensions)
                .map_err(|error| error.to_string())
                .and_then(tensor_metadata)
        }

        pub fn shapes(
            &self,
            dimensions: &[(&str, u64)],
        ) -> Result<
            (
                Vec<Option<NativeTensorMetadata>>,
                Vec<Option<NativeTensorMetadata>>,
            ),
            String,
        > {
            let (parameters, results) = self
                .shapes
                .all_shapes(dimensions)
                .map_err(|error| error.to_string())?;
            let parameters = parameters
                .into_iter()
                .map(|shape| shape.map(tensor_metadata).transpose())
                .collect::<Result<Vec<_>, _>>()?;
            let results = results
                .into_iter()
                .map(|shape| shape.map(tensor_metadata).transpose())
                .collect::<Result<Vec<_>, _>>()?;
            Ok((parameters, results))
        }
    }

    fn tensor_metadata(
        shape: seismic_lang::entry::CheckedTensorShape,
    ) -> Result<NativeTensorMetadata, String> {
        let element = Element(shape.representation);
        let canonical_bytes = element
            .canonical_byte_len(&shape.extents)
            .map_err(|error| error.to_string())?;
        Ok(NativeTensorMetadata {
            element,
            extents: shape.extents,
            canonical_bytes,
        })
    }

    pub fn checked_native_graph_call<E: Entry>(
        backend: BackendName,
        elements: &[(&str, Element)],
        dimensions: &[(&str, u64)],
    ) -> Result<CheckedNativeGraphCall, CheckedBundleError> {
        let _session = crate::PlanningSession::begin();
        let checked = match NativeGraphCheckedEntry::bind::<E>(backend, elements)? {
            Ok(checked) => checked,
            Err(reason) => return Ok(CheckedNativeGraphCall::Unsupported(reason)),
        };
        let (parameters, results) = match checked.shapes(dimensions) {
            Ok(shapes) => shapes,
            Err(reason) => return Ok(CheckedNativeGraphCall::Unsupported(reason)),
        };
        Ok(CheckedNativeGraphCall::Checked {
            implementation: (*checked.implementation).clone(),
            parameters,
            results,
        })
    }

    /// Check an entry's exact element bindings with the same checked-module
    /// operation used by native preparation, without opening a device or
    /// forming backend code. A successful check proves the semantic binding,
    /// not that a backend compiler can form the native implementation.
    pub fn checked_native_binding<E: Entry>(
        backend: BackendName,
        elements: &[(&str, Element)],
    ) -> Result<NativeBindingCheck, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        if module
            .checked()
            .native_implementation(entry.id(), backend)
            .is_none()
        {
            return Ok(NativeBindingCheck::Unsupported(format!(
                "`{}` has no native implementation for `{}`",
                E::NAME,
                backend.as_str()
            )));
        }
        Ok(module
            .checked()
            .entry(entry.id(), &element_bindings(elements))
            .map(|_| NativeBindingCheck::AcceptedByCheckedEntry)
            .unwrap_or_else(|error| NativeBindingCheck::Unsupported(error.to_string())))
    }

    /// Resolve one native graph port from the checked entry and registry,
    /// without opening a device or preparing a native kernel. This checks a
    /// port's semantic shape and canonical storage, not graph liveness or
    /// backend formation.
    pub fn checked_native_tensor_parameter<E: Entry>(
        backend: BackendName,
        elements: &[(&str, Element)],
        parameter: &str,
        dimensions: &[(&str, u64)],
    ) -> Result<NativeTensorParameterCheck, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        if module
            .checked()
            .native_implementation(entry.id(), backend)
            .is_none()
        {
            return Ok(NativeTensorParameterCheck::Unsupported(format!(
                "`{}` has no native implementation for `{}`",
                E::NAME,
                backend.as_str()
            )));
        }
        let logical = match module
            .checked()
            .entry(entry.id(), &element_bindings(elements))
        {
            Ok(logical) => logical,
            Err(error) => return Ok(NativeTensorParameterCheck::Unsupported(error.to_string())),
        };
        let shape = match logical.tensor_parameter_shape(parameter, dimensions) {
            Ok(shape) => shape,
            Err(error) => return Ok(NativeTensorParameterCheck::Unsupported(error.to_string())),
        };
        let element = Element(shape.representation);
        let canonical_bytes = match element.canonical_byte_len(&shape.extents) {
            Ok(bytes) => bytes,
            Err(error) => return Ok(NativeTensorParameterCheck::Unsupported(error.to_string())),
        };
        Ok(NativeTensorParameterCheck::Checked(NativeTensorMetadata {
            element,
            extents: shape.extents,
            canonical_bytes,
        }))
    }

    /// Resolve checked result storage for a native entry at exact dimensions.
    /// This does not account for the result's graph lifetime or placement.
    pub fn checked_native_tensor_results<E: Entry>(
        backend: BackendName,
        elements: &[(&str, Element)],
        dimensions: &[(&str, u64)],
    ) -> Result<NativeTensorResultsCheck, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        if module
            .checked()
            .native_implementation(entry.id(), backend)
            .is_none()
        {
            return Ok(NativeTensorResultsCheck::Unsupported(format!(
                "`{}` has no native implementation for `{}`",
                E::NAME,
                backend.as_str()
            )));
        }
        let logical = match module
            .checked()
            .entry(entry.id(), &element_bindings(elements))
        {
            Ok(logical) => logical,
            Err(error) => return Ok(NativeTensorResultsCheck::Unsupported(error.to_string())),
        };
        let shapes = match logical.tensor_result_shapes(dimensions) {
            Ok(shapes) => shapes,
            Err(error) => return Ok(NativeTensorResultsCheck::Unsupported(error.to_string())),
        };
        let mut results = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let Some(shape) = shape else {
                results.push(None);
                continue;
            };
            let element = Element(shape.representation);
            let canonical_bytes = match element.canonical_byte_len(&shape.extents) {
                Ok(bytes) => bytes,
                Err(error) => {
                    return Ok(NativeTensorResultsCheck::Unsupported(error.to_string()));
                }
            };
            results.push(Some(NativeTensorMetadata {
                element,
                extents: shape.extents,
                canonical_bytes,
            }));
        }
        Ok(NativeTensorResultsCheck::Checked(results))
    }

    /// Parameter shapes in checked schema order, for a metadata graph node.
    /// Scalar parameters have no tensor descriptor.
    pub fn checked_native_tensor_parameters<E: Entry>(
        backend: BackendName,
        elements: &[(&str, Element)],
        dimensions: &[(&str, u64)],
    ) -> Result<NativeTensorResultsCheck, CheckedBundleError> {
        use seismic_lang::entry::ParameterKind;

        let module = E::module()?;
        let entry = E::resolve(&module)?;
        if module
            .checked()
            .native_implementation(entry.id(), backend)
            .is_none()
        {
            return Ok(NativeTensorResultsCheck::Unsupported(format!(
                "`{}` has no native implementation for `{}`",
                E::NAME,
                backend.as_str()
            )));
        }
        let logical = match module
            .checked()
            .entry(entry.id(), &element_bindings(elements))
        {
            Ok(logical) => logical,
            Err(error) => return Ok(NativeTensorResultsCheck::Unsupported(error.to_string())),
        };
        let mut parameters = Vec::with_capacity(logical.schema().parameters().len());
        for parameter in logical.schema().parameters() {
            if !matches!(&parameter.kind, ParameterKind::Tensor { .. }) {
                parameters.push(None);
                continue;
            }
            let shape = match logical.tensor_parameter_shape(&parameter.name, dimensions) {
                Ok(shape) => shape,
                Err(error) => {
                    return Ok(NativeTensorResultsCheck::Unsupported(error.to_string()));
                }
            };
            let element = Element(shape.representation);
            let canonical_bytes = match element.canonical_byte_len(&shape.extents) {
                Ok(bytes) => bytes,
                Err(error) => {
                    return Ok(NativeTensorResultsCheck::Unsupported(error.to_string()));
                }
            };
            parameters.push(Some(NativeTensorMetadata {
                element,
                extents: shape.extents,
                canonical_bytes,
            }));
        }
        Ok(NativeTensorResultsCheck::Checked(parameters))
    }

    /// The checked native implementation of an entry for a device's
    /// backend, bound on the device as preparation binds it
    /// (`seismic_runtime::native::on_device`): every `device.NAME` it reads
    /// is the device's value, and on a CPU it holds Seismic's worker and
    /// tier parameters.
    pub fn native_implementation<E: Entry>(
        device: &Device,
    ) -> Result<Option<OnDevice>, CheckedBundleError> {
        Ok(native_implementation_for_backend::<E>(device.backend())?
            .map(|implementation| seismic_runtime::native::on_device(device.inner(), implementation)))
    }

    /// The entry's native implementation at element bindings `elements` as
    /// the opened device offers it (`seismic_runtime::native::offered`): the
    /// declaration whose configurations preparation forms, its defaults the
    /// ones preparation takes.
    pub fn native_offered<E: Entry>(
        device: &Device,
        elements: &[(&str, Element)],
    ) -> Result<Option<OnDevice>, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        Ok(seismic_runtime::native::offered(
            device.inner(),
            module.checked(),
            entry.id(),
            &element_bindings(elements),
        ))
    }

    /// The entry's default specialization at `statics` as the opened device
    /// offers its implementation, including Seismic-owned CPU workers and ISA
    /// tier. `None` when the backend has no implementation or nothing is
    /// admissible at `statics`.
    pub fn native_default_specialization<E: Entry>(
        device: &Device,
        statics: &NativeSpecialization,
        elements: &[(&str, Element)],
    ) -> Result<Option<NativeSpecialization>, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        Ok(seismic_runtime::native::default_specialization(
            device.inner(),
            module.checked(),
            entry.id(),
            &element_bindings(elements),
            statics,
        ))
    }

    /// The numerical validation reference specialization at `statics` as
    /// `device` offers its implementation.
    pub fn native_reference_specialization<E: Entry>(
        device: &Device,
        statics: &NativeSpecialization,
        elements: &[(&str, Element)],
    ) -> Result<Option<NativeSpecialization>, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        Ok(seismic_runtime::native::reference_specialization(
            device.inner(),
            module.checked(),
            entry.id(),
            &element_bindings(elements),
            statics,
        ))
    }

    /// Validate a native choice against the opened device's complete
    /// parameter domain at element bindings `elements`, as preparation takes
    /// it: Seismic-owned CPU workers and ISA tier as the choice gives them,
    /// at their defaults where it leaves them unset.
    pub fn native_specialization_valid<E: Entry>(
        device: &Device,
        specialization: &NativeSpecialization,
        elements: &[(&str, Element)],
    ) -> Result<bool, CheckedBundleError> {
        let module = E::module()?;
        let entry = E::resolve(&module)?;
        Ok(seismic_runtime::native::specialization_valid(
            device.inner(),
            module.checked(),
            entry.id(),
            &element_bindings(elements),
            specialization,
        ))
    }

    /// Digest of the entry's implementation for `device`'s backend at these
    /// bindings and static values, for keying stored tuning results.
    pub fn digest_native<E: Entry>(
        device: &Device,
        statics: &NativeSpecialization,
        elements: &[(&str, Element)],
        cpu: Option<&'static native_cpu::CpuNativeKernels>,
    ) -> Result<String, TuneError> {
        let module = E::module().map_err(|error| TuneError::Declaration(error.to_string()))?;
        let entry =
            E::resolve(&module).map_err(|error| TuneError::Declaration(error.to_string()))?;
        seismic_runtime::native::tune::implementation_digest(
            device.inner(),
            module.checked(),
            entry.id(),
            &element_bindings(elements),
            statics,
            cpu,
        )
    }

    pub fn tune_native<E: Entry>(
        charges: &Charges,
        statics: &NativeSpecialization,
        elements: &[(&str, Element)],
        cpu: Option<&'static native_cpu::CpuNativeKernels>,
        points: &mut dyn PointSource<'_, E>,
        validation: NumericalRequirement,
        strategy: Strategy,
    ) -> Result<TuningResult, TuneError> {
        let module = E::module().map_err(|error| TuneError::Declaration(error.to_string()))?;
        let entry =
            E::resolve(&module).map_err(|error| TuneError::Declaration(error.to_string()))?;
        seismic_runtime::native::tune::tune(seismic_runtime::native::tune::TuneRequest {
            charges: charges.inner(),
            module: module.checked_arc(),
            entry: entry.id(),
            bindings: element_bindings(elements),
            statics: statics.clone(),
            cpu,
            points: &mut TypedPoints(points),
            validation,
            strategy,
        })
    }

    /// Open the search of the tuning unit of `E` at `statics` on `charges`'
    /// device, what it allocates charged to them.
    pub fn search_native<'a, E: Entry>(
        charges: &Charges,
        statics: &NativeSpecialization,
        elements: &[(&str, Element)],
        cpu: Option<&'static native_cpu::CpuNativeKernels>,
        validation: NumericalRequirement,
    ) -> Result<NativeSearch<'a, E>, TuneError> {
        let module = E::module().map_err(|error| TuneError::Declaration(error.to_string()))?;
        let entry =
            E::resolve(&module).map_err(|error| TuneError::Declaration(error.to_string()))?;
        Ok(NativeSearch {
            inner: seismic_runtime::native::tune::UnitSearch::open(
                seismic_runtime::native::tune::UnitRequest {
                    charges: charges.inner(),
                    module: module.checked_arc(),
                    entry: entry.id(),
                    bindings: element_bindings(elements),
                    statics: statics.clone(),
                    cpu,
                    validation,
                },
            )?,
            entry: std::marker::PhantomData,
        })
    }

    fn tensor_result(inner: Arc<seismic_runtime::api::tensor::TensorInner>) -> Tensor {
        Tensor { inner }
    }

    pub fn take_tensor(results: &mut DecodedResults) -> Tensor {
        let inner = results.take_tensor();
        tensor_result(inner)
    }

    macro_rules! scalar_result {
        ($name:ident, $variant:ident, $ty:ty, $map:expr) => {
            pub fn $name(results: &mut DecodedResults) -> $ty {
                match results.take_scalar() {
                    ArgumentValue::$variant(value) => ($map)(value),
                    _ => panic!("generated result schema disagrees with prepared kernel"),
                }
            }
        };
    }
    scalar_result!(take_f32, F32, f32, |value| value);
    scalar_result!(take_f16, F16, F16, F16::from_bits);
    scalar_result!(take_bf16, BF16, BF16, BF16::from_bits);
    scalar_result!(take_i32, I32, i32, |value| value);
    scalar_result!(take_u32, U32, u32, |value| value);
    scalar_result!(take_u64, U64, u64, |value| value);
    scalar_result!(take_bool, Bool, bool, |value| value);
    scalar_result!(take_index, Index, BigUint, |value| value);

    pub fn take_range(results: &mut DecodedResults) -> (BigUint, BigUint) {
        match results.take_scalar() {
            ArgumentValue::Range { start, end } => (start, end),
            _ => panic!("generated result schema disagrees with prepared kernel"),
        }
    }

    enum ModuleSlotState {
        Empty,
        Loading(Arc<OnceLock<Result<Arc<Module>, CheckedBundleError>>>),
        Loaded(std::sync::Weak<Module>),
    }

    /// Weak static cache for a generated bundle's decoded [`Module`].
    ///
    /// Decodes on demand under per-slot singleflight so concurrent threads
    /// hitting a cold slot never decode the same bundle concurrently. Stays
    /// resident for the lifetime of any active [`crate::PlanningSession`] wave
    /// (which holds strong `Arc<Module>` pins inside `PlanningCaches`). When
    /// the last active planning session ends, those pins drop and the
    /// `CheckedModule` ASTs, `entry_contracts`, and bound declarations are
    /// reclaimed automatically. Any one-off lookup outside a planning session
    /// holds its `Arc<Module>` only for the call's duration and never leaks
    /// permanently.
    pub struct ModuleSlot {
        state: std::sync::RwLock<ModuleSlotState>,
    }

    impl Default for ModuleSlot {
        fn default() -> Self {
            Self::new()
        }
    }

    impl ModuleSlot {
        pub const fn new() -> Self {
            Self {
                state: std::sync::RwLock::new(ModuleSlotState::Empty),
            }
        }
    }

    fn module_from_slot(
        slot: &ModuleSlot,
        decode: impl FnOnce() -> Result<seismic_lang::checked::CheckedModule, CheckedBundleError>,
    ) -> Result<Arc<Module>, CheckedBundleError> {
        {
            let guard = slot.state.read().expect("module slot poisoned");
            if let ModuleSlotState::Loaded(weak) = &*guard {
                if let Some(module) = weak.upgrade() {
                    drop(guard);
                    crate::pin_module_in_active_planning(&module);
                    return Ok(module);
                }
            }
        }
        let inflight = {
            let mut guard = slot.state.write().expect("module slot poisoned");
            match &*guard {
                ModuleSlotState::Loaded(weak) => {
                    if let Some(module) = weak.upgrade() {
                        drop(guard);
                        crate::pin_module_in_active_planning(&module);
                        return Ok(module);
                    }
                    let inflight = Arc::new(OnceLock::new());
                    *guard = ModuleSlotState::Loading(Arc::clone(&inflight));
                    inflight
                }
                ModuleSlotState::Empty => {
                    let inflight = Arc::new(OnceLock::new());
                    *guard = ModuleSlotState::Loading(Arc::clone(&inflight));
                    inflight
                }
                ModuleSlotState::Loading(existing) => Arc::clone(existing),
            }
        };
        let result = inflight
            .get_or_init(|| decode().map(|checked| Arc::new(Module::new(checked))))
            .clone();
        {
            let mut guard = slot.state.write().expect("module slot poisoned");
            if matches!(&*guard, ModuleSlotState::Loading(current) if Arc::ptr_eq(current, &inflight))
            {
                *guard = match &result {
                    Ok(module) => ModuleSlotState::Loaded(Arc::downgrade(module)),
                    Err(_) => ModuleSlotState::Empty,
                };
            }
        }
        if let Ok(module) = &result {
            crate::pin_module_in_active_planning(module);
        }
        result
    }

    pub fn module_from_bundle(
        slot: &'static ModuleSlot,
        bytes: &'static [u8],
    ) -> Result<Arc<Module>, CheckedBundleError> {
        module_from_slot(slot, || seismic_lang::bundle::decode_checked_bundle(bytes))
    }
}

/// Checked dynamic integration for runtime-discovered functions.
pub mod dynamic;

/// Numerical policy values shared by every host language.
pub mod precision {
    pub use seismic_compiler::numerics::PolicyIdentity;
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


