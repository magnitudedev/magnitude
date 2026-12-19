//! The single backend-generic preparation and synchronous invocation driver.
//! Planning ends at `PreparedKernel`; this module validates public arguments,
//! evaluates a selected executable, owns storage, and executes its typed schedule.

use crate::completion::DeviceCompletion;
use crate::api::kernel::{
    DecodedResults, DecodedValue, EncodedArgs, EncodedWorkflowArgs, EncodedWorkflowArgument,
    PendingWorkflowResults, PrepareError, WorkflowTensorArgument,
};
use crate::api::tensor::TensorInner;
use crate::api::CallError;
use crate::memory::DeviceStores;
use crate::native::NativeQueue;
use crate::resources::{AdmissionDomain, AdmittedResources, PersistentTable};
use crate::telemetry::{self, hex, key_bool, key_str, key_u64, Timed};
use opentelemetry::KeyValue;
use seismic_compiler::errors::{ExecutionError, InvocationError};
use seismic_compiler::evaluation::AnalyticalEvaluationContext;
use seismic_compiler::executable::{
    execute_variant, DeviceService, ExecutableResultBinding, ExecutableVariant, NativeExecutor,
    RuntimeBuffer,
};
use seismic_compiler::executable::{ExecutableAllocationKind, ExecutableGlobalAllocationKind};
use seismic_compiler::feedback::{
    EvaluationMethod, FeedbackPreparation, FeedbackReport, PreparationOptions,
};
use seismic_compiler::numerics::PolicyIdentity;
use seismic_compiler::prepared::{
    validate_invocation, ArgumentValue, DeviceIdentity, PreparedKernel,
};
use seismic_compiler::target::CompilerRegistry;
use seismic_compiler::{
    prepare_analytically, OptimizationCompletion, PlanningBudget, PreparationBudget,
};
use seismic_lang::checked::CheckedModule;
use seismic_lang::entry::{CallSchema, ElementBindings, LogicalEntry, ParameterKind};
use seismic_lang::expr::compiled::InvocationValues;
use seismic_lang::expr::SymbolValue;
use seismic_lang::ids::{EntryId, ModuleHash, RepresentationId, StableEntryId};
use seismic_lang::precision::PrecisionPolicy;
use seismic_lang::registry;
use seismic_native_target::{DeviceDescription, TargetFamily};
use std::any::Any;
use std::borrow::Borrow;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

pub(crate) type Service<T, E> = <E as NativeExecutor<T>>::Device;
pub(crate) type Buffer<T, E> = <Service<T, E> as DeviceService<T>>::Buffer;
pub(crate) type Writable<T, E> = <Service<T, E> as DeviceService<T>>::Writable;

static NEXT_DEVICE: AtomicU64 = AtomicU64::new(1);
static NEXT_ALLOCATION: AtomicU64 = AtomicU64::new(1);
static NEXT_PREPARED: AtomicU64 = AtomicU64::new(1);

pub(crate) fn fresh_allocation_identity() -> u64 {
    NEXT_ALLOCATION.fetch_add(1, Ordering::Relaxed)
}

/// The identity of a newly opened device, unique in the process.
pub(crate) fn fresh_device_identity() -> DeviceIdentity {
    DeviceIdentity(NEXT_DEVICE.fetch_add(1, Ordering::Relaxed))
}

fn admitted<T>(value: Result<T, seismic_lang::expr::EvalError>) -> T {
    value.unwrap_or_else(|error| panic!("PreparedKernel coverage invariant violated: admitted evaluator was not total: {error:?}"))
}

/// How a device's analytical context is opened, on its first use: with
/// what the backend forms its probes through, where it forms any.
pub(crate) type AnalyticalLoader<T, E> = Box<
    dyn Fn(
            &Service<T, E>,
            &E,
            Arc<DeviceDescription<T>>,
        ) -> Result<AnalyticalEvaluationContext<T>, seismic_compiler::errors::TargetError>
        + Send
        + Sync,
>;

pub(crate) struct Opened<T, E>
where
    T: TargetFamily,
    E: NativeExecutor<T>,
{
    identity: DeviceIdentity,
    service: Arc<Service<T, E>>,
    device: Arc<DeviceDescription<T>>,
    executor: E,
    compiler_registry: &'static CompilerRegistry<T>,
    /// The analytical context, or why it could not be opened: opened once
    /// for the open device ([`Opened::analytical`]).
    analytical: std::sync::OnceLock<
        Result<AnalyticalEvaluationContext<T>, seismic_compiler::errors::TargetError>,
    >,
    analytical_loader: AnalyticalLoader<T, E>,
    cache: Mutex<HashMap<PreparationKey, Weak<Prepared<T, E>>>>,
    /// Its ledgers.
    memory: Arc<DeviceStores>,
    admission: AdmissionDomain,
}

#[derive(PartialEq, Eq, Hash)]
struct PreparationKey {
    module: ModuleHash,
    entry: StableEntryId,
    bindings: Vec<(String, RepresentationId)>,
    policy: PolicyIdentity,
    evaluation: [u8; 32],
}

impl<T, E> Opened<T, E>
where
    T: TargetFamily,
    E: NativeExecutor<T>,
{
    pub(crate) fn new(
        service: Service<T, E>,
        executor: E,
        compiler_registry: &'static CompilerRegistry<T>,
        device: Arc<DeviceDescription<T>>,
        analytical_loader: impl Fn(
                &Service<T, E>,
                &E,
                Arc<DeviceDescription<T>>,
            ) -> Result<AnalyticalEvaluationContext<T>, seismic_compiler::errors::TargetError>
            + Send
            + Sync
            + 'static,
        memory: Arc<DeviceStores>,
    ) -> Self {
        Self {
            identity: fresh_device_identity(),
            service: Arc::new(service),
            device,
            executor,
            compiler_registry,
            analytical: std::sync::OnceLock::new(),
            analytical_loader: Box::new(analytical_loader),
            cache: Mutex::new(HashMap::new()),
            memory,
            admission: AdmissionDomain::new(),
        }
    }
    /// The device's analytical context, opened by the first analytical
    /// preparation that needs it, once for the open device: a profile whose
    /// probes did not qualify is not measured again by every preparation.
    /// An executor is open while a handle of it lives (`devices::catalog`),
    /// and a load holds its devices until it ends, so the next load opens
    /// the executor again and measures its profile again.
    fn analytical(
        &self,
    ) -> Result<&AnalyticalEvaluationContext<T>, seismic_compiler::errors::TargetError> {
        self.analytical
            .get_or_init(|| {
                let context =
                    (self.analytical_loader)(&self.service, &self.executor, self.device.clone())?;
                assert!(
                    context.is_bound_to(&self.device),
                    "analytical context belongs to another device"
                );
                Ok(context)
            })
            .as_ref()
            .map_err(Clone::clone)
    }
    pub(crate) fn identity(&self) -> DeviceIdentity {
        self.identity
    }
    pub(crate) fn device_description(&self) -> &DeviceDescription<T> {
        &self.device
    }
    pub(crate) fn executor(&self) -> &E {
        &self.executor
    }
    pub(crate) fn begin_submission(&self) -> Result<E::Submission, ExecutionError> {
        self.executor.begin_submission()
    }
    pub(crate) fn service(&self) -> &Service<T, E> {
        &self.service
    }
    pub(crate) fn service_arc(&self) -> Arc<Service<T, E>> {
        self.service.clone()
    }
    fn cache(&self) -> MutexGuard<'_, HashMap<PreparationKey, Weak<Prepared<T, E>>>> {
        self.cache
            .lock()
            .expect("Opened preparation-cache lock poisoned while mutating private cache state")
    }
    /// Charge `bytes` as `charge` says and allocate them in the first of
    /// its kinds, ordered by `access`'s hazard domain where given (a slab
    /// its address table's, or a table that of the storage its slabs view),
    /// otherwise by a domain of its own. These backends allocate in exactly
    /// the kind asked (`DeviceService::allocate`), never moving on to
    /// another.
    pub(crate) fn allocate_contract(
        self: &Arc<Self>,
        charge: crate::memory::AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let crate::memory::AllocationCharge { entry, kinds } = charge;
        let kind = kinds[0];
        allocate_in(self.allocation_limits(), &self.memory, bytes, alignment, access, || {
            Ok((kind, buffer_storage::<T, E>(&self.service, self.service.allocate(kind, bytes, alignment, entry)?)))
        })
    }

    /// One block of a granule pool (`crate::pool`) of `bytes` of `kind`,
    /// which `make` allocates with the backend's block allocator (one
    /// native allocation, never sub-allocated, every page backed and
    /// reading zero, charged exactly to its entry and returned to the OS or
    /// driver when dropped), in `access`'s hazard domain.
    pub(crate) fn allocate_block(
        &self,
        kind: u32,
        bytes: u64,
        access: Arc<AccessGroup>,
        make: impl FnOnce(&Service<T, E>) -> Result<Writable<T, E>, ExecutionError>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        self.allocation_limits().admit_bytes(bytes)?;
        let block = make(&self.service)?;
        Ok(Allocation::new_in(
            fresh_allocation_identity(),
            bytes,
            self.memory.path_of(kind),
            buffer_storage::<T, E>(&self.service, block),
            Some(access),
        ))
    }

    fn allocation_limits(&self) -> AllocationLimits {
        let limits = self.device_description().limits();
        let natural_max = if limits.max_index_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << limits.max_index_bits) - 1
        };
        AllocationLimits {
            max_allocation_bytes: limits.max_allocation_bytes.min(natural_max),
            max_allocation_alignment: limits.max_allocation_alignment,
        }
    }

    pub(crate) fn allocate_read_only_storage_with(
        self: &Arc<Self>,
        bytes: u64,
        alignment: u64,
        make: impl FnOnce(&Service<T, E>) -> Result<Buffer<T, E>, ExecutionError>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        // The mapped memory is the host's, the backend's one kind.
        let kind = self.memory.kinds(seismic_topology::Contract::DeviceOnly)[0];
        allocate_in(self.allocation_limits(), &self.memory, bytes, alignment, None, || {
            let buffer = make(&self.service)?;
            let storage: Box<dyn Storage> = Box::new(ReadOnlyStorage::<T, E> {
                service: self.service.clone(),
                buffer,
            });
            Ok((kind, storage))
        })
    }
}

/// What one device admits for a single allocation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AllocationLimits {
    pub(crate) max_allocation_bytes: u64,
    pub(crate) max_allocation_alignment: u64,
}

impl AllocationLimits {
    /// Refuse an allocation spanning `bytes` at `alignment` beyond these
    /// limits.
    fn admit(&self, bytes: u64, alignment: u64) -> Result<(), ExecutionError> {
        self.admit_bytes(bytes)?;
        if !alignment.is_power_of_two() || alignment > self.max_allocation_alignment {
            return Err(ExecutionError::ConstructionContradiction(format!(
                "allocation alignment {alignment} exceeds target contract {}",
                self.max_allocation_alignment
            )));
        }
        Ok(())
    }

    /// Refuse an allocation of `bytes` beyond the single-allocation limit.
    pub(crate) fn admit_bytes(&self, bytes: u64) -> Result<(), ExecutionError> {
        if bytes > self.max_allocation_bytes {
            return Err(ExecutionError::AllocationCapacity {
                required: bytes.into(),
                available: self.max_allocation_bytes,
            });
        }
        Ok(())
    }
}

/// The backend-neutral allocation core: check `bytes` and `alignment`
/// against `limits` and form the storage with `make`, which charges its
/// entry exactly and names the kind it landed in; it lies along that
/// kind's access path in `memory`, ordered by `access`'s hazard domain
/// where given.
pub(crate) fn allocate_in(
    limits: AllocationLimits,
    memory: &DeviceStores,
    bytes: u64,
    alignment: u64,
    access: Option<Arc<AccessGroup>>,
    make: impl FnOnce() -> Result<(u32, Box<dyn Storage>), ExecutionError>,
) -> Result<Arc<Allocation>, ExecutionError> {
    limits.admit(bytes, alignment)?;
    let (kind, storage) = make()?;
    Ok(Allocation::new_in(fresh_allocation_identity(), bytes, memory.path_of(kind), storage, access))
}

pub(crate) fn capability_summaries<T: TargetFamily>(device: &DeviceDescription<T>) -> Vec<String> {
    registry::capabilities(T::NAME)
        .iter()
        .filter(|capability| device.supports_capability(capability.id))
        .map(|capability| format!("{}.{}", T::NAME.as_str(), capability.name))
        .collect()
}

pub(crate) fn opened_capability_summaries<T, E>(opened: &Opened<T, E>) -> Vec<String>
where
    T: TargetFamily,
    E: NativeExecutor<T>,
{
    capability_summaries(opened.device_description())
}

pub(crate) trait Storage: Send + Sync {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError>;
    fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError>;
    fn as_any(&self) -> &dyn Any;
    fn read_only(&self) -> bool {
        false
    }
    /// The host address of the storage's first byte where the host reads
    /// and writes it in place (`DeviceService::host_address`, and never for
    /// read-only storage), valid while the storage lives.
    fn host_address(&self) -> Option<std::ptr::NonNull<u8>>;
}

/// Storage the service allocated, which the host reads and writes.
struct TypedStorage<T: TargetFamily, E: NativeExecutor<T>> {
    service: Arc<Service<T, E>>,
    buffer: Writable<T, E>,
}

impl<T: TargetFamily, E: NativeExecutor<T>> Storage for TypedStorage<T, E> {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        self.service.read(self.buffer.borrow(), offset, into)
    }
    fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        self.service.write(&self.buffer, offset, bytes)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
        self.service.host_address(&self.buffer)
    }
}

/// Read-only mapped host memory: a buffer device work binds and the host
/// only reads, so it holds no writable form.
struct ReadOnlyStorage<T: TargetFamily, E: NativeExecutor<T>> {
    service: Arc<Service<T, E>>,
    buffer: Buffer<T, E>,
}

impl<T: TargetFamily, E: NativeExecutor<T>> Storage for ReadOnlyStorage<T, E> {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        self.service.read(&self.buffer, offset, into)
    }
    fn write(&self, _: u64, _: &[u8]) -> Result<(), ExecutionError> {
        Err(ExecutionError::SubmissionFailed(
            "write to read-only mapped storage".into(),
        ))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn read_only(&self) -> bool {
        true
    }
    fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
        None
    }
}

/// One physical allocation. Views share it, so access exclusion is allocation-wide.
pub(crate) struct Allocation {
    identity: u64,
    bytes: u64,
    /// Weak self-handle initialized via `Arc::new_cyclic` so any live
    /// `&Allocation` can yield a non-owning weak dependency or upgrade to a
    /// strong lease without extra heap allocations or ownership cycles.
    self_weak: Weak<Self>,
    /// The record tables of the views record ports bind
    /// ([`Allocation::view_table`]), one for each record size and phase,
    /// formed once and held with the storage they address.
    view_tables: Mutex<Vec<ViewTable>>,
    /// The record tables graph workspaces formed over this allocation
    /// ([`Allocation::hold_table`]),
    /// each part of its storage while it lives: charged and observed with
    /// it.
    tables: Mutex<Vec<Weak<Allocation>>>,
    /// The access path its storage lies along: that of the kind it landed
    /// in, whose store's ledger entry its backend charged its exact bytes
    /// to.
    path: seismic_topology::AccessPathId,
    storage: Box<dyn Storage>,
    access: Arc<AccessGroup>,
}

/// The record table of an allocation's `records` `record`-byte records from
/// byte `phase` ([`Allocation::view_table`]).
struct ViewTable {
    record: u64,
    phase: u64,
    records: u64,
    table: Arc<Allocation>,
}

#[derive(Default)]
pub(crate) struct AccessGroup {
    state: Mutex<AllocationAccess>,
    changed: Condvar,
}

/// Per-`CompiledWholeStep` hazard tracker attached to every non-read-only
/// allocation bound into that compiled step. Replaces O(N_allocs) per-step
/// mutex/fence walks in `CompiledWholeStep::launch` with O(1) acquire/record
/// while isolating `IssuedUnfenced` quarantine strictly to the affected
/// compiled step's allocations (failing fast on both host access and cross-queue
/// `Fill` ordering without hanging unrelated compiled steps).
#[derive(Default)]
pub(crate) struct WholeStepTracker {
    state: Mutex<WholeStepHazardState>,
    changed: Condvar,
    fill_epoch: std::sync::atomic::AtomicU64,
}

#[derive(Default)]
struct WholeStepHazardState {
    encoding: u64,
    host_readers: u64,
    host_writers: u64,
    fences: QueueFences,
    /// Terminal fault recorded on `IssuedUnfenced`: refuses subsequent launches,
    /// conflicting host access, and conflicting cross-queue `Fill` ordering
    /// without leaving `encoding` permanently nonzero.
    quarantined: Option<ExecutionError>,
}

pub(crate) struct WholeStepLaunchPermit {
    tracker: Arc<WholeStepTracker>,
    armed: bool,
}

/// Global monotonic counter bumped whenever any [`WholeStepTracker`] enters
/// terminal unfenced quarantine, allowing steady-state `CompiledWholeStep`
/// launches to skip scanning `access` for cross-tracker faults in O(1) while
/// immediately detecting shared-binding faults across graphs.
static GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH: AtomicU64 = AtomicU64::new(0);

impl WholeStepLaunchPermit {
    pub(crate) fn finish_ok(
        mut self,
        completion: Arc<dyn DeviceCompletion>,
        has_writes: bool,
    ) {
        let mut state = self
            .tracker
            .state
            .lock()
            .expect("whole-step hazard lock poisoned");
        if has_writes {
            state.fences.last_write = Some(completion.clone());
        }
        state.fences.last_use = Some(completion);
        state.encoding = state
            .encoding
            .checked_sub(1)
            .expect("whole-step encoding count underflowed");
        if state.encoding == 0 {
            self.tracker.changed.notify_all();
        }
        self.armed = false;
    }

    /// Permanently quarantine this whole-step tracker on `IssuedUnfenced` so
    /// conflicting host access and cross-queue `Fill` ordering on affected
    /// allocations fail fast with `error` instead of hanging or racing
    /// unquiesced GPU work, while releasing `encoding` and waking waiters.
    pub(crate) fn quarantine_unfenced(mut self, error: ExecutionError) {
        let mut state = self
            .tracker
            .state
            .lock()
            .expect("whole-step hazard lock poisoned");
        if state.quarantined.is_none() {
            state.quarantined = Some(error);
            GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH.fetch_add(1, Ordering::Release);
        }
        state.encoding = state
            .encoding
            .checked_sub(1)
            .expect("whole-step encoding count underflowed");
        self.tracker.changed.notify_all();
        drop(state);
        // Retain the tracker permanently so Weak<WholeStepTracker> entries on
        // affected allocations always observe the terminal fault state.
        std::mem::forget(Arc::clone(&self.tracker));
        self.armed = false;
    }
}

impl Drop for WholeStepLaunchPermit {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self
                .tracker
                .state
                .lock()
                .expect("whole-step hazard lock poisoned");
            state.encoding = state
                .encoding
                .checked_sub(1)
                .expect("whole-step encoding count underflowed");
            if state.encoding == 0 {
                self.tracker.changed.notify_all();
            }
        }
    }
}

struct WholeStepHostGuard {
    tracker: Arc<WholeStepTracker>,
    write: bool,
}

impl Drop for WholeStepHostGuard {
    fn drop(&mut self) {
        let mut state = self
            .tracker
            .state
            .lock()
            .expect("whole-step hazard lock poisoned");
        let count = if self.write {
            &mut state.host_writers
        } else {
            &mut state.host_readers
        };
        *count = count
            .checked_sub(1)
            .expect("whole-step host permit count underflowed");
        self.tracker.changed.notify_all();
    }
}

impl WholeStepTracker {
    pub(crate) fn global_quarantine_epoch() -> u64 {
        GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH.load(Ordering::Acquire)
    }

    /// Re-verify under submission order (`native.order`) that this tracker has
    /// not entered terminal unfenced quarantine since the caller obtained its
    /// launch permit.
    pub(crate) fn check_not_quarantined(&self) -> Result<(), ExecutionError> {
        let state = self.state.lock().expect("whole-step hazard lock poisoned");
        if let Some(err) = &state.quarantined {
            return Err(err.clone());
        }
        Ok(())
    }

    fn check_quarantine(&self, write: bool, ws_written: bool) -> Result<(), ExecutionError> {
        if write || ws_written {
            let state = self.state.lock().expect("whole-step hazard lock poisoned");
            if let Some(err) = &state.quarantined {
                return Err(err.clone());
            }
        }
        Ok(())
    }

    pub(crate) fn bump_fill_epoch(&self) {
        self.fill_epoch
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn fill_epoch(&self) -> u64 {
        self.fill_epoch.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn acquire_for_launch(
        self: &Arc<Self>,
        has_writes: bool,
    ) -> Result<WholeStepLaunchPermit, ExecutionError> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        loop {
            if let Some(err) = &state.quarantined {
                return Err(err.clone());
            }
            if state.host_writers == 0 && (!has_writes || state.host_readers == 0) {
                break;
            }
            state = self
                .changed
                .wait(state)
                .expect("whole-step hazard lock poisoned while waiting");
        }
        state.encoding = state
            .encoding
            .checked_add(1)
            .expect("whole-step encoding count overflowed");
        Ok(WholeStepLaunchPermit {
            tracker: Arc::clone(self),
            armed: true,
        })
    }

    fn acquire_host(
        self: &Arc<Self>,
        write: bool,
        ws_written: bool,
    ) -> Result<WholeStepHostGuard, ExecutionError> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        loop {
            if write || ws_written {
                if let Some(err) = &state.quarantined {
                    return Err(err.clone());
                }
            }
            if state.encoding != 0 {
                state = self
                    .changed
                    .wait(state)
                    .expect("whole-step hazard lock poisoned while waiting");
                continue;
            }
            state.fences.prune();
            let fence = if write {
                state.fences.last_use.clone()
            } else if ws_written {
                state.fences.last_write.clone()
            } else {
                None
            };
            if let Some(fence) = fence {
                drop(state);
                match write {
                    true => fence.retire(),
                    false => fence.ended()?,
                }
                state = self.state.lock().expect("whole-step hazard lock poisoned");
                continue;
            }
            let count = if write {
                &mut state.host_writers
            } else {
                &mut state.host_readers
            };
            *count = count
                .checked_add(1)
                .expect("whole-step host permit count overflowed");
            return Ok(WholeStepHostGuard {
                tracker: Arc::clone(self),
                write,
            });
        }
    }

    fn try_acquire_host(
        self: &Arc<Self>,
        write: bool,
        ws_written: bool,
    ) -> Option<WholeStepHostGuard> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        if (write || ws_written) && state.quarantined.is_some() {
            return None;
        }
        if state.encoding != 0 {
            return None;
        }
        state.fences.prune();
        let conflict = if write {
            state.fences.last_use.is_some()
        } else if ws_written {
            state.fences.last_write.is_some()
        } else {
            false
        };
        if conflict {
            return None;
        }
        let count = if write {
            &mut state.host_writers
        } else {
            &mut state.host_readers
        };
        *count = count
            .checked_add(1)
            .expect("whole-step host permit count overflowed");
        Some(WholeStepHostGuard {
            tracker: Arc::clone(self),
            write,
        })
    }

    fn queue_order_into(
        &self,
        write: bool,
        ws_written: bool,
        out: &mut Vec<Arc<dyn DeviceCompletion>>,
    ) -> Result<(), ExecutionError> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        if write || ws_written {
            if let Some(err) = &state.quarantined {
                return Err(err.clone());
            }
        }
        state.fences.prune();
        let fence = if write {
            state.fences.last_use.as_ref()
        } else if ws_written {
            state.fences.last_write.as_ref()
        } else {
            None
        };
        if let Some(fence) = fence {
            let _ = fence.completed()?;
            if !out.iter().any(|known| Arc::ptr_eq(known, fence)) {
                out.push(Arc::clone(fence));
            }
        }
        Ok(())
    }

    fn is_quarantined(&self) -> bool {
        self.state
            .lock()
            .expect("whole-step hazard lock poisoned")
            .quarantined
            .is_some()
    }

    fn last_use(&self) -> Option<Arc<dyn DeviceCompletion>> {
        let mut state = self.state.lock().expect("whole-step hazard lock poisoned");
        state.fences.prune();
        state.fences.last_use.clone()
    }
}

/// A queue of one device on which work can use an allocation. Each runs
/// its work in submission order; they run beside each other.
///
/// The native queues order against each other by what their submissions
/// touch ([`Allocation::queue_order`]); the transfer queue is ordered by its
/// caller (`native::transfer`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceQueue {
    Native(NativeQueue),
    /// Host-to-device copies (`native::transfer`), keyed by the producer
    /// `TransferInner`'s unique queue ID so multiple independent transfer
    /// streams (e.g. `Copies` and M7 decode demand DMA) never overwrite each
    /// other's fences on a shared allocation.
    Transfer(u64),
}

/// The newest submitted work of one queue that uses an allocation, until
/// it ends, and the newest that writes it, until it completes. A queue runs
/// its work in submission order, so the newest fence of a kind ends after
/// every earlier one of that queue: it is the only one of that queue access
/// must wait for. A write that faulted stays, so what reads the allocation
/// after it receives its fault, until a later write of the queue replaces it.
#[derive(Default)]
struct QueueFences {
    last_use: Option<Arc<dyn DeviceCompletion>>,
    last_write: Option<Arc<dyn DeviceCompletion>>,
}

impl QueueFences {
    /// Forget ended uses and completed writes. The newest use ends last, so
    /// once it has, no work of this queue uses the allocation; a faulted
    /// use ends it as completion does.
    fn prune(&mut self) {
        if self.last_use.as_ref().is_some_and(|fence| !matches!(fence.completed(), Ok(false))) {
            self.last_use = None;
        }
        if self.last_write.as_ref().is_some_and(|fence| matches!(fence.completed(), Ok(true))) {
            self.last_write = None;
        }
    }
}

/// The newest work of each queue still using an allocation: every device
/// use ends once these have.
#[derive(Default)]
pub(crate) struct DeviceUses(Vec<Arc<dyn DeviceCompletion>>);

impl DeviceUses {
    /// Block until every use ends, to release what they use
    /// ([`DeviceCompletion::retire`]).
    pub(crate) fn retire(&self) {
        for fence in &self.0 {
            fence.retire();
        }
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether every use has ended (completed or faulted). Never waits.
    pub(crate) fn ended(&self) -> bool {
        self.0.iter().all(|fence| !matches!(fence.completed(), Ok(false)))
    }
}

/// Who holds an allocation's permits, by kind: host access, and device
/// work being encoded.
#[derive(Default)]
struct Holders {
    readers: u64,
    writers: u64,
}

impl Holders {
    fn any(&self) -> bool {
        self.readers != 0 || self.writers != 0
    }

    /// Whether access `write` conflicts with these holders: a write with
    /// any, a read with a writer.
    fn conflict(&self, write: bool) -> bool {
        self.writers != 0 || (write && self.readers != 0)
    }
}

/// An allocation's access: its permits' holders and each queue's fences.
/// Host access excludes conflicting host access and the encoding of device
/// work; device encodings exclude conflicting host access but not each
/// other, each queue ordering its own work, native queues ordering against
/// each other by their fences and the caller ordering transfers
/// ([`Allocation::acquire_for_device`]).
#[derive(Default)]
struct AllocationAccess {
    host: Holders,
    device: Holders,
    /// Per [`NativeQueue`], by its discriminant.
    native: [QueueFences; NativeQueue::ALL.len()],
    /// Per independent transfer producer queue ID (`DeviceQueue::Transfer(id)`),
    /// pruned once both `last_use` and `last_write` complete.
    transfers: Vec<(u64, QueueFences)>,
    /// Whether the protocol of the work that uses it orders its accesses
    /// across device queues ([`Allocation::order_by_protocol`]).
    protocol: bool,
    /// Per-`CompiledWholeStep` hazard trackers attached when this allocation is
    /// bound into compiled whole-steps, paired with whether that whole-step
    /// writes this allocation. Kept sorted by `Weak::as_ptr` for deadlock-free
    /// multi-tracker host acquisition and pruned automatically as compiled steps
    /// and their submissions drop (quarantined trackers remain alive forever).
    whole_steps: Vec<(Weak<WholeStepTracker>, bool)>,
}

impl AllocationAccess {
    fn holders(&mut self, holder: Holder) -> &mut Holders {
        match holder {
            Holder::Host => &mut self.host,
            Holder::Device => &mut self.device,
        }
    }

    fn queue(&mut self, queue: DeviceQueue) -> &mut QueueFences {
        match queue {
            DeviceQueue::Native(native) => &mut self.native[native as usize],
            DeviceQueue::Transfer(id) => {
                if let Some(pos) = self.transfers.iter().position(|(qid, _)| *qid == id) {
                    &mut self.transfers[pos].1
                } else {
                    self.transfers.push((id, QueueFences::default()));
                    &mut self.transfers.last_mut().expect("just pushed").1
                }
            }
        }
    }

    fn prune(&mut self) {
        self.native.iter_mut().for_each(QueueFences::prune);
        self.transfers.retain_mut(|(_, fences)| {
            fences.prune();
            fences.last_use.is_some() || fences.last_write.is_some()
        });
        self.whole_steps.retain(|(w, _)| w.strong_count() > 0);
    }

    fn live_whole_steps(&mut self) -> Vec<(Arc<WholeStepTracker>, bool)> {
        let mut live = Vec::with_capacity(self.whole_steps.len());
        self.whole_steps.retain(|(w, written)| {
            if let Some(tracker) = w.upgrade() {
                live.push((tracker, *written));
                true
            } else {
                false
            }
        });
        live
    }

    /// A device fence host access of the given kind must wait for: a host
    /// write waits for every device use to end, a host read for device
    /// writes to complete, of every queue (native and transfer).
    fn conflicting_device(&mut self, write: bool) -> Option<Arc<dyn DeviceCompletion>> {
        self.prune();
        self.native
            .iter()
            .chain(self.transfers.iter().map(|(_, fences)| fences))
            .find_map(|fences| match write {
                true => fences.last_use.clone(),
                false => fences.last_write.clone(),
            })
    }

    /// The newest use of each active queue (native and transfer).
    fn uses(&mut self) -> DeviceUses {
        self.prune();
        let mut uses: Vec<Arc<dyn DeviceCompletion>> = self
            .native
            .iter()
            .chain(self.transfers.iter().map(|(_, fences)| fences))
            .filter_map(|fences| fences.last_use.clone())
            .collect();
        if !self.whole_steps.is_empty() {
            for (tracker, _) in self.live_whole_steps() {
                if let Some(ws_use) = tracker.last_use() {
                    if !uses.iter().any(|known| Arc::ptr_eq(known, &ws_use)) {
                        uses.push(ws_use);
                    }
                }
            }
        }
        DeviceUses(uses)
    }
}

impl Allocation {
    /// The bytes the allocation's own storage lies in along its access
    /// path: what a view's byte range is attributed from.
    pub(crate) fn storage_path_charges(&self) -> Vec<(seismic_topology::AccessPathId, u64)> {
        vec![(self.path, self.bytes)]
    }

    /// The bytes the allocation holds along each of its access paths: its
    /// storage's ([`Self::storage_path_charges`]) and its record tables',
    /// part of its storage, held and released with it.
    pub(crate) fn path_charges(&self) -> Vec<(seismic_topology::AccessPathId, u64)> {
        let mut charges = self.storage_path_charges();
        for (path, bytes) in self.record_tables().iter().flat_map(|table| table.path_charges()) {
            match charges.iter_mut().find(|(charged, _)| *charged == path) {
                Some((_, charged)) => {
                    *charged = charged
                        .checked_add(bytes)
                        .expect("an allocation's charges along a path sum within u64")
                }
                None => charges.push((path, bytes)),
            }
        }
        charges
    }
    #[cfg(test)]
    fn new(identity: u64, bytes: u64, storage: Box<dyn Storage>) -> Arc<Self> {
        let path = seismic_topology::fixtures::recorded::rtx3090().access_paths()[0].id();
        Self::new_in(identity, bytes, path, storage, None)
    }

    /// A fresh allocation in `access`'s hazard domain, or one of its own:
    /// the domain is fixed at construction, before anything can use it.
    pub(crate) fn new_in(
        identity: u64,
        bytes: u64,
        path: seismic_topology::AccessPathId,
        storage: Box<dyn Storage>,
        access: Option<Arc<AccessGroup>>,
    ) -> Arc<Self> {
        Arc::new_cyclic(|self_weak| Self {
            identity,
            bytes,
            self_weak: self_weak.clone(),
            view_tables: Mutex::new(Vec::new()),
            tables: Mutex::new(Vec::new()),
            path,
            storage,
            access: access.unwrap_or_default(),
        })
    }

    pub(crate) fn identity(&self) -> u64 {
        self.identity
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Non-owning weak reference to this allocation, used by cached graph
    /// bindings to detect retirement without pinning storage.
    pub(crate) fn weak(&self) -> Weak<Self> {
        self.self_weak.clone()
    }
    /// Strong `Arc<Allocation>` handle for a live `&Allocation`, used to
    /// acquire completion-owned replay leases before matching or issuing work.
    pub(crate) fn strong_arc(&self) -> Arc<Self> {
        self.self_weak
            .upgrade()
            .expect("a live &Allocation always has a strong owner")
    }
    /// The bytes the allocation holds, its record tables included: part of
    /// its storage, held and released with it.
    pub(crate) fn charged_bytes(&self) -> u64 {
        self.record_tables()
            .iter()
            .try_fold(self.bytes, |charged, table| charged.checked_add(table.charged_bytes()))
            .expect("an allocation's charges sum within u64")
    }

    /// Hold `table`, a record table a graph workspace formed over this
    /// allocation's records, as part of its storage while the table lives.
    pub(crate) fn hold_table(&self, table: &Arc<Allocation>) {
        let mut tables = self.tables.lock().expect("allocation tables lock poisoned");
        tables.retain(|held| held.strong_count() > 0);
        tables.push(Arc::downgrade(table));
    }

    /// The table a record port binds `count` of this fixed allocation's
    /// `record`-byte records from byte `offset` through, and the byte of
    /// its first entry: a table the storage holds whose entries are those
    /// records' addresses in turn. That is the table of records of their
    /// size and phase (`offset % record`), entry `i` record `i`'s; a single
    /// record is also found in any held table with an entry at its address.
    /// Formed through `charges`, those its binder names for it, by `form`
    /// (given the phase, the records from it and those charges) where none
    /// is held, then held with the storage. So the tables a storage
    /// holds are those of the record sizes and phases its views are bound
    /// at, and a storage whose first table is of its finest records (a
    /// streamed table's slots, formed with them: `Tensor::zeros_recorded`) holds
    /// no other for single records at their boundaries. A view formed per
    /// run (a landed read's rows) allocates nothing, and no table outlives
    /// its storage's use: a table a run's view alone held would be freed
    /// after the run's submission, waiting for every device use of the
    /// storage it shares its access with, the run's own included.
    pub(crate) fn view_table<E>(
        &self,
        record: u64,
        offset: u64,
        count: u64,
        charges: &crate::memory::Charges,
        form: impl FnOnce(u64, u64, &crate::memory::Charges) -> Result<Arc<Allocation>, E>,
    ) -> Result<(Arc<Allocation>, u64), E> {
        let entry = |held: &ViewTable| {
            seismic_lang::registry::record_table_entry((offset - held.phase) / held.record)
        };
        let phase = offset % record;
        let mut tables = self.view_tables.lock().expect("allocation view tables lock poisoned");
        let spaced = tables
            .iter()
            .find(|held| held.record == record && held.phase == phase);
        let single = || {
            tables.iter().find(|held| {
                count == 1
                    && offset >= held.phase
                    && (offset - held.phase) % held.record == 0
                    && (offset - held.phase) / held.record < held.records
            })
        };
        if let Some(held) = spaced.or_else(single) {
            return Ok((held.table.clone(), entry(held)));
        }
        let records = (self.bytes() - phase) / record;
        let held = ViewTable {
            record,
            phase,
            records,
            table: form(phase, records, charges)?,
        };
        let found = (held.table.clone(), entry(&held));
        tables.push(held);
        Ok(found)
    }

    /// The record tables over this allocation's records that live: its
    /// views' and those graph workspaces formed.
    fn record_tables(&self) -> Vec<Arc<Allocation>> {
        let views = self.view_tables.lock().expect("allocation view tables lock poisoned");
        let tables = self.tables.lock().expect("allocation tables lock poisoned");
        views
            .iter()
            .map(|held| held.table.clone())
            .chain(tables.iter().filter_map(Weak::upgrade))
            .collect()
    }
    pub(crate) fn storage(&self) -> &dyn Storage {
        &*self.storage
    }
    pub(crate) fn access_group(&self) -> &Arc<AccessGroup> {
        &self.access
    }

    pub(crate) fn access_identity(&self) -> usize {
        Arc::as_ptr(self.access_group()) as usize
    }

    pub(crate) fn shares_access_with(&self, other: &Arc<Allocation>) -> bool {
        Arc::ptr_eq(self.access_group(), other.access_group())
    }

    /// Attach this allocation's access group to `tracker` once at
    /// `compile_whole_step` time so steady-state `CompiledWholeStep::launch`
    /// can track hazards in O(1) while isolating `IssuedUnfenced` quarantine
    /// strictly to the affected compiled step. Waits for any active host
    /// permits so no live host permit lacks a `WholeStepHostGuard`.
    pub(crate) fn attach_whole_step(&self, tracker: &Arc<WholeStepTracker>, write: bool) {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        while state.host.any() {
            state = group
                .changed
                .wait(state)
                .expect("tensor allocation access lock poisoned while waiting");
        }
        state.whole_steps.retain(|(w, _)| w.strong_count() > 0);
        let target_ptr = Arc::as_ptr(tracker) as usize;
        match state
            .whole_steps
            .binary_search_by_key(&target_ptr, |(w, _)| Weak::as_ptr(w) as usize)
        {
            Ok(idx) => {
                state.whole_steps[idx].1 |= write;
            }
            Err(idx) => {
                state.whole_steps.insert(idx, (Arc::downgrade(tracker), write));
            }
        }
    }

    /// Host access: waits for conflicting host permits and for submitted
    /// device work that conflicts with the access (a host read waits for
    /// device writes; a host write waits for every device use). A read
    /// after a device write that faulted reports its fault.
    pub(crate) fn acquire(self: &Arc<Self>, write: bool) -> Result<AllocationPermit, ExecutionError> {
        let group = self.access_group();
        let mut ws_guards: Vec<(Arc<WholeStepTracker>, WholeStepHostGuard, bool)> = Vec::new();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        loop {
            let live_ws = if !state.whole_steps.is_empty() {
                state.live_whole_steps()
            } else {
                Vec::new()
            };
            let ws_matches = ws_guards.len() == live_ws.len()
                && ws_guards
                    .iter()
                    .zip(&live_ws)
                    .all(|((g_t, _, g_w), (t, w))| Arc::ptr_eq(g_t, t) && *g_w == *w);
            if !ws_matches {
                drop(state);
                ws_guards.clear();
                for (tracker, ws_written) in live_ws {
                    let guard = tracker.acquire_host(write, ws_written)?;
                    ws_guards.push((tracker, guard, ws_written));
                }
                state = group
                    .state
                    .lock()
                    .expect("tensor allocation access lock poisoned");
                continue;
            }
            if state.host.conflict(write) || state.device.conflict(write) {
                ws_guards.clear();
                state = group
                    .changed
                    .wait(state)
                    .expect("tensor allocation access lock poisoned while waiting");
                continue;
            }
            let Some(fence) = state.conflicting_device(write) else {
                break;
            };
            drop(state);
            ws_guards.clear();
            match write {
                true => fence.retire(),
                false => fence.ended()?,
            }
            state = group
                .state
                .lock()
                .expect("tensor allocation access lock poisoned");
        }
        let guards: Vec<WholeStepHostGuard> = ws_guards.into_iter().map(|(_, g, _)| g).collect();
        Ok(self.grant(state, Holder::Host, write, guards))
    }

    /// Access by device work being encoded for one queue. It excludes host
    /// access for the duration of encoding but never waits for other device
    /// work, nor for another encoding (of its queue or another): the queue
    /// orders its own work, the device orders native work of different
    /// queues by their fences ([`Self::queue_order`]), and the caller orders
    /// transfers.
    /// An encoding can block in the driver behind device work it follows (a
    /// parked kernel), so no other queue's encoding may wait on it: a
    /// transfer that answers the park would never be queued. The submitter
    /// records its completion with [`Allocation::record_device_use`] before
    /// releasing the permit.
    pub(crate) fn acquire_for_device(self: &Arc<Self>, write: bool) -> AllocationPermit {
        let group = self.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        while state.host.conflict(write) {
            state = group
                .changed
                .wait(state)
                .expect("tensor allocation access lock poisoned while waiting");
        }
        self.grant(state, Holder::Device, write, Vec::new())
    }

    /// Record work submitted to `queue` so later host access, and the
    /// storage's release, order after it. Called in the queue's submission
    /// order: `completion` completes after every fence of that queue
    /// recorded before it.
    pub(crate) fn record_device_use(&self, queue: DeviceQueue, completion: Arc<dyn DeviceCompletion>, write: bool) {
        let mut state = self
            .access_group()
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        if queue == DeviceQueue::Native(NativeQueue::Fill) && !state.whole_steps.is_empty() {
            for (tracker, _) in state.live_whole_steps() {
                tracker.bump_fill_epoch();
            }
        }
        let fences = state.queue(queue);
        if write {
            fences.last_write = Some(completion.clone());
        }
        fences.last_use = Some(completion);
    }

    /// The submitted work of the other native queue that native work on
    /// `queue` using this allocation must follow: its newest use where the
    /// work writes it, its newest write where the work reads it. None of
    /// the transfer queue, which its caller orders (`native::transfer`),
    /// nor of an allocation whose users' protocol orders it
    /// ([`Self::order_by_protocol`]). A queue runs its work in order, so its
    /// newest fence of a kind follows every earlier one. Read under the
    /// device's submission order, in which native fences are recorded.
    /// Work that reads after another queue's write that faulted receives
    /// its fault.
    pub(crate) fn queue_order(
        &self,
        queue: NativeQueue,
        write: bool,
    ) -> Result<Vec<Arc<dyn DeviceCompletion>>, ExecutionError> {
        let mut out = Vec::new();
        self.queue_order_into(queue, write, &mut out)?;
        Ok(out)
    }

    /// Check whether any attached [`WholeStepTracker`] that conflicts with
    /// `write` has entered terminal unfenced quarantine.
    pub(crate) fn check_whole_step_quarantine(&self, write: bool) -> Result<(), ExecutionError> {
        if WholeStepTracker::global_quarantine_epoch() == 0 {
            return Ok(());
        }
        let live_ws = {
            let mut state = self
                .access_group()
                .state
                .lock()
                .expect("tensor allocation access lock poisoned");
            if state.whole_steps.is_empty() {
                return Ok(());
            }
            state.live_whole_steps()
        };
        for (tracker, ws_written) in live_ws {
            tracker.check_quarantine(write, ws_written)?;
        }
        Ok(())
    }

    /// Append cross-queue fences that `queue` must follow into `out` without
    /// duplicating fences already present or allocating when no other queue
    /// has active uses.
    pub(crate) fn queue_order_into(
        &self,
        queue: NativeQueue,
        write: bool,
        out: &mut Vec<Arc<dyn DeviceCompletion>>,
    ) -> Result<(), ExecutionError> {
        let mut state = self
            .access_group()
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        let is_protocol = state.protocol;
        // Ordinary `Compute` and protocol-ordered allocations (`Fill` or `Compute`)
        // only consult `live_whole_steps()` for terminal quarantine checks. When
        // `GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH == 0`, no whole-step tracker has ever
        // been quarantined, so skip collecting a `Vec` completely while preserving
        // ordinary `Fill` cross-queue dependency fences.
        let need_whole_step_fences = !is_protocol && queue != NativeQueue::Compute;
        let live_ws = if !state.whole_steps.is_empty()
            && (need_whole_step_fences || WholeStepTracker::global_quarantine_epoch() != 0)
        {
            Some(state.live_whole_steps())
        } else {
            None
        };
        if is_protocol {
            drop(state);
            // Protocol-ordered allocations skip cross-queue fences, but MUST
            // never bypass terminal whole-step quarantine on affected storage.
            if let Some(live_ws) = live_ws {
                for (tracker, ws_written) in live_ws {
                    tracker.check_quarantine(write, ws_written)?;
                }
            }
            return Ok(());
        }
        state.prune();
        for other in NativeQueue::ALL {
            if other == queue {
                continue;
            }
            let fences = &state.native[other as usize];
            let fence = match write {
                true => fences.last_use.as_ref(),
                false => fences.last_write.as_ref(),
            };
            if let Some(fence) = fence {
                let _ = fence.completed()?;
                if !out.iter().any(|known| Arc::ptr_eq(known, fence)) {
                    out.push(Arc::clone(fence));
                }
            }
        }
        drop(state);
        if let Some(live_ws) = live_ws {
            if queue == NativeQueue::Compute {
                // Same-queue Compute skips redundant self-queue fences, but
                // MUST reject terminal whole-step quarantine on shared bindings.
                for (tracker, ws_written) in live_ws {
                    tracker.check_quarantine(write, ws_written)?;
                }
            } else {
                for (tracker, ws_written) in live_ws {
                    tracker.queue_order_into(write, ws_written, out)?;
                }
            }
        }
        Ok(())
    }

    /// Order this fresh allocation's device accesses across queues by the
    /// protocol of the work that uses it, not by its fences: no native
    /// queue waits for another's use of it (host access and its release
    /// still wait for every use). For words the host and device work
    /// exchange whose every cross-queue order the exchange gives: a slot
    /// one queue's work requests and another's waits on. Set before
    /// anything uses it.
    pub(crate) fn order_by_protocol(&self) {
        let mut state = self
            .access_group()
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        assert!(state.uses().is_empty() && !state.host.any() && !state.device.any(), "a fresh allocation is unused");
        state.protocol = true;
    }

    /// No submitted device work still uses this allocation.
    pub(crate) fn device_idle(&self) -> bool {
        let mut state = self
            .access_group()
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        let has_quarantined_ws = !state.whole_steps.is_empty()
            && state
                .live_whole_steps()
                .iter()
                .any(|(tracker, _)| tracker.is_quarantined());
        state.uses().is_empty() && !has_quarantined_ws
    }

    /// The newest submitted work of each queue that still uses this
    /// allocation: every use completes once these have.
    pub(crate) fn last_device_uses(&self) -> DeviceUses {
        self.access_group()
            .state
            .lock()
            .expect("tensor allocation access lock poisoned")
            .uses()
    }

    fn grant(
        self: &Arc<Self>,
        mut state: MutexGuard<'_, AllocationAccess>,
        holder: Holder,
        write: bool,
        ws_guards: Vec<WholeStepHostGuard>,
    ) -> AllocationPermit {
        let holders = state.holders(holder);
        let count = if write { &mut holders.writers } else { &mut holders.readers };
        *count = count.checked_add(1).expect("tensor allocation permit count overflowed");
        drop(state);
        AllocationPermit {
            allocation: self.clone(),
            holder,
            write,
            _ws_guards: ws_guards,
        }
    }

    /// Non-blocking acquisition for a freshly allocated, unpublished buffer.
    /// Admission uses this to assert that materialization never introduces a
    /// hidden wait after the graph transaction has claimed resources. None
    /// where access would wait, or a read would report a write's fault.
    pub(crate) fn try_acquire(self: &Arc<Self>, write: bool) -> Option<AllocationPermit> {
        let mut state = self
            .access_group()
            .state
            .lock()
            .expect("tensor allocation access lock poisoned");
        let ws_guards = if !state.whole_steps.is_empty() {
            let live_ws = state.live_whole_steps();
            let mut guards = Vec::with_capacity(live_ws.len());
            for (tracker, ws_written) in live_ws {
                guards.push(tracker.try_acquire_host(write, ws_written)?);
            }
            guards
        } else {
            Vec::new()
        };
        if state.host.conflict(write) || state.device.conflict(write) || state.conflicting_device(write).is_some() {
            return None;
        }
        Some(self.grant(state, Holder::Host, write, ws_guards))
    }
}

impl Drop for Allocation {
    /// Storage is released only after every submitted device use finishes.
    fn drop(&mut self) {
        seismic_memory::assert_blocking_allocation_allowed("driver::Allocation::drop");
        let uses = self
            .access_group()
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .uses();
        uses.retire();
    }
}

/// Whose permit: host access, or device work being encoded.
#[derive(Clone, Copy)]
enum Holder {
    Host,
    Device,
}

pub(crate) struct AllocationPermit {
    allocation: Arc<Allocation>,
    holder: Holder,
    write: bool,
    _ws_guards: Vec<WholeStepHostGuard>,
}

impl AllocationPermit {
    pub(crate) fn allocation(&self) -> &Arc<Allocation> {
        &self.allocation
    }
    pub(crate) fn owns(&self, allocation: &Arc<Allocation>) -> bool {
        Arc::ptr_eq(&self.allocation, allocation)
    }
    pub(crate) fn read(
        &self,
        allocation: &Arc<Allocation>,
        offset: u64,
        into: &mut [u8],
    ) -> Result<(), ExecutionError> {
        assert!(
            self.owns(allocation),
            "allocation read uses a different allocation's permit"
        );
        assert!(
            offset
                .checked_add(into.len() as u64)
                .is_some_and(|end| end <= allocation.bytes()),
            "allocation read exceeds its admitted backing"
        );
        self.allocation.storage().read(offset, into)
    }
}

impl Drop for AllocationPermit {
    fn drop(&mut self) {
        let group = self.allocation.access_group();
        let mut state = group
            .state
            .lock()
            .expect("tensor allocation access lock poisoned while releasing");
        let holders = state.holders(self.holder);
        let count = if self.write { &mut holders.writers } else { &mut holders.readers };
        *count = count.checked_sub(1).expect("a permit released that was never granted");
        group.changed.notify_all();
    }
}

pub(crate) fn typed_buffer<T: TargetFamily, E: NativeExecutor<T>>(
    allocation: &Allocation,
) -> &Buffer<T, E> {
    let storage = allocation.storage.as_any();
    storage
        .downcast_ref::<TypedStorage<T, E>>()
        .map(|storage| storage.buffer.borrow())
        .or_else(|| storage.downcast_ref::<ReadOnlyStorage<T, E>>().map(|storage| &storage.buffer))
        .unwrap_or_else(|| panic!("Tensor allocation backend invariant violated after successful WrongDevice validation"))
}

/// Writable storage of `buffer`, which `service` reads and writes.
pub(crate) fn buffer_storage<T: TargetFamily, E: NativeExecutor<T>>(
    service: &Arc<Service<T, E>>,
    buffer: Writable<T, E>,
) -> Box<dyn Storage> {
    Box::new(TypedStorage::<T, E> {
        service: service.clone(),
        buffer,
    })
}

pub(crate) fn write_zeros(storage: &dyn Storage, start: u64, byte_len: u64) -> Result<(), ExecutionError> {
    seismic_memory::assert_blocking_allocation_allowed("driver::write_zeros");
    const CHUNK: usize = 1 << 20;
    let zeros = vec![0u8; CHUNK.min(usize::try_from(byte_len).unwrap_or(CHUNK))];
    let mut offset = 0u64;
    while offset < byte_len {
        let length = usize::try_from((byte_len - offset).min(CHUNK as u64)).unwrap_or(CHUNK);
        storage.write(start + offset, &zeros[..length])?;
        offset += length as u64;
    }
    Ok(())
}

pub(crate) struct Prepared<T: TargetFamily, E: NativeExecutor<T>> {
    identity: u64,
    device: Arc<Opened<T, E>>,
    kernel: PreparedKernel<T, E::Handle>,
    pub(crate) feedback_report: Option<FeedbackReport>,
    persistent: Arc<PersistentTable>,
}

pub(crate) fn prepare<T, E, C>(
    opened: &Arc<Opened<T, E>>,
    compiler: &C,
    native_context: &C::Context,
    logical: LogicalEntry,
    bindings: ElementBindings,
    charges: &crate::memory::Charges,
    options: PreparationOptions,
) -> Result<Arc<Prepared<T, E>>, PrepareError>
where
    T: TargetFamily,
    E: NativeExecutor<T>,
    C: seismic_native_target::NativeCompiler<T, Handle = E::Handle>,
{
    let key = PreparationKey {
        module: logical.module_hash(),
        entry: logical.identity(),
        bindings: bindings
            .iter()
            .map(|(name, representation)| (name.to_owned(), representation))
            .collect(),
        policy: PolicyIdentity::of(&options.precision),
        evaluation: options.evaluation.fingerprint(),
    };
    if let Some(hit) = opened.cache().get(&key).and_then(Weak::upgrade) {
        let compatible = match &options.evaluation {
            EvaluationMethod::Analytical => true,
            EvaluationMethod::Feedback(_) => {
                use seismic_compiler::feedback::ControlledObserver;
                let environment = feedback::Observer::new(opened.clone(), charges.clone())
                    .environment()
                    .map_err(|error| {
                        PrepareError::Preparation(
                            seismic_compiler::errors::PreparationError::Feedback(
                                seismic_compiler::feedback::FeedbackError::Observation(error),
                            ),
                        )
                    })?;
                hit.feedback_report
                    .as_ref()
                    .is_some_and(|report| report.measurement_environment == Some(environment))
            }
        };
        if compatible {
            return Ok(hit);
        }
    }
    let attributes = vec![
        key_str("seismic.module", hex(key.module.digest())),
        key_str("seismic.entry", hex(key.entry.digest())),
        key_str("seismic.backend", T::NAME.as_str()),
        key_str(
            "seismic.target.hardware",
            opened
                .device_description()
                .compatibility_identity()
                .hardware
                .clone(),
        ),
        key_str(
            "seismic.target.fingerprint",
            hex(&opened.device_description().identity().fingerprint),
        ),
        key_str("seismic.policy", hex(&key.policy.0)),
    ];
    let mut span = Timed::start("seismic.prepare", attributes.clone());
    let mut preparation_budget = PreparationBudget::default();
    if let EvaluationMethod::Feedback(feedback) = &options.evaluation {
        preparation_budget.construction_wall_time = feedback.search_time;
        preparation_budget.native_compile_wall_time = feedback.search_time;
    }
    let planning_budget = PlanningBudget::default();
    // Past its deadline, preparation stops at its next step boundary; what it
    // had constructed is dropped, and only the typed expiry is returned.
    let deadline = options.deadline;
    let evaluated = seismic_lang::cancellation::within(deadline, || {
        Ok::<_, PrepareError>(match options.evaluation {
            EvaluationMethod::Analytical => {
                let analytical = opened.analytical().map_err(|error| {
                    PrepareError::Preparation(
                        seismic_compiler::errors::PreparationError::ExecutionProfileUnavailable(
                            error,
                        ),
                    )
                })?;
                let kernel = prepare_analytically(
                    logical,
                    analytical,
                    opened.compiler_registry,
                    compiler,
                    native_context,
                    &options.precision,
                    &preparation_budget,
                    &planning_budget,
                )
                .map_err(PrepareError::Preparation)?;
                (kernel, None)
            }
            EvaluationMethod::Feedback(feedback_options) => {
                let observer = feedback::Observer::new(opened.clone(), charges.clone());
                let (campaign, kernel) = FeedbackPreparation::start(
                    logical,
                    opened.device_description(),
                    opened.compiler_registry,
                    compiler,
                    native_context,
                    &options.precision,
                    &preparation_budget,
                    &planning_budget,
                    observer,
                    feedback_options,
                )
                .map_err(PrepareError::Preparation)?;
                (kernel, Some(campaign.report().clone()))
            }
        })
    });
    let (kernel, feedback_report) = evaluated.map_err(|_| {
        PrepareError::Preparation(seismic_compiler::errors::PreparationError::Expired)
    })??;
    span.attribute(key_u64("seismic.variants", kernel.variants().len() as u64));
    let planning_report = kernel.planning_report();
    span.attribute(key_str(
        "seismic.planning.optimization_completion",
        match &planning_report.optimization {
            OptimizationCompletion::Complete => "complete",
            OptimizationCompletion::Limited(_) => "limited",
        },
    ));
    if let OptimizationCompletion::Limited(limit) = &planning_report.optimization {
        span.attribute(key_str(
            "seismic.planning.optimization_limit",
            format!("{limit:?}"),
        ));
    }
    span.attribute(key_u64(
        "seismic.planning.solver_work_units",
        planning_report.budget.solver_work_units,
    ));
    span.attribute(key_u64(
        "seismic.planning.solver_elapsed_ms",
        planning_report.budget.solver_elapsed_ms,
    ));
    span.attribute(key_u64(
        "seismic.planning.solver_memory_bytes",
        planning_report.budget.solver_memory_bytes,
    ));
    span.attribute(key_u64(
        "seismic.planning.optimized_assignments",
        planning_report.budget.optimized_assignments,
    ));
    span.attribute(key_u64(
        "seismic.planning.executable_variants",
        planning_report.budget.executable_variants,
    ));
    span.attribute(key_u64(
        "seismic.planning.retained_metadata_bytes",
        planning_report.budget.retained_metadata_bytes,
    ));
    telemetry::record_preparation(span.elapsed_ms(), &attributes);
    let prepared = Arc::new(Prepared {
        identity: NEXT_PREPARED.fetch_add(1, Ordering::Relaxed),
        device: opened.clone(),
        kernel,
        feedback_report,
        persistent: Arc::new(PersistentTable::new()),
    });
    opened.cache().insert(key, Arc::downgrade(&prepared));
    Ok(prepared)
}

/// Explicit mutable search ownership, separate from every returned kernel.
pub(crate) struct FeedbackCampaign<'a, T, E, C>
where
    T: TargetFamily,
    E: NativeExecutor<T>,
    C: seismic_native_target::NativeCompiler<T, Handle = E::Handle>,
{
    opened: Arc<Opened<T, E>>,
    public_device: Arc<crate::api::device::DeviceInner>,
    campaign: FeedbackPreparation<'a, T, C, feedback::Observer<T, E>>,
}

impl<'a, T, E, C> FeedbackCampaign<'a, T, E, C>
where
    T: TargetFamily,
    E: NativeExecutor<T>,
    C: seismic_native_target::NativeCompiler<T, Handle = E::Handle>,
{
    pub(crate) fn start(
        opened: &'a Arc<Opened<T, E>>,
        compiler: &'a C,
        native_context: &'a C::Context,
        module: &CheckedModule,
        entry: EntryId,
        bindings: ElementBindings,
        charges: &crate::memory::Charges,
        precision: PrecisionPolicy,
        options: seismic_compiler::feedback::FeedbackOptions,
    ) -> Result<(Self, Arc<PreparedHandle<T, E>>), PrepareError> {
        let public_device = charges.device();
        let logical = module
            .entry(entry, &bindings)
            .map_err(PrepareError::Source)?;
        let budget = PreparationBudget {
            construction_wall_time: options.search_time,
            native_compile_wall_time: options.search_time,
            ..Default::default()
        };
        let observer = feedback::Observer::new(opened.clone(), charges.clone());
        let (campaign, kernel) = FeedbackPreparation::start(
            logical,
            opened.device_description(),
            opened.compiler_registry,
            compiler,
            native_context,
            &precision,
            &budget,
            &PlanningBudget::default(),
            observer,
            options,
        )
        .map_err(PrepareError::Preparation)?;
        let preparation = Self {
            opened: opened.clone(),
            public_device: public_device.clone(),
            campaign,
        };
        let kernel = preparation.snapshot(kernel);
        Ok((preparation, kernel))
    }

    pub(crate) fn continue_for(
        &mut self,
        additional: std::time::Duration,
    ) -> Result<Arc<PreparedHandle<T, E>>, PrepareError> {
        let kernel = self
            .campaign
            .continue_for(additional)
            .map_err(PrepareError::Preparation)?;
        Ok(self.snapshot(kernel))
    }

    pub(crate) fn report(&self) -> &seismic_compiler::feedback::FeedbackReport {
        self.campaign.report()
    }

    fn snapshot(&self, kernel: PreparedKernel<T, E::Handle>) -> Arc<PreparedHandle<T, E>> {
        Arc::new(PreparedHandle {
            prepared: Arc::new(Prepared {
                identity: NEXT_PREPARED.fetch_add(1, Ordering::Relaxed),
                device: self.opened.clone(),
                kernel,
                feedback_report: Some(self.report().clone()),
                persistent: Arc::new(PersistentTable::new()),
            }),
            device: self.public_device.clone(),
        })
    }
}

pub(crate) struct PreparedHandle<T: TargetFamily, E: NativeExecutor<T>> {
    pub(crate) prepared: Arc<Prepared<T, E>>,
    pub(crate) device: Arc<crate::api::device::DeviceInner>,
}

/// Executable allocation binding into the run-owned physical resource table.
/// This carries no backing ownership; aliases share the same admitted slot.
pub(crate) enum PhysicalBufferBinding {
    Bound {
        allocation: u64,
        base_offset: u64,
        accessible_bytes: u64,
        tensor: Option<seismic_compiler::executable::RuntimeTensorGeometry>,
    },
    Reached {
        slot: u64,
        alignment: u64,
    },
}

struct IssuedResources<'a, T: TargetFamily, E: NativeExecutor<T>> {
    owner: &'a mut AdmittedResources,
    charges: &'a crate::memory::Charges,
    bindings: &'a [PhysicalBufferBinding],
    buffers: Vec<Option<RuntimeBuffer<Buffer<T, E>>>>,
}

impl<T: TargetFamily, E: NativeExecutor<T>>
    seismic_compiler::executable::ExecutionResources<Buffer<T, E>> for IssuedResources<'_, T, E>
{
    fn buffer(
        &self,
        allocation: seismic_compiler::executable::ExecutableAllocationId,
    ) -> &RuntimeBuffer<Buffer<T, E>> {
        self.buffers[allocation.ordinal()]
            .as_ref()
            .expect("planned allocation used before its reached acquisition")
    }
    fn retire_completed_instances(
        &mut self,
        allocations: &[seismic_compiler::executable::ExecutableAllocationId],
    ) {
        for allocation in allocations {
            let index = allocation.ordinal();
            if let PhysicalBufferBinding::Reached { slot, .. } = self.bindings[index] {
                // Drop the derived native handle before releasing backing and
                // its charge from the one run-owned physical slot.
                self.buffers[index] = None;
                self.owner.retire_private(slot);
            }
        }
    }
    fn acquire_instance(
        &mut self,
        allocation: seismic_compiler::executable::ExecutableAllocationId,
        bytes: u64,
        alignment: u64,
    ) -> Result<(), ExecutionError> {
        let index = allocation.ordinal();
        let PhysicalBufferBinding::Reached {
            slot,
            alignment: planned_alignment,
        } = self.bindings[index]
        else {
            assert!(
                self.buffers[index]
                    .as_ref()
                    .expect("initial backing absent")
                    .accessible_bytes
                    >= bytes,
                "reached instance exceeds initial backing"
            );
            return Ok(());
        };
        if self
            .owner
            .private_backing(slot)
            .is_some_and(|backing| backing.bytes() >= bytes)
        {
            return Ok(());
        }
        // The schedule has completed all prior users and excluded retained
        // region products before requesting replacement of this bank.
        self.buffers[index] = None;
        self.owner.retire_private(slot);
        self.owner.check_reached_capacity(bytes)?;
        let backing = self.charges.allocate(bytes, alignment.max(planned_alignment))?;
        let permit = backing
            .try_acquire(true)
            .expect("fresh private backing cannot have an access owner");
        let buffer = RuntimeBuffer {
            tensor: None,
            buffer: typed_buffer::<T, E>(&backing).clone(),
            base_offset: 0,
            accessible_bytes: bytes,
        };
        self.owner.install_private(slot, permit);
        self.buffers[index] = Some(buffer);
        Ok(())
    }
}

pub(crate) struct Staged {
    pub(crate) values: InvocationValues,
    pub(crate) buffers: Vec<PhysicalBufferBinding>,
    pub(crate) allocated_bytes: u64,
}

/// Opaque native command produced by resource admission.
///
/// Submission can issue this command and inspect only its completed scalar
/// slots and output device. It cannot reach the prepared policy, selected
/// executable, allocation plan, or layout expressions retained inside it.
/// One already selected executable and its runtime resource namespace.
/// Both policy dispatch and controlled preparation trials enter admission here.
pub(crate) struct SelectedExecutable<T: TargetFamily, E: NativeExecutor<T>> {
    executable: ExecutableVariant<T, E::Handle>,
    owner: u64,
    variant: usize,
    persistent: Arc<PersistentTable>,
    output_device: Arc<crate::api::device::DeviceInner>,
}

pub(crate) struct AdmittedCommand<T: TargetFamily, E: NativeExecutor<T>> {
    selected: Arc<SelectedExecutable<T, E>>,
    staged: Staged,
    published: Vec<seismic_compiler::executable::ExecutedTensorPublication>,
}

impl<T: TargetFamily, E: NativeExecutor<T>> AdmittedCommand<T, E> {
    pub(crate) fn new(selected: Arc<SelectedExecutable<T, E>>, staged: Staged) -> Self {
        Self {
            selected,
            staged,
            published: Vec::new(),
        }
    }
    pub(crate) fn allocated_bytes(&self) -> u64 {
        self.staged.allocated_bytes
    }
    pub(crate) fn values(&self) -> &InvocationValues {
        &self.staged.values
    }
    pub(crate) fn output_device(&self) -> &Arc<crate::api::device::DeviceInner> {
        &self.selected.output_device
    }
    pub(crate) fn published_allocation(&self, path: &[u32]) -> Option<usize> {
        self.published
            .iter()
            .find(|publication| publication.path == path)
            .map(|publication| publication.allocation.ordinal())
    }
    pub(crate) fn allocation_slot(&self, index: usize) -> u64 {
        match self.staged.buffers[index] {
            PhysicalBufferBinding::Bound { allocation, .. } => allocation,
            PhysicalBufferBinding::Reached { slot, .. } => slot,
        }
    }
    pub(crate) fn published_tensors(
        &self,
        resources: &AdmittedResources,
    ) -> Result<Vec<(Vec<u32>, crate::execution::AdmittedOutput)>, ExecutionError> {
        self.published
            .iter()
            .map(|publication| {
                let key = match self.staged.buffers[publication.allocation.ordinal()] {
                    PhysicalBufferBinding::Bound { allocation, .. } => allocation,
                    PhysicalBufferBinding::Reached { slot, .. } => slot,
                };
                let allocation = resources.allocation(key).clone();
                if !publication
                    .byte_offset
                    .checked_add(publication.bytes)
                    .is_some_and(|end| end <= allocation.bytes())
                {
                    return Err(ExecutionError::ConstructionContradiction(
                        "published tensor exceeds its actual backing".into(),
                    ));
                }
                Ok((
                    publication.path.clone(),
                    crate::execution::AdmittedOutput::Tensor {
                        allocation,
                        byte_offset: publication.byte_offset,
                        byte_len: publication.bytes,
                        representation: publication.representation,
                        extents: publication.extents.clone(),
                        strides: publication.strides.clone(),
                    },
                ))
            })
            .collect()
    }
    pub(crate) fn issue(
        &mut self,
        submission: &mut E::Submission,
        device: &Service<T, E>,
        resources: &mut AdmittedResources,
        charges: &crate::memory::Charges,
    ) -> Result<(), ExecutionError> {
        let buffers = self
            .staged
            .buffers
            .iter()
            .map(|binding| match binding {
                PhysicalBufferBinding::Bound {
                    allocation,
                    base_offset,
                    accessible_bytes,
                    tensor,
                } => {
                    let allocation = resources.allocation(*allocation);
                    assert!(
                        base_offset
                            .checked_add(*accessible_bytes)
                            .is_some_and(|end| end <= allocation.bytes()),
                        "staged binding exceeds its admitted physical slot"
                    );
                    Some(RuntimeBuffer {
                        tensor: tensor.clone(),
                        buffer: typed_buffer::<T, E>(allocation).clone(),
                        base_offset: *base_offset,
                        accessible_bytes: *accessible_bytes,
                    })
                }
                PhysicalBufferBinding::Reached { slot, .. } => {
                    resources.declare_private(*slot);
                    resources
                        .private_backing(*slot)
                        .map(|allocation| RuntimeBuffer {
                            tensor: None,
                            buffer: typed_buffer::<T, E>(allocation).clone(),
                            base_offset: 0,
                            accessible_bytes: allocation.bytes(),
                        })
                }
            })
            .collect();
        let mut resources: IssuedResources<'_, T, E> = IssuedResources {
            owner: resources,
            charges,
            bindings: &self.staged.buffers,
            buffers,
        };
        self.published = execute_variant(
            &self.selected.executable,
            submission,
            device,
            &mut resources,
            &mut self.staged.values,
        )?;
        Ok(())
    }
}

impl<T: TargetFamily, E: NativeExecutor<T>> Prepared<T, E> {
    fn attributes(&self) -> Vec<KeyValue> {
        vec![
            key_str("seismic.entry", hex(self.kernel.entry().digest())),
            key_str("seismic.backend", T::NAME.as_str()),
        ]
    }
}

impl<T: TargetFamily, E: NativeExecutor<T>> PreparedHandle<T, E> {
    pub(crate) fn call(self: &Arc<Self>, charges: &crate::memory::Charges, args: EncodedArgs) -> Result<DecodedResults, CallError>
    where
        T: 'static,
    {
        let attributes = self.prepared.attributes();
        let mut span = Timed::start("seismic.call", attributes.clone());
        let (results, allocated_bytes) = workflow::native::call_one(self.clone(), charges, args)?;
        span.attribute(key_bool("seismic.ok", true));
        telemetry::record_call(span.elapsed_ms(), allocated_bytes, &attributes);
        Ok(results)
    }
}

/// Access collection for the deliberately separate authored-native route.
pub(crate) fn collect_native_access(
    schema: &CallSchema,
    args: &EncodedArgs,
) -> Vec<(Arc<Allocation>, bool)> {
    let mut merged: BTreeMap<usize, (Arc<Allocation>, bool)> = BTreeMap::new();
    for (parameter, tensor) in schema.parameters().iter().zip(args.tensors()) {
        let (ParameterKind::Tensor { access, .. }, Some(tensor)) = (&parameter.kind, tensor) else {
            continue;
        };
        let write = access.writer().is_some();
        for allocation in tensor.bound_allocations() {
            merged
                .entry(allocation.access_identity())
                .and_modify(|(_, current)| *current |= write)
                .or_insert((allocation, write));
        }
    }
    merged.into_values().collect()
}

fn copy_between(source: &Allocation, destination: &Allocation, bytes: u64) -> Result<(), ExecutionError> {
    const CHUNK: usize = 1 << 20;
    let mut scratch = vec![0u8; CHUNK.min(usize::try_from(bytes).unwrap_or(CHUNK))];
    let mut offset = 0u64;
    while offset < bytes {
        let length = usize::try_from((bytes - offset).min(CHUNK as u64)).unwrap_or(CHUNK);
        source.storage.read(offset, &mut scratch[..length])?;
        destination.storage.write(offset, &scratch[..length])?;
        offset += length as u64;
    }
    Ok(())
}

#[path = "workflow/mod.rs"]
pub(crate) mod workflow;
pub(crate) use workflow::native::{BoundWorkflowGraph, WorkflowGraphDraft};

#[path = "feedback.rs"]
mod feedback;

#[cfg(test)]
mod physical_slot_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct EmptyStorage;
    impl Storage for EmptyStorage {
        fn read(&self, _: u64, _: &mut [u8]) -> Result<(), ExecutionError> {
            Ok(())
        }
        fn write(&self, _: u64, _: &[u8]) -> Result<(), ExecutionError> {
            Ok(())
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
            None
        }
    }

    struct PendingUse(Arc<AtomicBool>);
    impl DeviceCompletion for PendingUse {
        fn completed(&self) -> Result<bool, ExecutionError> {
            Ok(self.0.load(Ordering::SeqCst))
        }
        fn ended(&self) -> Result<(), ExecutionError> {
            assert!(self.completed()?, "test releases the fence before storage");
            Ok(())
        }
    }

    /// Transfer-queue work, pending until a waiter completes it.
    #[derive(Default)]
    struct TransferBatch {
        done: AtomicBool,
        waited: AtomicBool,
    }
    struct TransferFence(Arc<TransferBatch>);
    impl DeviceCompletion for TransferFence {
        fn completed(&self) -> Result<bool, ExecutionError> {
            Ok(self.0.done.load(Ordering::SeqCst))
        }
        fn ended(&self) -> Result<(), ExecutionError> {
            self.0.waited.store(true, Ordering::SeqCst);
            self.0.done.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    fn transfer_beside_finished_compute(allocation: &Allocation, write: bool) -> Arc<TransferBatch> {
        allocation.record_device_use(DeviceQueue::Native(NativeQueue::Compute), Arc::new(PendingUse(Arc::new(AtomicBool::new(true)))), true);
        let batch = Arc::new(TransferBatch::default());
        allocation.record_device_use(DeviceQueue::Transfer(0), Arc::new(TransferFence(batch.clone())), write);
        batch
    }

    #[test]
    fn dropping_an_allocation_waits_for_its_in_flight_transfer() {
        let allocation = Allocation::new(1, 8, Box::new(EmptyStorage));
        let batch = transfer_beside_finished_compute(&allocation, true);
        assert!(!allocation.device_idle(), "a transfer still uses it");
        drop(allocation);
        assert!(batch.waited.load(Ordering::SeqCst), "storage outlives the transfer");
    }

    #[test]
    fn host_access_waits_for_an_in_flight_transfer() {
        let source = Allocation::new(1, 8, Box::new(EmptyStorage));
        let destination = Allocation::new(2, 8, Box::new(EmptyStorage));
        let read = transfer_beside_finished_compute(&source, false);
        let written = transfer_beside_finished_compute(&destination, true);
        // A host read of the source does not wait for the copy reading it.
        drop(source.acquire(false).unwrap());
        assert!(!read.waited.load(Ordering::SeqCst));
        drop(source.acquire(true).unwrap());
        assert!(read.waited.load(Ordering::SeqCst), "a host write waits for the copy's read");
        drop(destination.acquire(false).unwrap());
        assert!(written.waited.load(Ordering::SeqCst), "a host read waits for the copy's write");
    }

    /// Device work that ended with a fault.
    struct FaultedUse;
    impl DeviceCompletion for FaultedUse {
        fn completed(&self) -> Result<bool, ExecutionError> {
            Err(ExecutionError::SubmissionFailed("faulted".into()))
        }
        fn ended(&self) -> Result<(), ExecutionError> {
            self.completed().map(drop)
        }
    }

    #[test]
    fn a_faulted_write_ends_its_use_and_fails_what_reads_after_it() {
        let allocation = Allocation::new(1, 8, Box::new(EmptyStorage));
        allocation.record_device_use(DeviceQueue::Native(NativeQueue::Fill), Arc::new(FaultedUse), true);
        assert!(allocation.device_idle(), "a fault ends the use");
        assert!(allocation.acquire(false).is_err(), "a host read receives the fault");
        assert!(allocation.queue_order(NativeQueue::Compute, false).is_err(), "a device read receives the fault");
        assert_eq!(allocation.queue_order(NativeQueue::Compute, true).unwrap().len(), 0, "a write follows no ended use");
        drop(allocation.acquire(true).unwrap());
    }

    /// Native work orders against the other native queue by what it
    /// touches: a write follows the other queue's newest use, a read its
    /// newest write; completed work, its own queue's, the transfer queue's
    /// (its caller's to order) and a protocol-ordered allocation's impose
    /// nothing.
    #[test]
    fn native_work_follows_the_other_native_queues_conflicting_fences() {
        let allocation = Allocation::new(1, 8, Box::new(EmptyStorage));
        let pending = || Arc::new(PendingUse(Arc::new(AtomicBool::new(false))));
        let order = |queue, write| allocation.queue_order(queue, write).unwrap().len();
        // Compute reads it; a fill read follows nothing, a fill write the read.
        let read = pending();
        allocation.record_device_use(DeviceQueue::Native(NativeQueue::Compute), read.clone(), false);
        assert_eq!(order(NativeQueue::Fill, false), 0, "reads do not conflict");
        assert_eq!(order(NativeQueue::Fill, true), 1, "a write follows the other queue's read");
        assert_eq!(order(NativeQueue::Compute, true), 0, "a queue orders its own work");
        // A fill writes it; compute reads and writes follow it.
        allocation.record_device_use(DeviceQueue::Native(NativeQueue::Fill), pending(), true);
        assert_eq!(order(NativeQueue::Compute, false), 1, "a read follows the other queue's write");
        assert_eq!(order(NativeQueue::Compute, true), 1);
        // The transfer queue's work is its caller's to order.
        allocation.record_device_use(DeviceQueue::Transfer(0), pending(), true);
        assert_eq!(order(NativeQueue::Compute, true), 1, "no transfer fence orders native work");
        // Completed work orders nothing.
        read.0.store(true, Ordering::SeqCst);
        assert_eq!(order(NativeQueue::Fill, true), 0, "the compute read completed");
        // Words whose users' protocol orders them order no queue.
        let words = Allocation::new(2, 8, Box::new(EmptyStorage));
        words.order_by_protocol();
        words.record_device_use(DeviceQueue::Native(NativeQueue::Fill), pending(), true);
        assert!(words.queue_order(NativeQueue::Compute, true).unwrap().is_empty());
        assert!(!words.device_idle(), "host access still waits for every use");
        // Pending test fences are forgotten before the storage is released.
        for held in [&allocation, &words] {
            let mut state = held.access_group().state.lock().unwrap();
            state.native.iter_mut().for_each(|fences| *fences = QueueFences::default());
            state.transfers.clear();
        }
    }

    /// A transfer is encoded while compute work is being encoded into the
    /// same allocation (a step's submission, which can block in the driver
    /// behind a parked kernel the transfer answers): device encodings never
    /// exclude each other. Host access still excludes both.
    #[test]
    fn a_device_encoding_never_waits_for_another_queues_encoding() {
        let allocation = Allocation::new(1, 8, Box::new(EmptyStorage));
        let compute = allocation.acquire_for_device(true);
        let transfer = allocation.acquire_for_device(true);
        assert!(allocation.try_acquire(false).is_none(), "host access waits for an encoding");
        drop(compute);
        assert!(allocation.try_acquire(false).is_none(), "host access waits for every encoding");
        drop(transfer);
        let host = allocation.try_acquire(false).expect("host access once no encoding holds");
        let waiting = {
            let allocation = allocation.clone();
            std::thread::spawn(move || drop(allocation.acquire_for_device(true)))
        };
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!waiting.is_finished(), "a device write waits for a host read");
        drop(host);
        waiting.join().unwrap();
    }

    #[test]
    fn slab_and_table_share_one_hazard_group() {
        let table = Allocation::new(1, 8, Box::new(EmptyStorage));
        let slab = Allocation::new_in(2, 8, table.path, Box::new(EmptyStorage), Some(table.access_group().clone()));
        assert_eq!(table.access_identity(), slab.access_identity());
        let merged = crate::native::merge_access([(table.clone(), false), (slab.clone(), true)]);
        assert_eq!(merged.len(), 1);
        assert!(merged[0].1);
        drop(merged);
        let done = Arc::new(AtomicBool::new(false));
        table.record_device_use(DeviceQueue::Native(NativeQueue::Compute), Arc::new(PendingUse(done.clone())), false);
        assert!(slab.try_acquire(true).is_none());
        assert!(slab.try_acquire(false).is_some());
        done.store(true, Ordering::SeqCst);
        assert!(slab.try_acquire(true).is_some());
        drop(slab);
        drop(table);
    }

    #[test]
    fn admitted_slot_owns_backing_charge_and_exclusive_access() {
        let allocation = Allocation::new(1, 16, Box::new(EmptyStorage));
        let weak = Arc::downgrade(&allocation);
        let permit = allocation.acquire(true).unwrap();
        let resources = AdmittedResources::new(vec![permit]);
        drop(allocation);
        assert!(resources.allocation(1).try_acquire(false).is_none());
        assert!(resources
            .access(resources.allocation(1))
            .owns(resources.allocation(1)));
        drop(resources);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn native_allocation_owner_enforces_target_limits_without_charging() {
        let devices = crate::devices::Devices::discover(&[]).unwrap();
        let id = devices.executor_of(registry::BackendName::Cpu).unwrap();
        let tally = crate::memory::Tally::unbounded(seismic_topology::StoreIdentity::HostRam);
        let device = devices.open_own(id, Default::default(), vec![Arc::new(tally.clone())]).unwrap();
        let crate::backends::OpenedKind::Cpu(opened) = &device.kind else {
            unreachable!()
        };
        let charges = crate::memory::Charges::tally(&device);
        let baseline = tally.held();
        let maximum = opened.device_description().limits().max_allocation_bytes;
        // An allocation beyond the target's limit is refused before the
        // backend allocates or charges anything.
        let error = charges
            .allocate(maximum.checked_add(1).unwrap(), 4)
            .err()
            .expect("an allocation beyond the target limit is refused before allocating");
        assert!(matches!(
            error,
            ExecutionError::AllocationCapacity { required, available }
                if required == (maximum + 1).into() && available == maximum
        ));
        assert_eq!(tally.held(), baseline);
        assert!(matches!(
            charges.allocate(4, 0),
            Err(ExecutionError::ConstructionContradiction(_))
        ));
        assert_eq!(tally.held(), baseline);
    }

    #[test]
    fn reached_slots_release_dead_capacity_and_preserve_live_permits_on_refusal() {
        let mut resources = AdmittedResources::new(vec![]);
        resources.set_reached_budget(24);
        resources.declare_private(100);
        resources.declare_private(101);
        let make = |id, bytes| {
            Allocation::new(id, bytes, Box::new(EmptyStorage))
        };
        let first = make(1, 16);
        resources.check_reached_capacity(16).unwrap();
        resources.install_private(100, first.acquire(true).unwrap());
        drop(first);
        assert_eq!(
            resources.check_reached_capacity(16),
            Err(ExecutionError::AllocationCapacity {
                required: 16u64.into(),
                available: 8
            })
        );
        assert!(resources
            .private_backing(100)
            .unwrap()
            .try_acquire(false)
            .is_none());
        resources.retire_private(100);
        resources.check_reached_capacity(24).unwrap();
        let second = make(2, 24);
        resources.install_private(101, second.acquire(true).unwrap());
        drop(second);
        assert_eq!(resources.reached_allocated(), 40);
        drop(resources);
    }

    #[test]
    fn completed_dead_bank_releases_device_capacity_without_releasing_live_bank() {
        let mut resources = AdmittedResources::new(vec![]);
        resources.set_reached_budget(24);
        for slot in [100, 101, 102] {
            resources.declare_private(slot);
        }
        let make = |id, bytes| {
            Allocation::new(id, bytes, Box::new(EmptyStorage))
        };
        let dead = make(1, 16);
        let live = make(2, 8);
        resources.install_private(100, dead.acquire(true).unwrap());
        resources.install_private(101, live.acquire(true).unwrap());
        let pending = dead.clone();
        drop(dead);
        drop(live);
        assert!(resources.check_reached_capacity(16).is_err());
        // The compiler's successful prefix completion precedes this release;
        // backend references and the slot's permit must both be gone.
        drop(pending);
        resources.retire_private(100);
        resources.check_reached_capacity(16).unwrap();
        let replacement = make(3, 16);
        resources.install_private(102, replacement.acquire(true).unwrap());
        drop(replacement);
        assert!(resources
            .private_backing(101)
            .unwrap()
            .try_acquire(false)
            .is_none());
        drop(resources);
    }

    #[test]
    fn published_backing_survives_slot_release_without_retaining_its_permit() {
        let allocation = Allocation::new(1, 16, Box::new(EmptyStorage));
        let resources = AdmittedResources::new(vec![allocation.acquire(true).unwrap()]);
        drop(allocation);
        let published = resources.allocation(1).clone();
        drop(resources);
        let read = published
            .try_acquire(false)
            .expect("completed run released its exclusive access");
        drop(read);
        drop(published);
    }

    #[test]
    fn whole_step_quarantine_unfenced_fails_fill_and_host_without_hanging_unrelated() {
        let affected_tracker = Arc::new(WholeStepTracker::default());
        let unrelated_tracker = Arc::new(WholeStepTracker::default());

        let affected_rw = Allocation::new(10, 64, Box::new(EmptyStorage));
        let affected_ro = Allocation::new(11, 64, Box::new(EmptyStorage));
        let unrelated = Allocation::new(12, 64, Box::new(EmptyStorage));

        affected_rw.attach_whole_step(&affected_tracker, true);
        affected_ro.attach_whole_step(&affected_tracker, false);
        unrelated.attach_whole_step(&unrelated_tracker, true);

        // Start a launch on the affected tracker, spawn a host reader that
        // blocks while encoding != 0, then quarantine unfenced.
        let permit = affected_tracker
            .acquire_for_launch(true)
            .expect("initial launch permit succeeds");
        let affected_rw_for_thread = Arc::clone(&affected_rw);
        let waiter = std::thread::spawn(move || affected_rw_for_thread.acquire(false));
        std::thread::sleep(std::time::Duration::from_millis(10));

        permit.quarantine_unfenced(ExecutionError::DeviceLost(
            "simulated unfenced launch fault".into(),
        ));

        // 1. Blocked host reader wakes up and returns Err immediately (no hang).
        let waiter_res = waiter.join().expect("waiter thread must not panic");
        assert!(
            matches!(waiter_res, Err(ExecutionError::DeviceLost(_))),
            "blocked host read must fail with DeviceLost, got {:?}",
            waiter_res.err()
        );

        // 2. Subsequent host access on affected storage fails immediately;
        //    try_acquire returns None; device_idle is false; relaunch fails.
        assert!(matches!(
            affected_rw.acquire(true),
            Err(ExecutionError::DeviceLost(_))
        ));
        assert!(matches!(
            affected_rw.acquire(false),
            Err(ExecutionError::DeviceLost(_))
        ));
        assert!(affected_rw.try_acquire(true).is_none());
        assert!(affected_rw.try_acquire(false).is_none());
        assert!(!affected_rw.device_idle());
        assert!(matches!(
            affected_tracker.acquire_for_launch(true),
            Err(ExecutionError::DeviceLost(_))
        ));

        // 3. Corollary (mjympc): Fill (`queue_order_into`) on affected storage
        //    is refused with an explicit error instead of proceeding past the
        //    uncertain compute issue!
        let mut fences = Vec::new();
        assert!(
            matches!(
                affected_rw.queue_order_into(NativeQueue::Fill, true, &mut fences),
                Err(ExecutionError::DeviceLost(_))
            ),
            "Fill write on affected_rw must be refused after quarantine_unfenced"
        );
        assert!(
            matches!(
                affected_rw.queue_order_into(NativeQueue::Fill, false, &mut fences),
                Err(ExecutionError::DeviceLost(_))
            ),
            "Fill read on affected_rw must be refused after quarantine_unfenced"
        );
        assert!(
            matches!(
                affected_ro.queue_order_into(NativeQueue::Fill, true, &mut fences),
                Err(ExecutionError::DeviceLost(_))
            ),
            "Fill write on affected_ro must be refused after quarantine_unfenced"
        );

        // 4. Unrelated compiled step and its allocations terminate cleanly
        //    without hanging on host access, Fill ordering, or launch!
        let unrelated_host = unrelated
            .acquire(true)
            .expect("unrelated host write must succeed without hanging");
        drop(unrelated_host);
        unrelated
            .queue_order_into(NativeQueue::Fill, true, &mut fences)
            .expect("unrelated Fill ordering must succeed");
        let unrelated_permit = unrelated_tracker
            .acquire_for_launch(true)
            .expect("unrelated compiled step launch must succeed");
        drop(unrelated_permit);
        assert!(unrelated.device_idle());
    }

    #[test]
    fn whole_step_quarantine_recheck_blocks_concurrent_same_graph_overlapping_graph_and_protocol_fill() {
        let shared_rw = Allocation::new(20, 64, Box::new(EmptyStorage));
        let proto_rw = Allocation::new(21, 64, Box::new(EmptyStorage));
        proto_rw.order_by_protocol();
        let disjoint_proto = Allocation::new(22, 64, Box::new(EmptyStorage));
        disjoint_proto.order_by_protocol();
        let disjoint_rw = Allocation::new(23, 64, Box::new(EmptyStorage));

        let tracker_a = Arc::new(WholeStepTracker::default());
        let tracker_b = Arc::new(WholeStepTracker::default());
        let tracker_c = Arc::new(WholeStepTracker::default());

        shared_rw.attach_whole_step(&tracker_a, true);
        proto_rw.attach_whole_step(&tracker_a, true);
        shared_rw.attach_whole_step(&tracker_b, true);
        disjoint_rw.attach_whole_step(&tracker_c, true);

        let epoch_before = WholeStepTracker::global_quarantine_epoch();

        // (a) Two concurrent permits on the same graph A: permit 1 enters
        //     submission order and quarantines; permit 2 rechecks under
        //     submission order and MUST be rejected before issuing.
        let permit_a1 = tracker_a.acquire_for_launch(true).unwrap();
        let permit_a2 = tracker_a.acquire_for_launch(true).unwrap();
        permit_a1.quarantine_unfenced(ExecutionError::DeviceLost(
            "simulated post-launch event failure on graph A".into(),
        ));
        assert!(WholeStepTracker::global_quarantine_epoch() > epoch_before);
        assert!(
            matches!(tracker_a.check_not_quarantined(), Err(ExecutionError::DeviceLost(_))),
            "second concurrent permit on same graph A must fail recheck under submission order"
        );
        drop(permit_a2);

        // (b) Overlapping graph B sharing `shared_rw` with quarantined graph A:
        //     B's own tracker is not quarantined, but `check_whole_step_quarantine`
        //     and `Compute` `queue_order_into` on `shared_rw` MUST fail fast,
        //     while disjoint graph C continues making progress.
        assert!(tracker_b.check_not_quarantined().is_ok());
        assert!(
            matches!(
                shared_rw.check_whole_step_quarantine(true),
                Err(ExecutionError::DeviceLost(_))
            ),
            "overlapping graph B must see graph A quarantine on shared mutable binding"
        );
        let mut fences = Vec::new();
        assert!(
            matches!(
                shared_rw.queue_order_into(NativeQueue::Compute, true, &mut fences),
                Err(ExecutionError::DeviceLost(_))
            ),
            "ordinary Compute on shared_rw must not bypass graph A quarantine"
        );
        assert!(
            matches!(
                shared_rw.queue_order_into(NativeQueue::Compute, false, &mut fences),
                Err(ExecutionError::DeviceLost(_))
            ),
            "ordinary Compute read on shared_rw written by quarantined graph A must fail"
        );

        // (c) Protocol-ordered Fill on affected `proto_rw` MUST fail fast,
        //     while protocol-ordered Fill on `disjoint_proto` and graph C succeed.
        assert!(
            matches!(
                proto_rw.queue_order_into(NativeQueue::Fill, true, &mut fences),
                Err(ExecutionError::DeviceLost(_))
            ),
            "protocol Fill write on affected storage must not bypass quarantine"
        );
        assert!(
            matches!(
                proto_rw.queue_order_into(NativeQueue::Fill, false, &mut fences),
                Err(ExecutionError::DeviceLost(_))
            ),
            "protocol Fill read on affected storage written by quarantined graph must fail"
        );
        disjoint_proto
            .queue_order_into(NativeQueue::Fill, true, &mut fences)
            .expect("protocol Fill on disjoint storage must proceed");
        disjoint_rw
            .check_whole_step_quarantine(true)
            .expect("disjoint graph C must proceed");
        let permit_c = tracker_c.acquire_for_launch(true).unwrap();
        tracker_c.check_not_quarantined().unwrap();
        drop(permit_c);
    }
}
