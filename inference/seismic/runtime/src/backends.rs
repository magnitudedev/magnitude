//! The runtime's one closed sum over supported backends.
//!
//! Backend crates remain generic and do not depend on the runtime.  This
//! module is the sole composition root which turns their device services,
//! executors, and toolchains into the public device API.

use crate::api::device::DeviceInner;
use crate::devices::OpenError;
use crate::formation::ProgramFormer;
use crate::memory::{AllocationCharge, DeviceStores};
use crate::storage::{self, AccessGroup, Allocation, AllocationLimits, Storage};
use seismic_discovery::ObservationError;
use seismic_lang::ids::RepresentationId;
use seismic_native_target::errors::{ExecutionError, TargetError};
use seismic_native_target::graph_cost::GraphCost;
use seismic_native_target::invocation::DeviceIdentity;
use seismic_native_target::{Programs, Toolchain};
use seismic_topology::{Contract, DeviceTopology, Executor, ExecutorSelector};
use std::any::Any;
use std::sync::Arc;

#[cfg(not(target_os = "macos"))]
pub(crate) mod vulkan;
#[cfg(not(target_os = "macos"))]
pub(crate) use vulkan::{VulkanOpened, vulkan_address, vulkan_buffer, vulkan_transfer_end};

/// An opened CPU device: the host buffer allocator, worker pool executor, and
/// the stores its storage kinds lie in.
pub(crate) struct CpuOpened {
    pub(crate) caller_only: bool,
    identity: DeviceIdentity,
    service: seismic_cpu::Device,
    executor: seismic_cpu::Executor,
    memory: Arc<DeviceStores>,
}

impl CpuOpened {
    pub(crate) fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    pub(crate) fn executor(&self) -> &seismic_cpu::Executor {
        &self.executor
    }

    fn allocation_limits(&self) -> AllocationLimits {
        AllocationLimits {
            max_allocation_bytes: seismic_cpu::MAX_ALLOCATION_BYTES,
            max_allocation_alignment: seismic_cpu::SCRATCH_ALIGNMENT,
        }
    }

    pub(crate) fn allocate_contract(
        &self,
        charge: AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let AllocationCharge { entry, kinds } = charge;
        storage::allocate_in(
            self.allocation_limits(),
            &self.memory,
            bytes,
            alignment,
            access,
            || {
                allocate_across_kinds(kinds, |kind| {
                    let buffer = self.service.allocate(kind, bytes, alignment, entry)?;
                    let storage: Box<dyn Storage> = Box::new(CpuStorage {
                        service: self.service,
                        buffer,
                    });
                    Ok((kind, storage))
                })
            },
        )
    }

    pub(crate) fn allocate_block(
        &self,
        kind: u32,
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        self.allocation_limits().admit_bytes(bytes)?;
        let buffer = self.service.allocate_block(kind, bytes, entry, fill)?;
        Ok(Allocation::new_in(
            storage::fresh_allocation_identity(),
            bytes,
            self.memory.path_of(kind),
            Box::new(CpuStorage {
                service: self.service,
                buffer,
            }),
            Some(access),
        ))
    }

    pub(crate) fn allocate_read_only_storage_with(
        &self,
        bytes: u64,
        alignment: u64,
        make: impl FnOnce(&seismic_cpu::Device) -> Result<seismic_cpu::Buffer, ExecutionError>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let kind = self.memory.kinds(seismic_topology::Contract::DeviceOnly)[0];
        storage::allocate_in(self.allocation_limits(), &self.memory, bytes, alignment, None, || {
            let buffer = make(&self.service)?;
            let storage: Box<dyn Storage> = Box::new(CpuReadOnlyStorage {
                service: self.service,
                buffer,
            });
            Ok((kind, storage))
        })
    }
}

struct CpuStorage {
    service: seismic_cpu::Device,
    buffer: seismic_cpu::WritableBuffer,
}

impl Storage for CpuStorage {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        use std::borrow::Borrow;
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

struct CpuReadOnlyStorage {
    service: seismic_cpu::Device,
    buffer: seismic_cpu::Buffer,
}

impl Storage for CpuReadOnlyStorage {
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

pub(crate) fn cpu_buffer(allocation: &Allocation) -> &seismic_cpu::Buffer {
    use std::borrow::Borrow;
    let storage = allocation.storage().as_any();
    storage
        .downcast_ref::<CpuStorage>()
        .map(|s| s.buffer.borrow())
        .or_else(|| storage.downcast_ref::<CpuReadOnlyStorage>().map(|s| &s.buffer))
        .unwrap_or_else(|| {
            panic!("CPU tensor allocation backend invariant violated after WrongDevice validation")
        })
}

/// An opened Metal device.
#[cfg(target_os = "macos")]
pub(crate) struct MetalOpened {
    identity: DeviceIdentity,
    service: Arc<seismic_metal::MetalDevice>,
    info: seismic_metal::MetalDeviceInfo,
    memory: Arc<DeviceStores>,
}

#[cfg(target_os = "macos")]
impl MetalOpened {
    pub(crate) fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    pub(crate) fn service(&self) -> &Arc<seismic_metal::MetalDevice> {
        &self.service
    }

    pub(crate) fn info(&self) -> &seismic_metal::MetalDeviceInfo {
        &self.info
    }

    pub(crate) fn max_workgroup_bytes(&self) -> u64 {
        self.info.properties().shared_bytes_per_group.get()
    }

    pub(crate) fn max_grid(&self) -> [u64; 3] {
        [seismic_metal::device_info::MSL_GRID_INDEX_MAX; 3]
    }

    fn allocation_limits(&self) -> AllocationLimits {
        AllocationLimits {
            max_allocation_bytes: self.info.max_buffer_bytes,
            max_allocation_alignment: self.info.buffer_alignment,
        }
    }

    pub(crate) fn allocate_contract(
        &self,
        charge: AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let AllocationCharge { entry, kinds } = charge;
        storage::allocate_in(
            self.allocation_limits(),
            &self.memory,
            bytes,
            alignment,
            access,
            || {
                allocate_across_kinds(kinds, |kind| {
                    let buffer = self.service.allocate(kind, bytes, alignment, entry)?;
                    let storage: Box<dyn Storage> = Box::new(MetalStorage {
                        service: self.service.clone(),
                        buffer,
                    });
                    Ok((kind, storage))
                })
            },
        )
    }

    pub(crate) fn allocate_block(
        &self,
        kind: u32,
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        self.allocation_limits().admit_bytes(bytes)?;
        let buffer = self.service.allocate_block(kind, bytes, entry, fill)?;
        Ok(Allocation::new_in(
            storage::fresh_allocation_identity(),
            bytes,
            self.memory.path_of(kind),
            Box::new(MetalStorage {
                service: self.service.clone(),
                buffer,
            }),
            Some(access),
        ))
    }

    pub(crate) fn allocate_read_only_storage_with(
        &self,
        bytes: u64,
        alignment: u64,
        make: impl FnOnce(&seismic_metal::MetalDevice) -> Result<seismic_metal::MetalBuffer, ExecutionError>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let kind = self.memory.kinds(seismic_topology::Contract::DeviceOnly)[0];
        storage::allocate_in(self.allocation_limits(), &self.memory, bytes, alignment, None, || {
            let buffer = make(&self.service)?;
            let storage: Box<dyn Storage> = Box::new(MetalReadOnlyStorage {
                service: self.service.clone(),
                buffer,
            });
            Ok((kind, storage))
        })
    }
}

#[cfg(target_os = "macos")]
struct MetalStorage {
    service: Arc<seismic_metal::MetalDevice>,
    buffer: seismic_metal::WritableMetalBuffer,
}

#[cfg(target_os = "macos")]
impl Storage for MetalStorage {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        use std::borrow::Borrow;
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

#[cfg(target_os = "macos")]
struct MetalReadOnlyStorage {
    service: Arc<seismic_metal::MetalDevice>,
    buffer: seismic_metal::MetalBuffer,
}

#[cfg(target_os = "macos")]
impl Storage for MetalReadOnlyStorage {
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

#[cfg(target_os = "macos")]
pub(crate) fn metal_buffer(allocation: &Allocation) -> &seismic_metal::MetalBuffer {
    use std::borrow::Borrow;
    let storage = allocation.storage().as_any();
    storage
        .downcast_ref::<MetalStorage>()
        .map(|s| s.buffer.borrow())
        .or_else(|| storage.downcast_ref::<MetalReadOnlyStorage>().map(|s| &s.buffer))
        .unwrap_or_else(|| {
            panic!("Metal tensor allocation backend invariant violated after WrongDevice validation")
        })
}

/// An opened CUDA device.
pub(crate) struct CudaOpened {
    identity: DeviceIdentity,
    service: seismic_cuda::Device,
    info: seismic_cuda::CudaDeviceInfo,
    memory: Arc<DeviceStores>,
}

impl CudaOpened {
    pub(crate) fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    pub(crate) fn service(&self) -> &seismic_cuda::Device {
        &self.service
    }

    pub(crate) fn info(&self) -> &seismic_cuda::CudaDeviceInfo {
        &self.info
    }

    pub(crate) fn max_workgroup_bytes(&self) -> u64 {
        self.info.properties.shared_bytes_per_group.get()
    }

    pub(crate) fn max_grid(&self) -> [u64; 3] {
        [
            self.info.properties.max_grid_x.get(),
            self.info.properties.max_grid_y.get(),
            self.info.properties.max_grid_z.get(),
        ]
    }

    fn allocation_limits(&self) -> AllocationLimits {
        AllocationLimits {
            max_allocation_bytes: seismic_cuda::max_allocation_bytes(self.info.global_memory_bytes),
            max_allocation_alignment: seismic_cuda::ALLOCATION_ALIGNMENT,
        }
    }

    pub(crate) fn allocate_contract(
        &self,
        charge: AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let AllocationCharge { entry, kinds } = charge;
        storage::allocate_in(
            self.allocation_limits(),
            &self.memory,
            bytes,
            alignment,
            access,
            || {
                allocate_across_kinds(kinds, |kind| {
                    let buffer = self.service.allocate(kind, bytes, alignment, entry)?;
                    let storage: Box<dyn Storage> = Box::new(CudaStorage {
                        service: self.service.clone(),
                        buffer,
                    });
                    Ok((kind, storage))
                })
            },
        )
    }

    pub(crate) fn allocate_block(
        &self,
        kind: u32,
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        self.allocation_limits().admit_bytes(bytes)?;
        let buffer = self.service.allocate_block(kind, bytes, entry, fill)?;
        Ok(Allocation::new_in(
            storage::fresh_allocation_identity(),
            bytes,
            self.memory.path_of(kind),
            Box::new(CudaStorage {
                service: self.service.clone(),
                buffer,
            }),
            Some(access),
        ))
    }
}

struct CudaStorage {
    service: seismic_cuda::Device,
    buffer: seismic_cuda::Buffer,
}

impl Storage for CudaStorage {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        self.service.read(&self.buffer, offset, into)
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

pub(crate) fn cuda_buffer(allocation: &Allocation) -> &seismic_cuda::Buffer {
    let storage = allocation.storage().as_any();
    storage
        .downcast_ref::<CudaStorage>()
        .map(|s| &s.buffer)
        .unwrap_or_else(|| {
            panic!("CUDA tensor allocation backend invariant violated after WrongDevice validation")
        })
}

pub(crate) fn cuda_buffer_storage(
    service: &seismic_cuda::Device,
    buffer: seismic_cuda::Buffer,
) -> Box<dyn Storage> {
    Box::new(CudaStorage {
        service: service.clone(),
        buffer,
    })
}

/// One opened backend.
pub(crate) enum OpenedKind {
    Cpu(Arc<CpuOpened>),
    #[cfg(target_os = "macos")]
    Metal(Arc<MetalOpened>),
    Cuda(Arc<CudaOpened>),
    #[cfg(not(target_os = "macos"))]
    Vulkan(Arc<VulkanOpened>),
}

/// Opens one executor of `topology`, revalidating its native identity, with
/// its allocations charged to `memory`.
pub(crate) fn open(
    info: Executor,
    topology: Arc<DeviceTopology>,
    memory: Arc<DeviceStores>,
    memory_limits: Arc<seismic_topology::MemoryLimits>,
    options: crate::artifacts::DeviceOptions,
    qualification: Option<&crate::devices::Qualification>,
) -> Result<Arc<DeviceInner>, OpenError> {
    open_placement(info, topology, memory, memory_limits, options, qualification, None)
}

pub(crate) fn open_caller(
    info: Executor,
    topology: Arc<DeviceTopology>,
    memory: Arc<DeviceStores>,
    memory_limits: Arc<seismic_topology::MemoryLimits>,
    artifacts: Arc<crate::artifacts::ProgramStore>,
) -> Result<Arc<DeviceInner>, OpenError> {
    let caller = seismic_cpu::open_caller(memory.store(Contract::DeviceOnly)).map_err(OpenError::Backend)?;
    let options = crate::artifacts::DeviceOptions { artifacts: Some(artifacts), graph_cost: None };
    open_placement(info, topology, memory, memory_limits, options, None, Some(caller))
}

fn open_placement(
    info: Executor,
    topology: Arc<DeviceTopology>,
    memory: Arc<DeviceStores>,
    memory_limits: Arc<seismic_topology::MemoryLimits>,
    options: crate::artifacts::DeviceOptions,
    qualification: Option<&crate::devices::Qualification>,
    caller: Option<seismic_cpu::OpenedCpu>,
) -> Result<Arc<DeviceInner>, OpenError> {
    let selector = info.selector();
    let (store, probes) = match qualification {
        Some(session) => (session.store(), session.store()),
        None => (
            options.artifacts.unwrap_or_else(crate::artifacts::ProgramStore::user),
            crate::artifacts::ProgramStore::user(),
        ),
    };
    let mut graph_cost = GraphCost::None;
    let given = options.graph_cost;
    if given.is_some_and(|cost| !cost.applies_to(info.backend())) {
        return Err(open_error(ExecutionError::SubmissionFailed(
            "recorded graph cost is incompatible with the executor".into(),
        )));
    }
    let (kind, programs) = match selector {
        ExecutorSelector::HostCpu => {
            // CPU permissions can change between inventory and open. Recheck
            // the reported width against the process entitlement, excluding
            // any temporary placement owned by this runtime.
            let caller_only = caller.is_some();
            let seismic_cpu::OpenedCpu { service, executor } = match caller {
                Some(caller) => caller,
                None => seismic_cpu::open_reported(
                    &seismic_discovery::unplaced_processors(),
                    info.properties(),
                    memory.store(Contract::DeviceOnly),
                ).map_err(OpenError::Backend)?,
            };
            let kind = OpenedKind::Cpu(Arc::new(CpuOpened {
                caller_only,
                identity: storage::fresh_device_identity(),
                service,
                executor,
                memory: memory.clone(),
            }));
            (kind, DevicePrograms::Cpu { formed: Default::default() })
        }
        #[cfg(target_os = "macos")]
        ExecutorSelector::Metal { registry_id } => {
            let handle = seismic_metal::DeviceHandle::discover()
                .map_err(OpenError::Backend)?
                .into_iter()
                .find(|handle| handle.try_registry_id().ok() == Some(registry_id))
                .ok_or(OpenError::IdentityChanged(selector))?;
            let service = Arc::new(
                seismic_metal::MetalDevice::open(handle.clone(), memory.store(Contract::DeviceOnly))
                    .map_err(OpenError::Backend)?,
            );
            let device_info =
                seismic_metal::profile::open_device(&service, &*probes).map_err(OpenError::Backend)?;
            let metal = DeviceFormer::new(
                seismic_metal::toolchain::MetalToolchain::new((*service).clone(), &device_info),
                &store,
            );
            let kind = OpenedKind::Metal(Arc::new(MetalOpened {
                identity: storage::fresh_device_identity(),
                service,
                info: device_info,
                memory: memory.clone(),
            }));
            (kind, DevicePrograms::Metal { metal })
        }
        ExecutorSelector::Cuda { uuid } => {
            let mut ordinal = None;
            for index in 0..seismic_cuda::device_count().map_err(OpenError::Backend)? {
                if seismic_cuda::describe(index).map_err(OpenError::Backend)?.uuid == uuid {
                    ordinal = Some(index);
                    break;
                }
            }
            let ordinal = ordinal.ok_or(OpenError::IdentityChanged(selector))?;
            let stores = seismic_cuda::CudaStores {
                device: memory.store(Contract::DeviceOnly),
                host: memory.host_store(),
            };
            let seismic_cuda::OpenedCuda { service, info: device_info } =
                seismic_cuda::open(ordinal, stores).map_err(OpenError::Backend)?;
            let capability = device_info.compute_capability;
            let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
            let cuda = DeviceFormer::new(
                seismic_cuda::toolchain::CudaToolchain::new(service.clone(), architecture),
                &store,
            );
            let cuda_ptx = DeviceFormer::new(
                seismic_cuda::toolchain::CudaPtxToolchain::new(service.clone(), architecture),
                &store,
            );
            graph_cost = match given {
                Some(cost) => {
                    service.set_graph_cost(cost);
                    cost
                }
                None => seismic_cuda::graph_cost(&service, cuda_ptx.programs()).map_err(open_error)?,
            };
            let kind = OpenedKind::Cuda(Arc::new(CudaOpened {
                identity: storage::fresh_device_identity(),
                service,
                info: device_info,
                memory: memory.clone(),
            }));
            (kind, DevicePrograms::Cuda { cuda, cuda_ptx })
        }
        #[cfg(not(target_os = "macos"))]
        ExecutorSelector::Vulkan { uuid } => {
            let identity = topology
                .executor_identity(info.id())
                .expect("the executor is of its topology");
            let probed = crate::probes::stored(&*probes, &identity, seismic_vulkan::probe::REVISION);
            let opened = VulkanOpened::open(uuid, &info, memory.clone(), &probed)?;
            let vulkan = DeviceFormer::new(
                seismic_vulkan::toolchain::VulkanToolchain::new(opened.service().clone()),
                &store,
            );
            let vulkan_spirv =
                DeviceFormer::new(vulkan::VulkanSpirvToolchain::new(opened.service().clone()), &store);
            graph_cost = given.map_or_else(
                || seismic_vulkan::graph_cost(opened.service(), vulkan.programs()).map_err(open_error),
                Ok,
            )?;
            (
                OpenedKind::Vulkan(Arc::new(opened)),
                DevicePrograms::Vulkan { vulkan, vulkan_spirv },
            )
        }
        #[cfg(not(target_os = "macos"))]
        ExecutorSelector::Metal { .. } => unreachable!("this build discovers no Metal executor"),
        #[cfg(target_os = "macos")]
        ExecutorSelector::Vulkan { .. } => unreachable!("this build discovers no Vulkan executor"),
    };
    let properties = match &kind {
        OpenedKind::Cpu(opened) => {
            seismic_lang::device::DeviceProperties::Cpu(*opened.executor().properties())
        }
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => {
            seismic_lang::device::DeviceProperties::Metal(*opened.info().properties())
        }
        OpenedKind::Cuda(opened) => {
            seismic_lang::device::DeviceProperties::Cuda(opened.info().properties)
        }
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            seismic_lang::device::DeviceProperties::Vulkan(*opened.service().properties())
        }
    };
    let identity = topology
        .executor_identity(info.id())
        .expect("the executor is of its topology");
    let calibration = crate::hardware_profile::load_or_probe(
        &*probes,
        &identity,
        topology.physical_device(info.physical())
            .expect("the opened executor belongs to its topology"),
        &info,
        &kind,
        &properties,
        &programs,
        &memory,
    )
    .map_err(OpenError::Calibration)?;
    static NEXT_DEVICE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let device_id = crate::execution::reserve_ids(&NEXT_DEVICE_ID, 1);
    let test = seismic_lang::registry::TestDevice::opened(info.backend());
    Ok(Arc::new(DeviceInner {
        selections: Default::default(),
        caller: Default::default(),
        qualification: qualification.map(crate::devices::Qualification::log),
        device_id,
        test,
        info,
        topology,
        memory,
        memory_limits,
        capabilities: std::sync::OnceLock::new(),
        kind,
        properties,
        calibration,
        programs,
        formation_trace: Default::default(),
        trace: std::sync::Mutex::new(None),
        artifacts: store,
        native: crate::native::NativeState::default(),
        pending_slab_repairs: crate::pool::PendingSlabRepairs::default(),
        graph_cost,
    }))
}

/// One toolchain's former on an opened device, and the same former as the
/// backend code that forms through it takes it ([`seismic_native_target::Programs`]).
pub(crate) struct DeviceFormer<T: Toolchain> {
    former: Arc<ProgramFormer<T>>,
    programs: Arc<dyn Programs<T>>,
}

impl<T: Toolchain> DeviceFormer<T> {
    fn new(toolchain: T, store: &Arc<crate::artifacts::ProgramStore>) -> Self {
        let former = Arc::new(ProgramFormer::new(toolchain, store.clone()));
        Self {
            programs: former.clone(),
            former,
        }
    }

    pub(crate) fn programs(&self) -> &Arc<dyn Programs<T>> {
        &self.programs
    }
}

impl<T: Toolchain> std::ops::Deref for DeviceFormer<T> {
    type Target = ProgramFormer<T>;

    fn deref(&self) -> &ProgramFormer<T> {
        &self.former
    }
}

/// The program formers of an opened device, one for each toolchain its
/// backend forms programs with, all over the device's store.
pub(crate) enum DevicePrograms {
    Cpu { formed: std::sync::Mutex<crate::formation::FormedPrograms> },
    #[cfg(target_os = "macos")]
    Metal {
        metal: DeviceFormer<seismic_metal::toolchain::MetalToolchain>,
    },
    Cuda {
        cuda: DeviceFormer<seismic_cuda::toolchain::CudaToolchain>,
        cuda_ptx: DeviceFormer<seismic_cuda::toolchain::CudaPtxToolchain>,
    },
    #[cfg(not(target_os = "macos"))]
    Vulkan {
        vulkan: DeviceFormer<seismic_vulkan::toolchain::VulkanToolchain>,
        vulkan_spirv: DeviceFormer<vulkan::VulkanSpirvToolchain>,
    },
}

impl DevicePrograms {
    pub(crate) fn staff(&self, workers: Option<Arc<seismic_native_target::workers::Workers>>) {
        match self {
            Self::Cpu { .. } => {}
            #[cfg(target_os = "macos")]
            Self::Metal { metal } => metal.staff(workers),
            Self::Cuda { cuda, cuda_ptx } => {
                cuda.staff(workers.clone());
                cuda_ptx.staff(workers);
            }
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan { vulkan, vulkan_spirv } => {
                vulkan.staff(workers.clone());
                vulkan_spirv.staff(workers);
            }
        }
    }

    pub(crate) fn workers(&self) -> Option<Arc<seismic_native_target::workers::Workers>> {
        match self {
            Self::Cpu { .. } => None,
            #[cfg(target_os = "macos")]
            Self::Metal { metal } => metal.workers(),
            Self::Cuda { cuda, .. } => cuda.workers(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan { vulkan, .. } => vulkan.workers(),
        }
    }

    pub(crate) fn toolchain(&self) -> Option<&seismic_native_target::ToolchainIdentity> {
        match self {
            Self::Cpu { .. } => None,
            #[cfg(target_os = "macos")]
            Self::Metal { metal } => Some(metal.toolchain().identity()),
            Self::Cuda { cuda, .. } => Some(cuda.toolchain().identity()),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan { vulkan, .. } => Some(vulkan.toolchain().identity()),
        }
    }

    pub(crate) fn programs_formed(&self) -> crate::formation::FormedPrograms {
        match self {
            Self::Cpu { formed } => *formed.lock().expect("CPU formation tally lock poisoned"),
            #[cfg(target_os = "macos")]
            Self::Metal { metal } => metal.programs_formed(),
            Self::Cuda { cuda, cuda_ptx } => {
                [cuda.programs_formed(), cuda_ptx.programs_formed()].into_iter().sum()
            }
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan { vulkan, vulkan_spirv } => {
                [vulkan.programs_formed(), vulkan_spirv.programs_formed()].into_iter().sum()
            }
        }
    }

    pub(crate) fn release_formation_cache(&self) {
        match self {
            Self::Cpu { .. } => {}
            #[cfg(target_os = "macos")]
            Self::Metal { metal } => metal.clear_stored(),
            Self::Cuda { cuda, cuda_ptx } => {
                cuda.clear_stored();
                cuda_ptx.clear_stored();
            }
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan { vulkan, vulkan_spirv } => {
                vulkan.clear_stored();
                vulkan_spirv.clear_stored();
            }
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn metal(&self) -> &ProgramFormer<seismic_metal::toolchain::MetalToolchain> {
        let Self::Metal { metal } = self else {
            unreachable!("a Metal device forms Metal programs");
        };
        metal
    }

    pub(crate) fn cuda(&self) -> &ProgramFormer<seismic_cuda::toolchain::CudaToolchain> {
        let Self::Cuda { cuda, .. } = self else {
            unreachable!("a CUDA device forms CUDA programs");
        };
        cuda
    }

    pub(crate) fn cuda_ptx(&self) -> &ProgramFormer<seismic_cuda::toolchain::CudaPtxToolchain> {
        let Self::Cuda { cuda_ptx, .. } = self else {
            unreachable!("a CUDA device forms CUDA PTX programs");
        };
        cuda_ptx
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn vulkan(&self) -> &ProgramFormer<seismic_vulkan::toolchain::VulkanToolchain> {
        let Self::Vulkan { vulkan, .. } = self else {
            unreachable!("a Vulkan device forms Vulkan programs");
        };
        vulkan
    }

    #[cfg(not(target_os = "macos"))]
    pub(crate) fn vulkan_spirv(&self) -> &ProgramFormer<vulkan::VulkanSpirvToolchain> {
        let Self::Vulkan { vulkan_spirv, .. } = self else {
            unreachable!("a Vulkan device forms Vulkan SPIR-V programs");
        };
        vulkan_spirv
    }
}

impl DeviceInner {
    pub(crate) fn allocate_contract(
        &self,
        charge: AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("DeviceInner::allocate_contract");
        self.ran_work();
        self.kind.allocate_contract(charge, bytes, alignment, access)
    }

    pub(crate) fn allocate_block(
        &self,
        kinds: &[u32],
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("DeviceInner::allocate_block");
        self.ran_work();
        self.kind.allocate_block(kinds, bytes, entry, access, fill)
    }

    pub(crate) fn map_read_only_host_region(
        &self,
        region: crate::api::HostRegion,
        alignment: u64,
    ) -> Result<Arc<Allocation>, crate::api::TensorError> {
        seismic_memory::assert_blocking_allocation_allowed("DeviceInner::map_read_only_host_region");
        self.ran_work();
        self.kind
            .map_read_only_host_region(region, alignment)
            .map_err(crate::api::TensorError::Execution)
    }

    /// Wait until every parked/active host-gated submission on this device's
    /// compute queue has opened/drained, outside any submission-order or pool
    /// locks. Used by synchronous pool reclaim (`Pool::return_freed_sync`)
    /// after non-blocking compaction deferred behind a parked host gate.
    pub(crate) fn wait_host_gates_open(&self) -> Result<(), ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("DeviceInner::wait_host_gates_open");
        match &self.kind {
            #[cfg(not(target_os = "macos"))]
            OpenedKind::Vulkan(opened) => opened.service().wait_host_gates_open(),
            OpenedKind::Cuda(opened) => {
                drop(opened.service().drain_host_gated_flights()?);
                Ok(())
            }
            OpenedKind::Cpu(_) => Ok(()),
            #[cfg(target_os = "macos")]
            OpenedKind::Metal(_) => Ok(()),
        }
    }
}

fn open_error(error: ExecutionError) -> OpenError {
    OpenError::Backend(TargetError::DeviceUnavailable(error.to_string()))
}

impl OpenedKind {
    pub(crate) fn cuda_free(&self) -> Option<Result<u64, ObservationError>> {
        match self {
            Self::Cuda(device) => Some(
                device
                    .service()
                    .memory_info()
                    .map(|info| info.free_bytes)
                    .map_err(|error| ObservationError::Failed(error.to_string())),
            ),
            _ => None,
        }
    }

    pub(crate) fn cuda_compute_stream_raw(&self) -> Option<*mut std::ffi::c_void> {
        match self {
            Self::Cuda(device) => Some(device.service().compute_stream_raw()),
            _ => None,
        }
    }

    pub(crate) fn cuda_ordinal(&self) -> Option<u32> {
        match self {
            Self::Cuda(device) => Some(device.service().ordinal()),
            _ => None,
        }
    }

    pub(crate) fn capabilities(&self) -> Vec<String> {
        Vec::new()
    }

    pub(crate) fn identity(&self) -> DeviceIdentity {
        match self {
            Self::Cpu(device) => device.identity(),
            #[cfg(target_os = "macos")]
            Self::Metal(device) => device.identity(),
            Self::Cuda(device) => device.identity(),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(device) => device.identity(),
        }
    }

    pub(crate) fn tuning_identity(&self) -> String {
        match self {
            Self::Cpu(device) if device.caller_only => format!("{};caller", device.executor().tuning_identity()),
            Self::Cpu(device) => device.executor().tuning_identity(),
            #[cfg(target_os = "macos")]
            Self::Metal(device) => device.info().tuning_material(),
            Self::Cuda(device) => {
                let info = device.info();
                format!(
                    "cuda;sm {};multiprocessors {};driver {}",
                    info.compute_capability,
                    info.properties.units.get(),
                    info.driver_api
                )
            }
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(device) => device.service().info().tuning_identity(),
        }
    }

    pub(crate) fn supports_representation(&self, representation: RepresentationId) -> bool {
        let _ = seismic_lang::registry::representation_info(representation);
        true
    }

    pub(crate) fn allocate_contract(
        &self,
        charge: AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        match self {
            Self::Cpu(device) => device.allocate_contract(charge, bytes, alignment, access),
            #[cfg(target_os = "macos")]
            Self::Metal(device) => device.allocate_contract(charge, bytes, alignment, access),
            Self::Cuda(device) => device.allocate_contract(charge, bytes, alignment, access),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(device) => device.allocate_contract(charge, bytes, alignment, access),
        }
    }

    fn allocate_block(
        &self,
        kinds: &[u32],
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        #[cfg(not(target_os = "macos"))]
        if let Self::Vulkan(device) = self {
            return device.allocate_block(kinds, bytes, entry, access, fill);
        }
        let allocate = |kind: u32| match self {
            Self::Cpu(device) => device.allocate_block(kind, bytes, entry, access.clone(), fill),
            #[cfg(target_os = "macos")]
            Self::Metal(device) => device.allocate_block(kind, bytes, entry, access.clone(), fill),
            Self::Cuda(device) => device.allocate_block(kind, bytes, entry, access.clone(), fill),
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(_) => unreachable!("Vulkan handles kinds directly above"),
        };
        allocate_across_kinds(kinds, allocate)
    }

    pub(crate) fn zeroed(
        &self,
        allocation: Arc<Allocation>,
        bytes: u64,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        seismic_memory::assert_blocking_allocation_allowed("OpenedKind::zeroed");
        match self {
            Self::Cpu(_) => {}
            #[cfg(target_os = "macos")]
            Self::Metal(_) => {}
            _ => storage::write_zeros(allocation.storage(), 0, bytes)?,
        }
        Ok(allocation)
    }

    fn map_read_only_host_region(
        &self,
        region: crate::api::HostRegion,
        alignment: u64,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        match self {
            Self::Cpu(device) => {
                let bytes = region.len() as u64;
                device.allocate_read_only_storage_with(bytes, alignment, |_| {
                    Ok(unsafe { seismic_cpu::Buffer::borrowed(region.pointer(), bytes, region.owner()) })
                })
            }
            #[cfg(target_os = "macos")]
            Self::Metal(device) => {
                let bytes = region.len() as u64;
                device.allocate_read_only_storage_with(bytes, alignment, |service| unsafe {
                    service.wrap_read_only_host_mapping(
                        region.pointer(),
                        region.len(),
                        region.owner(),
                    )
                })
            }
            _ => Err(ExecutionError::AllocationFailed(
                "read-only host mapping is unavailable on this backend".into(),
            )),
        }
    }

    pub(crate) fn allocation_address(&self, allocation: &Arc<Allocation>, offset: u64) -> u64 {
        match self {
            Self::Cpu(_) => cpu_buffer(allocation).data_pointer() as u64 + offset,
            #[cfg(target_os = "macos")]
            Self::Metal(_) => metal_buffer(allocation).gpu_address(offset),
            Self::Cuda(_) => cuda_buffer(allocation).pointer() + offset,
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan(_) => vulkan_address(allocation, offset),
        }
    }
}

/// Allocate in the first kind of `kinds` that admits it: a kind short of room
/// (any capacity refusal: [`ExecutionError::capacity_refusal`]) passes the
/// block to the next; any other failure returns immediately.
fn allocate_across_kinds<T>(
    kinds: &[u32],
    mut allocate: impl FnMut(u32) -> Result<T, ExecutionError>,
) -> Result<T, ExecutionError> {
    let (last, earlier) = kinds
        .split_last()
        .expect("a pool's store has a kind its contract places in");
    for &kind in earlier {
        match allocate(kind) {
            Err(ref error) if error.capacity_refusal().is_some() => continue,
            done => return done,
        }
    }
    allocate(*last)
}

#[cfg(test)]
mod tests {
    use super::allocate_across_kinds;
    use seismic_lang::registry::BackendName;
    use seismic_native_target::errors::{ExecutionError, RefusalReading};

    #[test]
    fn allocate_across_kinds_falls_back_on_capacity_and_device_refused() {
        let mut tried = Vec::new();
        let landed = allocate_across_kinds(&[1, 2, 3], |kind| {
            tried.push(kind);
            match kind {
                1 => Err(ExecutionError::AllocationCapacity {
                    available: 0,
                    required: 64u64.into(),
                }),
                2 => Err(ExecutionError::DeviceRefused {
                    required: 64,
                    reading: RefusalReading::Host,
                }),
                3 => Ok(kind),
                _ => unreachable!(),
            }
        })
        .expect("third kind admits");
        assert_eq!(landed, 3);
        assert_eq!(tried, vec![1, 2, 3]);
    }

    #[test]
    fn allocate_across_kinds_stops_on_non_capacity_error_and_returns_last_refusal() {
        let mut tried = Vec::new();
        let failed = allocate_across_kinds::<u32>(&[1, 2], |kind| {
            tried.push(kind);
            Err(ExecutionError::AllocationFailed(format!("kind {kind}")))
        });
        assert!(matches!(failed, Err(ExecutionError::AllocationFailed(_))));
        assert_eq!(tried, vec![1]);

        let mut tried = Vec::new();
        let lost = allocate_across_kinds::<u32>(&[1, 2], |kind| {
            tried.push(kind);
            Err(ExecutionError::DeviceLost(format!("kind {kind}")))
        });
        assert!(matches!(lost, Err(ExecutionError::DeviceLost(_))));
        assert_eq!(tried, vec![1]);

        let mut tried = Vec::new();
        let refused = allocate_across_kinds::<u32>(&[1, 2], |kind| {
            tried.push(kind);
            Err(ExecutionError::DeviceRefused {
                required: u64::from(kind),
                reading: RefusalReading::Host,
            })
        });
        assert!(matches!(
            refused,
            Err(ExecutionError::DeviceRefused { required: 2, .. })
        ));
        assert_eq!(tried, vec![1, 2]);
    }

    #[test]
    fn the_tuning_identity_names_the_toolchain_and_not_its_build() {
        let devices = crate::devices::Devices::discover(&[]).expect("device discovery");
        for backend in [BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
            let device = match devices.open_backend(backend) {
                Ok(device) => device,
                Err(_) if !(cfg!(target_os = "macos") && backend == BackendName::Metal) => continue,
                Err(error) => panic!("a Mac opens Metal: {error:?}"),
            };
            #[cfg(target_os = "macos")]
            if let super::OpenedKind::Metal(metal) = &device.kind {
                let os = metal.info().operating_system().to_owned();
                let toolchain = device.programs.toolchain().expect("Metal forms programs");
                assert!(toolchain.material.starts_with(&format!("metal;{os};msl-")));
            }
            let toolchain = device.programs.toolchain().expect("an accelerator forms programs");
            let tuning = device.tuning_identity();
            assert!(
                tuning.contains(&format!(";toolchain {}", toolchain.material)),
                "{tuning}"
            );
            assert!(!tuning.contains(&toolchain.stored), "{tuning}");
        }
    }
}
