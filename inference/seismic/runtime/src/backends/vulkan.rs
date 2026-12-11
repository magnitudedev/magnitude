//! The Vulkan backend's composition (Vulkan backend spec §9): a native-only
//! opened device with no compiler target, discovery from the device floor,
//! and storage behind the shared allocation core.

use crate::devices::OpenError;
use crate::storage::{self, Allocation, AllocationLimits, Storage};
use crate::memory::DeviceStores;
use crate::native::abi::vulkan::VulkanFeatures;
use seismic_native_target::errors::{ExecutionError, TargetError};
use seismic_native_target::invocation::DeviceIdentity;
use seismic_topology::Executor;
use std::any::Any;
use std::sync::Arc;

/// Largest alignment an allocation may request; the block allocator admits
/// any power of two up to its block size.
const MAX_ALLOCATION_ALIGNMENT: u64 = 4096;

/// An opened Vulkan device: the service, its facts, and the stores its
/// storage kinds lie in.
pub(crate) struct VulkanOpened {
    identity: DeviceIdentity,
    service: seismic_vulkan::Device,
    memory: Arc<DeviceStores>,
}

impl VulkanOpened {
    pub(super) fn open(
        uuid: [u8; 16],
        info: &Executor,
        memory: Arc<DeviceStores>,
        probed: &seismic_vulkan::Probed,
    ) -> Result<Self, OpenError> {
        let stores = seismic_vulkan::MemoryStores {
            // The store of every kind the device's placements allocate in.
            kinds: memory.kind_stores(),
            host: memory.host_store(),
        };
        let service = seismic_vulkan::Device::open(uuid, stores, probed).map_err(|error| match error {
            seismic_vulkan::OpenError::Missing => OpenError::IdentityChanged(info.selector()),
            busy @ seismic_vulkan::OpenError::Busy(_) => OpenError::Backend(TargetError::DeviceBusy(busy.to_string())),
            other => OpenError::Backend(TargetError::DeviceUnavailable(other.to_string())),
        })?;
        Ok(Self {
            identity: storage::fresh_device_identity(),
            service,
            memory,
        })
    }

    pub(crate) fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    pub(crate) fn service(&self) -> &seismic_vulkan::Device {
        &self.service
    }

    /// The device features the generated prefix exposes.
    pub(crate) fn features(&self) -> VulkanFeatures {
        VulkanFeatures::of(
            &self.service.formation(),
            seismic_lang::device::UniversalGpuProperties::of(self.service.properties()),
        )
    }

    /// A buffer charged as `charge` says, landing on the first of its kinds
    /// with room, ordered by
    /// `access`'s hazard domain where given; it lies along the path of the
    /// kind it landed in ([`seismic_vulkan::Buffer::kind`]).
    pub(crate) fn allocate_contract(
        &self,
        charge: crate::memory::AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<storage::AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let crate::memory::AllocationCharge { entry, kinds } = charge;
        storage::allocate_in(self.allocation_limits(), &self.memory, bytes, alignment, access, || {
            let buffer = self.service.allocate_kinds(kinds, bytes, alignment, entry)?;
            let kind = buffer.kind();
            let storage: Box<dyn Storage> = Box::new(VulkanStorage { service: self.service.clone(), buffer: Arc::new(buffer) });
            Ok((kind, storage))
        })
    }

    /// One block of a granule pool, one memory object on the first kind of
    /// `kinds` with room and the buffer bound to it, lying along the landed
    /// kind's path (`driver::Opened::allocate_block`).
    pub(crate) fn allocate_block(
        &self,
        kinds: &[u32],
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<storage::AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        self.allocation_limits().admit_bytes(bytes)?;
        let buffer = self.service.allocate_block_kinds(kinds, bytes, entry, fill)?;
        let kind = buffer.kind();
        Ok(Allocation::new_in(
            storage::fresh_allocation_identity(),
            bytes,
            self.memory.path_of(kind),
            Box::new(VulkanStorage { service: self.service.clone(), buffer: Arc::new(buffer) }),
            Some(access),
        ))
    }


    fn allocation_limits(&self) -> AllocationLimits {
        AllocationLimits {
            max_allocation_bytes: self.service.info().limits.max_allocation_bytes,
            max_allocation_alignment: MAX_ALLOCATION_ALIGNMENT,
        }
    }

}

/// Storage of one buffer.
struct VulkanStorage {
    service: seismic_vulkan::Device,
    buffer: Arc<seismic_vulkan::Buffer>,
}

impl Storage for VulkanStorage {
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
        self.buffer.host_address()
    }
}

/// The device address of byte `offset` of a Vulkan allocation.
pub(crate) fn vulkan_address(allocation: &Allocation, offset: u64) -> u64 {
    vulkan_buffer(allocation).address() + offset
}

/// Byte `offset` of a Vulkan allocation as a transfer reaches it.
pub(crate) fn vulkan_transfer_end(allocation: &Allocation, offset: u64) -> seismic_vulkan::transfer::TransferEnd<'_> {
    seismic_vulkan::transfer::TransferEnd(vulkan_buffer(allocation), offset)
}

/// The Vulkan buffer of an allocation of a Vulkan device.
pub(crate) fn vulkan_buffer(allocation: &Allocation) -> &seismic_vulkan::Buffer {
    &allocation
        .storage()
        .as_any()
        .downcast_ref::<VulkanStorage>()
        .unwrap_or_else(|| panic!("Tensor allocation backend invariant violated after successful WrongDevice validation"))
        .buffer
}

/// The stores a test opens a device of `info` with: one unbounded store
/// for every kind and the host.
#[cfg(test)]
pub(crate) fn test_stores(info: &seismic_vulkan::DeviceInfo) -> seismic_vulkan::MemoryStores {
    let store: Arc<dyn crate::memory::Store> =
        Arc::new(seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam));
    let kinds = (0..info.memory.types.len() as u32).map(|kind| (kind, store.clone())).collect();
    seismic_vulkan::MemoryStores { kinds, host: store }
}

/// Direct `SpirvEmitter` version token for keying compiled SPIR-V pipelines
/// independently of `glslang` / `seismic_vulkan::formation::compiler()`.
pub(crate) const DIRECT_SPIRV_EMITTER_VERSION: &str = "seismic-spirv-emitter-v2";

/// Direct SPIR-V 1.5/1.6 toolchain for 4-layer compiler outputs on Vulkan,
/// forming validated SPIR-V modules into [`seismic_vulkan::formation::DirectModule`]
/// through [`crate::formation::ProgramFormer`].
pub(crate) struct VulkanSpirvToolchain {
    device: seismic_vulkan::Device,
    identity: seismic_native_target::ToolchainIdentity,
}

impl VulkanSpirvToolchain {
    pub(crate) fn new(device: seismic_vulkan::Device) -> Self {
        let material = format!(
            "vulkan-spirv;{};{}",
            DIRECT_SPIRV_EMITTER_VERSION,
            device.info().formation_identity(device.properties()),
        );
        let identity = seismic_native_target::ToolchainIdentity {
            namespace: "vulkan-spirv",
            material,
            stored: format!(
                "build {};spirv-pipelines-v2",
                seismic_vulkan::toolchain::FORMATION_BUILD
            ),
        };
        Self { device, identity }
    }
}

impl seismic_native_target::Toolchain for VulkanSpirvToolchain {
    type Artifact = seismic_vulkan::toolchain::SpirvPipelines;
    type Program = seismic_vulkan::formation::DirectModule;
    type Pending = seismic_vulkan::toolchain::SpirvPipelines;

    fn identity(&self) -> &seismic_native_target::ToolchainIdentity {
        &self.identity
    }

    fn compile(
        &self,
        source: &seismic_native_target::ProgramSource,
    ) -> Result<
        (
            seismic_vulkan::toolchain::SpirvPipelines,
            seismic_vulkan::formation::DirectModule,
        ),
        seismic_native_target::NativeCompilationError,
    > {
        let words = crate::compile_bridge::lookup_spirv_words(&source.text).map_err(|detail| {
            seismic_native_target::NativeCompilationError::MalformedToolchainOutput(detail)
        })?;
        let entries = source
            .entries
            .iter()
            .map(|entry| (words.as_ref(), entry))
            .collect::<Vec<_>>();
        let (program, pipelines) = seismic_vulkan::formation::DirectModule::compile(&self.device, &entries)?;
        let modules = source
            .entries
            .iter()
            .map(|entry| (entry.symbol.clone(), words.to_vec()))
            .collect();
        let artifact = seismic_vulkan::toolchain::SpirvPipelines::new(modules, pipelines);
        Ok((artifact, program))
    }

    fn artifact(
        &self,
        pending: seismic_vulkan::toolchain::SpirvPipelines,
    ) -> Result<Vec<u8>, seismic_native_target::NativeCompilationError> {
        Ok(pending.encode())
    }

    fn load(
        &self,
        artifact: &seismic_vulkan::toolchain::SpirvPipelines,
        entries: &[seismic_native_target::ProgramEntry],
    ) -> Result<seismic_vulkan::formation::DirectModule, seismic_native_target::Declined> {
        artifact.load(&self.device, entries)
    }

    fn statistics(
        program: &seismic_vulkan::formation::DirectModule,
        entry: usize,
    ) -> &[seismic_native_target::ProgramStatistic] {
        program.statistics(entry)
    }
}
