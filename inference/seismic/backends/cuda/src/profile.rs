//! CUDA device discovery and hardware capability queries.

use crate::driver::{Driver, DriverError};
use seismic_native_target::errors::TargetError;
use std::ffi::{c_int, CStr};
use std::fmt;

/// Revision of the CUDA backend implementation.
pub const BACKEND_REVISION: &str = "seismic-cuda-v12";


/// The CUDA kernel parameter space in bytes, by driver generation: 32764
/// bytes with driver API 12.1+ on Volta and later, 4096 bytes before.
const KERNEL_PARAMETER_BYTES_LARGE: u64 = 32_764;
const KERNEL_PARAMETER_BYTES_CLASSIC: u64 = 4_096;

pub(crate) const fn kernel_parameter_bytes(driver_api: DriverApiVersion) -> u64 {
    if driver_api.0 >= DriverApiVersion::LARGE_PARAMETERS_MINIMUM.0 {
        KERNEL_PARAMETER_BYTES_LARGE
    } else {
        KERNEL_PARAMETER_BYTES_CLASSIC
    }
}

/// Per-device CUDA launch limits queried once from driver attributes, shared
/// by target discovery and direct launch validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceLaunchLimits {
    pub(crate) max_grid: [u64; 3],
    pub(crate) max_block: [u64; 3],
    pub(crate) max_shared_bytes: u64,
    pub(crate) max_param_bytes: u64,
}

impl DeviceLaunchLimits {
    pub(crate) fn query(driver: &Driver, ordinal: c_int) -> Result<Self, TargetError> {
        let unsigned = |key: i32| -> Result<u64, TargetError> {
            let value = driver.attribute(key, ordinal).map_err(unavailable)?;
            u32::try_from(value).map(u64::from).map_err(|_| {
                TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
            })
        };
        let version = driver.version().map_err(unavailable)?;
        let driver_api = DriverApiVersion(u32::try_from(version).map_err(|_| {
            TargetError::UnsupportedDriver(format!("driver API version {version}"))
        })?);
        Ok(Self {
            max_grid: [
                unsigned(attr::MAX_GRID_DIM_X)?,
                unsigned(attr::MAX_GRID_DIM_Y)?,
                unsigned(attr::MAX_GRID_DIM_Z)?,
            ],
            max_block: [
                unsigned(attr::MAX_BLOCK_DIM_X)?,
                unsigned(attr::MAX_BLOCK_DIM_Y)?,
                unsigned(attr::MAX_BLOCK_DIM_Z)?,
            ],
            max_shared_bytes: unsigned(attr::MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)?,
            max_param_bytes: kernel_parameter_bytes(driver_api),
        })
    }
}

/// Documented per-thread local memory limit of every supported compute
/// capability (CUDA programming guide, compute capability 2.x and later).
const LOCAL_BYTES_PER_THREAD: u64 = 512 * 1024;

/// Documented per-thread register ceiling of every supported compute
/// capability: the device's `registers_per_thread`.
const MAX_REGISTERS_PER_THREAD: u64 = 255;
/// Backend emission contract (`ptx::.maxnreg`), used by cooperative-grid
/// residency constraints. This is not driver reflection.
pub const CODEGEN_REGISTERS_PER_THREAD: u32 = 64;

/// `cuMemAlloc` returns allocations aligned to at least 256 bytes.
pub const ALLOCATION_ALIGNMENT: u64 = 256;

/// A CUDA compute capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeCapability {
    pub major: u16,
    pub minor: u16,
}

impl ComputeCapability {
    /// The locked CUDA semantic floor: Volta (`sm_70`, Independent Thread
    /// Scheduling with `shfl.sync`/`vote.sync`/`bar.warp.sync`). GPUs below
    /// `sm_70` decline in CUDA discovery and fall through to Vulkan.
    pub const SM70: Self = Self { major: 7, minor: 0 };

    /// Ampere (`sm_80`).
    pub const SM80: Self = Self { major: 8, minor: 0 };

    /// The first member of NVIDIA's Blackwell 10.x family. Family-specific
    /// PTX is used only when the opened driver's PTX toolchain also supports
    /// that target.
    pub const SM100: Self = Self {
        major: 10,
        minor: 0,
    };

    /// Unified-memory Blackwell (`sm_121`, e.g. NVIDIA GB10, RTX Spark N1X).
    pub const SM121: Self = Self {
        major: 12,
        minor: 1,
    };

    /// Numeric SM spelling (`major * 10 + minor`, e.g. `110` for `11.0`).
    pub const fn architecture(self) -> u32 {
        self.major as u32 * 10 + self.minor as u32
    }
}

impl fmt::Display for ComputeCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// The integer of `cuDriverGetVersion` (`major * 1000 + minor * 10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DriverApiVersion(pub u32);

impl DriverApiVersion {
    /// Minimum CUDA driver API for direct CUBINs emitted by the bundled NVRTC
    /// (minor-version compatibility; R525 for CUDA 12 on Linux and Windows x64,
    /// R580 for CUDA 13 on Windows ARM64). Not enforced as an admission floor
    /// for direct PTX emission.
    pub const MINIMUM: Self = Self(crate::nvrtc::BUNDLED_MAJOR * 1000);
    /// The 32 KiB kernel parameter space arrived with CUDA 12.1.
    pub const LARGE_PARAMETERS_MINIMUM: Self = Self(12_010);
    /// CUDA 12.9 carries PTX ISA 8.8, the first PTX revision with the
    /// `sm_100f` family target and family-level tcgen05 contract.
    pub const PTX_88_MINIMUM: Self = Self(12_090);

    pub const fn major(self) -> u32 {
        self.0 / 1000
    }
    pub const fn minor(self) -> u32 {
        (self.0 % 1000) / 10
    }

    /// Maximum PTX ISA `(major, minor)` supported by a CUDA driver reporting
    /// this `cuDriverGetVersion()` value.
    ///
    /// Derived monotonically from NVIDIA's CUDA-to-PTX ISA release mapping so
    /// codegen can intersect `(device_sm, driver_max_ptx)` with zero hardcoded
    /// driver floor.
    pub const fn max_ptx(self) -> (u8, u8) {
        let major = self.major();
        let minor = self.minor();
        match (major, minor) {
            (0..=8, _) => (0, 0),
            (9, 0) => (6, 0),
            (9, 1) => (6, 1),
            (9, _) => (6, 2),
            (10, 0) => (6, 3),
            (10, 1) => (6, 4),
            (10, _) => (6, 5),
            (11, m) if m <= 8 => (7, m as u8),
            (11, _) => (7, 8),
            (12, m) if m <= 5 => (8, m as u8),
            (12, 6) => (8, 5),
            (12, 7) => (8, 6),
            (12, 8) => (8, 7),
            (12, _) => (8, 8),
            (13, m) => (9, if m > 9 { 9 } else { m as u8 }),
            _ => (9, 9),
        }
    }
}

/// What the backend's kernels require of a device:
/// 1. the locked `sm_70` (Volta) semantic floor (above `sm_70`, instruction
///    selection is bounded by `(compute_capability, driver_max_ptx)` with no
///    hardcoded driver floor), and
/// 2. driver support for the CUDA graph lifecycle required by execution and
///    graph-memory measurement (rejecting incomplete CUDA shims such as ZLUDA
///    that stub `cuGraphAddKernelNode` / `cuGraphCreate` with
///    `CUDA_ERROR_NOT_SUPPORTED` 801).
///
/// Checking CUDA graph support here ensures discovery rejects an unusable CUDA
/// device with a typed reason so automatic selection can fall back cleanly to
/// Vulkan instead of admitting CUDA and failing during model load.
fn admit_device(
    ordinal: u32,
    name: &str,
    compute_capability: ComputeCapability,
) -> Result<(), TargetError> {
    admit_device_with(name, compute_capability, || {
        crate::graph_cost::probe_graph_support(ordinal)
    })
}

fn admit_device_with(
    name: &str,
    compute_capability: ComputeCapability,
    graph_support: impl FnOnce() -> Result<(), crate::graph_cost::GraphSupportError>,
) -> Result<(), TargetError> {
    if compute_capability < ComputeCapability::SM70 {
        return Err(TargetError::UnsupportedDevice(format!(
            "{name}: compute capability {compute_capability} is below the sm_70 floor (CUDA requires sm_70+; use Vulkan backend)"
        )));
    }
    graph_support().map_err(|error| match error {
        crate::graph_cost::GraphSupportError::MissingSymbol(symbol) => {
            TargetError::UnsupportedDriver(format!(
                "{name}: CUDA driver lacks required graph entry point `{symbol}`"
            ))
        }
        crate::graph_cost::GraphSupportError::Unsupported(driver_error) => {
            TargetError::UnsupportedDriver(format!(
                "{name}: CUDA driver does not support required CUDA graph operations ({driver_error})"
            ))
        }
        crate::graph_cost::GraphSupportError::ProbeFailed(detail) => {
            TargetError::UnsupportedDriver(format!(
                "{name}: CUDA graph support probe failed: {detail}"
            ))
        }
        crate::graph_cost::GraphSupportError::Busy(detail) => TargetError::DeviceBusy(detail),
    })?;
    Ok(())
}

/// Whether the device takes the `sm_100f` family target: PTX ISA 8.8 defines
/// the family for compute capabilities 10.0 and 10.3.
fn in_blackwell_100_family(
    compute_capability: ComputeCapability,
    driver_api: DriverApiVersion,
) -> bool {
    compute_capability.major == ComputeCapability::SM100.major
        && matches!(compute_capability.minor, 0 | 3)
        && driver_api >= DriverApiVersion::PTX_88_MINIMUM
}

impl fmt::Display for DriverApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major(), self.minor())
    }
}

/// The PTX virtual ISA every kernel of this backend is emitted for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxTarget {
    pub isa_major: u16,
    pub isa_minor: u16,
    /// Numeric SM spelling: 80 is `sm_80`.
    pub architecture: u16,
    pub feature_set: PtxFeatureSet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxFeatureSet {
    Baseline,
    Family,
}

impl PtxTarget {
    /// PTX 6.0 for `sm_70` (Volta): locked CUDA semantic floor with
    /// Independent Thread Scheduling (`shfl.sync`/`vote.sync`/`bar.warp.sync`).
    pub const BASELINE: Self = Self {
        isa_major: 6,
        isa_minor: 0,
        architecture: 70,
        feature_set: PtxFeatureSet::Baseline,
    };

    /// PTX 8.8's Blackwell-family target. Unlike a baseline `sm_100`
    /// target, `sm_100f` admits the tcgen05/TMEM instruction family and is
    /// valid only on members of that documented family.
    pub const BLACKWELL_100_FAMILY: Self = Self {
        isa_major: 8,
        isa_minor: 8,
        architecture: 100,
        feature_set: PtxFeatureSet::Family,
    };

    pub fn header(self) -> String {
        format!(
            ".version {}.{}\n.target sm_{}{}\n.address_size 64\n",
            self.isa_major,
            self.isa_minor,
            self.architecture,
            match self.feature_set {
                PtxFeatureSet::Baseline => "",
                PtxFeatureSet::Family => "f",
            }
        )
    }
}

/// Native tensor-memory availability of the exact opened target. The
/// dimensions and allocation unit are architectural properties of the
/// `sm_100f` family, not byte-storage estimates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorMemory {
    Unavailable,
    Tcgen05 {
        columns: u32,
        lanes: u32,
        cell_bits: u32,
        allocation_granularity_columns: u32,
    },
}

/// Everything CUDA knows about one opened device before planning.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CudaDeviceInfo {
    /// Driver device ordinal; the primary context of this ordinal is what
    /// native compilation and execution retain.
    pub device_ordinal: u32,
    pub compute_capability: ComputeCapability,
    pub driver_api: DriverApiVersion,
    /// Maximum PTX ISA `(major, minor)` supported by the loaded driver,
    /// derived from `cuDriverGetVersion()`.
    pub driver_max_ptx: (u8, u8),
    pub ptx: PtxTarget,
    pub tensor_memory: TensorMemory,
    /// The device's properties (`seismic_lang::device::cuda`): its
    /// multiprocessors, warp, block, register and shared-memory limits, L2
    /// and cooperative launch. No reliable pre-JIT register pressure model
    /// exists for PTX, so its register limits are reported specs, not constraints.
    pub properties: Properties,
    /// Fixed physical-register ceiling emitted on every entry.
    pub codegen_registers_per_thread: u32,
    /// `cuDeviceTotalMem`.
    pub global_memory_bytes: u64,
    /// The kernel parameter space, by driver generation.
    pub kernel_parameter_bytes: u64,
    /// `CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR`: maximum resident
    /// thread blocks per SM when reported by the driver (CUDA 11.0+).
    pub max_blocks_per_multiprocessor: Option<u32>,
    /// `CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR`, in 32-bit slots.
    pub max_registers_per_multiprocessor: u32,
    /// `CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_{X,Y,Z}`: per-axis maximum block dimensions.
    pub max_block_dim: [u32; 3],
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK`: static (non-opt-in)
    /// shared memory limit per thread block in bytes.
    pub max_static_shared_memory_per_block: u32,
    /// `CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK`: hardware/driver
    /// reserved shared memory per thread block in bytes (`0` when unsupported).
    pub reserved_shared_memory_per_block: u32,
}

pub use seismic_lang::device::cuda::Properties;

/// The device attributes a device's properties are established from
/// (`seismic_lang::device::cuda`), read once.
struct Attributes {
    multiprocessor_count: u64,
    warp_size: u64,
    max_threads_per_block: u64,
    max_threads_per_multiprocessor: u64,
    max_shared_memory_per_block_optin: u64,
    max_shared_memory_per_multiprocessor: u64,
    max_grid_dim_x: u64,
    max_grid_dim_y: u64,
    max_grid_dim_z: u64,
    l2_cache_size: u64,
    cooperative_launch: bool,
    fp4_mma: bool,
    max_registers_per_block: u64,
}

impl seismic_lang::device::cuda::Queries for Attributes {
    fn multiprocessor_count(&self) -> Option<u64> {
        Some(self.multiprocessor_count)
    }
    fn warp_size(&self) -> Option<u64> {
        Some(self.warp_size)
    }
    fn max_threads_per_block(&self) -> Option<u64> {
        Some(self.max_threads_per_block)
    }
    fn max_threads_per_multiprocessor(&self) -> Option<u64> {
        Some(self.max_threads_per_multiprocessor)
    }
    fn max_shared_memory_per_block_optin(&self) -> Option<u64> {
        Some(self.max_shared_memory_per_block_optin)
    }
    fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> {
        Some(self.max_shared_memory_per_multiprocessor)
    }
    fn max_grid_dim_x(&self) -> Option<u64> {
        Some(self.max_grid_dim_x)
    }
    fn max_grid_dim_y(&self) -> Option<u64> {
        Some(self.max_grid_dim_y)
    }
    fn max_grid_dim_z(&self) -> Option<u64> {
        Some(self.max_grid_dim_z)
    }
    fn l2_cache_size(&self) -> Option<u64> {
        Some(self.l2_cache_size)
    }
    fn cooperative_launch(&self) -> Option<bool> {
        Some(self.cooperative_launch)
    }
    fn fp4_mma(&self) -> Option<bool> {
        Some(self.fp4_mma)
    }
    fn max_registers_per_thread(&self) -> Option<u64> {
        Some(MAX_REGISTERS_PER_THREAD)
    }
    fn max_registers_per_block(&self) -> Option<u64> {
        Some(self.max_registers_per_block)
    }
}

/// Device attribute keys (`CUdevice_attribute`).
mod attr {
    pub const PCI_BUS_ID: i32 = 33;
    pub const PCI_DEVICE_ID: i32 = 34;
    pub const PCI_DOMAIN_ID: i32 = 50;
    pub const MAX_THREADS_PER_BLOCK: i32 = 1;
    pub const MAX_BLOCK_DIM_X: i32 = 2;
    pub const MAX_BLOCK_DIM_Y: i32 = 3;
    pub const MAX_BLOCK_DIM_Z: i32 = 4;
    pub const MAX_GRID_DIM_X: i32 = 5;
    pub const MAX_GRID_DIM_Y: i32 = 6;
    pub const MAX_GRID_DIM_Z: i32 = 7;
    pub const MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
    pub const WARP_SIZE: i32 = 10;
    pub const MAX_REGISTERS_PER_BLOCK: i32 = 12;
    pub const MAX_REGISTERS_PER_MULTIPROCESSOR: i32 = 82;
    pub const MULTIPROCESSOR_COUNT: i32 = 16;
    pub const L2_CACHE_SIZE: i32 = 38;
    pub const MAX_THREADS_PER_MULTIPROCESSOR: i32 = 39;
    pub const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    pub const COMPUTE_CAPABILITY_MINOR: i32 = 76;
    pub const MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: i32 = 81;
    pub const MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;
    pub const RESERVED_SHARED_MEMORY_PER_BLOCK: i32 = 111;
    pub const COOPERATIVE_LAUNCH: i32 = 99;
    /// `CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR` (CUDA 11.0+).
    pub const MAX_BLOCKS_PER_MULTIPROCESSOR: i32 = 106;
    pub const INTEGRATED: i32 = 18;
    /// `CU_DEVICE_ATTRIBUTE_NUMA_CONFIG`: whether the device's memory is an
    /// OS NUMA node.
    pub const NUMA_CONFIG: i32 = 130;
}

fn unavailable(error: DriverError) -> TargetError {
    match error.is_busy() {
        true => TargetError::DeviceBusy(error.to_string()),
        false => TargetError::DeviceUnavailable(error.to_string()),
    }
}

/// The single-allocation limit of a CUDA device: one `cuMemAlloc` can at
/// most cover the device's total memory. This is the `TargetLimits` value and
/// the executor's reported allocation limit in the topology; it is not
/// available memory.
pub fn max_allocation_bytes(total_memory_bytes: u64) -> u64 {
    total_memory_bytes
}

/// Cheap unopened device identity, as discovery reads it. Constructing this
/// value does not retain a primary context, create a stream, run probes, or
/// assemble a profile.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceDescriptor {
    pub ordinal: u32,
    /// `cuDeviceGetUuid_v2`: the exposed device or MIG partition, never
    /// merely its parent GPU.
    pub uuid: [u8; 16],
    pub name: String,
    /// `cuDeviceTotalMem`: memory of the exposed device or partition.
    pub total_memory_bytes: u64,
    /// `cuMemGetAllocationGranularity` (recommended) of its device memory:
    /// what one allocation's size is rounded up to.
    pub allocation_granularity: u64,
    /// `CU_DEVICE_ATTRIBUTE_INTEGRATED`: the device shares host memory.
    pub integrated: bool,
    /// `CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE`: zero for a device without one.
    pub l2_cache_bytes: u64,
    /// `CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR`: maximum resident
    /// thread blocks per SM when reported by the driver (CUDA 11.0+).
    pub max_blocks_per_multiprocessor: Option<u32>,
    /// `cuDriverGetVersion`.
    pub driver_api: DriverApiVersion,
    /// Maximum PTX ISA `(major, minor)` supported by the loaded driver,
    /// derived from `cuDriverGetVersion()`.
    pub driver_max_ptx: (u8, u8),
    /// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` / `_MINOR`.
    pub compute_capability: ComputeCapability,
    /// `CU_DEVICE_ATTRIBUTE_NUMA_CONFIG`: the device's memory is an OS NUMA
    /// node, which the OS manages as host memory.
    pub numa_node: bool,
    /// `cuDeviceGetLuid`: the OS adapter's LUID, in `LUID` memory layout,
    /// where the driver reports one (WDDM). It identifies nothing across
    /// boots; it matches the memory the OS reports as dedicated to the
    /// adapter.
    pub luid: Option<[u8; 8]>,
    /// `CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID`, `_PCI_BUS_ID`, `_PCI_DEVICE_ID`:
    /// where the device sits on its bus (domain, bus, device).
    pub pci: [u32; 3],
    /// The device's hardware properties (`seismic_lang::device::cuda`),
    /// read from CUDA device attributes without creating a context.
    pub properties: Properties,
}

impl DeviceDescriptor {
    /// Whether the backend's kernels can run on the device: the reason when
    /// they cannot.
    pub fn admission(&self) -> Result<(), TargetError> {
        admit_device(self.ordinal, &self.name, self.compute_capability)
    }

    /// Whether the device's memory is the host's: an integrated device's,
    /// or one the OS manages as a NUMA node.
    pub fn memory_is_host(&self) -> bool {
        self.integrated || self.numa_node
    }

    /// Policy for submitting large multi-kernel step graphs on this device,
    /// derived from the backend-private errata table.
    pub fn graph_replay_policy(&self) -> seismic_topology::GraphReplayPolicy {
        crate::errata::detect(&crate::errata::DriverInfo {
            is_windows_wddm: cfg!(target_os = "windows") && self.luid.is_some(),
            driver_api: Some(self.driver_api),
            compute_capability: self.compute_capability,
            memory_is_host: self.memory_is_host(),
        })
        .graph_replay_policy()
    }
}

fn read_compute_capability(
    driver: &Driver,
    device: c_int,
) -> Result<ComputeCapability, TargetError> {
    let unsigned = |key: i32| -> Result<u16, TargetError> {
        let value = driver.attribute(key, device).map_err(unavailable)?;
        u16::try_from(value).map_err(|_| {
            TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
        })
    };
    Ok(ComputeCapability {
        major: unsigned(attr::COMPUTE_CAPABILITY_MAJOR)?,
        minor: unsigned(attr::COMPUTE_CAPABILITY_MINOR)?,
    })
}

/// Number of CUDA devices the driver reports; zero (or no driver) is
/// `DeviceUnavailable`.
pub fn device_count() -> Result<u32, TargetError> {
    let driver = Driver::load().map_err(TargetError::DeviceUnavailable)?;
    let mut count = 0;
    unsafe {
        driver
            .check((driver.device_count)(&mut count), "device count")
            .map_err(unavailable)?;
    }
    u32::try_from(count)
        .map_err(|_| TargetError::DeviceUnavailable(format!("driver reports {count} devices")))
}

/// Decode a fixed-size C buffer filled by `cuDeviceGetName`, forcing a
/// trailing NUL byte before calling `CStr::from_ptr`.
fn decode_device_name(buffer: &mut [std::ffi::c_char]) -> String {
    let Some(last) = buffer.last_mut() else {
        return String::new();
    };
    *last = 0;
    unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub fn describe(ordinal: u32) -> Result<DeviceDescriptor, TargetError> {
    let driver = Driver::load().map_err(TargetError::DeviceUnavailable)?;
    let ordinal_c = c_int::try_from(ordinal).map_err(|_| {
        TargetError::DeviceUnavailable(format!("ordinal {ordinal} exceeds the driver ABI"))
    })?;
    let device_uuid_v2 = driver.device_uuid_v2.ok_or_else(|| {
        TargetError::UnsupportedDriver(
            "the CUDA driver lacks cuDeviceGetUuid_v2 (driver API 11.4); exposed-device identity cannot be established"
                .into(),
        )
    })?;
    let mut handle = 0;
    let mut name = [0 as std::ffi::c_char; 256];
    let mut memory = 0usize;
    let mut uuid = [0u8; 16];
    let mut version = 0;
    unsafe {
        driver
            .check((driver.device_get)(&mut handle, ordinal_c), "device selection")
            .map_err(unavailable)?;
        driver
            .check((driver.driver_version)(&mut version), "driver version")
            .map_err(unavailable)?;
        driver
            .check(
                (driver.device_name)(name.as_mut_ptr(), name.len() as c_int, handle),
                "device name",
            )
            .map_err(unavailable)?;
        driver
            .check(
                (driver.device_total_memory)(&mut memory, handle),
                "total device memory",
            )
            .map_err(unavailable)?;
        driver
            .check(device_uuid_v2(&mut uuid, handle), "device UUID")
            .map_err(unavailable)?;
    }
    let integrated = driver
        .attribute(attr::INTEGRATED, handle)
        .map_err(unavailable)?
        != 0;
    let pci = |key: c_int| {
        let value = driver.attribute(key, handle).map_err(unavailable)?;
        u32::try_from(value).map_err(|_| TargetError::DeviceUnavailable(format!("PCI attribute {key} of {value}")))
    };
    let driver_api = DriverApiVersion(u32::try_from(version).map_err(|_| {
        TargetError::UnsupportedDriver(format!("driver API version {version}"))
    })?);
    let driver_max_ptx = driver_api.max_ptx();
    Ok(DeviceDescriptor {
        ordinal,
        uuid,
        name: decode_device_name(&mut name),
        total_memory_bytes: memory as u64,
        allocation_granularity: crate::driver::device_granularity(&driver, handle).map_err(unavailable)?,
        integrated,
        l2_cache_bytes: u64::try_from(
            driver
                .attribute(attr::L2_CACHE_SIZE, handle)
                .map_err(unavailable)?,
        )
        .map_err(|_| TargetError::DeviceUnavailable("negative L2 cache size".into()))?,
        max_blocks_per_multiprocessor: match driver
            .attribute(attr::MAX_BLOCKS_PER_MULTIPROCESSOR, handle)
        {
            Ok(v) if v > 0 => Some(v as u32),
            Ok(_) => None,
            Err(error) if error.code == INVALID_VALUE => None,
            Err(error) => return Err(unavailable(error)),
        },
        driver_api,
        driver_max_ptx,
        compute_capability: read_compute_capability(&driver, handle)?,
        numa_node: numa_node(&driver, handle)?,
        luid: luid(&driver, handle)?,
        pci: [pci(attr::PCI_DOMAIN_ID)?, pci(attr::PCI_BUS_ID)?, pci(attr::PCI_DEVICE_ID)?],
        properties: read_properties(&driver, handle)?,
    })
}

fn read_properties(driver: &Driver, handle: c_int) -> Result<Properties, TargetError> {
    let compute_capability = read_compute_capability(driver, handle)?;
    let unsigned = |key: c_int| -> Result<u32, TargetError> {
        let value = driver.attribute(key, handle).map_err(unavailable)?;
        u32::try_from(value).map_err(|_| {
            TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
        })
    };
    Ok(seismic_lang::device::cuda::describe(
        &Attributes {
            multiprocessor_count: u64::from(unsigned(attr::MULTIPROCESSOR_COUNT)?),
            warp_size: u64::from(unsigned(attr::WARP_SIZE)?),
            max_threads_per_block: u64::from(unsigned(attr::MAX_THREADS_PER_BLOCK)?),
            max_threads_per_multiprocessor: u64::from(unsigned(
                attr::MAX_THREADS_PER_MULTIPROCESSOR,
            )?),
            max_shared_memory_per_block_optin: u64::from(unsigned(
                attr::MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            )?),
            max_shared_memory_per_multiprocessor: u64::from(unsigned(
                attr::MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            )?),
            max_grid_dim_x: u64::from(unsigned(attr::MAX_GRID_DIM_X)?),
            max_grid_dim_y: u64::from(unsigned(attr::MAX_GRID_DIM_Y)?),
            max_grid_dim_z: u64::from(unsigned(attr::MAX_GRID_DIM_Z)?),
            l2_cache_size: u64::from(unsigned(attr::L2_CACHE_SIZE)?),
            cooperative_launch: unsigned(attr::COOPERATIVE_LAUNCH)? == 1,
            fp4_mma: compute_capability.major == 12,
            max_registers_per_block: u64::from(unsigned(attr::MAX_REGISTERS_PER_BLOCK)?),
        },
        &Default::default(),
    )
    .expect("every CUDA property's source is an attribute the driver reports"))
}

/// `CUDA_ERROR_INVALID_VALUE`.
const INVALID_VALUE: i32 = 1;
/// `CUDA_ERROR_NOT_SUPPORTED`.
const NOT_SUPPORTED: i32 = 801;

/// Whether the device's memory is an OS NUMA node
/// (`CU_DEVICE_ATTRIBUTE_NUMA_CONFIG` is `CU_DEVICE_NUMA_CONFIG_NUMA_NODE`).
/// A driver that does not know the attribute rejects it as an invalid value:
/// it states no NUMA node for the device.
fn numa_node(driver: &Driver, device: c_int) -> Result<bool, TargetError> {
    /// `CU_DEVICE_NUMA_CONFIG_NUMA_NODE`.
    const NUMA_NODE: i32 = 1;
    let config = match driver.attribute(attr::NUMA_CONFIG, device) {
        Ok(config) => Some(config == NUMA_NODE),
        Err(error) if error.code == INVALID_VALUE => None,
        Err(error) => return Err(unavailable(error)),
    };
    Ok(seismic_topology::resolve(
        &[("CU_DEVICE_ATTRIBUTE_NUMA_CONFIG", &|| config)],
        "default",
        || false,
    )
    .0)
}

/// `cuDeviceGetLuid`, which only a driver under WDDM supports: elsewhere the
/// device has no OS adapter LUID.
fn luid(driver: &Driver, device: c_int) -> Result<Option<[u8; 8]>, TargetError> {
    let Some(device_luid) = driver.device_luid else {
        return Ok(None);
    };
    let mut luid = [0 as std::ffi::c_char; 8];
    let mut node_mask: std::ffi::c_uint = 0;
    match driver.check(
        unsafe { device_luid(luid.as_mut_ptr(), &mut node_mask, device) },
        "device LUID",
    ) {
        Ok(()) => Ok(Some(luid.map(|byte| byte as u8))),
        Err(error) if error.code == NOT_SUPPORTED => Ok(None),
        Err(error) => Err(unavailable(error)),
    }
}


pub(crate) fn device_for_opened(ordinal: u32) -> Result<CudaDeviceInfo, TargetError> {
    let driver = Driver::load().map_err(TargetError::DeviceUnavailable)?;
    let ordinal_c = c_int::try_from(ordinal).map_err(|_| {
        TargetError::DeviceUnavailable(format!("ordinal {ordinal} exceeds the driver ABI"))
    })?;
    let mut handle = 0;
    unsafe {
        driver
            .check((driver.device_get)(&mut handle, ordinal_c), "device selection")
            .map_err(unavailable)?;
    }
    let mut name = [0 as std::ffi::c_char; 256];
    let mut version = 0;
    let mut memory = 0usize;
    unsafe {
        driver
            .check(
                (driver.device_name)(name.as_mut_ptr(), name.len() as c_int, handle),
                "device name",
            )
            .map_err(unavailable)?;
        driver
            .check((driver.driver_version)(&mut version), "driver version")
            .map_err(unavailable)?;
        driver
            .check(
                (driver.device_total_memory)(&mut memory, handle),
                "total device memory",
            )
            .map_err(unavailable)?;
    }
    let hardware = decode_device_name(&mut name);
    let compute_capability = read_compute_capability(&driver, handle)?;
    let driver_api =
        DriverApiVersion(u32::try_from(version).map_err(|_| {
            TargetError::UnsupportedDriver(format!("driver API version {version}"))
        })?);
    let driver_max_ptx = driver_api.max_ptx();
    admit_device(ordinal, &hardware, compute_capability)?;
    let blackwell_100_family = in_blackwell_100_family(compute_capability, driver_api);
    let ptx = if blackwell_100_family {
        PtxTarget::BLACKWELL_100_FAMILY
    } else {
        PtxTarget::BASELINE
    };
    let tensor_memory = if blackwell_100_family {
        // PTX ISA 8.8, Tensor Memory §§9.7.18.1–9.7.18.1.2:
        // sm_100f has 512 columns by 128 32-bit lanes per CTA and
        // non-exclusive allocations are aligned in 32-column units.
        TensorMemory::Tcgen05 {
            columns: 512,
            lanes: 128,
            cell_bits: 32,
            allocation_granularity_columns: 32,
        }
    } else {
        TensorMemory::Unavailable
    };
    let properties = read_properties(&driver, handle)?;
    let kernel_parameter_bytes = kernel_parameter_bytes(driver_api);
    let global_memory_bytes = memory as u64;
    let max_blocks_per_multiprocessor =
        match driver.attribute(attr::MAX_BLOCKS_PER_MULTIPROCESSOR, handle) {
            Ok(v) if v > 0 => Some(v as u32),
            Ok(_) => None,
            Err(error) if error.code == INVALID_VALUE => None,
            Err(error) => return Err(unavailable(error)),
        };
    let unsigned_attr = |key: i32| -> Result<u32, TargetError> {
        let value = driver.attribute(key, handle).map_err(unavailable)?;
        u32::try_from(value).map_err(|_| {
            TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
        })
    };
    let max_block_dim = [
        unsigned_attr(attr::MAX_BLOCK_DIM_X)?,
        unsigned_attr(attr::MAX_BLOCK_DIM_Y)?,
        unsigned_attr(attr::MAX_BLOCK_DIM_Z)?,
    ];
    let max_static_shared_memory_per_block = unsigned_attr(attr::MAX_SHARED_MEMORY_PER_BLOCK)?;
    let reserved_shared_memory_per_block =
        match driver.attribute(attr::RESERVED_SHARED_MEMORY_PER_BLOCK, handle) {
            Ok(v) if v > 0 => v as u32,
            Ok(_) => 0,
            Err(error) if error.code == INVALID_VALUE || error.code == NOT_SUPPORTED => 0,
            Err(error) => return Err(unavailable(error)),
        };
    let specs = CudaDeviceInfo {
        device_ordinal: ordinal,
        compute_capability,
        driver_api,
        driver_max_ptx,
        ptx,
        tensor_memory,
        properties,
        codegen_registers_per_thread: CODEGEN_REGISTERS_PER_THREAD,
        global_memory_bytes,
        kernel_parameter_bytes,
        max_blocks_per_multiprocessor,
        max_registers_per_multiprocessor: unsigned_attr(attr::MAX_REGISTERS_PER_MULTIPROCESSOR)?,
        max_block_dim,
        max_static_shared_memory_per_block,
        reserved_shared_memory_per_block,
    };
    Ok(specs)
}

#[cfg(test)]
mod floor_tests {
    use super::*;

    #[test]
    fn cuda_semantic_floor_is_sm70_with_vulkan_fallback_diagnostic() {
        for rejected in [
            ComputeCapability { major: 5, minor: 2 },
            ComputeCapability { major: 6, minor: 0 },
            ComputeCapability { major: 6, minor: 1 },
        ] {
            let error = admit_device_with("Pascal GPU", rejected, || Ok(())).unwrap_err();
            assert!(
                matches!(
                    &error,
                    TargetError::UnsupportedDevice(reason)
                        if reason.contains("CUDA requires sm_70+; use Vulkan backend")
                ),
                "{error:?}"
            );
        }
        for admitted in [
            ComputeCapability::SM70,
            ComputeCapability { major: 7, minor: 5 },
            ComputeCapability::SM80,
            ComputeCapability { major: 8, minor: 6 },
            ComputeCapability { major: 9, minor: 0 },
            ComputeCapability::SM100,
            ComputeCapability { major: 12, minor: 0 },
            ComputeCapability::SM121,
        ] {
            admit_device_with("Supported GPU", admitted, || Ok(())).unwrap();
        }
    }

    #[test]
    fn driver_max_ptx_derived_monotonically_from_driver_version() {
        assert_eq!(DriverApiVersion(8_000).max_ptx(), (0, 0));
        assert_eq!(DriverApiVersion(9_000).max_ptx(), (6, 0));
        assert_eq!(DriverApiVersion(10_020).max_ptx(), (6, 5));
        assert_eq!(DriverApiVersion(11_000).max_ptx(), (7, 0));
        assert_eq!(DriverApiVersion(11_080).max_ptx(), (7, 8));
        assert_eq!(DriverApiVersion(12_000).max_ptx(), (8, 0));
        assert_eq!(DriverApiVersion(12_030).max_ptx(), (8, 3));
        assert_eq!(DriverApiVersion(12_060).max_ptx(), (8, 5));
        assert_eq!(DriverApiVersion(12_080).max_ptx(), (8, 7));
        assert_eq!(DriverApiVersion(12_090).max_ptx(), (8, 8));
        assert_eq!(DriverApiVersion(13_000).max_ptx(), (9, 0));
    }

    #[test]
    fn the_blackwell_family_is_10_0_and_10_3_at_driver_12_9() {
        let capability = |minor| ComputeCapability { major: 10, minor };
        let driver = DriverApiVersion::PTX_88_MINIMUM;
        assert!(in_blackwell_100_family(capability(0), driver));
        assert!(in_blackwell_100_family(capability(3), driver));
        assert!(!in_blackwell_100_family(capability(7), driver));
        assert!(!in_blackwell_100_family(
            capability(0),
            DriverApiVersion(12_080)
        ));
        assert!(!in_blackwell_100_family(
            ComputeCapability {
                major: 12,
                minor: 0
            },
            driver
        ));
    }

    #[test]
    fn decode_device_name_forces_nul_termination_and_handles_empty() {
        let mut normal = [0 as std::ffi::c_char; 16];
        for (slot, byte) in normal.iter_mut().zip(b"RTX 4090") {
            *slot = *byte as std::ffi::c_char;
        }
        assert_eq!(decode_device_name(&mut normal), "RTX 4090");

        // Completely filled buffer with no NUL byte must be NUL-terminated at
        // the last byte before reading.
        let mut unterminated = [b'A' as std::ffi::c_char; 8];
        assert_eq!(decode_device_name(&mut unterminated), "AAAAAAA");
        assert_eq!(unterminated[7], 0);

        let mut empty: [std::ffi::c_char; 0] = [];
        assert_eq!(decode_device_name(&mut empty), "");
    }
    #[test]
    fn admission_checks_sm70_floor_and_graph_support() {
        // Pre-sm_70 is rejected before the CUDA graph probe is consulted.
        let pascal = ComputeCapability { major: 6, minor: 1 };
        assert!(matches!(
            admit_device_with("GTX 1080", pascal, || {
                panic!("pre-sm_70 must not run graph probe")
            }),
            Err(TargetError::UnsupportedDevice(_))
        ));

        // sm_70+ is admitted once graph support is verified.
        admit_device_with("RTX 4090", ComputeCapability { major: 8, minor: 9 }, || Ok(()))
            .expect("sm_89 passes admission when graph probe succeeds");

        // Incomplete CUDA shim (e.g. ZLUDA returning CUDA_ERROR_NOT_SUPPORTED
        // 801 on cuGraphAddKernelNode_v2) is rejected at discovery time with a
        // typed UnsupportedDriver reason so automatic selection falls back to
        // Vulkan instead of failing every model load (#458).
        let zluda_err = admit_device_with(
            "AMD Radeon 780M Graphics [ZLUDA]",
            ComputeCapability { major: 8, minor: 8 },
            || {
                Err(crate::graph_cost::GraphSupportError::Unsupported(
                    DriverError {
                        operation: "kernel graph node",
                        code: NOT_SUPPORTED,
                        description: "operation not supported".into(),
                    },
                ))
            },
        )
        .unwrap_err();
        assert!(
            matches!(
                &zluda_err,
                TargetError::UnsupportedDriver(reason)
                    if reason.contains("AMD Radeon 780M Graphics [ZLUDA]")
                        && reason.contains("CUDA graph operations")
                        && reason.contains("801")
            ),
            "unexpected ZLUDA admission error: {zluda_err:?}"
        );

        // Missing graph entry point symbol is rejected as UnsupportedDriver.
        let missing_symbol_err = admit_device_with(
            "Incomplete CUDA Shim",
            ComputeCapability { major: 8, minor: 9 },
            || {
                Err(crate::graph_cost::GraphSupportError::MissingSymbol(
                    "cuGraphAddKernelNode_v2",
                ))
            },
        )
        .unwrap_err();
        assert!(
            matches!(
                &missing_symbol_err,
                TargetError::UnsupportedDriver(reason)
                    if reason.contains("cuGraphAddKernelNode_v2")
            ),
            "unexpected missing-symbol error: {missing_symbol_err:?}"
        );

        // Transiently busy device maps to DeviceBusy rather than UnsupportedDriver.
        let busy_err = admit_device_with(
            "RTX 4090",
            ComputeCapability { major: 8, minor: 9 },
            || Err(crate::graph_cost::GraphSupportError::Busy("device busy".into())),
        )
        .unwrap_err();
        assert!(
            matches!(&busy_err, TargetError::DeviceBusy(reason) if reason.contains("device busy")),
            "unexpected busy error: {busy_err:?}"
        );
    }
}
