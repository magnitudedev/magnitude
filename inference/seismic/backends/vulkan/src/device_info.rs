//! Physical-device info and the device floor.
//!
//! Discovery and opening read the same info through [`describe`]: the floor
//! decides availability (the first missing item is the reason), and the gated
//! info selects prefix macros, the numerical environment and the formation and
//! tuning identities.

use crate::device::DeviceHandle;
use crate::instance::{Instance, LoaderError};
use ash::vk;
use seismic_topology::PciLocation;
use std::ffi::CStr;
use std::sync::Arc;

pub use seismic_lang::device::vulkan::{Probed, Properties};

/// Minimum group memory, invocations, grid and group extents and push
/// constants of the floor.
const FLOOR_SHARED_BYTES: u64 = seismic_lang::device::VULKAN_FLOOR_SHARED_BYTES;
const FLOOR_INVOCATIONS: u64 = 1024;
const FLOOR_GROUP_COUNT: u32 = 65_535;
const FLOOR_GROUP_SIZE: [u32; 3] = [1024, 1024, 64];
const FLOOR_PUSH_CONSTANT_BYTES: u32 = 128;
/// The width of the logical subgroup every kernel is written for: a
/// contract of the authored sources, which the device runs with 32-lane
/// hardware subgroups or two logical ones per 64-lane subgroup.
pub const SUBGROUP_WIDTH: u32 = 32;

/// The configuration a source is formed in: what the generated prefix
/// exposes to sources and what the seal pass declares. It is the device's
/// properties as formation uses them; two devices with equal formation
/// targets form every source identically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormationTarget {
    /// Lanes of one hardware subgroup: 32, or 64 holding two logical
    /// subgroups.
    pub subgroup_lanes: u32,
    pub float16: bool,
    /// The cooperative-matrix path is formed (`SEISMIC_HAS_MATRIX`).
    pub matrix: bool,
    /// The device has cooperative matrices to form, whether or not the path
    /// is chosen (`SEISMIC_HAS_MATRIX_HARDWARE`): what the machine line's
    /// matrix probe times, the hardware and not a performance choice.
    pub matrix_hardware: bool,
    pub wide_accumulators: bool,
    pub mixed_dot: bool,
    pub f32_atomic_add: bool,
    pub shared_int64_atomics: bool,
    pub rounding_rte_32: bool,
    pub denorm_preserve_32: bool,
    /// `VK_KHR_shader_subgroup_uniform_control_flow`: the seal pass declares
    /// `SubgroupUniformControlFlowKHR` on every module that relies on a
    /// selection rejoining at its merge, which it then guarantees
    /// (`crate::uniformity`).
    pub subgroup_uniform_control_flow: bool,
    /// `VK_KHR_shader_maximal_reconvergence`: sources see it as
    /// `SEISMIC_HAS_MAXIMAL_RECONVERGENCE`, the uniformity check accepts a
    /// subgroup operation after a lane-varying loop, and the seal pass
    /// declares `MaximallyReconvergesKHR` on every module that relies on it.
    pub maximal_reconvergence: bool,
    /// Merge early returns in modules declaring `MaximallyReconvergesKHR`
    /// (`DeadBranchElim` + `MergeReturn`): set on `vk::DriverId::AMD_PROPRIETARY`
    /// (Windows `amdvlk64.dll` 32.0.31019.6049 / driver `26.10.19.06 (LLPC)`)
    /// where `spirv-val`-valid modules with early returns and maximal
    /// reconvergence crash `vkCreateComputePipelines`, and false elsewhere
    /// (including `AMD_OPEN_SOURCE` and NVIDIA, where `MergeReturn` regressed
    /// `attention_decode_k8v4` by +17.67%).
    pub merge_maximal_reconvergence_returns: bool,
    /// Inline helper function calls in shipped SPIR-V (`InlineExhaustive` +
    /// `EliminateDeadFunctions` + `DeadBranchElim` + `AggressiveDCE`, preceded
    /// by `DeadBranchElim` + `MergeReturn` whenever a called helper has an
    /// early return so `InlineExhaustive` can inline it without hitting its
    /// `PrettyPrint` warning path): set on `vk::DriverId::MESA_RADV`, where
    /// Mesa 23.x's `nir_inline_functions` / `nir_opt_copy_prop_vars` exhibits
    /// exponential compile time and multi-gigabyte memory blowup on deeply
    /// nested SPIR-V call graphs (such as segmented `projection_gemm`).
    pub inline_calls: bool,
}

impl FormationTarget {
    /// The floor's baseline: a 32-lane fp16 device without cooperative
    /// matrix, whose fp32 rounds and flushes by its defaults (no
    /// `RoundingModeRTE 32` or `DenormPreserve 32`, which a device meeting
    /// the floor may lack) and whose invocations need not rejoin after a
    /// lane-varying loop. Every check that forms for the floor rather than
    /// for a device forms in this target or a variation of it.
    pub const FLOOR: Self = Self {
        subgroup_lanes: SUBGROUP_WIDTH,
        float16: true,
        matrix: false,
        matrix_hardware: false,
        wide_accumulators: true,
        mixed_dot: true,
        f32_atomic_add: false,
        shared_int64_atomics: false,
        rounding_rte_32: false,
        denorm_preserve_32: false,
        subgroup_uniform_control_flow: true,
        maximal_reconvergence: false,
        merge_maximal_reconvergence_returns: false,
        inline_calls: false,
    };

    /// The target a device with `properties` forms in. The cooperative-
    /// matrix path needs fp16 arithmetic and 32-lane hardware subgroups, and
    /// is formed only where `matrix_path` is not suppressed by driver errata.
    pub fn of(
        properties: &Properties,
        matrix_path: bool,
        merge_maximal_reconvergence_returns: bool,
        inline_calls: bool,
    ) -> Self {
        let subgroup_lanes = u32::try_from(properties.subgroup_width.get()).expect("a subgroup's lanes fit u32");
        let float16 = properties.float16.holds();
        let matrix_hardware = properties.matrix.holds() && float16 && subgroup_lanes == SUBGROUP_WIDTH;
        let maximal_reconvergence = properties.maximal_reconvergence.holds();
        Self {
            subgroup_lanes,
            float16,
            matrix: matrix_hardware && matrix_path,
            matrix_hardware,
            wide_accumulators: properties.wide_accumulators.holds(),
            mixed_dot: properties.mixed_dot.holds(),
            f32_atomic_add: properties.f32_atomic_add.holds(),
            shared_int64_atomics: properties.shared_int64_atomics.holds(),
            rounding_rte_32: properties.rounding_rte_32.holds(),
            denorm_preserve_32: properties.denorm_preserve_32.holds(),
            subgroup_uniform_control_flow: properties.subgroup_uniform_control_flow.holds(),
            maximal_reconvergence,
            merge_maximal_reconvergence_returns: maximal_reconvergence && merge_maximal_reconvergence_returns,
            inline_calls,
        }
    }

    /// Whether a device meeting the floor can form in this target: its
    /// subgroup has 32 or 64 lanes, and the cooperative-matrix path needs
    /// fp16 arithmetic and 32-lane subgroups.
    pub fn consistent(&self) -> bool {
        matches!(self.subgroup_lanes, 32 | 64)
            && (!self.matrix_hardware || (self.float16 && self.subgroup_lanes == SUBGROUP_WIDTH))
            && (!self.matrix || self.matrix_hardware)
            && (!self.merge_maximal_reconvergence_returns || self.maximal_reconvergence)
    }

    /// The target as it enters the formation identity: every field by name
    /// and value, so the identity is stable whatever the type's `Debug`
    /// form, and a field added to the target must be added here.
    pub fn identity(&self) -> String {
        let Self {
            subgroup_lanes,
            float16,
            matrix,
            matrix_hardware,
            wide_accumulators,
            mixed_dot,
            f32_atomic_add,
            shared_int64_atomics,
            rounding_rte_32,
            denorm_preserve_32,
            subgroup_uniform_control_flow,
            maximal_reconvergence,
            merge_maximal_reconvergence_returns,
            inline_calls,
        } = *self;
        format!(
            "subgroup_lanes={subgroup_lanes};float16={float16};matrix={matrix};matrix_hardware={matrix_hardware};wide_accumulators={wide_accumulators};\
             mixed_dot={mixed_dot};f32_atomic_add={f32_atomic_add};shared_int64_atomics={shared_int64_atomics};\
             rounding_rte_32={rounding_rte_32};denorm_preserve_32={denorm_preserve_32};\
             subgroup_uniform_control_flow={subgroup_uniform_control_flow};maximal_reconvergence={maximal_reconvergence};\
             merge_maximal_reconvergence_returns={merge_maximal_reconvergence_returns};inline_calls={inline_calls}"
        )
    }

    /// The consistent targets that differ from this one in exactly one field,
    /// each field's other values in turn.
    pub fn variations(&self) -> Vec<Self> {
        let Self {
            subgroup_lanes,
            float16,
            matrix,
            matrix_hardware,
            wide_accumulators,
            mixed_dot,
            f32_atomic_add,
            shared_int64_atomics,
            rounding_rte_32,
            denorm_preserve_32,
            subgroup_uniform_control_flow,
            maximal_reconvergence,
            merge_maximal_reconvergence_returns,
            inline_calls,
        } = *self;
        let other_lanes = if subgroup_lanes == SUBGROUP_WIDTH {
            2 * SUBGROUP_WIDTH
        } else {
            SUBGROUP_WIDTH
        };
        [
            Self {
                subgroup_lanes: other_lanes,
                ..*self
            },
            Self {
                float16: !float16,
                ..*self
            },
            Self {
                matrix: !matrix,
                ..*self
            },
            Self {
                matrix_hardware: !matrix_hardware,
                ..*self
            },
            Self {
                wide_accumulators: !wide_accumulators,
                ..*self
            },
            Self {
                mixed_dot: !mixed_dot,
                ..*self
            },
            Self {
                f32_atomic_add: !f32_atomic_add,
                ..*self
            },
            Self {
                shared_int64_atomics: !shared_int64_atomics,
                ..*self
            },
            Self {
                rounding_rte_32: !rounding_rte_32,
                ..*self
            },
            Self {
                denorm_preserve_32: !denorm_preserve_32,
                ..*self
            },
            Self {
                subgroup_uniform_control_flow: !subgroup_uniform_control_flow,
                ..*self
            },
            Self {
                maximal_reconvergence: !maximal_reconvergence,
                ..*self
            },
            Self {
                merge_maximal_reconvergence_returns: !merge_maximal_reconvergence_returns,
                ..*self
            },
            Self {
                inline_calls: !inline_calls,
                ..*self
            },
        ]
        .into_iter()
        .filter(Self::consistent)
        .collect()
    }
}

/// How a device runs the 32-lane logical subgroup: the query layer's
/// answer, of which the `subgroup_width` property holds the lanes and
/// [`DeviceInfo::requires_subgroup_size`] whether pipelines require them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SubgroupWidth {
    /// Pipelines require a subgroup size of 32.
    Required32,
    /// Every subgroup has 32 lanes; pipelines request no size (NVK).
    Fixed32,
    /// Every subgroup has 64 lanes and holds two logical subgroups (AMD
    /// GCN).
    Fixed64,
}

impl SubgroupWidth {
    /// The width a device with subgroup sizes `min..=max` runs, where
    /// `requirable` says whether compute pipelines may require a size.
    fn of(min: u32, max: u32, requirable: bool) -> Option<Self> {
        if requirable && min <= SUBGROUP_WIDTH && SUBGROUP_WIDTH <= max {
            Some(Self::Required32)
        } else if (min, max) == (SUBGROUP_WIDTH, SUBGROUP_WIDTH) {
            Some(Self::Fixed32)
        } else if (min, max) == (2 * SUBGROUP_WIDTH, 2 * SUBGROUP_WIDTH) {
            Some(Self::Fixed64)
        } else {
            None
        }
    }
}

/// `VK_KHR_shader_fma` (newer than ash 0.38).
pub(crate) const SHADER_FMA_EXTENSION: &CStr = c"VK_KHR_shader_fma";
/// `VK_KHR_shader_bfloat16` (newer than ash 0.38).
pub(crate) const SHADER_BFLOAT16_EXTENSION: &CStr = c"VK_KHR_shader_bfloat16";
/// `VK_COMPONENT_TYPE_BFLOAT16_KHR` (newer than ash 0.38).
const COMPONENT_TYPE_BFLOAT16_KHR: vk::ComponentTypeKHR = vk::ComponentTypeKHR::from_raw(1_000_141_000);
/// `VK_AMD_shader_core_properties` (compute unit count on AMD GPUs).
const AMD_SHADER_CORE_PROPERTIES_EXTENSION: &CStr = c"VK_AMD_shader_core_properties";
/// `VK_NV_shader_sm_builtins` (streaming multiprocessor count on NVIDIA GPUs).
const NV_SHADER_SM_BUILTINS_EXTENSION: &CStr = c"VK_NV_shader_sm_builtins";

/// `VkPhysicalDeviceShaderFmaFeaturesKHR` (newer than ash 0.38).
#[repr(C)]
pub(crate) struct ShaderFmaFeatures {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    pub(crate) float16: vk::Bool32,
    pub(crate) float32: vk::Bool32,
    pub(crate) float64: vk::Bool32,
}

impl Default for ShaderFmaFeatures {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_579_000),
            p_next: std::ptr::null_mut(),
            float16: vk::FALSE,
            float32: vk::FALSE,
            float64: vk::FALSE,
        }
    }
}

// SAFETY: a Vulkan structure with `sType` and `pNext` leading, extending
// both chains per the extension's registry entry.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderFmaFeatures {}
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderFmaFeatures {}

/// `VkPhysicalDeviceShaderBfloat16FeaturesKHR` (newer than ash 0.38).
#[repr(C)]
pub(crate) struct ShaderBfloat16Features {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    pub(crate) shader_bfloat16_type: vk::Bool32,
    pub(crate) shader_bfloat16_dot_product: vk::Bool32,
    pub(crate) shader_bfloat16_cooperative_matrix: vk::Bool32,
}

impl Default for ShaderBfloat16Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1_000_141_000),
            p_next: std::ptr::null_mut(),
            shader_bfloat16_type: vk::FALSE,
            shader_bfloat16_dot_product: vk::FALSE,
            shader_bfloat16_cooperative_matrix: vk::FALSE,
        }
    }
}

// SAFETY: a Vulkan structure with `sType` and `pNext` leading, extending
// both chains per the `VK_KHR_shader_bfloat16` registry entry.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderBfloat16Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderBfloat16Features {}

/// `VkPhysicalDeviceType`, as the backend reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceType {
    Discrete,
    Integrated,
    /// A software device (lavapipe).
    Cpu,
    /// A virtual GPU or a type the backend does not know; the floor
    /// refuses it.
    Other,
}

impl DeviceType {
    /// Whether the device's memory is the host's, as its type reports it:
    /// an integrated GPU's or a CPU device's is.
    pub fn memory_is_host(self) -> bool {
        matches!(self, Self::Integrated | Self::Cpu)
    }
}

/// Limits the runtime checks launches and allocations against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    pub max_group_count: [u64; 3],
    pub max_group_size: [u64; 3],
    /// Largest single allocation: min(`maxMemoryAllocationSize`,
    /// `maxBufferSize`).
    pub max_allocation_bytes: u64,
    /// `maxMemoryAllocationCount`: the device memory objects that may exist
    /// at once.
    pub max_memory_allocations: u64,
    /// Nanoseconds per timestamp tick.
    pub timestamp_period: f64,
    /// Valid bits of the chosen queue family's timestamps.
    pub timestamp_valid_bits: u32,
}

/// The widths `OpFmaKHR` supports (`VK_KHR_shader_fma`); all false without
/// the extension. The query layer's answer: the `fma_32` property holds
/// whether fp32 is among them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ShaderFma {
    pub(crate) float16: bool,
    pub(crate) float32: bool,
    pub(crate) float64: bool,
}

/// The `VK_KHR_shader_bfloat16` feature bits reported by the physical device
/// (and enabled on the logical device when opened); all false without the
/// extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShaderBfloat16 {
    pub bfloat16_type: bool,
    pub dot_product: bool,
    pub cooperative_matrix: bool,
}

/// Scalar component type of a subgroup-scope cooperative matrix operand or
/// accumulator reported by `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoopMatComponent {
    F16,
    BF16,
    F32,
    S8,
    S32,
}

/// One queried subgroup-scope `VkCooperativeMatrixPropertiesKHR` tuple
/// `(m, n, k, a, b, acc)` where `c_type == result_type == acc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoopMatTuple {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: CoopMatComponent,
    pub b: CoopMatComponent,
    pub acc: CoopMatComponent,
    /// Whether `VkCooperativeMatrixPropertiesKHR::saturatingAccumulation` is
    /// `VK_TRUE` for this tuple. Only admitted for `S8 × S8 -> S32` (used
    /// exclusively by bounded quantized group folds where
    /// `group_elems * 128 * 128 < i32::MAX` makes saturation mathematically
    /// impossible); saturating floating-point tuples are still rejected.
    pub saturating_accumulation: bool,
}

/// Optional Vulkan 1.3 core features queried above the locked Vulkan 1.2
/// semantic floor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vulkan13Capabilities {
    pub synchronization2: bool,
    pub maintenance4: bool,
    pub pipeline_creation_cache_control: bool,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub shader_integer_dot_product: bool,
}

/// The locked Vulkan semantic floor inputs: Vulkan 1.2 + `bufferDeviceAddress`
/// + `vulkanMemoryModel` (`DeviceScope`) + Subgroup Shuffle (`BASIC | VOTE |
/// ARITHMETIC | SHUFFLE`).
#[derive(Clone, Copy, Debug)]
struct SemanticFloorInputs {
    api_version: u32,
    buffer_device_address: bool,
    vulkan_memory_model: bool,
    vulkan_memory_model_device_scope: bool,
    subgroup_in_compute: bool,
    subgroup_operations: vk::SubgroupFeatureFlags,
}

/// Required subgroup operations for the locked Vulkan 1.2 semantic floor.
const REQUIRED_SUBGROUP_OPERATIONS: vk::SubgroupFeatureFlags = vk::SubgroupFeatureFlags::from_raw(
    vk::SubgroupFeatureFlags::BASIC.as_raw()
        | vk::SubgroupFeatureFlags::VOTE.as_raw()
        | vk::SubgroupFeatureFlags::ARITHMETIC.as_raw()
        | vk::SubgroupFeatureFlags::SHUFFLE.as_raw(),
);

fn check_semantic_floor(inputs: SemanticFloorInputs) -> Result<(), &'static str> {
    let has_v12 = vk::api_version_major(inputs.api_version) > 1
        || vk::api_version_minor(inputs.api_version) >= 2;
    if !has_v12 {
        return Err("Vulkan 1.2");
    }
    if !inputs.buffer_device_address {
        return Err("bufferDeviceAddress");
    }
    if !inputs.vulkan_memory_model {
        return Err("vulkanMemoryModel");
    }
    if !inputs.vulkan_memory_model_device_scope {
        return Err("vulkanMemoryModelDeviceScope");
    }
    if !inputs.subgroup_in_compute {
        return Err("subgroup operations in compute");
    }
    if !inputs
        .subgroup_operations
        .contains(REQUIRED_SUBGROUP_OPERATIONS)
    {
        return Err("basic, vote, arithmetic and shuffle subgroup operations");
    }
    Ok(())
}

/// Everything Seismic uses about one physical device.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    /// `VkPhysicalDeviceIDProperties::deviceUUID`.
    pub uuid: [u8; 16],
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: DeviceType,
    /// `VkDriverId` (raw).
    pub driver_id: i32,
    pub driver_name: String,
    pub driver_info: String,
    pub driver_version: u32,
    pub api_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub limits: Limits,
    /// The queue family work is submitted to: compute-only when one exists.
    pub queue_family: u32,
    pub dedicated_compute_queue: bool,
    /// The queues of `queue_family`.
    pub queue_count: u32,
    /// The family of the queue beside the first: a transfer-only family
    /// where the device has one, whose copies run on a copy engine beside
    /// compute; else `queue_family`, where it has a second queue, whose
    /// copies take turns with compute on one engine.
    pub side_family: Option<u32>,
    /// `VK_KHR_pipeline_executable_properties` with `pipelineExecutableInfo`:
    /// a formed pipeline reports its executables' statistics (registers,
    /// spills, memory and others, as the driver names them).
    pub pipeline_statistics: bool,
    /// `VK_EXT_memory_priority` with `memoryPriority`: `vkAllocateMemory`
    /// accepts `VkMemoryPriorityAllocateInfoEXT` to order VRAM residency
    /// under pressure (hot state > committed weights > elastic caches).
    pub memory_priority: bool,
    /// `VkPhysicalDeviceIDProperties::deviceLUID`, when `deviceLUIDValid`:
    /// the OS adapter's identity, in `LUID` memory layout.
    pub luid: Option<[u8; 8]>,
    /// `VkPhysicalDevicePCIBusInfoPropertiesEXT`, when `VK_EXT_pci_bus_info` is
    /// reported by the physical device.
    pub pci: Option<PciLocation>,
    /// The device's memory heaps and types.
    pub memory: MemoryLayout,
    /// The memory types the backend allocates each storage kind from.
    pub allocation: Allocation,
    /// Optional Vulkan 1.3 core features queried above the Vulkan 1.2 semantic floor.
    pub vulkan13: Vulkan13Capabilities,
    /// The API's answers to the property queries, which establish the
    /// device's properties ([`Description::properties`]) and hold what the
    /// properties take of them: how the subgroup is run and the FMA widths.
    queried: Queried,
}

/// `VkPhysicalDeviceMemoryProperties`: the heaps and the memory types, in
/// the driver's order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryLayout {
    /// The heaps, indexed by heap number.
    pub heaps: Vec<MemoryHeap>,
    /// The memory types, indexed by memory type number.
    pub types: Vec<MemoryType>,
}

/// One `VkMemoryHeap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryHeap {
    pub bytes: u64,
    /// `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`.
    pub device_local: bool,
}

/// One `VkMemoryType`: its heap and the property flags the backend reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryType {
    /// The heap the type allocates from (`heapIndex`).
    pub heap: u32,
    /// `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`.
    pub device_local: bool,
    /// `VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT`.
    pub host_visible: bool,
    /// `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT`.
    pub host_coherent: bool,
    /// `VK_MEMORY_PROPERTY_HOST_CACHED_BIT`.
    pub host_cached: bool,
}

impl MemoryType {
    /// Host-visible and coherent: the host maps it and its writes need no
    /// flush.
    pub fn mappable(&self) -> bool {
        self.host_visible && self.host_coherent
    }
}

/// What the backend reads of a device's memory types for its own use:
/// where it lands host pages and its staging. Which kinds a buffer lies in is
/// the topology's placement rule, over the kinds it reports
/// (`crate::topology`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    /// The heaps of the device's own memory, whose usage its budget reads:
    /// its first device-local type's, or every heap with a type on a device
    /// whose memory is the host's, the device-local ones first.
    pub device_heaps: Vec<u32>,
    /// Host RAM's types, which staging is of: every mappable
    /// type that is not device-local (any mappable type, on a device whose
    /// memory is the host's), host-cached ones first, so the host's reads
    /// are cached and its stores are ordinary write-back stores.
    pub host: Vec<u32>,
    /// The backend's transfer staging, which is host RAM's: the first of
    /// [`Self::host`]; none when there is none.
    pub staging: Option<u32>,
}

impl Allocation {
    /// What `layout` of a device whose memory is the host's or its own gives.
    pub fn of(layout: &MemoryLayout, memory_is_host: bool) -> Self {
        let types = || layout.types.iter().enumerate().map(|(index, kind)| (index as u32, kind));
        let mut host = types()
            .filter(|(_, kind)| kind.mappable() && (memory_is_host || !kind.device_local))
            .collect::<Vec<_>>();
        host.sort_by_key(|(_, kind)| !kind.host_cached);
        let host = host.into_iter().map(|(index, _)| index).collect::<Vec<_>>();
        let device_heaps = if memory_is_host {
            let mut heaps = (0..layout.heaps.len() as u32)
                .filter(|&heap| types().any(|(_, kind)| kind.heap == heap))
                .collect::<Vec<_>>();
            heaps.sort_by_key(|&heap| !layout.heaps[heap as usize].device_local);
            heaps
        } else {
            types().find(|(_, kind)| kind.device_local).map(|(_, kind)| kind.heap).into_iter().collect()
        };
        Self { device_heaps, staging: host.first().copied(), host }
    }
}

impl DeviceInfo {
    /// Whether the device reports Vulkan 1.3 or newer.
    pub fn is_vulkan_1_3(&self) -> bool {
        vk::api_version_major(self.api_version) > 1
            || vk::api_version_minor(self.api_version) >= 3
    }
    pub fn is_gpu(&self) -> bool {
        matches!(
            self.device_type,
            DeviceType::Discrete | DeviceType::Integrated
        )
    }

    /// The formation-identity part the device determines: its driver and
    /// pipeline cache, whether its pipelines require their subgroup size,
    /// and the target it forms in, which includes the sealed environment
    /// and how `seismic_fma_rn` is bound.
    pub fn formation_identity(&self, properties: &Properties) -> String {
        format!(
            "driver {} {};cache {};subgroup {};{};fma {}",
            self.driver_id,
            self.driver_version,
            hex(&self.pipeline_cache_uuid),
            if self.requires_subgroup_size() { "required" } else { "fixed" },
            self.formation(properties).identity(),
            if properties.fma_32.holds() { "khr" } else { "glsl" }
        )
    }

    /// Whether pipelines require the 32-lane subgroup size; otherwise every
    /// subgroup has the fixed width the `subgroup_width` property holds, and
    /// pipelines request none. Only a device meeting the floor, which
    /// requires a known width, is asked.
    pub fn requires_subgroup_size(&self) -> bool {
        let width = self.queried.subgroup_width.expect("a device meeting the floor has a known subgroup width");
        width == SubgroupWidth::Required32
    }

    /// Whether the device reports `VK_KHR_cooperative_matrix` and the
    /// `f16 x f16 -> f32` 16x16x16 subgroup shape, before the
    /// `cooperative_matrix_f16` runtime correctness probe has run.
    pub(crate) fn queried_cooperative_matrix(&self) -> bool {
        self.queried.cooperative_matrix && self.queried.cooperative_matrix_f16_16x16x16
    }

    /// The `VK_KHR_shader_bfloat16` feature bits reported by the device (and
    /// enabled when opened).
    pub fn shader_bfloat16(&self) -> ShaderBfloat16 {
        self.queried.shader_bfloat16
    }

    /// The subgroup-scope `VkCooperativeMatrixPropertiesKHR` tuples reported by
    /// the physical device (with BF16 tuples included only when both
    /// `shaderBFloat16Type` and `shaderBFloat16CooperativeMatrix` are supported).
    pub fn cooperative_matrix_tuples(&self) -> &[CoopMatTuple] {
        &self.queried.cooperative_matrix_tuples
    }

    /// The `VK_KHR_shader_fma` widths the device reports, which opening it
    /// enables where fp32 is among them (the `fma_32` property): then
    /// `seismic_fma_rn` is bound to `OpFmaKHR`, so it is fused; otherwise it
    /// is GLSL `fma`, which the driver may fuse or round twice.
    pub(crate) fn shader_fma(&self) -> ShaderFma {
        self.queried.shader_fma
    }

    /// Active driver errata workarounds for this device.
    pub(crate) fn errata(&self) -> crate::errata::VulkanWorkarounds {
        crate::errata::detect(&crate::errata::DriverInfo {
            driver_id: vk::DriverId::from_raw(self.driver_id),
            driver_version: self.driver_version,
            vendor_id: self.vendor_id,
            mixed_dot: self.queried.integer_dot_product_4x8_mixed_signedness_accelerated,
        })
    }

    /// The target this device, of `properties`, forms in.
    pub fn formation(&self, properties: &Properties) -> FormationTarget {
        let workarounds = crate::errata::detect(&crate::errata::DriverInfo {
            driver_id: vk::DriverId::from_raw(self.driver_id),
            driver_version: self.driver_version,
            vendor_id: self.vendor_id,
            mixed_dot: properties.mixed_dot.holds(),
        });
        let target = FormationTarget::of(
            properties,
            !workarounds.disable_cooperative_matrix_path(),
            workarounds.merge_maximal_reconvergence_returns(),
            workarounds.inline_calls(),
        );
        assert!(
            target.consistent(),
            "device properties produced an inconsistent formation target: {target:?}"
        );
        target
    }

    /// Tuning identity: vendor and device, name, driver ID and
    /// version, so a driver update changes the key.
    pub fn tuning_identity(&self) -> String {
        format!(
            "vulkan;vendor {:04x};device {:04x};{};driver {} {} ({})",
            self.vendor_id,
            self.device_id,
            self.name,
            self.driver_id,
            self.driver_version,
            self.driver_info
        )
    }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// One enumerated physical device: its handle, its device info and whether it
/// meets the floor (`Err` names the first missing item). Its info holds
/// its API's answers to the property queries, which establish its
/// properties with what the measurement job stored of its probes
/// ([`Description::properties`]).
#[derive(Clone, Debug)]
pub struct Description {
    pub handle: DeviceHandle,
    pub info: DeviceInfo,
    pub floor: Result<(), String>,
}

impl Description {
    /// The device's properties, its probes as `probed` holds them (each
    /// probe not run at its safe value); `Err` where it does not meet the
    /// floor.
    pub fn properties(&self, probed: &Probed) -> Result<Properties, String> {
        self.floor.clone()?;
        Ok(seismic_lang::device::vulkan::describe(&self.info.queried, probed)
            .expect("a device meeting the floor answers every property query"))
    }
}

/// The API's answers to the property queries
/// (`seismic_lang::device::vulkan`): each the one field its query names.
#[derive(Clone, Debug)]
struct Queried {
    device_type: DeviceType,
    amd_compute_units: Option<u64>,
    nv_shader_sm_count: Option<u64>,
    subgroup_width: Option<SubgroupWidth>,
    min_subgroup_size: u32,
    max_compute_work_group_invocations: u32,
    max_compute_shared_memory_size: u32,
    max_compute_work_group_count: [u32; 3],
    shader_float16: bool,
    shader_rounding_mode_rte_float16: bool,
    shader_signed_zero_inf_nan_preserve_float16: bool,
    shader_rounding_mode_rte_float32: bool,
    cooperative_matrix: bool,
    /// Whether the device offers the f16 x f16 -> f32 16x16x16 subgroup
    /// shape (`cooperative_matrix_tuples`).
    cooperative_matrix_f16_16x16x16: bool,
    /// Queried subgroup-scope `VkCooperativeMatrixPropertiesKHR` tuples.
    cooperative_matrix_tuples: Vec<CoopMatTuple>,
    shader_bfloat16: ShaderBfloat16,
    integer_dot_product_4x8_mixed_signedness_accelerated: bool,
    shader_buffer_float32_atomic_add: bool,
    shader_shared_int64_atomics: bool,
    shader_denorm_preserve_float32: bool,
    shader_fma: ShaderFma,
    shader_subgroup_uniform_control_flow: bool,
    shader_maximal_reconvergence: bool,
}

impl seismic_lang::device::vulkan::Queries for Queried {
    fn amd_compute_units(&self) -> Option<u64> {
        self.amd_compute_units
    }
    fn nv_shader_sm_count(&self) -> Option<u64> {
        self.nv_shader_sm_count
    }
    fn fallback_units(&self) -> Option<u64> {
        // Without a vendor core-count extension (Intel, Apple, mobile GPUs),
        // avoid `units = 1`, which forces maximum workgroup sizes and minimum
        // split-KV partitions. Match `BackendFloor(Vulkan)` (`16`) for
        // integrated/other GPUs, `32` for discrete GPUs, and `1` for CPU.
        Some(match self.device_type {
            DeviceType::Discrete => 32,
            DeviceType::Integrated | DeviceType::Other => 16,
            DeviceType::Cpu => 1,
        })
    }
    fn required_subgroup_32(&self) -> Option<u64> {
        (self.subgroup_width? == SubgroupWidth::Required32).then_some(u64::from(SUBGROUP_WIDTH))
    }
    fn fixed_subgroup_size(&self) -> Option<u64> {
        match self.subgroup_width? {
            SubgroupWidth::Required32 => None,
            SubgroupWidth::Fixed32 | SubgroupWidth::Fixed64 => Some(u64::from(self.min_subgroup_size)),
        }
    }
    fn max_compute_work_group_invocations(&self) -> Option<u64> {
        Some(self.max_compute_work_group_invocations.into())
    }
    fn max_compute_shared_memory_size(&self) -> Option<u64> {
        Some(self.max_compute_shared_memory_size.into())
    }
    fn max_compute_work_group_count_x(&self) -> Option<u64> {
        Some(self.max_compute_work_group_count[0].into())
    }
    fn max_compute_work_group_count_y(&self) -> Option<u64> {
        Some(self.max_compute_work_group_count[1].into())
    }
    fn max_compute_work_group_count_z(&self) -> Option<u64> {
        Some(self.max_compute_work_group_count[2].into())
    }
    fn shader_float16(&self) -> Option<bool> {
        Some(self.shader_float16)
    }
    fn shader_rounding_mode_rte_float16(&self) -> Option<bool> {
        Some(self.shader_rounding_mode_rte_float16)
    }
    fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> {
        Some(self.shader_signed_zero_inf_nan_preserve_float16)
    }
    fn cooperative_matrix(&self) -> Option<bool> {
        Some(self.cooperative_matrix)
    }
    fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> {
        Some(self.cooperative_matrix_f16_16x16x16)
    }
    fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> {
        Some(self.integer_dot_product_4x8_mixed_signedness_accelerated)
    }
    fn shader_buffer_float32_atomic_add(&self) -> Option<bool> {
        Some(self.shader_buffer_float32_atomic_add)
    }
    fn shader_shared_int64_atomics(&self) -> Option<bool> {
        Some(self.shader_shared_int64_atomics)
    }
    fn shader_denorm_preserve_float32(&self) -> Option<bool> {
        Some(self.shader_denorm_preserve_float32)
    }
    fn shader_fma_float32(&self) -> Option<bool> {
        Some(self.shader_fma.float32)
    }
    fn shader_rounding_mode_rte_float32(&self) -> Option<bool> {
        Some(self.shader_rounding_mode_rte_float32)
    }
    fn shader_subgroup_uniform_control_flow(&self) -> Option<bool> {
        Some(self.shader_subgroup_uniform_control_flow)
    }
    fn shader_maximal_reconvergence(&self) -> Option<bool> {
        Some(self.shader_maximal_reconvergence)
    }
}

/// Device extensions of the floor.
pub(crate) const FLOOR_EXTENSIONS: [&CStr; 2] = [
    ash::khr::workgroup_memory_explicit_layout::NAME,
    ash::ext::memory_budget::NAME,
];

fn text(raw: &[std::ffi::c_char]) -> String {
    // SAFETY: Vulkan fixed-size name arrays are NUL-terminated.
    unsafe { CStr::from_ptr(raw.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Describe one physical device.
pub(crate) fn describe(
    instance: &Arc<Instance>,
    physical: vk::PhysicalDevice,
) -> Result<Description, LoaderError> {
    let raw = instance.raw();
    let extensions = unsafe { raw.enumerate_device_extension_properties(physical) }
        .map_err(|result| LoaderError::Call {
            call: "vkEnumerateDeviceExtensionProperties",
            result,
        })?
        .iter()
        .map(|extension| text(&extension.extension_name))
        .collect::<Vec<_>>();
    let has = |name: &CStr| {
        extensions
            .iter()
            .any(|extension| extension.as_bytes() == name.to_bytes())
    };

    let mut base_props = vk::PhysicalDeviceProperties2::default();
    unsafe { raw.get_physical_device_properties2(physical, &mut base_props) };
    let is_vulkan_1_3 = vk::api_version_major(base_props.properties.api_version) > 1
        || vk::api_version_minor(base_props.properties.api_version) >= 3;

    let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut pci_bus_info = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut amd_cores = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
    let mut nv_sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let has_pci_bus_info = has(ash::ext::pci_bus_info::NAME);
    let has_amd_cores = has(AMD_SHADER_CORE_PROPERTIES_EXTENSION);
    let has_nv_sm = has(NV_SHADER_SM_BUILTINS_EXTENSION);
    let mut properties = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut v11)
        .push_next(&mut v12);
    if is_vulkan_1_3 {
        properties = properties.push_next(&mut v13);
    }
    if has_pci_bus_info {
        properties = properties.push_next(&mut pci_bus_info);
    }
    if has_amd_cores {
        properties = properties.push_next(&mut amd_cores);
    }
    if has_nv_sm {
        properties = properties.push_next(&mut nv_sm);
    }
    unsafe { raw.get_physical_device_properties2(physical, &mut properties) };
    let base = properties.properties;

    let mut explicit = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
    let mut atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
    let mut cooperative = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut shader_fma = ShaderFmaFeatures::default();
    let mut shader_bfloat16 = ShaderBfloat16Features::default();
    let mut uniform_control_flow = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
    let mut maximal_reconvergence = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut executables = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut memory_priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f11)
        .push_next(&mut f12);
    if is_vulkan_1_3 {
        features = features.push_next(&mut f13);
    }
    if has(ash::khr::workgroup_memory_explicit_layout::NAME) {
        features = features.push_next(&mut explicit);
    }
    if has(ash::ext::shader_atomic_float::NAME) {
        features = features.push_next(&mut atomic_float);
    }
    if has(ash::khr::cooperative_matrix::NAME) {
        features = features.push_next(&mut cooperative);
    }
    if has(SHADER_FMA_EXTENSION) {
        features = features.push_next(&mut shader_fma);
    }
    if has(SHADER_BFLOAT16_EXTENSION) {
        features = features.push_next(&mut shader_bfloat16);
    }
    if has(ash::khr::shader_subgroup_uniform_control_flow::NAME) {
        features = features.push_next(&mut uniform_control_flow);
    }
    if has(ash::khr::shader_maximal_reconvergence::NAME) {
        features = features.push_next(&mut maximal_reconvergence);
    }
    if has(ash::khr::pipeline_executable_properties::NAME) {
        features = features.push_next(&mut executables);
    }
    if has(ash::ext::memory_priority::NAME) {
        features = features.push_next(&mut memory_priority);
    }
    unsafe { raw.get_physical_device_features2(physical, &mut features) };
    let core = features.features;
    let on = |value: vk::Bool32| value == vk::TRUE;
    let mixed_dot = on(v13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated);
    let errata = crate::errata::detect(&crate::errata::DriverInfo {
        driver_id: v12.driver_id,
        driver_version: base.driver_version,
        vendor_id: base.vendor_id,
        mixed_dot,
    });
    let families = unsafe { raw.get_physical_device_queue_family_properties(physical) };
    let (queue_family, dedicated_compute_queue, side_family) = select_queue_families(
        &families,
        errata.prefer_universal_compute_queue(),
    );

    let memory = memory_layout(&unsafe { raw.get_physical_device_memory_properties(physical) });
    let device_type = match base.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceType::Discrete,
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceType::Integrated,
        vk::PhysicalDeviceType::CPU => DeviceType::Cpu,
        _ => DeviceType::Other,
    };
    let allocation = Allocation::of(&memory, device_type.memory_is_host());
    let vulkan13 = Vulkan13Capabilities {
        synchronization2: is_vulkan_1_3 && on(f13.synchronization2),
        maintenance4: is_vulkan_1_3 && on(f13.maintenance4),
        pipeline_creation_cache_control: is_vulkan_1_3 && on(f13.pipeline_creation_cache_control),
        subgroup_size_control: is_vulkan_1_3 && on(f13.subgroup_size_control),
        compute_full_subgroups: is_vulkan_1_3 && on(f13.compute_full_subgroups),
        shader_integer_dot_product: is_vulkan_1_3 && on(f13.shader_integer_dot_product),
    };
    let (subgroup_width, min_subgroup_size) = if vulkan13.subgroup_size_control
        && v13.min_subgroup_size > 0
    {
        (
            SubgroupWidth::of(
                v13.min_subgroup_size,
                v13.max_subgroup_size,
                v13.required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE),
            ),
            v13.min_subgroup_size,
        )
    } else {
        (
            SubgroupWidth::of(v11.subgroup_size, v11.subgroup_size, false),
            v11.subgroup_size,
        )
    };
    let amd_compute_units = has_amd_cores
        .then(|| {
            u64::from(amd_cores.shader_engine_count)
                .saturating_mul(u64::from(amd_cores.shader_arrays_per_engine_count))
                .saturating_mul(u64::from(amd_cores.compute_units_per_shader_array))
        })
        .filter(|&units| units > 0);
    let nv_shader_sm_count = has_nv_sm
        .then(|| u64::from(nv_sm.shader_sm_count))
        .filter(|&units| units > 0);
    let queried_bfloat16 = ShaderBfloat16 {
        bfloat16_type: on(shader_bfloat16.shader_bfloat16_type),
        dot_product: on(shader_bfloat16.shader_bfloat16_dot_product),
        cooperative_matrix: on(shader_bfloat16.shader_bfloat16_cooperative_matrix),
    };
    let cooperative_matrix_tuples = if on(cooperative.cooperative_matrix) {
        query_coop_mat_tuples(
            instance,
            physical,
            queried_bfloat16.bfloat16_type && queried_bfloat16.cooperative_matrix,
        )
    } else {
        Vec::new()
    };
    let cooperative_matrix_f16_16x16x16 = cooperative_matrix_tuples.iter().any(|t| {
        (t.m, t.n, t.k) == (16, 16, 16)
            && t.a == CoopMatComponent::F16
            && t.b == CoopMatComponent::F16
            && t.acc == CoopMatComponent::F32
    });
    let queried = Queried {
        device_type,
        amd_compute_units,
        nv_shader_sm_count,
        subgroup_width,
        min_subgroup_size,
        max_compute_work_group_invocations: base.limits.max_compute_work_group_invocations,
        max_compute_shared_memory_size: base.limits.max_compute_shared_memory_size,
        max_compute_work_group_count: base.limits.max_compute_work_group_count,
        shader_float16: on(f12.shader_float16),
        shader_rounding_mode_rte_float16: on(v12.shader_rounding_mode_rte_float16),
        shader_signed_zero_inf_nan_preserve_float16: on(v12.shader_signed_zero_inf_nan_preserve_float16),
        shader_rounding_mode_rte_float32: on(v12.shader_rounding_mode_rte_float32),
        cooperative_matrix: on(cooperative.cooperative_matrix),
        cooperative_matrix_f16_16x16x16,
        cooperative_matrix_tuples,
        shader_bfloat16: queried_bfloat16,
        integer_dot_product_4x8_mixed_signedness_accelerated: mixed_dot,
        shader_buffer_float32_atomic_add: on(atomic_float.shader_buffer_float32_atomic_add),
        shader_shared_int64_atomics: on(f12.shader_shared_int64_atomics),
        shader_denorm_preserve_float32: on(v12.shader_denorm_preserve_float32),
        shader_fma: ShaderFma {
            float16: on(shader_fma.float16),
            float32: on(shader_fma.float32),
            float64: on(shader_fma.float64),
        },
        shader_subgroup_uniform_control_flow: on(uniform_control_flow.shader_subgroup_uniform_control_flow),
        shader_maximal_reconvergence: on(maximal_reconvergence.shader_maximal_reconvergence),
    };
    // The floor reads properties only queries establish, so no probe
    // decides whether a device meets it.
    let queries_answer = seismic_lang::device::vulkan::describe(&queried, &Probed::default());
    let limits = base.limits;
    let info = DeviceInfo {
        name: text(&base.device_name),
        uuid: v11.device_uuid,
        vendor_id: base.vendor_id,
        device_id: base.device_id,
        device_type,
        driver_id: v12.driver_id.as_raw(),
        driver_name: text(&v12.driver_name),
        driver_info: text(&v12.driver_info),
        driver_version: base.driver_version,
        api_version: base.api_version,
        pipeline_cache_uuid: base.pipeline_cache_uuid,
        limits: Limits {
            max_group_count: limits.max_compute_work_group_count.map(u64::from),
            max_group_size: limits.max_compute_work_group_size.map(u64::from),
            max_allocation_bytes: if is_vulkan_1_3 && v13.max_buffer_size > 0 {
                v11.max_memory_allocation_size.min(v13.max_buffer_size)
            } else {
                v11.max_memory_allocation_size
            },
            max_memory_allocations: limits.max_memory_allocation_count.into(),
            timestamp_period: f64::from(limits.timestamp_period),
            timestamp_valid_bits: queue_family
                .map_or(0, |family| families[family].timestamp_valid_bits),
        },
        queue_family: queue_family.map_or(0, |family| family as u32),
        dedicated_compute_queue,
        queue_count: queue_family.map_or(0, |family| families[family].queue_count),
        side_family,
        pipeline_statistics: executables.pipeline_executable_info == vk::TRUE,
        memory_priority: memory_priority.memory_priority == vk::TRUE,
        luid: (v11.device_luid_valid == vk::TRUE).then_some(v11.device_luid),
        pci: has_pci_bus_info.then_some(PciLocation {
            domain: pci_bus_info.pci_domain,
            bus: pci_bus_info.pci_bus,
            device: pci_bus_info.pci_device,
        }),
        memory,
        allocation,
        vulkan13,
        queried,
    };

    let semantic_floor = check_semantic_floor(SemanticFloorInputs {
        api_version: base.api_version,
        buffer_device_address: on(f12.buffer_device_address),
        vulkan_memory_model: on(f12.vulkan_memory_model),
        vulkan_memory_model_device_scope: on(f12.vulkan_memory_model_device_scope),
        subgroup_in_compute: v11
            .subgroup_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE),
        subgroup_operations: v11.subgroup_supported_operations,
    });
    let requirements = [
        ("a compute queue with timestamps", queue_family.is_some()),
        ("shaderInt64", on(core.shader_int64)),
        ("shaderInt16", on(core.shader_int16)),
        ("shaderInt8", on(f12.shader_int8)),
        ("storageBuffer16BitAccess", on(f11.storage_buffer16_bit_access)),
        ("storageBuffer8BitAccess", on(f12.storage_buffer8_bit_access)),
        ("scalarBlockLayout", on(f12.scalar_block_layout)),
        ("timelineSemaphore", on(f12.timeline_semaphore)),
        ("shaderBufferInt64Atomics", on(f12.shader_buffer_int64_atomics)),
        ("shaderSubgroupExtendedTypes", on(f12.shader_subgroup_extended_types)),
        ("a requirable subgroup size of 32, or a fixed subgroup size of 32 or 64", subgroup_width.is_some()),
        ("VK_KHR_workgroup_memory_explicit_layout", has(FLOOR_EXTENSIONS[0])),
        ("workgroupMemoryExplicitLayout (base, 8-bit, 16-bit, scalar)", on(explicit.workgroup_memory_explicit_layout) && on(explicit.workgroup_memory_explicit_layout8_bit_access) && on(explicit.workgroup_memory_explicit_layout16_bit_access) && on(explicit.workgroup_memory_explicit_layout_scalar_block_layout)),
        ("VK_EXT_memory_budget", has(FLOOR_EXTENSIONS[1])),
        ("RTE rounding for fp32", on(v12.shader_rounding_mode_rte_float32)),
        ("SignedZeroInfNanPreserve for fp32", on(v12.shader_signed_zero_inf_nan_preserve_float32)),
        ("32 KiB of shared memory", queries_answer.as_ref().is_ok_and(|properties| properties.shared_bytes_per_group.get() >= FLOOR_SHARED_BYTES)),
        ("1024 invocations per workgroup", queries_answer.as_ref().is_ok_and(|properties| properties.max_group_threads.get() >= FLOOR_INVOCATIONS)),
        ("65535 workgroups on every axis", limits.max_compute_work_group_count.iter().all(|count| *count >= FLOOR_GROUP_COUNT)),
        ("workgroup size (1024, 1024, 64)", limits.max_compute_work_group_size.iter().zip(FLOOR_GROUP_SIZE).all(|(size, floor)| *size >= floor)),
        ("128 bytes of push constants", limits.max_push_constants_size >= FLOOR_PUSH_CONSTANT_BYTES),
        ("a GPU or CPU device type", !matches!(info.device_type, DeviceType::Other)),
        (
            "a device-local heap",
            info.memory.heaps.iter().any(|heap| heap.device_local && heap.bytes > 0),
        ),
        ("host-visible coherent memory", info.memory.types.iter().any(MemoryType::mappable)),
        ("device memory", !info.allocation.device_heaps.is_empty()),
        ("host staging memory", info.allocation.staging.is_some()),
        ("a nonzero allocation limit", info.limits.max_allocation_bytes > 0),
    ];
    let floor = match semantic_floor {
        Err(missing) => Err(format!("missing {missing}")),
        Ok(()) => match requirements.iter().find(|(_, met)| !met) {
            Some((missing, _)) => Err(format!("missing {missing}")),
            None => queries_answer.map(|_| ()).map_err(|unanswered| unanswered.to_string()),
        },
    };
    Ok(Description {
        handle: DeviceHandle { instance: instance.clone(), physical },
        info,
        floor,
    })
}

/// Select the primary compute queue family and optional side transfer/zeroing
/// queue family.
///
/// Most devices prefer a dedicated compute-only family (avoiding contention
/// with desktop graphics), falling back to a universal family. Under Mesa RADV
/// (`prefer_universal_compute = true`), AMDGPU's MES async-compute rings
/// (`comp_*`) suffer timeouts and GPUVM faults across RDNA3 hardware, while
/// the universal family (`gfx_0.0.0`) runs compute on the same CUs at full
/// throughput; the compute-only family (when distinct) is used as `side_family`
/// for transfer/fill commands (`vkCmdCopyBuffer` / `vkCmdFillBuffer`).
fn select_queue_families(
    families: &[vk::QueueFamilyProperties],
    prefer_universal_compute: bool,
) -> (Option<usize>, bool, Option<u32>) {
    let compute_only = families.iter().position(|family| {
        family.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !family.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            && family.timestamp_valid_bits > 0
    });
    let universal = families.iter().position(|family| {
        family.queue_flags.contains(vk::QueueFlags::COMPUTE) && family.timestamp_valid_bits > 0
    });
    let queue_family = if prefer_universal_compute {
        universal.or(compute_only)
    } else {
        compute_only.or(universal)
    };
    let dedicated_compute_queue = queue_family.is_some() && queue_family == compute_only;
    let transfer_only = families.iter().position(|family| {
        family.queue_flags.contains(vk::QueueFlags::TRANSFER)
            && !family
                .queue_flags
                .intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
    });
    let side_family = transfer_only
        .or(compute_only.filter(|&family| Some(family) != queue_family))
        .or(queue_family.filter(|&family| families[family].queue_count > 1))
        .map(|family| family as u32);
    (queue_family, dedicated_compute_queue, side_family)
}

/// The heaps and types of `properties`, in the driver's order.
pub(crate) fn memory_layout(properties: &vk::PhysicalDeviceMemoryProperties) -> MemoryLayout {
    let heaps = &properties.memory_heaps[..properties.memory_heap_count as usize];
    let types = &properties.memory_types[..properties.memory_type_count as usize];
    MemoryLayout {
        heaps: heaps
            .iter()
            .map(|heap| MemoryHeap {
                bytes: heap.size,
                device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            })
            .collect(),
        types: types
            .iter()
            .map(|kind| {
                let has = |flag| kind.property_flags.contains(flag);
                MemoryType {
                    heap: kind.heap_index,
                    device_local: has(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                    host_visible: has(vk::MemoryPropertyFlags::HOST_VISIBLE),
                    host_coherent: has(vk::MemoryPropertyFlags::HOST_COHERENT),
                    host_cached: has(vk::MemoryPropertyFlags::HOST_CACHED),
                }
            })
            .collect(),
    }
}

fn map_coop_mat_component(ty: vk::ComponentTypeKHR) -> Option<CoopMatComponent> {
    if ty == vk::ComponentTypeKHR::FLOAT16 {
        Some(CoopMatComponent::F16)
    } else if ty == COMPONENT_TYPE_BFLOAT16_KHR {
        Some(CoopMatComponent::BF16)
    } else if ty == vk::ComponentTypeKHR::FLOAT32 {
        Some(CoopMatComponent::F32)
    } else if ty == vk::ComponentTypeKHR::SINT8 {
        Some(CoopMatComponent::S8)
    } else if ty == vk::ComponentTypeKHR::SINT32 {
        Some(CoopMatComponent::S32)
    } else {
        None
    }
}

fn filter_coop_mat_tuples(
    shapes: &[vk::CooperativeMatrixPropertiesKHR<'_>],
    bf16_coop_mat_supported: bool,
) -> Vec<CoopMatTuple> {
    // Prefer non-saturating S8×S8->S32 tuples when available on the device so
    // a device never mixes saturating and non-saturating S8 cooperative matrix
    // operands; if the device only exposes saturating S8×S8->S32 (e.g. Mesa
    // RADV GFX11 16×16×16), admit it because quantized group folds satisfy
    // `group_elems * 128 * 128 < i32::MAX` (saturation is impossible).
    let has_nonsaturating_s8 = shapes.iter().any(|shape| {
        shape.scope == vk::ScopeKHR::SUBGROUP
            && shape.c_type == shape.result_type
            && shape.saturating_accumulation == vk::FALSE
            && map_coop_mat_component(shape.a_type) == Some(CoopMatComponent::S8)
            && map_coop_mat_component(shape.b_type) == Some(CoopMatComponent::S8)
            && map_coop_mat_component(shape.c_type) == Some(CoopMatComponent::S32)
    });

    let mut out = Vec::new();
    for shape in shapes {
        if shape.scope != vk::ScopeKHR::SUBGROUP || shape.c_type != shape.result_type {
            continue;
        }
        let (Some(a), Some(b), Some(acc)) = (
            map_coop_mat_component(shape.a_type),
            map_coop_mat_component(shape.b_type),
            map_coop_mat_component(shape.c_type),
        ) else {
            continue;
        };
        let is_s8_s32 = a == CoopMatComponent::S8
            && b == CoopMatComponent::S8
            && acc == CoopMatComponent::S32;
        let saturating_accumulation = shape.saturating_accumulation != vk::FALSE;
        if saturating_accumulation {
            // Never admit saturating floating-point tuples, and never mix
            // saturating S8 with non-saturating S8 on the same device.
            if !is_s8_s32 || has_nonsaturating_s8 {
                continue;
            }
        }
        // Keep only wide-accumulator tuples: `acc == F32` for floating-point
        // inputs and `acc == S32` for integer inputs. Narrow `F16`/`BF16`
        // accumulators are neither emitted by Vulkan recipes nor numerically
        // admissible for FP32-accumulating contractions (and Mesa RADV GFX11
        // enumerates `F16×F16->F16` before `F16×F16->F32`).
        let wide_acc_matches = match (a, b) {
            (
                CoopMatComponent::F16 | CoopMatComponent::BF16 | CoopMatComponent::F32,
                CoopMatComponent::F16 | CoopMatComponent::BF16 | CoopMatComponent::F32,
            ) => acc == CoopMatComponent::F32,
            (CoopMatComponent::S8, CoopMatComponent::S8) => acc == CoopMatComponent::S32,
            _ => false,
        };
        if !wide_acc_matches {
            continue;
        }
        if (a == CoopMatComponent::BF16 || b == CoopMatComponent::BF16)
            && !bf16_coop_mat_supported
        {
            continue;
        }
        let tuple = CoopMatTuple {
            m: shape.m_size,
            n: shape.n_size,
            k: shape.k_size,
            a,
            b,
            acc,
            saturating_accumulation,
        };
        if !out.contains(&tuple) {
            out.push(tuple);
        }
    }
    out
}

/// Query all supported subgroup-scope `VkCooperativeMatrixPropertiesKHR` tuples
/// on `physical`, gating BF16 tuples on `bf16_coop_mat_supported`.
fn query_coop_mat_tuples(
    instance: &Instance,
    physical: vk::PhysicalDevice,
    bf16_coop_mat_supported: bool,
) -> Vec<CoopMatTuple> {
    let loader = ash::khr::cooperative_matrix::Instance::new(instance.entry(), instance.raw());
    let queried = match unsafe { loader.get_physical_device_cooperative_matrix_properties(physical) } {
        Ok(shapes) => Some(filter_coop_mat_tuples(&shapes, bf16_coop_mat_supported)),
        Err(error) => {
            tracing::warn!(
                %error,
                "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR failed; treating cooperative matrix as unavailable"
            );
            None
        }
    };
    seismic_topology::resolve(&[("VK_KHR_cooperative_matrix", &|| queried.clone())], "default", Vec::new).0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory_type(heap: u32, device_local: bool, mappable: bool) -> MemoryType {
        MemoryType {
            heap,
            device_local,
            host_visible: mappable,
            host_coherent: mappable,
            host_cached: false,
        }
    }

    /// A discrete device's layout: its device-local heap, a host heap, and
    /// a device-local mappable heap of `bar` bytes.
    fn discrete(bar: u64) -> MemoryLayout {
        MemoryLayout {
            heaps: vec![
                MemoryHeap {
                    bytes: 24 << 30,
                    device_local: true,
                },
                MemoryHeap {
                    bytes: 64 << 30,
                    device_local: false,
                },
                MemoryHeap {
                    bytes: bar,
                    device_local: true,
                },
            ],
            types: vec![
                memory_type(0, true, false),
                memory_type(1, false, true),
                memory_type(2, true, true),
            ],
        }
    }

    /// Staging lies in host RAM, host-cached types first;
    /// the device's budget reads its first device-local type's heap.
    #[test]
    fn the_backends_own_storage_is_host_ram_cached_first() {
        let mut layout = discrete(1 << 30);
        let mut cached = memory_type(1, false, true);
        cached.host_cached = true;
        layout.types.push(cached);
        let allocation = Allocation::of(&layout, false);
        assert_eq!(allocation.host, vec![3, 1]);
        assert_eq!(allocation.staging, Some(3));
        assert_eq!(allocation.device_heaps, vec![0]);
    }

    #[test]
    fn radv_uses_universal_compute_queue_and_compute_only_side_queue() {
        let families = [
            vk::QueueFamilyProperties::default()
                .queue_flags(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER)
                .queue_count(1)
                .timestamp_valid_bits(64),
            vk::QueueFamilyProperties::default()
                .queue_flags(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER)
                .queue_count(4)
                .timestamp_valid_bits(64),
        ];
        assert_eq!(
            select_queue_families(&families, true),
            (Some(0), false, Some(1)),
            "Mesa RADV should use universal queue 0 for compute and compute-only family 1 as side queue"
        );
        assert_eq!(
            select_queue_families(&families, false),
            (Some(1), true, Some(1)),
            "non-RADV drivers should keep preferring compute-only family 1"
        );
    }

    #[test]
    fn filter_coop_mat_tuples_gates_bf16_and_preserves_distinct_shapes() {
        let shapes = [
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .b_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(32)
                .a_type(vk::ComponentTypeKHR::SINT8)
                .b_type(vk::ComponentTypeKHR::SINT8)
                .c_type(vk::ComponentTypeKHR::SINT32)
                .result_type(vk::ComponentTypeKHR::SINT32)
                .scope(vk::ScopeKHR::SUBGROUP),
            // Non-subgroup scope must be ignored.
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .scope(vk::ScopeKHR::WORKGROUP),
        ];

        let without_bf16 = filter_coop_mat_tuples(&shapes, false);
        assert_eq!(
            without_bf16,
            vec![
                CoopMatTuple {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: CoopMatComponent::F16,
                    b: CoopMatComponent::F16,
                    acc: CoopMatComponent::F32,
                    saturating_accumulation: false,
                },
                CoopMatTuple {
                    m: 16,
                    n: 16,
                    k: 32,
                    a: CoopMatComponent::S8,
                    b: CoopMatComponent::S8,
                    acc: CoopMatComponent::S32,
                    saturating_accumulation: false,
                },
            ]
        );

        let with_bf16 = filter_coop_mat_tuples(&shapes, true);
        assert!(with_bf16.contains(&CoopMatTuple {
            m: 16,
            n: 16,
            k: 16,
            a: CoopMatComponent::BF16,
            b: CoopMatComponent::BF16,
            acc: CoopMatComponent::F32,
            saturating_accumulation: false,
        }));
    }

    #[test]
    fn filter_coop_mat_tuples_excludes_narrow_accumulators_in_radv_order() {
        // Exact Mesa RADV GFX11 enumeration order: narrow F16/BF16 accumulators
        // appear before their wide F32 counterparts.
        let radv_shapes = [
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT16)
                .result_type(vk::ComponentTypeKHR::FLOAT16)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .b_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .c_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .result_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .b_type(COMPONENT_TYPE_BFLOAT16_KHR)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::SINT8)
                .b_type(vk::ComponentTypeKHR::SINT8)
                .c_type(vk::ComponentTypeKHR::SINT32)
                .result_type(vk::ComponentTypeKHR::SINT32)
                .scope(vk::ScopeKHR::SUBGROUP),
        ];

        assert_eq!(
            filter_coop_mat_tuples(&radv_shapes, true),
            vec![
                CoopMatTuple {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: CoopMatComponent::F16,
                    b: CoopMatComponent::F16,
                    acc: CoopMatComponent::F32,
                    saturating_accumulation: false,
                },
                CoopMatTuple {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: CoopMatComponent::BF16,
                    b: CoopMatComponent::BF16,
                    acc: CoopMatComponent::F32,
                    saturating_accumulation: false,
                },
                CoopMatTuple {
                    m: 16,
                    n: 16,
                    k: 16,
                    a: CoopMatComponent::S8,
                    b: CoopMatComponent::S8,
                    acc: CoopMatComponent::S32,
                    saturating_accumulation: false,
                },
            ]
        );
    }

    #[test]
    fn filter_coop_mat_tuples_handles_saturating_accumulation_soundly() {
        // 1. When both saturating and non-saturating S8 tuples exist, keep only
        //    the non-saturating S8 tuple, and always reject saturating F16.
        let mixed_shapes = [
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .saturating_accumulation(true)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(32)
                .a_type(vk::ComponentTypeKHR::SINT8)
                .b_type(vk::ComponentTypeKHR::SINT8)
                .c_type(vk::ComponentTypeKHR::SINT32)
                .result_type(vk::ComponentTypeKHR::SINT32)
                .saturating_accumulation(true)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::SINT8)
                .b_type(vk::ComponentTypeKHR::SINT8)
                .c_type(vk::ComponentTypeKHR::SINT32)
                .result_type(vk::ComponentTypeKHR::SINT32)
                .saturating_accumulation(false)
                .scope(vk::ScopeKHR::SUBGROUP),
        ];
        assert_eq!(
            filter_coop_mat_tuples(&mixed_shapes, true),
            vec![CoopMatTuple {
                m: 16,
                n: 16,
                k: 16,
                a: CoopMatComponent::S8,
                b: CoopMatComponent::S8,
                acc: CoopMatComponent::S32,
                saturating_accumulation: false,
            }]
        );

        // 2. RADV GFX11 saturating-only S8×S8->S32 (16×16×16) is admitted with
        //    `saturating_accumulation = true`, while saturating F16 is rejected.
        let radv_sat_shapes = [
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT32)
                .result_type(vk::ComponentTypeKHR::FLOAT32)
                .saturating_accumulation(true)
                .scope(vk::ScopeKHR::SUBGROUP),
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::SINT8)
                .b_type(vk::ComponentTypeKHR::SINT8)
                .c_type(vk::ComponentTypeKHR::SINT32)
                .result_type(vk::ComponentTypeKHR::SINT32)
                .saturating_accumulation(true)
                .scope(vk::ScopeKHR::SUBGROUP),
        ];
        assert_eq!(
            filter_coop_mat_tuples(&radv_sat_shapes, true),
            vec![CoopMatTuple {
                m: 16,
                n: 16,
                k: 16,
                a: CoopMatComponent::S8,
                b: CoopMatComponent::S8,
                acc: CoopMatComponent::S32,
                saturating_accumulation: true,
            }]
        );
    }

    #[test]
    fn vulkan_semantic_floor_enforces_v12_bda_vmm_and_subgroup_shuffle() {
        let baseline = SemanticFloorInputs {
            api_version: vk::API_VERSION_1_2,
            buffer_device_address: true,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            subgroup_in_compute: true,
            subgroup_operations: vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::VOTE
                | vk::SubgroupFeatureFlags::ARITHMETIC
                | vk::SubgroupFeatureFlags::SHUFFLE,
        };
        assert_eq!(check_semantic_floor(baseline), Ok(()));
        assert_eq!(
            check_semantic_floor(SemanticFloorInputs {
                api_version: vk::API_VERSION_1_1,
                ..baseline
            }),
            Err("Vulkan 1.2")
        );
        assert_eq!(
            check_semantic_floor(SemanticFloorInputs {
                buffer_device_address: false,
                ..baseline
            }),
            Err("bufferDeviceAddress")
        );
        assert_eq!(
            check_semantic_floor(SemanticFloorInputs {
                vulkan_memory_model: false,
                ..baseline
            }),
            Err("vulkanMemoryModel")
        );
        assert_eq!(
            check_semantic_floor(SemanticFloorInputs {
                vulkan_memory_model_device_scope: false,
                ..baseline
            }),
            Err("vulkanMemoryModelDeviceScope")
        );
        assert_eq!(
            check_semantic_floor(SemanticFloorInputs {
                subgroup_operations: vk::SubgroupFeatureFlags::BASIC
                    | vk::SubgroupFeatureFlags::VOTE
                    | vk::SubgroupFeatureFlags::ARITHMETIC,
                ..baseline
            }),
            Err("basic, vote, arithmetic and shuffle subgroup operations")
        );
    }
}
