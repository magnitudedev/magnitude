//! Physical-device info and the device floor.
//!
//! Discovery and opening read the same info through [`describe`]: the floor
//! decides availability (the first missing item is the reason), and the gated
//! info selects prefix macros, the numerical environment and the formation and
//! tuning identities.

use crate::device::DeviceHandle;
use crate::instance::{Instance, LoaderError};
use crate::seal::InlineCalls;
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
    /// and `vk::DriverId::QUALCOMM_PROPRIETARY` (Adreno QGLC, Issue #688),
    /// where `spirv-val`-valid modules with early returns and maximal
    /// reconvergence crash `vkCreateComputePipelines`, and false elsewhere
    /// (including `AMD_OPEN_SOURCE` and NVIDIA, where `MergeReturn` regressed
    /// `attention_decode_k8v4` by +17.67%).
    pub merge_maximal_reconvergence_returns: bool,
    /// How helper function calls are lowered in shipped SPIR-V ([`InlineCalls`]):
    /// - [`InlineCalls::InlineAndOptimize`] on `vk::DriverId::MESA_RADV` and
    ///   `vk::DriverId::INTEL_OPEN_SOURCE_MESA` (Mesa ANV, Issues #356/#724),
    ///   running `#724`'s post-inline SSA/CFG bloat reduction pipeline.
    /// - [`InlineCalls::InlineOnly`] on `vk::DriverId::QUALCOMM_PROPRIETARY`
    ///   (Adreno QGLC, Issue #688), inlining calls while preserving glslang's
    ///   canonical non-SSA CFG (zero `OpPhi`, unmerged 4-block `OpLoopMerge`
    ///   loops) so QGLC does not reject shaders with `VK_ERROR_UNKNOWN`.
    /// - [`InlineCalls::None`] elsewhere (including `AMD_PROPRIETARY` LLPC,
    ///   Issues #469/#473, where shaders opt in individually via
    ///   `#pragma seismic_inline_calls`).
    pub inline_calls: InlineCalls,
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
        inline_calls: InlineCalls::None,
    };

    /// The target a device with `properties` forms in. The cooperative-
    /// matrix path needs fp16 arithmetic and 32-lane hardware subgroups, and
    /// is formed only where `matrix_path` ([`DeviceInfo::matrix_path`]).
    pub fn of(
        properties: &Properties,
        matrix_path: bool,
        merge_maximal_reconvergence_returns: bool,
        inline_calls: InlineCalls,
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
        let inline_calls_id = inline_calls.identity();
        format!(
            "subgroup_lanes={subgroup_lanes};float16={float16};matrix={matrix};matrix_hardware={matrix_hardware};wide_accumulators={wide_accumulators};\
             mixed_dot={mixed_dot};f32_atomic_add={f32_atomic_add};shared_int64_atomics={shared_int64_atomics};\
             rounding_rte_32={rounding_rte_32};denorm_preserve_32={denorm_preserve_32};\
             subgroup_uniform_control_flow={subgroup_uniform_control_flow};maximal_reconvergence={maximal_reconvergence};\
             merge_maximal_reconvergence_returns={merge_maximal_reconvergence_returns};inline_calls={inline_calls_id}"
        )
    }

    /// The environment the seal pass declares.
    pub fn environment(&self) -> crate::seal::Environment {
        crate::seal::Environment {
            float16: self.float16,
            rounding_rte_32: self.rounding_rte_32,
            denorm_preserve_32: self.denorm_preserve_32,
            subgroup_uniform_control_flow: self.subgroup_uniform_control_flow,
            maximal_reconvergence: self.maximal_reconvergence,
            merge_maximal_reconvergence_returns: self.merge_maximal_reconvergence_returns,
            inline_calls: self.inline_calls,
        }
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
        ]
        .into_iter()
        .chain(
            [InlineCalls::None, InlineCalls::InlineOnly, InlineCalls::InlineAndOptimize]
                .into_iter()
                .filter(move |&mode| mode != inline_calls)
                .map(move |mode| Self {
                    inline_calls: mode,
                    ..*self
                }),
        )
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

/// PCI vendor of AMD, whose Windows driver misreports cooperative matrix on
/// RDNA2.
const AMD_VENDOR: u32 = 0x1002;

/// `VK_KHR_shader_fma` (newer than ash 0.38).
pub(crate) const SHADER_FMA_EXTENSION: &CStr = c"VK_KHR_shader_fma";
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

/// TEMPORARY: whether the cooperative-matrix path is formed. It is a
/// performance choice, not a hardware property (`matrix` reports the device's
/// support), and moves to a `form MATRIX` default the kernels declare, when
/// this function is deleted. Not formed on RDNA2 (no WMMA units whatever its
/// driver reports; accelerated mixed-signedness packed dot identifies
/// RDNA3+).
fn matrix_path(vendor_id: u32, mixed_dot: bool) -> bool {
    vendor_id != AMD_VENDOR || mixed_dot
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
    /// `VK_KHR_workgroup_memory_explicit_layout`'s optional
    /// `workgroupMemoryExplicitLayout8BitAccess`: not part of the Vulkan floor
    /// (Issue #653, Qualcomm Adreno X2-90) and only enabled in `vkCreateDevice`
    /// when reported supported by the physical device.
    pub workgroup_memory_explicit_layout_8_bit_access: bool,
    /// Whether the cooperative-matrix path is formed ([`matrix_path`], the
    /// temporary performance rule).
    pub matrix_path: bool,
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

impl MemoryLayout {
    /// Whether `heap` has at least one memory type usable for ordinary
    /// unprotected buffers ([`MemoryType::usable`]).
    ///
    /// Heaps whose only memory types carry disqualifying flags (such as
    /// Qualcomm Adreno X2-90's protected-only heap 1 holding memory type 8
    /// `0x0021 = DEVICE_LOCAL | PROTECTED`, Issue #670) cannot back any
    /// Seismic allocation and are excluded from floor checks, heap totals,
    /// and budget accounting.
    pub fn heap_usable(&self, heap: usize) -> bool {
        self.types
            .iter()
            .any(|ty| ty.usable && ty.heap as usize == heap)
    }

    /// Whether `heap` has at least one usable memory type whose bit is set in
    /// `allowed_bits` (`VkMemoryRequirements::memoryTypeBits`).
    pub fn heap_supports_bits(&self, heap: usize, allowed_bits: u32) -> bool {
        self.types.iter().enumerate().any(|(index, ty)| {
            ty.usable
                && ty.heap as usize == heap
                && 1u32
                    .checked_shl(index as u32)
                    .is_some_and(|bit| allowed_bits & bit != 0)
        })
    }

    /// Total bytes across usable `DEVICE_LOCAL` heaps (excluding heaps whose
    /// memory types are all protected, lazily allocated, or otherwise unusable
    /// for unprotected buffers).
    pub fn device_local_bytes(&self) -> u64 {
        self.heaps
            .iter()
            .enumerate()
            .filter(|(index, heap)| heap.device_local && self.heap_usable(*index))
            .map(|(_, heap)| heap.bytes)
            .sum()
    }
}

/// One `VkMemoryHeap`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryHeap {
    pub bytes: u64,
    /// `VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`.
    pub device_local: bool,
}

/// `VkMemoryPropertyFlags` that disqualify a memory type from backing
/// Seismic's unprotected compute and transfer buffers:
/// - `PROTECTED`: requires `VK_BUFFER_CREATE_PROTECTED_BIT`, protected queues,
///   and the `protectedMemory` feature, none of which Seismic uses
///   (`VUID-vkBindBufferMemory-None-01898`, Issue #670).
/// - `LAZILY_ALLOCATED`: valid only for transient attachment images, never
///   buffers (`VUID-vkBindBufferMemory-memory-01035`).
/// - `DEVICE_COHERENT_AMD` / `DEVICE_UNCACHED_AMD`: forbidden unless
///   `VK_AMD_device_coherent_memory`'s `deviceCoherentMemory` feature is
///   enabled (`VUID-vkAllocateMemory-deviceCoherentMemory-02790`), which
///   Seismic never enables.
const UNUSABLE_MEMORY_PROPERTIES: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::PROTECTED.as_raw()
        | vk::MemoryPropertyFlags::LAZILY_ALLOCATED.as_raw()
        | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD.as_raw()
        | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD.as_raw(),
);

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
    /// Whether this memory type is usable for ordinary unprotected buffers
    /// (excludes `PROTECTED`, `LAZILY_ALLOCATED`, `DEVICE_COHERENT_AMD`, and
    /// `DEVICE_UNCACHED_AMD`).
    pub usable: bool,
}

impl MemoryType {
    /// Usable, host-visible, and coherent: the host maps it and its writes
    /// need no flush.
    pub fn mappable(&self) -> bool {
        self.usable && self.host_visible && self.host_coherent
    }
}

/// What the backend reads of a device's memory types for its own use:
/// where it lands host pages and its staging. Which kinds a buffer lies in is
/// the topology's placement rule, over the kinds it reports
/// (`crate::topology`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Allocation {
    /// The heaps of the device's own memory, whose usage its budget reads:
    /// its first usable device-local type's, or every usable non-window heap
    /// on a device whose memory is the host's, the device-local ones first.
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
        let usable_types = || {
            layout
                .types
                .iter()
                .enumerate()
                .filter(|(_, kind)| kind.usable)
                .map(|(index, kind)| (index as u32, kind))
        };
        let kinds = crate::topology::layout_kinds(layout);
        let is_secondary_bar =
            |heap: usize| seismic_topology::is_secondary_window_heap(&kinds, heap);
        let mut host = usable_types()
            .filter(|(_, kind)| {
                kind.mappable()
                    && !is_secondary_bar(kind.heap as usize)
                    && (memory_is_host || !kind.device_local)
            })
            .collect::<Vec<_>>();
        host.sort_by_key(|(_, kind)| !kind.host_cached);
        let host = host.into_iter().map(|(index, _)| index).collect::<Vec<_>>();
        let device_heaps = if memory_is_host {
            let mut heaps = (0..layout.heaps.len() as u32)
                .filter(|&heap| seismic_topology::is_usable_unified_heap(&kinds, heap as usize))
                .collect::<Vec<_>>();
            heaps.sort_by_key(|&heap| !layout.heaps[heap as usize].device_local);
            heaps
        } else {
            usable_types()
                .find(|(_, kind)| kind.device_local && !is_secondary_bar(kind.heap as usize))
                .or_else(|| usable_types().find(|(_, kind)| kind.device_local))
                .map(|(_, kind)| kind.heap)
                .into_iter()
                .collect()
        };
        Self { device_heaps, staging: host.first().copied(), host }
    }
}

impl DeviceInfo {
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
    pub(crate) fn requires_subgroup_size(&self) -> bool {
        let width = self.queried.subgroup_width.expect("a device meeting the floor has a known subgroup width");
        width == SubgroupWidth::Required32
    }

    /// Whether the device reports `shaderFloat16`, `RoundingModeRTE` for fp16,
    /// and `SignedZeroInfNanPreserve` for fp16, before the `float16_arithmetic`
    /// runtime correctness probe has run.
    pub(crate) fn queried_float16(&self) -> bool {
        self.queried.shader_float16
            && self.queried.shader_rounding_mode_rte_float16
            && self.queried.shader_signed_zero_inf_nan_preserve_float16
    }

    /// The `(min, max)` hardware subgroup sizes reported by the physical device
    /// (`VkPhysicalDeviceVulkan13Properties`).
    #[cfg(test)]
    pub(crate) fn queried_subgroup_size_bounds(&self) -> (u32, u32) {
        (self.queried.min_subgroup_size, self.queried.max_subgroup_size)
    }

    /// Whether the device reports `VK_KHR_cooperative_matrix` and the
    /// `f16 x f16 -> f32` 16x16x16 subgroup shape, before the
    /// `cooperative_matrix_f16` runtime correctness probe has run.
    pub(crate) fn queried_cooperative_matrix(&self) -> bool {
        self.queried.cooperative_matrix && self.queried.cooperative_matrix_f16_16x16x16
    }

    /// The `VK_KHR_shader_fma` widths the device reports, which opening it
    /// enables where fp32 is among them so the `shader_fma_32` probe can run.
    /// When the `fma_32` property holds (queried AND probed), `seismic_fma_rn`
    /// is bound to `OpFmaKHR`, so it is fused; otherwise it is GLSL `fma`,
    /// which the driver may fuse or round twice.
    pub(crate) fn shader_fma(&self) -> ShaderFma {
        self.queried.shader_fma
    }

    /// Whether the device reports `shaderDenormPreserveFloat32`, before the
    /// `denorm_preserve_32` runtime correctness probe has run.
    pub(crate) fn queried_denorm_preserve_float32(&self) -> bool {
        self.queried.shader_denorm_preserve_float32
    }

    /// Whether the device reports `VK_KHR_shader_maximal_reconvergence`,
    /// before the `maximal_reconvergence` runtime correctness probe has run.
    pub(crate) fn queried_maximal_reconvergence(&self) -> bool {
        self.queried.shader_maximal_reconvergence
    }

    /// Whether this driver requires merging multiple returns in functions that
    /// rely on `VK_KHR_shader_maximal_reconvergence` (Issues #469/#473/#688).
    pub(crate) fn prefers_merged_maximal_reconvergence_returns(&self) -> bool {
        self.driver_id == vk::DriverId::AMD_PROPRIETARY.as_raw()
            || self.driver_id == vk::DriverId::QUALCOMM_PROPRIETARY.as_raw()
    }

    /// The target this device, of `properties`, forms in.
    pub fn formation(&self, properties: &Properties) -> FormationTarget {
        let merge_returns = self.prefers_merged_maximal_reconvergence_returns();
        let inline_calls = if self.driver_id == vk::DriverId::MESA_RADV.as_raw()
            || self.driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA.as_raw()
        {
            InlineCalls::InlineAndOptimize
        } else if self.driver_id == vk::DriverId::QUALCOMM_PROPRIETARY.as_raw() {
            InlineCalls::InlineOnly
        } else {
            InlineCalls::None
        };
        let target = FormationTarget::of(properties, self.matrix_path, merge_returns, inline_calls);
        assert!(
            target.consistent(),
            "device properties produced an inconsistent formation target: {target:?}"
        );
        assert_eq!(
            target.matrix,
            properties.matrix.holds(),
            "device.matrix and SEISMIC_HAS_MATRIX must agree (target={target:?}, properties={properties:?})"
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

/// Return the floor-refusal diagnostic when any floor-gating Vulkan device
/// probe (`logical_subgroup_ops`, `compute_numerics`) failed or returned
/// unanswerable in `probed`, or `None` when no floor probe has failed.
///
/// Single owner shared by [`Description::properties`] (device opening) and
/// `seismic_runtime::probes::floor_failure` (measurement scheduling so a
/// floor-disqualified secondary GPU does not deadlock multi-GPU hosts).
pub fn floor_probe_failure(
    probed: &Probed,
    device_name: &str,
    driver_info: &str,
    subgroup_lanes: Option<u64>,
) -> Option<String> {
    let format_target = |probe_name: &str, detail: &str| match subgroup_lanes {
        Some(lanes) => format!(
            "{probe_name} probe failed on {device_name} ({driver_info}, {lanes} lanes): {detail}"
        ),
        None => format!("{probe_name} probe failed on {device_name} ({driver_info}): {detail}"),
    };
    for (probe_name, result, default_reason) in [
        (
            "logical_subgroup_ops",
            &probed.logical_subgroup_ops,
            "driver/compiler miscomputed logical subgroup operations",
        ),
        (
            "compute_numerics",
            &probed.compute_numerics,
            "driver/compiler miscomputed Vulkan compute shader numerics",
        ),
    ] {
        match result {
            Some(seismic_lang::device::ProbeResult::Answer(false)) => {
                return Some(format_target(probe_name, default_reason));
            }
            Some(seismic_lang::device::ProbeResult::Unanswerable(reason)) => {
                return Some(format_target(probe_name, reason));
            }
            Some(seismic_lang::device::ProbeResult::Answer(true)) | None => {}
        }
    }
    None
}

/// Read stored Vulkan device-property probe results for `identity` from `store`
/// at [`crate::probe::REVISION`] and return the floor-refusal diagnostic when
/// any floor-gating probe (`logical_subgroup_ops`, `compute_numerics`) failed
/// or returned unanswerable, or `None` when probes have not run, passed, or
/// stored bytes do not decode. Opens no device and runs no probes.
///
/// Single owner shared by discovery (`seismic_discovery::gather`), assessment
/// (`seismic_runtime::probes::floor_failure`), and live floor-disqualification
/// recovery so a floor-failed Vulkan GPU is consistently marked unavailable and
/// skipped in favor of healthy peers or CPU (#717, #749, #757).
pub fn stored_floor_probe_failure(
    store: &dyn seismic_native_target::ArtifactStore,
    identity: &seismic_topology::Identity,
    device_name: &str,
    driver_info: &str,
    subgroup_lanes: Option<u64>,
) -> Option<String> {
    let identity_bytes = postcard::to_allocvec(identity).expect("an executor identity serializes");
    let key = seismic_native_target::probe_artifact_key::<Probed>(
        &identity_bytes,
        crate::probe::REVISION,
    );
    let bytes = store.get(seismic_native_target::PROBES, &key)?;
    let probed: Probed = postcard::from_bytes(&bytes).ok()?;
    floor_probe_failure(&probed, device_name, driver_info, subgroup_lanes)
}

impl Description {
    /// The device's properties, its probes as `probed` holds them (each
    /// probe not run at its safe value); `Err` where it does not meet the
    /// floor.
    pub fn properties(&self, probed: &Probed) -> Result<Properties, String> {
        self.floor.clone()?;
        let properties = seismic_lang::device::vulkan::describe(&self.info.queried, probed)
            .expect("a device meeting the floor answers every property query");
        if let Some(message) = floor_probe_failure(
            probed,
            &self.info.name,
            &self.info.driver_info,
            Some(properties.subgroup_width.get()),
        ) {
            tracing::error!("{message}");
            return Err(message);
        }
        Ok(properties)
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
    #[cfg_attr(not(test), allow(dead_code))]
    max_subgroup_size: u32,
    max_compute_work_group_invocations: u32,
    max_compute_shared_memory_size: u32,
    max_compute_work_group_count: [u32; 3],
    shader_float16: bool,
    shader_rounding_mode_rte_float16: bool,
    shader_signed_zero_inf_nan_preserve_float16: bool,
    shader_rounding_mode_rte_float32: bool,
    cooperative_matrix: bool,
    /// Whether the device offers the f16 x f16 -> f32 16x16x16 subgroup
    /// shape (`matrix_shapes`).
    cooperative_matrix_f16_16x16x16: bool,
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

/// Whether `VK_KHR_workgroup_memory_explicit_layout` meets the Vulkan floor:
/// base, 16-bit, and scalar block layout. 8-bit access is intentionally not
/// required (e.g. Qualcomm Adreno X2-90, Issue #653) because no Vulkan kernel
/// uses 8-bit explicit-layout workgroup blocks and `seal::contract` forbids
/// `OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR`.
pub(crate) fn workgroup_memory_explicit_layout_floor(
    features: &vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'_>,
) -> bool {
    features.workgroup_memory_explicit_layout == vk::TRUE
        && features.workgroup_memory_explicit_layout16_bit_access == vk::TRUE
        && features.workgroup_memory_explicit_layout_scalar_block_layout == vk::TRUE
}

/// The `VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR` chained into
/// `vkCreateDevice`: always enables the floor features (base, 16-bit, scalar)
/// and enables 8-bit access only when the physical device reports supporting it.
pub(crate) fn explicit_layout_features(
    eight_bit_access: bool,
) -> vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'static> {
    vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default()
        .workgroup_memory_explicit_layout(true)
        .workgroup_memory_explicit_layout_scalar_block_layout(true)
        .workgroup_memory_explicit_layout8_bit_access(eight_bit_access)
        .workgroup_memory_explicit_layout16_bit_access(true)
}

/// The Vulkan 1.2 feature requirements of the device floor.
///
/// `shaderBufferInt64Atomics` is intentionally not required: Intel's
/// proprietary Windows Vulkan driver (`igvk64.dll`) reports it false on
/// Gen12 / Xe-LP (Iris Xe, Issue #891), no Vulkan kernel uses 64-bit buffer
/// atomics, and `seal::contract` forbids `OpCapability Int64Atomics`.
pub(crate) fn vulkan_1_2_floor_requirements(
    f12: &vk::PhysicalDeviceVulkan12Features<'_>,
) -> [(&'static str, bool); 8] {
    let on = |flag: vk::Bool32| flag == vk::TRUE;
    [
        ("bufferDeviceAddress", on(f12.buffer_device_address)),
        ("shaderInt8", on(f12.shader_int8)),
        ("storageBuffer8BitAccess", on(f12.storage_buffer8_bit_access)),
        ("scalarBlockLayout", on(f12.scalar_block_layout)),
        ("timelineSemaphore", on(f12.timeline_semaphore)),
        ("vulkanMemoryModel", on(f12.vulkan_memory_model)),
        ("vulkanMemoryModelDeviceScope", on(f12.vulkan_memory_model_device_scope)),
        ("shaderSubgroupExtendedTypes", on(f12.shader_subgroup_extended_types)),
    ]
}

/// The `VkPhysicalDeviceVulkan12Features` chained into `vkCreateDevice`.
///
/// `shaderBufferInt64Atomics` is intentionally left disabled (`vk::FALSE`) to
/// enforce by construction that no Vulkan kernel may depend on 64-bit buffer
/// atomics (Issue #891).
pub(crate) fn vulkan_1_2_features(
    shader_float16: bool,
    shared_int64_atomics: bool,
) -> vk::PhysicalDeviceVulkan12Features<'static> {
    vk::PhysicalDeviceVulkan12Features::default()
        .buffer_device_address(true)
        .shader_int8(true)
        // Enabled wherever queried so probes opened with unrun `Probed`
        // can validly test `OpCapability Float16`; `FormationTarget.float16`
        // still decides whether formed kernels emit any fp16 operations.
        .shader_float16(shader_float16)
        .storage_buffer8_bit_access(true)
        .scalar_block_layout(true)
        .timeline_semaphore(true)
        .vulkan_memory_model(true)
        .vulkan_memory_model_device_scope(true)
        .shader_subgroup_extended_types(true)
        .shader_shared_int64_atomics(shared_int64_atomics)
}

fn text(raw: &[std::ffi::c_char]) -> String {
    // SAFETY: Vulkan fixed-size name arrays are NUL-terminated.
    unsafe { CStr::from_ptr(raw.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Whether a Vulkan `apiVersion` meets the Vulkan 1.3 floor required before
/// chaining `VkPhysicalDeviceVulkan11*` / `12*` / `13*` structs onto `pNext`.
fn supports_vulkan_1_3(api_version: u32) -> bool {
    let major = vk::api_version_major(api_version);
    let minor = vk::api_version_minor(api_version);
    major > 1 || (major == 1 && minor >= 3)
}

/// Outcome of describing one physical device.
pub(crate) enum Described {
    /// A Vulkan 1.3+ physical device whose full properties and features were queried.
    Device(Description),
    /// A pre-Vulkan 1.3 physical device skipped after the Vulkan 1.0 base
    /// property query so 1.1/1.2/1.3 `pNext` structs are never passed to it.
    UnsupportedVersion { name: String, api_version: u32 },
}

/// Effective `max_group_threads` reported to Seismic declarations, tuner, and
/// launch validation.
///
/// Qualcomm Adreno (`QUALCOMM_PROPRIETARY`) reports
/// `maxComputeWorkGroupInvocations = 1024`, but cannot sustain 1024 concurrent
/// threads (whether 16 Wave64 waves on driver 32.0.172.2 or 32 Wave32 waves on
/// driver 32.0.187.1) for real register-heavy kernels requiring `barrier()`
/// co-residency: `vkQueueSubmit2` either fails with
/// `VK_ERROR_INITIALIZATION_FAILED` or stalls/TDRs the GPU (Issue #688). Cap
/// `max_group_threads` unconditionally to 512 on `QUALCOMM_PROPRIETARY` while
/// keeping the hardware Vulkan floor check against the raw
/// `max_compute_work_group_invocations`.
fn effective_max_group_threads(driver_id: vk::DriverId, raw_invocations: u32) -> u32 {
    const QUALCOMM_SAFE_GROUP_THREADS: u32 = 512;
    if driver_id == vk::DriverId::QUALCOMM_PROPRIETARY {
        raw_invocations.min(QUALCOMM_SAFE_GROUP_THREADS)
    } else {
        raw_invocations
    }
}

/// Describe one physical device.
pub(crate) fn describe(
    instance: &Arc<Instance>,
    physical: vk::PhysicalDevice,
) -> Result<Described, LoaderError> {
    let raw = instance.raw();
    // Query Vulkan 1.0 core properties first: valid on every Vulkan device and
    // lets us reject pre-1.3 drivers before touching `vkGetPhysicalDeviceProperties2`
    // or chaining Vulkan 1.1/1.2/1.3 `pNext` structs (which violates Vulkan
    // valid usage on pre-1.3 devices).
    let base = unsafe { raw.get_physical_device_properties(physical) };
    let name = text(&base.device_name);
    let api_major = vk::api_version_major(base.api_version);
    let api_minor = vk::api_version_minor(base.api_version);
    let api_patch = vk::api_version_patch(base.api_version);
    tracing::debug!(
        name = %name,
        vendor_id = format_args!("{:#06x}", base.vendor_id),
        device_id = format_args!("{:#06x}", base.device_id),
        api_version = format_args!("{api_major}.{api_minor}.{api_patch}"),
        "describing Vulkan physical device"
    );
    if !supports_vulkan_1_3(base.api_version) {
        tracing::debug!(
            name = %name,
            api_version = format_args!("{api_major}.{api_minor}.{api_patch}"),
            "skipping pre-Vulkan 1.3 physical device before querying 1.1/1.2/1.3 properties"
        );
        return Ok(Described::UnsupportedVersion {
            name,
            api_version: base.api_version,
        });
    }

    let extensions = crate::instance::enumerate_bounded::<u32, vk::ExtensionProperties>(
        "vkEnumerateDeviceExtensionProperties",
        |count, data| unsafe {
            (raw.fp_v1_0().enumerate_device_extension_properties)(
                physical,
                std::ptr::null(),
                count,
                data,
            )
        },
    )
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
        .push_next(&mut v12)
        .push_next(&mut v13);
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

    let mut explicit = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
    let mut atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
    let mut cooperative = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut shader_fma = ShaderFmaFeatures::default();
    let mut uniform_control_flow = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
    let mut maximal_reconvergence = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut executables = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut memory_priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f11)
        .push_next(&mut f12)
        .push_next(&mut f13);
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
    let families = unsafe { raw.get_physical_device_queue_family_properties(physical) };
    let (queue_family, dedicated_compute_queue, side_family) = select_queue_families(
        &families,
        v12.driver_id == vk::DriverId::MESA_RADV,
    );

    let memory = memory_layout(&unsafe { raw.get_physical_device_memory_properties(physical) });
    let device_type = match base.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => DeviceType::Discrete,
        vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceType::Integrated,
        vk::PhysicalDeviceType::CPU => DeviceType::Cpu,
        _ => DeviceType::Other,
    };
    let allocation = Allocation::of(&memory, device_type.memory_is_host());
    let subgroup_width = SubgroupWidth::of(
        v13.min_subgroup_size,
        v13.max_subgroup_size,
        v13.required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE),
    );
    let on = |value: vk::Bool32| value == vk::TRUE;
    let mixed_dot = on(v13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated);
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
    let has_matrix_path = matrix_path(base.vendor_id, mixed_dot);
    let has_float16 = on(f12.shader_float16)
        && on(v12.shader_rounding_mode_rte_float16)
        && on(v12.shader_signed_zero_inf_nan_preserve_float16);
    let has_subgroup_32 = matches!(
        subgroup_width,
        Some(SubgroupWidth::Required32 | SubgroupWidth::Fixed32)
    );
    // Gate cooperative-matrix support at the query layer by the same
    // path/float16/subgroup-width contract `FormationTarget::of` enforces so
    // `.seismic` declarations (`device.matrix`) and GLSL (`SEISMIC_HAS_MATRIX`)
    // always agree — preventing round-count/tile-shape desync on AMD RDNA2
    // drivers that advertise `VK_KHR_cooperative_matrix` without WMMA hardware.
    let usable_cooperative_matrix =
        on(cooperative.cooperative_matrix) && has_matrix_path && has_float16 && has_subgroup_32;
    let queried = Queried {
        device_type,
        amd_compute_units,
        nv_shader_sm_count,
        subgroup_width,
        min_subgroup_size: v13.min_subgroup_size,
        max_subgroup_size: v13.max_subgroup_size,
        max_compute_work_group_invocations: effective_max_group_threads(
            v12.driver_id,
            base.limits.max_compute_work_group_invocations,
        ),
        max_compute_shared_memory_size: base.limits.max_compute_shared_memory_size,
        max_compute_work_group_count: base.limits.max_compute_work_group_count,
        shader_float16: on(f12.shader_float16),
        shader_rounding_mode_rte_float16: on(v12.shader_rounding_mode_rte_float16),
        shader_signed_zero_inf_nan_preserve_float16: on(v12.shader_signed_zero_inf_nan_preserve_float16),
        shader_rounding_mode_rte_float32: on(v12.shader_rounding_mode_rte_float32),
        cooperative_matrix: usable_cooperative_matrix,
        cooperative_matrix_f16_16x16x16: usable_cooperative_matrix && matrix_shapes(instance, physical),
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
        name,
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
            max_allocation_bytes: v11.max_memory_allocation_size.min(v13.max_buffer_size),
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
        workgroup_memory_explicit_layout_8_bit_access: on(
            explicit.workgroup_memory_explicit_layout8_bit_access,
        ),
        matrix_path: has_matrix_path,
        luid: (v11.device_luid_valid == vk::TRUE).then_some(v11.device_luid),
        pci: has_pci_bus_info.then_some(PciLocation {
            domain: pci_bus_info.pci_domain,
            bus: pci_bus_info.pci_bus,
            device: pci_bus_info.pci_device,
        }),
        memory,
        allocation,
        queried,
    };

    let subgroup_operations = vk::SubgroupFeatureFlags::BASIC
        | vk::SubgroupFeatureFlags::VOTE
        | vk::SubgroupFeatureFlags::ARITHMETIC
        | vk::SubgroupFeatureFlags::BALLOT
        | vk::SubgroupFeatureFlags::SHUFFLE
        | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
        | vk::SubgroupFeatureFlags::CLUSTERED
        | vk::SubgroupFeatureFlags::QUAD;
    let requirements_prefix = [
        ("Vulkan 1.3", supports_vulkan_1_3(base.api_version)),
        ("a compute queue with timestamps", queue_family.is_some()),
        ("shaderInt64", on(core.shader_int64)),
        ("shaderInt16", on(core.shader_int16)),
        ("storageBuffer16BitAccess", on(f11.storage_buffer16_bit_access)),
    ];
    let v12_requirements = vulkan_1_2_floor_requirements(&f12);
    let requirements_suffix = [
        ("synchronization2", on(f13.synchronization2)),
        ("maintenance4", on(f13.maintenance4)),
        ("pipelineCreationCacheControl", on(f13.pipeline_creation_cache_control)),
        ("shaderIntegerDotProduct", on(f13.shader_integer_dot_product)),
        ("subgroupSizeControl", on(f13.subgroup_size_control)),
        ("computeFullSubgroups", on(f13.compute_full_subgroups)),
        ("a requirable subgroup size of 32, or a fixed subgroup size of 32 or 64", subgroup_width.is_some()),
        ("subgroup operations in compute", v11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE)),
        ("basic, vote, arithmetic, ballot, shuffle, shuffle-relative, clustered and quad subgroup operations", v11.subgroup_supported_operations.contains(subgroup_operations)),
        ("VK_KHR_workgroup_memory_explicit_layout", has(FLOOR_EXTENSIONS[0])),
        (
            "workgroupMemoryExplicitLayout (base, 16-bit, scalar)",
            workgroup_memory_explicit_layout_floor(&explicit),
        ),
        ("VK_EXT_memory_budget", has(FLOOR_EXTENSIONS[1])),
        ("RTE rounding for fp32", on(v12.shader_rounding_mode_rte_float32)),
        ("SignedZeroInfNanPreserve for fp32", on(v12.shader_signed_zero_inf_nan_preserve_float32)),
        ("32 KiB of shared memory", queries_answer.as_ref().is_ok_and(|properties| properties.shared_bytes_per_group.get() >= FLOOR_SHARED_BYTES)),
        ("1024 invocations per workgroup", u64::from(limits.max_compute_work_group_invocations) >= FLOOR_INVOCATIONS),
        ("65535 workgroups on every axis", limits.max_compute_work_group_count.iter().all(|count| *count >= FLOOR_GROUP_COUNT)),
        ("workgroup size (1024, 1024, 64)", limits.max_compute_work_group_size.iter().zip(FLOOR_GROUP_SIZE).all(|(size, floor)| *size >= floor)),
        ("128 bytes of push constants", limits.max_push_constants_size >= FLOOR_PUSH_CONSTANT_BYTES),
        ("a GPU or CPU device type", !matches!(info.device_type, DeviceType::Other)),
        (
            "a device-local heap",
            info.memory
                .heaps
                .iter()
                .enumerate()
                .any(|(index, heap)| heap.device_local && heap.bytes > 0 && info.memory.heap_usable(index)),
        ),
        ("host-visible coherent memory", info.memory.types.iter().any(MemoryType::mappable)),
        ("device memory", !info.allocation.device_heaps.is_empty()),
        ("host staging memory", info.allocation.staging.is_some()),
        ("a nonzero allocation limit", info.limits.max_allocation_bytes > 0),
    ];
    let floor = match requirements_prefix
        .iter()
        .chain(&v12_requirements)
        .chain(&requirements_suffix)
        .find(|(_, met)| !met)
    {
        Some((missing, _)) => Err(format!("missing {missing}")),
        None => queries_answer.map(|_| ()).map_err(|unanswered| unanswered.to_string()),
    };
    tracing::debug!(
        name = %info.name,
        extensions = extensions.len(),
        floor_ok = floor.is_ok(),
        floor_err = floor.as_ref().err().map(String::as_str),
        "described Vulkan physical device"
    );
    Ok(Described::Device(Description {
        handle: DeviceHandle::new(instance.clone(), physical, info.uuid, info.luid, info.pci),
        info,
        floor,
    }))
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
                    usable: !kind.property_flags.intersects(UNUSABLE_MEMORY_PROPERTIES),
                }
            })
            .collect(),
    }
}

/// Whether the device offers subgroup-scope 16x16x16 cooperative matrix
/// with f16 x f16 -> f32, the one shape the kernels multiply with. (Integer
/// shapes are not required: no kernel uses them, and NVIDIA offers s8 only
/// as 16x16x32.)
fn matrix_shapes(instance: &Instance, physical: vk::PhysicalDevice) -> bool {
    let loader = ash::khr::cooperative_matrix::Instance::new(instance.entry(), instance.raw());
    let supported = match crate::instance::enumerate_bounded::<
        u32,
        vk::CooperativeMatrixPropertiesKHR<'static>,
    >(
        "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
        |count, data| unsafe {
            (loader.fp().get_physical_device_cooperative_matrix_properties_khr)(
                physical, count, data,
            )
        },
    ) {
        Ok(shapes) => Some(shapes.iter().any(|shape| {
            shape.scope == vk::ScopeKHR::SUBGROUP
                && (shape.m_size, shape.n_size, shape.k_size) == (16, 16, 16)
                && shape.a_type == vk::ComponentTypeKHR::FLOAT16
                && shape.b_type == vk::ComponentTypeKHR::FLOAT16
                && shape.c_type == vk::ComponentTypeKHR::FLOAT32
                && shape.result_type == vk::ComponentTypeKHR::FLOAT32
        })),
        Err(error) => {
            tracing::warn!(
                %error,
                "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR failed; treating cooperative matrix as unavailable"
            );
            None
        }
    };
    seismic_topology::resolve(&[("VK_KHR_cooperative_matrix", &|| supported)], "default", || false).0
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
            usable: true,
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
    fn windows_3heap_igpu_excludes_secondary_bar_window_from_device_heaps_and_host() {
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 12_637_700_096, device_local: true },
                MemoryHeap { bytes: 6_318_850_048, device_local: false },
                MemoryHeap { bytes: 268_435_456, device_local: true },
            ],
            types: vec![
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                MemoryType { heap: 2, device_local: true, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: true, usable: true },
            ],
        };
        let allocation = Allocation::of(&layout, true);
        assert_eq!(allocation.device_heaps, vec![0, 1]);
        assert_eq!(allocation.host, vec![3, 1]);
        assert_eq!(allocation.staging, Some(3));
    }

    /// Issue #539: Windows 11 Ryzen 5 7530U integrated Radeon with a 256 MiB
    /// BIOS carve-out (`heap[0]`), 7.45 GiB shared heap (`heap[1]`), and
    /// 256 MiB BAR window (`heap[2]`) must still exclude `heap[2]` from
    /// `device_heaps` and `host` even though `heap[0] == WINDOW_BYTES`.
    #[test]
    fn windows_3heap_256mb_carveout_igpu_excludes_secondary_bar_window() {
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 268_435_456, device_local: true },
                MemoryHeap { bytes: 8_000_634_880, device_local: false },
                MemoryHeap { bytes: 268_435_456, device_local: true },
            ],
            types: vec![
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: true },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                MemoryType { heap: 2, device_local: true, host_visible: true, host_coherent: true, host_cached: false, usable: true },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: true, usable: true },
            ],
        };
        let allocation = Allocation::of(&layout, true);
        assert_eq!(allocation.device_heaps, vec![0, 1]);
        assert_eq!(allocation.host, vec![3, 1]);
        assert_eq!(allocation.staging, Some(3));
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
    fn rdna2_without_matrix_path_keeps_properties_and_formation_matrix_in_sync() {
        use seismic_lang::device::Probes;
        let has_matrix_path = matrix_path(AMD_VENDOR, false);
        assert!(!has_matrix_path, "AMD RDNA2 (no mixed_dot) disables the cooperative-matrix path");
        // Even if the driver advertises VK_KHR_cooperative_matrix (Windows
        // amdvlk on RDNA2), gating at the query layer keeps device.matrix and
        // SEISMIC_HAS_MATRIX identically false.
        let usable = true && has_matrix_path;
        let queried = Queried {
            device_type: DeviceType::Discrete,
            amd_compute_units: Some(72),
            nv_shader_sm_count: None,
            subgroup_width: Some(SubgroupWidth::Required32),
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65536,
            max_compute_work_group_count: [65535; 3],
            shader_float16: true,
            shader_rounding_mode_rte_float16: true,
            shader_signed_zero_inf_nan_preserve_float16: true,
            shader_rounding_mode_rte_float32: true,
            cooperative_matrix: usable,
            cooperative_matrix_f16_16x16x16: usable,
            integer_dot_product_4x8_mixed_signedness_accelerated: false,
            shader_buffer_float32_atomic_add: true,
            shader_shared_int64_atomics: true,
            shader_denorm_preserve_float32: true,
            shader_fma: ShaderFma::default(),
            shader_subgroup_uniform_control_flow: true,
            shader_maximal_reconvergence: true,
        };
        let mut probed = Probed::default();
        probed.record("cooperative_matrix_f16", seismic_lang::device::ProbeResult::Answer(1)).unwrap();
        let properties = seismic_lang::device::vulkan::describe(&queried, &probed).unwrap();
        let target = FormationTarget::of(&properties, has_matrix_path, false, InlineCalls::InlineAndOptimize);
        assert!(!properties.matrix.holds());
        assert!(!target.matrix);
        assert_eq!(properties.matrix.holds(), target.matrix);
    }

    #[test]
    fn supports_vulkan_1_3_rejects_pre_1_3_versions() {
        assert!(!supports_vulkan_1_3(0));
        assert!(!supports_vulkan_1_3(vk::make_api_version(0, 1, 0, 0)));
        assert!(!supports_vulkan_1_3(vk::make_api_version(0, 1, 1, 130)));
        assert!(!supports_vulkan_1_3(vk::make_api_version(0, 1, 2, 200)));
        assert!(supports_vulkan_1_3(vk::make_api_version(0, 1, 3, 0)));
        assert!(supports_vulkan_1_3(vk::make_api_version(0, 1, 3, 280)));
        assert!(supports_vulkan_1_3(vk::make_api_version(0, 1, 4, 0)));
        assert!(supports_vulkan_1_3(vk::make_api_version(0, 2, 0, 0)));
    }

    #[test]
    fn driver_formation_flags_keep_amd_proprietary_non_inlining_and_radv_inlining() {
        let queried = Queried {
            device_type: DeviceType::Discrete,
            amd_compute_units: Some(96),
            nv_shader_sm_count: None,
            subgroup_width: Some(SubgroupWidth::Required32),
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65536,
            max_compute_work_group_count: [65535; 3],
            shader_float16: true,
            shader_rounding_mode_rte_float16: true,
            shader_signed_zero_inf_nan_preserve_float16: true,
            shader_rounding_mode_rte_float32: true,
            cooperative_matrix: true,
            cooperative_matrix_f16_16x16x16: true,
            integer_dot_product_4x8_mixed_signedness_accelerated: true,
            shader_buffer_float32_atomic_add: true,
            shader_shared_int64_atomics: true,
            shader_denorm_preserve_float32: true,
            shader_fma: ShaderFma::default(),
            shader_subgroup_uniform_control_flow: true,
            shader_maximal_reconvergence: true,
        };
        use seismic_lang::device::{ProbeResult, Probes};
        let mut probed = Probed::default();
        probed.record("maximal_reconvergence", ProbeResult::Answer(1)).unwrap();
        let properties = seismic_lang::device::vulkan::describe(&queried, &probed).unwrap();
        let layout = discrete(1 << 30);
        let allocation = Allocation::of(&layout, false);
        let device_for = |driver: vk::DriverId| DeviceInfo {
            name: "Test GPU".into(),
            uuid: [0; 16],
            vendor_id: AMD_VENDOR,
            device_id: 0x744c,
            device_type: DeviceType::Discrete,
            driver_id: driver.as_raw(),
            driver_name: String::new(),
            driver_info: String::new(),
            driver_version: 1,
            api_version: vk::make_api_version(0, 1, 3, 0),
            pipeline_cache_uuid: [0; 16],
            limits: Limits {
                max_group_count: [65535; 3],
                max_group_size: [1024, 1024, 64],
                max_allocation_bytes: 1 << 32,
                max_memory_allocations: 4096,
                timestamp_period: 1.0,
                timestamp_valid_bits: 64,
            },
            queue_family: 0,
            dedicated_compute_queue: true,
            queue_count: 1,
            side_family: None,
            pipeline_statistics: false,
            memory_priority: false,
            workgroup_memory_explicit_layout_8_bit_access: false,
            matrix_path: true,
            luid: None,
            pci: None,
            memory: layout.clone(),
            allocation: allocation.clone(),
            queried: queried.clone(),
        };

        let amd_prop = device_for(vk::DriverId::AMD_PROPRIETARY).formation(&properties);
        assert!(amd_prop.merge_maximal_reconvergence_returns);
        assert_eq!(
            amd_prop.inline_calls,
            InlineCalls::None,
            "AMD_PROPRIETARY must not enable global inline_calls (Issues #469/#473)"
        );
        assert!(amd_prop.identity().contains("inline_calls=false"));

        let radv = device_for(vk::DriverId::MESA_RADV).formation(&properties);
        assert!(!radv.merge_maximal_reconvergence_returns);
        assert_eq!(
            radv.inline_calls,
            InlineCalls::InlineAndOptimize,
            "MESA_RADV must enable InlineAndOptimize (Issues #356/#724)"
        );
        assert!(radv.identity().contains("inline_calls=true"));

        let anv = device_for(vk::DriverId::INTEL_OPEN_SOURCE_MESA).formation(&properties);
        assert!(!anv.merge_maximal_reconvergence_returns);
        assert_eq!(
            anv.inline_calls,
            InlineCalls::InlineAndOptimize,
            "INTEL_OPEN_SOURCE_MESA (Mesa ANV) must enable InlineAndOptimize (Issues #356/#724)"
        );
        assert!(anv.identity().contains("inline_calls=true"));

        let nvidia = device_for(vk::DriverId::NVIDIA_PROPRIETARY).formation(&properties);
        assert!(!nvidia.merge_maximal_reconvergence_returns);
        assert_eq!(nvidia.inline_calls, InlineCalls::None);

        let qualcomm = device_for(vk::DriverId::QUALCOMM_PROPRIETARY).formation(&properties);
        assert!(
            qualcomm.merge_maximal_reconvergence_returns,
            "QUALCOMM_PROPRIETARY must enable merge_maximal_reconvergence_returns (Issue #688)"
        );
        assert_eq!(
            qualcomm.inline_calls,
            InlineCalls::InlineOnly,
            "QUALCOMM_PROPRIETARY must use InlineOnly without #724 SSA/CFG rewrites (Issue #688)"
        );
        assert!(qualcomm.identity().contains("merge_maximal_reconvergence_returns=true"));
        assert!(qualcomm.identity().contains("inline_calls=plain"));

        // Without maximal_reconvergence (either unqueried or failed probe),
        // QUALCOMM_PROPRIETARY still keeps InlineOnly and stays consistent with
        // merge_maximal_reconvergence_returns=false.
        let mut no_max_reconv_queried = queried.clone();
        no_max_reconv_queried.shader_maximal_reconvergence = false;
        let no_max_reconv_props =
            seismic_lang::device::vulkan::describe(&no_max_reconv_queried, &probed).unwrap();
        let qualcomm_no_mr = device_for(vk::DriverId::QUALCOMM_PROPRIETARY).formation(&no_max_reconv_props);
        assert!(!qualcomm_no_mr.merge_maximal_reconvergence_returns);
        assert_eq!(qualcomm_no_mr.inline_calls, InlineCalls::InlineOnly);
        assert!(qualcomm_no_mr.consistent());

        let mut failed_mr_probed = Probed::default();
        failed_mr_probed.record("maximal_reconvergence", ProbeResult::Answer(0)).unwrap();
        let failed_mr_props =
            seismic_lang::device::vulkan::describe(&queried, &failed_mr_probed).unwrap();
        assert!(!failed_mr_props.maximal_reconvergence.holds());
        let amd_failed_mr = device_for(vk::DriverId::AMD_PROPRIETARY).formation(&failed_mr_props);
        assert!(!amd_failed_mr.maximal_reconvergence);
        assert!(!amd_failed_mr.merge_maximal_reconvergence_returns);
        assert!(amd_failed_mr.consistent());
    }

    #[test]
    fn shader_fma_32_and_maximal_reconvergence_probes_gate_optional_features() {
        use seismic_lang::device::{ProbeResult, Probes};
        let queried = Queried {
            device_type: DeviceType::Discrete,
            amd_compute_units: Some(8),
            nv_shader_sm_count: None,
            subgroup_width: Some(SubgroupWidth::Fixed64),
            min_subgroup_size: 64,
            max_subgroup_size: 64,
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65536,
            max_compute_work_group_count: [65535; 3],
            shader_float16: false,
            shader_rounding_mode_rte_float16: false,
            shader_signed_zero_inf_nan_preserve_float16: false,
            shader_rounding_mode_rte_float32: true,
            cooperative_matrix: false,
            cooperative_matrix_f16_16x16x16: false,
            integer_dot_product_4x8_mixed_signedness_accelerated: false,
            shader_buffer_float32_atomic_add: false,
            shader_shared_int64_atomics: true,
            shader_denorm_preserve_float32: true,
            shader_fma: ShaderFma { float16: false, float32: true, float64: false },
            shader_subgroup_uniform_control_flow: true,
            shader_maximal_reconvergence: true,
        };

        // Unrun probes take safe values: denorm_preserve_32, fma_32, and
        // maximal_reconvergence are false.
        let unprobed = seismic_lang::device::vulkan::describe(&queried, &Probed::default()).unwrap();
        assert!(!unprobed.denorm_preserve_32.holds());
        assert!(!unprobed.fma_32.holds());
        assert!(!unprobed.maximal_reconvergence.holds());
        assert!(!FormationTarget::of(&unprobed, false, false, InlineCalls::InlineAndOptimize).denorm_preserve_32);

        // Failed probes degrade gracefully without disabling the device.
        let mut failed = Probed::default();
        failed.record("denorm_preserve_32", ProbeResult::Answer(0)).unwrap();
        failed.record("shader_fma_32", ProbeResult::Answer(0)).unwrap();
        failed.record("maximal_reconvergence", ProbeResult::Answer(0)).unwrap();
        let failed_props = seismic_lang::device::vulkan::describe(&queried, &failed).unwrap();
        assert!(!failed_props.denorm_preserve_32.holds());
        assert!(!failed_props.fma_32.holds());
        assert!(!failed_props.maximal_reconvergence.holds());
        let failed_target = FormationTarget::of(&failed_props, false, false, InlineCalls::InlineAndOptimize);
        assert!(!failed_target.denorm_preserve_32);
        assert!(!failed_target.maximal_reconvergence);

        // Passing probes enable all optional execution modes/extensions when queried.
        let mut passed = Probed::default();
        passed.record("denorm_preserve_32", ProbeResult::Answer(1)).unwrap();
        passed.record("shader_fma_32", ProbeResult::Answer(1)).unwrap();
        passed.record("maximal_reconvergence", ProbeResult::Answer(1)).unwrap();
        let passed_props = seismic_lang::device::vulkan::describe(&queried, &passed).unwrap();
        assert!(passed_props.denorm_preserve_32.holds());
        assert!(passed_props.fma_32.holds());
        assert!(passed_props.maximal_reconvergence.holds());
        let passed_target = FormationTarget::of(&passed_props, false, false, InlineCalls::InlineAndOptimize);
        assert!(passed_target.denorm_preserve_32);
        assert!(passed_target.maximal_reconvergence);
    }

    #[test]
    fn float16_probe_gates_formation_float16_and_matrix_in_sync() {
        use seismic_lang::device::{ProbeResult, Probes};
        let queried = Queried {
            device_type: DeviceType::Integrated,
            amd_compute_units: Some(11),
            nv_shader_sm_count: None,
            subgroup_width: Some(SubgroupWidth::Fixed64),
            min_subgroup_size: 64,
            max_subgroup_size: 64,
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65536,
            max_compute_work_group_count: [65535; 3],
            shader_float16: true,
            shader_rounding_mode_rte_float16: true,
            shader_signed_zero_inf_nan_preserve_float16: true,
            shader_rounding_mode_rte_float32: true,
            cooperative_matrix: true,
            cooperative_matrix_f16_16x16x16: true,
            integer_dot_product_4x8_mixed_signedness_accelerated: true,
            shader_buffer_float32_atomic_add: true,
            shader_shared_int64_atomics: true,
            shader_denorm_preserve_float32: true,
            shader_fma: ShaderFma::default(),
            shader_subgroup_uniform_control_flow: true,
            shader_maximal_reconvergence: true,
        };

        // Unrun probe takes safe value: float16 = false.
        let unprobed = seismic_lang::device::vulkan::describe(&queried, &Probed::default()).unwrap();
        assert!(!unprobed.float16.holds());
        assert!(!FormationTarget::of(&unprobed, true, false, InlineCalls::InlineAndOptimize).float16);

        // Failed float16_arithmetic probe disables float16 AND keeps matrix == false
        // even if cooperative_matrix_f16 answered 1 (preserving the device.matrix == SEISMIC_HAS_MATRIX invariant).
        let mut failed = Probed::default();
        failed.record("float16_arithmetic", ProbeResult::Answer(0)).unwrap();
        failed.record("cooperative_matrix_f16", ProbeResult::Answer(1)).unwrap();
        let failed_props = seismic_lang::device::vulkan::describe(&queried, &failed).unwrap();
        assert!(!failed_props.float16.holds());
        assert!(!failed_props.matrix.holds());
        let failed_target = FormationTarget::of(&failed_props, true, false, InlineCalls::InlineAndOptimize);
        assert!(!failed_target.float16);
        assert!(!failed_target.matrix);
        assert_eq!(failed_target.matrix, failed_props.matrix.holds());

        // Passing float16_arithmetic probe enables float16 cleanly.
        let mut passed = Probed::default();
        passed.record("float16_arithmetic", ProbeResult::Answer(1)).unwrap();
        let passed_props = seismic_lang::device::vulkan::describe(&queried, &passed).unwrap();
        assert!(passed_props.float16.holds());
        let passed_target = FormationTarget::of(&passed_props, true, false, InlineCalls::InlineAndOptimize);
        assert!(passed_target.float16);
        assert_eq!(passed_target.subgroup_lanes, 64);
    }

    /// Regression for Issue #653: Qualcomm Adreno X2-90 exposes base, 16-bit,
    /// and scalar `workgroupMemoryExplicitLayout` without 8-bit access. It must
    /// satisfy the floor and leave `workgroupMemoryExplicitLayout8BitAccess`
    /// disabled in `vkCreateDevice` while enabling it where supported.
    #[test]
    fn workgroup_memory_explicit_layout_floor_accepts_adreno_without_8bit_access() {
        let adreno = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default()
            .workgroup_memory_explicit_layout(true)
            .workgroup_memory_explicit_layout_scalar_block_layout(true)
            .workgroup_memory_explicit_layout16_bit_access(true)
            .workgroup_memory_explicit_layout8_bit_access(false);
        assert!(
            workgroup_memory_explicit_layout_floor(&adreno),
            "base + 16-bit + scalar explicit layout without 8-bit access must pass the floor"
        );

        let full = adreno.workgroup_memory_explicit_layout8_bit_access(true);
        assert!(workgroup_memory_explicit_layout_floor(&full));

        for missing in [
            adreno.workgroup_memory_explicit_layout(false),
            adreno.workgroup_memory_explicit_layout16_bit_access(false),
            adreno.workgroup_memory_explicit_layout_scalar_block_layout(false),
        ] {
            assert!(
                !workgroup_memory_explicit_layout_floor(&missing),
                "missing base, 16-bit, or scalar explicit layout must fail the floor"
            );
        }

        let create_without_8bit = explicit_layout_features(false);
        assert_eq!(create_without_8bit.workgroup_memory_explicit_layout, vk::TRUE);
        assert_eq!(create_without_8bit.workgroup_memory_explicit_layout16_bit_access, vk::TRUE);
        assert_eq!(create_without_8bit.workgroup_memory_explicit_layout_scalar_block_layout, vk::TRUE);
        assert_eq!(create_without_8bit.workgroup_memory_explicit_layout8_bit_access, vk::FALSE);

        let create_with_8bit = explicit_layout_features(true);
        assert_eq!(create_with_8bit.workgroup_memory_explicit_layout8_bit_access, vk::TRUE);
    }

    /// Regression for Issue #891: Intel's proprietary Windows Vulkan driver
    /// (`igvk64.dll`) reports `shaderBufferInt64Atomics = false` on Gen12 /
    /// Xe-LP (Iris Xe). It must satisfy the Vulkan 1.2 feature floor and
    /// `vkCreateDevice` must leave `shader_buffer_int64_atomics` disabled.
    #[test]
    fn vulkan_1_2_floor_accepts_intel_iris_xe_without_buffer_int64_atomics() {
        let iris_xe = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .shader_int8(true)
            .storage_buffer8_bit_access(true)
            .scalar_block_layout(true)
            .timeline_semaphore(true)
            .vulkan_memory_model(true)
            .vulkan_memory_model_device_scope(true)
            .shader_subgroup_extended_types(true)
            .shader_buffer_int64_atomics(false)
            .shader_shared_int64_atomics(false);
        let missing = vulkan_1_2_floor_requirements(&iris_xe)
            .into_iter()
            .find(|(_, met)| !met);
        assert_eq!(
            missing, None,
            "device without shaderBufferInt64Atomics must pass the Vulkan 1.2 floor"
        );

        let full = iris_xe.shader_buffer_int64_atomics(true);
        assert!(vulkan_1_2_floor_requirements(&full).into_iter().all(|(_, met)| met));

        for (expected, disabled) in [
            ("bufferDeviceAddress", iris_xe.buffer_device_address(false)),
            ("shaderInt8", iris_xe.shader_int8(false)),
            ("storageBuffer8BitAccess", iris_xe.storage_buffer8_bit_access(false)),
            ("scalarBlockLayout", iris_xe.scalar_block_layout(false)),
            ("timelineSemaphore", iris_xe.timeline_semaphore(false)),
            ("vulkanMemoryModel", iris_xe.vulkan_memory_model(false)),
            ("vulkanMemoryModelDeviceScope", iris_xe.vulkan_memory_model_device_scope(false)),
            ("shaderSubgroupExtendedTypes", iris_xe.shader_subgroup_extended_types(false)),
        ] {
            let missing = vulkan_1_2_floor_requirements(&disabled)
                .into_iter()
                .find(|(_, met)| !met)
                .map(|(name, _)| name);
            assert_eq!(
                missing,
                Some(expected),
                "missing {expected} must fail the Vulkan 1.2 floor"
            );
        }

        let create_iris_xe = vulkan_1_2_features(true, false);
        assert_eq!(create_iris_xe.shader_buffer_int64_atomics, vk::FALSE);
        assert_eq!(create_iris_xe.shader_shared_int64_atomics, vk::FALSE);
        assert_eq!(create_iris_xe.shader_float16, vk::TRUE);
        assert!(vulkan_1_2_floor_requirements(&create_iris_xe).into_iter().all(|(_, met)| met));

        let create_with_shared = vulkan_1_2_features(false, true);
        assert_eq!(create_with_shared.shader_buffer_int64_atomics, vk::FALSE);
        assert_eq!(create_with_shared.shader_shared_int64_atomics, vk::TRUE);
        assert_eq!(create_with_shared.shader_float16, vk::FALSE);
    }

    /// Regression for Issue #670: Qualcomm Adreno X2-90 exposes 11 memory types
    /// across 3 heaps, including memory type 8 (`0x0021 = DEVICE_LOCAL |
    /// PROTECTED`) on heap 1. `memory_layout` must mark protected, lazily
    /// allocated, and AMD device-coherent/uncached memory types as unusable
    /// while preserving `RDMA_CAPABLE_NV`, and `Allocation::of` /
    /// `device_local_bytes` must exclude protected-only heaps.
    #[test]
    fn adreno_x2_90_memory_layout_excludes_protected_and_unusable_types_and_heaps() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 3,
            ..Default::default()
        };
        props.memory_heaps[0] = vk::MemoryHeap {
            size: 24 * GIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        props.memory_heaps[1] = vk::MemoryHeap {
            size: 512 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };
        props.memory_heaps[2] = vk::MemoryHeap {
            size: 256 * MIB,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        };

        let raw_types: [(u32, vk::MemoryPropertyFlags); 11] = [
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT),
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED),
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::LAZILY_ALLOCATED),
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL),
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT),
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED),
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED),
            // Exact reported Adreno X2-90 type 8: heap 1, 0x0021 (DEVICE_LOCAL | PROTECTED).
            (1, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::PROTECTED),
            (2, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::LAZILY_ALLOCATED),
            (2, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::PROTECTED),
        ];
        props.memory_type_count = raw_types.len() as u32;
        for (i, (heap_index, property_flags)) in raw_types.into_iter().enumerate() {
            props.memory_types[i] = vk::MemoryType { property_flags, heap_index };
        }

        let layout = memory_layout(&props);
        assert_eq!(layout.heaps.len(), 3);
        assert_eq!(layout.types.len(), 11);
        assert!(layout.types[0].usable);
        assert!(layout.types[6].usable && layout.types[6].mappable() && layout.types[6].host_cached);
        assert!(!layout.types[3].usable, "LAZILY_ALLOCATED must be unusable");
        assert!(!layout.types[8].usable, "PROTECTED type 8 must be unusable");
        assert!(!layout.types[9].usable, "LAZILY_ALLOCATED type 9 must be unusable");
        assert!(!layout.types[10].usable, "PROTECTED type 10 must be unusable");

        assert!(layout.heap_usable(0));
        assert!(!layout.heap_usable(1), "protected-only heap 1 must not be usable");
        assert!(!layout.heap_usable(2), "unusable-only heap 2 must not be usable");
        assert_eq!(
            layout.device_local_bytes(),
            24 * GIB,
            "device_local_bytes must count only usable heap 0"
        );
        assert!(layout.heap_supports_bits(0, 0x41));
        assert!(!layout.heap_supports_bits(1, 0x41));
        assert!(!layout.heap_supports_bits(2, 0x41));

        let allocation = Allocation::of(&layout, true);
        assert_eq!(allocation.device_heaps, vec![0]);
        assert_eq!(allocation.staging, Some(6));
        assert!(allocation.host.iter().all(|&mt| layout.types[mt as usize].usable));
        assert!(!allocation.host.contains(&8));
    }

    #[test]
    fn memory_layout_flags_filter_amd_device_coherent_and_keep_nv_rdma() {
        const GIB: u64 = 1 << 30;
        let mut props = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            ..Default::default()
        };
        props.memory_heaps[0] = vk::MemoryHeap { size: 16 * GIB, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        props.memory_heaps[1] = vk::MemoryHeap { size: 32 * GIB, flags: vk::MemoryHeapFlags::empty() };
        let raw_types = [
            // Protected first on discrete heap 0 -> must be skipped by Allocation::of.
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::PROTECTED),
            // AMD device-coherent / device-uncached -> unusable without deviceCoherentMemory feature.
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD),
            (1, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD),
            // NVIDIA RDMA capability flag does not disqualify ordinary buffers.
            (0, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::RDMA_CAPABLE_NV),
            (1, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED),
        ];
        props.memory_type_count = raw_types.len() as u32;
        for (i, (heap_index, property_flags)) in raw_types.into_iter().enumerate() {
            props.memory_types[i] = vk::MemoryType { property_flags, heap_index };
        }

        let layout = memory_layout(&props);
        assert!(!layout.types[0].usable);
        assert!(!layout.types[1].usable);
        assert!(!layout.types[2].usable);
        assert!(!layout.types[2].mappable(), "unusable host-visible type must not report mappable");
        assert!(layout.types[3].usable, "RDMA_CAPABLE_NV must remain usable");
        assert!(layout.types[4].usable && layout.types[4].mappable());

        let allocation = Allocation::of(&layout, false);
        assert_eq!(allocation.device_heaps, vec![0]);
        assert_eq!(allocation.host, vec![4]);
        assert_eq!(allocation.staging, Some(4));
    }

    #[test]
    fn protected_only_device_local_heap_yields_no_device_heaps() {
        const GIB: u64 = 1 << 30;
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 4 * GIB, device_local: true },
                MemoryHeap { bytes: 16 * GIB, device_local: false },
            ],
            types: vec![
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false, usable: false },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: true, usable: true },
            ],
        };
        assert!(!layout.heap_usable(0));
        assert!(layout.heap_usable(1));
        assert_eq!(layout.device_local_bytes(), 0);
        assert!(Allocation::of(&layout, false).device_heaps.is_empty());
        assert_eq!(Allocation::of(&layout, true).device_heaps, vec![1]);
    }

    #[test]
    fn stored_floor_probe_failure_reads_current_revision_and_ignores_missing_passing_or_corrupt() {
        use seismic_lang::device::{ProbeResult, Probes};
        use seismic_native_target::{ArtifactStore, MemoryStore, PROBES};
        use seismic_topology::{BackendName, Identity, PhysicalIdentity};

        let store = MemoryStore::default();
        let identity = Identity {
            physical: PhysicalIdentity::Uuid([0x42; 16]),
            backend: BackendName::Vulkan,
            driver: "vulkan driver 3 version 109060100".into(),
        };
        let identity_bytes = postcard::to_allocvec(&identity).unwrap();
        let key = seismic_native_target::probe_artifact_key::<Probed>(
            &identity_bytes,
            crate::probe::REVISION,
        );

        // Missing -> None.
        assert!(stored_floor_probe_failure(&store, &identity, "RADV RENOIR", "Mesa 26.2.4", Some(64)).is_none());

        // Corrupt bytes -> None (measurement job re-probes).
        store.put(PROBES, &key, b"not-valid-postcard");
        assert!(stored_floor_probe_failure(&store, &identity, "RADV RENOIR", "Mesa 26.2.4", Some(64)).is_none());

        // All passing -> None.
        let mut passing = Probed::default();
        for (name, _) in <Probed as Probes>::PROBES {
            passing.record(name, ProbeResult::Answer(1)).unwrap();
        }
        store.put(PROBES, &key, &postcard::to_allocvec(&passing).unwrap());
        assert!(stored_floor_probe_failure(&store, &identity, "RADV RENOIR", "Mesa 26.2.4", Some(64)).is_none());

        // Failed compute_numerics with diagnostic detail -> Some(reason).
        let mut failed = passing.clone();
        failed
            .record(
                "compute_numerics",
                ProbeResult::Unanswerable(
                    "gemv bfly row 0: got -1.1972498e4 (clst -1.1972498e4), expected -3.6859227e1 (32 mismatches)".into(),
                ),
            )
            .unwrap();
        store.put(PROBES, &key, &postcard::to_allocvec(&failed).unwrap());
        let reason = stored_floor_probe_failure(&store, &identity, "RADV RENOIR", "Mesa 26.2.4", Some(64))
            .expect("failed compute_numerics must disqualify device");
        assert!(reason.contains("compute_numerics"), "{reason}");
        assert!(reason.contains("64 lanes"), "{reason}");
        assert!(reason.contains("gemv bfly row 0"), "{reason}");
    }

    /// Regression for Issue #688: Qualcomm Adreno X2-90 (`QUALCOMM_PROPRIETARY`)
    /// reports 1024 raw invocations (so it still satisfies the Vulkan floor)
    /// while unconditionally capping effective `max_group_threads` to 512 —
    /// both on Wave64 (`32.0.172.2`, `maxComputeWorkgroupSubgroups = 16`) and
    /// Wave32 (`32.0.187.1`, `maxComputeWorkgroupSubgroups = 32`) — so neither
    /// defaults nor the tuner launch 1024-thread workgroups that exceed SP
    /// register residency.
    #[test]
    fn qualcomm_adreno_caps_effective_max_group_threads_to_512() {
        assert_eq!(
            effective_max_group_threads(vk::DriverId::QUALCOMM_PROPRIETARY, 1024),
            512
        );
        assert_eq!(
            effective_max_group_threads(vk::DriverId::QUALCOMM_PROPRIETARY, 256),
            256
        );
        // Non-Qualcomm drivers keep their reported invocation limit unchanged.
        for driver in [
            vk::DriverId::NVIDIA_PROPRIETARY,
            vk::DriverId::AMD_PROPRIETARY,
            vk::DriverId::MESA_RADV,
            vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        ] {
            assert_eq!(
                effective_max_group_threads(driver, 1024),
                1024,
                "{driver:?} must not be capped"
            );
        }

        for (width, min_sg, max_sg, expected_width) in [
            (SubgroupWidth::Fixed64, 64, 64, 64),
            (SubgroupWidth::Required32, 32, 64, 32),
        ] {
            let queried = Queried {
                device_type: DeviceType::Integrated,
                amd_compute_units: None,
                nv_shader_sm_count: None,
                subgroup_width: Some(width),
                min_subgroup_size: min_sg,
                max_subgroup_size: max_sg,
                max_compute_work_group_invocations: effective_max_group_threads(
                    vk::DriverId::QUALCOMM_PROPRIETARY,
                    1024,
                ),
                max_compute_shared_memory_size: 32768,
                max_compute_work_group_count: [65535; 3],
                shader_float16: false,
                shader_rounding_mode_rte_float16: false,
                shader_signed_zero_inf_nan_preserve_float16: false,
                shader_rounding_mode_rte_float32: true,
                cooperative_matrix: false,
                cooperative_matrix_f16_16x16x16: false,
                integer_dot_product_4x8_mixed_signedness_accelerated: false,
                shader_buffer_float32_atomic_add: false,
                shader_shared_int64_atomics: false,
                shader_denorm_preserve_float32: true,
                shader_fma: ShaderFma::default(),
                shader_subgroup_uniform_control_flow: true,
                shader_maximal_reconvergence: true,
            };
            let properties = seismic_lang::device::vulkan::describe(&queried, &Probed::default())
                .expect("Adreno X2-90 properties describe cleanly");
            assert_eq!(properties.max_group_threads.get(), 512);
            assert_eq!(properties.subgroup_width.get(), expected_width);
        }
    }
}
