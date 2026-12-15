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
use seismic_lang::device::{SubgroupContract, VulkanSubgroupCapabilities, VULKAN_MATRIX_PROBE_WIDTH};

/// Minimum group memory, invocations, grid and group extents and push
/// constants of the floor.
const FLOOR_SHARED_BYTES: u64 = seismic_lang::device::VULKAN_FLOOR_SHARED_BYTES;
const FLOOR_INVOCATIONS: u64 = 1024;
const FLOOR_GROUP_COUNT: u32 = 65_535;
const FLOOR_GROUP_SIZE: [u32; 3] = [1024, 1024, 64];
const FLOOR_PUSH_CONSTANT_BYTES: u32 = 128;
/// The configuration a source is formed in: what the generated prefix
/// exposes to sources and what the seal pass declares. It is the device's
/// properties as formation uses them; two devices with equal formation
/// targets form every source identically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormationTarget {
    /// Logical participant width. One means independent threads.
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
    /// by `DeadBranchElim` + `MergeReturn` whenever
    /// `merge_maximal_reconvergence_returns` or a called helper has an early
    /// return so `InlineExhaustive` can inline it without hitting its
    /// `PrettyPrint` warning path): set globally only on
    /// `vk::DriverId::MESA_RADV` (where Mesa 23.x's `nir_inline_functions` /
    /// `nir_opt_copy_prop_vars` exhibits exponential compile time and
    /// multi-gigabyte memory blowup on deeply nested SPIR-V call graphs).
    /// Must stay false globally on `vk::DriverId::AMD_PROPRIETARY` (Windows
    /// consumer Adrenalin `amdvlk64.dll` LLPC segfaults in
    /// `vkCreateComputePipelines` on general kernels run through
    /// `InlineExhaustive`, Issues #469/#473); individual shaders that require
    /// call inlining across barriers and LDS opt in via
    /// `#pragma seismic_inline_calls` (`formation::INLINE_CALLS_PRAGMA`).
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
        subgroup_lanes: VULKAN_MATRIX_PROBE_WIDTH,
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
        let matrix_hardware = properties.matrix.holds() && float16 && subgroup_lanes == VULKAN_MATRIX_PROBE_WIDTH;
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

    /// The f16 cooperative-matrix probe requires its tested width.
    pub fn consistent(&self) -> bool {
        self.subgroup_lanes.is_power_of_two()
            && (!self.matrix_hardware || (self.float16 && self.subgroup_lanes == VULKAN_MATRIX_PROBE_WIDTH))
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
        let other_lanes = if subgroup_lanes == VULKAN_MATRIX_PROBE_WIDTH {
            2 * VULKAN_MATRIX_PROBE_WIDTH
        } else {
            VULKAN_MATRIX_PROBE_WIDTH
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
    /// `VkPhysicalDeviceLimits::maxPushConstantsSize` in bytes.
    pub max_push_constants_size: u32,
    /// `VkPhysicalDeviceLimits::maxComputeWorkGroupInvocations`.
    pub max_group_invocations: u32,
    /// `VkPhysicalDeviceLimits::maxComputeSharedMemorySize` in bytes.
    pub max_shared_memory_bytes: u32,
}

/// The widths `OpFmaKHR` supports (`VK_KHR_shader_fma`); all false without
/// the extension. The query layer's answer: the `fma_32` property holds
/// whether fp32 is among them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ShaderFma {
    pub float16: bool,
    pub float32: bool,
    pub float64: bool,
}

/// Independence of floating-point execution-mode controls across bit widths
/// (`VkShaderFloatControlsIndependence`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VulkanFloatControlsIndependence {
    #[default]
    None,
    Bits32Only,
    All,
}

impl VulkanFloatControlsIndependence {
    pub const fn from_vk(raw: vk::ShaderFloatControlsIndependence) -> Self {
        match raw {
            vk::ShaderFloatControlsIndependence::TYPE_32_ONLY => Self::Bits32Only,
            vk::ShaderFloatControlsIndependence::ALL => Self::All,
            _ => Self::None,
        }
    }
}

/// Per-width float-control execution-mode properties queried from
/// `VkPhysicalDeviceVulkan12Properties` (`VkPhysicalDeviceFloatControlsProperties`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VulkanFloatWidthControls {
    pub denorm_preserve: bool,
    pub denorm_flush_to_zero: bool,
    pub signed_zero_inf_nan_preserve: bool,
    pub rounding_mode_rte: bool,
    pub rounding_mode_rtz: bool,
}

/// Full Vulkan 1.2 / `VK_KHR_shader_float_controls` per-width and joint
/// cross-width independence capability witnesses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VulkanFloatControlCapabilities {
    pub f16: VulkanFloatWidthControls,
    pub f32: VulkanFloatWidthControls,
    pub f64: VulkanFloatWidthControls,
    pub denorm_behavior_independence: VulkanFloatControlsIndependence,
    pub rounding_mode_independence: VulkanFloatControlsIndependence,
}

impl VulkanFloatControlCapabilities {
    pub fn from_v12_properties(v12: &vk::PhysicalDeviceVulkan12Properties<'_>) -> Self {
        let on = |value: vk::Bool32| value == vk::TRUE;
        Self {
            f16: VulkanFloatWidthControls {
                denorm_preserve: on(v12.shader_denorm_preserve_float16),
                denorm_flush_to_zero: on(v12.shader_denorm_flush_to_zero_float16),
                signed_zero_inf_nan_preserve: on(v12.shader_signed_zero_inf_nan_preserve_float16),
                rounding_mode_rte: on(v12.shader_rounding_mode_rte_float16),
                rounding_mode_rtz: on(v12.shader_rounding_mode_rtz_float16),
            },
            f32: VulkanFloatWidthControls {
                denorm_preserve: on(v12.shader_denorm_preserve_float32),
                denorm_flush_to_zero: on(v12.shader_denorm_flush_to_zero_float32),
                signed_zero_inf_nan_preserve: on(v12.shader_signed_zero_inf_nan_preserve_float32),
                rounding_mode_rte: on(v12.shader_rounding_mode_rte_float32),
                rounding_mode_rtz: on(v12.shader_rounding_mode_rtz_float32),
            },
            f64: VulkanFloatWidthControls {
                denorm_preserve: on(v12.shader_denorm_preserve_float64),
                denorm_flush_to_zero: on(v12.shader_denorm_flush_to_zero_float64),
                signed_zero_inf_nan_preserve: on(v12.shader_signed_zero_inf_nan_preserve_float64),
                rounding_mode_rte: on(v12.shader_rounding_mode_rte_float64),
                rounding_mode_rtz: on(v12.shader_rounding_mode_rtz_float64),
            },
            denorm_behavior_independence: VulkanFloatControlsIndependence::from_vk(
                v12.denorm_behavior_independence,
            ),
            rounding_mode_independence: VulkanFloatControlsIndependence::from_vk(
                v12.rounding_mode_independence,
            ),
        }
    }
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
    U8,
    S32,
    U32,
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
    /// A property of this exact integer operation, including the dimensions.
    pub saturating_accumulation: bool,
}

impl CoopMatTuple {
    /// The single operation exercised by both attention probes. Neither an
    /// alternate accumulator nor a saturating operation is interchangeable.
    pub const F16_PROBE: Self = Self {
        m: 16,
        n: 16,
        k: 16,
        a: CoopMatComponent::F16,
        b: CoopMatComponent::F16,
        acc: CoopMatComponent::F32,
        saturating_accumulation: false,
    };
}

/// Per-tuple `VK_KHR_shader_integer_dot_product` hardware acceleration flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanIntegerDotCapabilities {
    pub supported: bool,
    pub packed_4x8_signed_accelerated: bool,
    pub packed_4x8_unsigned_accelerated: bool,
    pub packed_4x8_mixed_signedness_accelerated: bool,
    pub packed_4x8_signed_acc_sat_accelerated: bool,
    pub packed_4x8_unsigned_acc_sat_accelerated: bool,
    pub packed_4x8_mixed_acc_sat_accelerated: bool,
    pub unpacked_4x8_signed_accelerated: bool,
    pub unpacked_4x8_unsigned_accelerated: bool,
    pub unpacked_4x8_mixed_signedness_accelerated: bool,
}

/// Native Vulkan 16-bit / 8-bit storage, workgroup memory, BDA, and descriptor
/// addressing capability witnesses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanStorageCapabilities {
    pub shader_int16: bool,
    pub shader_int8: bool,
    pub shader_int64: bool,
    pub shader_float16: bool,
    pub shader_buffer_int64_atomics: bool,
    pub shader_shared_int64_atomics: bool,
    pub storage_buffer_16bit_access: bool,
    pub uniform_and_storage_buffer_16bit_access: bool,
    pub storage_push_constant_16: bool,
    pub storage_buffer_8bit_access: bool,
    pub workgroup_explicit_layout: bool,
    pub workgroup_explicit_layout_8bit: bool,
    pub workgroup_explicit_layout_16bit: bool,
    pub workgroup_explicit_layout_scalar: bool,
    pub buffer_device_address: bool,
    pub vulkan_memory_model_device_scope: bool,
    pub max_storage_buffer_range: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub max_per_stage_descriptor_storage_buffers: u32,
}

impl VulkanStorageCapabilities {
    /// Path A (non-Block `Workgroup` `u16` array): legal iff `shaderInt16`.
    pub const fn supports_native_workgroup_u16(&self) -> bool {
        self.shader_int16
    }

    /// Path A (non-Block `Workgroup` `f16` array): legal iff `shaderFloat16`.
    pub const fn supports_native_workgroup_f16(&self) -> bool {
        self.shader_float16
    }

    /// Path B (explicit-layout aliased `Block` `Workgroup` 16-bit view).
    pub const fn supports_explicit_workgroup_16bit(&self) -> bool {
        self.workgroup_explicit_layout
            && self.workgroup_explicit_layout_16bit
            && (self.shader_int16 || self.shader_float16)
    }

    /// Legal `PhysicalStorageBuffer64` / BDA addressing (`bufferDeviceAddress && shaderInt64`).
    pub const fn supports_bda(&self) -> bool {
        self.buffer_device_address && self.shader_int64
    }

    /// Legal 64-bit storage-buffer atomics (`shaderBufferInt64Atomics && shaderInt64`).
    pub const fn supports_buffer_int64_atomics(&self) -> bool {
        self.shader_buffer_int64_atomics && self.shader_int64
    }

    /// Legal 64-bit workgroup/shared-memory atomics (`shaderSharedInt64Atomics && shaderInt64`).
    pub const fn supports_shared_int64_atomics(&self) -> bool {
        self.shader_shared_int64_atomics && self.shader_int64
    }

    /// True when the device must fall back to 32-bit descriptor-indexed `StorageBuffer`.
    pub const fn requires_descriptor_only_fallback(&self) -> bool {
        !self.supports_bda()
    }
}

/// Optional Vulkan 1.3 core features queried above the locked Vulkan 1.2
/// semantic floor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vulkan13Capabilities {
    pub synchronization2: bool,
    pub maintenance4: bool,
    pub pipeline_creation_cache_control: bool,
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
    /// Per-tuple `VK_KHR_shader_integer_dot_product` hardware acceleration witnesses.
    pub integer_dot: VulkanIntegerDotCapabilities,
    /// Native 16-bit/8-bit storage, workgroup layout, BDA, and descriptor limits.
    pub storage: VulkanStorageCapabilities,
    /// Full Vulkan 1.2 / `VK_KHR_shader_float_controls` per-width and cross-width
    /// independence capability witnesses.
    pub float_controls: VulkanFloatControlCapabilities,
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
        let kinds = crate::topology::layout_kinds(layout);
        let is_secondary_bar =
            |heap: usize| seismic_topology::is_secondary_window_heap(&kinds, heap);
        let mut host = types()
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
                .filter(|&heap| !is_secondary_bar(heap as usize) && types().any(|(_, kind)| kind.heap == heap))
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
            self.subgroups().identity(),
            self.formation(properties).identity(),
            if properties.fma_32.holds() { "khr" } else { "glsl" }
        )
    }

    /// The raw compute-stage facts shared by discovery and formation.
    pub fn subgroups(&self) -> &VulkanSubgroupCapabilities {
        &self.queried.subgroups
    }

    /// The `VK_KHR_shader_bfloat16` feature bits reported by the device (and
    /// enabled when opened).
    pub fn shader_bfloat16(&self) -> ShaderBfloat16 {
        self.queried.shader_bfloat16
    }

    /// Cooperative-matrix tuples reported by this device.
    pub fn cooperative_matrix_tuples(&self) -> &[CoopMatTuple] {
        &self.queried.cooperative_matrix_tuples
    }

    /// Probes run on a device opened without probe results.
    pub(crate) fn can_probe_cooperative_matrix(&self) -> bool {
        self.queried.can_probe_cooperative_matrix()
    }

    /// The widths enabled at open. The extension requires fp32 for our
    /// kernels, and the logical device never enables shaderFloat64.
    pub fn shader_fma(&self) -> ShaderFma {
        let fma = self.queried.shader_fma;
        ShaderFma {
            float16: fma.float32 && fma.float16 && self.storage.shader_float16,
            float32: fma.float32,
            float64: false,
        }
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
        let workarounds = self.errata();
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
    amd_compute_units: Option<u64>,
    nv_shader_sm_count: Option<u64>,
    subgroups: VulkanSubgroupCapabilities,
    max_compute_work_group_invocations: u32,
    max_compute_shared_memory_size: u32,
    max_compute_work_group_count: [u32; 3],
    shader_float16: bool,
    shader_rounding_mode_rte_float16: bool,
    shader_signed_zero_inf_nan_preserve_float16: bool,
    shader_rounding_mode_rte_float32: bool,
    cooperative_matrix_tuples: Vec<CoopMatTuple>,
    shader_bfloat16: ShaderBfloat16,
    integer_dot_product_4x8_mixed_signedness_accelerated: bool,
    shader_buffer_float32_atomic_add: bool,
    shader_shared_int64_atomics: bool,
    shader_denorm_preserve_float32: bool,
    shader_fma: ShaderFma,
}

impl Queried {
    fn can_probe_cooperative_matrix(&self) -> bool {
        self.subgroups.contract().can_require_full_subgroups(VULKAN_MATRIX_PROBE_WIDTH, VULKAN_MATRIX_PROBE_WIDTH)
            && self.cooperative_matrix_tuples.contains(&CoopMatTuple::F16_PROBE)
    }
}

impl seismic_lang::device::vulkan::Queries for Queried {
    fn amd_compute_units(&self) -> Option<u64> {
        self.amd_compute_units
    }
    fn nv_shader_sm_count(&self) -> Option<u64> {
        self.nv_shader_sm_count
    }
    fn fallback_units(&self) -> Option<u64> {
        // Only an explicit offline preset can provide a substitute count.
        // An opened device without a core-count query has aggregate evidence.
        None
    }
    fn subgroups(&self) -> Option<VulkanSubgroupCapabilities> {
        Some(self.subgroups)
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
        Some(!self.cooperative_matrix_tuples.is_empty())
    }
    fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> {
        Some(self.can_probe_cooperative_matrix())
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

/// Whether a Vulkan `apiVersion` meets the Vulkan 1.2 semantic floor required
/// before chaining `VkPhysicalDeviceVulkan11*` / `12*` structs onto `pNext`.
fn supports_vulkan_1_2(api_version: u32) -> bool {
    let major = vk::api_version_major(api_version);
    let minor = vk::api_version_minor(api_version);
    major > 1 || (major == 1 && minor >= 2)
}

/// Outcome of describing one physical device.
pub(crate) enum Described {
    /// A Vulkan 1.2+ physical device whose full properties and features were queried.
    Device(Description),
    /// A pre-Vulkan 1.2 physical device skipped after the Vulkan 1.0 base
    /// property query so 1.1/1.2/1.3 `pNext` structs are never passed to it.
    UnsupportedVersion { name: String, api_version: u32 },
}

/// Describe one physical device.
pub(crate) fn describe(
    instance: &Arc<Instance>,
    physical: vk::PhysicalDevice,
) -> Result<Described, LoaderError> {
    let raw = instance.raw();
    // Query Vulkan 1.0 core properties first: valid on every Vulkan device and
    // lets us reject pre-1.2 drivers before touching `vkGetPhysicalDeviceProperties2`
    // or chaining Vulkan 1.1/1.2 `pNext` structs (which violates Vulkan valid
    // usage on pre-1.2 devices).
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
    if !supports_vulkan_1_2(base.api_version) {
        tracing::debug!(
            name = %name,
            api_version = format_args!("{api_major}.{api_minor}.{api_patch}"),
            "skipping pre-Vulkan 1.2 physical device before querying 1.1/1.2 properties"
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

    let mut base_props = vk::PhysicalDeviceProperties2::default();
    unsafe { raw.get_physical_device_properties2(physical, &mut base_props) };
    let is_vulkan_1_3 = vk::api_version_major(base_props.properties.api_version) > 1
        || vk::api_version_minor(base_props.properties.api_version) >= 3;

    let mut v11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut v12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut v13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut sg_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut pci_bus_info = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut amd_cores = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
    let mut nv_sm = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let has_sg_ctrl_ext = !is_vulkan_1_3 && has(ash::ext::subgroup_size_control::NAME);
    let has_pci_bus_info = has(ash::ext::pci_bus_info::NAME);
    let has_amd_cores = has(AMD_SHADER_CORE_PROPERTIES_EXTENSION);
    let has_nv_sm = has(NV_SHADER_SM_BUILTINS_EXTENSION);
    let mut properties = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut v11)
        .push_next(&mut v12);
    if is_vulkan_1_3 {
        properties = properties.push_next(&mut v13);
    } else if has_sg_ctrl_ext {
        properties = properties.push_next(&mut sg_ctrl_props);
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

    let mut explicit = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
    let mut atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
    let mut cooperative = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut shader_fma = ShaderFmaFeatures::default();
    let mut shader_bfloat16 = ShaderBfloat16Features::default();
    let mut uniform_control_flow = vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
    let mut maximal_reconvergence = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut executables = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
    let mut memory_priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut sg_ctrl_features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f11)
        .push_next(&mut f12);
    if is_vulkan_1_3 {
        features = features.push_next(&mut f13);
    } else if has_sg_ctrl_ext {
        features = features.push_next(&mut sg_ctrl_features);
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
    };
    let subgroup_size_control = (is_vulkan_1_3 && on(f13.subgroup_size_control))
        || (has_sg_ctrl_ext && on(sg_ctrl_features.subgroup_size_control));
    let compute_full_subgroups = (is_vulkan_1_3 && on(f13.compute_full_subgroups))
        || (has_sg_ctrl_ext && on(sg_ctrl_features.compute_full_subgroups));
    let (sg_min_raw, sg_max_raw, sg_max_wg_subgroups, sg_req_stages) = if is_vulkan_1_3 {
        (
            v13.min_subgroup_size,
            v13.max_subgroup_size,
            v13.max_compute_workgroup_subgroups,
            v13.required_subgroup_size_stages,
        )
    } else if has_sg_ctrl_ext {
        (
            sg_ctrl_props.min_subgroup_size,
            sg_ctrl_props.max_subgroup_size,
            sg_ctrl_props.max_compute_workgroup_subgroups,
            sg_ctrl_props.required_subgroup_size_stages,
        )
    } else {
        (0, 0, 0, vk::ShaderStageFlags::empty())
    };
    let required_subgroup_size_in_compute =
        subgroup_size_control && sg_req_stages.contains(vk::ShaderStageFlags::COMPUTE);
    // Stage permission to pin a width is independent from the range of
    // widths which can actually execute. Without size-control properties
    // the Vulkan 1.2 device reports a single width.
    let (min_subgroup_size, max_subgroup_size) = if is_vulkan_1_3 || has_sg_ctrl_ext {
        (sg_min_raw, sg_max_raw)
    } else {
        (v11.subgroup_size, v11.subgroup_size)
    };
    let subgroup_ops = v11.subgroup_supported_operations;
    let subgroup_caps = VulkanSubgroupCapabilities {
        default_subgroup_size: v11.subgroup_size,
        min_subgroup_size,
        max_subgroup_size,
        max_compute_workgroup_subgroups: sg_max_wg_subgroups,
        subgroup_size_control,
        required_subgroup_size_in_compute,
        compute_full_subgroups,
        basic: subgroup_ops.contains(vk::SubgroupFeatureFlags::BASIC),
        vote: subgroup_ops.contains(vk::SubgroupFeatureFlags::VOTE),
        ballot: subgroup_ops.contains(vk::SubgroupFeatureFlags::BALLOT),
        shuffle: subgroup_ops.contains(vk::SubgroupFeatureFlags::SHUFFLE),
        arithmetic: subgroup_ops.contains(vk::SubgroupFeatureFlags::ARITHMETIC),
        quad: subgroup_ops.contains(vk::SubgroupFeatureFlags::QUAD),
        uniform_control_flow: on(uniform_control_flow.shader_subgroup_uniform_control_flow),
        maximal_reconvergence: on(maximal_reconvergence.shader_maximal_reconvergence),
    };
    let integer_dot_caps = VulkanIntegerDotCapabilities {
        supported: is_vulkan_1_3 && on(f13.shader_integer_dot_product),
        packed_4x8_signed_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product4x8_bit_packed_signed_accelerated),
        packed_4x8_unsigned_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product4x8_bit_packed_unsigned_accelerated),
        packed_4x8_mixed_signedness_accelerated: is_vulkan_1_3 && mixed_dot,
        packed_4x8_signed_acc_sat_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product_accumulating_saturating4x8_bit_packed_signed_accelerated),
        packed_4x8_unsigned_acc_sat_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product_accumulating_saturating4x8_bit_packed_unsigned_accelerated),
        packed_4x8_mixed_acc_sat_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product_accumulating_saturating4x8_bit_packed_mixed_signedness_accelerated),
        unpacked_4x8_signed_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product8_bit_signed_accelerated),
        unpacked_4x8_unsigned_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product8_bit_unsigned_accelerated),
        unpacked_4x8_mixed_signedness_accelerated: is_vulkan_1_3
            && on(v13.integer_dot_product8_bit_mixed_signedness_accelerated),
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
    let mut queried = Queried {
        amd_compute_units,
        nv_shader_sm_count,
        subgroups: subgroup_caps,
        max_compute_work_group_invocations: base.limits.max_compute_work_group_invocations,
        max_compute_shared_memory_size: base.limits.max_compute_shared_memory_size,
        max_compute_work_group_count: base.limits.max_compute_work_group_count,
        shader_float16: on(f12.shader_float16),
        shader_rounding_mode_rte_float16: on(v12.shader_rounding_mode_rte_float16),
        shader_signed_zero_inf_nan_preserve_float16: on(v12.shader_signed_zero_inf_nan_preserve_float16),
        shader_rounding_mode_rte_float32: on(v12.shader_rounding_mode_rte_float32),
        cooperative_matrix_tuples: Vec::new(),
        shader_bfloat16: ShaderBfloat16::default(),
        integer_dot_product_4x8_mixed_signedness_accelerated: mixed_dot,
        shader_buffer_float32_atomic_add: on(atomic_float.shader_buffer_float32_atomic_add),
        shader_shared_int64_atomics: on(f12.shader_shared_int64_atomics),
        shader_denorm_preserve_float32: on(v12.shader_denorm_preserve_float32),
        shader_fma: ShaderFma {
            float16: on(shader_fma.float16),
            float32: on(shader_fma.float32),
            float64: on(shader_fma.float64),
        },
    };
    // Resolve the language's arithmetic requirements before selecting optional
    // operations. Neither the floor nor float16 depends on matrix probes.
    let queries_answer = seismic_lang::device::vulkan::describe(&queried, &Probed::default());
    let storage_caps = VulkanStorageCapabilities {
        shader_int16: on(core.shader_int16),
        shader_int8: on(f12.shader_int8),
        shader_int64: on(core.shader_int64),
        shader_float16: queries_answer.as_ref().is_ok_and(|p| p.float16.holds()),
        shader_buffer_int64_atomics: on(f12.shader_buffer_int64_atomics),
        shader_shared_int64_atomics: on(f12.shader_shared_int64_atomics),
        storage_buffer_16bit_access: on(f11.storage_buffer16_bit_access),
        uniform_and_storage_buffer_16bit_access: on(f11.uniform_and_storage_buffer16_bit_access),
        storage_push_constant_16: on(f11.storage_push_constant16),
        storage_buffer_8bit_access: on(f12.storage_buffer8_bit_access),
        workgroup_explicit_layout: on(explicit.workgroup_memory_explicit_layout),
        workgroup_explicit_layout_8bit: on(explicit.workgroup_memory_explicit_layout8_bit_access),
        workgroup_explicit_layout_16bit: on(explicit.workgroup_memory_explicit_layout16_bit_access),
        workgroup_explicit_layout_scalar: on(explicit.workgroup_memory_explicit_layout_scalar_block_layout),
        buffer_device_address: on(f12.buffer_device_address),
        vulkan_memory_model_device_scope: on(f12.vulkan_memory_model_device_scope),
        max_storage_buffer_range: u64::from(base.limits.max_storage_buffer_range),
        min_storage_buffer_offset_alignment: base.limits.min_storage_buffer_offset_alignment,
        max_per_stage_descriptor_storage_buffers: base.limits.max_per_stage_descriptor_storage_buffers,
    };
    let bf16_type = on(shader_bfloat16.shader_bfloat16_type);
    let bf16_matrix = bf16_type && on(shader_bfloat16.shader_bfloat16_cooperative_matrix);
    // Compute queues support the cooperative-matrix compute stage by definition.
    // Select the extension from usable operations before either probe is run.
    if can_open_coop_mat(
        on(cooperative.cooperative_matrix),
        &errata,
        &subgroup_caps.contract(),
    ) {
        queried.cooperative_matrix_tuples =
            query_coop_mat_tuples(instance, physical, storage_caps.shader_float16, bf16_matrix);
    }
    queried.shader_bfloat16 = ShaderBfloat16 {
        bfloat16_type: bf16_type,
        dot_product: bf16_type && on(shader_bfloat16.shader_bfloat16_dot_product),
        cooperative_matrix: bf16_matrix && !queried.cooperative_matrix_tuples.is_empty(),
    };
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
            max_allocation_bytes: if is_vulkan_1_3 && v13.max_buffer_size > 0 {
                v11.max_memory_allocation_size.min(v13.max_buffer_size)
            } else {
                v11.max_memory_allocation_size
            },
            max_memory_allocations: limits.max_memory_allocation_count.into(),
            timestamp_period: f64::from(limits.timestamp_period),
            timestamp_valid_bits: queue_family
                .map_or(0, |family| families[family].timestamp_valid_bits),
            max_push_constants_size: limits.max_push_constants_size,
            max_group_invocations: limits.max_compute_work_group_invocations,
            max_shared_memory_bytes: limits.max_compute_shared_memory_size,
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
        integer_dot: integer_dot_caps,
        storage: storage_caps,
        float_controls: VulkanFloatControlCapabilities::from_v12_properties(&v12),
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
        ("valid compute subgroup bounds", subgroup_caps.contract().width_bounds().is_some()),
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
    tracing::debug!(
        name = %info.name,
        extensions = extensions.len(),
        floor_ok = floor.is_ok(),
        floor_err = floor.as_ref().err().map(String::as_str),
        "described Vulkan physical device"
    );
    Ok(Described::Device(Description {
        handle: DeviceHandle { instance: instance.clone(), physical },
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
        family.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            && family.timestamp_valid_bits > 0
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

fn can_open_coop_mat(
    feature: bool,
    errata: &crate::errata::VulkanWorkarounds,
    subgroup: &SubgroupContract,
) -> bool {
    feature && !errata.disable_cooperative_matrix_path() && subgroup.full_widths().next().is_some()
}

fn map_coop_mat_component(
    ty: vk::ComponentTypeKHR,
    float16: bool,
    bf16_matrix: bool,
) -> Option<CoopMatComponent> {
    if ty == vk::ComponentTypeKHR::FLOAT16 {
        float16.then_some(CoopMatComponent::F16)
    } else if ty == COMPONENT_TYPE_BFLOAT16_KHR {
        bf16_matrix.then_some(CoopMatComponent::BF16)
    } else if ty == vk::ComponentTypeKHR::FLOAT32 {
        Some(CoopMatComponent::F32)
    } else if ty == vk::ComponentTypeKHR::SINT8 {
        Some(CoopMatComponent::S8)
    } else if ty == vk::ComponentTypeKHR::UINT8 {
        Some(CoopMatComponent::U8)
    } else if ty == vk::ComponentTypeKHR::SINT32 {
        Some(CoopMatComponent::S32)
    } else if ty == vk::ComponentTypeKHR::UINT32 {
        Some(CoopMatComponent::U32)
    } else {
        None
    }
}

/// Keep exact subgroup operations, including narrow accumulators and both
/// integer saturation modes. The device floor already requires shaderInt8,
/// 8/16-bit storage and workgroup access, BDA and the Vulkan memory model.
fn filter_coop_mat_tuples(
    shapes: &[vk::CooperativeMatrixPropertiesKHR<'_>],
    float16: bool,
    bf16_matrix: bool,
) -> Vec<CoopMatTuple> {
    let component = |ty| map_coop_mat_component(ty, float16, bf16_matrix);
    let mut out = Vec::new();
    for shape in shapes {
        if shape.scope != vk::ScopeKHR::SUBGROUP
            || shape.c_type != shape.result_type
            || [shape.m_size, shape.n_size, shape.k_size].contains(&0)
        {
            continue;
        }
        let (Some(a), Some(b), Some(acc)) = (
            component(shape.a_type),
            component(shape.b_type),
            component(shape.c_type),
        ) else {
            continue;
        };
        let saturating_accumulation = shape.saturating_accumulation == vk::TRUE;
        if saturating_accumulation && [a, b, acc].iter().any(|t| {
            matches!(t, CoopMatComponent::F16 | CoopMatComponent::BF16 | CoopMatComponent::F32)
        }) {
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

fn query_coop_mat_tuples(
    instance: &Instance,
    physical: vk::PhysicalDevice,
    float16: bool,
    bf16_matrix: bool,
) -> Vec<CoopMatTuple> {
    let loader = ash::khr::cooperative_matrix::Instance::new(instance.entry(), instance.raw());
    match crate::instance::enumerate_bounded::<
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
        Ok(shapes) => filter_coop_mat_tuples(&shapes, float16, bf16_matrix),
        Err(error) => {
            tracing::warn!(
                %error,
                "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR failed; treating cooperative matrix as unavailable"
            );
            Vec::new()
        }
    }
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
    fn windows_3heap_igpu_excludes_secondary_bar_window_from_device_heaps_and_host() {
        let layout = MemoryLayout {
            heaps: vec![
                MemoryHeap { bytes: 12_637_700_096, device_local: true },
                MemoryHeap { bytes: 6_318_850_048, device_local: false },
                MemoryHeap { bytes: 268_435_456, device_local: true },
            ],
            types: vec![
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: false },
                MemoryType { heap: 2, device_local: true, host_visible: true, host_coherent: true, host_cached: false },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: true },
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
                MemoryType { heap: 0, device_local: true, host_visible: false, host_coherent: false, host_cached: false },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: false },
                MemoryType { heap: 2, device_local: true, host_visible: true, host_coherent: true, host_cached: false },
                MemoryType { heap: 1, device_local: false, host_visible: true, host_coherent: true, host_cached: true },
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
            select_queue_families(&[families[1], families[0]], true),
            (Some(1), false, Some(0)),
            "a compute-only family enumerated first must not defeat RADV queue selection"
        );
        assert_eq!(
            select_queue_families(&families[1..], true),
            (Some(0), true, Some(0)),
            "compute-only remains usable when no universal family exists"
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

        let int_only = filter_coop_mat_tuples(&shapes, false, false);
        assert_eq!(int_only.len(), 1);
        assert_eq!(int_only[0].a, CoopMatComponent::S8);
        let invalid = [
            shapes[0].m_size(0),
            shapes[0].result_type(vk::ComponentTypeKHR::FLOAT16),
            shapes[0].scope(vk::ScopeKHR::WORKGROUP),
        ];
        assert!(filter_coop_mat_tuples(&invalid, true, true).is_empty());
        let without_bf16 = filter_coop_mat_tuples(&shapes, true, false);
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

        let with_bf16 = filter_coop_mat_tuples(&shapes, true, true);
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
    fn coop_mat_probe_selects_only_wide_f16_in_radv_order() {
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

        let tuples = filter_coop_mat_tuples(&radv_shapes, true, true);
        assert_eq!(tuples.len(), 5);
        assert_eq!(tuples[0].acc, CoopMatComponent::F16);
        assert_eq!(tuples[1], CoopMatTuple::F16_PROBE);
        assert_eq!(tuples[2].acc, CoopMatComponent::BF16);
        assert_eq!(tuples[3].acc, CoopMatComponent::F32);
        assert_eq!(tuples[4].acc, CoopMatComponent::S32);
        assert_eq!(tuples.iter().filter(|&&t| t == CoopMatTuple::F16_PROBE).count(), 1);
    }

    #[test]
    fn filter_coop_mat_tuples_handles_saturating_accumulation_soundly() {
        // A non-saturating variant must never erase a different saturating operation.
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
        let tuples = filter_coop_mat_tuples(&mixed_shapes, true, true);
        assert_eq!(tuples.len(), 2);
        assert_eq!(tuples[0].k, 32);
        assert!(tuples[0].saturating_accumulation);
        assert_eq!(tuples[1].k, 16);
        assert!(!tuples[1].saturating_accumulation);
        let same_shape = [mixed_shapes[1], mixed_shapes[2].k_size(32), mixed_shapes[1]];
        assert_eq!(filter_coop_mat_tuples(&same_shape, true, true).len(), 2);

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
            filter_coop_mat_tuples(&radv_sat_shapes, true, true),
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

    #[test]
    fn rdna2_without_matrix_path_keeps_properties_and_formation_matrix_in_sync() {
        use seismic_lang::device::Probes;
        let workarounds = crate::errata::detect(&crate::errata::DriverInfo {
            driver_id: vk::DriverId::AMD_PROPRIETARY,
            driver_version: 1,
            vendor_id: 0x1002,
            mixed_dot: false,
        });
        let has_matrix_path = !workarounds.disable_cooperative_matrix_path();
        assert!(!has_matrix_path, "AMD RDNA2 (no mixed_dot) disables the cooperative-matrix path");
        // Even if the driver advertises VK_KHR_cooperative_matrix (Windows
        // amdvlk on RDNA2), gating at the query layer keeps device.matrix and
        // FormationTarget.matrix identically false.
        let usable = can_open_coop_mat(true, &workarounds, &SubgroupContract::GuaranteedFixed(VULKAN_MATRIX_PROBE_WIDTH));
        assert!(!usable);
        let queried = Queried {
            amd_compute_units: Some(72),
            nv_shader_sm_count: None,
            subgroups: VulkanSubgroupCapabilities {
                default_subgroup_size: 32,
                min_subgroup_size: 32,
                max_subgroup_size: 64,
                subgroup_size_control: true,
                required_subgroup_size_in_compute: true,
                compute_full_subgroups: true,
                uniform_control_flow: true,
                maximal_reconvergence: true,
                ..Default::default()
            },
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65536,
            max_compute_work_group_count: [65535; 3],
            shader_float16: true,
            shader_rounding_mode_rte_float16: true,
            shader_signed_zero_inf_nan_preserve_float16: true,
            shader_rounding_mode_rte_float32: true,
            cooperative_matrix_tuples: usable.then_some(CoopMatTuple::F16_PROBE).into_iter().collect(),
            shader_bfloat16: ShaderBfloat16::default(),
            integer_dot_product_4x8_mixed_signedness_accelerated: false,
            shader_buffer_float32_atomic_add: true,
            shader_shared_int64_atomics: true,
            shader_denorm_preserve_float32: true,
            shader_fma: ShaderFma::default(),
        };
        let mut probed = Probed::default();
        probed.record("cooperative_matrix_f16", seismic_lang::device::ProbeResult::Answer(1)).unwrap();
        let properties = seismic_lang::device::vulkan::describe(&queried, &probed).unwrap();
        let target = FormationTarget::of(&properties, has_matrix_path, false, true);
        assert!(!properties.matrix.holds());
        assert!(!target.matrix);
        assert_eq!(properties.matrix.holds(), target.matrix);
    }

    #[test]
    fn supports_vulkan_1_2_rejects_pre_1_2_versions() {
        assert!(!supports_vulkan_1_2(0));
        assert!(!supports_vulkan_1_2(vk::make_api_version(0, 1, 0, 0)));
        assert!(!supports_vulkan_1_2(vk::make_api_version(0, 1, 1, 130)));
        assert!(supports_vulkan_1_2(vk::make_api_version(0, 1, 2, 0)));
        assert!(supports_vulkan_1_2(vk::make_api_version(0, 1, 3, 0)));
        assert!(supports_vulkan_1_2(vk::make_api_version(0, 1, 4, 0)));
        assert!(supports_vulkan_1_2(vk::make_api_version(0, 2, 0, 0)));
    }

    fn matrix_device_queries() -> Queried {
        Queried {
            amd_compute_units: Some(96),
            nv_shader_sm_count: None,
            subgroups: VulkanSubgroupCapabilities {
                default_subgroup_size: 32,
                min_subgroup_size: 32,
                max_subgroup_size: 64,
                subgroup_size_control: true,
                required_subgroup_size_in_compute: true,
                compute_full_subgroups: true,
                uniform_control_flow: true,
                maximal_reconvergence: true,
                ..Default::default()
            },
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: 65536,
            max_compute_work_group_count: [65535; 3],
            shader_float16: true,
            shader_rounding_mode_rte_float16: true,
            shader_signed_zero_inf_nan_preserve_float16: true,
            shader_rounding_mode_rte_float32: true,
            cooperative_matrix_tuples: vec![CoopMatTuple::F16_PROBE],
            shader_bfloat16: ShaderBfloat16::default(),
            integer_dot_product_4x8_mixed_signedness_accelerated: true,
            shader_buffer_float32_atomic_add: true,
            shader_shared_int64_atomics: true,
            shader_denorm_preserve_float32: true,
            shader_fma: ShaderFma::default(),
        }
    }

    #[test]
    fn subgroup_varying_compute_stage_keeps_bounds_without_claiming_a_width() {
        let mut queried = matrix_device_queries();
        queried.subgroups.required_subgroup_size_in_compute = false;
        let properties = seismic_lang::device::vulkan::describe(&queried, &Probed::default()).unwrap();
        let contract = properties.subgroup_width.contract();
        assert_eq!(contract.width_bounds(), Some([32, 64]));
        assert_eq!(contract.preferred_fixed_width(), None);
        assert_eq!(properties.subgroup_width.get(), 1);
        assert!(!queried.can_probe_cooperative_matrix());
        let target = FormationTarget::of(&properties, true, false, false);
        assert!(target.consistent());
        assert!(!target.matrix);
    }

    #[test]
    fn coop_mat_opens_before_probe_and_requires_the_tested_operation_and_width() {
        use seismic_lang::device::{vulkan, ProbeResult, Probes};
        let errata = crate::errata::detect(&crate::errata::DriverInfo {
            driver_id: vk::DriverId::MESA_RADV,
            driver_version: 1,
            vendor_id: 0x1002,
            mixed_dot: true,
        });
        let mut queried = matrix_device_queries();
        let contract = queried.subgroups.contract();
        assert!(can_open_coop_mat(true, &errata, &contract));
        assert!(!can_open_coop_mat(false, &errata, &contract));
        assert!(!can_open_coop_mat(true, &errata, &SubgroupContract::NoSubgroup));
        let no_full = VulkanSubgroupCapabilities { compute_full_subgroups: false, ..queried.subgroups };
        assert!(!can_open_coop_mat(true, &errata, &no_full.contract()));
        let mut probed = Probed::default();
        assert!(queried.can_probe_cooperative_matrix());
        assert!(!vulkan::describe(&queried, &probed).unwrap().matrix.holds());
        probed.record("cooperative_matrix_f16", ProbeResult::Answer(1)).unwrap();
        assert!(vulkan::describe(&queried, &probed).unwrap().matrix.holds());

        queried.subgroups.min_subgroup_size = 64;
        queried.subgroups.default_subgroup_size = 64;
        assert!(!queried.can_probe_cooperative_matrix());
        assert!(!vulkan::describe(&queried, &probed).unwrap().matrix.holds());
        queried.subgroups.min_subgroup_size = 32;
        queried.subgroups.max_subgroup_size = 32;
        queried.subgroups.default_subgroup_size = 32;
        queried.cooperative_matrix_tuples[0].acc = CoopMatComponent::F16;
        assert!(!queried.can_probe_cooperative_matrix());
        assert!(!vulkan::describe(&queried, &probed).unwrap().matrix.holds());
    }

    #[test]
    fn absent_vendor_counts_preserve_a_whole_device_domain() {
        let mut queried = matrix_device_queries();
        queried.amd_compute_units = None;
        queried.nv_shader_sm_count = None;
        let describe = |q: &Queried| seismic_lang::device::vulkan::describe(q, &Probed::default()).unwrap();
        let aggregate = describe(&queried);
        assert_eq!(aggregate.units.get(), 1);
        assert_eq!(aggregate.units.reported(), None);
        queried.nv_shader_sm_count = Some(1);
        let single = describe(&queried);
        assert_eq!(single.units.reported(), Some(1));
        assert_ne!(aggregate.identity(), single.identity());
    }

    #[test]
    fn driver_formation_flags_keep_amd_proprietary_non_inlining_and_radv_inlining() {
        let queried = matrix_device_queries();
        let properties = seismic_lang::device::vulkan::describe(&queried, &Probed::default()).unwrap();
        let layout = discrete(1 << 30);
        let allocation = Allocation::of(&layout, false);
        let device_for = |driver: vk::DriverId| DeviceInfo {
            name: "Test GPU".into(),
            uuid: [0; 16],
            vendor_id: 0x1002,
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
                max_push_constants_size: 128,
                max_group_invocations: 1024,
                max_shared_memory_bytes: 65536,
            },
            queue_family: 0,
            dedicated_compute_queue: true,
            queue_count: 1,
            side_family: None,
            pipeline_statistics: false,
            memory_priority: false,
            luid: None,
            pci: None,
            memory: layout.clone(),
            allocation: allocation.clone(),
            vulkan13: Vulkan13Capabilities::default(),
            integer_dot: VulkanIntegerDotCapabilities::default(),
            storage: VulkanStorageCapabilities::default(),
            float_controls: VulkanFloatControlCapabilities::default(),
            queried: queried.clone(),
        };

        let amd_prop = device_for(vk::DriverId::AMD_PROPRIETARY).formation(&properties);
        assert!(amd_prop.merge_maximal_reconvergence_returns);
        assert!(
            !amd_prop.inline_calls,
            "AMD_PROPRIETARY must not enable global inline_calls (Issues #469/#473)"
        );
        assert!(amd_prop.identity().contains("inline_calls=false"));

        let radv = device_for(vk::DriverId::MESA_RADV).formation(&properties);
        assert!(!radv.merge_maximal_reconvergence_returns);
        assert!(radv.inline_calls, "MESA_RADV must keep global inline_calls enabled");
        assert!(radv.identity().contains("inline_calls=true"));

        let nvidia = device_for(vk::DriverId::NVIDIA_PROPRIETARY).formation(&properties);
        assert!(!nvidia.merge_maximal_reconvergence_returns);
        assert!(!nvidia.inline_calls);
    }

    #[test]
    fn subgroup_capabilities_enumerate_requestable_sizes_and_enforce_x_dim_vuid() {
        let xe = VulkanSubgroupCapabilities {
            default_subgroup_size: 16,
            min_subgroup_size: 8,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 64,
            subgroup_size_control: true,
            required_subgroup_size_in_compute: true,
            compute_full_subgroups: true,
            basic: true,
            vote: true,
            ballot: true,
            shuffle: true,
            arithmetic: true,
            quad: true,
            ..Default::default()
        };
        assert_eq!(xe.contract().fixed_widths().collect::<Vec<_>>(), [32, 8, 16]);
        assert!(xe.contract().can_pin_width(8));
        assert!(xe.contract().can_pin_width(16));
        assert!(xe.contract().can_pin_width(32));
        assert!(!xe.contract().can_pin_width(64));
        assert!(xe.contract().can_require_full_subgroups(32, 32));
        // VUID: local_x = 16 is not divisible by 32.
        assert!(!xe.contract().can_require_full_subgroups(32, 16));
        assert_eq!(xe.contract().effective_unpinned_fixed_width(), None);

        // Varying domain without requiredSubgroupSizeStages COMPUTE bit cannot pin sizes.
        let unpinned = VulkanSubgroupCapabilities {
            required_subgroup_size_in_compute: false,
            ..xe
        };
        assert_eq!(unpinned.contract().fixed_widths().next(), None);
        assert!(!unpinned.contract().can_pin_width(16));
        assert!(!unpinned.contract().can_require_full_subgroups(16, 64));
    }

    #[test]
    fn enumerate_all_coop_mat_tuples_preserves_non_16x16x16_narrow_acc_and_unsigned() {
        let shapes = [
            // Intel Xe / non-16x16x16 shape: 8x16x32 S8 -> S32
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(8)
                .n_size(16)
                .k_size(32)
                .a_type(vk::ComponentTypeKHR::SINT8)
                .b_type(vk::ComponentTypeKHR::SINT8)
                .c_type(vk::ComponentTypeKHR::SINT32)
                .result_type(vk::ComponentTypeKHR::SINT32)
                .scope(vk::ScopeKHR::SUBGROUP),
            // Narrow F16 accumulator (2x rate when numerically admitted)
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(16)
                .n_size(16)
                .k_size(16)
                .a_type(vk::ComponentTypeKHR::FLOAT16)
                .b_type(vk::ComponentTypeKHR::FLOAT16)
                .c_type(vk::ComponentTypeKHR::FLOAT16)
                .result_type(vk::ComponentTypeKHR::FLOAT16)
                .scope(vk::ScopeKHR::SUBGROUP),
            // Unsigned 8-bit -> U32
            vk::CooperativeMatrixPropertiesKHR::default()
                .m_size(8)
                .n_size(16)
                .k_size(32)
                .a_type(vk::ComponentTypeKHR::UINT8)
                .b_type(vk::ComponentTypeKHR::UINT8)
                .c_type(vk::ComponentTypeKHR::UINT32)
                .result_type(vk::ComponentTypeKHR::UINT32)
                .scope(vk::ScopeKHR::SUBGROUP),
        ];
        let all = filter_coop_mat_tuples(&shapes, true, false);
        assert_eq!(all.len(), 3);
        assert!(all.contains(&CoopMatTuple {
            m: 8,
            n: 16,
            k: 32,
            a: CoopMatComponent::S8,
            b: CoopMatComponent::S8,
            acc: CoopMatComponent::S32,
            saturating_accumulation: false,
        }));
        assert!(all.contains(&CoopMatTuple {
            m: 16,
            n: 16,
            k: 16,
            a: CoopMatComponent::F16,
            b: CoopMatComponent::F16,
            acc: CoopMatComponent::F16,
            saturating_accumulation: false,
        }));
        assert!(all.contains(&CoopMatTuple {
            m: 8,
            n: 16,
            k: 32,
            a: CoopMatComponent::U8,
            b: CoopMatComponent::U8,
            acc: CoopMatComponent::U32,
            saturating_accumulation: false,
        }));
    }

    #[test]
    fn storage_capabilities_enforce_workgroup_16bit_and_bda_vs_descriptor_fallback() {
        let mobile_no_int64 = VulkanStorageCapabilities {
            shader_int16: true,
            shader_int8: true,
            shader_int64: false,
            shader_float16: true,
            shader_buffer_int64_atomics: true,
            shader_shared_int64_atomics: false,
            storage_buffer_16bit_access: true,
            uniform_and_storage_buffer_16bit_access: true,
            storage_push_constant_16: false,
            storage_buffer_8bit_access: true,
            workgroup_explicit_layout: false,
            workgroup_explicit_layout_8bit: false,
            workgroup_explicit_layout_16bit: false,
            workgroup_explicit_layout_scalar: false,
            buffer_device_address: true,
            vulkan_memory_model_device_scope: true,
            max_storage_buffer_range: 1 << 27,
            min_storage_buffer_offset_alignment: 64,
            max_per_stage_descriptor_storage_buffers: 16,
        };
        // Path A legal (shaderInt16/shaderFloat16), Path B illegal (no explicit layout).
        assert!(mobile_no_int64.supports_native_workgroup_u16());
        assert!(mobile_no_int64.supports_native_workgroup_f16());
        assert!(!mobile_no_int64.supports_explicit_workgroup_16bit());
        // Missing shaderInt64 forces descriptor-only fallback even when BDA flag is true.
        assert!(!mobile_no_int64.supports_bda());
        assert!(!mobile_no_int64.supports_buffer_int64_atomics());
        assert!(!mobile_no_int64.supports_shared_int64_atomics());
        assert!(mobile_no_int64.requires_descriptor_only_fallback());
    }

    #[test]
    fn vulkan_float_controls_and_vuid_02756_max_subgroups_witnesses() {
        let v12 = vk::PhysicalDeviceVulkan12Properties::default()
            .denorm_behavior_independence(vk::ShaderFloatControlsIndependence::TYPE_32_ONLY)
            .rounding_mode_independence(vk::ShaderFloatControlsIndependence::ALL)
            .shader_denorm_preserve_float16(true)
            .shader_denorm_preserve_float32(true)
            .shader_denorm_flush_to_zero_float32(true)
            .shader_signed_zero_inf_nan_preserve_float16(true)
            .shader_signed_zero_inf_nan_preserve_float32(true)
            .shader_rounding_mode_rte_float16(true)
            .shader_rounding_mode_rte_float32(true)
            .shader_rounding_mode_rtz_float32(true);
        let fc = VulkanFloatControlCapabilities::from_v12_properties(&v12);
        assert_eq!(
            fc.denorm_behavior_independence,
            VulkanFloatControlsIndependence::Bits32Only
        );
        assert_eq!(
            fc.rounding_mode_independence,
            VulkanFloatControlsIndependence::All
        );
        assert!(fc.f16.denorm_preserve);
        assert!(!fc.f16.denorm_flush_to_zero);
        assert!(fc.f32.rounding_mode_rte && fc.f32.rounding_mode_rtz);
        assert!(!fc.f64.rounding_mode_rte);

        // VUID 02756 check on VulkanSubgroupCapabilities:
        // pinned width 16 with max_compute_workgroup_subgroups = 32 -> max 512 threads.
        let sg = VulkanSubgroupCapabilities {
            default_subgroup_size: 32,
            min_subgroup_size: 16,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 32,
            subgroup_size_control: true,
            required_subgroup_size_in_compute: true,
            compute_full_subgroups: true,
            basic: true,
            vote: true,
            ballot: true,
            shuffle: true,
            arithmetic: true,
            quad: true,
            ..Default::default()
        };
        assert!(sg.contract().allows_varying_subgroup_size());
        assert!(sg.satisfies_max_workgroup_subgroups(16, 512));
        assert!(!sg.satisfies_max_workgroup_subgroups(16, 513));
        assert!(sg.satisfies_max_workgroup_subgroups(32, 1024));
    }
}
