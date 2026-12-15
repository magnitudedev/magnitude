//! Zero-intermediary Vulkan 1.3 direct execution runner (`VulkanDirectRunner`).
//!
//! Dynamically loads `libvulkan.so.1` / `libvulkan.so` (or `libvulkan.1.dylib` on
//! macOS) via `libloading` so zero Vulkan SDK headers or import libraries are
//! required at build time and the crate compiles cleanly on both Linux and macOS.
//!
//! Responsibilities:
//! - Creates a Vulkan 1.3 `VkInstance` / `VkDevice` with
//!   `VK_KHR_buffer_device_address` (`bufferDeviceAddress`), Vulkan Memory Model,
//!   and `VK_EXT_pipeline_robustness` (`VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT`
//!   when supported) plus `VK_KHR_shader_maximal_reconvergence` when supported.
//! - Loads emitted SPIR-V 1.6 words directly from `seismic_codegen::spirv::SpirvEmitter`
//!   via `vkCreateShaderModule` with zero intermediate compilers or descriptor sets
//!   (all 64-bit BDA base pointers + scalar params travel in Push Constants).
//! - Pre-records a reusable `VkCommandBuffer` with `vkCmdWriteTimestamp` GPU-side
//!   timing (`timestampPeriod` scaled to nanoseconds) and returns a real
//!   [`ExecutionReport`] (`RetirementReceipt` + `FloorLedger` + separated [`CompileTiming`]).

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use libloading::Library;
use seismic_codegen::lower::{lower_scheduled_kernel, LoweringContext};
use seismic_codegen::spirv::{SpirvCapFlags, SpirvEmitter, SpirvModule, SpirvTarget};
use seismic_codegen::{DirectLaunchAbi, KernelMeta, PdlPolicy, SimtBuilder, SimtCmp};
use seismic_loop_ir::ValId;
use seismic_schedule::{BoundVariant, StepNode};

use crate::support::abi::{BindArgs, GpuBuffer, LaunchPlan, RetainedAllocation};
use crate::support::floor::{
    build_execution_report_from_bound, CompileTiming, ExecutionReport, HardwareFloorSpec,
    PtxasStats, TrafficTotals,
};
use crate::support::{ExecError, ExecPod};

// ============================================================================
// Host-Portable DirectLaunch Indirect BDA Argument-Block ABI & Floor Spec
// ============================================================================

/// Fixed 16-byte Vulkan Push Constant payload `[arguments_addr, tables_addr]`
/// paired with retention handles for both the host-visible BDA argument-block
/// buffer and every bound user [`VulkanBuffer`] referenced inside it.
#[derive(Clone, Debug)]
pub struct VulkanPushConstants {
    bytes: [u8; 16],
    allocations: Vec<RetainedAllocation>,
}

impl Default for VulkanPushConstants {
    fn default() -> Self {
        Self::empty()
    }
}

impl VulkanPushConstants {
    /// Zeroed 16-byte push constant `[0u64, 0u64]` for kernels with no bound buffers or words.
    pub fn empty() -> Self {
        Self {
            bytes: [0u8; 16],
            allocations: Vec::new(),
        }
    }

    /// Construct a fixed 16-byte push constant `[arguments_addr, tables_addr]`
    /// retaining `allocations` for the lifetime of any recorded dispatch.
    pub fn from_arg_block(
        arguments_addr: u64,
        tables_addr: u64,
        allocations: Vec<RetainedAllocation>,
    ) -> Self {
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&arguments_addr.to_le_bytes());
        bytes[8..16].copy_from_slice(&tables_addr.to_le_bytes());
        Self { bytes, allocations }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub(crate) fn retained_allocations(&self) -> &[RetainedAllocation] {
        &self.allocations
    }
}

/// Pack [`BindArgs`] into the exact production `DirectLaunchAbi` BDA argument
/// block word layout `[buf[0..N], scalar_results=0, words[0..W]]` expected by
/// `SpirvEmitter`.
pub fn pack_direct_launch_arg_words(
    args: &BindArgs,
    abi: DirectLaunchAbi,
    entry_name: &str,
) -> Result<Vec<u64>, ExecError> {
    let DirectLaunchAbi {
        buffer_count,
        word_count,
    } = abi;
    let mut words = vec![0u64; buffer_count + 1 + word_count];
    for ord in 0..buffer_count {
        let addr = args.buffer_ptr(ord).ok_or_else(|| {
            ExecError::Abi(format!(
                "Vulkan kernel `{entry_name}` requires BDA buffer `buf_{ord}` which was not bound"
            ))
        })?;
        words[ord] = addr;
    }
    // words[buffer_count] is `scalar_results` (0 when unused).
    let word_base = buffer_count + 1;
    for (&idx, &v) in &args.u32_params {
        if idx >= word_count {
            return Err(ExecError::Abi(format!(
                "Vulkan kernel `{entry_name}` u32 word_idx {idx} out of bounds for DirectLaunchAbi word_count={word_count}"
            )));
        }
        words[word_base + idx] = u64::from(v);
    }
    for (&idx, &v) in &args.u64_params {
        if idx >= word_count {
            return Err(ExecError::Abi(format!(
                "Vulkan kernel `{entry_name}` u64 word_idx {idx} out of bounds for DirectLaunchAbi word_count={word_count}"
            )));
        }
        words[word_base + idx] = v;
    }
    for (&idx, &v) in &args.f32_params {
        if idx >= word_count {
            return Err(ExecError::Abi(format!(
                "Vulkan kernel `{entry_name}` f32 word_idx {idx} out of bounds for DirectLaunchAbi word_count={word_count}"
            )));
        }
        words[word_base + idx] = u64::from(v.to_bits());
    }
    Ok(words)
}

/// Unmeasured Vulkan GPU hardware floor specification for [`crate::support::FloorLedger`]
/// (zero hardcoded SKU-name tables; pass an explicitly measured `HardwareFloorSpec`
/// or accept `ExecutionGap::Unknown`).
pub fn vulkan_floor_spec(device_name: &str) -> HardwareFloorSpec {
    HardwareFloorSpec::unmeasured(device_name)
}

/// 256 MiB streaming DRAM read probe size (exceeds Apple M4 Max 48 MiB SLC,
/// AMD V710 64 MiB Infinity Cache, and RTX 5090 96 MiB L2).
pub(crate) const DRAM_PROBE_BYTES: usize = 256 * 1024 * 1024;
pub(crate) const DRAM_PROBE_THREADS_PER_BLOCK: u32 = 256;
pub(crate) const DRAM_PROBE_VECS_PER_THREAD: u32 = 16;

pub(crate) const COMPUTE_PROBE_GRID_X: u32 = 256;
pub(crate) const COMPUTE_PROBE_THREADS_PER_BLOCK: u32 = 256;
pub(crate) const COMPUTE_PROBE_ITERS: u32 = 2048;
pub(crate) const COMPUTE_PROBE_TOTAL_THREADS: usize =
    (COMPUTE_PROBE_GRID_X as usize) * (COMPUTE_PROBE_THREADS_PER_BLOCK as usize);
/// Packed `half2(0.9990234375, 0.9990234375)` = `1 - 2^-10`.
pub(crate) const COMPUTE_PROBE_MUL_F16X2_BITS: u32 = 0x3BFF_3BFF;
/// Packed `half2(0.0009765625, 0.0009765625)` = `2^-10`.
pub(crate) const COMPUTE_PROBE_ADD_F16X2_BITS: u32 = 0x1400_1400;
/// Total FLOPs executed by `emit_fma_compute_probe`:
/// 8 independent `f16x2` accumulators * 4 unrolled rounds * 4 FLOPs/fma_f16x2
/// = 128 FLOPs per thread per loop iteration.
pub(crate) const COMPUTE_PROBE_TOTAL_FLOPS: u64 = (COMPUTE_PROBE_GRID_X as u64)
    * (COMPUTE_PROBE_THREADS_PER_BLOCK as u64)
    * (COMPUTE_PROBE_ITERS as u64)
    * 128;

/// Emit a zero-work null-dispatch kernel for measuring live GPU launch floor.
pub(crate) fn emit_null_launch_probe<B: SimtBuilder>(b: &B) {
    b.set_kernel_meta(KernelMeta {
        block_threads: 1,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });
}

/// Emit a 256 MiB 128-bit streaming DRAM read probe kernel where every thread
/// reads `DRAM_PROBE_VECS_PER_THREAD` `v4.u32` vectors and reduces into shared
/// memory so every CTA writes its verified non-zero sum to `sink[ctaid_x]`
/// (preventing backend DCE of any thread or CTA).
///
/// Returns `grid_x`.
pub(crate) fn emit_dram_stream_read_probe<B: SimtBuilder>(b: &B) -> Result<u32, ExecError> {
    let total_vecs = (DRAM_PROBE_BYTES / 16) as u32;
    let grid_x = total_vecs / (DRAM_PROBE_THREADS_PER_BLOCK * DRAM_PROBE_VECS_PER_THREAD);
    debug_assert_eq!(
        (grid_x * DRAM_PROBE_THREADS_PER_BLOCK * DRAM_PROBE_VECS_PER_THREAD) as usize * 16,
        DRAM_PROBE_BYTES
    );

    b.set_kernel_meta(KernelMeta {
        block_threads: DRAM_PROBE_THREADS_PER_BLOCK,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: DRAM_PROBE_THREADS_PER_BLOCK * 4,
        pdl_policy: PdlPolicy::disabled(),
    });

    let src = b.load_buf_base(0);
    let sink = b.load_buf_base(1);
    let cta_x = b.ctaid_x();
    let tid_x = b.tid_x();
    let tid = b.add_u32(
        b.mul_u32(cta_x, b.const_u32(DRAM_PROBE_THREADS_PER_BLOCK)),
        tid_x,
    );
    let stride_bytes = b.const_u32(grid_x * DRAM_PROBE_THREADS_PER_BLOCK * 16);
    let init_off = b.mul_u32(tid, b.const_u32(16));
    let acc = b.alloc_u32(b.const_u32(0));
    let limit = b.const_u32(DRAM_PROBE_BYTES as u32);
    b.for_loop_u32(init_off, limit, stride_bytes, Some(4), |b, off| {
        let win = seismic_codegen::Window16B::from_proven_alignment(src, off, 16, 16)
            .expect("16B-aligned DRAM probe offset");
        let v = b.ld_global_v4_u32(win, true);
        let s01 = b.add_u32(v[0], v[1]);
        let s23 = b.add_u32(v[2], v[3]);
        b.assign_u32(acc, b.add_u32(acc, b.add_u32(s01, s23)));
        Ok(())
    })
    .map_err(|e| ExecError::Compile(format!("emit DRAM probe loop failed: {e}")))?;

    let smem = b.shared_alloc("probe_cta_reduce", 4, DRAM_PROBE_THREADS_PER_BLOCK * 4);
    let my_smem_off = b.add_u32(smem, b.shl_u32(tid_x, b.const_u32(2)));
    b.st_shared_u32(my_smem_off, acc);
    b.barrier();

    let is_tid0 = b.cmp_u32(SimtCmp::Eq, tid_x, b.const_u32(0));
    b.if_else(
        is_tid0,
        |b| {
            let cta_sum = b.alloc_u32(b.const_u32(0));
            b.for_loop_u32(
                b.const_u32(0),
                b.const_u32(DRAM_PROBE_THREADS_PER_BLOCK),
                b.const_u32(1),
                None,
                |b, lane| {
                    let l_off = b.add_u32(smem, b.shl_u32(lane, b.const_u32(2)));
                    let part = b.ld_shared_u32(l_off);
                    b.assign_u32(cta_sum, b.add_u32(cta_sum, part));
                    Ok(())
                },
            )?;
            let sink_off = b.shl_u32(cta_x, b.const_u32(2));
            b.st_global_u32(sink, sink_off, cta_sum);
            Ok(())
        },
        |_| Ok(()),
    )
    .map_err(|e| ExecError::Compile(format!("emit DRAM probe sink store failed: {e}")))?;

    Ok(grid_x)
}

/// Emit a live FP16 `fma_f16x2` compute throughput micro-probe with 8
/// independent accumulators and runtime scalar loop bound/operands so the
/// backend compiler cannot constant-fold the loop.
pub(crate) fn emit_fma_compute_probe<B: SimtBuilder>(b: &B) -> Result<(), ExecError> {
    b.set_kernel_meta(KernelMeta {
        block_threads: COMPUTE_PROBE_THREADS_PER_BLOCK,
        min_ctas_per_sm: 1,
        required_min_ctas_per_sm: 1,
        required_subgroup_size: None,
        max_smem_bytes: 0,
        pdl_policy: PdlPolicy::disabled(),
    });

    let sink = b.load_buf_base(0);
    let iters = b.load_param_u32(0);
    let mul_h2 = b.bitcast_u32_to_f16x2(b.load_param_u32(1));
    let add_base_bits = b.load_param_u32(2);

    let cta_x = b.ctaid_x();
    let tid_x = b.tid_x();

    // Give each of the 8 accumulators a distinct runtime-derived addend and
    // distinct seed so LLVM/Metal/SPIR-V GVN cannot CSE the 8 independent FMA chains.
    let mut accs = Vec::with_capacity(8);
    let mut adds = Vec::with_capacity(8);
    for i in 0u32..8 {
        let seed_bits = 0x3800_3800u32 + i * 0x0040_0040;
        let seed_h2 = b.bitcast_u32_to_f16x2(b.const_u32(seed_bits));
        accs.push(b.alloc_f16x2(seed_h2));
        let add_bits = if i == 0 {
            add_base_bits
        } else {
            b.add_u32(add_base_bits, b.const_u32(i * 0x0001_0001))
        };
        adds.push(b.bitcast_u32_to_f16x2(add_bits));
    }

    b.for_loop_u32(b.const_u32(0), iters, b.const_u32(1), None, |b, _| {
        for _ in 0..4 {
            for (&acc, &add_h2) in accs.iter().zip(adds.iter()) {
                let next = b.fma_f16x2(acc, mul_h2, add_h2);
                b.assign_f16x2(acc, next);
            }
        }
        Ok(())
    })
    .map_err(|e| ExecError::Compile(format!("emit FMA compute probe loop failed: {e}")))?;

    let mut sum = b.f16x2_sum_to_f32(accs[0]);
    for &acc in &accs[1..] {
        let part = b.f16x2_sum_to_f32(acc);
        sum = b.add_f32(sum, part);
    }

    // Every thread writes its own reduced accumulator so the compiler cannot
    // hoist/sink the FMA loop into a single lane or single simdgroup.
    let tid = b.add_u32(
        b.mul_u32(cta_x, b.const_u32(COMPUTE_PROBE_THREADS_PER_BLOCK)),
        tid_x,
    );
    let sink_off = b.shl_u32(tid, b.const_u32(2));
    b.st_global_f32(sink, sink_off, sum);

    Ok(())
}

/// Reflected Vulkan 1.2 / 1.3 device properties and enabled floor extensions.
#[derive(Clone, Debug, PartialEq)]
pub struct VulkanDeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    /// Maximum SPIR-V `(major, minor)` version (`(1, 5)` for Vulkan 1.2,
    /// `(1, 6)` for Vulkan 1.3).
    pub max_spirv_version: (u8, u8),
    pub compute_queue_family: u32,
    pub timestamp_period_ns: f32,
    pub pipeline_robustness_disabled: bool,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub maximal_reconvergence: bool,
    pub cooperative_matrix: bool,
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub shader_int16: bool,
    pub shader_int64: bool,
    pub shader_int64_atomics: bool,
    pub max_compute_shared_memory_size: u32,
    pub max_push_constants_size: u32,
}

impl VulkanDeviceInfo {
    /// Probe kernels run before a DeviceSpec exists. They have no enumerated
    /// cooperative matrix tuples and cannot emit matrix instructions.
    fn probe_target(&self) -> SpirvTarget<'static> {
        let mut caps = SpirvCapFlags::SUBGROUP_SHUFFLE;
        if self.shader_float16 {
            caps = caps.union(SpirvCapFlags::FLOAT16);
        }
        if self.shader_int8 {
            caps = caps.union(SpirvCapFlags::INT8);
        }
        if self.shader_int16 {
            caps = caps.union(SpirvCapFlags::INT16);
        }
        if self.shader_int64 {
            // Device creation requires and enables bufferDeviceAddress.
            caps = caps.union(SpirvCapFlags::INT64).union(SpirvCapFlags::BDA);
        }
        if self.shader_int64_atomics {
            caps = caps.union(SpirvCapFlags::INT64_ATOMICS);
        }
        if self.maximal_reconvergence {
            caps = caps.union(SpirvCapFlags::MAX_RECONVERGE);
        }
        let target = if self.max_spirv_version >= (1, 6) {
            SpirvTarget::vulkan_1_3()
        } else {
            SpirvTarget::vulkan_1_2()
        };
        target
            .with_caps(caps)
            .with_max_smem_bytes(self.max_compute_shared_memory_size.max(1))
    }
}

fn check_push_constant_ceiling(bytes: usize, max_push_constants_size: u32) -> Result<(), ExecError> {
    if bytes > max_push_constants_size as usize {
        return Err(ExecError::Abi(format!(
            "Vulkan push constants size {bytes}B exceeds device maxPushConstantsSize {max_push_constants_size}B"
        )));
    }
    Ok(())
}

// ============================================================================
// Raw Vulkan 1.3 C ABI FFI (Zero Vulkan SDK required at build time)
// ============================================================================

type VkResult = i32;
type VkBool32 = u32;
type VkFlags = u32;
type VkDeviceSize = u64;
type VkDeviceAddress = u64;

type VkInstance = *mut c_void;
type VkPhysicalDevice = *mut c_void;
type VkDevice = *mut c_void;
type VkQueue = *mut c_void;
type VkCommandBuffer = *mut c_void;

type VkBuffer = u64;
type VkDeviceMemory = u64;
type VkShaderModule = u64;
type VkPipelineLayout = u64;
type VkPipeline = u64;
type VkCommandPool = u64;
type VkQueryPool = u64;
type VkFence = u64;
type VkPipelineCache = u64;

const VK_SUCCESS: VkResult = 0;
const VK_TRUE: VkBool32 = 1;
const VK_FALSE: VkBool32 = 0;
const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;

const VK_API_VERSION_1_3: u32 = (1 << 22) | (3 << 12);

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: u32 = 49;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: u32 = 51;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: u32 = 53;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1_000_059_000;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: u32 = 1_000_060_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT: u32 = 1_000_068_000;
const VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT: u32 = 1_000_068_001;
const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO: u32 = 1_000_225_001;
const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: u32 = 1_000_244_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR: u32 = 1_000_434_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1_000_506_000;

const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkFlags = 0x0000_0002;

const VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT: u32 = 1;
const VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT_EXT: u32 = 0;

const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;
const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;
const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
const VK_QUERY_RESULT_64_BIT: VkFlags = 0x0000_0001;
const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 0x0000_0002;
const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: VkFlags = 0x0000_0001;
const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 0x0000_0800;
const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: VkFlags = 0x0000_2000;
const VK_ACCESS_SHADER_READ_BIT: VkFlags = 0x0000_0020;
const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 0x0000_0040;

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtensionProperties {
    extension_name: [c_char; 256],
    spec_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkExtent3D {
    width: u32,
    height: u32,
    depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkQueueFamilyProperties {
    queue_flags: VkFlags,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceLimits {
    max_image_dimension_1d: u32,
    max_image_dimension_2d: u32,
    max_image_dimension_3d: u32,
    max_image_dimension_cube: u32,
    max_image_array_layers: u32,
    max_texel_buffer_elements: u32,
    max_uniform_buffer_range: u32,
    max_storage_buffer_range: u32,
    max_push_constants_size: u32,
    max_memory_allocation_count: u32,
    max_sampler_allocation_count: u32,
    buffer_image_granularity: VkDeviceSize,
    sparse_address_space_size: VkDeviceSize,
    max_bound_descriptor_sets: u32,
    max_per_stage_descriptor_samplers: u32,
    max_per_stage_descriptor_uniform_buffers: u32,
    max_per_stage_descriptor_storage_buffers: u32,
    max_per_stage_descriptor_sampled_images: u32,
    max_per_stage_descriptor_storage_images: u32,
    max_per_stage_descriptor_input_attachments: u32,
    max_per_stage_resources: u32,
    max_descriptor_set_samplers: u32,
    max_descriptor_set_uniform_buffers: u32,
    max_descriptor_set_uniform_buffers_dynamic: u32,
    max_descriptor_set_storage_buffers: u32,
    max_descriptor_set_storage_buffers_dynamic: u32,
    max_descriptor_set_sampled_images: u32,
    max_descriptor_set_storage_images: u32,
    max_descriptor_set_input_attachments: u32,
    max_vertex_input_attributes: u32,
    max_vertex_input_bindings: u32,
    max_vertex_input_attribute_offset: u32,
    max_vertex_input_binding_stride: u32,
    max_vertex_output_components: u32,
    max_tessellation_generation_level: u32,
    max_tessellation_patch_size: u32,
    max_tessellation_control_per_vertex_input_components: u32,
    max_tessellation_control_per_vertex_output_components: u32,
    max_tessellation_control_per_patch_output_components: u32,
    max_tessellation_control_total_output_components: u32,
    max_tessellation_evaluation_input_components: u32,
    max_tessellation_evaluation_output_components: u32,
    max_geometry_shader_invocations: u32,
    max_geometry_input_components: u32,
    max_geometry_output_components: u32,
    max_geometry_output_vertices: u32,
    max_geometry_total_output_components: u32,
    max_fragment_input_components: u32,
    max_fragment_output_attachments: u32,
    max_fragment_dual_src_attachments: u32,
    max_fragment_combined_output_resources: u32,
    max_compute_shared_memory_size: u32,
    max_compute_work_group_count: [u32; 3],
    max_compute_work_group_invocations: u32,
    max_compute_work_group_size: [u32; 3],
    sub_pixel_precision_bits: u32,
    sub_texel_precision_bits: u32,
    mipmap_precision_bits: u32,
    max_draw_indexed_index_value: u32,
    max_draw_indirect_count: u32,
    max_sampler_lod_bias: f32,
    max_sampler_anisotropy: f32,
    max_viewports: u32,
    max_viewport_dimensions: [u32; 2],
    viewport_bounds_range: [f32; 2],
    viewport_sub_pixel_bits: u32,
    min_memory_map_alignment: usize,
    min_texel_buffer_offset_alignment: VkDeviceSize,
    min_uniform_buffer_offset_alignment: VkDeviceSize,
    min_storage_buffer_offset_alignment: VkDeviceSize,
    min_texel_offset: i32,
    max_texel_offset: u32,
    min_texel_gather_offset: i32,
    max_texel_gather_offset: u32,
    min_interpolation_offset: f32,
    max_interpolation_offset: f32,
    sub_pixel_interpolation_offset_bits: u32,
    max_framebuffer_width: u32,
    max_framebuffer_height: u32,
    max_framebuffer_layers: u32,
    framebuffer_color_sample_counts: u32,
    framebuffer_depth_sample_counts: u32,
    framebuffer_stencil_sample_counts: u32,
    framebuffer_no_attachments_sample_counts: u32,
    max_color_attachments: u32,
    sampled_image_color_sample_counts: u32,
    sampled_image_integer_sample_counts: u32,
    sampled_image_depth_sample_counts: u32,
    sampled_image_stencil_sample_counts: u32,
    storage_image_sample_counts: u32,
    max_sample_mask_words: u32,
    timestamp_compute_and_graphics: VkBool32,
    timestamp_period: f32,
    max_clip_distances: u32,
    max_cull_distances: u32,
    max_combined_clip_and_cull_distances: u32,
    discrete_queue_priorities: u32,
    point_size_range: [f32; 2],
    line_width_range: [f32; 2],
    point_size_granularity: f32,
    line_width_granularity: f32,
    strict_lines: VkBool32,
    standard_sample_locations: VkBool32,
    optimal_buffer_copy_offset_alignment: VkDeviceSize,
    optimal_buffer_copy_row_pitch_alignment: VkDeviceSize,
    non_coherent_atom_size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceSparseProperties {
    residency_standard_2d_block_shape: VkBool32,
    residency_standard_2d_multisample_block_shape: VkBool32,
    residency_standard_3d_block_shape: VkBool32,
    residency_aligned_mip_size: VkBool32,
    residency_non_resident_strict: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceProperties {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [c_char; 256],
    pipeline_cache_uuid: [u8; 16],
    limits: VkPhysicalDeviceLimits,
    sparse_properties: VkPhysicalDeviceSparseProperties,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryType {
    property_flags: VkFlags,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryHeap {
    size: VkDeviceSize,
    flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

/// Core Vulkan 1.0 `VkPhysicalDeviceFeatures` (55 `VkBool32` fields).
/// Index 51 = `shaderInt64`, index 52 = `shaderInt16`.
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceFeatures {
    flags: [VkBool32; 55],
}

impl VkPhysicalDeviceFeatures {
    const IDX_SHADER_INT64: usize = 51;
    const IDX_SHADER_INT16: usize = 52;
}

#[repr(C)]
struct VkPhysicalDeviceFeatures2 {
    s_type: u32,
    p_next: *mut c_void,
    features: VkPhysicalDeviceFeatures,
}

/// Core Vulkan 1.2 `VkPhysicalDeviceVulkan12Features` (47 `VkBool32` fields).
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceVulkan12Features {
    s_type: u32,
    p_next: *mut c_void,
    flags: [VkBool32; 47],
}

impl VkPhysicalDeviceVulkan12Features {
    const IDX_SHADER_BUFFER_INT64_ATOMICS: usize = 5;
    const IDX_SHADER_FLOAT16: usize = 7;
    const IDX_SHADER_INT8: usize = 8;
    const IDX_BUFFER_DEVICE_ADDRESS: usize = 38;
    const IDX_VULKAN_MEMORY_MODEL: usize = 41;
    const IDX_VULKAN_MEMORY_MODEL_DEVICE_SCOPE: usize = 42;
}

/// Core Vulkan 1.1 `VkPhysicalDeviceVulkan11Features` (12 `VkBool32` fields).
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceVulkan11Features {
    s_type: u32,
    p_next: *mut c_void,
    flags: [VkBool32; 12],
}

impl VkPhysicalDeviceVulkan11Features {
    const IDX_STORAGE_BUFFER_16BIT_ACCESS: usize = 0;
    const IDX_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: usize = 1;
}

/// Core Vulkan 1.3 `VkPhysicalDeviceVulkan13Features` (15 `VkBool32` fields).
#[repr(C)]
#[derive(Clone, Copy)]
struct VkPhysicalDeviceVulkan13Features {
    s_type: u32,
    p_next: *mut c_void,
    flags: [VkBool32; 15],
}

impl VkPhysicalDeviceVulkan13Features {
    const IDX_SUBGROUP_SIZE_CONTROL: usize = 7;
    const IDX_COMPUTE_FULL_SUBGROUPS: usize = 8;
}

#[repr(C)]
struct VkPhysicalDevicePipelineRobustnessFeaturesEXT {
    s_type: u32,
    p_next: *mut c_void,
    pipeline_robustness: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR {
    s_type: u32,
    p_next: *mut c_void,
    shader_maximal_reconvergence: VkBool32,
}

#[repr(C)]
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    s_type: u32,
    p_next: *mut c_void,
    cooperative_matrix: VkBool32,
    cooperative_matrix_robust_buffer_access: VkBool32,
}

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const VkPhysicalDeviceFeatures,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    size: VkDeviceSize,
    usage: VkFlags,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkMemoryRequirements {
    size: VkDeviceSize,
    alignment: VkDeviceSize,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateFlagsInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    device_mask: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: VkDeviceSize,
    memory_type_index: u32,
}

#[repr(C)]
struct VkBufferDeviceAddressInfo {
    s_type: u32,
    p_next: *const c_void,
    buffer: VkBuffer,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: VkFlags,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    set_layout_count: u32,
    p_set_layouts: *const u64,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    s_type: u32,
    p_next: *mut c_void,
    required_subgroup_size: u32,
}

#[repr(C)]
struct VkPipelineRobustnessCreateInfoEXT {
    s_type: u32,
    p_next: *const c_void,
    storage_buffers: u32,
    uniform_buffers: u32,
    vertex_inputs: u32,
    images: u32,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkFlags,
    module: VkShaderModule,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    stage: VkPipelineShaderStageCreateInfo,
    layout: VkPipelineLayout,
    base_pipeline_handle: VkPipeline,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: VkCommandPool,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkQueryPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: VkFlags,
    query_type: u32,
    query_count: u32,
    pipeline_statistics: VkFlags,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: VkFlags,
    dst_access_mask: VkFlags,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const VkFlags,
    command_buffer_count: u32,
    p_command_buffers: *const VkCommandBuffer,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

type PfnVkVoidFunction = unsafe extern "C" fn();
type PfnVkGetInstanceProcAddr =
    unsafe extern "C" fn(VkInstance, *const c_char) -> Option<PfnVkVoidFunction>;
type PfnVkGetDeviceProcAddr =
    unsafe extern "C" fn(VkDevice, *const c_char) -> Option<PfnVkVoidFunction>;
type PfnVkCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
type PfnVkDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
type PfnVkEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
type PfnVkGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
type PfnVkGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
type PfnVkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
type PfnVkEnumerateDeviceExtensionProperties = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const c_char,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;
type PfnVkGetPhysicalDeviceFeatures2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
type PfnVkCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
type PfnVkDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
type PfnVkGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
type PfnVkCreateBuffer = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
type PfnVkDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
type PfnVkGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
type PfnVkAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
type PfnVkFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
type PfnVkBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
type PfnVkMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
type PfnVkUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
type PfnVkGetBufferDeviceAddress =
    unsafe extern "C" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> VkDeviceAddress;
type PfnVkCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
type PfnVkDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
type PfnVkCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
type PfnVkDestroyPipelineLayout = unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
type PfnVkCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
type PfnVkDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
type PfnVkCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
type PfnVkDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
type PfnVkAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
type PfnVkFreeCommandBuffers =
    unsafe extern "C" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
type PfnVkBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
type PfnVkEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
type PfnVkCreateQueryPool = unsafe extern "C" fn(
    VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> VkResult;
type PfnVkDestroyQueryPool = unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void);
type PfnVkGetQueryPoolResults = unsafe extern "C" fn(
    VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    VkDeviceSize,
    VkFlags,
) -> VkResult;
type PfnVkCmdResetQueryPool = unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32);
type PfnVkCmdWriteTimestamp = unsafe extern "C" fn(VkCommandBuffer, VkFlags, VkQueryPool, u32);
type PfnVkCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
type PfnVkCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
type PfnVkCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
type PfnVkCmdPipelineBarrier = unsafe extern "C" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
type PfnVkQueueSubmit =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
type PfnVkQueueWaitIdle = unsafe extern "C" fn(VkQueue) -> VkResult;

unsafe fn load_instance_fn<T: Copy>(
    get_proc: PfnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &'static [u8],
) -> Result<T, ExecError> {
    let raw = get_proc(instance, name.as_ptr().cast::<c_char>()).ok_or_else(|| {
        ExecError::DriverUnavailable(format!(
            "missing Vulkan symbol `{}`",
            CStr::from_bytes_with_nul(name)
                .map(|c| c.to_string_lossy())
                .unwrap_or_default()
        ))
    })?;
    Ok(std::mem::transmute_copy(&raw))
}

unsafe fn load_device_fn<T: Copy>(
    get_proc: PfnVkGetDeviceProcAddr,
    device: VkDevice,
    name: &'static [u8],
) -> Result<T, ExecError> {
    let raw = get_proc(device, name.as_ptr().cast::<c_char>()).ok_or_else(|| {
        ExecError::DriverUnavailable(format!(
            "missing Vulkan device symbol `{}`",
            CStr::from_bytes_with_nul(name)
                .map(|c| c.to_string_lossy())
                .unwrap_or_default()
        ))
    })?;
    Ok(std::mem::transmute_copy(&raw))
}

fn vk_check(res: VkResult, op: &'static str) -> Result<(), ExecError> {
    if res == VK_SUCCESS {
        Ok(())
    } else {
        Err(ExecError::VulkanDriver {
            op,
            code: res,
            desc: format!("VkResult({res})"),
        })
    }
}

struct VulkanDeviceState {
    _lib: Library,
    instance: VkInstance,
    device: VkDevice,
    /// Externally synchronized per Vulkan spec (`vkQueueSubmit`, `vkQueueWaitIdle`).
    queue: Mutex<VkQueue>,
    /// Externally synchronized per Vulkan spec (`vkAllocateCommandBuffers`,
    /// `vkFreeCommandBuffers`, and command buffer recording).
    command_pool: Mutex<VkCommandPool>,
    mem_props: VkPhysicalDeviceMemoryProperties,
    info: VulkanDeviceInfo,

    destroy_instance: PfnVkDestroyInstance,
    destroy_device: PfnVkDestroyDevice,
    create_buffer: PfnVkCreateBuffer,
    destroy_buffer: PfnVkDestroyBuffer,
    get_buffer_memory_requirements: PfnVkGetBufferMemoryRequirements,
    allocate_memory: PfnVkAllocateMemory,
    free_memory: PfnVkFreeMemory,
    bind_buffer_memory: PfnVkBindBufferMemory,
    map_memory: PfnVkMapMemory,
    unmap_memory: PfnVkUnmapMemory,
    get_buffer_device_address: PfnVkGetBufferDeviceAddress,
    create_shader_module: PfnVkCreateShaderModule,
    destroy_shader_module: PfnVkDestroyShaderModule,
    create_pipeline_layout: PfnVkCreatePipelineLayout,
    destroy_pipeline_layout: PfnVkDestroyPipelineLayout,
    create_compute_pipelines: PfnVkCreateComputePipelines,
    destroy_pipeline: PfnVkDestroyPipeline,
    destroy_command_pool: PfnVkDestroyCommandPool,
    allocate_command_buffers: PfnVkAllocateCommandBuffers,
    free_command_buffers: PfnVkFreeCommandBuffers,
    begin_command_buffer: PfnVkBeginCommandBuffer,
    end_command_buffer: PfnVkEndCommandBuffer,
    create_query_pool: PfnVkCreateQueryPool,
    destroy_query_pool: PfnVkDestroyQueryPool,
    get_query_pool_results: PfnVkGetQueryPoolResults,
    cmd_reset_query_pool: PfnVkCmdResetQueryPool,
    cmd_write_timestamp: PfnVkCmdWriteTimestamp,
    cmd_bind_pipeline: PfnVkCmdBindPipeline,
    cmd_push_constants: PfnVkCmdPushConstants,
    cmd_dispatch: PfnVkCmdDispatch,
    cmd_pipeline_barrier: PfnVkCmdPipelineBarrier,
    queue_submit: PfnVkQueueSubmit,
    queue_wait_idle: PfnVkQueueWaitIdle,
}

unsafe impl Send for VulkanDeviceState {}
unsafe impl Sync for VulkanDeviceState {}

impl VulkanDeviceState {
    /// Submit `submit` to the compute queue and wait for completion while
    /// holding the shared queue lock, satisfying Vulkan's external
    /// synchronization requirement on `VkQueue`.
    unsafe fn submit_and_wait_idle(&self, submit: &VkSubmitInfo) -> Result<(), ExecError> {
        let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        vk_check((self.queue_submit)(*queue, 1, submit, 0), "vkQueueSubmit")?;
        vk_check((self.queue_wait_idle)(*queue), "vkQueueWaitIdle")
    }
}

impl Drop for VulkanDeviceState {
    fn drop(&mut self) {
        let queue = *self.queue.get_mut().unwrap_or_else(|e| e.into_inner());
        let command_pool = *self.command_pool.get_mut().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let _ = (self.queue_wait_idle)(queue);
            if command_pool != 0 {
                (self.destroy_command_pool)(self.device, command_pool, ptr::null());
            }
            if !self.device.is_null() {
                (self.destroy_device)(self.device, ptr::null());
            }
            if !self.instance.is_null() {
                (self.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

struct VulkanBufferInner {
    state: Arc<VulkanDeviceState>,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    device_address: VkDeviceAddress,
    mapped: *mut u8,
    logical_bytes: usize,
}

unsafe impl Send for VulkanBufferInner {}
unsafe impl Sync for VulkanBufferInner {}

impl Drop for VulkanBufferInner {
    fn drop(&mut self) {
        unsafe {
            if !self.mapped.is_null() {
                (self.state.unmap_memory)(self.state.device, self.memory);
            }
            if self.buffer != 0 {
                (self.state.destroy_buffer)(self.state.device, self.buffer, ptr::null());
            }
            if self.memory != 0 {
                (self.state.free_memory)(self.state.device, self.memory, ptr::null());
            }
        }
    }
}

/// Reference-counted, host-coherent, BDA-addressable Vulkan storage buffer (`VkDeviceAddress`).
///
/// The backing `VkBuffer` and `VkDeviceMemory` stay alive until both this handle
/// and every [`VulkanRecordedDispatch`] referencing its BDA address have dropped.
pub struct VulkanBuffer {
    inner: Arc<VulkanBufferInner>,
}

impl VulkanBuffer {
    pub fn device_address(&self) -> u64 {
        self.inner.device_address
    }

    /// Logical byte length requested at allocation time (not the minimum 16-byte driver padding).
    pub fn byte_len(&self) -> usize {
        self.inner.logical_bytes
    }

    pub fn write_slice<T: ExecPod>(&mut self, data: &[T]) -> Result<(), ExecError> {
        let nbytes = std::mem::size_of_val(data);
        if nbytes > self.inner.logical_bytes {
            return Err(ExecError::InvalidConfig(format!(
                "VulkanBuffer write {nbytes}B exceeds logical capacity {}B",
                self.inner.logical_bytes
            )));
        }
        if nbytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.inner.mapped, nbytes);
            }
        }
        Ok(())
    }

    pub fn read_vec<T: ExecPod>(&self, count: usize) -> Result<Vec<T>, ExecError> {
        let nbytes = count.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| {
            ExecError::InvalidConfig("VulkanBuffer read_vec size overflow".into())
        })?;
        if nbytes > self.inner.logical_bytes {
            return Err(ExecError::InvalidConfig(format!(
                "VulkanBuffer read {nbytes}B exceeds logical capacity {}B",
                self.inner.logical_bytes
            )));
        }
        let mut out = vec![T::default(); count];
        if nbytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(self.inner.mapped, out.as_mut_ptr().cast::<u8>(), nbytes);
            }
        }
        Ok(out)
    }
}

impl GpuBuffer for VulkanBuffer {
    fn device_address(&self) -> u64 {
        self.inner.device_address
    }

    fn logical_bytes(&self) -> usize {
        self.inner.logical_bytes
    }

    fn retain_allocation(&self) -> RetainedAllocation {
        Arc::clone(&self.inner) as RetainedAllocation
    }
}

/// Generic RAII drop guard that runs cleanup on early error return and is
/// disarmed once ownership transfers to a long-lived struct.
struct ScopeGuard<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> ScopeGuard<F> {
    fn new(f: F) -> Self {
        Self(Some(f))
    }

    fn disarm(mut self) {
        self.0 = None;
    }
}

impl<F: FnOnce()> Drop for ScopeGuard<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

struct VulkanPipelineHandle {
    state: Arc<VulkanDeviceState>,
    shader_module: VkShaderModule,
    pipeline_layout: VkPipelineLayout,
    pipeline: VkPipeline,
}

unsafe impl Send for VulkanPipelineHandle {}
unsafe impl Sync for VulkanPipelineHandle {}

impl Drop for VulkanPipelineHandle {
    fn drop(&mut self) {
        unsafe {
            if self.pipeline != 0 {
                (self.state.destroy_pipeline)(self.state.device, self.pipeline, ptr::null());
            }
            if self.pipeline_layout != 0 {
                (self.state.destroy_pipeline_layout)(
                    self.state.device,
                    self.pipeline_layout,
                    ptr::null(),
                );
            }
            if self.shader_module != 0 {
                (self.state.destroy_shader_module)(
                    self.state.device,
                    self.shader_module,
                    ptr::null(),
                );
            }
        }
    }
}

/// Compiled Vulkan compute pipeline built directly from a [`SpirvModule`].
pub struct VulkanLoadedKernel {
    handle: Arc<VulkanPipelineHandle>,
    pub module: SpirvModule,
}

unsafe impl Send for VulkanLoadedKernel {}
unsafe impl Sync for VulkanLoadedKernel {}

/// Pre-recorded reusable `VkCommandBuffer` + `VkQueryPool` for GPU-timestamped
/// dispatch replay.
/// One dispatch in a multi-kernel pre-recorded Vulkan command buffer.
pub struct VulkanGraphDispatch<'a> {
    pub kernel: &'a VulkanLoadedKernel,
    pub grid: [u32; 3],
    pub push_constants: &'a VulkanPushConstants,
    /// Insert a compute-to-compute memory barrier before this dispatch when it
    /// consumes buffers written by an earlier dispatch.
    pub barrier_before: bool,
}

struct RecordedDispatchHandles {
    cmd_buf: VkCommandBuffer,
    query_pool: VkQueryPool,
}

// SAFETY: `VkCommandBuffer` and `VkQueryPool` are opaque Vulkan handles whose
// in-flight submission, completion wait, and timestamp readback are serialized
// by the enclosing `Mutex<RecordedDispatchHandles>`.
unsafe impl Send for RecordedDispatchHandles {}

pub struct VulkanRecordedDispatch {
    state: Arc<VulkanDeviceState>,
    /// Guards exclusive in-flight use of the reusable (non-`SIMULTANEOUS_USE`)
    /// `VkCommandBuffer` and its `VkQueryPool` through submission, completion
    /// wait, and timestamp readback.
    handles: Mutex<RecordedDispatchHandles>,
    iters: u32,
    /// Retains `VkPipeline` / `VkPipelineLayout` / `VkShaderModule` handles
    /// bound by `cmd_buf` until after `Drop::drop` frees `cmd_buf`.
    _pipelines: Vec<Arc<VulkanPipelineHandle>>,
    /// Retains every BDA `VulkanBuffer` referenced by recorded push constants
    /// until after `Drop::drop` frees `cmd_buf`.
    _allocations: Vec<RetainedAllocation>,
}

impl VulkanRecordedDispatch {
    /// Submit the pre-recorded command buffer, wait for completion, and return
    /// mean GPU-side nanoseconds per dispatch from `vkCmdWriteTimestamp`.
    pub fn submit_timed(&self) -> Result<f64, ExecError> {
        let handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &handles.cmd_buf,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        unsafe {
            self.state.submit_and_wait_idle(&submit)?;
        }
        let mut timestamps = [0u64; 2];
        unsafe {
            vk_check(
                (self.state.get_query_pool_results)(
                    self.state.device,
                    handles.query_pool,
                    0,
                    2,
                    std::mem::size_of_val(&timestamps),
                    timestamps.as_mut_ptr().cast::<c_void>(),
                    std::mem::size_of::<u64>() as VkDeviceSize,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                ),
                "vkGetQueryPoolResults",
            )?;
        }
        let delta_ticks = timestamps[1].saturating_sub(timestamps[0]);
        let total_ns = (delta_ticks as f64) * f64::from(self.state.info.timestamp_period_ns);
        Ok(total_ns / f64::from(self.iters))
    }
}

impl Drop for VulkanRecordedDispatch {
    fn drop(&mut self) {
        let handles = self.handles.get_mut().unwrap_or_else(|e| e.into_inner());
        unsafe {
            if handles.query_pool != 0 {
                (self.state.destroy_query_pool)(
                    self.state.device,
                    handles.query_pool,
                    ptr::null(),
                );
            }
            if !handles.cmd_buf.is_null() {
                let command_pool = self
                    .state
                    .command_pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                (self.state.free_command_buffers)(
                    self.state.device,
                    *command_pool,
                    1,
                    &handles.cmd_buf,
                );
            }
        }
    }
}

/// Zero-intermediary live Vulkan 1.3 direct execution runner.
pub struct VulkanDirectRunner {
    state: Arc<VulkanDeviceState>,
}

impl VulkanDirectRunner {
    /// Dynamically load `libvulkan.so.1` / `libvulkan.so` (or macOS Vulkan loader),
    /// create a Vulkan 1.3 device with BDA + optional `VK_EXT_pipeline_robustness`
    /// (`DISABLED`), and open a compute queue.
    pub fn open() -> Result<Self, ExecError> {
        let candidates: &[&str] = if cfg!(target_os = "macos") {
            &["libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"]
        } else if cfg!(target_os = "windows") {
            &["vulkan-1.dll"]
        } else {
            &["libvulkan.so.1", "libvulkan.so"]
        };

        let mut last_err = String::new();
        let mut loaded_lib: Option<Library> = None;
        for name in candidates {
            match unsafe { Library::new(name) } {
                Ok(lib) => {
                    loaded_lib = Some(lib);
                    break;
                }
                Err(e) => {
                    last_err = format!("{name}: {e}");
                }
            }
        }
        let lib = loaded_lib.ok_or_else(|| {
            ExecError::DriverUnavailable(format!(
                "failed to dynamically load Vulkan loader ({last_err})"
            ))
        })?;

        let get_instance_proc_addr: PfnVkGetInstanceProcAddr = unsafe {
            *lib.get::<PfnVkGetInstanceProcAddr>(b"vkGetInstanceProcAddr\0")
                .map_err(|e| {
                    ExecError::DriverUnavailable(format!("missing vkGetInstanceProcAddr: {e}"))
                })?
        };

        let create_instance: PfnVkCreateInstance =
            unsafe { load_instance_fn(get_instance_proc_addr, ptr::null_mut(), b"vkCreateInstance\0")? };

        let app_name = CString::new("seismic-exec").expect("static");
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: 1,
            p_engine_name: app_name.as_ptr(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_3,
        };
        let inst_ci = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: VkInstance = ptr::null_mut();
        vk_check(
            unsafe { create_instance(&inst_ci, ptr::null(), &mut instance) },
            "vkCreateInstance",
        )?;

        let destroy_instance: PfnVkDestroyInstance =
            unsafe { load_instance_fn(get_instance_proc_addr, instance, b"vkDestroyInstance\0")? };
        let instance_guard = ScopeGuard::new(|| unsafe {
            destroy_instance(instance, ptr::null());
        });
        let enumerate_phys: PfnVkEnumeratePhysicalDevices = unsafe {
            load_instance_fn(
                get_instance_proc_addr,
                instance,
                b"vkEnumeratePhysicalDevices\0",
            )?
        };
        let get_props: PfnVkGetPhysicalDeviceProperties = unsafe {
            load_instance_fn(
                get_instance_proc_addr,
                instance,
                b"vkGetPhysicalDeviceProperties\0",
            )?
        };
        let get_mem_props: PfnVkGetPhysicalDeviceMemoryProperties = unsafe {
            load_instance_fn(
                get_instance_proc_addr,
                instance,
                b"vkGetPhysicalDeviceMemoryProperties\0",
            )?
        };
        let get_qfam_props: PfnVkGetPhysicalDeviceQueueFamilyProperties = unsafe {
            load_instance_fn(
                get_instance_proc_addr,
                instance,
                b"vkGetPhysicalDeviceQueueFamilyProperties\0",
            )?
        };
        let enum_dev_exts: PfnVkEnumerateDeviceExtensionProperties = unsafe {
            load_instance_fn(
                get_instance_proc_addr,
                instance,
                b"vkEnumerateDeviceExtensionProperties\0",
            )?
        };
        let get_features2: PfnVkGetPhysicalDeviceFeatures2 = unsafe {
            load_instance_fn(
                get_instance_proc_addr,
                instance,
                b"vkGetPhysicalDeviceFeatures2\0",
            )?
        };
        let create_device: PfnVkCreateDevice =
            unsafe { load_instance_fn(get_instance_proc_addr, instance, b"vkCreateDevice\0")? };
        let get_device_proc_addr: PfnVkGetDeviceProcAddr = unsafe {
            load_instance_fn(get_instance_proc_addr, instance, b"vkGetDeviceProcAddr\0")?
        };

        let mut phys_count = 0u32;
        vk_check(
            unsafe { enumerate_phys(instance, &mut phys_count, ptr::null_mut()) },
            "vkEnumeratePhysicalDevices(count)",
        )?;
        if phys_count == 0 {
            return Err(ExecError::DriverUnavailable(
                "no Vulkan physical devices found".into(),
            ));
        }
        let mut phys_devs = vec![ptr::null_mut(); phys_count as usize];
        vk_check(
            unsafe { enumerate_phys(instance, &mut phys_count, phys_devs.as_mut_ptr()) },
            "vkEnumeratePhysicalDevices",
        )?;

        // Pick the best compute-capable GPU (preferring discrete GPU).
        let mut chosen: Option<(VkPhysicalDevice, VkPhysicalDeviceProperties, u32)> = None;
        for &pdev in &phys_devs {
            let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
            unsafe { get_props(pdev, &mut props) };
            let mut qcount = 0u32;
            unsafe { get_qfam_props(pdev, &mut qcount, ptr::null_mut()) };
            let mut qprops = vec![unsafe { std::mem::zeroed::<VkQueueFamilyProperties>() }; qcount as usize];
            unsafe { get_qfam_props(pdev, &mut qcount, qprops.as_mut_ptr()) };
            let Some(qfam) = qprops
                .iter()
                .position(|q| (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)
            else {
                continue;
            };
            let is_better = match &chosen {
                None => true,
                Some((_, cur_props, _)) => {
                    props.device_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                        && cur_props.device_type != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                }
            };
            if is_better {
                chosen = Some((pdev, props, qfam as u32));
            }
        }
        let Some((pdev, props, compute_qfam)) = chosen else {
            return Err(ExecError::DriverUnavailable(
                "no compute-capable Vulkan physical device found".into(),
            ));
        };

        // Enumerate device extensions.
        let mut ext_count = 0u32;
        vk_check(
            unsafe { enum_dev_exts(pdev, ptr::null(), &mut ext_count, ptr::null_mut()) },
            "vkEnumerateDeviceExtensionProperties(count)",
        )?;
        let mut exts = vec![unsafe { std::mem::zeroed::<VkExtensionProperties>() }; ext_count as usize];
        vk_check(
            unsafe { enum_dev_exts(pdev, ptr::null(), &mut ext_count, exts.as_mut_ptr()) },
            "vkEnumerateDeviceExtensionProperties",
        )?;
        let has_ext = |target: &str| {
            exts.iter().any(|e| {
                let c = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                c.to_str() == Ok(target)
            })
        };

        let has_pipeline_robustness = has_ext("VK_EXT_pipeline_robustness");
        let has_maximal_reconvergence = has_ext("VK_KHR_shader_maximal_reconvergence");
        let has_coop_mat = has_ext("VK_KHR_cooperative_matrix");

        // Query supported Vulkan 1.1 / 1.2 / 1.3 / extension features.
        let mut q_robust = VkPhysicalDevicePipelineRobustnessFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT,
            p_next: ptr::null_mut(),
            pipeline_robustness: VK_FALSE,
        };
        let mut q_reconv = VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
            p_next: ptr::null_mut(),
            shader_maximal_reconvergence: VK_FALSE,
        };
        let mut q_coop_mat = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            p_next: ptr::null_mut(),
            cooperative_matrix: VK_FALSE,
            cooperative_matrix_robust_buffer_access: VK_FALSE,
        };
        let mut q_vk13 = VkPhysicalDeviceVulkan13Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            p_next: ptr::null_mut(),
            flags: [VK_FALSE; 15],
        };
        let mut q_vk12 = VkPhysicalDeviceVulkan12Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            p_next: (&mut q_vk13 as *mut VkPhysicalDeviceVulkan13Features).cast::<c_void>(),
            flags: [VK_FALSE; 47],
        };
        let mut q_vk11 = VkPhysicalDeviceVulkan11Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            p_next: (&mut q_vk12 as *mut VkPhysicalDeviceVulkan12Features).cast::<c_void>(),
            flags: [VK_FALSE; 12],
        };
        if has_pipeline_robustness {
            q_robust.p_next = q_vk13.p_next;
            q_vk13.p_next = (&mut q_robust as *mut VkPhysicalDevicePipelineRobustnessFeaturesEXT)
                .cast::<c_void>();
        }
        if has_maximal_reconvergence {
            q_reconv.p_next = q_vk13.p_next;
            q_vk13.p_next =
                (&mut q_reconv as *mut VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR)
                    .cast::<c_void>();
        }
        if has_coop_mat {
            q_coop_mat.p_next = q_vk13.p_next;
            q_vk13.p_next = (&mut q_coop_mat as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR)
                .cast::<c_void>();
        }
        let mut q_feat2 = VkPhysicalDeviceFeatures2 {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            p_next: (&mut q_vk11 as *mut VkPhysicalDeviceVulkan11Features).cast::<c_void>(),
            features: VkPhysicalDeviceFeatures {
                flags: [VK_FALSE; 55],
            },
        };
        unsafe { get_features2(pdev, &mut q_feat2) };

        if q_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_BUFFER_DEVICE_ADDRESS] == VK_FALSE {
            return Err(ExecError::DriverUnavailable(
                "Vulkan device does not support bufferDeviceAddress (VK_KHR_buffer_device_address)".into(),
            ));
        }

        // Enable exact required features.
        let mut en_core = VkPhysicalDeviceFeatures {
            flags: [VK_FALSE; 55],
        };
        en_core.flags[VkPhysicalDeviceFeatures::IDX_SHADER_INT64] =
            q_feat2.features.flags[VkPhysicalDeviceFeatures::IDX_SHADER_INT64];
        en_core.flags[VkPhysicalDeviceFeatures::IDX_SHADER_INT16] =
            q_feat2.features.flags[VkPhysicalDeviceFeatures::IDX_SHADER_INT16];

        let mut en_vk11 = VkPhysicalDeviceVulkan11Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            p_next: ptr::null_mut(),
            flags: [VK_FALSE; 12],
        };
        en_vk11.flags[VkPhysicalDeviceVulkan11Features::IDX_STORAGE_BUFFER_16BIT_ACCESS] =
            q_vk11.flags[VkPhysicalDeviceVulkan11Features::IDX_STORAGE_BUFFER_16BIT_ACCESS];
        en_vk11.flags
            [VkPhysicalDeviceVulkan11Features::IDX_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS] =
            q_vk11.flags
                [VkPhysicalDeviceVulkan11Features::IDX_UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS];

        let mut en_vk12 = VkPhysicalDeviceVulkan12Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            p_next: ptr::null_mut(),
            flags: [VK_FALSE; 47],
        };
        en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_BUFFER_DEVICE_ADDRESS] = VK_TRUE;
        en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_VULKAN_MEMORY_MODEL] =
            q_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_VULKAN_MEMORY_MODEL];
        en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_VULKAN_MEMORY_MODEL_DEVICE_SCOPE] =
            q_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_VULKAN_MEMORY_MODEL_DEVICE_SCOPE];
        en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_FLOAT16] =
            q_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_FLOAT16];
        en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_INT8] =
            q_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_INT8];
        en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_BUFFER_INT64_ATOMICS] =
            q_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_BUFFER_INT64_ATOMICS];

        let mut en_vk13 = VkPhysicalDeviceVulkan13Features {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            p_next: ptr::null_mut(),
            flags: [VK_FALSE; 15],
        };
        let subgroup_size_control =
            q_vk13.flags[VkPhysicalDeviceVulkan13Features::IDX_SUBGROUP_SIZE_CONTROL] == VK_TRUE;
        if subgroup_size_control {
            en_vk13.flags[VkPhysicalDeviceVulkan13Features::IDX_SUBGROUP_SIZE_CONTROL] = VK_TRUE;
        }
        let compute_full_subgroups =
            q_vk13.flags[VkPhysicalDeviceVulkan13Features::IDX_COMPUTE_FULL_SUBGROUPS] == VK_TRUE;
        if compute_full_subgroups {
            en_vk13.flags[VkPhysicalDeviceVulkan13Features::IDX_COMPUTE_FULL_SUBGROUPS] = VK_TRUE;
        }
        en_vk12.p_next = (&mut en_vk13 as *mut VkPhysicalDeviceVulkan13Features).cast::<c_void>();
        en_vk11.p_next = (&mut en_vk12 as *mut VkPhysicalDeviceVulkan12Features).cast::<c_void>();

        let mut enabled_ext_names: Vec<CString> = Vec::new();
        let enable_robustness = has_pipeline_robustness && q_robust.pipeline_robustness == VK_TRUE;
        let mut en_robust = VkPhysicalDevicePipelineRobustnessFeaturesEXT {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT,
            p_next: ptr::null_mut(),
            pipeline_robustness: VK_TRUE,
        };
        if enable_robustness {
            enabled_ext_names.push(CString::new("VK_EXT_pipeline_robustness").expect("static"));
            en_robust.p_next = en_vk13.p_next;
            en_vk13.p_next = (&mut en_robust
                as *mut VkPhysicalDevicePipelineRobustnessFeaturesEXT)
                .cast::<c_void>();
        }

        let enable_reconv =
            has_maximal_reconvergence && q_reconv.shader_maximal_reconvergence == VK_TRUE;
        let mut en_reconv = VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
            p_next: ptr::null_mut(),
            shader_maximal_reconvergence: VK_TRUE,
        };
        if enable_reconv {
            enabled_ext_names
                .push(CString::new("VK_KHR_shader_maximal_reconvergence").expect("static"));
            en_reconv.p_next = en_vk13.p_next;
            en_vk13.p_next = (&mut en_reconv
                as *mut VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR)
                .cast::<c_void>();
        }

        let enable_coop_mat = has_coop_mat && q_coop_mat.cooperative_matrix == VK_TRUE;
        let mut en_coop_mat = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            p_next: ptr::null_mut(),
            cooperative_matrix: VK_TRUE,
            cooperative_matrix_robust_buffer_access: VK_FALSE,
        };
        if enable_coop_mat {
            enabled_ext_names
                .push(CString::new("VK_KHR_cooperative_matrix").expect("static"));
            en_coop_mat.p_next = en_vk13.p_next;
            en_vk13.p_next = (&mut en_coop_mat
                as *mut VkPhysicalDeviceCooperativeMatrixFeaturesKHR)
                .cast::<c_void>();
        }

        let ext_ptrs: Vec<*const c_char> = enabled_ext_names.iter().map(|s| s.as_ptr()).collect();
        let queue_prio = 1.0f32;
        let q_ci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: compute_qfam,
            queue_count: 1,
            p_queue_priorities: &queue_prio,
        };
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: (&en_vk11 as *const VkPhysicalDeviceVulkan11Features).cast::<c_void>(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &q_ci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: ext_ptrs.len() as u32,
            pp_enabled_extension_names: ext_ptrs.as_ptr(),
            p_enabled_features: &en_core,
        };
        let mut device: VkDevice = ptr::null_mut();
        vk_check(
            unsafe { create_device(pdev, &dev_ci, ptr::null(), &mut device) },
            "vkCreateDevice",
        )?;

        // Load device function pointers.
        let destroy_device: PfnVkDestroyDevice =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkDestroyDevice\0")? };
        let device_guard = ScopeGuard::new(|| unsafe {
            destroy_device(device, ptr::null());
        });
        let get_device_queue: PfnVkGetDeviceQueue =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkGetDeviceQueue\0")? };
        let create_buffer: PfnVkCreateBuffer =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCreateBuffer\0")? };
        let destroy_buffer: PfnVkDestroyBuffer =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkDestroyBuffer\0")? };
        let get_buffer_memory_requirements: PfnVkGetBufferMemoryRequirements = unsafe {
            load_device_fn(
                get_device_proc_addr,
                device,
                b"vkGetBufferMemoryRequirements\0",
            )?
        };
        let allocate_memory: PfnVkAllocateMemory =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkAllocateMemory\0")? };
        let free_memory: PfnVkFreeMemory =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkFreeMemory\0")? };
        let bind_buffer_memory: PfnVkBindBufferMemory =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkBindBufferMemory\0")? };
        let map_memory: PfnVkMapMemory =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkMapMemory\0")? };
        let unmap_memory: PfnVkUnmapMemory =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkUnmapMemory\0")? };
        let get_buffer_device_address: PfnVkGetBufferDeviceAddress = unsafe {
            load_device_fn(
                get_device_proc_addr,
                device,
                b"vkGetBufferDeviceAddress\0",
            )?
        };
        let create_shader_module: PfnVkCreateShaderModule =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCreateShaderModule\0")? };
        let destroy_shader_module: PfnVkDestroyShaderModule =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkDestroyShaderModule\0")? };
        let create_pipeline_layout: PfnVkCreatePipelineLayout =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCreatePipelineLayout\0")? };
        let destroy_pipeline_layout: PfnVkDestroyPipelineLayout =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkDestroyPipelineLayout\0")? };
        let create_compute_pipelines: PfnVkCreateComputePipelines = unsafe {
            load_device_fn(
                get_device_proc_addr,
                device,
                b"vkCreateComputePipelines\0",
            )?
        };
        let destroy_pipeline: PfnVkDestroyPipeline =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkDestroyPipeline\0")? };
        let create_command_pool: PfnVkCreateCommandPool =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCreateCommandPool\0")? };
        let destroy_command_pool: PfnVkDestroyCommandPool =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkDestroyCommandPool\0")? };
        let allocate_command_buffers: PfnVkAllocateCommandBuffers = unsafe {
            load_device_fn(
                get_device_proc_addr,
                device,
                b"vkAllocateCommandBuffers\0",
            )?
        };
        let free_command_buffers: PfnVkFreeCommandBuffers =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkFreeCommandBuffers\0")? };
        let begin_command_buffer: PfnVkBeginCommandBuffer =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkBeginCommandBuffer\0")? };
        let end_command_buffer: PfnVkEndCommandBuffer =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkEndCommandBuffer\0")? };
        let create_query_pool: PfnVkCreateQueryPool =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCreateQueryPool\0")? };
        let destroy_query_pool: PfnVkDestroyQueryPool =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkDestroyQueryPool\0")? };
        let get_query_pool_results: PfnVkGetQueryPoolResults =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkGetQueryPoolResults\0")? };
        let cmd_reset_query_pool: PfnVkCmdResetQueryPool =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCmdResetQueryPool\0")? };
        let cmd_write_timestamp: PfnVkCmdWriteTimestamp =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCmdWriteTimestamp\0")? };
        let cmd_bind_pipeline: PfnVkCmdBindPipeline =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCmdBindPipeline\0")? };
        let cmd_push_constants: PfnVkCmdPushConstants =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCmdPushConstants\0")? };
        let cmd_dispatch: PfnVkCmdDispatch =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCmdDispatch\0")? };
        let cmd_pipeline_barrier: PfnVkCmdPipelineBarrier =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkCmdPipelineBarrier\0")? };
        let queue_submit: PfnVkQueueSubmit =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkQueueSubmit\0")? };
        let queue_wait_idle: PfnVkQueueWaitIdle =
            unsafe { load_device_fn(get_device_proc_addr, device, b"vkQueueWaitIdle\0")? };

        let mut queue: VkQueue = ptr::null_mut();
        unsafe { get_device_queue(device, compute_qfam, 0, &mut queue) };

        let pool_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: compute_qfam,
        };
        let mut command_pool: VkCommandPool = 0;
        vk_check(
            unsafe { create_command_pool(device, &pool_ci, ptr::null(), &mut command_pool) },
            "vkCreateCommandPool",
        )?;

        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe { get_mem_props(pdev, &mut mem_props) };

        let dev_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        let vk_major = (props.api_version >> 22) & 0x7f;
        let vk_minor = (props.api_version >> 12) & 0x3ff;
        let max_spirv_version = if vk_major > 1 || (vk_major == 1 && vk_minor >= 3) {
            (1, 6)
        } else {
            (1, 5)
        };
        let info = VulkanDeviceInfo {
            name: dev_name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            api_version: props.api_version,
            max_spirv_version,
            compute_queue_family: compute_qfam,
            timestamp_period_ns: props.limits.timestamp_period,
            pipeline_robustness_disabled: enable_robustness,
            subgroup_size_control,
            compute_full_subgroups,
            maximal_reconvergence: enable_reconv,
            cooperative_matrix: enable_coop_mat,
            shader_float16: en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_FLOAT16]
                == VK_TRUE,
            shader_int8: en_vk12.flags[VkPhysicalDeviceVulkan12Features::IDX_SHADER_INT8]
                == VK_TRUE,
            shader_int16: en_core.flags[VkPhysicalDeviceFeatures::IDX_SHADER_INT16] == VK_TRUE,
            shader_int64: en_core.flags[VkPhysicalDeviceFeatures::IDX_SHADER_INT64] == VK_TRUE,
            shader_int64_atomics: en_vk12.flags
                [VkPhysicalDeviceVulkan12Features::IDX_SHADER_BUFFER_INT64_ATOMICS]
                == VK_TRUE,
            max_compute_shared_memory_size: props.limits.max_compute_shared_memory_size,
            max_push_constants_size: props.limits.max_push_constants_size,
        };

        device_guard.disarm();
        instance_guard.disarm();

        Ok(Self {
            state: Arc::new(VulkanDeviceState {
                _lib: lib,
                instance,
                device,
                queue: Mutex::new(queue),
                command_pool: Mutex::new(command_pool),
                mem_props,
                info,
                destroy_instance,
                destroy_device,
                create_buffer,
                destroy_buffer,
                get_buffer_memory_requirements,
                allocate_memory,
                free_memory,
                bind_buffer_memory,
                map_memory,
                unmap_memory,
                get_buffer_device_address,
                create_shader_module,
                destroy_shader_module,
                create_pipeline_layout,
                destroy_pipeline_layout,
                create_compute_pipelines,
                destroy_pipeline,
                destroy_command_pool,
                allocate_command_buffers,
                free_command_buffers,
                begin_command_buffer,
                end_command_buffer,
                create_query_pool,
                destroy_query_pool,
                get_query_pool_results,
                cmd_reset_query_pool,
                cmd_write_timestamp,
                cmd_bind_pipeline,
                cmd_push_constants,
                cmd_dispatch,
                cmd_pipeline_barrier,
                queue_submit,
                queue_wait_idle,
            }),
        })
    }

    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.state.info
    }

    pub fn floor_spec(&self) -> HardwareFloorSpec {
        vulkan_floor_spec(&self.state.info.name)
    }

    /// Allocate a host-coherent, BDA-addressable `VkBuffer` (`VkDeviceAddress`).
    pub fn alloc_buffer(&self, byte_len: usize) -> Result<VulkanBuffer, ExecError> {
        let alloc_bytes = byte_len.max(16) as VkDeviceSize;
        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_bytes,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
                | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        vk_check(
            unsafe { (self.state.create_buffer)(self.state.device, &buf_ci, ptr::null(), &mut buffer) },
            "vkCreateBuffer",
        )?;
        let buffer_guard = ScopeGuard::new(|| unsafe {
            (self.state.destroy_buffer)(self.state.device, buffer, ptr::null());
        });

        let mut reqs = VkMemoryRequirements {
            size: 0,
            alignment: 0,
            memory_type_bits: 0,
        };
        unsafe { (self.state.get_buffer_memory_requirements)(self.state.device, buffer, &mut reqs) };

        let host_coherent =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let device_local_host_coherent = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | host_coherent;

        let mut preferred_mem_type = None;
        let mut fallback_mem_type = None;
        for idx in 0..self.state.mem_props.memory_type_count {
            let bit = 1u32 << idx;
            if (reqs.memory_type_bits & bit) == 0 {
                continue;
            }
            let flags = self.state.mem_props.memory_types[idx as usize].property_flags;
            if preferred_mem_type.is_none()
                && (flags & device_local_host_coherent) == device_local_host_coherent
            {
                preferred_mem_type = Some(idx);
            }
            if fallback_mem_type.is_none() && (flags & host_coherent) == host_coherent {
                fallback_mem_type = Some(idx);
            }
        }

        let alloc_flags = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let mut candidates = [None, None];
        let mut cand_len = 0usize;
        if let Some(idx) = preferred_mem_type {
            candidates[cand_len] = Some(idx);
            cand_len += 1;
        }
        if let Some(idx) = fallback_mem_type {
            if Some(idx) != preferred_mem_type {
                candidates[cand_len] = Some(idx);
                cand_len += 1;
            }
        }
        if cand_len == 0 {
            return Err(ExecError::VulkanDriver {
                op: "find_memory_type",
                code: -1,
                desc: "no HOST_VISIBLE | HOST_COHERENT memory type found for BDA buffer".into(),
            });
        }

        let mut memory: VkDeviceMemory = 0;
        let mut last_err = None;
        for memory_type_index in candidates[..cand_len].iter().flatten().copied() {
            let alloc_info = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: (&alloc_flags as *const VkMemoryAllocateFlagsInfo).cast::<c_void>(),
                allocation_size: reqs.size,
                memory_type_index,
            };
            match vk_check(
                unsafe {
                    (self.state.allocate_memory)(
                        self.state.device,
                        &alloc_info,
                        ptr::null(),
                        &mut memory,
                    )
                },
                "vkAllocateMemory",
            ) {
                Ok(()) => {
                    last_err = None;
                    break;
                }
                Err(e) => {
                    last_err = Some(e);
                }
            }
        }
        if let Some(e) = last_err {
            return Err(e);
        }
        // Destroy buffer before freeing its paired memory on any subsequent error.
        buffer_guard.disarm();
        let buf_mem_guard = ScopeGuard::new(|| unsafe {
            (self.state.destroy_buffer)(self.state.device, buffer, ptr::null());
            (self.state.free_memory)(self.state.device, memory, ptr::null());
        });

        vk_check(
            unsafe { (self.state.bind_buffer_memory)(self.state.device, buffer, memory, 0) },
            "vkBindBufferMemory",
        )?;

        let mut mapped_ptr: *mut c_void = ptr::null_mut();
        vk_check(
            unsafe {
                (self.state.map_memory)(
                    self.state.device,
                    memory,
                    0,
                    VK_WHOLE_SIZE,
                    0,
                    &mut mapped_ptr,
                )
            },
            "vkMapMemory",
        )?;

        let bda_info = VkBufferDeviceAddressInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: ptr::null(),
            buffer,
        };
        let device_address =
            unsafe { (self.state.get_buffer_device_address)(self.state.device, &bda_info) };

        buf_mem_guard.disarm();

        Ok(VulkanBuffer {
            inner: Arc::new(VulkanBufferInner {
                state: Arc::clone(&self.state),
                buffer,
                memory,
                device_address,
                mapped: mapped_ptr.cast::<u8>(),
                logical_bytes: byte_len,
            }),
        })
    }

    pub fn upload_slice<T: ExecPod>(&self, data: &[T]) -> Result<VulkanBuffer, ExecError> {
        let mut buf = self.alloc_buffer(std::mem::size_of_val(data))?;
        buf.write_slice(data)?;
        Ok(buf)
    }

    /// Load emitted SPIR-V 1.6 words directly via `vkCreateShaderModule` and
    /// create a compute pipeline (with `VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT`
    /// and `VK_EXT_subgroup_size_control` when supported).
    pub fn load_spirv(
        &self,
        module: SpirvModule,
        spirv_emit_ns: f64,
    ) -> Result<(VulkanLoadedKernel, CompileTiming), ExecError> {
        check_push_constant_ceiling(
            module.push_constant_bytes as usize,
            self.state.info.max_push_constants_size,
        )?;
        let t_mod = Instant::now();
        let sm_ci = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: module.words.len() * std::mem::size_of::<u32>(),
            p_code: module.words.as_ptr(),
        };
        let mut shader_module: VkShaderModule = 0;
        vk_check(
            unsafe {
                (self.state.create_shader_module)(
                    self.state.device,
                    &sm_ci,
                    ptr::null(),
                    &mut shader_module,
                )
            },
            "vkCreateShaderModule",
        )?;
        let shader_guard = ScopeGuard::new(|| unsafe {
            (self.state.destroy_shader_module)(self.state.device, shader_module, ptr::null());
        });
        let shader_mod_ns = t_mod.elapsed().as_secs_f64() * 1e9;

        let t_pipe = Instant::now();
        let pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: module.push_constant_bytes,
        };
        let pl_ci = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: 0,
            p_set_layouts: ptr::null(),
            push_constant_range_count: u32::from(module.push_constant_bytes > 0),
            p_push_constant_ranges: if module.push_constant_bytes > 0 {
                &pc_range
            } else {
                ptr::null()
            },
        };
        let mut pipeline_layout: VkPipelineLayout = 0;
        vk_check(
            unsafe {
                (self.state.create_pipeline_layout)(
                    self.state.device,
                    &pl_ci,
                    ptr::null(),
                    &mut pipeline_layout,
                )
            },
            "vkCreatePipelineLayout",
        )?;
        let layout_guard = ScopeGuard::new(|| unsafe {
            (self.state.destroy_pipeline_layout)(self.state.device, pipeline_layout, ptr::null());
        });

        let entry_c = CString::new(module.entry_point.as_str()).map_err(|_| {
            ExecError::Abi(format!(
                "SPIR-V entry point `{}` contains NUL byte",
                module.entry_point
            ))
        })?;

        use seismic_lang::device::SubgroupStageMode;
        let pin = module.subgroup_mode.required_width();
        let modern = module.words[1] >= seismic_codegen::spirv::SPIRV_VERSION_1_6;
        let mut stage_flags = 0;
        let full = match module.subgroup_mode {
            SubgroupStageMode::DeviceDefault => false,
            SubgroupStageMode::Varying { require_full_subgroups } => {
                if !modern {
                    return Err(ExecError::Abi("runner has no legacy varying-width contract".into()));
                }
                if require_full_subgroups {
                    return Err(ExecError::Abi("runner lacks enumerated maximum subgroup width".into()));
                }
                false
            }
            SubgroupStageMode::Pinned { size, require_full_subgroups } => {
                if !self.state.info.subgroup_size_control || !size.is_power_of_two()
                    || (require_full_subgroups && !module.local_size[0].is_multiple_of(size))
                {
                    return Err(ExecError::Abi(format!("cannot establish requested width {size}")));
                }
                require_full_subgroups
            }
        };
        if full && !modern {
            if !self.state.info.compute_full_subgroups {
                return Err(ExecError::Abi("cannot require full subgroups".into()));
            }
            stage_flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        }
        let mut sg_ci = pin.map(|required_subgroup_size| VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            p_next: ptr::null_mut(),
            required_subgroup_size,
        });
        let stage_p_next = sg_ci.as_mut().map_or(ptr::null(), |info|
            (info as *mut VkPipelineShaderStageRequiredSubgroupSizeCreateInfo).cast::<c_void>()
        );

        let robustness_ci = VkPipelineRobustnessCreateInfoEXT {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT,
            p_next: ptr::null(),
            storage_buffers: VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
            uniform_buffers: VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
            vertex_inputs: VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
            images: VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DEVICE_DEFAULT_EXT,
        };
        let pipe_p_next = if self.state.info.pipeline_robustness_disabled {
            (&robustness_ci as *const VkPipelineRobustnessCreateInfoEXT).cast::<c_void>()
        } else {
            ptr::null()
        };

        let cp_ci = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: pipe_p_next,
            flags: 0,
            stage: VkPipelineShaderStageCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                p_next: stage_p_next,
                flags: stage_flags,
                stage: VK_SHADER_STAGE_COMPUTE_BIT,
                module: shader_module,
                p_name: entry_c.as_ptr(),
                p_specialization_info: ptr::null(),
            },
            layout: pipeline_layout,
            base_pipeline_handle: 0,
            base_pipeline_index: -1,
        };
        let mut pipeline: VkPipeline = 0;
        vk_check(
            unsafe {
                (self.state.create_compute_pipelines)(
                    self.state.device,
                    0,
                    1,
                    &cp_ci,
                    ptr::null(),
                    &mut pipeline,
                )
            },
            "vkCreateComputePipelines",
        )?;
        let pipe_ns = t_pipe.elapsed().as_secs_f64() * 1e9;

        layout_guard.disarm();
        shader_guard.disarm();

        let loaded = VulkanLoadedKernel {
            handle: Arc::new(VulkanPipelineHandle {
                state: Arc::clone(&self.state),
                shader_module,
                pipeline_layout,
                pipeline,
            }),
            module,
        };
        let timing = CompileTiming {
            ptx_emit_ns: spirv_emit_ns,
            ptxas_ns: shader_mod_ns,
            module_load_ns: pipe_ns,
        };
        Ok((loaded, timing))
    }

    /// Pack [`BindArgs`] into a 16-byte-aligned host-visible BDA argument block
    /// `[buf[0..N], scalar_results=0, words[0..W]]` and return the fixed 16-byte
    /// push constant `[arguments_addr, 0u64]` retaining both the argument block
    /// and all bound user buffers.
    pub fn pack_direct_launch_args(
        &self,
        args: &BindArgs,
        module: &SpirvModule,
    ) -> Result<VulkanPushConstants, ExecError> {
        if module.push_constant_bytes != 16 {
            return Err(ExecError::Abi(format!(
                "Vulkan DirectLaunchAbi requires push_constant_bytes == 16, got {}B",
                module.push_constant_bytes
            )));
        }
        if module.abi.buffer_count == 0 && module.abi.word_count == 0 {
            return Ok(VulkanPushConstants::empty());
        }
        let mut words = pack_direct_launch_arg_words(args, module.abi, &module.entry_point)?;
        if words.len() < 2 {
            // Ensure at least 16 bytes for the host-visible BDA argument block.
            words.resize(2, 0);
        }
        let arg_buf = self.upload_slice(&words)?;
        let mut allocations = args.retained_allocations();
        allocations.push(arg_buf.retain_allocation());
        Ok(VulkanPushConstants::from_arg_block(
            arg_buf.device_address(),
            0,
            allocations,
        ))
    }

    /// Pre-record a reusable `VkCommandBuffer` with `vkCmdWriteTimestamp` GPU
    /// timing around `iters` dispatches of `kernel`.
    pub fn record_dispatch(
        &self,
        kernel: &VulkanLoadedKernel,
        grid: [u32; 3],
        push_constants: &VulkanPushConstants,
        iters: u32,
    ) -> Result<VulkanRecordedDispatch, ExecError> {
        let op = VulkanGraphDispatch {
            kernel,
            grid,
            push_constants,
            barrier_before: false,
        };
        self.record_graph_dispatches(std::slice::from_ref(&op), iters)
    }

    /// Pre-record a multi-kernel sequence into ONE reusable `VkCommandBuffer`
    /// with `vkCmdWriteTimestamp` GPU timing around `iters` full replays.
    pub fn record_graph_dispatches(
        &self,
        ops: &[VulkanGraphDispatch<'_>],
        iters: u32,
    ) -> Result<VulkanRecordedDispatch, ExecError> {
        if ops.is_empty() || iters == 0 {
            return Err(ExecError::InvalidConfig(format!(
                "invalid Vulkan graph dispatch config: ops={}, iters={iters}",
                ops.len()
            )));
        }
        for op in ops {
            if op.grid.contains(&0) {
                return Err(ExecError::InvalidConfig(format!(
                    "invalid Vulkan dispatch grid: {:?}",
                    op.grid
                )));
            }
            if op.push_constants.len() != op.kernel.module.push_constant_bytes as usize {
                return Err(ExecError::Abi(format!(
                    "push_constants length {}B != module.push_constant_bytes {}B",
                    op.push_constants.len(),
                    op.kernel.module.push_constant_bytes
                )));
            }
            check_push_constant_ceiling(
                op.push_constants.len(),
                self.state.info.max_push_constants_size,
            )?;
        }

        let qp_ci = VkQueryPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            query_type: VK_QUERY_TYPE_TIMESTAMP,
            query_count: 2,
            pipeline_statistics: 0,
        };
        let mut query_pool: VkQueryPool = 0;
        vk_check(
            unsafe {
                (self.state.create_query_pool)(
                    self.state.device,
                    &qp_ci,
                    ptr::null(),
                    &mut query_pool,
                )
            },
            "vkCreateQueryPool(TIMESTAMP)",
        )?;
        let qp_guard = ScopeGuard::new(|| unsafe {
            (self.state.destroy_query_pool)(self.state.device, query_pool, ptr::null());
        });

        let cmd_buf = {
            let command_pool = self
                .state
                .command_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let pool = *command_pool;
            let cb_ai = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: ptr::null(),
                command_pool: pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
            vk_check(
                unsafe {
                    (self.state.allocate_command_buffers)(self.state.device, &cb_ai, &mut cmd_buf)
                },
                "vkAllocateCommandBuffers",
            )?;
            let cb_guard = ScopeGuard::new(|| unsafe {
                (self.state.free_command_buffers)(self.state.device, pool, 1, &cmd_buf);
            });

            let begin_info = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: ptr::null(),
                // Reusable across sequential submissions; `SIMULTANEOUS_USE_BIT`
                // is intentionally 0 because `VulkanRecordedDispatch::handles`
                // enforces exclusive in-flight execution through completion.
                flags: 0,
                p_inheritance_info: ptr::null(),
            };
            unsafe {
                vk_check(
                    (self.state.begin_command_buffer)(cmd_buf, &begin_info),
                    "vkBeginCommandBuffer",
                )?;
                (self.state.cmd_reset_query_pool)(cmd_buf, query_pool, 0, 2);
                (self.state.cmd_write_timestamp)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    query_pool,
                    0,
                );
                let barrier = VkMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                for rep in 0..iters {
                    if rep > 0 {
                        (self.state.cmd_pipeline_barrier)(
                            cmd_buf,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0,
                            1,
                            &barrier,
                            0,
                            ptr::null(),
                            0,
                            ptr::null(),
                        );
                    }
                    for (op_idx, op) in ops.iter().enumerate() {
                        if op.barrier_before && (op_idx > 0 || rep > 0) {
                            (self.state.cmd_pipeline_barrier)(
                                cmd_buf,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                0,
                                1,
                                &barrier,
                                0,
                                ptr::null(),
                                0,
                                ptr::null(),
                            );
                        }
                        (self.state.cmd_bind_pipeline)(
                            cmd_buf,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            op.kernel.handle.pipeline,
                        );
                        if !op.push_constants.is_empty() {
                            let pc_bytes = op.push_constants.as_bytes();
                            (self.state.cmd_push_constants)(
                                cmd_buf,
                                op.kernel.handle.pipeline_layout,
                                VK_SHADER_STAGE_COMPUTE_BIT,
                                0,
                                pc_bytes.len() as u32,
                                pc_bytes.as_ptr().cast::<c_void>(),
                            );
                        }
                        (self.state.cmd_dispatch)(cmd_buf, op.grid[0], op.grid[1], op.grid[2]);
                    }
                }
                (self.state.cmd_write_timestamp)(
                    cmd_buf,
                    VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                    query_pool,
                    1,
                );
                vk_check((self.state.end_command_buffer)(cmd_buf), "vkEndCommandBuffer")?;
            }
            cb_guard.disarm();
            cmd_buf
        };

        let mut pipelines: Vec<Arc<VulkanPipelineHandle>> = Vec::with_capacity(ops.len());
        let mut allocations: Vec<RetainedAllocation> = Vec::new();
        for op in ops {
            if !pipelines.iter().any(|p| Arc::ptr_eq(p, &op.kernel.handle)) {
                pipelines.push(Arc::clone(&op.kernel.handle));
            }
            for alloc in op.push_constants.retained_allocations() {
                if !allocations.iter().any(|existing| Arc::ptr_eq(existing, alloc)) {
                    allocations.push(Arc::clone(alloc));
                }
            }
        }

        qp_guard.disarm();

        Ok(VulkanRecordedDispatch {
            state: Arc::clone(&self.state),
            handles: Mutex::new(RecordedDispatchHandles {
                cmd_buf,
                query_pool,
            }),
            iters,
            _pipelines: pipelines,
            _allocations: allocations,
        })
    }

    /// Measure the live Vulkan GPU's null-dispatch launch floor and 256 MiB
    /// streaming DRAM read bandwidth (or honor explicit `SEISMIC_PEAK_HBM_GB_S`)
    /// to construct a zero-SKU-table [`HardwareFloorSpec`].
    pub fn probe_live_hardware_floor(&self) -> Result<HardwareFloorSpec, ExecError> {
        let probe_target = self.state.info.probe_target();
        // 1. Measure actual null-dispatch launch floor inside a recorded command buffer.
        let null_emitter = SpirvEmitter::new(
            probe_target,
            "null_launch_probe",
            DirectLaunchAbi::new(0, 0),
        )
        .with_maximal_reconvergence(self.state.info.maximal_reconvergence);
        emit_null_launch_probe(&null_emitter);
        let null_mod = null_emitter.try_finish().map_err(ExecError::Compile)?;
        let (null_loaded, _) = self.load_spirv(null_mod, 0.0)?;
        let empty_pc = VulkanPushConstants::empty();
        let null_warm = self.record_dispatch(&null_loaded, [1, 1, 1], &empty_pc, 20)?;
        let _ = null_warm.submit_timed()?;
        let null_timed = self.record_dispatch(&null_loaded, [1, 1, 1], &empty_pc, 200)?;
        let measured_launch_floor_ns = null_timed.submit_timed()?;
        if !(measured_launch_floor_ns > 0.0 && measured_launch_floor_ns.is_finite()) {
            return Err(ExecError::VulkanDriver {
                op: "probe_live_hardware_floor(null_launch)",
                code: -1,
                desc: format!(
                    "invalid null-dispatch launch latency: {measured_launch_floor_ns} ns"
                ),
            });
        }

        // 2. Measure live FP16 FMA compute ceiling via 8-accumulator fma_f16x2 micro-probe.
        let compute_emitter = SpirvEmitter::new(
            probe_target,
            "fma_compute_probe",
            DirectLaunchAbi::new(1, 3),
        )
        .with_maximal_reconvergence(self.state.info.maximal_reconvergence);
        emit_fma_compute_probe(&compute_emitter)?;
        let compute_mod = compute_emitter.try_finish().map_err(ExecError::Compile)?;
        let (compute_loaded, _) = self.load_spirv(compute_mod, 0.0)?;
        let d_compute_sink = self.alloc_buffer(COMPUTE_PROBE_TOTAL_THREADS * 4)?;
        let compute_bind = BindArgs::new()
            .with_buffer(0, &d_compute_sink)
            .with_u32(0, COMPUTE_PROBE_ITERS)
            .with_u32(1, COMPUTE_PROBE_MUL_F16X2_BITS)
            .with_u32(2, COMPUTE_PROBE_ADD_F16X2_BITS);
        let compute_pc = self.pack_direct_launch_args(&compute_bind, &compute_loaded.module)?;
        let compute_warm = self.record_dispatch(
            &compute_loaded,
            [COMPUTE_PROBE_GRID_X, 1, 1],
            &compute_pc,
            3,
        )?;
        let _ = compute_warm.submit_timed()?;
        let compute_timed = self.record_dispatch(
            &compute_loaded,
            [COMPUTE_PROBE_GRID_X, 1, 1],
            &compute_pc,
            10,
        )?;
        let compute_ns = compute_timed.submit_timed()?;
        if !(compute_ns > 0.0 && compute_ns.is_finite()) {
            return Err(ExecError::VulkanDriver {
                op: "probe_live_hardware_floor(compute_probe)",
                code: -1,
                desc: format!("invalid compute probe timestamp delta: {compute_ns} ns"),
            });
        }
        let compute_sink_host: Vec<f32> = d_compute_sink.read_vec(COMPUTE_PROBE_TOTAL_THREADS)?;
        if !compute_sink_host.iter().all(|&v| v > 0.0 && v.is_finite()) {
            return Err(ExecError::ParityMismatch(
                "Vulkan FMA compute probe sink contained non-positive or non-finite value".into(),
            ));
        }
        let measured_tflops = (COMPUTE_PROBE_TOTAL_FLOPS as f64) / (compute_ns * 1_000.0);

        if let Ok(raw) = std::env::var("SEISMIC_PEAK_HBM_GB_S") {
            if let Ok(bw) = raw.trim().parse::<f64>() {
                if bw > 0.0 && bw.is_finite() {
                    return Ok(HardwareFloorSpec {
                        device_name: self.state.info.name.clone(),
                        peak_hbm_gb_s: Some(bw),
                        peak_compute_tflops: Some(measured_tflops),
                        io_floor_ns: None,
                        launch_floor_ns: Some(measured_launch_floor_ns),
                    });
                }
            }
        }

        // 2. Measure live 256 MiB streaming DRAM read ceiling via 128-bit v4.u32 loads.
        let probe_emitter = SpirvEmitter::new(
            probe_target,
            "dram_stream_read_probe",
            DirectLaunchAbi::new(2, 0),
        )
        .with_maximal_reconvergence(self.state.info.maximal_reconvergence);
        let grid_x = emit_dram_stream_read_probe(&probe_emitter)?;
        let probe_mod = probe_emitter.try_finish().map_err(ExecError::Compile)?;
        let (probe_loaded, _) = self.load_spirv(probe_mod, 0.0)?;

        let src_init = vec![1u32; DRAM_PROBE_BYTES / 4];
        let d_src = self.upload_slice(&src_init)?;
        let d_sink = self.alloc_buffer((grid_x as usize) * 4)?;

        let bind = BindArgs::new()
            .with_buffer(0, &d_src)
            .with_buffer(1, &d_sink);
        let pc_bytes = self.pack_direct_launch_args(&bind, &probe_loaded.module)?;

        let warm_cmd = self.record_dispatch(&probe_loaded, [grid_x, 1, 1], &pc_bytes, 5)?;
        let _ = warm_cmd.submit_timed()?;
        let timed_cmd = self.record_dispatch(&probe_loaded, [grid_x, 1, 1], &pc_bytes, 25)?;
        let probe_ns = timed_cmd.submit_timed()?;
        if !(probe_ns > 0.0 && probe_ns.is_finite()) {
            return Err(ExecError::VulkanDriver {
                op: "probe_live_hardware_floor(dram_probe)",
                code: -1,
                desc: format!("invalid DRAM probe timestamp delta: {probe_ns} ns"),
            });
        }

        let sink_host: Vec<u32> = d_sink.read_vec(grid_x as usize)?;
        let expected_cta_sum = DRAM_PROBE_THREADS_PER_BLOCK * DRAM_PROBE_VECS_PER_THREAD * 4;
        if !sink_host.iter().all(|&v| v == expected_cta_sum && v != 0) {
            return Err(ExecError::ParityMismatch(format!(
                "Vulkan DRAM bandwidth probe sink mismatch (expected every CTA to reduce to {expected_cta_sum})"
            )));
        }

        let measured_gb_s = (DRAM_PROBE_BYTES as f64) / probe_ns;
        Ok(HardwareFloorSpec {
            device_name: self.state.info.name.clone(),
            peak_hbm_gb_s: Some(measured_gb_s),
            peak_compute_tflops: Some(measured_tflops),
            io_floor_ns: None,
            launch_floor_ns: Some(measured_launch_floor_ns),
        })
    }

    /// Lower the `StepNode::Kernel` at `kernel_node_idx` in `bound` directly to
    /// SPIR-V 1.6, execute it on the live Vulkan GPU with `vkCmdWriteTimestamp`
    /// timing, and return a real [`ExecutionReport`].
    #[allow(clippy::too_many_arguments)]
    pub fn execute_bound_kernel(
        &self,
        bound: &BoundVariant<'_>,
        kernel_node_idx: usize,
        kernel_name: &str,
        target: SpirvTarget,
        lowering_ctx: &LoweringContext,
        scalar_params: &HashMap<ValId, i64>,
        bind_args: &BindArgs,
        traffic: TrafficTotals,
        flops: u64,
        warmup: u32,
        iters: u32,
    ) -> Result<(ExecutionReport, SpirvModule), ExecError> {
        let nodes = bound.artifact().step_graph().nodes();
        let kernel = match nodes.get(kernel_node_idx) {
            Some(StepNode::Kernel(k)) => k,
            other => {
                return Err(ExecError::InvalidConfig(format!(
                    "StepNode[{kernel_node_idx}] is not a Kernel: {other:?}"
                )));
            }
        };

        let t_emit = Instant::now();
        let emitter = SpirvEmitter::new(target, kernel_name, lowering_ctx.direct_launch_abi())
            .with_maximal_reconvergence(self.state.info.maximal_reconvergence);
        lower_scheduled_kernel(&emitter, kernel, lowering_ctx)
            .map_err(|e| ExecError::Compile(format!("SPIR-V lowering failed: {e}")))?;
        let module = emitter.try_finish().map_err(ExecError::Compile)?;
        let emit_ns = t_emit.elapsed().as_secs_f64() * 1e9;

        let plan = LaunchPlan::from_scheduled_kernel(kernel, bound, scalar_params, None)?;
        let pc_bytes = self.pack_direct_launch_args(bind_args, &module)?;
        let (loaded, compile_timing) = self.load_spirv(module.clone(), emit_ns)?;

        if warmup > 0 {
            let warm_cmd = self.record_dispatch(&loaded, plan.grid, &pc_bytes, warmup)?;
            let _ = warm_cmd.submit_timed()?;
        }
        let timed_cmd = self.record_dispatch(&loaded, plan.grid, &pc_bytes, iters)?;
        let gpu_ns = timed_cmd.submit_timed()?;

        let report = build_execution_report_from_bound(
            bound,
            self.floor_spec(),
            traffic,
            flops,
            gpu_ns,
            PtxasStats::default(),
            compile_timing,
            0,
            0,
        );
        Ok((report, module))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_constant_ceiling_fails_closed() {
        assert!(check_push_constant_ceiling(0, 128).is_ok());
        assert!(check_push_constant_ceiling(128, 128).is_ok());
        let err = check_push_constant_ceiling(132, 128)
            .expect_err("push constants above maxPushConstantsSize must fail closed");
        assert!(
            matches!(err, ExecError::Abi(ref msg) if msg.contains("maxPushConstantsSize")),
            "expected ExecError::Abi mentioning maxPushConstantsSize, got {err:?}"
        );
    }

    #[test]
    fn vulkan_sync_types_derive_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<VulkanDirectRunner>();
        assert_send_sync::<VulkanRecordedDispatch>();
        assert_send_sync::<VulkanBuffer>();
        assert_send_sync::<VulkanPushConstants>();
    }

    #[test]
    fn vulkan_push_constants_retains_bound_buffers_after_bind_args_drop() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        struct DummyBuf {
            addr: u64,
            owner: Arc<DropFlag>,
        }
        impl GpuBuffer for DummyBuf {
            fn device_address(&self) -> u64 {
                self.addr
            }
            fn logical_bytes(&self) -> usize {
                64
            }
            fn retain_allocation(&self) -> RetainedAllocation {
                Arc::clone(&self.owner) as RetainedAllocation
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let buf = DummyBuf {
            addr: 0x0000_7000_0000_2000,
            owner: Arc::new(DropFlag(Arc::clone(&dropped))),
        };
        let abi = DirectLaunchAbi::new(1, 2);
        let bind = BindArgs::new()
            .with_buffer(0, &buf)
            .with_u32(0, 42)
            .with_f32(1, 1.5);
        let words = pack_direct_launch_arg_words(&bind, abi, "test_pc_retain")
            .expect("pack direct launch arg words");
        assert_eq!(words.len(), 4);
        assert_eq!(words[0], 0x0000_7000_0000_2000);
        assert_eq!(words[1], 0);
        assert_eq!(words[2], 42);
        assert_eq!(words[3], u64::from(1.5f32.to_bits()));

        let packed = VulkanPushConstants::from_arg_block(
            0x0000_8000_0000_4000,
            0,
            bind.retained_allocations(),
        );
        assert_eq!(packed.len(), 16);
        assert_eq!(
            u64::from_le_bytes(packed.as_bytes()[0..8].try_into().unwrap()),
            0x0000_8000_0000_4000
        );
        assert_eq!(
            u64::from_le_bytes(packed.as_bytes()[8..16].try_into().unwrap()),
            0
        );
        drop(bind);
        drop(buf);
        assert!(
            !dropped.load(Ordering::SeqCst),
            "VulkanPushConstants must keep bound buffer allocation alive"
        );
        drop(packed);
        assert!(
            dropped.load(Ordering::SeqCst),
            "allocation must drop once VulkanPushConstants drops"
        );
    }
}
