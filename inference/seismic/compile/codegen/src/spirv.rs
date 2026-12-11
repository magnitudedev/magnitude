//! Thin Vulkan SPIR-V 1.6 floor emitter (`vulkan1.3`).
//!
//! Implements [`SimtBuilder`] directly against verified Vulkan 1.3 floor-ISA
//! SPIR-V binary instructions:
//! - `SPV_KHR_physical_storage_buffer` (`PhysicalStorageBuffer64`): 64-bit BDA
//!   base pointers hoisted in Push Constants (`Uniform`/SGPR) + 32-bit
//!   inner-loop offsets (avoiding SSBO bounds-check VGPR bloat and 64-bit
//!   inner-loop pointer increments).
//! - `SPV_KHR_maximal_reconvergence` (`MaximallyReconvergesKHR`) +
//!   `VK_EXT_subgroup_size_control` metadata (`Wave32` via
//!   `KernelMeta::required_subgroup_size`).
//! - 128-bit coalesced `uvec4` loads (`ld_global_v4_u32` with `Aligned 16`),
//!   packed `f16vec2` FMA (`GLSL.std.450 Fma`), `(a & b) | c` SWAR dequantization,
//!   and `OpGroupNonUniformShuffleXor` / `OpGroupNonUniformShuffle`.
//! - `SPV_KHR_cooperative_matrix` (`OpTypeCooperativeMatrixKHR`,
//!   `OpCooperativeMatrixLoadKHR`, `OpCooperativeMatrixMulAddKHR`,
//!   `OpCooperativeMatrixStoreKHR`) — fail-closed `Err` when disabled or when
//!   SM120-only `NvFp4` / `cvt_e2m1x2_f16x2` / `cp.async` is requested.
//! - 64-bit `Int64Atomics` `OpAtomicLoad` / `OpAtomicStore` with
//!   `Acquire`/`Release` on `Device`/`Workgroup` scope, and fail-closed `Err`
//!   on `MemScope::System` (Vulkan non-parked boundary rule).
//! - Signed `OpAtomicSMax` / `OpAtomicSMin` for `AtomicRmw::{MaxS32, MinS32}`.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use seismic_operand::{MmaElem, MmaSpec};

use crate::verify::{EmissionVerifier, RegClass, Uniformity, ValueKey, VerifyError};
use crate::{
    AtomicRmw, DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, MmaOperand,
    MmaScaleOperand, SimtBuilder, SimtCmp, StorageCoherence, Window16B,
};

// ---------------------------------------------------------------------------
// SPIR-V 1.5 / 1.6 Binary Constants (verified against spirv/unified1/spirv.h)
// ---------------------------------------------------------------------------

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

mod op {
    pub const NAME: u16 = 5;
    pub const EXTENSION: u16 = 10;
    pub const EXT_INST_IMPORT: u16 = 11;
    pub const EXT_INST: u16 = 12;
    pub const MEMORY_MODEL: u16 = 14;
    pub const ENTRY_POINT: u16 = 15;
    pub const EXECUTION_MODE: u16 = 16;
    pub const CAPABILITY: u16 = 17;
    pub const TYPE_VOID: u16 = 19;
    pub const TYPE_BOOL: u16 = 20;
    pub const TYPE_INT: u16 = 21;
    pub const TYPE_FLOAT: u16 = 22;
    pub const TYPE_VECTOR: u16 = 23;
    pub const TYPE_ARRAY: u16 = 28;
    pub const TYPE_RUNTIME_ARRAY: u16 = 29;
    pub const TYPE_STRUCT: u16 = 30;
    pub const TYPE_POINTER: u16 = 32;
    pub const TYPE_FUNCTION: u16 = 33;
    pub const CONSTANT_TRUE: u16 = 41;
    pub const CONSTANT_FALSE: u16 = 42;
    pub const CONSTANT: u16 = 43;
    pub const CONSTANT_COMPOSITE: u16 = 44;
    pub const CONSTANT_NULL: u16 = 46;
    pub const FUNCTION: u16 = 54;
    pub const FUNCTION_END: u16 = 56;
    pub const VARIABLE: u16 = 59;
    pub const LOAD: u16 = 61;
    pub const STORE: u16 = 62;
    pub const ACCESS_CHAIN: u16 = 65;
    pub const DECORATE: u16 = 71;
    pub const MEMBER_DECORATE: u16 = 72;
    pub const COMPOSITE_CONSTRUCT: u16 = 80;
    pub const COMPOSITE_EXTRACT: u16 = 81;
    pub const CONVERT_F_TO_S: u16 = 110;
    pub const CONVERT_S_TO_F: u16 = 111;
    pub const U_CONVERT: u16 = 113;
    pub const F_CONVERT: u16 = 115;
    pub const CONVERT_U_TO_PTR: u16 = 120;
    pub const BITCAST: u16 = 124;
    pub const I_ADD: u16 = 128;
    pub const F_ADD: u16 = 129;
    pub const I_SUB: u16 = 130;
    pub const I_MUL: u16 = 132;
    pub const F_MUL: u16 = 133;
    pub const U_DIV: u16 = 134;
    pub const F_DIV: u16 = 136;
    pub const U_MOD: u16 = 137;
    pub const MATRIX_TIMES_SCALAR: u16 = 143;
    pub const LOGICAL_AND: u16 = 167;
    pub const SELECT: u16 = 169;
    pub const I_EQUAL: u16 = 170;
    pub const I_NOT_EQUAL: u16 = 171;
    pub const U_GREATER_THAN: u16 = 172;
    pub const U_GREATER_THAN_EQUAL: u16 = 174;
    pub const U_LESS_THAN: u16 = 176;
    pub const U_LESS_THAN_EQUAL: u16 = 178;
    pub const F_ORD_LESS_THAN_EQUAL: u16 = 188;
    pub const SHIFT_RIGHT_LOGICAL: u16 = 194;
    pub const SHIFT_RIGHT_ARITHMETIC: u16 = 195;
    pub const SHIFT_LEFT_LOGICAL: u16 = 196;
    pub const BITWISE_OR: u16 = 197;
    pub const BITWISE_XOR: u16 = 198;
    pub const BITWISE_AND: u16 = 199;
    pub const NOT: u16 = 200;
    pub const CONTROL_BARRIER: u16 = 224;
    pub const ATOMIC_LOAD: u16 = 227;
    pub const ATOMIC_STORE: u16 = 228;
    pub const ATOMIC_EXCHANGE: u16 = 229;
    pub const ATOMIC_COMPARE_EXCHANGE: u16 = 230;
    pub const ATOMIC_I_ADD: u16 = 234;
    pub const ATOMIC_S_MIN: u16 = 236;
    pub const ATOMIC_U_MIN: u16 = 237;
    pub const ATOMIC_S_MAX: u16 = 238;
    pub const ATOMIC_U_MAX: u16 = 239;
    pub const ATOMIC_AND: u16 = 240;
    pub const ATOMIC_OR: u16 = 241;
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const FMA_KHR: u16 = 4427;
    pub const S_DOT: u16 = 4450;
    pub const TYPE_COOPERATIVE_MATRIX_KHR: u16 = 4456;
    pub const COOPERATIVE_MATRIX_LOAD_KHR: u16 = 4457;
    pub const COOPERATIVE_MATRIX_STORE_KHR: u16 = 4458;
    pub const COOPERATIVE_MATRIX_MUL_ADD_KHR: u16 = 4459;
    pub const COOPERATIVE_MATRIX_LENGTH_KHR: u16 = 4460;
}

mod cap {
    pub const SHADER: u32 = 1;
    pub const FLOAT16: u32 = 9;
    pub const INT64: u32 = 11;
    pub const INT64_ATOMICS: u32 = 12;
    pub const INT16: u32 = 22;
    pub const INT8: u32 = 39;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const BFLOAT16_TYPE_KHR: u32 = 5116;
    pub const BFLOAT16_COOPERATIVE_MATRIX_KHR: u32 = 5118;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;
    pub const VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const DOT_PRODUCT_INPUT_4X8_BIT_PACKED: u32 = 6018;
    pub const DOT_PRODUCT: u32 = 6019;
    pub const COOPERATIVE_MATRIX_KHR: u32 = 6022;
    pub const FMA_KHR: u32 = 6030;
}

mod sc {
    pub const INPUT: u32 = 1;
    pub const WORKGROUP: u32 = 4;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

mod dec {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
}

mod builtin {
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
}

mod scope {
    pub const DEVICE: u32 = 1;
    pub const WORKGROUP: u32 = 2;
    pub const SUBGROUP: u32 = 3;
}

mod mem_sem {
    pub const NONE: u32 = 0x0;
    pub const ACQUIRE: u32 = 0x2;
    pub const RELEASE: u32 = 0x4;
    pub const ACQUIRE_RELEASE: u32 = 0x8;
    pub const UNIFORM_MEMORY: u32 = 0x40;
    pub const WORKGROUP_MEMORY: u32 = 0x100;
    pub const MAKE_AVAILABLE: u32 = 0x2000;
    pub const MAKE_VISIBLE: u32 = 0x4000;
    /// Pure `Workgroup` (LDS / shared memory) barrier semantics (`MemDomain::Shared`).
    pub const WORKGROUP_BARRIER: u32 = ACQUIRE_RELEASE | WORKGROUP_MEMORY;
    /// Pure `PhysicalStorageBuffer` (`UniformMemory`) barrier semantics (`MemDomain::Device`).
    pub const DEVICE_BARRIER: u32 =
        ACQUIRE_RELEASE | UNIFORM_MEMORY | MAKE_AVAILABLE | MAKE_VISIBLE;
    /// Full Vulkan Memory Model availability/visibility chain over both `Workgroup`
    /// and `PhysicalStorageBuffer` (`MemDomain::SharedAndDevice`).
    pub const VULKAN_BARRIER: u32 =
        ACQUIRE_RELEASE | WORKGROUP_MEMORY | UNIFORM_MEMORY | MAKE_AVAILABLE | MAKE_VISIBLE;
}

mod glsl {
    pub const ROUND_EVEN: u32 = 2;
    pub const F_ABS: u32 = 4;
    pub const SIN: u32 = 13;
    pub const COS: u32 = 14;
    pub const EXP: u32 = 27;
    pub const LOG: u32 = 28;
    pub const EXP2: u32 = 29;
    pub const SQRT: u32 = 31;
    pub const INVERSE_SQRT: u32 = 32;
    pub const UMIN: u32 = 38;
    pub const SMIN: u32 = 39;
    pub const UMAX: u32 = 41;
    pub const SMAX: u32 = 42;
    pub const NMAX: u32 = 80;
    pub const FMA: u32 = 50;
    pub const UNPACK_HALF2X16: u32 = 62;
}

const EXEC_MODEL_GL_COMPUTE: u32 = 5;
const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_MODEL_VULKAN: u32 = 3;
const EXEC_MODE_LOCAL_SIZE: u32 = 17;
const EXEC_MODE_MAXIMALLY_RECONVERGES_KHR: u32 = 6023;
const MEM_ACCESS_VOLATILE: u32 = 0x1;
const MEM_ACCESS_ALIGNED: u32 = 0x2;
const MEM_ACCESS_NONTEMPORAL: u32 = 0x4;
const MEM_ACCESS_NON_PRIVATE_POINTER: u32 = 0x20;
const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
const COOP_LAYOUT_COL_MAJOR: u32 = 1;
const COOP_USE_MATRIX_A: u32 = 0;
const COOP_USE_MATRIX_B: u32 = 1;
const COOP_USE_ACCUMULATOR: u32 = 2;
const COOP_SIGNED_ALL: u32 = 0xF;
const COOP_SATURATING_ACCUMULATION: u32 = 0x10;
const PACKED_VECTOR_FORMAT_4X8_BIT: u32 = 0;
const FP_ENCODING_BFLOAT16_KHR: u32 = 0;

// ---------------------------------------------------------------------------
// Public Target & Output Types
// ---------------------------------------------------------------------------

/// Explicit Vulkan / SPIR-V hardware & driver capability bitflags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvCapFlags(pub u32);

impl SpirvCapFlags {
    pub const FLOAT16: Self = Self(1 << 0);
    pub const INT8: Self = Self(1 << 1);
    pub const INT16: Self = Self(1 << 2);
    pub const INT64: Self = Self(1 << 3);
    pub const INT64_ATOMICS: Self = Self(1 << 4);
    pub const BF16_KHR: Self = Self(1 << 5);
    pub const DOT_4X8: Self = Self(1 << 6);
    pub const SUBGROUP_SHUFFLE: Self = Self(1 << 7);
    pub const COOP_MAT_KHR: Self = Self(1 << 8);
    pub const MAX_RECONVERGE: Self = Self(1 << 9);
    pub const FMA_KHR: Self = Self(1 << 10);

    /// Vulkan 1.2 baseline (SPIR-V 1.5: BDA + VulkanMemoryModel + SubgroupShuffle + F16/Int8/Int16/Int64).
    pub const VULKAN_1_2_BASELINE: Self = Self(
        Self::FLOAT16.0
            | Self::INT8.0
            | Self::INT16.0
            | Self::INT64.0
            | Self::INT64_ATOMICS.0
            | Self::SUBGROUP_SHUFFLE.0,
    );

    /// Vulkan 1.3 baseline (SPIR-V 1.6: adds Dot4x8, BF16, MaximallyReconvergesKHR).
    pub const VULKAN_1_3_BASELINE: Self = Self(
        Self::VULKAN_1_2_BASELINE.0
            | Self::BF16_KHR.0
            | Self::DOT_4X8.0
            | Self::MAX_RECONVERGE.0,
    );

    /// Vulkan 1.3 + `SPV_KHR_cooperative_matrix`.
    pub const VULKAN_1_3_COOP_MAT: Self = Self(Self::VULKAN_1_3_BASELINE.0 | Self::COOP_MAT_KHR.0);

    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, flag: Self) -> Self {
        Self(self.0 & !flag.0)
    }
}

/// Target Vulkan 1.2 / 1.3 capability and resource-limit profile for SPIR-V emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvTarget {
    /// Default subgroup size when `KernelMeta::required_subgroup_size` is `None`
    /// (`32` for RDNA3/4 Wave32 and NVIDIA Vulkan; `64` for Wave64).
    pub subgroup_size: u32,
    /// Whether `SPV_KHR_cooperative_matrix` is enabled on the target device.
    /// When `false`, all `mma_*` and `ldmatrix_x4` calls fail closed with `Err`.
    pub enable_coop_mat: bool,
    /// Maximum SPIR-V version supported by the target (`(1, 5)` for Vulkan 1.2,
    /// `(1, 6)` for Vulkan 1.3). Header monotonically derives `1.5 -> 1.6`.
    pub max_spirv_version: (u8, u8),
    /// Explicit SPIR-V capability flags supported by the device/driver.
    pub caps: SpirvCapFlags,
    /// Maximum `Workgroup` shared memory in bytes (`VkPhysicalDeviceLimits::maxComputeSharedMemorySize`).
    pub max_smem_bytes: u32,
    /// Maximum per-invocation private `Function`-storage-class scratch bytes.
    pub max_thread_scratch_bytes: u32,
}

impl SpirvTarget {
    /// Vulkan 1.2 baseline target (SPIR-V 1.5, Wave32, CoopMat disabled, 32 KiB SMEM).
    pub const fn vulkan_1_2() -> Self {
        Self {
            subgroup_size: 32,
            enable_coop_mat: false,
            max_spirv_version: (1, 5),
            caps: SpirvCapFlags::VULKAN_1_2_BASELINE,
            max_smem_bytes: 32_768,
            max_thread_scratch_bytes: 16_384,
        }
    }

    /// Vulkan 1.3 baseline target (SPIR-V 1.6, Wave32, Cooperative Matrix disabled).
    pub const fn vulkan_1_3() -> Self {
        Self {
            subgroup_size: 32,
            enable_coop_mat: false,
            max_spirv_version: (1, 6),
            caps: SpirvCapFlags::VULKAN_1_3_BASELINE,
            max_smem_bytes: 49_152,
            max_thread_scratch_bytes: 16_384,
        }
    }

    /// Vulkan 1.3 + `VK_KHR_cooperative_matrix` target (SPIR-V 1.6, Wave32, CoopMat enabled).
    pub const fn vulkan_1_3_coop_mat() -> Self {
        Self {
            subgroup_size: 32,
            enable_coop_mat: true,
            max_spirv_version: (1, 6),
            caps: SpirvCapFlags::VULKAN_1_3_COOP_MAT,
            max_smem_bytes: 49_152,
            max_thread_scratch_bytes: 16_384,
        }
    }

    pub const fn with_subgroup_size(mut self, subgroup_size: u32) -> Self {
        self.subgroup_size = subgroup_size;
        self
    }

    pub const fn with_max_smem_bytes(mut self, max_smem_bytes: u32) -> Self {
        self.max_smem_bytes = max_smem_bytes;
        self
    }

    pub const fn with_max_thread_scratch_bytes(mut self, max_thread_scratch_bytes: u32) -> Self {
        self.max_thread_scratch_bytes = max_thread_scratch_bytes;
        self
    }

    pub const fn with_caps(mut self, caps: SpirvCapFlags) -> Self {
        self.caps = caps;
        self.enable_coop_mat = caps.contains(SpirvCapFlags::COOP_MAT_KHR);
        self
    }
}

/// Complete emitted Vulkan SPIR-V 1.6 module + pipeline metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvModule {
    /// Valid SPIR-V 1.6 binary word stream.
    pub words: Vec<u32>,
    /// Compute shader entry point name.
    pub entry_point: String,
    /// Workgroup `LocalSize` `[x, y, z]`.
    pub local_size: [u32; 3],
    /// Required subgroup size for `VK_EXT_subgroup_size_control` (`Wave32`).
    pub required_subgroup_size: Option<u32>,
    /// Total Push Constant block size in bytes (always 16 for `[arguments_addr, tables_addr]`).
    pub push_constant_bytes: u32,
    /// Total `Workgroup` shared memory allocated in bytes.
    pub smem_bytes: u32,
    /// Uniform direct-launch ABI used by this module's indirect BDA argument block.
    pub abi: DirectLaunchAbi,
    /// Whether this module executes any subgroup operation (shuffles, cooperative
    /// matrix, or subgroup-scoped barriers), recorded directly during emission so
    /// pipeline creation needs zero post-emit SPIR-V binary re-parsing.
    pub reads_subgroups: bool,
}

impl SpirvModule {
    /// Serialize the word stream into little-endian bytes for `vkCreateShaderModule`
    /// or `spirv-val`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Either an immutable SSA ID or a `Function`-storage-class `OpVariable` pointer ID
/// (for mutable loop-carried cells and loop induction variables).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpirvRef {
    Ssa(u32),
    Var(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvU16(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvU32(pub SpirvRef);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvS32(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvU64(pub SpirvRef);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvF32(pub SpirvRef);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvF16x2(pub SpirvRef);

/// Packed 2×BF16 stored in a 32-bit unsigned integer SSA register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvBF16x2(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpirvPred(pub u32);

/// Opaque Vulkan `SPV_KHR_cooperative_matrix` accumulator held in a
/// `Function`-storage-class `OpVariable`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvMmaAcc {
    pub spec: MmaSpec,
    pub var_id: u32,
    pub mat_type_id: u32,
}

/// Opaque Vulkan MMA fragment handle (unconstructible via raw register slices;
/// `SPV_KHR_cooperative_matrix` consumes `SmemTile` or `DeviceTensorTile`
/// operands directly).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvMmaFrag {
    _private: (),
}

// ---------------------------------------------------------------------------
// Internal Emitter State
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CoopMatKey {
    elem: MmaElem,
    rows: u32,
    cols: u32,
    use_kind: u32,
}

struct SpirvState {
    target: SpirvTarget,
    abi: DirectLaunchAbi,
    enable_maximal_reconvergence: bool,
    s8_coop_mat_saturating: bool,
    kernel_name: String,
    meta: Option<KernelMeta>,
    next_id: u32,

    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<&'static str>,
    glsl_ext_id: u32,
    main_fn_id: u32,
    entry_lbl_id: u32,

    // Cached scalar/vector type IDs
    t_void: Option<u32>,
    t_bool: Option<u32>,
    t_u8: Option<u32>,
    t_u16: Option<u32>,
    t_u32: Option<u32>,
    t_s32: Option<u32>,
    t_u64: Option<u32>,
    t_f16: Option<u32>,
    t_bf16: Option<u32>,
    t_f32: Option<u32>,
    t_v2f16: Option<u32>,
    t_v2f32: Option<u32>,
    t_v2u32: Option<u32>,
    t_v3u32: Option<u32>,
    t_v4u32: Option<u32>,

    // Deduplicated constants
    const_u32: HashMap<u32, u32>,
    const_u32_rev: HashMap<u32, u32>,
    const_s32: HashMap<i32, u32>,
    const_u64: HashMap<u64, u32>,
    const_f32: HashMap<u32, u32>,
    const_bool: [Option<u32>; 2],

    // Cached composite / pointer / coopmat types
    ptr_types: HashMap<(u32, u32), u32>,
    coop_mat_types: HashMap<CoopMatKey, u32>,
    coop_bda_buffers: HashMap<(u32, u32), (u32, u32)>,
    const_nulls: HashMap<u32, u32>,
    /// Deduplicated module-scope read-only `u32` tables:
    /// `name -> (arr_ty, len_const_id, init_const_id, var_id, elem_const_ids)`.
    const_u32_tables: std::collections::BTreeMap<String, (u32, u32, u32, u32, Vec<u32>)>,

    // Push constant ABI
    pc_struct_id: Option<u32>,
    pc_var_id: Option<u32>,

    // Built-in input variables
    lid_var_id: Option<u32>,
    wgid_var_id: Option<u32>,

    // Workgroup shared memory pool (`u32` array)
    smem_var_id: Option<u32>,
    smem_cursor_bytes: u32,
    coopmat_tail_stage_off: Option<u32>,

    // Function-local `OpVariable` declarations (must precede all other ops in entry block)
    func_vars: Vec<Vec<u32>>,
    /// Total private `Function`-storage-class scratch bytes allocated across all `OpVariable`s.
    function_var_bytes: u32,
    /// Entry-block hoisted instructions (e.g. `load_buf_base`, `load_param_*`) emitted
    /// immediately after `func_vars` so they dominate every branch and loop.
    entry_prolog: Vec<u32>,
    // Function body instructions (encoded SPIR-V words)
    body: Vec<u32>,
    buf_coherence: HashMap<usize, StorageCoherence>,
    u64_buf_ordinal: HashMap<u32, usize>,
    scalar_coherence: HashMap<u32, StorageCoherence>,
    exact_math: bool,
    no_contraction_ids: Vec<u32>,
    /// Monotonically derived SPIR-V version: starts at `(1, 5)` (Vulkan 1.2) and
    /// bumps to `(1, 6)` only when a Vulkan 1.3 / SPIR-V 1.6 feature is emitted.
    required_spirv_version: (u8, u8),
    /// Recorded directly whenever any subgroup operation is emitted.
    reads_subgroups: bool,
    verifier: EmissionVerifier,
}

impl SpirvState {
    fn new(mut target: SpirvTarget, kernel_name: String, abi: DirectLaunchAbi) -> Self {
        if target.enable_coop_mat && target.max_spirv_version >= (1, 6) {
            target.caps = target.caps.union(SpirvCapFlags::COOP_MAT_KHR);
        }
        let mut capabilities = BTreeSet::new();
        capabilities.insert(cap::SHADER);
        capabilities.insert(cap::INT64);
        capabilities.insert(cap::VULKAN_MEMORY_MODEL);
        capabilities.insert(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);

        let mut extensions = BTreeSet::new();
        extensions.insert("SPV_KHR_physical_storage_buffer");

        let enable_maximal_reconvergence = target.caps.contains(SpirvCapFlags::MAX_RECONVERGE)
            && target.max_spirv_version >= (1, 6);

        Self {
            target,
            abi,
            enable_maximal_reconvergence,
            s8_coop_mat_saturating: false,
            kernel_name,
            meta: None,
            // Reserve IDs 1..=3 for glsl_ext, main_fn, entry_lbl.
            next_id: 4,
            capabilities,
            extensions,
            glsl_ext_id: 1,
            main_fn_id: 2,
            entry_lbl_id: 3,
            t_void: None,
            t_bool: None,
            t_u8: None,
            t_u16: None,
            t_u32: None,
            t_s32: None,
            t_u64: None,
            t_f16: None,
            t_bf16: None,
            t_f32: None,
            t_v2f16: None,
            t_v2f32: None,
            t_v2u32: None,
            t_v3u32: None,
            t_v4u32: None,
            const_u32: HashMap::new(),
            const_u32_rev: HashMap::new(),
            const_s32: HashMap::new(),
            const_u64: HashMap::new(),
            const_f32: HashMap::new(),
            const_bool: [None, None],
            ptr_types: HashMap::new(),
            coop_mat_types: HashMap::new(),
            coop_bda_buffers: HashMap::new(),
            const_nulls: HashMap::new(),
            const_u32_tables: std::collections::BTreeMap::new(),
            pc_struct_id: None,
            pc_var_id: None,
            lid_var_id: None,
            wgid_var_id: None,
            smem_var_id: None,
            smem_cursor_bytes: 0,
            coopmat_tail_stage_off: None,
            func_vars: Vec::new(),
            function_var_bytes: 0,
            entry_prolog: Vec::with_capacity(64),
            body: Vec::with_capacity(1024),
            buf_coherence: HashMap::new(),
            u64_buf_ordinal: HashMap::new(),
            scalar_coherence: HashMap::new(),
            exact_math: false,
            no_contraction_ids: Vec::new(),
            required_spirv_version: (1, 5),
            reads_subgroups: false,
            verifier: EmissionVerifier::new_strict(),
        }
    }

    /// Single-owner SPIR-V capability & version gate. Fails closed (recording a
    /// verifier error AND returning `Err`) if `flag` is absent from `target.caps`
    /// or `min_ver` exceeds `target.max_spirv_version`.
    fn require_cap(
        &mut self,
        flag: SpirvCapFlags,
        spv_cap: u32,
        min_ver: (u8, u8),
        op: &'static str,
    ) -> Result<(), String> {
        if !self.target.caps.contains(flag) || min_ver > self.target.max_spirv_version {
            let msg = format!(
                "SPIR-V op `{op}` requires cap {:?} / spirv {}.{}, unsupported on target (caps={:?}, max_spirv={}.{})",
                flag,
                min_ver.0,
                min_ver.1,
                self.target.caps,
                self.target.max_spirv_version.0,
                self.target.max_spirv_version.1,
            );
            self.verifier.record_error(VerifyError::UnsupportedIsa {
                target: format!(
                    "spirv {}.{}",
                    self.target.max_spirv_version.0, self.target.max_spirv_version.1
                ),
                required: format!("{op} (spirv {}.{})", min_ver.0, min_ver.1),
                op,
            });
            return Err(msg);
        }
        if min_ver > self.required_spirv_version {
            self.required_spirv_version = min_ver;
        }
        self.capabilities.insert(spv_cap);
        Ok(())
    }

    /// Emit either direct `OpFmaKHR` (when `SpirvCapFlags::FMA_KHR` is enabled) or
    /// `GLSL.std.450 Fma`, eliminating all post-emit SPIR-V binary rewriting.
    fn emit_fma(&mut self, ty: u32, dst: u32, a: u32, b: u32, c: u32) {
        if self.target.caps.contains(SpirvCapFlags::FMA_KHR) {
            let _ = self.require_cap(SpirvCapFlags::FMA_KHR, cap::FMA_KHR, (1, 5), "OpFmaKHR");
            self.extensions.insert("SPV_KHR_fma");
            self.emit_body(op::FMA_KHR, &[ty, dst, a, b, c]);
        } else {
            let ext = self.glsl_ext_id;
            self.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::FMA, a, b, c]);
        }
    }

    fn require_spirv_version(&mut self, ver: (u8, u8), op: &'static str) {
        if ver > self.target.max_spirv_version {
            self.verifier.record_error(VerifyError::UnsupportedIsa {
                target: format!(
                    "spirv {}.{}",
                    self.target.max_spirv_version.0, self.target.max_spirv_version.1
                ),
                required: format!("spirv {}.{}", ver.0, ver.1),
                op,
            });
            return;
        }
        if ver > self.required_spirv_version {
            self.required_spirv_version = ver;
        }
    }

    fn reg_class_for_ty(&self, ty_id: u32) -> Option<RegClass> {
        if Some(ty_id) == self.t_u32 {
            Some(RegClass::U32)
        } else if Some(ty_id) == self.t_s32 {
            Some(RegClass::S32)
        } else if Some(ty_id) == self.t_u64 {
            Some(RegClass::U64)
        } else if Some(ty_id) == self.t_f32 {
            Some(RegClass::F32)
        } else if Some(ty_id) == self.t_bool {
            Some(RegClass::Pred)
        } else if Some(ty_id) == self.t_u16 {
            Some(RegClass::U16)
        } else if Some(ty_id) == self.t_v2f16 {
            Some(RegClass::F16x2)
        } else {
            None
        }
    }

    fn emit_prolog(&mut self, opcode: u16, operands: &[u32]) {
        if operands.len() >= 2 {
            if let Some(rc) = self.reg_class_for_ty(operands[0]) {
                self.verifier
                    .define_at_entry(ValueKey::new(rc, operands[1]), Uniformity::Workgroup);
            }
        }
        push_inst(&mut self.entry_prolog, opcode, operands);
    }

    fn ref_id(r: SpirvRef) -> u32 {
        match r {
            SpirvRef::Ssa(id) | SpirvRef::Var(id) => id,
        }
    }

    fn maybe_mark_no_contraction(&mut self, id: u32) {
        if self.exact_math {
            self.no_contraction_ids.push(id);
        }
    }

    /// Fast two-part Cody-Waite `2*pi` range reduction in FP32 before
    /// `GLSL.std.450` `Sin` / `Cos` (whose Vulkan spec accuracy is undefined
    /// for `|x| > pi`), keeping RoPE phases accurate up to 524K+ positions
    /// while guarding `|x| <= 524288.0` (`2^19`) so huge magnitudes (`>= 2^20`,
    /// `Inf`, `NaN`) bypass FP32 Cody-Waite rounding overflow and pass `x`
    /// directly to `Sin` / `Cos`.
    fn emit_cody_waite_reduce_two_pi(&mut self, a_id: u32) -> u32 {
        const MAX_CW_MAG: f32 = 524_288.0;
        const INV_TWO_PI: f32 = (1.0_f64 / std::f64::consts::TAU) as f32;
        const TWO_PI_HI: f32 = std::f64::consts::TAU as f32;
        const TWO_PI_LO: f32 = (std::f64::consts::TAU - (TWO_PI_HI as f64)) as f32;

        let ty = self.ty_f32();
        let bool_ty = self.ty_bool();
        let ext = self.glsl_ext_id;
        let max_mag = self.get_const_f32(MAX_CW_MAG);
        let inv_c = self.get_const_f32(INV_TWO_PI);
        let neg_hi = self.get_const_f32(-TWO_PI_HI);
        let neg_lo = self.get_const_f32(-TWO_PI_LO);

        let abs_a = self.fresh_id();
        self.emit_body(op::EXT_INST, &[ty, abs_a, ext, glsl::F_ABS, a_id]);

        let in_range = self.fresh_id();
        self.emit_body(op::F_ORD_LESS_THAN_EQUAL, &[bool_ty, in_range, abs_a, max_mag]);

        let scaled = self.fresh_id();
        self.emit_body(op::F_MUL, &[ty, scaled, a_id, inv_c]);
        self.maybe_mark_no_contraction(scaled);

        let k = self.fresh_id();
        self.emit_body(op::EXT_INST, &[ty, k, ext, glsl::ROUND_EVEN, scaled]);
        self.maybe_mark_no_contraction(k);

        let r1 = self.fresh_id();
        self.emit_fma(ty, r1, k, neg_hi, a_id);
        self.maybe_mark_no_contraction(r1);

        let r = self.fresh_id();
        self.emit_fma(ty, r, k, neg_lo, r1);
        self.maybe_mark_no_contraction(r);

        let out = self.fresh_id();
        self.emit_body(op::SELECT, &[ty, out, in_range, r, a_id]);
        out
    }

    fn u64_key(v: SpirvU64) -> u32 {
        match v.0 {
            SpirvRef::Ssa(id) | SpirvRef::Var(id) => id,
        }
    }

    fn base_coherence(&self, base: SpirvU64) -> StorageCoherence {
        let key = Self::u64_key(base);
        let mut coh = self
            .scalar_coherence
            .get(&key)
            .copied()
            .unwrap_or(StorageCoherence::DeviceLocal);
        if let Some(&ord) = self.u64_buf_ordinal.get(&key) {
            if let Some(&bc) = self.buf_coherence.get(&ord) {
                coh = coh.merge(bc);
            }
        }
        coh
    }

    fn is_system_coherent_base(&self, base: SpirvU64) -> bool {
        self.base_coherence(base).is_system_coherent()
    }

    fn propagate_u64_coherence(&mut self, dst_key: u32, src: SpirvU64) {
        let src_key = Self::u64_key(src);
        let src_coh = self.base_coherence(src);
        if src_coh != StorageCoherence::DeviceLocal {
            self.scalar_coherence
                .entry(dst_key)
                .and_modify(|c| *c = c.merge(src_coh))
                .or_insert(src_coh);
        }
        if let Some(&src_ord) = self.u64_buf_ordinal.get(&src_key) {
            match self.u64_buf_ordinal.get(&dst_key).copied() {
                None => {
                    self.u64_buf_ordinal.insert(dst_key, src_ord);
                }
                Some(dst_ord) if dst_ord == src_ord => {}
                Some(dst_ord) => {
                    if let Some(&dst_coh) = self.buf_coherence.get(&dst_ord) {
                        if dst_coh != StorageCoherence::DeviceLocal {
                            self.scalar_coherence
                                .entry(dst_key)
                                .and_modify(|c| *c = c.merge(dst_coh))
                                .or_insert(dst_coh);
                        }
                    }
                    self.u64_buf_ordinal.remove(&dst_key);
                }
            }
        }
    }

    fn global_load_mem_access(
        &self,
        base: SpirvU64,
        mode: seismic_schedule::AccessMode,
    ) -> u32 {
        match self.base_coherence(base) {
            StorageCoherence::Awaited => {
                MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
            StorageCoherence::HostVisible => {
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
            StorageCoherence::DeviceLocal => match mode {
                seismic_schedule::AccessMode::Streaming => {
                    MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER
                }
                seismic_schedule::AccessMode::Default
                | seismic_schedule::AccessMode::RetainHint => {
                    MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
                }
            },
        }
    }

    fn global_store_mem_access(&self, base: SpirvU64) -> u32 {
        match self.base_coherence(base) {
            StorageCoherence::Awaited => {
                MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
            StorageCoherence::HostVisible | StorageCoherence::DeviceLocal => {
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
        }
    }

    fn emit_barrier_explicit(
        &mut self,
        exec: ExecScope,
        mem: MemScope,
        _order: MemOrder,
        domain: MemDomain,
    ) {
        let exec_sc_val = match exec {
            ExecScope::Workgroup => scope::WORKGROUP,
            ExecScope::Subgroup => {
                self.reads_subgroups = true;
                scope::SUBGROUP
            }
        };
        let exec_sc = self.get_const_u32(exec_sc_val);
        let mem_sc_val = match (exec, mem) {
            (_, MemScope::System) => {
                panic!(
                    "SPIR-V barrier_explicit cannot represent MemScope::System \
                     (CrossDevice violates Vulkan 1.3 VUID-StandaloneSpirv-None-04638; \
                     host waits must split at publication)"
                );
            }
            (ExecScope::Subgroup, MemScope::Workgroup) => {
                panic!(
                    "SPIR-V barrier_explicit refuses to silently narrow \
                     ExecScope::Subgroup + MemScope::Workgroup; use MemScope::Subgroup \
                     for subgroup-local barriers or ExecScope::Workgroup for workgroup barriers"
                );
            }
            (ExecScope::Workgroup, MemScope::Subgroup) => {
                panic!(
                    "SPIR-V barrier_explicit cannot pair ExecScope::Workgroup with \
                     narrower MemScope::Subgroup"
                );
            }
            (ExecScope::Subgroup, MemScope::Subgroup) => scope::SUBGROUP,
            (ExecScope::Workgroup, MemScope::Workgroup) => scope::WORKGROUP,
            (_, MemScope::Device) => {
                self.capabilities
                    .insert(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
                scope::DEVICE
            }
        };
        let mem_sc = self.get_const_u32(mem_sc_val);
        let sem = self.get_const_u32(match domain {
            MemDomain::Shared => mem_sem::WORKGROUP_BARRIER,
            MemDomain::Device => mem_sem::DEVICE_BARRIER,
            MemDomain::SharedAndDevice => mem_sem::VULKAN_BARRIER,
        });
        self.emit_body(op::CONTROL_BARRIER, &[exec_sc, mem_sc, sem]);
    }

    fn fresh_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn emit_body(&mut self, opcode: u16, operands: &[u32]) {
        if operands.len() >= 2 {
            if let Some(rc) = self.reg_class_for_ty(operands[0]) {
                self.verifier
                    .define_if_absent(ValueKey::new(rc, operands[1]), Uniformity::Workgroup);
            }
        }
        push_inst(&mut self.body, opcode, operands);
    }

    // ---- Type accessors ----

    fn ty_void(&mut self) -> u32 {
        if let Some(id) = self.t_void {
            return id;
        }
        let id = self.fresh_id();
        self.t_void = Some(id);
        id
    }

    fn ty_bool(&mut self) -> u32 {
        if let Some(id) = self.t_bool {
            return id;
        }
        let id = self.fresh_id();
        self.t_bool = Some(id);
        id
    }

    fn ty_u8(&mut self) -> u32 {
        let _ = self.require_cap(SpirvCapFlags::INT8, cap::INT8, (1, 5), "ty_u8");
        if let Some(id) = self.t_u8 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u8 = Some(id);
        id
    }

    fn ty_u16(&mut self) -> u32 {
        let _ = self.require_cap(SpirvCapFlags::INT16, cap::INT16, (1, 5), "ty_u16");
        if let Some(id) = self.t_u16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u16 = Some(id);
        id
    }

    fn ty_u32(&mut self) -> u32 {
        if let Some(id) = self.t_u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u32 = Some(id);
        id
    }

    fn ty_s32(&mut self) -> u32 {
        if let Some(id) = self.t_s32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_s32 = Some(id);
        id
    }

    fn ty_u64(&mut self) -> u32 {
        self.capabilities.insert(cap::INT64);
        if let Some(id) = self.t_u64 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u64 = Some(id);
        id
    }

    fn ty_f16(&mut self) -> u32 {
        let _ = self.require_cap(SpirvCapFlags::FLOAT16, cap::FLOAT16, (1, 5), "ty_f16");
        if let Some(id) = self.t_f16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_f16 = Some(id);
        id
    }

    fn ty_bf16(&mut self) -> u32 {
        let _ = self.require_cap(
            SpirvCapFlags::BF16_KHR,
            cap::BFLOAT16_TYPE_KHR,
            (1, 6),
            "ty_bf16",
        );
        self.extensions.insert("SPV_KHR_bfloat16");
        if let Some(id) = self.t_bf16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_bf16 = Some(id);
        id
    }

    fn ty_f32(&mut self) -> u32 {
        if let Some(id) = self.t_f32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_f32 = Some(id);
        id
    }

    fn ty_v2f16(&mut self) -> u32 {
        let _ = self.ty_f16();
        if let Some(id) = self.t_v2f16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v2f16 = Some(id);
        id
    }

    fn ty_v2f32(&mut self) -> u32 {
        let _ = self.ty_f32();
        if let Some(id) = self.t_v2f32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v2f32 = Some(id);
        id
    }

    fn ty_v3u32(&mut self) -> u32 {
        let _ = self.ty_u32();
        if let Some(id) = self.t_v3u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v3u32 = Some(id);
        id
    }

    fn ty_v2u32(&mut self) -> u32 {
        let _ = self.ty_u32();
        if let Some(id) = self.t_v2u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v2u32 = Some(id);
        id
    }

    fn ty_v4u32(&mut self) -> u32 {
        let _ = self.ty_u32();
        if let Some(id) = self.t_v4u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v4u32 = Some(id);
        id
    }

    fn ty_ptr(&mut self, storage_class: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ptr_types.get(&(storage_class, pointee)) {
            return id;
        }
        let id = self.fresh_id();
        self.ptr_types.insert((storage_class, pointee), id);
        id
    }

    fn ty_coop_mat(&mut self, elem: MmaElem, rows: u32, cols: u32, use_kind: u32) -> u32 {
        let _ = self.require_cap(
            SpirvCapFlags::COOP_MAT_KHR,
            cap::COOPERATIVE_MATRIX_KHR,
            (1, 6),
            "ty_coop_mat",
        );
        self.extensions.insert("SPV_KHR_cooperative_matrix");
        self.reads_subgroups = true;
        let _ = match elem {
            MmaElem::F16 => self.ty_f16(),
            MmaElem::BF16 => {
                self.capabilities.insert(cap::BFLOAT16_COOPERATIVE_MATRIX_KHR);
                self.ty_bf16()
            }
            MmaElem::F32 => self.ty_f32(),
            MmaElem::S8 => self.ty_u8(),
            MmaElem::S32 => self.ty_s32(),
            _ => unreachable!("validated before ty_coop_mat"),
        };
        let _ = self.get_const_u32(scope::SUBGROUP);
        let _ = self.get_const_u32(rows);
        let _ = self.get_const_u32(cols);
        let _ = self.get_const_u32(use_kind);

        let key = CoopMatKey {
            elem,
            rows,
            cols,
            use_kind,
        };
        if let Some(&id) = self.coop_mat_types.get(&key) {
            return id;
        }
        let id = self.fresh_id();
        self.coop_mat_types.insert(key, id);
        id
    }

    fn get_const_null(&mut self, ty_id: u32) -> u32 {
        if let Some(&id) = self.const_nulls.get(&ty_id) {
            return id;
        }
        let id = self.fresh_id();
        self.const_nulls.insert(ty_id, id);
        id
    }

    // ---- Constant accessors ----

    fn get_const_u32(&mut self, v: u32) -> u32 {
        let _ = self.ty_u32();
        if let Some(&id) = self.const_u32.get(&v) {
            return id;
        }
        let id = self.fresh_id();
        self.const_u32.insert(v, id);
        self.const_u32_rev.insert(id, v);
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, id), Uniformity::Workgroup);
        id
    }

    fn get_const_s32(&mut self, v: i32) -> u32 {
        let _ = self.ty_s32();
        if let Some(&id) = self.const_s32.get(&v) {
            return id;
        }
        let id = self.fresh_id();
        self.const_s32.insert(v, id);
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::S32, id), Uniformity::Workgroup);
        id
    }

    fn get_const_u64(&mut self, v: u64) -> u32 {
        let _ = self.ty_u64();
        if let Some(&id) = self.const_u64.get(&v) {
            return id;
        }
        let id = self.fresh_id();
        self.const_u64.insert(v, id);
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, id), Uniformity::Workgroup);
        id
    }

    fn get_const_f32(&mut self, v: f32) -> u32 {
        let _ = self.ty_f32();
        let bits = v.to_bits();
        if let Some(&id) = self.const_f32.get(&bits) {
            return id;
        }
        let id = self.fresh_id();
        self.const_f32.insert(bits, id);
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, id), Uniformity::Workgroup);
        id
    }

    fn get_const_bool(&mut self, v: bool) -> u32 {
        let _ = self.ty_bool();
        let idx = usize::from(v);
        if let Some(id) = self.const_bool[idx] {
            return id;
        }
        let id = self.fresh_id();
        self.const_bool[idx] = Some(id);
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::Pred, id), Uniformity::Workgroup);
        id
    }

    // ---- Function-local variable helpers ----

    fn alloc_func_var(&mut self, value_ty: u32) -> u32 {
        let byte_size = if Some(value_ty) == self.t_u64 {
            8
        } else if Some(value_ty) == self.t_v4u32 {
            16
        } else if Some(value_ty) == self.t_v3u32 {
            12
        } else if Some(value_ty) == self.t_v2f32 || Some(value_ty) == self.t_v2u32 {
            8
        } else if Some(value_ty) == self.t_u16 || Some(value_ty) == self.t_f16 || Some(value_ty) == self.t_bf16 {
            2
        } else if Some(value_ty) == self.t_u8 {
            1
        } else if self.coop_mat_types.values().any(|&id| id == value_ty) {
            64
        } else {
            4
        };
        self.function_var_bytes = self.function_var_bytes.saturating_add(byte_size);
        let ptr_ty = self.ty_ptr(sc::FUNCTION, value_ty);
        let var_id = self.fresh_id();
        if let Some(rc) = self.reg_class_for_ty(value_ty) {
            self.verifier
                .define_mutable(ValueKey::new(rc, var_id), Uniformity::Workgroup);
        }
        let mut inst = Vec::with_capacity(4);
        push_inst(&mut inst, op::VARIABLE, &[ptr_ty, var_id, sc::FUNCTION]);
        self.func_vars.push(inst);
        var_id
    }

    fn read_u32(&mut self, r: SpirvU32) -> u32 {
        match r.0 {
            SpirvRef::Ssa(id) => id,
            SpirvRef::Var(var) => {
                let ty = self.ty_u32();
                let dst = self.fresh_id();
                self.emit_body(op::LOAD, &[ty, dst, var]);
                dst
            }
        }
    }

    fn read_u64(&mut self, r: SpirvU64) -> u32 {
        match r.0 {
            SpirvRef::Ssa(id) => id,
            SpirvRef::Var(var) => {
                let ty = self.ty_u64();
                let dst = self.fresh_id();
                self.emit_body(op::LOAD, &[ty, dst, var]);
                dst
            }
        }
    }

    fn read_f32(&mut self, r: SpirvF32) -> u32 {
        match r.0 {
            SpirvRef::Ssa(id) => id,
            SpirvRef::Var(var) => {
                let ty = self.ty_f32();
                let dst = self.fresh_id();
                self.emit_body(op::LOAD, &[ty, dst, var]);
                dst
            }
        }
    }

    fn read_f16x2(&mut self, r: SpirvF16x2) -> u32 {
        match r.0 {
            SpirvRef::Ssa(id) => id,
            SpirvRef::Var(var) => {
                let ty = self.ty_v2f16();
                let dst = self.fresh_id();
                self.emit_body(op::LOAD, &[ty, dst, var]);
                dst
            }
        }
    }

    // ---- Push Constant & Builtin accessors ----

    fn ensure_pc_var(&mut self) -> u32 {
        if self.pc_struct_id.is_none() {
            self.pc_struct_id = Some(self.fresh_id());
        }
        if let Some(id) = self.pc_var_id {
            id
        } else {
            let id = self.fresh_id();
            self.pc_var_id = Some(id);
            id
        }
    }

    fn load_runtime_arguments_addr_prolog(&mut self) -> u32 {
        let pc_var = self.ensure_pc_var();
        let u64_ty = self.ty_u64();
        let ptr_ty = self.ty_ptr(sc::PUSH_CONSTANT, u64_ty);
        let idx_0 = self.get_const_u32(0);
        let ptr = self.fresh_id();
        self.emit_prolog(op::ACCESS_CHAIN, &[ptr_ty, ptr, pc_var, idx_0]);
        let dst = self.fresh_id();
        self.emit_prolog(op::LOAD, &[u64_ty, dst, ptr]);
        dst
    }

    fn bda_ptr_const_offset_prolog(
        &mut self,
        pointee_ty: u32,
        base_id: u32,
        byte_offset: u64,
    ) -> u32 {
        let addr64 = if byte_offset == 0 {
            base_id
        } else {
            let u64_ty = self.ty_u64();
            let off64 = self.get_const_u64(byte_offset);
            let sum = self.fresh_id();
            self.emit_prolog(op::I_ADD, &[u64_ty, sum, base_id, off64]);
            sum
        };
        let ptr_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, pointee_ty);
        let ptr = self.fresh_id();
        self.emit_prolog(op::CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr64]);
        ptr
    }

    fn load_runtime_arg(&mut self, byte_offset: u64, value_ty: u32, align: u32) -> u32 {
        // Hoist runtime argument loads into the entry block so they dominate every branch/loop.
        let args_addr = self.load_runtime_arguments_addr_prolog();
        let ptr = self.bda_ptr_const_offset_prolog(value_ty, args_addr, byte_offset);
        let dst = self.fresh_id();
        self.emit_prolog(
            op::LOAD,
            &[
                value_ty,
                dst,
                ptr,
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
                align,
            ],
        );
        dst
    }

    fn load_builtin_u32(&mut self, is_workgroup_id: bool, comp: u32) -> SpirvU32 {
        let _ = self.ty_v3u32();
        let var_id = if is_workgroup_id {
            if let Some(id) = self.wgid_var_id {
                id
            } else {
                let id = self.fresh_id();
                self.wgid_var_id = Some(id);
                id
            }
        } else if let Some(id) = self.lid_var_id {
            id
        } else {
            let id = self.fresh_id();
            self.lid_var_id = Some(id);
            id
        };
        let u32_ty = self.ty_u32();
        let ptr_u32 = self.ty_ptr(sc::INPUT, u32_ty);
        let idx_c = self.get_const_u32(comp);
        let ptr = self.fresh_id();
        self.emit_body(op::ACCESS_CHAIN, &[ptr_u32, ptr, var_id, idx_c]);
        let dst = self.fresh_id();
        self.emit_body(op::LOAD, &[u32_ty, dst, ptr]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    // ---- BDA PhysicalStorageBuffer addressing ----

    /// Compute a `PhysicalStorageBuffer` pointer from `(base: U64, byte_offset: U32)`.
    /// Constant `0` offset converts `base` directly without adding.
    fn ty_bda_runtime_buf(&mut self, elem_ty: u32, elem_bytes: u32) -> u32 {
        if let Some(&(_, struct_ty)) = self.coop_bda_buffers.get(&(elem_ty, elem_bytes)) {
            return struct_ty;
        }
        let rta_ty = self.fresh_id();
        let struct_ty = self.fresh_id();
        self.coop_bda_buffers
            .insert((elem_ty, elem_bytes), (rta_ty, struct_ty));
        struct_ty
    }

    /// Compute a `PhysicalStorageBuffer` element pointer via a `Block`-decorated
    /// `RuntimeArray` with explicit `ArrayStride = elem_bytes`. Required by
    /// `OpCooperativeMatrixStoreKHR` / `OpCooperativeMatrixLoadKHR` so drivers
    /// (e.g. Mesa RADV `spirv_to_nir`) step rows/columns by `stride * elem_bytes`.
    fn bda_coop_elem_ptr(
        &mut self,
        elem_ty: u32,
        elem_bytes: u32,
        base: SpirvU64,
        byte_offset: SpirvU32,
    ) -> u32 {
        let struct_ty = self.ty_bda_runtime_buf(elem_ty, elem_bytes);
        let buf_ptr = self.bda_ptr(struct_ty, base, byte_offset);
        let ptr_elem_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, elem_ty);
        let c0 = self.get_const_u32(0);
        let elem_ptr = self.fresh_id();
        self.emit_body(op::ACCESS_CHAIN, &[ptr_elem_ty, elem_ptr, buf_ptr, c0, c0]);
        elem_ptr
    }

    fn bda_coop_elem_ptr_u64(
        &mut self,
        elem_ty: u32,
        elem_bytes: u32,
        base: SpirvU64,
        byte_offset: SpirvU64,
    ) -> u32 {
        let struct_ty = self.ty_bda_runtime_buf(elem_ty, elem_bytes);
        let buf_ptr = self.bda_ptr_u64(struct_ty, base, byte_offset);
        let ptr_elem_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, elem_ty);
        let c0 = self.get_const_u32(0);
        let elem_ptr = self.fresh_id();
        self.emit_body(op::ACCESS_CHAIN, &[ptr_elem_ty, elem_ptr, buf_ptr, c0, c0]);
        elem_ptr
    }

    fn bda_ptr_u64(&mut self, pointee_ty: u32, base: SpirvU64, byte_offset: SpirvU64) -> u32 {
        let base_id = self.read_u64(base);
        let off_id = self.read_u64(byte_offset);
        let u64_ty = self.ty_u64();
        let sum = self.fresh_id();
        self.emit_body(op::I_ADD, &[u64_ty, sum, base_id, off_id]);
        let ptr_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, pointee_ty);
        let ptr = self.fresh_id();
        self.emit_body(op::CONVERT_U_TO_PTR, &[ptr_ty, ptr, sum]);
        ptr
    }

    fn bda_ptr(&mut self, pointee_ty: u32, base: SpirvU64, byte_offset: SpirvU32) -> u32 {
        let base_id = self.read_u64(base);
        let off_id = self.read_u32(byte_offset);
        let addr64 = if self.const_u32_rev.get(&off_id).copied() == Some(0) {
            base_id
        } else {
            let u64_ty = self.ty_u64();
            let off64 = self.fresh_id();
            self.emit_body(op::U_CONVERT, &[u64_ty, off64, off_id]);
            let sum = self.fresh_id();
            self.emit_body(op::I_ADD, &[u64_ty, sum, base_id, off64]);
            sum
        };
        let ptr_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, pointee_ty);
        let ptr = self.fresh_id();
        self.emit_body(op::CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr64]);
        ptr
    }

    // ---- Workgroup Shared Memory ----

    fn ensure_smem_var(&mut self) -> u32 {
        if let Some(id) = self.smem_var_id {
            return id;
        }
        let id = self.fresh_id();
        self.smem_var_id = Some(id);
        id
    }

    fn smem_word_ptr(&mut self, byte_offset_ssa: u32) -> u32 {
        let smem_var = self.ensure_smem_var();
        let u32_ty = self.ty_u32();
        let c2 = self.get_const_u32(2);
        let word_idx = self.fresh_id();
        self.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, word_idx, byte_offset_ssa, c2]);
        let ptr_wg_u32 = self.ty_ptr(sc::WORKGROUP, u32_ty);
        let ptr = self.fresh_id();
        self.emit_body(op::ACCESS_CHAIN, &[ptr_wg_u32, ptr, smem_var, word_idx]);
        ptr
    }

    fn validate_atomic_scope(&mut self, scope: MemScope) -> Result<u32, String> {
        match scope {
            MemScope::Subgroup => Ok(scope::SUBGROUP),
            MemScope::Workgroup => Ok(scope::WORKGROUP),
            MemScope::Device => {
                self.capabilities
                    .insert(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
                Ok(scope::DEVICE)
            }
            MemScope::System => Err(
                "MemScope::System is forbidden on Vulkan SPIR-V (non-parked boundary rule: host waits must be split at publication)"
                    .to_string(),
            ),
        }
    }

    fn validate_mma_spec(&self, spec: MmaSpec) -> Result<(), String> {
        if !self.target.enable_coop_mat
            || !self.target.caps.contains(SpirvCapFlags::COOP_MAT_KHR)
            || self.target.max_spirv_version < (1, 6)
        {
            return Err(format!(
                "SPV_KHR_cooperative_matrix is not enabled on Vulkan target for MmaSpec {spec:?}"
            ));
        }
        if (spec.a == MmaElem::BF16 || spec.b == MmaElem::BF16 || spec.acc == MmaElem::BF16)
            && (!self.target.caps.contains(SpirvCapFlags::BF16_KHR)
                || self.target.max_spirv_version < (1, 6))
        {
            return Err(format!(
                "SPV_KHR_bfloat16 is not enabled on Vulkan target for MmaSpec {spec:?}"
            ));
        }
        if spec.block_scaled || spec.a == MmaElem::NvFp4 || spec.b == MmaElem::NvFp4 {
            return Err(format!(
                "NVFP4 / block-scaled MMA {spec:?} is SM120-only and unsupported on Vulkan SPIR-V"
            ));
        }
        match (spec.m, spec.n, spec.k, spec.a, spec.b, spec.acc) {
            (16, 16, 16, MmaElem::F16, MmaElem::F16, MmaElem::F32)
            | (16, 8, 16, MmaElem::F16, MmaElem::F16, MmaElem::F32)
            | (16, 16, 16, MmaElem::F16, MmaElem::F16, MmaElem::F16)
            | (16, 16, 16, MmaElem::BF16, MmaElem::BF16, MmaElem::F32)
            | (16, 16, 16, MmaElem::BF16, MmaElem::BF16, MmaElem::BF16)
            | (16, 16, 16, MmaElem::S8, MmaElem::S8, MmaElem::S32)
            | (16, 16, 32, MmaElem::S8, MmaElem::S8, MmaElem::S32) => Ok(()),
            _ => Err(format!(
                "unsupported Vulkan SPV_KHR_cooperative_matrix MmaSpec {spec:?}"
            )),
        }
    }

    fn elem_type_id(&mut self, elem: MmaElem) -> u32 {
        match elem {
            MmaElem::F16 => self.ty_f16(),
            MmaElem::BF16 => self.ty_bf16(),
            MmaElem::F32 => self.ty_f32(),
            MmaElem::S8 => self.ty_u8(),
            MmaElem::S32 => self.ty_s32(),
            _ => unreachable!("validated before elem_type_id"),
        }
    }

    fn bit_not_u32(&mut self, a: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::NOT, &[ty, dst, a]);
        dst
    }

    fn bit_and_u32(&mut self, a: u32, b: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::BITWISE_AND, &[ty, dst, a, b]);
        dst
    }

    fn bit_or_u32(&mut self, a: u32, b: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::BITWISE_OR, &[ty, dst, a, b]);
        dst
    }

    fn bit_xor_u32(&mut self, a: u32, b: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::BITWISE_XOR, &[ty, dst, a, b]);
        dst
    }

    /// Round an `f32` SSA value to IEEE 754 `bf16` (round-to-nearest-even,
    /// preserving NaN as a quiet NaN), returning the 16-bit payload in the low
    /// 16 bits of a `u32` (high 16 bits zero).
    fn f32_to_bf16_u32(&mut self, v_id: u32) -> u32 {
        let u32_ty = self.ty_u32();
        let bool_ty = self.ty_bool();
        let c1 = self.get_const_u32(1);
        let c16 = self.get_const_u32(16);
        let c_bias = self.get_const_u32(0x7FFF);
        let c_abs_mask = self.get_const_u32(0x7FFF_FFFF);
        let c_inf = self.get_const_u32(0x7F80_0000);
        let c_qnan_bit = self.get_const_u32(0x0040);

        let bits = self.fresh_id();
        self.emit_body(op::BITCAST, &[u32_ty, bits, v_id]);

        let shifted = self.fresh_id();
        self.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, shifted, bits, c16]);
        let lsb = self.bit_and_u32(shifted, c1);
        let bias = self.fresh_id();
        self.emit_body(op::I_ADD, &[u32_ty, bias, c_bias, lsb]);
        let rounded_bits = self.fresh_id();
        self.emit_body(op::I_ADD, &[u32_ty, rounded_bits, bits, bias]);
        let rounded = self.fresh_id();
        self.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, rounded, rounded_bits, c16]);

        let abs_bits = self.bit_and_u32(bits, c_abs_mask);
        let is_nan = self.fresh_id();
        self.emit_body(op::U_GREATER_THAN, &[bool_ty, is_nan, abs_bits, c_inf]);
        let qnan = self.bit_or_u32(shifted, c_qnan_bit);
        let dst = self.fresh_id();
        self.emit_body(op::SELECT, &[u32_ty, dst, is_nan, qnan, rounded]);
        dst
    }
}

// ---------------------------------------------------------------------------
// Public Emitter Wrapper
// ---------------------------------------------------------------------------

/// Thin Vulkan SPIR-V 1.6 emitter implementing [`SimtBuilder`].
pub struct SpirvEmitter {
    state: RefCell<SpirvState>,
}

impl SpirvEmitter {
    pub fn new(
        target: SpirvTarget,
        kernel_name: impl Into<String>,
        abi: DirectLaunchAbi,
    ) -> Self {
        Self {
            state: RefCell::new(SpirvState::new(target, kernel_name.into(), abi)),
        }
    }

    pub fn target(&self) -> SpirvTarget {
        self.state.borrow().target
    }

    pub fn abi(&self) -> DirectLaunchAbi {
        self.state.borrow().abi
    }

    /// Enable or disable `SPV_KHR_maximal_reconvergence` (`MaximallyReconvergesKHR`).
    ///
    /// Callers targeting a live Vulkan device should pass
    /// `device_info.maximal_reconvergence` so drivers without
    /// `VK_KHR_shader_maximal_reconvergence` do not reject `vkCreateShaderModule`.
    pub fn with_maximal_reconvergence(self, enabled: bool) -> Self {
        self.state.borrow_mut().enable_maximal_reconvergence = enabled;
        self
    }

    /// Enable `SaturatingAccumulationKHR` (`0x10`) on `S8 × S8 -> S32`
    /// `OpCooperativeMatrixMulAddKHR` instructions (required by Vulkan drivers
    /// such as Mesa RADV GFX11 whose `16×16×16 SINT8 -> SINT32` tuple reports
    /// `saturatingAccumulation = VK_TRUE`).
    pub fn with_s8_coop_mat_saturating(self, enabled: bool) -> Self {
        self.state.borrow_mut().s8_coop_mat_saturating = enabled;
        self
    }

    /// Enable or disable `SPV_KHR_maximal_reconvergence` (`MaximallyReconvergesKHR`).
    pub fn set_maximal_reconvergence(&self, enabled: bool) {
        self.state.borrow_mut().enable_maximal_reconvergence = enabled;
    }

    /// Whether `SPV_KHR_maximal_reconvergence` is enabled for this emitter.
    pub fn maximal_reconvergence_enabled(&self) -> bool {
        self.state.borrow().enable_maximal_reconvergence
    }

    /// Emit `OpCooperativeMatrixLengthKHR` returning the per-lane component count
    /// of the cooperative matrix accumulator type.
    pub fn coop_mat_length(&self, acc: &SpirvMmaAcc) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let dst = s.fresh_id();
        s.emit_body(
            op::COOPERATIVE_MATRIX_LENGTH_KHR,
            &[u32_ty, dst, acc.mat_type_id],
        );
        SpirvU32(SpirvRef::Ssa(dst))
    }

    /// Assemble the complete, `spirv-val --target-env vulkan1.3`-clean binary SPIR-V module,
    /// failing closed if required kernel metadata (`KernelMeta.block_threads > 0`) was not set.
    pub fn try_finish(&self) -> Result<SpirvModule, String> {
        let mut s = self.state.borrow_mut();

        // Require explicit LocalSize from KernelMeta (never silently substitute 64).
        let local_x = s
            .meta
            .and_then(|m| (m.block_threads > 0).then_some(m.block_threads))
            .ok_or_else(|| {
                format!(
                    "SPIR-V finish('{}') requires explicit KernelMeta.block_threads > 0 \
                     (cannot silently default LocalSize to 64)",
                    s.kernel_name
                )
            })?;

        // Ensure void type and void function type exist.
        let t_void = s.ty_void();
        let fn_ty_id = s.fresh_id();

        // Prepare fixed 16-byte PushConstant struct `{ uint64_t arguments_addr; uint64_t tables_addr; }`.
        let u64_ty = s.ty_u64();
        let _ = s.ensure_pc_var();
        let pc_field_types = vec![u64_ty, u64_ty];
        let pc_field_offsets = vec![0u32, 8u32];
        let pc_offset = 16u32;
        let pc_ptr_id = s
            .pc_struct_id
            .map(|sid| s.ty_ptr(sc::PUSH_CONSTANT, sid));

        // Prepare Builtin Input pointer types.
        let lid_ptr_id = if s.lid_var_id.is_some() {
            let v3 = s.ty_v3u32();
            Some(s.ty_ptr(sc::INPUT, v3))
        } else {
            None
        };
        let wgid_ptr_id = if s.wgid_var_id.is_some() {
            let v3 = s.ty_v3u32();
            Some(s.ty_ptr(sc::INPUT, v3))
        } else {
            None
        };

        // Prepare Workgroup shared memory array type if allocated or referenced.
        let smem_total_bytes = if s.smem_var_id.is_some() {
            align_up(s.smem_cursor_bytes.max(16), 16)
        } else {
            0
        };
        if smem_total_bytes > s.target.max_smem_bytes {
            return Err(format!(
                "SPIR-V kernel `{}` Workgroup shared memory ({smem_total_bytes} bytes) exceeds target max_smem_bytes ({} bytes)",
                s.kernel_name, s.target.max_smem_bytes
            ));
        }
        if s.function_var_bytes > s.target.max_thread_scratch_bytes {
            return Err(format!(
                "SPIR-V kernel `{}` private Function scratch ({} bytes) exceeds target max_thread_scratch_bytes ({} bytes)",
                s.kernel_name, s.function_var_bytes, s.target.max_thread_scratch_bytes
            ));
        }
        // Monotonically derive SPIR-V 1.5 (Vulkan 1.2) -> 1.6 (Vulkan 1.3) header version.
        if s.enable_maximal_reconvergence
            || s.capabilities.contains(&cap::DOT_PRODUCT)
            || s.capabilities.contains(&cap::COOPERATIVE_MATRIX_KHR)
            || s.capabilities.contains(&cap::BFLOAT16_TYPE_KHR)
        {
            s.require_spirv_version((1, 6), "vulkan1.3_feature");
        }
        s.verifier.finish()?;
        let spirv_version_word = if s.required_spirv_version <= (1, 5) {
            SPIRV_VERSION_1_5
        } else {
            SPIRV_VERSION_1_6
        };
        let (smem_arr_ty, smem_arr_len_const, smem_ptr_ty) = if s.smem_var_id.is_some() {
            let words = (smem_total_bytes / 4).max(4);
            let len_c = s.get_const_u32(words);
            let _ = s.ty_u32();
            let arr_ty = s.fresh_id();
            let ptr_ty = s.ty_ptr(sc::WORKGROUP, arr_ty);
            (Some(arr_ty), Some(len_c), Some(ptr_ty))
        } else {
            (None, None, None)
        };

        let local_size = [local_x, 1, 1];
        let required_subgroup_size = s
            .meta
            .and_then(|m| m.required_subgroup_size)
            .or(Some(s.target.subgroup_size));

        // ---- Assemble SPIR-V binary word stream in strict logical section order ----
        let bound = s.next_id;
        let mut words = Vec::with_capacity(s.entry_prolog.len() + s.body.len() + 256);

        // 0. Header (5 words)
        words.push(SPIRV_MAGIC);
        words.push(spirv_version_word);
        words.push(0); // Generator magic
        words.push(bound);
        words.push(0); // Schema

        // 1. OpCapability
        for &c in &s.capabilities {
            push_inst(&mut words, op::CAPABILITY, &[c]);
        }

        // 2. OpExtension
        let mut extensions = s.extensions.clone();
        if s.enable_maximal_reconvergence {
            extensions.insert("SPV_KHR_maximal_reconvergence");
        }
        for &ext in &extensions {
            push_inst_str(&mut words, op::EXTENSION, &[], ext);
        }

        // 3. OpExtInstImport
        push_inst_str(
            &mut words,
            op::EXT_INST_IMPORT,
            &[s.glsl_ext_id],
            "GLSL.std.450",
        );

        // 4. OpMemoryModel PhysicalStorageBuffer64 Vulkan
        push_inst(
            &mut words,
            op::MEMORY_MODEL,
            &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN],
        );

        // 5. OpEntryPoint GLCompute %main "<name>" %interfaces...
        let mut iface = Vec::new();
        if let Some(id) = s.pc_var_id {
            iface.push(id);
        }
        if let Some(id) = s.lid_var_id {
            iface.push(id);
        }
        if let Some(id) = s.wgid_var_id {
            iface.push(id);
        }
        if let Some(id) = s.smem_var_id {
            iface.push(id);
        }
        push_entry_point(
            &mut words,
            EXEC_MODEL_GL_COMPUTE,
            s.main_fn_id,
            &s.kernel_name,
            &iface,
        );

        // 6. OpExecutionMode
        push_inst(
            &mut words,
            op::EXECUTION_MODE,
            &[
                s.main_fn_id,
                EXEC_MODE_LOCAL_SIZE,
                local_size[0],
                local_size[1],
                local_size[2],
            ],
        );
        if s.enable_maximal_reconvergence {
            push_inst(
                &mut words,
                op::EXECUTION_MODE,
                &[s.main_fn_id, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR],
            );
        }

        // 7. Debug names (optional, aids spirv-dis readability)
        push_inst_str(&mut words, op::NAME, &[s.main_fn_id], &s.kernel_name);
        if let Some(id) = s.pc_var_id {
            push_inst_str(&mut words, op::NAME, &[id], "push_constants");
        }
        if let Some(id) = s.smem_var_id {
            push_inst_str(&mut words, op::NAME, &[id], "workgroup_smem");
        }

        // 8. Annotations (OpDecorate / OpMemberDecorate)
        let mut coop_bda_entries: Vec<((u32, u32), (u32, u32))> = s
            .coop_bda_buffers
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        coop_bda_entries.sort_by_key(|&(_, (_, struct_ty))| struct_ty);
        for &((_, elem_bytes), (rta_ty, struct_ty)) in &coop_bda_entries {
            push_inst(
                &mut words,
                op::DECORATE,
                &[rta_ty, dec::ARRAY_STRIDE, elem_bytes],
            );
            push_inst(&mut words, op::DECORATE, &[struct_ty, dec::BLOCK]);
            push_inst(
                &mut words,
                op::MEMBER_DECORATE,
                &[struct_ty, 0, dec::OFFSET, 0],
            );
        }
        if let Some(sid) = s.pc_struct_id {
            push_inst(&mut words, op::DECORATE, &[sid, dec::BLOCK]);
            for (idx, &off) in pc_field_offsets.iter().enumerate() {
                push_inst(
                    &mut words,
                    op::MEMBER_DECORATE,
                    &[sid, idx as u32, dec::OFFSET, off],
                );
            }
        }
        if let Some(id) = s.lid_var_id {
            push_inst(
                &mut words,
                op::DECORATE,
                &[id, dec::BUILT_IN, builtin::LOCAL_INVOCATION_ID],
            );
        }
        if let Some(id) = s.wgid_var_id {
            push_inst(
                &mut words,
                op::DECORATE,
                &[id, dec::BUILT_IN, builtin::WORKGROUP_ID],
            );
        }
        for &id in &s.no_contraction_ids {
            push_inst(&mut words, op::DECORATE, &[id, dec::NO_CONTRACTION]);
        }

        // 9. Types, Constants, Global Variables (strict dependency order)

        // 9a. Scalar & vector types
        push_inst(&mut words, op::TYPE_VOID, &[t_void]);
        if let Some(id) = s.t_bool {
            push_inst(&mut words, op::TYPE_BOOL, &[id]);
        }
        if let Some(id) = s.t_u8 {
            push_inst(&mut words, op::TYPE_INT, &[id, 8, 0]);
        }
        if let Some(id) = s.t_u16 {
            push_inst(&mut words, op::TYPE_INT, &[id, 16, 0]);
        }
        if let Some(id) = s.t_u32 {
            push_inst(&mut words, op::TYPE_INT, &[id, 32, 0]);
        }
        if let Some(id) = s.t_s32 {
            push_inst(&mut words, op::TYPE_INT, &[id, 32, 1]);
        }
        if let Some(id) = s.t_u64 {
            push_inst(&mut words, op::TYPE_INT, &[id, 64, 0]);
        }
        if let Some(id) = s.t_f16 {
            push_inst(&mut words, op::TYPE_FLOAT, &[id, 16]);
        }
        if let Some(id) = s.t_bf16 {
            push_inst(
                &mut words,
                op::TYPE_FLOAT,
                &[id, 16, FP_ENCODING_BFLOAT16_KHR],
            );
        }
        if let Some(id) = s.t_f32 {
            push_inst(&mut words, op::TYPE_FLOAT, &[id, 32]);
        }
        if let Some(id) = s.t_v2f16 {
            let f16_id = s.t_f16.expect("f16 type exists for v2f16");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, f16_id, 2]);
        }
        if let Some(id) = s.t_v2f32 {
            let f32_id = s.t_f32.expect("f32 type exists for v2f32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, f32_id, 2]);
        }
        if let Some(id) = s.t_v2u32 {
            let u32_id = s.t_u32.expect("u32 type exists for v2u32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, u32_id, 2]);
        }
        if let Some(id) = s.t_v3u32 {
            let u32_id = s.t_u32.expect("u32 type exists for v3u32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, u32_id, 3]);
        }
        if let Some(id) = s.t_v4u32 {
            let u32_id = s.t_u32.expect("u32 type exists for v4u32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, u32_id, 4]);
        }

        // 9b. Scalar constants (deterministic order by value)
        if let Some(id) = s.const_bool[0] {
            let b_ty = s.t_bool.expect("bool type exists");
            push_inst(&mut words, op::CONSTANT_FALSE, &[b_ty, id]);
        }
        if let Some(id) = s.const_bool[1] {
            let b_ty = s.t_bool.expect("bool type exists");
            push_inst(&mut words, op::CONSTANT_TRUE, &[b_ty, id]);
        }
        if let Some(u32_ty) = s.t_u32 {
            let mut entries: Vec<(u32, u32)> = s.const_u32.iter().map(|(&v, &id)| (v, id)).collect();
            entries.sort_by_key(|&(v, _)| v);
            for (v, id) in entries {
                push_inst(&mut words, op::CONSTANT, &[u32_ty, id, v]);
            }
        }
        if let Some(s32_ty) = s.t_s32 {
            let mut entries: Vec<(i32, u32)> = s.const_s32.iter().map(|(&v, &id)| (v, id)).collect();
            entries.sort_by_key(|&(v, _)| v);
            for (v, id) in entries {
                push_inst(&mut words, op::CONSTANT, &[s32_ty, id, v as u32]);
            }
        }
        if let Some(u64_ty) = s.t_u64 {
            let mut entries: Vec<(u64, u32)> = s.const_u64.iter().map(|(&v, &id)| (v, id)).collect();
            entries.sort_by_key(|&(v, _)| v);
            for (v, id) in entries {
                push_inst(
                    &mut words,
                    op::CONSTANT,
                    &[u64_ty, id, v as u32, (v >> 32) as u32],
                );
            }
        }
        if let Some(f32_ty) = s.t_f32 {
            let mut entries: Vec<(u32, u32)> = s.const_f32.iter().map(|(&b, &id)| (b, id)).collect();
            entries.sort_by_key(|&(b, _)| b);
            for (bits, id) in entries {
                push_inst(&mut words, op::CONSTANT, &[f32_ty, id, bits]);
            }
        }

        // 9c. Composite types (Workgroup array, CooperativeMatrixKHR, PushConstant struct)
        if let (Some(arr_ty), Some(len_c)) = (smem_arr_ty, smem_arr_len_const) {
            let u32_ty = s.t_u32.expect("u32 type exists for smem array");
            push_inst(&mut words, op::TYPE_ARRAY, &[arr_ty, u32_ty, len_c]);
        }

        for &(arr_ty, len_c, init_id, _, ref elem_ids) in s.const_u32_tables.values() {
            let u32_ty = s.t_u32.expect("u32 type exists for const u32 table");
            push_inst(&mut words, op::TYPE_ARRAY, &[arr_ty, u32_ty, len_c]);
            let mut ops = Vec::with_capacity(2 + elem_ids.len());
            ops.push(arr_ty);
            ops.push(init_id);
            ops.extend_from_slice(elem_ids);
            push_inst(&mut words, op::CONSTANT_COMPOSITE, &ops);
        }

        let mut coop_entries: Vec<(CoopMatKey, u32)> =
            s.coop_mat_types.iter().map(|(&k, &id)| (k, id)).collect();
        coop_entries.sort_by_key(|&(_, id)| id);
        for (key, mat_id) in coop_entries {
            let elem_ty = match key.elem {
                MmaElem::F16 => s.t_f16.expect("f16 type exists"),
                MmaElem::BF16 => s.t_bf16.expect("bf16 type exists"),
                MmaElem::F32 => s.t_f32.expect("f32 type exists"),
                MmaElem::S8 => s.t_u8.expect("u8 type exists"),
                MmaElem::S32 => s.t_s32.expect("s32 type exists"),
                _ => unreachable!(),
            };
            let sc_c = s.const_u32[&scope::SUBGROUP];
            let r_c = s.const_u32[&key.rows];
            let c_c = s.const_u32[&key.cols];
            let u_c = s.const_u32[&key.use_kind];
            push_inst(
                &mut words,
                op::TYPE_COOPERATIVE_MATRIX_KHR,
                &[mat_id, elem_ty, sc_c, r_c, c_c, u_c],
            );
        }

        let mut null_entries: Vec<(u32, u32)> =
            s.const_nulls.iter().map(|(&ty, &id)| (ty, id)).collect();
        null_entries.sort_by_key(|&(_, id)| id);
        for (ty_id, null_id) in null_entries {
            push_inst(&mut words, op::CONSTANT_NULL, &[ty_id, null_id]);
        }

        if let Some(sid) = s.pc_struct_id {
            let mut ops = Vec::with_capacity(1 + pc_field_types.len());
            ops.push(sid);
            ops.extend_from_slice(&pc_field_types);
            push_inst(&mut words, op::TYPE_STRUCT, &ops);
        }

        for &((elem_ty, _), (rta_ty, struct_ty)) in &coop_bda_entries {
            push_inst(&mut words, op::TYPE_RUNTIME_ARRAY, &[rta_ty, elem_ty]);
            push_inst(&mut words, op::TYPE_STRUCT, &[struct_ty, rta_ty]);
        }

        // 9d. Pointer types
        let mut ptr_entries: Vec<((u32, u32), u32)> =
            s.ptr_types.iter().map(|(&k, &id)| (k, id)).collect();
        ptr_entries.sort_by_key(|&(_, id)| id);
        for ((storage_class, pointee), ptr_id) in ptr_entries {
            push_inst(
                &mut words,
                op::TYPE_POINTER,
                &[ptr_id, storage_class, pointee],
            );
        }

        // 9e. Function type
        push_inst(&mut words, op::TYPE_FUNCTION, &[fn_ty_id, t_void]);

        // 9f. Global variables
        if let (Some(var_id), Some(ptr_id)) = (s.pc_var_id, pc_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::PUSH_CONSTANT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.lid_var_id, lid_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::INPUT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.wgid_var_id, wgid_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::INPUT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.smem_var_id, smem_ptr_ty) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::WORKGROUP]);
        }

        // 10. Main compute function
        push_inst(
            &mut words,
            op::FUNCTION,
            &[t_void, s.main_fn_id, 0, fn_ty_id],
        );
        push_inst(&mut words, op::LABEL, &[s.entry_lbl_id]);
        for fv in &s.func_vars {
            words.extend_from_slice(fv);
        }
        words.extend_from_slice(&s.entry_prolog);
        words.extend_from_slice(&s.body);
        push_inst(&mut words, op::RETURN, &[]);
        push_inst(&mut words, op::FUNCTION_END, &[]);

        Ok(SpirvModule {
            words,
            entry_point: s.kernel_name.clone(),
            local_size,
            required_subgroup_size,
            push_constant_bytes: align_up(pc_offset, 4),
            smem_bytes: smem_total_bytes,
            abi: s.abi,
            reads_subgroups: s.reads_subgroups,
        })
    }

    /// Assemble the complete, `spirv-val --target-env vulkan1.3`-clean binary SPIR-V module.
    ///
    /// Panics if required kernel metadata (`KernelMeta.block_threads > 0`) was not set;
    /// use [`Self::try_finish`] to handle missing metadata as `Err`.
    pub fn finish(&self) -> SpirvModule {
        self.try_finish()
            .unwrap_or_else(|err| panic!("SpirvEmitter::finish invariant violated: {err}"))
    }
}

// ---------------------------------------------------------------------------
// SimtBuilder Implementation
// ---------------------------------------------------------------------------

impl SimtBuilder for SpirvEmitter {
    type U16 = SpirvU16;
    type U32 = SpirvU32;
    type S32 = SpirvS32;
    type U64 = SpirvU64;
    type F32 = SpirvF32;
    type F16x2 = SpirvF16x2;
    type BF16x2 = SpirvBF16x2;
    type Pred = SpirvPred;
    type MmaAcc = SpirvMmaAcc;
    type MmaFrag = SpirvMmaFrag;

    // ---- Kernel Metadata & ABI ----

    fn set_kernel_meta(&self, meta: KernelMeta) {
        self.state.borrow_mut().meta = Some(meta);
    }

    fn set_exact_math(&self, exact: bool) {
        self.state.borrow_mut().exact_math = exact;
    }

    fn set_buffer_coherence(&self, buf_ordinal: usize, coherence: StorageCoherence) {
        let mut s = self.state.borrow_mut();
        let entry = s
            .buf_coherence
            .entry(buf_ordinal)
            .or_insert(StorageCoherence::DeviceLocal);
        *entry = entry.merge(coherence);
    }

    fn mark_ptr_system_coherent(&self, ptr: Self::U64) {
        let mut s = self.state.borrow_mut();
        let key = SpirvState::u64_key(ptr);
        if let Some(&ord) = s.u64_buf_ordinal.get(&key) {
            let entry = s
                .buf_coherence
                .entry(ord)
                .or_insert(StorageCoherence::DeviceLocal);
            *entry = entry.merge(StorageCoherence::Awaited);
        } else {
            let entry = s
                .scalar_coherence
                .entry(key)
                .or_insert(StorageCoherence::DeviceLocal);
            *entry = entry.merge(StorageCoherence::Awaited);
        }
    }

    fn is_base_system_coherent(&self, ptr: Self::U64) -> bool {
        self.state.borrow().is_system_coherent_base(ptr)
    }

    fn block_threads(&self) -> Option<u32> {
        self.state.borrow().meta.map(|m| m.block_threads)
    }

    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let buffer_count = s.abi.buffer_count;
        assert!(
            ordinal < buffer_count,
            "load_buf_base({ordinal}) out of bounds for DirectLaunchAbi buffer_count={buffer_count}"
        );
        let u64_ty = s.ty_u64();
        let byte_offset = (ordinal as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, u64_ty, 8);
        s.u64_buf_ordinal.insert(dst, ordinal);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst), Uniformity::Workgroup);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn load_param_u32(&self, word_idx: usize) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        assert!(
            word_idx < word_count,
            "load_param_u32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let u32_ty = s.ty_u32();
        let byte_offset = ((buffer_count + 1 + word_idx) as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, u32_ty, 4);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst), Uniformity::Workgroup);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn load_param_u64(&self, word_idx: usize) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        assert!(
            word_idx < word_count,
            "load_param_u64({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let u64_ty = s.ty_u64();
        let byte_offset = ((buffer_count + 1 + word_idx) as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, u64_ty, 8);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst), Uniformity::Workgroup);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn load_param_f32(&self, word_idx: usize) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        assert!(
            word_idx < word_count,
            "load_param_f32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let f32_ty = s.ty_f32();
        let byte_offset = ((buffer_count + 1 + word_idx) as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, f32_ty, 4);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, dst), Uniformity::Workgroup);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn const_u32(&self, v: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let id = s.get_const_u32(v);
        s.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, id), Uniformity::Workgroup);
        SpirvU32(SpirvRef::Ssa(id))
    }

    fn const_s32(&self, v: i32) -> Self::S32 {
        let id = self.state.borrow_mut().get_const_s32(v);
        SpirvS32(id)
    }

    fn const_u64(&self, v: u64) -> Self::U64 {
        let id = self.state.borrow_mut().get_const_u64(v);
        SpirvU64(SpirvRef::Ssa(id))
    }

    fn const_f32(&self, v: f32) -> Self::F32 {
        let id = self.state.borrow_mut().get_const_f32(v);
        SpirvF32(SpirvRef::Ssa(id))
    }

    fn const_pred(&self, v: bool) -> Self::Pred {
        let id = self.state.borrow_mut().get_const_bool(v);
        SpirvPred(id)
    }

    // ---- Mutable Loop-Carried Cells ----

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let var = s.alloc_func_var(ty);
        let init_id = s.read_f32(init);
        s.emit_body(op::STORE, &[var, init_id]);
        SpirvF32(SpirvRef::Var(var))
    }

    fn assign_f32(&self, dst: Self::F32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_f32 called on non-mutable SSA value");
        };
        let val_id = s.read_f32(val);
        s.emit_body(op::STORE, &[var, val_id]);
    }

    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_v2f16();
        let var = s.alloc_func_var(ty);
        let init_id = s.read_f16x2(init);
        s.emit_body(op::STORE, &[var, init_id]);
        SpirvF16x2(SpirvRef::Var(var))
    }

    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_f16x2 called on non-mutable SSA value");
        };
        let val_id = s.read_f16x2(val);
        s.emit_body(op::STORE, &[var, val_id]);
    }

    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let var = s.alloc_func_var(ty);
        let init_id = s.read_u32(init);
        s.emit_body(op::STORE, &[var, init_id]);
        SpirvU32(SpirvRef::Var(var))
    }

    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_u32 called on non-mutable SSA value");
        };
        let val_id = s.read_u32(val);
        s.emit_body(op::STORE, &[var, val_id]);
    }

    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u64();
        let var = s.alloc_func_var(ty);
        let init_id = s.read_u64(init);
        s.emit_body(op::STORE, &[var, init_id]);
        s.propagate_u64_coherence(var, init);
        SpirvU64(SpirvRef::Var(var))
    }

    fn assign_u64(&self, dst: Self::U64, val: Self::U64) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_u64 called on non-mutable SSA value");
        };
        let val_id = s.read_u64(val);
        s.emit_body(op::STORE, &[var, val_id]);
        s.propagate_u64_coherence(var, val);
    }

    // ---- Scalar & Bitwise ALU ----

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(a.0)))
            .join(
                s.verifier
                    .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(b.0))),
            );
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        s.verifier.define(ValueKey::new(RegClass::U32, dst), u);
        s.emit_body(op::I_ADD, &[ty, dst, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        s.emit_body(op::I_SUB, &[ty, dst, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        s.emit_body(op::I_MUL, &[ty, dst, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let sh_id = s.read_u32(shift);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids SPIR-V UB when `shift >= 32`; fold compile-time constants to skip `OpBitwiseAnd`.
        let masked_sh = if let Some(&c) = s.const_u32_rev.get(&sh_id) {
            if c < 32 {
                sh_id
            } else {
                s.get_const_u32(c & 31)
            }
        } else {
            let mask_id = s.get_const_u32(31);
            s.bit_and_u32(sh_id, mask_id)
        };
        let dst = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[ty, dst, a_id, masked_sh]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let sh_id = s.read_u32(shift);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids SPIR-V UB when `shift >= 32`; fold compile-time constants to skip `OpBitwiseAnd`.
        let masked_sh = if let Some(&c) = s.const_u32_rev.get(&sh_id) {
            if c < 32 {
                sh_id
            } else {
                s.get_const_u32(c & 31)
            }
        } else {
            let mask_id = s.get_const_u32(31);
            s.bit_and_u32(sh_id, mask_id)
        };
        let dst = s.fresh_id();
        s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[ty, dst, a_id, masked_sh]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let sh_id = s.read_u32(shift);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Fold compile-time constants to skip `OpBitwiseAnd`.
        let masked_sh = if let Some(&c) = s.const_u32_rev.get(&sh_id) {
            if c < 32 {
                sh_id
            } else {
                s.get_const_u32(c & 31)
            }
        } else {
            let mask_id = s.get_const_u32(31);
            s.bit_and_u32(sh_id, mask_id)
        };
        let dst = s.fresh_id();
        s.emit_body(op::SHIFT_RIGHT_ARITHMETIC, &[ty, dst, a_id, masked_sh]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.bit_and_u32(a_id, b_id);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.bit_or_u32(a_id, b_id);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.bit_xor_u32(a_id, b_id);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let a_id = s.read_u32(a);
        let dst = s.bit_not_u32(a_id);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let bool_ty = s.ty_bool();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let zero = s.get_const_u32(0);
        let one = s.get_const_u32(1);
        let nz = s.fresh_id();
        s.emit_body(op::I_NOT_EQUAL, &[bool_ty, nz, b_id, zero]);
        let safe_b = s.fresh_id();
        s.emit_body(op::SELECT, &[u32_ty, safe_b, nz, b_id, one]);
        let raw = s.fresh_id();
        s.emit_body(op::U_DIV, &[u32_ty, raw, a_id, safe_b]);
        let dst = s.fresh_id();
        s.emit_body(op::SELECT, &[u32_ty, dst, nz, raw, zero]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let bool_ty = s.ty_bool();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let zero = s.get_const_u32(0);
        let one = s.get_const_u32(1);
        let nz = s.fresh_id();
        s.emit_body(op::I_NOT_EQUAL, &[bool_ty, nz, b_id, zero]);
        let safe_b = s.fresh_id();
        s.emit_body(op::SELECT, &[u32_ty, safe_b, nz, b_id, one]);
        let raw = s.fresh_id();
        s.emit_body(op::U_MOD, &[u32_ty, raw, a_id, safe_b]);
        let dst = s.fresh_id();
        s.emit_body(op::SELECT, &[u32_ty, dst, nz, raw, zero]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u64_ty = s.ty_u64();
        let u32_ty = s.ty_u32();
        let lhs_id = s.read_u64(lhs);
        let rhs_id = s.get_const_u64(u64::from(rhs));
        let rem64 = s.fresh_id();
        s.emit_body(op::U_MOD, &[u64_ty, rem64, lhs_id, rhs_id]);
        let dst = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u32_ty, dst, rem64]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u64_ty = s.ty_u64();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.emit_body(op::I_SUB, &[u64_ty, dst, a_id, b_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u64_ty = s.ty_u64();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.emit_body(op::I_MUL, &[u64_ty, dst, a_id, b_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u64_ty = s.ty_u64();
        let u32_ty = s.ty_u32();
        let a_id = s.read_u64(a);
        let sh_id = s.read_u32(shift);
        let mask63 = s.get_const_u32(63);
        let masked = s.fresh_id();
        s.emit_body(op::BITWISE_AND, &[u32_ty, masked, sh_id, mask63]);
        let dst = s.fresh_id();
        s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u64_ty, dst, a_id, masked]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u64_ty = s.ty_u64();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.emit_body(op::U_DIV, &[u64_ty, dst, a_id, b_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u64_ty = s.ty_u64();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.emit_body(op::U_MOD, &[u64_ty, dst, a_id, b_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let u64_ty = s.ty_u64();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let a64 = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u64_ty, a64, a_id]);
        let b64 = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u64_ty, b64, b_id]);
        let dst = s.fresh_id();
        s.emit_body(op::I_MUL, &[u64_ty, dst, a64, b64]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let c_id = s.read_u32(c);

        // Fast-path common SWAR LUTs (0xEA = (a & b) | c).
        let res = match imm_lut {
            0x00 => s.get_const_u32(0),
            0xFF => s.get_const_u32(u32::MAX),
            0xEA => {
                let ab = s.bit_and_u32(a_id, b_id);
                s.bit_or_u32(ab, c_id)
            }
            0x80 => {
                let ab = s.bit_and_u32(a_id, b_id);
                s.bit_and_u32(ab, c_id)
            }
            0xFE => {
                let ab = s.bit_or_u32(a_id, b_id);
                s.bit_or_u32(ab, c_id)
            }
            0x96 => {
                let ab = s.bit_xor_u32(a_id, b_id);
                s.bit_xor_u32(ab, c_id)
            }
            _ => {
                // General 3-input Boolean sum-of-minterms synthesis (bit i corresponds to
                // a=(i>>2)&1, b=(i>>1)&1, c=i&1 per PTX lop3 truth table: ta=0xF0, tb=0xCC, tc=0xAA).
                let na = s.bit_not_u32(a_id);
                let nb = s.bit_not_u32(b_id);
                let nc = s.bit_not_u32(c_id);
                let mut acc: Option<u32> = None;
                for m in 0..8u8 {
                    if (imm_lut & (1u8 << m)) != 0 {
                        let va = if (m & 4) != 0 { a_id } else { na };
                        let vb = if (m & 2) != 0 { b_id } else { nb };
                        let vc = if (m & 1) != 0 { c_id } else { nc };
                        let t0 = s.bit_and_u32(va, vb);
                        let term = s.bit_and_u32(t0, vc);
                        acc = Some(match acc {
                            None => term,
                            Some(prev) => s.bit_or_u32(prev, term),
                        });
                    }
                }
                acc.unwrap_or_else(|| s.get_const_u32(0))
            }
        };
        SpirvU32(SpirvRef::Ssa(res))
    }

    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let mask_ff = s.get_const_u32(0xFF);

        let mut acc: Option<u32> = None;
        for out_byte in 0..4u32 {
            let sel = (selector >> (out_byte * 4)) & 0x7;
            let src = if sel < 4 { a_id } else { b_id };
            let src_shift = (sel & 3) * 8;
            let extracted = if src_shift == 0 {
                s.bit_and_u32(src, mask_ff)
            } else {
                let sh_c = s.get_const_u32(src_shift);
                let shifted = s.fresh_id();
                s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[ty, shifted, src, sh_c]);
                s.bit_and_u32(shifted, mask_ff)
            };
            let placed = if out_byte == 0 {
                extracted
            } else {
                let sh_c = s.get_const_u32(out_byte * 8);
                let shifted = s.fresh_id();
                s.emit_body(op::SHIFT_LEFT_LOGICAL, &[ty, shifted, extracted, sh_c]);
                shifted
            };
            acc = Some(match acc {
                None => placed,
                Some(prev) => s.bit_or_u32(prev, placed),
            });
        }
        SpirvU32(SpirvRef::Ssa(acc.unwrap()))
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let dst = s.fresh_id();
        s.emit_body(op::F_ADD, &[ty, dst, a_id, b_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let dst = s.fresh_id();
        s.emit_body(op::F_MUL, &[ty, dst, a_id, b_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let c_id = s.read_f32(c);
        let dst = s.fresh_id();
        s.emit_fma(ty, dst, a_id, b_id, c_id);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::UMIN, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::UMAX, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let s32_ty = s.ty_s32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let sa = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sa, a_id]);
        let sb = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sb, b_id]);
        let sres = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[s32_ty, sres, ext, glsl::SMIN, sa, sb]);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[u32_ty, dst, sres]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let s32_ty = s.ty_s32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let sa = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sa, a_id]);
        let sb = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sb, b_id]);
        let sres = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[s32_ty, sres, ext, glsl::SMAX, sa, sb]);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[u32_ty, dst, sres]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::NMAX, a_id, b_id]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::EXP2, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::EXP, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::LOG, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let r_id = s.emit_cody_waite_reduce_two_pi(a_id);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::COS, r_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let r_id = s.emit_cody_waite_reduce_two_pi(a_id);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::SIN, r_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::INVERSE_SQRT, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::SQRT, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let dst = s.fresh_id();
        s.emit_body(op::F_DIV, &[ty, dst, a_id, b_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    // ---- Packed Half-Precision, Conversions & Narrow Unpack ----

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u64();
        let v_id = s.read_u32(v);
        let dst = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[ty, dst, v_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let v_id = s.read_u64(v);
        let dst = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[ty, dst, v_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let f16_ty = s.ty_f16();
        let f32_ty = s.ty_f32();
        let h = s.fresh_id();
        s.emit_body(op::BITCAST, &[f16_ty, h, bits.0]);
        let dst = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f32_ty, dst, h]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let f16_ty = s.ty_f16();
        let u16_ty = s.ty_u16();
        let v_id = s.read_f32(v);
        let h = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f16_ty, h, v_id]);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[u16_ty, dst, h]);
        SpirvU16(dst)
    }

    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let f32_ty = s.ty_f32();
        let c16 = s.get_const_u32(16);
        let wide = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u32_ty, wide, bits.0]);
        let shifted = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, shifted, wide, c16]);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[f32_ty, dst, shifted]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let u16_ty = s.ty_u16();
        let v_id = s.read_f32(v);
        let bf16_u32 = s.f32_to_bf16_u32(v_id);
        let dst = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u16_ty, dst, bf16_u32]);
        SpirvU16(dst)
    }

    fn pack_f32x2_to_f16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let f16_ty = s.ty_f16();
        let v2f16_ty = s.ty_v2f16();
        let u32_ty = s.ty_u32();
        let lo_id = s.read_f32(lo);
        let hi_id = s.read_f32(hi);
        let h_lo = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f16_ty, h_lo, lo_id]);
        let h_hi = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f16_ty, h_hi, hi_id]);
        let vec_id = s.fresh_id();
        s.emit_body(op::COMPOSITE_CONSTRUCT, &[v2f16_ty, vec_id, h_lo, h_hi]);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[u32_ty, dst, vec_id]);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    fn pack_f32x2_to_bf16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let c16 = s.get_const_u32(16);
        let lo_id = s.read_f32(lo);
        let hi_id = s.read_f32(hi);
        let b_lo = s.f32_to_bf16_u32(lo_id);
        let b_hi = s.f32_to_bf16_u32(hi_id);
        let hi_sh = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, hi_sh, b_hi, c16]);
        let dst = s.bit_or_u32(hi_sh, b_lo);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let dst = s.fresh_id();
        s.emit_body(op::CONVERT_S_TO_F, &[ty, dst, v.0]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_s32();
        let v_id = s.read_f32(v);
        let dst = s.fresh_id();
        s.emit_body(op::CONVERT_F_TO_S, &[ty, dst, v_id]);
        SpirvS32(dst)
    }

    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let v_id = s.read_u32(v);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let v_id = s.read_f32(v);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[ty, dst, v.0]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_v2f16();
        let v_id = s.read_u32(v);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        SpirvF16x2(SpirvRef::Ssa(dst))
    }

    fn bitcast_f16x2_to_u32(&self, v: Self::F16x2) -> Option<Self::U32> {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let v_id = s.read_f16x2(v);
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        Some(SpirvU32(SpirvRef::Ssa(dst)))
    }

    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        let mut s = self.state.borrow_mut();
        let v_id = s.read_u32(v);
        SpirvBF16x2(v_id)
    }

    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_v2f16();
        let a_id = s.read_f16x2(a);
        let b_id = s.read_f16x2(b);
        let c_id = s.read_f16x2(c);
        let dst = s.fresh_id();
        s.emit_fma(ty, dst, a_id, b_id, c_id);
        SpirvF16x2(SpirvRef::Ssa(dst))
    }

    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        // Portable Vulkan 1.3 BF16x2 FMA via exact f32 lane unpack + FMA + repack.
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let f32_ty = s.ty_f32();
        let c16 = s.get_const_u32(16);
        let hi_mask = s.get_const_u32(0xFFFF_0000);

        let unpack_lo = |s: &mut SpirvState, x: u32| -> u32 {
            let sh = s.fresh_id();
            s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, sh, x, c16]);
            let f = s.fresh_id();
            s.emit_body(op::BITCAST, &[f32_ty, f, sh]);
            f
        };
        let unpack_hi = |s: &mut SpirvState, x: u32| -> u32 {
            let masked = s.bit_and_u32(x, hi_mask);
            let f = s.fresh_id();
            s.emit_body(op::BITCAST, &[f32_ty, f, masked]);
            f
        };

        let a_lo = unpack_lo(&mut s, a.0);
        let b_lo = unpack_lo(&mut s, b.0);
        let c_lo = unpack_lo(&mut s, c.0);
        let r_lo = s.fresh_id();
        s.emit_fma(f32_ty, r_lo, a_lo, b_lo, c_lo);

        let a_hi = unpack_hi(&mut s, a.0);
        let b_hi = unpack_hi(&mut s, b.0);
        let c_hi = unpack_hi(&mut s, c.0);
        let r_hi = s.fresh_id();
        s.emit_fma(f32_ty, r_hi, a_hi, b_hi, c_hi);

        let lo_16 = s.f32_to_bf16_u32(r_lo);
        let hi_16_lo = s.f32_to_bf16_u32(r_hi);
        let hi_16 = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, hi_16, hi_16_lo, c16]);

        let packed = s.bit_or_u32(hi_16, lo_16);
        SpirvBF16x2(packed)
    }

    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let f16_ty = s.ty_f16();
        let f32_ty = s.ty_f32();
        let v_id = s.read_f16x2(v);
        let lo_h = s.fresh_id();
        s.emit_body(op::COMPOSITE_EXTRACT, &[f16_ty, lo_h, v_id, 0]);
        let hi_h = s.fresh_id();
        s.emit_body(op::COMPOSITE_EXTRACT, &[f16_ty, hi_h, v_id, 1]);
        let lo_f = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f32_ty, lo_f, lo_h]);
        let hi_f = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f32_ty, hi_f, hi_h]);
        let sum = s.fresh_id();
        s.emit_body(op::F_ADD, &[f32_ty, sum, lo_f, hi_f]);
        SpirvF32(SpirvRef::Ssa(sum))
    }

    fn unpack_f16x2_to_f32(&self, v: Self::U32) -> [Self::F32; 2] {
        let mut s = self.state.borrow_mut();
        let v2f32_ty = s.ty_v2f32();
        let f32_ty = s.ty_f32();
        let ext = s.glsl_ext_id;
        let v_id = s.read_u32(v);
        let pair = s.fresh_id();
        s.emit_body(
            op::EXT_INST,
            &[v2f32_ty, pair, ext, glsl::UNPACK_HALF2X16, v_id],
        );
        let lo = s.fresh_id();
        s.emit_body(op::COMPOSITE_EXTRACT, &[f32_ty, lo, pair, 0]);
        let hi = s.fresh_id();
        s.emit_body(op::COMPOSITE_EXTRACT, &[f32_ty, hi, pair, 1]);
        [SpirvF32(SpirvRef::Ssa(lo)), SpirvF32(SpirvRef::Ssa(hi))]
    }

    fn cvt_e2m1x2_f16x2(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Result<Self::F16x2, String> {
        Err("cvt_e2m1x2_f16x2 (NVFP4 E2M1) is SM120-only and unsupported on Vulkan SPIR-V".to_string())
    }

    // ---- Predicates & Structured Control Flow ----

    fn cmp_u32(&self, op_cmp: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(a.0)))
            .join(
                s.verifier
                    .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(b.0))),
            );
        let ty = s.ty_bool();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst), u);
        s.emit_body(cmp_opcode(op_cmp), &[ty, dst, a_id, b_id]);
        SpirvPred(dst)
    }

    fn cmp_u64(&self, op_cmp: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U64, SpirvState::ref_id(a.0)))
            .join(
                s.verifier
                    .use_val(ValueKey::new(RegClass::U64, SpirvState::ref_id(b.0))),
            );
        let ty = s.ty_bool();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst), u);
        s.emit_body(cmp_opcode(op_cmp), &[ty, dst, a_id, b_id]);
        SpirvPred(dst)
    }

    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::Pred, a.0))
            .join(s.verifier.use_val(ValueKey::new(RegClass::Pred, b.0)));
        let ty = s.ty_bool();
        let dst = s.fresh_id();
        s.verifier.define(ValueKey::new(RegClass::Pred, dst), u);
        s.emit_body(op::LOGICAL_AND, &[ty, dst, a.0, b.0]);
        SpirvPred(dst)
    }

    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let t_id = s.read_u32(t);
        let f_id = s.read_u32(f);
        let dst = s.fresh_id();
        s.emit_body(op::SELECT, &[ty, dst, p.0, t_id, f_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_f32();
        let t_id = s.read_f32(t);
        let f_id = s.read_f32(f);
        let dst = s.fresh_id();
        s.emit_body(op::SELECT, &[ty, dst, p.0, t_id, f_id]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        let (then_lbl, else_lbl, merge_lbl, pred_u) = {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            let t = s.fresh_id();
            let e = s.fresh_id();
            let m = s.fresh_id();
            s.emit_body(op::SELECTION_MERGE, &[m, 0]);
            s.emit_body(op::BRANCH_CONDITIONAL, &[pred.0, t, e]);
            s.emit_body(op::LABEL, &[t]);
            s.verifier.scopes.push_scope(pu);
            (t, e, m, pu)
        };
        let _ = then_lbl;

        let then_res = then_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.emit_body(op::BRANCH, &[merge_lbl]);
            s.emit_body(op::LABEL, &[else_lbl]);
            s.verifier.scopes.push_scope(pred_u);
        }
        if let Err(err) = then_res {
            self.state.borrow_mut().verifier.scopes.pop_scope();
            return Err(err);
        }

        let else_res = else_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.emit_body(op::BRANCH, &[merge_lbl]);
            s.emit_body(op::LABEL, &[merge_lbl]);
        }
        else_res
    }

    fn for_loop_u32<F>(
        &self,
        init: Self::U32,
        limit: Self::U32,
        step: Self::U32,
        unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, Self::U32) -> Result<(), String>,
    {
        let (idx_var, header_lbl, continue_lbl, merge_lbl, step_id) = {
            let mut s = self.state.borrow_mut();
            let loop_u = s
                .verifier
                .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(init.0)))
                .join(
                    s.verifier
                        .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(limit.0))),
                )
                .join(
                    s.verifier
                        .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(step.0))),
                );
            let u32_ty = s.ty_u32();
            let bool_ty = s.ty_bool();
            let init_id = s.read_u32(init);
            let limit_id = s.read_u32(limit);
            let step_id = s.read_u32(step);

            let idx_var = s.alloc_func_var(u32_ty);
            s.emit_body(op::STORE, &[idx_var, init_id]);

            let header = s.fresh_id();
            let body_lbl = s.fresh_id();
            let cont = s.fresh_id();
            let merge = s.fresh_id();

            let loop_ctrl = match unroll {
                None => 0u32,           // None
                Some(0 | 1) => 2u32,    // DontUnroll
                Some(_) => 1u32,        // Unroll
            };

            s.emit_body(op::BRANCH, &[header]);
            s.emit_body(op::LABEL, &[header]);
            let cur = s.fresh_id();
            s.emit_body(op::LOAD, &[u32_ty, cur, idx_var]);
            let cond = s.fresh_id();
            s.emit_body(op::U_LESS_THAN, &[bool_ty, cond, cur, limit_id]);
            s.emit_body(op::LOOP_MERGE, &[merge, cont, loop_ctrl]);
            s.emit_body(op::BRANCH_CONDITIONAL, &[cond, body_lbl, merge]);
            s.emit_body(op::LABEL, &[body_lbl]);

            s.verifier.scopes.push_scope(loop_u);
            s.verifier
                .define(ValueKey::new(RegClass::U32, idx_var), loop_u);

            (idx_var, header, cont, merge, step_id)
        };

        let body_res = body(self, SpirvU32(SpirvRef::Var(idx_var)));

        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            let u32_ty = s.ty_u32();
            s.emit_body(op::BRANCH, &[continue_lbl]);
            s.emit_body(op::LABEL, &[continue_lbl]);
            let prev = s.fresh_id();
            s.emit_body(op::LOAD, &[u32_ty, prev, idx_var]);
            let next = s.fresh_id();
            s.emit_body(op::I_ADD, &[u32_ty, next, prev, step_id]);
            s.emit_body(op::STORE, &[idx_var, next]);
            s.emit_body(op::BRANCH, &[header_lbl]);
            s.emit_body(op::LABEL, &[merge_lbl]);
        }
        body_res
    }

    fn while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        let (header_lbl, body_lbl, continue_lbl, merge_lbl) = {
            let mut s = self.state.borrow_mut();
            let header = s.fresh_id();
            let cond_lbl = s.fresh_id();
            let body_lbl = s.fresh_id();
            let cont = s.fresh_id();
            let merge = s.fresh_id();

            s.emit_body(op::BRANCH, &[header]);
            s.emit_body(op::LABEL, &[header]);
            s.emit_body(op::LOOP_MERGE, &[merge, cont, 0]);
            s.emit_body(op::BRANCH, &[cond_lbl]);
            s.emit_body(op::LABEL, &[cond_lbl]);
            let cur_u = s.verifier.scopes.current_uniformity();
            s.verifier.scopes.push_scope(cur_u);
            (header, body_lbl, cont, merge)
        };

        let pred = match cond(self) {
            Ok(p) => p,
            Err(e) => {
                self.state.borrow_mut().verifier.scopes.pop_scope();
                return Err(e);
            }
        };
        {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.emit_body(op::BRANCH_CONDITIONAL, &[pred.0, body_lbl, merge_lbl]);
            s.emit_body(op::LABEL, &[body_lbl]);
            s.verifier.scopes.push_scope(pu);
        }

        let body_res = body(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.verifier.scopes.pop_scope();
            s.emit_body(op::BRANCH, &[continue_lbl]);
            s.emit_body(op::LABEL, &[continue_lbl]);
            s.emit_body(op::BRANCH, &[header_lbl]);
            s.emit_body(op::LABEL, &[merge_lbl]);
        }
        body_res
    }

    // ---- Hoisted-Base Global & 32-Bit Shared Memory ----

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u64();
        let b_id = s.read_u64(base);
        let d_id = s.read_u64(byte_delta);
        let dst = s.fresh_id();
        s.emit_body(op::I_ADD, &[ty, dst, b_id, d_id]);
        s.propagate_u64_coherence(dst, base);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        streaming: bool,
    ) -> [Self::U32; 4] {
        self.ld_global_v4_u32_with_mode(
            window,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    fn ld_global_v4_u32_with_mode(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 4] {
        let base = window.base();
        let byte_offset = window.byte_offset();
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U64, SpirvState::ref_id(base.0)))
            .join(
                s.verifier.use_val(ValueKey::new(
                    RegClass::U32,
                    SpirvState::ref_id(byte_offset.0),
                )),
            );
        let v4_ty = s.ty_v4u32();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(v4_ty, base, byte_offset);
        let vec_val = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, mode);
        s.emit_body(op::LOAD, &[v4_ty, vec_val, ptr, mem_access, 16]);
        let mut out = [SpirvU32(SpirvRef::Ssa(0)); 4];
        for (i, slot) in out.iter_mut().enumerate() {
            let lane = s.fresh_id();
            s.emit_body(op::COMPOSITE_EXTRACT, &[u32_ty, lane, vec_val, i as u32]);
            s.verifier.define(ValueKey::new(RegClass::U32, lane), u);
            *slot = SpirvU32(SpirvRef::Ssa(lane));
        }
        out
    }

    fn ld_global_v2_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 2] {
        let mut s = self.state.borrow_mut();
        let v2_ty = s.ty_v2u32();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(v2_ty, base, byte_offset);
        let vec_val = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, mode);
        s.emit_body(op::LOAD, &[v2_ty, vec_val, ptr, mem_access, 8]);
        let mut out = [SpirvU32(SpirvRef::Ssa(0)); 2];
        for (i, slot) in out.iter_mut().enumerate() {
            let lane = s.fresh_id();
            s.emit_body(op::COMPOSITE_EXTRACT, &[u32_ty, lane, vec_val, i as u32]);
            *slot = SpirvU32(SpirvRef::Ssa(lane));
        }
        out
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u8_ty = s.ty_u8();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u8_ty, base, byte_offset);
        let b = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, seismic_schedule::AccessMode::Default);
        s.emit_body(op::LOAD, &[u8_ty, b, ptr, mem_access, 1]);
        let dst = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u32_ty, dst, b]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let u8_ty = s.ty_u8();
        let ptr = s.bda_ptr(u8_ty, base, byte_offset);
        let v = s.read_u32(val);
        let b = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u8_ty, b, v]);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, b, mem_access, 1]);
    }

    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16 {
        let mut s = self.state.borrow_mut();
        let u16_ty = s.ty_u16();
        let ptr = s.bda_ptr(u16_ty, base, byte_offset);
        let dst = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, seismic_schedule::AccessMode::Default);
        s.emit_body(op::LOAD, &[u16_ty, dst, ptr, mem_access, 2]);
        SpirvU16(dst)
    }

    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16) {
        let mut s = self.state.borrow_mut();
        let u16_ty = s.ty_u16();
        let ptr = s.bda_ptr(u16_ty, base, byte_offset);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, val.0, mem_access, 2]);
    }

    fn ld_global_u32(&self, base: Self::U64, byte_offset: Self::U32, streaming: bool) -> Self::U32 {
        self.ld_global_u32_with_mode(
            base,
            byte_offset,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    fn ld_global_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u32_ty, base, byte_offset);
        let dst = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, mode);
        s.emit_body(op::LOAD, &[u32_ty, dst, ptr, mem_access, 4]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u32_ty, base, byte_offset);
        let val_id = s.read_u32(val);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, val_id, mem_access, 4]);
    }

    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let f32_ty = s.ty_f32();
        let ptr = s.bda_ptr(f32_ty, base, byte_offset);
        let dst = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, seismic_schedule::AccessMode::Default);
        s.emit_body(op::LOAD, &[f32_ty, dst, ptr, mem_access, 4]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        let f32_ty = s.ty_f32();
        let ptr = s.bda_ptr(f32_ty, base, byte_offset);
        let val_id = s.read_f32(val);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, val_id, mem_access, 4]);
    }

    fn shared_alloc(&self, _name: &str, align: u32, bytes: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let _ = s.ensure_smem_var();
        let base = align_up(s.smem_cursor_bytes, align.max(4));
        s.smem_cursor_bytes = base + align_up(bytes.max(4), 4);
        let c = s.get_const_u32(base);
        SpirvU32(SpirvRef::Ssa(c))
    }

    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        let mut s = self.state.borrow_mut();
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let u16_ty = s.ty_u16();
        let word = s.fresh_id();
        s.emit_body(
            op::LOAD,
            &[u32_ty, word, ptr, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        let c2 = s.get_const_u32(2);
        let c3 = s.get_const_u32(3);
        let half_sel = s.fresh_id();
        s.emit_body(op::BITWISE_AND, &[u32_ty, half_sel, off, c2]);
        let bit_shift = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, bit_shift, half_sel, c3]);
        let shifted = s.fresh_id();
        s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, shifted, word, bit_shift]);
        let dst = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u16_ty, dst, shifted]);
        Ok(SpirvU16(dst))
    }

    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let c2 = s.get_const_u32(2);
        let c3 = s.get_const_u32(3);
        let c_ffff = s.get_const_u32(0xFFFF);
        let half_sel = s.fresh_id();
        s.emit_body(op::BITWISE_AND, &[u32_ty, half_sel, off, c2]);
        let bit_shift = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, bit_shift, half_sel, c3]);
        let mask16 = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, mask16, c_ffff, bit_shift]);
        let inv_mask = s.fresh_id();
        s.emit_body(op::NOT, &[u32_ty, inv_mask, mask16]);
        let val32 = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u32_ty, val32, val.0]);
        let val_shifted = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, val_shifted, val32, bit_shift]);
        let sc_c = s.get_const_u32(scope::WORKGROUP);
        let sem_c = s.get_const_u32(mem_sem::NONE);
        let cleared = s.fresh_id();
        s.emit_body(op::ATOMIC_AND, &[u32_ty, cleared, ptr, sc_c, sem_c, inv_mask]);
        let merged = s.fresh_id();
        s.emit_body(op::ATOMIC_OR, &[u32_ty, merged, ptr, sc_c, sem_c, val_shifted]);
        Ok(())
    }

    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let dst = s.fresh_id();
        s.emit_body(
            op::LOAD,
            &[u32_ty, dst, ptr, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        SpirvU32(SpirvRef::Ssa(dst))
    }

    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        let mut s = self.state.borrow_mut();
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let val_id = s.read_u32(val);
        s.emit_body(op::STORE, &[ptr, val_id, MEM_ACCESS_NON_PRIVATE_POINTER]);
    }

    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let f32_ty = s.ty_f32();
        let raw = s.fresh_id();
        s.emit_body(
            op::LOAD,
            &[u32_ty, raw, ptr, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        let dst = s.fresh_id();
        s.emit_body(op::BITCAST, &[f32_ty, dst, raw]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32) {
        let mut s = self.state.borrow_mut();
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let val_id = s.read_f32(val);
        let raw = s.fresh_id();
        s.emit_body(op::BITCAST, &[u32_ty, raw, val_id]);
        s.emit_body(op::STORE, &[ptr, raw, MEM_ACCESS_NON_PRIVATE_POINTER]);
    }

    fn cp_async_g2s_16b(
        &self,
        _smem_offset: Self::U32,
        _window: Window16B<Self::U64, Self::U32>,
        _pred: Self::Pred,
    ) -> Result<(), String> {
        Err("cp.async.cg.shared.global is CUDA SM80+-only and unsupported on Vulkan SPIR-V".to_string())
    }

    fn cp_async_commit(&self) -> Result<(), String> {
        Err("cp.async.commit_group is CUDA SM80+-only and unsupported on Vulkan SPIR-V".to_string())
    }

    fn cp_async_wait_group(&self, _max_pending: u32) -> Result<(), String> {
        Err("cp.async.wait_group is CUDA SM80+-only and unsupported on Vulkan SPIR-V".to_string())
    }

    // ---- Atomics, Protocol & Subgroup ----

    fn load_acquire_u32(
        &self,
        mem_scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let spv_scope = s.validate_atomic_scope(mem_scope)?;
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u32_ty, base, byte_offset);
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(mem_sem::ACQUIRE | mem_sem::UNIFORM_MEMORY);
        let dst = s.fresh_id();
        s.emit_body(op::ATOMIC_LOAD, &[u32_ty, dst, ptr, sc_c, sem_c]);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    fn ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: Self::U32,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let var_id = if let Some(&(_, _, _, vid, _)) = s.const_u32_tables.get(name) {
            vid
        } else {
            let len_c = s.get_const_u32(values.len() as u32);
            let elem_ids: Vec<u32> = values.iter().map(|&v| s.get_const_u32(v)).collect();
            let arr_ty = s.fresh_id();
            let init_id = s.fresh_id();
            let ptr_arr_ty = s.ty_ptr(sc::FUNCTION, arr_ty);
            let vid = s.fresh_id();
            let mut fv = Vec::new();
            push_inst(&mut fv, op::VARIABLE, &[ptr_arr_ty, vid, sc::FUNCTION, init_id]);
            s.func_vars.push(fv);
            s.const_u32_tables
                .insert(name.to_string(), (arr_ty, len_c, init_id, vid, elem_ids));
            vid
        };
        let idx_id = s.read_u32(idx);
        let ptr_elem_ty = s.ty_ptr(sc::FUNCTION, u32_ty);
        let ptr = s.fresh_id();
        s.emit_body(op::ACCESS_CHAIN, &[ptr_elem_ty, ptr, var_id, idx_id]);
        let dst = s.fresh_id();
        s.emit_body(op::LOAD, &[u32_ty, dst, ptr]);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    fn load_acquire_u64(
        &self,
        mem_scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U64, String> {
        let mut s = self.state.borrow_mut();
        let spv_scope = s.validate_atomic_scope(mem_scope)?;
        s.require_cap(
            SpirvCapFlags::INT64_ATOMICS,
            cap::INT64_ATOMICS,
            (1, 5),
            "atomic_load_u64",
        )?;
        let u64_ty = s.ty_u64();
        let ptr = s.bda_ptr(u64_ty, base, byte_offset);
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(mem_sem::ACQUIRE | mem_sem::UNIFORM_MEMORY);
        let dst = s.fresh_id();
        s.emit_body(op::ATOMIC_LOAD, &[u64_ty, dst, ptr, sc_c, sem_c]);
        Ok(SpirvU64(SpirvRef::Ssa(dst)))
    }

    fn store_release_u64(
        &self,
        mem_scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U64,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let spv_scope = s.validate_atomic_scope(mem_scope)?;
        s.require_cap(
            SpirvCapFlags::INT64_ATOMICS,
            cap::INT64_ATOMICS,
            (1, 5),
            "atomic_store_u64",
        )?;
        let u64_ty = s.ty_u64();
        let ptr = s.bda_ptr(u64_ty, base, byte_offset);
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(mem_sem::RELEASE | mem_sem::UNIFORM_MEMORY);
        let val_id = s.read_u64(val);
        s.emit_body(op::ATOMIC_STORE, &[ptr, sc_c, sem_c, val_id]);
        Ok(())
    }

    fn atomic_rmw_u32(
        &self,
        rmw: AtomicRmw,
        mem_scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U32,
        cmp: Option<Self::U32>,
    ) -> Result<Self::U32, String> {
        let mut s = self.state.borrow_mut();
        let spv_scope = s.validate_atomic_scope(mem_scope)?;
        let u32_ty = s.ty_u32();
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(mem_sem::NONE);
        let val_id = s.read_u32(val);

        match rmw {
            AtomicRmw::AddU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(op::ATOMIC_I_ADD, &[u32_ty, dst, ptr, sc_c, sem_c, val_id]);
                Ok(SpirvU32(SpirvRef::Ssa(dst)))
            }
            AtomicRmw::ExchU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(
                    op::ATOMIC_EXCHANGE,
                    &[u32_ty, dst, ptr, sc_c, sem_c, val_id],
                );
                Ok(SpirvU32(SpirvRef::Ssa(dst)))
            }
            AtomicRmw::CasU32 => {
                let cmp_v =
                    cmp.ok_or_else(|| "AtomicRmw::CasU32 requires cmp operand".to_string())?;
                let cmp_id = s.read_u32(cmp_v);
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(
                    op::ATOMIC_COMPARE_EXCHANGE,
                    &[u32_ty, dst, ptr, sc_c, sem_c, sem_c, val_id, cmp_id],
                );
                Ok(SpirvU32(SpirvRef::Ssa(dst)))
            }
            AtomicRmw::MaxU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(op::ATOMIC_U_MAX, &[u32_ty, dst, ptr, sc_c, sem_c, val_id]);
                Ok(SpirvU32(SpirvRef::Ssa(dst)))
            }
            AtomicRmw::MinU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(op::ATOMIC_U_MIN, &[u32_ty, dst, ptr, sc_c, sem_c, val_id]);
                Ok(SpirvU32(SpirvRef::Ssa(dst)))
            }
            AtomicRmw::MaxS32 | AtomicRmw::MinS32 => {
                let s32_ty = s.ty_s32();
                let ptr = s.bda_ptr(s32_ty, base, byte_offset);
                let s_val = s.fresh_id();
                s.emit_body(op::BITCAST, &[s32_ty, s_val, val_id]);
                let s_res = s.fresh_id();
                let opcode = if rmw == AtomicRmw::MaxS32 {
                    op::ATOMIC_S_MAX
                } else {
                    op::ATOMIC_S_MIN
                };
                s.emit_body(opcode, &[s32_ty, s_res, ptr, sc_c, sem_c, s_val]);
                let dst = s.fresh_id();
                s.emit_body(op::BITCAST, &[u32_ty, dst, s_res]);
                Ok(SpirvU32(SpirvRef::Ssa(dst)))
            }
        }
    }

    fn barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        order: MemOrder,
        domain: MemDomain,
    ) {
        let mut s = self.state.borrow_mut();
        s.verifier.check_barrier(exec);
        s.emit_barrier_explicit(exec, mem, order, domain);
    }

    fn subgroup_size(&self) -> u32 {
        let s = self.state.borrow();
        s.meta
            .and_then(|m| m.required_subgroup_size)
            .unwrap_or(s.target.subgroup_size)
    }

    fn tid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let v = s.load_builtin_u32(false, 0);
        s.verifier.define(
            ValueKey::new(RegClass::U32, SpirvState::ref_id(v.0)),
            Uniformity::Thread,
        );
        v
    }

    fn ctaid_x(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let v = s.load_builtin_u32(true, 0);
        s.verifier.define(
            ValueKey::new(RegClass::U32, SpirvState::ref_id(v.0)),
            Uniformity::Workgroup,
        );
        v
    }

    fn ctaid_y(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let v = s.load_builtin_u32(true, 1);
        s.verifier.define(
            ValueKey::new(RegClass::U32, SpirvState::ref_id(v.0)),
            Uniformity::Workgroup,
        );
        v
    }

    fn ctaid_z(&self) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let v = s.load_builtin_u32(true, 2);
        s.verifier.define(
            ValueKey::new(RegClass::U32, SpirvState::ref_id(v.0)),
            Uniformity::Workgroup,
        );
        v
    }

    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32 {
        let sg = self.subgroup_size();
        let block_threads = self.state.borrow().meta.map(|m| m.block_threads);
        let active_lanes = block_threads.filter(|&bt| bt > 0 && bt < sg).unwrap_or(sg);
        let full_mask = if active_lanes >= 32 {
            0xffff_ffffu32
        } else {
            (1u32 << active_lanes) - 1
        };
        self.shfl_bfly_f32_masked(val, offset, full_mask)
    }

    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32 {
        let sg = self.subgroup_size();
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::F32, SpirvState::ref_id(val.0)));
        s.verifier
            .check_masked_shuffle("spirv", sg, block_threads, offset, member_mask, false);
        let _ = s.require_cap(
            SpirvCapFlags::SUBGROUP_SHUFFLE,
            cap::GROUP_NON_UNIFORM_SHUFFLE,
            (1, 5),
            "shfl_bfly_f32_masked",
        );
        s.capabilities.insert(cap::GROUP_NON_UNIFORM);
        s.reads_subgroups = true;
        let f32_ty = s.ty_f32();
        let sg_c = s.get_const_u32(scope::SUBGROUP);
        let mask_c = s.get_const_u32(offset);
        let val_id = s.read_f32(val);
        let dst = s.fresh_id();
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst), Uniformity::Thread);
        s.emit_body(
            op::GROUP_NON_UNIFORM_SHUFFLE_XOR,
            &[f32_ty, dst, sg_c, val_id, mask_c],
        );
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32 {
        let mut s = self.state.borrow_mut();
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::F32, SpirvState::ref_id(val.0)));
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, SpirvState::ref_id(src_lane.0)));
        let _ = s.require_cap(
            SpirvCapFlags::SUBGROUP_SHUFFLE,
            cap::GROUP_NON_UNIFORM_SHUFFLE,
            (1, 5),
            "shfl_idx_f32",
        );
        s.capabilities.insert(cap::GROUP_NON_UNIFORM);
        s.reads_subgroups = true;
        let f32_ty = s.ty_f32();
        let sg = s.get_const_u32(scope::SUBGROUP);
        let val_id = s.read_f32(val);
        let lane_id = s.read_u32(src_lane);
        let dst = s.fresh_id();
        s.verifier
            .define(ValueKey::new(RegClass::F32, dst), Uniformity::Subgroup);
        s.emit_body(
            op::GROUP_NON_UNIFORM_SHUFFLE,
            &[f32_ty, dst, sg, val_id, lane_id],
        );
        SpirvF32(SpirvRef::Ssa(dst))
    }

    fn ldmatrix_x4(
        &self,
        _smem_offset: Self::U32,
        _trans: bool,
    ) -> Result<[Self::U32; 4], String> {
        Err(
            "ldmatrix_x4 is PTX warp-only and unsupported on Vulkan SPIR-V; \
             pass MmaOperand::SmemTile or MmaOperand::DeviceTensorTile directly to mma_step"
                .to_string(),
        )
    }

    // ---- Hardware Dot & Opaque MMA ----

    fn dp4a_s32(&self, a: Self::U32, b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> {
        let mut s = self.state.borrow_mut();
        s.require_cap(SpirvCapFlags::DOT_4X8, cap::DOT_PRODUCT, (1, 6), "dp4a_s32")?;
        s.capabilities
            .insert(cap::DOT_PRODUCT_INPUT_4X8_BIT_PACKED);
        let s32_ty = s.ty_s32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dot = s.fresh_id();
        s.emit_body(
            op::S_DOT,
            &[s32_ty, dot, a_id, b_id, PACKED_VECTOR_FORMAT_4X8_BIT],
        );
        let dst = s.fresh_id();
        s.emit_body(op::I_ADD, &[s32_ty, dst, dot, acc.0]);
        Ok(SpirvS32(dst))
    }

    fn mma_zero(&self, spec: MmaSpec) -> Result<Self::MmaAcc, String> {
        let mut s = self.state.borrow_mut();
        s.validate_mma_spec(spec)?;
        let mat_ty = s.ty_coop_mat(spec.acc, spec.m, spec.n, COOP_USE_ACCUMULATOR);
        let null_val = s.get_const_null(mat_ty);
        let var_id = s.alloc_func_var(mat_ty);
        s.emit_body(op::STORE, &[var_id, null_val]);
        Ok(SpirvMmaAcc {
            spec,
            var_id,
            mat_type_id: mat_ty,
        })
    }

    fn mma_step(
        &self,
        spec: MmaSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String> {
        let mut s = self.state.borrow_mut();
        s.validate_mma_spec(spec)?;
        if scales.is_some() {
            return Err(
                "block-scaled MMA is SM120-only and unsupported on Vulkan SPV_KHR_cooperative_matrix"
                    .to_string(),
            );
        }

        let mat_a_ty = s.ty_coop_mat(spec.a, spec.m, spec.k, COOP_USE_MATRIX_A);
        let mat_b_ty = s.ty_coop_mat(spec.b, spec.k, spec.n, COOP_USE_MATRIX_B);

        let mat_a = load_coop_mat_operand(&mut s, mat_a_ty, spec.a, spec.m, spec.k, a, "A")?;
        let mat_b = load_coop_mat_operand(&mut s, mat_b_ty, spec.b, spec.k, spec.n, b, "B")?;

        let cur_acc = s.fresh_id();
        s.emit_body(op::LOAD, &[acc.mat_type_id, cur_acc, acc.var_id]);

        let next_acc = s.fresh_id();
        if spec.a == MmaElem::S8 {
            let operands = if s.s8_coop_mat_saturating {
                COOP_SIGNED_ALL | COOP_SATURATING_ACCUMULATION
            } else {
                COOP_SIGNED_ALL
            };
            s.emit_body(
                op::COOPERATIVE_MATRIX_MUL_ADD_KHR,
                &[
                    acc.mat_type_id,
                    next_acc,
                    mat_a,
                    mat_b,
                    cur_acc,
                    operands,
                ],
            );
        } else {
            s.emit_body(
                op::COOPERATIVE_MATRIX_MUL_ADD_KHR,
                &[acc.mat_type_id, next_acc, mat_a, mat_b, cur_acc],
            );
        }
        s.emit_body(op::STORE, &[acc.var_id, next_acc]);
        Ok(acc)
    }

    fn mma_fold_s32_to_f32(
        &self,
        s32_spec: MmaSpec,
        f32_spec: MmaSpec,
        acc_s32: &mut Self::MmaAcc,
        acc_f32: &mut Self::MmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        {
            let s = self.state.borrow();
            s.validate_mma_spec(s32_spec)?;
            s.validate_mma_spec(f32_spec)?;
        }
        if s32_spec.acc != MmaElem::S32 || f32_spec.acc != MmaElem::F32 {
            return Err(format!(
                "mma_fold_s32_to_f32 requires (S32, F32) accumulators, got ({:?}, {:?})",
                s32_spec.acc, f32_spec.acc
            ));
        }
        if s32_spec.m != f32_spec.m || s32_spec.n != f32_spec.n {
            return Err(format!(
                "mma_fold_s32_to_f32 shape mismatch: {}x{} vs {}x{}",
                s32_spec.m, s32_spec.n, f32_spec.m, f32_spec.n
            ));
        }
        let (scale_a, scale_b, bias_term) = match scales {
            crate::MmaFoldScales::Uniform {
                scale_a,
                scale_b,
                bias,
            } => (scale_a, scale_b, bias),
            crate::MmaFoldScales::Fragment2x2 { .. }
            | crate::MmaFoldScales::PerRowColGlobal { .. }
            | crate::MmaFoldScales::PerRowColShared { .. } => {
                return Err(
                    "mma_fold_s32_to_f32 non-uniform per-row/per-col scales are unsupported in registers on SPV_KHR_cooperative_matrix (opaque element coordinate mapping)"
                        .to_string(),
                );
            }
        };
        let scale = self.mul_f32(scale_a, scale_b);
        let mut s = self.state.borrow_mut();
        let scale_id = s.read_f32(scale);
        let s32_val = s.fresh_id();
        s.emit_body(op::LOAD, &[acc_s32.mat_type_id, s32_val, acc_s32.var_id]);

        let f32_from_s32 = s.fresh_id();
        s.emit_body(op::CONVERT_S_TO_F, &[acc_f32.mat_type_id, f32_from_s32, s32_val]);

        let scaled = s.fresh_id();
        s.emit_body(
            op::MATRIX_TIMES_SCALAR,
            &[acc_f32.mat_type_id, scaled, f32_from_s32, scale_id],
        );

        let cur_f32 = s.fresh_id();
        s.emit_body(op::LOAD, &[acc_f32.mat_type_id, cur_f32, acc_f32.var_id]);

        let mut next_f32 = s.fresh_id();
        s.emit_body(op::F_ADD, &[acc_f32.mat_type_id, next_f32, cur_f32, scaled]);

        if let Some(bias) = bias_term {
            let bias_id = s.read_f32(bias);
            let bias_mat = s.fresh_id();
            s.emit_body(
                op::COMPOSITE_CONSTRUCT,
                &[acc_f32.mat_type_id, bias_mat, bias_id],
            );
            let with_bias = s.fresh_id();
            s.emit_body(
                op::F_ADD,
                &[acc_f32.mat_type_id, with_bias, next_f32, bias_mat],
            );
            next_f32 = with_bias;
        }

        s.emit_body(op::STORE, &[acc_f32.var_id, next_f32]);

        let null_s32 = s.get_const_null(acc_s32.mat_type_id);
        s.emit_body(op::STORE, &[acc_s32.var_id, null_s32]);
        Ok(())
    }

    fn mma_store_shared(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.validate_mma_spec(spec)?;
        let off_id = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off_id);
        let stride_bytes = s.read_u32(row_stride_bytes);
        let u32_ty = s.ty_u32();
        let c2 = s.get_const_u32(2);
        let stride_words = s.fresh_id();
        s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, stride_words, stride_bytes, c2]);

        let val = s.fresh_id();
        s.emit_body(op::LOAD, &[acc.mat_type_id, val, acc.var_id]);
        let row_major = s.get_const_u32(COOP_LAYOUT_ROW_MAJOR);
        s.emit_body(
            op::COOPERATIVE_MATRIX_STORE_KHR,
            &[
                ptr,
                val,
                row_major,
                stride_words,
                MEM_ACCESS_NON_PRIVATE_POINTER,
            ],
        );
        Ok(())
    }

    fn mma_store_global_masked(
        &self,
        spec: MmaSpec,
        acc: &Self::MmaAcc,
        dst_base: Self::U64,
        dst_byte_offset: Self::U32,
        row_stride_bytes: Self::U64,
        valid_m: Self::U32,
        valid_n: Self::U32,
    ) -> Result<(), String> {
        {
            let s = self.state.borrow();
            s.validate_mma_spec(spec)?;
        }

        // Fast path when the entire tile is in-bounds: direct `OpCooperativeMatrixStoreKHR`
        // to PhysicalStorageBuffer. Tail path: stage to Workgroup shared memory and
        // copy only in-bounds `(r < valid_m && c < valid_n)` elements so odd M/N tails
        // never over-store.
        let m_c = self.const_u32(spec.m);
        let n_c = self.const_u32(spec.n);
        let full_m = self.cmp_u32(SimtCmp::Ge, valid_m, m_c);
        let full_n = self.cmp_u32(SimtCmp::Ge, valid_n, n_c);
        let full_tile = self.and_pred(full_m, full_n);

        let elem_bytes = match spec.acc {
            MmaElem::F16 | MmaElem::BF16 => 2u32,
            _ => 4u32,
        };
        let stage_bytes = spec.m * spec.n * elem_bytes;
        let (block_threads, sg_size) = {
            let s = self.state.borrow();
            let bt = s
                .meta
                .and_then(|m| (m.block_threads > 0).then_some(m.block_threads))
                .ok_or_else(|| {
                    "SPIR-V mma_store_global_masked requires explicit KernelMeta.block_threads > 0 \
                     (cannot silently default to 64)"
                        .to_string()
                })?;
            let sg = s
                .meta
                .and_then(|m| m.required_subgroup_size)
                .unwrap_or(s.target.subgroup_size);
            if sg == 0 {
                return Err(
                    "SPIR-V mma_store_global_masked requires subgroup_size > 0".to_string()
                );
            }
            (bt, sg)
        };
        let num_subgroups = block_threads.div_ceil(sg_size).max(1);
        // Reserve one per-subgroup staging slot (1024 B covers 16x16 F32/S32/F16/BF16)
        // and reuse it across all `mma_store_global_masked` calls in this kernel so
        // multi-subgroup tail stores never race or deadlock on workgroup barriers.
        let per_sg_slot_bytes = stage_bytes.max(1024);
        let smem_stage_base = {
            let existing = self.state.borrow().coopmat_tail_stage_off;
            if let Some(off) = existing {
                self.const_u32(off)
            } else {
                let total_stage_bytes = num_subgroups * per_sg_slot_bytes;
                let off_u = self.shared_alloc("coopmat_tail_stage", 16, total_stage_bytes);
                let off_val = {
                    let s = self.state.borrow();
                    match off_u.0 {
                        SpirvRef::Ssa(id) => s.const_u32_rev.get(&id).copied().ok_or_else(|| {
                            format!(
                                "SPIR-V mma_store_global_masked: cannot resolve constant SMEM offset \
                                 for coopmat_tail_stage (SSA id %{id})"
                            )
                        })?,
                        SpirvRef::Var(id) => {
                            return Err(format!(
                                "SPIR-V mma_store_global_masked: shared_alloc returned mutable Var \
                                 id %{id} instead of a constant SMEM offset for coopmat_tail_stage"
                            ));
                        }
                    }
                };
                self.state.borrow_mut().coopmat_tail_stage_off = Some(off_val);
                off_u
            }
        };

        self.if_else(
            full_tile,
            |b| {
                let mut s = b.state.borrow_mut();
                let elem_ty = s.elem_type_id(spec.acc);
                let ptr = s.bda_coop_elem_ptr(elem_ty, elem_bytes, dst_base, dst_byte_offset);
                let stride_bytes = s.read_u64(row_stride_bytes);
                let u64_ty = s.ty_u64();
                let u32_ty = s.ty_u32();
                let shift = if elem_bytes == 2 { 1u64 } else { 2u64 };
                let sh_c = s.get_const_u64(shift);
                let stride_elems_64 = s.fresh_id();
                s.emit_body(
                    op::SHIFT_RIGHT_LOGICAL,
                    &[u64_ty, stride_elems_64, stride_bytes, sh_c],
                );
                let stride_elems = s.fresh_id();
                s.emit_body(op::U_CONVERT, &[u32_ty, stride_elems, stride_elems_64]);
                let val = s.fresh_id();
                s.emit_body(op::LOAD, &[acc.mat_type_id, val, acc.var_id]);
                let row_major = s.get_const_u32(COOP_LAYOUT_ROW_MAJOR);
                s.emit_body(
                    op::COOPERATIVE_MATRIX_STORE_KHR,
                    &[
                        ptr,
                        val,
                        row_major,
                        stride_elems,
                        MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
                        elem_bytes,
                    ],
                );
                        Ok(())
            },
            |b| {
                let tid = b.tid_x();
                let (sg_id, lane) = if sg_size.is_power_of_two() {
                    let sg_shift = b.const_u32(sg_size.trailing_zeros());
                    let sg_mask = b.const_u32(sg_size - 1);
                    (b.shr_u32(tid, sg_shift), b.and_u32(tid, sg_mask))
                } else {
                    let sg_c = b.const_u32(sg_size);
                    let q = {
                        let mut s = b.state.borrow_mut();
                        let ty = s.ty_u32();
                        let a_id = s.read_u32(tid);
                        let b_id = s.read_u32(sg_c);
                        let dst = s.fresh_id();
                        s.emit_body(op::U_DIV, &[ty, dst, a_id, b_id]);
                        SpirvU32(SpirvRef::Ssa(dst))
                    };
                    (q, b.rem_u32(tid, sg_c))
                };
                let smem_stage = if num_subgroups == 1 {
                    smem_stage_base
                } else {
                    b.add_u32(
                        smem_stage_base,
                        b.mul_u32(sg_id, b.const_u32(per_sg_slot_bytes)),
                    )
                };

                let tile_row_stride = b.const_u32(spec.n * elem_bytes);
                b.mma_store_shared(spec, acc, smem_stage, tile_row_stride)?;
                // Subgroup-only barrier: safe even when sibling subgroups took the
                // `full_tile` fast path (zero workgroup barrier divergence).
                b.subgroup_barrier();

                let total = b.const_u32(spec.m * spec.n);
                let step = b.const_u32(sg_size);
                let n_shift = b.const_u32(spec.n.trailing_zeros());
                let n_mask = b.const_u32(spec.n - 1);
                let c_elem = b.const_u32(elem_bytes);

                let base_ptr = b.add_base_u64(dst_base, b.cvt_u32_to_u64(dst_byte_offset));
                b.for_loop_u32(lane, total, step, None, |b, elem_idx| {
                    let r = b.shr_u32(elem_idx, n_shift);
                    let c = b.and_u32(elem_idx, n_mask);
                    let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                    let p_n = b.cmp_u32(SimtCmp::Lt, c, valid_n);
                    let in_bounds = b.and_pred(p_m, p_n);
                    b.if_else(
                        in_bounds,
                        |b| {
                            let row_bytes = {
                                let mut s = b.state.borrow_mut();
                                let u64_ty = s.ty_u64();
                                let r_id = s.read_u32(r);
                                let r64 = s.fresh_id();
                                s.emit_body(op::U_CONVERT, &[u64_ty, r64, r_id]);
                                let stride_id = s.read_u64(row_stride_bytes);
                                let prod = s.fresh_id();
                                s.emit_body(op::I_MUL, &[u64_ty, prod, r64, stride_id]);
                                SpirvU64(SpirvRef::Ssa(prod))
                            };
                            let row_ptr = b.add_base_u64(base_ptr, row_bytes);
                            let col_off = b.mul_u32(c, c_elem);
                            match spec.acc {
                                MmaElem::F32 => {
                                    let src_off = b.add_u32(smem_stage, b.mul_u32(elem_idx, c_elem));
                                    let v = b.ld_shared_f32(src_off);
                                    b.st_global_f32(row_ptr, col_off, v);
                                }
                                MmaElem::F16 | MmaElem::BF16 => {
                                    let c1 = b.const_u32(1);
                                    let c2 = b.const_u32(2);
                                    let c16 = b.const_u32(16);
                                    let word_off =
                                        b.add_u32(smem_stage, b.shl_u32(b.shr_u32(elem_idx, c1), c2));
                                    let word = b.ld_shared_u32(word_off);
                                    let hi_bit = b.and_u32(elem_idx, c1);
                                    let shift = b.mul_u32(hi_bit, c16);
                                    let shifted = b.shr_u32(word, shift);
                                    let h16 = {
                                        let mut s = b.state.borrow_mut();
                                        let u16_ty = s.ty_u16();
                                        let sh_id = s.read_u32(shifted);
                                        let dst = s.fresh_id();
                                        s.emit_body(op::U_CONVERT, &[u16_ty, dst, sh_id]);
                                        SpirvU16(dst)
                                    };
                                    b.st_global_u16(row_ptr, col_off, h16);
                                }
                                _ => {
                                    let src_off = b.add_u32(smem_stage, b.mul_u32(elem_idx, c_elem));
                                    let v = b.ld_shared_u32(src_off);
                                    b.st_global_u32(row_ptr, col_off, v);
                                }
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                })
            },
        )
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn load_coop_mat_operand(
    s: &mut SpirvState,
    mat_ty: u32,
    expected_elem: MmaElem,
    rows: u32,
    cols: u32,
    operand: &MmaOperand<SpirvEmitter>,
    operand_label: &str,
) -> Result<u32, String> {
    let elem_bytes = match expected_elem {
        MmaElem::S8 => 1u32,
        MmaElem::F16 | MmaElem::BF16 => 2u32,
        _ => 4u32,
    };
    match operand {
        MmaOperand::SmemTile {
            offset,
            row_stride_bytes,
            transpose,
            elem_dtype,
        } => {
            if *elem_dtype != expected_elem {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                ));
            }
            if *row_stride_bytes == 0 || *row_stride_bytes % 4 != 0 {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} SmemTile row_stride_bytes ({row_stride_bytes}) must be a positive multiple of 4 bytes"
                ));
            }
            let leading_dim = if *transpose { rows } else { cols };
            let min_row_bytes = leading_dim * elem_bytes;
            if *row_stride_bytes < min_row_bytes {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} SmemTile row_stride_bytes ({row_stride_bytes}) is smaller than minimum row size ({min_row_bytes}B)"
                ));
            }
            let off_id = s.read_u32(*offset);
            let ptr = s.smem_word_ptr(off_id);
            let layout_c = s.get_const_u32(if *transpose {
                COOP_LAYOUT_COL_MAJOR
            } else {
                COOP_LAYOUT_ROW_MAJOR
            });
            let stride_words = *row_stride_bytes >> 2;
            let stride_c = s.get_const_u32(stride_words);
            let mat = s.fresh_id();
            s.emit_body(
                op::COOPERATIVE_MATRIX_LOAD_KHR,
                &[
                    mat_ty,
                    mat,
                    ptr,
                    layout_c,
                    stride_c,
                    MEM_ACCESS_NON_PRIVATE_POINTER,
                ],
            );
            Ok(mat)
        }
        MmaOperand::DeviceTensorTile {
            base,
            byte_offset,
            row_stride_elems,
            transpose,
            elem_dtype,
            access_mode,
            ..
        } => {
            if *elem_dtype != expected_elem {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                ));
            }
            let elem_ty = s.elem_type_id(expected_elem);
            let ptr = s.bda_coop_elem_ptr_u64(elem_ty, elem_bytes, *base, *byte_offset);
            let layout_c = s.get_const_u32(if *transpose {
                COOP_LAYOUT_COL_MAJOR
            } else {
                COOP_LAYOUT_ROW_MAJOR
            });
            let stride_id = s.read_u32(*row_stride_elems);
            let mem_access = if access_mode.is_streaming() && !s.is_system_coherent_base(*base) {
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER
            } else {
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            };
            let mat = s.fresh_id();
            s.emit_body(
                op::COOPERATIVE_MATRIX_LOAD_KHR,
                &[
                    mat_ty,
                    mat,
                    ptr,
                    layout_c,
                    stride_id,
                    mem_access,
                    elem_bytes,
                ],
            );
            Ok(mat)
        }
        MmaOperand::OpaqueFragment(_) => Err(format!(
            "SPIR-V mma_step does not accept OpaqueFragment for {operand_label}; \
             pass MmaOperand::SmemTile or MmaOperand::DeviceTensorTile"
        )),
    }
}

fn cmp_opcode(c: SimtCmp) -> u16 {
    match c {
        SimtCmp::Eq => op::I_EQUAL,
        SimtCmp::Ne => op::I_NOT_EQUAL,
        SimtCmp::Lt => op::U_LESS_THAN,
        SimtCmp::Le => op::U_LESS_THAN_EQUAL,
        SimtCmp::Gt => op::U_GREATER_THAN,
        SimtCmp::Ge => op::U_GREATER_THAN_EQUAL,
    }
}

const fn align_up(v: u32, align: u32) -> u32 {
    debug_assert!(align > 0 && align.is_power_of_two());
    (v + (align - 1)) & !(align - 1)
}

fn push_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    out.push((word_count << 16) | u32::from(opcode));
    out.extend_from_slice(operands);
}

fn encode_str_words(s: &str) -> Vec<u32> {
    let bytes = s.as_bytes();
    let word_count = (bytes.len() + 1).div_ceil(4);
    let mut words = vec![0u32; word_count];
    for (i, &b) in bytes.iter().enumerate() {
        words[i / 4] |= u32::from(b) << ((i % 4) * 8);
    }
    words
}

fn push_inst_str(out: &mut Vec<u32>, opcode: u16, prefix_operands: &[u32], text: &str) {
    let str_words = encode_str_words(text);
    let word_count = (1 + prefix_operands.len() + str_words.len()) as u32;
    out.push((word_count << 16) | u32::from(opcode));
    out.extend_from_slice(prefix_operands);
    out.extend_from_slice(&str_words);
}

fn push_entry_point(
    out: &mut Vec<u32>,
    exec_model: u32,
    entry_id: u32,
    name: &str,
    interfaces: &[u32],
) {
    let str_words = encode_str_words(name);
    let word_count = (1 + 2 + str_words.len() + interfaces.len()) as u32;
    out.push((word_count << 16) | u32::from(op::ENTRY_POINT));
    out.push(exec_model);
    out.push(entry_id);
    out.extend_from_slice(&str_words);
    out.extend_from_slice(interfaces);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct DecodedInst {
        opcode: u16,
        operands: Vec<u32>,
    }

    fn decode_words(words: &[u32]) -> Vec<DecodedInst> {
        assert!(words.len() >= 5);
        assert_eq!(words[0], SPIRV_MAGIC);
        let mut out = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let hdr = words[i];
            let wc = (hdr >> 16) as usize;
            let opcode = (hdr & 0xFFFF) as u16;
            assert!(wc >= 1 && i + wc <= words.len());
            out.push(DecodedInst {
                opcode,
                operands: words[i + 1..i + wc].to_vec(),
            });
            i += wc;
        }
        out
    }

    fn decode_cstr(words: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for &w in words {
            for b in w.to_le_bytes() {
                if b == 0 {
                    return String::from_utf8(bytes).expect("valid UTF-8");
                }
                bytes.push(b);
            }
        }
        String::from_utf8(bytes).expect("valid UTF-8")
    }

    fn has_extension(insts: &[DecodedInst], name: &str) -> bool {
        insts
            .iter()
            .any(|inst| inst.opcode == op::EXTENSION && decode_cstr(&inst.operands) == name)
    }

    fn has_execution_mode(insts: &[DecodedInst], mode: u32) -> bool {
        insts
            .iter()
            .any(|inst| inst.opcode == op::EXECUTION_MODE && inst.operands.get(1) == Some(&mode))
    }

    #[test]
    fn non_private_pointer_set_on_workgroup_and_bda_loads_and_stores() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "rt4_non_private_pointer",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let base = e.load_buf_base(0);
        let smem = e.shared_alloc("tile", 16, 64);
        let zero = e.const_u32(0);

        let g_u32 = e.ld_global_u32(base, zero, false);
        let g_f32 = e.ld_global_f32(base, e.const_u32(4));
        let g_v4 = e.ld_global_v4_u32(Window16B::verified(base, e.const_u32(16), "spirv_test"), true);

        e.st_shared_u32(smem, g_u32);
        e.st_shared_f32(e.add_u32(smem, e.const_u32(4)), g_f32);
        e.barrier();

        let s_u32 = e.ld_shared_u32(smem);
        let s_f32 = e.ld_shared_f32(e.add_u32(smem, e.const_u32(4)));
        let _s_u16 = e.ld_shared_u16(smem).expect("ld_shared_u16");

        e.st_global_u32(base, zero, e.add_u32(s_u32, g_v4[0]));
        e.st_global_f32(base, e.const_u32(4), s_f32);

        let module = e.finish();
        let insts = decode_words(&module.words);

        // Track pointer storage classes from OpTypePointer -> OpAccessChain / OpBitcast / OpConvertUToPtr.
        let mut ptr_type_sc: HashMap<u32, u32> = HashMap::new();
        let mut val_sc: HashMap<u32, u32> = HashMap::new();
        for inst in &insts {
            match inst.opcode {
                op::TYPE_POINTER => {
                    ptr_type_sc.insert(inst.operands[0], inst.operands[1]);
                }
                op::VARIABLE => {
                    val_sc.insert(inst.operands[1], inst.operands[2]);
                }
                op::ACCESS_CHAIN | op::CONVERT_U_TO_PTR => {
                    if let Some(&sc_val) = ptr_type_sc.get(&inst.operands[0]) {
                        val_sc.insert(inst.operands[1], sc_val);
                    }
                }
                _ => {}
            }
        }

        let mut wg_loads = 0usize;
        let mut wg_stores = 0usize;
        let mut bda_loads = 0usize;
        let mut bda_stores = 0usize;

        for inst in &insts {
            match inst.opcode {
                op::LOAD => {
                    let ptr_id = inst.operands[2];
                    let storage_class = val_sc.get(&ptr_id).copied();
                    let mem_access = inst.operands.get(3).copied().unwrap_or(0);
                    match storage_class {
                        Some(sc::WORKGROUP) => {
                            wg_loads += 1;
                            assert_ne!(
                                mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                                0,
                                "Workgroup OpLoad must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                            );
                        }
                        Some(sc::PHYSICAL_STORAGE_BUFFER) => {
                            bda_loads += 1;
                            assert_ne!(
                                mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                                0,
                                "PhysicalStorageBuffer OpLoad must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                            );
                        }
                        _ => {
                            assert_eq!(
                                mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                                0,
                                "non-shared/non-BDA OpLoad (sc={storage_class:?}) must not set NonPrivatePointer"
                            );
                        }
                    }
                }
                op::STORE => {
                    let ptr_id = inst.operands[0];
                    let storage_class = val_sc.get(&ptr_id).copied();
                    let mem_access = inst.operands.get(2).copied().unwrap_or(0);
                    match storage_class {
                        Some(sc::WORKGROUP) => {
                            wg_stores += 1;
                            assert_ne!(
                                mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                                0,
                                "Workgroup OpStore must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                            );
                        }
                        Some(sc::PHYSICAL_STORAGE_BUFFER) => {
                            bda_stores += 1;
                            assert_ne!(
                                mem_access & MEM_ACCESS_NON_PRIVATE_POINTER,
                                0,
                                "PhysicalStorageBuffer OpStore must set NonPrivatePointer (0x20), got 0x{mem_access:x}"
                            );
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        assert_eq!(wg_loads, 3, "expected 3 Workgroup OpLoads");
        assert_eq!(wg_stores, 2, "expected 2 Workgroup OpStores");
        // 1 BDA load for `load_buf_base(0)` from `arguments_addr` + 3 user global loads.
        assert_eq!(bda_loads, 4, "expected 4 PhysicalStorageBuffer OpLoads");
        assert_eq!(bda_stores, 2, "expected 2 PhysicalStorageBuffer OpStores");
    }

    #[test]
    fn maximal_reconvergence_extension_and_mode_are_gated() {
        let meta = KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        };
        let enabled = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "reconv_on",
            DirectLaunchAbi::new(0, 0),
        )
        .with_maximal_reconvergence(true);
        enabled.set_kernel_meta(meta);
        let mod_on = enabled.finish();
        let insts_on = decode_words(&mod_on.words);
        assert!(
            has_extension(&insts_on, "SPV_KHR_maximal_reconvergence"),
            "enabled emitter must emit SPV_KHR_maximal_reconvergence"
        );
        assert!(
            has_execution_mode(&insts_on, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR),
            "enabled emitter must emit MaximallyReconvergesKHR"
        );

        let disabled = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "reconv_off",
            DirectLaunchAbi::new(0, 0),
        )
        .with_maximal_reconvergence(false);
        disabled.set_kernel_meta(meta);
        assert!(!disabled.maximal_reconvergence_enabled());
        let mod_off = disabled.finish();
        let insts_off = decode_words(&mod_off.words);
        assert!(
            !has_extension(&insts_off, "SPV_KHR_maximal_reconvergence"),
            "disabled emitter must omit SPV_KHR_maximal_reconvergence"
        );
        assert!(
            !has_execution_mode(&insts_off, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR),
            "disabled emitter must omit MaximallyReconvergesKHR"
        );
    }

    #[test]
    fn spirv_shifts_mask_count_mod_32() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "spirv_shift_mask",
            DirectLaunchAbi::new(1, 2),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let a = e.load_param_u32(0);
        let sh = e.load_param_u32(1);
        let l = e.shl_u32(a, sh);
        let r = e.shr_u32(l, sh);
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        e.st_global_u32(base, z, r);

        let module = e.finish();
        let insts = decode_words(&module.words);
        let bit_and_count = insts.iter().filter(|i| i.opcode == op::BITWISE_AND).count();
        let shl_count = insts
            .iter()
            .filter(|i| i.opcode == op::SHIFT_LEFT_LOGICAL)
            .count();
        let shr_count = insts
            .iter()
            .filter(|i| i.opcode == op::SHIFT_RIGHT_LOGICAL)
            .count();
        assert!(
            bit_and_count >= 2 && shl_count >= 1 && shr_count >= 1,
            "SPIR-V shl_u32/shr_u32 must mask shift count with OpBitwiseAnd 31 before shifting"
        );
    }

    fn validate_with_spirv_val(module: &SpirvModule) {
        if let Ok(mut child) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            use std::io::Write;
            let bytes = module.to_bytes();
            child.stdin.take().unwrap().write_all(&bytes).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "spirv-val --target-env vulkan1.3 failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    fn collect_control_barriers(module: &SpirvModule) -> Vec<(u32, u32, u32)> {
        let insts = decode_words(&module.words);
        let const_u32: HashMap<u32, u32> = insts
            .iter()
            .filter(|i| i.opcode == op::CONSTANT && i.operands.len() == 3)
            .map(|i| (i.operands[1], i.operands[2]))
            .collect();
        insts
            .iter()
            .filter(|i| i.opcode == op::CONTROL_BARRIER)
            .map(|b| {
                (
                    *const_u32.get(&b.operands[0]).expect("exec scope const"),
                    *const_u32.get(&b.operands[1]).expect("mem scope const"),
                    *const_u32.get(&b.operands[2]).expect("mem sem const"),
                )
            })
            .collect()
    }

    #[test]
    fn spirv_workgroup_barrier_scopes_to_global_stores() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "spirv_wg_barrier_scope",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let smem = e.shared_alloc("s", 4, 256);
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        // 1. Explicit shared-memory-only barrier -> WORKGROUP_BARRIER.
        e.st_shared_u32(smem, z);
        e.barrier_shared();
        // 2. Full barrier (SharedAndDevice) -> VULKAN_BARRIER.
        let v = e.ld_global_u32(base, z, false);
        e.st_global_u32(base, z, v);
        e.barrier();
        // 3. Explicit shared-memory-only barrier -> WORKGROUP_BARRIER again.
        e.st_shared_u32(smem, v);
        e.barrier_shared();

        let module = e.finish();
        validate_with_spirv_val(&module);
        let bars = collect_control_barriers(&module);
        assert_eq!(
            bars,
            vec![
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
            ]
        );
    }

    #[test]
    fn spirv_ld_global_v2_u32_emits_single_v2_load() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "spirv_v2_u32_load",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        let [lo, hi] = e.ld_global_v2_u32_with_mode(
            base,
            z,
            seismic_schedule::AccessMode::Streaming,
        );
        let sum = e.add_u32(lo, hi);
        e.st_global_u32(base, z, sum);

        let module = e.finish();
        let insts = decode_words(&module.words);
        let v2_type_id = insts
            .iter()
            .find(|i| i.opcode == op::TYPE_VECTOR && i.operands.len() == 3 && i.operands[2] == 2)
            .expect("must emit OpTypeVector u32 2")
            .operands[0];
        let v2_loads: Vec<_> = insts
            .iter()
            .filter(|i| i.opcode == op::LOAD && i.operands.first() == Some(&v2_type_id))
            .collect();
        assert_eq!(v2_loads.len(), 1, "must emit exactly one v2u32 OpLoad");
        assert_eq!(
            v2_loads[0].operands[3],
            MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER,
            "streaming v2u32 load must carry Aligned | NonTemporal | NonPrivatePointer"
        );
        assert_eq!(v2_loads[0].operands[4], 8, "v2u32 load must have 8-byte alignment");
    }

    /// mnnmhv #1 witness: under `OpMemoryModel PhysicalStorageBuffer64 Vulkan`,
    /// subgroup and workgroup barriers after a `PhysicalStorageBuffer` store must
    /// carry `MakeAvailable | MakeVisible` alongside `AcquireRelease | WorkgroupMemory | UniformMemory`
    /// (and a subgroup barrier must NOT clear pending workgroup-wide visibility),
    /// while subsequent pure-SMEM barriers stay scoped to `WorkgroupMemory`, and the
    /// assembled SPIR-V module must pass `spirv-val --target-env vulkan1.3`.
    #[test]
    fn mnnmhv_1_spirv_barriers_carry_make_available_visible_and_pass_spirv_val() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "mnnmhv_1_vulkan_mem_model",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        let v = e.ld_global_u32(base, z, false);
        e.st_global_u32(base, z, v);
        // Subgroup and workgroup full barriers emit VULKAN_BARRIER directly.
        SimtBuilder::subgroup_barrier(&e);
        e.barrier();
        // Explicit shared-only barriers emit WORKGROUP_BARRIER directly.
        e.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Subgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
        e.barrier_shared();
        let module = e.finish();

        validate_with_spirv_val(&module);
        let bars = collect_control_barriers(&module);
        assert_eq!(
            bars,
            vec![
                (scope::SUBGROUP, scope::SUBGROUP, mem_sem::VULKAN_BARRIER),
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                (scope::SUBGROUP, scope::SUBGROUP, mem_sem::WORKGROUP_BARRIER),
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
            ]
        );
    }

    #[test]
    fn spirv_barrier_scoping_handles_loops_nested_loops_and_branches() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "spirv_barrier_cfg_scope",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let smem = e.shared_alloc("tile", 4, 256);
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        let one = e.const_u32(1);
        let four = e.const_u32(4);

        // Case 1: Pure SMEM K-loop (`barrier_shared`) followed by epilogue global store.
        // Inner-loop shared barrier must stay WORKGROUP_BARRIER (no L0/L1 flush).
        e.for_loop_u32(z, four, one, None, |b, _| {
            let v = b.ld_global_u32(base, z, false);
            b.st_shared_u32(smem, v);
            b.barrier_shared();
            let _ = b.ld_shared_u32(smem);
            Ok(())
        })
        .unwrap();
        // Epilogue store after loop does NOT retroactively dirty the inner loop.
        e.st_global_u32(base, z, one);
        // Clear dirty state before Case 2.
        e.barrier();

        // Case 2: Loop-carried global store (barrier BEFORE st_global inside loop).
        // Backedge must retroactively upgrade barrier to VULKAN_BARRIER.
        e.for_loop_u32(z, four, one, None, |b, _| {
            b.barrier();
            b.st_global_u32(base, z, one);
            Ok(())
        })
        .unwrap();
        // Clear dirty state before Case 3.
        e.barrier();

        // Case 3: Nested loop where outer loop ends with st_global after inner SMEM loop.
        // Inner loop's barrier must be upgraded to VULKAN_BARRIER for the outer backedge.
        e.for_loop_u32(z, four, one, None, |b, _| {
            b.for_loop_u32(z, four, one, None, |b, _| {
                b.st_shared_u32(smem, one);
                b.barrier();
                Ok(())
            })?;
            b.st_global_u32(base, z, one);
            Ok(())
        })
        .unwrap();
        // Clear dirty state before Case 4.
        e.barrier();

        // Case 4: Branch where only `then` stores to global; post-merge barrier must be VULKAN_BARRIER.
        let pred = e.cmp_u32(SimtCmp::Eq, e.tid_x(), z);
        e.if_else(
            pred,
            |b| {
                b.st_global_u32(base, z, one);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        e.barrier();

        let module = e.finish();
        validate_with_spirv_val(&module);
        let bars = collect_control_barriers(&module);
        assert_eq!(
            bars,
            vec![
                // Case 1 inner loop: pure SMEM -> WORKGROUP_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
                // Case 1 post-epilogue clear -> VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // Case 2 loop-carried -> upgraded to VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // Case 2 post-loop clear -> VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // Case 3 nested loop -> upgraded to VULKAN_BARRIER by outer backedge
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // Case 3 post-outer clear -> VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // Case 4 post-branch -> VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            ]
        );
    }

    #[test]
    fn mvpwnk_5_spirv_war_barrier_upgrades_to_vulkan_barrier() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "mvpwnk_5_war_barrier",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let smem = e.shared_alloc("s", 4, 256);
        let base = e.load_buf_base(0);
        let z = e.const_u32(0);
        let one = e.const_u32(1);
        let four = e.const_u32(4);

        // 1. Straight-line WAR: ld_global -> barrier() -> st_global MUST be VULKAN_BARRIER.
        let v = e.ld_global_u32(base, z, false);
        e.barrier();
        e.st_global_u32(base, z, v);

        // Clear dirty state.
        e.barrier();

        // 2. Explicit barrier_shared() between ld_global and st_global stays WORKGROUP_BARRIER.
        let v2 = e.ld_global_u32(base, z, false);
        e.st_shared_u32(smem, v2);
        e.barrier_shared();
        let s2 = e.ld_shared_u32(smem);
        e.st_global_u32(base, z, s2);

        // Clear dirty state.
        e.barrier();

        // 3. Loop-carried WAR: loop with ld_global -> barrier(), followed by post-loop st_global.
        e.for_loop_u32(z, four, one, None, |b, _| {
            let lv = b.ld_global_u32(base, z, false);
            b.st_shared_u32(smem, lv);
            b.barrier();
            Ok(())
        })
        .unwrap();
        e.st_global_u32(base, z, one);

        let module = e.finish();
        validate_with_spirv_val(&module);
        let bars = collect_control_barriers(&module);
        assert_eq!(
            bars,
            vec![
                // 1. Straight-line WAR -> upgraded to VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // Clear after st_global -> VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // 2. Explicit barrier_shared() -> stays WORKGROUP_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
                // Clear after st_global -> VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                // 3. Loop-carried WAR -> upgraded to VULKAN_BARRIER
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
            ]
        );
    }

    #[test]
    fn spirv_barrier_explicit_emits_exact_vulkan_memory_model_scopes() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "spirv_barrier_explicit",
            DirectLaunchAbi::new(0, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Device,
            MemOrder::AcqRel,
            MemDomain::Device,
        );
        e.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );
        e.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Subgroup,
            MemOrder::AcqRel,
            MemDomain::Shared,
        );
        e.barrier_explicit(
            ExecScope::Subgroup,
            MemScope::Subgroup,
            MemOrder::AcqRel,
            MemDomain::SharedAndDevice,
        );

        let module = e.finish();
        validate_with_spirv_val(&module);
        let bars = collect_control_barriers(&module);
        assert_eq!(
            bars,
            vec![
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::WORKGROUP_BARRIER),
                (scope::WORKGROUP, scope::DEVICE, mem_sem::DEVICE_BARRIER),
                (scope::WORKGROUP, scope::WORKGROUP, mem_sem::VULKAN_BARRIER),
                (scope::SUBGROUP, scope::SUBGROUP, mem_sem::WORKGROUP_BARRIER),
                (scope::SUBGROUP, scope::SUBGROUP, mem_sem::VULKAN_BARRIER),
            ]
        );
    }

    #[test]
    fn spirv_coherence_strips_nontemporal_emits_volatile_and_passes_spirv_val() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "spirv_coherence_modes",
            DirectLaunchAbi::new(3, 1),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        e.set_buffer_coherence(0, StorageCoherence::DeviceLocal);
        e.set_buffer_coherence(1, StorageCoherence::HostVisible);
        e.set_buffer_coherence(2, StorageCoherence::Awaited);

        let b_dev = e.load_buf_base(0);
        let b_host = e.load_buf_base(1);
        let b_wait = e.load_buf_base(2);
        let b_ind = e.load_param_u64(0);
        assert!(!e.is_base_system_coherent(b_dev));
        assert!(e.is_base_system_coherent(b_host));
        assert!(e.is_base_system_coherent(b_wait));
        assert!(!e.is_base_system_coherent(b_ind));
        e.mark_ptr_system_coherent(b_ind);
        assert!(e.is_base_system_coherent(b_ind));

        let z = e.const_u32(0);
        let v_dev = e.ld_global_u32_with_mode(b_dev, z, seismic_schedule::AccessMode::Streaming);
        let v_host = e.ld_global_u32_with_mode(b_host, z, seismic_schedule::AccessMode::Streaming);
        let v_wait = e.ld_global_u32_with_mode(b_wait, z, seismic_schedule::AccessMode::Streaming);
        let v_ind = e.ld_global_u32_with_mode(b_ind, z, seismic_schedule::AccessMode::Streaming);
        let sum = e.add_u32(e.add_u32(v_dev, v_host), e.add_u32(v_wait, v_ind));
        e.st_global_u32(b_dev, z, sum);

        let module = e.finish();
        validate_with_spirv_val(&module);
        let insts = decode_words(&module.words);
        let u32_ty = insts
            .iter()
            .find(|i| i.opcode == op::TYPE_INT && i.operands.len() == 3 && i.operands[1] == 32 && i.operands[2] == 0)
            .expect("u32 type")
            .operands[0];
        let u32_loads: Vec<u32> = insts
            .iter()
            .filter(|i| {
                i.opcode == op::LOAD
                    && i.operands.first() == Some(&u32_ty)
                    && i.operands.len() >= 4
            })
            .map(|i| i.operands[3])
            .collect();
        assert_eq!(
            u32_loads,
            vec![
                // DeviceLocal streaming keeps NonTemporal.
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER,
                // HostVisible streaming strips NonTemporal (without Volatile).
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
                // Awaited streaming strips NonTemporal and emits Volatile.
                MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
                // Indirect system-coherent pointer strips NonTemporal and emits Volatile.
                MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
            ]
        );
    }

    #[test]
    fn set_exact_math_emits_no_contraction_decorations_and_validates() {
        let count_no_contraction = |exact: bool| -> usize {
            let e = SpirvEmitter::new(
                SpirvTarget::vulkan_1_3(),
                "exact_math_spv",
                DirectLaunchAbi::new(1, 0),
            );
            e.set_kernel_meta(KernelMeta {
                block_threads: 64,
                min_ctas_per_sm: 1,
                required_min_ctas_per_sm: 1,
                required_subgroup_size: None,
                max_smem_bytes: 0,
                pdl_policy: crate::PdlPolicy::disabled(),
            });
            e.set_exact_math(exact);
            let out = e.load_buf_base(0);
            let x = e.const_f32(1.5);
            let y = e.const_f32(2.0);
            let a = e.add_f32(x, y);
            let b = e.mul_f32(a, y);
            let c = e.fma_f32(a, b, x);
            let d = e.exp_f32(c);
            let f = e.rsqrt_f32(d);
            let g = e.div_f32(f, y);
            e.st_global_f32(out, e.const_u32(0), g);
            let module = e.finish();
            validate_with_spirv_val(&module);
            decode_words(&module.words)
                .iter()
                .filter(|i| {
                    i.opcode == op::DECORATE
                        && i.operands.len() == 2
                        && i.operands[1] == dec::NO_CONTRACTION
                })
                .count()
        };

        assert_eq!(
            count_no_contraction(false),
            0,
            "Standard mode must not emit OpDecorate NoContraction"
        );
        assert!(
            count_no_contraction(true) >= 6,
            "Exact mode must emit OpDecorate NoContraction on f32 arithmetic and transcendentals"
        );
    }

    #[test]
    fn spirv_constant_shift_folds_mask() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "const_shift_spv",
            DirectLaunchAbi::new(1, 0),
        );
        let meta = KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        };
        e.set_kernel_meta(meta);
        let out = e.load_buf_base(0);
        let z = e.const_u32(0);
        let x = e.ld_global_u32(out, z, false);
        let c4 = e.const_u32(4);
        let c36 = e.const_u32(36); // folds mod 32 -> 4
        let a = e.shl_u32(x, c4);
        let b = e.shr_u32(a, c36);
        let c = e.shr_i32(b, c4);
        e.st_global_u32(out, z, c);
        let module = e.finish();
        validate_with_spirv_val(&module);
        let bitwise_ands = decode_words(&module.words)
            .iter()
            .filter(|i| i.opcode == op::BITWISE_AND)
            .count();
        assert_eq!(
            bitwise_ands, 0,
            "constant shifts must not emit OpBitwiseAnd mask"
        );

        // Dynamic shift still emits OpBitwiseAnd mask.
        let e_dyn = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "dyn_shift_spv",
            DirectLaunchAbi::new(1, 0),
        );
        e_dyn.set_kernel_meta(meta);
        let out2 = e_dyn.load_buf_base(0);
        let x2 = e_dyn.ld_global_u32(out2, e_dyn.const_u32(0), false);
        let dyn_sh = e_dyn.tid_x();
        let d = e_dyn.shr_u32(x2, dyn_sh);
        e_dyn.st_global_u32(out2, e_dyn.const_u32(0), d);
        let mod_dyn = e_dyn.finish();
        validate_with_spirv_val(&mod_dyn);
        let dyn_ands = decode_words(&mod_dyn.words)
            .iter()
            .filter(|i| i.opcode == op::BITWISE_AND)
            .count();
        assert_eq!(dyn_ands, 1, "dynamic shift must still mask with OpBitwiseAnd");
    }

    #[test]
    fn spirv_sin_cos_emits_cody_waite_two_pi_reduction_and_validates() {
        let e = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "cody_waite_trig_spv",
            DirectLaunchAbi::new(1, 0),
        );
        e.set_kernel_meta(KernelMeta {
            block_threads: 64,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: 0,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let out = e.load_buf_base(0);
        let x = e.const_f32(131_072.0);
        let s = e.sin_f32(x);
        let c = e.cos_f32(x);
        let sum = e.add_f32(s, c);
        e.st_global_f32(out, e.const_u32(0), sum);
        let module = e.finish();
        validate_with_spirv_val(&module);

        let ext_ops: Vec<u32> = decode_words(&module.words)
            .iter()
            .filter(|i| i.opcode == op::EXT_INST && i.operands.len() >= 4)
            .map(|i| i.operands[3])
            .collect();
        assert_eq!(
            ext_ops,
            vec![
                glsl::F_ABS,
                glsl::ROUND_EVEN,
                glsl::FMA,
                glsl::FMA,
                glsl::SIN,
                glsl::F_ABS,
                glsl::ROUND_EVEN,
                glsl::FMA,
                glsl::FMA,
                glsl::COS,
            ],
            "sin_f32 and cos_f32 must each emit guarded 2-part FMA Cody-Waite 2*pi reduction before GLSL Sin/Cos"
        );
        let decoded = decode_words(&module.words);
        assert!(
            decoded.iter().any(|i| i.opcode == 188),
            "Cody-Waite fast path must guard |x| <= 524288.0 via Khronos OpFOrdLessThanEqual (188)"
        );
        assert!(
            decoded.iter().any(|i| i.opcode == op::SELECT),
            "Cody-Waite fast path must select between reduced and raw x via OpSelect"
        );
    }

    #[test]
    fn spirv_mma_fold_s32_to_f32_validates_with_spirv_val_and_zero_smem() {
        let target = SpirvTarget::vulkan_1_3_coop_mat();
        let e = SpirvEmitter::new(target, "fold_s32_spv", DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 2048,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let s32_spec = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let f32_spec = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let smem_a = e.shared_alloc("a_s8", 16, 16 * 16);
        let smem_b = e.shared_alloc("b_s8", 16, 16 * 16);
        let acc_s32 = e.mma_zero(s32_spec).expect("s32 zero");
        let acc_f32 = e.mma_zero(f32_spec).expect("f32 zero");
        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: MmaElem::S8,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: MmaElem::S8,
        };
        let mut acc_s32 = e
            .mma_step(s32_spec, &a_op, &b_op, acc_s32, None)
            .expect("coopmat s8 step");
        let mut acc_f32 = acc_f32;
        e.mma_fold_s32_to_f32(
            s32_spec,
            f32_spec,
            &mut acc_s32,
            &mut acc_f32,
            crate::MmaFoldScales::Uniform {
                scale_a: e.const_f32(0.25),
                scale_b: e.const_f32(0.5),
                bias: Some(e.const_f32(-0.125)),
            },
        )
        .expect("mma_fold_s32_to_f32");
        // Non-uniform scales must fail closed on opaque SPV_KHR_cooperative_matrix.
        let err = e
            .mma_fold_s32_to_f32(
                s32_spec,
                f32_spec,
                &mut acc_s32,
                &mut acc_f32,
                crate::MmaFoldScales::Fragment2x2 {
                    a_scales: [e.const_f32(1.0), e.const_f32(2.0)],
                    b_scales: [e.const_f32(1.0), e.const_f32(3.0)],
                    biases: None,
                },
            )
            .expect_err("non-uniform scales must fail closed on SPIR-V cooperative matrix");
        assert!(err.contains("opaque element coordinate mapping"), "unexpected error: {err}");
        let module = e.finish();
        validate_with_spirv_val(&module);

        let decoded = decode_words(&module.words);
        assert!(
            decoded.iter().any(|i| i.opcode == op::CONVERT_S_TO_F),
            "expected OpConvertSToF on cooperative matrix"
        );
        assert!(
            decoded.iter().any(|i| i.opcode == op::MATRIX_TIMES_SCALAR),
            "expected OpMatrixTimesScalar on cooperative matrix"
        );
        assert!(
            decoded.iter().any(|i| i.opcode == op::COMPOSITE_CONSTRUCT),
            "expected OpCompositeConstruct bias splat on cooperative matrix"
        );
        assert!(
            !decoded.iter().any(|i| i.opcode == op::COOPERATIVE_MATRIX_STORE_KHR),
            "mma_fold_s32_to_f32 must emit 0 SMEM/global cooperative matrix stores"
        );
        assert!(
            !decoded.iter().any(|i| i.opcode == op::CONTROL_BARRIER),
            "mma_fold_s32_to_f32 must emit 0 barriers"
        );
    }

    #[test]
    fn spirv_s8_coop_mat_saturating_accumulation_emits_bit_0x10_and_validates() {
        let target = SpirvTarget::vulkan_1_3_coop_mat();
        let e = SpirvEmitter::new(target, "s8_sat_spv", DirectLaunchAbi::new(1, 0))
            .with_s8_coop_mat_saturating(true);
        e.set_kernel_meta(KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 2048,
            pdl_policy: crate::PdlPolicy::disabled(),
        });
        let s32_spec = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let smem_a = e.shared_alloc("a_s8", 16, 16 * 16);
        let smem_b = e.shared_alloc("b_s8", 16, 16 * 16);
        let acc_s32 = e.mma_zero(s32_spec).expect("s32 zero");
        let a_op = MmaOperand::SmemTile {
            offset: smem_a,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: MmaElem::S8,
        };
        let b_op = MmaOperand::SmemTile {
            offset: smem_b,
            row_stride_bytes: 16,
            transpose: false,
            elem_dtype: MmaElem::S8,
        };
        let _acc_s32 = e
            .mma_step(s32_spec, &a_op, &b_op, acc_s32, None)
            .expect("coopmat s8 saturating step");
        let module = e.finish();
        validate_with_spirv_val(&module);

        let decoded = decode_words(&module.words);
        let mul_add = decoded
            .iter()
            .find(|i| i.opcode == op::COOPERATIVE_MATRIX_MUL_ADD_KHR)
            .expect("expected OpCooperativeMatrixMulAddKHR");
        assert_eq!(
            mul_add.operands.last().copied(),
            Some(COOP_SIGNED_ALL | COOP_SATURATING_ACCUMULATION),
            "expected SaturatingAccumulation bit 0x10 alongside COOP_SIGNED_ALL"
        );
    }
}
