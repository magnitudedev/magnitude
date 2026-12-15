//! SPIR-V instruction encoding and numeric constants.

pub const SPIRV_MAGIC: u32 = 0x0723_0203;
pub const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
pub const SPIRV_VERSION_1_6: u32 = 0x0001_0600;

pub(super) mod op {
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
    pub const FUNCTION_PARAMETER: u16 = 55;
    pub const FUNCTION_END: u16 = 56;
    pub const FUNCTION_CALL: u16 = 57;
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
    pub const IS_NAN: u16 = 156;
    pub const LOGICAL_OR: u16 = 166;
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
    pub const LOOP_MERGE: u16 = 246;
    pub const SELECTION_MERGE: u16 = 247;
    pub const LABEL: u16 = 248;
    pub const BRANCH: u16 = 249;
    pub const BRANCH_CONDITIONAL: u16 = 250;
    pub const RETURN: u16 = 253;
    pub const RETURN_VALUE: u16 = 254;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
    pub const GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
    pub const FMA_KHR: u16 = 4427;
    pub const S_DOT: u16 = 4450;
    pub const U_DOT: u16 = 4451;
    pub const SU_DOT: u16 = 4452;
    pub const TYPE_COOPERATIVE_MATRIX_KHR: u16 = 4456;
    pub const COOPERATIVE_MATRIX_LOAD_KHR: u16 = 4457;
    pub const COOPERATIVE_MATRIX_STORE_KHR: u16 = 4458;
    pub const COOPERATIVE_MATRIX_MUL_ADD_KHR: u16 = 4459;
    pub const COOPERATIVE_MATRIX_LENGTH_KHR: u16 = 4460;
}

pub(super) mod cap {
    pub const SHADER: u32 = 1;
    pub const FLOAT16: u32 = 9;
    pub const INT64: u32 = 11;
    pub const INT64_ATOMICS: u32 = 12;
    pub const INT16: u32 = 22;
    pub const INT8: u32 = 39;
    pub const GROUP_NON_UNIFORM: u32 = 61;
    pub const GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
    pub const FLOAT8_EXT: u32 = 4212;
    pub const FLOAT8_COOPERATIVE_MATRIX_EXT: u32 = 4213;
    pub const WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR: u32 = 4428;
    pub const WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR: u32 = 4430;
    pub const DENORM_PRESERVE: u32 = 4464;
    pub const SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
    pub const ROUNDING_MODE_RTE: u32 = 4467;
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

pub(super) mod sc {
    pub const INPUT: u32 = 1;
    pub const WORKGROUP: u32 = 4;
    pub const FUNCTION: u32 = 7;
    pub const PUSH_CONSTANT: u32 = 9;
    pub const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
}

pub(super) mod dec {
    pub const BLOCK: u32 = 2;
    pub const ARRAY_STRIDE: u32 = 6;
    pub const BUILT_IN: u32 = 11;
    pub const ALIASED: u32 = 20;
    pub const OFFSET: u32 = 35;
    pub const NO_CONTRACTION: u32 = 42;
}

pub(super) mod builtin {
    pub const WORKGROUP_ID: u32 = 26;
    pub const LOCAL_INVOCATION_ID: u32 = 27;
    pub const SUBGROUP_ID: u32 = 40;
    pub const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
}

pub(super) mod scope {
    pub const DEVICE: u32 = 1;
    pub const WORKGROUP: u32 = 2;
    pub const SUBGROUP: u32 = 3;
}

pub(super) mod mem_sem {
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

pub(super) mod glsl {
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

pub(super) const EXEC_MODEL_GL_COMPUTE: u32 = 5;
pub(super) const ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
pub(super) const MEM_MODEL_VULKAN: u32 = 3;
pub(super) const EXEC_MODE_LOCAL_SIZE: u32 = 17;
pub(super) const EXEC_MODE_DENORM_PRESERVE: u32 = 4459;
pub(super) const EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
pub(super) const EXEC_MODE_ROUNDING_MODE_RTE: u32 = 4462;
pub(super) const EXEC_MODE_MAXIMALLY_RECONVERGES_KHR: u32 = 6023;
pub(super) const MEM_ACCESS_VOLATILE: u32 = 0x1;
pub(super) const MEM_ACCESS_ALIGNED: u32 = 0x2;
pub(super) const MEM_ACCESS_NONTEMPORAL: u32 = 0x4;
pub(super) const MEM_ACCESS_NON_PRIVATE_POINTER: u32 = 0x20;
pub(super) const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
pub(super) const COOP_LAYOUT_COL_MAJOR: u32 = 1;
pub(super) const COOP_USE_MATRIX_A: u32 = 0;
pub(super) const COOP_USE_MATRIX_B: u32 = 1;
pub(super) const COOP_USE_ACCUMULATOR: u32 = 2;
pub(super) const COOP_MATRIX_A_SIGNED: u32 = 0x1;
pub(super) const COOP_MATRIX_B_SIGNED: u32 = 0x2;
pub(super) const COOP_MATRIX_C_SIGNED: u32 = 0x4;
pub(super) const COOP_MATRIX_RESULT_SIGNED: u32 = 0x8;
#[cfg(test)]
pub(super) const COOP_SIGNED_ALL: u32 =
    COOP_MATRIX_A_SIGNED | COOP_MATRIX_B_SIGNED | COOP_MATRIX_C_SIGNED | COOP_MATRIX_RESULT_SIGNED;
pub(super) const COOP_SATURATING_ACCUMULATION: u32 = 0x10;
pub(super) const PACKED_VECTOR_FORMAT_4X8_BIT: u32 = 0;
pub(super) const FP_ENCODING_BFLOAT16_KHR: u32 = 0;
pub(super) const FP_ENCODING_FLOAT8_E4M3_EXT: u32 = 4214;

pub(super) fn push_inst(out: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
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

pub(super) fn push_inst_str(out: &mut Vec<u32>, opcode: u16, prefix_operands: &[u32], text: &str) {
    let str_words = encode_str_words(text);
    let word_count = (1 + prefix_operands.len() + str_words.len()) as u32;
    out.push((word_count << 16) | u32::from(opcode));
    out.extend_from_slice(prefix_operands);
    out.extend_from_slice(&str_words);
}

pub(super) fn push_entry_point(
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
