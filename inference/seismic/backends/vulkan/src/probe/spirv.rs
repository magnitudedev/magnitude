//! Minimal SPIR-V 1.5 binary builder and direct emitters for the Vulkan
//! hardware probes (`rte_32_division`, `coopmat_attention`, `registers`).
//!
//! Each emitter produces a complete, sealed SPIR-V 1.5 module with zero
//! `glslang` dependency, matching Seismic's Vulkan launch ABI (push constants
//! holding `(seismic_arguments, seismic_tables)`, argument block of 64-bit
//! buffer device addresses followed by the scalar-result address and launch
//! words, and workgroup size specialization constants 0..3).

use crate::device_info::FormationTarget;
use std::collections::HashMap;

const SPIRV_MAGIC: u32 = 0x0723_0203;

// Opcodes
const OP_EXTENSION: u32 = 10;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_NULL: u32 = 46;
const OP_SPEC_CONSTANT: u32 = 50;
const OP_SPEC_CONSTANT_COMPOSITE: u32 = 51;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COPY_OBJECT: u32 = 83;
const OP_U_CONVERT: u32 = 113;
const OP_F_CONVERT: u32 = 115;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_F_ADD: u32 = 129;
const OP_F_SUB: u32 = 131;
const OP_I_MUL: u32 = 132;
const OP_F_MUL: u32 = 133;
const OP_F_DIV: u32 = 136;
const OP_SELECT: u32 = 169;
const OP_U_GREATER_THAN_EQUAL: u32 = 174;
const OP_U_LESS_THAN: u32 = 176;
const OP_S_LESS_THAN: u32 = 177;
const OP_F_ORD_EQUAL: u32 = 180;
const OP_F_ORD_GREATER_THAN: u32 = 186;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_AND: u32 = 199;
const OP_CONTROL_BARRIER: u32 = 224;
const OP_MEMORY_BARRIER: u32 = 225;
const OP_PHI: u32 = 245;
const OP_LOOP_MERGE: u32 = 246;
const OP_SELECTION_MERGE: u32 = 247;
const OP_LABEL: u32 = 248;
const OP_BRANCH: u32 = 249;
const OP_BRANCH_CONDITIONAL: u32 = 250;
const OP_RETURN: u32 = 253;
const OP_GROUP_NON_UNIFORM_ALL: u32 = 336;
const OP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 345;
const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u32 = 346;
const OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;
const OP_COOPERATIVE_MATRIX_LOAD_KHR: u32 = 4457;
const OP_COOPERATIVE_MATRIX_STORE_KHR: u32 = 4458;
const OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u32 = 4459;

// Capabilities
const CAP_SHADER: u32 = 1;
const CAP_FLOAT16: u32 = 9;
const CAP_INT64: u32 = 11;
const CAP_GROUP_NON_UNIFORM: u32 = 61;
const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR: u32 = 4428;
const CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_KHR: u32 = 4430;
const CAP_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const CAP_DENORM_PRESERVE: u32 = 4464;
const CAP_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4466;
const CAP_ROUNDING_MODE_RTE: u32 = 4467;
const CAP_VULKAN_MEMORY_MODEL: u32 = 5345;
const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const CAP_COOPERATIVE_MATRIX_KHR: u32 = 6022;

// Addressing / memory / execution models
const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
const MEM_GLSL450: u32 = 1;
const MEM_VULKAN: u32 = 3;
const EXEC_GL_COMPUTE: u32 = 5;

// Execution modes
const MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR: u32 = 4421;
const MODE_DENORM_PRESERVE: u32 = 4459;
const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
const MODE_ROUNDING_MODE_RTE: u32 = 4462;

// Storage classes
const SC_INPUT: u32 = 1;
const SC_WORKGROUP: u32 = 4;
const SC_PUSH_CONSTANT: u32 = 9;
const SC_PHYSICAL_STORAGE_BUFFER: u32 = 5349;

// Decorations
const DEC_SPEC_ID: u32 = 1;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_BUILT_IN: u32 = 11;
const DEC_ALIASED: u32 = 20;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_OFFSET: u32 = 35;
const DEC_NO_CONTRACTION: u32 = 42;

// BuiltIns
const BUILTIN_WORKGROUP_SIZE: u32 = 25;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_SUBGROUP_ID: u32 = 40;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;

// Scopes & memory semantics
const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;
const SEM_NONE: u32 = 0;
const SEM_ACQUIRE_RELEASE_WORKGROUP: u32 = 0x108;

// Memory access operands
const MEM_ACCESS_ALIGNED: u32 = 0x2;
const MEM_ACCESS_NON_PRIVATE_POINTER: u32 = 0x20;

// Cooperative matrix layout & use
const COOP_LAYOUT_ROW_MAJOR: u32 = 0;
const COOP_LAYOUT_COL_MAJOR: u32 = 1;
const COOP_USE_A: u32 = 0;
const COOP_USE_B: u32 = 1;
const COOP_USE_ACC: u32 = 2;

// GLSL.std.450 extended instructions
const GLSL_EXP2: u32 = 29;
const GLSL_FMAX: u32 = 40;
const GLSL_FMA: u32 = 50;

fn push_inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    let words = (1 + operands.len()) as u32;
    out.push((words << 16) | opcode);
    out.extend_from_slice(operands);
}

fn push_string_words(out: &mut Vec<u32>, text: &str) {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize((bytes.len() / 4 + 1) * 4, 0);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes(chunk.try_into().expect("4 bytes")));
    }
}

/// Minimal sectioned SPIR-V 1.5 module builder.
struct Builder {
    next_id: u32,
    memory_model: u32,
    capabilities: Vec<u32>,
    extensions: Vec<String>,
    glsl_ext: Option<u32>,
    entry_interface: Vec<u32>,
    exec_modes: Vec<Vec<u32>>,
    annotations: Vec<u32>,
    types_consts: Vec<u32>,
    body: Vec<u32>,
    // Cached core types & constants
    t_void: u32,
    t_bool: u32,
    t_u32: u32,
    t_i32: u32,
    t_u64: u32,
    t_f32: u32,
    t_v3u32: u32,
    c_u32: HashMap<u32, u32>,
    c_i32: HashMap<i32, u32>,
    c_u64: HashMap<u64, u32>,
    c_f32: HashMap<u32, u32>,
    // ABI handles
    wg_x: u32,
    push_var: u32,
    ptr_push_u64: u32,
    ptr_arg_block: u32,
    ptr_psb_u64: u32,
}

impl Builder {
    fn new(
        float16: bool,
        rounding_rte_32: bool,
        denorm_preserve_32: bool,
        subgroup_uniform_control_flow: bool,
    ) -> Self {
        let mut b = Self {
            next_id: 1,
            memory_model: MEM_GLSL450,
            capabilities: Vec::new(),
            extensions: Vec::new(),
            glsl_ext: None,
            entry_interface: Vec::new(),
            exec_modes: Vec::new(),
            annotations: Vec::new(),
            types_consts: Vec::new(),
            body: Vec::new(),
            t_void: 0,
            t_bool: 0,
            t_u32: 0,
            t_i32: 0,
            t_u64: 0,
            t_f32: 0,
            t_v3u32: 0,
            c_u32: HashMap::new(),
            c_i32: HashMap::new(),
            c_u64: HashMap::new(),
            c_f32: HashMap::new(),
            wg_x: 0,
            push_var: 0,
            ptr_push_u64: 0,
            ptr_arg_block: 0,
            ptr_psb_u64: 0,
        };

        b.capability(CAP_SHADER);
        b.capability(CAP_INT64);
        b.capability(CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES);
        b.capability(CAP_SIGNED_ZERO_INF_NAN_PRESERVE);
        b.exec_modes.push(vec![MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 32]);
        if rounding_rte_32 {
            b.capability(CAP_ROUNDING_MODE_RTE);
            b.exec_modes.push(vec![MODE_ROUNDING_MODE_RTE, 32]);
        }
        if denorm_preserve_32 {
            b.capability(CAP_DENORM_PRESERVE);
            b.exec_modes.push(vec![MODE_DENORM_PRESERVE, 32]);
        }
        if float16 {
            b.capability(CAP_FLOAT16);
            b.capability(CAP_ROUNDING_MODE_RTE);
            b.exec_modes.push(vec![MODE_SIGNED_ZERO_INF_NAN_PRESERVE, 16]);
            b.exec_modes.push(vec![MODE_ROUNDING_MODE_RTE, 16]);
        }
        if subgroup_uniform_control_flow {
            b.extension("SPV_KHR_subgroup_uniform_control_flow");
            b.exec_modes.push(vec![MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR]);
        }

        // Core scalar/vector types
        b.t_void = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_VOID, &[b.t_void]);
        b.t_bool = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_BOOL, &[b.t_bool]);
        b.t_u32 = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_INT, &[b.t_u32, 32, 0]);
        b.t_i32 = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_INT, &[b.t_i32, 32, 1]);
        b.t_u64 = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_INT, &[b.t_u64, 64, 0]);
        b.t_f32 = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_FLOAT, &[b.t_f32, 32]);
        b.t_v3u32 = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_VECTOR, &[b.t_v3u32, b.t_u32, 3]);

        // Workgroup size specialization constants (SpecId 0, 1, 2)
        let wg_x = b.id();
        let wg_y = b.id();
        let wg_z = b.id();
        push_inst(&mut b.types_consts, OP_SPEC_CONSTANT, &[b.t_u32, wg_x, 1]);
        push_inst(&mut b.types_consts, OP_SPEC_CONSTANT, &[b.t_u32, wg_y, 1]);
        push_inst(&mut b.types_consts, OP_SPEC_CONSTANT, &[b.t_u32, wg_z, 1]);
        b.decorate(wg_x, DEC_SPEC_ID, &[0]);
        b.decorate(wg_y, DEC_SPEC_ID, &[1]);
        b.decorate(wg_z, DEC_SPEC_ID, &[2]);
        let wg_size = b.id();
        push_inst(
            &mut b.types_consts,
            OP_SPEC_CONSTANT_COMPOSITE,
            &[b.t_v3u32, wg_size, wg_x, wg_y, wg_z],
        );
        b.decorate(wg_size, DEC_BUILT_IN, &[BUILTIN_WORKGROUP_SIZE]);
        b.wg_x = wg_x;

        // Push constants: struct { u64 seismic_arguments; u64 seismic_tables; }
        let push_struct = b.id();
        push_inst(&mut b.types_consts, OP_TYPE_STRUCT, &[push_struct, b.t_u64, b.t_u64]);
        b.decorate(push_struct, DEC_BLOCK, &[]);
        b.member_decorate(push_struct, 0, DEC_OFFSET, &[0]);
        b.member_decorate(push_struct, 1, DEC_OFFSET, &[8]);
        let ptr_push_struct = b.type_pointer(SC_PUSH_CONSTANT, push_struct);
        b.ptr_push_u64 = b.type_pointer(SC_PUSH_CONSTANT, b.t_u64);
        b.push_var = b.id();
        push_inst(&mut b.types_consts, OP_VARIABLE, &[ptr_push_struct, b.push_var, SC_PUSH_CONSTANT]);
        b.entry_interface.push(b.push_var);

        // Argument / input block: readonly buffer { u64 w[]; }
        let (ptr_arg_block, ptr_psb_u64) = b.psb_buffer_type(b.t_u64, 8, true);
        b.ptr_arg_block = ptr_arg_block;
        b.ptr_psb_u64 = ptr_psb_u64;

        b
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn capability(&mut self, cap: u32) {
        if !self.capabilities.contains(&cap) {
            self.capabilities.push(cap);
        }
    }

    fn extension(&mut self, name: &str) {
        if !self.extensions.iter().any(|existing| existing == name) {
            self.extensions.push(name.to_owned());
        }
    }

    fn glsl_ext(&mut self) -> u32 {
        if let Some(id) = self.glsl_ext {
            return id;
        }
        let id = self.id();
        self.glsl_ext = Some(id);
        id
    }

    fn decorate(&mut self, target: u32, dec: u32, operands: &[u32]) {
        let mut ops = Vec::with_capacity(2 + operands.len());
        ops.push(target);
        ops.push(dec);
        ops.extend_from_slice(operands);
        push_inst(&mut self.annotations, OP_DECORATE, &ops);
    }

    fn member_decorate(&mut self, struct_ty: u32, member: u32, dec: u32, operands: &[u32]) {
        let mut ops = Vec::with_capacity(3 + operands.len());
        ops.push(struct_ty);
        ops.push(member);
        ops.push(dec);
        ops.extend_from_slice(operands);
        push_inst(&mut self.annotations, OP_MEMBER_DECORATE, &ops);
    }

    fn type_pointer(&mut self, storage_class: u32, pointee: u32) -> u32 {
        let id = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_POINTER, &[id, storage_class, pointee]);
        id
    }

    /// Declares a `PhysicalStorageBuffer` block `{ elem v[]; }` and returns
    /// `(ptr_to_block, ptr_to_elem)`.
    fn psb_buffer_type(&mut self, elem_ty: u32, stride: u32, readonly: bool) -> (u32, u32) {
        let arr = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_RUNTIME_ARRAY, &[arr, elem_ty]);
        self.decorate(arr, DEC_ARRAY_STRIDE, &[stride]);
        let st = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_STRUCT, &[st, arr]);
        self.decorate(st, DEC_BLOCK, &[]);
        self.member_decorate(st, 0, DEC_OFFSET, &[0]);
        if readonly {
            self.member_decorate(st, 0, DEC_NON_WRITABLE, &[]);
        }
        let ptr_st = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, st);
        let ptr_elem = self.type_pointer(SC_PHYSICAL_STORAGE_BUFFER, elem_ty);
        (ptr_st, ptr_elem)
    }

    /// Declares an aliased `Workgroup` explicit-layout block `{ elem v[count]; }`
    /// and returns `(var_id, ptr_to_elem)`.
    fn workgroup_block(&mut self, elem_ty: u32, stride: u32, count: u32) -> (u32, u32) {
        let count_id = self.const_u32(count);
        let arr = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_ARRAY, &[arr, elem_ty, count_id]);
        self.decorate(arr, DEC_ARRAY_STRIDE, &[stride]);
        let st = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_STRUCT, &[st, arr]);
        self.decorate(st, DEC_BLOCK, &[]);
        self.member_decorate(st, 0, DEC_OFFSET, &[0]);
        let ptr_st = self.type_pointer(SC_WORKGROUP, st);
        let ptr_elem = self.type_pointer(SC_WORKGROUP, elem_ty);
        let var = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[ptr_st, var, SC_WORKGROUP]);
        self.decorate(var, DEC_ALIASED, &[]);
        self.entry_interface.push(var);
        (var, ptr_elem)
    }

    /// Declares an `Input` built-in variable and adds it to the entry point interface.
    fn builtin_input(&mut self, val_ty: u32, builtin: u32) -> u32 {
        let ptr_ty = self.type_pointer(SC_INPUT, val_ty);
        let var = self.id();
        push_inst(&mut self.types_consts, OP_VARIABLE, &[ptr_ty, var, SC_INPUT]);
        self.decorate(var, DEC_BUILT_IN, &[builtin]);
        self.entry_interface.push(var);
        var
    }

    fn const_u32(&mut self, value: u32) -> u32 {
        if let Some(&id) = self.c_u32.get(&value) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_CONSTANT, &[self.t_u32, id, value]);
        self.c_u32.insert(value, id);
        id
    }

    fn const_i32(&mut self, value: i32) -> u32 {
        if let Some(&id) = self.c_i32.get(&value) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_CONSTANT, &[self.t_i32, id, value as u32]);
        self.c_i32.insert(value, id);
        id
    }

    fn const_u64(&mut self, value: u64) -> u32 {
        if let Some(&id) = self.c_u64.get(&value) {
            return id;
        }
        let id = self.id();
        push_inst(
            &mut self.types_consts,
            OP_CONSTANT,
            &[self.t_u64, id, value as u32, (value >> 32) as u32],
        );
        self.c_u64.insert(value, id);
        id
    }

    fn const_f32(&mut self, value: f32) -> u32 {
        let bits = value.to_bits();
        if let Some(&id) = self.c_f32.get(&bits) {
            return id;
        }
        let id = self.id();
        push_inst(&mut self.types_consts, OP_CONSTANT, &[self.t_f32, id, bits]);
        self.c_f32.insert(bits, id);
        id
    }

    fn const_null(&mut self, ty: u32) -> u32 {
        let id = self.id();
        push_inst(&mut self.types_consts, OP_CONSTANT_NULL, &[ty, id]);
        id
    }

    // --- Body instruction helpers ---

    fn label(&mut self, id: u32) {
        push_inst(&mut self.body, OP_LABEL, &[id]);
    }

    fn inst(&mut self, opcode: u32, operands: &[u32]) {
        push_inst(&mut self.body, opcode, operands);
    }

    fn op(&mut self, opcode: u32, res_ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut ops = Vec::with_capacity(2 + operands.len());
        ops.push(res_ty);
        ops.push(id);
        ops.extend_from_slice(operands);
        push_inst(&mut self.body, opcode, &ops);
        id
    }

    fn fp_op(&mut self, opcode: u32, res_ty: u32, operands: &[u32]) -> u32 {
        let id = self.op(opcode, res_ty, operands);
        self.decorate(id, DEC_NO_CONTRACTION, &[]);
        id
    }

    fn glsl_op(&mut self, inst: u32, res_ty: u32, operands: &[u32]) -> u32 {
        let ext = self.glsl_ext();
        let id = self.id();
        let mut ops = Vec::with_capacity(4 + operands.len());
        ops.push(res_ty);
        ops.push(id);
        ops.push(ext);
        ops.push(inst);
        ops.extend_from_slice(operands);
        push_inst(&mut self.body, OP_EXT_INST, &ops);
        id
    }

    fn load_args_addr(&mut self) -> u32 {
        let c0 = self.const_u32(0);
        let ptr = self.op(OP_ACCESS_CHAIN, self.ptr_push_u64, &[self.push_var, c0]);
        self.op(OP_LOAD, self.t_u64, &[ptr])
    }

    fn load_buffer_addr(&mut self, args_addr: u32, index: u32) -> u32 {
        let c0 = self.const_u32(0);
        let idx = self.const_u32(index);
        let blk = self.op(OP_CONVERT_U_TO_PTR, self.ptr_arg_block, &[args_addr]);
        let ptr = self.op(OP_ACCESS_CHAIN, self.ptr_psb_u64, &[blk, c0, idx]);
        self.op(OP_LOAD, self.t_u64, &[ptr, MEM_ACCESS_ALIGNED, 8])
    }

    fn load_push_word(&mut self, args_addr: u32, num_buffers: u64, index: u32) -> u32 {
        let offset = self.const_u64((num_buffers + 1) * 8);
        let base = self.op(OP_I_ADD, self.t_u64, &[args_addr, offset]);
        self.load_buffer_addr(base, index)
    }

    fn load_psb(&mut self, ptr_elem: u32, elem_ty: u32, blk_ptr: u32, index: u32, align: u32) -> u32 {
        let c0 = self.const_u32(0);
        let ptr = self.op(OP_ACCESS_CHAIN, ptr_elem, &[blk_ptr, c0, index]);
        self.op(OP_LOAD, elem_ty, &[ptr, MEM_ACCESS_ALIGNED, align])
    }

    fn store_psb(&mut self, ptr_elem: u32, blk_ptr: u32, index: u32, value: u32, align: u32) {
        let c0 = self.const_u32(0);
        let ptr = self.op(OP_ACCESS_CHAIN, ptr_elem, &[blk_ptr, c0, index]);
        self.inst(OP_STORE, &[ptr, value, MEM_ACCESS_ALIGNED, align]);
    }

    fn workgroup_barrier(&mut self) {
        let wg = self.const_u32(SCOPE_WORKGROUP);
        let sem = self.const_u32(SEM_ACQUIRE_RELEASE_WORKGROUP);
        self.inst(OP_CONTROL_BARRIER, &[wg, wg, sem]);
    }

    fn subgroup_barrier(&mut self) {
        let sg = self.const_u32(SCOPE_SUBGROUP);
        let none = self.const_u32(SEM_NONE);
        self.inst(OP_CONTROL_BARRIER, &[sg, sg, none]);
    }

    fn subgroup_memory_barrier_shared(&mut self) {
        let sg = self.const_u32(SCOPE_SUBGROUP);
        let sem = self.const_u32(SEM_ACQUIRE_RELEASE_WORKGROUP);
        self.inst(OP_MEMORY_BARRIER, &[sg, sem]);
    }

    fn finish(mut self) -> Vec<u32> {
        let fn_ty = self.id();
        push_inst(&mut self.types_consts, OP_TYPE_FUNCTION, &[fn_ty, self.t_void]);
        let main_id = self.id();

        let mut out = Vec::with_capacity(self.types_consts.len() + self.body.len() + 128);
        // Header
        out.extend([SPIRV_MAGIC, crate::formation::PROBE_SPIRV_VERSION, 0, self.next_id, 0]);
        // Capabilities
        for &cap in &self.capabilities {
            push_inst(&mut out, OP_CAPABILITY, &[cap]);
        }
        // Extensions
        for ext in &self.extensions {
            let mut ops = Vec::new();
            push_string_words(&mut ops, ext);
            push_inst(&mut out, OP_EXTENSION, &ops);
        }
        // Extended instruction imports
        if let Some(ext_id) = self.glsl_ext {
            let mut ops = vec![ext_id];
            push_string_words(&mut ops, "GLSL.std.450");
            push_inst(&mut out, OP_EXT_INST_IMPORT, &ops);
        }
        // Memory model
        push_inst(&mut out, OP_MEMORY_MODEL, &[ADDR_PHYSICAL_STORAGE_BUFFER_64, self.memory_model]);
        // Entry point
        {
            let mut ops = vec![EXEC_GL_COMPUTE, main_id];
            push_string_words(&mut ops, "main");
            ops.extend_from_slice(&self.entry_interface);
            push_inst(&mut out, OP_ENTRY_POINT, &ops);
        }
        // Execution modes
        for mode in &self.exec_modes {
            let mut ops = Vec::with_capacity(1 + mode.len());
            ops.push(main_id);
            ops.extend_from_slice(mode);
            push_inst(&mut out, OP_EXECUTION_MODE, &ops);
        }
        // Annotations
        out.extend_from_slice(&self.annotations);
        // Types, constants, global variables
        out.extend_from_slice(&self.types_consts);
        // Function main
        push_inst(&mut out, OP_FUNCTION, &[self.t_void, main_id, 0, fn_ty]);
        out.extend_from_slice(&self.body);
        push_inst(&mut out, OP_FUNCTION_END, &[]);
        out
    }
}

/// SPIR-V module for `rte_32_division`: fp32 add, multiply and divide under
/// `RoundingModeRTE 32`. Buffer 0: `[count][count pairs a, b][count triples
/// a + b, a * b, a / b]`, as u32 bits.
pub(crate) fn rte_32_division(target: &FormationTarget) -> Vec<u32> {
    let mut b = Builder::new(target.float16, true, target.denorm_preserve_32, false);
    let (ptr_u32_blk, ptr_psb_u32) = b.psb_buffer_type(b.t_u32, 4, false);
    let gid_var = b.builtin_input(b.t_v3u32, BUILTIN_GLOBAL_INVOCATION_ID);

    let entry = b.id();
    let ret_blk = b.id();
    let body_blk = b.id();
    let merge_blk = b.id();

    b.label(entry);
    let args = b.load_args_addr();
    let data_addr = b.load_buffer_addr(args, 0);
    let data = b.op(OP_CONVERT_U_TO_PTR, ptr_u32_blk, &[data_addr]);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);

    let count = b.load_psb(ptr_psb_u32, b.t_u32, data, c0, 4);
    let gid_vec = b.op(OP_LOAD, b.t_v3u32, &[gid_var]);
    let i = b.op(OP_COMPOSITE_EXTRACT, b.t_u32, &[gid_vec, 0]);
    let oob = b.op(OP_U_GREATER_THAN_EQUAL, b.t_bool, &[i, count]);
    b.inst(OP_SELECTION_MERGE, &[merge_blk, 0]);
    b.inst(OP_BRANCH_CONDITIONAL, &[oob, ret_blk, body_blk]);

    b.label(ret_blk);
    b.inst(OP_RETURN, &[]);

    b.label(body_blk);
    let two_i = b.op(OP_I_MUL, b.t_u32, &[c2, i]);
    let idx_a = b.op(OP_I_ADD, b.t_u32, &[c1, two_i]);
    let idx_b = b.op(OP_I_ADD, b.t_u32, &[c2, two_i]);
    let a_bits = b.load_psb(ptr_psb_u32, b.t_u32, data, idx_a, 4);
    let b_bits = b.load_psb(ptr_psb_u32, b.t_u32, data, idx_b, 4);
    let a = b.op(OP_BITCAST, b.t_f32, &[a_bits]);
    let bb = b.op(OP_BITCAST, b.t_f32, &[b_bits]);

    let sum = b.fp_op(OP_F_ADD, b.t_f32, &[a, bb]);
    let prod = b.fp_op(OP_F_MUL, b.t_f32, &[a, bb]);
    let quot = b.fp_op(OP_F_DIV, b.t_f32, &[a, bb]);

    let two_count = b.op(OP_I_MUL, b.t_u32, &[c2, count]);
    let three_i = b.op(OP_I_MUL, b.t_u32, &[c3, i]);
    let base = b.op(OP_I_ADD, b.t_u32, &[c1, two_count]);
    let r0 = b.op(OP_I_ADD, b.t_u32, &[base, three_i]);
    let r1 = b.op(OP_I_ADD, b.t_u32, &[r0, c1]);
    let r2 = b.op(OP_I_ADD, b.t_u32, &[r0, c2]);

    let sum_bits = b.op(OP_BITCAST, b.t_u32, &[sum]);
    let prod_bits = b.op(OP_BITCAST, b.t_u32, &[prod]);
    let quot_bits = b.op(OP_BITCAST, b.t_u32, &[quot]);
    b.store_psb(ptr_psb_u32, data, r0, sum_bits, 4);
    b.store_psb(ptr_psb_u32, data, r1, prod_bits, 4);
    b.store_psb(ptr_psb_u32, data, r2, quot_bits, 4);
    b.inst(OP_BRANCH, &[merge_blk]);

    b.label(merge_blk);
    b.inst(OP_RETURN, &[]);

    b.finish()
}

/// SPIR-V module for `thread_registers` and `register_file`: keeps `live` fp32
/// SSA values simultaneously live across 4 rounds of full reduction and update.
pub(crate) fn registers(live: u32, target: &FormationTarget) -> Vec<u32> {
    assert!(live >= 1);
    let mut b = Builder::new(target.float16, target.rounding_rte_32, target.denorm_preserve_32, false);
    let (ptr_f32_blk, ptr_psb_f32) = b.psb_buffer_type(b.t_f32, 4, false);
    let gid_var = b.builtin_input(b.t_v3u32, BUILTIN_GLOBAL_INVOCATION_ID);

    let entry = b.id();
    b.label(entry);
    let args = b.load_args_addr();
    let data_addr = b.load_buffer_addr(args, 0);
    let data = b.op(OP_CONVERT_U_TO_PTR, ptr_f32_blk, &[data_addr]);

    let gid_vec = b.op(OP_LOAD, b.t_v3u32, &[gid_var]);
    let i = b.op(OP_COMPOSITE_EXTRACT, b.t_u32, &[gid_vec, 0]);
    let mask = b.const_u32(4095);
    let idx0 = b.op(OP_BITWISE_AND, b.t_u32, &[i, mask]);

    let mut vals = Vec::with_capacity(live as usize);
    vals.push(b.load_psb(ptr_psb_f32, b.t_f32, data, idx0, 4));
    for j in 1..live {
        let prev = vals[(j - 1) as usize];
        let c = b.const_f32((j as f32) * 0.001);
        let next = b.glsl_op(GLSL_FMA, b.t_f32, &[prev, prev, c]);
        b.decorate(next, DEC_NO_CONTRACTION, &[]);
        vals.push(next);
    }

    for round in 0..4u32 {
        let mut total = b.const_f32(0.0);
        for j in 0..live {
            let weight = b.const_f32((j + round) as f32);
            total = b.glsl_op(GLSL_FMA, b.t_f32, &[vals[j as usize], weight, total]);
            b.decorate(total, DEC_NO_CONTRACTION, &[]);
        }
        for j in 0..live {
            let bias = b.const_f32(j as f32);
            let updated = b.glsl_op(GLSL_FMA, b.t_f32, &[vals[j as usize], total, bias]);
            b.decorate(updated, DEC_NO_CONTRACTION, &[]);
            vals[j as usize] = updated;
        }
    }

    let mut sum = b.const_f32(0.0);
    for j in 0..live {
        let weight = b.const_f32((j + 1) as f32);
        sum = b.glsl_op(GLSL_FMA, b.t_f32, &[vals[j as usize], weight, sum]);
        b.decorate(sum, DEC_NO_CONTRACTION, &[]);
    }

    let c4096 = b.const_u32(4096);
    let out_idx = b.op(OP_I_ADD, b.t_u32, &[c4096, i]);
    b.store_psb(ptr_psb_f32, data, out_idx, sum, 4);
    b.inst(OP_RETURN, &[]);

    b.finish()
}

/// SPIR-V module for `cooperative_matrix_f16` (`width = 64`) and
/// `wide_accumulators` (`width = 64, 128, 256`): flash-attention body on the
/// f16 16x16x16 cooperative-matrix path holding `width / 16` output fragments
/// live across the key/value loop.
pub(crate) fn coopmat_attention(width: u32, subgroups: u32, target: &FormationTarget) -> Vec<u32> {
    const FLASH_KEYS: u32 = 32;
    const FLASH_SCRATCH_FLOATS: u32 = 512;
    const FLASH_FACTORS: u32 = 256;

    assert!(width >= 16 && width.is_multiple_of(16));
    let frags = (width / 16) as usize;
    let pieces = width / 8;
    assert!(pieces.is_power_of_two());
    let pieces_shift = pieces.trailing_zeros();
    let pieces_mask = pieces - 1;
    let pitch = width + 8;
    let shared_bytes = FLASH_KEYS * pitch * 2 + subgroups * FLASH_SCRATCH_FLOATS * 4;

    let mut b = Builder::new(
        true,
        target.rounding_rte_32,
        target.denorm_preserve_32,
        target.subgroup_uniform_control_flow,
    );
    b.memory_model = MEM_VULKAN;
    b.capability(CAP_VULKAN_MEMORY_MODEL);
    b.capability(CAP_GROUP_NON_UNIFORM);
    b.capability(CAP_GROUP_NON_UNIFORM_VOTE);
    b.capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
    b.capability(CAP_STORAGE_BUFFER_16BIT_ACCESS);
    b.capability(CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR);
    b.capability(CAP_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_KHR);
    b.capability(CAP_COOPERATIVE_MATRIX_KHR);
    b.extension("SPV_KHR_cooperative_matrix");
    b.extension("SPV_KHR_workgroup_memory_explicit_layout");

    // Additional types
    let t_f16 = b.id();
    push_inst(&mut b.types_consts, OP_TYPE_FLOAT, &[t_f16, 16]);
    let t_v4u32 = b.id();
    push_inst(&mut b.types_consts, OP_TYPE_VECTOR, &[t_v4u32, b.t_u32, 4]);

    // Cooperative matrix types (16x16 Subgroup scope)
    let c_scope_sg = b.const_u32(SCOPE_SUBGROUP);
    let c_16 = b.const_u32(16);
    let c_use_a = b.const_u32(COOP_USE_A);
    let c_use_b = b.const_u32(COOP_USE_B);
    let c_use_acc = b.const_u32(COOP_USE_ACC);

    let t_mat_a = b.id();
    push_inst(&mut b.types_consts, OP_TYPE_COOPERATIVE_MATRIX_KHR, &[t_mat_a, t_f16, c_scope_sg, c_16, c_16, c_use_a]);
    let t_mat_b = b.id();
    push_inst(&mut b.types_consts, OP_TYPE_COOPERATIVE_MATRIX_KHR, &[t_mat_b, t_f16, c_scope_sg, c_16, c_16, c_use_b]);
    let t_mat_c = b.id();
    push_inst(&mut b.types_consts, OP_TYPE_COOPERATIVE_MATRIX_KHR, &[t_mat_c, b.t_f32, c_scope_sg, c_16, c_16, c_use_acc]);

    let mat_c_zero = b.const_null(t_mat_c);
    let v4u32_zero = b.const_null(t_v4u32);

    // PhysicalStorageBuffer buffer types
    let (ptr_f16_blk, ptr_psb_f16) = b.psb_buffer_type(t_f16, 2, true);
    let (ptr_v4u32_blk, ptr_psb_v4u32) = b.psb_buffer_type(t_v4u32, 16, true);
    let (ptr_f32_blk, ptr_psb_f32) = b.psb_buffer_type(b.t_f32, 4, false);

    // Aliased explicit-layout Workgroup blocks
    let (sh_f32_var, ptr_wg_f32) = b.workgroup_block(b.t_f32, 4, shared_bytes / 4);
    let (sh_f16_var, ptr_wg_f16) = b.workgroup_block(t_f16, 2, shared_bytes / 2);
    let (sh_v4_var, ptr_wg_v4) = b.workgroup_block(t_v4u32, 16, shared_bytes / 16);

    // Subgroup built-ins
    let sg_id_var = b.builtin_input(b.t_u32, BUILTIN_SUBGROUP_ID);
    let sg_size_var = b.builtin_input(b.t_u32, BUILTIN_SUBGROUP_SIZE);
    let lane_var = b.builtin_input(b.t_u32, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);

    // Common constants
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c3 = b.const_u32(3);
    let c4 = b.const_u32(4);
    let c8 = b.const_u32(8);
    let c15 = b.const_u32(15);
    let c16 = b.const_u32(16);
    let c32 = b.const_u32(32);
    let c_w = b.const_u32(width);
    let c_pitch = b.const_u32(pitch);
    let c_row_major = b.const_u32(COOP_LAYOUT_ROW_MAJOR);
    let c_col_major = b.const_u32(COOP_LAYOUT_COL_MAJOR);
    let c_i32_0 = b.const_i32(0);
    let c_i32_32 = b.const_i32(FLASH_KEYS as i32);
    let c_f32_0 = b.const_f32(0.0);
    let c_f32_1 = b.const_f32(1.0);
    let c_neg_inf = b.const_f32(f32::NEG_INFINITY);
    let c_scale = b.const_f32((std::f64::consts::LOG2_E / f64::from(width).sqrt()) as f32);

    // Helper: emit `flash_stage(plane, first, n)` inline as a structured loop
    let emit_flash_stage = |b: &mut Builder, plane: u32, first: u32, n: u32, sg_offset: u32| {
        let total_items = b.const_u32(FLASH_KEYS * pieces);
        let c_pieces_shift = b.const_u32(pieces_shift);
        let c_pieces_mask = b.const_u32(pieces_mask);
        let c_w64 = b.const_u64(u64::from(width));
        let c_2u64 = b.const_u64(2);

        let pre_blk = b.id();
        let hdr_blk = b.id();
        let body_blk = b.id();
        let in_bounds_blk = b.id();
        let load_blk = b.id();
        let store_blk = b.id();
        let after_ib_blk = b.id();
        let cont_blk = b.id();
        let merge_blk = b.id();

        b.inst(OP_BRANCH, &[pre_blk]);
        b.label(pre_blk);
        b.inst(OP_BRANCH, &[hdr_blk]);

        b.label(hdr_blk);
        let base_phi = b.id();
        let base_next = b.id();
        push_inst(&mut b.body, OP_PHI, &[b.t_u32, base_phi, c0, pre_blk, base_next, cont_blk]);
        let cond = b.op(OP_U_LESS_THAN, b.t_bool, &[base_phi, total_items]);
        b.inst(OP_LOOP_MERGE, &[merge_blk, cont_blk, 0]);
        b.inst(OP_BRANCH_CONDITIONAL, &[cond, body_blk, merge_blk]);

        b.label(body_blk);
        let item = b.op(OP_I_ADD, b.t_u32, &[base_phi, sg_offset]);
        let ib = b.op(OP_U_LESS_THAN, b.t_bool, &[item, total_items]);
        b.inst(OP_SELECTION_MERGE, &[after_ib_blk, 0]);
        b.inst(OP_BRANCH_CONDITIONAL, &[ib, in_bounds_blk, after_ib_blk]);

        b.label(in_bounds_blk);
        let k = b.op(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, &[item, c_pieces_shift]);
        let item_mod = b.op(OP_BITWISE_AND, b.t_u32, &[item, c_pieces_mask]);
        let c_col = b.op(OP_SHIFT_LEFT_LOGICAL, b.t_u32, &[item_mod, c3]);
        let k_i32 = b.op(OP_BITCAST, b.t_i32, &[k]);
        let t = b.op(OP_I_ADD, b.t_i32, &[first, k_i32]);
        let t_lt_n = b.op(OP_S_LESS_THAN, b.t_bool, &[t, n]);
        b.inst(OP_SELECTION_MERGE, &[store_blk, 0]);
        b.inst(OP_BRANCH_CONDITIONAL, &[t_lt_n, load_blk, store_blk]);

        b.label(load_blk);
        let t_u32 = b.op(OP_BITCAST, b.t_u32, &[t]);
        let t_u64 = b.op(OP_U_CONVERT, b.t_u64, &[t_u32]);
        let c_u64 = b.op(OP_U_CONVERT, b.t_u64, &[c_col]);
        let row_off = b.op(OP_I_MUL, b.t_u64, &[t_u64, c_w64]);
        let elem_off = b.op(OP_I_ADD, b.t_u64, &[row_off, c_u64]);
        let byte_off = b.op(OP_I_MUL, b.t_u64, &[elem_off, c_2u64]);
        let addr = b.op(OP_I_ADD, b.t_u64, &[plane, byte_off]);
        let blk = b.op(OP_CONVERT_U_TO_PTR, ptr_v4u32_blk, &[addr]);
        let loaded_bits = b.load_psb(ptr_psb_v4u32, t_v4u32, blk, c0, 16);
        b.inst(OP_BRANCH, &[store_blk]);

        b.label(store_blk);
        let bits = b.op(OP_PHI, t_v4u32, &[v4u32_zero, in_bounds_blk, loaded_bits, load_blk]);
        let kp = b.op(OP_I_MUL, b.t_u32, &[k, c_pitch]);
        let kpc = b.op(OP_I_ADD, b.t_u32, &[kp, c_col]);
        let sh_idx = b.op(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, &[kpc, c3]);
        let sh_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_v4, &[sh_v4_var, c0, sh_idx]);
        b.inst(OP_STORE, &[sh_ptr, bits, MEM_ACCESS_NON_PRIVATE_POINTER]);
        b.inst(OP_BRANCH, &[after_ib_blk]);

        b.label(after_ib_blk);
        b.inst(OP_BRANCH, &[cont_blk]);

        b.label(cont_blk);
        push_inst(&mut b.body, OP_I_ADD, &[b.t_u32, base_next, base_phi, b.wg_x]);
        b.inst(OP_BRANCH, &[hdr_blk]);

        b.label(merge_blk);
    };

    // --- Entry block ---
    let entry = b.id();
    b.label(entry);

    let sg_id = b.op(OP_LOAD, b.t_u32, &[sg_id_var]);
    let sg_size = b.op(OP_LOAD, b.t_u32, &[sg_size_var]);
    let lane = b.op(OP_LOAD, b.t_u32, &[lane_var]);
    let sg_mul = b.op(OP_I_MUL, b.t_u32, &[sg_id, sg_size]);
    let sg_offset = b.op(OP_I_ADD, b.t_u32, &[sg_mul, lane]);

    let lane_mod16 = b.op(OP_BITWISE_AND, b.t_u32, &[lane, c15]);
    let lane_div16 = b.op(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, &[lane, c4]);
    let lane_row32 = b.op(OP_I_MUL, b.t_u32, &[lane_mod16, c32]);
    let lane_half16 = b.op(OP_I_MUL, b.t_u32, &[lane_div16, c16]);
    let lane_score_off = b.op(OP_I_ADD, b.t_u32, &[lane_row32, lane_half16]);

    let lane_row16 = b.op(OP_I_MUL, b.t_u32, &[lane_mod16, c16]);
    let lane_half8 = b.op(OP_I_MUL, b.t_u32, &[lane_div16, c8]);
    let lane_factor_off = b.op(OP_I_ADD, b.t_u32, &[lane_row16, lane_half8]);

    // Load launch arguments
    let args = b.load_args_addr();
    let q_base = b.load_buffer_addr(args, 0);
    let k_addr = b.load_buffer_addr(args, 1);
    let v_addr = b.load_buffer_addr(args, 2);
    let out_base = b.load_buffer_addr(args, 3);
    let n_u64 = b.load_push_word(args, 4, 0);
    let n_u32 = b.op(OP_U_CONVERT, b.t_u32, &[n_u64]);
    let n = b.op(OP_BITCAST, b.t_i32, &[n_u32]);

    let sg_id_u64 = b.op(OP_U_CONVERT, b.t_u64, &[sg_id]);
    let c_q_stride = b.const_u64(16 * u64::from(width) * 2);
    let q_off = b.op(OP_I_MUL, b.t_u64, &[sg_id_u64, c_q_stride]);
    let q_addr = b.op(OP_I_ADD, b.t_u64, &[q_base, q_off]);
    let q_blk = b.op(OP_CONVERT_U_TO_PTR, ptr_f16_blk, &[q_addr]);

    let c_out_stride = b.const_u64(16 * u64::from(width) * 4);
    let out_off = b.op(OP_I_MUL, b.t_u64, &[sg_id_u64, c_out_stride]);
    let out_addr = b.op(OP_I_ADD, b.t_u64, &[out_base, out_off]);
    let out_blk = b.op(OP_CONVERT_U_TO_PTR, ptr_f32_blk, &[out_addr]);

    let c_scratch_base = b.const_u32((FLASH_KEYS * pitch) / 2);
    let c_scratch_stride = b.const_u32(FLASH_SCRATCH_FLOATS);
    let sg_scratch = b.op(OP_I_MUL, b.t_u32, &[sg_id, c_scratch_stride]);
    let scratch = b.op(OP_I_ADD, b.t_u32, &[c_scratch_base, sg_scratch]);
    let p_half = b.op(OP_SHIFT_LEFT_LOGICAL, b.t_u32, &[scratch, c1]);
    let c_factors = b.const_u32(FLASH_FACTORS);
    let scratch_factors = b.op(OP_I_ADD, b.t_u32, &[scratch, c_factors]);

    // --- Main K/V tile loop: for (int first = 0; first < n; first += 32) ---
    let loop_hdr = b.id();
    let loop_body = b.id();
    let loop_cont = b.id();
    let loop_merge = b.id();

    b.inst(OP_BRANCH, &[loop_hdr]);
    b.label(loop_hdr);

    let first_phi = b.id();
    let first_next = b.id();
    let sm_max_phi = b.id();
    let sm_max_next = b.id();
    let sm_den_phi = b.id();
    let sm_den_next = b.id();
    let o_phis: Vec<u32> = (0..frags).map(|_| b.id()).collect();
    let o_nexts: Vec<u32> = (0..frags).map(|_| b.id()).collect();

    push_inst(&mut b.body, OP_PHI, &[b.t_i32, first_phi, c_i32_0, entry, first_next, loop_cont]);
    push_inst(&mut b.body, OP_PHI, &[b.t_f32, sm_max_phi, c_neg_inf, entry, sm_max_next, loop_cont]);
    push_inst(&mut b.body, OP_PHI, &[b.t_f32, sm_den_phi, c_f32_0, entry, sm_den_next, loop_cont]);
    for d in 0..frags {
        push_inst(&mut b.body, OP_PHI, &[t_mat_c, o_phis[d], mat_c_zero, entry, o_nexts[d], loop_cont]);
    }

    let more = b.op(OP_S_LESS_THAN, b.t_bool, &[first_phi, n]);
    b.inst(OP_LOOP_MERGE, &[loop_merge, loop_cont, 0]);
    b.inst(OP_BRANCH_CONDITIONAL, &[more, loop_body, loop_merge]);

    b.label(loop_body);

    // Stage K tile
    b.workgroup_barrier();
    emit_flash_stage(&mut b, k_addr, first_phi, n, sg_offset);
    b.workgroup_barrier();

    // Score tiles: S = Q * K^T (two 16x16 accumulators)
    let mut s0 = mat_c_zero;
    let mut s1 = mat_c_zero;
    for d in (0..width).step_by(16) {
        let c_d = b.const_u32(d);
        let q_ptr = b.op(OP_ACCESS_CHAIN, ptr_psb_f16, &[q_blk, c0, c_d]);
        let frag_a = b.op(
            OP_COOPERATIVE_MATRIX_LOAD_KHR,
            t_mat_a,
            &[q_ptr, c_row_major, c_w, MEM_ACCESS_ALIGNED, 2],
        );

        let k0_idx = b.const_u32(d);
        let k0_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f16, &[sh_f16_var, c0, k0_idx]);
        let frag_b0 = b.op(
            OP_COOPERATIVE_MATRIX_LOAD_KHR,
            t_mat_b,
            &[k0_ptr, c_col_major, c_pitch, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        s0 = b.op(OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, t_mat_c, &[frag_a, frag_b0, s0]);

        let k1_idx = b.const_u32(16 * pitch + d);
        let k1_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f16, &[sh_f16_var, c0, k1_idx]);
        let frag_b1 = b.op(
            OP_COOPERATIVE_MATRIX_LOAD_KHR,
            t_mat_b,
            &[k1_ptr, c_col_major, c_pitch, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        s1 = b.op(OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, t_mat_c, &[frag_a, frag_b1, s1]);
    }

    // Publish scores to scratch
    b.subgroup_barrier();
    let sc0_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f32, &[sh_f32_var, c0, scratch]);
    b.inst(
        OP_COOPERATIVE_MATRIX_STORE_KHR,
        &[sc0_ptr, s0, c_row_major, c32, MEM_ACCESS_NON_PRIVATE_POINTER],
    );
    let scratch_16 = b.op(OP_I_ADD, b.t_u32, &[scratch, c16]);
    let sc1_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f32, &[sh_f32_var, c0, scratch_16]);
    b.inst(
        OP_COOPERATIVE_MATRIX_STORE_KHR,
        &[sc1_ptr, s1, c_row_major, c32, MEM_ACCESS_NON_PRIVATE_POINTER],
    );
    b.subgroup_memory_barrier_shared();
    b.subgroup_barrier();

    // Load 16 scaled scores per lane, masking t >= n to -inf
    let scratch_lane = b.op(OP_I_ADD, b.t_u32, &[scratch, lane_score_off]);
    let mut scores = [0u32; 16];
    for j in 0..16u32 {
        let c_j = b.const_u32(j);
        let t_off = b.op(OP_I_ADD, b.t_u32, &[lane_half16, c_j]);
        let t_off_i32 = b.op(OP_BITCAST, b.t_i32, &[t_off]);
        let t = b.op(OP_I_ADD, b.t_i32, &[first_phi, t_off_i32]);
        let valid = b.op(OP_S_LESS_THAN, b.t_bool, &[t, n]);
        let idx = b.op(OP_I_ADD, b.t_u32, &[scratch_lane, c_j]);
        let ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f32, &[sh_f32_var, c0, idx]);
        let raw = b.op(OP_LOAD, b.t_f32, &[ptr, MEM_ACCESS_NON_PRIVATE_POINTER]);
        let scaled = b.fp_op(OP_F_MUL, b.t_f32, &[raw, c_scale]);
        scores[j as usize] = b.op(OP_SELECT, b.t_f32, &[valid, scaled, c_neg_inf]);
    }

    // Online softmax
    let mut tile_max = scores[0];
    for &s in &scores[1..] {
        tile_max = b.glsl_op(GLSL_FMAX, b.t_f32, &[tile_max, s]);
    }
    let peer_max = b.op(OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, b.t_f32, &[c_scope_sg, tile_max, c16]);
    let tile_max = b.glsl_op(GLSL_FMAX, b.t_f32, &[tile_max, peer_max]);
    let next_max = b.glsl_op(GLSL_FMAX, b.t_f32, &[sm_max_phi, tile_max]);
    let seen = b.op(OP_F_ORD_GREATER_THAN, b.t_bool, &[next_max, c_neg_inf]);
    let max_diff = b.fp_op(OP_F_SUB, b.t_f32, &[sm_max_phi, next_max]);
    let exp_diff = b.glsl_op(GLSL_EXP2, b.t_f32, &[max_diff]);
    let alpha = b.op(OP_SELECT, b.t_f32, &[seen, exp_diff, c_f32_1]);

    let mut sum = c_f32_0;
    let mut probs = [0u32; 16];
    for j in 0..16usize {
        let diff = b.fp_op(OP_F_SUB, b.t_f32, &[scores[j], next_max]);
        let exp_s = b.glsl_op(GLSL_EXP2, b.t_f32, &[diff]);
        let p = b.op(OP_SELECT, b.t_f32, &[seen, exp_s, c_f32_0]);
        probs[j] = p;
        sum = b.fp_op(OP_F_ADD, b.t_f32, &[sum, p]);
    }
    let scaled_den = b.fp_op(OP_F_MUL, b.t_f32, &[sm_den_phi, alpha]);
    let next_den = b.fp_op(OP_F_ADD, b.t_f32, &[scaled_den, sum]);

    // Publish probabilities as f16 into shared_f16[p_half + ...]
    b.subgroup_barrier();
    let p_lane = b.op(OP_I_ADD, b.t_u32, &[p_half, lane_score_off]);
    for j in 0..16u32 {
        let c_j = b.const_u32(j);
        let idx = b.op(OP_I_ADD, b.t_u32, &[p_lane, c_j]);
        let ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f16, &[sh_f16_var, c0, idx]);
        let p_h = b.op(OP_F_CONVERT, t_f16, &[probs[j as usize]]);
        b.inst(OP_STORE, &[ptr, p_h, MEM_ACCESS_NON_PRIVATE_POINTER]);
    }
    b.subgroup_memory_barrier_shared();
    b.subgroup_barrier();

    // Rescale accumulators if !subgroupAll(alpha == 1.0).
    // Barriers stay outside the conditional branch so NVIDIA R570 does not
    // miscompile subgroup-uniform early exits around subgroupBarrier().
    let pre_rescale_blk = b.id();
    let store_factors_blk = b.id();
    let after_store_blk = b.id();
    let do_rescale_blk = b.id();
    let after_rescale_blk = b.id();
    b.inst(OP_BRANCH, &[pre_rescale_blk]);
    b.label(pre_rescale_blk);

    let alpha_eq_1 = b.op(OP_F_ORD_EQUAL, b.t_bool, &[alpha, c_f32_1]);
    let all_one = b.op(OP_GROUP_NON_UNIFORM_ALL, b.t_bool, &[c_scope_sg, alpha_eq_1]);
    b.inst(OP_SELECTION_MERGE, &[after_store_blk, 0]);
    b.inst(OP_BRANCH_CONDITIONAL, &[all_one, after_store_blk, store_factors_blk]);

    b.label(store_factors_blk);
    let fac_lane = b.op(OP_I_ADD, b.t_u32, &[scratch_factors, lane_factor_off]);
    for i in 0..8u32 {
        let c_i = b.const_u32(i);
        let idx = b.op(OP_I_ADD, b.t_u32, &[fac_lane, c_i]);
        let ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f32, &[sh_f32_var, c0, idx]);
        b.inst(OP_STORE, &[ptr, alpha, MEM_ACCESS_NON_PRIVATE_POINTER]);
    }
    b.inst(OP_BRANCH, &[after_store_blk]);

    b.label(after_store_blk);
    b.subgroup_memory_barrier_shared();
    b.subgroup_barrier();
    b.inst(OP_SELECTION_MERGE, &[after_rescale_blk, 0]);
    b.inst(OP_BRANCH_CONDITIONAL, &[all_one, after_rescale_blk, do_rescale_blk]);

    b.label(do_rescale_blk);
    let fac_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f32, &[sh_f32_var, c0, scratch_factors]);
    let factors = b.op(
        OP_COOPERATIVE_MATRIX_LOAD_KHR,
        t_mat_c,
        &[fac_ptr, c_row_major, c16, MEM_ACCESS_NON_PRIVATE_POINTER],
    );
    let mut o_scaled = Vec::with_capacity(frags);
    for d in 0..frags {
        o_scaled.push(b.fp_op(OP_F_MUL, t_mat_c, &[o_phis[d], factors]));
    }
    b.inst(OP_BRANCH, &[after_rescale_blk]);

    b.label(after_rescale_blk);
    let mut o_cur = Vec::with_capacity(frags);
    for d in 0..frags {
        o_cur.push(b.op(OP_PHI, t_mat_c, &[o_phis[d], after_store_blk, o_scaled[d], do_rescale_blk]));
    }
    b.subgroup_barrier();

    // Stage V tile
    b.workgroup_barrier();
    emit_flash_stage(&mut b, v_addr, first_phi, n, sg_offset);
    b.workgroup_barrier();

    // Accumulate O += P * V
    let p0_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f16, &[sh_f16_var, c0, p_half]);
    let p0 = b.op(
        OP_COOPERATIVE_MATRIX_LOAD_KHR,
        t_mat_a,
        &[p0_ptr, c_row_major, c32, MEM_ACCESS_NON_PRIVATE_POINTER],
    );
    let p_half_16 = b.op(OP_I_ADD, b.t_u32, &[p_half, c16]);
    let p1_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f16, &[sh_f16_var, c0, p_half_16]);
    let p1 = b.op(
        OP_COOPERATIVE_MATRIX_LOAD_KHR,
        t_mat_a,
        &[p1_ptr, c_row_major, c32, MEM_ACCESS_NON_PRIVATE_POINTER],
    );

    let mut o_accum = Vec::with_capacity(frags);
    for d in 0..frags {
        let v0_idx = b.const_u32(16 * (d as u32));
        let v0_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f16, &[sh_f16_var, c0, v0_idx]);
        let v0 = b.op(
            OP_COOPERATIVE_MATRIX_LOAD_KHR,
            t_mat_b,
            &[v0_ptr, c_row_major, c_pitch, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        let acc0 = b.op(OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, t_mat_c, &[p0, v0, o_cur[d]]);

        let v1_idx = b.const_u32(16 * pitch + 16 * (d as u32));
        let v1_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f16, &[sh_f16_var, c0, v1_idx]);
        let v1 = b.op(
            OP_COOPERATIVE_MATRIX_LOAD_KHR,
            t_mat_b,
            &[v1_ptr, c_row_major, c_pitch, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        let acc1 = b.op(OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, t_mat_c, &[p1, v1, acc0]);
        o_accum.push(acc1);
    }

    // Loop continue block: advance tile cursor and tie loop-carried phis.
    b.inst(OP_BRANCH, &[loop_cont]);
    b.label(loop_cont);
    push_inst(&mut b.body, OP_I_ADD, &[b.t_i32, first_next, first_phi, c_i32_32]);
    push_inst(&mut b.body, OP_COPY_OBJECT, &[b.t_f32, sm_max_next, next_max]);
    push_inst(&mut b.body, OP_COPY_OBJECT, &[b.t_f32, sm_den_next, next_den]);
    for d in 0..frags {
        push_inst(&mut b.body, OP_COPY_OBJECT, &[t_mat_c, o_nexts[d], o_accum[d]]);
    }
    b.inst(OP_BRANCH, &[loop_hdr]);

    // --- Epilogue: normalize by denominator and store output rows ---
    b.label(loop_merge);
    let peer_den = b.op(OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, b.t_f32, &[c_scope_sg, sm_den_phi, c16]);
    let denominator = b.fp_op(OP_F_ADD, b.t_f32, &[sm_den_phi, peer_den]);
    b.workgroup_barrier();

    let lane8 = b.op(OP_SHIFT_LEFT_LOGICAL, b.t_u32, &[lane, c3]);
    let scratch_store_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f32, &[sh_f32_var, c0, scratch]);
    for d in 0..frags {
        b.subgroup_barrier();
        b.inst(
            OP_COOPERATIVE_MATRIX_STORE_KHR,
            &[scratch_store_ptr, o_phis[d], c_row_major, c16, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        b.subgroup_memory_barrier_shared();
        b.subgroup_barrier();

        let col_base = b.const_u32(16 * (d as u32));
        for m in 0..8u32 {
            let c_m = b.const_u32(m);
            let elem = b.op(OP_I_ADD, b.t_u32, &[lane8, c_m]);
            let sh_idx = b.op(OP_I_ADD, b.t_u32, &[scratch, elem]);
            let sh_ptr = b.op(OP_ACCESS_CHAIN, ptr_wg_f32, &[sh_f32_var, c0, sh_idx]);
            let value = b.op(OP_LOAD, b.t_f32, &[sh_ptr, MEM_ACCESS_NON_PRIVATE_POINTER]);

            let r = b.op(OP_SHIFT_RIGHT_LOGICAL, b.t_u32, &[elem, c4]);
            let r_mod16 = b.op(OP_BITWISE_AND, b.t_u32, &[r, c15]);
            let col_in_frag = b.op(OP_BITWISE_AND, b.t_u32, &[elem, c15]);
            let col = b.op(OP_I_ADD, b.t_u32, &[col_base, col_in_frag]);

            let row_den = b.op(OP_GROUP_NON_UNIFORM_SHUFFLE, b.t_f32, &[c_scope_sg, denominator, r_mod16]);
            let out_val = b.fp_op(OP_F_DIV, b.t_f32, &[value, row_den]);

            let row_off = b.op(OP_I_MUL, b.t_u32, &[r, c_w]);
            let out_idx = b.op(OP_I_ADD, b.t_u32, &[row_off, col]);
            b.store_psb(ptr_psb_f32, out_blk, out_idx, out_val, 4);
        }
    }

    b.inst(OP_RETURN, &[]);
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formation;

    fn target(float16: bool, rte32: bool, denorm32: bool, sucf: bool) -> FormationTarget {
        FormationTarget {
            subgroup_lanes: 32,
            float16,
            matrix: false,
            matrix_hardware: false,
            wide_accumulators: false,
            mixed_dot: false,
            f32_atomic_add: false,
            shared_int64_atomics: false,
            rounding_rte_32: rte32,
            denorm_preserve_32: denorm32,
            subgroup_uniform_control_flow: sucf,
            maximal_reconvergence: false,
            merge_maximal_reconvergence_returns: false,
            inline_calls: false,
        }
    }

    fn validate_with_external_spirv_val(words: &[u32]) {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let Ok(mut child) = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2", "--scalar-block-layout", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        else {
            return;
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        child.stdin.take().expect("stdin").write_all(&bytes).expect("write spirv");
        let output = child.wait_with_output().expect("wait spirv-val");
        assert!(
            output.status.success(),
            "spirv-val failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn spirv_instructions(words: &[u32]) -> Vec<&[u32]> {
        assert!(words.len() >= 5 && words[0] == SPIRV_MAGIC, "valid SPIR-V header");
        let mut out = Vec::new();
        let mut pos = 5;
        while pos < words.len() {
            let count = (words[pos] >> 16) as usize;
            assert!(count > 0 && pos + count <= words.len(), "valid SPIR-V instruction length");
            out.push(&words[pos..pos + count]);
            pos += count;
        }
        out
    }

    fn has_execution_mode(words: &[u32], mode: u32, extra: Option<u32>) -> bool {
        spirv_instructions(words).into_iter().any(|inst| {
            (inst[0] & 0xffff) == OP_EXECUTION_MODE
                && inst.get(2) == Some(&mode)
                && extra.is_none_or(|arg| inst.get(3) == Some(&arg))
        })
    }

    fn has_subgroup_ops(words: &[u32]) -> bool {
        spirv_instructions(words).into_iter().any(|inst| {
            let op = inst[0] & 0xffff;
            (333..=365).contains(&op)
        })
    }

    #[test]
    fn probe_rte_32_division_spirv_validates() {
        const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
        const MODE_ROUNDING_RTE: u32 = 4462;
        for (float16, denorm32) in [(false, false), (true, false), (true, true)] {
            let t = target(float16, false, denorm32, false);
            let words = rte_32_division(&t);
            formation::validate(&words).expect("rte_32_division SPIR-V validates");
            validate_with_external_spirv_val(&words);
            assert!(has_execution_mode(&words, MODE_SIGNED_ZERO_INF_NAN_PRESERVE, Some(32)));
            assert!(has_execution_mode(&words, MODE_ROUNDING_RTE, Some(32)));
            if float16 {
                assert!(has_execution_mode(&words, MODE_SIGNED_ZERO_INF_NAN_PRESERVE, Some(16)));
                assert!(has_execution_mode(&words, MODE_ROUNDING_RTE, Some(16)));
            }
            assert!(!has_subgroup_ops(&words));
        }
    }

    #[test]
    fn probe_registers_spirv_validates() {
        const MODE_SIGNED_ZERO_INF_NAN_PRESERVE: u32 = 4461;
        const MODE_ROUNDING_RTE: u32 = 4462;
        for live in [320, 640] {
            for (float16, rte32, denorm32) in [(false, true, false), (true, true, true), (true, false, false)] {
                let t = target(float16, rte32, denorm32, false);
                let words = registers(live, &t);
                formation::validate(&words).expect("registers SPIR-V validates");
                validate_with_external_spirv_val(&words);
                assert!(has_execution_mode(&words, MODE_SIGNED_ZERO_INF_NAN_PRESERVE, Some(32)));
                assert_eq!(has_execution_mode(&words, MODE_ROUNDING_RTE, Some(32)), rte32);
                assert!(!has_subgroup_ops(&words));
                let fma_count = spirv_instructions(&words)
                    .into_iter()
                    .filter(|inst| (inst[0] & 0xffff) == OP_EXT_INST && inst.get(4) == Some(&GLSL_FMA))
                    .count();
                let expected_fmas = (live - 1) + 4 * (2 * live) + live;
                assert_eq!(fma_count, expected_fmas as usize);
            }
        }
    }

    #[test]
    fn probe_coopmat_attention_spirv_validates() {
        const MODE_ROUNDING_RTE: u32 = 4462;
        const MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR: u32 = 4421;
        for width in [64, 128, 256] {
            for (rte32, denorm32, sucf) in [(true, true, true), (false, false, false)] {
                let t = target(true, rte32, denorm32, sucf);
                let words = coopmat_attention(width, 2, &t);
                formation::validate(&words).expect("coopmat_attention SPIR-V validates");
                validate_with_external_spirv_val(&words);
                assert_eq!(has_execution_mode(&words, MODE_ROUNDING_RTE, Some(32)), rte32);
                assert_eq!(has_execution_mode(&words, MODE_SUBGROUP_UNIFORM_CONTROL_FLOW_KHR, None), sucf);
                assert!(has_subgroup_ops(&words));
            }
        }
    }
}
