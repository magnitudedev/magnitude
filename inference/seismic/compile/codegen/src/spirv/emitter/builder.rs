//! The SimtBuilder interface. Instruction selection lives with each operation family.

use super::*;

impl SimtBuilder for SpirvEmitter<'_> {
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

    fn set_kernel_meta(&self, meta: KernelMeta) {
        self.state.borrow_mut().meta = Some(meta);
    }

    fn emit_word_recipe(
        &self,
        recipe: &Arc<ReferenceRecipe>,
        inputs: &[Self::U32],
    ) -> Result<Self::U32, String> {
        self.lower_word_recipe(recipe, inputs)
    }

    fn set_exact_math(&self, exact: bool) {
        self.state.borrow_mut().exact_math = exact;
    }

    fn set_buffer_coherence(&self, buf_ordinal: usize, coherence: StorageCoherence) {
        self.lower_set_buffer_coherence(buf_ordinal, coherence)
    }

    fn mark_ptr_system_coherent(&self, ptr: Self::U64) {
        self.lower_mark_ptr_system_coherent(ptr)
    }

    fn is_base_system_coherent(&self, ptr: Self::U64) -> bool {
        self.state.borrow().is_system_coherent_base(ptr)
    }

    fn block_threads(&self) -> Option<u32> {
        self.state.borrow().meta.map(|m| m.block_threads)
    }

    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        self.lower_load_buf_base(ordinal)
    }

    fn load_param_u32(&self, word_idx: usize) -> Self::U32 {
        self.lower_load_param_u32(word_idx)
    }

    fn load_param_u64(&self, word_idx: usize) -> Self::U64 {
        self.lower_load_param_u64(word_idx)
    }

    fn load_param_f32(&self, word_idx: usize) -> Self::F32 {
        self.lower_load_param_f32(word_idx)
    }

    fn const_u32(&self, v: u32) -> Self::U32 {
        self.lower_const_u32(v)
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

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        self.lower_alloc_f32(init)
    }

    fn assign_f32(&self, dst: Self::F32, val: Self::F32) {
        self.lower_assign_f32(dst, val)
    }

    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        self.lower_alloc_f16x2(init)
    }

    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2) {
        self.lower_assign_f16x2(dst, val)
    }

    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        self.lower_alloc_u32(init)
    }

    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        self.lower_assign_u32(dst, val)
    }

    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        self.lower_alloc_u64(init)
    }

    fn assign_u64(&self, dst: Self::U64, val: Self::U64) {
        self.lower_assign_u64(dst, val)
    }

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_add_u32(a, b)
    }

    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_sub_u32(a, b)
    }

    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_mul_u32(a, b)
    }

    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.lower_shl_u32(a, shift)
    }

    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.lower_shr_u32(a, shift)
    }

    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.lower_shr_i32(a, shift)
    }

    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_and_u32(a, b)
    }

    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_or_u32(a, b)
    }

    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_xor_u32(a, b)
    }

    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        self.lower_not_u32(a)
    }

    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_div_u32(a, b)
    }

    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_rem_u32(a, b)
    }

    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        self.lower_rem_u64_u32(lhs, rhs)
    }

    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.lower_sub_u64(a, b)
    }

    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.lower_mul_u64(a, b)
    }

    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        self.lower_shr_u64(a, shift)
    }

    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.lower_div_u64(a, b)
    }

    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.lower_rem_u64(a, b)
    }

    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        self.lower_mul_wide_u32(a, b)
    }

    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32 {
        self.lower_lop3_u32(a, b, c, imm_lut)
    }

    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32 {
        self.lower_prmt_u32(a, b, selector)
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.lower_add_f32(a, b)
    }

    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.lower_mul_f32(a, b)
    }

    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        self.lower_fma_f32(a, b, c)
    }

    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_min_u32(a, b)
    }

    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_max_u32(a, b)
    }

    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_min_i32(a, b)
    }

    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.lower_max_i32(a, b)
    }

    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.lower_max_f32(a, b)
    }

    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        self.lower_exp2_f32(a)
    }

    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        self.lower_exp_f32(a)
    }

    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        self.lower_log_f32(a)
    }

    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        self.lower_cos_f32(a)
    }

    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        self.lower_sin_f32(a)
    }

    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        self.lower_rsqrt_f32(a)
    }

    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        self.lower_sqrt_f32(a)
    }

    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.lower_div_f32(a, b)
    }

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        self.lower_cvt_u32_to_u64(v)
    }

    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        self.lower_cvt_u64_to_u32(v)
    }

    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        self.lower_cvt_f16_to_f32(bits)
    }

    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16 {
        self.lower_cvt_f32_to_f16(v)
    }

    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        self.lower_cvt_bf16_to_f32(bits)
    }

    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        self.lower_cvt_f32_to_bf16(v)
    }

    fn pack_f32x2_to_f16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        self.lower_pack_f32x2_to_f16x2_u32(lo, hi)
    }

    fn pack_f32x2_to_bf16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        self.lower_pack_f32x2_to_bf16x2_u32(lo, hi)
    }

    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        self.lower_cvt_s32_to_f32(v)
    }

    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        self.lower_cvt_f32_to_s32_rz(v)
    }

    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        self.lower_bitcast_u32_to_f32(v)
    }

    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        self.lower_bitcast_f32_to_u32(v)
    }

    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        self.lower_bitcast_s32_to_u32(v)
    }

    fn supports_native_f16x2(&self) -> bool {
        self.lower_supports_native_f16x2()
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        self.lower_bitcast_u32_to_f16x2(v)
    }

    fn bitcast_f16x2_to_u32(&self, v: Self::F16x2) -> Option<Self::U32> {
        self.lower_bitcast_f16x2_to_u32(v)
    }

    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        self.lower_bitcast_u32_to_bf16x2(v)
    }

    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        self.lower_fma_f16x2(a, b, c)
    }

    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        self.lower_fma_bf16x2(a, b, c)
    }

    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32 {
        self.lower_f16x2_sum_to_f32(v)
    }

    fn unpack_f16x2_to_f32(&self, v: Self::U32) -> [Self::F32; 2] {
        self.lower_unpack_f16x2_to_f32(v)
    }

    fn cvt_e2m1x2_f16x2(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Result<Self::F16x2, String> {
        Err("cvt_e2m1x2_f16x2 (NVFP4 E2M1) is SM120-only and unsupported on Vulkan SPIR-V".to_string())
    }

    fn cmp_u32(&self, op_cmp: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        self.lower_cmp_u32(op_cmp, a, b)
    }

    fn cmp_u64(&self, op_cmp: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        self.lower_cmp_u64(op_cmp, a, b)
    }

    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        self.lower_and_pred(a, b)
    }

    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        self.lower_selp_u32(t, f, p)
    }

    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        self.lower_selp_f32(t, f, p)
    }

    fn exit_unless(&self, valid: Self::Pred) -> Result<(), String> {
        self.lower_exit_unless(valid)
    }

    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        self.lower_if_else(pred, then_fn, else_fn)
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
        self.lower_for_loop_u32(init, limit, step, unroll, body)
    }

    fn while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        self.lower_while_loop(cond, body)
    }

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        self.lower_add_base_u64(base, byte_delta)
    }

    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        streaming: bool,
    ) -> [Self::U32; 4] {
        self.lower_ld_global_v4_u32(window, streaming)
    }

    fn ld_global_v4_u32_with_mode(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 4] {
        self.lower_ld_global_v4_u32_with_mode(window, mode)
    }

    fn ld_global_v2_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 2] {
        self.lower_ld_global_v2_u32_with_mode(base, byte_offset, mode)
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        self.lower_ld_global_u8(base, byte_offset)
    }

    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.lower_st_global_u8(base, byte_offset, val)
    }

    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16 {
        self.lower_ld_global_u16(base, byte_offset)
    }

    fn ld_global_u16_zext(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        self.lower_ld_global_u16_zext(base, byte_offset)
    }

    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16) {
        self.lower_st_global_u16(base, byte_offset, val)
    }

    fn ld_global_u32(&self, base: Self::U64, byte_offset: Self::U32, streaming: bool) -> Self::U32 {
        self.lower_ld_global_u32(base, byte_offset, streaming)
    }

    fn ld_global_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> Self::U32 {
        self.lower_ld_global_u32_with_mode(base, byte_offset, mode)
    }

    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.lower_st_global_u32(base, byte_offset, val)
    }

    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32 {
        self.lower_ld_global_f32(base, byte_offset)
    }

    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32) {
        self.lower_st_global_f32(base, byte_offset, val)
    }

    fn shared_alloc(&self, _name: &str, align: u32, bytes: u32) -> Self::U32 {
        self.lower_shared_alloc(_name, align, bytes)
    }

    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        self.lower_ld_shared_u16(smem_offset)
    }

    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String> {
        self.lower_st_shared_u16(smem_offset, val)
    }

    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        self.lower_ld_shared_u32(smem_offset)
    }

    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        self.lower_st_shared_u32(smem_offset, val)
    }

    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        self.lower_ld_shared_f32(smem_offset)
    }

    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32) {
        self.lower_st_shared_f32(smem_offset, val)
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

    fn load_acquire_u32(
        &self,
        mem_scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U32, String> {
        self.lower_load_acquire_u32(mem_scope, base, byte_offset)
    }

    fn ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: Self::U32,
    ) -> Result<Self::U32, String> {
        self.lower_ld_const_u32_table(name, values, idx)
    }

    fn load_acquire_u64(
        &self,
        mem_scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U64, String> {
        self.lower_load_acquire_u64(mem_scope, base, byte_offset)
    }

    fn store_release_u64(
        &self,
        mem_scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U64,
    ) -> Result<(), String> {
        self.lower_store_release_u64(mem_scope, base, byte_offset, val)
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
        self.lower_atomic_rmw_u32(rmw, mem_scope, base, byte_offset, val, cmp)
    }

    fn barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        order: MemOrder,
        domain: MemDomain,
    ) {
        self.lower_barrier_explicit(exec, mem, order, domain)
    }

    fn subgroup_size(&self) -> u32 {
        self.state.borrow().subgroup_width()
    }

    fn tid_x(&self) -> Self::U32 {
        self.lower_tid_x()
    }

    fn subgroup_id(&self) -> Self::U32 {
        self.lower_subgroup_id()
    }

    fn subgroup_lane_id(&self) -> Self::U32 {
        self.lower_subgroup_lane_id()
    }

    fn ctaid_x(&self) -> Self::U32 {
        self.lower_ctaid_x()
    }

    fn ctaid_y(&self) -> Self::U32 {
        self.lower_ctaid_y()
    }

    fn ctaid_z(&self) -> Self::U32 {
        self.lower_ctaid_z()
    }

    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32 {
        self.lower_shfl_bfly_f32(val, offset)
    }

    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32 {
        self.lower_shfl_bfly_f32_masked(val, offset, member_mask)
    }

    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32 {
        self.lower_shfl_idx_f32(val, src_lane)
    }

    fn ldmatrix_x4(
        &self,
        _smem_offset: Self::U32,
        _trans: bool,
    ) -> Result<[Self::U32; 4], String> {
        self.lower_ldmatrix_x4(_smem_offset, _trans)
    }

    fn supports_signed_dp4a(&self) -> bool {
        self.lower_supports_signed_dp4a()
    }

    fn dp4a_s32(&self, a: Self::U32, b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> {
        self.sdot_4x8_packed(a, b, acc)
    }

    fn mma_load_tile(
        &self,
        spec: &MatrixAtomSpec,
        role: MmaFragRole,
        operand: &MmaOperand<Self>,
    ) -> Result<Option<Self::MmaFrag>, String> {
        self.coop_mat_load_tile(spec, role, operand)
    }

    fn mma_zero(&self, spec: &MatrixAtomSpec) -> Result<Self::MmaAcc, String> {
        self.coop_mat_zero(spec)
    }

    fn mma_step(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String> {
        self.coop_mat_step(spec, a, b, acc, scales)
    }

    fn mma_fold_s32_to_f32(
        &self,
        s32_spec: &MatrixAtomSpec,
        f32_spec: &MatrixAtomSpec,
        acc_s32: &mut Self::MmaAcc,
        acc_f32: &mut Self::MmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        self.coop_mat_fold_s32_to_f32(
            s32_spec,
            f32_spec,
            acc_s32,
            acc_f32,
            scales,
        )
    }

    fn mma_store_shared(
        &self,
        spec: &MatrixAtomSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String> {
        self.coop_mat_store_shared(spec, acc, smem_offset, row_stride_bytes)
    }

    fn bind_mma_subgroup_stage(
        &self,
        smem_base: Self::U32,
        total_bytes: u32,
    ) -> Result<(), String> {
        if total_bytes == 0 {
            return Err("SPIR-V bind_mma_subgroup_stage requires total_bytes > 0".to_string());
        }
        self.state.borrow_mut().coopmat_sg_stage = Some((smem_base, total_bytes));
        Ok(())
    }

    fn mma_store_global_masked(
        &self,
        spec: &MatrixAtomSpec,
        acc: &Self::MmaAcc,
        dst_base: Self::U64,
        dst_byte_offset: Self::U32,
        row_stride_bytes: Self::U64,
        valid_m: Self::U32,
        valid_n: Self::U32,
    ) -> Result<(), String> {
        self.coop_mat_store_global_masked(
            spec,
            acc,
            dst_base,
            dst_byte_offset,
            row_stride_bytes,
            valid_m,
            valid_n,
        )
    }
}
