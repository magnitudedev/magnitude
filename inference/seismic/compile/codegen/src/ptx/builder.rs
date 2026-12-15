use super::*;

impl SimtBuilder for PtxEmitter<'_> {
    type U16 = PtxU16;
    type U32 = PtxU32;
    type S32 = PtxS32;
    type U64 = PtxU64;
    type F32 = PtxF32;
    type F16x2 = PtxF16x2;
    type BF16x2 = PtxBF16x2;
    type Pred = PtxPred;
    type MmaAcc = PtxMmaAcc;
    type MmaFrag = PtxMmaFrag;

    // ---- Kernel Metadata & ABI ----

    fn set_kernel_meta(&self, meta: KernelMeta) {
        self.state.borrow_mut().meta = Some(meta);
    }

    fn supports_pdl(&self) -> bool {
        PtxInstReq::PDL_SM90.is_supported_on(self.state.borrow().target)
    }

    fn begin_pdl_prologue(&self) -> Result<(), String> {
        PtxEmitter::begin_pdl_prologue(self)
    }

    fn pdl_wait(&self) -> Result<(), String> {
        PtxEmitter::pdl_wait(self)
    }

    fn pdl_launch_dependents(&self) -> Result<(), String> {
        PtxEmitter::pdl_launch_dependents(self)
    }

    fn supports_rounded_f32(&self, op: seismic_lang::reference_math::RoundedF32) -> bool {
        use seismic_lang::reference_math::RoundedF32::*;
        // This emitter uses explicit add/mul/div/sqrt/fma.rn.f32 with no
        // .ftz on every supported SM. Subtraction flips a sign bit then adds.
        // Neither rcp.approx nor rsqrt.approx qualifies.
        match op {
            Add | Sub | Mul | Div | Sqrt | Fma => true,
        }
    }

    fn set_exact_math(&self, exact: bool) {
        self.state.borrow_mut().exact_math = exact;
    }

    fn set_buffer_coherence(&self, buf_ordinal: usize, coherence: StorageCoherence) {
        self.emit_set_buffer_coherence(buf_ordinal, coherence)
    }

    fn mark_ptr_system_coherent(&self, ptr: Self::U64) {
        self.emit_mark_ptr_system_coherent(ptr)
    }

    fn is_base_system_coherent(&self, ptr: Self::U64) -> bool {
        self.state.borrow().is_system_coherent_base(ptr)
    }

    fn block_threads(&self) -> Option<u32> {
        self.state.borrow().meta.map(|m| m.block_threads)
    }

    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        self.emit_load_buf_base(ordinal)
    }

    fn load_param_u32(&self, word_idx: usize) -> Self::U32 {
        self.emit_load_param_u32(word_idx)
    }

    fn load_param_u64(&self, word_idx: usize) -> Self::U64 {
        self.emit_load_param_u64(word_idx)
    }

    fn load_param_f32(&self, word_idx: usize) -> Self::F32 {
        self.emit_load_param_f32(word_idx)
    }

    fn const_u32(&self, v: u32) -> Self::U32 {
        self.emit_const_u32(v)
    }

    fn const_s32(&self, v: i32) -> Self::S32 {
        self.emit_const_s32(v)
    }

    fn const_u64(&self, v: u64) -> Self::U64 {
        self.emit_const_u64(v)
    }

    fn const_f32(&self, v: f32) -> Self::F32 {
        self.emit_const_f32(v)
    }

    fn const_pred(&self, v: bool) -> Self::Pred {
        self.emit_const_pred(v)
    }

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        self.emit_alloc_f32(init)
    }

    fn assign_f32(&self, dst: Self::F32, val: Self::F32) {
        self.emit_assign_f32(dst, val)
    }

    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        self.emit_alloc_f16x2(init)
    }

    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2) {
        self.emit_assign_f16x2(dst, val)
    }

    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        self.emit_alloc_u32(init)
    }

    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        self.emit_assign_u32(dst, val)
    }

    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        self.emit_alloc_u64(init)
    }

    fn assign_u64(&self, dst: Self::U64, val: Self::U64) {
        self.emit_assign_u64(dst, val)
    }

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_add_u32(a, b)
    }

    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_sub_u32(a, b)
    }

    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_mul_u32(a, b)
    }

    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.emit_shl_u32(a, shift)
    }

    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.emit_shr_u32(a, shift)
    }

    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.emit_shr_i32(a, shift)
    }

    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_and_u32(a, b)
    }

    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_or_u32(a, b)
    }

    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_xor_u32(a, b)
    }

    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        self.emit_not_u32(a)
    }

    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_div_u32(a, b)
    }

    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_rem_u32(a, b)
    }

    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        self.emit_rem_u64_u32(lhs, rhs)
    }

    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.emit_sub_u64(a, b)
    }

    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.emit_mul_u64(a, b)
    }

    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        self.emit_shr_u64(a, shift)
    }

    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.emit_div_u64(a, b)
    }

    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.emit_rem_u64(a, b)
    }

    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        self.emit_mul_wide_u32(a, b)
    }

    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32 {
        self.emit_lop3_u32(a, b, c, imm_lut)
    }

    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32 {
        self.emit_prmt_u32(a, b, selector)
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.emit_add_f32(a, b)
    }

    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.emit_mul_f32(a, b)
    }

    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        self.emit_fma_f32(a, b, c)
    }

    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_min_u32(a, b)
    }

    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_max_u32(a, b)
    }

    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_min_i32(a, b)
    }

    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.emit_max_i32(a, b)
    }

    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.emit_max_f32(a, b)
    }

    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        self.emit_exp2_f32(a)
    }

    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        self.emit_exp_f32(a)
    }

    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        self.emit_log_f32(a)
    }

    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        self.emit_cos_f32(a)
    }

    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        self.emit_sin_f32(a)
    }

    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        self.emit_rsqrt_f32(a)
    }

    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        self.emit_sqrt_f32(a)
    }

    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.emit_div_f32(a, b)
    }

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        self.emit_cvt_u32_to_u64(v)
    }

    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        self.emit_cvt_u64_to_u32(v)
    }

    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        self.emit_cvt_f16_to_f32(bits)
    }

    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16 {
        self.emit_cvt_f32_to_f16(v)
    }

    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        self.emit_cvt_bf16_to_f32(bits)
    }

    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        self.emit_cvt_f32_to_bf16(v)
    }

    fn pack_f32x2_to_f16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        self.emit_pack_f32x2_to_f16x2_u32(lo, hi)
    }

    fn pack_f32x2_to_bf16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        self.emit_pack_f32x2_to_bf16x2_u32(lo, hi)
    }

    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        self.emit_cvt_s32_to_f32(v)
    }

    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        self.emit_cvt_f32_to_s32_rz(v)
    }

    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        self.emit_bitcast_u32_to_f32(v)
    }

    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        self.emit_bitcast_f32_to_u32(v)
    }

    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        self.emit_bitcast_s32_to_u32(v)
    }

    fn supports_native_f16x2(&self) -> bool {
        self.emit_supports_native_f16x2()
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        self.emit_bitcast_u32_to_f16x2(v)
    }

    fn bitcast_f16x2_to_u32(&self, v: Self::F16x2) -> Option<Self::U32> {
        self.emit_bitcast_f16x2_to_u32(v)
    }

    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        self.emit_bitcast_u32_to_bf16x2(v)
    }

    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        self.emit_fma_f16x2(a, b, c)
    }

    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        self.emit_fma_bf16x2(a, b, c)
    }

    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32 {
        self.emit_f16x2_sum_to_f32(v)
    }

    fn unpack_f16x2_to_f32(&self, v: Self::U32) -> [Self::F32; 2] {
        self.emit_unpack_f16x2_to_f32(v)
    }

    fn cmp_f32_ieee(&self, op: SimtCmp, a: Self::F32, b: Self::F32) -> Option<Self::Pred> {
        self.emit_cmp_f32_ieee(op, a, b)
    }

    fn cvt_f32_to_u32_rz_sat(&self, v: Self::F32) -> Option<Self::U32> {
        self.emit_cvt_f32_to_u32_rz_sat(v)
    }

    fn cvt_f32_to_s32_rz_sat(&self, v: Self::F32) -> Option<Self::U32> {
        self.emit_cvt_f32_to_s32_rz_sat(v)
    }

    fn cvt_e2m1x2_f16x2(&self, packed_u32: Self::U32, pair_idx: u8) -> Result<Self::F16x2, String> {
        self.emit_cvt_e2m1x2_f16x2(packed_u32, pair_idx)
    }

    fn decode_e2m1_f32(&self, raw_nibble: Self::U32) -> Option<Self::F32> {
        self.emit_decode_e2m1_f32(raw_nibble)
    }

    fn decode_e2m1x2_f16x2_lut(&self, packed_u32: Self::U32, pair_idx: u8) -> Option<Self::F16x2> {
        self.emit_decode_e2m1x2_f16x2_lut(packed_u32, pair_idx)
    }

    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        self.emit_cmp_u32(op, a, b)
    }

    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        self.emit_cmp_u64(op, a, b)
    }

    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        self.emit_and_pred(a, b)
    }

    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        self.emit_selp_u32(t, f, p)
    }

    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        self.emit_selp_f32(t, f, p)
    }

    fn exit_unless(&self, valid: Self::Pred) -> Result<(), String> {
        self.emit_exit_unless(valid)
    }

    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        self.emit_if_else(pred, then_fn, else_fn)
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
        self.emit_for_loop_u32(init, limit, step, unroll, body)
    }

    fn while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        self.emit_while_loop(cond, body)
    }

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        self.emit_add_base_u64(base, byte_delta)
    }

    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        streaming: bool,
    ) -> [Self::U32; 4] {
        self.emit_ld_global_v4_u32(window, streaming)
    }

    fn ld_global_v4_u32_with_mode(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 4] {
        self.emit_ld_global_v4_u32_with_mode(window, mode)
    }

    fn ld_global_v2_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 2] {
        self.emit_ld_global_v2_u32_with_mode(base, byte_offset, mode)
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        self.emit_ld_global_u8(base, byte_offset)
    }

    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.emit_st_global_u8(base, byte_offset, val)
    }

    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16 {
        self.emit_ld_global_u16(base, byte_offset)
    }

    fn ld_global_u16_zext(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        self.emit_ld_global_u16_zext(base, byte_offset)
    }

    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16) {
        self.emit_st_global_u16(base, byte_offset, val)
    }

    fn ld_global_u32(&self, base: Self::U64, byte_offset: Self::U32, streaming: bool) -> Self::U32 {
        self.emit_ld_global_u32(base, byte_offset, streaming)
    }

    fn ld_global_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        mode: seismic_schedule::AccessMode,
    ) -> Self::U32 {
        self.emit_ld_global_u32_with_mode(base, byte_offset, mode)
    }

    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.emit_st_global_u32(base, byte_offset, val)
    }

    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32 {
        self.emit_ld_global_f32(base, byte_offset)
    }

    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32) {
        self.emit_st_global_f32(base, byte_offset, val)
    }

    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32 {
        self.emit_shared_alloc(name, align, bytes)
    }

    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        self.emit_ld_shared_u16(smem_offset)
    }

    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String> {
        self.emit_st_shared_u16(smem_offset, val)
    }

    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        self.emit_ld_shared_u32(smem_offset)
    }

    fn supports_native_ld_shared_u32x4(&self) -> bool {
        self.emit_supports_native_ld_shared_u32x4()
    }

    fn ld_shared_u32x4_native(&self, smem_offset: Self::U32) -> Result<[Self::U32; 4], String> {
        self.emit_ld_shared_u32x4_native(smem_offset)
    }

    fn ld_shared_u32x4(&self, smem_offset: Self::U32) -> [Self::U32; 4] {
        self.emit_ld_shared_u32x4(smem_offset)
    }

    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        self.emit_st_shared_u32(smem_offset, val)
    }

    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        self.emit_ld_shared_f32(smem_offset)
    }

    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32) {
        self.emit_st_shared_f32(smem_offset, val)
    }

    fn cp_async_g2s_16b(
        &self,
        smem_offset: Self::U32,
        window: Window16B<Self::U64, Self::U32>,
        pred: Self::Pred,
    ) -> Result<(), String> {
        self.emit_cp_async_g2s_16b(smem_offset, window, pred)
    }

    fn cp_async_commit(&self) -> Result<(), String> {
        self.emit_cp_async_commit()
    }

    fn cp_async_wait_group(&self, max_pending: u32) -> Result<(), String> {
        self.emit_cp_async_wait_group(max_pending)
    }

    fn supports_tma_warp_spec(&self) -> bool {
        self.emit_supports_tma_warp_spec()
    }

    fn load_tma_desc(&self, ordinal: usize) -> Result<Self::U64, String> {
        self.emit_load_tma_desc(ordinal)
    }

    fn elect_one_sync(&self) -> Result<Self::Pred, String> {
        self.emit_elect_one_sync()
    }

    fn set_max_nreg_dec(&self, regs: u32) -> Result<(), String> {
        self.emit_set_max_nreg_dec(regs)
    }

    fn set_max_nreg_inc(&self, regs: u32) -> Result<(), String> {
        self.emit_set_max_nreg_inc(regs)
    }

    fn fence_proxy_async_shared_cta(&self) -> Result<(), String> {
        self.emit_fence_proxy_async_shared_cta()
    }

    fn mbarrier_init(&self, smem_mbar: Self::U32, arrive_count: u32) -> Result<(), String> {
        self.emit_mbarrier_init(smem_mbar, arrive_count)
    }

    fn mbarrier_arrive_expect_tx(
        &self,
        smem_mbar: Self::U32,
        tx_bytes: u32,
        pred: Self::Pred,
    ) -> Result<(), String> {
        self.emit_mbarrier_arrive_expect_tx(smem_mbar, tx_bytes, pred)
    }

    fn mbarrier_arrive(&self, smem_mbar: Self::U32, pred: Self::Pred) -> Result<(), String> {
        self.emit_mbarrier_arrive(smem_mbar, pred)
    }

    fn mbarrier_wait_parity(&self, smem_mbar: Self::U32, phase: Self::U32) -> Result<(), String> {
        self.emit_mbarrier_wait_parity(smem_mbar, phase)
    }

    fn cp_async_bulk_tensor_2d(
        &self,
        smem_dst: Self::U32,
        tma_desc: Self::U64,
        coord0: Self::U32,
        coord1: Self::U32,
        smem_mbar: Self::U32,
        pred: Self::Pred,
    ) -> Result<(), String> {
        self.emit_cp_async_bulk_tensor_2d(smem_dst, tma_desc, coord0, coord1, smem_mbar, pred)
    }

    fn load_acquire_u32(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U32, String> {
        self.emit_load_acquire_u32(scope, base, byte_offset)
    }

    fn ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: Self::U32,
    ) -> Result<Self::U32, String> {
        self.emit_ld_const_u32_table(name, values, idx)
    }

    fn load_acquire_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
    ) -> Result<Self::U64, String> {
        self.emit_load_acquire_u64(scope, base, byte_offset)
    }

    fn store_release_u64(
        &self,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U64,
    ) -> Result<(), String> {
        self.emit_store_release_u64(scope, base, byte_offset, val)
    }

    fn atomic_rmw_u32(
        &self,
        op: AtomicRmw,
        scope: MemScope,
        base: Self::U64,
        byte_offset: Self::U32,
        val: Self::U32,
        cmp: Option<Self::U32>,
    ) -> Result<Self::U32, String> {
        self.emit_atomic_rmw_u32(op, scope, base, byte_offset, val, cmp)
    }

    fn barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        _order: MemOrder,
        domain: MemDomain,
    ) {
        self.emit_barrier_explicit(exec, mem, _order, domain)
    }

    fn subgroup_size(&self) -> u32 {
        32
    }

    fn tid_x(&self) -> Self::U32 {
        self.emit_tid_x()
    }

    fn subgroup_id(&self) -> Self::U32 {
        self.emit_subgroup_id()
    }

    fn subgroup_lane_id(&self) -> Self::U32 {
        self.emit_subgroup_lane_id()
    }

    fn ctaid_x(&self) -> Self::U32 {
        self.emit_ctaid_x()
    }

    fn ctaid_y(&self) -> Self::U32 {
        self.emit_ctaid_y()
    }

    fn ctaid_z(&self) -> Self::U32 {
        self.emit_ctaid_z()
    }

    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32 {
        let mask = self.state.borrow().active_warp_mask();
        self.shfl_bfly_f32_masked(val, offset, mask)
    }

    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32 {
        self.emit_shfl_bfly_f32_masked(val, offset, member_mask)
    }

    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32 {
        self.emit_shfl_idx_f32(val, src_lane)
    }

    fn ldmatrix_x4(&self, smem_offset: Self::U32, trans: bool) -> Result<[Self::U32; 4], String> {
        self.emit_ldmatrix_x4(smem_offset, trans)
    }

    // ---- Hardware Dot & Opaque MMA ----

    fn supports_signed_dp4a(&self) -> bool {
        PtxInstReq::DP4A.is_supported_on(self.target())
    }

    fn dp4a_s32(&self, a: Self::U32, b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::DP4A, "dp4a")?;
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
            ValueKey::new(RegClass::S32, acc.0),
        ]);
        let dst = s.fresh_s32(u);
        s.emit(&format!("dp4a.s32.s32 {dst}, {a}, {b}, {acc};"));
        Ok(dst)
    }

    fn mma_pack_fragment(
        &self,
        role: MmaFragRole,
        elem_dtype: MatrixElem,
        words: &[Self::U32],
    ) -> Result<Self::MmaFrag, String> {
        self.mma_pack_fragment_elem(role, elem_dtype, words)
    }

    fn mma_load_tile(
        &self,
        spec: &MatrixAtomSpec,
        role: MmaFragRole,
        operand: &MmaOperand<Self>,
    ) -> Result<Option<Self::MmaFrag>, String> {
        self.mma_load_tile_atom(spec, role, operand)
    }

    fn mma_zero(&self, spec: &MatrixAtomSpec) -> Result<Self::MmaAcc, String> {
        self.mma_zero_atom(spec)
    }

    fn mma_step(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String> {
        self.mma_step_atom(spec, a, b, acc, scales)
    }

    fn supports_warpgroup_mma(&self) -> bool {
        self.supports_wgmma()
    }

    fn warpgroup_mma_fence(&self) -> Result<(), String> {
        self.wgmma_fence()
    }

    fn warpgroup_mma_commit_group(&self) -> Result<(), String> {
        self.wgmma_commit_group()
    }

    fn warpgroup_mma_wait_group(&self, pending: u8) -> Result<(), String> {
        self.wgmma_wait_group(pending)
    }

    fn mma_step_warpgroup(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        swizzle_a_bytes: u32,
        swizzle_b_bytes: u32,
    ) -> Result<Self::MmaAcc, String> {
        self.mma_step_warpgroup_atom(spec, a, b, acc, swizzle_a_bytes, swizzle_b_bytes)
    }

    fn mma_scale_rows(
        &self,
        spec: &MatrixAtomSpec,
        acc: Self::MmaAcc,
        scale_row0: Self::F32,
        scale_row1: Self::F32,
    ) -> Result<Self::MmaAcc, String> {
        self.mma_scale_rows_atom(spec, acc, scale_row0, scale_row1)
    }

    fn mma_fold_s32_to_f32(
        &self,
        s32_spec: &MatrixAtomSpec,
        f32_spec: &MatrixAtomSpec,
        acc_s32: &mut Self::MmaAcc,
        acc_f32: &mut Self::MmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        self.mma_fold_s32_to_f32_atom(s32_spec, f32_spec, acc_s32, acc_f32, scales)
    }

    fn mma_store_shared(
        &self,
        spec: &MatrixAtomSpec,
        acc: &Self::MmaAcc,
        smem_offset: Self::U32,
        row_stride_bytes: Self::U32,
    ) -> Result<(), String> {
        self.mma_store_shared_atom(spec, acc, smem_offset, row_stride_bytes)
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
        self.mma_store_global_masked_atom(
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
