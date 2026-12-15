//! Typed SIMT interface. Borrow state only for the duration of a leaf operation.

use super::*;

impl SimtBuilder for MslEmitter<'_> {
    type U16 = MslU16;
    type U32 = MslU32;
    type S32 = MslS32;
    type U64 = MslU64;
    type F32 = MslF32;
    type F16x2 = MslF16x2;
    type BF16x2 = MslBF16x2;
    type Pred = MslPred;
    type MmaAcc = MslMmaAcc;
    type MmaFrag = MslMmaFrag;

    // ---- Kernel Metadata & ABI ----
    fn set_kernel_meta(&self, meta: KernelMeta) {
        self.state.borrow_mut().meta = Some(meta);
    }

    fn emit_word_recipe(
        &self,
        recipe: &Arc<ReferenceRecipe>,
        inputs: &[Self::U32],
    ) -> Result<Self::U32, String> {
        self.word_recipe(recipe, inputs)
    }

    fn set_exact_math(&self, exact: bool) {
        self.state.borrow_mut().exact_math = exact;
    }

    fn set_buffer_coherence(&self, buf_ordinal: usize, coherence: StorageCoherence) {
        self.state
            .borrow_mut()
            .promote_buf_coherence(buf_ordinal, coherence);
    }

    fn mark_ptr_system_coherent(&self, ptr: Self::U64) {
        self.state.borrow_mut().mark_ptr_system_coherent(ptr)
    }

    fn is_base_system_coherent(&self, ptr: Self::U64) -> bool {
        self.state.borrow().base_coherence(ptr).is_system_coherent()
    }

    fn block_threads(&self) -> Option<u32> {
        self.state.borrow().meta.map(|m| m.block_threads)
    }

    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        self.state.borrow().load_buf_base(ordinal)
    }

    fn load_param_u32(&self, word_idx: usize) -> Self::U32 {
        self.state.borrow_mut().load_param_u32(word_idx)
    }

    fn load_param_u64(&self, word_idx: usize) -> Self::U64 {
        self.state.borrow_mut().load_param_u64(word_idx)
    }

    fn load_param_f32(&self, word_idx: usize) -> Self::F32 {
        self.state.borrow_mut().load_param_f32(word_idx)
    }

    fn const_u32(&self, v: u32) -> Self::U32 {
        self.state.borrow_mut().const_u32(v)
    }

    fn const_s32(&self, v: i32) -> Self::S32 {
        self.state.borrow_mut().const_s32(v)
    }

    fn const_u64(&self, v: u64) -> Self::U64 {
        self.state.borrow_mut().const_u64(v)
    }

    fn const_f32(&self, v: f32) -> Self::F32 {
        self.state.borrow_mut().const_f32(v)
    }

    fn const_pred(&self, v: bool) -> Self::Pred {
        self.state.borrow_mut().const_pred(v)
    }

    // ---- Mutable Loop-Carried Cells ----

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        self.state.borrow_mut().alloc_f32(init)
    }

    fn assign_f32(&self, dst: Self::F32, val: Self::F32) {
        self.state.borrow_mut().assign_f32(dst, val)
    }

    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        self.state.borrow_mut().alloc_f16x2(init)
    }

    fn assign_f16x2(&self, dst: Self::F16x2, val: Self::F16x2) {
        self.state.borrow_mut().assign_f16x2(dst, val)
    }

    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        self.state.borrow_mut().alloc_u32(init)
    }

    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        self.state.borrow_mut().assign_u32(dst, val)
    }

    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        self.state.borrow_mut().alloc_u64(init)
    }

    fn assign_u64(&self, dst: Self::U64, val: Self::U64) {
        self.state.borrow_mut().assign_u64(dst, val)
    }

    // ---- Scalar & Bitwise ALU ----

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().add_u32(a, b)
    }

    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().sub_u32(a, b)
    }

    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().mul_u32(a, b)
    }

    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.state.borrow_mut().shl_u32(a, shift)
    }

    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.state.borrow_mut().shr_u32(a, shift)
    }

    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.state.borrow_mut().shr_i32(a, shift)
    }

    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().and_u32(a, b)
    }

    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().or_u32(a, b)
    }

    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().xor_u32(a, b)
    }

    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        self.state.borrow_mut().not_u32(a)
    }

    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().div_u32(a, b)
    }

    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().rem_u32(a, b)
    }

    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        self.state.borrow_mut().rem_u64_u32(lhs, rhs)
    }

    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.state.borrow_mut().sub_u64(a, b)
    }

    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.state.borrow_mut().mul_u64(a, b)
    }

    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        self.state.borrow_mut().shr_u64(a, shift)
    }

    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.state.borrow_mut().div_u64(a, b)
    }

    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        self.state.borrow_mut().rem_u64(a, b)
    }

    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        self.state.borrow_mut().mul_wide_u32(a, b)
    }

    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, imm_lut: u8) -> Self::U32 {
        self.state.borrow_mut().lop3_u32(a, b, c, imm_lut)
    }

    fn prmt_u32(&self, a: Self::U32, b: Self::U32, selector: u32) -> Self::U32 {
        self.state.borrow_mut().prmt_u32(a, b, selector)
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.state.borrow_mut().add_f32(a, b)
    }

    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.state.borrow_mut().mul_f32(a, b)
    }

    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        self.state.borrow_mut().fma_f32(a, b, c)
    }

    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().min_u32(a, b)
    }

    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().max_u32(a, b)
    }

    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().min_i32(a, b)
    }

    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().max_i32(a, b)
    }

    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.state.borrow_mut().max_f32(a, b)
    }

    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        self.state.borrow_mut().exp2_f32(a)
    }

    fn exp_f32(&self, a: Self::F32) -> Self::F32 {
        self.state.borrow_mut().exp_f32(a)
    }

    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        self.state.borrow_mut().log_f32(a)
    }

    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        self.state.borrow_mut().cos_f32(a)
    }

    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        self.state.borrow_mut().sin_f32(a)
    }

    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        self.state.borrow_mut().rsqrt_f32(a)
    }

    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        self.state.borrow_mut().sqrt_f32(a)
    }

    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        self.state.borrow_mut().div_f32(a, b)
    }

    // ---- Packed Half-Precision, Conversions & Narrow Unpack ----

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        self.state.borrow_mut().cvt_u32_to_u64(v)
    }

    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        self.state.borrow_mut().cvt_u64_to_u32(v)
    }

    fn cvt_f16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        self.state.borrow_mut().cvt_f16_to_f32(bits)
    }

    fn cvt_f32_to_f16(&self, v: Self::F32) -> Self::U16 {
        self.state.borrow_mut().cvt_f32_to_f16(v)
    }

    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        self.state.borrow_mut().cvt_bf16_to_f32(bits)
    }

    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        self.state.borrow_mut().cvt_f32_to_bf16(v)
    }

    fn pack_f32x2_to_f16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        self.state.borrow_mut().pack_f32x2_to_f16x2_u32(lo, hi)
    }

    fn pack_f32x2_to_bf16x2_u32(&self, lo: Self::F32, hi: Self::F32) -> Result<Self::U32, String> {
        self.state.borrow_mut().pack_f32x2_to_bf16x2_u32(lo, hi)
    }

    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        self.state.borrow_mut().cvt_s32_to_f32(v)
    }

    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        self.state.borrow_mut().cvt_f32_to_s32_rz(v)
    }

    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        self.state.borrow_mut().bitcast_u32_to_f32(v)
    }

    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        self.state.borrow_mut().bitcast_f32_to_u32(v)
    }

    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        self.state.borrow_mut().bitcast_s32_to_u32(v)
    }

    fn supports_native_f16x2(&self) -> bool {
        true
    }

    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        self.state.borrow_mut().bitcast_u32_to_f16x2(v)
    }

    fn bitcast_f16x2_to_u32(&self, v: Self::F16x2) -> Option<Self::U32> {
        self.state.borrow_mut().bitcast_f16x2_to_u32(v)
    }

    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        self.state.borrow_mut().bitcast_u32_to_bf16x2(v)
    }

    fn fma_f16x2(&self, a: Self::F16x2, b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        self.state.borrow_mut().fma_f16x2(a, b, c)
    }

    fn fma_bf16x2(&self, a: Self::BF16x2, b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        self.state.borrow_mut().fma_bf16x2(a, b, c)
    }

    fn f16x2_sum_to_f32(&self, v: Self::F16x2) -> Self::F32 {
        self.state.borrow_mut().f16x2_sum_to_f32(v)
    }

    fn unpack_f16x2_to_f32(&self, v: Self::U32) -> [Self::F32; 2] {
        self.state.borrow_mut().unpack_f16x2_to_f32(v)
    }

    fn cvt_e2m1x2_f16x2(
        &self,
        _packed_u32: Self::U32,
        _pair_idx: u8,
    ) -> Result<Self::F16x2, String> {
        Err(format!(
            "cvt_e2m1x2_f16x2 (Blackwell native E2M1 unpack) is unsupported on Metal ({}); use SWAR or LUT decode",
            self.state.borrow().version.version_str()
        ))
    }

    fn decode_e2m1_f32(&self, raw_nibble: Self::U32) -> Option<Self::F32> {
        self.state.borrow_mut().decode_e2m1_f32(raw_nibble)
    }

    fn decode_e2m1x2_f16x2_lut(&self, packed_u32: Self::U32, pair_idx: u8) -> Option<Self::F16x2> {
        self.emit_decode_e2m1x2_f16x2_lut(packed_u32, pair_idx)
    }

    // ---- Predicates & Structured Control Flow ----

    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        self.state.borrow_mut().cmp_u32(op, a, b)
    }

    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        self.state.borrow_mut().cmp_u64(op, a, b)
    }

    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        self.state.borrow_mut().and_pred(a, b)
    }

    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        self.state.borrow_mut().selp_u32(t, f, p)
    }

    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        self.state.borrow_mut().selp_f32(t, f, p)
    }

    fn exit_unless(&self, valid: Self::Pred) -> Result<(), String> {
        self.state.borrow_mut().exit_unless(valid)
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

    // ---- Hoisted-Base Global & 32-Bit Shared Memory ----

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        self.state.borrow_mut().add_base_u64(base, byte_delta)
    }

    fn ld_global_v4_u32(
        &self,
        window: Window16B<Self::U64, Self::U32>,
        _streaming: bool,
    ) -> [Self::U32; 4] {
        self.state
            .borrow_mut()
            .load_global_vector(window.base(), window.byte_offset())
    }

    fn ld_global_v2_u32_with_mode(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        _mode: seismic_schedule::AccessMode,
    ) -> [Self::U32; 2] {
        self.state
            .borrow_mut()
            .load_global_vector(base, byte_offset)
    }

    fn ld_global_u8(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        self.state.borrow_mut().ld_global_u8(base, byte_offset)
    }

    fn st_global_u8(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.state.borrow_mut().st_global_u8(base, byte_offset, val)
    }

    fn ld_global_u16(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U16 {
        self.state.borrow_mut().ld_global_u16(base, byte_offset)
    }

    fn ld_global_u16_zext(&self, base: Self::U64, byte_offset: Self::U32) -> Self::U32 {
        self.state
            .borrow_mut()
            .ld_global_u16_zext(base, byte_offset)
    }

    fn st_global_u16(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U16) {
        self.state
            .borrow_mut()
            .st_global_u16(base, byte_offset, val)
    }

    fn ld_global_u32(
        &self,
        base: Self::U64,
        byte_offset: Self::U32,
        _streaming: bool,
    ) -> Self::U32 {
        self.state
            .borrow_mut()
            .ld_global_u32(base, byte_offset, _streaming)
    }

    fn st_global_u32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::U32) {
        self.state
            .borrow_mut()
            .st_global_u32(base, byte_offset, val)
    }

    fn ld_global_f32(&self, base: Self::U64, byte_offset: Self::U32) -> Self::F32 {
        self.state.borrow_mut().ld_global_f32(base, byte_offset)
    }

    fn st_global_f32(&self, base: Self::U64, byte_offset: Self::U32, val: Self::F32) {
        self.state
            .borrow_mut()
            .st_global_f32(base, byte_offset, val)
    }

    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32 {
        self.state.borrow_mut().shared_alloc(name, align, bytes)
    }

    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        self.state.borrow_mut().ld_shared_u16(smem_offset)
    }

    fn st_shared_u16(&self, smem_offset: Self::U32, val: Self::U16) -> Result<(), String> {
        self.state.borrow_mut().st_shared_u16(smem_offset, val)
    }

    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        self.state.borrow_mut().ld_shared_u32(smem_offset)
    }

    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        self.state.borrow_mut().st_shared_u32(smem_offset, val)
    }

    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        self.state.borrow_mut().ld_shared_f32(smem_offset)
    }

    fn st_shared_f32(&self, smem_offset: Self::U32, val: Self::F32) {
        self.state.borrow_mut().st_shared_f32(smem_offset, val)
    }

    fn cp_async_g2s_16b(
        &self,
        _smem_offset: Self::U32,
        _window: Window16B<Self::U64, Self::U32>,
        _pred: Self::Pred,
    ) -> Result<(), String> {
        Err(format!(
            "cp_async_g2s_16b is CUDA-only; Metal ({}) forbids undocumented async copy intrinsics",
            self.state.borrow().version.version_str()
        ))
    }

    fn cp_async_commit(&self) -> Result<(), String> {
        Err(format!(
            "cp_async_commit is CUDA-only; unsupported on Metal ({})",
            self.state.borrow().version.version_str()
        ))
    }

    fn cp_async_wait_group(&self, _max_pending: u32) -> Result<(), String> {
        Err(format!(
            "cp_async_wait_group is CUDA-only; unsupported on Metal ({})",
            self.state.borrow().version.version_str()
        ))
    }

    // ---- Atomics, Protocol & Subgroup ----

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
        self.state
            .borrow_mut()
            .ld_const_u32_table(name, values, idx)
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
        self.state
            .borrow_mut()
            .barrier_explicit(exec, mem, _order, domain)
    }

    fn subgroup_size(&self) -> u32 {
        32
    }

    fn tid_x(&self) -> Self::U32 {
        self.state.borrow_mut().tid_x()
    }

    fn subgroup_id(&self) -> Self::U32 {
        self.state.borrow_mut().subgroup_id()
    }

    fn subgroup_lane_id(&self) -> Self::U32 {
        self.state.borrow_mut().subgroup_lane_id()
    }

    fn ctaid_x(&self) -> Self::U32 {
        self.state.borrow_mut().ctaid_x()
    }

    fn ctaid_y(&self) -> Self::U32 {
        self.state.borrow_mut().ctaid_y()
    }

    fn ctaid_z(&self) -> Self::U32 {
        self.state.borrow_mut().ctaid_z()
    }

    fn shfl_bfly_f32(&self, val: Self::F32, offset: u32) -> Self::F32 {
        let block_threads = self.state.borrow().meta.map(|m| m.block_threads);
        let active_lanes = block_threads.filter(|&bt| bt > 0 && bt < 32).unwrap_or(32);
        let full_mask = if active_lanes >= 32 {
            0xffff_ffffu32
        } else {
            (1u32 << active_lanes) - 1
        };
        self.shfl_bfly_f32_masked(val, offset, full_mask)
    }

    fn shfl_bfly_f32_masked(&self, val: Self::F32, offset: u32, member_mask: u32) -> Self::F32 {
        self.state
            .borrow_mut()
            .shfl_bfly_f32_masked(val, offset, member_mask)
    }

    fn shfl_idx_f32(&self, val: Self::F32, src_lane: Self::U32) -> Self::F32 {
        self.state.borrow_mut().shfl_idx_f32(val, src_lane)
    }

    fn ldmatrix_x4(&self, _smem_offset: Self::U32, _trans: bool) -> Result<[Self::U32; 4], String> {
        Err(format!(
            "ldmatrix_x4 is PTX warp-only and unsupported on Metal ({}); pass MmaOperand::SmemTile or MmaOperand::DeviceTensorTile directly to mma_step",
            self.state.borrow().version.version_str()
        ))
    }

    // ---- Hardware Dot & Opaque MMA ----

    fn dp4a_s32(&self, _a: Self::U32, _b: Self::U32, _acc: Self::S32) -> Result<Self::S32, String> {
        Err(format!(
            "dp4a_s32 is unsupported on Metal ({})",
            self.state.borrow().version.version_str()
        ))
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

    fn mma_map_elements_f32<F>(
        &self,
        spec: &MatrixAtomSpec,
        acc: Self::MmaAcc,
        f: F,
    ) -> Result<Self::MmaAcc, String>
    where
        F: FnMut(&Self, Self::U32, Self::U32, Self::F32) -> Result<Self::F32, String>,
    {
        self.mma_map_elements_f32_atom(spec, acc, f)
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

    fn bind_mma_subgroup_stage(
        &self,
        smem_base: Self::U32,
        total_bytes: u32,
    ) -> Result<(), String> {
        if total_bytes == 0 {
            return Err("Metal bind_mma_subgroup_stage requires total_bytes > 0".to_string());
        }
        self.state.borrow_mut().mma_epilogue_stage = Some((smem_base, total_bytes));
        Ok(())
    }

    fn mma_register_cast(&self, spec: &MatrixAtomSpec) -> Option<crate::MatrixRegisterCast<Self>> {
        if self.version() == MslVersion::Metal4_0 && spec.layout == MatrixLayoutTransparency::OpaqueCooperative {
            Some(Self::mma_store_as)
        } else {
            None
        }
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
