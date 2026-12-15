use std::cell::RefCell;

use seismic_codegen::cpu::{CpuIsa, CpuSimdEmitter};
use seismic_codegen::msl::{MslEmitter, MslVersion};
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_codegen::{
    AsyncCopySourceMask, AtomicRmw, BoundedSlotIndex, DirectLaunchAbi, DomainInduction, ExecScope,
    FragmentRole, KernelMeta, MemDomain, MemOrder, MemScope, MmaOperand, MmaScaleOperand,
    PlannedSmemArena, PlannedSmemEmitter, SimtBuilder, SimtCmp, SlotLifecycleState, SlotOffset,
    Window16B, Window16BProof,
};
use seismic_operand::{
    MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleSupport,
};
use seismic_schedule::scratch::{
    DerivedFence, DerivedFenceScope, LaunchLocalSmemLayout, LocalTempAllocation, ParticipantKind,
};

#[derive(Default)]
struct RecordingState {
    smem_cursor: u32,
    shared_allocs: Vec<(String, u32, u32)>,
    barriers: Vec<(ExecScope, MemScope, MemDomain)>,
    scalar_smem_loads: Vec<u32>,
    native_v4_smem_loads: Vec<u32>,
    smem_stores: Vec<(u32, u32)>,
    min_u32_calls: usize,
    cp_async_issues: Vec<(u32, bool)>,
    cp_async_commits: usize,
    cp_async_waits: Vec<u32>,
}

struct RecordingBuilder {
    native_ld_shared_u32x4: bool,
    state: RefCell<RecordingState>,
}

impl RecordingBuilder {
    fn new(native_ld_shared_u32x4: bool) -> Self {
        Self {
            native_ld_shared_u32x4,
            state: RefCell::new(RecordingState::default()),
        }
    }
}

impl SimtBuilder for RecordingBuilder {
    type U16 = u16;
    type U32 = u32;
    type S32 = i32;
    type U64 = u64;
    type F32 = f32;
    type F16x2 = u32;
    type BF16x2 = u32;
    type Pred = bool;
    type MmaAcc = u32;
    type MmaFrag = u32;

    fn set_kernel_meta(&self, _meta: KernelMeta) {}
    fn load_buf_base(&self, ordinal: usize) -> Self::U64 {
        ordinal as u64
    }
    fn load_param_u32(&self, _word_idx: usize) -> Self::U32 {
        0
    }
    fn load_param_u64(&self, _word_idx: usize) -> Self::U64 {
        0
    }
    fn load_param_f32(&self, _word_idx: usize) -> Self::F32 {
        0.0
    }
    fn const_u32(&self, v: u32) -> Self::U32 {
        v
    }
    fn const_s32(&self, v: i32) -> Self::S32 {
        v
    }
    fn const_u64(&self, v: u64) -> Self::U64 {
        v
    }
    fn const_f32(&self, v: f32) -> Self::F32 {
        v
    }
    fn const_pred(&self, v: bool) -> Self::Pred {
        v
    }

    fn alloc_f32(&self, init: Self::F32) -> Self::F32 {
        init
    }
    fn assign_f32(&self, _dst: Self::F32, _val: Self::F32) {}
    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 {
        init
    }
    fn assign_f16x2(&self, _dst: Self::F16x2, _val: Self::F16x2) {}
    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        init
    }
    fn assign_u32(&self, _dst: Self::U32, _val: Self::U32) {}
    fn alloc_u64(&self, init: Self::U64) -> Self::U64 {
        init
    }
    fn assign_u64(&self, _dst: Self::U64, _val: Self::U64) {}

    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        a.wrapping_add(b)
    }
    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        a.wrapping_sub(b)
    }
    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        a.wrapping_mul(b)
    }
    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        if b == 0 { 0 } else { a / b }
    }
    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        if b == 0 { 0 } else { a % b }
    }
    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        if rhs == 0 { 0 } else { (lhs % u64::from(rhs)) as u32 }
    }
    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        a.wrapping_sub(b)
    }
    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        a.wrapping_mul(b)
    }
    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 {
        a >> (shift & 63)
    }
    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        if b == 0 { 0 } else { a / b }
    }
    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 {
        if b == 0 { 0 } else { a % b }
    }
    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        u64::from(a) * u64::from(b)
    }
    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        a << (shift & 31)
    }
    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        a >> (shift & 31)
    }
    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        ((a as i32) >> (shift & 31)) as u32
    }
    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        a & b
    }
    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        a | b
    }
    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        a ^ b
    }
    fn not_u32(&self, a: Self::U32) -> Self::U32 {
        !a
    }
    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().min_u32_calls += 1;
        a.min(b)
    }
    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        a.max(b)
    }
    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        (a as i32).min(b as i32) as u32
    }
    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        (a as i32).max(b as i32) as u32
    }
    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, _imm_lut: u8) -> Self::U32 {
        (a & b) | c
    }
    fn prmt_u32(&self, a: Self::U32, _b: Self::U32, _selector: u32) -> Self::U32 {
        a
    }

    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        a + b
    }
    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        a * b
    }
    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 {
        a.mul_add(b, c)
    }
    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        a.max(b)
    }
    fn exp2_f32(&self, a: Self::F32) -> Self::F32 {
        a.exp2()
    }
    fn log_f32(&self, a: Self::F32) -> Self::F32 {
        a.ln()
    }
    fn cos_f32(&self, a: Self::F32) -> Self::F32 {
        a.cos()
    }
    fn sin_f32(&self, a: Self::F32) -> Self::F32 {
        a.sin()
    }
    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 {
        1.0 / a.sqrt()
    }
    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 {
        a.sqrt()
    }
    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 {
        a / b
    }

    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 {
        u64::from(v)
    }
    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 {
        v as u32
    }
    fn cvt_f16_to_f32(&self, _bits: Self::U16) -> Self::F32 {
        0.0
    }
    fn cvt_f32_to_f16(&self, _v: Self::F32) -> Self::U16 {
        0
    }
    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 {
        f32::from_bits(u32::from(bits) << 16)
    }
    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 {
        (v.to_bits() >> 16) as u16
    }
    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 {
        v as f32
    }
    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 {
        v as i32
    }
    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 {
        f32::from_bits(v)
    }
    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 {
        v.to_bits()
    }
    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 {
        v as u32
    }
    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 {
        v
    }
    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 {
        v
    }
    fn fma_f16x2(&self, _a: Self::F16x2, _b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 {
        c
    }
    fn fma_bf16x2(&self, _a: Self::BF16x2, _b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 {
        c
    }
    fn f16x2_sum_to_f32(&self, _v: Self::F16x2) -> Self::F32 {
        0.0
    }
    fn cvt_e2m1x2_f16x2(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Result<Self::F16x2, String> {
        Err("unsupported".to_string())
    }

    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        match op {
            SimtCmp::Eq => a == b,
            SimtCmp::Ne => a != b,
            SimtCmp::Lt => a < b,
            SimtCmp::Le => a <= b,
            SimtCmp::Gt => a > b,
            SimtCmp::Ge => a >= b,
        }
    }
    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        match op {
            SimtCmp::Eq => a == b,
            SimtCmp::Ne => a != b,
            SimtCmp::Lt => a < b,
            SimtCmp::Le => a <= b,
            SimtCmp::Gt => a > b,
            SimtCmp::Ge => a >= b,
        }
    }
    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred {
        a && b
    }
    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        if p { t } else { f }
    }
    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 {
        if p { t } else { f }
    }
    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        if pred { then_fn(self) } else { else_fn(self) }
    }
    fn for_loop_u32<F>(
        &self,
        init: Self::U32,
        limit: Self::U32,
        _step: Self::U32,
        _unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, Self::U32) -> Result<(), String>,
    {
        if init < limit {
            body(self, init)?;
        }
        Ok(())
    }
    fn while_loop<FC, FB>(&self, _cond: FC, _body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        Ok(())
    }

    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 {
        base.wrapping_add(byte_delta)
    }
    fn ld_global_v4_u32(
        &self,
        _window: Window16B<Self::U64, Self::U32>,
        _streaming: bool,
    ) -> [Self::U32; 4] {
        [0; 4]
    }
    fn ld_global_u8(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::U32 {
        0
    }
    fn st_global_u8(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32) {}
    fn ld_global_u16(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::U16 {
        0
    }
    fn st_global_u16(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U16) {}
    fn ld_global_u32(
        &self,
        _base: Self::U64,
        _byte_offset: Self::U32,
        _streaming: bool,
    ) -> Self::U32 {
        0
    }
    fn st_global_u32(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32) {}
    fn ld_global_f32(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::F32 {
        0.0
    }
    fn st_global_f32(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::F32) {}

    fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> Self::U32 {
        let mut s = self.state.borrow_mut();
        let a = align.max(1);
        let base = s.smem_cursor.div_ceil(a) * a;
        s.smem_cursor = base + bytes;
        s.shared_allocs.push((name.to_string(), align, bytes));
        base
    }
    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> {
        Ok(smem_offset as u16)
    }
    fn st_shared_u16(&self, _smem_offset: Self::U32, _val: Self::U16) -> Result<(), String> {
        Ok(())
    }
    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        self.state.borrow_mut().scalar_smem_loads.push(smem_offset);
        smem_offset
    }
    fn supports_native_ld_shared_u32x4(&self) -> bool {
        self.native_ld_shared_u32x4
    }
    fn ld_shared_u32x4_native(&self, smem_offset: Self::U32) -> Result<[Self::U32; 4], String> {
        if !self.native_ld_shared_u32x4 {
            return Err("native 128-bit ld_shared_u32x4 unsupported in mock".to_string());
        }
        self.state
            .borrow_mut()
            .native_v4_smem_loads
            .push(smem_offset);
        Ok([
            smem_offset,
            smem_offset + 4,
            smem_offset + 8,
            smem_offset + 12,
        ])
    }
    fn ld_shared_u32x4(&self, smem_offset: Self::U32) -> [Self::U32; 4] {
        if self.native_ld_shared_u32x4 {
            self.ld_shared_u32x4_native(smem_offset).unwrap()
        } else {
            self.ld_shared_u32x4_emulated(smem_offset)
        }
    }
    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        self.state.borrow_mut().smem_stores.push((smem_offset, val));
    }
    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 {
        smem_offset as f32
    }
    fn st_shared_f32(&self, _smem_offset: Self::U32, _val: Self::F32) {}
    fn cp_async_g2s_16b(
        &self,
        smem_offset: Self::U32,
        _window: Window16B<Self::U64, Self::U32>,
        pred: Self::Pred,
    ) -> Result<(), String> {
        self.state
            .borrow_mut()
            .cp_async_issues
            .push((smem_offset, pred));
        Ok(())
    }
    fn cp_async_commit(&self) -> Result<(), String> {
        self.state.borrow_mut().cp_async_commits += 1;
        Ok(())
    }
    fn cp_async_wait_group(&self, max_pending: u32) -> Result<(), String> {
        self.state.borrow_mut().cp_async_waits.push(max_pending);
        Ok(())
    }
    fn load_acquire_u32(
        &self,
        _scope: MemScope,
        _base: Self::U64,
        _byte_offset: Self::U32,
    ) -> Result<Self::U32, String> {
        Ok(0)
    }
    fn ld_const_u32_table(
        &self,
        _name: &str,
        _values: &[u32],
        _idx: Self::U32,
    ) -> Result<Self::U32, String> {
        Ok(0)
    }
    fn load_acquire_u64(
        &self,
        _scope: MemScope,
        _base: Self::U64,
        _byte_offset: Self::U32,
    ) -> Result<Self::U64, String> {
        Ok(0)
    }
    fn store_release_u64(
        &self,
        _scope: MemScope,
        _base: Self::U64,
        _byte_offset: Self::U32,
        _val: Self::U64,
    ) -> Result<(), String> {
        Ok(())
    }
    fn atomic_rmw_u32(
        &self,
        _op: AtomicRmw,
        _scope: MemScope,
        _base: Self::U64,
        _byte_offset: Self::U32,
        _val: Self::U32,
        _cmp: Option<Self::U32>,
    ) -> Result<Self::U32, String> {
        Ok(0)
    }
    fn barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        _order: MemOrder,
        domain: MemDomain,
    ) {
        self.state.borrow_mut().barriers.push((exec, mem, domain));
    }
    fn subgroup_size(&self) -> u32 {
        32
    }
    fn tid_x(&self) -> Self::U32 {
        0
    }
    fn ctaid_x(&self) -> Self::U32 {
        0
    }
    fn ctaid_y(&self) -> Self::U32 {
        0
    }
    fn ctaid_z(&self) -> Self::U32 {
        0
    }
    fn shfl_bfly_f32(&self, val: Self::F32, _offset: u32) -> Self::F32 {
        val
    }
    fn shfl_bfly_f32_masked(&self, val: Self::F32, _offset: u32, _member_mask: u32) -> Self::F32 {
        val
    }
    fn shfl_idx_f32(&self, val: Self::F32, _src_lane: Self::U32) -> Self::F32 {
        val
    }
    fn ldmatrix_x4(
        &self,
        _smem_offset: Self::U32,
        _trans: bool,
    ) -> Result<[Self::U32; 4], String> {
        Err("unsupported".to_string())
    }
    fn dp4a_s32(&self, _a: Self::U32, _b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> {
        Ok(acc)
    }
    fn mma_zero(&self, _spec: &MatrixAtomSpec) -> Result<Self::MmaAcc, String> {
        Ok(0)
    }
    fn mma_step(
        &self,
        _spec: &MatrixAtomSpec,
        _a: &MmaOperand<Self>,
        _b: &MmaOperand<Self>,
        acc: Self::MmaAcc,
        _scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<Self::MmaAcc, String> {
        Ok(acc)
    }
    fn mma_store_shared(
        &self,
        _spec: &MatrixAtomSpec,
        _acc: &Self::MmaAcc,
        _smem_offset: Self::U32,
        _row_stride_bytes: Self::U32,
    ) -> Result<(), String> {
        Ok(())
    }
    fn mma_store_global_masked(
        &self,
        _spec: &MatrixAtomSpec,
        _acc: &Self::MmaAcc,
        _dst_base: Self::U64,
        _dst_byte_offset: Self::U32,
        _row_stride_bytes: Self::U64,
        _valid_m: Self::U32,
        _valid_n: Self::U32,
    ) -> Result<(), String> {
        Ok(())
    }
}

fn sample_layout_and_fences() -> (LaunchLocalSmemLayout, Vec<DerivedFence>) {
    let layout = LaunchLocalSmemLayout {
        total_smem_bytes: 512,
        allocations: vec![
            LocalTempAllocation {
                id: "tile_a".to_string(),
                byte_offset: 0,
                byte_len: 256,
                align_bytes: 16,
                participant: ParticipantKind::CrossLaneCollective,
            },
            LocalTempAllocation {
                id: "tile_b".to_string(),
                byte_offset: 256,
                byte_len: 256,
                align_bytes: 16,
                participant: ParticipantKind::CrossLaneCollective,
            },
            // Reuses tile_a's [0..256) bytes in a later phase.
            LocalTempAllocation {
                id: "epilogue_stage".to_string(),
                byte_offset: 0,
                byte_len: 256,
                align_bytes: 16,
                participant: ParticipantKind::CrossLaneCollective,
            },
        ],
    };
    let fences = vec![
        DerivedFence {
            after_phase: 0,
            before_phase: 1,
            scope: DerivedFenceScope::Threadgroup,
            reason: "tile_a producer -> consumer".to_string(),
        },
        DerivedFence {
            after_phase: 1,
            before_phase: 2,
            scope: DerivedFenceScope::Subgroup,
            reason: "tile_a reuse -> next producer".to_string(),
        },
        DerivedFence {
            after_phase: 2,
            before_phase: 3,
            scope: DerivedFenceScope::Device,
            reason: "epilogue publish".to_string(),
        },
    ];
    (layout, fences)
}

/// Compile-time proof that a new provider lowerer taking `&mut impl PlannedSmemEmitter`
/// operates strictly through resolved `SlotHandle`s and linear `PhaseToken`s (no
/// `shared_alloc`, no ad-hoc barriers).
fn run_planned_provider_step<E: PlannedSmemEmitter<U32 = u32>>(
    emitter: &mut E,
    slot_id: &str,
) -> Result<[u32; 4], String> {
    let slot = emitter.take_slot_by_id(slot_id)?;
    emitter.begin_write(&slot, 0)?;
    emitter.st_slot_u32(&slot, SlotOffset::static_bytes(0), 42)?;
    let ready_token = emitter.complete_write(&slot, 1)?;
    let vals = if emitter.supports_native_ld_shared_u32x4() {
        emitter.ld_slot_u32x4(&slot, &ready_token, SlotOffset::static_bytes(0))?
    } else {
        emitter.ld_slot_u32x4_emulated(&slot, &ready_token, SlotOffset::static_bytes(0))?
    };
    emitter.mark_consumed(&slot, ready_token)?;
    let _reuse_token = emitter.mark_reusable(&slot, 2)?;
    Ok(vals)
}

#[test]
fn single_arena_resolution_and_layout_validation() {
    let b = RecordingBuilder::new(false);
    let (layout, fences) = sample_layout_and_fences();

    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &fences)
        .expect("valid LaunchLocalSmemLayout must resolve");
    // Exactly ONE single arena allocation — zero allocation-by-name shim.
    assert_eq!(b.state.borrow().shared_allocs.len(), 1);
    assert_eq!(b.state.borrow().shared_allocs[0], ("planned_smem_arena".to_string(), 16, 512));
    assert_eq!(arena.total_smem_bytes(), 512);
    assert_eq!(arena.slot_count(), 3);

    let slot_a = arena.take_slot_by_id("tile_a").expect("tile_a exists");
    assert_eq!(slot_a.slot_index(), 0);
    assert_eq!(slot_a.byte_offset(), 0);
    assert_eq!(slot_a.byte_len(), 256);
    assert_eq!(slot_a.align_bytes(), 16);

    // Double checkout of the same slot fails closed.
    assert!(arena.take_slot_by_id("tile_a").is_err());

    // Zero-byte layout emits ZERO shared allocations.
    let b_empty = RecordingBuilder::new(false);
    let empty_layout = LaunchLocalSmemLayout::default();
    let empty_arena = PlannedSmemArena::from_layout(&b_empty, &empty_layout, &[])
        .expect("empty layout is valid");
    assert_eq!(empty_arena.total_smem_bytes(), 0);
    assert_eq!(b_empty.state.borrow().shared_allocs.len(), 0);

    // Malformed layouts fail closed.
    let bad_align = LaunchLocalSmemLayout {
        total_smem_bytes: 64,
        allocations: vec![LocalTempAllocation {
            id: "bad_align".to_string(),
            byte_offset: 0,
            byte_len: 16,
            align_bytes: 12,
            participant: ParticipantKind::LaneSsa,
        }],
    };
    assert!(PlannedSmemArena::from_layout(&b, &bad_align, &[]).is_err());

    let oob_slot = LaunchLocalSmemLayout {
        total_smem_bytes: 64,
        allocations: vec![LocalTempAllocation {
            id: "oob".to_string(),
            byte_offset: 48,
            byte_len: 32,
            align_bytes: 16,
            participant: ParticipantKind::LaneSsa,
        }],
    };
    assert!(PlannedSmemArena::from_layout(&b, &oob_slot, &[]).is_err());

    let dup_id = LaunchLocalSmemLayout {
        total_smem_bytes: 128,
        allocations: vec![
            LocalTempAllocation {
                id: "dup".to_string(),
                byte_offset: 0,
                byte_len: 16,
                align_bytes: 16,
                participant: ParticipantKind::LaneSsa,
            },
            LocalTempAllocation {
                id: "dup".to_string(),
                byte_offset: 16,
                byte_len: 16,
                align_bytes: 16,
                participant: ParticipantKind::LaneSsa,
            },
        ],
    };
    assert!(PlannedSmemArena::from_layout(&b, &dup_id, &[]).is_err());
}

#[test]
fn slot_lifecycle_and_phase_token_enforcement() {
    let b = RecordingBuilder::new(true);
    let (layout, fences) = sample_layout_and_fences();
    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();

    let slot_a = arena.take_slot_by_id("tile_a").unwrap();
    let slot_b = arena.take_slot_by_id("tile_b").unwrap();
    let slot_epi = arena.take_slot_by_id("epilogue_stage").unwrap();

    assert_eq!(arena.slot_state(&slot_a).unwrap(), SlotLifecycleState::Free);

    // Cannot write in Free state.
    assert!(arena.st_slot_u32(&slot_a, SlotOffset::static_bytes(0), 7).is_err());

    // Free -> InFlight.
    arena.begin_write(&slot_a, 0).unwrap();
    assert_eq!(
        arena.slot_state(&slot_a).unwrap(),
        SlotLifecycleState::InFlight { producer_phase: 0 }
    );
    arena.st_slot_u32(&slot_a, SlotOffset::static_bytes(0), 123).unwrap();

    // Overlapping slot `epilogue_stage` [0..256) cannot begin_write while `tile_a` is InFlight.
    assert!(arena.begin_write(&slot_epi, 0).is_err());

    // Non-overlapping slot `tile_b` [256..512) CAN enter InFlight concurrently.
    arena.begin_write(&slot_b, 0).unwrap();
    arena.st_slot_u32(&slot_b, SlotOffset::static_bytes(0), 456).unwrap();

    // Single-slot complete_write on `tile_b` MUST fail while `tile_a` is still InFlight in phase 0.
    assert!(arena.complete_write(&slot_b, 1).is_err());
    assert_eq!(arena.emitted_fence_count(), 0);

    // Structured multi-slot phase handoff: finish_write on BOTH slots, then handoff_phase ONCE.
    arena.finish_write(&slot_a).unwrap();
    assert_eq!(
        arena.slot_state(&slot_a).unwrap(),
        SlotLifecycleState::WriteComplete { producer_phase: 0 }
    );
    // Cannot write after finish_write.
    assert!(arena.st_slot_u32(&slot_a, SlotOffset::static_bytes(0), 777).is_err());
    // Still cannot hand off phase 0 -> 1 while `tile_b` is InFlight.
    assert!(arena.handoff_phase(&[&slot_a], 0, 1).is_err());
    assert_eq!(arena.emitted_fence_count(), 0);

    arena.finish_write(&slot_b).unwrap();
    let mut tokens = arena.handoff_phase(&[&slot_a, &slot_b], 0, 1).unwrap();
    let tok_b = tokens.pop().unwrap();
    let tok_a = tokens.pop().unwrap();
    assert_eq!(tok_a.phase_id(), 1);
    assert_eq!(tok_a.scope(), DerivedFenceScope::Threadgroup);
    assert_eq!(
        arena.slot_state(&slot_a).unwrap(),
        SlotLifecycleState::Ready {
            producer_phase: 0,
            ready_phase: 1,
            scope: DerivedFenceScope::Threadgroup,
        }
    );
    // Fence (0 -> 1) emitted exactly once AFTER both `tile_a` and `tile_b` finished writing.
    assert_eq!(arena.emitted_fence_count(), 1);
    assert_eq!(
        b.state.borrow().barriers,
        vec![(ExecScope::Workgroup, MemScope::Workgroup, MemDomain::Shared)]
    );

    // Cannot write while Ready.
    assert!(arena.st_slot_u32(&slot_a, SlotOffset::static_bytes(0), 999).is_err());
    // Cannot read `tile_a` using `tile_b`'s PhaseToken.
    assert!(arena.ld_slot_u32(&slot_a, &tok_b, SlotOffset::static_bytes(0)).is_err());
    // Reading `tile_a` with its own live PhaseToken succeeds.
    assert_eq!(arena.ld_slot_u32(&slot_a, &tok_a, SlotOffset::static_bytes(0)).unwrap(), 0);

    // Overlapping `epilogue_stage` still blocked while `tile_a` is Ready.
    assert!(arena.begin_write(&slot_epi, 1).is_err());

    // Ready -> Consumed consumes `tok_a` by value.
    arena.mark_consumed(&slot_a, tok_a).unwrap();
    assert_eq!(
        arena.slot_state(&slot_a).unwrap(),
        SlotLifecycleState::Consumed { consumer_phase: 1 }
    );
    // Cannot write `tile_a` OR overlapping `epilogue_stage` while `tile_a` is Consumed (reuse fence not yet discharged).
    assert!(arena.begin_write(&slot_a, 2).is_err());
    assert!(arena.begin_write(&slot_epi, 2).is_err());
    // Cannot discharge reuse fence (1 -> 2) while `tile_b` is still Ready in phase 1.
    assert!(arena.mark_reusable(&slot_a, 2).is_err());
    assert_eq!(arena.emitted_fence_count(), 1);

    // Consume `tile_b`, then discharge reuse handoff (1 -> 2) for both slots.
    arena.mark_consumed(&slot_b, tok_b).unwrap();
    let mut reuse_tokens = arena.handoff_reuse(&[&slot_a, &slot_b], 1, 2).unwrap();
    let _reuse_tok_b = reuse_tokens.pop().unwrap();
    let reuse_tok = reuse_tokens.pop().unwrap();
    assert_eq!(reuse_tok.phase_id(), 2);
    assert_eq!(reuse_tok.scope(), DerivedFenceScope::Subgroup);
    assert_eq!(
        arena.slot_state(&slot_a).unwrap(),
        SlotLifecycleState::Reusable {
            consumer_phase: 1, ready_for_phase: 2, synchronized: DerivedFenceScope::Subgroup,
        }
    );
    assert_eq!(arena.emitted_fence_count(), 2);
    assert_eq!(
        b.state.borrow().barriers[1],
        (ExecScope::Subgroup, MemScope::Subgroup, MemDomain::Shared)
    );

    // Reuse token cannot be used to read in Reusable state.
    assert!(arena.ld_slot_u32(&slot_a, &reuse_tok, SlotOffset::static_bytes(0)).is_err());

    // Cannot begin_write at phase 1 (< ready_for_phase 2) on either `tile_a` or aliased `epilogue_stage`.
    assert!(arena.begin_write(&slot_a, 1).is_err());
    assert!(arena.begin_write(&slot_epi, 1).is_err());

    // Now overlapping `epilogue_stage` CAN safely begin_write at phase 2.
    arena.begin_write(&slot_epi, 2).unwrap();
    let tok_epi = arena.complete_write(&slot_epi, 3).unwrap();
    assert_eq!(tok_epi.scope(), DerivedFenceScope::Device);
    assert_eq!(arena.emitted_fence_count(), 3);
    assert_eq!(
        b.state.borrow().barriers[2],
        (
            ExecScope::Workgroup,
            MemScope::Workgroup,
            MemDomain::SharedAndDevice
        )
    );
    assert!(arena.undischarged_fences().is_empty());

    // Unplanned ad-hoc fence emission fails closed.
    assert!(arena.emit_planned_fence(7, 8).is_err());

    // Cross-arena handle misuse fails closed.
    let mut other_arena = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();
    assert!(other_arena.begin_write(&slot_a, 0).is_err());
}

#[test]
fn explicit_ld_shared_u32x4_fails_closed_without_native_support() {
    // 1. Non-native mock backend: supports_native_ld_shared_u32x4 == false.
    let non_native = RecordingBuilder::new(false);
    assert!(!non_native.supports_native_ld_shared_u32x4());
    assert!(non_native.ld_shared_u32x4_native(0).is_err());
    assert_eq!(non_native.state.borrow().scalar_smem_loads.len(), 0);

    // Explicit emulated expansion emits 4 scalar loads at +0, +4, +8, +12.
    let emu = non_native.ld_shared_u32x4_emulated(16);
    assert_eq!(emu, [16, 20, 24, 28]);
    assert_eq!(non_native.state.borrow().scalar_smem_loads, vec![16, 20, 24, 28]);

    // PlannedSmemEmitter::ld_slot_u32x4 also fails closed on non-native backends.
    let (layout, fences) = sample_layout_and_fences();
    let mut arena_non_native = PlannedSmemArena::from_layout(&non_native, &layout, &fences).unwrap();
    let slot = arena_non_native.take_slot_by_id("tile_a").unwrap();
    arena_non_native.begin_write(&slot, 0).unwrap();
    let tok = arena_non_native.complete_write(&slot, 1).unwrap();
    assert!(arena_non_native
        .ld_slot_u32x4(&slot, &tok, SlotOffset::static_bytes(0))
        .is_err());
    assert_eq!(
        arena_non_native
            .ld_slot_u32x4_emulated(&slot, &tok, SlotOffset::static_bytes(0))
            .unwrap(),
        [0, 4, 8, 12]
    );

    // 2. Native mock backend: supports_native_ld_shared_u32x4 == true.
    let native = RecordingBuilder::new(true);
    assert!(native.supports_native_ld_shared_u32x4());
    let mut arena_native = PlannedSmemArena::from_layout(&native, &layout, &fences).unwrap();
    let vals = run_planned_provider_step(&mut arena_native, "tile_a").unwrap();
    assert_eq!(vals, [0, 4, 8, 12]);
    assert_eq!(native.state.borrow().native_v4_smem_loads, vec![0]);
    assert!(native.state.borrow().scalar_smem_loads.is_empty());

    // 3. Real non-PTX backends fail closed on native ld_shared_u32x4.
    let msl = MslEmitter::new(
        MslVersion::Metal3_2,
        "test_msl",
        DirectLaunchAbi::default(),
    );
    assert!(!msl.supports_native_ld_shared_u32x4());
    let msl_zero = msl.const_u32(0);
    assert!(msl.ld_shared_u32x4_native(msl_zero).is_err());

    let spirv = SpirvEmitter::new(
        SpirvTarget::vulkan_1_2(),
        "test_spirv",
        DirectLaunchAbi::default(),
    );
    assert!(!spirv.supports_native_ld_shared_u32x4());
    let spirv_zero = spirv.const_u32(0);
    assert!(spirv.ld_shared_u32x4_native(spirv_zero).is_err());

    let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "test_cpu");
    assert!(!cpu.supports_native_ld_shared_u32x4());
    let cpu_zero = cpu.const_u32(0);
    assert!(cpu.ld_shared_u32x4_native(cpu_zero).is_err());
}

#[test]
fn fragment_handle_supports_zero_reload_reuse_tracking() {
    let b = RecordingBuilder::new(true);
    let (layout, fences) = sample_layout_and_fences();
    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();

    let spec = MatrixAtomSpec {
        m: 16,
        n: 8,
        k: 16,
        a: MatrixElem::F16,
        b: MatrixElem::F16,
        acc: MatrixElem::F32,
        scope: MatrixAtomScope::Subgroup,
        required_subgroup_size: Some(32),
        scale_support: MatrixScaleSupport::None,
        layout: MatrixLayoutTransparency::ExplicitLaneMap,
        saturating_accumulation: false,
        mode_edge_index: None,
        loader_a: None,
        loader_b: None,
    };

    let mut frag_a = arena.cache_fragment_a(spec.clone(), 0xAAu32);
    let mut frag_b = arena.cache_fragment_b(spec.clone(), 0xBBu32);
    let acc = arena.cache_fragment_acc(spec, 0xCCu32);

    assert_eq!(frag_a.role(), FragmentRole::A);
    assert_eq!(frag_b.role(), FragmentRole::B);
    assert_eq!(acc.role(), FragmentRole::Acc);
    assert_eq!(frag_a.reuse_count(), 0);
    assert_eq!(*frag_a.borrow_cached(), 0xAA);
    assert_eq!(*frag_a.borrow_cached(), 0xAA);
    assert_eq!(frag_a.reuse_count(), 2);
    assert_eq!(*frag_b.borrow_cached(), 0xBB);
    assert_eq!(frag_b.reuse_count(), 1);
    assert_eq!(acc.into_inner(), 0xCC);
}

#[test]
fn two_slot_same_phase_handoff_prevents_barrier_skip_race() {
    let b = RecordingBuilder::new(true);
    let (layout, fences) = sample_layout_and_fences();

    // Case 1: Slot A completes phase 0 -> 1; slot B CANNOT subsequently start writing in sealed phase 0.
    let mut arena1 = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();
    let a1 = arena1.take_slot_by_id("tile_a").unwrap();
    let b1 = arena1.take_slot_by_id("tile_b").unwrap();
    arena1.begin_write(&a1, 0).unwrap();
    arena1.st_slot_u32(&a1, SlotOffset::static_bytes(0), 11).unwrap();
    let _tok_a1 = arena1.complete_write(&a1, 1).unwrap();
    assert_eq!(arena1.emitted_fence_count(), 1);
    assert!(
        arena1.begin_write(&b1, 0).is_err(),
        "slot B must not be allowed to begin writing in phase 0 after (0 -> 1) barrier already fired"
    );

    // Case 2: Both A and B enter phase 0; A finishes, B is still InFlight -> barrier CANNOT fire early.
    let b2_builder = RecordingBuilder::new(true);
    let mut arena2 = PlannedSmemArena::from_layout(&b2_builder, &layout, &fences).unwrap();
    let a2 = arena2.take_slot_by_id("tile_a").unwrap();
    let b2 = arena2.take_slot_by_id("tile_b").unwrap();
    arena2.begin_write(&a2, 0).unwrap();
    arena2.begin_write(&b2, 0).unwrap();
    arena2.st_slot_u32(&a2, SlotOffset::static_bytes(0), 10).unwrap();
    assert!(arena2.complete_write(&a2, 1).is_err());
    arena2.finish_write(&a2).unwrap();
    assert!(arena2.handoff_phase(&[&a2], 0, 1).is_err());
    assert_eq!(arena2.emitted_fence_count(), 0);

    // Finalize B, then structured handoff emits barrier ONCE after both stores.
    arena2.st_slot_u32(&b2, SlotOffset::static_bytes(0), 20).unwrap();
    arena2.finish_write(&b2).unwrap();
    let tokens = arena2.handoff_phase(&[&a2, &b2], 0, 1).unwrap();
    assert_eq!(tokens.len(), 2);
    assert_eq!(arena2.emitted_fence_count(), 1);
    assert_eq!(b2_builder.state.borrow().smem_stores, vec![(0, 10), (256, 20)]);
    // Re-discharging edge (0 -> 1) is rejected.
    assert!(arena2.emit_planned_fence(0, 1).is_err());
}

#[test]
fn begin_write_rejects_aliased_slot_while_consumed_before_reuse_handoff() {
    let b = RecordingBuilder::new(false);
    let (layout, fences) = sample_layout_and_fences();
    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();

    let tile_a = arena.take_slot_by_id("tile_a").unwrap();
    let epi = arena.take_slot_by_id("epilogue_stage").unwrap();

    arena.begin_write(&tile_a, 0).unwrap();
    let tok_a = arena.complete_write(&tile_a, 1).unwrap();
    arena.mark_consumed(&tile_a, tok_a).unwrap();
    assert_eq!(
        arena.slot_state(&tile_a).unwrap(),
        SlotLifecycleState::Consumed { consumer_phase: 1 }
    );

    // Aliased `epilogue_stage` [0..256) MUST be rejected while `tile_a` is merely Consumed.
    assert!(
        arena.begin_write(&epi, 2).is_err(),
        "aliased write over Consumed slot must fail before reuse handoff barrier"
    );
    assert_eq!(arena.emitted_fence_count(), 1);

    // After reuse handoff (1 -> 2), phase 1 is still rejected (< ready_for_phase), phase 2 succeeds.
    let _reuse_tok = arena.mark_reusable(&tile_a, 2).unwrap();
    assert_eq!(arena.emitted_fence_count(), 2);
    assert!(arena.begin_write(&epi, 1).is_err());
    arena.begin_write(&epi, 2).unwrap();
}

#[test]
fn missing_planned_handoff_edge_fails_closed_without_minting_subgroup() {
    let b = RecordingBuilder::new(false);
    let (layout, _) = sample_layout_and_fences();
    // Only edge (0 -> 1) is planned; (1 -> 2) and (0 -> 2) are NOT planned.
    let partial_fences = vec![DerivedFence {
        after_phase: 0,
        before_phase: 1,
        scope: DerivedFenceScope::Threadgroup,
        reason: "only producer->consumer".to_string(),
    }];
    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &partial_fences).unwrap();
    let slot_a = arena.take_slot_by_id("tile_a").unwrap();

    // Unplanned producer -> consumer edge (0 -> 2) fails closed, leaving slot InFlight with 0 fences.
    arena.begin_write(&slot_a, 0).unwrap();
    assert!(arena.complete_write(&slot_a, 2).is_err());
    assert_eq!(
        arena.slot_state(&slot_a).unwrap(),
        SlotLifecycleState::InFlight { producer_phase: 0 }
    );
    assert_eq!(arena.emitted_fence_count(), 0);

    // Planned edge (0 -> 1) succeeds with Threadgroup scope.
    let tok_a = arena.complete_write(&slot_a, 1).unwrap();
    assert_eq!(tok_a.scope(), DerivedFenceScope::Threadgroup);
    assert_eq!(arena.emitted_fence_count(), 1);

    // Consumed -> Reusable on unplanned edge (1 -> 2) MUST fail closed (never silently minting Subgroup).
    arena.mark_consumed(&slot_a, tok_a).unwrap();
    assert!(arena.mark_reusable(&slot_a, 2).is_err());
    assert_eq!(
        arena.slot_state(&slot_a).unwrap(),
        SlotLifecycleState::Consumed { consumer_phase: 1 }
    );
    assert_eq!(arena.emitted_fence_count(), 1);
}

#[test]
fn bounded_typed_slot_access_rejects_oob_and_misaligned_offsets() {
    let b = RecordingBuilder::new(true);
    let layout = LaunchLocalSmemLayout {
        total_smem_bytes: 64,
        allocations: vec![
            LocalTempAllocation {
                id: "aligned16".to_string(),
                byte_offset: 0,
                byte_len: 32,
                align_bytes: 16,
                participant: ParticipantKind::CrossLaneCollective,
            },
            LocalTempAllocation {
                id: "aligned4".to_string(),
                byte_offset: 32,
                byte_len: 16,
                align_bytes: 4,
                participant: ParticipantKind::CrossLaneCollective,
            },
        ],
    };
    let fences = vec![DerivedFence {
        after_phase: 0,
        before_phase: 1,
        scope: DerivedFenceScope::Threadgroup,
        reason: "write -> read".to_string(),
    }];
    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();
    let s16 = arena.take_slot_by_id("aligned16").unwrap();
    let s4 = arena.take_slot_by_id("aligned4").unwrap();

    arena.begin_write(&s16, 0).unwrap();
    arena.begin_write(&s4, 0).unwrap();

    // Valid boundary static accesses succeed.
    arena.st_slot_u16(&s16, SlotOffset::static_bytes(30), 1).unwrap();
    arena.st_slot_u32(&s16, SlotOffset::static_bytes(28), 2).unwrap();
    // Misaligned static accesses fail closed.
    assert!(arena.st_slot_u16(&s16, SlotOffset::static_bytes(1), 1).is_err());
    assert!(arena.st_slot_u32(&s16, SlotOffset::static_bytes(2), 2).is_err());
    // Out-of-bounds static accesses fail closed (including partial spill past byte_len).
    assert!(arena.st_slot_u32(&s16, SlotOffset::static_bytes(32), 2).is_err());
    assert!(arena.st_slot_u32(&s16, SlotOffset::static_bytes(30), 2).is_err());
    // Dynamic strided: count == 0, misaligned base/stride, max_end > byte_len,
    // or invalid domain extent (0 or > count) fail closed.
    let dom1 = arena.const_domain_index(0, 1).unwrap();
    let dom4 = arena.const_domain_index(0, 4).unwrap();
    let dom9 = arena.const_domain_index(0, 9).unwrap();
    assert!(arena.const_domain_index(0, 0).is_err());
    assert!(arena.const_domain_index(8, 8).is_err());
    assert!(arena
        .st_slot_u32(&s16, SlotOffset::domain_strided(0, dom1, 4, 0), 1)
        .is_err());
    assert!(arena
        .st_slot_u32(&s16, SlotOffset::domain_strided(2, dom4, 4, 4), 1)
        .is_err());
    assert!(arena
        .st_slot_u32(&s16, SlotOffset::domain_strided(0, dom4, 2, 4), 1)
        .is_err());
    assert!(arena
        .st_slot_u32(&s16, SlotOffset::domain_strided(0, dom9, 4, 9), 1)
        .is_err());
    assert!(arena
        .st_slot_u32(&s16, SlotOffset::domain_strided(0, dom9, 4, 8), 1)
        .is_err());
    // Valid domain-minted strided store (8 x 4B = 32B) emits direct address with ZERO min_u32 clamp.
    let dom6_of_8 = arena.const_domain_index(6, 8).unwrap();
    arena
        .st_slot_u32(&s16, SlotOffset::domain_strided(0, dom6_of_8, 4, 8), 0xCAFE)
        .unwrap();
    assert_eq!(b.state.borrow().smem_stores.last().copied(), Some((24, 0xCAFE)));
    assert_eq!(b.state.borrow().min_u32_calls, 0);

    // RuntimeRangeProof with out-of-bounds index (99 >= 8) MUST NOT clamp onto word 7 (offset 28);
    // the predicated store is skipped completely.
    let stores_before = b.state.borrow().smem_stores.len();
    arena
        .st_slot_u32(&s16, SlotOffset::predicated_strided(0, 99, true, 4, 8), 0xBEEF)
        .unwrap();
    assert_eq!(b.state.borrow().smem_stores.len(), stores_before);
    assert_eq!(b.state.borrow().min_u32_calls, 0);
    // Raw unguarded address materialization rejects RuntimeRangeProof.
    assert!(arena
        .slot_addr_for_write(&s16, SlotOffset::predicated_strided(0, 0, true, 4, 8), 4, 4)
        .is_err());

    // Finish writes and verify read-side alignment & 16-byte vector bounds.
    arena.finish_write(&s16).unwrap();
    arena.finish_write(&s4).unwrap();
    let mut toks = arena.handoff_phase(&[&s16, &s4], 0, 1).unwrap();
    let tok4 = toks.pop().unwrap();
    let tok16 = toks.pop().unwrap();

    // Unpredicated read rejects RuntimeRangeProof (must use ld_slot_*_predicated with identity fill).
    assert!(arena
        .ld_slot_u32(&s16, &tok16, SlotOffset::predicated_strided(0, 0, true, 4, 8))
        .is_err());
    assert!(arena
        .slot_addr_for_read(&s16, &tok16, SlotOffset::predicated_strided(0, 0, true, 4, 8), 4, 4)
        .is_err());

    // Native u32x4 requires 16-byte alignment and 16-byte span.
    assert!(arena.ld_slot_u32x4(&s16, &tok16, SlotOffset::static_bytes(16)).is_ok());
    assert!(arena.ld_slot_u32x4(&s16, &tok16, SlotOffset::static_bytes(4)).is_err());
    assert!(arena.ld_slot_u32x4(&s16, &tok16, SlotOffset::static_bytes(20)).is_err());
    // Slot with align_bytes=4 cannot serve a 16-byte-aligned native ld_slot_u32x4, but CAN serve emulated 4x u32.
    assert!(arena.ld_slot_u32x4(&s4, &tok4, SlotOffset::static_bytes(0)).is_err());
    assert!(arena
        .ld_slot_u32x4_emulated(&s4, &tok4, SlotOffset::static_bytes(0))
        .is_ok());
}

/// Minimal SimtBuilder that intentionally does NOT override `ld_shared_u32x4_native`
/// (even while claiming `supports_native_ld_shared_u32x4() == true`) to prove the
/// trait default returns `Err` and NEVER silently delegates to scalar emulation.
struct DefaultTraitBuilder {
    scalar_loads: RefCell<Vec<u32>>,
}

impl SimtBuilder for DefaultTraitBuilder {
    type U16 = u16;
    type U32 = u32;
    type S32 = i32;
    type U64 = u64;
    type F32 = f32;
    type F16x2 = u32;
    type BF16x2 = u32;
    type Pred = bool;
    type MmaAcc = u32;
    type MmaFrag = u32;

    fn set_kernel_meta(&self, _meta: KernelMeta) {}
    fn load_buf_base(&self, ordinal: usize) -> Self::U64 { ordinal as u64 }
    fn load_param_u32(&self, _word_idx: usize) -> Self::U32 { 0 }
    fn load_param_u64(&self, _word_idx: usize) -> Self::U64 { 0 }
    fn load_param_f32(&self, _word_idx: usize) -> Self::F32 { 0.0 }
    fn const_u32(&self, v: u32) -> Self::U32 { v }
    fn const_s32(&self, v: i32) -> Self::S32 { v }
    fn const_u64(&self, v: u64) -> Self::U64 { v }
    fn const_f32(&self, v: f32) -> Self::F32 { v }
    fn const_pred(&self, v: bool) -> Self::Pred { v }
    fn alloc_f32(&self, init: Self::F32) -> Self::F32 { init }
    fn assign_f32(&self, _dst: Self::F32, _val: Self::F32) {}
    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 { init }
    fn assign_f16x2(&self, _dst: Self::F16x2, _val: Self::F16x2) {}
    fn alloc_u32(&self, init: Self::U32) -> Self::U32 { init }
    fn assign_u32(&self, _dst: Self::U32, _val: Self::U32) {}
    fn alloc_u64(&self, init: Self::U64) -> Self::U64 { init }
    fn assign_u64(&self, _dst: Self::U64, _val: Self::U64) {}
    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a.wrapping_add(b) }
    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a.wrapping_sub(b) }
    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a.wrapping_mul(b) }
    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { if b == 0 { 0 } else { a / b } }
    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { if b == 0 { 0 } else { a % b } }
    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 { if rhs == 0 { 0 } else { (lhs % u64::from(rhs)) as u32 } }
    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { a.wrapping_sub(b) }
    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { a.wrapping_mul(b) }
    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 { a >> (shift & 63) }
    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { if b == 0 { 0 } else { a / b } }
    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { if b == 0 { 0 } else { a % b } }
    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 { u64::from(a) * u64::from(b) }
    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 { a << (shift & 31) }
    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 { a >> (shift & 31) }
    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 { ((a as i32) >> (shift & 31)) as u32 }
    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a & b }
    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a | b }
    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a ^ b }
    fn not_u32(&self, a: Self::U32) -> Self::U32 { !a }
    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a.min(b) }
    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { a.max(b) }
    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { (a as i32).min(b as i32) as u32 }
    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 { (a as i32).max(b as i32) as u32 }
    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, _imm_lut: u8) -> Self::U32 { (a & b) | c }
    fn prmt_u32(&self, a: Self::U32, _b: Self::U32, _selector: u32) -> Self::U32 { a }
    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a + b }
    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a * b }
    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 { a.mul_add(b, c) }
    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a.max(b) }
    fn exp2_f32(&self, a: Self::F32) -> Self::F32 { a.exp2() }
    fn log_f32(&self, a: Self::F32) -> Self::F32 { a.ln() }
    fn cos_f32(&self, a: Self::F32) -> Self::F32 { a.cos() }
    fn sin_f32(&self, a: Self::F32) -> Self::F32 { a.sin() }
    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 { 1.0 / a.sqrt() }
    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 { a.sqrt() }
    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a / b }
    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 { u64::from(v) }
    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 { v as u32 }
    fn cvt_f16_to_f32(&self, _bits: Self::U16) -> Self::F32 { 0.0 }
    fn cvt_f32_to_f16(&self, _v: Self::F32) -> Self::U16 { 0 }
    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 { f32::from_bits(u32::from(bits) << 16) }
    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 { (v.to_bits() >> 16) as u16 }
    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 { v as f32 }
    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 { v as i32 }
    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 { f32::from_bits(v) }
    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 { v.to_bits() }
    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 { v as u32 }
    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 { v }
    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 { v }
    fn fma_f16x2(&self, _a: Self::F16x2, _b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 { c }
    fn fma_bf16x2(&self, _a: Self::BF16x2, _b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 { c }
    fn f16x2_sum_to_f32(&self, _v: Self::F16x2) -> Self::F32 { 0.0 }
    fn cvt_e2m1x2_f16x2(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Result<Self::F16x2, String> { Err("unsupported".to_string()) }
    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        match op {
            SimtCmp::Eq => a == b,
            SimtCmp::Ne => a != b,
            SimtCmp::Lt => a < b,
            SimtCmp::Le => a <= b,
            SimtCmp::Gt => a > b,
            SimtCmp::Ge => a >= b,
        }
    }
    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        match op {
            SimtCmp::Eq => a == b,
            SimtCmp::Ne => a != b,
            SimtCmp::Lt => a < b,
            SimtCmp::Le => a <= b,
            SimtCmp::Gt => a > b,
            SimtCmp::Ge => a >= b,
        }
    }
    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred { a && b }
    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 { if p { t } else { f } }
    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 { if p { t } else { f } }
    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        if pred { then_fn(self) } else { else_fn(self) }
    }
    fn for_loop_u32<F>(&self, init: Self::U32, limit: Self::U32, _step: Self::U32, _unroll: Option<u32>, body: F) -> Result<(), String>
    where
        F: FnOnce(&Self, Self::U32) -> Result<(), String>,
    {
        if init < limit {
            body(self, init)?;
        }
        Ok(())
    }
    fn while_loop<FC, FB>(&self, _cond: FC, _body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        Ok(())
    }
    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 { base.wrapping_add(byte_delta) }
    fn ld_global_v4_u32(&self, _window: Window16B<Self::U64, Self::U32>, _streaming: bool) -> [Self::U32; 4] { [0; 4] }
    fn ld_global_u8(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::U32 { 0 }
    fn st_global_u8(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32) {}
    fn ld_global_u16(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::U16 { 0 }
    fn st_global_u16(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U16) {}
    fn ld_global_u32(&self, _base: Self::U64, _byte_offset: Self::U32, _streaming: bool) -> Self::U32 { 0 }
    fn st_global_u32(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32) {}
    fn ld_global_f32(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::F32 { 0.0 }
    fn st_global_f32(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::F32) {}
    fn shared_alloc(&self, _name: &str, _align: u32, _bytes: u32) -> Self::U32 { 0 }
    fn ld_shared_u16(&self, smem_offset: Self::U32) -> Result<Self::U16, String> { Ok(smem_offset as u16) }
    fn st_shared_u16(&self, _smem_offset: Self::U32, _val: Self::U16) -> Result<(), String> { Ok(()) }
    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        self.scalar_loads.borrow_mut().push(smem_offset);
        smem_offset
    }
    fn supports_native_ld_shared_u32x4(&self) -> bool { true }
    fn st_shared_u32(&self, _smem_offset: Self::U32, _val: Self::U32) {}
    fn ld_shared_f32(&self, smem_offset: Self::U32) -> Self::F32 { smem_offset as f32 }
    fn st_shared_f32(&self, _smem_offset: Self::U32, _val: Self::F32) {}
    fn cp_async_g2s_16b(&self, _smem_offset: Self::U32, _window: Window16B<Self::U64, Self::U32>, _pred: Self::Pred) -> Result<(), String> { Ok(()) }
    fn cp_async_commit(&self) -> Result<(), String> { Ok(()) }
    fn cp_async_wait_group(&self, _max_pending: u32) -> Result<(), String> { Ok(()) }
    fn load_acquire_u32(&self, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32) -> Result<Self::U32, String> { Ok(0) }
    fn ld_const_u32_table(&self, _name: &str, _values: &[u32], _idx: Self::U32) -> Result<Self::U32, String> { Ok(0) }
    fn load_acquire_u64(&self, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32) -> Result<Self::U64, String> { Ok(0) }
    fn store_release_u64(&self, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U64) -> Result<(), String> { Ok(()) }
    fn atomic_rmw_u32(&self, _op: AtomicRmw, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32, _cmp: Option<Self::U32>) -> Result<Self::U32, String> { Ok(0) }
    fn barrier_explicit(&self, _exec: ExecScope, _mem: MemScope, _order: MemOrder, _domain: MemDomain) {}
    fn subgroup_size(&self) -> u32 { 32 }
    fn tid_x(&self) -> Self::U32 { 0 }
    fn ctaid_x(&self) -> Self::U32 { 0 }
    fn ctaid_y(&self) -> Self::U32 { 0 }
    fn ctaid_z(&self) -> Self::U32 { 0 }
    fn shfl_bfly_f32(&self, val: Self::F32, _offset: u32) -> Self::F32 { val }
    fn shfl_bfly_f32_masked(&self, val: Self::F32, _offset: u32, _member_mask: u32) -> Self::F32 { val }
    fn shfl_idx_f32(&self, val: Self::F32, _src_lane: Self::U32) -> Self::F32 { val }
    fn ldmatrix_x4(&self, _smem_offset: Self::U32, _trans: bool) -> Result<[Self::U32; 4], String> { Err("unsupported".to_string()) }
    fn dp4a_s32(&self, _a: Self::U32, _b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> { Ok(acc) }
    fn mma_zero(&self, _spec: &MatrixAtomSpec) -> Result<Self::MmaAcc, String> { Ok(0) }
    fn mma_step(&self, _spec: &MatrixAtomSpec, _a: &MmaOperand<Self>, _b: &MmaOperand<Self>, acc: Self::MmaAcc, _scales: Option<MmaScaleOperand<Self>>) -> Result<Self::MmaAcc, String> { Ok(acc) }
    fn mma_store_shared(&self, _spec: &MatrixAtomSpec, _acc: &Self::MmaAcc, _smem_offset: Self::U32, _row_stride_bytes: Self::U32) -> Result<(), String> { Ok(()) }
    fn mma_store_global_masked(&self, _spec: &MatrixAtomSpec, _acc: &Self::MmaAcc, _dst_base: Self::U64, _dst_byte_offset: Self::U32, _row_stride_bytes: Self::U64, _valid_m: Self::U32, _valid_n: Self::U32) -> Result<(), String> { Ok(()) }
}

#[test]
fn ld_shared_u32x4_native_default_returns_err_and_ptx_emits_v4() {
    // Even if a builder claims supports_native_ld_shared_u32x4() == true without
    // overriding ld_shared_u32x4_native, the trait default MUST return Err and
    // MUST NOT emit scalar ld_shared_u32 emulation.
    let broken = DefaultTraitBuilder {
        scalar_loads: RefCell::new(Vec::new()),
    };
    assert!(broken.ld_shared_u32x4_native(0).is_err());
    assert!(broken.scalar_loads.borrow().is_empty());

    // Real PTX backend overrides ld_shared_u32x4_native and emits `ld.shared.v4.u32`.
    let ptx = PtxEmitter::new(PtxTarget::SM86, "test_ptx_v4", DirectLaunchAbi::new(1, 0));
    assert!(ptx.supports_native_ld_shared_u32x4());
    let (layout, fences) = sample_layout_and_fences();
    let mut arena = PlannedSmemArena::from_layout(&ptx, &layout, &fences).unwrap();
    let slot = arena.take_slot_by_id("tile_a").unwrap();
    arena.begin_write(&slot, 0).unwrap();
    let tok = arena.complete_write(&slot, 1).unwrap();
    let _vals = arena
        .ld_slot_u32x4(&slot, &tok, SlotOffset::static_bytes(0))
        .expect("PTX ld_slot_u32x4 must succeed");
    let module = ptx.try_finish_module().expect("valid PTX module");
    assert!(
        module.ptx.contains("ld.shared.v4.u32"),
        "expected native ld.shared.v4.u32 in PTX:\n{}",
        module.ptx
    );
}

/// Register-backed simulating builder that executes `alloc_u32`/`assign_u32`,
/// `if_else`, `st_shared_u32`, and `ld_shared_u32` against real simulated
/// registers and shared memory so predicated tail stores/loads can be verified
/// lane-by-lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SimRegU32(usize);

#[derive(Default)]
struct SimRegState {
    regs_u32: Vec<u32>,
    smem: Vec<u32>,
    min_u32_calls: usize,
    stores_executed: Vec<(u32, u32)>,
    loads_executed: Vec<u32>,
}

struct SimulatingRegBuilder {
    state: RefCell<SimRegState>,
}

impl SimulatingRegBuilder {
    fn new(smem_bytes: usize) -> Self {
        Self {
            state: RefCell::new(SimRegState {
                regs_u32: Vec::new(),
                smem: vec![0; smem_bytes.div_ceil(4)],
                min_u32_calls: 0,
                stores_executed: Vec::new(),
                loads_executed: Vec::new(),
            }),
        }
    }

    fn read_u32(&self, r: SimRegU32) -> u32 {
        self.state.borrow().regs_u32[r.0]
    }

    fn alloc_reg(&self, v: u32) -> SimRegU32 {
        let mut s = self.state.borrow_mut();
        let idx = s.regs_u32.len();
        s.regs_u32.push(v);
        SimRegU32(idx)
    }
}

impl SimtBuilder for SimulatingRegBuilder {
    type U16 = u16;
    type U32 = SimRegU32;
    type S32 = i32;
    type U64 = u64;
    type F32 = f32;
    type F16x2 = u32;
    type BF16x2 = u32;
    type Pred = bool;
    type MmaAcc = u32;
    type MmaFrag = u32;

    fn set_kernel_meta(&self, _meta: KernelMeta) {}
    fn load_buf_base(&self, ordinal: usize) -> Self::U64 { ordinal as u64 }
    fn load_param_u32(&self, _word_idx: usize) -> Self::U32 { self.alloc_reg(0) }
    fn load_param_u64(&self, _word_idx: usize) -> Self::U64 { 0 }
    fn load_param_f32(&self, _word_idx: usize) -> Self::F32 { 0.0 }
    fn const_u32(&self, v: u32) -> Self::U32 { self.alloc_reg(v) }
    fn const_s32(&self, v: i32) -> Self::S32 { v }
    fn const_u64(&self, v: u64) -> Self::U64 { v }
    fn const_f32(&self, v: f32) -> Self::F32 { v }
    fn const_pred(&self, v: bool) -> Self::Pred { v }
    fn alloc_f32(&self, init: Self::F32) -> Self::F32 { init }
    fn assign_f32(&self, _dst: Self::F32, _val: Self::F32) {}
    fn alloc_f16x2(&self, init: Self::F16x2) -> Self::F16x2 { init }
    fn assign_f16x2(&self, _dst: Self::F16x2, _val: Self::F16x2) {}
    fn alloc_u32(&self, init: Self::U32) -> Self::U32 {
        let v = self.read_u32(init);
        self.alloc_reg(v)
    }
    fn assign_u32(&self, dst: Self::U32, val: Self::U32) {
        let v = self.read_u32(val);
        self.state.borrow_mut().regs_u32[dst.0] = v;
    }
    fn alloc_u64(&self, init: Self::U64) -> Self::U64 { init }
    fn assign_u64(&self, _dst: Self::U64, _val: Self::U64) {}
    fn add_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a).wrapping_add(self.read_u32(b)))
    }
    fn sub_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a).wrapping_sub(self.read_u32(b)))
    }
    fn mul_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a).wrapping_mul(self.read_u32(b)))
    }
    fn div_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let bv = self.read_u32(b);
        self.alloc_reg(if bv == 0 { 0 } else { self.read_u32(a) / bv })
    }
    fn rem_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        let bv = self.read_u32(b);
        self.alloc_reg(if bv == 0 { 0 } else { self.read_u32(a) % bv })
    }
    fn rem_u64_u32(&self, lhs: Self::U64, rhs: u32) -> Self::U32 {
        self.alloc_reg(if rhs == 0 { 0 } else { (lhs % u64::from(rhs)) as u32 })
    }
    fn sub_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { a.wrapping_sub(b) }
    fn mul_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { a.wrapping_mul(b) }
    fn shr_u64(&self, a: Self::U64, shift: Self::U32) -> Self::U64 { a >> (self.read_u32(shift) & 63) }
    fn div_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { if b == 0 { 0 } else { a / b } }
    fn rem_u64(&self, a: Self::U64, b: Self::U64) -> Self::U64 { if b == 0 { 0 } else { a % b } }
    fn mul_wide_u32(&self, a: Self::U32, b: Self::U32) -> Self::U64 {
        u64::from(self.read_u32(a)) * u64::from(self.read_u32(b))
    }
    fn shl_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a) << (self.read_u32(shift) & 31))
    }
    fn shr_u32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a) >> (self.read_u32(shift) & 31))
    }
    fn shr_i32(&self, a: Self::U32, shift: Self::U32) -> Self::U32 {
        self.alloc_reg(((self.read_u32(a) as i32) >> (self.read_u32(shift) & 31)) as u32)
    }
    fn and_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a) & self.read_u32(b))
    }
    fn or_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a) | self.read_u32(b))
    }
    fn xor_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a) ^ self.read_u32(b))
    }
    fn not_u32(&self, a: Self::U32) -> Self::U32 { self.alloc_reg(!self.read_u32(a)) }
    fn min_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.state.borrow_mut().min_u32_calls += 1;
        self.alloc_reg(self.read_u32(a).min(self.read_u32(b)))
    }
    fn max_u32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg(self.read_u32(a).max(self.read_u32(b)))
    }
    fn min_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg((self.read_u32(a) as i32).min(self.read_u32(b) as i32) as u32)
    }
    fn max_i32(&self, a: Self::U32, b: Self::U32) -> Self::U32 {
        self.alloc_reg((self.read_u32(a) as i32).max(self.read_u32(b) as i32) as u32)
    }
    fn lop3_u32(&self, a: Self::U32, b: Self::U32, c: Self::U32, _imm_lut: u8) -> Self::U32 {
        self.alloc_reg((self.read_u32(a) & self.read_u32(b)) | self.read_u32(c))
    }
    fn prmt_u32(&self, a: Self::U32, _b: Self::U32, _selector: u32) -> Self::U32 { a }
    fn add_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a + b }
    fn mul_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a * b }
    fn fma_f32(&self, a: Self::F32, b: Self::F32, c: Self::F32) -> Self::F32 { a.mul_add(b, c) }
    fn max_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a.max(b) }
    fn exp2_f32(&self, a: Self::F32) -> Self::F32 { a.exp2() }
    fn log_f32(&self, a: Self::F32) -> Self::F32 { a.ln() }
    fn cos_f32(&self, a: Self::F32) -> Self::F32 { a.cos() }
    fn sin_f32(&self, a: Self::F32) -> Self::F32 { a.sin() }
    fn rsqrt_f32(&self, a: Self::F32) -> Self::F32 { 1.0 / a.sqrt() }
    fn sqrt_f32(&self, a: Self::F32) -> Self::F32 { a.sqrt() }
    fn div_f32(&self, a: Self::F32, b: Self::F32) -> Self::F32 { a / b }
    fn cvt_u32_to_u64(&self, v: Self::U32) -> Self::U64 { u64::from(self.read_u32(v)) }
    fn cvt_u64_to_u32(&self, v: Self::U64) -> Self::U32 { self.alloc_reg(v as u32) }
    fn cvt_f16_to_f32(&self, _bits: Self::U16) -> Self::F32 { 0.0 }
    fn cvt_f32_to_f16(&self, _v: Self::F32) -> Self::U16 { 0 }
    fn cvt_bf16_to_f32(&self, bits: Self::U16) -> Self::F32 { f32::from_bits(u32::from(bits) << 16) }
    fn cvt_f32_to_bf16(&self, v: Self::F32) -> Self::U16 { (v.to_bits() >> 16) as u16 }
    fn cvt_s32_to_f32(&self, v: Self::S32) -> Self::F32 { v as f32 }
    fn cvt_f32_to_s32_rz(&self, v: Self::F32) -> Self::S32 { v as i32 }
    fn bitcast_u32_to_f32(&self, v: Self::U32) -> Self::F32 { f32::from_bits(self.read_u32(v)) }
    fn bitcast_f32_to_u32(&self, v: Self::F32) -> Self::U32 { self.alloc_reg(v.to_bits()) }
    fn bitcast_s32_to_u32(&self, v: Self::S32) -> Self::U32 { self.alloc_reg(v as u32) }
    fn bitcast_u32_to_f16x2(&self, v: Self::U32) -> Self::F16x2 { self.read_u32(v) }
    fn bitcast_u32_to_bf16x2(&self, v: Self::U32) -> Self::BF16x2 { self.read_u32(v) }
    fn fma_f16x2(&self, _a: Self::F16x2, _b: Self::F16x2, c: Self::F16x2) -> Self::F16x2 { c }
    fn fma_bf16x2(&self, _a: Self::BF16x2, _b: Self::BF16x2, c: Self::BF16x2) -> Self::BF16x2 { c }
    fn f16x2_sum_to_f32(&self, _v: Self::F16x2) -> Self::F32 { 0.0 }
    fn cvt_e2m1x2_f16x2(&self, _packed_u32: Self::U32, _pair_idx: u8) -> Result<Self::F16x2, String> {
        Err("unsupported".to_string())
    }
    fn cmp_u32(&self, op: SimtCmp, a: Self::U32, b: Self::U32) -> Self::Pred {
        let av = self.read_u32(a);
        let bv = self.read_u32(b);
        match op {
            SimtCmp::Eq => av == bv,
            SimtCmp::Ne => av != bv,
            SimtCmp::Lt => av < bv,
            SimtCmp::Le => av <= bv,
            SimtCmp::Gt => av > bv,
            SimtCmp::Ge => av >= bv,
        }
    }
    fn cmp_u64(&self, op: SimtCmp, a: Self::U64, b: Self::U64) -> Self::Pred {
        match op {
            SimtCmp::Eq => a == b,
            SimtCmp::Ne => a != b,
            SimtCmp::Lt => a < b,
            SimtCmp::Le => a <= b,
            SimtCmp::Gt => a > b,
            SimtCmp::Ge => a >= b,
        }
    }
    fn and_pred(&self, a: Self::Pred, b: Self::Pred) -> Self::Pred { a && b }
    fn selp_u32(&self, t: Self::U32, f: Self::U32, p: Self::Pred) -> Self::U32 {
        self.alloc_reg(if p { self.read_u32(t) } else { self.read_u32(f) })
    }
    fn selp_f32(&self, t: Self::F32, f: Self::F32, p: Self::Pred) -> Self::F32 { if p { t } else { f } }
    fn if_else<F1, F2>(&self, pred: Self::Pred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        if pred { then_fn(self) } else { else_fn(self) }
    }
    fn for_loop_u32<F>(&self, init: Self::U32, limit: Self::U32, _step: Self::U32, _unroll: Option<u32>, body: F) -> Result<(), String>
    where
        F: FnOnce(&Self, Self::U32) -> Result<(), String>,
    {
        if self.read_u32(init) < self.read_u32(limit) {
            body(self, init)?;
        }
        Ok(())
    }
    fn while_loop<FC, FB>(&self, _cond: FC, _body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<Self::Pred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        Ok(())
    }
    fn add_base_u64(&self, base: Self::U64, byte_delta: Self::U64) -> Self::U64 { base.wrapping_add(byte_delta) }
    fn ld_global_v4_u32(&self, _window: Window16B<Self::U64, Self::U32>, _streaming: bool) -> [Self::U32; 4] {
        [self.alloc_reg(0), self.alloc_reg(0), self.alloc_reg(0), self.alloc_reg(0)]
    }
    fn ld_global_u8(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::U32 { self.alloc_reg(0) }
    fn st_global_u8(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32) {}
    fn ld_global_u16(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::U16 { 0 }
    fn st_global_u16(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U16) {}
    fn ld_global_u32(&self, _base: Self::U64, _byte_offset: Self::U32, _streaming: bool) -> Self::U32 { self.alloc_reg(0) }
    fn st_global_u32(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32) {}
    fn ld_global_f32(&self, _base: Self::U64, _byte_offset: Self::U32) -> Self::F32 { 0.0 }
    fn st_global_f32(&self, _base: Self::U64, _byte_offset: Self::U32, _val: Self::F32) {}
    fn shared_alloc(&self, _name: &str, _align: u32, _bytes: u32) -> Self::U32 { self.alloc_reg(0) }
    fn ld_shared_u16(&self, _smem_offset: Self::U32) -> Result<Self::U16, String> { Ok(0) }
    fn st_shared_u16(&self, _smem_offset: Self::U32, _val: Self::U16) -> Result<(), String> { Ok(()) }
    fn ld_shared_u32(&self, smem_offset: Self::U32) -> Self::U32 {
        let off = self.read_u32(smem_offset);
        assert_eq!(off % 4, 0, "unaligned smem load at {off}");
        let val = {
            let mut s = self.state.borrow_mut();
            s.loads_executed.push(off);
            s.smem[(off / 4) as usize]
        };
        self.alloc_reg(val)
    }
    fn st_shared_u32(&self, smem_offset: Self::U32, val: Self::U32) {
        let off = self.read_u32(smem_offset);
        let v = self.read_u32(val);
        assert_eq!(off % 4, 0, "unaligned smem store at {off}");
        let mut s = self.state.borrow_mut();
        s.stores_executed.push((off, v));
        s.smem[(off / 4) as usize] = v;
    }
    fn ld_shared_f32(&self, _smem_offset: Self::U32) -> Self::F32 { 0.0 }
    fn st_shared_f32(&self, _smem_offset: Self::U32, _val: Self::F32) {}
    fn cp_async_g2s_16b(&self, _smem_offset: Self::U32, _window: Window16B<Self::U64, Self::U32>, _pred: Self::Pred) -> Result<(), String> { Ok(()) }
    fn cp_async_commit(&self) -> Result<(), String> { Ok(()) }
    fn cp_async_wait_group(&self, _max_pending: u32) -> Result<(), String> { Ok(()) }
    fn load_acquire_u32(&self, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32) -> Result<Self::U32, String> { Ok(self.alloc_reg(0)) }
    fn ld_const_u32_table(&self, _name: &str, _values: &[u32], _idx: Self::U32) -> Result<Self::U32, String> { Ok(self.alloc_reg(0)) }
    fn load_acquire_u64(&self, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32) -> Result<Self::U64, String> { Ok(0) }
    fn store_release_u64(&self, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U64) -> Result<(), String> { Ok(()) }
    fn atomic_rmw_u32(&self, _op: AtomicRmw, _scope: MemScope, _base: Self::U64, _byte_offset: Self::U32, _val: Self::U32, _cmp: Option<Self::U32>) -> Result<Self::U32, String> { Ok(self.alloc_reg(0)) }
    fn barrier_explicit(&self, _exec: ExecScope, _mem: MemScope, _order: MemOrder, _domain: MemDomain) {}
    fn subgroup_size(&self) -> u32 { 32 }
    fn tid_x(&self) -> Self::U32 { self.alloc_reg(0) }
    fn ctaid_x(&self) -> Self::U32 { self.alloc_reg(0) }
    fn ctaid_y(&self) -> Self::U32 { self.alloc_reg(0) }
    fn ctaid_z(&self) -> Self::U32 { self.alloc_reg(0) }
    fn shfl_bfly_f32(&self, val: Self::F32, _offset: u32) -> Self::F32 { val }
    fn shfl_bfly_f32_masked(&self, val: Self::F32, _offset: u32, _member_mask: u32) -> Self::F32 { val }
    fn shfl_idx_f32(&self, val: Self::F32, _src_lane: Self::U32) -> Self::F32 { val }
    fn ldmatrix_x4(&self, _smem_offset: Self::U32, _trans: bool) -> Result<[Self::U32; 4], String> { Err("unsupported".to_string()) }
    fn dp4a_s32(&self, _a: Self::U32, _b: Self::U32, acc: Self::S32) -> Result<Self::S32, String> { Ok(acc) }
    fn mma_zero(&self, _spec: &MatrixAtomSpec) -> Result<Self::MmaAcc, String> { Ok(0) }
    fn mma_step(&self, _spec: &MatrixAtomSpec, _a: &MmaOperand<Self>, _b: &MmaOperand<Self>, acc: Self::MmaAcc, _scales: Option<MmaScaleOperand<Self>>) -> Result<Self::MmaAcc, String> { Ok(acc) }
    fn mma_store_shared(&self, _spec: &MatrixAtomSpec, _acc: &Self::MmaAcc, _smem_offset: Self::U32, _row_stride_bytes: Self::U32) -> Result<(), String> { Ok(()) }
    fn mma_store_global_masked(&self, _spec: &MatrixAtomSpec, _acc: &Self::MmaAcc, _dst_base: Self::U64, _dst_byte_offset: Self::U32, _row_stride_bytes: Self::U64, _valid_m: Self::U32, _valid_n: Self::U32) -> Result<(), String> { Ok(()) }
}

#[test]
fn non_power_of_two_tail_predicated_store_and_load_never_clamps_or_clobbers() {
    // Non-power-of-two slot with count = 7 words (28 bytes), executed by 8 lanes (0..8):
    // - Lane 6 (index = count - 1) is the valid last lane carrying 0x6666_6666.
    // - Lane 7 (index = count = 7) is a poisoned inactive lane carrying 0xDEAD_BEEF.
    let sim = SimulatingRegBuilder::new(32);
    let layout = LaunchLocalSmemLayout {
        total_smem_bytes: 32,
        allocations: vec![LocalTempAllocation {
            id: "tail7".to_string(),
            byte_offset: 0,
            byte_len: 28,
            align_bytes: 16,
            participant: ParticipantKind::CrossLaneCollective,
        }],
    };
    let fences = vec![DerivedFence {
        after_phase: 0,
        before_phase: 1,
        scope: DerivedFenceScope::Threadgroup,
        reason: "tail7 store -> load".to_string(),
    }];
    let mut arena = PlannedSmemArena::from_layout(&sim, &layout, &fences).unwrap();
    let slot = arena.take_slot_by_id("tail7").unwrap();
    arena.begin_write(&slot, 0).unwrap();

    // Execute predicated stores across all 8 lanes (even passing `in_bounds_pred = true`
    // for lane 7 to prove the emitted `index < count` guard still protects word 6!).
    let count = 7u32;
    for lane in 0..8u32 {
        let idx_reg = sim.const_u32(lane);
        let val = if lane == 7 {
            0xDEAD_BEEFu32
        } else {
            0x1111_1111u32 * (lane + 1)
        };
        let val_reg = sim.const_u32(val);
        let offset = SlotOffset::bounded_strided(
            0,
            BoundedSlotIndex::from_runtime_pred(idx_reg, true),
            4,
            count,
        );
        arena.st_slot_u32(&slot, offset, val_reg).unwrap();
    }

    // Zero min_u32 clamping calls; exactly 7 stores (lanes 0..7); lane 6 is intact and NOT 0xDEAD_BEEF.
    assert_eq!(sim.state.borrow().min_u32_calls, 0);
    assert_eq!(sim.state.borrow().stores_executed.len(), 7);
    assert_eq!(sim.state.borrow().smem[6], 0x7777_7777);
    assert_ne!(sim.state.borrow().smem[6], 0xDEAD_BEEF);

    // Finish write + handoff barrier, then execute predicated loads across all 8 lanes.
    arena.finish_write(&slot).unwrap();
    let mut tokens = arena.handoff_phase(&[&slot], 0, 1).unwrap();
    let tok = tokens.pop().unwrap();

    let identity_val = 0x1D1E_7171u32;
    let mut loaded_lanes = Vec::with_capacity(8);
    for lane in 0..8u32 {
        let idx_reg = sim.const_u32(lane);
        let id_reg = sim.const_u32(identity_val);
        let offset = SlotOffset::predicated_strided(0, idx_reg, lane < count, 4, count);
        let out_reg = arena
            .ld_slot_u32_predicated(&slot, &tok, offset, id_reg)
            .unwrap();
        loaded_lanes.push(sim.read_u32(out_reg));
    }

    assert_eq!(sim.state.borrow().min_u32_calls, 0);
    assert_eq!(sim.state.borrow().loads_executed.len(), 7);
    for lane in 0..7usize {
        assert_eq!(loaded_lanes[lane], 0x1111_1111u32 * (lane as u32 + 1));
    }
    // Inactive lane 7 receives explicit identity fill without touching SMEM or skipping collectives.
    assert_eq!(loaded_lanes[7], identity_val);

    // Verify PTX codegen emits `setp.lt.u32` (predicated guard) and NEVER `min.u32` clamp.
    let ptx = PtxEmitter::new(PtxTarget::SM86, "test_tail7_ptx", DirectLaunchAbi::new(1, 0));
    let mut ptx_arena = PlannedSmemArena::from_layout(&ptx, &layout, &fences).unwrap();
    let ptx_slot = ptx_arena.take_slot_by_id("tail7").unwrap();
    ptx_arena.begin_write(&ptx_slot, 0).unwrap();
    let tid = ptx.tid_x();
    let pred = ptx.cmp_u32(SimtCmp::Lt, tid, ptx.const_u32(count));
    ptx_arena
        .st_slot_u32(
            &ptx_slot,
            SlotOffset::predicated_strided(0, tid, pred, 4, count),
            ptx.const_u32(0x1234),
        )
        .unwrap();
    ptx_arena.finish_write(&ptx_slot).unwrap();
    let ptx_tok = ptx_arena.handoff_phase(&[&ptx_slot], 0, 1).unwrap().pop().unwrap();
    let _ = ptx_arena
        .ld_slot_u32_predicated(
            &ptx_slot,
            &ptx_tok,
            SlotOffset::predicated_strided(0, tid, pred, 4, count),
            ptx.const_u32(0),
        )
        .unwrap();
    let module = ptx.try_finish_module().expect("valid PTX module");
    assert!(
        module.ptx.contains("setp.lt.u32"),
        "expected predicated bounds check in PTX:\n{}",
        module.ptx
    );
    assert!(
        !module.ptx.contains("min.u32"),
        "SlotOffset must NEVER emit min.u32 clamping:\n{}",
        module.ptx
    );
}

#[test]
fn async_write_completion_is_separate_from_handoff_barrier_and_tracks_generations() {
    let b = RecordingBuilder::new(true);
    let layout = LaunchLocalSmemLayout {
        total_smem_bytes: 512,
        allocations: vec![
            LocalTempAllocation {
                id: "stage_0".to_string(),
                byte_offset: 0,
                byte_len: 256,
                align_bytes: 16,
                participant: ParticipantKind::CrossLaneCollective,
            },
            LocalTempAllocation {
                id: "stage_1".to_string(),
                byte_offset: 256,
                byte_len: 256,
                align_bytes: 16,
                participant: ParticipantKind::CrossLaneCollective,
            },
        ],
    };
    let fences = vec![
        DerivedFence {
            after_phase: 0,
            before_phase: 1,
            scope: DerivedFenceScope::Threadgroup,
            reason: "stage_0 async -> consumer".to_string(),
        },
        DerivedFence {
            after_phase: 2,
            before_phase: 3,
            scope: DerivedFenceScope::Threadgroup,
            reason: "stage_1 async -> consumer".to_string(),
        },
    ];
    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();
    let stage0 = arena.take_slot_by_id("stage_0").unwrap();
    let stage1 = arena.take_slot_by_id("stage_1").unwrap();

    let win0 = Window16B::new(0x1000u64, 0u32, Window16BProof::from_alignment_and_live_bytes(16, 16, 0, 16).unwrap());
    let win1 = Window16B::new(0x2000u64, 0u32, Window16BProof::from_alignment_and_live_bytes(16, 16, 0, 16).unwrap());

    // Committing an empty async group fails closed.
    assert!(arena.commit_async_group().is_err());

    // 1. Issue async copy into stage_0 (phase 0).
    arena.begin_write(&stage0, 0).unwrap();
    arena
        .cp_async_slot_16b(
            &stage0,
            SlotOffset::static_bytes(0),
            win0,
            AsyncCopySourceMask::Unconditional,
        )
        .unwrap();

    // Cannot finish_write or handoff_phase while cp_async is uncommitted.
    assert!(arena.finish_write(&stage0).is_err());
    assert!(arena.handoff_phase(&[&stage0], 0, 1).is_err());
    assert_eq!(arena.emitted_fence_count(), 0);

    // Commit group 1 (g1) and mark stage_0 write-complete.
    let g1 = arena.commit_async_group().unwrap();
    assert_eq!(g1.group_id(), 1);
    assert_eq!(arena.pending_async_group_count(), 1);
    assert!(!arena.is_async_group_complete(&g1).unwrap());

    // finish_write marks WriteComplete WITHOUT emitting the consumer handoff barrier.
    arena.finish_write(&stage0).unwrap();
    assert_eq!(
        arena.slot_state(&stage0).unwrap(),
        SlotLifecycleState::WriteComplete { producer_phase: 0 }
    );
    assert_eq!(arena.emitted_fence_count(), 0);

    // 2. Issue async copy into stage_1 (phase 2), commit group 2 (g2), finish_write.
    arena.begin_write(&stage1, 2).unwrap();
    arena
        .cp_async_slot_16b(
            &stage1,
            SlotOffset::static_bytes(0),
            win1,
            AsyncCopySourceMask::Unconditional,
        )
        .unwrap();
    let g2 = arena.commit_async_group().unwrap();
    assert_eq!(g2.group_id(), 2);
    assert_eq!(arena.pending_async_group_count(), 2);
    assert!(!arena.is_async_group_complete(&g2).unwrap());

    arena.finish_write(&stage1).unwrap();
    assert_eq!(arena.emitted_fence_count(), 0);

    // Neither stage can publish Ready / emit handoff barrier while its async group is pending.
    assert!(arena.handoff_phase(&[&stage0], 0, 1).is_err());
    assert!(arena.handoff_phase(&[&stage1], 2, 3).is_err());
    assert!(arena.emit_planned_fence(0, 1).is_err());
    assert_eq!(arena.emitted_fence_count(), 0);

    // 3. Drain oldest group via wait_async_group(1) -> completes g1 ONLY; g2 remains pending.
    let drained1 = arena.wait_async_group(1).unwrap();
    assert_eq!(drained1, vec![1]);
    assert!(arena.is_async_group_complete(&g1).unwrap());
    assert!(!arena.is_async_group_complete(&g2).unwrap());
    assert_eq!(arena.pending_async_group_count(), 1);

    // Reject handoff_phase for the WRONG (still-pending) generation g2 (stage_1)!
    assert!(
        arena.handoff_phase(&[&stage1], 2, 3).is_err(),
        "handoff_phase must reject stage_1 while its async group g2 is still pending"
    );
    assert_eq!(arena.emitted_fence_count(), 0);

    // stage_0 (whose group g1 completed) CAN now hand off and emit barrier (0 -> 1).
    let tok0 = arena.handoff_phase(&[&stage0], 0, 1).unwrap().pop().unwrap();
    assert_eq!(tok0.phase_id(), 1);
    assert_eq!(arena.emitted_fence_count(), 1);

    // 4. Drain remaining group via wait_async_group(0) -> completes g2.
    let drained2 = arena.wait_async_group(0).unwrap();
    assert_eq!(drained2, vec![2]);
    assert!(arena.is_async_group_complete(&g2).unwrap());
    assert_eq!(arena.pending_async_group_count(), 0);

    // Now stage_1 CAN hand off and emit barrier (2 -> 3).
    let tok1 = arena.handoff_phase(&[&stage1], 2, 3).unwrap().pop().unwrap();
    assert_eq!(tok1.phase_id(), 3);
    assert_eq!(arena.emitted_fence_count(), 2);

    assert_eq!(b.state.borrow().cp_async_commits, 2);
    assert_eq!(b.state.borrow().cp_async_waits, vec![1, 0]);

    // Verify real PTX emits cp.async.commit_group and cp.async.wait_group before bar.sync.
    let ptx = PtxEmitter::new(PtxTarget::SM86, "test_async_pipe", DirectLaunchAbi::new(1, 0));
    let mut ptx_arena = PlannedSmemArena::from_layout(&ptx, &layout, &fences).unwrap();
    let p_s0 = ptx_arena.take_slot_by_id("stage_0").unwrap();
    ptx_arena.begin_write(&p_s0, 0).unwrap();
    let p_win = Window16B::new(
        ptx.load_buf_base(0),
        ptx.const_u32(0),
        Window16BProof::from_alignment_and_live_bytes(16, 16, 0, 16).unwrap(),
    );
    ptx_arena
        .cp_async_slot_16b(
            &p_s0,
            SlotOffset::static_bytes(0),
            p_win,
            AsyncCopySourceMask::Unconditional,
        )
        .unwrap();
    let _ = ptx_arena.commit_async_group().unwrap();
    ptx_arena.finish_write(&p_s0).unwrap();
    ptx_arena.wait_async_group(0).unwrap();
    let _ = ptx_arena.handoff_phase(&[&p_s0], 0, 1).unwrap();
    let module = ptx.try_finish_module().expect("valid PTX module");
    let commit_pos = module
        .ptx
        .find("cp.async.commit_group")
        .expect("missing cp.async.commit_group");
    let wait_pos = module
        .ptx
        .find("cp.async.wait_group 0")
        .expect("missing cp.async.wait_group 0");
    let bar_pos = module.ptx.find("bar.sync").expect("missing bar.sync");
    assert!(commit_pos < wait_pos && wait_pos < bar_pos);
}

#[test]
fn cp_async_distinguishes_source_masked_zerofill_from_out_of_domain_dest() {
    let b = RecordingBuilder::new(true);
    let layout = LaunchLocalSmemLayout {
        total_smem_bytes: 64,
        allocations: vec![LocalTempAllocation {
            id: "tile64".to_string(),
            byte_offset: 0,
            byte_len: 64,
            align_bytes: 16,
            participant: ParticipantKind::CrossLaneCollective,
        }],
    };
    let fences = vec![DerivedFence {
        after_phase: 0,
        before_phase: 1,
        scope: DerivedFenceScope::Threadgroup,
        reason: "async -> read".to_string(),
    }];
    let mut arena = PlannedSmemArena::from_layout(&b, &layout, &fences).unwrap();
    let slot = arena.take_slot_by_id("tile64").unwrap();
    arena.begin_write(&slot, 0).unwrap();

    let win = Window16B::new(0x4000u64, 0u32, Window16BProof::from_alignment_and_live_bytes(16, 16, 0, 16).unwrap());

    // Case 1: Owned, in-domain destination (domain-minted index = 2 < 4) with
    // source-masked zero-fill (`src_in_bounds = false`).
    // cp.async IS issued at owned offset 32 with pred = false (PTX zero-fills owned dest).
    let dom2_of_4 = arena.const_domain_index(2, 4).unwrap();
    arena
        .cp_async_slot_16b(
            &slot,
            SlotOffset::domain_strided(0, dom2_of_4, 16, 4),
            win,
            AsyncCopySourceMask::ZeroFillOwnedDestWhenFalse {
                src_in_bounds: false,
            },
        )
        .unwrap();
    assert_eq!(b.state.borrow().cp_async_issues, vec![(32, false)]);

    // Case 2: Out-of-domain destination (RuntimeRangeProof, index = 4 >= count = 4).
    // Even with `in_bounds_pred = true`, cp.async MUST NOT be issued at all (neither
    // clamped onto element 3 nor issued with pred = false which would zero-fill an
    // unowned address!).
    arena
        .cp_async_slot_16b(
            &slot,
            SlotOffset::predicated_strided(0, 4, true, 16, 4),
            win,
            AsyncCopySourceMask::Unconditional,
        )
        .unwrap();
    assert_eq!(b.state.borrow().cp_async_issues, vec![(32, false)]);
    assert_eq!(b.state.borrow().min_u32_calls, 0);

    // Case 3: In-domain predicated destination (index = 3 < 4, in_bounds_pred = true)
    // with source-masked zero-fill (`src_in_bounds = false`) -> issues at offset 48
    // with pred = false.
    arena
        .cp_async_slot_16b(
            &slot,
            SlotOffset::predicated_strided(0, 3, true, 16, 4),
            win,
            AsyncCopySourceMask::ZeroFillOwnedDestWhenFalse {
                src_in_bounds: false,
            },
        )
        .unwrap();
    assert_eq!(b.state.borrow().cp_async_issues, vec![(32, false), (48, false)]);
    assert_eq!(b.state.borrow().min_u32_calls, 0);
}

#[test]
fn count_8_index_8_cannot_forge_domain_and_predicated_never_writes_byte_32_or_clobbers_28() {
    // Negative witness for Astra `mfrskw`:
    // 32-byte slot (`count = 8` words at byte offsets 0, 4, ..., 28).
    // 1. An arbitrary `const_u32(8)` CANNOT forge a `DomainInduction` with `domain_extent = 8`.
    // 2. `for_bounded_domain(9, ...)` fails closed against `count = 8` (`domain_extent > count`).
    // 3. `cta_tid_x_domain()` fails closed without `with_cta_threads_x`, and fails closed when
    //    `cta_threads_x > count`.
    // 4. Passing generic SSA `const_u32(8)` via `RuntimeRangeProof` (even with
    //    `in_bounds_pred = true`) emits `index < 8` (= false), does NOT write byte 32,
    //    and does NOT clamp/clobber byte 28 (word 7).
    let sim = SimulatingRegBuilder::new(32);
    let layout = LaunchLocalSmemLayout {
        total_smem_bytes: 32,
        allocations: vec![LocalTempAllocation {
            id: "words8".to_string(),
            byte_offset: 0,
            byte_len: 32,
            align_bytes: 16,
            participant: ParticipantKind::CrossLaneCollective,
        }],
    };
    let fences = vec![DerivedFence {
        after_phase: 0,
        before_phase: 1,
        scope: DerivedFenceScope::Threadgroup,
        reason: "words8 write -> read".to_string(),
    }];

    // Unconfigured CTA threads fails closed.
    let mut arena = PlannedSmemArena::from_layout(&sim, &layout, &fences).unwrap();
    assert!(arena.cta_tid_x_domain().is_err());
    let slot = arena.take_slot_by_id("words8").unwrap();
    arena.begin_write(&slot, 0).unwrap();

    // Forging count = 8, index = 8 via const_domain_index fails closed.
    assert!(arena.const_domain_index(8, 8).is_err());
    assert!(arena.const_domain_index(0, 0).is_err());

    // Zero-extent loop fails closed.
    assert!(arena
        .for_bounded_domain(0, None, |_a, _iv| Ok(()))
        .is_err());

    // Loop with domain_extent = 9 > count = 8 fails closed inside body.
    assert!(arena
        .for_bounded_domain(9, None, |a, iv| {
            let v = sim.const_u32(0xBAD);
            a.st_slot_u32(&slot, SlotOffset::domain_strided(0, iv, 4, 8), v)
        })
        .is_err());

    // Cross-arena DomainInduction fails closed.
    let other_arena = PlannedSmemArena::from_layout(&sim, &layout, &fences).unwrap();
    let foreign_iv: DomainInduction<SimRegU32> = other_arena.const_domain_index(0, 8).unwrap();
    assert!(arena
        .st_slot_u32(
            &slot,
            SlotOffset::domain_strided(0, foreign_iv, 4, 8),
            sim.const_u32(1)
        )
        .is_err());

    // Valid word 7 (byte offset 28) written via verified domain index 7 < 8.
    let dom7 = arena.const_domain_index(7, 8).unwrap();
    arena
        .st_slot_u32(
            &slot,
            SlotOffset::domain_strided(0, dom7, 4, 8),
            sim.const_u32(0x7777_7777),
        )
        .unwrap();
    assert_eq!(sim.state.borrow().smem[7], 0x7777_7777);
    let stores_before = sim.state.borrow().stores_executed.len();

    // Generic SSA `const_u32(8)` MUST go through RuntimeRangeProof:
    // even with caller `in_bounds_pred = true`, `8 < 8` is false so it NEVER writes
    // byte 32 (would panic on 32B SMEM array!) and NEVER clobbers byte 28!
    let idx8 = sim.const_u32(8);
    arena
        .st_slot_u32(
            &slot,
            SlotOffset::predicated_strided(0, idx8, true, 4, 8),
            sim.const_u32(0xDEAD_BEEF),
        )
        .unwrap();
    assert_eq!(sim.state.borrow().stores_executed.len(), stores_before);
    assert_eq!(sim.state.borrow().smem[7], 0x7777_7777);
    assert_eq!(sim.state.borrow().min_u32_calls, 0);

    // Valid bounded loop `for_bounded_domain(8, ...)` succeeds with zero min_u32 clamp.
    arena
        .for_bounded_domain(8, None, |a, iv| {
            assert_eq!(iv.domain_extent(), 8);
            let v = sim.const_u32(0x1010_1010);
            a.st_slot_u32(&slot, SlotOffset::domain_strided(0, iv, 4, 8), v)
        })
        .unwrap();
    assert_eq!(sim.state.borrow().smem[0], 0x1010_1010);
    assert_eq!(sim.state.borrow().smem[7], 0x7777_7777);
    assert_eq!(sim.state.borrow().min_u32_calls, 0);

    // Predicated load with index = 8 returns explicit identity fill without touching SMEM.
    arena.finish_write(&slot).unwrap();
    let tok = arena.handoff_phase(&[&slot], 0, 1).unwrap().pop().unwrap();
    let loads_before = sim.state.borrow().loads_executed.len();
    let out = arena
        .ld_slot_u32_predicated(
            &slot,
            &tok,
            SlotOffset::predicated_strided(0, idx8, true, 4, 8),
            sim.const_u32(0xCAFE_BABE),
        )
        .unwrap();
    assert_eq!(sim.read_u32(out), 0xCAFE_BABE);
    assert_eq!(sim.state.borrow().loads_executed.len(), loads_before);

    // Configured CTA threads_x = 8 succeeds for count = 8 and fails closed for count = 7.
    let mut cta_arena = PlannedSmemArena::from_layout(&sim, &layout, &fences)
        .unwrap()
        .with_cta_threads_x(8)
        .unwrap();
    let cta_slot = cta_arena.take_slot_by_id("words8").unwrap();
    cta_arena.begin_write(&cta_slot, 0).unwrap();
    let tid_dom = cta_arena.cta_tid_x_domain().unwrap();
    assert_eq!(tid_dom.domain_extent(), 8);
    assert!(cta_arena
        .st_slot_u32(
            &cta_slot,
            SlotOffset::domain_strided(0, tid_dom, 4, 8),
            sim.const_u32(0x55),
        )
        .is_ok());
    assert!(cta_arena
        .st_slot_u32(
            &cta_slot,
            SlotOffset::domain_strided(0, tid_dom, 4, 7),
            sim.const_u32(0x55),
        )
        .is_err());

    // PTX verification: for_bounded_domain(8, ...) emits loop with setp.lt.u32 and ZERO min.u32.
    let ptx = PtxEmitter::new(PtxTarget::SM86, "test_bounded_domain_ptx", DirectLaunchAbi::new(1, 0));
    let mut ptx_arena = PlannedSmemArena::from_layout(&ptx, &layout, &fences).unwrap();
    let ptx_slot = ptx_arena.take_slot_by_id("words8").unwrap();
    ptx_arena.begin_write(&ptx_slot, 0).unwrap();
    ptx_arena
        .for_bounded_domain(8, None, |a, iv| {
            a.st_slot_u32(
                &ptx_slot,
                SlotOffset::domain_strided(0, iv, 4, 8),
                ptx.const_u32(0x42),
            )
        })
        .unwrap();
    let module = ptx.try_finish_module().expect("valid PTX module");
    assert!(
        module.ptx.contains("setp.ge.u32") && module.ptx.contains("L_for_head_0:"),
        "expected bounded loop header in PTX:\n{}",
        module.ptx
    );
    assert!(
        !module.ptx.contains("min.u32"),
        "domain_strided must NEVER emit min.u32:\n{}",
        module.ptx
    );
}

mod repeated_names {
    use super::*;
    use seismic_loop_ir::SymExpr;
    use seismic_schedule::{
        planner::{CandidateEligibility, EventDemand, PhysicalCandidateSpec},
        planning::{partition::RegionAlternative, providers::{
            ContinuationSignature, EffectBarrierContract, ExecutableAlternative,
            ExecutionPhaseSpec, FrontierAlternative, LaunchScratch,
            RegionCompositePayload, TypedOpExecutionPayload,
        }},
        scratch::{LocalTempRequest, ValueReplicationScope, solve_launch_local_layout},
    };
    use std::collections::{BTreeMap, HashMap};

    const NAMES: [&str; 3] = ["tile", "partial", "result"];
    type Edge = (u32, u32);
    type Fences = BTreeMap<Edge, bool>; // true denotes a CTA barrier

    // Independently enumerate all aligned layouts within the sum of the
    // three lengths. Compare the optimum, allowing every equally short map.
    fn layouts(req: &[LocalTempRequest]) -> Vec<[u32; 3]> {
        let words = |i: usize| match req[i].extents[0] {
            SymExpr::Const(n) => n as u32, _ => unreachable!(),
        };
        let mut best = words(0) + words(1) + words(2);
        let mut allowed = Vec::new();
        for a in 0..=best - words(0) {
            for b in 0..=best - words(1) {
                for c in 0..=best - words(2) {
                    let bases = [a, b, c];
                    let high = (0..3).map(|i| bases[i] + words(i)).max().unwrap();
                    if high > best { continue; }
                    if (0..3).any(|i| (0..i).any(|j| {
                        let (x, y) = req[i].live_interval;
                        let (u, v) = req[j].live_interval;
                        x <= v && u <= y && bases[i] < bases[j] + words(j)
                            && bases[j] < bases[i] + words(i)
                    })) { continue; }
                    if high < best { best = high; allowed.clear(); }
                    allowed.push(bases.map(|b| b * 4));
                }
            }
        }
        allowed
    }

    fn launch(intervals: [(u32, u32); 3], sizes: usize, scopes: usize) -> LaunchScratch {
        let req: Vec<_> = (0..3).map(|i| LocalTempRequest {
            id: NAMES[i].into(), owner_origin: "projection".into(),
            scope: if scopes & (1 << i) == 0 { ValueReplicationScope::Lane }
                else { ValueReplicationScope::Cta },
            elem_bytes: 4, align_bytes: 4,
            extents: vec![SymExpr::Const(1 + ((sizes >> i) & 1) as i64)],
            live_interval: intervals[i],
            participant: ParticipantKind::CrossLaneCollective,
            phase_deps: Vec::new(),
        }).collect();
        let solved = solve_launch_local_layout(&req, 24, &|_| None).unwrap();
        let slots = &solved.layout.allocations;
        let bases = std::array::from_fn(|i| slots[i].byte_offset);
        assert!(layouts(&req).contains(&bases), "{req:?} {bases:?}");
        assert_eq!(solved.layout.total_smem_bytes,
            slots.iter().map(|s| s.byte_offset + s.byte_len).max().unwrap());

        // Even phase numbers publish, odd numbers consume. Publication
        // edges belong to the operation. The packer adds all reuse edges.
        let mut publication = Fences::new();
        let mut reuse = Fences::new();
        for (i, slot) in slots.iter().enumerate() {
            assert_eq!(slot.id, NAMES[i]);
            assert_eq!(slot.byte_len, 4 + 4 * ((sizes >> i) & 1) as u32);
            *publication.entry(intervals[i]).or_default() |= scopes & (1 << i) != 0;
            for (j, next) in slots.iter().enumerate() {
                if intervals[i].1 < intervals[j].0
                    && slot.byte_offset < next.byte_offset + next.byte_len
                    && next.byte_offset < slot.byte_offset + slot.byte_len
                {
                    *reuse.entry((intervals[i].1, intervals[j].0)).or_default()
                        |= scopes & ((1 << i) | (1 << j)) != 0;
                }
            }
        }
        let mut fences = solved.derived_fences;
        assert_eq!(fences.len(), reuse.len());
        for f in &fences {
            let cta = reuse.remove(&(f.after_phase, f.before_phase)).unwrap();
            assert_eq!(f.scope, scope(cta));
        }
        fences.extend(publication.into_iter().map(|((after_phase, before_phase), cta)| DerivedFence {
            after_phase, before_phase, scope: scope(cta), reason: "publication".into(),
        }));
        LaunchScratch { local_temps: req, layout: solved.layout, derived_fences: fences }
    }

    fn scope(cta: bool) -> DerivedFenceScope {
        if cta { DerivedFenceScope::Threadgroup } else { DerivedFenceScope::Subgroup }
    }

    fn compose(pair: &[LaunchScratch; 2]) -> RegionAlternative {
        let specs = std::array::from_fn::<_, 2, _>(|i| PhysicalCandidateSpec {
            id: format!("launch{i}"), block_threads: 64, subgroup_width: 32,
            estimated_grid: [1; 3], smem_bytes: pair[i].layout.total_smem_bytes,
            regs_per_thread: 8, union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::zero(), link_us: 0.,
            global_bytes: 0, l2_bytes: 0, repeated_read_bytes: 0,
            instruction_demand: Default::default(), workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(pair[i].derived_fences.iter()
                .filter(|f| f.scope == DerivedFenceScope::Threadgroup).count() as _),
            launch_count: 1,
        });
        let mut phases = Vec::new();
        for (i, spec) in specs.iter().enumerate() {
            for phase_index in 0..6 {
                phases.push(ExecutionPhaseSpec { launch_index: i as u32, phase_index,
                    diagnostic_label: "stage", launch_spec: (phase_index == 0).then(|| spec.clone()) });
            }
        }
        let alternative = ExecutableAlternative {
            payload: TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
                node_indices: vec![0], is_horizontal_sibling: false, equal_col_extent: false,
            }),
            diagnostic_label: "two arenas", phases, selected_planes: vec![],
            local_temps: pair.iter().flat_map(|p| p.local_temps.iter().cloned()).collect(),
            eligibility: CandidateEligibility::generic(), proof_obligations: vec![],
            bind_requirements: vec![], physical_spec: specs[0].clone(),
        };
        let mut record = FrontierAlternative::new(
            alternative, Default::default(), vec![],
            ContinuationSignature::global_row_major(None, 16, &CandidateEligibility::generic()),
            EffectBarrierContract::from_fences(&[], false, false), 0.,
        );
        record.launch_scratch = pair.to_vec();
        RegionAlternative::from_frontier_alternative(record)
    }

    #[derive(Debug, PartialEq, Eq)]
    enum Event { Write(u32), Read(u32), Barrier(bool) }

    // Decode the constant shared-address subprogram from final PTX rather
    // than treating successful handle lookup as proof of the emitted offset.
    fn decode(ptx: &str) -> Vec<Event> {
        let mut values = HashMap::new();
        let mut trace = Vec::new();
        for line in ptx.lines() {
            let fields: Vec<_> = line.split([' ', '\t', ',', ';', '[', ']'])
                .filter(|s| !s.is_empty()).collect();
            match fields.as_slice() {
                ["mov.u32", dst, "planned_smem_arena"] => { values.insert(*dst, 0u32); }
                ["mov.u32", dst, n] if n.starts_with("0x") => {
                    values.insert(*dst, u32::from_str_radix(&n[2..], 16).unwrap());
                }
                ["add.u32", dst, lhs, rhs] => { values.insert(*dst, values[*lhs] + values[*rhs]); }
                ["st.shared.u32", addr, _] => trace.push(Event::Write(values[*addr])),
                ["ld.shared.u32", _, addr] => trace.push(Event::Read(values[*addr])),
                ["bar.sync", "0"] => trace.push(Event::Barrier(true)),
                ["bar.warp.sync", _] => trace.push(Event::Barrier(false)),
                _ => {}
            }
        }
        trace
    }

    fn check(pair: [LaunchScratch; 2]) {
        let region = compose(&pair);
        assert_eq!(region.launch_units.len(), 2);
        for (idx, unit) in region.launch_units.iter().enumerate() {
            let expected = &pair[idx];
            assert_eq!(unit.launch_index as usize, idx);
            assert_eq!(unit.local_temps, expected.local_temps);
            assert_eq!(unit.local_layout, expected.layout);
            assert_eq!(unit.derived_fences, expected.derived_fences);
            let ptx = PtxEmitter::new(PtxTarget::SM86, "projection", DirectLaunchAbi::new(1, 0));
            let mut arena = PlannedSmemArena::from_layout(
                &ptx, &unit.local_layout, &unit.derived_fences,
            ).unwrap();
            let slots = NAMES.map(|name| arena.take_slot_by_id(name).unwrap());
            let active = |i: usize| expected.local_temps[i].live_interval;
            let span = |i: usize| &expected.layout.allocations[i];
            let mut trace = Vec::new();
            let mut retired = [false; 3];
            for phase in 0..6 {
                for edge in expected.derived_fences.iter().filter(|e| e.before_phase == phase) {
                    let prev = edge.after_phase;
                    if phase % 2 == 0 {
                        let mut done = Vec::new();
                        for i in 0..3 {
                            if active(i).1 == prev && !retired[i] && (0..3).any(|j|
                                active(j).0 == phase && span(i).byte_offset < span(j).byte_offset + span(j).byte_len
                                && span(j).byte_offset < span(i).byte_offset + span(i).byte_len)
                            {
                                done.push(&slots[i]);
                                retired[i] = true;
                            }
                        }
                        if done.is_empty() {
                            arena.emit_planned_fence(prev, phase).unwrap();
                        } else {
                            arena.handoff_reuse(&done, prev, phase).unwrap();
                        }
                        trace.push(Event::Barrier(edge.scope == DerivedFenceScope::Threadgroup));
                    } else {
                        let group: Vec<_> = (0..3).filter(|&i| active(i) == (prev, phase)).collect();
                        let handles: Vec<_> = group.iter().map(|&i| &slots[i]).collect();
                        let tokens = arena.handoff_phase(&handles, prev, phase).unwrap();
                        trace.push(Event::Barrier(edge.scope == DerivedFenceScope::Threadgroup));
                        for (i, token) in group.into_iter().zip(tokens) {
                            for byte in (0..span(i).byte_len).step_by(4) {
                                arena.ld_slot_u32(&slots[i], &token, SlotOffset::static_bytes(byte)).unwrap();
                                trace.push(Event::Read(span(i).byte_offset + byte));
                            }
                            arena.mark_consumed(&slots[i], token).unwrap();
                        }
                    }
                }
                for i in (0..3).filter(|&i| active(i).0 == phase) {
                    arena.begin_write(&slots[i], phase).unwrap();
                    for byte in (0..span(i).byte_len).step_by(4) {
                        arena.st_slot_u32(&slots[i], SlotOffset::static_bytes(byte), ptx.const_u32(1)).unwrap();
                        trace.push(Event::Write(span(i).byte_offset + byte));
                    }
                    arena.finish_write(&slots[i]).unwrap();
                }
            }
            let source = ptx.try_finish_module().unwrap().ptx;
            assert_eq!(decode(&source), trace, "{expected:?}\n{source}");
        }
    }

    #[test]
    fn narrow_release_does_not_cover_later_cta_alias() {
        // The two later slots occupy disjoint halves of the earlier tile.
        // The first release covers only the subgroup. A barrier before
        // readers finish cannot protect the later cross-subgroup write.
        let plan = launch([(0, 1), (2, 5), (4, 5)], 1, 4);
        for early in [false, true] {
            let b = RecordingBuilder::new(false);
            let mut arena = PlannedSmemArena::from_layout(&b, &plan.layout, &plan.derived_fences).unwrap();
            let [tile, partial, result] = NAMES.map(|id| arena.take_slot_by_id(id).unwrap());
            arena.begin_write(&tile, 0).unwrap();
            let token = arena.complete_write(&tile, 1).unwrap();
            if early {
                arena.emit_planned_fence(1, 4).unwrap();
                arena.ld_slot_u32(&tile, &token, SlotOffset::static_bytes(4)).unwrap();
            }
            arena.mark_consumed(&tile, token).unwrap();
            arena.mark_reusable(&tile, 2).unwrap();
            arena.begin_write(&partial, 2).unwrap();
            assert!(arena.begin_write(&result, 4).is_err());
            assert!(arena.begin_write(&result, 5).is_err());
            if early { continue; }
            assert_eq!(arena.emit_planned_fence(1, 4).unwrap(), DerivedFenceScope::Threadgroup);
            arena.begin_write(&result, 4).unwrap();
        }
    }

    #[test]
    fn exhaustive_phase_alias_ptx() {
        // Every interval on three rounds, every one/two-word length, every
        // subgroup/CTA scope. Pair complements to repeat all names and phase
        // numbers in a second launch with different storage and fences.
        let intervals = [(0,1), (0,3), (0,5), (2,3), (2,5), (4,5)];
        for a in intervals {
            for b in intervals {
                for c in intervals {
                    for sizes in 0..4 {
                        for scopes in 0..8 {
                            check([launch([a,b,c], sizes, scopes), launch([c,a,b], sizes ^ 7, scopes ^ 7)]);
                        }
                    }
                }
            }
        }
    }
}
