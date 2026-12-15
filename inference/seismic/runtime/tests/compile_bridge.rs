//! Device discovery, target legality, and executable scratch layout invariants.
use seismic_codegen::lower::LoweringContext;
use seismic_lang::registry::{dense, BackendName};
use seismic_lang::types::DType;
use seismic_loop_ir::PrecisionContract;
use seismic_operand::recipe::{MatrixAtomSpec, MatrixElem, SubgroupContract};
use seismic_operand::{CpuArchKind, DeviceSpec, DialectVersionFloor, HostNode, PhysicalIdentity};
use seismic_runtime::compile_bridge::{
    cuda_device_spec_from_props, device_spec_from_topology, CompileBridgeError,
};
use seismic_topology::fixtures::recorded;

#[test]
fn target_from_topology_derives_limits_without_sku_tables() {
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = cuda_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cuda)
        .expect("rtx3090 fixture has CUDA executor");
    let cuda_spec = device_spec_from_topology(cuda_exec);
    assert!(cuda_spec.limits().max_threads_per_cta >= 1024);
    assert!(cuda_spec.limits().max_smem_bytes_per_cta >= 32 * 1024);
    assert_eq!(
        cuda_spec.capabilities().subgroup,
        SubgroupContract::GuaranteedFixed(32)
    );
    assert!(cuda_spec.limits().supports_in_dispatch_host_poll);
    assert!(matches!(
        cuda_spec.dialect_floor(),
        DialectVersionFloor::CudaPtx { .. }
    ));

    let metal_topo = recorded::m4_pro();
    let metal_exec = metal_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Metal)
        .expect("m4_pro fixture has Metal executor");
    let metal_spec = device_spec_from_topology(metal_exec);
    assert!(metal_spec.limits().max_threads_per_cta >= 1024);
    assert!(metal_spec.limits().max_smem_bytes_per_cta >= 32 * 1024);
    assert_eq!(
        metal_spec.capabilities().subgroup,
        SubgroupContract::GuaranteedFixed(32)
    );
    assert!(metal_spec.limits().supports_in_dispatch_host_poll);
    assert!(matches!(
        metal_spec.dialect_floor(),
        DialectVersionFloor::MetalMsl { .. }
    ));

    let vk_exec = cuda_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Vulkan)
        .expect("rtx3090 fixture has Vulkan executor");
    let vk_spec = device_spec_from_topology(vk_exec);
    assert!(vk_spec.limits().max_threads_per_cta >= 1024);
    assert!(vk_spec.limits().max_smem_bytes_per_cta >= 32 * 1024);
    assert!(!vk_spec.limits().supports_in_dispatch_host_poll);
    assert!(matches!(
        vk_spec.dialect_floor(),
        DialectVersionFloor::VulkanSpirv { .. }
    ));

    let cpu_exec = cuda_topo
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cpu)
        .expect("rtx3090 fixture has CPU executor");
    let cpu_spec = device_spec_from_topology(cpu_exec);
    assert!(cpu_spec.limits().max_threads_per_cta >= 1);
    assert_eq!(cpu_spec.capabilities().subgroup, SubgroupContract::NoSubgroup);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    assert_eq!(
        cpu_spec.cpu_simd_lanes(),
        Some(seismic_codegen::cpu::CpuTarget::from_device_spec(&cpu_spec).unwrap().simd_lanes)
    );
    assert!(matches!(
        cpu_spec.dialect_floor(),
        DialectVersionFloor::CpuIsa { .. }
    ));
}

#[test]
fn dag_scratch_plan_executable_mixed_fanout_per_cta_and_staging_spill() {
    use std::cell::RefCell;
    use std::collections::{HashMap, HashSet};

    use seismic_codegen::lower::lower_scheduled_kernel;
    use seismic_codegen::ptx::{PtxArch, PtxEmitter};
    use seismic_codegen::DirectLaunchAbi;
    use seismic_codegen::{AtomicRmw, KernelMeta, MemScope, SimtBuilder, SimtCmp};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{
        AxisId, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp, PureExpr,
        RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl, TensorId,
        TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_runtime::compile_bridge::plan_scratch_workspace_from_artifact;
    use seismic_schedule::{
        DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot, GroupLiveBoundary, PlanBuilder,
        PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph, ScheduledNode,
        ScheduledNodeKind, ScratchTier, ScratchValueKey, SharedSlot, StepEdgeKind, StepNode,
        ValFootprint, ValScratchAllocation, ValueReplicationScope, ValueResidency,
        GLOBAL_WORKSPACE_ALIGN, SHARED_SCRATCH_ALIGN,
    };

    /// Lightweight software `SimtBuilder` evaluator that executes lowered
    /// kernels CTA-by-CTA against real byte buffers and records every SMEM and
    /// global byte offset accessed.
    struct EvalState {
        buffers: Vec<Vec<u8>>,
        smem: Vec<u8>,
        staging_smem_bytes: u32,
        smem_cursor: u32,
        meta: Option<KernelMeta>,
        shared_allocs: Vec<(String, u32, u32)>,
        smem_writes: Vec<(u32, f32)>,
        smem_reads: Vec<(u32, f32)>,
        global_writes: Vec<(usize, u64, f32)>,
        global_reads: Vec<(usize, u64, f32)>,
    }

    struct SimtEval {
        ctaid_x: u32,
        state: RefCell<EvalState>,
    }

    impl SimtEval {
        fn new(
            ctaid_x: u32,
            buffers: Vec<Vec<u8>>,
            staging_smem_bytes: u32,
            max_smem: u32,
        ) -> Self {
            Self {
                ctaid_x,
                state: RefCell::new(EvalState {
                    buffers,
                    smem: vec![0u8; max_smem as usize],
                    staging_smem_bytes,
                    smem_cursor: staging_smem_bytes,
                    meta: None,
                    shared_allocs: Vec::new(),
                    smem_writes: Vec::new(),
                    smem_reads: Vec::new(),
                    global_writes: Vec::new(),
                    global_reads: Vec::new(),
                }),
            }
        }

        fn decode_ptr(ptr: u64) -> (usize, u64) {
            ((ptr >> 40) as usize, ptr & ((1u64 << 40) - 1))
        }

        fn encode_ptr(ord: usize, off: u64) -> u64 {
            ((ord as u64) << 40) | off
        }
    }

    impl SimtBuilder for SimtEval {
        type U16 = u16;
        type U32 = u32;
        type S32 = i32;
        type U64 = u64;
        type F32 = f32;
        type F16x2 = u32;
        type BF16x2 = u32;
        type Pred = bool;
        type MmaAcc = ();
        type MmaFrag = ();

        fn set_kernel_meta(&self, meta: KernelMeta) {
            self.state.borrow_mut().meta = Some(meta);
        }
        fn load_buf_base(&self, ordinal: usize) -> u64 {
            Self::encode_ptr(ordinal, 0)
        }
        fn load_param_u32(&self, _word_idx: usize) -> u32 {
            0
        }
        fn load_param_u64(&self, _word_idx: usize) -> u64 {
            0
        }
        fn load_param_f32(&self, _word_idx: usize) -> f32 {
            0.0
        }
        fn const_u32(&self, v: u32) -> u32 {
            v
        }
        fn const_s32(&self, v: i32) -> i32 {
            v
        }
        fn const_u64(&self, v: u64) -> u64 {
            v
        }
        fn const_f32(&self, v: f32) -> f32 {
            v
        }
        fn const_pred(&self, v: bool) -> bool {
            v
        }
        fn alloc_f32(&self, init: f32) -> f32 {
            init
        }
        fn assign_f32(&self, _dst: f32, _val: f32) {}
        fn alloc_f16x2(&self, init: u32) -> u32 {
            init
        }
        fn assign_f16x2(&self, _dst: u32, _val: u32) {}
        fn alloc_u32(&self, init: u32) -> u32 {
            init
        }
        fn assign_u32(&self, _dst: u32, _val: u32) {}
        fn alloc_u64(&self, init: u64) -> u64 {
            init
        }
        fn assign_u64(&self, _dst: u64, _val: u64) {}
        fn add_u32(&self, a: u32, b: u32) -> u32 {
            a.wrapping_add(b)
        }
        fn sub_u32(&self, a: u32, b: u32) -> u32 {
            a.wrapping_sub(b)
        }
        fn mul_u32(&self, a: u32, b: u32) -> u32 {
            a.wrapping_mul(b)
        }
        fn div_u32(&self, a: u32, b: u32) -> u32 {
            if b == 0 {
                0
            } else {
                a / b
            }
        }
        fn rem_u32(&self, a: u32, b: u32) -> u32 {
            if b == 0 {
                0
            } else {
                a % b
            }
        }
        fn rem_u64_u32(&self, lhs: u64, rhs: u32) -> u32 {
            (lhs % u64::from(rhs)) as u32
        }
        fn sub_u64(&self, a: u64, b: u64) -> u64 {
            a.wrapping_sub(b)
        }
        fn mul_u64(&self, a: u64, b: u64) -> u64 {
            a.wrapping_mul(b)
        }
        fn shr_u64(&self, a: u64, shift: u32) -> u64 {
            a >> (shift & 63)
        }
        fn div_u64(&self, a: u64, b: u64) -> u64 {
            a / b
        }
        fn rem_u64(&self, a: u64, b: u64) -> u64 {
            a % b
        }
        fn mul_wide_u32(&self, a: u32, b: u32) -> u64 {
            u64::from(a) * u64::from(b)
        }
        fn shl_u32(&self, a: u32, shift: u32) -> u32 {
            a << shift
        }
        fn shr_u32(&self, a: u32, shift: u32) -> u32 {
            a >> shift
        }
        fn shr_i32(&self, a: u32, shift: u32) -> u32 {
            ((a as i32).wrapping_shr(shift)) as u32
        }
        fn and_u32(&self, a: u32, b: u32) -> u32 {
            a & b
        }
        fn or_u32(&self, a: u32, b: u32) -> u32 {
            a | b
        }
        fn xor_u32(&self, a: u32, b: u32) -> u32 {
            a ^ b
        }
        fn not_u32(&self, a: u32) -> u32 {
            !a
        }
        fn min_u32(&self, a: u32, b: u32) -> u32 {
            a.min(b)
        }
        fn max_u32(&self, a: u32, b: u32) -> u32 {
            a.max(b)
        }
        fn min_i32(&self, a: u32, b: u32) -> u32 {
            (a as i32).min(b as i32) as u32
        }
        fn max_i32(&self, a: u32, b: u32) -> u32 {
            (a as i32).max(b as i32) as u32
        }
        fn lop3_u32(&self, _a: u32, _b: u32, _c: u32, _imm_lut: u8) -> u32 {
            unimplemented!()
        }
        fn prmt_u32(&self, _a: u32, _b: u32, _selector: u32) -> u32 {
            unimplemented!()
        }
        fn add_f32(&self, a: f32, b: f32) -> f32 {
            a + b
        }
        fn mul_f32(&self, a: f32, b: f32) -> f32 {
            a * b
        }
        fn sqrt_f32(&self, a: f32) -> f32 {
            a.sqrt()
        }
        fn div_f32(&self, a: f32, b: f32) -> f32 {
            a / b
        }
        fn fma_f32(&self, a: f32, b: f32, c: f32) -> f32 {
            a.mul_add(b, c)
        }
        fn max_f32(&self, a: f32, b: f32) -> f32 {
            a.max(b)
        }
        fn exp2_f32(&self, a: f32) -> f32 {
            a.exp2()
        }
        fn log_f32(&self, a: f32) -> f32 {
            a.ln()
        }
        fn cos_f32(&self, a: f32) -> f32 {
            a.cos()
        }
        fn sin_f32(&self, a: f32) -> f32 {
            a.sin()
        }
        fn rsqrt_f32(&self, a: f32) -> f32 {
            1.0 / a.sqrt()
        }
        fn cvt_u32_to_u64(&self, v: u32) -> u64 {
            u64::from(v)
        }
        fn cvt_u64_to_u32(&self, v: u64) -> u32 {
            v as u32
        }
        fn cvt_f16_to_f32(&self, _bits: u16) -> f32 {
            unimplemented!()
        }
        fn cvt_f32_to_f16(&self, _v: f32) -> u16 {
            unimplemented!()
        }
        fn cvt_bf16_to_f32(&self, _bits: u16) -> f32 {
            unimplemented!()
        }
        fn cvt_f32_to_bf16(&self, _v: f32) -> u16 {
            unimplemented!()
        }
        fn cvt_s32_to_f32(&self, v: i32) -> f32 {
            v as f32
        }
        fn cvt_f32_to_s32_rz(&self, v: f32) -> i32 {
            v as i32
        }
        fn bitcast_u32_to_f32(&self, v: u32) -> f32 {
            f32::from_bits(v)
        }
        fn bitcast_f32_to_u32(&self, v: f32) -> u32 {
            v.to_bits()
        }
        fn bitcast_s32_to_u32(&self, v: i32) -> u32 {
            v as u32
        }
        fn bitcast_u32_to_f16x2(&self, _v: u32) -> u32 {
            unimplemented!()
        }
        fn bitcast_u32_to_bf16x2(&self, _v: u32) -> u32 {
            unimplemented!()
        }
        fn fma_f16x2(&self, _a: u32, _b: u32, _c: u32) -> u32 {
            unimplemented!()
        }
        fn fma_bf16x2(&self, _a: u32, _b: u32, _c: u32) -> u32 {
            unimplemented!()
        }
        fn f16x2_sum_to_f32(&self, _v: u32) -> f32 {
            unimplemented!()
        }
        fn cvt_e2m1x2_f16x2(&self, _packed_u32: u32, _pair_idx: u8) -> Result<u32, String> {
            unimplemented!()
        }
        fn cmp_u32(&self, op: SimtCmp, a: u32, b: u32) -> bool {
            match op {
                SimtCmp::Eq => a == b,
                SimtCmp::Ne => a != b,
                SimtCmp::Lt => a < b,
                SimtCmp::Le => a <= b,
                SimtCmp::Gt => a > b,
                SimtCmp::Ge => a >= b,
            }
        }
        fn cmp_u64(&self, op: SimtCmp, a: u64, b: u64) -> bool {
            match op {
                SimtCmp::Eq => a == b,
                SimtCmp::Ne => a != b,
                SimtCmp::Lt => a < b,
                SimtCmp::Le => a <= b,
                SimtCmp::Gt => a > b,
                SimtCmp::Ge => a >= b,
            }
        }
        fn and_pred(&self, a: bool, b: bool) -> bool {
            a && b
        }
        fn selp_u32(&self, t: u32, f: u32, p: bool) -> u32 {
            if p {
                t
            } else {
                f
            }
        }
        fn selp_f32(&self, t: f32, f: f32, p: bool) -> f32 {
            if p {
                t
            } else {
                f
            }
        }
        fn if_else<F1, F2>(&self, pred: bool, then_fn: F1, else_fn: F2) -> Result<(), String>
        where
            F1: FnOnce(&Self) -> Result<(), String>,
            F2: FnOnce(&Self) -> Result<(), String>,
        {
            if pred {
                then_fn(self)
            } else {
                else_fn(self)
            }
        }
        fn for_loop_u32<F>(
            &self,
            init: u32,
            limit: u32,
            _step: u32,
            _unroll: Option<u32>,
            body: F,
        ) -> Result<(), String>
        where
            F: FnOnce(&Self, u32) -> Result<(), String>,
        {
            if init < limit {
                body(self, init)?;
            }
            Ok(())
        }
        fn while_loop<FC, FB>(&self, _cond: FC, _body: FB) -> Result<(), String>
        where
            FC: FnOnce(&Self) -> Result<bool, String>,
            FB: FnOnce(&Self) -> Result<(), String>,
        {
            unimplemented!()
        }
        fn add_base_u64(&self, base: u64, byte_delta: u64) -> u64 {
            let (ord, off) = Self::decode_ptr(base);
            Self::encode_ptr(ord, off.checked_add(byte_delta).expect("ptr overflow"))
        }
        fn ld_global_v4_u32(
            &self,
            window: seismic_codegen::Window16B<u64, u32>,
            streaming: bool,
        ) -> [u32; 4] {
            std::array::from_fn(|i| {
                self.ld_global_u32(
                    window.base(),
                    window.byte_offset() + 4 * i as u32,
                    streaming,
                )
            })
        }
        fn ld_global_u8(&self, base: u64, byte_offset: u32) -> u32 {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            u32::from(self.state.borrow().buffers[ord][idx])
        }
        fn st_global_u8(&self, base: u64, byte_offset: u32, val: u32) {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            self.state.borrow_mut().buffers[ord][idx] = val as u8;
        }
        fn ld_global_u16(&self, _base: u64, _byte_offset: u32) -> u16 {
            unimplemented!()
        }
        fn st_global_u16(&self, _base: u64, _byte_offset: u32, _val: u16) {
            unimplemented!()
        }
        fn ld_global_u32(&self, base: u64, byte_offset: u32, _streaming: bool) -> u32 {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            let s = self.state.borrow();
            u32::from_le_bytes(s.buffers[ord][idx..idx + 4].try_into().unwrap())
        }
        fn st_global_u32(&self, base: u64, byte_offset: u32, val: u32) {
            let (ord, off) = Self::decode_ptr(base);
            let idx = (off + u64::from(byte_offset)) as usize;
            self.state.borrow_mut().buffers[ord][idx..idx + 4].copy_from_slice(&val.to_le_bytes());
        }
        fn ld_global_f32(&self, base: u64, byte_offset: u32) -> f32 {
            let (ord, off) = Self::decode_ptr(base);
            let abs_off = off + u64::from(byte_offset);
            let idx = abs_off as usize;
            let mut s = self.state.borrow_mut();
            let val = f32::from_le_bytes(s.buffers[ord][idx..idx + 4].try_into().unwrap());
            s.global_reads.push((ord, abs_off, val));
            val
        }
        fn st_global_f32(&self, base: u64, byte_offset: u32, val: f32) {
            let (ord, off) = Self::decode_ptr(base);
            let abs_off = off + u64::from(byte_offset);
            let idx = abs_off as usize;
            let mut s = self.state.borrow_mut();
            assert!(
                idx + 4 <= s.buffers[ord].len(),
                "global write out of bounds: buf[{ord}] off={abs_off} len={}",
                s.buffers[ord].len()
            );
            s.buffers[ord][idx..idx + 4].copy_from_slice(&val.to_le_bytes());
            s.global_writes.push((ord, abs_off, val));
        }
        fn shared_alloc(&self, name: &str, align: u32, bytes: u32) -> u32 {
            let mut s = self.state.borrow_mut();
            let a = align.max(1);
            let base = s.smem_cursor.div_ceil(a) * a;
            let end = base + bytes;
            assert!(
                end as usize <= s.smem.len(),
                "SMEM alloc '{name}' [{base}..{end}) exceeds CTA cap {}",
                s.smem.len()
            );
            s.smem_cursor = end;
            s.shared_allocs.push((name.to_string(), base, bytes));
            base
        }
        fn ld_shared_u16(&self, smem_offset: u32) -> Result<u16, String> {
            let s = self.state.borrow();
            let idx = smem_offset as usize;
            Ok(u16::from_le_bytes(s.smem[idx..idx + 2].try_into().unwrap()))
        }
        fn st_shared_u16(&self, smem_offset: u32, val: u16) -> Result<(), String> {
            let mut s = self.state.borrow_mut();
            let idx = smem_offset as usize;
            s.smem[idx..idx + 2].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        fn ld_shared_u32(&self, smem_offset: u32) -> u32 {
            let s = self.state.borrow();
            let idx = smem_offset as usize;
            u32::from_le_bytes(s.smem[idx..idx + 4].try_into().unwrap())
        }
        fn st_shared_u32(&self, smem_offset: u32, val: u32) {
            let mut s = self.state.borrow_mut();
            let idx = smem_offset as usize;
            s.smem[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
        }
        fn ld_shared_f32(&self, smem_offset: u32) -> f32 {
            let mut s = self.state.borrow_mut();
            assert!(
                smem_offset >= s.staging_smem_bytes,
                "SMEM read at {smem_offset} collided with staging region [0..{})",
                s.staging_smem_bytes
            );
            let idx = smem_offset as usize;
            let val = f32::from_le_bytes(s.smem[idx..idx + 4].try_into().unwrap());
            s.smem_reads.push((smem_offset, val));
            val
        }
        fn st_shared_f32(&self, smem_offset: u32, val: f32) {
            let mut s = self.state.borrow_mut();
            assert!(
                smem_offset >= s.staging_smem_bytes,
                "SMEM write at {smem_offset} collided with staging region [0..{})",
                s.staging_smem_bytes
            );
            let idx = smem_offset as usize;
            s.smem[idx..idx + 4].copy_from_slice(&val.to_le_bytes());
            s.smem_writes.push((smem_offset, val));
        }
        fn cp_async_g2s_16b(
            &self,
            offset: u32,
            window: seismic_codegen::Window16B<u64, u32>,
            pred: bool,
        ) -> Result<(), String> {
            if pred {
                for (i, value) in self.ld_global_v4_u32(window, false).into_iter().enumerate() {
                    self.st_shared_u32(offset + i as u32 * 4, value);
                }
            }
            Ok(())
        }
        fn cp_async_commit(&self) -> Result<(), String> {
            unimplemented!()
        }
        fn cp_async_wait_group(&self, _: u32) -> Result<(), String> {
            unimplemented!()
        }
        fn load_acquire_u32(&self, _: MemScope, _: u64, _: u32) -> Result<u32, String> {
            unimplemented!()
        }
        fn load_acquire_u64(&self, _: MemScope, _: u64, _: u32) -> Result<u64, String> {
            unimplemented!()
        }
        fn store_release_u64(&self, _: MemScope, _: u64, _: u32, _: u64) -> Result<(), String> {
            unimplemented!()
        }
        fn atomic_rmw_u32(
            &self,
            _: AtomicRmw,
            _: MemScope,
            _: u64,
            _: u32,
            _: u32,
            _: Option<u32>,
        ) -> Result<u32, String> {
            unimplemented!()
        }
        fn barrier_explicit(
            &self,
            _exec: seismic_codegen::ExecScope,
            _mem: seismic_codegen::MemScope,
            _order: seismic_codegen::MemOrder,
            _domain: seismic_codegen::MemDomain,
        ) {
        }
        fn subgroup_size(&self) -> u32 {
            1
        }
        fn tid_x(&self) -> u32 {
            0
        }
        fn ctaid_x(&self) -> u32 {
            self.ctaid_x
        }
        fn ctaid_y(&self) -> u32 {
            0
        }
        fn ctaid_z(&self) -> u32 {
            0
        }
        fn shfl_bfly_f32(&self, val: f32, _offset: u32) -> f32 {
            val
        }
        fn shfl_bfly_f32_masked(&self, val: f32, offset: u32, member_mask: u32) -> f32 {
            assert_ne!(member_mask & 1, 0);
            self.shfl_bfly_f32(val, offset)
        }
        fn ld_const_u32_table(&self, name: &str, values: &[u32], idx: u32) -> Result<u32, String> {
            values
                .get(idx as usize)
                .copied()
                .ok_or_else(|| format!("{name}[{idx}] out of range"))
        }
        fn shfl_idx_f32(&self, val: f32, _src_lane: u32) -> f32 {
            val
        }
        fn ldmatrix_x4(&self, _: u32, _: bool) -> Result<[u32; 4], String> {
            unimplemented!()
        }
        fn dp4a_s32(&self, _: u32, _: u32, _: i32) -> Result<i32, String> {
            unimplemented!()
        }
        fn mma_zero(&self, _: &MatrixAtomSpec) -> Result<(), String> {
            unimplemented!()
        }
        fn mma_step(
            &self,
            _: &MatrixAtomSpec,
            _: &seismic_codegen::MmaOperand<Self>,
            _: &seismic_codegen::MmaOperand<Self>,
            _: (),
            _: Option<seismic_codegen::MmaScaleOperand<Self>>,
        ) -> Result<(), String> {
            unimplemented!()
        }
        fn mma_store_shared(
            &self,
            _: &MatrixAtomSpec,
            _: &(),
            _: u32,
            _: u32,
        ) -> Result<(), String> {
            unimplemented!()
        }
        fn mma_store_global_masked(
            &self,
            _: &MatrixAtomSpec,
            _: &(),
            _: u64,
            _: u32,
            _: u64,
            _: u32,
            _: u32,
        ) -> Result<(), String> {
            unimplemented!()
        }
    }

    let f32_repr = dense(DType::F32);
    let make_tensor = |id: u32, elems: i64, role: TensorRole| TensorDecl {
        id: TensorId(id),
        role,
        view: PhysicalView {
            storage: StorageId(id),
            repr: f32_repr,
            decoded_dtype: DType::F32,
            extents: vec![SymExpr::Const(elems)],
            strides: vec![SymExpr::Const(1)],
            byte_offset: SymExpr::Const(0),
            generation: 0,
            access: StorageAccess::DeviceReadWrite,
            slab: None,
        },
    };

    // Disjoint SSA ValId (10, 20) vs TensorId (100, 200) namespaces!
    let t_out_local = TensorId(0);
    let t_out_ext = TensorId(1);
    let t_out_cta = TensorId(2);
    let t_mixed_scratch = TensorId(100);
    let t_cta_scratch = TensorId(200);
    let val_mixed = ValId(10);
    let val_cta = ValId(20);
    let ax_cta = AxisId(0);

    // Stage 0 (Launch 0): produce mixed fan-out intermediate `TensorId(100)` (`ValId(10)`) = 42.5
    let s0_store = Stmt::Store {
        tensor: t_mixed_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        value: PureExpr::Const(ReferenceScalar::F32(42.5f32.to_bits())),
        scope: ControlScopeId(0),
    };
    // Stage 1 (Launch 0): intra-group consumer reads `TensorId(100)[0]` + 1.0 -> `out_local[cta]`
    let s1_load = Stmt::Load {
        dst: ValId(11),
        tensor: t_mixed_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        dtype: DType::F32,
        scope: ControlScopeId(0),
        component: None,
    };
    let s1_add = Stmt::Let {
        dst: ValId(12),
        dtype: DType::F32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::F32,
            lhs: Box::new(PureExpr::Val(ValId(11))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
        },
    };
    let s1_store = Stmt::Store {
        tensor: t_out_local,
        indices: vec![PureExpr::Axis(ax_cta)],
        value: PureExpr::Val(ValId(12)),
        scope: ControlScopeId(0),
    };
    // Stage 2 (Launch 0): per-CTA private scratch producer writes distinct sentinel
    // `1001.0 * (cta + 1)` into `TensorId(200)[0]` (CTA 0 -> 1001.0, CTA 1 -> 2002.0).
    let s2_cta_plus1 = Stmt::Let {
        dst: ValId(21),
        dtype: DType::U32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::U32,
            lhs: Box::new(PureExpr::Axis(ax_cta)),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
        },
    };
    let s2_cta_f32 = Stmt::Let {
        dst: ValId(22),
        dtype: DType::F32,
        expr: PureExpr::Cast {
            arg: Box::new(PureExpr::Val(ValId(21))),
            from: DType::U32,
            to: DType::F32,
        },
    };
    let s2_payload = Stmt::Let {
        dst: ValId(23),
        dtype: DType::F32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Mul,
            dtype: DType::F32,
            lhs: Box::new(PureExpr::Val(ValId(22))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1001.0f32.to_bits()))),
        },
    };
    let s2_store = Stmt::Store {
        tensor: t_cta_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        value: PureExpr::Val(ValId(23)),
        scope: ControlScopeId(0),
    };
    // Stage 3 (Launch 1): per-CTA private scratch consumer reads `TensorId(200)[0]` -> `out_cta[cta]`
    let s3_load = Stmt::Load {
        dst: ValId(24),
        tensor: t_cta_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        dtype: DType::F32,
        scope: ControlScopeId(0),
        component: None,
    };
    let s3_store = Stmt::Store {
        tensor: t_out_cta,
        indices: vec![PureExpr::Axis(ax_cta)],
        value: PureExpr::Val(ValId(24)),
        scope: ControlScopeId(0),
    };
    // Stage 4 (Launch 1): cross-launch external consumer reads `TensorId(100)[0]` + 100.0 -> `out_ext[0]`
    let s4_load = Stmt::Load {
        dst: ValId(13),
        tensor: t_mixed_scratch,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        dtype: DType::F32,
        scope: ControlScopeId(0),
        component: None,
    };
    let s4_add = Stmt::Let {
        dst: ValId(14),
        dtype: DType::F32,
        expr: PureExpr::Binary {
            op: PureBinaryOp::Add,
            dtype: DType::F32,
            lhs: Box::new(PureExpr::Val(ValId(13))),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(100.0f32.to_bits()))),
        },
    };
    let s4_store = Stmt::Store {
        tensor: t_out_ext,
        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
        value: PureExpr::Val(ValId(14)),
        scope: ControlScopeId(0),
    };

    let program = LoopProgram {
        source_hash: 0x0D1A_65C0,
        precision: PrecisionContract::default_fidelity_margin(),
        params: Vec::new(),
        tensors: vec![
            make_tensor(0, 2, TensorRole::Output),
            make_tensor(1, 1, TensorRole::Output),
            make_tensor(2, 2, TensorRole::Output),
            make_tensor(100, 4, TensorRole::Scratch),
            make_tensor(200, 4, TensorRole::Scratch),
        ],
        work_domains: vec![WorkDomainRecord {
            id: WorkDomainId(0),
            kind: WorkDomainKind::Parallel,
            has_observable_side_effect: false,
            status: WorkDomainStatus::Unassigned,
        }],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: Vec::new(),
            stmts: vec![
                (StmtId(0), s0_store),
                (StmtId(1), s1_load),
                (StmtId(2), s1_add),
                (StmtId(3), s1_store),
                (StmtId(4), s2_cta_plus1),
                (StmtId(5), s2_cta_f32),
                (StmtId(6), s2_payload),
                (StmtId(7), s2_store),
                (StmtId(8), s3_load),
                (StmtId(9), s3_store),
                (StmtId(10), s4_load),
                (StmtId(11), s4_add),
                (StmtId(12), s4_store),
            ],
            yields: Vec::new(),
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tuple(vec![
            RegionValue::Tensor(t_out_local),
            RegionValue::Tensor(t_out_ext),
            RegionValue::Tensor(t_out_cta),
        ]),
        use_edges: Vec::new(),
    };

    let base_budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: None,
    };
    let gpu_mapping = ExecutionMapping::GpuSimt {
        cta_axes: [0, 1, 2],
        warp_axis: 0,
        lane_axis: 1,
    };

    let node0 = ScheduledNode {
        work_domains: vec![WorkDomainId(0)],
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(0)],
            parallel_output_axes: vec![0],
        },
        outputs: vec![ResultEdge {
            val: val_mixed,
            residency: ValueResidency::Global(t_mixed_scratch),
            consumers: vec![1],
        }],
    };
    let node1 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(1), StmtId(2), StmtId(3)],
            parallel_output_axes: vec![0],
        },
        outputs: Vec::new(),
    };
    let node2 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(4), StmtId(5), StmtId(6), StmtId(7)],
            parallel_output_axes: vec![0],
        },
        outputs: vec![ResultEdge {
            val: val_cta,
            residency: ValueResidency::Global(t_cta_scratch),
            consumers: Vec::new(),
        }],
    };
    let node3 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(8), StmtId(9)],
            parallel_output_axes: vec![0],
        },
        outputs: Vec::new(),
    };
    let node4 = ScheduledNode {
        work_domains: Vec::new(),
        mapping: gpu_mapping,
        kind: ScheduledNodeKind::ExactOrderedParallelOut {
            stmts: vec![StmtId(10), StmtId(11), StmtId(12)],
            parallel_output_axes: vec![0],
        },
        outputs: Vec::new(),
    };

    // The emitter consumes a finalized partition. Launch zero forwards one
    // value locally and publishes both outputs to the second launch.
    let launches = [
        ScheduledGraph {
            nodes: vec![node0, node1, node2],
        },
        ScheduledGraph {
            nodes: vec![node3, node4],
        },
    ];
    let mixed = ScratchValueKey::Ssa(val_mixed);
    let private = ScratchValueKey::Ssa(val_cta);
    let stride = GLOBAL_WORKSPACE_ALIGN;
    let base_target = cuda_device_spec_from_props(None, Some((12, 0)));
    let (id, caps, mut limits, floor, hier) = base_target.into_parts();
    limits.max_smem_bytes_per_cta = 4096;
    limits.max_static_smem_bytes_per_cta = 4096;
    let target =
        DeviceSpec::try_new(id, caps, limits, floor, hier).expect("4096B SMEM CUDA DeviceSpec");

    // Helper to build a `CompiledArtifact` for a given `launch_staging_smem_bytes`,
    // derive `scratch_workspace` through `compile_bridge`,
    // emit PTX, and run live 2-CTA execution.
    let run_scenario = |staging_l0: u32, shared: bool| {
        let shared_slot = shared.then_some(SharedSlot {
            byte_offset: 0,
            byte_len: 16,
            aligned_bytes: SHARED_SCRATCH_ALIGN,
        });
        let publish = |key, producer_stage, scope, byte_offset, slot: Option<SharedSlot>| {
            (
                key,
                ValScratchAllocation {
                    key,
                    producer_stage,
                    producer_launch: 0,
                    tier: ScratchTier::Global,
                    byte_offset,
                    byte_len: 16,
                    aligned_bytes: stride,
                    local_forwarding: slot.map(|_| ScratchTier::Shared),
                    shared_slot: slot,
                    external_slot: Some(GlobalSlot::static_slot(byte_offset, 16, stride)),
                    footprint: ValFootprint::static_bytes(4, 4, scope),
                },
            )
        };
        let scratch_plan = DagScratchPlan {
            allocations: HashMap::from([
                publish(mixed, 0, ValueReplicationScope::Invocation, 0, shared_slot),
                publish(private, 2, ValueReplicationScope::Cta, stride, None),
            ]),
            val_tensors: HashMap::from([(val_mixed, t_mixed_scratch), (val_cta, t_cta_scratch)]),
            group_boundaries: vec![
                GroupLiveBoundary {
                    launch_idx: 0,
                    stage_indices: vec![0, 1, 2],
                    live_ins: vec![],
                    live_outs: vec![mixed, private],
                    internal_vals: vec![],
                },
                GroupLiveBoundary {
                    launch_idx: 1,
                    stage_indices: vec![3, 4],
                    live_ins: vec![mixed, private],
                    live_outs: vec![],
                    internal_vals: vec![],
                },
            ],
            launch_staging_smem_bytes: vec![staging_l0, 0],
            launch_smem_bytes: vec![shared_slot.map_or(0, |slot| slot.aligned_bytes), 0],
            total_global_workspace_bytes: 2 * stride,
            total_workspace_bytes: SymExpr::Const((2 * stride) as i64),
            launch_local_layouts: vec![],
            launch_fences: vec![],
        };

        // Verify explicit `ValId -> TensorId` mapping without namespace conflation.
        assert_eq!(
            scratch_plan.tensor_for_val(val_mixed),
            Some(t_mixed_scratch)
        );
        assert_eq!(scratch_plan.tensor_for_val(val_cta), Some(t_cta_scratch));
        assert_eq!(
            scratch_plan.val_for_tensor(t_mixed_scratch),
            Some(val_mixed)
        );
        assert_eq!(scratch_plan.val_for_tensor(t_cta_scratch), Some(val_cta));

        let grid_2cta =
            DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(1)]);
        let mut builder = PlanBuilder::new(&program, target.clone());
        let l0_budget = ResourceBudget {
            smem_bytes: scratch_plan.total_launch_smem_bytes(0),
            ..base_budget
        };
        let l1_budget = ResourceBudget {
            smem_bytes: scratch_plan.total_launch_smem_bytes(1),
            ..base_budget
        };
        builder.push_dag_scratch_plan(scratch_plan.clone());
        let k0 = builder
            .push_kernel(launches[0].clone(), grid_2cta.clone(), [1, 1, 1], l0_budget)
            .expect("push k0");
        let k1 = builder
            .push_kernel(launches[1].clone(), grid_2cta, [1, 1, 1], l1_budget)
            .expect("push k1");
        builder.push_edge(k0, k1, StepEdgeKind::Data);
        let artifact = builder
            .finish(PlanOptimality::CrossCutUnresolved { cuts: 1 })
            .expect("finish CompiledArtifact");

        let kernels: Vec<_> = artifact
            .step_graph()
            .nodes()
            .iter()
            .filter_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .collect();
        assert_eq!(kernels.len(), 2);

        let mut ctx = LoweringContext::default().with_program(&program);
        ctx.abi.tensor_ordinals.insert(t_out_local, 0);
        ctx.abi.tensor_ordinals.insert(t_out_ext, 1);
        ctx.abi.tensor_ordinals.insert(t_out_cta, 2);

        let packed_scratch: Vec<&TensorDecl> = program
            .tensors
            .iter()
            .filter(|d| d.role == TensorRole::Scratch)
            .collect();
        let workspace = plan_scratch_workspace_from_artifact(
            &program,
            &artifact,
            &kernels,
            &packed_scratch,
            &HashSet::new(),
            3,
            &mut ctx,
        )
        .expect("plan_scratch_workspace_from_artifact");
        assert!(workspace.workspace_allocated);
        assert_eq!(workspace.workspace_buffer_ordinal, Some(3));
        assert_eq!(
            workspace.workspace_total_bytes,
            SymExpr::Const((3 * stride) as i64),
            "one invocation slot plus two independent CTA slots"
        );
        let ws_bytes = (3 * stride) as usize;

        // Emit PTX for Launch 0 and Launch 1 directly from the same artifact.
        let mut ptx_sources = Vec::new();
        for (idx, kernel) in kernels.iter().enumerate() {
            let mut kctx = ctx.clone();
            kctx.abi.launch_idx = idx;
            let emitter = PtxEmitter::new(
                PtxArch::Sm120,
                &format!("dag_scratch_k{idx}"),
                DirectLaunchAbi {
                    buffer_count: 4,
                    word_count: 0,
                },
            );
            lower_scheduled_kernel(&emitter, kernel, &kctx).expect("lower to PTX");
            ptx_sources.push(emitter.finish());
        }

        // Execute Launch 0 for CTA 0 and CTA 1, then Launch 1 for CTA 0 and CTA 1
        // against ONE shared `scratch_workspace` byte buffer of exact size `ws_bytes`.
        let mut buffers = vec![
            vec![0u8; 8],        // ord 0: out_local[2]
            vec![0u8; 4],        // ord 1: out_ext[1]
            vec![0u8; 8],        // ord 2: out_cta_priv[2]
            vec![0u8; ws_bytes], // ord 3: scratch_workspace
        ];
        let mut l0_smem_writes = Vec::new();
        let mut l0_smem_reads = Vec::new();
        let mut ws_writes = Vec::new();
        let mut ws_reads = Vec::new();

        for (k_idx, kernel) in kernels.iter().enumerate() {
            let mut kctx = ctx.clone();
            kctx.abi.launch_idx = k_idx;
            let staging = scratch_plan.staging_smem_bytes(k_idx);
            for cta in 0..2u32 {
                let eval = SimtEval::new(
                    cta,
                    buffers,
                    staging,
                    target.limits().max_smem_bytes_per_cta,
                );
                lower_scheduled_kernel(&eval, kernel, &kctx).expect("eval lowered kernel");
                let st = eval.state.into_inner();
                if k_idx == 0 {
                    l0_smem_writes.extend(st.smem_writes);
                    l0_smem_reads.extend(st.smem_reads);
                }
                for (ord, off, val) in st.global_writes {
                    if ord == 3 {
                        ws_writes.push((k_idx, cta, off, val));
                    }
                }
                for (ord, off, val) in st.global_reads {
                    if ord == 3 {
                        ws_reads.push((k_idx, cta, off, val));
                    }
                }
                buffers = st.buffers;
            }
        }

        let read_f32s = |buf: &[u8]| -> Vec<f32> {
            buf.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let out_local = read_f32s(&buffers[0]);
        let out_ext = read_f32s(&buffers[1]);
        let out_cta = read_f32s(&buffers[2]);

        (
            scratch_plan,
            ws_bytes,
            ptx_sources,
            l0_smem_writes,
            l0_smem_reads,
            ws_writes,
            ws_reads,
            out_local,
            out_ext,
            out_cta,
        )
    };

    // === Case 1: Ample SMEM budget (`staging_l0 = 256` out of 4096 B) ===
    // `val_mixed` gets BOTH `local_forwarding: Some(Shared)` AND `external_slot: Some(GlobalSlot)`.
    let (
        plan_shared,
        ws_bytes_shared,
        ptx_shared,
        l0_smem_writes,
        l0_smem_reads,
        ws_writes_shared,
        ws_reads_shared,
        out_local,
        out_ext,
        out_cta,
    ) = run_scenario(256, true);

    let mixed_alloc = plan_shared.allocation(val_mixed).expect("val_mixed alloc");
    let cta_alloc = plan_shared.allocation(val_cta).expect("val_cta alloc");
    assert_eq!(mixed_alloc.local_forwarding, Some(ScratchTier::Shared));
    let shared_slot = mixed_alloc
        .shared_slot
        .expect("mixed fan-out value must receive SharedSlot");
    let mixed_ext = mixed_alloc
        .external_slot
        .as_ref()
        .expect("mixed fan-out value must ALSO receive GlobalSlot");
    let cta_ext = cta_alloc
        .external_slot
        .as_ref()
        .expect("cross-launch per-CTA scratch must receive GlobalSlot");
    assert_ne!(mixed_ext.byte_offset, cta_ext.byte_offset);
    assert_eq!(ws_bytes_shared, 768);

    // Verify PTX emits SMEM arena + local SMEM forwarding + external global publication + 64-bit CTA stride.
    assert!(
        ptx_shared[0].contains("dag_scratch_smem"),
        "Launch 0 PTX must allocate dag_scratch_smem:\n{}",
        ptx_shared[0]
    );
    assert!(
        ptx_shared[0].contains("st.shared.f32") && ptx_shared[0].contains("ld.shared.f32"),
        "Launch 0 PTX must locally forward via SMEM:\n{}",
        ptx_shared[0]
    );
    assert!(
        ptx_shared[0].contains("mul.wide.u32"),
        "Launch 0 PTX must compute 64-bit cta_id * cta_stride_bytes:\n{}",
        ptx_shared[0]
    );

    // Verify exact SMEM offsets (staging 256 + shared_slot.byte_offset) and zero intra-group global read of `val_mixed`.
    let expected_smem_off = 256 + shared_slot.byte_offset;
    assert_eq!(
        l0_smem_writes,
        vec![(expected_smem_off, 42.5), (expected_smem_off, 42.5)]
    );
    assert_eq!(
        l0_smem_reads,
        vec![(expected_smem_off, 42.5), (expected_smem_off, 42.5)]
    );
    assert!(
        ws_reads_shared.iter().all(|&(k, _, _, _)| k == 1),
        "Launch 0 intra-group consumer must read local SMEM, never global DRAM: {ws_reads_shared:?}"
    );
    // Verify exact global workspace offsets for mixed external slot + CTA 0 & CTA 1 private slots.
    // CTA-scoped zone stride is the sum of CTA-scoped slots (256 B), separate from the Invocation zone.
    let cta_stride = cta_ext
        .static_aligned_bytes()
        .expect("cta_ext aligned bytes");
    let mixed_off = mixed_ext
        .static_byte_offset()
        .expect("mixed_ext static offset");
    let cta_off = cta_ext.static_byte_offset().expect("cta_ext static offset");
    assert!(ws_writes_shared.contains(&(0, 0, mixed_off, 42.5)));
    assert!(ws_writes_shared.contains(&(0, 0, cta_off, 1001.0)));
    assert!(ws_writes_shared.contains(&(0, 1, cta_off + cta_stride, 2002.0)));
    assert!(ws_reads_shared.contains(&(1, 0, cta_off, 1001.0)));
    assert!(ws_reads_shared.contains(&(1, 1, cta_off + cta_stride, 2002.0)));
    assert!(ws_reads_shared.contains(&(1, 0, mixed_off, 42.5)));

    // Verify non-aliasing sentinel outputs across both CTAs and both launches!
    assert_eq!(out_local, vec![43.5, 43.5]);
    assert_eq!(out_ext, vec![142.5]);
    assert_eq!(out_cta, vec![1001.0, 2002.0]);

    // === Case 2: Tight staging SMEM budget (`staging_l0 = 4088`, leaving only 8 B < 16 B) ===
    // The same DAG uses its published global slot when staging leaves no room for forwarding.
    let (
        plan_spilled,
        ws_bytes_spilled,
        ptx_spilled,
        spilled_smem_writes,
        spilled_smem_reads,
        _ws_writes_spilled,
        ws_reads_spilled,
        out_local_spilled,
        out_ext_spilled,
        out_cta_spilled,
    ) = run_scenario(4088, false);

    let mixed_spilled = plan_spilled
        .allocation(val_mixed)
        .expect("spilled val_mixed alloc");
    assert_eq!(mixed_spilled.local_forwarding, None);
    assert_eq!(mixed_spilled.shared_slot, None);
    assert!(mixed_spilled.external_slot.is_some());
    assert_eq!(plan_spilled.scratch_smem_bytes(0), 0);
    assert_eq!(ws_bytes_spilled, 768);

    // Lowered PTX for Launch 0 must emit ZERO SMEM scratch when spilled to Global.
    assert!(
        !ptx_spilled[0].contains("dag_scratch_smem")
            && !ptx_spilled[0].contains("st.shared.f32")
            && !ptx_spilled[0].contains("ld.shared.f32"),
        "Spilled Launch 0 PTX must not emit shared scratch:\n{}",
        ptx_spilled[0]
    );
    assert!(spilled_smem_writes.is_empty());
    assert!(spilled_smem_reads.is_empty());
    // Now Launch 0's intra-group consumer reads `val_mixed` from `external_slot` in global workspace.
    assert!(
        ws_reads_spilled
            .iter()
            .any(|&(k, _, off, val)| k == 0 && off == mixed_off && val == 42.5),
        "Spilled Launch 0 consumer must read from exact external_slot offset: {ws_reads_spilled:?}"
    );
    // Exact same non-aliasing sentinel outputs preserved under spill!
    assert_eq!(out_local_spilled, vec![43.5, 43.5]);
    assert_eq!(out_ext_spilled, vec![142.5]);
    assert_eq!(out_cta_spilled, vec![1001.0, 2002.0]);
}

#[test]
fn symbolic_cta_workspace_max_and_indirect_grid_fail_closed() {
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, RegionValue, SymExpr, TensorId, ValId, WorkDomainId,
    };
    use seismic_runtime::compile_bridge::plan_scratch_workspace_from_artifact;
    use seismic_schedule::{
        DagScratchPlan, DispatchGrid, GlobalSlot, GroupLiveBoundary, PlanBuilder, PlanOptimality,
        ResourceBudget, ScheduledGraph, ScratchTier, StepNode, StepNodeId, ValFootprint,
        ValScratchAllocation, ValueReplicationScope, GLOBAL_WORKSPACE_ALIGN,
    };
    use std::collections::{HashMap, HashSet};

    let empty_block = Block {
        scope: ControlScopeId(0),
        domain: WorkDomainId(0),
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let program = LoopProgram {
        source_hash: 0x51AB_CAFE,
        params: vec![],
        tensors: vec![],
        body: empty_block,
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
        precision: PrecisionContract::default_fidelity_margin(),
        work_domains: vec![],
    };

    let target = cuda_device_spec_from_props(None, Some((12, 0)));
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    // (a) Two launches sharing CTA-private global scratch with symbolic grids
    //     M and 2*M must size Plan 0's workspace to max(M, 2*M) * stride, and
    //     Plan 1 following it must receive a symbolic non-zero arena base (never 0).
    let m_sym = SymExpr::Param(ValId(100));
    let two_m_sym = SymExpr::Mul(Box::new(SymExpr::Const(2)), Box::new(m_sym.clone()));
    let stride = GLOBAL_WORKSPACE_ALIGN;

    let mut plan0_allocs = HashMap::new();
    plan0_allocs.insert(
        seismic_schedule::ScratchValueKey::Ssa(ValId(1)),
        ValScratchAllocation {
            key: seismic_schedule::ScratchValueKey::Ssa(ValId(1)),
            producer_stage: 0,
            producer_launch: 0,
            tier: ScratchTier::Global,
            byte_offset: 0,
            byte_len: 16,
            aligned_bytes: stride,
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(0, 16, stride)),
            footprint: ValFootprint::Static {
                elem_bytes: 4,
                elem_count: 4,
                scope: ValueReplicationScope::Cta,
            },
        },
    );
    let plan0 = DagScratchPlan {
        allocations: plan0_allocs,
        val_tensors: [(ValId(1), TensorId(10))].into_iter().collect(),
        group_boundaries: vec![
            GroupLiveBoundary {
                launch_idx: 0,
                stage_indices: vec![0],
                live_ins: vec![],
                live_outs: vec![seismic_schedule::ScratchValueKey::Ssa(ValId(1))],
                internal_vals: vec![],
            },
            GroupLiveBoundary {
                launch_idx: 1,
                stage_indices: vec![1],
                live_ins: vec![seismic_schedule::ScratchValueKey::Ssa(ValId(1))],
                live_outs: vec![],
                internal_vals: vec![],
            },
        ],
        launch_staging_smem_bytes: vec![0, 0],
        launch_smem_bytes: vec![0, 0],
        total_global_workspace_bytes: stride,
        launch_local_layouts: vec![],
        launch_fences: vec![],
        total_workspace_bytes: SymExpr::Const(stride as i64),
    };

    let mut plan1_allocs = HashMap::new();
    plan1_allocs.insert(
        seismic_schedule::ScratchValueKey::Ssa(ValId(2)),
        ValScratchAllocation {
            key: seismic_schedule::ScratchValueKey::Ssa(ValId(2)),
            producer_stage: 0,
            producer_launch: 0,
            tier: ScratchTier::Global,
            byte_offset: 0,
            byte_len: 16,
            aligned_bytes: stride,
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(0, 16, stride)),
            footprint: ValFootprint::Static {
                elem_bytes: 4,
                elem_count: 4,
                scope: ValueReplicationScope::Invocation,
            },
        },
    );
    let plan1 = DagScratchPlan {
        allocations: plan1_allocs,
        val_tensors: [(ValId(2), TensorId(11))].into_iter().collect(),
        group_boundaries: vec![GroupLiveBoundary {
            launch_idx: 0,
            stage_indices: vec![0],
            live_ins: vec![],
            live_outs: vec![seismic_schedule::ScratchValueKey::Ssa(ValId(2))],
            internal_vals: vec![],
        }],
        launch_staging_smem_bytes: vec![0],
        launch_smem_bytes: vec![0],
        total_global_workspace_bytes: stride,
        launch_local_layouts: vec![],
        launch_fences: vec![],
        total_workspace_bytes: SymExpr::Const(stride as i64),
    };

    let mut pb = PlanBuilder::new(&program, target.clone());
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 0");
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([two_m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 1");
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 2");
    pb.push_dag_scratch_plan(plan0.clone());
    pb.push_dag_scratch_plan(plan1);
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish symbolic artifact");

    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let mut ctx = LoweringContext::default();
    let ws = plan_scratch_workspace_from_artifact(
        &program,
        &artifact,
        &kernels,
        &[],
        &HashSet::new(),
        0,
        &mut ctx,
    )
    .expect("symbolic CTA workspace plans cleanly");

    let expected_plan0_bytes = SymExpr::Mul(
        Box::new(SymExpr::Max(
            Box::new(m_sym.clone()),
            Box::new(two_m_sym.clone()),
        )),
        Box::new(SymExpr::Const(stride as i64)),
    );
    let expected_total_bytes = SymExpr::Add(
        Box::new(expected_plan0_bytes.clone()),
        Box::new(SymExpr::Const(stride as i64)),
    );
    assert_eq!(
        ws.workspace_total_bytes, expected_total_bytes,
        "workspace must size Plan 0 to max(M, 2*M) * stride and accumulate Plan 1 symbolically"
    );
    // Plan 1's arena base must be the symbolic end of Plan 0 — NEVER 0!
    assert_eq!(
        ws.workspace_plan.launch_specs[2].global_arena_base, expected_plan0_bytes,
        "second arena after symbolic arena must never fall back to base 0"
    );

    // (b) An indirect grid with CTA-private global scratch and no positive
    //     replica envelope (`max_grid = [0, 0, 0]`) MUST fail closed before issue!
    let mut pb_ind = PlanBuilder::new(&program, target.clone());
    pb_ind
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget.clone(),
        )
        .expect("push producer launch 0");
    pb_ind
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Indirect {
                command_tensor: TensorId(99),
                producer_step: StepNodeId(0),
                max_grid: [SymExpr::Const(0), SymExpr::Const(0), SymExpr::Const(0)],
            },
            [32, 1, 1],
            budget.clone(),
        )
        .expect("push indirect launch 1");
    pb_ind.push_dag_scratch_plan(plan0.clone());
    let artifact_ind = pb_ind
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish indirect artifact");
    let kernels_ind: Vec<_> = artifact_ind
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let mut ctx_ind = LoweringContext::default();
    let err = plan_scratch_workspace_from_artifact(
        &program,
        &artifact_ind,
        &kernels_ind,
        &[],
        &HashSet::new(),
        0,
        &mut ctx_ind,
    )
    .expect_err("indirect grid with CTA-private global scratch and zero envelope must fail closed");
    assert!(
        matches!(
            err,
            CompileBridgeError::UnsupportedIndirectGrid {
                command_tensor: TensorId(99),
                producer_step: StepNodeId(0),
                ..
            }
        ),
        "expected UnsupportedIndirectGrid, got {err:?}"
    );

    // (c) An indirect grid WITH an explicit positive symbolic `max_grid`
    //     envelope (`[2*M, 1, 1]`) succeeds and sizes CTA-private scratch cleanly!
    let mut pb_ind_ok = PlanBuilder::new(&program, target);
    pb_ind_ok
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Direct([m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)]),
            [32, 1, 1],
            budget.clone(),
        )
        .expect("push producer launch 0");
    pb_ind_ok
        .push_kernel(
            ScheduledGraph { nodes: vec![] },
            DispatchGrid::Indirect {
                command_tensor: TensorId(99),
                producer_step: StepNodeId(0),
                max_grid: [two_m_sym.clone(), SymExpr::Const(1), SymExpr::Const(1)],
            },
            [32, 1, 1],
            budget,
        )
        .expect("push bounded indirect launch 1");
    pb_ind_ok.push_dag_scratch_plan(plan0);
    let artifact_ind_ok = pb_ind_ok
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish bounded indirect artifact");
    let kernels_ind_ok: Vec<_> = artifact_ind_ok
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();
    let mut ctx_ind_ok = LoweringContext::default();
    let ws_ind_ok = plan_scratch_workspace_from_artifact(
        &program,
        &artifact_ind_ok,
        &kernels_ind_ok,
        &[],
        &HashSet::new(),
        0,
        &mut ctx_ind_ok,
    )
    .expect("bounded indirect CTA workspace must succeed");
    assert_eq!(ws_ind_ok.workspace_total_bytes, expected_plan0_bytes);
}

#[test]
fn dag_scratch_cta_privatization_covers_transitive_val_def_slot_refs() {
    use seismic_codegen::lower::LoweringContext;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        Block, ControlScopeId, LoopProgram, PureExpr, RegionValue, Stmt, StmtId, SymExpr, TensorId,
        ValId, WorkDomainId,
    };
    use seismic_runtime::compile_bridge::plan_scratch_workspace_from_artifact;
    use seismic_schedule::{
        DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot, GroupLiveBoundary, PlanBuilder,
        PlanOptimality, ResourceBudget, ScheduledGraph, ScheduledNode, ScheduledNodeKind,
        ScratchTier, ScratchValueKey, StepNode, ValFootprint, ValScratchAllocation,
        ValueReplicationScope,
    };
    use std::collections::{HashMap, HashSet};

    let program = LoopProgram {
        source_hash: 0x51AB_C7A1,
        precision: PrecisionContract::default_fidelity_margin(),
        params: vec![],
        tensors: vec![],
        work_domains: vec![],
        body: Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: Vec::new(),
        },
        result: RegionValue::Tensor(TensorId(0)),
        use_edges: vec![],
    };
    let target = cuda_device_spec_from_props(None, Some((12, 0)));
    let budget = ResourceBudget {
        regs_per_thread: 32,
        smem_bytes: 0,
        min_ctas_per_sm: 1,
        required_subgroup_size: Some(32),
    };

    let mut allocs = HashMap::new();
    allocs.insert(
        ScratchValueKey::Ssa(ValId(1)),
        ValScratchAllocation {
            key: ScratchValueKey::Ssa(ValId(1)),
            tier: ScratchTier::Global,
            producer_stage: 0,
            producer_launch: 0,
            footprint: ValFootprint::from_static_bytes(16, ValueReplicationScope::Cta),
            local_forwarding: None,
            shared_slot: None,
            external_slot: Some(GlobalSlot::static_slot(256, 16, 256)),
            byte_offset: 256,
            byte_len: 16,
            aligned_bytes: 256,
        },
    );
    let plan = DagScratchPlan {
        allocations: allocs,
        val_tensors: HashMap::new(),
        group_boundaries: vec![
            GroupLiveBoundary {
                launch_idx: 0,
                stage_indices: vec![0],
                live_ins: vec![],
                live_outs: vec![ScratchValueKey::Ssa(ValId(1))],
                internal_vals: vec![],
            },
            GroupLiveBoundary {
                launch_idx: 1,
                stage_indices: vec![1],
                live_ins: vec![],
                live_outs: vec![],
                internal_vals: vec![],
            },
        ],
        launch_staging_smem_bytes: vec![0, 0],
        launch_smem_bytes: vec![0, 0],
        total_global_workspace_bytes: 512,
        launch_local_layouts: vec![],
        launch_fences: vec![],
        total_workspace_bytes: SymExpr::Const(512),
    };

    let launch1_node = ScheduledNode {
        work_domains: vec![],
        kind: ScheduledNodeKind::ControlOrScalar {
            block: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(20),
                    Stmt::Let {
                        dst: ValId(3),
                        expr: PureExpr::Val(ValId(2)),
                        dtype: DType::F32,
                    },
                )],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        },
        mapping: ExecutionMapping::GpuSimt {
            cta_axes: [0, 1, 2],
            warp_axis: 0,
            lane_axis: 0,
        },
        outputs: vec![],
    };

    let mut pb = PlanBuilder::new(&program, target);
    pb.push_kernel(
        ScheduledGraph { nodes: vec![] },
        DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
        [32, 1, 1],
        budget.clone(),
    )
    .expect("push launch 0");
    pb.push_kernel(
        ScheduledGraph {
            nodes: vec![launch1_node],
        },
        DispatchGrid::Direct([SymExpr::Const(8), SymExpr::Const(2), SymExpr::Const(1)]),
        [32, 1, 1],
        budget,
    )
    .expect("push launch 1");
    pb.push_dag_scratch_plan(plan);
    let artifact = pb
        .finish(PlanOptimality::ExactWithinDomain {
            treewidth: 1,
            states: 1,
        })
        .expect("finish artifact");
    let kernels: Vec<_> = artifact
        .step_graph()
        .nodes()
        .iter()
        .filter_map(|n| match n {
            StepNode::Kernel(k) => Some(k),
            _ => None,
        })
        .collect();

    let mut ctx = LoweringContext::default();
    ctx.index = seismic_codegen::lower::ProgramIndex::builder()
        .val_def(
            ValId(2),
            Stmt::Let {
                dst: ValId(2),
                expr: PureExpr::Val(ValId(1)),
                dtype: DType::F32,
            },
        )
        .build();

    let ws = plan_scratch_workspace_from_artifact(
        &program,
        &artifact,
        &kernels,
        &[],
        &HashSet::new(),
        0,
        &mut ctx,
    )
    .expect("plan_scratch_workspace_from_artifact");
    assert_eq!(ws.workspace_plan.launch_specs.len(), 2);
    assert_eq!(
        ws.workspace_plan.launch_specs[1].cta_privatization,
        Some((
            [SymExpr::Const(8), SymExpr::Const(2), SymExpr::Const(1)],
            SymExpr::Const(512),
        ))
    );
}

#[test]
fn metal_nax_target_advertises_32x32_mma_and_non_nax_does_not() {
    use seismic_runtime::compile_bridge::metal_device_spec_from_props;

    let nax_spec = metal_device_spec_from_props(None, true);
    assert!(
        matches!(
            nax_spec.dialect_floor(),
            DialectVersionFloor::MetalMsl { gpu_family: 10, .. }
        ),
        "expected Metal Apple10 NAX floor, got {:?}",
        nax_spec.dialect_floor()
    );
    let nax_atoms = &nax_spec.capabilities().matrix_atoms;
    assert!(
        nax_atoms
            .iter()
            .any(|s| s.m >= 32 && s.n >= 32 && s.a == MatrixElem::F16 && s.b == MatrixElem::F16),
        "Metal NAX must advertise m>=32 F16 MMA spec: {:?}",
        nax_atoms
    );
    let first_f16 = nax_atoms
        .iter()
        .find(|s| s.a == MatrixElem::F16 && s.b == MatrixElem::F16)
        .expect("Metal NAX F16 MMA");
    assert_eq!(
        (first_f16.m, first_f16.n, first_f16.k),
        (32, 32, 32),
        "Metal NAX must prioritize 32x32x32 F16 NAX ahead of 8x8x8 simdgroup_matrix: {:?}",
        nax_atoms
    );
    let first_bf16 = nax_atoms
        .iter()
        .find(|s| s.a == MatrixElem::BF16 && s.b == MatrixElem::BF16)
        .expect("Metal NAX BF16 MMA");
    assert_eq!(
        (first_bf16.m, first_bf16.n, first_bf16.k),
        (32, 32, 32),
        "Metal NAX must prioritize 32x32x32 BF16 NAX ahead of 8x8x8 simdgroup_matrix: {:?}",
        nax_atoms
    );
    assert!(
        nax_atoms
            .iter()
            .any(|s| s.m >= 32 && s.n >= 32 && s.a == MatrixElem::BF16 && s.b == MatrixElem::BF16),
        "Metal NAX must advertise m>=32 BF16 MMA spec: {:?}",
        nax_atoms
    );
    assert!(
        nax_atoms
            .iter()
            .any(|s| s.m == 8 && s.n == 8 && s.k == 8 && s.a == MatrixElem::F16),
        "Metal NAX must retain 8x8x8 F16 simdgroup MMA"
    );
    assert!(
        nax_atoms.iter().any(|s| {
            s.m == 32
                && s.n == 32
                && s.k == 32
                && s.a == MatrixElem::S8
                && s.b == MatrixElem::S8
                && s.acc == MatrixElem::S32
        }),
        "Metal NAX must advertise 32x32x32 S8 NAX MMA: {:?}",
        nax_atoms
    );

    let non_nax_spec = metal_device_spec_from_props(None, false);
    assert!(matches!(
        non_nax_spec.dialect_floor(),
        DialectVersionFloor::MetalMsl { gpu_family: 8, .. }
    ));
    assert!(
        !non_nax_spec
            .capabilities()
            .matrix_atoms
            .iter()
            .any(|s| s.m >= 32),
        "Non-NAX Metal must not advertise m>=32 NAX MMA specs: {:?}",
        non_nax_spec.capabilities().matrix_atoms
    );
}

#[test]
fn cuda_target_gates_mma_specs_on_sm_arch() {
    use seismic_runtime::compile_bridge::cuda_device_spec_from_props;

    let has_nvfp4 = |spec: &DeviceSpec| {
        spec.capabilities()
            .matrix_atoms
            .iter()
            .any(|s| s.m == 16 && s.n == 8 && s.k == 64 && s.a == MatrixElem::NvFp4)
    };

    // SM61 (Pascal): no tensor core MMAs, no BF16, no NVFP4, has dp4a.
    let sm61 = cuda_device_spec_from_props(None, Some((6, 1)));
    assert!(
        sm61.capabilities().matrix_atoms.is_empty(),
        "SM61 must not advertise MMA specs: {:?}",
        sm61.capabilities().matrix_atoms
    );
    assert!(matches!(
        sm61.dialect_floor(),
        DialectVersionFloor::CudaPtx { sm_arch: 61, .. }
    ));
    assert!(!sm61.capabilities().packed_dots.is_empty(), "SM61 has dp4a");

    // SM75 (Turing): F16 MMA only; no SM80 BF16/TF32/S8 and no SM120 NVFP4.
    let sm75 = cuda_device_spec_from_props(None, Some((7, 5)));
    assert!(
        sm75.capabilities()
            .matrix_atoms
            .iter()
            .any(|s| s.a == MatrixElem::F16 && s.b == MatrixElem::F16),
        "SM75 must advertise F16 MMA"
    );
    assert!(
        !sm75.capabilities().matrix_atoms.iter().any(|s| matches!(
            s.a,
            MatrixElem::BF16 | MatrixElem::TF32 | MatrixElem::S8 | MatrixElem::NvFp4
        )),
        "SM75 must not advertise SM80/SM120 MMAs: {:?}",
        sm75.capabilities().matrix_atoms
    );
    assert!(matches!(
        sm75.dialect_floor(),
        DialectVersionFloor::CudaPtx { sm_arch: 75, .. }
    ));

    // SM80 (Ampere): F16 16x8x16, BF16, TF32, S8; no SM120 NVFP4.
    let sm80 = cuda_device_spec_from_props(None, Some((8, 0)));
    assert!(sm80
        .capabilities()
        .matrix_atoms
        .iter()
        .any(|s| s.a == MatrixElem::F16 && s.k == 16));
    assert!(sm80
        .capabilities()
        .matrix_atoms
        .iter()
        .any(|s| s.a == MatrixElem::BF16));
    assert!(sm80
        .capabilities()
        .matrix_atoms
        .iter()
        .any(|s| s.a == MatrixElem::TF32));
    assert!(sm80
        .capabilities()
        .matrix_atoms
        .iter()
        .any(|s| s.a == MatrixElem::S8));
    assert!(!has_nvfp4(&sm80));
    assert!(matches!(
        sm80.dialect_floor(),
        DialectVersionFloor::CudaPtx { sm_arch: 80, .. }
    ));

    // SM120 (Blackwell) with fp4_mma=1: advertises NVFP4 MMA, while
    // SM75 with the same properties still gates out NVFP4 MMA.
    use seismic_lang::device::{cuda, DeviceProperties};
    struct FakeCudaQueries {
        fp4_mma: bool,
    }
    impl cuda::Queries for FakeCudaQueries {
        fn multiprocessor_count(&self) -> Option<u64> {
            Some(170)
        }
        fn warp_size(&self) -> Option<u64> {
            Some(32)
        }
        fn max_threads_per_block(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_threads_per_multiprocessor(&self) -> Option<u64> {
            Some(1536)
        }
        fn max_shared_memory_per_block_optin(&self) -> Option<u64> {
            Some(99 * 1024)
        }
        fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> {
            Some(100 * 1024)
        }
        fn max_grid_dim_x(&self) -> Option<u64> {
            Some((1 << 31) - 1)
        }
        fn max_grid_dim_y(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_grid_dim_z(&self) -> Option<u64> {
            Some(65_535)
        }
        fn l2_cache_size(&self) -> Option<u64> {
            Some(96 * 1024 * 1024)
        }
        fn cooperative_launch(&self) -> Option<bool> {
            Some(true)
        }
        fn fp4_mma(&self) -> Option<bool> {
            Some(self.fp4_mma)
        }
        fn max_registers_per_thread(&self) -> Option<u64> {
            Some(255)
        }
        fn max_registers_per_block(&self) -> Option<u64> {
            Some(65_536)
        }
    }
    let fp4_props = DeviceProperties::Cuda(
        cuda::describe(&FakeCudaQueries { fp4_mma: true }, &cuda::Probed::default())
            .expect("describe SM120 CUDA"),
    );
    let sm120 = cuda_device_spec_from_props(Some(fp4_props.clone()), Some((12, 0)));
    assert!(
        has_nvfp4(&sm120),
        "SM120 with fp4_mma must advertise SM120 NVFP4 MMA"
    );
    assert!(matches!(
        sm120.dialect_floor(),
        DialectVersionFloor::CudaPtx { sm_arch: 120, .. }
    ));
    let sm75_gated = cuda_device_spec_from_props(Some(fp4_props.clone()), Some((7, 5)));
    assert!(
        !has_nvfp4(&sm75_gated),
        "SM75 must never advertise SM120 NVFP4 MMA even if fp4_mma property is set"
    );
    assert!(matches!(
        sm75_gated.dialect_floor(),
        DialectVersionFloor::CudaPtx { sm_arch: 75, .. }
    ));

    // Missing compute_capability must fail loudly instead of silently
    // downgrading to SM80 or synthesizing SM120 from fp4_mma.
    let missing_cc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        cuda_device_spec_from_props(Some(fp4_props), None)
    }));
    assert!(
        missing_cc.is_err(),
        "Absent compute_capability must panic rather than silently downgrading to SM80"
    );
}

#[test]
fn cpu_target_separates_vector_permissions_from_streaming_mode() {
    use seismic_codegen::cpu::CpuDeviceInfo;
    use seismic_lang::device::{cpu, DeviceProperties};
    use seismic_runtime::compile_bridge::{
        build_device_spec_from_discovery, CpuAmxSupport, OpenedDeviceBackendDiscovery,
    };

    struct FakeCpuQueries {
        cores: u64,
        bf16_tiles: bool,
    }
    impl cpu::Queries for FakeCpuQueries {
        fn worker_cores(&self) -> Option<u64> {
            Some(self.cores)
        }
        fn bf16_tiles(&self) -> Option<bool> {
            Some(self.bf16_tiles)
        }
    }

    let bf16_tile_props = DeviceProperties::Cpu(
        cpu::describe(
            &FakeCpuQueries {
                cores: 16,
                bf16_tiles: true,
            },
            &cpu::Probed::default(),
        )
        .expect("describe x86 AVX-512 BF16 CPU"),
    );

    // 1. x86_64 with `bf16_tiles = true` (AVX-512 BF16) must NEVER select ArmSme2,
    // even if a caller mistakenly sets `has_sme2 = true` on non-aarch64.
    let x86_info = CpuDeviceInfo {
        arch: "x86_64",
        isa: None,
        logical_cores: 16,
        physical_cores: 8,
        has_avx512vnni: true,
        has_avx512f: true,
        has_avx2: true,
        has_neon: false,
        has_neon_dotprod: false,
        has_neon_i8mm: false,
        ..Default::default()
    };
    let x86_spec = build_device_spec_from_discovery(
        PhysicalIdentity::Host {
            machine: "x86".into(),
        },
        HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &x86_info,
            props: Some(&bf16_tile_props),
            has_sme2: true,
            amx: CpuAmxSupport::NONE,
        },
        None,
    )
    .expect("x86 CPU DeviceSpec");
    assert_eq!(
        x86_spec.dialect_floor(),
        DialectVersionFloor::CpuIsa {
            simd_lanes: 16,
            arch: CpuArchKind::X86_64
        }
    );
    assert!(
        x86_spec.capabilities().matrix_atoms.is_empty(),
        "x86_64 bf16_tiles must never advertise ARM SME2 MMAs: {:?}",
        x86_spec.capabilities().matrix_atoms
    );
    assert!(!x86_spec.capabilities().packed_dots.is_empty());

    // 2. Plain AArch64 NEON (no SME2 hardware) must NEVER advertise SME2 MMAs
    // even if `bf16_tiles` is set in DeviceProperties.
    let neon_info = CpuDeviceInfo {
        arch: "aarch64",
        isa: None,
        logical_cores: 16,
        physical_cores: 8,
        has_avx512vnni: false,
        has_avx512f: false,
        has_avx2: false,
        has_neon: true,
        has_neon_dotprod: true,
        has_neon_i8mm: false,
        ..Default::default()
    };
    let neon_spec = build_device_spec_from_discovery(
        PhysicalIdentity::Host {
            machine: "arm-neon".into(),
        },
        HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &neon_info,
            props: Some(&bf16_tile_props),
            has_sme2: false,
            amx: CpuAmxSupport::NONE,
        },
        None,
    )
    .expect("NEON CPU DeviceSpec");
    assert_eq!(
        neon_spec.dialect_floor(),
        DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64
        }
    );
    assert!(neon_spec.capabilities().matrix_atoms.is_empty());
    assert!(!neon_spec.capabilities().packed_dots.is_empty());

    // 3. SME2 availability alone establishes neither the streaming vector
    // length nor permission for a particular streaming microkernel.
    let arm_props = DeviceProperties::Cpu(
        cpu::describe(
            &FakeCpuQueries {
                cores: 12,
                bf16_tiles: false,
            },
            &cpu::Probed::default(),
        )
        .expect("describe AArch64 SME2 CPU"),
    );
    let sme2_spec = build_device_spec_from_discovery(
        PhysicalIdentity::Host {
            machine: "arm-sme2".into(),
        },
        HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &neon_info,
            props: Some(&arm_props),
            has_sme2: true,
            amx: CpuAmxSupport::NONE,
        },
        None,
    )
    .expect("SME2 CPU DeviceSpec");
    assert_eq!(
        sme2_spec.dialect_floor(),
        DialectVersionFloor::CpuIsa {
            simd_lanes: 4,
            arch: CpuArchKind::Aarch64
        }
    );
    let target = seismic_codegen::cpu::CpuTarget::from_device_spec(&sme2_spec).unwrap();
    assert!(target.has_arm_sme());
    assert!(target.matrix_atoms.is_empty());
    assert_eq!(target.simd_lanes, 4);
    assert!(target.has_arm_sdot());
    assert!(!target.has_arm_usdot());
}

#[test]
fn vulkan_target_advertises_only_probed_matrix_atoms() {
    use seismic_lang::device::{vulkan, DeviceProperties, ProbeResult, Probes};
    use seismic_runtime::compile_bridge::vulkan_device_spec_from_props;

    struct FakeVulkanQueries {
        coop_mat: bool,
    }
    impl vulkan::Queries for FakeVulkanQueries {
        fn amd_compute_units(&self) -> Option<u64> {
            Some(32)
        }
        fn nv_shader_sm_count(&self) -> Option<u64> {
            None
        }
        fn fallback_units(&self) -> Option<u64> {
            Some(32)
        }
        fn subgroups(&self) -> Option<seismic_lang::device::VulkanSubgroupCapabilities> {
            Some(seismic_lang::device::VulkanSubgroupCapabilities {
                default_subgroup_size: 32,
                min_subgroup_size: 32,
                max_subgroup_size: 32,
                compute_full_subgroups: true,
                basic: true,
                vote: true,
                ballot: true,
                shuffle: true,
                arithmetic: true,
                uniform_control_flow: true,
                maximal_reconvergence: true,
                ..Default::default()
            })
        }
        fn max_compute_work_group_invocations(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_compute_shared_memory_size(&self) -> Option<u64> {
            Some(49_152)
        }
        fn max_compute_work_group_count_x(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_y(&self) -> Option<u64> {
            Some(65_535)
        }
        fn max_compute_work_group_count_z(&self) -> Option<u64> {
            Some(65_535)
        }
        fn shader_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_rounding_mode_rte_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> {
            Some(true)
        }
        fn cooperative_matrix(&self) -> Option<bool> {
            Some(self.coop_mat)
        }
        fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> {
            Some(self.coop_mat)
        }
        fn shader_rounding_mode_rte_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_buffer_float32_atomic_add(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_shared_int64_atomics(&self) -> Option<bool> {
            Some(false)
        }
        fn shader_denorm_preserve_float32(&self) -> Option<bool> {
            Some(true)
        }
        fn shader_fma_float32(&self) -> Option<bool> {
            Some(true)
        }
    }

    let mut probed = vulkan::Probed::default();
    probed
        .record("cooperative_matrix_f16", ProbeResult::Answer(1))
        .expect("record cooperative_matrix_f16 probe");

    let coop_props = DeviceProperties::Vulkan(
        vulkan::describe(&FakeVulkanQueries { coop_mat: true }, &probed)
            .expect("describe Vulkan with coop_mat"),
    );

    // Offline `vulkan_device_spec_from_props` must conservatively advertise ONLY
    // the probed F16 16x16x16 cooperative matrix atom — never synthesizing BF16
    // or S8 cooperative matrix atoms without explicit hardware query witnesses.
    let spec = vulkan_device_spec_from_props(Some(coop_props));
    assert!(matches!(
        spec.dialect_floor(),
        DialectVersionFloor::VulkanSpirv { .. }
    ));
    let atoms = &spec.capabilities().matrix_atoms;
    assert!(
        atoms.iter().any(|m| {
            m.m == 16
                && m.n == 16
                && m.k == 16
                && m.a == MatrixElem::F16
                && m.b == MatrixElem::F16
                && m.acc == MatrixElem::F32
        }),
        "Vulkan props with cooperative_matrix_f16=1 must advertise F16 16x16x16 atom: {atoms:?}"
    );
    assert!(
        !atoms
            .iter()
            .any(|m| m.a == MatrixElem::BF16 || m.b == MatrixElem::BF16),
        "Vulkan props without BF16 coopmat witness must never synthesize BF16 atom: {atoms:?}"
    );
    assert!(
        !atoms
            .iter()
            .any(|m| m.a == MatrixElem::S8 || m.b == MatrixElem::S8),
        "Vulkan props without S8 coopmat witness must never synthesize S8 atom: {atoms:?}"
    );
}
