//! Scope validation, atomic access and explicit Vulkan memory barriers.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpirvMemOp {
    AtomicLoadAcquire,
    AtomicStoreRelease,
    AtomicRmwAcqRel,
    AtomicCasUnequalAcquire,
    Barrier(MemDomain),
}

impl<'d> SpirvState<'d> {
    /// Single-owner `MemScope` -> `(scope_id, memory_semantics)` mapper shared by
    /// all acquire/release loads/stores, atomic RMWs, and explicit control barriers.
    fn map_mem_scope_semantics(
        &mut self,
        mem_scope: MemScope,
        op: SpirvMemOp,
    ) -> Result<(u32, u32), String> {
        let spv_scope = match mem_scope {
            MemScope::Subgroup => scope::SUBGROUP,
            MemScope::Workgroup => scope::WORKGROUP,
            MemScope::Device => {
                self.capabilities
                    .insert(cap::VULKAN_MEMORY_MODEL_DEVICE_SCOPE);
                scope::DEVICE
            }
            MemScope::System => {
                return Err(
                    "MemScope::System is forbidden on Vulkan SPIR-V (non-parked boundary rule: host waits must be split at publication)"
                        .to_string(),
                );
            }
        };
        let atomic_domain = mem_sem::UNIFORM_MEMORY
            | if mem_scope == MemScope::Workgroup {
                mem_sem::WORKGROUP_MEMORY
            } else {
                0
            };
        let sem = match op {
            SpirvMemOp::AtomicLoadAcquire => mem_sem::ACQUIRE | atomic_domain,
            SpirvMemOp::AtomicStoreRelease => mem_sem::RELEASE | atomic_domain,
            SpirvMemOp::AtomicRmwAcqRel => mem_sem::ACQUIRE_RELEASE | atomic_domain,
            SpirvMemOp::AtomicCasUnequalAcquire => mem_sem::ACQUIRE | atomic_domain,
            SpirvMemOp::Barrier(MemDomain::Shared) => mem_sem::WORKGROUP_BARRIER,
            SpirvMemOp::Barrier(MemDomain::Device) => mem_sem::DEVICE_BARRIER,
            SpirvMemOp::Barrier(MemDomain::SharedAndDevice) => mem_sem::VULKAN_BARRIER,
        };
        Ok((spv_scope, sem))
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
                self.fn_scope.collective_after_branch |= self.fn_scope.saw_conditional_branch;
                scope::SUBGROUP
            }
        };
        match (exec, mem) {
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
            (ExecScope::Subgroup, MemScope::Subgroup)
            | (ExecScope::Workgroup, MemScope::Workgroup)
            | (_, MemScope::Device) => {}
        }
        let (mem_sc_val, sem_val) = self
            .map_mem_scope_semantics(mem, SpirvMemOp::Barrier(domain))
            .expect("MemScope::System rejected above");
        let exec_sc = self.get_const_u32(exec_sc_val);
        let mem_sc = self.get_const_u32(mem_sc_val);
        let sem = self.get_const_u32(sem_val);
        self.emit_body(op::CONTROL_BARRIER, &[exec_sc, mem_sc, sem]);
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_load_acquire_u32(
        &self,
        mem_scope: MemScope,
        base: SpirvU64,
        byte_offset: SpirvU32,
    ) -> Result<SpirvU32, String> {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let (spv_scope, sem) =
            s.map_mem_scope_semantics(mem_scope, SpirvMemOp::AtomicLoadAcquire)?;
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u32_ty, base, byte_offset);
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(sem);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, Uniformity::Thread);
        s.emit_body(op::ATOMIC_LOAD, &[u32_ty, dst, ptr, sc_c, sem_c]);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    pub(super) fn lower_load_acquire_u64(
        &self,
        mem_scope: MemScope,
        base: SpirvU64,
        byte_offset: SpirvU32,
    ) -> Result<SpirvU64, String> {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let (spv_scope, sem) =
            s.map_mem_scope_semantics(mem_scope, SpirvMemOp::AtomicLoadAcquire)?;
        s.require_cap(
            SpirvCapFlags::INT64_ATOMICS,
            cap::INT64_ATOMICS,
            (1, 5),
            "atomic_load_u64",
        )?;
        let u64_ty = s.ty_u64();
        let ptr = s.bda_ptr(u64_ty, base, byte_offset);
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(sem);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, Uniformity::Thread);
        s.emit_body(op::ATOMIC_LOAD, &[u64_ty, dst, ptr, sc_c, sem_c]);
        Ok(SpirvU64(SpirvRef::Ssa(dst)))
    }

    pub(super) fn lower_store_release_u64(
        &self,
        mem_scope: MemScope,
        base: SpirvU64,
        byte_offset: SpirvU32,
        val: SpirvU64,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let _ = s.use_u64(val);
        let (spv_scope, sem) =
            s.map_mem_scope_semantics(mem_scope, SpirvMemOp::AtomicStoreRelease)?;
        s.require_cap(
            SpirvCapFlags::INT64_ATOMICS,
            cap::INT64_ATOMICS,
            (1, 5),
            "atomic_store_u64",
        )?;
        let u64_ty = s.ty_u64();
        let ptr = s.bda_ptr(u64_ty, base, byte_offset);
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(sem);
        let val_id = s.read_u64(val);
        s.emit_body(op::ATOMIC_STORE, &[ptr, sc_c, sem_c, val_id]);
        Ok(())
    }

    pub(super) fn lower_atomic_rmw_u32(
        &self,
        rmw: AtomicRmw,
        mem_scope: MemScope,
        base: SpirvU64,
        byte_offset: SpirvU32,
        val: SpirvU32,
        cmp: Option<SpirvU32>,
    ) -> Result<SpirvU32, String> {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let _ = s.use_u32(val);
        if let Some(cmp_v) = cmp {
            let _ = s.use_u32(cmp_v);
        }
        let (spv_scope, sem) =
            s.map_mem_scope_semantics(mem_scope, SpirvMemOp::AtomicRmwAcqRel)?;
        let u32_ty = s.ty_u32();
        let sc_c = s.get_const_u32(spv_scope);
        let sem_c = s.get_const_u32(sem);
        let val_id = s.read_u32(val);

        let dst = match rmw {
            AtomicRmw::AddU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(op::ATOMIC_I_ADD, &[u32_ty, dst, ptr, sc_c, sem_c, val_id]);
                dst
            }
            AtomicRmw::ExchU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(
                    op::ATOMIC_EXCHANGE,
                    &[u32_ty, dst, ptr, sc_c, sem_c, val_id],
                );
                dst
            }
            AtomicRmw::CasU32 => {
                let cmp_v =
                    cmp.ok_or_else(|| "AtomicRmw::CasU32 requires cmp operand".to_string())?;
                let (_, unequal_sem) =
                    s.map_mem_scope_semantics(mem_scope, SpirvMemOp::AtomicCasUnequalAcquire)?;
                let unequal_sem_c = s.get_const_u32(unequal_sem);
                let cmp_id = s.read_u32(cmp_v);
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(
                    op::ATOMIC_COMPARE_EXCHANGE,
                    &[u32_ty, dst, ptr, sc_c, sem_c, unequal_sem_c, val_id, cmp_id],
                );
                dst
            }
            AtomicRmw::MaxU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(op::ATOMIC_U_MAX, &[u32_ty, dst, ptr, sc_c, sem_c, val_id]);
                dst
            }
            AtomicRmw::MinU32 => {
                let ptr = s.bda_ptr(u32_ty, base, byte_offset);
                let dst = s.fresh_id();
                s.emit_body(op::ATOMIC_U_MIN, &[u32_ty, dst, ptr, sc_c, sem_c, val_id]);
                dst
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
                dst
            }
        };
        s.define_ssa(RegClass::U32, dst, Uniformity::Thread);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    pub(super) fn lower_barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        order: MemOrder,
        domain: MemDomain,
    ) {
        let mut s = self.state.borrow_mut();
        s.fn_scope.verifier.check_barrier(exec);
        s.emit_barrier_explicit(exec, mem, order, domain);
    }
}
