//! Scoped memory operations, atomic updates and explicit barriers.

use super::*;

impl MslEmitter<'_> {
    pub(super) fn emit_load_acquire_u32(
        &self,
        scope: MemScope,
        base: MslU64,
        byte_offset: MslU32,
    ) -> Result<MslU32, String> {
        let (fence_scope, ptr_qual) = MslState::atomic_scope_msl(scope);
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, byte_offset.0));
        s.mark_buf_for_scope(scope, base);
        s.uses_metal_internals = true;
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        // Even identical addresses can observe different publication epochs.
        let dst = s.fresh_u32(Uniformity::Thread);
        s.emit_u32(
            dst,
            &format!("*reinterpret_cast<const volatile {ptr_qual} uint*>({ptr})"),
        );
        s.emit(&format!(
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
        ));
        Ok(dst)
    }

    pub(super) fn emit_load_acquire_u64(
        &self,
        scope: MemScope,
        base: MslU64,
        byte_offset: MslU32,
    ) -> Result<MslU64, String> {
        let (fence_scope, ptr_qual) = MslState::atomic_scope_msl(scope);
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, byte_offset.0));
        s.mark_buf_for_scope(scope, base);
        s.uses_metal_internals = true;
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let dst = s.fresh_u64_scalar(Uniformity::Thread, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            // MSL 3.2 `<metal_atomic>` restricts `atomic_load_explicit` to 32-bit
            // int/uint/float/bool (`atomic_ulong` only supports min/max). A naturally
            // aligned `volatile` (`coherent(device)` for device scope, `coherent(system)`
            // for system scope) 64-bit `ulong` load paired with a trailing `memory_order_seq_cst`
            // `atomic_thread_fence` compiles cleanly under Apple GPUCompiler and preserves
            // acquire ordering without loop hoisting.
            s.emit_u64(
                id,
                &format!("*reinterpret_cast<const volatile {ptr_qual} ulong*>({ptr})"),
            );
            s.emit(&format!(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
            ));
        }
        Ok(dst)
    }

    pub(super) fn emit_store_release_u64(
        &self,
        scope: MemScope,
        base: MslU64,
        byte_offset: MslU32,
        val: MslU64,
    ) -> Result<(), String> {
        let (fence_scope, ptr_qual) = MslState::atomic_scope_msl(scope);
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, byte_offset.0));
        let _ = s.use_u64(val);
        s.mark_buf_for_scope(scope, base);
        s.uses_metal_internals = true;
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let v_expr = s.base_expr(val);
        // Preceding `memory_order_seq_cst` `atomic_thread_fence` + `volatile`
        // (`coherent(device)` for device scope, `coherent(system)` for system scope)
        // 64-bit `ulong` store gives release ordering under MSL 3.2 where
        // `atomic_store_explicit` rejects `atomic_ulong`.
        s.emit(&format!(
            "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
        ));
        s.emit(&format!(
            "*reinterpret_cast<volatile {ptr_qual} ulong*>({ptr}) = {v_expr};"
        ));
        Ok(())
    }

    pub(super) fn emit_atomic_rmw_u32(
        &self,
        op: AtomicRmw,
        scope: MemScope,
        base: MslU64,
        byte_offset: MslU32,
        val: MslU32,
        cmp: Option<MslU32>,
    ) -> Result<MslU32, String> {
        if matches!(op, AtomicRmw::CasU32) && cmp.is_none() {
            return Err("AtomicRmw::CasU32 requires cmp operand".to_string());
        }
        let (fence_scope, _) = MslState::atomic_scope_msl(scope);
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, byte_offset.0),
            ValueKey::new(RegClass::U32, val.0),
        ]);
        if let Some(c) = cmp {
            let _ = s.verifier.use_val(ValueKey::new(RegClass::U32, c.0));
        }
        s.mark_buf_for_scope(scope, base);
        let ptr_qual = s.atomic_rmw_ptr_qual(scope, base);
        let ptr = s.global_byte_ptr_expr(base, byte_offset);
        let dst = s.fresh_u32(Uniformity::Thread);
        let needs_fence = matches!(
            scope,
            MemScope::Workgroup | MemScope::Device | MemScope::System
        );
        if needs_fence {
            s.uses_metal_internals = true;
            s.emit(&format!(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
            ));
        }
        match op {
            AtomicRmw::AddU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_fetch_add_explicit(reinterpret_cast<{ptr_qual} atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
            }
            AtomicRmw::ExchU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_exchange_explicit(reinterpret_cast<{ptr_qual} atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
            }
            AtomicRmw::CasU32 => {
                let cmp_reg = cmp.expect("checked above");
                s.emit_u32_mut(dst, &format!("u32_{}", cmp_reg.0));
                s.emit(&format!(
                    "while (!atomic_compare_exchange_weak_explicit(reinterpret_cast<{ptr_qual} atomic_uint*>({ptr}), &u32_{dst_id}, u32_{val_id}, memory_order_relaxed, memory_order_relaxed) && u32_{dst_id} == u32_{cmp_id}) {{}}",
                    dst_id = dst.0,
                    val_id = val.0,
                    cmp_id = cmp_reg.0,
                ));
            }
            AtomicRmw::MaxU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_fetch_max_explicit(reinterpret_cast<{ptr_qual} atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
            }
            AtomicRmw::MinU32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "atomic_fetch_min_explicit(reinterpret_cast<{ptr_qual} atomic_uint*>({ptr}), u32_{}, memory_order_relaxed)",
                        val.0
                    ),
                );
            }
            AtomicRmw::MaxS32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "as_type<uint>(atomic_fetch_max_explicit(reinterpret_cast<{ptr_qual} atomic_int*>({ptr}), as_type<int>(u32_{}), memory_order_relaxed))",
                        val.0
                    ),
                );
            }
            AtomicRmw::MinS32 => {
                s.emit_u32(
                    dst,
                    &format!(
                        "as_type<uint>(atomic_fetch_min_explicit(reinterpret_cast<{ptr_qual} atomic_int*>({ptr}), as_type<int>(u32_{}), memory_order_relaxed))",
                        val.0
                    ),
                );
            }
        }
        if needs_fence {
            s.emit(&format!(
                "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, {fence_scope});"
            ));
        }
        Ok(dst)
    }
}

impl MslState {
    pub(super) fn barrier_explicit(
        &mut self,
        exec: ExecScope,
        mem: MemScope,
        _order: MemOrder,
        domain: MemDomain,
    ) {
        self.verifier.check_barrier(exec);
        let fence = if domain != MemDomain::Shared {
            match mem {
                MemScope::Subgroup | MemScope::Workgroup => None,
                MemScope::Device => Some(
                    "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);",
                ),
                MemScope::System => {
                    self.require_feature(
                        MslFeature::MetalInternalsCoherent,
                        "barrier_explicit(System)",
                    );
                    Some(
                        "atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));",
                    )
                }
            }
        } else {
            None
        };
        if let Some(f) = fence {
            self.emit(f);
        }
        let flags = match domain {
            MemDomain::Shared => "mem_flags::mem_threadgroup",
            MemDomain::Device => "mem_flags::mem_device",
            MemDomain::SharedAndDevice => "mem_flags::mem_device | mem_flags::mem_threadgroup",
        };
        match exec {
            ExecScope::Workgroup => self.emit(&format!("threadgroup_barrier({flags});")),
            ExecScope::Subgroup => self.emit(&format!("simdgroup_barrier({flags});")),
        }
        if let Some(f) = fence {
            self.emit(f);
        }
    }
}
