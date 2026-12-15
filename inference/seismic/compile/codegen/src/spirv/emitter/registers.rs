//! Function variables, register reads and assignments to loop-carried cells.

use super::*;

impl<'d> SpirvState<'d> {
    // ---- Function-local variable helpers ----

    pub(super) fn alloc_func_var(
        &mut self,
        value_ty: u32,
        init_uniformity: Option<Uniformity>,
    ) -> u32 {
        let byte_size = if Some(value_ty) == self.t_u64 {
            8
        } else if Some(value_ty) == self.t_v4u32 {
            16
        } else if Some(value_ty) == self.t_v3u32 {
            12
        } else if Some(value_ty) == self.t_v2f32 || Some(value_ty) == self.t_v2u32 {
            8
        } else if Some(value_ty) == self.t_u16
            || Some(value_ty) == self.t_f16
            || Some(value_ty) == self.t_bf16
        {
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
        if let Some(u) = init_uniformity {
            if let Some(rc) = self.reg_class_for_ty(value_ty) {
                self.fn_scope
                    .verifier
                    .define_mutable(ValueKey::new(rc, var_id), u);
            }
        }
        let mut inst = Vec::with_capacity(4);
        push_inst(&mut inst, op::VARIABLE, &[ptr_ty, var_id, sc::FUNCTION]);
        self.fn_scope.func_vars.push(inst);
        var_id
    }

    pub(super) fn read_u32(&mut self, r: SpirvU32) -> u32 {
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

    pub(super) fn read_u64(&mut self, r: SpirvU64) -> u32 {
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

    pub(super) fn read_f32(&mut self, r: SpirvF32) -> u32 {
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

    pub(super) fn read_f16x2(&mut self, r: SpirvF16x2) -> u32 {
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
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_const_u32(&self, v: u32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let id = s.get_const_u32(v);
        SpirvU32(SpirvRef::Ssa(id))
    }

    pub(super) fn lower_alloc_f32(&self, init: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(init);
        let ty = s.ty_f32();
        let var = s.alloc_func_var(ty, Some(u));
        let init_id = s.read_f32(init);
        s.emit_body(op::STORE, &[var, init_id]);
        SpirvF32(SpirvRef::Var(var))
    }

    pub(super) fn lower_assign_f32(&self, dst: SpirvF32, val: SpirvF32) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_f32 called on non-mutable SSA value");
        };
        let u = s.use_f32(val);
        s.fn_scope
            .verifier
            .assign_mutable(ValueKey::new(RegClass::F32, var), u);
        let val_id = s.read_f32(val);
        s.emit_body(op::STORE, &[var, val_id]);
    }

    pub(super) fn lower_alloc_f16x2(&self, init: SpirvF16x2) -> SpirvF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f16x2(init);
        let ty = s.ty_v2f16();
        let var = s.alloc_func_var(ty, Some(u));
        let init_id = s.read_f16x2(init);
        s.emit_body(op::STORE, &[var, init_id]);
        SpirvF16x2(SpirvRef::Var(var))
    }

    pub(super) fn lower_assign_f16x2(&self, dst: SpirvF16x2, val: SpirvF16x2) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_f16x2 called on non-mutable SSA value");
        };
        let u = s.use_f16x2(val);
        s.fn_scope
            .verifier
            .assign_mutable(ValueKey::new(RegClass::F16x2, var), u);
        let val_id = s.read_f16x2(val);
        s.emit_body(op::STORE, &[var, val_id]);
    }

    pub(super) fn lower_alloc_u32(&self, init: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(init);
        let ty = s.ty_u32();
        let var = s.alloc_func_var(ty, Some(u));
        let init_id = s.read_u32(init);
        s.emit_body(op::STORE, &[var, init_id]);
        SpirvU32(SpirvRef::Var(var))
    }

    pub(super) fn lower_assign_u32(&self, dst: SpirvU32, val: SpirvU32) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_u32 called on non-mutable SSA value");
        };
        let u = s.use_u32(val);
        s.fn_scope
            .verifier
            .assign_mutable(ValueKey::new(RegClass::U32, var), u);
        let val_id = s.read_u32(val);
        s.emit_body(op::STORE, &[var, val_id]);
    }

    pub(super) fn lower_alloc_u64(&self, init: SpirvU64) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(init);
        let ty = s.ty_u64();
        let var = s.alloc_func_var(ty, Some(u));
        let init_id = s.read_u64(init);
        s.emit_body(op::STORE, &[var, init_id]);
        s.propagate_u64_coherence(var, init);
        SpirvU64(SpirvRef::Var(var))
    }

    pub(super) fn lower_assign_u64(&self, dst: SpirvU64, val: SpirvU64) {
        let mut s = self.state.borrow_mut();
        let SpirvRef::Var(var) = dst.0 else {
            panic!("assign_u64 called on non-mutable SSA value");
        };
        let u = s.use_u64(val);
        s.fn_scope
            .verifier
            .assign_mutable(ValueKey::new(RegClass::U64, var), u);
        let val_id = s.read_u64(val);
        s.emit_body(op::STORE, &[var, val_id]);
        s.propagate_u64_coherence(var, val);
    }
}
