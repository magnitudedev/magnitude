//! Predicates, loop-carried cells and structured verifier scopes.

use super::*;

fn cmp_op_str(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "==",
        SimtCmp::Ne => "!=",
        SimtCmp::Lt => "<",
        SimtCmp::Le => "<=",
        SimtCmp::Gt => ">",
        SimtCmp::Ge => ">=",
    }
}

impl MslState {
    pub(super) fn alloc_f32(&mut self, init: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, init.0));
        let dst = self.fresh_f32_mut(u);
        self.emit_f32_mut(dst, &format!("f32_{}", init.0));
        dst
    }

    pub(super) fn assign_f32(&mut self, dst: MslF32, val: MslF32) {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        self.verifier
            .assign_mutable(ValueKey::new(RegClass::F32, dst.0), u);
        self.emit(&format!("f32_{} = f32_{};", dst.0, val.0));
    }

    pub(super) fn alloc_f16x2(&mut self, init: MslF16x2) -> MslF16x2 {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::F16x2, init.0));
        let dst = self.fresh_f16x2_mut(u);
        self.emit_f16x2_mut(dst, &format!("h2_{}", init.0));
        dst
    }

    pub(super) fn assign_f16x2(&mut self, dst: MslF16x2, val: MslF16x2) {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F16x2, val.0));
        self.verifier
            .assign_mutable(ValueKey::new(RegClass::F16x2, dst.0), u);
        self.emit(&format!("h2_{} = h2_{};", dst.0, val.0));
    }

    pub(super) fn alloc_u32(&mut self, init: MslU32) -> MslU32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, init.0));
        let dst = self.fresh_u32_mut(u);
        // Mutable cell: intentionally NOT recorded in const_u32s.
        self.emit_u32_mut(dst, &format!("u32_{}", init.0));
        dst
    }

    pub(super) fn assign_u32(&mut self, dst: MslU32, val: MslU32) {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, val.0));
        self.verifier
            .assign_mutable(ValueKey::new(RegClass::U32, dst.0), u);
        self.const_u32s.remove(&dst.0);
        self.emit(&format!("u32_{} = u32_{};", dst.0, val.0));
    }

    pub(super) fn alloc_u64(&mut self, init: MslU64) -> MslU64 {
        let u = self.use_u64(init);
        let init_coh = self.base_coherence(init);
        if init_coh != StorageCoherence::DeviceLocal {
            self.require_feature(MslFeature::MetalInternalsCoherent, "alloc_u64(coherent)");
        }
        match init {
            MslU64::Buf(ord)
            | MslU64::Ptr {
                buf_ordinal: ord, ..
            } => {
                let src = self.base_expr(init);
                let dst = self.fresh_ptr_mut(ord, u, init_coh);
                if let MslU64::Ptr { id, .. } = dst {
                    self.emit_ptr(id, ord, &src);
                }
                dst
            }
            MslU64::Scalar(src_id) => {
                let dst = self.fresh_u64_scalar_mut(u, init_coh);
                if let MslU64::Scalar(id) = dst {
                    self.emit_u64_mut(id, &format!("u64_{src_id}"));
                }
                dst
            }
        }
    }

    pub(super) fn assign_u64(&mut self, dst: MslU64, val: MslU64) {
        let u = self.use_u64(val);
        if let Some(key) = Self::u64_value_key(dst) {
            self.verifier.assign_mutable(key, u);
        }
        let val_coh = self.base_coherence(val);
        if val_coh != StorageCoherence::DeviceLocal {
            match dst {
                MslU64::Buf(ord) => self.promote_buf_coherence(ord, val_coh),
                MslU64::Ptr { id, .. } => {
                    self.require_feature(
                        MslFeature::MetalInternalsCoherent,
                        "assign_u64(coherent)",
                    );
                    let slot = &mut self.ptr_coherence[id as usize];
                    *slot = slot.merge(val_coh);
                }
                MslU64::Scalar(id) => {
                    self.require_feature(
                        MslFeature::MetalInternalsCoherent,
                        "assign_u64(coherent)",
                    );
                    let slot = &mut self.scalar_coherence[id as usize];
                    *slot = slot.merge(val_coh);
                }
            }
        }
        let d = self.base_expr(dst);
        let v = self.base_expr(val);
        self.emit(&format!("{d} = {v};"));
    }

    pub(super) fn cmp_u32(&mut self, op: SimtCmp, a: MslU32, b: MslU32) -> MslPred {
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let base_u = self.verifier.join_uses(&[ka, kb]);
        let ac = self.const_u32s.get(&a.0).copied();
        let bc = self.const_u32s.get(&b.0).copied();
        let bt = self.meta.map(|m| m.block_threads);
        let u = self
            .verifier
            .cmp_u32_uniformity(op, ka, kb, base_u, ac, bc, 32, bt);
        let dst = self.fresh_pred(u);
        self.emit_pred(dst, &format!("({a} {} {b})", cmp_op_str(op)));
        dst
    }

    pub(super) fn cmp_u64(&mut self, op: SimtCmp, a: MslU64, b: MslU64) -> MslPred {
        let u = self.use_u64(a).join(self.use_u64(b));
        let ae = self.base_expr(a);
        let be = self.base_expr(b);
        let dst = self.fresh_pred(u);
        self.emit_pred(dst, &format!("({ae} {} {be})", cmp_op_str(op)));
        dst
    }

    pub(super) fn and_pred(&mut self, a: MslPred, b: MslPred) -> MslPred {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::Pred, a.0))
            .join(self.verifier.use_val(ValueKey::new(RegClass::Pred, b.0)));
        let dst = self.fresh_pred(u);
        self.emit_pred(dst, &format!("({a} && {b})"));
        dst
    }

    pub(super) fn selp_u32(&mut self, t: MslU32, f: MslU32, p: MslPred) -> MslU32 {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::U32, t.0))
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, f.0)))
            .join(self.verifier.use_val(ValueKey::new(RegClass::Pred, p.0)));
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("({p} ? {t} : {f})"));
        dst
    }

    pub(super) fn selp_f32(&mut self, t: MslF32, f: MslF32, p: MslPred) -> MslF32 {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::F32, t.0))
            .join(self.verifier.use_val(ValueKey::new(RegClass::F32, f.0)))
            .join(self.verifier.use_val(ValueKey::new(RegClass::Pred, p.0)));
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("({p} ? {t} : {f})"));
        dst
    }

    pub(super) fn exit_unless(&mut self, valid: MslPred) -> Result<(), String> {
        self.verifier.record_lane_exit(valid.0);
        self.emit(&format!("if (!{valid}) return;"));
        Ok(())
    }
}

impl MslEmitter<'_> {
    pub(super) fn emit_if_else<F1, F2>(
        &self,
        pred: MslPred,
        then_fn: F1,
        else_fn: F2,
    ) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        let pred_u = {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.emit(&format!("if ({pred}) {{"));
            s.indent += 1;
            s.verifier.scopes.push_scope(pu);
            pu
        };
        let then_res = then_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("} else {");
            s.indent += 1;
            s.verifier.scopes.push_scope(pred_u);
        }
        if let Err(err) = then_res {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            return Err(err);
        }

        let else_res = else_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("}");
        }
        else_res
    }

    pub(super) fn emit_for_loop_u32<F>(
        &self,
        init: MslU32,
        limit: MslU32,
        step: MslU32,
        unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, MslU32) -> Result<(), String>,
    {
        let idx = {
            let mut s = self.state.borrow_mut();
            let loop_u = s
                .verifier
                .use_val(ValueKey::new(RegClass::U32, init.0))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, limit.0)))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, step.0)));
            if let Some(u) = unroll {
                if u <= 1 {
                    s.emit("#pragma clang loop unroll(disable)");
                } else {
                    s.emit(&format!("#pragma clang loop unroll_count({u})"));
                }
            }
            s.verifier.scopes.push_scope(loop_u);
            let idx = s.fresh_u32(loop_u);
            s.emit(&format!(
                "for (uint {idx} = {init}; {idx} < {limit}; {idx} += {step}) {{"
            ));
            s.indent += 1;
            idx
        };

        let body_res = body(self, idx);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("}");
        }
        body_res
    }

    pub(super) fn emit_while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<MslPred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        {
            let mut s = self.state.borrow_mut();
            s.emit("while (true) {");
            s.indent += 1;
            let cur_u = s.verifier.scopes.current_uniformity();
            s.verifier.scopes.push_scope(cur_u);
        }
        let pred = match cond(self) {
            Ok(p) => p,
            Err(e) => {
                let mut s = self.state.borrow_mut();
                s.verifier.scopes.pop_scope();
                s.indent -= 1;
                s.emit("}");
                return Err(e);
            }
        };
        {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.emit(&format!("if (!{pred}) {{ break; }}"));
            s.verifier.scopes.push_scope(pu);
        }

        let body_res = body(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("}");
        }
        body_res
    }
}
