//! Predicates, selections and structured branch and loop merges.

use super::*;

fn cmp_opcode(c: SimtCmp) -> u16 {
    match c {
        SimtCmp::Eq => op::I_EQUAL,
        SimtCmp::Ne => op::I_NOT_EQUAL,
        SimtCmp::Lt => op::U_LESS_THAN,
        SimtCmp::Le => op::U_LESS_THAN_EQUAL,
        SimtCmp::Gt => op::U_GREATER_THAN,
        SimtCmp::Ge => op::U_GREATER_THAN_EQUAL,
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_cmp_u32(&self, op_cmp: SimtCmp, a: SpirvU32, b: SpirvU32) -> SpirvPred {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, SpirvState::ref_id(a.0));
        let kb = ValueKey::new(RegClass::U32, SpirvState::ref_id(b.0));
        let base_u = s.use_u32(a).join(s.use_u32(b));
        let ty = s.ty_bool();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let ac = s.const_u32_rev.get(&a_id).copied();
        let bc = s.const_u32_rev.get(&b_id).copied();
        let sg = s.subgroup_width();
        let bt = s.meta.map(|m| m.block_threads);
        let u = s
            .fn_scope
            .verifier
            .cmp_u32_uniformity(op_cmp, ka, kb, base_u, ac, bc, sg, bt);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::Pred, dst, u);
        s.emit_body(cmp_opcode(op_cmp), &[ty, dst, a_id, b_id]);
        SpirvPred(dst)
    }

    pub(super) fn lower_cmp_u64(&self, op_cmp: SimtCmp, a: SpirvU64, b: SpirvU64) -> SpirvPred {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(a).join(s.use_u64(b));
        let ty = s.ty_bool();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::Pred, dst, u);
        s.emit_body(cmp_opcode(op_cmp), &[ty, dst, a_id, b_id]);
        SpirvPred(dst)
    }

    pub(super) fn lower_and_pred(&self, a: SpirvPred, b: SpirvPred) -> SpirvPred {
        let mut s = self.state.borrow_mut();
        let u = s.use_pred(a).join(s.use_pred(b));
        let ty = s.ty_bool();
        let dst = s.fresh_id();
        s.define_ssa(RegClass::Pred, dst, u);
        s.emit_body(op::LOGICAL_AND, &[ty, dst, a.0, b.0]);
        SpirvPred(dst)
    }

    pub(super) fn lower_selp_u32(&self, t: SpirvU32, f: SpirvU32, p: SpirvPred) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(t).join(s.use_u32(f)).join(s.use_pred(p));
        let ty = s.ty_u32();
        let t_id = s.read_u32(t);
        let f_id = s.read_u32(f);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::SELECT, &[ty, dst, p.0, t_id, f_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_selp_f32(&self, t: SpirvF32, f: SpirvF32, p: SpirvPred) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(t).join(s.use_f32(f)).join(s.use_pred(p));
        let ty = s.ty_f32();
        let t_id = s.read_f32(t);
        let f_id = s.read_f32(f);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::SELECT, &[ty, dst, p.0, t_id, f_id]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_exit_unless(&self, valid: SpirvPred) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.fn_scope.verifier.record_lane_exit(valid.0);
        let fail = s.fresh_id();
        let resume = s.fresh_id();
        s.emit_body(op::SELECTION_MERGE, &[resume, 0]);
        s.emit_body(op::BRANCH_CONDITIONAL, &[valid.0, resume, fail]);
        s.emit_body(op::LABEL, &[fail]);
        s.emit_body(op::RETURN, &[]);
        s.emit_body(op::LABEL, &[resume]);
        Ok(())
    }

    pub(super) fn lower_if_else<F1, F2>(&self, pred: SpirvPred, then_fn: F1, else_fn: F2) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        let (then_lbl, else_lbl, merge_lbl, pred_u) = {
            let mut s = self.state.borrow_mut();
            let pu = s.use_pred(pred);
            let t = s.fresh_id();
            let e = s.fresh_id();
            let m = s.fresh_id();
            s.emit_body(op::SELECTION_MERGE, &[m, 0]);
            s.emit_body(op::BRANCH_CONDITIONAL, &[pred.0, t, e]);
            s.emit_body(op::LABEL, &[t]);
            s.fn_scope.verifier.scopes.push_scope(pu);
            (t, e, m, pu)
        };
        let _ = then_lbl;

        let then_res = then_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.fn_scope.verifier.scopes.pop_scope();
            s.emit_body(op::BRANCH, &[merge_lbl]);
            s.emit_body(op::LABEL, &[else_lbl]);
            s.fn_scope.verifier.scopes.push_scope(pred_u);
        }
        if let Err(err) = then_res {
            self.state.borrow_mut().fn_scope.verifier.scopes.pop_scope();
            return Err(err);
        }

        let else_res = else_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.fn_scope.verifier.scopes.pop_scope();
            s.emit_body(op::BRANCH, &[merge_lbl]);
            s.emit_body(op::LABEL, &[merge_lbl]);
        }
        else_res
    }

    pub(super) fn lower_for_loop_u32<F>(
        &self,
        init: SpirvU32,
        limit: SpirvU32,
        step: SpirvU32,
        unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, SpirvU32) -> Result<(), String>,
    {
        let (idx_var, header_lbl, continue_lbl, merge_lbl, step_id) = {
            let mut s = self.state.borrow_mut();
            let loop_u = s
                .use_u32(init)
                .join(s.use_u32(limit))
                .join(s.use_u32(step));
            let u32_ty = s.ty_u32();
            let bool_ty = s.ty_bool();
            let init_id = s.read_u32(init);
            let limit_id = s.read_u32(limit);
            let step_id = s.read_u32(step);

            let idx_var = s.alloc_func_var(u32_ty, None);
            s.emit_body(op::STORE, &[idx_var, init_id]);

            let header = s.fresh_id();
            let body_lbl = s.fresh_id();
            let cont = s.fresh_id();
            let merge = s.fresh_id();

            let loop_ctrl = match unroll {
                None => 0u32,           // None
                Some(0 | 1) => 2u32,    // DontUnroll
                Some(_) => 1u32,        // Unroll
            };

            s.emit_body(op::BRANCH, &[header]);
            s.emit_body(op::LABEL, &[header]);
            let cur = s.fresh_id();
            s.emit_body(op::LOAD, &[u32_ty, cur, idx_var]);
            let cond = s.fresh_id();
            s.emit_body(op::U_LESS_THAN, &[bool_ty, cond, cur, limit_id]);
            s.emit_body(op::LOOP_MERGE, &[merge, cont, loop_ctrl]);
            s.emit_body(op::BRANCH_CONDITIONAL, &[cond, body_lbl, merge]);
            s.emit_body(op::LABEL, &[body_lbl]);

            s.fn_scope.verifier.scopes.push_scope(loop_u);
            s.define_ssa(RegClass::U32, idx_var, loop_u);

            (idx_var, header, cont, merge, step_id)
        };

        let body_res = body(self, SpirvU32(SpirvRef::Var(idx_var)));

        {
            let mut s = self.state.borrow_mut();
            s.fn_scope.verifier.scopes.pop_scope();
            let u32_ty = s.ty_u32();
            s.emit_body(op::BRANCH, &[continue_lbl]);
            s.emit_body(op::LABEL, &[continue_lbl]);
            let prev = s.fresh_id();
            s.emit_body(op::LOAD, &[u32_ty, prev, idx_var]);
            let next = s.fresh_id();
            s.emit_body(op::I_ADD, &[u32_ty, next, prev, step_id]);
            s.emit_body(op::STORE, &[idx_var, next]);
            s.emit_body(op::BRANCH, &[header_lbl]);
            s.emit_body(op::LABEL, &[merge_lbl]);
        }
        body_res
    }

    pub(super) fn lower_while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<SpirvPred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        let (header_lbl, body_lbl, continue_lbl, merge_lbl) = {
            let mut s = self.state.borrow_mut();
            let header = s.fresh_id();
            let cond_lbl = s.fresh_id();
            let body_lbl = s.fresh_id();
            let cont = s.fresh_id();
            let merge = s.fresh_id();

            s.emit_body(op::BRANCH, &[header]);
            s.emit_body(op::LABEL, &[header]);
            s.emit_body(op::LOOP_MERGE, &[merge, cont, 0]);
            s.emit_body(op::BRANCH, &[cond_lbl]);
            s.emit_body(op::LABEL, &[cond_lbl]);
            let cur_u = s.fn_scope.verifier.scopes.current_uniformity();
            s.fn_scope.verifier.scopes.push_scope(cur_u);
            (header, body_lbl, cont, merge)
        };

        let pred = match cond(self) {
            Ok(p) => p,
            Err(e) => {
                self.state.borrow_mut().fn_scope.verifier.scopes.pop_scope();
                return Err(e);
            }
        };
        {
            let mut s = self.state.borrow_mut();
            let pu = s.use_pred(pred);
            s.emit_body(op::BRANCH_CONDITIONAL, &[pred.0, body_lbl, merge_lbl]);
            s.emit_body(op::LABEL, &[body_lbl]);
            s.fn_scope.verifier.scopes.push_scope(pu);
        }

        let body_res = body(self);
        {
            let mut s = self.state.borrow_mut();
            s.fn_scope.verifier.scopes.pop_scope();
            s.fn_scope.verifier.scopes.pop_scope();
            s.emit_body(op::BRANCH, &[continue_lbl]);
            s.emit_body(op::LABEL, &[continue_lbl]);
            s.emit_body(op::BRANCH, &[header_lbl]);
            s.emit_body(op::LABEL, &[merge_lbl]);
        }
        body_res
    }
}
