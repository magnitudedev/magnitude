use super::*;

impl PtxEmitter<'_> {
    // ---- Predicates & Structured Control Flow ----

    pub(super) fn emit_cmp_u32(&self, op: SimtCmp, a: PtxU32, b: PtxU32) -> PtxPred {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let base_u = s.verifier.join_uses(&[ka, kb]);
        let ac = s.const_u32s.get(&a.0).copied();
        let bc = s.const_u32s.get(&b.0).copied();
        let bt = s.meta.map(|m| m.block_threads);
        let u = s
            .verifier
            .cmp_u32_uniformity(op, ka, kb, base_u, ac, bc, 32, bt);
        let dst = s.fresh_pred(u);
        s.emit(&format!("setp.{}.u32 {dst}, {a}, {b};", cmp_str(op)));
        dst
    }

    pub(super) fn emit_cmp_u64(&self, op: SimtCmp, a: PtxU64, b: PtxU64) -> PtxPred {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U64, a.0),
            ValueKey::new(RegClass::U64, b.0),
        ]);
        let dst = s.fresh_pred(u);
        s.emit(&format!("setp.{}.u64 {dst}, {a}, {b};", cmp_str(op)));
        dst
    }

    pub(super) fn emit_and_pred(&self, a: PtxPred, b: PtxPred) -> PtxPred {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::Pred, a.0),
            ValueKey::new(RegClass::Pred, b.0),
        ]);
        let dst = s.fresh_pred(u);
        s.emit(&format!("and.pred {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_selp_u32(&self, t: PtxU32, f: PtxU32, p: PtxPred) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, t.0),
            ValueKey::new(RegClass::U32, f.0),
            ValueKey::new(RegClass::Pred, p.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("selp.u32 {dst}, {t}, {f}, {p};"));
        dst
    }

    pub(super) fn emit_selp_f32(&self, t: PtxF32, f: PtxF32, p: PtxPred) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, t.0),
            ValueKey::new(RegClass::F32, f.0),
            ValueKey::new(RegClass::Pred, p.0),
        ]);
        let dst = s.fresh_f32(u);
        s.emit(&format!("selp.f32 {dst}, {t}, {f}, {p};"));
        dst
    }

    pub(super) fn emit_exit_unless(&self, valid: PtxPred) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.verifier.record_lane_exit(valid.0);
        s.emit(&format!("@!{valid} ret;"));
        Ok(())
    }

    pub(super) fn emit_if_else<F1, F2>(
        &self,
        pred: PtxPred,
        then_fn: F1,
        else_fn: F2,
    ) -> Result<(), String>
    where
        F1: FnOnce(&Self) -> Result<(), String>,
        F2: FnOnce(&Self) -> Result<(), String>,
    {
        let (lbl_else, lbl_end, pred_u) = {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            let e = s.fresh_label("else");
            let end = s.fresh_label("endif");
            s.emit(&format!("@!{pred} bra {e};"));
            s.indent += 1;
            s.verifier.scopes.push_scope(pu);
            (e, end, pu)
        };

        let then_res = then_fn(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit(&format!("bra {lbl_end};"));
            s.emit(&format!("{lbl_else}:"));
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
            s.emit(&format!("{lbl_end}:"));
        }
        else_res
    }

    pub(super) fn emit_for_loop_u32<F>(
        &self,
        init: PtxU32,
        limit: PtxU32,
        step: PtxU32,
        unroll: Option<u32>,
        body: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&Self, PtxU32) -> Result<(), String>,
    {
        let (idx, lbl_head, lbl_exit) = {
            let mut s = self.state.borrow_mut();
            let loop_u = s
                .verifier
                .use_val(ValueKey::new(RegClass::U32, init.0))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, limit.0)))
                .join(s.verifier.use_val(ValueKey::new(RegClass::U32, step.0)));
            let idx = s.fresh_u32(loop_u);
            s.emit(&format!("mov.u32 {idx}, {init};"));
            let head = s.fresh_label("for_head");
            let exit = s.fresh_label("for_exit");
            if let Some(u) = unroll {
                if u <= 1 {
                    s.emit(".pragma \"nounroll\";");
                }
            }
            s.emit(&format!("{head}:"));
            let done = s.fresh_pred(loop_u);
            s.emit(&format!("setp.ge.u32 {done}, {idx}, {limit};"));
            s.emit(&format!("@{done} bra {exit};"));
            s.indent += 1;
            s.verifier.scopes.push_scope(loop_u);
            s.verifier
                .define(ValueKey::new(RegClass::U32, idx.0), loop_u);
            (idx, head, exit)
        };

        let body_res = body(self, idx);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit(&format!("add.u32 {idx}, {idx}, {step};"));
            s.emit(&format!("bra {lbl_head};"));
            s.emit(&format!("{lbl_exit}:"));
        }
        body_res
    }

    pub(super) fn emit_while_loop<FC, FB>(&self, cond: FC, body: FB) -> Result<(), String>
    where
        FC: FnOnce(&Self) -> Result<PtxPred, String>,
        FB: FnOnce(&Self) -> Result<(), String>,
    {
        let (lbl_head, lbl_exit) = {
            let mut s = self.state.borrow_mut();
            let head = s.fresh_label("while_head");
            let exit = s.fresh_label("while_exit");
            s.emit(&format!("{head}:"));
            s.indent += 1;
            let cur_u = s.verifier.scopes.current_uniformity();
            s.verifier.scopes.push_scope(cur_u);
            (head, exit)
        };

        let pred = match cond(self) {
            Ok(p) => p,
            Err(e) => {
                let mut s = self.state.borrow_mut();
                s.verifier.scopes.pop_scope();
                s.indent -= 1;
                return Err(e);
            }
        };
        {
            let mut s = self.state.borrow_mut();
            let pu = s.verifier.use_val(ValueKey::new(RegClass::Pred, pred.0));
            s.emit(&format!("@!{pred} bra {lbl_exit};"));
            s.verifier.scopes.push_scope(pu);
        }

        let body_res = body(self);
        {
            let mut s = self.state.borrow_mut();
            s.verifier.scopes.pop_scope();
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit(&format!("bra {lbl_head};"));
            s.emit(&format!("{lbl_exit}:"));
        }
        body_res
    }
}
