use super::*;

/// Fast two-part Cody-Waite `2*pi` range reduction in FP32 before
/// `sin.approx.f32` / `cos.approx.f32` so RoPE phases stay accurate at 128K+
/// context lengths (where raw `sin.approx.f32`/`cos.approx.f32` degrade linearly
/// for `|x| > 2*pi`).
fn emit_cody_waite_reduce_two_pi(s: &mut PtxState, a: PtxF32, u: Uniformity) -> PtxF32 {
    const INV_TWO_PI: f32 = (1.0_f64 / std::f64::consts::TAU) as f32;
    const TWO_PI_HI: f32 = std::f64::consts::TAU as f32;
    const TWO_PI_LO: f32 = (std::f64::consts::TAU - (TWO_PI_HI as f64)) as f32;

    let inv_c = s.fresh_f32(Uniformity::Workgroup);
    let scaled = s.fresh_f32(u);
    let k = s.fresh_f32(u);
    let neg_hi = s.fresh_f32(Uniformity::Workgroup);
    let neg_lo = s.fresh_f32(Uniformity::Workgroup);
    let r1 = s.fresh_f32(u);
    let r = s.fresh_f32(u);

    s.emit(&format!(
        "mov.f32 %f{}, 0f{:08X};",
        inv_c.0,
        INV_TWO_PI.to_bits()
    ));
    s.emit(&format!(
        "mul.rn.f32 %f{}, %f{}, %f{};",
        scaled.0, a.0, inv_c.0
    ));
    s.emit(&format!("cvt.rni.f32.f32 %f{}, %f{};", k.0, scaled.0));
    s.emit(&format!(
        "mov.f32 %f{}, 0f{:08X};",
        neg_hi.0,
        (-TWO_PI_HI).to_bits()
    ));
    s.emit(&format!(
        "mov.f32 %f{}, 0f{:08X};",
        neg_lo.0,
        (-TWO_PI_LO).to_bits()
    ));
    s.emit(&format!(
        "fma.rn.f32 %f{}, %f{}, %f{}, %f{};",
        r1.0, k.0, neg_hi.0, a.0
    ));
    s.emit(&format!(
        "fma.rn.f32 %f{}, %f{}, %f{}, %f{};",
        r.0, k.0, neg_lo.0, r1.0
    ));
    r
}

impl PtxEmitter<'_> {
    pub(super) fn emit_add_f32(&self, a: PtxF32, b: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = s.fresh_f32(u);
        s.emit(&format!("add.rn.f32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_mul_f32(&self, a: PtxF32, b: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = s.fresh_f32(u);
        s.emit(&format!("mul.rn.f32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_fma_f32(&self, a: PtxF32, b: PtxF32, c: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
            ValueKey::new(RegClass::F32, c.0),
        ]);
        let dst = s.fresh_f32(u);
        s.emit(&format!("fma.rn.f32 {dst}, {a}, {b}, {c};"));
        dst
    }

    pub(super) fn emit_min_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("min.u32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_max_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("max.u32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_min_i32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("min.s32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_max_i32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("max.s32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_max_f32(&self, a: PtxF32, b: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = s.fresh_f32(u);
        if s.exact_math {
            if PtxInstReq::MAX_NAN_SM80.is_supported_on(s.target) {
                if PtxInstReq::MAX_NAN_SM80.min_ptx > s.min_ptx_version {
                    s.min_ptx_version = PtxInstReq::MAX_NAN_SM80.min_ptx;
                }
                s.emit(&format!("max.NaN.f32 {dst}, {a}, {b};"));
            } else {
                // `max.NaN.f32` requires `sm_80+` / PTX 7.0+. Emulate NaN-propagating
                // max on `sm_70`/`sm_75` using `setp.nan.f32` + `selp.f32`.
                let m = s.fresh_f32(u);
                let p_nan = s.fresh_pred(u);
                let qnan = s.fresh_f32(Uniformity::Workgroup);
                s.emit(&format!("max.f32 {m}, {a}, {b};"));
                s.emit(&format!("setp.nan.f32 {p_nan}, {a}, {b};"));
                s.emit(&format!("mov.f32 {qnan}, 0f7FC00000;"));
                s.emit(&format!("selp.f32 {dst}, {qnan}, {m}, {p_nan};"));
            }
        } else {
            s.emit(&format!("max.f32 {dst}, {a}, {b};"));
        }
        dst
    }

    pub(super) fn emit_exp2_f32(&self, a: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = s.fresh_f32(u);
        s.emit(&format!("ex2.approx.f32 {dst}, {a};"));
        dst
    }

    pub(super) fn emit_exp_f32(&self, a: PtxF32) -> PtxF32 {
        let exact = self.state.borrow().exact_math;
        if !exact {
            let log2_e = self.const_f32(std::f32::consts::LOG2_E);
            return self.exp2_f32(self.mul_f32(a, log2_e));
        }
        // Exact-contract Sun/FreeBSD `expf` recipe (identical bit-for-bit to
        // `seismic_lang::reference_math::exp` and `cpu/c_emit.rs::seismic_ref_exp_f32`),
        // using explicit rounded `f32` ops (no FMA contraction) and canonical qNaN
        // (`0x7FC00000`) on any NaN input.
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let bits = s.fresh_u32(u);
        let abs_bits = s.fresh_u32(u);
        let sign_bits = s.fresh_u32(u);
        let p_neg = s.fresh_pred(u);
        let p_not_neg = s.fresh_pred(u);
        let p_nan = s.fresh_pred(u);
        let p_ovf_mag = s.fresh_pred(u);
        let p_ovf = s.fresh_pred(u);
        let p_unf_mag = s.fresh_pred(u);
        let p_unf = s.fresh_pred(u);
        let p_reduces = s.fresh_pred(u);
        let p_medium = s.fresh_pred(u);
        let p_tiny = s.fresh_pred(u);

        let neg_ln2_hi = s.fresh_f32(u);
        let pos_ln2_hi = s.fresh_f32(u);
        let med_ln2_hi = s.fresh_f32(u);
        let medium_hi = s.fresh_f32(u);
        let neg_ln2_lo = s.fresh_f32(u);
        let pos_ln2_lo = s.fresh_f32(u);
        let medium_lo = s.fresh_f32(u);
        let medium_k = s.fresh_s32(u);

        let neg_half = s.fresh_f32(u);
        let pos_half = s.fresh_f32(u);
        let half = s.fresh_f32(u);
        let invln2 = s.fresh_f32(u);
        let invln2_x = s.fresh_f32(u);
        let large_k_arg = s.fresh_f32(u);
        let large_k = s.fresh_s32(u);
        let large_kf = s.fresh_f32(u);
        let large_kf_hi = s.fresh_f32(u);
        let large_hi = s.fresh_f32(u);
        let large_lo = s.fresh_f32(u);

        let hi = s.fresh_f32(u);
        let lo = s.fresh_f32(u);
        let k_red = s.fresh_s32(u);
        let k = s.fresh_s32(u);
        let hi_minus_lo = s.fresh_f32(u);
        let r = s.fresh_f32(u);

        let one = s.fresh_f32(u);
        let two = s.fresh_f32(u);
        let t = s.fresh_f32(u);
        let p1_c = s.fresh_f32(u);
        let p2_c = s.fresh_f32(u);
        let t_p2 = s.fresh_f32(u);
        let poly = s.fresh_f32(u);
        let t_poly = s.fresh_f32(u);
        let c = s.fresh_f32(u);
        let rc = s.fresh_f32(u);

        let c_m2 = s.fresh_f32(u);
        let q0 = s.fresh_f32(u);
        let q0_mr = s.fresh_f32(u);
        let unreduced = s.fresh_f32(u);

        let two_mc = s.fresh_f32(u);
        let q1 = s.fresh_f32(u);
        let lo_mq1 = s.fresh_f32(u);
        let inner = s.fresh_f32(u);
        let y = s.fresh_f32(u);

        let p_deep = s.fresh_pred(u);
        let bias = s.fresh_s32(u);
        let field = s.fresh_s32(u);
        let field_u = s.fresh_u32(u);
        let twopk_bits = s.fresh_u32(u);
        let twopk = s.fresh_f32(u);
        let scaled0 = s.fresh_f32(u);
        let twom100 = s.fresh_f32(u);
        let scaled_deep = s.fresh_f32(u);
        let scaled1 = s.fresh_f32(u);
        let p_k128 = s.fresh_pred(u);
        let y_two = s.fresh_f32(u);
        let two127 = s.fresh_f32(u);
        let scaled_128 = s.fresh_f32(u);
        let scaled = s.fresh_f32(u);

        let p_k0 = s.fresh_pred(u);
        let ord0 = s.fresh_f32(u);
        let one_plus_x = s.fresh_f32(u);
        let ord1 = s.fresh_f32(u);
        let pos_inf = s.fresh_f32(u);
        let ord2 = s.fresh_f32(u);
        let zero_f = s.fresh_f32(u);
        let ord3 = s.fresh_f32(u);
        let canon_nan = s.fresh_f32(u);
        let dst = s.fresh_f32(u);

        s.emit(&format!("mov.b32 %r{}, %f{};", bits.0, a.0));
        s.emit(&format!(
            "and.b32 %r{}, %r{}, 0x7FFFFFFF;",
            abs_bits.0, bits.0
        ));
        s.emit(&format!(
            "and.b32 %r{}, %r{}, 0x80000000;",
            sign_bits.0, bits.0
        ));
        s.emit(&format!("setp.ne.u32 %p{}, %r{}, 0;", p_neg.0, sign_bits.0));
        s.emit(&format!("not.pred %p{}, %p{};", p_not_neg.0, p_neg.0));
        s.emit(&format!(
            "setp.gt.u32 %p{}, %r{}, 0x7F800000;",
            p_nan.0, abs_bits.0
        ));
        s.emit(&format!(
            "setp.ge.u32 %p{}, %r{}, 0x42B17218;",
            p_ovf_mag.0, abs_bits.0
        ));
        s.emit(&format!(
            "and.pred %p{}, %p{}, %p{};",
            p_ovf.0, p_not_neg.0, p_ovf_mag.0
        ));
        s.emit(&format!(
            "setp.gt.u32 %p{}, %r{}, 0x42CFF1B5;",
            p_unf_mag.0, abs_bits.0
        ));
        s.emit(&format!(
            "and.pred %p{}, %p{}, %p{};",
            p_unf.0, p_neg.0, p_unf_mag.0
        ));
        s.emit(&format!(
            "setp.gt.u32 %p{}, %r{}, 0x3EB17218;",
            p_reduces.0, abs_bits.0
        ));
        s.emit(&format!(
            "setp.lt.u32 %p{}, %r{}, 0x3F851592;",
            p_medium.0, abs_bits.0
        ));
        s.emit(&format!(
            "setp.lt.u32 %p{}, %r{}, 0x39000000;",
            p_tiny.0, abs_bits.0
        ));

        // 0.5 ln2 < |x| < 1.5 ln2
        s.emit(&format!("mov.f32 %f{}, 0fBF317200;", neg_ln2_hi.0));
        s.emit(&format!("mov.f32 %f{}, 0f3F317200;", pos_ln2_hi.0));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            med_ln2_hi.0, neg_ln2_hi.0, pos_ln2_hi.0, p_neg.0
        ));
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            medium_hi.0, a.0, med_ln2_hi.0
        ));
        s.emit(&format!("mov.f32 %f{}, 0fB5BFBE8E;", neg_ln2_lo.0));
        s.emit(&format!("mov.f32 %f{}, 0f35BFBE8E;", pos_ln2_lo.0));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            medium_lo.0, neg_ln2_lo.0, pos_ln2_lo.0, p_neg.0
        ));
        s.emit(&format!(
            "selp.s32 %rs{}, -1, 1, %p{};",
            medium_k.0, p_neg.0
        ));

        // Otherwise k = (int)(invln2 * x + half[xsb])
        s.emit(&format!("mov.f32 %f{}, 0fBF000000;", neg_half.0));
        s.emit(&format!("mov.f32 %f{}, 0f3F000000;", pos_half.0));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            half.0, neg_half.0, pos_half.0, p_neg.0
        ));
        s.emit(&format!("mov.f32 %f{}, 0f3FB8AA3B;", invln2.0));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            invln2_x.0, invln2.0, a.0
        ));
        s.emit(&format!(
            "add.rn.f32 %f{}, %f{}, %f{};",
            large_k_arg.0, invln2_x.0, half.0
        ));
        s.emit(&format!(
            "cvt.rzi.s32.f32 %rs{}, %f{};",
            large_k.0, large_k_arg.0
        ));
        s.emit(&format!(
            "cvt.rn.f32.s32 %f{}, %rs{};",
            large_kf.0, large_k.0
        ));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            large_kf_hi.0, large_kf.0, pos_ln2_hi.0
        ));
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            large_hi.0, a.0, large_kf_hi.0
        ));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            large_lo.0, large_kf.0, pos_ln2_lo.0
        ));

        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            hi.0, medium_hi.0, large_hi.0, p_medium.0
        ));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            lo.0, medium_lo.0, large_lo.0, p_medium.0
        ));
        s.emit(&format!(
            "selp.s32 %rs{}, %rs{}, %rs{}, %p{};",
            k_red.0, medium_k.0, large_k.0, p_medium.0
        ));
        s.emit(&format!(
            "selp.s32 %rs{}, %rs{}, 0, %p{};",
            k.0, k_red.0, p_reduces.0
        ));
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            hi_minus_lo.0, hi.0, lo.0
        ));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            r.0, hi_minus_lo.0, a.0, p_reduces.0
        ));

        // Rational approximation
        s.emit(&format!("mov.f32 %f{}, 0f3F800000;", one.0));
        s.emit(&format!("mov.f32 %f{}, 0f40000000;", two.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", t.0, r.0, r.0));
        s.emit(&format!("mov.f32 %f{}, 0f3E2AAA8F;", p1_c.0));
        s.emit(&format!("mov.f32 %f{}, 0fBB355215;", p2_c.0));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            t_p2.0, t.0, p2_c.0
        ));
        s.emit(&format!(
            "add.rn.f32 %f{}, %f{}, %f{};",
            poly.0, p1_c.0, t_p2.0
        ));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            t_poly.0, t.0, poly.0
        ));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", c.0, r.0, t_poly.0));
        s.emit(&format!("mul.rn.f32 %f{}, %f{}, %f{};", rc.0, r.0, c.0));

        // k == 0: one - ((r*c)/(c - 2.0) - r)
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", c_m2.0, c.0, two.0));
        s.emit(&format!("div.rn.f32 %f{}, %f{}, %f{};", q0.0, rc.0, c_m2.0));
        s.emit(&format!("sub.rn.f32 %f{}, %f{}, %f{};", q0_mr.0, q0.0, r.0));
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            unreduced.0, one.0, q0_mr.0
        ));

        // k != 0: y = one - ((lo - (r*c)/(2.0 - c)) - hi)
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            two_mc.0, two.0, c.0
        ));
        s.emit(&format!(
            "div.rn.f32 %f{}, %f{}, %f{};",
            q1.0, rc.0, two_mc.0
        ));
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            lo_mq1.0, lo.0, q1.0
        ));
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            inner.0, lo_mq1.0, hi.0
        ));
        s.emit(&format!(
            "sub.rn.f32 %f{}, %f{}, %f{};",
            y.0, one.0, inner.0
        ));

        // Scale by 2^k
        s.emit(&format!("setp.lt.s32 %p{}, %rs{}, -125;", p_deep.0, k.0));
        s.emit(&format!(
            "selp.s32 %rs{}, 227, 127, %p{};",
            bias.0, p_deep.0
        ));
        s.emit(&format!(
            "add.s32 %rs{}, %rs{}, %rs{};",
            field.0, k.0, bias.0
        ));
        s.emit(&format!("mov.b32 %r{}, %rs{};", field_u.0, field.0));
        s.emit(&format!("shl.b32 %r{}, %r{}, 23;", twopk_bits.0, field_u.0));
        s.emit(&format!("mov.b32 %f{}, %r{};", twopk.0, twopk_bits.0));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            scaled0.0, y.0, twopk.0
        ));
        s.emit(&format!("mov.f32 %f{}, 0f0D800000;", twom100.0));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            scaled_deep.0, scaled0.0, twom100.0
        ));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            scaled1.0, scaled_deep.0, scaled0.0, p_deep.0
        ));
        s.emit(&format!("setp.eq.s32 %p{}, %rs{}, 128;", p_k128.0, k.0));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            y_two.0, y.0, two.0
        ));
        s.emit(&format!("mov.f32 %f{}, 0f7F000000;", two127.0));
        s.emit(&format!(
            "mul.rn.f32 %f{}, %f{}, %f{};",
            scaled_128.0, y_two.0, two127.0
        ));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            scaled.0, scaled_128.0, scaled1.0, p_k128.0
        ));

        // Final selection with canonical qNaN (`0x7FC00000`).
        s.emit(&format!("setp.eq.s32 %p{}, %rs{}, 0;", p_k0.0, k.0));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            ord0.0, unreduced.0, scaled.0, p_k0.0
        ));
        s.emit(&format!(
            "add.rn.f32 %f{}, %f{}, %f{};",
            one_plus_x.0, one.0, a.0
        ));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            ord1.0, one_plus_x.0, ord0.0, p_tiny.0
        ));
        s.emit(&format!("mov.f32 %f{}, 0f7F800000;", pos_inf.0));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            ord2.0, pos_inf.0, ord1.0, p_ovf.0
        ));
        s.emit(&format!("mov.f32 %f{}, 0f00000000;", zero_f.0));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            ord3.0, zero_f.0, ord2.0, p_unf.0
        ));
        s.emit(&format!("mov.f32 %f{}, 0f7FC00000;", canon_nan.0));
        s.emit(&format!(
            "selp.f32 %f{}, %f{}, %f{}, %p{};",
            dst.0, canon_nan.0, ord3.0, p_nan.0
        ));
        dst
    }

    fn emit_exact_unary_math(
        &self,
        op: seismic_loop_ir::PureMathOp,
        op_name: &'static str,
        a: PtxF32,
    ) -> PtxF32 {
        let bits = self.bitcast_f32_to_u32(a);
        let recipe = op.reference_recipe(seismic_lang::types::DType::F32);
        match self.emit_word_recipe(&recipe, &[bits]) {
            Ok(word) => self.bitcast_u32_to_f32(word),
            Err(_) => {
                let mut s = self.state.borrow_mut();
                let target = s.target.target_str(false);
                s.verifier.record_error(VerifyError::UnsupportedIsa {
                    target,
                    required: format!("exact_math recipe for {op_name}"),
                    op: op_name,
                });
                let dst = s.fresh_f32(Uniformity::Workgroup);
                s.emit(&format!("mov.f32 {dst}, 0f7FC00000;"));
                dst
            }
        }
    }

    pub(super) fn emit_log_f32(&self, a: PtxF32) -> PtxF32 {
        if self.state.borrow().exact_math {
            return self.emit_exact_unary_math(seismic_loop_ir::PureMathOp::Log, "log_f32", a);
        }
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let lg2 = s.fresh_f32(u);
        let ln2 = s.fresh_f32(Uniformity::Workgroup);
        let dst = s.fresh_f32(u);
        s.emit(&format!("lg2.approx.f32 {lg2}, {a};"));
        s.emit(&format!(
            "mov.f32 {ln2}, 0f{:08X};",
            std::f32::consts::LN_2.to_bits()
        ));
        s.emit(&format!("mul.rn.f32 {dst}, {lg2}, {ln2};"));
        dst
    }

    pub(super) fn emit_cos_f32(&self, a: PtxF32) -> PtxF32 {
        if self.state.borrow().exact_math {
            return self.emit_exact_unary_math(seismic_loop_ir::PureMathOp::Cos, "cos_f32", a);
        }
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let r = emit_cody_waite_reduce_two_pi(&mut s, a, u);
        let dst = s.fresh_f32(u);
        s.emit(&format!("cos.approx.f32 {dst}, {r};"));
        dst
    }

    pub(super) fn emit_sin_f32(&self, a: PtxF32) -> PtxF32 {
        if self.state.borrow().exact_math {
            return self.emit_exact_unary_math(seismic_loop_ir::PureMathOp::Sin, "sin_f32", a);
        }
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let r = emit_cody_waite_reduce_two_pi(&mut s, a, u);
        let dst = s.fresh_f32(u);
        s.emit(&format!("sin.approx.f32 {dst}, {r};"));
        dst
    }

    pub(super) fn emit_rsqrt_f32(&self, a: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        if s.exact_math {
            let sq = s.fresh_f32(u);
            let dst = s.fresh_f32(u);
            s.emit(&format!("sqrt.rn.f32 {sq}, {a};"));
            s.emit(&format!("rcp.rn.f32 {dst}, {sq};"));
            return dst;
        }
        let dst = s.fresh_f32(u);
        s.emit(&format!("rsqrt.approx.f32 {dst}, {a};"));
        dst
    }

    pub(super) fn emit_sqrt_f32(&self, a: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = s.fresh_f32(u);
        s.emit(&format!("sqrt.rn.f32 {dst}, {a};"));
        dst
    }

    pub(super) fn emit_div_f32(&self, a: PtxF32, b: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = s.fresh_f32(u);
        s.emit(&format!("div.rn.f32 {dst}, {a}, {b};"));
        dst
    }
}
