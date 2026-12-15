//! Floating-point arithmetic and precise or native transcendental operations.

use super::*;

impl MslState {
    pub(super) fn add_f32(&mut self, a: MslF32, b: MslF32) -> MslF32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("{a} + {b}"));
        dst
    }

    pub(super) fn mul_f32(&mut self, a: MslF32, b: MslF32) -> MslF32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("{a} * {b}"));
        dst
    }

    pub(super) fn fma_f32(&mut self, a: MslF32, b: MslF32, c: MslF32) -> MslF32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
            ValueKey::new(RegClass::F32, c.0),
        ]);
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("fma({a}, {b}, {c})"));
        dst
    }

    pub(super) fn max_f32(&mut self, a: MslF32, b: MslF32) -> MslF32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = self.fresh_f32(u);
        if self.exact_math {
            self.emit_f32(
                dst,
                &format!("((isnan({a}) || isnan({b})) ? ({a} + {b}) : fmax({a}, {b}))"),
            );
        } else {
            self.emit_f32(dst, &format!("fmax({a}, {b})"));
        }
        dst
    }

    pub(super) fn exp2_f32(&mut self, a: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = self.fresh_f32(u);
        let fn_name = if self.exact_math {
            "metal::precise::exp2"
        } else {
            "exp2"
        };
        self.emit_f32(dst, &format!("{fn_name}({a})"));
        dst
    }

    pub(super) fn exp_f32(&mut self, a: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = self.fresh_f32(u);
        let fn_name = if self.exact_math {
            "metal::precise::exp"
        } else {
            "exp"
        };
        self.emit_f32(dst, &format!("{fn_name}({a})"));
        dst
    }

    pub(super) fn log_f32(&mut self, a: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = self.fresh_f32(u);
        let fn_name = if self.exact_math {
            "metal::precise::log"
        } else {
            "metal::log"
        };
        self.emit_f32(dst, &format!("{fn_name}({a})"));
        dst
    }

    pub(super) fn cos_f32(&mut self, a: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = self.fresh_f32(u);
        let fn_name = if self.exact_math {
            "metal::precise::cos"
        } else {
            "metal::cos"
        };
        self.emit_f32(dst, &format!("{fn_name}({a})"));
        dst
    }

    pub(super) fn sin_f32(&mut self, a: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = self.fresh_f32(u);
        let fn_name = if self.exact_math {
            "metal::precise::sin"
        } else {
            "metal::sin"
        };
        self.emit_f32(dst, &format!("{fn_name}({a})"));
        dst
    }

    pub(super) fn rsqrt_f32(&mut self, a: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = self.fresh_f32(u);
        let fn_name = if self.exact_math {
            "metal::precise::rsqrt"
        } else {
            "rsqrt"
        };
        self.emit_f32(dst, &format!("{fn_name}({a})"));
        dst
    }

    pub(super) fn sqrt_f32(&mut self, a: MslF32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, a.0));
        let dst = self.fresh_f32(u);
        let fn_name = if self.exact_math {
            "metal::precise::sqrt"
        } else {
            "metal::sqrt"
        };
        self.emit_f32(dst, &format!("{fn_name}({a})"));
        dst
    }

    pub(super) fn div_f32(&mut self, a: MslF32, b: MslF32) -> MslF32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("{a} / {b}"));
        dst
    }
}
