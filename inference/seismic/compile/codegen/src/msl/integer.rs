//! Integer arithmetic, shifts, logical tables and permutations.

use super::*;

fn format_lop3_expr(a: &str, b: &str, c: &str, imm_lut: u8) -> String {
    match imm_lut {
        // Canonical SWAR idiom: (val & mask) | magic
        0xEA => format!("(({a} & {b}) | {c})"),
        0xE8 => format!("(({a} & {b}) | ({c} & ({a} | {b})))"),
        0x96 => format!("({a} ^ {b} ^ {c})"),
        0xC0 => format!("({a} & {b})"),
        0xFC => format!("({a} | {b})"),
        0xFA => format!("({a} | {c})"),
        0xF0 => a.to_string(),
        0xCC => b.to_string(),
        0xAA => c.to_string(),
        0x00 => "0u".to_string(),
        0xFF => "0xFFFFFFFFu".to_string(),
        lut => {
            let mut terms = Vec::new();
            for bit in 0..8u8 {
                if (lut & (1u8 << bit)) != 0 {
                    let ta = if (bit & 4) != 0 {
                        a.to_string()
                    } else {
                        format!("(~{a})")
                    };
                    let tb = if (bit & 2) != 0 {
                        b.to_string()
                    } else {
                        format!("(~{b})")
                    };
                    let tc = if (bit & 1) != 0 {
                        c.to_string()
                    } else {
                        format!("(~{c})")
                    };
                    terms.push(format!("({ta} & {tb} & {tc})"));
                }
            }
            format!("({})", terms.join(" | "))
        }
    }
}

fn format_prmt_expr(a: &str, b: &str, b_is_zero: bool, selector: u32) -> String {
    let mut parts = Vec::new();
    for out_byte in 0..4u32 {
        let sel = (selector >> (out_byte * 4)) & 0xF;
        let idx = sel & 0x7;
        let sign_ext = (sel & 0x8) != 0;
        let (src, byte_in_word) = if idx < 4 {
            (a, idx)
        } else {
            if b_is_zero {
                continue;
            }
            (b, idx - 4)
        };
        let raw_byte = if byte_in_word == 0 {
            format!("({src} & 0xFFu)")
        } else {
            format!("(({src} >> {}u) & 0xFFu)", byte_in_word * 8)
        };
        let byte_val = if sign_ext {
            format!("((({raw_byte} & 0x80u) != 0u) ? 0xFFu : 0x00u)")
        } else {
            raw_byte
        };
        if out_byte == 0 {
            parts.push(byte_val);
        } else {
            parts.push(format!("({byte_val} << {}u)", out_byte * 8));
        }
    }
    if parts.is_empty() {
        "0u".to_string()
    } else {
        format!("({})", parts.join(" | "))
    }
}

impl MslState {
    pub(super) fn add_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let u = self.verifier.join_uses(&[ka, kb]);
        let dst = self.fresh_u32(u);
        let ac = self.const_u32s.get(&a.0).copied();
        let bc = self.const_u32s.get(&b.0).copied();
        self.verifier.maybe_propagate_tid_add_sub(
            ValueKey::new(RegClass::U32, dst.0),
            ka,
            kb,
            ac,
            bc,
            false,
            32,
        );
        self.emit_u32(dst, &format!("{a} + {b}"));
        dst
    }

    pub(super) fn sub_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let u = self.verifier.join_uses(&[ka, kb]);
        let dst = self.fresh_u32(u);
        let ac = self.const_u32s.get(&a.0).copied();
        let bc = self.const_u32s.get(&b.0).copied();
        self.verifier.maybe_propagate_tid_add_sub(
            ValueKey::new(RegClass::U32, dst.0),
            ka,
            kb,
            ac,
            bc,
            true,
            32,
        );
        self.emit_u32(dst, &format!("{a} - {b}"));
        dst
    }

    pub(super) fn mul_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("{a} * {b}"));
        dst
    }

    pub(super) fn shl_u32(&mut self, a: MslU32, shift: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, shift.0),
        ]);
        let dst = self.fresh_u32(u);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids MSL/C++ UB when `shift >= 32`; fold compile-time constants to immediate shifts.
        if let Some(&c) = self.const_u32s.get(&shift.0) {
            let imm = c & 31;
            self.emit_u32(dst, &format!("{a} << {imm}u"));
        } else {
            self.emit_u32(dst, &format!("{a} << ({shift} & 31u)"));
        }
        dst
    }

    pub(super) fn shr_u32(&mut self, a: MslU32, shift: MslU32) -> MslU32 {
        let ka = ValueKey::new(RegClass::U32, a.0);
        let ks = ValueKey::new(RegClass::U32, shift.0);
        let base_u = self.verifier.join_uses(&[ka, ks]);
        let shift_c = self.const_u32s.get(&shift.0).copied();
        let bt = self.meta.map(|m| m.block_threads);
        let u = self.verifier.shr_u32_uniformity(ka, base_u, shift_c, 32, bt);
        let dst = self.fresh_u32(u);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids MSL/C++ UB when `shift >= 32`; fold compile-time constants to immediate shifts.
        if let Some(c) = shift_c {
            let imm = c & 31;
            self.emit_u32(dst, &format!("{a} >> {imm}u"));
        } else {
            self.emit_u32(dst, &format!("{a} >> ({shift} & 31u)"));
        }
        dst
    }

    pub(super) fn shr_i32(&mut self, a: MslU32, shift: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, shift.0),
        ]);
        let dst = self.fresh_u32(u);
        if let Some(&c) = self.const_u32s.get(&shift.0) {
            let imm = c & 31;
            self.emit_u32(dst, &format!("as_type<uint>(as_type<int>({a}) >> {imm}u)"));
        } else {
            self.emit_u32(
                dst,
                &format!("as_type<uint>(as_type<int>({a}) >> ({shift} & 31u))"),
            );
        }
        dst
    }

    pub(super) fn and_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("{a} & {b}"));
        dst
    }

    pub(super) fn or_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("{a} | {b}"));
        dst
    }

    pub(super) fn xor_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("{a} ^ {b}"));
        dst
    }

    pub(super) fn not_u32(&mut self, a: MslU32) -> MslU32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, a.0));
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("~{a}"));
        dst
    }

    pub(super) fn div_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let base_u = self.verifier.join_uses(&[ka, kb]);
        let div_c = self.const_u32s.get(&b.0).copied();
        let bt = self.meta.map(|m| m.block_threads);
        let u = self.verifier.div_u32_uniformity(ka, base_u, div_c, 32, bt);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("({b} != 0u ? ({a} / {b}) : 0u)"));
        dst
    }

    pub(super) fn rem_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("({b} != 0u ? ({a} % {b}) : 0u)"));
        dst
    }

    pub(super) fn rem_u64_u32(&mut self, lhs: MslU64, rhs: u32) -> MslU32 {
        let u = self.use_u64(lhs);
        let dst = self.fresh_u32(u);
        if rhs == 0 {
            self.emit_u32(dst, "0u");
        } else {
            let lhs_expr = self.base_expr(lhs);
            self.emit_u32(dst, &format!("uint({lhs_expr} % ulong({rhs}u))"));
        }
        dst
    }

    pub(super) fn sub_u64(&mut self, a: MslU64, b: MslU64) -> MslU64 {
        let u = self.use_u64(a).join(self.use_u64(b));
        let ae = self.base_expr(a);
        let be = self.base_expr(b);
        let dst = self.fresh_u64_scalar(u, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_u64(id, &format!("({ae} - {be})"));
        }
        dst
    }

    pub(super) fn mul_u64(&mut self, a: MslU64, b: MslU64) -> MslU64 {
        let u = self.use_u64(a).join(self.use_u64(b));
        let ae = self.base_expr(a);
        let be = self.base_expr(b);
        let dst = self.fresh_u64_scalar(u, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_u64(id, &format!("({ae} * {be})"));
        }
        dst
    }

    pub(super) fn shr_u64(&mut self, a: MslU64, shift: MslU32) -> MslU64 {
        let u = self
            .use_u64(a)
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, shift.0)));
        let ae = self.base_expr(a);
        let dst = self.fresh_u64_scalar(u, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_u64(id, &format!("({ae} >> ({shift} & 63u))"));
        }
        dst
    }

    pub(super) fn div_u64(&mut self, a: MslU64, b: MslU64) -> MslU64 {
        let u = self.use_u64(a).join(self.use_u64(b));
        let ae = self.base_expr(a);
        let be = self.base_expr(b);
        let dst = self.fresh_u64_scalar(u, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_u64(id, &format!("(({be} != 0ul) ? ({ae} / {be}) : 0ul)"));
        }
        dst
    }

    pub(super) fn rem_u64(&mut self, a: MslU64, b: MslU64) -> MslU64 {
        let u = self.use_u64(a).join(self.use_u64(b));
        let ae = self.base_expr(a);
        let be = self.base_expr(b);
        let dst = self.fresh_u64_scalar(u, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_u64(id, &format!("(({be} != 0ul) ? ({ae} % {be}) : 0ul)"));
        }
        dst
    }

    pub(super) fn mul_wide_u32(&mut self, a: MslU32, b: MslU32) -> MslU64 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u64_scalar(u, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_u64(id, &format!("ulong({a}) * ulong({b})"));
        }
        dst
    }

    pub(super) fn lop3_u32(&mut self, a: MslU32, b: MslU32, c: MslU32, imm_lut: u8) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
            ValueKey::new(RegClass::U32, c.0),
        ]);
        let dst = self.fresh_u32(u);
        let expr = format_lop3_expr(
            &format!("{a}"),
            &format!("{b}"),
            &format!("{c}"),
            imm_lut,
        );
        self.emit_u32(dst, &expr);
        dst
    }

    pub(super) fn prmt_u32(&mut self, a: MslU32, b: MslU32, selector: u32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let b_is_zero = matches!(self.const_u32s.get(&b.0), Some(&0));
        let dst = self.fresh_u32(u);
        let expr = format_prmt_expr(&format!("{a}"), &format!("{b}"), b_is_zero, selector);
        self.emit_u32(dst, &expr);
        dst
    }

    pub(super) fn min_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("min({a}, {b})"));
        dst
    }

    pub(super) fn max_u32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("max({a}, {b})"));
        dst
    }

    pub(super) fn min_i32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(
            dst,
            &format!("as_type<uint>(min(as_type<int>({a}), as_type<int>({b})))"),
        );
        dst
    }

    pub(super) fn max_i32(&mut self, a: MslU32, b: MslU32) -> MslU32 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(
            dst,
            &format!("as_type<uint>(max(as_type<int>({a}), as_type<int>({b})))"),
        );
        dst
    }
}
