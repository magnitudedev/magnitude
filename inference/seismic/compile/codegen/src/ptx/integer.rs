use super::*;

pub(super) fn cmp_str(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "eq",
        SimtCmp::Ne => "ne",
        SimtCmp::Lt => "lt",
        SimtCmp::Le => "le",
        SimtCmp::Gt => "gt",
        SimtCmp::Ge => "ge",
    }
}

impl PtxEmitter<'_> {
    // ---- Scalar & Bitwise ALU ----

    pub(super) fn emit_add_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let u = s.verifier.join_uses(&[ka, kb]);
        let dst = s.fresh_u32(u);
        let ac = s.const_u32s.get(&a.0).copied();
        let bc = s.const_u32s.get(&b.0).copied();
        s.verifier.maybe_propagate_tid_add_sub(
            ValueKey::new(RegClass::U32, dst.0),
            ka,
            kb,
            ac,
            bc,
            false,
            32,
        );
        s.emit(&format!("add.u32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_sub_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let u = s.verifier.join_uses(&[ka, kb]);
        let dst = s.fresh_u32(u);
        let ac = s.const_u32s.get(&a.0).copied();
        let bc = s.const_u32s.get(&b.0).copied();
        s.verifier.maybe_propagate_tid_add_sub(
            ValueKey::new(RegClass::U32, dst.0),
            ka,
            kb,
            ac,
            bc,
            true,
            32,
        );
        s.emit(&format!("sub.u32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_mul_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("mul.lo.u32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_shl_u32(&self, a: PtxU32, shift: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, shift.0),
        ]);
        let dst = s.fresh_u32(u);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // PTX `shl.b32` clamps shifts >= 32 to 0, so mask explicitly unless compile-time constant.
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit(&format!("shl.b32 {dst}, {a}, {imm};"));
        } else {
            let masked = s.fresh_u32(u);
            s.emit(&format!("and.b32 {masked}, {shift}, 31;"));
            s.emit(&format!("shl.b32 {dst}, {a}, {masked};"));
        }
        dst
    }

    pub(super) fn emit_shr_u32(&self, a: PtxU32, shift: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, a.0);
        let ks = ValueKey::new(RegClass::U32, shift.0);
        let base_u = s.verifier.join_uses(&[ka, ks]);
        let shift_c = s.const_u32s.get(&shift.0).copied();
        let bt = s.meta.map(|m| m.block_threads);
        let u = s.verifier.shr_u32_uniformity(ka, base_u, shift_c, 32, bt);
        let dst = s.fresh_u32(u);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // PTX `shr.u32` clamps shifts >= 32 to 0, so mask explicitly unless compile-time constant.
        if let Some(c) = shift_c {
            let imm = c & 31;
            s.emit(&format!("shr.u32 {dst}, {a}, {imm};"));
        } else {
            let masked = s.fresh_u32(base_u);
            s.emit(&format!("and.b32 {masked}, {shift}, 31;"));
            s.emit(&format!("shr.u32 {dst}, {a}, {masked};"));
        }
        dst
    }

    pub(super) fn emit_shr_i32(&self, a: PtxU32, shift: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, shift.0),
        ]);
        let dst = s.fresh_u32(u);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        if let Some(&c) = s.const_u32s.get(&shift.0) {
            let imm = c & 31;
            s.emit(&format!("shr.s32 {dst}, {a}, {imm};"));
        } else {
            let masked = s.fresh_u32(u);
            s.emit(&format!("and.b32 {masked}, {shift}, 31;"));
            s.emit(&format!("shr.s32 {dst}, {a}, {masked};"));
        }
        dst
    }

    pub(super) fn emit_and_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("and.b32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_or_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("or.b32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_xor_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("xor.b32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_not_u32(&self, a: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, a.0));
        let dst = s.fresh_u32(u);
        s.emit(&format!("not.b32 {dst}, {a};"));
        dst
    }

    pub(super) fn emit_div_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, a.0);
        let kb = ValueKey::new(RegClass::U32, b.0);
        let base_u = s.verifier.join_uses(&[ka, kb]);
        let div_c = s.const_u32s.get(&b.0).copied();
        let bt = s.meta.map(|m| m.block_threads);
        let u = s.verifier.div_u32_uniformity(ka, base_u, div_c, 32, bt);
        let p_nz = s.fresh_pred(base_u);
        let safe_b = s.fresh_u32(base_u);
        let raw = s.fresh_u32(u);
        let dst = s.fresh_u32(u);
        s.emit(&format!("setp.ne.u32 {p_nz}, {b}, 0;"));
        s.emit(&format!("selp.u32 {safe_b}, {b}, 1, {p_nz};"));
        s.emit(&format!("div.u32 {raw}, {a}, {safe_b};"));
        s.emit(&format!("selp.u32 {dst}, {raw}, 0, {p_nz};"));
        dst
    }

    pub(super) fn emit_rem_u32(&self, a: PtxU32, b: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let p_nz = s.fresh_pred(u);
        let safe_b = s.fresh_u32(u);
        let raw = s.fresh_u32(u);
        let dst = s.fresh_u32(u);
        s.emit(&format!("setp.ne.u32 {p_nz}, {b}, 0;"));
        s.emit(&format!("selp.u32 {safe_b}, {b}, 1, {p_nz};"));
        s.emit(&format!("rem.u32 {raw}, {a}, {safe_b};"));
        s.emit(&format!("selp.u32 {dst}, {raw}, 0, {p_nz};"));
        dst
    }

    pub(super) fn emit_rem_u64_u32(&self, lhs: PtxU64, rhs: u32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, lhs.0));
        if rhs == 0 {
            let dst = s.fresh_u32(u);
            s.emit(&format!("mov.u32 {dst}, 0;"));
            return dst;
        }
        let rhs_reg = s.fresh_u64(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
        s.emit(&format!("mov.u64 {rhs_reg}, {rhs};"));
        let rem64 = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("rem.u64 {rem64}, {lhs}, {rhs_reg};"));
        let dst = s.fresh_u32(u);
        s.emit(&format!("cvt.u32.u64 {dst}, {rem64};"));
        dst
    }

    pub(super) fn emit_sub_u64(&self, a: PtxU64, b: PtxU64) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U64, a.0),
            ValueKey::new(RegClass::U64, b.0),
        ]);
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("sub.u64 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_mul_u64(&self, a: PtxU64, b: PtxU64) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U64, a.0),
            ValueKey::new(RegClass::U64, b.0),
        ]);
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("mul.lo.u64 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_shr_u64(&self, a: PtxU64, shift: PtxU32) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U64, a.0),
            ValueKey::new(RegClass::U32, shift.0),
        ]);
        let masked = s.fresh_u32(u);
        s.emit(&format!("and.b32 {masked}, {shift}, 63;"));
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("shr.u64 {dst}, {a}, {masked};"));
        dst
    }

    pub(super) fn emit_div_u64(&self, a: PtxU64, b: PtxU64) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U64, a.0),
            ValueKey::new(RegClass::U64, b.0),
        ]);
        let p_nz = s.fresh_pred(u);
        let safe_b = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        let raw = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("setp.ne.u64 {p_nz}, {b}, 0;"));
        s.emit(&format!("selp.u64 {safe_b}, {b}, 1, {p_nz};"));
        s.emit(&format!("div.u64 {raw}, {a}, {safe_b};"));
        s.emit(&format!("selp.u64 {dst}, {raw}, 0, {p_nz};"));
        dst
    }

    pub(super) fn emit_rem_u64(&self, a: PtxU64, b: PtxU64) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U64, a.0),
            ValueKey::new(RegClass::U64, b.0),
        ]);
        let p_nz = s.fresh_pred(u);
        let safe_b = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        let raw = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("setp.ne.u64 {p_nz}, {b}, 0;"));
        s.emit(&format!("selp.u64 {safe_b}, {b}, 1, {p_nz};"));
        s.emit(&format!("rem.u64 {raw}, {a}, {safe_b};"));
        s.emit(&format!("selp.u64 {dst}, {raw}, 0, {p_nz};"));
        dst
    }

    pub(super) fn emit_mul_wide_u32(&self, a: PtxU32, b: PtxU32) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("mul.wide.u32 {dst}, {a}, {b};"));
        dst
    }

    pub(super) fn emit_lop3_u32(&self, a: PtxU32, b: PtxU32, c: PtxU32, imm_lut: u8) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
            ValueKey::new(RegClass::U32, c.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("lop3.b32 {dst}, {a}, {b}, {c}, 0x{imm_lut:02X};"));
        dst
    }

    pub(super) fn emit_prmt_u32(&self, a: PtxU32, b: PtxU32, selector: u32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("prmt.b32 {dst}, {a}, {b}, 0x{selector:04X};"));
        dst
    }
}
