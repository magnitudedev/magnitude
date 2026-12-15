use super::*;

impl PtxEmitter<'_> {
    // ---- Packed Half-Precision, Conversions & Narrow Unpack ----

    pub(super) fn emit_cvt_u32_to_u64(&self, v: PtxU32) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        s.emit(&format!("cvt.u64.u32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_cvt_u64_to_u32(&self, v: PtxU64) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, v.0));
        let dst = s.fresh_u32(u);
        s.emit(&format!("cvt.u32.u64 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_cvt_f16_to_f32(&self, bits: PtxU16) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U16, bits.0));
        let dst = s.fresh_f32(u);
        s.emit(&format!("cvt.f32.f16 {dst}, {bits};"));
        dst
    }

    pub(super) fn emit_cvt_f32_to_f16(&self, v: PtxF32) -> PtxU16 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = s.fresh_u16(u);
        s.emit(&format!("cvt.rn.f16.f32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_cvt_bf16_to_f32(&self, bits: PtxU16) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U16, bits.0));
        let wide = s.fresh_u32(u);
        let shifted = s.fresh_u32(u);
        let dst = s.fresh_f32(u);
        s.emit(&format!("cvt.u32.u16 {wide}, {bits};"));
        s.emit(&format!("shl.b32 {shifted}, {wide}, 16;"));
        s.emit(&format!("mov.b32 {dst}, {shifted};"));
        dst
    }

    pub(super) fn emit_cvt_f32_to_bf16(&self, v: PtxF32) -> PtxU16 {
        let mut s = self.state.borrow_mut();
        s.require_isa_or_record(PtxInstReq::BF16, "cvt.rn.bf16.f32");
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = s.fresh_u16(u);
        s.emit(&format!("cvt.rn.bf16.f32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_pack_f32x2_to_f16x2_u32(
        &self,
        lo: PtxF32,
        hi: PtxF32,
    ) -> Result<PtxU32, String> {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, lo.0),
            ValueKey::new(RegClass::F32, hi.0),
        ]);
        let dst = s.fresh_u32(u);
        // PTX `cvt.rn.f16x2.f32 d, a, b` packs `b` into low 16 bits and `a` into high 16 bits.
        s.emit(&format!("cvt.rn.f16x2.f32 {dst}, {hi}, {lo};"));
        Ok(dst)
    }

    pub(super) fn emit_pack_f32x2_to_bf16x2_u32(
        &self,
        lo: PtxF32,
        hi: PtxF32,
    ) -> Result<PtxU32, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::BF16, "cvt.rn.bf16x2.f32")?;
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, lo.0),
            ValueKey::new(RegClass::F32, hi.0),
        ]);
        let dst = s.fresh_u32(u);
        // PTX `cvt.rn.bf16x2.f32 d, a, b` packs `b` into low 16 bits and `a` into high 16 bits.
        s.emit(&format!("cvt.rn.bf16x2.f32 {dst}, {hi}, {lo};"));
        Ok(dst)
    }

    pub(super) fn emit_cvt_s32_to_f32(&self, v: PtxS32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::S32, v.0));
        let dst = s.fresh_f32(u);
        s.emit(&format!("cvt.rn.f32.s32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_cvt_f32_to_s32_rz(&self, v: PtxF32) -> PtxS32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = s.fresh_s32(u);
        s.emit(&format!("cvt.rzi.s32.f32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_bitcast_u32_to_f32(&self, v: PtxU32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = s.fresh_f32(u);
        s.emit(&format!("mov.b32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_bitcast_f32_to_u32(&self, v: PtxF32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = s.fresh_u32(u);
        s.emit(&format!("mov.b32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_bitcast_s32_to_u32(&self, v: PtxS32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::S32, v.0));
        let dst = s.fresh_u32(u);
        s.emit(&format!("mov.b32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_supports_native_f16x2(&self) -> bool {
        true
    }

    pub(super) fn emit_bitcast_u32_to_f16x2(&self, v: PtxU32) -> PtxF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = s.fresh_f16x2(u);
        s.emit(&format!("mov.b32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_bitcast_f16x2_to_u32(&self, v: PtxF16x2) -> Option<PtxU32> {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, v.0));
        let dst = s.fresh_u32(u);
        s.emit(&format!("mov.b32 {dst}, {v};"));
        Some(dst)
    }

    pub(super) fn emit_bitcast_u32_to_bf16x2(&self, v: PtxU32) -> PtxBF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = s.fresh_bf16x2(u);
        s.emit(&format!("mov.b32 {dst}, {v};"));
        dst
    }

    pub(super) fn emit_fma_f16x2(&self, a: PtxF16x2, b: PtxF16x2, c: PtxF16x2) -> PtxF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F16x2, a.0),
            ValueKey::new(RegClass::F16x2, b.0),
            ValueKey::new(RegClass::F16x2, c.0),
        ]);
        let dst = s.fresh_f16x2(u);
        s.emit(&format!("fma.rn.f16x2 {dst}, {a}, {b}, {c};"));
        dst
    }

    pub(super) fn emit_fma_bf16x2(&self, a: PtxBF16x2, b: PtxBF16x2, c: PtxBF16x2) -> PtxBF16x2 {
        let mut s = self.state.borrow_mut();
        s.require_isa_or_record(PtxInstReq::BF16, "fma.rn.bf16x2");
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::BF16x2, a.0),
            ValueKey::new(RegClass::BF16x2, b.0),
            ValueKey::new(RegClass::BF16x2, c.0),
        ]);
        let dst = s.fresh_bf16x2(u);
        s.emit(&format!("fma.rn.bf16x2 {dst}, {a}, {b}, {c};"));
        dst
    }

    pub(super) fn emit_f16x2_sum_to_f32(&self, v: PtxF16x2) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, v.0));
        let lo_h = s.fresh_u16(u);
        let hi_h = s.fresh_u16(u);
        let lo_f = s.fresh_f32(u);
        let hi_f = s.fresh_f32(u);
        let sum = s.fresh_f32(u);
        s.emit(&format!("mov.b32 {{{lo_h}, {hi_h}}}, {v};"));
        s.emit(&format!("cvt.f32.f16 {lo_f}, {lo_h};"));
        s.emit(&format!("cvt.f32.f16 {hi_f}, {hi_h};"));
        s.emit(&format!("add.rn.f32 {sum}, {lo_f}, {hi_f};"));
        sum
    }

    pub(super) fn emit_unpack_f16x2_to_f32(&self, v: PtxU32) -> [PtxF32; 2] {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let lo_h = s.fresh_u16(u);
        let hi_h = s.fresh_u16(u);
        let lo_f = s.fresh_f32(u);
        let hi_f = s.fresh_f32(u);
        s.emit(&format!("mov.b32 {{{lo_h}, {hi_h}}}, {v};"));
        s.emit(&format!("cvt.f32.f16 {lo_f}, {lo_h};"));
        s.emit(&format!("cvt.f32.f16 {hi_f}, {hi_h};"));
        [lo_f, hi_f]
    }

    pub(super) fn emit_cmp_f32_ieee(&self, op: SimtCmp, a: PtxF32, b: PtxF32) -> Option<PtxPred> {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, a.0),
            ValueKey::new(RegClass::F32, b.0),
        ]);
        let dst = s.fresh_pred(u);
        let cmp = match op {
            SimtCmp::Eq => "eq",
            SimtCmp::Ne => "neu",
            SimtCmp::Lt => "lt",
            SimtCmp::Le => "le",
            SimtCmp::Gt => "gt",
            SimtCmp::Ge => "ge",
        };
        s.emit(&format!("setp.{cmp}.f32 {dst}, {a}, {b};"));
        Some(dst)
    }

    pub(super) fn emit_cvt_f32_to_u32_rz_sat(&self, v: PtxF32) -> Option<PtxU32> {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let raw = s.fresh_u32(u);
        let is_num = s.fresh_pred(u);
        let dst = s.fresh_u32(u);
        s.emit(&format!("cvt.rzi.u32.f32 {raw}, {v};"));
        s.emit(&format!("setp.num.f32 {is_num}, {v}, {v};"));
        s.emit(&format!("selp.u32 {dst}, {raw}, 0, {is_num};"));
        Some(dst)
    }

    pub(super) fn emit_cvt_f32_to_s32_rz_sat(&self, v: PtxF32) -> Option<PtxU32> {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let raw_s = s.fresh_s32(u);
        let raw_u = s.fresh_u32(u);
        let is_num = s.fresh_pred(u);
        let dst = s.fresh_u32(u);
        s.emit(&format!("cvt.rzi.s32.f32 {raw_s}, {v};"));
        s.emit(&format!("mov.b32 {raw_u}, {raw_s};"));
        s.emit(&format!("setp.num.f32 {is_num}, {v}, {v};"));
        s.emit(&format!("selp.u32 {dst}, {raw_u}, 0, {is_num};"));
        Some(dst)
    }

    pub(super) fn emit_cvt_e2m1x2_f16x2(
        &self,
        packed_u32: PtxU32,
        pair_idx: u8,
    ) -> Result<PtxF16x2, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::BLACKWELL_FP4, "cvt.rn.f16x2.e2m1x2")?;
        if pair_idx >= 4 {
            return Err(format!(
                "cvt_e2m1x2_f16x2 pair_idx {pair_idx} out of range 0..4"
            ));
        }
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, packed_u32.0));
        let byte_reg = s.fresh_b8();
        if pair_idx == 0 {
            s.emit(&format!("cvt.u8.u32 {byte_reg}, {packed_u32};"));
        } else {
            let shifted = s.fresh_u32(u);
            s.emit(&format!(
                "shr.u32 {shifted}, {packed_u32}, {};",
                u32::from(pair_idx) * 8
            ));
            s.emit(&format!("cvt.u8.u32 {byte_reg}, {shifted};"));
        }
        let dst = s.fresh_f16x2(u);
        s.emit(&format!("cvt.rn.f16x2.e2m1x2 {dst}, {byte_reg};"));
        Ok(dst)
    }

    pub(super) fn emit_decode_e2m1_f32(&self, raw_nibble: PtxU32) -> Option<PtxF32> {
        // Every E2M1 magnitude `0..7` has F16 low byte `0x00` and high byte in the 8-byte table
        // `{0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}` (`0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0`).
        // A single `prmt.b32` + sign `lop3.b32` + `cvt.f32.f16` decodes all 16 nibbles bit-exactly
        // (including `-0.0` for `0x8`) with zero predicates or branches.
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, raw_nibble.0));
        let sel_sh = s.fresh_u32(u);
        let sel = s.fresh_u32(u);
        let mag = s.fresh_u32(u);
        let sg = s.fresh_u32(u);
        let h_u32 = s.fresh_u32(u);
        let h16 = s.fresh_u16(u);
        let dst = s.fresh_f32(u);
        s.emit(&format!("shl.b32 {sel_sh}, {raw_nibble}, 4;"));
        s.emit(&format!("and.b32 {sel}, {sel_sh}, 0x0070;"));
        s.emit(&format!("prmt.b32 {mag}, 0x3E3C3800, 0x46444240, {sel};"));
        s.emit(&format!("shl.b32 {sg}, {raw_nibble}, 12;"));
        s.emit(&format!("lop3.b32 {h_u32}, {mag}, {sg}, 0x8000, 0xF8;"));
        s.emit(&format!("cvt.u16.u32 {h16}, {h_u32};"));
        s.emit(&format!("cvt.f32.f16 {dst}, {h16};"));
        Some(dst)
    }

    pub(super) fn emit_decode_e2m1x2_f16x2_lut(
        &self,
        packed_u32: PtxU32,
        pair_idx: u8,
    ) -> Option<PtxF16x2> {
        if pair_idx >= 4 {
            return None;
        }
        // Fast PTX `prmt.b32` 8-byte LUT decode for pre-SM120 CUDA (e.g. sm_70/sm_80/sm_86/sm_89/sm_90):
        // All 8 E2M1 magnitudes map to exact F16 values with low byte `0x00` and high byte in:
        //   LUT_LO = 0x3E3C3800 = [0x00, 0x38, 0x3C, 0x3E] -> [0.0, 0.5, 1.0, 1.5]
        //   LUT_HI = 0x46444240 = [0x40, 0x42, 0x44, 0x46] -> [2.0, 3.0, 4.0, 6.0]
        // Selector bytes `[0, mag0, 0, mag1]` produce `[0x00, hi0, 0x00, hi1]` in ONE `prmt.b32`,
        // then two `lop3.b32 (a | (b & c), 0xF8)` merge `sign0` (bit 15) and `sign1` (bit 31).
        // Shifts are fused with `pair_idx * 8` (8-9 PTX ops total, zero predicates/branches).
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, packed_u32.0));
        let shift_reg = |s: &mut PtxState, src: PtxU32, delta: i32| -> PtxU32 {
            if delta == 0 {
                src
            } else if delta > 0 {
                let r = s.fresh_u32(u);
                s.emit(&format!("shl.b32 {r}, {src}, {delta};"));
                r
            } else {
                let r = s.fresh_u32(u);
                s.emit(&format!("shr.b32 {r}, {src}, {};", -delta));
                r
            }
        };
        let p = i32::from(pair_idx) * 8;
        let t0_raw = shift_reg(&mut s, packed_u32, 4 - p);
        let t1_raw = shift_reg(&mut s, packed_u32, 8 - p);
        let t0 = s.fresh_u32(u);
        s.emit(&format!("and.b32 {t0}, {t0_raw}, 0x0070;"));
        let sel = s.fresh_u32(u);
        s.emit(&format!("lop3.b32 {sel}, {t0}, {t1_raw}, 0x7000, 0xF8;"));
        let mag = s.fresh_u32(u);
        s.emit(&format!("prmt.b32 {mag}, 0x3E3C3800, 0x46444240, {sel};"));
        let sg0 = shift_reg(&mut s, packed_u32, 12 - p);
        let sg1 = shift_reg(&mut s, packed_u32, 24 - p);
        let with_s0 = s.fresh_u32(u);
        s.emit(&format!("lop3.b32 {with_s0}, {mag}, {sg0}, 0x8000, 0xF8;"));
        let dst = s.fresh_f16x2(u);
        s.emit(&format!(
            "lop3.b32 {dst}, {with_s0}, {sg1}, 0x80000000, 0xF8;"
        ));
        Some(dst)
    }
}
