//! Register conversions, paired arithmetic and sub-byte decoding.

use super::*;

impl MslState {
    pub(super) fn cvt_u32_to_u64(&mut self, v: MslU32) -> MslU64 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = self.fresh_u64_scalar(u, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_u64(id, &format!("ulong({v})"));
        }
        dst
    }

    pub(super) fn cvt_u64_to_u32(&mut self, v: MslU64) -> MslU32 {
        let u = self.use_u64(v);
        let src = self.base_expr(v);
        let dst = self.fresh_u32(u);
        match v {
            MslU64::Buf(_) | MslU64::Ptr { .. } => {
                self.emit_u32(dst, &format!("uint(reinterpret_cast<ulong>({src}))"));
            }
            MslU64::Scalar(_) => {
                self.emit_u32(dst, &format!("uint({src})"));
            }
        }
        dst
    }

    pub(super) fn cvt_f16_to_f32(&mut self, bits: MslU16) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U16, bits.0));
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("float(as_type<half>({bits}))"));
        dst
    }

    pub(super) fn cvt_f32_to_f16(&mut self, v: MslF32) -> MslU16 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = self.fresh_u16(u);
        self.emit_u16(dst, &format!("as_type<ushort>(half({v}))"));
        dst
    }

    pub(super) fn cvt_bf16_to_f32(&mut self, bits: MslU16) -> MslF32 {
        self.require_feature(MslFeature::BFloat16, "cvt_bf16_to_f32");
        let u = self.verifier.use_val(ValueKey::new(RegClass::U16, bits.0));
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("float(as_type<bfloat>({bits}))"));
        dst
    }

    pub(super) fn cvt_f32_to_bf16(&mut self, v: MslF32) -> MslU16 {
        self.require_feature(MslFeature::BFloat16, "cvt_f32_to_bf16");
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = self.fresh_u16(u);
        self.emit_u16(dst, &format!("as_type<ushort>(bfloat({v}))"));
        dst
    }

    pub(super) fn pack_f32x2_to_f16x2_u32(
        &mut self,
        lo: MslF32,
        hi: MslF32,
    ) -> Result<MslU32, String> {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, lo.0),
            ValueKey::new(RegClass::F32, hi.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("as_type<uint>(half2(half({lo}), half({hi})))"));
        Ok(dst)
    }

    pub(super) fn pack_f32x2_to_bf16x2_u32(
        &mut self,
        lo: MslF32,
        hi: MslF32,
    ) -> Result<MslU32, String> {
        self.require_feature(MslFeature::BFloat16, "pack_f32x2_to_bf16x2_u32");
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F32, lo.0),
            ValueKey::new(RegClass::F32, hi.0),
        ]);
        let dst = self.fresh_u32(u);
        self.emit_u32(
            dst,
            &format!("as_type<uint>(bfloat2(bfloat({lo}), bfloat({hi})))"),
        );
        Ok(dst)
    }

    pub(super) fn cvt_s32_to_f32(&mut self, v: MslS32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::S32, v.0));
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("float({v})"));
        dst
    }

    pub(super) fn cvt_f32_to_s32_rz(&mut self, v: MslF32) -> MslS32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = self.fresh_s32(u);
        self.emit_s32(dst, &format!("int(trunc({v}))"));
        dst
    }

    pub(super) fn bitcast_u32_to_f32(&mut self, v: MslU32) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("as_type<float>({v})"));
        dst
    }

    pub(super) fn bitcast_f32_to_u32(&mut self, v: MslF32) -> MslU32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F32, v.0));
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("as_type<uint>({v})"));
        dst
    }

    pub(super) fn bitcast_s32_to_u32(&mut self, v: MslS32) -> MslU32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::S32, v.0));
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("as_type<uint>({v})"));
        dst
    }

    pub(super) fn bitcast_u32_to_f16x2(&mut self, v: MslU32) -> MslF16x2 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = self.fresh_f16x2(u);
        self.emit_f16x2(dst, &format!("as_type<half2>({v})"));
        dst
    }

    pub(super) fn bitcast_f16x2_to_u32(&mut self, v: MslF16x2) -> Option<MslU32> {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F16x2, v.0));
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("as_type<uint>({v})"));
        Some(dst)
    }

    pub(super) fn bitcast_u32_to_bf16x2(&mut self, v: MslU32) -> MslBF16x2 {
        self.require_feature(MslFeature::BFloat16, "bitcast_u32_to_bf16x2");
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let dst = self.fresh_bf16x2(u);
        self.emit_bf16x2(dst, &format!("as_type<bfloat2>({v})"));
        dst
    }

    pub(super) fn fma_f16x2(&mut self, a: MslF16x2, b: MslF16x2, c: MslF16x2) -> MslF16x2 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::F16x2, a.0),
            ValueKey::new(RegClass::F16x2, b.0),
            ValueKey::new(RegClass::F16x2, c.0),
        ]);
        let dst = self.fresh_f16x2(u);
        self.emit_f16x2(dst, &format!("fma({a}, {b}, {c})"));
        dst
    }

    pub(super) fn fma_bf16x2(&mut self, a: MslBF16x2, b: MslBF16x2, c: MslBF16x2) -> MslBF16x2 {
        let u = self.verifier.join_uses(&[
            ValueKey::new(RegClass::BF16x2, a.0),
            ValueKey::new(RegClass::BF16x2, b.0),
            ValueKey::new(RegClass::BF16x2, c.0),
        ]);
        let dst = self.fresh_bf16x2(u);
        self.emit_bf16x2(dst, &format!("fma({a}, {b}, {c})"));
        dst
    }

    pub(super) fn f16x2_sum_to_f32(&mut self, v: MslF16x2) -> MslF32 {
        let u = self.verifier.use_val(ValueKey::new(RegClass::F16x2, v.0));
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("float({v}.x) + float({v}.y)"));
        dst
    }

    pub(super) fn unpack_f16x2_to_f32(&mut self, v: MslU32) -> [MslF32; 2] {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, v.0));
        let h = self.fresh_f16x2(u);
        self.emit_f16x2(h, &format!("as_type<half2>({v})"));
        let lo = self.fresh_f32(u);
        self.emit_f32(lo, &format!("float({h}.x)"));
        let hi = self.fresh_f32(u);
        self.emit_f32(hi, &format!("float({h}.y)"));
        [lo, hi]
    }

    pub(super) fn decode_e2m1_f32(&mut self, raw_nibble: MslU32) -> Option<MslF32> {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::U32, raw_nibble.0));
        self.uses_e2m1_f32_lut = true;
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("seismic_e2m1_f32_lut[{raw_nibble} & 15u]"));
        Some(dst)
    }
}

impl MslEmitter<'_> {
    pub(super) fn emit_decode_e2m1x2_f16x2_lut(
        &self,
        packed_u32: MslU32,
        pair_idx: u8,
    ) -> Option<MslF16x2> {
        if pair_idx >= 4 {
            return None;
        }
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, packed_u32.0));
        s.uses_e2m1_f16_lut = true;
        let dst = s.fresh_f16x2(u);
        let shift = u32::from(pair_idx) * 8;
        let expr = if shift == 0 {
            format!(
                "half2(seismic_e2m1_f16_lut[{packed_u32} & 15u], seismic_e2m1_f16_lut[({packed_u32} >> 4u) & 15u])"
            )
        } else {
            format!(
                "half2(seismic_e2m1_f16_lut[({packed_u32} >> {shift}u) & 15u], seismic_e2m1_f16_lut[({packed_u32} >> {sh_hi}u) & 15u])",
                sh_hi = shift + 4
            )
        };
        s.emit_f16x2(dst, &expr);
        Some(dst)
    }
}
