//! Numeric conversions, bitcasts and arithmetic on packed halves.

use super::*;
use crate::half::{self, Nan};

impl<'d> SpirvState<'d> {
    /// The low lane alone suffices for a scalar load. UnpackHalf2x16
    /// consumes a 32-bit word and never requires shaderFloat16.
    fn unpack_half<const LANES: usize>(&mut self, word: u32, uniformity: Uniformity) -> [SpirvF32; LANES] {
        let pair_ty = self.ty_v2f32();
        let scalar_ty = self.ty_f32();
        let pair = self.fresh_id();
        self.emit_body(
            op::EXT_INST,
            &[pair_ty, pair, self.glsl_ext_id, glsl::UNPACK_HALF2X16, word],
        );
        std::array::from_fn(|lane| {
            let dst = self.fresh_id();
            self.define_ssa(RegClass::F32, dst, uniformity);
            self.emit_body(op::COMPOSITE_EXTRACT, &[scalar_ty, dst, pair, lane as u32]);
            SpirvF32(SpirvRef::Ssa(dst))
        })
    }

    /// Round an `f32` SSA value to IEEE 754 `bf16` (round-to-nearest-even,
    /// preserving NaN as a quiet NaN), returning the 16-bit payload in the low
    /// 16 bits of a `u32` (high 16 bits zero).
    fn f32_to_bf16_u32(&mut self, v_id: u32) -> u32 {
        let u32_ty = self.ty_u32();
        let bool_ty = self.ty_bool();
        let c1 = self.get_const_u32(1);
        let c16 = self.get_const_u32(16);
        let c_bias = self.get_const_u32(0x7FFF);
        let c_abs_mask = self.get_const_u32(0x7FFF_FFFF);
        let c_inf = self.get_const_u32(0x7F80_0000);
        let c_qnan_bit = self.get_const_u32(0x0040);

        let bits = self.fresh_id();
        self.emit_body(op::BITCAST, &[u32_ty, bits, v_id]);

        let shifted = self.fresh_id();
        self.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, shifted, bits, c16]);
        let lsb = self.bit_and_u32(shifted, c1);
        let bias = self.fresh_id();
        self.emit_body(op::I_ADD, &[u32_ty, bias, c_bias, lsb]);
        let rounded_bits = self.fresh_id();
        self.emit_body(op::I_ADD, &[u32_ty, rounded_bits, bits, bias]);
        let rounded = self.fresh_id();
        self.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, rounded, rounded_bits, c16]);

        let abs_bits = self.bit_and_u32(bits, c_abs_mask);
        let is_nan = self.fresh_id();
        self.emit_body(op::U_GREATER_THAN, &[bool_ty, is_nan, abs_bits, c_inf]);
        let qnan = self.bit_or_u32(shifted, c_qnan_bit);
        let dst = self.fresh_id();
        self.emit_body(op::SELECT, &[u32_ty, dst, is_nan, qnan, rounded]);
        dst
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_cvt_u32_to_u64(&self, v: SpirvU32) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(v);
        let ty = s.ty_u64();
        let v_id = s.read_u32(v);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::U_CONVERT, &[ty, dst, v_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_cvt_u64_to_u32(&self, v: SpirvU64) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(v);
        let ty = s.ty_u32();
        let v_id = s.read_u64(v);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::U_CONVERT, &[ty, dst, v_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_cvt_f16_to_f32(&self, bits: SpirvU16) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u16(bits);
        if !s.target.caps.contains(SpirvCapFlags::FLOAT16) {
            let ty = s.ty_u32();
            let word = s.fresh_id();
            s.emit_body(op::U_CONVERT, &[ty, word, bits.0]);
            return s.unpack_half::<1>(word, u)[0];
        }
        let f16_ty = s.ty_f16();
        let f32_ty = s.ty_f32();
        let h = s.fresh_id();
        s.emit_body(op::BITCAST, &[f16_ty, h, bits.0]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::F_CONVERT, &[f32_ty, dst, h]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_cvt_f32_to_f16(&self, v: SpirvF32) -> SpirvU16 {
        if !self.target().caps.contains(SpirvCapFlags::FLOAT16) {
            let payload = half::encode(self, v, Nan::QuietPayload);
            let mut s = self.state.borrow_mut();
            let u = s.use_u32(payload);
            let ty = s.ty_u16();
            let id = s.read_u32(payload);
            let dst = s.fresh_id();
            s.define_ssa(RegClass::U16, dst, u);
            s.emit_body(op::U_CONVERT, &[ty, dst, id]);
            return SpirvU16(dst);
        }
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(v);
        let f16_ty = s.ty_f16();
        let u16_ty = s.ty_u16();
        let v_id = s.read_f32(v);
        let h = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f16_ty, h, v_id]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U16, dst, u);
        s.emit_body(op::BITCAST, &[u16_ty, dst, h]);
        SpirvU16(dst)
    }

    pub(super) fn lower_cvt_bf16_to_f32(&self, bits: SpirvU16) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u16(bits);
        let u32_ty = s.ty_u32();
        let f32_ty = s.ty_f32();
        let c16 = s.get_const_u32(16);
        let wide = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u32_ty, wide, bits.0]);
        let shifted = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, shifted, wide, c16]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::BITCAST, &[f32_ty, dst, shifted]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_cvt_f32_to_bf16(&self, v: SpirvF32) -> SpirvU16 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(v);
        let u16_ty = s.ty_u16();
        let v_id = s.read_f32(v);
        let bf16_u32 = s.f32_to_bf16_u32(v_id);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U16, dst, u);
        s.emit_body(op::U_CONVERT, &[u16_ty, dst, bf16_u32]);
        SpirvU16(dst)
    }

    pub(super) fn lower_pack_f32x2_to_f16x2_u32(&self, lo: SpirvF32, hi: SpirvF32) -> Result<SpirvU32, String> {
        if !self.target().caps.contains(SpirvCapFlags::FLOAT16) {
            let lo = half::encode(self, lo, Nan::QuietPayload);
            let hi = half::encode(self, hi, Nan::QuietPayload);
            return Ok(self.or_u32(lo, self.shl_u32(hi, self.const_u32(16))));
        }
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(lo).join(s.use_f32(hi));
        let f16_ty = s.ty_f16();
        let v2f16_ty = s.ty_v2f16();
        let u32_ty = s.ty_u32();
        let lo_id = s.read_f32(lo);
        let hi_id = s.read_f32(hi);
        let h_lo = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f16_ty, h_lo, lo_id]);
        let h_hi = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f16_ty, h_hi, hi_id]);
        let vec_id = s.fresh_id();
        s.emit_body(op::COMPOSITE_CONSTRUCT, &[v2f16_ty, vec_id, h_lo, h_hi]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::BITCAST, &[u32_ty, dst, vec_id]);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    pub(super) fn lower_pack_f32x2_to_bf16x2_u32(&self, lo: SpirvF32, hi: SpirvF32) -> Result<SpirvU32, String> {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(lo).join(s.use_f32(hi));
        let u32_ty = s.ty_u32();
        let c16 = s.get_const_u32(16);
        let lo_id = s.read_f32(lo);
        let hi_id = s.read_f32(hi);
        let b_lo = s.f32_to_bf16_u32(lo_id);
        let b_hi = s.f32_to_bf16_u32(hi_id);
        let hi_sh = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, hi_sh, b_hi, c16]);
        let dst = s.bit_or_u32(hi_sh, b_lo);
        s.define_ssa(RegClass::U32, dst, u);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    pub(super) fn lower_cvt_s32_to_f32(&self, v: SpirvS32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_s32(v);
        let ty = s.ty_f32();
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::CONVERT_S_TO_F, &[ty, dst, v.0]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_cvt_f32_to_s32_rz(&self, v: SpirvF32) -> SpirvS32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(v);
        let ty = s.ty_s32();
        let v_id = s.read_f32(v);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::S32, dst, u);
        s.emit_body(op::CONVERT_F_TO_S, &[ty, dst, v_id]);
        SpirvS32(dst)
    }

    pub(super) fn lower_bitcast_u32_to_f32(&self, v: SpirvU32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(v);
        let ty = s.ty_f32();
        let v_id = s.read_u32(v);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_bitcast_f32_to_u32(&self, v: SpirvF32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(v);
        let ty = s.ty_u32();
        let v_id = s.read_f32(v);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_bitcast_s32_to_u32(&self, v: SpirvS32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_s32(v);
        let ty = s.ty_u32();
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::BITCAST, &[ty, dst, v.0]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_supports_native_f16x2(&self) -> bool {
        let s = self.state.borrow();
        if !s.target.caps.contains(SpirvCapFlags::FLOAT16) || !s.exact_math {
            return false;
        }
        let fc = s.target.caps.to_float_control_capabilities();
        let has_rte_16 = fc.supports_rounding_modes(
            Some(FloatRoundingMode::Rte),
            Some(FloatRoundingMode::Rte),
            None,
        ) || (fc.rounding_mode_independence != FloatControlsIndependence::None
            && fc.supports_rounding_modes(Some(FloatRoundingMode::Rte), None, None));
        let has_denorm_16 = fc.supports_denorm_modes(
            Some(FloatDenormMode::Preserve),
            Some(FloatDenormMode::Preserve),
            None,
        ) || (fc.denorm_behavior_independence != FloatControlsIndependence::None
            && fc.supports_denorm_modes(Some(FloatDenormMode::Preserve), None, None));
        fc.f16.signed_zero_inf_nan_preserve && has_rte_16 && has_denorm_16
    }

    pub(super) fn lower_bitcast_u32_to_f16x2(&self, v: SpirvU32) -> SpirvF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(v);
        let ty = s.ty_v2f16();
        let v_id = s.read_u32(v);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F16x2, dst, u);
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        SpirvF16x2(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_bitcast_f16x2_to_u32(&self, v: SpirvF16x2) -> Option<SpirvU32> {
        let mut s = self.state.borrow_mut();
        let u = s.use_f16x2(v);
        let ty = s.ty_u32();
        let v_id = s.read_f16x2(v);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::BITCAST, &[ty, dst, v_id]);
        Some(SpirvU32(SpirvRef::Ssa(dst)))
    }

    pub(super) fn lower_bitcast_u32_to_bf16x2(&self, v: SpirvU32) -> SpirvBF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(v);
        let v_id = s.read_u32(v);
        s.define_ssa(RegClass::BF16x2, v_id, u);
        SpirvBF16x2(v_id)
    }

    pub(super) fn lower_fma_f16x2(&self, a: SpirvF16x2, b: SpirvF16x2, c: SpirvF16x2) -> SpirvF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f16x2(a).join(s.use_f16x2(b)).join(s.use_f16x2(c));
        let ty = s.ty_v2f16();
        let a_id = s.read_f16x2(a);
        let b_id = s.read_f16x2(b);
        let c_id = s.read_f16x2(c);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F16x2, dst, u);
        s.emit_fma(ty, dst, a_id, b_id, c_id);
        SpirvF16x2(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_fma_bf16x2(&self, a: SpirvBF16x2, b: SpirvBF16x2, c: SpirvBF16x2) -> SpirvBF16x2 {
        // Portable Vulkan 1.3 BF16x2 FMA via exact f32 lane unpack + FMA + repack.
        let mut s = self.state.borrow_mut();
        let u = s
            .use_bf16x2(a)
            .join(s.use_bf16x2(b))
            .join(s.use_bf16x2(c));
        let u32_ty = s.ty_u32();
        let f32_ty = s.ty_f32();
        let c16 = s.get_const_u32(16);
        let hi_mask = s.get_const_u32(0xFFFF_0000);

        let unpack_lo = |s: &mut SpirvState, x: u32| -> u32 {
            let sh = s.fresh_id();
            s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, sh, x, c16]);
            let f = s.fresh_id();
            s.emit_body(op::BITCAST, &[f32_ty, f, sh]);
            f
        };
        let unpack_hi = |s: &mut SpirvState, x: u32| -> u32 {
            let masked = s.bit_and_u32(x, hi_mask);
            let f = s.fresh_id();
            s.emit_body(op::BITCAST, &[f32_ty, f, masked]);
            f
        };

        let a_lo = unpack_lo(&mut s, a.0);
        let b_lo = unpack_lo(&mut s, b.0);
        let c_lo = unpack_lo(&mut s, c.0);
        let r_lo = s.fresh_id();
        s.emit_fma(f32_ty, r_lo, a_lo, b_lo, c_lo);

        let a_hi = unpack_hi(&mut s, a.0);
        let b_hi = unpack_hi(&mut s, b.0);
        let c_hi = unpack_hi(&mut s, c.0);
        let r_hi = s.fresh_id();
        s.emit_fma(f32_ty, r_hi, a_hi, b_hi, c_hi);

        let lo_16 = s.f32_to_bf16_u32(r_lo);
        let hi_16_lo = s.f32_to_bf16_u32(r_hi);
        let hi_16 = s.fresh_id();
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[u32_ty, hi_16, hi_16_lo, c16]);

        let packed = s.bit_or_u32(hi_16, lo_16);
        s.define_ssa(RegClass::BF16x2, packed, u);
        SpirvBF16x2(packed)
    }

    pub(super) fn lower_f16x2_sum_to_f32(&self, v: SpirvF16x2) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f16x2(v);
        let f16_ty = s.ty_f16();
        let f32_ty = s.ty_f32();
        let v_id = s.read_f16x2(v);
        let lo_h = s.fresh_id();
        s.emit_body(op::COMPOSITE_EXTRACT, &[f16_ty, lo_h, v_id, 0]);
        let hi_h = s.fresh_id();
        s.emit_body(op::COMPOSITE_EXTRACT, &[f16_ty, hi_h, v_id, 1]);
        let lo_f = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f32_ty, lo_f, lo_h]);
        let hi_f = s.fresh_id();
        s.emit_body(op::F_CONVERT, &[f32_ty, hi_f, hi_h]);
        let sum = s.fresh_id();
        s.define_ssa(RegClass::F32, sum, u);
        s.emit_body(op::F_ADD, &[f32_ty, sum, lo_f, hi_f]);
        SpirvF32(SpirvRef::Ssa(sum))
    }

    pub(super) fn lower_unpack_f16x2_to_f32(&self, v: SpirvU32) -> [SpirvF32; 2] {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(v);
        let word = s.read_u32(v);
        s.unpack_half(word, u)
    }
}
