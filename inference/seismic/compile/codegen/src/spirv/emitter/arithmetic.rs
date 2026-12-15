//! Integer, floating-point and packed dot instructions, including exact math controls.

use super::*;

impl<'d> SpirvState<'d> {
    /// Emit either direct `OpFmaKHR` (when the per-width `FMA_KHR*` capability
    /// witness is enabled) or `GLSL.std.450 Fma`, eliminating all post-emit
    /// SPIR-V binary rewriting.
    pub(super) fn emit_fma(&mut self, ty: u32, dst: u32, a: u32, b: u32, c: u32) {
        let width_flag = if Some(ty) == self.t_f16 || Some(ty) == self.t_v2f16 {
            Some(SpirvCapFlags::FMA_KHR_F16)
        } else if Some(ty) == self.t_f32 || Some(ty) == self.t_v2f32 {
            Some(SpirvCapFlags::FMA_KHR)
        } else {
            None
        };
        if let Some(flag) = width_flag {
            if self.target.caps.contains(flag) {
                let _ = self.require_cap(flag, cap::FMA_KHR, (1, 5), "OpFmaKHR");
                self.extensions.insert("SPV_KHR_fma");
                self.emit_body(op::FMA_KHR, &[ty, dst, a, b, c]);
                return;
            }
        }
        let ext = self.glsl_ext_id;
        self.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::FMA, a, b, c]);
    }

    fn maybe_mark_no_contraction(&mut self, id: u32) {
        if self.exact_math {
            self.no_contraction_ids.push(id);
        }
    }

    /// Fast two-part Cody-Waite `2*pi` range reduction in FP32 before
    /// `GLSL.std.450` `Sin` / `Cos` (whose Vulkan spec accuracy is undefined
    /// for `|x| > pi`), keeping RoPE phases accurate up to 524K+ positions
    /// while guarding `|x| <= 524288.0` (`2^19`) so huge magnitudes (`>= 2^20`,
    /// `Inf`, `NaN`) bypass FP32 Cody-Waite rounding overflow and pass `x`
    /// directly to `Sin` / `Cos`.
    fn emit_cody_waite_reduce_two_pi(&mut self, a_id: u32) -> u32 {
        const MAX_CW_MAG: f32 = 524_288.0;
        const INV_TWO_PI: f32 = (1.0_f64 / std::f64::consts::TAU) as f32;
        const TWO_PI_HI: f32 = std::f64::consts::TAU as f32;
        const TWO_PI_LO: f32 = (std::f64::consts::TAU - (TWO_PI_HI as f64)) as f32;

        let ty = self.ty_f32();
        let bool_ty = self.ty_bool();
        let ext = self.glsl_ext_id;
        let max_mag = self.get_const_f32(MAX_CW_MAG);
        let inv_c = self.get_const_f32(INV_TWO_PI);
        let neg_hi = self.get_const_f32(-TWO_PI_HI);
        let neg_lo = self.get_const_f32(-TWO_PI_LO);

        let abs_a = self.fresh_id();
        self.emit_body(op::EXT_INST, &[ty, abs_a, ext, glsl::F_ABS, a_id]);

        let in_range = self.fresh_id();
        self.emit_body(op::F_ORD_LESS_THAN_EQUAL, &[bool_ty, in_range, abs_a, max_mag]);

        let scaled = self.fresh_id();
        self.emit_body(op::F_MUL, &[ty, scaled, a_id, inv_c]);
        self.maybe_mark_no_contraction(scaled);

        let k = self.fresh_id();
        self.emit_body(op::EXT_INST, &[ty, k, ext, glsl::ROUND_EVEN, scaled]);
        self.maybe_mark_no_contraction(k);

        let r1 = self.fresh_id();
        self.emit_fma(ty, r1, k, neg_hi, a_id);
        self.maybe_mark_no_contraction(r1);

        let r = self.fresh_id();
        self.emit_fma(ty, r, k, neg_lo, r1);
        self.maybe_mark_no_contraction(r);

        let out = self.fresh_id();
        self.emit_body(op::SELECT, &[ty, out, in_range, r, a_id]);
        out
    }

    fn bit_not_u32(&mut self, a: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::NOT, &[ty, dst, a]);
        dst
    }

    pub(super) fn bit_and_u32(&mut self, a: u32, b: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::BITWISE_AND, &[ty, dst, a, b]);
        dst
    }

    pub(super) fn bit_or_u32(&mut self, a: u32, b: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::BITWISE_OR, &[ty, dst, a, b]);
        dst
    }

    fn bit_xor_u32(&mut self, a: u32, b: u32) -> u32 {
        let ty = self.ty_u32();
        let dst = self.fresh_id();
        self.emit_body(op::BITWISE_XOR, &[ty, dst, a, b]);
        dst
    }
}

impl<'d> SpirvEmitter<'d> {
    /// Emit `SPV_KHR_integer_dot_product` signed×signed 4×8-bit packed dot product
    /// (`OpSDot` with `PackedVectorFormat4x8Bit`) accumulated into `acc: i32`.
    ///
    /// Gated by `SpirvCapFlags::DOT_4X8` (never hardcoded by vendor). Uses packed
    /// `u32` operands so `OpCapability Int8` is not required.
    pub fn sdot_4x8_packed(
        &self,
        a: SpirvU32,
        b: SpirvU32,
        acc: SpirvS32,
    ) -> Result<SpirvS32, String> {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b)).join(s.use_s32(acc));
        s.require_cap(SpirvCapFlags::DOT_4X8, cap::DOT_PRODUCT, (1, 5), "OpSDot")?;
        s.capabilities
            .insert(cap::DOT_PRODUCT_INPUT_4X8_BIT_PACKED);
        s.extensions.insert("SPV_KHR_integer_dot_product");
        let s32_ty = s.ty_s32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dot = s.fresh_id();
        s.emit_body(
            op::S_DOT,
            &[s32_ty, dot, a_id, b_id, PACKED_VECTOR_FORMAT_4X8_BIT],
        );
        let dst = s.fresh_id();
        s.define_ssa(RegClass::S32, dst, u);
        s.emit_body(op::I_ADD, &[s32_ty, dst, dot, acc.0]);
        Ok(SpirvS32(dst))
    }

    /// Emit `SPV_KHR_integer_dot_product` signed×unsigned 4×8-bit packed dot product
    /// (`OpSUDot` with `PackedVectorFormat4x8Bit`: `a_signed` as 4×`i8`, `b_unsigned`
    /// as 4×`u8`) accumulated into `acc: i32`.
    ///
    /// Gated by `SpirvCapFlags::DOT_4X8_MIXED_SIGN` (kept independent from
    /// `DOT_4X8` so devices without hardware mixed-sign dot acceleration fail
    /// closed rather than silently falling into slow driver emulation).
    pub fn sudot_4x8_packed(
        &self,
        a_signed: SpirvU32,
        b_unsigned: SpirvU32,
        acc: SpirvS32,
    ) -> Result<SpirvS32, String> {
        let mut s = self.state.borrow_mut();
        let u = s
            .use_u32(a_signed)
            .join(s.use_u32(b_unsigned))
            .join(s.use_s32(acc));
        s.require_cap(
            SpirvCapFlags::DOT_4X8_MIXED_SIGN,
            cap::DOT_PRODUCT,
            (1, 5),
            "OpSUDot",
        )?;
        s.capabilities
            .insert(cap::DOT_PRODUCT_INPUT_4X8_BIT_PACKED);
        s.extensions.insert("SPV_KHR_integer_dot_product");
        let s32_ty = s.ty_s32();
        let a_id = s.read_u32(a_signed);
        let b_id = s.read_u32(b_unsigned);
        let dot = s.fresh_id();
        s.emit_body(
            op::SU_DOT,
            &[s32_ty, dot, a_id, b_id, PACKED_VECTOR_FORMAT_4X8_BIT],
        );
        let dst = s.fresh_id();
        s.define_ssa(RegClass::S32, dst, u);
        s.emit_body(op::I_ADD, &[s32_ty, dst, dot, acc.0]);
        Ok(SpirvS32(dst))
    }

    /// Emit `SPV_KHR_integer_dot_product` unsigned×unsigned 4×8-bit packed dot product
    /// (`OpUDot` with `PackedVectorFormat4x8Bit`: both `a` and `b` as 4×`u8`) accumulated
    /// into `acc: u32`.
    ///
    /// Gated by `SpirvCapFlags::DOT_4X8_UNSIGNED` (never hardcoded by vendor). Uses packed
    /// `u32` operands so `OpCapability Int8` is not required.
    pub fn udot_4x8_packed(
        &self,
        a: SpirvU32,
        b: SpirvU32,
        acc: SpirvU32,
    ) -> Result<SpirvU32, String> {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b)).join(s.use_u32(acc));
        s.require_cap(
            SpirvCapFlags::DOT_4X8_UNSIGNED,
            cap::DOT_PRODUCT,
            (1, 5),
            "OpUDot",
        )?;
        s.capabilities
            .insert(cap::DOT_PRODUCT_INPUT_4X8_BIT_PACKED);
        s.extensions.insert("SPV_KHR_integer_dot_product");
        let u32_ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let acc_id = s.read_u32(acc);
        let dot = s.fresh_id();
        s.emit_body(
            op::U_DOT,
            &[u32_ty, dot, a_id, b_id, PACKED_VECTOR_FORMAT_4X8_BIT],
        );
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::I_ADD, &[u32_ty, dst, dot, acc_id]);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_add_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, SpirvState::ref_id(a.0));
        let kb = ValueKey::new(RegClass::U32, SpirvState::ref_id(b.0));
        let u = s.use_u32(a).join(s.use_u32(b));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        let ac = s.const_u32_rev.get(&a_id).copied();
        let bc = s.const_u32_rev.get(&b_id).copied();
        let sg = s.subgroup_width();
        s.fn_scope.verifier.maybe_propagate_tid_add_sub(
            ValueKey::new(RegClass::U32, dst),
            ka,
            kb,
            ac,
            bc,
            false,
            sg,
        );
        s.emit_body(op::I_ADD, &[ty, dst, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_sub_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, SpirvState::ref_id(a.0));
        let kb = ValueKey::new(RegClass::U32, SpirvState::ref_id(b.0));
        let u = s.use_u32(a).join(s.use_u32(b));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        let ac = s.const_u32_rev.get(&a_id).copied();
        let bc = s.const_u32_rev.get(&b_id).copied();
        let sg = s.subgroup_width();
        s.fn_scope.verifier.maybe_propagate_tid_add_sub(
            ValueKey::new(RegClass::U32, dst),
            ka,
            kb,
            ac,
            bc,
            true,
            sg,
        );
        s.emit_body(op::I_SUB, &[ty, dst, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_mul_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::I_MUL, &[ty, dst, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_shl_u32(&self, a: SpirvU32, shift: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(shift));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let sh_id = s.read_u32(shift);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids SPIR-V UB when `shift >= 32`; fold compile-time constants to skip `OpBitwiseAnd`.
        let masked_sh = if let Some(&c) = s.const_u32_rev.get(&sh_id) {
            if c < 32 {
                sh_id
            } else {
                s.get_const_u32(c & 31)
            }
        } else {
            let mask_id = s.get_const_u32(31);
            s.bit_and_u32(sh_id, mask_id)
        };
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::SHIFT_LEFT_LOGICAL, &[ty, dst, a_id, masked_sh]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_shr_u32(&self, a: SpirvU32, shift: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, SpirvState::ref_id(a.0));
        let base_u = s.use_u32(a).join(s.use_u32(shift));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let sh_id = s.read_u32(shift);
        let shift_c = s.const_u32_rev.get(&sh_id).copied();
        let sg = s.subgroup_width();
        let bt = s.meta.map(|m| m.block_threads);
        let u = s
            .fn_scope
            .verifier
            .shr_u32_uniformity(ka, base_u, shift_c, sg, bt);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Avoids SPIR-V UB when `shift >= 32`; fold compile-time constants to skip `OpBitwiseAnd`.
        let masked_sh = if let Some(c) = shift_c {
            if c < 32 {
                sh_id
            } else {
                s.get_const_u32(c & 31)
            }
        } else {
            let mask_id = s.get_const_u32(31);
            s.bit_and_u32(sh_id, mask_id)
        };
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[ty, dst, a_id, masked_sh]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_shr_i32(&self, a: SpirvU32, shift: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(shift));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let sh_id = s.read_u32(shift);
        // Canonical shift contract across all backends: shift count masked mod 32 (`shift & 31`).
        // Fold compile-time constants to skip `OpBitwiseAnd`.
        let masked_sh = if let Some(&c) = s.const_u32_rev.get(&sh_id) {
            if c < 32 {
                sh_id
            } else {
                s.get_const_u32(c & 31)
            }
        } else {
            let mask_id = s.get_const_u32(31);
            s.bit_and_u32(sh_id, mask_id)
        };
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::SHIFT_RIGHT_ARITHMETIC, &[ty, dst, a_id, masked_sh]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_and_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.bit_and_u32(a_id, b_id);
        s.define_ssa(RegClass::U32, dst, u);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_or_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.bit_or_u32(a_id, b_id);
        s.define_ssa(RegClass::U32, dst, u);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_xor_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.bit_xor_u32(a_id, b_id);
        s.define_ssa(RegClass::U32, dst, u);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_not_u32(&self, a: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a);
        let a_id = s.read_u32(a);
        let dst = s.bit_not_u32(a_id);
        s.define_ssa(RegClass::U32, dst, u);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_div_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let ka = ValueKey::new(RegClass::U32, SpirvState::ref_id(a.0));
        let base_u = s.use_u32(a).join(s.use_u32(b));
        let u32_ty = s.ty_u32();
        let bool_ty = s.ty_bool();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let div_c = s.const_u32_rev.get(&b_id).copied();
        let sg = s.subgroup_width();
        let bt = s.meta.map(|m| m.block_threads);
        let u = s
            .fn_scope
            .verifier
            .div_u32_uniformity(ka, base_u, div_c, sg, bt);
        let zero = s.get_const_u32(0);
        let one = s.get_const_u32(1);
        let nz = s.fresh_id();
        s.emit_body(op::I_NOT_EQUAL, &[bool_ty, nz, b_id, zero]);
        let safe_b = s.fresh_id();
        s.emit_body(op::SELECT, &[u32_ty, safe_b, nz, b_id, one]);
        let raw = s.fresh_id();
        s.emit_body(op::U_DIV, &[u32_ty, raw, a_id, safe_b]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::SELECT, &[u32_ty, dst, nz, raw, zero]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_rem_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let u32_ty = s.ty_u32();
        let bool_ty = s.ty_bool();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let zero = s.get_const_u32(0);
        let one = s.get_const_u32(1);
        let nz = s.fresh_id();
        s.emit_body(op::I_NOT_EQUAL, &[bool_ty, nz, b_id, zero]);
        let safe_b = s.fresh_id();
        s.emit_body(op::SELECT, &[u32_ty, safe_b, nz, b_id, one]);
        let raw = s.fresh_id();
        s.emit_body(op::U_MOD, &[u32_ty, raw, a_id, safe_b]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::SELECT, &[u32_ty, dst, nz, raw, zero]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_rem_u64_u32(&self, lhs: SpirvU64, rhs: u32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(lhs);
        if rhs == 0 {
            let zero = s.get_const_u32(0);
            return SpirvU32(SpirvRef::Ssa(zero));
        }
        let u64_ty = s.ty_u64();
        let u32_ty = s.ty_u32();
        let lhs_id = s.read_u64(lhs);
        let rhs_id = s.get_const_u64(u64::from(rhs));
        let rem64 = s.fresh_id();
        s.emit_body(op::U_MOD, &[u64_ty, rem64, lhs_id, rhs_id]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::U_CONVERT, &[u32_ty, dst, rem64]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_sub_u64(&self, a: SpirvU64, b: SpirvU64) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(a).join(s.use_u64(b));
        let u64_ty = s.ty_u64();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::I_SUB, &[u64_ty, dst, a_id, b_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_mul_u64(&self, a: SpirvU64, b: SpirvU64) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(a).join(s.use_u64(b));
        let u64_ty = s.ty_u64();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::I_MUL, &[u64_ty, dst, a_id, b_id]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_shr_u64(&self, a: SpirvU64, shift: SpirvU32) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(a).join(s.use_u32(shift));
        let u64_ty = s.ty_u64();
        let u32_ty = s.ty_u32();
        let a_id = s.read_u64(a);
        let sh_id = s.read_u32(shift);
        let mask63 = s.get_const_u32(63);
        let masked = s.fresh_id();
        s.emit_body(op::BITWISE_AND, &[u32_ty, masked, sh_id, mask63]);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u64_ty, dst, a_id, masked]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_div_u64(&self, a: SpirvU64, b: SpirvU64) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(a).join(s.use_u64(b));
        let u64_ty = s.ty_u64();
        let bool_ty = s.ty_bool();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let zero = s.get_const_u64(0);
        let one = s.get_const_u64(1);
        let nz = s.fresh_id();
        s.emit_body(op::I_NOT_EQUAL, &[bool_ty, nz, b_id, zero]);
        let safe_b = s.fresh_id();
        s.emit_body(op::SELECT, &[u64_ty, safe_b, nz, b_id, one]);
        let raw = s.fresh_id();
        s.emit_body(op::U_DIV, &[u64_ty, raw, a_id, safe_b]);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::SELECT, &[u64_ty, dst, nz, raw, zero]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_rem_u64(&self, a: SpirvU64, b: SpirvU64) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(a).join(s.use_u64(b));
        let u64_ty = s.ty_u64();
        let bool_ty = s.ty_bool();
        let a_id = s.read_u64(a);
        let b_id = s.read_u64(b);
        let zero = s.get_const_u64(0);
        let one = s.get_const_u64(1);
        let nz = s.fresh_id();
        s.emit_body(op::I_NOT_EQUAL, &[bool_ty, nz, b_id, zero]);
        let safe_b = s.fresh_id();
        s.emit_body(op::SELECT, &[u64_ty, safe_b, nz, b_id, one]);
        let raw = s.fresh_id();
        s.emit_body(op::U_MOD, &[u64_ty, raw, a_id, safe_b]);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::SELECT, &[u64_ty, dst, nz, raw, zero]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_mul_wide_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let u64_ty = s.ty_u64();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let a64 = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u64_ty, a64, a_id]);
        let b64 = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u64_ty, b64, b_id]);
        let dst = s.fresh_id();
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::I_MUL, &[u64_ty, dst, a64, b64]);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_lop3_u32(&self, a: SpirvU32, b: SpirvU32, c: SpirvU32, imm_lut: u8) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b)).join(s.use_u32(c));
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let c_id = s.read_u32(c);

        // Fast-path common SWAR LUTs (0xEA = (a & b) | c).
        let (res, is_const) = match imm_lut {
            0x00 => (s.get_const_u32(0), true),
            0xFF => (s.get_const_u32(u32::MAX), true),
            0xEA => {
                let ab = s.bit_and_u32(a_id, b_id);
                (s.bit_or_u32(ab, c_id), false)
            }
            0x80 => {
                let ab = s.bit_and_u32(a_id, b_id);
                (s.bit_and_u32(ab, c_id), false)
            }
            0xFE => {
                let ab = s.bit_or_u32(a_id, b_id);
                (s.bit_or_u32(ab, c_id), false)
            }
            0x96 => {
                let ab = s.bit_xor_u32(a_id, b_id);
                (s.bit_xor_u32(ab, c_id), false)
            }
            _ => {
                // General 3-input Boolean sum-of-minterms synthesis (bit i corresponds to
                // a=(i>>2)&1, b=(i>>1)&1, c=i&1 per PTX lop3 truth table: ta=0xF0, tb=0xCC, tc=0xAA).
                let na = s.bit_not_u32(a_id);
                let nb = s.bit_not_u32(b_id);
                let nc = s.bit_not_u32(c_id);
                let mut acc: Option<u32> = None;
                for m in 0..8u8 {
                    if (imm_lut & (1u8 << m)) != 0 {
                        let va = if (m & 4) != 0 { a_id } else { na };
                        let vb = if (m & 2) != 0 { b_id } else { nb };
                        let vc = if (m & 1) != 0 { c_id } else { nc };
                        let t0 = s.bit_and_u32(va, vb);
                        let term = s.bit_and_u32(t0, vc);
                        acc = Some(match acc {
                            None => term,
                            Some(prev) => s.bit_or_u32(prev, term),
                        });
                    }
                }
                match acc {
                    Some(v) => (v, false),
                    None => (s.get_const_u32(0), true),
                }
            }
        };
        if !is_const {
            s.define_ssa(RegClass::U32, res, u);
        }
        SpirvU32(SpirvRef::Ssa(res))
    }

    pub(super) fn lower_prmt_u32(&self, a: SpirvU32, b: SpirvU32, selector: u32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let mask_ff = s.get_const_u32(0xFF);

        let mut acc: Option<u32> = None;
        for out_byte in 0..4u32 {
            // PTX `prmt.b32` default mode selector nibble:
            //   bits [2:0]: byte index 0..=7 across `{b[3..0], a[3..0]}`
            //   bit  3    : if set, replicate the sign bit (bit 7) of the selected byte.
            let sel = (selector >> (out_byte * 4)) & 0xF;
            let idx = sel & 0x7;
            let sign_ext = (sel & 0x8) != 0;
            let src = if idx < 4 { a_id } else { b_id };
            let src_shift = (idx & 3) * 8;
            let extracted = if sign_ext {
                // Move selected byte's bit 7 into bit 31, arithmetic shift right by 31
                // to yield `0x0000_0000` or `0xFFFF_FFFF`, then mask to one byte.
                let aligned = if src_shift == 24 {
                    src
                } else {
                    let sh_l = s.get_const_u32(24 - src_shift);
                    let shifted = s.fresh_id();
                    s.emit_body(op::SHIFT_LEFT_LOGICAL, &[ty, shifted, src, sh_l]);
                    shifted
                };
                let c31 = s.get_const_u32(31);
                let sra = s.fresh_id();
                s.emit_body(op::SHIFT_RIGHT_ARITHMETIC, &[ty, sra, aligned, c31]);
                s.bit_and_u32(sra, mask_ff)
            } else if src_shift == 0 {
                s.bit_and_u32(src, mask_ff)
            } else {
                let sh_c = s.get_const_u32(src_shift);
                let shifted = s.fresh_id();
                s.emit_body(op::SHIFT_RIGHT_LOGICAL, &[ty, shifted, src, sh_c]);
                s.bit_and_u32(shifted, mask_ff)
            };
            let placed = if out_byte == 0 {
                extracted
            } else {
                let sh_c = s.get_const_u32(out_byte * 8);
                let shifted = s.fresh_id();
                s.emit_body(op::SHIFT_LEFT_LOGICAL, &[ty, shifted, extracted, sh_c]);
                shifted
            };
            acc = Some(match acc {
                None => placed,
                Some(prev) => s.bit_or_u32(prev, placed),
            });
        }
        let dst = acc.unwrap();
        s.define_ssa(RegClass::U32, dst, u);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_add_f32(&self, a: SpirvF32, b: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a).join(s.use_f32(b));
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::F_ADD, &[ty, dst, a_id, b_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_mul_f32(&self, a: SpirvF32, b: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a).join(s.use_f32(b));
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::F_MUL, &[ty, dst, a_id, b_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_fma_f32(&self, a: SpirvF32, b: SpirvF32, c: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a).join(s.use_f32(b)).join(s.use_f32(c));
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let c_id = s.read_f32(c);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_fma(ty, dst, a_id, b_id, c_id);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_min_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::UMIN, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_max_u32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let ty = s.ty_u32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::UMAX, a_id, b_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_min_i32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let u32_ty = s.ty_u32();
        let s32_ty = s.ty_s32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let sa = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sa, a_id]);
        let sb = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sb, b_id]);
        let sres = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[s32_ty, sres, ext, glsl::SMIN, sa, sb]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::BITCAST, &[u32_ty, dst, sres]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_max_i32(&self, a: SpirvU32, b: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(a).join(s.use_u32(b));
        let u32_ty = s.ty_u32();
        let s32_ty = s.ty_s32();
        let a_id = s.read_u32(a);
        let b_id = s.read_u32(b);
        let sa = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sa, a_id]);
        let sb = s.fresh_id();
        s.emit_body(op::BITCAST, &[s32_ty, sb, b_id]);
        let sres = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[s32_ty, sres, ext, glsl::SMAX, sa, sb]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::BITCAST, &[u32_ty, dst, sres]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_max_f32(&self, a: SpirvF32, b: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a).join(s.use_f32(b));
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let nmax = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.emit_body(op::EXT_INST, &[ty, nmax, ext, glsl::NMAX, a_id, b_id]);
        let dst = if s.exact_math {
            let bool_ty = s.ty_bool();
            let a_nan = s.fresh_id();
            s.emit_body(op::IS_NAN, &[bool_ty, a_nan, a_id]);
            let b_nan = s.fresh_id();
            s.emit_body(op::IS_NAN, &[bool_ty, b_nan, b_id]);
            let any_nan = s.fresh_id();
            s.emit_body(op::LOGICAL_OR, &[bool_ty, any_nan, a_nan, b_nan]);
            let qnan = s.get_const_f32(f32::from_bits(0x7FC0_0000));
            let res = s.fresh_id();
            s.emit_body(op::SELECT, &[ty, res, any_nan, qnan, nmax]);
            res
        } else {
            nmax
        };
        s.define_ssa(RegClass::F32, dst, u);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_exp2_f32(&self, a: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a);
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::EXP2, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_exp_f32(&self, a: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a);
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::EXP, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_log_f32(&self, a: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a);
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::LOG, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_cos_f32(&self, a: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a);
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let r_id = s.emit_cody_waite_reduce_two_pi(a_id);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::COS, r_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_sin_f32(&self, a: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a);
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let r_id = s.emit_cody_waite_reduce_two_pi(a_id);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::SIN, r_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_rsqrt_f32(&self, a: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a);
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::INVERSE_SQRT, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_sqrt_f32(&self, a: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a);
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let dst = s.fresh_id();
        let ext = s.glsl_ext_id;
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::EXT_INST, &[ty, dst, ext, glsl::SQRT, a_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_div_f32(&self, a: SpirvF32, b: SpirvF32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_f32(a).join(s.use_f32(b));
        let ty = s.ty_f32();
        let a_id = s.read_f32(a);
        let b_id = s.read_f32(b);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::F_DIV, &[ty, dst, a_id, b_id]);
        s.maybe_mark_no_contraction(dst);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_supports_signed_dp4a(&self) -> bool {
        let target = self.state.borrow().target;
        target.caps.contains(SpirvCapFlags::DOT_4X8)
            && target.caps.contains(SpirvCapFlags::SUBGROUP_SHUFFLE)
            && target.max_spirv_version >= (1, 5)
    }
}
