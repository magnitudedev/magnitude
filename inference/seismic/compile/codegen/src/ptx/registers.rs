use super::*;

/// Sealed PTX register handles (`.0` is private; formatted strictly via `Display`
/// so `%r` vs `%rs` register-class clobbering is a Rust compile error).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxU16(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxU32(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxS32(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxU64(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxF32(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxF16x2(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxBF16x2(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PtxPred(pub(super) u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct PtxB8(u32);

impl fmt::Display for PtxU16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rh{}", self.0)
    }
}
impl fmt::Display for PtxU32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%r{}", self.0)
    }
}
impl fmt::Display for PtxS32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rs{}", self.0)
    }
}
impl fmt::Display for PtxU64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rd{}", self.0)
    }
}
impl fmt::Display for PtxF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%f{}", self.0)
    }
}
impl fmt::Display for PtxF16x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%h2_{}", self.0)
    }
}
impl fmt::Display for PtxBF16x2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%bf2_{}", self.0)
    }
}
impl fmt::Display for PtxPred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%p{}", self.0)
    }
}
impl fmt::Display for PtxB8 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%rb{}", self.0)
    }
}

impl<'d> PtxState<'d> {
    // Matrix instructions update their accumulator in place. Its zero is a
    // dynamic definition at each product boundary, including loop re-entry.
    // The scalar constant path may hoist immutable values to the kernel entry.
    pub(super) fn zero_acc_f32(&mut self) -> PtxF32 {
        let r = self.fresh_f32_mut(Uniformity::Thread);
        self.emit(&format!("mov.f32 {r}, 0f00000000;"));
        r
    }

    pub(super) fn zero_acc_s32(&mut self) -> PtxS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        self.verifier
            .define_mutable(ValueKey::new(RegClass::S32, id), Uniformity::Thread);
        let r = PtxS32(id);
        self.emit(&format!("mov.s32 {r}, 0;"));
        r
    }

    pub(super) fn zero_acc_f16x2(&mut self) -> PtxF16x2 {
        let r = self.fresh_f16x2_mut(Uniformity::Thread);
        self.emit(&format!("mov.b32 {r}, 0;"));
        r
    }

    pub(super) fn fresh_u16(&mut self, uniformity: Uniformity) -> PtxU16 {
        let id = self.u16_cnt;
        self.u16_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U16, id), uniformity);
        PtxU16(id)
    }

    pub(super) fn fresh_u32(&mut self, uniformity: Uniformity) -> PtxU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::U32, id), uniformity);
        PtxU32(id)
    }

    pub(super) fn fresh_u32_entry(&mut self, uniformity: Uniformity) -> PtxU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::U32, id), uniformity);
        PtxU32(id)
    }

    pub(super) fn fresh_u32_mut(&mut self, init_uniformity: Uniformity) -> PtxU32 {
        let id = self.u32_cnt;
        self.u32_cnt += 1;
        self.verifier
            .define_mutable(ValueKey::new(RegClass::U32, id), init_uniformity);
        PtxU32(id)
    }

    pub(super) fn fresh_s32(&mut self, uniformity: Uniformity) -> PtxS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::S32, id), uniformity);
        PtxS32(id)
    }

    pub(super) fn fresh_s32_entry(&mut self, uniformity: Uniformity) -> PtxS32 {
        let id = self.s32_cnt;
        self.s32_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::S32, id), uniformity);
        PtxS32(id)
    }

    fn alloc_u64_slot(&mut self, coherence: StorageCoherence, buf_ordinal: Option<usize>) -> PtxU64 {
        let id = self.u64_cnt;
        self.u64_cnt += 1;
        debug_assert_eq!(self.u64_coherence.len(), id as usize);
        debug_assert_eq!(self.u64_buf_ordinal.len(), id as usize);
        self.u64_coherence.push(coherence);
        self.u64_buf_ordinal.push(buf_ordinal);
        PtxU64(id)
    }

    pub(super) fn fresh_u64(
        &mut self,
        uniformity: Uniformity,
        coherence: StorageCoherence,
    ) -> PtxU64 {
        let r = self.alloc_u64_slot(coherence, None);
        self.verifier
            .define(ValueKey::new(RegClass::U64, r.0), uniformity);
        r
    }

    pub(super) fn fresh_u64_entry(
        &mut self,
        uniformity: Uniformity,
        coherence: StorageCoherence,
    ) -> PtxU64 {
        let r = self.alloc_u64_slot(coherence, None);
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, r.0), uniformity);
        r
    }

    pub(super) fn fresh_u64_buf(&mut self, ordinal: usize) -> PtxU64 {
        let coh = self.buf_coherence_of(ordinal);
        let r = self.alloc_u64_slot(coh, Some(ordinal));
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::U64, r.0), Uniformity::Workgroup);
        r
    }

    pub(super) fn fresh_u64_derived(&mut self, uniformity: Uniformity, src: PtxU64) -> PtxU64 {
        let coh = self.base_coherence(src);
        let ord = self.u64_buf_ordinal[src.0 as usize];
        let r = self.alloc_u64_slot(coh, ord);
        self.verifier
            .define(ValueKey::new(RegClass::U64, r.0), uniformity);
        r
    }

    pub(super) fn fresh_u64_mut(&mut self, init_uniformity: Uniformity, src: PtxU64) -> PtxU64 {
        let coh = self.base_coherence(src);
        let ord = self.u64_buf_ordinal[src.0 as usize];
        let r = self.alloc_u64_slot(coh, ord);
        self.verifier
            .define_mutable(ValueKey::new(RegClass::U64, r.0), init_uniformity);
        r
    }

    pub(super) fn fresh_f32(&mut self, uniformity: Uniformity) -> PtxF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F32, id), uniformity);
        PtxF32(id)
    }

    pub(super) fn fresh_f32_entry(&mut self, uniformity: Uniformity) -> PtxF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::F32, id), uniformity);
        PtxF32(id)
    }

    pub(super) fn fresh_f32_mut(&mut self, init_uniformity: Uniformity) -> PtxF32 {
        let id = self.f32_cnt;
        self.f32_cnt += 1;
        self.verifier
            .define_mutable(ValueKey::new(RegClass::F32, id), init_uniformity);
        PtxF32(id)
    }

    pub(super) fn fresh_f16x2(&mut self, uniformity: Uniformity) -> PtxF16x2 {
        let id = self.f16x2_cnt;
        self.f16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::F16x2, id), uniformity);
        PtxF16x2(id)
    }

    pub(super) fn fresh_f16x2_mut(&mut self, init_uniformity: Uniformity) -> PtxF16x2 {
        let id = self.f16x2_cnt;
        self.f16x2_cnt += 1;
        self.verifier
            .define_mutable(ValueKey::new(RegClass::F16x2, id), init_uniformity);
        PtxF16x2(id)
    }

    pub(super) fn fresh_bf16x2(&mut self, uniformity: Uniformity) -> PtxBF16x2 {
        let id = self.bf16x2_cnt;
        self.bf16x2_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::BF16x2, id), uniformity);
        PtxBF16x2(id)
    }

    pub(super) fn fresh_pred(&mut self, uniformity: Uniformity) -> PtxPred {
        let id = self.pred_cnt;
        self.pred_cnt += 1;
        self.verifier
            .define(ValueKey::new(RegClass::Pred, id), uniformity);
        PtxPred(id)
    }

    pub(super) fn fresh_pred_entry(&mut self, uniformity: Uniformity) -> PtxPred {
        let id = self.pred_cnt;
        self.pred_cnt += 1;
        self.verifier
            .define_at_entry(ValueKey::new(RegClass::Pred, id), uniformity);
        PtxPred(id)
    }

    pub(super) fn fresh_b8(&mut self) -> PtxB8 {
        let id = self.b8_cnt;
        self.b8_cnt += 1;
        PtxB8(id)
    }
}

impl PtxEmitter<'_> {
    pub(super) fn emit_const_u32(&self, v: u32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let dst = if s.indent > 1 {
            let dst = s.fresh_u32_entry(Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, 0x{v:08X};"));
            dst
        } else {
            let dst = s.fresh_u32(Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, 0x{v:08X};"));
            dst
        };
        s.const_u32s.insert(dst.0, v);
        dst
    }

    pub(super) fn emit_const_s32(&self, v: i32) -> PtxS32 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let dst = s.fresh_s32_entry(Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.s32 {dst}, {v};"));
            dst
        } else {
            let dst = s.fresh_s32(Uniformity::Workgroup);
            s.emit(&format!("mov.s32 {dst}, {v};"));
            dst
        }
    }

    pub(super) fn emit_const_u64(&self, v: u64) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let dst = s.fresh_u64_entry(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
            s.emit_prolog(&format!("mov.u64 {dst}, 0x{v:016X};"));
            dst
        } else {
            let dst = s.fresh_u64(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
            s.emit(&format!("mov.u64 {dst}, 0x{v:016X};"));
            dst
        }
    }

    pub(super) fn emit_const_f32(&self, v: f32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let dst = s.fresh_f32_entry(Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.f32 {dst}, 0f{:08X};", v.to_bits()));
            dst
        } else {
            let dst = s.fresh_f32(Uniformity::Workgroup);
            s.emit(&format!("mov.f32 {dst}, 0f{:08X};", v.to_bits()));
            dst
        }
    }

    pub(super) fn emit_const_pred(&self, v: bool) -> PtxPred {
        let mut s = self.state.borrow_mut();
        let imm = u8::from(v);
        if s.indent > 1 {
            let dst = s.fresh_pred_entry(Uniformity::Workgroup);
            s.emit_prolog(&format!("setp.ne.u32 {dst}, {imm}, 0;"));
            dst
        } else {
            let dst = s.fresh_pred(Uniformity::Workgroup);
            s.emit(&format!("setp.ne.u32 {dst}, {imm}, 0;"));
            dst
        }
    }

    // ---- Mutable Loop-Carried Cells ----

    pub(super) fn emit_alloc_f32(&self, init: PtxF32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, init.0));
        let dst = s.fresh_f32_mut(u);
        s.emit(&format!("mov.f32 {dst}, {init};"));
        dst
    }

    pub(super) fn emit_assign_f32(&self, dst: PtxF32, val: PtxF32) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::F32, dst.0), u);
        s.emit(&format!("mov.f32 {dst}, {val};"));
    }

    pub(super) fn emit_alloc_f16x2(&self, init: PtxF16x2) -> PtxF16x2 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, init.0));
        let dst = s.fresh_f16x2_mut(u);
        s.emit(&format!("mov.b32 {dst}, {init};"));
        dst
    }

    pub(super) fn emit_assign_f16x2(&self, dst: PtxF16x2, val: PtxF16x2) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::F16x2, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::F16x2, dst.0), u);
        s.emit(&format!("mov.b32 {dst}, {val};"));
    }

    pub(super) fn emit_alloc_u32(&self, init: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, init.0));
        let dst = s.fresh_u32_mut(u);
        // Mutable cell: intentionally NOT recorded in const_u32s.
        s.emit(&format!("mov.u32 {dst}, {init};"));
        dst
    }

    pub(super) fn emit_assign_u32(&self, dst: PtxU32, val: PtxU32) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::U32, dst.0), u);
        s.const_u32s.remove(&dst.0);
        s.emit(&format!("mov.u32 {dst}, {val};"));
    }

    pub(super) fn emit_alloc_u64(&self, init: PtxU64) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, init.0));
        let dst = s.fresh_u64_mut(u, init);
        s.emit(&format!("mov.u64 {dst}, {init};"));
        dst
    }

    pub(super) fn emit_assign_u64(&self, dst: PtxU64, val: PtxU64) {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U64, val.0));
        s.verifier
            .assign_mutable(ValueKey::new(RegClass::U64, dst.0), u);
        s.propagate_u64_coherence(dst.0, val);
        s.emit(&format!("mov.u64 {dst}, {val};"));
    }
}
