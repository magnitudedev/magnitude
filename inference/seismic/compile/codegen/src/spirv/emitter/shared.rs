//! Workgroup memory layout, typed pointers, loads and stores.

use super::*;

impl<'d> SpirvState<'d> {
    // ---- Workgroup Shared Memory ----

    pub(super) fn use_explicit_layout_smem(&self) -> bool {
        self.target
            .caps
            .contains(SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT)
    }

    fn ensure_smem_var(&mut self) -> u32 {
        if let Some(id) = self.smem_var_id {
            return id;
        }
        if self.use_explicit_layout_smem() {
            let _ = self.require_cap(
                SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT,
                cap::WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR,
                (1, 5),
                "workgroup_smem",
            );
            self.extensions
                .insert("SPV_KHR_workgroup_memory_explicit_layout");
        }
        let id = self.fresh_id();
        self.smem_var_id = Some(id);
        id
    }

    fn ensure_smem_u16_var(&mut self, op_name: &'static str) -> Result<u32, String> {
        self.require_cap(SpirvCapFlags::INT16, cap::INT16, (1, 5), op_name)?;
        if let Some(id) = self.smem_u16_var_id {
            return Ok(id);
        }
        if self.use_explicit_layout_smem() {
            self.require_cap(
                SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT,
                cap::WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR,
                (1, 5),
                op_name,
            )?;
            self.capabilities
                .insert(cap::WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR);
            self.extensions
                .insert("SPV_KHR_workgroup_memory_explicit_layout");
        }
        let id = self.fresh_id();
        self.smem_u16_var_id = Some(id);
        Ok(id)
    }

    pub(super) fn smem_word_ptr(&mut self, byte_offset_ssa: u32) -> u32 {
        let smem_var = self.ensure_smem_var();
        let u32_ty = self.ty_u32();
        let c2 = self.get_const_u32(2);
        let word_idx = self.fresh_id();
        self.emit_body(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, word_idx, byte_offset_ssa, c2]);
        let ptr_wg_u32 = self.ty_ptr(sc::WORKGROUP, u32_ty);
        let ptr = self.fresh_id();
        if self.use_explicit_layout_smem() {
            let c0 = self.get_const_u32(0);
            self.emit_body(
                op::ACCESS_CHAIN,
                &[ptr_wg_u32, ptr, smem_var, c0, word_idx],
            );
        } else {
            self.emit_body(op::ACCESS_CHAIN, &[ptr_wg_u32, ptr, smem_var, word_idx]);
        }
        ptr
    }

    /// Emit the 4-byte-aligned Workgroup SMEM paired 32-bit `OpStore` derived
    /// exclusively from a verified [`WholeWordPairProof`].
    ///
    /// For [`PairIndexDomain::PredicatedDynamic`], predicates both the address
    /// calculation and `OpStore` on `index < max_words` so out-of-bounds
    /// invocations never touch memory.

    pub(super) fn smem_u16_ptr(&mut self, byte_offset_ssa: u32, op_name: &'static str) -> Result<u32, String> {
        if let Some(&byte_off) = self.const_u32_rev.get(&byte_offset_ssa) {
            if byte_off % 2 != 0 {
                return Err(format!(
                    "SPIR-V {op_name}: byte offset {byte_off} is not 2-byte aligned"
                ));
            }
        }
        let smem_u16_var = self.ensure_smem_u16_var(op_name)?;
        let u32_ty = self.ty_u32();
        let u16_ty = self.ty_u16();
        let c1 = self.get_const_u32(1);
        let half_idx = self.fresh_id();
        self.emit_body(
            op::SHIFT_RIGHT_LOGICAL,
            &[u32_ty, half_idx, byte_offset_ssa, c1],
        );
        let ptr_wg_u16 = self.ty_ptr(sc::WORKGROUP, u16_ty);
        let ptr = self.fresh_id();
        if self.use_explicit_layout_smem() {
            let c0 = self.get_const_u32(0);
            self.emit_body(
                op::ACCESS_CHAIN,
                &[ptr_wg_u16, ptr, smem_u16_var, c0, half_idx],
            );
        } else {
            self.emit_body(op::ACCESS_CHAIN, &[ptr_wg_u16, ptr, smem_u16_var, half_idx]);
        }
        Ok(ptr)
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_shared_alloc(&self, _name: &str, align: u32, bytes: u32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        s.smem_allocated = true;
        let base = align_up(s.smem_cursor_bytes, align.max(4));
        s.smem_cursor_bytes = base + align_up(bytes.max(4), 4);
        let c = s.get_const_u32(base);
        SpirvU32(SpirvRef::Ssa(c))
    }

    pub(super) fn lower_ld_shared_u16(&self, smem_offset: SpirvU32) -> Result<SpirvU16, String> {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(smem_offset);
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_u16_ptr(off, "ld_shared_u16")?;
        let u16_ty = s.ty_u16();
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U16, dst, u);
        s.emit_body(
            op::LOAD,
            &[u16_ty, dst, ptr, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        Ok(SpirvU16(dst))
    }

    pub(super) fn lower_st_shared_u16(&self, smem_offset: SpirvU32, val: SpirvU16) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u32(smem_offset);
        let _ = s.use_u16(val);
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_u16_ptr(off, "st_shared_u16")?;
        s.emit_body(op::STORE, &[ptr, val.0, MEM_ACCESS_NON_PRIVATE_POINTER]);
        Ok(())
    }

    pub(super) fn lower_ld_shared_u32(&self, smem_offset: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(smem_offset);
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(
            op::LOAD,
            &[u32_ty, dst, ptr, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_st_shared_u32(&self, smem_offset: SpirvU32, val: SpirvU32) {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u32(smem_offset);
        let _ = s.use_u32(val);
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let val_id = s.read_u32(val);
        s.emit_body(op::STORE, &[ptr, val_id, MEM_ACCESS_NON_PRIVATE_POINTER]);
    }

    pub(super) fn lower_ld_shared_f32(&self, smem_offset: SpirvU32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(smem_offset);
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let f32_ty = s.ty_f32();
        let raw = s.fresh_id();
        s.emit_body(
            op::LOAD,
            &[u32_ty, raw, ptr, MEM_ACCESS_NON_PRIVATE_POINTER],
        );
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        s.emit_body(op::BITCAST, &[f32_ty, dst, raw]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_st_shared_f32(&self, smem_offset: SpirvU32, val: SpirvF32) {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u32(smem_offset);
        let _ = s.use_f32(val);
        let off = s.read_u32(smem_offset);
        let ptr = s.smem_word_ptr(off);
        let u32_ty = s.ty_u32();
        let val_id = s.read_f32(val);
        let raw = s.fresh_id();
        s.emit_body(op::BITCAST, &[u32_ty, raw, val_id]);
        s.emit_body(op::STORE, &[ptr, raw, MEM_ACCESS_NON_PRIVATE_POINTER]);
    }
}
