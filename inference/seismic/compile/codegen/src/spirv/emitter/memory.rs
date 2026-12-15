//! Physical storage buffer addressing and coherence for device loads and stores.

use super::*;

impl<'d> SpirvState<'d> {
    fn u64_key(v: SpirvU64) -> u32 {
        match v.0 {
            SpirvRef::Ssa(id) | SpirvRef::Var(id) => id,
        }
    }

    fn base_coherence(&self, base: SpirvU64) -> StorageCoherence {
        let key = Self::u64_key(base);
        let &(mut coh, ord_opt) = self.u64_coherence.get(&key).unwrap_or_else(|| {
            panic!("SPIR-V base_coherence invariant violated: unregistered SpirvU64 id={key}")
        });
        if let Some(ord) = ord_opt {
            coh = coh.merge(self.buf_coherence[ord]);
        }
        coh
    }

    pub(super) fn is_system_coherent_base(&self, base: SpirvU64) -> bool {
        self.base_coherence(base).is_system_coherent()
    }

    pub(super) fn propagate_u64_coherence(&mut self, dst_key: u32, src: SpirvU64) {
        let src_key = Self::u64_key(src);
        let &(_, src_ord) = self.u64_coherence.get(&src_key).unwrap_or_else(|| {
            panic!("SPIR-V propagate_u64_coherence invariant violated: unregistered src SpirvU64 id={src_key}")
        });
        let src_coh = self.base_coherence(src);
        match self.u64_coherence.get(&dst_key).copied() {
            None => {
                self.u64_coherence.insert(dst_key, (src_coh, src_ord));
            }
            Some((mut dst_coh, dst_ord)) => {
                dst_coh = dst_coh.merge(src_coh);
                let merged_ord = match (dst_ord, src_ord) {
                    (Some(a), Some(b)) if a == b => Some(a),
                    (None, Some(b)) => Some(b),
                    (Some(a), None) => Some(a),
                    (Some(a), Some(_)) => {
                        dst_coh = dst_coh.merge(self.buf_coherence[a]);
                        None
                    }
                    (None, None) => None,
                };
                self.u64_coherence.insert(dst_key, (dst_coh, merged_ord));
            }
        }
    }

    pub(super) fn global_load_mem_access(
        &self,
        base: SpirvU64,
        mode: seismic_schedule::AccessMode,
    ) -> u32 {
        match self.base_coherence(base) {
            StorageCoherence::Awaited => {
                MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
            StorageCoherence::HostVisible => {
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
            StorageCoherence::DeviceLocal => match mode {
                seismic_schedule::AccessMode::Streaming => {
                    MEM_ACCESS_ALIGNED | MEM_ACCESS_NONTEMPORAL | MEM_ACCESS_NON_PRIVATE_POINTER
                }
                seismic_schedule::AccessMode::Default
                | seismic_schedule::AccessMode::RetainHint => {
                    MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
                }
            },
        }
    }

    pub(super) fn global_store_mem_access(&self, base: SpirvU64) -> u32 {
        match self.base_coherence(base) {
            StorageCoherence::Awaited => {
                MEM_ACCESS_VOLATILE | MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
            StorageCoherence::HostVisible | StorageCoherence::DeviceLocal => {
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER
            }
        }
    }

    // ---- BDA PhysicalStorageBuffer addressing ----

    /// Compute a `PhysicalStorageBuffer` pointer from `(base: U64, byte_offset: U32)`.
    /// Constant `0` offset converts `base` directly without adding.
    fn ty_bda_runtime_buf(&mut self, elem_ty: u32, elem_bytes: u32) -> u32 {
        if let Some(&(_, struct_ty)) = self.coop_bda_buffers.get(&(elem_ty, elem_bytes)) {
            return struct_ty;
        }
        let rta_ty = self.fresh_id();
        let struct_ty = self.fresh_id();
        self.coop_bda_buffers
            .insert((elem_ty, elem_bytes), (rta_ty, struct_ty));
        struct_ty
    }

    /// Compute a `PhysicalStorageBuffer` element pointer via a `Block`-decorated
    /// `RuntimeArray` with explicit `ArrayStride = elem_bytes`. Required by
    /// `OpCooperativeMatrixStoreKHR` / `OpCooperativeMatrixLoadKHR` so drivers
    /// (e.g. Mesa RADV `spirv_to_nir`) step rows/columns by `stride * elem_bytes`.
    pub(super) fn bda_coop_elem_ptr(
        &mut self,
        elem_ty: u32,
        elem_bytes: u32,
        base: SpirvU64,
        byte_offset: SpirvU32,
    ) -> u32 {
        let struct_ty = self.ty_bda_runtime_buf(elem_ty, elem_bytes);
        let buf_ptr = self.bda_ptr(struct_ty, base, byte_offset);
        let ptr_elem_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, elem_ty);
        let c0 = self.get_const_u32(0);
        let elem_ptr = self.fresh_id();
        self.emit_body(op::ACCESS_CHAIN, &[ptr_elem_ty, elem_ptr, buf_ptr, c0, c0]);
        elem_ptr
    }

    pub(super) fn bda_coop_elem_ptr_u64(
        &mut self,
        elem_ty: u32,
        elem_bytes: u32,
        base: SpirvU64,
        byte_offset: SpirvU64,
    ) -> u32 {
        let struct_ty = self.ty_bda_runtime_buf(elem_ty, elem_bytes);
        let buf_ptr = self.bda_ptr_u64(struct_ty, base, byte_offset);
        let ptr_elem_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, elem_ty);
        let c0 = self.get_const_u32(0);
        let elem_ptr = self.fresh_id();
        self.emit_body(op::ACCESS_CHAIN, &[ptr_elem_ty, elem_ptr, buf_ptr, c0, c0]);
        elem_ptr
    }

    fn bda_ptr_u64(&mut self, pointee_ty: u32, base: SpirvU64, byte_offset: SpirvU64) -> u32 {
        let base_id = self.read_u64(base);
        let off_id = self.read_u64(byte_offset);
        let u64_ty = self.ty_u64();
        let sum = self.fresh_id();
        self.emit_body(op::I_ADD, &[u64_ty, sum, base_id, off_id]);
        let ptr_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, pointee_ty);
        let ptr = self.fresh_id();
        self.emit_body(op::CONVERT_U_TO_PTR, &[ptr_ty, ptr, sum]);
        ptr
    }

    pub(super) fn bda_ptr(&mut self, pointee_ty: u32, base: SpirvU64, byte_offset: SpirvU32) -> u32 {
        let base_id = self.read_u64(base);
        let off_id = self.read_u32(byte_offset);
        let addr64 = if self.const_u32_rev.get(&off_id).copied() == Some(0) {
            base_id
        } else {
            let u64_ty = self.ty_u64();
            let off64 = self.fresh_id();
            self.emit_body(op::U_CONVERT, &[u64_ty, off64, off_id]);
            let sum = self.fresh_id();
            self.emit_body(op::I_ADD, &[u64_ty, sum, base_id, off64]);
            sum
        };
        let ptr_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, pointee_ty);
        let ptr = self.fresh_id();
        self.emit_body(op::CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr64]);
        ptr
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_set_buffer_coherence(&self, buf_ordinal: usize, coherence: StorageCoherence) {
        let mut s = self.state.borrow_mut();
        assert!(
            buf_ordinal < s.buf_coherence.len(),
            "set_buffer_coherence({buf_ordinal}) out of bounds for buffer_count={}",
            s.buf_coherence.len()
        );
        let slot = &mut s.buf_coherence[buf_ordinal];
        *slot = slot.merge(coherence);
    }

    pub(super) fn lower_mark_ptr_system_coherent(&self, ptr: SpirvU64) {
        let mut s = self.state.borrow_mut();
        let key = SpirvState::u64_key(ptr);
        let ord_opt = s.u64_coherence.get(&key).copied().unwrap_or_else(|| {
            panic!("SPIR-V mark_ptr_system_coherent invariant violated: unregistered SpirvU64 id={key}")
        }).1;
        if let Some(ord) = ord_opt {
            let slot = &mut s.buf_coherence[ord];
            *slot = slot.merge(StorageCoherence::Awaited);
        }
        let entry = s.u64_coherence.get_mut(&key).unwrap();
        entry.0 = entry.0.merge(StorageCoherence::Awaited);
    }

    pub(super) fn lower_add_base_u64(&self, base: SpirvU64, byte_delta: SpirvU64) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u64(byte_delta));
        let ty = s.ty_u64();
        let b_id = s.read_u64(base);
        let d_id = s.read_u64(byte_delta);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U64, dst, u);
        s.emit_body(op::I_ADD, &[ty, dst, b_id, d_id]);
        s.propagate_u64_coherence(dst, base);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_ld_global_v4_u32(
        &self,
        window: Window16B<SpirvU64, SpirvU32>,
        streaming: bool,
    ) -> [SpirvU32; 4] {
        self.ld_global_v4_u32_with_mode(
            window,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    pub(super) fn lower_ld_global_v4_u32_with_mode(
        &self,
        window: Window16B<SpirvU64, SpirvU32>,
        mode: seismic_schedule::AccessMode,
    ) -> [SpirvU32; 4] {
        let base = window.base();
        let byte_offset = window.byte_offset();
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u32(byte_offset));
        let v4_ty = s.ty_v4u32();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(v4_ty, base, byte_offset);
        let vec_val = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, mode);
        s.emit_body(op::LOAD, &[v4_ty, vec_val, ptr, mem_access, 16]);
        let mut out = [SpirvU32(SpirvRef::Ssa(0)); 4];
        for (i, slot) in out.iter_mut().enumerate() {
            let lane = s.fresh_id();
            s.define_ssa(RegClass::U32, lane, u);
            s.emit_body(op::COMPOSITE_EXTRACT, &[u32_ty, lane, vec_val, i as u32]);
            *slot = SpirvU32(SpirvRef::Ssa(lane));
        }
        out
    }

    pub(super) fn lower_ld_global_v2_u32_with_mode(
        &self,
        base: SpirvU64,
        byte_offset: SpirvU32,
        mode: seismic_schedule::AccessMode,
    ) -> [SpirvU32; 2] {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u32(byte_offset));
        let v2_ty = s.ty_v2u32();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(v2_ty, base, byte_offset);
        let vec_val = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, mode);
        s.emit_body(op::LOAD, &[v2_ty, vec_val, ptr, mem_access, 8]);
        let mut out = [SpirvU32(SpirvRef::Ssa(0)); 2];
        for (i, slot) in out.iter_mut().enumerate() {
            let lane = s.fresh_id();
            s.define_ssa(RegClass::U32, lane, u);
            s.emit_body(op::COMPOSITE_EXTRACT, &[u32_ty, lane, vec_val, i as u32]);
            *slot = SpirvU32(SpirvRef::Ssa(lane));
        }
        out
    }

    pub(super) fn lower_ld_global_u8(&self, base: SpirvU64, byte_offset: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u32(byte_offset));
        let u8_ty = s.ty_u8();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u8_ty, base, byte_offset);
        let b = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, seismic_schedule::AccessMode::Default);
        s.emit_body(op::LOAD, &[u8_ty, b, ptr, mem_access, 1]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::U_CONVERT, &[u32_ty, dst, b]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_st_global_u8(&self, base: SpirvU64, byte_offset: SpirvU32, val: SpirvU32) {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let _ = s.use_u32(val);
        let u8_ty = s.ty_u8();
        let ptr = s.bda_ptr(u8_ty, base, byte_offset);
        let v = s.read_u32(val);
        let b = s.fresh_id();
        s.emit_body(op::U_CONVERT, &[u8_ty, b, v]);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, b, mem_access, 1]);
    }

    pub(super) fn lower_ld_global_u16(&self, base: SpirvU64, byte_offset: SpirvU32) -> SpirvU16 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u32(byte_offset));
        let u16_ty = s.ty_u16();
        let ptr = s.bda_ptr(u16_ty, base, byte_offset);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U16, dst, u);
        let mem_access = s.global_load_mem_access(base, seismic_schedule::AccessMode::Default);
        s.emit_body(op::LOAD, &[u16_ty, dst, ptr, mem_access, 2]);
        SpirvU16(dst)
    }

    pub(super) fn lower_ld_global_u16_zext(&self, base: SpirvU64, byte_offset: SpirvU32) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u32(byte_offset));
        let u16_ty = s.ty_u16();
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u16_ty, base, byte_offset);
        let v16 = s.fresh_id();
        let mem_access = s.global_load_mem_access(base, seismic_schedule::AccessMode::Default);
        s.emit_body(op::LOAD, &[u16_ty, v16, ptr, mem_access, 2]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::U_CONVERT, &[u32_ty, dst, v16]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_st_global_u16(&self, base: SpirvU64, byte_offset: SpirvU32, val: SpirvU16) {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let _ = s.use_u16(val);
        let u16_ty = s.ty_u16();
        let ptr = s.bda_ptr(u16_ty, base, byte_offset);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, val.0, mem_access, 2]);
    }

    pub(super) fn lower_ld_global_u32(&self, base: SpirvU64, byte_offset: SpirvU32, streaming: bool) -> SpirvU32 {
        self.ld_global_u32_with_mode(
            base,
            byte_offset,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    pub(super) fn lower_ld_global_u32_with_mode(
        &self,
        base: SpirvU64,
        byte_offset: SpirvU32,
        mode: seismic_schedule::AccessMode,
    ) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u32(byte_offset));
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u32_ty, base, byte_offset);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        let mem_access = s.global_load_mem_access(base, mode);
        s.emit_body(op::LOAD, &[u32_ty, dst, ptr, mem_access, 4]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_st_global_u32(&self, base: SpirvU64, byte_offset: SpirvU32, val: SpirvU32) {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let _ = s.use_u32(val);
        let u32_ty = s.ty_u32();
        let ptr = s.bda_ptr(u32_ty, base, byte_offset);
        let val_id = s.read_u32(val);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, val_id, mem_access, 4]);
    }

    pub(super) fn lower_ld_global_f32(&self, base: SpirvU64, byte_offset: SpirvU32) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let u = s.use_u64(base).join(s.use_u32(byte_offset));
        let f32_ty = s.ty_f32();
        let ptr = s.bda_ptr(f32_ty, base, byte_offset);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, u);
        let mem_access = s.global_load_mem_access(base, seismic_schedule::AccessMode::Default);
        s.emit_body(op::LOAD, &[f32_ty, dst, ptr, mem_access, 4]);
        SpirvF32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_st_global_f32(&self, base: SpirvU64, byte_offset: SpirvU32, val: SpirvF32) {
        let mut s = self.state.borrow_mut();
        let _ = s.use_u64(base);
        let _ = s.use_u32(byte_offset);
        let _ = s.use_f32(val);
        let f32_ty = s.ty_f32();
        let ptr = s.bda_ptr(f32_ty, base, byte_offset);
        let val_id = s.read_f32(val);
        let mem_access = s.global_store_mem_access(base);
        s.emit_body(op::STORE, &[ptr, val_id, mem_access, 4]);
    }

    pub(super) fn lower_ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: SpirvU32,
    ) -> Result<SpirvU32, String> {
        let mut s = self.state.borrow_mut();
        let u = s.use_u32(idx);
        let u32_ty = s.ty_u32();
        let (arr_ty, init_id) = if let Some(&(arr_ty, _, init_id, _)) = s.const_u32_tables.get(name)
        {
            (arr_ty, init_id)
        } else {
            let len_c = s.get_const_u32(values.len() as u32);
            let elem_ids: Vec<u32> = values.iter().map(|&v| s.get_const_u32(v)).collect();
            let arr_ty = s.fresh_id();
            let init_id = s.fresh_id();
            s.const_u32_tables
                .insert(name.to_string(), (arr_ty, len_c, init_id, elem_ids));
            (arr_ty, init_id)
        };
        let var_id = if let Some(&vid) = s.fn_scope.const_table_vars.get(name) {
            vid
        } else {
            let ptr_arr_ty = s.ty_ptr(sc::FUNCTION, arr_ty);
            let vid = s.fresh_id();
            let mut fv = Vec::new();
            push_inst(&mut fv, op::VARIABLE, &[ptr_arr_ty, vid, sc::FUNCTION, init_id]);
            s.fn_scope.func_vars.push(fv);
            s.fn_scope.const_table_vars.insert(name.to_string(), vid);
            vid
        };
        let idx_id = s.read_u32(idx);
        let ptr_elem_ty = s.ty_ptr(sc::FUNCTION, u32_ty);
        let ptr = s.fresh_id();
        s.emit_body(op::ACCESS_CHAIN, &[ptr_elem_ty, ptr, var_id, idx_id]);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, u);
        s.emit_body(op::LOAD, &[u32_ty, dst, ptr]);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }
}
