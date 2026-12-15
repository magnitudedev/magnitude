//! Device and threadgroup loads and stores.

use super::*;

impl MslState {
    pub(super) fn add_base_u64(&mut self, base: MslU64, byte_delta: MslU64) -> MslU64 {
        let u = self.use_u64(base).join(self.use_u64(byte_delta));
        let base_coh = self.base_coherence(base);
        let b_expr = self.base_expr(base);
        let d_expr = self.base_expr(byte_delta);
        match base {
            MslU64::Buf(ord)
            | MslU64::Ptr {
                buf_ordinal: ord, ..
            } => {
                let dst = self.fresh_ptr(ord, u, base_coh);
                if let MslU64::Ptr { id, .. } = dst {
                    self.emit_ptr(id, ord, &format!("{b_expr} + {d_expr}"));
                }
                dst
            }
            MslU64::Scalar(_) => {
                let dst = self.fresh_u64_scalar(u, base_coh);
                if let MslU64::Scalar(id) = dst {
                    self.emit_u64(id, &format!("{b_expr} + {d_expr}"));
                }
                dst
            }
        }
    }

    pub(super) fn ld_global_u8(&mut self, base: MslU64, byte_offset: MslU32) -> MslU32 {
        let u = self
            .use_u64(base)
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_load_qual(base);
        let dst = self.fresh_u32(u);
        self.emit_u32(
            dst,
            &format!("uint(*reinterpret_cast<{qual} uint8_t*>({ptr}))"),
        );
        dst
    }

    pub(super) fn st_global_u8(&mut self, base: MslU64, byte_offset: MslU32, val: MslU32) {
        let _ = self.use_u64(base);
        let _ = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, byte_offset.0),
            ValueKey::new(RegClass::U32, val.0),
        ]);
        self.mark_buf_written(base);
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_store_qual(base);
        self.emit(&format!(
            "*reinterpret_cast<{qual} uint8_t*>({ptr}) = uint8_t({val});"
        ));
    }

    pub(super) fn ld_global_u16(&mut self, base: MslU64, byte_offset: MslU32) -> MslU16 {
        let u = self
            .use_u64(base)
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_load_qual(base);
        let dst = self.fresh_u16(u);
        self.emit_u16(dst, &format!("*reinterpret_cast<{qual} ushort*>({ptr})"));
        dst
    }

    pub(super) fn ld_global_u16_zext(&mut self, base: MslU64, byte_offset: MslU32) -> MslU32 {
        let u = self
            .use_u64(base)
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_load_qual(base);
        let dst = self.fresh_u32(u);
        self.emit_u32(
            dst,
            &format!("uint(*reinterpret_cast<{qual} ushort*>({ptr}))"),
        );
        dst
    }

    pub(super) fn st_global_u16(&mut self, base: MslU64, byte_offset: MslU32, val: MslU16) {
        let _ = self.use_u64(base);
        let _ = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, byte_offset.0),
            ValueKey::new(RegClass::U16, val.0),
        ]);
        self.mark_buf_written(base);
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_store_qual(base);
        self.emit(&format!(
            "*reinterpret_cast<{qual} ushort*>({ptr}) = {val};"
        ));
    }

    pub(super) fn ld_global_u32(
        &mut self,
        base: MslU64,
        byte_offset: MslU32,
        _streaming: bool,
    ) -> MslU32 {
        let u = self
            .use_u64(base)
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_load_qual(base);
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("*reinterpret_cast<{qual} uint*>({ptr})"));
        dst
    }

    pub(super) fn st_global_u32(&mut self, base: MslU64, byte_offset: MslU32, val: MslU32) {
        let _ = self.use_u64(base);
        let _ = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, byte_offset.0),
            ValueKey::new(RegClass::U32, val.0),
        ]);
        self.mark_buf_written(base);
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_store_qual(base);
        self.emit(&format!(
            "*reinterpret_cast<{qual} uint*>({ptr}) = {val};"
        ));
    }

    pub(super) fn ld_global_f32(&mut self, base: MslU64, byte_offset: MslU32) -> MslF32 {
        let u = self
            .use_u64(base)
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_load_qual(base);
        let dst = self.fresh_f32(u);
        self.emit_f32(dst, &format!("*reinterpret_cast<{qual} float*>({ptr})"));
        dst
    }

    pub(super) fn st_global_f32(&mut self, base: MslU64, byte_offset: MslU32, val: MslF32) {
        let _ = self.use_u64(base);
        let _ = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, byte_offset.0),
            ValueKey::new(RegClass::F32, val.0),
        ]);
        self.mark_buf_written(base);
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_store_qual(base);
        self.emit(&format!(
            "*reinterpret_cast<{qual} float*>({ptr}) = {val};"
        ));
    }

    pub(super) fn shared_alloc(&mut self, name: &str, align: u32, bytes: u32) -> MslU32 {
        let base_off = self.alloc_smem_bytes(name, align, bytes);
        let dst = self.fresh_u32_entry(Uniformity::Workgroup);
        self.const_u32s.insert(dst.0, base_off);
        self.emit_prolog(&format!("const uint {dst} = {base_off}u;"));
        dst
    }

    pub(super) fn ld_shared_u16(&mut self, smem_offset: MslU32) -> Result<MslU16, String> {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let ptr = self.smem_byte_ptr_expr(smem_offset);
        let dst = self.fresh_u16(u);
        self.emit_u16(
            dst,
            &format!("*reinterpret_cast<threadgroup const ushort*>({ptr})"),
        );
        Ok(dst)
    }

    pub(super) fn st_shared_u16(&mut self, smem_offset: MslU32, val: MslU16) -> Result<(), String> {
        let _ = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_offset.0),
            ValueKey::new(RegClass::U16, val.0),
        ]);
        let ptr = self.smem_byte_ptr_expr(smem_offset);
        self.emit(&format!(
            "*reinterpret_cast<threadgroup ushort*>({ptr}) = {val};"
        ));
        Ok(())
    }

    pub(super) fn ld_shared_u32(&mut self, smem_offset: MslU32) -> MslU32 {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let ptr = self.smem_byte_ptr_expr(smem_offset);
        let dst = self.fresh_u32(u);
        self.emit_u32(
            dst,
            &format!("*reinterpret_cast<threadgroup const uint*>({ptr})"),
        );
        dst
    }

    pub(super) fn st_shared_u32(&mut self, smem_offset: MslU32, val: MslU32) {
        let _ = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_offset.0),
            ValueKey::new(RegClass::U32, val.0),
        ]);
        let ptr = self.smem_byte_ptr_expr(smem_offset);
        self.emit(&format!(
            "*reinterpret_cast<threadgroup uint*>({ptr}) = {val};"
        ));
    }

    pub(super) fn ld_shared_f32(&mut self, smem_offset: MslU32) -> MslF32 {
        let u = self
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let ptr = self.smem_byte_ptr_expr(smem_offset);
        let dst = self.fresh_f32(u);
        self.emit_f32(
            dst,
            &format!("*reinterpret_cast<threadgroup const float*>({ptr})"),
        );
        dst
    }

    pub(super) fn st_shared_f32(&mut self, smem_offset: MslU32, val: MslF32) {
        let _ = self.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_offset.0),
            ValueKey::new(RegClass::F32, val.0),
        ]);
        let ptr = self.smem_byte_ptr_expr(smem_offset);
        self.emit(&format!(
            "*reinterpret_cast<threadgroup float*>({ptr}) = {val};"
        ));
    }

    pub(super) fn ld_const_u32_table(
        &mut self,
        name: &str,
        values: &[u32],
        idx: MslU32,
    ) -> Result<MslU32, String> {
        let u = self.verifier.use_val(ValueKey::new(RegClass::U32, idx.0));
        self.const_u32_tables
            .entry(name.to_string())
            .or_insert_with(|| values.to_vec());
        let dst = self.fresh_u32(u);
        self.emit_u32(dst, &format!("{name}[{idx}]"));
        Ok(dst)
    }
}
