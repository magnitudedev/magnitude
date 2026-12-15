//! Intern SPIR-V scalar, vector, pointer and cooperative matrix types and constants.

use super::*;

impl<'d> SpirvState<'d> {
    pub(super) fn reg_class_for_ty(&self, ty_id: u32) -> Option<RegClass> {
        if Some(ty_id) == self.t_u32 {
            Some(RegClass::U32)
        } else if Some(ty_id) == self.t_s32 {
            Some(RegClass::S32)
        } else if Some(ty_id) == self.t_u64 {
            Some(RegClass::U64)
        } else if Some(ty_id) == self.t_f32 {
            Some(RegClass::F32)
        } else if Some(ty_id) == self.t_bool {
            Some(RegClass::Pred)
        } else if Some(ty_id) == self.t_u16 {
            Some(RegClass::U16)
        } else if Some(ty_id) == self.t_v2f16 {
            Some(RegClass::F16x2)
        } else {
            None
        }
    }

    // ---- Type accessors ----

    pub(super) fn ty_void(&mut self) -> u32 {
        if let Some(id) = self.t_void {
            return id;
        }
        let id = self.fresh_id();
        self.t_void = Some(id);
        id
    }

    pub(super) fn ty_bool(&mut self) -> u32 {
        if let Some(id) = self.t_bool {
            return id;
        }
        let id = self.fresh_id();
        self.t_bool = Some(id);
        id
    }

    pub(super) fn ty_u8(&mut self) -> u32 {
        let _ = self.require_cap(SpirvCapFlags::INT8, cap::INT8, (1, 5), "ty_u8");
        if let Some(id) = self.t_u8 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u8 = Some(id);
        id
    }

    pub(super) fn ty_u16(&mut self) -> u32 {
        let _ = self.require_cap(SpirvCapFlags::INT16, cap::INT16, (1, 5), "ty_u16");
        if let Some(id) = self.t_u16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u16 = Some(id);
        id
    }

    pub(super) fn ty_u32(&mut self) -> u32 {
        if let Some(id) = self.t_u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u32 = Some(id);
        id
    }

    pub(super) fn ty_s32(&mut self) -> u32 {
        if let Some(id) = self.t_s32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_s32 = Some(id);
        id
    }

    pub(super) fn ty_u64(&mut self) -> u32 {
        self.capabilities.insert(cap::INT64);
        if let Some(id) = self.t_u64 {
            return id;
        }
        let id = self.fresh_id();
        self.t_u64 = Some(id);
        id
    }

    pub(super) fn ty_f16(&mut self) -> u32 {
        let _ = self.require_cap(SpirvCapFlags::FLOAT16, cap::FLOAT16, (1, 5), "ty_f16");
        if let Some(id) = self.t_f16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_f16 = Some(id);
        id
    }

    pub(super) fn ty_bf16(&mut self) -> u32 {
        let _ = self.require_cap(
            SpirvCapFlags::BF16_KHR,
            cap::BFLOAT16_TYPE_KHR,
            (1, 5),
            "ty_bf16",
        );
        self.extensions.insert("SPV_KHR_bfloat16");
        if let Some(id) = self.t_bf16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_bf16 = Some(id);
        id
    }

    pub(super) fn ty_fp8_e4m3(&mut self) -> u32 {
        let _ = self.require_cap(
            SpirvCapFlags::FLOAT8_EXT,
            cap::FLOAT8_EXT,
            (1, 5),
            "ty_fp8_e4m3",
        );
        self.extensions.insert("SPV_EXT_float8");
        if let Some(id) = self.t_fp8_e4m3 {
            return id;
        }
        let id = self.fresh_id();
        self.t_fp8_e4m3 = Some(id);
        id
    }

    pub(super) fn ty_f32(&mut self) -> u32 {
        if let Some(id) = self.t_f32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_f32 = Some(id);
        id
    }

    pub(super) fn ty_v2f16(&mut self) -> u32 {
        let _ = self.ty_f16();
        if let Some(id) = self.t_v2f16 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v2f16 = Some(id);
        id
    }

    pub(super) fn ty_v2f32(&mut self) -> u32 {
        let _ = self.ty_f32();
        if let Some(id) = self.t_v2f32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v2f32 = Some(id);
        id
    }

    pub(super) fn ty_v3u32(&mut self) -> u32 {
        let _ = self.ty_u32();
        if let Some(id) = self.t_v3u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v3u32 = Some(id);
        id
    }

    pub(super) fn ty_v2u32(&mut self) -> u32 {
        let _ = self.ty_u32();
        if let Some(id) = self.t_v2u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v2u32 = Some(id);
        id
    }

    pub(super) fn ty_v4u32(&mut self) -> u32 {
        let _ = self.ty_u32();
        if let Some(id) = self.t_v4u32 {
            return id;
        }
        let id = self.fresh_id();
        self.t_v4u32 = Some(id);
        id
    }

    pub(super) fn ty_ptr(&mut self, storage_class: u32, pointee: u32) -> u32 {
        if let Some(&id) = self.ptr_types.get(&(storage_class, pointee)) {
            return id;
        }
        let id = self.fresh_id();
        self.ptr_types.insert((storage_class, pointee), id);
        id
    }

    pub(super) fn ty_coop_mat(&mut self, elem: MatrixElem, rows: u32, cols: u32, use_kind: u32) -> u32 {
        let _ = self.require_cap(
            SpirvCapFlags::COOP_MAT_KHR,
            cap::COOPERATIVE_MATRIX_KHR,
            (1, 5),
            "ty_coop_mat",
        );
        self.extensions.insert("SPV_KHR_cooperative_matrix");
        self.reads_subgroups = true;
        let elem_ty = match elem {
            MatrixElem::BF16 => {
                self.capabilities.insert(cap::BFLOAT16_COOPERATIVE_MATRIX_KHR);
                self.elem_type_id(elem)
            }
            MatrixElem::MxFp8 | MatrixElem::F8E4M3 => {
                self.capabilities.insert(cap::FLOAT8_COOPERATIVE_MATRIX_EXT);
                self.elem_type_id(elem)
            }
            _ => self.elem_type_id(elem),
        };
        let _ = self.get_const_u32(scope::SUBGROUP);
        let _ = self.get_const_u32(rows);
        let _ = self.get_const_u32(cols);
        let _ = self.get_const_u32(use_kind);

        let key = CoopMatKey {
            elem_ty,
            rows,
            cols,
            use_kind,
        };
        if let Some(&id) = self.coop_mat_types.get(&key) {
            return id;
        }
        let id = self.fresh_id();
        self.coop_mat_types.insert(key, id);
        id
    }

    pub(super) fn get_const_null(&mut self, ty_id: u32) -> u32 {
        if let Some(&id) = self.const_nulls.get(&ty_id) {
            return id;
        }
        let id = self.fresh_id();
        self.const_nulls.insert(ty_id, id);
        id
    }

    // ---- Constant accessors ----

    pub(super) fn get_const_u32(&mut self, v: u32) -> u32 {
        let _ = self.ty_u32();
        let id = if let Some(&id) = self.const_u32.get(&v) {
            id
        } else {
            let id = self.fresh_id();
            self.const_u32.insert(v, id);
            self.const_u32_rev.insert(id, v);
            id
        };
        self.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::U32, id), Uniformity::Workgroup);
        id
    }

    pub(super) fn get_const_s32(&mut self, v: i32) -> u32 {
        let _ = self.ty_s32();
        let id = if let Some(&id) = self.const_s32.get(&v) {
            id
        } else {
            let id = self.fresh_id();
            self.const_s32.insert(v, id);
            id
        };
        self.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::S32, id), Uniformity::Workgroup);
        id
    }

    pub(super) fn get_const_u64(&mut self, v: u64) -> u32 {
        let _ = self.ty_u64();
        let id = if let Some(&id) = self.const_u64.get(&v) {
            id
        } else {
            let id = self.fresh_id();
            self.const_u64.insert(v, id);
            self.register_u64(id, StorageCoherence::DeviceLocal, None);
            id
        };
        self.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::U64, id), Uniformity::Workgroup);
        id
    }

    pub(super) fn get_const_f32(&mut self, v: f32) -> u32 {
        let _ = self.ty_f32();
        let bits = v.to_bits();
        let id = if let Some(&id) = self.const_f32.get(&bits) {
            id
        } else {
            let id = self.fresh_id();
            self.const_f32.insert(bits, id);
            id
        };
        self.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::F32, id), Uniformity::Workgroup);
        id
    }

    pub(super) fn get_const_bool(&mut self, v: bool) -> u32 {
        let _ = self.ty_bool();
        let idx = usize::from(v);
        let id = if let Some(id) = self.const_bool[idx] {
            id
        } else {
            let id = self.fresh_id();
            self.const_bool[idx] = Some(id);
            id
        };
        self.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::Pred, id), Uniformity::Workgroup);
        id
    }
}
