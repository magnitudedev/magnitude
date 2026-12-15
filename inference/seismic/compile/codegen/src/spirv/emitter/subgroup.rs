//! Invocation and workgroup coordinates, subgroup geometry and masked shuffles.

use super::*;

impl<'d> SpirvState<'d> {
    fn load_builtin_u32(&mut self, is_workgroup_id: bool, comp: u32) -> SpirvU32 {
        let _ = self.ty_v3u32();
        let var_id = if is_workgroup_id {
            if let Some(id) = self.wgid_var_id {
                id
            } else {
                let id = self.fresh_id();
                self.wgid_var_id = Some(id);
                id
            }
        } else if let Some(id) = self.lid_var_id {
            id
        } else {
            let id = self.fresh_id();
            self.lid_var_id = Some(id);
            id
        };
        let u32_ty = self.ty_u32();
        let ptr_u32 = self.ty_ptr(sc::INPUT, u32_ty);
        let idx_c = self.get_const_u32(comp);
        let ptr = self.fresh_id();
        self.emit_body(op::ACCESS_CHAIN, &[ptr_u32, ptr, var_id, idx_c]);
        let dst = self.fresh_id();
        let uniformity = if is_workgroup_id {
            Uniformity::Workgroup
        } else {
            Uniformity::Thread
        };
        self.define_ssa(RegClass::U32, dst, uniformity);
        if !is_workgroup_id && comp == 0 {
            self.fn_scope
                .verifier
                .mark_tid_aligned(ValueKey::new(RegClass::U32, dst), true);
        }
        self.emit_body(op::LOAD, &[u32_ty, dst, ptr]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn load_subgroup_builtin_u32(&mut self, is_subgroup_id: bool) -> SpirvU32 {
        self.capabilities.insert(cap::GROUP_NON_UNIFORM);
        self.reads_subgroups = true;
        let u32_ty = self.ty_u32();
        let _ = self.ty_ptr(sc::INPUT, u32_ty);
        let var_id = if is_subgroup_id {
            if let Some(id) = self.sgid_var_id {
                id
            } else {
                let id = self.fresh_id();
                self.sgid_var_id = Some(id);
                id
            }
        } else if let Some(id) = self.sglid_var_id {
            id
        } else {
            let id = self.fresh_id();
            self.sglid_var_id = Some(id);
            id
        };
        let dst = self.fresh_id();
        let uniformity = if is_subgroup_id {
            Uniformity::Subgroup
        } else {
            Uniformity::Thread
        };
        self.define_ssa(RegClass::U32, dst, uniformity);
        self.emit_body(op::LOAD, &[u32_ty, dst, var_id]);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn subgroup_width(&self) -> u32 {
        self.meta
            .and_then(|m| m.required_subgroup_size)
            .unwrap_or(self.target.subgroup_size)
    }
}

impl<'d> SpirvEmitter<'d> {
    /// Full active-lane mask for subgroup widths up to 128 (Wave32, Wave64, Wave128)
    /// without 32-bit truncation.
    pub const fn full_subgroup_mask_u128(active_lanes: u32) -> u128 {
        if active_lanes == 0 {
            0
        } else if active_lanes >= 128 {
            u128::MAX
        } else {
            (1u128 << active_lanes) - 1
        }
    }

    /// Wide-mask (`u128`) subgroup butterfly shuffle (`OpGroupNonUniformShuffleXor`)
    /// supporting Wave32, Wave64, and Wave128 without truncating active lane masks > 31.
    pub fn shfl_bfly_f32_masked_u128(
        &self,
        val: SpirvF32,
        offset: u32,
        member_mask: u128,
    ) -> SpirvF32 {
        let sg = self.subgroup_size();
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.use_f32(val);
        if member_mask == 0 || offset == 0 || offset >= sg || !offset.is_power_of_two() {
            s.fn_scope
                .verifier
                .record_error(VerifyError::InvalidShuffleMask {
                    backend: "spirv",
                    offset,
                    subgroup_size: sg,
                    member_mask: member_mask as u32,
                });
        } else {
            let active_lanes = block_threads
                .filter(|&bt| bt > 0 && bt < sg)
                .unwrap_or(sg);
            let expected_full_mask = Self::full_subgroup_mask_u128(active_lanes);
            let cf_u = s.fn_scope.verifier.scopes.current_uniformity();
            if cf_u > Uniformity::Subgroup {
                s.fn_scope
                    .verifier
                    .record_error(VerifyError::DivergentSubgroupOp {
                        op: "shfl_bfly_f32_masked",
                        cf_uniformity: cf_u,
                    });
            }
            if (member_mask & expected_full_mask) != expected_full_mask {
                s.fn_scope
                    .verifier
                    .record_error(VerifyError::UnsupportedPartialShuffleMask {
                        backend: "spirv",
                        member_mask: member_mask as u32,
                        expected_full_mask: expected_full_mask as u32,
                    });
            }
        }
        let _ = s.require_cap(
            SpirvCapFlags::SUBGROUP_SHUFFLE,
            cap::GROUP_NON_UNIFORM_SHUFFLE,
            (1, 5),
            "shfl_bfly_f32_masked",
        );
        s.capabilities.insert(cap::GROUP_NON_UNIFORM);
        s.reads_subgroups = true;
        let f32_ty = s.ty_f32();
        let sg_c = s.get_const_u32(scope::SUBGROUP);
        let mask_c = s.get_const_u32(offset);
        let val_id = s.read_f32(val);
        let dst = s.fresh_id();
        s.define_ssa(RegClass::F32, dst, Uniformity::Thread);
        s.emit_body(
            op::GROUP_NON_UNIFORM_SHUFFLE_XOR,
            &[f32_ty, dst, sg_c, val_id, mask_c],
        );
        SpirvF32(SpirvRef::Ssa(dst))
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_tid_x(&self) -> SpirvU32 {
        self.state.borrow_mut().load_builtin_u32(false, 0)
    }

    pub(super) fn lower_subgroup_id(&self) -> SpirvU32 {
        self.state.borrow_mut().load_subgroup_builtin_u32(true)
    }

    pub(super) fn lower_subgroup_lane_id(&self) -> SpirvU32 {
        self.state.borrow_mut().load_subgroup_builtin_u32(false)
    }

    pub(super) fn lower_ctaid_x(&self) -> SpirvU32 {
        self.state.borrow_mut().load_builtin_u32(true, 0)
    }

    pub(super) fn lower_ctaid_y(&self) -> SpirvU32 {
        self.state.borrow_mut().load_builtin_u32(true, 1)
    }

    pub(super) fn lower_ctaid_z(&self) -> SpirvU32 {
        self.state.borrow_mut().load_builtin_u32(true, 2)
    }

    pub(super) fn lower_shfl_bfly_f32(&self, val: SpirvF32, offset: u32) -> SpirvF32 {
        let sg = self.subgroup_size();
        let block_threads = self.state.borrow().meta.map(|m| m.block_threads);
        let active_lanes = block_threads.filter(|&bt| bt > 0 && bt < sg).unwrap_or(sg);
        let full_mask = Self::full_subgroup_mask_u128(active_lanes);
        self.shfl_bfly_f32_masked_u128(val, offset, full_mask)
    }

    pub(super) fn lower_shfl_bfly_f32_masked(&self, val: SpirvF32, offset: u32, member_mask: u32) -> SpirvF32 {
        let sg = self.subgroup_size();
        let block_threads = self.state.borrow().meta.map(|m| m.block_threads);
        let active_lanes = block_threads.filter(|&bt| bt > 0 && bt < sg).unwrap_or(sg);
        let mask_u128 = if active_lanes > 32 && member_mask == u32::MAX {
            Self::full_subgroup_mask_u128(active_lanes)
        } else {
            member_mask as u128
        };
        self.shfl_bfly_f32_masked_u128(val, offset, mask_u128)
    }

    pub(super) fn lower_shfl_idx_f32(&self, val: SpirvF32, src_lane: SpirvU32) -> SpirvF32 {
        let sg_size = self.subgroup_size();
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.use_f32(val);
        let src_lane_u = s.use_u32(src_lane);
        s.fn_scope.verifier.check_subgroup_op("shfl_idx_f32");
        let _ = s.require_cap(
            SpirvCapFlags::SUBGROUP_SHUFFLE,
            cap::GROUP_NON_UNIFORM_SHUFFLE,
            (1, 5),
            "shfl_idx_f32",
        );
        s.capabilities.insert(cap::GROUP_NON_UNIFORM);
        s.reads_subgroups = true;
        let f32_ty = s.ty_f32();
        let sg = s.get_const_u32(scope::SUBGROUP);
        let val_id = s.read_f32(val);
        let lane_id = s.read_u32(src_lane);
        let dst = s.fresh_id();
        let dst_u =
            EmissionVerifier::shfl_idx_result_uniformity(src_lane_u, sg_size, block_threads);
        s.define_ssa(RegClass::F32, dst, dst_u);
        s.emit_body(
            op::GROUP_NON_UNIFORM_SHUFFLE,
            &[f32_ty, dst, sg, val_id, lane_id],
        );
        SpirvF32(SpirvRef::Ssa(dst))
    }
}
