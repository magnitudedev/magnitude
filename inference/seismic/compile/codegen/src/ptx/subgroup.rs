use super::*;

impl PtxEmitter<'_> {
    pub(super) fn emit_tid_x(&self) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let dst = if s.indent > 1 {
            let d = s.fresh_u32_entry(Uniformity::Thread);
            s.emit_prolog(&format!("mov.u32 {d}, %tid.x;"));
            d
        } else {
            let d = s.fresh_u32(Uniformity::Thread);
            s.emit(&format!("mov.u32 {d}, %tid.x;"));
            d
        };
        s.verifier
            .mark_tid_aligned(ValueKey::new(RegClass::U32, dst.0), true);
        dst
    }

    pub(super) fn emit_subgroup_id(&self) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let tmp = s.fresh_u32_entry(Uniformity::Thread);
            let dst = s.fresh_u32_entry(Uniformity::Subgroup);
            s.emit_prolog(&format!("mov.u32 {tmp}, %tid.x;"));
            s.emit_prolog(&format!("shr.u32 {dst}, {tmp}, 5;"));
            dst
        } else {
            let tmp = s.fresh_u32(Uniformity::Thread);
            let dst = s.fresh_u32(Uniformity::Subgroup);
            s.emit(&format!("mov.u32 {tmp}, %tid.x;"));
            s.emit(&format!("shr.u32 {dst}, {tmp}, 5;"));
            dst
        }
    }

    pub(super) fn emit_subgroup_lane_id(&self) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let dst = s.fresh_u32_entry(Uniformity::Thread);
            s.emit_prolog(&format!("mov.u32 {dst}, %laneid;"));
            dst
        } else {
            let dst = s.fresh_u32(Uniformity::Thread);
            s.emit(&format!("mov.u32 {dst}, %laneid;"));
            dst
        }
    }

    pub(super) fn emit_ctaid_x(&self) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let dst = s.fresh_u32_entry(Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, %ctaid.x;"));
            dst
        } else {
            let dst = s.fresh_u32(Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, %ctaid.x;"));
            dst
        }
    }

    pub(super) fn emit_ctaid_y(&self) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let dst = s.fresh_u32_entry(Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, %ctaid.y;"));
            dst
        } else {
            let dst = s.fresh_u32(Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, %ctaid.y;"));
            dst
        }
    }

    pub(super) fn emit_ctaid_z(&self) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        if s.indent > 1 {
            let dst = s.fresh_u32_entry(Uniformity::Workgroup);
            s.emit_prolog(&format!("mov.u32 {dst}, %ctaid.z;"));
            dst
        } else {
            let dst = s.fresh_u32(Uniformity::Workgroup);
            s.emit(&format!("mov.u32 {dst}, %ctaid.z;"));
            dst
        }
    }

    pub(super) fn emit_shfl_bfly_f32_masked(
        &self,
        val: PtxF32,
        offset: u32,
        member_mask: u32,
    ) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        s.verifier
            .check_masked_shuffle("ptx", 32, block_threads, offset, member_mask, true);
        let dst = s.fresh_f32(Uniformity::Thread);
        s.emit(&format!(
            "shfl.sync.bfly.b32 {dst}, {val}, {offset}, 0x1f, 0x{member_mask:08x};"
        ));
        dst
    }

    pub(super) fn emit_shfl_idx_f32(&self, val: PtxF32, src_lane: PtxU32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let block_threads = s.meta.map(|m| m.block_threads);
        let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        let src_lane_u = s.verifier.use_val(ValueKey::new(RegClass::U32, src_lane.0));
        s.verifier.check_subgroup_op("shfl_idx_f32");
        let full_mask = s.active_warp_mask();
        let dst_u = EmissionVerifier::shfl_idx_result_uniformity(src_lane_u, 32, block_threads);
        let dst = s.fresh_f32(dst_u);
        s.emit(&format!(
            "shfl.sync.idx.b32 {dst}, {val}, {src_lane}, 0x1f, 0x{full_mask:08x};"
        ));
        dst
    }
}
