//! Execution coordinates, lane exchange and subgroup reductions.

use super::*;

impl MslState {
    fn emit_builtin_u32(&mut self, expr: &str, uniformity: Uniformity) -> MslU32 {
        if self.indent > 1 {
            let dst = self.fresh_u32_entry(uniformity);
            self.emit_prolog(&format!("const uint {dst} = {expr};"));
            dst
        } else {
            let dst = self.fresh_u32(uniformity);
            self.emit_u32(dst, expr);
            dst
        }
    }

    pub(super) fn tid_x(&mut self) -> MslU32 {
        self.uses_tid_x = true;
        let dst = self.emit_builtin_u32("tid_x", Uniformity::Thread);
        self.verifier
            .mark_tid_aligned(ValueKey::new(RegClass::U32, dst.0), true);
        dst
    }

    pub(super) fn subgroup_id(&mut self) -> MslU32 {
        self.uses_simdgroup_id = true;
        self.emit_builtin_u32("simd_id", Uniformity::Subgroup)
    }

    pub(super) fn subgroup_lane_id(&mut self) -> MslU32 {
        self.uses_simd_lane = true;
        self.emit_builtin_u32("simd_lane", Uniformity::Thread)
    }

    pub(super) fn ctaid_x(&mut self) -> MslU32 {
        self.uses_ctaid = true;
        self.emit_builtin_u32("tgid.x", Uniformity::Workgroup)
    }

    pub(super) fn ctaid_y(&mut self) -> MslU32 {
        self.uses_ctaid = true;
        self.emit_builtin_u32("tgid.y", Uniformity::Workgroup)
    }

    pub(super) fn ctaid_z(&mut self) -> MslU32 {
        self.uses_ctaid = true;
        self.emit_builtin_u32("tgid.z", Uniformity::Workgroup)
    }

    pub(super) fn shfl_bfly_f32_masked(
        &mut self,
        val: MslF32,
        offset: u32,
        member_mask: u32,
    ) -> MslF32 {
        let block_threads = self.meta.map(|m| m.block_threads);
        let _ = self.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        self.verifier
            .check_masked_shuffle("msl", 32, block_threads, offset, member_mask, false);
        let dst = self.fresh_f32(Uniformity::Thread);
        self.emit_f32(dst, &format!("simd_shuffle_xor({val}, ushort({offset}u))"));
        dst
    }

    pub(super) fn shfl_idx_f32(&mut self, val: MslF32, src_lane: MslU32) -> MslF32 {
        let block_threads = self.meta.map(|m| m.block_threads);
        let _ = self.verifier.use_val(ValueKey::new(RegClass::F32, val.0));
        let src_lane_u = self
            .verifier
            .use_val(ValueKey::new(RegClass::U32, src_lane.0));
        self.verifier.check_subgroup_op("shfl_idx_f32");
        let dst_u = EmissionVerifier::shfl_idx_result_uniformity(src_lane_u, 32, block_threads);
        let dst = self.fresh_f32(dst_u);
        self.emit_f32(dst, &format!("simd_shuffle({val}, ushort({src_lane}))"));
        dst
    }
}
