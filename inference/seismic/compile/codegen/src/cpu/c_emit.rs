//! Native C11 + SIMD code generator, `dlopen` compilation harness, and multi-core grid pool.

use std::fmt::Write as _;

use seismic_operand::recipe::{ExecutionModeEdge, ExecutionModeKind, MatrixAtomSpec, MatrixElem};

use crate::{AtomicRmw, MemDomain, MemScope, SimtCmp};

use super::interp::{CpuExecMemory, CpuExecParams};
use super::ir::{CpuMmaOperand, CpuOp, CpuState};
use super::target::{CpuTarget, PackedDotLowering};
use super::CpuIsa;

// ===========================================================================
// Native C11 + SIMD Emitter & Shared-Library Compilation / dlopen Harness
// ===========================================================================

/// Native compiled CPU kernel entry point ABI (single CTA).
///
/// Matches the `extern "C"` signature emitted by
/// [`CpuSimdEmitter::finish_c_source`]:
/// `void <entry>(const uint64_t* bufs, const uint64_t* words, uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x)`.
pub type CpuKernelFn = unsafe extern "C" fn(
    bufs: *const u64,
    words: *const u64,
    cta_x: u32,
    cta_y: u32,
    cta_z: u32,
    block_x: u32,
);

/// Native compiled CPU grid entry point ABI (multi-core worker slice over a 3D CTA grid).
///
/// Matches the `extern "C"` signature emitted by
/// [`CpuSimdEmitter::finish_c_source`]:
/// `void <entry>__grid(const uint64_t* bufs, const uint64_t* words, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint32_t block_x, uint32_t worker_id, uint32_t num_workers, uint64_t* next_tile)`.
pub type CpuGridKernelFn = unsafe extern "C" fn(
    bufs: *const u64,
    words: *const u64,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    block_x: u32,
    worker_id: u32,
    num_workers: u32,
    next_tile: *mut u64,
);

fn op_contains_barrier(op: &CpuOp) -> bool {
    match op {
        CpuOp::Barrier { .. } => true,
        CpuOp::IfElse {
            then_ops, else_ops, ..
        } => ops_contain_barrier(then_ops) || ops_contain_barrier(else_ops),
        CpuOp::ForU32 { body_ops, .. }
        | CpuOp::MmaMapElementsF32 { body_ops, .. }
        | CpuOp::ExecutionModeScope { body_ops, .. } => ops_contain_barrier(body_ops),
        CpuOp::While {
            cond_ops, body_ops, ..
        } => ops_contain_barrier(cond_ops) || ops_contain_barrier(body_ops),
        _ => false,
    }
}

fn ops_contain_barrier(ops: &[CpuOp]) -> bool {
    ops.iter().any(op_contains_barrier)
}

fn has_barrier_inside_mma_map(ops: &[CpuOp]) -> bool {
    ops.iter().any(|op| match op {
        CpuOp::IfElse {
            then_ops, else_ops, ..
        } => has_barrier_inside_mma_map(then_ops) || has_barrier_inside_mma_map(else_ops),
        CpuOp::ForU32 { body_ops, .. } | CpuOp::ExecutionModeScope { body_ops, .. } => {
            has_barrier_inside_mma_map(body_ops)
        }
        CpuOp::While {
            cond_ops, body_ops, ..
        } => has_barrier_inside_mma_map(cond_ops) || has_barrier_inside_mma_map(body_ops),
        CpuOp::MmaMapElementsF32 { body_ops, .. } => ops_contain_barrier(body_ops),
        _ => false,
    })
}

fn max_barrier_cf_depth(ops: &[CpuOp]) -> usize {
    ops.iter()
        .map(|op| match op {
            CpuOp::IfElse {
                then_ops, else_ops, ..
            } if ops_contain_barrier(then_ops) || ops_contain_barrier(else_ops) => {
                1 + max_barrier_cf_depth(then_ops).max(max_barrier_cf_depth(else_ops))
            }
            CpuOp::ForU32 { body_ops, .. }
            | CpuOp::ExecutionModeScope { body_ops, .. }
                if ops_contain_barrier(body_ops) =>
            {
                1 + max_barrier_cf_depth(body_ops)
            }
            CpuOp::While {
                cond_ops, body_ops, ..
            } if ops_contain_barrier(cond_ops) || ops_contain_barrier(body_ops) => {
                1 + max_barrier_cf_depth(cond_ops).max(max_barrier_cf_depth(body_ops))
            }
            _ => 0,
        })
        .max()
        .unwrap_or(0)
}

#[derive(Default)]
struct RegUseSet {
    u16_r: std::collections::BTreeSet<u32>,
    u16_w: std::collections::BTreeSet<u32>,
    u32_r: std::collections::BTreeSet<u32>,
    u32_w: std::collections::BTreeSet<u32>,
    s32_r: std::collections::BTreeSet<u32>,
    s32_w: std::collections::BTreeSet<u32>,
    u64_r: std::collections::BTreeSet<u32>,
    u64_w: std::collections::BTreeSet<u32>,
    f32_r: std::collections::BTreeSet<u32>,
    f32_w: std::collections::BTreeSet<u32>,
    f16x2_r: std::collections::BTreeSet<u32>,
    f16x2_w: std::collections::BTreeSet<u32>,
    bf16x2_r: std::collections::BTreeSet<u32>,
    bf16x2_w: std::collections::BTreeSet<u32>,
    pred_r: std::collections::BTreeSet<u32>,
    pred_w: std::collections::BTreeSet<u32>,
    mma_tiles: std::collections::BTreeSet<u32>,
}

impl RegUseSet {
    fn collect(ops: &[CpuOp]) -> Self {
        let mut s = Self::default();
        s.visit_ops(ops);
        s
    }

    fn visit_mma_operand(&mut self, op: &CpuMmaOperand) {
        match op {
            CpuMmaOperand::SmemTile { offset, .. } => {
                self.u32_r.insert(offset.0);
            }
            CpuMmaOperand::DeviceTensorTile {
                base,
                byte_offset,
                rows,
                cols,
                row_stride_elems,
                ..
            } => {
                self.u64_r.insert(base.0);
                self.u64_r.insert(byte_offset.0);
                self.u32_r.insert(rows.0);
                self.u32_r.insert(cols.0);
                self.u32_r.insert(row_stride_elems.0);
            }
            CpuMmaOperand::OpaqueFragment { words, .. } => {
                for w in words {
                    self.u32_r.insert(w.0);
                }
            }
        }
    }

    fn visit_ops(&mut self, ops: &[CpuOp]) {
        for op in ops {
            match op {
                CpuOp::LoadBufBase { dst, .. }
                | CpuOp::LoadParamU64 { dst, .. }
                | CpuOp::ConstU64 { dst, .. } => {
                    self.u64_w.insert(dst.0);
                }
                CpuOp::LoadParamU32 { dst, .. }
                | CpuOp::ConstU32 { dst, .. }
                | CpuOp::SharedAlloc { dst, .. }
                | CpuOp::TidX { dst }
                | CpuOp::CtaIdX { dst }
                | CpuOp::CtaIdY { dst }
                | CpuOp::CtaIdZ { dst } => {
                    self.u32_w.insert(dst.0);
                }
                CpuOp::ConstS32 { dst, .. } => {
                    self.s32_w.insert(dst.0);
                }
                CpuOp::LoadParamF32 { dst, .. } | CpuOp::ConstF32 { dst, .. } => {
                    self.f32_w.insert(dst.0);
                }
                CpuOp::ConstPred { dst, .. } => {
                    self.pred_w.insert(dst.0);
                }
                CpuOp::MovF32 { dst, src } => {
                    self.f32_w.insert(dst.0);
                    self.f32_r.insert(src.0);
                }
                CpuOp::MovF16x2 { dst, src } => {
                    self.f16x2_w.insert(dst.0);
                    self.f16x2_r.insert(src.0);
                }
                CpuOp::MovU32 { dst, src } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(src.0);
                }
                CpuOp::MovU64 { dst, src } => {
                    self.u64_w.insert(dst.0);
                    self.u64_r.insert(src.0);
                }
                CpuOp::AddU32 { dst, a, b }
                | CpuOp::SubU32 { dst, a, b }
                | CpuOp::MulU32 { dst, a, b }
                | CpuOp::AndU32 { dst, a, b }
                | CpuOp::OrU32 { dst, a, b }
                | CpuOp::XorU32 { dst, a, b }
                | CpuOp::DivU32 { dst, a, b }
                | CpuOp::RemU32 { dst, a, b }
                | CpuOp::MinU32 { dst, a, b }
                | CpuOp::MaxU32 { dst, a, b }
                | CpuOp::MinI32 { dst, a, b }
                | CpuOp::MaxI32 { dst, a, b }
                | CpuOp::PrmtU32 { dst, a, b, .. } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(a.0);
                    self.u32_r.insert(b.0);
                }
                CpuOp::ShlU32 { dst, a, shift }
                | CpuOp::ShrU32 { dst, a, shift }
                | CpuOp::ShrI32 { dst, a, shift } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(a.0);
                    self.u32_r.insert(shift.0);
                }
                CpuOp::NotU32 { dst, a } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(a.0);
                }
                CpuOp::RemU64U32 { dst, lhs, .. } => {
                    self.u32_w.insert(dst.0);
                    self.u64_r.insert(lhs.0);
                }
                CpuOp::SubU64 { dst, a, b }
                | CpuOp::MulU64 { dst, a, b }
                | CpuOp::DivU64 { dst, a, b }
                | CpuOp::RemU64 { dst, a, b } => {
                    self.u64_w.insert(dst.0);
                    self.u64_r.insert(a.0);
                    self.u64_r.insert(b.0);
                }
                CpuOp::ShrU64 { dst, a, shift } => {
                    self.u64_w.insert(dst.0);
                    self.u64_r.insert(a.0);
                    self.u32_r.insert(shift.0);
                }
                CpuOp::MulWideU32 { dst, a, b } => {
                    self.u64_w.insert(dst.0);
                    self.u32_r.insert(a.0);
                    self.u32_r.insert(b.0);
                }
                CpuOp::Lop3U32 { dst, a, b, c, .. } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(a.0);
                    self.u32_r.insert(b.0);
                    self.u32_r.insert(c.0);
                }
                CpuOp::AddF32 { dst, a, b }
                | CpuOp::MulF32 { dst, a, b }
                | CpuOp::MaxF32 { dst, a, b }
                | CpuOp::DivF32 { dst, a, b } => {
                    self.f32_w.insert(dst.0);
                    self.f32_r.insert(a.0);
                    self.f32_r.insert(b.0);
                }
                CpuOp::FmaF32 { dst, a, b, c } => {
                    self.f32_w.insert(dst.0);
                    self.f32_r.insert(a.0);
                    self.f32_r.insert(b.0);
                    self.f32_r.insert(c.0);
                }
                CpuOp::Exp2F32 { dst, a }
                | CpuOp::ExpF32 { dst, a }
                | CpuOp::LogF32 { dst, a }
                | CpuOp::CosF32 { dst, a }
                | CpuOp::SinF32 { dst, a }
                | CpuOp::RsqrtF32 { dst, a }
                | CpuOp::SqrtF32 { dst, a } => {
                    self.f32_w.insert(dst.0);
                    self.f32_r.insert(a.0);
                }
                CpuOp::CvtU32ToU64 { dst, src } => {
                    self.u64_w.insert(dst.0);
                    self.u32_r.insert(src.0);
                }
                CpuOp::CvtU64ToU32 { dst, src } => {
                    self.u32_w.insert(dst.0);
                    self.u64_r.insert(src.0);
                }
                CpuOp::CvtF16ToF32 { dst, src } | CpuOp::CvtBF16ToF32 { dst, src } => {
                    self.f32_w.insert(dst.0);
                    self.u16_r.insert(src.0);
                }
                CpuOp::CvtF32ToF16 { dst, src } | CpuOp::CvtF32ToBF16 { dst, src } => {
                    self.u16_w.insert(dst.0);
                    self.f32_r.insert(src.0);
                }
                CpuOp::CvtS32ToF32 { dst, src } => {
                    self.f32_w.insert(dst.0);
                    self.s32_r.insert(src.0);
                }
                CpuOp::CvtF32ToS32Rz { dst, src } => {
                    self.s32_w.insert(dst.0);
                    self.f32_r.insert(src.0);
                }
                CpuOp::BitcastU32ToF32 { dst, src } => {
                    self.f32_w.insert(dst.0);
                    self.u32_r.insert(src.0);
                }
                CpuOp::BitcastF32ToU32 { dst, src } => {
                    self.u32_w.insert(dst.0);
                    self.f32_r.insert(src.0);
                }
                CpuOp::BitcastS32ToU32 { dst, src } => {
                    self.u32_w.insert(dst.0);
                    self.s32_r.insert(src.0);
                }
                CpuOp::BitcastU32ToF16x2 { dst, src } => {
                    self.f16x2_w.insert(dst.0);
                    self.u32_r.insert(src.0);
                }
                CpuOp::BitcastU32ToBF16x2 { dst, src } => {
                    self.bf16x2_w.insert(dst.0);
                    self.u32_r.insert(src.0);
                }
                CpuOp::FmaF16x2 { dst, a, b, c } => {
                    self.f16x2_w.insert(dst.0);
                    self.f16x2_r.insert(a.0);
                    self.f16x2_r.insert(b.0);
                    self.f16x2_r.insert(c.0);
                }
                CpuOp::FmaBF16x2 { dst, a, b, c } => {
                    self.bf16x2_w.insert(dst.0);
                    self.bf16x2_r.insert(a.0);
                    self.bf16x2_r.insert(b.0);
                    self.bf16x2_r.insert(c.0);
                }
                CpuOp::F16x2SumToF32 { dst, src } => {
                    self.f32_w.insert(dst.0);
                    self.f16x2_r.insert(src.0);
                }
                CpuOp::CmpU32 { dst, a, b, .. } => {
                    self.pred_w.insert(dst.0);
                    self.u32_r.insert(a.0);
                    self.u32_r.insert(b.0);
                }
                CpuOp::CmpU64 { dst, a, b, .. } => {
                    self.pred_w.insert(dst.0);
                    self.u64_r.insert(a.0);
                    self.u64_r.insert(b.0);
                }
                CpuOp::AndPred { dst, a, b } => {
                    self.pred_w.insert(dst.0);
                    self.pred_r.insert(a.0);
                    self.pred_r.insert(b.0);
                }
                CpuOp::SelpU32 { dst, t, f, pred } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(t.0);
                    self.u32_r.insert(f.0);
                    self.pred_r.insert(pred.0);
                }
                CpuOp::SelpF32 { dst, t, f, pred } => {
                    self.f32_w.insert(dst.0);
                    self.f32_r.insert(t.0);
                    self.f32_r.insert(f.0);
                    self.pred_r.insert(pred.0);
                }
                CpuOp::ExitUnless { valid } => {
                    self.pred_r.insert(valid.0);
                }
                CpuOp::IfElse {
                    pred,
                    then_ops,
                    else_ops,
                } => {
                    self.pred_r.insert(pred.0);
                    self.visit_ops(then_ops);
                    self.visit_ops(else_ops);
                }
                CpuOp::ForU32 {
                    iter_reg,
                    init,
                    limit,
                    step,
                    body_ops,
                    ..
                } => {
                    self.u32_w.insert(iter_reg.0);
                    self.u32_r.insert(iter_reg.0);
                    self.u32_r.insert(init.0);
                    self.u32_r.insert(limit.0);
                    self.u32_r.insert(step.0);
                    self.visit_ops(body_ops);
                }
                CpuOp::While {
                    cond_ops,
                    cond_pred,
                    body_ops,
                } => {
                    self.visit_ops(cond_ops);
                    self.pred_r.insert(cond_pred.0);
                    self.visit_ops(body_ops);
                }
                CpuOp::AddBaseU64 { dst, base, delta } => {
                    self.u64_w.insert(dst.0);
                    self.u64_r.insert(base.0);
                    self.u64_r.insert(delta.0);
                }
                CpuOp::LdGlobalV4U32 {
                    dst,
                    base,
                    byte_offset,
                    ..
                } => {
                    for d in dst {
                        self.u32_w.insert(d.0);
                    }
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                }
                CpuOp::LdGlobalU8 {
                    dst,
                    base,
                    byte_offset,
                }
                | CpuOp::LdGlobalU16Zext {
                    dst,
                    base,
                    byte_offset,
                }
                | CpuOp::LdGlobalU32 {
                    dst,
                    base,
                    byte_offset,
                    ..
                }
                | CpuOp::LoadAcquireU32 {
                    dst,
                    base,
                    byte_offset,
                    ..
                } => {
                    self.u32_w.insert(dst.0);
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                }
                CpuOp::StGlobalU8 {
                    base,
                    byte_offset,
                    val,
                }
                | CpuOp::StGlobalU32 {
                    base,
                    byte_offset,
                    val,
                } => {
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                    self.u32_r.insert(val.0);
                }
                CpuOp::LdGlobalU16 {
                    dst,
                    base,
                    byte_offset,
                } => {
                    self.u16_w.insert(dst.0);
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                }
                CpuOp::StGlobalU16 {
                    base,
                    byte_offset,
                    val,
                } => {
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                    self.u16_r.insert(val.0);
                }
                CpuOp::LdGlobalF32 {
                    dst,
                    base,
                    byte_offset,
                } => {
                    self.f32_w.insert(dst.0);
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                }
                CpuOp::StGlobalF32 {
                    base,
                    byte_offset,
                    val,
                } => {
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                    self.f32_r.insert(val.0);
                }
                CpuOp::LdSharedU16 { dst, smem_offset } => {
                    self.u16_w.insert(dst.0);
                    self.u32_r.insert(smem_offset.0);
                }
                CpuOp::StSharedU16 { smem_offset, val } => {
                    self.u32_r.insert(smem_offset.0);
                    self.u16_r.insert(val.0);
                }
                CpuOp::LdSharedU32 { dst, smem_offset } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(smem_offset.0);
                }
                CpuOp::StSharedU32 { smem_offset, val } => {
                    self.u32_r.insert(smem_offset.0);
                    self.u32_r.insert(val.0);
                }
                CpuOp::LdSharedF32 { dst, smem_offset } => {
                    self.f32_w.insert(dst.0);
                    self.u32_r.insert(smem_offset.0);
                }
                CpuOp::StSharedF32 { smem_offset, val } => {
                    self.u32_r.insert(smem_offset.0);
                    self.f32_r.insert(val.0);
                }
                CpuOp::LdConstTableU32 { dst, idx, .. } => {
                    self.u32_w.insert(dst.0);
                    self.u32_r.insert(idx.0);
                }
                CpuOp::LoadAcquireU64 {
                    dst,
                    base,
                    byte_offset,
                    ..
                } => {
                    self.u64_w.insert(dst.0);
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                }
                CpuOp::StoreReleaseU64 {
                    base,
                    byte_offset,
                    val,
                    ..
                } => {
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                    self.u64_r.insert(val.0);
                }
                CpuOp::AtomicRmwU32 {
                    dst,
                    base,
                    byte_offset,
                    val,
                    cmp,
                    ..
                } => {
                    self.u32_w.insert(dst.0);
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_offset.0);
                    self.u32_r.insert(val.0);
                    if let Some(c) = cmp {
                        self.u32_r.insert(c.0);
                    }
                }
                CpuOp::Barrier { .. } | CpuOp::SubgroupBarrier { .. } => {}
                CpuOp::ShflBflyF32 { dst, val, .. } => {
                    self.f32_w.insert(dst.0);
                    self.f32_r.insert(val.0);
                }
                CpuOp::ShflIdxF32 { dst, val, src_lane } => {
                    self.f32_w.insert(dst.0);
                    self.f32_r.insert(val.0);
                    self.u32_r.insert(src_lane.0);
                }
                CpuOp::PackedDot { dst, a, b, acc, .. } => {
                    self.s32_w.insert(dst.0);
                    self.u32_r.insert(a.0);
                    self.u32_r.insert(b.0);
                    self.s32_r.insert(acc.0);
                }
                CpuOp::ExecutionModeScope { body_ops, .. } => {
                    self.visit_ops(body_ops);
                }
                CpuOp::AddS32 { dst, a, b } => {
                    self.s32_w.insert(dst.0);
                    self.s32_r.insert(a.0);
                    self.s32_r.insert(b.0);
                }
                CpuOp::QuantizeSubblockI8 {
                    x_base,
                    x_byte_off,
                    dst_q4,
                    dst_scale,
                    dst_x_sum,
                    ..
                } => {
                    self.u64_r.insert(x_base.0);
                    self.u32_r.insert(x_byte_off.0);
                    for d in dst_q4 {
                        self.u32_w.insert(d.0);
                    }
                    self.f32_w.insert(dst_scale.0);
                    if let Some(xs) = dst_x_sum {
                        self.f32_w.insert(xs.0);
                    }
                }
                CpuOp::PrefetchGlobal { base, byte_off } => {
                    self.u64_r.insert(base.0);
                    self.u32_r.insert(byte_off.0);
                }
                CpuOp::MmaZero { acc, .. } => {
                    self.mma_tiles.insert(acc.tile_id);
                }
                CpuOp::MmaStep { a, b, acc, .. } => {
                    self.visit_mma_operand(a);
                    self.visit_mma_operand(b);
                    self.mma_tiles.insert(acc.tile_id);
                }
                CpuOp::MmaMapElementsF32 {
                    acc,
                    row_var,
                    col_var,
                    val_var,
                    out_var,
                    body_ops,
                    ..
                } => {
                    self.mma_tiles.insert(acc.tile_id);
                    self.u32_w.insert(row_var.0);
                    self.u32_w.insert(col_var.0);
                    self.f32_w.insert(val_var.0);
                    self.f32_r.insert(out_var.0);
                    self.visit_ops(body_ops);
                }
                CpuOp::MmaStoreShared {
                    acc,
                    smem_offset,
                    row_stride_bytes,
                    ..
                } => {
                    self.mma_tiles.insert(acc.tile_id);
                    self.u32_r.insert(smem_offset.0);
                    self.u32_r.insert(row_stride_bytes.0);
                }
                CpuOp::MmaStoreGlobalMasked {
                    acc,
                    dst_base,
                    dst_byte_offset,
                    row_stride_bytes,
                    valid_m,
                    valid_n,
                    ..
                } => {
                    self.mma_tiles.insert(acc.tile_id);
                    self.u64_r.insert(dst_base.0);
                    self.u32_r.insert(dst_byte_offset.0);
                    self.u64_r.insert(row_stride_bytes.0);
                    self.u32_r.insert(valid_m.0);
                    self.u32_r.insert(valid_n.0);
                }
            }
        }
    }
}

struct CrossPhaseState {
    u16_in_state: Vec<bool>,
    u32_in_state: Vec<bool>,
    s32_in_state: Vec<bool>,
    u64_in_state: Vec<bool>,
    f32_in_state: Vec<bool>,
    f16x2_in_state: Vec<bool>,
    bf16x2_in_state: Vec<bool>,
    pred_in_state: Vec<bool>,
}

impl CrossPhaseState {
    fn analyze(s: &CpuState, root_ops: &[CpuOp]) -> Self {
        struct Touches {
            u16_t: Vec<u8>,
            u32_t: Vec<u8>,
            s32_t: Vec<u8>,
            u64_t: Vec<u8>,
            f32_t: Vec<u8>,
            f16x2_t: Vec<u8>,
            bf16x2_t: Vec<u8>,
            pred_t: Vec<u8>,
        }

        impl Touches {
            fn mark_bank(
                t: &mut [u8],
                r: &std::collections::BTreeSet<u32>,
                w: &std::collections::BTreeSet<u32>,
                in_loop: bool,
            ) {
                for &id in r.union(w) {
                    let idx = id as usize;
                    let inc = if in_loop && r.contains(&id) && w.contains(&id) {
                        2
                    } else {
                        1
                    };
                    t[idx] = t[idx].saturating_add(inc).min(2);
                }
            }

            fn flush(&mut self, slice: &[CpuOp], in_loop: bool) {
                if slice.is_empty() {
                    return;
                }
                let u = RegUseSet::collect(slice);
                Self::mark_bank(&mut self.u16_t, &u.u16_r, &u.u16_w, in_loop);
                Self::mark_bank(&mut self.u32_t, &u.u32_r, &u.u32_w, in_loop);
                Self::mark_bank(&mut self.s32_t, &u.s32_r, &u.s32_w, in_loop);
                Self::mark_bank(&mut self.u64_t, &u.u64_r, &u.u64_w, in_loop);
                Self::mark_bank(&mut self.f32_t, &u.f32_r, &u.f32_w, in_loop);
                Self::mark_bank(&mut self.f16x2_t, &u.f16x2_r, &u.f16x2_w, in_loop);
                Self::mark_bank(&mut self.bf16x2_t, &u.bf16x2_r, &u.bf16x2_w, in_loop);
                Self::mark_bank(&mut self.pred_t, &u.pred_r, &u.pred_w, in_loop);
            }

            fn walk_cta(&mut self, ops: &[CpuOp], in_loop: bool) {
                let mut start = 0usize;
                for (idx, op) in ops.iter().enumerate() {
                    if !op_contains_barrier(op) {
                        continue;
                    }
                    self.flush(&ops[start..idx], in_loop);
                    start = idx + 1;
                    match op {
                        CpuOp::Barrier { .. } => {}
                        CpuOp::ExecutionModeScope { body_ops, .. } => {
                            self.walk_cta(body_ops, in_loop);
                        }
                        CpuOp::IfElse {
                            pred,
                            then_ops,
                            else_ops,
                        } => {
                            self.pred_t[pred.0 as usize] = 2;
                            self.walk_cta(then_ops, in_loop);
                            self.walk_cta(else_ops, in_loop);
                        }
                        CpuOp::ForU32 {
                            iter_reg,
                            init,
                            limit,
                            step,
                            body_ops,
                            ..
                        } => {
                            self.u32_t[iter_reg.0 as usize] = 2;
                            self.u32_t[init.0 as usize] = 2;
                            self.u32_t[limit.0 as usize] = 2;
                            self.u32_t[step.0 as usize] = 2;
                            self.walk_cta(body_ops, true);
                        }
                        CpuOp::While {
                            cond_ops,
                            cond_pred,
                            body_ops,
                        } => {
                            self.pred_t[cond_pred.0 as usize] = 2;
                            self.walk_cta(cond_ops, true);
                            self.walk_cta(body_ops, true);
                        }
                        _ => {}
                    }
                }
                self.flush(&ops[start..], in_loop);
            }
        }

        let mut touches = Touches {
            u16_t: vec![0u8; s.u16_cnt as usize],
            u32_t: vec![0u8; s.u32_cnt as usize],
            s32_t: vec![0u8; s.s32_cnt as usize],
            u64_t: vec![0u8; s.u64_cnt as usize],
            f32_t: vec![0u8; s.f32_cnt as usize],
            f16x2_t: vec![0u8; s.f16x2_cnt as usize],
            bf16x2_t: vec![0u8; s.bf16x2_cnt as usize],
            pred_t: vec![0u8; s.pred_cnt as usize],
        };
        touches.walk_cta(root_ops, false);

        Self {
            u16_in_state: touches.u16_t.into_iter().map(|c| c >= 2).collect(),
            u32_in_state: touches.u32_t.into_iter().map(|c| c >= 2).collect(),
            s32_in_state: touches.s32_t.into_iter().map(|c| c >= 2).collect(),
            u64_in_state: touches.u64_t.into_iter().map(|c| c >= 2).collect(),
            f32_in_state: touches.f32_t.into_iter().map(|c| c >= 2).collect(),
            f16x2_in_state: touches.f16x2_t.into_iter().map(|c| c >= 2).collect(),
            bf16x2_in_state: touches.bf16x2_t.into_iter().map(|c| c >= 2).collect(),
            pred_in_state: touches.pred_t.into_iter().map(|c| c >= 2).collect(),
        }
    }

    fn state_reg_count(&self) -> usize {
        self.u16_in_state.iter().filter(|&&b| b).count()
            + self.u32_in_state.iter().filter(|&&b| b).count()
            + self.s32_in_state.iter().filter(|&&b| b).count()
            + self.u64_in_state.iter().filter(|&&b| b).count()
            + self.f32_in_state.iter().filter(|&&b| b).count()
            + self.f16x2_in_state.iter().filter(|&&b| b).count()
            + self.bf16x2_in_state.iter().filter(|&&b| b).count()
    }

    fn state_pred_count(&self) -> usize {
        self.pred_in_state.iter().filter(|&&b| b).count()
    }
}

fn c_fence_for_barrier(scope: MemScope, domain: MemDomain) -> &'static str {
    match domain {
        MemDomain::Shared => "atomic_signal_fence(memory_order_acq_rel);",
        MemDomain::Device | MemDomain::SharedAndDevice => match scope {
            MemScope::System => "__atomic_thread_fence(__ATOMIC_SEQ_CST);",
            MemScope::Subgroup | MemScope::Workgroup | MemScope::Device => {
                "__atomic_thread_fence(__ATOMIC_ACQ_REL);"
            }
        },
    }
}

pub(super) fn sanitize_c_ident(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 1);
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

/// Standard SHA-256 digest used for content-addressed CPU kernel cache keys
/// without retaining full generated C source strings in process-wide caches.
fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    use sha2::Digest as _;
    sha2::Sha256::digest(data).into()
}

type CpuKernelCacheKey = (CpuIsa, String, [u8; 32]);
type CpuKernelWaiter = std::sync::Arc<(
    std::sync::Mutex<Option<Result<std::sync::Arc<CompiledCpuKernel>, String>>>,
    std::sync::Condvar,
)>;

enum CpuKernelCacheEntry {
    InFlight(CpuKernelWaiter),
    Ready(std::sync::Weak<CompiledCpuKernel>),
}

fn cpu_kernel_cache(
) -> &'static std::sync::Mutex<std::collections::HashMap<CpuKernelCacheKey, CpuKernelCacheEntry>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<CpuKernelCacheKey, CpuKernelCacheEntry>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// A natively compiled CPU SIMD kernel loaded into this process via `dlopen`.
///
/// Unloads the shared library and removes its temporary binary file on `Drop`.
pub struct CompiledCpuKernel {
    lib_handle: *mut std::ffi::c_void,
    entry: CpuKernelFn,
    // The device scheduler invokes the CTA directly. Generated modules
    // additionally export a diagnostic grid dispatcher and its packet width.
    grid: Option<(CpuGridKernelFn, u32)>,
    entry_name: String,
    isa: CpuIsa,
    c_source: String,
    c_source_digest: [u8; 32],
    compiler_warnings: String,
    dylib_path: std::path::PathBuf,
    cache_key: Option<CpuKernelCacheKey>,
}

// SAFETY: The loaded shared library handle and immutable function pointers are
// safe to invoke from any thread; `Drop` only runs when the unique owner drops.
unsafe impl Send for CompiledCpuKernel {}
unsafe impl Sync for CompiledCpuKernel {}

impl CompiledCpuKernel {
    pub fn entry(&self) -> CpuKernelFn {
        self.entry
    }

    pub fn grid_entry(&self) -> CpuGridKernelFn {
        self.grid.expect("grid execution requires a generated grid entry").0
    }

    pub fn entry_name(&self) -> &str {
        &self.entry_name
    }

    pub fn isa(&self) -> CpuIsa {
        self.isa
    }

    pub fn c_source(&self) -> &str {
        &self.c_source
    }

    /// SHA-256 content digest of the generated C source used to compile this kernel.
    /// Available even after [`Self::compile_from_c_source_cached`] drops `c_source`.
    pub fn c_source_digest(&self) -> &[u8; 32] {
        &self.c_source_digest
    }

    /// Any diagnostics emitted on `stderr` by `cc` when compiling this kernel.
    pub fn compiler_warnings(&self) -> &str {
        &self.compiler_warnings
    }

    /// Invoke the compiled native machine code directly for a single CTA.
    ///
    /// # Safety
    /// Every pointer encoded in `bufs` must remain valid for all reads and writes
    /// performed by the kernel, and `words` must cover every scalar parameter index
    /// loaded by the kernel.
    pub unsafe fn call(&self, bufs: &[u64], words: &[u64], cta: [u32; 3], block_x: u32) {
        let bufs_ptr = if bufs.is_empty() {
            std::ptr::null()
        } else {
            bufs.as_ptr()
        };
        let words_ptr = if words.is_empty() {
            std::ptr::null()
        } else {
            words.as_ptr()
        };
        unsafe {
            (self.entry)(bufs_ptr, words_ptr, cta[0], cta[1], cta[2], block_x);
        }
    }

    /// Execute the entire 3D CTA grid on a single thread (`worker_id = 0, num_workers = 1`).
    ///
    /// # Safety
    /// Same pointer/word validity requirements as [`Self::call`].
    pub unsafe fn call_grid(&self, bufs: &[u64], words: &[u64], grid: [u32; 3], block_x: u32) {
        let bufs_ptr = if bufs.is_empty() {
            std::ptr::null()
        } else {
            bufs.as_ptr()
        };
        let words_ptr = if words.is_empty() {
            std::ptr::null()
        } else {
            words.as_ptr()
        };
        unsafe {
            (self.grid_entry())(
                bufs_ptr,
                words_ptr,
                grid[0],
                grid[1],
                grid[2],
                block_x,
                0,
                1,
                std::ptr::null_mut(),
            );
        }
    }

    /// Execute the 3D CTA grid across all workers in `pool` with zero heap
    /// allocation per call.
    ///
    /// # Safety
    /// Same pointer/word validity requirements as [`Self::call`], plus distinct
    /// CTAs in `grid` must not race on unsynchronized writes.
    pub unsafe fn call_grid_parallel(
        &self,
        pool: &CpuThreadPool,
        bufs: &[u64],
        words: &[u64],
        grid: [u32; 3],
        block_x: u32,
    ) {
        unsafe {
            pool.dispatch_grid(self.grid_entry(), bufs, words, grid, block_x);
        }
    }

    /// Execute the natively compiled machine code against a [`CpuExecMemory`]
    /// buffer table and [`CpuExecParams`] launch descriptor.
    pub fn execute_memory(
        &self,
        mem: &mut CpuExecMemory,
        params: &CpuExecParams,
    ) -> Result<(), String> {
        if params.tid_base != 0 {
            return Err(format!(
                "native CpuKernelFn ABI starts at tid_base=0 (got {}); use block_x for multi-subgroup CTAs",
                params.tid_base
            ));
        }
        let max_buf = mem.buffers.keys().copied().max();
        let mut bufs = match max_buf {
            Some(m) => vec![0u64; m + 1],
            None => Vec::new(),
        };
        for (&ord, bytes) in &mut mem.buffers {
            bufs[ord] = bytes.as_mut_ptr() as u64;
        }

        let max_word = params
            .u32_params
            .keys()
            .chain(params.u64_params.keys())
            .chain(params.f32_params.keys())
            .copied()
            .max();
        let mut words = match max_word {
            Some(m) => vec![0u64; m + 1],
            None => Vec::new(),
        };
        for (&idx, &v) in &params.u32_params {
            words[idx] = u64::from(v);
        }
        for (&idx, &v) in &params.u64_params {
            words[idx] = v;
        }
        for (&idx, &v) in &params.f32_params {
            words[idx] = u64::from(v.to_bits());
        }

        let (_, lanes) = self.grid.ok_or("CTA-only modules require an explicit block width")?;
        // SAFETY: `mem.buffers` remain alive and un-reallocated for the duration
        // of the call; `bufs` and `words` are valid slices of host addresses/words.
        unsafe {
            self.call(&bufs, &words, params.ctaid, lanes);
        }
        Ok(())
    }

    /// Compile or fetch from the process-wide weak content-addressed single-flight
    /// cache a natively compiled CPU SIMD kernel for `(isa, entry_name, sha256(c_source))`.
    ///
    /// Deduplicates live identical kernels across model layers, row ranges, and
    /// concurrent worker threads so `cc` is invoked at most once while a kernel
    /// is actively held, without pinning compiled libraries or generated C source
    /// across model unload.
    pub(super) fn compile_from_c_source_cached(
        isa: CpuIsa,
        entry_name: String,
        c_source: String,
    ) -> Result<std::sync::Arc<Self>, String> {
        use std::sync::{Arc, Condvar, Mutex};

        let cache = cpu_kernel_cache();
        let digest = sha256_bytes(c_source.as_bytes());
        let key: CpuKernelCacheKey = (isa, entry_name.clone(), digest);

        let waiter = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            match guard.get(&key) {
                Some(CpuKernelCacheEntry::Ready(weak)) => {
                    if let Some(k) = weak.upgrade() {
                        return Ok(k);
                    }
                    let w: CpuKernelWaiter = Arc::new((Mutex::new(None), Condvar::new()));
                    guard.insert(key.clone(), CpuKernelCacheEntry::InFlight(Arc::clone(&w)));
                    None
                }
                Some(CpuKernelCacheEntry::InFlight(w)) => Some(Arc::clone(w)),
                None => {
                    let w: CpuKernelWaiter = Arc::new((Mutex::new(None), Condvar::new()));
                    guard.insert(key.clone(), CpuKernelCacheEntry::InFlight(Arc::clone(&w)));
                    None
                }
            }
        };

        if let Some(w) = waiter {
            let (mu, cv) = &*w;
            let mut res = mu.lock().unwrap_or_else(|e| e.into_inner());
            while res.is_none() {
                res = cv.wait(res).unwrap_or_else(|e| e.into_inner());
            }
            return res.clone().unwrap();
        }

        let compiled = Self::compile_from_c_source_with_digest(isa, entry_name, c_source, digest)
            .map(|mut k| {
                // Release the full generated C source buffer once compiled; callers
                // that need content identity use `c_source_digest()`.
                k.c_source = String::new();
                k.cache_key = Some(key.clone());
                Arc::new(k)
            });
        let completed_waiter = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let prev = match &compiled {
                Ok(k) => guard.insert(key, CpuKernelCacheEntry::Ready(Arc::downgrade(k))),
                Err(_) => guard.remove(&key),
            };
            match prev {
                Some(CpuKernelCacheEntry::InFlight(w)) => Some(w),
                _ => None,
            }
        };
        if let Some(w) = completed_waiter {
            let (mu, cv) = &*w;
            let mut res = mu.lock().unwrap_or_else(|e| e.into_inner());
            *res = Some(compiled.clone());
            cv.notify_all();
        }
        compiled
    }

    /// Look up an already-loaded native CPU kernel in the process-wide weak
    /// cache without invoking `cc` or touching disk.
    pub fn lookup_cached(
        isa: CpuIsa,
        entry_name: &str,
        c_source_digest: [u8; 32],
    ) -> Option<std::sync::Arc<Self>> {
        let key: CpuKernelCacheKey = (isa, entry_name.to_owned(), c_source_digest);
        let guard = cpu_kernel_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match guard.get(&key) {
            Some(CpuKernelCacheEntry::Ready(weak)) => weak.upgrade(),
            _ => None,
        }
    }

    /// Compile `c_source` via the system C compiler (`cc`) into a native shared
    /// library and return its raw `.dylib`/`.so` bytes alongside the SHA-256
    /// digest of `c_source` for persistent disk caching.
    #[cfg(unix)]
    pub fn compile_to_shared_lib_bytes(
        _isa: CpuIsa,
        entry_name: &str,
        c_source: &str,
    ) -> Result<(Vec<u8>, [u8; 32]), String> {
        let digest = sha256_bytes(c_source.as_bytes());
        let (dylib_path, _warnings) = Self::invoke_cc_to_dylib(entry_name, c_source)?;
        let bytes = std::fs::read(&dylib_path).map_err(|e| {
            format!(
                "failed to read compiled shared library {}: {e}",
                dylib_path.display()
            )
        });
        let _ = std::fs::remove_file(&dylib_path);
        Ok((bytes?, digest))
    }

    #[cfg(not(unix))]
    pub fn compile_to_shared_lib_bytes(
        _isa: CpuIsa,
        _entry_name: &str,
        _c_source: &str,
    ) -> Result<(Vec<u8>, [u8; 32]), String> {
        Err("native shared-library compilation is only supported on Unix hosts".to_string())
    }

    /// Hydrate a natively compiled CPU kernel directly from cached `.dylib`/`.so`
    /// bytes via `dlopen`/`dlsym`, skipping `cc` completely. Deduplicates against
    /// the process-wide weak cache with single-flight coordination.
    #[cfg(unix)]
    pub fn load_from_shared_lib_bytes(
        isa: CpuIsa,
        entry_name: String,
        c_source_digest: [u8; 32],
        dylib_bytes: &[u8],
    ) -> Result<std::sync::Arc<Self>, String> {
        use std::sync::{Arc, Condvar, Mutex};

        let cache = cpu_kernel_cache();
        let key: CpuKernelCacheKey = (isa, entry_name.clone(), c_source_digest);

        let waiter = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            match guard.get(&key) {
                Some(CpuKernelCacheEntry::Ready(weak)) => {
                    if let Some(k) = weak.upgrade() {
                        return Ok(k);
                    }
                    let w: CpuKernelWaiter = Arc::new((Mutex::new(None), Condvar::new()));
                    guard.insert(key.clone(), CpuKernelCacheEntry::InFlight(Arc::clone(&w)));
                    None
                }
                Some(CpuKernelCacheEntry::InFlight(w)) => Some(Arc::clone(w)),
                None => {
                    let w: CpuKernelWaiter = Arc::new((Mutex::new(None), Condvar::new()));
                    guard.insert(key.clone(), CpuKernelCacheEntry::InFlight(Arc::clone(&w)));
                    None
                }
            }
        };

        if let Some(w) = waiter {
            let (mu, cv) = &*w;
            let mut res = mu.lock().unwrap_or_else(|e| e.into_inner());
            while res.is_none() {
                res = cv.wait(res).unwrap_or_else(|e| e.into_inner());
            }
            return res.clone().unwrap();
        }

        let loaded = Self::stage_and_open_dylib(isa, entry_name, c_source_digest, dylib_bytes)
            .map(|mut k| {
                k.cache_key = Some(key.clone());
                Arc::new(k)
            });

        let completed_waiter = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            let prev = match &loaded {
                Ok(k) => guard.insert(key, CpuKernelCacheEntry::Ready(Arc::downgrade(k))),
                Err(_) => guard.remove(&key),
            };
            match prev {
                Some(CpuKernelCacheEntry::InFlight(w)) => Some(w),
                _ => None,
            }
        };
        if let Some(w) = completed_waiter {
            let (mu, cv) = &*w;
            let mut res = mu.lock().unwrap_or_else(|e| e.into_inner());
            *res = Some(loaded.clone());
            cv.notify_all();
        }
        loaded
    }

    #[cfg(not(unix))]
    pub fn load_from_shared_lib_bytes(
        _isa: CpuIsa,
        _entry_name: String,
        _c_source_digest: [u8; 32],
        _dylib_bytes: &[u8],
    ) -> Result<std::sync::Arc<Self>, String> {
        Err("native dlopen loading is only supported on Unix hosts".to_string())
    }

    pub(super) fn compile_from_c_source(
        isa: CpuIsa,
        entry_name: String,
        c_source: String,
    ) -> Result<Self, String> {
        let digest = sha256_bytes(c_source.as_bytes());
        Self::compile_from_c_source_with_digest(isa, entry_name, c_source, digest)
    }

    #[cfg(unix)]
    fn next_temp_dylib_path(entry_name: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};

        static COMPILE_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = COMPILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        std::env::temp_dir().join(format!("seismic_cpu_{pid}_{seq}_{entry_name}.{ext}"))
    }

    #[cfg(unix)]
    fn invoke_cc_to_dylib(
        entry_name: &str,
        c_source: &str,
    ) -> Result<(std::path::PathBuf, String), String> {
        use std::process::Command;

        let dylib_path = Self::next_temp_dylib_path(entry_name);
        let c_path = dylib_path.with_extension("c");

        std::fs::write(&c_path, c_source)
            .map_err(|e| format!("failed to write C source {}: {e}", c_path.display()))?;

        let output = Command::new("cc")
            .args([
                "-std=c11",
                "-O2",
                "-fno-math-errno",
                "-march=native",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-Wno-unused-variable",
                "-Wno-unused-but-set-variable",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-o",
            ])
            .arg(&dylib_path)
            .arg(&c_path)
            .arg("-lm")
            .output();

        let _ = std::fs::remove_file(&c_path);

        let output = output.map_err(|e| format!("failed to invoke system C compiler `cc`: {e}"))?;
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        if !output.status.success() {
            let _ = std::fs::remove_file(&dylib_path);
            return Err(format!(
                "native C compilation failed (status {}):\n{stderr}",
                output.status
            ));
        }
        Ok((dylib_path, stderr))
    }

    #[cfg(unix)]
    fn stage_and_open_dylib(
        isa: CpuIsa,
        entry_name: String,
        c_source_digest: [u8; 32],
        dylib_bytes: &[u8],
    ) -> Result<Self, String> {
        let dylib_path = Self::next_temp_dylib_path(&entry_name);
        std::fs::write(&dylib_path, dylib_bytes).map_err(|e| {
            format!(
                "failed to stage cached shared library {}: {e}",
                dylib_path.display()
            )
        })?;
        Self::open_compiled_dylib(
            isa,
            entry_name,
            String::new(),
            c_source_digest,
            String::new(),
            dylib_path,
        )
    }

    #[cfg(unix)]
    fn compile_from_c_source_with_digest(
        isa: CpuIsa,
        entry_name: String,
        c_source: String,
        c_source_digest: [u8; 32],
    ) -> Result<Self, String> {
        let (dylib_path, stderr) = Self::invoke_cc_to_dylib(&entry_name, &c_source)?;
        Self::open_compiled_dylib(
            isa,
            entry_name,
            c_source,
            c_source_digest,
            stderr,
            dylib_path,
        )
    }

    #[cfg(unix)]
    fn open_compiled_dylib(
        isa: CpuIsa,
        entry_name: String,
        c_source: String,
        c_source_digest: [u8; 32],
        compiler_warnings: String,
        dylib_path: std::path::PathBuf,
    ) -> Result<Self, String> {
        use std::ffi::{CStr, CString};

        let path_cstr = CString::new(dylib_path.to_string_lossy().as_bytes())
            .map_err(|_| "dylib path contains interior NUL byte".to_string())?;
        #[cfg(target_os = "macos")]
        const RTLD_FLAGS: std::ffi::c_int = 0x2 | 0x4; // RTLD_NOW | RTLD_LOCAL
        #[cfg(not(target_os = "macos"))]
        const RTLD_FLAGS: std::ffi::c_int = 0x2; // RTLD_NOW | RTLD_LOCAL (0)

        unsafe extern "C" {
            fn dlopen(filename: *const std::ffi::c_char, flags: std::ffi::c_int) -> *mut std::ffi::c_void;
            fn dlsym(handle: *mut std::ffi::c_void, symbol: *const std::ffi::c_char) -> *mut std::ffi::c_void;
            fn dlclose(handle: *mut std::ffi::c_void) -> std::ffi::c_int;
            fn dlerror() -> *const std::ffi::c_char;
        }

        // SAFETY: Valid NUL-terminated path to the shared library on disk.
        let lib_handle = unsafe { dlopen(path_cstr.as_ptr(), RTLD_FLAGS) };
        if lib_handle.is_null() {
            let err = unsafe {
                let p = dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            let _ = std::fs::remove_file(&dylib_path);
            return Err(format!("dlopen({}) failed: {err}", dylib_path.display()));
        }

        let resolve = |name: &str| {
            let symbol = CString::new(name)
                .map_err(|_| "kernel symbol contains interior NUL byte".to_string())?;
            // SAFETY: The handle is open and the symbol name is NUL-terminated.
            let ptr = unsafe { dlsym(lib_handle, symbol.as_ptr()) };
            if ptr.is_null() {
                let err = unsafe {
                    let p = dlerror();
                    if p.is_null() {
                        "unknown dlsym error".to_string()
                    } else {
                        CStr::from_ptr(p).to_string_lossy().into_owned()
                    }
                };
                return Err(format!("dlsym({name}) failed: {err}"));
            }
            Ok(ptr)
        };
        let (sym_ptr, grid) = (|| {
            let entry = resolve(&entry_name)?;
            let grid = resolve(&format!("{entry_name}__grid"));
            let lanes = resolve(&format!("{entry_name}__lanes"));
            let grid = match (grid, lanes) {
                (Ok(grid), Ok(lanes)) => {
                    // SAFETY: a generated grid exports the matching dispatcher
                    // and a read-only uint32_t containing the packet width.
                    Some(unsafe {
                        (std::mem::transmute::<*mut std::ffi::c_void, CpuGridKernelFn>(grid),
                         *lanes.cast::<u32>())
                    })
                }
                // An archived external CTA has no private dispatcher.
                (Err(_), Err(_)) => None,
                (Err(error), _) | (_, Err(error)) => return Err(error),
            };
            Ok((entry, grid))
        })()
        .map_err(|err: String| {
            // SAFETY: Failure to resolve the ABI leaves no live kernel pointers.
            unsafe { dlclose(lib_handle) };
            let _ = std::fs::remove_file(&dylib_path);
            err
        })?;
        // SAFETY: the required CTA symbol implements CpuKernelFn.
        let entry: CpuKernelFn = unsafe { std::mem::transmute(sym_ptr) };
        Ok(Self {
            lib_handle,
            entry,
            grid,
            entry_name,
            isa,
            c_source,
            c_source_digest,
            compiler_warnings,
            dylib_path,
            cache_key: None,
        })
    }

    #[cfg(not(unix))]
    fn compile_from_c_source_with_digest(
        _isa: CpuIsa,
        _entry_name: String,
        _c_source: String,
        _c_source_digest: [u8; 32],
    ) -> Result<Self, String> {
        Err("native dlopen compilation is only supported on Unix hosts".to_string())
    }
}

impl Drop for CompiledCpuKernel {
    fn drop(&mut self) {
        if let Some(key) = self.cache_key.take() {
            let mut guard = cpu_kernel_cache()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if matches!(
                guard.get(&key),
                Some(CpuKernelCacheEntry::Ready(w)) if w.strong_count() == 0
            ) {
                guard.remove(&key);
            }
        }
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn dlclose(handle: *mut std::ffi::c_void) -> std::ffi::c_int;
            }
            if !self.lib_handle.is_null() {
                // SAFETY: Handle was returned by `dlopen` and has not been closed yet.
                unsafe {
                    dlclose(self.lib_handle);
                }
                self.lib_handle = std::ptr::null_mut();
            }
        }
        let _ = std::fs::remove_file(&self.dylib_path);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneAffine {
    /// Not yet defined (lattice bottom).
    Bot,
    /// Identical value across all active lanes (`stride == 0`).
    Uniform,
    /// Full-vector affine in lane index `l in 0..SEISMIC_LANES`:
    /// `val[l] = val[0] + stride * l` (with proven no-wrap for `u32`).
    Linear { stride: i64 },
    /// Half-vector (8-lane) affine for 16-lane ISAs (`SEISMIC_LANES == 16`):
    /// `val[l] = val[0] + stride * l` for `l in 0..8` and
    /// `val[l] = val[8] + stride * (l - 8)` for `l in 8..16`.
    HalfLinear8 { stride: i64 },
    /// Quad-group (4 groups of 4 identical lanes) affine for 16-lane ISAs (`SEISMIC_LANES == 16`):
    /// `val[l] = val[0] + stride * (l >> 2)` for `l in 0..16` (with proven no-wrap for `u32`).
    QuadLinear4 { stride: i64 },
    /// Half-vector (8-lane) packed 12-bit byte offset for 16-lane ISAs (`SEISMIC_LANES == 16`):
    /// `val[l] = val[0] + ((3 * l) >> 1)` for `l in 0..8` (`0,1,3,4,6,7,9,10`) and
    /// `val[l] = val[8] + ((3 * (l - 8)) >> 1)` for `l in 8..16`, with proven no-wrap.
    HalfLinear8Stride3Div2,
    /// Arbitrary / unknown per-lane value (lattice top).
    Unknown,
}

impl LaneAffine {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bot, x) | (x, Self::Bot) => x,
            (a, b) if a == b => a,
            _ => Self::Unknown,
        }
    }

    fn add_u64(self, other: Self) -> Self {
        match (self, other) {
            (Self::Bot, _) | (_, Self::Bot) => Self::Bot,
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Uniform, x) | (x, Self::Uniform) => x,
            (Self::QuadLinear4 { stride: a }, Self::QuadLinear4 { stride: b }) => {
                match a.checked_add(b) {
                    Some(0) => Self::Uniform,
                    Some(s) => Self::QuadLinear4 { stride: s },
                    None => Self::Unknown,
                }
            }
            (Self::QuadLinear4 { .. }, _) | (_, Self::QuadLinear4 { .. }) => Self::Unknown,
            (Self::HalfLinear8 { stride: 0 }, Self::HalfLinear8Stride3Div2)
            | (Self::HalfLinear8Stride3Div2, Self::HalfLinear8 { stride: 0 }) => {
                Self::HalfLinear8Stride3Div2
            }
            (Self::HalfLinear8Stride3Div2, _) | (_, Self::HalfLinear8Stride3Div2) => Self::Unknown,
            (Self::Linear { stride: a }, Self::Linear { stride: b }) => {
                match a.checked_add(b) {
                    Some(0) => Self::Uniform,
                    Some(s) => Self::Linear { stride: s },
                    None => Self::Unknown,
                }
            }
            (Self::HalfLinear8 { stride: a }, Self::HalfLinear8 { stride: b })
            | (Self::HalfLinear8 { stride: a }, Self::Linear { stride: b })
            | (Self::Linear { stride: a }, Self::HalfLinear8 { stride: b }) => {
                match a.checked_add(b) {
                    Some(s) => Self::HalfLinear8 { stride: s },
                    None => Self::Unknown,
                }
            }
        }
    }
}

#[derive(Default)]
struct RegAnalysis {
    u16_masked: Vec<bool>,
    u32_masked: Vec<bool>,
    s32_masked: Vec<bool>,
    u64_masked: Vec<bool>,
    f32_masked: Vec<bool>,
    f16x2_masked: Vec<bool>,
    bf16x2_masked: Vec<bool>,
    u16_uniform: Vec<bool>,
    u32_uniform: Vec<bool>,
    s32_uniform: Vec<bool>,
    u64_uniform: Vec<bool>,
    f32_uniform: Vec<bool>,
    f16x2_uniform: Vec<bool>,
    /// Sound static proof that every byte of `u32_r` has bit 7 == 0 (values in `[0, 127]`),
    /// where unsigned `u8` and signed `i8` agree bit-for-bit (enabling single-instruction
    /// AVX-512 VNNI `_mm512_dpbusd_epi32` and NEON `vdotq_s32`).
    u32_byte_msb_zero: Vec<bool>,
    /// Static affine-lane provenance for `u32` registers (proven no-wrap within the affine group).
    u32_affine: Vec<LaneAffine>,
    /// Static affine-lane provenance for `u64` registers.
    u64_affine: Vec<LaneAffine>,
    /// For a non-uniform, non-statically-affine `u64` register `r` defined as
    /// `root + uniform_delta` (or `r == root`), maps `r -> Some(root)` when `root`
    /// is single-def and used by one or more `LdGlobalU32` with uniform offset,
    /// allowing the 512-bit contiguity check to be hoisted ONCE at `root`'s definition.
    u64_contig4_root: Vec<Option<u32>>,
    /// Set of `root` `u64` registers that should emit `uint8_t u64_{root}_c4 = sv_check_contig4_u64(...)`
    /// once at their definition.
    u64_emit_contig4: Vec<bool>,
}

impl RegAnalysis {
    fn analyze(s: &CpuState, ops: &[CpuOp]) -> Self {
        let mut u16_w = vec![0u32; s.u16_cnt as usize];
        let mut u32_w = vec![0u32; s.u32_cnt as usize];
        let mut s32_w = vec![0u32; s.s32_cnt as usize];
        let mut u64_w = vec![0u32; s.u64_cnt as usize];
        let mut f32_w = vec![0u32; s.f32_cnt as usize];
        let mut f16x2_w = vec![0u32; s.f16x2_cnt as usize];
        let mut bf16x2_w = vec![0u32; s.bf16x2_cnt as usize];

        let mut u16_m = vec![false; s.u16_cnt as usize];
        let mut u32_m = vec![false; s.u32_cnt as usize];
        let mut s32_m = vec![false; s.s32_cnt as usize];
        let mut u64_m = vec![false; s.u64_cnt as usize];
        let mut f32_m = vec![false; s.f32_cnt as usize];
        let mut f16x2_m = vec![false; s.f16x2_cnt as usize];
        let mut bf16x2_m = vec![false; s.bf16x2_cnt as usize];

        #[allow(clippy::too_many_arguments)]
        fn walk(
            ops: &[CpuOp],
            u16_w: &mut [u32],
            u32_w: &mut [u32],
            s32_w: &mut [u32],
            u64_w: &mut [u32],
            f32_w: &mut [u32],
            f16x2_w: &mut [u32],
            bf16x2_w: &mut [u32],
            u16_m: &mut [bool],
            u32_m: &mut [bool],
            s32_m: &mut [bool],
            u64_m: &mut [bool],
            f32_m: &mut [bool],
            f16x2_m: &mut [bool],
            bf16x2_m: &mut [bool],
        ) {
            for op in ops {
                match op {
                    CpuOp::LoadBufBase { dst, .. }
                    | CpuOp::LoadParamU64 { dst, .. }
                    | CpuOp::ConstU64 { dst, .. }
                    | CpuOp::SubU64 { dst, .. }
                    | CpuOp::MulU64 { dst, .. }
                    | CpuOp::ShrU64 { dst, .. }
                    | CpuOp::DivU64 { dst, .. }
                    | CpuOp::RemU64 { dst, .. }
                    | CpuOp::MulWideU32 { dst, .. }
                    | CpuOp::CvtU32ToU64 { dst, .. }
                    | CpuOp::AddBaseU64 { dst, .. }
                    | CpuOp::LoadAcquireU64 { dst, .. } => u64_w[dst.0 as usize] += 1,
                    CpuOp::MovU64 { dst, .. } => {
                        u64_w[dst.0 as usize] += 1;
                        u64_m[dst.0 as usize] = true;
                    }
                    CpuOp::LoadParamU32 { dst, .. }
                    | CpuOp::LdConstTableU32 { dst, .. }
                    | CpuOp::ConstU32 { dst, .. }
                    | CpuOp::AddU32 { dst, .. }
                    | CpuOp::SubU32 { dst, .. }
                    | CpuOp::MulU32 { dst, .. }
                    | CpuOp::ShlU32 { dst, .. }
                    | CpuOp::ShrU32 { dst, .. }
                    | CpuOp::ShrI32 { dst, .. }
                    | CpuOp::AndU32 { dst, .. }
                    | CpuOp::OrU32 { dst, .. }
                    | CpuOp::XorU32 { dst, .. }
                    | CpuOp::NotU32 { dst, .. }
                    | CpuOp::DivU32 { dst, .. }
                    | CpuOp::RemU32 { dst, .. }
                    | CpuOp::RemU64U32 { dst, .. }
                    | CpuOp::Lop3U32 { dst, .. }
                    | CpuOp::PrmtU32 { dst, .. }
                    | CpuOp::MinU32 { dst, .. }
                    | CpuOp::MaxU32 { dst, .. }
                    | CpuOp::MinI32 { dst, .. }
                    | CpuOp::MaxI32 { dst, .. }
                    | CpuOp::CvtU64ToU32 { dst, .. }
                    | CpuOp::BitcastF32ToU32 { dst, .. }
                    | CpuOp::BitcastS32ToU32 { dst, .. }
                    | CpuOp::SelpU32 { dst, .. }
                    | CpuOp::LdGlobalU8 { dst, .. }
                    | CpuOp::LdGlobalU16Zext { dst, .. }
                    | CpuOp::LdGlobalU32 { dst, .. }
                    | CpuOp::SharedAlloc { dst, .. }
                    | CpuOp::LdSharedU32 { dst, .. }
                    | CpuOp::LoadAcquireU32 { dst, .. }
                    | CpuOp::AtomicRmwU32 { dst, .. }
                    | CpuOp::TidX { dst }
                    | CpuOp::CtaIdX { dst }
                    | CpuOp::CtaIdY { dst }
                    | CpuOp::CtaIdZ { dst } => u32_w[dst.0 as usize] += 1,
                    CpuOp::MovU32 { dst, .. } => {
                        u32_w[dst.0 as usize] += 1;
                        u32_m[dst.0 as usize] = true;
                    }
                    CpuOp::LdGlobalV4U32 { dst, .. } => {
                        for d in dst {
                            u32_w[d.0 as usize] += 1;
                        }
                    }
                    CpuOp::QuantizeSubblockI8 {
                        dst_q4,
                        dst_scale,
                        dst_x_sum,
                        ..
                    } => {
                        for d in dst_q4 {
                            u32_w[d.0 as usize] += 1;
                        }
                        f32_w[dst_scale.0 as usize] += 1;
                        if let Some(xs) = dst_x_sum {
                            f32_w[xs.0 as usize] += 1;
                        }
                    }
                    CpuOp::ConstS32 { dst, .. }
                    | CpuOp::CvtF32ToS32Rz { dst, .. }
                    | CpuOp::PackedDot { dst, .. }
                    | CpuOp::AddS32 { dst, .. } => s32_w[dst.0 as usize] += 1,
                    CpuOp::LoadParamF32 { dst, .. }
                    | CpuOp::ConstF32 { dst, .. }
                    | CpuOp::AddF32 { dst, .. }
                    | CpuOp::MulF32 { dst, .. }
                    | CpuOp::FmaF32 { dst, .. }
                    | CpuOp::MaxF32 { dst, .. }
                    | CpuOp::Exp2F32 { dst, .. }
                    | CpuOp::ExpF32 { dst, .. }
                    | CpuOp::LogF32 { dst, .. }
                    | CpuOp::CosF32 { dst, .. }
                    | CpuOp::SinF32 { dst, .. }
                    | CpuOp::RsqrtF32 { dst, .. }
                    | CpuOp::SqrtF32 { dst, .. }
                    | CpuOp::DivF32 { dst, .. }
                    | CpuOp::CvtF16ToF32 { dst, .. }
                    | CpuOp::CvtBF16ToF32 { dst, .. }
                    | CpuOp::CvtS32ToF32 { dst, .. }
                    | CpuOp::BitcastU32ToF32 { dst, .. }
                    | CpuOp::F16x2SumToF32 { dst, .. }
                    | CpuOp::SelpF32 { dst, .. }
                    | CpuOp::LdGlobalF32 { dst, .. }
                    | CpuOp::LdSharedF32 { dst, .. } => f32_w[dst.0 as usize] += 1,
                    CpuOp::MovF32 { dst, .. } => {
                        f32_w[dst.0 as usize] += 1;
                        f32_m[dst.0 as usize] = true;
                    }
                    CpuOp::ShflBflyF32 { dst, val, .. } | CpuOp::ShflIdxF32 { dst, val, .. } => {
                        f32_w[dst.0 as usize] += 1;
                        f32_m[val.0 as usize] = true;
                    }
                    CpuOp::CvtF32ToF16 { dst, .. }
                    | CpuOp::CvtF32ToBF16 { dst, .. }
                    | CpuOp::LdGlobalU16 { dst, .. }
                    | CpuOp::LdSharedU16 { dst, .. } => u16_w[dst.0 as usize] += 1,
                    CpuOp::BitcastU32ToF16x2 { dst, .. } | CpuOp::FmaF16x2 { dst, .. } => {
                        f16x2_w[dst.0 as usize] += 1;
                    }
                    CpuOp::MovF16x2 { dst, .. } => {
                        f16x2_w[dst.0 as usize] += 1;
                        f16x2_m[dst.0 as usize] = true;
                    }
                    CpuOp::BitcastU32ToBF16x2 { dst, .. } | CpuOp::FmaBF16x2 { dst, .. } => {
                        bf16x2_w[dst.0 as usize] += 1;
                    }
                    CpuOp::ExecutionModeScope { body_ops, .. } => {
                        walk(
                            body_ops, u16_w, u32_w, s32_w, u64_w, f32_w, f16x2_w, bf16x2_w, u16_m,
                            u32_m, s32_m, u64_m, f32_m, f16x2_m, bf16x2_m,
                        );
                    }
                    CpuOp::IfElse {
                        then_ops, else_ops, ..
                    } => {
                        walk(
                            then_ops, u16_w, u32_w, s32_w, u64_w, f32_w, f16x2_w, bf16x2_w, u16_m,
                            u32_m, s32_m, u64_m, f32_m, f16x2_m, bf16x2_m,
                        );
                        walk(
                            else_ops, u16_w, u32_w, s32_w, u64_w, f32_w, f16x2_w, bf16x2_w, u16_m,
                            u32_m, s32_m, u64_m, f32_m, f16x2_m, bf16x2_m,
                        );
                    }
                    CpuOp::ForU32 {
                        iter_reg, body_ops, ..
                    } => {
                        u32_w[iter_reg.0 as usize] += 2;
                        u32_m[iter_reg.0 as usize] = true;
                        walk(
                            body_ops, u16_w, u32_w, s32_w, u64_w, f32_w, f16x2_w, bf16x2_w, u16_m,
                            u32_m, s32_m, u64_m, f32_m, f16x2_m, bf16x2_m,
                        );
                    }
                    CpuOp::While {
                        cond_ops, body_ops, ..
                    } => {
                        walk(
                            cond_ops, u16_w, u32_w, s32_w, u64_w, f32_w, f16x2_w, bf16x2_w, u16_m,
                            u32_m, s32_m, u64_m, f32_m, f16x2_m, bf16x2_m,
                        );
                        walk(
                            body_ops, u16_w, u32_w, s32_w, u64_w, f32_w, f16x2_w, bf16x2_w, u16_m,
                            u32_m, s32_m, u64_m, f32_m, f16x2_m, bf16x2_m,
                        );
                    }
                    CpuOp::MmaMapElementsF32 {
                        row_var,
                        col_var,
                        val_var,
                        body_ops,
                        ..
                    } => {
                        u32_m[row_var.0 as usize] = true;
                        u32_m[col_var.0 as usize] = true;
                        f32_m[val_var.0 as usize] = true;
                        walk(
                            body_ops, u16_w, u32_w, s32_w, u64_w, f32_w, f16x2_w, bf16x2_w, u16_m,
                            u32_m, s32_m, u64_m, f32_m, f16x2_m, bf16x2_m,
                        );
                    }
                    _ => {}
                }
            }
        }

        walk(
            ops,
            &mut u16_w,
            &mut u32_w,
            &mut s32_w,
            &mut u64_w,
            &mut f32_w,
            &mut f16x2_w,
            &mut bf16x2_w,
            &mut u16_m,
            &mut u32_m,
            &mut s32_m,
            &mut u64_m,
            &mut f32_m,
            &mut f16x2_m,
            &mut bf16x2_m,
        );

        for (m, &w) in u16_m.iter_mut().zip(&u16_w) {
            if w > 1 {
                *m = true;
            }
        }
        for (m, &w) in u32_m.iter_mut().zip(&u32_w) {
            if w > 1 {
                *m = true;
            }
        }
        for (m, &w) in s32_m.iter_mut().zip(&s32_w) {
            if w > 1 {
                *m = true;
            }
        }
        for (m, &w) in u64_m.iter_mut().zip(&u64_w) {
            if w > 1 {
                *m = true;
            }
        }
        for (m, &w) in f32_m.iter_mut().zip(&f32_w) {
            if w > 1 {
                *m = true;
            }
        }
        for (m, &w) in f16x2_m.iter_mut().zip(&f16x2_w) {
            if w > 1 {
                *m = true;
            }
        }
        for (m, &w) in bf16x2_m.iter_mut().zip(&bf16x2_w) {
            if w > 1 {
                *m = true;
            }
        }

        // Sound 2-pass forward uniformity analysis: a register is uniform iff
        // every write to it occurs outside divergent control flow (where lane 0
        // is always active whenever `active != 0`) and produces a uniform value
        // (including `MovU32`/`MovU64` cells written inside uniform `IfElse`,
        // such as `eval_sym_expr_u64` `CeilDiv` arena-offset alignment).
        let mut u16_u = vec![false; s.u16_cnt as usize];
        let mut u32_u = vec![false; s.u32_cnt as usize];
        let mut s32_u = vec![false; s.s32_cnt as usize];
        let mut u64_u = vec![false; s.u64_cnt as usize];
        let mut f32_u = vec![false; s.f32_cnt as usize];
        let mut f16x2_u = vec![false; s.f16x2_cnt as usize];
        let mut pred_u = vec![false; s.pred_cnt as usize];

        let mut u16_poison = vec![false; s.u16_cnt as usize];
        let mut u32_poison = vec![false; s.u32_cnt as usize];
        let mut s32_poison = vec![false; s.s32_cnt as usize];
        let mut u64_poison = vec![false; s.u64_cnt as usize];
        let mut f32_poison = vec![false; s.f32_cnt as usize];
        let mut f16x2_poison = vec![false; s.f16x2_cnt as usize];
        let mut pred_poison = vec![false; s.pred_cnt as usize];

        #[inline]
        fn mark_u(dst: usize, ok: bool, u: &mut [bool], poison: &mut [bool]) {
            if ok && !poison[dst] {
                u[dst] = true;
            } else {
                poison[dst] = true;
                u[dst] = false;
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn walk_uniform(
            ops: &[CpuOp],
            divergent: bool,
            u16_u: &mut [bool],
            u32_u: &mut [bool],
            s32_u: &mut [bool],
            u64_u: &mut [bool],
            f32_u: &mut [bool],
            f16x2_u: &mut [bool],
            pred_u: &mut [bool],
            u16_p: &mut [bool],
            u32_p: &mut [bool],
            s32_p: &mut [bool],
            u64_p: &mut [bool],
            f32_p: &mut [bool],
            f16x2_p: &mut [bool],
            pred_p: &mut [bool],
        ) {
            for op in ops {
                match op {
                    CpuOp::LoadBufBase { dst, .. }
                    | CpuOp::LoadParamU64 { dst, .. }
                    | CpuOp::ConstU64 { dst, .. } => {
                        mark_u(dst.0 as usize, !divergent, u64_u, u64_p);
                    }
                    CpuOp::MovU64 { dst, src } => {
                        let ok = !divergent && u64_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, u64_u, u64_p);
                    }
                    CpuOp::SubU64 { dst, a, b }
                    | CpuOp::MulU64 { dst, a, b }
                    | CpuOp::DivU64 { dst, a, b }
                    | CpuOp::RemU64 { dst, a, b } => {
                        let ok = !divergent && u64_u[a.0 as usize] && u64_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, u64_u, u64_p);
                    }
                    CpuOp::ShrU64 { dst, a, shift } => {
                        let ok = !divergent && u64_u[a.0 as usize] && u32_u[shift.0 as usize];
                        mark_u(dst.0 as usize, ok, u64_u, u64_p);
                    }
                    CpuOp::MulWideU32 { dst, a, b } => {
                        let ok = !divergent && u32_u[a.0 as usize] && u32_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, u64_u, u64_p);
                    }
                    CpuOp::CvtU32ToU64 { dst, src } => {
                        let ok = !divergent && u32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, u64_u, u64_p);
                    }
                    CpuOp::AddBaseU64 { dst, base, delta } => {
                        let ok = !divergent && u64_u[base.0 as usize] && u64_u[delta.0 as usize];
                        mark_u(dst.0 as usize, ok, u64_u, u64_p);
                    }
                    CpuOp::LoadAcquireU64 { dst, .. } => {
                        mark_u(dst.0 as usize, false, u64_u, u64_p);
                    }
                    CpuOp::LoadParamU32 { dst, .. }
                    | CpuOp::ConstU32 { dst, .. }
                    | CpuOp::CtaIdX { dst }
                    | CpuOp::CtaIdY { dst }
                    | CpuOp::CtaIdZ { dst }
                    | CpuOp::SharedAlloc { dst, .. } => {
                        mark_u(dst.0 as usize, !divergent, u32_u, u32_p);
                    }
                    CpuOp::TidX { dst }
                    | CpuOp::LoadAcquireU32 { dst, .. }
                    | CpuOp::LdConstTableU32 { dst, .. }
                    | CpuOp::AtomicRmwU32 { dst, .. }
                    | CpuOp::PrmtU32 { dst, .. } => {
                        mark_u(dst.0 as usize, false, u32_u, u32_p);
                    }
                    CpuOp::LdSharedU32 { dst, smem_offset } => {
                        let ok = !divergent && u32_u[smem_offset.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::BitcastF32ToU32 { dst, src } => {
                        let ok = !divergent && f32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::BitcastS32ToU32 { dst, src } => {
                        let ok = !divergent && s32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::ConstS32 { dst, .. } => {
                        mark_u(dst.0 as usize, !divergent, s32_u, s32_p);
                    }
                    CpuOp::CvtF32ToS32Rz { dst, src } => {
                        let ok = !divergent && f32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, s32_u, s32_p);
                    }
                    CpuOp::PackedDot { dst, a, b, acc, .. } => {
                        let ok = !divergent
                            && u32_u[a.0 as usize]
                            && u32_u[b.0 as usize]
                            && s32_u[acc.0 as usize];
                        mark_u(dst.0 as usize, ok, s32_u, s32_p);
                    }
                    CpuOp::AddS32 { dst, a, b } => {
                        let ok = !divergent && s32_u[a.0 as usize] && s32_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, s32_u, s32_p);
                    }
                    CpuOp::MovU32 { dst, src } => {
                        let ok = !divergent && u32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::AddU32 { dst, a, b }
                    | CpuOp::SubU32 { dst, a, b }
                    | CpuOp::MulU32 { dst, a, b }
                    | CpuOp::AndU32 { dst, a, b }
                    | CpuOp::OrU32 { dst, a, b }
                    | CpuOp::XorU32 { dst, a, b }
                    | CpuOp::DivU32 { dst, a, b }
                    | CpuOp::RemU32 { dst, a, b }
                    | CpuOp::MinU32 { dst, a, b }
                    | CpuOp::MaxU32 { dst, a, b }
                    | CpuOp::MinI32 { dst, a, b }
                    | CpuOp::MaxI32 { dst, a, b } => {
                        let ok = !divergent && u32_u[a.0 as usize] && u32_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::ShlU32 { dst, a, shift }
                    | CpuOp::ShrU32 { dst, a, shift }
                    | CpuOp::ShrI32 { dst, a, shift } => {
                        let ok = !divergent && u32_u[a.0 as usize] && u32_u[shift.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::NotU32 { dst, a } => {
                        let ok = !divergent && u32_u[a.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::Lop3U32 { dst, a, b, c, .. } => {
                        let ok = !divergent
                            && u32_u[a.0 as usize]
                            && u32_u[b.0 as usize]
                            && u32_u[c.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::SelpU32 { dst, t, f, pred } => {
                        let ok = !divergent
                            && u32_u[t.0 as usize]
                            && u32_u[f.0 as usize]
                            && pred_u[pred.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::CvtU64ToU32 { dst, src } => {
                        let ok = !divergent && u64_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::RemU64U32 { dst, lhs, .. } => {
                        let ok = !divergent && u64_u[lhs.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::LdGlobalU32 {
                        dst,
                        base,
                        byte_offset,
                        ..
                    }
                    | CpuOp::LdGlobalU8 {
                        dst,
                        base,
                        byte_offset,
                    }
                    | CpuOp::LdGlobalU16Zext {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        let ok = !divergent
                            && u64_u[base.0 as usize]
                            && u32_u[byte_offset.0 as usize];
                        mark_u(dst.0 as usize, ok, u32_u, u32_p);
                    }
                    CpuOp::LdGlobalV4U32 {
                        dst,
                        base,
                        byte_offset,
                        ..
                    } => {
                        let ok = !divergent
                            && u64_u[base.0 as usize]
                            && u32_u[byte_offset.0 as usize];
                        for d in dst {
                            mark_u(d.0 as usize, ok, u32_u, u32_p);
                        }
                    }
                    CpuOp::QuantizeSubblockI8 {
                        x_base,
                        x_byte_off,
                        dst_q4,
                        dst_scale,
                        dst_x_sum,
                        ..
                    } => {
                        let ok = !divergent
                            && u64_u[x_base.0 as usize]
                            && u32_u[x_byte_off.0 as usize];
                        for d in dst_q4 {
                            mark_u(d.0 as usize, ok, u32_u, u32_p);
                        }
                        mark_u(dst_scale.0 as usize, ok, f32_u, f32_p);
                        if let Some(xs) = dst_x_sum {
                            mark_u(xs.0 as usize, ok, f32_u, f32_p);
                        }
                    }
                    CpuOp::LdGlobalU16 {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        let ok = !divergent
                            && u64_u[base.0 as usize]
                            && u32_u[byte_offset.0 as usize];
                        mark_u(dst.0 as usize, ok, u16_u, u16_p);
                    }
                    CpuOp::LdSharedU16 { dst, .. }
                    | CpuOp::CvtF32ToF16 { dst, .. }
                    | CpuOp::CvtF32ToBF16 { dst, .. } => {
                        mark_u(dst.0 as usize, false, u16_u, u16_p);
                    }
                    CpuOp::BitcastU32ToF16x2 { dst, src } => {
                        let ok = !divergent && u32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, f16x2_u, f16x2_p);
                    }
                    CpuOp::MovF16x2 { dst, src } => {
                        let ok = !divergent && f16x2_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, f16x2_u, f16x2_p);
                    }
                    CpuOp::FmaF16x2 { dst, .. } => {
                        mark_u(dst.0 as usize, false, f16x2_u, f16x2_p);
                    }
                    CpuOp::ConstF32 { dst, .. } | CpuOp::LoadParamF32 { dst, .. } => {
                        mark_u(dst.0 as usize, !divergent, f32_u, f32_p);
                    }
                    CpuOp::MovF32 { dst, src } => {
                        let ok = !divergent && f32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::AddF32 { dst, a, b }
                    | CpuOp::MulF32 { dst, a, b }
                    | CpuOp::MaxF32 { dst, a, b }
                    | CpuOp::DivF32 { dst, a, b } => {
                        let ok = !divergent && f32_u[a.0 as usize] && f32_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::FmaF32 { dst, a, b, c } => {
                        let ok = !divergent
                            && f32_u[a.0 as usize]
                            && f32_u[b.0 as usize]
                            && f32_u[c.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::CvtF16ToF32 { dst, src } | CpuOp::CvtBF16ToF32 { dst, src } => {
                        let ok = !divergent && u16_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::BitcastU32ToF32 { dst, src } => {
                        let ok = !divergent && u32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::F16x2SumToF32 { dst, src } => {
                        let ok = !divergent && f16x2_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::LdGlobalF32 {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        let ok = !divergent
                            && u64_u[base.0 as usize]
                            && u32_u[byte_offset.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::SelpF32 { dst, t, f, pred } => {
                        let ok = !divergent
                            && f32_u[t.0 as usize]
                            && f32_u[f.0 as usize]
                            && pred_u[pred.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::CvtS32ToF32 { dst, src } => {
                        let ok = !divergent && s32_u[src.0 as usize];
                        mark_u(dst.0 as usize, ok, f32_u, f32_p);
                    }
                    CpuOp::Exp2F32 { dst, .. }
                    | CpuOp::ExpF32 { dst, .. }
                    | CpuOp::LogF32 { dst, .. }
                    | CpuOp::CosF32 { dst, .. }
                    | CpuOp::SinF32 { dst, .. }
                    | CpuOp::RsqrtF32 { dst, .. }
                    | CpuOp::SqrtF32 { dst, .. }
                    | CpuOp::LdSharedF32 { dst, .. }
                    | CpuOp::ShflBflyF32 { dst, .. }
                    | CpuOp::ShflIdxF32 { dst, .. } => {
                        mark_u(dst.0 as usize, false, f32_u, f32_p);
                    }
                    CpuOp::ConstPred { dst, .. } => {
                        mark_u(dst.0 as usize, !divergent, pred_u, pred_p);
                    }
                    CpuOp::CmpU32 { dst, a, b, .. } => {
                        let ok = !divergent && u32_u[a.0 as usize] && u32_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, pred_u, pred_p);
                    }
                    CpuOp::CmpU64 { dst, a, b, .. } => {
                        let ok = !divergent && u64_u[a.0 as usize] && u64_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, pred_u, pred_p);
                    }
                    CpuOp::AndPred { dst, a, b } => {
                        let ok = !divergent && pred_u[a.0 as usize] && pred_u[b.0 as usize];
                        mark_u(dst.0 as usize, ok, pred_u, pred_p);
                    }
                    CpuOp::ExecutionModeScope { body_ops, .. } => {
                        walk_uniform(
                            body_ops, divergent, u16_u, u32_u, s32_u, u64_u, f32_u, f16x2_u,
                            pred_u, u16_p, u32_p, s32_p, u64_p, f32_p, f16x2_p, pred_p,
                        );
                    }
                    CpuOp::IfElse {
                        pred,
                        then_ops,
                        else_ops,
                    } => {
                        let sub_div = divergent || !pred_u[pred.0 as usize];
                        walk_uniform(
                            then_ops, sub_div, u16_u, u32_u, s32_u, u64_u, f32_u, f16x2_u, pred_u,
                            u16_p, u32_p, s32_p, u64_p, f32_p, f16x2_p, pred_p,
                        );
                        walk_uniform(
                            else_ops, sub_div, u16_u, u32_u, s32_u, u64_u, f32_u, f16x2_u, pred_u,
                            u16_p, u32_p, s32_p, u64_p, f32_p, f16x2_p, pred_p,
                        );
                    }
                    CpuOp::ForU32 {
                        iter_reg,
                        init,
                        limit,
                        step,
                        body_ops,
                        ..
                    } => {
                        let is_unif = !divergent
                            && u32_u[init.0 as usize]
                            && u32_u[limit.0 as usize]
                            && u32_u[step.0 as usize];
                        mark_u(iter_reg.0 as usize, is_unif, u32_u, u32_p);
                        walk_uniform(
                            body_ops, !is_unif, u16_u, u32_u, s32_u, u64_u, f32_u, f16x2_u, pred_u,
                            u16_p, u32_p, s32_p, u64_p, f32_p, f16x2_p, pred_p,
                        );
                    }
                    CpuOp::While {
                        cond_ops, body_ops, ..
                    } => {
                        walk_uniform(
                            cond_ops, true, u16_u, u32_u, s32_u, u64_u, f32_u, f16x2_u, pred_u,
                            u16_p, u32_p, s32_p, u64_p, f32_p, f16x2_p, pred_p,
                        );
                        walk_uniform(
                            body_ops, true, u16_u, u32_u, s32_u, u64_u, f32_u, f16x2_u, pred_u,
                            u16_p, u32_p, s32_p, u64_p, f32_p, f16x2_p, pred_p,
                        );
                    }
                    CpuOp::MmaMapElementsF32 {
                        row_var,
                        col_var,
                        val_var,
                        body_ops,
                        ..
                    } => {
                        mark_u(row_var.0 as usize, false, u32_u, u32_p);
                        mark_u(col_var.0 as usize, false, u32_u, u32_p);
                        mark_u(val_var.0 as usize, false, f32_u, f32_p);
                        walk_uniform(
                            body_ops, true, u16_u, u32_u, s32_u, u64_u, f32_u, f16x2_u, pred_u,
                            u16_p, u32_p, s32_p, u64_p, f32_p, f16x2_p, pred_p,
                        );
                    }
                    _ => {}
                }
            }
        }

        // Run uniformity dataflow to a true fixed point so loop-carried values
        // of arbitrary dependency depth never retain stale uniformity facts.
        loop {
            let prev = (
                u16_u.clone(),
                u32_u.clone(),
                s32_u.clone(),
                u64_u.clone(),
                f32_u.clone(),
                f16x2_u.clone(),
                pred_u.clone(),
                u16_poison.clone(),
                u32_poison.clone(),
                s32_poison.clone(),
                u64_poison.clone(),
                f32_poison.clone(),
                f16x2_poison.clone(),
                pred_poison.clone(),
            );
            // After a lane exit a nonempty packet need not contain lane 0.
            // Only the single-worker case retains the scalarization proof.
            walk_uniform(
                ops,
                s.verifier.has_lane_exit() && !s.meta.is_some_and(|m| m.block_threads == 1),
                &mut u16_u,
                &mut u32_u,
                &mut s32_u,
                &mut u64_u,
                &mut f32_u,
                &mut f16x2_u,
                &mut pred_u,
                &mut u16_poison,
                &mut u32_poison,
                &mut s32_poison,
                &mut u64_poison,
                &mut f32_poison,
                &mut f16x2_poison,
                &mut pred_poison,
            );
            if prev.0 == u16_u
                && prev.1 == u32_u
                && prev.2 == s32_u
                && prev.3 == u64_u
                && prev.4 == f32_u
                && prev.5 == f16x2_u
                && prev.6 == pred_u
                && prev.7 == u16_poison
                && prev.8 == u32_poison
                && prev.9 == s32_poison
                && prev.10 == u64_poison
                && prev.11 == f32_poison
                && prev.12 == f16x2_poison
                && prev.13 == pred_poison
            {
                break;
            }
        }

        // Sound static proof that every byte of a `u32` register has bit 7 == 0 (`[0, 127]`).
        let mut u32_msb0 = vec![false; s.u32_cnt as usize];
        let mut u32_msb0_poison = vec![false; s.u32_cnt as usize];
        fn walk_msb0(ops: &[CpuOp], msb0: &mut [bool], poison: &mut [bool]) {
            for op in ops {
                match op {
                    CpuOp::ConstU32 { dst, val } => {
                        mark_u(dst.0 as usize, (*val & 0x8080_8080u32) == 0, msb0, poison);
                    }
                    CpuOp::MovU32 { dst, src } => {
                        mark_u(dst.0 as usize, msb0[src.0 as usize], msb0, poison);
                    }
                    CpuOp::AndU32 { dst, a, b } => {
                        mark_u(
                            dst.0 as usize,
                            msb0[a.0 as usize] || msb0[b.0 as usize],
                            msb0,
                            poison,
                        );
                    }
                    CpuOp::OrU32 { dst, a, b } | CpuOp::XorU32 { dst, a, b } => {
                        mark_u(
                            dst.0 as usize,
                            msb0[a.0 as usize] && msb0[b.0 as usize],
                            msb0,
                            poison,
                        );
                    }
                    CpuOp::LoadParamU32 { dst, .. }
                    | CpuOp::AddU32 { dst, .. }
                    | CpuOp::SubU32 { dst, .. }
                    | CpuOp::MulU32 { dst, .. }
                    | CpuOp::ShlU32 { dst, .. }
                    | CpuOp::ShrU32 { dst, .. }
                    | CpuOp::ShrI32 { dst, .. }
                    | CpuOp::NotU32 { dst, .. }
                    | CpuOp::DivU32 { dst, .. }
                    | CpuOp::RemU32 { dst, .. }
                    | CpuOp::RemU64U32 { dst, .. }
                    | CpuOp::Lop3U32 { dst, .. }
                    | CpuOp::PrmtU32 { dst, .. }
                    | CpuOp::MinU32 { dst, .. }
                    | CpuOp::MaxU32 { dst, .. }
                    | CpuOp::MinI32 { dst, .. }
                    | CpuOp::MaxI32 { dst, .. }
                    | CpuOp::CvtU64ToU32 { dst, .. }
                    | CpuOp::BitcastF32ToU32 { dst, .. }
                    | CpuOp::BitcastS32ToU32 { dst, .. }
                    | CpuOp::SelpU32 { dst, .. }
                    | CpuOp::LdGlobalU8 { dst, .. }
                    | CpuOp::LdGlobalU16Zext { dst, .. }
                    | CpuOp::LdGlobalU32 { dst, .. }
                    | CpuOp::SharedAlloc { dst, .. }
                    | CpuOp::LdSharedU32 { dst, .. }
                    | CpuOp::LoadAcquireU32 { dst, .. }
                    | CpuOp::AtomicRmwU32 { dst, .. }
                    | CpuOp::TidX { dst }
                    | CpuOp::CtaIdX { dst }
                    | CpuOp::CtaIdY { dst }
                    | CpuOp::CtaIdZ { dst } => {
                        mark_u(dst.0 as usize, false, msb0, poison);
                    }
                    CpuOp::LdGlobalV4U32 { dst, .. } => {
                        for d in dst {
                            mark_u(d.0 as usize, false, msb0, poison);
                        }
                    }
                    CpuOp::QuantizeSubblockI8 { dst_q4, .. } => {
                        for d in dst_q4 {
                            mark_u(d.0 as usize, false, msb0, poison);
                        }
                    }
                    CpuOp::ExecutionModeScope { body_ops, .. } => {
                        walk_msb0(body_ops, msb0, poison);
                    }
                    CpuOp::IfElse {
                        then_ops, else_ops, ..
                    } => {
                        walk_msb0(then_ops, msb0, poison);
                        walk_msb0(else_ops, msb0, poison);
                    }
                    CpuOp::ForU32 {
                        iter_reg, body_ops, ..
                    } => {
                        mark_u(iter_reg.0 as usize, false, msb0, poison);
                        walk_msb0(body_ops, msb0, poison);
                    }
                    CpuOp::While {
                        cond_ops, body_ops, ..
                    } => {
                        walk_msb0(cond_ops, msb0, poison);
                        walk_msb0(body_ops, msb0, poison);
                    }
                    CpuOp::MmaMapElementsF32 {
                        row_var,
                        col_var,
                        body_ops,
                        ..
                    } => {
                        mark_u(row_var.0 as usize, false, msb0, poison);
                        mark_u(col_var.0 as usize, false, msb0, poison);
                        walk_msb0(body_ops, msb0, poison);
                    }
                    _ => {}
                }
            }
        }
        // Run byte-MSB-zero dataflow to a true fixed point so loop-carried
        // values that become `0xff` after iteration 0 never retain stale facts.
        loop {
            let prev_msb0 = u32_msb0.clone();
            let prev_poison = u32_msb0_poison.clone();
            walk_msb0(ops, &mut u32_msb0, &mut u32_msb0_poison);
            if prev_msb0 == u32_msb0 && prev_poison == u32_msb0_poison {
                break;
            }
        }

        // Sound static affine-lane provenance (`LaneAffine`) for `u32` and `u64` registers.
        // Proves contiguous unit-stride (`Linear { stride }` and `HalfLinear8 { stride }`)
        // memory addresses statically so `c_emit.rs` emits direct vector loads/stores with
        // ZERO runtime contiguity checks.
        let lanes = s.target.simd_lanes;
        let mut u32_const: Vec<Option<u32>> = vec![None; s.u32_cnt as usize];
        let mut u32_const_poison: Vec<bool> = vec![false; s.u32_cnt as usize];
        let mut u64_const: Vec<Option<u64>> = vec![None; s.u64_cnt as usize];
        let mut u64_const_poison: Vec<bool> = vec![false; s.u64_cnt as usize];
        let mut u32_tz: Vec<u8> = vec![32u8; s.u32_cnt as usize];
        let mut u32_tz_init: Vec<bool> = vec![false; s.u32_cnt as usize];
        let mut u32_max: Vec<u32> = vec![0u32; s.u32_cnt as usize];
        let mut u32_max_init: Vec<bool> = vec![false; s.u32_cnt as usize];
        let mut u32_affine = vec![LaneAffine::Bot; s.u32_cnt as usize];
        let mut u64_affine = vec![LaneAffine::Bot; s.u64_cnt as usize];

        for (i, &is_u) in u32_u.iter().enumerate() {
            if is_u {
                u32_affine[i] = LaneAffine::Uniform;
            }
        }
        for (i, &is_u) in u64_u.iter().enumerate() {
            if is_u {
                u64_affine[i] = LaneAffine::Uniform;
            }
        }

        #[inline]
        fn join_tz(dst: usize, tz: u8, vals: &mut [u8], init: &mut [bool]) {
            if !init[dst] {
                vals[dst] = tz;
                init[dst] = true;
            } else {
                vals[dst] = vals[dst].min(tz);
            }
        }
        #[inline]
        fn join_max(dst: usize, mx: u32, vals: &mut [u32], init: &mut [bool]) {
            if !init[dst] {
                vals[dst] = mx;
                init[dst] = true;
            } else {
                vals[dst] = vals[dst].max(mx);
            }
        }
        #[inline]
        fn set_const_u32(
            dst: usize,
            val: Option<u32>,
            consts: &mut [Option<u32>],
            poison: &mut [bool],
        ) {
            if poison[dst] {
                return;
            }
            match (consts[dst], val) {
                (_, None) => {
                    consts[dst] = None;
                    poison[dst] = true;
                }
                (None, Some(v)) => consts[dst] = Some(v),
                (Some(prev), Some(v)) if prev == v => {}
                (Some(_), Some(_)) => {
                    consts[dst] = None;
                    poison[dst] = true;
                }
            }
        }
        #[inline]
        fn set_const_u64(
            dst: usize,
            val: Option<u64>,
            consts: &mut [Option<u64>],
            poison: &mut [bool],
        ) {
            if poison[dst] {
                return;
            }
            match (consts[dst], val) {
                (_, None) => {
                    consts[dst] = None;
                    poison[dst] = true;
                }
                (None, Some(v)) => consts[dst] = Some(v),
                (Some(prev), Some(v)) if prev == v => {}
                (Some(_), Some(_)) => {
                    consts[dst] = None;
                    poison[dst] = true;
                }
            }
        }
        /// Returns true iff `base_lane0 + stride * (group_len - 1)` is guaranteed not to wrap `u32`.
        #[inline]
        fn u32_affine_no_wrap(stride: i64, group_len: u32, tz: u8, max_lane0: u32) -> bool {
            if stride == 0 {
                return true;
            }
            if stride < 0 {
                return false;
            }
            let s = stride as u64;
            let span = s.saturating_mul(u64::from(group_len.saturating_sub(1)));
            if u64::from(max_lane0).saturating_add(span) <= u64::from(u32::MAX) {
                return true;
            }
            // If `stride * group_len` is a power of two <= 2^31 and `tz >= log2(stride * group_len)`,
            // then `base_lane0 <= 2^32 - stride * group_len`, so `base_lane0 + stride * (group_len - 1) < 2^32`.
            let period = s.saturating_mul(u64::from(group_len));
            if period.is_power_of_two() && period <= (1u64 << 31) {
                let req_tz = period.trailing_zeros() as u8;
                if tz >= req_tz {
                    return true;
                }
            }
            false
        }

        #[inline]
        #[allow(clippy::too_many_arguments)]
        fn poison_u32_affine(
            d: usize,
            u32_c: &mut [Option<u32>],
            u32_cp: &mut [bool],
            u32_tz: &mut [u8],
            u32_tzi: &mut [bool],
            u32_mx: &mut [u32],
            u32_mxi: &mut [bool],
            u32_af: &mut [LaneAffine],
        ) {
            set_const_u32(d, None, u32_c, u32_cp);
            join_tz(d, 0, u32_tz, u32_tzi);
            join_max(d, u32::MAX, u32_mx, u32_mxi);
            u32_af[d] = LaneAffine::Unknown;
        }

        #[allow(clippy::too_many_arguments)]
        fn walk_affine(
            ops: &[CpuOp],
            lanes: u32,
            divergent: bool,
            u32_u: &[bool],
            u64_u: &[bool],
            pred_u: &[bool],
            u32_m: &[bool],
            u64_m: &[bool],
            u32_c: &mut [Option<u32>],
            u32_cp: &mut [bool],
            u64_c: &mut [Option<u64>],
            u64_cp: &mut [bool],
            u32_tz: &mut [u8],
            u32_tzi: &mut [bool],
            u32_mx: &mut [u32],
            u32_mxi: &mut [bool],
            u32_af: &mut [LaneAffine],
            u64_af: &mut [LaneAffine],
        ) {
            let lane_tz = lanes.trailing_zeros() as u8;
            for op in ops {
                match op {
                    CpuOp::ConstU32 { dst, val } => {
                        let d = dst.0 as usize;
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                        } else {
                            set_const_u32(d, Some(*val), u32_c, u32_cp);
                            join_tz(d, val.trailing_zeros().min(32) as u8, u32_tz, u32_tzi);
                            join_max(d, *val, u32_mx, u32_mxi);
                            u32_af[d] = u32_af[d].join(LaneAffine::Uniform);
                        }
                    }
                    CpuOp::SharedAlloc {
                        dst, offset_bytes, ..
                    } => {
                        let d = dst.0 as usize;
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                        } else {
                            set_const_u32(d, Some(*offset_bytes), u32_c, u32_cp);
                            join_tz(
                                d,
                                offset_bytes.trailing_zeros().min(32) as u8,
                                u32_tz,
                                u32_tzi,
                            );
                            join_max(d, *offset_bytes, u32_mx, u32_mxi);
                            u32_af[d] = u32_af[d].join(LaneAffine::Uniform);
                        }
                    }
                    CpuOp::TidX { dst } => {
                        let d = dst.0 as usize;
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                        } else {
                            set_const_u32(d, None, u32_c, u32_cp);
                            join_tz(d, lane_tz, u32_tz, u32_tzi);
                            join_max(d, u32::MAX, u32_mx, u32_mxi);
                            u32_af[d] = u32_af[d].join(LaneAffine::Linear { stride: 1 });
                        }
                    }
                    CpuOp::MovU32 { dst, src } => {
                        let (d, s) = (dst.0 as usize, src.0 as usize);
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                        } else {
                            set_const_u32(d, u32_c[s], u32_c, u32_cp);
                            if u32_tzi[s] {
                                join_tz(d, u32_tz[s], u32_tz, u32_tzi);
                            }
                            if u32_mxi[s] {
                                join_max(d, u32_mx[s], u32_mx, u32_mxi);
                            }
                            u32_af[d] = u32_af[d].join(u32_af[s]);
                        }
                    }
                    CpuOp::AddU32 { dst, a, b } => {
                        let (d, ia, ib) = (dst.0 as usize, a.0 as usize, b.0 as usize);
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                            continue;
                        }
                        let cv = match (u32_c[ia], u32_c[ib]) {
                            (Some(va), Some(vb)) => Some(va.wrapping_add(vb)),
                            _ => None,
                        };
                        set_const_u32(d, cv, u32_c, u32_cp);
                        let tz = if u32_tzi[ia] && u32_tzi[ib] {
                            u32_tz[ia].min(u32_tz[ib])
                        } else {
                            0
                        };
                        join_tz(d, tz, u32_tz, u32_tzi);
                        let mx = if u32_mxi[ia] && u32_mxi[ib] {
                            u32_mx[ia].checked_add(u32_mx[ib]).unwrap_or(u32::MAX)
                        } else {
                            u32::MAX
                        };
                        join_max(d, mx, u32_mx, u32_mxi);
                        let af = if u32_u[d] {
                            LaneAffine::Uniform
                        } else {
                            match (u32_af[ia], u32_af[ib]) {
                                (LaneAffine::Bot, _) | (_, LaneAffine::Bot) => LaneAffine::Bot,
                                (LaneAffine::Uniform, LaneAffine::Uniform) => LaneAffine::Uniform,
                                (LaneAffine::Linear { stride }, LaneAffine::Uniform)
                                | (LaneAffine::Uniform, LaneAffine::Linear { stride }) => {
                                    if u32_affine_no_wrap(stride, lanes, tz, mx) {
                                        LaneAffine::Linear { stride }
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                (LaneAffine::HalfLinear8 { stride }, LaneAffine::Uniform)
                                | (LaneAffine::Uniform, LaneAffine::HalfLinear8 { stride }) => {
                                    if u32_affine_no_wrap(stride, 8, tz, mx) {
                                        LaneAffine::HalfLinear8 { stride }
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                (LaneAffine::QuadLinear4 { stride }, LaneAffine::Uniform)
                                | (LaneAffine::Uniform, LaneAffine::QuadLinear4 { stride }) => {
                                    if u32_affine_no_wrap(stride, 4, tz, mx) {
                                        LaneAffine::QuadLinear4 { stride }
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                (LaneAffine::HalfLinear8Stride3Div2, LaneAffine::Uniform)
                                | (LaneAffine::Uniform, LaneAffine::HalfLinear8Stride3Div2) => {
                                    if u64::from(mx).saturating_add(10) <= u64::from(u32::MAX) {
                                        LaneAffine::HalfLinear8Stride3Div2
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                (
                                    LaneAffine::HalfLinear8 { stride: s1 },
                                    LaneAffine::HalfLinear8 { stride: s2 },
                                ) => {
                                    if let Some(ns) = s1.checked_add(s2) {
                                        if u32_affine_no_wrap(ns, 8, tz, mx) {
                                            LaneAffine::HalfLinear8 { stride: ns }
                                        } else {
                                            LaneAffine::Unknown
                                        }
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                _ => LaneAffine::Unknown,
                            }
                        };
                        u32_af[d] = u32_af[d].join(af);
                    }
                    CpuOp::MulU32 { dst, a, b } => {
                        let (d, ia, ib) = (dst.0 as usize, a.0 as usize, b.0 as usize);
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                            continue;
                        }
                        let cv = match (u32_c[ia], u32_c[ib]) {
                            (Some(va), Some(vb)) => Some(va.wrapping_mul(vb)),
                            _ => None,
                        };
                        set_const_u32(d, cv, u32_c, u32_cp);
                        let tz = if u32_tzi[ia] && u32_tzi[ib] {
                            u32_tz[ia].saturating_add(u32_tz[ib]).min(32)
                        } else {
                            0
                        };
                        join_tz(d, tz, u32_tz, u32_tzi);
                        let mx = if u32_mxi[ia] && u32_mxi[ib] {
                            u32_mx[ia].checked_mul(u32_mx[ib]).unwrap_or(u32::MAX)
                        } else {
                            u32::MAX
                        };
                        join_max(d, mx, u32_mx, u32_mxi);
                        let af = if u32_u[d] {
                            LaneAffine::Uniform
                        } else {
                            let mul_scale = |src_af: LaneAffine, factor: Option<u32>, is_unif: bool| {
                                match (src_af, factor, is_unif) {
                                    (LaneAffine::Bot, _, _) => LaneAffine::Bot,
                                    (LaneAffine::Uniform, _, true)
                                    | (LaneAffine::Linear { stride: 0 }, _, true) => {
                                        LaneAffine::Uniform
                                    }
                                    (LaneAffine::HalfLinear8 { stride: 0 }, _, true) => {
                                        LaneAffine::HalfLinear8 { stride: 0 }
                                    }
                                    (LaneAffine::Linear { stride }, Some(c), _) => {
                                        let ns = stride.saturating_mul(i64::from(c));
                                        if u32_affine_no_wrap(ns, lanes, tz, mx) {
                                            LaneAffine::Linear { stride: ns }
                                        } else {
                                            LaneAffine::Unknown
                                        }
                                    }
                                    (LaneAffine::HalfLinear8 { stride }, Some(c), _) => {
                                        let ns = stride.saturating_mul(i64::from(c));
                                        if u32_affine_no_wrap(ns, 8, tz, mx) {
                                            LaneAffine::HalfLinear8 { stride: ns }
                                        } else {
                                            LaneAffine::Unknown
                                        }
                                    }
                                    (LaneAffine::QuadLinear4 { stride }, Some(c), _) => {
                                        let ns = stride.saturating_mul(i64::from(c));
                                        if u32_affine_no_wrap(ns, 4, tz, mx) {
                                            LaneAffine::QuadLinear4 { stride: ns }
                                        } else {
                                            LaneAffine::Unknown
                                        }
                                    }
                                    _ => LaneAffine::Unknown,
                                }
                            };
                            let af1 = mul_scale(
                                u32_af[ia],
                                u32_c[ib],
                                u32_u[ib] || matches!(u32_af[ib], LaneAffine::Uniform),
                            );
                            if !matches!(af1, LaneAffine::Unknown) {
                                af1
                            } else {
                                mul_scale(
                                    u32_af[ib],
                                    u32_c[ia],
                                    u32_u[ia] || matches!(u32_af[ia], LaneAffine::Uniform),
                                )
                            }
                        };
                        u32_af[d] = u32_af[d].join(af);
                    }
                    CpuOp::ShlU32 { dst, a, shift } => {
                        let (d, ia, is) = (dst.0 as usize, a.0 as usize, shift.0 as usize);
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                            continue;
                        }
                        let cv = match (u32_c[ia], u32_c[is]) {
                            (Some(va), Some(vs)) => Some(va.wrapping_shl(vs & 31)),
                            _ => None,
                        };
                        set_const_u32(d, cv, u32_c, u32_cp);
                        let shift_c = u32_c[is].map(|s| s & 31);
                        let tz = match (u32_tzi[ia], shift_c) {
                            (true, Some(k)) => u32_tz[ia].saturating_add(k as u8).min(32),
                            _ => 0,
                        };
                        join_tz(d, tz, u32_tz, u32_tzi);
                        let mx = match (u32_mxi[ia], shift_c) {
                            (true, Some(k)) if k < 32 => u32_mx[ia]
                                .checked_mul(1u32 << k)
                                .unwrap_or(u32::MAX),
                            _ => u32::MAX,
                        };
                        join_max(d, mx, u32_mx, u32_mxi);
                        let af = if u32_u[d] {
                            LaneAffine::Uniform
                        } else if let Some(k) = shift_c {
                            let mult = 1i64 << k;
                            match u32_af[ia] {
                                LaneAffine::Bot => LaneAffine::Bot,
                                LaneAffine::Uniform => LaneAffine::Uniform,
                                LaneAffine::Linear { stride } => {
                                    let ns = stride.saturating_mul(mult);
                                    if u32_affine_no_wrap(ns, lanes, tz, mx) {
                                        LaneAffine::Linear { stride: ns }
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                LaneAffine::HalfLinear8 { stride } => {
                                    let ns = stride.saturating_mul(mult);
                                    if u32_affine_no_wrap(ns, 8, tz, mx) {
                                        LaneAffine::HalfLinear8 { stride: ns }
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                LaneAffine::QuadLinear4 { stride } => {
                                    let ns = stride.saturating_mul(mult);
                                    if u32_affine_no_wrap(ns, 4, tz, mx) {
                                        LaneAffine::QuadLinear4 { stride: ns }
                                    } else {
                                        LaneAffine::Unknown
                                    }
                                }
                                LaneAffine::HalfLinear8Stride3Div2 | LaneAffine::Unknown => {
                                    LaneAffine::Unknown
                                }
                            }
                        } else {
                            LaneAffine::Unknown
                        };
                        u32_af[d] = u32_af[d].join(af);
                    }
                    CpuOp::ShrU32 { dst, a, shift } | CpuOp::ShrI32 { dst, a, shift } => {
                        let is_arith = matches!(op, CpuOp::ShrI32 { .. });
                        let (d, ia, is) = (dst.0 as usize, a.0 as usize, shift.0 as usize);
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                            continue;
                        }
                        let cv = match (u32_c[ia], u32_c[is]) {
                            (Some(va), Some(vs)) => Some(if is_arith {
                                ((va as i32).wrapping_shr(vs & 31)) as u32
                            } else {
                                va.wrapping_shr(vs & 31)
                            }),
                            _ => None,
                        };
                        set_const_u32(d, cv, u32_c, u32_cp);
                        join_tz(d, 0, u32_tz, u32_tzi);
                        let mx = if !is_arith {
                            match (u32_mxi[ia], u32_c[is]) {
                                (true, Some(k)) => u32_mx[ia] >> (k & 31),
                                _ => u32::MAX,
                            }
                        } else {
                            u32::MAX
                        };
                        join_max(d, mx, u32_mx, u32_mxi);
                        let shift_k = u32_c[is].map(|s| s & 31);
                        let af = if u32_u[d] {
                            LaneAffine::Uniform
                        } else if let Some(k) = shift_k {
                            if matches!(u32_af[ia], LaneAffine::Linear { stride: 1 })
                                && u32_tzi[ia]
                                && u32_tz[ia] >= lane_tz
                                && k >= u32::from(lane_tz)
                            {
                                // `a[0]` is a multiple of `lanes`, so `a[0] + l` (l < lanes)
                                // never carries out of bit `lane_tz - 1` (nor into the sign bit);
                                // shifting right by `k >= lane_tz` is identical on all lanes.
                                LaneAffine::Uniform
                            } else if lanes == 16
                                && k == 2
                                && matches!(u32_af[ia], LaneAffine::Linear { stride: 1 })
                                && u32_tzi[ia]
                                && u32_tz[ia] >= 4
                            {
                                // `a[0] % 16 == 0`; `(a[0] + l) >> 2 == (a[0] >> 2) + (l >> 2)`.
                                LaneAffine::QuadLinear4 { stride: 1 }
                            } else if k == 3
                                && matches!(
                                    u32_af[ia],
                                    LaneAffine::Linear { stride: 1 }
                                        | LaneAffine::HalfLinear8 { stride: 1 }
                                )
                                && u32_tzi[ia]
                            {
                                if lanes == 4
                                    && matches!(u32_af[ia], LaneAffine::Linear { stride: 1 })
                                    && u32_tz[ia] >= 2
                                {
                                    // `a[0] % 8` is 0 or 4; `(a[0] + 0..3) >> 3` is constant across all 4 lanes.
                                    LaneAffine::Uniform
                                } else if lanes == 16 && u32_tz[ia] >= 3 {
                                    // `(a[0] + 0..7) >> 3` is constant; `(a[8] + 0..7) >> 3` is constant.
                                    LaneAffine::HalfLinear8 { stride: 0 }
                                } else {
                                    LaneAffine::Unknown
                                }
                            } else if !is_arith
                                && lanes == 16
                                && k == 3
                                && matches!(u32_af[ia], LaneAffine::HalfLinear8 { stride: 12 })
                                && u32_tzi[ia]
                                && u32_tz[ia] >= 3
                            {
                                // `a[0] % 8 == 0` and `a[8] % 8 == 0`; `(a[0] + 12 * l) >> 3` has
                                // exact offsets `{0, 1, 3, 4, 6, 7, 9, 10}` per 8-lane half.
                                LaneAffine::HalfLinear8Stride3Div2
                            } else {
                                LaneAffine::Unknown
                            }
                        } else {
                            LaneAffine::Unknown
                        };
                        u32_af[d] = u32_af[d].join(af);
                    }
                    CpuOp::AndU32 { dst, a, b } => {
                        let (d, ia, ib) = (dst.0 as usize, a.0 as usize, b.0 as usize);
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                            continue;
                        }
                        let cv = match (u32_c[ia], u32_c[ib]) {
                            (Some(va), Some(vb)) => Some(va & vb),
                            _ => None,
                        };
                        set_const_u32(d, cv, u32_c, u32_cp);
                        let (src_i, mask_c) = if let Some(m) = u32_c[ib] {
                            (ia, Some(m))
                        } else if let Some(m) = u32_c[ia] {
                            (ib, Some(m))
                        } else {
                            (ia, None)
                        };
                        let mx = mask_c.unwrap_or(u32::MAX);
                        join_max(d, mx, u32_mx, u32_mxi);
                        let pow2_mask_bits: Option<u8> = mask_c.and_then(|m| {
                            let p = u64::from(m) + 1;
                            p.is_power_of_two().then_some(p.trailing_zeros() as u8)
                        });
                        let tz = match pow2_mask_bits {
                            Some(k) if k > 0 && u32_tzi[src_i] => u32_tz[src_i].min(k),
                            _ => 0,
                        };
                        join_tz(d, tz, u32_tz, u32_tzi);
                        let lanes_log2 = lanes.trailing_zeros() as u8;
                        let af = if u32_u[d] {
                            LaneAffine::Uniform
                        } else if matches!(
                            u32_af[src_i],
                            LaneAffine::Linear { stride: 1 }
                                | LaneAffine::HalfLinear8 { stride: 1 }
                        ) && u32_tzi[src_i]
                        {
                            match pow2_mask_bits {
                                Some(k)
                                    if matches!(u32_af[src_i], LaneAffine::Linear { stride: 1 })
                                        && lanes.is_power_of_two()
                                        && u32_tz[src_i] >= lanes_log2
                                        && k >= lanes_log2 =>
                                {
                                    // `base` is `lanes`-aligned (`2^lanes_log2 | base`) and mask
                                    // period `2^k >= lanes` is a multiple of `lanes`, so
                                    // `(base + l) & (2^k - 1) == (base & (2^k - 1)) + l` never
                                    // wraps inside `[base, base + lanes)` (covers 4-lane NEON
                                    // `tid_x & 7`, 8-lane AVX2 `tid_x & 7`, 16-lane AVX-512 `tid_x & 15`, etc.).
                                    LaneAffine::Linear { stride: 1 }
                                }
                                Some(3) if lanes == 16 && u32_tz[src_i] >= 3 => {
                                    LaneAffine::HalfLinear8 { stride: 1 }
                                }
                                _ => LaneAffine::Unknown,
                            }
                        } else {
                            LaneAffine::Unknown
                        };
                        u32_af[d] = u32_af[d].join(af);
                    }
                    CpuOp::MinU32 { dst, a, b } => {
                        let (d, ia, ib) = (dst.0 as usize, a.0 as usize, b.0 as usize);
                        if divergent && u32_m[d] {
                            poison_u32_affine(
                                d, u32_c, u32_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af,
                            );
                            continue;
                        }
                        let cv = match (u32_c[ia], u32_c[ib]) {
                            (Some(va), Some(vb)) => Some(va.min(vb)),
                            _ => None,
                        };
                        set_const_u32(d, cv, u32_c, u32_cp);
                        join_tz(d, 0, u32_tz, u32_tzi);
                        let mx = match (u32_mxi[ia], u32_mxi[ib]) {
                            (true, true) => u32_mx[ia].min(u32_mx[ib]),
                            (true, false) => u32_mx[ia],
                            (false, true) => u32_mx[ib],
                            (false, false) => u32::MAX,
                        };
                        join_max(d, mx, u32_mx, u32_mxi);
                        let af = if u32_u[d] {
                            LaneAffine::Uniform
                        } else if matches!(
                            (u32_af[ia], u32_af[ib]),
                            (LaneAffine::HalfLinear8 { stride: 0 }, LaneAffine::Uniform)
                                | (LaneAffine::Uniform, LaneAffine::HalfLinear8 { stride: 0 })
                                | (
                                    LaneAffine::HalfLinear8 { stride: 0 },
                                    LaneAffine::HalfLinear8 { stride: 0 }
                                )
                        ) {
                            LaneAffine::HalfLinear8 { stride: 0 }
                        } else {
                            LaneAffine::Unknown
                        };
                        u32_af[d] = u32_af[d].join(af);
                    }
                    CpuOp::LoadParamU32 { dst, .. }
                    | CpuOp::SubU32 { dst, .. }
                    | CpuOp::OrU32 { dst, .. }
                    | CpuOp::XorU32 { dst, .. }
                    | CpuOp::NotU32 { dst, .. }
                    | CpuOp::DivU32 { dst, .. }
                    | CpuOp::RemU32 { dst, .. }
                    | CpuOp::RemU64U32 { dst, .. }
                    | CpuOp::Lop3U32 { dst, .. }
                    | CpuOp::PrmtU32 { dst, .. }
                    | CpuOp::MaxU32 { dst, .. }
                    | CpuOp::MinI32 { dst, .. }
                    | CpuOp::MaxI32 { dst, .. }
                    | CpuOp::CvtU64ToU32 { dst, .. }
                    | CpuOp::BitcastF32ToU32 { dst, .. }
                    | CpuOp::BitcastS32ToU32 { dst, .. }
                    | CpuOp::SelpU32 { dst, .. }
                    | CpuOp::LdGlobalU8 { dst, .. }
                    | CpuOp::LdGlobalU16Zext { dst, .. }
                    | CpuOp::LdGlobalU32 { dst, .. }
                    | CpuOp::LdSharedU32 { dst, .. }
                    | CpuOp::LoadAcquireU32 { dst, .. }
                    | CpuOp::AtomicRmwU32 { dst, .. }
                    | CpuOp::CtaIdX { dst }
                    | CpuOp::CtaIdY { dst }
                    | CpuOp::CtaIdZ { dst } => {
                        let d = dst.0 as usize;
                        set_const_u32(d, None, u32_c, u32_cp);
                        join_tz(d, 0, u32_tz, u32_tzi);
                        join_max(d, u32::MAX, u32_mx, u32_mxi);
                        let af = if u32_u[d] {
                            LaneAffine::Uniform
                        } else {
                            LaneAffine::Unknown
                        };
                        u32_af[d] = u32_af[d].join(af);
                    }
                    CpuOp::LdGlobalV4U32 { dst, .. } => {
                        for dr in dst {
                            let d = dr.0 as usize;
                            set_const_u32(d, None, u32_c, u32_cp);
                            join_tz(d, 0, u32_tz, u32_tzi);
                            join_max(d, u32::MAX, u32_mx, u32_mxi);
                            let af = if u32_u[d] {
                                LaneAffine::Uniform
                            } else {
                                LaneAffine::Unknown
                            };
                            u32_af[d] = u32_af[d].join(af);
                        }
                    }
                    CpuOp::QuantizeSubblockI8 { dst_q4, .. } => {
                        for dr in dst_q4 {
                            let d = dr.0 as usize;
                            set_const_u32(d, None, u32_c, u32_cp);
                            join_tz(d, 0, u32_tz, u32_tzi);
                            join_max(d, u32::MAX, u32_mx, u32_mxi);
                            let af = if u32_u[d] {
                                LaneAffine::Uniform
                            } else {
                                LaneAffine::Unknown
                            };
                            u32_af[d] = u32_af[d].join(af);
                        }
                    }
                    CpuOp::ConstU64 { dst, val } => {
                        let d = dst.0 as usize;
                        if divergent && u64_m[d] {
                            set_const_u64(d, None, u64_c, u64_cp);
                            u64_af[d] = LaneAffine::Unknown;
                        } else {
                            set_const_u64(d, Some(*val), u64_c, u64_cp);
                            u64_af[d] = u64_af[d].join(LaneAffine::Uniform);
                        }
                    }
                    CpuOp::LoadBufBase { dst, .. } | CpuOp::LoadParamU64 { dst, .. } => {
                        let d = dst.0 as usize;
                        set_const_u64(d, None, u64_c, u64_cp);
                        let af = if divergent && u64_m[d] {
                            LaneAffine::Unknown
                        } else if u64_u[d] {
                            LaneAffine::Uniform
                        } else {
                            LaneAffine::Unknown
                        };
                        u64_af[d] = u64_af[d].join(af);
                    }
                    CpuOp::MovU64 { dst, src } => {
                        let d = dst.0 as usize;
                        if divergent && u64_m[d] {
                            set_const_u64(d, None, u64_c, u64_cp);
                            u64_af[d] = LaneAffine::Unknown;
                        } else {
                            set_const_u64(d, u64_c[src.0 as usize], u64_c, u64_cp);
                            u64_af[d] = u64_af[d].join(u64_af[src.0 as usize]);
                        }
                    }
                    CpuOp::CvtU32ToU64 { dst, src } => {
                        let d = dst.0 as usize;
                        if divergent && u64_m[d] {
                            set_const_u64(d, None, u64_c, u64_cp);
                            u64_af[d] = LaneAffine::Unknown;
                        } else {
                            set_const_u64(d, u32_c[src.0 as usize].map(u64::from), u64_c, u64_cp);
                            u64_af[d] = u64_af[d].join(u32_af[src.0 as usize]);
                        }
                    }
                    CpuOp::AddBaseU64 { dst, base, delta } => {
                        let d = dst.0 as usize;
                        if divergent && u64_m[d] {
                            set_const_u64(d, None, u64_c, u64_cp);
                            u64_af[d] = LaneAffine::Unknown;
                        } else {
                            let cv = match (u64_c[base.0 as usize], u64_c[delta.0 as usize]) {
                                (Some(a), Some(b)) => Some(a.wrapping_add(b)),
                                _ => None,
                            };
                            set_const_u64(d, cv, u64_c, u64_cp);
                            let af = u64_af[base.0 as usize].add_u64(u64_af[delta.0 as usize]);
                            u64_af[d] = u64_af[d].join(af);
                        }
                    }
                    CpuOp::MulWideU32 { dst, a, b } => {
                        let d = dst.0 as usize;
                        if divergent && u64_m[d] {
                            set_const_u64(d, None, u64_c, u64_cp);
                            u64_af[d] = LaneAffine::Unknown;
                            continue;
                        }
                        let (ia, ib) = (a.0 as usize, b.0 as usize);
                        let cv = match (u32_c[ia], u32_c[ib]) {
                            (Some(va), Some(vb)) => Some(u64::from(va) * u64::from(vb)),
                            _ => None,
                        };
                        set_const_u64(d, cv, u64_c, u64_cp);
                        let af = if u64_u[d] {
                            LaneAffine::Uniform
                        } else {
                            let wide_scale = |src_af: LaneAffine, factor: Option<u32>, is_unif: bool| {
                                match (src_af, factor, is_unif) {
                                    (LaneAffine::Bot, _, _) => LaneAffine::Bot,
                                    (LaneAffine::Uniform, _, true) => LaneAffine::Uniform,
                                    (LaneAffine::HalfLinear8 { stride: 0 }, _, true) => {
                                        LaneAffine::HalfLinear8 { stride: 0 }
                                    }
                                    (LaneAffine::Linear { stride }, Some(c), _) => {
                                        match stride.checked_mul(i64::from(c)) {
                                            Some(ns) => LaneAffine::Linear { stride: ns },
                                            None => LaneAffine::Unknown,
                                        }
                                    }
                                    (LaneAffine::HalfLinear8 { stride }, Some(c), _) => {
                                        match stride.checked_mul(i64::from(c)) {
                                            Some(ns) => LaneAffine::HalfLinear8 { stride: ns },
                                            None => LaneAffine::Unknown,
                                        }
                                    }
                                    (LaneAffine::QuadLinear4 { stride }, Some(c), _) => {
                                        match stride.checked_mul(i64::from(c)) {
                                            Some(ns) => LaneAffine::QuadLinear4 { stride: ns },
                                            None => LaneAffine::Unknown,
                                        }
                                    }
                                    _ => LaneAffine::Unknown,
                                }
                            };
                            let af1 = wide_scale(
                                u32_af[ia],
                                u32_c[ib],
                                u32_u[ib] || matches!(u32_af[ib], LaneAffine::Uniform),
                            );
                            if !matches!(af1, LaneAffine::Unknown) {
                                af1
                            } else {
                                wide_scale(
                                    u32_af[ib],
                                    u32_c[ia],
                                    u32_u[ia] || matches!(u32_af[ia], LaneAffine::Uniform),
                                )
                            }
                        };
                        u64_af[d] = u64_af[d].join(af);
                    }
                    CpuOp::MulU64 { dst, a, b } => {
                        let d = dst.0 as usize;
                        if divergent && u64_m[d] {
                            set_const_u64(d, None, u64_c, u64_cp);
                            u64_af[d] = LaneAffine::Unknown;
                            continue;
                        }
                        let (ia, ib) = (a.0 as usize, b.0 as usize);
                        let cv = match (u64_c[ia], u64_c[ib]) {
                            (Some(va), Some(vb)) => Some(va.wrapping_mul(vb)),
                            _ => None,
                        };
                        set_const_u64(d, cv, u64_c, u64_cp);
                        let af = if u64_u[d] {
                            LaneAffine::Uniform
                        } else {
                            let scale64 = |src_af: LaneAffine, factor: Option<u64>, is_unif: bool| {
                                match (src_af, factor, is_unif) {
                                    (LaneAffine::Bot, _, _) => LaneAffine::Bot,
                                    (LaneAffine::Uniform, _, true) => LaneAffine::Uniform,
                                    (LaneAffine::HalfLinear8 { stride: 0 }, _, true) => {
                                        LaneAffine::HalfLinear8 { stride: 0 }
                                    }
                                    (LaneAffine::Linear { stride }, Some(c), _) => {
                                        i64::try_from(c)
                                            .ok()
                                            .and_then(|ci| stride.checked_mul(ci))
                                            .map_or(LaneAffine::Unknown, |ns| LaneAffine::Linear {
                                                stride: ns,
                                            })
                                    }
                                    (LaneAffine::HalfLinear8 { stride }, Some(c), _) => {
                                        i64::try_from(c)
                                            .ok()
                                            .and_then(|ci| stride.checked_mul(ci))
                                            .map_or(LaneAffine::Unknown, |ns| {
                                                LaneAffine::HalfLinear8 { stride: ns }
                                            })
                                    }
                                    (LaneAffine::QuadLinear4 { stride }, Some(c), _) => {
                                        i64::try_from(c)
                                            .ok()
                                            .and_then(|ci| stride.checked_mul(ci))
                                            .map_or(LaneAffine::Unknown, |ns| {
                                                LaneAffine::QuadLinear4 { stride: ns }
                                            })
                                    }
                                    _ => LaneAffine::Unknown,
                                }
                            };
                            let af1 = scale64(
                                u64_af[ia],
                                u64_c[ib],
                                u64_u[ib] || matches!(u64_af[ib], LaneAffine::Uniform),
                            );
                            if !matches!(af1, LaneAffine::Unknown) {
                                af1
                            } else {
                                let af2 = scale64(
                                    u64_af[ib],
                                    u64_c[ia],
                                    u64_u[ia] || matches!(u64_af[ia], LaneAffine::Uniform),
                                );
                                if !matches!(af2, LaneAffine::Unknown) {
                                    af2
                                } else if matches!(
                                    (u64_af[ia], u64_af[ib]),
                                    (
                                        LaneAffine::HalfLinear8 { stride: 0 },
                                        LaneAffine::HalfLinear8 { stride: 0 }
                                    )
                                ) {
                                    LaneAffine::HalfLinear8 { stride: 0 }
                                } else {
                                    LaneAffine::Unknown
                                }
                            }
                        };
                        u64_af[d] = u64_af[d].join(af);
                    }
                    CpuOp::SubU64 { dst, .. }
                    | CpuOp::ShrU64 { dst, .. }
                    | CpuOp::DivU64 { dst, .. }
                    | CpuOp::RemU64 { dst, .. }
                    | CpuOp::LoadAcquireU64 { dst, .. } => {
                        let d = dst.0 as usize;
                        set_const_u64(d, None, u64_c, u64_cp);
                        let af = if u64_u[d] {
                            LaneAffine::Uniform
                        } else {
                            LaneAffine::Unknown
                        };
                        u64_af[d] = u64_af[d].join(af);
                    }
                    CpuOp::ExecutionModeScope { body_ops, .. } => {
                        walk_affine(
                            body_ops, lanes, divergent, u32_u, u64_u, pred_u, u32_m, u64_m, u32_c,
                            u32_cp, u64_c, u64_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af, u64_af,
                        );
                    }
                    CpuOp::IfElse {
                        pred,
                        then_ops,
                        else_ops,
                    } => {
                        let sub_div = divergent || !pred_u[pred.0 as usize];
                        walk_affine(
                            then_ops, lanes, sub_div, u32_u, u64_u, pred_u, u32_m, u64_m, u32_c,
                            u32_cp, u64_c, u64_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af, u64_af,
                        );
                        walk_affine(
                            else_ops, lanes, sub_div, u32_u, u64_u, pred_u, u32_m, u64_m, u32_c,
                            u32_cp, u64_c, u64_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af, u64_af,
                        );
                    }
                    CpuOp::ForU32 {
                        iter_reg,
                        init,
                        limit,
                        step,
                        body_ops,
                        ..
                    } => {
                        let d = iter_reg.0 as usize;
                        let is_unif = !divergent
                            && u32_u[init.0 as usize]
                            && u32_u[limit.0 as usize]
                            && u32_u[step.0 as usize];
                        set_const_u32(d, None, u32_c, u32_cp);
                        join_tz(d, 0, u32_tz, u32_tzi);
                        let iter_mx = if is_unif && u32_mxi[limit.0 as usize] {
                            u32_mx[limit.0 as usize].saturating_sub(1)
                        } else {
                            u32::MAX
                        };
                        join_max(d, iter_mx, u32_mx, u32_mxi);
                        let af = if is_unif && u32_u[d] {
                            LaneAffine::Uniform
                        } else {
                            LaneAffine::Unknown
                        };
                        u32_af[d] = u32_af[d].join(af);
                        walk_affine(
                            body_ops, lanes, !is_unif, u32_u, u64_u, pred_u, u32_m, u64_m, u32_c,
                            u32_cp, u64_c, u64_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af, u64_af,
                        );
                    }
                    CpuOp::While {
                        cond_ops, body_ops, ..
                    } => {
                        walk_affine(
                            cond_ops, lanes, true, u32_u, u64_u, pred_u, u32_m, u64_m, u32_c,
                            u32_cp, u64_c, u64_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af, u64_af,
                        );
                        walk_affine(
                            body_ops, lanes, true, u32_u, u64_u, pred_u, u32_m, u64_m, u32_c,
                            u32_cp, u64_c, u64_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af, u64_af,
                        );
                    }
                    CpuOp::MmaMapElementsF32 {
                        row_var,
                        col_var,
                        body_ops,
                        ..
                    } => {
                        for r in [row_var.0 as usize, col_var.0 as usize] {
                            set_const_u32(r, None, u32_c, u32_cp);
                            join_tz(r, 0, u32_tz, u32_tzi);
                            join_max(r, u32::MAX, u32_mx, u32_mxi);
                            u32_af[r] = LaneAffine::Unknown;
                        }
                        walk_affine(
                            body_ops, lanes, true, u32_u, u64_u, pred_u, u32_m, u64_m, u32_c,
                            u32_cp, u64_c, u64_cp, u32_tz, u32_tzi, u32_mx, u32_mxi, u32_af, u64_af,
                        );
                    }
                    _ => {}
                }
            }
        }
        let mut iter = 0u32;
        loop {
            let prev_c = u32_const.clone();
            let prev_c64 = u64_const.clone();
            let prev_tz = u32_tz.clone();
            let prev_mx = u32_max.clone();
            let prev_32 = u32_affine.clone();
            let prev_64 = u64_affine.clone();
            walk_affine(
                ops,
                lanes,
                false,
                &u32_u,
                &u64_u,
                &pred_u,
                &u32_m,
                &u64_m,
                &mut u32_const,
                &mut u32_const_poison,
                &mut u64_const,
                &mut u64_const_poison,
                &mut u32_tz,
                &mut u32_tz_init,
                &mut u32_max,
                &mut u32_max_init,
                &mut u32_affine,
                &mut u64_affine,
            );
            // Widen strictly growing `u32_max` entries after initial acyclic
            // propagation so loop-carried counters (`i = i + 1`, e.g. rows_topk)
            // jump to `u32::MAX` instead of climbing 2^32 iterations.
            if iter >= 4 {
                for (cur, &prev) in u32_max.iter_mut().zip(prev_mx.iter()) {
                    if *cur > prev {
                        *cur = u32::MAX;
                    }
                }
            }
            iter = iter.saturating_add(1);
            if prev_c == u32_const
                && prev_c64 == u64_const
                && prev_tz == u32_tz
                && prev_mx == u32_max
                && prev_32 == u32_affine
                && prev_64 == u64_affine
            {
                break;
            }
        }

        // Hoist runtime 512-bit contiguity checks out of inner loops for `u64` bases
        // that are `root + uniform_delta` (e.g. runtime-clamped `Rows8` hoisted bases).
        let mut u64_parent: Vec<Option<u32>> = vec![None; s.u64_cnt as usize];
        fn collect_u64_parents(
            ops: &[CpuOp],
            u64_u: &[bool],
            u64_m: &[bool],
            parent: &mut [Option<u32>],
        ) {
            for op in ops {
                match op {
                    CpuOp::AddBaseU64 { dst, base, delta } => {
                        let d = dst.0 as usize;
                        if !u64_m[d] && !u64_u[d] {
                            if u64_u[delta.0 as usize] && !u64_u[base.0 as usize] {
                                parent[d] = Some(base.0);
                            } else if u64_u[base.0 as usize] && !u64_u[delta.0 as usize] {
                                parent[d] = Some(delta.0);
                            }
                        }
                    }
                    CpuOp::IfElse {
                        then_ops, else_ops, ..
                    } => {
                        collect_u64_parents(then_ops, u64_u, u64_m, parent);
                        collect_u64_parents(else_ops, u64_u, u64_m, parent);
                    }
                    CpuOp::ForU32 { body_ops, .. }
                    | CpuOp::MmaMapElementsF32 { body_ops, .. }
                    | CpuOp::ExecutionModeScope { body_ops, .. } => {
                        collect_u64_parents(body_ops, u64_u, u64_m, parent);
                    }
                    CpuOp::While {
                        cond_ops, body_ops, ..
                    } => {
                        collect_u64_parents(cond_ops, u64_u, u64_m, parent);
                        collect_u64_parents(body_ops, u64_u, u64_m, parent);
                    }
                    _ => {}
                }
            }
        }
        collect_u64_parents(ops, &u64_u, &u64_m, &mut u64_parent);

        let mut u64_contig4_root: Vec<Option<u32>> = vec![None; s.u64_cnt as usize];
        for i in 0..(s.u64_cnt as usize) {
            if u64_u[i] || u64_m[i] {
                continue;
            }
            if matches!(
                u64_affine[i],
                LaneAffine::Linear { stride: 4 } | LaneAffine::HalfLinear8 { stride: 4 }
            ) {
                continue;
            }
            let mut cur = i as u32;
            let mut steps = 0usize;
            while let Some(p) = u64_parent[cur as usize] {
                if u64_m[p as usize] || steps >= s.u64_cnt as usize {
                    break;
                }
                cur = p;
                steps += 1;
            }
            if !u64_m[cur as usize] && !u64_u[cur as usize] {
                u64_contig4_root[i] = Some(cur);
            }
        }
        let mut u64_emit_contig4 = vec![false; s.u64_cnt as usize];
        fn mark_contig4_roots(
            ops: &[CpuOp],
            lanes: u32,
            u32_u: &[bool],
            u64_u: &[bool],
            u32_af: &[LaneAffine],
            u64_af: &[LaneAffine],
            roots: &[Option<u32>],
            emit: &mut [bool],
        ) {
            for op in ops {
                match op {
                    CpuOp::LdGlobalU32 {
                        base, byte_offset, ..
                    } => {
                        let addr_af = u64_af[base.0 as usize]
                            .add_u64(u32_af[byte_offset.0 as usize]);
                        let statically_handled = matches!(
                            addr_af,
                            LaneAffine::Uniform | LaneAffine::Linear { stride: 4 }
                        ) || (lanes == 16
                            && matches!(
                                addr_af,
                                LaneAffine::QuadLinear4 { stride: 4 }
                                    | LaneAffine::HalfLinear8 { stride: 0 | 4 }
                            ));
                        if !statically_handled
                            && !u64_u[base.0 as usize]
                            && u32_u[byte_offset.0 as usize]
                        {
                            if let Some(root) = roots[base.0 as usize] {
                                emit[root as usize] = true;
                            }
                        }
                    }
                    CpuOp::IfElse {
                        then_ops, else_ops, ..
                    } => {
                        mark_contig4_roots(
                            then_ops, lanes, u32_u, u64_u, u32_af, u64_af, roots, emit,
                        );
                        mark_contig4_roots(
                            else_ops, lanes, u32_u, u64_u, u32_af, u64_af, roots, emit,
                        );
                    }
                    CpuOp::ForU32 { body_ops, .. }
                    | CpuOp::MmaMapElementsF32 { body_ops, .. }
                    | CpuOp::ExecutionModeScope { body_ops, .. } => {
                        mark_contig4_roots(
                            body_ops, lanes, u32_u, u64_u, u32_af, u64_af, roots, emit,
                        );
                    }
                    CpuOp::While {
                        cond_ops, body_ops, ..
                    } => {
                        mark_contig4_roots(
                            cond_ops, lanes, u32_u, u64_u, u32_af, u64_af, roots, emit,
                        );
                        mark_contig4_roots(
                            body_ops, lanes, u32_u, u64_u, u32_af, u64_af, roots, emit,
                        );
                    }
                    _ => {}
                }
            }
        }
        mark_contig4_roots(
            ops,
            lanes,
            &u32_u,
            &u64_u,
            &u32_affine,
            &u64_affine,
            &u64_contig4_root,
            &mut u64_emit_contig4,
        );

        Self {
            u16_masked: u16_m,
            u32_masked: u32_m,
            s32_masked: s32_m,
            u64_masked: u64_m,
            f32_masked: f32_m,
            f16x2_masked: f16x2_m,
            bf16x2_masked: bf16x2_m,
            u16_uniform: u16_u,
            u32_uniform: u32_u,
            s32_uniform: s32_u,
            u64_uniform: u64_u,
            f32_uniform: f32_u,
            f16x2_uniform: f16x2_u,
            u32_byte_msb_zero: u32_msb0,
            u32_affine,
            u64_affine,
            u64_contig4_root,
            u64_emit_contig4,
        }
    }
}

pub(super) struct CRenderer {
    target: CpuTarget,
    exact_math: bool,
    active_mode: Option<ExecutionModeKind>,
    out: String,
    indent: usize,
    regs: RegAnalysis,
    has_lane_exit: bool,
    cta_cf_id: u32,
}

impl CRenderer {
    pub(super) fn new(target: &CpuTarget) -> Self {
        Self {
            target: target.clone(),
            exact_math: false,
            active_mode: None,
            out: String::with_capacity(8192),
            indent: 0,
            regs: RegAnalysis::default(),
            has_lane_exit: false,
            cta_cf_id: 0,
        }
    }

    fn in_x86_amx_mode(&self) -> bool {
        self.active_mode == Some(ExecutionModeKind::TileConfig) && self.target.has_x86_amx()
    }

    fn emit_mode_enter(&mut self, edge: ExecutionModeEdge) {
        if edge.kind == ExecutionModeKind::TileConfig && self.target.has_x86_amx() {
            self.emit("#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__)");
            self.emit("{");
            self.indent += 1;
            self.emit("_Alignas(64) uint8_t _seismic_amx_cfg[64] = {0};");
            self.emit("_seismic_amx_cfg[0] = 1u;");
            self.emit("for (uint32_t _t = 0u; _t < 8u; ++_t) {");
            self.indent += 1;
            self.emit("uint16_t _cb = 64u;");
            self.emit("memcpy(&_seismic_amx_cfg[16u + _t * 2u], &_cb, 2u);");
            self.emit("_seismic_amx_cfg[48u + _t] = 16u;");
            self.indent -= 1;
            self.emit("}");
            self.emit("_tile_loadconfig((const void*)_seismic_amx_cfg);");
            self.indent -= 1;
            self.emit("}");
            self.emit("#endif");
        }
    }

    fn emit_mode_exit(&mut self, edge: ExecutionModeEdge) {
        if edge.kind == ExecutionModeKind::TileConfig && self.target.has_x86_amx() {
            self.emit("#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__)");
            self.emit("_tile_release();");
            self.emit("#endif");
        }
    }

    fn emit(&mut self, line: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(line);
        self.out.push('\n');
    }

    fn emit_u16_set(&mut self, dst: u32, expr: &str) {
        if self.regs.u16_uniform[dst as usize] {
            self.emit(&format!("u16_{dst} = {expr};"));
        } else if self.regs.u16_masked[dst as usize] {
            self.emit(&format!("u16_{dst} = sv_blend_u16(u16_{dst}, {expr}, active);"));
        } else {
            self.emit(&format!("u16_{dst} = {expr};"));
        }
    }

    fn emit_u32_set(&mut self, dst: u32, expr: &str) {
        if self.regs.u32_uniform[dst as usize] {
            self.emit(&format!("u32_{dst} = {expr};"));
        } else if self.regs.u32_masked[dst as usize] {
            self.emit(&format!("u32_{dst} = sv_blend_u32(u32_{dst}, {expr}, active);"));
        } else {
            self.emit(&format!("u32_{dst} = {expr};"));
        }
    }

    fn emit_s32_set(&mut self, dst: u32, expr: &str) {
        if self.regs.s32_uniform[dst as usize] {
            self.emit(&format!("s32_{dst} = {expr};"));
        } else if self.regs.s32_masked[dst as usize] {
            self.emit(&format!("s32_{dst} = sv_blend_s32(s32_{dst}, {expr}, active);"));
        } else {
            self.emit(&format!("s32_{dst} = {expr};"));
        }
    }

    fn emit_u64_set(&mut self, dst: u32, expr: &str) {
        if self.regs.u64_uniform[dst as usize] {
            self.emit(&format!("u64_{dst} = {expr};"));
        } else if self.regs.u64_masked[dst as usize] {
            self.emit(&format!("u64_{dst} = sv_blend_u64(u64_{dst}, {expr}, active);"));
        } else {
            self.emit(&format!("u64_{dst} = {expr};"));
            if self.regs.u64_emit_contig4[dst as usize] {
                self.emit(&format!("u64_{dst}_c4 = sv_check_contig4_u64(u64_{dst});"));
            }
        }
    }

    fn emit_f32_set(&mut self, dst: u32, expr: &str) {
        if self.regs.f32_uniform[dst as usize] {
            self.emit(&format!("f32_{dst} = {expr};"));
        } else if self.regs.f32_masked[dst as usize] {
            self.emit(&format!("f32_{dst} = sv_blend_f32(f32_{dst}, {expr}, active);"));
        } else {
            self.emit(&format!("f32_{dst} = {expr};"));
        }
    }

    fn emit_f16x2_set(&mut self, dst: u32, expr: &str) {
        if self.regs.f16x2_uniform[dst as usize] {
            self.emit(&format!("f16x2_{dst} = {expr};"));
        } else if self.regs.f16x2_masked[dst as usize] {
            self.emit(&format!(
                "f16x2_{dst} = sv_blend_u32(f16x2_{dst}, {expr}, active);"
            ));
        } else {
            self.emit(&format!("f16x2_{dst} = {expr};"));
        }
    }

    fn emit_bf16x2_set(&mut self, dst: u32, expr: &str) {
        if self.regs.bf16x2_masked[dst as usize] {
            self.emit(&format!(
                "bf16x2_{dst} = sv_blend_u32(bf16x2_{dst}, {expr}, active);"
            ));
        } else {
            self.emit(&format!("bf16x2_{dst} = {expr};"));
        }
    }

    fn u16_lane(&self, r: u32, lane: u32) -> String {
        if self.regs.u16_uniform[r as usize] {
            format!("u16_{r}")
        } else {
            format!("u16_{r}[{lane}]")
        }
    }
    fn u16_vec(&self, r: u32) -> String {
        if self.regs.u16_uniform[r as usize] {
            format!("sv_splat_u16(u16_{r})")
        } else {
            format!("u16_{r}")
        }
    }
    fn u32_lane(&self, r: u32, lane: u32) -> String {
        if self.regs.u32_uniform[r as usize] {
            format!("u32_{r}")
        } else {
            format!("u32_{r}[{lane}]")
        }
    }
    fn u32_vec(&self, r: u32) -> String {
        if self.regs.u32_uniform[r as usize] {
            format!("sv_splat_u32(u32_{r})")
        } else {
            format!("u32_{r}")
        }
    }
    fn s32_lane(&self, r: u32, lane: u32) -> String {
        if self.regs.s32_uniform[r as usize] {
            format!("s32_{r}")
        } else {
            format!("s32_{r}[{lane}]")
        }
    }
    fn s32_vec(&self, r: u32) -> String {
        if self.regs.s32_uniform[r as usize] {
            format!("sv_splat_s32(s32_{r})")
        } else {
            format!("s32_{r}")
        }
    }
    fn u64_lane(&self, r: u32, lane: u32) -> String {
        if self.regs.u64_uniform[r as usize] {
            format!("u64_{r}")
        } else {
            format!("u64_{r}[{lane}]")
        }
    }
    fn u64_vec(&self, r: u32) -> String {
        if self.regs.u64_uniform[r as usize] {
            format!("sv_splat_u64(u64_{r})")
        } else {
            format!("u64_{r}")
        }
    }
    fn f32_lane(&self, r: u32, lane: u32) -> String {
        if self.regs.f32_uniform[r as usize] {
            format!("f32_{r}")
        } else {
            format!("f32_{r}[{lane}]")
        }
    }
    fn f32_vec(&self, r: u32) -> String {
        if self.regs.f32_uniform[r as usize] {
            format!("sv_splat_f32(f32_{r})")
        } else {
            format!("f32_{r}")
        }
    }
    fn f16x2_lane(&self, r: u32, lane: u32) -> String {
        if self.regs.f16x2_uniform[r as usize] {
            format!("f16x2_{r}")
        } else {
            format!("f16x2_{r}[{lane}]")
        }
    }
    fn f16x2_vec(&self, r: u32) -> String {
        if self.regs.f16x2_uniform[r as usize] {
            format!("sv_splat_u32(f16x2_{r})")
        } else {
            format!("f16x2_{r}")
        }
    }

    fn sg_u32_vec(&self, r: u32) -> String {
        if self.regs.u32_uniform[r as usize] {
            format!("sv_splat_u32(sg_cur->u32_{r})")
        } else {
            format!("sg_cur->u32_{r}")
        }
    }

    fn render_cta_phase(&mut self, s: &CpuState, phase_ops: &[CpuOp], cp: &CrossPhaseState) {
        if phase_ops.is_empty() {
            return;
        }
        let uses = RegUseSet::collect(phase_ops);
        let phase_id = self.cta_cf_id;
        self.cta_cf_id += 1;
        self.emit(&format!("/* Barrier-split phase {phase_id} */"));
        self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
        self.indent += 1;
        self.emit("seismic_sg_state_t* sg_cur = &sg_states[sg];");
        self.emit("uint32_t active = sg_cur->active;");
        self.emit("if (active == 0u) continue;");
        self.emit("uint32_t tid_base = sg * SEISMIC_LANES;");
        for &i in uses.u16_r.union(&uses.u16_w) {
            let init = if cp.u16_in_state[i as usize] {
                format!("sg_cur->u16_{i}")
            } else if self.regs.u16_uniform[i as usize] {
                "0u".to_string()
            } else {
                "{0}".to_string()
            };
            if self.regs.u16_uniform[i as usize] {
                self.emit(&format!("uint16_t u16_{i} = {init};"));
            } else {
                self.emit(&format!("sv_u16 u16_{i} = {init};"));
            }
        }
        for &i in uses.u32_r.union(&uses.u32_w) {
            let init = if cp.u32_in_state[i as usize] {
                format!("sg_cur->u32_{i}")
            } else if self.regs.u32_uniform[i as usize] {
                "0u".to_string()
            } else {
                "{0}".to_string()
            };
            if self.regs.u32_uniform[i as usize] {
                self.emit(&format!("uint32_t u32_{i} = {init};"));
            } else {
                self.emit(&format!("sv_u32 u32_{i} = {init};"));
            }
        }
        for &i in uses.s32_r.union(&uses.s32_w) {
            let init = if cp.s32_in_state[i as usize] {
                format!("sg_cur->s32_{i}")
            } else if self.regs.s32_uniform[i as usize] {
                "0".to_string()
            } else {
                "{0}".to_string()
            };
            if self.regs.s32_uniform[i as usize] {
                self.emit(&format!("int32_t s32_{i} = {init};"));
            } else {
                self.emit(&format!("sv_s32 s32_{i} = {init};"));
            }
        }
        for &i in uses.u64_r.union(&uses.u64_w) {
            let init = if cp.u64_in_state[i as usize] {
                format!("sg_cur->u64_{i}")
            } else if self.regs.u64_uniform[i as usize] {
                "0ULL".to_string()
            } else {
                "{0}".to_string()
            };
            if self.regs.u64_uniform[i as usize] {
                self.emit(&format!("uint64_t u64_{i} = {init};"));
            } else {
                self.emit(&format!("sv_u64 u64_{i} = {init};"));
            }
        }
        for &i in uses.f32_r.union(&uses.f32_w) {
            let init = if cp.f32_in_state[i as usize] {
                format!("sg_cur->f32_{i}")
            } else if self.regs.f32_uniform[i as usize] {
                "0.0f".to_string()
            } else {
                "{0}".to_string()
            };
            if self.regs.f32_uniform[i as usize] {
                self.emit(&format!("float f32_{i} = {init};"));
            } else {
                self.emit(&format!("sv_f32 f32_{i} = {init};"));
            }
        }
        for &i in uses.f16x2_r.union(&uses.f16x2_w) {
            let init = if cp.f16x2_in_state[i as usize] {
                format!("sg_cur->f16x2_{i}")
            } else if self.regs.f16x2_uniform[i as usize] {
                "0u".to_string()
            } else {
                "{0}".to_string()
            };
            if self.regs.f16x2_uniform[i as usize] {
                self.emit(&format!("uint32_t f16x2_{i} = {init};"));
            } else {
                self.emit(&format!("sv_u32 f16x2_{i} = {init};"));
            }
        }
        for &i in uses.bf16x2_r.union(&uses.bf16x2_w) {
            let init = if cp.bf16x2_in_state[i as usize] {
                format!("sg_cur->bf16x2_{i}")
            } else {
                "{0}".to_string()
            };
            self.emit(&format!("sv_u32 bf16x2_{i} = {init};"));
        }
        for &i in uses.pred_r.union(&uses.pred_w) {
            let init = if cp.pred_in_state[i as usize] {
                format!("sg_cur->pred_{i}")
            } else {
                "0u".to_string()
            };
            self.emit(&format!("uint32_t pred_{i} = {init};"));
        }
        for tile in &s.mma_tiles {
            let tidx = tile.tile_id;
            if !uses.mma_tiles.contains(&tidx) {
                continue;
            }
            match tile.spec.acc {
                MatrixElem::S32 => {
                    self.emit(&format!("int32_t* const mma_s32_{tidx} = sg_cur->mma_s32_{tidx};"));
                }
                _ => {
                    self.emit(&format!("float* const mma_f32_{tidx} = sg_cur->mma_f32_{tidx};"));
                }
            }
        }
        self.render_ops(phase_ops);
        for &i in &uses.u16_w {
            if cp.u16_in_state[i as usize] {
                self.emit(&format!("sg_cur->u16_{i} = u16_{i};"));
            }
        }
        for &i in &uses.u32_w {
            if cp.u32_in_state[i as usize] {
                self.emit(&format!("sg_cur->u32_{i} = u32_{i};"));
            }
        }
        for &i in &uses.s32_w {
            if cp.s32_in_state[i as usize] {
                self.emit(&format!("sg_cur->s32_{i} = s32_{i};"));
            }
        }
        for &i in &uses.u64_w {
            if cp.u64_in_state[i as usize] {
                self.emit(&format!("sg_cur->u64_{i} = u64_{i};"));
            }
        }
        for &i in &uses.f32_w {
            if cp.f32_in_state[i as usize] {
                self.emit(&format!("sg_cur->f32_{i} = f32_{i};"));
            }
        }
        for &i in &uses.f16x2_w {
            if cp.f16x2_in_state[i as usize] {
                self.emit(&format!("sg_cur->f16x2_{i} = f16x2_{i};"));
            }
        }
        for &i in &uses.bf16x2_w {
            if cp.bf16x2_in_state[i as usize] {
                self.emit(&format!("sg_cur->bf16x2_{i} = bf16x2_{i};"));
            }
        }
        for &i in &uses.pred_w {
            if cp.pred_in_state[i as usize] {
                self.emit(&format!("sg_cur->pred_{i} = pred_{i};"));
            }
        }
        self.indent -= 1;
        self.emit("}");
    }

    fn render_cta_ops(&mut self, s: &CpuState, ops: &[CpuOp], depth: usize, cp: &CrossPhaseState) {
        let mut start = 0usize;
        for (idx, op) in ops.iter().enumerate() {
            if !op_contains_barrier(op) {
                continue;
            }
            self.render_cta_phase(s, &ops[start..idx], cp);
            start = idx + 1;
            match op {
                CpuOp::Barrier { scope, domain } => {
                    self.emit(c_fence_for_barrier(*scope, *domain));
                }
                CpuOp::ExecutionModeScope { edge, body_ops, .. } => {
                    let prev_mode = self.active_mode;
                    self.emit(&format!(
                        "{{ /* execution_mode_scope {:?} clobbers_vector_regs={} */",
                        edge.kind, edge.clobbers_vector_regs
                    ));
                    self.indent += 1;
                    self.emit_mode_enter(*edge);
                    self.active_mode = Some(edge.kind);
                    self.render_cta_ops(s, body_ops, depth, cp);
                    self.active_mode = prev_mode;
                    self.emit_mode_exit(*edge);
                    self.indent -= 1;
                    self.emit("}");
                }
                CpuOp::IfElse {
                    pred,
                    then_ops,
                    else_ops,
                } => {
                    let id = self.cta_cf_id;
                    self.cta_cf_id += 1;
                    let has_else = !else_ops.is_empty();
                    self.emit("{");
                    self.indent += 1;
                    self.emit(&format!("uint32_t _any_then_{id} = 0u;"));
                    if has_else {
                        self.emit(&format!("uint32_t _any_else_{id} = 0u;"));
                    }
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit("seismic_sg_state_t* sg_cur = &sg_states[sg];");
                    self.emit("uint32_t _sa = sg_cur->active;");
                    self.emit(&format!("uint32_t _pr = sg_cur->pred_{};", pred.0));
                    self.emit(&format!("sg_cur->saved_active[{depth}] = _sa;"));
                    self.emit("uint32_t _tm = _sa & _pr;");
                    self.emit("sg_cur->active = _tm;");
                    self.emit(&format!("_any_then_{id} |= _tm;"));
                    if has_else {
                        self.emit("uint32_t _em = _sa & ~_pr;");
                        self.emit(&format!("sg_cur->saved_aux[{depth}] = _em;"));
                        self.emit(&format!("_any_else_{id} |= _em;"));
                    }
                    self.indent -= 1;
                    self.emit("}");
                    if !then_ops.is_empty() {
                        self.emit(&format!("if (_any_then_{id} != 0u) {{"));
                        self.indent += 1;
                        self.render_cta_ops(s, then_ops, depth + 1, cp);
                        self.indent -= 1;
                        self.emit("}");
                    }
                    if has_else {
                        self.emit(&format!("if (_any_else_{id} != 0u) {{"));
                        self.indent += 1;
                        self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                        self.indent += 1;
                        self.emit(&format!(
                            "sg_states[sg].active = sg_states[sg].saved_aux[{depth}];"
                        ));
                        self.indent -= 1;
                        self.emit("}");
                        self.render_cta_ops(s, else_ops, depth + 1, cp);
                        self.indent -= 1;
                        self.emit("}");
                    }
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit(&format!(
                        "sg_states[sg].active = sg_states[sg].saved_active[{depth}];"
                    ));
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                }
                CpuOp::ForU32 {
                    iter_reg,
                    init,
                    limit,
                    step,
                    unroll,
                    body_ops,
                } => {
                    let id = self.cta_cf_id;
                    self.cta_cf_id += 1;
                    let is_uniform_loop = self.regs.u32_uniform[iter_reg.0 as usize]
                        && self.regs.u32_uniform[init.0 as usize]
                        && self.regs.u32_uniform[limit.0 as usize]
                        && self.regs.u32_uniform[step.0 as usize];
                    self.emit("{");
                    self.indent += 1;
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit("seismic_sg_state_t* sg_cur = &sg_states[sg];");
                    self.emit("uint32_t _sa = sg_cur->active;");
                    self.emit(&format!("sg_cur->saved_active[{depth}] = _sa;"));
                    self.emit("if (_sa != 0u) {");
                    self.indent += 1;
                    if is_uniform_loop {
                        self.emit(&format!(
                            "sg_cur->u32_{} = sg_cur->u32_{};",
                            iter_reg.0, init.0
                        ));
                    } else {
                        let v_init = self.sg_u32_vec(init.0);
                        self.emit(&format!(
                            "sg_cur->u32_{} = sv_blend_u32(sg_cur->u32_{}, {v_init}, _sa);",
                            iter_reg.0, iter_reg.0
                        ));
                    }
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                    if *unroll == Some(1) {
                        self.out.push_str(
                            "#if defined(__clang__)\n#pragma clang loop unroll(disable)\n#elif defined(__GNUC__)\n#pragma GCC unroll 1\n#endif\n",
                        );
                    }
                    self.emit("for (;;) {");
                    self.indent += 1;
                    self.emit(&format!("uint32_t _any_iter_{id} = 0u;"));
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit("seismic_sg_state_t* sg_cur = &sg_states[sg];");
                    self.emit(&format!("uint32_t _sa = sg_cur->saved_active[{depth}];"));
                    if is_uniform_loop {
                        self.emit(&format!(
                            "uint32_t _im = (_sa != 0u && sg_cur->u32_{} < sg_cur->u32_{}) ? _sa : 0u;",
                            iter_reg.0, limit.0
                        ));
                    } else {
                        let v_lim = self.sg_u32_vec(limit.0);
                        self.emit(&format!(
                            "uint32_t _im = (_sa != 0u) ? (_sa & sv_cmp_u32(sg_cur->u32_{}, {v_lim}, 2u)) : 0u;",
                            iter_reg.0
                        ));
                    }
                    self.emit("sg_cur->active = _im;");
                    self.emit(&format!("sg_cur->saved_aux[{depth}] = _im;"));
                    self.emit(&format!("_any_iter_{id} |= _im;"));
                    self.indent -= 1;
                    self.emit("}");
                    self.emit(&format!("if (_any_iter_{id} == 0u) break;"));
                    self.render_cta_ops(s, body_ops, depth + 1, cp);
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit("seismic_sg_state_t* sg_cur = &sg_states[sg];");
                    self.emit(&format!("uint32_t _im = sg_cur->saved_aux[{depth}];"));
                    self.emit("if (_im != 0u) {");
                    self.indent += 1;
                    if is_uniform_loop {
                        self.emit(&format!(
                            "sg_cur->u32_{} += sg_cur->u32_{};",
                            iter_reg.0, step.0
                        ));
                    } else {
                        let v_step = self.sg_u32_vec(step.0);
                        self.emit(&format!(
                            "sg_cur->u32_{} = sv_blend_u32(sg_cur->u32_{}, sg_cur->u32_{} + {v_step}, _im);",
                            iter_reg.0, iter_reg.0, iter_reg.0
                        ));
                    }
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit(&format!(
                        "sg_states[sg].active = sg_states[sg].saved_active[{depth}];"
                    ));
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                }
                CpuOp::While {
                    cond_ops,
                    cond_pred,
                    body_ops,
                } => {
                    let id = self.cta_cf_id;
                    self.cta_cf_id += 1;
                    self.emit("{");
                    self.indent += 1;
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit(&format!(
                        "sg_states[sg].saved_active[{depth}] = sg_states[sg].active;"
                    ));
                    self.indent -= 1;
                    self.emit("}");
                    self.emit("for (;;) {");
                    self.indent += 1;
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit(&format!(
                        "sg_states[sg].active = sg_states[sg].saved_active[{depth}];"
                    ));
                    self.indent -= 1;
                    self.emit("}");
                    self.render_cta_ops(s, cond_ops, depth + 1, cp);
                    self.emit(&format!("uint32_t _any_loop_{id} = 0u;"));
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit("seismic_sg_state_t* sg_cur = &sg_states[sg];");
                    self.emit(&format!(
                        "uint32_t _lm = sg_cur->saved_active[{depth}] & sg_cur->pred_{};",
                        cond_pred.0
                    ));
                    self.emit("sg_cur->active = _lm;");
                    self.emit(&format!("_any_loop_{id} |= _lm;"));
                    self.indent -= 1;
                    self.emit("}");
                    self.emit(&format!("if (_any_loop_{id} == 0u) break;"));
                    self.render_cta_ops(s, body_ops, depth + 1, cp);
                    self.indent -= 1;
                    self.emit("}");
                    self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
                    self.indent += 1;
                    self.emit(&format!(
                        "sg_states[sg].active = sg_states[sg].saved_active[{depth}];"
                    ));
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                }
                _ => unreachable!("op_contains_barrier only matches Barrier/IfElse/ForU32/While/MmaMapElementsF32, and MmaMapElementsF32 is rejected upfront"),
            }
        }
        self.render_cta_phase(s, &ops[start..], cp);
    }

    pub(super) fn render_module(&mut self, s: &CpuState) -> Result<String, String> {
        let lanes = self.target.simd_lanes;
        let entry = sanitize_c_ident(&s.kernel_name);
        let root_ops = &s.block_stack[0];
        self.regs = RegAnalysis::analyze(s, root_ops);

        self.has_lane_exit = s.verifier.has_lane_exit();
        if self.has_lane_exit {
            // Affine address shortcuts may read a base from lane zero,
            // which can already have exited before the base is computed.
            self.regs.u32_affine.fill(LaneAffine::Unknown);
            self.regs.u64_affine.fill(LaneAffine::Unknown);
            self.regs.u64_emit_contig4.fill(false);
        }
        let single_subgroup = s
            .meta
            .is_some_and(|m| m.block_threads > 0 && m.block_threads.div_ceil(lanes) == 1);
        let has_any_barrier = ops_contain_barrier(root_ops);

        if !single_subgroup && has_barrier_inside_mma_map(root_ops) {
            return Err(
                "CpuOp::Barrier inside MmaMapElementsF32 is unsupported for multi-subgroup C11 execution"
                    .to_string(),
            );
        }

        self.exact_math = s.exact_math;
        let has_smem = s.next_shared_offset > 0;
        let smem_size = s.next_shared_offset.max(64);
        let needs_phase_split = !single_subgroup && has_any_barrier;
        let max_cf_depth = if needs_phase_split {
            max_barrier_cf_depth(root_ops)
        } else {
            0
        };
        if needs_phase_split {
            self.regs.u64_emit_contig4.fill(false);
        }

        let _ = writeln!(
            self.out,
            "/* Seismic CPU native C11 + SIMD kernel: {} (target={}, simd_lanes={}) */",
            entry,
            self.target.target_str(),
            lanes
        );
        let _ = writeln!(self.out, "#define SEISMIC_LANES {lanes}u");
        let b2u = |v: bool| if v { 1u32 } else { 0u32 };
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_AVX2 {}", b2u(self.target.is_avx2_tier()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_AVX512 {}", b2u(self.target.is_avx512_tier()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_X86_VNNI {}", b2u(self.target.has_x86_vnni_u8s8()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_X86_VNNI_INT8 {}", b2u(self.target.has_x86_vnni_s8s8()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_X86_BF16 {}", b2u(self.target.has_x86_avx512_bf16()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_X86_FP16 {}", b2u(self.target.has_x86_avx512_fp16()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_X86_AMX {}", b2u(self.target.has_x86_amx()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_ARM_NEON {}", b2u(self.target.is_aarch64()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_ARM_SDOT {}", b2u(self.target.has_arm_sdot()));
        let arm_udot = self.target.is_aarch64()
            && self.target.has_packed_dot_32bit(
                seismic_operand::recipe::PackedDotSignMode::UnsignedUnsigned,
            );
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_ARM_UDOT {}", b2u(arm_udot));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_ARM_USDOT {}", b2u(self.target.has_arm_usdot()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_ARM_I8MM {}", b2u(self.target.has_arm_smmla() || self.target.has_arm_usdot()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_ARM_BF16 {}", b2u(self.target.has_arm_bfmmla()));
        let _ = writeln!(self.out, "#define SEISMIC_TARGET_ARM_SME2 {}", b2u(self.target.has_arm_sme()));
        // Keep the arithmetic contract in the source digest and every C
        // consumer, including standalone replay. Explicit fmaf remains fused.
        if self.exact_math {
            self.out.push_str(EXACT_FLOAT_MODE);
        }
        self.out.push_str(C_PREAMBLE);
        if self.target.has_x86_amx() {
            // GCC's AMX intrinsics can pass only the address and stride
            // to inline assembly. Make the pointed-to panel observable
            // through the read, including stack-packed and padded tails.
            // Empty asm constrains the optimizer without a hardware fence.
            self.out.push_str(r#"
#define SEISMIC_TILE_LOAD(tile, ptr, pitch) do { \
    const void *seismic_panel = (ptr); \
    __asm__ __volatile__("" : : "r"(seismic_panel) : "memory"); \
    _tile_loadd(tile, seismic_panel, pitch); \
    __asm__ __volatile__("" : : : "memory"); \
} while (0)
"#);
        }
        self.out.push('\n');
        for (name, values) in &s.const_u32_tables {
            let _ = write!(self.out, "static const uint32_t {name}[{}] = {{", values.len());
            for (i, &v) in values.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                let _ = write!(self.out, "0x{v:08X}u");
            }
            let _ = writeln!(self.out, "}};\n");
        }

        let _ = writeln!(
            self.out,
            "static inline void {entry}__cta(const uint64_t* __restrict__ bufs, const uint64_t* __restrict__ words, uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {{"
        );
        self.indent = 1;

        self.emit("if (block_x == 0u) return;");
        if single_subgroup && has_any_barrier {
            self.emit("if (block_x > SEISMIC_LANES) abort();");
        }
        if has_smem {
            self.emit(&format!(
                "_Alignas(64) uint8_t smem[{smem_size}]; memset(smem, 0, sizeof(smem));"
            ));
        }

        if needs_phase_split {
            // Phase-split across CpuOp::Barrier boundaries (both top-level and inside
            // structured if/for/while control flow) so every active subgroup `0..n_sg`
            // reaches each barrier before ANY subgroup proceeds past it.
            // Only registers live across phases (or referenced by CTA-level control flow)
            // are stored in `seismic_sg_state_t`; phase-local SSA temporaries stay pure
            // local variables inside their phase loop.
            let cp = CrossPhaseState::analyze(s, root_ops);
            self.emit("typedef struct {");
            self.indent += 1;
            self.emit("_Alignas(64) uint32_t active;");
            if max_cf_depth > 0 {
                self.emit(&format!("uint32_t saved_active[{max_cf_depth}];"));
                self.emit(&format!("uint32_t saved_aux[{max_cf_depth}];"));
            }
            for i in 0..s.u16_cnt {
                if !cp.u16_in_state[i as usize] {
                    continue;
                }
                if self.regs.u16_uniform[i as usize] {
                    self.emit(&format!("uint16_t u16_{i};"));
                } else {
                    self.emit(&format!("sv_u16 u16_{i};"));
                }
            }
            for i in 0..s.u32_cnt {
                if !cp.u32_in_state[i as usize] {
                    continue;
                }
                if self.regs.u32_uniform[i as usize] {
                    self.emit(&format!("uint32_t u32_{i};"));
                } else {
                    self.emit(&format!("sv_u32 u32_{i};"));
                }
            }
            for i in 0..s.s32_cnt {
                if !cp.s32_in_state[i as usize] {
                    continue;
                }
                if self.regs.s32_uniform[i as usize] {
                    self.emit(&format!("int32_t s32_{i};"));
                } else {
                    self.emit(&format!("sv_s32 s32_{i};"));
                }
            }
            for i in 0..s.u64_cnt {
                if !cp.u64_in_state[i as usize] {
                    continue;
                }
                if self.regs.u64_uniform[i as usize] {
                    self.emit(&format!("uint64_t u64_{i};"));
                } else {
                    self.emit(&format!("sv_u64 u64_{i};"));
                }
            }
            for i in 0..s.f32_cnt {
                if !cp.f32_in_state[i as usize] {
                    continue;
                }
                if self.regs.f32_uniform[i as usize] {
                    self.emit(&format!("float f32_{i};"));
                } else {
                    self.emit(&format!("sv_f32 f32_{i};"));
                }
            }
            for i in 0..s.f16x2_cnt {
                if !cp.f16x2_in_state[i as usize] {
                    continue;
                }
                if self.regs.f16x2_uniform[i as usize] {
                    self.emit(&format!("uint32_t f16x2_{i};"));
                } else {
                    self.emit(&format!("sv_u32 f16x2_{i};"));
                }
            }
            for i in 0..s.bf16x2_cnt {
                if !cp.bf16x2_in_state[i as usize] {
                    continue;
                }
                self.emit(&format!("sv_u32 bf16x2_{i};"));
            }
            for i in 0..s.pred_cnt {
                if !cp.pred_in_state[i as usize] {
                    continue;
                }
                self.emit(&format!("uint32_t pred_{i};"));
            }
            for tile in &s.mma_tiles {
                let tidx = tile.tile_id;
                let total = tile.total_elems();
                match tile.spec.acc {
                    MatrixElem::S32 => {
                        self.emit(&format!("_Alignas(64) int32_t mma_s32_{tidx}[{total}];"));
                    }
                    _ => {
                        self.emit(&format!("_Alignas(64) float mma_f32_{tidx}[{total}];"));
                    }
                }
            }
            self.indent -= 1;
            self.emit("} seismic_sg_state_t;");

            let mma_bytes: usize = s.mma_tiles.iter().map(|t| t.total_elems() * 4).sum();
            let est_state_bytes = 64
                + max_cf_depth * 8
                + cp.state_reg_count() * 128
                + cp.state_pred_count() * 4
                + mma_bytes;
            let use_inline_stack = est_state_bytes <= 4096;

            self.emit("uint32_t n_sg = (block_x + SEISMIC_LANES - 1u) / SEISMIC_LANES;");
            self.emit("size_t sg_bytes = (size_t)n_sg * sizeof(seismic_sg_state_t);");
            if use_inline_stack {
                self.emit("_Alignas(64) seismic_sg_state_t sg_inline[16];");
                self.emit("seismic_sg_state_t* sg_states = (n_sg <= 16u) ? sg_inline : (seismic_sg_state_t*)aligned_alloc(64u, sg_bytes);");
                self.emit("if (!sg_states) abort();");
                self.emit("memset(sg_states, 0, sg_bytes);");
            } else {
                self.emit("seismic_sg_state_t* sg_states = (seismic_sg_state_t*)aligned_alloc(64u, sg_bytes);");
                self.emit("if (!sg_states) abort();");
                self.emit("memset(sg_states, 0, sg_bytes);");
            }

            self.emit("for (uint32_t sg = 0u; sg < n_sg; ++sg) {");
            self.indent += 1;
            self.emit("uint32_t tid_base = sg * SEISMIC_LANES;");
            self.emit("uint32_t rem = (tid_base < block_x) ? (block_x - tid_base) : 0u;");
            self.emit("sg_states[sg].active = (rem >= SEISMIC_LANES) ? ((1u << SEISMIC_LANES) - 1u) : ((1u << rem) - 1u);");
            self.indent -= 1;
            self.emit("}");

            let prev_mode = self.active_mode;
            if let Some(edge) = s.kernel_mode_edge {
                self.emit_mode_enter(edge);
                self.active_mode = Some(edge.kind);
            }
            self.render_cta_ops(s, root_ops, 0, &cp);
            if let Some(edge) = s.kernel_mode_edge {
                self.active_mode = prev_mode;
                self.emit_mode_exit(edge);
            }

            if use_inline_stack {
                self.emit("if (sg_states != sg_inline) { free(sg_states); }");
            } else {
                self.emit("free(sg_states);");
            }
            self.indent -= 1;
            self.emit("}");
        } else {
            let prev_mode = self.active_mode;
            if let Some(edge) = s.kernel_mode_edge {
                self.emit_mode_enter(edge);
                self.active_mode = Some(edge.kind);
            }
            self.emit("for (uint32_t tid_base = 0u; tid_base < block_x; tid_base += SEISMIC_LANES) {");
            self.indent += 1;

            self.emit("uint32_t rem = block_x - tid_base;");
            self.emit("uint32_t active = (rem >= SEISMIC_LANES) ? ((1u << SEISMIC_LANES) - 1u) : ((1u << rem) - 1u);");

            if self.has_lane_exit {
                self.emit("uint32_t live = active;");
            }

            // Declare SSA / mutable registers: uniform values are native C scalars (zero ZMM bloat);
            // lane-varying values are pure SIMD value types (zero stack arrays).
            for i in 0..s.u16_cnt {
                if self.regs.u16_uniform[i as usize] {
                    self.emit(&format!("uint16_t u16_{i} = 0u;"));
                } else {
                    self.emit(&format!("sv_u16 u16_{i} = {{0}};"));
                }
            }
            for i in 0..s.u32_cnt {
                if self.regs.u32_uniform[i as usize] {
                    self.emit(&format!("uint32_t u32_{i} = 0u;"));
                } else {
                    self.emit(&format!("sv_u32 u32_{i} = {{0}};"));
                }
            }
            for i in 0..s.s32_cnt {
                if self.regs.s32_uniform[i as usize] {
                    self.emit(&format!("int32_t s32_{i} = 0;"));
                } else {
                    self.emit(&format!("sv_s32 s32_{i} = {{0}};"));
                }
            }
            for i in 0..s.u64_cnt {
                if self.regs.u64_uniform[i as usize] {
                    self.emit(&format!("uint64_t u64_{i} = 0ULL;"));
                } else {
                    self.emit(&format!("sv_u64 u64_{i} = {{0}};"));
                    if self.regs.u64_emit_contig4[i as usize] {
                        self.emit(&format!("uint8_t u64_{i}_c4 = 0u;"));
                    }
                }
            }
            for i in 0..s.f32_cnt {
                if self.regs.f32_uniform[i as usize] {
                    self.emit(&format!("float f32_{i} = 0.0f;"));
                } else {
                    self.emit(&format!("sv_f32 f32_{i} = {{0}};"));
                }
            }
            for i in 0..s.f16x2_cnt {
                if self.regs.f16x2_uniform[i as usize] {
                    self.emit(&format!("uint32_t f16x2_{i} = 0u;"));
                } else {
                    self.emit(&format!("sv_u32 f16x2_{i} = {{0}};"));
                }
            }
            for i in 0..s.bf16x2_cnt {
                self.emit(&format!("sv_u32 bf16x2_{i} = {{0}};"));
            }
            for i in 0..s.pred_cnt {
                self.emit(&format!("uint32_t pred_{i} = 0u;"));
            }
            for tile in &s.mma_tiles {
                let tidx = tile.tile_id;
                let total = tile.total_elems();
                match tile.spec.acc {
                    MatrixElem::S32 => {
                        self.emit(&format!("_Alignas(64) int32_t mma_s32_{tidx}[{total}] = {{0}};"));
                    }
                    _ => {
                        self.emit(&format!("_Alignas(64) float mma_f32_{tidx}[{total}] = {{0}};"));
                    }
                }
            }

            self.render_ops(root_ops);

            self.indent -= 1;
            self.emit("}");
            if let Some(edge) = s.kernel_mode_edge {
                self.active_mode = prev_mode;
                self.emit_mode_exit(edge);
            }
            self.indent -= 1;
            self.emit("}");
        }

        // Exported single-CTA entry point and multi-core grid dispatcher over the
        // `static inline` `{entry}__cta` body (avoids `-fPIC` ELF PLT calls per CTA).
        // When `grid_y > 1` and `grid_x * grid_z >= nw`, partition strictly along
        // `(cx, cz)` via atomic work-stealing (`__atomic_fetch_add`) and sweep all
        // `cy in 0..grid_y` locally on one core so every core keeps its `W[cx]`
        // weight tile 100% hot in private L2 without splitting `cy` across cores.
        // Otherwise use Guided Self-Scheduling (`chunk = max(1, remaining / (2 * nw))`)
        // so early steals stream contiguous tiles through the L2 hardware prefetcher
        // with minimal atomic contention while tail steals taper smoothly to 1 tile
        // for zero straggler imbalance.
        self.out.push_str("\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n");
        // The same renderer can emit several packet widths. Carry the actual
        // width in the module even when the source has been evicted.
        let _ = writeln!(self.out, "const uint32_t {entry}__lanes = SEISMIC_LANES;");
        let _ = writeln!(
            self.out,
            "void {entry}(const uint64_t* __restrict__ bufs, const uint64_t* __restrict__ words, uint32_t cta_x, uint32_t cta_y, uint32_t cta_z, uint32_t block_x) {{\n    {entry}__cta(bufs, words, cta_x, cta_y, cta_z, block_x);\n}}"
        );
        let _ = writeln!(
            self.out,
            "\nvoid {entry}__grid(const uint64_t* __restrict__ bufs, const uint64_t* __restrict__ words, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint32_t block_x, uint32_t worker_id, uint32_t num_workers, uint64_t* next_tile) {{"
        );
        self.out.push_str(&format!(
            "    if (grid_x == 0u || grid_y == 0u || grid_z == 0u) return;\n\
             \x20   uint32_t nw = num_workers ? num_workers : 1u;\n\
             \x20   if (worker_id >= nw) return;\n\
             \x20   uint32_t dynamic = (next_tile != NULL && nw > 1u);\n\
             \x20   uint64_t xz = (uint64_t)grid_x * (uint64_t)grid_z;\n\
             \x20   if (grid_y > 1u && xz >= (uint64_t)nw) {{\n\
             \x20       for (;;) {{\n\
             \x20           uint64_t base, end;\n\
             \x20           if (dynamic) {{\n\
             \x20               base = __atomic_fetch_add(next_tile, 1ULL, __ATOMIC_RELAXED);\n\
             \x20               if (base >= xz) break;\n\
             \x20               end = base + 1ULL;\n\
             \x20           }} else {{\n\
             \x20               base = (xz * (uint64_t)worker_id) / (uint64_t)nw;\n\
             \x20               end = (xz * (uint64_t)(worker_id + 1u)) / (uint64_t)nw;\n\
             \x20           }}\n\
             \x20           for (uint64_t tile = base; tile < end; ++tile) {{\n\
             \x20               uint32_t cz = (uint32_t)(tile / (uint64_t)grid_x);\n\
             \x20               uint32_t cx = (uint32_t)(tile % (uint64_t)grid_x);\n\
             \x20               for (uint32_t cy = 0u; cy < grid_y; ++cy) {{\n\
             \x20                   {entry}__cta(bufs, words, cx, cy, cz, block_x);\n\
             \x20               }}\n\
             \x20           }}\n\
             \x20           if (!dynamic) break;\n\
             \x20       }}\n\
             \x20       return;\n\
             \x20   }}\n\
             \x20   uint64_t xy = (uint64_t)grid_x * (uint64_t)grid_y;\n\
             \x20   uint64_t total = xy * (uint64_t)grid_z;\n\
             \x20   for (;;) {{\n\
             \x20       uint64_t base, end;\n\
             \x20       if (dynamic) {{\n\
             \x20           uint64_t done = __atomic_load_n(next_tile, __ATOMIC_RELAXED);\n\
             \x20           if (done >= total) break;\n\
             \x20           uint64_t chunk = (total - done) / ((uint64_t)nw * 2ULL);\n\
             \x20           if (chunk < 1ULL) chunk = 1ULL;\n\
             \x20           base = __atomic_fetch_add(next_tile, chunk, __ATOMIC_RELAXED);\n\
             \x20           if (base >= total) break;\n\
             \x20           end = base + chunk;\n\
             \x20           if (end > total) end = total;\n\
             \x20       }} else {{\n\
             \x20           base = (total * (uint64_t)worker_id) / (uint64_t)nw;\n\
             \x20           end = (total * (uint64_t)(worker_id + 1u)) / (uint64_t)nw;\n\
             \x20       }}\n\
             \x20       for (uint64_t idx = base; idx < end; ++idx) {{\n\
             \x20           uint32_t cx, cy, cz;\n\
             \x20           if (grid_y == 1u && grid_z == 1u) {{\n\
             \x20               cx = (uint32_t)idx;\n\
             \x20               cy = 0u;\n\
             \x20               cz = 0u;\n\
             \x20           }} else {{\n\
             \x20               cz = (uint32_t)(idx / xy);\n\
             \x20               uint64_t rem = idx % xy;\n\
             \x20               cx = (uint32_t)(rem / (uint64_t)grid_y);\n\
             \x20               cy = (uint32_t)(rem % (uint64_t)grid_y);\n\
             \x20           }}\n\
             \x20           {entry}__cta(bufs, words, cx, cy, cz, block_x);\n\
             \x20       }}\n\
             \x20       if (!dynamic) break;\n\
             \x20   }}\n\
             }}\n"
        ));
        self.out.push_str("#ifdef __cplusplus\n}\n#endif\n");
        Ok(std::mem::take(&mut self.out))
    }

    fn render_ops(&mut self, ops: &[CpuOp]) {
        // Each branch has a local mask. A fully retired arm must skip
        // even scalar operations while leaving sibling arms runnable.
        let may_retire = |op: &CpuOp| matches!(op,
            CpuOp::ExitUnless { .. } | CpuOp::IfElse { .. } | CpuOp::ForU32 { .. }
            | CpuOp::While { .. } | CpuOp::ExecutionModeScope { .. });
        let scoped = self.has_lane_exit && ops.iter().any(may_retire);
        if scoped {
            self.emit("do {");
            self.indent += 1;
        }
        for op in ops {
            self.render_op(op);
            if scoped && may_retire(op) {
                self.emit("active &= live;");
                self.emit("if (active == 0u) break;");
            }
        }
        if scoped {
            self.indent -= 1;
            self.emit("} while (0);");
        }
    }

    fn render_op(&mut self, op: &CpuOp) {
        match op {
            CpuOp::LoadBufBase { dst, ordinal } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    self.emit_u64_set(dst.0, &format!("bufs[{ordinal}]"));
                } else {
                    self.emit_u64_set(dst.0, &format!("sv_splat_u64(bufs[{ordinal}])"));
                }
            }
            CpuOp::LoadParamU32 { dst, word_idx } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    self.emit_u32_set(dst.0, &format!("(uint32_t)words[{word_idx}]"));
                } else {
                    self.emit_u32_set(dst.0, &format!("sv_splat_u32((uint32_t)words[{word_idx}])"));
                }
            }
            CpuOp::LoadParamU64 { dst, word_idx } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    self.emit_u64_set(dst.0, &format!("words[{word_idx}]"));
                } else {
                    self.emit_u64_set(dst.0, &format!("sv_splat_u64(words[{word_idx}])"));
                }
            }
            CpuOp::LoadParamF32 { dst, word_idx } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    self.emit_f32_set(
                        dst.0,
                        &format!("seismic_u32_to_f32((uint32_t)words[{word_idx}])"),
                    );
                } else {
                    self.emit_f32_set(
                        dst.0,
                        &format!("sv_splat_f32(seismic_u32_to_f32((uint32_t)words[{word_idx}]))"),
                    );
                }
            }
            CpuOp::ConstU32 { dst, val } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    self.emit_u32_set(dst.0, &format!("0x{val:08x}u"));
                } else {
                    self.emit_u32_set(dst.0, &format!("sv_splat_u32(0x{val:08x}u)"));
                }
            }
            CpuOp::ConstS32 { dst, val } => {
                let bits = *val as u32;
                if self.regs.s32_uniform[dst.0 as usize] {
                    self.emit_s32_set(dst.0, &format!("(int32_t)0x{bits:08x}u"));
                } else {
                    self.emit_s32_set(dst.0, &format!("sv_splat_s32((int32_t)0x{bits:08x}u)"));
                }
            }
            CpuOp::ConstU64 { dst, val } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    self.emit_u64_set(dst.0, &format!("0x{val:016x}ULL"));
                } else {
                    self.emit_u64_set(dst.0, &format!("sv_splat_u64(0x{val:016x}ULL)"));
                }
            }
            CpuOp::ConstF32 { dst, val } => {
                let bits = val.to_bits();
                if self.regs.f32_uniform[dst.0 as usize] {
                    self.emit_f32_set(dst.0, &format!("seismic_u32_to_f32(0x{bits:08x}u)"));
                } else {
                    self.emit_f32_set(
                        dst.0,
                        &format!("sv_splat_f32(seismic_u32_to_f32(0x{bits:08x}u))"),
                    );
                }
            }
            CpuOp::ConstPred { dst, val } => {
                if *val {
                    self.emit(&format!("pred_{} = (pred_{} & ~active) | active;", dst.0, dst.0));
                } else {
                    self.emit(&format!("pred_{} = pred_{} & ~active;", dst.0, dst.0));
                }
            }
            CpuOp::MovF32 { dst, src } => {
                let expr = if self.regs.f32_uniform[dst.0 as usize] {
                    self.f32_lane(src.0, 0)
                } else {
                    self.f32_vec(src.0)
                };
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::MovF16x2 { dst, src } => {
                let expr = if self.regs.f16x2_uniform[dst.0 as usize] {
                    self.f16x2_lane(src.0, 0)
                } else {
                    self.f16x2_vec(src.0)
                };
                self.emit_f16x2_set(dst.0, &expr);
            }
            CpuOp::MovU32 { dst, src } => {
                let expr = if self.regs.u32_uniform[dst.0 as usize] {
                    self.u32_lane(src.0, 0)
                } else {
                    self.u32_vec(src.0)
                };
                self.emit_u32_set(dst.0, &expr);
            }
            CpuOp::MovU64 { dst, src } => {
                let expr = if self.regs.u64_uniform[dst.0 as usize] {
                    self.u64_lane(src.0, 0)
                } else {
                    self.u64_vec(src.0)
                };
                self.emit_u64_set(dst.0, &expr);
            }
            CpuOp::AddU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("({} + {})", self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} + {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::SubU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("({} - {})", self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} - {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::MulU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("({} * {})", self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} * {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::ShlU32 { dst, a, shift } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "({} << ({} & 31u))",
                        self.u32_lane(a.0, 0),
                        self.u32_lane(shift.0, 0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "({} << ({} & sv_splat_u32(31u)))",
                        self.u32_vec(a.0),
                        self.u32_vec(shift.0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::ShrU32 { dst, a, shift } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "({} >> ({} & 31u))",
                        self.u32_lane(a.0, 0),
                        self.u32_lane(shift.0, 0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "({} >> ({} & sv_splat_u32(31u)))",
                        self.u32_vec(a.0),
                        self.u32_vec(shift.0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::ShrI32 { dst, a, shift } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "(uint32_t)((int32_t){} >> ({} & 31u))",
                        self.u32_lane(a.0, 0),
                        self.u32_lane(shift.0, 0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "sv_shr_i32({}, {})",
                        self.u32_vec(a.0),
                        self.u32_vec(shift.0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::AndU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("({} & {})", self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} & {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::OrU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("({} | {})", self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} | {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::XorU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("({} ^ {})", self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} ^ {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::NotU32 { dst, a } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("(~{})", self.u32_lane(a.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("(~{})", self.u32_vec(a.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::DivU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &format!("({sb} ? ({sa} / {sb}) : 0u)"));
                } else {
                    let expr = format!("sv_div_u32({}, {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::RemU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &format!("({sb} ? ({sa} % {sb}) : 0u)"));
                } else {
                    let expr = format!("sv_rem_u32({}, {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::RemU64U32 { dst, lhs, rhs } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let sl = self.u64_lane(lhs.0, 0);
                    let expr = if *rhs == 0 {
                        "0u".to_string()
                    } else {
                        format!("(uint32_t)({sl} % (uint64_t){rhs}u)")
                    };
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_rem_u64_u32({}, {rhs}u)", self.u64_vec(lhs.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::SubU64 { dst, a, b } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let expr = format!("({} - {})", self.u64_lane(a.0, 0), self.u64_lane(b.0, 0));
                    self.emit_u64_set(dst.0, &expr);
                } else {
                    let expr = format!("({} - {})", self.u64_vec(a.0), self.u64_vec(b.0));
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::MulU64 { dst, a, b } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let expr = format!("({} * {})", self.u64_lane(a.0, 0), self.u64_lane(b.0, 0));
                    self.emit_u64_set(dst.0, &expr);
                } else {
                    let expr = format!("({} * {})", self.u64_vec(a.0), self.u64_vec(b.0));
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::ShrU64 { dst, a, shift } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let expr = format!(
                        "({} >> ({} & 63u))",
                        self.u64_lane(a.0, 0),
                        self.u32_lane(shift.0, 0)
                    );
                    self.emit_u64_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "({} >> sv_cvt_u32_to_u64({} & sv_splat_u32(63u)))",
                        self.u64_vec(a.0),
                        self.u32_vec(shift.0)
                    );
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::DivU64 { dst, a, b } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u64_lane(a.0, 0), self.u64_lane(b.0, 0));
                    self.emit_u64_set(dst.0, &format!("({sb} ? ({sa} / {sb}) : 0ULL)"));
                } else {
                    let expr = format!("sv_div_u64({}, {})", self.u64_vec(a.0), self.u64_vec(b.0));
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::RemU64 { dst, a, b } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u64_lane(a.0, 0), self.u64_lane(b.0, 0));
                    self.emit_u64_set(dst.0, &format!("({sb} ? ({sa} % {sb}) : 0ULL)"));
                } else {
                    let expr = format!("sv_rem_u64({}, {})", self.u64_vec(a.0), self.u64_vec(b.0));
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::MulWideU32 { dst, a, b } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let expr = format!(
                        "((uint64_t){} * (uint64_t){})",
                        self.u32_lane(a.0, 0),
                        self.u32_lane(b.0, 0)
                    );
                    self.emit_u64_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "(sv_cvt_u32_to_u64({}) * sv_cvt_u32_to_u64({}))",
                        self.u32_vec(a.0),
                        self.u32_vec(b.0)
                    );
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::Lop3U32 { dst, a, b, c, imm_lut } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "seismic_lop3_scalar({}, {}, {}, 0x{imm_lut:02x})",
                        self.u32_lane(a.0, 0),
                        self.u32_lane(b.0, 0),
                        self.u32_lane(c.0, 0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "SEISMIC_SV_LOP3_U32({}, {}, {}, 0x{imm_lut:02x})",
                        self.u32_vec(a.0),
                        self.u32_vec(b.0),
                        self.u32_vec(c.0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::PrmtU32 { dst, a, b, selector } => {
                let expr = format!(
                    "sv_prmt_u32({}, {}, 0x{selector:08x}u)",
                    self.u32_vec(a.0),
                    self.u32_vec(b.0)
                );
                self.emit_u32_set(dst.0, &expr);
            }
            CpuOp::AddF32 { dst, a, b } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!("({} + {})", self.f32_lane(a.0, 0), self.f32_lane(b.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} + {})", self.f32_vec(a.0), self.f32_vec(b.0));
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::MulF32 { dst, a, b } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!("({} * {})", self.f32_lane(a.0, 0), self.f32_lane(b.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!("({} * {})", self.f32_vec(a.0), self.f32_vec(b.0));
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::FmaF32 { dst, a, b, c } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "fmaf({}, {}, {})",
                        self.f32_lane(a.0, 0),
                        self.f32_lane(b.0, 0),
                        self.f32_lane(c.0, 0)
                    );
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "sv_fma_f32({}, {}, {})",
                        self.f32_vec(a.0),
                        self.f32_vec(b.0),
                        self.f32_vec(c.0)
                    );
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::MinU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &format!("({sa} < {sb} ? {sa} : {sb})"));
                } else {
                    let expr = format!("sv_min_u32({}, {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::MaxU32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(dst.0, &format!("({sa} > {sb} ? {sa} : {sb})"));
                } else {
                    let expr = format!("sv_max_u32({}, {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::MinI32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("((int32_t){sa} < (int32_t){sb} ? {sa} : {sb})"),
                    );
                } else {
                    let expr = format!("sv_min_i32({}, {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::MaxI32 { dst, a, b } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let (sa, sb) = (self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("((int32_t){sa} > (int32_t){sb} ? {sa} : {sb})"),
                    );
                } else {
                    let expr = format!("sv_max_i32({}, {})", self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::MaxF32 { dst, a, b } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "fmaxf({}, {})",
                        self.f32_lane(a.0, 0),
                        self.f32_lane(b.0, 0)
                    );
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_max_f32({}, {})", self.f32_vec(a.0), self.f32_vec(b.0));
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::Exp2F32 { dst, a } => {
                let helper = if self.exact_math {
                    "sv_exp2_f32_exact"
                } else {
                    "sv_exp2_f32"
                };
                let expr = format!("{helper}({}, active)", self.f32_vec(a.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::ExpF32 { dst, a } => {
                let helper = if self.exact_math {
                    "sv_exp_f32_exact"
                } else {
                    "sv_exp_f32"
                };
                let expr = format!("{helper}({}, active)", self.f32_vec(a.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::LogF32 { dst, a } => {
                let expr = format!("sv_log_f32({}, active)", self.f32_vec(a.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::CosF32 { dst, a } => {
                let expr = format!("sv_cos_f32({}, active)", self.f32_vec(a.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::SinF32 { dst, a } => {
                let expr = format!("sv_sin_f32({}, active)", self.f32_vec(a.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::RsqrtF32 { dst, a } => {
                let expr = format!("sv_rsqrt_f32({}, active)", self.f32_vec(a.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::SqrtF32 { dst, a } => {
                let expr = format!("sv_sqrt_f32({}, active)", self.f32_vec(a.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::DivF32 { dst, a, b } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!("({} / {})", self.f32_lane(a.0, 0), self.f32_lane(b.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "sv_div_f32({}, {}, active)",
                        self.f32_vec(a.0),
                        self.f32_vec(b.0)
                    );
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::CvtU32ToU64 { dst, src } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let expr = format!("(uint64_t){}", self.u32_lane(src.0, 0));
                    self.emit_u64_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_cvt_u32_to_u64({})", self.u32_vec(src.0));
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::CvtU64ToU32 { dst, src } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("(uint32_t){}", self.u64_lane(src.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_cvt_u64_to_u32({})", self.u64_vec(src.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::CvtF16ToF32 { dst, src } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!("seismic_f16_to_f32_scalar({})", self.u16_lane(src.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else if self.regs.u16_uniform[src.0 as usize] {
                    let expr = format!("sv_cvt_f16_to_f32_uniform({})", self.u16_lane(src.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    self.emit_f32_set(dst.0, &format!("sv_cvt_f16_to_f32(u16_{})", src.0));
                }
            }
            CpuOp::CvtF32ToF16 { dst, src } => {
                let expr = format!("sv_cvt_f32_to_f16({})", self.f32_vec(src.0));
                self.emit_u16_set(dst.0, &expr);
            }
            CpuOp::CvtBF16ToF32 { dst, src } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "seismic_u32_to_f32((uint32_t){} << 16)",
                        self.u16_lane(src.0, 0)
                    );
                    self.emit_f32_set(dst.0, &expr);
                } else if self.regs.u16_uniform[src.0 as usize] {
                    let expr = format!(
                        "sv_splat_f32(seismic_u32_to_f32((uint32_t){} << 16))",
                        self.u16_lane(src.0, 0)
                    );
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    self.emit_f32_set(dst.0, &format!("sv_cvt_bf16_to_f32(u16_{})", src.0));
                }
            }
            CpuOp::CvtF32ToBF16 { dst, src } => {
                let expr = format!("sv_cvt_f32_to_bf16({})", self.f32_vec(src.0));
                self.emit_u16_set(dst.0, &expr);
            }
            CpuOp::CvtS32ToF32 { dst, src } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!("(float){}", self.s32_lane(src.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_cvt_s32_to_f32({})", self.s32_vec(src.0));
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::CvtF32ToS32Rz { dst, src } => {
                if self.regs.s32_uniform[dst.0 as usize] {
                    let expr = format!("seismic_cvt_f32_to_s32_rz_scalar({})", self.f32_lane(src.0, 0));
                    self.emit_s32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_cvt_f32_to_s32_rz({})", self.f32_vec(src.0));
                    self.emit_s32_set(dst.0, &expr);
                }
            }
            CpuOp::BitcastU32ToF32 { dst, src } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!("seismic_u32_to_f32({})", self.u32_lane(src.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_bitcast_u32_to_f32({})", self.u32_vec(src.0));
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::BitcastF32ToU32 { dst, src } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("seismic_f32_to_u32({})", self.f32_lane(src.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_bitcast_f32_to_u32({})", self.f32_vec(src.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::BitcastS32ToU32 { dst, src } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!("(uint32_t){}", self.s32_lane(src.0, 0));
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!("sv_bitcast_s32_to_u32({})", self.s32_vec(src.0));
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::BitcastU32ToF16x2 { dst, src } => {
                let expr = if self.regs.f16x2_uniform[dst.0 as usize] {
                    self.u32_lane(src.0, 0)
                } else {
                    self.u32_vec(src.0)
                };
                self.emit_f16x2_set(dst.0, &expr);
            }
            CpuOp::BitcastU32ToBF16x2 { dst, src } => {
                let expr = self.u32_vec(src.0);
                self.emit_bf16x2_set(dst.0, &expr);
            }
            CpuOp::FmaF16x2 { dst, a, b, c } => {
                let expr = format!(
                    "sv_fma_f16x2({}, {}, {})",
                    self.f16x2_vec(a.0),
                    self.f16x2_vec(b.0),
                    self.f16x2_vec(c.0)
                );
                self.emit_f16x2_set(dst.0, &expr);
            }
            CpuOp::FmaBF16x2 { dst, a, b, c } => {
                self.emit_bf16x2_set(
                    dst.0,
                    &format!("sv_fma_bf16x2(bf16x2_{}, bf16x2_{}, bf16x2_{})", a.0, b.0, c.0),
                );
            }
            CpuOp::F16x2SumToF32 { dst, src } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let s = self.f16x2_lane(src.0, 0);
                    self.emit_f32_set(
                        dst.0,
                        &format!(
                            "(seismic_f16_to_f32((uint16_t){s}) + seismic_f16_to_f32((uint16_t)({s} >> 16)))"
                        ),
                    );
                } else if self.regs.f16x2_uniform[src.0 as usize] {
                    let expr = format!("sv_f16x2_sum_to_f32_uniform({})", self.f16x2_lane(src.0, 0));
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    self.emit_f32_set(dst.0, &format!("sv_f16x2_sum_to_f32(f16x2_{})", src.0));
                }
            }
            CpuOp::CmpU32 { dst, op, a, b } => {
                if self.regs.u32_uniform[a.0 as usize] && self.regs.u32_uniform[b.0 as usize] {
                    let cmp_op = c_cmp_infix(*op);
                    let (sa, sb) = (self.u32_lane(a.0, 0), self.u32_lane(b.0, 0));
                    self.emit(&format!(
                        "pred_{} = (pred_{} & ~active) | (({sa} {cmp_op} {sb}) ? active : 0u);",
                        dst.0, dst.0
                    ));
                } else {
                    let code = c_cmp_code(*op);
                    let (va, vb) = (self.u32_vec(a.0), self.u32_vec(b.0));
                    self.emit(&format!(
                        "pred_{} = (pred_{} & ~active) | (sv_cmp_u32({va}, {vb}, {code}u) & active);",
                        dst.0, dst.0
                    ));
                }
            }
            CpuOp::CmpU64 { dst, op, a, b } => {
                if self.regs.u64_uniform[a.0 as usize] && self.regs.u64_uniform[b.0 as usize] {
                    let cmp_op = c_cmp_infix(*op);
                    let (sa, sb) = (self.u64_lane(a.0, 0), self.u64_lane(b.0, 0));
                    self.emit(&format!(
                        "pred_{} = (pred_{} & ~active) | (({sa} {cmp_op} {sb}) ? active : 0u);",
                        dst.0, dst.0
                    ));
                } else {
                    let code = c_cmp_code(*op);
                    let (va, vb) = (self.u64_vec(a.0), self.u64_vec(b.0));
                    self.emit(&format!(
                        "pred_{} = (pred_{} & ~active) | (sv_cmp_u64({va}, {vb}, {code}u) & active);",
                        dst.0, dst.0
                    ));
                }
            }
            CpuOp::AndPred { dst, a, b } => {
                self.emit(&format!(
                    "pred_{} = (pred_{} & ~active) | ((pred_{} & pred_{}) & active);",
                    dst.0, dst.0, a.0, b.0
                ));
            }
            CpuOp::SelpU32 { dst, t, f, pred } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "((pred_{} & 1u) ? {} : {})",
                        pred.0,
                        self.u32_lane(t.0, 0),
                        self.u32_lane(f.0, 0)
                    );
                    self.emit_u32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "sv_blend_u32({}, {}, pred_{})",
                        self.u32_vec(f.0),
                        self.u32_vec(t.0),
                        pred.0
                    );
                    self.emit_u32_set(dst.0, &expr);
                }
            }
            CpuOp::SelpF32 { dst, t, f, pred } => {
                if self.regs.f32_uniform[dst.0 as usize] {
                    let expr = format!(
                        "((pred_{} & 1u) ? {} : {})",
                        pred.0,
                        self.f32_lane(t.0, 0),
                        self.f32_lane(f.0, 0)
                    );
                    self.emit_f32_set(dst.0, &expr);
                } else {
                    let expr = format!(
                        "sv_blend_f32({}, {}, pred_{})",
                        self.f32_vec(f.0),
                        self.f32_vec(t.0),
                        pred.0
                    );
                    self.emit_f32_set(dst.0, &expr);
                }
            }
            CpuOp::ExitUnless { valid } => {
                self.emit(&format!("live &= ~active | pred_{};", valid.0));
            }
            CpuOp::IfElse {
                pred,
                then_ops,
                else_ops,
            } => {
                self.emit("{");
                self.indent += 1;
                self.emit(&format!("uint32_t then_mask = active & pred_{};", pred.0));
                self.emit(&format!("uint32_t else_mask = active & ~pred_{};", pred.0));
                if !then_ops.is_empty() {
                    self.emit("if (then_mask != 0u) {");
                    self.indent += 1;
                    self.emit("uint32_t active = then_mask;");
                    self.render_ops(then_ops);
                    self.indent -= 1;
                    self.emit("}");
                }
                if !else_ops.is_empty() {
                    self.emit("if (else_mask != 0u) {");
                    self.indent += 1;
                    self.emit("uint32_t active = else_mask;");
                    self.render_ops(else_ops);
                    self.indent -= 1;
                    self.emit("}");
                }
                self.indent -= 1;
                self.emit("}");
            }
            CpuOp::ForU32 {
                iter_reg,
                init,
                limit,
                step,
                unroll,
                body_ops,
            } => {
                let is_uniform_loop = self.regs.u32_uniform[iter_reg.0 as usize]
                    && self.regs.u32_uniform[init.0 as usize]
                    && self.regs.u32_uniform[limit.0 as usize]
                    && self.regs.u32_uniform[step.0 as usize];
                if is_uniform_loop {
                    let (s_init, s_lim, s_step) = (
                        self.u32_lane(init.0, 0),
                        self.u32_lane(limit.0, 0),
                        self.u32_lane(step.0, 0),
                    );
                    self.emit("if (active != 0u) {");
                    self.indent += 1;
                    self.emit(&format!(
                        "uint32_t _end_{} = {s_lim}, _step_{} = {s_step};",
                        iter_reg.0, iter_reg.0
                    ));
                    if *unroll == Some(1) {
                        self.out.push_str(
                            "#if defined(__clang__)\n#pragma clang loop unroll(disable)\n#elif defined(__GNUC__)\n#pragma GCC unroll 1\n#endif\n",
                        );
                    }
                    self.emit(&format!(
                        "for (uint32_t _iv_{} = {s_init}; _iv_{} < _end_{}; _iv_{} += _step_{}) {{",
                        iter_reg.0, iter_reg.0, iter_reg.0, iter_reg.0, iter_reg.0
                    ));
                    self.indent += 1;
                    if self.has_lane_exit {
                        self.emit("if (active == 0u) break;");
                    }
                    self.emit(&format!("u32_{} = _iv_{};", iter_reg.0, iter_reg.0));
                    self.render_ops(body_ops);
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                } else {
                    let (v_init, v_lim, v_step) = (
                        self.u32_vec(init.0),
                        self.u32_vec(limit.0),
                        self.u32_vec(step.0),
                    );
                    self.emit("{");
                    self.indent += 1;
                    self.emit(&format!(
                        "u32_{} = sv_blend_u32(u32_{}, {v_init}, active);",
                        iter_reg.0, iter_reg.0
                    ));
                    if *unroll == Some(1) {
                        self.out.push_str(
                            "#if defined(__clang__)\n#pragma clang loop unroll(disable)\n#elif defined(__GNUC__)\n#pragma GCC unroll 1\n#endif\n",
                        );
                    }
                    self.emit("while (1) {");
                    self.indent += 1;
                    self.emit(&format!(
                        "uint32_t iter_mask = active & sv_cmp_u32(u32_{}, {v_lim}, 2u);",
                        iter_reg.0
                    ));
                    self.emit("if (iter_mask == 0u) break;");
                    self.emit("{");
                    self.indent += 1;
                    self.emit("uint32_t active = iter_mask;");
                    self.render_ops(body_ops);
                    self.indent -= 1;
                    self.emit("}");
                    if self.has_lane_exit {
                        self.emit("active &= live;");
                    }
                    self.emit(&format!(
                        "u32_{} = sv_blend_u32(u32_{}, u32_{} + {v_step}, iter_mask);",
                        iter_reg.0, iter_reg.0, iter_reg.0
                    ));
                    self.indent -= 1;
                    self.emit("}");
                    self.indent -= 1;
                    self.emit("}");
                }
            }
            CpuOp::While {
                cond_ops,
                cond_pred,
                body_ops,
            } => {
                self.emit("for (;;) {");
                self.indent += 1;
                self.render_ops(cond_ops);
                self.emit(&format!("uint32_t loop_mask = active & pred_{};", cond_pred.0));
                self.emit("if (loop_mask == 0u) break;");
                self.emit("{");
                self.indent += 1;
                self.emit("uint32_t active = loop_mask;");
                self.render_ops(body_ops);
                self.indent -= 1;
                self.emit("}");
                if self.has_lane_exit {
                    self.emit("active &= live;");
                    self.emit("if (active == 0u) break;");
                }
                self.indent -= 1;
                self.emit("}");
            }
            CpuOp::AddBaseU64 { dst, base, delta } => {
                if self.regs.u64_uniform[dst.0 as usize] {
                    let expr = format!("({} + {})", self.u64_lane(base.0, 0), self.u64_lane(delta.0, 0));
                    self.emit_u64_set(dst.0, &expr);
                } else {
                    let expr = format!("({} + {})", self.u64_vec(base.0), self.u64_vec(delta.0));
                    self.emit_u64_set(dst.0, &expr);
                }
            }
            CpuOp::LdGlobalV4U32 {
                dst,
                base,
                byte_offset,
                streaming,
            } => {
                if self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize]
                {
                    let (sb, so) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    if dst.iter().all(|d| self.regs.u32_uniform[d.0 as usize]) {
                        self.emit(&format!(
                            "{{ uint32_t _v[4] = {{0}}; if (active != 0u) {{ memcpy(_v, (const void*)(uintptr_t)({sb} + (uint64_t){so}), 16); }}"
                        ));
                        for (idx, d) in dst.iter().enumerate() {
                            self.emit_u32_set(d.0, &format!("_v[{idx}]"));
                        }
                        self.emit("}");
                    } else {
                        self.emit(&format!(
                            "{{ sv_u32x4 _v = sv_ld_global_v4_u32_uniform({sb}, {so}, active);"
                        ));
                        for (idx, d) in dst.iter().enumerate() {
                            if self.regs.u32_uniform[d.0 as usize] {
                                self.emit_u32_set(d.0, &format!("_v.v{idx}[0]"));
                            } else {
                                self.emit_u32_set(d.0, &format!("_v.v{idx}"));
                            }
                        }
                        self.emit("}");
                    }
                } else {
                    let st = if *streaming { 1 } else { 0 };
                    let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                    self.emit(&format!(
                        "{{ sv_u32x4 _v = sv_ld_global_v4_u32({vb}, {vo}, active, {st});"
                    ));
                    self.emit_u32_set(dst[0].0, "_v.v0");
                    self.emit_u32_set(dst[1].0, "_v.v1");
                    self.emit_u32_set(dst[2].0, "_v.v2");
                    self.emit_u32_set(dst[3].0, "_v.v3");
                    self.emit("}");
                }
            }
            CpuOp::LdGlobalU8 {
                dst,
                base,
                byte_offset,
            } => {
                let addr_af = self.regs.u64_affine[base.0 as usize]
                    .add_u64(self.regs.u32_affine[byte_offset.0 as usize]);
                if (self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize])
                    || matches!(addr_af, LaneAffine::Uniform)
                {
                    let (sb, so) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    if self.regs.u32_uniform[dst.0 as usize] {
                        self.emit_u32_set(
                            dst.0,
                            &format!("seismic_ld_u8_scalar({sb}, {so}, active)"),
                        );
                    } else {
                        self.emit_u32_set(
                            dst.0,
                            &format!("sv_ld_global_u8_uniform({sb}, {so}, active)"),
                        );
                    }
                } else if matches!(addr_af, LaneAffine::Linear { stride: 1 }) {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("sv_ld_global_u8_contig({b0} + (uint64_t){o0}, active)"),
                    );
                } else if self.target.simd_lanes == 16
                    && matches!(addr_af, LaneAffine::HalfLinear8 { stride: 1 })
                {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    let (b8, o8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_offset.0, 8));
                    self.emit_u32_set(
                        dst.0,
                        &format!(
                            "sv_ld_global_u8_contig8x2({b0} + (uint64_t){o0}, {b8} + (uint64_t){o8}, active)"
                        ),
                    );
                } else if self.target.simd_lanes == 16
                    && matches!(addr_af, LaneAffine::HalfLinear8Stride3Div2)
                {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    let (b8, o8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_offset.0, 8));
                    self.emit_u32_set(
                        dst.0,
                        &format!(
                            "sv_ld_global_u8_stride3div2_8x2({b0} + (uint64_t){o0}, {b8} + (uint64_t){o8}, active)"
                        ),
                    );
                } else {
                    let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("sv_ld_global_u8({vb}, {vo}, active)"),
                    );
                }
            }
            CpuOp::LdGlobalU16Zext {
                dst,
                base,
                byte_offset,
            } => {
                let addr_af = self.regs.u64_affine[base.0 as usize]
                    .add_u64(self.regs.u32_affine[byte_offset.0 as usize]);
                if (self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize])
                    || matches!(addr_af, LaneAffine::Uniform)
                {
                    let (sb, so) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    if self.regs.u32_uniform[dst.0 as usize] {
                        self.emit_u32_set(
                            dst.0,
                            &format!("(uint32_t)seismic_ld_u16_scalar({sb}, {so}, active)"),
                        );
                    } else {
                        self.emit_u32_set(
                            dst.0,
                            &format!(
                                "sv_splat_u32((uint32_t)seismic_ld_u16_scalar({sb}, {so}, active))"
                            ),
                        );
                    }
                } else if self.target.simd_lanes == 16
                    && matches!(addr_af, LaneAffine::HalfLinear8Stride3Div2)
                {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    let (b8, o8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_offset.0, 8));
                    self.emit_u32_set(
                        dst.0,
                        &format!(
                            "sv_ld_global_u16_stride3div2_8x2({b0} + (uint64_t){o0}, {b8} + (uint64_t){o8}, active)"
                        ),
                    );
                } else {
                    let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("sv_ld_global_u16_zext({vb}, {vo}, active)"),
                    );
                }
            }
            CpuOp::LdGlobalU16 {
                dst,
                base,
                byte_offset,
            } => {
                let addr_af = self.regs.u64_affine[base.0 as usize]
                    .add_u64(self.regs.u32_affine[byte_offset.0 as usize]);
                if (self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize])
                    || matches!(addr_af, LaneAffine::Uniform)
                {
                    let (sb, so) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    if self.regs.u16_uniform[dst.0 as usize] {
                        self.emit_u16_set(
                            dst.0,
                            &format!("seismic_ld_u16_scalar({sb}, {so}, active)"),
                        );
                    } else {
                        self.emit_u16_set(
                            dst.0,
                            &format!("sv_ld_global_u16_uniform({sb}, {so}, active)"),
                        );
                    }
                } else if matches!(addr_af, LaneAffine::Linear { stride: 2 }) {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    self.emit_u16_set(
                        dst.0,
                        &format!("sv_ld_global_u16_contig({b0} + (uint64_t){o0}, active)"),
                    );
                } else if self.target.simd_lanes == 16
                    && matches!(addr_af, LaneAffine::HalfLinear8 { stride: 2 })
                {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    let (b8, o8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_offset.0, 8));
                    self.emit_u16_set(
                        dst.0,
                        &format!(
                            "sv_ld_global_u16_contig8x2({b0} + (uint64_t){o0}, {b8} + (uint64_t){o8}, active)"
                        ),
                    );
                } else {
                    let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                    self.emit_u16_set(
                        dst.0,
                        &format!("sv_ld_global_u16({vb}, {vo}, active)"),
                    );
                }
            }
            CpuOp::StGlobalU8 {
                base,
                byte_offset,
                val,
            } => {
                let (vb, vo, vv) = (
                    self.u64_vec(base.0),
                    self.u32_vec(byte_offset.0),
                    self.u32_vec(val.0),
                );
                self.emit(&format!("sv_st_global_u8({vb}, {vo}, {vv}, active);"));
            }
            CpuOp::StGlobalU16 {
                base,
                byte_offset,
                val,
            } => {
                let (vb, vo, vv) = (
                    self.u64_vec(base.0),
                    self.u32_vec(byte_offset.0),
                    self.u16_vec(val.0),
                );
                self.emit(&format!("sv_st_global_u16({vb}, {vo}, {vv}, active);"));
            }
            CpuOp::LdGlobalU32 {
                dst,
                base,
                byte_offset,
                streaming,
            } => {
                let st = if *streaming { 1 } else { 0 };
                let addr_af = self.regs.u64_affine[base.0 as usize]
                    .add_u64(self.regs.u32_affine[byte_offset.0 as usize]);
                if (self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize])
                    || matches!(addr_af, LaneAffine::Uniform)
                {
                    let (sb, so) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    if self.regs.u32_uniform[dst.0 as usize] {
                        self.emit_u32_set(
                            dst.0,
                            &format!("seismic_ld_u32_scalar({sb}, {so}, active)"),
                        );
                    } else {
                        self.emit_u32_set(
                            dst.0,
                            &format!("sv_ld_global_u32_uniform({sb}, {so}, active)"),
                        );
                    }
                } else if matches!(addr_af, LaneAffine::Linear { stride: 4 }) {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("sv_ld_global_u32_contig({b0} + (uint64_t){o0}, active)"),
                    );
                } else if self.target.simd_lanes == 16
                    && matches!(addr_af, LaneAffine::QuadLinear4 { stride: 4 })
                {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("sv_ld_global_u32_rep4({b0} + (uint64_t){o0}, active)"),
                    );
                } else if self.target.simd_lanes == 16
                    && matches!(addr_af, LaneAffine::HalfLinear8 { stride: 0 })
                {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    let (b8, o8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_offset.0, 8));
                    self.emit_u32_set(
                        dst.0,
                        &format!(
                            "sv_ld_global_u32_rep8({b0} + (uint64_t){o0}, {b8} + (uint64_t){o8}, active)"
                        ),
                    );
                } else if self.target.simd_lanes == 16
                    && matches!(addr_af, LaneAffine::HalfLinear8 { stride: 4 })
                {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    let (b8, o8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_offset.0, 8));
                    self.emit_u32_set(
                        dst.0,
                        &format!(
                            "sv_ld_global_u32_contig8x2({b0} + (uint64_t){o0}, {b8} + (uint64_t){o8}, active)"
                        ),
                    );
                } else if self.regs.u32_uniform[byte_offset.0 as usize] {
                    let so = self.u32_lane(byte_offset.0, 0);
                    if let Some(root) = self.regs.u64_contig4_root[base.0 as usize] {
                        if self.regs.u64_emit_contig4[root as usize] {
                            self.emit_u32_set(
                                dst.0,
                                &format!(
                                    "sv_ld_global_u32_uoff_cached(u64_{}, {so}, active, {st}, u64_{root}_c4)",
                                    base.0
                                ),
                            );
                        } else {
                            self.emit_u32_set(
                                dst.0,
                                &format!(
                                    "sv_ld_global_u32_uoff(u64_{}, {so}, active, {st})",
                                    base.0
                                ),
                            );
                        }
                    } else {
                        let vb = self.u64_vec(base.0);
                        self.emit_u32_set(
                            dst.0,
                            &format!("sv_ld_global_u32_uoff({vb}, {so}, active, {st})"),
                        );
                    }
                } else {
                    let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                    self.emit_u32_set(
                        dst.0,
                        &format!("sv_ld_global_u32({vb}, {vo}, active, {st})"),
                    );
                }
            }
            CpuOp::StGlobalU32 {
                base,
                byte_offset,
                val,
            } => {
                let addr_af = self.regs.u64_affine[base.0 as usize]
                    .add_u64(self.regs.u32_affine[byte_offset.0 as usize]);
                if self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize]
                    && self.regs.u32_uniform[val.0 as usize]
                {
                    let (sb, so, sv) = (
                        self.u64_lane(base.0, 0),
                        self.u32_lane(byte_offset.0, 0),
                        self.u32_lane(val.0, 0),
                    );
                    self.emit(&format!(
                        "if (active != 0u) {{ uint32_t _sv = {sv}; memcpy((uint8_t*)(uintptr_t)({sb} + (uint64_t){so}), &_sv, 4); }}"
                    ));
                } else if matches!(addr_af, LaneAffine::Linear { stride: 4 }) {
                    let (b0, o0, vv) = (
                        self.u64_lane(base.0, 0),
                        self.u32_lane(byte_offset.0, 0),
                        self.u32_vec(val.0),
                    );
                    self.emit(&format!(
                        "sv_st_global_u32_contig({b0} + (uint64_t){o0}, {vv}, active);"
                    ));
                } else {
                    let (vb, vo, vv) = (
                        self.u64_vec(base.0),
                        self.u32_vec(byte_offset.0),
                        self.u32_vec(val.0),
                    );
                    self.emit(&format!("sv_st_global_u32({vb}, {vo}, {vv}, active);"));
                }
            }
            CpuOp::LdGlobalF32 {
                dst,
                base,
                byte_offset,
            } => {
                let addr_af = self.regs.u64_affine[base.0 as usize]
                    .add_u64(self.regs.u32_affine[byte_offset.0 as usize]);
                if self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize]
                {
                    let (sb, so) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    if self.regs.f32_uniform[dst.0 as usize] {
                        self.emit_f32_set(
                            dst.0,
                            &format!("seismic_ld_f32_scalar({sb}, {so}, active)"),
                        );
                    } else {
                        self.emit_f32_set(
                            dst.0,
                            &format!("sv_ld_global_f32_uniform({sb}, {so}, active)"),
                        );
                    }
                } else if matches!(addr_af, LaneAffine::Linear { stride: 4 }) {
                    let (b0, o0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_offset.0, 0));
                    self.emit_f32_set(
                        dst.0,
                        &format!("sv_ld_global_f32_contig({b0} + (uint64_t){o0}, active)"),
                    );
                } else {
                    let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                    self.emit_f32_set(
                        dst.0,
                        &format!("sv_ld_global_f32({vb}, {vo}, active)"),
                    );
                }
            }
            CpuOp::StGlobalF32 {
                base,
                byte_offset,
                val,
            } => {
                let addr_af = self.regs.u64_affine[base.0 as usize]
                    .add_u64(self.regs.u32_affine[byte_offset.0 as usize]);
                if self.regs.u64_uniform[base.0 as usize]
                    && self.regs.u32_uniform[byte_offset.0 as usize]
                    && self.regs.f32_uniform[val.0 as usize]
                {
                    let (sb, so, sv) = (
                        self.u64_lane(base.0, 0),
                        self.u32_lane(byte_offset.0, 0),
                        self.f32_lane(val.0, 0),
                    );
                    self.emit(&format!(
                        "if (active != 0u) {{ float _sv = {sv}; memcpy((uint8_t*)(uintptr_t)({sb} + (uint64_t){so}), &_sv, 4); }}"
                    ));
                } else if matches!(addr_af, LaneAffine::Linear { stride: 4 }) {
                    let (b0, o0, vv) = (
                        self.u64_lane(base.0, 0),
                        self.u32_lane(byte_offset.0, 0),
                        self.f32_vec(val.0),
                    );
                    self.emit(&format!(
                        "sv_st_global_f32_contig({b0} + (uint64_t){o0}, {vv}, active);"
                    ));
                } else {
                    let (vb, vo, vv) = (
                        self.u64_vec(base.0),
                        self.u32_vec(byte_offset.0),
                        self.f32_vec(val.0),
                    );
                    self.emit(&format!("sv_st_global_f32({vb}, {vo}, {vv}, active);"));
                }
            }
            CpuOp::SharedAlloc {
                dst, offset_bytes, ..
            } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    self.emit_u32_set(dst.0, &format!("{offset_bytes}u"));
                } else {
                    self.emit_u32_set(dst.0, &format!("sv_splat_u32({offset_bytes}u)"));
                }
            }
            CpuOp::LdSharedU16 { dst, smem_offset } => {
                let off_af = self.regs.u32_affine[smem_offset.0 as usize];
                if self.regs.u32_uniform[smem_offset.0 as usize]
                    || matches!(off_af, LaneAffine::Uniform)
                {
                    let o0 = self.u32_lane(smem_offset.0, 0);
                    if self.regs.u16_uniform[dst.0 as usize] {
                        self.emit_u16_set(
                            dst.0,
                            &format!("seismic_ld_u16_scalar((uint64_t)(uintptr_t)smem, {o0}, active)"),
                        );
                    } else {
                        self.emit_u16_set(
                            dst.0,
                            &format!("sv_ld_shared_u16_uniform(smem, {o0}, active)"),
                        );
                    }
                } else if matches!(off_af, LaneAffine::Linear { stride: 2 }) {
                    let o0 = self.u32_lane(smem_offset.0, 0);
                    self.emit_u16_set(
                        dst.0,
                        &format!("sv_ld_shared_u16_contig(smem, {o0}, active)"),
                    );
                } else {
                    let vo = self.u32_vec(smem_offset.0);
                    self.emit_u16_set(dst.0, &format!("sv_ld_shared_u16(smem, {vo}, active)"));
                }
            }
            CpuOp::StSharedU16 { smem_offset, val } => {
                let off_af = self.regs.u32_affine[smem_offset.0 as usize];
                if (self.regs.u32_uniform[smem_offset.0 as usize]
                    || matches!(off_af, LaneAffine::Uniform))
                    && self.regs.u16_uniform[val.0 as usize]
                {
                    let (o0, v0) = (self.u32_lane(smem_offset.0, 0), self.u16_lane(val.0, 0));
                    self.emit(&format!(
                        "if (active != 0u) {{ uint16_t _sv = {v0}; memcpy(smem + {o0}, &_sv, 2); }}"
                    ));
                } else if matches!(off_af, LaneAffine::Linear { stride: 2 }) {
                    let (o0, vv) = (self.u32_lane(smem_offset.0, 0), self.u16_vec(val.0));
                    self.emit(&format!("sv_st_shared_u16_contig(smem, {o0}, {vv}, active);"));
                } else {
                    let (vo, vv) = (self.u32_vec(smem_offset.0), self.u16_vec(val.0));
                    self.emit(&format!("sv_st_shared_u16(smem, {vo}, {vv}, active);"));
                }
            }
            CpuOp::LdSharedU32 { dst, smem_offset } => {
                let off_af = self.regs.u32_affine[smem_offset.0 as usize];
                if self.regs.u32_uniform[smem_offset.0 as usize]
                    || matches!(off_af, LaneAffine::Uniform)
                {
                    let o0 = self.u32_lane(smem_offset.0, 0);
                    if self.regs.u32_uniform[dst.0 as usize] {
                        self.emit_u32_set(
                            dst.0,
                            &format!("seismic_ld_u32_scalar((uint64_t)(uintptr_t)smem, {o0}, active)"),
                        );
                    } else {
                        self.emit_u32_set(
                            dst.0,
                            &format!("sv_ld_shared_u32_uniform(smem, {o0}, active)"),
                        );
                    }
                } else if matches!(off_af, LaneAffine::Linear { stride: 4 }) {
                    let o0 = self.u32_lane(smem_offset.0, 0);
                    self.emit_u32_set(
                        dst.0,
                        &format!("sv_ld_shared_u32_contig(smem, {o0}, active)"),
                    );
                } else {
                    let vo = self.u32_vec(smem_offset.0);
                    self.emit_u32_set(dst.0, &format!("sv_ld_shared_u32(smem, {vo}, active)"));
                }
            }
            CpuOp::StSharedU32 { smem_offset, val } => {
                let off_af = self.regs.u32_affine[smem_offset.0 as usize];
                if (self.regs.u32_uniform[smem_offset.0 as usize]
                    || matches!(off_af, LaneAffine::Uniform))
                    && self.regs.u32_uniform[val.0 as usize]
                {
                    let (o0, v0) = (self.u32_lane(smem_offset.0, 0), self.u32_lane(val.0, 0));
                    self.emit(&format!(
                        "if (active != 0u) {{ uint32_t _sv = {v0}; memcpy(smem + {o0}, &_sv, 4); }}"
                    ));
                } else if matches!(off_af, LaneAffine::Linear { stride: 4 }) {
                    let (o0, vv) = (self.u32_lane(smem_offset.0, 0), self.u32_vec(val.0));
                    self.emit(&format!("sv_st_shared_u32_contig(smem, {o0}, {vv}, active);"));
                } else {
                    let (vo, vv) = (self.u32_vec(smem_offset.0), self.u32_vec(val.0));
                    self.emit(&format!("sv_st_shared_u32(smem, {vo}, {vv}, active);"));
                }
            }
            CpuOp::LdSharedF32 { dst, smem_offset } => {
                let off_af = self.regs.u32_affine[smem_offset.0 as usize];
                if self.regs.u32_uniform[smem_offset.0 as usize]
                    || matches!(off_af, LaneAffine::Uniform)
                {
                    let o0 = self.u32_lane(smem_offset.0, 0);
                    if self.regs.f32_uniform[dst.0 as usize] {
                        self.emit_f32_set(
                            dst.0,
                            &format!("seismic_ld_f32_scalar((uint64_t)(uintptr_t)smem, {o0}, active)"),
                        );
                    } else {
                        self.emit_f32_set(
                            dst.0,
                            &format!("sv_ld_shared_f32_uniform(smem, {o0}, active)"),
                        );
                    }
                } else if matches!(off_af, LaneAffine::Linear { stride: 4 }) {
                    let o0 = self.u32_lane(smem_offset.0, 0);
                    self.emit_f32_set(
                        dst.0,
                        &format!("sv_ld_shared_f32_contig(smem, {o0}, active)"),
                    );
                } else {
                    let vo = self.u32_vec(smem_offset.0);
                    self.emit_f32_set(dst.0, &format!("sv_ld_shared_f32(smem, {vo}, active)"));
                }
            }
            CpuOp::StSharedF32 { smem_offset, val } => {
                let off_af = self.regs.u32_affine[smem_offset.0 as usize];
                if self.regs.u32_uniform[smem_offset.0 as usize]
                    || matches!(off_af, LaneAffine::Uniform)
                {
                    let o0 = self.u32_lane(smem_offset.0, 0);
                    if self.regs.f32_uniform[val.0 as usize] {
                        let v0 = self.f32_lane(val.0, 0);
                        self.emit(&format!(
                            "if (active != 0u) {{ float _sv = {v0}; memcpy(smem + {o0}, &_sv, 4); }}"
                        ));
                    } else {
                        let vv = self.f32_vec(val.0);
                        self.emit(&format!("sv_st_shared_f32_uniform(smem, {o0}, {vv}, active);"));
                    }
                } else if matches!(off_af, LaneAffine::Linear { stride: 4 }) {
                    let (o0, vv) = (self.u32_lane(smem_offset.0, 0), self.f32_vec(val.0));
                    self.emit(&format!("sv_st_shared_f32_contig(smem, {o0}, {vv}, active);"));
                } else {
                    let (vo, vv) = (self.u32_vec(smem_offset.0), self.f32_vec(val.0));
                    self.emit(&format!("sv_st_shared_f32(smem, {vo}, {vv}, active);"));
                }
            }
            CpuOp::LoadAcquireU32 {
                dst,
                base,
                byte_offset,
                ..
            } => {
                let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                self.emit_u32_set(
                    dst.0,
                    &format!("sv_load_acquire_u32({vb}, {vo}, active)"),
                );
            }
            CpuOp::LdConstTableU32 { dst, name, idx, .. } => {
                let vi = self.u32_vec(idx.0);
                let tmp = format!("_ctbl_{}", dst.0);
                self.emit(&format!(
                    "{{ sv_u32 {tmp} = sv_splat_u32(0u); for (uint32_t _l = 0u; _l < SEISMIC_LANES; ++_l) {{ if ((active >> _l) & 1u) {{ {tmp}[_l] = {name}[{vi}[_l]]; }} }} u32_{} = {tmp}; }}",
                    dst.0
                ));
            }
            CpuOp::LoadAcquireU64 {
                dst,
                base,
                byte_offset,
                ..
            } => {
                let (vb, vo) = (self.u64_vec(base.0), self.u32_vec(byte_offset.0));
                self.emit_u64_set(
                    dst.0,
                    &format!("sv_load_acquire_u64({vb}, {vo}, active)"),
                );
            }
            CpuOp::StoreReleaseU64 {
                base,
                byte_offset,
                val,
                ..
            } => {
                let (vb, vo, vv) = (
                    self.u64_vec(base.0),
                    self.u32_vec(byte_offset.0),
                    self.u64_vec(val.0),
                );
                self.emit(&format!("sv_store_release_u64({vb}, {vo}, {vv}, active);"));
            }
            CpuOp::AtomicRmwU32 {
                dst,
                op,
                base,
                byte_offset,
                val,
                cmp,
                ..
            } => {
                let op_code = match op {
                    AtomicRmw::AddU32 => 0u32,
                    AtomicRmw::ExchU32 => 1u32,
                    AtomicRmw::CasU32 => 2u32,
                    AtomicRmw::MaxU32 => 3u32,
                    AtomicRmw::MinU32 => 4u32,
                    AtomicRmw::MaxS32 => 5u32,
                    AtomicRmw::MinS32 => 6u32,
                };
                let cmp_expr = match cmp {
                    Some(c) => self.u32_vec(c.0),
                    None => "sv_splat_u32(0u)".to_string(),
                };
                let (vb, vo, vv) = (
                    self.u64_vec(base.0),
                    self.u32_vec(byte_offset.0),
                    self.u32_vec(val.0),
                );
                self.emit_u32_set(
                    dst.0,
                    &format!("sv_atomic_rmw_u32({vb}, {vo}, {op_code}u, {vv}, {cmp_expr}, active)"),
                );
            }
            CpuOp::Barrier { scope, domain } => {
                self.emit(c_fence_for_barrier(*scope, *domain));
            }
            CpuOp::SubgroupBarrier { scope, domain } => {
                if *domain != MemDomain::Shared {
                    self.emit(c_fence_for_barrier(*scope, *domain));
                }
            }
            CpuOp::TidX { dst } => {
                self.emit_u32_set(dst.0, "sv_lane_iota(tid_base)");
            }
            CpuOp::CtaIdX { dst } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    self.emit_u32_set(dst.0, "cta_x");
                } else {
                    self.emit_u32_set(dst.0, "sv_splat_u32(cta_x)");
                }
            }
            CpuOp::CtaIdY { dst } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    self.emit_u32_set(dst.0, "cta_y");
                } else {
                    self.emit_u32_set(dst.0, "sv_splat_u32(cta_y)");
                }
            }
            CpuOp::CtaIdZ { dst } => {
                if self.regs.u32_uniform[dst.0 as usize] {
                    self.emit_u32_set(dst.0, "cta_z");
                } else {
                    self.emit_u32_set(dst.0, "sv_splat_u32(cta_z)");
                }
            }
            CpuOp::ShflBflyF32 { dst, val, offset } => {
                let expr = format!("sv_shfl_bfly_f32({}, {offset}u)", self.f32_vec(val.0));
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::ShflIdxF32 { dst, val, src_lane } => {
                let expr = format!(
                    "sv_shfl_idx_f32({}, {})",
                    self.f32_vec(val.0),
                    self.u32_vec(src_lane.0)
                );
                self.emit_f32_set(dst.0, &expr);
            }
            CpuOp::PackedDot { dst, a, b, acc, lowering } => {
                use seismic_operand::recipe::PackedDotSignMode::*;
                let sign = lowering.sign_mode();
                let uniform = self.regs.s32_uniform[dst.0 as usize];
                let uniform_b = self.regs.u32_uniform[b.0 as usize];
                let narrow_a = self.regs.u32_byte_msb_zero[a.0 as usize];
                let (op, broadcast_b) = match sign {
                    SignedSigned | MixedSignedness if !uniform && narrow_a => ("u7s8_s32", uniform_b),
                    SignedSigned => ("s32", uniform_b),
                    MixedSignedness if !uniform
                        && matches!(lowering, PackedDotLowering::Direct16BitPairwise { .. }) =>
                    {
                        ("pairwise_s32", false)
                    }
                    MixedSignedness => ("u8s8_s32", uniform_b),
                    UnsignedUnsigned => ("u8u8_s32", false),
                };
                let expr = if uniform {
                    format!(
                        "sv_dp4a_{op}_scalar({}, {}, {})",
                        self.u32_lane(a.0, 0),
                        self.u32_lane(b.0, 0),
                        self.s32_lane(acc.0, 0)
                    )
                } else if broadcast_b {
                    format!(
                        "sv_dp4a_{op}_ub({}, {}, {})",
                        self.u32_vec(a.0),
                        self.u32_lane(b.0, 0),
                        self.s32_vec(acc.0)
                    )
                } else {
                    format!(
                        "sv_dp4a_{op}({}, {}, {})",
                        self.u32_vec(a.0),
                        self.u32_vec(b.0),
                        self.s32_vec(acc.0)
                    )
                };
                self.emit_s32_set(dst.0, &expr);
            }
            CpuOp::ExecutionModeScope {
                edge, body_ops, ..
            } => {
                let prev_mode = self.active_mode;
                self.emit(&format!(
                    "{{ /* execution_mode_scope {:?} clobbers_vector_regs={} */",
                    edge.kind, edge.clobbers_vector_regs
                ));
                self.indent += 1;
                self.emit_mode_enter(*edge);
                self.active_mode = Some(edge.kind);
                self.render_ops(body_ops);
                self.active_mode = prev_mode;
                self.emit_mode_exit(*edge);
                self.indent -= 1;
                self.emit("}");
            }
            CpuOp::AddS32 { dst, a, b } => {
                if self.regs.s32_uniform[dst.0 as usize] {
                    self.emit_s32_set(
                        dst.0,
                        &format!("({} + {})", self.s32_lane(a.0, 0), self.s32_lane(b.0, 0)),
                    );
                } else {
                    self.emit_s32_set(
                        dst.0,
                        &format!("({} + {})", self.s32_vec(a.0), self.s32_vec(b.0)),
                    );
                }
            }
            CpuOp::PrefetchGlobal { base, byte_off } => {
                // The hint samples fixed lanes, which can already have retired.
                if self.has_lane_exit {
                    return;
                }
                let (sb0, so0) = (self.u64_lane(base.0, 0), self.u32_lane(byte_off.0, 0));
                let non_uniform = !self.regs.u64_uniform[base.0 as usize]
                    || !self.regs.u32_uniform[byte_off.0 as usize];
                self.emit("#if defined(__x86_64__)");
                self.emit(&format!(
                    "_mm_prefetch((const char*)(uintptr_t)({sb0} + (uint64_t){so0}), _MM_HINT_T0);"
                ));
                if non_uniform {
                    let (sb8, so8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_off.0, 8));
                    self.emit("#if SEISMIC_LANES >= 16u");
                    self.emit(&format!(
                        "_mm_prefetch((const char*)(uintptr_t)({sb8} + (uint64_t){so8}), _MM_HINT_T0);"
                    ));
                    self.emit("#endif");
                }
                self.emit("#elif defined(__aarch64__)");
                self.emit(&format!(
                    "__builtin_prefetch((const void*)(uintptr_t)({sb0} + (uint64_t){so0}), 0, 3);"
                ));
                if non_uniform {
                    let (sb8, so8) = (self.u64_lane(base.0, 8), self.u32_lane(byte_off.0, 8));
                    self.emit("#if SEISMIC_LANES >= 16u");
                    self.emit(&format!(
                        "__builtin_prefetch((const void*)(uintptr_t)({sb8} + (uint64_t){so8}), 0, 3);"
                    ));
                    self.emit("#endif");
                }
                self.emit("#endif");
            }
            CpuOp::QuantizeSubblockI8 {
                x_base,
                x_byte_off,
                input,
                group_elems,
                dst_q4,
                dst_scale,
                dst_x_sum,
            } => {
                let nq = dst_q4.len();
                let (sb, so) = (self.u64_lane(x_base.0, 0), self.u32_lane(x_byte_off.0, 0));
                self.emit("{");
                self.indent += 1;
                self.emit(&format!("uint32_t _q4[{nq}] = {{0}}; float _qsc = 0.0f; float _qsum = 0.0f;"));
                let needs_sum_flag = if dst_x_sum.is_some() { 1 } else { 0 };
                match input {
                    super::ir::ActivationInput::Symmetric(dtype_code) => self.emit(&format!(
                        "if (active != 0u) {{ sv_quantize_subblock_i8({sb} + (uint64_t){so}, {dtype_code}u, {group_elems}u, {needs_sum_flag}, _q4, &_qsc, &_qsum); }}"
                    )),
                    super::ir::ActivationInput::CpuQ8 { valid } => self.emit(&format!(
                        "if (active != 0u) {{ _qsc = sv_cpu_q8({sb}, {valid}u, _q4); }}"
                    )),
                }
                for (i, d) in dst_q4.iter().enumerate() {
                    if self.regs.u32_uniform[d.0 as usize] {
                        self.emit_u32_set(d.0, &format!("_q4[{i}]"));
                    } else {
                        self.emit_u32_set(d.0, &format!("sv_splat_u32(_q4[{i}])"));
                    }
                }
                if self.regs.f32_uniform[dst_scale.0 as usize] {
                    self.emit_f32_set(dst_scale.0, "_qsc");
                } else {
                    self.emit_f32_set(dst_scale.0, "sv_splat_f32(_qsc)");
                }
                if let Some(xs) = dst_x_sum {
                    if self.regs.f32_uniform[xs.0 as usize] {
                        self.emit_f32_set(xs.0, "_qsum");
                    } else {
                        self.emit_f32_set(xs.0, "sv_splat_f32(_qsum)");
                    }
                }
                self.indent -= 1;
                self.emit("}");
            }
            CpuOp::MmaZero { spec, acc } => {
                let tidx = acc.tile_index();
                let total = acc.total_elems();
                let use_amx = self.in_x86_amx_mode()
                    && spec.amx_input(&self.target.execution_mode_edges).is_some();
                let (tile_arr, elem_ty) = match acc.spec.acc {
                    MatrixElem::S32 => (format!("mma_s32_{tidx}"), "int32_t"),
                    _ => (format!("mma_f32_{tidx}"), "float"),
                };
                if use_amx {
                    let dst_tmm = acc.tile_id % 4;
                    self.emit("#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__)");
                    self.emit(&format!("_tile_zero({dst_tmm});"));
                    if acc.mr == 16 && acc.nr == 16 {
                        self.emit(&format!(
                            "_tile_stored({dst_tmm}, (void*){tile_arr}, 64);"
                        ));
                        self.emit("#else");
                        self.emit(&format!(
                            "memset({tile_arr}, 0, (size_t){total}u * sizeof({elem_ty}));"
                        ));
                        self.emit("#endif");
                    } else {
                        self.emit("#endif");
                        self.emit(&format!(
                            "memset({tile_arr}, 0, (size_t){total}u * sizeof({elem_ty}));"
                        ));
                    }
                } else {
                    self.emit(&format!(
                        "memset({tile_arr}, 0, (size_t){total}u * sizeof({elem_ty}));"
                    ));
                }
            }
            CpuOp::MmaStep { spec: _, a, b, acc } => {
                let spec = &acc.spec;
                let tidx = acc.tile_index();
                let mr = acc.mr;
                let nr_pad = acc.nr;
                let spec_n = spec.n;
                let spec_k = spec.k;
                let amx_dp = if self.in_x86_amx_mode()
                    && spec.amx_input(&self.target.execution_mode_edges).is_some()
                {
                    let instruction = match (spec.a, spec.b, spec.acc) {
                        (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32) => {
                            Some(("__AMX_INT8__", "_tile_dpbssd", 64u32, 4u32))
                        }
                        (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32) => {
                            Some(("__AMX_BF16__", "_tile_dpbf16ps", 32u32, 2u32))
                        }
                        (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32) => {
                            Some(("__AMX_FP16__", "_tile_dpfp16ps", 32u32, 2u32))
                        }
                        _ => unreachable!("validated AMX product"),
                    };
                    if let Some((feature, ..)) = instruction {
                        self.emit(&format!("#if !defined(__AMX_TILE__) || !defined({feature})"));
                        self.emit("#error selected AMX instruction unavailable to the native compiler");
                        self.emit("#endif");
                    }
                    instruction
                } else {
                    None
                };
                match (a, b) {
                    (
                        CpuMmaOperand::OpaqueFragment {
                            words: a_words, ..
                        },
                        CpuMmaOperand::OpaqueFragment {
                            words: b_words, ..
                        },
                    ) => {
                        let dst_tmm = acc.tile_id % 4;
                        for (i, a_reg) in a_words.iter().enumerate() {
                            let b_reg = b_words[i % b_words.len()];
                            if let Some((feat_macro, dp_fn, _, _)) = amx_dp {
                                let (va, vb) = (self.u32_vec(a_reg.0), self.u32_vec(b_reg.0));
                                let (c_ty, acc_update) = match spec.acc {
                                    MatrixElem::S32 => (
                                        "int32_t",
                                        format!(
                                            "mma_s32_{tidx}[_l] = (int32_t)((uint32_t)mma_s32_{tidx}[_l] + (uint32_t)_amx_c[_l * 16u + _l]);"
                                        ),
                                    ),
                                    _ => (
                                        "float",
                                        format!("mma_f32_{tidx}[_l] += _amx_c[_l * 16u + _l];"),
                                    ),
                                };
                                self.emit(&format!(
                                    "#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__) && defined({feat_macro})"
                                ));
                                self.emit(&format!(
                                    "{{ sv_u32 _ma = {va}, _mb = {vb}; _Alignas(64) uint8_t _amx_a[1024] = {{0}}; _Alignas(64) uint8_t _amx_b[1024] = {{0}}; _Alignas(64) {c_ty} _amx_c[256]; uint32_t _nl = SEISMIC_LANES < 16u ? SEISMIC_LANES : 16u; for (uint32_t _l = 0u; _l < _nl; ++_l) {{ if ((active >> _l) & 1u) {{ uint32_t _aw = _ma[_l], _bw = _mb[_l]; memcpy(&_amx_a[_l * 64u], &_aw, 4u); memcpy(&_amx_b[_l * 4u], &_bw, 4u); }} }} _tile_zero({dst_tmm}); SEISMIC_TILE_LOAD(4, (const void*)_amx_a, 64); SEISMIC_TILE_LOAD(6, (const void*)_amx_b, 64); {dp_fn}({dst_tmm}, 4, 6); _tile_stored({dst_tmm}, (void*)_amx_c, 64); for (uint32_t _l = 0u; _l < _nl; ++_l) {{ if ((active >> _l) & 1u) {{ {acc_update} }} }} }}"
                                ));
                                self.emit("#else");
                            }
                            match (spec.a, spec.acc) {
                                (MatrixElem::S8, MatrixElem::S32) => {
                                    let (va, vb) = (self.u32_vec(a_reg.0), self.u32_vec(b_reg.0));
                                    self.emit(&format!(
                                        "sv_dp4a_s32_acc(mma_s32_{tidx}, {va}, {vb}, active);"
                                    ));
                                }
                                (MatrixElem::F16, MatrixElem::F32) => {
                                    let (va, vb) = (self.u32_vec(a_reg.0), self.u32_vec(b_reg.0));
                                    self.emit(&format!(
                                        "sv_mma_f16x2_acc(mma_f32_{tidx}, {va}, {vb}, active);"
                                    ));
                                }
                                (MatrixElem::BF16, MatrixElem::F32) => {
                                    let (va, vb) = (self.u32_vec(a_reg.0), self.u32_vec(b_reg.0));
                                    self.emit(&format!(
                                        "sv_mma_bf16x2_acc(mma_f32_{tidx}, {va}, {vb}, active);"
                                    ));
                                }
                                (MatrixElem::F32, MatrixElem::F32) => {
                                    let (va, vb) = (self.u32_vec(a_reg.0), self.u32_vec(b_reg.0));
                                    self.emit(&format!(
                                        "sv_mma_f32_acc(mma_f32_{tidx}, {va}, {vb}, active);"
                                    ));
                                }
                                _ => {}
                            }
                            if amx_dp.is_some() {
                                self.emit("#endif");
                            }
                        }
                    }
                    _ => {
                        let elem_bytes = |dt: MatrixElem| -> u32 {
                            MatrixAtomSpec::elem_min_bytes(dt)
                        };
                        let op_info = |op: &CpuMmaOperand,
                                       default_rows: u32,
                                       default_cols: u32,
                                       es: u32|
                         -> (String, String, String, String, String, bool, bool) {
                            match op {
                                CpuMmaOperand::SmemTile {
                                    offset,
                                    row_stride_bytes,
                                    transpose,
                                    ..
                                } => (
                                    format!("(const uint8_t*)(smem + {})", self.u32_lane(offset.0, 0)),
                                    format!("{}u", row_stride_bytes),
                                    format!("{}u", row_stride_bytes / es),
                                    format!("{default_rows}u"),
                                    format!("{default_cols}u"),
                                    *transpose,
                                    false,
                                ),
                                CpuMmaOperand::DeviceTensorTile {
                                    base,
                                    byte_offset,
                                    rows,
                                    cols,
                                    row_stride_elems,
                                    transpose,
                                    streaming,
                                    ..
                                } => (
                                    format!(
                                        "(const uint8_t*)(uintptr_t)({} + {})",
                                        self.u64_lane(base.0, 0),
                                        self.u64_lane(byte_offset.0, 0)
                                    ),
                                    format!("({} * {es}u)", self.u32_lane(row_stride_elems.0, 0)),
                                    self.u32_lane(row_stride_elems.0, 0),
                                    self.u32_lane(rows.0, 0),
                                    self.u32_lane(cols.0, 0),
                                    *transpose,
                                    *streaming,
                                ),
                                CpuMmaOperand::OpaqueFragment { .. } => {
                                    unreachable!("mixed operands rejected at emit time")
                                }
                            }
                        };
                        let a_es = elem_bytes(spec.a);
                        let b_es = elem_bytes(spec.b);
                        let a_is_trans = matches!(
                            a,
                            CpuMmaOperand::SmemTile { transpose: true, .. }
                                | CpuMmaOperand::DeviceTensorTile { transpose: true, .. }
                        );
                        let b_is_trans = matches!(
                            b,
                            CpuMmaOperand::SmemTile { transpose: true, .. }
                                | CpuMmaOperand::DeviceTensorTile { transpose: true, .. }
                        );
                        let (a_def_r, a_def_c) = if a_is_trans {
                            (spec_k, mr)
                        } else {
                            (mr, spec_k)
                        };
                        let (b_def_r, b_def_c) = if b_is_trans {
                            (spec_n, spec_k)
                        } else {
                            (spec_k, spec_n)
                        };
                        let (a_ptr, a_sb, a_se, a_mr, a_mc, a_tr, _) =
                            op_info(a, a_def_r, a_def_c, a_es);
                        let (b_ptr, b_sb, b_se, b_mr, b_mc, b_tr, b_stream) =
                            op_info(b, b_def_r, b_def_c, b_es);

                        self.emit("{");
                        self.indent += 1;
                        self.emit(&format!("const uint8_t* mma_a_p = {a_ptr};"));
                        self.emit(&format!("const uint8_t* mma_b_p = {b_ptr};"));
                        self.emit(&format!("uint32_t mma_a_sb = {a_sb}; uint32_t mma_b_sb = {b_sb};"));
                        self.emit(&format!("uint32_t mma_a_mr = {a_mr}; uint32_t mma_a_mc = {a_mc};"));
                        self.emit(&format!("uint32_t mma_b_mr = {b_mr}; uint32_t mma_b_mc = {b_mc};"));

                        // Fail-closed element type validation (single owner before any dispatch).
                        match spec.a {
                            MatrixElem::F32 | MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::S8 => {}
                            unsupported => panic!(
                                "CPU MmaStep emitter does not support operand A element type {unsupported:?} (spec={spec:?})"
                            ),
                        }
                        match spec.b {
                            MatrixElem::F32 | MatrixElem::F16 | MatrixElem::BF16 | MatrixElem::S8 => {}
                            unsupported => panic!(
                                "CPU MmaStep emitter does not support operand B element type {unsupported:?} (spec={spec:?})"
                            ),
                        }
                        match spec.acc {
                            MatrixElem::F32 | MatrixElem::S32 => {}
                            unsupported => panic!(
                                "CPU MmaStep emitter does not support accumulator element type {unsupported:?} (spec={spec:?})"
                            ),
                        }

                        // Single-owner SIMD microkernel call for all homogeneous non-A-transposed
                        // 2D contractions (`F32`, `F16`, `BF16`, `S8` × `NT`/`NN`, prefill & decode).
                        let simd_microkernel_call: Option<(String, String, String, String)> = if !a_tr {
                            let vm_stmt = format!("uint32_t vm = {mr}u < mma_a_mr ? {mr}u : mma_a_mr;");
                            let (vn_stmt, vk_stmt) = if b_tr {
                                (
                                    format!("uint32_t vn = {spec_n}u < mma_b_mr ? {spec_n}u : mma_b_mr;"),
                                    format!("uint32_t vk = {spec_k}u < mma_a_mc ? {spec_k}u : mma_a_mc; if (mma_b_mc < vk) vk = mma_b_mc;"),
                                )
                            } else {
                                (
                                    format!("uint32_t vn = {spec_n}u < mma_b_mc ? {spec_n}u : mma_b_mc;"),
                                    format!("uint32_t vk = {spec_k}u < mma_a_mc ? {spec_k}u : mma_a_mc; if (mma_b_mr < vk) vk = mma_b_mr;"),
                                )
                            };
                            let stream_flag = if b_stream { 1 } else { 0 };
                            let call = match (spec.a, spec.b, spec.acc, b_tr) {
                                (MatrixElem::F32, MatrixElem::F32, MatrixElem::F32, true) => Some(format!(
                                    "seismic_mma_step_f32_nt(mma_f32_{tidx}, {nr_pad}u, (const float*)mma_a_p, {a_se}, (const float*)mma_b_p, {b_se}, vm, vn, vk, {stream_flag});"
                                )),
                                (MatrixElem::F32, MatrixElem::F32, MatrixElem::F32, false) => Some(format!(
                                    "seismic_mma_step_f32_nn(mma_f32_{tidx}, {nr_pad}u, (const float*)mma_a_p, {a_se}, (const float*)mma_b_p, {b_se}, vm, vn, vk);"
                                )),
                                (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, true) => Some(format!(
                                    "seismic_mma_step_f16_nt(mma_f32_{tidx}, {nr_pad}u, mma_a_p, mma_a_sb, mma_b_p, mma_b_sb, vm, vn, vk, {stream_flag});"
                                )),
                                (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false) => Some(format!(
                                    "seismic_mma_step_f16_nn(mma_f32_{tidx}, {nr_pad}u, mma_a_p, mma_a_sb, mma_b_p, mma_b_sb, vm, vn, vk);"
                                )),
                                (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, true) => Some(format!(
                                    "seismic_mma_step_bf16_nt(mma_f32_{tidx}, {nr_pad}u, mma_a_p, mma_a_sb, mma_b_p, mma_b_sb, vm, vn, vk, {stream_flag});"
                                )),
                                (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, false) => Some(format!(
                                    "seismic_mma_step_bf16_nn(mma_f32_{tidx}, {nr_pad}u, mma_a_p, mma_a_sb, mma_b_p, mma_b_sb, vm, vn, vk);"
                                )),
                                (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, true) => Some(format!(
                                    "seismic_mma_step_s8_nt(mma_s32_{tidx}, {nr_pad}u, mma_a_p, mma_a_sb, mma_b_p, mma_b_sb, vm, vn, vk, {stream_flag});"
                                )),
                                (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, false) => Some(format!(
                                    "seismic_mma_step_s8_nn(mma_s32_{tidx}, {nr_pad}u, mma_a_p, mma_a_sb, mma_b_p, mma_b_sb, vm, vn, vk);"
                                )),
                                _ => None,
                            };
                            call.map(|c| (vm_stmt, vn_stmt, vk_stmt, c))
                        } else {
                            None
                        };

                        let has_amx_2d = if let Some((feat_macro, dp_fn, k_tile, k_pack)) = amx_dp {
                            let dst_tmm = acc.tile_id % 4;
                            let (c_ty, tile_arr) = match spec.acc {
                                MatrixElem::S32 => ("int32_t", format!("mma_s32_{tidx}")),
                                _ => ("float", format!("mma_f32_{tidx}")),
                            };
                            self.emit(&format!(
                                "#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__) && defined({feat_macro})"
                            ));
                            self.emit(&format!("for (uint32_t rm = 0u; rm < {mr}u; rm += 16u) {{"));
                            self.indent += 1;
                            self.emit(&format!("uint32_t rm_lim = (rm + 16u <= {mr}u) ? 16u : ({mr}u - rm);"));
                            self.emit(&format!("for (uint32_t rn = 0u; rn < {spec_n}u; rn += 16u) {{"));
                            self.indent += 1;
                            self.emit(&format!("uint32_t rn_lim = (rn + 16u <= {spec_n}u) ? 16u : ({spec_n}u - rn);"));
                            self.emit(&format!("_Alignas(64) {c_ty} _amx_c[256] = {{0}};"));
                            self.emit(&format!(
                                "if (rm_lim == 16u && rn_lim == 16u) {{ SEISMIC_TILE_LOAD({dst_tmm}, (const void*)&{tile_arr}[rm * {nr_pad}u + rn], (int)({nr_pad}u * 4u)); }} else {{ for (uint32_t _r = 0u; _r < rm_lim; ++_r) {{ memcpy(&_amx_c[_r * 16u], &{tile_arr}[(rm + _r) * {nr_pad}u + rn], (size_t)rn_lim * 4u); }} SEISMIC_TILE_LOAD({dst_tmm}, (const void*)_amx_c, 64); }}"
                            ));
                            self.emit(&format!("for (uint32_t rk = 0u; rk < {spec_k}u; rk += {k_tile}u) {{"));
                            self.indent += 1;
                            self.emit(&format!("uint32_t rk_lim = (rk + {k_tile}u <= {spec_k}u) ? {k_tile}u : ({spec_k}u - rk);"));
                            if !a_tr {
                                self.emit(&format!(
                                    "if (rm_lim == 16u && rk_lim == {k_tile}u && rm + 16u <= mma_a_mr && rk + {k_tile}u <= mma_a_mc && mma_a_sb > 0u) {{ SEISMIC_TILE_LOAD(4, (const void*)(mma_a_p + (size_t)rm * (size_t)mma_a_sb + (size_t)rk * {a_es}u), (int)mma_a_sb); }} else {{ _Alignas(64) uint8_t _amx_a[1024] = {{0}}; for (uint32_t _r = 0u; _r < rm_lim; ++_r) {{ uint32_t _ar = rm + _r; if (_ar >= mma_a_mr) break; for (uint32_t _k = 0u; _k < rk_lim; ++_k) {{ uint32_t _ac = rk + _k; if (_ac >= mma_a_mc) break; memcpy(&_amx_a[_r * 64u + _k * {a_es}u], mma_a_p + (size_t)_ar * (size_t)mma_a_sb + (size_t)_ac * {a_es}u, {a_es}u); }} }} SEISMIC_TILE_LOAD(4, (const void*)_amx_a, 64); }}"
                                ));
                            } else {
                                self.emit(&format!(
                                    "{{ _Alignas(64) uint8_t _amx_a[1024] = {{0}}; for (uint32_t _r = 0u; _r < rm_lim; ++_r) {{ uint32_t _ac = rm + _r; if (_ac >= mma_a_mc) break; for (uint32_t _k = 0u; _k < rk_lim; ++_k) {{ uint32_t _ar = rk + _k; if (_ar >= mma_a_mr) break; memcpy(&_amx_a[_r * 64u + _k * {a_es}u], mma_a_p + (size_t)_ar * (size_t)mma_a_sb + (size_t)_ac * {a_es}u, {a_es}u); }} }} SEISMIC_TILE_LOAD(4, (const void*)_amx_a, 64); }}"
                                ));
                            }
                            let (br_expr_b, bc_expr_b) = if b_tr {
                                ("rn + _c", "rk + _k")
                            } else {
                                ("rk + _k", "rn + _c")
                            };
                            self.emit(&format!(
                                "{{ _Alignas(64) uint8_t _amx_b[1024] = {{0}}; for (uint32_t _k = 0u; _k < rk_lim; ++_k) {{ uint32_t _kg = _k / {k_pack}u; uint32_t _kp = _k % {k_pack}u; for (uint32_t _c = 0u; _c < rn_lim; ++_c) {{ uint32_t _br = {br_expr_b}; uint32_t _bc = {bc_expr_b}; if (_br < mma_b_mr && _bc < mma_b_mc) {{ memcpy(&_amx_b[_kg * 64u + _c * 4u + _kp * {b_es}u], mma_b_p + (size_t)_br * (size_t)mma_b_sb + (size_t)_bc * {b_es}u, {b_es}u); }} }} }} SEISMIC_TILE_LOAD(6, (const void*)_amx_b, 64); }}"
                            ));
                            self.emit(&format!("{dp_fn}({dst_tmm}, 4, 6);"));
                            self.indent -= 1;
                            self.emit("}");
                            self.emit(&format!(
                                "if (rm_lim == 16u && rn_lim == 16u) {{ _tile_stored({dst_tmm}, (void*)&{tile_arr}[rm * {nr_pad}u + rn], (int)({nr_pad}u * 4u)); }} else {{ _tile_stored({dst_tmm}, (void*)_amx_c, 64); for (uint32_t _r = 0u; _r < rm_lim; ++_r) {{ memcpy(&{tile_arr}[(rm + _r) * {nr_pad}u + rn], &_amx_c[_r * 16u], (size_t)rn_lim * 4u); }} }}"
                            ));
                            self.indent -= 1;
                            self.emit("}");
                            self.indent -= 1;
                            self.emit("}");
                            self.emit("#else");
                            true
                        } else {
                            false
                        };

                        if let Some((vm_stmt, vn_stmt, vk_stmt, call_stmt)) = simd_microkernel_call {
                            self.emit(&vm_stmt);
                            self.emit(&vn_stmt);
                            self.emit(&vk_stmt);
                            self.emit(&call_stmt);
                        } else {
                            let read_a = match spec.a {
                                MatrixElem::F32 => "float av; memcpy(&av, mma_a_p + (size_t)ar * (size_t)mma_a_sb + (size_t)ac * 4u, 4);",
                                MatrixElem::F16 => "uint16_t ab; memcpy(&ab, mma_a_p + (size_t)ar * (size_t)mma_a_sb + (size_t)ac * 2u, 2); float av = seismic_f16_to_f32_scalar(ab);",
                                MatrixElem::BF16 => "uint16_t ab; memcpy(&ab, mma_a_p + (size_t)ar * (size_t)mma_a_sb + (size_t)ac * 2u, 2); float av = seismic_bf16_to_f32(ab);",
                                MatrixElem::S8 => "int32_t av = (int32_t)(int8_t)mma_a_p[(size_t)ar * (size_t)mma_a_sb + (size_t)ac];",
                                _ => unreachable!(),
                            };
                            let read_b = match spec.b {
                                MatrixElem::F32 => "float bv; memcpy(&bv, mma_b_p + (size_t)br * (size_t)mma_b_sb + (size_t)bc * 4u, 4);",
                                MatrixElem::F16 => "uint16_t bb; memcpy(&bb, mma_b_p + (size_t)br * (size_t)mma_b_sb + (size_t)bc * 2u, 2); float bv = seismic_f16_to_f32_scalar(bb);",
                                MatrixElem::BF16 => "uint16_t bb; memcpy(&bb, mma_b_p + (size_t)br * (size_t)mma_b_sb + (size_t)bc * 2u, 2); float bv = seismic_bf16_to_f32(bb);",
                                MatrixElem::S8 => "int32_t bv = (int32_t)(int8_t)mma_b_p[(size_t)br * (size_t)mma_b_sb + (size_t)bc];",
                                _ => unreachable!(),
                            };
                            let (ar_expr, ac_expr) = if a_tr { ("kk", "r") } else { ("r", "kk") };
                            let (br_expr, bc_expr) = if b_tr { ("c", "kk") } else { ("kk", "c") };
                            let acc_stmt = match spec.acc {
                                MatrixElem::S32 => format!("mma_s32_{tidx}[r * {nr_pad}u + c] = (int32_t)((uint32_t)mma_s32_{tidx}[r * {nr_pad}u + c] + (uint32_t)(av * bv));"),
                                MatrixElem::F32 => format!("mma_f32_{tidx}[r * {nr_pad}u + c] = fmaf(av, bv, mma_f32_{tidx}[r * {nr_pad}u + c]);"),
                                _ => unreachable!(),
                            };
                            self.emit(&format!(
                                "for (uint32_t r = 0u; r < {mr}u; ++r) {{ for (uint32_t c = 0u; c < {spec_n}u; ++c) {{ for (uint32_t kk = 0u; kk < {spec_k}u; ++kk) {{ uint32_t ar = {ar_expr}, ac = {ac_expr}, br = {br_expr}, bc = {bc_expr}; if (ar >= mma_a_mr || ac >= mma_a_mc || br >= mma_b_mr || bc >= mma_b_mc) continue; {read_a} {read_b} {acc_stmt} }} }} }}"
                            ));
                        }
                        if has_amx_2d {
                            self.emit("#endif");
                        }
                        self.indent -= 1;
                        self.emit("}");
                    }
                }
            }
            CpuOp::MmaMapElementsF32 {
                spec,
                acc,
                row_var,
                col_var,
                val_var,
                out_var,
                body_ops,
            } => {
                let tidx = acc.tile_index();
                let mr = acc.mr;
                let nr_pad = acc.nr;
                let spec_n = spec.n;
                self.emit("{");
                self.indent += 1;
                self.emit("uint32_t saved_map_active = active;");
                self.emit(&format!("for (uint32_t mr_r = 0u; mr_r < {mr}u; ++mr_r) {{"));
                self.indent += 1;
                self.emit(&format!(
                    "for (uint32_t mr_c = 0u; mr_c < {spec_n}u; mr_c += SEISMIC_LANES) {{"
                ));
                self.indent += 1;
                self.emit("uint32_t map_active = 0u;");
                self.emit(&format!(
                    "for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {{ if (mr_c + l < {spec_n}u) {{ map_active |= (1u << l); u32_{}[l] = mr_r; u32_{}[l] = mr_c + l; f32_{}[l] = mma_f32_{tidx}[mr_r * {nr_pad}u + mr_c + l]; }} }}",
                    row_var.0, col_var.0, val_var.0
                ));
                self.emit("active = map_active;");
                self.render_ops(body_ops);
                self.emit(&format!(
                    "for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {{ if ((map_active >> l) & 1u) mma_f32_{tidx}[mr_r * {nr_pad}u + mr_c + l] = {}; }}",
                    if self.regs.f32_uniform[out_var.0 as usize] {
                        format!("f32_{}", out_var.0)
                    } else {
                        format!("f32_{}[l]", out_var.0)
                    }
                ));
                self.indent -= 1;
                self.emit("}");
                self.indent -= 1;
                self.emit("}");
                self.emit("active = saved_map_active;");
                self.indent -= 1;
                self.emit("}");
            }
            CpuOp::MmaStoreShared {
                spec: _,
                acc,
                smem_offset,
                row_stride_bytes,
            } => {
                let tidx = acc.tile_index();
                let mr = acc.mr;
                let nr_pad = acc.nr;
                let spec_n = acc.spec.n;
                let tile_arr = match acc.spec.acc {
                    MatrixElem::S32 => format!("mma_s32_{tidx}"),
                    _ => format!("mma_f32_{tidx}"),
                };
                let (s_off, s_stride) = (
                    self.u32_lane(smem_offset.0, 0),
                    self.u32_lane(row_stride_bytes.0, 0),
                );
                self.emit(&format!(
                    "{{ uint32_t base_off = {s_off}; uint32_t stride_b = {s_stride}; for (uint32_t r = 0u; r < {mr}u; ++r) {{ memcpy(smem + base_off + r * stride_b, &{tile_arr}[r * {nr_pad}u], (size_t){spec_n}u * 4u); }} }}"
                ));
            }
            CpuOp::MmaStoreGlobalMasked {
                spec: _,
                acc,
                dst_base,
                dst_byte_offset,
                row_stride_bytes,
                valid_m,
                valid_n,
            } => {
                let tidx = acc.tile_index();
                let mr = acc.mr;
                let nr_pad = acc.nr;
                let spec_n = acc.spec.n;
                let (s_vm, s_vn, s_base, s_off, s_stride) = (
                    self.u32_lane(valid_m.0, 0),
                    self.u32_lane(valid_n.0, 0),
                    self.u64_lane(dst_base.0, 0),
                    self.u32_lane(dst_byte_offset.0, 0),
                    self.u64_lane(row_stride_bytes.0, 0),
                );
                match acc.spec.acc {
                    MatrixElem::S32 => {
                        self.emit(&format!(
                            "{{ uint32_t vm = {s_vm}; uint32_t vn = {s_vn}; if (vm > {mr}u) vm = {mr}u; if (vn > {spec_n}u) vn = {spec_n}u; uint8_t* p = (uint8_t*)(uintptr_t)({s_base} + (uint64_t){s_off}); seismic_mma_store_global_masked_s32(p, {s_stride}, mma_s32_{tidx}, {nr_pad}u, vm, vn); }}"
                        ));
                    }
                    _ => {
                        self.emit(&format!(
                            "{{ uint32_t vm = {s_vm}; uint32_t vn = {s_vn}; if (vm > {mr}u) vm = {mr}u; if (vn > {spec_n}u) vn = {spec_n}u; uint8_t* p = (uint8_t*)(uintptr_t)({s_base} + (uint64_t){s_off}); seismic_mma_store_global_masked_f32(p, {s_stride}, mma_f32_{tidx}, {nr_pad}u, vm, vn); }}"
                        ));
                    }
                }
            }
        }
    }
}

fn c_cmp_code(op: SimtCmp) -> u32 {
    match op {
        SimtCmp::Eq => 0,
        SimtCmp::Ne => 1,
        SimtCmp::Lt => 2,
        SimtCmp::Le => 3,
        SimtCmp::Gt => 4,
        SimtCmp::Ge => 5,
    }
}

fn c_cmp_infix(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "==",
        SimtCmp::Ne => "!=",
        SimtCmp::Lt => "<",
        SimtCmp::Le => "<=",
        SimtCmp::Gt => ">",
        SimtCmp::Ge => ">=",
    }
}

const EXACT_FLOAT_MODE: &str = r#"#if defined(__FAST_MATH__)
#error "Seismic exact arithmetic requires strict floating-point compilation"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#else
#pragma STDC FP_CONTRACT OFF
#endif
"#;

const C_PREAMBLE: &str = r#"#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __aarch64__
#include <arm_neon.h>
#endif

#ifdef __x86_64__
#include <immintrin.h>
#endif

// The C compiler can expose more instructions than the selected target.
// Explicit SIMD instructions require the intersection of both permissions.
#if SEISMIC_TARGET_ARM_NEON && defined(__aarch64__) && defined(__ARM_NEON)
#define SEISMIC_NEON 1
#if SEISMIC_TARGET_ARM_SDOT && defined(__ARM_FEATURE_DOTPROD)
#define SEISMIC_SDOT 1
#endif
#endif
#if SEISMIC_TARGET_AVX2 && defined(__AVX2__) && SEISMIC_LANES == 8u
#define SEISMIC_AVX2 1
#if SEISMIC_TARGET_X86_VNNI && defined(__AVXVNNI__)
#define SEISMIC_DPBUSD_256 _mm256_dpbusd_avx_epi32
#elif SEISMIC_TARGET_X86_VNNI && defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define SEISMIC_DPBUSD_256 _mm256_dpbusd_epi32
#endif
#endif
#if SEISMIC_TARGET_AVX512 && defined(__AVX512F__) && SEISMIC_LANES == 16u
#define SEISMIC_AVX512 1
#if SEISMIC_TARGET_X86_VNNI && defined(__AVX512VNNI__)
#define SEISMIC_AVX512_VNNI 1
#endif
#if SEISMIC_TARGET_X86_BF16 && defined(__AVX512BF16__)
#define SEISMIC_AVX512_BF16 1
#endif
#endif

typedef uint16_t sv_u16 __attribute__((vector_size(SEISMIC_LANES * 2)));
typedef uint32_t sv_u32 __attribute__((vector_size(SEISMIC_LANES * 4)));
typedef int32_t  sv_s32 __attribute__((vector_size(SEISMIC_LANES * 4)));
typedef uint64_t sv_u64 __attribute__((vector_size(SEISMIC_LANES * 8)));
typedef float    sv_f32 __attribute__((vector_size(SEISMIC_LANES * 4)));
typedef struct { sv_u32 v0, v1, v2, v3; } sv_u32x4;

static inline float seismic_u32_to_f32(uint32_t bits) {
    float v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static inline uint32_t seismic_f32_to_u32(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline float seismic_bf16_to_f32(uint16_t bits) {
    return seismic_u32_to_f32(((uint32_t)bits) << 16);
}

static inline uint16_t seismic_f32_to_bf16(float v) {
    uint32_t bits = seismic_f32_to_u32(v);
    if (isnan(v)) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounded = bits + 0x7FFFu + lsb;
    return (uint16_t)(rounded >> 16);
}

static inline float seismic_f16_to_f32(uint16_t bits) {
    uint32_t sign = ((uint32_t)(bits & 0x8000u)) << 16;
    uint32_t exp = (uint32_t)((bits >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(bits & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) {
            return seismic_u32_to_f32(sign);
        }
        float val = ((float)mant) * ldexpf(1.0f, -24);
        return sign != 0u ? -val : val;
    }
    if (exp == 31u) {
        return seismic_u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    uint32_t f32_exp = (exp + 127u - 15u) << 23;
    return seismic_u32_to_f32(sign | f32_exp | (mant << 13));
}

static inline uint16_t seismic_f32_to_f16(float v) {
    uint32_t bits = seismic_f32_to_u32(v);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu);
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp == 255) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | (uint16_t)(mant >> 13));
    }
    int32_t unbiased = exp - 127;
    if (unbiased > 15) return (uint16_t)(sign | 0x7C00u);
    if (unbiased < -25) return sign;
    if (unbiased < -14) {
        // Include the halfway binade at 2^-25. A carry can produce min-normal.
        uint32_t full_mant = mant | 0x00800000u;
        int32_t shift = (-14 - unbiased) + 13;
        uint32_t halfway = 1u << (shift - 1);
        uint32_t rounded = full_mant + halfway - 1u + ((full_mant >> shift) & 1u);
        return (uint16_t)(sign | (uint16_t)(rounded >> shift));
    }
    uint16_t h_exp = (uint16_t)((unbiased + 15) << 10);
    uint32_t round_bit = 1u << 12;
    uint32_t rounded = mant + round_bit - 1u + ((mant >> 13) & 1u);
    if (rounded >= 0x00800000u) {
        return (uint16_t)(sign | (h_exp + 0x0400u));
    }
    return (uint16_t)(sign | h_exp | (uint16_t)(rounded >> 13));
}

static inline uint32_t seismic_prmt_u32(uint32_t a, uint32_t b, uint32_t selector) {
    uint8_t src[8] = {
        (uint8_t)(a & 0xFFu), (uint8_t)((a >> 8) & 0xFFu),
        (uint8_t)((a >> 16) & 0xFFu), (uint8_t)((a >> 24) & 0xFFu),
        (uint8_t)(b & 0xFFu), (uint8_t)((b >> 8) & 0xFFu),
        (uint8_t)((b >> 16) & 0xFFu), (uint8_t)((b >> 24) & 0xFFu),
    };
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        uint32_t sel = (selector >> (4u * i)) & 0xFu;
        uint8_t byte = src[sel & 7u];
        uint8_t val = (sel & 8u) ? ((byte & 0x80u) ? 0xFFu : 0x00u) : byte;
        out |= ((uint32_t)val) << (8u * i);
    }
    return out;
}

static inline uint32_t seismic_lop3_scalar(uint32_t a, uint32_t b, uint32_t c, uint8_t imm_lut) {
    uint32_t out = 0u;
    for (uint8_t bit_idx = 0u; bit_idx < 8u; ++bit_idx) {
        if ((imm_lut >> bit_idx) & 1u) {
            uint32_t ma = (bit_idx & 4u) ? a : ~a;
            uint32_t mb = (bit_idx & 2u) ? b : ~b;
            uint32_t mc = (bit_idx & 1u) ? c : ~c;
            out |= ma & mb & mc;
        }
    }
    return out;
}

static inline uint32_t seismic_atomic_rmw_u32(
    _Atomic uint32_t* p,
    uint32_t op,
    uint32_t arg,
    uint32_t expected_in
) {
    if (op == 0u) {
        return atomic_fetch_add_explicit(p, arg, memory_order_acq_rel);
    }
    if (op == 1u) {
        return atomic_exchange_explicit(p, arg, memory_order_acq_rel);
    }
    if (op == 2u) {
        uint32_t expected = expected_in;
        atomic_compare_exchange_strong_explicit(p, &expected, arg, memory_order_acq_rel, memory_order_acquire);
        return expected;
    }
    uint32_t old = atomic_load_explicit(p, memory_order_relaxed);
    for (;;) {
        uint32_t next = old;
        if (op == 3u) next = old > arg ? old : arg;
        else if (op == 4u) next = old < arg ? old : arg;
        else if (op == 5u) {
            int32_t oi = (int32_t)old, ai = (int32_t)arg;
            next = (uint32_t)(oi > ai ? oi : ai);
        } else if (op == 6u) {
            int32_t oi = (int32_t)old, ai = (int32_t)arg;
            next = (uint32_t)(oi < ai ? oi : ai);
        }
        if (atomic_compare_exchange_weak_explicit(p, &old, next, memory_order_acq_rel, memory_order_acquire)) {
            return old;
        }
    }
}

#ifdef SEISMIC_NEON
static inline uint32x4_t seismic_neon_mask4(uint32_t m) {
    uint32_t mv[4] = {
        (m & 1u) ? 0xFFFFFFFFu : 0u,
        (m & 2u) ? 0xFFFFFFFFu : 0u,
        (m & 4u) ? 0xFFFFFFFFu : 0u,
        (m & 8u) ? 0xFFFFFFFFu : 0u,
    };
    return vld1q_u32(mv);
}
#endif

#ifdef SEISMIC_AVX2
static inline __m256i seismic_avx2_mask8(uint32_t m) {
    int32_t mv[8] = {
        (m & 1u) ? -1 : 0, (m & 2u) ? -1 : 0, (m & 4u) ? -1 : 0, (m & 8u) ? -1 : 0,
        (m & 16u) ? -1 : 0, (m & 32u) ? -1 : 0, (m & 64u) ? -1 : 0, (m & 128u) ? -1 : 0,
    };
    return _mm256_loadu_si256((const __m256i*)mv);
}
#endif

#ifdef SEISMIC_AVX512
static inline __mmask16 seismic_avx512_mask16(uint32_t mask, uint32_t base, uint32_t lanes) {
    uint32_t rem = lanes - base;
    uint32_t bound = rem >= 16u ? 0xFFFFu : ((1u << rem) - 1u);
    return (__mmask16)(((mask >> base) & 0xFFFFu) & bound);
}
#endif

#if SEISMIC_LANES == 4u
static inline sv_u16 sv_splat_u16(uint16_t x) { return (sv_u16){x, x, x, x}; }
static inline sv_u32 sv_splat_u32(uint32_t x) { return (sv_u32){x, x, x, x}; }
static inline sv_s32 sv_splat_s32(int32_t x)  { return (sv_s32){x, x, x, x}; }
static inline sv_u64 sv_splat_u64(uint64_t x) { return (sv_u64){x, x, x, x}; }
static inline sv_f32 sv_splat_f32(float x)    { return (sv_f32){x, x, x, x}; }
static inline sv_u32 sv_lane_iota(uint32_t b) { return (sv_u32){b, b + 1u, b + 2u, b + 3u}; }
#elif SEISMIC_LANES == 8u
static inline sv_u16 sv_splat_u16(uint16_t x) { return (sv_u16){x, x, x, x, x, x, x, x}; }
static inline sv_u32 sv_splat_u32(uint32_t x) { return (sv_u32){x, x, x, x, x, x, x, x}; }
static inline sv_s32 sv_splat_s32(int32_t x)  { return (sv_s32){x, x, x, x, x, x, x, x}; }
static inline sv_u64 sv_splat_u64(uint64_t x) { return (sv_u64){x, x, x, x, x, x, x, x}; }
static inline sv_f32 sv_splat_f32(float x)    { return (sv_f32){x, x, x, x, x, x, x, x}; }
static inline sv_u32 sv_lane_iota(uint32_t b) {
    return (sv_u32){b + 0u, b + 1u, b + 2u, b + 3u, b + 4u, b + 5u, b + 6u, b + 7u};
}
#elif SEISMIC_LANES == 16u
static inline sv_u16 sv_splat_u16(uint16_t x) {
    return (sv_u16){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x};
}
static inline sv_u32 sv_splat_u32(uint32_t x) {
    return (sv_u32){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x};
}
static inline sv_s32 sv_splat_s32(int32_t x) {
    return (sv_s32){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x};
}
static inline sv_u64 sv_splat_u64(uint64_t x) {
    return (sv_u64){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x};
}
static inline sv_f32 sv_splat_f32(float x) {
    return (sv_f32){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x};
}
static inline sv_u32 sv_lane_iota(uint32_t b) {
    return (sv_u32){
        b + 0u, b + 1u, b + 2u, b + 3u, b + 4u, b + 5u, b + 6u, b + 7u,
        b + 8u, b + 9u, b + 10u, b + 11u, b + 12u, b + 13u, b + 14u, b + 15u
    };
}
#else
static inline sv_u16 sv_splat_u16(uint16_t x) { sv_u16 r = {0}; for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = x; return r; }
static inline sv_u32 sv_splat_u32(uint32_t x) { sv_u32 r = {0}; for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = x; return r; }
static inline sv_s32 sv_splat_s32(int32_t x)  { sv_s32 r = {0}; for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = x; return r; }
static inline sv_u64 sv_splat_u64(uint64_t x) { sv_u64 r = {0}; for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = x; return r; }
static inline sv_f32 sv_splat_f32(float x)    { sv_f32 r = {0}; for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = x; return r; }
static inline sv_u32 sv_lane_iota(uint32_t b) { sv_u32 r = {0}; for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = b + l; return r; }
#endif

static inline int32_t seismic_cvt_f32_to_s32_rz_scalar(float x) {
    if (!(x == x)) return 0;
    if (x >= 2147483648.0f) return INT32_MAX;
    if (x <= -2147483648.0f) return INT32_MIN;
    return (int32_t)truncf(x);
}

static inline float seismic_f16_to_f32_scalar(uint16_t h) {
#if defined(__F16C__) && (defined(SEISMIC_AVX2) || defined(SEISMIC_AVX512))
    return _cvtsh_ss(h);
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint16_t arr[4] = {h, 0u, 0u, 0u};
    float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(arr)));
    return vgetq_lane_f32(f, 0);
#else
    return seismic_f16_to_f32(h);
#endif
}

// All emitted execution scopes (`tid_base < block_x`, `if (then_mask != 0u)`,
// `if (iter_mask == 0u) break;`, `mr_c < spec_n`) guarantee `active != 0u` by
// construction, so uniform scalar loads are unconditional and fold directly into
// AVX-512 `{1to16}` embedded memory-broadcast operands (`vpdpbusd`, `vmulps`, `vfmadd231ps`).
static inline uint32_t seismic_ld_u8_scalar(uint64_t base, uint32_t off, uint32_t active) {
    (void)active;
    return (uint32_t)(*(const uint8_t*)(uintptr_t)(base + (uint64_t)off));
}
static inline uint16_t seismic_ld_u16_scalar(uint64_t base, uint32_t off, uint32_t active) {
    (void)active;
    uint16_t v;
    memcpy(&v, (const uint8_t*)(uintptr_t)(base + (uint64_t)off), 2);
    return v;
}
static inline uint32_t seismic_ld_u32_scalar(uint64_t base, uint32_t off, uint32_t active) {
    (void)active;
    uint32_t v;
    memcpy(&v, (const uint8_t*)(uintptr_t)(base + (uint64_t)off), 4);
    return v;
}
static inline float seismic_ld_f32_scalar(uint64_t base, uint32_t off, uint32_t active) {
    (void)active;
    float v;
    memcpy(&v, (const uint8_t*)(uintptr_t)(base + (uint64_t)off), 4);
    return v;
}

static inline sv_f32 sv_bitcast_u32_to_f32(sv_u32 v) { sv_f32 r; memcpy(&r, &v, sizeof(r)); return r; }
static inline sv_u32 sv_bitcast_f32_to_u32(sv_f32 v) { sv_u32 r; memcpy(&r, &v, sizeof(r)); return r; }
static inline sv_u32 sv_bitcast_s32_to_u32(sv_s32 v) { sv_u32 r; memcpy(&r, &v, sizeof(r)); return r; }
static inline sv_s32 sv_bitcast_u32_to_s32(sv_u32 v) { sv_s32 r; memcpy(&r, &v, sizeof(r)); return r; }

static inline sv_u32 sv_blend_u32(sv_u32 old, sv_u32 val, uint32_t mask) {
#if defined(SEISMIC_AVX512)
    __m512i o, v;
    memcpy(&o, &old, sizeof(o));
    memcpy(&v, &val, sizeof(v));
    __m512i r = _mm512_mask_mov_epi32(o, (__mmask16)mask, v);
    sv_u32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#elif defined(SEISMIC_AVX2)
    __m256i o, v;
    memcpy(&o, &old, sizeof(o));
    memcpy(&v, &val, sizeof(v));
    __m256i r = _mm256_blendv_epi8(o, v, seismic_avx2_mask8(mask));
    sv_u32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint32x4_t o, v;
    memcpy(&o, &old, sizeof(o));
    memcpy(&v, &val, sizeof(v));
    uint32x4_t r = vbslq_u32(seismic_neon_mask4(mask), v, o);
    sv_u32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#else
    sv_u32 out = old;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((mask >> l) & 1u) out[l] = val[l]; }
    return out;
#endif
}

static inline sv_s32 sv_blend_s32(sv_s32 old, sv_s32 val, uint32_t mask) {
    return sv_bitcast_u32_to_s32(sv_blend_u32(sv_bitcast_s32_to_u32(old), sv_bitcast_s32_to_u32(val), mask));
}

static inline sv_f32 sv_blend_f32(sv_f32 old, sv_f32 val, uint32_t mask) {
#if defined(SEISMIC_AVX512)
    __m512 o, v;
    memcpy(&o, &old, sizeof(o));
    memcpy(&v, &val, sizeof(v));
    __m512 r = _mm512_mask_mov_ps(o, (__mmask16)mask, v);
    sv_f32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#elif defined(SEISMIC_AVX2)
    __m256 o, v;
    memcpy(&o, &old, sizeof(o));
    memcpy(&v, &val, sizeof(v));
    __m256 r = _mm256_blendv_ps(o, v, _mm256_castsi256_ps(seismic_avx2_mask8(mask)));
    sv_f32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    float32x4_t o, v;
    memcpy(&o, &old, sizeof(o));
    memcpy(&v, &val, sizeof(v));
    float32x4_t r = vbslq_f32(seismic_neon_mask4(mask), v, o);
    sv_f32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#else
    sv_f32 out = old;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((mask >> l) & 1u) out[l] = val[l]; }
    return out;
#endif
}

static inline sv_u64 sv_blend_u64(sv_u64 old, sv_u64 val, uint32_t mask) {
#if defined(SEISMIC_AVX512)
    __m512i o0, o1, v0, v1;
    memcpy(&o0, (const uint8_t*)&old, 64);
    memcpy(&o1, (const uint8_t*)&old + 64, 64);
    memcpy(&v0, (const uint8_t*)&val, 64);
    memcpy(&v1, (const uint8_t*)&val + 64, 64);
    __m512i r0 = _mm512_mask_mov_epi64(o0, (__mmask8)(mask & 0xFFu), v0);
    __m512i r1 = _mm512_mask_mov_epi64(o1, (__mmask8)((mask >> 8) & 0xFFu), v1);
    sv_u64 out;
    memcpy((uint8_t*)&out, &r0, 64);
    memcpy((uint8_t*)&out + 64, &r1, 64);
    return out;
#else
    sv_u64 out = old;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((mask >> l) & 1u) out[l] = val[l]; }
    return out;
#endif
}

static inline sv_u16 sv_blend_u16(sv_u16 old, sv_u16 val, uint32_t mask) {
    sv_u16 out = old;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((mask >> l) & 1u) out[l] = val[l]; }
    return out;
}

static inline sv_u32 sv_shr_i32(sv_u32 a, sv_u32 shift) {
    sv_s32 sa = sv_bitcast_u32_to_s32(a);
    sv_s32 ss = sv_bitcast_u32_to_s32(shift & sv_splat_u32(31u));
    return sv_bitcast_s32_to_u32(sa >> ss);
}

static inline sv_u64 sv_cvt_u32_to_u64(sv_u32 v) {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
    return __builtin_convertvector(v, sv_u64);
#else
    sv_u64 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = (uint64_t)v[l];
    return r;
#endif
}

static inline sv_u32 sv_cvt_u64_to_u32(sv_u64 v) {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
    return __builtin_convertvector(v, sv_u32);
#else
    sv_u32 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = (uint32_t)v[l];
    return r;
#endif
}

static inline sv_f32 sv_cvt_s32_to_f32(sv_s32 v) {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
    return __builtin_convertvector(v, sv_f32);
#else
    sv_f32 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = (float)v[l];
    return r;
#endif
}

static inline sv_s32 sv_cvt_f32_to_s32_rz(sv_f32 v) {
#if defined(SEISMIC_AVX512)
    __m512 vf; memcpy(&vf, &v, 64);
    __m512i r = _mm512_cvttps_epi32(vf);
    __mmask16 is_nan = _mm512_cmp_ps_mask(vf, vf, _CMP_UNORD_Q);
    __mmask16 ge_max = _mm512_cmp_ps_mask(vf, _mm512_set1_ps(2147483648.0f), _CMP_GE_OQ);
    r = _mm512_mask_mov_epi32(r, ge_max, _mm512_set1_epi32(INT32_MAX));
    r = _mm512_mask_mov_epi32(r, is_nan, _mm512_setzero_si512());
    sv_s32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    float32x4_t vf; memcpy(&vf, &v, 16);
    int32x4_t r = vcvtq_s32_f32(vf);
    sv_s32 out; memcpy(&out, &r, 16); return out;
#else
    sv_s32 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        float x = v[l];
        if (!(x == x)) {
            r[l] = 0;
        } else if (x >= 2147483648.0f) {
            r[l] = INT32_MAX;
        } else if (x <= -2147483648.0f) {
            r[l] = INT32_MIN;
        } else {
            r[l] = (int32_t)truncf(x);
        }
    }
    return r;
#endif
}

static inline sv_f32 sv_cvt_f16_to_f32_uniform(uint16_t h) {
    return sv_splat_f32(seismic_f16_to_f32_scalar(h));
}

static inline sv_f32 sv_cvt_f16_to_f32(sv_u16 v) {
#if defined(SEISMIC_AVX512)
    __m256i vh; memcpy(&vh, &v, 32);
    __m512 r = _mm512_cvtph_ps(vh);
    sv_f32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_AVX2) && defined(__F16C__)
    __m128i vh; memcpy(&vh, &v, 16);
    __m256 r = _mm256_cvtph_ps(vh);
    sv_f32 out; memcpy(&out, &r, 32); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint16x4_t vh; memcpy(&vh, &v, 8);
    float32x4_t r = vcvt_f32_f16(vreinterpret_f16_u16(vh));
    sv_f32 out; memcpy(&out, &r, 16); return out;
#else
    sv_f32 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = seismic_f16_to_f32(v[l]);
    return r;
#endif
}

static inline sv_u16 sv_cvt_f32_to_f16(sv_f32 v) {
#if defined(SEISMIC_AVX512)
    __m512 vf; memcpy(&vf, &v, 64);
    __m256i r = _mm512_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    sv_u16 out; memcpy(&out, &r, 32); return out;
#elif defined(SEISMIC_AVX2) && defined(__F16C__)
    __m256 vf; memcpy(&vf, &v, 32);
    __m128i r = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    sv_u16 out; memcpy(&out, &r, 16); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    float32x4_t vf; memcpy(&vf, &v, 16);
    uint16x4_t r = vreinterpret_u16_f16(vcvt_f16_f32(vf));
    sv_u16 out; memcpy(&out, &r, 8); return out;
#else
    sv_u16 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = seismic_f32_to_f16(v[l]);
    return r;
#endif
}

static inline sv_f32 sv_cvt_bf16_to_f32(sv_u16 v) {
#if defined(SEISMIC_AVX512)
    __m256i vh; memcpy(&vh, &v, 32);
    __m512i r = _mm512_slli_epi32(_mm512_cvtepu16_epi32(vh), 16);
    sv_f32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_AVX2)
    __m128i vh; memcpy(&vh, &v, 16);
    __m256i r = _mm256_slli_epi32(_mm256_cvtepu16_epi32(vh), 16);
    sv_f32 out; memcpy(&out, &r, 32); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint16x4_t vh; memcpy(&vh, &v, 8);
    float32x4_t r = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vh), 16));
    sv_f32 out; memcpy(&out, &r, 16); return out;
#else
    sv_f32 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = seismic_bf16_to_f32(v[l]);
    return r;
#endif
}

static inline sv_u16 sv_cvt_f32_to_bf16(sv_f32 v) {
#if defined(SEISMIC_AVX512)
    __m512i u; memcpy(&u, &v, 64);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb)), 16);
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(
        _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF)),
        _mm512_set1_epi32(0x7F800000));
    rounded = _mm512_mask_mov_epi32(rounded, is_nan, _mm512_set1_epi32(0x7FC0));
    __m256i packed = _mm512_cvtepi32_epi16(rounded);
    sv_u16 r; memcpy(&r, &packed, 32); return r;
#else
    sv_u16 r = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) r[l] = seismic_f32_to_bf16(v[l]);
    return r;
#endif
}

static inline sv_f32 sv_fma_f32(sv_f32 a, sv_f32 b, sv_f32 c) {
#if defined(SEISMIC_AVX512)
    __m512 va, vb, vc;
    memcpy(&va, &a, sizeof(va));
    memcpy(&vb, &b, sizeof(vb));
    memcpy(&vc, &c, sizeof(vc));
    __m512 r = _mm512_fmadd_ps(va, vb, vc);
    sv_f32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#elif defined(SEISMIC_AVX2) && defined(__FMA__)
    __m256 va, vb, vc;
    memcpy(&va, &a, sizeof(va));
    memcpy(&vb, &b, sizeof(vb));
    memcpy(&vc, &c, sizeof(vc));
    __m256 r = _mm256_fmadd_ps(va, vb, vc);
    sv_f32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    float32x4_t va, vb, vc;
    memcpy(&va, &a, sizeof(va));
    memcpy(&vb, &b, sizeof(vb));
    memcpy(&vc, &c, sizeof(vc));
    float32x4_t r = vfmaq_f32(vc, va, vb);
    sv_f32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = fmaf(a[l], b[l], c[l]);
    return out;
#endif
}

static inline sv_f32 sv_max_f32(sv_f32 a, sv_f32 b) {
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    float32x4_t va, vb;
    memcpy(&va, &a, sizeof(va));
    memcpy(&vb, &b, sizeof(vb));
    float32x4_t r = vmaxnmq_f32(va, vb);
    sv_f32 out;
    memcpy(&out, &r, sizeof(out));
    return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = fmaxf(a[l], b[l]);
    return out;
#endif
}

static inline sv_u32 sv_min_u32(sv_u32 a, sv_u32 b) {
#if defined(SEISMIC_AVX512)
    __m512i va, vb; memcpy(&va, &a, 64); memcpy(&vb, &b, 64);
    __m512i r = _mm512_min_epu32(va, vb);
    sv_u32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint32x4_t va, vb; memcpy(&va, &a, 16); memcpy(&vb, &b, 16);
    uint32x4_t r = vminq_u32(va, vb);
    sv_u32 out; memcpy(&out, &r, 16); return out;
#else
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = a[l] < b[l] ? a[l] : b[l];
    return out;
#endif
}

static inline sv_u32 sv_max_u32(sv_u32 a, sv_u32 b) {
#if defined(SEISMIC_AVX512)
    __m512i va, vb; memcpy(&va, &a, 64); memcpy(&vb, &b, 64);
    __m512i r = _mm512_max_epu32(va, vb);
    sv_u32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint32x4_t va, vb; memcpy(&va, &a, 16); memcpy(&vb, &b, 16);
    uint32x4_t r = vmaxq_u32(va, vb);
    sv_u32 out; memcpy(&out, &r, 16); return out;
#else
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = a[l] > b[l] ? a[l] : b[l];
    return out;
#endif
}

static inline sv_u32 sv_min_i32(sv_u32 a, sv_u32 b) {
#if defined(SEISMIC_AVX512)
    __m512i va, vb; memcpy(&va, &a, 64); memcpy(&vb, &b, 64);
    __m512i r = _mm512_min_epi32(va, vb);
    sv_u32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    int32x4_t va, vb; memcpy(&va, &a, 16); memcpy(&vb, &b, 16);
    int32x4_t r = vminq_s32(va, vb);
    sv_u32 out; memcpy(&out, &r, 16); return out;
#else
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        int32_t av = (int32_t)a[l], bv = (int32_t)b[l];
        out[l] = (uint32_t)(av < bv ? av : bv);
    }
    return out;
#endif
}

static inline sv_u32 sv_max_i32(sv_u32 a, sv_u32 b) {
#if defined(SEISMIC_AVX512)
    __m512i va, vb; memcpy(&va, &a, 64); memcpy(&vb, &b, 64);
    __m512i r = _mm512_max_epi32(va, vb);
    sv_u32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    int32x4_t va, vb; memcpy(&va, &a, 16); memcpy(&vb, &b, 16);
    int32x4_t r = vmaxq_s32(va, vb);
    sv_u32 out; memcpy(&out, &r, 16); return out;
#else
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        int32_t av = (int32_t)a[l], bv = (int32_t)b[l];
        out[l] = (uint32_t)(av > bv ? av : bv);
    }
    return out;
#endif
}

#if defined(SEISMIC_AVX512)
#define SEISMIC_SV_LOP3_U32(a, b, c, imm) __extension__ ({ \
    __m512i _va, _vb, _vc; \
    sv_u32 _ta = (a), _tb = (b), _tc = (c); \
    memcpy(&_va, &_ta, 64); memcpy(&_vb, &_tb, 64); memcpy(&_vc, &_tc, 64); \
    __m512i _vr = _mm512_ternarylogic_epi32(_va, _vb, _vc, (imm)); \
    sv_u32 _out; memcpy(&_out, &_vr, 64); _out; \
})
#else
static inline sv_u32 sv_lop3_u32_fn(sv_u32 a, sv_u32 b, sv_u32 c, uint8_t imm) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = seismic_lop3_scalar(a[l], b[l], c[l], imm);
    return out;
}
#define SEISMIC_SV_LOP3_U32(a, b, c, imm) sv_lop3_u32_fn((a), (b), (c), (uint8_t)(imm))
#endif

static inline sv_u32 sv_prmt_u32(sv_u32 a, sv_u32 b, uint32_t selector) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = seismic_prmt_u32(a[l], b[l], selector);
    return out;
}

static inline sv_u32 sv_div_u32(sv_u32 a, sv_u32 b) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = b[l] == 0u ? 0u : (a[l] / b[l]);
    return out;
}

static inline sv_u32 sv_rem_u32(sv_u32 a, sv_u32 b) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = b[l] == 0u ? 0u : (a[l] % b[l]);
    return out;
}

static inline sv_u32 sv_rem_u64_u32(sv_u64 a, uint32_t rhs) {
    sv_u32 out = {0};
    if (rhs == 0u) return out;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = (uint32_t)(a[l] % (uint64_t)rhs);
    return out;
}

static inline sv_u64 sv_div_u64(sv_u64 a, sv_u64 b) {
    sv_u64 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = b[l] == 0ULL ? 0ULL : (a[l] / b[l]);
    return out;
}

static inline sv_u64 sv_rem_u64(sv_u64 a, sv_u64 b) {
    sv_u64 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = b[l] == 0ULL ? 0ULL : (a[l] % b[l]);
    return out;
}

static inline sv_f32 sv_exp2_f32(sv_f32 a, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512 va; memcpy(&va, &a, 64);
    __mmask16 km = (__mmask16)active;
    __mmask16 nan_m = _mm512_cmp_ps_mask(va, va, _CMP_UNORD_Q);
    __m512 x = _mm512_max_ps(_mm512_min_ps(va, _mm512_set1_ps(128.0f)), _mm512_set1_ps(-150.0f));
    __m512 n = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_sub_ps(x, n);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.535345364e-4f), f, _mm512_set1_ps(1.339883427e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.618436918e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.550332740e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.402264774e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.931471825e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    __m512 r = _mm512_maskz_scalef_ps(km, p, n);
    r = _mm512_mask_mov_ps(r, (__mmask16)(km & nan_m), va);
    sv_f32 out; memcpy(&out, &r, 64); return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = exp2f(a[l]); }
    return out;
#endif
}

static inline float seismic_ref_exp_f32(float x) {
#if defined(__clang__) || defined(__STDC_VERSION__)
#pragma STDC FP_CONTRACT OFF
#endif
    uint32_t bits = seismic_f32_to_u32(x);
    uint32_t abs_bits = bits & 0x7FFFFFFFu;
    int negative = (bits & 0x80000000u) != 0u;
    int nan = abs_bits > 0x7F800000u;
    int overflow = !negative && abs_bits >= 0x42B17218u;
    int underflow = negative && abs_bits > 0x42CFF1B5u;
    int reduces = abs_bits > 0x3EB17218u;
    int medium = abs_bits < 0x3F851592u;
    int tiny = abs_bits < 0x39000000u;

    float medium_hi = x - seismic_u32_to_f32(negative ? 0xBF317200u : 0x3F317200u);
    float medium_lo = seismic_u32_to_f32(negative ? 0xB5BFBE8Eu : 0x35BFBE8Eu);
    int32_t medium_k = negative ? -1 : 1;

    float half = seismic_u32_to_f32(negative ? 0xBF000000u : 0x3F000000u);
    float large_k_arg = seismic_u32_to_f32(0x3FB8AA3Bu) * x + half;
    int32_t large_k = (large_k_arg != large_k_arg) ? 0
        : (large_k_arg >= 2147483648.0f) ? 2147483647
        : (large_k_arg <= -2147483648.0f) ? (-2147483647 - 1)
        : (int32_t)large_k_arg;
    float large_kf = (float)large_k;
    float large_hi = x - large_kf * seismic_u32_to_f32(0x3F317200u);
    float large_lo = large_kf * seismic_u32_to_f32(0x35BFBE8Eu);

    float hi = medium ? medium_hi : large_hi;
    float lo = medium ? medium_lo : large_lo;
    int32_t k = reduces ? (medium ? medium_k : large_k) : 0;
    float r = reduces ? (hi - lo) : x;

    float one = seismic_u32_to_f32(0x3F800000u);
    float two = seismic_u32_to_f32(0x40000000u);
    float t = r * r;
    float c = r - t * (seismic_u32_to_f32(0x3E2AAA8Fu) + t * seismic_u32_to_f32(0xBB355215u));
    float rc = r * c;
    float unreduced = one - ((rc / (c - two)) - r);
    float y = one - ((lo - (rc / (two - c))) - hi);

    int deep = k < -125;
    int32_t field = k + (deep ? (0x7F + 100) : 0x7F);
    float twopk = seismic_u32_to_f32(((uint32_t)field) << 23);
    float scaled = y * twopk;
    if (deep) scaled = scaled * seismic_u32_to_f32(0x0D800000u);
    if (k == 128) scaled = (y * two) * seismic_u32_to_f32(0x7F000000u);

    float ordinary = (k == 0) ? unreduced : scaled;
    if (tiny) ordinary = one + x;
    if (overflow) ordinary = seismic_u32_to_f32(0x7F800000u);
    if (underflow) ordinary = 0.0f;
    return nan ? seismic_u32_to_f32(0x7FC00000u) : ordinary;
}

static inline float seismic_ref_exp2_f32(float x) {
#if defined(__clang__) || defined(__STDC_VERSION__)
#pragma STDC FP_CONTRACT OFF
#endif
    uint32_t bits = seismic_f32_to_u32(x);
    uint32_t magnitude = bits & 0x7FFFFFFFu;
    int nan = magnitude > 0x7F800000u;
    int overflow = x >= 128.0f;
    int underflow = x <= -150.0f;
    float safe = (nan || overflow || underflow) ? 0.0f : x;
    float rounded = rintf(safe);
    int32_t k = (int32_t)rounded;
    float fraction = safe - rounded;
    float hi = fraction * seismic_u32_to_f32(0x3F317200u);
    float lo = fraction * seismic_u32_to_f32(0x35BFBE8Eu);
    float y = seismic_ref_exp_f32(hi + lo);
    int deep = k < -126;
    int top = k == 128;
    int32_t scale_k = top ? 127 : k;
    int32_t field = scale_k + (deep ? (127 + 24) : 127);
    float scale = seismic_u32_to_f32(((uint32_t)field) << 23);
    float result = y * scale;
    if (deep) result = result * seismic_u32_to_f32(0x33800000u);
    if (top) result = result * 2.0f;
    if (underflow) result = 0.0f;
    if (overflow) result = seismic_u32_to_f32(0x7F800000u);
    return nan ? seismic_u32_to_f32(0x7FC00000u) : result;
}

static inline sv_f32 sv_exp2_f32_exact(sv_f32 a, uint32_t active) {
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = seismic_ref_exp2_f32(a[l]); }
    return out;
}

static inline sv_f32 sv_exp_f32(sv_f32 a, uint32_t active) {
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = expf(a[l]); }
    return out;
}

static inline sv_f32 sv_exp_f32_exact(sv_f32 a, uint32_t active) {
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = seismic_ref_exp_f32(a[l]); }
    return out;
}

static inline sv_f32 sv_log_f32(sv_f32 a, uint32_t active) {
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = logf(a[l]); }
    return out;
}

static inline sv_f32 sv_cos_f32(sv_f32 a, uint32_t active) {
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = cosf(a[l]); }
    return out;
}

static inline sv_f32 sv_sin_f32(sv_f32 a, uint32_t active) {
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = sinf(a[l]); }
    return out;
}

static inline sv_f32 sv_rsqrt_f32(sv_f32 a, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512 va; memcpy(&va, &a, 64);
    __mmask16 k = (__mmask16)active;
    __m512 r = _mm512_maskz_div_ps(k, _mm512_set1_ps(1.0f), _mm512_maskz_sqrt_ps(k, va));
    sv_f32 out; memcpy(&out, &r, 64); return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = 1.0f / sqrtf(a[l]); }
    return out;
#endif
}

static inline sv_f32 sv_sqrt_f32(sv_f32 a, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512 va; memcpy(&va, &a, 64);
    __m512 r = _mm512_maskz_sqrt_ps((__mmask16)active, va);
    sv_f32 out; memcpy(&out, &r, 64); return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = sqrtf(a[l]); }
    return out;
#endif
}

static inline sv_f32 sv_div_f32(sv_f32 a, sv_f32 b, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512 va, vb; memcpy(&va, &a, 64); memcpy(&vb, &b, 64);
    __m512 r = _mm512_maskz_div_ps((__mmask16)active, va, vb);
    sv_f32 out; memcpy(&out, &r, 64); return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) { if ((active >> l) & 1u) out[l] = a[l] / b[l]; }
    return out;
#endif
}

static inline uint32_t sv_cmp_u32(sv_u32 a, sv_u32 b, uint32_t op) {
#if defined(SEISMIC_AVX512)
    __m512i va, vb; memcpy(&va, &a, 64); memcpy(&vb, &b, 64);
    switch (op) {
        case 0u: return (uint32_t)_mm512_cmpeq_epu32_mask(va, vb);
        case 1u: return (uint32_t)_mm512_cmpneq_epu32_mask(va, vb);
        case 2u: return (uint32_t)_mm512_cmplt_epu32_mask(va, vb);
        case 3u: return (uint32_t)_mm512_cmple_epu32_mask(va, vb);
        case 4u: return (uint32_t)_mm512_cmpgt_epu32_mask(va, vb);
        default: return (uint32_t)_mm512_cmpge_epu32_mask(va, vb);
    }
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint32x4_t va, vb; memcpy(&va, &a, 16); memcpy(&vb, &b, 16);
    uint32x4_t m;
    switch (op) {
        case 0u: m = vceqq_u32(va, vb); break;
        case 1u: m = vmvnq_u32(vceqq_u32(va, vb)); break;
        case 2u: m = vcltq_u32(va, vb); break;
        case 3u: m = vcleq_u32(va, vb); break;
        case 4u: m = vcgtq_u32(va, vb); break;
        default: m = vcgeq_u32(va, vb); break;
    }
    const uint32_t bits[4] = {1u, 2u, 4u, 8u};
    return vaddvq_u32(vandq_u32(m, vld1q_u32(bits)));
#else
    uint32_t m = 0u;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        int c = (op == 0u) ? (a[l] == b[l]) : (op == 1u) ? (a[l] != b[l]) :
                (op == 2u) ? (a[l] < b[l])  : (op == 3u) ? (a[l] <= b[l]) :
                (op == 4u) ? (a[l] > b[l])  : (a[l] >= b[l]);
        if (c) m |= (1u << l);
    }
    return m;
#endif
}

static inline uint32_t sv_cmp_u64(sv_u64 a, sv_u64 b, uint32_t op) {
#if defined(SEISMIC_AVX512)
    __m512i a0, a1, b0, b1;
    memcpy(&a0, (const uint8_t*)&a, 64); memcpy(&a1, (const uint8_t*)&a + 64, 64);
    memcpy(&b0, (const uint8_t*)&b, 64); memcpy(&b1, (const uint8_t*)&b + 64, 64);
    uint32_t lo, hi;
    switch (op) {
        case 0u: lo = _mm512_cmpeq_epu64_mask(a0, b0); hi = _mm512_cmpeq_epu64_mask(a1, b1); break;
        case 1u: lo = _mm512_cmpneq_epu64_mask(a0, b0); hi = _mm512_cmpneq_epu64_mask(a1, b1); break;
        case 2u: lo = _mm512_cmplt_epu64_mask(a0, b0); hi = _mm512_cmplt_epu64_mask(a1, b1); break;
        case 3u: lo = _mm512_cmple_epu64_mask(a0, b0); hi = _mm512_cmple_epu64_mask(a1, b1); break;
        case 4u: lo = _mm512_cmpgt_epu64_mask(a0, b0); hi = _mm512_cmpgt_epu64_mask(a1, b1); break;
        default: lo = _mm512_cmpge_epu64_mask(a0, b0); hi = _mm512_cmpge_epu64_mask(a1, b1); break;
    }
    return (lo & 0xFFu) | ((hi & 0xFFu) << 8);
#else
    uint32_t m = 0u;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        int c = (op == 0u) ? (a[l] == b[l]) : (op == 1u) ? (a[l] != b[l]) :
                (op == 2u) ? (a[l] < b[l])  : (op == 3u) ? (a[l] <= b[l]) :
                (op == 4u) ? (a[l] > b[l])  : (a[l] >= b[l]);
        if (c) m |= (1u << l);
    }
    return m;
#endif
}

static inline sv_u32 sv_fma_f16x2(sv_u32 a, sv_u32 b, sv_u32 c) {
#if defined(SEISMIC_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && SEISMIC_LANES == 4u
    uint32x4_t ua, ub, uc;
    memcpy(&ua, &a, 16); memcpy(&ub, &b, 16); memcpy(&uc, &c, 16);
    float16x8_t va = vreinterpretq_f16_u32(ua);
    float16x8_t vb = vreinterpretq_f16_u32(ub);
    float16x8_t vc = vreinterpretq_f16_u32(uc);
    float32x4_t r_lo = vfmaq_f32(vcvt_f32_f16(vget_low_f16(vc)), vcvt_f32_f16(vget_low_f16(va)), vcvt_f32_f16(vget_low_f16(vb)));
    float32x4_t r_hi = vfmaq_f32(vcvt_f32_f16(vget_high_f16(vc)), vcvt_f32_f16(vget_high_f16(va)), vcvt_f32_f16(vget_high_f16(vb)));
    uint32x4_t vr = vreinterpretq_u32_f16(vcombine_f16(vcvt_f16_f32(r_lo), vcvt_f16_f32(r_hi)));
    sv_u32 out; memcpy(&out, &vr, 16); return out;
#else
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        uint32_t aw = a[l], bw = b[l], cw = c[l];
        float lo = fmaf(seismic_f16_to_f32((uint16_t)aw), seismic_f16_to_f32((uint16_t)bw), seismic_f16_to_f32((uint16_t)cw));
        float hi = fmaf(seismic_f16_to_f32((uint16_t)(aw >> 16)), seismic_f16_to_f32((uint16_t)(bw >> 16)), seismic_f16_to_f32((uint16_t)(cw >> 16)));
        out[l] = (uint32_t)seismic_f32_to_f16(lo) | (((uint32_t)seismic_f32_to_f16(hi)) << 16);
    }
    return out;
#endif
}

static inline sv_u32 sv_fma_bf16x2(sv_u32 a, sv_u32 b, sv_u32 c) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        uint32_t aw = a[l], bw = b[l], cw = c[l];
        float lo = fmaf(seismic_bf16_to_f32((uint16_t)aw), seismic_bf16_to_f32((uint16_t)bw), seismic_bf16_to_f32((uint16_t)cw));
        float hi = fmaf(seismic_bf16_to_f32((uint16_t)(aw >> 16)), seismic_bf16_to_f32((uint16_t)(bw >> 16)), seismic_bf16_to_f32((uint16_t)(cw >> 16)));
        out[l] = (uint32_t)seismic_f32_to_bf16(lo) | (((uint32_t)seismic_f32_to_bf16(hi)) << 16);
    }
    return out;
}

static inline sv_f32 sv_f16x2_sum_to_f32_uniform(uint32_t w) {
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint16_t pair[4] = {(uint16_t)w, (uint16_t)(w >> 16), 0u, 0u};
    float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(pair)));
    return sv_splat_f32(vgetq_lane_f32(f, 0) + vgetq_lane_f32(f, 1));
#else
    return sv_splat_f32(seismic_f16_to_f32_scalar((uint16_t)w) + seismic_f16_to_f32_scalar((uint16_t)(w >> 16)));
#endif
}

static inline sv_f32 sv_f16x2_sum_to_f32(sv_u32 src) {
#if defined(SEISMIC_AVX512)
    __m512i v; memcpy(&v, &src, 64);
    __m256i lo = _mm512_cvtepi32_epi16(v);
    __m256i hi = _mm512_cvtepi32_epi16(_mm512_srli_epi32(v, 16));
    __m512 r = _mm512_add_ps(_mm512_cvtph_ps(lo), _mm512_cvtph_ps(hi));
    sv_f32 out; memcpy(&out, &r, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint32x4_t v; memcpy(&v, &src, 16);
    uint16x4_t lo = vmovn_u32(v);
    uint16x4_t hi = vshrn_n_u32(v, 16);
    float32x4_t r = vaddq_f32(
        vcvt_f32_f16(vreinterpret_f16_u16(lo)),
        vcvt_f32_f16(vreinterpret_f16_u16(hi))
    );
    sv_f32 out; memcpy(&out, &r, 16); return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        uint32_t w = src[l];
        out[l] = seismic_f16_to_f32((uint16_t)w) + seismic_f16_to_f32((uint16_t)(w >> 16));
    }
    return out;
#endif
}

static inline int32_t sv_dp4a_s32_scalar(uint32_t aw, uint32_t bw, int32_t acc) {
    uint32_t sum = (uint32_t)acc;
    sum += (uint32_t)((int32_t)(int8_t)(aw & 0xFFu) * (int32_t)(int8_t)(bw & 0xFFu));
    sum += (uint32_t)((int32_t)(int8_t)((aw >> 8u) & 0xFFu) * (int32_t)(int8_t)((bw >> 8u) & 0xFFu));
    sum += (uint32_t)((int32_t)(int8_t)((aw >> 16u) & 0xFFu) * (int32_t)(int8_t)((bw >> 16u) & 0xFFu));
    sum += (uint32_t)((int32_t)(int8_t)((aw >> 24u) & 0xFFu) * (int32_t)(int8_t)((bw >> 24u) & 0xFFu));
    return (int32_t)sum;
}

static inline sv_s32 sv_dp4a_s32(sv_u32 a, sv_u32 b, sv_s32 acc) {
#if defined(SEISMIC_SDOT) && SEISMIC_LANES == 4u
    uint32x4_t ua, ub; int32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&ub, &b, 16); memcpy(&vc, &acc, 16);
    int32x4_t vr = vdotq_s32(vc, vreinterpretq_s8_u32(ua), vreinterpretq_s8_u32(ub));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint32x4_t ua, ub; int32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&ub, &b, 16); memcpy(&vc, &acc, 16);
    int8x16_t sa = vreinterpretq_s8_u32(ua);
    int8x16_t sb = vreinterpretq_s8_u32(ub);
    int16x8_t p_lo = vmull_s8(vget_low_s8(sa), vget_low_s8(sb));
    int16x8_t p_hi = vmull_high_s8(sa, sb);
    int32x4_t s_lo = vpaddlq_s16(p_lo);
    int32x4_t s_hi = vpaddlq_s16(p_hi);
    int32x4_t vr = vaddq_s32(vc, vpaddq_s32(s_lo, s_hi));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#elif defined(SEISMIC_AVX512) && SEISMIC_TARGET_X86_VNNI_INT8 && defined(__AVX10_2__)
    __m512i ua, ub, vc;
    memcpy(&ua, &a, 64); memcpy(&ub, &b, 64); memcpy(&vc, &acc, 64);
    __m512i vr = _mm512_dpbssd_epi32(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 64); return out;
#elif defined(SEISMIC_AVX512_VNNI)
    __m512i ua, ub, vc;
    memcpy(&ua, &a, 64); memcpy(&ub, &b, 64); memcpy(&vc, &acc, 64);
    __m512i a_u8 = _mm512_xor_si512(ua, _mm512_set1_epi32((int)0x80808080u));
    __m512i sum = _mm512_dpbusd_epi32(vc, a_u8, ub);
    __m512i b_sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi32(0x01010101), ub);
    __m512i vr = _mm512_sub_epi32(sum, _mm512_slli_epi32(b_sum, 7));
    sv_s32 out; memcpy(&out, &vr, 64); return out;
#elif defined(SEISMIC_AVX2) && SEISMIC_TARGET_X86_VNNI_INT8 && defined(__AVXVNNIINT8__)
    __m256i ua, ub, vc;
    memcpy(&ua, &a, 32); memcpy(&ub, &b, 32); memcpy(&vc, &acc, 32);
    __m256i vr = _mm256_dpbssd_epi32(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 32); return out;
#elif defined(SEISMIC_DPBUSD_256)
    __m256i ua, ub, vc;
    memcpy(&ua, &a, 32); memcpy(&ub, &b, 32); memcpy(&vc, &acc, 32);
    __m256i a_u8 = _mm256_xor_si256(ua, _mm256_set1_epi32((int)0x80808080u));
    __m256i sum = SEISMIC_DPBUSD_256(vc, a_u8, ub);
    __m256i b_sum = SEISMIC_DPBUSD_256(_mm256_setzero_si256(), _mm256_set1_epi32(0x01010101), ub);
    __m256i vr = _mm256_sub_epi32(sum, _mm256_slli_epi32(b_sum, 7));
    sv_s32 out; memcpy(&out, &vr, 32); return out;
#elif defined(SEISMIC_AVX2)
    __m256i ua, ub, vc;
    memcpy(&ua, &a, 32); memcpy(&ub, &b, 32); memcpy(&vc, &acc, 32);
    __m256i p_lo = _mm256_madd_epi16(
        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(ua)),
        _mm256_cvtepi8_epi16(_mm256_castsi256_si128(ub))
    );
    __m256i p_hi = _mm256_madd_epi16(
        _mm256_cvtepi8_epi16(_mm256_extracti128_si256(ua, 1)),
        _mm256_cvtepi8_epi16(_mm256_extracti128_si256(ub, 1))
    );
    __m256i dot = _mm256_permute4x64_epi64(_mm256_hadd_epi32(p_lo, p_hi), 0xD8);
    __m256i vr = _mm256_add_epi32(vc, dot);
    sv_s32 out; memcpy(&out, &vr, 32); return out;
#else
    sv_s32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        uint32_t aw = a[l], bw = b[l];
        int32_t sum = acc[l];
        for (uint32_t i = 0u; i < 4u; ++i) {
            int8_t av = (int8_t)((aw >> (8u * i)) & 0xFFu);
            int8_t bv = (int8_t)((bw >> (8u * i)) & 0xFFu);
            sum = (int32_t)((uint32_t)sum + (uint32_t)((int32_t)av * (int32_t)bv));
        }
        out[l] = sum;
    }
    return out;
#endif
}

static inline sv_s32 sv_dp4a_s32_ub(sv_u32 a, uint32_t b_scalar, sv_s32 acc) {
#if defined(SEISMIC_SDOT) && SEISMIC_LANES == 4u
    uint32x4_t ua; int32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&vc, &acc, 16);
    int32x4_t vr = vdotq_s32(vc, vreinterpretq_s8_u32(ua), vreinterpretq_s8_u32(vdupq_n_u32(b_scalar)));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#elif defined(SEISMIC_AVX512_VNNI)
    __m512i ua, vc;
    memcpy(&ua, &a, 64); memcpy(&vc, &acc, 64);
    __m512i ub = _mm512_set1_epi32((int)b_scalar);
    __m512i a_u8 = _mm512_xor_si512(ua, _mm512_set1_epi32((int)0x80808080u));
    __m512i sum = _mm512_dpbusd_epi32(vc, a_u8, ub);
    int32_t b_sum = (int32_t)(int8_t)(b_scalar & 0xFFu)
                  + (int32_t)(int8_t)((b_scalar >> 8u) & 0xFFu)
                  + (int32_t)(int8_t)((b_scalar >> 16u) & 0xFFu)
                  + (int32_t)(int8_t)((b_scalar >> 24u) & 0xFFu);
    __m512i vr = _mm512_sub_epi32(sum, _mm512_set1_epi32((int32_t)((uint32_t)b_sum << 7u)));
    sv_s32 out; memcpy(&out, &vr, 64); return out;
#else
    return sv_dp4a_s32(a, sv_splat_u32(b_scalar), acc);
#endif
}

static inline sv_s32 sv_dp4a_u7s8_s32(sv_u32 a, sv_u32 b, sv_s32 acc) {
#if defined(SEISMIC_SDOT) && SEISMIC_LANES == 4u
    uint32x4_t ua, ub; int32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&ub, &b, 16); memcpy(&vc, &acc, 16);
    int32x4_t vr = vdotq_s32(vc, vreinterpretq_s8_u32(ua), vreinterpretq_s8_u32(ub));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#elif defined(SEISMIC_AVX512_VNNI)
    __m512i ua, ub, vc;
    memcpy(&ua, &a, 64); memcpy(&ub, &b, 64); memcpy(&vc, &acc, 64);
    __m512i vr = _mm512_dpbusd_epi32(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 64); return out;
#elif defined(SEISMIC_DPBUSD_256)
    __m256i ua, ub, vc;
    memcpy(&ua, &a, 32); memcpy(&ub, &b, 32); memcpy(&vc, &acc, 32);
    __m256i vr = SEISMIC_DPBUSD_256(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 32); return out;
#elif defined(SEISMIC_AVX2)
    __m256i ua, ub, vc;
    memcpy(&ua, &a, 32); memcpy(&ub, &b, 32); memcpy(&vc, &acc, 32);
    __m256i p = _mm256_maddubs_epi16(ua, ub);
    __m256i d = _mm256_madd_epi16(p, _mm256_set1_epi16(1));
    __m256i vr = _mm256_add_epi32(vc, d);
    sv_s32 out; memcpy(&out, &vr, 32); return out;
#else
    return sv_dp4a_s32(a, b, acc);
#endif
}

static inline sv_s32 sv_dp4a_u7s8_s32_ub(sv_u32 a, uint32_t b_scalar, sv_s32 acc) {
#if defined(SEISMIC_SDOT) && SEISMIC_LANES == 4u
    uint32x4_t ua; int32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&vc, &acc, 16);
    int32x4_t vr = vdotq_s32(vc, vreinterpretq_s8_u32(ua), vreinterpretq_s8_u32(vdupq_n_u32(b_scalar)));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#elif defined(SEISMIC_AVX512_VNNI)
    __m512i ua, vc;
    memcpy(&ua, &a, 64); memcpy(&vc, &acc, 64);
    __m512i ub = _mm512_set1_epi32((int)b_scalar);
    __m512i vr = _mm512_dpbusd_epi32(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 64); return out;
#else
    return sv_dp4a_u7s8_s32(a, sv_splat_u32(b_scalar), acc);
#endif
}

static inline int32_t sv_dp4a_u8s8_s32_scalar(uint32_t aw, uint32_t bw, int32_t acc) {
    uint32_t sum = (uint32_t)acc;
    sum += (uint32_t)((int32_t)(uint8_t)(aw & 0xFFu) * (int32_t)(int8_t)(bw & 0xFFu));
    sum += (uint32_t)((int32_t)(uint8_t)((aw >> 8u) & 0xFFu) * (int32_t)(int8_t)((bw >> 8u) & 0xFFu));
    sum += (uint32_t)((int32_t)(uint8_t)((aw >> 16u) & 0xFFu) * (int32_t)(int8_t)((bw >> 16u) & 0xFFu));
    sum += (uint32_t)((int32_t)(uint8_t)((aw >> 24u) & 0xFFu) * (int32_t)(int8_t)((bw >> 24u) & 0xFFu));
    return (int32_t)sum;
}

static inline sv_s32 sv_dp4a_u8s8_s32(sv_u32 a, sv_u32 b, sv_s32 acc) {
#if defined(SEISMIC_AVX512_VNNI)
    __m512i ua, ub, vc;
    memcpy(&ua, &a, 64); memcpy(&ub, &b, 64); memcpy(&vc, &acc, 64);
    __m512i vr = _mm512_dpbusd_epi32(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 64); return out;
#elif defined(SEISMIC_DPBUSD_256)
    __m256i ua, ub, vc;
    memcpy(&ua, &a, 32); memcpy(&ub, &b, 32); memcpy(&vc, &acc, 32);
    __m256i vr = SEISMIC_DPBUSD_256(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 32); return out;
#elif defined(SEISMIC_AVX2)
    __m256i ua, ub, vc;
    memcpy(&ua, &a, 32); memcpy(&ub, &b, 32); memcpy(&vc, &acc, 32);
    __m256i ones16 = _mm256_set1_epi16(1);
    __m256i a_lo = _mm256_and_si256(ua, _mm256_set1_epi8(0x7F));
    __m256i a_hi = _mm256_and_si256(_mm256_srli_epi16(ua, 7), _mm256_set1_epi8(0x01));
    __m256i s_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(a_lo, ub), ones16);
    __m256i s_hi = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(a_hi, ub), ones16), 7);
    __m256i vr = _mm256_add_epi32(vc, _mm256_add_epi32(s_lo, s_hi));
    sv_s32 out; memcpy(&out, &vr, 32); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u && SEISMIC_TARGET_ARM_USDOT && defined(__ARM_FEATURE_MATMUL_INT8)
    uint32x4_t ua, ub; int32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&ub, &b, 16); memcpy(&vc, &acc, 16);
    int32x4_t vr = vusdotq_s32(vc, vreinterpretq_u8_u32(ua), vreinterpretq_s8_u32(ub));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    // Each u8*s8 product fits in s16, but even a pair needs s32.
    uint8x16_t ua; int8x16_t sb; int32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&sb, &b, 16); memcpy(&vc, &acc, 16);
    int16x8_t p_lo = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ua))),
                               vmovl_s8(vget_low_s8(sb)));
    int16x8_t p_hi = vmulq_s16(vreinterpretq_s16_u16(vmovl_high_u8(ua)), vmovl_high_s8(sb));
    int32x4_t vr = vaddq_s32(vc, vpaddq_s32(vpaddlq_s16(p_lo), vpaddlq_s16(p_hi)));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#else
    sv_s32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        out[l] = sv_dp4a_u8s8_s32_scalar(a[l], b[l], acc[l]);
    }
    return out;
#endif
}

// Pairwise sums can fit in i16 even when bytes in A exceed 127.
// The unsigned operand must survive compilation without AVX2 as well.
static inline sv_s32 sv_dp4a_pairwise_s32(sv_u32 a, sv_u32 b, sv_s32 acc) {
#if defined(SEISMIC_AVX2)
    return sv_dp4a_u7s8_s32(a, b, acc);
#else
    return sv_dp4a_u8s8_s32(a, b, acc);
#endif
}

static inline sv_s32 sv_dp4a_u8s8_s32_ub(sv_u32 a, uint32_t b_scalar, sv_s32 acc) {
#if defined(SEISMIC_AVX512_VNNI)
    __m512i ua, vc;
    memcpy(&ua, &a, 64); memcpy(&vc, &acc, 64);
    __m512i ub = _mm512_set1_epi32((int)b_scalar);
    __m512i vr = _mm512_dpbusd_epi32(vc, ua, ub);
    sv_s32 out; memcpy(&out, &vr, 64); return out;
#else
    return sv_dp4a_u8s8_s32(a, sv_splat_u32(b_scalar), acc);
#endif
}

static inline int32_t sv_dp4a_u8u8_s32_scalar(uint32_t aw, uint32_t bw, int32_t acc) {
    uint32_t sum = (uint32_t)acc;
    sum += (uint32_t)((uint32_t)(uint8_t)(aw & 0xFFu) * (uint32_t)(uint8_t)(bw & 0xFFu));
    sum += (uint32_t)((uint32_t)(uint8_t)((aw >> 8u) & 0xFFu) * (uint32_t)(uint8_t)((bw >> 8u) & 0xFFu));
    sum += (uint32_t)((uint32_t)(uint8_t)((aw >> 16u) & 0xFFu) * (uint32_t)(uint8_t)((bw >> 16u) & 0xFFu));
    sum += (uint32_t)((uint32_t)(uint8_t)((aw >> 24u) & 0xFFu) * (uint32_t)(uint8_t)((bw >> 24u) & 0xFFu));
    return (int32_t)sum;
}

static inline sv_s32 sv_dp4a_u8u8_s32(sv_u32 a, sv_u32 b, sv_s32 acc) {
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u && SEISMIC_TARGET_ARM_UDOT && defined(__ARM_FEATURE_DOTPROD)
    uint32x4_t ua, ub, vc;
    memcpy(&ua, &a, 16); memcpy(&ub, &b, 16); memcpy(&vc, &acc, 16);
    uint32x4_t vr = vdotq_u32(vc, vreinterpretq_u8_u32(ua), vreinterpretq_u8_u32(ub));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    uint8x16_t ua, ub; uint32x4_t vc;
    memcpy(&ua, &a, 16); memcpy(&ub, &b, 16); memcpy(&vc, &acc, 16);
    uint16x8_t p_lo = vmull_u8(vget_low_u8(ua), vget_low_u8(ub));
    uint16x8_t p_hi = vmull_high_u8(ua, ub);
    uint32x4_t vr = vaddq_u32(vc, vpaddq_u32(vpaddlq_u16(p_lo), vpaddlq_u16(p_hi)));
    sv_s32 out; memcpy(&out, &vr, 16); return out;
#else
    sv_s32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        out[l] = sv_dp4a_u8u8_s32_scalar(a[l], b[l], acc[l]);
    }
    return out;
#endif
}

// F32-grid CPU Q8: a whole 32-element packet shares a scale. Copy only
// the live prefix, including for the integer maximum that detects NaNs.
static inline float sv_cpu_q8(uint64_t addr, uint32_t valid, uint32_t *out) {
    float x[32] = {0};
    memcpy(x, (const void*)(uintptr_t)addr, valid * sizeof(float));
    uint32_t peak = 0;
    for (unsigned i=0; i<32; ++i) {
        uint32_t bits = seismic_f32_to_u32(x[i]) & 0x7fffffffu;
        peak = bits > peak ? bits : peak;
    }
    if (peak == 0 || peak >= 0x7f800000u) {
        memset(out, 0, 32);
        return peak ? seismic_u32_to_f32(0x7fc00000u) : 0.0f;
    }
    float a = seismic_u32_to_f32(peak);
    float d = a / 127.0f;
    if (seismic_f32_to_u32(d) < 0x00800000u && (double)d * 127.0 < (double)a)
        d = seismic_u32_to_f32(seismic_f32_to_u32(d) + 1);
    // Within [-127.5,127.5] a quotient of two binary32 numbers is
    // either exactly a half tie or separated by more than a binary64 ulp.
    // Add a signed half then truncate. This also preserves negative ties.
#if defined(SEISMIC_AVX512)
    for (unsigned i=0; i<32; i+=8) {
        __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(x+i));
        __m512d ratio = _mm512_div_pd(v, _mm512_set1_pd((double)d));
        __mmask8 negative = _mm512_cmp_pd_mask(v, _mm512_setzero_pd(), _CMP_LT_OQ);
        __m512d half = _mm512_mask_blend_pd(negative, _mm512_set1_pd(0.5), _mm512_set1_pd(-0.5));
        __m256i q = _mm512_cvttpd_epi32(_mm512_add_pd(ratio, half));
        int32_t lanes[8];
        _mm256_storeu_si256((__m256i*)lanes, q);
        for (unsigned j=0; j<8; ++j) ((uint8_t*)out)[i+j] = (uint8_t)lanes[j];
    }
#else
    for (unsigned i=0; i<32; ++i) {
        double ratio = (double)x[i] / (double)d;
        ((uint8_t*)out)[i] = (uint8_t)(int32_t)(ratio + (x[i] < 0.0f ? -0.5 : 0.5));
    }
#endif
    return d;
}

static inline void sv_quantize_subblock_i8(
    uint64_t addr,
    uint32_t dtype_code,
    uint32_t group_elems,
    int needs_sum,
    uint32_t* __restrict__ out_q4,
    float* __restrict__ out_scale,
    float* __restrict__ out_sum
) {
    const uint8_t* p = (const uint8_t*)(uintptr_t)addr;
#if defined(SEISMIC_AVX512)
    if (group_elems == 32u) {
        __m512 v0, v1;
        if (dtype_code == 2u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i*)p);
            __m256i h1 = _mm256_loadu_si256((const __m256i*)(p + 32));
            v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0), 16));
            v1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h1), 16));
        } else if (dtype_code == 1u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i*)p);
            __m256i h1 = _mm256_loadu_si256((const __m256i*)(p + 32));
            v0 = _mm512_cvtph_ps(h0);
            v1 = _mm512_cvtph_ps(h1);
        } else {
            v0 = _mm512_loadu_ps((const float*)p);
            v1 = _mm512_loadu_ps((const float*)(p + 64));
        }
        __mmask16 ord0 = _mm512_cmp_ps_mask(v0, v0, _CMP_ORD_Q);
        __mmask16 ord1 = _mm512_cmp_ps_mask(v1, v1, _CMP_ORD_Q);
        v0 = _mm512_maskz_mov_ps(ord0, v0);
        v1 = _mm512_maskz_mov_ps(ord1, v1);
        __m512i absm = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), absm));
        __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), absm));
        float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
        float sc = amax * (1.0f / 127.0f);
        __m512i q0, q1;
        if (amax >= 1e-30f) {
            __m512 vinv = _mm512_set1_ps(127.0f / amax);
            __m512 s0 = _mm512_mul_ps(v0, vinv);
            __m512 s1 = _mm512_mul_ps(v1, vinv);
            s0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s0, s0, _CMP_ORD_Q), s0);
            s1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s1, s1, _CMP_ORD_Q), s1);
            q0 = _mm512_cvtps_epi32(s0);
            q1 = _mm512_cvtps_epi32(s1);
        } else if (amax > 0.0f) {
            __m512 vpre = _mm512_set1_ps(18446744073709551616.0f);
            __m512 vinv = _mm512_set1_ps(127.0f / (amax * 18446744073709551616.0f));
            __m512 s0 = _mm512_mul_ps(_mm512_mul_ps(v0, vpre), vinv);
            __m512 s1 = _mm512_mul_ps(_mm512_mul_ps(v1, vpre), vinv);
            s0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s0, s0, _CMP_ORD_Q), s0);
            s1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s1, s1, _CMP_ORD_Q), s1);
            q0 = _mm512_cvtps_epi32(s0);
            q1 = _mm512_cvtps_epi32(s1);
        } else {
            q0 = _mm512_setzero_si512();
            q1 = _mm512_setzero_si512();
        }
        __m512i qlo = _mm512_set1_epi32(-127);
        __m512i qhi = _mm512_set1_epi32(127);
        q0 = _mm512_min_epi32(_mm512_max_epi32(q0, qlo), qhi);
        q1 = _mm512_min_epi32(_mm512_max_epi32(q1, qlo), qhi);
        __m128i p0 = _mm512_cvtepi32_epi8(q0);
        __m128i p1 = _mm512_cvtepi32_epi8(q1);
        out_q4[0] = (uint32_t)_mm_cvtsi128_si32(p0);
        out_q4[1] = (uint32_t)_mm_extract_epi32(p0, 1);
        out_q4[2] = (uint32_t)_mm_extract_epi32(p0, 2);
        out_q4[3] = (uint32_t)_mm_extract_epi32(p0, 3);
        out_q4[4] = (uint32_t)_mm_cvtsi128_si32(p1);
        out_q4[5] = (uint32_t)_mm_extract_epi32(p1, 1);
        out_q4[6] = (uint32_t)_mm_extract_epi32(p1, 2);
        out_q4[7] = (uint32_t)_mm_extract_epi32(p1, 3);
        *out_scale = sc;
        if (needs_sum) {
            int32_t qsum = _mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1));
            *out_sum = sc * (float)qsum;
        }
        return;
    } else if (group_elems == 16u) {
        __m512 v0;
        if (dtype_code == 2u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i*)p);
            v0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0), 16));
        } else if (dtype_code == 1u) {
            __m256i h0 = _mm256_loadu_si256((const __m256i*)p);
            v0 = _mm512_cvtph_ps(h0);
        } else {
            v0 = _mm512_loadu_ps((const float*)p);
        }
        __mmask16 ord0 = _mm512_cmp_ps_mask(v0, v0, _CMP_ORD_Q);
        v0 = _mm512_maskz_mov_ps(ord0, v0);
        __m512i absm = _mm512_set1_epi32(0x7FFFFFFF);
        __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), absm));
        float amax = _mm512_reduce_max_ps(a0);
        float sc = amax * (1.0f / 127.0f);
        __m512i q0;
        if (amax >= 1e-30f) {
            __m512 s0 = _mm512_mul_ps(v0, _mm512_set1_ps(127.0f / amax));
            s0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s0, s0, _CMP_ORD_Q), s0);
            q0 = _mm512_cvtps_epi32(s0);
        } else if (amax > 0.0f) {
            __m512 vpre = _mm512_set1_ps(18446744073709551616.0f);
            __m512 vinv = _mm512_set1_ps(127.0f / (amax * 18446744073709551616.0f));
            __m512 s0 = _mm512_mul_ps(_mm512_mul_ps(v0, vpre), vinv);
            s0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s0, s0, _CMP_ORD_Q), s0);
            q0 = _mm512_cvtps_epi32(s0);
        } else {
            q0 = _mm512_setzero_si512();
        }
        q0 = _mm512_min_epi32(_mm512_max_epi32(q0, _mm512_set1_epi32(-127)), _mm512_set1_epi32(127));
        __m128i p0 = _mm512_cvtepi32_epi8(q0);
        out_q4[0] = (uint32_t)_mm_cvtsi128_si32(p0);
        out_q4[1] = (uint32_t)_mm_extract_epi32(p0, 1);
        out_q4[2] = (uint32_t)_mm_extract_epi32(p0, 2);
        out_q4[3] = (uint32_t)_mm_extract_epi32(p0, 3);
        *out_scale = sc;
        if (needs_sum) {
            int32_t qsum = _mm512_reduce_add_epi32(q0);
            *out_sum = sc * (float)qsum;
        }
        return;
    }
#endif
    float vals[64];
    float amax = 0.0f;
    for (uint32_t i = 0u; i < group_elems; ++i) {
        float v;
        if (dtype_code == 2u) {
            uint16_t h; memcpy(&h, p + (size_t)i * 2u, 2);
            v = seismic_u32_to_f32((uint32_t)h << 16);
        } else if (dtype_code == 1u) {
            uint16_t h; memcpy(&h, p + (size_t)i * 2u, 2);
            v = seismic_f16_to_f32(h);
        } else {
            memcpy(&v, p + (size_t)i * 4u, 4);
        }
        if (!(v == v)) v = 0.0f;
        float av = (v < 0.0f) ? -v : v;
        if (av > amax) amax = av;
        vals[i] = v;
    }
    float pre = (amax > 0.0f && amax < 1e-30f) ? 18446744073709551616.0f : 1.0f;
    float inv = (amax > 0.0f) ? (127.0f / (amax * pre)) : 0.0f;
    float sc = amax * (1.0f / 127.0f);
    int32_t qsum = 0;
    uint32_t nq = group_elems / 4u;
    for (uint32_t q = 0u; q < nq; ++q) {
        uint32_t w = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            float s = (vals[q * 4u + b] * pre) * inv;
            int32_t qi = (s == s) ? (int32_t)rintf(s) : 0;
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            qsum += qi;
            w |= ((uint32_t)(uint8_t)(int8_t)qi) << (b * 8u);
        }
        out_q4[q] = w;
    }
    *out_scale = sc;
    if (needs_sum) {
        *out_sum = sc * (float)qsum;
    }
}

static inline void sv_dp4a_s32_acc(int32_t* dst, sv_u32 a, sv_u32 b, uint32_t active) {
    sv_s32 acc = {0};
    memcpy(&acc, dst, sizeof(acc));
    sv_s32 next = sv_blend_s32(acc, sv_dp4a_s32(a, b, acc), active);
    memcpy(dst, &next, sizeof(next));
}

static inline void sv_mma_f16x2_acc(float* dst, sv_u32 a, sv_u32 b, uint32_t active) {
    sv_f32 acc = {0};
    memcpy(&acc, dst, sizeof(acc));
    sv_u16 a_lo = {0}, a_hi = {0}, b_lo = {0}, b_hi = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        a_lo[l] = (uint16_t)a[l];
        a_hi[l] = (uint16_t)(a[l] >> 16u);
        b_lo[l] = (uint16_t)b[l];
        b_hi[l] = (uint16_t)(b[l] >> 16u);
    }
    sv_f32 prod = sv_fma_f32(
        sv_cvt_f16_to_f32(a_hi),
        sv_cvt_f16_to_f32(b_hi),
        sv_fma_f32(sv_cvt_f16_to_f32(a_lo), sv_cvt_f16_to_f32(b_lo), acc)
    );
    sv_f32 next = sv_blend_f32(acc, prod, active);
    memcpy(dst, &next, sizeof(next));
}

static inline void sv_mma_bf16x2_acc(float* dst, sv_u32 a, sv_u32 b, uint32_t active) {
    sv_f32 acc = {0};
    memcpy(&acc, dst, sizeof(acc));
#if defined(SEISMIC_AVX512_BF16)
    __m512 vc; __m512bh va, vb;
    memcpy(&vc, &acc, 64); memcpy(&va, &a, 64); memcpy(&vb, &b, 64);
    __m512 vr = _mm512_dpbf16_ps(vc, va, vb);
    sv_f32 prod; memcpy(&prod, &vr, 64);
#else
    sv_u16 a_lo = {0}, a_hi = {0}, b_lo = {0}, b_hi = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        a_lo[l] = (uint16_t)a[l];
        a_hi[l] = (uint16_t)(a[l] >> 16u);
        b_lo[l] = (uint16_t)b[l];
        b_hi[l] = (uint16_t)(b[l] >> 16u);
    }
    sv_f32 prod = sv_fma_f32(
        sv_cvt_bf16_to_f32(a_hi),
        sv_cvt_bf16_to_f32(b_hi),
        sv_fma_f32(sv_cvt_bf16_to_f32(a_lo), sv_cvt_bf16_to_f32(b_lo), acc)
    );
#endif
    sv_f32 next = sv_blend_f32(acc, prod, active);
    memcpy(dst, &next, sizeof(next));
}

static inline void sv_mma_f32_acc(float* dst, sv_u32 a, sv_u32 b, uint32_t active) {
    sv_f32 acc = {0}, fa = {0}, fb = {0};
    memcpy(&acc, dst, sizeof(acc));
    memcpy(&fa, &a, sizeof(fa));
    memcpy(&fb, &b, sizeof(fb));
    sv_f32 next = sv_blend_f32(acc, sv_fma_f32(fa, fb, acc), active);
    memcpy(dst, &next, sizeof(next));
}

static inline sv_f32 sv_shfl_bfly_f32(sv_f32 val, uint32_t offset) {
#if defined(SEISMIC_AVX512)
    __m512 v; memcpy(&v, &val, 64);
    __m512 r;
    if (offset == 1u) {
        r = _mm512_permute_ps(v, 0xB1);
        sv_f32 out; memcpy(&out, &r, 64); return out;
    } else if (offset == 2u) {
        r = _mm512_permute_ps(v, 0x4E);
        sv_f32 out; memcpy(&out, &r, 64); return out;
    } else if (offset == 4u) {
        r = _mm512_shuffle_f32x4(v, v, 0xB1);
        sv_f32 out; memcpy(&out, &r, 64); return out;
    } else if (offset == 8u) {
        r = _mm512_shuffle_f32x4(v, v, 0x4E);
        sv_f32 out; memcpy(&out, &r, 64); return out;
    }
#elif defined(SEISMIC_AVX2)
    __m256 v; memcpy(&v, &val, 32);
    __m256 r;
    if (offset == 1u) {
        r = _mm256_permute_ps(v, 0xB1);
        sv_f32 out; memcpy(&out, &r, 32); return out;
    } else if (offset == 2u) {
        r = _mm256_permute_ps(v, 0x4E);
        sv_f32 out; memcpy(&out, &r, 32); return out;
    } else if (offset == 4u) {
        r = _mm256_permute2f128_ps(v, v, 0x01);
        sv_f32 out; memcpy(&out, &r, 32); return out;
    }
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    float32x4_t v; memcpy(&v, &val, 16);
    if (offset == 1u) {
        float32x4_t r = vrev64q_f32(v);
        sv_f32 out; memcpy(&out, &r, 16); return out;
    } else if (offset == 2u) {
        float32x4_t r = vextq_f32(v, v, 2);
        sv_f32 out; memcpy(&out, &r, 16); return out;
    }
#endif
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = val[(l ^ offset) % SEISMIC_LANES];
    return out;
}

static inline sv_f32 sv_shfl_idx_f32(sv_f32 val, sv_u32 src_lane) {
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = val[src_lane[l] % SEISMIC_LANES];
    return out;
}

static inline sv_u32x4 sv_ld_global_v4_u32_uniform(uint64_t base, uint32_t off, uint32_t active) {
    sv_u32x4 out = {{0}, {0}, {0}, {0}};
    if (active != 0u) {
        const uint8_t* p = (const uint8_t*)(uintptr_t)(base + (uint64_t)off);
        uint32_t tmp[4]; memcpy(tmp, p, 16);
        out.v0 = sv_splat_u32(tmp[0]);
        out.v1 = sv_splat_u32(tmp[1]);
        out.v2 = sv_splat_u32(tmp[2]);
        out.v3 = sv_splat_u32(tmp[3]);
    }
    return out;
}

static inline sv_u32 sv_ld_global_u8_uniform(uint64_t base, uint32_t off, uint32_t active) {
    if (active != 0u) {
        const uint8_t* p = (const uint8_t*)(uintptr_t)(base + (uint64_t)off);
        return sv_splat_u32((uint32_t)(*p));
    }
    sv_u32 z = {0}; return z;
}

static inline sv_u16 sv_ld_global_u16_uniform(uint64_t base, uint32_t off, uint32_t active) {
    sv_u16 out = {0};
    if (active != 0u) {
        const uint8_t* p = (const uint8_t*)(uintptr_t)(base + (uint64_t)off);
        uint16_t v; memcpy(&v, p, 2);
        for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = v;
    }
    return out;
}

static inline sv_u32 sv_ld_global_u32_uniform(uint64_t base, uint32_t off, uint32_t active) {
    if (active != 0u) {
        const uint8_t* p = (const uint8_t*)(uintptr_t)(base + (uint64_t)off);
        uint32_t v; memcpy(&v, p, 4);
        return sv_splat_u32(v);
    }
    sv_u32 z = {0}; return z;
}

static inline sv_f32 sv_ld_global_f32_uniform(uint64_t base, uint32_t off, uint32_t active) {
    if (active != 0u) {
        const uint8_t* p = (const uint8_t*)(uintptr_t)(base + (uint64_t)off);
        float v; memcpy(&v, p, 4);
        return sv_splat_f32(v);
    }
    sv_f32 z = {0}; return z;
}

static inline sv_u32x4 sv_ld_global_v4_u32(sv_u64 base, sv_u32 off, uint32_t active, int streaming) {
    sv_u32x4 out = {{0}, {0}, {0}, {0}};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            const uint8_t* p = (const uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            if (streaming) __builtin_prefetch(p + 64, 0, 0);
            uint32_t tmp[4]; memcpy(tmp, p, 16);
            out.v0[l] = tmp[0]; out.v1[l] = tmp[1]; out.v2[l] = tmp[2]; out.v3[l] = tmp[3];
        }
    }
    return out;
}

static inline sv_u32 sv_ld_global_u8(sv_u64 base, sv_u32 off, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
    if (__builtin_expect(active == 0xFFFFu, 1)) {
        __m512i b0, b1, vo;
        memcpy(&b0, (const uint8_t*)&base, 64);
        memcpy(&b1, (const uint8_t*)&base + 64, 64);
        memcpy(&vo, (const uint8_t*)&off, 64);
        uint64_t base0 = base[0], base8 = base[8];
        if (__builtin_expect(
            _mm512_cmpeq_epi64_mask(b0, _mm512_set1_epi64((long long)base0)) == 0xFFu
            && _mm512_cmpeq_epi64_mask(b1, _mm512_set1_epi64((long long)base8)) == 0xFFu, 1)) {
            uint32_t o0 = off[0], o8 = off[8];
            __m512i vbase = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32((int)o0)),
                _mm256_set1_epi32((int)o8), 1);
            __m512i vdelta = _mm512_sub_epi32(vo, vbase);
            const __m512i pat1 = _mm512_setr_epi32(0,1,2,3,4,5,6,7, 0,1,2,3,4,5,6,7);
            if (__builtin_expect(_mm512_cmpeq_epi32_mask(vdelta, pat1) == 0xFFFFu, 1)) {
                uint64_t v0, v1;
                memcpy(&v0, (const uint8_t*)(uintptr_t)(base0 + (uint64_t)o0), 8);
                memcpy(&v1, (const uint8_t*)(uintptr_t)(base8 + (uint64_t)o8), 8);
                __m128i packed = _mm_set_epi64x((long long)v1, (long long)v0);
                __m512i wide = _mm512_cvtepu8_epi32(packed);
                sv_u32 out; memcpy(&out, &wide, 64); return out;
            }
            const __m512i pat12 = _mm512_setr_epi32(0,1,3,4,6,7,9,10, 0,1,3,4,6,7,9,10);
            if (__builtin_expect(_mm512_cmpeq_epi32_mask(vdelta, pat12) == 0xFFFFu, 1)) {
                const uint8_t* p0 = (const uint8_t*)(uintptr_t)(base0 + (uint64_t)o0);
                const uint8_t* p1 = (const uint8_t*)(uintptr_t)(base8 + (uint64_t)o8);
                uint64_t a0, a1; uint32_t t0, t1;
                memcpy(&a0, p0, 8); memcpy(&t0, p0 + 7, 4);
                memcpy(&a1, p1, 8); memcpy(&t1, p1 + 7, 4);
                __m128i c0 = _mm_set_epi32(0, (int)t0, (int)(a0 >> 32), (int)a0);
                __m128i c1 = _mm_set_epi32(0, (int)t1, (int)(a1 >> 32), (int)a1);
                const __m128i shuf = _mm_setr_epi8(0, 1, 3, 4, 6, 7, 10, 11, -1, -1, -1, -1, -1, -1, -1, -1);
                __m128i s0 = _mm_shuffle_epi8(c0, shuf);
                __m128i s1 = _mm_shuffle_epi8(c1, shuf);
                __m128i packed = _mm_unpacklo_epi64(s0, s1);
                __m512i wide = _mm512_cvtepu8_epi32(packed);
                sv_u32 out; memcpy(&out, &wide, 64); return out;
            }
        }
    }
#endif
    sv_u32 out = {0};
    if (__builtin_expect(active == ((1u << SEISMIC_LANES) - 1u), 1)) {
        for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
            const uint8_t* p = (const uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            out[l] = (uint32_t)(*p);
        }
        return out;
    }
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            const uint8_t* p = (const uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            out[l] = (uint32_t)(*p);
        }
    }
    return out;
}

static inline sv_u16 sv_ld_global_u16(sv_u64 base, sv_u32 off, uint32_t active) {
#if defined(SEISMIC_AVX512)
    sv_u64 addr = base + sv_cvt_u32_to_u64(off);
    __m512i a0, a1;
    memcpy(&a0, (const uint8_t*)&addr, 64);
    memcpy(&a1, (const uint8_t*)&addr + 64, 64);
    const __m512i ramp2 = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
    uint64_t addr0 = addr[0], addr8 = addr[8];
    sv_u16 out = {0};
    if (__builtin_expect((active & 0xFFu) == 0xFFu
        && _mm512_cmpeq_epi64_mask(a0, _mm512_add_epi64(_mm512_set1_epi64((long long)addr0), ramp2)) == 0xFFu, 1)) {
        memcpy((uint8_t*)&out, (const void*)(uintptr_t)addr0, 16);
    } else {
        for (uint32_t l = 0u; l < 8u; ++l) {
            if ((active >> l) & 1u) { uint16_t v; memcpy(&v, (const uint8_t*)(uintptr_t)addr[l], 2); out[l] = v; }
        }
    }
    if (__builtin_expect(((active >> 8) & 0xFFu) == 0xFFu
        && _mm512_cmpeq_epi64_mask(a1, _mm512_add_epi64(_mm512_set1_epi64((long long)addr8), ramp2)) == 0xFFu, 1)) {
        memcpy((uint8_t*)&out + 16, (const void*)(uintptr_t)addr8, 16);
    } else {
        for (uint32_t l = 8u; l < 16u; ++l) {
            if ((active >> l) & 1u) { uint16_t v; memcpy(&v, (const uint8_t*)(uintptr_t)addr[l], 2); out[l] = v; }
        }
    }
    return out;
#else
    sv_u16 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            const uint8_t* p = (const uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            uint16_t v; memcpy(&v, p, 2); out[l] = v;
        }
    }
    return out;
#endif
}

static inline sv_u32 sv_ld_global_u32(sv_u64 base, sv_u32 off, uint32_t active, int streaming) {
#if defined(SEISMIC_AVX512)
    (void)streaming;
    sv_u64 addr = base + sv_cvt_u32_to_u64(off);
    __m512i a0, a1;
    memcpy(&a0, (const uint8_t*)&addr, 64);
    memcpy(&a1, (const uint8_t*)&addr + 64, 64);
    __m256i lo = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), (__mmask8)(active & 0xFFu), a0, (const void*)0, 1);
    __m256i hi = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), (__mmask8)((active >> 8) & 0xFFu), a1, (const void*)0, 1);
    __m512i full = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    sv_u32 out; memcpy(&out, &full, 64); return out;
#else
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            const uint8_t* p = (const uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            if (streaming) __builtin_prefetch(p + 64, 0, 0);
            uint32_t v; memcpy(&v, p, 4); out[l] = v;
        }
    }
    return out;
#endif
}

static inline sv_u32 sv_ld_global_u8_contig(uint64_t addr, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__)
    if (__builtin_expect(active == 0xFFFFu, 1)) {
        __m128i packed = _mm_loadu_si128((const __m128i*)(uintptr_t)addr);
        __m512i wide = _mm512_cvtepu8_epi32(packed);
        sv_u32 out; memcpy(&out, &wide, 64); return out;
    }
#endif
    sv_u32 out = {0};
    const uint8_t* p = (const uint8_t*)(uintptr_t)addr;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) out[l] = (uint32_t)p[l];
    }
    return out;
}

static inline sv_u32 sv_ld_global_u8_contig8x2(uint64_t addr0, uint64_t addr8, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m128i lo = _mm_maskz_loadu_epi8((__mmask16)(active & 0xFFu), (const void*)(uintptr_t)addr0);
    __m128i hi = _mm_maskz_loadu_epi8((__mmask16)((active >> 8) & 0xFFu), (const void*)(uintptr_t)addr8);
    __m128i packed = _mm_unpacklo_epi64(lo, hi);
    __m512i wide = _mm512_cvtepu8_epi32(packed);
    sv_u32 out; memcpy(&out, &wide, 64); return out;
#else
    sv_u32 out = {0};
    const uint8_t* p0 = (const uint8_t*)(uintptr_t)addr0;
    const uint8_t* p8 = (const uint8_t*)(uintptr_t)addr8;
    for (uint32_t l = 0u; l < 8u && l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) out[l] = (uint32_t)p0[l];
    }
    for (uint32_t l = 8u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) out[l] = (uint32_t)p8[l - 8u];
    }
    return out;
#endif
}

static inline sv_u32 sv_ld_global_u8_stride3div2_8x2(uint64_t addr0, uint64_t addr8, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
    uint32_t a0 = active & 0xFFu;
    uint32_t a1 = (active >> 8) & 0xFFu;
    uint16_t m0 = (uint16_t)((a0 & 0x03u) | ((a0 & 0x0Cu) << 1) | ((a0 & 0x30u) << 2) | ((a0 & 0xC0u) << 3));
    uint16_t m1 = (uint16_t)((a1 & 0x03u) | ((a1 & 0x0Cu) << 1) | ((a1 & 0x30u) << 2) | ((a1 & 0xC0u) << 3));
    __m128i c0 = _mm_maskz_loadu_epi8((__mmask16)m0, (const void*)(uintptr_t)addr0);
    __m128i c1 = _mm_maskz_loadu_epi8((__mmask16)m1, (const void*)(uintptr_t)addr8);
    const __m128i shuf = _mm_setr_epi8(0, 1, 3, 4, 6, 7, 9, 10, -1, -1, -1, -1, -1, -1, -1, -1);
    __m128i s0 = _mm_shuffle_epi8(c0, shuf);
    __m128i s1 = _mm_shuffle_epi8(c1, shuf);
    __m128i packed = _mm_unpacklo_epi64(s0, s1);
    __m512i wide = _mm512_cvtepu8_epi32(packed);
    sv_u32 out; memcpy(&out, &wide, 64); return out;
#else
    sv_u32 out = {0};
    const uint8_t* p0 = (const uint8_t*)(uintptr_t)addr0;
    const uint8_t* p8 = (const uint8_t*)(uintptr_t)addr8;
    for (uint32_t l = 0u; l < 8u && l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) out[l] = (uint32_t)p0[(l * 3u) >> 1];
    }
    for (uint32_t l = 8u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) out[l] = (uint32_t)p8[((l - 8u) * 3u) >> 1];
    }
    return out;
#endif
}

static inline sv_u32 sv_ld_global_u16_zext(sv_u64 base, sv_u32 off, uint32_t active) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            uint16_t v;
            memcpy(&v, (const void*)(uintptr_t)(base[l] + (uint64_t)off[l]), 2);
            out[l] = (uint32_t)v;
        }
    }
    return out;
}

static inline sv_u32 sv_ld_global_u16_stride3div2_8x2(uint64_t addr0, uint64_t addr8, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m128i c0, c1;
    if (__builtin_expect(active == 0xFFFFu, 1)) {
        c0 = _mm_maskz_loadu_epi8((__mmask16)0x0FFFu, (const void*)(uintptr_t)addr0);
        c1 = _mm_maskz_loadu_epi8((__mmask16)0x0FFFu, (const void*)(uintptr_t)addr8);
    } else {
        uint32_t a0 = active & 0xFFu;
        uint32_t a1 = (active >> 8) & 0xFFu;
        uint16_t m0 = 0u, m1 = 0u;
        for (uint32_t l = 0u; l < 8u; ++l) {
            uint32_t sh = (l * 3u) >> 1;
            if ((a0 >> l) & 1u) m0 |= (uint16_t)(3u << sh);
            if ((a1 >> l) & 1u) m1 |= (uint16_t)(3u << sh);
        }
        c0 = _mm_maskz_loadu_epi8((__mmask16)m0, (const void*)(uintptr_t)addr0);
        c1 = _mm_maskz_loadu_epi8((__mmask16)m1, (const void*)(uintptr_t)addr8);
    }
    const __m128i shuf = _mm_setr_epi8(0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
    __m128i s0 = _mm_shuffle_epi8(c0, shuf);
    __m128i s1 = _mm_shuffle_epi8(c1, shuf);
    __m256i full = _mm256_inserti128_si256(_mm256_castsi128_si256(s0), s1, 1);
    __m512i wide = _mm512_cvtepu16_epi32(full);
    if (__builtin_expect(active != 0xFFFFu, 0)) {
        wide = _mm512_maskz_mov_epi32((__mmask16)active, wide);
    }
    sv_u32 out; memcpy(&out, &wide, 64); return out;
#else
    sv_u32 out = {0};
    const uint8_t* p0 = (const uint8_t*)(uintptr_t)addr0;
    const uint8_t* p8 = (const uint8_t*)(uintptr_t)addr8;
    for (uint32_t l = 0u; l < 8u && l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            uint16_t v; memcpy(&v, p0 + ((l * 3u) >> 1), 2); out[l] = (uint32_t)v;
        }
    }
    for (uint32_t l = 8u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            uint16_t v; memcpy(&v, p8 + (((l - 8u) * 3u) >> 1), 2); out[l] = (uint32_t)v;
        }
    }
    return out;
#endif
}

static inline sv_u16 sv_ld_global_u16_contig(uint64_t addr, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m256i v = _mm256_maskz_loadu_epi16((__mmask16)active, (const void*)(uintptr_t)addr);
    sv_u16 out; memcpy(&out, &v, 32); return out;
#else
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu, 1)) {
        uint16x4_t v = vld1_u16((const uint16_t*)(uintptr_t)addr);
        sv_u16 out; memcpy(&out, &v, 8); return out;
    }
#endif
    sv_u16 out = {0};
    const uint8_t* p = (const uint8_t*)(uintptr_t)addr;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint16_t v; memcpy(&v, p + l * 2u, 2); out[l] = v; }
    }
    return out;
#endif
}

static inline sv_u16 sv_ld_global_u16_contig8x2(uint64_t addr0, uint64_t addr8, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m128i lo = _mm_maskz_loadu_epi16((__mmask8)(active & 0xFFu), (const void*)(uintptr_t)addr0);
    __m128i hi = _mm_maskz_loadu_epi16((__mmask8)((active >> 8) & 0xFFu), (const void*)(uintptr_t)addr8);
    __m256i full = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    sv_u16 out; memcpy(&out, &full, 32); return out;
#else
    sv_u16 out = {0};
    const uint8_t* p0 = (const uint8_t*)(uintptr_t)addr0;
    const uint8_t* p8 = (const uint8_t*)(uintptr_t)addr8;
    for (uint32_t l = 0u; l < 8u && l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint16_t v; memcpy(&v, p0 + l * 2u, 2); out[l] = v; }
    }
    for (uint32_t l = 8u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint16_t v; memcpy(&v, p8 + (l - 8u) * 2u, 2); out[l] = v; }
    }
    return out;
#endif
}

static inline sv_u32 sv_ld_global_u32_contig(uint64_t addr, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512i v = _mm512_maskz_loadu_epi32((__mmask16)active, (const void*)(uintptr_t)addr);
    sv_u32 out; memcpy(&out, &v, 64); return out;
#else
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu, 1)) {
        uint32x4_t v = vld1q_u32((const uint32_t*)(uintptr_t)addr);
        sv_u32 out; memcpy(&out, &v, 16); return out;
    }
#endif
    sv_u32 out = {0};
    const uint8_t* p = (const uint8_t*)(uintptr_t)addr;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint32_t v; memcpy(&v, p + l * 4u, 4); out[l] = v; }
    }
    return out;
#endif
}

static inline sv_u32 sv_ld_global_u32_contig8x2(uint64_t addr0, uint64_t addr8, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512VL__)
    __m256i lo, hi;
    if (__builtin_expect(active == 0xFFFFu, 1)) {
        lo = _mm256_loadu_si256((const __m256i*)(uintptr_t)addr0);
        hi = _mm256_loadu_si256((const __m256i*)(uintptr_t)addr8);
    } else {
        lo = _mm256_maskz_loadu_epi32((__mmask8)(active & 0xFFu), (const void*)(uintptr_t)addr0);
        hi = _mm256_maskz_loadu_epi32((__mmask8)((active >> 8) & 0xFFu), (const void*)(uintptr_t)addr8);
    }
    __m512i full = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    sv_u32 out; memcpy(&out, &full, 64); return out;
#else
    sv_u32 out = {0};
    const uint8_t* p0 = (const uint8_t*)(uintptr_t)addr0;
    const uint8_t* p8 = (const uint8_t*)(uintptr_t)addr8;
    for (uint32_t l = 0u; l < 8u && l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint32_t v; memcpy(&v, p0 + l * 4u, 4); out[l] = v; }
    }
    for (uint32_t l = 8u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint32_t v; memcpy(&v, p8 + (l - 8u) * 4u, 4); out[l] = v; }
    }
    return out;
#endif
}

static inline sv_u32 sv_ld_global_u32_rep4(uint64_t addr, uint32_t active) {
#if defined(SEISMIC_AVX512)
    if (__builtin_expect(active == 0xFFFFu, 1)) {
        __m128i w4 = _mm_loadu_si128((const __m128i*)(uintptr_t)addr);
        __m512i bcast = _mm512_broadcast_i32x4(w4);
        const __m512i idx = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        __m512i full = _mm512_permutexvar_epi32(idx, bcast);
        sv_u32 out; memcpy(&out, &full, 64); return out;
    }
#endif
    sv_u32 out = {0};
    const uint8_t* p = (const uint8_t*)(uintptr_t)addr;
    for (uint32_t g = 0u; g < SEISMIC_LANES / 4u; ++g) {
        uint32_t m = (active >> (g * 4u)) & 0xFu;
        if (m != 0u) {
            uint32_t v; memcpy(&v, p + g * 4u, 4);
            for (uint32_t k = 0u; k < 4u; ++k) {
                if ((m >> k) & 1u) out[g * 4u + k] = v;
            }
        }
    }
    return out;
}

static inline sv_u32 sv_ld_global_u32_rep8(uint64_t addr0, uint64_t addr8, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512VL__)
    uint32_t m0 = active & 0xFFu;
    uint32_t m1 = (active >> 8) & 0xFFu;
    uint32_t w0 = 0u, w1 = 0u;
    if (m0 != 0u) memcpy(&w0, (const void*)(uintptr_t)addr0, 4);
    if (m1 != 0u) memcpy(&w1, (const void*)(uintptr_t)addr8, 4);
    __m256i lo = _mm256_maskz_set1_epi32((__mmask8)m0, (int)w0);
    __m256i hi = _mm256_maskz_set1_epi32((__mmask8)m1, (int)w1);
    __m512i full = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    sv_u32 out; memcpy(&out, &full, 64); return out;
#else
    sv_u32 out = {0};
    if ((active & 0xFFu) != 0u) {
        uint32_t w0; memcpy(&w0, (const void*)(uintptr_t)addr0, 4);
        for (uint32_t l = 0u; l < 8u && l < SEISMIC_LANES; ++l) {
            if ((active >> l) & 1u) out[l] = w0;
        }
    }
    if (((active >> 8) & 0xFFu) != 0u) {
        uint32_t w1; memcpy(&w1, (const void*)(uintptr_t)addr8, 4);
        for (uint32_t l = 8u; l < SEISMIC_LANES; ++l) {
            if ((active >> l) & 1u) out[l] = w1;
        }
    }
    return out;
#endif
}

static inline sv_f32 sv_ld_global_f32_contig(uint64_t addr, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512 v = _mm512_maskz_loadu_ps((__mmask16)active, (const void*)(uintptr_t)addr);
    sv_f32 out; memcpy(&out, &v, 64); return out;
#else
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu, 1)) {
        float32x4_t v = vld1q_f32((const float*)(uintptr_t)addr);
        sv_f32 out; memcpy(&out, &v, 16); return out;
    }
#endif
    sv_f32 out = {0};
    const uint8_t* p = (const uint8_t*)(uintptr_t)addr;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { float v; memcpy(&v, p + l * 4u, 4); out[l] = v; }
    }
    return out;
#endif
}

static inline void sv_st_global_u32_contig(uint64_t addr, sv_u32 val, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512i vv; memcpy(&vv, &val, 64);
    _mm512_mask_storeu_epi32((void*)(uintptr_t)addr, (__mmask16)active, vv);
#else
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu, 1)) {
        uint32x4_t vv; memcpy(&vv, &val, 16);
        vst1q_u32((uint32_t*)(uintptr_t)addr, vv);
        return;
    }
#endif
    uint8_t* p = (uint8_t*)(uintptr_t)addr;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint32_t v = val[l]; memcpy(p + l * 4u, &v, 4); }
    }
#endif
}

static inline void sv_st_global_f32_contig(uint64_t addr, sv_f32 val, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512 vf; memcpy(&vf, &val, 64);
    _mm512_mask_storeu_ps((void*)(uintptr_t)addr, (__mmask16)active, vf);
#else
#if defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu, 1)) {
        float32x4_t vf; memcpy(&vf, &val, 16);
        vst1q_f32((float*)(uintptr_t)addr, vf);
        return;
    }
#endif
    uint8_t* p = (uint8_t*)(uintptr_t)addr;
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { float v = val[l]; memcpy(p + l * 4u, &v, 4); }
    }
#endif
}

/* Hoisted once outside the K-loop for loop-invariant base pointers:
 * bit 0 = lanes 0..min(8,LANES) contiguous stride 4; bit 1 = lanes 8..16 contiguous stride 4. */
static inline uint8_t sv_check_contig4_u64(sv_u64 base) {
#if defined(SEISMIC_AVX512) && defined(__AVX512VL__)
    __m512i b0, b1;
    memcpy(&b0, (const uint8_t*)&base, 64);
    memcpy(&b1, (const uint8_t*)&base + 64, 64);
    const __m512i ramp4 = _mm512_set_epi64(28, 24, 20, 16, 12, 8, 4, 0);
    uint8_t m = 0u;
    if (_mm512_cmpeq_epi64_mask(b0, _mm512_add_epi64(_mm512_set1_epi64((long long)base[0]), ramp4)) == 0xFFu) m |= 1u;
    if (_mm512_cmpeq_epi64_mask(b1, _mm512_add_epi64(_mm512_set1_epi64((long long)base[8]), ramp4)) == 0xFFu) m |= 2u;
    return m;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    return (base[1] == base[0] + 4ULL && base[2] == base[0] + 8ULL && base[3] == base[0] + 12ULL) ? 1u : 0u;
#else
    (void)base;
    return 0u;
#endif
}

static inline sv_u32 sv_ld_global_u32_uoff_cached(sv_u64 base, uint32_t off, uint32_t active, int streaming, uint8_t c4) {
#if defined(SEISMIC_AVX512) && defined(__AVX512VL__)
    (void)streaming;
    if (__builtin_expect(c4 == 3u, 1)) {
        return sv_ld_global_u32_contig8x2(base[0] + (uint64_t)off, base[8] + (uint64_t)off, active);
    }
    __mmask8 k_lo = (__mmask8)(active & 0xFFu);
    __mmask8 k_hi = (__mmask8)((active >> 8) & 0xFFu);
    __m256i lo, hi;
    if (c4 & 1u) {
        lo = _mm256_maskz_loadu_epi32(k_lo, (const void*)(uintptr_t)(base[0] + (uint64_t)off));
    } else {
        __m512i b0; memcpy(&b0, (const uint8_t*)&base, 64);
        __m512i a0 = _mm512_add_epi64(b0, _mm512_set1_epi64((long long)(uint64_t)off));
        lo = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), k_lo, a0, (const void*)0, 1);
    }
    if (c4 & 2u) {
        hi = _mm256_maskz_loadu_epi32(k_hi, (const void*)(uintptr_t)(base[8] + (uint64_t)off));
    } else {
        __m512i b1; memcpy(&b1, (const uint8_t*)&base + 64, 64);
        __m512i a1 = _mm512_add_epi64(b1, _mm512_set1_epi64((long long)(uint64_t)off));
        hi = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), k_hi, a1, (const void*)0, 1);
    }
    __m512i full = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    sv_u32 out; memcpy(&out, &full, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    (void)streaming;
    if (__builtin_expect((c4 & 1u) != 0u && active == 0xFu, 1)) {
        uint32x4_t v = vld1q_u32((const uint32_t*)(uintptr_t)(base[0] + (uint64_t)off));
        sv_u32 out; memcpy(&out, &v, 16); return out;
    }
    return sv_ld_global_u32(base, sv_splat_u32(off), active, 0);
#else
    (void)c4;
    return sv_ld_global_u32(base, sv_splat_u32(off), active, streaming);
#endif
}

static inline sv_u32 sv_ld_global_u32_uoff(sv_u64 base, uint32_t off, uint32_t active, int streaming) {
#if defined(SEISMIC_AVX512) && defined(__AVX512VL__)
    (void)streaming;
    __m512i b0, b1;
    memcpy(&b0, (const uint8_t*)&base, 64);
    memcpy(&b1, (const uint8_t*)&base + 64, 64);
    const __m512i ramp4 = _mm512_set_epi64(28, 24, 20, 16, 12, 8, 4, 0);
    uint64_t base0 = base[0];
    uint64_t base8 = base[8];
    __mmask8 k_lo = (__mmask8)(active & 0xFFu);
    __mmask8 k_hi = (__mmask8)((active >> 8) & 0xFFu);
    __m256i lo, hi;
    if (__builtin_expect(_mm512_cmpeq_epi64_mask(b0, _mm512_add_epi64(_mm512_set1_epi64((long long)base0), ramp4)) == 0xFFu, 1)) {
        lo = _mm256_maskz_loadu_epi32(k_lo, (const void*)(uintptr_t)(base0 + (uint64_t)off));
    } else {
        __m512i a0 = _mm512_add_epi64(b0, _mm512_set1_epi64((long long)(uint64_t)off));
        lo = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), k_lo, a0, (const void*)0, 1);
    }
    if (__builtin_expect(_mm512_cmpeq_epi64_mask(b1, _mm512_add_epi64(_mm512_set1_epi64((long long)base8), ramp4)) == 0xFFu, 1)) {
        hi = _mm256_maskz_loadu_epi32(k_hi, (const void*)(uintptr_t)(base8 + (uint64_t)off));
    } else {
        __m512i a1 = _mm512_add_epi64(b1, _mm512_set1_epi64((long long)(uint64_t)off));
        hi = _mm512_mask_i64gather_epi32(_mm256_setzero_si256(), k_hi, a1, (const void*)0, 1);
    }
    __m512i full = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    sv_u32 out; memcpy(&out, &full, 64); return out;
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    (void)streaming;
    if (__builtin_expect(active == 0xFu
        && base[1] == base[0] + 4ULL
        && base[2] == base[0] + 8ULL
        && base[3] == base[0] + 12ULL, 1)) {
        uint32x4_t v = vld1q_u32((const uint32_t*)(uintptr_t)(base[0] + (uint64_t)off));
        sv_u32 out; memcpy(&out, &v, 16); return out;
    }
    return sv_ld_global_u32(base, sv_splat_u32(off), active, 0);
#else
    return sv_ld_global_u32(base, sv_splat_u32(off), active, streaming);
#endif
}

static inline sv_f32 sv_ld_global_f32(sv_u64 base, sv_u32 off, uint32_t active) {
#if defined(SEISMIC_AVX512)
    sv_u64 addr = base + sv_cvt_u32_to_u64(off);
    __m512i a0, a1;
    memcpy(&a0, (const uint8_t*)&addr, 64);
    memcpy(&a1, (const uint8_t*)&addr + 64, 64);
    __m256 lo = _mm512_mask_i64gather_ps(_mm256_setzero_ps(), (__mmask8)(active & 0xFFu), a0, (const void*)0, 1);
    __m256 hi = _mm512_mask_i64gather_ps(_mm256_setzero_ps(), (__mmask8)((active >> 8) & 0xFFu), a1, (const void*)0, 1);
    __m512i full = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm256_castps_si256(lo)), _mm256_castps_si256(hi), 1);
    sv_f32 out; memcpy(&out, &full, 64); return out;
#else
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            const uint8_t* p = (const uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            float v; memcpy(&v, p, 4); out[l] = v;
        }
    }
    return out;
#endif
}

static inline void sv_st_global_u8(sv_u64 base, sv_u32 off, sv_u32 val, uint32_t active) {
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            uint8_t* p = (uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            *p = (uint8_t)val[l];
        }
    }
}

static inline void sv_st_global_u16(sv_u64 base, sv_u32 off, sv_u16 val, uint32_t active) {
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            uint8_t* p = (uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            uint16_t v = val[l]; memcpy(p, &v, 2);
        }
    }
}

static inline void sv_st_global_u32(sv_u64 base, sv_u32 off, sv_u32 val, uint32_t active) {
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            uint8_t* p = (uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            uint32_t v = val[l]; memcpy(p, &v, 4);
        }
    }
}

static inline void sv_st_global_f32(sv_u64 base, sv_u32 off, sv_f32 val, uint32_t active) {
#if defined(SEISMIC_AVX512)
    sv_u64 addr = base + sv_cvt_u32_to_u64(off);
    __m512i a0, a1;
    memcpy(&a0, (const uint8_t*)&addr, 64);
    memcpy(&a1, (const uint8_t*)&addr + 64, 64);
    const __m512i ramp4 = _mm512_set_epi64(28, 24, 20, 16, 12, 8, 4, 0);
    uint64_t addr0 = addr[0];
    if (__builtin_expect(
        _mm512_cmpeq_epi64_mask(a0, _mm512_add_epi64(_mm512_set1_epi64((long long)addr0), ramp4)) == 0xFFu
        && _mm512_cmpeq_epi64_mask(a1, _mm512_add_epi64(_mm512_set1_epi64((long long)(addr0 + 32ULL)), ramp4)) == 0xFFu, 1)) {
        __m512 vf; memcpy(&vf, &val, 64);
        _mm512_mask_storeu_ps((void*)(uintptr_t)addr0, (__mmask16)active, vf);
        return;
    }
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu
        && base[0] == base[1] && base[0] == base[2] && base[0] == base[3]
        && off[1] == off[0] + 4u && off[2] == off[0] + 8u && off[3] == off[0] + 12u, 1)) {
        float32x4_t vf; memcpy(&vf, &val, 16);
        vst1q_f32((float*)(uintptr_t)(base[0] + (uint64_t)off[0]), vf);
        return;
    }
#endif
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            uint8_t* p = (uint8_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            float v = val[l]; memcpy(p, &v, 4);
        }
    }
}

static inline sv_u16 sv_ld_shared_u16_uniform(const uint8_t* smem, uint32_t off, uint32_t active) {
    sv_u16 out = {0};
    if (active != 0u) {
        uint16_t v; memcpy(&v, smem + off, 2);
        for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = v;
    }
    return out;
}

static inline sv_u16 sv_ld_shared_u16_contig(const uint8_t* smem, uint32_t off, uint32_t active) {
    return sv_ld_global_u16_contig((uint64_t)(uintptr_t)(smem + off), active);
}

static inline void sv_st_shared_u16_contig(uint8_t* smem, uint32_t off, sv_u16 val, uint32_t active) {
#if defined(SEISMIC_AVX512) && defined(__AVX512BW__) && defined(__AVX512VL__)
    __m256i v; memcpy(&v, &val, 32);
    _mm256_mask_storeu_epi16((void*)(smem + off), (__mmask16)active, v);
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu, 1)) {
        uint16x4_t v; memcpy(&v, &val, 8);
        vst1_u16((uint16_t*)(smem + off), v);
        return;
    }
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint16_t v = val[l]; memcpy(smem + off + l * 2u, &v, 2); }
    }
#else
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint16_t v = val[l]; memcpy(smem + off + l * 2u, &v, 2); }
    }
#endif
}

static inline sv_u16 sv_ld_shared_u16(const uint8_t* smem, sv_u32 off, uint32_t active) {
    sv_u16 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint16_t v; memcpy(&v, smem + off[l], 2); out[l] = v; }
    }
    return out;
}

static inline void sv_st_shared_u16(uint8_t* smem, sv_u32 off, sv_u16 val, uint32_t active) {
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint16_t v = val[l]; memcpy(smem + off[l], &v, 2); }
    }
}

static inline sv_u32 sv_ld_shared_u32_uniform(const uint8_t* smem, uint32_t off, uint32_t active) {
    sv_u32 out = {0};
    if (active != 0u) {
        uint32_t v; memcpy(&v, smem + off, 4);
        for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = v;
    }
    return out;
}

static inline sv_u32 sv_ld_shared_u32_contig(const uint8_t* smem, uint32_t off, uint32_t active) {
    return sv_ld_global_u32_contig((uint64_t)(uintptr_t)(smem + off), active);
}

static inline void sv_st_shared_u32_contig(uint8_t* smem, uint32_t off, sv_u32 val, uint32_t active) {
    sv_st_global_u32_contig((uint64_t)(uintptr_t)(smem + off), val, active);
}

static inline sv_u32 sv_ld_shared_u32(const uint8_t* smem, sv_u32 off, uint32_t active) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint32_t v; memcpy(&v, smem + off[l], 4); out[l] = v; }
    }
    return out;
}

static inline void sv_st_shared_u32(uint8_t* smem, sv_u32 off, sv_u32 val, uint32_t active) {
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { uint32_t v = val[l]; memcpy(smem + off[l], &v, 4); }
    }
}

static inline sv_f32 sv_ld_shared_f32_uniform(const uint8_t* smem, uint32_t off, uint32_t active) {
    sv_f32 out = {0};
    if (active != 0u) {
        float v; memcpy(&v, smem + off, 4);
        for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) out[l] = v;
    }
    return out;
}

static inline void sv_st_shared_f32_uniform(uint8_t* smem, uint32_t off, sv_f32 val, uint32_t active) {
    if (active != 0u) {
        uint32_t last = 31u - (uint32_t)__builtin_clz(active);
        float v = val[last];
        memcpy(smem + off, &v, 4);
    }
}

static inline sv_f32 sv_ld_shared_f32_contig(const uint8_t* smem, uint32_t off, uint32_t active) {
    return sv_ld_global_f32_contig((uint64_t)(uintptr_t)(smem + off), active);
}

static inline void sv_st_shared_f32_contig(uint8_t* smem, uint32_t off, sv_f32 val, uint32_t active) {
    sv_st_global_f32_contig((uint64_t)(uintptr_t)(smem + off), val, active);
}

static inline sv_f32 sv_ld_shared_f32(const uint8_t* smem, sv_u32 off, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512i vo; memcpy(&vo, &off, 64);
    const __m512i ramp4 = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    uint32_t o0 = off[0];
    if (__builtin_expect(
        _mm512_cmpeq_epi32_mask(vo, _mm512_add_epi32(_mm512_set1_epi32((int)o0), ramp4)) == 0xFFFFu, 1)) {
        return sv_ld_shared_f32_contig(smem, o0, active);
    }
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu
        && off[1] == off[0] + 4u && off[2] == off[0] + 8u && off[3] == off[0] + 12u, 1)) {
        return sv_ld_shared_f32_contig(smem, off[0], active);
    }
#endif
    sv_f32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { float v; memcpy(&v, smem + off[l], 4); out[l] = v; }
    }
    return out;
}

static inline void sv_st_shared_f32(uint8_t* smem, sv_u32 off, sv_f32 val, uint32_t active) {
#if defined(SEISMIC_AVX512)
    __m512i vo; memcpy(&vo, &off, 64);
    const __m512i ramp4 = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
    uint32_t o0 = off[0];
    if (__builtin_expect(
        _mm512_cmpeq_epi32_mask(vo, _mm512_add_epi32(_mm512_set1_epi32((int)o0), ramp4)) == 0xFFFFu, 1)) {
        sv_st_shared_f32_contig(smem, o0, val, active);
        return;
    }
#elif defined(SEISMIC_NEON) && SEISMIC_LANES == 4u
    if (__builtin_expect(active == 0xFu
        && off[1] == off[0] + 4u && off[2] == off[0] + 8u && off[3] == off[0] + 12u, 1)) {
        sv_st_shared_f32_contig(smem, off[0], val, active);
        return;
    }
#endif
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) { float v = val[l]; memcpy(smem + off[l], &v, 4); }
    }
}

static inline sv_u32 sv_load_acquire_u32(sv_u64 base, sv_u32 off, uint32_t active) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            _Atomic uint32_t* p = (_Atomic uint32_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            out[l] = atomic_load_explicit(p, memory_order_acquire);
        }
    }
    return out;
}

static inline sv_u64 sv_load_acquire_u64(sv_u64 base, sv_u32 off, uint32_t active) {
    sv_u64 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            _Atomic uint64_t* p = (_Atomic uint64_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            out[l] = atomic_load_explicit(p, memory_order_acquire);
        }
    }
    return out;
}

static inline void sv_store_release_u64(sv_u64 base, sv_u32 off, sv_u64 val, uint32_t active) {
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            _Atomic uint64_t* p = (_Atomic uint64_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            atomic_store_explicit(p, val[l], memory_order_release);
        }
    }
}

static inline sv_u32 sv_atomic_rmw_u32(sv_u64 base, sv_u32 off, uint32_t op, sv_u32 val, sv_u32 cmp, uint32_t active) {
    sv_u32 out = {0};
    for (uint32_t l = 0u; l < SEISMIC_LANES; ++l) {
        if ((active >> l) & 1u) {
            _Atomic uint32_t* p = (_Atomic uint32_t*)(uintptr_t)(base[l] + (uint64_t)off[l]);
            out[l] = seismic_atomic_rmw_u32(p, op, val[l], cmp[l]);
        }
    }
    return out;
}

#if defined(SEISMIC_AVX512_BF16)
static inline __m512bh seismic_loadu_bf16x32(const uint8_t* p) {
    __m512bh v;
    memcpy(&v, p, 64);
    return v;
}
#endif

#if defined(SEISMIC_AVX2)
static inline float seismic_hsum_avx2_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline int32_t seismic_hsum_avx2_epi32(__m256i v) {
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 1));
    return _mm_cvtsi128_si32(s);
}
#endif

#if defined(SEISMIC_NEON)
static inline float32x4_t seismic_neon_load_f16x4(const uint8_t* p) {
    uint16_t tmp[4];
    memcpy(tmp, p, 8);
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tmp)));
}

static inline float32x4_t seismic_neon_load_bf16x4(const uint8_t* p) {
    uint16_t tmp[4];
    memcpy(tmp, p, 8);
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vld1_u16(tmp)), 16));
}

static inline int8x16_t seismic_neon_load_s8x16(const uint8_t* p) {
    int8_t tmp[16];
    memcpy(tmp, p, 16);
    return vld1q_s8(tmp);
}
#endif

/* 2D register-tiled MMA step: C[vm, vn] += A[vm, vk] * B^T[vn, vk] */
static inline void seismic_mma_step_f32_nt(
    float* __restrict C,
    uint32_t nr_pad,
    const float* __restrict A,
    uint32_t lda,
    const float* __restrict B,
    uint32_t ldb,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk,
    int streaming
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512)
    uint32_t r = 0u;
    if (vm == 1u) {
        const float* a0 = A;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const float* b0 = B + (size_t)(c + 0u) * (size_t)ldb;
            const float* b1 = B + (size_t)(c + 1u) * (size_t)ldb;
            const float* b2 = B + (size_t)(c + 2u) * (size_t)ldb;
            const float* b3 = B + (size_t)(c + 3u) * (size_t)ldb;
            __m512 s00 = _mm512_setzero_ps(), s01 = _mm512_setzero_ps();
            __m512 s10 = _mm512_setzero_ps(), s11 = _mm512_setzero_ps();
            __m512 s20 = _mm512_setzero_ps(), s21 = _mm512_setzero_ps();
            __m512 s30 = _mm512_setzero_ps(), s31 = _mm512_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 32u <= vk; kk += 32u) {
                if (streaming) {
                    __builtin_prefetch(b0 + kk + 128u, 0, 0);
                    __builtin_prefetch(b1 + kk + 128u, 0, 0);
                    __builtin_prefetch(b2 + kk + 128u, 0, 0);
                    __builtin_prefetch(b3 + kk + 128u, 0, 0);
                }
                __m512 xv0 = _mm512_loadu_ps(a0 + kk);
                __m512 xv1 = _mm512_loadu_ps(a0 + kk + 16u);
                s00 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b0 + kk), s00);
                s01 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(b0 + kk + 16u), s01);
                s10 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b1 + kk), s10);
                s11 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(b1 + kk + 16u), s11);
                s20 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b2 + kk), s20);
                s21 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(b2 + kk + 16u), s21);
                s30 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b3 + kk), s30);
                s31 = _mm512_fmadd_ps(xv1, _mm512_loadu_ps(b3 + kk + 16u), s31);
            }
            for (; kk + 16u <= vk; kk += 16u) {
                __m512 xv0 = _mm512_loadu_ps(a0 + kk);
                s00 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b0 + kk), s00);
                s10 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b1 + kk), s10);
                s20 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b2 + kk), s20);
                s30 = _mm512_fmadd_ps(xv0, _mm512_loadu_ps(b3 + kk), s30);
            }
            if (kk < vk) {
                __mmask16 km = (__mmask16)((1u << (vk - kk)) - 1u);
                __m512 xv0 = _mm512_maskz_loadu_ps(km, a0 + kk);
                s00 = _mm512_fmadd_ps(xv0, _mm512_maskz_loadu_ps(km, b0 + kk), s00);
                s10 = _mm512_fmadd_ps(xv0, _mm512_maskz_loadu_ps(km, b1 + kk), s10);
                s20 = _mm512_fmadd_ps(xv0, _mm512_maskz_loadu_ps(km, b2 + kk), s20);
                s30 = _mm512_fmadd_ps(xv0, _mm512_maskz_loadu_ps(km, b3 + kk), s30);
            }
            C[c + 0u] += _mm512_reduce_add_ps(_mm512_add_ps(s00, s01));
            C[c + 1u] += _mm512_reduce_add_ps(_mm512_add_ps(s10, s11));
            C[c + 2u] += _mm512_reduce_add_ps(_mm512_add_ps(s20, s21));
            C[c + 3u] += _mm512_reduce_add_ps(_mm512_add_ps(s30, s31));
        }
        for (; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 32u <= vk; kk += 32u) {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + kk), _mm512_loadu_ps(b0 + kk), s0);
                s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + kk + 16u), _mm512_loadu_ps(b0 + kk + 16u), s1);
            }
            for (; kk + 16u <= vk; kk += 16u) {
                s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + kk), _mm512_loadu_ps(b0 + kk), s0);
            }
            if (kk < vk) {
                __mmask16 km = (__mmask16)((1u << (vk - kk)) - 1u);
                s0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(km, a0 + kk), _mm512_maskz_loadu_ps(km, b0 + kk), s0);
            }
            C[c] += _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
        }
        return;
    }
    for (; r + 4u <= vm; r += 4u) {
        const float* a0 = A + (size_t)(r + 0u) * (size_t)lda;
        const float* a1 = A + (size_t)(r + 1u) * (size_t)lda;
        const float* a2 = A + (size_t)(r + 2u) * (size_t)lda;
        const float* a3 = A + (size_t)(r + 3u) * (size_t)lda;
        uint32_t c = 0u;
        for (; c + 6u <= vn; c += 6u) {
            const float* b0 = B + (size_t)(c + 0u) * (size_t)ldb;
            const float* b1 = B + (size_t)(c + 1u) * (size_t)ldb;
            const float* b2 = B + (size_t)(c + 2u) * (size_t)ldb;
            const float* b3 = B + (size_t)(c + 3u) * (size_t)ldb;
            const float* b4 = B + (size_t)(c + 4u) * (size_t)ldb;
            const float* b5 = B + (size_t)(c + 5u) * (size_t)ldb;
            __m512 z = _mm512_setzero_ps();
            __m512 c00 = z, c01 = z, c02 = z, c03 = z, c04 = z, c05 = z;
            __m512 c10 = z, c11 = z, c12 = z, c13 = z, c14 = z, c15 = z;
            __m512 c20 = z, c21 = z, c22 = z, c23 = z, c24 = z, c25 = z;
            __m512 c30 = z, c31 = z, c32 = z, c33 = z, c34 = z, c35 = z;
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                __m512 av0 = _mm512_loadu_ps(a0 + kk);
                __m512 av1 = _mm512_loadu_ps(a1 + kk);
                __m512 av2 = _mm512_loadu_ps(a2 + kk);
                __m512 av3 = _mm512_loadu_ps(a3 + kk);
                __m512 bv;
                bv = _mm512_loadu_ps(b0 + kk); c00 = _mm512_fmadd_ps(av0, bv, c00); c10 = _mm512_fmadd_ps(av1, bv, c10); c20 = _mm512_fmadd_ps(av2, bv, c20); c30 = _mm512_fmadd_ps(av3, bv, c30);
                bv = _mm512_loadu_ps(b1 + kk); c01 = _mm512_fmadd_ps(av0, bv, c01); c11 = _mm512_fmadd_ps(av1, bv, c11); c21 = _mm512_fmadd_ps(av2, bv, c21); c31 = _mm512_fmadd_ps(av3, bv, c31);
                bv = _mm512_loadu_ps(b2 + kk); c02 = _mm512_fmadd_ps(av0, bv, c02); c12 = _mm512_fmadd_ps(av1, bv, c12); c22 = _mm512_fmadd_ps(av2, bv, c22); c32 = _mm512_fmadd_ps(av3, bv, c32);
                bv = _mm512_loadu_ps(b3 + kk); c03 = _mm512_fmadd_ps(av0, bv, c03); c13 = _mm512_fmadd_ps(av1, bv, c13); c23 = _mm512_fmadd_ps(av2, bv, c23); c33 = _mm512_fmadd_ps(av3, bv, c33);
                bv = _mm512_loadu_ps(b4 + kk); c04 = _mm512_fmadd_ps(av0, bv, c04); c14 = _mm512_fmadd_ps(av1, bv, c14); c24 = _mm512_fmadd_ps(av2, bv, c24); c34 = _mm512_fmadd_ps(av3, bv, c34);
                bv = _mm512_loadu_ps(b5 + kk); c05 = _mm512_fmadd_ps(av0, bv, c05); c15 = _mm512_fmadd_ps(av1, bv, c15); c25 = _mm512_fmadd_ps(av2, bv, c25); c35 = _mm512_fmadd_ps(av3, bv, c35);
            }
            if (kk < vk) {
                __mmask16 km = (__mmask16)((1u << (vk - kk)) - 1u);
                __m512 av0 = _mm512_maskz_loadu_ps(km, a0 + kk);
                __m512 av1 = _mm512_maskz_loadu_ps(km, a1 + kk);
                __m512 av2 = _mm512_maskz_loadu_ps(km, a2 + kk);
                __m512 av3 = _mm512_maskz_loadu_ps(km, a3 + kk);
                __m512 bv;
                bv = _mm512_maskz_loadu_ps(km, b0 + kk); c00 = _mm512_fmadd_ps(av0, bv, c00); c10 = _mm512_fmadd_ps(av1, bv, c10); c20 = _mm512_fmadd_ps(av2, bv, c20); c30 = _mm512_fmadd_ps(av3, bv, c30);
                bv = _mm512_maskz_loadu_ps(km, b1 + kk); c01 = _mm512_fmadd_ps(av0, bv, c01); c11 = _mm512_fmadd_ps(av1, bv, c11); c21 = _mm512_fmadd_ps(av2, bv, c21); c31 = _mm512_fmadd_ps(av3, bv, c31);
                bv = _mm512_maskz_loadu_ps(km, b2 + kk); c02 = _mm512_fmadd_ps(av0, bv, c02); c12 = _mm512_fmadd_ps(av1, bv, c12); c22 = _mm512_fmadd_ps(av2, bv, c22); c32 = _mm512_fmadd_ps(av3, bv, c32);
                bv = _mm512_maskz_loadu_ps(km, b3 + kk); c03 = _mm512_fmadd_ps(av0, bv, c03); c13 = _mm512_fmadd_ps(av1, bv, c13); c23 = _mm512_fmadd_ps(av2, bv, c23); c33 = _mm512_fmadd_ps(av3, bv, c33);
                bv = _mm512_maskz_loadu_ps(km, b4 + kk); c04 = _mm512_fmadd_ps(av0, bv, c04); c14 = _mm512_fmadd_ps(av1, bv, c14); c24 = _mm512_fmadd_ps(av2, bv, c24); c34 = _mm512_fmadd_ps(av3, bv, c34);
                bv = _mm512_maskz_loadu_ps(km, b5 + kk); c05 = _mm512_fmadd_ps(av0, bv, c05); c15 = _mm512_fmadd_ps(av1, bv, c15); c25 = _mm512_fmadd_ps(av2, bv, c25); c35 = _mm512_fmadd_ps(av3, bv, c35);
            }
            C[(r + 0u) * nr_pad + c + 0u] += _mm512_reduce_add_ps(c00); C[(r + 0u) * nr_pad + c + 1u] += _mm512_reduce_add_ps(c01); C[(r + 0u) * nr_pad + c + 2u] += _mm512_reduce_add_ps(c02); C[(r + 0u) * nr_pad + c + 3u] += _mm512_reduce_add_ps(c03); C[(r + 0u) * nr_pad + c + 4u] += _mm512_reduce_add_ps(c04); C[(r + 0u) * nr_pad + c + 5u] += _mm512_reduce_add_ps(c05);
            C[(r + 1u) * nr_pad + c + 0u] += _mm512_reduce_add_ps(c10); C[(r + 1u) * nr_pad + c + 1u] += _mm512_reduce_add_ps(c11); C[(r + 1u) * nr_pad + c + 2u] += _mm512_reduce_add_ps(c12); C[(r + 1u) * nr_pad + c + 3u] += _mm512_reduce_add_ps(c13); C[(r + 1u) * nr_pad + c + 4u] += _mm512_reduce_add_ps(c14); C[(r + 1u) * nr_pad + c + 5u] += _mm512_reduce_add_ps(c15);
            C[(r + 2u) * nr_pad + c + 0u] += _mm512_reduce_add_ps(c20); C[(r + 2u) * nr_pad + c + 1u] += _mm512_reduce_add_ps(c21); C[(r + 2u) * nr_pad + c + 2u] += _mm512_reduce_add_ps(c22); C[(r + 2u) * nr_pad + c + 3u] += _mm512_reduce_add_ps(c23); C[(r + 2u) * nr_pad + c + 4u] += _mm512_reduce_add_ps(c24); C[(r + 2u) * nr_pad + c + 5u] += _mm512_reduce_add_ps(c25);
            C[(r + 3u) * nr_pad + c + 0u] += _mm512_reduce_add_ps(c30); C[(r + 3u) * nr_pad + c + 1u] += _mm512_reduce_add_ps(c31); C[(r + 3u) * nr_pad + c + 2u] += _mm512_reduce_add_ps(c32); C[(r + 3u) * nr_pad + c + 3u] += _mm512_reduce_add_ps(c33); C[(r + 3u) * nr_pad + c + 4u] += _mm512_reduce_add_ps(c34); C[(r + 3u) * nr_pad + c + 5u] += _mm512_reduce_add_ps(c35);
        }
        for (; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            __m512 z = _mm512_setzero_ps();
            __m512 c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                __m512 bv = _mm512_loadu_ps(b0 + kk);
                c0 = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + kk), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_loadu_ps(a1 + kk), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_loadu_ps(a2 + kk), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_loadu_ps(a3 + kk), bv, c3);
            }
            if (kk < vk) {
                __mmask16 km = (__mmask16)((1u << (vk - kk)) - 1u);
                __m512 bv = _mm512_maskz_loadu_ps(km, b0 + kk);
                c0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(km, a0 + kk), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(km, a1 + kk), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(km, a2 + kk), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(km, a3 + kk), bv, c3);
            }
            C[(r + 0u) * nr_pad + c] += _mm512_reduce_add_ps(c0);
            C[(r + 1u) * nr_pad + c] += _mm512_reduce_add_ps(c1);
            C[(r + 2u) * nr_pad + c] += _mm512_reduce_add_ps(c2);
            C[(r + 3u) * nr_pad + c] += _mm512_reduce_add_ps(c3);
        }
    }
    for (; r < vm; ++r) {
        const float* a0 = A + (size_t)r * (size_t)lda;
        for (uint32_t c = 0u; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            __m512 acc = _mm512_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                acc = _mm512_fmadd_ps(_mm512_loadu_ps(a0 + kk), _mm512_loadu_ps(b0 + kk), acc);
            }
            if (kk < vk) {
                __mmask16 km = (__mmask16)((1u << (vk - kk)) - 1u);
                acc = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(km, a0 + kk), _mm512_maskz_loadu_ps(km, b0 + kk), acc);
            }
            C[r * nr_pad + c] += _mm512_reduce_add_ps(acc);
        }
    }
#elif defined(SEISMIC_AVX2) && defined(__FMA__)
    uint32_t r = 0u;
    if (vm == 1u) {
        const float* a0 = A;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const float* b0 = B + (size_t)(c + 0u) * (size_t)ldb;
            const float* b1 = B + (size_t)(c + 1u) * (size_t)ldb;
            const float* b2 = B + (size_t)(c + 2u) * (size_t)ldb;
            const float* b3 = B + (size_t)(c + 3u) * (size_t)ldb;
            __m256 z = _mm256_setzero_ps();
            __m256 s00 = z, s01 = z, s10 = z, s11 = z;
            __m256 s20 = z, s21 = z, s30 = z, s31 = z;
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                if (streaming) {
                    __builtin_prefetch(b0 + kk + 64u, 0, 0);
                    __builtin_prefetch(b1 + kk + 64u, 0, 0);
                    __builtin_prefetch(b2 + kk + 64u, 0, 0);
                    __builtin_prefetch(b3 + kk + 64u, 0, 0);
                }
                __m256 xv0 = _mm256_loadu_ps(a0 + kk);
                __m256 xv1 = _mm256_loadu_ps(a0 + kk + 8u);
                s00 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b0 + kk), s00);
                s01 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(b0 + kk + 8u), s01);
                s10 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b1 + kk), s10);
                s11 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(b1 + kk + 8u), s11);
                s20 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b2 + kk), s20);
                s21 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(b2 + kk + 8u), s21);
                s30 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b3 + kk), s30);
                s31 = _mm256_fmadd_ps(xv1, _mm256_loadu_ps(b3 + kk + 8u), s31);
            }
            for (; kk + 8u <= vk; kk += 8u) {
                __m256 xv0 = _mm256_loadu_ps(a0 + kk);
                s00 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b0 + kk), s00);
                s10 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b1 + kk), s10);
                s20 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b2 + kk), s20);
                s30 = _mm256_fmadd_ps(xv0, _mm256_loadu_ps(b3 + kk), s30);
            }
            float t0 = seismic_hsum_avx2_ps(_mm256_add_ps(s00, s01));
            float t1 = seismic_hsum_avx2_ps(_mm256_add_ps(s10, s11));
            float t2 = seismic_hsum_avx2_ps(_mm256_add_ps(s20, s21));
            float t3 = seismic_hsum_avx2_ps(_mm256_add_ps(s30, s31));
            for (; kk < vk; ++kk) {
                float xv = a0[kk];
                t0 = fmaf(xv, b0[kk], t0); t1 = fmaf(xv, b1[kk], t1);
                t2 = fmaf(xv, b2[kk], t2); t3 = fmaf(xv, b3[kk], t3);
            }
            C[c + 0u] += t0; C[c + 1u] += t1; C[c + 2u] += t2; C[c + 3u] += t3;
        }
        for (; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            __m256 s0 = _mm256_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + kk), _mm256_loadu_ps(b0 + kk), s0);
            }
            float t = seismic_hsum_avx2_ps(s0);
            for (; kk < vk; ++kk) t = fmaf(a0[kk], b0[kk], t);
            C[c] += t;
        }
        return;
    }
    for (; r + 4u <= vm; r += 4u) {
        const float* a0 = A + (size_t)(r + 0u) * (size_t)lda;
        const float* a1 = A + (size_t)(r + 1u) * (size_t)lda;
        const float* a2 = A + (size_t)(r + 2u) * (size_t)lda;
        const float* a3 = A + (size_t)(r + 3u) * (size_t)lda;
        uint32_t c = 0u;
        for (; c + 2u <= vn; c += 2u) {
            const float* b0 = B + (size_t)(c + 0u) * (size_t)ldb;
            const float* b1 = B + (size_t)(c + 1u) * (size_t)ldb;
            __m256 z = _mm256_setzero_ps();
            __m256 c00 = z, c01 = z, c10 = z, c11 = z;
            __m256 c20 = z, c21 = z, c30 = z, c31 = z;
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                __m256 av0 = _mm256_loadu_ps(a0 + kk);
                __m256 av1 = _mm256_loadu_ps(a1 + kk);
                __m256 av2 = _mm256_loadu_ps(a2 + kk);
                __m256 av3 = _mm256_loadu_ps(a3 + kk);
                __m256 bv;
                bv = _mm256_loadu_ps(b0 + kk); c00 = _mm256_fmadd_ps(av0, bv, c00); c10 = _mm256_fmadd_ps(av1, bv, c10); c20 = _mm256_fmadd_ps(av2, bv, c20); c30 = _mm256_fmadd_ps(av3, bv, c30);
                bv = _mm256_loadu_ps(b1 + kk); c01 = _mm256_fmadd_ps(av0, bv, c01); c11 = _mm256_fmadd_ps(av1, bv, c11); c21 = _mm256_fmadd_ps(av2, bv, c21); c31 = _mm256_fmadd_ps(av3, bv, c31);
            }
            float t00 = seismic_hsum_avx2_ps(c00), t01 = seismic_hsum_avx2_ps(c01);
            float t10 = seismic_hsum_avx2_ps(c10), t11 = seismic_hsum_avx2_ps(c11);
            float t20 = seismic_hsum_avx2_ps(c20), t21 = seismic_hsum_avx2_ps(c21);
            float t30 = seismic_hsum_avx2_ps(c30), t31 = seismic_hsum_avx2_ps(c31);
            for (; kk < vk; ++kk) {
                float x0 = a0[kk], x1 = a1[kk], x2 = a2[kk], x3 = a3[kk];
                float y0 = b0[kk], y1 = b1[kk];
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31;
        }
        for (; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            __m256 z = _mm256_setzero_ps();
            __m256 c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                __m256 bv = _mm256_loadu_ps(b0 + kk);
                c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + kk), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + kk), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + kk), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + kk), bv, c3);
            }
            float t0 = seismic_hsum_avx2_ps(c0), t1 = seismic_hsum_avx2_ps(c1);
            float t2 = seismic_hsum_avx2_ps(c2), t3 = seismic_hsum_avx2_ps(c3);
            for (; kk < vk; ++kk) {
                float bv = b0[kk];
                t0 = fmaf(a0[kk], bv, t0); t1 = fmaf(a1[kk], bv, t1);
                t2 = fmaf(a2[kk], bv, t2); t3 = fmaf(a3[kk], bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1;
            C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const float* a0 = A + (size_t)r * (size_t)lda;
        for (uint32_t c = 0u; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            __m256 acc = _mm256_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + kk), _mm256_loadu_ps(b0 + kk), acc);
            }
            float t = seismic_hsum_avx2_ps(acc);
            for (; kk < vk; ++kk) t = fmaf(a0[kk], b0[kk], t);
            C[r * nr_pad + c] += t;
        }
    }
#elif defined(SEISMIC_NEON)
    uint32_t r = 0u;
    if (vm == 1u) {
        const float* a0 = A;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const float* b0 = B + (size_t)(c + 0u) * (size_t)ldb;
            const float* b1 = B + (size_t)(c + 1u) * (size_t)ldb;
            const float* b2 = B + (size_t)(c + 2u) * (size_t)ldb;
            const float* b3 = B + (size_t)(c + 3u) * (size_t)ldb;
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t s00 = z, s01 = z, s10 = z, s11 = z;
            float32x4_t s20 = z, s21 = z, s30 = z, s31 = z;
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                if (streaming) {
                    __builtin_prefetch(b0 + kk + 64u, 0, 0);
                    __builtin_prefetch(b1 + kk + 64u, 0, 0);
                    __builtin_prefetch(b2 + kk + 64u, 0, 0);
                    __builtin_prefetch(b3 + kk + 64u, 0, 0);
                }
                float32x4_t xv0 = vld1q_f32(a0 + kk);
                float32x4_t xv1 = vld1q_f32(a0 + kk + 4u);
                s00 = vfmaq_f32(s00, xv0, vld1q_f32(b0 + kk));
                s01 = vfmaq_f32(s01, xv1, vld1q_f32(b0 + kk + 4u));
                s10 = vfmaq_f32(s10, xv0, vld1q_f32(b1 + kk));
                s11 = vfmaq_f32(s11, xv1, vld1q_f32(b1 + kk + 4u));
                s20 = vfmaq_f32(s20, xv0, vld1q_f32(b2 + kk));
                s21 = vfmaq_f32(s21, xv1, vld1q_f32(b2 + kk + 4u));
                s30 = vfmaq_f32(s30, xv0, vld1q_f32(b3 + kk));
                s31 = vfmaq_f32(s31, xv1, vld1q_f32(b3 + kk + 4u));
            }
            for (; kk + 4u <= vk; kk += 4u) {
                float32x4_t xv0 = vld1q_f32(a0 + kk);
                s00 = vfmaq_f32(s00, xv0, vld1q_f32(b0 + kk));
                s10 = vfmaq_f32(s10, xv0, vld1q_f32(b1 + kk));
                s20 = vfmaq_f32(s20, xv0, vld1q_f32(b2 + kk));
                s30 = vfmaq_f32(s30, xv0, vld1q_f32(b3 + kk));
            }
            float t0 = vaddvq_f32(vaddq_f32(s00, s01));
            float t1 = vaddvq_f32(vaddq_f32(s10, s11));
            float t2 = vaddvq_f32(vaddq_f32(s20, s21));
            float t3 = vaddvq_f32(vaddq_f32(s30, s31));
            for (; kk < vk; ++kk) {
                float xv = a0[kk];
                t0 = fmaf(xv, b0[kk], t0);
                t1 = fmaf(xv, b1[kk], t1);
                t2 = fmaf(xv, b2[kk], t2);
                t3 = fmaf(xv, b3[kk], t3);
            }
            C[c + 0u] += t0; C[c + 1u] += t1; C[c + 2u] += t2; C[c + 3u] += t3;
        }
        for (; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            float32x4_t s0 = vdupq_n_f32(0.0f);
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                s0 = vfmaq_f32(s0, vld1q_f32(a0 + kk), vld1q_f32(b0 + kk));
            }
            float t = vaddvq_f32(s0);
            for (; kk < vk; ++kk) t = fmaf(a0[kk], b0[kk], t);
            C[c] += t;
        }
        return;
    }
    for (; r + 4u <= vm; r += 4u) {
        const float* a0 = A + (size_t)(r + 0u) * (size_t)lda;
        const float* a1 = A + (size_t)(r + 1u) * (size_t)lda;
        const float* a2 = A + (size_t)(r + 2u) * (size_t)lda;
        const float* a3 = A + (size_t)(r + 3u) * (size_t)lda;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const float* b0 = B + (size_t)(c + 0u) * (size_t)ldb;
            const float* b1 = B + (size_t)(c + 1u) * (size_t)ldb;
            const float* b2 = B + (size_t)(c + 2u) * (size_t)ldb;
            const float* b3 = B + (size_t)(c + 3u) * (size_t)ldb;
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t c00 = z, c01 = z, c02 = z, c03 = z;
            float32x4_t c10 = z, c11 = z, c12 = z, c13 = z;
            float32x4_t c20 = z, c21 = z, c22 = z, c23 = z;
            float32x4_t c30 = z, c31 = z, c32 = z, c33 = z;
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                if (streaming) {
                    __builtin_prefetch(b0 + kk + 64u, 0, 0);
                    __builtin_prefetch(b2 + kk + 64u, 0, 0);
                }
                float32x4_t av0 = vld1q_f32(a0 + kk);
                float32x4_t av1 = vld1q_f32(a1 + kk);
                float32x4_t av2 = vld1q_f32(a2 + kk);
                float32x4_t av3 = vld1q_f32(a3 + kk);
                float32x4_t bv;
                bv = vld1q_f32(b0 + kk); c00 = vfmaq_f32(c00, av0, bv); c10 = vfmaq_f32(c10, av1, bv); c20 = vfmaq_f32(c20, av2, bv); c30 = vfmaq_f32(c30, av3, bv);
                bv = vld1q_f32(b1 + kk); c01 = vfmaq_f32(c01, av0, bv); c11 = vfmaq_f32(c11, av1, bv); c21 = vfmaq_f32(c21, av2, bv); c31 = vfmaq_f32(c31, av3, bv);
                bv = vld1q_f32(b2 + kk); c02 = vfmaq_f32(c02, av0, bv); c12 = vfmaq_f32(c12, av1, bv); c22 = vfmaq_f32(c22, av2, bv); c32 = vfmaq_f32(c32, av3, bv);
                bv = vld1q_f32(b3 + kk); c03 = vfmaq_f32(c03, av0, bv); c13 = vfmaq_f32(c13, av1, bv); c23 = vfmaq_f32(c23, av2, bv); c33 = vfmaq_f32(c33, av3, bv);
            }
            float t00 = vaddvq_f32(c00), t01 = vaddvq_f32(c01), t02 = vaddvq_f32(c02), t03 = vaddvq_f32(c03);
            float t10 = vaddvq_f32(c10), t11 = vaddvq_f32(c11), t12 = vaddvq_f32(c12), t13 = vaddvq_f32(c13);
            float t20 = vaddvq_f32(c20), t21 = vaddvq_f32(c21), t22 = vaddvq_f32(c22), t23 = vaddvq_f32(c23);
            float t30 = vaddvq_f32(c30), t31 = vaddvq_f32(c31), t32 = vaddvq_f32(c32), t33 = vaddvq_f32(c33);
            for (; kk < vk; ++kk) {
                float x0 = a0[kk], x1 = a1[kk], x2 = a2[kk], x3 = a3[kk];
                float y0 = b0[kk], y1 = b1[kk], y2 = b2[kk], y3 = b3[kk];
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01); t02 = fmaf(x0, y2, t02); t03 = fmaf(x0, y3, t03);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11); t12 = fmaf(x1, y2, t12); t13 = fmaf(x1, y3, t13);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21); t22 = fmaf(x2, y2, t22); t23 = fmaf(x2, y3, t23);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31); t32 = fmaf(x3, y2, t32); t33 = fmaf(x3, y3, t33);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01; C[(r + 0u) * nr_pad + c + 2u] += t02; C[(r + 0u) * nr_pad + c + 3u] += t03;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11; C[(r + 1u) * nr_pad + c + 2u] += t12; C[(r + 1u) * nr_pad + c + 3u] += t13;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21; C[(r + 2u) * nr_pad + c + 2u] += t22; C[(r + 2u) * nr_pad + c + 3u] += t23;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31; C[(r + 3u) * nr_pad + c + 2u] += t32; C[(r + 3u) * nr_pad + c + 3u] += t33;
        }
        for (; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                float32x4_t bv = vld1q_f32(b0 + kk);
                c0 = vfmaq_f32(c0, vld1q_f32(a0 + kk), bv);
                c1 = vfmaq_f32(c1, vld1q_f32(a1 + kk), bv);
                c2 = vfmaq_f32(c2, vld1q_f32(a2 + kk), bv);
                c3 = vfmaq_f32(c3, vld1q_f32(a3 + kk), bv);
            }
            float t0 = vaddvq_f32(c0), t1 = vaddvq_f32(c1), t2 = vaddvq_f32(c2), t3 = vaddvq_f32(c3);
            for (; kk < vk; ++kk) {
                float bv = b0[kk];
                t0 = fmaf(a0[kk], bv, t0); t1 = fmaf(a1[kk], bv, t1); t2 = fmaf(a2[kk], bv, t2); t3 = fmaf(a3[kk], bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1; C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const float* a0 = A + (size_t)r * (size_t)lda;
        for (uint32_t c = 0u; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                acc = vfmaq_f32(acc, vld1q_f32(a0 + kk), vld1q_f32(b0 + kk));
            }
            float t = vaddvq_f32(acc);
            for (; kk < vk; ++kk) t = fmaf(a0[kk], b0[kk], t);
            C[r * nr_pad + c] += t;
        }
    }
#else
    (void)streaming;
    for (uint32_t r = 0u; r < vm; ++r) {
        const float* a0 = A + (size_t)r * (size_t)lda;
        for (uint32_t c = 0u; c < vn; ++c) {
            const float* b0 = B + (size_t)c * (size_t)ldb;
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) acc = fmaf(a0[kk], b0[kk], acc);
            C[r * nr_pad + c] = acc;
        }
    }
#endif
}

/* 2D register-tiled MMA step: C[vm, vn] += A[vm, vk] * B[vk, vn] (contiguous along N) */
static inline void seismic_mma_step_f32_nn(
    float* __restrict C,
    uint32_t nr_pad,
    const float* __restrict A,
    uint32_t lda,
    const float* __restrict B,
    uint32_t ldb,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512)
    for (uint32_t c = 0u; c < vn; c += 16u) {
        uint32_t rem = vn - c;
        __mmask16 km = rem >= 16u ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m512 c0 = _mm512_maskz_loadu_ps(km, C + (r + 0u) * nr_pad + c);
            __m512 c1 = _mm512_maskz_loadu_ps(km, C + (r + 1u) * nr_pad + c);
            __m512 c2 = _mm512_maskz_loadu_ps(km, C + (r + 2u) * nr_pad + c);
            __m512 c3 = _mm512_maskz_loadu_ps(km, C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m512 bv = _mm512_maskz_loadu_ps(km, B + (size_t)kk * (size_t)ldb + c);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(r + 0u) * (size_t)lda + kk]), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(r + 1u) * (size_t)lda + kk]), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(r + 2u) * (size_t)lda + kk]), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)(r + 3u) * (size_t)lda + kk]), bv, c3);
            }
            _mm512_mask_storeu_ps(C + (r + 0u) * nr_pad + c, km, c0);
            _mm512_mask_storeu_ps(C + (r + 1u) * nr_pad + c, km, c1);
            _mm512_mask_storeu_ps(C + (r + 2u) * nr_pad + c, km, c2);
            _mm512_mask_storeu_ps(C + (r + 3u) * nr_pad + c, km, c3);
        }
        for (; r < vm; ++r) {
            __m512 c0 = _mm512_maskz_loadu_ps(km, C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m512 bv = _mm512_maskz_loadu_ps(km, B + (size_t)kk * (size_t)ldb + c);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(A[(size_t)r * (size_t)lda + kk]), bv, c0);
            }
            _mm512_mask_storeu_ps(C + r * nr_pad + c, km, c0);
        }
    }
#elif defined(SEISMIC_AVX2) && defined(__FMA__)
    uint32_t c = 0u;
    for (; c + 8u <= vn; c += 8u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m256 c0 = _mm256_loadu_ps(C + (r + 0u) * nr_pad + c);
            __m256 c1 = _mm256_loadu_ps(C + (r + 1u) * nr_pad + c);
            __m256 c2 = _mm256_loadu_ps(C + (r + 2u) * nr_pad + c);
            __m256 c3 = _mm256_loadu_ps(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m256 bv = _mm256_loadu_ps(B + (size_t)kk * (size_t)ldb + c);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(A[(size_t)(r + 0u) * (size_t)lda + kk]), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(A[(size_t)(r + 1u) * (size_t)lda + kk]), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(A[(size_t)(r + 2u) * (size_t)lda + kk]), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(A[(size_t)(r + 3u) * (size_t)lda + kk]), bv, c3);
            }
            _mm256_storeu_ps(C + (r + 0u) * nr_pad + c, c0);
            _mm256_storeu_ps(C + (r + 1u) * nr_pad + c, c1);
            _mm256_storeu_ps(C + (r + 2u) * nr_pad + c, c2);
            _mm256_storeu_ps(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            __m256 c0 = _mm256_loadu_ps(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(A[(size_t)r * (size_t)lda + kk]), _mm256_loadu_ps(B + (size_t)kk * (size_t)ldb + c), c0);
            }
            _mm256_storeu_ps(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                acc = fmaf(A[(size_t)r * (size_t)lda + kk], B[(size_t)kk * (size_t)ldb + c], acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#elif defined(SEISMIC_NEON)
    uint32_t c = 0u;
    for (; c + 4u <= vn; c += 4u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            float32x4_t c0 = vld1q_f32(C + (r + 0u) * nr_pad + c);
            float32x4_t c1 = vld1q_f32(C + (r + 1u) * nr_pad + c);
            float32x4_t c2 = vld1q_f32(C + (r + 2u) * nr_pad + c);
            float32x4_t c3 = vld1q_f32(C + (r + 3u) * nr_pad + c);
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                float32x4_t a0 = vld1q_f32(A + (size_t)(r + 0u) * (size_t)lda + kk);
                float32x4_t a1 = vld1q_f32(A + (size_t)(r + 1u) * (size_t)lda + kk);
                float32x4_t a2 = vld1q_f32(A + (size_t)(r + 2u) * (size_t)lda + kk);
                float32x4_t a3 = vld1q_f32(A + (size_t)(r + 3u) * (size_t)lda + kk);
                float32x4_t bv;
                bv = vld1q_f32(B + (size_t)(kk + 0u) * (size_t)ldb + c); c0 = vfmaq_laneq_f32(c0, bv, a0, 0); c1 = vfmaq_laneq_f32(c1, bv, a1, 0); c2 = vfmaq_laneq_f32(c2, bv, a2, 0); c3 = vfmaq_laneq_f32(c3, bv, a3, 0);
                bv = vld1q_f32(B + (size_t)(kk + 1u) * (size_t)ldb + c); c0 = vfmaq_laneq_f32(c0, bv, a0, 1); c1 = vfmaq_laneq_f32(c1, bv, a1, 1); c2 = vfmaq_laneq_f32(c2, bv, a2, 1); c3 = vfmaq_laneq_f32(c3, bv, a3, 1);
                bv = vld1q_f32(B + (size_t)(kk + 2u) * (size_t)ldb + c); c0 = vfmaq_laneq_f32(c0, bv, a0, 2); c1 = vfmaq_laneq_f32(c1, bv, a1, 2); c2 = vfmaq_laneq_f32(c2, bv, a2, 2); c3 = vfmaq_laneq_f32(c3, bv, a3, 2);
                bv = vld1q_f32(B + (size_t)(kk + 3u) * (size_t)ldb + c); c0 = vfmaq_laneq_f32(c0, bv, a0, 3); c1 = vfmaq_laneq_f32(c1, bv, a1, 3); c2 = vfmaq_laneq_f32(c2, bv, a2, 3); c3 = vfmaq_laneq_f32(c3, bv, a3, 3);
            }
            for (; kk < vk; ++kk) {
                float32x4_t bv = vld1q_f32(B + (size_t)kk * (size_t)ldb + c);
                c0 = vfmaq_f32(c0, bv, vdupq_n_f32(A[(size_t)(r + 0u) * (size_t)lda + kk]));
                c1 = vfmaq_f32(c1, bv, vdupq_n_f32(A[(size_t)(r + 1u) * (size_t)lda + kk]));
                c2 = vfmaq_f32(c2, bv, vdupq_n_f32(A[(size_t)(r + 2u) * (size_t)lda + kk]));
                c3 = vfmaq_f32(c3, bv, vdupq_n_f32(A[(size_t)(r + 3u) * (size_t)lda + kk]));
            }
            vst1q_f32(C + (r + 0u) * nr_pad + c, c0);
            vst1q_f32(C + (r + 1u) * nr_pad + c, c1);
            vst1q_f32(C + (r + 2u) * nr_pad + c, c2);
            vst1q_f32(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            float32x4_t c0 = vld1q_f32(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                c0 = vfmaq_f32(c0, vld1q_f32(B + (size_t)kk * (size_t)ldb + c), vdupq_n_f32(A[(size_t)r * (size_t)lda + kk]));
            }
            vst1q_f32(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                acc = fmaf(A[(size_t)r * (size_t)lda + kk], B[(size_t)kk * (size_t)ldb + c], acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#else
    for (uint32_t r = 0u; r < vm; ++r) {
        for (uint32_t kk = 0u; kk < vk; ++kk) {
            float av = A[(size_t)r * (size_t)lda + kk];
            const float* b_row = B + (size_t)kk * (size_t)ldb;
            for (uint32_t c = 0u; c < vn; ++c) {
                C[r * nr_pad + c] = fmaf(av, b_row[c], C[r * nr_pad + c]);
            }
        }
    }
#endif
}

/* 2D register-tiled F16 MMA step: C[vm, vn] += F16(A[vm, vk]) * F16(B^T[vn, vk]) */
static inline void seismic_mma_step_f16_nt(
    float* __restrict C,
    uint32_t nr_pad,
    const uint8_t* __restrict A,
    uint32_t lda_bytes,
    const uint8_t* __restrict B,
    uint32_t ldb_bytes,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk,
    int streaming
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512)
    uint32_t r = 0u;
    if (vm == 1u) {
        const uint8_t* a0 = A;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            const uint8_t* b2 = B + (size_t)(c + 2u) * (size_t)ldb_bytes;
            const uint8_t* b3 = B + (size_t)(c + 3u) * (size_t)ldb_bytes;
            __m512 z = _mm512_setzero_ps();
            __m512 s00 = z, s01 = z, s10 = z, s11 = z;
            __m512 s20 = z, s21 = z, s30 = z, s31 = z;
            uint32_t kk = 0u;
            for (; kk + 32u <= vk; kk += 32u) {
                if (streaming) {
                    __builtin_prefetch(b0 + (size_t)kk * 2u + 256u, 0, 0);
                    __builtin_prefetch(b1 + (size_t)kk * 2u + 256u, 0, 0);
                    __builtin_prefetch(b2 + (size_t)kk * 2u + 256u, 0, 0);
                    __builtin_prefetch(b3 + (size_t)kk * 2u + 256u, 0, 0);
                }
                __m512 xv0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a0 + (size_t)kk * 2u)));
                __m512 xv1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a0 + (size_t)(kk + 16u) * 2u)));
                s00 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b0 + (size_t)kk * 2u))), s00);
                s01 = _mm512_fmadd_ps(xv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b0 + (size_t)(kk + 16u) * 2u))), s01);
                s10 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b1 + (size_t)kk * 2u))), s10);
                s11 = _mm512_fmadd_ps(xv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b1 + (size_t)(kk + 16u) * 2u))), s11);
                s20 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b2 + (size_t)kk * 2u))), s20);
                s21 = _mm512_fmadd_ps(xv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b2 + (size_t)(kk + 16u) * 2u))), s21);
                s30 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b3 + (size_t)kk * 2u))), s30);
                s31 = _mm512_fmadd_ps(xv1, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b3 + (size_t)(kk + 16u) * 2u))), s31);
            }
            for (; kk + 16u <= vk; kk += 16u) {
                __m512 xv0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a0 + (size_t)kk * 2u)));
                s00 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b0 + (size_t)kk * 2u))), s00);
                s10 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b1 + (size_t)kk * 2u))), s10);
                s20 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b2 + (size_t)kk * 2u))), s20);
                s30 = _mm512_fmadd_ps(xv0, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b3 + (size_t)kk * 2u))), s30);
            }
            float t0 = _mm512_reduce_add_ps(_mm512_add_ps(s00, s01));
            float t1 = _mm512_reduce_add_ps(_mm512_add_ps(s10, s11));
            float t2 = _mm512_reduce_add_ps(_mm512_add_ps(s20, s21));
            float t3 = _mm512_reduce_add_ps(_mm512_add_ps(s30, s31));
            for (; kk < vk; ++kk) {
                uint16_t ah, h0, h1, h2, h3;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); float xv = seismic_f16_to_f32_scalar(ah);
                memcpy(&h0, b0 + (size_t)kk * 2u, 2u); memcpy(&h1, b1 + (size_t)kk * 2u, 2u);
                memcpy(&h2, b2 + (size_t)kk * 2u, 2u); memcpy(&h3, b3 + (size_t)kk * 2u, 2u);
                t0 = fmaf(xv, seismic_f16_to_f32_scalar(h0), t0);
                t1 = fmaf(xv, seismic_f16_to_f32_scalar(h1), t1);
                t2 = fmaf(xv, seismic_f16_to_f32_scalar(h2), t2);
                t3 = fmaf(xv, seismic_f16_to_f32_scalar(h3), t3);
            }
            C[c + 0u] += t0; C[c + 1u] += t1; C[c + 2u] += t2; C[c + 3u] += t3;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m512 s0 = _mm512_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                s0 = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a0 + (size_t)kk * 2u))),
                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b0 + (size_t)kk * 2u))),
                    s0
                );
            }
            float t = _mm512_reduce_add_ps(s0);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), t);
            }
            C[c] += t;
        }
        return;
    }
    for (; r + 4u <= vm; r += 4u) {
        const uint8_t* a0 = A + (size_t)(r + 0u) * (size_t)lda_bytes;
        const uint8_t* a1 = A + (size_t)(r + 1u) * (size_t)lda_bytes;
        const uint8_t* a2 = A + (size_t)(r + 2u) * (size_t)lda_bytes;
        const uint8_t* a3 = A + (size_t)(r + 3u) * (size_t)lda_bytes;
        uint32_t c = 0u;
        for (; c + 6u <= vn; c += 6u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            const uint8_t* b2 = B + (size_t)(c + 2u) * (size_t)ldb_bytes;
            const uint8_t* b3 = B + (size_t)(c + 3u) * (size_t)ldb_bytes;
            const uint8_t* b4 = B + (size_t)(c + 4u) * (size_t)ldb_bytes;
            const uint8_t* b5 = B + (size_t)(c + 5u) * (size_t)ldb_bytes;
            __m512 z = _mm512_setzero_ps();
            __m512 c00 = z, c01 = z, c02 = z, c03 = z, c04 = z, c05 = z;
            __m512 c10 = z, c11 = z, c12 = z, c13 = z, c14 = z, c15 = z;
            __m512 c20 = z, c21 = z, c22 = z, c23 = z, c24 = z, c25 = z;
            __m512 c30 = z, c31 = z, c32 = z, c33 = z, c34 = z, c35 = z;
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                __m512 av0 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a0 + kb)));
                __m512 av1 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a1 + kb)));
                __m512 av2 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a2 + kb)));
                __m512 av3 = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a3 + kb)));
                __m512 bv;
                bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b0 + kb))); c00 = _mm512_fmadd_ps(av0, bv, c00); c10 = _mm512_fmadd_ps(av1, bv, c10); c20 = _mm512_fmadd_ps(av2, bv, c20); c30 = _mm512_fmadd_ps(av3, bv, c30);
                bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b1 + kb))); c01 = _mm512_fmadd_ps(av0, bv, c01); c11 = _mm512_fmadd_ps(av1, bv, c11); c21 = _mm512_fmadd_ps(av2, bv, c21); c31 = _mm512_fmadd_ps(av3, bv, c31);
                bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b2 + kb))); c02 = _mm512_fmadd_ps(av0, bv, c02); c12 = _mm512_fmadd_ps(av1, bv, c12); c22 = _mm512_fmadd_ps(av2, bv, c22); c32 = _mm512_fmadd_ps(av3, bv, c32);
                bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b3 + kb))); c03 = _mm512_fmadd_ps(av0, bv, c03); c13 = _mm512_fmadd_ps(av1, bv, c13); c23 = _mm512_fmadd_ps(av2, bv, c23); c33 = _mm512_fmadd_ps(av3, bv, c33);
                bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b4 + kb))); c04 = _mm512_fmadd_ps(av0, bv, c04); c14 = _mm512_fmadd_ps(av1, bv, c14); c24 = _mm512_fmadd_ps(av2, bv, c24); c34 = _mm512_fmadd_ps(av3, bv, c34);
                bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b5 + kb))); c05 = _mm512_fmadd_ps(av0, bv, c05); c15 = _mm512_fmadd_ps(av1, bv, c15); c25 = _mm512_fmadd_ps(av2, bv, c25); c35 = _mm512_fmadd_ps(av3, bv, c35);
            }
            float t00 = _mm512_reduce_add_ps(c00), t01 = _mm512_reduce_add_ps(c01), t02 = _mm512_reduce_add_ps(c02), t03 = _mm512_reduce_add_ps(c03), t04 = _mm512_reduce_add_ps(c04), t05 = _mm512_reduce_add_ps(c05);
            float t10 = _mm512_reduce_add_ps(c10), t11 = _mm512_reduce_add_ps(c11), t12 = _mm512_reduce_add_ps(c12), t13 = _mm512_reduce_add_ps(c13), t14 = _mm512_reduce_add_ps(c14), t15 = _mm512_reduce_add_ps(c15);
            float t20 = _mm512_reduce_add_ps(c20), t21 = _mm512_reduce_add_ps(c21), t22 = _mm512_reduce_add_ps(c22), t23 = _mm512_reduce_add_ps(c23), t24 = _mm512_reduce_add_ps(c24), t25 = _mm512_reduce_add_ps(c25);
            float t30 = _mm512_reduce_add_ps(c30), t31 = _mm512_reduce_add_ps(c31), t32 = _mm512_reduce_add_ps(c32), t33 = _mm512_reduce_add_ps(c33), t34 = _mm512_reduce_add_ps(c34), t35 = _mm512_reduce_add_ps(c35);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3, hb4, hb5;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); memcpy(&hb1, b1 + kb, 2u); memcpy(&hb2, b2 + kb, 2u);
                memcpy(&hb3, b3 + kb, 2u); memcpy(&hb4, b4 + kb, 2u); memcpy(&hb5, b5 + kb, 2u);
                float x0 = seismic_f16_to_f32_scalar(ha0), x1 = seismic_f16_to_f32_scalar(ha1), x2 = seismic_f16_to_f32_scalar(ha2), x3 = seismic_f16_to_f32_scalar(ha3);
                float y0 = seismic_f16_to_f32_scalar(hb0), y1 = seismic_f16_to_f32_scalar(hb1), y2 = seismic_f16_to_f32_scalar(hb2);
                float y3 = seismic_f16_to_f32_scalar(hb3), y4 = seismic_f16_to_f32_scalar(hb4), y5 = seismic_f16_to_f32_scalar(hb5);
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01); t02 = fmaf(x0, y2, t02); t03 = fmaf(x0, y3, t03); t04 = fmaf(x0, y4, t04); t05 = fmaf(x0, y5, t05);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11); t12 = fmaf(x1, y2, t12); t13 = fmaf(x1, y3, t13); t14 = fmaf(x1, y4, t14); t15 = fmaf(x1, y5, t15);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21); t22 = fmaf(x2, y2, t22); t23 = fmaf(x2, y3, t23); t24 = fmaf(x2, y4, t24); t25 = fmaf(x2, y5, t25);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31); t32 = fmaf(x3, y2, t32); t33 = fmaf(x3, y3, t33); t34 = fmaf(x3, y4, t34); t35 = fmaf(x3, y5, t35);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01; C[(r + 0u) * nr_pad + c + 2u] += t02; C[(r + 0u) * nr_pad + c + 3u] += t03; C[(r + 0u) * nr_pad + c + 4u] += t04; C[(r + 0u) * nr_pad + c + 5u] += t05;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11; C[(r + 1u) * nr_pad + c + 2u] += t12; C[(r + 1u) * nr_pad + c + 3u] += t13; C[(r + 1u) * nr_pad + c + 4u] += t14; C[(r + 1u) * nr_pad + c + 5u] += t15;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21; C[(r + 2u) * nr_pad + c + 2u] += t22; C[(r + 2u) * nr_pad + c + 3u] += t23; C[(r + 2u) * nr_pad + c + 4u] += t24; C[(r + 2u) * nr_pad + c + 5u] += t25;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31; C[(r + 3u) * nr_pad + c + 2u] += t32; C[(r + 3u) * nr_pad + c + 3u] += t33; C[(r + 3u) * nr_pad + c + 4u] += t34; C[(r + 3u) * nr_pad + c + 5u] += t35;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m512 z = _mm512_setzero_ps();
            __m512 c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                __m512 bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b0 + kb)));
                c0 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a0 + kb))), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a1 + kb))), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a2 + kb))), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a3 + kb))), bv, c3);
            }
            float t0 = _mm512_reduce_add_ps(c0), t1 = _mm512_reduce_add_ps(c1);
            float t2 = _mm512_reduce_add_ps(c2), t3 = _mm512_reduce_add_ps(c3);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); float bv = seismic_f16_to_f32_scalar(hb0);
                t0 = fmaf(seismic_f16_to_f32_scalar(ha0), bv, t0); t1 = fmaf(seismic_f16_to_f32_scalar(ha1), bv, t1);
                t2 = fmaf(seismic_f16_to_f32_scalar(ha2), bv, t2); t3 = fmaf(seismic_f16_to_f32_scalar(ha3), bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1;
            C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m512 acc = _mm512_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                acc = _mm512_fmadd_ps(
                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(a0 + kb))),
                    _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(b0 + kb))),
                    acc
                );
            }
            float t = _mm512_reduce_add_ps(acc);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), t);
            }
            C[r * nr_pad + c] += t;
        }
    }
#elif defined(SEISMIC_AVX2) && defined(__FMA__) && defined(__F16C__)
    (void)streaming;
    uint32_t r = 0u;
    for (; r + 4u <= vm; r += 4u) {
        const uint8_t* a0 = A + (size_t)(r + 0u) * (size_t)lda_bytes;
        const uint8_t* a1 = A + (size_t)(r + 1u) * (size_t)lda_bytes;
        const uint8_t* a2 = A + (size_t)(r + 2u) * (size_t)lda_bytes;
        const uint8_t* a3 = A + (size_t)(r + 3u) * (size_t)lda_bytes;
        uint32_t c = 0u;
        for (; c + 2u <= vn; c += 2u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            __m256 z = _mm256_setzero_ps();
            __m256 c00 = z, c01 = z, c10 = z, c11 = z, c20 = z, c21 = z, c30 = z, c31 = z;
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                size_t kb = (size_t)kk * 2u;
                __m256 av0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a0 + kb)));
                __m256 av1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a1 + kb)));
                __m256 av2 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a2 + kb)));
                __m256 av3 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a3 + kb)));
                __m256 bv;
                bv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b0 + kb))); c00 = _mm256_fmadd_ps(av0, bv, c00); c10 = _mm256_fmadd_ps(av1, bv, c10); c20 = _mm256_fmadd_ps(av2, bv, c20); c30 = _mm256_fmadd_ps(av3, bv, c30);
                bv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b1 + kb))); c01 = _mm256_fmadd_ps(av0, bv, c01); c11 = _mm256_fmadd_ps(av1, bv, c11); c21 = _mm256_fmadd_ps(av2, bv, c21); c31 = _mm256_fmadd_ps(av3, bv, c31);
            }
            float t00 = seismic_hsum_avx2_ps(c00), t01 = seismic_hsum_avx2_ps(c01);
            float t10 = seismic_hsum_avx2_ps(c10), t11 = seismic_hsum_avx2_ps(c11);
            float t20 = seismic_hsum_avx2_ps(c20), t21 = seismic_hsum_avx2_ps(c21);
            float t30 = seismic_hsum_avx2_ps(c30), t31 = seismic_hsum_avx2_ps(c31);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0, hb1;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); memcpy(&hb1, b1 + kb, 2u);
                float x0 = seismic_f16_to_f32_scalar(ha0), x1 = seismic_f16_to_f32_scalar(ha1), x2 = seismic_f16_to_f32_scalar(ha2), x3 = seismic_f16_to_f32_scalar(ha3);
                float y0 = seismic_f16_to_f32_scalar(hb0), y1 = seismic_f16_to_f32_scalar(hb1);
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m256 z = _mm256_setzero_ps();
            __m256 c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                size_t kb = (size_t)kk * 2u;
                __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b0 + kb)));
                c0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a0 + kb))), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a1 + kb))), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a2 + kb))), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a3 + kb))), bv, c3);
            }
            float t0 = seismic_hsum_avx2_ps(c0), t1 = seismic_hsum_avx2_ps(c1);
            float t2 = seismic_hsum_avx2_ps(c2), t3 = seismic_hsum_avx2_ps(c3);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); float bv = seismic_f16_to_f32_scalar(hb0);
                t0 = fmaf(seismic_f16_to_f32_scalar(ha0), bv, t0); t1 = fmaf(seismic_f16_to_f32_scalar(ha1), bv, t1);
                t2 = fmaf(seismic_f16_to_f32_scalar(ha2), bv, t2); t3 = fmaf(seismic_f16_to_f32_scalar(ha3), bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1;
            C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m256 acc = _mm256_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                size_t kb = (size_t)kk * 2u;
                acc = _mm256_fmadd_ps(
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(a0 + kb))),
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(b0 + kb))),
                    acc
                );
            }
            float t = seismic_hsum_avx2_ps(acc);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), t);
            }
            C[r * nr_pad + c] += t;
        }
    }
#elif defined(SEISMIC_NEON)
    (void)streaming;
    uint32_t r = 0u;
    for (; r + 4u <= vm; r += 4u) {
        const uint8_t* a0 = A + (size_t)(r + 0u) * (size_t)lda_bytes;
        const uint8_t* a1 = A + (size_t)(r + 1u) * (size_t)lda_bytes;
        const uint8_t* a2 = A + (size_t)(r + 2u) * (size_t)lda_bytes;
        const uint8_t* a3 = A + (size_t)(r + 3u) * (size_t)lda_bytes;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            const uint8_t* b2 = B + (size_t)(c + 2u) * (size_t)ldb_bytes;
            const uint8_t* b3 = B + (size_t)(c + 3u) * (size_t)ldb_bytes;
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t c00 = z, c01 = z, c02 = z, c03 = z;
            float32x4_t c10 = z, c11 = z, c12 = z, c13 = z;
            float32x4_t c20 = z, c21 = z, c22 = z, c23 = z;
            float32x4_t c30 = z, c31 = z, c32 = z, c33 = z;
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                size_t kb = (size_t)kk * 2u;
                float32x4_t av0 = seismic_neon_load_f16x4(a0 + kb);
                float32x4_t av1 = seismic_neon_load_f16x4(a1 + kb);
                float32x4_t av2 = seismic_neon_load_f16x4(a2 + kb);
                float32x4_t av3 = seismic_neon_load_f16x4(a3 + kb);
                float32x4_t bv;
                bv = seismic_neon_load_f16x4(b0 + kb); c00 = vfmaq_f32(c00, av0, bv); c10 = vfmaq_f32(c10, av1, bv); c20 = vfmaq_f32(c20, av2, bv); c30 = vfmaq_f32(c30, av3, bv);
                bv = seismic_neon_load_f16x4(b1 + kb); c01 = vfmaq_f32(c01, av0, bv); c11 = vfmaq_f32(c11, av1, bv); c21 = vfmaq_f32(c21, av2, bv); c31 = vfmaq_f32(c31, av3, bv);
                bv = seismic_neon_load_f16x4(b2 + kb); c02 = vfmaq_f32(c02, av0, bv); c12 = vfmaq_f32(c12, av1, bv); c22 = vfmaq_f32(c22, av2, bv); c32 = vfmaq_f32(c32, av3, bv);
                bv = seismic_neon_load_f16x4(b3 + kb); c03 = vfmaq_f32(c03, av0, bv); c13 = vfmaq_f32(c13, av1, bv); c23 = vfmaq_f32(c23, av2, bv); c33 = vfmaq_f32(c33, av3, bv);
            }
            float t00 = vaddvq_f32(c00), t01 = vaddvq_f32(c01), t02 = vaddvq_f32(c02), t03 = vaddvq_f32(c03);
            float t10 = vaddvq_f32(c10), t11 = vaddvq_f32(c11), t12 = vaddvq_f32(c12), t13 = vaddvq_f32(c13);
            float t20 = vaddvq_f32(c20), t21 = vaddvq_f32(c21), t22 = vaddvq_f32(c22), t23 = vaddvq_f32(c23);
            float t30 = vaddvq_f32(c30), t31 = vaddvq_f32(c31), t32 = vaddvq_f32(c32), t33 = vaddvq_f32(c33);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); memcpy(&hb1, b1 + kb, 2u); memcpy(&hb2, b2 + kb, 2u); memcpy(&hb3, b3 + kb, 2u);
                float x0 = seismic_f16_to_f32_scalar(ha0), x1 = seismic_f16_to_f32_scalar(ha1), x2 = seismic_f16_to_f32_scalar(ha2), x3 = seismic_f16_to_f32_scalar(ha3);
                float y0 = seismic_f16_to_f32_scalar(hb0), y1 = seismic_f16_to_f32_scalar(hb1), y2 = seismic_f16_to_f32_scalar(hb2), y3 = seismic_f16_to_f32_scalar(hb3);
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01); t02 = fmaf(x0, y2, t02); t03 = fmaf(x0, y3, t03);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11); t12 = fmaf(x1, y2, t12); t13 = fmaf(x1, y3, t13);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21); t22 = fmaf(x2, y2, t22); t23 = fmaf(x2, y3, t23);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31); t32 = fmaf(x3, y2, t32); t33 = fmaf(x3, y3, t33);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01; C[(r + 0u) * nr_pad + c + 2u] += t02; C[(r + 0u) * nr_pad + c + 3u] += t03;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11; C[(r + 1u) * nr_pad + c + 2u] += t12; C[(r + 1u) * nr_pad + c + 3u] += t13;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21; C[(r + 2u) * nr_pad + c + 2u] += t22; C[(r + 2u) * nr_pad + c + 3u] += t23;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31; C[(r + 3u) * nr_pad + c + 2u] += t32; C[(r + 3u) * nr_pad + c + 3u] += t33;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                size_t kb = (size_t)kk * 2u;
                float32x4_t bv = seismic_neon_load_f16x4(b0 + kb);
                c0 = vfmaq_f32(c0, seismic_neon_load_f16x4(a0 + kb), bv);
                c1 = vfmaq_f32(c1, seismic_neon_load_f16x4(a1 + kb), bv);
                c2 = vfmaq_f32(c2, seismic_neon_load_f16x4(a2 + kb), bv);
                c3 = vfmaq_f32(c3, seismic_neon_load_f16x4(a3 + kb), bv);
            }
            float t0 = vaddvq_f32(c0), t1 = vaddvq_f32(c1), t2 = vaddvq_f32(c2), t3 = vaddvq_f32(c3);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); float bv = seismic_f16_to_f32_scalar(hb0);
                t0 = fmaf(seismic_f16_to_f32_scalar(ha0), bv, t0); t1 = fmaf(seismic_f16_to_f32_scalar(ha1), bv, t1);
                t2 = fmaf(seismic_f16_to_f32_scalar(ha2), bv, t2); t3 = fmaf(seismic_f16_to_f32_scalar(ha3), bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1;
            C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                size_t kb = (size_t)kk * 2u;
                acc = vfmaq_f32(acc, seismic_neon_load_f16x4(a0 + kb), seismic_neon_load_f16x4(b0 + kb));
            }
            float t = vaddvq_f32(acc);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), t);
            }
            C[r * nr_pad + c] += t;
        }
    }
#else
    (void)streaming;
    for (uint32_t r = 0u; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                acc = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#endif
}

/* 2D register-tiled F16 MMA step: C[vm, vn] += F16(A[vm, vk]) * F16(B[vk, vn]) */
static inline void seismic_mma_step_f16_nn(
    float* __restrict C,
    uint32_t nr_pad,
    const uint8_t* __restrict A,
    uint32_t lda_bytes,
    const uint8_t* __restrict B,
    uint32_t ldb_bytes,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512)
    uint32_t c = 0u;
    for (; c + 16u <= vn; c += 16u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m512 c0 = _mm512_loadu_ps(C + (r + 0u) * nr_pad + c);
            __m512 c1 = _mm512_loadu_ps(C + (r + 1u) * nr_pad + c);
            __m512 c2 = _mm512_loadu_ps(C + (r + 2u) * nr_pad + c);
            __m512 c3 = _mm512_loadu_ps(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m512 bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u)));
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, A + (size_t)(r + 0u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h1, A + (size_t)(r + 1u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h2, A + (size_t)(r + 2u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h3, A + (size_t)(r + 3u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_f16_to_f32_scalar(h0)), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_f16_to_f32_scalar(h1)), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_f16_to_f32_scalar(h2)), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_f16_to_f32_scalar(h3)), bv, c3);
            }
            _mm512_storeu_ps(C + (r + 0u) * nr_pad + c, c0);
            _mm512_storeu_ps(C + (r + 1u) * nr_pad + c, c1);
            _mm512_storeu_ps(C + (r + 2u) * nr_pad + c, c2);
            _mm512_storeu_ps(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            __m512 c0 = _mm512_loadu_ps(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t h0; memcpy(&h0, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                __m512 bv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u)));
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_f16_to_f32_scalar(h0)), bv, c0);
            }
            _mm512_storeu_ps(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&bh, B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u, 2u);
                acc = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#elif defined(SEISMIC_AVX2) && defined(__FMA__) && defined(__F16C__)
    uint32_t c = 0u;
    for (; c + 8u <= vn; c += 8u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m256 c0 = _mm256_loadu_ps(C + (r + 0u) * nr_pad + c);
            __m256 c1 = _mm256_loadu_ps(C + (r + 1u) * nr_pad + c);
            __m256 c2 = _mm256_loadu_ps(C + (r + 2u) * nr_pad + c);
            __m256 c3 = _mm256_loadu_ps(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u)));
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, A + (size_t)(r + 0u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h1, A + (size_t)(r + 1u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h2, A + (size_t)(r + 2u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h3, A + (size_t)(r + 3u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_f16_to_f32_scalar(h0)), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_f16_to_f32_scalar(h1)), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_f16_to_f32_scalar(h2)), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_f16_to_f32_scalar(h3)), bv, c3);
            }
            _mm256_storeu_ps(C + (r + 0u) * nr_pad + c, c0);
            _mm256_storeu_ps(C + (r + 1u) * nr_pad + c, c1);
            _mm256_storeu_ps(C + (r + 2u) * nr_pad + c, c2);
            _mm256_storeu_ps(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            __m256 c0 = _mm256_loadu_ps(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t h0; memcpy(&h0, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u)));
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_f16_to_f32_scalar(h0)), bv, c0);
            }
            _mm256_storeu_ps(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&bh, B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u, 2u);
                acc = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#elif defined(SEISMIC_NEON)
    uint32_t c = 0u;
    for (; c + 4u <= vn; c += 4u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            float32x4_t c0 = vld1q_f32(C + (r + 0u) * nr_pad + c);
            float32x4_t c1 = vld1q_f32(C + (r + 1u) * nr_pad + c);
            float32x4_t c2 = vld1q_f32(C + (r + 2u) * nr_pad + c);
            float32x4_t c3 = vld1q_f32(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                float32x4_t bv = seismic_neon_load_f16x4(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u);
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, A + (size_t)(r + 0u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h1, A + (size_t)(r + 1u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h2, A + (size_t)(r + 2u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h3, A + (size_t)(r + 3u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = vfmaq_f32(c0, bv, vdupq_n_f32(seismic_f16_to_f32_scalar(h0)));
                c1 = vfmaq_f32(c1, bv, vdupq_n_f32(seismic_f16_to_f32_scalar(h1)));
                c2 = vfmaq_f32(c2, bv, vdupq_n_f32(seismic_f16_to_f32_scalar(h2)));
                c3 = vfmaq_f32(c3, bv, vdupq_n_f32(seismic_f16_to_f32_scalar(h3)));
            }
            vst1q_f32(C + (r + 0u) * nr_pad + c, c0);
            vst1q_f32(C + (r + 1u) * nr_pad + c, c1);
            vst1q_f32(C + (r + 2u) * nr_pad + c, c2);
            vst1q_f32(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            float32x4_t c0 = vld1q_f32(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t h0; memcpy(&h0, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = vfmaq_f32(c0, seismic_neon_load_f16x4(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u), vdupq_n_f32(seismic_f16_to_f32_scalar(h0)));
            }
            vst1q_f32(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&bh, B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u, 2u);
                acc = fmaf(seismic_f16_to_f32_scalar(ah), seismic_f16_to_f32_scalar(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#else
    for (uint32_t r = 0u; r < vm; ++r) {
        for (uint32_t kk = 0u; kk < vk; ++kk) {
            uint16_t ah; memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
            float av = seismic_f16_to_f32_scalar(ah);
            const uint8_t* brow = B + (size_t)kk * (size_t)ldb_bytes;
            for (uint32_t c = 0u; c < vn; ++c) {
                uint16_t bh; memcpy(&bh, brow + (size_t)c * 2u, 2u);
                C[r * nr_pad + c] = fmaf(av, seismic_f16_to_f32_scalar(bh), C[r * nr_pad + c]);
            }
        }
    }
#endif
}

/* 2D register-tiled BF16 MMA step: C[vm, vn] += BF16(A[vm, vk]) * BF16(B^T[vn, vk]) */
static inline void seismic_mma_step_bf16_nt(
    float* __restrict C,
    uint32_t nr_pad,
    const uint8_t* __restrict A,
    uint32_t lda_bytes,
    const uint8_t* __restrict B,
    uint32_t ldb_bytes,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk,
    int streaming
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512)
    (void)streaming;
    uint32_t r = 0u;
    if (vm == 1u) {
        const uint8_t* a0 = A;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            const uint8_t* b2 = B + (size_t)(c + 2u) * (size_t)ldb_bytes;
            const uint8_t* b3 = B + (size_t)(c + 3u) * (size_t)ldb_bytes;
            __m512 z = _mm512_setzero_ps();
            __m512 s00 = z, s01 = z, s10 = z, s11 = z;
            __m512 s20 = z, s21 = z, s30 = z, s31 = z;
            uint32_t kk = 0u;
#if defined(SEISMIC_AVX512_BF16)
            for (; kk + 64u <= vk; kk += 64u) {
                if (streaming) {
                    __builtin_prefetch(b0 + (size_t)kk * 2u + 256u, 0, 0);
                    __builtin_prefetch(b1 + (size_t)kk * 2u + 256u, 0, 0);
                    __builtin_prefetch(b2 + (size_t)kk * 2u + 256u, 0, 0);
                    __builtin_prefetch(b3 + (size_t)kk * 2u + 256u, 0, 0);
                }
                __m512bh xv0 = seismic_loadu_bf16x32(a0 + (size_t)kk * 2u);
                __m512bh xv1 = seismic_loadu_bf16x32(a0 + (size_t)(kk + 32u) * 2u);
                s00 = _mm512_dpbf16_ps(s00, xv0, seismic_loadu_bf16x32(b0 + (size_t)kk * 2u));
                s01 = _mm512_dpbf16_ps(s01, xv1, seismic_loadu_bf16x32(b0 + (size_t)(kk + 32u) * 2u));
                s10 = _mm512_dpbf16_ps(s10, xv0, seismic_loadu_bf16x32(b1 + (size_t)kk * 2u));
                s11 = _mm512_dpbf16_ps(s11, xv1, seismic_loadu_bf16x32(b1 + (size_t)(kk + 32u) * 2u));
                s20 = _mm512_dpbf16_ps(s20, xv0, seismic_loadu_bf16x32(b2 + (size_t)kk * 2u));
                s21 = _mm512_dpbf16_ps(s21, xv1, seismic_loadu_bf16x32(b2 + (size_t)(kk + 32u) * 2u));
                s30 = _mm512_dpbf16_ps(s30, xv0, seismic_loadu_bf16x32(b3 + (size_t)kk * 2u));
                s31 = _mm512_dpbf16_ps(s31, xv1, seismic_loadu_bf16x32(b3 + (size_t)(kk + 32u) * 2u));
            }
            for (; kk + 32u <= vk; kk += 32u) {
                __m512bh xv0 = seismic_loadu_bf16x32(a0 + (size_t)kk * 2u);
                s00 = _mm512_dpbf16_ps(s00, xv0, seismic_loadu_bf16x32(b0 + (size_t)kk * 2u));
                s10 = _mm512_dpbf16_ps(s10, xv0, seismic_loadu_bf16x32(b1 + (size_t)kk * 2u));
                s20 = _mm512_dpbf16_ps(s20, xv0, seismic_loadu_bf16x32(b2 + (size_t)kk * 2u));
                s30 = _mm512_dpbf16_ps(s30, xv0, seismic_loadu_bf16x32(b3 + (size_t)kk * 2u));
            }
#endif
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                __m512 xv0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a0 + kb))), 16));
                s00 = _mm512_fmadd_ps(xv0, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b0 + kb))), 16)), s00);
                s10 = _mm512_fmadd_ps(xv0, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b1 + kb))), 16)), s10);
                s20 = _mm512_fmadd_ps(xv0, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b2 + kb))), 16)), s20);
                s30 = _mm512_fmadd_ps(xv0, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b3 + kb))), 16)), s30);
            }
            float t0 = _mm512_reduce_add_ps(_mm512_add_ps(s00, s01));
            float t1 = _mm512_reduce_add_ps(_mm512_add_ps(s10, s11));
            float t2 = _mm512_reduce_add_ps(_mm512_add_ps(s20, s21));
            float t3 = _mm512_reduce_add_ps(_mm512_add_ps(s30, s31));
            for (; kk < vk; ++kk) {
                uint16_t ah, h0, h1, h2, h3;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ah, a0 + kb, 2u); float xv = seismic_bf16_to_f32(ah);
                memcpy(&h0, b0 + kb, 2u); memcpy(&h1, b1 + kb, 2u); memcpy(&h2, b2 + kb, 2u); memcpy(&h3, b3 + kb, 2u);
                t0 = fmaf(xv, seismic_bf16_to_f32(h0), t0); t1 = fmaf(xv, seismic_bf16_to_f32(h1), t1);
                t2 = fmaf(xv, seismic_bf16_to_f32(h2), t2); t3 = fmaf(xv, seismic_bf16_to_f32(h3), t3);
            }
            C[c + 0u] += t0; C[c + 1u] += t1; C[c + 2u] += t2; C[c + 3u] += t3;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m512 s0 = _mm512_setzero_ps();
            uint32_t kk = 0u;
#if defined(SEISMIC_AVX512_BF16)
            for (; kk + 32u <= vk; kk += 32u) {
                s0 = _mm512_dpbf16_ps(s0, seismic_loadu_bf16x32(a0 + (size_t)kk * 2u), seismic_loadu_bf16x32(b0 + (size_t)kk * 2u));
            }
#endif
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                s0 = _mm512_fmadd_ps(
                    _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a0 + kb))), 16)),
                    _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b0 + kb))), 16)),
                    s0
                );
            }
            float t = _mm512_reduce_add_ps(s0);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), t);
            }
            C[c] += t;
        }
        return;
    }
    for (; r + 4u <= vm; r += 4u) {
        const uint8_t* a0 = A + (size_t)(r + 0u) * (size_t)lda_bytes;
        const uint8_t* a1 = A + (size_t)(r + 1u) * (size_t)lda_bytes;
        const uint8_t* a2 = A + (size_t)(r + 2u) * (size_t)lda_bytes;
        const uint8_t* a3 = A + (size_t)(r + 3u) * (size_t)lda_bytes;
        uint32_t c = 0u;
        for (; c + 6u <= vn; c += 6u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            const uint8_t* b2 = B + (size_t)(c + 2u) * (size_t)ldb_bytes;
            const uint8_t* b3 = B + (size_t)(c + 3u) * (size_t)ldb_bytes;
            const uint8_t* b4 = B + (size_t)(c + 4u) * (size_t)ldb_bytes;
            const uint8_t* b5 = B + (size_t)(c + 5u) * (size_t)ldb_bytes;
            __m512 z = _mm512_setzero_ps();
            __m512 c00 = z, c01 = z, c02 = z, c03 = z, c04 = z, c05 = z;
            __m512 c10 = z, c11 = z, c12 = z, c13 = z, c14 = z, c15 = z;
            __m512 c20 = z, c21 = z, c22 = z, c23 = z, c24 = z, c25 = z;
            __m512 c30 = z, c31 = z, c32 = z, c33 = z, c34 = z, c35 = z;
            uint32_t kk = 0u;
#if defined(SEISMIC_AVX512_BF16)
            for (; kk + 32u <= vk; kk += 32u) {
                size_t kb = (size_t)kk * 2u;
                __m512bh av0 = seismic_loadu_bf16x32(a0 + kb);
                __m512bh av1 = seismic_loadu_bf16x32(a1 + kb);
                __m512bh av2 = seismic_loadu_bf16x32(a2 + kb);
                __m512bh av3 = seismic_loadu_bf16x32(a3 + kb);
                __m512bh bv;
                bv = seismic_loadu_bf16x32(b0 + kb); c00 = _mm512_dpbf16_ps(c00, av0, bv); c10 = _mm512_dpbf16_ps(c10, av1, bv); c20 = _mm512_dpbf16_ps(c20, av2, bv); c30 = _mm512_dpbf16_ps(c30, av3, bv);
                bv = seismic_loadu_bf16x32(b1 + kb); c01 = _mm512_dpbf16_ps(c01, av0, bv); c11 = _mm512_dpbf16_ps(c11, av1, bv); c21 = _mm512_dpbf16_ps(c21, av2, bv); c31 = _mm512_dpbf16_ps(c31, av3, bv);
                bv = seismic_loadu_bf16x32(b2 + kb); c02 = _mm512_dpbf16_ps(c02, av0, bv); c12 = _mm512_dpbf16_ps(c12, av1, bv); c22 = _mm512_dpbf16_ps(c22, av2, bv); c32 = _mm512_dpbf16_ps(c32, av3, bv);
                bv = seismic_loadu_bf16x32(b3 + kb); c03 = _mm512_dpbf16_ps(c03, av0, bv); c13 = _mm512_dpbf16_ps(c13, av1, bv); c23 = _mm512_dpbf16_ps(c23, av2, bv); c33 = _mm512_dpbf16_ps(c33, av3, bv);
                bv = seismic_loadu_bf16x32(b4 + kb); c04 = _mm512_dpbf16_ps(c04, av0, bv); c14 = _mm512_dpbf16_ps(c14, av1, bv); c24 = _mm512_dpbf16_ps(c24, av2, bv); c34 = _mm512_dpbf16_ps(c34, av3, bv);
                bv = seismic_loadu_bf16x32(b5 + kb); c05 = _mm512_dpbf16_ps(c05, av0, bv); c15 = _mm512_dpbf16_ps(c15, av1, bv); c25 = _mm512_dpbf16_ps(c25, av2, bv); c35 = _mm512_dpbf16_ps(c35, av3, bv);
            }
#endif
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                __m512 av0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a0 + kb))), 16));
                __m512 av1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a1 + kb))), 16));
                __m512 av2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a2 + kb))), 16));
                __m512 av3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a3 + kb))), 16));
                __m512 bv;
                bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b0 + kb))), 16)); c00 = _mm512_fmadd_ps(av0, bv, c00); c10 = _mm512_fmadd_ps(av1, bv, c10); c20 = _mm512_fmadd_ps(av2, bv, c20); c30 = _mm512_fmadd_ps(av3, bv, c30);
                bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b1 + kb))), 16)); c01 = _mm512_fmadd_ps(av0, bv, c01); c11 = _mm512_fmadd_ps(av1, bv, c11); c21 = _mm512_fmadd_ps(av2, bv, c21); c31 = _mm512_fmadd_ps(av3, bv, c31);
                bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b2 + kb))), 16)); c02 = _mm512_fmadd_ps(av0, bv, c02); c12 = _mm512_fmadd_ps(av1, bv, c12); c22 = _mm512_fmadd_ps(av2, bv, c22); c32 = _mm512_fmadd_ps(av3, bv, c32);
                bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b3 + kb))), 16)); c03 = _mm512_fmadd_ps(av0, bv, c03); c13 = _mm512_fmadd_ps(av1, bv, c13); c23 = _mm512_fmadd_ps(av2, bv, c23); c33 = _mm512_fmadd_ps(av3, bv, c33);
                bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b4 + kb))), 16)); c04 = _mm512_fmadd_ps(av0, bv, c04); c14 = _mm512_fmadd_ps(av1, bv, c14); c24 = _mm512_fmadd_ps(av2, bv, c24); c34 = _mm512_fmadd_ps(av3, bv, c34);
                bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b5 + kb))), 16)); c05 = _mm512_fmadd_ps(av0, bv, c05); c15 = _mm512_fmadd_ps(av1, bv, c15); c25 = _mm512_fmadd_ps(av2, bv, c25); c35 = _mm512_fmadd_ps(av3, bv, c35);
            }
            float t00 = _mm512_reduce_add_ps(c00), t01 = _mm512_reduce_add_ps(c01), t02 = _mm512_reduce_add_ps(c02), t03 = _mm512_reduce_add_ps(c03), t04 = _mm512_reduce_add_ps(c04), t05 = _mm512_reduce_add_ps(c05);
            float t10 = _mm512_reduce_add_ps(c10), t11 = _mm512_reduce_add_ps(c11), t12 = _mm512_reduce_add_ps(c12), t13 = _mm512_reduce_add_ps(c13), t14 = _mm512_reduce_add_ps(c14), t15 = _mm512_reduce_add_ps(c15);
            float t20 = _mm512_reduce_add_ps(c20), t21 = _mm512_reduce_add_ps(c21), t22 = _mm512_reduce_add_ps(c22), t23 = _mm512_reduce_add_ps(c23), t24 = _mm512_reduce_add_ps(c24), t25 = _mm512_reduce_add_ps(c25);
            float t30 = _mm512_reduce_add_ps(c30), t31 = _mm512_reduce_add_ps(c31), t32 = _mm512_reduce_add_ps(c32), t33 = _mm512_reduce_add_ps(c33), t34 = _mm512_reduce_add_ps(c34), t35 = _mm512_reduce_add_ps(c35);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3, hb4, hb5;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); memcpy(&hb1, b1 + kb, 2u); memcpy(&hb2, b2 + kb, 2u);
                memcpy(&hb3, b3 + kb, 2u); memcpy(&hb4, b4 + kb, 2u); memcpy(&hb5, b5 + kb, 2u);
                float x0 = seismic_bf16_to_f32(ha0), x1 = seismic_bf16_to_f32(ha1), x2 = seismic_bf16_to_f32(ha2), x3 = seismic_bf16_to_f32(ha3);
                float y0 = seismic_bf16_to_f32(hb0), y1 = seismic_bf16_to_f32(hb1), y2 = seismic_bf16_to_f32(hb2);
                float y3 = seismic_bf16_to_f32(hb3), y4 = seismic_bf16_to_f32(hb4), y5 = seismic_bf16_to_f32(hb5);
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01); t02 = fmaf(x0, y2, t02); t03 = fmaf(x0, y3, t03); t04 = fmaf(x0, y4, t04); t05 = fmaf(x0, y5, t05);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11); t12 = fmaf(x1, y2, t12); t13 = fmaf(x1, y3, t13); t14 = fmaf(x1, y4, t14); t15 = fmaf(x1, y5, t15);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21); t22 = fmaf(x2, y2, t22); t23 = fmaf(x2, y3, t23); t24 = fmaf(x2, y4, t24); t25 = fmaf(x2, y5, t25);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31); t32 = fmaf(x3, y2, t32); t33 = fmaf(x3, y3, t33); t34 = fmaf(x3, y4, t34); t35 = fmaf(x3, y5, t35);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01; C[(r + 0u) * nr_pad + c + 2u] += t02; C[(r + 0u) * nr_pad + c + 3u] += t03; C[(r + 0u) * nr_pad + c + 4u] += t04; C[(r + 0u) * nr_pad + c + 5u] += t05;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11; C[(r + 1u) * nr_pad + c + 2u] += t12; C[(r + 1u) * nr_pad + c + 3u] += t13; C[(r + 1u) * nr_pad + c + 4u] += t14; C[(r + 1u) * nr_pad + c + 5u] += t15;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21; C[(r + 2u) * nr_pad + c + 2u] += t22; C[(r + 2u) * nr_pad + c + 3u] += t23; C[(r + 2u) * nr_pad + c + 4u] += t24; C[(r + 2u) * nr_pad + c + 5u] += t25;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31; C[(r + 3u) * nr_pad + c + 2u] += t32; C[(r + 3u) * nr_pad + c + 3u] += t33; C[(r + 3u) * nr_pad + c + 4u] += t34; C[(r + 3u) * nr_pad + c + 5u] += t35;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m512 z = _mm512_setzero_ps();
            __m512 c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
#if defined(SEISMIC_AVX512_BF16)
            for (; kk + 32u <= vk; kk += 32u) {
                size_t kb = (size_t)kk * 2u;
                __m512bh bv = seismic_loadu_bf16x32(b0 + kb);
                c0 = _mm512_dpbf16_ps(c0, seismic_loadu_bf16x32(a0 + kb), bv);
                c1 = _mm512_dpbf16_ps(c1, seismic_loadu_bf16x32(a1 + kb), bv);
                c2 = _mm512_dpbf16_ps(c2, seismic_loadu_bf16x32(a2 + kb), bv);
                c3 = _mm512_dpbf16_ps(c3, seismic_loadu_bf16x32(a3 + kb), bv);
            }
#endif
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                __m512 bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b0 + kb))), 16));
                c0 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a0 + kb))), 16)), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a1 + kb))), 16)), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a2 + kb))), 16)), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a3 + kb))), 16)), bv, c3);
            }
            float t0 = _mm512_reduce_add_ps(c0), t1 = _mm512_reduce_add_ps(c1);
            float t2 = _mm512_reduce_add_ps(c2), t3 = _mm512_reduce_add_ps(c3);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); float bv = seismic_bf16_to_f32(hb0);
                t0 = fmaf(seismic_bf16_to_f32(ha0), bv, t0); t1 = fmaf(seismic_bf16_to_f32(ha1), bv, t1);
                t2 = fmaf(seismic_bf16_to_f32(ha2), bv, t2); t3 = fmaf(seismic_bf16_to_f32(ha3), bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1;
            C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m512 acc = _mm512_setzero_ps();
            uint32_t kk = 0u;
#if defined(SEISMIC_AVX512_BF16)
            for (; kk + 32u <= vk; kk += 32u) {
                acc = _mm512_dpbf16_ps(acc, seismic_loadu_bf16x32(a0 + (size_t)kk * 2u), seismic_loadu_bf16x32(b0 + (size_t)kk * 2u));
            }
#endif
            for (; kk + 16u <= vk; kk += 16u) {
                size_t kb = (size_t)kk * 2u;
                acc = _mm512_fmadd_ps(
                    _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(a0 + kb))), 16)),
                    _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(b0 + kb))), 16)),
                    acc
                );
            }
            float t = _mm512_reduce_add_ps(acc);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), t);
            }
            C[r * nr_pad + c] += t;
        }
    }
#elif defined(SEISMIC_AVX2) && defined(__FMA__)
    (void)streaming;
    uint32_t r = 0u;
    for (; r + 4u <= vm; r += 4u) {
        const uint8_t* a0 = A + (size_t)(r + 0u) * (size_t)lda_bytes;
        const uint8_t* a1 = A + (size_t)(r + 1u) * (size_t)lda_bytes;
        const uint8_t* a2 = A + (size_t)(r + 2u) * (size_t)lda_bytes;
        const uint8_t* a3 = A + (size_t)(r + 3u) * (size_t)lda_bytes;
        uint32_t c = 0u;
        for (; c + 2u <= vn; c += 2u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            __m256 z = _mm256_setzero_ps();
            __m256 c00 = z, c01 = z, c10 = z, c11 = z, c20 = z, c21 = z, c30 = z, c31 = z;
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                size_t kb = (size_t)kk * 2u;
                __m256 av0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a0 + kb))), 16));
                __m256 av1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a1 + kb))), 16));
                __m256 av2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a2 + kb))), 16));
                __m256 av3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a3 + kb))), 16));
                __m256 bv;
                bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(b0 + kb))), 16)); c00 = _mm256_fmadd_ps(av0, bv, c00); c10 = _mm256_fmadd_ps(av1, bv, c10); c20 = _mm256_fmadd_ps(av2, bv, c20); c30 = _mm256_fmadd_ps(av3, bv, c30);
                bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(b1 + kb))), 16)); c01 = _mm256_fmadd_ps(av0, bv, c01); c11 = _mm256_fmadd_ps(av1, bv, c11); c21 = _mm256_fmadd_ps(av2, bv, c21); c31 = _mm256_fmadd_ps(av3, bv, c31);
            }
            float t00 = seismic_hsum_avx2_ps(c00), t01 = seismic_hsum_avx2_ps(c01);
            float t10 = seismic_hsum_avx2_ps(c10), t11 = seismic_hsum_avx2_ps(c11);
            float t20 = seismic_hsum_avx2_ps(c20), t21 = seismic_hsum_avx2_ps(c21);
            float t30 = seismic_hsum_avx2_ps(c30), t31 = seismic_hsum_avx2_ps(c31);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0, hb1;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); memcpy(&hb1, b1 + kb, 2u);
                float x0 = seismic_bf16_to_f32(ha0), x1 = seismic_bf16_to_f32(ha1), x2 = seismic_bf16_to_f32(ha2), x3 = seismic_bf16_to_f32(ha3);
                float y0 = seismic_bf16_to_f32(hb0), y1 = seismic_bf16_to_f32(hb1);
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m256 z = _mm256_setzero_ps();
            __m256 c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                size_t kb = (size_t)kk * 2u;
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(b0 + kb))), 16));
                c0 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a0 + kb))), 16)), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a1 + kb))), 16)), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a2 + kb))), 16)), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a3 + kb))), 16)), bv, c3);
            }
            float t0 = seismic_hsum_avx2_ps(c0), t1 = seismic_hsum_avx2_ps(c1);
            float t2 = seismic_hsum_avx2_ps(c2), t3 = seismic_hsum_avx2_ps(c3);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); float bv = seismic_bf16_to_f32(hb0);
                t0 = fmaf(seismic_bf16_to_f32(ha0), bv, t0); t1 = fmaf(seismic_bf16_to_f32(ha1), bv, t1);
                t2 = fmaf(seismic_bf16_to_f32(ha2), bv, t2); t3 = fmaf(seismic_bf16_to_f32(ha3), bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1;
            C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            __m256 acc = _mm256_setzero_ps();
            uint32_t kk = 0u;
            for (; kk + 8u <= vk; kk += 8u) {
                size_t kb = (size_t)kk * 2u;
                acc = _mm256_fmadd_ps(
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(a0 + kb))), 16)),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(b0 + kb))), 16)),
                    acc
                );
            }
            float t = seismic_hsum_avx2_ps(acc);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), t);
            }
            C[r * nr_pad + c] += t;
        }
    }
#elif defined(SEISMIC_NEON)
    (void)streaming;
    uint32_t r = 0u;
    for (; r + 4u <= vm; r += 4u) {
        const uint8_t* a0 = A + (size_t)(r + 0u) * (size_t)lda_bytes;
        const uint8_t* a1 = A + (size_t)(r + 1u) * (size_t)lda_bytes;
        const uint8_t* a2 = A + (size_t)(r + 2u) * (size_t)lda_bytes;
        const uint8_t* a3 = A + (size_t)(r + 3u) * (size_t)lda_bytes;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            const uint8_t* b2 = B + (size_t)(c + 2u) * (size_t)ldb_bytes;
            const uint8_t* b3 = B + (size_t)(c + 3u) * (size_t)ldb_bytes;
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t c00 = z, c01 = z, c02 = z, c03 = z;
            float32x4_t c10 = z, c11 = z, c12 = z, c13 = z;
            float32x4_t c20 = z, c21 = z, c22 = z, c23 = z;
            float32x4_t c30 = z, c31 = z, c32 = z, c33 = z;
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                size_t kb = (size_t)kk * 2u;
                float32x4_t av0 = seismic_neon_load_bf16x4(a0 + kb);
                float32x4_t av1 = seismic_neon_load_bf16x4(a1 + kb);
                float32x4_t av2 = seismic_neon_load_bf16x4(a2 + kb);
                float32x4_t av3 = seismic_neon_load_bf16x4(a3 + kb);
                float32x4_t bv;
                bv = seismic_neon_load_bf16x4(b0 + kb); c00 = vfmaq_f32(c00, av0, bv); c10 = vfmaq_f32(c10, av1, bv); c20 = vfmaq_f32(c20, av2, bv); c30 = vfmaq_f32(c30, av3, bv);
                bv = seismic_neon_load_bf16x4(b1 + kb); c01 = vfmaq_f32(c01, av0, bv); c11 = vfmaq_f32(c11, av1, bv); c21 = vfmaq_f32(c21, av2, bv); c31 = vfmaq_f32(c31, av3, bv);
                bv = seismic_neon_load_bf16x4(b2 + kb); c02 = vfmaq_f32(c02, av0, bv); c12 = vfmaq_f32(c12, av1, bv); c22 = vfmaq_f32(c22, av2, bv); c32 = vfmaq_f32(c32, av3, bv);
                bv = seismic_neon_load_bf16x4(b3 + kb); c03 = vfmaq_f32(c03, av0, bv); c13 = vfmaq_f32(c13, av1, bv); c23 = vfmaq_f32(c23, av2, bv); c33 = vfmaq_f32(c33, av3, bv);
            }
            float t00 = vaddvq_f32(c00), t01 = vaddvq_f32(c01), t02 = vaddvq_f32(c02), t03 = vaddvq_f32(c03);
            float t10 = vaddvq_f32(c10), t11 = vaddvq_f32(c11), t12 = vaddvq_f32(c12), t13 = vaddvq_f32(c13);
            float t20 = vaddvq_f32(c20), t21 = vaddvq_f32(c21), t22 = vaddvq_f32(c22), t23 = vaddvq_f32(c23);
            float t30 = vaddvq_f32(c30), t31 = vaddvq_f32(c31), t32 = vaddvq_f32(c32), t33 = vaddvq_f32(c33);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); memcpy(&hb1, b1 + kb, 2u); memcpy(&hb2, b2 + kb, 2u); memcpy(&hb3, b3 + kb, 2u);
                float x0 = seismic_bf16_to_f32(ha0), x1 = seismic_bf16_to_f32(ha1), x2 = seismic_bf16_to_f32(ha2), x3 = seismic_bf16_to_f32(ha3);
                float y0 = seismic_bf16_to_f32(hb0), y1 = seismic_bf16_to_f32(hb1), y2 = seismic_bf16_to_f32(hb2), y3 = seismic_bf16_to_f32(hb3);
                t00 = fmaf(x0, y0, t00); t01 = fmaf(x0, y1, t01); t02 = fmaf(x0, y2, t02); t03 = fmaf(x0, y3, t03);
                t10 = fmaf(x1, y0, t10); t11 = fmaf(x1, y1, t11); t12 = fmaf(x1, y2, t12); t13 = fmaf(x1, y3, t13);
                t20 = fmaf(x2, y0, t20); t21 = fmaf(x2, y1, t21); t22 = fmaf(x2, y2, t22); t23 = fmaf(x2, y3, t23);
                t30 = fmaf(x3, y0, t30); t31 = fmaf(x3, y1, t31); t32 = fmaf(x3, y2, t32); t33 = fmaf(x3, y3, t33);
            }
            C[(r + 0u) * nr_pad + c + 0u] += t00; C[(r + 0u) * nr_pad + c + 1u] += t01; C[(r + 0u) * nr_pad + c + 2u] += t02; C[(r + 0u) * nr_pad + c + 3u] += t03;
            C[(r + 1u) * nr_pad + c + 0u] += t10; C[(r + 1u) * nr_pad + c + 1u] += t11; C[(r + 1u) * nr_pad + c + 2u] += t12; C[(r + 1u) * nr_pad + c + 3u] += t13;
            C[(r + 2u) * nr_pad + c + 0u] += t20; C[(r + 2u) * nr_pad + c + 1u] += t21; C[(r + 2u) * nr_pad + c + 2u] += t22; C[(r + 2u) * nr_pad + c + 3u] += t23;
            C[(r + 3u) * nr_pad + c + 0u] += t30; C[(r + 3u) * nr_pad + c + 1u] += t31; C[(r + 3u) * nr_pad + c + 2u] += t32; C[(r + 3u) * nr_pad + c + 3u] += t33;
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            float32x4_t z = vdupq_n_f32(0.0f);
            float32x4_t c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                size_t kb = (size_t)kk * 2u;
                float32x4_t bv = seismic_neon_load_bf16x4(b0 + kb);
                c0 = vfmaq_f32(c0, seismic_neon_load_bf16x4(a0 + kb), bv);
                c1 = vfmaq_f32(c1, seismic_neon_load_bf16x4(a1 + kb), bv);
                c2 = vfmaq_f32(c2, seismic_neon_load_bf16x4(a2 + kb), bv);
                c3 = vfmaq_f32(c3, seismic_neon_load_bf16x4(a3 + kb), bv);
            }
            float t0 = vaddvq_f32(c0), t1 = vaddvq_f32(c1), t2 = vaddvq_f32(c2), t3 = vaddvq_f32(c3);
            for (; kk < vk; ++kk) {
                uint16_t ha0, ha1, ha2, ha3, hb0;
                size_t kb = (size_t)kk * 2u;
                memcpy(&ha0, a0 + kb, 2u); memcpy(&ha1, a1 + kb, 2u); memcpy(&ha2, a2 + kb, 2u); memcpy(&ha3, a3 + kb, 2u);
                memcpy(&hb0, b0 + kb, 2u); float bv = seismic_bf16_to_f32(hb0);
                t0 = fmaf(seismic_bf16_to_f32(ha0), bv, t0); t1 = fmaf(seismic_bf16_to_f32(ha1), bv, t1);
                t2 = fmaf(seismic_bf16_to_f32(ha2), bv, t2); t3 = fmaf(seismic_bf16_to_f32(ha3), bv, t3);
            }
            C[(r + 0u) * nr_pad + c] += t0; C[(r + 1u) * nr_pad + c] += t1;
            C[(r + 2u) * nr_pad + c] += t2; C[(r + 3u) * nr_pad + c] += t3;
        }
    }
    for (; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t kk = 0u;
            for (; kk + 4u <= vk; kk += 4u) {
                size_t kb = (size_t)kk * 2u;
                acc = vfmaq_f32(acc, seismic_neon_load_bf16x4(a0 + kb), seismic_neon_load_bf16x4(b0 + kb));
            }
            float t = vaddvq_f32(acc);
            for (; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                t = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), t);
            }
            C[r * nr_pad + c] += t;
        }
    }
#else
    (void)streaming;
    for (uint32_t r = 0u; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, a0 + (size_t)kk * 2u, 2u); memcpy(&bh, b0 + (size_t)kk * 2u, 2u);
                acc = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#endif
}

/* 2D register-tiled BF16 MMA step: C[vm, vn] += BF16(A[vm, vk]) * BF16(B[vk, vn]) */
static inline void seismic_mma_step_bf16_nn(
    float* __restrict C,
    uint32_t nr_pad,
    const uint8_t* __restrict A,
    uint32_t lda_bytes,
    const uint8_t* __restrict B,
    uint32_t ldb_bytes,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512)
    uint32_t c = 0u;
    for (; c + 16u <= vn; c += 16u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m512 c0 = _mm512_loadu_ps(C + (r + 0u) * nr_pad + c);
            __m512 c1 = _mm512_loadu_ps(C + (r + 1u) * nr_pad + c);
            __m512 c2 = _mm512_loadu_ps(C + (r + 2u) * nr_pad + c);
            __m512 c3 = _mm512_loadu_ps(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m512 bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u))), 16));
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, A + (size_t)(r + 0u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h1, A + (size_t)(r + 1u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h2, A + (size_t)(r + 2u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h3, A + (size_t)(r + 3u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_bf16_to_f32(h0)), bv, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_bf16_to_f32(h1)), bv, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_bf16_to_f32(h2)), bv, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_bf16_to_f32(h3)), bv, c3);
            }
            _mm512_storeu_ps(C + (r + 0u) * nr_pad + c, c0);
            _mm512_storeu_ps(C + (r + 1u) * nr_pad + c, c1);
            _mm512_storeu_ps(C + (r + 2u) * nr_pad + c, c2);
            _mm512_storeu_ps(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            __m512 c0 = _mm512_loadu_ps(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t h0; memcpy(&h0, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                __m512 bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u))), 16));
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(seismic_bf16_to_f32(h0)), bv, c0);
            }
            _mm512_storeu_ps(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&bh, B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u, 2u);
                acc = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#elif defined(SEISMIC_AVX2) && defined(__FMA__)
    uint32_t c = 0u;
    for (; c + 8u <= vn; c += 8u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m256 c0 = _mm256_loadu_ps(C + (r + 0u) * nr_pad + c);
            __m256 c1 = _mm256_loadu_ps(C + (r + 1u) * nr_pad + c);
            __m256 c2 = _mm256_loadu_ps(C + (r + 2u) * nr_pad + c);
            __m256 c3 = _mm256_loadu_ps(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u))), 16));
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, A + (size_t)(r + 0u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h1, A + (size_t)(r + 1u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h2, A + (size_t)(r + 2u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h3, A + (size_t)(r + 3u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_bf16_to_f32(h0)), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_bf16_to_f32(h1)), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_bf16_to_f32(h2)), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_bf16_to_f32(h3)), bv, c3);
            }
            _mm256_storeu_ps(C + (r + 0u) * nr_pad + c, c0);
            _mm256_storeu_ps(C + (r + 1u) * nr_pad + c, c1);
            _mm256_storeu_ps(C + (r + 2u) * nr_pad + c, c2);
            _mm256_storeu_ps(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            __m256 c0 = _mm256_loadu_ps(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t h0; memcpy(&h0, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                __m256 bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u))), 16));
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(seismic_bf16_to_f32(h0)), bv, c0);
            }
            _mm256_storeu_ps(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&bh, B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u, 2u);
                acc = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#elif defined(SEISMIC_NEON)
    uint32_t c = 0u;
    for (; c + 4u <= vn; c += 4u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            float32x4_t c0 = vld1q_f32(C + (r + 0u) * nr_pad + c);
            float32x4_t c1 = vld1q_f32(C + (r + 1u) * nr_pad + c);
            float32x4_t c2 = vld1q_f32(C + (r + 2u) * nr_pad + c);
            float32x4_t c3 = vld1q_f32(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                float32x4_t bv = seismic_neon_load_bf16x4(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u);
                uint16_t h0, h1, h2, h3;
                memcpy(&h0, A + (size_t)(r + 0u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h1, A + (size_t)(r + 1u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h2, A + (size_t)(r + 2u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&h3, A + (size_t)(r + 3u) * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = vfmaq_f32(c0, bv, vdupq_n_f32(seismic_bf16_to_f32(h0)));
                c1 = vfmaq_f32(c1, bv, vdupq_n_f32(seismic_bf16_to_f32(h1)));
                c2 = vfmaq_f32(c2, bv, vdupq_n_f32(seismic_bf16_to_f32(h2)));
                c3 = vfmaq_f32(c3, bv, vdupq_n_f32(seismic_bf16_to_f32(h3)));
            }
            vst1q_f32(C + (r + 0u) * nr_pad + c, c0);
            vst1q_f32(C + (r + 1u) * nr_pad + c, c1);
            vst1q_f32(C + (r + 2u) * nr_pad + c, c2);
            vst1q_f32(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            float32x4_t c0 = vld1q_f32(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t h0; memcpy(&h0, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                c0 = vfmaq_f32(c0, seismic_neon_load_bf16x4(B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u), vdupq_n_f32(seismic_bf16_to_f32(h0)));
            }
            vst1q_f32(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            float acc = C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                uint16_t ah, bh;
                memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
                memcpy(&bh, B + (size_t)kk * (size_t)ldb_bytes + (size_t)c * 2u, 2u);
                acc = fmaf(seismic_bf16_to_f32(ah), seismic_bf16_to_f32(bh), acc);
            }
            C[r * nr_pad + c] = acc;
        }
    }
#else
    for (uint32_t r = 0u; r < vm; ++r) {
        for (uint32_t kk = 0u; kk < vk; ++kk) {
            uint16_t ah; memcpy(&ah, A + (size_t)r * (size_t)lda_bytes + (size_t)kk * 2u, 2u);
            float av = seismic_bf16_to_f32(ah);
            const uint8_t* brow = B + (size_t)kk * (size_t)ldb_bytes;
            for (uint32_t c = 0u; c < vn; ++c) {
                uint16_t bh; memcpy(&bh, brow + (size_t)c * 2u, 2u);
                C[r * nr_pad + c] = fmaf(av, seismic_bf16_to_f32(bh), C[r * nr_pad + c]);
            }
        }
    }
#endif
}

/* 2D register-tiled S8->S32 MMA step: C[vm, vn] += S8(A[vm, vk]) * S8(B^T[vn, vk]) */
static inline void seismic_mma_step_s8_nt(
    int32_t* __restrict C,
    uint32_t nr_pad,
    const uint8_t* __restrict A,
    uint32_t lda_bytes,
    const uint8_t* __restrict B,
    uint32_t ldb_bytes,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk,
    int streaming
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512_VNNI)
    (void)streaming;
    const __m512i x80 = _mm512_set1_epi32((int)0x80808080u);
    const __m512i ones = _mm512_set1_epi32(0x01010101);
    uint32_t r = 0u;
    for (; r + 4u <= vm; r += 4u) {
        const int8_t* a0 = (const int8_t*)(A + (size_t)(r + 0u) * (size_t)lda_bytes);
        const int8_t* a1 = (const int8_t*)(A + (size_t)(r + 1u) * (size_t)lda_bytes);
        const int8_t* a2 = (const int8_t*)(A + (size_t)(r + 2u) * (size_t)lda_bytes);
        const int8_t* a3 = (const int8_t*)(A + (size_t)(r + 3u) * (size_t)lda_bytes);
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const int8_t* b0 = (const int8_t*)(B + (size_t)(c + 0u) * (size_t)ldb_bytes);
            const int8_t* b1 = (const int8_t*)(B + (size_t)(c + 1u) * (size_t)ldb_bytes);
            const int8_t* b2 = (const int8_t*)(B + (size_t)(c + 2u) * (size_t)ldb_bytes);
            const int8_t* b3 = (const int8_t*)(B + (size_t)(c + 3u) * (size_t)ldb_bytes);
            __m512i z = _mm512_setzero_si512();
            __m512i c00 = z, c01 = z, c02 = z, c03 = z;
            __m512i c10 = z, c11 = z, c12 = z, c13 = z;
            __m512i c20 = z, c21 = z, c22 = z, c23 = z;
            __m512i c30 = z, c31 = z, c32 = z, c33 = z;
            __m512i bs0 = z, bs1 = z, bs2 = z, bs3 = z;
            uint32_t kk = 0u;
            for (; kk + 64u <= vk; kk += 64u) {
                __m512i au0 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(a0 + kk)), x80);
                __m512i au1 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(a1 + kk)), x80);
                __m512i au2 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(a2 + kk)), x80);
                __m512i au3 = _mm512_xor_si512(_mm512_loadu_si512((const void*)(a3 + kk)), x80);
                __m512i bv;
                bv = _mm512_loadu_si512((const void*)(b0 + kk)); bs0 = _mm512_dpbusd_epi32(bs0, ones, bv); c00 = _mm512_dpbusd_epi32(c00, au0, bv); c10 = _mm512_dpbusd_epi32(c10, au1, bv); c20 = _mm512_dpbusd_epi32(c20, au2, bv); c30 = _mm512_dpbusd_epi32(c30, au3, bv);
                bv = _mm512_loadu_si512((const void*)(b1 + kk)); bs1 = _mm512_dpbusd_epi32(bs1, ones, bv); c01 = _mm512_dpbusd_epi32(c01, au0, bv); c11 = _mm512_dpbusd_epi32(c11, au1, bv); c21 = _mm512_dpbusd_epi32(c21, au2, bv); c31 = _mm512_dpbusd_epi32(c31, au3, bv);
                bv = _mm512_loadu_si512((const void*)(b2 + kk)); bs2 = _mm512_dpbusd_epi32(bs2, ones, bv); c02 = _mm512_dpbusd_epi32(c02, au0, bv); c12 = _mm512_dpbusd_epi32(c12, au1, bv); c22 = _mm512_dpbusd_epi32(c22, au2, bv); c32 = _mm512_dpbusd_epi32(c32, au3, bv);
                bv = _mm512_loadu_si512((const void*)(b3 + kk)); bs3 = _mm512_dpbusd_epi32(bs3, ones, bv); c03 = _mm512_dpbusd_epi32(c03, au0, bv); c13 = _mm512_dpbusd_epi32(c13, au1, bv); c23 = _mm512_dpbusd_epi32(c23, au2, bv); c33 = _mm512_dpbusd_epi32(c33, au3, bv);
            }
            uint32_t cor0 = (uint32_t)_mm512_reduce_add_epi32(bs0) << 7u;
            uint32_t cor1 = (uint32_t)_mm512_reduce_add_epi32(bs1) << 7u;
            uint32_t cor2 = (uint32_t)_mm512_reduce_add_epi32(bs2) << 7u;
            uint32_t cor3 = (uint32_t)_mm512_reduce_add_epi32(bs3) << 7u;
            uint32_t t00 = (uint32_t)_mm512_reduce_add_epi32(c00) - cor0, t01 = (uint32_t)_mm512_reduce_add_epi32(c01) - cor1, t02 = (uint32_t)_mm512_reduce_add_epi32(c02) - cor2, t03 = (uint32_t)_mm512_reduce_add_epi32(c03) - cor3;
            uint32_t t10 = (uint32_t)_mm512_reduce_add_epi32(c10) - cor0, t11 = (uint32_t)_mm512_reduce_add_epi32(c11) - cor1, t12 = (uint32_t)_mm512_reduce_add_epi32(c12) - cor2, t13 = (uint32_t)_mm512_reduce_add_epi32(c13) - cor3;
            uint32_t t20 = (uint32_t)_mm512_reduce_add_epi32(c20) - cor0, t21 = (uint32_t)_mm512_reduce_add_epi32(c21) - cor1, t22 = (uint32_t)_mm512_reduce_add_epi32(c22) - cor2, t23 = (uint32_t)_mm512_reduce_add_epi32(c23) - cor3;
            uint32_t t30 = (uint32_t)_mm512_reduce_add_epi32(c30) - cor0, t31 = (uint32_t)_mm512_reduce_add_epi32(c31) - cor1, t32 = (uint32_t)_mm512_reduce_add_epi32(c32) - cor2, t33 = (uint32_t)_mm512_reduce_add_epi32(c33) - cor3;
            for (; kk < vk; ++kk) {
                int32_t x0 = (int32_t)a0[kk], x1 = (int32_t)a1[kk], x2 = (int32_t)a2[kk], x3 = (int32_t)a3[kk];
                int32_t y0 = (int32_t)b0[kk], y1 = (int32_t)b1[kk], y2 = (int32_t)b2[kk], y3 = (int32_t)b3[kk];
                t00 += (uint32_t)(x0 * y0); t01 += (uint32_t)(x0 * y1); t02 += (uint32_t)(x0 * y2); t03 += (uint32_t)(x0 * y3);
                t10 += (uint32_t)(x1 * y0); t11 += (uint32_t)(x1 * y1); t12 += (uint32_t)(x1 * y2); t13 += (uint32_t)(x1 * y3);
                t20 += (uint32_t)(x2 * y0); t21 += (uint32_t)(x2 * y1); t22 += (uint32_t)(x2 * y2); t23 += (uint32_t)(x2 * y3);
                t30 += (uint32_t)(x3 * y0); t31 += (uint32_t)(x3 * y1); t32 += (uint32_t)(x3 * y2); t33 += (uint32_t)(x3 * y3);
            }
            C[(r + 0u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 0u] + t00); C[(r + 0u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 1u] + t01); C[(r + 0u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 2u] + t02); C[(r + 0u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 3u] + t03);
            C[(r + 1u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 0u] + t10); C[(r + 1u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 1u] + t11); C[(r + 1u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 2u] + t12); C[(r + 1u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 3u] + t13);
            C[(r + 2u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 0u] + t20); C[(r + 2u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 1u] + t21); C[(r + 2u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 2u] + t22); C[(r + 2u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 3u] + t23);
            C[(r + 3u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 0u] + t30); C[(r + 3u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 1u] + t31); C[(r + 3u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 2u] + t32); C[(r + 3u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 3u] + t33);
        }
        for (; c < vn; ++c) {
            const int8_t* b0 = (const int8_t*)(B + (size_t)c * (size_t)ldb_bytes);
            __m512i z = _mm512_setzero_si512();
            __m512i c0 = z, c1 = z, c2 = z, c3 = z, bs0 = z;
            uint32_t kk = 0u;
            for (; kk + 64u <= vk; kk += 64u) {
                __m512i bv = _mm512_loadu_si512((const void*)(b0 + kk));
                bs0 = _mm512_dpbusd_epi32(bs0, ones, bv);
                c0 = _mm512_dpbusd_epi32(c0, _mm512_xor_si512(_mm512_loadu_si512((const void*)(a0 + kk)), x80), bv);
                c1 = _mm512_dpbusd_epi32(c1, _mm512_xor_si512(_mm512_loadu_si512((const void*)(a1 + kk)), x80), bv);
                c2 = _mm512_dpbusd_epi32(c2, _mm512_xor_si512(_mm512_loadu_si512((const void*)(a2 + kk)), x80), bv);
                c3 = _mm512_dpbusd_epi32(c3, _mm512_xor_si512(_mm512_loadu_si512((const void*)(a3 + kk)), x80), bv);
            }
            uint32_t cor = (uint32_t)_mm512_reduce_add_epi32(bs0) << 7u;
            uint32_t t0 = (uint32_t)_mm512_reduce_add_epi32(c0) - cor;
            uint32_t t1 = (uint32_t)_mm512_reduce_add_epi32(c1) - cor;
            uint32_t t2 = (uint32_t)_mm512_reduce_add_epi32(c2) - cor;
            uint32_t t3 = (uint32_t)_mm512_reduce_add_epi32(c3) - cor;
            for (; kk < vk; ++kk) {
                int32_t y0 = (int32_t)b0[kk];
                t0 += (uint32_t)((int32_t)a0[kk] * y0); t1 += (uint32_t)((int32_t)a1[kk] * y0);
                t2 += (uint32_t)((int32_t)a2[kk] * y0); t3 += (uint32_t)((int32_t)a3[kk] * y0);
            }
            C[(r + 0u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c] + t0);
            C[(r + 1u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c] + t1);
            C[(r + 2u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c] + t2);
            C[(r + 3u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c] + t3);
        }
    }
    for (; r < vm; ++r) {
        const int8_t* a0 = (const int8_t*)(A + (size_t)r * (size_t)lda_bytes);
        for (uint32_t c = 0u; c < vn; ++c) {
            const int8_t* b0 = (const int8_t*)(B + (size_t)c * (size_t)ldb_bytes);
            __m512i acc = _mm512_setzero_si512(), bs = _mm512_setzero_si512();
            uint32_t kk = 0u;
            for (; kk + 64u <= vk; kk += 64u) {
                __m512i bv = _mm512_loadu_si512((const void*)(b0 + kk));
                bs = _mm512_dpbusd_epi32(bs, ones, bv);
                acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(_mm512_loadu_si512((const void*)(a0 + kk)), x80), bv);
            }
            uint32_t sum = (uint32_t)_mm512_reduce_add_epi32(acc) - ((uint32_t)_mm512_reduce_add_epi32(bs) << 7u);
            for (; kk + 16u <= vk; kk += 16u) {
                __m512i va = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(a0 + kk)));
                __m512i vb = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(b0 + kk)));
                sum += (uint32_t)_mm512_reduce_add_epi32(_mm512_mullo_epi32(va, vb));
            }
            for (; kk < vk; ++kk) sum += (uint32_t)((int32_t)a0[kk] * (int32_t)b0[kk]);
            C[r * nr_pad + c] = (int32_t)((uint32_t)C[r * nr_pad + c] + sum);
        }
    }
#elif defined(SEISMIC_AVX512)
    (void)streaming;
    for (uint32_t r = 0u; r < vm; ++r) {
        const int8_t* a0 = (const int8_t*)(A + (size_t)r * (size_t)lda_bytes);
        for (uint32_t c = 0u; c < vn; ++c) {
            const int8_t* b0 = (const int8_t*)(B + (size_t)c * (size_t)ldb_bytes);
            __m512i vacc = _mm512_setzero_si512();
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                __m512i va = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(a0 + kk)));
                __m512i vb = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(b0 + kk)));
                vacc = _mm512_add_epi32(vacc, _mm512_mullo_epi32(va, vb));
            }
            uint32_t sum = (uint32_t)_mm512_reduce_add_epi32(vacc);
            for (; kk < vk; ++kk) sum += (uint32_t)((int32_t)a0[kk] * (int32_t)b0[kk]);
            C[r * nr_pad + c] = (int32_t)((uint32_t)C[r * nr_pad + c] + sum);
        }
    }
#elif defined(SEISMIC_AVX2)
    (void)streaming;
    for (uint32_t r = 0u; r < vm; ++r) {
        const int8_t* a0 = (const int8_t*)(A + (size_t)r * (size_t)lda_bytes);
        for (uint32_t c = 0u; c < vn; ++c) {
            const int8_t* b0 = (const int8_t*)(B + (size_t)c * (size_t)ldb_bytes);
            __m256i vacc = _mm256_setzero_si256();
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                __m256i va = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(a0 + kk)));
                __m256i vb = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(b0 + kk)));
                vacc = _mm256_add_epi32(vacc, _mm256_madd_epi16(va, vb));
            }
            uint32_t sum = (uint32_t)seismic_hsum_avx2_epi32(vacc);
            for (; kk < vk; ++kk) sum += (uint32_t)((int32_t)a0[kk] * (int32_t)b0[kk]);
            C[r * nr_pad + c] = (int32_t)((uint32_t)C[r * nr_pad + c] + sum);
        }
    }
#elif defined(SEISMIC_SDOT)
    (void)streaming;
    uint32_t r = 0u;
    for (; r + 4u <= vm; r += 4u) {
        const uint8_t* a0 = A + (size_t)(r + 0u) * (size_t)lda_bytes;
        const uint8_t* a1 = A + (size_t)(r + 1u) * (size_t)lda_bytes;
        const uint8_t* a2 = A + (size_t)(r + 2u) * (size_t)lda_bytes;
        const uint8_t* a3 = A + (size_t)(r + 3u) * (size_t)lda_bytes;
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            const uint8_t* b0 = B + (size_t)(c + 0u) * (size_t)ldb_bytes;
            const uint8_t* b1 = B + (size_t)(c + 1u) * (size_t)ldb_bytes;
            const uint8_t* b2 = B + (size_t)(c + 2u) * (size_t)ldb_bytes;
            const uint8_t* b3 = B + (size_t)(c + 3u) * (size_t)ldb_bytes;
            int32x4_t z = vdupq_n_s32(0);
            int32x4_t c00 = z, c01 = z, c02 = z, c03 = z;
            int32x4_t c10 = z, c11 = z, c12 = z, c13 = z;
            int32x4_t c20 = z, c21 = z, c22 = z, c23 = z;
            int32x4_t c30 = z, c31 = z, c32 = z, c33 = z;
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                int8x16_t av0 = seismic_neon_load_s8x16(a0 + kk);
                int8x16_t av1 = seismic_neon_load_s8x16(a1 + kk);
                int8x16_t av2 = seismic_neon_load_s8x16(a2 + kk);
                int8x16_t av3 = seismic_neon_load_s8x16(a3 + kk);
                int8x16_t bv;
                bv = seismic_neon_load_s8x16(b0 + kk); c00 = vdotq_s32(c00, av0, bv); c10 = vdotq_s32(c10, av1, bv); c20 = vdotq_s32(c20, av2, bv); c30 = vdotq_s32(c30, av3, bv);
                bv = seismic_neon_load_s8x16(b1 + kk); c01 = vdotq_s32(c01, av0, bv); c11 = vdotq_s32(c11, av1, bv); c21 = vdotq_s32(c21, av2, bv); c31 = vdotq_s32(c31, av3, bv);
                bv = seismic_neon_load_s8x16(b2 + kk); c02 = vdotq_s32(c02, av0, bv); c12 = vdotq_s32(c12, av1, bv); c22 = vdotq_s32(c22, av2, bv); c32 = vdotq_s32(c32, av3, bv);
                bv = seismic_neon_load_s8x16(b3 + kk); c03 = vdotq_s32(c03, av0, bv); c13 = vdotq_s32(c13, av1, bv); c23 = vdotq_s32(c23, av2, bv); c33 = vdotq_s32(c33, av3, bv);
            }
            uint32_t t00 = (uint32_t)vaddvq_s32(c00), t01 = (uint32_t)vaddvq_s32(c01), t02 = (uint32_t)vaddvq_s32(c02), t03 = (uint32_t)vaddvq_s32(c03);
            uint32_t t10 = (uint32_t)vaddvq_s32(c10), t11 = (uint32_t)vaddvq_s32(c11), t12 = (uint32_t)vaddvq_s32(c12), t13 = (uint32_t)vaddvq_s32(c13);
            uint32_t t20 = (uint32_t)vaddvq_s32(c20), t21 = (uint32_t)vaddvq_s32(c21), t22 = (uint32_t)vaddvq_s32(c22), t23 = (uint32_t)vaddvq_s32(c23);
            uint32_t t30 = (uint32_t)vaddvq_s32(c30), t31 = (uint32_t)vaddvq_s32(c31), t32 = (uint32_t)vaddvq_s32(c32), t33 = (uint32_t)vaddvq_s32(c33);
            for (; kk < vk; ++kk) {
                int32_t x0 = (int32_t)(int8_t)a0[kk], x1 = (int32_t)(int8_t)a1[kk], x2 = (int32_t)(int8_t)a2[kk], x3 = (int32_t)(int8_t)a3[kk];
                int32_t y0 = (int32_t)(int8_t)b0[kk], y1 = (int32_t)(int8_t)b1[kk], y2 = (int32_t)(int8_t)b2[kk], y3 = (int32_t)(int8_t)b3[kk];
                t00 += (uint32_t)(x0 * y0); t01 += (uint32_t)(x0 * y1); t02 += (uint32_t)(x0 * y2); t03 += (uint32_t)(x0 * y3);
                t10 += (uint32_t)(x1 * y0); t11 += (uint32_t)(x1 * y1); t12 += (uint32_t)(x1 * y2); t13 += (uint32_t)(x1 * y3);
                t20 += (uint32_t)(x2 * y0); t21 += (uint32_t)(x2 * y1); t22 += (uint32_t)(x2 * y2); t23 += (uint32_t)(x2 * y3);
                t30 += (uint32_t)(x3 * y0); t31 += (uint32_t)(x3 * y1); t32 += (uint32_t)(x3 * y2); t33 += (uint32_t)(x3 * y3);
            }
            C[(r + 0u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 0u] + t00); C[(r + 0u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 1u] + t01); C[(r + 0u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 2u] + t02); C[(r + 0u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c + 3u] + t03);
            C[(r + 1u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 0u] + t10); C[(r + 1u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 1u] + t11); C[(r + 1u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 2u] + t12); C[(r + 1u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c + 3u] + t13);
            C[(r + 2u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 0u] + t20); C[(r + 2u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 1u] + t21); C[(r + 2u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 2u] + t22); C[(r + 2u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c + 3u] + t23);
            C[(r + 3u) * nr_pad + c + 0u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 0u] + t30); C[(r + 3u) * nr_pad + c + 1u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 1u] + t31); C[(r + 3u) * nr_pad + c + 2u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 2u] + t32); C[(r + 3u) * nr_pad + c + 3u] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c + 3u] + t33);
        }
        for (; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            int32x4_t z = vdupq_n_s32(0);
            int32x4_t c0 = z, c1 = z, c2 = z, c3 = z;
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                int8x16_t bv = seismic_neon_load_s8x16(b0 + kk);
                c0 = vdotq_s32(c0, seismic_neon_load_s8x16(a0 + kk), bv);
                c1 = vdotq_s32(c1, seismic_neon_load_s8x16(a1 + kk), bv);
                c2 = vdotq_s32(c2, seismic_neon_load_s8x16(a2 + kk), bv);
                c3 = vdotq_s32(c3, seismic_neon_load_s8x16(a3 + kk), bv);
            }
            uint32_t t0 = (uint32_t)vaddvq_s32(c0), t1 = (uint32_t)vaddvq_s32(c1), t2 = (uint32_t)vaddvq_s32(c2), t3 = (uint32_t)vaddvq_s32(c3);
            for (; kk < vk; ++kk) {
                int32_t y0 = (int32_t)(int8_t)b0[kk];
                t0 += (uint32_t)((int32_t)(int8_t)a0[kk] * y0); t1 += (uint32_t)((int32_t)(int8_t)a1[kk] * y0);
                t2 += (uint32_t)((int32_t)(int8_t)a2[kk] * y0); t3 += (uint32_t)((int32_t)(int8_t)a3[kk] * y0);
            }
            C[(r + 0u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 0u) * nr_pad + c] + t0);
            C[(r + 1u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 1u) * nr_pad + c] + t1);
            C[(r + 2u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 2u) * nr_pad + c] + t2);
            C[(r + 3u) * nr_pad + c] = (int32_t)((uint32_t)C[(r + 3u) * nr_pad + c] + t3);
        }
    }
    for (; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            int32x4_t acc = vdupq_n_s32(0);
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                acc = vdotq_s32(acc, seismic_neon_load_s8x16(a0 + kk), seismic_neon_load_s8x16(b0 + kk));
            }
            uint32_t sum = (uint32_t)vaddvq_s32(acc);
            for (; kk < vk; ++kk) sum += (uint32_t)((int32_t)(int8_t)a0[kk] * (int32_t)(int8_t)b0[kk]);
            C[r * nr_pad + c] = (int32_t)((uint32_t)C[r * nr_pad + c] + sum);
        }
    }
#elif defined(SEISMIC_NEON)
    (void)streaming;
    for (uint32_t r = 0u; r < vm; ++r) {
        const uint8_t* a0 = A + (size_t)r * (size_t)lda_bytes;
        for (uint32_t c = 0u; c < vn; ++c) {
            const uint8_t* b0 = B + (size_t)c * (size_t)ldb_bytes;
            int32x4_t acc = vdupq_n_s32(0);
            uint32_t kk = 0u;
            for (; kk + 16u <= vk; kk += 16u) {
                int8x16_t va = seismic_neon_load_s8x16(a0 + kk);
                int8x16_t vb = seismic_neon_load_s8x16(b0 + kk);
                int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
                int16x8_t p_hi = vmull_high_s8(va, vb);
                acc = vaddq_s32(acc, vaddq_s32(vpaddlq_s16(p_lo), vpaddlq_s16(p_hi)));
            }
            uint32_t sum = (uint32_t)vaddvq_s32(acc);
            for (; kk < vk; ++kk) sum += (uint32_t)((int32_t)(int8_t)a0[kk] * (int32_t)(int8_t)b0[kk]);
            C[r * nr_pad + c] = (int32_t)((uint32_t)C[r * nr_pad + c] + sum);
        }
    }
#else
    (void)streaming;
    for (uint32_t r = 0u; r < vm; ++r) {
        const int8_t* a0 = (const int8_t*)(A + (size_t)r * (size_t)lda_bytes);
        for (uint32_t c = 0u; c < vn; ++c) {
            const int8_t* b0 = (const int8_t*)(B + (size_t)c * (size_t)ldb_bytes);
            uint32_t sum = (uint32_t)C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) sum += (uint32_t)((int32_t)a0[kk] * (int32_t)b0[kk]);
            C[r * nr_pad + c] = (int32_t)sum;
        }
    }
#endif
}

/* 2D register-tiled S8->S32 MMA step: C[vm, vn] += S8(A[vm, vk]) * S8(B[vk, vn]) */
static inline void seismic_mma_step_s8_nn(
    int32_t* __restrict C,
    uint32_t nr_pad,
    const uint8_t* __restrict A,
    uint32_t lda_bytes,
    const uint8_t* __restrict B,
    uint32_t ldb_bytes,
    uint32_t vm,
    uint32_t vn,
    uint32_t vk
) {
    if (vm == 0u || vn == 0u || vk == 0u) return;
#if defined(SEISMIC_AVX512)
    uint32_t c = 0u;
    for (; c + 16u <= vn; c += 16u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m512i c0 = _mm512_loadu_si512((const void*)(C + (r + 0u) * nr_pad + c));
            __m512i c1 = _mm512_loadu_si512((const void*)(C + (r + 1u) * nr_pad + c));
            __m512i c2 = _mm512_loadu_si512((const void*)(C + (r + 2u) * nr_pad + c));
            __m512i c3 = _mm512_loadu_si512((const void*)(C + (r + 3u) * nr_pad + c));
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m512i bv = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + c)));
                c0 = _mm512_add_epi32(c0, _mm512_mullo_epi32(_mm512_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 0u) * (size_t)lda_bytes + kk]), bv));
                c1 = _mm512_add_epi32(c1, _mm512_mullo_epi32(_mm512_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 1u) * (size_t)lda_bytes + kk]), bv));
                c2 = _mm512_add_epi32(c2, _mm512_mullo_epi32(_mm512_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 2u) * (size_t)lda_bytes + kk]), bv));
                c3 = _mm512_add_epi32(c3, _mm512_mullo_epi32(_mm512_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 3u) * (size_t)lda_bytes + kk]), bv));
            }
            _mm512_storeu_si512((void*)(C + (r + 0u) * nr_pad + c), c0);
            _mm512_storeu_si512((void*)(C + (r + 1u) * nr_pad + c), c1);
            _mm512_storeu_si512((void*)(C + (r + 2u) * nr_pad + c), c2);
            _mm512_storeu_si512((void*)(C + (r + 3u) * nr_pad + c), c3);
        }
        for (; r < vm; ++r) {
            __m512i c0 = _mm512_loadu_si512((const void*)(C + r * nr_pad + c));
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m512i bv = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + c)));
                c0 = _mm512_add_epi32(c0, _mm512_mullo_epi32(_mm512_set1_epi32((int32_t)(int8_t)A[(size_t)r * (size_t)lda_bytes + kk]), bv));
            }
            _mm512_storeu_si512((void*)(C + r * nr_pad + c), c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            uint32_t sum = (uint32_t)C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                sum += (uint32_t)((int32_t)(int8_t)A[(size_t)r * (size_t)lda_bytes + kk] * (int32_t)(int8_t)B[(size_t)kk * (size_t)ldb_bytes + c]);
            }
            C[r * nr_pad + c] = (int32_t)sum;
        }
    }
#elif defined(SEISMIC_AVX2)
    uint32_t c = 0u;
    for (; c + 8u <= vn; c += 8u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            __m256i c0 = _mm256_loadu_si256((const __m256i*)(C + (r + 0u) * nr_pad + c));
            __m256i c1 = _mm256_loadu_si256((const __m256i*)(C + (r + 1u) * nr_pad + c));
            __m256i c2 = _mm256_loadu_si256((const __m256i*)(C + (r + 2u) * nr_pad + c));
            __m256i c3 = _mm256_loadu_si256((const __m256i*)(C + (r + 3u) * nr_pad + c));
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m256i bv = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + c)));
                c0 = _mm256_add_epi32(c0, _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 0u) * (size_t)lda_bytes + kk]), bv));
                c1 = _mm256_add_epi32(c1, _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 1u) * (size_t)lda_bytes + kk]), bv));
                c2 = _mm256_add_epi32(c2, _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 2u) * (size_t)lda_bytes + kk]), bv));
                c3 = _mm256_add_epi32(c3, _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)(int8_t)A[(size_t)(r + 3u) * (size_t)lda_bytes + kk]), bv));
            }
            _mm256_storeu_si256((__m256i*)(C + (r + 0u) * nr_pad + c), c0);
            _mm256_storeu_si256((__m256i*)(C + (r + 1u) * nr_pad + c), c1);
            _mm256_storeu_si256((__m256i*)(C + (r + 2u) * nr_pad + c), c2);
            _mm256_storeu_si256((__m256i*)(C + (r + 3u) * nr_pad + c), c3);
        }
        for (; r < vm; ++r) {
            __m256i c0 = _mm256_loadu_si256((const __m256i*)(C + r * nr_pad + c));
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                __m256i bv = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(B + (size_t)kk * (size_t)ldb_bytes + c)));
                c0 = _mm256_add_epi32(c0, _mm256_mullo_epi32(_mm256_set1_epi32((int32_t)(int8_t)A[(size_t)r * (size_t)lda_bytes + kk]), bv));
            }
            _mm256_storeu_si256((__m256i*)(C + r * nr_pad + c), c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            uint32_t sum = (uint32_t)C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                sum += (uint32_t)((int32_t)(int8_t)A[(size_t)r * (size_t)lda_bytes + kk] * (int32_t)(int8_t)B[(size_t)kk * (size_t)ldb_bytes + c]);
            }
            C[r * nr_pad + c] = (int32_t)sum;
        }
    }
#elif defined(SEISMIC_NEON)
    uint32_t c = 0u;
    for (; c + 4u <= vn; c += 4u) {
        uint32_t r = 0u;
        for (; r + 4u <= vm; r += 4u) {
            int32x4_t c0 = vld1q_s32(C + (r + 0u) * nr_pad + c);
            int32x4_t c1 = vld1q_s32(C + (r + 1u) * nr_pad + c);
            int32x4_t c2 = vld1q_s32(C + (r + 2u) * nr_pad + c);
            int32x4_t c3 = vld1q_s32(C + (r + 3u) * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                int8_t bt[8] = {0};
                memcpy(bt, B + (size_t)kk * (size_t)ldb_bytes + c, 4u);
                int32x4_t bv = vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(bt))));
                c0 = vmlaq_n_s32(c0, bv, (int32_t)(int8_t)A[(size_t)(r + 0u) * (size_t)lda_bytes + kk]);
                c1 = vmlaq_n_s32(c1, bv, (int32_t)(int8_t)A[(size_t)(r + 1u) * (size_t)lda_bytes + kk]);
                c2 = vmlaq_n_s32(c2, bv, (int32_t)(int8_t)A[(size_t)(r + 2u) * (size_t)lda_bytes + kk]);
                c3 = vmlaq_n_s32(c3, bv, (int32_t)(int8_t)A[(size_t)(r + 3u) * (size_t)lda_bytes + kk]);
            }
            vst1q_s32(C + (r + 0u) * nr_pad + c, c0);
            vst1q_s32(C + (r + 1u) * nr_pad + c, c1);
            vst1q_s32(C + (r + 2u) * nr_pad + c, c2);
            vst1q_s32(C + (r + 3u) * nr_pad + c, c3);
        }
        for (; r < vm; ++r) {
            int32x4_t c0 = vld1q_s32(C + r * nr_pad + c);
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                int8_t bt[8] = {0};
                memcpy(bt, B + (size_t)kk * (size_t)ldb_bytes + c, 4u);
                int32x4_t bv = vmovl_s16(vget_low_s16(vmovl_s8(vld1_s8(bt))));
                c0 = vmlaq_n_s32(c0, bv, (int32_t)(int8_t)A[(size_t)r * (size_t)lda_bytes + kk]);
            }
            vst1q_s32(C + r * nr_pad + c, c0);
        }
    }
    for (; c < vn; ++c) {
        for (uint32_t r = 0u; r < vm; ++r) {
            uint32_t sum = (uint32_t)C[r * nr_pad + c];
            for (uint32_t kk = 0u; kk < vk; ++kk) {
                sum += (uint32_t)((int32_t)(int8_t)A[(size_t)r * (size_t)lda_bytes + kk] * (int32_t)(int8_t)B[(size_t)kk * (size_t)ldb_bytes + c]);
            }
            C[r * nr_pad + c] = (int32_t)sum;
        }
    }
#else
    for (uint32_t r = 0u; r < vm; ++r) {
        for (uint32_t kk = 0u; kk < vk; ++kk) {
            int32_t av = (int32_t)(int8_t)A[(size_t)r * (size_t)lda_bytes + kk];
            const int8_t* brow = (const int8_t*)(B + (size_t)kk * (size_t)ldb_bytes);
            for (uint32_t c = 0u; c < vn; ++c) {
                C[r * nr_pad + c] = (int32_t)((uint32_t)C[r * nr_pad + c] + (uint32_t)(av * (int32_t)brow[c]));
            }
        }
    }
#endif
}

static inline void seismic_mma_store_global_masked_f32(
    uint8_t* dst,
    uint64_t row_stride_bytes,
    const float* src,
    uint32_t nr_pad,
    uint32_t vm,
    uint32_t vn
) {
    if (vm == 0u || vn == 0u) return;
    for (uint32_t r = 0u; r < vm; ++r) {
        uint8_t* row = dst + (size_t)r * (size_t)row_stride_bytes;
        const float* srow = src + (size_t)r * (size_t)nr_pad;
#if defined(SEISMIC_AVX512)
        for (uint32_t c = 0u; c < vn; c += 16u) {
            uint32_t rem = vn - c;
            __mmask16 km = rem >= 16u ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            _mm512_mask_storeu_ps((float*)(row + (size_t)c * 4u), km, _mm512_loadu_ps(srow + c));
        }
#elif defined(SEISMIC_NEON)
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            vst1q_f32((float*)(row + (size_t)c * 4u), vld1q_f32(srow + c));
        }
        for (; c < vn; ++c) {
            memcpy(row + (size_t)c * 4u, srow + c, 4u);
        }
#else
        memcpy(row, srow, (size_t)vn * 4u);
#endif
    }
}

static inline void seismic_mma_store_global_masked_s32(
    uint8_t* dst,
    uint64_t row_stride_bytes,
    const int32_t* src,
    uint32_t nr_pad,
    uint32_t vm,
    uint32_t vn
) {
    if (vm == 0u || vn == 0u) return;
    for (uint32_t r = 0u; r < vm; ++r) {
        uint8_t* row = dst + (size_t)r * (size_t)row_stride_bytes;
        const int32_t* srow = src + (size_t)r * (size_t)nr_pad;
#if defined(SEISMIC_AVX512)
        for (uint32_t c = 0u; c < vn; c += 16u) {
            uint32_t rem = vn - c;
            __mmask16 km = rem >= 16u ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
            _mm512_mask_storeu_epi32((void*)(row + (size_t)c * 4u), km, _mm512_loadu_si512((const void*)(srow + c)));
        }
#elif defined(SEISMIC_NEON)
        uint32_t c = 0u;
        for (; c + 4u <= vn; c += 4u) {
            vst1q_s32((int32_t*)(row + (size_t)c * 4u), vld1q_s32(srow + c));
        }
        for (; c < vn; ++c) {
            memcpy(row + (size_t)c * 4u, srow + c, 4u);
        }
#else
        memcpy(row, srow, (size_t)vn * 4u);
#endif
    }
}

"#;

// ============================================================================
// Persistent zero-allocation multi-core CPU grid dispatch pool
// ============================================================================

#[derive(Clone, Copy)]
struct CpuPoolJob {
    entry: Option<CpuGridKernelFn>,
    bufs_ptr: *const u64,
    words_ptr: *const u64,
    grid: [u32; 3],
    block_x: u32,
    num_workers: u32,
}

// SAFETY: `CpuPoolJob` is only written by the dispatching thread under `dispatch_lock`
// before releasing `generation`, and only read by workers while the dispatching thread
// is blocked waiting for `done_count == num_workers - 1`.
unsafe impl Send for CpuPoolJob {}
unsafe impl Sync for CpuPoolJob {}

/// Packed `(generation: u48, parked_count: u16)` state word for `CpuThreadPool`.
///
/// Packing both counters into one `AtomicU64` eliminates the classic ARM64 Dekker
/// store-buffer lost-wakeup race by construction: both the worker parking path
/// (`fetch_add(1)`) and dispatcher wakeup path (`fetch_add(GEN_INC)`) execute a
/// single `AcqRel` RMW on the same atomic word, establishing a single total
/// modification order with zero extra barriers on the spin fast path.
const POOL_PARKED_BITS: u32 = 16;
const POOL_PARKED_MASK: u64 = (1u64 << POOL_PARKED_BITS) - 1;
const POOL_GEN_INC: u64 = 1u64 << POOL_PARKED_BITS;

struct CpuPoolShared {
    state: std::sync::atomic::AtomicU64,
    next_tile: std::sync::atomic::AtomicU64,
    done_count: std::sync::atomic::AtomicUsize,
    shutdown: std::sync::atomic::AtomicBool,
    job: std::cell::UnsafeCell<CpuPoolJob>,
    park_mu: std::sync::Mutex<()>,
    park_cv: std::sync::Condvar,
}

// SAFETY: `job` access is strictly synchronized by `state` (AcqRel/Acquire)
// and `done_count` (Release/Acquire) under `CpuThreadPool::dispatch_lock`.
unsafe impl Sync for CpuPoolShared {}

/// Persistent spin-then-park multi-core CPU thread pool with zero heap
/// allocation per [`Self::dispatch_grid`] call.
pub struct CpuThreadPool {
    num_workers: usize,
    shared: std::sync::Arc<CpuPoolShared>,
    dispatch_lock: std::sync::Mutex<()>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl CpuThreadPool {
    /// Detect the host's distinct physical-core count (respecting the calling
    /// thread's affinity mask on Linux), falling back to
    /// `std::thread::available_parallelism()`, clamped `>= 1`.
    pub fn detected_physical_cores() -> usize {
        #[cfg(target_os = "linux")]
        if let Some(cpus) = seismic_threads::affinity::physical_cpus() {
            if !cpus.is_empty() {
                return cpus.len();
            }
        }
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .max(1)
    }

    /// Default worker count: honors `SEISMIC_CPU_THREADS` when set to a
    /// positive integer, otherwise uses [`Self::detected_physical_cores`] so
    /// SMT siblings do not contend on private L1D/L2 caches and wide SIMD pipes.
    pub fn default_thread_count() -> usize {
        if let Ok(raw) = std::env::var("SEISMIC_CPU_THREADS") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if n >= 1 {
                    return n.min(POOL_PARKED_MASK as usize);
                }
            }
        }
        Self::detected_physical_cores()
    }

    /// Create a pool sized to the host's physical cores (or `SEISMIC_CPU_THREADS`
    /// when set), pinning workers 1:1 to distinct physical cores on Linux.
    pub fn with_default_threads() -> Self {
        Self::new(Self::default_thread_count())
    }

    /// Create a pool with `num_workers` execution lanes. When `num_workers > 1`,
    /// spawns `num_workers` dedicated pool-owned worker threads (`0..num_workers`),
    /// each pinned once at creation to a distinct physical core on Linux so the
    /// calling thread's OS affinity mask is never mutated and steady-state
    /// dispatches perform zero affinity syscalls.
    pub fn new(num_workers: usize) -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
        use std::sync::{Arc, Condvar, Mutex};

        let num_workers = num_workers.max(1);
        assert!(
            num_workers <= POOL_PARKED_MASK as usize,
            "CpuThreadPool supports at most {} workers (got {num_workers})",
            POOL_PARKED_MASK
        );
        #[cfg(target_os = "linux")]
        let pinned_cpus = seismic_threads::affinity::distinct_physical_cpus(num_workers);

        let shared = Arc::new(CpuPoolShared {
            state: AtomicU64::new(0),
            next_tile: AtomicU64::new(0),
            done_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            job: std::cell::UnsafeCell::new(CpuPoolJob {
                entry: None,
                bufs_ptr: std::ptr::null(),
                words_ptr: std::ptr::null(),
                grid: [0, 0, 0],
                block_x: 1,
                num_workers: num_workers as u32,
            }),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        });

        let spawn_count = if num_workers > 1 { num_workers } else { 0 };
        let mut workers = Vec::with_capacity(spawn_count);
        for worker_id in 0..spawn_count {
            let shared_ref = Arc::clone(&shared);
            #[cfg(target_os = "linux")]
            let worker_pin = pinned_cpus
                .as_ref()
                .and_then(|cpus| cpus.get(worker_id).copied());
            let handle = std::thread::Builder::new()
                .name(format!("seismic-cpu-{worker_id}"))
                .spawn(move || {
                    #[cfg(target_os = "linux")]
                    if let Some(cpu) = worker_pin {
                        let _ = seismic_threads::affinity::pin(&[cpu]);
                    }
                    const SPIN_ITERS: u32 = 4096;
                    let mut seen_gen = 0u64;
                    loop {
                        let mut next_gen =
                            shared_ref.state.load(Ordering::Acquire) >> POOL_PARKED_BITS;
                        if next_gen == seen_gen {
                            for _ in 0..SPIN_ITERS {
                                std::hint::spin_loop();
                                next_gen =
                                    shared_ref.state.load(Ordering::Acquire) >> POOL_PARKED_BITS;
                                if next_gen != seen_gen {
                                    break;
                                }
                            }
                        }
                        if next_gen == seen_gen {
                            let mut guard = shared_ref.park_mu.lock().unwrap();
                            // Single RMW on `state` publishes our parked bit AND observes
                            // any generation increment ordered before us.
                            let mut state = shared_ref.state.fetch_add(1, Ordering::AcqRel);
                            loop {
                                next_gen = state >> POOL_PARKED_BITS;
                                if next_gen != seen_gen
                                    || shared_ref.shutdown.load(Ordering::Acquire)
                                {
                                    break;
                                }
                                guard = shared_ref.park_cv.wait(guard).unwrap();
                                state = shared_ref.state.load(Ordering::Acquire);
                            }
                            shared_ref.state.fetch_sub(1, Ordering::AcqRel);
                        }
                        if shared_ref.shutdown.load(Ordering::Acquire) {
                            break;
                        }
                        seen_gen = next_gen;
                        // SAFETY: `job` was initialized before `generation` was released.
                        let job = unsafe { *shared_ref.job.get() };
                        if let Some(entry) = job.entry {
                            // SAFETY: Caller of `dispatch_grid` guarantees pointers remain valid
                            // until `done_count == num_workers`.
                            unsafe {
                                entry(
                                    job.bufs_ptr,
                                    job.words_ptr,
                                    job.grid[0],
                                    job.grid[1],
                                    job.grid[2],
                                    job.block_x,
                                    worker_id as u32,
                                    job.num_workers,
                                    shared_ref.next_tile.as_ptr(),
                                );
                            }
                        }
                        shared_ref.done_count.fetch_add(1, Ordering::Release);
                    }
                })
                .expect("failed to spawn seismic CPU worker thread");
            workers.push(handle);
        }

        Self {
            num_workers,
            shared,
            dispatch_lock: Mutex::new(()),
            workers,
        }
    }

    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Execute `entry` across all `num_workers` lanes with zero heap allocation.
    ///
    /// # Safety
    /// `bufs` and `words` pointers must remain valid for the duration of the call,
    /// and `entry` must write disjoint memory regions across `worker_id in 0..num_workers`.
    pub unsafe fn dispatch_grid(
        &self,
        entry: CpuGridKernelFn,
        bufs: &[u64],
        words: &[u64],
        grid: [u32; 3],
        block_x: u32,
    ) {
        use std::sync::atomic::Ordering;

        if grid.contains(&0) {
            return;
        }
        let total_ctas = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);

        let bufs_ptr = if bufs.is_empty() {
            std::ptr::null()
        } else {
            bufs.as_ptr()
        };
        let words_ptr = if words.is_empty() {
            std::ptr::null()
        } else {
            words.as_ptr()
        };

        if self.num_workers == 1 || total_ctas == 1 {
            unsafe {
                entry(
                    bufs_ptr,
                    words_ptr,
                    grid[0],
                    grid[1],
                    grid[2],
                    block_x,
                    0,
                    1,
                    std::ptr::null_mut(),
                );
            }
            return;
        }

        let _lock = self.dispatch_lock.lock().unwrap();
        let expected_done = self.num_workers;
        self.shared.done_count.store(0, Ordering::Relaxed);
        self.shared.next_tile.store(0, Ordering::Relaxed);
        // SAFETY: Holding `dispatch_lock` and previous dispatch has completed.
        unsafe {
            *self.shared.job.get() = CpuPoolJob {
                entry: Some(entry),
                bufs_ptr,
                words_ptr,
                grid,
                block_x,
                num_workers: self.num_workers as u32,
            };
        }
        // Single RMW on `state` publishes the new generation AND observes any
        // worker that registered as parked before this increment.
        let prev_state = self.shared.state.fetch_add(POOL_GEN_INC, Ordering::AcqRel);
        if (prev_state & POOL_PARKED_MASK) > 0 {
            let _g = self.shared.park_mu.lock().unwrap();
            self.shared.park_cv.notify_all();
        }

        // All `num_workers` lanes (including worker 0) run on dedicated
        // pool-owned threads pinned once at creation, so the calling thread's
        // affinity mask is never mutated.
        while self.shared.done_count.load(Ordering::Acquire) < expected_done {
            std::hint::spin_loop();
        }
    }
}

impl Drop for CpuThreadPool {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering;
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.state.fetch_add(POOL_GEN_INC, Ordering::AcqRel);
        {
            let _g = self.shared.park_mu.lock().unwrap();
            self.shared.park_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{CpuIsa, CpuSimdEmitter};
    use crate::{SimtBuilder, SimtCmp};

    fn host_test_isa() -> CpuIsa {
        #[cfg(target_arch = "aarch64")]
        {
            CpuIsa::ArmNeonSdot
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            CpuIsa::X86Avx512Vnni
        }
    }

    #[test]
    fn multi_subgroup_barrier_cross_subgroup_smem_visibility_bit_exact() {
        const BLOCK_X: u32 = 32;
        const SHIFT: u32 = 17;

        let isa = host_test_isa();
        assert!(
            BLOCK_X > isa.native_simd_lanes(),
            "test must span multiple subgroups (block_x={BLOCK_X}, lanes={})",
            isa.native_simd_lanes()
        );

        let emitter = CpuSimdEmitter::new(isa, "rt2_multi_subgroup_barrier_smem");
        let out_u32_base = emitter.load_buf_base(0);
        let out_f32_base = emitter.load_buf_base(1);
        let smem_u32 = emitter.shared_alloc("s_u32", 64, BLOCK_X * 4);
        let smem_f32 = emitter.shared_alloc("s_f32", 64, BLOCK_X * 4);

        let tid = emitter.tid_x();
        let c4 = emitter.const_u32(4);
        let c7 = emitter.const_u32(7);
        let c13 = emitter.const_u32(13);
        let c_shift = emitter.const_u32(SHIFT);
        let c_block = emitter.const_u32(BLOCK_X);

        // Phase 0: each thread stores a unique u32 and f32 into its own SMEM slot.
        let my_off = emitter.mul_u32(tid, c4);
        let val_u32 = emitter.add_u32(emitter.mul_u32(tid, c7), c13);
        let val_f32_bits =
            emitter.bitcast_u32_to_f32(emitter.add_u32(val_u32, emitter.const_u32(0x3f80_0000)));
        emitter.st_shared_u32(emitter.add_u32(smem_u32, my_off), val_u32);
        emitter.st_shared_f32(emitter.add_u32(smem_f32, my_off), val_f32_bits);

        // Cross-subgroup CTA barrier: all subgroups must finish Phase 0 before ANY starts Phase 1.
        emitter.barrier();

        // Phase 1: each thread reads from another subgroup's SMEM slot `(tid + 17) % 32`.
        let peer_tid = emitter.rem_u32(emitter.add_u32(tid, c_shift), c_block);
        let peer_off = emitter.mul_u32(peer_tid, c4);
        let peer_u32 = emitter.ld_shared_u32(emitter.add_u32(smem_u32, peer_off));
        let peer_f32 = emitter.ld_shared_f32(emitter.add_u32(smem_f32, peer_off));
        emitter.st_global_u32(out_u32_base, my_off, peer_u32);
        emitter.st_global_f32(out_f32_base, my_off, peer_f32);

        let compiled = emitter
            .compile_native()
            .expect("multi-subgroup barrier kernel must compile cleanly");

        let mut out_u32 = vec![0xDEAD_BEEFu32; BLOCK_X as usize];
        let mut out_f32 = vec![0.0f32; BLOCK_X as usize];
        let bufs = [out_u32.as_mut_ptr() as u64, out_f32.as_mut_ptr() as u64];
        // SAFETY: Both output buffers hold `BLOCK_X` elements matching kernel stores.
        unsafe {
            compiled.call(&bufs, &[], [0, 0, 0], BLOCK_X);
        }

        for tid in 0..BLOCK_X {
            let peer = (tid + SHIFT) % BLOCK_X;
            let expected_u32 = peer * 7 + 13;
            let expected_f32_bits = expected_u32.wrapping_add(0x3f80_0000);
            assert_eq!(
                out_u32[tid as usize], expected_u32,
                "u32 mismatch at tid={tid} reading peer={peer}"
            );
            assert_eq!(
                out_f32[tid as usize].to_bits(),
                expected_f32_bits,
                "f32 bit mismatch at tid={tid} reading peer={peer}"
            );
        }
    }

    #[test]
    fn nested_barrier_multi_subgroup_control_flow_bit_exact() {
        use crate::{KernelMeta, PdlPolicy};

        let isa = host_test_isa();
        let lanes = isa.native_simd_lanes();
        // Non-multiple of `lanes` (> 2 subgroups) to exercise tail-masking AND
        // cross-subgroup shared memory visibility across if/else, for, and while.
        let block_x = lanes * 2 + 1;
        let meta = KernelMeta {
            block_threads: block_x,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: block_x * 4,
            pdl_policy: PdlPolicy::disabled(),
        };

        let em = CpuSimdEmitter::new(isa, "nested_barrier_multi_sg_all_cf");
        em.set_kernel_meta(meta);
        let out_base = em.load_buf_base(0);
        let flag = em.load_param_u32(0);
        let smem = em.shared_alloc("s_u32", 64, block_x * 4);
        let tid = em.tid_x();
        let c4 = em.const_u32(4);
        let c_bx = em.const_u32(block_x);
        let my_off = em.mul_u32(tid, c4);
        // Shift by `lanes` so every lane reads from a DIFFERENT subgroup!
        let peer_off = em.mul_u32(em.rem_u32(em.add_u32(tid, em.const_u32(lanes)), c_bx), c4);
        let acc = em.alloc_u32(em.const_u32(0));

        // 1. Nested `for_loop_u32` inside `if_else` (both `then` and `else` arms contain barriers).
        let flag_nz = em.cmp_u32(SimtCmp::Ne, flag, em.const_u32(0));
        em.if_else(
            flag_nz,
            |b| {
                b.for_loop_u32(b.const_u32(0), b.const_u32(3), b.const_u32(1), None, |b, iv| {
                    let v = b.add_u32(b.mul_u32(iv, b.const_u32(100)), tid);
                    b.st_shared_u32(b.add_u32(smem, my_off), v);
                    b.barrier();
                    let peer_val = b.ld_shared_u32(b.add_u32(smem, peer_off));
                    b.assign_u32(acc, b.add_u32(acc, peer_val));
                    b.barrier();
                    Ok(())
                })
            },
            |b| {
                let v = b.add_u32(tid, b.const_u32(77));
                b.st_shared_u32(b.add_u32(smem, my_off), v);
                b.barrier();
                let peer_val = b.ld_shared_u32(b.add_u32(smem, peer_off));
                b.assign_u32(acc, b.add_u32(acc, peer_val));
                b.barrier();
                Ok(())
            },
        )
        .expect("IR build nested if+for");

        // 2. `while_loop` with a barrier inside the body.
        let w_iv = em.alloc_u32(em.const_u32(0));
        em.while_loop(
            |b| Ok(b.cmp_u32(SimtCmp::Lt, w_iv, b.const_u32(2))),
            |b| {
                let v = b.add_u32(b.mul_u32(w_iv, b.const_u32(1000)), tid);
                b.st_shared_u32(b.add_u32(smem, my_off), v);
                b.barrier();
                let peer_val = b.ld_shared_u32(b.add_u32(smem, peer_off));
                b.assign_u32(acc, b.add_u32(acc, peer_val));
                b.barrier();
                b.assign_u32(w_iv, b.add_u32(w_iv, b.const_u32(1)));
                Ok(())
            },
        )
        .expect("IR build while");

        em.st_global_u32(out_base, my_off, acc);

        let compiled = em
            .compile_native()
            .expect("multi-subgroup nested barriers in if/for/while must compile cleanly");

        // Run with flag = 1 (then arm: 3 for iterations + 2 while iterations).
        let mut out = vec![0u32; block_x as usize];
        let bufs = [out.as_mut_ptr() as u64];
        let words_then = [1u64];
        // SAFETY: `out` has `block_x` u32 elements matching the kernel stores.
        unsafe {
            compiled.call(&bufs, &words_then, [0, 0, 0], block_x);
        }
        for l in 0..block_x {
            let peer = (l + lanes) % block_x;
            let expected_for = peer + (100 + peer) + (200 + peer);
            let expected_while = peer + (1000 + peer);
            assert_eq!(
                out[l as usize],
                expected_for + expected_while,
                "then-arm lane {l} mismatch"
            );
        }

        // Run with flag = 0 (else arm: 1 barrier + 2 while iterations).
        out.fill(0);
        let words_else = [0u64];
        // SAFETY: `out` has `block_x` u32 elements matching the kernel stores.
        unsafe {
            compiled.call(&bufs, &words_else, [0, 0, 0], block_x);
        }
        for l in 0..block_x {
            let peer = (l + lanes) % block_x;
            let expected_else = peer + 77;
            let expected_while = peer + (1000 + peer);
            assert_eq!(
                out[l as usize],
                expected_else + expected_while,
                "else-arm lane {l} mismatch"
            );
        }
    }

    #[test]
    fn nested_barrier_single_subgroup_uses_fast_path() {
        use crate::{KernelMeta, PdlPolicy};

        let isa = host_test_isa();
        let lanes = isa.native_simd_lanes();
        let meta = KernelMeta {
            block_threads: lanes,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: None,
            max_smem_bytes: 256,
            pdl_policy: PdlPolicy::disabled(),
        };

        // num_subgroups == 1 (block_threads == lanes): nested barriers inside
        // both `if_else` and `for_loop_u32` use the single-subgroup fast path
        // (no `seismic_sg_state_t` phase-split) and execute bit-exact.
        let em = CpuSimdEmitter::new(isa, "as7_nested_barrier_single_sg");
        em.set_kernel_meta(meta);
        let out_base = em.load_buf_base(0);
        let smem = em.shared_alloc("s_u32", 64, lanes * 4);
        let tid = em.tid_x();
        let c4 = em.const_u32(4);
        let c_lanes = em.const_u32(lanes);
        let my_off = em.mul_u32(tid, c4);
        let peer_off = em.mul_u32(em.rem_u32(em.add_u32(tid, em.const_u32(1)), c_lanes), c4);
        let acc = em.alloc_u32(em.const_u32(0));

        let cond = em.cmp_u32(SimtCmp::Lt, tid, c_lanes);
        em.if_else(
            cond,
            |b| {
                b.st_shared_u32(b.add_u32(smem, my_off), b.add_u32(tid, b.const_u32(10)));
                b.barrier();
                let peer_val = b.ld_shared_u32(b.add_u32(smem, peer_off));
                b.assign_u32(acc, b.add_u32(acc, peer_val));
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("IR build if_else");

        em.for_loop_u32(em.const_u32(0), em.const_u32(2), em.const_u32(1), None, |b, iv| {
            let v = b.add_u32(b.mul_u32(iv, b.const_u32(100)), tid);
            b.st_shared_u32(b.add_u32(smem, my_off), v);
            b.barrier();
            let peer_val = b.ld_shared_u32(b.add_u32(smem, peer_off));
            b.assign_u32(acc, b.add_u32(acc, peer_val));
            Ok(())
        })
        .expect("IR build for_loop_u32");

        em.st_global_u32(out_base, my_off, acc);

        let compiled = em
            .compile_native()
            .expect("nested barrier with num_subgroups == 1 must compile cleanly");
        assert!(
            compiled.c_source().contains("if (block_x > SEISMIC_LANES) abort();"),
            "single-subgroup nested-barrier kernel must enforce runtime block_x <= SEISMIC_LANES"
        );
        assert!(
            !compiled.c_source().contains("seismic_sg_state_t"),
            "single-subgroup nested-barrier kernel must avoid multi-subgroup phase-split overhead"
        );

        let mut out = vec![0u32; lanes as usize];
        let bufs = [out.as_mut_ptr() as u64];
        // SAFETY: `out` has `lanes` u32 elements matching the kernel stores.
        unsafe {
            compiled.call(&bufs, &[], [0, 0, 0], lanes);
        }
        for l in 0..lanes {
            let peer = (l + 1) % lanes;
            let expected = (peer + 10) + peer + (100 + peer);
            assert_eq!(out[l as usize], expected, "lane {l} mismatch");
        }
    }

    #[test]
    fn cpu_thread_pool_park_and_wake_no_deadlock() {
        use std::sync::atomic::{AtomicU64, Ordering};

        unsafe extern "C" fn record_worker(
            bufs: *const u64,
            _words: *const u64,
            _gx: u32,
            _gy: u32,
            _gz: u32,
            _bx: u32,
            worker_id: u32,
            _num_workers: u32,
            _next_tile: *mut u64,
        ) {
            let counter_ptr = unsafe { *bufs } as *const AtomicU64;
            unsafe {
                (*counter_ptr).fetch_add(1u64 << worker_id, Ordering::Relaxed);
            }
        }

        const WORKERS: usize = 4;
        let pool = super::CpuThreadPool::new(WORKERS);
        let mask_sum = AtomicU64::new(0);
        let bufs = [(&mask_sum as *const AtomicU64) as u64];
        let expected_per_dispatch = (1u64 << WORKERS) - 1;

        for iter in 0..40u64 {
            if iter % 5 == 0 {
                // Allow background workers to exhaust SPIN_ITERS and park on park_cv.
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            mask_sum.store(0, Ordering::Relaxed);
            // SAFETY: `bufs` points to `mask_sum` which outlives `dispatch_grid`,
            // and `record_worker` uses atomic fetch_add.
            unsafe {
                pool.dispatch_grid(record_worker, &bufs, &[], [WORKERS as u32, 1, 1], 1);
            }
            assert_eq!(
                mask_sum.load(Ordering::Relaxed),
                expected_per_dispatch,
                "missing worker lane on dispatch {iter}"
            );
        }
    }

    /// mk5fjk #7 witness: `sv_cvt_f32_to_s32_rz` must match the Rust/VM saturating
    /// contract (`NaN -> 0`, `>= +2^31 -> INT32_MAX`, `<= -2^31 -> INT32_MIN`)
    /// across AVX-512, NEON, and scalar fallback paths.
    #[test]
    fn mk5fjk_7_f32_to_s32_rz_matches_rust_saturating_contract() {
        #[cfg(target_arch = "aarch64")]
        let isa = CpuIsa::ArmNeonSdot;
        #[cfg(not(target_arch = "aarch64"))]
        let isa = CpuIsa::X86Avx512Vnni;

        let b = CpuSimdEmitter::new(isa, "mk5fjk_7_f32_to_s32");
        let in_buf = b.load_buf_base(0);
        let out_buf = b.load_buf_base(1);
        let off = b.mul_u32(b.tid_x(), b.const_u32(4));
        let xf = b.ld_global_f32(in_buf, off);
        let xi = b.cvt_f32_to_s32_rz(xf);
        let xu = b.bitcast_s32_to_u32(xi);
        b.st_global_u32(out_buf, off, xu);

        let src = b.finish_c_source();
        assert!(
            src.contains("_CMP_UNORD_Q")
                && src.contains("_CMP_GE_OQ")
                && src.contains("_mm512_set1_epi32(INT32_MAX)")
                && src.contains("_mm512_setzero_si512()"),
            "mk5fjk #7: AVX-512 sv_cvt_f32_to_s32_rz must handle NaN -> 0 and >= 2^31 -> INT32_MAX"
        );

        let compiled = b.compile_native().expect("compile mk5fjk_7_f32_to_s32");
        let inputs: [f32; 8] = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2_147_483_648.0f32,  // +2^31 -> i32::MAX
            2_147_483_520.0f32,  // largest f32 < 2^31 -> exact
            -2_147_483_648.0f32, // -2^31 -> i32::MIN
            3.9f32,
            -3.9f32,
        ];
        let expected: Vec<i32> = inputs.iter().map(|&x| x.trunc() as i32).collect();
        let lanes = b.subgroup_size() as usize;
        for chunk in 0..((inputs.len() + lanes - 1) / lanes) {
            let start = chunk * lanes;
            let count = (inputs.len() - start).min(lanes);
            let mut in_chunk = vec![0.0f32; lanes];
            in_chunk[..count].copy_from_slice(&inputs[start..start + count]);
            let mut out_chunk = vec![0i32; lanes];
            let bufs = [in_chunk.as_ptr() as u64, out_chunk.as_mut_ptr() as u64];
            // SAFETY: `in_chunk` and `out_chunk` have `lanes` elements and outlive the call.
            unsafe {
                compiled.call(&bufs, &[], [0, 0, 0], count as u32);
            }
            for i in 0..count {
                assert_eq!(
                    out_chunk[i],
                    expected[start + i],
                    "mk5fjk #7 mismatch for input {:?}: got {}, expected {}",
                    inputs[start + i],
                    out_chunk[i],
                    expected[start + i]
                );
            }
        }
    }

    /// mk5fjk #8 witness: process-wide CPU compiled kernel cache must deduplicate
    /// live `Arc`s, release the generated C source after compile, and unload/delete
    /// the `.so`/`.dylib` + evict the cache entry when the last `Arc` drops.
    #[test]
    fn mk5fjk_8_cached_cpu_kernel_drops_c_source_and_evicts_on_drop() {
        #[cfg(target_arch = "aarch64")]
        let isa = CpuIsa::ArmNeonSdot;
        #[cfg(not(target_arch = "aarch64"))]
        let isa = CpuIsa::X86Avx512Vnni;

        let b = CpuSimdEmitter::new(isa, "mk5fjk_8_weak_cache");
        let out_buf = b.load_buf_base(0);
        b.st_global_u32(out_buf, b.const_u32(0), b.const_u32(42));
        let c_src = b.finish_c_source();
        let digest = super::sha256_bytes(c_src.as_bytes());
        let key = (isa, "mk5fjk_8_weak_cache".to_string(), digest);

        let k1 = super::CompiledCpuKernel::compile_from_c_source_cached(
            isa,
            "mk5fjk_8_weak_cache".to_string(),
            c_src.clone(),
        )
        .expect("first cached compile");
        let k2 = super::CompiledCpuKernel::compile_from_c_source_cached(
            isa,
            "mk5fjk_8_weak_cache".to_string(),
            c_src,
        )
        .expect("second cached compile");

        assert!(
            std::sync::Arc::ptr_eq(&k1, &k2),
            "mk5fjk #8: live cached kernels must deduplicate via single-flight weak table"
        );
        assert!(
            k1.c_source().is_empty(),
            "mk5fjk #8: cached kernel must release generated C source after compilation"
        );
        assert_eq!(k1.c_source_digest(), &digest);
        let dylib_path = k1.dylib_path.clone();
        assert!(dylib_path.exists(), "dylib must exist while kernel Arc is live");

        drop(k1);
        drop(k2);

        assert!(
            !dylib_path.exists(),
            "mk5fjk #8: temporary dylib must be deleted when last Arc drops"
        );
        let guard = super::cpu_kernel_cache()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        assert!(
            !guard.contains_key(&key),
            "mk5fjk #8: cache entry must be evicted when last Arc drops"
        );
    }

    /// m9nrtr #5 witness: CPU `Exact` `exp2` (`sv_exp2_f32_exact`) must match
    /// Seismic `reference_math.rs:906` bit-for-bit, including `x = 15/8192 -> 0x3f80299d`.
    #[test]
    fn m9nrtr_5_cpu_exact_exp2_matches_reference_math_oracle() {
        #[cfg(target_arch = "aarch64")]
        let isa = CpuIsa::ArmNeonSdot;
        #[cfg(not(target_arch = "aarch64"))]
        let isa = CpuIsa::X86Avx512Vnni;

        let b = CpuSimdEmitter::new(isa, "m9nrtr_5_exact_exp2");
        b.set_exact_math(true);
        let in_buf = b.load_buf_base(0);
        let out_buf = b.load_buf_base(1);
        let off = b.mul_u32(b.tid_x(), b.const_u32(4));
        let xf = b.ld_global_f32(in_buf, off);
        let yf = b.exp2_f32(xf);
        b.st_global_f32(out_buf, off, yf);

        let compiled = b.compile_native().expect("compile m9nrtr_5_exact_exp2");
        let inputs: [f32; 8] = [
            15.0f32 / 8192.0f32,
            0.0f32,
            -0.5f32,
            1.5f32,
            -130.0f32,
            128.0f32,
            -150.0f32,
            f32::NAN,
        ];
        let lanes = b.subgroup_size() as usize;
        let mut results = Vec::new();
        for chunk in 0..((inputs.len() + lanes - 1) / lanes) {
            let start = chunk * lanes;
            let count = (inputs.len() - start).min(lanes);
            let mut in_chunk = vec![0.0f32; lanes];
            in_chunk[..count].copy_from_slice(&inputs[start..start + count]);
            let mut out_chunk = vec![0.0f32; lanes];
            let bufs = [in_chunk.as_ptr() as u64, out_chunk.as_mut_ptr() as u64];
            unsafe {
                compiled.call(&bufs, &[], [0, 0, 0], count as u32);
            }
            results.extend_from_slice(&out_chunk[..count]);
        }

        assert_eq!(
            results[0].to_bits(),
            0x3f80_299du32,
            "m9nrtr #5: Exact exp2(15/8192) must match reference_math.rs:906 (0x3f80299d), got 0x{:08x}",
            results[0].to_bits()
        );
        assert_eq!(results[1].to_bits(), 1.0f32.to_bits());
        assert_eq!(results[5].to_bits(), 0x7f80_0000u32, "exp2(128) -> +Inf");
        assert_eq!(results[6].to_bits(), 0.0f32.to_bits(), "exp2(-150) -> 0.0");
        assert_eq!(results[7].to_bits(), 0x7fc0_0000u32, "exp2(NaN) -> canonical qNaN");
    }

    #[test]
    fn cpu_q8_packet_matches_stored_grid_and_preserves_group_boundaries() {
        use super::super::{CpuExecMemory, CpuExecParams};

        let b = CpuSimdEmitter::new(host_test_isa(), "cpu_q8_packet");
        let input = b.load_buf_base(0);
        let output = b.load_buf_base(1);
        let mut x = vec![0.0_f32; 3 * 32 + 3];
        x[..5].copy_from_slice(&[127.0, 0.5, -0.5, 2.5, -2.5]);
        x[32] = f32::from_bits(1);
        x[63] = -f32::from_bits(1);
        x[64] = 127.0;
        x[95] = f32::INFINITY;
        x[96..].copy_from_slice(&[254.0, 1.0, -1.0]);
        for (packet, valid) in [32, 32, 32, 3].into_iter().enumerate() {
            let base = b.add_base_u64(input, b.const_u64(packet as u64 * 128));
            let (words, d) = b.quantize_cpu_q8(base, valid).unwrap();
            for (i, word) in words.into_iter().enumerate() {
                b.st_global_u32(output, b.const_u32((36 * packet + i * 4) as u32), word);
            }
            b.st_global_f32(output, b.const_u32((36 * packet + 32) as u32), d);
        }
        let mut vm = CpuExecMemory::new();
        vm.set_f32s(0, &x);
        vm.set_bytes(1, vec![0; 144]);
        b.execute(&mut vm, &CpuExecParams::default()).unwrap();
        let result = vm.bytes(1).unwrap();
        assert_eq!(&result[..5], &[127, 1, 255, 3, 253]);
        assert_eq!(vm.read_f32(1, 8).unwrap(), 1.0);
        assert_eq!(vm.read_f32(1, 17).unwrap().to_bits(), 1);
        assert_eq!((result[36], result[67]), (1, 255));
        assert!(result[72..104].iter().all(|&v| v == 0));
        assert!(vm.read_f32(1, 26).unwrap().is_nan());
        assert_eq!(&result[108..111], &[127, 1, 255]);
        assert!(result[111..140].iter().all(|&v| v == 0));
        assert_eq!(vm.read_f32(1, 35).unwrap(), 2.0);

        let compiled = b.compile_native().expect("compile CPU Q8 packet");
        let mut native = CpuExecMemory::new();
        native.set_f32s(0, &x);
        native.set_bytes(1, vec![0; 144]);
        compiled.execute_memory(&mut native, &CpuExecParams::default()).unwrap();
        assert_eq!(native.bytes(1).unwrap(), result);
    }

    /// m9nrtr #6 witness: `QuantizeSubblockI8` with `[NaN, 127.0, ...]` must produce
    /// `0i8` on lane 0 (matching CPU VM `interp.rs:1297`), never `-127i8`, across both
    /// AVX-512 and scalar C paths.
    #[test]
    fn m9nrtr_6_quantize_subblock_i8_nan_parity() {
        #[cfg(target_arch = "aarch64")]
        let isa = CpuIsa::ArmNeonSdot;
        #[cfg(not(target_arch = "aarch64"))]
        let isa = CpuIsa::X86Avx512Vnni;

        let b = CpuSimdEmitter::new(isa, "m9nrtr_6_quant_nan");
        let in_buf = b.load_buf_base(0);
        let q_out = b.load_buf_base(1);
        let sc_out = b.load_buf_base(2);
        let sum_out = b.load_buf_base(3);
        let (q_words, scale, x_sum) = b
            .quantize_subblock_i8(
                in_buf,
                b.const_u32(0),
                seismic_lang::types::DType::F32,
                32,
                true,
            )
            .expect("quantize_subblock_i8 supported");
        for (i, w) in q_words.iter().enumerate() {
            b.st_global_u32(q_out, b.const_u32((i * 4) as u32), *w);
        }
        b.st_global_f32(sc_out, b.const_u32(0), scale);
        b.st_global_f32(sum_out, b.const_u32(0), x_sum.unwrap());

        let c_src = b.finish_c_source();
        assert!(
            c_src.contains("_CMP_ORD_Q") && c_src.contains("_mm512_maskz_mov_ps"),
            "m9nrtr #6: AVX-512 sv_quantize_subblock_i8 must zero NaN lanes via _CMP_ORD_Q"
        );

        let mut x = vec![0.0f32; 32];
        x[0] = f32::NAN;
        x[1] = 127.0f32;

        // 1. CPU VM oracle (`interp.rs`)
        let mut x_bytes = Vec::with_capacity(32 * 4);
        for &v in &x {
            x_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut vm_mem = super::super::CpuExecMemory::new();
        vm_mem.set_bytes(0, x_bytes);
        vm_mem.set_bytes(1, vec![0u8; 32]);
        vm_mem.set_bytes(2, vec![0u8; 4]);
        vm_mem.set_bytes(3, vec![0u8; 4]);
        b.execute(&mut vm_mem, &super::super::CpuExecParams::default())
            .expect("VM execute m9nrtr_6");
        let vm_q = vm_mem.bytes(1).unwrap();
        let vm_sc = f32::from_le_bytes(vm_mem.bytes(2).unwrap()[0..4].try_into().unwrap());
        let vm_sum = f32::from_le_bytes(vm_mem.bytes(3).unwrap()[0..4].try_into().unwrap());
        assert_eq!(vm_q[0] as i8, 0, "VM lane 0 for NaN must be 0");
        assert_eq!(vm_q[1] as i8, 127, "VM lane 1 for 127.0 must be 127");

        // 2. Compiled native C (`c_emit.rs`)
        let compiled = b.compile_native().expect("compile m9nrtr_6_quant_nan");
        let mut c_q = vec![0u8; 32];
        let mut c_sc = [0.0f32; 1];
        let mut c_sum = [0.0f32; 1];
        let bufs = [
            x.as_ptr() as u64,
            c_q.as_mut_ptr() as u64,
            c_sc.as_mut_ptr() as u64,
            c_sum.as_mut_ptr() as u64,
        ];
        unsafe {
            compiled.call(&bufs, &[], [0, 0, 0], 1);
        }
        assert_eq!(
            c_q[0] as i8, 0,
            "m9nrtr #6: native C lane 0 for NaN must be 0 (not -127), got {}",
            c_q[0] as i8
        );
        assert_eq!(c_q, vm_q, "m9nrtr #6: native C quantized bytes must match VM");
        assert_eq!(c_sc[0].to_bits(), vm_sc.to_bits(), "m9nrtr #6: scale parity");
        assert_eq!(c_sum[0].to_bits(), vm_sum.to_bits(), "m9nrtr #6: x_sum parity");
    }

    /// mv5e2s #1 witness: a mutable byte delta initialized to 0 and updated to 64
    /// only on odd lanes inside a divergent `If` (`tid & 1 != 0`) MUST invalidate
    /// `LaneAffine` provenance so `base + 4*tid + widen(delta)` does NOT emit a
    /// contiguous vector load (`sv_ld_global_u32_contig`), and lane 1 reads
    /// `base + 68` (index 17), NOT `base + 4` (index 1).
    #[test]
    fn mv5e2s_1_divergent_masked_write_invalidates_lane_affine_contig_load() {
        #[cfg(target_arch = "aarch64")]
        let isa = CpuIsa::ArmNeonSdot;
        #[cfg(not(target_arch = "aarch64"))]
        let isa = CpuIsa::X86Avx512Vnni;

        let b = CpuSimdEmitter::new(isa, "mv5e2s_1_div_delta");
        let in_buf = b.load_buf_base(0);
        let out_buf = b.load_buf_base(1);
        let tid = b.tid_x();

        // Mutable delta = 0; if (tid & 1 != 0) { delta = 64; }
        let delta = b.const_u32(0);
        let c64 = b.const_u32(64);
        let odd_bit = b.and_u32(tid, b.const_u32(1));
        let is_odd = b.cmp_u32(SimtCmp::Ne, odd_bit, b.const_u32(0));
        b.if_else(
            is_odd,
            |b| {
                b.assign_u32(delta, c64);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("if_else");

        let tid_bytes = b.mul_u32(tid, b.const_u32(4));
        let base_plus_tid = b.add_base_u64(in_buf, b.cvt_u32_to_u64(tid_bytes));
        let addr = b.add_base_u64(base_plus_tid, b.cvt_u32_to_u64(delta));
        let val = b.ld_global_u32(addr, b.const_u32(0), false);
        b.st_global_u32(out_buf, tid_bytes, val);

        let c_src = b.finish_c_source();
        let body = c_src
            .split_once("void mv5e2s_1_div_delta")
            .map(|(_, r)| r)
            .unwrap_or(&c_src);
        assert!(
            !body.contains("sv_ld_global_u32_contig("),
            "mv5e2s #1: divergent masked write to delta must prevent sv_ld_global_u32_contig:\n{body}"
        );

        let compiled = b.compile_native().expect("compile mv5e2s_1_div_delta");
        let lanes = b.subgroup_size() as usize;
        let input: Vec<u32> = (0u32..64).map(|i| 0x1000 + i).collect();
        let mut output = vec![0u32; lanes];
        let bufs = [input.as_ptr() as u64, output.as_mut_ptr() as u64];
        unsafe {
            compiled.call(&bufs, &[], [0, 0, 0], lanes as u32);
        }
        for lane in 0..lanes {
            let expected_idx = if lane % 2 == 1 { lane + 16 } else { lane };
            assert_eq!(
                output[lane],
                input[expected_idx],
                "mv5e2s #1: lane {lane} must read base + {} (idx {expected_idx}), got 0x{:x}",
                expected_idx * 4,
                output[lane]
            );
        }
    }

    #[test]
    fn slice4b_true_scalar_uniform_regs_and_zero_branch_contiguous_loads() {
        for isa in [CpuIsa::X86Avx512Vnni, CpuIsa::ArmNeonSdot] {
            let lanes = isa.native_simd_lanes();
            let b = CpuSimdEmitter::new(isa, format!("slice4b_scalar_contig_{}", isa.target_str()));
            let x_base = b.load_buf_base(0);
            let y_base = b.load_buf_base(1);
            let k_iters = b.load_param_u32(0);
            let scale = b.load_param_f32(1);

            let tid = b.tid_x();
            let zero = b.const_u32(0);
            let one = b.const_u32(1);
            let c4 = b.const_u32(4);
            let stride_bytes = b.const_u64(u64::from(lanes) * 4);
            let lane_byte_off = b.mul_u32(tid, c4);
            let acc = b.alloc_f32(b.const_f32(0.0));

            b.for_loop_u32(zero, k_iters, one, None, |b, k| {
                let k_off = b.mul_u64(b.cvt_u32_to_u64(k), stride_bytes);
                let row_ptr = b.add_base_u64(x_base, k_off);
                let xv = b.ld_global_f32(row_ptr, lane_byte_off);
                let next = b.fma_f32(xv, scale, acc);
                b.assign_f32(acc, next);
                Ok(())
            })
            .expect("loop");
            b.st_global_f32(y_base, lane_byte_off, acc);

            let src = b.finish_c_source();
            let entry_name = b.c_entry_name();
            let body = src
                .split_once(&format!("void {entry_name}__cta("))
                .map(|(_, rest)| rest)
                .expect("kernel body");

            // 1. Uniform pointers, loop bounds, iterators, and scales must be true C scalars.
            assert!(
                body.contains("uint64_t u64_"),
                "uniform u64 pointers must be native uint64_t scalars:\n{body}"
            );
            assert!(
                body.contains("uint32_t u32_"),
                "uniform u32 loop bounds/iterators must be native uint32_t scalars:\n{body}"
            );
            assert!(
                body.contains("float f32_"),
                "uniform f32 scale must be a native float scalar:\n{body}"
            );
            assert!(
                !body.contains("sv_splat_u64("),
                "uniform u64 pointer arithmetic must emit ZERO sv_splat_u64:\n{body}"
            );
            assert!(
                !body.contains("sv_splat_u32(_iv_"),
                "uniform loop iterator must emit ZERO sv_splat_u32:\n{body}"
            );

            // 2. Proven affine-lane contiguous load & store must emit direct contig helpers
            //    with ZERO runtime contiguity checks or fallback gathers.
            assert!(
                body.contains("sv_ld_global_f32_contig("),
                "affine-lane F32 load must emit sv_ld_global_f32_contig:\n{body}"
            );
            assert!(
                body.contains("sv_st_global_f32_contig("),
                "affine-lane F32 store must emit sv_st_global_f32_contig:\n{body}"
            );
            assert!(
                !body.contains("sv_ld_global_f32("),
                "proven contiguous F32 load must NOT fall back to runtime-checked sv_ld_global_f32:\n{body}"
            );
            assert!(
                !body.contains("sv_st_global_f32("),
                "proven contiguous F32 store must NOT fall back to runtime-checked sv_st_global_f32:\n{body}"
            );

            if isa == host_test_isa() {
                let compiled = b.compile_native().expect("compile slice4b_scalar_contig");
                let k_cnt = 4u32;
                let n_elems = (k_cnt * lanes) as usize;
                let x: Vec<f32> = (0..n_elems).map(|i| (i as f32) * 0.25 - 1.5).collect();
                let mut y = vec![0.0f32; lanes as usize];
                let scale_val = 1.75f32;
                let bufs = [x.as_ptr() as u64, y.as_mut_ptr() as u64];
                let words = [u64::from(k_cnt), u64::from(scale_val.to_bits())];
                unsafe {
                    compiled.call(&bufs, &words, [0, 0, 0], lanes);
                }
                for l in 0..(lanes as usize) {
                    let mut expected = 0.0f32;
                    for k in 0..(k_cnt as usize) {
                        expected = x[k * (lanes as usize) + l].mul_add(scale_val, expected);
                    }
                    assert_eq!(
                        y[l].to_bits(),
                        expected.to_bits(),
                        "lane {l} mismatch: got={}, expected={expected}",
                        y[l]
                    );
                }
            }
        }
    }

    #[test]
    fn neon_4lane_tid_and_7_preserves_linear_contiguous_load() {
        // 4-lane NEON (`packet_width = 4`): `tid_x & 7` has packet bases 0 and 4 mod 8,
        // both of which yield contiguous 4-lane runs `[0..4]` and `[4..8]` (`Linear { stride: 1 }`).
        let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "neon_tid_and_7_contig");
        let x_base = b.load_buf_base(0);
        let y_base = b.load_buf_base(1);
        let tid = b.tid_x();
        let masked = b.and_u32(tid, b.const_u32(7));
        let byte_off = b.mul_u32(masked, b.const_u32(4));
        let v = b.ld_global_f32(x_base, byte_off);
        b.st_global_f32(y_base, b.mul_u32(tid, b.const_u32(4)), v);

        let src = b.finish_c_source();
        let body = src
            .split_once("void neon_tid_and_7_contig__cta(")
            .map(|(_, rest)| rest)
            .expect("kernel body");
        assert!(
            body.contains("sv_ld_global_f32_contig("),
            "4-lane NEON `tid_x & 7` must preserve Linear {{ stride: 1 }} and emit sv_ld_global_f32_contig:\n{body}"
        );
        assert!(
            !body.contains("sv_ld_global_f32("),
            "4-lane NEON `tid_x & 7` must NOT fall back to gather sv_ld_global_f32:\n{body}"
        );

        // Negative soundness check: `(tid_x + 1) & 7` wraps at packet base 4 (`[5, 6, 7, 0]`)
        // and must NOT be proved contiguous.
        let b_unaligned = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "neon_tid_plus1_and_7");
        let x_base_u = b_unaligned.load_buf_base(0);
        let y_base_u = b_unaligned.load_buf_base(1);
        let tid_u = b_unaligned.tid_x();
        let shifted = b_unaligned.add_u32(tid_u, b_unaligned.const_u32(1));
        let masked_u = b_unaligned.and_u32(shifted, b_unaligned.const_u32(7));
        let byte_off_u = b_unaligned.mul_u32(masked_u, b_unaligned.const_u32(4));
        let v_u = b_unaligned.ld_global_f32(x_base_u, byte_off_u);
        b_unaligned.st_global_f32(y_base_u, b_unaligned.mul_u32(tid_u, b_unaligned.const_u32(4)), v_u);

        let src_u = b_unaligned.finish_c_source();
        let body_u = src_u
            .split_once("void neon_tid_plus1_and_7__cta(")
            .map(|(_, rest)| rest)
            .expect("kernel body");
        assert!(
            !body_u.contains("sv_ld_global_f32_contig("),
            "unaligned `(tid_x + 1) & 7` wraps inside a 4-lane packet and must NOT emit contig load:\n{body_u}"
        );

        // Execute across 2 packets (block_dim_x = 8) on host when running on ARM NEON.
        if host_test_isa() == CpuIsa::ArmNeonSdot {
            let compiled = b.compile_native().expect("compile neon_tid_and_7_contig");
            let x: Vec<f32> = (0..8).map(|i| (i as f32) * 10.0 + 1.0).collect();
            let mut y = vec![0.0f32; 8];
            let bufs = [x.as_ptr() as u64, y.as_mut_ptr() as u64];
            unsafe {
                compiled.call(&bufs, &[], [0, 0, 0], 8);
            }
            assert_eq!(y, x, "4-lane NEON `tid_x & 7` across 2 packets must match x[0..8]");
        }
    }

    #[test]
    fn avx512_rows8_packed12_u8_stride3div2_and_grid_cx_outer() {
        // 16-lane AVX-512 Rows8 12-bit packed scale+min addressing:
        // `bit_off = ((sub << 3) + (tid & 7)) * 12`, `byte_off = bit_off >> 3`, and `byte_off + 1`
        // must both be proved `HalfLinear8Stride3Div2` and emit branchless
        // `sv_ld_global_u8_stride3div2_8x2` (zero dynamic `sv_ld_global_u8` gathers).
        let b = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "avx512_packed12_scales");
        let base = b.load_buf_base(0);
        let out_base = b.load_buf_base(1);
        let tid = b.tid_x();
        let tile = b.shr_u32(tid, b.const_u32(3));
        let tile_base = b.add_base_u64(base, b.mul_wide_u32(tile, b.const_u32(96)));
        let r_in_tile = b.and_u32(tid, b.const_u32(7));
        let acc = b.alloc_u32(b.const_u32(0));
        b.for_loop_u32(b.const_u32(0), b.const_u32(8), b.const_u32(1), Some(1), |b, sub| {
            let idx = b.add_u32(b.shl_u32(sub, b.const_u32(3)), r_in_tile);
            let bit_off = b.mul_u32(idx, b.const_u32(12));
            let byte_off = b.shr_u32(bit_off, b.const_u32(3));
            let b0 = b.ld_global_u8(tile_base, byte_off);
            let b1 = b.ld_global_u8(tile_base, b.add_u32(byte_off, b.const_u32(1)));
            let pair = b.or_u32(b0, b.shl_u32(b1, b.const_u32(8)));
            b.assign_u32(acc, b.add_u32(acc, pair));
            Ok(())
        })
        .expect("for_loop_u32");
        b.st_global_u32(out_base, b.mul_u32(tid, b.const_u32(4)), acc);

        let src = b.finish_c_source();
        let (body, grid) = src
            .split_once("void avx512_packed12_scales__grid(")
            .expect("grid wrapper");
        let fn_body = body
            .split_once("void avx512_packed12_scales__cta(")
            .map(|(_, rest)| rest)
            .expect("kernel body");
        assert_eq!(
            fn_body.matches("sv_ld_global_u8_stride3div2_8x2(").count(),
            2,
            "both byte_off and byte_off+1 loads must emit static sv_ld_global_u8_stride3div2_8x2:\n{fn_body}"
        );
        assert!(
            !fn_body.contains("sv_ld_global_u8("),
            "packed 12-bit scale loads must NOT fall back to dynamic gather sv_ld_global_u8:\n{fn_body}"
        );
        assert!(
            grid.contains("__atomic_fetch_add(next_tile, 1ULL, __ATOMIC_RELAXED)")
                && grid.contains("for (uint32_t cy = 0u; cy < grid_y; ++cy)")
                && grid.contains("uint32_t cx = (uint32_t)(tile % (uint64_t)grid_x);"),
            "__grid must use atomic cx-only work-stealing with cy inner sweep for L2 weight reuse:\n{grid}"
        );
    }

    #[test]
    fn grid_uses_atomic_cx_only_work_stealing_and_executes_exact_grid() {
        let b = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "cx_steal_grid_test");
        let out_base = b.load_buf_base(0);
        let cx = b.ctaid_x();
        let cy = b.ctaid_y();
        let cz = b.ctaid_z();
        let tid = b.tid_x();
        let is_lane0 = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
        b.if_else(
            is_lane0,
            |b| {
                // Linear index: (cz * 5 + cy) * 16 + cx
                let yz = b.add_u32(b.mul_u32(cz, b.const_u32(5)), cy);
                let idx = b.add_u32(b.mul_u32(yz, b.const_u32(16)), cx);
                let off = b.mul_u32(idx, b.const_u32(4));
                let val = b.add_u32(idx, b.const_u32(1));
                b.st_global_u32(out_base, off, val);
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("if_else");

        let src = b.finish_c_source();
        let (_, grid) = src
            .split_once("void cx_steal_grid_test__grid(")
            .expect("grid wrapper");
        assert!(
            grid.contains("__atomic_fetch_add(next_tile, 1ULL, __ATOMIC_RELAXED)")
                && grid.contains("for (uint32_t cy = 0u; cy < grid_y; ++cy)"),
            "expected atomic cx-only work-stealing in __grid:\n{grid}"
        );

        #[cfg(unix)]
        {
            let isa = if cfg!(target_arch = "aarch64") {
                CpuIsa::ArmNeonSdot
            } else {
                CpuIsa::X86Avx512Vnni
            };
            let b_live = CpuSimdEmitter::new(isa, "cx_steal_grid_live");
            let out_base = b_live.load_buf_base(0);
            let cx = b_live.ctaid_x();
            let cy = b_live.ctaid_y();
            let cz = b_live.ctaid_z();
            let tid = b_live.tid_x();
            let is_lane0 = b_live.cmp_u32(SimtCmp::Eq, tid, b_live.const_u32(0));
            b_live
                .if_else(
                    is_lane0,
                    |b| {
                        let yz = b.add_u32(b.mul_u32(cz, b.const_u32(5)), cy);
                        let idx = b.add_u32(b.mul_u32(yz, b.const_u32(16)), cx);
                        let off = b.mul_u32(idx, b.const_u32(4));
                        let val = b.add_u32(idx, b.const_u32(1));
                        b.st_global_u32(out_base, off, val);
                        Ok(())
                    },
                    |_| Ok(()),
                )
                .expect("if_else");
            let compiled = b_live.compile_native().expect("compile live");
            let pool = super::CpuThreadPool::new(4);
            let mut out = vec![0u32; 16 * 5 * 2];
            let bufs = [out.as_mut_ptr() as u64];
            unsafe {
                compiled.call_grid_parallel(&pool, &bufs, &[], [16, 5, 2], isa.native_simd_lanes());
            }
            for (i, &got) in out.iter().enumerate() {
                assert_eq!(got, (i + 1) as u32, "CTA {i} missed or corrupted");
            }
        }
    }

    #[test]
    fn physical_core_detection_is_bounded_and_positive() {
        let logical = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1);
        let physical = super::CpuThreadPool::detected_physical_cores();
        assert!(
            physical >= 1 && physical <= logical,
            "detected physical cores ({physical}) must be in 1..={logical}"
        );
    }

    #[test]
    #[should_panic(expected = "CPU MmaStep emitter does not support operand A element type")]
    fn cpu_mma_step_fails_closed_on_unsupported_mma_elem() {
        use super::super::ir::{CpuMmaOperand, CpuOp};
        use super::super::CpuMmaAcc;
        use seismic_operand::recipe::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport,
        };
        let b = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "unsupported_mma_elem");
        let zero = b.const_u32(0);
        let atom = MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 8,
            a: MatrixElem::TF32,
            b: MatrixElem::TF32,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Thread,
            required_subgroup_size: None,
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let acc = CpuMmaAcc {
            tile_id: 0,
            spec: atom.clone(),
            mr: 16,
            nr: 16,
            nr_vecs: 4,
            za_tile: 0,
        };
        b.state.borrow_mut().block_stack[0].push(CpuOp::MmaStep {
            spec: atom,
            a: CpuMmaOperand::SmemTile {
                offset: zero,
                row_stride_bytes: 32,
                transpose: false,
                elem_dtype: MatrixElem::TF32,
            },
            b: CpuMmaOperand::SmemTile {
                offset: zero,
                row_stride_bytes: 64,
                transpose: false,
                elem_dtype: MatrixElem::TF32,
            },
            acc,
        });
        let _ = b.finish_c_source();
    }

    #[test]
    fn inline_cta_conditional_smem_chunked_grid_and_prefetch_aarch64() {
        // 1. 0-SMEM kernel: static inline __cta, no smem/memset, chunked __grid, both x86 & aarch64 prefetch.
        let b = CpuSimdEmitter::new(host_test_isa(), "lane127_zero_smem");
        let base = b.load_buf_base(0);
        let cx = b.ctaid_x();
        let tid = b.tid_x();
        b.prefetch_global(base, b.const_u32(256));
        let is_lane0 = b.cmp_u32(SimtCmp::Eq, tid, b.const_u32(0));
        b.if_else(
            is_lane0,
            |b| {
                b.st_global_u32(base, b.mul_u32(cx, b.const_u32(4)), b.add_u32(cx, b.const_u32(7)));
                Ok(())
            },
            |_| Ok(()),
        )
        .expect("if_else");

        let src = b.finish_c_source();
        assert!(
            src.contains("static inline void lane127_zero_smem__cta("),
            "expected static inline __cta body"
        );
        assert!(
            !src.contains("uint8_t smem["),
            "0-SMEM kernel must not emit smem[] or memset(smem, ...)"
        );
        assert!(
            src.contains("__builtin_prefetch(") && src.contains("_mm_prefetch("),
            "PrefetchGlobal must emit both x86-64 _mm_prefetch and aarch64 __builtin_prefetch"
        );
        let (_, grid) = src
            .split_once("void lane127_zero_smem__grid(")
            .expect("grid wrapper");
        assert!(
            grid.contains("__atomic_fetch_add(next_tile, chunk, __ATOMIC_RELAXED)")
                && grid.contains("lane127_zero_smem__cta(")
                && !grid.contains("lane127_zero_smem("),
            "__grid must call static inline __cta with chunked stealing:\n{grid}"
        );

        // 2. SMEM-using kernel: emits smem[].
        let b_smem = CpuSimdEmitter::new(host_test_isa(), "lane127_with_smem");
        let s = b_smem.shared_alloc("s", 64, 64);
        b_smem.st_shared_u32(s, b_smem.const_u32(1));
        assert!(
            b_smem.finish_c_source().contains("uint8_t smem[64];"),
            "kernel with shared_alloc must emit smem[]"
        );

        // 3. Live execution: both 1-CTA fast path and multi-CTA 1D chunked grid.
        #[cfg(unix)]
        {
            let compiled = b.compile_native().expect("compile lane127_zero_smem");
            let pool = super::CpuThreadPool::new(4);
            let mut out1 = vec![0u32; 1];
            let bufs1 = [out1.as_mut_ptr() as u64];
            unsafe {
                compiled.call_grid_parallel(
                    &pool,
                    &bufs1,
                    &[],
                    [1, 1, 1],
                    host_test_isa().native_simd_lanes(),
                );
            }
            assert_eq!(out1, vec![7], "1-CTA fast path must execute CTA (0,0,0)");

            let mut out128 = vec![0u32; 128];
            let bufs128 = [out128.as_mut_ptr() as u64];
            unsafe {
                compiled.call_grid_parallel(
                    &pool,
                    &bufs128,
                    &[],
                    [128, 1, 1],
                    host_test_isa().native_simd_lanes(),
                );
            }
            for (i, &got) in out128.iter().enumerate() {
                assert_eq!(got, (i as u32) + 7, "1D chunked CTA {i} mismatch");
            }
        }
    }

    #[test]
    fn packed_dot_c_requires_each_sign_mode() {
        use seismic_operand::recipe::PackedDotSignMode::{MixedSignedness, SignedSigned, UnsignedUnsigned};

        for mode in [SignedSigned, UnsignedUnsigned, MixedSignedness] {
            let mut target = super::CpuTarget::from_isa(CpuIsa::ArmNeonSdot);
            target.packed_dots[0].sign_modes = vec![mode];
            let source = CpuSimdEmitter::with_target(target, "packed_dot_permissions")
                .try_finish_c_source()
                .unwrap();
            for (op, required) in [
                ("SDOT", SignedSigned),
                ("UDOT", UnsignedUnsigned),
                ("USDOT", MixedSignedness),
            ] {
                let enabled = u8::from(mode == required);
                assert!(source.contains(&format!("#define SEISMIC_TARGET_ARM_{op} {enabled}\n")));
            }
        }
    }

    #[test]
    fn x86_amx_tile_intrinsics_capability_gated_in_c_emit() {
        use seismic_operand::recipe::{
            ExecutionModeEdge, ExecutionModeKind, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
            MatrixLayoutTransparency, MatrixScaleSupport, PackedDotSignMode, PackedDotSpec,
            StorageCapabilities, SubgroupContract, SubgroupOps,
        };
        use seismic_operand::{
            CpuArchKind, DeviceCapabilities, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
            OnChipHierarchySpec, PhysicalIdentity,
        };
        use crate::{MmaFragRole, MmaOperand};

        let make_spec = |atoms: Vec<MatrixAtomSpec>, edges: Vec<ExecutionModeEdge>| {
            DeviceSpec::try_new(
                PhysicalIdentity::Uuid([0xAB; 16]),
                DeviceCapabilities {
                    subgroup: SubgroupContract::NoSubgroup,
                    subgroup_ops: SubgroupOps::NONE,
                    matrix_atoms: atoms,
                    packed_dots: vec![PackedDotSpec {
                        lanes_per_acc: 4,
                        input_bits: 8,
                        intermediate_bits: 32,
                        acc_bits: 32,
                        saturates_intermediate: false,
                        saturates_acc: false,
                        packed_4x8_input: true,
                        hardware_accelerated: true,
                        sign_modes: vec![PackedDotSignMode::MixedSignedness],
                    }],
                    storage: StorageCapabilities::default(),
                    execution_mode_edges: edges,
                    float_controls: Default::default(),
                },
                HardExecutionLimits {
                    max_threads_per_cta: 64,
                    max_subgroups_per_cta: None,
                    max_local_size: [64, 64, 64],
                    residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                        max_ctas_per_sm: 1,
                        max_warps_per_sm: 4,
                        max_regs_per_thread: 32,
                        max_regs_per_sm: 65_536,
                        reg_alloc_granularity: 1,
                    }),
                    max_smem_bytes_per_cta: 64 * 1024,
                    max_static_smem_bytes_per_cta: 64 * 1024,
                    reserved_smem_bytes_per_cta: 0,
                    max_param_bytes: 4096,
                    max_grid_dim: [65535, 65535, 65535],
                    min_buffer_alignment_bytes: 16,
                    supports_in_dispatch_host_poll: true,
                },
                DialectVersionFloor::CpuIsa {
                    simd_lanes: 16,
                    arch: CpuArchKind::X86_64,
                },
                OnChipHierarchySpec::default(),
            )
            .expect("valid test x86-64 DeviceSpec")
        };

        let make_atom = |m, n, k, a, b, acc, mode_edge_index| MatrixAtomSpec {
            m,
            n,
            k,
            a,
            b,
            acc,
            scope: MatrixAtomScope::Thread,
            required_subgroup_size: None,
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index,
            loader_a: None,
            loader_b: None,
        };

        let amx_edge = ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig,
            enter_cost_ns: 60,
            exit_cost_ns: 40,
            clobbers_vector_regs: false,
            cluster_shared_unit: false,
        };
        let amx_s8 = make_atom(16, 16, 64, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, Some(0));
        let amx_bf16 = make_atom(16, 16, 32, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, Some(0));
        let amx_f16 = make_atom(16, 16, 32, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, Some(0));
        let non_amx_s8 = make_atom(16, 16, 64, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, None);

        // 1. AMX S8 (2D SmemTile): emits _tile_loadconfig / _tile_zero / _tile_loadd / _tile_dpbssd / _tile_stored / _tile_release
        //    and NEVER emits _tile_dpbf16ps / _tile_dpfp16ps when only S8 atom is advertised.
        let s8_spec = make_spec(vec![amx_s8.clone()], vec![amx_edge]);
        let em_s8 = CpuSimdEmitter::from_device_spec(&s8_spec, "amx_c_s8_2d").unwrap();
        assert!(em_s8.target().has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32));
        assert!(!em_s8.target().has_x86_amx_atom(MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32));
        let smem_a = em_s8.shared_alloc("a", 16 * 64, 64);
        let smem_b = em_s8.shared_alloc("b", 64 * 16, 64);
        let acc = em_s8.mma_zero(&amx_s8).unwrap();
        let acc = em_s8
            .mma_step(
                &amx_s8,
                &MmaOperand::SmemTile {
                    offset: smem_a,
                    row_stride_bytes: 64,
                    transpose: false,
                    elem_dtype: MatrixElem::S8,
                },
                &MmaOperand::SmemTile {
                    offset: smem_b,
                    row_stride_bytes: 16,
                    transpose: false,
                    elem_dtype: MatrixElem::S8,
                },
                acc,
                None,
            )
            .unwrap();
        let out_base = em_s8.load_buf_base(0);
        em_s8
            .mma_store_global_masked(
                &amx_s8,
                &acc,
                out_base,
                em_s8.const_u32(0),
                em_s8.const_u64(64),
                em_s8.const_u32(16),
                em_s8.const_u32(16),
            )
            .unwrap();
        let s8_c = em_s8.try_finish_c_source().unwrap();
        assert!(s8_c.contains("#define SEISMIC_TARGET_X86_AMX 1"));
        assert!(s8_c.contains("#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__) && defined(__AMX_INT8__)"));
        assert!(s8_c.contains("#elif defined(SEISMIC_AVX512)"));
        let idx_cfg = s8_c.find("_tile_loadconfig(").expect("missing _tile_loadconfig");
        let idx_zero = s8_c.find("_tile_zero(0)").expect("missing _tile_zero");
        assert_eq!(s8_c.matches("_tile_loadd(").count(), 1, "all reads use the panel boundary");
        let idx_load = s8_c.find("SEISMIC_TILE_LOAD(4,").expect("missing tile load");
        let idx_dp = s8_c.find("_tile_dpbssd(0, 4, 6)").expect("missing _tile_dpbssd");
        let idx_store = s8_c.rfind("_tile_stored(0,").expect("missing _tile_stored");
        let idx_rel = s8_c.find("_tile_release()").expect("missing _tile_release");
        assert!(
            idx_cfg < idx_zero && idx_zero < idx_load && idx_load < idx_dp && idx_dp < idx_store && idx_store < idx_rel,
            "AMX C intrinsic bracketing order violated"
        );
        assert_eq!(s8_c.matches("_tile_loadconfig(").count(), 1);
        assert_eq!(s8_c.matches("_tile_release()").count(), 1);
        assert!(!s8_c.contains("_tile_dpbf16ps("), "S8-only AMX target must not emit _tile_dpbf16ps");
        assert!(!s8_c.contains("_tile_dpfp16ps("), "S8-only AMX target must not emit _tile_dpfp16ps");

        // 2. AMX BF16 (2D DeviceTensorTile + explicit TileConfig scope): emits _tile_dpbf16ps.
        let bf16_spec = make_spec(vec![amx_bf16.clone(), amx_f16.clone()], vec![amx_edge]);
        let em_bf16 = CpuSimdEmitter::from_device_spec(&bf16_spec, "amx_c_bf16_f16").unwrap();
        let a_base = em_bf16.load_buf_base(0);
        let b_base = em_bf16.load_buf_base(1);
        em_bf16
            .with_execution_mode_scope(amx_edge, |b| {
                let acc_bf = b.mma_zero(&amx_bf16)?;
                let _acc_bf = b.mma_step(
                    &amx_bf16,
                    &MmaOperand::DeviceTensorTile {
                        base: a_base,
                        byte_offset: b.const_u64(0),
                        rows: b.const_u32(16),
                        cols: b.const_u32(32),
                        row_stride_elems: b.const_u32(32),
                        transpose: false,
                        elem_dtype: MatrixElem::BF16,
                        access_mode: Default::default(),
                    },
                    &MmaOperand::DeviceTensorTile {
                        base: b_base,
                        byte_offset: b.const_u64(0),
                        rows: b.const_u32(16),
                        cols: b.const_u32(32),
                        row_stride_elems: b.const_u32(32),
                        transpose: true,
                        elem_dtype: MatrixElem::BF16,
                        access_mode: Default::default(),
                    },
                    acc_bf,
                    None,
                )?;
                let acc_fp = b.mma_zero(&amx_f16)?;
                let fa = b.mma_pack_fragment(MmaFragRole::A, MatrixElem::F16, &[b.const_u32(0x3C00_3C00)])?;
                let fb = b.mma_pack_fragment(MmaFragRole::B, MatrixElem::F16, &[b.const_u32(0x3C00_3C00)])?;
                let _acc_fp = b.mma_step(
                    &amx_f16,
                    &MmaOperand::OpaqueFragment(fa),
                    &MmaOperand::OpaqueFragment(fb),
                    acc_fp,
                    None,
                )?;
                Ok(())
            })
            .unwrap();
        let bf16_c = em_bf16.try_finish_c_source().unwrap();
        assert!(bf16_c.contains("_tile_loadconfig("));
        assert!(bf16_c.contains("_tile_zero(0)"));
        assert!(bf16_c.contains("_tile_zero(1)"));
        assert!(bf16_c.contains("_tile_loadd("));
        assert!(bf16_c.contains("#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__) && defined(__AMX_BF16__)"));
        assert!(bf16_c.contains("_tile_dpbf16ps(0, 4, 6)"));
        assert!(bf16_c.contains("#if SEISMIC_TARGET_X86_AMX && defined(__AMX_TILE__) && defined(__AMX_FP16__)"));
        assert!(bf16_c.contains("_tile_dpfp16ps(1, 4, 6)"));
        assert!(bf16_c.contains("_tile_stored("));
        assert!(bf16_c.contains("_tile_release()"));
        assert!(!bf16_c.contains("_tile_dpbssd("));

        // 3. Non-AMX AVX-512 target (`has_x86_amx_atom` == false): NEVER emits ANY `_tile_*` intrinsic.
        let no_amx_spec = make_spec(vec![non_amx_s8.clone()], Vec::new());
        let em_no_amx = CpuSimdEmitter::from_device_spec(&no_amx_spec, "avx512_no_amx_s8").unwrap();
        assert!(!em_no_amx.target().has_x86_amx());
        assert!(!em_no_amx.target().has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32));
        let sa = em_no_amx.shared_alloc("a", 16 * 64, 64);
        let sb = em_no_amx.shared_alloc("b", 64 * 16, 64);
        let acc_no = em_no_amx.mma_zero(&non_amx_s8).unwrap();
        let _acc_no = em_no_amx
            .mma_step(
                &non_amx_s8,
                &MmaOperand::SmemTile {
                    offset: sa,
                    row_stride_bytes: 64,
                    transpose: false,
                    elem_dtype: MatrixElem::S8,
                },
                &MmaOperand::SmemTile {
                    offset: sb,
                    row_stride_bytes: 16,
                    transpose: false,
                    elem_dtype: MatrixElem::S8,
                },
                acc_no,
                None,
            )
            .unwrap();
        let no_amx_c = em_no_amx.try_finish_c_source().unwrap();
        assert!(no_amx_c.contains("#define SEISMIC_TARGET_X86_AMX 0"));
        for forbidden in [
            "_tile_loadconfig",
            "_tile_zero",
            "_tile_loadd",
            "_tile_dpbssd",
            "_tile_dpbf16ps",
            "_tile_dpfp16ps",
            "_tile_stored",
            "_tile_release",
        ] {
            assert!(
                !no_amx_c.contains(forbidden),
                "non-AMX target MUST NOT emit `{forbidden}`"
            );
        }

        // Synthetic targets exercise the native compiler guard too. A
        // cross-host build must refuse an instruction its compiler lacks.
        #[cfg(unix)]
        for (name, source) in [("amx_c_s8_2d", s8_c), ("amx_c_bf16_f16", bf16_c)] {
            if let Err(error) = super::CompiledCpuKernel::compile_from_c_source(
                CpuIsa::X86Avx512Vnni, name.into(), source,
            ) {
                assert!(error.contains("selected AMX instruction unavailable to the native compiler"), "{error}");
            }
        }
    }

    #[test]
    fn cpu_mma_step_emits_simd_microkernels_zero_scalar_triple_loop_and_matches_reference() {
        use crate::MmaOperand;
        use seismic_operand::recipe::{
            MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency,
            MatrixScaleSupport,
        };

        fn make_spec(m: u32, n: u32, k: u32, elem: MatrixElem, acc: MatrixElem) -> MatrixAtomSpec {
            MatrixAtomSpec {
                m,
                n,
                k,
                a: elem,
                b: elem,
                acc,
                scope: MatrixAtomScope::Thread,
                required_subgroup_size: None,
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::ExplicitLaneMap,
                saturating_accumulation: false,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            }
        }

        fn f32_to_f16_bits(v: f32) -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = bits & 0x007F_FFFF;
            if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
            }
        }

        fn f16_bits_to_f32(h: u16) -> f32 {
            let sign = ((h as u32) & 0x8000) << 16;
            let exp = ((h >> 10) & 0x1F) as i32;
            let mant = (h & 0x03FF) as u32;
            if exp == 0 {
                f32::from_bits(sign)
            } else if exp == 31 {
                f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
            } else {
                f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
            }
        }

        fn f32_to_bf16_bits(v: f32) -> u16 {
            (v.to_bits() >> 16) as u16
        }

        fn bf16_bits_to_f32(b: u16) -> f32 {
            f32::from_bits((b as u32) << 16)
        }

        // 1. Structural C11 emission check on non-AMX AVX-512 VNNI (Zen 4 profile):
        //    Every contraction dtype (F32, F16, BF16, S8) in both NT and NN MUST
        //    dispatch to its single-owner SIMD microkernel and NEVER emit the inline
        //    scalar triple loop into the CTA body.
        for (elem, acc, b_tr, expected_fn) in [
            (MatrixElem::F32, MatrixElem::F32, true, "seismic_mma_step_f32_nt("),
            (MatrixElem::F32, MatrixElem::F32, false, "seismic_mma_step_f32_nn("),
            (MatrixElem::F16, MatrixElem::F32, true, "seismic_mma_step_f16_nt("),
            (MatrixElem::F16, MatrixElem::F32, false, "seismic_mma_step_f16_nn("),
            (MatrixElem::BF16, MatrixElem::F32, true, "seismic_mma_step_bf16_nt("),
            (MatrixElem::BF16, MatrixElem::F32, false, "seismic_mma_step_bf16_nn("),
            (MatrixElem::S8, MatrixElem::S32, true, "seismic_mma_step_s8_nt("),
            (MatrixElem::S8, MatrixElem::S32, false, "seismic_mma_step_s8_nn("),
        ] {
            let spec = make_spec(16, 16, 64, elem, acc);
            let kname = format!("zen4_simd_{elem:?}_{}", if b_tr { "nt" } else { "nn" });
            let em = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, &kname);
            let a_base = em.load_buf_base(0);
            let b_base = em.load_buf_base(1);
            let c_base = em.load_buf_base(2);
            let tile = em.mma_zero(&spec).unwrap();
            let (b_rows, b_cols, b_stride) = if b_tr { (16, 64, 64) } else { (64, 16, 16) };
            let tile = em
                .mma_step(
                    &spec,
                    &MmaOperand::DeviceTensorTile {
                        base: a_base,
                        byte_offset: em.const_u64(0),
                        rows: em.const_u32(16),
                        cols: em.const_u32(64),
                        row_stride_elems: em.const_u32(64),
                        transpose: false,
                        elem_dtype: elem,
                        access_mode: Default::default(),
                    },
                    &MmaOperand::DeviceTensorTile {
                        base: b_base,
                        byte_offset: em.const_u64(0),
                        rows: em.const_u32(b_rows),
                        cols: em.const_u32(b_cols),
                        row_stride_elems: em.const_u32(b_stride),
                        transpose: b_tr,
                        elem_dtype: elem,
                        access_mode: Default::default(),
                    },
                    tile,
                    None,
                )
                .unwrap();
            em.mma_store_global_masked(
                &spec,
                &tile,
                c_base,
                em.const_u32(0),
                em.const_u64(16 * 4),
                em.const_u32(16),
                em.const_u32(16),
            )
            .unwrap();
            let c_src = em.try_finish_c_source().unwrap();
            let cta_sig = format!("void {}__cta(", super::sanitize_c_ident(&kname));
            let body = &c_src[c_src.find(&cta_sig).expect("missing CTA body")..];
            assert!(
                body.contains(expected_fn),
                "{kname}: CTA body must call `{expected_fn}`, got:\n{body}"
            );
            assert!(
                !body.contains("if (ar >= mma_a_mr"),
                "{kname}: CTA body must NEVER emit the scalar triple loop fallback:\n{body}"
            );
            // Verify preamble gates all SIMD tiers (AVX-512, AVX2+FMA, NEON/SDOT).
            assert!(c_src.contains("_mm512_cvtph_ps"));
            assert!(c_src.contains("_mm512_dpbf16_ps"));
            assert!(c_src.contains("_mm512_dpbusd_epi32"));
            assert!(c_src.contains("_mm256_fmadd_ps"));
            assert!(c_src.contains("vdotq_s32"));
        }

        // 2. Native compiled execution & numerical parity across prefill (M=11) and decode (M=1)
        //    with odd N=19 and odd K=73 (exercising main SIMD register tiles + all tails)
        //    for F32, F16, BF16, and S8 (Q8_0-style signed int8 dot -> S32) in both NT and NN.
        let isa = host_test_isa();
        for &(m, n, k) in &[(11u32, 19u32, 73u32), (1u32, 13u32, 73u32)] {
            for &b_tr in &[true, false] {
                let (b_rows, b_cols) = if b_tr { (n, k) } else { (k, n) };

                // --- F32, F16, BF16 ---
                for elem in [MatrixElem::F32, MatrixElem::F16, MatrixElem::BF16] {
                    let spec = make_spec(m, n, k, elem, MatrixElem::F32);
                    let kname = format!("parity_{elem:?}_{m}x{n}x{k}_{}", if b_tr { "nt" } else { "nn" });
                    let em = CpuSimdEmitter::new(isa, &kname);
                    let a_base = em.load_buf_base(0);
                    let b_base = em.load_buf_base(1);
                    let c_base = em.load_buf_base(2);
                    let tile = em.mma_zero(&spec).unwrap();
                    let tile = em
                        .mma_step(
                            &spec,
                            &MmaOperand::DeviceTensorTile {
                                base: a_base,
                                byte_offset: em.const_u64(0),
                                rows: em.const_u32(m),
                                cols: em.const_u32(k),
                                row_stride_elems: em.const_u32(k),
                                transpose: false,
                                elem_dtype: elem,
                                access_mode: Default::default(),
                            },
                            &MmaOperand::DeviceTensorTile {
                                base: b_base,
                                byte_offset: em.const_u64(0),
                                rows: em.const_u32(b_rows),
                                cols: em.const_u32(b_cols),
                                row_stride_elems: em.const_u32(b_cols),
                                transpose: b_tr,
                                elem_dtype: elem,
                                access_mode: Default::default(),
                            },
                            tile,
                            None,
                        )
                        .unwrap();
                    em.mma_store_global_masked(
                        &spec,
                        &tile,
                        c_base,
                        em.const_u32(0),
                        em.const_u64(u64::from(n) * 4),
                        em.const_u32(m),
                        em.const_u32(n),
                    )
                    .unwrap();
                    let compiled = em.compile_native().expect("compile float MMA kernel");

                    let a_f32: Vec<f32> = (0..(m * k) as usize)
                        .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.125)
                        .collect();
                    let b_f32: Vec<f32> = (0..(b_rows * b_cols) as usize)
                        .map(|i| (((i * 11 + 5) % 17) as f32 - 8.0) * 0.125)
                        .collect();

                    let (a_bytes, b_bytes, a_ref, b_ref): (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) =
                        match elem {
                            MatrixElem::F32 => (
                                a_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                b_f32.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                a_f32.clone(),
                                b_f32.clone(),
                            ),
                            MatrixElem::F16 => {
                                let ah: Vec<u16> = a_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
                                let bh: Vec<u16> = b_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();
                                (
                                    ah.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                    bh.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                    ah.iter().map(|&h| f16_bits_to_f32(h)).collect(),
                                    bh.iter().map(|&h| f16_bits_to_f32(h)).collect(),
                                )
                            }
                            MatrixElem::BF16 => {
                                let ab: Vec<u16> = a_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                                let bb: Vec<u16> = b_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
                                (
                                    ab.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                    bb.iter().flat_map(|v| v.to_le_bytes()).collect(),
                                    ab.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
                                    bb.iter().map(|&b| bf16_bits_to_f32(b)).collect(),
                                )
                            }
                            _ => unreachable!(),
                        };

                    let mut out = vec![0.0f32; (m * n) as usize];
                    let bufs = [
                        a_bytes.as_ptr() as u64,
                        b_bytes.as_ptr() as u64,
                        out.as_mut_ptr() as u64,
                    ];
                    unsafe { compiled.call(&bufs, &[], [0, 0, 0], isa.native_simd_lanes()) };

                    for r in 0..m as usize {
                        for c in 0..n as usize {
                            let mut expected = 0.0f32;
                            for kk in 0..k as usize {
                                let av = a_ref[r * (k as usize) + kk];
                                let bv = if b_tr {
                                    b_ref[c * (k as usize) + kk]
                                } else {
                                    b_ref[kk * (n as usize) + c]
                                };
                                expected += av * bv;
                            }
                            let got = out[r * (n as usize) + c];
                            assert!(
                                (got - expected).abs() <= 1e-3,
                                "{kname} mismatch at ({r},{c}): got={got}, expected={expected}"
                            );
                        }
                    }
                }

                // --- S8 -> S32 (Q8_0-style int8 dot product, exact bit equality) ---
                let s8_spec = make_spec(m, n, k, MatrixElem::S8, MatrixElem::S32);
                let kname = format!("parity_s8_{m}x{n}x{k}_{}", if b_tr { "nt" } else { "nn" });
                let em = CpuSimdEmitter::new(isa, &kname);
                let a_base = em.load_buf_base(0);
                let b_base = em.load_buf_base(1);
                let c_base = em.load_buf_base(2);
                let tile = em.mma_zero(&s8_spec).unwrap();
                let tile = em
                    .mma_step(
                        &s8_spec,
                        &MmaOperand::DeviceTensorTile {
                            base: a_base,
                            byte_offset: em.const_u64(0),
                            rows: em.const_u32(m),
                            cols: em.const_u32(k),
                            row_stride_elems: em.const_u32(k),
                            transpose: false,
                            elem_dtype: MatrixElem::S8,
                            access_mode: Default::default(),
                        },
                        &MmaOperand::DeviceTensorTile {
                            base: b_base,
                            byte_offset: em.const_u64(0),
                            rows: em.const_u32(b_rows),
                            cols: em.const_u32(b_cols),
                            row_stride_elems: em.const_u32(b_cols),
                            transpose: b_tr,
                            elem_dtype: MatrixElem::S8,
                            access_mode: Default::default(),
                        },
                        tile,
                        None,
                    )
                    .unwrap();
                em.mma_store_global_masked(
                    &s8_spec,
                    &tile,
                    c_base,
                    em.const_u32(0),
                    em.const_u64(u64::from(n) * 4),
                    em.const_u32(m),
                    em.const_u32(n),
                )
                .unwrap();
                let compiled = em.compile_native().expect("compile S8 MMA kernel");

                let a_s8: Vec<i8> = (0..(m * k) as usize)
                    .map(|i| (((i * 29 + 7) % 256) as i32 - 128) as i8)
                    .collect();
                let b_s8: Vec<i8> = (0..(b_rows * b_cols) as usize)
                    .map(|i| (((i * 31 + 13) % 256) as i32 - 128) as i8)
                    .collect();
                let mut out_s32 = vec![0i32; (m * n) as usize];
                let bufs = [
                    a_s8.as_ptr() as u64,
                    b_s8.as_ptr() as u64,
                    out_s32.as_mut_ptr() as u64,
                ];
                unsafe { compiled.call(&bufs, &[], [0, 0, 0], isa.native_simd_lanes()) };

                for r in 0..m as usize {
                    for c in 0..n as usize {
                        let mut expected = 0i32;
                        for kk in 0..k as usize {
                            let av = i32::from(a_s8[r * (k as usize) + kk]);
                            let bv = i32::from(if b_tr {
                                b_s8[c * (k as usize) + kk]
                            } else {
                                b_s8[kk * (n as usize) + c]
                            });
                            expected = expected.wrapping_add(av * bv);
                        }
                        let got = out_s32[r * (n as usize) + c];
                        assert_eq!(
                            got, expected,
                            "{kname} exact S32 mismatch at ({r},{c}): got={got}, expected={expected}"
                        );
                    }
                }
            }
        }
    }
}

