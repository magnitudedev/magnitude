#[allow(unused_imports)]
use std::cell::RefCell;
#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::fmt;

#[allow(unused_imports)]
use seismic_lang::intrinsics::AtomicOp;
#[allow(unused_imports)]
use seismic_lang::reference_math::ReferenceScalar;
#[allow(unused_imports)]
use seismic_lang::registry::{
    representation_info, Layout, PackedRowLayout, RepresentationKind, RowPlaneContent,
};
#[allow(unused_imports)]
use seismic_lang::syntax::ast::UnaryOp;
#[allow(unused_imports)]
use seismic_lang::types::DType;
#[allow(unused_imports)]
use seismic_loop_ir::{
    AxisId, Block, LoopProgram, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue, Stmt,
    StmtId, SymExpr, SyncScope, TensorDecl, TensorId, TensorRole, ValId, WorkDomainId,
};
#[allow(unused_imports)]
use seismic_operand::{
    AddrExpr64, AddrParam, BlockPlaneLayout, BoundPhysicalView, BoundViewOrigin, CodeSemantics,
    CoeffSemantics, ExecutableOperandRecipe, MatrixAtomSpec, MatrixElem, NarrowCode, NibbleOrder,
    OperandFormat, OperandView, PackedFloat, PhysicalAddressPlan, ResidentCodeOrder,
    ResidentRowGeometry, ResidentScaleOrder, ScaleLayout,
};
#[allow(unused_imports)]
use seismic_schedule::{
    AxisBinding, CtaSwizzlePolicy, DagScratchPlan, DispatchGrid, ExecutionMapping, GlobalSlot,
    GpuAxisDim, LinearRecurrenceFactorization, MultiRowWarpMapping, PartialMergeSpec, ProtocolNode,
    RootExecutionMode, ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind,
    ScratchPrivatizationMode, ScratchTier, ScratchValueKey, SharedSlot, TileAsyncLoadKind,
    TilePipelineSpec, ValueReplicationScope, ValueResidency, WarpRoleSplit,
};

#[allow(unused_imports)]
use crate::{
    AtomicRmw, KernelMeta, MemScope, MmaFragRole, MmaOperand, MmaScaleOperand, PdlPolicy,
    SimtBuilder, SimtCmp,
};

#[allow(unused_imports)]
use super::*;

/// Quantized SWAR contraction dispatch:
/// - For every real quantized format (`recipe.format().planes().is_some()`), lowers
///   through the general metadata-driven [`lower_contract_quantized`] engine.
/// - For synthetic dense/plane-less SWAR floor-ISA audit fixtures (`planes().is_none()`),
///   emits the raw register-SWAR `lop3` + magic-bias micro-kernel directly.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract_swar<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    recipe: &ExecutableOperandRecipe,
    x_dtype: DType,
    bits: u8,
    magic_bias: u32,
    target: PackedFloat,
    needs_prmt: bool,
    tile_k: u32,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    if recipe.format().planes().is_some() {
        return lower_contract_quantized(
            b,
            node,
            w_tensor,
            x_tensor,
            recipe,
            x_dtype,
            streaming_loads,
            env,
        );
    }
    lower_contract_swar_raw(
        b,
        node,
        w_tensor,
        x_tensor,
        bits,
        magic_bias,
        target,
        needs_prmt,
        tile_k,
        streaming_loads,
        env,
    )
}

/// Synthetic plane-less SWAR floor-ISA audit micro-kernel (test-fixture helper).
///
/// Never reached by real quantized formats (which all carry `planes().is_some()`
/// and route through [`lower_contract_quantized`]); retained strictly for
/// integration floor-ISA audit tests in `codegen/tests/*_floor_audit.rs` and
/// `ptxas_sm120_reflection.rs` that construct plane-less `OperandView::SwarPacked`
/// fixtures to verify `lop3_u32(..., 0xEA)` + magic bias + `fma_f16x2` / `prmt_u32`.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract_swar_raw<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    bits: u8,
    magic_bias: u32,
    target: PackedFloat,
    needs_prmt: bool,
    tile_k: u32,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let tid = b.tid_x();
    let cta_x = b.ctaid_x();
    let block_dim_x = env.block_dim_x(b);
    let w_base = env.buf_base(b, w_tensor)?;
    let x_base = env.buf_base(b, x_tensor)?;

    let nibble_mask_val: u32 = match bits {
        2 => 0x0003_0003,
        4 => 0x000F_000F,
        _ => 0x00FF_00FF,
    };
    let mask_reg = b.const_u32(nibble_mask_val);
    let bias_reg = b.const_u32(magic_bias);
    let zero_u = b.const_u32(0);

    let k_bytes = env
        .ctx
        .abi.k_extent
        .map_or_else(|| b.const_u32(tile_k.max(32) / 2), |k| b.const_u32((k / 2).max(16)));
    let pkt_bytes = b.const_u32(16);
    let pkt_stride_val = block_dim_x.saturating_mul(16);
    let pkt_stride = b.const_u32(pkt_stride_val);
    let two_pkt_stride = b.const_u32(pkt_stride_val.saturating_mul(2));
    let lane_init = b.mul_u32(tid, pkt_bytes);

    let final_sum = match target {
        PackedFloat::F16x2 => {
            let zero_h2 = b.bitcast_u32_to_f16x2(zero_u);
            let acc = [
                b.alloc_f16x2(zero_h2),
                b.alloc_f16x2(zero_h2),
                b.alloc_f16x2(zero_h2),
                b.alloc_f16x2(zero_h2),
            ];
            let tail_off = b.alloc_u32(lane_init);

            // Software-pipelined 2-packet main loop (4 independent v4.u32 loads in flight).
            let has_two = b.cmp_u32(SimtCmp::Ge, k_bytes, pkt_stride);
            b.if_else(
                has_two,
                |b| {
                    let main_limit = b.sub_u32(k_bytes, pkt_stride);
                    b.for_loop_u32(lane_init, main_limit, two_pkt_stride, None, |b, off0| {
                        let off1 = b.add_u32(off0, pkt_stride);
                        // Issue all 4 independent v4.u32 loads upfront before compute.
                        let w_vec0 = b.ld_global_v4_u32(
                            crate::Window16B::verified(w_base, off0, "swar_16b_pkt"),
                            streaming_loads,
                        );
                        let x_vec0 = b.ld_global_v4_u32(
                            crate::Window16B::verified(x_base, off0, "swar_16b_pkt"),
                            false,
                        );
                        let w_vec1 = b.ld_global_v4_u32(
                            crate::Window16B::verified(w_base, off1, "swar_16b_pkt"),
                            streaming_loads,
                        );
                        let x_vec1 = b.ld_global_v4_u32(
                            crate::Window16B::verified(x_base, off1, "swar_16b_pkt"),
                            false,
                        );

                        for i in 0..4 {
                            let src0 = if needs_prmt {
                                b.prmt_u32(w_vec0[i], zero_u, 0x4140)
                            } else {
                                w_vec0[i]
                            };
                            let fab0 = b.lop3_u32(src0, mask_reg, bias_reg, 0xEA);
                            let w_h2_0 = b.bitcast_u32_to_f16x2(fab0);
                            let x_h2_0 = b.bitcast_u32_to_f16x2(x_vec0[i]);
                            let mid = b.fma_f16x2(w_h2_0, x_h2_0, acc[i]);

                            let src1 = if needs_prmt {
                                b.prmt_u32(w_vec1[i], zero_u, 0x4140)
                            } else {
                                w_vec1[i]
                            };
                            let fab1 = b.lop3_u32(src1, mask_reg, bias_reg, 0xEA);
                            let w_h2_1 = b.bitcast_u32_to_f16x2(fab1);
                            let x_h2_1 = b.bitcast_u32_to_f16x2(x_vec1[i]);
                            let next = b.fma_f16x2(w_h2_1, x_h2_1, mid);
                            b.assign_f16x2(acc[i], next);
                        }
                        b.assign_u32(tail_off, b.add_u32(off0, two_pkt_stride));
                        Ok(())
                    })
                },
                |_| Ok(()),
            )?;

            // Single-packet tail (2 independent v4.u32 loads in flight).
            let has_tail = b.cmp_u32(SimtCmp::Lt, tail_off, k_bytes);
            b.if_else(
                has_tail,
                |b| {
                    let w_vec = b.ld_global_v4_u32(
                        crate::Window16B::verified(w_base, tail_off, "swar_16b_tail"),
                        streaming_loads,
                    );
                    let x_vec = b.ld_global_v4_u32(
                        crate::Window16B::verified(x_base, tail_off, "swar_16b_tail"),
                        false,
                    );
                    for i in 0..4 {
                        let src = if needs_prmt {
                            b.prmt_u32(w_vec[i], zero_u, 0x4140)
                        } else {
                            w_vec[i]
                        };
                        let fab = b.lop3_u32(src, mask_reg, bias_reg, 0xEA);
                        let w_h2 = b.bitcast_u32_to_f16x2(fab);
                        let x_h2 = b.bitcast_u32_to_f16x2(x_vec[i]);
                        let next = b.fma_f16x2(w_h2, x_h2, acc[i]);
                        b.assign_f16x2(acc[i], next);
                    }
                    Ok(())
                },
                |_| Ok(()),
            )?;

            let s0 = b.f16x2_sum_to_f32(acc[0]);
            let s1 = b.f16x2_sum_to_f32(acc[1]);
            let s2 = b.f16x2_sum_to_f32(acc[2]);
            let s3 = b.f16x2_sum_to_f32(acc[3]);
            b.add_f32(b.add_f32(s0, s1), b.add_f32(s2, s3))
        }
        PackedFloat::BF16x2 => {
            let zero_f = b.const_f32(0.0);
            let acc = [
                b.alloc_f32(zero_f),
                b.alloc_f32(zero_f),
                b.alloc_f32(zero_f),
                b.alloc_f32(zero_f),
            ];
            let c16 = b.const_u32(16);
            let hi16_mask = b.const_u32(0xFFFF_0000);
            let tail_off = b.alloc_u32(lane_init);

            let has_two = b.cmp_u32(SimtCmp::Ge, k_bytes, pkt_stride);
            b.if_else(
                has_two,
                |b| {
                    let main_limit = b.sub_u32(k_bytes, pkt_stride);
                    b.for_loop_u32(lane_init, main_limit, two_pkt_stride, None, |b, off0| {
                        let off1 = b.add_u32(off0, pkt_stride);
                        let w_vec0 = b.ld_global_v4_u32(
                            crate::Window16B::verified(w_base, off0, "swar_bf16_16b_pkt"),
                            streaming_loads,
                        );
                        let x_vec0 = b.ld_global_v4_u32(
                            crate::Window16B::verified(x_base, off0, "swar_bf16_16b_pkt"),
                            false,
                        );
                        let w_vec1 = b.ld_global_v4_u32(
                            crate::Window16B::verified(w_base, off1, "swar_bf16_16b_pkt"),
                            streaming_loads,
                        );
                        let x_vec1 = b.ld_global_v4_u32(
                            crate::Window16B::verified(x_base, off1, "swar_bf16_16b_pkt"),
                            false,
                        );

                        for i in 0..4 {
                            let src0 = if needs_prmt {
                                b.prmt_u32(w_vec0[i], zero_u, 0x4140)
                            } else {
                                w_vec0[i]
                            };
                            let fab0 = b.lop3_u32(src0, mask_reg, bias_reg, 0xEA);
                            let w_lo0 = b.bitcast_u32_to_f32(b.shl_u32(fab0, c16));
                            let w_hi0 = b.bitcast_u32_to_f32(b.and_u32(fab0, hi16_mask));
                            let x_lo0 = b.bitcast_u32_to_f32(b.shl_u32(x_vec0[i], c16));
                            let x_hi0 = b.bitcast_u32_to_f32(b.and_u32(x_vec0[i], hi16_mask));
                            let m0 = b.fma_f32(w_lo0, x_lo0, acc[i]);
                            let m1 = b.fma_f32(w_hi0, x_hi0, m0);

                            let src1 = if needs_prmt {
                                b.prmt_u32(w_vec1[i], zero_u, 0x4140)
                            } else {
                                w_vec1[i]
                            };
                            let fab1 = b.lop3_u32(src1, mask_reg, bias_reg, 0xEA);
                            let w_lo1 = b.bitcast_u32_to_f32(b.shl_u32(fab1, c16));
                            let w_hi1 = b.bitcast_u32_to_f32(b.and_u32(fab1, hi16_mask));
                            let x_lo1 = b.bitcast_u32_to_f32(b.shl_u32(x_vec1[i], c16));
                            let x_hi1 = b.bitcast_u32_to_f32(b.and_u32(x_vec1[i], hi16_mask));
                            let m2 = b.fma_f32(w_lo1, x_lo1, m1);
                            let m3 = b.fma_f32(w_hi1, x_hi1, m2);
                            b.assign_f32(acc[i], m3);
                        }
                        b.assign_u32(tail_off, b.add_u32(off0, two_pkt_stride));
                        Ok(())
                    })
                },
                |_| Ok(()),
            )?;

            let has_tail = b.cmp_u32(SimtCmp::Lt, tail_off, k_bytes);
            b.if_else(
                has_tail,
                |b| {
                    let w_vec = b.ld_global_v4_u32(
                        crate::Window16B::verified(w_base, tail_off, "swar_16b_tail"),
                        streaming_loads,
                    );
                    let x_vec = b.ld_global_v4_u32(
                        crate::Window16B::verified(x_base, tail_off, "swar_16b_tail"),
                        false,
                    );
                    for i in 0..4 {
                        let src = if needs_prmt {
                            b.prmt_u32(w_vec[i], zero_u, 0x4140)
                        } else {
                            w_vec[i]
                        };
                        let fab = b.lop3_u32(src, mask_reg, bias_reg, 0xEA);
                        let w_lo = b.bitcast_u32_to_f32(b.shl_u32(fab, c16));
                        let w_hi = b.bitcast_u32_to_f32(b.and_u32(fab, hi16_mask));
                        let x_lo = b.bitcast_u32_to_f32(b.shl_u32(x_vec[i], c16));
                        let x_hi = b.bitcast_u32_to_f32(b.and_u32(x_vec[i], hi16_mask));
                        let m0 = b.fma_f32(w_lo, x_lo, acc[i]);
                        let m1 = b.fma_f32(w_hi, x_hi, m0);
                        b.assign_f32(acc[i], m1);
                    }
                    Ok(())
                },
                |_| Ok(()),
            )?;

            b.add_f32(b.add_f32(acc[0], acc[1]), b.add_f32(acc[2], acc[3]))
        }
    };

    reduce_cta_f32_and_store(b, node, final_sum, tid, SimtVal64::U32(cta_x), block_dim_x, env)
}

