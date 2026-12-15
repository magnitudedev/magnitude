mod cpu_panel;

#[allow(unused_imports)]
use std::cell::RefCell;

/// Canonical NaN-safe, subnormal-prescaled, IEEE-754 ties-to-even quantization of a
/// slice of `4 * num_quads` `F32` activations into packed signed `i8` `u32` words
/// (`[b0, b1, b2, b3]`) + `x_scale = amax / 127.0`, matching `QuantizeSubblockI8`.
///
/// - Masks `NaN` inputs to `0.0` before `amax` and quantization so a single `NaN`
///   never poisons the subblock scale.
/// - Prescales tiny finite subnormals (`0 < amax < 1e-30`) by exact `2^64` so
///   `127.0 / (amax * 2^64)` stays finite.
/// - Rounds ties-to-even via `((clamped + 1.5 * 2^23) - 1.5 * 2^23)` so `0.5 -> 0`,
///   `1.5 -> 2`, matching `f32::round_ties_even` bit-for-bit.
pub(super) fn quantize_f32_slice_to_i8_packed<B: SimtBuilder>(
    b: &B,
    vals: &[B::F32],
) -> (Vec<B::U32>, B::F32) {
    debug_assert_eq!(
        vals.len() % 4,
        0,
        "quantize_f32_slice_to_i8_packed requires 4-element quads"
    );
    let zero_u = b.const_u32(0);
    let c_abs_mask = b.const_u32(0x7FFF_FFFF);
    let c_inf_bits = b.const_u32(0x7F80_0000);
    let c_ff = b.const_u32(0xFF);
    let c_zero_f = b.const_f32(0.0);
    let c_one_f = b.const_f32(1.0);
    let c_neg_one_f = b.const_f32(-1.0);
    let c_127_f = b.const_f32(127.0);
    let c_neg127_f = b.const_f32(-127.0);
    let c_inv_127_f = b.const_f32(1.0 / 127.0);
    let c_tiny_thresh_bits = b.const_u32(1e-30f32.to_bits());
    let c_prescale_hi_f = b.const_f32(18_446_744_073_709_551_616.0); // 2^64 exact
    let c_rint_magic_f = b.const_f32(12_582_912.0); // 1.5 * 2^23 exact ties-to-even
    let c_neg_rint_magic_f = b.const_f32(-12_582_912.0);
    let c_8 = b.const_u32(8);
    let c_16 = b.const_u32(16);
    let c_24 = b.const_u32(24);

    let mut clean_vals: Vec<B::F32> = Vec::with_capacity(vals.len());
    let mut amax_bits = zero_u;
    for &xv in vals {
        let ax_bits = b.and_u32(b.bitcast_f32_to_u32(xv), c_abs_mask);
        let is_nan = b.cmp_u32(SimtCmp::Gt, ax_bits, c_inf_bits);
        let safe_ax_bits = b.selp_u32(zero_u, ax_bits, is_nan);
        clean_vals.push(b.selp_f32(c_zero_f, xv, is_nan));
        amax_bits = b.max_u32(amax_bits, safe_ax_bits);
    }
    let amax = b.bitcast_u32_to_f32(amax_bits);
    let has_nz = b.cmp_u32(SimtCmp::Gt, amax_bits, zero_u);
    let is_tiny = b.cmp_u32(SimtCmp::Lt, amax_bits, c_tiny_thresh_bits);
    let pre_scale = b.selp_f32(c_prescale_hi_f, c_one_f, is_tiny);
    let eff_amax = b.mul_f32(amax, pre_scale);
    let safe_amax = b.selp_f32(eff_amax, c_one_f, has_nz);
    let inv_scale = b.selp_f32(b.div_f32(c_127_f, safe_amax), c_zero_f, has_nz);
    let x_scale = b.mul_f32(amax, c_inv_127_f);

    let num_quads = vals.len() / 4;
    let mut q4_words = Vec::with_capacity(num_quads);
    for q in 0..num_quads {
        let quant_lane = |xv: B::F32| -> B::U32 {
            let s = b.mul_f32(b.mul_f32(xv, pre_scale), inv_scale);
            let hi_clamped = b.mul_f32(
                b.max_f32(b.mul_f32(s, c_neg_one_f), c_neg127_f),
                c_neg_one_f,
            );
            let clamped = b.max_f32(hi_clamped, c_neg127_f);
            let rounded = b.add_f32(b.add_f32(clamped, c_rint_magic_f), c_neg_rint_magic_f);
            b.and_u32(b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(rounded)), c_ff)
        };
        let u0 = quant_lane(clean_vals[q * 4]);
        let u1 = quant_lane(clean_vals[q * 4 + 1]);
        let u2 = quant_lane(clean_vals[q * 4 + 2]);
        let u3 = quant_lane(clean_vals[q * 4 + 3]);
        let p01 = b.or_u32(u0, b.shl_u32(u1, c_8));
        let p23 = b.or_u32(b.shl_u32(u2, c_16), b.shl_u32(u3, c_24));
        q4_words.push(b.or_u32(p01, p23));
    }
    (q4_words, x_scale)
}

#[cfg(test)]
thread_local! {
    static FORCE_SUBWARP_Q8_DP4A_FOR_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the backend supports hardware-accelerated signed 4×8-bit integer dot
/// products (`dp4a.s32.s32`) paired with GPU subgroup shuffles (`shfl_bfly` /
/// `shfl_idx`).
///
/// Single owner shared by `PackedRows` (`q8g32s@rows16` / `q8g32s@rows8`) and
/// `External`/`Packed` (`gguf_q8_0`) GPU decode fast paths, querying the
/// backend's typed `SimtBuilder::supports_signed_dp4a()` capability directly.
#[inline]
fn supports_gpu_signed_dp4a_subwarp<B: SimtBuilder>(b: &B) -> bool {
    #[cfg(test)]
    if FORCE_SUBWARP_Q8_DP4A_FOR_TEST.with(std::cell::Cell::get) {
        return true;
    }
    b.supports_signed_dp4a() && b.native_simd_lanes() == 1
}

/// Canonical NaN-safe, subnormal-prescaled, ties-to-even quantization of a
/// 32-element activation group distributed across an 8-lane sub-warp
/// (4 contiguous `F32` elements per lane) into one packed signed `i8` `u32`
/// word `[q0, q1, q2, q3]` and the shared sub-warp `x_scale = amax / 127.0`.
///
/// Caller MUST invoke inside warp-uniform control flow so the 8-lane butterfly
/// reduction (`shfl_bfly_f32` with offsets `4, 2, 1`) is converged on SM70+.
fn quantize_subwarp8_x4_to_i8_packed<B: SimtBuilder>(
    b: &B,
    x4: [B::F32; 4],
) -> (B::U32, B::F32) {
    let zero_u = b.const_u32(0);
    let c_abs_mask = b.const_u32(0x7FFF_FFFF);
    let c_inf_bits = b.const_u32(0x7F80_0000);
    let c_ff = b.const_u32(0xFF);
    let c_zero_f = b.const_f32(0.0);
    let c_one_f = b.const_f32(1.0);
    let c_neg_one_f = b.const_f32(-1.0);
    let c_127_f = b.const_f32(127.0);
    let c_neg127_f = b.const_f32(-127.0);
    let c_inv_127_f = b.const_f32(1.0 / 127.0);
    let c_tiny_thresh_bits = b.const_u32(1e-30f32.to_bits());
    let c_prescale_hi_f = b.const_f32(18_446_744_073_709_551_616.0); // 2^64 exact
    let c_rint_magic_f = b.const_f32(12_582_912.0); // 1.5 * 2^23 exact ties-to-even
    let c_neg_rint_magic_f = b.const_f32(-12_582_912.0);
    let c_8 = b.const_u32(8);
    let c_16 = b.const_u32(16);
    let c_24 = b.const_u32(24);

    let mut clean = [c_zero_f; 4];
    let mut local_amax_bits = zero_u;
    let mut local_nonfinite_u = zero_u;
    for i in 0..4 {
        let ax_bits = b.and_u32(b.bitcast_f32_to_u32(x4[i]), c_abs_mask);
        let is_nonfinite = b.cmp_u32(SimtCmp::Ge, ax_bits, c_inf_bits);
        let safe_ax_bits = b.selp_u32(zero_u, ax_bits, is_nonfinite);
        clean[i] = b.selp_f32(c_zero_f, x4[i], is_nonfinite);
        local_amax_bits = b.max_u32(local_amax_bits, safe_ax_bits);
        local_nonfinite_u = b.or_u32(local_nonfinite_u, b.selp_u32(b.const_u32(1), zero_u, is_nonfinite));
    }

    // 8-lane sub-warp max-abs and non-finite reduction (offsets 4, 2, 1 stay
    // strictly within each 8-lane group `[0..8), [8..16), [16..24), [24..32)`).
    let amax0 = b.bitcast_u32_to_f32(local_amax_bits);
    let amax1 = b.max_f32(amax0, b.shfl_bfly_f32(amax0, 4));
    let amax2 = b.max_f32(amax1, b.shfl_bfly_f32(amax1, 2));
    let amax = b.max_f32(amax2, b.shfl_bfly_f32(amax2, 1));
    let amax_bits = b.bitcast_f32_to_u32(amax);

    let nf0 = b.selp_f32(c_one_f, c_zero_f, b.cmp_u32(SimtCmp::Gt, local_nonfinite_u, zero_u));
    let nf1 = b.max_f32(nf0, b.shfl_bfly_f32(nf0, 4));
    let nf2 = b.max_f32(nf1, b.shfl_bfly_f32(nf1, 2));
    let nf = b.max_f32(nf2, b.shfl_bfly_f32(nf2, 1));
    let any_nonfinite = b.cmp_u32(SimtCmp::Gt, b.bitcast_f32_to_u32(nf), zero_u);

    let has_nz = b.cmp_u32(SimtCmp::Gt, amax_bits, zero_u);
    let is_tiny = b.cmp_u32(SimtCmp::Lt, amax_bits, c_tiny_thresh_bits);
    let pre_scale = b.selp_f32(c_prescale_hi_f, c_one_f, is_tiny);
    let eff_amax = b.mul_f32(amax, pre_scale);
    let safe_amax = b.selp_f32(eff_amax, c_one_f, has_nz);
    let inv_scale = b.selp_f32(b.div_f32(c_127_f, safe_amax), c_zero_f, has_nz);
    // Propagate NaN/Inf via `x_scale = NaN` (since `0.0 * NaN == NaN`) instead of
    // silently swallowing non-finite activations into 0.0.
    let x_scale = b.selp_f32(
        b.const_f32(f32::NAN),
        b.mul_f32(amax, c_inv_127_f),
        any_nonfinite,
    );

    let quant_lane = |xv: B::F32| -> B::U32 {
        let s = b.mul_f32(b.mul_f32(xv, pre_scale), inv_scale);
        let hi_clamped = b.mul_f32(
            b.max_f32(b.mul_f32(s, c_neg_one_f), c_neg127_f),
            c_neg_one_f,
        );
        let clamped = b.max_f32(hi_clamped, c_neg127_f);
        let rounded = b.add_f32(b.add_f32(clamped, c_rint_magic_f), c_neg_rint_magic_f);
        b.and_u32(b.bitcast_s32_to_u32(b.cvt_f32_to_s32_rz(rounded)), c_ff)
    };
    let u0 = quant_lane(clean[0]);
    let u1 = quant_lane(clean[1]);
    let u2 = quant_lane(clean[2]);
    let u3 = quant_lane(clean[3]);
    let p01 = b.or_u32(u0, b.shl_u32(u1, c_8));
    let p23 = b.or_u32(b.shl_u32(u2, c_16), b.shl_u32(u3, c_24));
    (b.or_u32(p01, p23), x_scale)
}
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
    CoeffSemantics, ExecutableOperandRecipe, MatrixElem, MatrixAtomSpec, NarrowCode, NibbleOrder,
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

/// Single-owner publication of per-warp `MultiRowWarpMapping` contraction results
/// (`row_sums`, length `tile_m * rows_per_warp`) into `env` for fused epilogue consumers.
///
/// When `env` holds pre-allocated outer-scope `multi_row_cross_stage_cells` (e.g.
/// allocated before entering a segmented `if_else(in_seg, ...)` dispatch), each
/// `row_sums[i]` is assigned into its dominating outer cell and both `multi_row_vals`
/// and `multi_row_tensors` are bound to those dominating cells.
fn publish_multi_row_outputs<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    row_sums: &[B::F32],
    env: &LowerEnv<'_, B>,
) {
    for edge in &node.outputs {
        let bound_rows: Vec<B::F32> = match env.multi_row_cross_stage_cells(edge.val) {
            Some(cells) if cells.len() == row_sums.len() => {
                for (&cell, &val) in cells.iter().zip(row_sums.iter()) {
                    b.assign_f32(cell, val);
                }
                cells
            }
            _ => row_sums.to_vec(),
        };
        if matches!(env.ctx.index.val_dtypes().get(&edge.val), None | Some(DType::F32)) {
            env.insert_multi_row_val(edge.val, bound_rows.clone());
        }
        if let Some(layout) = env.launch_scratch {
            if let Some(alloc) = layout.placement_for_val(edge.val) {
                if layout.effective_launch_idx() == alloc.producer_launch
                    && alloc.local_forwarding == Some(ScratchTier::Registers)
                {
                    if let Some(tid) = layout.tensor_for_alloc(alloc) {
                        env.insert_multi_row_tensor(
                            tid,
                            bound_rows.iter().copied().map(TypedVal::F32).collect(),
                        );
                    }
                }
            }
        }
    }
}

/// Resolve the 64-bit base pointers for `m_rows` (`tile_m >= 1`) of an `F16`
/// activation matrix, applying `offsets.x_batch_elem_off`, `offsets.x_row_base`,
/// and `m_lim` clamping (zero extra arithmetic when `tile_m == 1`, `m_extent == Some(1)`,
/// and `offsets` are absent).
#[allow(clippy::too_many_arguments)]
fn resolve_f16_x_row_bases<B: SimtBuilder>(
    b: &B,
    x_tensor: TensorId,
    x_base: B::U64,
    const_k: u32,
    m_rows: &[B::U32],
    m_lim: Option<B::U32>,
    offsets: &super::contract::ContractOperandOffsets<B>,
    env: &LowerEnv<'_, B>,
) -> Result<Vec<B::U64>, String> {
    let x_base_batched = match offsets.x_batch_elem_off {
        Some(batch_elems) => b.add_base_u64(x_base, b.add_base_u64(batch_elems, batch_elems)),
        None => x_base,
    };
    let tile_m = m_rows.len();
    if tile_m == 1 && env.ctx.abi.m_extent == Some(1) && offsets.x_row_base.is_none() {
        return Ok(vec![x_base_batched]);
    }
    let x_row_axis = offsets.x_row_axis;
    let x_row_stride_bytes: SimtVal64<B> =
        if let Some(&w) = env.ctx.abi.stride_params.get(&(x_tensor, x_row_axis)) {
            let stride64 = b.load_param_u64(w);
            SimtVal64::U64(b.add_base_u64(stride64, stride64))
        } else if let Some(expr) = env
            .ctx
            .abi
            .tensor_strides
            .get(&x_tensor)
            .and_then(|s| s.get(x_row_axis))
            .filter(|e| sym_expr_in_scope(e, env))
        {
            let stride_elems = eval_sym_expr_u32(b, expr, env)?;
            SimtVal64::U32(b.shl_u32(stride_elems, b.const_u32(1)))
        } else if offsets.is_batched_rank3 {
            if let Some(exts) = env.ctx.abi.tensor_extents.get(&x_tensor) {
                if exts.len() == 3
                    && sym_expr_in_scope(&exts[1], env)
                    && sym_expr_in_scope(&exts[2], env)
                {
                    let g64 = eval_sym_expr_u64(b, &exts[1], env)?;
                    let k64 = eval_sym_expr_u64(b, &exts[2], env)?;
                    let gk = mul_simt64(b, SimtVal64::U64(g64), SimtVal64::U64(k64))?;
                    mul_simt64(b, gk, SimtVal64::Const(2))?
                } else if offsets.w_batched_rank3_group.is_none() {
                    SimtVal64::Const(u64::from(const_k).saturating_mul(2))
                } else {
                    return Err(format!(
                        "batched rank-3 F16 contraction on {x_tensor:?} requires resolvable row stride or G * K extents"
                    ));
                }
            } else if offsets.w_batched_rank3_group.is_none() {
                SimtVal64::Const(u64::from(const_k).saturating_mul(2))
            } else {
                return Err(format!(
                    "batched rank-3 F16 contraction on {x_tensor:?} requires resolvable row stride or G * K extents"
                ));
            }
        } else {
            SimtVal64::Const(u64::from(const_k).saturating_mul(2))
        };
    let zero_u = b.const_u32(0);
    let mut bases = Vec::with_capacity(tile_m);
    for &m_row in m_rows {
        let clamped_row = if tile_m == 1 && env.ctx.abi.m_extent == Some(1) {
            zero_u
        } else if let Some(m_u) = m_lim {
            let ok = b.cmp_u32(SimtCmp::Lt, m_row, m_u);
            b.selp_u32(m_row, zero_u, ok)
        } else {
            m_row
        };
        let eff_row = match offsets.x_row_base {
            Some(x_rb) => b.add_u32(clamped_row, x_rb),
            None => clamped_row,
        };
        let x_row_bytes =
            mul_simt64(b, SimtVal64::U32(eff_row), x_row_stride_bytes)?.into_u64(b);
        bases.push(b.add_base_u64(x_base_batched, x_row_bytes));
    }
    Ok(bases)
}

/// Resolve the output row stride (`N` or output tensor row stride) for `M > 1`
/// contractions; returns `None` when `m_extent == Some(1)` so `M = 1` emits zero
/// `ctaid_y` arithmetic.
fn resolve_e2m1_out_row_stride<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    mapping: Option<&MultiRowWarpMapping>,
    env: &LowerEnv<'_, B>,
) -> Result<Option<B::U32>, String> {
    if env.ctx.abi.m_extent == Some(1) {
        return Ok(None);
    }
    if let Some(expr) = node.outputs.iter().find_map(|edge| match edge.residency {
        ValueResidency::Global(out_t) => env
            .ctx
            .abi.tensor_strides
            .get(&out_t)
            .and_then(|s| (s.len() >= 2).then(|| &s[s.len() - 2]))
            .filter(|e| sym_expr_in_scope(e, env)),
        _ => None,
    }) {
        return Ok(Some(eval_sym_expr_u32(b, expr, env)?));
    }
    if let Some(n) = resolve_contract_n_lim(b, node, w_tensor, env)? {
        return Ok(Some(n));
    }
    if let Some(m) = mapping {
        if sym_expr_in_scope(&m.logical_n, env) {
            return Ok(Some(eval_sym_expr_u32(b, &m.logical_n, env)?));
        }
    }
    Ok(None)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract_resident_rows16_e2m1<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    w_base: B::U64,
    w_row_base: Option<B::U32>,
    x_row_bases: &[B::U64],
    m_rows: &[B::U32],
    m_lim: Option<B::U32>,
    out_dest: &super::contract::ContractOutputDest<B>,
    format: &OperandFormat,
    geom: &ResidentRowGeometry,
    const_k: u32,
    w_phys_k: u32,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    if !geom.code_plane_is_16b_aligned() {
        return Err("RowMajorSequential resident decode requires 16B-aligned code plane".to_string());
    }
    if const_k == 0 || const_k % 64 != 0 || w_phys_k < const_k || w_phys_k % 64 != 0 {
        return Err(format!(
            "RowMajorSequential E2M1 resident fast path requires static K > 0, K % 64 == 0, and physical K >= K with physical K % 64 == 0, got K={const_k}, physical_K={w_phys_k}"
        ));
    }
    let tid = b.tid_x();
    let cta_x = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    let block_dim_x = env.block_dim_x(b);
    let multi_row_warp_mapping = env.state.borrow().multi_row_warp_mapping.clone();
    let out_row_stride =
        resolve_e2m1_out_row_stride(b, node, w_tensor, multi_row_warp_mapping.as_ref(), env)?;
    let zero_u = b.const_u32(0);
    let zero_f = b.const_f32(0.0);
    let zero_h2 = b.bitcast_u32_to_f16x2(zero_u);
    let c2 = b.const_u32(2);
    let c5 = b.const_u32(5);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c32 = b.const_u32(32);
    let c48 = b.const_u32(48);
    let k_bytes_total = b.const_u32(const_k / 2);

    // Single-owner 64-bit physical addressing via `BoundPhysicalView` (matches
    // `decode_stored_from_planes` and `lower_contract_quantized`), parameterized
    // by `W`'s physical `K` (`w_phys_k`) independently of logical `k_lim`.
    let k_val64 = SimtVal64::Const(u64::from(w_phys_k));
    let plan = PhysicalAddressPlan::from_format(format)?.simplify_for_const_k(u64::from(w_phys_k));
    let w_view = plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
    let code_row_addr = w_view.resolve_tile_and_lane(
        AddrExpr64::Const(0),
        AddrExpr64::param(AddrParam::Row),
        AddrExpr64::Const(0),
        0,
    )?;
    let scale_row_addr = w_view.resolve_tile_and_lane(
        AddrExpr64::Const(0),
        AddrExpr64::param(AddrParam::Row),
        AddrExpr64::Const(0),
        1,
    )?;

    let resolve_row_planes = |b: &B, addr_row: B::U32| -> Result<(B::U64, B::U64), String> {
        let addr_env = SimtAddrEnv::new()
            .with_k(k_val64)
            .with_row(SimtVal64::U32(addr_row));
        let code_off64 = eval_addr_expr64(b, &code_row_addr.byte_offset, &addr_env)?;
        let scale_off64 = eval_addr_expr64(b, &scale_row_addr.byte_offset, &addr_env)?;
        Ok((
            b.add_base_u64(w_base, code_off64.into_u64(b)),
            b.add_base_u64(w_base, scale_off64.into_u64(b)),
        ))
    };

    // Multi-warp / multi-row-per-warp path ONLY when `seismic-schedule` explicitly
    // attached a `MultiRowWarpMapping` contract (grid_x = ceil(N / mapping.tile_n)).
    if let Some(ref mapping) = multi_row_warp_mapping {
        mapping.validate([block_dim_x, 1, 1])?;
        let subgroup = mapping.subgroup_size;
        let tile_n = mapping.tile_n;
        let rows_per_warp = mapping.rows_per_warp as usize;
        let sg_mask = b.const_u32(subgroup - 1);
        let sg_shift = b.const_u32(subgroup.trailing_zeros());
        let lane_id = b.and_u32(tid, sg_mask);
        let warp_id = b.shr_u32(tid, sg_shift);

        let row_indices = compute_multi_row_col_indices(b, cta_x, warp_id, lane_id, mapping);
        let n_guard_lim =
            resolve_resident_n_guard_lim(b, node, w_tensor, tile_n, Some(mapping), env)?;

        let tile_m = m_rows.len();
        let mut code_bases = Vec::with_capacity(rows_per_warp);
        let mut scale_bases = Vec::with_capacity(rows_per_warp);
        let mut accs = Vec::with_capacity(tile_m * rows_per_warp);
        for &row_idx in &row_indices {
            // Clamp row index only for base address calculation when guarded; stores
            // are strictly predicated by `row_idx < n_guard_lim` so no OOB write occurs.
            let addr_row = if let Some(n_lim) = n_guard_lim {
                let ok = b.cmp_u32(SimtCmp::Lt, row_idx, n_lim);
                b.selp_u32(row_idx, zero_u, ok)
            } else {
                row_idx
            };
            let phys_row = match w_row_base {
                Some(w_rb) => b.add_u32(addr_row, w_rb),
                None => addr_row,
            };
            let (code_base, scale_base) = resolve_row_planes(b, phys_row)?;
            code_bases.push(code_base);
            scale_bases.push(scale_base);
        }
        for _ in 0..(tile_m * rows_per_warp) {
            accs.push([b.alloc_f32(zero_f), b.alloc_f32(zero_f)]);
        }

        // Loop-invariant scale byte shifts inside each 32-bit scale word:
        // `w_off = lane_id * 16 + iter * (subgroup * 16)` where `(subgroup * 16) % 32 == 0`,
        // so `bit_shift_lo = (lane_id & 1) << 4` (0 or 16) and `bit_shift_hi = bit_shift_lo + 8`.
        let bit_shift_lo = b.shl_u32(b.and_u32(lane_id, b.const_u32(1)), b.const_u32(4));
        let bit_shift_hi = b.add_u32(bit_shift_lo, c8);
        let lane_byte_init = b.mul_u32(lane_id, c16);
        let step_bytes = b.const_u32(subgroup.saturating_mul(16));

        b.for_loop_u32(lane_byte_init, k_bytes_total, step_bytes, None, |b, w_off| {
            let x_off = b.shl_u32(w_off, c2);
            let scale_word_off = b.shl_u32(b.shr_u32(w_off, c5), c2);

            // Issue ALL independent 128-bit weight + 32-bit scale loads upfront (reused across `tile_m`).
            let mut w_vecs = Vec::with_capacity(rows_per_warp);
            let mut s_packs = Vec::with_capacity(rows_per_warp);
            for r in 0..rows_per_warp {
                w_vecs.push(b.ld_global_v4_u32_with_mode(
                    crate::Window16B::verified(code_bases[r], w_off, "quant_nvfp4_code_16b"),
                    mapping.access_mode,
                ));
                s_packs.push(b.ld_global_u32(scale_bases[r], scale_word_off, false));
            }
            let mut scales_decoded = Vec::with_capacity(rows_per_warp);
            for r in 0..rows_per_warp {
                let s0 = decode_resident_scale_byte(
                    b,
                    b.shr_u32(s_packs[r], bit_shift_lo),
                    geom.scale_layout,
                )?;
                let s1 = decode_resident_scale_byte(
                    b,
                    b.shr_u32(s_packs[r], bit_shift_hi),
                    geom.scale_layout,
                )?;
                scales_decoded.push((s0, s1));
            }

            if tile_m == 1 {
                let x_row_base = x_row_bases[0];
                let x_vecs = [
                    b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, x_off, "quant_x_16b"), false),
                    b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, b.add_u32(x_off, c16), "quant_x_16b"), false),
                    b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, b.add_u32(x_off, c32), "quant_x_16b"), false),
                    b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, b.add_u32(x_off, c48), "quant_x_16b"), false),
                ];

                for r in 0..rows_per_warp {
                    let w_vec = w_vecs[r];
                    let mut p_acc = [zero_h2, zero_h2, zero_h2, zero_h2];
                    for pair_idx in 0..4u8 {
                        let p_idx = pair_idx as usize;
                        let g0_slot = p_idx & 1;
                        let g1_slot = 2 + (p_idx & 1);

                        let w0 = decode_e2m1x2_f16x2(b, w_vec[0], pair_idx)?;
                        let x0 = b.bitcast_u32_to_f16x2(x_vecs[0][p_idx]);
                        p_acc[g0_slot] = b.fma_f16x2(w0, x0, p_acc[g0_slot]);

                        let w2 = decode_e2m1x2_f16x2(b, w_vec[2], pair_idx)?;
                        let x2 = b.bitcast_u32_to_f16x2(x_vecs[2][p_idx]);
                        p_acc[g1_slot] = b.fma_f16x2(w2, x2, p_acc[g1_slot]);

                        let w1 = decode_e2m1x2_f16x2(b, w_vec[1], pair_idx)?;
                        let x1 = b.bitcast_u32_to_f16x2(x_vecs[1][p_idx]);
                        p_acc[g0_slot] = b.fma_f16x2(w1, x1, p_acc[g0_slot]);

                        let w3 = decode_e2m1x2_f16x2(b, w_vec[3], pair_idx)?;
                        let x3 = b.bitcast_u32_to_f16x2(x_vecs[3][p_idx]);
                        p_acc[g1_slot] = b.fma_f16x2(w3, x3, p_acc[g1_slot]);
                    }

                    let f_g0 = b.add_f32(b.f16x2_sum_to_f32(p_acc[0]), b.f16x2_sum_to_f32(p_acc[1]));
                    let f_g1 = b.add_f32(b.f16x2_sum_to_f32(p_acc[2]), b.f16x2_sum_to_f32(p_acc[3]));
                    let (s0, s1) = scales_decoded[r];
                    b.assign_f32(accs[r][0], b.fma_f32(f_g0, s0, accs[r][0]));
                    b.assign_f32(accs[r][1], b.fma_f32(f_g1, s1, accs[r][1]));
                }
            } else {
                for mi in 0..tile_m {
                    let x_row_base = x_row_bases[mi];
                    let x_vecs = [
                        b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, x_off, "quant_x_16b"), false),
                        b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, b.add_u32(x_off, c16), "quant_x_16b"), false),
                        b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, b.add_u32(x_off, c32), "quant_x_16b"), false),
                        b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, b.add_u32(x_off, c48), "quant_x_16b"), false),
                    ];
                    for r in 0..rows_per_warp {
                        let w_vec = w_vecs[r];
                        let mut p_acc = [zero_h2, zero_h2, zero_h2, zero_h2];
                        for pair_idx in 0..4u8 {
                            let p_idx = pair_idx as usize;
                            let g0_slot = p_idx & 1;
                            let g1_slot = 2 + (p_idx & 1);

                            let w0 = decode_e2m1x2_f16x2(b, w_vec[0], pair_idx)?;
                            let x0 = b.bitcast_u32_to_f16x2(x_vecs[0][p_idx]);
                            p_acc[g0_slot] = b.fma_f16x2(w0, x0, p_acc[g0_slot]);

                            let w2 = decode_e2m1x2_f16x2(b, w_vec[2], pair_idx)?;
                            let x2 = b.bitcast_u32_to_f16x2(x_vecs[2][p_idx]);
                            p_acc[g1_slot] = b.fma_f16x2(w2, x2, p_acc[g1_slot]);

                            let w1 = decode_e2m1x2_f16x2(b, w_vec[1], pair_idx)?;
                            let x1 = b.bitcast_u32_to_f16x2(x_vecs[1][p_idx]);
                            p_acc[g0_slot] = b.fma_f16x2(w1, x1, p_acc[g0_slot]);

                            let w3 = decode_e2m1x2_f16x2(b, w_vec[3], pair_idx)?;
                            let x3 = b.bitcast_u32_to_f16x2(x_vecs[3][p_idx]);
                            p_acc[g1_slot] = b.fma_f16x2(w3, x3, p_acc[g1_slot]);
                        }
                        let f_g0 = b.add_f32(b.f16x2_sum_to_f32(p_acc[0]), b.f16x2_sum_to_f32(p_acc[1]));
                        let f_g1 = b.add_f32(b.f16x2_sum_to_f32(p_acc[2]), b.f16x2_sum_to_f32(p_acc[3]));
                        let (s0, s1) = scales_decoded[r];
                        let acc_idx = mi * rows_per_warp + r;
                        b.assign_f32(accs[acc_idx][0], b.fma_f32(f_g0, s0, accs[acc_idx][0]));
                        b.assign_f32(accs[acc_idx][1], b.fma_f32(f_g1, s1, accs[acc_idx][1]));
                    }
                }
            }
            Ok(())
        })?;

        let sg = SubgroupGeom::new(subgroup);
        let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id, zero_u);
        env.ensure_node_output_cells(b, node)?;
        let mut row_sums = Vec::with_capacity(tile_m * rows_per_warp);
        for mi in 0..tile_m {
            let m_row = m_rows[mi];
            let write_pred = match m_lim {
                Some(m_u) => b.and_pred(is_lane0, b.cmp_u32(SimtCmp::Lt, m_row, m_u)),
                None => is_lane0,
            };
            for r in 0..rows_per_warp {
                let acc_idx = mi * rows_per_warp + r;
                let sum = sg.reduce_xor(b, b.add_f32(accs[acc_idx][0], accs[acc_idx][1]), subgroup);
                row_sums.push(sum);
                let row_idx = row_indices[r];
                b.if_else(
                    write_pred,
                    |b| {
                        emit_row_output_guarded(
                            b,
                            node,
                            sum,
                            row_idx,
                            n_guard_lim,
                            out_row_stride,
                            (tile_m > 1).then_some(m_row),
                            Some(out_dest),
                            env,
                        )
                    },
                    |_| Ok(()),
                )?;
            }
        }
        publish_multi_row_outputs(b, node, &row_sums, env);
        return Ok(());
    }

    // Single-row-per-CTA path (`grid_x = N`, no `MultiRowWarpMapping`).
    let x_row_base = x_row_bases[0];
    let phys_row = match w_row_base {
        Some(w_rb) => b.add_u32(cta_x, w_rb),
        None => cta_x,
    };
    let (code_base, scale_base) = resolve_row_planes(b, phys_row)?;

    let acc0 = b.alloc_f32(zero_f);
    let acc1 = b.alloc_f32(zero_f);
    let acc2 = b.alloc_f32(zero_f);
    let acc3 = b.alloc_f32(zero_f);

    let lane_byte_init = b.mul_u32(tid, c16);
    let step_bytes = b.const_u32(block_dim_x.saturating_mul(16));

    b.for_loop_u32(lane_byte_init, k_bytes_total, step_bytes, None, |b, w_off| {
        let x_off = b.shl_u32(w_off, c2);
        let scale_word_off = b.shl_u32(b.shr_u32(w_off, c5), c2);
        let bit_shift_lo = b.and_u32(w_off, c16);
        let bit_shift_hi = b.add_u32(bit_shift_lo, c8);

        let w_vec = b.ld_global_v4_u32(
            crate::Window16B::verified(code_base, w_off, "quant_nvfp4_code_16b"),
            streaming_loads,
        );
        let s_pack = b.ld_global_u32(scale_base, scale_word_off, false);
        let x_vecs = [
            b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, x_off, "quant_x_16b"), false),
            b.ld_global_v4_u32(
                crate::Window16B::verified(x_row_base, b.add_u32(x_off, c16), "quant_x_16b"),
                false,
            ),
            b.ld_global_v4_u32(
                crate::Window16B::verified(x_row_base, b.add_u32(x_off, c32), "quant_x_16b"),
                false,
            ),
            b.ld_global_v4_u32(
                crate::Window16B::verified(x_row_base, b.add_u32(x_off, c48), "quant_x_16b"),
                false,
            ),
        ];

        let mut p_acc = [zero_h2, zero_h2, zero_h2, zero_h2];
        for pair_idx in 0..4u8 {
            let p_idx = pair_idx as usize;
            let g0_slot = p_idx & 1;
            let g1_slot = 2 + (p_idx & 1);

            let w0 = decode_e2m1x2_f16x2(b, w_vec[0], pair_idx)?;
            let x0 = b.bitcast_u32_to_f16x2(x_vecs[0][p_idx]);
            p_acc[g0_slot] = b.fma_f16x2(w0, x0, p_acc[g0_slot]);

            let w2 = decode_e2m1x2_f16x2(b, w_vec[2], pair_idx)?;
            let x2 = b.bitcast_u32_to_f16x2(x_vecs[2][p_idx]);
            p_acc[g1_slot] = b.fma_f16x2(w2, x2, p_acc[g1_slot]);

            let w1 = decode_e2m1x2_f16x2(b, w_vec[1], pair_idx)?;
            let x1 = b.bitcast_u32_to_f16x2(x_vecs[1][p_idx]);
            p_acc[g0_slot] = b.fma_f16x2(w1, x1, p_acc[g0_slot]);

            let w3 = decode_e2m1x2_f16x2(b, w_vec[3], pair_idx)?;
            let x3 = b.bitcast_u32_to_f16x2(x_vecs[3][p_idx]);
            p_acc[g1_slot] = b.fma_f16x2(w3, x3, p_acc[g1_slot]);
        }

        let f0 = b.f16x2_sum_to_f32(p_acc[0]);
        let f1 = b.f16x2_sum_to_f32(p_acc[1]);
        let f2 = b.f16x2_sum_to_f32(p_acc[2]);
        let f3 = b.f16x2_sum_to_f32(p_acc[3]);
        let s0 = decode_resident_scale_byte(b, b.shr_u32(s_pack, bit_shift_lo), geom.scale_layout)?;
        let s1 = decode_resident_scale_byte(b, b.shr_u32(s_pack, bit_shift_hi), geom.scale_layout)?;

        b.assign_f32(acc0, b.fma_f32(f0, s0, acc0));
        b.assign_f32(acc1, b.fma_f32(f1, s0, acc1));
        b.assign_f32(acc2, b.fma_f32(f2, s1, acc2));
        b.assign_f32(acc3, b.fma_f32(f3, s1, acc3));
        Ok(())
    })?;

    let sum = b.add_f32(b.add_f32(acc0, acc1), b.add_f32(acc2, acc3));
    let row_coord = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
    let out_idx64 = if out_dest.row_base.is_some()
        || out_dest.col_base.is_some()
        || out_dest.batch_elem_off.is_some()
        || out_dest.col_stride.is_some()
    {
        out_dest.elem_index_u64(b, row_coord, cta_x)
    } else {
        let out_idx = match out_row_stride {
            Some(_) => contract_output_index(b, row_coord, cta_x, out_row_stride),
            None => cta_x,
        };
        SimtVal64::U32(out_idx)
    };
    reduce_cta_f32_and_store(b, node, sum, tid, out_idx64, block_dim_x, env)
}

/// Generic split-plane 128-bit `ld.global.v4.u32` decode GEMV for `Mma16Fp4BFragment` +
/// `Mma16TileFactors` resident formats (`@mma16`), driven purely by `ResidentRowGeometry`.
///
/// Each 32-lane warp reads 512 contiguous bytes (`32 * 16B`, 100% coalesced `v4.u32`) per
/// 64-column K-block across 16 rows (`g_row = lane >> 2` -> rows `g_row` and `g_row + 8`,
/// `t = lane & 3` -> 4 column quads). Each pair of rows shares the exact same 2x `v4.u32`
/// activation loads (`x_lo`, `x_hi`) and reduces in only 2 warp butterfly shuffles.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract_resident_mma16_e2m1<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    w_base: B::U64,
    w_row_base: Option<B::U32>,
    x_row_bases: &[B::U64],
    m_rows: &[B::U32],
    m_lim: Option<B::U32>,
    out_dest: &super::contract::ContractOutputDest<B>,
    geom: &ResidentRowGeometry,
    packets_per_sb: u32,
    tile_n: u32,
    const_k: u32,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    if !geom.code_plane_is_16b_aligned() || geom.tile_rows != 16 {
        return Err(
            "Mma16Fp4BFragment resident decode requires 16B-aligned code plane and tile_rows == 16"
                .to_string(),
        );
    }
    if const_k == 0 || const_k % 64 != 0 {
        return Err(format!(
            "Mma16Fp4BFragment resident decode requires static K > 0 and K % 64 == 0, got {const_k}"
        ));
    }
    let sg = SubgroupGeom::from_builder(b);
    let block_dim_x = env.block_dim_x(b);
    if block_dim_x < 32 || block_dim_x % 32 != 0 || sg.size() < 4 {
        return Err(format!(
            "Mma16Fp4BFragment resident decode requires block_dim_x >= 32 (multiple of 32) and subgroup_size >= 4, got block_dim_x={block_dim_x}, subgroup_size={}",
            sg.size()
        ));
    }
    // `Mma16Fp4BFragment` maps 16 rows × 64 cols onto 32-lane virtual warps
    // (8 row pairs × 4 column quads). On wavefront64 (`sg = 64`), each 64-lane
    // wavefront executes two 32-lane virtual warps while intra-quad XOR shuffles
    // (`width = 4`) use the hardware `SubgroupGeom`.
    let warps_per_cta = block_dim_x / 32;
    if !packets_per_sb.is_power_of_two() {
        return Err(format!(
            "Mma16TileFactors packets_per_sb must be power-of-two, got {packets_per_sb}"
        ));
    }

    let tiles_per_cta = if tile_n <= 16 {
        1u32
    } else if tile_n % 16 == 0 {
        tile_n / 16
    } else {
        return Err(format!(
            "Mma16Fp4BFragment tile_n ({tile_n}) must be <= 16 or a multiple of 16"
        ));
    };
    if warps_per_cta % tiles_per_cta != 0 {
        return Err(format!(
            "Mma16Fp4BFragment warps_per_cta ({warps_per_cta}) must be a multiple of tiles_per_cta ({tiles_per_cta})"
        ));
    }
    let warps_per_tile = warps_per_cta / tiles_per_cta;
    if !warps_per_tile.is_power_of_two() {
        return Err(format!(
            "Mma16Fp4BFragment warps_per_tile ({warps_per_tile}) must be a power of two"
        ));
    }

    let tid = b.tid_x();
    let cta_x = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    let zero_u = b.const_u32(0);
    let zero_f = b.const_f32(0.0);
    let zero_h2 = b.bitcast_u32_to_f16x2(zero_u);
    let c2 = b.const_u32(2);
    let c4 = b.const_u32(4);
    let c7 = b.const_u32(7);
    let c8 = b.const_u32(8);
    let c9 = b.const_u32(9);
    let c16 = b.const_u32(16);
    let c64 = b.const_u32(64);

    let lane = b.and_u32(tid, b.const_u32(31));
    let warp_id = b.shr_u32(tid, b.const_u32(5));
    let g_row = b.shr_u32(lane, c2);
    let t = b.and_u32(lane, b.const_u32(3));

    let (tile_in_cta, k_warp_id) = if warps_per_tile == 1 {
        (if tiles_per_cta == 1 { zero_u } else { warp_id }, zero_u)
    } else if tiles_per_cta == 1 {
        (zero_u, warp_id)
    } else {
        let wpt_shift = b.const_u32(warps_per_tile.trailing_zeros());
        let wpt_mask = b.const_u32(warps_per_tile - 1);
        (b.shr_u32(warp_id, wpt_shift), b.and_u32(warp_id, wpt_mask))
    };

    let tile_idx = if tiles_per_cta == 1 {
        cta_x
    } else {
        b.add_u32(b.mul_u32(cta_x, b.const_u32(tiles_per_cta)), tile_in_cta)
    };
    let addr_tile_idx = if let Some(n_ext) = env.ctx.abi.n_extent {
        let total_tiles = n_ext.div_ceil(16);
        if tiles_per_cta > 1 && total_tiles % tiles_per_cta != 0 {
            let ok = b.cmp_u32(SimtCmp::Lt, tile_idx, b.const_u32(total_tiles));
            b.selp_u32(tile_idx, zero_u, ok)
        } else {
            tile_idx
        }
    } else {
        tile_idx
    };

    let tile_stride_u = b.const_u32(
        u32::try_from(geom.tile_stride_bytes)
            .map_err(|_| format!("tile_stride_bytes {} exceeds u32", geom.tile_stride_bytes))?,
    );
    let phys_tile_idx = match w_row_base {
        Some(w_rb) => b.add_u32(addr_tile_idx, b.shr_u32(w_rb, c4)),
        None => addr_tile_idx,
    };
    let tile_delta = b.mul_wide_u32(phys_tile_idx, tile_stride_u);
    let tile_base = b.add_base_u64(w_base, tile_delta);
    let code_tile_base = if geom.code_plane_offset_in_tile == 0 {
        tile_base
    } else {
        b.add_base_u64(tile_base, b.const_u64(geom.code_plane_offset_in_tile))
    };
    let scale_tile_base = b.add_base_u64(tile_base, b.const_u64(geom.scale_plane_offset_in_tile));

    let phys_row_groups = u32::try_from(geom.row_groups)
        .map_err(|_| format!("row_groups {} exceeds u32", geom.row_groups))?;
    let phys_row_groups_u = b.const_u32(phys_row_groups);
    let logical_row_groups = const_k / 64;
    if logical_row_groups > phys_row_groups {
        return Err(format!(
            "Mma16Fp4BFragment logical row_groups ({logical_row_groups}) exceeds physical row_groups ({phys_row_groups})"
        ));
    }
    let logical_row_groups_u = b.const_u32(logical_row_groups);
    let k_step_u = b.const_u32(warps_per_tile);

    // Loop-invariant lane offsets and scale byte shifts.
    let lane_code_off = b.shl_u32(lane, c4);
    let t_x_off = b.shl_u32(t, c4);
    let lo_shift = b.shl_u32(b.and_u32(t, c2), c2); // 0 for t=0,1; 8 for t=2,3
    let hi_shift = b.add_u32(lo_shift, c16); // 16 for t=0,1; 24 for t=2,3

    let ppsb_shift = b.const_u32(packets_per_sb.trailing_zeros());
    let ppsb_mask = b.const_u32(packets_per_sb - 1);
    let sb_stride_u = b.const_u32(packets_per_sb.saturating_mul(4 * 16));
    let uniform_sb = phys_row_groups % packets_per_sb == 0;
    let uniform_sb_row_bytes = packets_per_sb.saturating_mul(4);
    let r0_uniform_off = b.mul_u32(b.shl_u32(g_row, b.const_u32(1)), b.const_u32(uniform_sb_row_bytes));
    let r1_uniform_off = b.add_u32(r0_uniform_off, b.const_u32(uniform_sb_row_bytes));

    let tile_m = m_rows.len();
    let mut acc_r0_lo = Vec::with_capacity(tile_m);
    let mut acc_r0_hi = Vec::with_capacity(tile_m);
    let mut acc_r1_lo = Vec::with_capacity(tile_m);
    let mut acc_r1_hi = Vec::with_capacity(tile_m);
    for _ in 0..tile_m {
        acc_r0_lo.push(b.alloc_f32(zero_f));
        acc_r0_hi.push(b.alloc_f32(zero_f));
        acc_r1_lo.push(b.alloc_f32(zero_f));
        acc_r1_hi.push(b.alloc_f32(zero_f));
    }

    b.for_loop_u32(k_warp_id, logical_row_groups_u, k_step_u, None, |b, kb| {
        let code_off = b.add_u32(b.shl_u32(kb, c9), lane_code_off);
        let x_lo_off = b.add_u32(b.shl_u32(kb, c7), t_x_off);
        let x_hi_off = b.add_u32(x_lo_off, c64);

        let sb = b.shr_u32(kb, ppsb_shift);
        let within_sb = b.and_u32(kb, ppsb_mask);
        let sb_base = b.add_u32(b.mul_u32(sb, sb_stride_u), b.shl_u32(within_sb, c2));
        let (s_r0_off, s_r1_off) = if uniform_sb {
            (b.add_u32(sb_base, r0_uniform_off), b.add_u32(sb_base, r1_uniform_off))
        } else {
            let sb_start = b.shl_u32(sb, ppsb_shift);
            let rem = b.sub_u32(phys_row_groups_u, sb_start);
            let ppsb_u = b.const_u32(packets_per_sb);
            let is_tail = b.cmp_u32(SimtCmp::Lt, rem, ppsb_u);
            let sb_pkts = b.selp_u32(rem, ppsb_u, is_tail);
            let sb_row_bytes = b.shl_u32(sb_pkts, c2);
            let r0_off = b.mul_u32(b.shl_u32(g_row, b.const_u32(1)), sb_row_bytes);
            let s0 = b.add_u32(sb_base, r0_off);
            let s1 = b.add_u32(s0, sb_row_bytes);
            (s0, s1)
        };

        // Issue weight + scale loads ONCE per K-block and reuse across all `tile_m` rows.
        let w_vec = b.ld_global_v4_u32(
            crate::Window16B::verified(code_tile_base, code_off, "quant_mma16_code_16b"),
            streaming_loads,
        );
        let s_r0_pack = b.ld_global_u32(scale_tile_base, s_r0_off, false);
        let s_r1_pack = b.ld_global_u32(scale_tile_base, s_r1_off, false);

        if tile_m == 1 {
            let x_row_base = x_row_bases[0];
            let x_lo = b.ld_global_v4_u32(
                crate::Window16B::verified(x_row_base, x_lo_off, "quant_x_lo_16b"),
                false,
            );
            let x_hi = b.ld_global_v4_u32(
                crate::Window16B::verified(x_row_base, x_hi_off, "quant_x_hi_16b"),
                false,
            );

            let mut p_r0_lo = zero_h2;
            let mut p_r1_lo = zero_h2;
            let mut p_r0_hi = zero_h2;
            let mut p_r1_hi = zero_h2;
            for pair_idx in 0..4u8 {
                let p_idx = pair_idx as usize;
                let x_lo_h2 = b.bitcast_u32_to_f16x2(x_lo[p_idx]);
                let x_hi_h2 = b.bitcast_u32_to_f16x2(x_hi[p_idx]);

                let w0 = decode_e2m1x2_f16x2(b, w_vec[0], pair_idx)?;
                p_r0_lo = b.fma_f16x2(w0, x_lo_h2, p_r0_lo);

                let w1 = decode_e2m1x2_f16x2(b, w_vec[1], pair_idx)?;
                p_r1_lo = b.fma_f16x2(w1, x_lo_h2, p_r1_lo);

                let w2 = decode_e2m1x2_f16x2(b, w_vec[2], pair_idx)?;
                p_r0_hi = b.fma_f16x2(w2, x_hi_h2, p_r0_hi);

                let w3 = decode_e2m1x2_f16x2(b, w_vec[3], pair_idx)?;
                p_r1_hi = b.fma_f16x2(w3, x_hi_h2, p_r1_hi);
            }

            let s_r0_lo = decode_resident_scale_byte(b, b.shr_u32(s_r0_pack, lo_shift), geom.scale_layout)?;
            let s_r0_hi = decode_resident_scale_byte(b, b.shr_u32(s_r0_pack, hi_shift), geom.scale_layout)?;
            let s_r1_lo = decode_resident_scale_byte(b, b.shr_u32(s_r1_pack, lo_shift), geom.scale_layout)?;
            let s_r1_hi = decode_resident_scale_byte(b, b.shr_u32(s_r1_pack, hi_shift), geom.scale_layout)?;

            b.assign_f32(acc_r0_lo[0], b.fma_f32(b.f16x2_sum_to_f32(p_r0_lo), s_r0_lo, acc_r0_lo[0]));
            b.assign_f32(acc_r0_hi[0], b.fma_f32(b.f16x2_sum_to_f32(p_r0_hi), s_r0_hi, acc_r0_hi[0]));
            b.assign_f32(acc_r1_lo[0], b.fma_f32(b.f16x2_sum_to_f32(p_r1_lo), s_r1_lo, acc_r1_lo[0]));
            b.assign_f32(acc_r1_hi[0], b.fma_f32(b.f16x2_sum_to_f32(p_r1_hi), s_r1_hi, acc_r1_hi[0]));
        } else {
            // Decode all 16 E2M1x2 weight pairs and 4 scales ONCE, then stream `tile_m` X rows.
            let mut w_dec = [[zero_h2; 4]; 4];
            for w_i in 0..4usize {
                for pair_idx in 0..4u8 {
                    w_dec[w_i][pair_idx as usize] = decode_e2m1x2_f16x2(b, w_vec[w_i], pair_idx)?;
                }
            }
            let s_r0_lo = decode_resident_scale_byte(b, b.shr_u32(s_r0_pack, lo_shift), geom.scale_layout)?;
            let s_r0_hi = decode_resident_scale_byte(b, b.shr_u32(s_r0_pack, hi_shift), geom.scale_layout)?;
            let s_r1_lo = decode_resident_scale_byte(b, b.shr_u32(s_r1_pack, lo_shift), geom.scale_layout)?;
            let s_r1_hi = decode_resident_scale_byte(b, b.shr_u32(s_r1_pack, hi_shift), geom.scale_layout)?;

            for mi in 0..tile_m {
                let x_row_base = x_row_bases[mi];
                let x_lo = b.ld_global_v4_u32(
                    crate::Window16B::verified(x_row_base, x_lo_off, "quant_x_lo_16b"),
                    false,
                );
                let x_hi = b.ld_global_v4_u32(
                    crate::Window16B::verified(x_row_base, x_hi_off, "quant_x_hi_16b"),
                    false,
                );

                let mut p_r0_lo = zero_h2;
                let mut p_r1_lo = zero_h2;
                let mut p_r0_hi = zero_h2;
                let mut p_r1_hi = zero_h2;
                for p_idx in 0..4usize {
                    let x_lo_h2 = b.bitcast_u32_to_f16x2(x_lo[p_idx]);
                    let x_hi_h2 = b.bitcast_u32_to_f16x2(x_hi[p_idx]);
                    p_r0_lo = b.fma_f16x2(w_dec[0][p_idx], x_lo_h2, p_r0_lo);
                    p_r1_lo = b.fma_f16x2(w_dec[1][p_idx], x_lo_h2, p_r1_lo);
                    p_r0_hi = b.fma_f16x2(w_dec[2][p_idx], x_hi_h2, p_r0_hi);
                    p_r1_hi = b.fma_f16x2(w_dec[3][p_idx], x_hi_h2, p_r1_hi);
                }

                b.assign_f32(acc_r0_lo[mi], b.fma_f32(b.f16x2_sum_to_f32(p_r0_lo), s_r0_lo, acc_r0_lo[mi]));
                b.assign_f32(acc_r0_hi[mi], b.fma_f32(b.f16x2_sum_to_f32(p_r0_hi), s_r0_hi, acc_r0_hi[mi]));
                b.assign_f32(acc_r1_lo[mi], b.fma_f32(b.f16x2_sum_to_f32(p_r1_lo), s_r1_lo, acc_r1_lo[mi]));
                b.assign_f32(acc_r1_hi[mi], b.fma_f32(b.f16x2_sum_to_f32(p_r1_hi), s_r1_hi, acc_r1_hi[mi]));
            }
        }
        Ok(())
    })?;

    // Intra-quad reduction over the 4 lanes `t = 0..4` (only 2 shuffles per row).
    let mut sum_r0 = Vec::with_capacity(tile_m);
    let mut sum_r1 = Vec::with_capacity(tile_m);
    for mi in 0..tile_m {
        sum_r0.push(sg.reduce_xor(b, b.add_f32(acc_r0_lo[mi], acc_r0_hi[mi]), 4));
        sum_r1.push(sg.reduce_xor(b, b.add_f32(acc_r1_lo[mi], acc_r1_hi[mi]), 4));
    }

    let tile_rows_divisor = tiles_per_cta * 16;
    let mapping_opt = env.state.borrow().multi_row_warp_mapping.clone();
    let out_row_stride =
        resolve_e2m1_out_row_stride(b, node, w_tensor, mapping_opt.as_ref(), env)?;
    let is_t0 = b.cmp_u32(SimtCmp::Eq, t, zero_u);
    env.ensure_node_output_cells(b, node)?;
    if warps_per_tile == 1 {
        let n_guard_lim = resolve_resident_n_guard_lim(
            b,
            node,
            w_tensor,
            tile_rows_divisor,
            mapping_opt.as_ref(),
            env,
        )?;
        let base_row = b.shl_u32(tile_idx, c4);
        let row0 = b.add_u32(base_row, g_row);
        let row1 = b.add_u32(row0, c8);
        for mi in 0..tile_m {
            let m_row = m_rows[mi];
            let write_pred = match m_lim {
                Some(m_u) => b.and_pred(is_t0, b.cmp_u32(SimtCmp::Lt, m_row, m_u)),
                None => is_t0,
            };
            let sr0 = sum_r0[mi];
            let sr1 = sum_r1[mi];
            b.if_else(
                write_pred,
                |b| {
                    emit_row_output_guarded(
                        b,
                        node,
                        sr0,
                        row0,
                        n_guard_lim,
                        out_row_stride,
                        (tile_m > 1).then_some(m_row),
                        Some(out_dest),
                        env,
                    )?;
                    emit_row_output_guarded(
                        b,
                        node,
                        sr1,
                        row1,
                        n_guard_lim,
                        out_row_stride,
                        (tile_m > 1).then_some(m_row),
                        Some(out_dest),
                        env,
                    )
                },
                |_| Ok(()),
            )?;
        }
        return Ok(());
    }

    // Multi-warp-per-tile cross-warp reduction via tiny SMEM scratch (`tile_m * warps_per_cta * 16 * 4` B).
    let smem_bytes = seismic_schedule::planner::mma16_warp_tile_reduce_smem_bytes(
        tile_m as u32,
        warps_per_cta * 32,
        32,
    );
    let reqs = [seismic_schedule::scratch::LocalTempRequest {
        id: "mma16_tile_reduce".to_string(),
        owner_origin: "contract_quantized_mma16_tile_reduce".to_string(),
        scope: ValueReplicationScope::Cta,
        elem_bytes: 4,
        extents: vec![SymExpr::Const(i64::from((smem_bytes / 4).max(1)))],
        align_bytes: 4,
        live_interval: (0, 0),
        participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
        phase_deps: vec![0],
    }];
    let solved = seismic_schedule::scratch::solve_launch_local_layout(
        &reqs,
        smem_bytes.max(4),
        &|_| None,
    )?;
    let mut reduce_arena = env.open_planned_smem_arena(b, &solved.layout, &solved.derived_fences)?;
    let reduce_slot = reduce_arena.take_slot_by_id("mma16_tile_reduce")?;
    reduce_arena.begin_write(&reduce_slot, 0)?;
    let smem = reduce_arena.slot_addr_for_write(
        &reduce_slot,
        crate::SlotOffset::Static { byte_offset: 0 },
        4,
        4,
    )?;
    b.if_else(
        is_t0,
        |b| {
            let warp_slot = b.shl_u32(warp_id, c4);
            let row_slot0 = b.add_u32(warp_slot, g_row);
            for mi in 0..tile_m {
                let mi_slot = if mi == 0 {
                    row_slot0
                } else {
                    b.add_u32(row_slot0, b.const_u32((mi as u32) * warps_per_cta * 16))
                };
                let off0 = b.add_u32(smem, b.shl_u32(mi_slot, c2));
                let off1 = b.add_u32(off0, b.const_u32(8 * 4));
                b.st_shared_f32(off0, sum_r0[mi]);
                b.st_shared_f32(off1, sum_r1[mi]);
            }
            Ok(())
        },
        |_| Ok(()),
    )?;
    reduce_arena.finish_write(&reduce_slot)?;
    let reduce_tok = reduce_arena
        .handoff_phase(&[&reduce_slot], 0, 0)?
        .pop()
        .expect("mma16_tile_reduce phase token");
    let smem = reduce_arena.slot_addr_for_read(
        &reduce_slot,
        &reduce_tok,
        crate::SlotOffset::Static { byte_offset: 0 },
        4,
        4,
    )?;

    let is_writer = b.and_pred(
        b.cmp_u32(SimtCmp::Eq, k_warp_id, zero_u),
        b.cmp_u32(SimtCmp::Lt, lane, c16),
    );
    b.if_else(
        is_writer,
        |b| {
            let tile_warp_base = if tiles_per_cta == 1 {
                zero_u
            } else {
                b.mul_u32(tile_in_cta, b.const_u32(warps_per_tile * 16))
            };
            let base_slot = b.add_u32(tile_warp_base, lane);
            let n_guard_lim = resolve_resident_n_guard_lim(
                b,
                node,
                w_tensor,
                tile_rows_divisor,
                mapping_opt.as_ref(),
                env,
            )?;
            let out_row = b.add_u32(b.shl_u32(tile_idx, c4), lane);
            for mi in 0..tile_m {
                let mi_slot = if mi == 0 {
                    base_slot
                } else {
                    b.add_u32(base_slot, b.const_u32((mi as u32) * warps_per_cta * 16))
                };
                let first_off = b.add_u32(smem, b.shl_u32(mi_slot, c2));
                let mut total = b.ld_shared_f32(first_off);
                for w in 1..warps_per_tile {
                    let w_off = b.add_u32(first_off, b.const_u32(w * 16 * 4));
                    total = b.add_f32(total, b.ld_shared_f32(w_off));
                }
                let m_row = m_rows[mi];
                if let Some(m_u) = m_lim {
                    let m_ok = b.cmp_u32(SimtCmp::Lt, m_row, m_u);
                    b.if_else(
                        m_ok,
                        |b| {
                            emit_row_output_guarded(
                                b,
                                node,
                                total,
                                out_row,
                                n_guard_lim,
                                out_row_stride,
                                Some(m_row),
                                Some(out_dest),
                                env,
                            )
                        },
                        |_| Ok(()),
                    )?;
                } else {
                    emit_row_output_guarded(
                        b,
                        node,
                        total,
                        out_row,
                        n_guard_lim,
                        out_row_stride,
                        (tile_m > 1).then_some(m_row),
                        Some(out_dest),
                        env,
                    )?;
                }
            }
            Ok(())
        },
        |_| Ok(()),
    )
}

/// Register-only Split-K GEMV (`M <= 8` decode) for `NativeUnpack { E2M1 -> F16x2 }`:
/// - Hoisted 64-bit bases before K loop (zero 64-bit pointer increments inside K loop).
/// - Zero `cp.async`, zero SMEM (except multi-warp-per-tile/row cross-warp reduction).
/// - Dispatches directly on `OperandFormat::resident_row_geometry` when the weight format
///   is a 16B-aligned split-plane `PackedRows` layout (`@rows16` / `@mma16`), emitting
///   128-bit `ld.global.v4.u32` streaming code loads and contiguous scale loads with zero
///   format-name hardcoding.
/// - For interleaved block formats (`gguf_nvfp4`, `nvfp4g16a4`), derives physical offsets
///   and alignment legality directly from `BlockPlaneLayout`.
#[allow(clippy::too_many_arguments)]
pub(super) fn lower_contract_native_unpack_e2m1<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    recipe: &ExecutableOperandRecipe,
    kernel_path: seismic_schedule::planning::contract::QuantizedContractKernelPath,
    tile_n: u32,
    _tile_k: u32,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    // Hoist 64-bit bases BEFORE the K loop (never incremented inside K loop).
    let w_base = env.buf_base(b, w_tensor)?;
    let x_base = env.buf_base(b, x_tensor)?;
    let (_, const_k_lim) = resolve_contract_k_lim(b, node, w_tensor, x_tensor, env)?;
    let const_k = const_k_lim.ok_or_else(|| {
        "NativeUnpack(E2M1 -> F16x2) fast path requires a statically known K extent".to_string()
    })?;
    if !recipe
        .format()
        .planes()
        .is_some_and(|p| p.group_elems == 16)
    {
        return Err(format!(
            "NativeUnpack(E2M1 -> F16x2) fast path requires group_elems == 16, got format '{}'",
            recipe.format().name()
        ));
    }
    let w_phys_k = match super::contract::resolve_static_tensor_physical_k(w_tensor, env) {
        Some(Ok(k)) => k,
        Some(Err(())) => {
            return Err(
                "NativeUnpack(E2M1 -> F16x2) fast path requires a statically known W physical K"
                    .to_string(),
            );
        }
        None => const_k,
    };
    let x_phys_k = match super::contract::resolve_static_tensor_physical_k(x_tensor, env) {
        Some(Ok(k)) => k,
        Some(Err(())) => {
            return Err(
                "NativeUnpack(E2M1 -> F16x2) fast path requires a statically known X physical K"
                    .to_string(),
            );
        }
        None => const_k,
    };
    let offsets = resolve_contract_operand_offsets(b, node, w_tensor, x_tensor, env)?;
    let mapping_opt = env.state.borrow().multi_row_warp_mapping.clone();
    let row_cta = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
    let (m_rows, m_lim) = multi_row_coordinates(b, row_cta, mapping_opt.as_ref(), env)?;
    let n_lim = if let Some(ref mapping) = mapping_opt {
        if sym_expr_in_scope(&mapping.logical_n, env) {
            Some(eval_sym_expr_u32(b, &mapping.logical_n, env)?)
        } else {
            resolve_contract_n_lim(b, node, w_tensor, env)?
        }
    } else {
        resolve_contract_n_lim(b, node, w_tensor, env)?
    };
    let out_dest = super::contract::ContractOutputDest::resolve(b, node, n_lim, &offsets, env)?;
    let x_row_bases =
        resolve_f16_x_row_bases(b, x_tensor, x_base, x_phys_k, &m_rows, m_lim, &offsets, env)?;

    // Exhaustive dispatch on schedule-owned `QuantizedContractKernelPath`
    // (zero layout rule re-derivation in codegen).
    use seismic_schedule::planning::contract::QuantizedContractKernelPath;
    match kernel_path {
        QuantizedContractKernelPath::E2M1ResidentRows16 => {
            let geom = recipe
                .format()
                .resident_row_geometry(u64::from(w_phys_k))
                .map_err(|e| format!("E2M1ResidentRows16 missing resident row geometry: {e}"))?;
            return lower_contract_resident_rows16_e2m1(
                b,
                node,
                w_tensor,
                w_base,
                offsets.w_row_base,
                &x_row_bases,
                &m_rows,
                m_lim,
                &out_dest,
                recipe.format(),
                &geom,
                const_k,
                w_phys_k,
                streaming_loads,
                env,
            );
        }
        QuantizedContractKernelPath::E2M1ResidentMma16 { packets_per_sb } => {
            let geom = recipe
                .format()
                .resident_row_geometry(u64::from(w_phys_k))
                .map_err(|e| format!("E2M1ResidentMma16 missing resident row geometry: {e}"))?;
            return lower_contract_resident_mma16_e2m1(
                b,
                node,
                w_tensor,
                w_base,
                offsets.w_row_base,
                &x_row_bases,
                &m_rows,
                m_lim,
                &out_dest,
                &geom,
                packets_per_sb,
                tile_n,
                const_k,
                streaming_loads,
                env,
            );
        }
        QuantizedContractKernelPath::E2M1Interleaved => {}
        QuantizedContractKernelPath::GeneralQuantized => {
            return Err(
                "lower_contract_native_unpack_e2m1 called with GeneralQuantized path".to_string(),
            );
        }
    }

    let x_row_base = x_row_bases[0];

    if const_k == 0 || const_k % 32 != 0 {
        return Err(format!(
            "interleaved NativeUnpack(E2M1 -> F16x2) fast path requires static K > 0 and K % 32 == 0, got {const_k}"
        ));
    }

    let tid = b.tid_x();
    let cta_x = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    let block_dim_x = env.block_dim_x(b);
    let out_row_stride = resolve_e2m1_out_row_stride(b, node, w_tensor, None, env)?;
    let planes_opt = recipe.format().planes();
    let elems_per_block = recipe.format().elems_per_block().max(32);
    let bytes_per_block = recipe.format().bytes_per_block().max(16);
    let epb_shift = elems_per_block.trailing_zeros();
    let epb_mask = elems_per_block.saturating_sub(1);
    let bpb_u = b.const_u32(bytes_per_block);

    let k_bytes_total = b.const_u32(const_k / 2);
    let row_stride_bytes = if planes_opt.is_some() {
        b.const_u32(
            w_phys_k
                .div_ceil(elems_per_block)
                .saturating_mul(bytes_per_block),
        )
    } else {
        b.const_u32(w_phys_k / 2)
    };
    let phys_row = match offsets.w_row_base {
        Some(w_rb) => b.add_u32(cta_x, w_rb),
        None => cta_x,
    };
    let row_byte_delta = b.mul_wide_u32(phys_row, row_stride_bytes);
    // Outer >4 GiB window rebase happens strictly OUTSIDE the K loop.
    let w_row_base = b.add_base_u64(w_base, row_byte_delta);

    let zero_u = b.const_u32(0);
    let zero_f = b.const_f32(0.0);
    let zero_h2 = b.bitcast_u32_to_f16x2(zero_u);

    // 4 independent accumulators (`acc0..acc3`) break the 64-cycle hfma2 chain.
    let acc0 = b.alloc_f32(zero_f);
    let acc1 = b.alloc_f32(zero_f);
    let acc2 = b.alloc_f32(zero_f);
    let acc3 = b.alloc_f32(zero_f);

    let pkt_bytes = b.const_u32(16); // 128-bit = 16 bytes = 32 E2M1 weights per v4.u32 load
    // Multi-packet K striding: each lane starts at `tid * 16` and steps by `block_dim_x * 16`.
    let step_bytes = b.const_u32(block_dim_x.saturating_mul(16));
    let lane_byte_init = b.mul_u32(tid, pkt_bytes);
    let stride_x = b.const_u32(4); // 4x expansion from 4-bit E2M1 to 16-bit F16
    let c16 = b.const_u32(16);
    let c32 = b.const_u32(32);
    let c48 = b.const_u32(48);

    b.for_loop_u32(lane_byte_init, k_bytes_total, step_bytes, None, |b, w_off| {
        // Compute physical code offset and per-group scale offsets from BlockPlaneLayout.
        let (code_off, group_scales) = if let Some(planes) = planes_opt {
            let elem_base = b.shl_u32(w_off, b.const_u32(1));
            let blk_idx = b.shr_u32(elem_base, b.const_u32(epb_shift));
            let elem_in_blk = b.and_u32(elem_base, b.const_u32(epb_mask));
            let blk_base = b.mul_u32(blk_idx, bpb_u);
            let low_off = b.const_u32(u32::from(planes.low_bits_offset));
            let code_in_blk = b.shr_u32(elem_in_blk, b.const_u32(1));
            let phys_code_off = b.add_u32(b.add_u32(blk_base, low_off), code_in_blk);

            let scales = if let Some(sc_off) = planes.scale_offset {
                let grp_elems = u32::from(planes.group_elems.max(1));
                let grp_shift = grp_elems.trailing_zeros();
                let sc_bytes = u32::from((planes.scale_bits / 8).max(1));
                let g0 = b.shr_u32(elem_in_blk, b.const_u32(grp_shift));
                let s_base = b.add_u32(blk_base, b.const_u32(u32::from(sc_off)));
                let s0_off = b.add_u32(s_base, b.mul_u32(g0, b.const_u32(sc_bytes)));
                let s1_off = b.add_u32(s0_off, b.const_u32(sc_bytes));
                Some((
                    load_plane_group_scale(b, w_row_base, s0_off, planes)?,
                    load_plane_group_scale(b, w_row_base, s1_off, planes)?,
                ))
            } else {
                None
            };
            (phys_code_off, scales)
        } else {
            (w_off, None)
        };

        // Issue ALL independent loads upfront BEFORE compute to saturate SM120 / M4 / RDNA BDP.
        // Only emit 128-bit `v4.u32` on the weight plane when BOTH `tensor_base_aligned_16b`
        // (origin alignment + view/scratch byte offsets % 16 == 0) AND `BlockPlaneLayout`
        // prove 16-byte alignment; otherwise issue 4 independent `u32` loads.
        let w_is_16b_aligned = super::contract_pipeline::tensor_base_aligned_16b(env, w_tensor)
            && planes_opt
                .map_or(true, |p| p.low_bits_offset % 16 == 0 && bytes_per_block % 16 == 0);
        let w_vec = if w_is_16b_aligned {
            b.ld_global_v4_u32(
                crate::Window16B::verified(w_row_base, code_off, "quant_w_is_16b_aligned"),
                streaming_loads,
            )
        } else {
            let c4 = b.const_u32(4);
            let c8 = b.const_u32(8);
            let c12 = b.const_u32(12);
            [
                b.ld_global_u32(w_row_base, code_off, streaming_loads),
                b.ld_global_u32(w_row_base, b.add_u32(code_off, c4), streaming_loads),
                b.ld_global_u32(w_row_base, b.add_u32(code_off, c8), streaming_loads),
                b.ld_global_u32(w_row_base, b.add_u32(code_off, c12), streaming_loads),
            ]
        };
        let x_off = b.mul_u32(w_off, stride_x);
        let x_vec0 = b.ld_global_v4_u32(crate::Window16B::verified(x_row_base, x_off, "quant_x_16b"), false);
        let x_vec1 = b.ld_global_v4_u32(
            crate::Window16B::verified(x_row_base, b.add_u32(x_off, c16), "quant_x_16b"),
            false,
        );
        let x_vec2 = b.ld_global_v4_u32(
            crate::Window16B::verified(x_row_base, b.add_u32(x_off, c32), "quant_x_16b"),
            false,
        );
        let x_vec3 = b.ld_global_v4_u32(
            crate::Window16B::verified(x_row_base, b.add_u32(x_off, c48), "quant_x_16b"),
            false,
        );

        // Pair activations according to `BlockPlaneLayout.nibble_order`:
        // - `SplitHalves { half_elems: 8 }` (canonical GGML NVFP4): byte `j` holds
        //   `(elem j, elem 8+j)`, so zip `(x_lo[j], x_hi[j])` via 1-cycle `prmt.b32`
        //   selectors `0x5410` (low f16 halves) and `0x7632` (high f16 halves).
        // - `Sequential`: byte `j` holds `(elem 2*j, elem 2*j+1)`, already paired.
        let is_split_halves_8 = planes_opt.is_some_and(|p| {
            p.nibble_order == seismic_operand::NibbleOrder::SplitHalves { half_elems: 8 }
        });
        let x_vecs = if is_split_halves_8 {
            [
                [
                    b.prmt_u32(x_vec0[0], x_vec1[0], 0x5410),
                    b.prmt_u32(x_vec0[0], x_vec1[0], 0x7632),
                    b.prmt_u32(x_vec0[1], x_vec1[1], 0x5410),
                    b.prmt_u32(x_vec0[1], x_vec1[1], 0x7632),
                ],
                [
                    b.prmt_u32(x_vec0[2], x_vec1[2], 0x5410),
                    b.prmt_u32(x_vec0[2], x_vec1[2], 0x7632),
                    b.prmt_u32(x_vec0[3], x_vec1[3], 0x5410),
                    b.prmt_u32(x_vec0[3], x_vec1[3], 0x7632),
                ],
                [
                    b.prmt_u32(x_vec2[0], x_vec3[0], 0x5410),
                    b.prmt_u32(x_vec2[0], x_vec3[0], 0x7632),
                    b.prmt_u32(x_vec2[1], x_vec3[1], 0x5410),
                    b.prmt_u32(x_vec2[1], x_vec3[1], 0x7632),
                ],
                [
                    b.prmt_u32(x_vec2[2], x_vec3[2], 0x5410),
                    b.prmt_u32(x_vec2[2], x_vec3[2], 0x7632),
                    b.prmt_u32(x_vec2[3], x_vec3[3], 0x5410),
                    b.prmt_u32(x_vec2[3], x_vec3[3], 0x7632),
                ],
            ]
        } else {
            [x_vec0, x_vec1, x_vec2, x_vec3]
        };

        // 4 independent F16x2 accumulators:
        // - Group 0 (words 0..2, 16 weights) -> p_acc[0], p_acc[1]
        // - Group 1 (words 2..4, 16 weights) -> p_acc[2], p_acc[3]
        // Interleaving `pair_idx` across the 4 independent accumulators breaks
        // the sequential hfma2 latency chain (zero RAW dependency between adjacent FMAs).
        let mut p_acc = [zero_h2, zero_h2, zero_h2, zero_h2];
        for pair_idx in 0..4u8 {
            let p_idx = pair_idx as usize;
            let g0_slot = p_idx & 1; // 0 or 1
            let g1_slot = 2 + (p_idx & 1); // 2 or 3

            let w0 = decode_e2m1x2_f16x2(b, w_vec[0], pair_idx)?;
            let x0 = b.bitcast_u32_to_f16x2(x_vecs[0][p_idx]);
            p_acc[g0_slot] = b.fma_f16x2(w0, x0, p_acc[g0_slot]);

            let w2 = decode_e2m1x2_f16x2(b, w_vec[2], pair_idx)?;
            let x2 = b.bitcast_u32_to_f16x2(x_vecs[2][p_idx]);
            p_acc[g1_slot] = b.fma_f16x2(w2, x2, p_acc[g1_slot]);

            let w1 = decode_e2m1x2_f16x2(b, w_vec[1], pair_idx)?;
            let x1 = b.bitcast_u32_to_f16x2(x_vecs[1][p_idx]);
            p_acc[g0_slot] = b.fma_f16x2(w1, x1, p_acc[g0_slot]);

            let w3 = decode_e2m1x2_f16x2(b, w_vec[3], pair_idx)?;
            let x3 = b.bitcast_u32_to_f16x2(x_vecs[3][p_idx]);
            p_acc[g1_slot] = b.fma_f16x2(w3, x3, p_acc[g1_slot]);
        }

        let f0 = b.f16x2_sum_to_f32(p_acc[0]);
        let f1 = b.f16x2_sum_to_f32(p_acc[1]);
        let f2 = b.f16x2_sum_to_f32(p_acc[2]);
        let f3 = b.f16x2_sum_to_f32(p_acc[3]);

        if let Some((s0, s1)) = group_scales {
            b.assign_f32(acc0, b.fma_f32(f0, s0, acc0));
            b.assign_f32(acc1, b.fma_f32(f1, s0, acc1));
            b.assign_f32(acc2, b.fma_f32(f2, s1, acc2));
            b.assign_f32(acc3, b.fma_f32(f3, s1, acc3));
        } else {
            b.assign_f32(acc0, b.add_f32(acc0, f0));
            b.assign_f32(acc1, b.add_f32(acc1, f1));
            b.assign_f32(acc2, b.add_f32(acc2, f2));
            b.assign_f32(acc3, b.add_f32(acc3, f3));
        }
        Ok(())
    })?;

    // Clean tree reduction of the 4 independent accumulators: `(acc0 + acc1) + (acc2 + acc3)`.
    let sum = b.add_f32(b.add_f32(acc0, acc1), b.add_f32(acc2, acc3));
    let out_row_coord = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
    let out_idx64 = if out_dest.row_base.is_some()
        || out_dest.col_base.is_some()
        || out_dest.batch_elem_off.is_some()
        || out_dest.col_stride.is_some()
    {
        out_dest.elem_index_u64(b, out_row_coord, cta_x)
    } else {
        let out_idx = match out_row_stride {
            Some(_) => contract_output_index(b, out_row_coord, cta_x, out_row_stride),
            None => cta_x,
        };
        SimtVal64::U32(out_idx)
    };
    reduce_cta_f32_and_store(b, node, sum, tid, out_idx64, block_dim_x, env)
}

/// Decode `(scale, Some(bias))` for one sub-block `sub` in `0..8` from a 16-byte-aligned
/// `SuperF16Packed6ScaleMin { d_offset: 0, dmin_offset: 2, scales_offset: 4 }` header
/// using a single 128-bit `ld.global.v4.u32` load instead of 5 scalar loads.
/// Decode `(scale, Some(bias))` for sub-block `sub` (`0..8`) from a 16-byte-aligned
/// `HierarchicalPacked` 6-bit `(scale, min)` header (`[scales(0..12), d(12), dmin(14)]`
/// when `scales_first == true`, or `[d(0), dmin(2), scales(4..16)]` when `scales_first == false`)
/// using a single 128-bit `ld.global.v4.u32` load instead of 6 scalar loads + branches.
fn decode_hierarchical_packed6_single_v4<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    hdr_off: B::U32,
    sub: B::U32,
    scales_first: bool,
    subtract_bias: bool,
) -> (B::F32, Option<B::F32>) {
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c6 = b.const_u32(6);
    let c12 = b.const_u32(12);
    let c31 = b.const_u32(31);
    let c32 = b.const_u32(32);
    let c63 = b.const_u32(63);
    let hdr = b.ld_global_v4_u32(
        crate::Window16B::verified(base, hdr_off, "quant_hdr_16b"),
        false,
    );
    let (super_w, sc0, sc1, sc2) = if scales_first {
        (hdr[3], hdr[0], hdr[1], hdr[2])
    } else {
        (hdr[0], hdr[1], hdr[2], hdr[3])
    };
    let [d, dmin] = b.unpack_f16x2_to_f32(super_w);
    let bit_pos = b.mul_u32(sub, c12);
    let w_idx = b.shr_u32(bit_pos, b.const_u32(5));
    let bit_in_w = b.and_u32(bit_pos, c31);
    let is_w0 = b.cmp_u32(SimtCmp::Eq, w_idx, zero_u);
    let is_w1 = b.cmp_u32(SimtCmp::Eq, w_idx, one_u);
    let lo_w = b.selp_u32(sc0, b.selp_u32(sc1, sc2, is_w1), is_w0);
    let hi_w = b.selp_u32(sc1, sc2, is_w0);
    let is_aligned = b.cmp_u32(SimtCmp::Eq, bit_in_w, zero_u);
    let lo_part = b.shr_u32(lo_w, bit_in_w);
    let hi_shift = b.sub_u32(c32, bit_in_w);
    let hi_part = b.selp_u32(zero_u, b.shl_u32(hi_w, hi_shift), is_aligned);
    let pair12 = b.or_u32(lo_part, hi_part);
    let sc_val = b.and_u32(pair12, c63);
    let mn_val = b.and_u32(b.shr_u32(pair12, c6), c63);
    let scale = b.mul_f32(d, u32_to_f32(b, sc_val));
    let raw_bias = b.mul_f32(dmin, u32_to_f32(b, mn_val));
    let bias = if subtract_bias {
        b.mul_f32(raw_bias, b.const_f32(-1.0))
    } else {
        raw_bias
    };
    (scale, Some(bias))
}

fn decode_super_f16_packed6_single_v4<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    hdr_off: B::U32,
    sub: B::U32,
    scales_first: bool,
) -> (B::F32, Option<B::F32>) {
    let c4 = b.const_u32(4);
    let c6 = b.const_u32(6);
    let c63 = b.const_u32(63);
    let hdr = b.ld_global_v4_u32(
        crate::Window16B::verified(base, hdr_off, "quant_hdr_16b"),
        false,
    );
    let (super_w, sc0, sc1, sc2) = if scales_first {
        (hdr[3], hdr[0], hdr[1], hdr[2])
    } else {
        (hdr[0], hdr[1], hdr[2], hdr[3])
    };
    let [d, dmin] = b.unpack_f16x2_to_f32(super_w);
    let idx_sh = b.shl_u32(b.and_u32(sub, b.const_u32(3)), b.const_u32(3));
    let b0 = b.and_u32(b.shr_u32(sc0, idx_sh), b.const_u32(0xFF));
    let b1 = b.and_u32(b.shr_u32(sc1, idx_sh), b.const_u32(0xFF));
    let b2 = b.and_u32(b.shr_u32(sc2, idx_sh), b.const_u32(0xFF));
    let s_lo = b.and_u32(b0, c63);
    let m_lo = b.and_u32(b1, c63);
    let s_hi = b.or_u32(
        b.and_u32(b2, b.const_u32(0x0F)),
        b.shl_u32(b.shr_u32(b0, c6), c4),
    );
    let m_hi = b.or_u32(b.shr_u32(b2, c4), b.shl_u32(b.shr_u32(b1, c6), c4));
    let is_lo4 = b.cmp_u32(SimtCmp::Lt, sub, c4);
    let sc_val = b.selp_u32(s_lo, s_hi, is_lo4);
    let mn_val = b.selp_u32(m_lo, m_hi, is_lo4);
    let scale = b.mul_f32(d, u32_to_f32(b, sc_val));
    let bias = b.mul_f32(b.mul_f32(dmin, u32_to_f32(b, mn_val)), b.const_f32(-1.0));
    (scale, Some(bias))
}

/// Decode `((s0, Some(b0)), (s1, Some(b1)))` for an adjacent sub-block pair
/// `(2 * pair_in_blk, 2 * pair_in_blk + 1)` (`pair_in_blk` in `0..4`) from a
/// 16-byte-aligned `SuperF16Packed6ScaleMin` header (`Rows16` `[d, dmin, scales]`
/// or `Mma16 TileFactors` `[scales, d, dmin]`) using a single 128-bit `ld.global.v4.u32`.
fn decode_super_f16_packed6_pair_v4<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    hdr_off: B::U32,
    pair_in_blk: B::U32,
    scales_first: bool,
) -> ((B::F32, Option<B::F32>), (B::F32, Option<B::F32>)) {
    let hdr = b.ld_global_v4_u32(
        crate::Window16B::verified(base, hdr_off, "quant_hdr_16b"),
        false,
    );
    decode_super_f16_packed6_pair_words(b, hdr, pair_in_blk, scales_first)
}

fn decode_super_f16_packed6_pair_words<B: SimtBuilder>(
    b: &B,
    hdr: [B::U32; 4],
    pair_in_blk: B::U32,
    scales_first: bool,
) -> ((B::F32, Option<B::F32>), (B::F32, Option<B::F32>)) {
    let one_u = b.const_u32(1);
    let c4 = b.const_u32(4);
    let c6 = b.const_u32(6);
    let c8 = b.const_u32(8);
    let c63 = b.const_u32(63);
    let cff = b.const_u32(0xFF);
    let c0f = b.const_u32(0x0F);

    let (super_w, sc0, sc1, sc2) = if scales_first {
        (hdr[3], hdr[0], hdr[1], hdr[2])
    } else {
        (hdr[0], hdr[1], hdr[2], hdr[3])
    };
    let [d, dmin] = b.unpack_f16x2_to_f32(super_w);
    let neg_dmin = b.mul_f32(dmin, b.const_f32(-1.0));
    let pair_sh = b.shl_u32(b.and_u32(pair_in_blk, one_u), c4);
    let u0 = b.shr_u32(sc0, pair_sh);
    let u1 = b.shr_u32(sc1, pair_sh);
    let u2 = b.shr_u32(sc2, pair_sh);
    let is_lo4 = b.cmp_u32(SimtCmp::Lt, pair_in_blk, b.const_u32(2));

    let decode_byte_pair = |b0: B::U32, b1: B::U32, b2: B::U32| {
        let s_lo = b.and_u32(b0, c63);
        let m_lo = b.and_u32(b1, c63);
        let s_hi = b.or_u32(b.and_u32(b2, c0f), b.shl_u32(b.shr_u32(b0, c6), c4));
        let m_hi = b.or_u32(b.shr_u32(b2, c4), b.shl_u32(b.shr_u32(b1, c6), c4));
        let sc = b.selp_u32(s_lo, s_hi, is_lo4);
        let mn = b.selp_u32(m_lo, m_hi, is_lo4);
        (
            b.mul_f32(d, u32_to_f32(b, sc)),
            Some(b.mul_f32(neg_dmin, u32_to_f32(b, mn))),
        )
    };
    let sb0 = decode_byte_pair(
        b.and_u32(u0, cff),
        b.and_u32(u1, cff),
        b.and_u32(u2, cff),
    );
    let sb1 = decode_byte_pair(
        b.and_u32(b.shr_u32(u0, c8), cff),
        b.and_u32(b.shr_u32(u1, c8), cff),
        b.and_u32(b.shr_u32(u2, c8), cff),
    );
    (sb0, sb1)
}

/// Decode `((s0, Some(b0)), (s1, Some(b1)))` for an adjacent sub-block pair
/// `(2 * pair_in_blk, 2 * pair_in_blk + 1)` from a 16-byte-aligned
/// `HierarchicalPacked` (6-bit, 2-field) header using a single `ld.global.v4.u32`.
fn decode_hierarchical_packed6_pair_v4<B: SimtBuilder>(
    b: &B,
    base: B::U64,
    hdr_off: B::U32,
    pair_in_blk: B::U32,
    scales_first: bool,
    subtract_bias: bool,
) -> ((B::F32, Option<B::F32>), (B::F32, Option<B::F32>)) {
    let hdr = b.ld_global_v4_u32(
        crate::Window16B::verified(base, hdr_off, "quant_hdr_16b"),
        false,
    );
    decode_hierarchical_packed6_pair_words(b, hdr, pair_in_blk, scales_first, subtract_bias)
}

fn decode_hierarchical_packed6_pair_words<B: SimtBuilder>(
    b: &B,
    hdr: [B::U32; 4],
    pair_in_blk: B::U32,
    scales_first: bool,
    subtract_bias: bool,
) -> ((B::F32, Option<B::F32>), (B::F32, Option<B::F32>)) {
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c6 = b.const_u32(6);
    let c12 = b.const_u32(12);
    let c18 = b.const_u32(18);
    let c24 = b.const_u32(24);
    let c31 = b.const_u32(31);
    let c32 = b.const_u32(32);
    let c63 = b.const_u32(63);
    let magic_u = b.const_u32(SWAR_F32_MAGIC_U32);
    let magic_neg_f = b.const_f32(-SWAR_F32_MAGIC_F32);
    let (super_w, sc0, sc1, sc2) = if scales_first {
        (hdr[3], hdr[0], hdr[1], hdr[2])
    } else {
        (hdr[0], hdr[1], hdr[2], hdr[3])
    };
    let [d, dmin] = b.unpack_f16x2_to_f32(super_w);
    let dmin_signed = if subtract_bias {
        b.mul_f32(dmin, b.const_f32(-1.0))
    } else {
        dmin
    };
    // Extract all 24 bits for `(sc_sub0, mn_sub0, sc_sub1, mn_sub1)` in one shot:
    // `pair_in_blk in 0..4` -> `bit_pos in {0, 24, 48, 72}` across `(sc0, sc1, sc2)`.
    let bit_pos = b.mul_u32(pair_in_blk, c24);
    let w_idx = b.shr_u32(bit_pos, b.const_u32(5));
    let bit_in_w = b.and_u32(bit_pos, c31);
    let is_w0 = b.cmp_u32(SimtCmp::Eq, w_idx, zero_u);
    let is_w1 = b.cmp_u32(SimtCmp::Eq, w_idx, one_u);
    let lo_w = b.selp_u32(sc0, b.selp_u32(sc1, sc2, is_w1), is_w0);
    let hi_w = b.selp_u32(sc1, sc2, is_w0);
    let is_aligned = b.cmp_u32(SimtCmp::Eq, bit_in_w, zero_u);
    let lo_part = b.shr_u32(lo_w, bit_in_w);
    let hi_shift = b.sub_u32(c32, bit_in_w);
    let hi_part = b.selp_u32(zero_u, b.shl_u32(hi_w, hi_shift), is_aligned);
    let quad24 = b.or_u32(lo_part, hi_part);
    let u6_to_f32 = |v: B::U32| {
        let bits = b.lop3_u32(v, c63, magic_u, 0xEA);
        b.add_f32(b.bitcast_u32_to_f32(bits), magic_neg_f)
    };
    let s0 = b.mul_f32(d, u6_to_f32(quad24));
    let b0 = b.mul_f32(dmin_signed, u6_to_f32(b.shr_u32(quad24, c6)));
    let s1 = b.mul_f32(d, u6_to_f32(b.shr_u32(quad24, c12)));
    let b1 = b.mul_f32(dmin_signed, u6_to_f32(b.shr_u32(quad24, c18)));
    ((s0, Some(b0)), (s1, Some(b1)))
}

/// Extract integer-as-F32 `((sc0, mn0), (sc1, mn1))` for compile-time `pair_in_blk in 0..4`
/// from already-loaded `SuperF16Packed6` `(sc0, sc1, sc2)` words, with zero branches/selps
/// and before multiplying by superblock `(d, -dmin)` so `d`/`-dmin` can be factored out.
fn decode_super_f16_packed6_pair_const_raw<B: SimtBuilder>(
    b: &B,
    sc0: B::U32,
    sc1: B::U32,
    sc2: B::U32,
    pair_in_blk: u32,
) -> ((B::F32, B::F32), (B::F32, B::F32)) {
    let c4 = b.const_u32(4);
    let c6 = b.const_u32(6);
    let c8 = b.const_u32(8);
    let c16 = b.const_u32(16);
    let c24 = b.const_u32(24);
    let c0f = b.const_u32(0x0F);
    let c63 = b.const_u32(63);
    let cff = b.const_u32(0xFF);
    let magic_u = b.const_u32(SWAR_F32_MAGIC_U32);
    let magic_neg_f = b.const_f32(-SWAR_F32_MAGIC_F32);
    let u6_to_f32 = |v: B::U32| {
        let bits = b.lop3_u32(v, c63, magic_u, 0xEA);
        b.add_f32(b.bitcast_u32_to_f32(bits), magic_neg_f)
    };
    match pair_in_blk {
        0 => (
            (u6_to_f32(sc0), u6_to_f32(sc1)),
            (
                u6_to_f32(b.shr_u32(sc0, c8)),
                u6_to_f32(b.shr_u32(sc1, c8)),
            ),
        ),
        1 => (
            (
                u6_to_f32(b.shr_u32(sc0, c16)),
                u6_to_f32(b.shr_u32(sc1, c16)),
            ),
            (
                u6_to_f32(b.shr_u32(sc0, c24)),
                u6_to_f32(b.shr_u32(sc1, c24)),
            ),
        ),
        2 | 3 => {
            let (u0, u1, u2) = if pair_in_blk == 2 {
                (sc0, sc1, sc2)
            } else {
                (b.shr_u32(sc0, c16), b.shr_u32(sc1, c16), b.shr_u32(sc2, c16))
            };
            let decode_hi = |b0: B::U32, b1: B::U32, b2: B::U32| {
                let s_hi = b.or_u32(b.and_u32(b2, c0f), b.shl_u32(b.shr_u32(b0, c6), c4));
                let m_hi = b.or_u32(b.shr_u32(b2, c4), b.shl_u32(b.shr_u32(b1, c6), c4));
                (u6_to_f32(s_hi), u6_to_f32(m_hi))
            };
            let p0 = decode_hi(b.and_u32(u0, cff), b.and_u32(u1, cff), b.and_u32(u2, cff));
            let p1 = decode_hi(
                b.and_u32(b.shr_u32(u0, c8), cff),
                b.and_u32(b.shr_u32(u1, c8), cff),
                b.and_u32(b.shr_u32(u2, c8), cff),
            );
            (p0, p1)
        }
        _ => unreachable!("pair_in_blk must be in 0..4"),
    }
}

/// Extract integer-as-F32 `((sc0, mn0), (sc1, mn1))` for compile-time `pair_in_blk in 0..4`
/// from already-loaded `HierarchicalPacked6` `(sc0, sc1, sc2)` words, with zero branches/selps
/// and before multiplying by superblock `(d, dmin_signed)`.
fn decode_hierarchical_packed6_pair_const_raw<B: SimtBuilder>(
    b: &B,
    sc0: B::U32,
    sc1: B::U32,
    sc2: B::U32,
    pair_in_blk: u32,
) -> ((B::F32, B::F32), (B::F32, B::F32)) {
    let c6 = b.const_u32(6);
    let c8 = b.const_u32(8);
    let c12 = b.const_u32(12);
    let c16 = b.const_u32(16);
    let c18 = b.const_u32(18);
    let c24 = b.const_u32(24);
    let c63 = b.const_u32(63);
    let magic_u = b.const_u32(SWAR_F32_MAGIC_U32);
    let magic_neg_f = b.const_f32(-SWAR_F32_MAGIC_F32);
    let quad24 = match pair_in_blk {
        0 => sc0,
        1 => b.or_u32(b.shr_u32(sc0, c24), b.shl_u32(sc1, c8)),
        2 => b.or_u32(b.shr_u32(sc1, c16), b.shl_u32(sc2, c16)),
        3 => b.shr_u32(sc2, c8),
        _ => unreachable!("pair_in_blk must be in 0..4"),
    };
    let u6_to_f32 = |v: B::U32| {
        let bits = b.lop3_u32(v, c63, magic_u, 0xEA);
        b.add_f32(b.bitcast_u32_to_f32(bits), magic_neg_f)
    };
    (
        (u6_to_f32(quad24), u6_to_f32(b.shr_u32(quad24, c6))),
        (
            u6_to_f32(b.shr_u32(quad24, c12)),
            u6_to_f32(b.shr_u32(quad24, c18)),
        ),
    )
}

/// Load raw `(d_u16, sc_word_u32)` for 4 consecutive signed `i8` sub-scales plus
/// their shared F16 super-scale `d` using the widest alignment-safe load
/// (`1x u32`, `2x u16`, or `4x u8`).
fn load_super_f16_signed_i8_quad_raw<B: SimtBuilder>(
    b: &B,
    d_base: B::U64,
    d_off: B::U32,
    sc_base: B::U64,
    sc_off: B::U32,
    sc_align: u32,
) -> (B::U16, B::U32) {
    let d_u16 = b.ld_global_u16(d_base, d_off);
    let sc_word = if sc_align >= 4 {
        b.ld_global_u32(sc_base, sc_off, false)
    } else if sc_align >= 2 {
        let lo16 = b.ld_global_u16_zext(sc_base, sc_off);
        let hi16 = b.ld_global_u16_zext(sc_base, b.add_u32(sc_off, b.const_u32(2)));
        b.or_u32(lo16, b.shl_u32(hi16, b.const_u32(16)))
    } else {
        let b0 = b.ld_global_u8(sc_base, sc_off);
        let b1 = b.ld_global_u8(sc_base, b.add_u32(sc_off, b.const_u32(1)));
        let b2 = b.ld_global_u8(sc_base, b.add_u32(sc_off, b.const_u32(2)));
        let b3 = b.ld_global_u8(sc_base, b.add_u32(sc_off, b.const_u32(3)));
        b.or_u32(
            b.or_u32(b0, b.shl_u32(b1, b.const_u32(8))),
            b.or_u32(
                b.shl_u32(b2, b.const_u32(16)),
                b.shl_u32(b3, b.const_u32(24)),
            ),
        )
    };
    (d_u16, sc_word)
}

/// Decode preloaded `(d_u16, sc_word_u32)` into `(d_f32, [sc0..sc3])` via branchless
/// SWAR `i8 -> f32` conversion.
fn decode_super_f16_signed_i8_quad_raw<B: SimtBuilder>(
    b: &B,
    d_u16: B::U16,
    sc_word: B::U32,
) -> (B::F32, [B::F32; 4]) {
    let d = b.cvt_f16_to_f32(d_u16);
    let biased = b.xor_u32(sc_word, b.const_u32(0x8080_8080));
    let magic_u = b.const_u32(SWAR_F32_MAGIC_U32);
    let ff = b.const_u32(0xFF);
    let sub_c = b.const_f32(-(SWAR_F32_MAGIC_F32 + 128.0));
    let mut scs = [d; 4];
    for i in 0..4usize {
        let shifted = if i == 0 {
            biased
        } else {
            b.shr_u32(biased, b.const_u32((i * 8) as u32))
        };
        let bits = b.lop3_u32(shifted, ff, magic_u, 0xEA);
        scs[i] = b.add_f32(b.bitcast_u32_to_f32(bits), sub_c);
    }
    (d, scs)
}

/// Loop-invariant 64-bit plane addressing hoisted outside the K loop for
/// `Layout::Rows16` and `Layout::Rows32`.
enum PackedRowsPlaneAddressing<B: SimtBuilder> {
    /// Static K `Layout::Rows16` whose row fits in `u32`: 1 hoisted base per
    /// row + constant `u32` plane offsets.
    SharedRowBase {
        row_bases: Vec<B::U64>,
        plane_offs: Vec<u32>,
    },
    /// Per-plane hoisted base `plane_bases[r][plane_idx]` (`Layout::Rows16`
    /// dynamic K, and `Layout::Rows32` static/dynamic K). When `fits_u32` is
    /// true, within-plane K-offsets fit in `u32` with zero 64-bit arithmetic
    /// inside the K loop.
    PerPlaneBase {
        plane_bases: Vec<HashMap<usize, B::U64>>,
        fits_u32: bool,
    },
}

impl<B: SimtBuilder> PackedRowsPlaneAddressing<B> {
    fn plane_addr(&self, b: &B, r: usize, plane_idx: usize, elem_off: B::U32) -> (B::U64, B::U32) {
        match self {
            Self::SharedRowBase {
                row_bases,
                plane_offs,
            } => {
                let p_off = plane_offs[plane_idx];
                let off = if p_off == 0 {
                    elem_off
                } else {
                    b.add_u32(b.const_u32(p_off), elem_off)
                };
                (row_bases[r], off)
            }
            Self::PerPlaneBase { plane_bases, .. } => (plane_bases[r][&plane_idx], elem_off),
        }
    }

    fn group_plane_addr(
        &self,
        b: &B,
        r: usize,
        plane_idx: usize,
        blk: B::U32,
        bpg: u32,
        in_share: u32,
    ) -> Option<(B::U64, B::U32)> {
        match self {
            Self::SharedRowBase {
                row_bases,
                plane_offs,
            } => {
                let blk_off = if bpg.is_power_of_two() {
                    b.shl_u32(blk, b.const_u32(bpg.trailing_zeros()))
                } else {
                    b.mul_u32(blk, b.const_u32(bpg))
                };
                let rel = plane_offs[plane_idx] + in_share;
                let off = if rel == 0 {
                    blk_off
                } else {
                    b.add_u32(b.const_u32(rel), blk_off)
                };
                Some((row_bases[r], off))
            }
            Self::PerPlaneBase {
                plane_bases,
                fits_u32,
            } => {
                let &base = plane_bases[r].get(&plane_idx)?;
                if *fits_u32 {
                    let blk_off = if bpg.is_power_of_two() {
                        b.shl_u32(blk, b.const_u32(bpg.trailing_zeros()))
                    } else {
                        b.mul_u32(blk, b.const_u32(bpg))
                    };
                    let off = if in_share == 0 {
                        blk_off
                    } else {
                        b.add_u32(blk_off, b.const_u32(in_share))
                    };
                    Some((base, off))
                } else {
                    let blk_base =
                        b.add_base_u64(base, b.mul_wide_u32(blk, b.const_u32(bpg)));
                    Some((blk_base, b.const_u32(in_share)))
                }
            }
        }
    }

    /// Exact hoisted code-plane address for `Layout::Rows32`, matching
    /// `seismic_operand::address::code_element_byte_and_bit_shift` bit-for-bit:
    /// `base = tile_base + plane_off * 32 + r * ((32 * bits) / 8)`,
    /// `delta(col_k) = (col_k / 32) * (128 * bits) + ((col_k % 32) * bits) / 8`.
    #[allow(clippy::too_many_arguments)]
    fn rows32_code_plane_addr(
        &self,
        b: &B,
        r: usize,
        cp_idx: usize,
        bits: u32,
        sub_global: B::U32,
        chunk_idx: Option<B::U32>,
        group_elems: u32,
    ) -> Option<(B::U64, B::U32)> {
        let Self::PerPlaneBase {
            plane_bases,
            fits_u32,
        } = self
        else {
            return None;
        };
        let &base = plane_bases[r].get(&cp_idx)?;
        // `(32 * bits / 8) * 32 = 128 * bits`; power of two for `bits in {1, 2, 4, 8}`.
        let tile_chunk_stride = 128u32 * bits;
        let (chunk_global, in_chunk_bytes): (B::U32, Option<B::U32>) = if group_elems == 32 {
            (sub_global, None)
        } else if group_elems > 32 {
            // `chunk_elems == 32`, `num_chunks = group_elems / 32` (power of two).
            let num_chunks = group_elems / 32;
            let base_chunk = b.shl_u32(sub_global, b.const_u32(num_chunks.trailing_zeros()));
            let cg = match chunk_idx {
                Some(c_idx) => b.add_u32(base_chunk, c_idx),
                None => base_chunk,
            };
            (cg, None)
        } else {
            // `group_elems < 32` (power of two, `(group_elems * bits) % 32 == 0`).
            let subs_per_32 = 32 / group_elems;
            let group_bytes = (group_elems * bits) / 8;
            let cg = b.shr_u32(sub_global, b.const_u32(subs_per_32.trailing_zeros()));
            let in_sub = b.and_u32(sub_global, b.const_u32(subs_per_32 - 1));
            let ic_bytes = b.shl_u32(in_sub, b.const_u32(group_bytes.trailing_zeros()));
            (cg, Some(ic_bytes))
        };
        if *fits_u32 {
            let chunk_off = b.shl_u32(
                chunk_global,
                b.const_u32(tile_chunk_stride.trailing_zeros()),
            );
            let off = match in_chunk_bytes {
                Some(ic) => b.add_u32(chunk_off, ic),
                None => chunk_off,
            };
            Some((base, off))
        } else {
            let chunk_base = b.add_base_u64(
                base,
                b.mul_wide_u32(chunk_global, b.const_u32(tile_chunk_stride)),
            );
            Some((chunk_base, in_chunk_bytes.unwrap_or_else(|| b.const_u32(0))))
        }
    }
}

/// Unpack two packed 16-bit activation words `(w_lo = [x0, x1], w_hi = [x2, x3])`
/// into two `F16x2` pairs `([x0, x2], [x1, x3])` for `DType::F16` (pure bit
/// permute) or `DType::BF16` (exact BF16->F32 + `pack_f32x2_to_f16x2_u32`).
fn unpack_pair_words_to_f16x2<B: SimtBuilder>(
    b: &B,
    w_lo: B::U32,
    w_hi: B::U32,
    x_dtype: DType,
    c_lo16: B::U32,
    c_hi16: B::U32,
    c16: B::U32,
) -> Result<[B::F16x2; 2], String> {
    match x_dtype {
        DType::F16 => {
            let ev = b.bitcast_u32_to_f16x2(b.or_u32(
                b.and_u32(w_lo, c_lo16),
                b.shl_u32(w_hi, c16),
            ));
            let od = b.bitcast_u32_to_f16x2(b.or_u32(
                b.shr_u32(w_lo, c16),
                b.and_u32(w_hi, c_hi16),
            ));
            Ok([ev, od])
        }
        DType::BF16 => {
            let f_lo0 = b.bitcast_u32_to_f32(b.shl_u32(w_lo, c16));
            let f_hi0 = b.bitcast_u32_to_f32(b.shl_u32(w_hi, c16));
            let f_lo1 = b.bitcast_u32_to_f32(b.and_u32(w_lo, c_hi16));
            let f_hi1 = b.bitcast_u32_to_f32(b.and_u32(w_hi, c_hi16));
            let ev = b.bitcast_u32_to_f16x2(b.pack_f32x2_to_f16x2_u32(f_lo0, f_hi0)?);
            let od = b.bitcast_u32_to_f16x2(b.pack_f32x2_to_f16x2_u32(f_lo1, f_hi1)?);
            Ok([ev, od])
        }
        other => Err(format!(
            "unpack_pair_words_to_f16x2 expects F16 or BF16 activations, got {other:?}"
        )),
    }
}

/// Resolve contraction K extent as `(runtime_u32, optional_compile_time_const)`.
/// - 64-bit `u64` row/tile/activation byte offsets via [`BoundPhysicalView`]
///   (safe for 4 GiB+ tensors).
/// - 128-bit (`v4.u32`) and 32-bit (`u32`) alignment-safe streaming weight loads
///   (`L2::evict_first` / `Nontemporal`), 128-bit activation loads, branchless
///   SWAR unpack (`lop3_u32` + `0x4B00_0000` magic / XOR-bias / IEEE E2M1),
///   sub-block pair coalescing, and multi-row-per-warp cooperative K-reduction
///   with zero-SMEM butterfly shuffle when the grid is tiled across `N`.
#[allow(clippy::too_many_arguments)]
/// Addresses the first partition of an output element in the selected
/// intermediate. The two launches use exactly the same widened address
/// calculation. The group is a logical output coordinate and is independent
/// of any indirect or broadcast weight index.
struct SplitKPartials<B: SimtBuilder> {
    base: B::U64,
    row_bytes: SimtVal64<B>,
    column_bytes: SimtVal64<B>,
}

impl<B: SimtBuilder> SplitKPartials<B> {
    fn resolve(
        b: &B,
        node: &ScheduledNode,
        n_lim: Option<B::U32>,
        spec: &seismic_schedule::SplitReduceSpec,
        env: &LowerEnv<'_, B>,
    ) -> Result<Self, String> {
        let mut base = env.buf_base(b, spec.partial_tensor)?;
        let bytes = match &spec.partitions {
            SymExpr::Const(c) => SimtVal64::Const((*c as u64) * 4),
            expr => {
                let parts = eval_sym_expr_u32(b, expr, env)?;
                SimtVal64::U64(b.mul_wide_u32(parts, b.const_u32(4)))
            }
        };
        let column_bytes = mul_simt64(b, bytes, SimtVal64::Const(u64::from(spec.state_len)))?;
        let (segment, slot) = {
            let state = env.state.borrow();
            let mapping = state
                .multi_row_warp_mapping
                .as_ref()
                .ok_or("split contraction needs the selected multi-row mapping")?;
            let segment = env
                .segmented_contract_cta_base()
                .map(|start| (start, mapping.tile_n, mapping.logical_m.clone()));
            (segment, state.segmented_contract_cursor as u64)
        };
        let mut column_extent = n_lim.map(SimtVal64::U32);
        if let Some((start, tile_n, logical_m)) = segment {
            let offset = mul_simt64(b, SimtVal64::U32(start), SimtVal64::Const(u64::from(tile_n)))?;
            base = b.add_base_u64(base, mul_simt64(b, offset, column_bytes)?.into_u64(b));
            let width =
                SymExpr::FloorDiv(Box::new(spec.outer_extent.clone()), Box::new(logical_m)).simplify();
            column_extent = Some(SimtVal64::U64(eval_sym_expr_u64(b, &width, env)?));
        }
        if spec.state_len > 1 {
            base = b.add_base_u64(base, mul_simt64(b, bytes, SimtVal64::Const(slot))?.into_u64(b));
        }
        let group_bytes = mul_simt64(
            b,
            column_extent.ok_or("missing split-K column extent")?,
            column_bytes,
        )?;
        let row_bytes = if let Some(batch) = node.contraction_map().and_then(|m| m.batched_rank3.as_ref()) {
            let group = env
                .get_axis(batch.batch_axis)
                .ok_or("unbound split-K group coordinate")?;
            let extent = env
                .ctx
                .abi
                .tensor_extents
                .get(&spec.partial_tensor)
                .and_then(|shape| shape.get(1))
                .ok_or("missing split-K group extent")?;
            let groups = eval_sym_expr_u64(b, extent, env)?;
            let offset = mul_simt64(b, SimtVal64::U32(group), group_bytes)?;
            base = b.add_base_u64(base, offset.into_u64(b));
            mul_simt64(b, SimtVal64::U64(groups), group_bytes)?
        } else {
            group_bytes
        };
        Ok(Self {
            base,
            row_bytes,
            column_bytes,
        })
    }

    fn address(&self, b: &B, row: B::U32, col: B::U32) -> Result<B::U64, String> {
        let row = mul_simt64(b, SimtVal64::U32(row), self.row_bytes)?;
        let col = mul_simt64(b, SimtVal64::U32(col), self.column_bytes)?;
        Ok(b.add_base_u64(self.base, add_simt64(b, row, col)?.into_u64(b)))
    }
}

/// The selected contraction names its output axes and actual ordered body.
/// Only the final accumulator reaches this point. Nested control flow stays
/// inside the body instead of being recovered from the shape of a store.
pub(super) fn emit_contract_output_body<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    body: &seismic_loop_ir::compute::to_loop_ir::ContractOutputBody,
    row: B::U32,
    column: B::U32,
    sum: B::F32,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let previous = (env.get_axis(body.row_axis), env.get_axis(body.col_axis));
    env.mark_parallel_axis(body.row_axis);
    env.mark_parallel_axis(body.col_axis);
    env.insert_axis(body.row_axis, row);
    env.insert_axis(body.col_axis, column);
    let result = env.with_isolated_scope(|| {
        for edge in &node.outputs {
            env.insert_val(edge.val, TypedVal::F32(sum));
        }
        for id in &body.stmts {
            let stmt = env
                .ctx
                .index
                .source_stmts()
                .get(id)
                .ok_or_else(|| format!("missing output statement {id:?} of selected contraction"))?;
            lower_stmt(b, stmt, env)?;
        }
        Ok(())
    });
    env.restore_axis(body.row_axis, previous.0);
    env.restore_axis(body.col_axis, previous.1);
    result
}

pub(super) fn emit_absorbed_contract_epilogue_scalar<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    sum: B::F32,
    env: &LowerEnv<'_, B>,
) -> Result<bool, String> {
    let Some(body) = node.contraction_map().and_then(|m| m.output_body.as_ref()) else {
        return Ok(false);
    };
    for edge in &node.outputs {
        if let Some(TypedVal::F32(dst)) = env.cross_stage_cell(edge.val) {
            b.assign_f32(dst, sum);
        }
    }
    let row = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
    let col = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    emit_contract_output_body(b, node, body, row, col, sum, env)?;
    Ok(true)
}

/// Shared Decode Split-K Stage 2 (`Merge`) helper for both quantized and dense
/// `MultiRowWarpMapping` contractions: sums all `partitions` F32 partials written
/// by Stage 1 (`Partial`) and publishes/executes any absorbed or fused epilogue
/// AFTER the complete K merge.
///
/// When all lanes of a subgroup share the same `(m_row, col_r)` output coordinates
/// (`lane_guard.is_some()` with a multi-lane `Contiguous`/`PairedHalfTile` warp),
/// all lanes cooperatively stride `p = lane_id, lane_id + sg, ...` with coalesced
/// contiguous `ld_global_f32` loads and combine via zero-SMEM `reduce_xor`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_split_k_merge_outputs<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    col_indices: &[B::U32],
    m_rows: &[B::U32],
    m_lim: Option<B::U32>,
    n_lim: Option<B::U32>,
    out_dest: &super::contract::ContractOutputDest<B>,
    lane_guard: Option<B::Pred>,
    split_spec: &seismic_schedule::SplitReduceSpec,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let partials = SplitKPartials::resolve(b, node, n_lim, split_spec, env)?;
    let parts = eval_sym_expr_u32(b, &split_spec.partitions, env)?;
    let warp_parallel_sg = lane_guard.and_then(|_| {
        env.state
            .borrow()
            .multi_row_warp_mapping
            .as_ref()
            .filter(|m| {
                !m.row_layout.is_lane_per_row()
                    && m.subgroup_size > 1
                    && m.subgroup_size.is_power_of_two()
            })
            .map(|m| m.subgroup_size)
    });
    let num_cols = col_indices.len();
    let mut row_sums = Vec::with_capacity(m_rows.len() * num_cols);
    if let Some(sg_width) = warp_parallel_sg {
        let sg = SubgroupGeom::new(sg_width);
        let lane_id = sg.lane_id(b, b.tid_x());
        let sg_u = b.const_u32(sg_width);
        for &m_row in m_rows {
            let m_in = m_lim.map(|m_u| b.cmp_u32(SimtCmp::Lt, m_row, m_u));
            for &col_r in col_indices {
                let sum_var = b.alloc_f32(b.const_f32(0.0));
                let in_n = n_lim.map(|n_u| b.cmp_u32(SimtCmp::Lt, col_r, n_u));
                // `m_in` and `in_n` are subgroup-uniform, so all lanes participate
                // in the coalesced load loop and `reduce_xor` shuffle.
                let bounds_pred = match (m_in, in_n) {
                    (Some(c), Some(d)) => Some(b.and_pred(c, d)),
                    (Some(c), None) | (None, Some(c)) => Some(c),
                    (None, None) => None,
                };
                let emit_loads = |b: &B| -> Result<(), String> {
                    let ptr = partials.address(b, m_row, col_r)?;
                    b.for_loop_u32(lane_id, parts, sg_u, None, |b, p| {
                        let offset = b.mul_wide_u32(p, b.const_u32(4));
                        let partial = b.ld_global_f32(b.add_base_u64(ptr, offset), b.const_u32(0));
                        b.assign_f32(sum_var, b.add_f32(sum_var, partial));
                        Ok(())
                    })?;
                    Ok(())
                };
                if let Some(pred) = bounds_pred {
                    b.if_else(pred, emit_loads, |_| Ok(()))?;
                } else {
                    emit_loads(b)?;
                }
                // Run the XOR butterfly unconditionally across all hardware subgroup
                // lanes so sub-warp `sg_width < hw_sg` is never under a divergent
                // predicate; lanes inside one `sg_width` share `(m_row, col_r)`.
                let total = sg.reduce_xor(b, sum_var, sg_width);
                b.assign_f32(sum_var, total);
                row_sums.push(sum_var);
            }
        }
    } else {
        for &m_row in m_rows {
            let m_in = m_lim.map(|m_u| b.cmp_u32(SimtCmp::Lt, m_row, m_u));
            for &col_r in col_indices {
                let sum_var = b.alloc_f32(b.const_f32(0.0));
                let in_n = n_lim.map(|n_u| b.cmp_u32(SimtCmp::Lt, col_r, n_u));
                let load_pred = match (lane_guard, m_in, in_n) {
                    (Some(a), Some(c), Some(d)) => {
                        let ac = b.and_pred(a, c);
                        Some(b.and_pred(ac, d))
                    }
                    (Some(a), Some(c), None)
                    | (Some(a), None, Some(c))
                    | (None, Some(a), Some(c)) => Some(b.and_pred(a, c)),
                    (Some(a), None, None) | (None, Some(a), None) | (None, None, Some(a)) => {
                        Some(a)
                    }
                    (None, None, None) => None,
                };
                let emit_sum = |b: &B| -> Result<(), String> {
                    let ptr = partials.address(b, m_row, col_r)?;
                    b.for_loop_u32(b.const_u32(0), parts, b.const_u32(1), None, |b, p| {
                        let offset = b.mul_wide_u32(p, b.const_u32(4));
                        let partial = b.ld_global_f32(b.add_base_u64(ptr, offset), b.const_u32(0));
                        b.assign_f32(sum_var, b.add_f32(sum_var, partial));
                        Ok(())
                    })
                };
                if let Some(pred) = load_pred {
                    b.if_else(pred, emit_sum, |_| Ok(()))?;
                } else {
                    emit_sum(b)?;
                }
                row_sums.push(sum_var);
            }
        }
    }
    emit_multi_row_warp_outputs(
        b,
        node,
        row_sums,
        col_indices,
        m_rows,
        m_lim,
        n_lim,
        out_dest,
        lane_guard,
        env,
    )
}

/// Single-owner output emission (Split-K `Partial`, absorbed pointwise/rank-3
/// epilogue, or direct global store + register publication) shared by all
/// `MultiRowWarpMapping` contraction paths (both standard and warp-per-tile `Mma16`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_multi_row_warp_outputs<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    row_sums: Vec<B::F32>,
    col_indices: &[B::U32],
    m_rows: &[B::U32],
    m_lim: Option<B::U32>,
    n_lim: Option<B::U32>,
    out_dest: &super::contract::ContractOutputDest<B>,
    lane_guard: Option<B::Pred>,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    // No publication, conversion or user epilogue on the partitioned launch.
    if let Some(split_spec) = env.split_reduce() {
        if split_spec.role == seismic_schedule::SplitReduceRole::Partial {
            let partials = SplitKPartials::resolve(b, node, n_lim, &split_spec, env)?;
            let partition = match split_spec.outer_axis {
                Some(axis) => env.get_axis(axis).ok_or("unbound split-K partition")?,
                None => b.ctaid_z(),
            };
            let offset = b.mul_wide_u32(partition, b.const_u32(4));
            let num_cols = col_indices.len();
            for (mi, &m_row) in m_rows.iter().enumerate() {
                let m_pred = match (lane_guard, m_lim) {
                    (Some(lg), Some(m_u)) => Some(b.and_pred(lg, b.cmp_u32(SimtCmp::Lt, m_row, m_u))),
                    (Some(lg), None) => Some(lg),
                    (None, Some(m_u)) => Some(b.cmp_u32(SimtCmp::Lt, m_row, m_u)),
                    (None, None) => None,
                };
                for (r, &col_r) in col_indices.iter().enumerate() {
                    let sum = row_sums[mi * num_cols + r];
                    let store_pred = match (m_pred, n_lim) {
                        (Some(mp), Some(n_u)) => Some(b.and_pred(mp, b.cmp_u32(SimtCmp::Lt, col_r, n_u))),
                        (Some(mp), None) => Some(mp),
                        (None, Some(n_u)) => Some(b.cmp_u32(SimtCmp::Lt, col_r, n_u)),
                        (None, None) => None,
                    };
                    let emit_partial = |b: &B| -> Result<(), String> {
                        let ptr = partials.address(b, m_row, col_r)?;
                        b.st_global_f32(b.add_base_u64(ptr, offset), b.const_u32(0), sum);
                        Ok(())
                    };
                    if let Some(pred) = store_pred {
                        b.if_else(pred, emit_partial, |_| Ok(()))?;
                    } else {
                        emit_partial(b)?;
                    }
                }
            }
            return Ok(());
        }
    }

    env.ensure_node_output_cells(b, node)?;
    let num_cols = col_indices.len();
    let output_body = node.contraction_map().and_then(|m| m.output_body.as_ref());
    let coupled_multi_row_vals = output_body
        .is_some()
        .then(|| env.multi_row_vals_snapshot());
    let coupled_multi_row_tensors = output_body
        .is_some()
        .then(|| env.multi_row_tensors_snapshot());
    for (mi, &m_row) in m_rows.iter().enumerate() {
        let m_pred = match (lane_guard, m_lim) {
            (Some(lg), Some(m_u)) => Some(b.and_pred(lg, b.cmp_u32(SimtCmp::Lt, m_row, m_u))),
            (Some(lg), None) => Some(lg),
            (None, Some(m_u)) => Some(b.cmp_u32(SimtCmp::Lt, m_row, m_u)),
            (None, None) => None,
        };
        let row_base64 = out_dest.row_base_elem_u64(b, m_row);
        for (r, &col_r) in col_indices.iter().enumerate() {
            let flat_idx = mi * num_cols + r;
            let sum = row_sums[flat_idx];
            let store_pred = match (m_pred, n_lim) {
                (Some(mp), Some(n_u)) => Some(b.and_pred(mp, b.cmp_u32(SimtCmp::Lt, col_r, n_u))),
                (Some(mp), None) => Some(mp),
                (None, Some(n_u)) => Some(b.cmp_u32(SimtCmp::Lt, col_r, n_u)),
                (None, None) => None,
            };
            let emit = |b: &B| {
                if let Some(body) = output_body {
                    // Bind live sibling contraction accumulators (`CoupledContractEpilogue`,
                    // e.g. `dense_expand`'s `gate` + `up` -> `SiLU(gate) * up`) directly
                    // from register-held `multi_row_vals` / `multi_row_tensors` for this
                    // `(mi, r)` slot before executing the shared epilogue.
                    env.with_isolated_scope(|| {
                        if let Some(ref mr_vals) = coupled_multi_row_vals {
                            for (vid, row_vals) in mr_vals {
                                if let Some(&v) = row_vals.get(flat_idx) {
                                    env.insert_val(*vid, TypedVal::F32(v));
                                }
                            }
                        }
                        if let Some(ref mr_tensors) = coupled_multi_row_tensors {
                            for (tid, row_vals) in mr_tensors {
                                if let Some(&v) = row_vals.get(flat_idx) {
                                    env.insert_reg_tensor(*tid, v);
                                }
                            }
                        }
                        emit_contract_output_body(b, node, body, m_row, col_r, sum, env)
                    })
                } else {
                    let out_idx = out_dest.elem_index_u64_for_row_base(b, row_base64, col_r);
                    emit_scalar_outputs(b, node, sum, out_idx, env)
                }
            };
            if let Some(pred) = store_pred {
                b.if_else(pred, emit, |_| Ok(()))?;
            } else {
                emit(b)?;
            }
        }
    }
    publish_multi_row_outputs(b, node, &row_sums, env);
    Ok(())
}

/// 100% coalesced warp-per-tile `Layout::Mma16` (`!fp4_mma`) contraction for
/// `MultiRowWarpMapping` (`subgroup_size == 32`, `tile_n % 16 == 0`).
///
/// Every 32-lane warp maps `lane = g_row * 4 + t` (`g_row = 0..7` -> paired rows
/// `(g_row, g_row + 8)`, `t = 0..3` -> 4 column quads) directly onto the native
/// contiguous `Mma16` K-block layout (`128 * bits` contiguous bytes per warp):
/// - `bits == 4`: `1x ld.global.v4.u32` (512B/warp contiguous, 100% coalesced)
/// - `bits == 2`: `1x ld.global.v2.u32` (256B/warp contiguous, 100% coalesced)
/// - `bits == 1`: `1x ld.global.u32` (128B/warp contiguous, 100% coalesced)
/// - `bits == 8`: `2x ld.global.v4.u32` (1024B/warp contiguous, 100% coalesced)
///
/// Multiple warps per 16-row tile stride across `k_block = k_warp_id + w * warps_per_tile`,
/// reduce intra-quad in 2 shuffles, combine via tiny SMEM (`tile_m * warps_per_cta * 64` B),
/// and hand off the exact `row_sums` expected by `MultiRowWarpMapping` epilogues.
#[allow(clippy::too_many_arguments)]
#[derive(Clone, Copy)]
struct Mma16ScaleHoist<B: SimtBuilder> {
    base_r0: B::U64,
    base_r1: Option<B::U64>,
    row1_delta: u32,
    k_group_stride: u32,
    fits_u32: bool,
}

#[derive(Clone, Copy)]
enum Mma16FastPairHeader {
    SuperF16Packed6 {
        plane_idx: usize,
        scales_first: bool,
    },
    HierarchicalPacked6 {
        plane_idx: usize,
        scales_first: bool,
        subtract_bias: bool,
    },
}

#[derive(Clone, Copy)]
struct Mma16FastQuadI8Scale {
    p_d: usize,
    in_d: u32,
    p_sc: usize,
    in_sc: u32,
    sc_align: [u32; 2],
}

fn pack_f32x2_to_mma_b_word<B: SimtBuilder>(
    b: &B,
    elem: MatrixElem,
    lo_val: B::F32,
    hi_val: B::F32,
) -> Result<B::U32, String> {
    match elem {
        // Admission guarantees `MatrixElem::F16` is only selected when the operand's
        // finite decoded range fits within `[-65504.0, 65504.0]`; never silently
        // clamp values here.
        MatrixElem::F16 => b.pack_f32x2_to_f16x2_u32(lo_val, hi_val),
        MatrixElem::BF16 => b.pack_f32x2_to_bf16x2_u32(lo_val, hi_val),
        other => Err(format!(
            "Mma16 in-register B-fragment pack requires F16 or BF16 MMA, got {other:?}"
        )),
    }
}

/// Hoisted per-warp `Layout::Mma16` quantized weight tile loader that decodes a
/// 16-row × 64-K `Mma16` tile directly in registers into `mma.sync.aligned.m16n8k16`
/// B-fragment pairs (`[even_8_rows, odd_8_rows]`) with zero SMEM staging and zero
/// warp shuffles.
pub(super) struct Mma16BFragLoader<B: SimtBuilder> {
    w_tensor: TensorId,
    w_base: B::U64,
    w_origin_aligned_16b: bool,
    w_view: BoundPhysicalView,
    row_layout: PackedRowLayout,
    planes: BlockPlaneLayout,
    code_planes: Vec<(usize, u32, u32)>,
    k_val64: SimtVal64<B>,
    row0: B::U32,
    row1: B::U32,
    code_plane_bases: Vec<B::U64>,
    code_fits_u32: bool,
    scale_hoist: HashMap<usize, Mma16ScaleHoist<B>>,
    fast_pair_hdr: Option<Mma16FastPairHeader>,
    fast_quad_i8: Option<Mma16FastQuadI8Scale>,
    access_mode: seismic_schedule::AccessMode,
}

impl<B: SimtBuilder> Mma16BFragLoader<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        b: &B,
        w_tensor: TensorId,
        w_base: B::U64,
        w_origin_aligned_16b: bool,
        w_format: &OperandFormat,
        k_val64: SimtVal64<B>,
        const_k_lim: Option<u32>,
        addr_tile_idx: B::U32,
        lane: B::U32,
        lane_row0: B::U32,
        access_mode: seismic_schedule::AccessMode,
    ) -> Result<Self, String> {
        let RepresentationKind::PackedRows(row_layout) = w_format.kind() else {
            return Err(format!(
                "Mma16BFragLoader requires PackedRows format, got '{}'",
                w_format.name()
            ));
        };
        if row_layout.layout != Layout::Mma16 || row_layout.fp4_mma {
            return Err(format!(
                "Mma16BFragLoader requires non-FP4 Layout::Mma16 format, got '{}'",
                w_format.name()
            ));
        }
        let planes = w_format
            .planes()
            .cloned()
            .ok_or_else(|| format!("Mma16BFragLoader requires BlockPlaneLayout for '{}'", w_format.name()))?;
        let code_planes: Vec<(usize, u32, u32)> = row_layout
            .planes
            .iter()
            .enumerate()
            .filter_map(|(idx, p)| match p.content {
                RowPlaneContent::Codes { shift, bits } => Some((idx, shift, bits)),
                _ => None,
            })
            .collect();
        if code_planes.is_empty()
            || !code_planes
                .iter()
                .all(|&(_, _, bits)| matches!(bits, 1 | 2 | 4 | 8))
        {
            return Err(format!(
                "Mma16BFragLoader requires code planes with bits in {{1,2,4,8}} for '{}'",
                w_format.name()
            ));
        }
        let mut plan = PhysicalAddressPlan::from_format(w_format)?;
        if let SimtVal64::Const(k_val) = k_val64 {
            plan = plan.simplify_for_const_k(k_val);
        }
        let w_view = plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;

        let elems_per_block = u32::from(row_layout.packet.group);
        let group_elems = u32::from(planes.group_elems);
        let num_sub = elems_per_block / group_elems;
        let steps_per_sub = (group_elems / 16) as usize;
        let subs_per_kblock = 4 / steps_per_sub;

        let addr_tile_row_base = b.shl_u32(addr_tile_idx, b.const_u32(4));
        let row0 = b.add_u32(addr_tile_row_base, lane_row0);
        let row1 = b.add_u32(row0, b.const_u32(8));

        let tile_idx_expr = AddrExpr64::param(AddrParam::Row).div_const(16);
        let mut code_plane_bases = Vec::with_capacity(code_planes.len());
        let tile_env = SimtAddrEnv::new()
            .with_k(k_val64)
            .with_row(SimtVal64::U32(addr_tile_row_base));
        for &(cp_idx, _, bits) in &code_planes {
            let addr = w_view.resolve_mma16_code_lane(
                AddrExpr64::Const(0),
                tile_idx_expr.clone(),
                AddrExpr64::Const(0),
                AddrExpr64::Const(0),
                cp_idx,
            )?;
            let off64 = eval_addr_expr64(b, &addr.byte_offset, &tile_env)?;
            let lane_stride = 4 * bits;
            let lane_off = b.shl_u32(lane, b.const_u32(lane_stride.trailing_zeros()));
            let plane_base = b.add_base_u64(w_base, off64.into_u64(b));
            code_plane_bases.push(b.add_base_u64(plane_base, b.cvt_u32_to_u64(lane_off)));
        }
        let max_bits = code_planes
            .iter()
            .map(|&(_, _, bits)| bits)
            .max()
            .unwrap_or(4);
        let code_fits_u32 = const_k_lim.is_some_and(|k_val| {
            u64::from(k_val.div_ceil(64))
                .saturating_mul(128u64 * u64::from(max_bits))
                .saturating_add(1024)
                <= u64::from(u32::MAX)
        });

        let mma16_packets_per_sb = (256u64 / u64::from(row_layout.packet.group)).max(1);
        let mut scale_hoist: HashMap<usize, Mma16ScaleHoist<B>> = HashMap::new();
        for (rp_idx, plane) in row_layout.planes.iter().enumerate() {
            let (k_group_stride, paired_span) = match plane.content {
                RowPlaneContent::TileFactors { .. } if mma16_packets_per_sb == 1 => {
                    let span = w_view.mma16_paired_tile_factor_span(rp_idx, 8, 1)?;
                    let stride = span
                        .as_ref()
                        .map(|s| s.k_group_stride_bytes)
                        .unwrap_or_else(|| plane.bytes_per_group.saturating_mul(16));
                    (stride, span)
                }
                RowPlaneContent::Groups { .. } => (plane.bytes_per_group, None),
                _ => continue,
            };
            let p_addr = w_view.resolve_tile_and_lane(
                AddrExpr64::Const(0),
                AddrExpr64::param(AddrParam::Row),
                AddrExpr64::Const(0),
                rp_idx,
            )?;
            let r0_env = SimtAddrEnv::new()
                .with_k(k_val64)
                .with_row(SimtVal64::U32(row0));
            let off0 = eval_addr_expr64(b, &p_addr.byte_offset, &r0_env)?;
            let base_r0 = b.add_base_u64(w_base, off0.into_u64(b));
            let (base_r1, row1_delta) = if let Some(ref span) = paired_span {
                (None, span.row_byte_deltas[1])
            } else {
                let r1_env = SimtAddrEnv::new()
                    .with_k(k_val64)
                    .with_row(SimtVal64::U32(row1));
                let off1 = eval_addr_expr64(b, &p_addr.byte_offset, &r1_env)?;
                (Some(b.add_base_u64(w_base, off1.into_u64(b))), 0u32)
            };
            let max_row_span = paired_span
                .as_ref()
                .map(|s| u64::from(s.readable_span_bytes))
                .unwrap_or_else(|| u64::from(plane.bytes_per_group) * 16);
            let fits_u32 = const_k_lim.is_some_and(|k_val| {
                u64::from(k_val.div_ceil(elems_per_block))
                    .saturating_mul(u64::from(k_group_stride))
                    .saturating_add(max_row_span)
                    <= u64::from(u32::MAX)
            });
            scale_hoist.insert(
                rp_idx,
                Mma16ScaleHoist {
                    base_r0,
                    base_r1,
                    row1_delta,
                    k_group_stride,
                    fits_u32,
                },
            );
        }

        let fast_pair_hdr: Option<Mma16FastPairHeader> = if w_origin_aligned_16b
            && num_sub == 8
            && subs_per_kblock == 2
            && mma16_packets_per_sb == 1
        {
            let match_16b = |d_off: u16, dm_off: u16, sc_off: u16| -> Option<(usize, bool)> {
                match (
                    resolve_packed_rows_packet_offset(row_layout, d_off),
                    resolve_packed_rows_packet_offset(row_layout, dm_off),
                    resolve_packed_rows_packet_offset(row_layout, sc_off),
                ) {
                    (Ok((p_d, 0)), Ok((p_dm, 2)), Ok((p_sc, 4)))
                        if p_d == p_dm
                            && p_d == p_sc
                            && row_layout.planes[p_d].bytes_per_group == 16
                            && matches!(
                                row_layout.planes[p_d].content,
                                RowPlaneContent::TileFactors { .. }
                            ) =>
                    {
                        Some((p_d, false))
                    }
                    (Ok((p_d, 12)), Ok((p_dm, 14)), Ok((p_sc, 0)))
                        if p_d == p_dm
                            && p_d == p_sc
                            && row_layout.planes[p_d].bytes_per_group == 16
                            && matches!(
                                row_layout.planes[p_d].content,
                                RowPlaneContent::TileFactors { .. }
                            ) =>
                    {
                        Some((p_d, true))
                    }
                    _ => None,
                }
            };
            match planes.scale_layout {
                ScaleLayout::SuperF16Packed6ScaleMin {
                    d_offset,
                    dmin_offset,
                    scales_offset,
                } => match_16b(d_offset, dmin_offset, scales_offset).map(|(p, sf)| {
                    Mma16FastPairHeader::SuperF16Packed6 {
                        plane_idx: p,
                        scales_first: sf,
                    }
                }),
                ScaleLayout::HierarchicalPacked {
                    scale_factor_offset,
                    bias_factor_offset: Some(bias_off),
                    factor_is_f32: false,
                    factor_exponent: 0,
                    coeff_offset,
                    coeff_bits: 6,
                    coeff_fields: 2,
                    coeff_semantics: CoeffSemantics::Unsigned,
                    subtract_bias,
                    signed_bias_exponent: None,
                } => match_16b(scale_factor_offset, bias_off, coeff_offset).map(|(p, sf)| {
                    Mma16FastPairHeader::HierarchicalPacked6 {
                        plane_idx: p,
                        scales_first: sf,
                        subtract_bias,
                    }
                }),
                _ => None,
            }
        } else {
            None
        };

        let fast_quad_i8: Option<Mma16FastQuadI8Scale> =
            if subs_per_kblock == 4 && elems_per_block >= 64 {
                let quad_offsets = match planes.scale_layout {
                    ScaleLayout::SuperF16SignedI8 {
                        d_offset,
                        scales_offset,
                    } => Some((d_offset, scales_offset)),
                    ScaleLayout::HierarchicalPacked {
                        scale_factor_offset,
                        bias_factor_offset: None,
                        factor_is_f32: false,
                        factor_exponent: 0,
                        coeff_offset,
                        coeff_bits: 8,
                        coeff_fields: 1,
                        coeff_semantics: CoeffSemantics::SignedI8,
                        signed_bias_exponent: None,
                        ..
                    } => Some((scale_factor_offset, coeff_offset)),
                    _ => None,
                };
                if let Some((d_offset, scales_offset)) = quad_offsets {
                    match (
                        resolve_packed_rows_packet_offset(row_layout, d_offset),
                        resolve_packed_rows_packet_offset(row_layout, scales_offset),
                    ) {
                        (Ok((p_d, in_d)), Ok((p_sc, in_sc)))
                            if scale_hoist.contains_key(&p_d)
                                && scale_hoist.contains_key(&p_sc) =>
                        {
                            let h_sc = &scale_hoist[&p_sc];
                            let sc_bpg = row_layout.planes[p_sc].bytes_per_group;
                            let (raw_a0, raw_a1) = if h_sc.base_r1.is_none() {
                                let a0 = gcd_u32(
                                    4,
                                    gcd_u32(
                                        sc_bpg.saturating_mul(2),
                                        gcd_u32(h_sc.k_group_stride, in_sc),
                                    ),
                                );
                                let a1 = gcd_u32(a0, h_sc.row1_delta);
                                (a0, a1)
                            } else {
                                let a = gcd_u32(4, gcd_u32(sc_bpg, in_sc));
                                (a, a)
                            };
                            let sc_align = if w_origin_aligned_16b {
                                [raw_a0, raw_a1]
                            } else {
                                [1, 1]
                            };
                            Some(Mma16FastQuadI8Scale {
                                p_d,
                                in_d,
                                p_sc,
                                in_sc,
                                sc_align,
                            })
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };

        Ok(Self {
            w_tensor,
            w_base,
            w_origin_aligned_16b,
            w_view,
            row_layout: row_layout.clone(),
            planes,
            code_planes,
            k_val64,
            row0,
            row1,
            code_plane_bases,
            code_fits_u32,
            scale_hoist,
            fast_pair_hdr,
            fast_quad_i8,
            access_mode,
        })
    }

    fn resolve_scale_hoisted(
        &self,
        b: &B,
        r_hi: usize,
        rp_idx: usize,
        blk: B::U32,
        in_share: u32,
    ) -> Option<(B::U64, B::U32)> {
        let h = self.scale_hoist.get(&rp_idx)?;
        let (base, row_delta) = if r_hi == 0 {
            (h.base_r0, 0u32)
        } else if let Some(b1) = h.base_r1 {
            (b1, 0u32)
        } else {
            (h.base_r0, h.row1_delta)
        };
        let const_off = row_delta.saturating_add(in_share);
        if h.fits_u32 {
            let blk_off = if h.k_group_stride.is_power_of_two() {
                b.shl_u32(blk, b.const_u32(h.k_group_stride.trailing_zeros()))
            } else {
                b.mul_u32(blk, b.const_u32(h.k_group_stride))
            };
            let off = if const_off == 0 {
                blk_off
            } else {
                b.add_u32(blk_off, b.const_u32(const_off))
            };
            Some((base, off))
        } else {
            let blk_base = b.add_base_u64(
                base,
                b.mul_wide_u32(blk, b.const_u32(h.k_group_stride)),
            );
            Some((blk_base, b.const_u32(const_off)))
        }
    }

    pub(super) fn emit_kblock_mma_substeps<F>(
        &self,
        b: &B,
        kb: B::U32,
        elem_dtype: MatrixElem,
        env: &LowerEnv<'_, B>,
        mut on_substep: F,
    ) -> Result<(), String>
    where
        F: FnMut(&B, u32, [B::U32; 2], [B::U32; 2]) -> Result<(), String>,
    {
        let zero_u = b.const_u32(0);
        let c2 = b.const_u32(2);
        let c4 = b.const_u32(4);
        let zero_f = b.const_f32(0.0);

        let elems_per_block = u32::from(self.row_layout.packet.group);
        let group_elems = u32::from(self.planes.group_elems);
        let num_sub = elems_per_block / group_elems;
        let steps_per_sub = (group_elems / 16) as usize;
        let subs_per_kblock = 4 / steps_per_sub;
        let subs_per_kblock_shift = (subs_per_kblock as u32).trailing_zeros();

        let is_signed_i8 = self.code_planes.len() == 1
            && self.code_planes[0].2 == 8
            && self.planes.code_semantics == CodeSemantics::SignedI8;
        let xor80 = is_signed_i8.then(|| b.const_u32(0x8080_8080));
        let total_bits = self
            .code_planes
            .iter()
            .map(|&(_, s, bits)| s + bits)
            .max()
            .unwrap_or(4);
        let total_mask = if total_bits >= 8 {
            0xFFu32
        } else {
            (1u32 << total_bits) - 1
        };

        // 1. Issue all coalesced code-plane loads upfront for this 64-K block.
        let mut plane_words: Vec<Vec<B::U32>> = Vec::with_capacity(self.code_planes.len());
        for (pi, &(_, _, bits)) in self.code_planes.iter().enumerate() {
            let k_blk_stride = 128 * bits;
            let (c_base, off) = if self.code_fits_u32 {
                let kb_off = b.shl_u32(kb, b.const_u32(k_blk_stride.trailing_zeros()));
                (self.code_plane_bases[pi], kb_off)
            } else {
                let kb_base = b.add_base_u64(
                    self.code_plane_bases[pi],
                    b.mul_wide_u32(kb, b.const_u32(k_blk_stride)),
                );
                (kb_base, zero_u)
            };
            let words = match bits {
                1 => vec![b.ld_global_u32_with_mode(c_base, off, self.access_mode)],
                2 => {
                    if self.w_origin_aligned_16b {
                        env.record_used_origin_aligned_16b(self.w_tensor);
                        b.ld_global_v2_u32_with_mode(c_base, off, self.access_mode)
                            .to_vec()
                    } else {
                        vec![
                            b.ld_global_u32_with_mode(c_base, off, self.access_mode),
                            b.ld_global_u32_with_mode(
                                c_base,
                                b.add_u32(off, c4),
                                self.access_mode,
                            ),
                        ]
                    }
                }
                4 => {
                    if self.w_origin_aligned_16b {
                        env.record_used_origin_aligned_16b(self.w_tensor);
                        b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(c_base, off, "w_origin_aligned_16b_4w"),
                            self.access_mode,
                        )
                        .to_vec()
                    } else {
                        (0..4u32)
                            .map(|w_i| {
                                let w_off = if w_i == 0 {
                                    off
                                } else {
                                    b.add_u32(off, b.const_u32(w_i * 4))
                                };
                                b.ld_global_u32_with_mode(c_base, w_off, self.access_mode)
                            })
                            .collect()
                    }
                }
                8 => {
                    let raw: Vec<B::U32> = if self.w_origin_aligned_16b {
                        env.record_used_origin_aligned_16b(self.w_tensor);
                        let v0 = b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(c_base, off, "w_origin_aligned_16b_8w_lo"),
                            self.access_mode,
                        );
                        let v1 = b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(
                                c_base,
                                b.add_u32(off, b.const_u32(16)),
                                "w_origin_aligned_16b_8w_hi",
                            ),
                            self.access_mode,
                        );
                        vec![v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]]
                    } else {
                        (0..8u32)
                            .map(|w_i| {
                                let w_off = if w_i == 0 {
                                    off
                                } else {
                                    b.add_u32(off, b.const_u32(w_i * 4))
                                };
                                b.ld_global_u32_with_mode(c_base, w_off, self.access_mode)
                            })
                            .collect()
                    };
                    match xor80 {
                        Some(x80) => raw.into_iter().map(|w| b.xor_u32(w, x80)).collect(),
                        None => raw,
                    }
                }
                _ => unreachable!("validated in Mma16BFragLoader::new"),
            };
            plane_words.push(words);
        }

        // 2. Load & decode per-subblock (scale, optional bias) for both even (r0) and odd (r1) halves.
        let mut scales_r0: Vec<(B::F32, Option<B::F32>)> = Vec::with_capacity(subs_per_kblock);
        let mut scales_r1: Vec<(B::F32, Option<B::F32>)> = Vec::with_capacity(subs_per_kblock);
        if let Some(fq) = self.fast_quad_i8 {
            let blk = if elems_per_block == 64 {
                kb
            } else {
                b.shr_u32(kb, b.const_u32((elems_per_block / 64).trailing_zeros()))
            };
            let sub_base = if elems_per_block == 64 {
                zero_u
            } else {
                b.shl_u32(
                    b.and_u32(kb, b.const_u32(elems_per_block / 64 - 1)),
                    c2,
                )
            };
            for (r_hi, dst) in [(0usize, &mut scales_r0), (1usize, &mut scales_r1)] {
                let (d_b, d_o) = self
                    .resolve_scale_hoisted(b, r_hi, fq.p_d, blk, fq.in_d)
                    .ok_or_else(|| {
                        format!(
                            "missing hoisted super-scale plane {} for row half {r_hi}",
                            fq.p_d
                        )
                    })?;
                let (s_b, s_o) = self
                    .resolve_scale_hoisted(b, r_hi, fq.p_sc, blk, fq.in_sc)
                    .ok_or_else(|| {
                        format!(
                            "missing hoisted sub-scale plane {} for row half {r_hi}",
                            fq.p_sc
                        )
                    })?;
                let s_off = if elems_per_block == 64 {
                    s_o
                } else {
                    b.add_u32(s_o, sub_base)
                };
                if fq.sc_align[r_hi] >= 2 {
                    env.record_used_origin_aligned_16b(self.w_tensor);
                }
                let (d_u16, sc_word) =
                    load_super_f16_signed_i8_quad_raw(b, d_b, d_o, s_b, s_off, fq.sc_align[r_hi]);
                let (d_f, scs) = decode_super_f16_signed_i8_quad_raw(b, d_u16, sc_word);
                for sc in scs {
                    dst.push((b.mul_f32(d_f, sc), None));
                }
            }
        } else if let Some(hdr) = self.fast_pair_hdr {
            let blk = b.shr_u32(kb, c2);
            let pair_in_blk = b.and_u32(kb, b.const_u32(3));
            let hp = match hdr {
                Mma16FastPairHeader::SuperF16Packed6 { plane_idx, .. }
                | Mma16FastPairHeader::HierarchicalPacked6 { plane_idx, .. } => plane_idx,
            };
            for (r_hi, dst) in [(0usize, &mut scales_r0), (1usize, &mut scales_r1)] {
                let (base, off) = self
                    .resolve_scale_hoisted(b, r_hi, hp, blk, 0)
                    .ok_or_else(|| {
                        format!(
                            "missing hoisted fast-pair header plane {hp} for row half {r_hi}"
                        )
                    })?;
                env.record_used_origin_aligned_16b(self.w_tensor);
                let (p0, p1) = match hdr {
                    Mma16FastPairHeader::SuperF16Packed6 { scales_first, .. } => {
                        decode_super_f16_packed6_pair_v4(b, base, off, pair_in_blk, scales_first)
                    }
                    Mma16FastPairHeader::HierarchicalPacked6 {
                        scales_first,
                        subtract_bias,
                        ..
                    } => decode_hierarchical_packed6_pair_v4(
                        b,
                        base,
                        off,
                        pair_in_blk,
                        scales_first,
                        subtract_bias,
                    ),
                };
                dst.push(p0);
                dst.push(p1);
            }
        } else {
            let sub_global_base = b.shl_u32(kb, b.const_u32(subs_per_kblock_shift));
            for sb_local in 0..subs_per_kblock {
                let sub_global = if sb_local == 0 {
                    sub_global_base
                } else {
                    b.add_u32(sub_global_base, b.const_u32(sb_local as u32))
                };
                let blk = if num_sub == 1 {
                    sub_global
                } else {
                    b.shr_u32(sub_global, b.const_u32(num_sub.trailing_zeros()))
                };
                let sub = if num_sub == 1 {
                    zero_u
                } else {
                    b.and_u32(sub_global, b.const_u32(num_sub - 1))
                };
                for (r_hi, dst) in [(0usize, &mut scales_r0), (1usize, &mut scales_r1)] {
                    let col_r = if r_hi == 0 { self.row0 } else { self.row1 };
                    let pair = decode_scale_and_bias(b, self.planes.scale_layout, sub, |pkt_off| {
                        let (rp_idx, in_share) =
                            resolve_packed_rows_packet_offset(&self.row_layout, pkt_off)?;
                        if let Some(hoisted) =
                            self.resolve_scale_hoisted(b, r_hi, rp_idx, blk, in_share)
                        {
                            return Ok(hoisted);
                        }
                        let addr = self.w_view.resolve_tile_and_lane(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::KGroup),
                            rp_idx,
                        )?;
                        let off_expr = addr
                            .byte_offset
                            .add(AddrExpr64::Const(u64::from(in_share)))
                            .simplify();
                        let off64 = eval_addr_expr64(
                            b,
                            &off_expr,
                            &SimtAddrEnv::new()
                                .with_k(self.k_val64)
                                .with_row(SimtVal64::U32(col_r))
                                .with_k_group(SimtVal64::U32(blk)),
                        )?;
                        Ok(rebase_global_u64(b, self.w_base, off64))
                    })?;
                    dst.push(pair);
                }
            }
        }

        let extract_slot = |words: &[B::U32],
                            bits: u32,
                            s: usize,
                            elem: usize,
                            r_hi_const: u32|
         -> B::U32 {
            let (w, base_bit) = match bits {
                1 => (words[0], (s as u32) * 8 + (elem as u32) * 2),
                2 => (words[s / 2], ((s % 2) as u32) * 16 + (elem as u32) * 4),
                4 => (words[s], (elem as u32) * 8),
                8 => (words[2 * s + (elem / 2)], ((elem % 2) as u32) * 16),
                _ => unreachable!("validated in Mma16BFragLoader::new"),
            };
            let bit_pos = base_bit + r_hi_const * bits;
            if bit_pos == 0 {
                w
            } else {
                b.shr_u32(w, b.const_u32(bit_pos))
            }
        };

        let decode_b_frag = |b: &B,
                             s: usize,
                             r_hi_const: u32,
                             sc: B::F32,
                             bias: Option<B::F32>|
         -> Result<[B::U32; 2], String> {
            let mut w4 = [zero_f; 4];
            if self.code_planes.len() == 1 {
                let bits = self.code_planes[0].2;
                let mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                let words = &plane_words[0];
                for elem in 0..4usize {
                    let shifted = extract_slot(words, bits, s, elem, r_hi_const);
                    let q = decode_swar_code_f32(
                        b,
                        self.planes.code_semantics,
                        shifted,
                        mask,
                        is_signed_i8,
                    )?;
                    w4[elem] = match bias {
                        Some(bf) => b.fma_f32(q, sc, bf),
                        None => b.mul_f32(q, sc),
                    };
                }
            } else {
                for elem in 0..4usize {
                    let mut raw_code: Option<B::U32> = None;
                    for (pi, &(_, shift, bits)) in self.code_planes.iter().enumerate() {
                        let shifted = extract_slot(&plane_words[pi], bits, s, elem, r_hi_const);
                        let p_mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                        let piece = b.and_u32(shifted, b.const_u32(p_mask));
                        let placed = if shift == 0 {
                            piece
                        } else {
                            b.shl_u32(piece, b.const_u32(shift))
                        };
                        raw_code = Some(match raw_code {
                            None => placed,
                            Some(prev) => b.or_u32(prev, placed),
                        });
                    }
                    let q = decode_swar_code_f32(
                        b,
                        self.planes.code_semantics,
                        raw_code.expect("non-empty code_planes"),
                        total_mask,
                        false,
                    )?;
                    w4[elem] = match bias {
                        Some(bf) => b.fma_f32(q, sc, bf),
                        None => b.mul_f32(q, sc),
                    };
                }
            }
            // Layout::Mma16 elem order is [k=2t, k=2t+8, k=2t+1, k=2t+9].
            // m16n8k16 B-fragment words are b0=(k=2t, k=2t+1) and b1=(k=2t+8, k=2t+9).
            let b0 = pack_f32x2_to_mma_b_word(b, elem_dtype, w4[0], w4[2])?;
            let b1 = pack_f32x2_to_mma_b_word(b, elem_dtype, w4[1], w4[3])?;
            Ok([b0, b1])
        };

        // Zero-permute `F16x2` SWAR fast path for 4-bit single-plane formats targeting `MatrixElem::F16`:
        // `Layout::Mma16` already places `(elem0, elem2)` = `(k=2t, k=2t+1)` at bits `(0+4*r_hi, 16+4*r_hi)`
        // and `(elem1, elem3)` = `(k=2t+8, k=2t+9)` at bits `(8+4*r_hi, 24+4*r_hi)`, matching `m16n8k16`
        // B-fragment words `(b0, b1)` with zero permutes and zero `cvt.rn.f16x2.f32`!
        let use_f16x2_swar_bfrag = elem_dtype == MatrixElem::F16
            && self.code_planes.len() == 1
            && self.code_planes[0].2 == 4
            && matches!(
                self.planes.code_semantics,
                CodeSemantics::Unsigned | CodeSemantics::Offset(_)
            );

        if use_f16x2_swar_bfrag {
            let c000f = b.const_u32(0x000F_000F);
            let c_magic_h2 = b.const_u32(0x6400_6400);
            let c_one_h2 = b.bitcast_u32_to_f16x2(b.const_u32(0x3C00_3C00));
            let c_zero_h2 = b.bitcast_u32_to_f16x2(zero_u);
            let neg_bias_f16 = match self.planes.code_semantics {
                CodeSemantics::Unsigned => 0xE400u32, // -1024.0h
                CodeSemantics::Offset(bias) => {
                    let val = -(1024.0f32 + f32::from(bias));
                    let bits = val.to_bits();
                    let sign = (bits >> 16) & 0x8000;
                    let exp = (((bits >> 23) & 0xFF) as i32 - 127 + 15) as u32;
                    let frac = (bits >> 13) & 0x03FF;
                    sign | (exp << 10) | frac
                }
                _ => unreachable!(),
            };
            let c_neg_bias_h2 =
                b.bitcast_u32_to_f16x2(b.const_u32(neg_bias_f16 | (neg_bias_f16 << 16)));
            let c8 = b.const_u32(8);
            let c12 = b.const_u32(12);

            let pack_sb_scales = |scales: &[(B::F32, Option<B::F32>)]| -> Result<Vec<(B::F16x2, B::F16x2)>, String> {
                scales
                    .iter()
                    .map(|&(sc, bf)| {
                        let sc_h2 = b.bitcast_u32_to_f16x2(b.pack_f32x2_to_f16x2_u32(sc, sc)?);
                        let bf_h2 = match bf {
                            Some(bf_v) => {
                                b.bitcast_u32_to_f16x2(b.pack_f32x2_to_f16x2_u32(bf_v, bf_v)?)
                            }
                            None => c_zero_h2,
                        };
                        Ok((sc_h2, bf_h2))
                    })
                    .collect()
            };
            let scales_r0_h2 = pack_sb_scales(&scales_r0)?;
            let scales_r1_h2 = pack_sb_scales(&scales_r1)?;
            let words = &plane_words[0];

            // Probe `bitcast_f16x2_to_u32` support once; if supported, emit zero-permute F16x2 SWAR.
            if b.bitcast_f16x2_to_u32(c_zero_h2).is_some() {
                for s in 0..4usize {
                    let sb_local = s / steps_per_sub;
                    let (s0_h2, b0_h2) = scales_r0_h2[sb_local];
                    let (s1_h2, b1_h2) = scales_r1_h2[sb_local];
                    let w = words[s];

                    let decode_pair = |src: B::U32, sc_h2: B::F16x2, bf_h2: B::F16x2| -> B::U32 {
                        let raw = b.lop3_u32(src, c000f, c_magic_h2, 0xEA);
                        let q_h2 = b.fma_f16x2(b.bitcast_u32_to_f16x2(raw), c_one_h2, c_neg_bias_h2);
                        let val_h2 = b.fma_f16x2(q_h2, sc_h2, bf_h2);
                        b.bitcast_f16x2_to_u32(val_h2).expect("checked supported")
                    };

                    let b_even = [
                        decode_pair(w, s0_h2, b0_h2),
                        decode_pair(b.shr_u32(w, c8), s0_h2, b0_h2),
                    ];
                    let b_odd = [
                        decode_pair(b.shr_u32(w, c4), s1_h2, b1_h2),
                        decode_pair(b.shr_u32(w, c12), s1_h2, b1_h2),
                    ];
                    on_substep(b, s as u32, b_even, b_odd)?;
                }
                return Ok(());
            }
        }

        // 3. Emit each of the 4 k=16 MMA substeps one at a time to keep live B-frags at 4 regs.
        for s in 0..4usize {
            let sb_local = s / steps_per_sub;
            let (s0, bf0) = scales_r0[sb_local];
            let (s1, bf1) = scales_r1[sb_local];
            let b_even = decode_b_frag(b, s, 0, s0, bf0)?;
            let b_odd = decode_b_frag(b, s, 1, s1, bf1)?;
            on_substep(b, s as u32, b_even, b_odd)?;
        }
        Ok(())
    }
}

fn lower_contract_mma16_warp_tile<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    w_base: B::U64,
    w_row_base: Option<B::U32>,
    w_origin_aligned_16b: bool,
    w_view: &BoundPhysicalView,
    row_layout: &PackedRowLayout,
    planes: &BlockPlaneLayout,
    code_planes: &[(usize, u32, u32)],
    x_row_srcs: &[DenseRowSource<B>],
    x_dtype: DType,
    x_aligned_16b: bool,
    k_lim: B::U32,
    const_k_lim: Option<u32>,
    k_val64: SimtVal64<B>,
    n_lim: Option<B::U32>,
    m_lim: Option<B::U32>,
    m_rows: &[B::U32],
    out_dest: &super::contract::ContractOutputDest<B>,
    mapping: &MultiRowWarpMapping,
    block_dim_x: u32,
    col_indices: &[B::U32],
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let tid = b.tid_x();
    let cta_x = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c4 = b.const_u32(4);
    let c6 = b.const_u32(6);
    let zero_f = b.const_f32(0.0);

    let tile_m = m_rows.len();
    let elems_per_block = u32::from(row_layout.packet.group);
    let group_elems = u32::from(planes.group_elems);
    let num_sub = elems_per_block / group_elems;
    let steps_per_sub = (group_elems / 16) as usize;
    let subs_per_kblock = 4 / steps_per_sub; // 2 for group_elems=32, 4 for group_elems=16
    let subs_per_kblock_shift = (subs_per_kblock as u32).trailing_zeros();

    let warps_per_cta = block_dim_x / 32;
    let tiles_per_cta = mapping.tile_n / 16;
    let warps_per_tile = warps_per_cta / tiles_per_cta;

    let lane = b.and_u32(tid, b.const_u32(31));
    let warp_id = b.shr_u32(tid, b.const_u32(5));
    let g_row = b.shr_u32(lane, c2);
    let t = b.and_u32(lane, b.const_u32(3));
    let two_t = b.shl_u32(t, one_u);

    let (tile_in_cta, k_warp_id) = if warps_per_tile == 1 {
        (if tiles_per_cta == 1 { zero_u } else { warp_id }, zero_u)
    } else if tiles_per_cta == 1 {
        (zero_u, warp_id)
    } else {
        let wpt_shift = b.const_u32(warps_per_tile.trailing_zeros());
        let wpt_mask = b.const_u32(warps_per_tile - 1);
        (b.shr_u32(warp_id, wpt_shift), b.and_u32(warp_id, wpt_mask))
    };

    let tile_idx = if tiles_per_cta == 1 {
        cta_x
    } else {
        b.add_u32(b.mul_u32(cta_x, b.const_u32(tiles_per_cta)), tile_in_cta)
    };
    let tile_row_base = b.shl_u32(tile_idx, c4);
    let addr_tile_idx = if tiles_per_cta > 1 {
        if let Some(n_u) = n_lim {
            let ok = b.cmp_u32(SimtCmp::Lt, tile_row_base, n_u);
            b.selp_u32(tile_idx, zero_u, ok)
        } else {
            tile_idx
        }
    } else {
        tile_idx
    };
    let addr_tile_row_base = match w_row_base {
        Some(w_rb) => b.add_u32(b.shl_u32(addr_tile_idx, c4), w_rb),
        None => b.shl_u32(addr_tile_idx, c4),
    };
    let row0 = b.add_u32(addr_tile_row_base, g_row);
    let row1 = b.add_u32(row0, b.const_u32(8));

    // Hoist ONE 64-bit base per code plane for this tile with `lane_off` folded in.
    let tile_idx_expr = AddrExpr64::param(AddrParam::Row).div_const(16);
    let mut code_plane_bases = Vec::with_capacity(code_planes.len());
    let tile_env = SimtAddrEnv::new()
        .with_k(k_val64)
        .with_row(SimtVal64::U32(addr_tile_row_base));
    for &(cp_idx, _, bits) in code_planes {
        let addr = w_view.resolve_mma16_code_lane(
            AddrExpr64::Const(0),
            tile_idx_expr.clone(),
            AddrExpr64::Const(0),
            AddrExpr64::Const(0),
            cp_idx,
        )?;
        let off64 = eval_addr_expr64(b, &addr.byte_offset, &tile_env)?;
        let lane_stride = 4 * bits;
        let lane_off = b.shl_u32(lane, b.const_u32(lane_stride.trailing_zeros()));
        let plane_base = b.add_base_u64(w_base, off64.into_u64(b));
        code_plane_bases.push(b.add_base_u64(plane_base, b.cvt_u32_to_u64(lane_off)));
    }
    let max_bits = code_planes
        .iter()
        .map(|&(_, _, bits)| bits)
        .max()
        .unwrap_or(4);
    let code_fits_u32 = const_k_lim.is_some_and(|k_val| {
        u64::from(k_val.div_ceil(64))
            .saturating_mul(128u64 * u64::from(max_bits))
            .saturating_add(1024)
            <= u64::from(u32::MAX)
    });

    // Hoist scale plane bases for `(row0, row1)` outside the K loop.
    let mma16_packets_per_sb = (256u64 / u64::from(row_layout.packet.group)).max(1);
    struct WarpTileScaleHoist<B: SimtBuilder> {
        base_r0: B::U64,
        base_r1: Option<B::U64>,
        row1_delta: u32,
        k_group_stride: u32,
        fits_u32: bool,
    }
    let mut scale_hoist: HashMap<usize, WarpTileScaleHoist<B>> = HashMap::new();
    for (rp_idx, plane) in row_layout.planes.iter().enumerate() {
        let (k_group_stride, paired_span) = match plane.content {
            RowPlaneContent::TileFactors { .. } if mma16_packets_per_sb == 1 => {
                let span = w_view.mma16_paired_tile_factor_span(rp_idx, 8, 1)?;
                let stride = span
                    .as_ref()
                    .map(|s| s.k_group_stride_bytes)
                    .unwrap_or_else(|| plane.bytes_per_group.saturating_mul(16));
                (stride, span)
            }
            RowPlaneContent::Groups { .. } => (plane.bytes_per_group, None),
            _ => continue,
        };
        let p_addr = w_view.resolve_tile_and_lane(
            AddrExpr64::Const(0),
            AddrExpr64::param(AddrParam::Row),
            AddrExpr64::Const(0),
            rp_idx,
        )?;
        let r0_env = SimtAddrEnv::new()
            .with_k(k_val64)
            .with_row(SimtVal64::U32(row0));
        let off0 = eval_addr_expr64(b, &p_addr.byte_offset, &r0_env)?;
        let base_r0 = b.add_base_u64(w_base, off0.into_u64(b));
        let (base_r1, row1_delta) = if let Some(ref span) = paired_span {
            (None, span.row_byte_deltas[1])
        } else {
            let r1_env = SimtAddrEnv::new()
                .with_k(k_val64)
                .with_row(SimtVal64::U32(row1));
            let off1 = eval_addr_expr64(b, &p_addr.byte_offset, &r1_env)?;
            (Some(b.add_base_u64(w_base, off1.into_u64(b))), 0u32)
        };
        let max_row_span = paired_span
            .as_ref()
            .map(|s| u64::from(s.readable_span_bytes))
            .unwrap_or_else(|| u64::from(plane.bytes_per_group) * 16);
        let fits_u32 = const_k_lim.is_some_and(|k_val| {
            u64::from(k_val.div_ceil(elems_per_block))
                .saturating_mul(u64::from(k_group_stride))
                .saturating_add(max_row_span)
                <= u64::from(u32::MAX)
        });
        scale_hoist.insert(
            rp_idx,
            WarpTileScaleHoist {
                base_r0,
                base_r1,
                row1_delta,
                k_group_stride,
                fits_u32,
            },
        );
    }

    let resolve_scale_hoisted = |b: &B,
                                 r_hi: usize,
                                 rp_idx: usize,
                                 blk: B::U32,
                                 in_share: u32|
     -> Option<(B::U64, B::U32)> {
        let h = scale_hoist.get(&rp_idx)?;
        let (base, row_delta) = if r_hi == 0 {
            (h.base_r0, 0u32)
        } else if let Some(b1) = h.base_r1 {
            (b1, 0u32)
        } else {
            (h.base_r0, h.row1_delta)
        };
        let const_off = row_delta.saturating_add(in_share);
        if h.fits_u32 {
            let blk_off = if h.k_group_stride.is_power_of_two() {
                b.shl_u32(blk, b.const_u32(h.k_group_stride.trailing_zeros()))
            } else {
                b.mul_u32(blk, b.const_u32(h.k_group_stride))
            };
            let off = if const_off == 0 {
                blk_off
            } else {
                b.add_u32(blk_off, b.const_u32(const_off))
            };
            Some((base, off))
        } else {
            let blk_base = b.add_base_u64(
                base,
                b.mul_wide_u32(blk, b.const_u32(h.k_group_stride)),
            );
            Some((blk_base, b.const_u32(const_off)))
        }
    };

    // Detect fast 16B v4 pair header (`q4k@mma16`, `q5k@mma16` TileFactors) and
    // fast quad i8 scale (`q6k@mma16` SuperF16SignedI8).
    #[derive(Clone, Copy)]
    enum FastPairHeader {
        SuperF16Packed6 { plane_idx: usize, scales_first: bool },
        HierarchicalPacked6 {
            plane_idx: usize,
            scales_first: bool,
            subtract_bias: bool,
        },
    }
    let fast_pair_hdr: Option<FastPairHeader> = if !row_layout.fp4_mma
        && w_origin_aligned_16b
        && num_sub == 8
        && subs_per_kblock == 2
        && mma16_packets_per_sb == 1
    {
        let match_16b = |d_off: u16, dm_off: u16, sc_off: u16| -> Option<(usize, bool)> {
            match (
                resolve_packed_rows_packet_offset(row_layout, d_off),
                resolve_packed_rows_packet_offset(row_layout, dm_off),
                resolve_packed_rows_packet_offset(row_layout, sc_off),
            ) {
                (Ok((p_d, 0)), Ok((p_dm, 2)), Ok((p_sc, 4)))
                    if p_d == p_dm
                        && p_d == p_sc
                        && row_layout.planes[p_d].bytes_per_group == 16
                        && matches!(
                            row_layout.planes[p_d].content,
                            RowPlaneContent::TileFactors { .. }
                        ) =>
                {
                    Some((p_d, false))
                }
                (Ok((p_d, 12)), Ok((p_dm, 14)), Ok((p_sc, 0)))
                    if p_d == p_dm
                        && p_d == p_sc
                        && row_layout.planes[p_d].bytes_per_group == 16
                        && matches!(
                            row_layout.planes[p_d].content,
                            RowPlaneContent::TileFactors { .. }
                        ) =>
                {
                    Some((p_d, true))
                }
                _ => None,
            }
        };
        match planes.scale_layout {
            ScaleLayout::SuperF16Packed6ScaleMin {
                d_offset,
                dmin_offset,
                scales_offset,
            } => match_16b(d_offset, dmin_offset, scales_offset).map(|(p, sf)| {
                FastPairHeader::SuperF16Packed6 {
                    plane_idx: p,
                    scales_first: sf,
                }
            }),
            ScaleLayout::HierarchicalPacked {
                scale_factor_offset,
                bias_factor_offset: Some(bias_off),
                factor_is_f32: false,
                factor_exponent: 0,
                coeff_offset,
                coeff_bits: 6,
                coeff_fields: 2,
                coeff_semantics: CoeffSemantics::Unsigned,
                subtract_bias,
                signed_bias_exponent: None,
            } => match_16b(scale_factor_offset, bias_off, coeff_offset).map(|(p, sf)| {
                FastPairHeader::HierarchicalPacked6 {
                    plane_idx: p,
                    scales_first: sf,
                    subtract_bias,
                }
            }),
            _ => None,
        }
    } else {
        None
    };

    struct FastQuadI8Scale {
        p_d: usize,
        in_d: u32,
        p_sc: usize,
        in_sc: u32,
        sc_align: [u32; 2],
    }
    let fast_quad_i8: Option<FastQuadI8Scale> =
        if !row_layout.fp4_mma && subs_per_kblock == 4 && elems_per_block >= 64 {
        let quad_offsets = match planes.scale_layout {
            ScaleLayout::SuperF16SignedI8 {
                d_offset,
                scales_offset,
            } => Some((d_offset, scales_offset)),
            ScaleLayout::HierarchicalPacked {
                scale_factor_offset,
                bias_factor_offset: None,
                factor_is_f32: false,
                factor_exponent: 0,
                coeff_offset,
                coeff_bits: 8,
                coeff_fields: 1,
                coeff_semantics: CoeffSemantics::SignedI8,
                signed_bias_exponent: None,
                ..
            } => Some((scale_factor_offset, coeff_offset)),
            _ => None,
        };
        if let Some((d_offset, scales_offset)) = quad_offsets {
            match (
                resolve_packed_rows_packet_offset(row_layout, d_offset),
                resolve_packed_rows_packet_offset(row_layout, scales_offset),
            ) {
                (Ok((p_d, in_d)), Ok((p_sc, in_sc)))
                    if scale_hoist.contains_key(&p_d) && scale_hoist.contains_key(&p_sc) =>
                {
                    let h_sc = &scale_hoist[&p_sc];
                    let sc_bpg = row_layout.planes[p_sc].bytes_per_group;
                    let (raw_a0, raw_a1) = if h_sc.base_r1.is_none() {
                        // Paired TileFactors: row0 steps by `2 * sc_bpg`, row1 is `row0 + row1_delta`.
                        let a0 = gcd_u32(
                            4,
                            gcd_u32(sc_bpg.saturating_mul(2), gcd_u32(h_sc.k_group_stride, in_sc)),
                        );
                        let a1 = gcd_u32(a0, h_sc.row1_delta);
                        (a0, a1)
                    } else {
                        let a = gcd_u32(4, gcd_u32(sc_bpg, in_sc));
                        (a, a)
                    };
                    let sc_align = if w_origin_aligned_16b {
                        [raw_a0, raw_a1]
                    } else {
                        [1, 1]
                    };
                    Some(FastQuadI8Scale {
                        p_d,
                        in_d,
                        p_sc,
                        in_sc,
                        sc_align,
                    })
                }
                _ => None,
            }
        } else {
            None
        }
    } else {
        None
    };

    let decode_scale_generic =
        |b: &B, r_hi: usize, blk: B::U32, sub: B::U32| -> Result<(B::F32, Option<B::F32>), String> {
            let col_r = if r_hi == 0 { row0 } else { row1 };
            decode_scale_and_bias(b, planes.scale_layout, sub, |pkt_off| {
                let (rp_idx, in_share) = resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                if let Some(pair) = resolve_scale_hoisted(b, r_hi, rp_idx, blk, in_share) {
                    return Ok(pair);
                }
                let addr = w_view.resolve_tile_and_lane(
                    AddrExpr64::Const(0),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::param(AddrParam::KGroup),
                    rp_idx,
                )?;
                let off_expr = addr
                    .byte_offset
                    .add(AddrExpr64::Const(u64::from(in_share)))
                    .simplify();
                let off64 = eval_addr_expr64(
                    b,
                    &off_expr,
                    &SimtAddrEnv::new()
                        .with_k(k_val64)
                        .with_row(SimtVal64::U32(col_r))
                        .with_k_group(SimtVal64::U32(blk)),
                )?;
                Ok(rebase_global_u64(b, w_base, off64))
            })
        };

    let has_bias = scale_layout_has_bias(planes.scale_layout);
    let is_signed_i8 = code_planes.len() == 1
        && code_planes[0].2 == 8
        && planes.code_semantics == CodeSemantics::SignedI8;
    let xor80 = is_signed_i8.then(|| b.const_u32(0x8080_8080));
    let total_bits = code_planes
        .iter()
        .map(|&(_, s, bits)| s + bits)
        .max()
        .unwrap_or(4);
    let total_mask = if total_bits >= 8 {
        0xFFu32
    } else {
        (1u32 << total_bits) - 1
    };

    let mut acc_r0 = Vec::with_capacity(tile_m);
    let mut acc_r1 = Vec::with_capacity(tile_m);
    for _ in 0..tile_m {
        acc_r0.push(b.alloc_f32(zero_f));
        acc_r1.push(b.alloc_f32(zero_f));
    }

    let full_k_blocks = if let Some(k_const) = const_k_lim {
        b.const_u32(k_const / 64)
    } else {
        b.shr_u32(k_lim, c6)
    };
    let k_step_u = b.const_u32(warps_per_tile);
    let access_mode = mapping.access_mode;

    let for_each_kblock_subblock =
        |b: &B,
         kb: B::U32,
         on_subblock: &mut dyn FnMut(
            &B,
            usize,
            &[B::F32],
            &[B::F32],
            &[Option<B::F32>],
            Option<[(B::U16, B::U32); 2]>,
        ) -> Result<(), String>|
         -> Result<(), String> {
        // 1. Issue ALL 100%-coalesced code plane loads upfront for this 64-col K-block.
        let mut plane_words: Vec<Vec<B::U32>> = Vec::with_capacity(code_planes.len());
        for (pi, &(_, _, bits)) in code_planes.iter().enumerate() {
            let k_blk_stride = 128 * bits;
            let (c_base, off) = if code_fits_u32 {
                let kb_off = b.shl_u32(kb, b.const_u32(k_blk_stride.trailing_zeros()));
                (code_plane_bases[pi], kb_off)
            } else {
                let kb_base = b.add_base_u64(
                    code_plane_bases[pi],
                    b.mul_wide_u32(kb, b.const_u32(k_blk_stride)),
                );
                (kb_base, zero_u)
            };
            let words = match bits {
                1 => vec![b.ld_global_u32_with_mode(c_base, off, access_mode)],
                2 => {
                    if w_origin_aligned_16b {
                        env.record_used_origin_aligned_16b(w_tensor);
                        b.ld_global_v2_u32_with_mode(c_base, off, access_mode)
                            .to_vec()
                    } else {
                        vec![
                            b.ld_global_u32_with_mode(c_base, off, access_mode),
                            b.ld_global_u32_with_mode(c_base, b.add_u32(off, c4), access_mode),
                        ]
                    }
                }
                4 => {
                    if w_origin_aligned_16b {
                        env.record_used_origin_aligned_16b(w_tensor);
                        b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(c_base, off, "w_origin_aligned_16b_4w"),
                            access_mode,
                        )
                        .to_vec()
                    } else {
                        (0..4u32)
                            .map(|w_i| {
                                let w_off = if w_i == 0 {
                                    off
                                } else {
                                    b.add_u32(off, b.const_u32(w_i * 4))
                                };
                                b.ld_global_u32_with_mode(c_base, w_off, access_mode)
                            })
                            .collect()
                    }
                }
                8 => {
                    let raw: Vec<B::U32> = if w_origin_aligned_16b {
                        env.record_used_origin_aligned_16b(w_tensor);
                        let v0 = b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(c_base, off, "w_origin_aligned_16b_8w_lo"),
                            access_mode,
                        );
                        let v1 = b.ld_global_v4_u32_with_mode(
                            crate::Window16B::verified(
                                c_base,
                                b.add_u32(off, b.const_u32(16)),
                                "w_origin_aligned_16b_8w_hi",
                            ),
                            access_mode,
                        );
                        vec![v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]]
                    } else {
                        (0..8u32)
                            .map(|w_i| {
                                let w_off = if w_i == 0 {
                                    off
                                } else {
                                    b.add_u32(off, b.const_u32(w_i * 4))
                                };
                                b.ld_global_u32_with_mode(c_base, w_off, access_mode)
                            })
                            .collect()
                    };
                    match xor80 {
                        Some(x80) => raw.into_iter().map(|w| b.xor_u32(w, x80)).collect(),
                        None => raw,
                    }
                }
                _ => unreachable!("checked before lower_contract_mma16_warp_tile"),
            };
            plane_words.push(words);
        }

        let load_quad_row =
            |b: &B, fq: &FastQuadI8Scale, r_hi: usize| -> Result<(B::U16, B::U32), String> {
                let blk = if elems_per_block == 64 {
                    kb
                } else {
                    b.shr_u32(kb, b.const_u32((elems_per_block / 64).trailing_zeros()))
                };
                let sub_base = if elems_per_block == 64 {
                    zero_u
                } else {
                    b.shl_u32(
                        b.and_u32(kb, b.const_u32(elems_per_block / 64 - 1)),
                        c2,
                    )
                };
                let (d_b, d_o) = resolve_scale_hoisted(b, r_hi, fq.p_d, blk, fq.in_d)
                    .ok_or_else(|| {
                        format!(
                            "missing hoisted super-scale plane {} for row half {r_hi}",
                            fq.p_d
                        )
                    })?;
                let (s_b, s_o) = resolve_scale_hoisted(b, r_hi, fq.p_sc, blk, fq.in_sc)
                    .ok_or_else(|| {
                        format!(
                            "missing hoisted sub-scale plane {} for row half {r_hi}",
                            fq.p_sc
                        )
                    })?;
                let s_off = if elems_per_block == 64 {
                    s_o
                } else {
                    b.add_u32(s_o, sub_base)
                };
                let row_sc_align = fq.sc_align[r_hi];
                if row_sc_align >= 2 {
                    env.record_used_origin_aligned_16b(w_tensor);
                }
                Ok(load_super_f16_signed_i8_quad_raw(
                    b,
                    d_b,
                    d_o,
                    s_b,
                    s_off,
                    row_sc_align,
                ))
            };

        let preloaded_quad_i8: Option<[(B::U16, B::U32); 2]> = if tile_m <= 4 {
            match fast_quad_i8.as_ref() {
                Some(fq) => Some([load_quad_row(b, fq, 0)?, load_quad_row(b, fq, 1)?]),
                None => None,
            }
        } else {
            None
        };

        let extract_slot = |words: &[B::U32],
                            bits: u32,
                            s: usize,
                            elem: usize,
                            r_hi_const: u32|
         -> B::U32 {
            let (w, base_bit) = match bits {
                1 => (words[0], (s as u32) * 8 + (elem as u32) * 2),
                2 => (words[s / 2], ((s % 2) as u32) * 16 + (elem as u32) * 4),
                4 => (words[s], (elem as u32) * 8),
                8 => (words[2 * s + (elem / 2)], ((elem % 2) as u32) * 16),
                _ => unreachable!("checked before lower_contract_mma16_warp_tile"),
            };
            let bit_pos = base_bit + r_hi_const * bits;
            if bit_pos == 0 {
                w
            } else {
                b.shr_u32(w, b.const_u32(bit_pos))
            }
        };

        let decode_q4 = |b: &B, s: usize, r_hi_const: u32| -> Result<[B::F32; 4], String> {
            let mut q4 = [zero_f; 4];
            if code_planes.len() == 1 {
                let bits = code_planes[0].2;
                let mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                let words = &plane_words[0];
                for elem in 0..4usize {
                    let shifted = extract_slot(words, bits, s, elem, r_hi_const);
                    q4[elem] = decode_swar_code_f32(
                        b,
                        planes.code_semantics,
                        shifted,
                        mask,
                        is_signed_i8,
                    )?;
                }
            } else {
                for elem in 0..4usize {
                    let mut raw_code: Option<B::U32> = None;
                    for (pi, &(_, shift, bits)) in code_planes.iter().enumerate() {
                        let shifted = extract_slot(&plane_words[pi], bits, s, elem, r_hi_const);
                        let p_mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                        let piece = b.and_u32(shifted, b.const_u32(p_mask));
                        let placed = if shift == 0 {
                            piece
                        } else {
                            b.shl_u32(piece, b.const_u32(shift))
                        };
                        raw_code = Some(match raw_code {
                            None => placed,
                            Some(prev) => b.or_u32(prev, placed),
                        });
                    }
                    q4[elem] = decode_swar_code_f32(
                        b,
                        planes.code_semantics,
                        raw_code.expect("non-empty code_planes"),
                        total_mask,
                        false,
                    )?;
                }
            }
            Ok(q4)
        };

        // Hoist `x_kb_ptr = base + (u64)x_kb_base * elem_bytes` ONCE per 64-K block
        // instead of repeating 64-bit `mul.wide` + `add.u64` on every `load_dense_2_f32`.
        let x_kb_base = b.add_u32(b.shl_u32(kb, c6), two_t);
        let x_kb_srcs: Vec<DenseRowSource<B>> = x_row_srcs
            .iter()
            .map(|&src| advance_dense_row_source(b, src, x_kb_base, x_dtype))
            .collect();

        // Stream sub-blocks one at a time and stream `mi in 0..tile_m` per step
        // so neither `x4s[tile_m]` nor `sb_dots[subs][tile_m]` stay live across
        // rows or sub-blocks. For `tile_m > 1`, `2 * tile_m >= 4` independent
        // FMA chains already saturate FMA latency, so single-acc `SubblockDot`
        // halves subblock accumulator register pressure.
        let single_sub_acc = tile_m > 1;
        for sb_local in 0..subs_per_kblock {
            let mut sub_dot_r0: Vec<SubblockDot<B>> = (0..tile_m)
                .map(|_| SubblockDot::new_with_width(b, single_sub_acc))
                .collect();
            let mut sub_dot_r1: Vec<SubblockDot<B>> = (0..tile_m)
                .map(|_| SubblockDot::new_with_width(b, single_sub_acc))
                .collect();
            let mut x_sums: Vec<SubblockXSum<B>> =
                (0..tile_m).map(|_| SubblockXSum::new(b, has_bias)).collect();

            for s_in_sub in 0..steps_per_sub {
                let s = sb_local * steps_per_sub + s_in_sub;
                let step_elem_off = (s * 16) as u32;
                let q4_r0 = decode_q4(b, s, 0)?;
                let q4_r1 = decode_q4(b, s, 1)?;
                for mi in 0..tile_m {
                    let x_lo = load_dense_2_f32_offset(
                        b,
                        x_kb_srcs[mi],
                        step_elem_off,
                        x_dtype,
                        x_aligned_16b,
                    )?;
                    let x_hi = load_dense_2_f32_offset(
                        b,
                        x_kb_srcs[mi],
                        step_elem_off + 8,
                        x_dtype,
                        x_aligned_16b,
                    )?;
                    let x4 = [x_lo[0], x_hi[0], x_lo[1], x_hi[1]];
                    x_sums[mi].add4(b, x4);
                    sub_dot_r0[mi].fma4(b, q4_r0, x4);
                    sub_dot_r1[mi].fma4(b, q4_r1, x4);
                }
            }

            let dot_r0: Vec<B::F32> = sub_dot_r0.iter().map(|d| d.sum(b)).collect();
            let dot_r1: Vec<B::F32> = sub_dot_r1.iter().map(|d| d.sum(b)).collect();
            let xs: Vec<Option<B::F32>> = x_sums.into_iter().map(|xs| xs.finish(b)).collect();
            on_subblock(b, sb_local, &dot_r0, &dot_r1, &xs, preloaded_quad_i8)?;
        }
        Ok(())
    };

    if let Some(hdr) = fast_pair_hdr {
        // Superblock-hoisted path (256-elem superblocks = 4 x 64-K blocks):
        // Load each row's 16B scale header ONCE per superblock (4x fewer v4.u32 loads),
        // decode each pair with compile-time `pair_in_blk in 0..4` (zero branches/selps),
        // and factor `d` / `dmin_signed` outside the 4 K-blocks (-28 fmul/superblock).
        let hp = match hdr {
            FastPairHeader::SuperF16Packed6 { plane_idx, .. }
            | FastPairHeader::HierarchicalPacked6 { plane_idx, .. } => plane_idx,
        };
        let (scales_first, subtract_bias) = match hdr {
            FastPairHeader::SuperF16Packed6 { scales_first, .. } => (scales_first, true),
            FastPairHeader::HierarchicalPacked6 {
                scales_first,
                subtract_bias,
                ..
            } => (scales_first, subtract_bias),
        };
        let full_superblocks = b.shr_u32(full_k_blocks, c2);
        let (eff_k_init, eff_k_step) = match env.split_reduce() {
            Some(sp)
                if sp.role == seismic_schedule::SplitReduceRole::Partial && sp.is_split() =>
            {
                let parts_u = eval_sym_expr_u32(b, &sp.partitions, env)?;
                (
                    b.add_u32(k_warp_id, b.mul_u32(b.ctaid_z(), k_step_u)),
                    b.mul_u32(b.const_u32(warps_per_tile), parts_u),
                )
            }
            _ => (k_warp_id, k_step_u),
        };
        b.for_loop_u32(eff_k_init, full_superblocks, eff_k_step, None, |b, blk| {
            env.record_used_origin_aligned_16b(w_tensor);
            let (base0, off0) = resolve_scale_hoisted(b, 0, hp, blk, 0).ok_or_else(|| {
                format!("missing hoisted fast-pair header plane {hp} for row half 0")
            })?;
            let (base1, off1) = resolve_scale_hoisted(b, 1, hp, blk, 0).ok_or_else(|| {
                format!("missing hoisted fast-pair header plane {hp} for row half 1")
            })?;
            let hdr_r0 = b.ld_global_v4_u32(
                crate::Window16B::verified(base0, off0, "quant_hdr_r0_16b"),
                false,
            );
            let hdr_r1 = b.ld_global_v4_u32(
                crate::Window16B::verified(base1, off1, "quant_hdr_r1_16b"),
                false,
            );
            let split_hdr = |h: [B::U32; 4]| {
                if scales_first {
                    (h[3], h[0], h[1], h[2])
                } else {
                    (h[0], h[1], h[2], h[3])
                }
            };
            let (sw0, sc0_r0, sc1_r0, sc2_r0) = split_hdr(hdr_r0);
            let (sw1, sc0_r1, sc1_r1, sc2_r1) = split_hdr(hdr_r1);

            let kb_base = b.shl_u32(blk, c2);
            if tile_m == 1 {
                let mut sb_sc_r0 = zero_f;
                let mut sb_mn_r0 = zero_f;
                let mut sb_sc_r1 = zero_f;
                let mut sb_mn_r1 = zero_f;

                for pair_i in 0..4u32 {
                    let kb = if pair_i == 0 {
                        kb_base
                    } else {
                        b.add_u32(kb_base, b.const_u32(pair_i))
                    };
                    let pair_r0 = match hdr {
                        FastPairHeader::SuperF16Packed6 { .. } => {
                            decode_super_f16_packed6_pair_const_raw(b, sc0_r0, sc1_r0, sc2_r0, pair_i)
                        }
                        FastPairHeader::HierarchicalPacked6 { .. } => {
                            decode_hierarchical_packed6_pair_const_raw(b, sc0_r0, sc1_r0, sc2_r0, pair_i)
                        }
                    };
                    let pair_r1 = match hdr {
                        FastPairHeader::SuperF16Packed6 { .. } => {
                            decode_super_f16_packed6_pair_const_raw(b, sc0_r1, sc1_r1, sc2_r1, pair_i)
                        }
                        FastPairHeader::HierarchicalPacked6 { .. } => {
                            decode_hierarchical_packed6_pair_const_raw(b, sc0_r1, sc1_r1, sc2_r1, pair_i)
                        }
                    };
                    for_each_kblock_subblock(b, kb, &mut |b, sb_local, dot_r0, dot_r1, xs, _| {
                        let (s_r0, m_r0) = if sb_local == 0 { pair_r0.0 } else { pair_r0.1 };
                        let (s_r1, m_r1) = if sb_local == 0 { pair_r1.0 } else { pair_r1.1 };
                        if pair_i == 0 && sb_local == 0 {
                            sb_sc_r0 = b.mul_f32(s_r0, dot_r0[0]);
                            sb_sc_r1 = b.mul_f32(s_r1, dot_r1[0]);
                            if let Some(x0) = xs[0] {
                                sb_mn_r0 = b.mul_f32(m_r0, x0);
                                sb_mn_r1 = b.mul_f32(m_r1, x0);
                            }
                        } else {
                            sb_sc_r0 = b.fma_f32(s_r0, dot_r0[0], sb_sc_r0);
                            sb_sc_r1 = b.fma_f32(s_r1, dot_r1[0], sb_sc_r1);
                            if let Some(x0) = xs[0] {
                                sb_mn_r0 = b.fma_f32(m_r0, x0, sb_mn_r0);
                                sb_mn_r1 = b.fma_f32(m_r1, x0, sb_mn_r1);
                            }
                        }
                        Ok(())
                    })?;
                }

                // Fold superblock `(d, dmin_signed)` ONCE per row across all 8 sub-blocks.
                for (sw, sb_sc_acc, sb_mn_acc, acc_vec) in [
                    (sw0, sb_sc_r0, sb_mn_r0, &acc_r0),
                    (sw1, sb_sc_r1, sb_mn_r1, &acc_r1),
                ] {
                    let [d, dmin] = b.unpack_f16x2_to_f32(sw);
                    let dmin_signed = if subtract_bias {
                        b.mul_f32(dmin, b.const_f32(-1.0))
                    } else {
                        dmin
                    };
                    let mut next = b.fma_f32(d, sb_sc_acc, acc_vec[0]);
                    if has_bias {
                        next = b.fma_f32(dmin_signed, sb_mn_acc, next);
                    }
                    b.assign_f32(acc_vec[0], next);
                }
            } else {
                // For `tile_m > 1`, fold `d * s` and `dmin_signed * m` directly into
                // `acc_r0/r1[mi]` per sub-block instead of keeping `4 * tile_m` extra
                // `sb_sc`/`sb_mn` registers live across all 4 K-blocks.
                let [d0, dmin0] = b.unpack_f16x2_to_f32(sw0);
                let [d1, dmin1] = b.unpack_f16x2_to_f32(sw1);
                let dmin0_signed = if subtract_bias {
                    b.mul_f32(dmin0, b.const_f32(-1.0))
                } else {
                    dmin0
                };
                let dmin1_signed = if subtract_bias {
                    b.mul_f32(dmin1, b.const_f32(-1.0))
                } else {
                    dmin1
                };
                for pair_i in 0..4u32 {
                    let kb = if pair_i == 0 {
                        kb_base
                    } else {
                        b.add_u32(kb_base, b.const_u32(pair_i))
                    };
                    let ((s0_r0, m0_r0), (s1_r0, m1_r0)) = match hdr {
                        FastPairHeader::SuperF16Packed6 { .. } => {
                            decode_super_f16_packed6_pair_const_raw(b, sc0_r0, sc1_r0, sc2_r0, pair_i)
                        }
                        FastPairHeader::HierarchicalPacked6 { .. } => {
                            decode_hierarchical_packed6_pair_const_raw(b, sc0_r0, sc1_r0, sc2_r0, pair_i)
                        }
                    };
                    let ((s0_r1, m0_r1), (s1_r1, m1_r1)) = match hdr {
                        FastPairHeader::SuperF16Packed6 { .. } => {
                            decode_super_f16_packed6_pair_const_raw(b, sc0_r1, sc1_r1, sc2_r1, pair_i)
                        }
                        FastPairHeader::HierarchicalPacked6 { .. } => {
                            decode_hierarchical_packed6_pair_const_raw(b, sc0_r1, sc1_r1, sc2_r1, pair_i)
                        }
                    };
                    let ds_r0 = [b.mul_f32(d0, s0_r0), b.mul_f32(d0, s1_r0)];
                    let dm_r0 = [b.mul_f32(dmin0_signed, m0_r0), b.mul_f32(dmin0_signed, m1_r0)];
                    let ds_r1 = [b.mul_f32(d1, s0_r1), b.mul_f32(d1, s1_r1)];
                    let dm_r1 = [b.mul_f32(dmin1_signed, m0_r1), b.mul_f32(dmin1_signed, m1_r1)];
                    for_each_kblock_subblock(b, kb, &mut |b, sb_local, dot_r0, dot_r1, xs, _| {
                        for mi in 0..tile_m {
                            let mut next0 = b.fma_f32(ds_r0[sb_local], dot_r0[mi], acc_r0[mi]);
                            let mut next1 = b.fma_f32(ds_r1[sb_local], dot_r1[mi], acc_r1[mi]);
                            if let Some(x0) = xs[mi] {
                                next0 = b.fma_f32(dm_r0[sb_local], x0, next0);
                                next1 = b.fma_f32(dm_r1[sb_local], x0, next1);
                            }
                            b.assign_f32(acc_r0[mi], next0);
                            b.assign_f32(acc_r1[mi], next1);
                        }
                        Ok(())
                    })?;
                }
            }
            Ok(())
        })?;

        // Handle any remaining 1..3 K-blocks if `full_k_blocks` is not a multiple of 4.
        let needs_sb_tail = const_k_lim.is_none_or(|k_const| (k_const / 64) % 4 != 0);
        if needs_sb_tail {
            let tail_kb_start = b.shl_u32(full_superblocks, c2);
            b.for_loop_u32(
                b.add_u32(tail_kb_start, eff_k_init),
                full_k_blocks,
                eff_k_step,
                None,
                |b, kb| {
                    let blk = b.shr_u32(kb, c2);
                    let pair_in_blk = b.and_u32(kb, b.const_u32(3));
                    env.record_used_origin_aligned_16b(w_tensor);
                    let (base0, off0) =
                        resolve_scale_hoisted(b, 0, hp, blk, 0).ok_or_else(|| {
                            format!(
                                "missing hoisted fast-pair header plane {hp} for row half 0"
                            )
                        })?;
                    let (base1, off1) =
                        resolve_scale_hoisted(b, 1, hp, blk, 0).ok_or_else(|| {
                            format!(
                                "missing hoisted fast-pair header plane {hp} for row half 1"
                            )
                        })?;
                    let hdr_r0 = b.ld_global_v4_u32(
                        crate::Window16B::verified(base0, off0, "quant_hdr_r0_16b"),
                        false,
                    );
                    let hdr_r1 = b.ld_global_v4_u32(
                        crate::Window16B::verified(base1, off1, "quant_hdr_r1_16b"),
                        false,
                    );
                    let decode_pair = |b: &B, hdr_words: [B::U32; 4]| match hdr {
                        FastPairHeader::SuperF16Packed6 { scales_first, .. } => {
                            decode_super_f16_packed6_pair_words(
                                b,
                                hdr_words,
                                pair_in_blk,
                                scales_first,
                            )
                        }
                        FastPairHeader::HierarchicalPacked6 {
                            scales_first,
                            subtract_bias,
                            ..
                        } => decode_hierarchical_packed6_pair_words(
                            b,
                            hdr_words,
                            pair_in_blk,
                            scales_first,
                            subtract_bias,
                        ),
                    };
                    let pair_r0 = decode_pair(b, hdr_r0);
                    let pair_r1 = decode_pair(b, hdr_r1);
                    for_each_kblock_subblock(b, kb, &mut |b, sb_local, dot_r0, dot_r1, xs, _| {
                        let (s_r0, b_r0) = if sb_local == 0 { pair_r0.0 } else { pair_r0.1 };
                        let (s_r1, b_r1) = if sb_local == 0 { pair_r1.0 } else { pair_r1.1 };
                        for mi in 0..tile_m {
                            let mut next0 = b.fma_f32(s_r0, dot_r0[mi], acc_r0[mi]);
                            if let (Some(bf0), Some(x0)) = (b_r0, xs[mi]) {
                                next0 = b.fma_f32(bf0, x0, next0);
                            }
                            b.assign_f32(acc_r0[mi], next0);
                            let mut next1 = b.fma_f32(s_r1, dot_r1[mi], acc_r1[mi]);
                            if let (Some(bf1), Some(x0)) = (b_r1, xs[mi]) {
                                next1 = b.fma_f32(bf1, x0, next1);
                            }
                            b.assign_f32(acc_r1[mi], next1);
                        }
                        Ok(())
                    })
                },
            )?;
        }
    } else {
        let (eff_k_init, eff_k_step) = match env.split_reduce() {
            Some(sp)
                if sp.role == seismic_schedule::SplitReduceRole::Partial && sp.is_split() =>
            {
                let parts_u = eval_sym_expr_u32(b, &sp.partitions, env)?;
                (
                    b.add_u32(k_warp_id, b.mul_u32(b.ctaid_z(), k_step_u)),
                    b.mul_u32(b.const_u32(warps_per_tile), parts_u),
                )
            }
            _ => (k_warp_id, k_step_u),
        };
        b.for_loop_u32(eff_k_init, full_k_blocks, eff_k_step, None, |b, kb| {
            // Stream sub-blocks directly into `acc_r0/r1` without buffering all
            // `subs_per_kblock * tile_m` dot products simultaneously.
            if let Some(ref fq) = fast_quad_i8 {
                let load_quad_row = |b: &B, r_hi: usize| -> Result<(B::U16, B::U32), String> {
                    let blk = if elems_per_block == 64 {
                        kb
                    } else {
                        b.shr_u32(kb, b.const_u32((elems_per_block / 64).trailing_zeros()))
                    };
                    let sub_base = if elems_per_block == 64 {
                        zero_u
                    } else {
                        b.shl_u32(
                            b.and_u32(kb, b.const_u32(elems_per_block / 64 - 1)),
                            c2,
                        )
                    };
                    let (d_b, d_o) = resolve_scale_hoisted(b, r_hi, fq.p_d, blk, fq.in_d)
                        .ok_or_else(|| {
                            format!(
                                "missing hoisted super-scale plane {} for row half {r_hi}",
                                fq.p_d
                            )
                        })?;
                    let (s_b, s_o) = resolve_scale_hoisted(b, r_hi, fq.p_sc, blk, fq.in_sc)
                        .ok_or_else(|| {
                            format!(
                                "missing hoisted sub-scale plane {} for row half {r_hi}",
                                fq.p_sc
                            )
                        })?;
                    let s_off = if elems_per_block == 64 {
                        s_o
                    } else {
                        b.add_u32(s_o, sub_base)
                    };
                    let row_sc_align = fq.sc_align[r_hi];
                    if row_sc_align >= 2 {
                        env.record_used_origin_aligned_16b(w_tensor);
                    }
                    Ok(load_super_f16_signed_i8_quad_raw(
                        b,
                        d_b,
                        d_o,
                        s_b,
                        s_off,
                        row_sc_align,
                    ))
                };
                let mut decoded_quad: Option<[(B::F32, [B::F32; 4]); 2]> = None;
                for_each_kblock_subblock(
                    b,
                    kb,
                    &mut |b, sb_local, dot_r0, dot_r1, _xs, preloaded_quad_i8| {
                        let quad = match decoded_quad {
                            Some(q) => q,
                            None => {
                                let raw_pair = match preloaded_quad_i8 {
                                    Some(p) => p,
                                    None => [load_quad_row(b, 0)?, load_quad_row(b, 1)?],
                                };
                                let q = [
                                    decode_super_f16_signed_i8_quad_raw(
                                        b,
                                        raw_pair[0].0,
                                        raw_pair[0].1,
                                    ),
                                    decode_super_f16_signed_i8_quad_raw(
                                        b,
                                        raw_pair[1].0,
                                        raw_pair[1].1,
                                    ),
                                ];
                                decoded_quad = Some(q);
                                q
                            }
                        };
                        let eff_r0 = b.mul_f32(quad[0].0, quad[0].1[sb_local]);
                        let eff_r1 = b.mul_f32(quad[1].0, quad[1].1[sb_local]);
                        for mi in 0..tile_m {
                            b.assign_f32(acc_r0[mi], b.fma_f32(eff_r0, dot_r0[mi], acc_r0[mi]));
                            b.assign_f32(acc_r1[mi], b.fma_f32(eff_r1, dot_r1[mi], acc_r1[mi]));
                        }
                        Ok(())
                    },
                )?;
            } else if row_layout.fp4_mma {
                // Coalesced 512B/warp `v4.u32` `fp4_mma` (`m16n8k64` B-fragment) path:
                // Each lane `4*g_row + t` loads 4 sequential 32-bit words (`words[0..4]`):
                //   words[0] -> row0, c = t*8 + 0..8
                //   words[1] -> row1, c = t*8 + 0..8
                //   words[2] -> row0, c = 32 + t*8 + 0..8
                //   words[3] -> row1, c = 32 + t*8 + 0..8
                let k_blk_stride = 512u32;
                let (c_base, off) = if code_fits_u32 {
                    let kb_off = b.shl_u32(kb, b.const_u32(9));
                    (code_plane_bases[0], kb_off)
                } else {
                    let kb_base = b.add_base_u64(
                        code_plane_bases[0],
                        b.mul_wide_u32(kb, b.const_u32(k_blk_stride)),
                    );
                    (kb_base, zero_u)
                };
                let words = if w_origin_aligned_16b {
                    env.record_used_origin_aligned_16b(w_tensor);
                    b.ld_global_v4_u32_with_mode(
                        crate::Window16B::verified(c_base, off, "quant_c_base_16b"),
                        access_mode,
                    )
                } else {
                    [
                        b.ld_global_u32_with_mode(c_base, off, access_mode),
                        b.ld_global_u32_with_mode(c_base, b.add_u32(off, c4), access_mode),
                        b.ld_global_u32_with_mode(c_base, b.add_u32(off, b.const_u32(8)), access_mode),
                        b.ld_global_u32_with_mode(c_base, b.add_u32(off, b.const_u32(12)), access_mode),
                    ]
                };
                let x_kb_base = b.add_u32(b.shl_u32(kb, c6), b.shl_u32(t, b.const_u32(3)));
                let x_kb_srcs: Vec<DenseRowSource<B>> = x_row_srcs
                    .iter()
                    .map(|&src| advance_dense_row_source(b, src, x_kb_base, x_dtype))
                    .collect();
                let single_sub_acc = tile_m > 1;
                let t_half = b.shr_u32(t, one_u);
                let sub_global_base = b.shl_u32(kb, b.const_u32(subs_per_kblock_shift));
                for c_half in 0..2usize {
                    let w_r0 = words[2 * c_half];
                    let w_r1 = words[2 * c_half + 1];
                    let mut sub_dot_r0: Vec<SubblockDot<B>> = (0..tile_m)
                        .map(|_| SubblockDot::new_with_width(b, single_sub_acc))
                        .collect();
                    let mut sub_dot_r1: Vec<SubblockDot<B>> = (0..tile_m)
                        .map(|_| SubblockDot::new_with_width(b, single_sub_acc))
                        .collect();
                    let mut x_sums: Vec<SubblockXSum<B>> =
                        (0..tile_m).map(|_| SubblockXSum::new(b, has_bias)).collect();
                    for j4 in [0usize, 4usize] {
                        let base_bit = (j4 as u32) * 4;
                        let q4_r0 = decode_4_seq_from_word(
                            b,
                            w_r0,
                            base_bit,
                            4,
                            planes.code_semantics,
                            false,
                        )?;
                        let q4_r1 = decode_4_seq_from_word(
                            b,
                            w_r1,
                            base_bit,
                            4,
                            planes.code_semantics,
                            false,
                        )?;
                        let elem_off = (c_half * 32 + j4) as u32;
                        for mi in 0..tile_m {
                            let x_lo = load_dense_2_f32_offset(
                                b,
                                x_kb_srcs[mi],
                                elem_off,
                                x_dtype,
                                x_aligned_16b,
                            )?;
                            let x_hi = load_dense_2_f32_offset(
                                b,
                                x_kb_srcs[mi],
                                elem_off + 2,
                                x_dtype,
                                x_aligned_16b,
                            )?;
                            let x4 = [x_lo[0], x_lo[1], x_hi[0], x_hi[1]];
                            x_sums[mi].add4(b, x4);
                            sub_dot_r0[mi].fma4(b, q4_r0, x4);
                            sub_dot_r1[mi].fma4(b, q4_r1, x4);
                        }
                    }
                    let dot_r0: Vec<B::F32> = sub_dot_r0.iter().map(|d| d.sum(b)).collect();
                    let dot_r1: Vec<B::F32> = sub_dot_r1.iter().map(|d| d.sum(b)).collect();
                    let xs: Vec<Option<B::F32>> = x_sums.into_iter().map(|xs| xs.finish(b)).collect();
                    let sub_in_kb = if group_elems == 16 {
                        if c_half == 0 {
                            t_half
                        } else {
                            b.add_u32(c2, t_half)
                        }
                    } else {
                        b.const_u32(c_half as u32)
                    };
                    let sub_global = b.add_u32(sub_global_base, sub_in_kb);
                    let blk = if num_sub == 1 {
                        sub_global
                    } else {
                        b.shr_u32(sub_global, b.const_u32(num_sub.trailing_zeros()))
                    };
                    let sub = if num_sub == 1 {
                        zero_u
                    } else {
                        b.and_u32(sub_global, b.const_u32(num_sub - 1))
                    };
                    for (r_hi, dot_row, acc_vec) in [
                        (0usize, &dot_r0, &acc_r0),
                        (1usize, &dot_r1, &acc_r1),
                    ] {
                        let (sc, bias) = decode_scale_generic(b, r_hi, blk, sub)?;
                        for mi in 0..tile_m {
                            let mut next = b.fma_f32(sc, dot_row[mi], acc_vec[mi]);
                            if let (Some(bf), Some(x0)) = (bias, xs[mi]) {
                                next = b.fma_f32(bf, x0, next);
                            }
                            b.assign_f32(acc_vec[mi], next);
                        }
                    }
                }
            } else {
                let sub_global_base = b.shl_u32(kb, b.const_u32(subs_per_kblock_shift));
                for_each_kblock_subblock(b, kb, &mut |b, sb_local, dot_r0, dot_r1, xs, _| {
                    let sub_global = if sb_local == 0 {
                        sub_global_base
                    } else {
                        b.add_u32(sub_global_base, b.const_u32(sb_local as u32))
                    };
                    let blk = if num_sub == 1 {
                        sub_global
                    } else {
                        b.shr_u32(sub_global, b.const_u32(num_sub.trailing_zeros()))
                    };
                    let sub = if num_sub == 1 {
                        zero_u
                    } else {
                        b.and_u32(sub_global, b.const_u32(num_sub - 1))
                    };
                    for (r_hi, dot_row, acc_vec) in [
                        (0usize, dot_r0, &acc_r0),
                        (1usize, dot_r1, &acc_r1),
                    ] {
                        let (sc, bias) = decode_scale_generic(b, r_hi, blk, sub)?;
                        for mi in 0..tile_m {
                            let mut next = b.fma_f32(sc, dot_row[mi], acc_vec[mi]);
                            if let (Some(bf), Some(x0)) = (bias, xs[mi]) {
                                next = b.fma_f32(bf, x0, next);
                            }
                            b.assign_f32(acc_vec[mi], next);
                        }
                    }
                    Ok(())
                })?;
            }
            Ok(())
        })?;
    }

    // Guarded scalar tail when `K % 64 != 0` (executed only by `k_warp_id == 0`
    // and, under Split-K, ONLY by the final partition `ctaid_z == split_k - 1`
    // so the tail is accumulated exactly once instead of `split_k` times;
    // each `t in 0..4` strides by 4 over `[full_k_blocks * 64, k_lim)` so the
    // intra-quad reduction sums all tail elements cleanly).
    let needs_k64_tail = const_k_lim.is_none_or(|k_const| k_const % 64 != 0);
    if needs_k64_tail {
        let k_tail_start = b.shl_u32(full_k_blocks, c6);
        let tail_owner = match env.split_reduce() {
            Some(sr) if sr.is_split() => {
                let parts_u = eval_sym_expr_u32(b, &sr.partitions, env)?;
                b.and_pred(
                    b.cmp_u32(SimtCmp::Eq, k_warp_id, zero_u),
                    b.cmp_u32(SimtCmp::Eq, b.ctaid_z(), b.sub_u32(parts_u, b.const_u32(1))),
                )
            }
            _ => b.cmp_u32(SimtCmp::Eq, k_warp_id, zero_u),
        };
        let run_tail = b.and_pred(
            tail_owner,
            b.cmp_u32(SimtCmp::Lt, k_tail_start, k_lim),
        );
        b.if_else(
            run_tail,
            |b| {
                super::coop_primitives::strided_for_loop_u32(
                    b,
                    k_tail_start,
                    k_lim,
                    &SymExpr::Const(1),
                    b.const_u32(1),
                    t,
                    4,
                    None,
                    |b, k_idx| {
                    let sub_g = b.shr_u32(k_idx, b.const_u32(group_elems.trailing_zeros()));
                    let blk = if num_sub == 1 {
                        sub_g
                    } else {
                        b.shr_u32(sub_g, b.const_u32(num_sub.trailing_zeros()))
                    };
                    let sub = if num_sub == 1 {
                        zero_u
                    } else {
                        b.and_u32(sub_g, b.const_u32(num_sub - 1))
                    };
                    let mut xs = Vec::with_capacity(tile_m);
                    for mi in 0..tile_m {
                        xs.push(load_dense_elem_f32(b, x_row_srcs[mi], k_idx, x_dtype, false)?);
                    }
                    for (r_hi, col_r) in [(0usize, row0), (1usize, row1)] {
                        let (scale, bias) = decode_scale_generic(b, r_hi, blk, sub)?;
                        let mut raw_code: Option<B::U32> = None;
                        let code_env = SimtAddrEnv::new()
                            .with_k(k_val64)
                            .with_row(SimtVal64::U32(col_r))
                            .with_col_k(SimtVal64::U32(k_idx));
                        for &(cp_idx, shift, bits) in code_planes {
                            let (addr, bit_shift_expr) = w_view.resolve_code_element(
                                AddrExpr64::Const(0),
                                AddrExpr64::param(AddrParam::Row),
                                AddrExpr64::param(AddrParam::ColK),
                                cp_idx,
                            )?;
                            let off64 = eval_addr_expr64(b, &addr.byte_offset, &code_env)?;
                            let bit_shift =
                                eval_addr_expr64(b, &bit_shift_expr, &code_env)?.low_u32(b);
                            let (c_base, c_off) = rebase_global_u64(b, w_base, off64);
                            let byte = b.ld_global_u8(c_base, c_off);
                            let mask = if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                            let piece = b.and_u32(b.shr_u32(byte, bit_shift), b.const_u32(mask));
                            let placed = if shift == 0 {
                                piece
                            } else {
                                b.shl_u32(piece, b.const_u32(shift))
                            };
                            raw_code = Some(match raw_code {
                                None => placed,
                                Some(prev) => b.or_u32(prev, placed),
                            });
                        }
                        let q = decode_code_f32(
                            b,
                            planes.code_semantics,
                            raw_code.expect("non-empty code_planes"),
                        )?;
                        let acc_vec = if r_hi == 0 { &acc_r0 } else { &acc_r1 };
                        for mi in 0..tile_m {
                            let val = match bias {
                                Some(bf) => b.fma_f32(scale, b.mul_f32(q, xs[mi]), b.mul_f32(bf, xs[mi])),
                                None => b.mul_f32(b.mul_f32(scale, q), xs[mi]),
                            };
                            b.assign_f32(acc_vec[mi], b.add_f32(acc_vec[mi], val));
                        }
                    }
                    Ok(())
                })
            },
            |_| Ok(()),
        )?;
    }

    // 3. Intra-quad reduction (2 shuffles per row) + either pure intra-subgroup
    //    shuffle gather (0 B SMEM, 0 CTA barriers when `warps_per_tile == 1`) or
    //    tiny SMEM cross-warp combine (`tile_m * warps_per_cta * 64` B, 1 barrier).
    let sg = SubgroupGeom::new(mapping.subgroup_size);
    let mut quad_r0 = Vec::with_capacity(tile_m);
    let mut quad_r1 = Vec::with_capacity(tile_m);
    for mi in 0..tile_m {
        quad_r0.push(sg.reduce_xor(b, acc_r0[mi], 4));
        quad_r1.push(sg.reduce_xor(b, acc_r1[mi], 4));
    }

    // Reconstruct the exact `row_sums[mi * rows_per_warp + r]` expected by
    // `MultiRowWarpMapping` (`map_lane == 0` of each `mapping.subgroup_size`
    // subgroup owns `col_indices[r]`, supporting both `sg = 32` and RDNA3 `sg = 64`).
    let map_lane = if mapping.subgroup_size == 32 {
        lane
    } else {
        sg.lane_id(b, tid)
    };
    let rows_per_warp = mapping.rows_per_warp as usize;
    let needs_smem = seismic_schedule::planner::mma16_warp_tile_reduce_needs_smem(
        mapping.tile_n,
        block_dim_x,
        mapping.row_layout,
    );
    let row_sums = if !needs_smem {
        // Single warp per 16-row tile (`warps_per_tile == 1`): every row owned
        // by this subgroup (`subgroup_size / 32` consecutive 16-row tiles)
        // already lives inside this subgroup's `quad_r0` / `quad_r1` registers.
        let mut sums = Vec::with_capacity(tile_m * rows_per_warp);
        for mi in 0..tile_m {
            for r in 0..rows_per_warp {
                let sub_w = (r / 16) as u32;
                let r_in_tile = (r % 16) as u32;
                let src_lane = b.const_u32(sub_w * 32 + (r_in_tile % 8) * 4);
                let val = if r_in_tile < 8 {
                    quad_r0[mi]
                } else {
                    quad_r1[mi]
                };
                sums.push(b.shfl_idx_f32(val, src_lane));
            }
        }
        sums
    } else {
        let map_warp_id = if mapping.subgroup_size == 32 {
            warp_id
        } else {
            sg.subgroup_id(b, tid)
        };
        let smem_bytes = seismic_schedule::planner::mma16_warp_tile_reduce_smem_bytes(
            tile_m as u32,
            warps_per_cta * 32,
            32,
        );
        let reqs = [seismic_schedule::scratch::LocalTempRequest {
            id: "mma16_tile_reduce".to_string(),
            owner_origin: "contract_quantized_mma16_tile_reduce_multi_row".to_string(),
            scope: ValueReplicationScope::Cta,
            elem_bytes: 4,
            extents: vec![SymExpr::Const(i64::from((smem_bytes / 4).max(1)))],
            align_bytes: 4,
            live_interval: (0, 0),
            participant: seismic_schedule::scratch::ParticipantKind::CrossLaneCollective,
            phase_deps: vec![0],
        }];
        let solved = seismic_schedule::scratch::solve_launch_local_layout(
            &reqs,
            smem_bytes.max(4),
            &|_| None,
        )?;
        let mut reduce_arena =
            env.open_planned_smem_arena(b, &solved.layout, &solved.derived_fences)?;
        let reduce_slot = reduce_arena.take_slot_by_id("mma16_tile_reduce")?;
        reduce_arena.begin_write(&reduce_slot, 0)?;
        let smem = reduce_arena.slot_addr_for_write(
            &reduce_slot,
            crate::SlotOffset::Static { byte_offset: 0 },
            4,
            4,
        )?;
        let is_t0 = b.cmp_u32(SimtCmp::Eq, t, zero_u);
        b.if_else(
            is_t0,
            |b| {
                let warp_base = b.shl_u32(warp_id, c4);
                let row_slot0 = b.add_u32(warp_base, g_row);
                for mi in 0..tile_m {
                    let mi_base = if mi == 0 {
                        row_slot0
                    } else {
                        b.add_u32(row_slot0, b.const_u32((mi as u32) * warps_per_cta * 16))
                    };
                    let off0 = b.add_u32(smem, b.shl_u32(mi_base, c2));
                    let off1 = b.add_u32(off0, b.const_u32(8 * 4));
                    b.st_shared_f32(off0, quad_r0[mi]);
                    b.st_shared_f32(off1, quad_r1[mi]);
                }
                Ok(())
            },
            |_| Ok(()),
        )?;
        reduce_arena.finish_write(&reduce_slot)?;
        let reduce_tok = reduce_arena
            .handoff_phase(&[&reduce_slot], 0, 0)?
            .pop()
            .expect("mma16_tile_reduce phase token");
        let smem = reduce_arena.slot_addr_for_read(
            &reduce_slot,
            &reduce_tok,
            crate::SlotOffset::Static { byte_offset: 0 },
            4,
            4,
        )?;

        let local_cta_rows: Vec<B::U32> = match mapping.row_layout {
            seismic_schedule::WarpRowLayout::Contiguous => {
                let base = b.mul_u32(map_warp_id, b.const_u32(mapping.rows_per_warp));
                (0..rows_per_warp)
                    .map(|r| {
                        if r == 0 {
                            base
                        } else {
                            b.add_u32(base, b.const_u32(r as u32))
                        }
                    })
                    .collect()
            }
            seismic_schedule::WarpRowLayout::PairedHalfTile { half_tile } => {
                let pairs = (mapping.rows_per_warp / 2) as usize;
                let base = b.mul_u32(map_warp_id, b.const_u32(pairs as u32));
                let mut v = Vec::with_capacity(rows_per_warp);
                for p in 0..pairs {
                    v.push(if p == 0 {
                        base
                    } else {
                        b.add_u32(base, b.const_u32(p as u32))
                    });
                }
                for p in 0..pairs {
                    v.push(b.add_u32(base, b.const_u32(half_tile + p as u32)));
                }
                v
            }
            seismic_schedule::WarpRowLayout::LanePerRow
            | seismic_schedule::WarpRowLayout::LanePerRowQ8 => {
                return Err(
                    "Layout::Mma16 warp-tile path does not support WarpRowLayout::LanePerRow"
                        .to_string(),
                );
            }
        };

        let mut sums = Vec::with_capacity(tile_m * rows_per_warp);
        for mi in 0..tile_m {
            let mi_slot_off = (mi as u32) * warps_per_cta * 16;
            for &local_row in &local_cta_rows {
                let (w_start_slot, row_in_tile) = if tiles_per_cta == 1 {
                    (zero_u, local_row)
                } else {
                    let t_idx = b.shr_u32(local_row, c4);
                    let r_in_t = b.and_u32(local_row, b.const_u32(15));
                    (
                        b.mul_u32(t_idx, b.const_u32(warps_per_tile * 16)),
                        r_in_t,
                    )
                };
                let first_slot = b.add_u32(w_start_slot, row_in_tile);
                let first_slot = if mi == 0 {
                    first_slot
                } else {
                    b.add_u32(first_slot, b.const_u32(mi_slot_off))
                };
                let first_off = b.add_u32(smem, b.shl_u32(first_slot, c2));
                let mut total = b.ld_shared_f32(first_off);
                for w in 1..warps_per_tile {
                    let w_off = b.add_u32(first_off, b.const_u32(w * 16 * 4));
                    total = b.add_f32(total, b.ld_shared_f32(w_off));
                }
                sums.push(total);
            }
        }
        sums
    };

    let is_lane0 = b.cmp_u32(SimtCmp::Eq, map_lane, zero_u);
    emit_multi_row_warp_outputs(
        b,
        node,
        row_sums,
        col_indices,
        m_rows,
        m_lim,
        n_lim,
        out_dest,
        Some(is_lane0),
        env,
    )
}

pub(super) fn lower_contract_quantized<B: SimtBuilder>(
    b: &B,
    node: &ScheduledNode,
    w_tensor: TensorId,
    x_tensor: TensorId,
    recipe: &ExecutableOperandRecipe,
    x_dtype: DType,
    streaming_loads: bool,
    env: &LowerEnv<'_, B>,
) -> Result<(), String> {
    let format = recipe.format();
    let planes = format.planes().ok_or_else(|| {
        format!(
            "lower_contract_quantized requires BlockPlaneLayout for format '{}'",
            format.name()
        )
    })?;

    let elems_per_block = format.elems_per_block();
    let bytes_per_block = format.bytes_per_block();
    let group_elems = u32::from(planes.group_elems);
    if !elems_per_block.is_power_of_two()
        || !group_elems.is_power_of_two()
        || group_elems == 0
        || elems_per_block < group_elems
    {
        return Err(format!(
            "format '{}' has unsupported block/group geometry ({elems_per_block}/{group_elems})",
            format.name()
        ));
    }
    let num_sub = elems_per_block / group_elems;
    let num_sub_shift = num_sub.trailing_zeros();
    let group_shift = group_elems.trailing_zeros();

    let tid = b.tid_x();
    let cta_x = env.contract_col_coord().unwrap_or_else(|| b.ctaid_x());
    let row = env.contract_row_coord().unwrap_or_else(|| b.ctaid_y());
    let block_dim_x = env.block_dim_x(b);
    let multi_row_warp_mapping = env.state.borrow().multi_row_warp_mapping.clone();
    let mut w_base = env.buf_base(b, w_tensor)?;
    let mut w_origin_aligned_16b = super::contract_pipeline::tensor_base_aligned_16b(env, w_tensor);

    let offsets = resolve_contract_operand_offsets(b, node, w_tensor, x_tensor, env)?;
    // Formed contractions carry a local, observable-specific decision.
    // An unrelated kernel policy cannot rewrite a selected wide recipe.
    let selected_dot = node.contract_operands()?[0].1.view() == seismic_operand::OperandView::QuantizeActivationI8;
    let dot_admission = if selected_dot {
        if !format.supports_subwarp_q8_dot() || !supports_gpu_signed_dp4a_subwarp(b)
            || env.ctx.policy.precision.is_exact()
        {
            return Err("selected subwarp Q8 dot lacks activation, packet or device admission".into());
        }
        super::QuantAccumulationAdmission::QuantizedActI8
    } else if node.contraction_map().is_some() {
        super::QuantAccumulationAdmission::WideF32
    } else {
        env.ctx.effective_quant_accum_admission()
    };
    let admit_dot = dot_admission.admits_i8_activation_quant(&env.ctx.policy.precision);
    let q8 = multi_row_warp_mapping.as_ref().is_some_and(|m|
        m.row_layout == seismic_schedule::WarpRowLayout::LanePerRowQ8);
    let panel = multi_row_warp_mapping.as_ref().is_some_and(|m| m.row_layout.is_lane_per_row())
        && matches!(node.mapping, ExecutionMapping::CpuSimd { .. })
        && matches!(format.kind(), RepresentationKind::PackedRows(_))
        && matches!(x_dtype, DType::F32 | DType::BF16 | DType::F16)
        && env.split_reduce().is_none()
        && (offsets.w_batch_elem_off.is_none() || offsets.w_batched_rank3_group.is_some())
        && offsets.x_col_base.is_none() && node.contraction_map().is_some();
    if q8 && (!panel || env.ctx.policy.precision.is_exact()) {
        return Err("CPU Q8 requires a selected, precision-admitted F32/BF16/F16 packed panel".into());
    }
    if (offsets.w_col_base.is_some() && !panel)
        || (offsets.w_batch_elem_off.is_some() && offsets.w_batched_rank3_group.is_none())
    {
        return Err(format!(
            "quantized contraction on {w_tensor:?} does not yet support non-zero weight column/batch offsets (would silently read column 0)"
        ));
    }
    if env.split_reduce().is_some() && offsets.w_batched_rank3_group.is_some() {
        return Err(format!(
            "Split-K cannot share grid.z with batched rank-3 contraction on {w_tensor:?} when G != 1"
        ));
    }
    if super::contract::contract_has_nonstandard_k_domain(node, env) {
        return Err(format!(
            "quantized contraction on {w_tensor:?} requires zero-based unit-step K reduction domain (k = 0..K step 1)"
        ));
    }
    let (k_lim, const_k_lim) = resolve_contract_k_lim(b, node, w_tensor, x_tensor, env)?;
    let n_lim = if let Some(mapping) = multi_row_warp_mapping.as_ref() {
        if sym_expr_in_scope(&mapping.logical_n, env) {
            Some(eval_sym_expr_u32(b, &mapping.logical_n, env)?)
        } else if let Some(n) = resolve_contract_n_lim(b, node, w_tensor, env)? {
            Some(n)
        } else {
            return Err(format!(
                "multi-row warp contraction cannot evaluate logical_n {:?} for tail bounds",
                mapping.logical_n
            ));
        }
    } else {
        resolve_contract_n_lim(b, node, w_tensor, env)?
    };
    let out_dest = super::contract::ContractOutputDest::resolve(b, node, n_lim, &offsets, env)?;

    let x_row_axis = offsets.x_row_axis;
    let (x_row_stride_val64, const_x_row_stride): (SimtVal64<B>, Option<u32>) =
        if let Some(&w) = env.ctx.abi.stride_params.get(&(x_tensor, x_row_axis)) {
            (SimtVal64::U64(b.load_param_u64(w)), None)
        } else if let Some(expr) = env
            .ctx
            .abi
            .tensor_strides
            .get(&x_tensor)
            .and_then(|s| s.get(x_row_axis).filter(|e| sym_expr_in_scope(e, env)))
        {
            match expr.simplify() {
                SymExpr::Const(v) if v >= 0 => {
                    (SimtVal64::Const(v as u64), u32::try_from(v).ok())
                }
                other => (SimtVal64::U64(eval_sym_expr_u64(b, &other, env)?), None),
            }
        } else if offsets.is_batched_rank3 {
            if let Some(exts) = env.ctx.abi.tensor_extents.get(&x_tensor) {
                if exts.len() == 3
                    && sym_expr_in_scope(&exts[1], env)
                    && sym_expr_in_scope(&exts[2], env)
                {
                    let g64 = eval_sym_expr_u64(b, &exts[1], env)?;
                    let k64 = eval_sym_expr_u64(b, &exts[2], env)?;
                    let prod = mul_simt64(b, SimtVal64::U64(g64), SimtVal64::U64(k64))?;
                    let c_prod = match (exts[1].simplify(), exts[2].simplify()) {
                        (SymExpr::Const(g), SymExpr::Const(k)) if g >= 0 && k >= 0 => {
                            u32::try_from(g.saturating_mul(k)).ok()
                        }
                        _ => None,
                    };
                    (prod, c_prod)
                } else if offsets.w_batched_rank3_group.is_none()
                    || env.ctx.abi.m_extent == Some(1)
                {
                    (SimtVal64::U32(k_lim), const_k_lim)
                } else {
                    return Err(format!(
                        "batched rank-3 quantized contraction on {x_tensor:?} requires resolvable row stride or G * K extents"
                    ));
                }
            } else if offsets.w_batched_rank3_group.is_none()
                || env.ctx.abi.m_extent == Some(1)
            {
                (SimtVal64::U32(k_lim), const_k_lim)
            } else {
                return Err(format!(
                    "batched rank-3 quantized contraction on {x_tensor:?} requires resolvable row stride or G * K extents"
                ));
            }
        } else {
            (SimtVal64::U32(k_lim), const_k_lim)
        };

    let (m_rows, m_lim) = multi_row_coordinates(b, row, multi_row_warp_mapping.as_ref(), env)?;
    let tile_m = m_rows.len();
    let m_base = m_rows[0];

    let x_view = PhysicalAddressPlan::from_representation_kind(&RepresentationKind::Dense(x_dtype))?
        .bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;
    let x_row_addr = x_view.resolve_tile_and_lane(
        AddrExpr64::Const(0),
        AddrExpr64::param(AddrParam::Row),
        AddrExpr64::Const(0),
        0,
    )?;
    let x_elem_bytes: u32 = match x_dtype {
        DType::F32 | DType::U32 | DType::I32 => 4,
        DType::F16 | DType::BF16 => 2,
        DType::U64 => 8,
        DType::Bool => 1,
    };
    let x_batch_byte_off: Option<SimtVal64<B>> = offsets
        .x_batch_elem_off
        .map(|batch_elems| {
            mul_simt64(
                b,
                SimtVal64::U64(batch_elems),
                SimtVal64::Const(u64::from(x_elem_bytes)),
            )
        })
        .transpose()?;
    let x_col_byte_off: Option<SimtVal64<B>> = offsets.x_col_base.map(|col_off| {
        SimtVal64::U64(b.mul_wide_u32(col_off, b.const_u32(x_elem_bytes)))
    });
    let zero_u_init = b.const_u32(0);
    let mut x_row_srcs: Vec<DenseRowSource<B>> = Vec::with_capacity(tile_m);
    let mut clamped_rows: Vec<B::U32> = Vec::with_capacity(tile_m);
    let mut x_src_aligned_16b = true;
    for mi in 0..tile_m {
        let clamped_row = if tile_m == 1 && env.ctx.abi.m_extent == Some(1) {
            zero_u_init
        } else if let Some(m_u) = m_lim {
            let ok = b.cmp_u32(SimtCmp::Lt, m_rows[mi], m_u);
            b.selp_u32(m_rows[mi], zero_u_init, ok)
        } else {
            m_rows[mi]
        };
        clamped_rows.push(clamped_row);
        let x_row_val64 = if let Some(x_row_off) = offsets.x_row_base {
            SimtVal64::U32(b.add_u32(clamped_row, x_row_off))
        } else if tile_m == 1 && env.ctx.abi.m_extent == Some(1) {
            SimtVal64::Const(0)
        } else {
            SimtVal64::U32(clamped_row)
        };
        let x_row_delta_base = eval_addr_expr64(
            b,
            &x_row_addr.byte_offset,
            &SimtAddrEnv::new()
                .with_k(x_row_stride_val64)
                .with_row(x_row_val64),
        )?;
        let x_row_delta_batched = match x_batch_byte_off {
            Some(batch_delta) => add_simt64(b, x_row_delta_base, batch_delta)?,
            None => x_row_delta_base,
        };
        let x_row_delta = match x_col_byte_off {
            Some(col_delta) => add_simt64(b, x_row_delta_batched, col_delta)?,
            None => x_row_delta_batched,
        };
        let (src_mi, aligned_mi) = resolve_dense_row_source(b, x_tensor, x_row_delta, env)?;
        x_row_srcs.push(src_mi);
        x_src_aligned_16b &= aligned_mi;
    }

    let x_batch_aligned_16b = offsets.x_batch_elem_off.is_none()
        || offsets
            .x_batch_stride_const
            .is_some_and(|s| s.saturating_mul(u64::from(x_elem_bytes)) % 16 == 0);
    let x_aligned_16b = x_src_aligned_16b
        && x_batch_aligned_16b
        && offsets.x_col_base.is_none()
        && match x_dtype {
            DType::F32 => {
                group_elems % 4 == 0
                    && (env.ctx.abi.m_extent == Some(1)
                        || const_x_row_stride.is_some_and(|s| s % 4 == 0))
            }
            DType::F16 | DType::BF16 => {
                group_elems % 8 == 0
                    && (env.ctx.abi.m_extent == Some(1)
                        || const_x_row_stride.is_some_and(|s| s % 8 == 0))
            }
            DType::I32 | DType::U32 | DType::Bool | DType::U64 => false,
        };

    // Derive `W`'s physical storage geometry (`physical_k`) from `W`'s tensor
    // extent independently of the reduction loop's iteration limit `k_lim`
    // (e.g. `W[N, 64]` with source `k = 0..32` has physical row stride for
    // `K = 64`, not `K = 32`).
    let (k_val64, const_w_phys_k): (SimtVal64<B>, Option<u64>) = match env
        .ctx
        .abi.tensor_extents
        .get(&w_tensor)
        .and_then(|exts| exts.last())
        .filter(|e| sym_expr_in_scope(e, env))
    {
        Some(k_ext) => match k_ext.simplify() {
            SymExpr::Const(v) if v >= 0 => {
                let kv = v as u64;
                (SimtVal64::Const(kv), Some(kv))
            }
            other => (SimtVal64::U32(eval_sym_expr_u32(b, &other, env)?), None),
        },
        None => match const_k_lim {
            Some(k) => (SimtVal64::Const(u64::from(k)), Some(u64::from(k))),
            None => (SimtVal64::U32(k_lim), None),
        },
    };
    let w_plan = PhysicalAddressPlan::from_format(format)?;
    let w_plan = match const_w_phys_k {
        Some(k) => w_plan.simplify_for_const_k(k),
        None => w_plan,
    };
    let w_view = w_plan.bind(BoundViewOrigin::Contiguous { byte_offset: 0 })?;

    let weight_rows = PackedWeightRows::new(
        b,
        w_tensor,
        node.contraction_map().and_then(|map| map.batched_rank3.as_ref()),
        offsets.w_batched_rank3_group,
        env,
    )?;
    // A physical matrix is tiled independently, so its stride includes
    // padding. For [N,G,K] it is the *column* stride, even when G == 1.
    let mut stride = |rows| -> Result<SimtVal64<B>, String> {
        let stride_expr = w_view.batch_stride_bytes(
            AddrExpr64::param(AddrParam::N),
            AddrExpr64::param(AddrParam::K),
        );
        let stride = eval_addr_expr64(
            b,
            &stride_expr,
            &SimtAddrEnv::new().with_n(rows).with_k(k_val64),
        )?;
        w_origin_aligned_16b &= matches!(stride, SimtVal64::Const(c) if c % 16 == 0);
        Ok(stride)
    };
    let (matrix_offset, column_stride) = match weight_rows {
        PackedWeightRows::Single => (SimtVal64::Const(0), None),
        PackedWeightRows::GroupMatrix { group, rows } => {
            let offset = mul_simt64(b, group, stride(rows)?)?;
            w_base = b.add_base_u64(w_base, offset.into_u64(b));
            (offset, None)
        }
        PackedWeightRows::GroupRow { rows, .. } => (SimtVal64::Const(0), Some(stride(rows)?)),
    };
    let cap_w_align = |internal_align: u32| -> u32 {
        if w_origin_aligned_16b {
            if internal_align >= 16 {
                env.record_used_origin_aligned_16b(w_tensor);
            }
            internal_align
        } else {
            internal_align.min(4)
        }
    };

    let total_subs = if let Some(k_val) = const_k_lim {
        b.const_u32(k_val.div_ceil(group_elems))
    } else {
        b.shr_u32(
            b.add_u32(k_lim, b.const_u32(group_elems - 1)),
            b.const_u32(group_shift),
        )
    };
    let full_subs = if let Some(k_val) = const_k_lim {
        b.const_u32(k_val / group_elems)
    } else {
        b.shr_u32(k_lim, b.const_u32(group_shift))
    };
    let needs_k_guard = const_k_lim.is_none_or(|k_val| !k_val.is_multiple_of(group_elems));
    let zero_u = b.const_u32(0);
    let one_u = b.const_u32(1);
    let group_elems_u = b.const_u32(group_elems);

    let has_high = planes.high_bits_offset.is_some() && planes.high_bits_width > 0;
    let low_w = u32::from(planes.low_bits_width);
    let hi_w = u32::from(planes.high_bits_width);

    // Consume the explicit `MultiRowWarpMapping` contract attached by `seismic-schedule`
    // (zero SMEM, zero barriers, register X reuse across `rows_per_warp` output columns).
    let (lane_id_raw, step_threads_raw, col_indices): (B::U32, u32, Vec<B::U32>) =
        if let Some(ref mapping) = multi_row_warp_mapping {
            mapping.validate([block_dim_x, 1, 1])?;
            let subgroup = mapping.subgroup_size;
            let sg_mask = b.const_u32(subgroup - 1);
            let sg_shift = b.const_u32(subgroup.trailing_zeros());
            let lane_id = b.and_u32(tid, sg_mask);
            let warp_id = b.shr_u32(tid, sg_shift);
            let cols = compute_multi_row_col_indices(b, cta_x, warp_id, lane_id, mapping);
            if mapping.row_layout.is_lane_per_row() {
                (zero_u, 1, cols)
            } else {
                (lane_id, subgroup, cols)
            }
        } else {
            (tid, block_dim_x, vec![cta_x])
        };

    // Decode Split-K Stage 2 (`Merge`): sum the `partitions` F32 partials written
    // by Stage 1 (`Partial`) for each `(m_row, col_r)` and publish the exact final
    // sum through `emit_multi_row_warp_outputs` (preserving any absorbed or fused epilogue).
    if let (Some(ref mapping), Some(split_spec)) = (&multi_row_warp_mapping, env.split_reduce()) {
        if split_spec.role == seismic_schedule::SplitReduceRole::Merge {
            let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id_raw, zero_u);
            let lane_guard = (!mapping.row_layout.is_lane_per_row())
                .then_some(is_lane0);
            return emit_split_k_merge_outputs(
                b,
                node,
                &col_indices,
                &m_rows,
                m_lim,
                n_lim,
                &out_dest,
                lane_guard,
                &split_spec,
                env,
            );
        }
    }

    // Decode Split-K Stage 1 (`Partial`): interleave K-subblocks across `grid.z`
    // (`lane_init = lane_id + ctaid_z * step`, `step = step * partitions`).
    let (lane_init, split_parts_u, const_step_threads, step_u) = match env.split_reduce() {
        Some(sp)
            if sp.role == seismic_schedule::SplitReduceRole::Partial && sp.is_split() =>
        {
            let parts_u = eval_sym_expr_u32(b, &sp.partitions, env)?;
            let const_step = match &sp.partitions {
                SymExpr::Const(c) => u32::try_from(*c).ok().map(|p| step_threads_raw.saturating_mul(p)),
                _ => None,
            };
            (
                b.add_u32(lane_id_raw, b.mul_u32(b.ctaid_z(), b.const_u32(step_threads_raw))),
                Some(parts_u),
                const_step,
                b.mul_u32(b.const_u32(step_threads_raw), parts_u),
            )
        }
        _ => (lane_id_raw, None, Some(step_threads_raw), b.const_u32(step_threads_raw)),
    };

    // Coalesced warp-per-tile `Layout::Mma16` fast path (512B/warp `v4.u32` for 4-bit,
    // 256B/warp `v2.u32` for 2-bit, 2 rows/lane -> <= 56 regs & 100% DRAM sector efficiency).
    if let (Some(ref mapping), RepresentationKind::PackedRows(row_layout)) =
        (&multi_row_warp_mapping, format.kind())
    {
        let w_row_base_aligned_16b =
            super::contract::contract_w_row_base_aligned(node, w_tensor, x_tensor, 16, env);
        if !mapping.row_layout.is_lane_per_row()
            && seismic_schedule::planner::uses_mma16_warp_tile_reduce(
                format,
                mapping.subgroup_size,
                mapping.tile_n,
                block_dim_x,
                column_stride.is_some(),
                w_row_base_aligned_16b,
            )
        {
            let code_planes: Vec<(usize, u32, u32)> = row_layout
                .planes
                .iter()
                .enumerate()
                .filter_map(|(idx, p)| match p.content {
                    RowPlaneContent::Codes { shift, bits } => Some((idx, shift, bits)),
                    _ => None,
                })
                .collect();
            return lower_contract_mma16_warp_tile(
                b,
                node,
                w_tensor,
                w_base,
                offsets.w_row_base,
                w_origin_aligned_16b,
                &w_view,
                row_layout,
                planes,
                &code_planes,
                &x_row_srcs,
                x_dtype,
                x_aligned_16b,
                k_lim,
                const_k_lim,
                k_val64,
                n_lim,
                m_lim,
                &m_rows,
                &out_dest,
                mapping,
                block_dim_x,
                &col_indices,
                env,
            );
        }
    }

    // Emit the K-reduction body for `cols` (1 column for single-row CTA, or `rows_per_warp`
    // columns sharing preloaded `X` registers in multi-row-per-warp mode).
    let emit_cols_body = |b: &B, cols: &[B::U32]| -> Result<Vec<B::F32>, String> {
        let num_cols = cols.len();
        let accs: Vec<B::F32> = (0..(tile_m * num_cols))
            .map(|_| b.alloc_f32(b.const_f32(0.0)))
            .collect();

        // Clamp OOB column indices for safe weight address math; stores remain strictly
        // predicated by `col < n_lim`.
        // - For `LanePerRow` + `Layout::Rows8`, every weight tensor is physically padded
        //   to full 8-row tiles (`ceil(phys_N / 8)` tiles). However, the tile-level clamp
        //   `safe_tile = min(col >> 3, ceil(max(N, 1) / 8) - 1)` + `r_in_tile = col & 7`
        //   is ONLY proven in-bounds against the physical view when `row_origin` is
        //   statically `0` or statically 8-aligned (and within the physical tile count),
        //   so adding `row_origin` cannot push an inactive lane past the final allocated
        //   8-row tile (e.g. `W[1 + c, k]` with `N = 7` on 8 physical rows would otherwise
        //   load physical row `7 + 1 = 8` OOB!).
        // - Whenever `row_origin` is nonzero/unproven or non-8-aligned, use the exact
        //   per-row clamp `min(col, max(N, 1) - 1)` and clamp the complete physical row
        //   index `row_origin + col` against physical row bounds when known.
        let (w_phys_rows_u32, const_w_phys_rows): (Option<B::U32>, Option<u64>) = match env
            .ctx
            .abi
            .tensor_extents
            .get(&w_tensor)
            .and_then(|exts| (exts.len() >= 2).then(|| &exts[exts.len() - 2]))
            .filter(|e| sym_expr_in_scope(e, env))
        {
            Some(row_ext) => match row_ext.simplify() {
                SymExpr::Const(v) if v > 0 => (
                    u32::try_from(v).ok().map(|r| b.const_u32(r)),
                    Some(v as u64),
                ),
                other => (Some(eval_sym_expr_u32(b, &other, env)?), None),
            },
            None => (None, None),
        };
        let is_lane_per_row_rows8 = multi_row_warp_mapping.as_ref().is_some_and(|m| {
            m.row_layout == seismic_schedule::WarpRowLayout::LanePerRow
        }) && matches!(
            format.kind(),
            RepresentationKind::PackedRows(rl) if rl.layout == Layout::Rows8
        );
        let w_row_origin_tile_aligned = offsets.w_row_base_const.is_some_and(|off| {
            off % 8 == 0
                && const_w_phys_rows.is_none_or(|pr| u64::from(off) < pr.next_multiple_of(8))
        });
        let use_rows8_tile_clamp = column_stride.is_none() && is_lane_per_row_rows8 && w_row_origin_tile_aligned;
        let addr_cols: Vec<B::U32> = if use_rows8_tile_clamp {
            let rel_cols: Vec<B::U32> = if let Some(n_u) = n_lim {
                let n_pos = b.max_u32(n_u, one_u);
                let max_tile = b.shr_u32(b.sub_u32(n_pos, one_u), b.const_u32(3));
                let c3 = b.const_u32(3);
                let c7 = b.const_u32(7);
                cols.iter()
                    .map(|&c| {
                        let safe_tile = b.min_u32(b.shr_u32(c, c3), max_tile);
                        let r_in_tile = b.and_u32(c, c7);
                        b.add_u32(b.shl_u32(safe_tile, c3), r_in_tile)
                    })
                    .collect()
            } else {
                cols.to_vec()
            };
            match (offsets.w_row_base, offsets.w_row_base_const) {
                (Some(w_off), c) if c != Some(0) => {
                    rel_cols.into_iter().map(|c| b.add_u32(c, w_off)).collect()
                }
                _ => rel_cols,
            }
        } else {
            let rel_cols: Vec<B::U32> = if let Some(n_u) = n_lim {
                let max_col = b.sub_u32(b.max_u32(n_u, one_u), one_u);
                cols.iter().map(|&c| b.min_u32(c, max_col)).collect()
            } else {
                cols.to_vec()
            };
            match offsets.w_row_base {
                Some(w_off) => {
                    let phys_cols: Vec<B::U32> =
                        rel_cols.into_iter().map(|c| b.add_u32(c, w_off)).collect();
                    if let Some(pr_u) = w_phys_rows_u32 {
                        let max_phys_row = b.sub_u32(b.max_u32(pr_u, one_u), one_u);
                        phys_cols
                            .into_iter()
                            .map(|r| b.min_u32(r, max_phys_row))
                            .collect()
                    } else {
                        phys_cols
                    }
                }
                None => rel_cols,
            }
        };

        // The scheduled LanePerRow mapping promises ordered F32 FMA,
        // even when the window is the entire row. The legacy groupwise
        // accumulator below moves scale and bias outside that reduction.
        if panel {
            let (n_axis, k_axis) = if let Some(batch) = node
                .contraction_map()
                .and_then(|m| m.batched_rank3.as_ref())
            {
                let n_ax = 1 - batch.b_group_axis;
                (n_ax, 2)
            } else {
                (0, 1)
            };
            let physical = |axis| -> Result<ResolvedExtent<B>, String> {
                let n = physical_axis_extent(b, w_tensor, axis, env)?;
                Ok(ResolvedExtent {
                    runtime: n.low_u32(b),
                    static_val: match n {
                        SimtVal64::Const(v) => Some(u32::try_from(v).map_err(|_| "CPU panel extent exceeds u32")?),
                        _ => None,
                    },
                })
            };
            let reader = QuantizedRowReader::new(
                b, w_tensor, format, physical(n_axis)?, physical(k_axis)?, node.contraction_map(), env,
            )?;
            cpu_panel::emit(
                b, &reader, format, planes, &x_row_srcs, x_dtype, &addr_cols, &accs,
                offsets.w_col_base.unwrap_or(zero_u),
                const_k_lim.ok_or("CPU panel requires a static logical K window")?, q8,
            )?;
            return Ok(accs);
        }

        // Bind matrix base and in-matrix row together before entering K.
        // Keep the byte displacement for two-byte aligned packet loads.
        let addr_cols = addr_cols.into_iter().map(|column| {
            if let Some(stride) = column_stride {
                let (matrix, row) = weight_rows.coordinates(column);
                let offset = mul_simt64(b, matrix, stride)?;
                Ok((b.add_base_u64(w_base, offset.into_u64(b)), row.low_u32(b), offset))
            } else {
                Ok((w_base, column, matrix_offset))
            }
        }).collect::<Result<Vec<_>, String>>()?;

        match format.kind() {
            RepresentationKind::PackedRows(row_layout) => {
                let grid_kind = PackedRowsGridKind::detect(row_layout);
                let code_planes: Vec<(usize, u32, u32)> = row_layout
                    .planes
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, p)| match p.content {
                        RowPlaneContent::Codes { shift, bits } => Some((idx, shift, bits)),
                        _ => None,
                    })
                    .collect();
                if code_planes.is_empty() && grid_kind.is_none() {
                    return Err(format!(
                        "PackedRows format '{}' has no Codes row planes",
                        format.name()
                    ));
                }

                // Contiguous vectorized SWAR path for `Rows8` / `Rows16` / `Rows32` when every
                // code plane packs an exact multiple of 32 bits per sub-block (e.g. `q4k@rows16`,
                // `q4k@rows32`, `q6k@rows16`, `q8g32s@rows16`, `nvfp4g16@rows16`, `nvfp4g16@rows32`,
                // and `group_elems > 32` `Rows16` formats such as `q2g64@rows16`, `q1g128@rows16`,
                // `q2g256@rows16`, `fp8g128@rows16`, which stream in 32-element chunks while
                // sharing each group's scale/bias load).
                // Runs unconditionally over all full sub-blocks `0..full_subs` (even for dynamic K!),
                // with a single guarded scalar tail after the loop when `needs_k_guard` is true.
                let can_vec_packed_rows = grid_kind.is_none()
                    && !code_planes.is_empty()
                    && matches!(row_layout.layout, Layout::Rows8 | Layout::Rows16 | Layout::Rows32)
                    && (group_elems <= 32
                        || (matches!(row_layout.layout, Layout::Rows16 | Layout::Rows32)
                            && group_elems % 32 == 0))
                    && code_planes.iter().all(|&(_, _, bits)| {
                        matches!(bits, 1 | 2 | 4 | 8) && (group_elems * bits) % 32 == 0
                    });

                // Vectorized 32-bit/128-bit SWAR path for `Layout::Mma16` (`q4k@mma16`,
                // `q5k@mma16`, `q6k@mma16`, `iq4xs@mma16`, `q8g32s@mma16`, `nvfp4g16@mma16`,
                // and `group_elems >= 64` formats such as `q2g64@mma16`, `q1g128@mma16`,
                // `q2g256@mma16`, `fp8g128@mma16` that span `group_elems / 64` full 64-elem
                // `k_block`s with 128-bit `v4.u32` SWAR chunking),
                // using `BoundPhysicalView::resolve_mma16_code_lane` as single 64-bit address owner.
                let can_vec_mma16 = grid_kind.is_none()
                    && !code_planes.is_empty()
                    && row_layout.layout == Layout::Mma16
                    && ((group_elems <= 32 && group_elems % 16 == 0)
                        || (group_elems > 32 && group_elems % 64 == 0 && !row_layout.fp4_mma))
                    && code_planes
                        .iter()
                        .all(|&(_, _, bits)| matches!(bits, 1 | 2 | 4 | 8))
                    && (!row_layout.fp4_mma || (code_planes.len() == 1 && code_planes[0].2 == 4));

                #[derive(Clone, Copy)]
                enum FastV4HeaderKind {
                    SuperF16Packed6 { scales_first: bool },
                    HierarchicalPacked6 { scales_first: bool, subtract_bias: bool },
                }
                // Check if the entire 16B scale+min+super header lives contiguously in a
                // single 16B-aligned Rows16 / Rows32 (`[d(0), dmin(2), scales(4..16)]`) or
                // Mma16 TileFactors (`[scales(0..12), d(12), dmin(14)]`) plane (1x `v4.u32`
                // load instead of 5-6 scalar loads + branches). Requires `w_origin_aligned_16b`.
                // For `Layout::Rows32`, `Groups` planes place each row's `row_groups * 16` B
                // contiguously after `tile_off + plane_off * 32`, preserving 16B alignment.
                let mma16_packets_per_sb = (256u64 / u64::from(row_layout.packet.group)).max(1);
                let fast_v4_header_plane: Option<(usize, FastV4HeaderKind)> = if w_origin_aligned_16b
                    && num_sub == 8
                    && ((can_vec_packed_rows
                        && matches!(row_layout.layout, Layout::Rows16 | Layout::Rows32))
                        || (can_vec_mma16 && mma16_packets_per_sb == 1))
                {
                    let match_16b_plane = |d_off: u16, dm_off: u16, sc_off: u16| -> Option<(usize, bool)> {
                        match (
                            resolve_packed_rows_packet_offset(row_layout, d_off),
                            resolve_packed_rows_packet_offset(row_layout, dm_off),
                            resolve_packed_rows_packet_offset(row_layout, sc_off),
                        ) {
                            (Ok((p_d, 0)), Ok((p_dm, 2)), Ok((p_sc, 4)))
                                if p_d == p_dm
                                    && p_d == p_sc
                                    && row_layout.planes[p_d].bytes_per_group == 16
                                    && (row_layout.layout == Layout::Rows16
                                        || (row_layout.layout == Layout::Rows32
                                            && matches!(
                                                row_layout.planes[p_d].content,
                                                RowPlaneContent::Groups { .. }
                                            ))
                                        || matches!(
                                            row_layout.planes[p_d].content,
                                            RowPlaneContent::TileFactors { .. }
                                        )) =>
                            {
                                Some((p_d, false))
                            }
                            (Ok((p_d, 12)), Ok((p_dm, 14)), Ok((p_sc, 0)))
                                if p_d == p_dm
                                    && p_d == p_sc
                                    && row_layout.planes[p_d].bytes_per_group == 16
                                    && matches!(
                                        row_layout.planes[p_d].content,
                                        RowPlaneContent::TileFactors { .. }
                                    ) =>
                            {
                                Some((p_d, true))
                            }
                            _ => None,
                        }
                    };
                    match planes.scale_layout {
                        ScaleLayout::SuperF16Packed6ScaleMin {
                            d_offset,
                            dmin_offset,
                            scales_offset,
                        } => match_16b_plane(d_offset, dmin_offset, scales_offset)
                            .map(|(p, sf)| (p, FastV4HeaderKind::SuperF16Packed6 { scales_first: sf })),
                        ScaleLayout::HierarchicalPacked {
                            scale_factor_offset,
                            bias_factor_offset: Some(bias_off),
                            factor_is_f32: false,
                            factor_exponent: 0,
                            coeff_offset,
                            coeff_bits: 6,
                            coeff_fields: 2,
                            coeff_semantics: CoeffSemantics::Unsigned,
                            subtract_bias,
                            signed_bias_exponent: None,
                        } => match_16b_plane(scale_factor_offset, bias_off, coeff_offset).map(
                            |(p, sf)| {
                                (
                                    p,
                                    FastV4HeaderKind::HierarchicalPacked6 {
                                        scales_first: sf,
                                        subtract_bias,
                                    },
                                )
                            },
                        ),
                        _ => None,
                    }
                } else {
                    None
                };

                let paired_half_tile: Option<u32> = if column_stride.is_none()
                    && can_vec_mma16
                    && !row_layout.fp4_mma
                    && num_cols >= 2
                    && num_cols.is_multiple_of(2)
                {
                    match multi_row_warp_mapping.as_ref().map(|m| m.row_layout) {
                        Some(seismic_schedule::WarpRowLayout::PairedHalfTile { half_tile }) => {
                            Some(half_tile)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let is_paired_mma16 = paired_half_tile == Some(8);
                let mma16_base_rows = if is_paired_mma16 {
                    num_cols / 2
                } else {
                    num_cols
                };

                // Hoist loop-invariant 64-bit scale plane bases OUTSIDE the K loop for
                // `Layout::Mma16` (`TileFactors` with `packets_per_sb == 1` or `Groups`).
                // Under `PairedHalfTile`, `seismic_operand::BoundPhysicalView::mma16_paired_tile_factor_span`
                // is the single owner of the paired physical record deltas and readable span.
                struct Mma16ScalePlaneHoist<B: SimtBuilder> {
                    bases: Vec<B::U64>,
                    paired_span: Option<seismic_operand::PairedTileFactorSpan>,
                    k_group_stride: u32,
                    fits_u32: bool,
                }
                let mma16_scale_hoist: HashMap<usize, Mma16ScalePlaneHoist<B>> = if can_vec_mma16 {
                    let mut map = HashMap::new();
                    for (rp_idx, plane) in row_layout.planes.iter().enumerate() {
                        let (k_group_stride, paired_span) = match plane.content {
                            RowPlaneContent::TileFactors { .. } if mma16_packets_per_sb == 1 => {
                                let span = if let Some(half_tile) = paired_half_tile {
                                    w_view.mma16_paired_tile_factor_span(
                                        rp_idx,
                                        half_tile,
                                        num_cols / 2,
                                    )?
                                } else {
                                    None
                                };
                                let stride = span
                                    .as_ref()
                                    .map(|s| s.k_group_stride_bytes)
                                    .unwrap_or_else(|| plane.bytes_per_group.saturating_mul(16));
                                (stride, span)
                            }
                            RowPlaneContent::Groups { .. } => (plane.bytes_per_group, None),
                            _ => continue,
                        };
                        let p_addr = w_view.resolve_tile_and_lane(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::Const(0),
                            rp_idx,
                        )?;
                        let base_cols: &[_] = if paired_span.is_some() {
                            &addr_cols[..1]
                        } else {
                            &addr_cols[..]
                        };
                        let mut bases = Vec::with_capacity(base_cols.len());
                        for &(w_base, col_r, _) in base_cols {
                            let row_env = SimtAddrEnv::new()
                                .with_k(k_val64)
                                .with_row(SimtVal64::U32(col_r));
                            let off64 = eval_addr_expr64(b, &p_addr.byte_offset, &row_env)?;
                            bases.push(b.add_base_u64(w_base, off64.into_u64(b)));
                        }
                        let max_row_span = paired_span
                            .as_ref()
                            .map(|s| u64::from(s.readable_span_bytes))
                            .unwrap_or_else(|| u64::from(plane.bytes_per_group) * 16);
                        let fits_u32 = const_k_lim.is_some_and(|k_val| {
                            u64::from(k_val.div_ceil(elems_per_block))
                                .saturating_mul(u64::from(k_group_stride))
                                .saturating_add(max_row_span)
                                <= u64::from(u32::MAX)
                        });
                        map.insert(
                            rp_idx,
                            Mma16ScalePlaneHoist {
                                bases,
                                paired_span,
                                k_group_stride,
                                fits_u32,
                            },
                        );
                    }
                    map
                } else {
                    HashMap::new()
                };

                // Hoist loop-invariant 64-bit code plane bases (and `r_hi` when unpaired)
                // OUTSIDE the K loop for standard `Layout::Mma16` (`!fp4_mma`).
                let mma16_code_hoist: Option<(Vec<Vec<B::U64>>, Vec<B::U32>, bool)> =
                    if can_vec_mma16 && !row_layout.fp4_mma {
                        let tile_idx_expr = AddrExpr64::param(AddrParam::Row).div_const(16);
                        let lane_0_expr =
                            AddrExpr64::param(AddrParam::Row).rem_const(8).mul_const(4);
                        let mut plane_addrs = Vec::with_capacity(code_planes.len());
                        for &(cp_idx, _, _) in &code_planes {
                            plane_addrs.push(w_view.resolve_mma16_code_lane(
                                AddrExpr64::Const(0),
                                tile_idx_expr.clone(),
                                AddrExpr64::Const(0),
                                lane_0_expr.clone(),
                                cp_idx,
                            )?);
                        }
                        let mut code_bases = Vec::with_capacity(mma16_base_rows);
                        let mut r_his = Vec::with_capacity(mma16_base_rows);
                        for br in 0..mma16_base_rows {
                            let (w_base, col_r, _) = addr_cols[br];
                            if !is_paired_mma16 {
                                r_his.push(b.shr_u32(
                                    b.and_u32(col_r, b.const_u32(15)),
                                    b.const_u32(3),
                                ));
                            }
                            let row_env = SimtAddrEnv::new()
                                .with_k(k_val64)
                                .with_row(SimtVal64::U32(col_r));
                            let mut per_plane = Vec::with_capacity(code_planes.len());
                            for addr in &plane_addrs {
                                let off64 = eval_addr_expr64(b, &addr.byte_offset, &row_env)?;
                                per_plane.push(b.add_base_u64(w_base, off64.into_u64(b)));
                            }
                            code_bases.push(per_plane);
                        }
                        let max_bits = code_planes
                            .iter()
                            .map(|&(_, _, bits)| bits)
                            .max()
                            .unwrap_or(4);
                        let code_fits_u32 = const_k_lim.is_some_and(|k_val| {
                            u64::from(k_val.div_ceil(64))
                                .saturating_mul(128u64 * u64::from(max_bits))
                                .saturating_add(1024)
                                <= u64::from(u32::MAX)
                        });
                        Some((code_bases, r_his, code_fits_u32))
                    } else {
                        None
                    };

                // Hoist loop-invariant 64-bit row/plane bases OUTSIDE the K loop for
                // `Layout::Rows16` and `Layout::Rows32` (both static K and dynamic K!).
                let packed_rows_addr: Option<PackedRowsPlaneAddressing<B>> =
                    if can_vec_packed_rows && row_layout.layout == Layout::Rows16 {
                        if let Some(geom) = const_w_phys_k
                            .and_then(|k_const| row_layout.geometry(k_const))
                            .filter(|g| g.stride <= u64::from(u32::MAX))
                        {
                            let row_addr = w_view.resolve_tile_and_lane(
                                AddrExpr64::Const(0),
                                AddrExpr64::param(AddrParam::Row),
                                AddrExpr64::Const(0),
                                0,
                            )?;
                            let mut row_bases = Vec::with_capacity(num_cols);
                            for &(w_base, col_r, _) in &addr_cols {
                                let row_env = SimtAddrEnv::new()
                                    .with_k(k_val64)
                                    .with_row(SimtVal64::U32(col_r));
                                let off64 =
                                    eval_addr_expr64(b, &row_addr.byte_offset, &row_env)?;
                                row_bases.push(b.add_base_u64(w_base, off64.into_u64(b)));
                            }
                            let plane_offs: Vec<u32> =
                                geom.offsets.iter().map(|&o| o as u32).collect();
                            Some(PackedRowsPlaneAddressing::SharedRowBase {
                                row_bases,
                                plane_offs,
                            })
                        } else {
                            let mut needed_planes: Vec<usize> =
                                code_planes.iter().map(|&(idx, _, _)| idx).collect();
                            if let Some((hp, _)) = fast_v4_header_plane {
                                if !needed_planes.contains(&hp) {
                                    needed_planes.push(hp);
                                }
                            }
                            for (p_idx, rp) in row_layout.planes.iter().enumerate() {
                                if matches!(rp.content, RowPlaneContent::Groups { .. })
                                    && !needed_planes.contains(&p_idx)
                                {
                                    needed_planes.push(p_idx);
                                }
                            }
                            let mut plane_bases = Vec::with_capacity(num_cols);
                            for &(w_base, col_r, _) in &addr_cols {
                                let row_env = SimtAddrEnv::new()
                                    .with_k(k_val64)
                                    .with_row(SimtVal64::U32(col_r));
                                let mut map = HashMap::with_capacity(needed_planes.len());
                                for &p_idx in &needed_planes {
                                    let p_addr = w_view.resolve_tile_and_lane(
                                        AddrExpr64::Const(0),
                                        AddrExpr64::param(AddrParam::Row),
                                        AddrExpr64::Const(0),
                                        p_idx,
                                    )?;
                                    let off64 =
                                        eval_addr_expr64(b, &p_addr.byte_offset, &row_env)?;
                                    map.insert(p_idx, b.add_base_u64(w_base, off64.into_u64(b)));
                                }
                                plane_bases.push(map);
                            }
                            Some(PackedRowsPlaneAddressing::PerPlaneBase {
                                plane_bases,
                                fits_u32: true,
                            })
                        }
                    } else if can_vec_packed_rows && row_layout.layout == Layout::Rows32 {
                        // `RowLayout::geometry(k)` guarantees `stride * 32 <= u32::MAX`,
                        // proving every within-tile byte offset fits in `u32`.
                        let fits_u32 = const_w_phys_k
                            .and_then(|k_const| row_layout.geometry(k_const))
                            .is_some();
                        let mut code_addrs = Vec::with_capacity(code_planes.len());
                        for &(cp_idx, _, _) in &code_planes {
                            let (addr, _) = w_view.resolve_code_element(
                                AddrExpr64::Const(0),
                                AddrExpr64::param(AddrParam::Row),
                                AddrExpr64::Const(0),
                                cp_idx,
                            )?;
                            code_addrs.push((cp_idx, addr));
                        }
                        let mut group_addrs = Vec::new();
                        for (p_idx, rp) in row_layout.planes.iter().enumerate() {
                            if matches!(rp.content, RowPlaneContent::Groups { .. }) {
                                let addr = w_view.resolve_tile_and_lane(
                                    AddrExpr64::Const(0),
                                    AddrExpr64::param(AddrParam::Row),
                                    AddrExpr64::Const(0),
                                    p_idx,
                                )?;
                                group_addrs.push((p_idx, addr));
                            }
                        }
                        let mut plane_bases = Vec::with_capacity(num_cols);
                        for &(w_base, col_r, _) in &addr_cols {
                            let row_env = SimtAddrEnv::new()
                                .with_k(k_val64)
                                .with_row(SimtVal64::U32(col_r))
                                .with_col_k(SimtVal64::Const(0));
                            let mut map =
                                HashMap::with_capacity(code_addrs.len() + group_addrs.len());
                            for (cp_idx, addr) in &code_addrs {
                                let off64 = eval_addr_expr64(b, &addr.byte_offset, &row_env)?;
                                map.insert(*cp_idx, b.add_base_u64(w_base, off64.into_u64(b)));
                            }
                            for (p_idx, addr) in &group_addrs {
                                let off64 = eval_addr_expr64(b, &addr.byte_offset, &row_env)?;
                                map.insert(*p_idx, b.add_base_u64(w_base, off64.into_u64(b)));
                            }
                            plane_bases.push(map);
                        }
                        Some(PackedRowsPlaneAddressing::PerPlaneBase {
                            plane_bases,
                            fits_u32,
                        })
                    } else {
                        None
                    };

                // Hoist loop-invariant 64-bit tile+plane bases OUTSIDE the K loop for `Layout::Rows8`.
                let rows8_hoisted: Option<(Vec<HashMap<usize, B::U64>>, Vec<HashMap<usize, B::U64>>)> =
                    if row_layout.layout == Layout::Rows8 {
                        let mut code_bases = Vec::with_capacity(num_cols);
                        let mut group_bases = Vec::with_capacity(num_cols);
                        for &(w_base, col_r, _) in &addr_cols {
                            let row_env = SimtAddrEnv::new()
                                .with_k(k_val64)
                                .with_row(SimtVal64::U32(col_r))
                                .with_col_k(SimtVal64::Const(0));
                            let mut cmap = HashMap::new();
                            for &(cp_idx, _, _) in &code_planes {
                                let (addr, _) = w_view.resolve_code_element(
                                    AddrExpr64::Const(0),
                                    AddrExpr64::param(AddrParam::Row),
                                    AddrExpr64::Const(0),
                                    cp_idx,
                                )?;
                                let off64 = eval_addr_expr64(b, &addr.byte_offset, &row_env)?;
                                cmap.insert(cp_idx, b.add_base_u64(w_base, off64.into_u64(b)));
                            }
                            let mut gmap = HashMap::new();
                            for (p_idx, rp) in row_layout.planes.iter().enumerate() {
                                if matches!(rp.content, RowPlaneContent::Groups { .. }) {
                                    let addr = w_view.resolve_tile_and_lane(
                                        AddrExpr64::Const(0),
                                        AddrExpr64::param(AddrParam::Row),
                                        AddrExpr64::Const(0),
                                        p_idx,
                                    )?;
                                    let off64 = eval_addr_expr64(b, &addr.byte_offset, &row_env)?;
                                    gmap.insert(p_idx, b.add_base_u64(w_base, off64.into_u64(b)));
                                }
                            }
                            code_bases.push(cmap);
                            group_bases.push(gmap);
                        }
                        Some((code_bases, group_bases))
                    } else {
                        None
                    };

                let resolve_mma16_scale_hoisted =
                    |b: &B, r: usize, rp_idx: usize, blk: B::U32, in_share: u32| -> Option<(B::U64, B::U32)> {
                        let hoist = mma16_scale_hoist.get(&rp_idx)?;
                        let (base, row_delta) = if let Some(ref span) = hoist.paired_span {
                            (hoist.bases[0], span.row_byte_deltas[r])
                        } else {
                            (hoist.bases[r], 0u32)
                        };
                        let const_off = row_delta.saturating_add(in_share);
                        if hoist.fits_u32 {
                            let blk_off = if hoist.k_group_stride.is_power_of_two() {
                                b.shl_u32(blk, b.const_u32(hoist.k_group_stride.trailing_zeros()))
                            } else {
                                b.mul_u32(blk, b.const_u32(hoist.k_group_stride))
                            };
                            let off = if const_off == 0 {
                                blk_off
                            } else {
                                b.add_u32(blk_off, b.const_u32(const_off))
                            };
                            Some((base, off))
                        } else {
                            let blk_base = b.add_base_u64(
                                base,
                                b.mul_wide_u32(blk, b.const_u32(hoist.k_group_stride)),
                            );
                            Some((blk_base, b.const_u32(const_off)))
                        }
                    };

                // Helper: decode `(scale, bias)` for row `r` at `(blk, sub)` using the
                // fastest available `Rows16` / `Rows32` / `Mma16` hoisted addressing (1x `v4.u32`
                // header load when `fast_v4_header_plane` is present, else `decode_scale_and_bias`).
                let decode_packed_rows_scale =
                    |b: &B, r: usize, blk: B::U32, sub: B::U32| -> Result<(B::F32, Option<B::F32>), String> {
                        if let Some((hp, hdr_kind)) = fast_v4_header_plane {
                            let hdr_addr = if let Some(ref addr_info) = packed_rows_addr {
                                addr_info.group_plane_addr(b, r, hp, blk, 16, 0)
                            } else {
                                resolve_mma16_scale_hoisted(b, r, hp, blk, 0)
                            };
                            if let Some((base, hdr_off)) = hdr_addr {
                                env.record_used_origin_aligned_16b(w_tensor);
                                return Ok(match hdr_kind {
                                    FastV4HeaderKind::SuperF16Packed6 { scales_first } => {
                                        decode_super_f16_packed6_single_v4(
                                            b,
                                            base,
                                            hdr_off,
                                            sub,
                                            scales_first,
                                        )
                                    }
                                    FastV4HeaderKind::HierarchicalPacked6 {
                                        scales_first,
                                        subtract_bias,
                                    } => decode_hierarchical_packed6_single_v4(
                                        b,
                                        base,
                                        hdr_off,
                                        sub,
                                        scales_first,
                                        subtract_bias,
                                    ),
                                });
                            }
                        }
                        let (w_base, col_r, _) = addr_cols[r];
                        if row_layout.layout == Layout::Rows8 {
                            let r_in_tile = b.and_u32(col_r, b.const_u32(7));
                            return decode_rows8_scale_and_bias(
                                b,
                                row_layout,
                                planes.scale_layout,
                                r_in_tile,
                                sub,
                                Rows8SuperFactors::Load,
                                |rp_idx| {
                                    let span_stride =
                                        u64::from(row_layout.planes[rp_idx].bytes_per_group) * 8;
                                    if let Some((_, ref gbases)) = rows8_hoisted {
                                        if let Some(&base) = gbases[r].get(&rp_idx) {
                                            let blk_off64 = mul_u64_by_u32_exact(
                                                b,
                                                b.const_u64(span_stride),
                                                blk,
                                            );
                                            return Ok((
                                                b.add_base_u64(base, blk_off64),
                                                b.const_u32(0),
                                            ));
                                        }
                                    }
                                    let addr = w_view.resolve_tile_and_lane(
                                        AddrExpr64::Const(0),
                                        AddrExpr64::param(AddrParam::Row),
                                        AddrExpr64::param(AddrParam::KGroup),
                                        rp_idx,
                                    )?;
                                    let off64 = eval_addr_expr64(
                                        b,
                                        &addr.byte_offset,
                                        &SimtAddrEnv::new()
                                            .with_k(k_val64)
                                            .with_row(SimtVal64::U32(col_r))
                                            .with_k_group(SimtVal64::U32(blk)),
                                    )?;
                                    Ok(rebase_global_u64(b, w_base, off64))
                                },
                            );
                        }
                        decode_scale_and_bias(b, planes.scale_layout, sub, |pkt_off| {
                            let (rp_idx, in_share) =
                                resolve_packed_rows_packet_offset(row_layout, pkt_off)?;
                            if let Some(ref addr_info) = packed_rows_addr {
                                let bpg = row_layout.planes[rp_idx].bytes_per_group;
                                if let Some(pair) = addr_info
                                    .group_plane_addr(b, r, rp_idx, blk, bpg, in_share)
                                {
                                    return Ok(pair);
                                }
                            }
                            if let Some(pair) =
                                resolve_mma16_scale_hoisted(b, r, rp_idx, blk, in_share)
                            {
                                return Ok(pair);
                            }
                            let addr = w_view.resolve_tile_and_lane(
                                AddrExpr64::Const(0),
                                AddrExpr64::param(AddrParam::Row),
                                AddrExpr64::param(AddrParam::KGroup),
                                rp_idx,
                            )?;
                            let off_expr = addr
                                .byte_offset
                                .add(AddrExpr64::Const(u64::from(in_share)))
                                .simplify();
                            let off64 = eval_addr_expr64(
                                b,
                                &off_expr,
                                &SimtAddrEnv::new()
                                    .with_k(k_val64)
                                    .with_row(SimtVal64::U32(col_r))
                                    .with_k_group(SimtVal64::U32(blk)),
                            )?;
                            Ok(rebase_global_u64(b, w_base, off64))
                        })
                    };

                // General `PackedRows` scalar sub-block body (used for `@rows8` or the
                // single trailing partial sub-block when `k_lim % group_elems != 0`).
                let emit_packed_rows_scalar_sub = |b: &B, sub_global: B::U32| -> Result<(), String> {
                    let blk = if num_sub == 1 {
                        sub_global
                    } else {
                        b.shr_u32(sub_global, b.const_u32(num_sub_shift))
                    };
                    let sub = if num_sub == 1 {
                        zero_u
                    } else {
                        b.and_u32(sub_global, b.const_u32(num_sub - 1))
                    };
                    let k_base = b.shl_u32(sub_global, b.const_u32(group_shift));
                    for r in 0..num_cols {
                        let (w_base, col_r, _) = addr_cols[r];
                        let grid_blk = if grid_kind.is_some() {
                            PackedRowsGridBlock::new(
                                b,
                                format,
                                row_layout,
                                &w_view,
                                w_base,
                                AddrExpr64::Const(0),
                                SimtVal64::Const(0),
                                k_val64,
                                n_lim.map(SimtVal64::U32).unwrap_or(SimtVal64::Const(0)),
                                SimtVal64::U32(col_r),
                                blk,
                            )?
                        } else {
                            None
                        };
                        let (scale, bias) = if let Some(ref gb) = grid_blk {
                            let sp = gb.decode_scale_parts(b, planes, sub)?;
                            (sp.scale, sp.bias)
                        } else {
                            decode_packed_rows_scale(b, r, blk, sub)?
                        };

                        let sub_dots: Vec<B::F32> = (0..tile_m)
                            .map(|_| b.alloc_f32(b.const_f32(0.0)))
                            .collect();
                        let sub_x_sums: Vec<Option<B::F32>> = (0..tile_m)
                            .map(|_| bias.map(|_| b.alloc_f32(b.const_f32(0.0))))
                            .collect();

                        if let Some(ref gb) = grid_blk {
                            if group_elems % 8 != 0 {
                                return Err(format!(
                                    "PackedRows grid format '{}' requires group_elems % 8 == 0, got {}",
                                    format.name(),
                                    group_elems
                                ));
                            }
                            let entries_per_sub = group_elems / 8;
                            let sub_entry_base = if num_sub == 1 {
                                zero_u
                            } else {
                                b.mul_u32(sub, b.const_u32(entries_per_sub))
                            };
                            for e_idx in 0..entries_per_sub {
                                let entry_in_pkt = if e_idx == 0 {
                                    sub_entry_base
                                } else {
                                    b.add_u32(sub_entry_base, b.const_u32(e_idx))
                                };
                                let raw_entry = gb.load_entry(b, entry_in_pkt)?;
                                for lane in 0..8u32 {
                                    let j = e_idx * 8 + lane;
                                    let k_idx = if j == 0 {
                                        k_base
                                    } else {
                                        b.add_u32(k_base, b.const_u32(j))
                                    };
                                    let do_lane = |b: &B| -> Result<(), String> {
                                        let q = gb.decode_lane_f32(
                                            b,
                                            raw_entry,
                                            b.const_u32(lane),
                                        )?;
                                        for mi in 0..tile_m {
                                            let x = load_dense_elem_f32(
                                                b,
                                                x_row_srcs[mi],
                                                k_idx,
                                                x_dtype,
                                                false,
                                            )?;
                                            b.assign_f32(
                                                sub_dots[mi],
                                                b.fma_f32(q, x, sub_dots[mi]),
                                            );
                                            if let Some(xs) = sub_x_sums[mi] {
                                                b.assign_f32(xs, b.add_f32(xs, x));
                                            }
                                        }
                                        Ok(())
                                    };
                                    if needs_k_guard {
                                        let in_k = b.cmp_u32(SimtCmp::Lt, k_idx, k_lim);
                                        b.if_else(in_k, do_lane, |_| Ok(()))?;
                                    } else {
                                        do_lane(b)?;
                                    }
                                }
                            }
                        } else {
                            b.for_loop_u32(zero_u, group_elems_u, one_u, None, |b, j| {
                                let k_idx = b.add_u32(k_base, j);
                                let do_elem = |b: &B| -> Result<(), String> {
                                    let mut raw_code: Option<B::U32> = None;
                                    let code_env = SimtAddrEnv::new()
                                        .with_k(k_val64)
                                        .with_row(SimtVal64::U32(col_r))
                                        .with_col_k(SimtVal64::U32(k_idx));
                                    for &(cp_idx, shift, bits) in &code_planes {
                                        let (addr, bit_shift_expr) = w_view.resolve_code_element(
                                            AddrExpr64::Const(0),
                                            AddrExpr64::param(AddrParam::Row),
                                            AddrExpr64::param(AddrParam::ColK),
                                            cp_idx,
                                        )?;
                                        let off64 =
                                            eval_addr_expr64(b, &addr.byte_offset, &code_env)?;
                                        let bit_shift =
                                            eval_addr_expr64(b, &bit_shift_expr, &code_env)?
                                                .low_u32(b);
                                        let (c_base, c_off) = rebase_global_u64(b, w_base, off64);
                                        let byte = b.ld_global_u8(c_base, c_off);
                                        let mask =
                                            if bits == 8 { 0xFFu32 } else { (1u32 << bits) - 1 };
                                        let piece = b.and_u32(
                                            b.shr_u32(byte, bit_shift),
                                            b.const_u32(mask),
                                        );
                                        let shifted = if shift == 0 {
                                            piece
                                        } else {
                                            b.shl_u32(piece, b.const_u32(shift))
                                        };
                                        raw_code = Some(match raw_code {
                                            None => shifted,
                                            Some(prev) => b.or_u32(prev, shifted),
                                        });
                                    }
                                    let q = decode_code_f32(
                                        b,
                                        planes.code_semantics,
                                        raw_code.expect("non-empty code_planes"),
                                    )?;
                                    for mi in 0..tile_m {
                                        let x = load_dense_elem_f32(
                                            b,
                                            x_row_srcs[mi],
                                            k_idx,
                                            x_dtype,
                                            false,
                                        )?;
                                        b.assign_f32(sub_dots[mi], b.fma_f32(q, x, sub_dots[mi]));
                                        if let Some(xs) = sub_x_sums[mi] {
                                            b.assign_f32(xs, b.add_f32(xs, x));
                                        }
                                    }
                                    Ok(())
                                };
                                if needs_k_guard {
                                    let in_k = b.cmp_u32(SimtCmp::Lt, k_idx, k_lim);
                                    b.if_else(in_k, do_elem, |_| Ok(()))
                                } else {
                                    do_elem(b)
                                }
                            })?;
                        }

                        for mi in 0..tile_m {
                            let acc = accs[mi * num_cols + r];
                            b.assign_f32(acc, b.fma_f32(scale, sub_dots[mi], acc));
                            if let (Some(bias_f), Some(xs)) = (bias, sub_x_sums[mi]) {
                                b.assign_f32(acc, b.fma_f32(bias_f, xs, acc));
                            }
                        }
                    }
                    Ok(())
                };

                if !can_vec_packed_rows && !can_vec_mma16 {
                    b.for_loop_u32(lane_init, total_subs, step_u, None, emit_packed_rows_scalar_sub)?;
                    return Ok(accs);
                }

                let is_signed_i8 = code_planes.len() == 1
                    && code_planes[0].2 == 8
                    && planes.code_semantics == CodeSemantics::SignedI8;
                let dp4a_total_bits = code_planes
                    .iter()
                    .map(|&(_, shift, bits)| shift + bits)
                    .max()
                    .unwrap_or(0);
                let use_cpu_rows8_dp4a = can_vec_packed_rows
                    && env
                        .ctx
                        .effective_quant_accum_admission()
                        .admits_i8_activation_quant(&env.ctx.policy.precision)
                    && row_layout.layout == Layout::Rows8
                    && multi_row_warp_mapping.as_ref().is_some_and(|m| {
                        m.row_layout == seismic_schedule::WarpRowLayout::LanePerRow
                    })
                    && group_elems % 4 == 0
                    && (is_signed_i8
                        || (dp4a_total_bits >= 1
                            && dp4a_total_bits <= 7
                            && matches!(
                                planes.code_semantics,
                                CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                            )));

                if use_cpu_rows8_dp4a {
                    let has_bias = scale_layout_has_bias(planes.scale_layout);
                    let num_quads = (group_elems / 4) as usize;
                    // On AVX-512 VNNI (`vpdpbusd` = u8 x s8 -> s32), hoist Q8_0's
                    // `-128 * sum_i32(x_q)` sign-offset correction into exact `S32`
                    // integer arithmetic BEFORE converting to `f32`, scaling, and
                    // adding to `acc_f32` (preventing catastrophic cancellation when
                    // `acc_f32` is small relative to `128 * scale_w * x_sum`), while
                    // XORing weight bytes with `0x80` once per quad (cutting 5 insns
                    // -> 1 `vpdpbusd`/quad).
                    let hoist_s8_sign_bias = is_signed_i8 && b.prefers_u8s8_dp4a();
                    let code_offset = match planes.code_semantics {
                        CodeSemantics::Offset(off) if off != 0 => Some(-f32::from(off)),
                        _ => None,
                    };
                    let needs_x_sum = has_bias || code_offset.is_some();

                    let zero_s32 = b.const_s32(0);
                    let c_0101 = b.const_u32(0x0101_0101);
                    let c_8080 = hoist_s8_sign_bias.then(|| b.const_u32(0x8080_8080));
                    let x_sub_stride_bytes = u64::from(group_elems) * u64::from(x_elem_bytes);

                    // If the scheduler hoisted activation quantization into a preceding 1-pass
                    // `PreQuantizeActI8` stage, keep only a single row-0 base pointer
                    // `qx_base0`, one `qx_row_stride_bytes` stride, and `last_valid_mi` live
                    // across the K-loop (3 GPRs instead of `2 * tile_m` = 16 GPRs at `tile_m=8`).
                    let prequant_rows: Option<(B::U64, B::U64, Option<B::U32>, u32)> = if offsets
                        .x_row_base
                        .is_none()
                        && offsets.x_col_base.is_none()
                        && x_row_srcs.iter().all(|s| matches!(s, DenseRowSource::Global(_)))
                    {
                        if let Some(pq_spec) = env.prequant_act_for(x_tensor, group_elems) {
                            let pkt_row_stride_expr = pq_spec.packet_row_stride_groups();
                            if sym_expr_in_scope(&pkt_row_stride_expr, env) {
                                let qx_base = env.buf_base(b, pq_spec.dst_scratch_tensor)?;
                                let packet_bytes = pq_spec.packet_bytes;
                                let pkt_row_stride_groups64 =
                                    eval_sym_expr_u64(b, &pkt_row_stride_expr, env)?;
                                let pkt64 = b.const_u64(u64::from(packet_bytes));
                                let qx_row_stride_bytes =
                                    b.mul_u64(pkt_row_stride_groups64, pkt64);
                                let row0_bytes64 = mul_u64_by_u32_exact(
                                    b,
                                    qx_row_stride_bytes,
                                    clamped_rows[0],
                                );
                                let qx_base0 = b.add_base_u64(qx_base, row0_bytes64);
                                let last_valid_mi = m_lim.map(|m_u| {
                                    let in_m = b.cmp_u32(SimtCmp::Lt, m_base, m_u);
                                    let rem_m = b.selp_u32(b.sub_u32(m_u, m_base), one_u, in_m);
                                    b.sub_u32(rem_m, one_u)
                                });
                                Some((qx_base0, qx_row_stride_bytes, last_valid_mi, packet_bytes))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    let rows8_span_addr = |b: &B, r: usize, blk: B::U32, rp_idx: usize| -> Result<(B::U64, B::U32), String> {
                        let span_stride = u64::from(row_layout.planes[rp_idx].bytes_per_group) * 8;
                        if let Some((_, ref gbases)) = rows8_hoisted {
                            if let Some(&base) = gbases[r].get(&rp_idx) {
                                let blk_off64 =
                                    mul_u64_by_u32_exact(b, b.const_u64(span_stride), blk);
                                return Ok((b.add_base_u64(base, blk_off64), zero_u));
                            }
                        }
                        let addr = w_view.resolve_tile_and_lane(
                            AddrExpr64::Const(0),
                            AddrExpr64::param(AddrParam::Row),
                            AddrExpr64::param(AddrParam::KGroup),
                            rp_idx,
                        )?;
                        let off64 = eval_addr_expr64(
                            b,
                            &addr.byte_offset,
                            &SimtAddrEnv::new()
                                .with_k(k_val64)
                                .with_row(SimtVal64::U32(addr_cols[r].1))
                                .with_k_group(SimtVal64::U32(blk)),
                        )?;
                        Ok(rebase_global_u64(b, addr_cols[r].0, off64))
                    };

                    let emit_dp4a_sub = |b: &B,
                                         sub_global: B::U32,
                                         blk: B::U32,
                                         sub: B::U32,
                                         preloaded: Option<&[Option<(B::F32, Option<B::F32>)>]>,
                                         hoisted_spans: Option<&[HashMap<usize, (B::U64, B::U32)>]>,
                                         deferred_accs: Option<(&[B::F32], &[Option<B::F32>])>|
                     -> Result<(), String> {
                        let mut x_q4: Vec<Vec<B::U32>> = Vec::new();
                        let mut x_scales: Vec<B::F32> = Vec::new();
                        let mut x_sums: Vec<Option<B::F32>> = Vec::new();
                        let scale_off_u = b.const_u32(group_elems);
                        let sum_off_u = b.const_u32(group_elems + 4);
                        // When activations are pre-quantized in L1 (`prequant_rows`), compute only
                        // the single row-0 sub-block base `qx_sub_base0` and index row `mi` via
                        // `qx_sub_base0 + min(mi, last_valid_mi) * qx_row_stride_bytes` so live
                        // scalar GPRs drop from `2 * tile_m` (16 at `tile_m=8`) down to 3.
                        let qx_sub_base: Option<(B::U64, B::U64, Option<B::U32>)> =
                            if let Some((qx_base0, qx_row_stride_bytes, last_valid_mi, packet_bytes)) =
                                prequant_rows
                            {
                                let qx_sub_off64 = mul_u64_by_u32_exact(
                                    b,
                                    b.const_u64(u64::from(packet_bytes)),
                                    sub_global,
                                );
                                let sub_base0 = b.add_base_u64(qx_base0, qx_sub_off64);
                                Some((sub_base0, qx_row_stride_bytes, last_valid_mi))
                            } else {
                                let k_base = b.shl_u32(sub_global, b.const_u32(group_shift));
                                let x_byte_off64 = mul_u64_by_u32_exact(
                                    b,
                                    b.const_u64(x_sub_stride_bytes),
                                    sub_global,
                                );
                                x_q4.reserve(tile_m);
                                x_scales.reserve(tile_m);
                                x_sums.reserve(tile_m);
                                for mi in 0..tile_m {
                                    if let DenseRowSource::Global(x_base) = x_row_srcs[mi] {
                                        let x_sub_base = b.add_base_u64(x_base, x_byte_off64);
                                        if let Some((q4_words, x_scale, x_sum)) = b
                                            .quantize_subblock_i8(
                                                x_sub_base,
                                                zero_u,
                                                x_dtype,
                                                group_elems,
                                                needs_x_sum,
                                            )
                                        {
                                            x_q4.push(q4_words);
                                            x_scales.push(x_scale);
                                            x_sums.push(x_sum);
                                            continue;
                                        }
                                    }
                                    let (sub_src, sub_k_base) = match x_row_srcs[mi] {
                                        DenseRowSource::Global(x_base) => (
                                            DenseRowSource::Global(
                                                b.add_base_u64(x_base, x_byte_off64),
                                            ),
                                            zero_u,
                                        ),
                                        other => (other, k_base),
                                    };
                                    let mut flat_vals: Vec<B::F32> =
                                        Vec::with_capacity(num_quads * 4);
                                    let vec_x_load = x_aligned_16b
                                        || matches!(sub_src, DenseRowSource::Global(_));
                                    for q in 0..num_quads {
                                        let x4 = load_dense_4_f32(
                                            b,
                                            sub_src,
                                            sub_k_base,
                                            (q * 4) as u32,
                                            x_dtype,
                                            vec_x_load,
                                        )?;
                                        flat_vals.extend_from_slice(&x4);
                                    }
                                    let (q4_words, x_scale) =
                                        quantize_f32_slice_to_i8_packed(b, &flat_vals);
                                    let mut x_q_sum = zero_s32;
                                    if needs_x_sum {
                                        for &word in &q4_words {
                                            x_q_sum = b.dp4a_s32(c_0101, word, x_q_sum)?;
                                        }
                                    }
                                    let x_sum = needs_x_sum
                                        .then(|| b.mul_f32(x_scale, b.cvt_s32_to_f32(x_q_sum)));
                                    x_q4.push(q4_words);
                                    x_scales.push(x_scale);
                                    x_sums.push(x_sum);
                                }
                                None
                            };

                        // Compute each row's pre-quantized sub-block pointer ONCE per
                        // sub-block (instead of recomputing `min(mi, lim) * stride` on
                        // every column `r` and every quad `q`), while still keeping only
                        // 3 GPRs live across the K-loop.
                        let qx_row_ptrs: Option<Vec<B::U64>> =
                            qx_sub_base.map(|(sub_base0, row_stride, last_valid_mi)| {
                                let mut ptrs = Vec::with_capacity(tile_m);
                                ptrs.push(sub_base0);
                                let mut cur = sub_base0;
                                for mi in 1..tile_m {
                                    cur = match last_valid_mi {
                                        Some(lim) => {
                                            let eff_mi =
                                                b.min_u32(b.const_u32(mi as u32), lim);
                                            let row_off = mul_u64_by_u32_exact(
                                                b, row_stride, eff_mi,
                                            );
                                            b.add_base_u64(sub_base0, row_off)
                                        }
                                        None => b.add_base_u64(cur, row_stride),
                                    };
                                    ptrs.push(cur);
                                }
                                ptrs
                            });

                        // For VNNI `u8 x s8` sign-bias hoisting (`w_u8 = w_s8 ^ 0x80 = w_s8 + 128`),
                        // compute `-128 * sum_i32(qx[mi])` ONCE per row `mi` in exact `S32`
                        // integer arithmetic (`dp4a_s32(0x8080_8080, qx_word, acc)`) and seed
                        // `dot_s32` with it so the sign bias cancels in `S32` BEFORE converting
                        // to `f32`, scaling, and adding to `acc_f32`.
                        let neg_sign_bias_s32: Option<Vec<B::S32>> = if let Some(mask80) = c_8080 {
                            let mut biases = Vec::with_capacity(tile_m);
                            for mi in 0..tile_m {
                                let mut neg_bias = zero_s32;
                                for q in 0..num_quads {
                                    let x_word = if let Some(ref ptrs) = qx_row_ptrs {
                                        b.ld_global_u32(
                                            ptrs[mi],
                                            b.const_u32((q * 4) as u32),
                                            false,
                                        )
                                    } else {
                                        x_q4[mi][q]
                                    };
                                    neg_bias = b.dp4a_s32(mask80, x_word, neg_bias)?;
                                }
                                biases.push(neg_bias);
                            }
                            Some(biases)
                        } else {
                            None
                        };

                        for r in 0..num_cols {
                            // Compute per-plane 64-bit sub-block bases once, then stream each
                            // 32-bit code word lazily on its first quad (`j4 % epw == 0`) so
                            // at most ONE live vector register per code plane is held across
                            // `dp4a` accumulations (cuts live code ZMMs from 3..8 down to 1..2).
                            let mut plane_bases: Vec<(B::U64, u32, u32)> =
                                Vec::with_capacity(code_planes.len());
                            for &(cp_idx, shift, bits) in &code_planes {
                                let group_bytes = (group_elems * bits) / 8;
                                let sub_stride = u64::from(group_bytes) * 8;
                                let sub_off64 = mul_u64_by_u32_exact(
                                    b,
                                    b.const_u64(sub_stride),
                                    sub_global,
                                );
                                let hoisted_base = rows8_hoisted
                                    .as_ref()
                                    .and_then(|(cb, _)| cb[r].get(&cp_idx).copied())
                                    .ok_or_else(|| {
                                        format!(
                                            "missing hoisted Rows8 code base for plane {cp_idx}"
                                        )
                                    })?;
                                let c_base = b.add_base_u64(hoisted_base, sub_off64);
                                plane_bases.push((c_base, shift, bits));
                            }

                            let mut cur_words: Vec<Option<B::U32>> = vec![None; plane_bases.len()];
                            // Break the 4-5 cycle `vpdpbusd` / `sdot` dependency chain in two
                            // for single-row decode (`tile_m == 1, num_quads >= 2`); integer
                            // addition is exact and associative, and each half-sum is bounded
                            // by `<= 32 * 128 * 127 = 520,192 << 2^24` (bit-exact in F32).
                            let dual_acc_decode = tile_m == 1 && num_quads >= 2;
                            let dot_acc_count = if dual_acc_decode { 2 } else { tile_m };
                            let mut dot_s32 = vec![zero_s32; dot_acc_count];
                            if let Some(ref biases) = neg_sign_bias_s32 {
                                if dual_acc_decode {
                                    dot_s32[0] = biases[0];
                                } else {
                                    for mi in 0..tile_m {
                                        dot_s32[mi] = biases[mi];
                                    }
                                }
                            }
                            for q in 0..num_quads {
                                let j4 = q * 4;
                                let mut q_word: Option<B::U32> = None;
                                for (pi, &(c_base, shift, bits)) in plane_bases.iter().enumerate() {
                                    let epw = (32 / bits) as usize;
                                    if j4 % epw == 0 {
                                        let c_idx = j4 / epw;
                                        let w_off = b.const_u32((c_idx * 32) as u32);
                                        cur_words[pi] =
                                            Some(b.ld_global_u32(c_base, w_off, streaming_loads));
                                    }
                                    let w = cur_words[pi].expect("streamed code word initialized");
                                    let piece = if bits == 8 && shift == 0 {
                                        w
                                    } else {
                                        let shift_in_byte =
                                            (((j4 % epw) / 4) as u32) * bits;
                                        let net_shift = (shift as i32) - (shift_in_byte as i32);
                                        let shifted = if net_shift == 0 {
                                            w
                                        } else if net_shift > 0 {
                                            b.shl_u32(w, b.const_u32(net_shift as u32))
                                        } else {
                                            b.shr_u32(w, b.const_u32((-net_shift) as u32))
                                        };
                                        let final_mask =
                                            (((1u32 << bits) - 1) << shift) * 0x0101_0101u32;
                                        b.and_u32(shifted, b.const_u32(final_mask))
                                    };
                                    q_word = Some(match q_word {
                                        None => piece,
                                        Some(prev) => b.or_u32(prev, piece),
                                    });
                                }
                                let qw = q_word.expect("non-empty code_planes");
                                let qw_dot = if let Some(mask80) = c_8080 {
                                    b.xor_u32(qw, mask80)
                                } else {
                                    qw
                                };
                                let q_byte_off = b.const_u32((q * 4) as u32);
                                for mi in 0..tile_m {
                                    let x_word = if let Some(ref ptrs) = qx_row_ptrs {
                                        b.ld_global_u32(ptrs[mi], q_byte_off, false)
                                    } else {
                                        x_q4[mi][q]
                                    };
                                    let acc_slot = if dual_acc_decode { q & 1 } else { mi };
                                    dot_s32[acc_slot] = if hoist_s8_sign_bias {
                                        b.dp4a_u8s8_s32(qw_dot, x_word, dot_s32[acc_slot])?
                                    } else {
                                        b.dp4a_s32(qw_dot, x_word, dot_s32[acc_slot])?
                                    };
                                }
                            }

                            let r_in_tile = b.and_u32(addr_cols[r].1, b.const_u32(7));
                            let defer_this_col =
                                deferred_accs.is_some() && preloaded.and_then(|s| s[r]).is_some();
                            let super_mode = if defer_this_col {
                                Rows8SuperFactors::Deferred
                            } else if let Some((d, sd)) = preloaded.and_then(|s| s[r]) {
                                Rows8SuperFactors::Apply(d, sd)
                            } else {
                                Rows8SuperFactors::Load
                            };
                            let (scale, bias_sl) = decode_rows8_scale_and_bias(
                                b,
                                row_layout,
                                planes.scale_layout,
                                r_in_tile,
                                sub,
                                super_mode,
                                |rp_idx| {
                                    if let Some(spans) = hoisted_spans {
                                        if let Some(&addr) = spans[r].get(&rp_idx) {
                                            return Ok(addr);
                                        }
                                    }
                                    rows8_span_addr(b, r, blk, rp_idx)
                                },
                            )?;
                            for mi in 0..tile_m {
                                let idx = mi * num_cols + r;
                                let (x_scale, x_sum) = if let Some(ref ptrs) = qx_row_ptrs {
                                    let row_ptr = ptrs[mi];
                                    let xs = b.ld_global_f32(row_ptr, scale_off_u);
                                    let xsum = needs_x_sum
                                        .then(|| b.ld_global_f32(row_ptr, sum_off_u));
                                    (xs, xsum)
                                } else {
                                    (x_scales[mi], x_sums[mi])
                                };
                                let dot_f = if dual_acc_decode {
                                    if let Some(sum_s32) = b.add_s32(dot_s32[0], dot_s32[1]) {
                                        b.cvt_s32_to_f32(sum_s32)
                                    } else {
                                        b.add_f32(
                                            b.cvt_s32_to_f32(dot_s32[0]),
                                            b.cvt_s32_to_f32(dot_s32[1]),
                                        )
                                    }
                                } else {
                                    b.cvt_s32_to_f32(dot_s32[mi])
                                };
                                let eff_scale = b.mul_f32(scale, x_scale);
                                if defer_this_col {
                                    let (sb_sc_accs, sb_mn_accs) =
                                        deferred_accs.expect("deferred_accs present");
                                    let mut next_sc = b.fma_f32(eff_scale, dot_f, sb_sc_accs[idx]);
                                    if let (Some(off), Some(xs)) = (code_offset, x_sum) {
                                        next_sc = b.fma_f32(
                                            b.mul_f32(scale, b.const_f32(off)),
                                            xs,
                                            next_sc,
                                        );
                                    }
                                    b.assign_f32(sb_sc_accs[idx], next_sc);
                                    if let (Some(mn_raw), Some(xs), Some(mn_acc)) =
                                        (bias_sl, x_sum, sb_mn_accs[idx])
                                    {
                                        b.assign_f32(mn_acc, b.fma_f32(mn_raw, xs, mn_acc));
                                    }
                                } else {
                                    let eff_bias = match (bias_sl, code_offset) {
                                        (Some(bs), Some(off)) => {
                                            Some(b.fma_f32(scale, b.const_f32(off), bs))
                                        }
                                        (Some(bs), None) => Some(bs),
                                        (None, Some(off)) => {
                                            Some(b.mul_f32(scale, b.const_f32(off)))
                                        }
                                        (None, None) => None,
                                    };
                                    let next = b.fma_f32(eff_scale, dot_f, accs[idx]);
                                    if let (Some(eb), Some(xs)) = (eff_bias, x_sum) {
                                        b.assign_f32(accs[idx], b.fma_f32(eb, xs, next));
                                    } else {
                                        b.assign_f32(accs[idx], next);
                                    }
                                }
                            }
                        }
                        Ok(())
                    };

                    let prefetch_stages = match &node.kind {
                        seismic_schedule::ScheduledNodeKind::Contract { stages, .. } => {
                            u32::from(*stages)
                        }
                        seismic_schedule::ScheduledNodeKind::ControlOrScalar { .. }
                        | seismic_schedule::ScheduledNodeKind::ExactOrderedParallelOut { .. }
                        | seismic_schedule::ScheduledNodeKind::PartitionedReduce { .. }
                        | seismic_schedule::ScheduledNodeKind::ChunkedWy { .. }
                        | seismic_schedule::ScheduledNodeKind::MatrixChunkedWy { .. }
                        | seismic_schedule::ScheduledNodeKind::PreQuantizeActI8 { .. } => 0,
                    };
                    let effective_prefetch_stages = if prefetch_stages > 0 {
                        prefetch_stages
                    } else if streaming_loads {
                        1
                    } else {
                        0
                    };
                    // Software-prefetch future weight sub-blocks/super-blocks and scale
                    // planes at 64B cache-line granularity across all `num_cols` output
                    // tiles (shared single-owner helper for both `num_sub > 1` super-blocks
                    // and `num_sub == 1` formats like Q8_0 `readout_head_rows`).
                    let emit_rows8_prefetch = |b: &B, pf_sub_base: B::U32, pf_blk: B::U32| {
                        const CACHE_LINE_BYTES: u32 = 64;
                        if let Some((ref cb, ref gbases)) = rows8_hoisted {
                            for r in 0..num_cols {
                                for &(cp_idx, _shift, bits) in &code_planes {
                                    if let Some(&hoisted_base) = cb[r].get(&cp_idx) {
                                        let group_bytes = (group_elems * bits) / 8;
                                        let sub_stride = u64::from(group_bytes) * 8;
                                        let super_bytes = sub_stride * u64::from(num_sub);
                                        let pf_off64 = mul_u64_by_u32_exact(
                                            b,
                                            b.const_u64(sub_stride),
                                            pf_sub_base,
                                        );
                                        let pf_base = b.add_base_u64(hoisted_base, pf_off64);
                                        let mut off = 0u32;
                                        while u64::from(off) < super_bytes {
                                            b.prefetch_global(pf_base, b.const_u32(off));
                                            off += CACHE_LINE_BYTES;
                                        }
                                    }
                                }
                                for (rp_idx, plane) in row_layout.planes.iter().enumerate() {
                                    if let Some(&base) = gbases[r].get(&rp_idx) {
                                        let span_stride =
                                            u64::from(plane.bytes_per_group) * 8;
                                        let pf_off64 = mul_u64_by_u32_exact(
                                            b,
                                            b.const_u64(span_stride),
                                            pf_blk,
                                        );
                                        let pf_base = b.add_base_u64(base, pf_off64);
                                        let mut off = 0u32;
                                        while u64::from(off) < span_stride {
                                            b.prefetch_global(pf_base, b.const_u32(off));
                                            off += CACHE_LINE_BYTES;
                                        }
                                    }
                                }
                            }
                        }
                    };

                    if num_sub > 1 && const_step_threads == Some(1) {
                        // Hoist super-block `d`/`dmin` loads ONCE per 256-elem super-block `blk`
                        // (8× fewer `sv_ld_global_u16` + FP16->F32 converts on Q4_K, 16× on Q6_K).
                        let full_blks = b.shr_u32(full_subs, b.const_u32(num_sub_shift));
                        let num_sub_u = b.const_u32(num_sub);
                        b.for_loop_u32(zero_u, full_blks, one_u, None, |b, blk| {
                            if effective_prefetch_stages > 0 {
                                let pf_blk =
                                    b.add_u32(blk, b.const_u32(effective_prefetch_stages));
                                let pf_sub_base =
                                    b.shl_u32(pf_blk, b.const_u32(num_sub_shift));
                                emit_rows8_prefetch(b, pf_sub_base, pf_blk);
                            }
                            // Hoist `rows8_span_addr(b, r, blk, rp_idx)` ONCE per super-block
                            // across all 8/16 sub-blocks (-7x 64-bit mul+add / superblock).
                            let mut hoisted_spans: Vec<HashMap<usize, (B::U64, B::U32)>> =
                                Vec::with_capacity(num_cols);
                            for r in 0..num_cols {
                                let mut m = HashMap::new();
                                for (rp_idx, plane) in row_layout.planes.iter().enumerate() {
                                    if matches!(plane.content, RowPlaneContent::Groups { .. }) {
                                        m.insert(rp_idx, rows8_span_addr(b, r, blk, rp_idx)?);
                                    }
                                }
                                hoisted_spans.push(m);
                            }
                            let mut preloaded = Vec::with_capacity(num_cols);
                            for r in 0..num_cols {
                                let r_in_tile = b.and_u32(addr_cols[r].1, b.const_u32(7));
                                preloaded.push(preload_rows8_super_factors(
                                    b,
                                    row_layout,
                                    planes.scale_layout,
                                    r_in_tile,
                                    |rp_idx| {
                                        if let Some(&addr) = hoisted_spans[r].get(&rp_idx) {
                                            return Ok(addr);
                                        }
                                        rows8_span_addr(b, r, blk, rp_idx)
                                    },
                                )?);
                            }
                            // Factor super-block `d`/`signed_dmin` multiplication outside the
                            // sub-block loop when register budget allows (-14 vmulps / Q4_K superblock).
                            let use_deferred = tile_m * num_cols <= 4
                                && preloaded.iter().any(|p| p.is_some());
                            let (sb_sc_accs, sb_mn_accs) = if use_deferred {
                                let zero_f = b.const_f32(0.0);
                                let mut sc_v = Vec::with_capacity(tile_m * num_cols);
                                let mut mn_v = Vec::with_capacity(tile_m * num_cols);
                                for _mi in 0..tile_m {
                                    for r in 0..num_cols {
                                        sc_v.push(b.alloc_f32(zero_f));
                                        let has_mn = preloaded[r].and_then(|(_, sd)| sd).is_some();
                                        mn_v.push(has_mn.then(|| b.alloc_f32(zero_f)));
                                    }
                                }
                                (Some(sc_v), Some(mn_v))
                            } else {
                                (None, None)
                            };
                            let sub_base = b.shl_u32(blk, b.const_u32(num_sub_shift));
                            // Prevent GCC/Clang from full-unrolling high-subblock, multi-plane, or
                            // high-accumulator (`tile_m * num_cols > 4`, e.g. `tile_n=32, tile_m=6`)
                            // superblock loops into one giant basic block that merges live
                            // code/scale/accumulator ranges and causes LRA spills.
                            let sub_unroll = if code_planes.len() >= 2
                                || num_sub > 8
                                || (num_sub > 1 && tile_m * num_cols > 4)
                            {
                                Some(1)
                            } else {
                                None
                            };
                            b.for_loop_u32(zero_u, num_sub_u, one_u, sub_unroll, |b, sub| {
                                let sub_global = b.or_u32(sub_base, sub);
                                let def_ref = match (&sb_sc_accs, &sb_mn_accs) {
                                    (Some(sc), Some(mn)) => Some((sc.as_slice(), mn.as_slice())),
                                    _ => None,
                                };
                                emit_dp4a_sub(
                                    b,
                                    sub_global,
                                    blk,
                                    sub,
                                    Some(&preloaded),
                                    Some(&hoisted_spans),
                                    def_ref,
                                )
                            })?;
                            if let (Some(sc_v), Some(mn_v)) = (sb_sc_accs, sb_mn_accs) {
                                for mi in 0..tile_m {
                                    for r in 0..num_cols {
                                        if let Some((d, sd_opt)) = preloaded[r] {
                                            let idx = mi * num_cols + r;
                                            let mut next = b.fma_f32(d, sc_v[idx], accs[idx]);
                                            if let (Some(sd), Some(mn_acc)) = (sd_opt, mn_v[idx]) {
                                                next = b.fma_f32(sd, mn_acc, next);
                                            }
                                            b.assign_f32(accs[idx], next);
                                        }
                                    }
                                }
                            }
                            Ok(())
                        })?;
                        let needs_rem_subs = const_k_lim
                            .is_none_or(|k_val| !(k_val / group_elems).is_multiple_of(num_sub));
                        if needs_rem_subs {
                            let rem_start = b.shl_u32(full_blks, b.const_u32(num_sub_shift));
                            b.for_loop_u32(rem_start, full_subs, one_u, None, |b, sub_global| {
                                let blk = b.shr_u32(sub_global, b.const_u32(num_sub_shift));
                                let sub = b.and_u32(sub_global, b.const_u32(num_sub - 1));
                                emit_dp4a_sub(b, sub_global, blk, sub, None, None, None)
                            })?;
                        }
                    } else {
                        // Match the 256-element super-block DRAM lookahead distance for
                        // `num_sub == 1` formats (e.g. Q8_0 `readout_head_rows`), and disable
                        // loop unrolling when `tile_m * num_cols > 4` (e.g. `tile_n=32, tile_m=6`)
                        // so GCC/Clang keeps all 12 F32 accs + 6 S32 dots spill-free in 30 ZMMs.
                        let pf_subs = if const_step_threads == Some(1) && num_sub == 1 && effective_prefetch_stages > 0 {
                            effective_prefetch_stages.saturating_mul((256 / group_elems).max(1))
                        } else {
                            0
                        };
                        let loop_unroll = if tile_m * num_cols > 4 { Some(1) } else { None };
                        b.for_loop_u32(lane_init, full_subs, step_u, loop_unroll, |b, sub_global| {
                            if pf_subs > 0 {
                                let pf_sub = b.add_u32(sub_global, b.const_u32(pf_subs));
                                emit_rows8_prefetch(b, pf_sub, pf_sub);
                            }
                            let blk = if num_sub == 1 {
                                sub_global
                            } else {
                                b.shr_u32(sub_global, b.const_u32(num_sub_shift))
                            };
                            let sub = if num_sub == 1 {
                                zero_u
                            } else {
                                b.and_u32(sub_global, b.const_u32(num_sub - 1))
                            };
                            emit_dp4a_sub(b, sub_global, blk, sub, None, None, None)
                        })?;
                    }
                    if needs_k_guard {
                        let has_tail = b.cmp_u32(SimtCmp::Lt, full_subs, total_subs);
                        b.if_else(
                            has_tail,
                            |b| {
                                let tail_sub = full_subs;
                                let tail_owner_lane = match const_step_threads {
                                    Some(s) if s.is_power_of_two() => {
                                        b.and_u32(tail_sub, b.const_u32(s - 1))
                                    }
                                    _ => b.rem_u32(tail_sub, step_u),
                                };
                                let is_owner = b.cmp_u32(
                                    SimtCmp::Eq,
                                    tail_owner_lane,
                                    lane_init,
                                );
                                b.if_else(
                                    is_owner,
                                    |b| emit_packed_rows_scalar_sub(b, tail_sub),
                                    |_| Ok(()),
                                )
                            },
                            |_| Ok(()),
                        )?;
                    }
                    return Ok(accs);
                }

                // Sub-warp coalesced GPU `dp4a.s32.s32` fast path for `PackedRows`
                // 8-bit 32-element formats (`q8g32s@rows16`, `q8g32s@rows8`):
                // - Assigns 8 contiguous lanes per 32-element group (`sub_warps_per_group = sg / 8 = 4`,
                //   `sub_lane = lane_id & 7`, `sub_warp_in_group = lane_id >> 3`), so for `Rows16`
                //   all 32 lanes of a warp load 128 contiguous weight bytes in a single coalesced
                //   `ld.global.u32` per output row (100% cache-line efficiency) and 128 contiguous
                //   activation elements (`ld.global.v4.u32` for F32 / `v2.u32` for F16).
                // - Reuses `quantize_subwarp8_x4_to_i8_packed` ONCE per 32-element group (with
                //   IEEE-754 NaN/Inf propagation via `x_scale = NaN`) across all `num_cols` rows,
                //   then accumulates via hardware `dp4a.s32.s32`.
                // - Strictly gated on non-`Exact` `QuantizedActI8` admission and `dp4a`-capable
                //   GPU targets (Metal, CPU, and `Exact`/`WideF32` stay on their exact F32 paths).
                let phys_sg = b.subgroup_size();
                let is_cpu_simd = b.native_simd_lanes() > 1;
                let use_cpu_u8s8_dp4a = is_cpu_simd && b.prefers_u8s8_dp4a();
                let use_gpu_packed_rows_q8_dp4a = can_vec_packed_rows
                    && (supports_gpu_signed_dp4a_subwarp(b)
                        || (is_cpu_simd && (b.supports_signed_dp4a() || b.prefers_u8s8_dp4a())))
                    && admit_dot
                    && matches!(row_layout.layout, Layout::Rows16 | Layout::Rows8)
                    && code_planes.len() == 1
                    && code_planes[0].1 == 0
                    && code_planes[0].2 == 8
                    && group_elems == 32
                    && num_sub == 1
                    && elems_per_block == 32
                    && matches!(
                        planes.code_semantics,
                        CodeSemantics::SignedI8 | CodeSemantics::Offset(128)
                    )
                    && !scale_layout_has_bias(planes.scale_layout)
                    && (tile_m <= 4 || (is_cpu_simd && tile_m <= 16))
                    && phys_sg >= 8
                    && phys_sg % 8 == 0
                    && block_dim_x >= phys_sg
                    && block_dim_x % phys_sg == 0
                    && step_threads_raw >= 8
                    && step_threads_raw % 8 == 0
                    && ((row_layout.layout == Layout::Rows16 && packed_rows_addr.is_some())
                        || (row_layout.layout == Layout::Rows8 && rows8_hoisted.is_some()));

                if selected_dot && !use_gpu_packed_rows_q8_dp4a {
                    return Err("selected subwarp Q8 dot violates its launch geometry".into());
                }
                if use_gpu_packed_rows_q8_dp4a {
                    let cp_idx = code_planes[0].0;
                    let sub_warps_per_group = step_threads_raw / 8;
                    let blk_step_u = match split_parts_u {
                        Some(parts_u) => b.mul_u32(b.const_u32(sub_warps_per_group), parts_u),
                        None => b.const_u32(sub_warps_per_group),
                    };
                    let sub_lane = b.and_u32(lane_id_raw, b.const_u32(7));
                    let sub_warp_in_group = b.shr_u32(lane_id_raw, b.const_u32(3));
                    let sub_lane_elem_off = b.shl_u32(sub_lane, b.const_u32(2));
                    let rows8_word_off = (row_layout.layout == Layout::Rows8)
                        .then(|| b.shl_u32(sub_lane, b.const_u32(5)));

                    // CTA-uniform loop bounds so every warp lane executes the exact same
                    // iteration count and all `shfl_bfly_f32` calls remain 100% converged on SM70+.
                    let blk_base_init = match env.split_reduce() {
                        Some(sp)
                            if sp.role == seismic_schedule::SplitReduceRole::Partial
                                && sp.is_split() =>
                        {
                            b.mul_u32(b.ctaid_z(), b.const_u32(sub_warps_per_group))
                        }
                        _ => zero_u,
                    };
                    let full_aligned_subs = if let Some(k_val) = const_k_lim {
                        b.const_u32(
                            ((k_val / group_elems) / sub_warps_per_group) * sub_warps_per_group,
                        )
                    } else if sub_warps_per_group.is_power_of_two() {
                        b.and_u32(full_subs, b.const_u32(!(sub_warps_per_group - 1)))
                    } else {
                        let swg_u = b.const_u32(sub_warps_per_group);
                        b.mul_u32(b.div_u32(full_subs, swg_u), swg_u)
                    };
                    let needs_rem_tail = const_k_lim
                        .is_none_or(|k_val| !k_val.is_multiple_of(group_elems * sub_warps_per_group));

                    let c_8080 = b.const_u32(0x8080_8080);
                    let xor80 = if use_cpu_u8s8_dp4a {
                        (planes.code_semantics == CodeSemantics::SignedI8).then_some(c_8080)
                    } else {
                        (planes.code_semantics == CodeSemantics::Offset(128)).then_some(c_8080)
                    };
                    let zero_s32 = b.const_s32(0);
                    let neg_one_f = b.const_f32(-1.0);
                    let loop_unroll = (!is_cpu_simd && tile_m * num_cols <= 4).then_some(2);

                    b.for_loop_u32(
                        blk_base_init,
                        full_aligned_subs,
                        blk_step_u,
                        loop_unroll,
                        |b, blk_base| {
                            let blk = b.add_u32(blk_base, sub_warp_in_group);
                            let k_base = b.shl_u32(blk, b.const_u32(group_shift));
                            let k_lane = b.add_u32(k_base, sub_lane_elem_off);

                            let mut x_q4s = Vec::with_capacity(tile_m);
                            let mut x_scales = Vec::with_capacity(tile_m);
                            let mut x_neg_biases_f32 =
                                Vec::with_capacity(if use_cpu_u8s8_dp4a { tile_m } else { 0 });
                            for mi in 0..tile_m {
                                let x4 = load_dense_4_f32(
                                    b,
                                    x_row_srcs[mi],
                                    k_lane,
                                    0,
                                    x_dtype,
                                    x_aligned_16b,
                                )?;
                                let (xq4, xs) = quantize_subwarp8_x4_to_i8_packed(b, x4);
                                if use_cpu_u8s8_dp4a {
                                    // `|128 * sum(x_s8)| <= 65,024 << 2^24`, so subtracting in F32
                                    // is bit-exact and stays strictly on MixedSignedness VNNI.
                                    let pos_bias = b.dp4a_u8s8_s32(c_8080, xq4, zero_s32)?;
                                    x_neg_biases_f32
                                        .push(b.mul_f32(b.cvt_s32_to_f32(pos_bias), neg_one_f));
                                }
                                x_q4s.push(xq4);
                                x_scales.push(xs);
                            }

                            let rows8_sub_off64 = (row_layout.layout == Layout::Rows8)
                                .then(|| mul_u64_by_u32_exact(b, b.const_u64(32 * 8), blk));
                            for r in 0..num_cols {
                                let w_raw = if row_layout.layout == Layout::Rows16 {
                                    // For 8-bit `Rows16`, element `k_lane = blk*32 + sub_lane*4`
                                    // lives at byte offset `k_lane`, giving 100% 128B-coalesced
                                    // `ld.global.u32` loads across all 32 warp lanes.
                                    let (c_base, c_off) = packed_rows_addr
                                        .as_ref()
                                        .expect("packed_rows_addr checked")
                                        .plane_addr(b, r, cp_idx, k_lane);
                                    b.ld_global_u32(c_base, c_off, streaming_loads)
                                } else {
                                    let hoisted_base = rows8_hoisted
                                        .as_ref()
                                        .and_then(|(cb, _)| cb[r].get(&cp_idx).copied())
                                        .ok_or_else(|| {
                                            format!(
                                                "missing hoisted Rows8 code base for plane {cp_idx}"
                                            )
                                        })?;
                                    let c_base = b.add_base_u64(
                                        hoisted_base,
                                        rows8_sub_off64.expect("rows8_sub_off64 initialized"),
                                    );
                                    b.ld_global_u32(
                                        c_base,
                                        rows8_word_off.expect("rows8_word_off initialized"),
                                        streaming_loads,
                                    )
                                };
                                let w_q4 = match xor80 {
                                    Some(x80) => b.xor_u32(w_raw, x80),
                                    None => w_raw,
                                };
                                let (w_scale, _) = decode_packed_rows_scale(b, r, blk, zero_u)?;
                                for mi in 0..tile_m {
                                    let dot_f32 = if use_cpu_u8s8_dp4a {
                                        let dot_s32 = b.dp4a_u8s8_s32(w_q4, x_q4s[mi], zero_s32)?;
                                        b.add_f32(b.cvt_s32_to_f32(dot_s32), x_neg_biases_f32[mi])
                                    } else {
                                        let dot_s32 = b.dp4a_s32(w_q4, x_q4s[mi], zero_s32)?;
                                        b.cvt_s32_to_f32(dot_s32)
                                    };
                                    let comb_scale = b.mul_f32(w_scale, x_scales[mi]);
                                    let idx = mi * num_cols + r;
                                    b.assign_f32(
                                        accs[idx],
                                        b.fma_f32(dot_f32, comb_scale, accs[idx]),
                                    );
                                }
                            }
                            Ok(())
                        },
                    )?;

                    if needs_rem_tail {
                        let run_tail = b.and_pred(
                            b.cmp_u32(SimtCmp::Eq, lane_init, zero_u),
                            b.cmp_u32(SimtCmp::Lt, full_aligned_subs, total_subs),
                        );
                        b.if_else(
                            run_tail,
                            |b| {
                                b.for_loop_u32(
                                    full_aligned_subs,
                                    total_subs,
                                    one_u,
                                    None,
                                    emit_packed_rows_scalar_sub,
                                )
                            },
                            |_| Ok(()),
                        )?;
                    }
                    return Ok(accs);
                }

                b.for_loop_u32(lane_init, full_subs, step_u, None, |b, sub_global| {
                    let blk = if num_sub == 1 {
                        sub_global
                    } else {
                        b.shr_u32(sub_global, b.const_u32(num_sub_shift))
                    };
                    let sub = if num_sub == 1 {
                        zero_u
                    } else {
                        b.and_u32(sub_global, b.const_u32(num_sub - 1))
                    };
                    let k_base = b.shl_u32(sub_global, b.const_u32(group_shift));

                    if can_vec_packed_rows {
                        let xor80 = is_signed_i8.then(|| b.const_u32(0x8080_8080));
                        let has_bias = scale_layout_has_bias(planes.scale_layout);
                        let max_plane_group_bytes = code_planes
                            .iter()
                            .map(|&(_, _, bits)| (group_elems * bits) / 8)
                            .max()
                            .unwrap_or(0);
                        let num_chunks =
                            if row_layout.layout == Layout::Rows32 && group_elems > 32 {
                                // `Rows32` interleaves 32-element chunks across 32 rows
                                // (`ROWS32_CHUNK = 32`), so groups wider than 32 elements
                                // stream in exact 32-element contiguous chunks.
                                group_elems / 32
                            } else if row_layout.layout == Layout::Rows16 && max_plane_group_bytes > 16 {
                                // Chunk only when a single group exceeds one 16-byte (`v4.u32`)
                                // vector load, and keep every code plane's chunk a multiple of
                                // 16 bytes so `L1::no_allocate` streaming loads stay 100%
                                // sector-coalesced (e.g. `q2g64@rows16` / `q1g128@rows16` stay
                                // `num_chunks = 1` with 1x `v4.u32`, `q2g256@rows16` uses 4x 16B).
                                let mut nc = (group_elems / 32).max(1);
                                while nc > 1
                                    && !code_planes
                                        .iter()
                                        .all(|&(_, _, bits)| ((group_elems / nc) * bits) % 128 == 0)
                                {
                                    nc /= 2;
                                }
                                nc
                            } else {
                                1
                            };
                        let chunk_elems = group_elems / num_chunks;
                        let chunk_elems_shift = chunk_elems.trailing_zeros();
                        let single_sub_acc = tile_m >= 4;

                        let load_chunk_words = |b: &B,
                                                chunk_idx: Option<B::U32>,
                                                chunk_k_base: B::U32|
                         -> Result<Vec<Vec<(Vec<B::U32>, u32, u32)>>, String> {
                            let mut row_plane_words: Vec<Vec<(Vec<B::U32>, u32, u32)>> =
                                Vec::with_capacity(num_cols);
                            for r in 0..num_cols {
                                let (w_base, col_r, _) = addr_cols[r];
                                let mut pws = Vec::with_capacity(code_planes.len());
                                for &(cp_idx, shift, bits) in &code_planes {
                                    let group_bytes = (group_elems * bits) / 8;
                                    let chunk_bytes = (chunk_elems * bits) / 8;
                                    if row_layout.layout == Layout::Rows8 {
                                        // Preserve 64-bit byte offsets: in `Rows8`, each subblock
                                        // advances `group_bytes * 8` bytes across 8 interleaved rows
                                        // (e.g. 256 B for `q8g32s@rows8`), which wraps `u32` at
                                        // `k = 2^29`. Rebase the hoisted 64-bit plane pointer once
                                        // per subblock and load words at small constant offsets.
                                        let sub_stride = u64::from(group_bytes) * 8;
                                        let sub_off64 = mul_u64_by_u32_exact(
                                            b,
                                            b.const_u64(sub_stride),
                                            sub_global,
                                        );
                                        let hoisted_base = rows8_hoisted
                                            .as_ref()
                                            .and_then(|(cb, _)| cb[r].get(&cp_idx).copied())
                                            .ok_or_else(|| {
                                                format!(
                                                    "missing hoisted Rows8 code base for plane {cp_idx}"
                                                )
                                            })?;
                                        let c_base = b.add_base_u64(hoisted_base, sub_off64);
                                        let num_words = (group_bytes / 4) as usize;
                                        let mut words = Vec::with_capacity(num_words);
                                        for c_idx in 0..num_words {
                                            let w_off = b.const_u32((c_idx * 32) as u32);
                                            words.push(b.ld_global_u32(
                                                c_base,
                                                w_off,
                                                streaming_loads,
                                            ));
                                        }
                                        pws.push((words, shift, bits));
                                        continue;
                                    }
                                    let (c_base, c_off) = if let Some(ref addr_info) = packed_rows_addr {
                                        if row_layout.layout == Layout::Rows32 {
                                            addr_info
                                                .rows32_code_plane_addr(
                                                    b,
                                                    r,
                                                    cp_idx,
                                                    bits,
                                                    sub_global,
                                                    chunk_idx,
                                                    group_elems,
                                                )
                                                .ok_or_else(|| {
                                                    format!(
                                                        "missing hoisted Rows32 code base for plane {cp_idx}"
                                                    )
                                                })?
                                        } else {
                                            let sub_off = if group_bytes.is_power_of_two() {
                                                b.shl_u32(
                                                    sub_global,
                                                    b.const_u32(group_bytes.trailing_zeros()),
                                                )
                                            } else {
                                                b.mul_u32(sub_global, b.const_u32(group_bytes))
                                            };
                                            let byte_off = match chunk_idx {
                                                None => sub_off,
                                                Some(c_idx) => {
                                                    let c_off = if chunk_bytes.is_power_of_two() {
                                                        b.shl_u32(
                                                            c_idx,
                                                            b.const_u32(
                                                                chunk_bytes.trailing_zeros(),
                                                            ),
                                                        )
                                                    } else {
                                                        b.mul_u32(c_idx, b.const_u32(chunk_bytes))
                                                    };
                                                    b.add_u32(sub_off, c_off)
                                                }
                                            };
                                            addr_info.plane_addr(b, r, cp_idx, byte_off)
                                        }
                                    } else {
                                        let code_env = SimtAddrEnv::new()
                                            .with_k(k_val64)
                                            .with_row(SimtVal64::U32(col_r))
                                            .with_col_k(SimtVal64::U32(chunk_k_base));
                                        let (addr, _) = w_view.resolve_code_element(
                                            AddrExpr64::Const(0),
                                            AddrExpr64::param(AddrParam::Row),
                                            AddrExpr64::param(AddrParam::ColK),
                                            cp_idx,
                                        )?;
                                        let off64 =
                                            eval_addr_expr64(b, &addr.byte_offset, &code_env)?;
                                        rebase_global_u64(b, w_base, off64)
                                    };
                                    let proven_align = cap_w_align(match row_layout.layout {
                                        Layout::Rows16 => gcd_u32(16, chunk_bytes),
                                        Layout::Rows32 => {
                                            let rows32_chunk_bytes = (32 * bits) / 8;
                                            gcd_u32(
                                                gcd_u32(16, rows32_chunk_bytes),
                                                group_bytes,
                                            )
                                        }
                                        _ => 4,
                                    });
                                    let words = load_contiguous_u32_words(
                                        b,
                                        c_base,
                                        c_off,
                                        None,
                                        (chunk_bytes / 4) as usize,
                                        proven_align,
                                        false,
                                        false,
                                        streaming_loads,
                                    )?;
                                    pws.push((words, shift, bits));
                                }
                                row_plane_words.push(pws);
                            }
                            Ok(row_plane_words)
                        };

                        let use_f16x2_swar = num_chunks == 1
                            && (x_dtype == DType::F16
                                || (x_dtype == DType::BF16 && b.supports_native_f16x2()))
                            && row_layout.layout != Layout::Rows8
                            && x_aligned_16b
                            && env
                                .ctx
                                .effective_quant_accum_admission()
                                .admits_f16x2(group_elems, planes.code_semantics)
                            && code_planes.len() == 1
                            && code_planes[0].2 == 4
                            && group_elems % 8 == 0
                            && matches!(
                                planes.code_semantics,
                                CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                            );

                        if use_f16x2_swar {
                            let row_plane_words = load_chunk_words(b, None, k_base)?;
                            let c000f = b.const_u32(0x000F_000F);
                            let c_magic_h2 = b.const_u32(0x6400_6400);
                            let c_one_h2 = b.bitcast_u32_to_f16x2(b.const_u32(0x3C00_3C00));
                            let neg_bias_f16 = match planes.code_semantics {
                                CodeSemantics::Unsigned => 0xE400u32, // -1024.0h
                                CodeSemantics::Offset(bias) => {
                                    // Exact FP16 encoding for -(1024 + bias), |bias| <= 16.
                                    let val = -(1024.0f32 + f32::from(bias));
                                    let bits = val.to_bits();
                                    let sign = (bits >> 16) & 0x8000;
                                    let exp = (((bits >> 23) & 0xFF) as i32 - 127 + 15) as u32;
                                    let frac = (bits >> 13) & 0x03FF;
                                    sign | (exp << 10) | frac
                                }
                                _ => unreachable!(),
                            };
                            let c_neg_bias_h2 =
                                b.bitcast_u32_to_f16x2(b.const_u32(neg_bias_f16 | (neg_bias_f16 << 16)));
                            let c_lo16 = b.const_u32(0x0000_FFFF);
                            let c_hi16 = b.const_u32(0xFFFF_0000);
                            let c4 = b.const_u32(4);
                            let c8 = b.const_u32(8);
                            let c12 = b.const_u32(12);
                            let c16 = b.const_u32(16);
                            let zero_h2 = b.bitcast_u32_to_f16x2(zero_u);
                            let mut row_dots_h2 = vec![zero_h2; tile_m * num_cols];
                            let mut x_sums_h2 = vec![zero_h2; tile_m];
                            let num_words = (group_elems / 8) as usize;
                            let x_byte_base = b.shl_u32(k_base, one_u);

                            for w_idx in 0..num_words {
                                let x_off = if w_idx == 0 {
                                    x_byte_base
                                } else {
                                    b.add_u32(x_byte_base, b.const_u32((w_idx * 16) as u32))
                                };
                                let mut xs_h2: Vec<[B::F16x2; 4]> = Vec::with_capacity(tile_m);
                                for mi in 0..tile_m {
                                    let xv = match x_row_srcs[mi] {
                                        DenseRowSource::Global(base) => {
                                            b.ld_global_v4_u32(
                                                crate::Window16B::verified(
                                                    base,
                                                    x_off,
                                                    "quant_x_aligned_16b",
                                                ),
                                                false,
                                            )
                                        }
                                        DenseRowSource::Shared(smem_base) => {
                                            b.ld_shared_u32x4(b.add_u32(smem_base, x_off))
                                        }
                                    };
                                    let [x_04, x_15] = unpack_pair_words_to_f16x2(
                                        b, xv[0], xv[2], x_dtype, c_lo16, c_hi16, c16,
                                    )?;
                                    let [x_26, x_37] = unpack_pair_words_to_f16x2(
                                        b, xv[1], xv[3], x_dtype, c_lo16, c_hi16, c16,
                                    )?;
                                    if has_bias {
                                        x_sums_h2[mi] = b.fma_f16x2(x_04, c_one_h2, x_sums_h2[mi]);
                                        x_sums_h2[mi] = b.fma_f16x2(x_15, c_one_h2, x_sums_h2[mi]);
                                        x_sums_h2[mi] = b.fma_f16x2(x_26, c_one_h2, x_sums_h2[mi]);
                                        x_sums_h2[mi] = b.fma_f16x2(x_37, c_one_h2, x_sums_h2[mi]);
                                    }
                                    xs_h2.push([x_04, x_15, x_26, x_37]);
                                }
                                for r in 0..num_cols {
                                    let w = row_plane_words[r][0].0[w_idx];
                                    let q04 = b.fma_f16x2(
                                        b.bitcast_u32_to_f16x2(b.lop3_u32(w, c000f, c_magic_h2, 0xEA)),
                                        c_one_h2,
                                        c_neg_bias_h2,
                                    );
                                    let q15 = b.fma_f16x2(
                                        b.bitcast_u32_to_f16x2(b.lop3_u32(
                                            b.shr_u32(w, c4),
                                            c000f,
                                            c_magic_h2,
                                            0xEA,
                                        )),
                                        c_one_h2,
                                        c_neg_bias_h2,
                                    );
                                    let q26 = b.fma_f16x2(
                                        b.bitcast_u32_to_f16x2(b.lop3_u32(
                                            b.shr_u32(w, c8),
                                            c000f,
                                            c_magic_h2,
                                            0xEA,
                                        )),
                                        c_one_h2,
                                        c_neg_bias_h2,
                                    );
                                    let q37 = b.fma_f16x2(
                                        b.bitcast_u32_to_f16x2(b.lop3_u32(
                                            b.shr_u32(w, c12),
                                            c000f,
                                            c_magic_h2,
                                            0xEA,
                                        )),
                                        c_one_h2,
                                        c_neg_bias_h2,
                                    );
                                    for mi in 0..tile_m {
                                        let idx = mi * num_cols + r;
                                        let d = b.fma_f16x2(q04, xs_h2[mi][0], row_dots_h2[idx]);
                                        let d = b.fma_f16x2(q15, xs_h2[mi][1], d);
                                        let d = b.fma_f16x2(q26, xs_h2[mi][2], d);
                                        row_dots_h2[idx] = b.fma_f16x2(q37, xs_h2[mi][3], d);
                                    }
                                }
                            }

                            let x_sum_vals: Vec<Option<B::F32>> = x_sums_h2
                                .into_iter()
                                .map(|xh| has_bias.then(|| b.f16x2_sum_to_f32(xh)))
                                .collect();
                            for r in 0..num_cols {
                                let (scale, bias) = decode_packed_rows_scale(b, r, blk, sub)?;
                                for mi in 0..tile_m {
                                    let idx = mi * num_cols + r;
                                    let sub_dot = b.f16x2_sum_to_f32(row_dots_h2[idx]);
                                    let next = b.fma_f32(scale, sub_dot, accs[idx]);
                                    if let (Some(bias_f), Some(xs)) = (bias, x_sum_vals[mi]) {
                                        b.assign_f32(accs[idx], b.fma_f32(bias_f, xs, next));
                                    } else {
                                        b.assign_f32(accs[idx], next);
                                    }
                                }
                            }
                            return Ok(());
                        }

                        // Load contiguous code words per row (per 32-element chunk when
                        // `group_elems > 32` on `Rows16`), then stream 4 elements at a time
                        // into 2-accumulator FMA (reusing each 4-element `X` vector and a single
                        // shared `SubblockXSum` across all `num_cols` rows; scale decode is
                        // deferred until after the FMA loop to minimize peak live registers).
                        let emit_swar_chunk =
                            |b: &B,
                             chunk_idx: Option<B::U32>,
                             row_sub_accs: &mut [SubblockDot<B>],
                             shared_x_sums: &mut [SubblockXSum<B>]|
                             -> Result<(), String> {
                                let chunk_k_base = match chunk_idx {
                                    None => k_base,
                                    Some(c_idx) => {
                                        b.add_u32(k_base, b.shl_u32(c_idx, b.const_u32(chunk_elems_shift)))
                                    }
                                };
                                let row_plane_words = load_chunk_words(b, chunk_idx, chunk_k_base)?;

                                if code_planes.len() == 1 {
                                    let bits = code_planes[0].2 as u8;
                                    let elems_per_word = (32 / u32::from(bits)) as usize;
                                    for j4 in (0..(chunk_elems as usize)).step_by(4) {
                                        let w_idx = j4 / elems_per_word;
                                        let base_bit =
                                            ((j4 % elems_per_word) as u32) * u32::from(bits);
                                        if num_cols == 1 {
                                            // Single-column-per-lane (`LanePerRow` or `rows_per_warp == 1`):
                                            // decode `q4` once, then stream `x4` per `mi` so `tile_m * 4`
                                            // activation registers are never simultaneously live.
                                            let w_raw = row_plane_words[0][0].0[w_idx];
                                            let word = match xor80 {
                                                Some(x80) => b.xor_u32(w_raw, x80),
                                                None => w_raw,
                                            };
                                            let q4 = if row_layout.layout == Layout::Rows8 {
                                                let shift_in_byte = (((j4 % elems_per_word) / 4)
                                                    as u32)
                                                    * u32::from(bits);
                                                decode_4_byte_lanes_from_word(
                                                    b,
                                                    word,
                                                    shift_in_byte,
                                                    bits,
                                                    planes.code_semantics,
                                                    is_signed_i8,
                                                )?
                                            } else {
                                                decode_4_seq_from_word(
                                                    b,
                                                    word,
                                                    base_bit,
                                                    bits,
                                                    planes.code_semantics,
                                                    is_signed_i8,
                                                )?
                                            };
                                            for mi in 0..tile_m {
                                                let x4 = load_dense_4_f32(
                                                    b,
                                                    x_row_srcs[mi],
                                                    chunk_k_base,
                                                    j4 as u32,
                                                    x_dtype,
                                                    x_aligned_16b,
                                                )?;
                                                shared_x_sums[mi].add4(b, x4);
                                                row_sub_accs[mi].fma4(b, q4, x4);
                                            }
                                        } else {
                                            let mut x4s: Vec<[B::F32; 4]> =
                                                Vec::with_capacity(tile_m);
                                            for mi in 0..tile_m {
                                                let x4 = load_dense_4_f32(
                                                    b,
                                                    x_row_srcs[mi],
                                                    chunk_k_base,
                                                    j4 as u32,
                                                    x_dtype,
                                                    x_aligned_16b,
                                                )?;
                                                shared_x_sums[mi].add4(b, x4);
                                                x4s.push(x4);
                                            }
                                            for r in 0..num_cols {
                                                let w_raw = row_plane_words[r][0].0[w_idx];
                                                let word = match xor80 {
                                                    Some(x80) => b.xor_u32(w_raw, x80),
                                                    None => w_raw,
                                                };
                                                let q4 = if row_layout.layout == Layout::Rows8 {
                                                    let shift_in_byte = (((j4 % elems_per_word)
                                                        / 4)
                                                        as u32)
                                                        * u32::from(bits);
                                                    decode_4_byte_lanes_from_word(
                                                        b,
                                                        word,
                                                        shift_in_byte,
                                                        bits,
                                                        planes.code_semantics,
                                                        is_signed_i8,
                                                    )?
                                                } else {
                                                    decode_4_seq_from_word(
                                                        b,
                                                        word,
                                                        base_bit,
                                                        bits,
                                                        planes.code_semantics,
                                                        is_signed_i8,
                                                    )?
                                                };
                                                for mi in 0..tile_m {
                                                    row_sub_accs[mi * num_cols + r]
                                                        .fma4(b, q4, x4s[mi]);
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    let total_bits = code_planes
                                        .iter()
                                        .map(|&(_, s, bits)| s + bits)
                                        .max()
                                        .unwrap_or(4);
                                    let total_mask = if total_bits >= 8 {
                                        0xFFu32
                                    } else {
                                        (1u32 << total_bits) - 1
                                    };
                                    for j4 in (0..(chunk_elems as usize)).step_by(4) {
                                        if num_cols == 1 {
                                            let mut q4 = [b.const_f32(0.0); 4];
                                            for lane in 0..4usize {
                                                let j = j4 + lane;
                                                let mut raw_code: Option<B::U32> = None;
                                                for (words, shift, bits) in &row_plane_words[0] {
                                                    let epw = (32 / *bits) as usize;
                                                    let w = words[j / epw];
                                                    let bit_pos =
                                                        if row_layout.layout == Layout::Rows8 {
                                                            (lane as u32) * 8
                                                                + (((j % epw) as u32) / 4) * *bits
                                                        } else {
                                                            ((j % epw) as u32) * *bits
                                                        };
                                                    let shifted_w = if bit_pos == 0 {
                                                        w
                                                    } else {
                                                        b.shr_u32(w, b.const_u32(bit_pos))
                                                    };
                                                    let p_mask = if *bits == 8 {
                                                        0xFFu32
                                                    } else {
                                                        (1u32 << *bits) - 1
                                                    };
                                                    let piece =
                                                        b.and_u32(shifted_w, b.const_u32(p_mask));
                                                    let placed = if *shift == 0 {
                                                        piece
                                                    } else {
                                                        b.shl_u32(piece, b.const_u32(*shift))
                                                    };
                                                    raw_code = Some(match raw_code {
                                                        None => placed,
                                                        Some(prev) => b.or_u32(prev, placed),
                                                    });
                                                }
                                                q4[lane] = decode_swar_code_f32(
                                                    b,
                                                    planes.code_semantics,
                                                    raw_code.expect("non-empty code_planes"),
                                                    total_mask,
                                                    false,
                                                )?;
                                            }
                                            for mi in 0..tile_m {
                                                let x4 = load_dense_4_f32(
                                                    b,
                                                    x_row_srcs[mi],
                                                    chunk_k_base,
                                                    j4 as u32,
                                                    x_dtype,
                                                    x_aligned_16b,
                                                )?;
                                                shared_x_sums[mi].add4(b, x4);
                                                row_sub_accs[mi].fma4(b, q4, x4);
                                            }
                                        } else {
                                            let mut x4s: Vec<[B::F32; 4]> =
                                                Vec::with_capacity(tile_m);
                                            for mi in 0..tile_m {
                                                let x4 = load_dense_4_f32(
                                                    b,
                                                    x_row_srcs[mi],
                                                    chunk_k_base,
                                                    j4 as u32,
                                                    x_dtype,
                                                    x_aligned_16b,
                                                )?;
                                                shared_x_sums[mi].add4(b, x4);
                                                x4s.push(x4);
                                            }
                                            for r in 0..num_cols {
                                                let mut q4 = [b.const_f32(0.0); 4];
                                                for lane in 0..4usize {
                                                    let j = j4 + lane;
                                                    let mut raw_code: Option<B::U32> = None;
                                                    for (words, shift, bits) in &row_plane_words[r]
                                                    {
                                                        let epw = (32 / *bits) as usize;
                                                        let w = words[j / epw];
                                                        let bit_pos =
                                                            if row_layout.layout == Layout::Rows8 {
                                                                (lane as u32) * 8
                                                                    + (((j % epw) as u32) / 4)
                                                                        * *bits
                                                            } else {
                                                                ((j % epw) as u32) * *bits
                                                            };
                                                        let shifted_w = if bit_pos == 0 {
                                                            w
                                                        } else {
                                                            b.shr_u32(w, b.const_u32(bit_pos))
                                                        };
                                                        let p_mask = if *bits == 8 {
                                                            0xFFu32
                                                        } else {
                                                            (1u32 << *bits) - 1
                                                        };
                                                        let piece = b.and_u32(
                                                            shifted_w,
                                                            b.const_u32(p_mask),
                                                        );
                                                        let placed = if *shift == 0 {
                                                            piece
                                                        } else {
                                                            b.shl_u32(piece, b.const_u32(*shift))
                                                        };
                                                        raw_code = Some(match raw_code {
                                                            None => placed,
                                                            Some(prev) => b.or_u32(prev, placed),
                                                        });
                                                    }
                                                    q4[lane] = decode_swar_code_f32(
                                                        b,
                                                        planes.code_semantics,
                                                        raw_code.expect("non-empty code_planes"),
                                                        total_mask,
                                                        false,
                                                    )?;
                                                }
                                                for mi in 0..tile_m {
                                                    row_sub_accs[mi * num_cols + r]
                                                        .fma4(b, q4, x4s[mi]);
                                                }
                                            }
                                        }
                                    }
                                }
                                Ok(())
                            };

                        if num_chunks == 1 {
                            let mut row_sub_accs = Vec::with_capacity(tile_m * num_cols);
                            for _ in 0..(tile_m * num_cols) {
                                row_sub_accs.push(SubblockDot::new_with_width(b, single_sub_acc));
                            }
                            let mut shared_x_sums: Vec<SubblockXSum<B>> = (0..tile_m)
                                .map(|_| SubblockXSum::new_with_width(b, has_bias, single_sub_acc))
                                .collect();
                            emit_swar_chunk(b, None, &mut row_sub_accs, &mut shared_x_sums)?;
                            let x_sum_vals: Vec<Option<B::F32>> =
                                shared_x_sums.into_iter().map(|s| s.finish(b)).collect();
                            for r in 0..num_cols {
                                let (scale, bias) = decode_packed_rows_scale(b, r, blk, sub)?;
                                for mi in 0..tile_m {
                                    let idx = mi * num_cols + r;
                                    row_sub_accs[idx].fold_into(
                                        b,
                                        scale,
                                        bias,
                                        x_sum_vals[mi],
                                        accs[idx],
                                    );
                                }
                            }
                        } else {
                            let chunk_dots: Vec<B::F32> = (0..(tile_m * num_cols))
                                .map(|_| b.alloc_f32(b.const_f32(0.0)))
                                .collect();
                            let chunk_x_sums: Vec<Option<B::F32>> = (0..tile_m)
                                .map(|_| has_bias.then(|| b.alloc_f32(b.const_f32(0.0))))
                                .collect();
                            b.for_loop_u32(
                                zero_u,
                                b.const_u32(num_chunks),
                                one_u,
                                None,
                                |b, c_idx| {
                                    let mut row_sub_accs = Vec::with_capacity(tile_m * num_cols);
                                    for _ in 0..(tile_m * num_cols) {
                                        row_sub_accs
                                            .push(SubblockDot::new_with_width(b, single_sub_acc));
                                    }
                                    let mut shared_x_sums: Vec<SubblockXSum<B>> = (0..tile_m)
                                        .map(|_| {
                                            SubblockXSum::new_with_width(
                                                b,
                                                has_bias,
                                                single_sub_acc,
                                            )
                                        })
                                        .collect();
                                    emit_swar_chunk(
                                        b,
                                        Some(c_idx),
                                        &mut row_sub_accs,
                                        &mut shared_x_sums,
                                    )?;
                                    for idx in 0..(tile_m * num_cols) {
                                        let partial = row_sub_accs[idx].sum(b);
                                        b.assign_f32(
                                            chunk_dots[idx],
                                            b.add_f32(chunk_dots[idx], partial),
                                        );
                                    }
                                    for mi in 0..tile_m {
                                        if let (Some(dst), Some(val)) =
                                            (chunk_x_sums[mi], shared_x_sums[mi].finish(b))
                                        {
                                            b.assign_f32(dst, b.add_f32(dst, val));
                                        }
                                    }
                                    Ok(())
                                },
                            )?;
                            for r in 0..num_cols {
                                let (scale, bias) = decode_packed_rows_scale(b, r, blk, sub)?;
                                for mi in 0..tile_m {
                                    let idx = mi * num_cols + r;
                                    let next = b.fma_f32(scale, chunk_dots[idx], accs[idx]);
                                    if let (Some(bias_f), Some(xs)) = (bias, chunk_x_sums[mi]) {
                                        b.assign_f32(accs[idx], b.fma_f32(bias_f, xs, next));
                                    } else {
                                        b.assign_f32(accs[idx], next);
                                    }
                                }
                            }
                        }
                        return Ok(());
                    }

                    if can_vec_mma16 {
                        let has_bias = scale_layout_has_bias(planes.scale_layout);
                        let mut row_sub_accs: Vec<SubblockDot<B>> =
                            (0..(tile_m * num_cols)).map(|_| SubblockDot::new(b)).collect();
                        let mut shared_x_sums: Vec<SubblockXSum<B>> =
                            (0..tile_m).map(|_| SubblockXSum::new(b, has_bias)).collect();

                        let tile_idx_expr = AddrExpr64::param(AddrParam::Row).div_const(16);
                        let k_block_expr = AddrExpr64::param(AddrParam::ColK).div_const(64);

                        if row_layout.fp4_mma {
                            let cp_idx = code_planes[0].0;
                            let s_base_expr =
                                AddrExpr64::param(AddrParam::ColK).rem_const(32).div_const(8);
                            let lane_0_expr = AddrExpr64::param(AddrParam::Row)
                                .rem_const(8)
                                .mul_const(4)
                                .add(s_base_expr);
                            let lane_addr_0 = w_view.resolve_mma16_code_lane(
                                AddrExpr64::Const(0),
                                tile_idx_expr,
                                k_block_expr,
                                lane_0_expr,
                                cp_idx,
                            )?;
                            let chunks = (group_elems / 8) as usize;
                            let c_base_k = b.and_u32(k_base, b.const_u32(63));
                            let word_half_k =
                                b.shl_u32(b.shr_u32(c_base_k, b.const_u32(5)), one_u);
                            let mut row_words: Vec<Vec<B::U32>> = Vec::with_capacity(num_cols);
                            for r in 0..num_cols {
                                let (w_base, col_r, _) = addr_cols[r];
                                let r_hi = b.shr_u32(
                                    b.and_u32(col_r, b.const_u32(15)),
                                    b.const_u32(3),
                                );
                                let word_byte_off =
                                    b.shl_u32(b.or_u32(word_half_k, r_hi), b.const_u32(2));
                                let code_env = SimtAddrEnv::new()
                                    .with_k(k_val64)
                                    .with_row(SimtVal64::U32(col_r))
                                    .with_col_k(SimtVal64::U32(k_base));
                                let off64 =
                                    eval_addr_expr64(b, &lane_addr_0.byte_offset, &code_env)?;
                                let (c_base, c_off0) = rebase_global_u64(b, w_base, off64);
                                let c_off = b.add_u32(c_off0, word_byte_off);
                                let mut words = Vec::with_capacity(chunks);
                                for ch in 0..chunks {
                                    let off = if ch == 0 {
                                        c_off
                                    } else {
                                        b.add_u32(c_off, b.const_u32((ch as u32) * 16))
                                    };
                                    words.push(b.ld_global_u32(c_base, off, streaming_loads));
                                }
                                row_words.push(words);
                            }
                            for j4 in (0..(group_elems as usize)).step_by(4) {
                                let mut x4s: Vec<[B::F32; 4]> = Vec::with_capacity(tile_m);
                                for mi in 0..tile_m {
                                    let x4 = load_dense_4_f32(
                                        b,
                                        x_row_srcs[mi],
                                        k_base,
                                        j4 as u32,
                                        x_dtype,
                                        x_aligned_16b,
                                    )?;
                                    shared_x_sums[mi].add4(b, x4);
                                    x4s.push(x4);
                                }
                                let ch = j4 / 8;
                                let base_bit = ((j4 % 8) as u32) * 4;
                                for r in 0..num_cols {
                                    let q4 = decode_4_seq_from_word(
                                        b,
                                        row_words[r][ch],
                                        base_bit,
                                        4,
                                        planes.code_semantics,
                                        false,
                                    )?;
                                    for mi in 0..tile_m {
                                        row_sub_accs[mi * num_cols + r].fma4(b, q4, x4s[mi]);
                                    }
                                }
                            }
                        } else {
                            let (ref code_bases, ref r_his, code_fits_u32) = mma16_code_hoist
                                .as_ref()
                                .expect("hoisted for can_vec_mma16 && !fp4_mma");
                            let num_k_blocks = (group_elems / 64).max(1) as usize;
                            let steps_in_k_block = (group_elems.min(64) / 16) as usize;
                            let full_k_block = steps_in_k_block == 4;
                            let k_block_base = b.shr_u32(k_base, b.const_u32(6));
                            let step_base = if full_k_block {
                                zero_u
                            } else {
                                b.shr_u32(b.and_u32(k_base, b.const_u32(63)), b.const_u32(4))
                            };
                            let is_signed_i8 = code_planes.len() == 1
                                && code_planes[0].2 == 8
                                && planes.code_semantics == CodeSemantics::SignedI8;
                            let xor80 = is_signed_i8.then(|| b.const_u32(0x8080_8080));

                            let resolve_kb_lane_addr = |b: &B,
                                                        br: usize,
                                                        pi: usize,
                                                        bits: u32,
                                                        k_block: B::U32,
                                                        t: usize|
                             -> (B::U64, B::U32) {
                                let lane_stride = 4 * bits;
                                let k_blk_stride = 128 * bits;
                                if *code_fits_u32 {
                                    let kb_off = b.shl_u32(
                                        k_block,
                                        b.const_u32(k_blk_stride.trailing_zeros()),
                                    );
                                    let t_const = (t as u32) * lane_stride;
                                    let off = if t_const == 0 {
                                        kb_off
                                    } else {
                                        b.add_u32(kb_off, b.const_u32(t_const))
                                    };
                                    (code_bases[br][pi], off)
                                } else {
                                    let kb_base = b.add_base_u64(
                                        code_bases[br][pi],
                                        b.mul_wide_u32(k_block, b.const_u32(k_blk_stride)),
                                    );
                                    (kb_base, b.const_u32((t as u32) * lane_stride))
                                }
                            };

                            let load_t_plane_words = |b: &B,
                                                      br: usize,
                                                      pi: usize,
                                                      bits: u32,
                                                      k_block: B::U32,
                                                      t: usize|
                             -> Result<Vec<B::U32>, String> {
                                let (c_base, base_off) =
                                    resolve_kb_lane_addr(b, br, pi, bits, k_block, t);
                                let words = match bits {
                                    1 => {
                                        let w = b.ld_global_u32(c_base, base_off, streaming_loads);
                                        if full_k_block {
                                            if is_paired_mma16 {
                                                vec![w]
                                            } else {
                                                vec![b.shr_u32(w, r_his[br])]
                                            }
                                        } else {
                                            let sh_step = b.shl_u32(step_base, b.const_u32(3));
                                            let sh = if is_paired_mma16 {
                                                sh_step
                                            } else {
                                                b.add_u32(sh_step, r_his[br])
                                            };
                                            vec![b.shr_u32(w, sh)]
                                        }
                                    }
                                    2 => {
                                        if full_k_block {
                                            let raw = load_contiguous_u32_words(
                                                b,
                                                c_base,
                                                base_off,
                                                None,
                                                2,
                                                cap_w_align(8),
                                                false,
                                                false,
                                                streaming_loads,
                                            )?;
                                            if is_paired_mma16 {
                                                raw
                                            } else {
                                                let sh = b.shl_u32(r_his[br], one_u);
                                                raw.into_iter().map(|w| b.shr_u32(w, sh)).collect()
                                            }
                                        } else if steps_in_k_block == 2 {
                                            let s_off = b.add_u32(
                                                base_off,
                                                b.shl_u32(step_base, one_u),
                                            );
                                            let w =
                                                b.ld_global_u32(c_base, s_off, streaming_loads);
                                            if is_paired_mma16 {
                                                vec![w]
                                            } else {
                                                vec![b.shr_u32(w, b.shl_u32(r_his[br], one_u))]
                                            }
                                        } else {
                                            let aligned_step =
                                                b.and_u32(step_base, b.const_u32(!1u32));
                                            let s_off = b.add_u32(
                                                base_off,
                                                b.shl_u32(aligned_step, one_u),
                                            );
                                            let w =
                                                b.ld_global_u32(c_base, s_off, streaming_loads);
                                            let sh_step = b.shl_u32(
                                                b.and_u32(step_base, one_u),
                                                b.const_u32(4),
                                            );
                                            let sh = if is_paired_mma16 {
                                                sh_step
                                            } else {
                                                b.add_u32(sh_step, b.shl_u32(r_his[br], one_u))
                                            };
                                            vec![b.shr_u32(w, sh)]
                                        }
                                    }
                                    4 => {
                                        let s_off = if full_k_block {
                                            base_off
                                        } else {
                                            b.add_u32(
                                                base_off,
                                                b.shl_u32(step_base, b.const_u32(2)),
                                            )
                                        };
                                        let raw = load_contiguous_u32_words(
                                            b,
                                            c_base,
                                            s_off,
                                            None,
                                            steps_in_k_block,
                                            cap_w_align(gcd_u32(16, (steps_in_k_block as u32) * 4)),
                                            false,
                                            false,
                                            streaming_loads,
                                        )?;
                                        if is_paired_mma16 {
                                            raw
                                        } else {
                                            let sh = b.shl_u32(r_his[br], b.const_u32(2));
                                            raw.into_iter().map(|w| b.shr_u32(w, sh)).collect()
                                        }
                                    }
                                    8 => {
                                        let s_off = if full_k_block {
                                            base_off
                                        } else {
                                            b.add_u32(
                                                base_off,
                                                b.shl_u32(step_base, b.const_u32(3)),
                                            )
                                        };
                                        let raw = load_contiguous_u32_words(
                                            b,
                                            c_base,
                                            s_off,
                                            None,
                                            2 * steps_in_k_block,
                                            cap_w_align(gcd_u32(16, (steps_in_k_block as u32) * 8)),
                                            false,
                                            false,
                                            streaming_loads,
                                        )?;
                                        if is_paired_mma16 {
                                            raw.into_iter()
                                                .map(|w| match xor80 {
                                                    Some(x80) => b.xor_u32(w, x80),
                                                    None => w,
                                                })
                                                .collect()
                                        } else {
                                            let sh = b.shl_u32(r_his[br], b.const_u32(3));
                                            raw.into_iter()
                                                .map(|w| {
                                                    let w = match xor80 {
                                                        Some(x80) => b.xor_u32(w, x80),
                                                        None => w,
                                                    };
                                                    b.shr_u32(w, sh)
                                                })
                                                .collect()
                                        }
                                    }
                                    _ => unreachable!("checked by can_vec_mma16"),
                                };
                                Ok(words)
                            };

                            let extract_slot = |words: &[B::U32],
                                                bits: u32,
                                                s_local: usize,
                                                lane: usize,
                                                r_hi_const: u32|
                             -> B::U32 {
                                let (w, base_bit) = match bits {
                                    1 => (words[0], (s_local as u32) * 8 + (lane as u32) * 2),
                                    2 => (
                                        words[s_local / 2],
                                        ((s_local % 2) as u32) * 16 + (lane as u32) * 4,
                                    ),
                                    4 => (words[s_local], (lane as u32) * 8),
                                    8 => (words[2 * s_local + (lane / 2)], ((lane % 2) as u32) * 16),
                                    _ => unreachable!("checked by can_vec_mma16"),
                                };
                                let bit_pos = base_bit + r_hi_const * bits;
                                if bit_pos == 0 {
                                    w
                                } else {
                                    b.shr_u32(w, b.const_u32(bit_pos))
                                }
                            };

                            let total_bits = code_planes
                                .iter()
                                .map(|&(_, s, bits)| s + bits)
                                .max()
                                .unwrap_or(4);
                            let total_mask =
                                if total_bits >= 8 { 0xFFu32 } else { (1u32 << total_bits) - 1 };

                            let decode_and_fma_row =
                                |b: &B,
                                 plane_words: &[Vec<B::U32>],
                                 row_sub_accs: &mut [SubblockDot<B>],
                                 col_slot: usize,
                                 r_hi_const: u32,
                                 s_local: usize,
                                 x4s: &[[B::F32; 4]]|
                                 -> Result<(), String> {
                                    let mut q4 = [b.const_f32(0.0); 4];
                                    if code_planes.len() == 1 {
                                        let bits = code_planes[0].2;
                                        let mask = if bits == 8 {
                                            0xFFu32
                                        } else {
                                            (1u32 << bits) - 1
                                        };
                                        let words = &plane_words[0];
                                        for lane in 0..4usize {
                                            let shifted = extract_slot(
                                                words,
                                                bits,
                                                s_local,
                                                lane,
                                                r_hi_const,
                                            );
                                            q4[lane] = decode_swar_code_f32(
                                                b,
                                                planes.code_semantics,
                                                shifted,
                                                mask,
                                                is_signed_i8,
                                            )?;
                                        }
                                    } else {
                                        for lane in 0..4usize {
                                            let mut raw_code: Option<B::U32> = None;
                                            for (pi, &(_, shift, bits)) in
                                                code_planes.iter().enumerate()
                                            {
                                                let shifted = extract_slot(
                                                    &plane_words[pi],
                                                    bits,
                                                    s_local,
                                                    lane,
                                                    r_hi_const,
                                                );
                                                let p_mask = if bits == 8 {
                                                    0xFFu32
                                                } else {
                                                    (1u32 << bits) - 1
                                                };
                                                let piece = b.and_u32(shifted, b.const_u32(p_mask));
                                                let placed = if shift == 0 {
                                                    piece
                                                } else {
                                                    b.shl_u32(piece, b.const_u32(shift))
                                                };
                                                raw_code = Some(match raw_code {
                                                    None => placed,
                                                    Some(prev) => b.or_u32(prev, placed),
                                                });
                                            }
                                            q4[lane] = decode_swar_code_f32(
                                                b,
                                                planes.code_semantics,
                                                raw_code.expect("non-empty code_planes"),
                                                total_mask,
                                                false,
                                            )?;
                                        }
                                    }
                                    for mi in 0..tile_m {
                                        row_sub_accs[mi * num_cols + col_slot].fma4(b, q4, x4s[mi]);
                                    }
                                    Ok(())
                                };

                            // Stream code words per `k_block` and `half` (and per `t` when
                            // `steps_in_k_block == 1`) instead of preloading all rows × all
                            // planes × all `t` upfront. For full 64-element `k_block`s
                            // (`group_elems >= 64`), coalesce contiguous lanes into 128-bit
                            // `v4.u32` loads (1x `v4.u32` per 4 lanes for 1-bit, 1x `v4.u32`
                            // per 2-lane half for 2-bit, 1x `v4.u32` per lane for 4-bit,
                            // 2x `v4.u32` per lane for 8-bit).
                            for kb_local in 0..num_k_blocks {
                                let k_block = if kb_local == 0 {
                                    k_block_base
                                } else {
                                    b.add_u32(k_block_base, b.const_u32(kb_local as u32))
                                };
                                let kb_k_base = if kb_local == 0 {
                                    k_base
                                } else {
                                    b.add_u32(k_base, b.const_u32((kb_local * 64) as u32))
                                };

                                // For full 64-element k_blocks with 1-bit planes, all 4 lanes
                                // `t in 0..4` are 16 contiguous bytes = 1x `v4.u32` load.
                                let preloaded_1b: Option<Vec<HashMap<usize, Vec<B::U32>>>> =
                                    if full_k_block
                                        && code_planes.iter().any(|&(_, _, bits)| bits == 1)
                                    {
                                        let mut per_br = Vec::with_capacity(mma16_base_rows);
                                        for br in 0..mma16_base_rows {
                                            let mut pmap = HashMap::new();
                                            for (pi, &(_, _, bits)) in
                                                code_planes.iter().enumerate()
                                            {
                                                if bits == 1 {
                                                    let (c_base, off_t0) = resolve_kb_lane_addr(
                                                        b, br, pi, 1, k_block, 0,
                                                    );
                                                    let raw = load_contiguous_u32_words(
                                                        b,
                                                        c_base,
                                                        off_t0,
                                                        None,
                                                        4,
                                                        cap_w_align(16),
                                                        false,
                                                        false,
                                                        streaming_loads,
                                                    )?;
                                                    let words = if is_paired_mma16 {
                                                        raw
                                                    } else {
                                                        raw.into_iter()
                                                            .map(|w| b.shr_u32(w, r_his[br]))
                                                            .collect()
                                                    };
                                                    pmap.insert(pi, words);
                                                }
                                            }
                                            per_br.push(pmap);
                                        }
                                        Some(per_br)
                                    } else {
                                        None
                                    };

                                for half in 0..2usize {
                                    if steps_in_k_block == 1 {
                                        let mut x_los: Vec<[B::F32; 4]> =
                                            Vec::with_capacity(tile_m);
                                        let mut x_his: Vec<[B::F32; 4]> =
                                            Vec::with_capacity(tile_m);
                                        for mi in 0..tile_m {
                                            x_los.push(load_dense_4_f32(
                                                b,
                                                x_row_srcs[mi],
                                                kb_k_base,
                                                (half * 4) as u32,
                                                x_dtype,
                                                x_aligned_16b,
                                            )?);
                                            x_his.push(load_dense_4_f32(
                                                b,
                                                x_row_srcs[mi],
                                                kb_k_base,
                                                (half * 4 + 8) as u32,
                                                x_dtype,
                                                x_aligned_16b,
                                            )?);
                                        }
                                        for t_in_half in 0..2usize {
                                            let t = half * 2 + t_in_half;
                                            let mut x4s: Vec<[B::F32; 4]> =
                                                Vec::with_capacity(tile_m);
                                            for mi in 0..tile_m {
                                                let x4 = [
                                                    x_los[mi][2 * t_in_half],
                                                    x_his[mi][2 * t_in_half],
                                                    x_los[mi][2 * t_in_half + 1],
                                                    x_his[mi][2 * t_in_half + 1],
                                                ];
                                                shared_x_sums[mi].add4(b, x4);
                                                x4s.push(x4);
                                            }
                                            for br in 0..mma16_base_rows {
                                                let mut plane_words =
                                                    Vec::with_capacity(code_planes.len());
                                                for (pi, &(_, _, bits)) in
                                                    code_planes.iter().enumerate()
                                                {
                                                    plane_words.push(load_t_plane_words(
                                                        b, br, pi, bits, k_block, t,
                                                    )?);
                                                }
                                                decode_and_fma_row(
                                                    b,
                                                    &plane_words,
                                                    &mut row_sub_accs,
                                                    br,
                                                    0,
                                                    0,
                                                    &x4s,
                                                )?;
                                                if is_paired_mma16 {
                                                    decode_and_fma_row(
                                                        b,
                                                        &plane_words,
                                                        &mut row_sub_accs,
                                                        mma16_base_rows + br,
                                                        1,
                                                        0,
                                                        &x4s,
                                                    )?;
                                                }
                                            }
                                        }
                                    } else {
                                        let mut half_words: Vec<[Vec<Vec<B::U32>>; 2]> =
                                            Vec::with_capacity(mma16_base_rows);
                                        for br in 0..mma16_base_rows {
                                            let mut t_pair: [Vec<Vec<B::U32>>; 2] = [
                                                Vec::with_capacity(code_planes.len()),
                                                Vec::with_capacity(code_planes.len()),
                                            ];
                                            for (pi, &(_, _, bits)) in
                                                code_planes.iter().enumerate()
                                            {
                                                if full_k_block && bits == 1 {
                                                    let w4 = &preloaded_1b.as_ref().unwrap()[br]
                                                        [&pi];
                                                    t_pair[0].push(vec![w4[half * 2]]);
                                                    t_pair[1].push(vec![w4[half * 2 + 1]]);
                                                } else if full_k_block && bits == 2 {
                                                    // 2 contiguous lanes (2 x 8B = 16B) -> 1x `v4.u32`!
                                                    let (c_base, off_t0) = resolve_kb_lane_addr(
                                                        b,
                                                        br,
                                                        pi,
                                                        2,
                                                        k_block,
                                                        half * 2,
                                                    );
                                                    let raw = load_contiguous_u32_words(
                                                        b,
                                                        c_base,
                                                        off_t0,
                                                        None,
                                                        4,
                                                        cap_w_align(16),
                                                        false,
                                                        false,
                                                        streaming_loads,
                                                    )?;
                                                    let words: Vec<B::U32> = if is_paired_mma16 {
                                                        raw
                                                    } else {
                                                        let sh = b.shl_u32(r_his[br], one_u);
                                                        raw.into_iter()
                                                            .map(|w| b.shr_u32(w, sh))
                                                            .collect()
                                                    };
                                                    t_pair[0].push(vec![words[0], words[1]]);
                                                    t_pair[1].push(vec![words[2], words[3]]);
                                                } else {
                                                    for t_in_half in 0..2usize {
                                                        let t = half * 2 + t_in_half;
                                                        t_pair[t_in_half].push(load_t_plane_words(
                                                            b, br, pi, bits, k_block, t,
                                                        )?);
                                                    }
                                                }
                                            }
                                            half_words.push(t_pair);
                                        }
                                        for s_local in 0..steps_in_k_block {
                                            let mut x_los: Vec<[B::F32; 4]> =
                                                Vec::with_capacity(tile_m);
                                            let mut x_his: Vec<[B::F32; 4]> =
                                                Vec::with_capacity(tile_m);
                                            for mi in 0..tile_m {
                                                x_los.push(load_dense_4_f32(
                                                    b,
                                                    x_row_srcs[mi],
                                                    kb_k_base,
                                                    (s_local * 16 + half * 4) as u32,
                                                    x_dtype,
                                                    x_aligned_16b,
                                                )?);
                                                x_his.push(load_dense_4_f32(
                                                    b,
                                                    x_row_srcs[mi],
                                                    kb_k_base,
                                                    (s_local * 16 + half * 4 + 8) as u32,
                                                    x_dtype,
                                                    x_aligned_16b,
                                                )?);
                                            }
                                            for t_in_half in 0..2usize {
                                                let mut x4s: Vec<[B::F32; 4]> =
                                                    Vec::with_capacity(tile_m);
                                                for mi in 0..tile_m {
                                                    let x4 = [
                                                        x_los[mi][2 * t_in_half],
                                                        x_his[mi][2 * t_in_half],
                                                        x_los[mi][2 * t_in_half + 1],
                                                        x_his[mi][2 * t_in_half + 1],
                                                    ];
                                                    shared_x_sums[mi].add4(b, x4);
                                                    x4s.push(x4);
                                                }
                                                for br in 0..mma16_base_rows {
                                                    let plane_words = &half_words[br][t_in_half];
                                                    decode_and_fma_row(
                                                        b,
                                                        plane_words,
                                                        &mut row_sub_accs,
                                                        br,
                                                        0,
                                                        s_local,
                                                        &x4s,
                                                    )?;
                                                    if is_paired_mma16 {
                                                        decode_and_fma_row(
                                                            b,
                                                            plane_words,
                                                            &mut row_sub_accs,
                                                            mma16_base_rows + br,
                                                            1,
                                                            s_local,
                                                            &x4s,
                                                        )?;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let x_sum_vals: Vec<Option<B::F32>> =
                            shared_x_sums.into_iter().map(|s| s.finish(b)).collect();
                        for r in 0..num_cols {
                            let (scale, bias) = decode_packed_rows_scale(b, r, blk, sub)?;
                            for mi in 0..tile_m {
                                let idx = mi * num_cols + r;
                                row_sub_accs[idx].fold_into(b, scale, bias, x_sum_vals[mi], accs[idx]);
                            }
                        }
                        return Ok(());
                    }

                    unreachable!("non-vectorized PackedRows handled before loop")
                })?;

                if needs_k_guard {
                    let run_tail = b.and_pred(
                        b.cmp_u32(SimtCmp::Eq, lane_init, zero_u),
                        b.cmp_u32(SimtCmp::Lt, full_subs, total_subs),
                    );
                    b.if_else(
                        run_tail,
                        |b| emit_packed_rows_scalar_sub(b, full_subs),
                        |_| Ok(()),
                    )?;
                }
            }
            RepresentationKind::External(_) | RepresentationKind::Packed(_) => {
                // Hoist 64-bit per-row base via `BoundPhysicalView` OUTSIDE the K loop!
                let row_addr = w_view.resolve_tile_and_lane(
                    AddrExpr64::Const(0),
                    AddrExpr64::param(AddrParam::Row),
                    AddrExpr64::Const(0),
                    0,
                )?;
                let mut w_row_bases = Vec::with_capacity(num_cols);
                let mut w_row_off_lows = Vec::with_capacity(num_cols);
                for &(w_base, col_r, matrix_offset) in &addr_cols {
                    let row_off64 = eval_addr_expr64(
                        b,
                        &row_addr.byte_offset,
                        &SimtAddrEnv::new()
                            .with_k(k_val64)
                            .with_row(SimtVal64::U32(col_r)),
                    )?;
                    w_row_off_lows.push(add_simt64(b, matrix_offset, row_off64)?.low_u32(b));
                    w_row_bases.push(b.add_base_u64(w_base, row_off64.into_u64(b)));
                }
                let bpb_u = b.const_u32(bytes_per_block);
                let low_plane_off = b.const_u32(u32::from(planes.low_bits_offset));
                let high_plane_off = planes.high_bits_offset.and_then(|ho| {
                    (planes.high_bits_width > 0).then(|| b.const_u32(u32::from(ho)))
                });

                let emit_block_scalar_sub =
                    |b: &B, sub_global: B::U32, guard_k: bool| -> Result<(), String> {
                        let blk = if num_sub == 1 {
                            sub_global
                        } else {
                            b.shr_u32(sub_global, b.const_u32(num_sub_shift))
                        };
                        let sub = if num_sub == 1 {
                            zero_u
                        } else {
                            b.and_u32(sub_global, b.const_u32(num_sub - 1))
                        };
                        let k_base = b.shl_u32(sub_global, b.const_u32(group_shift));
                        let sub_elem_base = b.shl_u32(sub, b.const_u32(group_shift));
                        let blk_delta64 = b.mul_wide_u32(blk, bpb_u);
                        for r in 0..num_cols {
                            let blk_base = b.add_base_u64(w_row_bases[r], blk_delta64);
                            let (scale, bias) =
                                decode_scale_and_bias(b, planes.scale_layout, sub, |pkt_off| {
                                    Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                                })?;

                            let sub_dots: Vec<B::F32> = (0..tile_m)
                                .map(|_| b.alloc_f32(b.const_f32(0.0)))
                                .collect();
                            let sub_x_sums: Vec<Option<B::F32>> = (0..tile_m)
                                .map(|_| bias.map(|_| b.alloc_f32(b.const_f32(0.0))))
                                .collect();

                            b.for_loop_u32(zero_u, group_elems_u, one_u, None, |b, j| {
                                let k_idx = b.add_u32(k_base, j);
                                let elem = b.add_u32(sub_elem_base, j);
                                let do_elem = |b: &B| -> Result<(), String> {
                                    let lo = extract_block_plane_bits(
                                        b,
                                        blk_base,
                                        low_plane_off,
                                        planes.low_bits_width,
                                        planes.nibble_order,
                                        elem,
                                    )?;
                                    let raw_code = if let Some(ho_off) = high_plane_off {
                                        let hi = extract_block_plane_bits(
                                            b,
                                            blk_base,
                                            ho_off,
                                            planes.high_bits_width,
                                            planes.high_bits_order,
                                            elem,
                                        )?;
                                        b.or_u32(
                                            lo,
                                            b.shl_u32(
                                                hi,
                                                b.const_u32(u32::from(planes.low_bits_width)),
                                            ),
                                        )
                                    } else {
                                        lo
                                    };
                                    let q = decode_code_f32(b, planes.code_semantics, raw_code)?;
                                    for mi in 0..tile_m {
                                        let x = load_dense_elem_f32(
                                            b,
                                            x_row_srcs[mi],
                                            k_idx,
                                            x_dtype,
                                            false,
                                        )?;
                                        b.assign_f32(sub_dots[mi], b.fma_f32(q, x, sub_dots[mi]));
                                        if let Some(xs) = sub_x_sums[mi] {
                                            b.assign_f32(xs, b.add_f32(xs, x));
                                        }
                                    }
                                    Ok(())
                                };
                                if guard_k {
                                    let in_k = b.cmp_u32(SimtCmp::Lt, k_idx, k_lim);
                                    b.if_else(in_k, do_elem, |_| Ok(()))
                                } else {
                                    do_elem(b)
                                }
                            })?;

                            for mi in 0..tile_m {
                                let acc = accs[mi * num_cols + r];
                                b.assign_f32(acc, b.fma_f32(scale, sub_dots[mi], acc));
                                if let (Some(bias_f), Some(xs)) = (bias, sub_x_sums[mi]) {
                                    b.assign_f32(acc, b.fma_f32(bias_f, xs, acc));
                                }
                            }
                        }
                        Ok(())
                    };

                // Sub-block pair coalescing for 4-bit SplitHalves where two adjacent sub-blocks
                // share the exact same `group_elems` bytes (low & high nibbles, e.g. `gguf_q4_k`):
                // loads those bytes ONCE via 128-bit `v4.u32` streaming loads instead of twice!
                // Runs unconditionally over all full pairs `0..full_pairs` (even for dynamic K!),
                // with at most 1-2 guarded scalar tail sub-blocks after the loop.
                let pair_elems = 2 * group_elems;
                let can_pair_split_halves = !has_high
                    && low_w == 4
                    && group_elems % 4 == 0
                    && num_sub >= 2
                    && num_sub % 2 == 0
                    && matches!(
                        planes.nibble_order,
                        NibbleOrder::SplitHalves { half_elems } if u32::from(half_elems) == group_elems
                    )
                    && const_k_lim.is_none_or(|k| (k / pair_elems) >= step_threads_raw);

                if can_pair_split_halves {
                    let full_pairs = if let Some(k_val) = const_k_lim {
                        b.const_u32(k_val / pair_elems)
                    } else {
                        b.shr_u32(k_lim, b.const_u32(group_shift + 1))
                    };
                    let needs_pair_tail =
                        const_k_lim.is_none_or(|k_val| !k_val.is_multiple_of(pair_elems));
                    let pairs_per_blk = num_sub / 2;
                    let pairs_per_blk_shift = pairs_per_blk.trailing_zeros();
                    let proven_align = cap_w_align(gcd_u32(
                        gcd_u32(bytes_per_block, u32::from(planes.low_bits_offset)),
                        group_elems,
                    ));
                    let num_words = (group_elems / 4) as usize;
                    let c4 = b.const_u32(4);
                    let row_bytes_fit_u32 = const_k_lim.is_some_and(|k_val| {
                        u64::from(k_val / elems_per_block)
                            .saturating_mul(u64::from(bytes_per_block))
                            <= u64::from(u32::MAX)
                    });
                    let can_v4_hdr = w_origin_aligned_16b
                        && num_sub == 8
                        && bytes_per_block % 16 == 0
                        && matches!(
                            planes.scale_layout,
                            ScaleLayout::SuperF16Packed6ScaleMin {
                                d_offset: 0,
                                dmin_offset: 2,
                                scales_offset: 4,
                            }
                        );

                    b.for_loop_u32(lane_init, full_pairs, step_u, None, |b, pair_global| {
                        let blk = if pairs_per_blk == 1 {
                            pair_global
                        } else {
                            b.shr_u32(pair_global, b.const_u32(pairs_per_blk_shift))
                        };
                        let pair_in_blk = if pairs_per_blk == 1 {
                            zero_u
                        } else {
                            b.and_u32(pair_global, b.const_u32(pairs_per_blk - 1))
                        };
                        let sub0 = b.shl_u32(pair_in_blk, one_u);
                        let sub1 = b.or_u32(sub0, one_u);
                        let k_base0 = b.shl_u32(pair_global, b.const_u32(group_shift + 1));
                        let k_base1 = b.add_u32(k_base0, group_elems_u);

                        let blk_delta64 = b.mul_wide_u32(blk, bpb_u);
                        let blk_delta_lo = b.mul_u32(blk, bpb_u);
                        let chunk_off = b.add_u32(
                            low_plane_off,
                            b.shl_u32(pair_in_blk, b.const_u32(group_shift)),
                        );

                        let can_before = planes.low_bits_offset >= 2;
                        let can_after = u32::from(planes.low_bits_offset)
                            + pairs_per_blk * group_elems
                            + 2
                            <= bytes_per_block;

                        let has_bias = scale_layout_has_bias(planes.scale_layout);
                        let blk_bases: Option<Vec<B::U64>> = (!row_bytes_fit_u32).then(|| {
                            (0..num_cols)
                                .map(|r| b.add_base_u64(w_row_bases[r], blk_delta64))
                                .collect()
                        });

                        let decode_pair_scales = |b: &B, base_r: B::U64| -> Result<((B::F32, Option<B::F32>), (B::F32, Option<B::F32>)), String> {
                            if can_v4_hdr {
                                env.record_used_origin_aligned_16b(w_tensor);
                                let hdr_off = if row_bytes_fit_u32 { blk_delta_lo } else { zero_u };
                                return Ok(decode_super_f16_packed6_pair_v4(
                                    b,
                                    base_r,
                                    hdr_off,
                                    pair_in_blk,
                                    false,
                                ));
                            }
                            let pkt_addr = |pkt_off: u16| -> Result<(B::U64, B::U32), String> {
                                let off = if row_bytes_fit_u32 {
                                    if pkt_off == 0 {
                                        blk_delta_lo
                                    } else {
                                        b.add_u32(blk_delta_lo, b.const_u32(u32::from(pkt_off)))
                                    }
                                } else {
                                    b.const_u32(u32::from(pkt_off))
                                };
                                Ok((base_r, off))
                            };
                            let sb0 = decode_scale_and_bias(b, planes.scale_layout, sub0, pkt_addr)?;
                            let sb1 = decode_scale_and_bias(b, planes.scale_layout, sub1, pkt_addr)?;
                            Ok((sb0, sb1))
                        };

                        let use_f16x2_swar = (x_dtype == DType::F16
                            || (x_dtype == DType::BF16 && b.supports_native_f16x2()))
                            && x_aligned_16b
                            && env
                                .ctx
                                .effective_quant_accum_admission()
                                .admits_f16x2(group_elems, planes.code_semantics)
                            && num_words % 2 == 0
                            && matches!(
                                planes.code_semantics,
                                CodeSemantics::Unsigned | CodeSemantics::Offset(_)
                            );

                        if use_f16x2_swar {
                            let c000f = b.const_u32(0x000F_000F);
                            let c_magic_h2 = b.const_u32(0x6400_6400);
                            let c_one_h2 = b.bitcast_u32_to_f16x2(b.const_u32(0x3C00_3C00));
                            let neg_bias_f16 = match planes.code_semantics {
                                CodeSemantics::Unsigned => 0xE400u32,
                                CodeSemantics::Offset(bias) => {
                                    let val = -(1024.0f32 + f32::from(bias));
                                    let bits = val.to_bits();
                                    let sign = (bits >> 16) & 0x8000;
                                    let exp = (((bits >> 23) & 0xFF) as i32 - 127 + 15) as u32;
                                    let frac = (bits >> 13) & 0x03FF;
                                    sign | (exp << 10) | frac
                                }
                                _ => unreachable!(),
                            };
                            let c_neg_bias_h2 = b.bitcast_u32_to_f16x2(b.const_u32(
                                neg_bias_f16 | (neg_bias_f16 << 16),
                            ));
                            let c_lo16 = b.const_u32(0x0000_FFFF);
                            let c_hi16 = b.const_u32(0xFFFF_0000);
                            let c8 = b.const_u32(8);
                            let c12 = b.const_u32(12);
                            let c16 = b.const_u32(16);
                            let zero_h2 = b.bitcast_u32_to_f16x2(zero_u);
                            let mut sub_dots0_h2 = vec![zero_h2; tile_m * num_cols];
                            let mut sub_dots1_h2 = vec![zero_h2; tile_m * num_cols];
                            let mut x_sums0_h2 = vec![zero_h2; tile_m];
                            let mut x_sums1_h2 = vec![zero_h2; tile_m];
                            let x_byte_base0 = b.shl_u32(k_base0, one_u);
                            let x_byte_base1 = b.shl_u32(k_base1, one_u);

                            let mut w_off = 0usize;
                            while w_off < num_words {
                                let chunk_w = (num_words - w_off).min(4);
                                let byte_delta = (w_off * 4) as u32;
                                let off_w = if byte_delta == 0 {
                                    chunk_off
                                } else {
                                    b.add_u32(chunk_off, b.const_u32(byte_delta))
                                };
                                let row_off_w = if row_bytes_fit_u32 {
                                    b.add_u32(blk_delta_lo, off_w)
                                } else {
                                    off_w
                                };
                                let mut row_words = Vec::with_capacity(num_cols);
                                for r in 0..num_cols {
                                    let align_low = (proven_align == 2).then(|| {
                                        b.add_u32(b.add_u32(w_row_off_lows[r], blk_delta_lo), off_w)
                                    });
                                    let base_r = match blk_bases.as_ref() {
                                        Some(bases) => bases[r],
                                        None => w_row_bases[r],
                                    };
                                    row_words.push(load_contiguous_u32_words(
                                        b,
                                        base_r,
                                        row_off_w,
                                        align_low,
                                        chunk_w,
                                        proven_align,
                                        can_before,
                                        can_after,
                                        streaming_loads,
                                    )?);
                                }

                                // Process 2 words (8 F16 elements = 1x 128-bit `uint4` load of X)
                                // at a time in packed `half2` SWAR + `fma_f16x2`.
                                for wi2 in (0..chunk_w).step_by(2) {
                                    let x_delta = ((w_off + wi2) * 8) as u32;
                                    let x0_off = if x_delta == 0 {
                                        x_byte_base0
                                    } else {
                                        b.add_u32(x_byte_base0, b.const_u32(x_delta))
                                    };
                                    let x1_off = if x_delta == 0 {
                                        x_byte_base1
                                    } else {
                                        b.add_u32(x_byte_base1, b.const_u32(x_delta))
                                    };
                                    let mut x0vs: Vec<[B::U32; 4]> = Vec::with_capacity(tile_m);
                                    let mut x1vs: Vec<[B::U32; 4]> = Vec::with_capacity(tile_m);
                                    for mi in 0..tile_m {
                                        x0vs.push(match x_row_srcs[mi] {
                                            DenseRowSource::Global(base) => {
                                                b.ld_global_v4_u32(
                                                    crate::Window16B::verified(
                                                        base,
                                                        x0_off,
                                                        "quant_x0_aligned_16b",
                                                    ),
                                                    false,
                                                )
                                            }
                                            DenseRowSource::Shared(smem_base) => {
                                                b.ld_shared_u32x4(b.add_u32(smem_base, x0_off))
                                            }
                                        });
                                        x1vs.push(match x_row_srcs[mi] {
                                            DenseRowSource::Global(base) => {
                                                b.ld_global_v4_u32(
                                                    crate::Window16B::verified(
                                                        base,
                                                        x1_off,
                                                        "quant_x1_aligned_16b",
                                                    ),
                                                    false,
                                                )
                                            }
                                            DenseRowSource::Shared(smem_base) => {
                                                b.ld_shared_u32x4(b.add_u32(smem_base, x1_off))
                                            }
                                        });
                                    }
                                    for sub_w in 0..2usize {
                                        let wi = wi2 + sub_w;
                                        let mut xs_pair: Vec<[B::F16x2; 4]> =
                                            Vec::with_capacity(tile_m);
                                        for mi in 0..tile_m {
                                            let a0 = x0vs[mi][sub_w * 2];
                                            let b0 = x0vs[mi][sub_w * 2 + 1];
                                            let [x0_ev, x0_od] = unpack_pair_words_to_f16x2(
                                                b, a0, b0, x_dtype, c_lo16, c_hi16, c16,
                                            )?;
                                            let a1 = x1vs[mi][sub_w * 2];
                                            let b1 = x1vs[mi][sub_w * 2 + 1];
                                            let [x1_ev, x1_od] = unpack_pair_words_to_f16x2(
                                                b, a1, b1, x_dtype, c_lo16, c_hi16, c16,
                                            )?;
                                            if has_bias {
                                                x_sums0_h2[mi] =
                                                    b.fma_f16x2(x0_ev, c_one_h2, x_sums0_h2[mi]);
                                                x_sums0_h2[mi] =
                                                    b.fma_f16x2(x0_od, c_one_h2, x_sums0_h2[mi]);
                                                x_sums1_h2[mi] =
                                                    b.fma_f16x2(x1_ev, c_one_h2, x_sums1_h2[mi]);
                                                x_sums1_h2[mi] =
                                                    b.fma_f16x2(x1_od, c_one_h2, x_sums1_h2[mi]);
                                            }
                                            xs_pair.push([x0_ev, x0_od, x1_ev, x1_od]);
                                        }
                                        for r in 0..num_cols {
                                            let w = row_words[r][wi];
                                            let q0_ev = b.fma_f16x2(
                                                b.bitcast_u32_to_f16x2(b.lop3_u32(
                                                    w,
                                                    c000f,
                                                    c_magic_h2,
                                                    0xEA,
                                                )),
                                                c_one_h2,
                                                c_neg_bias_h2,
                                            );
                                            let q0_od = b.fma_f16x2(
                                                b.bitcast_u32_to_f16x2(b.lop3_u32(
                                                    b.shr_u32(w, c8),
                                                    c000f,
                                                    c_magic_h2,
                                                    0xEA,
                                                )),
                                                c_one_h2,
                                                c_neg_bias_h2,
                                            );
                                            let q1_ev = b.fma_f16x2(
                                                b.bitcast_u32_to_f16x2(b.lop3_u32(
                                                    b.shr_u32(w, c4),
                                                    c000f,
                                                    c_magic_h2,
                                                    0xEA,
                                                )),
                                                c_one_h2,
                                                c_neg_bias_h2,
                                            );
                                            let q1_od = b.fma_f16x2(
                                                b.bitcast_u32_to_f16x2(b.lop3_u32(
                                                    b.shr_u32(w, c12),
                                                    c000f,
                                                    c_magic_h2,
                                                    0xEA,
                                                )),
                                                c_one_h2,
                                                c_neg_bias_h2,
                                            );
                                            for mi in 0..tile_m {
                                                let idx = mi * num_cols + r;
                                                let d0 = b.fma_f16x2(
                                                    q0_ev,
                                                    xs_pair[mi][0],
                                                    sub_dots0_h2[idx],
                                                );
                                                sub_dots0_h2[idx] =
                                                    b.fma_f16x2(q0_od, xs_pair[mi][1], d0);
                                                let d1 = b.fma_f16x2(
                                                    q1_ev,
                                                    xs_pair[mi][2],
                                                    sub_dots1_h2[idx],
                                                );
                                                sub_dots1_h2[idx] =
                                                    b.fma_f16x2(q1_od, xs_pair[mi][3], d1);
                                            }
                                        }
                                    }
                                }
                                w_off += chunk_w;
                            }

                            let xs0_f32s: Vec<Option<B::F32>> = x_sums0_h2
                                .into_iter()
                                .map(|xh| has_bias.then(|| b.f16x2_sum_to_f32(xh)))
                                .collect();
                            let xs1_f32s: Vec<Option<B::F32>> = x_sums1_h2
                                .into_iter()
                                .map(|xh| has_bias.then(|| b.f16x2_sum_to_f32(xh)))
                                .collect();
                            for r in 0..num_cols {
                                let base_r = match blk_bases.as_ref() {
                                    Some(bases) => bases[r],
                                    None => w_row_bases[r],
                                };
                                let ((s0, b0), (s1, b1)) = decode_pair_scales(b, base_r)?;
                                for mi in 0..tile_m {
                                    let idx = mi * num_cols + r;
                                    let d0_f32 = b.f16x2_sum_to_f32(sub_dots0_h2[idx]);
                                    let d1_f32 = b.f16x2_sum_to_f32(sub_dots1_h2[idx]);
                                    let next0 = b.fma_f32(s0, d0_f32, accs[idx]);
                                    let next0 = match (b0, xs0_f32s[mi]) {
                                        (Some(bf), Some(xs)) => b.fma_f32(bf, xs, next0),
                                        _ => next0,
                                    };
                                    let next1 = b.fma_f32(s1, d1_f32, next0);
                                    let next1 = match (b1, xs1_f32s[mi]) {
                                        (Some(bf), Some(xs)) => b.fma_f32(bf, xs, next1),
                                        _ => next1,
                                    };
                                    b.assign_f32(accs[idx], next1);
                                }
                            }
                            return Ok(());
                        }
                        let zero_f = b.const_f32(0.0);
                        let mut sub_dots0: Vec<B::F32> = vec![zero_f; tile_m * num_cols];
                        let mut sub_dots1: Vec<B::F32> = vec![zero_f; tile_m * num_cols];
                        let mut x_sums0 = vec![zero_f; tile_m];
                        let mut x_sums1 = vec![zero_f; tile_m];

                        // Stream in 4-word (16-byte `v4.u32`) chunks with deferred scale decode,
                        // shared `x_sum`, and 1 accumulator per `(row, sub)` (already `2*num_cols`
                        // independent FMA chains) so peak live registers stay <= 48 (zero spills).
                        let mut w_off = 0usize;
                        while w_off < num_words {
                            let chunk_w = (num_words - w_off).min(4);
                            let byte_delta = (w_off * 4) as u32;
                            let off_w = if byte_delta == 0 {
                                chunk_off
                            } else {
                                b.add_u32(chunk_off, b.const_u32(byte_delta))
                            };
                            let row_off_w = if row_bytes_fit_u32 {
                                b.add_u32(blk_delta_lo, off_w)
                            } else {
                                off_w
                            };
                            let mut row_words = Vec::with_capacity(num_cols);
                            for r in 0..num_cols {
                                let align_low = (proven_align == 2).then(|| {
                                    b.add_u32(b.add_u32(w_row_off_lows[r], blk_delta_lo), off_w)
                                });
                                let base_r = match blk_bases.as_ref() {
                                    Some(bases) => bases[r],
                                    None => w_row_bases[r],
                                };
                                row_words.push(load_contiguous_u32_words(
                                    b,
                                    base_r,
                                    row_off_w,
                                    align_low,
                                    chunk_w,
                                    proven_align,
                                    can_before,
                                    can_after,
                                    streaming_loads,
                                )?);
                            }
                            for wi in 0..chunk_w {
                                let elem_off = ((w_off + wi) * 4) as u32;
                                let mut x0s: Vec<[B::F32; 4]> = Vec::with_capacity(tile_m);
                                for mi in 0..tile_m {
                                    let x0 = load_dense_4_f32(
                                        b,
                                        x_row_srcs[mi],
                                        k_base0,
                                        elem_off,
                                        x_dtype,
                                        x_aligned_16b,
                                    )?;
                                    if has_bias {
                                        x_sums0[mi] = b.add_f32(
                                            x_sums0[mi],
                                            b.add_f32(b.add_f32(x0[0], x0[1]), b.add_f32(x0[2], x0[3])),
                                        );
                                    }
                                    x0s.push(x0);
                                }
                                for r in 0..num_cols {
                                    let q0 = decode_4_split_halves_word(
                                        b,
                                        row_words[r][wi],
                                        None,
                                        4,
                                        None,
                                        planes.code_semantics,
                                    )?;
                                    for mi in 0..tile_m {
                                        let idx = mi * num_cols + r;
                                        let d = b.fma_f32(q0[0], x0s[mi][0], sub_dots0[idx]);
                                        let d = b.fma_f32(q0[1], x0s[mi][1], d);
                                        let d = b.fma_f32(q0[2], x0s[mi][2], d);
                                        sub_dots0[idx] = b.fma_f32(q0[3], x0s[mi][3], d);
                                    }
                                }
                                let mut x1s: Vec<[B::F32; 4]> = Vec::with_capacity(tile_m);
                                for mi in 0..tile_m {
                                    let x1 = load_dense_4_f32(
                                        b,
                                        x_row_srcs[mi],
                                        k_base1,
                                        elem_off,
                                        x_dtype,
                                        x_aligned_16b,
                                    )?;
                                    if has_bias {
                                        x_sums1[mi] = b.add_f32(
                                            x_sums1[mi],
                                            b.add_f32(b.add_f32(x1[0], x1[1]), b.add_f32(x1[2], x1[3])),
                                        );
                                    }
                                    x1s.push(x1);
                                }
                                for r in 0..num_cols {
                                    let q1 = decode_4_split_halves_word(
                                        b,
                                        row_words[r][wi],
                                        Some(c4),
                                        4,
                                        None,
                                        planes.code_semantics,
                                    )?;
                                    for mi in 0..tile_m {
                                        let idx = mi * num_cols + r;
                                        let d = b.fma_f32(q1[0], x1s[mi][0], sub_dots1[idx]);
                                        let d = b.fma_f32(q1[1], x1s[mi][1], d);
                                        let d = b.fma_f32(q1[2], x1s[mi][2], d);
                                        sub_dots1[idx] = b.fma_f32(q1[3], x1s[mi][3], d);
                                    }
                                }
                            }
                            w_off += chunk_w;
                        }

                        for r in 0..num_cols {
                            let base_r = match blk_bases.as_ref() {
                                Some(bases) => bases[r],
                                None => w_row_bases[r],
                            };
                            let ((s0, b0), (s1, b1)) = decode_pair_scales(b, base_r)?;
                            for mi in 0..tile_m {
                                let idx = mi * num_cols + r;
                                let next0 = b.fma_f32(s0, sub_dots0[idx], accs[idx]);
                                let next0 = match b0 {
                                    Some(bf) => b.fma_f32(bf, x_sums0[mi], next0),
                                    None => next0,
                                };
                                let next1 = b.fma_f32(s1, sub_dots1[idx], next0);
                                let next1 = match b1 {
                                    Some(bf) => b.fma_f32(bf, x_sums1[mi], next1),
                                    None => next1,
                                };
                                b.assign_f32(accs[idx], next1);
                            }
                        }
                        Ok(())
                    })?;
                    if needs_pair_tail {
                        let rem_sub_start = b.shl_u32(full_pairs, one_u);
                        let run_tail = b.and_pred(
                            b.cmp_u32(SimtCmp::Eq, lane_init, zero_u),
                            b.cmp_u32(SimtCmp::Lt, rem_sub_start, total_subs),
                        );
                        b.if_else(
                            run_tail,
                            |b| {
                                b.for_loop_u32(
                                    rem_sub_start,
                                    total_subs,
                                    one_u,
                                    None,
                                    |b, sub_global| {
                                        emit_block_scalar_sub(b, sub_global, needs_k_guard)
                                    },
                                )
                            },
                            |_| Ok(()),
                        )?;
                    }
                    return Ok(accs);
                }

                // Sub-warp coalesced Q8_0 `dp4a.s32.s32` fast path for `External`/`Packed`
                // 8-bit 32-element block formats (e.g. `gguf_q8_0`, 34 bytes/block):
                // - Assigns 8 contiguous lanes per 32-element block (`blocks_per_warp = sg / 8 = 4`,
                //   `sub_lane = lane_id & 7`, `blk_in_warp = lane_id >> 3`), giving 8× better DRAM
                //   sector coalescing (`4 × 34 = 136 B` per warp instead of `32 × 34 = 1,088 B`).
                // - Quantizes the 32-element activation group ONCE per 8-lane sub-warp via
                //   `shfl_bfly_f32` (offsets `4, 2, 1`) and reuses `(x_q4, x_scale)` across all
                //   `num_cols` output rows.
                // - Loads each lane's 4 contiguous `i8` weights via coalesced align-down `u32`
                //   (+ intra-subwarp `shfl_idx` and a single lane-7 `u16` tail on misaligned
                //   2-byte blocks) and accumulates via `dp4a_s32`.
                // - Strictly gated on non-`Exact` `QuantizedActI8` admission and `dp4a`-capable
                //   GPU targets (Metal, CPU, and `Exact`/`WideF32` stay on the exact F32 path).
                #[derive(Clone, Copy)]
                enum Q8ScaleKind {
                    F16,
                    Bf16,
                    F32,
                }
                let q8_scale_spec = match planes.scale_layout {
                    seismic_operand::ScaleLayout::DirectF16 {
                        scale_offset,
                        bias_offset: None,
                    } => Some((scale_offset, Q8ScaleKind::F16)),
                    seismic_operand::ScaleLayout::DirectBf16 {
                        scale_offset,
                        bias_offset: None,
                    } => Some((scale_offset, Q8ScaleKind::Bf16)),
                    seismic_operand::ScaleLayout::DirectF32 {
                        scale_offset,
                        bias_offset: None,
                    } => Some((scale_offset, Q8ScaleKind::F32)),
                    _ => None,
                };
                let q8_proven_align = cap_w_align(gcd_u32(
                    bytes_per_block,
                    u32::from(planes.low_bits_offset),
                ));
                let phys_sg = b.subgroup_size();
                let is_cpu_simd = b.native_simd_lanes() > 1;
                let use_cpu_u8s8_dp4a = is_cpu_simd && b.prefers_u8s8_dp4a();
                let use_subwarp_q8_dp4a = (supports_gpu_signed_dp4a_subwarp(b)
                    || (is_cpu_simd && (b.supports_signed_dp4a() || b.prefers_u8s8_dp4a())))
                    && admit_dot
                    && !has_high
                    && planes.nibble_order == NibbleOrder::Sequential
                    && low_w == 8
                    && group_elems == 32
                    && num_sub == 1
                    && elems_per_block == 32
                    && matches!(
                        planes.code_semantics,
                        CodeSemantics::SignedI8 | CodeSemantics::Offset(128)
                    )
                    && q8_scale_spec.is_some()
                    && (tile_m <= 4 || (is_cpu_simd && tile_m <= 16))
                    && phys_sg >= 8
                    && phys_sg % 8 == 0
                    && block_dim_x >= phys_sg
                    && block_dim_x % phys_sg == 0
                    && step_threads_raw >= 8
                    && step_threads_raw % 8 == 0
                    && (is_cpu_simd
                        || q8_proven_align >= 4
                        || (q8_proven_align == 2 && planes.low_bits_offset >= 2));

                if selected_dot && !use_subwarp_q8_dp4a {
                    return Err("selected subwarp Q8 dot violates its launch geometry".into());
                }
                if use_subwarp_q8_dp4a {
                    let (q8_scale_off, q8_scale_kind) = q8_scale_spec.unwrap();
                    let scale_off_u = b.const_u32(u32::from(q8_scale_off));
                    let sub_warps_per_group = step_threads_raw / 8;
                    let blk_step_u = match split_parts_u {
                        Some(parts_u) => b.mul_u32(b.const_u32(sub_warps_per_group), parts_u),
                        None => b.const_u32(sub_warps_per_group),
                    };
                    let sub_lane = b.and_u32(lane_id_raw, b.const_u32(7));
                    let sub_warp_in_group = b.shr_u32(lane_id_raw, b.const_u32(3));
                    let sub_lane_elem_off = b.shl_u32(sub_lane, b.const_u32(2));
                    let code_off = b.add_u32(low_plane_off, sub_lane_elem_off);

                    // CTA-uniform loop bounds so every warp lane executes the exact same
                    // iteration count and all `shfl_bfly_f32` / `shfl_idx_f32` calls remain
                    // 100% converged on SM70+.
                    let blk_base_init = match env.split_reduce() {
                        Some(sp)
                            if sp.role == seismic_schedule::SplitReduceRole::Partial
                                && sp.is_split() =>
                        {
                            b.mul_u32(b.ctaid_z(), b.const_u32(sub_warps_per_group))
                        }
                        _ => zero_u,
                    };
                    let full_aligned_subs = if let Some(k_val) = const_k_lim {
                        b.const_u32(
                            ((k_val / group_elems) / sub_warps_per_group) * sub_warps_per_group,
                        )
                    } else if sub_warps_per_group.is_power_of_two() {
                        b.and_u32(full_subs, b.const_u32(!(sub_warps_per_group - 1)))
                    } else {
                        let swg_u = b.const_u32(sub_warps_per_group);
                        b.mul_u32(b.div_u32(full_subs, swg_u), swg_u)
                    };
                    let needs_rem_tail = const_k_lim
                        .is_none_or(|k_val| !k_val.is_multiple_of(group_elems * sub_warps_per_group));

                    let c_8080 = b.const_u32(0x8080_8080);
                    let xor80 = if use_cpu_u8s8_dp4a {
                        (planes.code_semantics == CodeSemantics::SignedI8).then_some(c_8080)
                    } else {
                        (planes.code_semantics == CodeSemantics::Offset(128)).then_some(c_8080)
                    };
                    let zero_s32 = b.const_s32(0);
                    let neg_one_f = b.const_f32(-1.0);
                    let c_2 = b.const_u32(2);
                    let c_16 = b.const_u32(16);
                    // On CPU (`sv_ld_global_u32` uses `memcpy`), unaligned 2-byte `gguf_q8_0`
                    // loads are native and UB-free; only GPU requires align-down + `shfl_idx`
                    // + lane-7 `u16` tail synthesis.
                    let align2_ctx = (!is_cpu_simd && q8_proven_align == 2).then(|| {
                        let shfl_lane = if multi_row_warp_mapping.is_some() {
                            lane_id_raw
                        } else {
                            b.and_u32(lane_id_raw, b.const_u32(phys_sg - 1))
                        };
                        let sub_warp_base_lane = b.and_u32(shfl_lane, b.const_u32(!7u32));
                        let next_sub_lane =
                            b.and_u32(b.add_u32(sub_lane, one_u), b.const_u32(7));
                        let next_lane_in_subwarp =
                            b.or_u32(sub_warp_base_lane, next_sub_lane);
                        let is_sub_lane7 = b.cmp_u32(SimtCmp::Eq, sub_lane, b.const_u32(7));
                        let tail_off = b.const_u32(u32::from(planes.low_bits_offset) + 30);
                        (next_lane_in_subwarp, is_sub_lane7, tail_off)
                    });

                    let loop_unroll = (!is_cpu_simd && tile_m * num_cols <= 4).then_some(2);
                    b.for_loop_u32(
                        blk_base_init,
                        full_aligned_subs,
                        blk_step_u,
                        loop_unroll,
                        |b, blk_base| {
                            let blk = b.add_u32(blk_base, sub_warp_in_group);
                            let k_base = b.shl_u32(blk, b.const_u32(group_shift));
                            let k_lane = b.add_u32(k_base, sub_lane_elem_off);

                            let mut x_q4s = Vec::with_capacity(tile_m);
                            let mut x_scales = Vec::with_capacity(tile_m);
                            let mut x_neg_biases_f32 =
                                Vec::with_capacity(if use_cpu_u8s8_dp4a { tile_m } else { 0 });
                            for mi in 0..tile_m {
                                let x4 = load_dense_4_f32(
                                    b,
                                    x_row_srcs[mi],
                                    k_lane,
                                    0,
                                    x_dtype,
                                    x_aligned_16b,
                                )?;
                                let (xq4, xs) = quantize_subwarp8_x4_to_i8_packed(b, x4);
                                if use_cpu_u8s8_dp4a {
                                    // `|128 * sum(x_s8)| <= 65,024 << 2^24`, so subtracting in F32
                                    // is bit-exact and stays strictly on MixedSignedness VNNI.
                                    let pos_bias = b.dp4a_u8s8_s32(c_8080, xq4, zero_s32)?;
                                    x_neg_biases_f32
                                        .push(b.mul_f32(b.cvt_s32_to_f32(pos_bias), neg_one_f));
                                }
                                x_q4s.push(xq4);
                                x_scales.push(xs);
                            }

                            let blk_delta64 = b.mul_wide_u32(blk, bpb_u);
                            for r in 0..num_cols {
                                let w_blk_base = b.add_base_u64(w_row_bases[r], blk_delta64);
                                let w_raw = if let Some((
                                    next_lane_in_subwarp,
                                    is_sub_lane7,
                                    tail_off,
                                )) = align2_ctx
                                {
                                    let addr_lo =
                                        b.add_u32(b.cvt_u64_to_u32(w_blk_base), low_plane_off);
                                    let mis = b.and_u32(addr_lo, c_2);
                                    let is_mis = b.cmp_u32(SimtCmp::Ne, mis, zero_u);
                                    let off_down = b.sub_u32(code_off, mis);
                                    let w_lo = b.ld_global_u32(w_blk_base, off_down, streaming_loads);
                                    let next_w = b.bitcast_f32_to_u32(b.shfl_idx_f32(
                                        b.bitcast_u32_to_f32(w_lo),
                                        next_lane_in_subwarp,
                                    ));
                                    let hi_word = b.alloc_u32(next_w);
                                    let need_tail = b.and_pred(is_mis, is_sub_lane7);
                                    b.if_else(
                                        need_tail,
                                        |b| {
                                            b.assign_u32(
                                                hi_word,
                                                b.ld_global_u16_zext(w_blk_base, tail_off),
                                            );
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                    let shifted = b.or_u32(
                                        b.shr_u32(w_lo, c_16),
                                        b.shl_u32(hi_word, c_16),
                                    );
                                    b.selp_u32(shifted, w_lo, is_mis)
                                } else {
                                    b.ld_global_u32(w_blk_base, code_off, streaming_loads)
                                };
                                let w_q4 = match xor80 {
                                    Some(x80) => b.xor_u32(w_raw, x80),
                                    None => w_raw,
                                };
                                let w_scale = match q8_scale_kind {
                                    Q8ScaleKind::F16 => {
                                        b.cvt_f16_to_f32(b.ld_global_u16(w_blk_base, scale_off_u))
                                    }
                                    Q8ScaleKind::Bf16 => {
                                        b.cvt_bf16_to_f32(b.ld_global_u16(w_blk_base, scale_off_u))
                                    }
                                    Q8ScaleKind::F32 => {
                                        b.ld_global_f32(w_blk_base, scale_off_u)
                                    }
                                };
                                for mi in 0..tile_m {
                                    let dot_f32 = if use_cpu_u8s8_dp4a {
                                        let dot_s32 = b.dp4a_u8s8_s32(w_q4, x_q4s[mi], zero_s32)?;
                                        b.add_f32(b.cvt_s32_to_f32(dot_s32), x_neg_biases_f32[mi])
                                    } else {
                                        let dot_s32 = b.dp4a_s32(w_q4, x_q4s[mi], zero_s32)?;
                                        b.cvt_s32_to_f32(dot_s32)
                                    };
                                    let comb_scale = b.mul_f32(w_scale, x_scales[mi]);
                                    let idx = mi * num_cols + r;
                                    b.assign_f32(
                                        accs[idx],
                                        b.fma_f32(dot_f32, comb_scale, accs[idx]),
                                    );
                                }
                            }
                            Ok(())
                        },
                    )?;

                    if needs_rem_tail {
                        let run_tail = b.and_pred(
                            b.cmp_u32(SimtCmp::Eq, lane_init, zero_u),
                            b.cmp_u32(SimtCmp::Lt, full_aligned_subs, total_subs),
                        );
                        b.if_else(
                            run_tail,
                            |b| {
                                b.for_loop_u32(
                                    full_aligned_subs,
                                    total_subs,
                                    one_u,
                                    None,
                                    |b, rem_sub| {
                                        emit_block_scalar_sub(b, rem_sub, needs_k_guard)
                                    },
                                )
                            },
                            |_| Ok(()),
                        )?;
                    }
                    return Ok(accs);
                }

                // Classify contiguous vectorized sub-block layout from `BlockPlaneLayout` metadata.
                // Runs unconditionally over all full sub-blocks `0..full_subs` (even for dynamic K!),
                // with a single guarded scalar tail after the loop when `needs_k_guard` is true.
                let vec_seq = !has_high
                    && planes.nibble_order == NibbleOrder::Sequential
                    && matches!(low_w, 1 | 2 | 4 | 8)
                    && (group_elems * low_w) % 32 == 0;

                let vec_split_sub = matches!(low_w, 1 | 2 | 4)
                    && group_elems % 4 == 0
                    && matches!(
                        planes.nibble_order,
                        NibbleOrder::SplitHalves { half_elems } if group_elems <= u32::from(half_elems)
                    )
                    && (!has_high
                        || (matches!(hi_w, 1 | 2 | 4)
                            && matches!(
                                planes.high_bits_order,
                                NibbleOrder::SplitHalves { half_elems } if group_elems <= u32::from(half_elems)
                            )));

                let vec_split_full_chunk = !has_high
                    && matches!(low_w, 1 | 2 | 4)
                    && matches!(
                        planes.nibble_order,
                        NibbleOrder::SplitHalves { half_elems }
                            if u32::from(half_elems) % 4 == 0
                                && group_elems == (8 / low_w) * u32::from(half_elems)
                    );

                if !(vec_seq || vec_split_sub || vec_split_full_chunk) {
                    b.for_loop_u32(lane_init, total_subs, step_u, None, |b, sub_global| {
                        emit_block_scalar_sub(b, sub_global, needs_k_guard)
                    })?;
                    return Ok(accs);
                }

                let loop_unroll = if vec_seq && low_w == 8 && num_sub == 1 && tile_m * num_cols <= 4
                {
                    Some(2)
                } else {
                    None
                };
                b.for_loop_u32(lane_init, full_subs, step_u, loop_unroll, |b, sub_global| {
                    let blk = if num_sub == 1 {
                        sub_global
                    } else {
                        b.shr_u32(sub_global, b.const_u32(num_sub_shift))
                    };
                    let sub = if num_sub == 1 {
                        zero_u
                    } else {
                        b.and_u32(sub_global, b.const_u32(num_sub - 1))
                    };
                    let k_base = b.shl_u32(sub_global, b.const_u32(group_shift));
                    let sub_elem_base = b.shl_u32(sub, b.const_u32(group_shift));
                    let blk_delta64 = b.mul_wide_u32(blk, bpb_u);
                    let blk_delta_lo = b.mul_u32(blk, bpb_u);

                    if vec_seq {
                        let slice_bytes = (group_elems * low_w) / 8;
                        let proven_align = cap_w_align(gcd_u32(
                            gcd_u32(bytes_per_block, u32::from(planes.low_bits_offset)),
                            slice_bytes,
                        ));
                        let num_words = (slice_bytes / 4) as usize;
                        let elems_per_word = (32 / low_w) as usize;
                        let is_signed_i8 =
                            low_w == 8 && planes.code_semantics == CodeSemantics::SignedI8;
                        let xor80 = is_signed_i8.then(|| b.const_u32(0x8080_8080));
                        let slice_off = if num_sub == 1 {
                            low_plane_off
                        } else {
                            b.add_u32(
                                low_plane_off,
                                b.mul_u32(sub, b.const_u32(slice_bytes)),
                            )
                        };
                        let has_bias = scale_layout_has_bias(planes.scale_layout);
                        let can_before = planes.low_bits_offset >= 2;
                        let can_after = u32::from(planes.low_bits_offset)
                            + num_sub * slice_bytes
                            + 2
                            <= bytes_per_block;
                        let mut blk_bases = Vec::with_capacity(num_cols);
                        let mut row_sub_accs = Vec::with_capacity(tile_m * num_cols);
                        let mut shared_x_sums: Vec<SubblockXSum<B>> =
                            (0..tile_m).map(|_| SubblockXSum::new(b, has_bias)).collect();
                        for r in 0..num_cols {
                            blk_bases.push(b.add_base_u64(w_row_bases[r], blk_delta64));
                        }
                        for _ in 0..(tile_m * num_cols) {
                            row_sub_accs.push(SubblockDot::new(b));
                        }

                        // Stream in 4-word (16-byte) chunks -> <= 16 live regs!
                        let mut w_off = 0usize;
                        while w_off < num_words {
                            let chunk_w = (num_words - w_off).min(4);
                            let byte_delta = (w_off * 4) as u32;
                            let off_w = if byte_delta == 0 {
                                slice_off
                            } else {
                                b.add_u32(slice_off, b.const_u32(byte_delta))
                            };
                            let mut row_words = Vec::with_capacity(num_cols);
                            for r in 0..num_cols {
                                let align_low = (proven_align == 2).then(|| {
                                    b.add_u32(b.add_u32(w_row_off_lows[r], blk_delta_lo), off_w)
                                });
                                row_words.push(load_contiguous_u32_words(
                                    b,
                                    blk_bases[r],
                                    off_w,
                                    align_low,
                                    chunk_w,
                                    proven_align,
                                    can_before,
                                    can_after,
                                    streaming_loads,
                                )?);
                            }
                            for wi in 0..chunk_w {
                                for g4 in (0..elems_per_word).step_by(4) {
                                    let elem_off = ((w_off + wi) * elems_per_word + g4) as u32;
                                    let mut x4s: Vec<[B::F32; 4]> = Vec::with_capacity(tile_m);
                                    for mi in 0..tile_m {
                                        let x4 = load_dense_4_f32(
                                            b,
                                            x_row_srcs[mi],
                                            k_base,
                                            elem_off,
                                            x_dtype,
                                            x_aligned_16b,
                                        )?;
                                        shared_x_sums[mi].add4(b, x4);
                                        x4s.push(x4);
                                    }
                                    let base_bit = (g4 as u32) * low_w;
                                    for r in 0..num_cols {
                                        let w_raw = row_words[r][wi];
                                        let word = match xor80 {
                                            Some(x80) => b.xor_u32(w_raw, x80),
                                            None => w_raw,
                                        };
                                        let q4 = decode_4_seq_from_word(
                                            b,
                                            word,
                                            base_bit,
                                            planes.low_bits_width,
                                            planes.code_semantics,
                                            is_signed_i8,
                                        )?;
                                        for mi in 0..tile_m {
                                            row_sub_accs[mi * num_cols + r].fma4(b, q4, x4s[mi]);
                                        }
                                    }
                                }
                            }
                            w_off += chunk_w;
                        }
                        let x_sum_vals: Vec<Option<B::F32>> =
                            shared_x_sums.into_iter().map(|s| s.finish(b)).collect();
                        for r in 0..num_cols {
                            let blk_base = blk_bases[r];
                            let (scale, bias) =
                                decode_scale_and_bias(b, planes.scale_layout, sub, |pkt_off| {
                                    Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                                })?;
                            for mi in 0..tile_m {
                                let idx = mi * num_cols + r;
                                row_sub_accs[idx].fold_into(b, scale, bias, x_sum_vals[mi], accs[idx]);
                            }
                        }
                        return Ok(());
                    }

                    if vec_split_sub {
                        let NibbleOrder::SplitHalves {
                            half_elems: lo_half_u16,
                        } = planes.nibble_order
                        else {
                            unreachable!()
                        };
                        let lo_half = u32::from(lo_half_u16);
                        let lo_lanes = 8 / low_w;
                        let lo_chunk_elems = lo_lanes * lo_half;
                        let lo_chunk = b.shr_u32(
                            sub_elem_base,
                            b.const_u32(lo_chunk_elems.trailing_zeros()),
                        );
                        let lo_in_chunk =
                            b.and_u32(sub_elem_base, b.const_u32(lo_chunk_elems - 1));
                        let lo_slice =
                            b.shr_u32(lo_in_chunk, b.const_u32(lo_half.trailing_zeros()));
                        let lo_lane_base = b.and_u32(lo_in_chunk, b.const_u32(lo_half - 1));
                        let lo_off = b.add_u32(
                            low_plane_off,
                            b.add_u32(
                                b.shl_u32(lo_chunk, b.const_u32(lo_half.trailing_zeros())),
                                lo_lane_base,
                            ),
                        );
                        let lo_bit_shift =
                            b.shl_u32(lo_slice, b.const_u32(low_w.trailing_zeros()));
                        let lo_align = cap_w_align(gcd_u32(
                            gcd_u32(bytes_per_block, u32::from(planes.low_bits_offset)),
                            group_elems,
                        ));
                        let num_words = (group_elems / 4) as usize;

                        let hi_geom = if has_high {
                            let ho_off_u16 = planes.high_bits_offset.unwrap();
                            let NibbleOrder::SplitHalves {
                                half_elems: hi_half_u16,
                            } = planes.high_bits_order
                            else {
                                unreachable!()
                            };
                            let hi_half = u32::from(hi_half_u16);
                            let hi_lanes = 8 / hi_w;
                            let hi_chunk_elems = hi_lanes * hi_half;
                            let hi_chunk = b.shr_u32(
                                sub_elem_base,
                                b.const_u32(hi_chunk_elems.trailing_zeros()),
                            );
                            let hi_in_chunk =
                                b.and_u32(sub_elem_base, b.const_u32(hi_chunk_elems - 1));
                            let hi_slice =
                                b.shr_u32(hi_in_chunk, b.const_u32(hi_half.trailing_zeros()));
                            let hi_lane_base = b.and_u32(hi_in_chunk, b.const_u32(hi_half - 1));
                            let hi_off = b.add_u32(
                                high_plane_off.unwrap(),
                                b.add_u32(
                                    b.shl_u32(hi_chunk, b.const_u32(hi_half.trailing_zeros())),
                                    hi_lane_base,
                                ),
                            );
                            let hi_bit_shift =
                                b.shl_u32(hi_slice, b.const_u32(hi_w.trailing_zeros()));
                            let hi_align = cap_w_align(gcd_u32(
                                gcd_u32(bytes_per_block, u32::from(ho_off_u16)),
                                group_elems,
                            ));
                            Some((hi_off, hi_bit_shift, hi_align))
                        } else {
                            None
                        };

                        let has_bias = scale_layout_has_bias(planes.scale_layout);
                        let lo_can_before = planes.low_bits_offset >= 2;
                        let lo_can_after = u32::from(planes.low_bits_offset)
                            + (elems_per_block * low_w) / 8
                            + 2
                            <= bytes_per_block;
                        let hi_can_before = planes.high_bits_offset.is_some_and(|ho| ho >= 2);
                        let hi_can_after = planes.high_bits_offset.is_some_and(|ho| {
                            u32::from(ho) + (elems_per_block * hi_w) / 8 + 2 <= bytes_per_block
                        });

                        let mut blk_bases = Vec::with_capacity(num_cols);
                        let mut row_sub_accs = Vec::with_capacity(tile_m * num_cols);
                        let mut shared_x_sums: Vec<SubblockXSum<B>> =
                            (0..tile_m).map(|_| SubblockXSum::new(b, has_bias)).collect();
                        for r in 0..num_cols {
                            blk_bases.push(b.add_base_u64(w_row_bases[r], blk_delta64));
                        }
                        for _ in 0..(tile_m * num_cols) {
                            row_sub_accs.push(SubblockDot::new(b));
                        }

                        // Stream in 4-word (16-byte) chunks -> <= 22 live regs!
                        let mut w_off = 0usize;
                        while w_off < num_words {
                            let chunk_w = (num_words - w_off).min(4);
                            let byte_delta = (w_off * 4) as u32;
                            let lo_off_w = if byte_delta == 0 {
                                lo_off
                            } else {
                                b.add_u32(lo_off, b.const_u32(byte_delta))
                            };
                            let mut row_lo_words = Vec::with_capacity(num_cols);
                            let mut row_hi_words = Vec::with_capacity(num_cols);
                            for r in 0..num_cols {
                                let lo_align_low = (lo_align == 2).then(|| {
                                    b.add_u32(
                                        b.add_u32(w_row_off_lows[r], blk_delta_lo),
                                        lo_off_w,
                                    )
                                });
                                row_lo_words.push(load_contiguous_u32_words(
                                    b,
                                    blk_bases[r],
                                    lo_off_w,
                                    lo_align_low,
                                    chunk_w,
                                    lo_align,
                                    lo_can_before,
                                    lo_can_after,
                                    streaming_loads,
                                )?);
                                if let Some((hi_off, _, hi_align)) = hi_geom {
                                    let hi_off_w = if byte_delta == 0 {
                                        hi_off
                                    } else {
                                        b.add_u32(hi_off, b.const_u32(byte_delta))
                                    };
                                    let hi_align_low = (hi_align == 2).then(|| {
                                        b.add_u32(
                                            b.add_u32(w_row_off_lows[r], blk_delta_lo),
                                            hi_off_w,
                                        )
                                    });
                                    row_hi_words.push(load_contiguous_u32_words(
                                        b,
                                        blk_bases[r],
                                        hi_off_w,
                                        hi_align_low,
                                        chunk_w,
                                        hi_align,
                                        hi_can_before,
                                        hi_can_after,
                                        streaming_loads,
                                    )?);
                                }
                            }
                            for wi in 0..chunk_w {
                                let elem_off = ((w_off + wi) * 4) as u32;
                                let mut x4s: Vec<[B::F32; 4]> = Vec::with_capacity(tile_m);
                                for mi in 0..tile_m {
                                    let x4 = load_dense_4_f32(
                                        b,
                                        x_row_srcs[mi],
                                        k_base,
                                        elem_off,
                                        x_dtype,
                                        x_aligned_16b,
                                    )?;
                                    shared_x_sums[mi].add4(b, x4);
                                    x4s.push(x4);
                                }
                                for r in 0..num_cols {
                                    let hi_w_arg = hi_geom.map(|(_, hi_bs, _)| {
                                        (row_hi_words[r][wi], hi_bs, planes.high_bits_width)
                                    });
                                    let q4 = decode_4_split_halves_word(
                                        b,
                                        row_lo_words[r][wi],
                                        Some(lo_bit_shift),
                                        planes.low_bits_width,
                                        hi_w_arg,
                                        planes.code_semantics,
                                    )?;
                                    for mi in 0..tile_m {
                                        row_sub_accs[mi * num_cols + r].fma4(b, q4, x4s[mi]);
                                    }
                                }
                            }
                            w_off += chunk_w;
                        }
                        let x_sum_vals: Vec<Option<B::F32>> =
                            shared_x_sums.into_iter().map(|s| s.finish(b)).collect();
                        for r in 0..num_cols {
                            let blk_base = blk_bases[r];
                            let (scale, bias) =
                                decode_scale_and_bias(b, planes.scale_layout, sub, |pkt_off| {
                                    Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                                })?;
                            for mi in 0..tile_m {
                                let idx = mi * num_cols + r;
                                row_sub_accs[idx].fold_into(b, scale, bias, x_sum_vals[mi], accs[idx]);
                            }
                        }
                        return Ok(());
                    }

                    if vec_split_full_chunk {
                        // One sub-block == one full SplitHalves chunk (e.g. `gguf_nvfp4`,
                        // `gguf_q4_0`, `gguf_q4_1`): load the `half` bytes ONCE, stream 4
                        // elements at a time directly into FMA accumulators!
                        let NibbleOrder::SplitHalves { half_elems } = planes.nibble_order else {
                            unreachable!()
                        };
                        let half = u32::from(half_elems);
                        let lanes_per_byte = 8 / low_w;
                        let proven_align = cap_w_align(gcd_u32(
                            gcd_u32(bytes_per_block, u32::from(planes.low_bits_offset)),
                            half,
                        ));
                        let num_words = (half / 4) as usize;
                        let chunk_off = if num_sub == 1 {
                            low_plane_off
                        } else {
                            b.add_u32(
                                low_plane_off,
                                b.shl_u32(sub, b.const_u32(half.trailing_zeros())),
                            )
                        };

                        let has_bias = scale_layout_has_bias(planes.scale_layout);
                        let can_before = planes.low_bits_offset >= 2;
                        let can_after = u32::from(planes.low_bits_offset) + num_sub * half + 2
                            <= bytes_per_block;

                        let mut blk_bases = Vec::with_capacity(num_cols);
                        let mut row_sub_accs = Vec::with_capacity(tile_m * num_cols);
                        let mut shared_x_sums: Vec<SubblockXSum<B>> =
                            (0..tile_m).map(|_| SubblockXSum::new(b, has_bias)).collect();
                        let mut row_words = Vec::with_capacity(num_cols);
                        for r in 0..num_cols {
                            let blk_base = b.add_base_u64(w_row_bases[r], blk_delta64);
                            blk_bases.push(blk_base);
                            let align_low = (proven_align == 2).then(|| {
                                b.add_u32(b.add_u32(w_row_off_lows[r], blk_delta_lo), chunk_off)
                            });
                            row_words.push(load_contiguous_u32_words(
                                b,
                                blk_base,
                                chunk_off,
                                align_low,
                                num_words,
                                proven_align,
                                can_before,
                                can_after,
                                streaming_loads,
                            )?);
                        }
                        for _ in 0..(tile_m * num_cols) {
                            row_sub_accs.push(SubblockDot::new(b));
                        }
                        for slice_idx in 0..lanes_per_byte {
                            let bit_sh = (slice_idx * low_w > 0)
                                .then(|| b.const_u32(slice_idx * low_w));
                            let slice_elem_base = slice_idx * half;
                            for wi in 0..num_words {
                                let elem_off = slice_elem_base + (wi * 4) as u32;
                                let mut x4s: Vec<[B::F32; 4]> = Vec::with_capacity(tile_m);
                                for mi in 0..tile_m {
                                    let x4 = load_dense_4_f32(
                                        b,
                                        x_row_srcs[mi],
                                        k_base,
                                        elem_off,
                                        x_dtype,
                                        x_aligned_16b,
                                    )?;
                                    shared_x_sums[mi].add4(b, x4);
                                    x4s.push(x4);
                                }
                                for r in 0..num_cols {
                                    let q4 = decode_4_split_halves_word(
                                        b,
                                        row_words[r][wi],
                                        bit_sh,
                                        planes.low_bits_width,
                                        None,
                                        planes.code_semantics,
                                    )?;
                                    for mi in 0..tile_m {
                                        row_sub_accs[mi * num_cols + r].fma4(b, q4, x4s[mi]);
                                    }
                                }
                            }
                        }
                        let x_sum_vals: Vec<Option<B::F32>> =
                            shared_x_sums.into_iter().map(|s| s.finish(b)).collect();
                        for r in 0..num_cols {
                            let blk_base = blk_bases[r];
                            let (scale, bias) =
                                decode_scale_and_bias(b, planes.scale_layout, sub, |pkt_off| {
                                    Ok((blk_base, b.const_u32(u32::from(pkt_off))))
                                })?;
                            for mi in 0..tile_m {
                                let idx = mi * num_cols + r;
                                row_sub_accs[idx].fold_into(b, scale, bias, x_sum_vals[mi], accs[idx]);
                            }
                        }
                        return Ok(());
                    }

                    unreachable!("non-vectorized block format handled before loop")
                })?;

                if needs_k_guard {
                    let run_tail = b.and_pred(
                        b.cmp_u32(SimtCmp::Eq, lane_init, zero_u),
                        b.cmp_u32(SimtCmp::Lt, full_subs, total_subs),
                    );
                    b.if_else(
                        run_tail,
                        |b| emit_block_scalar_sub(b, full_subs, true),
                        |_| Ok(()),
                    )?;
                }
            }
            RepresentationKind::Dense(dt) => {
                return Err(format!(
                    "lower_contract_quantized called on dense format '{}' ({dt:?})",
                    format.name()
                ));
            }
        }

        Ok(accs)
    };

    if let Some(ref mapping) = multi_row_warp_mapping {
        let accs = emit_cols_body(b, &col_indices)?;
        if mapping.row_layout.is_lane_per_row() {
            return emit_multi_row_warp_outputs(
                b,
                node,
                accs,
                &col_indices,
                &m_rows,
                m_lim,
                n_lim,
                &out_dest,
                None,
                env,
            );
        }
        let sg = SubgroupGeom::new(mapping.subgroup_size);
        let is_lane0 = b.cmp_u32(SimtCmp::Eq, lane_id_raw, zero_u);
        env.ensure_node_output_cells(b, node)?;
    let num_cols = col_indices.len();
        let mut row_sums = Vec::with_capacity(tile_m * num_cols);
        for mi in 0..tile_m {
            for r in 0..num_cols {
                row_sums.push(sg.reduce_xor(b, accs[mi * num_cols + r], mapping.subgroup_size));
            }
        }
        return emit_multi_row_warp_outputs(
            b,
            node,
            row_sums,
            &col_indices,
            &m_rows,
            m_lim,
            n_lim,
            &out_dest,
            Some(is_lane0),
            env,
        );
    }

    env.ensure_node_output_cells(b, node)?;
    let out_idx = out_dest.elem_index_u64(b, row, cta_x);
    let emit_single = |b: &B| -> Result<(), String> {
        let accs = emit_cols_body(b, &col_indices)?;
        reduce_cta_f32_and_store(b, node, accs[0], tid, out_idx, block_dim_x, env)
    };

    if let Some(n_u) = n_lim {
        let in_n = b.cmp_u32(SimtCmp::Lt, cta_x, n_u);
        b.if_else(in_n, emit_single, |_| Ok(()))
    } else {
        emit_single(b)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::cpu::{CpuExecMemory, CpuExecParams, CpuIsa, CpuSimdEmitter};
    use crate::ptx::{PtxArch, PtxEmitter};
    use seismic_lang::registry;
    use seismic_loop_ir::{
        PrecisionContract, Block, ControlScopeId, LoopProgram, RegionValue, StmtId, SymExpr, TensorId,
        ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
    };
    use seismic_operand::{DecodePlacement, GroupFold, MatrixElem, OperandFormat, OperandView};
    use seismic_schedule::{
        DispatchGrid, ExecutionMapping, PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge,
        ScheduledGraph, ScheduledKernel, ScheduledNode, ScheduledNodeKind, StepNode,
        ValueResidency,
    };

    pub(crate) fn make_dynamic_k_kernel(
        fmt_name: &str,
        x_dtype: DType,
        block_x: u32,
        multi_row: Option<u32>, // rows_per_warp
    ) -> (ScheduledKernel, LoweringContext, OperandFormat) {
        dynamic_k_kernel_with_view(fmt_name, x_dtype, block_x, multi_row, None)
    }

    fn dynamic_k_kernel_with_view(
        fmt_name: &str,
        x_dtype: DType,
        block_x: u32,
        multi_row: Option<u32>,
        activation: Option<OperandView>,
    ) -> (ScheduledKernel, LoweringContext, OperandFormat) {
        let fmt = OperandFormat::from_registry_name(fmt_name).expect(fmt_name);
        let planes = fmt.planes().expect("planes");
        let x_fmt = OperandFormat::dense(
            registry::representation(match x_dtype {
                DType::F32 => "f32",
                DType::F16 => "f16",
                DType::BF16 => "bf16",
                _ => unreachable!(),
            })
            .unwrap(),
            x_dtype,
        );
        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::ScalarDecoded(DType::F32),
            Some(GroupFold {
                group_elems: u32::from(planes.group_elems),
                has_min_bias: scale_layout_has_bias(planes.scale_layout),
                has_external_tensor_scale: false,
            }),
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("w_recipe");
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            activation.unwrap_or(OperandView::DirectNative(match x_dtype {
                DType::F16 => MatrixElem::F16,
                DType::BF16 => MatrixElem::BF16,
                _ => MatrixElem::TF32,
            })),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("x_recipe");

        let warps_per_cta = (block_x / 32).max(1);
        let tile_n = multi_row.map_or(1, |rpw| warps_per_cta * rpw);

        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(0)],
                kind: ScheduledNodeKind::Contract {
                    contract_map: None,
                    stmts: vec![StmtId(0)],
                    recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                    tile_m: 1,
                    tile_n,
                    tile_k: u32::from(planes.group_elems),
                    stages: 1,
                    use_cp_async: false,
                    streaming_loads: true,
                    smem_swizzle: None,
                },
                mapping: ExecutionMapping::CpuSimd {
                    worker_axis: 0,
                    simd_axis: 1,
                    simd_lanes: block_x,
                },
                outputs: vec![ResultEdge {
                    val: ValId(0),
                    residency: ValueResidency::Global(TensorId(2)),
                    consumers: vec![],
                }],
            }],
        };

        let prog = LoopProgram {
            source_hash: 0xD1A0_0001,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let sg = 32.min(block_x);
        let target = super::test_device::TestDeviceBuilder::cuda_sm120()
            .with_max_ctas_per_sm(4)
            .with_smem(64 * 1024, 64 * 1024)
            .with_subgroup_range(sg, sg)
            .build();
        let budget = ResourceBudget {
            regs_per_thread: 48,
            smem_bytes: 0,
            min_ctas_per_sm: 2,
            required_subgroup_size: Some(sg),
        };
        let mut builder = PlanBuilder::new(&prog, target);
        let mapping = multi_row.map(|rpw| {
            let sg = if block_x < 32 { block_x } else { 32 };
            let wpc = block_x / sg;
            MultiRowWarpMapping {
                logical_n: SymExpr::Param(ValId(10)),
                tile_n: wpc * rpw,
                rows_per_warp: rpw,
                subgroup_size: sg,
                code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                access_mode: seismic_schedule::AccessMode::Streaming,
                row_layout: seismic_schedule::WarpRowLayout::Contiguous,
                tile_m: 1,
                logical_m: SymExpr::Const(1),
                segments: Vec::new(),
            }
        });
        builder
            .push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([
                    SymExpr::Param(ValId(10)),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                budget,
                mapping,
            )
            .expect("push_kernel_with_multi_row_warp_mapping");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("artifact");
        let kernel: ScheduledKernel = match artifact.step_graph().nodes().first().unwrap() {
            StepNode::Kernel(k) => k.clone(),
            _ => panic!("expected kernel"),
        };

        let mut ctx = LoweringContext::default();
        // Symbolic runtime N (param word 0 -> ValId(10)) and symbolic runtime K
        // (param word 1 -> ValId(11)): `const_k_lim == None`, matching real compiled models!
        ctx.abi.m_extent = Some(1);
        ctx.abi.block_dim_x = Some(block_x);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
        ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
        ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));
        ctx.abi.tensor_dtypes.insert(TensorId(0), x_dtype);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        ctx.abi.tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Param(ValId(11))]);
        ctx.abi.tensor_extents.insert(
            TensorId(1),
            vec![SymExpr::Param(ValId(10)), SymExpr::Param(ValId(11))],
        );
        ctx.abi.tensor_extents
            .insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Param(ValId(10))]);
        ctx.abi.extent_params.insert((TensorId(1), 0), 0);
        ctx.abi.extent_params.insert((TensorId(1), 1), 1);
        ctx.abi.extent_params.insert((TensorId(0), 1), 1);
        ctx.abi.param_words.insert(ValId(10), 0);
        ctx.abi.param_words.insert(ValId(11), 1);

        (kernel, ctx, fmt)
    }

    fn hot_loop_ptx(ptx: &str) -> &str {
        let start = ptx.find("L_for_head_0:").expect("hot loop head");
        let end = ptx[start..].find("L_for_exit_1:").expect("hot loop exit");
        &ptx[start..start + end]
    }

    #[test]
    fn dynamic_k_quantized_gemv_emits_vectorized_loads_and_v4_headers_in_ptx() {
        for (fmt_name, x_dtype, min_v4, expect_zero_u8_hot, expect_zero_u16_hot) in [
            ("gguf_q4_k", DType::F32, 12usize, true, true),
            ("gguf_q4_k", DType::F16, 12, true, true),
            ("q4k@rows16", DType::F32, 4, false, false),
            ("q4k@rows16", DType::F16, 4, false, false),
            ("gguf_q6_k", DType::F32, 0, false, false),
            ("gguf_q8_0", DType::F32, 0, false, false),
            ("gguf_q4_0", DType::F32, 0, false, false),
            ("q4k@mma16", DType::F32, 0, false, false),
        ] {
            let (kernel, ctx, _) = make_dynamic_k_kernel(fmt_name, x_dtype, 128, Some(4));
            let emitter = PtxEmitter::new(
                PtxArch::Sm120,
                &format!("test_{fmt_name}"),
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&emitter, &kernel, &ctx)
                .unwrap_or_else(|e| panic!("PTX lowering failed for {fmt_name} ({x_dtype:?}): {e}"));
            let ptx = emitter.finish();
            let hot = hot_loop_ptx(&ptx);

            let v4_loads = hot.matches(".v4.u32").count();
            let u32_loads = hot
                .lines()
                .filter(|l| {
                    l.contains("ld.global.") && l.contains(".u32") && !l.contains(".v4.u32")
                })
                .count();
            let u16_loads = hot
                .lines()
                .filter(|l| l.contains("ld.global.") && l.contains(".u16"))
                .count();
            let u8_loads = hot
                .lines()
                .filter(|l| l.contains("ld.global.") && l.contains(".u8"))
                .count();

            if min_v4 > 0 {
                assert!(
                    v4_loads >= min_v4,
                    "{fmt_name} ({x_dtype:?}) dynamic-K hot loop should emit >={min_v4} v4.u32 loads, got v4={v4_loads} u32={u32_loads} u16={u16_loads} u8={u8_loads}"
                );
            } else {
                assert!(
                    v4_loads + u32_loads >= 4,
                    "{fmt_name} ({x_dtype:?}) dynamic-K hot loop should emit vectorized u32/v4 weight loads, got v4={v4_loads} u32={u32_loads} u16={u16_loads} u8={u8_loads}"
                );
            }
            if expect_zero_u8_hot {
                assert_eq!(
                    u8_loads, 0,
                    "{fmt_name} ({x_dtype:?}) dynamic-K hot loop must have 0 scalar ld.global.u8 loads, got {u8_loads}"
                );
            }
            if expect_zero_u16_hot {
                assert_eq!(
                    u16_loads, 0,
                    "{fmt_name} ({x_dtype:?}) dynamic-K hot loop must use v4.u32 header loads (0 scalar ld.global.u16), got {u16_loads}"
                );
            }
        }
    }

    #[test]
    fn unaligned_w_skips_v4_loads_and_tracks_origin_alignment_contract() {
        for fmt_name in ["gguf_q4_k", "q4k@rows16"] {
            // 1. Unaligned W (and unaligned X): MUST NOT emit any `ld.global.v4.u32`
            //    and MUST NOT record W (`TensorId(1)`) in `used_origin_aligned_16b`.
            let (kernel, mut ctx_unaligned, _) =
                make_dynamic_k_kernel(fmt_name, DType::F32, 128, Some(4));
            ctx_unaligned.abi.tensor_origin_aligned_16b.clear();
            let emitter_unaligned = PtxEmitter::new(
                PtxArch::Sm120,
                &format!("unaligned_{fmt_name}"),
                ctx_unaligned.direct_launch_abi(),
            );
            let report_unaligned = super::lower_scheduled_kernel_with_scratch(
                &emitter_unaligned,
                &kernel,
                &ctx_unaligned,
                None,
            )
            .unwrap_or_else(|e| panic!("unaligned PTX lowering failed for {fmt_name}: {e}"));
            let ptx_unaligned = emitter_unaligned.finish();
            assert!(
                !ptx_unaligned.contains(".v4.u32"),
                "{fmt_name} with unaligned W/X must emit ZERO ld.global.v4.u32 loads"
            );
            assert!(
                !report_unaligned
                    .used_origin_aligned_16b
                    .contains(&TensorId(1)),
                "{fmt_name} with unaligned W must NOT mark TensorId(1) in used_origin_aligned_16b"
            );

            // 2. 16B-aligned W (and X): MUST emit `ld.global.v4.u32` in the hot loop
            //    and MUST record W (`TensorId(1)`) in `used_origin_aligned_16b`.
            let (kernel_aligned, ctx_aligned, _) =
                make_dynamic_k_kernel(fmt_name, DType::F32, 128, Some(4));
            let emitter_aligned = PtxEmitter::new(
                PtxArch::Sm120,
                &format!("aligned_{fmt_name}"),
                ctx_aligned.direct_launch_abi(),
            );
            let report_aligned = super::lower_scheduled_kernel_with_scratch(
                &emitter_aligned,
                &kernel_aligned,
                &ctx_aligned,
                None,
            )
            .unwrap_or_else(|e| panic!("aligned PTX lowering failed for {fmt_name}: {e}"));
            let ptx_aligned = emitter_aligned.finish();
            let hot_aligned = hot_loop_ptx(&ptx_aligned);
            assert!(
                hot_aligned.contains(".v4.u32"),
                "{fmt_name} with 16B-aligned W must emit ld.global.v4.u32 in hot loop"
            );
            assert!(
                report_aligned
                    .used_origin_aligned_16b
                    .contains(&TensorId(1)),
                "{fmt_name} with 16B-aligned W must mark TensorId(1) in used_origin_aligned_16b"
            );
        }
    }

    #[test]
    fn dynamic_k_aligned_and_unaligned_tails_match_reference_parity() {
        let formats = [
            "gguf_q4_k",
            "gguf_q6_k",
            "gguf_q5_k",
            "gguf_q4_0",
            "gguf_q8_0",
            "q4k@rows16",
            "q4k@mma16",
            "q6k@mma16",
        ];
        // Test aligned K=512 (0 tail), odd-pair K=288 (1 sub tail for Q4_K),
        // non-group-multiple K=270 (partial sub tail), and sub-group K=19 (pure tail).
        let k_cases = [512usize, 288, 270, 19];
        let n = 13usize;
        let block_x = CpuIsa::ArmNeonSdot.native_simd_lanes();

        for fmt_name in formats {
            let (kernel, ctx, fmt) = make_dynamic_k_kernel(fmt_name, DType::F32, block_x, Some(4));
            let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("dyn_k_{fmt_name}"));
            lower_scheduled_kernel(&emitter, &kernel, &ctx)
                .unwrap_or_else(|e| panic!("CPU lowering failed for {fmt_name}: {e}"));

            for &k in &k_cases {
                let total_bytes = match fmt.kind() {
                    RepresentationKind::PackedRows(rl) => {
                        rl.bytes(&[n as u64, k as u64]).expect("bytes") as usize
                    }
                    _ => {
                        let bpe = fmt.elems_per_block() as usize;
                        let bpb = fmt.bytes_per_block() as usize;
                        n * k.div_ceil(bpe) * bpb
                    }
                };
                let mut state = 0x1234_5678_9ABC_DEF0u64 ^ (k as u64);
                let mut w_bytes = vec![0u8; total_bytes];
                for (i, byte) in w_bytes.iter_mut().enumerate() {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = (state >> 56) as u8;
                    *byte = if i % 2 == 1 {
                        (v & 0x3B) | 0x20
                    } else {
                        v & 0x7E
                    };
                }
                let mut w_ref = vec![0.0f32; n * k];
                fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
                    .unwrap_or_else(|e| {
                        panic!("decode_stored_from_planes failed for {fmt_name} K={k}: {e}")
                    });

                let x_f32: Vec<f32> = (0..k)
                    .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.05)
                    .collect();
                let mut x_bytes = Vec::with_capacity(k * 4);
                for &v in &x_f32 {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                }

                let mut mem = CpuExecMemory::new();
                mem.set_bytes(0, x_bytes);
                mem.set_bytes(1, w_bytes);
                mem.set_bytes(2, vec![0xA5u8; n * 4]);
                let tile_n = kernel.multi_row_warp_mapping().as_ref().unwrap().tile_n as usize;
                let grid_x = n.div_ceil(tile_n);
                for cta_x in 0..grid_x {
                    let mut u32_params = HashMap::new();
                    u32_params.insert(0, n as u32);
                    u32_params.insert(1, k as u32);
                    let params = CpuExecParams {
                        u32_params,
                        ctaid: [cta_x as u32, 0, 0],
                        ..Default::default()
                    };
                    emitter
                        .execute(&mut mem, &params)
                        .unwrap_or_else(|e| panic!("CPU execute failed for {fmt_name} K={k}: {e}"));
                }

                let out_bytes = mem.bytes(2).expect("output buffer");
                for row in 0..n {
                    let got = f32::from_le_bytes(
                        out_bytes[row * 4..(row + 1) * 4].try_into().unwrap(),
                    );
                    let mut expected = 0.0f64;
                    for col in 0..k {
                        expected += f64::from(w_ref[row * k + col]) * f64::from(x_f32[col]);
                    }
                    let exp_f32 = expected as f32;
                    let tol = 1e-4f32.max(exp_f32.abs() * 1e-4);
                    assert!(
                        (got - exp_f32).abs() <= tol,
                        "dynamic-K parity mismatch for {fmt_name} K={k} row={row}: got={got}, expected={exp_f32}, diff={}",
                        (got - exp_f32).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn p8a_warp_tile_mma16_ptx_audit() {
        let dump_dir = std::env::var("DUMP_P8A_PTX_DIR").ok();
        for (fmt_name, x_dtype, expect_pair_loads, expect_zero_u8) in [
            ("q4k@mma16", DType::BF16, false, true),
            ("q4k@mma16", DType::F16, false, true),
            ("q6k@mma16", DType::BF16, true, false),
            ("q6k@mma16", DType::F16, true, false),
            ("q5k@mma16", DType::F16, false, true),
            ("q2k@mma16", DType::F16, true, false),
            ("q8g32s@mma16", DType::F32, false, true),
        ] {
            for tile_m in [1u32, 4u32] {
                let (mut kernel, mut ctx, _) = make_dynamic_k_kernel(fmt_name, x_dtype, 128, Some(4));
                ctx.abi.k_extent = Some(4096);
                ctx.abi.n_extent = Some(4096);
                ctx.abi.m_extent = Some(tile_m);
                ctx.abi.tensor_extents.insert(TensorId(0), vec![SymExpr::Const(i64::from(tile_m)), SymExpr::Const(4096)]);
                ctx.abi.tensor_extents.insert(TensorId(1), vec![SymExpr::Const(4096), SymExpr::Const(4096)]);
                ctx.abi.tensor_extents.insert(TensorId(2), vec![SymExpr::Const(i64::from(tile_m)), SymExpr::Const(4096)]);
                let mut mrw = kernel.multi_row_warp_mapping().cloned().unwrap();
                mrw.row_layout = seismic_schedule::WarpRowLayout::PairedHalfTile { half_tile: 8 };
                mrw.tile_m = tile_m;
                mrw.logical_m = SymExpr::Const(i64::from(tile_m));
                mrw.logical_n = SymExpr::Const(4096);
                mrw.access_mode = seismic_schedule::AccessMode::Streaming;
                let dummy_prog = LoopProgram {
                    source_hash: 0x98A0_1234,
                    params: vec![],
                    tensors: vec![],
                    body: Block {
                        scope: ControlScopeId(0),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: Vec::new(),
                    },
                    result: RegionValue::Tensor(TensorId(2)),
                    use_edges: vec![],
                    precision: PrecisionContract::default_fidelity_margin(),
                    work_domains: vec![WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::Contraction,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    }],
                };
                let mut builder = PlanBuilder::new(
                    &dummy_prog,
                    super::test_device::TestDeviceBuilder::cuda_sm120()
                        .with_max_ctas_per_sm(16)
                        .with_smem(96 * 1024, 96 * 1024)
                        .build(),
                );
                builder
                    .push_kernel_with_multi_row_warp_mapping(
                        kernel.graph().clone(),
                        DispatchGrid::Direct([SymExpr::Const(256), SymExpr::Const(1), SymExpr::Const(1)]),
                        [128, 1, 1],
                        ResourceBudget {
                            regs_per_thread: 64,
                            smem_bytes: 0,
                            min_ctas_per_sm: 2,
                            required_subgroup_size: Some(32),
                        },
                        Some(mrw),
                    )
                    .unwrap();
                let art = builder
                    .finish(PlanOptimality::ExactWithinDomain { treewidth: 1, states: 1 })
                    .unwrap();
                kernel = match art.step_graph().nodes().first().unwrap() {
                    StepNode::Kernel(k) => k.clone(),
                    _ => unreachable!(),
                };
                let kname = format!("p8a_{}_{:?}_m{tile_m}", fmt_name.replace('@', "_"), x_dtype);
                let emitter =
                    PtxEmitter::new(PtxArch::Sm120, &kname, ctx.direct_launch_abi());
                lower_scheduled_kernel(&emitter, &kernel, &ctx)
                    .unwrap_or_else(|e| panic!("PTX lower failed for {kname}: {e}"));
                let ptx = emitter.finish();
                let hot = hot_loop_ptx(&ptx);

                if let Some(ref dir) = dump_dir {
                    let _ = std::fs::create_dir_all(dir);
                    let _ = std::fs::write(format!("{dir}/{kname}.ptx"), &ptx);
                }

                let v4_cnt = hot.matches(".v4.u32").count();
                let v2_cnt = hot.matches(".v2.u32").count();
                let u8_cnt = hot.lines().filter(|l| l.contains("ld.global.") && l.contains(".u8")).count();
                if fmt_name != "q2k@mma16" {
                    assert!(v4_cnt >= 1, "{kname}: expected >=1 v4.u32 in hot loop, got {v4_cnt}");
                }
                if expect_pair_loads {
                    assert!(v2_cnt >= 1, "{kname}: expected >=1 v2.u32 in hot loop, got {v2_cnt}");
                }
                if expect_zero_u8 {
                    assert_eq!(u8_cnt, 0, "{kname}: expected 0 scalar ld.global.u8 in hot loop, got {u8_cnt}");
                }
            }
        }
    }

    #[test]
    fn p8a_warp_tile_mma16_cpu_parity() {
        for fmt_name in ["q4k@mma16", "q6k@mma16", "q5k@mma16", "q8g32s@mma16"] {
            // Bit-exact 128-thread CTA parity across aligned (K=256, N=16) and tail (K=100, N=19) for M=1..2.
            let (kernel, mut ctx, fmt) = make_dynamic_k_kernel(fmt_name, DType::F32, 128, Some(4));
            ctx.abi.m_extent = None;
            let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "p8a_cpu");
            lower_scheduled_kernel(&emitter, &kernel, &ctx)
                .unwrap_or_else(|e| panic!("CPU lower failed for {fmt_name}: {e}"));
            let compiled = emitter
                .compile_native()
                .unwrap_or_else(|e| panic!("CPU native compile failed for {fmt_name}: {e}"));
            for (m, n, k) in [(1usize, 16usize, 256usize), (2, 19, 100)] {

                let w_bytes_len = match fmt.kind() {
                    RepresentationKind::PackedRows(rl) => rl.bytes(&[n as u64, k as u64]).unwrap() as usize,
                    _ => unreachable!(),
                };
                let mut state = 0x51A7_900Du64 ^ (k as u64) ^ ((n as u64) << 16);
                let mut next_b = || -> u8 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (state >> 56) as u8
                };
                let mut w_raw = vec![0u8; w_bytes_len];
                for (i, byte) in w_raw.iter_mut().enumerate() {
                    let v = next_b();
                    *byte = if i % 2 == 1 { (v & 0x3B) | 0x20 } else { v & 0x7E };
                }
                let mut w_ref = vec![0.0f32; n * k];
                fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_raw, &mut w_ref).unwrap();

                let mut x_f32 = Vec::with_capacity(m * k);
                let mut x_raw = Vec::with_capacity(m * k * 4);
                for idx in 0..(m * k) {
                    let v = (((idx as i32 * 13) % 29) - 14) as f32 * 0.0625;
                    x_f32.push(v);
                    x_raw.extend_from_slice(&v.to_le_bytes());
                }

                let mut out_bytes = vec![0u8; m * n * 4];
                let bufs = [
                    x_raw.as_mut_ptr() as u64,
                    w_raw.as_mut_ptr() as u64,
                    out_bytes.as_mut_ptr() as u64,
                ];
                let tile_n = kernel.multi_row_warp_mapping().as_ref().unwrap().tile_n as usize;
                for cta_y in 0..m {
                    for cta_x in 0..n.div_ceil(tile_n) {
                        // SAFETY: buffers match kernel tensor ordinals 0 (X), 1 (W), 2 (Y).
                        unsafe {
                            compiled.call(
                                &bufs,
                                &[n as u64, k as u64],
                                [cta_x as u32, cta_y as u32, 0],
                                128,
                            );
                        }
                    }
                }
                for mi in 0..m {
                    for row in 0..n {
                        let idx = mi * n + row;
                        let got = f32::from_le_bytes(out_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap());
                        let mut exp = 0.0f64;
                        for col in 0..k {
                            exp += f64::from(w_ref[row * k + col]) * f64::from(x_f32[mi * k + col]);
                        }
                        let exp_f32 = exp as f32;
                        let tol = 1e-4f32.max(exp_f32.abs() * 1e-4);
                        assert!(
                            (got - exp_f32).abs() <= tol,
                            "P8A warp-tile parity mismatch {fmt_name} M={m} N={n} K={k} (mi={mi}, row={row}): got={got} exp={exp_f32}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn as43_rows_per_warp_1_multi_warp_clamps_oob_weight_row() {
        // Exact-sized unpadded weight buffer (`2 warps`, `N = 3`, `tile_n = 2`,
        // `rows_per_warp = 1`): CTA 1 warp 0 owns col 2 (in-bounds) while warp 1
        // owns col 3 (OOB). Without unconditional clamping of `col_r` when
        // `num_cols == 1`, warp 1 performs an OOB weight read on row 3.
        let fmt_name = "gguf_q4_0";
        let n = 3usize;
        let k = 64usize;
        let isa = CpuIsa::X86Avx512Vnni; // 16 lanes = 2 warps of 8 lanes
        let sg = 8u32;
        let block_x = sg * 2; // 2 warps per CTA
        let (mut kernel, mut ctx, fmt) = make_dynamic_k_kernel(fmt_name, DType::F32, block_x, None);
        // Ensure `MultiRowWarpMapping` uses `subgroup_size = sg`, `rows_per_warp = 1`, `tile_n = 2`.
        let mapping = MultiRowWarpMapping {
            logical_n: SymExpr::Param(ValId(10)),
            tile_n: 2,
            rows_per_warp: 1,
            subgroup_size: sg,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Streaming,
            row_layout: seismic_schedule::WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        };
        let mut graph = kernel.graph().clone();
        if let ScheduledNodeKind::Contract { tile_n, .. } = &mut graph.nodes[0].kind {
            *tile_n = 2;
        }
        let target = super::test_device::TestDeviceBuilder::cuda_sm120()
            .with_max_ctas_per_sm(4)
            .with_smem(64 * 1024, 64 * 1024)
            .with_subgroup_range(sg, sg)
            .build();
        let prog = LoopProgram {
            source_hash: 0xA543,
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut builder = PlanBuilder::new(&prog, target);
        builder
            .push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([
                    SymExpr::Const(2),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [block_x, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 2,
                    required_subgroup_size: Some(sg),
                },
                Some(mapping),
            )
            .expect("push_kernel");
        let artifact = builder
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("artifact");
        let StepNode::Kernel(k_built) = &artifact.step_graph().nodes()[0] else {
            panic!("expected kernel");
        };
        kernel = k_built.clone();
        ctx.abi.n_extent = Some(n as u32);
        ctx.abi.k_extent = Some(k as u32);

        let emitter = CpuSimdEmitter::new(isa, "as43_rpw1_2warp");
        lower_scheduled_kernel(&emitter, &kernel, &ctx).expect("CPU lowering");

        let bpe = fmt.elems_per_block() as usize;
        let bpb = fmt.bytes_per_block() as usize;
        let total_bytes = n * k.div_ceil(bpe) * bpb;
        let mut state = 0xA543_1234_5678_9ABCu64;
        let mut w_bytes = vec![0u8; total_bytes];
        for (i, byte) in w_bytes.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (state >> 56) as u8;
            *byte = if i % 2 == 1 { (v & 0x3B) | 0x20 } else { v & 0x7E };
        }
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
            .expect("decode_stored_from_planes");

        let x_f32: Vec<f32> = (0..k)
            .map(|i| (((i * 23 + 7) % 19) as f32 - 9.0) * 0.125)
            .collect();
        let mut x_bytes = Vec::with_capacity(k * 4);
        for &v in &x_f32 {
            x_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, x_bytes);
        mem.set_bytes(1, w_bytes);
        mem.set_bytes(2, vec![0xA5u8; n * 4]);
        for cta_x in 0..2u32 {
            let mut u32_params = HashMap::new();
            u32_params.insert(0, n as u32);
            u32_params.insert(1, k as u32);
            let params = CpuExecParams {
                u32_params,
                ctaid: [cta_x, 0, 0],
                ..Default::default()
            };
            emitter
                .execute(&mut mem, &params)
                .expect("zero OOB weight read on N-tail warp");
        }

        let out_bytes = mem.bytes(2).expect("output buffer");
        for row in 0..n {
            let got = f32::from_le_bytes(out_bytes[row * 4..(row + 1) * 4].try_into().unwrap());
            let mut expected = 0.0f64;
            for col in 0..k {
                expected += f64::from(w_ref[row * k + col]) * f64::from(x_f32[col]);
            }
            let exp_f32 = expected as f32;
            let tol = 1e-4f32.max(exp_f32.abs() * 1e-4);
            assert!(
                (got - exp_f32).abs() <= tol,
                "AS-43 parity mismatch row={row}: got={got}, expected={exp_f32}"
            );
        }
    }

    #[test]
    fn as44_resident_e2m1_rows16_and_mma16_fused_mrw_epilogue_parity() {
        // Fused MRW epilogue (`out[0, col] = dot * 2.0 + 1.5`) on resident E2M1
        // BOTH `nvfp4g16@rows16` AND `nvfp4g16@mma16` with `F16` activations, `K = 64`,
        // `N = 4` distinct columns in 1 warp (`rows_per_warp = 4`, `tile_m = 1`).
        // Verifies all 4 distinct epilogue outputs match the CPU oracle (proving full
        // per-column `Vec<B::F32>` publication rather than scalar last-column broadcast).
        let k = 64usize;
        let n = 4usize;
        let sg = CpuIsa::ArmNeonSdot.native_simd_lanes();
        let block_x = sg; // 1 warp owning 4 distinct columns

        for fmt_name in ["nvfp4g16@rows16", "nvfp4g16@mma16", "nvfp4g16a4@mma16"] {
            let fmt = OperandFormat::from_registry_name(fmt_name).expect(fmt_name);
            let x_fmt = OperandFormat::dense(registry::representation("f16").unwrap(), DType::F16);
            let w_recipe = ExecutableOperandRecipe::try_new(
                fmt.clone(),
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                },
                Some(GroupFold {
                    group_elems: 16,
                    has_min_bias: false,
                    has_external_tensor_scale: false,
                }),
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .expect("w_recipe");
            let x_recipe = ExecutableOperandRecipe::try_new(
                x_fmt,
                OperandView::DirectNative(MatrixElem::F16),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .expect("x_recipe");

            // Epilogue stmt: `out[row_ax, col_ax] = Val(0) * 2.0 + 1.5`
            let row_ax = AxisId(0);
            let col_ax = AxisId(1);
            let epi_stmt_id = StmtId(1);
            let epi_stmt = Stmt::Store {
                scope: ControlScopeId(0),
                tensor: TensorId(2),
                indices: vec![PureExpr::Axis(row_ax), PureExpr::Axis(col_ax)],
                value: PureExpr::Fma {
                    a: Box::new(PureExpr::Val(ValId(0))),
                    b: Box::new(PureExpr::Const(ReferenceScalar::F32(2.0f32.to_bits()))),
                    c: Box::new(PureExpr::Const(ReferenceScalar::F32(1.5f32.to_bits()))),
                    dtype: DType::F32,
                },
            };

            let graph = ScheduledGraph {
                nodes: vec![
                    ScheduledNode {
                        work_domains: vec![WorkDomainId(0)],
                        kind: ScheduledNodeKind::Contract {
                            contract_map: None,
                            stmts: vec![StmtId(0)],
                            recipes: vec![(TensorId(0), x_recipe), (TensorId(1), w_recipe)],
                            tile_m: 1,
                            tile_n: n as u32,
                            tile_k: 16,
                            stages: 1,
                            use_cp_async: false,
                            streaming_loads: true,
                            smem_swizzle: None,
                        },
                        mapping: ExecutionMapping::CpuSimd {
                            worker_axis: 0,
                            simd_axis: 1,
                            simd_lanes: block_x,
                        },
                        outputs: vec![ResultEdge {
                            val: ValId(0),
                            residency: ValueResidency::Register,
                            consumers: vec![1],
                        }],
                    },
                    ScheduledNode {
                        work_domains: vec![WorkDomainId(1)],
                        kind: ScheduledNodeKind::ExactOrderedParallelOut {
                            stmts: vec![epi_stmt_id],
                            parallel_output_axes: vec![row_ax.0, col_ax.0],
                        },
                        mapping: ExecutionMapping::CpuSimd {
                            worker_axis: 0,
                            simd_axis: 1,
                            simd_lanes: block_x,
                        },
                        outputs: vec![],
                    },
                ],
            };

            let prog = LoopProgram {
                source_hash: 0xA544,
                params: vec![],
                tensors: vec![],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tensor(TensorId(2)),
                use_edges: vec![],
                precision: PrecisionContract::default_fidelity_margin(),
                work_domains: vec![
                    WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::Contraction,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                    WorkDomainRecord {
                        id: WorkDomainId(1),
                        kind: WorkDomainKind::Parallel,
                        has_observable_side_effect: false,
                        status: WorkDomainStatus::Unassigned,
                    },
                ],
            };
            let target = super::test_device::TestDeviceBuilder::cuda_sm120()
                .with_max_ctas_per_sm(4)
                .with_smem(64 * 1024, 64 * 1024)
                .with_subgroup_range(sg, sg)
                .build();
            let mapping = MultiRowWarpMapping {
                logical_n: SymExpr::Const(n as i64),
                tile_n: n as u32,
                rows_per_warp: n as u32,
                subgroup_size: sg,
                code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                access_mode: seismic_schedule::AccessMode::Streaming,
                row_layout: seismic_schedule::WarpRowLayout::Contiguous,
                tile_m: 1,
                logical_m: SymExpr::Const(1),
                segments: Vec::new(),
            };
            let mut builder = PlanBuilder::new(&prog, target);
            builder
                .push_kernel_with_multi_row_warp_mapping(
                    graph,
                    DispatchGrid::Direct([SymExpr::Const(1), SymExpr::Const(1), SymExpr::Const(1)]),
                    [block_x, 1, 1],
                    ResourceBudget {
                        regs_per_thread: 48,
                        smem_bytes: 0,
                        min_ctas_per_sm: 2,
                        required_subgroup_size: Some(sg),
                    },
                    Some(mapping),
                )
                .expect("push_kernel");
            let built = builder
                .finish(PlanOptimality::ExactWithinDomain {
                    treewidth: 1,
                    states: 1,
                })
                .expect("artifact");
            let StepNode::Kernel(kernel) = &built.step_graph().nodes()[0] else {
                panic!("expected kernel");
            };

            let mut ctx = LoweringContext::default();
            ctx.abi.block_dim_x = Some(block_x);
            ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
            ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
            ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
            ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
            ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));
            ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F16);
            ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
            ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
            ctx.abi.tensor_extents
                .insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(k as i64)]);
            ctx.abi.tensor_extents
                .insert(TensorId(1), vec![SymExpr::Const(n as i64), SymExpr::Const(k as i64)]);
            ctx.abi.tensor_extents
                .insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Const(n as i64)]);
            ctx.abi.tensor_strides
                .insert(TensorId(2), vec![SymExpr::Const(n as i64), SymExpr::Const(1)]);
            ctx.index = std::mem::take(&mut ctx.index).into_builder().val_dtype(ValId(0), DType::F32).build();
            ctx.abi.n_extent = Some(n as u32);
            ctx.abi.k_extent = Some(k as u32);
            ctx.index = std::mem::take(&mut ctx.index).into_builder().source_stmt(epi_stmt_id, epi_stmt).build();

            let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, &format!("as44_{fmt_name}"));
            lower_scheduled_kernel(&emitter, kernel, &ctx)
                .unwrap_or_else(|e| panic!("AS-44 CPU lowering failed for {fmt_name}: {e}"));

            let RepresentationKind::PackedRows(rl) = fmt.kind() else {
                panic!("expected PackedRows for {fmt_name}");
            };
            let total_bytes = rl.bytes(&[n as u64, k as u64]).expect("bytes") as usize;
            let mut state = 0xA544_FACE_B00C_1234u64;
            let mut w_bytes = vec![0u8; total_bytes];
            for (i, byte) in w_bytes.iter_mut().enumerate() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = (state >> 56) as u8;
                // Keep UE4M3 scale bytes finite & non-zero, E2M1 nibbles varied per row.
                *byte = if i % 4 == 0 { (v & 0x3F) | 0x38 } else { v ^ ((i as u8).wrapping_mul(17)) };
            }
            let mut w_ref = vec![0.0f32; n * k];
            fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
                .expect("decode_stored_from_planes");

            let x_f32: Vec<f32> = (0..k)
                .map(|i| (((i * 13 + 5) % 17) as f32 - 8.0) * 0.25)
                .collect();
            let x_f16_bits: Vec<u16> = x_f32
                .iter()
                .map(|&f| {
                    // Exact IEEE-754 binary16 encoding for normal/zero dyadic values `[-2.0, 2.0]`.
                    if f == 0.0 {
                        return 0u16;
                    }
                    let bits = f.to_bits();
                    let sign = ((bits >> 16) & 0x8000) as u16;
                    let exp = (((bits >> 23) & 0xFF) as i32) - 127 + 15;
                    let mant = ((bits >> 13) & 0x03FF) as u16;
                    sign | ((exp as u16) << 10) | mant
                })
                .collect();
            let mut x_bytes = Vec::with_capacity(k * 2);
            for &bits in &x_f16_bits {
                x_bytes.extend_from_slice(&bits.to_le_bytes());
            }

            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, x_bytes);
            mem.set_bytes(1, w_bytes);
            mem.set_bytes(2, vec![0xA5u8; n * 4]);
            let params = CpuExecParams {
                ctaid: [0, 0, 0],
                ..Default::default()
            };
            emitter
                .execute(&mut mem, &params)
                .unwrap_or_else(|e| panic!("AS-44 CPU execute failed for {fmt_name}: {e}"));

            let out_bytes = mem.bytes(2).expect("output buffer");
            let mut got_vals = Vec::with_capacity(n);
            for row in 0..n {
                let got = f32::from_le_bytes(out_bytes[row * 4..(row + 1) * 4].try_into().unwrap());
                got_vals.push(got);
                let mut dot = 0.0f64;
                for col in 0..k {
                    dot += f64::from(w_ref[row * k + col]) * f64::from(x_f32[col]);
                }
                let expected = (dot as f32) * 2.0 + 1.5;
                let tol = 1e-2f32.max(expected.abs() * 1e-2);
                assert!(
                    (got - expected).abs() <= tol,
                    "AS-44 fused epilogue mismatch for {fmt_name} col={row}: got={got}, expected={expected}"
                );
            }
            // Verify all 4 column outputs are actually distinct (not last-column broadcast).
            let distinct_count = got_vals
                .iter()
                .map(|v| v.to_bits())
                .collect::<HashSet<_>>()
                .len();
            assert_eq!(
                distinct_count, n,
                "AS-44 {fmt_name}: expected {n} distinct fused epilogue outputs, got {got_vals:?}"
            );
        }
    }

    /// Wave 2B Deliverable 1B + 2 CPU interpreter parity:
    /// 1. Segmented horizontal merge (`Q(64) + K(32) + V(32)` in 1 single launch)
    ///    dispatches each CTA to its segment and matches reference dot products.
    /// 2. Decode Split-K (`Partial` `grid.z = 4` + `Merge` `grid.z = 1`) matches
    ///    reference dot products across all output columns.
    #[test]
    fn wave2b_segmented_horizontal_qkv_and_decode_split_k_cpu_parity() {
        use seismic_schedule::{
            MultiRowWarpMapping, SplitReduceRole, SplitReduceSpec, WarpRowLayout,
        };

        let fmt = OperandFormat::from_registry_name("gguf_q8_0").expect("gguf_q8_0");
        let planes = fmt.planes().expect("planes");
        let x_fmt = OperandFormat::dense(registry::representation("f32").unwrap(), DType::F32);
        let mk_recipe = || {
            ExecutableOperandRecipe::try_new(
                fmt.clone(),
                OperandView::ScalarDecoded(DType::F32),
                Some(GroupFold {
                    group_elems: u32::from(planes.group_elems),
                    has_min_bias: false,
                    has_external_tensor_scale: false,
                }),
                DecodePlacement::InRegister,
                None,
                None,
                Vec::new(),
                false,
            )
            .expect("w_recipe")
        };
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            Vec::new(),
            false,
        )
        .expect("x_recipe");

        let k = 256usize;
        let x_f32: Vec<f32> = (0..k)
            .map(|i| (((i * 7 + 3) % 13) as f32 - 6.0) * 0.125)
            .collect();
        let mut x_bytes = Vec::with_capacity(k * 4);
        for &v in &x_f32 {
            x_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let make_q8_weight = |rows: usize, seed: u64| -> (Vec<u8>, Vec<f32>) {
            let blocks_per_row = k / 32;
            let mut raw = vec![0u8; rows * blocks_per_row * 34];
            let mut st = seed;
            for r in 0..rows {
                for blk in 0..blocks_per_row {
                    let off = (r * blocks_per_row + blk) * 34;
                    // f16 scale = 0.25 (0x3400)
                    raw[off..off + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                    for j in 0..32 {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        raw[off + 2 + j] = ((st >> 56) as i8).clamp(-16, 16) as u8;
                    }
                }
            }
            let mut decoded = vec![0.0f32; rows * k];
            fmt.decode_stored_from_planes(&[rows as u64, k as u64], &raw, &mut decoded)
                .expect("decode q8_0");
            (raw, decoded)
        };

        // --- 1. Segmented horizontal Q(12) + K(6) + V(4) with tile_n = 4 (non-multiples too!) ---
        let (nq, nk, nv) = (12usize, 6usize, 4usize);
        let tile_n = 4u32;
        let (wq_b, wq_ref) = make_q8_weight(nq, 0x1111);
        let (wk_b, wk_ref) = make_q8_weight(nk, 0x2222);
        let (wv_b, wv_ref) = make_q8_weight(nv, 0x3333);

        let mk_node = |w_tid: TensorId, out_tid: TensorId, wd: u32, val: u32| ScheduledNode {
            work_domains: vec![WorkDomainId(wd)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(TensorId(0), x_recipe.clone()), (w_tid, mk_recipe())],
                tile_m: 1,
                tile_n: 1,
                tile_k: 32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: false,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(val),
                residency: ValueResidency::Global(out_tid),
                consumers: vec![],
            }],
        };

        let target = super::test_device::TestDeviceBuilder::cuda_sm120()
            .with_max_threads(256)
            .with_max_ctas_per_sm(16)
            .with_smem(32 * 1024, 32 * 1024)
            .with_subgroup_range(4, 4)
            .build();
        let prog = LoopProgram {
            source_hash: 0x2B01,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(4)),
            use_edges: vec![],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(2),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };
        let q_ctas = nq.div_ceil(tile_n as usize) as i64;
        let k_ctas = nk.div_ceil(tile_n as usize) as i64;
        let v_ctas = nv.div_ceil(tile_n as usize) as i64;
        let total_seg_ctas = (q_ctas + k_ctas + v_ctas) as usize;
        let seg_slices = vec![
            seismic_schedule::SegmentedContractSlice {
                logical_n: SymExpr::Const(nq as i64),
                cta_count: SymExpr::Const(q_ctas),
                cta_base: SymExpr::Const(0),
            },
            seismic_schedule::SegmentedContractSlice {
                logical_n: SymExpr::Const(nk as i64),
                cta_count: SymExpr::Const(k_ctas),
                cta_base: SymExpr::Const(q_ctas),
            },
            seismic_schedule::SegmentedContractSlice {
                logical_n: SymExpr::Const(nv as i64),
                cta_count: SymExpr::Const(v_ctas),
                cta_base: SymExpr::Const(q_ctas + k_ctas),
            },
        ];
        let mut pb = PlanBuilder::new(&prog, target.clone());
        let _kid = pb
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![
                        mk_node(TensorId(1), TensorId(4), 0, 0),
                        mk_node(TensorId(2), TensorId(5), 1, 1),
                        mk_node(TensorId(3), TensorId(6), 2, 2),
                    ],
                },
                DispatchGrid::Direct([
                    SymExpr::Const(total_seg_ctas as i64),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [4, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(4),
                },
                Some(MultiRowWarpMapping {
                    logical_n: SymExpr::Const((total_seg_ctas * tile_n as usize) as i64),
                    tile_n,
                    rows_per_warp: 4,
                    subgroup_size: 4,
                    code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
                    access_mode: seismic_schedule::AccessMode::Default,
                    row_layout: WarpRowLayout::Contiguous,
                    tile_m: 1,
                    logical_m: SymExpr::Const(1),
                    segments: seg_slices,
                }),
            )
            .expect("push segmented kernel");
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish segmented plan");
        let seg_kernel = match &art.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k.clone(),
            _ => unreachable!(),
        };

        let mut ctx = LoweringContext::default();
        ctx.abi.block_dim_x = Some(4);
        for i in 0..7usize {
            ctx.abi.tensor_ordinals.insert(TensorId(i as u32), i);
        }
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(4), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(5), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(6), DType::F32);
        ctx.abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(1), vec![SymExpr::Const(nq as i64), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(2), vec![SymExpr::Const(nk as i64), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(3), vec![SymExpr::Const(nv as i64), SymExpr::Const(k as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(4), vec![SymExpr::Const(1), SymExpr::Const(nq as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(5), vec![SymExpr::Const(1), SymExpr::Const(nk as i64)]);
        ctx.abi
            .tensor_extents
            .insert(TensorId(6), vec![SymExpr::Const(1), SymExpr::Const(nv as i64)]);
        ctx.abi.k_extent = Some(k as u32);
        ctx.abi.m_extent = Some(1);

        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "seg_qkv");
        lower_scheduled_kernel(&emitter, &seg_kernel, &ctx).expect("lower segmented QKV");
        let mut mem = CpuExecMemory::new();
        mem.set_bytes(0, x_bytes.clone());
        mem.set_bytes(1, wq_b);
        mem.set_bytes(2, wk_b);
        mem.set_bytes(3, wv_b);
        mem.set_bytes(4, vec![0u8; nq * 4]);
        mem.set_bytes(5, vec![0u8; nk * 4]);
        mem.set_bytes(6, vec![0u8; nv * 4]);
        for cx in 0..total_seg_ctas as u32 {
            emitter
                .execute(
                    &mut mem,
                    &CpuExecParams {
                        ctaid: [cx, 0, 0],
                        ..Default::default()
                    },
                )
                .expect("exec segmented CTA");
        }
        for (label, ord, n_rows, w_ref) in [
            ("Q", 4usize, nq, &wq_ref),
            ("K", 5usize, nk, &wk_ref),
            ("V", 6usize, nv, &wv_ref),
        ] {
            let out_b = mem.bytes(ord).unwrap();
            for row in 0..n_rows {
                let got = f32::from_le_bytes(out_b[row * 4..(row + 1) * 4].try_into().unwrap());
                let exp: f32 = (0..k).map(|j| w_ref[row * k + j] * x_f32[j]).sum();
                assert!(
                    (got - exp).abs() <= 1e-4,
                    "segmented {label}[{row}] mismatch: got={got}, exp={exp}"
                );
            }
        }

        // --- 2. Decode Split-K (`Partial` grid.z = 4 + `Merge` grid.z = 1) parity ---
        let n_sk = 8usize;
        let split_k = 4u32;
        let (w_sk_b, w_sk_ref) = make_q8_weight(n_sk, 0x4444);
        let prog_sk = LoopProgram {
            source_hash: 0x2B02,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let mut pb_sk = PlanBuilder::new(&prog_sk, target);
        let mut p_node = mk_node(TensorId(1), TensorId(2), 0, 0);
        p_node.outputs.clear();
        let mut m_node = mk_node(TensorId(1), TensorId(2), 0, 0);
        m_node.work_domains.clear();
        let sk_mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(n_sk as i64),
            tile_n: 4,
            rows_per_warp: 4,
            subgroup_size: 4,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: Vec::new(),
        };
        let p_id = pb_sk
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![p_node],
                },
                DispatchGrid::Direct([
                    SymExpr::Const(2),
                    SymExpr::Const(1),
                    SymExpr::Const(i64::from(split_k)),
                ]),
                [4, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(4),
                },
                Some(sk_mrw.clone()),
            )
            .expect("push partial");
        let p_spec = SplitReduceSpec {
            role: SplitReduceRole::Partial,
            partitions: SymExpr::Const(i64::from(split_k)),
            outer_extent: SymExpr::Const(n_sk as i64),
            outer_axis: None,
            partial_tensor: TensorId(3),
            state_len: 1,
        };
        pb_sk.set_kernel_split_reduce(p_id, p_spec.clone());
        let m_id = pb_sk
            .push_kernel_with_multi_row_warp_mapping(
                ScheduledGraph {
                    nodes: vec![m_node],
                },
                DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(1), SymExpr::Const(1)]),
                [4, 1, 1],
                ResourceBudget {
                    regs_per_thread: 48,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(4),
                },
                Some(sk_mrw),
            )
            .expect("push merge");
        pb_sk.set_kernel_split_reduce(
            m_id,
            SplitReduceSpec {
                role: SplitReduceRole::Merge,
                ..p_spec
            },
        );
        pb_sk.push_edge(p_id, m_id, seismic_schedule::StepEdgeKind::Data);
        let art_sk = pb_sk
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish split_k plan");
        let partial_k = match &art_sk.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k.clone(),
            _ => unreachable!(),
        };
        let merge_k = match &art_sk.step_graph().nodes()[1] {
            StepNode::Kernel(k) => k.clone(),
            _ => unreachable!(),
        };

        let mut ctx_sk = LoweringContext::default();
        ctx_sk.abi.block_dim_x = Some(4);
        for i in 0..4usize {
            ctx_sk.abi.tensor_ordinals.insert(TensorId(i as u32), i);
        }
        ctx_sk.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx_sk.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        ctx_sk.abi.tensor_dtypes.insert(TensorId(3), DType::F32);
        ctx_sk
            .abi
            .tensor_extents
            .insert(TensorId(0), vec![SymExpr::Const(1), SymExpr::Const(k as i64)]);
        ctx_sk
            .abi
            .tensor_extents
            .insert(TensorId(1), vec![SymExpr::Const(n_sk as i64), SymExpr::Const(k as i64)]);
        ctx_sk
            .abi
            .tensor_extents
            .insert(TensorId(2), vec![SymExpr::Const(1), SymExpr::Const(n_sk as i64)]);
        ctx_sk.abi.k_extent = Some(k as u32);
        ctx_sk.abi.m_extent = Some(1);
        ctx_sk.abi.n_extent = Some(n_sk as u32);

        let em_p = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "sk_partial");
        lower_scheduled_kernel(&em_p, &partial_k, &ctx_sk).expect("lower split_k partial");
        let em_m = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "sk_merge");
        lower_scheduled_kernel(&em_m, &merge_k, &ctx_sk).expect("lower split_k merge");

        let mut mem_sk = CpuExecMemory::new();
        mem_sk.set_bytes(0, x_bytes);
        mem_sk.set_bytes(1, w_sk_b);
        mem_sk.set_bytes(2, vec![0u8; n_sk * 4]);
        mem_sk.set_bytes(3, vec![0u8; n_sk * (split_k as usize) * 4]);
        for cz in 0..split_k {
            for cx in 0..2u32 {
                em_p.execute(
                    &mut mem_sk,
                    &CpuExecParams {
                        ctaid: [cx, 0, cz],
                        ..Default::default()
                    },
                )
                .expect("exec split_k partial");
            }
        }
        for cx in 0..2u32 {
            em_m.execute(
                &mut mem_sk,
                &CpuExecParams {
                    ctaid: [cx, 0, 0],
                    ..Default::default()
                },
            )
            .expect("exec split_k merge");
        }
        let out_sk = mem_sk.bytes(2).unwrap();
        for row in 0..n_sk {
            let got = f32::from_le_bytes(out_sk[row * 4..(row + 1) * 4].try_into().unwrap());
            let exp: f32 = (0..k).map(|j| w_sk_ref[row * k + j] * x_f32[j]).sum();
            assert!(
                (got - exp).abs() <= 1e-4,
                "decode split_k[{row}] mismatch: got={got}, exp={exp}"
            );
        }
    }

    #[test]
    fn mftd6b_1_mma16_decode_split_k_scalar_tail_runs_only_in_final_partition() {
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, RegionValue, WorkDomainId,
            WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };
        use seismic_schedule::{SplitReduceRole, SplitReduceSpec};

        // `K = 100` (`100 % 64 == 36 != 0`) exercises the Mma16 scalar tail under
        // `split_k = 4`: ONLY `ctaid_z == split_k - 1` (partition 3) may accumulate
        // the `[64, 100)` tail so summing all 4 partials produces the exact dot
        // product rather than 4x the tail.
        let fmt_name = "q8g32s@mma16";
        let m = 1usize;
        let n = 16usize;
        let k = 100usize;
        let split_k = 4u32;
        let (base_kernel, mut ctx, fmt) = make_dynamic_k_kernel(fmt_name, DType::F32, 128, Some(4));
        ctx.abi.m_extent = Some(m as u32);
        ctx.abi.n_extent = Some(n as u32);
        ctx.abi.k_extent = Some(k as u32);
        ctx.abi.tensor_ordinals.insert(TensorId(3), 3);
        ctx.abi.tensor_dtypes.insert(TensorId(3), DType::F32);

        let prog = LoopProgram {
            source_hash: 0x6B01,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };
        let target = super::test_device::TestDeviceBuilder::cuda_sm120()
            .with_max_threads(256)
            .with_max_ctas_per_sm(16)
            .with_smem(32 * 1024, 32 * 1024)
            .build();
        let mut pb = PlanBuilder::new(&prog, target);
        let mrw = base_kernel.multi_row_warp_mapping().unwrap().clone();
        let tile_n = mrw.tile_n as usize;
        let mut graph = base_kernel.graph().clone();
        graph.nodes[0].outputs.clear();
        let pid = pb
            .push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([
                    SymExpr::Const(n.div_ceil(tile_n) as i64),
                    SymExpr::Const(1),
                    SymExpr::Const(i64::from(split_k)),
                ]),
                [128, 1, 1],
                base_kernel.budget(),
                Some(mrw),
            )
            .expect("push mma16 split_k partial");
        pb.set_kernel_split_reduce(
            pid,
            SplitReduceSpec {
                role: SplitReduceRole::Partial,
                partitions: SymExpr::Const(i64::from(split_k)),
                outer_extent: SymExpr::Const(n as i64),
                outer_axis: None,
                partial_tensor: TensorId(3),
                state_len: 1,
            },
        );
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish mma16 split_k");
        let partial_k = match &art.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k.clone(),
            _ => unreachable!(),
        };

        let emitter = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "mftd6b_1_mma16_sk");
        lower_scheduled_kernel(&emitter, &partial_k, &ctx).expect("lower mma16 split_k");
        let compiled = emitter.compile_native().expect("compile mma16 split_k");

        let w_bytes_len = match fmt.kind() {
            RepresentationKind::PackedRows(rl) => rl.bytes(&[n as u64, k as u64]).unwrap() as usize,
            _ => unreachable!(),
        };
        let mut state = 0x51A7_900Du64 ^ (k as u64) ^ ((n as u64) << 16);
        let mut next_b = || -> u8 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        let mut w_raw = vec![0u8; w_bytes_len];
        for (i, byte) in w_raw.iter_mut().enumerate() {
            let v = next_b();
            *byte = if i % 2 == 1 { (v & 0x3B) | 0x20 } else { v & 0x7E };
        }
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_raw, &mut w_ref)
            .unwrap();

        let mut x_f32 = Vec::with_capacity(k);
        let mut x_raw = Vec::with_capacity(k * 4);
        for idx in 0..k {
            let v = (((idx as i32 * 13) % 29) - 14) as f32 * 0.0625;
            x_f32.push(v);
            x_raw.extend_from_slice(&v.to_le_bytes());
        }

        let mut dummy_out = vec![0u8; n * 4];
        let mut partial_bytes = vec![0u8; n * (split_k as usize) * 4];
        let bufs = [
            x_raw.as_mut_ptr() as u64,
            w_raw.as_mut_ptr() as u64,
            dummy_out.as_mut_ptr() as u64,
            partial_bytes.as_mut_ptr() as u64,
        ];
        for cz in 0..split_k {
            for cx in 0..n.div_ceil(tile_n) {
                // SAFETY: buffers match tensor ordinals 0 (X), 1 (W), 2 (Y), 3 (partial).
                unsafe {
                    compiled.call(
                        &bufs,
                        &[n as u64, k as u64],
                        [cx as u32, 0, cz],
                        128,
                    );
                }
            }
        }
        for row in 0..n {
            let mut got = 0.0f32;
            for cz in 0..(split_k as usize) {
                let idx = row * (split_k as usize) + cz;
                got += f32::from_le_bytes(
                    partial_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap(),
                );
            }
            let exp: f32 = (0..k).map(|j| w_ref[row * k + j] * x_f32[j]).sum();
            let tol = 1e-4f32.max(exp.abs() * 1e-4);
            assert!(
                (got - exp).abs() <= tol,
                "mftd6b #1 Mma16 Split-K tail mismatch row={row}: got={got}, exp={exp}"
            );
        }
    }

    /// P6 Part 2: Zen 4 AVX-512 VNNI `2×16` (`tile_n = 32, tile_m = 6`) micro-panel
    /// + Q8_0 (`num_sub == 1`) `readout_head_rows` software prefetching + native execution parity
    /// (odd `M = 11` and odd `N = 37` tails).
    #[test]
    fn p6_zen4_avx512_vnni_tile_n32_tile_m6_and_q8_0_prefetch_parity() {
        use seismic_schedule::{MultiRowWarpMapping, PlanOptimality, WarpRowLayout};

        let m = 11usize; // odd tail over tile_m = 6 (tiles: [0..6), [6..11))
        let n = 37usize; // odd tail over tile_n = 32 (tiles: [0..32), [32..37))
        let k = 256usize;
        let fmt = OperandFormat::from_registry_name("q8g32s@rows8").expect("q8g32s@rows8");
        let planes = fmt.planes().expect("planes");
        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::ScalarDecoded(DType::F32),
            Some(GroupFold {
                group_elems: u32::from(planes.group_elems),
                has_min_bias: false,
                has_external_tensor_scale: false,
            }),
            DecodePlacement::InRegister,
            None,
            None,
            Vec::new(),
            false,
        )
        .expect("w_recipe");
        let x_fmt = OperandFormat::dense(registry::representation("f32").unwrap(), DType::F32);
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::F32),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            Vec::new(),
            false,
        )
        .expect("x_recipe");

        let w_bytes_len = match fmt.kind() {
            RepresentationKind::PackedRows(rl) => rl.bytes(&[n as u64, k as u64]).unwrap() as usize,
            _ => unreachable!(),
        };
        let mut st = 0x9601_u64;
        let mut w_raw = vec![0u8; w_bytes_len];
        for (i, byte) in w_raw.iter_mut().enumerate() {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (st >> 56) as u8;
            *byte = if i % 2 == 1 { (v & 0x3B) | 0x20 } else { v & 0x7E };
        }
        let mut w_ref = vec![0.0f32; n * k];
        fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_raw, &mut w_ref)
            .expect("decode q8g32s@rows8");

        let mut x_f32 = vec![0.0f32; m * k];
        let mut x_raw = Vec::with_capacity(m * k * 4);
        for r in 0..m {
            for c in 0..k {
                let v = ((((r * 31 + c * 13) % 41) as i32) - 20) as f32 * 0.05;
                x_f32[r * k + c] = v;
                x_raw.extend_from_slice(&v.to_le_bytes());
            }
        }

        let prog = LoopProgram {
            source_hash: 0x9601,
            precision: PrecisionContract::default_fidelity_margin(),
            params: vec![],
            tensors: vec![],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(TensorId(2)),
            use_edges: vec![],
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Contraction,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        };

        let mk_contract_node = || ScheduledNode {
            work_domains: vec![WorkDomainId(0)],
            kind: ScheduledNodeKind::Contract {
                contract_map: None,
                stmts: vec![],
                recipes: vec![(TensorId(0), x_recipe.clone()), (TensorId(1), w_recipe.clone())],
                tile_m: 6,
                tile_n: 32,
                tile_k: 32,
                stages: 1,
                use_cp_async: false,
                streaming_loads: true,
                smem_swizzle: None,
            },
            mapping: ExecutionMapping::GpuSimt {
                cta_axes: [0, 1, 2],
                warp_axis: 0,
                lane_axis: 1,
            },
            outputs: vec![ResultEdge {
                val: ValId(0),
                residency: ValueResidency::Global(TensorId(2)),
                consumers: vec![],
            }],
        };

        let target = super::test_device::TestDeviceBuilder::vulkan_rdna3()
            .with_num_sms(16)
            .with_max_threads(16)
            .with_max_ctas_per_sm(16)
            .with_smem(32 * 1024, 32 * 1024)
            .with_subgroup_range(16, 16)
            .build();
        let mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(n as i64),
            tile_n: 32,
            rows_per_warp: 32,
            subgroup_size: 16,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Streaming,
            row_layout: WarpRowLayout::LanePerRow,
            tile_m: 6,
            logical_m: SymExpr::Const(m as i64),
            segments: Vec::new(),
        };
        let mut pb = PlanBuilder::new(&prog, target.clone());
        pb.push_kernel_with_multi_row_warp_mapping(
            ScheduledGraph {
                nodes: vec![mk_contract_node()],
            },
            DispatchGrid::Direct([
                SymExpr::Const(n.div_ceil(32) as i64),
                SymExpr::Const(m.div_ceil(6) as i64),
                SymExpr::Const(1),
            ]),
            [16, 1, 1],
            ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(16),
            },
            Some(mrw),
        )
        .expect("push tile_n=32 tile_m=6 kernel");
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish plan");
        let k0 = match &art.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => unreachable!(),
        };

        let mut ctx = LoweringContext::default().with_program(&prog);
        ctx.policy.precision = PrecisionContract::default_fidelity_margin();
        ctx.policy = ctx
            .policy
            .with_quant_accum_admission(crate::lower::QuantAccumulationAdmission::QuantizedActI8);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_ordinals.insert(TensorId(2), 2);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        ctx.abi.tensor_origin_aligned_16b.insert(TensorId(0));
        ctx.abi.tensor_origin_aligned_16b.insert(TensorId(1));
        ctx.abi.m_extent = Some(m as u32);
        ctx.abi.n_extent = Some(n as u32);
        ctx.abi.k_extent = Some(k as u32);

        // 1. AVX-512 VNNI codegen audit: Q8_0 `num_sub==1` must emit `_mm_prefetch`,
        //    `sv_dp4a_u8s8_s32_ub`, hoisted scalar S32 sign-bias, and `#pragma GCC unroll 1`.
        let em_avx = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "p6_q8_0_tile32x6_avx512");
        lower_scheduled_kernel(&em_avx, k0, &ctx).expect("lower avx512");
        let c_src = em_avx.try_finish_c_source().expect("render c source");
        assert!(
            c_src.contains("_mm_prefetch("),
            "P6 Q8_0 num_sub==1 must emit software _mm_prefetch lookahead"
        );
        assert!(
            c_src.contains("sv_dp4a_u8s8_s32_ub("),
            "P6 AVX-512 VNNI Q8_0 must emit vpdpbusd u8*s8 broadcast path"
        );
        assert!(
            c_src.contains("sv_dp4a_s32_scalar("),
            "P6 AVX-512 VNNI Q8_0 must hoist exact S32 sign-bias subtraction"
        );
        assert!(
            c_src.contains("#pragma GCC unroll 1"),
            "P6 tile_n=32 tile_m=6 must disable K-loop unrolling to stay spill-free in 30 ZMMs"
        );

        // 2. Native execution parity on host CPU ISA (odd M=11, odd N=37).
        let host_isa = if cfg!(target_arch = "aarch64") {
            CpuIsa::ArmNeonSdot
        } else {
            CpuIsa::X86Avx512Vnni
        };
        let host_lanes = host_isa.native_simd_lanes();
        let host_mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(n as i64),
            tile_n: host_lanes * 2,
            rows_per_warp: host_lanes * 2,
            subgroup_size: host_lanes,
            code_word_schedule: seismic_schedule::CodeWordSchedule::FullSubblockPreload,
            access_mode: seismic_schedule::AccessMode::Streaming,
            row_layout: WarpRowLayout::LanePerRow,
            tile_m: 6,
            logical_m: SymExpr::Const(m as i64),
            segments: Vec::new(),
        };
        let host_target = super::test_device::TestDeviceBuilder::vulkan_rdna3()
            .with_num_sms(host_lanes)
            .with_max_threads(host_lanes)
            .with_max_ctas_per_sm(16)
            .with_smem(32 * 1024, 32 * 1024)
            .with_subgroup_range(host_lanes, host_lanes)
            .build();
        let mut pb_h = PlanBuilder::new(&prog, host_target);
        pb_h.push_kernel_with_multi_row_warp_mapping(
            ScheduledGraph {
                nodes: vec![mk_contract_node()],
            },
            DispatchGrid::Direct([
                SymExpr::Const(n.div_ceil((host_lanes * 2) as usize) as i64),
                SymExpr::Const(m.div_ceil(6) as i64),
                SymExpr::Const(1),
            ]),
            [host_lanes, 1, 1],
            ResourceBudget {
                regs_per_thread: 32,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(host_lanes),
            },
            Some(host_mrw),
        )
        .expect("push host kernel");
        let art_h = pb_h
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish host plan");
        let kh = match &art_h.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => unreachable!(),
        };
        let em_h = CpuSimdEmitter::new(host_isa, "p6_q8_0_tile2x_m6_host");
        lower_scheduled_kernel(&em_h, kh, &ctx).expect("lower host");
        let compiled = em_h.compile_native().expect("compile native");
        let mut out_bytes = vec![0u8; m * n * 4];
        let bufs = [
            x_raw.as_ptr() as u64,
            w_raw.as_ptr() as u64,
            out_bytes.as_mut_ptr() as u64,
        ];
        let gx = n.div_ceil((host_lanes * 2) as usize) as u32;
        let gy = m.div_ceil(6) as u32;
        for cy in 0..gy {
            for cx in 0..gx {
                unsafe {
                    compiled.call(&bufs, &[], [cx, cy, 0], host_lanes);
                }
            }
        }
        for row in 0..m {
            for col in 0..n {
                let idx = row * n + col;
                let got = f32::from_le_bytes(out_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap());
                let exp: f32 = (0..k).map(|j| x_f32[row * k + j] * w_ref[col * k + j]).sum();
                let l1: f32 = (0..k)
                    .map(|j| (x_f32[row * k + j] * w_ref[col * k + j]).abs())
                    .sum();
                let tol = 1e-3f32.max(l1 * 0.015);
                assert!(
                    (got - exp).abs() <= tol,
                    "P6 Q8_0 2x-rows tile_m=6 mismatch at ({row},{col}): got={got}, exp={exp}"
                );
            }
        }
    }

    /// Regression test for cross-stage `F32` SSA dominance across
    /// `Contract(q8g32s@mma16, A=bf16) -> ExactOrderedParallelOut` (caught on
    /// `rtx3090` `gated_delta_project kernel[2]`):
    /// - Single-row CTA path enters `if_else(in_n, ...)` -> `reduce_cta_f32_and_store`
    ///   -> `if_else(is_tid0, ...)` -> `emit_scalar_outputs`.
    /// - Both `env.vals` (`ValId`) and register-forwarded `env.reg_tensors` (`TensorId`)
    ///   must route through the Scope-0 `cross_stage_cells` cell so the downstream
    ///   `ExactOrderedParallelOut` stage reads strictly dominating `F32` SSA values
    ///   under `EmissionVerifier::new_strict()` on CUDA sm_86, Metal, Vulkan, and CPU.
    #[test]
    fn contract_q8g32s_mma16_bf16_to_exact_ordered_parallel_out_strict_ssa_dominance() {
        use crate::msl::{MslEmitter, MslVersion};
        use crate::spirv::{SpirvEmitter, SpirvTarget};
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AxisId, PureBinaryOp, PureExpr, TensorDecl, TensorRole,
        };
        use seismic_schedule::{
            AccessMode, CodeWordSchedule, MultiRowWarpMapping, ScratchTier, ScratchValueKey,
            SegmentedContractSlice, ValueReplicationScope, WarpRowLayout,
        };

        let n_val = 48u32;
        let k_val = 64u32;
        let fmt = OperandFormat::from_registry_name("q8g32s@mma16").expect("q8g32s@mma16");
        let planes = fmt.planes().expect("planes");
        let x_fmt = OperandFormat::dense(registry::representation("bf16").unwrap(), DType::BF16);
        let w_recipe = ExecutableOperandRecipe::try_new(
            fmt.clone(),
            OperandView::ScalarDecoded(DType::F32),
            Some(GroupFold {
                group_elems: u32::from(planes.group_elems),
                has_min_bias: scale_layout_has_bias(planes.scale_layout),
                has_external_tensor_scale: false,
            }),
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("w_recipe");
        let x_recipe = ExecutableOperandRecipe::try_new(
            x_fmt,
            OperandView::DirectNative(MatrixElem::BF16),
            None,
            DecodePlacement::InRegister,
            None,
            None,
            vec![],
            false,
        )
        .expect("x_recipe");

        // Program:
        //   TensorId(0): X[K] (bf16)
        //   TensorId(1): W[N, K] (q8g32s@mma16)
        //   TensorId(2): Scratch[N] (f32, register-forwarded)
        //   TensorId(3): Y[N] (f32, global output written by ExactOrderedParallelOut)
        // Stage 0 (Contract): for col in 0..N { ValId(0) = sum_k X[k] * W[col, k] } -> Scratch[col]
        // Stage 1 (ExactOrderedParallelOut): for col in 0..N {
        //   let v = load Scratch[col]; Y[col] = v + ValId(0);
        // }
        let k_loop = Stmt::For {
            domain: WorkDomainId(0),
            axis: AxisId(1),
            start: SymExpr::Const(0),
            end: SymExpr::Const(i64::from(k_val)),
            step: SymExpr::Const(1),
            parallel: false,
            carries: vec![(
                ValId(0),
                DType::F32,
                PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                PureExpr::Val(ValId(0)),
            )],
            body: Block {
                scope: ControlScopeId(2),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        let contract_col_loop = Stmt::For {
            domain: WorkDomainId(0),
            axis: AxisId(0),
            start: SymExpr::Const(0),
            end: SymExpr::Const(i64::from(n_val)),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(1),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(StmtId(1), k_loop)],
                yields: vec![],
                local_scratches: vec![],
            },
        };
        let epilogue_col_loop = Stmt::For {
            domain: WorkDomainId(1),
            axis: AxisId(2),
            start: SymExpr::Const(0),
            end: SymExpr::Const(i64::from(n_val)),
            step: SymExpr::Const(1),
            parallel: true,
            carries: vec![],
            body: Block {
                scope: ControlScopeId(3),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![
                    (
                        StmtId(3),
                        Stmt::Load {
                            scope: ControlScopeId(3),
                            dst: ValId(1),
                            tensor: TensorId(2),
                            indices: vec![
                                PureExpr::Const(ReferenceScalar::U32(0)),
                                PureExpr::Axis(AxisId(2)),
                            ],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(4),
                        Stmt::Store {
                            scope: ControlScopeId(3),
                            tensor: TensorId(3),
                            indices: vec![
                                PureExpr::Const(ReferenceScalar::U32(0)),
                                PureExpr::Axis(AxisId(2)),
                            ],
                            value: PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(PureExpr::Val(ValId(1))),
                                rhs: Box::new(PureExpr::Val(ValId(0))),
                                dtype: DType::F32,
                            },
                        },
                    ),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
        };

        let mk_view = |sid: u32,
                       repr: &str,
                       dtype: DType,
                       extents: Vec<SymExpr>,
                       strides: Vec<SymExpr>,
                       access: seismic_loop_ir::StorageAccess| {
            seismic_loop_ir::PhysicalView {
                storage: seismic_loop_ir::StorageId(sid),
                repr: registry::representation(repr).unwrap(),
                decoded_dtype: dtype,
                extents,
                strides,
                byte_offset: SymExpr::Const(0),
                generation: 0,
                access,
                slab: None,
            }
        };

        let prog = LoopProgram {
            source_hash: 0x6D7A_0001,
            params: vec![],
            tensors: vec![
                TensorDecl {
                    id: TensorId(0),
                    view: mk_view(
                        0,
                        "bf16",
                        DType::BF16,
                        vec![SymExpr::Const(1), SymExpr::Const(i64::from(k_val))],
                        vec![SymExpr::Const(i64::from(k_val)), SymExpr::Const(1)],
                        seismic_loop_ir::StorageAccess::DeviceRead,
                    ),
                    role: TensorRole::Input,
                },
                TensorDecl {
                    id: TensorId(1),
                    view: mk_view(
                        1,
                        "q8g32s@mma16",
                        DType::F32,
                        vec![
                            SymExpr::Const(i64::from(n_val)),
                            SymExpr::Const(i64::from(k_val)),
                        ],
                        vec![SymExpr::Const(i64::from(k_val)), SymExpr::Const(1)],
                        seismic_loop_ir::StorageAccess::DeviceRead,
                    ),
                    role: TensorRole::Input,
                },
                TensorDecl {
                    id: TensorId(2),
                    view: mk_view(
                        2,
                        "f32",
                        DType::F32,
                        vec![SymExpr::Const(1), SymExpr::Const(i64::from(n_val))],
                        vec![SymExpr::Const(i64::from(n_val)), SymExpr::Const(1)],
                        seismic_loop_ir::StorageAccess::DeviceReadWrite,
                    ),
                    role: TensorRole::Scratch,
                },
                TensorDecl {
                    id: TensorId(3),
                    view: mk_view(
                        3,
                        "f32",
                        DType::F32,
                        vec![SymExpr::Const(1), SymExpr::Const(i64::from(n_val))],
                        vec![SymExpr::Const(i64::from(n_val)), SymExpr::Const(1)],
                        seismic_loop_ir::StorageAccess::DeviceReadWrite,
                    ),
                    role: TensorRole::Output,
                },
            ],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![
                    (StmtId(0), contract_col_loop),
                    (StmtId(2), epilogue_col_loop),
                ],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tensor(TensorId(3)),
            use_edges: vec![],
            precision: PrecisionContract::default_fidelity_margin(),
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::Contraction,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: true,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };

        let mut allocations = HashMap::new();
        allocations.insert(
            ScratchValueKey::Ssa(ValId(0)),
            super::test_device::make_val_alloc(
                ScratchValueKey::Ssa(ValId(0)),
                0,
                Some(ScratchTier::Registers),
                None,
                None,
                ValueReplicationScope::Lane,
            ),
        );
        let mut val_tensors = HashMap::new();
        val_tensors.insert(ValId(0), TensorId(2));
        let dag_plan = super::test_device::make_dag_plan(allocations, val_tensors, vec![0]);

        let mut ctx = LoweringContext::default()
            .with_program(&prog)
            .with_dag_scratch_plan(0, None, dag_plan);
        ctx.abi.tensor_ordinals.insert(TensorId(0), 0);
        ctx.abi.tensor_ordinals.insert(TensorId(1), 1);
        ctx.abi.tensor_ordinals.insert(TensorId(3), 2);
        ctx.abi.tensor_dtypes.insert(TensorId(0), DType::BF16);
        ctx.abi.tensor_dtypes.insert(TensorId(1), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(2), DType::F32);
        ctx.abi.tensor_dtypes.insert(TensorId(3), DType::F32);
        ctx.abi.n_extent = Some(n_val);
        ctx.abi.k_extent = Some(k_val);

        let target = super::test_device::TestDeviceBuilder::cuda_sm86()
            .with_smem(96 * 1024, 100 * 1024)
            .build();

        // 1. Single-row CTA path (`in_n` guard -> `reduce_cta_f32_and_store` -> `is_tid0`
        //    -> `emit_scalar_outputs`) across CUDA sm_86, Metal, Vulkan, and CPU.
        let single_row_graph = ScheduledGraph {
            nodes: vec![
                ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(1)],
                        recipes: vec![
                            (TensorId(0), x_recipe.clone()),
                            (TensorId(1), w_recipe.clone()),
                        ],
                        tile_m: 1,
                        tile_n: 1,
                        tile_k: u32::from(planes.group_elems),
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: true,
                        smem_swizzle: None,
                    },
                    mapping: ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 1,
                        simd_lanes: 128,
                    },
                    outputs: vec![ResultEdge {
                        val: ValId(0),
                        residency: ValueResidency::Register,
                        consumers: vec![1],
                    }],
                },
                ScheduledNode {
                    work_domains: vec![WorkDomainId(1)],
                    kind: ScheduledNodeKind::ExactOrderedParallelOut {
                        stmts: vec![StmtId(2)],
                        parallel_output_axes: vec![2],
                    },
                    mapping: ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 0,
                        simd_lanes: 1,
                    },
                    outputs: vec![],
                },
            ],
        };

        let mut pb = PlanBuilder::new(&prog, target.clone());
        pb.push_kernel(
            single_row_graph.clone(),
            DispatchGrid::Direct([
                SymExpr::Const(i64::from(n_val)),
                SymExpr::Const(1),
                SymExpr::Const(1),
            ]),
            [128, 1, 1],
            ResourceBudget {
                regs_per_thread: 64,
                smem_bytes: 0,
                min_ctas_per_sm: 1,
                required_subgroup_size: Some(32),
            },
        )
        .expect("push single-row kernel");
        let art = pb
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish single-row plan");
        let kernel = match &art.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => unreachable!(),
        };

        let abi = ctx.direct_launch_abi();
        let ptx = PtxEmitter::new(
            PtxArch::Sm86,
            "gated_delta_q8g32s_mma16_bf16_single_row",
            abi,
        );
        lower_scheduled_kernel(&ptx, kernel, &ctx).expect("lower PTX sm_86");
        let _ = ptx.finish();

        let msl = MslEmitter::new(
            MslVersion::Metal3_2,
            "gated_delta_q8g32s_mma16_bf16_single_row",
            abi,
        );
        lower_scheduled_kernel(&msl, kernel, &ctx).expect("lower MSL");
        let _ = msl.finish();

        let spv = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "gated_delta_q8g32s_mma16_bf16_single_row",
            abi,
        );
        lower_scheduled_kernel(&spv, kernel, &ctx).expect("lower SPIR-V");
        let _ = spv.finish();

        let cpu = CpuSimdEmitter::new(
            CpuIsa::ArmNeonSdot,
            "gated_delta_q8g32s_mma16_bf16_single_row",
        );
        lower_scheduled_kernel(&cpu, kernel, &ctx).expect("lower CPU");
        let _ = cpu.try_finish_c_source().expect("emit C11");

        // 2. Segmented `MultiRowWarpMapping` path (`with_segmented_contract_dispatch`
        //    -> `if_else(in_seg)` -> `publish_multi_row_outputs` -> `ExactOrderedParallelOut`)
        //    on CUDA sm_86 under `EmissionVerifier::new_strict()`.
        let ctas_per_seg = i64::from(n_val.div_ceil(16));
        let seg_mrw = MultiRowWarpMapping {
            logical_n: SymExpr::Const(ctas_per_seg * 2 * 16),
            tile_n: 16,
            rows_per_warp: 4,
            subgroup_size: 32,
            code_word_schedule: CodeWordSchedule::FullSubblockPreload,
            access_mode: AccessMode::Default,
            row_layout: WarpRowLayout::Contiguous,
            tile_m: 1,
            logical_m: SymExpr::Const(1),
            segments: vec![
                SegmentedContractSlice {
                    logical_n: SymExpr::Const(i64::from(n_val)),
                    cta_count: SymExpr::Const(ctas_per_seg),
                    cta_base: SymExpr::Const(0),
                },
                SegmentedContractSlice {
                    logical_n: SymExpr::Const(i64::from(n_val)),
                    cta_count: SymExpr::Const(ctas_per_seg),
                    cta_base: SymExpr::Const(ctas_per_seg),
                },
            ],
        };
        let mut pb_seg = PlanBuilder::new(&prog, target);
        pb_seg
            .push_kernel_with_multi_row_warp_mapping(
                single_row_graph,
                DispatchGrid::Direct([
                    SymExpr::Const(ctas_per_seg * 2),
                    SymExpr::Const(1),
                    SymExpr::Const(1),
                ]),
                [128, 1, 1],
                ResourceBudget {
                    regs_per_thread: 64,
                    smem_bytes: 0,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(32),
                },
                Some(seg_mrw),
            )
            .expect("push segmented kernel");
        let art_seg = pb_seg
            .finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("finish segmented plan");
        let kernel_seg = match &art_seg.step_graph().nodes()[0] {
            StepNode::Kernel(k) => k,
            _ => unreachable!(),
        };
        let ptx_seg = PtxEmitter::new(
            PtxArch::Sm86,
            "gated_delta_q8g32s_mma16_bf16_segmented",
            abi,
        );
        lower_scheduled_kernel(&ptx_seg, kernel_seg, &ctx).expect("lower segmented PTX sm_86");
        let _ = ptx_seg.finish();
    }

    #[test]
    fn grouped_moe_w_row_base_mrw_tile_m_gt_1_and_rdna3_sg64_pass_strict_verify() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::registry;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            PrecisionContract, Block, ControlScopeId, LoopProgram, PhysicalView, PureBinaryOp,
            PureExpr, RegionValue, Stmt, StmtId, StorageAccess, StorageId, SymExpr, TensorDecl,
            TensorId, TensorRole, ValId, WorkDomainId, WorkDomainKind, WorkDomainRecord,
            WorkDomainStatus,
        };
        use seismic_operand::{
            DecodePlacement, NarrowCode, OperandFormat, OperandView, PackedFloat,
        };
        use seismic_schedule::{
            AccessMode, CodeWordSchedule, DispatchGrid, ExecutionMapping, MultiRowWarpMapping,
            PlanBuilder, PlanOptimality, ResourceBudget, ResultEdge, ScheduledGraph,
            ScheduledNode, ScheduledNodeKind, StepNode, ValueResidency,
            WarpRowLayout,
        };
        use crate::ptx::{PtxArch, PtxEmitter};
        use crate::spirv::{SpirvEmitter, SpirvTarget};

        let make_grouped_moe_program =
            |w_fmt: &str, m_val: i64, n_expert: i64, k_val: i64, num_experts: i64| {
                let w_tid = TensorId(0);
                let x_tid = TensorId(1);
                let y_tid = TensorId(2);
                let e_tid = TensorId(3);

                let ax_m = AxisId(0);
                let ax_n = AxisId(1);
                let ax_k = AxisId(2);
                let val_expert = ValId(0);
                let val_w_row_base = ValId(1);
                let val_w_row = ValId(2);
                let val_acc = ValId(3);
                let val_x = ValId(4);
                let val_w = ValId(5);
                let val_next = ValId(6);

                let mk_view = |sid: u32,
                               repr: &str,
                               dtype: DType,
                               extents: Vec<SymExpr>,
                               strides: Vec<SymExpr>,
                               access: StorageAccess| {
                    PhysicalView {
                        storage: StorageId(sid),
                        repr: registry::representation(repr).unwrap(),
                        decoded_dtype: dtype,
                        extents,
                        strides,
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access,
                        slab: None,
                    }
                };

                let k_loop = Stmt::For {
                    domain: WorkDomainId(0),
                    axis: ax_k,
                    start: SymExpr::Const(0),
                    end: SymExpr::Const(k_val),
                    step: SymExpr::Const(1),
                    parallel: false,
                    carries: vec![(
                        val_acc,
                        DType::F32,
                        PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                        PureExpr::Val(val_next),
                    )],
                    body: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(4),
                                Stmt::Load {
                                    scope: ControlScopeId(2),
                                    dst: val_x,
                                    tensor: x_tid,
                                    indices: vec![PureExpr::Axis(ax_m), PureExpr::Axis(ax_k)],
                                    dtype: DType::F16,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(5),
                                Stmt::Load {
                                    scope: ControlScopeId(2),
                                    dst: val_w,
                                    tensor: w_tid,
                                    indices: vec![PureExpr::Val(val_w_row), PureExpr::Axis(ax_k)],
                                    dtype: DType::F32,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(6),
                                Stmt::Let {
                                    dst: val_next,
                                    dtype: DType::F32,
                                    expr: PureExpr::Fma {
                                        a: Box::new(PureExpr::Val(val_x)),
                                        b: Box::new(PureExpr::Val(val_w)),
                                        c: Box::new(PureExpr::Val(val_acc)),
                                        dtype: DType::F32,
                                    },
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                };

                let prog = LoopProgram {
                    source_hash: 0x6D7A_1D01,
                    params: vec![],
                    tensors: vec![
                        TensorDecl {
                            id: w_tid,
                            view: mk_view(
                                0,
                                w_fmt,
                                DType::F32,
                                vec![
                                    SymExpr::Const(num_experts * n_expert),
                                    SymExpr::Const(k_val),
                                ],
                                vec![SymExpr::Const(k_val), SymExpr::Const(1)],
                                StorageAccess::DeviceRead,
                            ),
                            role: TensorRole::Input,
                        },
                        TensorDecl {
                            id: x_tid,
                            view: mk_view(
                                1,
                                "f16",
                                DType::F16,
                                vec![SymExpr::Const(m_val), SymExpr::Const(k_val)],
                                vec![SymExpr::Const(k_val), SymExpr::Const(1)],
                                StorageAccess::DeviceRead,
                            ),
                            role: TensorRole::Input,
                        },
                        TensorDecl {
                            id: y_tid,
                            view: mk_view(
                                2,
                                "f32",
                                DType::F32,
                                vec![SymExpr::Const(m_val), SymExpr::Const(n_expert)],
                                vec![SymExpr::Const(n_expert), SymExpr::Const(1)],
                                StorageAccess::DeviceReadWrite,
                            ),
                            role: TensorRole::Output,
                        },
                        TensorDecl {
                            id: e_tid,
                            view: mk_view(
                                3,
                                "u32",
                                DType::U32,
                                vec![SymExpr::Const(1)],
                                vec![SymExpr::Const(1)],
                                StorageAccess::DeviceRead,
                            ),
                            role: TensorRole::Input,
                        },
                    ],
                    body: Block {
                        scope: ControlScopeId(0),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(0),
                                Stmt::Load {
                                    scope: ControlScopeId(0),
                                    dst: val_expert,
                                    tensor: e_tid,
                                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                    dtype: DType::U32,
                                    component: None,
                                },
                            ),
                            (
                                StmtId(1),
                                Stmt::Let {
                                    dst: val_w_row_base,
                                    dtype: DType::U32,
                                    expr: PureExpr::Binary {
                                        op: PureBinaryOp::Mul,
                                        lhs: Box::new(PureExpr::Val(val_expert)),
                                        rhs: Box::new(PureExpr::Extent {
                                            tensor: y_tid,
                                            axis: 1,
                                        }),
                                        dtype: DType::U32,
                                    },
                                },
                            ),
                            (
                                StmtId(2),
                                Stmt::Let {
                                    dst: val_w_row,
                                    dtype: DType::U32,
                                    expr: PureExpr::Binary {
                                        op: PureBinaryOp::Add,
                                        lhs: Box::new(PureExpr::Val(val_w_row_base)),
                                        rhs: Box::new(PureExpr::Axis(ax_n)),
                                        dtype: DType::U32,
                                    },
                                },
                            ),
                            (StmtId(3), k_loop),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    result: RegionValue::Tensor(y_tid),
                    use_edges: vec![],
                    precision: PrecisionContract::default_fidelity_margin(),
                    work_domains: vec![WorkDomainRecord {
                        id: WorkDomainId(0),
                        kind: WorkDomainKind::Contraction,
                        has_observable_side_effect: true,
                        status: WorkDomainStatus::Unassigned,
                    }],
                };
                (prog, w_tid, x_tid, y_tid, e_tid, val_acc)
            };

        let mk_target = |_name: &str, sg: u32| {
            super::test_device::TestDeviceBuilder::cuda_sm86()
                .with_smem(96 * 1024, 100 * 1024)
                .with_subgroup_range(sg, sg)
                .build()
        };

        // 1. Grouped MoE (`w_row_base = expert_ids[0] * Extent(Y, 1)`) + `mrw_tile_m = 2`
        //    on CUDA sm_86 (`nvfp4g16a4@mma16`) -> emits branchless `prmt.b32` LUT + `v4.u32`
        //    and passes `EmissionVerifier::new_strict()`.
        {
            let (prog, w_tid, x_tid, y_tid, e_tid, val_sum) =
                make_grouped_moe_program("nvfp4g16a4@mma16", 4, 32, 128, 4);
            let mut ctx = LoweringContext::default().with_program(&prog);
            ctx.abi.tensor_ordinals.insert(w_tid, 0);
            ctx.abi.tensor_ordinals.insert(x_tid, 1);
            ctx.abi.tensor_ordinals.insert(y_tid, 2);
            ctx.abi.tensor_ordinals.insert(e_tid, 3);
            ctx.abi.tensor_dtypes.insert(w_tid, DType::F32);
            ctx.abi.tensor_dtypes.insert(x_tid, DType::F16);
            ctx.abi.tensor_dtypes.insert(y_tid, DType::F32);
            ctx.abi.tensor_dtypes.insert(e_tid, DType::U32);
            ctx.abi.m_extent = Some(4);
            ctx.abi.n_extent = Some(32);
            ctx.abi.k_extent = Some(128);
            let w_fmt = OperandFormat::from_registry_name("nvfp4g16a4@mma16").unwrap();
            let x_fmt = OperandFormat::from_registry_name("f16").unwrap();
            let w_recipe = ExecutableOperandRecipe::try_new(
                w_fmt,
                OperandView::NativeUnpack {
                    from: NarrowCode::E2M1,
                    to: PackedFloat::F16x2,
                },
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .unwrap();
            let x_recipe = ExecutableOperandRecipe::try_new(
                x_fmt,
                OperandView::DirectNative(MatrixElem::F16),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .unwrap();
            let graph = ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0), StmtId(1), StmtId(2), StmtId(3)],
                        recipes: vec![(x_tid, x_recipe), (w_tid, w_recipe)],
                        tile_m: 2,
                        tile_n: 16,
                        tile_k: 64,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: false,
                        smem_swizzle: None,
                    },
                    mapping: ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 1,
                        simd_lanes: 128,
                    },
                    outputs: vec![ResultEdge {
                        val: val_sum,
                        residency: ValueResidency::Global(y_tid),
                        consumers: vec![],
                    }],
                }],
            };
            let mrw = MultiRowWarpMapping {
                logical_n: SymExpr::Const(32),
                tile_n: 16,
                rows_per_warp: 4,
                subgroup_size: 32,
                code_word_schedule: CodeWordSchedule::FullSubblockPreload,
                access_mode: AccessMode::Default,
                row_layout: WarpRowLayout::Contiguous,
                tile_m: 2,
                logical_m: SymExpr::Const(4),
                segments: vec![],
            };
            let mut pb = PlanBuilder::new(&prog, mk_target("sm86", 32));
            pb.push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(1)]),
                [128, 1, 1],
                ResourceBudget {
                    regs_per_thread: 64,
                    smem_bytes: 512,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(32),
                },
                Some(mrw),
            )
            .expect("push grouped MoE sm_86 kernel");
            let art = pb
                .finish(PlanOptimality::ExactWithinDomain {
                    treewidth: 1,
                    states: 1,
                })
                .expect("finish grouped MoE sm_86 plan");
            let kernel = match &art.step_graph().nodes()[0] {
                StepNode::Kernel(k) => k,
                _ => unreachable!(),
            };
            let ptx = PtxEmitter::new(
                PtxArch::Sm86,
                "grouped_moe_nvfp4_mma16_mrw2_sm86",
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&ptx, kernel, &ctx)
                .expect("lower grouped MoE nvfp4g16a4@mma16 mrw_tile_m=2 on sm_86");
            let ptx_src = ptx.finish();
            assert!(
                ptx_src.contains("prmt.b32") && ptx_src.contains("0x3E3C3800, 0x46444240"),
                "sm_86 grouped MoE E2M1 must emit branchless prmt.b32 LUT:\n{ptx_src}"
            );
            assert!(
                ptx_src.contains("ld.global.v4.u32") && ptx_src.contains("fma.rn.f16x2"),
                "sm_86 grouped MoE nvfp4g16a4@mma16 must stay on fast v4.u32 + f16x2 path (no scalar fallback):\n{ptx_src}"
            );
            assert!(
                !ptx_src.contains("cvt.rn.f16x2.e2m1x2"),
                "sm_86 must never emit SM120-only cvt.rn.f16x2.e2m1x2:\n{ptx_src}"
            );
        }

        // 2. AMD RDNA3 wavefront64 (`sg = 64`) Vulkan SPIR-V on `q4k@mma16` with
        //    grouped MoE `w_row_base` + `mrw_tile_m = 2` -> enters `lower_contract_mma16_warp_tile`
        //    and passes `EmissionVerifier::new_strict()`!
        {
            let (prog, w_tid, x_tid, y_tid, e_tid, val_sum) =
                make_grouped_moe_program("q4k@mma16", 4, 32, 256, 4);
            let mut ctx = LoweringContext::default().with_program(&prog);
            ctx.abi.tensor_ordinals.insert(w_tid, 0);
            ctx.abi.tensor_ordinals.insert(x_tid, 1);
            ctx.abi.tensor_ordinals.insert(y_tid, 2);
            ctx.abi.tensor_ordinals.insert(e_tid, 3);
            ctx.abi.tensor_dtypes.insert(w_tid, DType::F32);
            ctx.abi.tensor_dtypes.insert(x_tid, DType::F16);
            ctx.abi.tensor_dtypes.insert(y_tid, DType::F32);
            ctx.abi.tensor_dtypes.insert(e_tid, DType::U32);
            ctx.abi.m_extent = Some(4);
            ctx.abi.n_extent = Some(32);
            ctx.abi.k_extent = Some(256);
            let w_fmt = OperandFormat::from_registry_name("q4k@mma16").unwrap();
            let x_fmt = OperandFormat::from_registry_name("f16").unwrap();
            let w_recipe = ExecutableOperandRecipe::try_new(
                w_fmt,
                OperandView::ScalarDecoded(DType::F32),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .unwrap();
            let x_recipe = ExecutableOperandRecipe::try_new(
                x_fmt,
                OperandView::DirectNative(MatrixElem::F16),
                None,
                DecodePlacement::InRegister,
                None,
                None,
                vec![],
                false,
            )
            .unwrap();
            let graph = ScheduledGraph {
                nodes: vec![ScheduledNode {
                    work_domains: vec![WorkDomainId(0)],
                    kind: ScheduledNodeKind::Contract {
                        contract_map: None,
                        stmts: vec![StmtId(0), StmtId(1), StmtId(2), StmtId(3)],
                        recipes: vec![(x_tid, x_recipe), (w_tid, w_recipe)],
                        tile_m: 2,
                        tile_n: 16,
                        tile_k: 64,
                        stages: 1,
                        use_cp_async: false,
                        streaming_loads: false,
                        smem_swizzle: None,
                    },
                    mapping: ExecutionMapping::CpuSimd {
                        worker_axis: 0,
                        simd_axis: 1,
                        simd_lanes: 128,
                    },
                    outputs: vec![ResultEdge {
                        val: val_sum,
                        residency: ValueResidency::Global(y_tid),
                        consumers: vec![],
                    }],
                }],
            };
            let mrw = MultiRowWarpMapping {
                logical_n: SymExpr::Const(32),
                tile_n: 16,
                rows_per_warp: 8,
                subgroup_size: 64,
                code_word_schedule: CodeWordSchedule::FullSubblockPreload,
                access_mode: AccessMode::Default,
                row_layout: WarpRowLayout::Contiguous,
                tile_m: 2,
                logical_m: SymExpr::Const(4),
                segments: vec![],
            };
            let mut pb = PlanBuilder::new(&prog, mk_target("rdna3_sg64", 64));
            pb.push_kernel_with_multi_row_warp_mapping(
                graph,
                DispatchGrid::Direct([SymExpr::Const(2), SymExpr::Const(2), SymExpr::Const(1)]),
                [128, 1, 1],
                ResourceBudget {
                    regs_per_thread: 64,
                    smem_bytes: 512,
                    min_ctas_per_sm: 1,
                    required_subgroup_size: Some(64),
                },
                Some(mrw),
            )
            .expect("push RDNA3 sg=64 kernel");
            let art = pb
                .finish(PlanOptimality::ExactWithinDomain {
                    treewidth: 1,
                    states: 1,
                })
                .expect("finish RDNA3 sg=64 plan");
            let kernel = match &art.step_graph().nodes()[0] {
                StepNode::Kernel(k) => k,
                _ => unreachable!(),
            };
            let spv_target = SpirvTarget::vulkan_1_3().with_subgroup_size(64);
            let spv = SpirvEmitter::new(
                spv_target,
                "rdna3_sg64_grouped_moe_q4k_mma16_mrw2",
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&spv, kernel, &ctx)
                .expect("lower RDNA3 sg=64 grouped MoE q4k@mma16 mrw_tile_m=2 SPIR-V");
            let spv_mod = spv.finish();
            assert!(!spv_mod.words.is_empty(), "RDNA3 sg=64 SPIR-V must emit non-empty module");
        }
    }

    #[test]
    fn selected_subwarp_q8_uses_local_recipe_and_refuses_exact() {
        for name in ["gguf_q8_0", "q8g32s@rows16"] {
            let (kernel, mut ctx, _) = dynamic_k_kernel_with_view(
                name, DType::F32, 128, Some(4), Some(OperandView::QuantizeActivationI8),
            );
            let emitter = PtxEmitter::new(PtxArch::Sm86, "selected_subwarp_q8", ctx.direct_launch_abi());
            lower_scheduled_kernel(&emitter, &kernel, &ctx).unwrap();
            assert!(emitter.finish().contains("dp4a.s32.s32"), "{name}");
            ctx.policy = ctx.policy.with_precision(seismic_lang::precision::PrecisionContract::Exact);
            let exact = PtxEmitter::new(PtxArch::Sm86, "exact_subwarp_q8", ctx.direct_launch_abi());
            assert!(lower_scheduled_kernel(&exact, &kernel, &ctx).is_err());
        }
    }

    #[test]
    fn subwarp_coalesced_gguf_q8_0_dp4a_ptx_audit() {
        use crate::msl::{MslEmitter, MslVersion};

        for arch in [PtxArch::Sm86, PtxArch::Sm120] {
            let (kernel, mut ctx, _) = make_dynamic_k_kernel("gguf_q8_0", DType::F32, 128, Some(4));
            ctx.policy = ctx
                .policy
                .with_quant_accum_admission(crate::lower::QuantAccumulationAdmission::QuantizedActI8);
            let emitter = PtxEmitter::new(
                arch,
                &format!("subwarp_q8_dp4a_{arch:?}"),
                ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&emitter, &kernel, &ctx)
                .unwrap_or_else(|e| panic!("PTX lowering failed for {arch:?}: {e}"));
            let ptx = emitter.finish();
            let hot = hot_loop_ptx(&ptx);

            let dp4a_count = hot.matches("dp4a.s32.s32").count();
            assert_eq!(
                dp4a_count, 4,
                "{arch:?} gguf_q8_0 MRW=4 hot loop must emit 4 dp4a.s32.s32 (1 per row), got {dp4a_count}\n{hot}"
            );
            assert!(
                hot.contains("shfl.sync.bfly.b32"),
                "{arch:?} gguf_q8_0 hot loop must emit 8-lane shfl.sync.bfly.b32 for activation quantization\n{hot}"
            );
            assert!(
                hot.contains("shfl.sync.idx.b32"),
                "{arch:?} gguf_q8_0 hot loop must emit shfl.sync.idx.b32 for coalesced align-down u32 weight shift\n{hot}"
            );
            let u32_loads = hot
                .lines()
                .filter(|l| l.contains("ld.global.") && l.contains(".u32") && !l.contains(".v4.u32"))
                .count();
            assert_eq!(
                u32_loads, 4,
                "{arch:?} gguf_q8_0 MRW=4 hot loop must emit 4 coalesced ld.global.u32 weight loads (1 per row, not 32), got {u32_loads}\n{hot}"
            );
            let u16_loads = hot
                .lines()
                .filter(|l| l.contains("ld.global.") && l.contains(".u16"))
                .count();
            assert!(
                u16_loads <= 8,
                "{arch:?} gguf_q8_0 MRW=4 hot loop must NOT emit ld.global.u16 per element (expected <=8: 1 scale + 1 guarded lane-7 tail per row), got {u16_loads}\n{hot}"
            );
            assert!(
                !hot.contains("add.u32") || !hot.lines().any(|l| l.trim().ends_with(", 32;")),
                "{arch:?} gguf_q8_0 MRW=4 hot loop must step by 4 blocks/warp (not 32 blocks/warp 1-lane-per-block stride)\n{hot}"
            );

            // Exact contract must stay on the exact F32 path (zero dp4a.s32.s32).
            let mut exact_ctx = ctx.clone();
            exact_ctx.policy = exact_ctx
                .policy
                .with_precision(seismic_lang::precision::PrecisionContract::Exact);
            let exact_emitter = PtxEmitter::new(
                arch,
                &format!("subwarp_q8_exact_{arch:?}"),
                exact_ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&exact_emitter, &kernel, &exact_ctx)
                .unwrap_or_else(|e| panic!("Exact PTX lowering failed for {arch:?}: {e}"));
            let exact_ptx = exact_emitter.finish();
            assert!(
                !exact_ptx.contains("dp4a.s32.s32"),
                "{arch:?} Exact contract must NOT emit dp4a.s32.s32"
            );
        }

        // Metal (non-dp4a target) must stay on the exact F32 path cleanly.
        let (kernel, mut msl_ctx, _) = make_dynamic_k_kernel("gguf_q8_0", DType::F32, 128, Some(4));
        msl_ctx.policy = msl_ctx
            .policy
            .with_quant_accum_admission(crate::lower::QuantAccumulationAdmission::QuantizedActI8);
        let msl = MslEmitter::new(
            MslVersion::Metal3_2,
            "subwarp_q8_metal_fallback",
            msl_ctx.direct_launch_abi(),
        );
        lower_scheduled_kernel(&msl, &kernel, &msl_ctx)
            .expect("Metal gguf_q8_0 must stay on existing exact F32 path cleanly");
        assert!(!msl.finish().is_empty());
    }

    #[test]
    fn subwarp_coalesced_gguf_q8_0_dp4a_numerical_parity() {
        struct ForceGuard;
        impl Drop for ForceGuard {
            fn drop(&mut self) {
                FORCE_SUBWARP_Q8_DP4A_FOR_TEST.with(|c| c.set(false));
            }
        }
        FORCE_SUBWARP_Q8_DP4A_FOR_TEST.with(|c| c.set(true));
        let _guard = ForceGuard;

        // `block_x = 16` (`subgroup_size = 16`, 2 sub-warps of 8 lanes, `rows_per_warp = 4`)
        // matches `CpuIsa::X86Avx512Vnni`'s 16-lane subgroup in `CpuSimdEmitter::execute` so
        // `shfl_idx_f32`, `shfl_bfly_f32`, and final `reduce_xor` execute across all 16 lanes.
        let (kernel, mut ctx, fmt) = make_dynamic_k_kernel("gguf_q8_0", DType::F32, 16, Some(4));
        ctx.policy = ctx
            .policy
            .with_quant_accum_admission(crate::lower::QuantAccumulationAdmission::QuantizedActI8);
        let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "subwarp_q8_dp4a_parity");
        lower_scheduled_kernel(&emitter, &kernel, &ctx)
            .expect("lower sub-warp coalesced gguf_q8_0 dp4a on CPU interpreter");

        for (n, k) in [(8usize, 256usize), (7, 160), (5, 100)] {
            let n_blocks = k.div_ceil(32);
            let mut w_bytes = vec![0u8; n * n_blocks * 34];
            let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ (k as u64) ^ ((n as u64) << 16);
            let mut next_u32 = || -> u32 {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 32) as u32
            };
            for row in 0..n {
                for blk in 0..n_blocks {
                    let base = (row * n_blocks + blk) * 34;
                    // Positive normal F16 scale in `[0.015625, 0.5)` (exponent 9..13).
                    let scale_bits: u16 = 0x2400u16 + ((next_u32() % 0x1000) as u16);
                    let scale_f16 = scale_bits.to_le_bytes();
                    w_bytes[base] = scale_f16[0];
                    w_bytes[base + 1] = scale_f16[1];
                    for j in 0..32 {
                        let q = ((next_u32() % 251) as i32 - 125) as i8;
                        w_bytes[base + 2 + j] = q as u8;
                    }
                }
            }
            let mut w_ref = vec![0.0f32; n * k];
            fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
                .expect("decode reference gguf_q8_0");

            let x_f32: Vec<f32> = (0..k)
                .map(|j| {
                    let t = 1.0 + 0.4 * ((j as f32) * 0.37).sin() + 0.25 * ((j as f32) * 0.13).cos();
                    t * 0.75
                })
                .collect();
            let mut x_bytes = Vec::with_capacity(k * 4);
            for &v in &x_f32 {
                x_bytes.extend_from_slice(&v.to_le_bytes());
            }

            let mut mem = CpuExecMemory::new();
            mem.set_bytes(0, x_bytes);
            mem.set_bytes(1, w_bytes);
            mem.set_bytes(2, vec![0xA5u8; n * 4]);
            let tile_n = kernel.multi_row_warp_mapping().as_ref().unwrap().tile_n as usize;
            for cta_x in 0..n.div_ceil(tile_n) {
                let mut u32_params = HashMap::new();
                u32_params.insert(0, n as u32);
                u32_params.insert(1, k as u32);
                let params = CpuExecParams {
                    u32_params,
                    ctaid: [cta_x as u32, 0, 0],
                    ..Default::default()
                };
                emitter
                    .execute(&mut mem, &params)
                    .unwrap_or_else(|e| panic!("CPU execute failed for N={n} K={k}: {e}"));
            }

            let out_bytes = mem.bytes(2).expect("output buffer");
            // Reference per-32-element quantized x for exact Q8_0 dp4a verification
            // (aligned blocks `0..full_aligned_subs` use Q8_0 act quant; remainder uses exact F32).
            let full_aligned_blocks = ((k / 32) / 2) * 2;
            let mut x_q_ref = x_f32.clone();
            for blk in 0..full_aligned_blocks {
                let base = blk * 32;
                let amax = x_f32[base..base + 32]
                    .iter()
                    .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                if amax > 0.0 {
                    let x_scale = amax / 127.0;
                    let inv_scale = 127.0 / amax;
                    for j in 0..32 {
                        let q = (x_f32[base + j] * inv_scale)
                            .clamp(-127.0, 127.0)
                            .round_ties_even();
                        x_q_ref[base + j] = q * x_scale;
                    }
                }
            }

            let x_norm = x_f32.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
            let mut sq_err_sum = 0.0f64;
            let mut sq_ref_sum = 0.0f64;
            for row in 0..n {
                let got = f32::from_le_bytes(out_bytes[row * 4..(row + 1) * 4].try_into().unwrap());
                let mut exp_f32_acc = 0.0f64;
                let mut exp_q8_acc = 0.0f64;
                let mut w_sq_sum = 0.0f64;
                for col in 0..k {
                    let wv = f64::from(w_ref[row * k + col]);
                    w_sq_sum += wv * wv;
                    exp_f32_acc += wv * f64::from(x_f32[col]);
                    exp_q8_acc += wv * f64::from(x_q_ref[col]);
                }
                let exp_q8 = exp_q8_acc as f32;
                let q8_tol = 1e-4f32.max(exp_q8.abs() * 1e-4);
                assert!(
                    (got - exp_q8).abs() <= q8_tol,
                    "sub-warp gguf_q8_0 dp4a exact-quant mismatch N={n} K={k} row={row}: got={got}, exp_q8={exp_q8}, diff={}",
                    (got - exp_q8).abs()
                );

                let diff = f64::from(got) - exp_f32_acc;
                let row_rel = diff.abs() / (w_sq_sum.sqrt() * x_norm).max(1.0);
                assert!(
                    row_rel < 5e-3,
                    "sub-warp gguf_q8_0 dp4a F32 row parity mismatch N={n} K={k} row={row}: got={got}, expected={exp_f32_acc}, norm_rel={row_rel:.6}"
                );
                sq_err_sum += diff * diff;
                sq_ref_sum += exp_f32_acc * exp_f32_acc;
            }
            let l2_rel_err = (sq_err_sum / sq_ref_sum.max(1.0)).sqrt();
            assert!(
                l2_rel_err < 5e-3,
                "sub-warp gguf_q8_0 dp4a F32 L2 parity mismatch N={n} K={k}: l2_rel_err={l2_rel_err:.6}"
            );
        }
    }

    #[test]
    fn packed_rows_q8g32s_dp4a_ptx_audit() {
        use crate::msl::{MslEmitter, MslVersion};

        for (fmt_name, x_dtype) in [
            ("q8g32s@rows16", DType::F32),
            ("q8g32s@rows16", DType::F16),
            ("q8g32s@rows8", DType::F32),
        ] {
            for arch in [PtxArch::Sm86, PtxArch::Sm120] {
                let (kernel, mut ctx, _) = make_dynamic_k_kernel(fmt_name, x_dtype, 128, Some(4));
                ctx.policy = ctx
                    .policy
                    .with_quant_accum_admission(crate::lower::QuantAccumulationAdmission::QuantizedActI8);
                let emitter = PtxEmitter::new(
                    arch,
                    &format!("packed_rows_q8_dp4a_{arch:?}"),
                    ctx.direct_launch_abi(),
                );
                lower_scheduled_kernel(&emitter, &kernel, &ctx)
                    .unwrap_or_else(|e| panic!("PTX lowering failed for {fmt_name} {arch:?}: {e}"));
                let ptx = emitter.finish();
                let hot = hot_loop_ptx(&ptx);

                let dp4a_count = hot.matches("dp4a.s32.s32").count();
                assert_eq!(
                    dp4a_count, 4,
                    "{arch:?} {fmt_name} ({x_dtype:?}) MRW=4 hot loop must emit 4 dp4a.s32.s32 (1 per row), got {dp4a_count}\n{hot}"
                );
                assert!(
                    hot.contains("shfl.sync.bfly.b32"),
                    "{arch:?} {fmt_name} hot loop must emit 8-lane shfl.sync.bfly.b32 for activation quantization\n{hot}"
                );
                let u32_loads = hot
                    .lines()
                    .filter(|l| {
                        l.contains("ld.global.")
                            && l.contains(".u32")
                            && !l.contains(".v4.u32")
                            && !l.contains(".v2.u32")
                    })
                    .count();
                assert_eq!(
                    u32_loads, 4,
                    "{arch:?} {fmt_name} ({x_dtype:?}) MRW=4 hot loop must emit 4 coalesced ld.global.u32 weight loads (1 per row), got {u32_loads}\n{hot}"
                );
                if x_dtype == DType::F32 {
                    assert!(
                        hot.contains("ld.global.") && hot.contains(".v4.u32"),
                        "{arch:?} {fmt_name} F32 hot loop must load x via ld.global.v4.u32\n{hot}"
                    );
                }

                // Exact contract must stay on the exact F32 path (zero dp4a.s32.s32).
                let mut exact_ctx = ctx.clone();
                exact_ctx.policy = exact_ctx
                    .policy
                    .with_precision(seismic_lang::precision::PrecisionContract::Exact);
                let exact_emitter = PtxEmitter::new(
                    arch,
                    &format!("packed_rows_q8_exact_{arch:?}"),
                    exact_ctx.direct_launch_abi(),
                );
                lower_scheduled_kernel(&exact_emitter, &kernel, &exact_ctx)
                    .unwrap_or_else(|e| panic!("Exact PTX lowering failed for {fmt_name} {arch:?}: {e}"));
                let exact_ptx = exact_emitter.finish();
                assert!(
                    !exact_ptx.contains("dp4a.s32.s32"),
                    "{arch:?} {fmt_name} Exact contract must NOT emit dp4a.s32.s32"
                );
            }

            // Metal (non-dp4a target) must stay on the exact F32 path cleanly.
            let (kernel, mut msl_ctx, _) = make_dynamic_k_kernel(fmt_name, x_dtype, 128, Some(4));
            msl_ctx.policy = msl_ctx
                .policy
                .with_quant_accum_admission(crate::lower::QuantAccumulationAdmission::QuantizedActI8);
            let msl = MslEmitter::new(
                MslVersion::Metal3_2,
                "packed_rows_q8_metal_fallback",
                msl_ctx.direct_launch_abi(),
            );
            lower_scheduled_kernel(&msl, &kernel, &msl_ctx)
                .expect("Metal PackedRows q8g32s must stay on exact F32 path cleanly");
            assert!(!msl.finish().is_empty());
        }
    }

    #[test]
    fn packed_rows_q8g32s_dp4a_numerical_parity_and_nonfinite() {
        struct ForceGuard;
        impl Drop for ForceGuard {
            fn drop(&mut self) {
                FORCE_SUBWARP_Q8_DP4A_FOR_TEST.with(|c| c.set(false));
            }
        }
        FORCE_SUBWARP_Q8_DP4A_FOR_TEST.with(|c| c.set(true));
        let _guard = ForceGuard;

        for fmt_name in ["q8g32s@rows16", "q8g32s@rows8"] {
            let (kernel, mut ctx, fmt) = make_dynamic_k_kernel(fmt_name, DType::F32, 16, Some(4));
            ctx.policy = ctx
                .policy
                .with_quant_accum_admission(crate::lower::QuantAccumulationAdmission::QuantizedActI8);
            let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "packed_rows_q8_dp4a_parity");
            lower_scheduled_kernel(&emitter, &kernel, &ctx)
                .unwrap_or_else(|e| panic!("lower {fmt_name} dp4a on CPU interpreter failed: {e}"));

            let rl = match fmt.kind() {
                RepresentationKind::PackedRows(rl) => rl,
                _ => unreachable!(),
            };

            for (n, k) in [(8usize, 256usize), (7, 160), (5, 100)] {
                let w_bytes_len = rl.bytes(&[n as u64, k as u64]).unwrap() as usize;
                let mut st = 0x51A7_9E37_79B9_7F4Au64 ^ (k as u64) ^ ((n as u64) << 16);
                let mut w_bytes = vec![0u8; w_bytes_len];
                for (i, byte) in w_bytes.iter_mut().enumerate() {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = (st >> 56) as u8;
                    *byte = if i % 2 == 1 { (v & 0x3B) | 0x20 } else { v & 0x7E };
                }
                let mut w_ref = vec![0.0f32; n * k];
                fmt.decode_stored_from_planes(&[n as u64, k as u64], &w_bytes, &mut w_ref)
                    .unwrap_or_else(|e| panic!("decode {fmt_name}: {e}"));

                let x_f32: Vec<f32> = (0..k)
                    .map(|j| {
                        let t = 1.0
                            + 0.4 * ((j as f32) * 0.37).sin()
                            + 0.25 * ((j as f32) * 0.13).cos();
                        t * 0.75
                    })
                    .collect();
                let mut x_bytes = Vec::with_capacity(k * 4);
                for &v in &x_f32 {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                }

                let mut mem = CpuExecMemory::new();
                mem.set_bytes(0, x_bytes);
                mem.set_bytes(1, w_bytes.clone());
                mem.set_bytes(2, vec![0xA5u8; n * 4]);
                let tile_n = kernel.multi_row_warp_mapping().as_ref().unwrap().tile_n as usize;
                for cta_x in 0..n.div_ceil(tile_n) {
                    let mut u32_params = HashMap::new();
                    u32_params.insert(0, n as u32);
                    u32_params.insert(1, k as u32);
                    let params = CpuExecParams {
                        u32_params,
                        ctaid: [cta_x as u32, 0, 0],
                        ..Default::default()
                    };
                    emitter
                        .execute(&mut mem, &params)
                        .unwrap_or_else(|e| panic!("CPU execute failed for {fmt_name} N={n} K={k}: {e}"));
                }

                let out_bytes = mem.bytes(2).expect("output buffer");
                let full_aligned_blocks = ((k / 32) / 2) * 2;
                let mut x_q_ref = x_f32.clone();
                for blk in 0..full_aligned_blocks {
                    let base = blk * 32;
                    let amax = x_f32[base..base + 32]
                        .iter()
                        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                    if amax > 0.0 {
                        let x_scale = amax / 127.0;
                        let inv_scale = 127.0 / amax;
                        for j in 0..32 {
                            let q = (x_f32[base + j] * inv_scale)
                                .clamp(-127.0, 127.0)
                                .round_ties_even();
                            x_q_ref[base + j] = q * x_scale;
                        }
                    }
                }

                let x_norm = x_f32.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
                let mut sq_err_sum = 0.0f64;
                let mut sq_ref_sum = 0.0f64;
                for row in 0..n {
                    let got =
                        f32::from_le_bytes(out_bytes[row * 4..(row + 1) * 4].try_into().unwrap());
                    let mut exp_f32_acc = 0.0f64;
                    let mut exp_q8_acc = 0.0f64;
                    let mut w_sq_sum = 0.0f64;
                    for col in 0..k {
                        let wv = f64::from(w_ref[row * k + col]);
                        w_sq_sum += wv * wv;
                        exp_f32_acc += wv * f64::from(x_f32[col]);
                        exp_q8_acc += wv * f64::from(x_q_ref[col]);
                    }
                    let exp_q8 = exp_q8_acc as f32;
                    let q8_tol = 1e-4f32.max(exp_q8.abs() * 1e-4);
                    assert!(
                        (got - exp_q8).abs() <= q8_tol,
                        "{fmt_name} dp4a exact-quant mismatch N={n} K={k} row={row}: got={got}, exp_q8={exp_q8}"
                    );
                    let diff = f64::from(got) - exp_f32_acc;
                    let row_rel = diff.abs() / (w_sq_sum.sqrt() * x_norm).max(1.0);
                    assert!(
                        row_rel < 5e-3,
                        "{fmt_name} dp4a F32 row parity mismatch N={n} K={k} row={row}: got={got}, expected={exp_f32_acc}, norm_rel={row_rel:.6}"
                    );
                    sq_err_sum += diff * diff;
                    sq_ref_sum += exp_f32_acc * exp_f32_acc;
                }
                let l2_rel_err = (sq_err_sum / sq_ref_sum.max(1.0)).sqrt();
                assert!(
                    l2_rel_err < 5e-3,
                    "{fmt_name} dp4a F32 L2 parity mismatch N={n} K={k}: l2_rel_err={l2_rel_err:.6}"
                );
            }

            // IEEE-754 non-finite activation propagation: NaN, +Inf, and -Inf in any lane
            // must propagate as NaN via `x_scale = NaN` (never silently clamped to 0.0).
            let (n, k) = (4usize, 64usize);
            let w_bytes_len = rl.bytes(&[n as u64, k as u64]).unwrap() as usize;
            let w_bytes = vec![0x20u8; w_bytes_len];
            for (label, bad_val) in [
                ("NaN", f32::NAN),
                ("+Inf", f32::INFINITY),
                ("-Inf", f32::NEG_INFINITY),
            ] {
                let mut x_f32 = vec![0.5f32; k];
                x_f32[19] = bad_val;
                let mut x_bytes = Vec::with_capacity(k * 4);
                for &v in &x_f32 {
                    x_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let mut mem = CpuExecMemory::new();
                mem.set_bytes(0, x_bytes);
                mem.set_bytes(1, w_bytes.clone());
                mem.set_bytes(2, vec![0u8; n * 4]);
                let mut u32_params = HashMap::new();
                u32_params.insert(0, n as u32);
                u32_params.insert(1, k as u32);
                let params = CpuExecParams {
                    u32_params,
                    ctaid: [0, 0, 0],
                    ..Default::default()
                };
                emitter
                    .execute(&mut mem, &params)
                    .unwrap_or_else(|e| panic!("{fmt_name} non-finite ({label}) execute failed: {e}"));
                let out_bytes = mem.bytes(2).expect("output buffer");
                for row in 0..n {
                    let got =
                        f32::from_le_bytes(out_bytes[row * 4..(row + 1) * 4].try_into().unwrap());
                    assert!(
                        got.is_nan(),
                        "{fmt_name} dp4a must propagate {label} as NaN on row {row}, got {got}"
                    );
                }
            }
        }
    }
}
