//! Analytical resource estimation, per-tensor physical byte traffic,
//! whole-step `StepGraph` protocol placement (`InDispatch` vs `SplitAtPublication`),
//! and exact bounded-treewidth DP (`O(N_ops * K^{w+1})`).

use std::collections::{BTreeSet, HashMap, HashSet};

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::registry::{Layout, RepresentationKind};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, LoopProgram, PureExpr, RegionParam, RegionValue, Stmt, SymExpr, TensorDecl,
    TensorId, TensorRole, ValId,
};
use seismic_operand::{
    BackendTarget, CodeSemantics, DecodePlacement, MmaElem, MmaSpec, OperandFormat, ScaleLayout,
};

use crate::{
    check_resource_budget, BoundTensorView, CompiledArtifact, DispatchGrid,
    LinearRecurrenceFactorization, PlanBuilder, PlanOptimality, ProtocolNode, ResourceBudget,
    ScheduledGraph, ScheduledNode, ScheduledNodeKind, StepEdgeKind, StepNodeId, TargetContext,
    TargetPhysics, TensorTraffic, ValueResidency,
};

// ---- 1. Analytical Kernel Resource Estimation ----

/// Single-owner SMEM byte requirement for `Layout::Mma16` warp-tile cross-warp
/// reduction (`mma16_tile_reduce` in `contract_quantized.rs`):
/// `tile_m.max(1) * warps_per_cta * 64` bytes when `subgroup_size == 32` and
/// `block_threads >= 32` (16 `f32` partial sums per warp per batch row).
pub fn mma16_warp_tile_reduce_smem_bytes(
    tile_m: u32,
    block_threads: u32,
    subgroup_size: u32,
) -> u32 {
    if subgroup_size == 32 && block_threads >= 32 {
        let warps_per_cta = block_threads / 32;
        tile_m
            .max(1)
            .saturating_mul(warps_per_cta)
            .saturating_mul(64)
    } else {
        0
    }
}

/// Single-owner SMEM byte requirement for a `ChunkedWy` node with
/// `(factorization, chunk_size, block_threads)`.
///
/// - `Diagonal` uses zero shared memory (purely register-resident decay/bias).
/// - `DiagonalPlusRank1` allocates 5 per-thread private `f32` chunk arrays
///   (`wy_alpha`, `wy_u`, `wy_w`, `wy_v`, `wy_p`), totaling
///   `5 * chunk_size.max(1) * block_threads * 4` bytes.
pub fn wy_smem_bytes(
    factorization: &LinearRecurrenceFactorization,
    chunk_size: u32,
    block_threads: u32,
) -> u32 {
    match factorization {
        LinearRecurrenceFactorization::Diagonal { .. } => 0,
        LinearRecurrenceFactorization::DiagonalPlusRank1 { .. } => 5u32
            .saturating_mul(chunk_size.max(1))
            .saturating_mul(block_threads)
            .saturating_mul(4),
    }
}

/// Single-owner SMEM byte requirement for CTA-cooperative multi-warp reduction
/// partials (`cta_coop_reduce_partials[num_warps * 4]`).
///
/// Allocated once per kernel when a multi-warp CTA (`block_threads > subgroup_size`,
/// `block_threads % subgroup_size == 0`) executes a CTA-cooperative reduction.
pub fn cta_coop_reduce_smem_bytes(block_threads: u32, subgroup_size: u32) -> u32 {
    if subgroup_size > 0 && block_threads > subgroup_size && block_threads % subgroup_size == 0 {
        (block_threads / subgroup_size).saturating_mul(4)
    } else {
        0
    }
}

/// Structured 32-bit VGPR breakdown for a scheduled node or fused kernel group,
/// derived from static IR live-value ranges, MMA fragment geometry, and tensor
/// address descriptors rather than hardcoded statement/baseline guesses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegisterBreakdown {
    /// Base pointer / coordinate / loop-index address descriptors shared across
    /// stages fused into one kernel launch.
    pub shared_addr_regs: u32,
    /// Persistent loop-carried accumulators, MMA output fragments, and reduction state.
    pub persistent_acc_regs: u32,
    /// Peak simultaneously live transient values / operand fragments / scratch registers.
    pub temp_scratch_regs: u32,
}

impl RegisterBreakdown {
    pub const fn total(self) -> u32 {
        self.shared_addr_regs
            .saturating_add(self.persistent_acc_regs)
            .saturating_add(self.temp_scratch_regs)
    }

    /// Combine two stage breakdowns under sequential or horizontal fusion:
    /// - Horizontal sibling fusion shares input/addressing descriptors (`max`),
    ///   keeps both sibling accumulator tiles live simultaneously (`sum`), and
    ///   reuses transient operand/decode scratch across siblings (`max`).
    /// - Sequential fusion shares addressing descriptors (`max`). On targets
    ///   without dynamic-caching union tax, non-overlapping sequential stages
    ///   reuse both accumulator and scratch registers (`max`). On dynamic-caching
    ///   union-tax targets, the static working sets outside shared addressing
    ///   are summed.
    pub const fn combine(self, other: Self, union_tax: bool, is_horizontal: bool) -> Self {
        let shared_addr_regs = if self.shared_addr_regs >= other.shared_addr_regs {
            self.shared_addr_regs
        } else {
            other.shared_addr_regs
        };
        let persistent_acc_regs = if is_horizontal || union_tax {
            self.persistent_acc_regs
                .saturating_add(other.persistent_acc_regs)
        } else if self.persistent_acc_regs >= other.persistent_acc_regs {
            self.persistent_acc_regs
        } else {
            other.persistent_acc_regs
        };
        let temp_scratch_regs = if !is_horizontal && union_tax {
            self.temp_scratch_regs
                .saturating_add(other.temp_scratch_regs)
        } else if self.temp_scratch_regs >= other.temp_scratch_regs {
            self.temp_scratch_regs
        } else {
            other.temp_scratch_regs
        };
        Self {
            shared_addr_regs,
            persistent_acc_regs,
            temp_scratch_regs,
        }
    }

    /// Reconcile a node's IR-derived breakdown with an explicit caller-supplied
    /// `total_regs` (preserving exact IR proportions while honoring explicit
    /// `ResourceBudget::regs_per_thread` overrides in tests or post-solve updates).
    pub fn reconciled_with_total(mut self, total_regs: u32, prefer_acc: bool) -> Self {
        let cur = self.total();
        if total_regs > cur {
            let extra = total_regs - cur;
            if prefer_acc {
                self.persistent_acc_regs = self.persistent_acc_regs.saturating_add(extra);
            } else {
                self.temp_scratch_regs = self.temp_scratch_regs.saturating_add(extra);
            }
        } else if total_regs < cur {
            let mut trim = cur - total_regs;
            let from_temp = trim.min(self.temp_scratch_regs);
            self.temp_scratch_regs -= from_temp;
            trim -= from_temp;
            let from_acc = trim.min(self.persistent_acc_regs);
            self.persistent_acc_regs -= from_acc;
            trim -= from_acc;
            self.shared_addr_regs = self.shared_addr_regs.saturating_sub(trim);
        }
        self
    }
}

fn dtype_vgprs(dtype: DType) -> u32 {
    let bytes = dtype.bytes() as u32;
    if bytes <= 4 { 1 } else { bytes.div_ceil(4) }
}

const fn mma_elem_bits(elem: MmaElem) -> u32 {
    match elem {
        MmaElem::NvFp4 | MmaElem::MxFp4 => 4,
        MmaElem::S8 | MmaElem::MxFp8 => 8,
        MmaElem::F16 | MmaElem::BF16 => 16,
        MmaElem::TF32 | MmaElem::F32 | MmaElem::S32 => 32,
    }
}

fn collect_pure_expr_uses(
    expr: &PureExpr,
    vals: &mut HashSet<ValId>,
    axes: &mut HashSet<AxisId>,
    tensors: &mut HashSet<TensorId>,
) {
    match expr {
        PureExpr::Const(_) => {}
        PureExpr::Val(v) => {
            vals.insert(*v);
        }
        PureExpr::Axis(ax) => {
            axes.insert(*ax);
        }
        PureExpr::Extent { tensor, .. } => {
            tensors.insert(*tensor);
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => collect_pure_expr_uses(arg, vals, axes, tensors),
        PureExpr::Math { args, .. } => {
            for a in args {
                collect_pure_expr_uses(a, vals, axes, tensors);
            }
        }
        PureExpr::Binary { lhs, rhs, .. } => {
            collect_pure_expr_uses(lhs, vals, axes, tensors);
            collect_pure_expr_uses(rhs, vals, axes, tensors);
        }
        PureExpr::Fma { a, b, c, .. } => {
            collect_pure_expr_uses(a, vals, axes, tensors);
            collect_pure_expr_uses(b, vals, axes, tensors);
            collect_pure_expr_uses(c, vals, axes, tensors);
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            collect_pure_expr_uses(cond, vals, axes, tensors);
            collect_pure_expr_uses(then_val, vals, axes, tensors);
            collect_pure_expr_uses(else_val, vals, axes, tensors);
        }
    }
}

fn collect_region_value_uses(
    rv: &RegionValue,
    vals: &mut HashSet<ValId>,
    axes: &mut HashSet<AxisId>,
    tensors: &mut HashSet<TensorId>,
) {
    match rv {
        RegionValue::Scalar(e, _) => collect_pure_expr_uses(e, vals, axes, tensors),
        RegionValue::Tensor(tid) => {
            tensors.insert(*tid);
        }
        RegionValue::Tuple(items) => {
            for item in items {
                collect_region_value_uses(item, vals, axes, tensors);
            }
        }
    }
}

fn collect_block_metadata(
    block: &Block,
    val_regs: &mut HashMap<ValId, u32>,
    carry_vals: &mut HashSet<ValId>,
    axes: &mut HashSet<AxisId>,
    tensors: &mut HashSet<TensorId>,
    enclosing_carry_regs: u32,
    max_carry_regs: &mut u32,
) {
    *max_carry_regs = (*max_carry_regs).max(enclosing_carry_regs);
    for (_, stmt) in &block.stmts {
        match stmt {
            Stmt::Let {
                dst, dtype, expr, ..
            } => {
                // Compile-time constants and kernel-uniform tensor extents
                // rematerialize as immediates / SGPRs (0 per-thread VGPRs).
                let regs = if matches!(expr, PureExpr::Const(_) | PureExpr::Extent { .. }) {
                    0
                } else {
                    dtype_vgprs(*dtype)
                };
                val_regs.insert(*dst, regs);
            }
            Stmt::DivRem { dst, dtype, .. } => {
                val_regs.insert(*dst, dtype_vgprs(*dtype));
            }
            Stmt::Load {
                dst,
                tensor,
                dtype,
                ..
            } => {
                val_regs.insert(*dst, dtype_vgprs(*dtype));
                tensors.insert(*tensor);
            }
            Stmt::Store { tensor, .. } => {
                tensors.insert(*tensor);
            }
            Stmt::Repack { src, dst, .. } => {
                tensors.insert(*src);
                tensors.insert(*dst);
            }
            Stmt::Atomic {
                dst_val,
                tensor,
                dtype,
                ..
            } => {
                val_regs.insert(*dst_val, dtype_vgprs(*dtype));
                tensors.insert(*tensor);
            }
            Stmt::If {
                then_block,
                else_block,
                joins,
                ..
            } => {
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(v, dt) = param {
                        val_regs.insert(*v, dtype_vgprs(*dt));
                    }
                }
                collect_block_metadata(
                    then_block,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                    enclosing_carry_regs,
                    max_carry_regs,
                );
                collect_block_metadata(
                    else_block,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                    enclosing_carry_regs,
                    max_carry_regs,
                );
            }
            Stmt::For {
                axis,
                carries,
                body,
                ..
            } => {
                axes.insert(*axis);
                let mut loop_carries = 0u32;
                for (v, dt, _, _) in carries {
                    let r = dtype_vgprs(*dt);
                    val_regs.insert(*v, r);
                    carry_vals.insert(*v);
                    loop_carries = loop_carries.saturating_add(r);
                }
                collect_block_metadata(
                    body,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                    enclosing_carry_regs.saturating_add(loop_carries),
                    max_carry_regs,
                );
            }
            Stmt::While {
                cond_block,
                carries,
                body,
                ..
            } => {
                let mut loop_carries = 0u32;
                for (v, dt, _, _) in carries {
                    let r = dtype_vgprs(*dt);
                    val_regs.insert(*v, r);
                    carry_vals.insert(*v);
                    loop_carries = loop_carries.saturating_add(r);
                }
                let next_carry = enclosing_carry_regs.saturating_add(loop_carries);
                collect_block_metadata(
                    cond_block,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                    next_carry,
                    max_carry_regs,
                );
                collect_block_metadata(
                    body,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                    next_carry,
                    max_carry_regs,
                );
            }
            Stmt::Check { .. } | Stmt::Return { .. } => {}
        }
    }
}

fn live_temp_vgprs(
    live: &HashSet<ValId>,
    val_regs: &HashMap<ValId, u32>,
    carry_vals: &HashSet<ValId>,
) -> u32 {
    live.iter()
        .filter(|v| !carry_vals.contains(v))
        .map(|v| val_regs.get(v).copied().unwrap_or(1))
        .fold(0u32, u32::saturating_add)
}

#[derive(Clone, Default)]
struct BlockIoSummary {
    uses: HashSet<ValId>,
    defs: HashSet<ValId>,
}

/// Bottom-up O(N) single-pass summary of upward-exposed `uses` and guaranteed
/// `defs` for every `Block` in the IR tree so `analyze_block_liveness` closes
/// `For`/`While` back-edges in a single pass instead of re-scanning nested loop
/// bodies exponentially (`mwwpbu #5`).
fn summarize_block_io(
    block: &Block,
    summaries: &mut HashMap<*const Block, BlockIoSummary>,
    axes: &mut HashSet<AxisId>,
    tensors: &mut HashSet<TensorId>,
) -> BlockIoSummary {
    let mut uses: HashSet<ValId> = HashSet::new();
    let mut defs: HashSet<ValId> = HashSet::new();

    for (_, stmt) in block.stmts.iter().rev() {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                uses.remove(dst);
                defs.insert(*dst);
                collect_pure_expr_uses(expr, &mut uses, axes, tensors);
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                uses.remove(dst);
                defs.insert(*dst);
                collect_pure_expr_uses(lhs, &mut uses, axes, tensors);
                collect_pure_expr_uses(rhs, &mut uses, axes, tensors);
            }
            Stmt::Load { dst, indices, .. } => {
                uses.remove(dst);
                defs.insert(*dst);
                for idx in indices {
                    collect_pure_expr_uses(idx, &mut uses, axes, tensors);
                }
            }
            Stmt::Store { indices, value, .. } => {
                for idx in indices {
                    collect_pure_expr_uses(idx, &mut uses, axes, tensors);
                }
                collect_pure_expr_uses(value, &mut uses, axes, tensors);
            }
            Stmt::Repack {
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                for e in src_batch_indices {
                    collect_pure_expr_uses(e, &mut uses, axes, tensors);
                }
                if let Some(e) = src_byte_offset {
                    collect_pure_expr_uses(e, &mut uses, axes, tensors);
                }
                for e in dst_batch_indices {
                    collect_pure_expr_uses(e, &mut uses, axes, tensors);
                }
                if let Some(e) = row_unit {
                    collect_pure_expr_uses(e, &mut uses, axes, tensors);
                }
                collect_pure_expr_uses(k_unit, &mut uses, axes, tensors);
            }
            Stmt::Atomic {
                dst_val,
                indices,
                args,
                ..
            } => {
                uses.remove(dst_val);
                defs.insert(*dst_val);
                for idx in indices {
                    collect_pure_expr_uses(idx, &mut uses, axes, tensors);
                }
                for a in args {
                    collect_pure_expr_uses(a, &mut uses, axes, tensors);
                }
            }
            Stmt::Check { cond, .. } => {
                collect_pure_expr_uses(cond, &mut uses, axes, tensors);
            }
            Stmt::Return { value } => {
                collect_region_value_uses(value, &mut uses, axes, tensors);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = param {
                        uses.remove(v);
                        defs.insert(*v);
                    }
                }
                let then_sum = summarize_block_io(then_block, summaries, axes, tensors);
                let else_sum = summarize_block_io(else_block, summaries, axes, tensors);
                let mut then_out = uses.clone();
                let mut else_out = uses;
                for (_, then_yield, else_yield) in joins {
                    collect_region_value_uses(then_yield, &mut then_out, axes, tensors);
                    collect_region_value_uses(else_yield, &mut else_out, axes, tensors);
                }
                for d in &then_sum.defs {
                    then_out.remove(d);
                }
                then_out.extend(then_sum.uses.iter().copied());
                for d in &else_sum.defs {
                    else_out.remove(d);
                }
                else_out.extend(else_sum.uses.iter().copied());
                uses = then_out;
                uses.extend(else_out);
                collect_pure_expr_uses(cond, &mut uses, axes, tensors);
                for d in &then_sum.defs {
                    if else_sum.defs.contains(d) {
                        defs.insert(*d);
                    }
                }
            }
            Stmt::For { carries, body, .. } => {
                let body_sum = summarize_block_io(body, summaries, axes, tensors);
                let mut loop_out = uses;
                for (_, _, _, next_expr) in carries {
                    collect_pure_expr_uses(next_expr, &mut loop_out, axes, tensors);
                }
                for d in &body_sum.defs {
                    loop_out.remove(d);
                }
                loop_out.extend(body_sum.uses.iter().copied());
                for (v, _, _, _) in carries {
                    loop_out.remove(v);
                    defs.insert(*v);
                }
                for (_, _, init_expr, _) in carries {
                    collect_pure_expr_uses(init_expr, &mut loop_out, axes, tensors);
                }
                uses = loop_out;
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                let body_sum = summarize_block_io(body, summaries, axes, tensors);
                let cond_sum = summarize_block_io(cond_block, summaries, axes, tensors);
                let mut loop_out = uses.clone();
                for (_, _, _, next_expr) in carries {
                    collect_pure_expr_uses(next_expr, &mut loop_out, axes, tensors);
                }
                for d in &body_sum.defs {
                    loop_out.remove(d);
                }
                loop_out.extend(body_sum.uses.iter().copied());
                loop_out.extend(uses.iter().copied());
                collect_pure_expr_uses(cond, &mut loop_out, axes, tensors);
                for d in &cond_sum.defs {
                    loop_out.remove(d);
                }
                loop_out.extend(cond_sum.uses.iter().copied());
                for (v, _, _, _) in carries {
                    loop_out.remove(v);
                    defs.insert(*v);
                }
                for (_, _, init_expr, _) in carries {
                    collect_pure_expr_uses(init_expr, &mut loop_out, axes, tensors);
                }
                uses = loop_out;
                for d in &cond_sum.defs {
                    defs.insert(*d);
                }
            }
        }
    }

    let summary = BlockIoSummary { uses, defs };
    summaries.insert(block as *const Block, summary.clone());
    summary
}

fn analyze_block_liveness(
    block: &Block,
    live_out: &HashSet<ValId>,
    summaries: &HashMap<*const Block, BlockIoSummary>,
    val_regs: &HashMap<ValId, u32>,
    carry_vals: &HashSet<ValId>,
    axes: &mut HashSet<AxisId>,
    tensors: &mut HashSet<TensorId>,
) -> (HashSet<ValId>, u32) {
    let mut live = live_out.clone();
    let mut peak = live_temp_vgprs(&live, val_regs, carry_vals);

    for (_, stmt) in block.stmts.iter().rev() {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                live.remove(dst);
                collect_pure_expr_uses(expr, &mut live, axes, tensors);
            }
            Stmt::DivRem { dst, lhs, rhs, .. } => {
                live.remove(dst);
                collect_pure_expr_uses(lhs, &mut live, axes, tensors);
                collect_pure_expr_uses(rhs, &mut live, axes, tensors);
            }
            Stmt::Load { dst, indices, .. } => {
                live.remove(dst);
                for idx in indices {
                    collect_pure_expr_uses(idx, &mut live, axes, tensors);
                }
            }
            Stmt::Store { indices, value, .. } => {
                for idx in indices {
                    collect_pure_expr_uses(idx, &mut live, axes, tensors);
                }
                collect_pure_expr_uses(value, &mut live, axes, tensors);
            }
            Stmt::Repack {
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                for e in src_batch_indices {
                    collect_pure_expr_uses(e, &mut live, axes, tensors);
                }
                if let Some(e) = src_byte_offset {
                    collect_pure_expr_uses(e, &mut live, axes, tensors);
                }
                for e in dst_batch_indices {
                    collect_pure_expr_uses(e, &mut live, axes, tensors);
                }
                if let Some(e) = row_unit {
                    collect_pure_expr_uses(e, &mut live, axes, tensors);
                }
                collect_pure_expr_uses(k_unit, &mut live, axes, tensors);
            }
            Stmt::Atomic {
                dst_val,
                indices,
                args,
                ..
            } => {
                live.remove(dst_val);
                for idx in indices {
                    collect_pure_expr_uses(idx, &mut live, axes, tensors);
                }
                for a in args {
                    collect_pure_expr_uses(a, &mut live, axes, tensors);
                }
            }
            Stmt::Check { cond, .. } => {
                collect_pure_expr_uses(cond, &mut live, axes, tensors);
            }
            Stmt::Return { value } => {
                collect_region_value_uses(value, &mut live, axes, tensors);
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                for (param, _, _) in joins {
                    if let RegionParam::Scalar(v, _) = param {
                        live.remove(v);
                    }
                }
                let mut then_out = live.clone();
                let mut else_out = live.clone();
                for (_, then_yield, else_yield) in joins {
                    collect_region_value_uses(then_yield, &mut then_out, axes, tensors);
                    collect_region_value_uses(else_yield, &mut else_out, axes, tensors);
                }
                let (then_in, then_peak) = analyze_block_liveness(
                    then_block, &then_out, summaries, val_regs, carry_vals, axes, tensors,
                );
                let (else_in, else_peak) = analyze_block_liveness(
                    else_block, &else_out, summaries, val_regs, carry_vals, axes, tensors,
                );
                peak = peak.max(then_peak).max(else_peak);
                live = then_in;
                live.extend(else_in);
                collect_pure_expr_uses(cond, &mut live, axes, tensors);
            }
            Stmt::For { carries, body, .. } => {
                let mut backedge_out = live.clone();
                for (_, _, _, next_expr) in carries {
                    collect_pure_expr_uses(next_expr, &mut backedge_out, axes, tensors);
                }
                // Close the back-edge in O(1) using the precomputed bottom-up
                // loop-body `uses` summary so each nested `For` body is visited
                // once instead of twice (`mwwpbu #5`).
                if let Some(body_sum) = summaries.get(&(body as *const Block)) {
                    backedge_out.extend(body_sum.uses.iter().copied());
                }
                let (body_in, body_peak) = analyze_block_liveness(
                    body,
                    &backedge_out,
                    summaries,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                );
                peak = peak.max(body_peak);
                for (v, _, _, _) in carries {
                    live.remove(v);
                }
                for v in body_in {
                    if !carries.iter().any(|(cv, _, _, _)| *cv == v) {
                        live.insert(v);
                    }
                }
                for (_, _, init_expr, _) in carries {
                    collect_pure_expr_uses(init_expr, &mut live, axes, tensors);
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                let mut loop_out = live.clone();
                for (_, _, _, next_expr) in carries {
                    collect_pure_expr_uses(next_expr, &mut loop_out, axes, tensors);
                }
                let body_sum = &summaries[&(body as *const Block)];
                let cond_sum = &summaries[&(cond_block as *const Block)];
                let mut cond_in1 = loop_out.clone();
                for d in &body_sum.defs {
                    cond_in1.remove(d);
                }
                cond_in1.extend(body_sum.uses.iter().copied());
                cond_in1.extend(live.iter().copied());
                collect_pure_expr_uses(cond, &mut cond_in1, axes, tensors);
                for d in &cond_sum.defs {
                    cond_in1.remove(d);
                }
                cond_in1.extend(cond_sum.uses.iter().copied());
                let mut backedge_out = loop_out;
                backedge_out.extend(cond_in1);
                let (body_in2, body_peak2) = analyze_block_liveness(
                    body,
                    &backedge_out,
                    summaries,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                );
                let mut cond_out2 = body_in2;
                cond_out2.extend(live.iter().copied());
                collect_pure_expr_uses(cond, &mut cond_out2, axes, tensors);
                let (cond_in2, cond_peak2) = analyze_block_liveness(
                    cond_block,
                    &cond_out2,
                    summaries,
                    val_regs,
                    carry_vals,
                    axes,
                    tensors,
                );
                peak = peak.max(body_peak2).max(cond_peak2);
                for (v, _, _, _) in carries {
                    live.remove(v);
                }
                for v in cond_in2 {
                    if !carries.iter().any(|(cv, _, _, _)| *cv == v) {
                        live.insert(v);
                    }
                }
                for (_, _, init_expr, _) in carries {
                    collect_pure_expr_uses(init_expr, &mut live, axes, tensors);
                }
            }
        }
        peak = peak.max(live_temp_vgprs(&live, val_regs, carry_vals));
    }

    (live, peak)
}

/// Static IR live-range register breakdown for a `LoopIR::Block`.
pub fn estimate_block_register_breakdown(block: &Block) -> RegisterBreakdown {
    let mut val_regs: HashMap<ValId, u32> = HashMap::new();
    let mut carry_vals: HashSet<ValId> = HashSet::new();
    let mut axes: HashSet<AxisId> = HashSet::new();
    let mut tensors: HashSet<TensorId> = HashSet::new();
    let mut max_carry_regs = 0u32;
    collect_block_metadata(
        block,
        &mut val_regs,
        &mut carry_vals,
        &mut axes,
        &mut tensors,
        0,
        &mut max_carry_regs,
    );
    let mut summaries: HashMap<*const Block, BlockIoSummary> = HashMap::new();
    let _ = summarize_block_io(block, &mut summaries, &mut axes, &mut tensors);
    let empty_out = HashSet::new();
    let (_, peak_temp) = analyze_block_liveness(
        block,
        &empty_out,
        &summaries,
        &val_regs,
        &carry_vals,
        &mut axes,
        &mut tensors,
    );
    // 64-bit base pointer descriptor (2 VGPRs) per distinct tensor + 1 VGPR per
    // distinct axis coordinate, with a 4-VGPR floor for thread/CTA IDs.
    let shared_addr_regs = (tensors.len() as u32)
        .saturating_mul(2)
        .saturating_add(axes.len() as u32)
        .max(4);
    RegisterBreakdown {
        shared_addr_regs,
        persistent_acc_regs: max_carry_regs,
        temp_scratch_regs: peak_temp,
    }
}

/// Static IR & fragment-geometry register breakdown for a single [`ScheduledNode`].
pub fn estimate_node_register_breakdown(
    node: &ScheduledNode,
    block_threads: u32,
    subgroup_size: u32,
) -> RegisterBreakdown {
    let sg = subgroup_size.max(1);
    let threads = block_threads.max(1);
    match &node.kind {
        ScheduledNodeKind::ControlOrScalar { block } => estimate_block_register_breakdown(block),
        ScheduledNodeKind::ExactOrderedParallelOut {
            stmts,
            parallel_output_axes,
        } => {
            // `ExactOrderedParallelOut` carries only `StmtId`s (not the `Block`);
            // statements execute sequentially per output element with one ordered
            // reduction accumulator and bounded live temporaries.
            let shared_addr_regs = (parallel_output_axes.len() as u32)
                .saturating_mul(2)
                .saturating_add(4);
            let persistent_acc_regs = 1;
            let temp_scratch_regs = (stmts.len() as u32).clamp(1, 32);
            RegisterBreakdown {
                shared_addr_regs,
                persistent_acc_regs,
                temp_scratch_regs,
            }
        }
        ScheduledNodeKind::Contract {
            recipes,
            tile_m,
            tile_n,
            ..
        } => {
            // 2 VGPRs per 64-bit operand base pointer + 2 for output pointer + 2 for CTA/K coords.
            let shared_addr_regs = (recipes.len() as u32)
                .saturating_mul(2)
                .saturating_add(4);
            let persistent_acc_regs = if let Some((_, mma_recipe)) =
                recipes.iter().find(|(_, r)| r.mma().is_some())
            {
                let mma = mma_recipe.mma().expect("checked is_some");
                let warps = (threads / sg).max(1);
                let m_slices = tile_m.div_ceil(mma.m.max(1));
                let n_slices = tile_n.div_ceil(mma.n.max(1));
                let warps_n = warps.min(n_slices.max(1));
                let warps_m = (warps / warps_n.max(1)).max(1);
                let m_passes = m_slices.div_ceil(warps_m);
                let n_passes = n_slices.div_ceil(warps_n);
                let regs_per_frag = mma.m.saturating_mul(mma.n).div_ceil(sg);
                m_passes
                    .saturating_mul(n_passes)
                    .saturating_mul(regs_per_frag)
            } else {
                tile_m.saturating_mul(*tile_n).div_ceil(threads)
            };

            let mut temp_scratch_regs = 0u32;
            for (idx, (_, recipe)) in recipes.iter().enumerate() {
                let fmt = recipe.format();
                if let Some(mma) = recipe.mma() {
                    let (rows, elem) = if idx == 0 {
                        (mma.m, mma.a)
                    } else {
                        (mma.n, mma.b)
                    };
                    let frag_bits = rows
                        .saturating_mul(mma.k)
                        .saturating_mul(mma_elem_bits(elem));
                    let frag_regs = frag_bits.div_ceil(32u32.saturating_mul(sg)).max(1);
                    temp_scratch_regs = temp_scratch_regs.saturating_add(frag_regs);
                    if recipe.placement() == DecodePlacement::InRegister
                        && !matches!(fmt.kind(), RepresentationKind::Dense(_))
                    {
                        let code_regs = fmt
                            .bytes_per_block()
                            .div_ceil(4u32.saturating_mul(sg))
                            .max(1);
                        let scale_regs = 1u32;
                        temp_scratch_regs =
                            temp_scratch_regs.saturating_add(code_regs + scale_regs);
                    }
                } else {
                    // Non-MMA streaming K-loop holds ONE sub-block/vector fragment
                    // per inner step (reusing those registers across all K steps),
                    // never the entire `tile_k` simultaneously.
                    let block_bytes = fmt.bytes_per_block().max(1);
                    let row_group = match fmt.kind() {
                        RepresentationKind::PackedRows(rl) => rl.group_multiple.max(1),
                        _ => 1,
                    };
                    let per_row_bytes = block_bytes.div_ceil(row_group);
                    let frag_regs = if matches!(fmt.kind(), RepresentationKind::Dense(_)) {
                        per_row_bytes.div_ceil(4).clamp(1, 4)
                    } else {
                        per_row_bytes.div_ceil(4u32.saturating_mul(sg)).clamp(1, 4)
                    };
                    let scale_regs = u32::from(!matches!(fmt.kind(), RepresentationKind::Dense(_)));
                    temp_scratch_regs = temp_scratch_regs.saturating_add(frag_regs + scale_regs);
                }
            }
            RegisterBreakdown {
                shared_addr_regs,
                persistent_acc_regs,
                temp_scratch_regs,
            }
        }
        ScheduledNodeKind::PartitionedReduce { merge, .. } => {
            let has_shared = matches!(merge.partial_residency, ValueResidency::Shared { .. });
            let shared_addr_regs = 4 + if has_shared { 2 } else { 0 };
            let state_vals = (merge.partial_state_vals.len() as u32).max(1);
            RegisterBreakdown {
                shared_addr_regs,
                persistent_acc_regs: state_vals,
                temp_scratch_regs: state_vals,
            }
        }
        ScheduledNodeKind::ChunkedWy { chunk_size, .. } => {
            let chunk_slice = (*chunk_size).max(1).div_ceil(sg).max(1);
            RegisterBreakdown {
                shared_addr_regs: 6,
                persistent_acc_regs: chunk_slice,
                temp_scratch_regs: chunk_slice.saturating_mul(2),
            }
        }
        ScheduledNodeKind::PreQuantizeActI8 { .. } => RegisterBreakdown {
            shared_addr_regs: 6,
            persistent_acc_regs: 1,
            temp_scratch_regs: 2,
        },
    }
}

/// Static IR & fragment-geometry register breakdown for a whole [`ScheduledGraph`].
pub fn estimate_graph_register_breakdown(
    graph: &ScheduledGraph,
    block_threads: u32,
    subgroup_size: u32,
) -> RegisterBreakdown {
    let mut combined = RegisterBreakdown::default();
    for node in &graph.nodes {
        let nb = estimate_node_register_breakdown(node, block_threads, subgroup_size);
        combined.shared_addr_regs = combined.shared_addr_regs.max(nb.shared_addr_regs);
        combined.persistent_acc_regs = combined.persistent_acc_regs.max(nb.persistent_acc_regs);
        combined.temp_scratch_regs = combined.temp_scratch_regs.max(nb.temp_scratch_regs);
    }
    if combined.shared_addr_regs == 0 {
        combined.shared_addr_regs = 4;
    }
    combined
}

/// Analytically estimate SMEM and VGPR usage for a `ScheduledGraph` and check
/// every limit in `TargetContext`:
/// - `max_threads_per_cta`
/// - `max_ctas_per_sm` and `min_ctas_per_sm`
/// - `supported_subgroup_sizes`
/// - `max_smem_bytes_per_cta` and `max_smem_bytes_per_sm`
/// - `reg_alloc_granularity`-aligned VGPRs vs `max_regs_per_thread` and `max_regs_per_sm`.
pub fn estimate_kernel_resources(
    graph: &ScheduledGraph,
    block: [u32; 3],
    min_ctas_per_sm: u32,
    required_subgroup_size: Option<u32>,
    target: &TargetContext,
) -> Result<ResourceBudget, String> {
    let block_threads = block[0].saturating_mul(block[1]).saturating_mul(block[2]);
    if block_threads == 0 {
        return Err("block_threads must be non-zero".to_string());
    }

    let mut smem_bytes: u32 = 0;
    let mut has_cta_coop_reduce = false;
    let subgroup_size = required_subgroup_size.unwrap_or(target.supported_subgroup_sizes[0]);
    let regs_per_thread =
        estimate_graph_register_breakdown(graph, block_threads, subgroup_size).total();

    for node in &graph.nodes {
        match &node.kind {
            ScheduledNodeKind::ControlOrScalar { .. }
            | ScheduledNodeKind::ExactOrderedParallelOut { .. }
            | ScheduledNodeKind::PreQuantizeActI8 { .. } => {}
            ScheduledNodeKind::Contract {
                recipes,
                tile_m,
                tile_n,
                tile_k,
                stages,
                use_cp_async,
                ..
            } => {
                let stage_count = (*stages).max(1) as u32;
                let mut tile_smem: u32 = 0;
                for (idx, (_, recipe)) in recipes.iter().enumerate() {
                    let fmt = recipe.format();
                    let elems_per_block = fmt.elems_per_block().max(1);
                    let bytes_per_block = fmt.bytes_per_block();
                    let tile_elems = if idx == 0 {
                        tile_m.saturating_mul(*tile_k)
                    } else {
                        tile_n.saturating_mul(*tile_k)
                    };
                    let operand_bytes = tile_elems
                        .div_ceil(elems_per_block)
                        .saturating_mul(bytes_per_block);
                    let inreg_mma_operand = recipe.mma().is_some()
                        && recipe.placement() == DecodePlacement::InRegister;
                    if (!inreg_mma_operand && *use_cp_async)
                        || matches!(
                            recipe.placement(),
                            DecodePlacement::SharedTile | DecodePlacement::ProducerWarp
                        )
                    {
                        tile_smem = tile_smem.saturating_add(operand_bytes);
                    }
                }
                smem_bytes = smem_bytes.saturating_add(tile_smem.saturating_mul(stage_count));
                let has_mma16_warp_tile = recipes.iter().any(|(_, r)| {
                    r.mma().is_none()
                        && matches!(
                            r.format().kind(),
                            RepresentationKind::PackedRows(rl)
                                if rl.layout == Layout::Mma16 && !rl.fp4_mma
                        )
                });
                if has_mma16_warp_tile {
                    // Base single-row (`tile_m = 1`) warp-tile cross-warp combine SMEM
                    // (`warps_per_cta * 64` bytes); `launch.rs` adds the exact
                    // `(mrw.tile_m - 1) * warps_per_cta * 64` increment once
                    // `MultiRowWarpMapping::tile_m` is solved.
                    smem_bytes = smem_bytes.saturating_add(mma16_warp_tile_reduce_smem_bytes(
                        1,
                        block_threads,
                        subgroup_size,
                    ));
                }
            }
            ScheduledNodeKind::PartitionedReduce { merge, .. } => {
                if let ValueResidency::Shared { smem_offset, layout } = &merge.partial_residency {
                    let layout_bytes = 1u32
                        .checked_shl(layout.out_bits() as u32)
                        .unwrap_or(u32::MAX)
                        .saturating_mul(4);
                    smem_bytes = smem_bytes.max(smem_offset.saturating_add(layout_bytes));
                }
                has_cta_coop_reduce = true;
            }
            ScheduledNodeKind::ChunkedWy {
                chunk_size,
                factorization,
                ..
            } => {
                smem_bytes = smem_bytes
                    .saturating_add(wy_smem_bytes(factorization, *chunk_size, block_threads));
            }
        }

        // Account for any explicit Shared output edge residency.
        for edge in &node.outputs {
            if let ValueResidency::Shared { smem_offset, layout } = &edge.residency {
                let layout_bytes = 1u32
                    .checked_shl(layout.out_bits() as u32)
                    .unwrap_or(u32::MAX)
                    .saturating_mul(4);
                smem_bytes = smem_bytes.max(smem_offset.saturating_add(layout_bytes));
            }
        }
    }

    if has_cta_coop_reduce {
        smem_bytes =
            smem_bytes.saturating_add(cta_coop_reduce_smem_bytes(block_threads, subgroup_size));
    }

    // Align VGPRs up to target allocation granularity before budgeting.
    let aligned_regs = if target.reg_alloc_granularity > 1 {
        regs_per_thread.div_ceil(target.reg_alloc_granularity) * target.reg_alloc_granularity
    } else {
        regs_per_thread
    };

    let budget = ResourceBudget {
        regs_per_thread: aligned_regs,
        smem_bytes,
        min_ctas_per_sm,
        required_subgroup_size,
    };
    check_resource_budget(budget, block_threads, target)?;
    Ok(budget)
}

// ---- 2. Per-Tensor Physical Byte Traffic ----

#[derive(Clone, Copy, Debug, Default)]
struct AccessFlags {
    read: bool,
    write: bool,
}

fn scan_block_accesses(block: &Block, flags: &mut HashMap<TensorId, AccessFlags>) {
    for (_id, stmt) in &block.stmts {
        match stmt {
            Stmt::Load { tensor, .. } => {
                flags.entry(*tensor).or_default().read = true;
            }
            Stmt::Store { tensor, .. } => {
                flags.entry(*tensor).or_default().write = true;
            }
            Stmt::Repack { src, dst, .. } => {
                flags.entry(*src).or_default().read = true;
                flags.entry(*dst).or_default().write = true;
            }
            Stmt::Atomic { tensor, op, .. } => {
                let entry = flags.entry(*tensor).or_default();
                match op {
                    AtomicOp::LoadAcquireU64 => entry.read = true,
                    AtomicOp::StoreReleaseU64 => entry.write = true,
                    // Atomic RMW and AwaitSlot (reads req/ans/pulse, may write expired)
                    // count BOTH read and write traffic!
                    AtomicOp::AwaitSlot | AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                        entry.read = true;
                        entry.write = true;
                    }
                }
            }
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                scan_block_accesses(then_block, flags);
                scan_block_accesses(else_block, flags);
            }
            Stmt::For { body, .. } => {
                scan_block_accesses(body, flags);
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                scan_block_accesses(cond_block, flags);
                scan_block_accesses(body, flags);
            }
            Stmt::Let { .. } | Stmt::DivRem { .. } | Stmt::Check { .. } | Stmt::Return { .. } => {}
        }
    }
}

fn resolve_block_geometry(
    decl: &TensorDecl,
    overrides: &HashMap<TensorId, &OperandFormat>,
) -> (u64, u64) {
    if let Some(fmt) = overrides.get(&decl.id) {
        return (fmt.elems_per_block().max(1) as u64, fmt.bytes_per_block() as u64);
    }
    let info = seismic_lang::registry::representation_info(decl.view.repr);
    match &info.kind {
        RepresentationKind::Dense(dtype) => (1, dense_dtype_bytes(*dtype)),
        RepresentationKind::External(ext) => (ext.logical_group.max(1) as u64, ext.packet_size as u64),
        RepresentationKind::Packed(p) => (p.group.max(1) as u64, p.packet_size as u64),
        RepresentationKind::PackedRows(r) => (r.packet.group.max(1) as u64, r.packet.packet_size as u64),
    }
}

fn dense_dtype_bytes(dtype: DType) -> u64 {
    match dtype {
        DType::Bool => 1,
        DType::F16 | DType::BF16 => 2,
        DType::F32 | DType::I32 | DType::U32 => 4,
        DType::U64 => 8,
    }
}

fn resolve_tensor_extents(
    decl: &TensorDecl,
    bound_views: &[BoundTensorView],
) -> Result<Vec<u64>, String> {
    if let Some(view) = bound_views.iter().find(|v| v.tensor == decl.id) {
        return Ok(view.live_extents.clone());
    }
    let mut extents = Vec::with_capacity(decl.view.extents.len());
    for sym in &decl.view.extents {
        match sym {
            SymExpr::Const(v) if *v >= 0 => extents.push(*v as u64),
            _ => {
                return Err(format!(
                    "tensor {:?} has symbolic extent {sym:?} without a matching BoundTensorView",
                    decl.id
                ));
            }
        }
    }
    Ok(extents)
}

/// Physical byte size of a tensor with `extents` stored in blocks of
/// `(elems_per_block, bytes_per_block)` along its innermost axis.
pub fn tensor_physical_bytes(extents: &[u64], elems_per_block: u64, bytes_per_block: u64) -> u64 {
    if extents.is_empty() {
        return bytes_per_block;
    }
    if extents.contains(&0) {
        return 0;
    }
    let epb = elems_per_block.max(1);
    let last = *extents.last().unwrap();
    let outer: u64 = extents[..extents.len() - 1]
        .iter()
        .copied()
        .fold(1u64, |acc, d| acc.saturating_mul(d));
    let blocks_per_row = last.div_ceil(epb);
    outer
        .saturating_mul(blocks_per_row)
        .saturating_mul(bytes_per_block)
}

/// Compute exact per-tensor [`TensorTraffic`] from each tensor's actual
/// `PhysicalView` extents and format `bytes_per_block / elems_per_block`.
///
/// - Atomic RMW (`Add`, `Max`, `Min`) counts BOTH read and write bytes.
/// - Never splits total traffic equally across tensors.
pub fn compute_tensor_traffic(
    program: &LoopProgram,
    bound_views: &[BoundTensorView],
    format_overrides: &[(TensorId, OperandFormat)],
) -> Result<Vec<TensorTraffic>, String> {
    let mut flags: HashMap<TensorId, AccessFlags> = HashMap::new();
    scan_block_accesses(&program.body, &mut flags);

    let overrides: HashMap<TensorId, &OperandFormat> = format_overrides
        .iter()
        .map(|(id, fmt)| (*id, fmt))
        .collect();

    let mut out = Vec::with_capacity(program.tensors.len());
    for decl in &program.tensors {
        let extents = resolve_tensor_extents(decl, bound_views)?;
        let (epb, bpb) = resolve_block_geometry(decl, &overrides);
        let bytes = tensor_physical_bytes(&extents, epb, bpb);

        let access = flags.get(&decl.id).copied().unwrap_or_else(|| match decl.role {
            TensorRole::Input => AccessFlags {
                read: true,
                write: false,
            },
            TensorRole::Output => AccessFlags {
                read: false,
                write: true,
            },
            TensorRole::InOut | TensorRole::Scratch => AccessFlags {
                read: true,
                write: true,
            },
        });

        out.push(TensorTraffic {
            tensor: decl.id,
            read_bytes: if access.read { bytes } else { 0 },
            write_bytes: if access.write { bytes } else { 0 },
        });
    }
    Ok(out)
}

// ---- 3. Whole-Step Protocol Placement (InDispatch vs SplitAtPublication) ----

/// Placement chosen by the whole-step `StepGraph` planner for a [`ProtocolNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProtocolPlacement {
    /// Device polls the host completion stamp in-dispatch (CUDA / Metal).
    InDispatch,
    /// Mandatory split at publication (`publish -> HostWait -> Kernel_consume`
    /// with a `StepEdgeKind::SplitAtPublication` edge) for targets where
    /// `supports_in_dispatch_host_poll == false` (Vulkan).
    SplitAtPublication,
}

/// Source of the host request publication in a protocol step.
#[derive(Clone, Debug)]
pub enum ProtocolPublisher {
    /// A GPU/CPU kernel publishes the request to host-visible memory.
    Kernel {
        graph: ScheduledGraph,
        grid: DispatchGrid,
        block: [u32; 3],
        min_ctas_per_sm: u32,
        required_subgroup_size: Option<u32>,
    },
    /// Host-side publisher (`StepNode::HostPublish`).
    Host(ProtocolNode),
}

/// Result of planning a whole-step protocol transition (`publish -> wait -> consume`).
#[derive(Clone, Debug)]
pub struct PlannedProtocolStep {
    pub placement: ProtocolPlacement,
    pub publish_node: StepNodeId,
    pub wait_node: StepNodeId,
    pub consume_node: StepNodeId,
    pub artifact: CompiledArtifact,
}

/// Plan a whole-step `StepGraph` for a host-device wait protocol (`routed`
/// streaming wait, etc.):
/// - When `target.supports_in_dispatch_host_poll == true`, places the protocol
///   as `ProtocolPlacement::InDispatch` (no `SplitAtPublication` barrier; uses
///   `PdlOverlap` between device kernels when both publish & consume are kernels).
/// - When `target.supports_in_dispatch_host_poll == false` (Vulkan),
///   automatically splits at publication (`publish --[SplitAtPublication]--> HostWait --[Data]--> Kernel_consume`).
#[allow(clippy::too_many_arguments)]
pub fn plan_protocol_step(
    program: &LoopProgram,
    target: TargetContext,
    publisher: ProtocolPublisher,
    wait_protocol: ProtocolNode,
    consume_graph: ScheduledGraph,
    consume_grid: DispatchGrid,
    consume_block: [u32; 3],
    consume_min_ctas_per_sm: u32,
    consume_subgroup_size: Option<u32>,
    optimality: PlanOptimality,
) -> Result<PlannedProtocolStep, String> {
    wait_protocol.slot_layout.validate()?;
    let placement = if target.supports_in_dispatch_host_poll {
        ProtocolPlacement::InDispatch
    } else {
        ProtocolPlacement::SplitAtPublication
    };

    let consume_budget = estimate_kernel_resources(
        &consume_graph,
        consume_block,
        consume_min_ctas_per_sm,
        consume_subgroup_size,
        &target,
    )?;

    let publish_is_kernel = matches!(publisher, ProtocolPublisher::Kernel { .. });
    let mut builder = PlanBuilder::new(program, target.clone());

    let publish_node = match publisher {
        ProtocolPublisher::Kernel {
            graph,
            grid,
            block,
            min_ctas_per_sm,
            required_subgroup_size,
        } => {
            let budget = estimate_kernel_resources(
                &graph,
                block,
                min_ctas_per_sm,
                required_subgroup_size,
                &target,
            )?;
            builder.push_kernel(graph, grid, block, budget)?
        }
        ProtocolPublisher::Host(proto) => builder.push_host_publish(proto),
    };

    let (wait_node, consume_node) = match placement {
        ProtocolPlacement::InDispatch => {
            // Consumer kernel polls the awaited slot in-dispatch — do NOT emit
            // a separate blocking `StepNode::HostWait` before it.
            let consume_node = builder.push_kernel_with_in_dispatch_wait(
                consume_graph,
                consume_grid,
                consume_block,
                consume_budget,
                wait_protocol,
            )?;
            builder.push_edge(publish_node, consume_node, StepEdgeKind::PublishToWait);
            if publish_is_kernel {
                builder.push_edge(publish_node, consume_node, StepEdgeKind::PdlOverlap);
            }
            (consume_node, consume_node)
        }
        ProtocolPlacement::SplitAtPublication => {
            let wait_node = builder.push_host_wait(wait_protocol);
            let consume_node =
                builder.push_kernel(consume_graph, consume_grid, consume_block, consume_budget)?;
            builder.push_edge(publish_node, wait_node, StepEdgeKind::SplitAtPublication);
            builder.push_edge(publish_node, wait_node, StepEdgeKind::PublishToWait);
            builder.push_edge(wait_node, consume_node, StepEdgeKind::Data);
            (wait_node, consume_node)
        }
    };

    let artifact = builder.finish(optimality)?;
    Ok(PlannedProtocolStep {
        placement,
        publish_node,
        wait_node,
        consume_node,
        artifact,
    })
}

// ---- 4. Bounded-Treewidth DP (O(N_ops * K^{w+1})) ----

/// One operation in the schedule-search DAG with `K` candidate schedules.
#[derive(Clone, Debug)]
pub struct DpOp {
    pub id: usize,
    /// Unary execution cost (e.g., nanoseconds) for each candidate `0..K`.
    pub candidate_costs: Vec<f64>,
}

/// Directed dataflow edge with pairwise boundary/materialization cost matrix
/// `transition_costs[c_from][c_to]`.
#[derive(Clone, Debug)]
pub struct DpEdge {
    pub from: usize,
    pub to: usize,
    pub transition_costs: Vec<Vec<f64>>,
}

/// Result of bounded-treewidth DP schedule search.
#[derive(Clone, Debug, PartialEq)]
pub struct DpPlanResult {
    pub assignments: Vec<usize>,
    pub total_cost: f64,
    pub optimality: PlanOptimality,
}

#[derive(Clone, Debug)]
struct Factor {
    /// Sorted op indices in this factor's scope.
    scope: Vec<usize>,
    /// Cardinality `K_v` of each op in `scope`.
    dims: Vec<usize>,
    /// Row-major cost table of length `dims.iter().product()`.
    table: Vec<f64>,
}

impl Factor {
    fn index(&self, assignment: &[usize]) -> usize {
        let mut idx = 0usize;
        for (&dim, &val) in self.dims.iter().zip(assignment.iter()) {
            idx = idx * dim + val;
        }
        idx
    }
}

/// Compute greedy min-degree elimination order and induced treewidth of an
/// undirected graph on `n` vertices.
fn min_degree_elimination(n: usize, active_edges: &[(usize, usize)]) -> (Vec<usize>, u32) {
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    for &(u, v) in active_edges {
        if u != v {
            adj[u].insert(v);
            adj[v].insert(u);
        }
    }
    let mut eliminated = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut max_width: u32 = 0;

    for _ in 0..n {
        let v = (0..n)
            .filter(|&i| !eliminated[i])
            .min_by_key(|&i| (adj[i].len(), i))
            .unwrap();
        eliminated[v] = true;
        order.push(v);

        let neighbors: Vec<usize> = adj[v].iter().copied().collect();
        max_width = max_width.max(neighbors.len() as u32);
        // Remove v and form a fill-in clique among its remaining neighbors.
        for &u in &neighbors {
            adj[u].remove(&v);
        }
        for i in 0..neighbors.len() {
            for j in (i + 1)..neighbors.len() {
                let a = neighbors[i];
                let b = neighbors[j];
                adj[a].insert(b);
                adj[b].insert(a);
            }
        }
        adj[v].clear();
    }
    (order, max_width)
}

/// Exact bounded-treewidth DP (`O(N_ops * K^{w+1})`) over a schedule DAG.
///
/// - When the interaction graph's induced treewidth `<= max_treewidth`, solves
///   globally optimally via bucket elimination and reports
///   `PlanOptimality::ExactWithinDomain { treewidth, states }`.
/// - When induced treewidth `> max_treewidth`, greedily cuts cross-cut edges
///   until induced width `<= max_treewidth`, solves the reduced graph, and
///   honestly reports `PlanOptimality::CrossCutUnresolved { cuts }` (while still
///   including ALL edges' true transition costs in `total_cost`).
pub fn solve_bounded_treewidth_dp(
    ops: &[DpOp],
    edges: &[DpEdge],
    max_treewidth: u32,
) -> Result<DpPlanResult, String> {
    let n = ops.len();
    if n == 0 {
        return Ok(DpPlanResult {
            assignments: Vec::new(),
            total_cost: 0.0,
            optimality: PlanOptimality::ExactWithinDomain {
                treewidth: 0,
                states: 0,
            },
        });
    }
    for (i, op) in ops.iter().enumerate() {
        if op.candidate_costs.is_empty() {
            return Err(format!("DpOp {i} has zero candidates"));
        }
    }
    for e in edges {
        if e.from >= n || e.to >= n {
            return Err(format!("DpEdge ({}, {}) out of range ({n} ops)", e.from, e.to));
        }
        let kf = ops[e.from].candidate_costs.len();
        let kt = ops[e.to].candidate_costs.len();
        if e.transition_costs.len() != kf
            || e.transition_costs.iter().any(|row| row.len() != kt)
        {
            return Err(format!(
                "DpEdge ({}, {}) transition_costs shape mismatch (expected {kf}x{kt})",
                e.from, e.to
            ));
        }
    }

    // Track active (un-cut) edge indices.
    let mut active_edge_indices: Vec<usize> = (0..edges.len()).collect();
    let mut cuts: usize = 0;

    let (order, treewidth) = loop {
        let pairs: Vec<(usize, usize)> = active_edge_indices
            .iter()
            .map(|&idx| (edges[idx].from, edges[idx].to))
            .collect();
        let (ord, width) = min_degree_elimination(n, &pairs);
        if width <= max_treewidth || active_edge_indices.is_empty() {
            break (ord, width);
        }
        // Cut the edge whose endpoints have the highest combined degree.
        let mut deg = vec![0usize; n];
        for &(u, v) in &pairs {
            deg[u] += 1;
            deg[v] += 1;
        }
        let cut_pos = active_edge_indices
            .iter()
            .enumerate()
            .max_by_key(|&(_, &idx)| deg[edges[idx].from] + deg[edges[idx].to])
            .map(|(pos, _)| pos)
            .unwrap();
        active_edge_indices.remove(cut_pos);
        cuts += 1;
    };

    // Build initial factors: unary factors for every op + binary factors for active edges.
    let mut factors: Vec<Factor> = Vec::with_capacity(n + active_edge_indices.len());
    for (i, op) in ops.iter().enumerate() {
        factors.push(Factor {
            scope: vec![i],
            dims: vec![op.candidate_costs.len()],
            table: op.candidate_costs.clone(),
        });
    }
    let active_set: HashSet<usize> = active_edge_indices.iter().copied().collect();
    for (idx, e) in edges.iter().enumerate() {
        if !active_set.contains(&idx) {
            continue;
        }
        if e.from == e.to {
            let k = ops[e.from].candidate_costs.len();
            let diag: Vec<f64> = (0..k).map(|c| e.transition_costs[c][c]).collect();
            factors.push(Factor {
                scope: vec![e.from],
                dims: vec![k],
                table: diag,
            });
            continue;
        }
        let (s0, s1, transpose) = if e.from < e.to {
            (e.from, e.to, false)
        } else {
            (e.to, e.from, true)
        };
        let d0 = ops[s0].candidate_costs.len();
        let d1 = ops[s1].candidate_costs.len();
        let mut table = vec![0.0f64; d0 * d1];
        for a in 0..d0 {
            for b in 0..d1 {
                table[a * d1 + b] = if transpose {
                    e.transition_costs[b][a]
                } else {
                    e.transition_costs[a][b]
                };
            }
        }
        factors.push(Factor {
            scope: vec![s0, s1],
            dims: vec![d0, d1],
            table,
        });
    }

    // Bucket elimination along `order`.
    // For each eliminated vertex `v`, store `(rem_scope, rem_dims, argmin_table)`.
    let mut backpointers: Vec<(usize, Vec<usize>, Vec<usize>, Vec<usize>)> =
        Vec::with_capacity(n);
    let mut total_states: usize = 0;

    for &v in &order {
        let mut bucket = Vec::new();
        let mut rest = Vec::new();
        for f in factors {
            if f.scope.contains(&v) {
                bucket.push(f);
            } else {
                rest.push(f);
            }
        }

        let mut union_set = BTreeSet::new();
        for f in &bucket {
            for &u in &f.scope {
                union_set.insert(u);
            }
        }
        let rem_scope: Vec<usize> = union_set.into_iter().filter(|&u| u != v).collect();
        let rem_dims: Vec<usize> = rem_scope
            .iter()
            .map(|&u| ops[u].candidate_costs.len())
            .collect();
        let kv = ops[v].candidate_costs.len();
        let rem_states: usize = rem_dims.iter().copied().product::<usize>().max(1);
        total_states = total_states.saturating_add(rem_states.saturating_mul(kv));

        let mut new_table = vec![f64::INFINITY; rem_states];
        let mut argmin = vec![0usize; rem_states];

        // Precompute mapping from each bucket factor's scope into `rem_scope` or `v`.
        let factor_maps: Vec<Vec<Option<usize>>> = bucket
            .iter()
            .map(|f| {
                f.scope
                    .iter()
                    .map(|&u| {
                        if u == v {
                            None
                        } else {
                            Some(rem_scope.iter().position(|&r| r == u).unwrap())
                        }
                    })
                    .collect()
            })
            .collect();

        let mut rem_assign = vec![0usize; rem_scope.len()];
        let mut sub_assign = Vec::new();

        for rem_idx in 0..rem_states {
            // Decode `rem_idx` into `rem_assign`.
            let mut tmp = rem_idx;
            for pos in (0..rem_scope.len()).rev() {
                let d = rem_dims[pos];
                rem_assign[pos] = tmp % d;
                tmp /= d;
            }

            let mut best_cost = f64::INFINITY;
            let mut best_c = 0usize;
            for cv in 0..kv {
                let mut cost = 0.0f64;
                for (f, fmap) in bucket.iter().zip(factor_maps.iter()) {
                    sub_assign.clear();
                    for slot in fmap {
                        match slot {
                            None => sub_assign.push(cv),
                            Some(pos) => sub_assign.push(rem_assign[*pos]),
                        }
                    }
                    cost += f.table[f.index(&sub_assign)];
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_c = cv;
                }
            }
            new_table[rem_idx] = best_cost;
            argmin[rem_idx] = best_c;
        }

        if !rem_scope.is_empty() {
            rest.push(Factor {
                scope: rem_scope.clone(),
                dims: rem_dims.clone(),
                table: new_table,
            });
        }
        backpointers.push((v, rem_scope, rem_dims, argmin));
        factors = rest;
    }

    // Backtrack in reverse elimination order.
    let mut assignments = vec![0usize; n];
    for (v, rem_scope, rem_dims, argmin) in backpointers.into_iter().rev() {
        let mut idx = 0usize;
        for (&u, &dim) in rem_scope.iter().zip(rem_dims.iter()) {
            idx = idx * dim + assignments[u];
        }
        assignments[v] = argmin[idx];
    }

    // Compute exact total objective cost over ALL ops and ALL edges (including any cut edges).
    let mut total_cost = 0.0f64;
    for (i, op) in ops.iter().enumerate() {
        total_cost += op.candidate_costs[assignments[i]];
    }
    for e in edges {
        total_cost += e.transition_costs[assignments[e.from]][assignments[e.to]];
    }

    let optimality = if cuts == 0 {
        PlanOptimality::ExactWithinDomain {
            treewidth,
            states: total_states,
        }
    } else {
        PlanOptimality::CrossCutUnresolved { cuts }
    };

    Ok(DpPlanResult {
        assignments,
        total_cost,
        optimality,
    })
}

// ---- 5. Physics-and-Format-Driven Contraction Planning ----

/// Exact physical weight bytes per element (`bytes_per_block / elems_per_block`)
/// derived directly from [`OperandFormat`].
pub fn format_weight_bytes_per_elem(format: &OperandFormat) -> f64 {
    if format.elems_per_block() == 0 {
        return 0.0;
    }
    f64::from(format.bytes_per_block()) / f64::from(format.elems_per_block())
}

/// True iff `spec` is a legal hardware [`MmaSpec`] tuple for `format`
/// (requiring wide `F32`/`S32` accumulators and never matching dense
/// F16/BF16/F32 or non-NVFP4 quantized formats to block-scaled NVFP4 MMA).
pub fn format_matches_mma(format: &OperandFormat, spec: MmaSpec) -> bool {
    // Every contraction accumulates in wide precision: `S32` for integer `S8`
    // MMAs and `F32` for all floating-point / microfloat MMAs. Reject narrow
    // accumulators (e.g. `acc: F16`/`BF16` advertised by Mesa RADV GFX11)
    // unconditionally before matching operand formats.
    let acc_ok = match (spec.a, spec.b) {
        (MmaElem::S8, MmaElem::S8) => spec.acc == MmaElem::S32,
        (
            MmaElem::F16
            | MmaElem::BF16
            | MmaElem::TF32
            | MmaElem::F32
            | MmaElem::NvFp4
            | MmaElem::MxFp4
            | MmaElem::MxFp8,
            MmaElem::F16
            | MmaElem::BF16
            | MmaElem::TF32
            | MmaElem::F32
            | MmaElem::NvFp4
            | MmaElem::MxFp4
            | MmaElem::MxFp8,
        ) => spec.acc == MmaElem::F32,
        _ => false,
    };
    if !acc_ok {
        return false;
    }

    match format.kind() {
        RepresentationKind::Dense(DType::F16) => {
            !spec.block_scaled && matches!(spec.a, MmaElem::F16) && matches!(spec.b, MmaElem::F16)
        }
        RepresentationKind::Dense(DType::BF16) => {
            !spec.block_scaled
                && matches!(spec.a, MmaElem::BF16)
                && matches!(spec.b, MmaElem::BF16)
        }
        RepresentationKind::Dense(DType::F32) => {
            !spec.block_scaled
                && matches!(spec.a, MmaElem::F32 | MmaElem::TF32)
                && matches!(spec.b, MmaElem::F32 | MmaElem::TF32)
        }
        RepresentationKind::Dense(_) => false,
        RepresentationKind::PackedRows(r) if r.fp4_mma => {
            spec.block_scaled
                && matches!(spec.a, MmaElem::NvFp4)
                && matches!(spec.b, MmaElem::NvFp4)
        }
        RepresentationKind::Packed(_)
        | RepresentationKind::PackedRows(_)
        | RepresentationKind::External(_) => {
            let exact_i8_group = format
                .planes()
                .filter(|p| p.exact_signed_i8_multiplier().is_some())
                .map(|p| u32::from(p.group_elems));
            let s8_group_compatible = spec.a == MmaElem::S8
                && spec.b == MmaElem::S8
                && !spec.block_scaled
                && spec.k >= 16
                && exact_i8_group.is_some_and(|g| {
                    g > 0 && (g.is_multiple_of(spec.k) || spec.k.is_multiple_of(g))
                });
            let is_nvfp4 = format.planes().is_some_and(|p| {
                matches!(p.code_semantics, CodeSemantics::FloatE2M1)
                    && matches!(p.scale_layout, ScaleLayout::DirectUe4m3 { .. })
            });
            if is_nvfp4 {
                if spec.block_scaled {
                    matches!(spec.a, MmaElem::NvFp4) && matches!(spec.b, MmaElem::NvFp4)
                } else {
                    // Non-FP4 matrix units:
                    // - Native INT8 MMA via exact `E2M1 × 2 -> i8` (`QuantizedInt8GroupFold`)
                    // - Native BF16 / F16 MMA via `DequantToSmem` (e.g. Metal 4.0 NAX, Vulkan coopmat)
                    s8_group_compatible
                        || (matches!(spec.a, MmaElem::BF16) && matches!(spec.b, MmaElem::BF16))
                        || (matches!(spec.a, MmaElem::F16)
                            && matches!(spec.b, MmaElem::F16)
                            && format.decoded_range_fits_f16())
                }
            } else {
                let is_mma16 = matches!(
                    format.kind(),
                    RepresentationKind::PackedRows(r) if r.layout == Layout::Mma16
                );
                let is_vulkan_coopmat_f16 = !is_mma16
                    && spec.m == 16
                    && spec.n == 16
                    && spec.k == 16
                    && spec.a == MmaElem::F16
                    && spec.b == MmaElem::F16;
                s8_group_compatible
                    || (!spec.block_scaled
                        && matches!(spec.a, MmaElem::F16 | MmaElem::BF16)
                        && matches!(spec.b, MmaElem::F16 | MmaElem::BF16)
                        && (spec.b != MmaElem::F16
                            || format.decoded_range_fits_f16()
                            || is_vulkan_coopmat_f16))
            }
        }
    }
}

/// Preferred subgroup / wave width derived strictly from [`TargetContext::supported_subgroup_sizes`].
/// Returns `None` when the target has no subgroup execution (`[0, 0]`).
pub const fn preferred_subgroup_size(target: &TargetContext) -> Option<u32> {
    match target.supported_subgroup_sizes {
        [0, 0] => None,
        [0, x] | [x, 0] => Some(x),
        [a, b] => Some(if a <= b { a } else { b }),
    }
}

/// True iff the target advertises hardware matrix-unit capability via
/// [`TargetContext::supported_mmas`] or [`BackendTarget`] feature flags.
pub fn target_has_matrix_unit(target: &TargetContext, backend: BackendTarget) -> bool {
    if !target.supported_mmas.is_empty() {
        return true;
    }
    match backend {
        BackendTarget::Cuda {
            sm_arch,
            has_nvfp4_mma,
            ..
        } => sm_arch >= 70 || has_nvfp4_mma,
        BackendTarget::Metal {
            has_simdgroup_matrix,
            has_nax_int8,
            ..
        } => has_simdgroup_matrix || has_nax_int8,
        BackendTarget::Vulkan {
            has_coop_mat,
            has_int8_coop_mat,
            ..
        } => has_coop_mat || has_int8_coop_mat,
        BackendTarget::Cpu { has_sme2, .. } => has_sme2,
    }
}

/// Roofline physics parameters used to derive contraction `M`-crossover analytically
/// from the compute-to-bandwidth ridge point
/// (`AI_ridge = simt_peak_tflops * 1000 / peak_bandwidth_gb_s`) and exact operand
/// weight width (`weight_bytes_per_elem = bytes_per_block / elems_per_block`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContractionRoofline {
    /// Sustained SIMT vector FMA/dot throughput in TFLOP/s (ceiling of the register-only
    /// streaming path before switching to hardware matrix units).
    pub simt_peak_tflops: f64,
    /// Sustained device memory bandwidth in GB/s.
    pub peak_bandwidth_gb_s: f64,
    /// Exact average weight bytes per element from [`OperandFormat`].
    pub weight_bytes_per_elem: f64,
}

impl ContractionRoofline {
    /// Construct a roofline directly from [`TargetPhysics`] and [`OperandFormat`].
    pub fn from_physics(physics: &TargetPhysics, format: &OperandFormat) -> Self {
        Self {
            simt_peak_tflops: physics.vec_fp32_tflops,
            peak_bandwidth_gb_s: physics.stream_bw_gb_s,
            weight_bytes_per_elem: format_weight_bytes_per_elem(format),
        }
    }

    /// Arithmetic intensity ridge point in FLOPs/byte (`simt_peak_tflops * 1000 / peak_bandwidth_gb_s`).
    pub fn ridge_point_flops_per_byte(self) -> f64 {
        if self.peak_bandwidth_gb_s <= 0.0
            || !self.peak_bandwidth_gb_s.is_finite()
            || self.simt_peak_tflops <= 0.0
            || !self.simt_peak_tflops.is_finite()
        {
            return 0.0;
        }
        (self.simt_peak_tflops * 1000.0) / self.peak_bandwidth_gb_s
    }

    /// Derive the batch-row crossover `M_cross` from weight arithmetic intensity
    /// `AI(M) = 2 * M / weight_bytes_per_elem`:
    /// `M_cross = ceil(AI_ridge * weight_bytes_per_elem / 2)`.
    pub fn m_crossover(self) -> u32 {
        let ridge = self.ridge_point_flops_per_byte();
        if ridge <= 0.0
            || self.weight_bytes_per_elem <= 0.0
            || !self.weight_bytes_per_elem.is_finite()
        {
            return 1;
        }
        ((ridge * self.weight_bytes_per_elem) * 0.5).ceil().max(1.0) as u32
    }
}

/// Vendor-neutral contraction execution strategy derived from roofline physics
/// and [`TargetContext`] hardware capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractionStrategy {
    /// Bandwidth-bound (`M <= M_cross`) or target without a hardware matrix unit:
    /// register-only multi-row streaming vector contraction (zero SMEM staging).
    StreamingVector {
        /// Stream activation vector `x` directly without SMEM staging.
        streaming_x: bool,
        /// Row tile processed per CTA pass (`min(M, M_cross)`).
        row_tile: u32,
    },
    /// Compute-bound (`M > M_cross`) with a format-compatible hardware matrix unit
    /// advertised by [`TargetContext::supported_mmas`].
    MatrixUnit {
        mma: MmaSpec,
        tile_m: u32,
        tile_n: u32,
        tile_k: u32,
        /// True when CTA shared memory is available to double-buffer input tiles.
        stage_in_smem: bool,
    },
}

/// Exact per-thread register count for an MMA contraction CTA tile `(tm, tn)`
/// partitioned across `(warps_m, warps_n)` subgroups of width `sg`:
/// `m_passes * n_passes * regs_per_frag * acc_copies + a_frag_regs + b_frag_regs * n_passes + extra_operand_regs`,
/// aligned up to `target.reg_alloc_granularity`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mma_tile_regs_per_thread(
    tm: u32,
    tn: u32,
    warps_m: u32,
    warps_n: u32,
    mma: MmaSpec,
    sg: u32,
    a_elem_bytes: u32,
    b_elem_bytes: u32,
    acc_copies: u32,
    extra_operand_regs: u32,
    target: &TargetContext,
) -> u32 {
    let mma_m = mma.m.max(1);
    let mma_n = mma.n.max(1);
    let mma_k = mma.k.max(1);
    let m_passes = tm.div_ceil(warps_m.max(1).saturating_mul(mma_m));
    let n_passes = tn.div_ceil(warps_n.max(1).saturating_mul(mma_n));
    let regs_per_frag = mma_m.saturating_mul(mma_n).div_ceil(sg.max(1));
    let acc_regs = m_passes
        .saturating_mul(n_passes)
        .saturating_mul(regs_per_frag)
        .saturating_mul(acc_copies);
    let a_frag_regs = mma_m
        .saturating_mul(mma_k)
        .saturating_mul(a_elem_bytes)
        .div_ceil(sg.saturating_mul(4).max(1));
    let b_frag_regs = mma_n
        .saturating_mul(mma_k)
        .saturating_mul(b_elem_bytes)
        .div_ceil(sg.saturating_mul(4).max(1));
    let ab_frag_regs = a_frag_regs
        .saturating_add(b_frag_regs.saturating_mul(n_passes))
        .saturating_add(extra_operand_regs);
    let raw_regs = acc_regs.saturating_add(ab_frag_regs);
    let gran = target.reg_alloc_granularity.max(1);
    raw_regs.div_ceil(gran).saturating_mul(gran)
}

/// True iff `(tm, tn)` fits within both `target.max_regs_per_thread` and
/// `target.max_regs_per_sm` at `c_reg >= min_ctas_per_sm` resident CTAs/SM.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mma_tile_fits_regs(
    tm: u32,
    tn: u32,
    warps_m: u32,
    warps_n: u32,
    mma: MmaSpec,
    sg: u32,
    a_elem_bytes: u32,
    b_elem_bytes: u32,
    acc_copies: u32,
    extra_operand_regs: u32,
    min_ctas_per_sm: u32,
    target: &TargetContext,
) -> bool {
    let total_regs = mma_tile_regs_per_thread(
        tm,
        tn,
        warps_m,
        warps_n,
        mma,
        sg,
        a_elem_bytes,
        b_elem_bytes,
        acc_copies,
        extra_operand_regs,
        target,
    );
    if total_regs > target.max_regs_per_thread {
        return false;
    }
    let cta_threads = warps_m
        .max(1)
        .saturating_mul(warps_n.max(1))
        .saturating_mul(sg.max(1));
    let c_reg = target.max_regs_per_sm / total_regs.saturating_mul(cta_threads).max(1);
    c_reg >= min_ctas_per_sm.max(1)
}

/// Complete physics-and-capability-derived contraction plan produced by [`plan_contraction`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContractionPlan {
    pub strategy: ContractionStrategy,
    /// Analytically derived row-count crossover `M_cross` from [`ContractionRoofline::m_crossover`].
    pub m_crossover: u32,
    /// Per-thread register limit directly from [`TargetContext::max_regs_per_thread`].
    pub max_regs_per_thread: u32,
    /// Required shared-memory budget (`0` for register-only streaming paths).
    pub required_smem_bytes: u32,
    /// Preferred subgroup / wave size derived from [`TargetContext::supported_subgroup_sizes`].
    pub preferred_subgroup_size: Option<u32>,
}

/// Canonical SM120 NVFP4 block-scaled MMA tuple (`mma.sync.aligned.m16n8k64`).
pub const SM120_NVFP4_MMA: MmaSpec = MmaSpec {
    m: 16,
    n: 8,
    k: 64,
    a: MmaElem::NvFp4,
    b: MmaElem::NvFp4,
    acc: MmaElem::F32,
    block_scaled: true,
};

/// Single-owner predicate for whether `S8 × S8 -> S32` MMA group fold can keep
/// both `F32` and `S32` accumulators in registers on `backend` without opaque
/// shared-memory round-trips (CUDA `16×8×32`, Metal 4 NAX `gpu_family >= 10`).
pub(crate) fn supports_s32_fold_in_registers(mma: MmaSpec, backend: BackendTarget) -> bool {
    if mma.a != MmaElem::S8 || mma.b != MmaElem::S8 || mma.acc != MmaElem::S32 {
        return false;
    }
    match backend {
        BackendTarget::Cuda { .. } => mma.m == 16 && mma.n == 8 && mma.k == 32,
        BackendTarget::Metal { gpu_family, .. } => gpu_family >= 10,
        _ => false,
    }
}

/// Select the hardware-optimal contraction strategy for
/// `(m, format, roofline, has_matrix_unit, target)`.
///
/// Derives `M_cross` analytically from `roofline` (`TargetPhysics` + exact
/// `OperandFormat::bytes_per_block / elems_per_block`) and selects
/// [`ContractionStrategy::MatrixUnit`] only when `m > m_cross` and the target
/// advertises a format-compatible [`MmaSpec`].
pub fn plan_contraction(
    m: u32,
    format: &OperandFormat,
    roofline: ContractionRoofline,
    has_matrix_unit: bool,
    target: &TargetContext,
) -> Result<ContractionPlan, String> {
    plan_contraction_for_backend(m, format, roofline, has_matrix_unit, target, None)
}

/// Single-owner predicate for whether `S8 × S8 -> S32` MMA group fold selects
/// single-pass sub-warp cooperative A quantization (matching
/// `contract_pipeline.rs::emit_quantized_int8_group_fold_pipeline`):
/// `threads_per_row = group_elems / 4` is a power of two `>= 2` that fits
/// within one subgroup and evenly divides `block_threads`.
pub(crate) fn uses_single_pass_subwarp_a_quant(
    group_elems: u32,
    subgroup_size: u32,
    block_threads: u32,
) -> bool {
    let threads_per_row = group_elems / 4;
    threads_per_row >= 2
        && threads_per_row.is_power_of_two()
        && subgroup_size >= threads_per_row
        && block_threads >= threads_per_row
        && block_threads.is_multiple_of(threads_per_row)
}

/// Parameters for `S8 × S8 -> S32` group-fold traffic inside [`mma_tile_io_per_mul_x1024`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct S8FoldTrafficParams {
    pub useful_k: u32,
    pub single_pass_subwarp_a: bool,
    pub has_min_bias: bool,
    pub s32_fold_in_registers: bool,
    /// `true` when activation `A` was already pre-quantized to symmetric `i8` +
    /// per-group scale via hoisted `PreQuantizeActI8` (eliminating in-loop
    /// FP16/FP32 reads and sub-warp quantization).
    pub prequant_a_hoisted: bool,
}

/// Parameters for [`mma_tile_io_per_mul_x1024`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct MmaTileTrafficParams {
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub a_smem_bytes: u32,
    pub b_smem_bytes: u32,
    /// True source A element width in bytes (`4` for F32, `2` for F16/BF16).
    /// Defaults to `2` for S8 group fold and `a_smem_bytes` otherwise when `None`.
    pub a_src_elem_bytes: Option<u32>,
    /// True source B element width in bytes when B is dense (`None` -> `b_smem_bytes`).
    pub b_src_elem_bytes: Option<u32>,
    pub a_direct_load: bool,
    pub b_direct_load: bool,
    /// `true` for dense B (`InlineDequantStage::None`); `false` for quantized B.
    pub b_is_dense: bool,
    pub s8_fold: Option<S8FoldTrafficParams>,
}

/// Single-owner MMA operand + fold byte traffic per useful multiply (fixed-point
/// `1/1024 B/mul`), shared by BOTH `planner.rs` (pre-pruning MMA recipe choice)
/// and `driver/pipeline.rs` (per-block `TilePipelineSpec` scorer).
///
/// Dense A and B are priced symmetrically:
/// - Direct-loaded without SMEM staging: `src_bytes` (`2 B/elem` for F16/BF16).
/// - Staged through SMEM: `src_bytes + 2 * smem_bytes` (`2 + 2*2 = 6 B/elem` for F16/BF16).
pub(crate) fn mma_tile_io_per_mul_x1024(p: MmaTileTrafficParams) -> u64 {
    let tm = u64::from(p.tile_m.max(1));
    let tn = u64::from(p.tile_n.max(1));
    let tk = u64::from(p.tile_k.max(1));
    let tile_elems = tm.saturating_mul(tn);
    let a_smem = u64::from(p.a_smem_bytes);
    let b_smem = u64::from(p.b_smem_bytes);

    let (useful_k, a_io, fold_io) = if let Some(fold) = p.s8_fold {
        let useful_k = u64::from(fold.useful_k.max(1));
        let scale_row = if fold.has_min_bias { 8u64 } else { 4u64 };
        let a_src_io = if fold.prequant_a_hoisted {
            // Pre-quantized `Q_X` reads packed `i8` codes (1 B/elem, 1 pass)
            // plus one `(scale[, sum])` header per `(row, group)`.
            tm.saturating_mul(useful_k)
                .saturating_add(tm.saturating_mul(scale_row))
        } else {
            let a_src = u64::from(p.a_src_elem_bytes.unwrap_or(2));
            let a_src_passes = if fold.single_pass_subwarp_a { 1u64 } else { 2u64 };
            a_src_passes
                .saturating_mul(tm)
                .saturating_mul(useful_k)
                .saturating_mul(a_src)
        };
        let a_smem_io = 2u64
            .saturating_mul(tm)
            .saturating_mul(tk)
            .saturating_mul(a_smem);
        let scale_io = 2u64
            .saturating_mul(tm.saturating_add(tn))
            .saturating_mul(scale_row);
        let acc_roundtrip = if fold.s32_fold_in_registers {
            0u64
        } else {
            16u64.saturating_mul(tile_elems)
        };
        (
            useful_k,
            a_src_io.saturating_add(a_smem_io),
            scale_io.saturating_add(acc_roundtrip),
        )
    } else {
        let a_src = u64::from(p.a_src_elem_bytes.unwrap_or(p.a_smem_bytes));
        let a_per_elem = if p.a_direct_load {
            a_src
        } else {
            a_src.saturating_add(2u64.saturating_mul(a_smem))
        };
        (tk, tm.saturating_mul(tk).saturating_mul(a_per_elem), 0u64)
    };

    let b_per_elem = if p.b_is_dense {
        let b_src = u64::from(p.b_src_elem_bytes.unwrap_or(p.b_smem_bytes));
        if p.b_direct_load {
            b_src
        } else {
            b_src.saturating_add(2u64.saturating_mul(b_smem))
        }
    } else if p.b_direct_load {
        b_smem
    } else {
        2u64.saturating_mul(b_smem)
    };
    let b_io = tn.saturating_mul(tk).saturating_mul(b_per_elem);

    a_io.saturating_add(b_io)
        .saturating_add(fold_io)
        .saturating_mul(1024)
        / tile_elems.saturating_mul(useful_k).max(1)
}

/// Backend-aware variant of [`plan_contraction`] that checks concrete
/// `s32_fold_in_registers` backend capability and register-file feasibility
/// before pricing quantized MMA candidates.
pub fn plan_contraction_for_backend(
    m: u32,
    format: &OperandFormat,
    roofline: ContractionRoofline,
    has_matrix_unit: bool,
    target: &TargetContext,
    backend: Option<BackendTarget>,
) -> Result<ContractionPlan, String> {
    plan_contraction_for_backend_with_a_src(
        m,
        format,
        roofline,
        has_matrix_unit,
        target,
        backend,
        None,
    )
}

/// Element width in bytes for dense source activation / operand dtypes.
pub(crate) fn dense_dtype_elem_bytes(dt: seismic_lang::types::DType) -> Option<u32> {
    match dt {
        seismic_lang::types::DType::F16 | seismic_lang::types::DType::BF16 => Some(2),
        seismic_lang::types::DType::F32
        | seismic_lang::types::DType::I32
        | seismic_lang::types::DType::U32 => Some(4),
        _ => None,
    }
}

/// Backend- and source-activation-aware variant of [`plan_contraction`] that
/// bills the true source A element width and dtype compatibility (`a_src_dtype`,
/// e.g. `F32` = 4 B, `F16`/`BF16` = 2 B, and exact dtype match for NAX direct
/// device loads) through the shared [`mma_tile_io_per_mul_x1024`] model.
pub fn plan_contraction_for_backend_with_a_src(
    m: u32,
    format: &OperandFormat,
    roofline: ContractionRoofline,
    has_matrix_unit: bool,
    target: &TargetContext,
    backend: Option<BackendTarget>,
    a_src_dtype: Option<seismic_lang::types::DType>,
) -> Result<ContractionPlan, String> {
    plan_contraction_for_backend_with_prequant(
        m,
        format,
        roofline,
        has_matrix_unit,
        target,
        backend,
        a_src_dtype,
        false,
    )
}

/// Typed error from [`plan_contraction_typed`] so callers distinguish
/// legitimate hardware MMA incompatibility (`NoCompatibleMma`) from
/// invalid planning inputs (`Invalid`) without string matching.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ContractionPlanError {
    NoCompatibleMma(String),
    Invalid(String),
}

impl ContractionPlanError {
    pub(crate) fn into_string(self) -> String {
        match self {
            Self::NoCompatibleMma(s) | Self::Invalid(s) => s,
        }
    }
}

/// Backend-, source-activation-, and pre-quantization-aware contraction planner.
///
/// When `prequant_a_hoisted` is `true`, bills pre-quantized `Q_X` reads (`1 B/elem` +
/// per-group scale header) and `S8` vs `F16` K-issue throughput ratio, unblocking
/// opaque-layout `S8×S8->S32` CoopMat (e.g. RADV `16×16×32` on `v710-sc`) whenever
/// its combined SMEM + throughput cost beats `F16->F32` WMMA.
#[allow(clippy::too_many_arguments)]
pub fn plan_contraction_for_backend_with_prequant(
    m: u32,
    format: &OperandFormat,
    roofline: ContractionRoofline,
    has_matrix_unit: bool,
    target: &TargetContext,
    backend: Option<BackendTarget>,
    a_src_dtype: Option<seismic_lang::types::DType>,
    prequant_a_hoisted: bool,
) -> Result<ContractionPlan, String> {
    plan_contraction_typed(
        m,
        format,
        roofline,
        has_matrix_unit,
        target,
        backend,
        a_src_dtype,
        prequant_a_hoisted,
        true,
    )
    .map_err(ContractionPlanError::into_string)
}

/// Single-owner contraction planner accepting explicit `allow_s8_mma` and
/// `prequant_a_hoisted` constraints so MMA selection, dense-A dtype alignment,
/// tile sizing, SMEM budget, and `mma_tile_fits_regs` are computed once and
/// guaranteed consistent by construction.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_contraction_typed(
    m: u32,
    format: &OperandFormat,
    roofline: ContractionRoofline,
    has_matrix_unit: bool,
    target: &TargetContext,
    backend: Option<BackendTarget>,
    a_src_dtype: Option<seismic_lang::types::DType>,
    prequant_a_hoisted: bool,
    allow_s8_mma: bool,
) -> Result<ContractionPlan, ContractionPlanError> {
    if m == 0 {
        return Err(ContractionPlanError::Invalid(
            "contraction row count M must be >= 1".to_string(),
        ));
    }

    let is_mma16_quant = matches!(
        format.kind(),
        RepresentationKind::PackedRows(rl) if rl.layout == Layout::Mma16 && !rl.fp4_mma
    );
    let m_cross = roofline.m_crossover();
    let preferred_subgroup_size = preferred_subgroup_size(target);

    if m <= m_cross || !has_matrix_unit {
        let required_smem_bytes = if is_mma16_quant {
            let sg = preferred_subgroup_size.unwrap_or(target.supported_subgroup_sizes[0]);
            mma16_warp_tile_reduce_smem_bytes(1, sg, sg)
        } else {
            0
        };
        return Ok(ContractionPlan {
            strategy: ContractionStrategy::StreamingVector {
                streaming_x: true,
                row_tile: m.min(m_cross),
            },
            m_crossover: m_cross,
            max_regs_per_thread: target.max_regs_per_thread,
            required_smem_bytes,
            preferred_subgroup_size,
        });
    }

    let is_quantized_format = !matches!(format.kind(), RepresentationKind::Dense(_));
    let exact_i8_group = format
        .planes()
        .filter(|p| p.exact_signed_i8_multiplier().is_some())
        .map(|p| u32::from(p.group_elems));
    let has_min_bias_fmt = format.planes().is_some_and(|p| {
        p.min_offset.is_some()
            || matches!(
                p.scale_layout,
                ScaleLayout::DirectF16 {
                    bias_offset: Some(_),
                    ..
                } | ScaleLayout::DirectBf16 {
                    bias_offset: Some(_),
                    ..
                } | ScaleLayout::DirectF32 {
                    bias_offset: Some(_),
                    ..
                } | ScaleLayout::SuperF16Packed4ScaleMin { .. }
                    | ScaleLayout::SuperF16Packed6ScaleMin { .. }
            )
    });
    // Physical per-K-group SMEM byte traffic per useful output multiply (fixed-point 1/1024 B/mul):
    // - Operand staging + MMA read: `2 * (mma_m + mma_n) * issued_k * elem_bytes`
    //   where `issued_k = logical_g.max(spec.k).next_multiple_of(spec.k)` is the padded
    //   K width actually moved through SMEM, divided by `e * logical_g` useful multiplies
    //   so sub-MMA-K scale groups (`NVFP4` / `Q6_K`, `group_elems = 16` staged at `K = 32`)
    //   are NOT credited with padded zero multiplies (`mz5tq3 #2`).
    // - For `S8 × S8 -> S32` group fold:
    //   - Per-group scale (+ min_bias) SMEM traffic: `2 * (mma_m + mma_n) * (4 or 8)`
    //   - Check BOTH backend capability (`supports_s32_fold_in_registers`) AND concrete
    //     register-file feasibility (`mma_tile_fits_regs` with `acc_copies = 1`, matching
    //     `driver/pipeline.rs::validate_tile_pipeline_register_fit`) before assuming
    //     `s32_fold_in_registers = true`. When Vulkan or a register-tight Metal NAX CTA
    //     offloads the F32 accumulator to SMEM, charge the `16 * mma_m * mma_n` SMEM
    //     round-trip honestly.
    let sg_pricing = preferred_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let logical_group_elems = exact_i8_group
        .unwrap_or_else(|| format.elems_per_block())
        .max(1);
    let s32_fold_in_regs_for = |spec: MmaSpec| -> bool {
        let backend_capable = match backend {
            Some(b) => supports_s32_fold_in_registers(spec, b),
            None => {
                spec.a == MmaElem::S8
                    && spec.b == MmaElem::S8
                    && spec.acc == MmaElem::S32
                    && ((spec.m == 16 && spec.n == 8 && spec.k == 32)
                        || (spec.m == 32 && spec.n == 32 && spec.k == 32))
            }
        };
        if !backend_capable {
            return false;
        }
        let mm = spec.m.max(1);
        let mn = spec.n.max(1);
        let mk = spec.k.max(1);
        let max_warps = (target.max_threads_per_cta.min(512) / sg_pricing).max(1);
        let regs_per_frag = mm.saturating_mul(mn).div_ceil(sg_pricing);
        let a_frag = mm.saturating_mul(mk).div_ceil(sg_pricing.saturating_mul(4));
        let b_frag = mn.saturating_mul(mk).div_ceil(sg_pricing.saturating_mul(4));
        // 2-pass streaming A-staging (`for k_i in 0..G` amax/sum, then
        // `for w in 0..G/4` quantize+pack directly to SMEM) holds O(1) bounded
        // loop state (`16` regs, or `20` with `min_bias` row_sum), NOT
        // `group_elems` simultaneous F32 activations + `G/4` packed words.
        let staging_live: u32 = if has_min_bias_fmt { 20 } else { 16 };
        // Check whether ANY legal power-of-two CTA warp count in the launch
        // candidate space (`1..=max_warps`) fits `s32_fold_in_registers = true`
        // within `max_regs_per_thread` and `max_regs_per_sm`, matching the exact
        // `(block_threads, fold_mode)` search executed by `launch.rs` + `pipeline.rs`.
        let mut cta_warps = 1u32;
        while cta_warps <= max_warps {
            let (warps_m, warps_n, tn) = if mn <= 16 {
                (1u32, cta_warps, cta_warps.saturating_mul(mn).min(64).max(mn))
            } else {
                let wn = 2u32.min(cta_warps).max(1);
                let wm = (cta_warps / wn).max(1);
                (wm, wn, wn.saturating_mul(mn).min(64).max(mn))
            };
            let n_passes = tn.div_ceil(warps_n.max(1).saturating_mul(mn));
            let ab_frag = a_frag.saturating_add(b_frag.saturating_mul(n_passes));
            let extra_operand_regs = regs_per_frag.max(staging_live.saturating_sub(ab_frag));
            if mma_tile_fits_regs(
                mm,
                tn,
                warps_m,
                warps_n,
                spec,
                sg_pricing,
                1,
                1,
                1,
                extra_operand_regs,
                1,
                target,
            ) {
                return true;
            }
            match cta_warps.checked_mul(2) {
                Some(next) => cta_warps = next,
                None => break,
            }
        }
        false
    };
    let min_fp16_mma_k = target
        .supported_mmas
        .iter()
        .filter(|s| matches!(s.a, MmaElem::F16 | MmaElem::BF16) && s.acc == MmaElem::F32)
        .map(|s| s.k.max(1))
        .min()
        .unwrap_or(16);
    let quantized_smem_cost_per_elem_k_x1024 = |spec: MmaSpec| -> u64 {
        let is_s8_fold =
            spec.a == MmaElem::S8 && spec.b == MmaElem::S8 && spec.acc == MmaElem::S32;
        let issued_k = logical_group_elems
            .max(spec.k)
            .next_multiple_of(spec.k.max(1));
        let a_smem_bytes: u32 = match spec.a {
            MmaElem::S8 => 1,
            MmaElem::F16 | MmaElem::BF16 => 2,
            _ => 4,
        };
        let b_smem_bytes: u32 = match spec.b {
            MmaElem::S8 => 1,
            MmaElem::F16 | MmaElem::BF16 => 2,
            _ => 4,
        };
        // Metal 4 NAX (`gpu_family >= 10` / `has_nax_int8`, `m >= 32`) loads dense
        // `F16`/`BF16`/`F32` activations `A` directly from device memory (1× source read,
        // 0 SMEM staging) only when source A matches `spec.a` exactly (`dense_matches_mma`
        // in `driver/pipeline.rs`); mismatched dtypes (e.g. F32 or F16 source A into BF16
        // MMA) must convert and stage A through SMEM.
        let a_matches_mma_dtype = a_src_dtype.is_none_or(|dt| {
            matches!(
                (dt, spec.a),
                (seismic_lang::types::DType::F16, MmaElem::F16)
                    | (seismic_lang::types::DType::BF16, MmaElem::BF16)
                    | (seismic_lang::types::DType::F32, MmaElem::F32)
            )
        });
        let a_direct_nax = !is_s8_fold
            && a_matches_mma_dtype
            && matches!(spec.a, MmaElem::F16 | MmaElem::BF16 | MmaElem::F32)
            && matches!(
                backend,
                Some(BackendTarget::Metal {
                    gpu_family,
                    has_nax_int8,
                    ..
                }) if (gpu_family >= 10 || has_nax_int8) && spec.m >= 32
            );
        let raw_io = mma_tile_io_per_mul_x1024(MmaTileTrafficParams {
            tile_m: spec.m,
            tile_n: spec.n,
            tile_k: issued_k,
            a_smem_bytes,
            b_smem_bytes,
            a_src_elem_bytes: a_src_dtype.and_then(dense_dtype_elem_bytes),
            b_src_elem_bytes: None,
            a_direct_load: a_direct_nax,
            b_direct_load: false,
            b_is_dense: !is_quantized_format,
            s8_fold: is_s8_fold.then(|| S8FoldTrafficParams {
                useful_k: logical_group_elems,
                single_pass_subwarp_a: uses_single_pass_subwarp_a_quant(
                    logical_group_elems,
                    sg_pricing,
                    sg_pricing,
                ),
                has_min_bias: has_min_bias_fmt,
                s32_fold_in_registers: s32_fold_in_regs_for(spec),
                prequant_a_hoisted,
            }),
        });
        if is_s8_fold && prequant_a_hoisted {
            let k_throughput_ratio = u64::from((spec.k / min_fp16_mma_k.max(1)).max(1));
            raw_io / k_throughput_ratio
        } else {
            raw_io
        }
    };
    let a_is_dense_float = a_src_dtype.is_some_and(|dt| {
        matches!(
            dt,
            seismic_lang::types::DType::F16
                | seismic_lang::types::DType::BF16
                | seismic_lang::types::DType::F32
        )
    });
    let s8_group_overflows_s32 = is_quantized_format
        && u64::from(logical_group_elems).saturating_mul(128 * 128) >= i32::MAX as u64;
    let forbid_s8_mma = a_is_dense_float && (!allow_s8_mma || s8_group_overflows_s32);

    let mut mma = target
        .supported_mmas
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, spec)| {
            format_matches_mma(format, spec)
                && !(forbid_s8_mma && (spec.a == MmaElem::S8 || spec.b == MmaElem::S8))
        })
        .max_by_key(|&(idx, spec)| {
            let block_scaled = u8::from(spec.block_scaled);
            let cost_key = if is_quantized_format && !spec.block_scaled {
                std::cmp::Reverse(quantized_smem_cost_per_elem_k_x1024(spec))
            } else {
                std::cmp::Reverse(0u64)
            };
            let bf16_pref = u8::from(is_quantized_format && spec.b == MmaElem::BF16);
            let k_exact = u8::from(
                is_quantized_format
                    && spec.a == MmaElem::S8
                    && exact_i8_group == Some(spec.k),
            );
            (block_scaled, cost_key, bf16_pref, k_exact, std::cmp::Reverse(idx))
        })
        .map(|(_, spec)| spec)
        .ok_or_else(|| {
            ContractionPlanError::NoCompatibleMma(format!(
                "M={m} > M_cross={m_cross} for format '{}' on matrix-capable target '{}' \
                 requires a format-compatible hardware MMA, but target advertises none",
                format.name(),
                target.name
            ))
        })?;

    // When a quantized driving format (e.g. `q4k@mma16`, `q6k@mma16`, `q8g32s@mma16`)
    // matches multiple non-block-scaled FP MMA element types (`F16`, `BF16`), align
    // the selected `MmaSpec` with the dense activation operand's dtype BEFORE tile
    // sizing, SMEM budget, and `mma_tile_fits_regs` validation.
    if !mma.block_scaled && mma.a != MmaElem::S8 {
        let dense_a_elem = a_src_dtype.and_then(|dt| match dt {
            seismic_lang::types::DType::F16 => Some(MmaElem::F16),
            seismic_lang::types::DType::BF16 => Some(MmaElem::BF16),
            seismic_lang::types::DType::F32 => Some(MmaElem::TF32),
            _ => None,
        });
        if let Some(a_elem) = dense_a_elem {
            if mma.a != a_elem
                && !(mma.b == MmaElem::BF16
                    && a_elem == MmaElem::F16
                    && !format.decoded_range_fits_f16())
            {
                if let Some(matched) = target.supported_mmas.iter().copied().find(|&spec| {
                    !spec.block_scaled
                        && spec.a == a_elem
                        && spec.b == a_elem
                        && format_matches_mma(format, spec)
                }) {
                    mma = matched;
                }
            }
        }
    }

    let mma_m = mma.m.max(1);
    let mma_n = mma.n.max(1);
    let mma_k = mma.k.max(1);
    let sg = preferred_subgroup_size
        .unwrap_or(target.supported_subgroup_sizes[0])
        .max(1);
    let a_elem_bytes: u32 = match mma.a {
        MmaElem::F16 | MmaElem::BF16 => 2,
        MmaElem::F32 | MmaElem::S32 => 4,
        _ => 1,
    };
    let b_elem_bytes: u32 = match mma.b {
        MmaElem::F16 | MmaElem::BF16 => 2,
        MmaElem::F32 | MmaElem::S32 => 4,
        _ => 1,
    };
    let (tile_m, tile_n, tile_k) = if is_quantized_format
        && !mma.block_scaled
        && mma.a == MmaElem::S8
        && mma.b == MmaElem::S8
        && mma.acc == MmaElem::S32
        && target.max_smem_bytes_per_cta > 0
    {
        // Universal `QuantizedInt8GroupFold` CTA tile sizing across CUDA (`16×8×32`),
        // Metal 4 NAX (`32×32×32`), and Vulkan (`16×16×16` / `16×16×32`).
        let group_elems = exact_i8_group
            .unwrap_or_else(|| format.elems_per_block())
            .max(1);
        let tk = group_elems.max(mma_k).next_multiple_of(mma_k);
        let s32_fold_in_regs = s32_fold_in_regs_for(mma);
        let has_min_bias = has_min_bias_fmt;
        let max_warps = (target.max_threads_per_cta / sg).max(1);
        let regs_per_frag = mma_m.saturating_mul(mma_n).div_ceil(sg.max(1));
        let a_frag_est = mma_m
            .saturating_mul(mma_k)
            .saturating_mul(a_elem_bytes)
            .div_ceil(sg.saturating_mul(4).max(1));
        let b_frag_est = mma_n
            .saturating_mul(mma_k)
            .saturating_mul(b_elem_bytes)
            .div_ceil(sg.saturating_mul(4).max(1));
        // 2-pass streaming A-staging holds O(1) bounded loop state (`16` regs,
        // or `20` with `min_bias` row_sum), matching `emit_quantized_int8_group_fold_pipeline`.
        let staging_live: u32 = if has_min_bias { 20 } else { 16 };
        let acc_copies = u32::from(s32_fold_in_regs);
        let warp_shape_for = |cw: u32| -> (u32, u32, u32, u32) {
            let (wm, wn, tn_c) = if mma_n <= 16 {
                (1u32, cw, cw.saturating_mul(mma_n).min(64).max(mma_n))
            } else {
                let wn = 2u32.min(cw).max(1);
                let wm = (cw / wn).max(1);
                (wm, wn, wn.saturating_mul(mma_n).min(64).max(mma_n))
            };
            let n_passes_c = tn_c.div_ceil(wn.max(1).saturating_mul(mma_n));
            let ab_frag_c = a_frag_est.saturating_add(b_frag_est.saturating_mul(n_passes_c));
            let extra_c = regs_per_frag.max(staging_live.saturating_sub(ab_frag_c));
            (wm, wn, tn_c, extra_c)
        };
        let (warps_m, warps_n, tn, extra_operand_regs) = {
            let mut chosen = warp_shape_for(max_warps.min(4));
            let mut cw = max_warps.min(4);
            while cw >= 1 {
                let cand = warp_shape_for(cw);
                if mma_tile_fits_regs(
                    mma_m,
                    cand.2,
                    cand.0,
                    cand.1,
                    mma,
                    sg,
                    a_elem_bytes,
                    b_elem_bytes,
                    acc_copies,
                    cand.3,
                    1,
                    target,
                ) {
                    chosen = cand;
                    break;
                }
                cw >>= 1;
            }
            chosen
        };
        let min_ctas = if mma_tile_fits_regs(
            mma_m,
            tn,
            warps_m,
            warps_n,
            mma,
            sg,
            a_elem_bytes,
            b_elem_bytes,
            acc_copies,
            extra_operand_regs,
            target.max_ctas_per_sm.min(2).max(1),
            target,
        ) {
            target.max_ctas_per_sm.min(2).max(1)
        } else {
            1
        };
        let a_row = crate::bank_conflict_padded_stride(tk);
        let b_row = crate::bank_conflict_padded_stride(tk);
        let scale_row_bytes: u32 = if has_min_bias { 8 } else { 4 };
        let smem_for = |tm_c: u32, tn_c: u32| -> u32 {
            let a_s = tm_c.saturating_mul(a_row);
            let b_s = tn_c.saturating_mul(b_row);
            let a_sc = tm_c.saturating_mul(scale_row_bytes);
            let b_sc = tn_c.saturating_mul(scale_row_bytes);
            let stage_bytes = a_s
                .saturating_add(b_s)
                .saturating_add(a_sc)
                .saturating_add(b_sc);
            // Always reserve the F32 epilogue tile so fused consumers (`short_conv_project`,
            // `dense_expand`) fit within `max_smem_bytes_per_cta`. When `!s32_fold_in_regs`,
            // also reserve the per-warp S32 accumulator staging buffer; when `s32_fold_in_regs`
            // is true, `launch.rs` ranks feasible `(block_threads, fold_mode)` candidates and
            // selects a register-folded CTA width (`s32_stage_bytes == 0`).
            let epilogue = tm_c.saturating_mul(tn_c).saturating_mul(4);
            let s32_for_tile = if !s32_fold_in_regs {
                let active_w = warps_m
                    .min(tm_c.div_ceil(mma_m))
                    .saturating_mul(warps_n.min(tn_c.div_ceil(mma_n)))
                    .max(1);
                active_w
                    .saturating_mul(mma_m)
                    .saturating_mul(mma_n)
                    .saturating_mul(4)
            } else {
                0
            };
            stage_bytes
                .saturating_add(s32_for_tile)
                .saturating_add(epilogue)
        };
        let target_m = m.next_multiple_of(mma_m).min(64);
        let mut tm = mma_m;
        let mut next_tm = tm.saturating_add(mma_m);
        while next_tm <= target_m
            && smem_for(next_tm, tn) <= target.max_smem_bytes_per_cta
            && mma_tile_fits_regs(
                next_tm,
                tn,
                warps_m,
                warps_n,
                mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                acc_copies,
                extra_operand_regs,
                min_ctas,
                target,
            )
        {
            tm = next_tm;
            next_tm = next_tm.saturating_add(mma_m);
        }
        if smem_for(tm, tn) <= target.max_smem_bytes_per_cta
            && mma_tile_fits_regs(
                tm,
                tn,
                warps_m,
                warps_n,
                mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                acc_copies,
                extra_operand_regs,
                1,
                target,
            )
        {
            (tm, tn, tk)
        } else {
            (mma_m, mma_n, tk)
        }
    } else if is_mma16_quant && target.max_smem_bytes_per_cta > 0 {
        // Layout::Mma16 weight tiles are physically 16 rows x 64 K columns
        // held in registers (0 B SMEM). Derive `(tm, tn, tk)` from padded
        // double-buffered A SMEM + F32 epilogue SMEM + exact per-thread MMA
        // fragment register fit (`acc_regs + ab_frag_regs <= max_regs_per_thread`
        // and `c_reg >= min_ctas_per_sm`).
        let tk = 64u32.max(mma_k).next_multiple_of(mma_k);
        let max_warps = (target.max_threads_per_cta / sg).max(1);
        let warps_m = 1u32;
        let warps_n = max_warps.min(4);
        let tn = warps_n.saturating_mul(16).max(mma_n).next_multiple_of(mma_n);
        let target_m = m.next_multiple_of(mma_m);
        let a_row_stride = crate::bank_conflict_padded_stride(tk.saturating_mul(a_elem_bytes));
        let extra_operand_regs = 48u32;
        let min_ctas = if mma_tile_fits_regs(
            mma_m,
            tn,
            warps_m,
            warps_n,
            mma,
            sg,
            a_elem_bytes,
            b_elem_bytes,
            1,
            extra_operand_regs,
            target.max_ctas_per_sm.min(2).max(1),
            target,
        ) {
            target.max_ctas_per_sm.min(2).max(1)
        } else {
            1
        };
        let fits_smem = |tm_c: u32| -> bool {
            let a_2stage = 2u32.saturating_mul(tm_c).saturating_mul(a_row_stride);
            let epilogue = tm_c.saturating_mul(tn).saturating_mul(4);
            a_2stage.saturating_add(epilogue) <= target.max_smem_bytes_per_cta
        };
        let mut tm = mma_m;
        let mut next_tm = tm.saturating_add(mma_m);
        while next_tm <= target_m
            && fits_smem(next_tm)
            && mma_tile_fits_regs(
                next_tm,
                tn,
                warps_m,
                warps_n,
                mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                1,
                extra_operand_regs,
                min_ctas,
                target,
            )
        {
            tm = next_tm;
            next_tm = next_tm.saturating_add(mma_m);
        }
        (tm, tn, tk)
    } else if is_quantized_format
        && !mma.block_scaled
        && mma_m == 16
        && mma_n == 16
        && mma_k == 16
        && target.max_smem_bytes_per_cta > 0
    {
        // Multi-warp quantized cooperative-matrix CTA tile: derive `(tm, tn, tk)`
        // strictly from bank-conflict-padded double-buffered SMEM + epilogue SMEM
        // and exact per-thread MMA fragment register fit.
        let max_warps = (target.max_threads_per_cta / sg).max(1);
        let warps_m = 1u32;
        let warps_n = max_warps.min(4);
        let tn = warps_n.saturating_mul(mma_n);
        let cand_tk = format
            .elems_per_block()
            .min(32)
            .max(mma_k)
            .next_multiple_of(mma_k);
        let a_b_smem_for = |tm_c: u32, tk_c: u32| -> u32 {
            let a_row = crate::bank_conflict_padded_stride(tk_c.saturating_mul(a_elem_bytes));
            let b_row = crate::bank_conflict_padded_stride(tk_c.saturating_mul(b_elem_bytes));
            let a_s = tm_c.saturating_mul(a_row);
            let b_s = tn.saturating_mul(b_row);
            let epilogue = tm_c.saturating_mul(tn).saturating_mul(4);
            2u32.saturating_mul(a_s.saturating_add(b_s))
                .saturating_add(epilogue)
        };
        let tk = if a_b_smem_for(mma_m, cand_tk) <= target.max_smem_bytes_per_cta {
            cand_tk
        } else {
            mma_k
        };
        let target_m = m.next_multiple_of(mma_m);
        let extra_operand_regs = 40u32;
        let min_ctas = if mma_tile_fits_regs(
            mma_m,
            tn,
            warps_m,
            warps_n,
            mma,
            sg,
            a_elem_bytes,
            b_elem_bytes,
            1,
            extra_operand_regs,
            target.max_ctas_per_sm.min(2).max(1),
            target,
        ) {
            target.max_ctas_per_sm.min(2).max(1)
        } else {
            1
        };
        let mut tm = mma_m;
        let mut next_tm = tm.saturating_add(mma_m);
        while next_tm <= target_m
            && a_b_smem_for(next_tm, tk) <= target.max_smem_bytes_per_cta
            && mma_tile_fits_regs(
                next_tm,
                tn,
                warps_m,
                warps_n,
                mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                1,
                extra_operand_regs,
                min_ctas,
                target,
            )
        {
            tm = next_tm;
            next_tm = next_tm.saturating_add(mma_m);
        }
        if a_b_smem_for(tm, tk) <= target.max_smem_bytes_per_cta
            && mma_tile_fits_regs(
                tm,
                tn,
                warps_m,
                warps_n,
                mma,
                sg,
                a_elem_bytes,
                b_elem_bytes,
                1,
                extra_operand_regs,
                1,
                target,
            )
        {
            (tm, tn, tk)
        } else {
            (mma_m, mma_n, mma_k)
        }
    } else {
        (mma_m, mma_n, mma_k)
    };

    Ok(ContractionPlan {
        strategy: ContractionStrategy::MatrixUnit {
            mma,
            tile_m,
            tile_n,
            tile_k,
            stage_in_smem: target.max_smem_bytes_per_cta > 0,
        },
        m_crossover: m_cross,
        max_regs_per_thread: target.max_regs_per_thread,
        required_smem_bytes: 0,
        preferred_subgroup_size,
    })
}

/// Validate a [`ResourceBudget`] against both [`TargetContext`] hardware limits
/// (including `max_regs_per_thread`) and the constraints of a [`ContractionPlan`]
/// (such as `0` SMEM on register-only [`ContractionStrategy::StreamingVector`] paths).
pub fn check_contraction_budget(
    plan: &ContractionPlan,
    budget: ResourceBudget,
    block_threads: u32,
    target: &TargetContext,
) -> Result<(), String> {
    check_resource_budget(budget, block_threads, target)?;
    if matches!(plan.strategy, ContractionStrategy::StreamingVector { .. })
        && plan.required_smem_bytes == 0
        && budget.smem_bytes > 0
    {
        return Err(format!(
            "register-only StreamingVector contraction requires 0 SMEM, got {} B",
            budget.smem_bytes
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn test_physics(vec_fp32_tflops: f64, stream_bw_gb_s: f64) -> TargetPhysics {
        TargetPhysics {
            num_sms: 64,
            l2_bytes: 64 * 1024 * 1024,
            stream_bw_gb_s,
            vec_fp32_tflops,
            tc_tflops: vec_fp32_tflops * 8.0,
            tc_fma_ops_per_clk: 512.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.0,
            launch_overhead_us: 3.0,
            has_pdl: false,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 300.0,
            l2_bw_gb_s: stream_bw_gb_s * 3.0,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        }
    }

    #[test]
    fn exact_operand_format_weight_bytes_and_physics_m_crossover() {
        let nvfp4 = OperandFormat::from_registry_name("gguf_nvfp4").expect("gguf_nvfp4");
        let q4_k = OperandFormat::from_registry_name("gguf_q4_k").expect("gguf_q4_k");
        let q8_0 = OperandFormat::from_registry_name("gguf_q8_0").expect("gguf_q8_0");
        let bf16 = OperandFormat::from_registry_name("bf16").expect("bf16");
        let f32 = OperandFormat::from_registry_name("f32").expect("f32");

        // Exact block-geometry bytes/elem (includes block scale overhead, never hardcoded 0.5/1.0).
        assert!((format_weight_bytes_per_elem(&nvfp4) - (9.0 / 16.0)).abs() < 1e-12);
        assert!((format_weight_bytes_per_elem(&q4_k) - (144.0 / 256.0)).abs() < 1e-12);
        assert!((format_weight_bytes_per_elem(&q8_0) - (34.0 / 32.0)).abs() < 1e-12);
        assert!((format_weight_bytes_per_elem(&bf16) - 2.0).abs() < 1e-12);
        assert!((format_weight_bytes_per_elem(&f32) - 4.0).abs() < 1e-12);

        // Physics-derived M-crossover scales monotonically with vec_fp32_tflops / stream_bw_gb_s
        // and with weight_bytes_per_elem.
        let slow_mem = test_physics(100.0, 1000.0);
        let fast_mem = test_physics(100.0, 2000.0);
        let r_slow_nvfp4 = ContractionRoofline::from_physics(&slow_mem, &nvfp4);
        let r_fast_nvfp4 = ContractionRoofline::from_physics(&fast_mem, &nvfp4);
        let r_fast_bf16 = ContractionRoofline::from_physics(&fast_mem, &bf16);

        // slow_mem: ridge = 100 FLOPs/B, b_w = 0.5625 -> ceil(100 * 0.5625 / 2) = 29
        assert_eq!(r_slow_nvfp4.m_crossover(), 29);
        // fast_mem: ridge = 50 FLOPs/B, b_w = 0.5625 -> ceil(50 * 0.5625 / 2) = 15
        assert_eq!(r_fast_nvfp4.m_crossover(), 15);
        // fast_mem BF16: ridge = 50 FLOPs/B, b_w = 2.0 -> ceil(50 * 2.0 / 2) = 50
        assert_eq!(r_fast_bf16.m_crossover(), 50);
    }

    #[test]
    fn preferred_subgroup_size_derived_from_target_never_hardcoded() {
        let base = TargetContext {
            name: "generic-device".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32768,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [64, 64],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        assert_eq!(preferred_subgroup_size(&base), Some(64));

        let mut cpu = base.clone();
        cpu.supported_subgroup_sizes = [0, 0];
        assert_eq!(preferred_subgroup_size(&cpu), None);

        let mut wave32_64 = base;
        wave32_64.supported_subgroup_sizes = [32, 64];
        assert_eq!(preferred_subgroup_size(&wave32_64), Some(32));
    }

    #[test]
    fn bf16_and_f16_above_crossover_never_misclassified_as_nvfp4_mma() {
        let bf16_mma = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let f16_mma = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let target_all = TargetContext {
            name: "device-0".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![SM120_NVFP4_MMA, bf16_mma, f16_mma],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };

        let bf16 = OperandFormat::from_registry_name("bf16").expect("bf16");
        let f16 = OperandFormat::from_registry_name("f16").expect("f16");
        let phys = test_physics(40.0, 1600.0); // ridge = 25 -> m_cross(BF16/F16) = 25

        let bf16_plan = plan_contraction(
            64,
            &bf16,
            ContractionRoofline::from_physics(&phys, &bf16),
            true,
            &target_all,
        )
        .expect("BF16 M=64");
        assert_eq!(
            bf16_plan.strategy,
            ContractionStrategy::MatrixUnit {
                mma: bf16_mma,
                tile_m: 16,
                tile_n: 8,
                tile_k: 16,
                stage_in_smem: true,
            }
        );

        let f16_plan = plan_contraction(
            64,
            &f16,
            ContractionRoofline::from_physics(&phys, &f16),
            true,
            &target_all,
        )
        .expect("F16 M=64");
        assert_eq!(
            f16_plan.strategy,
            ContractionStrategy::MatrixUnit {
                mma: f16_mma,
                tile_m: 16,
                tile_n: 8,
                tile_k: 16,
                stage_in_smem: true,
            }
        );

        // If target only advertises SM120_NVFP4_MMA, BF16 above M_cross must fail closed.
        let mut target_nvfp4_only = target_all;
        target_nvfp4_only.supported_mmas = vec![SM120_NVFP4_MMA];
        assert!(plan_contraction(
            64,
            &bf16,
            ContractionRoofline::from_physics(&phys, &bf16),
            true,
            &target_nvfp4_only,
        )
        .is_err());
    }

    #[test]
    fn tile_geometry_solver_respects_register_pressure_knee_without_sku_tables() {
        let q4k_fmt = ContractionFormatGeometry {
            words_per_subblock: 4,
            num_code_planes: 1,
            has_bias: true,
            proven_align_bytes: 16,
            weight_bytes_per_subblock: 16,
            x_bytes_per_subblock: 64,
        };

        // High-register target (64K regs/SM, 48 warps/SM, knee=128, no union tax).
        let high_reg_target = TargetContext {
            name: "generic-high-reg".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 99 * 1024,
            max_smem_bytes_per_sm: 99 * 1024,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: Vec::new(),
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let high_reg_physics = crate::TargetPhysics {
            num_sms: 170,
            l2_bytes: 96 * 1024 * 1024,
            stream_bw_gb_s: 1792.0,
            vec_fp32_tflops: 105.2,
            tc_tflops: 400.0,
            tc_fma_ops_per_clk: 512.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 2.4,
            launch_overhead_us: 1.5,
            has_pdl: true,
            dynamic_caching_union_tax: false,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 350.0,
            l2_bw_gb_s: 6000.0,
            max_warps_per_sm: 48,
            max_load_vector_bytes: 16,
        };
        let high_sol = solve_contraction_tile_geometry(
            q4k_fmt,
            0,
            1,
            None,
            &high_reg_target,
            &high_reg_physics,
        )
        .expect("high_reg_target must admit a legal geometry");
        assert_eq!(high_sol.rows_per_warp, 4);
        assert_eq!(high_sol.code_word_schedule, crate::CodeWordSchedule::FullSubblockPreload);
        assert!(high_sol.est_regs_per_thread <= high_reg_target.max_regs_per_thread);

        // Apple M5 Pro-class register-union target (dynamic_caching_union_tax = true,
        // 32K regs/SM). When 32K regs/SM still achieves full memory-level parallelism (eta_mlp = 1.0),
        // the solver must keep 4x activation reuse + 128-bit vector loads.
        let tight_target = TargetContext {
            name: "generic-tight-union".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 32_768,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: Vec::new(),
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let tight_physics = crate::TargetPhysics {
            num_sms: 20,
            l2_bytes: 24 * 1024 * 1024,
            stream_bw_gb_s: 273.0,
            vec_fp32_tflops: 8.04,
            tc_tflops: 16.0,
            tc_fma_ops_per_clk: 256.0,
            sfu_ops_per_clk: 16.0,
            clock_ghz: 1.4,
            launch_overhead_us: 2.0,
            has_pdl: false,
            dynamic_caching_union_tax: true,
            has_opaque_cooperative_tensor: false,
            active_operand_bytes: 2,
            mem_latency_ns: 180.0,
            l2_bw_gb_s: 900.0,
            max_warps_per_sm: 32,
            max_load_vector_bytes: 16,
        };
        let q8g32s_fmt = ContractionFormatGeometry {
            words_per_subblock: 8,
            num_code_planes: 1,
            has_bias: false,
            proven_align_bytes: 16,
            weight_bytes_per_subblock: 34,
            x_bytes_per_subblock: 64,
        };
        let m5_q8_sol = solve_contraction_tile_geometry(
            q8g32s_fmt,
            0,
            1,
            None,
            &tight_target,
            &tight_physics,
        )
        .expect("tight_target must admit a legal geometry");
        assert!(
            m5_q8_sol.rows_per_warp >= 2,
            "Apple M5 Pro q8g32s with 32K regs/SM must keep rows_per_warp >= 2 instead of collapsing to 1, got {m5_q8_sol:?}"
        );
        assert_eq!(
            m5_q8_sol.vector_width_bytes, 16,
            "Apple M5 Pro q8g32s with 16B alignment must keep 128-bit vector loads, got {m5_q8_sol:?}"
        );
        assert!(
            m5_q8_sol.est_regs_per_thread <= tight_target.max_regs_per_thread,
            "selected geometry must remain spill-free, got {m5_q8_sol:?}"
        );
        // At equal B_eff and 16B vector width, higher active warp occupancy prefers
        // lower-register StreamingWord over FullSubblockPreload.
        assert_eq!(
            m5_q8_sol.code_word_schedule,
            crate::CodeWordSchedule::StreamingWord,
            "higher active warp occupancy should prefer lower-register StreamingWord at equal B_eff and vector width, got {m5_q8_sol:?}"
        );

        // When register pressure genuinely throttles occupancy (tight `max_regs_per_sm`
        // reducing `c_reg` and `eta_mlp`, or heavy fused epilogue exceeding
        // `max_regs_per_thread`), the solver drops `rows_per_warp <= 2` cleanly from
        // first-principles occupancy physics.
        let throttled_sol = solve_contraction_tile_geometry(
            q4k_fmt,
            72,
            1,
            None,
            &tight_target,
            &tight_physics,
        )
        .expect("throttled_sol must admit a legal geometry");
        assert!(
            throttled_sol.rows_per_warp <= 2,
            "heavy epilogue register pressure must drop rows_per_warp <= 2, got {throttled_sol:?}"
        );
        assert!(
            throttled_sol.est_regs_per_thread <= tight_target.max_regs_per_thread,
            "throttled geometry must remain within max_regs_per_thread, got {throttled_sol:?}"
        );

        // Occupancy-throttled `max_regs_per_sm`: when `max_regs_per_sm` is small enough
        // that `rows_per_warp = 4` fails `c_reg >= min_ctas_per_sm`, `c_reg`-driven
        // occupancy naturally selects a lower-register geometry (`rows_per_warp <= 2`).
        let mut small_rf_target = tight_target.clone();
        small_rf_target.max_regs_per_sm = 3_584;
        let occ_throttled_sol = solve_contraction_tile_geometry(
            q8g32s_fmt,
            0,
            2,
            None,
            &small_rf_target,
            &tight_physics,
        )
        .expect("occ_throttled_sol must admit a legal geometry");
        assert!(
            occ_throttled_sol.rows_per_warp <= 2,
            "occupancy-throttled max_regs_per_sm must reduce rows_per_warp <= 2, got {occ_throttled_sol:?}"
        );

        // Infeasible target (`max_regs_per_thread` too small for any candidate) returns `None`
        // rather than inventing an unverified fallback geometry.
        let mut impossible_target = tight_target.clone();
        impossible_target.max_regs_per_thread = 8;
        assert!(
            solve_contraction_tile_geometry(
                q8g32s_fmt,
                0,
                1,
                None,
                &impossible_target,
                &tight_physics,
            )
            .is_none(),
            "infeasible target must return None instead of fabricating a fallback geometry"
        );
    }

    #[test]
    fn cpu_vector_reg_budget_caps_tile_m_across_quant_formats() {
        let avx512 = BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: true,
        };
        let neon = BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        };
        let avx2 = BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: false,
        };

        let fmt_q4k = OperandFormat::from_registry_name("q4k@rows8").expect("q4k@rows8");
        let fmt_q6k = OperandFormat::from_registry_name("q6k@rows8").expect("q6k@rows8");
        let fmt_iq4xs = OperandFormat::from_registry_name("iq4xs@rows8").expect("iq4xs@rows8");
        let fmt_q8 = OperandFormat::from_registry_name("q8g32s@rows8").expect("q8g32s@rows8");

        let p_q4k = CpuContractionFormatProfile::from_format(&fmt_q4k);
        let p_q6k = CpuContractionFormatProfile::from_format(&fmt_q6k);
        let p_iq4xs = CpuContractionFormatProfile::from_format(&fmt_iq4xs);
        let p_q8 = CpuContractionFormatProfile::from_format(&fmt_q8);

        assert_eq!(p_q4k.num_code_planes, 1);
        assert_eq!(p_q4k.subblocks_per_superblock, 8);
        assert!(p_q4k.has_super_bias);

        assert_eq!(p_q6k.num_code_planes, 2);
        assert_eq!(p_q6k.subblocks_per_superblock, 16);
        assert!(p_q6k.has_bias_or_offset);

        assert_eq!(p_iq4xs.num_code_planes, 1);
        assert!(p_iq4xs.needs_lut);

        assert_eq!(p_q8.num_code_planes, 1);
        assert!(p_q8.is_signed_i8);

        for isa in [avx512, neon] {
            let b_q4k = CpuVectorRegBudget::for_target(isa, p_q4k);
            let b_q6k = CpuVectorRegBudget::for_target(isa, p_q6k);
            let b_iq4xs = CpuVectorRegBudget::for_target(isa, p_iq4xs);
            let b_q8 = CpuVectorRegBudget::for_target(isa, p_q8);

            assert_eq!(b_q4k.usable_regs(), 30);
            assert_eq!(b_q6k.usable_regs(), 30);

            // Single contraction (`contract_count = 1, rows_per_lane = 1`):
            // Q4_K and Q8_0 fit `tile_m = 8` within <= 30 vector regs;
            // Q6_K (2 bitplanes, 16 subblocks) and IQ4_XS (LUT) fit `tile_m = 6` spill-free.
            assert_eq!(
                b_q4k.solve_tile_m(1, 1),
                CpuRegBudgetOutcome::SpillFree {
                    max_tile_m: 8,
                    estimated_regs: b_q4k.total_regs(8, 1, 1),
                },
                "Q4_K single contract must fit tile_m=8 spill-free"
            );
            assert!(b_q4k.total_regs(8, 1, 1) <= 30);
            assert_eq!(
                b_q8.solve_tile_m(1, 1),
                CpuRegBudgetOutcome::SpillFree {
                    max_tile_m: 8,
                    estimated_regs: b_q8.total_regs(8, 1, 1),
                },
                "Q8_0 single contract must fit tile_m=8 spill-free"
            );
            assert!(b_q8.total_regs(8, 1, 1) <= 30);
            assert_eq!(
                b_q6k.solve_tile_m(1, 1),
                CpuRegBudgetOutcome::SpillFree {
                    max_tile_m: 6,
                    estimated_regs: b_q6k.total_regs(6, 1, 1),
                },
                "Q6_K single contract must fit tile_m=6 spill-free"
            );
            assert!(b_q6k.total_regs(8, 1, 1) > 30);
            assert!(b_q6k.total_regs(6, 1, 1) <= 30);
            assert_eq!(
                b_iq4xs.solve_tile_m(1, 1),
                CpuRegBudgetOutcome::SpillFree {
                    max_tile_m: 6,
                    estimated_regs: b_iq4xs.total_regs(6, 1, 1),
                },
                "IQ4_XS single contract must fit tile_m=6 spill-free"
            );
            assert!(b_iq4xs.total_regs(8, 1, 1) > 30);
            assert!(b_iq4xs.total_regs(6, 1, 1) <= 30);

            // Fused 2-contraction (`gate + up`, `contract_count = 2`):
            assert_eq!(
                b_q4k.solve_tile_m(2, 1),
                CpuRegBudgetOutcome::SpillFree {
                    max_tile_m: 6,
                    estimated_regs: b_q4k.total_regs(6, 2, 1),
                },
                "Q4_K fused 2-contract must fit tile_m=6 spill-free"
            );
            assert!(b_q4k.total_regs(8, 2, 1) > 30);
            assert!(b_q4k.total_regs(6, 2, 1) <= 30);
            let q6k_fused = b_q6k.solve_tile_m(2, 1);
            assert!(
                matches!(q6k_fused, CpuRegBudgetOutcome::SpillFree { estimated_regs, .. } if estimated_regs <= 30),
                "Q6_K fused 2-contract on 32-reg target must be spill-free, got {q6k_fused:?}"
            );
        }

        // Mixed-format fused launch takes the worst-case register pressure.
        let mixed = p_q4k.worst_case(p_q6k);
        let b_mixed = CpuVectorRegBudget::for_target(avx512, mixed);
        assert_eq!(
            b_mixed.solve_tile_m(1, 1),
            CpuRegBudgetOutcome::SpillFree {
                max_tile_m: 4,
                estimated_regs: b_mixed.total_regs(4, 1, 1),
            }
        );

        // 16-register AVX2 Q6_K exceeds usable_regs = 14 even at tile_m = 1 (20 > 14,
        // including the dual S32 dot accumulators for M=1 decode):
        // must report OverBudget explicitly rather than masquerading as spill-free!
        let b_avx2_q6k = CpuVectorRegBudget::for_target(avx2, p_q6k);
        assert_eq!(b_avx2_q6k.usable_regs(), 14);
        assert_eq!(
            b_avx2_q6k.solve_tile_m(1, 1),
            CpuRegBudgetOutcome::OverBudget {
                required_at_tile_m_1: 20,
                usable_regs: 14,
            }
        );
        assert_eq!(b_avx2_q6k.solve_tile_m(1, 1).tile_m_or_min(), 1);
        // Verify M=1 dual-accumulator single authority: 1 F32 acc + 2 S32 dot accs = 3.
        assert_eq!(CpuVectorRegBudget::s32_dot_accumulators(1, 2), 2);
        assert_eq!(CpuVectorRegBudget::s32_dot_accumulators(1, 1), 1);
        assert_eq!(CpuVectorRegBudget::s32_dot_accumulators(4, 8), 4);
        assert_eq!(CpuVectorRegBudget::acc_regs(1, 1, 1), 3);
        assert_eq!(CpuVectorRegBudget::acc_regs(4, 1, 1), 8);
    }
}

/// Structural format parameters of a quantized contraction consumed by
/// [`solve_contraction_tile_geometry`] (zero SKU or op-name tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContractionFormatGeometry {
    /// 32-bit packed code words per sub-block (e.g. `4` for Q4_K / IQ4_XS, `2` for Q4_0).
    pub words_per_subblock: u32,
    /// Number of distinct code planes (e.g. `1` for Q4_K, `2` for Q6_K).
    pub num_code_planes: u32,
    /// True if the format carries a per-subblock min/bias term (e.g. Q4_K `dmin`).
    pub has_bias: bool,
    /// Proven global load alignment in bytes (`4`, `8`, or `16`).
    pub proven_align_bytes: u32,
    /// Active weight bytes per row per sub-block (for X-reuse overhead pricing).
    pub weight_bytes_per_subblock: u32,
    /// Activation X bytes per sub-block (for X-reuse overhead pricing).
    pub x_bytes_per_subblock: u32,
}

impl Default for ContractionFormatGeometry {
    fn default() -> Self {
        Self {
            words_per_subblock: 4,
            num_code_planes: 1,
            has_bias: true,
            proven_align_bytes: 16,
            weight_bytes_per_subblock: 16,
            x_bytes_per_subblock: 64,
        }
    }
}

/// Structural quantization register-pressure profile of a CPU `LanePerRow`
/// contraction, derived purely from [`OperandFormat`] / [`BlockPlaneLayout`]
/// (zero format-, op-, or model-name checks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuContractionFormatProfile {
    /// Distinct packed code bit-planes (`0` for dense, `1` for Q4_K/Q8_0/IQ4_XS, `2` for Q6_K/Q5_K/Q3_K).
    pub num_code_planes: u32,
    /// Sub-blocks per super-block (`elems_per_block / group_elems`: `1` for Q8_0, `8` for Q4_K, `16` for Q6_K).
    pub subblocks_per_superblock: u32,
    /// True when the format carries a per-subblock min/bias term or non-zero code offset.
    pub has_bias_or_offset: bool,
    /// True when the format carries a separate super-block min factor (`dmin`).
    pub has_super_bias: bool,
    /// True when code decoding requires a codebook/grid LUT (e.g. `Table` / `Grid`).
    pub needs_lut: bool,
    /// True for direct 8-bit signed integer codes (`SignedI8`), which require sign-bias
    /// correction under AVX-512 VNNI `vpdpbusd`.
    pub is_signed_i8: bool,
}

impl CpuContractionFormatProfile {
    pub const fn dense() -> Self {
        Self {
            num_code_planes: 0,
            subblocks_per_superblock: 1,
            has_bias_or_offset: false,
            has_super_bias: false,
            needs_lut: false,
            is_signed_i8: false,
        }
    }

    pub fn from_format(fmt: &OperandFormat) -> Self {
        let Some(planes) = fmt.planes() else {
            return Self::dense();
        };
        let num_code_planes = match fmt.kind() {
            RepresentationKind::PackedRows(rl) => rl
                .planes
                .iter()
                .filter(|p| {
                    matches!(
                        p.content,
                        seismic_lang::registry::RowPlaneContent::Codes { .. }
                            | seismic_lang::registry::RowPlaneContent::Grids { .. }
                            | seismic_lang::registry::RowPlaneContent::GridHigh { .. }
                    )
                })
                .count()
                .max(1) as u32,
            _ => {
                if planes.high_bits_offset.is_some() && planes.high_bits_width > 0 {
                    2
                } else {
                    1
                }
            }
        };
        let group_elems = u32::from(planes.group_elems).max(1);
        let elems_per_block = fmt.elems_per_block().max(group_elems);
        let subblocks_per_superblock = elems_per_block.div_ceil(group_elems).max(1);
        let has_super_bias = matches!(
            planes.scale_layout,
            ScaleLayout::SuperF16Packed4ScaleMin { .. }
                | ScaleLayout::SuperF16Packed6ScaleMin { .. }
                | ScaleLayout::HierarchicalPacked {
                    bias_factor_offset: Some(_),
                    ..
                }
        );
        let has_bias_or_offset = planes.min_offset.is_some()
            || has_super_bias
            || matches!(planes.code_semantics, CodeSemantics::Offset(o) if o != 0);
        let needs_lut = matches!(
            planes.code_semantics,
            CodeSemantics::Table(_) | CodeSemantics::Grid { .. }
        );
        let is_signed_i8 = num_code_planes == 1
            && planes.low_bits_width == 8
            && planes.code_semantics == CodeSemantics::SignedI8;
        Self {
            num_code_planes,
            subblocks_per_superblock,
            has_bias_or_offset,
            has_super_bias,
            needs_lut,
            is_signed_i8,
        }
    }

    /// Conservative join across multiple contractions fused into one CPU launch.
    pub const fn worst_case(self, other: Self) -> Self {
        Self {
            num_code_planes: if self.num_code_planes >= other.num_code_planes {
                self.num_code_planes
            } else {
                other.num_code_planes
            },
            subblocks_per_superblock: if self.subblocks_per_superblock
                >= other.subblocks_per_superblock
            {
                self.subblocks_per_superblock
            } else {
                other.subblocks_per_superblock
            },
            has_bias_or_offset: self.has_bias_or_offset || other.has_bias_or_offset,
            has_super_bias: self.has_super_bias || other.has_super_bias,
            needs_lut: self.needs_lut || other.needs_lut,
            is_signed_i8: self.is_signed_i8 || other.is_signed_i8,
        }
    }
}

/// Single-authority CPU vector register budget for `WarpRowLayout::LanePerRow`
/// quantized contractions:
///
/// `acc_regs(tile_m) + decode_scratch(quant, isa) + act_stream + consts <= phys_regs - R_GUARD`
///
/// Guarantees `tile_m` is capped by construction so GCC/Clang LRA stays spill-free
/// (`<= 30` `zmm`s on AVX-512, `<= 30` `v` regs on ARM NEON, `<= 14` `ymm`s on AVX2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuVectorRegBudget {
    pub phys_regs: u32,
    pub guard_regs: u32,
    pub decode_scratch: u32,
    pub act_stream: u32,
    pub consts: u32,
}

impl CpuVectorRegBudget {
    /// Guard registers reserved for GCC/Clang LRA rematerialization & address temps.
    pub const R_GUARD: u32 = 2;

    pub fn for_target(backend: BackendTarget, profile: CpuContractionFormatProfile) -> Self {
        let (phys_regs, is_avx512) = match backend {
            BackendTarget::Cpu {
                has_avx512_vnni: true,
                ..
            } => (32, true),
            BackendTarget::Cpu {
                has_neon_sdot: true,
                ..
            }
            | BackendTarget::Cpu { has_sme2: true, .. } => (32, false),
            _ => (16, false),
        };
        let act_stream = 2;
        let consts = 2;
        let decode_scratch = if profile.num_code_planes == 0 {
            4
        } else {
            let extra_planes = profile.num_code_planes.saturating_sub(1);
            // Base 1-plane decode: active code word + unpacked quad + scale + superblock `d`.
            let mut scratch = 4u32;
            // Each additional bitplane (e.g. coupled low+high planes) adds:
            // live code word + shift/mask/OR scratch + mask const + plane base addressing
            // (+1 extra on 16-lane AVX-512 where `sv_u64` spans 2 ZMMs).
            scratch += extra_planes * if is_avx512 { 6 } else { 5 };
            // Superblock hoisting (`dmin`) and packed sub-scale unpacking.
            if profile.has_super_bias {
                scratch += 3;
            } else if profile.subblocks_per_superblock > 1 {
                scratch += 1;
            }
            // High sub-block density (>8 sub-blocks per super-block, e.g. 16×16-elem superblocks).
            if profile.subblocks_per_superblock > 8 {
                scratch += 2;
            }
            // Bias / code-offset term (`eff_bias`).
            if profile.has_bias_or_offset {
                scratch += 1;
            }
            // LUT codebook / grid decode: codebook table + shuffle + F32 unpack scratch.
            if profile.needs_lut {
                scratch += 6;
            }
            // Direct signed-i8 on AVX-512 VNNI hoists `-128 * x_sum` per sub-block,
            // requiring only 1 vector register for the `0x80808080` XOR mask.
            if profile.is_signed_i8 && is_avx512 {
                scratch += 1;
            }
            scratch
        };
        Self {
            phys_regs,
            guard_regs: Self::R_GUARD,
            decode_scratch,
            act_stream,
            consts,
        }
    }

    /// Maximum usable vector registers (`phys_regs - guard_regs`).
    pub const fn usable_regs(self) -> u32 {
        self.phys_regs.saturating_sub(self.guard_regs)
    }

    /// Fixed non-accumulator vector registers (`decode_scratch + act_stream + consts`).
    pub const fn fixed_regs(self) -> u32 {
        self.decode_scratch + self.act_stream + self.consts
    }

    /// Number of active sub-block S32 dot accumulators for `(tile_m, num_quads)`.
    ///
    /// Single-row decode (`tile_m == 1`) with `num_quads >= 2` uses 2 independent
    /// S32 accumulators to break the `vpdpbusd` / `sdot` latency chain; otherwise
    /// `tile_m`. Single authority shared by [`Self::acc_regs`] and codegen
    /// (`contract_quantized.rs`).
    pub const fn s32_dot_accumulators(tile_m: u32, num_quads: u32) -> u32 {
        let tm = if tile_m == 0 { 1 } else { tile_m };
        if tm == 1 && num_quads >= 2 { 2 } else { tm }
    }

    /// Persistent F32 accumulators + active sub-block S32 dot accumulators for `tile_m`.
    pub const fn acc_regs(tile_m: u32, contract_count: u32, rows_per_lane: u32) -> u32 {
        let cc = if contract_count == 0 { 1 } else { contract_count };
        let rpl = if rows_per_lane == 0 { 1 } else { rows_per_lane };
        let tm = if tile_m == 0 { 1 } else { tile_m };
        let f32_accs = cc * rpl * tm;
        let s32_dots = Self::s32_dot_accumulators(tm, 2) * rpl;
        f32_accs + s32_dots
    }

    /// Total estimated live vector registers for a given `tile_m`.
    pub const fn total_regs(self, tile_m: u32, contract_count: u32, rows_per_lane: u32) -> u32 {
        Self::acc_regs(tile_m, contract_count, rows_per_lane).saturating_add(self.fixed_regs())
    }

    /// Solve the largest register-blocking `tile_m` in `[8, 6, 4, 2, 1]` satisfying
    /// `total_regs(tile_m) <= usable_regs()`, separating proven spill-free
    /// feasibility from an over-budget fallback.
    pub const fn solve_tile_m(
        self,
        contract_count: u32,
        rows_per_lane: u32,
    ) -> CpuRegBudgetOutcome {
        let ceiling = self.usable_regs();
        let r8 = self.total_regs(8, contract_count, rows_per_lane);
        if r8 <= ceiling {
            return CpuRegBudgetOutcome::SpillFree {
                max_tile_m: 8,
                estimated_regs: r8,
            };
        }
        let r6 = self.total_regs(6, contract_count, rows_per_lane);
        if r6 <= ceiling {
            return CpuRegBudgetOutcome::SpillFree {
                max_tile_m: 6,
                estimated_regs: r6,
            };
        }
        let r4 = self.total_regs(4, contract_count, rows_per_lane);
        if r4 <= ceiling {
            return CpuRegBudgetOutcome::SpillFree {
                max_tile_m: 4,
                estimated_regs: r4,
            };
        }
        let r2 = self.total_regs(2, contract_count, rows_per_lane);
        if r2 <= ceiling {
            return CpuRegBudgetOutcome::SpillFree {
                max_tile_m: 2,
                estimated_regs: r2,
            };
        }
        let r1 = self.total_regs(1, contract_count, rows_per_lane);
        if r1 <= ceiling {
            CpuRegBudgetOutcome::SpillFree {
                max_tile_m: 1,
                estimated_regs: r1,
            }
        } else {
            CpuRegBudgetOutcome::OverBudget {
                required_at_tile_m_1: r1,
                usable_regs: ceiling,
            }
        }
    }
}

/// Explicit feasibility verdict returned by [`CpuVectorRegBudget::solve_tile_m`],
/// preventing callers from mistaking an over-budget `tile_m = 1` fallback for a
/// proven spill-free register budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuRegBudgetOutcome {
    /// Largest power-of-two `tile_m` in `[1, 8]` whose estimated live vector
    /// registers fit within `usable_regs()` without spilling.
    SpillFree {
        max_tile_m: u32,
        estimated_regs: u32,
    },
    /// Even `tile_m = 1` exceeds `usable_regs()`; callers emitting a fallback
    /// kernel explicitly take `tile_m = 1` knowing spills are expected.
    OverBudget {
        required_at_tile_m_1: u32,
        usable_regs: u32,
    },
}

impl CpuRegBudgetOutcome {
    /// Selected `tile_m` for emission (`max_tile_m` when spill-free, or `1`
    /// minimum-pressure fallback when over budget).
    pub const fn tile_m_or_min(self) -> u32 {
        match self {
            Self::SpillFree { max_tile_m, .. } => max_tile_m,
            Self::OverBudget { .. } => 1,
        }
    }
}

/// Register-pressure- and occupancy-solved CTA tile geometry for a multi-row
/// warp-cooperative contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContractionTileGeometry {
    pub block_x: u32,
    pub rows_per_warp: u32,
    pub unroll_k: u32,
    pub vector_width_bytes: u32,
    pub code_word_schedule: crate::CodeWordSchedule,
    pub est_regs_per_thread: u32,
    pub active_warps_per_sm: u32,
}

/// Closed-form register-pressure and Little's Law occupancy solver selecting
/// `(block_x, rows_per_warp, code_word_schedule, vector_width_bytes)` strictly
/// from [`TargetContext`] + [`TargetPhysics`] (zero SKU-name tables, zero
/// hardcoded `rows_per_warp = 4`). Returns `None` when no candidate satisfies
/// hardware register and occupancy constraints.
pub fn solve_contraction_tile_geometry(
    fmt: ContractionFormatGeometry,
    extra_epilogue_regs: u32,
    min_ctas_per_sm: u32,
    max_block_x: Option<u32>,
    target: &TargetContext,
    physics: &crate::TargetPhysics,
) -> Option<ContractionTileGeometry> {
    let sg = target.supported_subgroup_sizes[0].max(1);
    // On dual-wave targets (e.g. AMD RDNA3 `[32, 64]`), subgroup-reading
    // workgroups must be a whole multiple of the widest hardware subgroup
    // (`supported_subgroup_sizes[1]`) so no subgroup is ever partial.
    let min_sg_align = target.supported_subgroup_sizes[0]
        .max(target.supported_subgroup_sizes[1])
        .max(1);
    let max_threads = target
        .max_threads_per_cta
        .min(max_block_x.unwrap_or(u32::MAX));
    if max_threads < min_sg_align {
        return None;
    }
    let gran = target.reg_alloc_granularity.max(1);
    let align_regs = |r: u32| r.div_ceil(gran) * gran;

    let max_warps_per_sm = physics.max_warps_per_sm.max(1);
    let union_tax = physics.dynamic_caching_union_tax;
    let max_vec_bytes = physics
        .max_load_vector_bytes
        .clamp(4, 16)
        .min(fmt.proven_align_bytes.clamp(4, 16));
    let num_sms_f = f64::from(physics.num_sms.max(1));
    let sm_bw_b_per_ns = (physics.stream_bw_gb_s / num_sms_f).max(1e-3);
    let b_req_per_sm = (sm_bw_b_per_ns * physics.mem_latency_ns).max(1.0);

    let words_per_sb = fmt.words_per_subblock.max(1);
    let planes = fmt.num_code_planes.max(1);
    let bias = u32::from(fmt.has_bias);
    let epilogue_regs = if union_tax {
        extra_epilogue_regs
    } else {
        extra_epilogue_regs / 4
    };
    let b_w = f64::from(fmt.weight_bytes_per_subblock.max(1));
    let b_x = f64::from(fmt.x_bytes_per_subblock);

    let mut best: Option<((i64, u32, u64, u32, u32, bool, u32), ContractionTileGeometry)> = None;

    let min_ctas = min_ctas_per_sm.max(1);

    for &warps_mul in &[1u32, 2, 4, 8] {
        let block_x = sg.saturating_mul(warps_mul);
        if block_x > max_threads
            || block_x == 0
            || !block_x.is_multiple_of(sg)
            || !block_x.is_multiple_of(min_sg_align)
        {
            continue;
        }
        let w_cta = (block_x / sg).max(1);
        for &rows_per_warp in &[1u32, 2, 4] {
            for &sched in &[
                crate::CodeWordSchedule::FullSubblockPreload,
                crate::CodeWordSchedule::StreamingWord,
            ] {
                for &unroll_k in &[1u32, 2] {
                    if sched == crate::CodeWordSchedule::StreamingWord && unroll_k > 1 {
                        continue;
                    }
                    for &vec_bytes in &[4u32, 8, 16] {
                        if vec_bytes > max_vec_bytes {
                            continue;
                        }
                        let r_fixed = 20u32;
                        let r_words = match sched {
                            crate::CodeWordSchedule::FullSubblockPreload => {
                                rows_per_warp.saturating_mul(unroll_k).saturating_mul(words_per_sb)
                            }
                            crate::CodeWordSchedule::StreamingWord => {
                                rows_per_warp
                                    .saturating_mul(planes)
                                    .saturating_mul(vec_bytes.div_ceil(4))
                            }
                        };
                        let r_row_state = rows_per_warp.saturating_mul(6 + 2 * bias);
                        let est_regs = align_regs(
                            r_fixed
                                .saturating_add(r_words)
                                .saturating_add(r_row_state)
                                .saturating_add(8)
                                .saturating_add(epilogue_regs),
                        );
                        if est_regs > target.max_regs_per_thread {
                            continue;
                        }
                        let c_reg = target.max_regs_per_sm
                            / est_regs.saturating_mul(block_x).max(1);
                        let c_warp = max_warps_per_sm / w_cta;
                        let c_active = target.max_ctas_per_sm.min(c_reg).min(c_warp);
                        if c_active < min_ctas {
                            continue;
                        }
                        let active_warps_per_sm = c_active.saturating_mul(w_cta);
                        let bytes_per_lane = vec_bytes
                            .saturating_mul(unroll_k)
                            .saturating_mul(rows_per_warp)
                            .min(words_per_sb.saturating_mul(4).saturating_mul(rows_per_warp));
                        let b_flight = f64::from(active_warps_per_sm)
                            * f64::from(sg)
                            * f64::from(bytes_per_lane);
                        let eta_mlp = (b_flight / b_req_per_sm).min(1.0);
                        // Pure Little's Law effective weight bandwidth:
                        // `B_eff = stream_bw * eta_mlp * (b_w / (b_w + b_x / rows_per_warp))`.
                        let eff_bw_gb_s = physics.stream_bw_gb_s
                            * eta_mlp
                            * (b_w / (b_w + b_x / f64::from(rows_per_warp)));
                        let bw_key = (eff_bw_gb_s * 1_000.0).round() as i64;
                        // Pure physics tie-break on equal `B_eff`:
                        // 1. Wider legal `vec_bytes` (strictly fewer load instructions at identical bytes)
                        // 2. AM-GM balance between intra-CTA amortization (`1 / w_cta`: CTA launch
                        //    & per-CTA activation-fetch overhead) and inter-CTA SM concurrency
                        //    (`1 / c_active`: wave-tail & epilogue latency hiding):
                        //    minimizing `1 / w_cta + 1 / c_active` maximizes
                        //    `active_warps_per_sm / (w_cta + c_active)`.
                        // 3. Higher `active_warps_per_sm`
                        // 4. Higher `c_active` (finer grid wave granularity on exact harmonic tie)
                        // 5. `FullSubblockPreload` over `StreamingWord`
                        // 6. Higher `rows_per_warp`
                        let cta_balance = u64::from(active_warps_per_sm)
                            .saturating_mul(1024)
                            / u64::from(w_cta.saturating_add(c_active).max(1));
                        let key = (
                            bw_key,
                            vec_bytes,
                            cta_balance,
                            active_warps_per_sm,
                            c_active,
                            sched == crate::CodeWordSchedule::FullSubblockPreload,
                            rows_per_warp,
                        );

                        let geom = ContractionTileGeometry {
                            block_x,
                            rows_per_warp,
                            unroll_k,
                            vector_width_bytes: vec_bytes,
                            code_word_schedule: sched,
                            est_regs_per_thread: est_regs,
                            active_warps_per_sm,
                        };
                        if best.is_none_or(|(best_k, _)| key > best_k) {
                            best = Some((key, geom));
                        }
                    }
                }
            }
        }
    }

    best.map(|(_, g)| g)
}

#[cfg(test)]
mod wy_smem_tests {
    use super::*;
    use crate::{ExecutionMapping, ScheduledNode};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureExpr, StmtId, WorkDomainId};

    fn test_target(max_smem_bytes_per_cta: u32) -> TargetContext {
        TargetContext {
            name: "test-gpu".to_string(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta,
            max_smem_bytes_per_sm: max_smem_bytes_per_cta.saturating_mul(2),
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        }
    }

    fn wy_graph(chunk_size: u32, factorization: LinearRecurrenceFactorization) -> ScheduledGraph {
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::ChunkedWy {
                    stmts: vec![StmtId(1)],
                    chunk_size,
                    factorization,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        }
    }

    #[test]
    fn estimate_kernel_resources_charges_exact_single_owner_wy_smem() {
        let one = PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()));
        let target = test_target(48 * 1024);

        let diag = LinearRecurrenceFactorization::Diagonal {
            alpha: one.clone(),
            b: one.clone(),
        };
        let diag_budget =
            estimate_kernel_resources(&wy_graph(16, diag.clone()), [128, 1, 1], 1, None, &target)
                .expect("Diagonal ChunkedWy fits");
        assert_eq!(diag_budget.smem_bytes, 0);
        assert_eq!(wy_smem_bytes(&diag, 16, 128), 0);

        let rank1 = LinearRecurrenceFactorization::DiagonalPlusRank1 {
            alpha: one.clone(),
            u: one.clone(),
            w: one.clone(),
            v: one,
        };
        // 5 arrays * chunk_size(16) * block_threads(64) * 4 bytes = 20_480 B
        let rank1_budget =
            estimate_kernel_resources(&wy_graph(16, rank1.clone()), [64, 1, 1], 1, None, &target)
                .expect("DiagonalPlusRank1 ChunkedWy fits within 48 KiB");
        assert_eq!(rank1_budget.smem_bytes, 20 * 16 * 64);
        assert_eq!(rank1_budget.smem_bytes, wy_smem_bytes(&rank1, 16, 64));

        // 5 * 64 * 128 * 4 = 163_840 B > 48 KiB -> must be rejected cleanly before lowering.
        let err = estimate_kernel_resources(&wy_graph(64, rank1), [128, 1, 1], 1, None, &target)
            .expect_err("oversized DiagonalPlusRank1 WY SMEM must fail budget check");
        assert!(
            err.contains("exceeds per-CTA cap"),
            "expected SMEM cap error, got: {err}"
        );
    }

    #[test]
    fn as47_estimate_kernel_resources_accounts_for_cta_coop_reduce_smem() {
        use crate::{split_k_sum_merge, ExecutionMapping, ScheduledNode};

        let merge = split_k_sum_merge(SymExpr::Const(1), ValueResidency::Register, DType::F32);
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::PartitionedReduce {
                    stmts: vec![StmtId(1)],
                    merge,
                },
                mapping: ExecutionMapping::GpuSimt {
                    cta_axes: [0, 1, 2],
                    warp_axis: 0,
                    lane_axis: 1,
                },
                outputs: vec![],
            }],
        };

        let target = test_target(48 * 1024);
        // 128 threads / 32 subgroup = 4 warps => 4 * 4 = 16 bytes for `cta_coop_reduce_partials`.
        let budget_128 = estimate_kernel_resources(&graph, [128, 1, 1], 1, Some(32), &target)
            .expect("128-thread PartitionedReduce fits");
        assert_eq!(budget_128.smem_bytes, 16);
        assert_eq!(cta_coop_reduce_smem_bytes(128, 32), 16);

        // Single warp (32 threads) needs 0 bytes of cross-warp SMEM.
        let budget_32 = estimate_kernel_resources(&graph, [32, 1, 1], 1, Some(32), &target)
            .expect("32-thread PartitionedReduce fits");
        assert_eq!(budget_32.smem_bytes, 0);

        // Tight SMEM cap (8 bytes < 16 bytes required for 4 warps) must be rejected cleanly.
        let tight_target = test_target(8);
        let err = estimate_kernel_resources(&graph, [128, 1, 1], 1, Some(32), &tight_target)
            .expect_err("multi-warp PartitionedReduce exceeding SMEM cap must fail");
        assert!(
            err.contains("exceeds per-CTA cap"),
            "expected SMEM cap error, got: {err}"
        );
    }

    #[test]
    fn estimate_kernel_resources_accounts_for_mma16_warp_tile_reduce_smem() {
        use crate::{ExecutionMapping, ScheduledNode};
        use seismic_operand::{DecodePlacement, ExecutableOperandRecipe, OperandView, PackedFloat};

        let fmt = OperandFormat::from_registry_name("q4k@mma16")
            .expect("q4k@mma16 format must exist");
        let recipe = ExecutableOperandRecipe::try_new(
            fmt,
            OperandView::SwarPacked {
                bits: 4,
                magic_bias: 0x6400,
                target: PackedFloat::F16x2,
                needs_prmt: false,
            },
            None,
            DecodePlacement::InRegister,
            None,
            None,
            Vec::new(),
            false,
        )
        .expect("recipe for q4_0@mma16");
        let graph = ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::Contract {
                    stmts: Vec::new(),
                    recipes: vec![(TensorId(0), recipe)],
                    tile_m: 2,
                    tile_n: 32,
                    tile_k: 64,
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
                outputs: Vec::new(),
            }],
        };
        let target = test_target(32 * 1024);
        // 128 threads = 4 warps, base tile_m = 1 => 1 * 4 * 64 = 256 bytes.
        let budget =
            estimate_kernel_resources(&graph, [128, 1, 1], 1, Some(32), &target).unwrap();
        assert_eq!(budget.smem_bytes, 4 * 64);
        assert_eq!(
            budget.smem_bytes,
            mma16_warp_tile_reduce_smem_bytes(1, 128, 32)
        );
        // Multi-row MRW tile_m = 2 => 2 * 4 * 64 = 512 bytes.
        assert_eq!(mma16_warp_tile_reduce_smem_bytes(2, 128, 32), 512);
    }

    /// `mvrnb3 #3`: `plan_contraction` must preserve the target's advertised
    /// `supported_mmas` preference order on ties (earliest matching spec wins),
    /// e.g. Metal NAX `32x32x32` over fallback `8x8x8`.
    #[test]
    fn mvrnb3_3_plan_contraction_preserves_target_mma_preference_order() {
        let nax_f16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let simd_f16 = MmaSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let simd_bf16 = MmaSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mut target = test_target(32 * 1024);
        target.name = "metal-nax".to_string();
        target.supported_mmas = vec![nax_f16, nax_bf16, simd_f16, simd_bf16];

        let ref_physics = TargetPhysics::reference_for_tests();
        let q8_fmt = OperandFormat::from_registry_name("q8g32s@mma16").unwrap();
        let q8_plan = plan_contraction(
            64,
            &q8_fmt,
            ContractionRoofline::from_physics(&ref_physics, &q8_fmt),
            true,
            &target,
        )
        .expect("q8g32s@mma16 plan on metal-nax");
        match q8_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => assert_eq!(
                mma, nax_bf16,
                "mvrnb3 #3: quantized BF16 tie must pick earliest 32x32x32 NAX, not 8x8x8"
            ),
            other => panic!("expected MatrixUnit, got {other:?}"),
        }

        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        let f16_plan = plan_contraction(
            64,
            &f16_fmt,
            ContractionRoofline::from_physics(&ref_physics, &f16_fmt),
            true,
            &target,
        )
        .expect("dense f16 plan on metal-nax");
        match f16_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => assert_eq!(
                mma, nax_f16,
                "mvrnb3 #3: dense F16 tie must pick earliest 32x32x32 NAX, not 8x8x8"
            ),
            other => panic!("expected MatrixUnit, got {other:?}"),
        }
    }

    #[test]
    fn plan_contraction_rejects_narrow_acc_and_picks_f32_acc_in_radv_order() {
        let radv_f16_narrow = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F16,
            block_scaled: false,
        };
        let radv_f16_wide = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let radv_s8 = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let mut target = test_target(32 * 1024);
        target.name = "radv-gfx11".to_string();
        target.supported_mmas = vec![radv_f16_narrow, radv_f16_wide, radv_s8];

        let ref_physics = TargetPhysics::reference_for_tests();
        let f16_fmt = OperandFormat::from_registry_name("f16").unwrap();
        assert!(!format_matches_mma(&f16_fmt, radv_f16_narrow));
        assert!(format_matches_mma(&f16_fmt, radv_f16_wide));
        let f16_plan = plan_contraction(
            64,
            &f16_fmt,
            ContractionRoofline::from_physics(&ref_physics, &f16_fmt),
            true,
            &target,
        )
        .expect("dense f16 plan on radv-gfx11");
        match f16_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => assert_eq!(
                mma, radv_f16_wide,
                "dense F16 must skip narrow acc:F16 and select acc:F32"
            ),
            other => panic!("expected MatrixUnit, got {other:?}"),
        }

        let q8_fmt = OperandFormat::from_registry_name("q8g32s@rows16").unwrap();
        assert!(!format_matches_mma(&q8_fmt, radv_f16_narrow));
        assert!(format_matches_mma(&q8_fmt, radv_f16_wide));
        let q8_plan = plan_contraction(
            64,
            &q8_fmt,
            ContractionRoofline::from_physics(&ref_physics, &q8_fmt),
            true,
            &target,
        )
        .expect("q8g32s@rows16 plan on radv-gfx11");
        match q8_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => assert_eq!(
                mma, radv_f16_wide,
                "quantized q8g32s@rows16 on opaque-layout RADV must skip narrow acc:F16 and prefer register-accumulated F16->F32 WMMA over SMEM-staged S8 fold"
            ),
            other => panic!("expected MatrixUnit, got {other:?}"),
        }
        // Without S8 MMA advertised, q8g32s@rows16 skips narrow acc:F16 and selects acc:F32.
        let mut f16_only_target = target.clone();
        f16_only_target.supported_mmas = vec![radv_f16_narrow, radv_f16_wide];
        let q8_f16_plan = plan_contraction(
            64,
            &q8_fmt,
            ContractionRoofline::from_physics(&ref_physics, &q8_fmt),
            true,
            &f16_only_target,
        )
        .expect("q8g32s@rows16 f16-only plan on radv-gfx11");
        match q8_f16_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => assert_eq!(
                mma, radv_f16_wide,
                "quantized q8g32s@rows16 must skip narrow acc:F16 and select acc:F32"
            ),
            other => panic!("expected MatrixUnit, got {other:?}"),
        }
    }

    #[test]
    fn plan_contraction_enforces_exact_mma_register_fit_on_sm121_and_tight_rf() {
        let mma_bf16 = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let mma_s8 = MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let sm121 = TargetContext {
            name: "cuda-sm121".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 32,
            max_smem_bytes_per_cta: 101_376,
            max_smem_bytes_per_sm: 101_376,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![mma_s8, mma_bf16],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let phys = super::tests::test_physics(16.0, 273.0);

        for fmt_name in ["q4k@mma16", "q6k@mma16", "q8g32s@mma16"] {
            let fmt = OperandFormat::from_registry_name(fmt_name).unwrap();
            let plan = plan_contraction(
                512,
                &fmt,
                ContractionRoofline::from_physics(&phys, &fmt),
                true,
                &sm121,
            )
            .unwrap_or_else(|e| panic!("{fmt_name} plan on sm_121 failed: {e}"));
            match plan.strategy {
                ContractionStrategy::MatrixUnit {
                    mma,
                    tile_m,
                    tile_n,
                    tile_k,
                    ..
                } => {
                    if mma.a != MmaElem::S8 {
                        assert_eq!(
                            tile_k, 64,
                            "{fmt_name} Mma16 must keep physical 64-K tile width (not 256-elem superblock)"
                        );
                    }
                    let regs = mma_tile_regs_per_thread(
                        tile_m,
                        tile_n,
                        1,
                        4,
                        mma,
                        32,
                        2,
                        2,
                        if mma.a == MmaElem::S8 { 2 } else { 1 },
                        48,
                        &sm121,
                    );
                    assert!(
                        regs <= sm121.max_regs_per_thread,
                        "{fmt_name} on sm_121: tile ({tile_m}x{tile_n}x{tile_k}) requires {regs} regs > {}",
                        sm121.max_regs_per_thread
                    );
                }
                other => panic!("{fmt_name}: expected MatrixUnit, got {other:?}"),
            }
        }

        // Tighter RF (e.g. 96 regs/thread) must clamp tile_m strictly below spill ceiling.
        let mut tight_rf = sm121.clone();
        tight_rf.max_regs_per_thread = 96;
        let q4k = OperandFormat::from_registry_name("q4k@mma16").unwrap();
        let tight_plan = plan_contraction(
            512,
            &q4k,
            ContractionRoofline::from_physics(&phys, &q4k),
            true,
            &tight_rf,
        )
        .expect("q4k@mma16 plan on tight RF");
        match tight_plan.strategy {
            ContractionStrategy::MatrixUnit {
                mma,
                tile_m,
                tile_n,
                ..
            } => {
                let regs = mma_tile_regs_per_thread(tile_m, tile_n, 1, 4, mma, 32, 2, 2, 1, 48, &tight_rf);
                assert!(
                    regs <= tight_rf.max_regs_per_thread,
                    "tight RF tile ({tile_m}x{tile_n}) requires {regs} regs > {}",
                    tight_rf.max_regs_per_thread
                );
                assert!(
                    tile_m <= 64,
                    "tight 96-reg RF must cap tile_m to avoid spills, got {tile_m}"
                );
            }
            other => panic!("expected MatrixUnit, got {other:?}"),
        }
    }

    #[test]
    fn solve_contraction_tile_geometry_enforces_rdna3_max_subgroup_size_64() {
        let rdna3 = TargetContext {
            name: "vulkan-rdna3".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65536,
            max_smem_bytes_per_sm: 65536,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let phys = super::tests::test_physics(32.0, 500.0);
        let fmt = ContractionFormatGeometry {
            words_per_subblock: 4,
            num_code_planes: 1,
            has_bias: false,
            weight_bytes_per_subblock: 36,
            x_bytes_per_subblock: 64,
            proven_align_bytes: 16,
        };
        let sol = solve_contraction_tile_geometry(fmt, 0, 1, Some(256), &rdna3, &phys)
            .expect("RDNA3 contraction tile geometry must succeed");
        assert!(
            sol.block_x >= 64 && sol.block_x % 64 == 0,
            "RDNA3 [32, 64] must emit block_x multiple of max_subgroup_size=64, got {}",
            sol.block_x
        );
        // A cap of 32 cannot satisfy max_subgroup_size=64 -> must return None.
        assert!(
            solve_contraction_tile_geometry(fmt, 0, 1, Some(32), &rdna3, &phys).is_none(),
            "RDNA3 [32, 64] must reject max_block_x=32 < max_subgroup_size=64"
        );
    }

    #[test]
    fn estimate_block_register_breakdown_is_linear_in_deeply_nested_for_loops() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{ControlScopeId, PureBinaryOp, PureExpr, StmtId, SymExpr, WorkDomainId};

        let make_block = |id: u32, stmts: Vec<(StmtId, Stmt)>| Block {
            scope: ControlScopeId(id),
            domain: WorkDomainId(id),
            params: Vec::new(),
            stmts,
            yields: Vec::new(),
            local_scratches: Vec::new(),
        };

        let outer_val = ValId(0);
        let mut inner = make_block(
            100,
            vec![(
                StmtId(100),
                Stmt::Let {
                    dst: ValId(100),
                    dtype: DType::F32,
                    expr: PureExpr::Binary {
                        op: PureBinaryOp::Add,
                        lhs: Box::new(PureExpr::Val(outer_val)),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(1.0f32.to_bits()))),
                        dtype: DType::F32,
                    },
                },
            )],
        );
        // 16-deep nested For loops: old 2-pass recursion would take 2^16 = 65536 visits;
        // O(N) loop-transfer summary completes in microseconds!
        for depth in 0..16u32 {
            let carry = ValId(1 + depth);
            inner = make_block(
                1 + depth,
                vec![(
                    StmtId(1 + depth),
                    Stmt::For {
                        domain: WorkDomainId(1 + depth),
                        axis: AxisId(depth),
                        start: SymExpr::Const(0),
                        end: SymExpr::Const(4),
                        step: SymExpr::Const(1),
                        parallel: false,
                        carries: vec![(
                            carry,
                            DType::F32,
                            PureExpr::Const(ReferenceScalar::F32(0.0f32.to_bits())),
                            PureExpr::Val(carry),
                        )],
                        body: inner,
                    },
                )],
            );
        }
        let root = make_block(
            0,
            vec![
                (
                    StmtId(0),
                    Stmt::Load {
                        dst: outer_val,
                        tensor: TensorId(0),
                        indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                        dtype: DType::F32,
                        scope: ControlScopeId(0),
                        component: None,
                    },
                ),
                inner.stmts.into_iter().next().unwrap(),
            ],
        );
        let t0 = std::time::Instant::now();
        let breakdown = estimate_block_register_breakdown(&root);
        let elapsed = t0.elapsed();
        assert!(
            elapsed.as_millis() < 200,
            "16-deep nested For liveness must be O(N), took {elapsed:?}"
        );
        // `outer_val` is live across all 16 nested loops (1 temp VGPR) plus 16 carries.
        assert!(
            breakdown.temp_scratch_regs >= 1,
            "outer_val must be counted as live across loops"
        );
        assert_eq!(breakdown.persistent_acc_regs, 16);
    }

    #[test]
    fn plan_contraction_physics_prefers_f16_wmma_on_rdna3_vulkan_and_s8_on_cuda_sm120() {
        let q8 = OperandFormat::from_registry_name("q8g32s@rows16").expect("q8g32s@rows16");
        let roof = ContractionRoofline {
            simt_peak_tflops: 10.0,
            peak_bandwidth_gb_s: 500.0,
            weight_bytes_per_elem: 1.0625,
        };

        // 1. AMD RDNA3 Vulkan: opaque-layout S8 CoopMat (`16×16×16` / `16×16×32`,
        //    `s32_fold_in_registers = false`) incurs 16 B/elem SMEM accumulator round-trip
        //    + 2 subgroup barriers per 32-element group, so F16 WMMA wins purely on I/O cost.
        let vk_f16 = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let vk_s8 = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let rdna3 = TargetContext {
            name: "vulkan-rdna3".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 65_536,
            max_smem_bytes_per_sm: 65_536,
            max_regs_per_thread: 256,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 64],
            supported_mmas: vec![vk_s8, vk_f16],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65_535, 65_535, 65_535]),
        };
        let vk_plan = plan_contraction(128, &q8, roof, true, &rdna3).expect("rdna3 plan");
        match vk_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => {
                assert_eq!(
                    mma, vk_f16,
                    "RDNA3 Vulkan (s32_fold_in_registers=false) must select F16xF16->F32 WMMA, got {mma:?}"
                );
            }
            other => panic!("expected MatrixUnit on RDNA3, got {other:?}"),
        }

        // 2. CUDA sm_120: register-folded S8 MMA (`16×8×32`, `s32_fold_in_registers = true`)
        //    has 0 accumulator SMEM traffic and 0 fold barriers, beating F16 (`16×8×16`) by ~2×.
        let cuda_f16 = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let cuda_s8 = MmaSpec {
            m: 16,
            n: 8,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let sm120 = TargetContext {
            name: "cuda-sm120".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 98_304,
            max_smem_bytes_per_sm: 98_304,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![cuda_f16, cuda_s8],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: Some([u32::MAX, 65_535, 65_535]),
        };
        let cuda_plan = plan_contraction(128, &q8, roof, true, &sm120).expect("sm120 plan");
        match cuda_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => {
                assert_eq!(
                    mma, cuda_s8,
                    "CUDA sm_120 (s32_fold_in_registers=true) must select S8xS8->S32 MMA, got {mma:?}"
                );
            }
            other => panic!("expected MatrixUnit on sm_120, got {other:?}"),
        }

        // 3. `mz5tq3 #2` (Vulkan): even if Vulkan advertises a `16×8×32` S8 CoopMat,
        //    `plan_contraction_for_backend(..., Some(Vulkan))` knows Vulkan cannot
        //    fold S32 in registers and prices the 16 B/elem SMEM round-trip, selecting BF16.
        let cuda_bf16 = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let vk_16x8 = TargetContext {
            supported_mmas: vec![cuda_s8, cuda_bf16],
            ..rdna3.clone()
        };
        let vk_16x8_plan = plan_contraction_for_backend(
            128,
            &q8,
            roof,
            true,
            &vk_16x8,
            Some(BackendTarget::Vulkan {
                subgroup_size: 32,
                has_coop_mat: true,
                has_int8_coop_mat: true,
                has_int_dot: true,
                has_bf16: true,
            }),
        )
        .expect("vulkan 16x8x32 plan");
        match vk_16x8_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => {
                assert_eq!(
                    mma, cuda_bf16,
                    "Vulkan with 16x8x32 S8 CoopMat must still select BF16 WMMA, got {mma:?}"
                );
            }
            other => panic!("expected MatrixUnit on vulkan 16x8x32, got {other:?}"),
        }

        // 4. `mz5tq3 #2` (register-tight Metal NAX): when `max_regs_per_sm` cannot fit
        //    register-folded S32+F32 accumulators for `32×32×32` S8 NAX, `driver/pipeline.rs`
        //    offloads to shared fold, so the planner must charge the SMEM round-trip and
        //    prefer BF16 NAX (`32×32×16`) over shared-folded S8 NAX.
        let nax_s8 = MmaSpec {
            m: 32,
            n: 32,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let nax_bf16 = MmaSpec {
            m: 32,
            n: 32,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let tight_metal = TargetContext {
            name: "metal-nax-tight".into(),
            max_threads_per_cta: 1024,
            max_ctas_per_sm: 16,
            max_smem_bytes_per_cta: 32_768,
            max_smem_bytes_per_sm: 32_768,
            max_regs_per_thread: 96,
            max_regs_per_sm: 2_048,
            reg_alloc_granularity: 8,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![nax_s8, nax_bf16],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let metal_plan = plan_contraction_for_backend(
            128,
            &q8,
            roof,
            true,
            &tight_metal,
            Some(BackendTarget::Metal {
                gpu_family: 10,
                has_bf16: true,
                has_simdgroup_matrix: true,
                has_nax_int8: true,
            }),
        )
        .expect("tight metal nax plan");
        match metal_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => {
                assert_eq!(
                    mma, nax_bf16,
                    "register-tight Metal NAX must price shared-folded S8 honestly and select BF16, got {mma:?}"
                );
            }
            other => panic!("expected MatrixUnit on tight Metal NAX, got {other:?}"),
        }

        // 5. `mz5tq3 #2` (logical `group_elems = 16` vs issued padded `K = 32`):
        //    For `q6k` (`group_elems = 16`), staging at `K = 32` S8 MMA moves 32 B/row
        //    through SMEM for only 16 useful multiplies (plus per-group scale traffic),
        //    which is strictly more expensive per useful multiply than `K = 16` BF16 MMA
        //    (32 B/row with 0 scale traffic).
        let q6k = OperandFormat::from_registry_name("q6k").expect("q6k");
        let sm120_bf16 = TargetContext {
            supported_mmas: vec![cuda_bf16, cuda_s8],
            ..sm120.clone()
        };
        let q6k_plan = plan_contraction_for_backend(
            128,
            &q6k,
            roof,
            true,
            &sm120_bf16,
            Some(BackendTarget::Cuda {
                sm_arch: 120,
                has_nvfp4_mma: true,
                has_dp4a: true,
                has_bf16: true,
            }),
        )
        .expect("q6k sm120 plan");
        match q6k_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => {
                assert_eq!(
                    mma, cuda_bf16,
                    "q6k (group_elems=16) must not credit S8 K=32 padding with 32 multiplies; BF16 K=16 must win, got {mma:?}"
                );
            }
            other => panic!("expected MatrixUnit for q6k on sm120, got {other:?}"),
        }
    }

    #[test]
    fn mksg48_shared_mma_traffic_symmetric_dense_ab_and_f32_source_a() {
        // 1. Identically staged dense F16/BF16 A and B must be priced symmetrically:
        //    2 B global read + 2 B SMEM write + 2 B SMEM read = 6 B/elem for both A and B.
        let staged_16x64 = mma_tile_io_per_mul_x1024(MmaTileTrafficParams {
            tile_m: 16,
            tile_n: 64,
            tile_k: 32,
            a_smem_bytes: 2,
            b_smem_bytes: 2,
            a_src_elem_bytes: Some(2),
            b_src_elem_bytes: Some(2),
            a_direct_load: false,
            b_direct_load: false,
            b_is_dense: true,
            s8_fold: None,
        });
        let staged_64x16 = mma_tile_io_per_mul_x1024(MmaTileTrafficParams {
            tile_m: 64,
            tile_n: 16,
            tile_k: 32,
            a_smem_bytes: 2,
            b_smem_bytes: 2,
            a_src_elem_bytes: Some(2),
            b_src_elem_bytes: Some(2),
            a_direct_load: false,
            b_direct_load: false,
            b_is_dense: true,
            s8_fold: None,
        });
        // Exact value: ((16 + 64) * 32 * 6) * 1024 / (16 * 64 * 32) = 80 * 6 * 1024 / 1024 = 480.
        assert_eq!(staged_16x64, 480);
        assert_eq!(
            staged_16x64, staged_64x16,
            "staged dense F16 A and B must be priced symmetrically (6 B/elem each)"
        );

        // 2. Direct-loaded dense F16 A and B (no SMEM staging): 2 B/elem each, symmetric.
        let direct_16x64 = mma_tile_io_per_mul_x1024(MmaTileTrafficParams {
            tile_m: 16,
            tile_n: 64,
            tile_k: 32,
            a_smem_bytes: 2,
            b_smem_bytes: 2,
            a_src_elem_bytes: Some(2),
            b_src_elem_bytes: Some(2),
            a_direct_load: true,
            b_direct_load: true,
            b_is_dense: true,
            s8_fold: None,
        });
        let direct_64x16 = mma_tile_io_per_mul_x1024(MmaTileTrafficParams {
            tile_m: 64,
            tile_n: 16,
            tile_k: 32,
            a_smem_bytes: 2,
            b_smem_bytes: 2,
            a_src_elem_bytes: Some(2),
            b_src_elem_bytes: Some(2),
            a_direct_load: true,
            b_direct_load: true,
            b_is_dense: true,
            s8_fold: None,
        });
        assert_eq!(direct_16x64, 160);
        assert_eq!(
            direct_16x64, direct_64x16,
            "direct-loaded dense F16 A and B must be priced symmetrically (2 B/elem each)"
        );

        // 3. S8 group fold with F32 source A (4 B/elem) vs F16 source A (2 B/elem):
        //    true 4-byte source A must cost strictly more than 2-byte source A.
        let s8_f16_src = mma_tile_io_per_mul_x1024(MmaTileTrafficParams {
            tile_m: 16,
            tile_n: 8,
            tile_k: 32,
            a_smem_bytes: 1,
            b_smem_bytes: 1,
            a_src_elem_bytes: Some(2),
            b_src_elem_bytes: None,
            a_direct_load: false,
            b_direct_load: false,
            b_is_dense: false,
            s8_fold: Some(S8FoldTrafficParams {
                useful_k: 32,
                single_pass_subwarp_a: true,
                has_min_bias: false,
                s32_fold_in_registers: true,
                prequant_a_hoisted: false,
            }),
        });
        let s8_f32_src = mma_tile_io_per_mul_x1024(MmaTileTrafficParams {
            tile_m: 16,
            tile_n: 8,
            tile_k: 32,
            a_smem_bytes: 1,
            b_smem_bytes: 1,
            a_src_elem_bytes: Some(4),
            b_src_elem_bytes: None,
            a_direct_load: false,
            b_direct_load: false,
            b_is_dense: false,
            s8_fold: Some(S8FoldTrafficParams {
                useful_k: 32,
                single_pass_subwarp_a: true,
                has_min_bias: false,
                s32_fold_in_registers: true,
                prequant_a_hoisted: false,
            }),
        });
        // Difference: +2 B/elem on A = +2 * 16 * 32 * 1024 / (16 * 8 * 32) = +256 (1/1024 B/mul).
        assert_eq!(
            s8_f32_src - s8_f16_src,
            256,
            "S8 group fold must bill true 4-byte F32 source A vs 2-byte F16 source A"
        );
    }

    #[test]
    fn p3_radv_s8_coopmat_unblocked_with_prequant_a_hoisted() {
        let radv_f16_wide = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let radv_s8_k32 = MmaSpec {
            m: 16,
            n: 16,
            k: 32,
            a: MmaElem::S8,
            b: MmaElem::S8,
            acc: MmaElem::S32,
            block_scaled: false,
        };
        let mut target = test_target(64 * 1024);
        target.name = "radv-gfx11".to_string();
        target.supported_mmas = vec![radv_f16_wide, radv_s8_k32];
        let ref_physics = TargetPhysics::reference_for_tests();
        let q8_fmt = OperandFormat::from_registry_name("q8g32s@rows16").unwrap();

        let prequant_plan = plan_contraction_for_backend_with_prequant(
            64,
            &q8_fmt,
            ContractionRoofline::from_physics(&ref_physics, &q8_fmt),
            true,
            &target,
            None,
            Some(seismic_lang::types::DType::F16),
            true,
        )
        .expect("pre-quantized q8g32s plan on radv-gfx11");
        match prequant_plan.strategy {
            ContractionStrategy::MatrixUnit { mma, .. } => assert_eq!(
                mma, radv_s8_k32,
                "P3: with hoisted pre-quantized S8 A, RADV 16x16x32 S8->S32 CoopMat must beat F16->F32 WMMA"
            ),
            other => panic!("expected MatrixUnit, got {other:?}"),
        }
    }
}
