//! Analytical resource estimation, per-tensor physical byte traffic,
//! whole-step `StepGraph` protocol placement (`InDispatch` vs `SplitAtPublication`),
//! and exact bounded-treewidth DP (`O(N_ops * K^{w+1})`).

use std::collections::{HashMap, HashSet};

mod cache;
mod decision;
pub(crate) mod formation_floor;
pub use formation_floor::{FormationBounds, FormationFloor, FormedCeiling};
mod issue;
pub mod makespan;
pub use issue::{ExecutionUtilization, GpuFma};
pub(crate) use decision::{Axis as MinimumAxis, Choices as MinimumChoices, DecisionFold, PlanCoordinate, Paths};
pub use decision::{Decision, DecisionOutcome, PlanMinima, PlanObligation, PlanObservation, PlanRange};
mod service_order;
pub use service_order::{LaunchExpression, ServiceOrder, ServiceOrderProof};
use service_order::ThroughputTerm;

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::registry::{Layout, RepresentationKind};
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, LoopProgram, PureExpr, RegionParam, RegionValue, Stmt, SymExpr, TensorDecl,
    TensorId, TensorRole, ValId,
};
#[cfg(test)]
use seismic_operand::recipe::MatrixAtomScope;
use seismic_operand::recipe::{
    MatrixLayoutTransparency,
};
#[cfg(test)]
use seismic_operand::{CpuArchKind, recipe::SubgroupContract};
use seismic_operand::{
    CodeSemantics, CpuScalarOp, DecodePlacement, DevicePhysics, DeviceSpec, DialectVersionFloor,
    DispatchEstimatorOrigin, ExecutionPhysics, GpuUniversalScalarOp, MatrixAtomSpec, MatrixElem,
    OperandFormat, ReadCost, ScaleLayout,
};

use crate::{
    check_resource_budget, BoundTensorView,
    LinearRecurrenceFactorization, ResourceBudget,
    ScheduledGraph, ScheduledNode, ScheduledNodeKind, TensorTraffic,
    ValueResidency,
};

#[cfg(any(test, feature = "test-fixtures"))]
use crate::{
    CompiledArtifact, DispatchGrid, PlanBuilder, PlanOptimality, ProtocolNode, StepEdgeKind,
    StepNodeId,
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

/// Single-owner predicate for whether `lower_contract_mma16_warp_tile` needs
/// cross-warp SMEM + 1 CTA barrier (`mma16_tile_reduce`) vs pure intra-subgroup
/// warp shuffles (0 SMEM, 0 CTA barriers).
///
/// When `warps_per_tile == 1` (`block_threads / 32 == tile_n / 16`) and either
/// `row_layout` is `Contiguous` or there is only one 16-row tile per CTA, every
/// output row owned by a subgroup lives inside that same subgroup's registers,
/// so no cross-warp SMEM or CTA barrier is required.
pub fn mma16_warp_tile_reduce_needs_smem(
    tile_n: u32,
    block_threads: u32,
    row_layout: crate::WarpRowLayout,
) -> bool {
    let tiles_per_cta = (tile_n / 16).max(1);
    let warps_per_cta = (block_threads / 32).max(1);
    let warps_per_tile = (warps_per_cta / tiles_per_cta).max(1);
    warps_per_tile > 1
        || (tiles_per_cta > 1 && !matches!(row_layout, crate::WarpRowLayout::Contiguous))
}

/// Single-owner predicate governing whether a `ContractMultiRowWarp` launch
/// lowers through `lower_contract_mma16_warp_tile` (allocating
/// `mma16_tile_reduce` SMEM and emitting 1 CTA barrier iff
/// [`mma16_warp_tile_reduce_needs_smem`] holds; 0 SMEM and 0 CTA barriers when
/// `warps_per_tile == 1`).
///
/// Consumed identically by `contract_map.rs` (SMEM layout, workgroup traffic,
/// dynamic barrier count) and `contract_quantized.rs` (codegen dispatch) so
/// schedule and emitted code can never diverge.
pub fn uses_mma16_warp_tile_reduce(
    rhs_fmt: &seismic_operand::OperandFormat,
    subgroup_size: u32,
    tile_n: u32,
    block_threads: u32,
    column_strided: bool,
    w_row_base_aligned_16b: bool,
) -> bool {
    if column_strided || !w_row_base_aligned_16b {
        return false;
    }
    let seismic_lang::registry::RepresentationKind::PackedRows(row_layout) = rhs_fmt.kind() else {
        return false;
    };
    let Some(planes) = rhs_fmt.planes() else {
        return false;
    };
    let group_elems = planes.group_elems;
    let elems_per_block = rhs_fmt.elems_per_block();
    if row_layout.layout != seismic_lang::registry::Layout::Mma16
        || !matches!(subgroup_size, 32 | 64)
        || tile_n < 16
        || tile_n % 16 != 0
        || block_threads < 32
        || block_threads % 32 != 0
        || (block_threads / 32) % (tile_n / 16) != 0
        || !((block_threads / 32) / (tile_n / 16)).is_power_of_two()
        || group_elems > 32
        || group_elems % 16 != 0
        || (elems_per_block % 64 != 0 && 64 % elems_per_block != 0)
    {
        return false;
    }
    let mut has_code = false;
    let mut code_count = 0usize;
    let mut first_bits = 0u32;
    for p in &row_layout.planes {
        if let seismic_lang::registry::RowPlaneContent::Codes { bits, .. } = p.content {
            if !matches!(bits, 1 | 2 | 4 | 8) {
                return false;
            }
            if !has_code {
                first_bits = bits;
            }
            has_code = true;
            code_count += 1;
        }
    }
    has_code && (!row_layout.fp4_mma || (code_count == 1 && first_bits == 4))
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

/// 16-byte-aligned SMEM reservation for CTA-cooperative warp reduction
/// partials (`cta_coop_reduce_partials`), derived directly from
/// [`crate::CoopReductionDomain::for_block`] so subsequent 16B-aligned
/// `dag_scratch_smem` allocations can never overflow the CTA SMEM ceiling via
/// alignment padding.
pub fn aligned_cta_coop_reduce_smem_bytes(block_threads: u32, subgroup_size: u32) -> u32 {
    let raw = crate::CoopReductionDomain::for_block(block_threads, subgroup_size).smem_bytes;
    if raw == 0 {
        0
    } else {
        raw.next_multiple_of(16)
    }
}

/// Incremental 16-byte-aligned CTA-coop reduction SMEM bytes required on top of
/// [`estimate_kernel_resources`] when a launch enables
/// [`crate::CoopReductionDomain::for_block`], without double-counting
/// `PartitionedReduce` coop bytes already priced by `estimate_kernel_resources`.
pub fn extra_cta_coop_reduce_smem_bytes(
    graph: &ScheduledGraph,
    block_threads: u32,
    subgroup_size: u32,
) -> u32 {
    let total = aligned_cta_coop_reduce_smem_bytes(block_threads, subgroup_size);
    if total == 0 {
        return 0;
    }
    let already_counted = if graph
        .nodes
        .iter()
        .any(|n| matches!(n.kind, ScheduledNodeKind::PartitionedReduce { .. }))
    {
        cta_coop_reduce_smem_bytes(block_threads, subgroup_size)
    } else {
        0
    };
    total.saturating_sub(already_counted)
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

const fn mma_elem_bits(elem: MatrixElem) -> u32 {
    match elem {
        MatrixElem::NvFp4 | MatrixElem::MxFp4 => 4,
        MatrixElem::S8
        | MatrixElem::U8
        | MatrixElem::MxFp8
        | MatrixElem::F8E4M3
        | MatrixElem::F8E5M2 => 8,
        MatrixElem::F16 | MatrixElem::BF16 => 16,
        MatrixElem::TF32 | MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => 32,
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

/// Per-operand register cost for a non-MMA streaming K-loop step (single owner
/// shared by `estimate_node_register_breakdown` and `plan_contraction_typed`).
fn streaming_operand_temp_regs(fmt: &OperandFormat, sg: u32) -> u32 {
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
    frag_regs.saturating_add(scale_regs)
}

/// Single-owner shared addressing register count for an
/// `ExactOrderedParallelOut` node with `num_axes` parallel output axes.
const fn exact_ordered_shared_addr_regs(num_axes: u32) -> u32 {
    num_axes.saturating_mul(2).saturating_add(4)
}

/// Single-owner shared addressing register count for a `Contract` node with
/// `num_recipes` operand recipes (2 VGPRs per 64-bit operand base pointer +
/// 2 for output pointer + 2 for CTA/K coords).
const fn contract_shared_addr_regs(num_recipes: u32) -> u32 {
    num_recipes.saturating_mul(2).saturating_add(4)
}

/// Per-thread transient scratch registers for a 2-operand non-MMA
/// [`ContractionStrategy::StreamingVector`] contraction (1 dense activation
/// fragment reg + `streaming_operand_temp_regs(weight)`).
fn streaming_vector_temp_regs(weight_fmt: &OperandFormat, sg: u32) -> u32 {
    1u32.saturating_add(streaming_operand_temp_regs(weight_fmt, sg.max(1)))
}

/// Minimum non-accumulator registers per thread required by a 2-operand
/// non-MMA [`ContractionStrategy::StreamingVector`] contraction under
/// [`estimate_node_register_breakdown`].
pub fn streaming_vector_non_acc_regs(weight_fmt: &OperandFormat, sg: u32) -> u32 {
    contract_shared_addr_regs(2).saturating_add(streaming_vector_temp_regs(weight_fmt, sg))
}

/// Maximum `temp_scratch_regs` assigned to an `ExactOrderedParallelOut` node by
/// [`estimate_node_register_breakdown`]. Shared with [`plan_contraction_typed`]
/// so `StreamingVector::row_tile` reserves exact worst-case fused-epilogue
/// register headroom by construction.
const MAX_EXACT_ORDERED_TEMP_REGS: u32 = 32;

/// Maximum parallel output rank of a fused `ExactOrderedParallelOut` epilogue
/// (`<= 3D`, e.g. rank-2 `(row, col)` or rank-3 `(row, lane, col)`).
const MAX_EXACT_ORDERED_EPILOGUE_AXES: u32 = 3;

/// Worst-case non-accumulator registers per thread for a 2-operand
/// [`ContractionStrategy::StreamingVector`] contraction fused with any `<= 3D`
/// `ExactOrderedParallelOut` epilogue under [`estimate_graph_register_breakdown`].
pub fn streaming_vector_fused_non_acc_regs(weight_fmt: &OperandFormat, sg: u32) -> u32 {
    let shared_addr = exact_ordered_shared_addr_regs(MAX_EXACT_ORDERED_EPILOGUE_AXES)
        .max(contract_shared_addr_regs(2));
    let temp = streaming_vector_temp_regs(weight_fmt, sg).max(MAX_EXACT_ORDERED_TEMP_REGS);
    shared_addr.saturating_add(temp)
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
            let shared_addr_regs = exact_ordered_shared_addr_regs(parallel_output_axes.len() as u32);
            let persistent_acc_regs = 1;
            let temp_scratch_regs = (stmts.len() as u32).clamp(1, MAX_EXACT_ORDERED_TEMP_REGS);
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
            let shared_addr_regs = contract_shared_addr_regs(recipes.len() as u32);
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
                    temp_scratch_regs =
                        temp_scratch_regs.saturating_add(streaming_operand_temp_regs(fmt, sg));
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
        ScheduledNodeKind::MatrixChunkedWy { spec } => {
            let tile = &spec.phases.tile;
            let s_regs = tile.bv.saturating_mul(tile.cols_per_thread());
            RegisterBreakdown {
                shared_addr_regs: 12,
                persistent_acc_regs: s_regs,
                temp_scratch_regs: 12,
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
/// every limit in `DeviceSpec`:
/// - `max_threads_per_workgroup`
/// - `max_workgroups_per_cu` and `min_ctas_per_sm`
/// - `capabilities().subgroup`
/// - per-CTA and per-SM shared memory capacity
/// - `reg_alloc_granularity`-aligned VGPRs vs `max_regs_per_thread` and per-SM register pool.
fn contract_node_operand_tile_smem_bytes(
    recipes: &[(TensorId, seismic_operand::ExecutableOperandRecipe)],
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u8,
    use_cp_async: bool,
) -> u32 {
    let stage_count = stages.max(1) as u32;
    let mut tile_smem: u32 = 0;
    for (idx, (_, recipe)) in recipes.iter().enumerate() {
        let fmt = recipe.format();
        let elems_per_block = fmt.elems_per_block().max(1);
        let bytes_per_block = fmt.bytes_per_block();
        let tile_elems = if idx == 0 {
            tile_m.saturating_mul(tile_k)
        } else {
            tile_n.saturating_mul(tile_k)
        };
        let operand_bytes = tile_elems
            .div_ceil(elems_per_block)
            .saturating_mul(bytes_per_block);
        let inreg_mma_operand =
            recipe.mma().is_some() && recipe.placement() == DecodePlacement::InRegister;
        if (!inreg_mma_operand && use_cp_async)
            || matches!(
                recipe.placement(),
                DecodePlacement::SharedTile | DecodePlacement::ProducerWarp
            )
        {
            tile_smem = tile_smem.saturating_add(operand_bytes);
        }
    }
    tile_smem.saturating_mul(stage_count)
}

fn contract_node_smem_bytes(
    recipes: &[(TensorId, seismic_operand::ExecutableOperandRecipe)],
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    stages: u8,
    use_cp_async: bool,
    block_threads: u32,
    subgroup_size: u32,
) -> u32 {
    let mut smem = contract_node_operand_tile_smem_bytes(
        recipes,
        tile_m,
        tile_n,
        tile_k,
        stages,
        use_cp_async,
    );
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
        smem = smem.saturating_add(mma16_warp_tile_reduce_smem_bytes(
            1,
            block_threads,
            subgroup_size,
        ));
    }
    smem
}

/// Estimate the operand tile-staging shared memory bytes owned specifically by
/// `Contract` nodes in `graph`, excluding both fused non-contraction stages
/// (such as RMSNorm `PartitionedReduce` reduction buffers or `ChunkedWy` state)
/// and legitimate `PackedRows(Mma16)` cross-warp combine scratch
/// (`mma16_warp_tile_reduce_smem_bytes`), which is required by register-only
/// `StreamingVector` contractions on `mma16` packed weights.
pub fn estimate_contraction_smem_bytes(
    graph: &ScheduledGraph,
    _block_threads: u32,
    _subgroup_size: u32,
) -> u32 {
    let mut smem: u32 = 0;
    for node in &graph.nodes {
        if let ScheduledNodeKind::Contract {
            recipes,
            tile_m,
            tile_n,
            tile_k,
            stages,
            use_cp_async,
            ..
        } = &node.kind
        {
            smem = smem.saturating_add(contract_node_operand_tile_smem_bytes(
                recipes,
                *tile_m,
                *tile_n,
                *tile_k,
                *stages,
                *use_cp_async,
            ));
        }
    }
    smem
}

pub fn estimate_kernel_resources(
    graph: &ScheduledGraph,
    block: [u32; 3],
    min_ctas_per_sm: u32,
    required_subgroup_size: Option<u32>,
    target: &DeviceSpec,
) -> Result<ResourceBudget, String> {
    let block_threads = block[0].saturating_mul(block[1]).saturating_mul(block[2]);
    if block_threads == 0 {
        return Err("block_threads must be non-zero".to_string());
    }

    let mut smem_bytes: u32 = 0;
    let mut has_cta_coop_reduce = false;
    let subgroup_size = required_subgroup_size
        .unwrap_or_else(|| target.capabilities().subgroup.fixed_width_or_scalar());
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
                smem_bytes = smem_bytes.saturating_add(contract_node_smem_bytes(
                    recipes,
                    *tile_m,
                    *tile_n,
                    *tile_k,
                    *stages,
                    *use_cp_async,
                    block_threads,
                    subgroup_size,
                ));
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
            ScheduledNodeKind::MatrixChunkedWy { spec } => {
                smem_bytes = smem_bytes.max(spec.phases.smem_bytes);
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

    // Store raw addressable per-thread demand in `ResourceBudget::regs_per_thread`;
    // `check_resource_budget` checks `regs_per_thread <= max_regs_per_thread`
    // separately from `reg_alloc_granularity`-aligned SM register-file occupancy.
    let budget = ResourceBudget {
        regs_per_thread,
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

#[cfg(any(test, feature = "test-fixtures"))]
mod protocol_fixture {
use super::*;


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
    target: DeviceSpec,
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
    let placement = if target.limits().supports_in_dispatch_host_poll {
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

}

#[cfg(any(test, feature = "test-fixtures"))]
pub use protocol_fixture::*;

// ---- 5. Physics-and-Format-Driven Contraction Planning ----

/// Exact physical weight bytes per element (`bytes_per_block / elems_per_block`)
/// derived directly from [`OperandFormat`].
pub fn format_weight_bytes_per_elem(format: &OperandFormat) -> f64 {
    assert!(format.elems_per_block() > 0 && format.bytes_per_block() > 0,
        "a physical operand block must encode at least one element in nonempty storage");
    f64::from(format.bytes_per_block()) / f64::from(format.elems_per_block())
}

/// True iff `spec` is a legal hardware [`MatrixAtomSpec`] tuple for `format`
/// (requiring wide `F32`/`S32` accumulators and never matching dense
/// F16/BF16/F32 or non-NVFP4 quantized formats to block-scaled NVFP4 MMA).
pub fn format_matches_mma(format: &OperandFormat, spec: &MatrixAtomSpec) -> bool {
    // Every contraction accumulates in wide precision: `S32` for integer `S8`
    // MMAs and `F32` for all floating-point / microfloat MMAs. Reject narrow
    // accumulators (e.g. `acc: F16`/`BF16` advertised by Mesa RADV GFX11)
    // unconditionally before matching operand formats.
    let acc_ok = match (spec.a, spec.b) {
        (MatrixElem::S8, MatrixElem::S8) => spec.acc == MatrixElem::S32,
        (
            MatrixElem::F16
            | MatrixElem::BF16
            | MatrixElem::TF32
            | MatrixElem::F32
            | MatrixElem::NvFp4
            | MatrixElem::MxFp4
            | MatrixElem::MxFp8,
            MatrixElem::F16
            | MatrixElem::BF16
            | MatrixElem::TF32
            | MatrixElem::F32
            | MatrixElem::NvFp4
            | MatrixElem::MxFp4
            | MatrixElem::MxFp8,
        ) => spec.acc == MatrixElem::F32,
        _ => false,
    };
    if !acc_ok {
        return false;
    }

    let block_scaled = spec.is_block_scaled();
    match format.kind() {
        RepresentationKind::Dense(DType::F16) => {
            !block_scaled && matches!(spec.a, MatrixElem::F16) && matches!(spec.b, MatrixElem::F16)
        }
        RepresentationKind::Dense(DType::BF16) => {
            !block_scaled
                && matches!(spec.a, MatrixElem::BF16)
                && matches!(spec.b, MatrixElem::BF16)
        }
        RepresentationKind::Dense(DType::F32) => {
            !block_scaled
                && matches!(spec.a, MatrixElem::F32 | MatrixElem::TF32)
                && matches!(spec.b, MatrixElem::F32 | MatrixElem::TF32)
        }
        RepresentationKind::Dense(_) => false,
        RepresentationKind::PackedRows(r) if r.fp4_mma => {
            block_scaled
                && matches!(spec.a, MatrixElem::NvFp4)
                && matches!(spec.b, MatrixElem::NvFp4)
        }
        RepresentationKind::Packed(_)
        | RepresentationKind::PackedRows(_)
        | RepresentationKind::External(_) => {
            let exact_i8_group = format
                .planes()
                .filter(|p| p.exact_signed_i8_multiplier().is_some())
                .map(|p| u32::from(p.group_elems));
            let s8_group_compatible = spec.a == MatrixElem::S8
                && spec.b == MatrixElem::S8
                && !block_scaled
                && spec.k >= 16
                && exact_i8_group.is_some_and(|g| {
                    g > 0 && (g.is_multiple_of(spec.k) || spec.k.is_multiple_of(g))
                });
            let is_nvfp4 = format.planes().is_some_and(|p| {
                matches!(p.code_semantics, CodeSemantics::FloatE2M1)
                    && matches!(p.scale_layout, ScaleLayout::DirectUe4m3 { .. })
            });
            if is_nvfp4 {
                if block_scaled {
                    matches!(spec.a, MatrixElem::NvFp4) && matches!(spec.b, MatrixElem::NvFp4)
                } else {
                    s8_group_compatible
                        || (matches!(spec.a, MatrixElem::BF16) && matches!(spec.b, MatrixElem::BF16))
                        || (matches!(spec.a, MatrixElem::F16)
                            && matches!(spec.b, MatrixElem::F16)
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
                    && spec.a == MatrixElem::F16
                    && spec.b == MatrixElem::F16;
                let is_metal_sg_f16 = !is_mma16
                    && !block_scaled
                    && spec.m == 8
                    && spec.n == 8
                    && spec.k == 8
                    && spec.a == MatrixElem::F16
                    && spec.b == MatrixElem::F16;
                let is_metal_sg_f32 = !is_mma16
                    && !block_scaled
                    && spec.m == 8
                    && spec.n == 8
                    && spec.k == 8
                    && spec.a == MatrixElem::F32
                    && spec.b == MatrixElem::F32;
                s8_group_compatible
                    || is_metal_sg_f32
                    || (!block_scaled
                        && matches!(spec.a, MatrixElem::F16 | MatrixElem::BF16)
                        && matches!(spec.b, MatrixElem::F16 | MatrixElem::BF16)
                        && (spec.b != MatrixElem::F16
                            || format.decoded_range_fits_f16()
                            || is_vulkan_coopmat_f16
                            || is_metal_sg_f16))
            }
        }
    }
}

/// True iff the target advertises hardware matrix-unit capability via
/// `DeviceSpec::capabilities().matrix_atoms`.
pub fn target_has_matrix_unit(target: &DeviceSpec) -> bool {
    let floor = target.dialect_floor();
    target
        .capabilities()
        .matrix_atoms
        .iter()
        .any(|spec| crate::matrix_atom_supported_by_tiled_mma(spec, floor))
}

/// Roofline physics parameters used to derive contraction `M`-crossover analytically
/// from the compute-to-bandwidth ridge point
/// (`AI_ridge = simt_peak_tflops * 1000 / peak_bandwidth_gb_s`) and exact operand
/// weight width (`weight_bytes_per_elem = bytes_per_block / elems_per_block`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContractionRoofline {
    /// Sustained SIMT vector FMA/dot throughput in TFLOP/s (ceiling of the register-only
    /// streaming path before switching to hardware matrix units).
    simt_peak_tflops: f64,
    /// Sustained device memory bandwidth in GB/s.
    peak_bandwidth_gb_s: f64,
    /// Exact average weight bytes per element from [`OperandFormat`].
    weight_bytes_per_elem: f64,
}

impl ContractionRoofline {
    /// Construct a roofline directly from calibrated [`DevicePhysics`] and [`OperandFormat`].
    pub fn from_physics(physics: &DevicePhysics, format: &OperandFormat) -> Result<Self, String> {
        let simt_peak_tflops = physics.vector_f32() * 1e-3;
        let peak_bandwidth_gb_s = physics
            .memory()
            .dram_read()
            .ok_or_else(|| "contraction roofline requires calibrated DRAM read bandwidth".to_string())?
            .nominal();
        Ok(Self {
            simt_peak_tflops,
            peak_bandwidth_gb_s,
            weight_bytes_per_elem: format_weight_bytes_per_elem(format),
        })
    }

    /// Arithmetic intensity ridge point in FLOPs/byte (`simt_peak_tflops * 1000 / peak_bandwidth_gb_s`).
    pub fn ridge_point_flops_per_byte(self) -> f64 {
        (self.simt_peak_tflops * 1000.0) / self.peak_bandwidth_gb_s
    }

    /// Derive the batch-row crossover `M_cross` from weight arithmetic intensity
    /// `AI(M) = 2 * M / weight_bytes_per_elem`:
    /// `M_cross = ceil(AI_ridge * weight_bytes_per_elem / 2)`.
    pub fn m_crossover(self) -> u32 {
        let ridge = self.ridge_point_flops_per_byte();
        ((ridge * self.weight_bytes_per_elem) * 0.5).ceil() as u32
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "test-fixtures"))]
fn mma_tile_raw_regs_per_thread(
    tm: u32,
    tn: u32,
    warps_m: u32,
    warps_n: u32,
    mma: &MatrixAtomSpec,
    sg: u32,
    a_elem_bytes: u32,
    b_elem_bytes: u32,
    acc_copies: u32,
    extra_operand_regs: u32,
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
    acc_regs.saturating_add(ab_frag_regs)
}

/// Exact per-thread register count for an MMA contraction CTA tile `(tm, tn)`
/// partitioned across `(warps_m, warps_n)` subgroups of width `sg`:
/// `m_passes * n_passes * regs_per_frag * acc_copies + a_frag_regs + b_frag_regs * n_passes + extra_operand_regs`,
/// aligned up to `target.limits().reg_alloc_granularity`.
#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "test-fixtures"))]
pub(crate) fn mma_tile_regs_per_thread(
    tm: u32,
    tn: u32,
    warps_m: u32,
    warps_n: u32,
    mma: &MatrixAtomSpec,
    sg: u32,
    a_elem_bytes: u32,
    b_elem_bytes: u32,
    acc_copies: u32,
    extra_operand_regs: u32,
    target: &DeviceSpec,
) -> u32 {
    let raw_regs = mma_tile_raw_regs_per_thread(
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
    );
    let gran = target.limits().residency.reported().expect("explicit register geometry").reg_alloc_granularity.max(1);
    raw_regs.div_ceil(gran).saturating_mul(gran)
}

/// True iff `(tm, tn)` fits within both `max_regs_per_thread` (raw addressable
/// demand) and `max_regs_per_sm` (aligned allocation) at `c_reg >= min_ctas_per_sm`
/// resident CTAs/SM.
#[allow(clippy::too_many_arguments)]
#[cfg(any(test, feature = "test-fixtures"))]
pub(crate) fn mma_tile_fits_regs(
    tm: u32,
    tn: u32,
    warps_m: u32,
    warps_n: u32,
    mma: &MatrixAtomSpec,
    sg: u32,
    a_elem_bytes: u32,
    b_elem_bytes: u32,
    acc_copies: u32,
    extra_operand_regs: u32,
    min_ctas_per_sm: u32,
    target: &DeviceSpec,
) -> bool {
    let raw_regs = mma_tile_raw_regs_per_thread(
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
    );
    if raw_regs > target.limits().residency.reported().expect("explicit register geometry").max_regs_per_thread {
        return false;
    }
    let gran = target.limits().residency.reported().expect("explicit register geometry").reg_alloc_granularity.max(1);
    let aligned_regs = raw_regs.div_ceil(gran).saturating_mul(gran);
    let max_regs_per_sm = crate::physics::device_max_regs_per_sm_for_spec(target)
        .explicit()
        .expect("explicit register geometry");
    let cta_threads = warps_m
        .max(1)
        .saturating_mul(warps_n.max(1))
        .saturating_mul(sg.max(1));
    let c_reg = max_regs_per_sm / aligned_regs.saturating_mul(cta_threads).max(1);
    c_reg >= min_ctas_per_sm.max(1)
}

/// Explicit 3-mode physical strategy for folding `S8 × S8 -> S32` MMA
/// accumulators into `F32` across per-K-group quantization scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum S32FoldStrategy {
    /// Hardware exposes per-lane `S32`/`F32` accumulator registers directly
    /// (CUDA `16×8×32`, Metal 4 NAX `gpu_family >= 10`): 0 B/elem SMEM traffic,
    /// 0 fold barriers, 0 extra live SMEM bytes.
    NativeRegister,
    /// Opaque-layout cooperative matrix (Vulkan `SPV_KHR_cooperative_matrix`)
    /// keeps `F32` accumulators in CoopMat registers (`s32_fold_in_registers = true`)
    /// and stages each `S32 -> F32` fold through a disjoint per-subgroup SMEM slot:
    /// `16 B/elem` SMEM traffic (`S32` store + `S32` read + `F32` write + `F32`
    /// CoopMat reload) plus 3 subgroup barriers per fragment fold, and
    /// `num_subgroups * align_up((m * n * 4).max(1024), 16)` live SMEM bytes.
    SubgroupSmemStaged,
    /// CTA-level SMEM accumulator fallback (`s32_fold_in_registers = false`):
    /// stages `S32` fragments per active warp (`active_warps * m * n * 4` bytes)
    /// and holds the full CTA `F32` accumulator tile in SMEM
    /// (`tile_m * tile_n * 4` bytes); `16 B/elem` SMEM traffic plus 2 subgroup
    /// barriers per fragment fold.
    CtaSmemStaged,
}

/// Single-owner geometry predicate for hardware MMA shapes that expose native
/// per-lane `S32 -> F32` register folding without SMEM round-trips (CUDA
/// `16×8×32`, Metal 4 NAX `32×32×32`).
pub(crate) fn mma_supports_native_s32_register_fold(mma: &MatrixAtomSpec) -> bool {
    mma.a == MatrixElem::S8
        && mma.b == MatrixElem::S8
        && mma.acc == MatrixElem::S32
        && mma.layout == MatrixLayoutTransparency::ExplicitLaneMap
        && ((mma.m == 16 && mma.n == 8 && mma.k == 32)
            || (mma.m == 32 && mma.n == 32 && mma.k == 32))
}

/// Single-owner selector for the highest-capability [`S32FoldStrategy`]
/// supported by `(mma, target)`.
pub(crate) fn s32_fold_strategy(mma: &MatrixAtomSpec, target: &DeviceSpec) -> S32FoldStrategy {
    if mma.a != MatrixElem::S8 || mma.b != MatrixElem::S8 || mma.acc != MatrixElem::S32 {
        return S32FoldStrategy::CtaSmemStaged;
    }
    match target.dialect_floor() {
        DialectVersionFloor::CudaPtx { .. } if mma.m == 16 && mma.n == 8 && mma.k == 32 => {
            S32FoldStrategy::NativeRegister
        }
        DialectVersionFloor::MetalMsl { gpu_family, .. } if gpu_family >= 10 => {
            S32FoldStrategy::NativeRegister
        }
        DialectVersionFloor::VulkanSpirv { .. } => S32FoldStrategy::SubgroupSmemStaged,
        _ if mma_supports_native_s32_register_fold(mma) => S32FoldStrategy::NativeRegister,
        _ if mma.layout == MatrixLayoutTransparency::OpaqueCooperative => {
            S32FoldStrategy::SubgroupSmemStaged
        }
        _ => S32FoldStrategy::CtaSmemStaged,
    }
}

/// Exact live Workgroup SMEM bytes reserved for the planned per-subgroup
/// CoopMat staging slot (`SMEM_SLOT_PIPELINE_SG_STAGE`) on Vulkan SPIR-V:
/// `num_subgroups * align_up((m * n * 4).max(1024), 16)`.
pub(crate) fn subgroup_s32_fold_smem_bytes(mma: &MatrixAtomSpec, num_subgroups: u32) -> u32 {
    let raw = mma.m.saturating_mul(mma.n).saturating_mul(4).max(1024);
    let slot = raw.next_multiple_of(16);
    num_subgroups.max(1).saturating_mul(slot)
}

/// Exact live threadgroup SMEM bytes reserved for the planned per-simdgroup
/// masked-store boundary-tail staging slot (`SMEM_SLOT_PIPELINE_SG_STAGE`) on
/// Metal 3.x `simdgroup_matrix`:
/// `align_up(num_subgroups * m * n * elem_bytes(acc), 16)`.
pub(crate) fn metal_simdgroup_epilogue_stage_smem_bytes(
    mma: &MatrixAtomSpec,
    num_subgroups: u32,
) -> u32 {
    let elem_bytes = match mma.acc {
        MatrixElem::F16 | MatrixElem::BF16 => 2u32,
        _ => 4u32,
    };
    let per_sg = mma.m.saturating_mul(mma.n).saturating_mul(elem_bytes);
    num_subgroups.max(1).saturating_mul(per_sg).next_multiple_of(16)
}

// ---- 7. Joint Critical-Path Candidate Evaluator & Bounded Shape-Class Generator ----

/// Distribution for independent, equal-work CPU CTAs. Minimize the
/// maximum physical load first, then the maximum serial load on each
/// core's permitted threads. Each active thread runs one contiguous range.
/// Siblings share capacity and never add physical service throughput.
#[derive(Clone, Copy, Debug)]
pub struct CpuWorkPlan<'a> {
    cores: u32,
    siblings: &'a [u32],
    ctas: u64,
}

impl<'a> CpuWorkPlan<'a> {
    /// The same distribution binds the pricing grid and the realized grid.
    pub fn bind(target: &'a DeviceSpec, ctas: u64) -> Self {
        assert!(target.cpu_simd_lanes().is_some());
        Self {
            cores: crate::physics::device_num_sms(target),
            siblings: target.cpu_sibling_owners(),
            ctas,
        }
    }

    fn busiest_core(self) -> u64 {
        self.ctas.div_ceil(u64::from(self.cores))
    }

    fn split(n: u64, count: u64, i: u64) -> std::ops::Range<u64> {
        let width = n / count;
        let extra = n % count;
        let begin = i * width + i.min(extra);
        begin..begin + width + u64::from(i < extra)
    }

    /// The pool addresses participants as a prefix. A sparse sibling
    /// placement can include idle slots before the last participating one.
    pub fn participants(self) -> usize {
        let primaries = self.ctas.min(u64::from(self.cores)) as usize;
        if self.ctas <= u64::from(self.cores) || self.siblings.is_empty() {
            return primaries;
        }
        let extra = self.ctas - u64::from(self.cores);
        primaries + self.siblings.partition_point(|&core| u64::from(core) < extra)
    }

    pub fn range(self, ordinal: usize) -> std::ops::Range<u64> {
        let core_count = self.cores as usize;
        let core = if ordinal < core_count {
            ordinal as u32
        } else {
            self.siblings[ordinal - core_count]
        };
        let base = Self::split(self.ctas, u64::from(self.cores), u64::from(core));
        let first = self.siblings.partition_point(|&id| id < core);
        let last = self.siblings.partition_point(|&id| id <= core);
        if first == last {
            return base;
        }
        let lane = if ordinal < core_count { 0 } else { ordinal - core_count - first + 1 };
        let part = Self::split(base.end - base.start, (last - first + 1) as u64, lane as u64);
        base.start + part.start..base.start + part.end
    }
}

/// Dynamic workgroup accesses, independent of allocation size and fences.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkgroupTraffic {
    /// One read and one write of each byte staged by a CTA.
    StagedPerCta(u64),
    /// Aggregate launch requests, including repeated reads and predicated tails.
    Launch { read_bytes: u64, write_bytes: u64 },
}

/// A conditional issue count is usable for projection only. A measured
/// service rate cannot promote a layout assumption into an observed count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
pub enum EventDemand {
    #[default]
    Inapplicable,
    Exact(u64),
    Conditional(u64),
    Unresolved,
    /// Exact for the ordinary device-local ABI. A coherent Metal binding
    /// can force otherwise direct fragments through subgroup scratch.
    IfDeviceLocal(u64),
}

impl EventDemand {
    pub fn count(self) -> Option<u64> {
        match self {
            Self::Inapplicable => Some(0),
            Self::Exact(n) | Self::Conditional(n) | Self::IfDeviceLocal(n) => Some(n),
            Self::Unresolved => None,
        }
    }

    pub(crate) fn repeated(self, visits: u64) -> Self {
        if visits == 0 { return Self::Exact(0); }
        match self {
            Self::Inapplicable | Self::Unresolved => self,
            Self::Exact(n) => n.checked_mul(visits).map_or(Self::Unresolved, Self::Exact),
            Self::Conditional(n) => n.checked_mul(visits).map_or(Self::Unresolved, Self::Conditional),
            Self::IfDeviceLocal(n) => n.checked_mul(visits).map_or(Self::Unresolved, Self::IfDeviceLocal),
        }
    }

    fn requires_evidence(self) -> bool {
        matches!(self, Self::Conditional(_) | Self::IfDeviceLocal(_) | Self::Unresolved)
    }

    /// Independent event classes are summed only along one execution path.
    pub fn combine(self, other: Self) -> Self {
        match (self, other) {
            (Self::Inapplicable, a) | (a, Self::Inapplicable) => a,
            (Self::Unresolved, _) | (_, Self::Unresolved) => Self::Unresolved,
            (Self::Exact(a), Self::Exact(b)) =>
                a.checked_add(b).map_or(Self::Unresolved, Self::Exact),
            (Self::IfDeviceLocal(a), Self::Exact(b) | Self::IfDeviceLocal(b))
            | (Self::Exact(a), Self::IfDeviceLocal(b)) =>
                a.checked_add(b).map_or(Self::Unresolved, Self::IfDeviceLocal),
            (Self::Conditional(a), Self::Exact(b) | Self::Conditional(b) | Self::IfDeviceLocal(b))
            | (Self::Exact(a) | Self::IfDeviceLocal(a), Self::Conditional(b)) =>
                a.checked_add(b).map_or(Self::Unresolved, Self::Conditional),
        }
    }
}

/// Strict scalar services are counted independently of FMA throughput.
/// An unknown multiplicity contaminates that service, never the other counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct ArithmeticDemand {
    counts: [EventDemand; CpuScalarOp::COUNT],
    packet: Option<PacketGeometry>,
    q8: Q8Work,
}

/// Uniform activation packing is shared across the live SIMD packet.
/// A partial activation changes the emitted copy length, not its dot mask.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct Q8Work {
    full: EventDemand,
    tail: EventDemand,
    valid: u32,
    dot_ops: EventDemand,
}

impl Q8Work {
    fn repeated(self, n: u64) -> Self {
        Self {
            full: self.full.repeated(n),
            tail: self.tail.repeated(n),
            dot_ops: self.dot_ops.repeated(n),
            ..self
        }
    }
    fn combine(self, other: Self) -> Self {
        let different = self.valid != 0 && other.valid != 0 && self.valid != other.valid;
        Self {
            full: self.full.combine(other.full),
            tail: if different {
                EventDemand::Unresolved
            } else {
                self.tail.combine(other.tail)
            },
            valid: self.valid.max(other.valid),
            dot_ops: self.dot_ops.combine(other.dot_ops),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct PacketGeometry {
    // A delegated loop uses block-strided lanes inside a cooperative root.
    axis_slot: Option<usize>,
    width: u32,
    extent: u64,
}

impl ArithmeticDemand {
    pub fn set(&mut self, service: CpuScalarOp, events: EventDemand) {
        self.counts[service.ordinal()] = events;
    }

    pub(crate) fn add_one(&mut self, service: CpuScalarOp) {
        let slot = &mut self.counts[service.ordinal()];
        *slot = slot.combine(EventDemand::Exact(1));
    }

    pub fn iter(
        &self,
    ) -> impl Iterator<Item = (CpuScalarOp, u32, EventDemand)> + '_ {
        let PacketGeometry { width, extent, .. } = self.packet.unwrap_or(PacketGeometry {
            axis_slot: None,
            width: 1,
            extent: 1,
        });
        let full = extent / u64::from(width);
        let tail = (extent % u64::from(width)) as u32;
        CpuScalarOp::ALL
            .into_iter()
            .flat_map(move |op| {
                let n = self.counts[op.ordinal()];
                [
                    (op, width, n.repeated(full)),
                    (op, tail, n.repeated(u64::from(tail > 0))),
                ]
            })
            .filter(|(_, _, n)| !matches!(n, EventDemand::Inapplicable | EventDemand::Exact(0)))
    }

    pub fn requires_scalar_scope(&self) -> bool {
        self.q8 != Q8Work::default()
            || self
                .counts
                .iter()
                .any(|n| !matches!(n, EventDemand::Inapplicable | EventDemand::Exact(0)))
    }

    pub fn fits(&self, block_threads: u32, simd_lanes: u32) -> bool {
        let width = self.packet.map_or(1, |p| p.width);
        width == block_threads && width <= simd_lanes
    }

    /// Independent loop whose tail determines the active mask.
    pub fn packet_axis_slot(&self) -> Option<usize> {
        self.packet.and_then(|p| p.axis_slot)
    }

    pub fn packetize(self, width: u32, extent: u64, outer: u64, axis_slot: usize) -> Self {
        assert!(width > 0 && self.packet.is_none());
        if extent == 0 || outer == 0 {
            return Self::default();
        }
        Self {
            packet: Some(PacketGeometry {
                axis_slot: Some(axis_slot),
                width,
                extent,
            }),
            ..self.repeated(outer)
        }
    }

    /// The stride of a cooperating loop is blockDim.x, established only
    /// once every member of the launch has contributed its geometry. The
    /// independent-root mapping, in contrast, fixes its own active mask.
    fn at_launch_width(mut self, width: u32) -> Self {
        if let Some(PacketGeometry { axis_slot: None, width: stride, .. }) = &mut self.packet {
            *stride = width;
        }
        self
    }

    /// Contiguous packets inside a CTA whose root owns scratch. These
    /// lanes cooperate on the inner loop, never on independent roots.
    pub(crate) fn delegated(self, width: u32, extent: u64) -> Self {
        assert!(width > 0 && self.packet.is_none());
        if extent == 0 || !self.requires_scalar_scope() {
            return Self::default();
        }
        Self {
            packet: Some(PacketGeometry { axis_slot: None, width, extent }),
            ..self
        }
    }

    pub(crate) fn combine(self, other: Self) -> Self {
        if !self.requires_scalar_scope() {
            return other;
        }
        if !other.requires_scalar_scope() {
            return self;
        }
        // A delegated loop's proposed lane count can differ between
        // siblings. Both use the coupled launch width for the same column
        // extent. Preserve distinct tails and independent axes as conflicts.
        let (left, right) = match (self.packet, other.packet) {
            (Some(a), Some(b)) if a.axis_slot.is_none() && b.axis_slot.is_none() => {
                let width = a.width.max(b.width);
                (self.at_launch_width(width), other.at_launch_width(width))
            }
            _ => (self, other),
        };
        let mut counts = std::array::from_fn(|i| self.counts[i].combine(other.counts[i]));
        if left.packet != right.packet {
            for n in &mut counts {
                if !matches!(n, EventDemand::Inapplicable | EventDemand::Exact(0)) {
                    *n = EventDemand::Unresolved;
                }
            }
            let mut q8 = self.q8.combine(other.q8);
            if q8 != Q8Work::default() {
                q8.full = EventDemand::Unresolved;
            }
            return Self {
                counts,
                packet: None,
                q8,
            };
        }
        Self {
            counts,
            packet: left.packet,
            q8: self.q8.combine(other.q8),
        }
    }

    pub(crate) fn repeated(self, n: u64) -> Self {
        if n == 0 {
            Self::default()
        } else {
            Self {
                counts: self.counts.map(|d| d.repeated(n)),
                q8: self.q8.repeated(n),
                ..self
            }
        }
    }
}

/// Instruction-side demand independent of payload bytes and CTA handoffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct InstructionDemand {
    /// Scheduled dependent FMA chains, separate from aggregate FP32 work.
    pub gpu_fma: GpuFma,
    /// Full scalar broadcasts. Their lane participation and scratch traffic
    /// follow the final launch, after fusion has chosen its block width.
    pub cta_folds: u64,
    /// Issued bytes included once in global_bytes whose addresses across
    /// independent rows may coincide. Disjoint from repeated_read_bytes.
    pub possible_reuse_bytes: u64,
    pub arithmetic: ArithmeticDemand,
    /// Missing launch demand evidence survives composition independently
    /// of the target's measured rates.
    pub unresolved: MissingServiceRates,
    /// Bytes at the first load interface, never cache fills.
    pub global_load_sector_bytes: EventDemand,
    /// Subgroup-local fences on the critical subgroup path per CTA.
    pub subgroup_barriers: EventDemand,
}

/// Mirrors reduce_cta_broadcast and its final combine with the initial value.
/// Every lane executes each shuffle combine. Above one subgroup, lane zero
/// publishes a word and every lane reads every published word.
#[derive(Default)]
struct ScalarTree {
    combines: u64,
    reads: u64,
    writes: u64,
}

impl ScalarTree {
    fn for_launch(folds: u64, threads: u32, subgroup: u32) -> Option<Self> {
        if folds == 0 { return Some(Self::default()); }
        let width = threads.min(subgroup);
        if !width.is_power_of_two() || !threads.is_multiple_of(width) { return None; }
        let groups = u64::from(threads / width);
        let lanes = u64::from(threads);
        let writes = if groups > 1 { folds.checked_mul(groups)?.checked_mul(4)? } else { 0 };
        let combines = folds.checked_mul(lanes)?.checked_mul(u64::from(width.ilog2()) + groups)?;
        Some(Self { combines, reads: writes.checked_mul(lanes)?, writes })
    }
}

#[test]
fn scalar_tree_counts_each_lane_read_and_each_subgroup_publication() {
    let tree = ScalarTree::for_launch(1, 256, 32).unwrap();
    assert_eq!((tree.combines, tree.reads, tree.writes), (256 * (5 + 8), 8192, 32));
    let warp = ScalarTree::for_launch(2, 32, 32).unwrap();
    assert_eq!((warp.combines, warp.reads, warp.writes), (2 * 32 * 6, 0, 0));
    assert!(ScalarTree::for_launch(1, 63, 32).is_none());
    assert!(ScalarTree::for_launch(u64::MAX, 256, 32).is_none());
}

impl InstructionDemand {
    fn cpu_weight_factors(
        profile: seismic_lang::registry::profile::Profile,
        visits: EventDemand,
    ) -> ArithmeticDemand {
        use seismic_lang::registry::{profile::{Bias, LocalScale}, ScaleEncoding};
        let encoding = match (profile.upper, profile.local.scale) {
            (Some(upper), LocalScale::Code(_)) => upper.factor,
            (None, LocalScale::Stored(scale)) => scale,
            _ => unreachable!("CPU weight scale coding disagrees with upper level"),
        };
        // Signed local bias reuses the scale. A stored bias or upper
        // minimum has a second independent factor.
        let factors = visits.repeated(1 + u64::from(matches!(
            profile.local.bias, Bias::Stored | Bias::Minimum { .. }
        )));
        let mut arithmetic = ArithmeticDemand::default();
        match encoding {
            ScaleEncoding::F16 => arithmetic.set(CpuScalarOp::F16ToF32, factors),
            ScaleEncoding::BF16 => arithmetic.set(CpuScalarOp::Bf16ToF32, factors),
            ScaleEncoding::F32 | ScaleEncoding::E8M0 | ScaleEncoding::UE4M3 => {}
        }
        arithmetic
    }

    /// The serial kernel calls load_quantized_elem once per scalar K.
    /// Each row masks its final packet before decoding. Axis one is
    /// the independent column coordinate of the rank-two panel.
    pub fn cpu_packed_serial_projection(
        format: &OperandFormat,
        rows: u64,
        columns: u64,
        k: u64,
        width: u32,
    ) -> (Self, f64) {
        use seismic_lang::registry::profile::Bias;
        let p = seismic_lang::registry::decode_axes(format.repr())
            .expect("registered CPU panel weight")
            .profile();
        let arithmetic = Self::cpu_weight_factors(p, EventDemand::Exact(k))
            .packetize(width, columns, rows, 1);
        let ops = if matches!(p.local.bias, Bias::None) { 3. } else { 4. };
        (Self { arithmetic, ..Self::default() }, rows as f64 * columns as f64 * k as f64 * ops)
    }

    /// The CPU panel computes all lanes and masks only its stores. Match
    /// cpu_panel::emit: pack X once per row, dot padded groups, fold in
    /// I32 before converting when the codec has a second scale level.
    #[allow(clippy::too_many_arguments)]
    pub fn cpu_packed_projection(
        device: &seismic_operand::DeviceSpec,
        format: &seismic_operand::OperandFormat,
        m: u64,
        n: u64,
        k: u64,
        tile_m: u32,
        tile_n: u32,
        quantized: bool,
    ) -> (Self, f64) {
        use seismic_lang::cpu::{CPU_Q8_GROUP as packet, CPU_Q8_VALUES as block};
        use seismic_lang::registry::{profile::Bias, MinimumSign};
        use seismic_operand::recipe::PackedDotSignMode;
        let tm = u64::from(tile_m);
        let tn = u64::from(tile_n);
        let tiles = EventDemand::Exact(m.div_ceil(tm)).repeated(n.div_ceil(tn));
        let rows = tiles.repeated(tm);
        let mut demand = Self::default();
        let EventDemand::Exact(packets) = rows else {
            demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
            return (demand, 0.);
        };
        let lanes = packets as f64 * tn as f64;
        let axes =
            seismic_lang::registry::decode_axes(format.repr()).expect("registered CPU panel weight");
        let p = axes.profile();
        let unit = u64::from(p.local.group).min(packet);
        let biased = !matches!(p.local.bias, Bias::None);
        let groups = k.div_ceil(unit);
        let blocks = k.div_ceil(block);
        // The SIMD weight vector is shared by every row of the tile.
        // decode_pair_f32 consumes one set of factors even for an odd
        // singleton. The integer fold consumes only the final factors.
        let visits = if !quantized {
            k.div_ceil(2)
        } else if p.upper.is_some() {
            blocks
        } else {
            groups
        };
        let mut arithmetic = Self::cpu_weight_factors(p, tiles.repeated(visits));
        if !quantized {
            // Count the live weight scale multiply (or multiply-add)
            // once per tile lane, and the activation FMA once per row.
            demand.arithmetic = arithmetic.packetize(tile_n, tn, 1, 0);
            let weights = (packets / tm) as f64 * tn as f64 * k as f64;
            return (demand, lanes * k as f64 * 2. + weights * if biased { 2. } else { 1. });
        }
        let (_, sign) = device.cpu_q8_dot().expect("admitted CPU Q8 dot");
        let words = groups.checked_mul(unit / 4);
        let terms = if p.upper.is_some() {
            k.div_ceil(packet)
        } else {
            groups
        };
        arithmetic.set(
            CpuScalarOp::I32ToF32,
            rows.repeated(terms).repeated(1 + u64::from(biased)),
        );
        arithmetic = arithmetic.packetize(tile_n, tn, 1, 0);
        arithmetic.q8 = Q8Work {
            full: rows.repeated(k / packet),
            valid: (k % packet) as u32,
            tail: rows.repeated(u64::from(!k.is_multiple_of(packet))),
            dot_ops: words
                .map_or(EventDemand::Unresolved, |w| rows.repeated(w))
                .repeated(tn)
                .repeated(8)
                .repeated(1 + u64::from(biased || sign == PackedDotSignMode::MixedSignedness)),
        };
        demand.arithmetic = arithmetic;
        let subtract = matches!(
            p.local.bias,
            Bias::Minimum {
                sign: MinimumSign::Subtract,
                ..
            }
        );
        let per_lane = if p.upper.is_some() {
            terms as f64 * if biased { 4. } else { 2. }
                + blocks as f64
                    * (2.
                        + if biased {
                            2. + f64::from(subtract as u8)
                        } else {
                            0.
                        })
        } else {
            terms as f64 * if biased { 5. } else { 3. } + blocks as f64
        };
        (demand, lanes * per_lane)
    }

    /// GPU `QuantizeActivationI8` subwarp packed-dot (`dp4a.s32.s32`) work:
    /// carries the signed packed-dot realization (`8` integer ops per 4-byte dot)
    /// via `device.gpu_q8_dot()`, PLUS calibrated activation quantization/scale/pack
    /// and subgroup shuffle reduction counts (`StrictMaxF32`, `DivF32`, `BitOrU32`,
    /// `I32ToF32`, and `SubgroupBarrier`). Clears `MissingServiceRates::SCALAR`
    /// whenever `device.gpu_q8_dot()` is present and counts do not overflow.
    pub fn gpu_subwarp_q8_projection(
        device: &DeviceSpec,
        b: u64,
        m: u64,
        n: u64,
        k: u64,
    ) -> Self {
        let mut demand = Self::default();
        if device.gpu_q8_dot().is_none() {
            demand.unresolved |= MissingServiceRates::SCALAR;
            return demand;
        }
        let outputs = EventDemand::Exact(b).repeated(m).repeated(n);
        let rows = EventDemand::Exact(b).repeated(m);
        let full_words = k / 4;
        let tail_elems = (k % 4) as u32;
        let total_words = k.div_ceil(4);
        let q_groups = k.div_ceil(32);

        demand.arithmetic.q8 = Q8Work {
            full: outputs.repeated(full_words),
            valid: tail_elems,
            tail: outputs.repeated(u64::from(tail_elems > 0)),
            dot_ops: outputs.repeated(total_words).repeated(8),
        };

        // Per-32-element activation Q8 quantization:
        // - 5 subgroup butterfly shuffle reduction steps per 32-element group,
        // - max-abs reduction (`StrictMaxF32`) over k elements + 5 shuffle steps/group,
        // - scale reciprocal (`DivF32`) once per group,
        // - 3-shift byte packing (`BitOrU32`) per 4-byte packed word,
        // - integer dot-accumulator conversion (`I32ToF32`) per output block.
        let group_events = rows.repeated(q_groups);
        let max_abs_ops = rows.repeated(k).combine(group_events.repeated(5));
        demand.arithmetic.set(CpuScalarOp::StrictMaxF32, max_abs_ops);
        demand.arithmetic.set(CpuScalarOp::DivF32, group_events);
        demand
            .arithmetic
            .set(CpuScalarOp::BitOrU32, rows.repeated(total_words).repeated(3));
        demand
            .arithmetic
            .set(CpuScalarOp::I32ToF32, outputs.repeated(q_groups));
        demand.subgroup_barriers = group_events.repeated(5);
        demand
    }

    /// GPU NVFP4 cooperative A-tile quantization, UE4M3 scaling, E2M1 nibble
    /// packing, and SMEM staging traffic (`F3`):
    /// - Per-16-element group max-abs subgroup shuffle reduction (`4`
    ///   `SubgroupBarrier`/shuffle steps per group + `StrictMaxF32` ops),
    /// - UE4M3 scale compute/reciprocal (`DivF32` + `StrictUpperF32` range clamp)
    ///   and E2M1 narrow/pack ops (`CmpSelectF32` + `BitOrU32`),
    /// - Cooperative SMEM staging write+read bytes (`WorkgroupTraffic`) for the
    ///   packed E2M1 A-tile (`tile_m * tile_k / 2` bytes) + UE4M3 scales
    ///   (`tile_m * ceil(tile_k / 16)` bytes).
    ///
    /// Leaves `demand.unresolved` empty when dimensions and tile geometry are positive.
    pub fn gpu_nvfp4_cooperative_a_pack(
        _device: &DeviceSpec,
        est_b: u64,
        est_m: u64,
        est_k: u64,
        tile_m: u32,
        tile_k: u32,
        block_threads: u32,
    ) -> (Self, WorkgroupTraffic) {
        let mut demand = Self::default();
        if est_b == 0 || est_m == 0 || est_k == 0 || tile_m == 0 || tile_k == 0 || block_threads == 0
        {
            demand.unresolved |= MissingServiceRates::SYMBOLIC_DOMAIN;
            return (
                demand,
                WorkgroupTraffic::Launch {
                    read_bytes: 0,
                    write_bytes: 0,
                },
            );
        }

        let rows = EventDemand::Exact(est_b).repeated(est_m);
        let groups_per_row = est_k.div_ceil(16);
        let groups = rows.repeated(groups_per_row);
        let elems = rows.repeated(est_k);
        let packed_bytes_per_row = est_k.div_ceil(2);

        // 1. Per-16-element group max-abs reduction across 4 butterfly shuffle steps.
        demand.subgroup_barriers = groups.repeated(4);
        demand
            .arithmetic
            .set(CpuScalarOp::StrictMaxF32, elems.combine(groups.repeated(4)));

        // 2. UE4M3 scale compute/reciprocal + E2M1 narrow/nibble packing via calibrated scalar ops.
        demand.arithmetic.set(CpuScalarOp::DivF32, groups);
        demand
            .arithmetic
            .set(CpuScalarOp::StrictUpperF32, groups.combine(elems));
        demand.arithmetic.set(CpuScalarOp::CmpSelectF32, elems);
        demand
            .arithmetic
            .set(CpuScalarOp::BitOrU32, rows.repeated(packed_bytes_per_row));

        // 3. Cooperative SMEM staging write + read bytes for packed A tile + UE4M3 scale vector.
        let tm = u64::from(tile_m);
        let tk = u64::from(tile_k);
        let tiles_m = est_m.div_ceil(tm);
        let tiles_k = est_k.div_ceil(tk);
        let packed_tile_bytes = tm.saturating_mul(tk.div_ceil(2));
        let scale_tile_bytes = tm.saturating_mul(tk.div_ceil(16));
        let staged_per_tile = packed_tile_bytes.saturating_add(scale_tile_bytes);
        let total_staged = est_b
            .checked_mul(tiles_m)
            .and_then(|v| v.checked_mul(tiles_k))
            .and_then(|v| v.checked_mul(staged_per_tile));
        let traffic = match total_staged {
            Some(bytes) => WorkgroupTraffic::Launch {
                read_bytes: bytes,
                write_bytes: bytes,
            },
            None => {
                demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
                WorkgroupTraffic::Launch {
                    read_bytes: 0,
                    write_bytes: 0,
                }
            }
        };
        (demand, traffic)
    }

    /// Priced taped publication demand for `scan_wy` (`F3`):
    /// returns `(guard_demand, taped_global_store_bytes)` charging exact taped
    /// state publication stores (`steps * outer_0 * outer_1 * state_elem_bytes`)
    /// plus the unique-owner boundary compare/select (`CmpSelectI32`) and
    /// subgroup publication barrier.
    pub fn scan_wy_taped_publication(
        steps: u64,
        outer_0: u64,
        outer_1: u64,
        state_elem_bytes: u64,
    ) -> (Self, u64) {
        let mut demand = Self::default();
        let visits = EventDemand::Exact(steps).repeated(outer_0).repeated(outer_1);
        demand.arithmetic.set(CpuScalarOp::CmpSelectI32, visits);
        demand.subgroup_barriers = visits;
        let store_bytes = steps
            .checked_mul(outer_0)
            .and_then(|v| v.checked_mul(outer_1))
            .and_then(|v| v.checked_mul(state_elem_bytes));
        match store_bytes {
            Some(bytes) => (demand, bytes),
            None => {
                demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
                (demand, 0)
            }
        }
    }

    pub(crate) fn combine(self, other: Self) -> Self {
        let mut unresolved = self.unresolved;
        unresolved |= other.unresolved;
        if self
            .possible_reuse_bytes
            .checked_add(other.possible_reuse_bytes)
            .is_none()
        {
            unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
        }
        Self {
            gpu_fma: self.gpu_fma.combine(other.gpu_fma, &mut unresolved),
            cta_folds: self.cta_folds.checked_add(other.cta_folds).unwrap_or_else(|| {
                unresolved |= MissingServiceRates::DEMAND_OVERFLOW;
                0
            }),
            arithmetic: self.arithmetic.combine(other.arithmetic),
            possible_reuse_bytes: self
                .possible_reuse_bytes
                .saturating_add(other.possible_reuse_bytes),
            unresolved,
            global_load_sector_bytes: self
                .global_load_sector_bytes
                .combine(other.global_load_sector_bytes),
            subgroup_barriers: self.subgroup_barriers.combine(other.subgroup_barriers),
        }
    }
}

/// Candidate physical kernel configuration submitted to the single-owner
/// critical-path evaluator [`evaluate_physical_candidates`].
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicalCandidateSpec {
    /// Unique identifier for this candidate (e.g. `"fa2_packed_g1_w128"`).
    pub id: String,
    /// Threads per CTA / workgroup.
    pub block_threads: u32,
    /// Logical cooperative width. One is independent work, even when the
    /// hardware executes multiple such threads together.
    pub subgroup_width: u32,
    /// Physical grid at the pricing point. Symbolic dimensions may use nominal
    /// extents here. Only the legalized DispatchGrid may establish legality.
    pub estimated_grid: [u64; 3],
    /// CTA-local shared memory bytes (from `LaunchLocalSmemLayout::total_smem_bytes`).
    pub smem_bytes: u32,
    /// Estimated 32-bit registers per thread for the hot phase.
    pub regs_per_thread: u32,
    /// Additional disjoint-phase registers billed on targets with
    /// `dynamic_caching_union_tax == true` (e.g. fused epilogue / sequential phase).
    pub union_tax_extra_regs: u32,
    /// Canonical additive compute demand across matrix atoms, vector FP32 ALU,
    /// and any unpriced residual work.
    pub compute: ComputeDemand,
    /// Critical-path service on the interconnect, including protocol startup.
    pub link_us: f64,
    /// Global reads and writes before adding unresolved repeated requests.
    pub global_bytes: u64,
    /// Total L2-resident traffic bytes (billed at `l2_bw_gb_s`).
    pub l2_bytes: u64,
    /// Additional global loads with no proven residency. An unknown hit
    /// rate must not turn these requests into free reuse.
    pub repeated_read_bytes: u64,
    pub instruction_demand: InstructionDemand,
    /// None means unknown when the launch uses workgroup storage.
    pub workgroup_traffic: Option<WorkgroupTraffic>,
    /// Number of dynamic CTA/threadgroup barriers executed per CTA along the critical path.
    /// Conditional counts inform projection only, never strict pricing or admission.
    pub dynamic_barriers_per_cta: EventDemand,
    /// Number of kernel launches in this candidate's schedule (e.g. 1 fused vs 2 split).
    pub launch_count: u32,
}

impl PhysicalCandidateSpec {
    pub fn mark_symbolic(&mut self) {
        self.instruction_demand.unresolved |= MissingServiceRates::SYMBOLIC_DOMAIN;
    }

    pub(crate) fn bind_local_folds(&mut self, per_thread: bool) {
        let folds = std::mem::take(&mut self.instruction_demand.cta_folds);
        if !per_thread {
            match ScalarTree::for_launch(folds, self.subgroup_width, self.subgroup_width) {
                Some(tree) => self.compute.add_vector_fp32(tree.combines as f64),
                None => self.instruction_demand.unresolved |= MissingServiceRates::DEMAND_OVERFLOW,
            }
        }
    }

    /// A diagnostic projection without a complete physical demand cannot
    /// establish a price, a lower bound or a dominance proof.
    pub fn is_symbolic(&self) -> bool {
        !self.instruction_demand.unresolved.is_empty()
    }

    pub(crate) fn workgroup_bytes(&self) -> Option<(u64, u64)> {
        self.workgroup_bytes_for(self.smem_bytes, self.scalar_tree().as_ref())
    }

    /// Scheduled arithmetic in the selected primary pipe, including the
    /// physical reduction tree. Dedicated conversion and integer events
    /// are kept separate in the instruction census.
    pub fn issued_arithmetic_ops(&self) -> Option<f64> {
        let work = self.compute.total_flops() + self.scalar_tree()?.combines as f64;
        (work.is_finite() && work >= 0.).then_some(work)
    }

    fn scalar_tree(&self) -> Option<ScalarTree> {
        ScalarTree::for_launch(self.instruction_demand.cta_folds, self.block_threads, self.subgroup_width)
    }

    fn workgroup_bytes_for(&self, allocation: u32, tree: Option<&ScalarTree>) -> Option<(u64, u64)> {
        let tree = tree?;
        let (reads, writes) = self.non_tree_bytes(allocation)?;
        Some((reads.checked_add(tree.reads)?, writes.checked_add(tree.writes)?))
    }

    /// During fusion keep the tree multiplicity in InstructionDemand until
    /// placement resolves which lanes actually own the reduction.
    pub(crate) fn non_tree_bytes(&self, allocation: u32) -> Option<(u64, u64)> {
        match self.workgroup_traffic {
            Some(WorkgroupTraffic::StagedPerCta(bytes)) => {
                let total = bytes.saturating_mul(self.grid_ctas());
                Some((total, total))
            }
            Some(WorkgroupTraffic::Launch { read_bytes, write_bytes }) => Some((read_bytes, write_bytes)),
            None if allocation == 0 => Some((0, 0)),
            None => None,
        }
    }

    /// At the no-reuse endpoint every replay reaches external memory.
    pub fn uncached_global_bytes(&self) -> u64 {
        self.global_bytes.saturating_add(self.repeated_read_bytes)
    }

    /// Sufficient comparison for every assignment of missing service rates.
    /// Preserve geometry and pressure so both launches have the same wave,
    /// utilization and occupancy multipliers. A different register allocation
    /// may change the number of resident blocks even when its span is smaller.
    pub(crate) fn demand_no_greater_than(&self, other: &Self) -> bool {
        !other.is_symbolic()
            && self.block_threads == other.block_threads
            && self.subgroup_width == other.subgroup_width
            && self.estimated_grid == other.estimated_grid
            && self.smem_bytes == other.smem_bytes
            && self.regs_per_thread == other.regs_per_thread
            && self.union_tax_extra_regs == other.union_tax_extra_regs
            // Even equal projected sectors need not cost the same across
            // two physical mappings before formation and calibration.
            && self.instruction_demand == InstructionDemand::default()
            && other.instruction_demand.possible_reuse_bytes == 0
            && self.compute.no_greater_than(&other.compute)
            && self.link_us <= other.link_us
            // Equal replay counts don't prove equal residency. Compare the
            // worst demand of each service against its rival's best case.
            && self.global_bytes.checked_add(self.repeated_read_bytes)
                .is_some_and(|bytes| bytes <= other.global_bytes)
            && self.l2_bytes.checked_add(self.repeated_read_bytes)
                .is_some_and(|bytes| bytes <= other.l2_bytes)
            && matches!((self.dynamic_barriers_per_cta, other.dynamic_barriers_per_cta),
                (EventDemand::Exact(a), EventDemand::Exact(b)) if a <= b)
            && self.launch_count <= other.launch_count
            && matches!((self.workgroup_bytes(), other.workgroup_bytes()),
                (Some((ar, aw)), Some((br, bw))) if ar <= br && aw <= bw)
    }

    /// A scalar participant makes no hardware subgroup-size request.
    pub fn required_subgroup_size(&self) -> Option<u32> {
        (self.subgroup_width != 1).then_some(self.subgroup_width)
    }

    /// Aggregate only where pricing needs the number of resident CTAs.
    pub fn grid_ctas(&self) -> u64 {
        self.estimated_grid.into_iter().fold(1, u64::saturating_mul)
    }

    /// Derived total floating-point / matrix operations across all compute services.
    pub fn total_flops(&self) -> f64 {
        self.compute.total_flops()
    }

    /// Derived flag indicating whether this launch schedules any matrix/tensor-core work.
    pub fn uses_matrix_unit(&self) -> bool {
        self.compute.uses_matrix_unit()
    }
}

/// Execution capacity for a per-unit resource model. Compiler-managed
/// backends can be calibrated only as a whole device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResidentCapacity {
    /// Warp and shared-storage constraints bound the search. No resident
    /// count has been established for this register allocation.
    AwaitingDriver { max_ctas_per_sm: u32 },
    PerUnit {
        ctas_per_sm: u32,
        active_warps_per_sm: u32,
        occupancy_ratio: f64,
    },
    CompilerManaged,
}

impl ResidentCapacity {
    pub fn ctas_per_sm(self) -> Option<u32> {
        match self {
            Self::PerUnit { ctas_per_sm, .. } => Some(ctas_per_sm),
            Self::CompilerManaged | Self::AwaitingDriver { .. } => None,
        }
    }

    pub fn active_warps_per_sm(self) -> Option<u32> {
        match self {
            Self::PerUnit { active_warps_per_sm, .. } => Some(active_warps_per_sm),
            Self::CompilerManaged | Self::AwaitingDriver { .. } => None,
        }
    }
}

/// Predicted critical-path time breakdown for a feasible physical candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateCostBreakdown {
    pub effective_regs_per_thread: u32,
    pub capacity: ResidentCapacity,
    pub compute_us: f64,
    pub memory_us: f64,
    pub link_us: f64,
    pub barrier_us: f64,
    pub launch_us: f64,
    pub inclusive_window_us: f64,
    pub incremental_path_us: f64,
    pub predicted_critical_path_us: f64,
    /// Byte assignment used by this projection. CACHE_REUSE marks conditional residency.
    pub projected_traffic: TransferBytes,
    /// Service consumed at full device rates, independent of the launch's
    /// ability to reach those rates in isolation.
    pub service_load: DeviceServiceLoad,
    /// Sum of service durations before overlap. Breaks equal wall-time
    /// estimates by the work they require of the machine.
    pub total_service_us: f64,
    /// Retained only for a single launch without extra DAG costs.
    expression: Option<ThroughputTerm>,
}

impl CandidateCostBreakdown {
    pub(crate) fn unpriced(
        effective_regs_per_thread: u32,
        projected_traffic: TransferBytes,
        service_load: DeviceServiceLoad,
    ) -> Self {
        Self {
            effective_regs_per_thread,
            capacity: ResidentCapacity::CompilerManaged,
            compute_us: 0.0,
            memory_us: 0.0,
            link_us: 0.0,
            barrier_us: 0.0,
            launch_us: 0.0,
            inclusive_window_us: 0.0,
            incremental_path_us: 0.0,
            predicted_critical_path_us: 0.0,
            projected_traffic,
            service_load,
            total_service_us: 0.0,
            expression: None,
        }
    }
}

/// Explicit reason why a physical candidate was rejected or dominated.
#[derive(Clone, Debug, PartialEq)]
pub enum CandidateRejectReason {
    InvalidGeometry { detail: String },
    InvalidSubgroupWidth { requested: u32, supported: [u32; 2] },
    SmemExceedsCap { required_bytes: u32, cap_bytes: u32 },
    RegsExceedThreadLimit { effective_regs: u32, limit: u32 },
    ZeroOccupancy { detail: String },
    DominatedByWinner {
        winner_id: String,
        candidate_us: f64,
        winner_us: f64,
    },
}

/// Rejected or dominated candidate paired with its explicit rejection reason.
#[derive(Clone, Debug, PartialEq)]
pub struct RejectedCandidate {
    pub id: String,
    pub reason: CandidateRejectReason,
}

/// Result of [`evaluate_physical_candidates`]: the winning candidate by
/// predicted critical-path time plus explicit rejection reasons for every other
/// candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct SelectedCandidate {
    pub winner_index: usize,
    pub winner: PhysicalCandidateSpec,
    pub cost: CandidateCostBreakdown,
    pub rejected: Vec<RejectedCandidate>,
    /// Feasible challengers for which this comparison still lacks rates.
    /// A winner with missing rates is provisional even with no challengers.
    pub unresolved: Vec<(usize, CandidateCostBreakdown)>,
}

fn align_regs_checked(regs: u32, granularity: u32) -> Option<u32> {
    let g = granularity.max(1);
    if g == 1 {
        Some(regs)
    } else {
        regs.div_ceil(g).checked_mul(g)
    }
}

/// A provider can propose an atom. Only the executable launch can establish
/// the instruction and arithmetic environment used in the measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MatrixInstruction {
    index: usize,
    mode: MatrixMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MatrixMode {
    Proposed,
    Default,
    Exact,
}

impl MatrixInstruction {
    pub const fn new(index: usize, mode: MatrixMode) -> Self {
        Self { index, mode }
    }

    pub const fn proposed(index: usize) -> Self {
        Self { index, mode: MatrixMode::Proposed }
    }

    pub const fn default_mode(index: usize) -> Self {
        Self { index, mode: MatrixMode::Default }
    }

    pub const fn exact(index: usize) -> Self {
        Self { index, mode: MatrixMode::Exact }
    }

    pub const fn index(self) -> usize { self.index }

    pub const fn mode(self) -> MatrixMode { self.mode }

    pub const fn exact_math(self) -> Option<bool> {
        match self.mode {
            MatrixMode::Proposed => None,
            MatrixMode::Default => Some(false),
            MatrixMode::Exact => Some(true),
        }
    }

    pub const fn is_measured(self) -> bool {
        matches!(self.mode, MatrixMode::Default)
    }
}

/// Inline-single + sparse-multi storage for matrix compute terms keyed by exact
/// `(atom_index, MatrixMode)`.
///
/// Invariants maintained by construction:
/// - Zero-op entries are never stored (`ops != 0.0`).
/// - `Multi(entries)` has `entries.len() >= 2`, strictly ascending by
///   `MatrixInstruction`, with no duplicate keys.
/// - Because keys are canonically ordered and IEEE-754 addition is commutative,
///   merging is strictly order-invariant (`a.combine(&b) == b.combine(&a)`).
#[derive(Clone, Debug, Default, PartialEq)]
enum MatrixDemand {
    #[default]
    None,
    Single((MatrixInstruction, f64)),
    Multi(Vec<(MatrixInstruction, f64)>),
}

impl MatrixDemand {
    fn as_slice(&self) -> &[(MatrixInstruction, f64)] {
        match self {
            Self::None => &[],
            Self::Single(entry) => std::slice::from_ref(entry),
            Self::Multi(entries) => entries.as_slice(),
        }
    }

    fn add(&mut self, key: MatrixInstruction, ops: f64) {
        if ops == 0.0 {
            return;
        }
        match self {
            Self::None => *self = Self::Single((key, ops)),
            Self::Single((k0, v0)) => {
                if *k0 == key {
                    let sum = *v0 + ops;
                    if sum == 0.0 {
                        *self = Self::None;
                    } else {
                        *v0 = sum;
                    }
                } else if *k0 < key {
                    let existing = (*k0, *v0);
                    *self = Self::Multi(vec![existing, (key, ops)]);
                } else {
                    let existing = (*k0, *v0);
                    *self = Self::Multi(vec![(key, ops), existing]);
                }
            }
            Self::Multi(entries) => {
                match entries.binary_search_by_key(&key, |&(k, _)| k) {
                    Ok(pos) => {
                        let sum = entries[pos].1 + ops;
                        if sum == 0.0 {
                            entries.remove(pos);
                            if entries.len() == 1 {
                                *self = Self::Single(entries[0]);
                            } else if entries.is_empty() {
                                *self = Self::None;
                            }
                        } else {
                            entries[pos].1 = sum;
                        }
                    }
                    Err(pos) => entries.insert(pos, (key, ops)),
                }
            }
        }
    }

    fn merge_from(&mut self, other: &Self) {
        for &(k, v) in other.as_slice() {
            self.add(k, v);
        }
    }
}

/// Canonical additive compute demand for one launch or composed region.
///
/// Single source of truth for primary compute work:
/// - Matrix work keyed by exact `(atom_index, MatrixMode)` (inline single fast
///   path + sparse multi so unlike matrix atoms survive fusion).
/// - `vector_fp32_ops`: additive vector/scalar FP32 ALU work.
/// - `unpriced_residual_ops`: explicit unattributed/unknown compute work that
///   forces `MissingServiceRates::UNSUPPORTED` fail-closed whenever `> 0.0`.
///
/// Totals (`total_flops()`) and flags (`uses_matrix_unit()`) are derived from
/// this single representation — never stored in duplicate parallel fields.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComputeDemand {
    matrix: MatrixDemand,
    vector_fp32_ops: f64,
    unpriced_residual_ops: f64,
}

#[inline]
fn norm_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

impl ComputeDemand {
    pub const fn zero() -> Self {
        Self {
            matrix: MatrixDemand::None,
            vector_fp32_ops: 0.0,
            unpriced_residual_ops: 0.0,
        }
    }

    pub fn vector_fp32(ops: f64) -> Self {
        Self {
            matrix: MatrixDemand::None,
            vector_fp32_ops: norm_zero(ops),
            unpriced_residual_ops: 0.0,
        }
    }

    pub fn matrix(instruction: MatrixInstruction, ops: f64) -> Self {
        let mut demand = Self::zero();
        demand.add_matrix(instruction, ops);
        demand
    }

    pub fn proposed_matrix(index: usize, ops: f64) -> Self {
        Self::matrix(MatrixInstruction::proposed(index), ops)
    }

    pub fn default_matrix(index: usize, ops: f64) -> Self {
        Self::matrix(MatrixInstruction::default_mode(index), ops)
    }

    pub fn unpriced_residual(ops: f64) -> Self {
        Self {
            matrix: MatrixDemand::None,
            vector_fp32_ops: 0.0,
            unpriced_residual_ops: norm_zero(ops),
        }
    }

    pub fn add_vector_fp32(&mut self, ops: f64) {
        if ops != 0.0 {
            self.vector_fp32_ops = norm_zero(self.vector_fp32_ops + ops);
        }
    }

    pub fn add_matrix(&mut self, instruction: MatrixInstruction, ops: f64) {
        self.matrix.add(instruction, norm_zero(ops));
    }

    pub fn add_unpriced_residual(&mut self, ops: f64) {
        if ops != 0.0 {
            self.unpriced_residual_ops = norm_zero(self.unpriced_residual_ops + ops);
        }
    }

    pub fn merge_from(&mut self, other: &Self) {
        self.matrix.merge_from(&other.matrix);
        self.add_vector_fp32(other.vector_fp32_ops);
        self.add_unpriced_residual(other.unpriced_residual_ops);
    }

    pub fn combine(&self, other: &Self) -> Self {
        let mut out = self.clone();
        out.merge_from(other);
        out
    }

    pub fn clear(&mut self) {
        *self = Self::zero();
    }

    pub fn matrix_atoms(&self) -> &[(MatrixInstruction, f64)] {
        self.matrix.as_slice()
    }

    pub fn vector_fp32_ops(&self) -> f64 {
        self.vector_fp32_ops
    }

    pub fn unpriced_residual_ops(&self) -> f64 {
        self.unpriced_residual_ops
    }

    pub fn matrix_ops(&self) -> f64 {
        self.matrix_atoms().iter().map(|&(_, ops)| ops).sum()
    }

    pub fn total_flops(&self) -> f64 {
        self.matrix_ops() + self.vector_fp32_ops + self.unpriced_residual_ops
    }

    pub fn uses_matrix_unit(&self) -> bool {
        !self.matrix_atoms().is_empty()
    }

    pub fn is_empty(&self) -> bool {
        self.matrix_atoms().is_empty()
            && self.vector_fp32_ops == 0.0
            && self.unpriced_residual_ops == 0.0
    }

    pub fn has_unmeasured_matrix(&self) -> bool {
        self.matrix_atoms()
            .iter()
            .any(|&(instr, ops)| ops > 0.0 && !instr.is_measured())
    }

    pub fn has_unpriced_compute(&self) -> bool {
        self.unpriced_residual_ops > 0.0 || self.has_unmeasured_matrix()
    }

    pub fn validate(&self, context: &str) -> Result<(), String> {
        if !self.vector_fp32_ops.is_finite() || self.vector_fp32_ops < 0.0 {
            return Err(format!(
                "{context}: vector_fp32_ops ({}) must be finite and >= 0",
                self.vector_fp32_ops
            ));
        }
        if !self.unpriced_residual_ops.is_finite() || self.unpriced_residual_ops < 0.0 {
            return Err(format!(
                "{context}: unpriced_residual_ops ({}) must be finite and >= 0",
                self.unpriced_residual_ops
            ));
        }
        for &(instr, ops) in self.matrix_atoms() {
            if !ops.is_finite() || ops < 0.0 {
                return Err(format!(
                    "{context}: matrix atom {:?} ops ({ops}) must be finite and >= 0",
                    instr
                ));
            }
        }
        let total = self.total_flops();
        if !total.is_finite() || total < 0.0 {
            return Err(format!(
                "{context}: total_flops ({total}) must be finite and >= 0"
            ));
        }
        Ok(())
    }

    /// Sufficient componentwise comparison for every assignment of missing
    /// service rates. Any positive `unpriced_residual_ops` on `self` cannot be
    /// proven bounded by `other`, and each matrix atom `(index, mode)` in `self`
    /// must be matched by at least as many ops of the exact same `(index, mode)`
    /// in `other`.
    pub(crate) fn no_greater_than(&self, other: &Self) -> bool {
        if self.unpriced_residual_ops > 0.0 || self.vector_fp32_ops > other.vector_fp32_ops {
            return false;
        }
        let other_atoms = other.matrix_atoms();
        for &(instr, ops) in self.matrix_atoms() {
            let Ok(pos) = other_atoms.binary_search_by_key(&instr, |&(k, _)| k) else {
                return false;
            };
            if ops > other_atoms[pos].1 {
                return false;
            }
        }
        true
    }

    pub(crate) fn bits_signature(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.vector_fp32_ops.to_bits().hash(&mut h);
        self.unpriced_residual_ops.to_bits().hash(&mut h);
        let atoms = self.matrix_atoms();
        atoms.len().hash(&mut h);
        for &(instr, ops) in atoms {
            instr.hash(&mut h);
            ops.to_bits().hash(&mut h);
        }
        h.finish()
    }

    /// Resolve every matrix term via `resolve_mode`: matching atoms receive the
    /// returned `MatrixMode`; unverified atoms demote their ops into
    /// `unpriced_residual_ops` (fail-closed `Rate::UNSUPPORTED`).
    fn resolve_matrix_atoms(&mut self, mut resolve_mode: impl FnMut(MatrixInstruction) -> Option<MatrixMode>) {
        let old = std::mem::take(&mut self.matrix);
        for &(atom, ops) in old.as_slice() {
            if let Some(mode) = resolve_mode(atom) {
                self.matrix.add(MatrixInstruction { index: atom.index, mode }, ops);
            } else {
                self.add_unpriced_residual(ops);
            }
        }
    }

    fn demote_vector_to_unpriced(&mut self) {
        let vec_ops = std::mem::replace(&mut self.vector_fp32_ops, 0.0);
        self.add_unpriced_residual(vec_ops);
    }

    #[cfg(test)]
    pub(crate) fn realize_default_matrices(&mut self) {
        self.resolve_matrix_atoms(|_| Some(MatrixMode::Default));
    }
}

impl crate::ResolvedLaunchPayload {
    /// Bind each matrix claim on this physical launch to the realized
    /// pipeline(s). MatrixAtomSpec equality covers both input types,
    /// accumulator, saturation, scales, scope, execution mode, layout and
    /// loaders. Vector FP32 ALU work and any already unpriced residual ops are
    /// preserved intact alongside resolved matrix atoms.
    ///
    /// Multiple distinct realized pipelines in one launch (e.g. a tile MMA
    /// pipeline plus a FlashAttention MMA plan) are preserved as a set of
    /// realized atoms rather than collapsed to `None`. For multi-launch
    /// alternatives, only this launch's own `launch_payload` and matching
    /// `launch_index` phases are updated — never cross-contaminating sibling
    /// launches' expected site sets.
    pub fn resolve_matrix_service(&mut self, device: &DeviceSpec) {
        let mut realized_atoms: [Option<&MatrixAtomSpec>; 2] = [None; 2];
        let mut realized_count = 0usize;
        if let Some(tile) = &self.tile_pipeline {
            realized_atoms[realized_count] = Some(&tile.mma);
            realized_count += 1;
        }
        if let Some(fa) = &self.flash_attention_mma {
            if let crate::FlashAttentionProduct::Matrix(atom) = &fa.product {
                if !realized_atoms[..realized_count].contains(&Some(atom)) {
                    realized_atoms[realized_count] = Some(atom);
                    realized_count += 1;
                }
            }
        }
        let realized = &realized_atoms[..realized_count];
        let has_realized = !realized.is_empty();
        let exact = self.exact_math
            || self.coordinate_map_override.as_ref().is_some_and(|map| {
                map.root_mode.reduction_order() == crate::ReductionOrder::ExactSerial
            });
        let target_mode = if exact {
            MatrixMode::Exact
        } else {
            MatrixMode::Default
        };
        let launch_index = self.launch_payload.launch_index;
        let resolve_spec = |spec: &mut PhysicalCandidateSpec| {
            let subgroup_width = spec.subgroup_width;
            let matches_actual = |atom: MatrixInstruction| -> bool {
                let Some(spec_atom) = device.capabilities().matrix_atoms.get(atom.index) else {
                    return false;
                };
                realized.iter().flatten().any(|&actual| {
                    spec_atom == actual
                        && actual
                            .required_subgroup_size
                            .unwrap_or_else(|| {
                                device.capabilities().subgroup.fixed_width_or_scalar()
                            })
                            == subgroup_width
                })
            };
            if spec.compute.matrix_atoms().is_empty() {
                if has_realized {
                    spec.compute.demote_vector_to_unpriced();
                }
            } else {
                spec.compute
                    .resolve_matrix_atoms(|atom| matches_actual(atom).then_some(target_mode));
            }
        };

        resolve_spec(&mut self.launch_payload.physical_spec);
        for phase in &mut self.launch_payload.phases {
            if let Some(phase_spec) = phase.launch_spec.as_mut() {
                resolve_spec(phase_spec);
            }
        }
        for phase in &mut self.alternative.phases {
            if phase.launch_index == launch_index {
                if let Some(phase_spec) = phase.launch_spec.as_mut() {
                    resolve_spec(phase_spec);
                }
            }
        }

        let single_launch = self
            .alternative
            .phases
            .iter()
            .all(|p| p.launch_index == launch_index);
        if single_launch {
            resolve_spec(&mut self.alternative.physical_spec);
        }
    }
}

/// Actual dynamic work demands on hardware services for one launch or phase.
///
/// Tracks actual dynamic load/store bytes and arithmetic ops — never allocation
/// proxies such as `allocated_smem * barrier_count * 0.5`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceServiceDemand {
    /// Strict CPU/GPU scalar and packed-dot demands outside the FLOP total.
    pub arithmetic: ArithmeticDemand,
    /// Canonical additive compute demand across matrix atoms, vector FP32 ALU,
    /// and any unpriced residual work.
    pub compute: ComputeDemand,
    /// Interconnect service already priced by the selected transport and algorithm.
    pub link_us: f64,
    /// Actual dynamic global DRAM bytes transferred (useful + service bytes).
    pub dram_bytes: u64,
    /// Actual dynamic L2 / SLC bytes transferred (useful + service bytes).
    pub l2_bytes: u64,
    /// Actual dynamic dedicated workgroup / shared-memory read bytes.
    pub smem_read_bytes: u64,
    /// Actual dynamic dedicated workgroup / shared-memory write bytes.
    pub smem_write_bytes: u64,
    /// Actual dynamic LSU / L1 service bytes (e.g. cache-backed workgroup traffic).
    pub lsu_service_bytes: u64,
    /// Number of dynamic CTA/threadgroup barriers along the critical path per wave.
    pub barrier_count: EventDemand,
    /// Number of dynamic subgroup-local barriers along the critical subgroup path per wave.
    pub subgroup_barriers: EventDemand,
    /// Number of kernel launches billed on this phase/node.
    pub launch_count: u32,
    /// Wave quantization / finite-concurrency efficiency in `(0.0, 1.0]`.
    pub wave_efficiency: f64,
    /// Number of sequential CTA waves (`>= 1.0`).
    pub waves: f64,
}

impl ResourceServiceDemand {
    /// Materializations may only overlap cache and external traffic if the
    /// machine actually exposes separate levels.
    fn on_device(mut self, resources: &crate::physics::ResourceGraph) -> Result<Self, String> {
        if !resources.has_distinct_l2() {
            self.dram_bytes = self.dram_bytes.checked_add(self.l2_bytes)
                .ok_or_else(|| "combined backing-memory traffic exceeds u64".to_string())?;
            self.l2_bytes = 0;
        }
        Ok(self)
    }
}

impl Default for ResourceServiceDemand {
    fn default() -> Self {
        Self {
            arithmetic: Default::default(),
            compute: ComputeDemand::zero(),
            link_us: 0.0,
            dram_bytes: 0,
            l2_bytes: 0,
            smem_read_bytes: 0,
            smem_write_bytes: 0,
            lsu_service_bytes: 0,
            barrier_count: EventDemand::Exact(0),
            subgroup_barriers: EventDemand::Inapplicable,
            launch_count: 0,
            wave_efficiency: 1.0,
            waves: 1.0,
        }
    }
}

/// Borrowed zero-allocation view of [`ComputeDemand`] used by [`price_services_ref`].
#[derive(Clone, Copy, Debug)]
struct ComputeDemandRef<'a> {
    matrix: &'a [(MatrixInstruction, f64)],
    vector_fp32_ops: f64,
    unpriced_residual_ops: f64,
}

impl<'a> ComputeDemandRef<'a> {
    #[inline]
    fn from_demand(demand: &'a ComputeDemand, extra_vector_fp32: f64) -> Self {
        let vector_fp32_ops = if extra_vector_fp32 != 0.0 {
            norm_zero(demand.vector_fp32_ops + extra_vector_fp32)
        } else {
            demand.vector_fp32_ops
        };
        Self {
            matrix: demand.matrix.as_slice(),
            vector_fp32_ops,
            unpriced_residual_ops: demand.unpriced_residual_ops,
        }
    }

    #[inline]
    fn matrix_atoms(&self) -> &'a [(MatrixInstruction, f64)] {
        self.matrix
    }

    #[inline]
    fn vector_fp32_ops(&self) -> f64 {
        self.vector_fp32_ops
    }

    #[inline]
    fn unpriced_residual_ops(&self) -> f64 {
        self.unpriced_residual_ops
    }

    #[inline]
    fn total_flops(&self) -> f64 {
        let matrix_ops: f64 = self.matrix.iter().map(|&(_, ops)| ops).sum();
        matrix_ops + self.vector_fp32_ops + self.unpriced_residual_ops
    }

    /// Zero-allocation fast-path validation; formats diagnostic string only on error.
    fn validate(&self, context: &str) -> Result<(), String> {
        if !self.vector_fp32_ops.is_finite() || self.vector_fp32_ops < 0.0 {
            return Err(format!(
                "{context}: vector_fp32_ops ({}) must be finite and >= 0",
                self.vector_fp32_ops
            ));
        }
        if !self.unpriced_residual_ops.is_finite() || self.unpriced_residual_ops < 0.0 {
            return Err(format!(
                "{context}: unpriced_residual_ops ({}) must be finite and >= 0",
                self.unpriced_residual_ops
            ));
        }
        for &(instr, ops) in self.matrix {
            if !ops.is_finite() || ops < 0.0 {
                return Err(format!(
                    "{context}: matrix atom {:?} ops ({ops}) must be finite and >= 0",
                    instr
                ));
            }
        }
        let total = self.total_flops();
        if !total.is_finite() || total < 0.0 {
            return Err(format!(
                "{context}: total_flops ({total}) must be finite and >= 0"
            ));
        }
        Ok(())
    }

    /// Fast boolean check with zero formatting/allocation on the happy path.
    #[inline]
    fn is_valid(&self) -> bool {
        if !self.vector_fp32_ops.is_finite() || self.vector_fp32_ops < 0.0 {
            return false;
        }
        if !self.unpriced_residual_ops.is_finite() || self.unpriced_residual_ops < 0.0 {
            return false;
        }
        for &(_, ops) in self.matrix {
            if !ops.is_finite() || ops < 0.0 {
                return false;
            }
        }
        let total = self.total_flops();
        total.is_finite() && total >= 0.0
    }
}

/// Borrowed zero-allocation service demand used by the single-owner pricing core.
#[derive(Clone, Copy, Debug)]
struct ServiceDemandRef<'a> {
    arithmetic: ArithmeticDemand,
    compute: ComputeDemandRef<'a>,
    link_us: f64,
    dram_bytes: u64,
    l2_bytes: u64,
    smem_read_bytes: u64,
    smem_write_bytes: u64,
    lsu_service_bytes: u64,
    barrier_count: EventDemand,
    subgroup_barriers: EventDemand,
    launch_count: u32,
    wave_efficiency: f64,
    waves: f64,
}

impl<'a> ServiceDemandRef<'a> {
    fn from_demand(demand: &'a ResourceServiceDemand) -> Self {
        Self {
            arithmetic: demand.arithmetic,
            compute: ComputeDemandRef::from_demand(&demand.compute, 0.0),
            link_us: demand.link_us,
            dram_bytes: demand.dram_bytes,
            l2_bytes: demand.l2_bytes,
            smem_read_bytes: demand.smem_read_bytes,
            smem_write_bytes: demand.smem_write_bytes,
            lsu_service_bytes: demand.lsu_service_bytes,
            barrier_count: demand.barrier_count,
            subgroup_barriers: demand.subgroup_barriers,
            launch_count: demand.launch_count,
            wave_efficiency: demand.wave_efficiency,
            waves: demand.waves,
        }
    }

    #[inline]
    fn on_device(mut self, has_distinct_l2: bool) -> Result<Self, String> {
        if !has_distinct_l2 {
            self.dram_bytes = self
                .dram_bytes
                .checked_add(self.l2_bytes)
                .ok_or_else(|| "combined backing-memory traffic exceeds u64".to_string())?;
            self.l2_bytes = 0;
        }
        Ok(self)
    }
}

/// Independent sample extrema through the monotone pricing expression.
/// These are sensitivity scenarios, never guarantees about a future run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResponsePoint { Nominal, Fast, Slow }

impl ResponsePoint {
    fn coefficient(self, samples: seismic_operand::SampledRate, event: bool) -> f64 {
        match (self, event) {
            (Self::Nominal, _) => samples.nominal(),
            (Self::Fast, true) | (Self::Slow, false) => samples.lo(),
            (Self::Fast, false) | (Self::Slow, true) => samples.hi(),
        }
    }
}

pub use seismic_measure::pricing::MissingServiceRates;
use seismic_measure::pricing::PriceError;

/// Full-device equivalent microseconds of work. Equal elapsed times can
/// consume completely different services. Adding another independent launch
/// can expose any one of these resources as the bottleneck.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeviceServiceLoad {
    /// Times below are subtotals until this set is empty. A subtotal alone
    /// can neither disqualify a candidate nor prove its superiority.
    pub missing: MissingServiceRates,
    pub vector_fp32_us: f64,
    /// Serialized scalar chain, measured at each packet occupancy.
    pub scalar_us: f64,
    pub matrix_fp_us: f64,
    pub matrix_s8_us: f64,
    pub dram_bytes: u64,
    pub l2_bytes: u64,
    /// Bytes serviced, including repeated accesses, without tier attribution.
    pub working_set_bytes: u64,
    /// Repeat-pass bytes whose paired marginal contrast was unresolved (never zeroed).
    pub unresolved_repeat_bytes: u64,
    /// Minimum unavoidable external DRAM bytes across a bounded cache residency cut
    /// (`max(0, Q_min - C)` under `ReadPattern::Repeated`).
    pub residency_cut_dram_bytes: u64,
    /// True when at least one demanded memory timing included dispatch latency
    /// (`includes_dispatch()`), whose universally safe additive parallel memory-time
    /// contribution in a Jackson cut is `0.0` (unresolved parallel forecast, M1b).
    pub unresolved_inclusive_memory: bool,
    /// At least one demanded service has a nonconstant measured response.
    pub varies: bool,
    /// True when at least one demanded launch used an amortized-batch dispatch estimate.
    pub amortized_launch: bool,
    /// A modeled working set outside the traversal samples uses endpoint
    /// extrapolation. It is not an observation at the requested size.
    pub extrapolated_working_set: bool,
    /// Slow scenario only. Shared-path demand remains observable without
    /// relabeling any workgroup accesses as external bytes.
    pub serialize_workgroup: bool,
    pub working_set_us: f64,
    pub dram_us: f64,
    pub l2_us: f64,
    pub smem_us: f64,
    pub lsu_us: f64,
    pub occupied_sm_us: f64,
    /// Device-wide issue work. Dependency latency belongs only on the span.
    pub group_issue_us: f64,
    pub fma_wave_us: f64,
}

pub(crate) const SERVICE_COUNT: usize = 13;

impl DeviceServiceLoad {
    pub(crate) fn components(self) -> [f64; SERVICE_COUNT] {
        let Self {
            vector_fp32_us, matrix_fp_us, matrix_s8_us, dram_us, l2_us, working_set_us, smem_us, lsu_us,
            occupied_sm_us, ..
        } = self;
        let shared_us = if self.serialize_workgroup {
            smem_us + dram_us.max(l2_us).max(working_set_us).max(lsu_us)
        } else { 0. };
        [vector_fp32_us, self.scalar_us, matrix_fp_us, matrix_s8_us, dram_us, l2_us,
            working_set_us, smem_us, lsu_us, occupied_sm_us, shared_us, self.group_issue_us, self.fma_wave_us]
    }

    pub fn bottleneck_us(self) -> f64 {
        self.components().into_iter().fold(0.0, f64::max)
    }

    pub(crate) fn no_more_than_or_hidden_by(self, other: Self, release: f64) -> bool {
        self.components().into_iter().zip(other.components())
            .all(|(a, b)| a <= b.max(release))
    }
}

impl std::ops::AddAssign for DeviceServiceLoad {
    fn add_assign(&mut self, other: Self) {
        self.missing |= other.missing;
        self.vector_fp32_us += other.vector_fp32_us;
        self.scalar_us += other.scalar_us;
        self.matrix_fp_us += other.matrix_fp_us;
        self.matrix_s8_us += other.matrix_s8_us;
        self.varies |= other.varies;
        self.unresolved_inclusive_memory |= other.unresolved_inclusive_memory;
        self.amortized_launch |= other.amortized_launch;
        self.extrapolated_working_set |= other.extrapolated_working_set;
        self.serialize_workgroup |= other.serialize_workgroup;
        self.working_set_us += other.working_set_us;
        for (bytes, extra) in [
            (&mut self.working_set_bytes, other.working_set_bytes),
            (&mut self.unresolved_repeat_bytes, other.unresolved_repeat_bytes),
            (&mut self.residency_cut_dram_bytes, other.residency_cut_dram_bytes),
            (&mut self.dram_bytes, other.dram_bytes),
            (&mut self.l2_bytes, other.l2_bytes),
        ] {
            if let Some(total) = bytes.checked_add(extra) {
                *bytes = total;
            } else {
                self.missing |= MissingServiceRates::TRANSFER;
            }
        }
        self.dram_us += other.dram_us;
        self.l2_us += other.l2_us;
        self.smem_us += other.smem_us;
        self.lsu_us += other.lsu_us;
        self.occupied_sm_us += other.occupied_sm_us;
        self.group_issue_us += other.group_issue_us;
        self.fma_wave_us += other.fma_wave_us;
    }
}

/// The portion of device capacity one launch can use. Occupancy changes
/// elapsed time without changing bytes transferred or instructions issued.
#[derive(Clone, Copy)]
struct LaunchUtilization {
    execution: ExecutionUtilization,
    stream: f64,
    local: f64,
    resident: f64,
    /// Per-pipe lane-masking efficiency multiplier applied only to CPU vector
    /// SIMD issue (`1.0` on GPU and unconditioned projections).
    vector_lane_efficiency: f64,
}

impl LaunchUtilization {
    fn unconditioned(physics: &DevicePhysics) -> Self {
        let execution = match physics.execution() {
            ExecutionPhysics::Cpu(_) => ExecutionUtilization::Cpu { physical_ctas: None },
            ExecutionPhysics::Gpu(_) => ExecutionUtilization::Gpu {
                physical_ctas: 0,
                gpu_fma: GpuFma::NONE,
            },
        };
        Self {
            execution,
            stream: 1.0,
            local: 1.0,
            resident: 0.0,
            vector_lane_efficiency: 1.0,
        }
    }
}

/// Evaluated per-service times and critical-path total returned by [`evaluate_resource_services`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResourceServiceBreakdown {
    pub working_set_us: f64,
    pub compute_us: f64,
    pub dram_us: f64,
    pub l2_us: f64,
    pub smem_us: f64,
    pub lsu_us: f64,
    /// Overlapped memory bottleneck across independent memory services:
    /// `max(dram_us, l2_us, working_set_us, smem_us, lsu_us)`.
    pub memory_us: f64,
    pub link_us: f64,
    pub barrier_us: f64,
    pub launch_us: f64,
    /// Provenance of the launch dispatch latency estimate (orthogonal to `includes_dispatch`).
    pub launch_origin: DispatchEstimatorOrigin,
    /// Portion of launch already covered by an inclusive service window.
    pub overlapped_launch_us: f64,
    /// Exact dispatch-exclusive incremental path `max(incremental_us, link_us)` before launch.
    pub incremental_path_us: f64,
    /// Exact dispatch-inclusive service window competing against `incremental_path_us + launch_us`.
    pub inclusive_window_us: f64,
    /// Largest achieved barrier protocol window when an exclusive slope
    /// was unidentifiable. Distinct from the incremental barrier service.
    pub inclusive_barrier_us: f64,
    /// Serial sum of observed incremental work plus one dispatch window.
    pub serial_service_us: f64,
    /// Serialized barriers plus max(inclusive service, launch + incremental work).
    pub total_us: f64,
}

/// Compare two rival launch/submission breakdowns inside a shared
/// [`seismic_operand::AmortizedBatchWorld`] (`Y_n = h + n * a`, `h >= 0`),
/// carrying `(h, a)` as shared world uncertainty so rivals are compared in the
/// SAME world (M1b: never treating unidentifiable `a` vs `h` as independent
/// per-launch additive variation).
pub fn compare_amortized_launch_rivals(
    world: seismic_operand::AmortizedBatchWorld,
    left: (&ResourceServiceBreakdown, u32, u32),
    right: (&ResourceServiceBreakdown, u32, u32),
) -> seismic_operand::SameWorldOrder {
    let to_obj = |(cost, submissions, launches): (&ResourceServiceBreakdown, u32, u32)| {
        seismic_operand::AmortizedWorldObjective {
            inclusive_us: cost.inclusive_window_us,
            incremental_us: cost.incremental_path_us,
            barrier_us: cost.barrier_us,
            submission_headers: submissions,
            launch_count: launches,
        }
    };
    world.compare_rivals(to_obj(left), to_obj(right))
}

/// Single authoritative resource-service evaluator shared by `seismic-schedule`
/// (`planner.rs`) and `seismic-runtime` (`execution/quote.rs`).
///
/// Service composition rules:
/// - Demands on the **same** hardware service **sum** (e.g. dedicated SMEM reads
///   + writes on the SMEM service; all dynamic bytes on DRAM; all dynamic bytes on
///   L2; all dynamic bytes on LSU/L1).
/// - Independent services overlap. Achieved throughput measured over a
///   complete dispatch competes against the incremental path including
///   dispatch. An unresolved barrier window contributes one competing
///   inclusive measurement. Its exclusive time is varied from zero to the
///   entire observed interval when propagating sensitivity.
///   `total = max(inclusive, launch + max(incremental, link)) + barriers`.
/// - No blanket occupancy knee/floor double-penalties; finite concurrency enters
///   solely through `wave_efficiency` and `waves` (or rates already conditioned on
///   occupancy).
/// - A positive matrix demand requires the exact supported instruction.
pub fn evaluate_resource_services(
    demand: &ResourceServiceDemand,
    rates: &DevicePhysics,
) -> Result<ResourceServiceBreakdown, String> {
    let (cost, load) = project_resource_services(demand, rates)?;
    if !load.missing.is_empty() {
        return Err(format!("unknown service rates for requested work: {:?}", load.missing));
    }
    Ok(cost)
}

/// Price the known part of a demand and expose any missing rates. A caller
/// needing a complete duration should use [`evaluate_resource_services`].
pub fn project_resource_services(
    demand: &ResourceServiceDemand,
    rates: &DevicePhysics,
) -> Result<(ResourceServiceBreakdown, DeviceServiceLoad), String> {
    let graph = default_resource_graph_for_device(rates);
    price_services(
        demand,
        rates,
        &graph,
        ResponsePoint::Nominal,
        LaunchUtilization::unconditioned(rates),
        ReadPattern::SinglePass,
    )
    .map(|(price, load, _)| (price, load))
}

/// The same byte volume can represent different operations. Repetition
/// within a dispatch uses the paired marginal. A materialized wire is
/// visited in separate dispatches, each against the wire's live footprint.
#[derive(Clone, Copy)]
enum ReadPattern {
    SinglePass,
    Repeated { known: u64, possible: u64 },
    Wire { distinct_bytes: u64 },
}

impl ReadPattern {
    fn curve(self, physics: &DevicePhysics) -> Option<&seismic_operand::OperationalReads> {
        match self {
            Self::SinglePass if physics.memory().is_attributed() => None,
            Self::SinglePass | Self::Repeated { .. } | Self::Wire { .. } => {
                Some(physics.memory().curve())
            }
        }
    }

    /// Residency cut lower bound on unavoidable external DRAM bytes crossing a
    /// cache of capacity `capacity_bytes`: `max(0, Q_min - C)` (M3 / M1b).
    const fn residency_cut_bytes(self, footprint: u64, capacity_bytes: u64) -> u64 {
        let min_distinct = match self {
            Self::SinglePass => footprint,
            Self::Repeated { possible, .. } => footprint.saturating_sub(possible),
            Self::Wire { distinct_bytes } => distinct_bytes,
        };
        min_distinct.saturating_sub(capacity_bytes)
    }
}

fn gpu_scalar_samples(
    gpu: &seismic_operand::GpuPhysics,
    op: CpuScalarOp,
) -> Option<seismic_operand::SampledRate> {
    use CpuScalarOp::*;
    let rates = gpu.scalar();
    match op {
        StrictDivF32 => Some(rates.universal(GpuUniversalScalarOp::StrictDivF32)),
        StrictSqrtF32 => Some(rates.universal(GpuUniversalScalarOp::StrictSqrtF32)),
        StrictNegF32 => Some(rates.universal(GpuUniversalScalarOp::StrictNegF32)),
        StrictExpF32 => Some(rates.universal(GpuUniversalScalarOp::StrictExpF32)),
        StrictMaxF32 => Some(rates.universal(GpuUniversalScalarOp::StrictMaxF32)),
        StrictTanhF32 => Some(rates.universal(GpuUniversalScalarOp::StrictTanhF32)),
        StrictUpperF32 => Some(rates.universal(GpuUniversalScalarOp::StrictUpperF32)),
        StrictLowerF32 => Some(rates.universal(GpuUniversalScalarOp::StrictLowerF32)),
        F16Roundtrip => Some(rates.universal(GpuUniversalScalarOp::F16Roundtrip)),
        Bf16Roundtrip => Some(rates.universal(GpuUniversalScalarOp::Bf16Roundtrip)),
        I32ToF32 => Some(rates.universal(GpuUniversalScalarOp::I32ToF32)),
        RhtSign => Some(rates.universal(GpuUniversalScalarOp::RhtSign)),
        RsqrtF32 => Some(rates.universal(GpuUniversalScalarOp::RsqrtF32)),
        DivF32 => Some(rates.universal(GpuUniversalScalarOp::DivF32)),
        Exp2F32 => Some(rates.universal(GpuUniversalScalarOp::Exp2F32)),
        BitOrU32 => Some(rates.universal(GpuUniversalScalarOp::BitOrU32)),
        CmpSelectF32 => Some(rates.universal(GpuUniversalScalarOp::CmpSelectF32)),
        CmpSelectI32 => Some(rates.universal(GpuUniversalScalarOp::CmpSelectI32)),
        F16ToF32 => rates.f16_storage().map(|r| r.f16_to_f32()),
        F32ToF16 => rates.f16_storage().map(|r| r.f32_to_f16()),
        Bf16ToF32 => rates.bf16_widen().map(|r| r.rate()),
        F32ToBf16 => rates.bf16_narrow().map(|r| r.rate()),
        DivI32 | RemI32 => None,
    }
}

#[derive(Clone, Copy, Debug)]
enum BillChannel {
    Compute,
    WorkgroupMemory,
    ExternalMemory,
    Barrier,
}

fn price_services(
    demand: &ResourceServiceDemand,
    physics: &DevicePhysics,
    graph: &crate::physics::ResourceGraph,
    point: ResponsePoint,
    utilization: LaunchUtilization,
    pattern: ReadPattern,
) -> Result<(ResourceServiceBreakdown, DeviceServiceLoad, ThroughputTerm), String> {
    let borrowed = ServiceDemandRef::from_demand(demand);
    price_services_ref(&borrowed, physics, graph, point, utilization, pattern)
}

fn price_services_ref(
    demand: &ServiceDemandRef<'_>,
    physics: &DevicePhysics,
    graph: &crate::physics::ResourceGraph,
    point: ResponsePoint,
    utilization: LaunchUtilization,
    pattern: ReadPattern,
) -> Result<(ResourceServiceBreakdown, DeviceServiceLoad, ThroughputTerm), String> {
    demand.compute.validate("ResourceServiceDemand::compute")?;
    if !demand.link_us.is_finite() || demand.link_us < 0.0 {
        return Err("ResourceServiceDemand::link_us must be finite and >= 0".into());
    }
    if !demand.wave_efficiency.is_finite()
        || demand.wave_efficiency <= 0.0
        || demand.wave_efficiency > 1.0
    {
        return Err(format!(
            "ResourceServiceDemand::wave_efficiency ({}) must be in (0, 1]",
            demand.wave_efficiency
        ));
    }
    if !demand.waves.is_finite() || demand.waves < 1.0 {
        return Err(format!(
            "ResourceServiceDemand::waves ({}) must be finite and >= 1",
            demand.waves
        ));
    }
    // Project the terms we can price. The evaluator returns the missing
    // coefficients alongside the subtotal, even if a known term dominates
    // this projection. A positive demand with no rate is never a free service.
    let mut missing = MissingServiceRates::default();
    let mut rate_term = ThroughputTerm::default();
    let mut varies = false;
    let mut inclusive_us = 0.0_f64;
    let mut pure_inclusive_us = 0.0_f64;
    let mut incremental_us = 0.0_f64;
    let mut incremental_sum = 0.0_f64;
    let mut inclusive_barrier_us = 0.0_f64;
    let mut external_incremental = 0.0_f64;
    let mut external_inclusive = 0.0_f64;
    let mut workgroup_inclusive = false;
    use MissingServiceRates as Rate;

    let bill_rate = |quantity: f64,
                     samples: seismic_operand::SampledRate,
                     util: f64,
                     channel: BillChannel|
     -> Result<(f64, f64, bool, bool), String> {
        if quantity == 0.0 {
            return Ok((0.0, 0.0, false, false));
        }
        let event = matches!(channel, BillChannel::Barrier);
        let mut rate_varies = samples.lo() != samples.hi();
        let inclusive = samples.includes_dispatch();
        let rate = point.coefficient(samples, event);
        let coefficient = if event { rate / 1000.0 } else { rate * 1000.0 };
        if !coefficient.is_finite() || coefficient < 0.0 || (!event && coefficient == 0.0) {
            return Err(format!("invalid service calibration {channel:?}: {coefficient}"));
        }
        let work = if event { quantity * coefficient } else { quantity / coefficient };
        // A complete-dispatch measurement cannot identify how much of the
        // interval slows down on an underfilled grid. Nominally use the
        // observed window. Include full underfill in the slow scenario.
        let duration = if inclusive && util < 1. {
            rate_varies = true;
            if matches!(point, ResponsePoint::Slow) { work / util } else { work }
        } else {
            work / util
        };
        Ok((work, duration, inclusive, rate_varies))
    };

    // Physical compute pipe buckets: [0 = VectorFp32, 1 = MatrixFp, 2 = MatrixS8].
    // Terms targeting the same physical pipe ADD service (`+=`) before
    // independent pipes compete by `max` (optimistic) or serialize (`Slow`).
    const BUCKET_VECTOR: usize = 0;
    const BUCKET_MATRIX_FP: usize = 1;
    const BUCKET_MATRIX_S8: usize = 2;
    let mut bucket_diff_work = [0.0_f64; 3];
    let mut bucket_inc_work_sum = [0.0_f64; 3];
    let mut bucket_inc_work_max = [0.0_f64; 3];
    let mut bucket_diff_us = [0.0_f64; 3];
    let mut bucket_inc_sum = [0.0_f64; 3];
    let mut bucket_inc_max = [0.0_f64; 3];
    let mut bucket_inc_count = [0_u32; 3];
    let mut amx_active = [false; 3];
    let mut unmeasured_matrix_buckets = [false; 3];
    let mut unmeasured_matrix_count = 0usize;
    let mut tile_session: Option<(f64, bool)> = None;

    if demand.compute.vector_fp32_ops() > 0.0 {
        let vector_util = demand.wave_efficiency * utilization.vector_lane_efficiency;
        let (work, duration, inclusive, rate_varies) = bill_rate(
            demand.compute.vector_fp32_ops(),
            physics.vector_f32_samples(),
            vector_util,
            BillChannel::Compute,
        )?;
        varies |= rate_varies;
        if inclusive {
            bucket_inc_count[BUCKET_VECTOR] += 1;
            bucket_inc_work_sum[BUCKET_VECTOR] += work;
            bucket_inc_work_max[BUCKET_VECTOR] = bucket_inc_work_max[BUCKET_VECTOR].max(work);
            bucket_inc_sum[BUCKET_VECTOR] += duration;
            bucket_inc_max[BUCKET_VECTOR] = bucket_inc_max[BUCKET_VECTOR].max(duration);
        } else {
            bucket_diff_work[BUCKET_VECTOR] += work;
            bucket_diff_us[BUCKET_VECTOR] += duration;
            incremental_sum += duration;
        }
    }

    for &(atom, ops) in demand.compute.matrix_atoms() {
        let matrix = physics
            .resolve_matrix(atom.index)
            .ok_or_else(|| format!("matrix atom {} absent from calibration", atom.index))?;
        let bucket = if matrix.atom().acc == MatrixElem::S32 {
            BUCKET_MATRIX_S8
        } else {
            BUCKET_MATRIX_FP
        };
        if matrix
            .atom()
            .amx_input(&physics.spec().capabilities().execution_mode_edges)
            .is_some()
        {
            amx_active[bucket] = true;
            if tile_session.is_none() {
                let ExecutionUtilization::Cpu { physical_ctas } = utilization.execution else {
                    return Err("AMX pricing requires CPU execution utilization".into());
                };
                let ctas = physical_ctas.ok_or("AMX pricing requires a bound physical grid")?;
                let ExecutionPhysics::Cpu(cpu) = physics.execution() else {
                    return Err("AMX tile session requires CPU execution physics".into());
                };
                let rate = cpu
                    .tile_session
                    .ok_or("AMX tile session rate absent from CPU calibration")?;
                let work = ctas as f64 / (point.coefficient(rate, false) * 1000.);
                tile_session = Some((work, rate.lo() != rate.hi()));
            }
        }
        if atom.mode == MatrixMode::Default {
            let (work, duration, inclusive, rate_varies) = bill_rate(
                ops,
                matrix.ops_per_ns(),
                demand.wave_efficiency,
                BillChannel::Compute,
            )?;
            varies |= rate_varies;
            if inclusive {
                bucket_inc_count[bucket] += 1;
                bucket_inc_work_sum[bucket] += work;
                bucket_inc_work_max[bucket] = bucket_inc_work_max[bucket].max(work);
                bucket_inc_sum[bucket] += duration;
                bucket_inc_max[bucket] = bucket_inc_max[bucket].max(duration);
            } else {
                bucket_diff_work[bucket] += work;
                bucket_diff_us[bucket] += duration;
                incremental_sum += duration;
            }
        } else if ops > 0.0 {
            missing |= Rate::MATRIX_IDENTITY;
            rate_term.record_matrix_identity(atom, ops, demand.wave_efficiency);
            unmeasured_matrix_buckets[bucket] = true;
            unmeasured_matrix_count += 1;
        }
    }

    if demand.compute.unpriced_residual_ops() > 0.0 {
        missing |= Rate::UNSUPPORTED;
        rate_term.invalidate();
    }
    if unmeasured_matrix_count == 0 {
        rate_term.record_unused(Rate::MATRIX_IDENTITY);
    } else if unmeasured_matrix_count > 1 {
        rate_term.invalidate();
    }

    // Setup and release bracket the entire CTA's AMX session ONCE per launch
    // (even when FP and INT8 AMX atoms share the same session), including
    // every K fragment and grid-strided iteration. They cannot overlap its product.
    let (amx_setup_work, amx_setup_us) = if let Some((setup, uncertain)) = tile_session {
        varies |= uncertain;
        let setup_us = setup / demand.wave_efficiency;
        incremental_sum += setup_us;
        if unmeasured_matrix_count > 0 {
            rate_term.invalidate();
        }
        (setup, setup_us)
    } else {
        (0.0, 0.0)
    };
    if (0..3).any(|b| {
        unmeasured_matrix_buckets[b] && (bucket_diff_us[b] > 0.0 || bucket_inc_count[b] > 0)
    }) {
        rate_term.invalidate();
    }

    let mut active_compute_buckets = 0usize;
    let mut has_any_inclusive_compute = false;
    let mut opt_compute_inc = 0.0_f64;
    let mut opt_compute_inc_only = 0.0_f64;
    let mut opt_compute_diff = 0.0_f64;
    let mut opt_compute_total = 0.0_f64;
    let mut ser_compute_inc_only = 0.0_f64;
    let mut ser_compute_diff = 0.0_f64;
    let mut ser_compute_total = 0.0_f64;
    let mut amx_any_active = false;
    let mut amx_has_inc = false;
    let mut amx_opt_inc = 0.0_f64;
    let mut amx_opt_diff = 0.0_f64;
    let mut amx_opt_total = 0.0_f64;
    for b in 0..3 {
        let active = bucket_diff_us[b] > 0.0 || bucket_inc_count[b] > 0 || amx_active[b];
        if !active {
            continue;
        }
        active_compute_buckets += 1;
        let b_inc_only = match bucket_inc_count[b] {
            0 => 0.0,
            1 => {
                has_any_inclusive_compute = true;
                bucket_inc_sum[b]
            }
            _ => {
                has_any_inclusive_compute = true;
                varies = true;
                if matches!(point, ResponsePoint::Fast) {
                    bucket_inc_max[b]
                } else {
                    bucket_inc_sum[b]
                }
            }
        };
        let b_inc = if bucket_inc_count[b] > 0 {
            b_inc_only + bucket_diff_us[b]
        } else {
            0.0
        };
        let b_total = b_inc.max(bucket_diff_us[b]);
        if amx_active[b] {
            amx_any_active = true;
            if bucket_inc_count[b] > 0 {
                amx_has_inc = true;
                amx_opt_inc = amx_opt_inc.max(b_inc);
            }
            amx_opt_diff = amx_opt_diff.max(bucket_diff_us[b]);
            amx_opt_total = amx_opt_total.max(b_total);
        } else {
            opt_compute_inc = opt_compute_inc.max(b_inc);
            opt_compute_diff = opt_compute_diff.max(bucket_diff_us[b]);
            opt_compute_total = opt_compute_total.max(b_total);
        }
        opt_compute_inc_only = opt_compute_inc_only.max(b_inc_only);
        ser_compute_inc_only += b_inc_only;
        ser_compute_diff += bucket_diff_us[b];
        ser_compute_total += b_total;
    }
    if amx_any_active && amx_setup_us > 0.0 {
        if amx_has_inc {
            opt_compute_inc = opt_compute_inc.max(amx_opt_inc + amx_setup_us);
        }
        opt_compute_diff = opt_compute_diff.max(amx_opt_diff + amx_setup_us);
        opt_compute_total = opt_compute_total.max(amx_opt_total + amx_setup_us);
        ser_compute_diff += amx_setup_us;
        ser_compute_total += amx_setup_us;
    }
    if active_compute_buckets >= 2 {
        varies = true;
    }
    if matches!(point, ResponsePoint::Slow)
        && unmeasured_matrix_count > 0
        && active_compute_buckets >= 1
    {
        rate_term.invalidate();
    }
    let (compute_inclusive_us, compute_pure_inclusive_us, compute_incremental_us, compute_us) =
        if matches!(point, ResponsePoint::Slow) && active_compute_buckets >= 2 {
            (
                if has_any_inclusive_compute { ser_compute_total } else { 0.0 },
                ser_compute_inc_only,
                ser_compute_diff,
                ser_compute_total,
            )
        } else {
            (opt_compute_inc, opt_compute_inc_only, opt_compute_diff, opt_compute_total)
        };
    inclusive_us = inclusive_us.max(compute_inclusive_us);
    pure_inclusive_us = pure_inclusive_us.max(compute_pure_inclusive_us);
    incremental_us = incremental_us.max(compute_incremental_us);

    let mut bill_sampled = |quantity: f64,
                            samples: seismic_operand::SampledRate,
                            util: f64,
                            channel: BillChannel|
     -> Result<(f64, f64), String> {
        if quantity == 0.0 {
            return Ok((0.0, 0.0));
        }
        let event = matches!(channel, BillChannel::Barrier);
        let (work, duration, inclusive, rate_varies) = bill_rate(quantity, samples, util, channel)?;
        varies |= rate_varies;
        if event && inclusive {
            // The paired probe could not identify incremental cost.
            // Preserve its whole-protocol observation once at nominal.
            // In the slow scenario serialize the full elapsed windows.
            varies = true;
            inclusive_barrier_us = inclusive_barrier_us.max(duration);
            if !matches!(point, ResponsePoint::Slow) {
                return Ok((0., 0.));
            }
        } else if !event {
            match channel {
                BillChannel::WorkgroupMemory => workgroup_inclusive = inclusive,
                BillChannel::ExternalMemory if !inclusive => {
                    external_incremental = external_incremental.max(duration);
                }
                BillChannel::ExternalMemory => {
                    external_inclusive = external_inclusive.max(duration);
                }
                _ => {}
            }
            if inclusive {
                inclusive_us = inclusive_us.max(duration);
                pure_inclusive_us = pure_inclusive_us.max(duration);
            } else {
                incremental_us = incremental_us.max(duration);
                incremental_sum += duration;
            }
        }
        Ok((work, duration))
    };

    // The curve's coordinate is distinct footprint, while its service
    // volume counts every access. A replay-only stream has no separate
    // first-pass observation and uses its full traversal as the window.
    let mut curve_inclusive = false;
    let mut curve_varies = false;
    let mut extrapolated_working_set = false;
    let mut unresolved_repeat_bytes = 0u64;
    let mut residency_cut_dram_bytes = 0u64;
    let mut residency_cut_dram_us = 0.0_f64;
    let (dram_bytes, l2_bytes, working_set_bytes, working_set) = match pattern.curve(physics) {
        Some(curve) => {
            let (known, possible) = match pattern {
                ReadPattern::Repeated { known, possible } => (known, possible),
                _ => (0, 0),
            };
            let footprint = demand.dram_bytes.checked_add(demand.l2_bytes)
                .ok_or("memory footprint exceeds u64")?;
            let bytes = footprint.checked_add(known).ok_or("memory traffic exceeds u64")?;
            let window = if footprint == 0 { bytes } else { footprint };
            if possible != 0 && possible >= window {
                return Err("possible replay must leave a positive first-touch window".into());
            }
            if matches!(pattern, ReadPattern::Repeated { .. }) {
                if let Some(cap) = physics
                    .memory()
                    .l2_capacity_bytes()
                    .or_else(|| graph.l2_level().and_then(|l| l.capacity_bytes))
                {
                    residency_cut_dram_bytes = pattern.residency_cut_bytes(window, cap.get());
                }
            }
            let service = if bytes == 0 { 0.0 } else {
                let (samples, duration_us) = match pattern {
                    ReadPattern::Wire { distinct_bytes } => {
                        if distinct_bytes == 0 || bytes < distinct_bytes || bytes - distinct_bytes > distinct_bytes {
                            return Err("wire requires one read and at most one owned write per byte".into());
                        }
                        extrapolated_working_set = curve.extrapolates(distinct_bytes);
                        let rate = curve.rate(distinct_bytes);
                        (rate, bytes as f64 / (point.coefficient(rate, false) * 1000.))
                    }
                    _ => {
                        extrapolated_working_set = curve.extrapolates(window)
                            || curve.extrapolates(window - possible);
                        match curve.cost_over_footprints(window - possible, window, bytes) {
                            ReadCost::Resolved(time) => {
                                (time, point.coefficient(time, true) / 1000.)
                            }
                            ReadCost::UnresolvedRepeat {
                                first_pass_ns,
                                repeat_bytes,
                            } => {
                                // Never treat unresolved repeat demand as 0.0: charge the
                                // measured first pass and mark TRANSFER missing alongside
                                // the exact unpriced repeat byte count.
                                missing |= Rate::TRANSFER;
                                unresolved_repeat_bytes =
                                    unresolved_repeat_bytes.saturating_add(repeat_bytes);
                                (first_pass_ns, point.coefficient(first_pass_ns, true) / 1000.)
                            }
                        }
                    }
                };
                curve_inclusive = samples.includes_dispatch();
                curve_varies = samples.lo() != samples.hi()
                    || (curve_inclusive && utilization.stream < 1.);
                duration_us
            };
            if curve_inclusive && residency_cut_dram_bytes > 0 {
                // Even when the operational curve is dispatch-inclusive (contributing 0
                // directly to parallel Jackson cuts), an attributed dispatch-exclusive DRAM
                // rate still certifies the unavoidable residency cut `max(0, Q_min - C)`.
                if let Some(dram_rate) = physics.memory().dram_read() {
                    if !dram_rate.includes_dispatch() {
                        let coeff = point.coefficient(dram_rate, false) * 1000.0;
                        if coeff.is_finite() && coeff > 0.0 {
                            residency_cut_dram_us = (residency_cut_dram_bytes as f64) / coeff;
                        }
                    }
                }
            }
            (0, 0, bytes, service)
        }
        None => (demand.dram_bytes, demand.l2_bytes, 0, 0.0),
    };
    let working_set_us = if curve_inclusive && !matches!(point, ResponsePoint::Slow) {
        working_set
    } else {
        working_set / utilization.stream
    };
    let mut dram_inclusive = false;
    let (dram, dram_us) = if dram_bytes > 0 {
        let dram_rate = physics
            .memory()
            .dram_read()
            .ok_or("attributed DRAM read demanded on operational-only physics")?;
        dram_inclusive = dram_rate.includes_dispatch();
        bill_sampled(dram_bytes as f64, dram_rate, utilization.stream, BillChannel::ExternalMemory)?
    } else {
        (0.0, 0.0)
    };
    let mut l2_inclusive = false;
    let (l2, l2_us) = if l2_bytes > 0 {
        let l2_rate = physics
            .memory()
            .l2_read()
            .ok_or("attributed L2 read demanded on operational-only physics")?;
        l2_inclusive = l2_rate.includes_dispatch();
        bill_sampled(l2_bytes as f64, l2_rate, utilization.stream, BillChannel::ExternalMemory)?
    } else {
        (0.0, 0.0)
    };
    let smem_bytes = demand.smem_read_bytes as f64 + demand.smem_write_bytes as f64;
    let (smem, smem_us) = if smem_bytes > 0.0 {
        match physics.execution() {
            ExecutionPhysics::Gpu(gpu) => bill_sampled(
                smem_bytes,
                gpu.workgroup().bytes_per_ns,
                utilization.local,
                BillChannel::WorkgroupMemory,
            )?,
            ExecutionPhysics::Cpu(_) => {
                return Err("workgroup shared memory traffic is unsupported on CPU execution".into());
            }
        }
    } else {
        (0.0, 0.0)
    };
    let lsu_inclusive = demand.lsu_service_bytes > 0 && physics.load_store_samples().includes_dispatch();
    let (lsu, lsu_us) = bill_sampled(
        demand.lsu_service_bytes as f64,
        physics.load_store_samples(),
        utilization.local,
        BillChannel::ExternalMemory,
    )?;
    let launch_rate = physics.launch_rate();
    let launch_origin = launch_rate.origin();
    let mut amortized_launch = false;
    let mut launch_varies = false;
    let launch_us = if demand.launch_count > 0 {
        let samples = launch_rate.rate();
        debug_assert!(!samples.includes_dispatch(), "LaunchRate cannot be includes_dispatch");
        launch_varies = samples.lo() != samples.hi() || launch_rate.is_amortized_batch();
        amortized_launch = launch_rate.is_amortized_batch();
        // Under AmortizedBatch (`Y_n = h + n * a`, `h >= 0`), marginal per-launch
        // dispatch `a` lies in `[0, Y_n^upper / n]`, so the Fast scenario admits `a = 0`
        // (shared-world rival comparison uses `AmortizedBatchWorld::compare_rivals`).
        let coeff = if amortized_launch && matches!(point, ResponsePoint::Fast) {
            0.0
        } else {
            point.coefficient(samples, true) / 1000.0
        };
        if !coeff.is_finite() || coeff < 0.0 {
            return Err(format!("invalid Launch service calibration: {coeff}"));
        }
        f64::from(demand.launch_count) * coeff
    } else {
        0.0
    };
    let mut barrier_us = 0.0;
    if let Some(count) = demand.subgroup_barriers.count() {
        if count > 0 {
            let samples = match physics.execution() {
                ExecutionPhysics::Gpu(gpu) => gpu
                    .subgroup_barrier_ns()
                    .ok_or("subgroup barrier demanded on workgroup-only GPU physics")?,
                ExecutionPhysics::Cpu(_) => {
                    return Err("subgroup barrier demanded on CPU execution physics".into());
                }
            };
            barrier_us += bill_sampled(demand.waves * count as f64, samples, 1.0, BillChannel::Barrier)?.0;
        }
    }
    if let Some(count) = demand.barrier_count.count() {
        if count > 0 {
            let samples = match physics.execution() {
                ExecutionPhysics::Gpu(gpu) => gpu.workgroup().barrier_ns,
                ExecutionPhysics::Cpu(_) => {
                    return Err("workgroup barrier demanded on CPU execution physics".into());
                }
            };
            barrier_us += bill_sampled(demand.waves * count as f64, samples, 1.0, BillChannel::Barrier)?.0;
        }
    }
    drop(bill_sampled);
    varies |= launch_varies;
    if demand.barrier_count.requires_evidence() {
        missing |= Rate::BARRIER_COUNT;
    }
    if demand.subgroup_barriers.requires_evidence() {
        missing |= Rate::SUBGROUP_BARRIER_COUNT;
    }
    // The isolated workgroup and memory probes do not establish their
    // overlap. Retain a serialized sensitivity scenario for shared or
    // unreported paths, even when the other consumer is in another launch.
    use crate::physics::MemoryBacking;
    let common_path = smem_bytes > 0. && !matches!(graph.workgroup_backing(),
        Some(MemoryBacking::Dedicated | MemoryBacking::BankedSram { .. } | MemoryBacking::SharedCapacity { .. }));
    let serialize_workgroup = common_path && matches!(point, ResponsePoint::Slow);
    // M1b: From dispatch-inclusive operational timings `T_inc(B)` alone, the
    // universally safe additive parallel memory-time contribution in a Jackson
    // cut is 0.0 (mark unresolved_inclusive_memory, NEVER sum `includes_dispatch()`
    // windows into `jackson_wall_bound`!).
    let unresolved_inclusive_memory =
        curve_inclusive || dram_inclusive || l2_inclusive || workgroup_inclusive || lsu_inclusive;
    let mut load = DeviceServiceLoad {
        varies: varies || curve_varies || common_path || unresolved_inclusive_memory,
        unresolved_inclusive_memory,
        amortized_launch,
        extrapolated_working_set,
        serialize_workgroup,
        dram_bytes,
        l2_bytes,
        working_set_bytes,
        unresolved_repeat_bytes,
        residency_cut_dram_bytes,
        working_set_us: if curve_inclusive { 0.0 } else { working_set },
        missing,
        dram_us: if dram_inclusive {
            0.0
        } else {
            dram.max(residency_cut_dram_us)
        },
        l2_us: if l2_inclusive { 0.0 } else { l2 },
        smem_us: if workgroup_inclusive { 0.0 } else { smem },
        lsu_us: if lsu_inclusive { 0.0 } else { lsu },
        ..DeviceServiceLoad::default()
    };
    let bucket_load_work = |b: usize| -> f64 {
        let inc_work = if bucket_inc_count[b] >= 2 && matches!(point, ResponsePoint::Fast) {
            bucket_inc_work_max[b]
        } else {
            bucket_inc_work_sum[b]
        };
        inc_work + bucket_diff_work[b] + if amx_active[b] { amx_setup_work } else { 0.0 }
    };
    load.vector_fp32_us += bucket_load_work(BUCKET_VECTOR);
    load.matrix_fp_us += bucket_load_work(BUCKET_MATRIX_FP);
    load.matrix_s8_us += bucket_load_work(BUCKET_MATRIX_S8);
    // CPU observations count active packets and GPU observations count
    // individual elements. Apply each measurement's utilization once,
    // never a second SIMD occupancy penalty. Scalar conversion probes
    // include the load and store so their response competes with memory
    // rather than being added on top of it. The nominal serial arithmetic
    // chain and fully overlapping sensitivity case bracket unknown issue.
    let ops = CpuScalarOp::COUNT;
    let mut scalar_chains = [0.0; CpuScalarOp::COUNT + 2];
    let q8 = demand.arithmetic.q8;
    let mut scalar_inclusive = 0.0_f64;
    let mut charge_scalar = |chain: usize, samples: Option<seismic_operand::SampledRate>, count: EventDemand| {
        if matches!(count, EventDemand::Inapplicable | EventDemand::Exact(0)) { return; }
        let EventDemand::Exact(n) = count else {
            load.missing |= Rate::SCALAR;
            return;
        };
        if n == 0 { return; }
        let Some(samples) = samples else {
            load.missing |= Rate::SCALAR;
            return;
        };
        // Explicit scalar instructions are independent of the main
        // compute identity. An unidentified mix remains UNSUPPORTED
        // above, even when its separate scalar census is complete.
        load.varies |= samples.lo() != samples.hi();
        let duration = n as f64 / (point.coefficient(samples, false) * 1000.);
        if samples.includes_dispatch() {
            // A fixed-launch response does not identify incremental time.
            // Nominally overlap the observed interval with one launch and
            // all identified increments. Serialize only for sensitivity.
            load.varies = true;
            if !matches!(point, ResponsePoint::Slow) {
                scalar_inclusive = scalar_inclusive.max(duration);
                return;
            }
        }
        load.scalar_us += duration;
        scalar_chains[chain] += duration;
    };
    match physics.execution() {
        ExecutionPhysics::Cpu(cpu) => {
            for (op, active_lanes, count) in demand.arithmetic.iter() {
                let samples = cpu.packet(active_lanes).map(|row| row.rate(op));
                charge_scalar(op.ordinal(), samples, count);
            }
            let q8_full_rate = cpu
                .q8
                .get((seismic_lang::cpu::CPU_Q8_GROUP as usize).saturating_sub(1))
                .copied();
            let q8_tail_rate = q8
                .valid
                .checked_sub(1)
                .and_then(|i| cpu.q8.get(i as usize))
                .copied();
            charge_scalar(ops, q8_full_rate, q8.full);
            charge_scalar(ops, q8_tail_rate, q8.tail);
            if !matches!(q8.dot_ops, EventDemand::Inapplicable | EventDemand::Exact(0)) {
                let dot_rate = physics.spec().cpu_q8_dot().and_then(|(index, sign)| {
                    physics
                        .packed_dots()
                        .iter()
                        .find(|d| d.index == index && d.sign == sign)
                        .map(|d| d.ops_per_ns)
                });
                charge_scalar(ops + 1, dot_rate, q8.dot_ops);
            }
        }
        ExecutionPhysics::Gpu(gpu) => {
            for (op, _active_lanes, count) in demand.arithmetic.iter() {
                let samples = if demand.arithmetic.packet.is_none() {
                    gpu_scalar_samples(gpu, op)
                } else {
                    None
                };
                charge_scalar(op.ordinal(), samples, count);
            }
            if !matches!(q8.dot_ops, EventDemand::Inapplicable | EventDemand::Exact(0)) {
                let dot_rate = physics.spec().gpu_q8_dot().and_then(|(index, sign)| {
                    physics
                        .packed_dots()
                        .iter()
                        .find(|d| d.index == index && d.sign == sign)
                        .map(|d| d.ops_per_ns)
                });
                charge_scalar(ops + 1, dot_rate, q8.dot_ops);
            }
        }
    }
    let scalar_peak_us = scalar_chains.into_iter().fold(0., f64::max);
    let compute_us = if load.scalar_us == 0. {
        compute_us
    } else {
        load.varies |= compute_us > 0. || scalar_peak_us < load.scalar_us;
        if matches!(point, ResponsePoint::Fast) {
            load.scalar_us = scalar_peak_us;
        }
        let scalar_us = load.scalar_us / utilization.local;
        incremental_sum += scalar_us;
        if unmeasured_matrix_count > 0 {
            rate_term.invalidate();
        }
        // Full-dispatch compute windows already cover launch. Only differential
        // compute terms belong on the path paying launch. In the slow
        // sensitivity serialize full observed windows without appending launch.
        let arithmetic_inc = if matches!(point, ResponsePoint::Fast) {
            compute_incremental_us.max(scalar_us)
        } else {
            compute_incremental_us + scalar_us
        };
        incremental_us = incremental_us.max(arithmetic_inc);
        if compute_inclusive_us > 0. && matches!(point, ResponsePoint::Slow) {
            let serialized_inc = compute_inclusive_us + scalar_us;
            inclusive_us = inclusive_us.max(serialized_inc);
            compute_us.max(arithmetic_inc).max(serialized_inc)
        } else {
            compute_us.max(arithmetic_inc)
        }
    };
    inclusive_us = inclusive_us.max(scalar_inclusive);
    pure_inclusive_us = pure_inclusive_us.max(scalar_inclusive);
    let compute_us = compute_us.max(scalar_inclusive);
    load.scalar_us = load.scalar_us.max(scalar_inclusive);
    // Issue and dependency observations constrain the same execution as
    // vector work and memory. Only independent bottlenecks compete by max.
    let issue = utilization.issue(physics, point, &mut load)?;
    inclusive_us = inclusive_us.max(issue.inclusive_us);
    pure_inclusive_us = pure_inclusive_us.max(issue.inclusive_us);
    incremental_us = incremental_us.max(issue.incremental_us);
    let compute_us = compute_us.max(issue.fma_us);
    let external_us = working_set_us.max(dram_us).max(l2_us).max(lsu_us);
    let memory_us = if serialize_workgroup {
        smem_us + external_us
    } else {
        smem_us.max(external_us)
    };
    if curve_inclusive {
        inclusive_us = inclusive_us.max(working_set_us);
        pure_inclusive_us = pure_inclusive_us.max(working_set_us);
        external_inclusive = external_inclusive.max(working_set_us);
    } else {
        incremental_us = incremental_us.max(working_set_us);
        incremental_sum += working_set_us;
        external_incremental = external_incremental.max(working_set_us);
    }
    if serialize_workgroup {
        // Compete the full observed windows against one dispatch plus
        // the incremental parts. Never append launch to inclusive time.
        inclusive_us = inclusive_us.max(memory_us);
        if workgroup_inclusive && external_inclusive > 0.0 {
            pure_inclusive_us = pure_inclusive_us.max(smem_us + external_inclusive);
        }
        if !workgroup_inclusive {
            incremental_us = incremental_us.max(smem_us + external_incremental);
        }
    }
    if matches!(point, ResponsePoint::Nominal) {
        inclusive_us = inclusive_us.max(inclusive_barrier_us);
        pure_inclusive_us = pure_inclusive_us.max(inclusive_barrier_us);
    }
    let incremental_path = incremental_us.max(demand.link_us);
    let overlapped_launch_us = (inclusive_us - incremental_path).max(0.0).min(launch_us);
    rate_term.inclusive_us = inclusive_us;
    rate_term.known_overlap_us = incremental_path;
    let total_us = inclusive_us.max(incremental_path + launch_us) + barrier_us;

    // Neither dispatch latency nor a protocol's end-to-end transport time
    // is evidence of occupied SM slots. Link startup remains on the DAG span.
    // A full-dispatch throughput says nothing about the fraction of the
    // window during which workgroups were resident.
    load.occupied_sm_us = (incremental_us + barrier_us) * utilization.resident;
    Ok((ResourceServiceBreakdown {
        inclusive_barrier_us,
        serial_service_us: incremental_sum.max(issue.incremental_us) + demand.link_us + launch_us.max(pure_inclusive_us) + barrier_us,
        overlapped_launch_us,
        incremental_path_us: incremental_path,
        inclusive_window_us: inclusive_us,
        working_set_us,
        compute_us,
        dram_us,
        l2_us,
        smem_us,
        lsu_us,
        memory_us,
        link_us: demand.link_us,
        barrier_us,
        launch_us,
        launch_origin,
        total_us,
    }, load, rate_term))
}

/// Derive the default [`crate::physics::ResourceGraph`] from calibrated [`DevicePhysics`].
pub fn default_resource_graph_for_device(physics: &DevicePhysics) -> crate::physics::ResourceGraph {
    crate::physics::ResourceGraph::from_physics(physics)
}

/// Hard-rejects candidates violating static target limits (SMEM > cap,
/// register estimate > thread limit, invalid subgroup width, zero occupancy)
/// and ranks feasible candidates by predicted critical-path time
/// (`max(compute_us, memory_us, link_us) + barrier_us + launch_us`) under occupancy,
/// dynamic-caching union tax, and [`crate::physics::ResourceGraph`] backing
/// equations — never optimizing occupancy alone.
pub fn evaluate_physical_candidates(
    candidates: &[PhysicalCandidateSpec],
    physics: &DevicePhysics,
) -> Result<SelectedCandidate, String> {
    let resources = default_resource_graph_for_device(physics);
    evaluate_physical_candidates_with_resources(candidates, physics, &resources)
}

/// Evaluate and rank physical launch candidates against both calibrated
/// [`DevicePhysics`] and an explicit [`crate::physics::ResourceGraph`].
pub fn evaluate_physical_candidates_with_resources(
    candidates: &[PhysicalCandidateSpec],
    physics: &DevicePhysics,
    resources: &crate::physics::ResourceGraph,
) -> Result<SelectedCandidate, String> {
    price_candidates(candidates, physics, resources, RegisterSource::Declared, 1, ResponsePoint::Nominal)
}

#[derive(Clone, Copy)]
pub(crate) enum RegisterSource {
    Declared,
    Projected,
    Loaded(FormedKernelResources),
}

impl RegisterSource {
    pub(crate) fn awaits_driver(&self, spec: &DeviceSpec) -> bool {
        matches!(self, Self::Projected) && has_loaded_residency(spec)
    }
}

/// A backend that reports residency must supply the loaded function report.
pub(crate) fn has_loaded_residency(spec: &DeviceSpec) -> bool {
    spec.limits().residency.reported().is_some()
}

/// Pure static legality validation for one [`PhysicalCandidateSpec`] against
/// [`DeviceSpec`] without requiring or fabricating any empirical hardware rates.
pub(crate) fn validate_physical_candidate_legality(
    cand: &PhysicalCandidateSpec,
    spec: &DeviceSpec,
    required_ctas: u32,
) -> Result<(), String> {
    let limits = spec.limits();
    if cand.block_threads == 0 || cand.block_threads > limits.max_threads_per_cta {
        return Err(format!(
            "candidate '{}': block_threads ({}) outside 1..={}",
            cand.id, cand.block_threads, limits.max_threads_per_cta
        ));
    }
    let grid_ctas = cand.grid_ctas();
    if grid_ctas == 0 || cand.launch_count == 0 {
        return Err(format!(
            "candidate '{}': grid_ctas ({grid_ctas}) and launch_count ({}) must be > 0",
            cand.id, cand.launch_count
        ));
    }
    cand.compute.validate(&format!("candidate '{}'", cand.id))?;
    if !cand.link_us.is_finite() || cand.link_us < 0.0 {
        return Err(format!(
            "candidate '{}': link_us ({}) must be finite and >= 0",
            cand.id, cand.link_us
        ));
    }
    let subgroup = &spec.capabilities().subgroup;
    let required_sg = cand.required_subgroup_size();
    if subgroup.launch_pin(required_sg).is_err() {
        return Err(format!(
            "candidate '{}': invalid subgroup width {}",
            cand.id, cand.subgroup_width
        ));
    }
    let cpu_packet = spec.cpu_simd_lanes();
    let has_wg_mem = spec
        .hierarchy()
        .memory_levels
        .iter()
        .any(|l| l.role == seismic_operand::MemoryLevelRole::Workgroup)
        || limits.max_smem_bytes_per_cta > 0;
    let no_warp_occupancy =
        cpu_packet.is_some() || (!has_wg_mem && subgroup.max_width().is_none_or(|w| w <= 1));
    if !no_warp_occupancy
        && (cand.block_threads < cand.subgroup_width
            || !cand.block_threads.is_multiple_of(cand.subgroup_width))
    {
        return Err(format!(
            "candidate '{}': block_threads ({}) must be a positive multiple of subgroup_width ({})",
            cand.id, cand.block_threads, cand.subgroup_width
        ));
    }
    let avail_smem_per_cta = crate::physics::device_avail_smem_per_cta(spec);
    if cand.smem_bytes > avail_smem_per_cta {
        return Err(format!(
            "candidate '{}': smem_bytes ({}) exceeds per-CTA cap ({avail_smem_per_cta})",
            cand.id, cand.smem_bytes
        ));
    }
    if let Some(reported) = (!no_warp_occupancy)
        .then(|| limits.residency.reported())
        .flatten()
    {
        let physical_width = required_sg
            .or_else(|| subgroup.effective_unpinned_fixed_width())
            .ok_or("a per-warp residency model requires a fixed or selected subgroup width")?;
        let warps_per_cta = cand.block_threads.div_ceil(physical_width);
        let by_warp = reported.max_warps_per_sm / warps_per_cta;
        let max_smem_per_sm = crate::physics::device_max_smem_per_sm_for_spec(spec);
        let by_smem = if cand.smem_bytes > 0 {
            max_smem_per_sm / cand.smem_bytes
        } else {
            reported.max_ctas_per_sm
        };
        let hard_capacity = reported.max_ctas_per_sm.min(by_warp).min(by_smem);
        if hard_capacity < required_ctas {
            return Err(format!(
                "candidate '{}': hard SM capacity ({hard_capacity}) below required {required_ctas} (by_warp={by_warp}, by_smem={by_smem})",
                cand.id
            ));
        }
    } else if required_ctas > 1 {
        return Err(format!(
            "candidate '{}': cannot require {required_ctas} resident groups on a compiler-managed target",
            cand.id
        ));
    }
    for &(instruction, _) in cand.compute.matrix_atoms() {
        let atom = spec
            .capabilities()
            .matrix_atoms
            .get(instruction.index)
            .ok_or_else(|| format!("matrix atom {} absent from target", instruction.index))?;
        if atom
            .required_subgroup_size
            .is_some_and(|w| w != cand.subgroup_width)
        {
            return Err(format!(
                "matrix atom {} needs a different subgroup width",
                instruction.index
            ));
        }
    }
    if cand.global_bytes.checked_add(cand.repeated_read_bytes).is_none() {
        return Err(format!(
            "candidate '{}': projected memory traffic exceeds u64",
            cand.id
        ));
    }
    Ok(())
}

/// Per-family launch invariants independent of grid extent, traffic bytes,
/// and dynamic FLOPs — computed once per `(PhysicalCandidateSpec geometry, residency)`
/// across an entire parametric split family.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FamilyLaunchInvariants {
    pub block_threads: u32,
    pub subgroup_width: u32,
    pub smem_bytes: u32,
    pub capacity: ResidentCapacity,
    pub effective_regs: u32,
    pub vector_lane_efficiency: f64,
    pub residency: Option<FormedKernelResources>,
}

/// Launch-invariant hardware physics and occupancy parameters precomputed ONCE
/// per `(DevicePhysics, ResourceGraph, required_ctas)` after validating
/// `resources` exactly once.
#[derive(Clone, Debug)]
pub struct PrecomputedLaunchContext<'a> {
    physics: &'a DevicePhysics,
    resources: &'a crate::physics::ResourceGraph,
    pub avail_smem_per_cta: u32,
    pub max_smem_per_sm: u32,
    pub num_sms: u32,
    pub cpu_packet: Option<u32>,
    pub no_warp_occupancy: bool,
    pub use_union_tax: bool,
    pub required_ctas: u32,
    pub limits: &'a seismic_operand::HardExecutionLimits,
    has_distinct_l2: bool,
    l2_capacity_bytes: Option<u64>,
    memory_is_attributed: bool,
    max_regs_per_sm: Option<u32>,
    workgroup_backing_pool: Option<(u64, bool)>,
}

/// Internal outcome distinguishing hard invariant/driver errors (which abort
/// `price_candidates`) from ordinary candidate rejections.
enum CandidateEvalError {
    Rejected(CandidateRejectReason),
    Hard(String),
}

impl CandidateEvalError {
    fn into_string(self, id: &str) -> String {
        match self {
            Self::Hard(msg) => msg,
            Self::Rejected(reason) => format!("{id}: {reason:?}"),
        }
    }
}

impl<'a> PrecomputedLaunchContext<'a> {
    /// Validate `resources` ONCE and precompute all launch-invariant physics
    /// and occupancy limits.
    pub fn new(
        physics: &'a DevicePhysics,
        resources: &'a crate::physics::ResourceGraph,
        required_ctas: u32,
    ) -> Result<Self, String> {
        resources.validate()?;
        let spec = physics.spec().as_ref();
        let limits = spec.limits();
        let avail_smem_per_cta = crate::physics::device_avail_smem_per_cta(spec);
        let max_smem_per_sm = crate::physics::device_max_smem_per_sm(spec, resources);
        let num_sms = crate::physics::device_num_sms(spec);
        let subgroup = &spec.capabilities().subgroup;
        // CPU workers may use scratch, but they do not occupy GPU warp slots.
        let cpu_packet = spec.cpu_simd_lanes();
        let no_warp_occupancy = cpu_packet.is_some()
            || (!resources.has_workgroup_memory() && subgroup.max_width().is_none_or(|w| w <= 1));
        let use_union_tax = resources.has_register_union_tax();
        let has_distinct_l2 = resources.has_distinct_l2();
        let l2_capacity_bytes = resources
            .l2_level()
            .and_then(|l| l.capacity_bytes)
            .map(std::num::NonZeroU64::get);
        let memory_is_attributed = physics.memory().is_attributed();
        let max_regs_per_sm = if !no_warp_occupancy && limits.residency.reported().is_some() {
            Some(
                crate::physics::device_max_regs_per_sm(spec, resources)
                    .explicit()
                    .expect("reported residency"),
            )
        } else {
            None
        };
        let workgroup_backing_pool = match resources.workgroup_backing() {
            Some(crate::physics::MemoryBacking::SharedCapacity { shared_pool_id }) => resources
                .shared_pool(shared_pool_id)
                .map(|pool| (pool.allocatable_bytes(), pool.backs_register_file())),
            _ => None,
        };
        Ok(Self {
            physics,
            resources,
            avail_smem_per_cta,
            max_smem_per_sm,
            num_sms,
            cpu_packet,
            no_warp_occupancy,
            use_union_tax,
            required_ctas,
            limits,
            has_distinct_l2,
            l2_capacity_bytes,
            memory_is_attributed,
            max_regs_per_sm,
            workgroup_backing_pool,
        })
    }

    #[inline]
    pub fn physics(&self) -> &'a DevicePhysics {
        self.physics
    }

    #[inline]
    pub fn resources(&self) -> &'a crate::physics::ResourceGraph {
        self.resources
    }

    /// Precompute and verify family-invariant occupancy, SMEM/register residency,
    /// workgroup backing pool capacity, and matrix atom capability compatibility
    /// once per `(spec geometry, residency)` for projected/loaded DAG launches.
    pub fn check_family_invariants(
        &self,
        spec: &PhysicalCandidateSpec,
        residency: Option<FormedKernelResources>,
    ) -> Result<FamilyLaunchInvariants, String> {
        let evidence = residency.map_or(RegisterSource::Projected, RegisterSource::Loaded);
        let inv = self
            .check_geometry_and_residency(spec, evidence)
            .map_err(|e| e.into_string(&spec.id))?;
        self.check_matrix_atoms(spec)?;
        Ok(inv)
    }

    /// Precompute family invariants using `RegisterSource::Declared` (matching
    /// `evaluate_physical_candidates`).
    pub fn check_family_invariants_declared(
        &self,
        spec: &PhysicalCandidateSpec,
    ) -> Result<FamilyLaunchInvariants, String> {
        let inv = self
            .check_geometry_and_residency(spec, RegisterSource::Declared)
            .map_err(|e| e.into_string(&spec.id))?;
        self.check_matrix_atoms(spec)?;
        Ok(inv)
    }

    fn check_matrix_atoms(&self, cand: &PhysicalCandidateSpec) -> Result<(), String> {
        let dev = self.physics.spec().as_ref();
        for &(instruction, _) in cand.compute.matrix_atoms() {
            let index = instruction.index;
            let atom = dev
                .capabilities()
                .matrix_atoms
                .get(index)
                .ok_or_else(|| format!("matrix atom {index} absent from target"))?;
            if atom
                .required_subgroup_size
                .is_some_and(|w| w != cand.subgroup_width)
            {
                return Err(format!(
                    "matrix atom {index} needs a different subgroup width"
                ));
            }
        }
        Ok(())
    }

    fn check_geometry_and_residency(
        &self,
        cand: &PhysicalCandidateSpec,
        evidence: RegisterSource,
    ) -> Result<FamilyLaunchInvariants, CandidateEvalError> {
        let dev = self.physics.spec().as_ref();
        let limits = self.limits;
        let subgroup = &dev.capabilities().subgroup;
        let projected = evidence.awaits_driver(dev);
        let residency = match evidence {
            RegisterSource::Loaded(value) => Some(value),
            _ => None,
        };

        if cand.block_threads == 0 || cand.block_threads > limits.max_threads_per_cta {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry {
                    detail: format!(
                        "block_threads ({}) outside 1..={}",
                        cand.block_threads, limits.max_threads_per_cta
                    ),
                },
            ));
        }
        let required_sg = cand.required_subgroup_size();
        if subgroup.launch_pin(required_sg).is_err() {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidSubgroupWidth {
                    requested: cand.subgroup_width,
                    supported: subgroup.width_bounds().unwrap_or([0, 0]),
                },
            ));
        }
        if !self.no_warp_occupancy
            && (cand.block_threads < cand.subgroup_width
                || !cand.block_threads.is_multiple_of(cand.subgroup_width))
        {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry {
                    detail: format!(
                        "block_threads ({}) must be a positive multiple of subgroup_width ({})",
                        cand.block_threads, cand.subgroup_width
                    ),
                },
            ));
        }
        let smem_bytes =
            residency.map_or(cand.smem_bytes, FormedKernelResources::shared_bytes_per_block);
        if smem_bytes > self.avail_smem_per_cta {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::SmemExceedsCap {
                    required_bytes: smem_bytes,
                    cap_bytes: self.avail_smem_per_cta,
                },
            ));
        }

        let (capacity, effective_regs) = if let Some(loaded) = residency {
            // Only the loaded driver function supplies active blocks. No
            // rounding model or projected RF pool may supersede this query.
            let reported = limits
                .residency
                .reported()
                .ok_or_else(|| CandidateEvalError::Hard("loaded residency without device limits".into()))?;
            let width = required_sg
                .or_else(|| subgroup.effective_unpinned_fixed_width())
                .ok_or_else(|| {
                    CandidateEvalError::Hard(
                        "loaded residency requires a fixed or launch-pinned subgroup width".into(),
                    )
                })?;
            let ctas = loaded.max_blocks_per_sm.get();
            if loaded.registers_per_thread > reported.max_regs_per_thread {
                return Err(CandidateEvalError::Hard(format!(
                    "loaded registers per thread {} exceed {}",
                    loaded.registers_per_thread, reported.max_regs_per_thread
                )));
            }
            let active_warps = ctas
                .checked_mul(cand.block_threads.div_ceil(width))
                .ok_or_else(|| CandidateEvalError::Hard("loaded active warps overflow".into()))?;
            if ctas < self.required_ctas
                || ctas > reported.max_ctas_per_sm
                || active_warps > reported.max_warps_per_sm
            {
                return Err(CandidateEvalError::Hard(format!(
                    "loaded residency {ctas} CTAs and {active_warps} warps per SM violates device limits or floor {}",
                    self.required_ctas
                )));
            }
            (
                ResidentCapacity::PerUnit {
                    ctas_per_sm: ctas,
                    active_warps_per_sm: active_warps,
                    occupancy_ratio: f64::from(active_warps) / f64::from(reported.max_warps_per_sm),
                },
                loaded.registers_per_thread,
            )
        } else if let Some(reported) = (!self.no_warp_occupancy)
            .then(|| limits.residency.reported())
            .flatten()
        {
            let raw_regs = if self.use_union_tax {
                cand.regs_per_thread.checked_add(cand.union_tax_extra_regs)
            } else {
                Some(cand.regs_per_thread)
            };
            let Some(raw_regs) = raw_regs else {
                return Err(CandidateEvalError::Rejected(
                    CandidateRejectReason::RegsExceedThreadLimit {
                        effective_regs: u32::MAX,
                        limit: reported.max_regs_per_thread,
                    },
                ));
            };
            // Per-thread addressable register cap checks raw demand; hardware
            // allocation granularity (`effective_regs`) is billed against SM
            // register-file occupancy below (e.g. CUDA 255 raw -> 256 billed).
            if !projected && raw_regs > reported.max_regs_per_thread {
                return Err(CandidateEvalError::Rejected(
                    CandidateRejectReason::RegsExceedThreadLimit {
                        effective_regs: raw_regs,
                        limit: reported.max_regs_per_thread,
                    },
                ));
            }
            let Some(effective_regs) = align_regs_checked(raw_regs, reported.reg_alloc_granularity)
            else {
                return Err(CandidateEvalError::Rejected(
                    CandidateRejectReason::ZeroOccupancy {
                        detail: format!(
                            "aligned register count overflow (raw_regs={raw_regs}, granularity={})",
                            reported.reg_alloc_granularity
                        ),
                    },
                ));
            };

            let max_regs_per_sm = self.max_regs_per_sm.expect("reported residency");
            let physical_width = required_sg
                .or_else(|| subgroup.effective_unpinned_fixed_width())
                .ok_or_else(|| {
                    CandidateEvalError::Hard(
                        "a per-warp residency model requires a fixed or selected subgroup width"
                            .into(),
                    )
                })?;
            let warps_per_cta = cand.block_threads.div_ceil(physical_width);
            let by_warp = reported.max_warps_per_sm / warps_per_cta;
            let by_smem = if cand.smem_bytes > 0 {
                self.max_smem_per_sm / cand.smem_bytes
            } else {
                reported.max_ctas_per_sm
            };
            let regs_per_cta = u64::from(effective_regs) * u64::from(cand.block_threads);
            let by_reg = if regs_per_cta > 0 {
                (u64::from(max_regs_per_sm) / regs_per_cta).min(u64::from(u32::MAX)) as u32
            } else {
                reported.max_ctas_per_sm
            };
            let shared_capacity = |regs_per_cta: u64| match self.workgroup_backing_pool {
                Some((allocatable_bytes, backs_rf)) => {
                    // Simultaneous RF+SMEM union billing applies ONLY on
                    // pools that explicitly back the register file.
                    let per_cta_bytes = if backs_rf {
                        u64::from(cand.smem_bytes)
                            .saturating_add(regs_per_cta.saturating_mul(4))
                    } else {
                        u64::from(cand.smem_bytes)
                    };
                    if per_cta_bytes > 0 {
                        (allocatable_bytes / per_cta_bytes).min(u64::from(u32::MAX)) as u32
                    } else {
                        reported.max_ctas_per_sm
                    }
                }
                None => reported.max_ctas_per_sm,
            };
            let by_shared_pool = shared_capacity(regs_per_cta);
            let hard_capacity = reported.max_ctas_per_sm.min(by_warp).min(by_smem);
            let predicted = hard_capacity.min(by_reg).min(by_shared_pool);
            let max_ctas_per_sm = hard_capacity.min(shared_capacity(0));
            let capacity = if projected
                && (predicted < self.required_ctas || raw_regs > reported.max_regs_per_thread)
                && max_ctas_per_sm >= self.required_ctas
            {
                ResidentCapacity::AwaitingDriver { max_ctas_per_sm }
            } else if predicted < self.required_ctas {
                return Err(CandidateEvalError::Rejected(
                    CandidateRejectReason::ZeroOccupancy {
                        detail: format!(
                            "by_warp={by_warp}, by_smem={by_smem}, by_reg={by_reg}, by_shared_pool={by_shared_pool} (effective_regs={effective_regs}, smem={} B, threads={})",
                            cand.smem_bytes, cand.block_threads
                        ),
                    },
                ));
            } else {
                let active_warps = predicted * warps_per_cta;
                ResidentCapacity::PerUnit {
                    ctas_per_sm: predicted,
                    active_warps_per_sm: active_warps,
                    occupancy_ratio: f64::from(active_warps)
                        / f64::from(reported.max_warps_per_sm),
                }
            };
            (capacity, effective_regs)
        } else {
            if self.required_ctas > 1 {
                return Err(CandidateEvalError::Rejected(
                    CandidateRejectReason::ZeroOccupancy {
                        detail: format!(
                            "cannot require {} resident groups on a compiler-managed target",
                            self.required_ctas
                        ),
                    },
                ));
            }
            (ResidentCapacity::CompilerManaged, cand.regs_per_thread)
        };

        // The last grid wave can leave workers idle. Independently, the last
        // packet within each block can mask lanes. Only CPU vector issue pays
        // for masked lanes, which generate no corresponding memory traffic or
        // matrix tile work.
        let vector_lane_efficiency = self.cpu_packet.map_or(1.0, |lanes| {
            let packets = cand.block_threads.div_ceil(lanes);
            let issued = f64::from(packets) * f64::from(lanes);
            f64::from(cand.block_threads) / issued
        });

        Ok(FamilyLaunchInvariants {
            block_threads: cand.block_threads,
            subgroup_width: cand.subgroup_width,
            smem_bytes,
            capacity,
            effective_regs,
            vector_lane_efficiency,
            residency,
        })
    }

    /// Zero-allocation direct launch pricing sharing the exact single-owner
    /// arithmetic of [`price_candidates`].
    ///
    /// Performs ZERO `Vec` allocations, ZERO `format!` on the success path,
    /// ZERO `PhysicalCandidateSpec::clone()`, ZERO `ComputeDemand::clone()`,
    /// and ZERO cache/bucket writes.
    pub fn price_launch_direct(
        &self,
        inv: &FamilyLaunchInvariants,
        spec: &PhysicalCandidateSpec,
        residency: Option<FormedKernelResources>,
        point: ResponsePoint,
    ) -> Result<CandidateCostBreakdown, String> {
        assert_eq!(
            inv.residency, residency,
            "FamilyLaunchInvariants residency mismatch"
        );
        assert_eq!(
            inv.block_threads, spec.block_threads,
            "FamilyLaunchInvariants block_threads mismatch"
        );
        assert_eq!(
            inv.subgroup_width, spec.subgroup_width,
            "FamilyLaunchInvariants subgroup_width mismatch"
        );
        self.price_launch_with_invariants(inv, spec, point, false)
            .map_err(|e| e.into_string(&spec.id))
    }

    /// Price `(Nominal, Fast, Slow)` in one pass, computing launch demand,
    /// occupancy, traffic, and missing-rate masks ONCE and skipping `Fast`/`Slow`
    /// completely when the response is deterministic at `Nominal`.
    pub fn price_launch_envelope_direct(
        &self,
        inv: &FamilyLaunchInvariants,
        spec: &PhysicalCandidateSpec,
        residency: Option<FormedKernelResources>,
    ) -> Result<
        (
            CandidateCostBreakdown,
            CandidateCostBreakdown,
            CandidateCostBreakdown,
            bool,
        ),
        String,
    > {
        debug_assert_eq!(
            inv.residency, residency,
            "FamilyLaunchInvariants residency mismatch"
        );
        debug_assert_eq!(
            inv.block_threads, spec.block_threads,
            "FamilyLaunchInvariants block_threads mismatch"
        );
        debug_assert_eq!(
            inv.subgroup_width, spec.subgroup_width,
            "FamilyLaunchInvariants subgroup_width mismatch"
        );
        let prepared = self
            .prepare_launch_pricing(inv, spec, false)
            .map_err(|e| e.into_string(&spec.id))?;
        let nom = self
            .eval_prepared_launch(&prepared, inv, ResponsePoint::Nominal)
            .map_err(|e| e.into_string(&spec.id))?;
        let deterministic = !nom.service_load.varies
            && !nom.service_load.amortized_launch
            && nom.service_load.missing.is_empty()
            && spec.repeated_read_bytes == 0
            && spec.instruction_demand.possible_reuse_bytes == 0;
        if deterministic {
            return Ok((nom, nom, nom, true));
        }
        let fast = self
            .eval_prepared_launch(&prepared, inv, ResponsePoint::Fast)
            .map_err(|e| e.into_string(&spec.id))?;
        let slow = self
            .eval_prepared_launch(&prepared, inv, ResponsePoint::Slow)
            .map_err(|e| e.into_string(&spec.id))?;
        Ok((nom, fast, slow, false))
    }

    /// Single-owner launch pricing without bucket writes (used by `LaunchPrices::launch`
    /// and `evaluate_dag_at`).
    pub(crate) fn price_launch(
        &self,
        spec: &PhysicalCandidateSpec,
        residency: Option<FormedKernelResources>,
        point: ResponsePoint,
    ) -> Result<CandidateCostBreakdown, String> {
        let evidence = residency.map_or(RegisterSource::Projected, RegisterSource::Loaded);
        self.evaluate_single_candidate(spec, evidence, point)
            .map_err(|e| e.into_string(&spec.id))
    }

    /// Single-owner candidate evaluator preserving exact `price_candidates`
    /// rejection vs hard-error ordering.
    fn evaluate_single_candidate(
        &self,
        cand: &PhysicalCandidateSpec,
        evidence: RegisterSource,
        point: ResponsePoint,
    ) -> Result<CandidateCostBreakdown, CandidateEvalError> {
        // Check block_threads, grid_ctas/launch_count, and compute.validate in
        // the exact original order before residency/matrix-atom checks so
        // rejection reasons remain 100% identical.
        if cand.block_threads == 0 || cand.block_threads > self.limits.max_threads_per_cta {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry {
                    detail: format!(
                        "block_threads ({}) outside 1..={}",
                        cand.block_threads, self.limits.max_threads_per_cta
                    ),
                },
            ));
        }
        let grid_ctas = cand.grid_ctas();
        if grid_ctas == 0 || cand.launch_count == 0 {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry {
                    detail: format!(
                        "grid_ctas ({}) and launch_count ({}) must be > 0",
                        grid_ctas, cand.launch_count
                    ),
                },
            ));
        }
        let compute_ref = ComputeDemandRef::from_demand(&cand.compute, 0.0);
        if !compute_ref.is_valid() {
            let detail = cand
                .compute
                .validate(&format!("candidate '{}'", cand.id))
                .expect_err("is_valid() returned false");
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry { detail },
            ));
        }
        let inv = self.check_geometry_and_residency(cand, evidence)?;
        self.price_launch_with_invariants(&inv, cand, point, true)
    }

    fn price_launch_with_invariants(
        &self,
        inv: &FamilyLaunchInvariants,
        cand: &PhysicalCandidateSpec,
        point: ResponsePoint,
        verify_matrix_atoms: bool,
    ) -> Result<CandidateCostBreakdown, CandidateEvalError> {
        let prepared = self.prepare_launch_pricing(inv, cand, verify_matrix_atoms)?;
        self.eval_prepared_launch(&prepared, inv, point)
    }

    fn prepare_launch_pricing<'b>(
        &self,
        inv: &FamilyLaunchInvariants,
        cand: &'b PhysicalCandidateSpec,
        verify_matrix_atoms: bool,
    ) -> Result<PreparedLaunchPricing<'b>, CandidateEvalError> {
        let dev = self.physics.spec().as_ref();
        let grid_ctas = cand.grid_ctas();
        if grid_ctas == 0 || cand.launch_count == 0 {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry {
                    detail: format!(
                        "grid_ctas ({}) and launch_count ({}) must be > 0",
                        grid_ctas, cand.launch_count
                    ),
                },
            ));
        }
        let raw_compute_ref = ComputeDemandRef::from_demand(&cand.compute, 0.0);
        if !raw_compute_ref.is_valid() {
            let detail = cand
                .compute
                .validate(&format!("candidate '{}'", cand.id))
                .expect_err("is_valid() returned false");
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry { detail },
            ));
        }

        // A dependent FMA chain probe does not characterize the concurrency
        // of an arbitrary launch. Only the reported distribution of work
        // across known units and physical packet boundaries applies here.
        let cpu_work = self.cpu_packet.map(|_| CpuWorkPlan::bind(dev, grid_ctas));
        let (waves, worker_efficiency, resident) = match inv.capacity {
            // The optimistic ceiling supplies a diagnostic bound only. A
            // pending allocation cannot enter a priced service expression.
            ResidentCapacity::AwaitingDriver {
                max_ctas_per_sm: ctas_per_sm,
            }
            | ResidentCapacity::PerUnit { ctas_per_sm, .. } => {
                let concurrent = u64::from(self.num_sms) * u64::from(ctas_per_sm);
                let waves = grid_ctas.div_ceil(concurrent) as f64;
                let busiest = grid_ctas.div_ceil(u64::from(self.num_sms)) as f64;
                let slots = busiest * f64::from(self.num_sms);
                (
                    waves,
                    grid_ctas as f64 / slots,
                    (grid_ctas as f64 / concurrent as f64).min(1.0),
                )
            }
            ResidentCapacity::CompilerManaged => {
                let slots = cpu_work.map_or(grid_ctas as f64, |work| {
                    work.busiest_core() as f64 * f64::from(self.num_sms)
                });
                let utilization = (grid_ctas as f64 / slots).min(1.0);
                (1.0, utilization, utilization)
            }
        };
        let wave_efficiency = worker_efficiency;
        let tree = cand.scalar_tree();
        let workgroup = cand.workgroup_bytes_for(inv.smem_bytes, tree.as_ref());
        let (reads, writes) = workgroup.unwrap_or_default();
        // The workgroup calibration measures the actual access protocol.
        // Backing topology alone supplies neither external fills nor evictions.
        // Repetitions increase volume without increasing the footprint.
        let possible = cand.instruction_demand.possible_reuse_bytes;
        let pattern = if cand.repeated_read_bytes == 0 && possible == 0 {
            ReadPattern::SinglePass
        } else {
            ReadPattern::Repeated {
                known: cand.repeated_read_bytes,
                possible,
            }
        };
        let operational = pattern.curve(self.physics).is_some();
        if possible != 0 && possible >= cand.global_bytes {
            return Err(CandidateEvalError::Hard(
                "possible replay must leave a positive first-touch window".into(),
            ));
        }
        let replay_cache = !operational
            && self.has_distinct_l2
            && (cand.repeated_read_bytes != 0 || possible != 0);
        let fits = replay_cache
            && self.memory_is_attributed
            && workgroup.is_some()
            && self.l2_capacity_bytes.is_some_and(|cap| {
                cand.global_bytes
                    .checked_add(cand.l2_bytes)
                    .filter(|&bytes| bytes != 0)
                    .is_some_and(|bytes| bytes <= cap)
            });
        let replay = TransferBytes::at_level(
            if operational {
                0
            } else {
                cand.repeated_read_bytes
            },
            fits,
        );
        let traffic = cand
            .global_bytes
            .checked_add(replay.global)
            .zip(cand.l2_bytes.checked_add(replay.l2));
        let Some((dram_bytes, l2_bytes)) = traffic else {
            return Err(CandidateEvalError::Rejected(
                CandidateRejectReason::InvalidGeometry {
                    detail: "projected memory traffic exceeds u64".into(),
                },
            ));
        };
        if verify_matrix_atoms {
            self.check_matrix_atoms(cand)
                .map_err(CandidateEvalError::Hard)?;
        }
        // A merged launch may change the active packet geometry. A rate
        // observed for another mask cannot price this operation.
        let arithmetic = cand
            .instruction_demand
            .arithmetic
            .at_launch_width(cand.block_threads);
        let scalar_scope_mismatch = arithmetic.requires_scalar_scope()
            && self
                .cpu_packet
                .is_some_and(|lanes| !arithmetic.fits(cand.block_threads, lanes));
        let subgroup_barriers = inv
            .residency
            .map_or(cand.instruction_demand.subgroup_barriers, |r| {
                r.emission
                    .subgroup_demand(cand.instruction_demand.subgroup_barriers)
            });
        // Scalar reduction tree combines execute on the vector FP32 ALU,
        // never on Tensor Core matrix units. Borrowed view avoids cloning
        // ComputeDemand (zero heap allocation even with Multi matrix atoms).
        let extra_tree_fp32 = tree.map_or(0.0, |t| t.combines as f64);
        let compute = ComputeDemandRef::from_demand(&cand.compute, extra_tree_fp32);
        let demand = ServiceDemandRef {
            arithmetic: if scalar_scope_mismatch {
                ArithmeticDemand::default()
            } else {
                arithmetic
            },
            compute,
            link_us: cand.link_us,
            dram_bytes,
            l2_bytes,
            smem_read_bytes: reads,
            smem_write_bytes: writes,
            lsu_service_bytes: cand
                .instruction_demand
                .global_load_sector_bytes
                .count()
                .unwrap_or_default(),
            barrier_count: inv
                .residency
                .map_or(cand.dynamic_barriers_per_cta, |r| {
                    r.emission.workgroup_demand(cand.dynamic_barriers_per_cta)
                }),
            subgroup_barriers,
            launch_count: cand.launch_count,
            wave_efficiency,
            waves,
        }
        .on_device(self.has_distinct_l2)
        .map_err(CandidateEvalError::Hard)?;
        let execution = match self.physics.execution() {
            ExecutionPhysics::Cpu(_) => ExecutionUtilization::Cpu {
                physical_ctas: Some(grid_ctas),
            },
            ExecutionPhysics::Gpu(_) => ExecutionUtilization::Gpu {
                physical_ctas: grid_ctas,
                gpu_fma: cand.instruction_demand.gpu_fma,
            },
        };
        let utilization = LaunchUtilization {
            execution,
            stream: worker_efficiency,
            local: worker_efficiency,
            resident,
            vector_lane_efficiency: inv.vector_lane_efficiency,
        };
        let mut extra_missing = MissingServiceRates::default();
        if scalar_scope_mismatch {
            extra_missing |= MissingServiceRates::SCALAR;
        }
        extra_missing |= cand.instruction_demand.unresolved;
        if cand
            .instruction_demand
            .global_load_sector_bytes
            .requires_evidence()
        {
            extra_missing |= MissingServiceRates::LOAD_SECTORS;
        }
        if workgroup.is_none() {
            extra_missing |= MissingServiceRates::WORKGROUP_TRAFFIC;
        }
        if matches!(inv.capacity, ResidentCapacity::AwaitingDriver { .. }) {
            extra_missing |= MissingServiceRates::REGISTER_RESIDENCY;
        }
        if inv
            .residency
            .is_some_and(|r| r.local_bytes_per_thread != 0)
        {
            extra_missing |= MissingServiceRates::LOCAL_TRAFFIC;
        }
        if replay_cache {
            extra_missing |= MissingServiceRates::CACHE_REUSE;
        }
        if cpu_work.is_some_and(|plan| plan.participants() > self.num_sms as usize) {
            extra_missing |= MissingServiceRates::SMT;
        }

        Ok(PreparedLaunchPricing {
            demand,
            utilization,
            pattern,
            extra_missing,
        })
    }

    fn eval_prepared_launch(
        &self,
        prepared: &PreparedLaunchPricing<'_>,
        inv: &FamilyLaunchInvariants,
        point: ResponsePoint,
    ) -> Result<CandidateCostBreakdown, CandidateEvalError> {
        let (eval, mut service_load, term) = price_services_ref(
            &prepared.demand,
            self.physics,
            self.resources,
            point,
            prepared.utilization,
            prepared.pattern,
        )
        .map_err(|detail| {
            CandidateEvalError::Rejected(CandidateRejectReason::InvalidGeometry { detail })
        })?;
        service_load.missing |= prepared.extra_missing;

        Ok(CandidateCostBreakdown {
            expression: (prepared.demand.launch_count == 1
                && term.service == service_load.missing)
                .then_some(term),
            effective_regs_per_thread: inv.effective_regs,
            capacity: inv.capacity,
            compute_us: eval.compute_us,
            memory_us: eval.memory_us,
            link_us: eval.link_us,
            barrier_us: eval.barrier_us,
            launch_us: eval.launch_us,
            inclusive_window_us: eval.inclusive_window_us,
            incremental_path_us: eval.incremental_path_us,
            predicted_critical_path_us: eval.total_us,
            projected_traffic: TransferBytes {
                global: service_load.dram_bytes,
                l2: service_load.l2_bytes,
            },
            service_load,
            total_service_us: eval.serial_service_us,
        })
    }
}

struct PreparedLaunchPricing<'a> {
    demand: ServiceDemandRef<'a>,
    utilization: LaunchUtilization,
    pattern: ReadPattern,
    extra_missing: MissingServiceRates,
}

fn price_candidates(
    candidates: &[PhysicalCandidateSpec],
    physics: &DevicePhysics,
    resources: &crate::physics::ResourceGraph,
    evidence: RegisterSource,
    required_ctas: u32,
    point: ResponsePoint,
) -> Result<SelectedCandidate, String> {
    let spec = physics.spec().as_ref();
    let ctx = PrecomputedLaunchContext::new(physics, resources, required_ctas)?;
    let residency = match evidence {
        RegisterSource::Loaded(value) => Some(value),
        _ => None,
    };
    if candidates.is_empty() {
        return Err("evaluate_physical_candidates requires at least one candidate".to_string());
    }

    let mut rejected: Vec<RejectedCandidate> = Vec::new();
    let mut feasible: Vec<(usize, CandidateCostBreakdown)> = Vec::new();

    for (idx, cand) in candidates.iter().enumerate() {
        match ctx.evaluate_single_candidate(cand, evidence, point) {
            Ok(cost) => feasible.push((idx, cost)),
            Err(CandidateEvalError::Rejected(reason)) => {
                rejected.push(RejectedCandidate {
                    id: cand.id.clone(),
                    reason,
                });
            }
            Err(CandidateEvalError::Hard(err)) => return Err(err),
        }
    }

    if feasible.is_empty() {
        let summary: Vec<String> = rejected
            .iter()
            .map(|r| format!("{}: {:?}", r.id, r.reason))
            .collect();
        return Err(format!(
            "no feasible physical candidate on {:?}: [{}]",
            spec.device_id(),
            summary.join(", ")
        ));
    }

    // Equal spans can hide different amounts of overlapped traffic.
    // Prefer less total dynamic service before static per-CTA resources.
    let (best_pos, &(winner_index, winner_cost)) = feasible
        .iter()
        .enumerate()
        .min_by(|(_, (idx_a, ca)), (_, (idx_b, cb))| {
            // A complete price can serve as an incumbent. No missing terms
            // confer a speed advantage over that incumbent.
            ca.service_load.missing.is_empty().cmp(&cb.service_load.missing.is_empty()).reverse()
                .then_with(|| ca.predicted_critical_path_us.total_cmp(&cb.predicted_critical_path_us))
                .then_with(|| ca.total_service_us.total_cmp(&cb.total_service_us))
                .then_with(|| candidates[*idx_a].smem_bytes.cmp(&candidates[*idx_b].smem_bytes))
                .then_with(|| ca.effective_regs_per_thread.cmp(&cb.effective_regs_per_thread))
                .then_with(|| idx_a.cmp(idx_b))
        })
        .expect("feasible is non-empty");

    let mut winner = candidates[winner_index].clone();
    if let Some(formed) = residency {
        formed.apply(&mut winner);
    }
    let mut unresolved = Vec::new();
    for (pos, &(idx, cost)) in feasible.iter().enumerate() {
        if pos != best_pos {
            if !winner_cost.service_load.missing.is_empty() || !cost.service_load.missing.is_empty() {
                unresolved.push((idx, cost));
                continue;
            }
            rejected.push(RejectedCandidate {
                id: candidates[idx].id.clone(),
                reason: CandidateRejectReason::DominatedByWinner {
                    winner_id: winner.id.clone(),
                    candidate_us: cost.predicted_critical_path_us,
                    winner_us: winner_cost.predicted_critical_path_us,
                },
            });
        }
    }

    Ok(SelectedCandidate {
        winner_index,
        winner,
        cost: winner_cost,
        rejected,
        unresolved,
    })
}

/// Legal positive extents of an implementation. Its price is specific to
/// the current request and cannot be inferred from this predicate.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CandidateEligibility {
    /// Minimum legal extent (inclusive).
    pub min_extent: u64,
    /// Optional maximum legal extent (inclusive). `None` means unbounded (`+inf`).
    pub max_extent: Option<u64>,
    /// Required extent divisibility (`extent % divisibility == 0`; `1` = any extent).
    pub divisibility: u64,
}

impl Default for CandidateEligibility {
    fn default() -> Self {
        Self::generic()
    }
}

impl CandidateEligibility {
    /// Unbounded generic fallback eligibility (`min_extent = 1`, `max_extent = None`,
    /// `divisibility = 1`).
    pub fn generic() -> Self {
        Self {
            min_extent: 1,
            max_extent: None,
            divisibility: 1,
        }
    }

    /// Whether any positive extent in the given inclusive domain is legal.
    /// Compare the first and last possible quotient instead of multiplying
    /// back to the next multiple, which might exceed u64::MAX.
    pub fn intersects(&self, lo: u64, hi: Option<u64>) -> bool {
        let first = self.min_extent.max(lo).max(1);
        let last = self.max_extent.unwrap_or(u64::MAX).min(hi.unwrap_or(u64::MAX));
        self.divisibility != 0 && first.div_ceil(self.divisibility) <= last / self.divisibility
    }

    pub fn admits(&self, extent: u64) -> bool {
        self.intersects(extent, Some(extent))
    }
}

/// Static control barrier sites in one emitted kernel, including inline
/// helper bodies. A loop or a predicate may execute a site many times or
/// never. This is independent of the final machine instruction selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BarrierSites {
    pub workgroup: u32,
    pub subgroup: u32,
    /// PTX mbarrier wait sites, a different protocol from bar.sync.
    pub async_wait: u32,
}

impl BarrierSites {
    fn reconcile(sites: u32, demand: EventDemand) -> EventDemand {
        match (sites, demand) {
            (0, _) => EventDemand::Inapplicable,
            (_, EventDemand::Inapplicable | EventDemand::Exact(0) | EventDemand::Conditional(0)) =>
                EventDemand::Unresolved,
            (_, demand) => demand,
        }
    }

    pub fn workgroup_demand(self, demand: EventDemand) -> EventDemand {
        if self.async_wait != 0 {
            // No measured service for a polling wait on a transaction.
            return EventDemand::Unresolved;
        }
        Self::reconcile(self.workgroup, demand)
    }

    pub fn subgroup_demand(self, demand: EventDemand) -> EventDemand {
        Self::reconcile(self.subgroup, demand)
    }
}

/// Generated code carries a static census. Authored and archived code
/// can execute without the source-level proof needed for service pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BarrierEmission {
    Generated(BarrierSites),
    Opaque,
}

impl BarrierEmission {
    pub fn workgroup_demand(self, scheduled: EventDemand) -> EventDemand {
        match self {
            Self::Generated(sites) => sites.workgroup_demand(scheduled),
            Self::Opaque => EventDemand::Unresolved,
        }
    }

    pub fn subgroup_demand(self, scheduled: EventDemand) -> EventDemand {
        match self {
            Self::Generated(sites) => sites.subgroup_demand(scheduled),
            Self::Opaque => EventDemand::Unresolved,
        }
    }
}

/// The driver report for one loaded function and block shape, paired
/// with the emitter's record. Dynamic demand belongs to the workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormedKernelResources {
    pub emission: BarrierEmission,
    pub block_threads: u32,
    pub registers_per_thread: u32,
    /// Includes stack and spills. This is storage, not dynamic traffic.
    pub local_bytes_per_thread: u64,
    pub static_shared_bytes: u32,
    pub dynamic_shared_bytes: u32,
    pub max_blocks_per_sm: std::num::NonZeroU32,
}

impl FormedKernelResources {
    pub fn shared_bytes_per_block(self) -> u32 {
        self.static_shared_bytes.checked_add(self.dynamic_shared_bytes)
            .expect("formed shared storage fits the checked launch ABI")
    }

    pub(crate) fn apply(self, launch: &mut PhysicalCandidateSpec) {
        assert_eq!(launch.block_threads, self.block_threads, "occupancy belongs to this block");
        launch.regs_per_thread = self.registers_per_thread;
        launch.union_tax_extra_regs = 0;
        launch.smem_bytes = self.shared_bytes_per_block();
        launch.dynamic_barriers_per_cta = self.emission.workgroup_demand(launch.dynamic_barriers_per_cta);
        launch.instruction_demand.subgroup_barriers = self.emission.subgroup_demand(launch.instruction_demand.subgroup_barriers);
    }
}

/// One launch node inside a DAG-level plan candidate, reusing
/// [`PhysicalCandidateSpec`] as the per-launch resource/cost model.
#[derive(Clone, Debug, PartialEq)]
pub struct DagLaunchNode {
    pub id: String,
    pub launch: PhysicalCandidateSpec,
    pub residency: Option<FormedKernelResources>,
}

impl DagLaunchNode {
    /// Dynamic global spill traffic bytes charged to a launch when driver
    /// formation reports nonzero per-thread local scratch (`local_bytes_per_thread > 0`).
    /// Single owner shared by `seismic-solve` reconciliation and `builder.rs`.
    pub fn local_spill_traffic_bytes(
        spec: &PhysicalCandidateSpec,
        loaded: &FormedKernelResources,
    ) -> u64 {
        if loaded.local_bytes_per_thread == 0 {
            return 0;
        }
        let active_threads = spec.estimated_grid[0]
            .saturating_mul(spec.estimated_grid[1])
            .saturating_mul(spec.estimated_grid[2])
            .saturating_mul(u64::from(loaded.block_threads));
        loaded.local_bytes_per_thread.saturating_mul(active_threads)
    }

    /// Apply a loaded driver resource report to this launch node in-place.
    pub fn apply_loaded_residency(&mut self, loaded: FormedKernelResources) {
        if self.residency.is_none() && loaded.local_bytes_per_thread > 0 {
            let spill = Self::local_spill_traffic_bytes(&self.launch, &loaded);
            self.launch.global_bytes = self.launch.global_bytes.saturating_add(spill);
        }
        self.residency = Some(loaded);
    }

    #[cfg(test)]
    pub(crate) fn evaluate(
        &self, physics: &DevicePhysics, resources: &crate::physics::ResourceGraph, required_ctas: u32,
    ) -> Result<SelectedCandidate, String> {
        self.evaluate_at(physics, resources, required_ctas, ResponsePoint::Nominal)
    }

    fn evaluate_at(
        &self, physics: &DevicePhysics, resources: &crate::physics::ResourceGraph, required_ctas: u32,
        point: ResponsePoint,
    ) -> Result<SelectedCandidate, String> {
        let evidence = self.residency.map_or(RegisterSource::Projected, RegisterSource::Loaded);
        price_candidates(std::slice::from_ref(&self.launch), physics, resources, evidence, required_ctas, point)
    }
}

/// Bytes served at each memory level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TransferBytes {
    pub global: u64,
    pub l2: u64,
}

impl std::ops::AddAssign for TransferBytes {
    fn add_assign(&mut self, rhs: Self) {
        self.global = self.global.saturating_add(rhs.global);
        self.l2 = self.l2.saturating_add(rhs.l2);
    }
}

impl TransferBytes {
    pub(crate) fn at_level(bytes: u64, l2: bool) -> Self {
        if l2 {
            Self { global: 0, l2: bytes }
        } else {
            Self { global: bytes, l2: 0 }
        }
    }

}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum MaterializationScope {
    Declared,
    Wire { distinct_bytes: u64 },
}

impl MaterializationScope {
    fn pattern(self) -> ReadPattern {
        match self {
            Self::Declared => ReadPattern::SinglePass,
            Self::Wire { distinct_bytes } => ReadPattern::Wire { distinct_bytes },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TransferRequest {
    bytes: TransferBytes,
    scope: MaterializationScope,
}

impl TransferRequest {
    fn price(
        self,
        resources: &crate::physics::ResourceGraph,
        physics: &DevicePhysics,
        point: ResponsePoint,
    ) -> Result<(ResourceServiceBreakdown, DeviceServiceLoad), String> {
        let demand = ResourceServiceDemand {
            dram_bytes: self.bytes.global,
            l2_bytes: self.bytes.l2,
            ..ResourceServiceDemand::default()
        }.on_device(resources)?;
        price_services(&demand, physics, resources, point, LaunchUtilization::unconditioned(physics), self.scope.pattern())
            .map(|(price, load, _)| (price, load))
    }
}

/// A local transfer waits for its actual sender. A region wire waits for
/// publication by all sinks. The first accounting edge is arbitrary and
/// must never by itself decide when a multi-sink write can begin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TransferOrigin {
    Sender,
    Region(usize, usize),
}

/// Directed dependence inside a DAG. A value written once may have many
/// readers. Every reader waits for the write, but only one edge owns its work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagMaterializationEdge {
    pub from: usize,
    pub to: usize,
    /// Physical traffic additional to the explicit launches and other edges.
    pub traffic: TransferBytes,
    /// Transfer already charged elsewhere that must complete before `to`.
    pub(crate) prerequisite: TransferBytes,
    pub(crate) scope: MaterializationScope,
    pub(crate) origin: TransferOrigin,
}

impl DagMaterializationEdge {
    pub(crate) fn uses_working_set(&self, physics: &DevicePhysics) -> bool {
        self.scope.pattern().curve(physics).is_some()
    }

    /// The endpoint launches already account for every physical access.
    pub fn ordering(from: usize, to: usize) -> Self {
        Self {
            from,
            to,
            traffic: TransferBytes::default(),
            prerequisite: TransferBytes::default(),
            scope: MaterializationScope::Declared,
            origin: TransferOrigin::Sender,
        }
    }

    fn producers(&self) -> (usize, usize) {
        match self.origin {
            TransferOrigin::Sender => (self.from, self.from + 1),
            TransferOrigin::Region(lo, hi) => (lo, hi),
        }
    }

    /// Relocate a launch-local dependency into the enclosing DAG.
    pub(crate) fn offset_by(&self, base: usize) -> Self {
        Self {
            from: self.from + base,
            to: self.to + base,
            origin: match self.origin {
                TransferOrigin::Sender => TransferOrigin::Sender,
                TransferOrigin::Region(lo, hi) => TransferOrigin::Region(lo + base, hi + base),
            },
            ..*self
        }
    }
}

/// Publication of a region's output through the opened communicator. All
/// launch sinks of the region must finish before the exchange can begin.
/// Readers wait for the exchange, even when they read the same buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct DagExchange {
    pub producers: Vec<usize>,
    pub realization: crate::planning::collective::CollectiveRealization,
}

/// Complete execution candidate. Exchanges are ordered on one communicator.
/// They are services in the DAG, separate from kernel launches and memory traffic.
#[derive(Clone, Debug, PartialEq)]
pub struct DagPlanCandidate {
    pub id: String,
    pub exchanges: Vec<DagExchange>,
    pub nodes: Vec<DagLaunchNode>,
    pub edges: Vec<DagMaterializationEdge>,
}

impl DagPlanCandidate {
    /// Upper envelope for the *declared* repeated accesses, at fixed
    /// geometry and nominal rates. Each modeled replay can charge at most
    /// its size to each of DRAM and L2. Charge both simultaneously, even
    /// where the two extreme assignments cannot coexist. Under the DAG's
    /// monotone sums and maxima this covers every modeled hit fraction.
    /// This says nothing about physical transaction amplification or omitted
    /// accesses. A missing coefficient or overflow leaves the comparison open.
    pub(crate) fn replay_envelope_us(
        &self,
        physics: &DevicePhysics,
        resources: &crate::physics::ResourceGraph,
        required_ctas: u32,
    ) -> Option<f64> {
        self.response_us(physics, resources, required_ctas, true, false)
            .map(|(_, high)| high)
    }

    /// Identical producer and publication ordering plus no greater per-node
    /// demand implies no later finish at every corresponding node. Apply
    /// induction over predecessors for any nonnegative service prices. Equal
    /// aggregate bytes or identical missing-rate sets alone are insufficient.
    pub(crate) fn demand_no_greater_than(&self, other: &Self, operational: bool) -> bool {
        self.nodes.len() == other.nodes.len()
            && self.edges == other.edges
            && self.exchanges == other.exchanges
            && self.nodes.iter().zip(&other.nodes)
                .all(|(a, b)| a.residency == b.residency
                    && a.residency.is_none_or(|r| r.local_bytes_per_thread == 0)
                    // A larger working set can have a higher measured
                    // throughput. A common coefficient is established only
                    // for the same window, including cache-backed staging and
                    // replay-only streams with no distinct first pass.
                    && (!operational || (a.launch.global_bytes == b.launch.global_bytes
                        && a.launch.l2_bytes == b.launch.l2_bytes
                        && a.launch.repeated_read_bytes == b.launch.repeated_read_bytes
                        && a.launch.workgroup_bytes() == b.launch.workgroup_bytes()))
                    && a.launch.demand_no_greater_than(&b.launch))
    }
}

/// At each positive release h, these launches cannot receive any of their
/// service before h. For a unit capacity service j, every schedule must
/// therefore run until at least h + sum(work_ij for release_i >= h).
/// Between adjacent releases the set is constant, so the right endpoint
/// suffices. This is a model bound, not a physical completion guarantee:
/// isolated measurements need not bound the hardware's joint response.
///
/// Keep each suffix sum in original launch order. Sorting events by time
/// before adding would let a changed release reorder floating additions
/// and invalidate componentwise monotonicity during product pruning.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ServiceReleases(Vec<(f64, DeviceServiceLoad)>);

impl ServiceReleases {
    fn add(&mut self, release: f64, load: DeviceServiceLoad) {
        if release == 0. || load.bottleneck_us() == 0. { return; }
        let i = self.0.partition_point(|(h, _)| *h < release);
        if self.0.get(i).is_none_or(|entry| entry.0 != release) {
            // No earlier event was released between this threshold and
            // the next one. Their previous suffix sums coincide exactly.
            let next = self.0.get(i).map(|entry| entry.1).unwrap_or_default();
            self.0.insert(i, (release, next));
        }
        for (_, work) in &mut self.0[..=i] {
            *work += load;
        }
    }

    fn wall(&self, span: f64, load: DeviceServiceLoad) -> f64 {
        // The zero threshold includes every owned transfer exactly once.
        // Shared publication prerequisites only delay eligible consumers.
        self.0.iter().fold(span.max(load.bottleneck_us()), |bound, (h, work)| {
            bound.max(h + work.bottleneck_us())
        })
    }
}

/// Evaluated DAG-level critical-path & capacity-constrained wall-time breakdown.
/// Times project only priced services. Inspect `service_load.missing` before
/// claiming a ranking or reporting a duration.
#[derive(Clone, Debug)]
pub struct DagCriticalPathCost {
    pub plan_id: String,
    /// Longest-path (span) time across dependent nodes + materialization edges (µs).
    pub critical_path_us: f64,
    /// Total serial work sum across all nodes + edges (µs).
    pub total_work_us: f64,
    /// Earliest publication of each launch in plan order, including its exchange (µs).
    pub earliest_finish_us: Vec<f64>,
    /// Sum over nodes and additional edge transfers, independently by service.
    pub service_load: DeviceServiceLoad,
    pub(crate) releases: ServiceReleases,
    /// Typed prefix Jackson state: `Priced(JacksonPrefixState)` for all priced
    /// DAG evaluations (`compose_dag`, `LaunchExtension::evaluate`),
    /// or `Unpriced` for obligations-only / empty 0-launch plans.
    pub(crate) jackson: makespan::PrefixJacksonState,
    /// Span and mandatory shared-service work after each release (µs).
    pub effective_wall_us: f64,
    // Keep launch evidence attached to the exact DAG that produced it.
    pub(crate) node_costs: Vec<CandidateCostBreakdown>,
}

impl PartialEq for DagCriticalPathCost {
    fn eq(&self, other: &Self) -> bool {
        self.plan_id == other.plan_id
            && self.critical_path_us == other.critical_path_us
            && self.total_work_us == other.total_work_us
            && self.earliest_finish_us == other.earliest_finish_us
            && self.service_load == other.service_load
            && self.releases == other.releases
            && self.effective_wall_us == other.effective_wall_us
            && self.node_costs == other.node_costs
    }
}

/// The time comparison survives release of individual launch observations.
#[derive(Clone, Copy)]
pub(crate) struct DagTime {
    complete: bool,
    wall: f64,
    span: f64,
}

impl DagTime {
    pub(crate) fn compare(self, other: Self) -> std::cmp::Ordering {
        other.complete.cmp(&self.complete)
            .then_with(|| self.wall.total_cmp(&other.wall))
            .then_with(|| self.span.total_cmp(&other.span))
    }
}

impl DagCriticalPathCost {
    /// The caller compares the zero threshold and live publications.
    /// For any continuation the next threshold in B represents exactly
    /// its outstanding work at A's threshold. Above the last one it owes
    /// nothing. A future common suffix can introduce thresholds anywhere.
    pub(crate) fn releases_covered_by(&self, other: &Self) -> bool {
        let mut rest = other.releases.0.as_slice();
        for &(h, work) in &self.releases.0 {
            rest = &rest[rest.partition_point(|entry| entry.0 < h)..];
            let Some(&(_, available)) = rest.first() else { return false };
            if (work.serialize_workgroup && !available.serialize_workgroup)
                || !work.no_more_than_or_hidden_by(available, 0.)
            {
                return false;
            }
        }
        true
    }

    /// Record the compressed live-producer sink indices on the incremental
    /// Jackson prefix state before `earliest_finish_us` is projected down to
    /// one timestamp per live producer.
    pub(crate) fn set_live_sinks(&mut self, live_sinks: Vec<Vec<usize>>) {
        if let makespan::PrefixJacksonState::Priced(jackson) = &mut self.jackson {
            jackson.set_live_sinks(live_sinks);
        }
    }

    /// Sound 2D `(head, tail)` prefix dominance under arbitrary suffix
    /// attachment on live outputs, generalizing `releases_covered_by`.
    ///
    /// Never returns `true` for non-empty priced states lacking `Priced`
    /// Jackson incidence state.
    pub(crate) fn prefix_covered_by(
        &self,
        other: &Self,
        self_live_sinks: &[Vec<usize>],
        other_live_sinks: &[Vec<usize>],
    ) -> bool {
        if !self.releases_covered_by(other) {
            return false;
        }
        match (&self.jackson, &other.jackson) {
            (
                makespan::PrefixJacksonState::Priced(a),
                makespan::PrefixJacksonState::Priced(b),
            ) => {
                let Ok(prof_a) = a.to_prefix_profile(
                    self_live_sinks,
                    self.critical_path_us,
                    self.service_load,
                ) else {
                    return false;
                };
                let Ok(prof_b) = b.to_prefix_profile(
                    other_live_sinks,
                    other.critical_path_us,
                    other.service_load,
                ) else {
                    return false;
                };
                prof_a.prefix_covered_by(&prof_b)
            }
            (
                makespan::PrefixJacksonState::Unpriced,
                makespan::PrefixJacksonState::Unpriced,
            ) => {
                self.node_costs.is_empty()
                    && other.node_costs.is_empty()
                    && self.earliest_finish_us.is_empty()
                    && other.earliest_finish_us.is_empty()
                    && self.critical_path_us == 0.0
                    && other.critical_path_us == 0.0
                    && self.total_work_us == 0.0
                    && other.total_work_us == 0.0
                    && self.service_load.bottleneck_us() == 0.0
                    && other.service_load.bottleneck_us() == 0.0
            }
            _ => false,
        }
    }

    pub(crate) fn time(&self) -> DagTime {
        DagTime {
            complete: self.service_load.missing.is_empty(),
            wall: self.effective_wall_us,
            span: self.critical_path_us,
        }
    }

    pub fn node_costs(&self) -> &[CandidateCostBreakdown] {
        &self.node_costs
    }

    /// Total order for choosing an incumbent. When any price is missing
    /// this order alone says nothing about which plan will run faster.
    pub(crate) fn compare_time(&self, other: &Self) -> std::cmp::Ordering {
        self.time().compare(other.time())
    }
}

/// Ordered fold for complete plans. The comparator must refine compare_time.
/// Only the first numeric minimum and its subsequent exact ties can affect
/// the shared-rate proof. A strictly better numeric class starts that fold
/// afresh. Never use the partial proof as a sort comparator.
///
/// Separately keep the first minimum cache envelope, even before seeing a
/// priced plan. Charging both endpoints with the same summation order
/// bounds each conditional projection regardless of its chosen tier.
/// Thus any envelope beating the final priced limit also passes the original
/// projection test. A priced plan wins equality, and without a complete price
/// the envelope cannot affect selection.
pub(crate) struct Incumbent<T> {
    // When the envelope owns the numeric winner too, leave this slot empty.
    numeric: Option<(T, Result<f64, PriceError>)>,
    envelope: Option<(T, f64)>,
}

impl<T> Incumbent<T> {
    pub(crate) fn new() -> Self {
        Self { numeric: None, envelope: None }
    }

    pub(crate) fn best_priced_us(&self) -> f64 {
        let numeric = self
            .numeric
            .as_ref()
            .and_then(|(_, t)| t.as_ref().ok().copied())
            .unwrap_or(f64::INFINITY);
        let envelope = self.envelope.as_ref().map_or(f64::INFINITY, |(_, t)| *t);
        numeric.min(envelope)
    }

    pub(crate) fn consider(
        &mut self,
        item: T,
        cost: impl Fn(&T) -> &DagCriticalPathCost,
        compare: impl Fn(&T, &T) -> std::cmp::Ordering,
        replay: impl Fn(&T) -> Option<f64>,
    ) {
        self.consider_lazy(item, &cost, &cost, compare, replay, std::convert::identity);
    }

    /// Build a retained witness only when the numeric or envelope slot
    /// takes ownership. All comparisons use the same ordered fold.
    pub(crate) fn consider_lazy<V>(
        &mut self,
        item: V,
        cost: impl Fn(&V) -> &DagCriticalPathCost,
        stored_cost: impl Fn(&T) -> &DagCriticalPathCost,
        compare: impl Fn(&V, &T) -> std::cmp::Ordering,
        replay: impl Fn(&V) -> Option<f64>,
        keep: impl FnOnce(V) -> T,
    ) {
        let candidate = cost(&item);
        let current = self.numeric.as_ref().map(|(p, _)| p)
            .or_else(|| self.envelope.as_ref().map(|(p, _)| p));
        let wins = current.is_none_or(|best| match compare(&item, best) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Greater => false,
            std::cmp::Ordering::Equal => candidate.predicted_us().is_err()
                && candidate.order_for_shared_rates(stored_cost(best))
                    .is_some_and(|proof| proof.order() == ServiceOrder::NoSlower),
        });
        if candidate.service_load.missing.only_work_envelope() {
            let priced = self.numeric.as_ref().and_then(|(_, t)| t.as_ref().ok().copied());
            let limit = priced.unwrap_or(f64::INFINITY)
                .min(self.envelope.as_ref().map_or(f64::INFINITY, |(_, t)| *t));
            if candidate.effective_wall_us < limit {
                if let Some(upper) = replay(&item).filter(|&t| t < limit) {
                    debug_assert!(candidate.effective_wall_us <= upper);
                    let old = self.envelope.replace((keep(item), upper));
                    if wins {
                        self.numeric = None;
                    } else if self.numeric.is_none() {
                        // The displaced envelope still wins the numeric fold.
                        self.numeric = old.map(|(p, _)| {
                            let missing = stored_cost(&p).service_load.missing;
                            (p, Err(PriceError::MissingRates(missing)))
                        });
                    }
                    return;
                }
            }
        }
        if wins {
            let price = candidate.predicted_us();
            self.numeric = Some((keep(item), price));
        }
    }

    pub(crate) fn finish(self) -> Option<T> {
        match (self.numeric, self.envelope) {
            (None, envelope) => envelope.map(|(p, _)| p),
            (Some((_, Ok(limit))), Some((p, upper))) if upper < limit => Some(p),
            (Some((p, _)), _) => Some(p),
        }
    }
}

/// Evaluate a DAG of physical launches + materialization edges under target
/// hardware capacity constraints. Service estimates describe this plan only.
///
/// Hard-rejects cyclic/invalid DAGs and any node violating target static limits.
pub fn evaluate_dag_plan_critical_path(
    plan: &DagPlanCandidate,
    physics: &DevicePhysics,
) -> Result<DagCriticalPathCost, String> {
    let resources = default_resource_graph_for_device(physics);
    evaluate_dag_plan_critical_path_with_resources(plan, physics, &resources)
}

/// Evaluate a DAG of physical launches + materialization edges against an explicit
/// [`crate::physics::ResourceGraph`].
pub fn evaluate_dag_plan_critical_path_with_resources(
    plan: &DagPlanCandidate,
    physics: &DevicePhysics,
    resources: &crate::physics::ResourceGraph,
) -> Result<DagCriticalPathCost, String> {
    evaluate_dag_with_floor(plan, physics, resources, 1)
}

pub(crate) fn evaluate_dag_with_floor(
    plan: &DagPlanCandidate,
    physics: &DevicePhysics,
    resources: &crate::physics::ResourceGraph,
    required_ctas: u32,
) -> Result<DagCriticalPathCost, String> {
    evaluate_dag_at(plan, physics, resources, required_ctas, ResponsePoint::Nominal)
}

fn evaluate_dag_at(
    plan: &DagPlanCandidate,
    physics: &DevicePhysics,
    resources: &crate::physics::ResourceGraph,
    required_ctas: u32,
    point: ResponsePoint,
) -> Result<DagCriticalPathCost, String> {
    let ctx = PrecomputedLaunchContext::new(physics, resources, required_ctas)?;
    if plan.nodes.is_empty() {
        return Err(format!("DAG plan '{}' has zero launch nodes", plan.id));
    }

    let costs = price_launches(plan, |node| {
        ctx.price_launch(&node.launch, node.residency, point)
    })?;
    compose_dag_cost(plan, costs, |traffic| traffic.price(resources, physics, point))
}

/// The product of disjoint groups repeats the same launches and transfers.
/// A request owns one immutable device, resource graph and residency floor.
/// A bucket only accelerates lookup. Equality of the complete launch and its
/// loaded resources is required even when all projected byte counts agree.
pub(crate) struct LaunchPrices<'a> {
    // Only after every admissible completion has a proven service gap.
    // No wall-time comparison may consume this traversal's prefix states.
    pub(crate) obligations_only: bool,
    device: &'a DevicePhysics,
    resources: &'a crate::physics::ResourceGraph,
    required_ctas: u32,
    /// Precomputed once in `LaunchPrices::new` (validating `resources` once).
    ctx: Result<PrecomputedLaunchContext<'a>, String>,
    buckets: HashMap<LaunchBucket, Vec<(ComputeDemand, CandidateCostBreakdown)>>,
    transfers: HashMap<TransferRequest, (ResourceServiceBreakdown, DeviceServiceLoad)>,
}

#[derive(PartialEq, Eq, Hash)]
struct LaunchBucket {
    grid: [u64; 3],
    bytes: u64,
    l2_bytes: u64,
    repeated_read_bytes: u64,
    flops: u64,
    link: u64,
    threads: u32,
    subgroup_width: u32,
    smem_bytes: u32,
    regs_per_thread: u32,
    union_tax_extra_regs: u32,
    launch_count: u32,
    workgroup_traffic: Option<WorkgroupTraffic>,
    dynamic_barriers_per_cta: EventDemand,
    instruction_demand: InstructionDemand,
    residency: Option<FormedKernelResources>,
}

impl<'a> LaunchPrices<'a> {
    pub(crate) fn device(&self) -> &'a DevicePhysics {
        self.device
    }

    pub(crate) fn resources(&self) -> &'a crate::physics::ResourceGraph {
        self.resources
    }

    #[allow(dead_code)]
    pub(crate) fn context(&self) -> Result<&PrecomputedLaunchContext<'a>, String> {
        self.ctx.as_ref().map_err(Clone::clone)
    }

    pub(crate) fn new(
        device: &'a DevicePhysics, resources: &'a crate::physics::ResourceGraph, required_ctas: u32,
    ) -> Self {
        let ctx = PrecomputedLaunchContext::new(device, resources, required_ctas);
        Self { obligations_only: false, device, resources, required_ctas, ctx, buckets: HashMap::new(), transfers: HashMap::new() }
    }

    pub(crate) fn transfer_work(&self, bytes: TransferBytes, scope: MaterializationScope)
        -> Option<(f64, DeviceServiceLoad)> {
        let (cost, load) = (TransferRequest { bytes, scope })
            .price(self.resources, self.device, ResponsePoint::Nominal).ok()?;
        Some((cost.total_us, load))
    }

    pub(crate) fn transfer_delay_triple(
        &self,
        bytes: TransferBytes,
        scope: MaterializationScope,
    ) -> [f64; 3] {
        let req = TransferRequest { bytes, scope };
        let at = |point| {
            req.price(self.resources, self.device, point)
                .ok()
                .map(|(cost, _)| cost.total_us)
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
        };
        let nom = at(ResponsePoint::Nominal);
        let fast = at(ResponsePoint::Fast).min(nom);
        let slow = at(ResponsePoint::Slow);
        [nom, fast, slow]
    }

    pub(crate) fn endpoints(&self, dag: &DagPlanCandidate) -> Option<[DagCriticalPathCost; 2]> {
        let price = |point| evaluate_dag_at(
            dag, self.device, self.resources, self.required_ctas, point,
        ).ok().filter(|cost| cost.predicted_us().is_ok());
        Some([price(ResponsePoint::Fast)?, price(ResponsePoint::Slow)?])
    }

    pub(crate) fn launch(&mut self, node: &DagLaunchNode) -> Result<CandidateCostBreakdown, String> {
        let launch = &node.launch;
        let key = LaunchBucket {
            grid: launch.estimated_grid,
            bytes: launch.global_bytes,
            l2_bytes: launch.l2_bytes,
            repeated_read_bytes: launch.repeated_read_bytes,
            flops: launch.compute.bits_signature(),
            link: norm_zero(launch.link_us).to_bits(),
            threads: launch.block_threads,
            subgroup_width: launch.subgroup_width,
            smem_bytes: launch.smem_bytes,
            regs_per_thread: launch.regs_per_thread,
            union_tax_extra_regs: launch.union_tax_extra_regs,
            launch_count: launch.launch_count,
            workgroup_traffic: launch.workgroup_traffic,
            dynamic_barriers_per_cta: launch.dynamic_barriers_per_cta,
            instruction_demand: launch.instruction_demand,
            residency: node.residency,
        };
        if let Some(bucket) = self.buckets.get(&key) {
            if let Some((_, cost)) = bucket.iter().find(|(compute, _)| compute == &launch.compute) {
                return Ok(*cost);
            }
        }
        let ctx = self.ctx.as_ref().map_err(Clone::clone)?;
        let cost = ctx.price_launch(launch, node.residency, ResponsePoint::Nominal)?;
        self.buckets.entry(key).or_default().push((launch.compute.clone(), cost));
        Ok(cost)
    }

    /// Price only a newly appended region. Its cross-region edges must
    /// wait on exactly the same set of sinks whose maximum publication
    /// time the parent retained. Reject any other topology for full replay.
    pub(crate) fn extension(
        &mut self,
        plan: &DagPlanCandidate,
        base: usize,
        sources: &[(usize, usize)],
    ) -> Option<LaunchExtension> {
        let n = plan.nodes.len();
        if base >= n || !plan.exchanges.is_empty()
            || plan.edges.iter().any(|e| e.from >= e.to || e.to >= n)
        {
            return None;
        }
        let mut owners = vec![None; base];
        let mut sink_counts = vec![0; sources.len()];
        for (source, &(lo, hi)) in sources.iter().enumerate() {
            if lo >= hi || hi > base { return None; }
            sink_counts[source] = hi - lo;
            for slot in &mut owners[lo..hi] {
                if slot.replace(source).is_some() { return None; }
            }
        }
        // A prior sink may already feed a different region. Only edges
        // internal to its producer exclude it from that producer's sinks.
        let mut internal = vec![false; base];
        for edge in plan.edges.iter().filter(|e| e.to < base) {
            if let Some(source) = owners[edge.from] {
                if owners[edge.to] == Some(source) && !internal[edge.from] {
                    internal[edge.from] = true;
                    sink_counts[source] -= 1;
                }
            }
        }

        let mut steps: Vec<_> = (base..n).map(|_| ForwardStep::default()).collect();
        let mut external = std::collections::BTreeMap::new();
        let mut seen = std::collections::HashSet::new();
        for edge in plan.edges.iter().filter(|e| e.to >= base) {
            let step = &mut steps[edge.to - base];
            let (delay, load) = step.incoming.charge(edge, |t| {
                t.price(self.resources, self.device, ResponsePoint::Nominal)
            }).ok()?;
            if load.bottleneck_us() > 0. {
                let (lo, hi) = edge.producers();
                if !(lo..hi).contains(&edge.from) || hi > edge.to { return None; }
                let release = if lo >= base {
                    TransferRelease::Local(lo - base, hi - base)
                } else {
                    let source = owners[edge.from]?;
                    // The compressed boundary retains one maximum per
                    // publication, not the time of an arbitrary member.
                    if (lo, hi) != sources[source] && sink_counts[source] != 1 {
                        return None;
                    }
                    TransferRelease::Published(source)
                };
                step.transfers.push((release, load));
            }
            if edge.from >= base {
                step.parents.push((edge.from - base, delay));
                continue;
            }
            let source = owners[edge.from]?;
            if internal[edge.from] || !seen.insert((edge.from, edge.to)) { return None; }
            let (expected, count) = external.entry((source, edge.to - base)).or_insert((delay, 0));
            if *expected != delay { return None; }
            *count += 1;
        }
        for ((source, dest), (delay, count)) in external {
            if count != sink_counts[source] { return None; }
            steps[dest].publications.push((source, delay));
        }
        let nodes = if base == 0 {
            price_launches(plan, |node| self.launch(node)).ok()?
        } else {
            plan.nodes[base..].iter().map(|node| self.launch(node)).collect::<Result<_, _>>().ok()?
        };
        Some(LaunchExtension { obligations_only: self.obligations_only, steps, nodes, sources: sources.len() })
    }

    pub(crate) fn dag(&mut self, plan: &DagPlanCandidate) -> Result<DagCriticalPathCost, String> {
        if plan.nodes.is_empty() {
            return Err(format!("DAG plan '{}' has zero launch nodes", plan.id));
        }
        let costs = price_launches(plan, |node| self.launch(node))?;
        compose_dag(plan, costs, self.obligations_only, |traffic| {
            use std::collections::hash_map::Entry;
            Ok(*match self.transfers.entry(traffic) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(traffic.price(self.resources, self.device, ResponsePoint::Nominal)?),
            })
        })
    }
}

#[derive(Clone, Copy, Default)]
struct OrderedWork {
    load: DeviceServiceLoad,
    time: f64,
}

impl OrderedWork {
    fn charge(
        &mut self,
        e: &DagMaterializationEdge,
        mut transfer: impl FnMut(TransferRequest) -> Result<(ResourceServiceBreakdown, DeviceServiceLoad), String>,
    ) -> Result<(f64, DeviceServiceLoad), String> {
        let (work, load) = transfer(TransferRequest { bytes: e.traffic, scope: e.scope })?;
        self.load += load;
        self.time += work.total_us;
        let delay = if e.prerequisite == TransferBytes::default() {
            work.total_us
        } else {
            let required = TransferBytes {
                global: e.traffic.global.checked_add(e.prerequisite.global)
                    .ok_or("combined materialization prerequisite exceeds u64 global bytes")?,
                l2: e.traffic.l2.checked_add(e.prerequisite.l2)
                    .ok_or("combined materialization prerequisite exceeds u64 cache bytes")?,
            };
            let (delay, demand) = transfer(TransferRequest { bytes: required, scope: e.scope })?;
            self.load.missing |= demand.missing;
            // Another edge owns the work, but this dependency can still
            // change the critical path under a different measured response.
            self.load.varies |= demand.varies;
            self.load.extrapolated_working_set |= demand.extrapolated_working_set;
            delay.total_us
        };
        Ok((delay, load))
    }

    fn append(&mut self, incoming: Self, node: &CandidateCostBreakdown) {
        self.load += incoming.load;
        self.load += node.service_load;
        self.time += incoming.time;
        self.time += node.predicted_critical_path_us;
    }
}

#[derive(Clone, Copy, Default)]
struct ForwardPrefix {
    work: OrderedWork,
    span: f64,
}

enum TransferRelease {
    Local(usize, usize),
    Published(usize),
}

impl TransferRelease {
    fn time(&self, local: &[f64], prior: &[f64]) -> f64 {
        match *self {
            Self::Local(lo, hi) => local[lo..hi].iter().copied().fold(0., f64::max),
            Self::Published(i) => prior[i],
        }
    }
}

#[derive(Default)]
struct ForwardStep {
    transfers: Vec<(TransferRelease, DeviceServiceLoad)>,
    incoming: OrderedWork,
    parents: Vec<(usize, f64)>,
    publications: Vec<(usize, f64)>,
}

impl ForwardStep {
    fn append(
        &self,
        prefix: &mut ForwardPrefix,
        node: &CandidateCostBreakdown,
        prior: &[f64],
        local: &[f64],
    ) -> (f64, f64) {
        let mut start = 0.0f64;
        for &(parent, delay) in &self.parents {
            start = start.max(local[parent] + delay);
        }
        for &(source, delay) in &self.publications {
            start = start.max(prior[source] + delay);
        }
        let finish = start + node.predicted_critical_path_us;
        prefix.span = prefix.span.max(finish);
        prefix.work.append(self.incoming, node);
        (start, finish)
    }
}

/// The compiled transition keeps local launches and transfer charges in
/// original evaluator order, independent of the preceding launch timings.
pub(crate) struct LaunchExtension {
    obligations_only: bool,
    steps: Vec<ForwardStep>,
    nodes: Vec<CandidateCostBreakdown>,
    sources: usize,
}

impl LaunchExtension {
    /// Diagnostic state only. The caller restores the complete DAG for
    /// terminal ranking, identity and any request for execution evidence.
    pub(crate) fn evaluate(&self, parent: &DagCriticalPathCost) -> DagCriticalPathCost {
        assert_eq!(parent.earliest_finish_us.len(), self.sources);
        let mut prefix = ForwardPrefix {
            span: parent.critical_path_us,
            work: OrderedWork { load: parent.service_load, time: parent.total_work_us },
        };
        let mut local = Vec::with_capacity(self.steps.len());
        let mut releases = parent.releases.clone();
        let (jackson, effective_wall_us) = if !self.obligations_only {
            let makespan::PrefixJacksonState::Priced(parent_jackson) = &parent.jackson else {
                panic!("priced LaunchExtension::evaluate requires PrefixJacksonState::Priced parent");
            };
            let source_sinks = parent_jackson
                .exact_source_sinks(self.sources)
                .expect("priced LaunchExtension::evaluate requires explicit live_sinks matching self.sources")
                .to_vec();
            let base = parent_jackson.launches();
            let mut jackson = parent_jackson.clone();
            for (step, node) in self.steps.iter().zip(&self.nodes) {
                let (start, finish) = step.append(&mut prefix, node, &parent.earliest_finish_us, &local);
                let mut step_transfers = Vec::with_capacity(step.transfers.len());
                for (release, load) in &step.transfers {
                    let head_us = release.time(&local, &parent.earliest_finish_us);
                    releases.add(head_us, *load);
                    step_transfers.push((head_us, *load));
                }
                releases.add(start, node.service_load);
                jackson.push_step(
                    node.predicted_critical_path_us,
                    start,
                    finish,
                    node.service_load,
                    &step.parents,
                    &step.publications,
                    &source_sinks,
                    &step_transfers,
                    base,
                );
                local.push(finish);
            }
            let wall_us = if let Some(wall) = jackson.wall_bound(prefix.span, prefix.work.load) {
                prefix.work.load.missing |= wall.missing;
                wall.effective_wall_us
            } else {
                releases.wall(prefix.span, prefix.work.load)
            };
            (makespan::PrefixJacksonState::Priced(jackson), wall_us)
        } else {
            for (step, node) in self.steps.iter().zip(&self.nodes) {
                let (_, finish) = step.append(&mut prefix, node, &parent.earliest_finish_us, &local);
                local.push(finish);
            }
            (
                makespan::PrefixJacksonState::Unpriced,
                releases.wall(prefix.span, prefix.work.load),
            )
        };
        DagCriticalPathCost {
            plan_id: String::new(),
            critical_path_us: prefix.span,
            total_work_us: prefix.work.time,
            earliest_finish_us: local,
            service_load: prefix.work.load,
            effective_wall_us,
            releases,
            jackson,
            node_costs: Vec::new(),
        }
    }
}

fn price_launches(
    plan: &DagPlanCandidate,
    mut price: impl FnMut(&DagLaunchNode) -> Result<CandidateCostBreakdown, String>,
) -> Result<Vec<CandidateCostBreakdown>, String> {
    let mut costs = Vec::with_capacity(plan.nodes.len());
    for node in &plan.nodes {
        let mut cost = price(node)
            .map_err(|e| format!("DAG plan '{}' node '{}': {e}", plan.id, node.id))?;
        // The launch-local expression is preserved in the price pool. Clear
        // only this projection when a plan observes additional work.
        if plan.nodes.len() != 1 || !plan.edges.is_empty() || !plan.exchanges.is_empty() {
            cost.expression = None;
        }
        costs.push(cost);
    }
    Ok(costs)
}

/// Replay each launch and transfer at its original position. Summing a
/// group subtotal would change floating-point rounding across a boundary.
fn compose_dag_cost(
    plan: &DagPlanCandidate,
    node_costs: Vec<CandidateCostBreakdown>,
    transfer: impl FnMut(TransferRequest) -> Result<(ResourceServiceBreakdown, DeviceServiceLoad), String>,
) -> Result<DagCriticalPathCost, String> {
    compose_dag(plan, node_costs, false, transfer)
}

fn compose_dag(
    plan: &DagPlanCandidate,
    node_costs: Vec<CandidateCostBreakdown>,
    obligations_only: bool,
    mut transfer: impl FnMut(TransferRequest) -> Result<(ResourceServiceBreakdown, DeviceServiceLoad), String>,
) -> Result<DagCriticalPathCost, String> {
    let launches = plan.nodes.len();
    let n = launches + plan.exchanges.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    // Append work in launch order, charging incoming transfers at the
    // destination and publication once at the last producer. Summing all
    // nodes before all edges lets a suffix change earlier rounding.
    let mut incoming = vec![OrderedWork::default(); launches];
    let mut transfers = Vec::new();
    let mut exchange_time = vec![0.0; if plan.exchanges.is_empty() { 0 } else { launches }];

    // Each authorized exchange contributes one measured duration, regardless
    // of fan-in or fan-out. The communicator cannot issue a later exchange
    // until all participants have been released from the previous one.
    let mut publication: Vec<_> = if plan.exchanges.is_empty() {
        Vec::new()
    } else {
        (0..launches).collect()
    };
    for (i, exchange) in plan.exchanges.iter().enumerate() {
        let service = launches + i;
        if exchange.producers.is_empty() {
            return Err(format!("DAG plan '{}' exchange {i} has no producer", plan.id));
        }
        if i > 0 {
            if !exchange.realization.target().same_opening(plan.exchanges[0].realization.target()) {
                return Err(format!("DAG plan '{}' mixes communicator openings", plan.id));
            }
            adj[service - 1].push((service, 0.0));
            indeg[service] += 1;
        }
        for &p in &exchange.producers {
            if publication.get(p) != Some(&p) {
                return Err(format!("DAG plan '{}' invalid or repeated exchange producer {p}", plan.id));
            }
            publication[p] = service;
            adj[p].push((service, 0.0));
            indeg[service] += 1;
        }
        let last = *exchange.producers.iter().max().expect("nonempty exchange");
        exchange_time[last] = exchange.realization.estimated_us();
    }
    for e in &plan.edges {
        if e.from >= launches || e.to >= launches {
            return Err(format!(
                "DAG plan '{}' edge {} -> {} out of range (node_count={n})",
                plan.id, e.from, e.to
            ));
        }
        if e.from == e.to {
            return Err(format!(
                "DAG plan '{}' contains self-loop on node {}",
                plan.id, e.from
            ));
        }
        let (delay_us, load) = incoming[e.to].charge(e, &mut transfer)?;
        if load.bottleneck_us() > 0. {
            let (lo, hi) = e.producers();
            if !(lo..hi).contains(&e.from) || hi > launches {
                return Err(format!("invalid materialization publication {lo}..{hi}"));
            }
            if !obligations_only {
                transfers.push((e.to, TransferRelease::Local(lo, hi), load));
            }
        }
        let writer = publication.get(e.from).copied().unwrap_or(e.from);
        adj[writer].push((e.to, delay_us));
        indeg[e.to] += 1;
    }

    // Kahn's topological sort + longest-path critical-path DP.
    let mut queue: std::collections::VecDeque<usize> =
        (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut topo_order = Vec::with_capacity(n);
    let mut durations = vec![0.0f64; n];
    let mut earliest_start = vec![0.0f64; n];
    let mut earliest_finish = vec![0.0f64; n];

    while let Some(u) = queue.pop_front() {
        topo_order.push(u);
        let duration = if u < launches {
            node_costs[u].predicted_critical_path_us
        } else {
            plan.exchanges[u - launches].realization.estimated_us()
        };
        durations[u] = duration;
        let ef = earliest_start[u] + duration;
        earliest_finish[u] = ef;
        for &(v, edge_us) in &adj[u] {
            earliest_start[v] = earliest_start[v].max(ef + edge_us);
            indeg[v] -= 1;
            if indeg[v] == 0 {
                queue.push_back(v);
            }
        }
    }

    if topo_order.len() != n {
        return Err(format!(
            "DAG plan '{}' contains a dependency cycle ({}/{n} nodes visited)",
            plan.id,
            topo_order.len()
        ));
    }

    let critical_path_us = earliest_finish
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let mut aggregate = OrderedWork::default();
    for (i, (node, transfer)) in node_costs.iter().zip(incoming).enumerate() {
        aggregate.append(transfer, node);
        if let Some(&exchange) = exchange_time.get(i) {
            aggregate.time += exchange;
        }
    }
    let OrderedWork { load: mut service_load, time: total_work_us } = aggregate;
    let full_earliest_finish = earliest_finish.clone();
    for (launch, writer) in publication.into_iter().enumerate() {
        earliest_finish[launch] = earliest_finish[writer];
    }
    earliest_finish.truncate(launches);
    let mut releases = ServiceReleases::default();
    let (jackson, effective_wall_us) = if !obligations_only {
        // Stable destination order reproduces the incremental append path.
        transfers.sort_by_key(|e| e.0);
        let mut transfers = transfers.into_iter().peekable();
        let mut resolved_transfers = Vec::new();
        for (i, (&start, node)) in earliest_start.iter().zip(&node_costs).enumerate() {
            while let Some((_, release, load)) = transfers.next_if(|e| e.0 == i) {
                let head_us = release.time(&earliest_finish, &[]);
                releases.add(head_us, load);
                resolved_transfers.push((i, head_us, load));
            }
            releases.add(start, node.service_load);
        }
        let node_loads: Vec<DeviceServiceLoad> =
            node_costs.iter().map(|c| c.service_load).collect();
        let jackson = makespan::JacksonPrefixState::new(
            topo_order,
            durations,
            earliest_start,
            full_earliest_finish,
            node_loads,
            adj,
            resolved_transfers,
            launches,
        );
        let wall_us = if let Some(wall) = jackson.wall_bound(critical_path_us, service_load) {
            service_load.missing |= wall.missing;
            wall.effective_wall_us
        } else {
            releases.wall(critical_path_us, service_load)
        };
        (makespan::PrefixJacksonState::Priced(jackson), wall_us)
    } else {
        (
            makespan::PrefixJacksonState::Unpriced,
            releases.wall(critical_path_us, service_load),
        )
    };

    Ok(DagCriticalPathCost {
        plan_id: plan.id.clone(),
        critical_path_us,
        total_work_us,
        earliest_finish_us: earliest_finish,
        service_load,
        effective_wall_us,
        releases,
        jackson,
        node_costs,
    })
}

/// Use the cheapest priced plan as incumbent, breaking ties by span and
/// total work. A strictly lower replay envelope can displace it. Missing
/// coefficients leave a provisional choice and unresolved comparisons.
pub fn select_best_dag_plan(
    plans: &[DagPlanCandidate],
    physics: &DevicePhysics,
) -> Result<(usize, DagCriticalPathCost, Vec<(String, String)>), String> {
    let resources = default_resource_graph_for_device(physics);
    select_best_dag_plan_with_resources(plans, physics, &resources)
}

/// Select the best DAG-level plan against an explicit [`crate::physics::ResourceGraph`].
pub fn select_best_dag_plan_with_resources(
    plans: &[DagPlanCandidate],
    physics: &DevicePhysics,
    resources: &crate::physics::ResourceGraph,
) -> Result<(usize, DagCriticalPathCost, Vec<(String, String)>), String> {
    if plans.is_empty() {
        return Err("select_best_dag_plan requires at least one DAG plan".to_string());
    }
    let mut best = Incumbent::new();
    // Diagnostics need the input order and price status of feasible plans.
    // Keep per-launch costs and publication times only for contenders.
    let mut evaluated = Vec::new();
    let mut rejected = Vec::new();
    for (idx, p) in plans.iter().enumerate() {
        match evaluate_dag_plan_critical_path_with_resources(p, physics, resources) {
            Ok(cost) => {
                evaluated.push((idx, cost.service_load.missing, cost.effective_wall_us));
                best.consider(
                    (idx, cost),
                    |(_, cost)| cost,
                    |(_, a), (_, b)| a.compare_time(b)
                        .then_with(|| a.total_work_us.total_cmp(&b.total_work_us)),
                    |(i, _)| plans[*i].replay_envelope_us(physics, resources, 1),
                );
            }
            Err(err) => rejected.push((p.id.clone(), err)),
        }
    }
    let Some((win_idx, winner_cost)) = best.finish() else {
        return Err(format!(
            "no feasible DAG plan on {:?}: {:?}",
            physics.spec().device_id(),
            rejected
        ));
    };
    for (idx, missing, wall_us) in evaluated {
        if idx == win_idx {
            continue;
        }
        rejected.push((
            plans[idx].id.clone(),
            if !missing.is_empty() || !winner_cost.service_load.missing.is_empty() {
                format!("unresolved ranking against '{}' due to missing {:?} or {:?}",
                    winner_cost.plan_id, missing, winner_cost.service_load.missing)
            } else {
                format!("selected '{}' ({:.3} us vs {:.3} us)",
                    winner_cost.plan_id, winner_cost.effective_wall_us, wall_us)
            },
        ));
    }
    Ok((win_idx, winner_cost, rejected))
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_operand::recipe::{StorageCapabilities, SubgroupOps};
    use seismic_operand::{
        DeviceCapabilities, HardExecutionLimits, HostNode, MemoryBackingKind, MemoryLevelSpec,
        OnChipHierarchySpec, PhysicalIdentity, PhysicalService, SharedPoolSpec,
    };

    #[allow(clippy::too_many_arguments)]
    pub(super) fn make_test_spec(
        num_sms: u32,
        _vec_fp32_tflops: f64,
        _stream_bw_gb_s: f64,
        max_smem_per_cta: u32,
        max_regs_per_thread: u32,
        max_regs_per_sm: u32,
        max_ctas_per_sm: u32,
        max_warps_per_sm: u32,
        subgroup: SubgroupContract,
        matrix_atoms: Vec<MatrixAtomSpec>,
        dialect: DialectVersionFloor,
        _mem_latency_ns: f64,
        union_tax: bool,
    ) -> DeviceSpec {
        let mut shared_pools = Vec::new();
        let wg_backing = if union_tax {
            let rf_bytes = u64::from(max_regs_per_sm).saturating_mul(4);
            let min_reserve = (rf_bytes / 7).min(16 * 1024);
            let total_bytes = rf_bytes.saturating_add(min_reserve).max(2);
            shared_pools.push(SharedPoolSpec {
                id: 0,
                total_bytes,
                register_union_tax: 0.25,
            });
            MemoryBackingKind::SharedCapacity
        } else {
            MemoryBackingKind::Dedicated
        };
        let mut memory_levels = Vec::new();
        if max_smem_per_cta > 0 {
            memory_levels.push(MemoryLevelSpec {
                role: seismic_operand::MemoryLevelRole::Workgroup,
                level_name: "smem".to_string(),
                backing: wg_backing,
                capacity_bytes: Some(u64::from(max_smem_per_cta)),
                shared_pool_id: union_tax.then_some(0),
            });
        }
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::L2,
            level_name: "l2".to_string(),
            backing: MemoryBackingKind::Dedicated,
            capacity_bytes: Some(64 * 1024 * 1024),
            shared_pool_id: None,
        });
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::Dram,
            level_name: "dram".to_string(),
            backing: MemoryBackingKind::Dedicated,
            capacity_bytes: None,
            shared_pool_id: None,
        });
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0x88; 16]),
            DeviceCapabilities {
                subgroup_ops: if subgroup == SubgroupContract::NoSubgroup { SubgroupOps::NONE } else { SubgroupOps::FULL },
                subgroup,
                matrix_atoms,
                packed_dots: Vec::new(),
                storage: StorageCapabilities {
                    storage_buffer_16bit: true,
                    workgroup_16bit: true,
                    native_shared_load_width_bytes: 16,
                    ..StorageCapabilities::default()
                },
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm,
                    max_warps_per_sm,
                    max_regs_per_thread,
                    max_regs_per_sm,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: max_smem_per_cta,
                max_static_smem_bytes_per_cta: max_smem_per_cta.min(48 * 1024),
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [i32::MAX as u32, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            },
            dialect,
            OnChipHierarchySpec {
                memory_levels,
                shared_pools,
                host_numa_node: HostNode::Node(0),
                execution_domain_ids: (0..num_sms).collect(),
            },
        )
        .unwrap()
    }

    pub(super) fn make_test_physics(
        spec: &DeviceSpec,
        vec_fp32_tflops: f64,
        stream_bw_gb_s: f64,
    ) -> DevicePhysics {
        DevicePhysics::test_fixture(spec, |service| {
            Ok(match service {
                PhysicalService::DramRead => stream_bw_gb_s,
                PhysicalService::L2Read => stream_bw_gb_s * 3.0,
                PhysicalService::LoadStore => stream_bw_gb_s * 6.0,
                PhysicalService::WorkgroupMemory => stream_bw_gb_s * 6.0,
                PhysicalService::WorkgroupBarrier => 20.0,
                PhysicalService::SubgroupBarrier => 10.0,
                PhysicalService::Launch => 3000.0,
                PhysicalService::VectorF32 => vec_fp32_tflops * 1e3,
                PhysicalService::Matrix(_) => vec_fp32_tflops * 8.0 * 1e3,
                PhysicalService::GpuGroup | PhysicalService::GpuFmaStep | PhysicalService::GpuFmaWave => 1e6,
                _ => 1e3,
            })
        })
        .unwrap()
    }

    pub(super) fn test_spec(vec_fp32_tflops: f64, stream_bw_gb_s: f64) -> DeviceSpec {
        make_test_spec(
            64,
            vec_fp32_tflops,
            stream_bw_gb_s,
            99 * 1024,
            255,
            65_536,
            16,
            48,
            SubgroupContract::GuaranteedFixed(32),
            Vec::new(),
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            300.0,
            false,
        )
    }

    pub(super) fn test_physics(vec_fp32_tflops: f64, stream_bw_gb_s: f64) -> DevicePhysics {
        let spec = test_spec(vec_fp32_tflops, stream_bw_gb_s);
        make_test_physics(&spec, vec_fp32_tflops, stream_bw_gb_s)
    }

    #[test]
    fn calibrated_amx_session_tracks_physical_ctas_not_product_steps() {
        use seismic_operand::{PhysicalService, recipe::{ExecutionModeEdge, ExecutionModeKind}};
        let base = make_test_spec(
            4, 2., 100., 0, 128, 4096, 1, 1, SubgroupContract::NoSubgroup, vec![],
            DialectVersionFloor::CpuIsa { arch: CpuArchKind::X86_64, simd_lanes: 16 },
            80., false,
        );
        let mut caps = base.capabilities().clone();
        caps.execution_mode_edges.push(ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig, clobbers_vector_regs: false,
            cluster_shared_unit: false, enter_cost_ns: 0, exit_cost_ns: 0,
        });
        let mut atom = MatrixAtomSpec::new_dense(
            16, 16, 32, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32,
            seismic_operand::MatrixAtomScope::Thread, None,
            seismic_operand::MatrixLayoutTransparency::ExplicitLaneMap,
        );
        atom.mode_edge_index = Some(0);
        caps.matrix_atoms.push(atom);
        let spec = seismic_operand::DeviceSpec::try_new(
            base.device_id().clone(), caps, base.limits().clone(), base.dialect_floor(),
            base.hierarchy().clone(),
        ).unwrap();
        let amx_id = spec.legal_matrix_atoms()[0].id();
        let profile = DevicePhysics::test_fixture(&spec, |key| Ok(match key {
            PhysicalService::Matrix(id) if id == amx_id => 8.,
            PhysicalService::CpuTileSession => 0.004,
            _ => 1.,
        })).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let project = |physical_ctas, compute_ops| price_services(
            &ResourceServiceDemand {
                compute: ComputeDemand::default_matrix(0, compute_ops),
                ..Default::default()
            }, &profile, &graph, ResponsePoint::Nominal,
            LaunchUtilization {
                execution: ExecutionUtilization::Cpu { physical_ctas },
                ..LaunchUtilization::unconditioned(&profile)
            },
            ReadPattern::SinglePass,
        );
        assert!(project(None, 8000.).is_err());
        assert_eq!(project(Some(4), 8000.).unwrap().0.compute_us, 2.);
        assert_eq!(project(Some(8), 8000.).unwrap().0.compute_us, 3.);
        assert_eq!(project(Some(4), 16000.).unwrap().0.compute_us, 3.);
    }

    #[test]
    fn calibrated_matrix_service_requires_the_realized_atom_and_mode() {
        let atoms = [MatrixElem::F16, MatrixElem::BF16].map(|input|
            MatrixAtomSpec::new_dense(16, 8, 16, input, input, MatrixElem::F32,
                seismic_operand::MatrixAtomScope::Subgroup, Some(32),
                seismic_operand::MatrixLayoutTransparency::ExplicitLaneMap));
        let device = make_test_spec(64, 1., 1., 99 * 1024, 255, 65536, 16, 48,
            SubgroupContract::GuaranteedFixed(32), atoms.to_vec(),
            DialectVersionFloor::CudaPtx { sm_arch: 120, ptx_major: 8, ptx_minor: 7 },
            300., false);
        let legal = device.legal_matrix_atoms();
        let id0 = legal[0].id();
        let id1 = legal[1].id();
        let profile = DevicePhysics::test_fixture(&device, |service| Ok(match service {
            seismic_operand::PhysicalService::Matrix(id) if id == id0 => 4.,
            seismic_operand::PhysicalService::Matrix(id) if id == id1 => 8.,
            _ => 1.,
        })).unwrap();
        let price = |compute: ComputeDemand| {
            let demand = ResourceServiceDemand {
                compute, ..Default::default()
            };
            project_resource_services(&demand, &profile).unwrap()
        };
        for (index, expected) in [(0, 2.), (1, 1.)] {
            let typed = |mode| MatrixInstruction::new(index, mode);
            let (cost, load) = price(ComputeDemand::matrix(typed(MatrixMode::Default), 8000.));
            assert!(load.missing.is_empty());
            assert_eq!(cost.compute_us, expected);
            let mut arithmetic = ArithmeticDemand::default();
            arithmetic.set(CpuScalarOp::Bf16ToF32, EventDemand::Exact(1000));
            let (fused, fused_load) = project_resource_services(&ResourceServiceDemand {
                compute: ComputeDemand::matrix(typed(MatrixMode::Default), 8000.), arithmetic,
                ..Default::default()
            }, &profile).unwrap();
            assert!(fused_load.missing.is_empty() && fused_load.varies);
            assert_eq!(fused.compute_us, expected + 1.);
            for mode in [MatrixMode::Proposed, MatrixMode::Exact] {
                assert_eq!(
                    price(ComputeDemand::matrix(typed(mode), 8000.)).1.missing,
                    MissingServiceRates::MATRIX_IDENTITY
                );
                assert!(!typed(mode).is_measured());
            }
        }
        assert!(!price(ComputeDemand::unpriced_residual(8000.)).1.missing.is_empty());
    }

    #[test]
    fn rate_evidence_distinguishes_unknown_from_zero_and_charges_only_demand() {
        let spec = test_spec(16., 500.);
        let profile = DevicePhysics::test_fixture(&spec, |service| Ok(match service {
            seismic_operand::PhysicalService::VectorF32 => 8_000.,
            seismic_operand::PhysicalService::DramRead => 500.,
            seismic_operand::PhysicalService::Launch => 1_000.,
            seismic_operand::PhysicalService::WorkgroupBarrier => 50.,
            _ => 1.,
        })).unwrap();
        let mut demand = ResourceServiceDemand::default();
        assert_eq!(evaluate_resource_services(&demand, &profile).unwrap().total_us, 0.);
        demand.compute = ComputeDemand::unpriced_residual(1.6e9);
        demand.dram_bytes = 100_000_000;
        demand.launch_count = 1;
        demand.barrier_count = EventDemand::Exact(100);
        assert!(evaluate_resource_services(&demand, &profile).is_err());
        demand.compute = ComputeDemand::vector_fp32(1.6e9);
        assert_eq!(evaluate_resource_services(&demand, &profile).unwrap().total_us, 206.);
        assert!(DevicePhysics::test_fixture(&spec, |_| Ok(f64::NAN)).is_err());
    }

    #[test]
    fn rate_evidence_does_not_infer_rates_across_services_or_timing_boundaries() {
        use seismic_operand::{PrimedGridRead, ReadObservation};
        let target = test_spec(16.0, 500.0);
        let reads = [32u64, 64].map(|bytes| {
            ReadObservation::new(
                PrimedGridRead {
                    bytes,
                    grid_ctas: 1,
                    block_threads: 32,
                    subgroup_width: 32,
                },
                [500.0; 5],
            )
            .unwrap()
        });
        let operational = target.calibrate_operational(reads.into(), |_| Ok(1.0)).unwrap();
        let graph = default_resource_graph_for_device(&operational);
        // Operational-only physics does not fabricate attributed DRAM bandwidth.
        assert!(graph.dram_level().read_bw_gb_s().is_err());
        assert!(graph.barrier_latency_ns().is_ok());
        assert!(graph.stream_window_per_worker(1).is_err());
        assert!(graph.has_workgroup_memory());
        assert!(ContractionRoofline::from_physics(
            &operational,
            &OperandFormat::from_registry_name("bf16").unwrap()
        )
        .is_err());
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
        let r_slow_nvfp4 = ContractionRoofline::from_physics(&slow_mem, &nvfp4).unwrap();
        let r_fast_nvfp4 = ContractionRoofline::from_physics(&fast_mem, &nvfp4).unwrap();
        let r_fast_bf16 = ContractionRoofline::from_physics(&fast_mem, &bf16).unwrap();

        // slow_mem: ridge = 100 FLOPs/B, b_w = 0.5625 -> ceil(100 * 0.5625 / 2) = 29
        assert_eq!(r_slow_nvfp4.m_crossover(), 29);
        // fast_mem: ridge = 50 FLOPs/B, b_w = 0.5625 -> ceil(50 * 0.5625 / 2) = 15
        assert_eq!(r_fast_nvfp4.m_crossover(), 15);
        // fast_mem BF16: ridge = 50 FLOPs/B, b_w = 2.0 -> ceil(50 * 2.0 / 2) = 50
        assert_eq!(r_fast_bf16.m_crossover(), 50);
    }

    #[test]
    fn preferred_subgroup_size_derived_from_target_never_hardcoded() {
        let wave64 = make_test_spec(
            64,
            32.0,
            1000.0,
            64 * 1024,
            128,
            32_768,
            16,
            32,
            SubgroupContract::GuaranteedFixed(64),
            vec![],
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            260.0,
            false,
        );
        assert_eq!(wave64.capabilities().subgroup.preferred_fixed_width(), Some(64));

        let cpu = make_test_spec(
            16,
            1.5,
            100.0,
            0,
            32,
            4096,
            1,
            1,
            SubgroupContract::NoSubgroup,
            vec![],
            DialectVersionFloor::CpuIsa {
                simd_lanes: 4,
                arch: CpuArchKind::Aarch64,
            },
            80.0,
            false,
        );
        assert_eq!(cpu.capabilities().subgroup.preferred_fixed_width(), None);

        let wave32_64 = make_test_spec(
            64,
            32.0,
            1000.0,
            64 * 1024,
            128,
            32_768,
            16,
            32,
            SubgroupContract::RequestableSet {
                sizes: vec![32, 64],
                require_full_subgroups: false,
            },
            vec![],
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
            260.0,
            false,
        );
        assert_eq!(wave32_64.capabilities().subgroup.preferred_fixed_width(), Some(32));
    }


    #[test]
    fn cpu_q8_counts_uniform_packs_padded_dot_lanes_and_live_prefix() {
        use seismic_operand::{recipe::PackedDotSignMode::*, PackedDotSpec, PhysicalService};
        for (arch, width, sign, calls) in [
            (CpuArchKind::X86_64, 16, MixedSignedness, 2),
            (CpuArchKind::Aarch64, 4, SignedSigned, 1),
        ] {
            let cpu = make_test_spec(
                8,
                2.,
                100.,
                65536,
                128,
                4096,
                1,
                1,
                SubgroupContract::NoSubgroup,
                vec![],
                DialectVersionFloor::CpuIsa {
                    arch,
                    simd_lanes: width,
                },
                80.,
                false,
            );
            assert!(cpu.cpu_q8_dot().is_none());
            let (id, mut caps, limits, dialect, hierarchy) = cpu.into_parts();
            caps.packed_dots.push(PackedDotSpec {
                hardware_accelerated: true,
                packed_4x8_input: true,
                lanes_per_acc: 4,
                input_bits: 8,
                intermediate_bits: 32,
                acc_bits: 32,
                saturates_intermediate: false,
                saturates_acc: false,
                sign_modes: vec![sign],
            });
            let spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
            let format = OperandFormat::from_registry_name("q8g32s@rows16").unwrap();
            // 3 × (width + 1), two rows per tile, two column tiles.
            // All eight row packets execute even though writes are masked.
            let (issued, flops) = InstructionDemand::cpu_packed_projection(
                &spec,
                &format,
                3,
                u64::from(width) + 1,
                35,
                2,
                width,
                true,
            );
            let q = issued.arithmetic.q8;
            assert_eq!(
                (q.full, q.valid, q.tail),
                (EventDemand::Exact(8), 3, EventDemand::Exact(8))
            );
            let ops = 8 * u64::from(width) * 16 * 8 * calls;
            assert_eq!(q.dot_ops, EventDemand::Exact(ops));
            assert_eq!(flops, 8. * f64::from(width) * 7.);
            let observed = spec
                .calibrate_fixture(|service| {
                    Ok(match service {
                        PhysicalService::CpuQ8(32) => 2.,
                        PhysicalService::CpuQ8(3) => 4.,
                        PhysicalService::PackedIntDot(0, s) if s == sign => 8.,
                        _ => 1.,
                    })
                })
                .unwrap();
            assert!(observed.get(PhysicalService::CpuQ8(0)).is_err());
            assert!(observed.get(PhysicalService::CpuQ8(33)).is_err());
            assert!(spec
                .calibrate_fixture(|s| if s == PhysicalService::CpuQ8(3) {
                    Err("missing prefix".into())
                } else {
                    Ok(1.)
                })
                .is_err());
            let demand = ResourceServiceDemand {
                arithmetic: issued.arithmetic,
                ..Default::default()
            };
            let (_, load) = project_resource_services(&demand, &observed).unwrap();
            // Four tiles, two F16 scale vectors per tile, two I32
            // conversions per row packet. Both use one event/ns here.
            let expected = (8. + 16. + 8. / 2. + 8. / 4. + ops as f64 / 8.) / 1000.;
            assert!((load.scalar_us - expected).abs() < 1e-12);
            assert!(load.missing.is_empty());
            let (direct, ops) = InstructionDemand::cpu_packed_projection(
                &spec, &format, 3, u64::from(width) + 1, 35, 2, width, false,
            );
            assert_eq!(ops, (8. * 2. + 4.) * f64::from(width) * 35.);
            let outputs = 3 * (u64::from(width) + 1);
            let (serial, serial_ops) =
                InstructionDemand::cpu_packed_serial_projection(&format, 3, u64::from(width) + 1, 35, width);
            assert_eq!(serial.arithmetic.packet_axis_slot(), Some(1));
            assert_eq!(serial_ops, outputs as f64 * 35. * 3.);
            assert_eq!(
                serial.arithmetic.iter().collect::<Vec<_>>(),
                [
                    (CpuScalarOp::F16ToF32, width, EventDemand::Exact(3 * 35)),
                    (CpuScalarOp::F16ToF32, 1, EventDemand::Exact(3 * 35)),
                ],
            );
            assert_eq!(
                direct.arithmetic.iter().collect::<Vec<_>>(),
                [(CpuScalarOp::F16ToF32, width, EventDemand::Exact(4 * 18))],
            );
        }
    }

    #[test]
    fn apple9_gpu_scalar_and_subgroup_measurements_replace_discovery_gaps() {
        use seismic_operand::{
            CpuScalarOp::*, GpuScalarOp, GpuUniversalScalarOp as G, PhysicalService as S, SampledRate,
        };
        let spec = make_test_spec(
            8, 2., 100., 32 * 1024, 128, 65536, 16, 32,
            SubgroupContract::GuaranteedFixed(32), vec![],
            DialectVersionFloor::MetalMsl { gpu_family: 9, msl_major: 3, msl_minor: 2 },
            80., false,
        );
        let profile = spec.calibrate_sampled_fixture(|key| Ok(match key {
            S::Launch => SampledRate::single(1000.)?,
            S::SubgroupBarrier => SampledRate::single(125.)?,
            S::GpuScalar(GpuScalarOp::Universal(G::DivF32)) | S::VectorF32 => SampledRate::single(1.)?.inclusive(),
            S::GpuScalar(GpuScalarOp::Universal(G::RsqrtF32)) => SampledRate::single(2.)?,
            S::GpuScalar(GpuScalarOp::Universal(G::Exp2F32)) => SampledRate::single(4.)?,
            _ => SampledRate::single(1.)?,
        })).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let mut demand = ResourceServiceDemand { launch_count: 1, waves: 2., ..Default::default() };
        let project = |d: &ResourceServiceDemand| price_services(
            d, &profile, &graph, ResponsePoint::Nominal,
            LaunchUtilization::unconditioned(&profile), ReadPattern::SinglePass,
        ).unwrap();
        demand.subgroup_barriers = EventDemand::Exact(8);
        let calibrated = project(&demand);
        assert!(calibrated.1.missing.is_empty());
        assert_eq!(calibrated.0.barrier_us, 2.);
        for gap in [EventDemand::Conditional(8), EventDemand::IfDeviceLocal(8),
                    EventDemand::Conditional(0), EventDemand::Unresolved] {
            demand.subgroup_barriers = gap;
            let projected = project(&demand);
            assert_eq!(projected.1.missing, MissingServiceRates::SUBGROUP_BARRIER_COUNT);
            assert_eq!(projected.0.barrier_us, if gap.count() == Some(8) { 2. } else { 0. });
        }
        demand.subgroup_barriers = EventDemand::Inapplicable;
        for op in [DivF32, RsqrtF32, Exp2F32] {
            demand.arithmetic.set(op, EventDemand::Exact(4000));
        }
        let measured = project(&demand);
        assert!(measured.1.missing.is_empty());
        // Inclusive division overlaps launch + 2 us rsqrt + 1 us exp2.
        assert_eq!(measured.0.total_us, 4.);
        demand.compute = ComputeDemand::vector_fp32(5000.);
        let with_vector = project(&demand);
        assert_eq!(with_vector.0.total_us, 5.);
        assert!(profile.get_samples(S::CpuScalar(DivF32, 1)).is_err());
    }

    #[test]
    fn strict_cpu_services_apply_worker_balance_once_and_expose_overlap() {
        use seismic_operand::{CpuScalarOp::*, PhysicalService::CpuScalar};
        let spec = make_test_spec(
            8, 2.0, 100.0, 64 * 1024, 128, 4096, 1, 1,
            SubgroupContract::NoSubgroup, vec![],
            DialectVersionFloor::CpuIsa { arch: CpuArchKind::X86_64, simd_lanes: 8 },
            80.0, false,
        );
        let profile = DevicePhysics::test_fixture(&spec, |key| Ok(match key {
            CpuScalar(StrictDivF32, 1) => 2., CpuScalar(StrictSqrtF32, 1) => 4., _ => 1.,
        })).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let mut arithmetic = ArithmeticDemand::default();
        arithmetic.set(StrictDivF32, EventDemand::Exact(4000));
        arithmetic.set(StrictSqrtF32, EventDemand::Exact(4000));
        let mut demand = ResourceServiceDemand {
            compute: ComputeDemand::vector_fp32(1000.),
            arithmetic,
            ..Default::default()
        };
        let project = |demand: &ResourceServiceDemand, point| price_services(
            demand, &profile, &graph, point,
            LaunchUtilization {
                execution: ExecutionUtilization::Cpu { physical_ctas: None },
                stream: 1., local: 0.5, resident: 0.5, vector_lane_efficiency: 1.,
            },
            ReadPattern::SinglePass,
        ).unwrap();
        let (cost, load, _) = project(&demand, ResponsePoint::Nominal);
        assert!(load.missing.is_empty() && load.varies);
        assert_eq!(load.scalar_us, 3.);
        assert_eq!(cost.total_us, 7.);
        assert_eq!(project(&demand, ResponsePoint::Fast).0.total_us, 4.);
        // Two eight-lane packets and one one-lane tail per row. The
        // probe counts packets, and each active mask has its own rate.
        let mut work = ArithmeticDemand::default();
        work.set(StrictDivF32, EventDemand::Exact(1));
        let tiled = ResourceServiceDemand {
            arithmetic: work.packetize(8, 17, 4000, 0),
            ..Default::default()
        };
        let (cost, load, _) = project(&tiled, ResponsePoint::Nominal);
        assert_eq!(load.scalar_us, 10.);
        assert_eq!(cost.total_us, 20.);
        demand.arithmetic.set(StrictDivF32, EventDemand::Conditional(1));
        assert!(project(&demand, ResponsePoint::Nominal).1.missing.contains(MissingServiceRates::SCALAR));
    }

    #[test]
    fn delegated_packets_preserve_width_without_claiming_independent_roots() {
        use seismic_operand::CpuScalarOp::RhtSign;
        let mut sign = ArithmeticDemand::default();
        sign.set(RhtSign, EventDemand::Exact(1));
        let nested = sign.delegated(16, 256);
        assert_eq!(nested.iter().collect::<Vec<_>>(), [(RhtSign, 16, EventDemand::Exact(16))]);
        assert!(nested.fits(16, 16));
        assert!(!nested.fits(8, 16));
        assert_eq!(nested.at_launch_width(8).iter().collect::<Vec<_>>(), [(RhtSign, 8, EventDemand::Exact(32))]);
        assert_eq!(nested.packet_axis_slot(), None);
        let scalar = sign.delegated(1, 256);
        assert_eq!(nested.combine(scalar), scalar.combine(nested));
        assert_eq!(nested.combine(scalar).at_launch_width(8).iter().collect::<Vec<_>>(),
            [(RhtSign, 8, EventDemand::Exact(64))]);
        assert!(nested.combine(sign.delegated(1, 255)).iter()
            .any(|(_, _, n)| n == EventDemand::Unresolved));
        let independent = sign.packetize(16, 256, 1, 0);
        assert!(!independent.at_launch_width(8).fits(8, 16));
        assert_eq!(independent.packet_axis_slot(), Some(0));
        assert!(nested.combine(independent).iter().any(|(_, _, n)| n == EventDemand::Unresolved));
        assert_eq!(
            sign.delegated(16, 17).iter().collect::<Vec<_>>(),
            [(RhtSign, 16, EventDemand::Exact(1)), (RhtSign, 1, EventDemand::Exact(1))]
        );
    }

    #[test]
    fn cpu_assignments_cover_the_grid_at_the_priced_peak_load() {
        let spec = make_test_spec(
            8, 2.0, 100.0, 64 * 1024, 128, 4096, 1, 1,
            SubgroupContract::NoSubgroup, vec![],
            DialectVersionFloor::CpuIsa { arch: CpuArchKind::X86_64, simd_lanes: 8 },
            80.0, false,
        );
        for owners in [vec![], vec![1, 1, 4, 6], (0..8).collect()] {
            let target = spec.clone().with_cpu_sibling_owners(owners.clone()).unwrap();
            for size in [0, 1, 7, 8, 9, 15, 16, 32, 72, 73] {
                let plan = CpuWorkPlan::bind(&target, size);
                let mut seen = vec![0; size as usize];
                let mut by_core = [0u64; 8];
                for ordinal in 0..plan.participants() {
                    let core = if ordinal < 8 { ordinal } else { owners[ordinal - 8] as usize };
                    for cta in plan.range(ordinal) {
                        seen[cta as usize] += 1;
                        by_core[core] += 1;
                    }
                }
                assert!(seen.into_iter().all(|visits| visits == 1));
                assert_eq!(by_core.into_iter().max(), Some(plan.busiest_core()));
                if size == 72 {
                    assert_eq!(by_core, [9; 8]);
                }
                if size == 32 && owners.len() == 8 {
                    assert_eq!(plan.participants(), 16);
                    assert!((0..16).all(|slot| plan.range(slot).count() == 2));
                }
            }
        }
        assert!(spec.clone().with_cpu_sibling_owners(vec![8]).is_err());
        assert!(spec.with_cpu_sibling_owners(vec![5, 2]).is_err());
    }

    #[test]
    fn cpu_worker_count_is_independent_of_vector_packet_width() {
        for (arch, workers, simd_lanes) in [
            (CpuArchKind::Aarch64, 10, 4),
            (CpuArchKind::X86_64, 1, 16),
            (CpuArchKind::X86_64, 3, 1),
        ] {
            let spec = make_test_spec(
                workers, 2.0, 100.0, 64 * 1024, 128, 4096, 1, 1,
                SubgroupContract::NoSubgroup, vec![],
                DialectVersionFloor::CpuIsa { arch, simd_lanes },
                80.0, false,
            );
            let (id, caps, mut limits, dialect, hierarchy) = spec.into_parts();
            let block_limit = 64;
            limits.max_threads_per_cta = block_limit;
            limits.max_local_size = [block_limit, 1, 1];
            let spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
            let physics = make_test_physics(&spec, 2.0, 100.0);
            assert_eq!(spec.cpu_simd_lanes(), Some(simd_lanes));

            // A scalar launch and the last partial packet need no cooperative
            // width. With scratch available the GPU occupancy path would
            // otherwise charge a warp for each of these independent workers.
            assert_eq!(crate::physics::device_num_sms(&spec), workers);
            for threads in [1, simd_lanes, workers, simd_lanes + 1, block_limit, block_limit + 1] {
                let elements = 103u64;
                let mut launch = PhysicalCandidateSpec {
                    id: "map_thread_strided_scalar".into(),
                    block_threads: threads,
                    subgroup_width: spec.capabilities().subgroup.fixed_width_or_scalar(),
                    estimated_grid: [elements.div_ceil(u64::from(threads)), 1, 1],
                    smem_bytes: 0,
                    regs_per_thread: 16,
                    union_tax_extra_regs: 0,
                    compute: ComputeDemand::vector_fp32(elements as f64),
                    link_us: 0.0,
                    global_bytes: 8 * elements,
                    l2_bytes: 0,
                    repeated_read_bytes: 0,
                    instruction_demand: Default::default(),
                    workgroup_traffic: None,
                    dynamic_barriers_per_cta: EventDemand::Exact(0),
                    launch_count: 1,
                };
                assert_eq!(launch.required_subgroup_size(), None);
                let request = seismic_operand::LaunchResourceRequest {
                    local_size: [threads, 1, 1],
                    ..Default::default()
                };
                assert_eq!(spec.check_launch(&request).is_ok(), threads <= block_limit);
                let budget = ResourceBudget {
                    min_ctas_per_sm: 1,
                    regs_per_thread: launch.regs_per_thread,
                    smem_bytes: launch.smem_bytes,
                    required_subgroup_size: launch.required_subgroup_size(),
                };
                assert_eq!(budget.max_feasible_ctas_per_sm(threads, &spec), u32::from(threads <= block_limit));
                let priced = evaluate_physical_candidates(std::slice::from_ref(&launch), &physics);
                assert_eq!(priced.is_ok(), threads <= block_limit, "{priced:?}");
                if threads == simd_lanes {
                    // Keep the total work constant. Reducing the number of
                    // occupied workers costs both stream and issue time;
                    // masking lanes only costs vector issue slots.
                    let price = |blocks, threads| {
                        let mut candidate = launch.clone();
                        candidate.estimated_grid = [blocks, 1, 1];
                        candidate.block_threads = threads;
                        evaluate_physical_candidates(&[candidate], &physics).unwrap().cost
                    };
                    let full = price(u64::from(workers), simd_lanes);
                    let single = price(1, simd_lanes);
                    let masked = price(u64::from(workers), 1);
                    let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b;
                    assert!(close(single.compute_us, full.compute_us * f64::from(workers)));
                    assert!(close(single.memory_us, full.memory_us * f64::from(workers)));
                    assert!(close(masked.compute_us, full.compute_us * f64::from(simd_lanes)));
                    assert_eq!(masked.memory_us, full.memory_us);
                }
                if simd_lanes > 1 {
                    launch.subgroup_width = simd_lanes;
                    assert!(evaluate_physical_candidates(&[launch], &physics).is_err());
                    assert!(spec.check_launch(&seismic_operand::LaunchResourceRequest {
                        pinned_subgroup_size: Some(simd_lanes),
                        ..request
                    }).is_err());
                }
            }
        }
    }
}

#[cfg(test)]
mod wy_smem_tests {
    use super::*;
    use crate::{ExecutionMapping, ScheduledNode};
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_loop_ir::{PureExpr, StmtId, WorkDomainId};

    fn test_target(max_smem_bytes_per_cta: u32) -> DeviceSpec {
        super::tests::make_test_spec(
            64,
            16.0,
            500.0,
            max_smem_bytes_per_cta,
            255,
            65536,
            16,
            64,
            SubgroupContract::GuaranteedFixed(32),
            vec![],
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 7,
                ptx_minor: 8,
            },
            300.0,
            false,
        )
    }

    fn test_target_with(
        vec_fp32_tflops: f64,
        stream_bw_gb_s: f64,
        max_smem_bytes_per_cta: u32,
        max_regs_per_thread: u32,
        max_regs_per_sm: u32,
        max_ctas_per_sm: u32,
        subgroup: SubgroupContract,
        matrix_atoms: Vec<MatrixAtomSpec>,
        dialect: DialectVersionFloor,
    ) -> DeviceSpec {
        super::tests::make_test_spec(
            64,
            vec_fp32_tflops,
            stream_bw_gb_s,
            max_smem_bytes_per_cta,
            max_regs_per_thread,
            max_regs_per_sm,
            max_ctas_per_sm,
            64,
            subgroup,
            matrix_atoms,
            dialect,
            300.0,
            false,
        )
    }

    fn wy_graph(chunk_size: u32, factorization: LinearRecurrenceFactorization) -> ScheduledGraph {
        ScheduledGraph {
            nodes: vec![ScheduledNode {
                work_domains: vec![WorkDomainId(1)],
                kind: ScheduledNodeKind::ChunkedWy {
                    recurrence: StmtId(1),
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
        use crate::{ExecutionMapping, PartialMergeSpec, ScheduledNode};

        let merge = PartialMergeSpec {
            partitions: SymExpr::Const(1),
            partial_state_vals: vec![seismic_loop_ir::ValId(0)],
            empty_identity: vec![seismic_loop_ir::PureExpr::Const(
                seismic_lang::reference_math::ReferenceScalar::F32(0.0f32.to_bits()),
            )],
            combine_block: seismic_loop_ir::Block {
                scope: seismic_loop_ir::ControlScopeId(0),
                domain: WorkDomainId(1),
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: vec![],
            },
            partial_residency: ValueResidency::Register,
        };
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
                    contract_map: None,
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


    #[test]
    fn subgroup_contraction_requires_guaranteed_or_requestable_width() {
        let vulkan = |subgroup| test_target_with(
            32.0,
            500.0,
            65536,
            256,
            65536,
            16,
            subgroup,
            vec![],
            DialectVersionFloor::VulkanSpirv {
                api_major: 1,
                api_minor: 3,
                spirv_major: 1,
                spirv_minor: 6,
            },
        );
        let launch = |device: &DeviceSpec, threads| device.check_launch(
            &seismic_operand::LaunchResourceRequest {
                local_size: [threads, 1, 1],
                pinned_subgroup_size: Some(32),
                require_full_subgroups: true,
                ..Default::default()
            },
        );
        let variable = vulkan(SubgroupContract::VariableDomain { min: 32, max: 64 });
        assert!(launch(&variable, 32).is_err());
        let requestable = vulkan(SubgroupContract::RequestableSet {
            sizes: vec![32, 64],
            require_full_subgroups: true,
        });
        assert!(launch(&requestable, 256).is_ok());
        assert!(launch(&requestable, 32).is_ok());
        assert!(launch(&requestable, 16).is_err());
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
    fn emitted_barrier_sites_never_supply_dynamic_trip_counts() {
        use EventDemand::*;
        let sites = BarrierSites { workgroup: 2, subgroup: 0, async_wait: 0 };
        assert_eq!(sites.workgroup_demand(Exact(65)), Exact(65));
        assert_eq!(sites.workgroup_demand(Conditional(13)), Conditional(13));
        assert_eq!(sites.workgroup_demand(Exact(0)), Unresolved);
        assert_eq!(sites.workgroup_demand(Unresolved), Unresolved);
        assert_eq!(sites.subgroup_demand(Conditional(17)), Inapplicable);
        assert_eq!(BarrierSites { async_wait: 1, ..sites }.workgroup_demand(Exact(4)), Unresolved);
    }

    #[test]
    fn candidate_selection_separates_raw_255_thread_cap_from_aligned_256_occupancy_billing() {
        let cuda_spec = super::tests::make_test_spec(
            64,
            35.6,
            936.0,
            100 * 1024,
            255,
            65_536,
            16,
            48,
            SubgroupContract::GuaranteedFixed(32),
            Vec::new(),
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            300.0,
            false,
        );
        let cuda_physics = super::tests::make_test_physics(&cuda_spec, 35.6, 936.0);
        let resources = crate::physics::ResourceGraph::from_physics(&cuda_physics);

        let make_cand = |id: &str, block_threads: u32, regs_per_thread: u32, smem_bytes: u32| {
            PhysicalCandidateSpec {
                id: id.to_string(),
                block_threads,
                subgroup_width: 32,
                estimated_grid: [64, 1, 1],
                smem_bytes,
                regs_per_thread,
                union_tax_extra_regs: 0,
                compute: ComputeDemand::vector_fp32(1e9),
                link_us: 0.0,
                global_bytes: 1_048_576,
                l2_bytes: 0,
                repeated_read_bytes: 0,
                instruction_demand: Default::default(),
                workgroup_traffic: None,
                dynamic_barriers_per_cta: EventDemand::Exact(0),
                launch_count: 1,
            }
        };

        let candidates = vec![
            // Raw 255 <= 255 (legal); aligned 256 * 256 threads = 65_536 <= 65_536 (1 CTA/SM).
            make_cand("raw255_256t", 256, 255, 32 * 1024),
            // Raw 255 <= 255 (legal); aligned 256 * 512 threads = 131_072 > 65_536 (ZeroOccupancy, NOT RegsExceedThreadLimit).
            make_cand("raw255_512t", 512, 255, 0),
            // Raw 256 > 255 (exceeds per-thread addressable cap).
            make_cand("raw256_128t", 128, 256, 0),
        ];

        let (id, caps, mut limits, dialect, hierarchy) = cuda_spec.clone().into_parts();
        limits.residency = seismic_operand::ResidencyLimits::CompilerManaged;
        let opaque = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let opaque_physics = super::tests::make_test_physics(&opaque, 35.6, 936.0);
        assert_eq!(
            evaluate_physical_candidates(&candidates[2..], &opaque_physics).unwrap().cost.capacity,
            ResidentCapacity::CompilerManaged
        );
        assert_eq!(
            crate::physics::device_max_regs_per_sm(&opaque, &resources),
            crate::physics::RegisterResidency::DriverOpaque
        );
        let oversized = make_cand("oversized", 128, 256, u32::MAX);
        assert!(evaluate_physical_candidates(&[oversized], &opaque_physics).is_err());

        let sel = evaluate_physical_candidates(&candidates, &cuda_physics)
            .expect("raw 255 / granularity 8 candidate must be admitted");
        assert_eq!(sel.winner.id, "raw255_256t");
        assert_eq!(sel.cost.effective_regs_per_thread, 256);
        assert_eq!(sel.cost.capacity.ctas_per_sm().unwrap(), 1);

        let rej_512 = sel
            .rejected
            .iter()
            .find(|r| r.id == "raw255_512t")
            .expect("raw255_512t must be rejected");
        assert!(
            matches!(rej_512.reason, CandidateRejectReason::ZeroOccupancy { .. }),
            "raw 255 / 512t must fail SM occupancy (256*512 > 65536), not thread cap, got {:?}",
            rej_512.reason
        );

        let rej_256 = sel
            .rejected
            .iter()
            .find(|r| r.id == "raw256_128t")
            .expect("raw256_128t must be rejected");
        assert_eq!(
            rej_256.reason,
            CandidateRejectReason::RegsExceedThreadLimit {
                effective_regs: 256,
                limit: 255,
            }
        );

        // CUDA proposals can be admitted after allocation. Keep pressure
        // intact but do not certify the conditional occupancy or use it
        // to dominate another frontier point.
        let mut node = DagLaunchNode {
            id: "projected".to_owned(), launch: candidates[1].clone(), residency: None,
        };
        assert!(validate_physical_candidate_legality(&node.launch, &cuda_spec, 1).is_ok());
        let provisional = node.evaluate(&cuda_physics, &resources, 2).unwrap().cost;
        assert!(matches!(provisional.capacity,
            ResidentCapacity::AwaitingDriver { max_ctas_per_sm } if max_ctas_per_sm >= 2));
        assert_eq!(provisional.capacity.ctas_per_sm(), None);
        assert_eq!(provisional.capacity.active_warps_per_sm(), None);
        assert_eq!(provisional.effective_regs_per_thread, 256);
        assert!(provisional.service_load.missing.contains(MissingServiceRates::REGISTER_RESIDENCY));
        assert!(provisional.expression.is_none());
        assert!(node.evaluate(&cuda_physics, &resources, 4).is_err(), "warp slots remain hard");
        node.launch = candidates[2].clone();
        let over = node.evaluate(&cuda_physics, &resources, 1).unwrap().cost;
        assert!(over.service_load.missing.contains(MissingServiceRates::REGISTER_RESIDENCY));
        node.residency = Some(FormedKernelResources {
            emission: crate::planner::BarrierEmission::Generated(BarrierSites::default()),
            block_threads: node.launch.block_threads,
            registers_per_thread: 256,
            static_shared_bytes: 1024,
            dynamic_shared_bytes: 2048,
            max_blocks_per_sm: std::num::NonZeroU32::new(2).unwrap(),
            local_bytes_per_thread: 0,
        });
        assert!(node.evaluate(&cuda_physics, &resources, 1).is_err(), "physical register cap");
        // The projected register count remains 256. The exact function
        // wins over both that estimate and the allocator rounding model.
        node.residency.as_mut().unwrap().registers_per_thread = 71;
        let selected_loaded = node.evaluate(&cuda_physics, &resources, 2).unwrap();
        assert_eq!(selected_loaded.winner.smem_bytes, 3072);
        assert_eq!(selected_loaded.winner.regs_per_thread, 71);
        let loaded = selected_loaded.cost;
        assert_eq!(loaded.capacity.ctas_per_sm().unwrap(), 2);
        assert_eq!(loaded.effective_regs_per_thread, 71);
        assert!(loaded.service_load.missing.contains(MissingServiceRates::WORKGROUP_TRAFFIC),
            "a projected zero allocation cannot prove zero traffic after loading 3072 bytes");
        assert!(!loaded.service_load.missing.contains(MissingServiceRates::REGISTER_RESIDENCY));
        assert!(node.evaluate(&cuda_physics, &resources, 3).is_err(), "driver residency below floor");
        let formed = node.residency.as_mut().unwrap();
        formed.registers_per_thread = 0;
        formed.emission = BarrierEmission::Generated(BarrierSites { workgroup: 1, ..Default::default() });
        node.launch.dynamic_barriers_per_cta = EventDemand::Unresolved;
        let unresolved = node.evaluate(&cuda_physics, &resources, 1).unwrap();
        assert_eq!(unresolved.cost.effective_regs_per_thread, 0);
        assert!(unresolved.cost.service_load.missing.contains(MissingServiceRates::BARRIER_COUNT));
        node.residency.as_mut().unwrap().max_blocks_per_sm = std::num::NonZeroU32::new(13).unwrap();
        assert!(node.evaluate(&cuda_physics, &resources, 1).is_err(), "52 active warps exceed 48 slots");

        // A cache/SMEM-only SharedCapacityPool (`register_union_tax == false`)
        // must NOT apply simultaneous RF+SMEM union billing (`256*256*4 + 32KiB > 128KiB`).
        let mut cache_pool_resources = resources.clone();
        cache_pool_resources.shared_pools.push(crate::physics::SharedCapacityPool {
            pool_id: 9,
            total_bytes: 128 * 1024,
            min_cache_reserve_bytes: 16 * 1024,
            register_union_tax: false,
        });
        match &mut cache_pool_resources.hierarchy {
            crate::physics::MemoryHierarchy::Discrete { workgroup: Some(wg), .. }
            | crate::physics::MemoryHierarchy::Unified { workgroup: Some(wg), .. } => {
                wg.backing = crate::physics::MemoryBacking::SharedCapacity { shared_pool_id: 9 };
            }
            _ => panic!("expected workgroup level"),
        }
        cache_pool_resources.validate().unwrap();
        let sel_cache_pool = evaluate_physical_candidates_with_resources(
            &candidates[..1],
            &cuda_physics,
            &cache_pool_resources,
        )
        .expect("cache/SMEM-only pool must not bill registers against SMEM pool");
        assert_eq!(sel_cache_pool.winner.id, "raw255_256t");
        assert_eq!(sel_cache_pool.cost.capacity.ctas_per_sm().unwrap(), 1);
    }

    #[test]
    fn pricing_equal_span_prefers_less_service_before_static_footprint() {
        let physics = super::tests::test_physics(64.0, 1000.0);
        let efficient = PhysicalCandidateSpec {
            id: "z".into(),
            block_threads: 256,
            subgroup_width: 32,
            estimated_grid: [64, 1, 1],
            smem_bytes: 4096,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(6.4e9),
            link_us: 0.0,
            global_bytes: 10_000_000,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: Some(crate::planner::WorkgroupTraffic::StagedPerCta(0)),
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let repeated_reads = PhysicalCandidateSpec {
            id: "a".into(),
            global_bytes: 20_000_000,
            smem_bytes: 0,
            ..efficient.clone()
        };
        for pair in [
            [repeated_reads.clone(), efficient.clone()],
            [efficient.clone(), repeated_reads],
        ] {
            let selection = evaluate_physical_candidates(&pair, &physics).unwrap();
            let other = &pair[1 - selection.winner_index];
            let loser = evaluate_physical_candidates(std::slice::from_ref(other), &physics).unwrap();
            assert_eq!(selection.winner, efficient);
            assert_eq!(
                selection.cost.predicted_critical_path_us,
                loser.cost.predicted_critical_path_us
            );
            assert_eq!(loser.cost.total_service_us - selection.cost.total_service_us, 10.0);
        }
    }

    fn one_cta_per_sm() -> (DevicePhysics, PhysicalCandidateSpec) {
        let spec = super::tests::make_test_spec(
            128,
            64.0,
            1000.0,
            100 * 1024,
            255,
            65_536,
            16,
            64,
            SubgroupContract::GuaranteedFixed(32),
            Vec::new(),
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            300.0,
            false,
        );
        let physics = super::tests::make_test_physics(&spec, 64.0, 1000.0);
        let launch = PhysicalCandidateSpec {
            id: "one_cta_per_sm".into(),
            block_threads: 256,
            subgroup_width: 32,
            estimated_grid: [128, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(6.4e9),
            link_us: 0.0,
            global_bytes: 0,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        (physics, launch)
    }

    #[test]
    fn gpu_issue_distinguishes_dispatch_width_and_dependencies() {
        use seismic_operand::{PhysicalService::*, SampledRate};
        let (base_physics, mut serial) = one_cta_per_sm();
        let spec = base_physics.spec().as_ref();
        serial.block_threads = 128;
        serial.compute = ComputeDemand::vector_fp32(2. * 16384. * 4096.);
        serial.instruction_demand.gpu_fma = GpuFma::serial(16384, 4096, 32).unwrap();
        let mut parallel = serial.clone();
        parallel.estimated_grid = [1024, 1, 1];
        parallel.instruction_demand.gpu_fma = GpuFma::subgroup(16384, 4096, 32, 1).unwrap();
        assert_eq!(serial.instruction_demand.gpu_fma.warp_tiled(), parallel.instruction_demand.gpu_fma);
        for inclusive in [false, true] {
            let profile = spec.calibrate_sampled_fixture(|service| {
                let rate = SampledRate::single(match service {
                    Launch => 1000.,
                    GpuGroup => 1.,
                    GpuFmaStep => 0.5,
                    GpuFmaWave => 1024.,
                    _ => 1e6,
                })?;
                Ok(if inclusive && matches!(service, GpuGroup | GpuFmaStep | GpuFmaWave) {
                    rate.inclusive()
                } else { rate })
            }).unwrap();
            let price = |launch: &PhysicalCandidateSpec| {
                evaluate_physical_candidates(std::slice::from_ref(launch), &profile).unwrap().cost
            };
            let elapsed = |work: f64| if inclusive { work.max(1.) } else { work + 1. };
            let a = price(&serial);
            let b = price(&parallel);
            assert_eq!(a.service_load.fma_wave_us, 2.048);
            assert_eq!(a.service_load.fma_wave_us, b.service_load.fma_wave_us);
            assert_eq!(a.predicted_critical_path_us, elapsed(8.192));
            assert_eq!(b.predicted_critical_path_us, elapsed(2.048));
            // A non-compute grid with the same useful bytes still issues
            // every redundant CTA. Issue overlaps transfer and arithmetic.
            let mut movement = parallel.clone();
            movement.compute.clear();
            movement.instruction_demand = Default::default();
            movement.global_bytes = 1_000_000;
            movement.estimated_grid = [1, 2560, 512];
            let full = price(&movement);
            movement.estimated_grid = [20, 1, 512];
            let packed = price(&movement);
            assert_eq!(full.service_load.group_issue_us, 128. * packed.service_load.group_issue_us);
            assert_eq!(packed.predicted_critical_path_us, elapsed(10.24));
            assert_eq!(full.predicted_critical_path_us, elapsed(1310.72));
        }
    }

    fn price_with_dram(
        base: &DevicePhysics, launch: &PhysicalCandidateSpec, gb_s: f64,
    ) -> DagCriticalPathCost {
        let physics = super::tests::make_test_physics(base.spec(), 64.0, gb_s);
        let plan = DagPlanCandidate {
            id: launch.id.clone(),
            nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch: launch.clone() }],
            edges: vec![],
            exchanges: vec![],
        };
        evaluate_dag_plan_critical_path(&plan, &physics).unwrap()
    }

    fn streaming_choice<'a>(
        plans: impl IntoIterator<Item = (&'a DagCriticalPathCost, Option<f64>)>,
    ) -> Option<usize> {
        let mut best = Incumbent::new();
        for (i, (cost, upper)) in plans.into_iter().enumerate() {
            best.consider(
                (i, cost, upper),
                |p| p.1,
                |a, b| a.1.compare_time(b.1),
                |p| p.2,
            );
        }
        best.finish().map(|(i, _, _)| i)
    }

    #[test]
    fn cache_backed_workgroup_contends_without_fabricating_global_traffic() {
        use crate::physics::MemoryBacking;
        let (base_physics, mut launch) = one_cta_per_sm();
        let profile = DevicePhysics::test_fixture(base_physics.spec(), |_| Ok(1.)).unwrap();
        launch.compute.clear();
        launch.global_bytes = 4000;
        launch.smem_bytes = 256;
        launch.workgroup_traffic = Some(WorkgroupTraffic::Launch { read_bytes: 2000, write_bytes: 1000 });
        let dag = DagPlanCandidate {
            id: launch.id.clone(),
            nodes: vec![DagLaunchNode { residency: None, id: "cache".into(), launch }],
            edges: vec![],
            exchanges: vec![],
        };
        let evaluate = |backing, point| {
            let mut graph = default_resource_graph_for_device(&profile);
            match &mut graph.hierarchy {
                crate::physics::MemoryHierarchy::Discrete { workgroup: Some(wg), .. }
                | crate::physics::MemoryHierarchy::Unified { workgroup: Some(wg), .. } => {
                    wg.backing = backing;
                }
                _ => panic!("expected workgroup level"),
            }
            evaluate_dag_at(&dag, &profile, &graph, 1, point).unwrap()
        };
        for backing in [MemoryBacking::Dedicated, MemoryBacking::CacheBacked] {
            let nominal = evaluate(backing, ResponsePoint::Nominal);
            let slow = evaluate(backing, ResponsePoint::Slow);
            let shared = backing == MemoryBacking::CacheBacked;
            assert_eq!(nominal.service_load.varies, shared);
            for cost in [&nominal, &slow] {
                let load = cost.service_load;
                assert_eq!((load.dram_bytes, load.l2_bytes), (4000, 0));
                assert_eq!((load.smem_us, load.lsu_us), (3., 0.));
            }
            assert_eq!(nominal.node_costs()[0].memory_us, 4.);
            assert_eq!(slow.node_costs()[0].memory_us, if shared { 7. } else { 4. });
        }
    }

    #[test]
    fn wire_visits_use_distinct_window_without_same_dispatch_replay() {
        use seismic_operand::{PrimedGridRead, ReadObservation};
        let (base_physics, _) = one_cta_per_sm();
        let reads = [(128, 2.), (64, 8.)].map(|(bytes, rate)| {
            ReadObservation::paired_grid(PrimedGridRead {
                bytes, grid_ctas: 1, block_threads: 32, subgroup_width: 32,
            }, [rate; 5], 2, [4e-9; 3]).unwrap()
        });
        let profile = base_physics.spec().calibrate_operational(reads.into(), |_| Ok(1.)).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let wire = |distinct_bytes| TransferRequest {
            scope: MaterializationScope::Wire { distinct_bytes },
            bytes: TransferBytes { global: 128, l2: 0 },
        }.price(&graph, &profile, ResponsePoint::Nominal).unwrap();
        let repeated = price_services(
            &ResourceServiceDemand { dram_bytes: 64, ..Default::default() },
            &profile, &graph, ResponsePoint::Nominal, LaunchUtilization::unconditioned(&profile),
            ReadPattern::Repeated { known: 64, possible: 0 },
        ).unwrap();
        assert_eq!(wire(64).1.working_set_bytes, 128);
        assert_eq!(wire(64).0.total_us, 0.016);
        assert_eq!(wire(128).0.total_us, 0.064);
        assert_eq!(repeated.0.total_us, 0.012);
    }

    #[test]
    fn prerequisite_response_changes_span_without_rebilling_traffic() {
        use seismic_operand::{PhysicalService::DramRead, SampledRate};
        let (base_physics, _) = one_cta_per_sm();
        let profile = base_physics.spec().calibrate_sampled_fixture(|key| {
            if key == DramRead { SampledRate::new(1., 2., 4., 3) }
            else { SampledRate::single(1.) }
        }).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let mut edge = DagMaterializationEdge::ordering(0, 1);
        edge.prerequisite.global = 8000;
        let mut work = OrderedWork::default();
        let price = |bytes: TransferRequest| bytes.price(&graph, &profile, ResponsePoint::Nominal);
        assert_eq!(work.charge(&edge, price).unwrap().0, 4.);
        assert_eq!(work.time, 0.);
        assert_eq!(work.load.dram_bytes, 0);
        assert!(work.load.varies);
        edge.traffic.global = 1;
        edge.prerequisite.global = u64::MAX;
        assert!(work.charge(&edge, price).is_err());
    }

    #[test]
    fn possible_history_overlap_changes_footprint_without_changing_issued_bytes() {
        use seismic_operand::{PrimedGridRead, ReadObservation};
        let (base_physics, mut launch) = one_cta_per_sm();
        let reads = [(64, 8.), (32, 1.), (16, 8.)].map(|(bytes, rate)| {
            ReadObservation::new(PrimedGridRead {
                bytes, grid_ctas: 1, block_threads: 32, subgroup_width: 32,
            }, [rate; 5]).unwrap()
        });
        let profile = base_physics.spec().calibrate_operational(reads.into(), |_| Ok(1.)).unwrap();
        launch.compute.clear();
        launch.global_bytes = 64;
        launch.instruction_demand.possible_reuse_bytes = 48;
        launch.repeated_read_bytes = 16;
        let dag = DagPlanCandidate {
            id: launch.id.clone(),
            nodes: vec![DagLaunchNode { residency: None, id: "history".into(), launch }],
            edges: vec![],
            exchanges: vec![],
        };
        let graph = default_resource_graph_for_device(&profile);
        let price = |point| evaluate_dag_at(&dag, &profile, &graph, 1, point).unwrap().service_load;
        // Sensitivity includes either elapsed time throughout the
        // transition between the 16-byte and 32-byte regimes. Its extreme
        // integer sizes are 17 and 31, not the exact measured knots.
        let curve = profile.memory().curve();
        for (point, elapsed) in [
            (ResponsePoint::Fast, curve.cost(31, 80).resolved().unwrap().lo() / 1000.),
            (ResponsePoint::Nominal, 0.01),
            (ResponsePoint::Slow, curve.cost(17, 80).resolved().unwrap().hi() / 1000.),
        ] {
            let load = price(point);
            assert_eq!(load.working_set_bytes, 80);
            assert!(!load.extrapolated_working_set);
            assert_eq!(load.working_set_us, elapsed);
            assert!(load.varies);
        }
    }

    #[test]
    fn inclusive_windows_bill_one_launch_and_propagate_unresolved_barrier_sensitivity() {
        use seismic_operand::{PhysicalService::*, SampledRate};
        let (base_physics, _) = one_cta_per_sm();
        let profile = base_physics.spec().calibrate_sampled_fixture(|service| Ok(match service {
            Launch => SampledRate::single(3000.)?,
            VectorF32 | LoadStore => SampledRate::single(1.)?.inclusive(),
            WorkgroupBarrier => SampledRate::single(1000.)?.inclusive(),
            _ => SampledRate::single(1.)?,
        })).unwrap();
        let demand = ResourceServiceDemand {
            compute: ComputeDemand::vector_fp32(8000.),
            lsu_service_bytes: 7000,
            dram_bytes: 4000,
            launch_count: 1,
            barrier_count: EventDemand::Exact(10),
            ..Default::default()
        };
        let graph = default_resource_graph_for_device(&profile);
        let price = |point| price_services(&demand, &profile, &graph, point,
            LaunchUtilization::unconditioned(&profile), ReadPattern::SinglePass).unwrap();
        let (cost, load, _) = price(ResponsePoint::Nominal);
        assert_eq!(cost.total_us, 10.);
        assert_eq!(cost.serial_service_us, 14.);
        assert_eq!(cost.barrier_us, 0.);
        assert_eq!(cost.inclusive_barrier_us, 10.);
        assert!(load.varies);
        assert_eq!(price(ResponsePoint::Fast).0.total_us, 8.);
        assert_eq!(price(ResponsePoint::Slow).0.total_us, 18.);
        let underfilled = |point| price_services(&demand, &profile, &graph, point,
            LaunchUtilization {
                execution: ExecutionUtilization::Gpu { physical_ctas: 0, gpu_fma: GpuFma::NONE },
                local: 0.25, stream: 1., resident: 0.25, vector_lane_efficiency: 1.,
            },
            ReadPattern::SinglePass).unwrap();
        assert_eq!(underfilled(ResponsePoint::Nominal).0.total_us, 10.);
        assert_eq!(underfilled(ResponsePoint::Slow).0.total_us, 38.);
    }

    #[test]
    fn guarded_work_enclosure_requires_complete_strict_separation() {
        let (base_physics, base) = one_cta_per_sm();
        let profile = DevicePhysics::test_fixture(base_physics.spec(), |_| Ok(1.)).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let compare = |link_us, additional| {
            let mut fold = DecisionFold::new(&profile);
            for (idx, name) in ["guarded", "fixed"].into_iter().enumerate() {
                let mut launch = base.clone();
                launch.compute.clear();
                if idx == 0 {
                    launch.global_bytes = 4096;
                    launch.instruction_demand.unresolved = MissingServiceRates::GUARDED_WORK;
                    launch.instruction_demand.unresolved |= additional;
                } else {
                    launch.link_us = link_us;
                }
                let residency = Some(FormedKernelResources {
                    emission: BarrierEmission::Generated(BarrierSites::default()),
                    block_threads: launch.block_threads,
                    registers_per_thread: launch.regs_per_thread,
                    static_shared_bytes: 0,
                    dynamic_shared_bytes: 0,
                    max_blocks_per_sm: std::num::NonZeroU32::new(1).unwrap(),
                    local_bytes_per_thread: 0,
                });
                let dag = DagPlanCandidate {
                    id: name.into(),
                    nodes: vec![DagLaunchNode { id: name.into(), residency, launch }],
                    edges: vec![],
                    exchanges: vec![],
                };
                let cost = evaluate_dag_with_floor(&dag, &profile, &graph, 1).unwrap();
                fold.observe(PlanCoordinate::new(1, 0, 0, idx, idx),
                    &dag, &cost, &profile, &graph, 1);
            }
            fold.finish("guarded")
        };
        let clean = MissingServiceRates::default();
        let separated = compare(1000., clean);
        assert!(matches!(separated.outcome(), DecisionOutcome::Bounded {
            lower_us, upper_us, rival_lower_us, ..
        } if lower_us < upper_us && upper_us < rival_lower_us), "{separated:?}");
        assert!(separated.authorize("guarded").is_ok());
        assert!(compare(1., clean).authorize("guarded").is_err());
        assert!(compare(1000., MissingServiceRates::MOVEMENT_ACCESS).authorize("guarded").is_err());
    }

    #[test]
    fn sampled_response_separates_overlaps_and_preserves_equal_demands() {
        use seismic_operand::{PhysicalService, SampledRate};
        let (base_physics, base) = one_cta_per_sm();
        let device = base_physics.spec().calibrate_sampled_fixture(|key| match key {
            PhysicalService::VectorF32 => SampledRate::new(32000., 64000., 128000., 3),
            PhysicalService::Launch => SampledRate::new(1000., 2000., 3000., 3),
            PhysicalService::GpuGroup | PhysicalService::GpuFmaStep | PhysicalService::GpuFmaWave => {
                SampledRate::single(1e6)
            }
            _ => SampledRate::single(1.),
        }).unwrap();
        let graph = default_resource_graph_for_device(&device);
        let evaluate = |rival| {
            let mut fold = DecisionFold::new(&device);
            for (idx, (name, multiple)) in [("one", 1.), ("same", 1.), ("rival", rival)].into_iter().enumerate() {
                let mut launch = base.clone();
                launch.id = name.into();
                if name == "rival" {
                    launch.compute.clear();
                    launch.link_us = multiple * 50.;
                }
                let residency = Some(FormedKernelResources {
                    emission: crate::planner::BarrierEmission::Generated(BarrierSites::default()),
                    block_threads: launch.block_threads,
                    registers_per_thread: launch.regs_per_thread,
                    static_shared_bytes: 0,
                    dynamic_shared_bytes: 0,
                    max_blocks_per_sm: std::num::NonZeroU32::new(1).unwrap(),
                    local_bytes_per_thread: 0,
                });
                let dag = DagPlanCandidate {
                    id: name.into(),
                    nodes: vec![DagLaunchNode { id: name.into(), residency, launch }],
                    edges: vec![],
                    exchanges: vec![],
                };
                let cost = evaluate_dag_with_floor(&dag, &device, &graph, 1).unwrap();
                fold.observe(PlanCoordinate::new(1, 0, 0, idx, idx),
                    &dag, &cost, &device, &graph, 1);
            }
            fold.finish("same")
        };
        let separated = evaluate(8.);
        assert!(separated.authorize("same").is_ok());
        assert!(separated.authorize("one").is_ok());
        assert!(separated.authorize("rival").is_err());
        assert!(matches!(separated.outcome(), DecisionOutcome::Observed {
            fastest_us: 51., slowest_us: 203., rival_fastest_us: 401., ..
        }));
        // Equal nominal costs retain all co-minima. A more expensive
        // rival can still win at other points inside the observed range.
        let tie = evaluate(2.);
        assert!(tie.authorize("rival").is_ok());
        assert!(matches!(tie.outcome(), DecisionOutcome::Observed { minima, .. } if minima.checked_len() == Some(3)));
        let overlap = evaluate(3.);
        assert!(overlap.authorize("one").is_ok());
        assert!(overlap.authorize("rival").is_err());
        assert!(matches!(overlap.outcome(), DecisionOutcome::Observed {
            nominal_us: 102., order_uncertain: true, rival_fastest_us: 151., ..
        }));
    }

    #[test]
    fn symbolic_projection_cannot_authorize_a_price_or_dominate() {
        let (physics, launch) = one_cta_per_sm();
        let mut symbolic = launch.clone();
        symbolic.mark_symbolic();
        let cost = price_with_dram(&physics, &symbolic, 1000.0);
        assert!(cost.predicted_us().is_err());
        assert!(cost.service_load.missing.contains(MissingServiceRates::SYMBOLIC_DOMAIN));
        assert!(!launch.demand_no_greater_than(&symbolic));
        assert!(!symbolic.demand_no_greater_than(&launch));

        let mut map = launch.clone();
        map.instruction_demand.unresolved = MissingServiceRates::MOVEMENT_BODY;
        let cost = price_with_dram(&physics, &map, 1000.0);
        assert!(cost.predicted_us().is_err());
        assert!(cost.service_load.missing.contains(MissingServiceRates::MOVEMENT_BODY));
        assert!(!cost.service_load.missing.contains(MissingServiceRates::SYMBOLIC_DOMAIN));
        assert!(!launch.demand_no_greater_than(&map));
        let mut combined = symbolic.instruction_demand.combine(map.instruction_demand);
        assert!(combined.unresolved.contains(MissingServiceRates::SYMBOLIC_DOMAIN));
        assert!(combined.unresolved.contains(MissingServiceRates::MOVEMENT_BODY));
        combined.possible_reuse_bytes = u64::MAX;
        combined = combined.combine(InstructionDemand { possible_reuse_bytes: 1, ..Default::default() });
        assert!(combined.unresolved.contains(MissingServiceRates::DEMAND_OVERFLOW));
    }

    #[test]
    fn streaming_incumbent_separates_numeric_and_cache_minima() {
        let (physics, launch) = one_cta_per_sm();
        let base = price_with_dram(&physics, &launch, 1000.0);
        let plan = |projected: f64, upper: Option<f64>| {
            let mut cost = base.clone();
            cost.effective_wall_us = projected;
            if upper.is_some() {
                cost.service_load.missing = MissingServiceRates::CACHE_REUSE;
            }
            (cost, upper)
        };
        let a = plan(2.0, Some(10.0));
        let b = plan(3.0, Some(5.0));
        let c = plan(1.0, Some(30.0));
        let tied = plan(4.0, Some(5.0));
        let priced = plan(6.0, None);
        let equal = plan(5.0, None);
        let choose = |plans: &[&(DagCriticalPathCost, Option<f64>)]| {
            streaming_choice(plans.iter().map(|p| (&p.0, p.1)))
        };
        assert_eq!(choose(&[]), None);
        // Without a complete quote the projection wins, even when the
        // envelope held that same plan and was subsequently displaced.
        assert_eq!(choose(&[&a, &b]), Some(0));
        assert_eq!(choose(&[&b, &a]), Some(1));
        assert_eq!(choose(&[&a, &b, &c, &tied]), Some(2));
        // The first strict envelope improvement survives either arrival
        // order. A later complete quote at equality always takes priority.
        assert_eq!(choose(&[&a, &b, &c, &tied, &priced]), Some(1));
        assert_eq!(choose(&[&priced, &tied, &c, &b, &a]), Some(1));
        assert_eq!(choose(&[&b, &priced, &equal, &tied, &equal]), Some(2));
        assert_eq!(choose(&[&equal, &a, &b, &c]), Some(0));
    }

    #[test]
    fn streaming_incumbent_preserves_the_original_quote_and_rejection_order() {
        let (physics, mut launch) = one_cta_per_sm();
        launch.instruction_demand.unresolved = MissingServiceRates::GUARDED_WORK;
        let mut guarded = DagPlanCandidate {
            id: "guarded".into(),
            nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch }],
            edges: vec![],
            exchanges: vec![],
        };
        let original = evaluate_dag_plan_critical_path(&guarded, &physics).unwrap();
        assert_eq!(original.service_load.missing, MissingServiceRates::GUARDED_WORK);
        let mut priced = guarded.clone();
        priced.id = "priced".into();
        priced.nodes[0].launch.instruction_demand.unresolved = MissingServiceRates::default();
        let doubled = priced.nodes[0].launch.total_flops() * 2.0;
        priced.nodes[0].launch.compute = ComputeDemand::vector_fp32(doubled);
        let mut invalid = guarded.clone();
        invalid.id = "empty".into();
        invalid.nodes.clear();
        let first = guarded.clone();
        guarded.id = "tie".into();
        let (index, cost, rejected) = select_best_dag_plan(
            &[first, priced, invalid, guarded], &physics,
        ).unwrap();
        assert_eq!(index, 0);
        assert_eq!(cost, original);
        let labels: Vec<_> = rejected.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(labels, ["empty", "priced", "tie"]);
    }

    #[test]
    fn streaming_incumbent_refines_only_ordered_unpriced_ties() {
        let f16_atom = MatrixAtomSpec::new_dense(
            16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32,
            MatrixAtomScope::Subgroup, Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let spec = super::tests::make_test_spec(
            128, 64.0, 1000.0, 100 * 1024, 255, 65_536, 16, 64,
            SubgroupContract::GuaranteedFixed(32), vec![f16_atom],
            DialectVersionFloor::CudaPtx { sm_arch: 86, ptx_major: 8, ptx_minor: 0 },
            300.0, false,
        );
        let physics = super::tests::make_test_physics(&spec, 64.0, 1000.0);
        let (_, mut launch) = one_cta_per_sm();
        let mut quote = |flops, grid_x, link| {
            launch.compute = ComputeDemand::proposed_matrix(0, flops);
            launch.estimated_grid = [grid_x, 1, 1];
            launch.link_us = link;
            let plan = DagPlanCandidate {
                id: launch.id.clone(),
                nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch: launch.clone() }],
                edges: vec![],
                exchanges: vec![],
            };
            evaluate_dag_plan_critical_path(&plan, &physics).unwrap()
        };
        let a = quote(300e9, 128, 1.0);
        let b = quote(100e9, 64, 1.0);
        let c = quote(200e9, 128, 1.0);
        assert_eq!(a.compare_time(&b), std::cmp::Ordering::Equal);
        assert_eq!(a.compare_time(&c), std::cmp::Ordering::Equal);
        assert!(b.order_for_shared_rates(&a).is_none());
        assert!(b.order_for_shared_rates(&c).is_none());
        let choose = |plans: &[&DagCriticalPathCost]| {
            streaming_choice(plans.iter().map(|&p| (p, None)))
        };
        assert_eq!(choose(&[&a, &b, &c, &c]), Some(2));
        assert_eq!(choose(&[&b, &a, &c]), Some(0));
        let smaller = quote(100e9, 64, 0.0);
        assert_eq!(choose(&[&a, &c, &smaller, &b]), Some(2));
    }

    #[test]
    fn service_order_shared_rate_proves_a_weak_order_without_a_duration() {
        let f16_atom = MatrixAtomSpec::new_dense(
            16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32,
            MatrixAtomScope::Subgroup, Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let spec = super::tests::make_test_spec(
            128, 64.0, 1000.0, 100 * 1024, 255, 65_536, 16, 64,
            SubgroupContract::GuaranteedFixed(32), vec![f16_atom],
            DialectVersionFloor::CudaPtx { sm_arch: 86, ptx_major: 8, ptx_minor: 0 },
            300.0, false,
        );
        let physics = super::tests::make_test_physics(&spec, 64.0, 1000.0);
        let (_, mut a) = one_cta_per_sm();
        a.global_bytes = 100_000_000;
        a.compute = ComputeDemand::proposed_matrix(0, 100e9);
        let mut b = a.clone();
        b.compute = ComputeDemand::proposed_matrix(0, 200e9);
        b.estimated_grid = [64, 1, 1];
        let eval = |launch: &PhysicalCandidateSpec, p: &DevicePhysics| {
            let plan = DagPlanCandidate {
                id: launch.id.clone(),
                nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch: launch.clone() }],
                edges: vec![],
                exchanges: vec![],
            };
            evaluate_dag_plan_critical_path(&plan, p).unwrap()
        };
        let left = eval(&a, &physics);
        let right = eval(&b, &physics);
        let proof = left.order_for_shared_rates(&right).unwrap();
        assert_eq!(proof.order(), ServiceOrder::NoSlower);
        assert_eq!(proof.shared_rate(), MissingServiceRates::MATRIX_IDENTITY);
        assert_eq!(proof.left().known_overlap_us, 100.0);
        assert_eq!(proof.left().quantity, 100e9);
        assert_eq!(proof.right().quantity, 200e9);
        assert!(proof.left().utilization > proof.right().utilization);
        assert_eq!(right.order_for_shared_rates(&left).unwrap().order(), ServiceOrder::NoFaster);
        assert!(left.predicted_us().is_err());
        assert!(right.predicted_us().is_err());

        let mut twin = a.clone();
        twin.id = "different diagnostic label".into();
        let twin = eval(&twin, &physics);
        assert_eq!(left.order_for_shared_rates(&twin).unwrap().order(), ServiceOrder::Equivalent);

        let zero = PhysicalCandidateSpec { compute: ComputeDemand::zero(), ..a.clone() };
        let zero = eval(&zero, &physics);
        assert_eq!(zero.predicted_us(), Ok(103.0));
        let proof = zero.order_for_shared_rates(&left).unwrap();
        assert_eq!(proof.order(), ServiceOrder::NoSlower);
        assert_eq!(proof.left().quantity, 0.0);

        // Even a complete profile can overflow when converting demand into elapsed time.
        let mut real_a = a.clone();
        real_a.compute = ComputeDemand::vector_fp32(100e9);
        let overflow = price_with_dram(&physics, &real_a, f64::MIN_POSITIVE);
        assert!(overflow.service_load.missing.is_empty());
        assert!(!overflow.effective_wall_us.is_finite());
        assert!(overflow.predicted_us().is_err());
        assert!(overflow.order_for_shared_rates(&left).is_none());
    }

    #[test]
    fn service_order_refuses_crossing_terms_and_unmodeled_work() {
        let f16_atom = MatrixAtomSpec::new_dense(
            16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32,
            MatrixAtomScope::Subgroup, Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let spec = super::tests::make_test_spec(
            128, 64.0, 1000.0, 100 * 1024, 255, 65_536, 16, 64,
            SubgroupContract::GuaranteedFixed(32), vec![f16_atom],
            DialectVersionFloor::CudaPtx { sm_arch: 86, ptx_major: 8, ptx_minor: 0 },
            300.0, false,
        );
        let physics = super::tests::make_test_physics(&spec, 64.0, 1000.0);
        let (_, mut a) = one_cta_per_sm();
        a.global_bytes = 200_000_000;
        a.compute = ComputeDemand::proposed_matrix(0, 100e9);
        let mut b = a.clone();
        b.global_bytes = 100_000_000;
        b.compute = ComputeDemand::proposed_matrix(0, 200e9);
        let price = |launch: &PhysicalCandidateSpec| {
            let plan = DagPlanCandidate {
                id: launch.id.clone(),
                nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch: launch.clone() }],
                edges: vec![],
                exchanges: vec![],
            };
            evaluate_dag_plan_critical_path(&plan, &physics).unwrap()
        };
        assert!(price(&a).order_for_shared_rates(&price(&b)).is_none());

        // Less work but lower utilization provides no componentwise order.
        a.global_bytes = 0;
        b.global_bytes = 0;
        a.estimated_grid = [64, 1, 1];
        assert!(price(&a).order_for_shared_rates(&price(&b)).is_none());

        for unsupported in [
            PhysicalCandidateSpec { launch_count: 2, ..b.clone() },
            PhysicalCandidateSpec { smem_bytes: 1024, ..b.clone() },
        ] {
            let cost = price(&unsupported);
            assert!(cost.order_for_shared_rates(&cost).is_none());
        }
    }

    #[test]
    fn subgroup_variable_width_keeps_independent_work_and_rejects_fixed_lanes() {
        let (base_physics, mut launch) = one_cta_per_sm();
        let (identity, mut caps, limits, _, hierarchy) = base_physics.spec().as_ref().clone().into_parts();
        caps.subgroup = SubgroupContract::VariableDomain { min: 32, max: 64 };
        let spec = DeviceSpec::try_new(
            identity, caps, limits,
            DialectVersionFloor::VulkanSpirv {
                api_major: 1, api_minor: 3, spirv_major: 1, spirv_minor: 6,
            },
            hierarchy,
        ).unwrap();
        let physics = super::tests::make_test_physics(&spec, 64.0, 1000.0);
        assert!(evaluate_physical_candidates(std::slice::from_ref(&launch), &physics).is_err());
        launch.subgroup_width = 1;
        assert_eq!(launch.required_subgroup_size(), None);
        // A scalar logical participant still occupies a lane in a physical
        // wave. Treating each thread as a whole wave would reject this CTA.
        let selected = evaluate_physical_candidates(&[launch], &physics).unwrap();
        assert_eq!(selected.cost.capacity.active_warps_per_sm().unwrap(), 8 * selected.cost.capacity.ctas_per_sm().unwrap());
    }

    #[test]
    fn release_cuts_match_two_queue_event_oracle() {
        // Enumerate all integral starts through the serial horizon. Each
        // optimum has an integral representative: fix the queue orders
        // and left-shift events to the latest predecessor completion.
        fn oracle([a, b, c, d]: [usize; 4]) -> usize {
            let mut best = a + b + c + d;
            for x in 0..=best-a {
                for y in x+a..=best.saturating_sub(b) {
                    for z in 0..=best-c {
                        if x < z+c && z < x+a { continue; }
                        for w in z+c..=best.saturating_sub(d) {
                            if y < w+d && w < y+b { continue; }
                            best = best.min((y+b).max(w+d));
                        }
                    }
                }
            }
            best
        }
        let (device, launch) = one_cta_per_sm();
        let seed = evaluate_physical_candidates(std::slice::from_ref(&launch), &device).unwrap().cost;
        let mut plan = DagPlanCandidate {
            id: "two jobs".into(),
            nodes: (0..4).map(|i| DagLaunchNode {
                id: i.to_string(), launch: launch.clone(), residency: None,
            }).collect(),
            edges: vec![DagMaterializationEdge::ordering(0, 1), DagMaterializationEdge::ordering(2, 3)],
            exchanges: vec![],
        };
        let resources = default_resource_graph_for_device(&device);
        // Cover every two-job instance with durations 1, 2 or 3 ticks.
        // The cut need not attain a nonpreemptive optimum, but cannot
        // exceed it. The research counterexample must close exactly.
        let mut last_costs = Vec::new();
        for ordinal in 0..81usize {
            let ticks = std::array::from_fn(|i| 1 + (ordinal / 3usize.pow(i as u32)) % 3);
            let costs = ticks.into_iter().enumerate().map(|(i, t)| {
                let mut cost = seed;
                cost.predicted_critical_path_us = t as f64;
                cost.service_load = DeviceServiceLoad::default();
                if i % 2 == 0 { cost.service_load.vector_fp32_us = t as f64; }
                else { cost.service_load.dram_us = t as f64; }
                cost
            }).collect::<Vec<_>>();
            let direct = compose_dag_cost(&plan, costs.clone(), |t| {
                t.price(&resources, &device, ResponsePoint::Nominal)
            }).unwrap();
            let bound = direct.effective_wall_us;
            assert!(bound <= oracle(ticks) as f64, "{ticks:?}");
            if ticks == [1, 3, 2, 1] {
                assert_eq!(direct.critical_path_us, 4.);
                assert_eq!(direct.service_load.bottleneck_us(), 4.);
                assert_eq!(bound, 5.);
                assert_eq!(oracle(ticks), 5);
            }
            last_costs = costs;
        }
        // Independent ports with no dependencies retain aggregate pricing.
        plan.edges.clear();
        let independent = compose_dag_cost(&plan, last_costs, |_| unreachable!()).unwrap();
        assert_eq!(independent.effective_wall_us, 6.);
        assert!(independent.releases.0.is_empty());

        // Equal aggregate loads and span do not make prefixes interchangeable.
        // A later suffix may demand the same port after the earlier work
        // could have drained and expose the difference.
        let mut early = independent.clone();
        let mut late = independent;
        let port = DeviceServiceLoad { dram_us: 2., ..Default::default() };
        early.releases.add(1., port);
        late.releases.add(3., port);
        assert!(early.releases_covered_by(&late));
        assert!(!late.releases_covered_by(&early));
        let suffix = DeviceServiceLoad { dram_us: 4., ..Default::default() };
        for state in [&mut early, &mut late] {
            state.releases.add(2., suffix);
        }
        assert_eq!(early.releases.wall(6., DeviceServiceLoad::default()), 7.);
        assert_eq!(late.releases.wall(6., DeviceServiceLoad::default()), 8.);
    }

    #[test]
    fn release_cuts_use_all_publication_sinks_and_one_owned_transfer() {
        let (physics, mut launch) = one_cta_per_sm();
        launch.global_bytes = 0;
        launch.compute.clear();
        let mut plan = DagPlanCandidate {
            id: "publication".into(),
            nodes: (0..4).map(|i| DagLaunchNode {
                id: i.to_string(), launch: launch.clone(), residency: None,
            }).collect(),
            edges: vec![],
            exchanges: vec![],
        };
        let resources = default_resource_graph_for_device(&physics);
        let mut prices = LaunchPrices::new(&physics, &resources, 1);
        let mut costs = price_launches(&plan, |node| prices.launch(node)).unwrap();
        for (i, node) in costs.iter_mut().enumerate() {
            node.predicted_critical_path_us = [1., 5., 0., 0.][i];
            node.service_load = DeviceServiceLoad::default();
        }
        // Two distinct values published together each need 3 us on
        // the same service. Both sinks must finish before either read.
        for owner in [0, 1] {
            plan.edges.clear();
            for dest in [2, 3] {
                for sink in [0, 1] {
                    let mut edge = DagMaterializationEdge::ordering(sink, dest);
                    edge.origin = TransferOrigin::Region(0, 2);
                    let charge = if sink == owner { &mut edge.traffic } else { &mut edge.prerequisite };
                    charge.global = 3_000_000;
                    plan.edges.push(edge);
                }
            }
            let direct = compose_dag_cost(&plan, costs.clone(), |t| {
                t.price(&resources, &physics, ResponsePoint::Nominal)
            }).unwrap();
            assert_eq!(direct.critical_path_us, 8.);
            assert_eq!(direct.service_load.dram_us, 6.);
            assert_eq!(direct.effective_wall_us, 11.);
        }
    }

    #[test]
    fn independent_launches_share_each_device_service_at_its_own_rate() {
        let (physics, mut read) = one_cta_per_sm();
        read.compute.clear();
        read.global_bytes = 1_000_000_000;
        let mut compute = read.clone();
        compute.global_bytes = 0;
        compute.compute = ComputeDemand::vector_fp32(64e9);
        let mut cached = read.clone();
        cached.global_bytes = 0;
        cached.l2_bytes = 3_000_000_000;

        let price = |a: &PhysicalCandidateSpec, b: &PhysicalCandidateSpec, edges| {
            let plan = DagPlanCandidate {
                exchanges: Vec::new(),
                id: "pair".into(),
                nodes: [a, b].into_iter().enumerate().map(|(i, launch)| DagLaunchNode {
                    residency: None,
                    id: i.to_string(),
                    launch: launch.clone(),
                }).collect(),
                edges,
            };
            evaluate_dag_plan_critical_path(&plan, &physics).unwrap()
        };

        // One warp group per SM can saturate its issue or bandwidth even
        // while three quarters of the CTA slots remain idle.
        for a in [&read, &cached, &compute] {
            let pair = price(a, a, vec![]);
            assert_eq!(pair.node_costs[0].capacity.ctas_per_sm().unwrap(), 4);
            assert_eq!(pair.critical_path_us, 1003.0);
            assert_eq!(pair.service_load.occupied_sm_us, 500.0);
            assert_eq!(pair.effective_wall_us, 2000.0);
        }
        let mixed = price(&read, &compute, vec![]);
        assert_eq!(mixed.service_load.vector_fp32_us, 1000.0);
        assert_eq!(mixed.service_load.dram_us, 1000.0);
        assert_eq!(mixed.effective_wall_us, 1003.0);
        assert_eq!(price(&read, &cached, vec![]).effective_wall_us, 1003.0);

        let mut edge = DagMaterializationEdge::ordering(0, 1);
        edge.traffic.global = 100_000_000;
        edge.traffic.l2 = 300_000_000;
        let serial = price(&read, &compute, vec![edge]);
        assert_eq!(serial.service_load.dram_us, 1100.0);
        assert_eq!(serial.service_load.l2_us, 100.0);
        assert_eq!(serial.effective_wall_us, 2106.0);
    }

    #[test]
    fn load_sectors_and_grid_stride_fences_charge_one_pipe_each() {
        let (base_physics, mut launch) = one_cta_per_sm();
        launch.global_bytes = 1_000_000;
        launch.compute.clear();
        launch.dynamic_barriers_per_cta = EventDemand::Exact(9 * 2 + 8);
        launch.instruction_demand.global_load_sector_bytes = EventDemand::Conditional(12_000_000);
        let rates = DevicePhysics::test_fixture(base_physics.spec(), |service| Ok(match service {
            seismic_operand::PhysicalService::LoadStore => 3000.,
            seismic_operand::PhysicalService::DramRead => 1000.,
            seismic_operand::PhysicalService::WorkgroupBarrier => 20.,
            seismic_operand::PhysicalService::GpuGroup
            | seismic_operand::PhysicalService::GpuFmaStep
            | seismic_operand::PhysicalService::GpuFmaWave => 1e6,
            _ => 1.,
        })).unwrap();
        let plan = DagPlanCandidate {
            id: launch.id.clone(),
            nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch }],
            edges: vec![],
            exchanges: vec![],
        };
        let priced = evaluate_dag_plan_critical_path(&plan, &rates).unwrap();
        let cost = &priced.node_costs[0];
        assert_eq!(cost.service_load.dram_us, 1.0);
        assert_eq!(cost.service_load.l2_us, 0.0);
        assert_eq!(cost.service_load.lsu_us, 4.0);
        assert_eq!(cost.barrier_us, 0.52);
        // Conditional sector count remains open even with a calibrated LoadStore pipe.
        assert_eq!(cost.service_load.missing, MissingServiceRates::LOAD_SECTORS);
        assert!(priced.predicted_us().is_err());

        let launch = &plan.nodes[0].launch;
        let demand = ResourceServiceDemand {
            dram_bytes: launch.global_bytes,
            lsu_service_bytes: launch.instruction_demand.global_load_sector_bytes.count().unwrap(),
            barrier_count: launch.dynamic_barriers_per_cta,
            ..Default::default()
        };
        let (projected, load) = project_resource_services(&demand, &rates).unwrap();
        assert_eq!(load.dram_us, 1.0);
        assert_eq!(load.lsu_us, 4.0);
        assert_eq!(projected.barrier_us, 0.52);
    }

    #[test]
    fn unresolved_grid_stride_barriers_have_no_point_price_or_dominance() {
        let (device, known) = one_cta_per_sm();
        let mut open = known.clone();
        open.dynamic_barriers_per_cta = EventDemand::Conditional(0);
        assert!(!open.demand_no_greater_than(&known));
        let conditional = evaluate_physical_candidates(&[open.clone()], &device).unwrap().cost;
        assert!(conditional.service_load.missing.contains(MissingServiceRates::BARRIER_COUNT));
        open.dynamic_barriers_per_cta = EventDemand::Unresolved;
        assert!(!open.demand_no_greater_than(&known));
        assert!(!known.demand_no_greater_than(&open));
        let cost = evaluate_physical_candidates(&[open], &device).unwrap().cost;
        assert_eq!(cost.service_load.missing, MissingServiceRates::BARRIER_COUNT);
        assert!(cost.expression.is_none());
    }

    #[test]
    fn unresolved_repeat_marginal_never_prices_as_free_traffic() {
        use seismic_operand::{PrimedGridRead, ReadObservation};
        let (base_physics, _) = one_cta_per_sm();
        // Paired contrast <= 0.0 -> RepeatMarginal::Unresolved (never clamped to 0.0!).
        let reads = [(128, 2.), (64, 8.)].map(|(bytes, rate)| {
            ReadObservation::paired_grid(
                PrimedGridRead {
                    bytes,
                    grid_ctas: 1,
                    block_threads: 32,
                    subgroup_width: 32,
                },
                [rate; 5],
                2,
                [-1e-9, 0.0, 2e-9],
            )
            .unwrap()
        });
        let profile = base_physics.spec().calibrate_operational(reads.into(), |_| Ok(1.)).unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let (cost, load, _) = price_services(
            &ResourceServiceDemand { dram_bytes: 64, ..Default::default() },
            &profile,
            &graph,
            ResponsePoint::Nominal,
            LaunchUtilization::unconditioned(&profile),
            ReadPattern::Repeated { known: 128, possible: 0 },
        )
        .unwrap();
        // First pass is priced (64 B / 8 B/ns = 8 ns = 0.008 us), repeat bytes stay unresolved.
        assert!((cost.working_set_us - 0.008).abs() < 1e-12);
        assert_eq!(load.unresolved_repeat_bytes, 128);
        assert!(load.missing.contains(MissingServiceRates::TRANSFER));
        assert!(!load.missing.only_work_envelope());
    }

    #[test]
    fn launch_origin_amortized_batch_stays_orthogonal_to_includes_dispatch() {
        use seismic_operand::{LaunchRate, PhysicalService, PrimedGridRead, ReadObservation, SampledRate};
        let (base_physics, _) = one_cta_per_sm();
        let reads = [32u64, 64].map(|bytes| {
            ReadObservation::new(
                PrimedGridRead {
                    bytes,
                    grid_ctas: 1,
                    block_threads: 32,
                    subgroup_width: 32,
                },
                [1000.0; 5],
            )
            .unwrap()
        });
        let launch_rate = LaunchRate::amortized_batch(SampledRate::single(2000.0).unwrap()).unwrap();
        let profile = base_physics
            .spec()
            .calibrate_with_launch(true, true, reads.into(), Ok(launch_rate), |svc| {
                Ok(match svc {
                    PhysicalService::VectorF32 => SampledRate::single(1.0)?.inclusive(),
                    PhysicalService::DramRead => SampledRate::single(1.0)?,
                    _ => SampledRate::single(1.0)?,
                })
            })
            .unwrap();
        let demand = ResourceServiceDemand {
            compute: ComputeDemand::vector_fp32(8000.0),
            dram_bytes: 5000,
            launch_count: 1,
            ..Default::default()
        };
        let (cost, load) = project_resource_services(&demand, &profile).unwrap();
        assert!(load.missing.is_empty());
        assert_eq!(cost.launch_origin, DispatchEstimatorOrigin::AmortizedBatch);
        assert!(load.amortized_launch);
        assert!(load.varies);
        // Launch is 2 us; DRAM incremental is 5 us (5 + 2 = 7 us); inclusive VectorF32 is 8 us.
        // Exactly-once composition: max(8, 5 + 2) = 8 us (never 8 + 2 = 10 us!).
        assert_eq!(cost.launch_us, 2.0);
        assert_eq!(cost.total_us, 8.0);
        // Without inclusive compute, launch adds normally to incremental DRAM: 5 + 2 = 7 us.
        let dram_only = ResourceServiceDemand {
            dram_bytes: 5000,
            launch_count: 1,
            ..Default::default()
        };
        let (dram_cost, dram_load) = project_resource_services(&dram_only, &profile).unwrap();
        assert_eq!(dram_cost.launch_origin, DispatchEstimatorOrigin::AmortizedBatch);
        assert!(dram_load.amortized_launch);
        assert_eq!(dram_cost.total_us, 7.0);

        // Under M1b AmortizedBatch (`Y_16 = h + 16*a`, `h >= 0`), Fast admits `a = 0`
        // and same-world comparison strictly separates rivals whose independent
        // intervals overlap!
        let world = profile
            .launch_rate()
            .amortized_world(std::num::NonZeroU32::new(16).unwrap())
            .expect("amortized world");
        let graph = default_resource_graph_for_device(&profile);
        let (dram_fast, _, _) = price_services(
            &dram_only,
            &profile,
            &graph,
            ResponsePoint::Fast,
            LaunchUtilization::unconditioned(&profile),
            ReadPattern::SinglePass,
        )
        .unwrap();
        assert_eq!(dram_fast.launch_us, 0.0);
        assert_eq!(dram_fast.total_us, 5.0);

        // Compare two rivals in the SAME world (h, a):
        //   Rival L: 1 submission + 2 launches + 5.0 us incremental DRAM => 5 + h + 2a
        //   Rival R: 1 submission + 1 launch   + 8.0 us incremental DRAM => 8 + h + 1a
        // Since a in [0, 2.0 us], L - R = -3 + a <= -1.0 < 0 in EVERY shared world!
        let rival_r_demand = ResourceServiceDemand {
            dram_bytes: 8000,
            launch_count: 1,
            ..Default::default()
        };
        let (rival_r_cost, _) = project_resource_services(&rival_r_demand, &profile).unwrap();
        match compare_amortized_launch_rivals(world, (&dram_cost, 1, 2), (&rival_r_cost, 1, 1)) {
            seismic_operand::SameWorldOrder::LeftNoSlower { min_advantage_us } => {
                assert!((min_advantage_us - 1.0).abs() < 1e-12);
            }
            other => panic!("expected LeftNoSlower in same world, got {other:?}"),
        }
    }

    #[test]
    fn dispatch_inclusive_operational_memory_contributes_zero_to_jackson_wall_bound() {
        use seismic_operand::{PrimedGridRead, ReadObservation};
        let (base_physics, mut launch) = one_cta_per_sm();
        // Paired operational grid observation -> `includes_dispatch() == true`.
        // 64 B at 0.0064 B/ns => 10_000 ns = 10.0 us inclusive window per isolated launch!
        let reads = [(128, 0.0128), (64, 0.0064)].map(|(bytes, rate)| {
            ReadObservation::paired_grid(
                PrimedGridRead {
                    bytes,
                    grid_ctas: 1,
                    block_threads: 32,
                    subgroup_width: 32,
                },
                [rate; 5],
                2,
                [1e-6; 3],
            )
            .unwrap()
        });
        let profile = base_physics
            .spec()
            .calibrate_operational(reads.into(), |_| Ok(1000.0))
            .unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let (cost, load, _) = price_services(
            &ResourceServiceDemand {
                dram_bytes: 64,
                launch_count: 1,
                ..Default::default()
            },
            &profile,
            &graph,
            ResponsePoint::Nominal,
            LaunchUtilization::unconditioned(&profile),
            ReadPattern::SinglePass,
        )
        .unwrap();
        // Isolated single-launch elapsed window is preserved at 10.0 us...
        assert!((cost.working_set_us - 10.0).abs() < 1e-9);
        assert!((cost.total_us - 10.0).abs() < 1e-9);
        // ...while universally safe additive parallel memory load in DeviceServiceLoad is 0.0!
        assert_eq!(load.working_set_us, 0.0);
        assert!(load.unresolved_inclusive_memory);
        assert!(load.varies);

        // Two parallel launches with `includes_dispatch()` operational timings MUST NOT
        // sum 10 + 10 = 20 us into `jackson_wall_bound`!
        launch.compute.clear();
        launch.global_bytes = 64;
        launch.repeated_read_bytes = 0;
        let dag = DagPlanCandidate {
            id: "two_parallel_inclusive".into(),
            nodes: vec![
                DagLaunchNode {
                    residency: None,
                    id: "p0".into(),
                    launch: launch.clone(),
                },
                DagLaunchNode {
                    residency: None,
                    id: "p1".into(),
                    launch,
                },
            ],
            edges: vec![],
            exchanges: vec![],
        };
        let dag_cost = evaluate_dag_plan_critical_path(&dag, &profile).unwrap();
        assert_eq!(dag_cost.service_load.working_set_us, 0.0);
        assert!(dag_cost.service_load.unresolved_inclusive_memory);
        assert!(
            (dag_cost.effective_wall_us - 10.0).abs() < 1e-9,
            "inclusive windows must NOT sum to 20 us in jackson_wall_bound; got {}",
            dag_cost.effective_wall_us
        );
    }

    #[test]
    fn repeated_read_pattern_enforces_residency_cut_max_zero_q_minus_c() {
        use seismic_operand::{LaunchRate, PrimedGridRead, ReadObservation, SampledRate};
        let (base_physics, _) = one_cta_per_sm();
        let l2_cap = base_physics.spec().reported_l2_capacity_bytes().unwrap().get();
        let q = l2_cap + 4_000_000; // exceeds L2 by 4 MB
        let reads = [(q, 1.0), (l2_cap, 2.0)].map(|(bytes, rate)| {
            ReadObservation::paired_grid(
                PrimedGridRead {
                    bytes,
                    grid_ctas: 1,
                    block_threads: 32,
                    subgroup_width: 32,
                },
                [rate; 5],
                2,
                [1e-6; 3],
            )
            .unwrap()
        });
        let launch = LaunchRate::differential(SampledRate::single(1000.0).unwrap()).unwrap();
        // Attributed DRAM rate = 1000 B/ns (1 TB/s = 1e6 B/us) dispatch-exclusive.
        let profile = base_physics
            .spec()
            .calibrate_attributed(reads.into(), Ok(launch), |_| SampledRate::single(1000.0))
            .unwrap();
        let graph = default_resource_graph_for_device(&profile);
        let (_, load, _) = price_services(
            &ResourceServiceDemand {
                dram_bytes: q,
                launch_count: 1,
                ..Default::default()
            },
            &profile,
            &graph,
            ResponsePoint::Nominal,
            LaunchUtilization::unconditioned(&profile),
            ReadPattern::Repeated {
                known: 1_000_000,
                possible: 1_000_000,
            },
        )
        .unwrap();
        // Q_min = q - 1_000_000 = l2_cap + 3_000_000 => max(0, Q_min - C) = 3_000_000 bytes!
        assert_eq!(load.residency_cut_dram_bytes, 3_000_000);
        // Dispatch-inclusive curve contributes 0 to working_set_us, while attributed
        // dispatch-exclusive DRAM rate certifies 3 MB / 1 TB/s = 3.0 us on load.dram_us!
        assert_eq!(load.working_set_us, 0.0);
        assert!((load.dram_us - 3.0).abs() < 1e-9);
    }

    #[test]
    fn gpu_packed_int_dot_prices_dp4a_via_gpu_q8_dot_and_preserves_scalar_gap() {
        use seismic_operand::{recipe::PackedDotSignMode, PackedDotSpec, PhysicalService};
        let (base_physics, _) = one_cta_per_sm();
        let (id, mut caps, limits, dialect, hierarchy) = base_physics.spec().as_ref().clone().into_parts();
        caps.packed_dots.push(PackedDotSpec {
            hardware_accelerated: true,
            packed_4x8_input: true,
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            sign_modes: vec![PackedDotSignMode::SignedSigned],
        });
        let spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        assert_eq!(spec.gpu_q8_dot(), Some((0, PackedDotSignMode::SignedSigned)));
        let profile = DevicePhysics::test_fixture(&spec, |svc| Ok(match svc {
            PhysicalService::PackedIntDot(0, PackedDotSignMode::SignedSigned) => 16.0,
            _ => 1.0,
        })).unwrap();
        // 1 batch * 2 M * 4 N = 8 outputs; K = 35 -> 8 full 4B words + 1 tail word (valid=3) = 9 words,
        // 2 Q8 groups of 32 per row (2 rows * 2 groups = 4 groups).
        // With calibrated pack/scale/shuffle ops, MissingServiceRates::SCALAR is cleared!
        let instr = InstructionDemand::gpu_subwarp_q8_projection(&spec, 1, 2, 4, 35);
        assert!(!instr.unresolved.contains(MissingServiceRates::SCALAR));
        let q = instr.arithmetic.q8;
        assert_eq!((q.full, q.valid, q.tail), (EventDemand::Exact(64), 3, EventDemand::Exact(8)));
        assert_eq!(q.dot_ops, EventDemand::Exact(576));
        assert_eq!(instr.subgroup_barriers, EventDemand::Exact(20));
        let demand = ResourceServiceDemand {
            arithmetic: instr.arithmetic,
            subgroup_barriers: instr.subgroup_barriers,
            ..Default::default()
        };
        let (cost, load) = project_resource_services(&demand, &profile).unwrap();
        assert!(load.missing.is_empty());
        // Packed dot (0.036 us) + calibrated StrictMaxF32/DivF32/BitOrU32/I32ToF32 scalar ops > 0.036 us.
        assert!(load.scalar_us > 0.036);
        assert!(cost.compute_us > 0.036);
        assert!(cost.barrier_us > 0.0);
    }

    #[test]
    fn f3_nvfp4_cooperative_a_pack_bitor_argmax_and_scan_wy_taped_price_non_zero() {
        use seismic_operand::{GpuScalarOp, GpuUniversalScalarOp, PhysicalService};
        let (base_physics, _) = one_cta_per_sm();
        let (id, caps, limits, dialect, hierarchy) = base_physics.spec().as_ref().clone().into_parts();
        let spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let profile = DevicePhysics::test_fixture(&spec, |svc| Ok(match svc {
            PhysicalService::GpuScalar(GpuScalarOp::Universal(GpuUniversalScalarOp::BitOrU32)) => 32.0,
            PhysicalService::GpuScalar(GpuScalarOp::Universal(GpuUniversalScalarOp::CmpSelectF32)) => 24.0,
            PhysicalService::GpuScalar(GpuScalarOp::Universal(GpuUniversalScalarOp::CmpSelectI32)) => 28.0,
            PhysicalService::WorkgroupMemory => 100.0,
            PhysicalService::SubgroupBarrier => 10.0,
            _ => 8.0,
        }))
        .unwrap();

        // 1. NVFP4 cooperative A-pack: B=1, M=32, K=128, tile 16x64, 128 threads.
        let (a_pack, wg_traffic) =
            InstructionDemand::gpu_nvfp4_cooperative_a_pack(&spec, 1, 32, 128, 16, 64, 128);
        assert!(a_pack.unresolved.is_empty());
        // 32 rows * (128/16 = 8 groups) = 256 groups -> 256 * 4 = 1024 subgroup shuffle steps.
        assert_eq!(a_pack.subgroup_barriers, EventDemand::Exact(1024));
        let (wg_read, wg_write) = match wg_traffic {
            WorkgroupTraffic::Launch { read_bytes, write_bytes } => (read_bytes, write_bytes),
            other => panic!("expected Launch workgroup traffic, got {other:?}"),
        };
        // 2 M-tiles * 2 K-tiles = 4 tiles; each tile stages 16*32=512 E2M1 bytes + 16*4=64 scale bytes = 576 B -> 2304 B.
        assert_eq!(wg_read, 2304);
        assert_eq!(wg_write, 2304);
        let a_pack_demand = ResourceServiceDemand {
            arithmetic: a_pack.arithmetic,
            subgroup_barriers: a_pack.subgroup_barriers,
            smem_read_bytes: wg_read,
            smem_write_bytes: wg_write,
            ..Default::default()
        };
        let (cost, load) = project_resource_services(&a_pack_demand, &profile).unwrap();
        assert!(load.missing.is_empty());
        assert!(load.scalar_us > 0.0);
        assert!(cost.barrier_us > 0.0);
        assert!(load.smem_us > 0.0);
        assert!(cost.compute_us > 0.0);

        // 2. BitOr / ArgMax calibrated scalar ops resolve cleanly with zero missing rates.
        let mut fold_arith = ArithmeticDemand::default();
        fold_arith.set(CpuScalarOp::BitOrU32, EventDemand::Exact(32_000));
        fold_arith.set(CpuScalarOp::CmpSelectF32, EventDemand::Exact(24_000));
        fold_arith.set(CpuScalarOp::CmpSelectI32, EventDemand::Exact(28_000));
        let fold_demand = ResourceServiceDemand {
            arithmetic: fold_arith,
            ..Default::default()
        };
        let (_, fold_load) = project_resource_services(&fold_demand, &profile).unwrap();
        assert!(fold_load.missing.is_empty());
        // 32000/32 + 24000/24 + 28000/28 = 3000 ns = 3.0 us.
        assert!((fold_load.scalar_us - 3.0).abs() < 1e-9);

        // 3. scan_wy taped publication charges exact store bytes + CmpSelectI32 guard + barrier.
        let (taped_demand, taped_bytes) = InstructionDemand::scan_wy_taped_publication(16, 8, 4, 4);
        assert!(taped_demand.unresolved.is_empty());
        assert_eq!(taped_bytes, 16 * 8 * 4 * 4);
        let taped_res = ResourceServiceDemand {
            arithmetic: taped_demand.arithmetic,
            subgroup_barriers: taped_demand.subgroup_barriers,
            ..Default::default()
        };
        let (taped_cost, taped_load) = project_resource_services(&taped_res, &profile).unwrap();
        assert!(taped_load.missing.is_empty());
        assert!(taped_load.scalar_us > 0.0);
        assert!(taped_cost.barrier_us > 0.0);
    }

    #[test]
    fn matrix_wy_replay_requires_hit_evidence_and_conserves_cacheless_requests() {
        let (physics, mut launch) = one_cta_per_sm();
        launch.global_bytes = 1_000_000_000;
        launch.repeated_read_bytes = 7_000_000_000;
        let mut other = launch.clone();
        other.global_bytes += 1;
        assert!(!launch.demand_no_greater_than(&other));
        other.global_bytes = launch.uncached_global_bytes();
        other.l2_bytes = launch.repeated_read_bytes;
        assert!(launch.demand_no_greater_than(&other));
        // On calibrated DevicePhysics, repeated reads use the operational working-set curve.
        let load = evaluate_physical_candidates(std::slice::from_ref(&launch), &physics)
            .unwrap()
            .cost
            .service_load;
        assert_eq!(load.working_set_bytes, 8_000_000_000);
        assert!(load.missing.is_empty());
        launch.repeated_read_bytes = 0;
        launch.smem_bytes = 32;
        let missing = evaluate_physical_candidates(&[launch], &physics).unwrap().cost.service_load;
        assert_eq!(missing.missing, MissingServiceRates::WORKGROUP_TRAFFIC);
    }

    #[test]
    fn absent_or_aliased_cache_cannot_supply_an_independent_bandwidth() {
        let (base_physics, mut read) = one_cta_per_sm();
        let (id, caps, limits, dialect, mut hierarchy) = base_physics.spec().as_ref().clone().into_parts();
        hierarchy.memory_levels.retain(|l| l.role != seismic_operand::MemoryLevelRole::L2);
        let unified_spec = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let unified_physics = super::tests::make_test_physics(&unified_spec, 64.0, 1000.0);
        read.compute.clear();
        read.global_bytes = 1_000_000_000;
        let mut cached = read.clone();
        cached.global_bytes = 0;
        cached.l2_bytes = 1_000_000_000;
        let dag = DagPlanCandidate {
            exchanges: Vec::new(),
            id: "one backing service".into(),
            nodes: vec![
                DagLaunchNode { residency: None, id: "read".into(), launch: read },
                DagLaunchNode { residency: None, id: "cached".into(), launch: cached },
            ],
            edges: vec![],
        };
        let price = evaluate_dag_plan_critical_path(&dag, &unified_physics).unwrap();
        assert_eq!(price.service_load.l2_us, 0.0);
        assert_eq!(price.service_load.dram_us, 2000.0);
        assert_eq!(price.effective_wall_us, 2000.0);
    }

    #[test]
    fn partial_launch_slowness_and_link_startup_are_not_additive_device_work() {
        let (physics, mut launch) = one_cta_per_sm();
        launch.estimated_grid = [64, 1, 1];
        launch.global_bytes = 100_000_000;
        launch.link_us = 500.0;
        let node = DagLaunchNode { residency: None, id: "half".into(), launch };
        let dag = DagPlanCandidate {
            exchanges: Vec::new(),
            id: "independent".into(),
            nodes: vec![node; 2],
            edges: vec![],
        };
        let price = evaluate_dag_plan_critical_path(&dag, &physics).unwrap();
        assert_eq!(price.node_costs[0].memory_us, 200.0);
        assert_eq!(price.service_load.vector_fp32_us, 200.0);
        assert_eq!(price.service_load.dram_us, 200.0);
        assert_eq!(price.service_load.occupied_sm_us, 50.0);
        assert_eq!(price.effective_wall_us, 503.0);
    }

    #[test]
    fn pricing_residency_does_not_sell_unused_cta_slots_or_scale_link_time() {
        let (physics, mut launch) = one_cta_per_sm();
        let price = |launch: &PhysicalCandidateSpec| {
            evaluate_physical_candidates(std::slice::from_ref(launch), &physics)
                .unwrap()
                .cost
        };
        // One eight-warp CTA on every SM saturates issue. Reducing residency
        // from four CTAs to one cannot make the same compute four times faster.
        for (regs, resident) in [(64, 4), (248, 1)] {
            launch.regs_per_thread = regs;
            launch.estimated_grid = [128, 1, 1];
            let cost = price(&launch);
            assert_eq!(cost.capacity.ctas_per_sm().unwrap(), resident);
            assert_eq!(cost.compute_us, 100.0);
            launch.estimated_grid = [64, 1, 1];
            assert_eq!(price(&launch).compute_us, 200.0);
            launch.estimated_grid = [129, 1, 1];
            assert!((price(&launch).compute_us - 100.0 * 256.0 / 129.0).abs() < 1e-9);
        }

        // A single local CTA on a 128-SM device still pays exactly 10 us
        // on the link. Local work may overlap or become the bottleneck.
        launch.compute.clear();
        launch.link_us = 10.0;
        for grid in [1, 128, 512] {
            launch.estimated_grid = [grid, 1, 1];
            let cost = price(&launch);
            assert_eq!(cost.link_us, 10.0);
            assert_eq!(cost.memory_us, 0.0);
            assert_eq!(cost.predicted_critical_path_us, 10.0 + cost.launch_us);
        }
        launch.global_bytes = 20_000_000;
        let cost = price(&launch);
        assert_eq!(cost.memory_us, 20.0);
        assert_eq!(cost.predicted_critical_path_us, 20.0 + cost.launch_us);
        for invalid in [-1.0, f64::NAN, f64::INFINITY] {
            launch.link_us = invalid;
            assert!(evaluate_physical_candidates(std::slice::from_ref(&launch), &physics).is_err());
        }
    }

    #[test]
    fn fma_concurrency_does_not_price_memory_and_smem_scales_with_issued_work() {
        let cuda_spec = super::tests::make_test_spec(
            64,
            35.6,
            936.0,
            100 * 1024,
            255,
            65_536,
            16,
            48,
            SubgroupContract::GuaranteedFixed(32),
            Vec::new(),
            DialectVersionFloor::CudaPtx {
                sm_arch: 86,
                ptx_major: 8,
                ptx_minor: 0,
            },
            300.0,
            false,
        );

        let cuda_physics = DevicePhysics::test_fixture(&cuda_spec, |service| {
            use seismic_operand::PhysicalService::*;
            Ok(match service {
                DramRead => 936.0,
                WorkgroupMemory => 4000.0,
                GpuGroup | GpuFmaStep | GpuFmaWave => 1e6,
                _ => 1.0,
            })
        }).unwrap();
        let small_grid = PhysicalCandidateSpec {
            id: "small_grid_1cta_per_sm".to_string(),
            block_threads: 32,
            subgroup_width: 32,
            estimated_grid: [64, 1, 1], // 1 CTA/SM on 64 SMs -> live active_ctas_per_sm = 1.0
            smem_bytes: 0,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::zero(),
            link_us: 0.0,
            global_bytes: 64 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let full_wave = PhysicalCandidateSpec {
            id: "full_wave_16cta_per_sm".to_string(),
            estimated_grid: [64 * 16, 1, 1], // full wave: 16 CTAs/SM -> live active_ctas_per_sm = 16.0
            ..small_grid.clone()
        };
        let tail_wave = PhysicalCandidateSpec {
            id: "tail_wave_1full_plus_1cta_per_sm".to_string(),
            estimated_grid: [64 * 16 + 64, 1, 1], // 1 full wave (16/SM) + 1 tail wave (1/SM) -> avg 8.5/SM
            ..small_grid.clone()
        };
        let small_eval = evaluate_physical_candidates(&[small_grid], &cuda_physics).unwrap();
        let full_eval = evaluate_physical_candidates(&[full_wave], &cuda_physics).unwrap();
        let tail_eval = evaluate_physical_candidates(&[tail_wave], &cuda_physics).unwrap();
        assert_eq!(small_eval.cost.capacity.ctas_per_sm().unwrap(), 16);
        assert_eq!(small_eval.cost.memory_us, full_eval.cost.memory_us);
        assert!((tail_eval.cost.memory_us - full_eval.cost.memory_us).abs() < 1e-6);

        // At eight resident CTAs per worker, nine CTAs require two waves.
        // Nine blocks per worker still distribute exactly evenly.
        let cap8_full = PhysicalCandidateSpec {
            id: "cap8_full".to_string(),
            block_threads: 32,
            subgroup_width: 32,
            estimated_grid: [64 * 8, 1, 1],
            smem_bytes: 12 * 1024, // 100 KiB / 12 KiB = 8 CTAs/SM
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::zero(),
            link_us: 0.0,
            global_bytes: 64 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let cap8_tail = PhysicalCandidateSpec {
            id: "cap8_tail".to_string(),
            estimated_grid: [64 * 8 + 64, 1, 1],
            ..cap8_full.clone()
        };
        let cap8_full_eval = evaluate_physical_candidates(&[cap8_full], &cuda_physics).unwrap();
        let cap8_tail_eval = evaluate_physical_candidates(&[cap8_tail], &cuda_physics).unwrap();
        assert_eq!(cap8_full_eval.cost.capacity.ctas_per_sm().unwrap(), 8);
        assert_eq!(cap8_tail_eval.cost.memory_us, cap8_full_eval.cost.memory_us);

        // 2. Dynamic SMEM traffic scales with K-step / tile-iteration reuse count
        // rather than billing a fixed `grid * smem_bytes` independent of K-steps.
        let smem_1step = PhysicalCandidateSpec {
            id: "smem_1step".to_string(),
            block_threads: 256,
            subgroup_width: 32,
            estimated_grid: [64 * 2, 1, 1],
            smem_bytes: 32 * 1024,
            regs_per_thread: 32,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::zero(),
            link_us: 0.0,
            global_bytes: 64 * 1024, // tiny global bytes so SMEM service dominates
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: Some(WorkgroupTraffic::StagedPerCta(32 * 1024)),
            dynamic_barriers_per_cta: EventDemand::Exact(2), // 1 K-step
            launch_count: 1,
        };
        let smem_64steps = PhysicalCandidateSpec {
            id: "smem_64steps".to_string(),
            workgroup_traffic: Some(WorkgroupTraffic::StagedPerCta(64 * 32 * 1024)),
            dynamic_barriers_per_cta: EventDemand::Exact(128), // 64 K-steps
            ..smem_1step.clone()
        };
        let eval_1 = evaluate_physical_candidates(&[smem_1step], &cuda_physics).unwrap();
        let eval_64 = evaluate_physical_candidates(&[smem_64steps], &cuda_physics).unwrap();
        assert!(
            eval_64.cost.memory_us > eval_1.cost.memory_us * 50.0,
            "64 K-steps of SMEM staging must scale memory_us proportionally vs 1 K-step: 64-step={} vs 1-step={}",
            eval_64.cost.memory_us,
            eval_1.cost.memory_us
        );
    }

    #[test]
    fn m6pkrp_typed_matrix_s8_pricing_rename_invariance_slow_s8_and_smem_decoupling() {
        use seismic_operand::PhysicalService;

        let make_sm86_spec = || {
            let f16_atom = MatrixAtomSpec::new_dense(
                16,
                8,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            );
            let s8_atom = MatrixAtomSpec::new_dense(
                16,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                MatrixAtomScope::Subgroup,
                Some(32),
                MatrixLayoutTransparency::ExplicitLaneMap,
            );
            super::tests::make_test_spec(
                82,
                35.5,
                936.0,
                100 * 1024,
                255,
                65_536,
                16,
                48,
                SubgroupContract::GuaranteedFixed(32),
                vec![f16_atom, s8_atom],
                DialectVersionFloor::CudaPtx {
                    sm_arch: 86,
                    ptx_major: 7,
                    ptx_minor: 5,
                },
                71.0,
                false,
            )
        };
        let spec = make_sm86_spec();
        let legal = spec.legal_matrix_atoms();
        let fp_id = legal[0].id();
        let s8_id = legal[1].id();
        let build_physics = |fp_ops_per_ns: f64, s8_ops_per_ns: f64| {
            DevicePhysics::test_fixture(&spec, |svc| Ok(match svc {
                PhysicalService::Matrix(id) if id == fp_id => fp_ops_per_ns,
                PhysicalService::Matrix(id) if id == s8_id => s8_ops_per_ns,
                PhysicalService::DramRead => 936.0,
                PhysicalService::L2Read => 2808.0,
                PhysicalService::WorkgroupMemory => 5616.0,
                PhysicalService::WorkgroupBarrier => 20.0,
                PhysicalService::Launch => 3000.0,
                PhysicalService::GpuGroup
                | PhysicalService::GpuFmaStep
                | PhysicalService::GpuFmaWave => 1e6,
                _ => 35_500.0,
            })).unwrap()
        };

        let base_s8 = PhysicalCandidateSpec {
            id: "contract_tensor_core_mma_s8_s8_s32_16x8x32".to_string(),
            block_threads: 256,
            subgroup_width: 32,
            estimated_grid: [82 * 2, 1, 1],
            smem_bytes: 32 * 1024,
            regs_per_thread: 64,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::default_matrix(1, 1.0e12),
            link_us: 0.0,
            global_bytes: 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: Some(crate::planner::WorkgroupTraffic::StagedPerCta(16 * 1024 * 64)),
            dynamic_barriers_per_cta: EventDemand::Exact(64),
            launch_count: 1,
        };
        let base_fp = PhysicalCandidateSpec {
            id: "contract_tensor_core_mma_f16_f16_f32_16x8x16".to_string(),
            compute: ComputeDemand::default_matrix(0, 1.0e12),
            ..base_s8.clone()
        };

        // (a) Candidate rename invariance: renaming `id` never alters typed MatrixAtom pricing.
        let sm86_fast_s8 = build_physics(71_000.0, 142_000.0);
        let renamed_s8 = PhysicalCandidateSpec {
            id: "completely_renamed_fp16_looking_name".to_string(),
            ..base_s8.clone()
        };
        let eval_s8 = evaluate_physical_candidates(&[base_s8.clone()], &sm86_fast_s8).unwrap();
        let eval_renamed = evaluate_physical_candidates(&[renamed_s8], &sm86_fast_s8).unwrap();
        assert_eq!(eval_s8.cost.compute_us, eval_renamed.cost.compute_us);
        assert_eq!(eval_s8.cost.predicted_critical_path_us, eval_renamed.cost.predicted_critical_path_us);
        let fp_with_s8_name = PhysicalCandidateSpec {
            id: "fake_s8_s8_s32_name_but_fp16_pipe".to_string(),
            ..base_fp.clone()
        };
        let eval_fp = evaluate_physical_candidates(&[base_fp.clone()], &sm86_fast_s8).unwrap();
        let eval_fp_renamed =
            evaluate_physical_candidates(&[fp_with_s8_name], &sm86_fast_s8).unwrap();
        assert_eq!(eval_fp.cost.compute_us, eval_fp_renamed.cost.compute_us);
        assert!(
            (eval_fp.cost.compute_us / eval_s8.cost.compute_us - 2.0).abs() < 1e-6,
            "measured 2x S8 TOPS must be 2x faster than FP16 (fp={}us, s8={}us)",
            eval_fp.cost.compute_us,
            eval_s8.cost.compute_us
        );

        // (b) Proposed (unrealized) matrix mode keeps challenger unresolved against a default incumbent.
        let proposed_s8 = PhysicalCandidateSpec {
            compute: ComputeDemand::proposed_matrix(1, 1.0e12),
            ..base_s8.clone()
        };
        let lone = evaluate_physical_candidates(std::slice::from_ref(&proposed_s8), &sm86_fast_s8)
            .expect("proposed matrix atom remains feasible");
        assert_eq!(lone.cost.service_load.missing, MissingServiceRates::MATRIX_IDENTITY);
        let mixed_sel =
            evaluate_physical_candidates(&[proposed_s8, base_fp.clone()], &sm86_fast_s8)
                .expect("mixed frontier keeps unmeasured challengers");
        assert_eq!(mixed_sel.winner.id, base_fp.id);
        assert!(mixed_sel.rejected.is_empty());
        assert_eq!(mixed_sel.unresolved, vec![(0, lone.cost)]);

        // (c) Measured S8 slower than FP (0.5x FP): honestly prices slower and loses selection.
        let sm86_slow_s8 = build_physics(71_000.0, 35_500.0);
        let eval_slow_s8 = evaluate_physical_candidates(&[base_s8.clone()], &sm86_slow_s8).unwrap();
        let eval_slow_fp = evaluate_physical_candidates(&[base_fp.clone()], &sm86_slow_s8).unwrap();
        assert!(eval_slow_s8.cost.compute_us > eval_slow_fp.cost.compute_us * 1.5);
        let slow_sel =
            evaluate_physical_candidates(&[base_s8.clone(), base_fp.clone()], &sm86_slow_s8)
                .unwrap();
        assert_eq!(slow_sel.winner.id, base_fp.id);

        // (d) Explicit `workgroup_traffic` decouples SMEM traffic from `dynamic_barriers_per_cta`.
        let with_tail_barriers = PhysicalCandidateSpec {
            id: "with_tail_barriers".to_string(),
            dynamic_barriers_per_cta: EventDemand::Exact(64 + 16 * 64),
            ..base_fp.clone()
        };
        let eval_no_tail = evaluate_physical_candidates(&[base_fp], &sm86_fast_s8).unwrap();
        let eval_tail = evaluate_physical_candidates(&[with_tail_barriers], &sm86_fast_s8).unwrap();
        assert_eq!(eval_no_tail.cost.memory_us, eval_tail.cost.memory_us);
        assert!(eval_tail.cost.barrier_us > eval_no_tail.cost.barrier_us);
    }

    #[test]
    fn service_order_inclusive_floor_refuses_counterexample_in_both_orientations() {
        use seismic_operand::{PhysicalService, SampledRate};
        let f16_atom = MatrixAtomSpec::new_dense(
            16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32,
            MatrixAtomScope::Subgroup, Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let spec = super::tests::make_test_spec(
            128, 64.0, 1000.0, 100 * 1024, 255, 65_536, 16, 64,
            SubgroupContract::GuaranteedFixed(32), vec![f16_atom],
            DialectVersionFloor::CudaPtx { sm_arch: 86, ptx_major: 8, ptx_minor: 0 },
            300.0, false,
        );
        let physics = spec
            .calibrate_sampled_fixture(|svc| match svc {
                PhysicalService::VectorF32 => Ok(SampledRate::single(1.0)?.inclusive()),
                PhysicalService::DramRead => SampledRate::single(1.0),
                PhysicalService::Launch => SampledRate::single(3000.0),
                _ => SampledRate::single(1.0),
            })
            .unwrap();
        let (_, mut base) = one_cta_per_sm();
        base.global_bytes = 0;

        // A: fully known inclusive launch (inclusive = 8 us, launch = 3 us, diff = 0 -> 8 us).
        let mut launch_a = base.clone();
        launch_a.id = "inclusive_a".into();
        launch_a.compute = ComputeDemand::vector_fp32(8000.0);

        // B: unmeasured matrix launch (launch = 3 us, diff = 0, unknown matrix).
        // If matrix took 1 us, B = 4 us < A = 8 us, so A is NOT NoSlower than B!
        let mut launch_b = base.clone();
        launch_b.id = "unmeasured_b".into();
        launch_b.compute = ComputeDemand::proposed_matrix(0, 1000.0);

        // C: unmeasured matrix launch with 6 us known differential DRAM overlap
        // (floor = 6 + 3 = 9 us >= A = 8 us for EVERY positive R!).
        let mut launch_c = launch_b.clone();
        launch_c.id = "dominated_c".into();
        launch_c.global_bytes = 6000;

        let eval = |launch: &PhysicalCandidateSpec| {
            let plan = DagPlanCandidate {
                id: launch.id.clone(),
                nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch: launch.clone() }],
                edges: vec![],
                exchanges: vec![],
            };
            evaluate_dag_plan_critical_path(&plan, &physics).unwrap()
        };
        let cost_a = eval(&launch_a);
        let cost_b = eval(&launch_b);
        let cost_c = eval(&launch_c);
        assert_eq!(cost_a.predicted_us(), Ok(8.0));
        assert!(cost_b.predicted_us().is_err());

        // Counterexample refused in BOTH orientations!
        assert!(
            cost_a.order_for_shared_rates(&cost_b).is_none(),
            "known inclusive A (8us) must NOT prove NoSlower over unmeasured B (floor 3us)"
        );
        assert!(
            cost_b.order_for_shared_rates(&cost_a).is_none(),
            "unmeasured B must NOT prove order against known inclusive A (8us)"
        );

        // Tight positive control: A (8us) IS provably NoSlower than C (floor 9us + unknown matrix).
        let proof_ac = cost_a.order_for_shared_rates(&cost_c).expect("A(8us) <= C(>=9us)");
        assert_eq!(proof_ac.order(), ServiceOrder::NoSlower);
        assert_eq!(proof_ac.left().inclusive_us, 8.0);
        let proof_ca = cost_c.order_for_shared_rates(&cost_a).expect("C(>=9us) >= A(8us)");
        assert_eq!(proof_ca.order(), ServiceOrder::NoFaster);

        // Slow serialization invalidates shared-rate proof when another compute bucket is active.
        let mut launch_d = launch_b.clone();
        launch_d.id = "vec_plus_unmeasured_matrix".into();
        launch_d.compute.add_vector_fp32(8000.0);
        let graph = default_resource_graph_for_device(&physics);
        let plan_d = DagPlanCandidate {
            id: "d".into(),
            nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch: launch_d }],
            edges: vec![],
            exchanges: vec![],
        };
        let cost_d_slow = evaluate_dag_at(&plan_d, &physics, &graph, 1, ResponsePoint::Slow).unwrap();
        let cost_b_slow = evaluate_dag_at(
            &DagPlanCandidate {
                id: "b".into(),
                nodes: vec![DagLaunchNode { residency: None, id: "only".into(), launch: launch_b }],
                edges: vec![],
                exchanges: vec![],
            },
            &physics,
            &graph,
            1,
            ResponsePoint::Slow,
        )
        .unwrap();
        assert!(cost_d_slow.order_for_shared_rates(&cost_b_slow).is_none());
    }

    #[test]
    fn same_bucket_inclusive_plus_diff_and_two_inclusive_fast_formation_bounds() {
        use seismic_operand::{PhysicalService, SampledRate};
        let f16_atom = MatrixAtomSpec::new_dense(
            16, 8, 16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32,
            MatrixAtomScope::Subgroup, Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let bf16_atom = MatrixAtomSpec::new_dense(
            16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32,
            MatrixAtomScope::Subgroup, Some(32), MatrixLayoutTransparency::ExplicitLaneMap,
        );
        let spec = super::tests::make_test_spec(
            128, 64.0, 1000.0, 100 * 1024, 255, 65_536, 16, 64,
            SubgroupContract::GuaranteedFixed(32), vec![f16_atom, bf16_atom],
            DialectVersionFloor::CudaPtx { sm_arch: 86, ptx_major: 8, ptx_minor: 0 },
            300.0, false,
        );
        let legal = spec.legal_matrix_atoms();
        let id0 = legal[0].id();
        let id1 = legal[1].id();

        // Case 1 (`mbh5j6` #1): Same-bucket inclusive 8 us + differential 2 us, launch 3 us.
        // `serial_service_us` MUST be 10.0 us (NOT 12.0 us!).
        let physics_mix = spec
            .calibrate_sampled_fixture(|svc| match svc {
                PhysicalService::Matrix(id) if id == id0 => Ok(SampledRate::single(1.0)?.inclusive()),
                PhysicalService::Matrix(id) if id == id1 => SampledRate::single(1.0),
                PhysicalService::Launch => SampledRate::single(3000.0),
                _ => SampledRate::single(1.0),
            })
            .unwrap();
        let graph_mix = default_resource_graph_for_device(&physics_mix);
        let mut mix_demand = ComputeDemand::default_matrix(0, 8000.0);
        mix_demand.add_matrix(MatrixInstruction::default_mode(1), 2000.0);
        let demand = ResourceServiceDemand {
            compute: mix_demand,
            launch_count: 1,
            ..Default::default()
        };
        for point in [ResponsePoint::Fast, ResponsePoint::Nominal, ResponsePoint::Slow] {
            let (cost, load, _) = price_services(
                &demand,
                &physics_mix,
                &graph_mix,
                point,
                LaunchUtilization::unconditioned(&physics_mix),
                ReadPattern::SinglePass,
            )
            .unwrap();
            assert_eq!(cost.total_us, 10.0, "point={point:?}");
            assert_eq!(
                cost.serial_service_us, 10.0,
                "same-bucket inclusive 8 + diff 2 must not double-count diff in serial_service_us ({point:?}): {cost:?}"
            );
            assert_eq!(load.matrix_fp_us, 10.0, "point={point:?}");
        }

        // Case 2 (`mbh5j6` #2): Two inclusive same-bucket terms (8 us + 5 us), launch 2 us.
        // In `Fast` and `FormationBounds::node`, load.matrix_fp_us MUST be max(8, 5) = 8.0
        // (never double-counting dispatch into a lower bound!), while Nominal/Slow sum to 13.0.
        let physics_two_inc = spec
            .calibrate_sampled_fixture(|svc| match svc {
                PhysicalService::Matrix(id) if id == id0 || id == id1 => {
                    Ok(SampledRate::single(1.0)?.inclusive())
                }
                PhysicalService::Launch => SampledRate::single(2000.0),
                _ => SampledRate::single(1.0),
            })
            .unwrap();
        let graph_two = default_resource_graph_for_device(&physics_two_inc);
        let (_, mut launch) = one_cta_per_sm();
        launch.global_bytes = 0;
        let mut two_inc_compute = ComputeDemand::default_matrix(0, 8000.0);
        two_inc_compute.add_matrix(MatrixInstruction::default_mode(1), 5000.0);
        launch.compute = two_inc_compute;
        let block_threads = launch.block_threads;
        let node = DagLaunchNode {
            id: "two_inc".into(),
            launch,
            residency: Some(FormedKernelResources {
                emission: BarrierEmission::Generated(BarrierSites::default()),
                block_threads,
                registers_per_thread: 32,
                local_bytes_per_thread: 0,
                static_shared_bytes: 0,
                dynamic_shared_bytes: 0,
                max_blocks_per_sm: std::num::NonZeroU32::new(1).unwrap(),
            }),
        };
        let dag = DagPlanCandidate {
            id: "two_inc_dag".into(),
            nodes: vec![node.clone()],
            edges: vec![],
            exchanges: vec![],
        };
        let fast = evaluate_dag_at(&dag, &physics_two_inc, &graph_two, 1, ResponsePoint::Fast).unwrap();
        let nominal = evaluate_dag_at(&dag, &physics_two_inc, &graph_two, 1, ResponsePoint::Nominal).unwrap();
        let slow = evaluate_dag_at(&dag, &physics_two_inc, &graph_two, 1, ResponsePoint::Slow).unwrap();
        assert_eq!(fast.effective_wall_us, 8.0);
        assert_eq!(
            fast.service_load.matrix_fp_us, 8.0,
            "Fast load must not double-count dispatch across two inclusive same-bucket terms: {:?}",
            fast.service_load
        );
        assert_eq!(nominal.effective_wall_us, 13.0);
        assert_eq!(nominal.service_load.matrix_fp_us, 13.0);
        assert_eq!(slow.effective_wall_us, 13.0);
        assert_eq!(slow.service_load.matrix_fp_us, 13.0);

        let bounds = FormationBounds::new(&physics_two_inc, &graph_two, 1);
        let floor = bounds.node(&node);
        let ceiling = bounds.ceiling(&dag).expect("loaded residency gives ceiling");
        assert!(
            floor.lower_us() <= 8.0 + 1e-9,
            "FormationBounds::node must stay <= 8.0 us (not 13.0 us!): {}",
            floor.lower_us()
        );
        assert!(
            floor.lower_us() <= ceiling.upper_us(),
            "FormationBounds lower {} must be <= ceiling {}",
            floor.lower_us(),
            ceiling.upper_us()
        );
    }

    #[test]
    fn amx_fp_and_s8_same_session_vs_distinct_sessions_across_points_and_formation_bounds() {
        use seismic_operand::PhysicalService;
        use seismic_operand::recipe::{ExecutionModeEdge, ExecutionModeKind};

        let mut base = super::tests::make_test_spec(
            16, 1.0, 100.0, 0, 32, 32, 1, 1,
            SubgroupContract::NoSubgroup, vec![],
            DialectVersionFloor::CpuIsa {
                arch: seismic_operand::CpuArchKind::X86_64,
                simd_lanes: 16,
            },
            64.0, true,
        );
        let (id, mut caps, mut limits, dialect, hierarchy) = base.into_parts();
        limits.residency = seismic_operand::ResidencyLimits::Cpu;
        caps.execution_mode_edges = vec![ExecutionModeEdge {
            kind: ExecutionModeKind::TileConfig,
            clobbers_vector_regs: false,
            cluster_shared_unit: false,
            enter_cost_ns: 0,
            exit_cost_ns: 0,
        }];
        let mut amx_fp = MatrixAtomSpec::new_dense(
            16, 16, 32, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32,
            MatrixAtomScope::Thread, None, MatrixLayoutTransparency::ExplicitLaneMap,
        );
        amx_fp.mode_edge_index = Some(0);
        let mut amx_s8 = MatrixAtomSpec::new_dense(
            16, 16, 64, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32,
            MatrixAtomScope::Thread, None, MatrixLayoutTransparency::ExplicitLaneMap,
        );
        amx_s8.mode_edge_index = Some(0);
        caps.matrix_atoms = vec![amx_fp, amx_s8];
        base = DeviceSpec::try_new(id, caps, limits, dialect, hierarchy).unwrap();
        let legal = base.legal_matrix_atoms();
        let id_fp = legal[0].id();
        let id_s8 = legal[1].id();

        // 16 CTAs on 16-core CPU -> worker_efficiency = 1.0.
        // CpuTileSession rate 0.0032 -> 16 / (0.0032 * 1000) = 5.0 us setup per session.
        // Launch = 1000 ns = 1.0 us. FP & S8 rates = 1.0 op/ns.
        let physics = DevicePhysics::test_fixture(&base, |svc| {
            Ok(match svc {
                PhysicalService::Matrix(id) if id == id_fp || id == id_s8 => 1.0,
                PhysicalService::CpuTileSession => 0.0032,
                PhysicalService::Launch => 1000.0,
                _ => 1.0,
            })
        })
        .unwrap();
        let graph = default_resource_graph_for_device(&physics);

        let make_cpu_launch = |name: &str, compute: ComputeDemand| PhysicalCandidateSpec {
            id: name.to_string(),
            block_threads: 1,
            subgroup_width: 1,
            estimated_grid: [16, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 1,
            union_tax_extra_regs: 0,
            compute,
            link_us: 0.0,
            global_bytes: 0,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        // (A) Single launch sharing ONE AMX session across FP (10 us) + S8 (6 us):
        //     Fast/Nominal: max(10, 6) + 5 (1 setup) + 1 (launch) = 16.0 us.
        //     Slow: 10 + 6 + 5 (1 setup, NEVER 2 * 5!) + 1 (launch) = 22.0 us.
        let mut fused_compute = ComputeDemand::default_matrix(0, 10_000.0);
        fused_compute.add_matrix(MatrixInstruction::default_mode(1), 6_000.0);
        let fused_node = DagLaunchNode {
            id: "amx_fused_fp_s8".into(),
            launch: make_cpu_launch("amx_fused_fp_s8", fused_compute),
            residency: None,
        };
        let fused_dag = DagPlanCandidate {
            id: "fused".into(),
            nodes: vec![fused_node.clone()],
            edges: vec![],
            exchanges: vec![],
        };
        let fused_fast = evaluate_dag_at(&fused_dag, &physics, &graph, 1, ResponsePoint::Fast).unwrap();
        let fused_nom = evaluate_dag_at(&fused_dag, &physics, &graph, 1, ResponsePoint::Nominal).unwrap();
        let fused_slow = evaluate_dag_at(&fused_dag, &physics, &graph, 1, ResponsePoint::Slow).unwrap();
        assert_eq!(fused_fast.effective_wall_us, 16.0);
        assert_eq!(fused_nom.effective_wall_us, 16.0);
        assert_eq!(
            fused_slow.effective_wall_us, 22.0,
            "Slow simultaneous FP + S8 AMX must bill tile_session setup ONCE (22 us, not 27 us!): {fused_slow:?}"
        );
        assert_eq!(fused_nom.node_costs[0].total_service_us, 22.0);
        assert_eq!(fused_slow.node_costs[0].total_service_us, 22.0);
        assert_eq!(fused_fast.service_load.matrix_fp_us, 15.0);
        assert_eq!(fused_fast.service_load.matrix_s8_us, 11.0);

        // (B) Two distinct launches (2 separate AMX sessions, serial dependency):
        //     Launch 0 (FP): 10 + 5 + 1 = 16.0 us
        //     Launch 1 (S8):  6 + 5 + 1 = 12.0 us
        //     Fast = Nominal = Slow = 28.0 us (2 * setup + 2 * launch).
        let split_fp = DagLaunchNode {
            id: "amx_fp".into(),
            launch: make_cpu_launch("amx_fp", ComputeDemand::default_matrix(0, 10_000.0)),
            residency: None,
        };
        let split_s8 = DagLaunchNode {
            id: "amx_s8".into(),
            launch: make_cpu_launch("amx_s8", ComputeDemand::default_matrix(1, 6_000.0)),
            residency: None,
        };
        let split_dag = DagPlanCandidate {
            id: "split".into(),
            nodes: vec![split_fp.clone(), split_s8.clone()],
            edges: vec![DagMaterializationEdge {
                from: 0,
                to: 1,
                traffic: TransferBytes::default(),
                prerequisite: TransferBytes::default(),
                scope: MaterializationScope::Declared,
                origin: TransferOrigin::Sender,
            }],
            exchanges: vec![],
        };
        let split_fast = evaluate_dag_at(&split_dag, &physics, &graph, 1, ResponsePoint::Fast).unwrap();
        let split_nom = evaluate_dag_at(&split_dag, &physics, &graph, 1, ResponsePoint::Nominal).unwrap();
        let split_slow = evaluate_dag_at(&split_dag, &physics, &graph, 1, ResponsePoint::Slow).unwrap();
        assert_eq!(split_fast.effective_wall_us, 28.0);
        assert_eq!(split_nom.effective_wall_us, 28.0);
        assert_eq!(split_slow.effective_wall_us, 28.0);
        assert!(fused_slow.effective_wall_us < split_slow.effective_wall_us);

        // FormationBounds checks via `priced_group` (valid on both CPU and GPU) plus
        // sound monotonicity: `fused_floor <= fused_fast <= fused_nom <= fused_slow < split_floor <= split_fast`.
        let bounds = FormationBounds::new(&physics, &graph, 1);
        let fused_floor = bounds.priced_group(&fused_fast);
        assert!(fused_floor.lower_us() <= fused_fast.effective_wall_us + 1e-9);
        assert!(fused_floor.lower_us() <= fused_slow.effective_wall_us);
        assert!((fused_floor.lower_us() - 16.0).abs() < 1e-6);

        let split_floor = bounds.priced_group(&split_fast);
        assert!(split_floor.lower_us() <= split_fast.effective_wall_us + 1e-9);
        assert!((split_floor.lower_us() - 28.0).abs() < 1e-6);
        assert!(fused_floor.lower_us() < split_floor.lower_us());
    }

    #[test]
    fn price_launch_direct_matches_price_candidates_bit_for_bit() {
        use crate::test_devices::{build_device_physics, TestDeviceParams};
        use seismic_operand::{
            CpuArchKind, DialectVersionFloor, MemoryBackingKind,
        };

        let cuda_physics = build_device_physics(TestDeviceParams {
            name: "cuda-sm120".into(),
            dialect_floor: DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            wg_backing: MemoryBackingKind::Dedicated,
            ..Default::default()
        });
        let metal_physics = build_device_physics(TestDeviceParams {
            name: "metal-apple10".into(),
            dialect_floor: DialectVersionFloor::MetalMsl {
                gpu_family: 10,
                msl_major: 4,
                msl_minor: 0,
            },
            max_smem_bytes_per_cta: 32 * 1024,
            max_smem_bytes_per_sm: 32 * 1024,
            max_regs_per_thread: 128,
            wg_backing: MemoryBackingKind::SharedCapacity,
            ..Default::default()
        });
        let cpu_physics = build_device_physics(TestDeviceParams {
            name: "cpu-aarch64".into(),
            dialect_floor: DialectVersionFloor::CpuIsa {
                simd_lanes: 4,
                arch: CpuArchKind::Aarch64,
            },
            subgroup_sizes: [1, 1],
            max_threads_per_cta: 64,
            max_ctas_per_sm: 1,
            max_warps_per_sm: 1,
            max_smem_bytes_per_cta: 0,
            max_smem_bytes_per_sm: 0,
            max_regs_per_thread: 64,
            max_regs_per_sm: 256,
            reg_alloc_granularity: 1,
            num_sms: 16,
            l2_bytes: 0,
            ..Default::default()
        });

        let base_gpu_single = PhysicalCandidateSpec {
            id: "gpu_single".into(),
            block_threads: 128,
            subgroup_width: 32,
            estimated_grid: [32, 4, 8],
            smem_bytes: 4096,
            regs_per_thread: 48,
            union_tax_extra_regs: 8,
            compute: ComputeDemand::vector_fp32(1.5e9),
            link_us: 0.0,
            global_bytes: 16 * 1024 * 1024,
            l2_bytes: 512 * 1024,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand {
                cta_folds: 256,
                subgroup_barriers: EventDemand::Exact(4),
                global_load_sector_bytes: EventDemand::Exact(16 * 1024 * 1024),
                ..Default::default()
            },
            workgroup_traffic: Some(WorkgroupTraffic::Launch {
                read_bytes: 1024 * 1024,
                write_bytes: 512 * 1024,
            }),
            dynamic_barriers_per_cta: EventDemand::Exact(2),
            launch_count: 1,
        };
        let mut base_gpu_repeated = base_gpu_single.clone();
        base_gpu_repeated.id = "gpu_repeated".into();
        base_gpu_repeated.repeated_read_bytes = 4 * 1024 * 1024;
        base_gpu_repeated.instruction_demand.possible_reuse_bytes = 2 * 1024 * 1024;

        let loaded_res = FormedKernelResources {
            emission: BarrierEmission::Generated(BarrierSites {
                workgroup: 2,
                subgroup: 4,
                async_wait: 0,
            }),
            block_threads: 128,
            registers_per_thread: 44,
            local_bytes_per_thread: 0,
            static_shared_bytes: 4096,
            dynamic_shared_bytes: 0,
            max_blocks_per_sm: std::num::NonZeroU32::new(4).unwrap(),
        };

        let assert_breakdown_bits_eq = |a: &CandidateCostBreakdown, b: &CandidateCostBreakdown| {
            assert_eq!(a.effective_regs_per_thread, b.effective_regs_per_thread);
            assert_eq!(a.capacity, b.capacity);
            assert_eq!(a.compute_us.to_bits(), b.compute_us.to_bits());
            assert_eq!(a.memory_us.to_bits(), b.memory_us.to_bits());
            assert_eq!(a.link_us.to_bits(), b.link_us.to_bits());
            assert_eq!(a.barrier_us.to_bits(), b.barrier_us.to_bits());
            assert_eq!(a.launch_us.to_bits(), b.launch_us.to_bits());
            assert_eq!(a.inclusive_window_us.to_bits(), b.inclusive_window_us.to_bits());
            assert_eq!(a.incremental_path_us.to_bits(), b.incremental_path_us.to_bits());
            assert_eq!(
                a.predicted_critical_path_us.to_bits(),
                b.predicted_critical_path_us.to_bits()
            );
            assert_eq!(a.total_service_us.to_bits(), b.total_service_us.to_bits());
            assert_eq!(a.projected_traffic, b.projected_traffic);
            assert_eq!(a.service_load, b.service_load);
            assert_eq!(a.expression, b.expression);
        };

        for physics in [&cuda_physics, &metal_physics] {
            let graph = default_resource_graph_for_device(physics);
            let mut prices = LaunchPrices::new(physics, &graph, 1);
            let ctx = prices.context().unwrap().clone();
            for spec in [&base_gpu_single, &base_gpu_repeated] {
                for residency in [None, Some(loaded_res)] {
                    let inv = ctx.check_family_invariants(spec, residency).unwrap();
                    let evidence = residency.map_or(RegisterSource::Projected, RegisterSource::Loaded);
                    let via_launch_prices = prices
                        .launch(&DagLaunchNode {
                            id: spec.id.clone(),
                            launch: spec.clone(),
                            residency,
                        })
                        .unwrap();
                    for point in [ResponsePoint::Nominal, ResponsePoint::Fast, ResponsePoint::Slow] {
                        let direct = ctx.price_launch_direct(&inv, spec, residency, point).unwrap();
                        let legacy = price_candidates(
                            std::slice::from_ref(spec),
                            physics,
                            &graph,
                            evidence,
                            1,
                            point,
                        )
                        .unwrap()
                        .cost;
                        assert_breakdown_bits_eq(&direct, &legacy);
                        if matches!(point, ResponsePoint::Nominal) {
                            assert_breakdown_bits_eq(&direct, &via_launch_prices);
                        }
                    }
                }
            }
        }

        // CPU single-pass + repeated-read parity across all three ResponsePoints.
        let cpu_graph = default_resource_graph_for_device(&cpu_physics);
        let cpu_ctx = PrecomputedLaunchContext::new(&cpu_physics, &cpu_graph, 1).unwrap();
        let cpu_single = PhysicalCandidateSpec {
            id: "cpu_single".into(),
            block_threads: 6,
            subgroup_width: 1,
            estimated_grid: [32, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 16,
            union_tax_extra_regs: 0,
            compute: ComputeDemand::vector_fp32(2.0e6),
            link_us: 0.0,
            global_bytes: 4 * 1024 * 1024,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: InstructionDemand::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        let mut cpu_repeated = cpu_single.clone();
        cpu_repeated.id = "cpu_repeated".into();
        cpu_repeated.repeated_read_bytes = 512 * 1024;
        for spec in [&cpu_single, &cpu_repeated] {
            let inv = cpu_ctx.check_family_invariants(spec, None).unwrap();
            for point in [ResponsePoint::Nominal, ResponsePoint::Fast, ResponsePoint::Slow] {
                let direct = cpu_ctx.price_launch_direct(&inv, spec, None, point).unwrap();
                let legacy = price_candidates(
                    std::slice::from_ref(spec),
                    &cpu_physics,
                    &cpu_graph,
                    RegisterSource::Projected,
                    1,
                    point,
                )
                .unwrap()
                .cost;
                assert_breakdown_bits_eq(&direct, &legacy);
            }
        }
    }
}
