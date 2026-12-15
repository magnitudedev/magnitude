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

/// Value emitted during strictly 64-bit symbolic [`AddrExpr64`] lowering.
///
/// Tracks compile-time constants (`Const`) and values proven to fit in `u32`
/// (`U32`) so small shifts/masks stay lean while every addition, multiplication,
/// alignment, and stride product promotes to full 64-bit `U64` with zero `u32`
/// narrowing.
pub(super) enum SimtVal64<B: SimtBuilder> {
    Const(u64),
    U32(B::U32),
    U64(B::U64),
}

impl<B: SimtBuilder> Clone for SimtVal64<B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: SimtBuilder> Copy for SimtVal64<B> {}

impl<B: SimtBuilder> SimtVal64<B> {
    pub(super) fn into_u64(self, b: &B) -> B::U64 {
        match self {
            Self::Const(v) => b.const_u64(v),
            Self::U32(v) => b.cvt_u32_to_u64(v),
            Self::U64(v) => v,
        }
    }

    pub(super) fn low_u32(self, b: &B) -> B::U32 {
        match self {
            Self::Const(v) => b.const_u32(v as u32),
            Self::U32(v) => v,
            Self::U64(v) => b.cvt_u64_to_u32(v),
        }
    }

    pub(super) fn is_const_zero(self) -> bool {
        matches!(self, Self::Const(0))
    }
}

/// Runtime parameter bindings for lowering an [`AddrExpr64`] into [`SimtBuilder`] IR.
pub(super) struct SimtAddrEnv<B: SimtBuilder> {
    k: Option<SimtVal64<B>>,
    n: Option<SimtVal64<B>>,
    batch: Option<SimtVal64<B>>,
    row: Option<SimtVal64<B>>,
    k_group: Option<SimtVal64<B>>,
    col_k: Option<SimtVal64<B>>,
    lane: Option<SimtVal64<B>>,
}

impl<B: SimtBuilder> SimtAddrEnv<B> {
    pub(super) fn new() -> Self {
        Self {
            k: None,
            n: None,
            batch: None,
            row: None,
            k_group: None,
            col_k: None,
            lane: None,
        }
    }

    pub(super) fn with_k(mut self, k: SimtVal64<B>) -> Self {
        self.k = Some(k);
        self
    }

    pub(super) fn with_n(mut self, n: SimtVal64<B>) -> Self {
        self.n = Some(n);
        self
    }

    pub(super) fn with_batch(mut self, batch: SimtVal64<B>) -> Self {
        self.batch = Some(batch);
        self
    }

    pub(super) fn with_row(mut self, row: SimtVal64<B>) -> Self {
        self.row = Some(row);
        self
    }

    pub(super) fn with_k_group(mut self, k_group: SimtVal64<B>) -> Self {
        self.k_group = Some(k_group);
        self
    }

    pub(super) fn with_col_k(mut self, col_k: SimtVal64<B>) -> Self {
        self.col_k = Some(col_k);
        self
    }

    fn get(&self, p: AddrParam) -> Option<SimtVal64<B>> {
        match p {
            AddrParam::K => self.k,
            AddrParam::N => self.n,
            AddrParam::Batch => self.batch,
            AddrParam::Row => self.row,
            AddrParam::KGroup => self.k_group,
            AddrParam::ColK => self.col_k,
            AddrParam::Lane => self.lane,
        }
    }
}

/// Shift a `u32` left by 32 bits into `u64` without narrowing (`hi * 2^31 + hi * 2^31`).
pub(super) fn shl32_u32_to_u64<B: SimtBuilder>(b: &B, hi: B::U32) -> B::U64 {
    let half = b.mul_wide_u32(hi, b.const_u32(0x8000_0000));
    b.add_base_u64(half, half)
}

/// Exact 64-bit unsigned subtraction (`lhs - rhs`).
pub(super) fn sub_u64_exact<B: SimtBuilder>(b: &B, lhs: B::U64, rhs: B::U64) -> B::U64 {
    b.sub_u64(lhs, rhs)
}

/// Exact 64-bit unsigned multiplication (`lhs * rhs mod 2^64`).
pub(super) fn mul_u64_exact<B: SimtBuilder>(b: &B, lhs: B::U64, rhs: B::U64) -> B::U64 {
    b.mul_u64(lhs, rhs)
}

/// Exact 64-bit unsigned multiplication of a `U64` by a `U32` (`lhs * rhs`).
pub(super) fn mul_u64_by_u32_exact<B: SimtBuilder>(b: &B, lhs: B::U64, rhs: B::U32) -> B::U64 {
    b.mul_u64(lhs, b.cvt_u32_to_u64(rhs))
}

pub(super) fn add_simt64<B: SimtBuilder>(
    b: &B,
    lhs: SimtVal64<B>,
    rhs: SimtVal64<B>,
) -> Result<SimtVal64<B>, String> {
    match (lhs, rhs) {
        (SimtVal64::Const(x), SimtVal64::Const(y)) => x
            .checked_add(y)
            .map(SimtVal64::Const)
            .ok_or_else(|| format!("AddrExpr64 u64 add overflow: {x} + {y}")),
        (SimtVal64::Const(0), other) | (other, SimtVal64::Const(0)) => Ok(other),
        (l, r) => Ok(SimtVal64::U64(b.add_base_u64(l.into_u64(b), r.into_u64(b)))),
    }
}

pub(super) fn mul_simt64<B: SimtBuilder>(
    b: &B,
    lhs: SimtVal64<B>,
    rhs: SimtVal64<B>,
) -> Result<SimtVal64<B>, String> {
    match (lhs, rhs) {
        (SimtVal64::Const(x), SimtVal64::Const(y)) => x
            .checked_mul(y)
            .map(SimtVal64::Const)
            .ok_or_else(|| format!("AddrExpr64 u64 mul overflow: {x} * {y}")),
        (SimtVal64::Const(0), _) | (_, SimtVal64::Const(0)) => Ok(SimtVal64::Const(0)),
        (SimtVal64::Const(1), other) | (other, SimtVal64::Const(1)) => Ok(other),
        (SimtVal64::U32(x), SimtVal64::U32(y)) => Ok(SimtVal64::U64(b.mul_wide_u32(x, y))),
        (SimtVal64::U32(x), SimtVal64::Const(c)) | (SimtVal64::Const(c), SimtVal64::U32(x)) => {
            if let Ok(c32) = u32::try_from(c) {
                Ok(SimtVal64::U64(b.mul_wide_u32(x, b.const_u32(c32))))
            } else {
                Ok(SimtVal64::U64(mul_u64_by_u32_exact(b, b.const_u64(c), x)))
            }
        }
        (SimtVal64::U64(x), SimtVal64::U32(y)) | (SimtVal64::U32(y), SimtVal64::U64(x)) => {
            Ok(SimtVal64::U64(mul_u64_by_u32_exact(b, x, y)))
        }
        (SimtVal64::U64(x), SimtVal64::Const(c)) | (SimtVal64::Const(c), SimtVal64::U64(x)) => {
            if let Ok(c32) = u32::try_from(c) {
                Ok(SimtVal64::U64(mul_u64_by_u32_exact(b, x, b.const_u32(c32))))
            } else {
                Ok(SimtVal64::U64(mul_u64_exact(b, x, b.const_u64(c))))
            }
        }
        (SimtVal64::U64(x), SimtVal64::U64(y)) => Ok(SimtVal64::U64(mul_u64_exact(b, x, y))),
    }
}

/// Lower a canonical 64-bit [`AddrExpr64`] from `seismic-operand` into [`SimtBuilder`] IR
/// with zero `u32` narrowing on strides, tile offsets, or matrix footprints.
pub(super) fn eval_addr_expr64<B: SimtBuilder>(
    b: &B,
    expr: &AddrExpr64,
    env: &SimtAddrEnv<B>,
) -> Result<SimtVal64<B>, String> {
    match expr {
        AddrExpr64::Const(v) => Ok(SimtVal64::Const(*v)),
        AddrExpr64::Param(p) => env
            .get(*p)
            .ok_or_else(|| format!("unbound AddrParam::{p:?} during SIMT address lowering")),
        AddrExpr64::Add(a, c) => {
            let l = eval_addr_expr64(b, a, env)?;
            let r = eval_addr_expr64(b, c, env)?;
            add_simt64(b, l, r)
        }
        AddrExpr64::Sub(a, c) => {
            let l = eval_addr_expr64(b, a, env)?;
            let r = eval_addr_expr64(b, c, env)?;
            match (l, r) {
                (SimtVal64::Const(x), SimtVal64::Const(y)) => x
                    .checked_sub(y)
                    .map(SimtVal64::Const)
                    .ok_or_else(|| format!("AddrExpr64 u64 sub underflow: {x} - {y}")),
                (lhs, SimtVal64::Const(0)) => Ok(lhs),
                (SimtVal64::U32(x), SimtVal64::U32(y)) => Ok(SimtVal64::U32(b.sub_u32(x, y))),
                (SimtVal64::U32(x), SimtVal64::Const(y)) if y <= u64::from(u32::MAX) => {
                    Ok(SimtVal64::U32(b.sub_u32(x, b.const_u32(y as u32))))
                }
                (SimtVal64::Const(x), SimtVal64::U32(y)) if x <= u64::from(u32::MAX) => {
                    Ok(SimtVal64::U32(b.sub_u32(b.const_u32(x as u32), y)))
                }
                (lhs, rhs) => Ok(SimtVal64::U64(sub_u64_exact(
                    b,
                    lhs.into_u64(b),
                    rhs.into_u64(b),
                ))),
            }
        }
        AddrExpr64::Mul(a, c) => {
            let l = eval_addr_expr64(b, a, env)?;
            let r = eval_addr_expr64(b, c, env)?;
            mul_simt64(b, l, r)
        }
        AddrExpr64::Div(a, c) => {
            let l = eval_addr_expr64(b, a, env)?;
            let r = eval_addr_expr64(b, c, env)?;
            match (l, r) {
                (SimtVal64::Const(x), SimtVal64::Const(y)) => {
                    if y == 0 {
                        return Err(format!("AddrExpr64 division by zero: {x} / 0"));
                    }
                    Ok(SimtVal64::Const(x / y))
                }
                (lhs, SimtVal64::Const(1)) => Ok(lhs),
                (SimtVal64::U32(x), SimtVal64::Const(y))
                    if y.is_power_of_two() && y <= u64::from(u32::MAX) =>
                {
                    Ok(SimtVal64::U32(b.shr_u32(x, b.const_u32(y.trailing_zeros()))))
                }
                (SimtVal64::U64(x), SimtVal64::Const(y)) if y.is_power_of_two() => {
                    Ok(SimtVal64::U64(b.shr_u64(x, b.const_u32(y.trailing_zeros()))))
                }
                (SimtVal64::U32(x), SimtVal64::Const(y)) if y > 0 && y <= u64::from(u32::MAX) => {
                    Ok(SimtVal64::U32(b.div_u32(x, b.const_u32(y as u32))))
                }
                (SimtVal64::U32(x), SimtVal64::U32(y)) => Ok(SimtVal64::U32(b.div_u32(x, y))),
                (lhs, rhs) => Ok(SimtVal64::U64(b.div_u64(lhs.into_u64(b), rhs.into_u64(b)))),
            }
        }
        AddrExpr64::Rem(a, c) => {
            let l = eval_addr_expr64(b, a, env)?;
            let r = eval_addr_expr64(b, c, env)?;
            match (l, r) {
                (SimtVal64::Const(x), SimtVal64::Const(y)) => {
                    if y == 0 {
                        return Err(format!("AddrExpr64 remainder by zero: {x} % 0"));
                    }
                    Ok(SimtVal64::Const(x % y))
                }
                (_, SimtVal64::Const(1)) => Ok(SimtVal64::Const(0)),
                (lhs, SimtVal64::Const(y))
                    if y.is_power_of_two() && y <= u64::from(u32::MAX) =>
                {
                    Ok(SimtVal64::U32(b.and_u32(
                        lhs.low_u32(b),
                        b.const_u32((y - 1) as u32),
                    )))
                }
                (SimtVal64::U32(x), SimtVal64::U32(y)) => Ok(SimtVal64::U32(b.rem_u32(x, y))),
                (lhs, SimtVal64::Const(y)) if y <= u64::from(u32::MAX) => Ok(SimtVal64::U32(
                    b.rem_u64_u32(lhs.into_u64(b), y as u32),
                )),
                (lhs, rhs) => Ok(SimtVal64::U64(b.rem_u64(lhs.into_u64(b), rhs.into_u64(b)))),
            }
        }
        AddrExpr64::Min(a, c) => {
            let l = eval_addr_expr64(b, a, env)?;
            let r = eval_addr_expr64(b, c, env)?;
            match (l, r) {
                (SimtVal64::Const(x), SimtVal64::Const(y)) => Ok(SimtVal64::Const(x.min(y))),
                (SimtVal64::U32(x), SimtVal64::U32(y)) => {
                    let is_lt = b.cmp_u32(SimtCmp::Lt, x, y);
                    Ok(SimtVal64::U32(b.selp_u32(x, y, is_lt)))
                }
                (SimtVal64::U32(x), SimtVal64::Const(y)) if y <= u64::from(u32::MAX) => {
                    let yc = b.const_u32(y as u32);
                    let is_lt = b.cmp_u32(SimtCmp::Lt, x, yc);
                    Ok(SimtVal64::U32(b.selp_u32(x, yc, is_lt)))
                }
                (SimtVal64::Const(x), SimtVal64::U32(y)) if x <= u64::from(u32::MAX) => {
                    let xc = b.const_u32(x as u32);
                    let is_lt = b.cmp_u32(SimtCmp::Lt, xc, y);
                    Ok(SimtVal64::U32(b.selp_u32(xc, y, is_lt)))
                }
                (lhs, rhs) => {
                    let lu = lhs.into_u64(b);
                    let ru = rhs.into_u64(b);
                    let slot = b.alloc_u64(ru);
                    let is_lt = b.cmp_u64(SimtCmp::Lt, lu, ru);
                    b.if_else(
                        is_lt,
                        |b| {
                            b.assign_u64(slot, lu);
                            Ok(())
                        },
                        |_| Ok(()),
                    )?;
                    Ok(SimtVal64::U64(slot))
                }
            }
        }
        AddrExpr64::AlignUp { value, align } => {
            let v = eval_addr_expr64(b, value, env)?;
            if *align == 0 {
                return Err("AddrExpr64::AlignUp with align == 0".to_string());
            }
            if *align == 1 {
                return Ok(v);
            }
            if let SimtVal64::Const(c) = v {
                return c
                    .checked_next_multiple_of(*align)
                    .map(SimtVal64::Const)
                    .ok_or_else(|| format!("AddrExpr64 align_up overflow: align_up({c}, {align})"));
            }
            let v64 = v.into_u64(b);
            if align.is_power_of_two() && *align <= u64::from(u32::MAX) {
                let a32 = *align as u32;
                let mask = a32 - 1;
                let rem = b.and_u32(b.cvt_u64_to_u32(v64), b.const_u32(mask));
                let pad = b.and_u32(b.sub_u32(b.const_u32(a32), rem), b.const_u32(mask));
                Ok(SimtVal64::U64(b.add_base_u64(v64, b.cvt_u32_to_u64(pad))))
            } else {
                let a64 = b.const_u64(*align);
                let num = b.add_base_u64(v64, b.const_u64(*align - 1));
                let q = b.div_u64(num, a64);
                Ok(SimtVal64::U64(mul_u64_exact(b, q, a64)))
            }
        }
        AddrExpr64::Shl(inner, shift) => {
            let v = eval_addr_expr64(b, inner, env)?;
            if *shift == 0 {
                return Ok(v);
            }
            if *shift >= 64 {
                return Err(format!("AddrExpr64::Shl shift out of range: {shift}"));
            }
            match v {
                SimtVal64::Const(c) => {
                    if (c >> (64 - *shift)) != 0 {
                        return Err(format!("AddrExpr64::Shl overflow: {c} << {shift}"));
                    }
                    Ok(SimtVal64::Const(c << *shift))
                }
                _ if *shift < 32 => mul_simt64(b, v, SimtVal64::Const(1u64 << *shift)),
                _ => {
                    let lo = v.low_u32(b);
                    let hi = if *shift == 32 {
                        lo
                    } else {
                        b.shl_u32(lo, b.const_u32(*shift - 32))
                    };
                    Ok(SimtVal64::U64(shl32_u32_to_u64(b, hi)))
                }
            }
        }
        AddrExpr64::Shr(inner, shift) => {
            let v = eval_addr_expr64(b, inner, env)?;
            if *shift == 0 {
                return Ok(v);
            }
            if *shift >= 64 {
                return Err(format!("AddrExpr64::Shr shift out of range: {shift}"));
            }
            match v {
                SimtVal64::Const(c) => Ok(SimtVal64::Const(c >> *shift)),
                SimtVal64::U32(x) if *shift < 32 => {
                    Ok(SimtVal64::U32(b.shr_u32(x, b.const_u32(*shift))))
                }
                SimtVal64::U32(_) => Ok(SimtVal64::Const(0)),
                SimtVal64::U64(x) => Ok(SimtVal64::U64(b.shr_u64(x, b.const_u32(*shift)))),
            }
        }
    }
}

/// Rebase a 64-bit global base pointer by a 64-bit byte delta, returning `(base64, off32)`
/// with `off32 == 0` for all dynamic offsets (so downstream small intra-block offsets
/// can never overflow `u32`).
pub(super) fn rebase_global_u64<B: SimtBuilder>(b: &B, base: B::U64, delta: SimtVal64<B>) -> (B::U64, B::U32) {
    match delta {
        SimtVal64::Const(0) => (base, b.const_u32(0)),
        SimtVal64::Const(c) if c <= u64::from(u32::MAX / 2) => (base, b.const_u32(c as u32)),
        other => (b.add_base_u64(base, other.into_u64(b)), b.const_u32(0)),
    }
}

/// Resolve a packet-relative byte offset (`ScaleLayout` field) to `(row_plane_idx, byte_in_share)`
/// inside a `PackedRowLayout` via `PackedRowLayout::group_bit`.
pub(super) fn resolve_packed_rows_packet_offset(
    row_layout: &PackedRowLayout,
    pkt_off: u16,
) -> Result<(usize, u32), String> {
    let off_u32 = u32::from(pkt_off);
    let (pkt_idx, pkt_plane) = row_layout
        .packet
        .planes
        .iter()
        .enumerate()
        .find(|(_, p)| off_u32 >= p.offset && off_u32 < p.offset + p.bytes_per_group)
        .ok_or_else(|| format!("packet byte offset {pkt_off} not found in PackedPacketLayout"))?;
    let in_plane = off_u32 - pkt_plane.offset;
    let (row_plane_idx, share_bit) = row_layout.group_bit(pkt_idx, in_plane * 8);
    if share_bit % 8 != 0 {
        return Err(format!(
            "packet byte offset {pkt_off} mapped to non-byte-aligned share bit {share_bit}"
        ));
    }
    Ok((row_plane_idx, share_bit / 8))
}

pub(super) fn load_table_entry_u64<B: SimtBuilder>(b: &B, table_base: B::U64, idx: B::U32) -> B::U64 {
    let entry_off = b.mul_u32(idx, b.const_u32(8));
    let lo = b.ld_global_u32(table_base, entry_off, false);
    let hi = b.ld_global_u32(table_base, b.add_u32(entry_off, b.const_u32(4)), false);
    let half_shift = b.mul_wide_u32(hi, b.const_u32(0x8000_0000));
    let hi64 = b.add_base_u64(half_shift, half_shift);
    b.add_base_u64(hi64, b.cvt_u32_to_u64(lo))
}

/// Resolve `(slab_base, local_row)` for a slab-backed tensor access at `row_expr`.
///
/// Shares both:
/// - `(slab_rows_word, row_key) -> (slab_idx, local_row)` via `slab_div_cache` across all
///   slab tensors sharing the same `(row_key, slab_rows_word)` (one `div.u32` per row), and
/// - `(tensor, row_key) -> (slab_base, local_row)` via `slab_row_cache` across repeated
///   accesses to the same tensor row (one 64-bit slab pointer load per tensor per row).
pub(super) fn resolve_slab_row<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    row_expr: &PureExpr,
    env: &LowerEnv<'_, B>,
) -> Result<(B::U64, B::U32), String> {
    let Some(&slab_rows_word) = env.ctx.abi.slab_rows_words.get(&tensor) else {
        return Err(format!(
            "slab-backed tensor {tensor:?} missing slab_rows ABI word"
        ));
    };
    let row_key = match row_expr {
        PureExpr::Axis(ax) => Some(SlabRowKey::Axis(*ax)),
        PureExpr::Val(vid) => Some(SlabRowKey::Val(*vid)),
        _ => None,
    };
    if let Some(rk) = row_key {
        if let Some(hit) = env.state.borrow().slab_row_cache.get(&(tensor, rk)).copied() {
            return Ok(hit);
        }
        // Only reuse `slab_div_cache` when a dominating `slab_row_cache` entry for the
        // same `(slab_rows_word, rk)` is live in the current scope, guaranteeing strict
        // SSA dominance even across callers that only snapshot `slab_row_cache`.
        let div_hit = {
            let st = env.state.borrow();
            let has_live_row = st.slab_row_cache.keys().any(|(tid, other_rk)| {
                *other_rk == rk && env.ctx.abi.slab_rows_words.get(tid) == Some(&slab_rows_word)
            });
            if has_live_row {
                st.slab_div_cache.get(&(slab_rows_word, rk)).copied()
            } else {
                None
            }
        };
        let (slab_idx, local_row) = if let Some(hit) = div_hit {
            hit
        } else {
            let outer_row = eval_pure_expr_u32(b, row_expr, env)?;
            let slab_rows = b.load_param_u32(slab_rows_word);
            let slab_idx = b.div_u32(outer_row, slab_rows);
            let local_row = b.sub_u32(outer_row, b.mul_u32(slab_idx, slab_rows));
            env.state
                .borrow_mut()
                .slab_div_cache
                .insert((slab_rows_word, rk), (slab_idx, local_row));
            (slab_idx, local_row)
        };
        let table_base = env.buf_base(b, tensor)?;
        let slab_base = load_table_entry_u64(b, table_base, slab_idx);
        env.state
            .borrow_mut()
            .slab_row_cache
            .insert((tensor, rk), (slab_base, local_row));
        Ok((slab_base, local_row))
    } else {
        let table_base = env.buf_base(b, tensor)?;
        let outer_row = eval_pure_expr_u32(b, row_expr, env)?;
        let slab_rows = b.load_param_u32(slab_rows_word);
        let slab_idx = b.div_u32(outer_row, slab_rows);
        let local_row = b.sub_u32(outer_row, b.mul_u32(slab_idx, slab_rows));
        let slab_base = load_table_entry_u64(b, table_base, slab_idx);
        Ok((slab_base, local_row))
    }
}

pub(super) fn resolve_tensor_access<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    env: &LowerEnv<'_, B>,
) -> Result<(B::U64, B::U32), String> {
    if env.ctx.abi.slab_tensors.contains(&tensor) || env.ctx.abi.slab_rows_words.contains_key(&tensor) {
        if indices.is_empty() {
            return Err(format!(
                "slab-backed tensor {tensor:?} accessed with empty index list"
            ));
        }
        let (slab_base, local_row) = resolve_slab_row(b, tensor, &indices[0], env)?;
        let eb = env.ctx.elem_bytes(tensor)?;
        let row_byte_off = match eval_tensor_stride_u64(b, tensor, 0, env)? {
            Some(s) => mul_simt64(
                b,
                mul_simt64(b, SimtVal64::U32(local_row), s)?,
                SimtVal64::Const(u64::from(eb)),
            )?,
            None => mul_simt64(
                b,
                SimtVal64::U32(local_row),
                SimtVal64::Const(u64::from(eb)),
            )?,
        };
        let inner_byte_off = compute_byte_offset_u64_from(b, tensor, &indices[1..], 1, env)?;
        let total_off = add_simt64(b, row_byte_off, inner_byte_off)?;
        Ok((b.add_base_u64(slab_base, total_off.into_u64(b)), b.const_u32(0)))
    } else if env.ctx.abi.record_port_tensors.contains(&tensor) && !indices.is_empty() {
        let table_base = env.buf_base(b, tensor)?;
        let rec_idx = eval_pure_expr_u32(b, &indices[0], env)?;
        let rec_addr = load_table_entry_u64(b, table_base, rec_idx);
        b.mark_ptr_system_coherent(rec_addr);
        let byte_off = compute_byte_offset_u64_from(b, tensor, &indices[1..], 1, env)?;
        Ok((b.add_base_u64(rec_addr, byte_off.into_u64(b)), b.const_u32(0)))
    } else {
        let base = env.buf_base(b, tensor)?;
        let byte_off = compute_byte_offset_u64_from(b, tensor, indices, 0, env)?;
        Ok((b.add_base_u64(base, byte_off.into_u64(b)), b.const_u32(0)))
    }
}

pub(super) fn eval_tensor_stride_u64<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    axis: usize,
    env: &LowerEnv<'_, B>,
) -> Result<Option<SimtVal64<B>>, String> {
    if let Some(&w) = env.ctx.abi.stride_params.get(&(tensor, axis)) {
        return Ok(Some(SimtVal64::U64(b.load_param_u64(w))));
    }
    match env.ctx.abi.tensor_strides.get(&tensor).and_then(|s| s.get(axis)) {
        Some(SymExpr::Const(1)) => Ok(None),
        Some(SymExpr::Const(v)) if *v >= 0 => Ok(Some(SimtVal64::Const(*v as u64))),
        Some(stride) => Ok(Some(SimtVal64::U64(eval_sym_expr_u64(b, stride, env)?))),
        None => Ok(None),
    }
}

pub(super) fn compute_byte_offset_u64_from<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    stride_start: usize,
    env: &LowerEnv<'_, B>,
) -> Result<SimtVal64<B>, String> {
    let elem_bytes = SimtVal64::Const(u64::from(env.ctx.elem_bytes(tensor)?));
    if indices.is_empty() {
        return Ok(SimtVal64::Const(0));
    }
    let mut acc: Option<SimtVal64<B>> = None;
    for (i, idx_expr) in indices.iter().enumerate() {
        let idx_val = SimtVal64::U32(eval_pure_expr_u32(b, idx_expr, env)?);
        let term = match eval_tensor_stride_u64(b, tensor, stride_start + i, env)? {
            Some(s) => mul_simt64(b, idx_val, s)?,
            None => idx_val,
        };
        acc = Some(match acc {
            Some(prev) => add_simt64(b, prev, term)?,
            None => term,
        });
    }
    let linear = acc.unwrap_or(SimtVal64::Const(0));
    mul_simt64(b, linear, elem_bytes)
}

pub(super) fn eval_tensor_stride_u32<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    axis: usize,
    env: &LowerEnv<'_, B>,
) -> Result<Option<B::U32>, String> {
    if let Some(&w) = env.ctx.abi.stride_params.get(&(tensor, axis)) {
        return Ok(Some(b.load_param_u32(w)));
    }
    match env.ctx.abi.tensor_strides.get(&tensor).and_then(|s| s.get(axis)) {
        Some(SymExpr::Const(1)) => Ok(None),
        Some(stride) => Ok(Some(eval_sym_expr_u32(b, stride, env)?)),
        None => Ok(None),
    }
}

pub(super) fn compute_byte_offset_from_elem_bytes<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    stride_start: usize,
    elem_bytes: u32,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    if indices.is_empty() {
        return Ok(b.const_u32(0));
    }
    let mut acc: Option<B::U32> = None;
    for (i, idx_expr) in indices.iter().enumerate() {
        let idx_val = eval_pure_expr_u32(b, idx_expr, env)?;
        let term = match eval_tensor_stride_u32(b, tensor, stride_start + i, env)? {
            Some(s) => b.mul_u32(idx_val, s),
            None => idx_val,
        };
        acc = Some(match acc {
            Some(prev) => b.add_u32(prev, term),
            None => term,
        });
    }
    let linear = acc.unwrap_or_else(|| b.const_u32(0));
    Ok(b.mul_u32(linear, b.const_u32(elem_bytes)))
}

pub(super) fn compute_byte_offset_from<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    stride_start: usize,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    let elem_bytes = env.ctx.elem_bytes(tensor)?;
    compute_byte_offset_from_elem_bytes(b, tensor, indices, stride_start, elem_bytes, env)
}

/// Compute element byte offset in CTA shared memory, using the single-owner
/// compact row-major shared-memory layout
/// ([`seismic_schedule::scratch::compact_shared_slice_layout`] and
/// [`seismic_schedule::scratch::shared_scratch_elem_bytes`], where `DType::Bool`
/// occupies a 4-byte `u32` slot matching `ld_shared_u32`/`st_shared_u32`).
///
/// Shared-memory promoted scratch buffers are compiler-allocated CTA-private
/// buffers, so their physical layout is always compact row-major of their
/// logical slice extents — never inheriting sparse or padded global view strides.
pub(super) fn compute_shared_byte_offset_from<B: SimtBuilder>(
    b: &B,
    tensor: TensorId,
    indices: &[PureExpr],
    stride_start: usize,
    env: &LowerEnv<'_, B>,
) -> Result<B::U32, String> {
    if indices.is_empty() {
        return Ok(b.const_u32(0));
    }
    let elem_bytes = match env.ctx.abi.tensor_dtypes.get(&tensor).copied() {
        Some(dt) => seismic_schedule::scratch::shared_scratch_elem_bytes(dt),
        None => env.ctx.elem_bytes(tensor)?,
    };
    if indices.len() == 1 {
        let idx_val = eval_pure_expr_u32(b, &indices[0], env)?;
        return Ok(b.mul_u32(idx_val, b.const_u32(elem_bytes)));
    }
    let slice_extents = env
        .ctx
        .abi.tensor_extents
        .get(&tensor)
        .and_then(|exts| exts.get(stride_start..stride_start + indices.len()))
        .ok_or_else(|| {
            format!(
                "missing logical slice extents for multi-dimensional shared tensor {tensor:?} \
                 (stride_start={stride_start}, rank={})",
                indices.len()
            )
        })?;
    let mut acc: Option<B::U32> = None;
    if let Some((compact_strides, _)) =
        seismic_schedule::scratch::compact_shared_slice_layout(slice_extents)
    {
        for (idx_expr, stride) in indices.iter().zip(compact_strides.iter().copied()) {
            let idx_val = eval_pure_expr_u32(b, idx_expr, env)?;
            let term = if stride == 1 {
                idx_val
            } else {
                let s_u32 = u32::try_from(stride).map_err(|_| {
                    format!("shared compact stride {stride} for {tensor:?} overflows u32")
                })?;
                b.mul_u32(idx_val, b.const_u32(s_u32))
            };
            acc = Some(match acc {
                Some(prev) => b.add_u32(prev, term),
                None => term,
            });
        }
    } else {
        // Symbolic extent in trailing slice: compute compact row-major suffix
        // strides directly from `slice_extents` (never global `tensor_strides`).
        let mut running_stride: Option<B::U32> = None;
        for i in (0..indices.len()).rev() {
            let idx_val = eval_pure_expr_u32(b, &indices[i], env)?;
            let term = match running_stride {
                Some(s) => b.mul_u32(idx_val, s),
                None => idx_val,
            };
            acc = Some(match acc {
                Some(prev) => b.add_u32(prev, term),
                None => term,
            });
            if i > 0 {
                let ext_val = eval_sym_expr_u32(b, &slice_extents[i], env)?;
                running_stride = Some(match running_stride {
                    Some(prev) => b.mul_u32(prev, ext_val),
                    None => ext_val,
                });
            }
        }
    }
    let linear = acc.unwrap_or_else(|| b.const_u32(0));
    Ok(b.mul_u32(linear, b.const_u32(elem_bytes)))
}

/// Compute linearized 64-bit CTA index `(ctaid_z * gy + ctaid_y) * gx + ctaid_x`
/// without `u32` wraparound, eliding degenerate unit grid dimensions
/// (`SymExpr::Const(1)`).
#[cfg(test)]
pub(super) fn eval_cta_linear_id_u64<B: SimtBuilder>(
    b: &B,
    grid: &[SymExpr; 3],
    env: &LowerEnv<'_, B>,
) -> Result<B::U64, String> {
    eval_cta_linear_id_u64_memo(b, grid, env, None)
}

pub(super) fn eval_cta_linear_id_u64_memo<B: SimtBuilder>(
    b: &B,
    grid: &[SymExpr; 3],
    env: &LowerEnv<'_, B>,
    mut sym64_memo: Option<&mut HashMap<SymExpr, SimtVal64<B>>>,
) -> Result<B::U64, String> {
    let mut id: Option<B::U64> = if matches!(grid[2], SymExpr::Const(1)) {
        None
    } else {
        Some(b.cvt_u32_to_u64(b.ctaid_z()))
    };
    if !matches!(grid[1], SymExpr::Const(1)) {
        let cy = b.cvt_u32_to_u64(b.ctaid_y());
        id = Some(match id {
            Some(prev) => {
                let gy = eval_sym_expr_u64_memo(b, &grid[1], env, sym64_memo.as_deref_mut())?;
                b.add_base_u64(mul_u64_exact(b, prev, gy), cy)
            }
            None => cy,
        });
    }
    let cx = b.cvt_u32_to_u64(b.ctaid_x());
    Ok(match id {
        Some(prev) => {
            let gx = eval_sym_expr_u64_memo(b, &grid[0], env, sym64_memo)?;
            b.add_base_u64(mul_u64_exact(b, prev, gx), cx)
        }
        None => cx,
    })
}

