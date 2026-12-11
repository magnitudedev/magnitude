//! Host-device wait protocol detection, split-phase page prefetch, and
//! protocol program scheduling.

use std::collections::{HashMap, HashSet};

use seismic_lang::intrinsics::AtomicOp;
use seismic_loop_ir::{
    collect_used_vals_in_expr, collect_used_vals_in_region_value, collect_used_vals_in_stmt, Block,
    LoopProgram, PureBinaryOp, PureExpr, ScopeTree, Stmt, StmtId, StorageAccess, TensorDecl,
    TensorId, ValId, WorkDomainId, WorkDomainRecord,
};
use seismic_operand::TargetCapabilities;

use crate::{
    CompiledArtifact, ExecutionMapping, PageProtocolNode, PlanBuilder, PlanOptimality,
    ProtocolNode, SlotRingLayout, StepEdgeKind, StepNodeId, TargetContext,
};

use super::extract::{
    collect_atomic_tensors, collect_atomic_tensors_in_stmt, collect_block_domains, ExtractCtx,
};
use super::launch::{emit_fused_stages, fuse_and_plan_scratch};
use super::{
    push_scheduled_kernel_with_pipeline, ScheduleError, ScheduleProgramOptions,
};

// ============================================================================
// Protocol / Host-Device Wait & Split-Phase Page Prefetch Detection
// ============================================================================

pub(super) struct ProtocolSplit {
    pre_wait_stmts: Vec<(StmtId, Stmt)>,
    wait_domain: WorkDomainId,
    wait_sub_domains: Vec<WorkDomainId>,
    wait_protocol: ProtocolNode,
    post_wait_stmts: Vec<(StmtId, Stmt)>,
    has_device_publish: bool,
    has_slab_pages: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct SlotAccess {
    /// `0` for `SLOT_REQUEST` (`+0` bytes), `1` for `SLOT_ANSWER` (`+8` bytes).
    word: u8,
    /// `None` for literal slot 0 (`slot[0]` / `slot[0, 0]`); `Some(expr)` for a
    /// dynamic ring-slot expression `slot[expr, 0]` on a 2D `[FLIGHT, COLS]` table.
    slot_expr: Option<PureExpr>,
}

/// Classify which word of a 2-word contiguous exchange slot (`u64[>=2]` /
/// `u64[>=1, >=2]` or unpacked `i32[>=4]` / `i32[>=1, >=4]` with `byte_offset == 0`
/// and unit inner stride) a `LoadAcquireU64` addresses:
/// `word = 0` for `SLOT_REQUEST` (`+0` bytes), `word = 1` for `SLOT_ANSWER` (`+8` bytes),
/// or `None` for any strided, shifted, or other layout/address.
fn two_word_slot_word(decl: &TensorDecl, indices: &[PureExpr]) -> Option<SlotAccess> {
    let (ans_col, min_cols) = match decl.view.decoded_dtype {
        seismic_lang::types::DType::U64 => (1u64, 2u64),
        seismic_lang::types::DType::I32 => (2u64, 4u64),
        _ => return None,
    };
    if decl.view.byte_offset.simplify() != seismic_loop_ir::SymExpr::Const(0) {
        return None;
    }
    if decl.view.strides.len() != decl.view.extents.len() {
        return None;
    }
    let as_u64 = |e: &PureExpr| match e {
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(v)) => {
            Some(u64::from(*v))
        }
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::I32(v)) if *v >= 0 => {
            Some(*v as u64)
        }
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U64(v)) => Some(*v),
        _ => None,
    };
    let const_pos = |e: &seismic_loop_ir::SymExpr| match e.simplify() {
        seismic_loop_ir::SymExpr::Const(v) if v > 0 => Some(v as u64),
        _ => None,
    };
    match (
        decl.view.extents.as_slice(),
        decl.view.strides.as_slice(),
        indices,
    ) {
        ([n], [s0], [a])
            if const_pos(n).is_some_and(|n| n >= min_cols) && const_pos(s0) == Some(1) =>
        {
            let word = match as_u64(a) {
                Some(0) => 0,
                Some(v) if v == ans_col => 1,
                _ => return None,
            };
            Some(SlotAccess {
                word,
                slot_expr: None,
            })
        }
        ([r, c], [_s0, s1], [a, b])
            if const_pos(r).is_some_and(|r| r >= 1)
                && const_pos(c).is_some_and(|c| c >= min_cols)
                && const_pos(s1) == Some(1) =>
        {
            let word = match as_u64(b) {
                Some(0) => 0,
                Some(v) if v == ans_col => 1,
                _ => return None,
            };
            let slot_expr = if as_u64(a) == Some(0) {
                None
            } else {
                Some(a.clone())
            };
            Some(SlotAccess { word, slot_expr })
        }
        _ => None,
    }
}

/// Check whether `expr` computes `stamp % flight_slots` (allowing width-invariant
/// casts, power-of-two bitmask `stamp & (flight_slots - 1)`, or an unsigned
/// `Stmt::DivRem(Rem)` binding).
///
/// Narrowing casts on `stamp` before `% flight_slots` (e.g. `u32(q) % 3`) are
/// preserved/rejected unless `flight_slots` divides `2^32` (i.e. power-of-two),
/// and signed narrowing casts (`i32(q)`) are never stripped before `%`.
fn is_flight_slot_expr_for(
    expr: &PureExpr,
    stamp: &PureExpr,
    flight_slots: u32,
    rem_bindings: &HashMap<ValId, (seismic_lang::types::DType, &PureExpr, &PureExpr)>,
) -> bool {
    use seismic_lang::types::DType;

    // Strip casts around the *result* of `% flight_slots` / `& (flight_slots - 1)`,
    // which is always in `0..flight_slots`.
    fn strip_result_cast(mut e: &PureExpr, flight_slots: u32) -> &PureExpr {
        while let PureExpr::Cast { arg, to, .. } = e {
            let lossless = match to {
                DType::U64 | DType::U32 => true,
                DType::I32 => flight_slots <= i32::MAX as u32,
                _ => false,
            };
            if lossless {
                e = arg;
            } else {
                break;
            }
        }
        e
    }

    // Strip casts on an unsigned dividend/operand ONLY when value-preserving
    // modulo `flight_slots`.
    fn strip_operand_cast(
        mut e: &PureExpr,
        allow_u32_truncation: bool,
        allow_i32_mask: bool,
    ) -> &PureExpr {
        while let PureExpr::Cast { arg, from, to } = e {
            let invariant = match (from, to) {
                (DType::U64, DType::U64) | (DType::U32, DType::U32) => true,
                (DType::U32, DType::U64) => true,
                (DType::U64, DType::U32) => allow_u32_truncation,
                (DType::U64 | DType::U32, DType::I32) => allow_i32_mask,
                _ => false,
            };
            if invariant {
                e = arg;
            } else {
                break;
            }
        }
        e
    }

    let as_u64 = |e: &PureExpr| -> Option<u64> {
        let mut cur = e;
        while let PureExpr::Cast { arg, from, to } = cur {
            if matches!(
                (from, to),
                (DType::U64 | DType::U32 | DType::I32, DType::U64 | DType::U32 | DType::I32)
            ) {
                cur = arg;
            } else {
                break;
            }
        }
        match cur {
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U32(v)) => {
                Some(u64::from(*v))
            }
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::I32(v)) if *v >= 0 => {
                Some(*v as u64)
            }
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U64(v)) => Some(*v),
            _ => None,
        }
    };

    let pow2 = flight_slots.is_power_of_two();
    let inner = strip_result_cast(expr, flight_slots);
    match inner {
        PureExpr::Val(v) => rem_bindings.get(v).is_some_and(|&(rem_ty, lhs, rhs)| {
            // Signed remainder can be negative; require unsigned remainder.
            if !matches!(rem_ty, DType::U64 | DType::U32) {
                return false;
            }
            // A 32-bit remainder on a 64-bit stamp is only width-invariant when
            // `flight_slots` divides `2^32` (power-of-two).
            let allow_trunc = pow2;
            strip_operand_cast(lhs, allow_trunc, false)
                == strip_operand_cast(stamp, allow_trunc, false)
                && as_u64(rhs) == Some(u64::from(flight_slots))
        }),
        PureExpr::Binary {
            op: PureBinaryOp::BitAnd,
            lhs,
            rhs,
            ..
        } if pow2 => {
            let mask = u64::from(flight_slots - 1);
            let allow_i32_mask = flight_slots <= 0x8000_0000;
            let s = strip_operand_cast(stamp, true, allow_i32_mask);
            (strip_operand_cast(lhs, true, allow_i32_mask) == s && as_u64(rhs) == Some(mask))
                || (strip_operand_cast(rhs, true, allow_i32_mask) == s
                    && as_u64(lhs) == Some(mask))
        }
        _ => false,
    }
}

fn is_fail_sentinel_for(expr: &PureExpr, stamp: &PureExpr) -> bool {
    const FAIL_BIT: u64 = 1u64 << 63;
    let is_fail_bit = |e: &PureExpr| {
        matches!(
            e,
            PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U64(v))
                if *v == FAIL_BIT
        )
    };
    if let (
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U64(ev)),
        PureExpr::Const(seismic_lang::reference_math::ReferenceScalar::U64(sv)),
    ) = (expr, stamp)
    {
        return *ev == (*sv | FAIL_BIT);
    }
    matches!(
        expr,
        PureExpr::Binary {
            op: PureBinaryOp::BitOr,
            lhs,
            rhs,
            ..
        } if (lhs.as_ref() == stamp && is_fail_bit(rhs))
            || (rhs.as_ref() == stamp && is_fail_bit(lhs))
    )
}

fn resolve_let_expr<'a>(
    expr: &'a PureExpr,
    lets: &HashMap<ValId, &'a PureExpr>,
    depth: u8,
) -> &'a PureExpr {
    if depth == 0 {
        return expr;
    }
    if let PureExpr::Val(v) = expr {
        if let Some(&bound) = lets.get(v) {
            return resolve_let_expr(bound, lets, depth - 1);
        }
    }
    expr
}

fn flatten_logical_and<'a>(
    expr: &'a PureExpr,
    lets: &HashMap<ValId, &'a PureExpr>,
    out: &mut Vec<&'a PureExpr>,
    depth: u8,
) {
    if depth == 0 {
        out.push(expr);
        return;
    }
    let resolved = resolve_let_expr(expr, lets, 8);
    if let PureExpr::Binary {
        op: PureBinaryOp::LogicalAnd,
        lhs,
        rhs,
        ..
    } = resolved
    {
        flatten_logical_and(lhs, lets, out, depth - 1);
        flatten_logical_and(rhs, lets, out, depth - 1);
    } else {
        out.push(resolved);
    }
}

/// Extracted 2-word cancellation-aware polling loop:
/// `while (req == stamp && ans != stamp && ans != (stamp | (1 << 63))) {}`
struct MatchedCancellationWait {
    slot_tensor: TensorId,
    slot_expr: Option<PureExpr>,
    stamp_expr: PureExpr,
    req_val: ValId,
    ans_val: ValId,
}

/// Match a `While` condition if and ONLY if it implements the exact 2-word
/// cancellation-aware slot-wait condition of `lower_in_dispatch_wait`:
///
///   `req = LoadAcquireU64(slot[s, 0]); ans = LoadAcquireU64(slot[s, ans_col]);`
///   `req == q && ans != q && ans != (q | (1u64 << 63))`
///
/// where `req` is loaded strictly before `ans` on the same `StorageAccess::Awaited`
/// slot tensor (`u64` or unpacked `i32`), with identical slot index, NO extra
/// acquire loads, NO extra unrelated conjuncts, and NO non-pure statements in `cond_block`.
fn extract_awaited_slot_wait_stamp(
    cond_block: &Block,
    cond: &PureExpr,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
) -> Option<MatchedCancellationWait> {
    let mut ordered_loads: Vec<(ValId, TensorId, SlotAccess)> = Vec::new();
    let mut let_bindings: HashMap<ValId, &PureExpr> = HashMap::new();
    for (_sid, stmt) in &cond_block.stmts {
        match stmt {
            Stmt::Atomic {
                dst_val,
                op: AtomicOp::LoadAcquireU64,
                tensor,
                indices,
                ..
            } => {
                let decl = tensor_map.get(tensor)?;
                if !matches!(decl.view.access, StorageAccess::Awaited) {
                    return None;
                }
                let access = two_word_slot_word(decl, indices)?;
                ordered_loads.push((*dst_val, *tensor, access));
            }
            Stmt::Let { dst, expr, .. } => {
                if pure_expr_may_trap(expr) {
                    return None;
                }
                let_bindings.insert(*dst, expr);
            }
            // Any other statement in `cond_block` (stores, RMW atomics, control flow)
            // disqualifies pure slot-wait rewriting.
            _ => return None,
        }
    }
    // Preserve exact acquire-load multiplicity and observation order of
    // `lower_in_dispatch_wait`: exactly `req = load_acquire(slot[s, 0])` followed
    // by `ans = load_acquire(slot[s, ans_col])` on the same slot tensor & slot index.
    let [(req_val, req_slot, req_acc), (ans_val, ans_slot, ans_acc)] = ordered_loads.as_slice()
    else {
        return None;
    };
    if req_acc.word != 0 || ans_acc.word != 1 || req_slot != ans_slot {
        return None;
    }
    let resolved_req_slot = req_acc
        .slot_expr
        .as_ref()
        .map(|e| resolve_let_expr(e, &let_bindings, 8).clone());
    let resolved_ans_slot = ans_acc
        .slot_expr
        .as_ref()
        .map(|e| resolve_let_expr(e, &let_bindings, 8).clone());
    if resolved_req_slot != resolved_ans_slot {
        return None;
    }
    let slot_tensor = *req_slot;
    let slot_expr = resolved_req_slot;
    let req_val = *req_val;
    let ans_val = *ans_val;

    let mut conjuncts = Vec::new();
    flatten_logical_and(cond, &let_bindings, &mut conjuncts, 8);
    if conjuncts.len() != 3 {
        return None;
    }

    let mut req_match: Option<PureExpr> = None;
    let mut ans_ne_1: Option<PureExpr> = None;
    let mut ans_ne_2: Option<PureExpr> = None;

    let match_slot_val = |e: &PureExpr| -> Option<u8> {
        let PureExpr::Val(v) = e else {
            return None;
        };
        if *v == req_val {
            Some(0)
        } else if *v == ans_val {
            Some(1)
        } else {
            None
        }
    };

    for conj in conjuncts {
        let PureExpr::Binary { op, lhs, rhs, .. } = conj else {
            return None;
        };
        let l_res = resolve_let_expr(lhs, &let_bindings, 8);
        let r_res = resolve_let_expr(rhs, &let_bindings, 8);
        let (slot_word, other) = if let Some(w) = match_slot_val(l_res) {
            (w, r_res)
        } else if let Some(w) = match_slot_val(r_res) {
            (w, l_res)
        } else {
            return None;
        };

        match (op, slot_word) {
            (PureBinaryOp::Eq, 0) if req_match.is_none() => {
                req_match = Some(other.clone());
            }
            (PureBinaryOp::Ne, 1) => {
                if ans_ne_1.is_none() {
                    ans_ne_1 = Some(other.clone());
                } else if ans_ne_2.is_none() {
                    ans_ne_2 = Some(other.clone());
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    let q_expr = req_match?;
    let ans1_expr = ans_ne_1?;
    let ans2_expr = ans_ne_2?;
    let valid_pair = (ans1_expr == q_expr && is_fail_sentinel_for(&ans2_expr, &q_expr))
        || (ans2_expr == q_expr && is_fail_sentinel_for(&ans1_expr, &q_expr));
    if !valid_pair {
        return None;
    }

    Some(MatchedCancellationWait {
        slot_tensor,
        slot_expr,
        stamp_expr: q_expr,
        req_val,
        ans_val,
    })
}

/// Verify that post-wait statements are explicitly guarded by `req == q && ans == q`
/// reusing the final poll snapshot values from the `While` loop's `cond_block`
/// (matching `lower_in_dispatch_wait`'s `lane0_succeeded = (req_cell == q && ans_cell == q)`),
/// returning `(on_success_stmts, on_failure_block)`.
///
/// Fresh post-loop `LoadAcquireU64` re-acquires are REJECTED (never deleted), because
/// if the host mutates `req` between loop exit and a post-loop reload, source skips
/// `then_block` whereas `lower_in_dispatch_wait` tests the final poll snapshot.
/// An unguarded post-wait statement (e.g. bare `while ... {} marker = 1`) also returns `None`.
fn match_post_wait_success_guard(
    post_stmts: &[(StmtId, Stmt)],
    matched: &MatchedCancellationWait,
) -> Option<(Vec<(StmtId, Stmt)>, Block)> {
    // Allow ONLY pure `Let` bindings immediately preceding the single `Stmt::If`
    // success guard; never accept or drop fresh post-loop `LoadAcquireU64` reads.
    let mut lets: HashMap<ValId, &PureExpr> = HashMap::new();

    let (if_idx, if_stmt) = post_stmts.iter().enumerate().find(|(_, (_, s))| {
        matches!(s, Stmt::If { .. })
    })?;
    // No statements may appear after the `If` guard (they would be unguarded!).
    if if_idx + 1 != post_stmts.len() {
        return None;
    }
    for (_, prefix) in &post_stmts[..if_idx] {
        match prefix {
            Stmt::Let { dst, expr, .. } => {
                lets.insert(*dst, expr);
            }
            _ => return None,
        }
    }

    let Stmt::If {
        cond,
        then_block,
        else_block,
        joins,
    } = &if_stmt.1
    else {
        return None;
    };
    if !joins.is_empty() {
        return None;
    }
    let mut conjuncts = Vec::new();
    flatten_logical_and(cond, &lets, &mut conjuncts, 8);
    if conjuncts.len() != 2 {
        return None;
    }

    let mut saw_req_eq = false;
    let mut saw_ans_eq = false;
    for conj in conjuncts {
        let PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs,
            rhs,
            ..
        } = conj
        else {
            return None;
        };
        let l = resolve_let_expr(lhs, &lets, 8);
        let r = resolve_let_expr(rhs, &lets, 8);
        let check_side = |val_expr: &PureExpr, stamp_side: &PureExpr| -> Option<u8> {
            if stamp_side != &matched.stamp_expr {
                return None;
            }
            if let PureExpr::Val(v) = val_expr {
                if *v == matched.req_val {
                    return Some(0);
                }
                if *v == matched.ans_val {
                    return Some(1);
                }
            }
            None
        };
        match check_side(l, r).or_else(|| check_side(r, l)) {
            Some(0) => saw_req_eq = true,
            Some(1) => saw_ans_eq = true,
            _ => return None,
        }
    }

    if saw_req_eq && saw_ans_eq {
        let prefix_lets = &post_stmts[..if_idx];
        let then_closure = retain_referenced_prefix_lets(
            prefix_lets,
            &then_block.stmts,
            &then_block.yields,
            matched,
        )?;
        let else_closure = retain_referenced_prefix_lets(
            prefix_lets,
            &else_block.stmts,
            &else_block.yields,
            matched,
        )?;
        let mut on_success = then_closure;
        on_success.extend(then_block.stmts.iter().cloned());
        let mut on_failure = else_block.clone();
        if !else_closure.is_empty() {
            let mut merged = else_closure;
            merged.extend(on_failure.stmts);
            on_failure.stmts = merged;
        }
        Some((on_success, on_failure))
    } else {
        None
    }
}

/// Conservative check for whether a `PureExpr` may trap at runtime (e.g., an
/// integer shift with a dynamic or out-of-range shift amount).
fn pure_expr_may_trap(expr: &PureExpr) -> bool {
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    match expr {
        PureExpr::Const(_) | PureExpr::Val(_) | PureExpr::Axis(_) | PureExpr::Extent { .. } => {
            false
        }
        PureExpr::Unary { arg, .. }
        | PureExpr::RoundTo { arg, .. }
        | PureExpr::Cast { arg, .. }
        | PureExpr::Bitcast { arg, .. } => pure_expr_may_trap(arg),
        PureExpr::Math { args, .. } => args.iter().any(pure_expr_may_trap),
        PureExpr::Fma { a, b, c, .. } => {
            pure_expr_may_trap(a) || pure_expr_may_trap(b) || pure_expr_may_trap(c)
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            pure_expr_may_trap(cond)
                || pure_expr_may_trap(then_val)
                || pure_expr_may_trap(else_val)
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            if matches!(op, PureBinaryOp::Shl | PureBinaryOp::Shr) {
                let width: u64 = match dtype {
                    DType::U64 => 64,
                    DType::I32 | DType::U32 => 32,
                    _ => 0,
                };
                let in_range_const = match rhs.as_ref() {
                    PureExpr::Const(ReferenceScalar::U32(s)) => u64::from(*s) < width,
                    PureExpr::Const(ReferenceScalar::I32(s)) => *s >= 0 && (*s as u64) < width,
                    PureExpr::Const(ReferenceScalar::U64(s)) => *s < width,
                    _ => false,
                };
                if !in_range_const {
                    return true;
                }
            }
            pure_expr_may_trap(lhs) || pure_expr_may_trap(rhs)
        }
    }
}

/// Compute the transitive SSA closure of post-wait prefix `Let` bindings
/// referenced by `branch_stmts` / `branch_yields`, preserving declaration order
/// AND preserving any potentially-trapping prefix `Let` (e.g. dynamic shift) so
/// prefix slicing never drops observable traps on the non-referencing branch.
/// Uses the single-authority [`seismic_loop_ir::IrVisitor`] walk (covering `For`
/// symbolic bounds, `If` joins, and `Repack` operands). Returns `None` if the
/// branch or any retained `Let` still references the eliminated poll snapshot
/// `ValId`s (`req_val` / `ans_val`).
fn retain_referenced_prefix_lets(
    prefix_lets: &[(StmtId, Stmt)],
    branch_stmts: &[(StmtId, Stmt)],
    branch_yields: &[seismic_loop_ir::RegionValue],
    matched: &MatchedCancellationWait,
) -> Option<Vec<(StmtId, Stmt)>> {
    let mut needed = HashSet::new();
    for (_, s) in branch_stmts {
        collect_used_vals_in_stmt(s, &mut needed);
    }
    for y in branch_yields {
        collect_used_vals_in_region_value(y, &mut needed);
    }
    let mut keep_flags = vec![false; prefix_lets.len()];
    for idx in (0..prefix_lets.len()).rev() {
        if let Stmt::Let { dst, expr, .. } = &prefix_lets[idx].1 {
            if needed.contains(dst) || pure_expr_may_trap(expr) {
                keep_flags[idx] = true;
                collect_used_vals_in_expr(expr, &mut needed);
            }
        }
    }
    if needed.contains(&matched.req_val) || needed.contains(&matched.ans_val) {
        return None;
    }
    Some(
        prefix_lets
            .iter()
            .zip(keep_flags)
            .filter_map(|(st, keep)| keep.then(|| st.clone()))
            .collect(),
    )
}

pub(super) fn detect_protocol_structure(
    program: &LoopProgram,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    slot_ring_layout: Option<SlotRingLayout>,
) -> Option<ProtocolSplit> {
    let mut wait_idx: Option<usize> = None;
    let mut matched_wait: Option<MatchedCancellationWait> = None;
    let mut failure_tensor: Option<TensorId> = None;
    let mut wait_domain = program.body.domain;
    let mut wait_sub_domains = Vec::new();
    let empty_block = Block {
        scope: program.body.scope,
        domain: program.body.domain,
        params: vec![],
        stmts: vec![],
        yields: vec![],
        local_scratches: Vec::new(),
    };

    for (idx, (_sid, stmt)) in program.body.stmts.iter().enumerate() {
        if let Stmt::While {
            domain,
            cond_block,
            cond,
            carries,
            body,
        } = stmt
        {
            // Only rewrite a `While` to a host-device slot wait when its full
            // operational semantics match `lower_in_dispatch_wait`:
            // 1. No loop carries and strictly empty polling body (never move a
            //    side-effecting loop body into post-wait `on_success`).
            // 2. Condition is strictly the 2-word cancellation-aware poll
            //    `req == q && ans != q && ans != (q | (1 << 63))` on a
            //    `StorageAccess::Awaited` `u64` or unpacked `i32` slot tensor.
            if !carries.is_empty() || !body.stmts.is_empty() || !body.yields.is_empty() {
                continue;
            }
            if let Some(matched) = extract_awaited_slot_wait_stamp(cond_block, cond, tensor_map) {
                let mut acquired = Vec::new();
                collect_atomic_tensors(cond_block, AtomicOp::LoadAcquireU64, &mut acquired);
                let other_awaited = acquired.into_iter().find(|&tid| {
                    tid != matched.slot_tensor
                        && tensor_map
                            .get(&tid)
                            .is_some_and(|d| matches!(d.view.access, StorageAccess::Awaited))
                });

                wait_idx = Some(idx);
                matched_wait = Some(matched);
                failure_tensor = other_awaited;
                wait_domain = *domain;
                collect_block_domains(cond_block, &mut wait_sub_domains);
                collect_block_domains(body, &mut wait_sub_domains);
                break;
            }
        }
    }

    let w_idx = wait_idx?;
    let matched = matched_wait?;
    let slot_tid = matched.slot_tensor;
    let slot_decl = tensor_map.get(&slot_tid)?;
    let generation = slot_decl.view.generation;

    // Validate/derive `SlotRingLayout` by construction:
    // - Literal slot-0 accesses (`slot_expr.is_none()`) ONLY accept `flight_slots == 1`
    //   and default `(req=0, ans=8)` offsets (never silently redirect slot[0] to slot[q % N]).
    // - Multi-slot ring accesses (`slot_expr = Some(e)`) derive `SlotRingLayout`
    //   from the `Awaited` tensor's physical view `[FLIGHT, COLS]` and require `e`
    //   to compute `stamp % FLIGHT` (allowing `Cast` and power-of-two bitmask).
    let slot_layout = match &matched.slot_expr {
        None => {
            let layout = slot_ring_layout.unwrap_or_default();
            if layout.flight_slots != 1
                || layout.req_offset_bytes != 0
                || layout.ans_offset_bytes != 8
            {
                return None;
            }
            layout
        }
        Some(slot_expr) => {
            let elem_bytes: u32 = match slot_decl.view.decoded_dtype {
                seismic_lang::types::DType::U64 => 8,
                seismic_lang::types::DType::I32 => 4,
                _ => return None,
            };
            let [ext0, ext1] = slot_decl.view.extents.as_slice() else {
                return None;
            };
            let [stride0, _stride1] = slot_decl.view.strides.as_slice() else {
                return None;
            };
            let seismic_loop_ir::SymExpr::Const(flight_i64) = ext0.simplify() else {
                return None;
            };
            let seismic_loop_ir::SymExpr::Const(cols_i64) = ext1.simplify() else {
                return None;
            };
            let seismic_loop_ir::SymExpr::Const(stride0_i64) = stride0.simplify() else {
                return None;
            };
            if cols_i64 <= 0 || stride0_i64 < cols_i64 {
                return None;
            }
            let flight_slots = u32::try_from(flight_i64).ok()?;
            let slot_stride_bytes = u32::try_from(stride0_i64)
                .ok()?
                .checked_mul(elem_bytes)?;
            let mut rem_bindings: HashMap<ValId, (seismic_lang::types::DType, &PureExpr, &PureExpr)> =
                HashMap::new();
            for (_sid, st) in &program.body.stmts[..w_idx] {
                if let Stmt::DivRem {
                    dst,
                    dtype,
                    is_rem: true,
                    lhs,
                    rhs,
                    ..
                } = st
                {
                    rem_bindings.insert(*dst, (*dtype, lhs, rhs));
                }
            }
            if flight_slots == 0
                || !is_flight_slot_expr_for(
                    slot_expr,
                    &matched.stamp_expr,
                    flight_slots,
                    &rem_bindings,
                )
            {
                return None;
            }
            let derived = SlotRingLayout {
                flight_slots,
                slot_stride_bytes,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            };
            if let Some(explicit) = slot_ring_layout {
                if explicit != derived {
                    return None;
                }
            }
            derived.validate().ok()?;
            derived
        }
    };

    let pre_wait_stmts = program.body.stmts[..w_idx].to_vec();
    let raw_post_stmts = &program.body.stmts[(w_idx + 1)..];
    let (post_wait_stmts, on_failure_block) = if raw_post_stmts.is_empty() {
        (
            vec![],
            Block {
                scope: program.body.scope,
                domain: wait_domain,
                params: vec![],
                stmts: vec![],
                yields: vec![],
                local_scratches: Vec::new(),
            },
        )
    } else {
        // Post-wait statements MUST be explicitly guarded by `req == q && ans == q`
        // so cancelled/withdrawn states (`req != q`) skip them identically to
        // `lower_in_dispatch_wait`. Bare unguarded post-wait statements stay verbatim!
        match_post_wait_success_guard(raw_post_stmts, &matched)?
    };

    let mut published = Vec::new();
    for (_sid, st) in &pre_wait_stmts {
        collect_atomic_tensors_in_stmt(st, AtomicOp::StoreReleaseU64, &mut published);
    }
    let has_device_publish = !published.is_empty() || !pre_wait_stmts.is_empty();

    let has_slab_pages = program
        .tensors
        .iter()
        .any(|t| matches!(t.view.access, StorageAccess::Slab { .. }) || t.view.slab.is_some());

    let wait_protocol = ProtocolNode {
        slot_tensor: slot_tid,
        slot_layout,
        stamp_expr: matched.stamp_expr,
        generation,
        failure_tensor,
        cancel_supported: true,
        // `FLIGHT > 1` grants `FLIGHT` distinct physical slots (`q % FLIGHT`),
        // never concurrent reuse of the *same* physical slot while issued.
        slot_reusable_while_issued: false,
        on_success: empty_block,
        on_failure: on_failure_block,
    };

    Some(ProtocolSplit {
        pre_wait_stmts,
        wait_domain,
        wait_sub_domains,
        wait_protocol,
        post_wait_stmts,
        has_device_publish,
        has_slab_pages,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn schedule_protocol_program(
    program: &LoopProgram,
    target: &TargetContext,
    caps: TargetCapabilities,
    options: &ScheduleProgramOptions,
    mapping: ExecutionMapping,
    domain_map: &HashMap<WorkDomainId, &WorkDomainRecord>,
    tensor_map: &HashMap<TensorId, &TensorDecl>,
    split: ProtocolSplit,
) -> Result<CompiledArtifact, ScheduleError> {

    let mut claimed: HashSet<WorkDomainId> = HashSet::new();
    let mut builder = PlanBuilder::new(program, target.clone());
    let mut total_cuts = 0usize;

    // 1. Pre-wait / publisher side.
    let scratch_owners = program.scratch_owner_scopes();
    let scope_tree = ScopeTree::build(&program.body);
    let publish_node: StepNodeId = if split.has_device_publish {
        let pre_block = Block {
            scope: program.body.scope,
            domain: program.body.domain,
            params: program.body.params.clone(),
            stmts: split.pre_wait_stmts,
            yields: vec![],
            local_scratches: Vec::new(),
        };
        let mut pre_ctx = ExtractCtx {
            program,
            target,
            caps,
            options,
            mapping,
            domain_map,
            tensor_map,
            scratch_owners: &scratch_owners,
            scope_tree: &scope_tree,
            claimed_domains: claimed.clone(),
            eliminated_domains: Vec::new(),
            stages: Vec::new(),
        };
        pre_ctx.extract_block_stages(&pre_block, &[])?;
        claimed = pre_ctx.claimed_domains;
        for (wd, reason) in pre_ctx.eliminated_domains {
            builder
                .mark_domain_eliminated(wd, reason)
                .map_err(|detail| ScheduleError::PlanBuild { detail })?;
        }

        let (pre_ids, pre_cuts) = emit_fused_stages(
            &mut builder,
            program,
            tensor_map,
            &pre_ctx.stages,
            target,
            caps,
            options,
        )?;
        total_cuts += pre_cuts;
        *pre_ids.last().ok_or_else(|| ScheduleError::Protocol {
            detail: "device publisher produced zero kernel launches".to_string(),
        })?
    } else {
        builder.push_host_publish(split.wait_protocol.clone())
    };

    // 2. Optional split-phase page prefetch pair for Slab-backed tensors.
    let page_anchor = if split.has_slab_pages {
        let page_proto =
            PageProtocolNode::new(split.wait_protocol.clone(), options.page_lookahead_depth);
        let req_id = builder.push_request_pages(page_proto.clone());
        let await_id = builder.push_await_pages(page_proto);
        builder.push_edge(publish_node, req_id, StepEdgeKind::Data);
        builder.push_edge(req_id, await_id, StepEdgeKind::RequestToAwait);
        Some(await_id)
    } else {
        None
    };

    // 3. Post-wait / consumer side (also claims wait_domain & any remaining domains).
    let post_block = Block {
        scope: program.body.scope,
        domain: split.wait_domain,
        params: vec![],
        stmts: split.post_wait_stmts,
        yields: vec![],
        local_scratches: Vec::new(),
    };
    let mut post_ctx = ExtractCtx {
        program,
        target,
        caps,
        options,
        mapping,
        domain_map,
        tensor_map,
        scratch_owners: &scratch_owners,
        scope_tree: &scope_tree,
        claimed_domains: claimed,
        eliminated_domains: Vec::new(),
        stages: Vec::new(),
    };
    post_ctx.extract_block_stages(&post_block, &[])?;
    for wd in std::iter::once(split.wait_domain).chain(split.wait_sub_domains) {
        if domain_map.contains_key(&wd) && post_ctx.claimed_domains.insert(wd) {
            if let Some(first) = post_ctx.stages.first_mut() {
                if !first.fusion_stage.node.work_domains.contains(&wd) {
                    first.fusion_stage.node.work_domains.push(wd);
                }
            } else {
                post_ctx.claimed_domains.remove(&wd);
            }
        }
    }
    post_ctx.claim_remaining_domains()?;

    let post_scheduled = fuse_and_plan_scratch(
        program,
        tensor_map,
        &post_ctx.stages,
        target,
        caps,
        options,
    )?;
    let post_launches = post_scheduled.launches;
    let mut post_participants = post_scheduled.launch_participants.into_iter();
    total_cuts += post_scheduled.unresolved_cuts;
    builder.push_dag_scratch_plan(post_scheduled.scratch_plan);

    let first_launch = post_launches.first().ok_or_else(|| ScheduleError::Protocol {
        detail: "protocol consumer produced zero kernel launches".to_string(),
    })?;
    let (first_pmap, first_budget, first_tp) =
        post_participants.next().ok_or_else(|| ScheduleError::Protocol {
            detail: "protocol consumer produced zero kernel launches".to_string(),
        })?;
    let first_coord_map = first_pmap.to_coordinate_map();
    let first_grid = first_pmap.dispatch_grid().clone();
    let first_block = first_pmap.block();
    let first_multi_row = first_pmap.multi_row_warp_mapping;

    let first_consume_id = if target.supports_in_dispatch_host_poll {
        let cid = push_scheduled_kernel_with_pipeline(
            &mut builder,
            first_launch.graph.clone(),
            first_grid,
            first_block,
            first_budget,
            options.min_ctas_per_sm,
            Some(split.wait_protocol.clone()),
            first_multi_row,
            first_tp,
            first_coord_map,
            target,
            caps,
            &options.physics,
        )?;
        builder.push_edge(publish_node, cid, StepEdgeKind::PublishToWait);
        if split.has_device_publish {
            builder.push_edge(publish_node, cid, StepEdgeKind::PdlOverlap);
        }
        if let Some(aw_id) = page_anchor {
            builder.push_edge(aw_id, cid, StepEdgeKind::Data);
        }
        cid
    } else {
        let wait_id = builder.push_host_wait(split.wait_protocol.clone());
        let cid = push_scheduled_kernel_with_pipeline(
            &mut builder,
            first_launch.graph.clone(),
            first_grid,
            first_block,
            first_budget,
            options.min_ctas_per_sm,
            None,
            first_multi_row,
            first_tp,
            first_coord_map,
            target,
            caps,
            &options.physics,
        )?;
        builder.push_edge(publish_node, wait_id, StepEdgeKind::SplitAtPublication);
        builder.push_edge(publish_node, wait_id, StepEdgeKind::PublishToWait);
        builder.push_edge(wait_id, cid, StepEdgeKind::Data);
        if let Some(aw_id) = page_anchor {
            builder.push_edge(aw_id, cid, StepEdgeKind::Data);
        }
        cid
    };

    let mut prev_id = first_consume_id;
    for (launch, (pmap, bdg, tp)) in post_launches.iter().skip(1).zip(post_participants) {
        let coord_map = pmap.to_coordinate_map();
        let grid = pmap.dispatch_grid().clone();
        let blk = pmap.block();
        let multi_row = pmap.multi_row_warp_mapping;
        let id = push_scheduled_kernel_with_pipeline(
            &mut builder,
            launch.graph.clone(),
            grid,
            blk,
            bdg,
            options.min_ctas_per_sm,
            None,
            multi_row,
            tp,
            coord_map,
            target,
            caps,
            &options.physics,
        )?;
        builder.push_edge(prev_id, id, StepEdgeKind::Data);
        prev_id = id;
    }

    let optimality = if total_cuts == 0 {
        PlanOptimality::AnalyticalHeuristic {
            stages: post_ctx.stages.len().max(1),
        }
    } else {
        PlanOptimality::CrossCutUnresolved { cuts: total_cuts }
    };

    for (wd, reason) in post_ctx.eliminated_domains {
        builder
            .mark_domain_eliminated(wd, reason)
            .map_err(|detail| ScheduleError::PlanBuild { detail })?;
    }

    builder
        .finish(optimality)
        .map_err(|detail| ScheduleError::PlanBuild { detail })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::reference_math::ReferenceScalar;
    use seismic_lang::types::DType;
    use seismic_loop_ir::{
        AdmitContract, ControlScopeId, MemoryOrdering, PhysicalView, PureBinaryOp, RegionValue,
        StorageId, SymExpr, SyncScope, TensorRole, WorkDomainKind, WorkDomainStatus,
    };

    #[test]
    fn m5rc5r_bounded_while_sampling_host_read_counter_is_not_rewritten_to_slot_wait() {
        let u64_repr = seismic_lang::registry::dense(DType::U64);
        let counter_tid = TensorId(0);
        let mk_program = |access: StorageAccess| LoopProgram {
            source_hash: 0,
            admit: AdmitContract::Standard,
            params: vec![],
            tensors: vec![TensorDecl {
                id: counter_tid,
                role: TensorRole::Input,
                view: PhysicalView {
                    storage: StorageId(0),
                    generation: 0,
                    extents: vec![SymExpr::Const(1)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    decoded_dtype: DType::U64,
                    repr: u64_repr,
                    access,
                    slab: None,
                },
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: vec![],
                stmts: vec![(
                    StmtId(0),
                    Stmt::While {
                        domain: WorkDomainId(1),
                        cond_block: Block {
                            scope: ControlScopeId(1),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                        // Bounded loop condition: `i < 2`
                        cond: PureExpr::Binary {
                            op: PureBinaryOp::Lt,
                            lhs: Box::new(PureExpr::Val(ValId(0))),
                            rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(2))),
                            dtype: DType::Bool,
                        },
                        carries: vec![(
                            ValId(0),
                            DType::U32,
                            PureExpr::Const(ReferenceScalar::U32(0)),
                            PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(PureExpr::Val(ValId(0))),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                                dtype: DType::U32,
                            },
                        )],
                        body: Block {
                            scope: ControlScopeId(2),
                            domain: WorkDomainId(1),
                            params: vec![],
                            stmts: vec![(
                                StmtId(1),
                                Stmt::Atomic {
                                    scope_id: ControlScopeId(2),
                                    dst_val: ValId(1),
                                    op: AtomicOp::LoadAcquireU64,
                                    tensor: counter_tid,
                                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                                    args: vec![],
                                    ordering: MemoryOrdering::Acquire,
                                    scope: SyncScope::System,
                                    dtype: DType::U64,
                                    slot_view: None,
                                },
                            )],
                            yields: vec![],
                            local_scratches: vec![],
                        },
                    },
                )],
                yields: vec![],
                local_scratches: vec![],
            },
            result: RegionValue::Tuple(vec![]),
            use_edges: vec![],
            work_domains: vec![
                WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::StraightLine,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
                WorkDomainRecord {
                    id: WorkDomainId(1),
                    kind: WorkDomainKind::ControlLoop,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                },
            ],
        };

        // 1. Ordinary system-coherent `HostRead` counter inside `while (i < 2)` MUST NOT
        //    be rewritten into a host-device slot wait.
        let mut host_read_prog = mk_program(StorageAccess::DeviceRead);
        host_read_prog.finalize_coherence([]);
        assert_eq!(host_read_prog.tensors[0].view.access, StorageAccess::HostRead);
        let tmap_hr: HashMap<TensorId, &TensorDecl> =
            host_read_prog.tensors.iter().map(|d| (d.id, d)).collect();
        assert!(
            detect_protocol_structure(&host_read_prog, &tmap_hr, None).is_none(),
            "bounded While sampling a HostRead counter must never be rewritten into a slot wait"
        );

        // 2. Even when the tensor is `StorageAccess::Awaited`, a bounded `while (i < 2)`
        //    whose condition does NOT poll the acquired value MUST NOT be rewritten into
        //    a slot wait (would turn `i < 2` into `stamp_expr` and drop the 2 iterations!).
        let bounded_awaited_prog = mk_program(StorageAccess::Awaited);
        let tmap_ba: HashMap<TensorId, &TensorDecl> = bounded_awaited_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&bounded_awaited_prog, &tmap_ba, None).is_none(),
            "bounded While (i < 2) whose condition is independent of the Awaited acquire must be preserved verbatim"
        );

        // 3. Positive control: exact 2-word cancellation-aware polling wait:
        //    `while (req == 42 && ans != 42 && ans != (42 + (1 << 63))) {}`
        //    followed by `if (req == 42 && ans == 42) { marker = 1 }`
        //    on an `Awaited` `u64[1, 2]` view returns `Some` with `stamp_expr == 42u64`,
        //    empty `on_success`, and `post_wait_stmts` containing `marker = 1`.
        let expected_stamp = PureExpr::Const(ReferenceScalar::U64(42));
        let fail_stamp = PureExpr::Const(ReferenceScalar::U64(42u64 | (1u64 << 63)));
        let req_eq_q = PureExpr::Binary {
            op: PureBinaryOp::Eq,
            lhs: Box::new(PureExpr::Val(ValId(10))),
            rhs: Box::new(expected_stamp.clone()),
            dtype: DType::Bool,
        };
        let ans_ne_q = PureExpr::Binary {
            op: PureBinaryOp::Ne,
            lhs: Box::new(PureExpr::Val(ValId(11))),
            rhs: Box::new(expected_stamp.clone()),
            dtype: DType::Bool,
        };
        let ans_ne_fail = PureExpr::Binary {
            op: PureBinaryOp::Ne,
            lhs: Box::new(PureExpr::Val(ValId(11))),
            rhs: Box::new(fail_stamp),
            dtype: DType::Bool,
        };
        let cancel_poll_cond = PureExpr::Binary {
            op: PureBinaryOp::LogicalAnd,
            lhs: Box::new(req_eq_q.clone()),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs: Box::new(ans_ne_q),
                rhs: Box::new(ans_ne_fail),
                dtype: DType::Bool,
            }),
            dtype: DType::Bool,
        };
        let marker_store = (
            StmtId(10),
            Stmt::Store {
                scope: ControlScopeId(3),
                tensor: counter_tid,
                indices: vec![
                    PureExpr::Const(ReferenceScalar::U32(0)),
                    PureExpr::Const(ReferenceScalar::U32(0)),
                ],
                value: PureExpr::Const(ReferenceScalar::U64(1)),
            },
        );
        let mut polling_prog = mk_program(StorageAccess::Awaited);
        polling_prog.tensors[0].view.extents = vec![SymExpr::Const(1), SymExpr::Const(2)];
        polling_prog.tensors[0].view.strides = vec![SymExpr::Const(2), SymExpr::Const(1)];
        polling_prog.body.stmts = vec![
            (
                StmtId(0),
                Stmt::While {
                    domain: WorkDomainId(1),
                    cond_block: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![
                            (
                                StmtId(1),
                                Stmt::Atomic {
                                    scope_id: ControlScopeId(1),
                                    dst_val: ValId(10),
                                    op: AtomicOp::LoadAcquireU64,
                                    tensor: counter_tid,
                                    indices: vec![
                                        PureExpr::Const(ReferenceScalar::U32(0)),
                                        PureExpr::Const(ReferenceScalar::U32(0)),
                                    ],
                                    args: vec![],
                                    ordering: MemoryOrdering::Acquire,
                                    scope: SyncScope::System,
                                    dtype: DType::U64,
                                    slot_view: None,
                                },
                            ),
                            (
                                StmtId(2),
                                Stmt::Atomic {
                                    scope_id: ControlScopeId(1),
                                    dst_val: ValId(11),
                                    op: AtomicOp::LoadAcquireU64,
                                    tensor: counter_tid,
                                    indices: vec![
                                        PureExpr::Const(ReferenceScalar::U32(0)),
                                        PureExpr::Const(ReferenceScalar::U32(1)),
                                    ],
                                    args: vec![],
                                    ordering: MemoryOrdering::Acquire,
                                    scope: SyncScope::System,
                                    dtype: DType::U64,
                                    slot_view: None,
                                },
                            ),
                        ],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    cond: cancel_poll_cond,
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            ),
            (
                StmtId(3),
                Stmt::If {
                    cond: PureExpr::Binary {
                        op: PureBinaryOp::LogicalAnd,
                        lhs: Box::new(req_eq_q),
                        rhs: Box::new(PureExpr::Binary {
                            op: PureBinaryOp::Eq,
                            lhs: Box::new(PureExpr::Val(ValId(11))),
                            rhs: Box::new(expected_stamp.clone()),
                            dtype: DType::Bool,
                        }),
                        dtype: DType::Bool,
                    },
                    then_block: Block {
                        scope: ControlScopeId(3),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![marker_store.clone()],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    else_block: Block {
                        scope: ControlScopeId(4),
                        domain: WorkDomainId(0),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    joins: vec![],
                },
            ),
        ];
        let tmap_poll: HashMap<TensorId, &TensorDecl> =
            polling_prog.tensors.iter().map(|d| (d.id, d)).collect();
        let split = detect_protocol_structure(&polling_prog, &tmap_poll, None)
            .expect("exact 2-word cancellation-aware wait + guarded post-wait must be detected");
        assert_eq!(split.wait_protocol.slot_tensor, counter_tid);
        assert_eq!(
            split.wait_protocol.stamp_expr, expected_stamp,
            "stamp_expr must be the actual U64 expected stamp operand"
        );
        assert!(
            split.wait_protocol.on_success.stmts.is_empty(),
            "empty polling While must leave on_success empty"
        );
        assert_eq!(split.post_wait_stmts.len(), 1);

        // 3b. Witness (mdpdfk counterexample): bare `while (acquire(slot[0, 1]) != 7) {}`
        //     followed by unguarded `marker = 1` MUST return `None`! On `[request=8, answer=7]`,
        //     source writes `marker = 1`, whereas `lower_in_dispatch_wait` would treat `req != 7`
        //     as cancelled and skip `marker = 1`.
        let mut bare_ans_prog = mk_program(StorageAccess::Awaited);
        bare_ans_prog.tensors[0].view.extents = vec![SymExpr::Const(1), SymExpr::Const(2)];
        bare_ans_prog.tensors[0].view.strides = vec![SymExpr::Const(2), SymExpr::Const(1)];
        bare_ans_prog.body.stmts = vec![
            (
                StmtId(0),
                Stmt::While {
                    domain: WorkDomainId(1),
                    cond_block: Block {
                        scope: ControlScopeId(1),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![(
                            StmtId(1),
                            Stmt::Atomic {
                                scope_id: ControlScopeId(1),
                                dst_val: ValId(1),
                                op: AtomicOp::LoadAcquireU64,
                                tensor: counter_tid,
                                indices: vec![
                                    PureExpr::Const(ReferenceScalar::U32(0)),
                                    PureExpr::Const(ReferenceScalar::U32(1)),
                                ],
                                args: vec![],
                                ordering: MemoryOrdering::Acquire,
                                scope: SyncScope::System,
                                dtype: DType::U64,
                                slot_view: None,
                            },
                        )],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                    cond: PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(PureExpr::Val(ValId(1))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(7))),
                        dtype: DType::Bool,
                    },
                    carries: vec![],
                    body: Block {
                        scope: ControlScopeId(2),
                        domain: WorkDomainId(1),
                        params: vec![],
                        stmts: vec![],
                        yields: vec![],
                        local_scratches: vec![],
                    },
                },
            ),
            marker_store.clone(),
        ];
        let tmap_bare: HashMap<TensorId, &TensorDecl> =
            bare_ans_prog.tensors.iter().map(|d| (d.id, d)).collect();
        assert!(
            detect_protocol_structure(&bare_ans_prog, &tmap_bare, None).is_none(),
            "bare while (acquire(slot[0, 1]) != 7) {{}} followed by unguarded marker=1 must NOT be rewritten into cancellation-aware HostWait"
        );

        // 3c. Witness: cancellation-aware `while` followed by UNGUARDED `marker = 1`
        //     MUST also return `None` (post-wait would be wrongly skipped on cancellation!).
        let mut unguarded_post_prog = polling_prog.clone();
        unguarded_post_prog.body.stmts[1] = marker_store;
        let tmap_ug: HashMap<TensorId, &TensorDecl> = unguarded_post_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&unguarded_post_prog, &tmap_ug, None).is_none(),
            "unguarded post-wait statement must NOT be rewritten into cancellation-aware HostWait"
        );

        // 3d. Witness: 1-word spin `while (acquire(slot[0]) != 7) {}` on an 8-byte `[1]`
        //     view MUST return `None`.
        let mut narrow_1word_prog = bare_ans_prog;
        narrow_1word_prog.tensors[0].view.extents = vec![SymExpr::Const(1)];
        narrow_1word_prog.tensors[0].view.strides = vec![SymExpr::Const(1)];
        narrow_1word_prog.body.stmts.truncate(1);
        if let Stmt::While { cond_block, .. } = &mut narrow_1word_prog.body.stmts[0].1 {
            if let Stmt::Atomic { indices, .. } = &mut cond_block.stmts[0].1 {
                *indices = vec![PureExpr::Const(ReferenceScalar::U32(0))];
            }
        }
        let tmap_narrow: HashMap<TensorId, &TensorDecl> = narrow_1word_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&narrow_1word_prog, &tmap_narrow, None).is_none(),
            "while (acquire(slot[0]) != 7) {{}} on an 8-byte [1] view must NOT be rewritten into a 2-word HostWait"
        );

        // 4. Witness: `while (acquire(answer) < 7) {}` MUST return `None` (not `!=`!).
        let mut lt_prog = polling_prog.clone();
        if let Stmt::While { cond, .. } = &mut lt_prog.body.stmts[0].1 {
            *cond = PureExpr::Binary {
                op: PureBinaryOp::Lt,
                lhs: Box::new(PureExpr::Val(ValId(1))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(7))),
                dtype: DType::Bool,
            };
        }
        let tmap_lt: HashMap<TensorId, &TensorDecl> =
            lt_prog.tensors.iter().map(|d| (d.id, d)).collect();
        assert!(
            detect_protocol_structure(&lt_prog, &tmap_lt, None).is_none(),
            "while (acquire(answer) < 7) {{}} must NOT be rewritten into an equality slot wait"
        );

        // 5. Witness: `while (acquire(answer) != 7) { counter++; }` MUST return `None`
        //    (side-effecting body executes 0..N times while spinning, NOT once on success!).
        let mut side_effect_prog = polling_prog.clone();
        if let Stmt::While { body, .. } = &mut side_effect_prog.body.stmts[0].1 {
            body.stmts.push((
                StmtId(2),
                Stmt::Store {
                    scope: ControlScopeId(2),
                    tensor: counter_tid,
                    indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                    value: PureExpr::Const(ReferenceScalar::U64(1)),
                },
            ));
        }
        let tmap_se: HashMap<TensorId, &TensorDecl> = side_effect_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&side_effect_prog, &tmap_se, None).is_none(),
            "while (acquire(answer) != 7) {{ counter++; }} must NEVER move a side-effecting body into on_success"
        );

        // 6. Witness: `while (acquire(answer) != 7 && flag) {}` MUST return `None`
        //    (never discard an unrelated LogicalAnd conjunct!).
        let mut and_prog = polling_prog.clone();
        if let Stmt::While { cond, .. } = &mut and_prog.body.stmts[0].1 {
            *cond = PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs: Box::new(cond.clone()),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::Bool(true))),
                dtype: DType::Bool,
            };
        }
        let tmap_and: HashMap<TensorId, &TensorDecl> =
            and_prog.tensors.iter().map(|d| (d.id, d)).collect();
        assert!(
            detect_protocol_structure(&and_prog, &tmap_and, None).is_none(),
            "while (acquire(answer) != 7 && flag) {{}} must NOT discard the extra LogicalAnd conjunct"
        );

        // 7. Witness (mpwyj5 #1): fresh post-loop `LoadAcquireU64` before the `If` guard
        //    MUST return `None` (never drop fresh post-loop acquires, because host may mutate
        //    `req` between loop exit and the post-loop reload).
        let mut fresh_reload_prog = polling_prog.clone();
        let fresh_req_load = (
            StmtId(90),
            Stmt::Atomic {
                scope_id: ControlScopeId(0),
                dst_val: ValId(90),
                op: AtomicOp::LoadAcquireU64,
                tensor: counter_tid,
                indices: vec![
                    PureExpr::Const(ReferenceScalar::U32(0)),
                    PureExpr::Const(ReferenceScalar::U32(0)),
                ],
                args: vec![],
                ordering: MemoryOrdering::Acquire,
                scope: SyncScope::System,
                dtype: DType::U64,
                slot_view: None,
            },
        );
        if let Stmt::If { cond, .. } = &mut fresh_reload_prog.body.stmts[1].1 {
            *cond = PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Val(ValId(90))),
                    rhs: Box::new(expected_stamp.clone()),
                    dtype: DType::Bool,
                }),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Val(ValId(11))),
                    rhs: Box::new(expected_stamp.clone()),
                    dtype: DType::Bool,
                }),
                dtype: DType::Bool,
            };
        }
        fresh_reload_prog.body.stmts.insert(1, fresh_req_load);
        let tmap_reload: HashMap<TensorId, &TensorDecl> = fresh_reload_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&fresh_reload_prog, &tmap_reload, None).is_none(),
            "mpwyj5 #1: fresh post-loop LoadAcquireU64 must NOT be accepted/deleted"
        );

        // 8. Witness (mpwyj5 #1b): wrapping `Add(q, 1 << 63)` with no clear-bit proof
        //    (e.g. `q = 2^63 + 7`: `OR` yields `2^63 + 7` and spins, `ADD` wraps to `7`
        //    and terminates!) MUST return `None`.
        let q_sym = PureExpr::Val(ValId(50));
        let add_fail = PureExpr::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(q_sym.clone()),
            rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1u64 << 63))),
            dtype: DType::U64,
        };
        assert!(
            !is_fail_sentinel_for(&add_fail, &q_sym),
            "mpwyj5 #1: wrapping Add(q, 1<<63) without clear-bit proof must be rejected"
        );
        let bit63_set = PureExpr::Const(ReferenceScalar::U64((1u64 << 63) + 7));
        let wrapped_const = PureExpr::Const(ReferenceScalar::U64(7));
        assert!(
            !is_fail_sentinel_for(&wrapped_const, &bit63_set),
            "mpwyj5 #1: wrapped const (q.wrapping_add(1<<63) = 7 for q = 2^63+7) must be rejected"
        );
        let mut add_sentinel_prog = polling_prog.clone();
        if let Stmt::While { cond, .. } = &mut add_sentinel_prog.body.stmts[0].1 {
            *cond = PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Eq,
                    lhs: Box::new(PureExpr::Val(ValId(10))),
                    rhs: Box::new(q_sym.clone()),
                    dtype: DType::Bool,
                }),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(PureExpr::Val(ValId(11))),
                        rhs: Box::new(q_sym.clone()),
                        dtype: DType::Bool,
                    }),
                    rhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Ne,
                        lhs: Box::new(PureExpr::Val(ValId(11))),
                        rhs: Box::new(add_fail),
                        dtype: DType::Bool,
                    }),
                    dtype: DType::Bool,
                }),
                dtype: DType::Bool,
            };
        }
        let tmap_add: HashMap<TensorId, &TensorDecl> = add_sentinel_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&add_sentinel_prog, &tmap_add, None).is_none(),
            "mpwyj5 #1: protocol wait using wrapping Add(q, 1<<63) sentinel must return None"
        );

        // 9. Witness (mpwyj5 #2): `ring_slots > 1` or non-default byte offsets on literal
        //    slot-0 accesses MUST return `None` (never silently redirect slot[0] to slot[q % N]).
        let tmap_ring: HashMap<TensorId, &TensorDecl> = polling_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        let multi_slot_layout = SlotRingLayout {
            flight_slots: 4,
            slot_stride_bytes: 16,
            req_offset_bytes: 0,
            ans_offset_bytes: 8,
        };
        assert!(
            detect_protocol_structure(&polling_prog, &tmap_ring, Some(multi_slot_layout)).is_none(),
            "mpwyj5 #2: ring_slots > 1 must NOT silently rewrite literal slot[0] accesses"
        );
        let shifted_layout = SlotRingLayout {
            flight_slots: 1,
            slot_stride_bytes: 32,
            req_offset_bytes: 8,
            ans_offset_bytes: 16,
        };
        assert!(
            detect_protocol_structure(&polling_prog, &tmap_ring, Some(shifted_layout)).is_none(),
            "mpwyj5 #2: shifted req/ans offsets must NOT silently rewrite literal slot[0]/[1]"
        );

        // 10. Witness (m74ds8 #1): reversed acquire-load order (`ans` before `req`)
        //     or duplicate acquire loads in `cond_block` MUST return `None` so
        //     `lower_in_dispatch_wait` never alters memory-ordering observations.
        let mut reversed_prog = polling_prog.clone();
        if let Stmt::While { cond_block, .. } = &mut reversed_prog.body.stmts[0].1 {
            cond_block.stmts.reverse();
        }
        let tmap_rev: HashMap<TensorId, &TensorDecl> = reversed_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&reversed_prog, &tmap_rev, None).is_none(),
            "m74ds8 #1: reversed acquire-load order (ans before req) must return None"
        );

        let mut dup_load_prog = polling_prog.clone();
        if let Stmt::While { cond_block, .. } = &mut dup_load_prog.body.stmts[0].1 {
            let mut extra = cond_block.stmts[1].clone();
            extra.0 = StmtId(999);
            if let Stmt::Atomic { dst_val, .. } = &mut extra.1 {
                *dst_val = ValId(999);
            }
            cond_block.stmts.push(extra);
        }
        let tmap_dup: HashMap<TensorId, &TensorDecl> = dup_load_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&dup_load_prog, &tmap_dup, None).is_none(),
            "m74ds8 #1: extra acquire load in cond_block must return None"
        );

        // 11. Witness (m5bw89 #2a): strided slot view (e.g. inner stride 2 or non-zero
        //     byte_offset) must NOT be accepted by `two_word_slot_word` because
        //     `lower_in_dispatch_wait` reads contiguous `+0` and `+8` byte offsets.
        let mut strided_prog = polling_prog.clone();
        strided_prog.tensors[0].view.strides = vec![SymExpr::Const(4), SymExpr::Const(2)];
        let tmap_strided: HashMap<TensorId, &TensorDecl> = strided_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&strided_prog, &tmap_strided, None).is_none(),
            "m5bw89 #2a: strided slot view (inner stride=2) must NOT rewrite to +0/+8 slot wait"
        );

        let mut shifted_view_prog = polling_prog.clone();
        shifted_view_prog.tensors[0].view.byte_offset = SymExpr::Const(16);
        let tmap_shifted_view: HashMap<TensorId, &TensorDecl> = shifted_view_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        assert!(
            detect_protocol_structure(&shifted_view_prog, &tmap_shifted_view, None).is_none(),
            "m5bw89 #2a: non-zero byte_offset slot view must NOT rewrite to +0/+8 slot wait"
        );

        // 12. Witness (m5bw89 #2b): post-loop `Let` bindings referenced by retained
        //     post-wait stores/branches (e.g. `let v = q + 1; if req == q && ans == q { out[0] = v }`)
        //     MUST be preserved in SSA closure rather than discarded.
        let mut ssa_let_prog = polling_prog.clone();
        let v_val = ValId(50);
        let let_v = (
            StmtId(500),
            Stmt::Let {
                dst: v_val,
                dtype: DType::U64,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::Add,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                    rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(1))),
                    dtype: DType::U64,
                },
            },
        );
        let guarded_if = (
            StmtId(501),
            Stmt::If {
                cond: PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(10))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                        dtype: DType::Bool,
                    }),
                    rhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(11))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                        dtype: DType::Bool,
                    }),
                    dtype: DType::Bool,
                },
                then_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(
                        StmtId(502),
                        Stmt::Store {
                            tensor: counter_tid,
                            indices: vec![
                                PureExpr::Const(ReferenceScalar::U32(0)),
                                PureExpr::Const(ReferenceScalar::U32(0)),
                            ],
                            value: PureExpr::Val(v_val),
                            scope: ControlScopeId(0),
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
                else_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: vec![],
                },
                joins: vec![],
            },
        );
        ssa_let_prog.body.stmts.truncate(1);
        ssa_let_prog.body.stmts.push(let_v);
        ssa_let_prog.body.stmts.push(guarded_if);
        let tmap_ssa: HashMap<TensorId, &TensorDecl> = ssa_let_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        let split_ssa = detect_protocol_structure(&ssa_let_prog, &tmap_ssa, None)
            .expect("m5bw89 #2b: guarded post-wait store referencing prefix Let must match");
        assert!(
            split_ssa.post_wait_stmts.iter().any(|(_, s)| matches!(s, Stmt::Let { dst, .. } if *dst == v_val)),
            "m5bw89 #2b: retained post_wait_stmts must preserve SSA closure of prefix `let v = q + 1`, got {:?}",
            split_ssa.post_wait_stmts
        );

        // 13. Witness (DD 85 P0-1): `FLIGHT > 1` on unpacked `i32[4, 8]` `Awaited`
        //     slot table with `slot = i32(q & 3)` derives `SlotRingLayout` from the
        //     physical view (`flight_slots = 4`, `slot_stride_bytes = 32`).
        let mut ring_i32_prog = polling_prog.clone();
        ring_i32_prog.tensors[0].view.decoded_dtype = DType::I32;
        ring_i32_prog.tensors[0].view.extents = vec![SymExpr::Const(4), SymExpr::Const(8)];
        ring_i32_prog.tensors[0].view.strides = vec![SymExpr::Const(8), SymExpr::Const(1)];
        let slot_idx_expr = PureExpr::Cast {
            arg: Box::new(PureExpr::Binary {
                op: PureBinaryOp::BitAnd,
                lhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(3))),
                dtype: DType::U64,
            }),
            from: DType::U64,
            to: DType::I32,
        };
        if let Stmt::While { cond_block, .. } = &mut ring_i32_prog.body.stmts[0].1 {
            if let Stmt::Atomic { indices, .. } = &mut cond_block.stmts[0].1 {
                *indices = vec![slot_idx_expr.clone(), PureExpr::Const(ReferenceScalar::I32(0))];
            }
            if let Stmt::Atomic { indices, .. } = &mut cond_block.stmts[1].1 {
                *indices = vec![slot_idx_expr, PureExpr::Const(ReferenceScalar::I32(2))];
            }
        }
        let tmap_i32: HashMap<TensorId, &TensorDecl> = ring_i32_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        let split_ring = detect_protocol_structure(&ring_i32_prog, &tmap_i32, None)
            .expect("DD 85 P0-1: FLIGHT=4 i32[4, 8] slot ring with q & 3 must match");
        assert_eq!(
            split_ring.wait_protocol.slot_layout,
            SlotRingLayout {
                flight_slots: 4,
                slot_stride_bytes: 32,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            }
        );
        assert!(!split_ring.wait_protocol.slot_reusable_while_issued);

        // 14. Witness (mcxgwz #5): post-wait prefix `Let` used ONLY by a `For`
        //     symbolic bound (`SymExpr::Param`) or `Stmt::Repack` `src_byte_offset`
        //     MUST be retained by shared `IrVisitor`-based prefix slicing.
        let mut mcxgwz_prog = polling_prog.clone();
        let bound_val = ValId(700);
        let lead_val = ValId(701);
        let let_bound = (
            StmtId(700),
            Stmt::Let {
                dst: bound_val,
                dtype: DType::I32,
                expr: PureExpr::Const(ReferenceScalar::I32(4)),
            },
        );
        let let_lead = (
            StmtId(701),
            Stmt::Let {
                dst: lead_val,
                dtype: DType::U32,
                expr: PureExpr::Const(ReferenceScalar::U32(64)),
            },
        );
        let repack_in_for = (
            StmtId(702),
            Stmt::For {
                axis: seismic_loop_ir::AxisId(9),
                domain: WorkDomainId(0),
                start: SymExpr::Const(0),
                end: SymExpr::Param(bound_val),
                step: SymExpr::Const(1),
                parallel: false,
                carries: vec![],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(
                        StmtId(703),
                        Stmt::Repack {
                            scope: ControlScopeId(0),
                            op: seismic_loop_ir::RepackOp::Identity(
                                seismic_lang::registry::dense(DType::F32),
                            ),
                            src: counter_tid,
                            dst: counter_tid,
                            src_batch_indices: vec![],
                            src_byte_offset: Some(PureExpr::Val(lead_val)),
                            dst_batch_indices: vec![],
                            row_unit: None,
                            k_unit: PureExpr::Axis(seismic_loop_ir::AxisId(9)),
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
            },
        );
        let guarded_mcxgwz = (
            StmtId(704),
            Stmt::If {
                cond: PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(10))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                        dtype: DType::Bool,
                    }),
                    rhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(11))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                        dtype: DType::Bool,
                    }),
                    dtype: DType::Bool,
                },
                then_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![repack_in_for],
                    yields: vec![],
                    local_scratches: vec![],
                },
                else_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: vec![],
                },
                joins: vec![],
            },
        );
        mcxgwz_prog.body.stmts.truncate(1);
        mcxgwz_prog.body.stmts.push(let_bound);
        mcxgwz_prog.body.stmts.push(let_lead);
        mcxgwz_prog.body.stmts.push(guarded_mcxgwz);
        let tmap_mcxgwz: HashMap<TensorId, &TensorDecl> = mcxgwz_prog
            .tensors
            .iter()
            .map(|d| (d.id, d))
            .collect();
        let split_mcxgwz = detect_protocol_structure(&mcxgwz_prog, &tmap_mcxgwz, None)
            .expect("mcxgwz #5: guarded For+Repack referencing prefix Lets must match");
        assert!(
            split_mcxgwz.post_wait_stmts.iter().any(|(_, s)| matches!(s, Stmt::Let { dst, .. } if *dst == bound_val)),
            "mcxgwz #5: prefix Let used only in For symbolic bound must be retained"
        );
        assert!(
            split_mcxgwz.post_wait_stmts.iter().any(|(_, s)| matches!(s, Stmt::Let { dst, .. } if *dst == lead_val)),
            "mcxgwz #5: prefix Let used only in Repack src_byte_offset must be retained"
        );

        // 15. Witness (mgz6az #3): narrowing `u32(q) % 3` is NOT width-invariant
        //     for non-power-of-two `F = 3` (`q = 2^32`: `0 != 1`) and MUST be rejected,
        //     while full-width `q % 3` and power-of-two `u32(q) % 4` are accepted.
        let q_expr = PureExpr::Val(ValId(800));
        let u32_q = PureExpr::Cast {
            arg: Box::new(q_expr.clone()),
            from: DType::U64,
            to: DType::U32,
        };
        let i32_q = PureExpr::Cast {
            arg: Box::new(q_expr.clone()),
            from: DType::U64,
            to: DType::I32,
        };
        let const_3_u32 = PureExpr::Const(ReferenceScalar::U32(3));
        let const_3_u64 = PureExpr::Const(ReferenceScalar::U64(3));
        let const_4_u32 = PureExpr::Const(ReferenceScalar::U32(4));
        let const_4_i32 = PureExpr::Const(ReferenceScalar::I32(4));
        let mut rem_map: HashMap<ValId, (DType, &PureExpr, &PureExpr)> = HashMap::new();
        rem_map.insert(ValId(801), (DType::U32, &u32_q, &const_3_u32));
        rem_map.insert(ValId(802), (DType::U64, &q_expr, &const_3_u64));
        rem_map.insert(ValId(803), (DType::U32, &u32_q, &const_4_u32));
        rem_map.insert(ValId(804), (DType::I32, &i32_q, &const_4_i32));
        assert!(
            !is_flight_slot_expr_for(&PureExpr::Val(ValId(801)), &q_expr, 3, &rem_map),
            "mgz6az #3: narrowing u32(q) % 3 must be rejected"
        );
        assert!(
            is_flight_slot_expr_for(&PureExpr::Val(ValId(802)), &q_expr, 3, &rem_map),
            "mgz6az #3: full-width q % 3 must be accepted"
        );
        assert!(
            is_flight_slot_expr_for(&PureExpr::Val(ValId(803)), &q_expr, 4, &rem_map),
            "mgz6az #3: power-of-two u32(q) % 4 is width-invariant and accepted"
        );
        assert!(
            !is_flight_slot_expr_for(&PureExpr::Val(ValId(804)), &q_expr, 4, &rem_map),
            "mgz6az #3: signed narrowing i32(q) % 4 must be rejected"
        );

        // 16. Witness (mgz6az #4a): a dynamic shift in a post-wait prefix `Let`
        //     used only on the `then` branch MUST still be preserved in `on_failure`
        //     so prefix slicing never drops a potentially trapping shift.
        let mut trap_prog = polling_prog.clone();
        let shift_val = ValId(900);
        let dyn_shift_let = (
            StmtId(900),
            Stmt::Let {
                dst: shift_val,
                dtype: DType::U32,
                expr: PureExpr::Binary {
                    op: PureBinaryOp::Shl,
                    lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                    rhs: Box::new(PureExpr::Val(ValId(999))),
                    dtype: DType::U32,
                },
            },
        );
        let guarded_trap = (
            StmtId(901),
            Stmt::If {
                cond: PureExpr::Binary {
                    op: PureBinaryOp::LogicalAnd,
                    lhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(10))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                        dtype: DType::Bool,
                    }),
                    rhs: Box::new(PureExpr::Binary {
                        op: PureBinaryOp::Eq,
                        lhs: Box::new(PureExpr::Val(ValId(11))),
                        rhs: Box::new(PureExpr::Const(ReferenceScalar::U64(42))),
                        dtype: DType::Bool,
                    }),
                    dtype: DType::Bool,
                },
                then_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![(
                        StmtId(902),
                        Stmt::Let {
                            dst: ValId(902),
                            dtype: DType::U32,
                            expr: PureExpr::Val(shift_val),
                        },
                    )],
                    yields: vec![],
                    local_scratches: vec![],
                },
                else_block: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: vec![],
                    stmts: vec![],
                    yields: vec![],
                    local_scratches: vec![],
                },
                joins: vec![],
            },
        );
        trap_prog.body.stmts.truncate(1);
        trap_prog.body.stmts.push(dyn_shift_let);
        trap_prog.body.stmts.push(guarded_trap);
        let tmap_trap: HashMap<TensorId, &TensorDecl> =
            trap_prog.tensors.iter().map(|d| (d.id, d)).collect();
        let split_trap = detect_protocol_structure(&trap_prog, &tmap_trap, None)
            .expect("mgz6az #4a: guarded dynamic shift must split while preserving shift");
        assert!(
            split_trap.post_wait_stmts.iter().any(|(_, s)| matches!(s, Stmt::Let { dst, .. } if *dst == shift_val)),
            "mgz6az #4a: dynamic shift must be retained in on_success"
        );
        assert!(
            split_trap.wait_protocol.on_failure.stmts.iter().any(|(_, s)| matches!(s, Stmt::Let { dst, .. } if *dst == shift_val)),
            "mgz6az #4a: dynamic shift must be preserved in on_failure so traps are not dropped"
        );
    }

    #[test]
    fn mgz6az_flight2_slot_reuse_isolation_in_simulator() {
        use crate::simulator::{simulate_step_graph, ProtocolEvent, SimMemory};
        use crate::{
            InvocationId, PlanBuilder, PlanOptimality, ProtocolNode, SlotRingLayout, StepEdgeKind,
            StepNodeId, TargetContext,
        };
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_loop_ir::{
            AdmitContract, Block, ControlScopeId, LoopProgram, PureExpr, RegionValue, TensorId,
            WorkDomainId,
        };

        let empty = Block {
            scope: ControlScopeId(0),
            domain: WorkDomainId(0),
            params: vec![],
            stmts: vec![],
            yields: vec![],
            local_scratches: vec![],
        };
        let make_proto = |q: u64| ProtocolNode {
            slot_tensor: TensorId(0),
            failure_tensor: None,
            generation: q,
            stamp_expr: PureExpr::Const(ReferenceScalar::U64(q)),
            slot_layout: SlotRingLayout {
                flight_slots: 2,
                slot_stride_bytes: 32,
                req_offset_bytes: 0,
                ans_offset_bytes: 8,
            },
            on_success: empty.clone(),
            on_failure: empty.clone(),
            cancel_supported: true,
            slot_reusable_while_issued: false,
        };
        let target = TargetContext {
            name: "test-sim".to_string(),
            max_threads_per_cta: 256,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 49152,
            max_smem_bytes_per_sm: 98304,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 256,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let make_artifact = |q_first: u64, q_second: u64| {
            let prog = LoopProgram {
                source_hash: 0,
                params: vec![],
                tensors: vec![],
                result: RegionValue::Tensor(TensorId(0)),
                body: empty.clone(),
                use_edges: vec![],
                admit: AdmitContract::Standard,
                work_domains: vec![],
            };
            let mut pb = PlanBuilder::new(&prog, target.clone());
            let p0 = pb.push_host_publish(make_proto(q_first));
            let p1 = pb.push_host_publish(make_proto(q_second));
            let w0 = pb.push_host_wait(make_proto(q_first));
            let w1 = pb.push_host_wait(make_proto(q_second));
            pb.push_edge(p0, p1, StepEdgeKind::Data);
            pb.push_edge(p1, w0, StepEdgeKind::PublishToWait);
            pb.push_edge(w0, w1, StepEdgeKind::PublishToWait);
            pb.finish(PlanOptimality::ExactWithinDomain {
                treewidth: 1,
                states: 1,
            })
            .expect("build test artifact")
        };

        // Case 1: q = 1 (physical slot 1) and q = 2 (physical slot 0) concurrently in flight -> OK!
        let ok_artifact = make_artifact(1, 2);
        let ok_bound = ok_artifact.bind(InvocationId(1), vec![]).unwrap();
        let mut mem_ok = SimMemory::default();
        mem_ok.insert_u64(TensorId(0), vec![2, 4], vec![0; 8]);
        let mut events_ok = HashMap::new();
        events_ok.insert(StepNodeId(2), ProtocolEvent::Success { generation: 1 });
        events_ok.insert(StepNodeId(3), ProtocolEvent::Success { generation: 2 });
        simulate_step_graph(&ok_bound, &mut mem_ok, &events_ok, vec![], None, 0.0, 0.0)
            .expect("FLIGHT=2 distinct physical slots (q=1, q=2) must be allowed concurrently");

        // Case 2: q = 1 (physical slot 1) and q = 3 (physical slot 1) concurrently in flight -> ERR!
        let bad_artifact = make_artifact(1, 3);
        let bad_bound = bad_artifact.bind(InvocationId(2), vec![]).unwrap();
        let mut mem_bad = SimMemory::default();
        mem_bad.insert_u64(TensorId(0), vec![2, 4], vec![0; 8]);
        let mut events_bad = HashMap::new();
        events_bad.insert(StepNodeId(2), ProtocolEvent::Success { generation: 1 });
        events_bad.insert(StepNodeId(3), ProtocolEvent::Success { generation: 3 });
        let err = simulate_step_graph(&bad_bound, &mut mem_bad, &events_bad, vec![], None, 0.0, 0.0)
            .expect_err("FLIGHT=2 colliding physical slot (q=1, q=3) must fail while issued");
        assert!(
            err.contains("physical_slot=1"),
            "error should report colliding physical slot 1, got: {err}"
        );
    }

    #[test]
    fn extract_awaited_slot_wait_rejects_trapping_let_in_cond_block() {
        use seismic_lang::reference_math::ReferenceScalar;
        use seismic_lang::types::DType;
        use seismic_loop_ir::{
            ControlScopeId, MemoryOrdering, PhysicalView, StorageId, SymExpr, SyncScope, TensorRole,
            WorkDomainId,
        };
        let u64_repr = seismic_lang::registry::representation("u64").expect("u64 repr");
        let slot_tid = TensorId(0);
        let slot_decl = TensorDecl {
            id: slot_tid,
            role: TensorRole::InOut,
            view: PhysicalView {
                storage: StorageId(0),
                repr: u64_repr,
                decoded_dtype: DType::U64,
                extents: vec![SymExpr::Const(4)],
                strides: vec![SymExpr::Const(1)],
                byte_offset: SymExpr::Const(0),
                access: StorageAccess::Awaited,
                generation: 7,
                slab: None,
            },
        };
        let mut tensor_map = HashMap::new();
        tensor_map.insert(slot_tid, &slot_decl);
        let q = PureExpr::Const(ReferenceScalar::U64(7));
        let q_fail = PureExpr::Const(ReferenceScalar::U64(7 | (1u64 << 63)));
        let cond = PureExpr::Binary {
            op: PureBinaryOp::LogicalAnd,
            lhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::Eq,
                lhs: Box::new(PureExpr::Val(ValId(1))),
                rhs: Box::new(q.clone()),
                dtype: DType::Bool,
            }),
            rhs: Box::new(PureExpr::Binary {
                op: PureBinaryOp::LogicalAnd,
                lhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Ne,
                    lhs: Box::new(PureExpr::Val(ValId(2))),
                    rhs: Box::new(q),
                    dtype: DType::Bool,
                }),
                rhs: Box::new(PureExpr::Binary {
                    op: PureBinaryOp::Ne,
                    lhs: Box::new(PureExpr::Val(ValId(2))),
                    rhs: Box::new(q_fail),
                    dtype: DType::Bool,
                }),
                dtype: DType::Bool,
            }),
            dtype: DType::Bool,
        };
        let cond_block = Block {
            scope: ControlScopeId(1),
            domain: WorkDomainId(1),
            params: vec![],
            stmts: vec![
                (
                    StmtId(1),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(1),
                        dst_val: ValId(1),
                        op: AtomicOp::LoadAcquireU64,
                        tensor: slot_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(0))],
                        args: vec![],
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ),
                (
                    StmtId(2),
                    Stmt::Atomic {
                        scope_id: ControlScopeId(1),
                        dst_val: ValId(2),
                        op: AtomicOp::LoadAcquireU64,
                        tensor: slot_tid,
                        indices: vec![PureExpr::Const(ReferenceScalar::U32(1))],
                        args: vec![],
                        ordering: MemoryOrdering::Acquire,
                        scope: SyncScope::System,
                        dtype: DType::U64,
                        slot_view: None,
                    },
                ),
                // Potentially trapping shift (`1 << dynamic_shift`) in poll condition:
                (
                    StmtId(3),
                    Stmt::Let {
                        dst: ValId(3),
                        dtype: DType::U32,
                        expr: PureExpr::Binary {
                            op: PureBinaryOp::Shl,
                            lhs: Box::new(PureExpr::Const(ReferenceScalar::U32(1))),
                            rhs: Box::new(PureExpr::Val(ValId(99))),
                            dtype: DType::U32,
                        },
                    },
                ),
            ],
            yields: vec![],
            local_scratches: vec![],
        };
        assert!(
            extract_awaited_slot_wait_stamp(&cond_block, &cond, &tensor_map).is_none(),
            "mgxxdf #1: trapping Let in poll cond_block must prevent ProtocolNode rewriting"
        );
    }
}

